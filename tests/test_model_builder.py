"""Model builds must time out, retain failures, and reject incomplete/corrupt artifacts."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from platform_support import bash

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('model_tools', ROOT / 'packaging/model_tools.py')
model_tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_tools)


class ModelBuildTests(unittest.TestCase):
    def test_vkhip_kernels_use_the_detected_architecture(self):
        """A release holds every gfx110x folder: K's HIP layers must come from the GPU hip_device_only() detected."""
        spec = importlib.util.spec_from_file_location('build_engine_models', ROOT / 'packaging/build_engine_models.py')
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        with tempfile.TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            for arch in ('gfx1100', 'gfx1101', 'gfx1102', 'gfx1201'):
                (runtime / 'kernels' / arch).mkdir(parents=True)
                (runtime / 'kernels' / arch / 'dltss_pwin_enc0_layer.hsaco').write_bytes(b'fixture')
            saved = os.environ.pop('D4R_GPU_ARCH', None)
            try:
                self.assertIsNone(builder.vkhip_kernels(runtime))  # ambiguous without the detected target
                self.assertEqual(builder.vkhip_kernels(runtime, 'gfx1101'), runtime / 'kernels' / 'gfx1101')
                # RDNA4 has HIP layers too (a3b559e)
                self.assertEqual(builder.vkhip_kernels(runtime, 'gfx1201'), runtime / 'kernels' / 'gfx1201')
                self.assertIsNone(builder.vkhip_kernels(runtime, 'gfx1103'))  # no folder for it
                os.environ['D4R_GPU_ARCH'] = 'gfx1102'
                self.assertEqual(builder.vkhip_kernels(runtime), runtime / 'kernels' / 'gfx1102')
            finally:
                os.environ.pop('D4R_GPU_ARCH', None)
                if saved is not None:
                    os.environ['D4R_GPU_ARCH'] = saved

    def test_model_install_preserves_native_kernel_subdirectories(self):
        text = (ROOT / 'packaging/build_engine_models.sh').read_text()
        start = text.index('place() {')
        function = text[start:text.index('\nmodel_files()', start)]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'built'
            (source / 'hip').mkdir(parents=True)
            (source / 'model.json').write_text('{"format":"fixture"}')
            (source / 'hipnet.bin').write_bytes(b'local weight fixture')
            (source / 'hip/layer.hsaco').write_bytes(b'native code fixture')
            prefix = 'set -euo pipefail\nRUNTIME=$1/runtime; WORK=$1/work; MODEL_TOOLS=$2\n'
            subprocess.run(['bash', '-c', prefix + function + '\nplace k "$1/built" model.json hipnet.bin hip\n',
                            '_', temporary, str(ROOT / 'packaging/model_tools.py')], check=True,
                           capture_output=True, text=True)
            installed = root / 'runtime/engine/k'
            self.assertEqual((installed / 'hip/layer.hsaco').read_bytes(), b'native code fixture')
            self.assertEqual((installed / 'hipnet.bin').read_bytes(), b'local weight fixture')
            model_tools.manifest(installed)

    def test_installer_key_tracks_model_arithmetic_options(self):
        text = (ROOT / 'install.sh').read_text()
        key = text[text.index('key() {'):text.index('have() {')]
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / 'tools').mkdir()
            (root / 'tools/compiler.py').write_text('compiler fixture')
            (root / 'builder').write_text('[[ $1 == --gpu-arch ]] && echo "${D4R_GPU_ARCH:-gfx1201}"\n')
            layer = root / 'kernels/gfx1201-pwin-hip/dltss_pwin_enc0_layer.hsaco'
            layer.parent.mkdir(parents=True)
            layer.write_bytes(b'first build')
            for name in ('nvngx_dlss.dll', 'nvngx_dlssd.dll'): (root / name).write_bytes(b'DLL fixture')
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(('D4R_RR_', 'D4R_RR2_', 'D4R_PTX2RR_', 'D4R_SPIRV_OPT', 'K_', 'M_'))}

            def cache_key(exact, overrides=None):
                command = bash('-c', f'RUNTIME=$1; BUILDER=$1/builder\n{key}\nkey {exact}', '_', t)
                return subprocess.check_output(command, env=dict(env, **(overrides or {})))

            baseline = cache_key(0)
            self.assertNotEqual(baseline, cache_key(1))   # --exact still changes the model-build key
            for name in ('K_DEFS_ENC0', 'K_TPW', 'M_EXACT', 'M_WPW'):
                self.assertNotEqual(baseline, cache_key(0, {name: '1'}), name)
            # The builder clears inherited Ray Reconstruction variables, so they must not change the cache key.
            for name in ('D4R_RR_GFX10', 'D4R_RR_GFX10_INT8', 'D4R_RR_RELAXED', 'D4R_RR_MIX',
                         'D4R_RR2_UNGUARDED', 'D4R_RR2_POOLED', 'D4R_PTX2RR_NO_PAIR', 'D4R_SPIRV_OPT'):
                self.assertEqual(baseline, cache_key(0, {name: '1'}), name)
                self.assertEqual(baseline, cache_key(0, {name: 'hostile'}), name)
            self.assertEqual(cache_key(1), cache_key(1, {'D4R_RR_RELAXED': '2'}))
            # another GPU, or new native kernels for the same builder, need new models
            self.assertNotEqual(baseline, cache_key(0, {'D4R_GPU_ARCH': 'gfx1101'}))
            layer.write_bytes(b'second build')
            self.assertNotEqual(baseline, cache_key(0))

    def test_rdna4_packages_native_layers_for_k_only(self):
        """RDNA4's Vulkan network renders M and L exactly as NVIDIA does; the native layers do not."""
        text = (ROOT / 'packaging/build_engine_models.sh').read_text()
        k = text[text.index('  hip_args=()'):text.index('  for v in k k-ldr; do')]
        m = text[text.index('      m_set="$RUNTIME/kernels/$arch"'):text.index('      run "$v.log" python3 "$KIT/engine/compile_m.py"')]
        with tempfile.TemporaryDirectory() as t:
            for arch in ('gfx1101', 'gfx1201', 'gfx1030'):
                for folder in (arch, f'{arch}-pwin-hip', f'accuracy/{arch}', f'accuracy/{arch}-pwin-hip', f'{arch}-swin-hip'):
                    d = Path(t) / 'kernels' / folder
                    d.mkdir(parents=True)
                    for name in ('dltss_pwin_enc0_layer', 'rrlite_enc1_4x4', 'rrlite_enc0l_net'):
                        (d / f'{name}.hsaco').write_bytes(b'fixture')
            def args(arch, body, out):
                return subprocess.check_output(bash('-c', f'gpu_arch() {{ echo {arch}; }}; arch={arch}; RUNTIME=$1; WORK=w; m=m\n'
                                                    f'{body}\necho "${{{out}[*]}}"', '_', t), text=True).strip()
            for arch in ('gfx1101', 'gfx1201'):
                self.assertEqual(args(arch, k, 'hip_args'), f'--hip {t}/kernels/{arch}-pwin-hip --capture w/k '
                                 f'--hip-accuracy {t}/kernels/accuracy/{arch}-pwin-hip')
            self.assertEqual(args('gfx1030', k, 'hip_args'), '')
            self.assertEqual(args('gfx1101', m, 'm_hip'), f'--hip {t}/kernels/gfx1101-swin-hip')
            self.assertEqual(args('gfx1201', m, 'm_hip'), '')

    def test_windows_builds_keep_their_own_gfx12_flags(self):
        """The K sources' gfx12 lines are tuned on RADV: every layer that has one needs a Windows line."""
        flags = [line.split()[:2] for line in (ROOT / 'kernels/windows-flags.txt').read_text().splitlines()
                 if line and not line.startswith('#')]
        for source in sorted((ROOT / 'kernels/k').glob('dltss_pwin_*.hip')):
            if 'd4r-build-flags-gfx12:' in source.read_text():
                self.assertIn(['gfx12', source.stem], flags)

    def test_windows_builder_ignores_inherited_rr_options(self):
        spec = importlib.util.spec_from_file_location('build_engine_models', ROOT / 'packaging/build_engine_models.py')
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        with tempfile.TemporaryDirectory() as t:
            b = builder.Builder(Path(t), Path(t), Path(t), 60)
            b.arch, b.place, seen = '', mock.Mock(), []
            b.python = lambda *a: seen.append({k: v for k, v in os.environ.items() if k.startswith(('D4R_RR', 'D4R_PTX2RR_'))})
            inherited = {'D4R_RR_RELAXED': '2', 'D4R_RR2_POOLED': 'rgba32f', 'D4R_PTX2RR_NO_PAIR': '1', 'D4R_RR_GFX11': '1'}
            with mock.patch.dict(os.environ, inherited):
                b.rr('rr-f')
                self.assertEqual({k: os.environ.get(k) for k in inherited}, inherited)
                self.assertNotIn('D4R_RR_ULTRA', os.environ)
        self.assertEqual(seen[1], {'D4R_RR_GFX11': '0', 'D4R_RR_ULTRA': '0'})

    def test_child_exit_status_and_timeout_are_preserved(self):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            log = Path(t) / 'capture.log'
            self.assertEqual(model_tools.run(log, 5, [sys.executable, '-c', 'print("failure detail");raise SystemExit(37)']), 37)
            self.assertIn('failure detail', log.read_text())
            self.assertEqual(model_tools.run(log, .15, [sys.executable, '-c', 'import time;time.sleep(60)']), 124)
            self.assertTrue(log.exists())

    def test_manifest_rejects_missing_modified_and_extra_files(self):
        with tempfile.TemporaryDirectory() as t:
            directory = Path(t)
            (directory / 'model.json').write_text('{}')
            weights = directory / 'weights.bin'
            weights.write_bytes(b'weights')
            model_tools.manifest(directory, write=True)
            model_tools.manifest(directory)
            weights.write_bytes(b'corrupt')
            with self.assertRaises(ValueError): model_tools.manifest(directory)
            weights.unlink()
            with self.assertRaises(ValueError): model_tools.manifest(directory)
            weights.write_bytes(b'weights')
            (directory / 'unexpected.spv').write_bytes(b'extra')
            with self.assertRaises(ValueError): model_tools.manifest(directory)

    def test_capture_requires_completed_frame_and_all_layers(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as t:
            directory = Path(t)
            pixels = np.ones((720, 1280, 4), dtype=np.float16)
            pixels.tofile(directory / 'out.raw')
            replay = directory / 'replay'
            replay.mkdir()
            for layer in ('enc0', 'enc1', 'enc2', 'enc3', 'enc4', 'dec5', 'dec4', 'dec3', 'dec2', 'dec1', 'dec0'):
                kernel = 'dltss_pwin_' + layer + '_layer'
                d = replay / ('replay-000001-' + kernel)
                d.mkdir()
                (d / 'manifest.txt').write_text(f'kernel {kernel}\nargs 8\nalloc 0 0x1000 4\npointer 0 0 0\n')
                (d / 'args.bin').write_bytes(bytes(8))
                (d / 'alloc-0.bin').write_bytes(bytes(4))
            model_tools.capture(directory, 'k')
            (d / 'alloc-0.bin').write_bytes(b'')
            with self.assertRaises(ValueError): model_tools.capture(directory, 'k')
            (d / 'alloc-0.bin').write_bytes(bytes(4))
            pixels[0, 0, 0] = np.nan
            pixels.tofile(directory / 'out.raw')
            with self.assertRaises(ValueError): model_tools.capture(directory, 'k')

    def test_stub_ptx_empties_network_kernels_and_keys_them_by_fatbin_hash(self):
        import struct
        def fatbin(ptx):
            entry = struct.pack('<HHIQ', 1, 0, 64, len(ptx)) + bytes(48) + ptx
            return struct.pack('<IHHQ', 0xBA55ED50, 1, 16, len(entry)) + entry
        body = '{\n.reg .b32 %r<9>;\nmma.sync.aligned.m16n8k16;\nret;\n}\n'
        layer = ('.version 8.7\n.target sm_89\n.address_size 64\n\n.visible .entry rrlite_enc1_4x4(\n'
                 '.param .align 8 .b8 rrlite_enc1_4x4_param_0[56]\n)\n.maxntid 64, 1, 1\n' + body).encode()
        other = b'.version 8.7\n.target sm_89\n.address_size 64\n.visible .entry rrlite_post_3_1_mvlo_hdr(\n)\n{\nret;\n}\n'
        image = b'MZ' + bytes(30) + fatbin(layer) + bytes(13) + fatbin(other)
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            dll, out = Path(t) / 'nvngx_dlss.dll', Path(t) / 'stubs'
            dll.write_bytes(image)
            model_tools.stub_ptx(dll, out)
            h = 0xcbf29ce484222325
            for b in fatbin(layer):
                h = ((h ^ b) * 0x100000001b3) & 0xffffffffffffffff
            self.assertEqual([p.name for p in out.iterdir()], [f'{h:016x}.ptx'])   # the post kernel stays real
            stub = (out / f'{h:016x}.ptx').read_text()
            self.assertIn('.param .align 8 .b8 rrlite_enc1_4x4_param_0[56]', stub)
            self.assertIn('.maxntid 64, 1, 1', stub)
            self.assertIn('ret;', stub)
            self.assertNotIn('mma', stub)
            self.assertTrue(stub.startswith('.version 8.7\n.target sm_89\n.address_size 64\n'))

    def test_stubbed_capture_skips_only_the_pixel_check(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as t:
            directory = Path(t)
            np.zeros((720, 1280, 4), dtype=np.float16).tofile(directory / 'out.raw')
            replay = directory / 'replay'
            replay.mkdir()
            kernels = ['rrlite_enc1_4x4', 'rrlite_enc2_4x4'] + ['rrlite_enc3_tube_4x4'] * 6 + [
                'rrlite_dec2_4x4', 'rrlite_dec1_4x4', 'rrlite_enc0_4x4_mvlo_hdr_folded', 'rrlite_dec0_4x4_folded']
            for i, kernel in enumerate(kernels):
                d = replay / f'replay-{i + 1:06d}-{kernel}'
                d.mkdir()
                (d / 'manifest.txt').write_text(f'kernel {kernel}\nargs 8\nalloc 0 0x1000 4\npointer 0 0 0\n')
                (d / 'args.bin').write_bytes(bytes(8))
                (d / 'alloc-0.bin').write_bytes(bytes(4))
            with self.assertRaises(ValueError): model_tools.capture(directory, 'm')
            model_tools.capture(directory, 'm', stubbed=True)
            (d / 'alloc-0.bin').write_bytes(b'')
            with self.assertRaises(ValueError): model_tools.capture(directory, 'm', stubbed=True)

    def test_model_files_lists_every_file_rr_txt_names(self):
        text = (ROOT / 'packaging/build_engine_models.sh').read_text()
        start = text.index('model_files() {')
        function = text[start:text.index('\n}\n', start) + len('\n}\n')]
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / 'rr.txt').write_text(
                'D4RR0002\npreset 6\nstage enc5 enc5_m.spv 32 weights-enc5m.bin enc5.args - - - 8:1216\n'
                'phases enc5 enc5_p1.spv enc5_p2.spv enc5_p3.spv enc5_p4.spv 8 20 27136\n'
                'stage post post.spv 64 weights-post.bin post.args 24,32 96:rgba16f - -\n')
            result = subprocess.run(bash('-c', function + 'model_files "$1"\n', '_', t), capture_output=True, text=True,
                                    timeout=10, check=True)
        self.assertEqual(result.stdout.split(), ['rr.txt', 'enc5.args', 'enc5_m.spv', 'enc5_p1.spv', 'enc5_p2.spv',
                                                 'enc5_p3.spv', 'enc5_p4.spv', 'post.args', 'post.spv', 'weights-enc5m.bin',
                                                 'weights-post.bin'])

    def test_dump_does_not_accept_a_failed_child_with_a_replay_marker(self):
        text = (ROOT / 'packaging/build_engine_models.sh').read_text()
        start = text.index('  dump() {')
        function = text[start:text.index('\n  }\n', start) + len('\n  }\n')]
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / 'proton').mkdir(); (root / 'app').mkdir()
            proton = root / 'proton/proton'
            proton.write_text('#!/bin/sh\nmkdir -p "$D4R_CUDA_REPLAY_DUMP_DIR/replay-000001-dltss_pwin_dec0_layer"\nexit 37\n')
            proton.chmod(0o755)
            prefix = 'set -euo pipefail\nWORK=$1; APP=$WORK/app; PROTON=$WORK/proton; STEAM_ROOT=$WORK; RUNTIME=$WORK\n'
            prefix += 'MODEL_TOOLS=$2; winpath() { printf "%s" "$1"; }; fail() { echo "$*" >&2; exit 1; }\n'
            result = subprocess.run(bash('-c', prefix + function + '\ndump k 11 ignored\n', '_', t,
                                         ROOT / 'packaging/model_tools.py'), capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('capture process failed', result.stderr)
            self.assertTrue((root / 'k/run.log').exists())

    def test_cnn_capture_cli_checks_all_launches_and_complete_graph(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as t:
            directory = Path(t)
            np.ones((720, 1280, 4), dtype=np.float16).tofile(directory / 'out.raw')
            kernels = ['cuda_engine_input_kernel_rel_ldr_mvdiff_mvlo']
            # Repeated kernel names are separate launches with different allocations.
            kernels += ['dltss_nchw8_conv'] * 11
            kernels += ['dltss_nchw8_aniso_gaussian_dfn']
            launches = []
            for i, kernel in enumerate(kernels):
                launch = directory / 'replay' / f'replay-{i:06d}-{kernel}'
                launch.mkdir(parents=True)
                (launch / 'manifest.txt').write_text(f'kernel {kernel}\nargs 8\nalloc 0 0x1000 4\npointer 0 0 0\n')
                (launch / 'args.bin').write_bytes(bytes(8))
                (launch / 'alloc-0.bin').write_bytes(bytes(4))
                launches.append(launch)
            for name in ('e', 'f'):
                command = [sys.executable, str(ROOT / 'packaging/model_tools.py'), 'capture', t, name]
                subprocess.run(command, check=True, capture_output=True)
                weights = launches[-2] / 'alloc-0.bin'
                weights.write_bytes(b'')
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('truncated allocation', result.stderr)
                weights.write_bytes(bytes(4))
            (launches[-1] / 'manifest.txt').unlink()
            launches[-1].rename(directory / 'omitted-reconstruction')
            with self.assertRaisesRegex(ValueError, 'network or reconstruction'):
                model_tools.capture(directory, 'e')

    def test_cnn_models_support_manifest_and_cache_validation(self):
        with tempfile.TemporaryDirectory() as t:
            for name in ('e', 'f'):
                directory = Path(t) / name
                directory.mkdir()
                (directory / 'e.txt').write_text('D4RE0002\n')
                weights = directory / 'weights.bin'
                weights.write_bytes(b'weights')
                model_tools.manifest(directory, write=True)
            command = [sys.executable, str(ROOT / 'packaging/model_tools.py'), 'validate', t, 'e', 'f']
            subprocess.run(command, check=True, capture_output=True)
            weights.write_bytes(b'corrupt')
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('missing, changed or unexpected', result.stderr)

    def test_swin_capture_checks_all_six_tube_launches(self):
        import numpy as np
        for name in ('m', 'l'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as t:
                directory = Path(t)
                np.ones((720, 1280, 4), dtype=np.float16).tofile(directory / 'out.raw')
                folded = '_folded' if name == 'm' else ''
                kernels = ['rrlite_enc0_4x4_mvlo_hdr' + folded, 'rrlite_enc1_4x4', 'rrlite_enc2_4x4']
                kernels += ['rrlite_enc3_tube_4x4'] * 6
                kernels += ['rrlite_dec2_4x4', 'rrlite_dec1_4x4', 'rrlite_dec0_4x4' + folded]
                launches = []
                for i, kernel in enumerate(kernels):
                    launch = directory / 'replay' / f'replay-{i:06d}-{kernel}'
                    launch.mkdir(parents=True)
                    (launch / 'manifest.txt').write_text(f'kernel {kernel}\nargs 8\nalloc 0 0x1000 4\npointer 0 0 0\n')
                    (launch / 'args.bin').write_bytes(bytes(8))
                    (launch / 'alloc-0.bin').write_bytes(bytes(4))
                    launches.append(launch)
                model_tools.capture(directory, name)
                weights = launches[8] / 'alloc-0.bin'
                weights.write_bytes(b'')
                with self.assertRaisesRegex(ValueError, 'truncated allocation'):
                    model_tools.capture(directory, name)
                weights.write_bytes(bytes(4))
                launches[8].rename(directory / 'missing-tube')
                with self.assertRaisesRegex(ValueError, 'six Swin tube'):
                    model_tools.capture(directory, name)
