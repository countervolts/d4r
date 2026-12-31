"""Release NGX routing: real INI generation, full/clean ZIP staging, install diagnostics.

Package tests use disposable runtime files and stand-ins for GPU kernel compilation.
Actual OptiScaler/Proton loading additionally needs the D3D12 harness.
"""
import configparser
import hashlib
import itertools
import os
import re
import sys
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from urllib.parse import unquote
import zipfile

from platform_support import WINDOWS, bash, build_elf_library

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / 'packaging/optiscaler.settings'
GENERATOR = ROOT / 'scripts/configure_optiscaler.py'


def upstream_ini():
    sections = {}
    for line in SETTINGS.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        path, _ = line.split('=', 1)
        section, key = path.split('.', 1)
        sections.setdefault(section, []).append(key)
    # Keep NvngxPath independent of the settings file so removing the release
    # override reproduces the original bug rather than removing the fixture key.
    if 'NvngxPath' not in sections['Libraries']:
        sections['Libraries'].append('NvngxPath')
    return '; upstream comment\n' + ''.join(
        f'[{section}]\n' + ''.join(f'{key}=auto\n' for key in keys)
        for section, keys in sections.items()) + '[Menu]\nShowFps=true\n'


class OptiScalerConfigTests(unittest.TestCase):
    def generate(self, directory, source):
        source_path = directory / 'upstream.ini'
        output = directory / 'OptiScaler.ini'
        source_path.write_bytes(source.encode())
        result = subprocess.run(['python3', str(GENERATOR), str(source_path), str(SETTINGS), str(output)],
                                capture_output=True, text=True)
        return result, output

    def assert_routing(self, data):
        ini = configparser.ConfigParser()
        ini.read_string(data.decode())
        self.assertEqual(ini['Libraries']['NvngxPath'], r'd4r\nvngx.dll')
        self.assertEqual(ini['Libraries']['OptiDllPath'], 'OptiScaler')
        self.assertEqual(ini['Upscalers']['Dx12Upscaler'], 'dlss')
        self.assertEqual(ini['DLSS']['Enabled'], 'true')
        self.assertEqual(ini['Hooks']['HookOriginalNvngxOnly'], 'true')
        self.assertEqual(ini['Menu']['ShowFps'], 'true')
        self.assertEqual(ini['fakenvapi']['UseFakenvapi'], 'false')

    def test_generated_config_and_line_endings(self):
        for newline in ('\n', '\r\n'):
            with self.subTest(newline=repr(newline)), tempfile.TemporaryDirectory() as temporary:
                source = upstream_ini().replace('\n', newline)
                result, output = self.generate(Path(temporary), source)
                self.assertEqual(result.returncode, 0, result.stderr)
                data = output.read_bytes()
                self.assert_routing(data)
                self.assertTrue(data.startswith(b'; upstream comment' + newline.encode()))
                self.assertEqual(data.count(b'\r\n'), data.count(b'\n') if newline == '\r\n' else 0)
                self.assertEqual(source.count(newline), data.count(newline.encode()))

    def test_missing_or_duplicate_override_fails_without_output(self):
        for replacement in ('', 'NvngxPath=auto\nnvngxpath=d4r\\ngx\\_nvngx.dll\n'):
            with self.subTest(replacement=replacement), tempfile.TemporaryDirectory() as temporary:
                result, output = self.generate(Path(temporary), upstream_ini().replace('NvngxPath=auto\n', replacement))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('exactly one NvngxPath', result.stderr)
                self.assertFalse(output.exists())

    def test_missing_or_duplicate_libraries_section_fails(self):
        for source in (upstream_ini().replace('[Libraries]', '[Other]'),
                       upstream_ini() + '[libraries]\nNvngxPath=auto\n'):
            with tempfile.TemporaryDirectory() as temporary:
                result, output = self.generate(Path(temporary), source)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('exactly one [Libraries]', result.stderr)
                self.assertFalse(output.exists())

    @unittest.skipIf(WINDOWS, 'the Linux package (package_release.sh)')
    def test_full_and_clean_release_archives(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary) / 'repo'
            inputs = Path(temporary) / 'inputs'
            inputs.mkdir()
            (repo / 'scripts').mkdir(parents=True)
            for name in ('package_release.sh', 'configure_optiscaler.py', 'stage_optiscaler.py', 'check_glibc_compat.sh',
                         'check_redistributable.py', 'stage_engine_kit.sh',
                         'stage_native_kernels.sh', 'pe_add_import.py',
                         'patch_optiscaler_tls.py'):
                shutil.copy2(ROOT / 'scripts' / name, repo / 'scripts' / name)
            shutil.copytree(ROOT / 'packaging', repo / 'packaging')
            for name in ('LICENSE', 'NOTICE'):
                shutil.copy2(ROOT / name, repo / name)
            for component in ('zluda', 'vkd3d-proton'):
                (repo / 'patches' / component).mkdir(parents=True)
                (repo / 'patches' / component / 'fixture.patch').write_text('fixture\n')
            # All shell staging, INI generation, ABI checks and archiving are real;
            # replace only expensive GPU builds/manifests with fixture artifacts.
            (repo / 'kernels/tools').mkdir(parents=True)
            kernel_build = repo / 'kernels/build.sh'
            kernel_build.write_text('#!/bin/sh\nmkdir -p "$2"\nprintf fixture > "$2/layer.hsaco"\n')
            kernel_build.chmod(0o755)
            (repo / 'kernels/tools/kernel_manifest.py').write_text(
                'import pathlib, sys\npathlib.Path(sys.argv[1], "d4r-kernels.txt").write_text("layer 1234\\n")\n')

            def fixture(path, data=b'fixture'):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                return path

            # Exercise the actual installer-kit stager with representative source files.
            # No model builder, shader compiler or GPU fixture is executed here.
            for name in ('engine/compile_k.py', 'engine/test_k.py', 'engine/test_m.py',
                         'engine/rr/test_layer.py', 'vulkan/ptx2glsl.py'):
                destination = repo / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, destination)
            fixture(repo / 'engine/weights.bin', b'must not enter the model kit')
            fixture(repo / 'engine/test_unrelated.py', b'must not enter the model kit')
            fixture(repo / 'build/d3d12_dlss_harness.exe')
            validator = fixture(inputs / 'glslang/bin/glslangValidator', b'packaging-only compiler fixture')

            # A real minimal ELF lets the package's existing GLIBC checker run.
            elf = inputs / 'library.so'
            if not build_elf_library(elf, 'int fixture(void) { return 0; }\n'):
                self.skipTest('needs a compiler that links Linux ELF libraries (on Windows: a clang with lld)')
            fixture(repo / 'build/d4r_nvngx.dll')
            fixture(repo / 'build/d4r_nvapi64.dll')
            fixture(repo / 'build/wine-nvcuda/x86_64-unix/nvcuda.dll.so', elf.read_bytes())
            fixture(inputs / 'zluda/libnvcuda.so', elf.read_bytes())
            fixture(inputs / 'rocm/lib/libamdhip64.so.7', elf.read_bytes())
            fixture(inputs / 'rocm/licenses/runtime.txt')
            for name in ('d3d12.dll', 'd3d12core.dll'):
                fixture(inputs / 'vkd3d' / name, b'MZ fixture d3d12core.dll\0 then d3d12core.dll\0' if name == 'd3d12.dll' else b'fixture')
            # dxgi.dll gets d4r_boot.dll as its first import, so OptiScaler must be a real PE DLL
            if not shutil.which('x86_64-w64-mingw32-gcc'):
                self.skipTest('x86_64-w64-mingw32-gcc not installed')
            (inputs / 'opti').mkdir()
            subprocess.run(['x86_64-w64-mingw32-gcc', '-shared', '-x', 'c', '-o', str(inputs / 'opti/OptiScaler.dll'), '-'],
                           input='__declspec(dllexport) int opti(void) { return 0; }\n', text=True, check=True)
            fixture(repo / 'build/d4r_boot.dll')
            # DLSS frame generation's built parts and the sources that go along
            fixture(repo / 'fg/dlssg/nvxrt/build/libVkLayer_nvxrt.so', elf.read_bytes())
            for name in ('LICENSE', 'NOTICE', 'README.md', 'host/dlssg_host.cpp', 'host/camera_fix.h', 'host/hud_coverage.h',
                         'host/build.sh', 'host/build/nvngx.dll_dlssg_host.dll', 'nvxrt/layer.cpp', 'nvxrt/layer.h', 'nvxrt/Makefile',
                         'nvxrt/nvxrt_layer.json', 'nvxrt/build/nvxrt_layer.json', 'nvxrt/build/nvxrt-scan',
                         'tools/dlssg-setup', 'translator/translate.py', 't1/kernel.hsaco'):
                fixture(repo / 'fg/dlssg' / name)
            for name in ('OptiScaler/amd_fidelityfx_loader_dx12.dll', 'OptiScaler/amd_fidelityfx_upscaler_dx12.dll',
                         'Licenses/FidelityFX_v2_LICENSE.md', 'Licenses/XeSS_LICENSE.txt',
                         'OptiScaler/libxell.dll', 'OptiScaler/libxess_fg.dll', 'OptiScaler/libxess.dll',
                         'OptiScaler/dlssg_to_fsr3_amd_is_better.dll',
                         'OptiScaler/D3D12_OptiScaler/D3D12Core.dll',
                         'OptiScaler/amd_fidelityfx_framegeneration_dx12.dll'):
                fixture(inputs / 'opti' / name)
            fixture(inputs / 'opti/OptiScaler.ini', upstream_ini().replace('\n', '\r\n').encode())
            # scripts/build_optiscaler_linux.sh's output: the patched DLL and INI, plus the applied patch
            (inputs / 'opti-build').mkdir()
            for name in ('OptiScaler.dll', 'OptiScaler.ini'):
                shutil.copy2(inputs / 'opti' / name, inputs / 'opti-build' / name)
            fixture(inputs / 'opti-build/0008-d4r-rr-denoiser-switch.patch', b'patch')
            dlss = fixture(inputs / 'nvngx_dlss.dll')
            core = fixture(inputs / '_nvngx.dll')
            installer = (ROOT / 'install.sh').read_text()
            installer = '\n'.join('DLSS_SHA256=' + hashlib.sha256(dlss.read_bytes()).hexdigest()
                                  if line.startswith('DLSS_SHA256=') else line
                                  for line in installer.splitlines()) + '\n'
            (repo / 'install.sh').write_text(installer, newline='\n')
            shutil.copy2(ROOT / 'uninstall.sh', repo / 'uninstall.sh')
            for extra in ('install.ps1', 'install.cmd', 'uninstall.ps1', 'uninstall.cmd'):
                shutil.copy2(ROOT / extra, repo / extra)
            (repo / 'packaging').mkdir(exist_ok=True)
            shutil.copy2(ROOT / 'packaging/d4r_asi_install.py', repo / 'packaging/d4r_asi_install.py')
            license_path = fixture(inputs / 'license.txt')
            # The package's own Python: archives of the pinned names and layout, with their hashes pinned instead
            shutil.copytree(ROOT / 'third_party/python-build-standalone', repo / 'third_party/python-build-standalone')
            helper = (ROOT / 'packaging/d4r-python.sh').read_text()
            pin = lambda name: re.search(rf'^D4R_{name}=(\S+)', helper, re.MULTILINE)[1]
            python = [unquote(pin(f'{part}_URL').split('/')[-1]) for part in ('PYTHON', 'NUMPY')]
            with tarfile.open(fixture(inputs / 'python' / python[0]), 'w:gz') as archive:
                archive.add(license_path, f"python/lib/python{pin('PYTHON_VERSION').rsplit('.', 1)[0]}/LICENSE.txt")
            with zipfile.ZipFile(fixture(inputs / 'python' / python[1]), 'w') as archive:
                archive.writestr('numpy-2.dist-info/licenses/LICENSE.txt', 'numpy fixture')
                archive.writestr('numpy-2.dist-info/licenses/numpy/fft/LICENSE.md', 'fft fixture')
            for part, name in zip(('PYTHON', 'NUMPY'), python):
                digest = hashlib.sha256((inputs / 'python' / name).read_bytes()).hexdigest()
                helper = helper.replace(pin(f'{part}_SHA256'), digest)
            (repo / 'packaging/d4r-python.sh').write_text(helper, newline='\n')
            for name in ('LICENSE-APACHE', 'LICENSE-MIT', 'ext/llvm-project/llvm/LICENSE.TXT', 'LICENSE', 'COPYING'):
                fixture(inputs / 'source' / name)
            # Prebuilt L texture names keep the full flow from calling an emitter.
            names = ['rrlite_dec0_4x4']
            for mv in ('mvhi', 'mvlo'):
                for dynamic_range in ('hdr', 'ldr'):
                    names.append(f'rrlite_enc0_4x4_{mv}_{dynamic_range}')
                    names.extend(f'rrlite_post_{v}_{mv}_{dynamic_range}' for v in ('3_1', '3_2'))
            for prefix in ('gfx1101', 'accuracy/gfx1101'):
                for name in names:
                    fixture(inputs / 'tex' / prefix / (name + '.hsaco'))
                fixture(inputs / 'tex' / prefix / 'd4r-accuracy.txt', b'1\n')
            env = {k: v for k, v in os.environ.items() if not k.startswith('D4R_')}
            env.update(D4R_SKIP_BUILD='1', D4R_GPU_ARCHS='gfx1101', SOURCE_DATE_EPOCH='1700000000',
                       D4R_OPTISCALER=str(inputs / 'opti'), D4R_OPTISCALER_BUILD=str(inputs / 'opti-build'),
                       D4R_DLSS_DLLS=str(dlss),
                       D4R_ZLUDA_DIR=str(inputs / 'zluda'), D4R_VKD3D_DIR=str(inputs / 'vkd3d'),
                       D4R_ROCM_RUNTIME=str(inputs / 'rocm'), D4R_OPTISCALER_LICENSE=str(license_path),
                       D4R_ZLUDA_SRC=str(inputs / 'source'), D4R_VKD3D_SRC=str(inputs / 'source'),
                       D4R_PYTHON_DIR=str(inputs / 'python'),
                       D4R_BUNDLE_DLSS=str(dlss), D4R_BUNDLE_NGX=str(core), D4R_BUNDLE_TEX=str(inputs / 'tex'),
                       D4R_GLSLANG=str(inputs / 'glslang'), D4R_GLSLANG_LICENSE=str(license_path))
            version = (repo / 'packaging/VERSION').read_text().strip()
            configs = []
            # A compiled engine model: only d4r's shaders and marker may reach a zip.
            for name in ('input_k.spv', 'output_k.spv', 'exposure_k0.spv', 'exposure_k1.spv', 'enc0.spv',
                         'direct_origins.bin', 'weights.bin', 'offsets.bin', 'lut.bin', 'hipnet.bin', 'model.json'):
                fixture(inputs / 'engine' / name)
            env['D4R_BUNDLE_ENGINE'] = str(inputs / 'engine')
            for mode, bundled in itertools.product(('proxy', 'asi'), ('1', '0', 'installer')):
                with self.subTest(mode=mode, bundled=bundled):
                    env['D4R_BUNDLE_NVIDIA'] = bundled
                    env['D4R_INSTALL_MODE'] = mode
                    if mode == 'asi':
                        env.pop('D4R_OPTISCALER', None)
                    result = subprocess.run(bash(repo / 'scripts/package_release.sh', repo / 'dist'),
                                            env=env, text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    name = f'd4r-{version}' + ('-nonvidia' if bundled == '0' else '')
                    if mode == 'asi':
                        name += '-linux-asi'
                    with zipfile.ZipFile(repo / 'dist' / (name + '.zip')) as archive:
                        self.assertIsNone(archive.testzip())
                        if mode == 'proxy':
                            data = archive.read('OptiScaler.ini')
                            self.assert_routing(data)
                            cfg = configparser.ConfigParser()
                            cfg.read_string(data.decode())
                            self.assertEqual(cfg['FrameGen']['Enabled'], 'false')
                            self.assertEqual(cfg['fakenvapi']['UseFakenvapi'], 'false')
                            self.assertNotIn('d4r/d4r_nvapi64.dll', archive.namelist())
                            self.assertNotIn('d4r/fakenvapi.dll', archive.namelist())
                            self.assertIn('uninstall.sh', archive.namelist())
                            listed = dict(reversed(line.split('  ', 1)) for line in
                                          archive.read('d4r/package-files.sha256').decode().splitlines())
                            self.assertEqual(set(listed), set(archive.namelist()) - {'d4r/package-files.sha256'})
                            self.assertEqual(listed['uninstall.sh'], hashlib.sha256(archive.read('uninstall.sh')).hexdigest())
                            self.assertIn('d4r_boot.dll', archive.namelist())
                            sys.path.insert(0, str(ROOT / 'scripts'))
                            from pe_add_import import import_names
                            self.assertEqual(import_names(archive.read('dxgi.dll'))[0], 'd4r_boot.dll')
                            for dependency in ('d4r-features.py', 'licenses/XeSS-LICENSE.txt', 'source/optiscaler.json'):
                                self.assertIn('d4r/' + dependency, archive.namelist())
                            configs.append(data)
                            self.assertEqual(data, (repo / 'dist' / name / 'OptiScaler.ini').read_bytes())
                            # Providers retain upstream's v10 folder, including all FG implementations.
                            for ffx in ('OptiScaler/amd_fidelityfx_loader_dx12.dll', 'OptiScaler/amd_fidelityfx_upscaler_dx12.dll',
                                        'OptiScaler/amd_fidelityfx_framegeneration_dx12.dll',
                                        'OptiScaler/libxell.dll', 'OptiScaler/libxess_fg.dll',
                                        'OptiScaler/dlssg_to_fsr3_amd_is_better.dll',
                                        'OptiScaler/D3D12_OptiScaler/D3D12Core.dll',
                                        'd4r/licenses/FidelityFX-LICENSE.txt'):
                                self.assertIn(ffx, archive.namelist())
                        else:
                            self.assertNotIn('OptiScaler.ini', archive.namelist())
                            self.assertNotIn('dxgi.dll', archive.namelist())
                            # nothing imports the boot helper here: d4r.asi loads it from d4r/
                            self.assertNotIn('d4r_boot.dll', archive.namelist())
                            self.assertIn('d4r/d4r_boot.dll', archive.namelist())
                            self.assertIn('d4r/plugin.settings', archive.namelist())
                            self.assertEqual(archive.read('d4r.asi'), archive.read('d4r/nvngx.dll'))
                            self.assertIn('d4r/d4r_asi_install.py', archive.namelist())
                            if bundled != 'installer':
                                self.assertFalse(any(n.endswith('.py') and n not in ('d4r/d4r-features.py', 'd4r/d4r_asi_install.py')
                                                     and not n.startswith('d4r/fg/dlssg/') for n in archive.namelist()))
                            self.assertIn(b'ASI add-on', archive.read('d4r/README.txt'))
                            self.assertEqual({n.split('/')[0] for n in archive.namelist()}, {'d4r.asi', 'd4r', 'install.sh', 'uninstall.sh'})   # Windows has its own
                            # install.sh checks the package with this list, and an update removes what left it
                            listed = dict(reversed(line.split('  ', 1)) for line in
                                          archive.read('d4r/package-files.sha256').decode().splitlines())
                            self.assertEqual(set(listed), set(archive.namelist()) - {'d4r/package-files.sha256'})
                            # the core under its real name: OptiScaler knows vkd3d-proton's modules by theirs
                            for name in ('d3d12.dll', 'd3d12core.dll'):
                                self.assertIn(f'd4r/{name}', archive.namelist())
                                self.assertNotIn(b'd4r12core', archive.read(f'd4r/{name}'))
                            self.assertNotIn('d4r/d4r12core.dll', archive.namelist())
                        # the CUDA bridge is an ELF module, which current Wine loads only from a name ending in .so
                        self.assertEqual(archive.read('d4r/nvcuda.dll.so'), elf.read_bytes())
                        self.assertNotIn('d4r/nvcuda.dll', archive.namelist())
                        for part in ('nvngx.dll_dlssg_host.dll', 'layer/libVkLayer_nvxrt.so', 'layer/nvxrt_layer.json',
                                     'tools/dlssg-setup', 'translator/translate.py', 'source/host/dlssg_host.cpp', 'source/host/camera_fix.h',
                                     'source/host/hud_coverage.h'):
                            self.assertIn('d4r/fg/dlssg/' + part, archive.namelist())
                        # its own Python, whole, in every variant
                        self.assertEqual({n for n in archive.namelist() if n.startswith('d4r/python/')},
                                         {'d4r/python/' + n for n in python})
                        for part in python:
                            self.assertEqual(archive.read('d4r/python/' + part), (inputs / 'python' / part).read_bytes())
                        self.assertEqual(archive.read('d4r/d4r-python.sh').decode(), helper)
                        self.assertEqual(archive.read('d4r/licenses/Python-LICENSE.txt'), license_path.read_bytes())
                        self.assertIn('d4r/licenses/Python-LIBRARY-LICENSES.txt', archive.namelist())
                        for text in (b'numpy fixture', b'fft fixture'):
                            self.assertIn(text, archive.read('d4r/licenses/numpy-LICENSE.txt'))
                        self.assertNotIn(b'@NUMPY', archive.read('d4r/source/SOURCES.txt'))
                        kit = 'd4r/tools/models/'
                        self.assertEqual('d4r/tools/build-engine-models.sh' in archive.namelist(), bundled == 'installer')
                        if bundled == 'installer':
                            self.assertEqual(archive.read('d4r/tools/build-engine-models.sh'),
                                             (ROOT / 'packaging/build_engine_models.sh').read_bytes())
                            for executable in ('d4r/tools/build-engine-models.sh', kit + 'bin/glslangValidator'):
                                self.assertTrue((archive.getinfo(executable).external_attr >> 16) & 0o111)
                            for source in ('engine/compile_k.py', 'engine/test_k.py', 'engine/test_m.py',
                                           'engine/rr/test_layer.py', 'vulkan/ptx2glsl.py'):
                                self.assertEqual(archive.read(kit + source), (ROOT / source).read_bytes())
                            self.assertEqual(archive.read(kit + 'bin/glslangValidator'), validator.read_bytes())
                            self.assertEqual(archive.read('d4r/licenses/glslang-LICENSE.txt'), license_path.read_bytes())
                            self.assertIn(kit + 'bin/d3d12_dlss_harness.exe', archive.namelist())
                            self.assertFalse(any(n.endswith('.py') and n not in ('d4r/d4r-features.py', 'd4r/d4r_asi_install.py') and not n.startswith((kit, 'd4r/fg/dlssg/'))
                                                 for n in archive.namelist()))
                            self.assertNotIn(kit + 'engine/weights.bin', archive.namelist())
                            self.assertNotIn(kit + 'engine/test_unrelated.py', archive.namelist())
                        else:
                            self.assertFalse(any(n.startswith(kit) for n in archive.namelist()))
                        self.assertIn('d4r/nvngx.dll', archive.namelist())
                        self.assertNotIn('nvngx.dll', archive.namelist())
                        self.assertNotIn('d4r/_nvngx.dll', archive.namelist())
                        self.assertEqual('d4r/ngx/_nvngx.dll' in archive.namelist(), bundled == '1')
                        self.assertEqual('d4r/nvngx_dlss.dll' in archive.namelist(), bundled == '1')
                        engine = sorted(n for n in archive.namelist() if n.startswith('d4r/engine/'))
                        self.assertEqual(engine, ['d4r/engine/k/' + n for n in (
                            'README.txt', 'direct_origins.bin', 'enc0.spv', 'exposure_k0.spv', 'exposure_k1.spv',
                            'input_k.spv', 'output_k.spv')])
                        self.assertEqual(archive.read('d4r/d4r-check.sh'), (ROOT / 'packaging/d4r-check.sh').read_bytes())
            self.assertEqual(configs[0], configs[1])


class InstallCheckTests(unittest.TestCase):
    def test_selected_features_check_dependencies_and_router_recursion_guard(self):
        with tempfile.TemporaryDirectory() as temporary:
            game = Path(temporary)
            (game / 'd4r').mkdir()
            ini = ('[Libraries]\nNvngxPath=d4r\\nvngx.dll\nNvapiPath=d4r\\d4r_nvapi64.dll\n'
                   '[FrameGen]\nEnabled=true\nFGInput=dlssg\nFGOutput=xefg\n'
                   '[NvApi]\nOverrideNvapiDll=true\n[Hooks]\nUseNtdllHooks=false\n')
            (game / 'OptiScaler.ini').write_text(ini)
            def check():
                return subprocess.run(['sh', str(ROOT / 'packaging/d4r-check.sh'), temporary],
                                      capture_output=True, text=True).stdout
            output = check()
            self.assertIn('MISSING  libxess_fg.dll', output)
            self.assertIn('MISSING  fakenvapi.dll', output)
            for name in ('libxess_fg.dll', 'libxell.dll', 'fakenvapi.dll', 'd4r_nvapi64.dll'):
                (game / 'd4r' / name).touch()
            output = check()
            self.assertIn('ok       libxess_fg.dll (optional feature)', output)
            self.assertIn('ok       fakenvapi.dll (latency provider)', output)
            self.assertNotIn('requires Hooks.UseNtdllHooks=false', output)
            (game / 'OptiScaler.ini').write_text(ini.replace('UseNtdllHooks=false', 'UseNtdllHooks=true'))
            self.assertIn('requires Hooks.UseNtdllHooks=false', check())

    def test_routing_separate_from_file_presence(self):
        with tempfile.TemporaryDirectory() as temporary:
            game = Path(temporary) / 'game with spaces'
            for name in ('Game.exe', 'dxgi.dll', 'd3d12.dll', 'd3d12core.dll', 'd4r/nvngx.dll',
                         'd4r/nvcuda.dll.so', 'd4r/zluda/libcuda.so', 'd4r/d4r.ini', 'd4r/nvngx_dlss.dll',
                         'd4r/ngx/_nvngx.dll', 'd4r/rocm/lib/libamdhip64.so.7'):
                path = game / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            for value, good in ((r'd4r\nvngx.dll', True), ('./d4r/nvngx.dll', True),
                                *(() if WINDOWS else (('Z:' + str(game / 'd4r/nvngx.dll').replace('/', '\\'), True),)),
                                ('auto', False), ('d4r', False), (r'd4r\ngx\_nvngx.dll', False),
                                (r'C:\windows\system32\_nvngx.dll', False), ('', False)):
                with self.subTest(value=value):
                    setting = f'NvngxPath={value}\n' if value else ''
                    (game / 'OptiScaler.ini').write_bytes(
                        ('[Libraries]\nOptiDllPath=d4r\n' + setting).replace('\n', '\r\n').encode())
                    result = subprocess.run(['sh', str(ROOT / 'packaging/d4r-check.sh'), str(game)],
                                            text=True, capture_output=True)
                    self.assertIn('ok       d4r/nvngx.dll', result.stdout)
                    if good:
                        self.assertIn('OptiScaler NGX routing: NvngxPath=', result.stdout)
                        self.assertNotIn('CONFIG', result.stdout)
                    else:
                        self.assertIn('CONFIG', result.stdout)
                        self.assertIn('OptiDllPath alone can load system _nvngx.dll', result.stdout)
                        self.assertNotIn('checks passed', result.stdout)
                        self.assertNotEqual(result.returncode, 0)

    def test_section_and_duplicate_keys(self):
        for ini in ('[Other]\nNvngxPath=d4r\\nvngx.dll\n[Libraries]\nOptiDllPath=d4r\n',
                    '[Libraries]\nNvngxPath=d4r\\nvngx.dll\nnvngxpath=auto\n'):
            with tempfile.TemporaryDirectory() as temporary:
                game = Path(temporary)
                (game / 'd4r').mkdir()
                (game / 'OptiScaler.ini').write_text(ini)
                result = subprocess.run(['sh', str(ROOT / 'packaging/d4r-check.sh'), temporary],
                                        capture_output=True, text=True)
                self.assertIn('CONFIG', result.stdout)
                self.assertNotEqual(result.returncode, 0)

    def test_correct_routing_does_not_hide_missing_shim(self):
        with tempfile.TemporaryDirectory() as temporary:
            game = Path(temporary)
            (game / 'd4r').mkdir()
            (game / 'OptiScaler.ini').write_text('[Libraries]\nNvngxPath=d4r\\nvngx.dll\n')
            result = subprocess.run(['sh', str(ROOT / 'packaging/d4r-check.sh'), temporary],
                                    capture_output=True, text=True)
            self.assertIn('MISSING  d4r/nvngx.dll', result.stdout)
            self.assertIn('OptiScaler NGX routing: NvngxPath=', result.stdout)
            self.assertNotIn('checks passed', result.stdout)
            self.assertNotEqual(result.returncode, 0)

    def test_the_bridge_name_of_older_releases_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            game = Path(temporary)
            (game / 'd4r').mkdir()
            (game / 'OptiScaler.ini').write_text('[Libraries]\nNvngxPath=d4r\\nvngx.dll\n')
            def check():
                return subprocess.run(['sh', str(ROOT / 'packaging/d4r-check.sh'), temporary],
                                      capture_output=True, text=True).stdout
            self.assertRegex(check(), r'MISSING  \S*nvcuda\.dll\.so')
            (game / 'd4r/nvcuda.dll').touch()
            output = check()
            self.assertNotRegex(output, r'MISSING  \S*nvcuda')
            self.assertIn('older release', output)
            (game / 'd4r/nvcuda.dll.so').touch()
            self.assertNotIn('older release', check())

    @unittest.skipIf(WINDOWS, 'the Linux plugin')
    def test_plugin_route(self):
        with tempfile.TemporaryDirectory() as temporary:
            game = Path(temporary).resolve() / 'my game'
            d4r = game / 'OptiScaler/plugins/d4r'
            for name in ('Game.exe', 'dxgi.dll', 'd3d12.dll', 'd3d12core.dll', 'OptiScaler/plugins/d4r.asi'):
                (game / name).parent.mkdir(parents=True, exist_ok=True)
                (game / name).touch()
            for name in ('nvngx.dll', 'nvcuda.dll.so', 'd4r_boot.dll', 'zluda/libcuda.so', 'd4r.ini', 'nvngx_dlss.dll',
                         'ngx/_nvngx.dll'):
                (d4r / name).parent.mkdir(parents=True, exist_ok=True)
                (d4r / name).touch()
            shutil.copy2(ROOT / 'packaging/d4r-check.sh', d4r / 'd4r-check.sh')
            ini = ('[Plugins]\nLoadAsiPlugins=true\n[Hooks]\nHookOriginalNvngxOnly=true\n'
                   '[Upscalers]\nDx12Upscaler=d4r\nRRUpscaler=auto\n[Libraries]\nNvngxPath=auto\n')
            def check(*args, text=ini):   # without a folder it finds the game above itself, wherever it is run from
                (game / 'OptiScaler.ini').write_text(text)
                return subprocess.run(['sh', str(d4r / 'd4r-check.sh'), *map(str, args)], cwd=temporary,
                                      capture_output=True, text=True).stdout
            for args in ((), (game,)):
                with self.subTest(args=len(args)):
                    output = check(*args)
                    self.assertIn(f'd4r install in {game}\n', output)
                    self.assertIn(f'ok       ASI plugin: {game}/OptiScaler/plugins/d4r.asi', output)
                    self.assertIn('ok       d4r_boot.dll', output)
                    self.assertIn('ok       [Upscalers] dx12upscaler=d4r', output)
                    self.assertIn('note     [Upscalers] rrupscaler=auto', output)
                    self.assertIn('No Steam launch options are needed', output)
                    self.assertNotIn('CONFIG', output)
                    self.assertNotIn('NvngxPath', output)   # the plugin needs no NGX route
            self.assertIn('CONFIG   Set [Plugins] LoadAsiPlugins=true', check(text=ini.replace('AsiPlugins=true', 'AsiPlugins=false')))
            self.assertIn('CONFIG   Set [Hooks] HookOriginalNvngxOnly=true', check(text=ini.replace('NvngxOnly=true', 'NvngxOnly=auto')))
            fg = ini + '[FrameGen]\nEnabled=true\nFGInput=Upscaler\nFGOutput=DLSSG\n'
            self.assertRegex(check(text=fg), r'MISSING  \S.*fg/dlssg/nvngx_dlssg\.dll')
            native = ini + '[FrameGen]\nEnabled=false\nFGInput=nvngxfg\nFGOutput=nofg\n'   # the game's own DLSS-G
            self.assertRegex(check(text=native), r'MISSING  \S.*fg/dlssg/nvngx_dlssg\.dll')
            (d4r / 'fg/dlssg').mkdir(parents=True)
            (d4r / 'fg/dlssg/nvngx_dlssg.dll').touch()
            for text in (fg, native):
                self.assertIn('ok       DLSS Frame Generation', check(text=text))
            (d4r / 'd4r_boot.dll').unlink()
            self.assertRegex(check(), r'MISSING  \S.*d4r_boot\.dll')


if __name__ == '__main__':
    unittest.main()
