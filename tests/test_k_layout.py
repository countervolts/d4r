"""K's D3D12 layers: the RDNA 4 kernels (layer_k_t*.hlsl) only for an RDNA 4 package (issue #75)."""
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
spec = importlib.util.spec_from_file_location('compile_k', ROOT / 'engine/compile_k.py')
compile_k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compile_k)


class KLayoutTests(unittest.TestCase):
    def test_rdna4_targets_take_the_gfx12_kernels(self):
        for arch in ('gfx1200', 'gfx1201'):
            self.assertTrue(compile_k.gfx12_layout(arch), arch)

    def test_rdna3_and_older_targets_take_the_portable_layers(self):
        for arch in ('gfx1100', 'gfx1101', 'gfx1102', 'gfx1103', 'gfx1150', 'gfx1151', 'gfx1030'):
            self.assertFalse(compile_k.gfx12_layout(arch), arch)

    def test_an_unknown_target_keeps_the_gfx12_build(self):
        """The runtime keeps such a package's DXIL network off other GPUs (runtime_d3d12.cpp, d3d12_k_layout.bin)."""
        self.assertTrue(compile_k.gfx12_layout(''))

    def test_the_runtime_reads_the_marker_compile_k_writes(self):
        source = (ROOT / 'engine/compile_k.py').read_text()
        runtime = (ROOT / 'engine/d3d12/runtime_d3d12.cpp').read_text()
        self.assertIn("b'D4RKLY01' + (b'gfx12\\0\\0\\0' if gfx12 else b'portable')", source)
        self.assertIn('"D4RKLY01portable", 16', runtime)
        self.assertIn('d3d12_k_layout.bin', runtime)

    def test_portable_packages_say_that_their_relu_is_right_on_rdna3(self):
        """A package without the marker must not run its DXIL network by default on RDNA 3."""
        source = (ROOT / 'engine/compile_k.py').read_text(encoding='utf-8')
        runtime = (ROOT / 'engine/d3d12/runtime_d3d12.cpp').read_text(encoding='utf-8')
        shim = (ROOT / 'tools/d4r_nvngx_shim_native_d3d12.cpp').read_text(encoding='utf-8')
        self.assertIn("(output / 'd3d12_k_relu.bin').write_bytes(b'D4RKRL01')", source)
        self.assertIn('"D4RKRL01", 8', runtime)
        self.assertIn('AmdGeneration::Rdna3 && !model->portableRelu()', shim)

    def test_the_relu_covers_every_register(self):
        """RDNA 3 keeps a binary16 accumulator in eight registers, RDNA 4 in four: clearing the rest wipes RDNA 3's."""
        source = (ROOT / 'engine/d3d12/coopmat_ags.hlsli').read_text(encoding='utf-8')
        body = source[source.index('D4rAcc d4rReluAcc(D4rAcc a)'):].split('\n}', 1)[0]
        self.assertEqual(re.findall(r'i < (\d+)', body), ['8'])
        self.assertNotIn('= 0u', body)

    def test_the_installer_passes_the_gpu_target(self):
        builder = (ROOT / 'packaging/build_engine_models.py').read_text()
        self.assertIn("'--gpu-arch', self.arch", builder)   # (Builder.arch: what hip_device_only() read)
        self.assertIn('b.arch = arch', builder)


class KInt8EnvTests(unittest.TestCase):
    def test_standalone_qk_is_rejected_before_compiling(self):
        """K_I8_QK builds on the int8 QKV/WO package; standalone K_I8_QK=1 must fail with a clear message."""
        base = {k: v for k, v in __import__('os').environ.items()
                if not k.startswith(('K_DEFS_', 'K_I8_', 'K_DOT2_', 'K_HIST_'))}
        with tempfile.TemporaryDirectory() as temporary:
            command = [sys.executable, str(ROOT / 'engine/compile_k.py'),
                       str(Path(temporary) / 'missing-model'), str(Path(temporary) / 'missing-lut.bin'),
                       str(Path(temporary) / 'out')]
            for flags in (dict(K_I8_QK='1'), dict(K_I8_QK='1', K_I8_QKV='1'), dict(K_I8_QK='1', K_I8_WO='1')):
                with self.subTest(flags=flags):
                    result = subprocess.run(command, env=dict(base, **flags), capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('K_I8_QK=1 requires K_I8_QKV=1 and K_I8_WO=1', result.stderr)
            # The supported combined configuration passes the guard and reaches model loading.
            result = subprocess.run(command, env=dict(base, K_I8_QKV='1', K_I8_WO='1', K_I8_QK='1'),
                                    capture_output=True, text=True)
            self.assertNotIn('K_I8_QK=1 requires', result.stderr)
            self.assertIn('missing-model', result.stderr)


class WindowsLlvmPatchTests(unittest.TestCase):
    """patches/zluda-llvm/0002 is patches/zluda/0009's LLVM part, with the submodule prefix removed (issue #68)."""

    @staticmethod
    def llvm_files(text, prefix):
        return re.findall(r'^\+\+\+ b/' + re.escape(prefix) + r'(\S+)', text, re.M)

    def test_the_windows_llvm_patch_matches_0009(self):
        whole = (ROOT / 'patches/zluda/0009-ray-reconstruction-ptx.patch').read_text()
        windows = (ROOT / 'patches/zluda-llvm/0002-strict-fdiv-and-sinking.patch').read_text()
        self.assertEqual(self.llvm_files(whole, 'ext/llvm-project/'), self.llvm_files(windows, ''))
        hunks = lambda text: [l for l in text.splitlines() if l[:1] in '+- @' and not l.startswith(('+++', '---'))]
        start = whole.index('--- a/ext/llvm-project/')
        end = whole.find('\n--- a/', whole.rindex('+++ b/ext/llvm-project/'))
        self.assertEqual(hunks(whole[start:end if end >= 0 else len(whole)]), hunks(windows))

    def test_the_windows_source_step_leaves_the_submodule_to_zluda_llvm(self):
        script = (ROOT / 'scripts/windows/prepare-zluda-source.ps1').read_text()
        self.assertEqual(script.count("--exclude='ext/llvm-project/*'"), 2)


if __name__ == '__main__':
    unittest.main()
