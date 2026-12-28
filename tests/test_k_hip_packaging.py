"""K's hip/ folder takes the accuracy build for the five deep layers whose accuracy build costs no speed."""
import importlib.util
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine'))
spec = importlib.util.spec_from_file_location('compile_k', ROOT / 'engine/compile_k.py')
compile_k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compile_k)

ORDER = compile_k.HIP_ORDER
KERNEL = compile_k.HIP_KERNEL


def write_capture(capture):
    """One captured launch per layer, all eleven weight blobs back to back in one allocation (as NGX uploads them)."""
    base, blob = 0x10000, 128
    allocation = capture / 'alloc-0.bin'
    for index, name in enumerate(ORDER):
        launch = capture / 'replay' / f'replay-{index}-{KERNEL.format(name)}'
        launch.mkdir(parents=True)
        arguments = bytearray(80)
        struct.pack_into('<Q', arguments, 64, base + index * blob)
        (launch / 'args.bin').write_bytes(bytes(arguments))
        (launch / 'manifest.txt').write_text(f'alloc 0 0x{base:x}\n')
        (launch / 'alloc-0.bin').write_bytes(bytes(blob * len(ORDER)))
    return allocation


def write_kernels(directory, tag):
    directory.mkdir(parents=True)
    for name in ORDER:
        (directory / f'{KERNEL.format(name)}.hsaco').write_bytes(f'{tag}:{name}'.encode())


def package(root, arch, with_accuracy=True):
    kernels = root / 'kernels' / arch
    write_kernels(kernels, 'fast')
    accuracy = None
    if with_accuracy:
        accuracy = root / 'kernels' / 'accuracy' / arch
        write_kernels(accuracy, 'accuracy')
    capture = root / 'capture'
    write_capture(capture)
    output = root / 'out'
    output.mkdir()
    compile_k.package_hip(output, kernels, capture, accuracy)
    return output


def read(output, folder, name):
    return (output / folder / f'{KERNEL.format(name)}.hsaco').read_text()


def write_dec0_variants(directory):
    """dec0 with the compact head and with the packed one, as kernels/build.sh adds them to the fast set"""
    for suffix in ('_h32', '_packed'):
        (directory / f'{KERNEL.format("dec0")}{suffix}.hsaco').write_bytes(f'fast:dec0{suffix}'.encode())


class HipPackagingTests(unittest.TestCase):
    def setUp(self):
        self._saved = os.environ.pop('D4R_K_ROUNDED_LAYERS', None)

    def tearDown(self):
        os.environ.pop('D4R_K_ROUNDED_LAYERS', None)
        if self._saved is not None:
            os.environ['D4R_K_ROUNDED_LAYERS'] = self._saved

    def test_rdna3_takes_the_accuracy_build_for_the_deep_layers_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = package(Path(temporary), 'gfx1101')
            for name in ORDER:
                expected = 'accuracy' if name in ('enc3', 'enc4', 'dec5', 'dec4', 'dec3') else 'fast'
                self.assertEqual(read(output, 'hip', name), f'{expected}:{name}', name)
                self.assertEqual(read(output, 'hip-accuracy', name), f'accuracy:{name}', name)

    def test_the_shallow_layers_keep_the_fast_build(self):
        """enc0-2 and dec0-2 cost +0.007 .. +0.032 ms each in accuracy form: they must stay fast."""
        with tempfile.TemporaryDirectory() as temporary:
            output = package(Path(temporary), 'gfx1100')
            for name in ('enc0', 'enc1', 'enc2', 'dec2', 'dec1', 'dec0'):
                self.assertEqual(read(output, 'hip', name), f'fast:{name}')

    def test_other_architectures_are_not_changed(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = package(Path(temporary), 'gfx1030')
            for name in ORDER:
                self.assertEqual(read(output, 'hip', name), f'fast:{name}')

    def test_without_an_accuracy_set_everything_is_fast(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = package(Path(temporary), 'gfx1101', with_accuracy=False)
            for name in ORDER:
                self.assertEqual(read(output, 'hip', name), f'fast:{name}')
            self.assertFalse((output / 'hip-accuracy').exists())

    def test_the_environment_overrides_the_list(self):
        os.environ['D4R_K_ROUNDED_LAYERS'] = 'enc4, dec0'
        with tempfile.TemporaryDirectory() as temporary:
            output = package(Path(temporary), 'gfx1101')
            for name in ORDER:
                expected = 'accuracy' if name in ('enc4', 'dec0') else 'fast'
                self.assertEqual(read(output, 'hip', name), f'{expected}:{name}', name)

    def test_an_empty_override_packages_the_fast_build_everywhere(self):
        os.environ['D4R_K_ROUNDED_LAYERS'] = ''
        with tempfile.TemporaryDirectory() as temporary:
            output = package(Path(temporary), 'gfx1101')
            for name in ORDER:
                self.assertEqual(read(output, 'hip', name), f'fast:{name}')

    def test_the_dec0_variants_go_into_the_fast_folder_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = package(root, 'gfx1101')
            fast, accuracy = root / 'kernels/gfx1101', root / 'kernels/accuracy/gfx1101'
            write_dec0_variants(fast)
            compile_k.package_hip(output, fast, root / 'capture', accuracy)
            for suffix in ('_h32', '_packed'):
                name = f'{KERNEL.format("dec0")}{suffix}.hsaco'
                self.assertEqual((output / 'hip' / name).read_text(), f'fast:dec0{suffix}')
                self.assertFalse((output / 'hip-accuracy' / name).exists())

    def test_the_dec0_variants_leave_with_the_fast_dec0(self):
        """A package made over an older one must not keep a dec0 that does not belong to its kernels."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = package(root, 'gfx1101')
            fast, accuracy = root / 'kernels/gfx1101', root / 'kernels/accuracy/gfx1101'
            names = [f'{KERNEL.format("dec0")}{suffix}.hsaco' for suffix in ('_h32', '_packed')]
            write_dec0_variants(fast)
            compile_k.package_hip(output, fast, root / 'capture', accuracy)
            os.environ['D4R_K_ROUNDED_LAYERS'] = 'dec0'
            compile_k.package_hip(output, fast, root / 'capture', accuracy)
            self.assertEqual([name for name in names if (output / 'hip' / name).exists()], [])
            os.environ['D4R_K_ROUNDED_LAYERS'] = ''
            compile_k.package_hip(output, fast, root / 'capture', accuracy)
            self.assertEqual([name for name in names if (output / 'hip' / name).exists()], names)
            for name in names:
                (fast / name).unlink()
            compile_k.package_hip(output, fast, root / 'capture', accuracy)
            self.assertEqual([name for name in names if (output / 'hip' / name).exists()], [])

    def test_the_packed_head_brings_an_output_stage_for_every_store(self):
        """The runtime takes the packed dec0 only when each output stage of the package has its _packed twin."""
        stores = [store for _, store in compile_k.OUTPUT_STORES]
        for ldr, suffixes in ((False, ('', '_lin50', '_lin100')), (True, ('',))):
            with tempfile.TemporaryDirectory() as temporary, mock.patch.object(compile_k.shader_pool, 'run') as run:
                output = Path(temporary)
                (output / 'hip').mkdir()
                expected = {f'{store}{suffix}_packed.spv' for store in stores for suffix in suffixes}
                for name in expected:
                    (output / name).write_bytes(b'stale')
                compile_k.packed_stages(output, ldr, ['-DHIST_PLANAR=1'])
                run.assert_not_called()
                self.assertEqual(list(output.glob('*_packed.spv')), [])
                (output / 'hip' / f'{KERNEL.format("dec0")}_packed.hsaco').write_bytes(b'kernel')
                compile_k.packed_stages(output, ldr, ['-DHIST_PLANAR=1'])
                commands = [call.args[0] for call in run.call_args_list]
                self.assertEqual({Path(command[-1]).name for command in commands}, expected)
                self.assertEqual(len(commands), len(expected))
                for command in commands:
                    self.assertIn('-DK_PACKED_HEAD=1', command)
                    self.assertIn('-DHIST_PLANAR=1', command)
                    self.assertEqual('-DLDR=1' in command, ldr)
                    self.assertEqual(any(flag.startswith('-DLIN_BLEND=') for flag in command), '_lin' in command[-1])

    def test_an_unknown_layer_is_refused(self):
        os.environ['D4R_K_ROUNDED_LAYERS'] = 'enc9'
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                package(Path(temporary), 'gfx1101')


if __name__ == '__main__':
    unittest.main()
