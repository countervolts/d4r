"""K's hip/ folder takes the accuracy build for the five deep layers whose accuracy build costs no speed."""
import importlib.util
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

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

    def test_an_unknown_layer_is_refused(self):
        os.environ['D4R_K_ROUNDED_LAYERS'] = 'enc9'
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                package(Path(temporary), 'gfx1101')


if __name__ == '__main__':
    unittest.main()
