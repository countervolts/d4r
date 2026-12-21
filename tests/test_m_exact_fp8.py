"""Preset M/L's Linux FP8 layers. D4R_RUN_GPU_TESTS=1 also compares both builds of enc1 on RDNA4."""
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
sys.path.insert(0, str(ENGINE))
import compile_m


class ExactFp8Tests(unittest.TestCase):
    def test_activation_table(self):
        # Reference from gelu1 + CL8 + floate4m3_t on gfx1201, indexed by all 65536 uint16 bit patterns.
        reference = '6bdfbf7e98f6a0c59d7defbd5341edd7623e9a5fad43922e29c7fbe233d83f9d'
        weights = [np.arange(256, dtype=np.uint8), np.zeros(64, dtype=np.uint8)]
        with patch.object(compile_m, 'EXACT_FP8', False):
            plain = compile_m.fp8_blob(weights)
        with patch.object(compile_m, 'EXACT_FP8', True):
            packed = compile_m.fp8_blob(weights)
        np.testing.assert_array_equal(plain, np.concatenate(weights))
        np.testing.assert_array_equal(packed[:-65536], plain)
        self.assertEqual(hashlib.sha256(packed[-65536:].tobytes()).hexdigest(), reference)

    @unittest.skipUnless(os.environ.get('D4R_RUN_GPU_TESTS') == '1', 'opt-in RDNA4 Vulkan test')
    def test_shifted_encoder(self):
        # Exercise unequal components in each FP8 pair, including the patch merge and partial edge windows.
        rng = np.random.default_rng(42)
        width, height, shift = 26, 18, 2
        channels, heads, merged, _ = compile_m.mm.LAYERS['enc1']

        def matrix(*shape):
            return rng.integers(-8, 9, shape) / 64.0  # exactly representable e4m3 weights

        tensors = dict(g1=rng.uniform(.5, 1.5, channels), g2=rng.uniform(.5, 1.5, channels),
                       bo=matrix(channels), b2=matrix(channels), wo=matrix(32 * heads, channels),
                       q=matrix(heads, channels, 32), v=matrix(heads, channels, 32), bias=matrix(heads, 16, 16),
                       w1=matrix(channels // 8, channels, 32), w2=matrix(channels // 8, 32, channels),
                       b1=matrix(channels // 8, 32), merge_w=matrix(4 * channels, merged), merge_b=matrix(merged))
        offsets, w8, w16 = compile_m.pack_layer(tensors, 'enc1')
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            subprocess.run([os.environ.get('CXX', 'c++'), '-O2', ENGINE / 'evk.cpp', '-lvulkan', '-o', work / 'evk'], check=True)
            (work / 'params').write_bytes(struct.pack('<4i72I', width, height, shift, shift, *offsets))
            w16.tofile(work / 'w16')
            data = rng.integers(0, 68, (height, width, channels), dtype=np.uint8)
            data[:, :, 1::2] |= 128
            data.tofile(work / 'input')
            (work / 'skip').write_bytes(bytes(64))

            def run(optimized):
                with patch.object(compile_m, 'EXACT_FP8', optimized), patch.object(compile_m, 'SHADERS', {'enc1': 'enc1'}):
                    compile_m.fp8_blob([w8]).tofile(work / 'w8')
                    compile_m.compile_fp8_layers(work)
                subprocess.run([work / 'evk', 'enc1.spv', str((width + shift + 7) // 8), str((height + shift + 7) // 8),
                                '1', 'in:0=params', 'in:1=w8', 'in:2=w16', 'in:3=input', 'in:4=skip',
                                f'out:5=tokens:{width * height * channels}', f'out:6=merge:{width * height * merged // 4}'],
                               cwd=work, check=True)
                return [(work / f).read_bytes() for f in ('tokens', 'merge')]

            expected, actual = run(False), run(True)
            for ref, got in zip(expected, actual):
                self.assertGreater(len(set(ref)), 16)
                np.testing.assert_array_equal(np.frombuffer(got, np.uint8), np.frombuffer(ref, np.uint8))


if __name__ == '__main__':
    unittest.main()
