"""rt.hlsl's f32 -> f16 conversion (nvx_f32_to_f16_rne), its steps in numpy: round to nearest even, and nothing left for the
GPU's own (truncating) conversion to round. The shader itself was run over all 2^32 inputs on an RX 9070 XT without a
difference."""
import pathlib
import unittest

try:
    import numpy as np
except ImportError:
    np = None

RT = pathlib.Path(__file__).resolve().parents[1] / 'fg/dlssg/translator/rt.hlsl'


@unittest.skipIf(np is None, 'needs numpy')
class RtF16Test(unittest.TestCase):
    def inputs(self):
        # every sign and exponent with the mantissas around f16's steps and ties, and random ones
        low = np.array([0, 1, 0xfff, 0x1000, 0x1001, 0x1fff, 0x2000, 0x2fff, 0x3000, 0x3001, 0x7fefff, 0x7ff000, 0x7ff001,
                        0x7fffff, 0x400000, 0x3fffff, 0x400001] + [1 << b for b in range(23)] + [(3 << b) & 0x7fffff for b in range(22)],
                       np.uint32)
        low = np.concatenate([low, np.random.default_rng(1).integers(0, 1 << 23, 4096, np.uint32)])
        top = np.arange(512, dtype=np.uint32) << np.uint32(23)
        return (top[:, None] | low[None, :]).ravel()

    def test_rounds_to_nearest_even(self):
        text = RT.read_text(encoding='utf-8')
        for step in ('max(x & 0x7f800000u, 0x38800000u) + 0x06c00000u', 'precise float t = f + m;', 'precise float r = t - m;',
                     'ax >= 0x477ff000u ? big : asfloat((asuint(r) & 0x7fffffffu) | (x & 0x80000000u))'):
            self.assertIn(step, text)
        x = self.inputs()
        f = x.view(np.float32)
        with np.errstate(all='ignore'):
            m = (np.maximum(x & 0x7f800000, 0x38800000).astype(np.uint32) + np.uint32(0x06c00000)).view(np.float32)
            r = ((f + m) - m).view(np.uint32)
            r = ((r & 0x7fffffff) | (x & 0x80000000)).astype(np.uint32).view(np.float32)
            y = np.where((x & 0x7fffffff) >= 0x477ff000, f * np.float32(np.inf), r).astype(np.float32)
            half, want = y.astype(np.float16), f.astype(np.float16)
        nan = np.isnan(f)
        self.assertTrue(np.isnan(half[nan]).all())
        np.testing.assert_array_equal(half[~nan].view(np.uint16), want[~nan].view(np.uint16))
        np.testing.assert_array_equal(half[~nan].astype(np.float32), y[~nan])   # exact: no rounding left


if __name__ == '__main__':
    unittest.main()
