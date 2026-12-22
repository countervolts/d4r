"""d3d12/expand_m_planes.hlsl against dec0_m.comp, for every binary16 value: the FP8 rounding on packed binary16 and the
activation tables m_d3d12_build.py makes for it; and the tokens' conversion for every FP8 code. No GPU and no compiler
needed."""
from pathlib import Path
import re
import sys
import unittest

import numpy as np

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
sys.path.insert(0, str(ENGINE))
import m_d3d12_build

F, H, U = np.float32, np.float16, np.uint32


def half(bits): return bits.astype(np.uint16).view(H).astype(F)


class ExpandTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        text = m_d3d12_build.activation_tables()
        cls.tables = {name: np.array([int(x, 16) for x in re.findall(r'0x([0-9a-f]{8})u', values)], U)
                      for name, values in re.findall(r'uint (\w+)\[512\] = \{(.*?)\};', text)}
        entries = re.findall(r'uvec2\(0x([0-9a-f]{8})u, 0x([0-9a-f]{8})u\)', (ENGINE / 'activation_m.glsl').read_text())
        activation = np.array([[int(x, 16), int(y, 16)] for x, y in entries], U)
        values = np.arange(65536, dtype=np.uint16).view(H)
        cls.values = values = values[~np.isnan(values)]
        # dec0_m.comp: fp8_soft.glsl e4m3GridF32 on the f32 value, then activation_m.glsl actIndex
        v = np.clip(values.astype(F), F(-448), F(448))
        t = np.maximum((v.view(U) & 0x7f800000) | 0x400000, (121 << 23) | 0x400000).astype(U).view(F).astype(np.float64)
        grid = (t * -1048576 + (t * 1048576 + v).astype(F)).astype(F)
        cls.reference = bits = grid.astype(H).view(np.uint16).astype(U)
        magnitude = bits & 32767
        index = ((bits >> 8) & 128) | np.where(magnitude >= 0x2400, (magnitude >> 7) - 64, np.rint(np.abs(grid) * 512)).astype(U)
        cls.sigmoid, cls.tanh, cls.gate = activation[index, 0] & 0xffff, activation[index, 0] >> 16, activation[index, 1]
        # expand_m_planes.hlsl grid(): v + M - M in binary16; the table place is the result's bits from bit 7
        v = np.minimum(np.maximum(values, H(-448)), H(448))
        m = (np.maximum(v.view(np.uint16) & 0x7c00, 9 << 10) + 0x1e00).astype(np.uint16).view(H)
        cls.grid = ((v + m).astype(H) - m).view(np.uint16).astype(U)
        cls.place = cls.grid >> 7

    def test_tokens(self):
        # RDNA 3 multiplies the tokens as binary16. Both shaders convert the codes themselves (fp8Pair, fp8_soft.glsl
        # e4m3Unpack4): AGS's conversion from FP8 matrices returns the codes as they are there
        code = np.array([c for c in range(256) if c & 127 != 127], U)
        exponent, mantissa = (code >> 3 & 15).astype(int), (code & 7).astype(np.float64)
        value = np.where(exponent > 0, (1 + mantissa / 8) * 2.0 ** (exponent - 7), mantissa / 8 * 2.0 ** -6)
        value = np.where(code & 128, -value, value)
        high = code << 8
        pair = half(high >> 1 & 0x3f80 | high & 0x8000) * F(256)
        unpacked = half((code & 0x80) << 8 | (code & 0x7f) << 7) * F(256)
        np.testing.assert_array_equal(pair.astype(H).astype(np.float64), value)
        np.testing.assert_array_equal(unpacked.astype(H).astype(np.float64), value)
        shader = (ENGINE / 'd3d12' / 'expand_m_planes.hlsl').read_text()
        product = (ENGINE / 'dec0_m.comp').read_text().split('#elif defined(D4R_HLSL) && D4R_M_EXPAND_F16')[1]
        self.assertIn('e4m3Unpack4(matrixShared[w])', product)
        self.assertNotIn('fp8Halves(matrixShared', product)
        self.assertNotIn('MatrixB8', shader)

    def test_grid(self):
        np.testing.assert_array_equal(self.grid, self.reference)
        self.assertFalse((self.grid & 127).any())

    def test_activations(self):
        np.testing.assert_array_equal(self.tables['SIGMOID'][self.place] & 0xffff, self.sigmoid)
        np.testing.assert_array_equal(self.tables['TANH'][self.place], self.tanh)
        np.testing.assert_array_equal(self.tables['GATE'][self.place] & 0xffff, self.gate)

    def test_derived_halves(self):
        np.testing.assert_array_equal(half(self.tables['GATE'][self.place] >> 16), (F(1) - half(self.gate)).astype(H).astype(F))
        level = np.floor(half(self.sigmoid) * F(255) + F(0.5))
        np.testing.assert_array_equal(np.rint(half(self.tables['SIGMOID'][self.place] >> 16) * F(255)), level)

    def test_feature_store(self):
        x = np.abs(self.values[np.abs(self.values) <= H(1.002)]).astype(F)      # what the blend can give
        bounded = np.floor(np.clip(x, 0, 1) * F(127) + F(0.5))
        np.testing.assert_array_equal(np.floor((x.astype(np.float64) * 127 + 0.5).astype(F)), bounded)


if __name__ == '__main__':
    unittest.main()
