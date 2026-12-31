"""Where the D3D12 output filters read the previous picture (d3d12/post_m64.hlsl, post_x64.hlsl). Both cards' samplers
have 256 places between two texels. An error far below one of them goes to the same side in every frame of a slow move, and the
history adds it up: no short picture test sees it."""
from pathlib import Path
import re
import unittest

import numpy as np

ENGINE = Path(__file__).resolve().parents[1] / 'engine/d3d12'


def mad(a, b, c): return a * b + c
def add(a, b): return a + b


def expression(name, start):
    """the right side of a definition in a shader, up to the comma or the semicolon that ends it"""
    text = (ENGINE / name).read_text(encoding='utf-8')
    at = text.index(start) + len(start)
    depth, end = 0, at
    while depth or text[end] not in ',;':
        depth += (text[end] == '(') - (text[end] == ')')
        end += 1
    return text[at:end]


class MergedTapTests(unittest.TestCase):
    """Catmull-Rom's two middle weights in one read, at w2 / (w1 + w2) between their texels"""
    f = np.linspace(0, 1, 20001)
    w1, w2 = 1 + f * f * (1.5 * f - 2.5), f * (f * (2 - 1.5 * f) + 0.5)

    def check(self, place):
        self.assertLess(np.abs(place - self.w2 / (self.w1 + self.w2)).max(), 1e-4)     # (0.0011 let a scene at rest drift)

    def test_m_and_l(self):
        for name in ('post_m64.hlsl', 'post_x64.hlsl'):
            source = expression(name, 'const float2 mid = ')
            self.check(eval(source, {'mad': mad, 'ADD': add, 'w2': self.w2, 'w12': self.w1 + self.w2, 'base': 0.0, 'inv': 1.0,
                                     'place21': lambda v: v}))


def rtx_rcp(v):
    """rtx_rcp.h's rtxRcp with the header's own table"""
    text = (ENGINE / 'rtx_rcp.h').read_text(encoding='utf-8')
    table = [tuple(map(int, row)) for row in re.findall(r'\{(\d+), (-\d+), (\d+)\}', text)]
    assert len(table) == 128
    bits = int(np.float32(v).view(np.uint32))
    low = bits & 0xffff
    half = low >> 1
    square = sum(1 << (i + j) for i in range(15) for j in range(14 - i, 15) if half >> i & half >> j & 1)
    a, b, c = table[bits >> 16 & 127]
    return np.float32(np.ldexp(np.float32((a + b * low + c * (square >> 15)) >> 15), 103 - (bits >> 23)))


class SizeTests(unittest.TestCase):
    def test_the_filters_take_the_runtimes_reciprocal(self):
        # a shader's own 1.0 / size is a last place short on an AMD card for some sizes (3840)
        for name in ('post_m64.hlsl', 'post_x64.hlsl'):
            self.assertEqual(expression(name, 'invSize = '), 'p.rcpHi', name)
        self.assertIn('rcpHi[2] = {rtxRcp(float(e.hw)), rtxRcp(float(e.hh))}',
                      (ENGINE / 'runtime_m_d3d12.cpp').read_text(encoding='utf-8'))

    def test_the_reciprocal_is_within_a_last_place(self):
        for size in range(64, 16385):
            exact = np.float32(1 / size)
            self.assertLessEqual(abs(int(rtx_rcp(size).view(np.int32)) - int(exact.view(np.int32))), 1, size)


class PlaceTests(unittest.TestCase):
    """an NVIDIA card cuts the coordinate to 21 binary places and takes the nearest step, halves up; AMD's nearest step, halves to even"""
    def test_steps_are_nvidias(self):
        for name in ('post_m64.hlsl', 'post_x64.hlsl'):
            self.assertTrue(expression(name, 'const float2 mid = ').startswith('place21('), name)
        body = re.search(r'float2 place21\(float2 uv\) \{ return (.*); \}', (ENGINE / 'rtx_texture.hlsli').read_text(encoding='utf-8')).group(1)
        for size in (1620, 2160, 2880, 3240, 3840, 5760):       # 1.5 times 1080p, 1440p and 4K
            same, off, off_before = [], [], []
            for part in np.arange(0.005, 1, 0.01):
                x = np.arange(size, dtype=np.float32) + np.float32(0.5) + np.float32(part)
                uv = (x * rtx_rcp(size)).astype(np.float32)
                wide = uv.astype(np.float64)
                nvidia = np.floor((np.floor(wide * 2 ** 21) / 2 ** 21 * size - 0.5) * 256 + 0.5)
                amd = lambda v: np.rint((v.astype(np.float32).astype(np.float64) * size - 0.5) * 256)
                now = amd(eval(body, {'mad': mad, 'floor': np.floor, 'uv': wide}))
                same.append(np.mean(now == nvidia)); off.append(np.mean(now - nvidia)); off_before.append(np.mean(amd(uv) - nvidia))
            self.assertGreater(np.mean(same), 0.98, size)        # (0.68 to 0.92 without)
            self.assertLess(abs(np.mean(off)), 0.02, size)
            self.assertGreater(np.mean(off_before), 0.05, size)    # steps of 1 / 256 to one side


if __name__ == '__main__':
    unittest.main()
