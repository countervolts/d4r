"""Integer fetches outside an image read the nearest texel inside it, as NGX's clamped textures do."""
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'engine' / 'rr'), str(ROOT / 'engine' / 'd3d12')]
import rr2_pixel_opt  # noqa: E402

CLAMPED = 'texelFetch(t, clamp(c, ivec2(0), textureSize(t, 0) - 1), 0)'


class RrEdgeFetchTests(unittest.TestCase):
    def test_translated_kernels_clamp(self):
        source = (ROOT / 'engine/rr/ptx2rr.py').read_text()
        fetch = re.search(r'^vec4 fetch0\(sampler2D t, ivec2 c\).*$', source, re.M)[0]
        self.assertIn(CLAMPED, fetch)
        # the D3D12 build keeps it: Texture.Load alone would return zero there
        shader = '#include "rr_wmma.hlsli"\n' + fetch + '\n'
        self.assertIn(CLAMPED, rr2_pixel_opt.optimize(shader, 'post'))

    def test_output_filter_clamps_its_motion_fetches(self):
        source = (ROOT / 'engine/rr/rr2_post64.comp').read_text()
        self.assertRegex(source, r'const ivec2 at = clamp\(ivec2\(floor\(src\)\), ivec2\(0\), ivec2\(PI\(168\), PI\(172\)\) - 1\);')
        self.assertEqual(len(re.findall(r'texelFetch\(MV(?:03|2), at, 0\)', source)), 2)
