"""fg/dlssg on native Windows: glsl2hlsl.py's forms for T1 and DXIL-route kernels.

No NVIDIA code: the snippets are written here."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FG = ROOT / 'fg/dlssg'
sys.path.insert(0, str(FG / 'translator'))
import glsl2hlsl  # noqa: E402


class Forms(unittest.TestCase):
    def test_view_store_with_a_load_in_its_value(self):
        self.assertEqual(glsl2hlsl.rewrite_view('smh[o + 1u] = f(smh[o]) - smh[smh[2u]];', 'smh', 'smh'),
                         'nvx_smh_st(o + 1u, f(nvx_smh_ld(o)) - nvx_smh_ld(nvx_smh_ld(2u)));')

    def test_clustered_operations(self):
        self.assertEqual(glsl2hlsl.clustered_ops('s = subgroupClusteredAdd(vec2(a, g(b)), 16);'),
                         's = nvx_clustered_add16(vec2(a, g(b)));')
        self.assertEqual(glsl2hlsl.clustered_ops('b = subgroupClusteredOr(b, 8u);'), 'b = nvx_clustered_or8(b);')
        with self.assertRaises(glsl2hlsl.Err):
            glsl2hlsl.clustered_ops('subgroupClusteredAdd(x, n)')

    def test_array_constructor_and_file_scope_variables(self):
        self.assertEqual(glsl2hlsl.array_ctors('const uint C[2] = uint[2](4u, f(1u));'), 'const uint C[2] = { 4u, f(1u) };')
        self.assertEqual(glsl2hlsl.static_globals('uint a;\nvoid f() {\n    uint b;\n}'), 'static uint a;\nvoid f() {\n    uint b;\n}')

    def test_unconverted_glsl_is_an_error(self):
        with self.assertRaises(glsl2hlsl.Err):
            glsl2hlsl.convert_body('void main() {\n    x = subgroupShuffleXor(x, 1u);\n}\n')

    def test_wave_size_is_the_hosts(self):
        self.assertIn('[WaveSize(NVX_WAVE)]', glsl2hlsl.ENTRY)


if __name__ == '__main__':
    unittest.main()
