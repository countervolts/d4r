"""RDNA 4 transforms of the DXIL route's DLSS-G Lite kernels (fg/dlssg/translator/rdna4_opt.py, issue #88)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'fg' / 'dlssg' / 'translator'))
import rdna4_opt  # noqa: E402

ENTRY = ('// dxc: -T cs_6_6 -E main\n#include "rt.hlsl"\nvoid nvx_main() {\n}\n'
         '[RootSignature(NVX_RS)]\n[numthreads(NVX_BX * NVX_BY * NVX_BZ, 1, 1)]\n[WaveSize(NVX_WAVE)]\n'
         'void main(uint3 nvx_g : SV_GroupID, uint nvx_i : SV_GroupIndex)\n{\n    nvx_gid = nvx_g;\n'
         '    nvx_lid = uint3(nvx_i % NVX_BX, (nvx_i / NVX_BX) % NVX_BY, nvx_i / (NVX_BX * NVX_BY));\n'
         '    nvx_main();\n}\n')


class Rdna4OptTest(unittest.TestCase):
    def test_other_kernels_untouched(self):
        self.assertEqual(rdna4_opt.apply('deadbeef_Kernel_Other', ENTRY), (ENTRY, None))

    def test_blend_candidates_2d_wave64(self):
        out, missed = rdna4_opt.apply('aff0f846_Kernel_BlendCandidatesFGLite.hw', ENTRY)
        self.assertIsNone(missed)
        self.assertIn('[numthreads(NVX_BX, NVX_BY, NVX_BZ)]', out)
        self.assertIn('[WaveSize(64)]', out)
        self.assertIn('uint3 nvx_l : SV_GroupThreadID', out)
        self.assertIn('nvx_lid = nvx_l;', out)

    def test_changed_source_keeps_generated_text(self):
        changed = ENTRY.replace('[WaveSize(NVX_WAVE)]', '[WaveSize(64)]')
        out, missed = rdna4_opt.apply('aff0f846_Kernel_BlendCandidatesFGLite.hw', changed)
        self.assertEqual(out, changed)
        self.assertIn('wave64', missed)

    def test_fast_only_transforms_wait_for_nvx_hlsl_fast(self):
        for name in ('7947c805_Kernel_DownsampleRGBAndEstimateUIFused', '7185c71d_Kernel_Prev2CurrUnpackPull'):
            self.assertEqual(rdna4_opt.apply(name, ENTRY, fast=False), (ENTRY, None), name)
        # without it the scatter keeps its generated source, only as wave64 (exact)
        out, missed = rdna4_opt.apply('2b9970f9_Kernel_EstimateIntermMvecsScatter', ENTRY, fast=False)
        self.assertIsNone(missed)
        self.assertEqual(out.replace('#undef NVX_WAVE\n#define NVX_WAVE 64\n', ''), ENTRY)
        out, missed = rdna4_opt.apply('2b9970f9_Kernel_EstimateIntermMvecsScatter', ENTRY, fast=True)
        self.assertIsNone(missed)
        self.assertTrue(out.startswith('// dxc: -T cs_6_6 -E main\n'))   # the generated flags line is kept
        self.assertIn('void main(uint3 nvx_g : SV_GroupID, uint tid : SV_GroupIndex)', out)

    def test_build_hlsl_only_on_gfx12_caches(self):
        text = (ROOT / 'fg/dlssg/translator/build_hlsl.py').read_text(encoding='utf-8')
        self.assertIn("== 'gfx12'", text)
        self.assertIn('if gfx12 and RDNA4_OPT:', text)

    def test_wave64_only_for_kernels_without_a_wave_size(self):
        free = '// dxc: -T cs_6_6\n#include "rt.hlsl"\nvoid nvx_main() {\n}\n// AMD\'s waves\n' + ENTRY[ENTRY.index('[RootSignature'):]
        out, missed = rdna4_opt.apply('a1000fe8_k_pooling', free)
        self.assertIsNone(missed)
        self.assertTrue(out.startswith('// dxc: -T cs_6_6\n#undef NVX_WAVE\n#define NVX_WAVE 64\n'))
        for use in ('nvx_shfl_down(a, 1u, 31u, p);', 'x = gl_SubgroupInvocationID;', 'x = WaveReadLaneAt(a, 1u);', 'Matrix16 a;'):
            bound = free.replace('void nvx_main() {\n', 'void nvx_main() {\n' + use + '\n')
            out, missed = rdna4_opt.apply('a1000fe8_k_pooling', bound)
            self.assertEqual(out, bound)
            self.assertIn('wave64', missed)

    def test_copy_format_is_opt_in(self):
        host = (ROOT / 'fg/dlssg/host/dlssg_host.cpp').read_text(encoding='utf-8')
        self.assertIn('iniString(L"CopyFmt", L"0")', host)
        self.assertIn('unsigned copyFmt = 0;', (ROOT / 'fg/dlssg/host/cubin_d3d12.h').read_text())


if __name__ == '__main__':
    unittest.main()
