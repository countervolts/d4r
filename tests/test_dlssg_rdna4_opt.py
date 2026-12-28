"""RDNA 4 transforms of the DXIL route's DLSS-G Lite kernels (fg/dlssg/translator/rdna4_opt.py, issue #88)."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'fg' / 'dlssg' / 'translator'))
import rdna4_layers  # noqa: E402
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

    def test_downsample_writes_uavs_directly_only_with_nvx_hlsl_fast(self):
        name = '7947c805_Kernel_DownsampleRGBAndEstimateUIFused'
        out, missed = rdna4_opt.apply(name, ENTRY, fast=False)
        self.assertIsNone(missed)
        self.assertEqual(out, ENTRY.replace('#include', '#undef NVX_WAVE\n#define NVX_WAVE 64\n#include', 1))
        self.assertIn('surface stores', rdna4_opt.apply(name, ENTRY, fast=True)[1])

    def test_same_kernel_under_both_versions_names(self):
        """310.7.0 calls every kernel main_kernel, 310.9.16 names them"""
        for old, new in (('ca6fa2e7_main_kernel', '940f071f_Kernel_OutputPushFine'),
                         ('90fdbb7d_main_kernel', '6d656fea_Kernel_OutputPull')):
            self.assertIs(rdna4_opt.TRANSFORMS[old], rdna4_opt.TRANSFORMS[new])

    def test_scatter_is_replaced_on_both_runtimes(self):
        for name in ('2b9970f9_Kernel_EstimateIntermMvecsScatter', 'd5bd8c06_main_kernel'):
            for fast in (False, True):
                out, missed = rdna4_opt.apply(name, ENTRY, fast=fast)
                self.assertIsNone(missed)
                self.assertTrue(out.startswith('// dxc: -T cs_6_6 -E main\n'))   # the generated flags line is kept
                self.assertIn('void main(uint3 nvx_g : SV_GroupID, uint tid : SV_GroupIndex)', out)

    def test_unpack_pull_keeps_a_source_it_does_not_know(self):
        out, missed = rdna4_opt.apply('7185c71d_Kernel_Prev2CurrUnpackPull', ENTRY, fast=False)
        self.assertEqual(out, ENTRY)
        self.assertIn('7185c71d', missed)

    def test_adjacent_words_become_one_access(self):
        load = '    r_r1 = nvx_ld_NvxU32(r_rd5);\n    r_r2 = nvx_ld_NvxU32((r_rd5 + 4ull));\n'
        self.assertEqual(rdna4_opt.vec_load2(load, 1, 't'),
                         '    { uvec2 _v2 = nvx_ld_NvxU32x2(r_rd5); r_r1 = _v2.x; r_r2 = _v2.y; }\n')
        store = '    nvx_st_NvxU32(r_rd5, r_r1);\n    nvx_st_NvxU32((r_rd5 + 4ull), r_r2);\n'
        self.assertEqual(rdna4_opt.vec_store2(store, 1, 't'), '    nvx_st_NvxU32x2(r_rd5, uvec2(r_r1, r_r2));\n')
        # a store in between can write the second word: the two loads stay apart
        with self.assertRaises(rdna4_opt.Miss):
            rdna4_opt.vec_load2(load.replace('\n    r_r2', '\n    nvx_st_NvxU32(r_rd7, r_r3);\n    r_r2'), 1, 't')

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

    def test_bias_loads_as_32_bit_words(self):
        """the same source value in the same place of shared memory as the 16-bit stores (issue #109)"""
        loop = ('    for (uint e = lid; e < %du; e += nthr) {\n'
                '        uint col = e & 15u, t = e >> 8, gg = (zt + t) * 2u + (col >> 3);\n'
                '        nvx_smh_st(%du + e, uint16BitsToFloat16(nvx_ld_NvxU16(wp + uint64_t((%du + 128u * gg + (col & 7u)) * 2u))));\n'
                '    }\n')
        for count, at, bias in ((512, 3136, 4096), (256, 5040, 294912), (512, 11664, 147456)):
            out = rdna4_opt.conv_bias32(loop % (count, at, bias), 'k')
            self.assertNotIn('nvx_smh_st', out)
            m = re.search(r'e2 < (\d+)u.*smem\[\((\d+)u >> 1\) \+ e2\].*\(\((\d+)u \+ 128u \* gg \+ \(col2 & 3u\) \* 2u\) \* 2u\)', out, re.S)
            words, at2, bias2 = map(int, m.groups())
            for zt in range(4):
                old = {at + e: bias + 128 * ((zt + (e >> 8)) * 2 + ((e & 15) >> 3)) + (e & 7) for e in range(count)}
                new = {}
                for e in range(words):
                    source = bias2 + 128 * ((zt + (e >> 7)) * 2 + ((e & 7) >> 2)) + (e & 3) * 2
                    for half in (0, 1):
                        new[((at2 >> 1) + e) * 2 + half] = source + half
                self.assertEqual(new, old)
        for odd in (loop % (512, 3137, 4096), loop % (512, 3136, 4097), 'no loop'):
            with self.assertRaises(rdna4_opt.Miss):
                rdna4_opt.conv_bias32(odd, 'k')

    def test_warps_as_halves_of_a_wave(self):
        kernel = ENTRY.replace('void nvx_main() {\n', 'void nvx_main() {\n    x = nvx_shfl_down(a, 1u, 31u, p);\n')
        out, missed = rdna4_opt.apply('39e86087_main_kernel', kernel)
        self.assertIsNone(missed)
        self.assertIn('#define NVX_WAVE 64\n', out)
        # a T1 kernel that fell back to its plain translation names 32 lanes itself (build_hlsl.py)
        fell_back = kernel.replace('#include', '#undef NVX_WAVE\n#define NVX_WAVE 32\n#include')
        self.assertEqual(rdna4_opt.apply('39e86087_main_kernel', fell_back)[0], out)
        # anything else that depends on the wave keeps it at 32
        bound = kernel.replace('    x = ', '    y = nvx_clustered_add8(b);\n    x = ')
        self.assertEqual(rdna4_opt.apply('39e86087_main_kernel', bound)[0], bound)
        # the runtime's shuffles take their lanes from the half
        runtime = (ROOT / 'fg/dlssg/translator/rt.hlsl').read_text(encoding='utf-8')
        shuffles = runtime[runtime.index('#define NVX_WARP_LANE'):runtime.index('#define nvx_shfl_down_k')]
        self.assertEqual(shuffles.count('return WaveReadLaneAt(a, NVX_WARP_AT('), 4)
        self.assertEqual(shuffles.count('lane = NVX_WARP_LANE;'), 4)

    def test_tile_loops_have_their_own_group_count(self):
        name = 'b27e85d6_custom_block1_conv_bot0_hf_kernel.fa'
        loop = ENTRY.replace('void nvx_main() {\n', 'void nvx_main() {\n    t += gl_NumWorkGroups.x;\n')
        out, missed = rdna4_opt.apply(name, loop)
        self.assertIsNone(missed)
        self.assertEqual(out.split('\n')[1], '// t1_fixed 64 1 1')
        self.assertEqual(out.replace('// t1_fixed 64 1 1\n', ''), loop)
        self.assertEqual(rdna4_opt.apply(name, ENTRY)[0], ENTRY)

    def test_layers_with_weights_in_registers(self):
        t1 = ENTRY.replace('void nvx_main() {\n', 'void nvx_main() {\n    c = matrixMultiplyAdd(a, b, c);\n')
        t1 = t1.replace('[RootSignature', '// A flat group: ...\n[RootSignature')
        for name, layer in rdna4_layers.LAYERS.items():
            out, missed = rdna4_opt.apply(name, t1)
            self.assertIsNone(missed, name)
            lines = out.split('\n')
            self.assertEqual(lines[0], t1.split('\n')[0])
            self.assertEqual(lines[1], '// t1_block 32 %d 1' % layer.tiles)
            grid = [int(v) for v in lines[2].removeprefix('// t1_grid ').split()]
            self.assertEqual((grid[3], grid[5]), (layer.rows, layer.tiles))
            self.assertTrue(out.endswith(t1[t1.index('// A flat group'):]), name)
            self.assertNotIn('c = matrixMultiplyAdd(a, b, c);', out)
            defines = dict(l.split(' ', 2)[1:] for l in lines if l.startswith('#define ') and l.count(' ') > 1)
            # D3D12 gives a group 32 KB of shared memory, and a group is at most the GPU's 1024 invocations
            self.assertLessEqual(int(defines.get('D4R_WMMA_SHARED_WORDS', '0u')[:-1]), 8192, name)
            if layer.dense:     # every word the last pixel's operand reads is one the input fills
                self.assertGreaterEqual(int(defines['ROW'][:-1]), 15 * layer.cin // 2 + 8 * int(defines['N'][:-1]), name)
            # the pooled layers put two rows into one
            self.assertTrue(layer.kind != 'pool' or layer.rows % 2 == 0, name)
        # without the T1 kernel's matrices (another cache) the generated source stays
        name = 'fcda7303_k_conv_fp16_nhwc.fa'
        self.assertEqual(rdna4_opt.apply(name, ENTRY)[0], ENTRY)

    def test_host_takes_the_shape_from_the_source(self):
        host = (ROOT / 'fg/dlssg/host/cubin_d3d12.cpp').read_text(encoding='utf-8')
        launch = host[host.index('bool dxLaunchImpl('):]
        self.assertIn('const KernelMeta& m = fn.dxMeta;', launch[:launch.index('ID3D12PipelineState* pso = dxPso(fn, block, pending);')])
        self.assertIn('"// t1_"', host)

    def test_copy_format_is_opt_in(self):
        host = (ROOT / 'fg/dlssg/host/dlssg_host.cpp').read_text(encoding='utf-8')
        self.assertIn('iniString(L"CopyFmt", L"0")', host)
        self.assertIn('unsigned copyFmt = 0;', (ROOT / 'fg/dlssg/host/cubin_d3d12.h').read_text())


if __name__ == '__main__':
    unittest.main()
