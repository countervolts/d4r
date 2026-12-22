"""fg/dlssg/translator/rdna3_opt.py: the RDNA 3 transforms of the DXIL route's DLSS-G Full kernels."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fg' / 'dlssg' / 'translator'))
import rdna3_opt  # noqa: E402

NAME = 'b79f8d20_custom_block0_conv0_c8_kernel.fa'
CONV = """#define NVX_SMEM_WORDS_U ((8408))
#define NVX_SMEM_WORDS_H (((16816) + 1u) / 2u)
#define NVX_SMEM_WORDS_V ((2102) * 4u)
void nvx_main() {
    for (uint e = lid; e < 1152u; e += nthr) {
        uint kh = e & 1u, n = (e >> 1) & 15u, q = e >> 5, nt = q % 2u, s = q / 2u;
        uint z = (zt + nt) * 2u + (n >> 3);
        { uvec4 v_ = nvx_ld_NvxU32x4(wp + uint64_t((z * 18u * 128u + s * 128u + kh * 64u + (n & 7u) * 8u) * 2u)); uint d_ = (3888u + s * 576u + nt * 16u + n * 36u + kh * 8u) >> 1; smem[d_] = v_.x; }
    }
    uint x = 100u;
        nvx_smh_st(14256u + e, v);
    [unroll] for (uint s = 0u; s < 18u; s++) {
        uint t = s / 2u, cb = s % 2u;
        uint ky = t / 3u, kx = t % 3u;
        Matrix16 a;
        a = matrixSharedLoad(MatrixA16 | 0u, ((((r + ky) * 18u + kx) * 36u + cb * 16u) / 2u), ((36u) / 2u));
        Matrix16 b;
        b = matrixSharedLoad(MatrixB16 | 0x80u, ((3888u + s * 576u + nt * 16u) / 2u), ((36u) / 2u));
        acc = matrixMultiplyAdd(a, b, acc);
        { /* fast */ }
    }
    matrixSharedStore(MatrixAcc16 | 0u, ((14768u + r * 16u * 32u + nt * 16u) / 2u), ((32u) / 2u), acc);
}
"""

KCONV = """    for (uint kx_ = 0u; kx_ < 3u; kx_++) {
    for (uint c = 0u; c < 8u; c++) {
        uint s = kx_ * 8u + c;

        {
        uint cl = c;
        [unroll] for (uint it = 0u; it < 6u; it++) {
            vin[it] = load(cl);
        }
        }
        GroupMemoryBarrierWithGroupSync();
        smem[0] = vin[0];
        GroupMemoryBarrierWithGroupSync();
        uint kx = kx_;
            [unroll] for (uint ky = 0u; ky < 3u; ky++)
                {
                    Matrix16 b;
                    b = matrixSharedLoad(MatrixB16 | 0x80u, ((3600u + (kx * 3u + ky) * 320u + nt * 16u) / 2u), ((20u) / 2u));
                    [unroll] for (uint i = 0u; i < 4u; i++) {
                        uint row = rg * 4u + i;
                        Matrix16 a;
                        a = matrixSharedLoad(MatrixA16 | 0u, ((((row + ky) * 18u + kx) * 20u) / 2u), ((20u) / 2u));
                        acc[i] = matrixMultiplyAdd(a, b, acc[i]);
                        { /* fast */ }
                    }
                }
    }
    }
"""


class Rdna3Opt(unittest.TestCase):
    def test_other_kernels_unchanged(self):
        self.assertEqual(rdna3_opt.apply('deadbeef_Kernel_Other', CONV), (CONV, None))

    def test_weights_leave_shared_memory(self):
        out, missed = rdna3_opt.apply(NAME, CONV)
        self.assertIsNone(missed)
        self.assertNotIn('MatrixB16', out)
        self.assertIn('nvx_mem.Load4(wo_ + s * 256u + 128u)', out)
        # 10,368 halves of weights gone; what followed them moves down, other numbers stay
        self.assertIn('nvx_smh_st(3888u + e', out)
        self.assertIn('((4400u + r * 16u * 32u + nt * 16u) / 2u)', out)
        self.assertIn('uint x = 100u;', out)
        self.assertEqual([int(x) for x in re.findall(r'WORDS_\w \(+(\d+)', out)], [3224, 6448, 806])

    def test_a_step_loads_before_the_product_of_the_step_before(self):
        out, missed = rdna3_opt.apply(NAME, CONV)
        self.assertIsNone(missed)
        self.assertIn('for (int s_ = 0; s_ < 19; s_++) {', out)   # DXC does not unroll it with a uint counter
        self.assertEqual(len(re.findall(r'bq_\[s\]\.reg\[\d\] = ', out)), 8)
        self.assertLess(out.index('aq_[s] = matrixSharedLoad(MatrixA16'), out.index('acc = matrixMultiplyAdd(aq_[s_ - 1], bq_[s_ - 1], acc);'))
        self.assertEqual(out.count('matrixMultiplyAdd'), 1)
        self.assertEqual(out.count('{'), out.count('}'))
        changed = CONV.replace('acc = matrixMultiplyAdd(a, b, acc);', 'acc = matrixMultiplyAdd(a, b, acc); acc = acc;')
        self.assertEqual(rdna3_opt.apply(NAME, changed)[0], changed)

    def test_a_result_offset_in_a_variable_moves_too(self):
        out, missed = rdna3_opt.apply(NAME, CONV.replace('uint x = 100u;', 'uint stg = 14768u + w * 256u;'))
        self.assertIsNone(missed)
        self.assertIn('uint stg = 4400u + w * 256u;', out)

    def test_an_offset_in_an_unknown_form_keeps_the_source(self):
        changed = CONV.replace('uint x = 100u;', 'uint x = 14768u;')
        out, missed = rdna3_opt.apply(NAME, changed)
        self.assertEqual(out, changed)
        self.assertIn('uint x = 14768u;', missed)

    def test_a_changed_kernel_keeps_its_source(self):
        changed = CONV.replace('kh * 64u', 'kh * 32u')
        out, missed = rdna3_opt.apply(NAME, changed)
        self.assertEqual(out, changed)
        self.assertTrue(missed)

    def test_hf_products_are_not_fused_into_the_sum(self):
        name = 'c7a5b3be_custom_block0_conv_bot1_hf_kernel.fa'
        product = '        uint r%d_ = packFloat2x16(unpackFloat2x16(r1_) * unpackFloat2x16(r2_));\n'
        total = '        uint r9_ = packFloat2x16(unpackFloat2x16(r3_) + unpackFloat2x16(r4_)) + nvx_cvt_f16(0.0);\n'
        out, missed = rdna3_opt.apply(name, ''.join(product % i for i in range(3, 9)) + total)
        self.assertIsNone(missed)
        self.assertEqual(out.count('unpackFloat2x16(r2_)) ^ nvx_opaque_zero();'), 6)
        self.assertIn(total.replace('0.0', '0.0f'), out)
        out, missed = rdna3_opt.apply(name, product % 3)
        self.assertEqual(out, product % 3)
        self.assertTrue(missed)

    def test_half_a_transform_keeps_the_source(self):
        # the zero alone would let DXC compile a kernel whose products are still fused
        text = 'x = nvx_cvt_f16(0.0);\n'
        for name in ('c7a5b3be_custom_block0_conv_bot1_hf_kernel.fa', '5f3520a3_custom_block0_conv_bot0_hf_kernel.fa'):
            out, missed = rdna3_opt.apply(name, text)
            self.assertEqual(out, text)
            self.assertTrue(missed)

    def test_upscales_that_left_the_vulkan_route(self):
        text = '                r_r30 = packFloat2x16(unpackFloat2x16(r_r29) * unpackFloat2x16(r_r156));\n' * 24
        out, missed = rdna3_opt.apply('79161b8d_k_upscale', text)
        self.assertIsNone(missed)
        self.assertEqual(out.count(' ^ nvx_opaque_zero();'), 24)
        self.assertTrue(rdna3_opt.apply('79161b8d_k_upscale', text * 2)[1])
        # this one was on the DXIL route before
        self.assertEqual(rdna3_opt.apply('38ebc163_k_upscale', text), (text, None))

    def test_kconv_loads_ahead_of_the_products(self):
        out, missed = rdna3_opt.apply('8e067766_k_conv_fp16_nhwc.fa', KCONV)
        self.assertIsNone(missed)
        # chunk 0 before the loop, the next one between the stores and the products, none after the last of 3 * 8
        self.assertEqual(out.count('vin[it] = load(cl);'), 2)
        order = [out.index(x) for x in ('uint cl = 0u;', 'for (uint kx_', 'smem[0] = vin[0];', 'if (s + 1u < 24u) {', 'uint cl = (s + 1u) % 8u;',
                                        'b[ky] = matrixSharedLoad', 'a[j] = matrixSharedLoad', 'matrixMultiplyAdd(a[i + ky], b[ky], acc[i])')]
        self.assertEqual(order, sorted(order))
        self.assertIn('Matrix16 a[6];', out)            # rows r .. r + 3 at the steps ky = 0 .. 2
        self.assertIn('uint row = rg * 4u + j;', out)
        self.assertNotIn('(row + ky)', out)
        self.assertEqual(out.count('{'), out.count('}'))
        # applied once: the generator's own PF=1 form only gets the operands-first part
        again = out[out.index('[unroll] for (uint it'):]
        self.assertEqual(again.count('uint cl = (s + 1u) %'), 1)

    def test_kconv_in_another_form_keeps_its_source(self):
        for old, new in (('(row + ky)', '(ky + row)'), ('uint cl = c;', 'uint cl = c + 0u;')):
            changed = KCONV.replace(old, new)
            out, missed = rdna3_opt.apply('8e067766_k_conv_fp16_nhwc.fa', changed)
            self.assertEqual(out, changed)
            self.assertTrue(missed)

    def test_exact_mode_keeps_its_source(self):
        text = CONV + 'x = nvx_cvt_f16(0.0);\n'
        for name in (NAME[:-3], 'c7a5b3be_custom_block0_conv_bot1_hf_kernel', '03cff5c4_k_conv_fp16_nhwc'):
            self.assertEqual(rdna3_opt.apply(name, text), (text, None))


if __name__ == '__main__':
    unittest.main()
