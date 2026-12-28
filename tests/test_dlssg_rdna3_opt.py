"""fg/dlssg/translator/rdna3_opt.py: the RDNA 3 transforms of the DXIL route's DLSS-G Full kernels."""
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'fg' / 'dlssg' / 'translator'))
import rdna3_opt  # noqa: E402
import rdna3_sweep  # noqa: E402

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
    def setUp(self):       # the transforms, which rdna3_sweep.py's kernels replace for some names
        off = mock.patch.object(rdna3_opt, 'SWEEP', False)
        off.start()
        self.addCleanup(off.stop)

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


class Sweep(unittest.TestCase):
    """rdna3_sweep.py: the pooling convolutions as row sweeps"""

    def test_switch_off_keeps_the_generated_kernel(self):
        self.assertTrue(rdna3_opt.SWEEP)
        with mock.patch.object(rdna3_opt, 'SWEEP', False):
            self.assertNotIn('rdna3_sweep.py', rdna3_opt.apply(NAME, CONV)[0])

    def test_switch_puts_the_sweep_in_place(self):
        with mock.patch.object(rdna3_opt, 'SWEEP', True):
            self.assertEqual(rdna3_opt.apply(NAME, CONV), (rdna3_sweep.kernel(NAME), None))
            self.assertEqual(rdna3_opt.apply(NAME[:-3], CONV), (CONV, None))   # exact mode keeps its kernel

    def test_every_output_row_adds_its_products_in_order(self):
        for steps in (3, 6, 12):
            done = []
            text = rdna3_sweep._sweep(8, steps, lambda tile, row, step: '%s = tile(%s, %d);\n' % (tile, row, step),
                                      lambda acc, second, pair: 'done(acc%d, 2 * (%s) + %d);\n' % (acc, pair, second))
            replay(text, done)
            self.assertEqual([row for _, row in done], list(range(8)))
            for chain, row in done:
                self.assertEqual(chain, [(row + s // steps, s % steps, 'b%d' % s) for s in range(3 * steps)], (steps, row))

    def test_new_kernels_state_their_dispatch_and_fit_shared_memory(self):
        shapes = {}
        for name in [*rdna3_sweep.POOL, *rdna3_sweep.BOT0, *rdna3_sweep.BOT1]:
            text = rdna3_sweep.kernel(name)
            lines = text.splitlines()
            self.assertTrue(lines[0].startswith('// dxc: '))
            block, grid = (tuple(map(int, l.split()[2:])) for l in lines[1:3])
            self.assertEqual((lines[1].split()[1], lines[2].split()[1], block[0], block[2]), ('t1_block', 't1_grid', 32, 1))
            self.assertLessEqual(int(re.search(r'D4R_WMMA_SHARED_WORDS \((\d+)\)', text)[1]), 8192)    # D3D12: 32 KB
            self.assertLessEqual(block[0] * block[1], 1024)
            shapes[name[:8]] = grid
        # rows and columns of a new group are whole NVIDIA workgroups times the ratio of the grid
        self.assertEqual({k: shapes[k] for k in ('b27e85d6', 'c7a5b3be', 'b5286e13')},
                         {'b27e85d6': (1, 2, 4, 8, 1, 1),
                          'c7a5b3be': (8, 32, 8, 16, 1, 1), 'b5286e13': (16, 64, 8, 16, 1, 1)})

    def test_upsampling_kernels_list_their_pointers(self):
        for name in [*rdna3_sweep.BOT0, *rdna3_sweep.BOT1]:      # the offsets are computed: the host reads the list
            self.assertEqual(rdna3_sweep.kernel(name).count('// pointer parameters: 0 8 32 '), 1, name)
            self.assertNotIn('fma(', rdna3_sweep.kernel(name))   # the products round on their own


def replay(text, done):
    """run the text of a sweep on names: an accumulator is the list of the (row, step, weight) products it got"""
    env = {'acc%d' % i: [] for i in range(3)}
    env.update(bias=[], tile=lambda row, step: (row, step), matrixMultiplyAdd=lambda a, b, acc: acc + [(*a, b)],
               done=lambda acc, row: done.append((acc, row)), **{'b%d' % i: 'b%d' % i for i in range(40)})

    def run(lines):
        at = 0
        while at < len(lines):
            line = lines[at].strip()
            at += 1
            if m := re.match(r'\[loop\] for \(int pair = 0; pair < (\d+); \+\+pair\)', line):
                end = next(k for k in range(at, len(lines)) if lines[k] == '    }')
                for pair in range(int(m[1])):
                    env['pair'] = pair
                    run(lines[at + 1:end])
                at = end + 1
                continue
            for statement in filter(None, map(str.strip, line.split(';'))):
                if statement in '{}' or re.fullmatch(r'(Matrix16|uint) \w+(, \w+)*', statement):
                    continue
                if m := re.match(r'(?:Matrix16|int|uint) (.*)', statement):
                    for part in m[1].split(','):
                        if '=' in part:
                            exec(part.strip().replace('0u', '0'), {}, env)
                else:
                    exec(statement, {}, env)
    run(text.splitlines())


if __name__ == '__main__':
    unittest.main()
