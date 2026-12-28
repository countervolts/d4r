# T1 for RDNA3 under RADV: DL1Net's NHWC convolutions (_dl1.py) without shared memory. A wave does 16 x TH pixels of one
# 16-channel output tile; input and weight tiles go from memory straight into matrix registers (layout: _sweep.py), a few
# steps ahead of their products. Every output element keeps its chain:
#   3x3  a pass (channel block c, tap column kx) walks down the input rows once and adds each to the output rows
#        it belongs to (ky = 0, 1, 2), so a loaded 16x16 input tile serves three products
#   1x1  row by row with all weights in registers, or (16 blocks and more) block by block for all rows
import _conv
from _sweep import READ, TRADE

CM = _conv.CM


def kconv(KS, NCH, NT, NTALL, BIAS, order, act, H0, Z0, TH, PF, NB, CINPIX=None):
    """KS .. act: as _dl1.kconv_g; H0, Z0: pixel rows of NVIDIA's workgroup and its grid depth; PF input tiles and NB weight tiles
    are requested ahead of their products"""
    CIN, S = 16 * NCH, KS * KS * NCH
    CINPIX = CINPIX or CIN
    g = dict(CM=CM, TRADE=TRADE, TH=TH, NT=NT, NCH=NCH, S=S, PF=PF, NB=NB, BIAS=BIAS, CINB=CINPIX * 2, COUT=16 * NTALL,
             HALO=KS // 2, ROUND=_conv.ROUND % {'m': 'acc[o]'})
    if KS == 3:
        assert order in ('ckxky', 'kxcky')
        g['BLK'] = ('((gg * 3u + s %% 3u) * 3u + (s / 3u) %% 3u) * %du + s / 9u' % NCH if order == 'ckxky' else
                    '((gg * 3u + s %% 3u) * 3u + s / %du) * %du + (s / 3u) %% %du' % (3 * NCH, NCH, NCH))
        g['PASS'] = ('uint c = p / 3u, kx = p % 3u;' if order == 'ckxky' else 'uint c = p %% %du, kx = p / %du;' % (NCH, NCH))
        g.update(NP=3 * NCH, NR=TH + 2, PARAMS='wp = nvx_p64(0u), ip = nvx_p64(8u), op = nvx_p64(32u), W = int(nvx_p32(16u)), H = int(nvx_p32(20u)), Wo = int(nvx_p32(40u)), Ho = int(nvx_p32(44u))')
        mma = r'''
    [[unroll]] for (uint p = 0u; p < %(NP)du; p++)
        [[unroll]] for (uint r = 0u; r < %(NR)du; r++) {
            uint q = p * %(NR)du + r;
            if (q + %(PF)du < %(NQ)du)
                a[q + %(PF)du] = fetch_a(q + %(PF)du, edge);
            [[unroll]] for (uint ky = 0u; ky < 3u; ky++) {
                uint o = r - ky, s = p * 3u + ky;
                if (o == 0u && s + %(NB)du < %(S)du)
                    b[s + %(NB)du] = fetch_b(s + %(NB)du);
                if (ky <= r && o < %(TH)du) {
                    acc[o] = coopMatMulAdd(a[q], b[s], acc[o]);
                    %(ROUND)s
                }
            }
        }
    [[unroll]] for (uint o = 0u; o < %(TH)du; o++)
        finish(acc[o], o, edge);'''
    else:
        assert order == 'c'
        g['BLK'] = 'gg * %du + s' % NCH
        g.update(PARAMS='wp = nvx_p64(0u), ip = nvx_p64(8u), op = nvx_p64(24u), W = int(nvx_p32(16u)), H = int(nvx_p32(20u)), Wo = int(nvx_p32(32u)), Ho = int(nvx_p32(36u))')
        if NB >= S:                       # row by row
            g.update(NP=1, NR=TH, PASS='')
            mma = r'''
    [[unroll]] for (uint o = 0u; o < %(TH)du; o++) {
        [[unroll]] for (uint c = 0u; c < %(NCH)du; c++) {
            uint q = o * %(NCH)du + c;
            if (q + %(PF)du < %(NQ)du)
                a[q + %(PF)du] = fetch_a(q + %(PF)du, edge);
            acc[o] = coopMatMulAdd(a[q], b[c], acc[o]);
            %(ROUND)s
        }
        finish(acc[o], o, edge);
    }'''
        else:                             # all rows abreast
            g.update(NP=NCH, NR=TH, PASS='uint c = p, kx = 0u;')
            mma = r'''
    [[unroll]] for (uint c = 0u; c < %(NCH)du; c++) {
        if (c + %(NB)du < %(S)du)
            b[c + %(NB)du] = fetch_b(c + %(NB)du);
        [[unroll]] for (uint o = 0u; o < %(TH)du; o++) {
            uint q = c * %(TH)du + o;
            if (q + %(PF)du < %(NQ)du)
                a[q + %(PF)du] = fetch_a(q + %(PF)du, edge);
            acc[o] = coopMatMulAdd(a[q], b[c], acc[o]);
            %(ROUND)s
        }
    }
    [[unroll]] for (uint o = 0u; o < %(TH)du; o++)
        finish(acc[o], o, edge);'''
    g['NQ'] = TH * NCH if KS == 1 else g['NP'] * g['NR']
    g['WHICH'] = ('uint c = q %% %du, r = q / %du, kx = 0u;' % (NCH, NCH)) if KS == 1 and NB >= S else 'uint p = q / %(NR)du, r = q %% %(NR)du;\n    %(PASS)s' % g
    g['MMA'] = mma % g
    g['LEAKY'] = '''
        precise f16vec2 m1 = h * k001;
        h = max(m1, h);                                 // the maximum of a NaN and its product is that NaN''' if act == 'leaky' else ''
    body = READ + r'''
uint64_t wp, ip, op;
int W, H, Wo, Ho, x0, y0;
uint lane, n, odd, zt;
coopmat<float16_t, %(CM)s, gl_MatrixUseA> a[%(NQ)d];
coopmat<float16_t, %(CM)s, gl_MatrixUseB> b[%(S)d];
%(TRADE)s
// 16 pixels of an input row (r counted from the task's first one), channels 16 c .. 16 c + 15; zero outside the image
coopmat<float16_t, %(CM)s, gl_MatrixUseA> fetch_a(uint q, bool edge)
{
    %(WHICH)s
    int gy = y0 - %(HALO)d + int(r), gx = x0 - %(HALO)d + int(kx + n);
    uvec4 q0 = uvec4(0u), q1 = uvec4(0u);
    if (!edge || (gy >= 0 && gy < H && gx >= 0 && gx < W)) {
        uint64_t at = (ip + uint64_t(int64_t(gy * W + x0 - %(HALO)d) * %(CINB)dl)) + uint64_t(n * %(CINB)du) + uint64_t(kx * %(CINB)du + c * 32u);
        q0 = NvxR4(at).v;
        q1 = NvxR4(at + 16ul).v;
    }
    coopmat<float16_t, %(CM)s, gl_MatrixUseA> m;
    NVX_SET8(m, 0u, q0)
    NVX_SET8(m, 8u, q1)
    return m;
}

// column n of the 16x16 weight tile of step s, all 16 k: NVIDIA keeps them in the order 0 1 8 9  2 3 10 11  4 5 12 13  6 7 14 15
coopmat<float16_t, %(CM)s, gl_MatrixUseB> fetch_b(uint s)
{
    uint gg = 0u;
    uint64_t at = (wp + uint64_t(((zt * 2u) * %(S)du + %(BLK)s) * 256u)) + uint64_t((n >> 3) * %(GB)du + (n & 7u) * 32u);
    uvec4 q0 = NvxR4(at).v, q1 = NvxR4(at + 16ul).v;
    coopmat<float16_t, %(CM)s, gl_MatrixUseB> m;
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        f16vec2 u = unpackFloat2x16(q0[i]), v = unpackFloat2x16(q1[i]);
        uint k = (i >> 1) * 2u + (i & 1u) * 8u;
        m[k] = u.x;
        m[k + 1u] = u.y;
        m[k + 4u] = v.x;
        m[k + 5u] = v.y;
    }
    return m;
}

void finish(coopmat<float, %(CM)s, gl_MatrixUseAccumulator> sum, uint o, bool edge)
{
    const f16vec2 k001 = f16vec2(uint16BitsToFloat16(nvx_f2h(uintBitsToFloat(0x3C23D70AU))));
    uint v[4];
    [[unroll]] for (int i = 0; i < 4; i++) {
        f16vec2 h = unpackFloat2x16(packFloat2x16(f16vec2(float16_t(sum[2 * i]), float16_t(sum[2 * i + 1]))));%(LEAKY)s
        v[i] = packFloat2x16(h);
    }
    uvec4 t = trade(v);
    uint64_t row = op + uint64_t(((uint(y0 + int(o)) * uint(Wo) + uint(x0)) * %(COUT)du + zt * 16u) * 2u);
    [[unroll]] for (uint d = 0u; d < 4u; d++)
        if (!edge || (y0 + int(o) < Ho && x0 + int(out_px() + 2u * d) < Wo))
            NvxU32(row + uint64_t((out_px() * %(COUT)du + (n & 14u)) * 2u) + uint64_t(d * %(COUT)du * 4u)).v = t[d];
}

void products(bool edge)
{
    coopmat<float, %(CM)s, gl_MatrixUseAccumulator> acc[%(TH)d];
    float bias = float(uint16BitsToFloat16(NvxU16(wp + uint64_t((%(BIAS)du + 256u * zt + 128u * (n >> 3) + (n & 7u)) * 2u)).v));
    [[unroll]] for (uint o = 0u; o < %(TH)du; o++)
        acc[o] = coopmat<float, %(CM)s, gl_MatrixUseAccumulator>(bias);
    [[unroll]] for (uint s = 0u; s < %(NB0)du; s++)
        b[s] = fetch_b(s);
    [[unroll]] for (uint q = 0u; q < %(PF)du; q++)
        a[q] = fetch_a(q, edge);%(MMA)s
}

void main() {
    %(PARAMS)s;
    x0 = int(gl_WorkGroupID.x) * 16, y0 = int(gl_WorkGroupID.y) * %(TH)d;
    if (x0 >= Wo || y0 >= Ho)
        return;
    lane = gl_SubgroupInvocationID, n = lane & 15u, odd = lane >> 4, zt = gl_WorkGroupID.z * %(NT)du + gl_SubgroupID;
    if (x0 >= %(HALO)d && y0 >= %(HALO)d && x0 + 16 + %(HALO)d <= min(W, Wo) && y0 + %(TH)d + %(HALO)d <= min(H, Ho))
        products(false);
    else
        products(true);
}
'''
    g['GB'] = 256 * S                     # the two 8-channel groups of a tile are S blocks apart
    g['NB0'] = min(NB, S)
    return (_conv.header(8) + body % g,
            ['t1_block 32 %d 1' % NT, 't1_grid 1 1 %d %d %d %d' % (H0, TH, NTALL // NT, Z0)])


# hash: KS NCH NTALL BIAS order act H0 Z0, and the shape: channel tiles per workgroup, TH, PF, NB (99: all weights).
# Only the layers that gain: the others are faster from shared memory (_dl1.py). The 3x3 ones use 32 of a pixel's 96 or more
# bytes per pass and would load the same cache lines nine times; the 1x1 ones at 40x24 and below have too few waves
LAYERS = {
    '07993acc01dd': (1, 2, 1, 1024, 'c', 'none', 4, 1, 1, 8, 4, 99), '03cff5c43705': (1, 4, 2, 4096, 'c', 'leaky', 4, 1, 1, 8, 4, 99),
    '299399c1dfc7': (1, 8, 4, 16384, 'c', 'leaky', 1, 2, 1, 8, 4, 99), '23aab3e63f3f': (1, 8, 8, 32768, 'c', 'leaky', 4, 8, 1, 8, 4, 99),
}


def layer(h):
    KS, NCH, NTALL, BIAS, order, act, H0, Z0, NT, TH, PF, NB = LAYERS[h[:12]]
    return kconv(KS, NCH, NT, NTALL, BIAS, order, act, H0, Z0, TH, PF, NB)
