# T1 for RDNA3 under RADV: the DL2Net convolutions as row sweeps. A wave owns 16 output channels of a strip of 16 pixels and
# walks down its rows with all its weights in registers. Every input row is read once and added to the three output rows it
# belongs to (tap rows ky = 0, 1, 2), so one 16x16 input tile serves three products, and none is done for a pixel outside the
# task. Every output element keeps the chain of _conv.py: from the bias, tap by tap, channel block by channel block.
#   conv_pool   3x3 + 2x2 average pool: input tiles go from memory straight into the WMMA's registers, no shared memory
#   bot0        2x upsample + 3x3 to three tensors: the upsampled input tile is in shared memory
#   bot1        2x upsample + 3x3 to at most 5 channels: the 16 WMMA columns are 5 channels each of three output rows
# Operands are written element by element in RADV's register layout for RDNA3 (_conv.RADV11): lane l of an A or B matrix
# holds all 16 k of row / column l & 15, lane l of an accumulator holds column l & 15 of the rows 2 i + (l >> 4).
import _conv

CM = _conv.CM

READ = r'''
layout(buffer_reference, buffer_reference_align = 4) readonly buffer NvxR4 { uvec4 v; };      // input and weights: never written
layout(buffer_reference, buffer_reference_align = 4) readonly buffer NvxR2 { uvec2 v; };
layout(buffer_reference, buffer_reference_align = 4) readonly buffer NvxR1 { uint v; };
#define NVX_SET8(m, o, q) { [[unroll]] for (uint t_ = 0u; t_ < 4u; t_++) { f16vec2 h_ = unpackFloat2x16(q[t_]); m[(o) + 2u * t_] = h_.x; m[(o) + 2u * t_ + 1u] = h_.y; } }
'''

# finish()'s last step, needs the globals lane, n = lane & 15, odd = lane >> 4
TRADE = r'''
// v[i] = channel n of the pixels 4 i + odd, 4 i + 2 + odd (an accumulator column). Neighbouring lanes (channels 2 c, 2 c + 1)
// trade half their pixels: every lane gets both channels, one 32-bit word, for the pixels out_px() + 0, 2, 4, 6
uint out_px() { return ((n & 1u) != 0u ? 8u : 0u) + odd; }
uvec4 trade(uint v[4])
{
    bool hi = (n & 1u) != 0u;
    uvec4 o;
    [[unroll]] for (uint j = 0u; j < 2u; j++) {
        f16vec2 k = unpackFloat2x16(hi ? v[j + 2u] : v[j]);
        f16vec2 r = unpackFloat2x16(subgroupShuffleXor(hi ? v[j] : v[j + 2u], 1u));
        o[2u * j] = packFloat2x16(hi ? f16vec2(r.x, k.x) : f16vec2(k.x, r.x));
        o[2u * j + 1u] = packFloat2x16(hi ? f16vec2(r.y, k.y) : f16vec2(k.y, r.y));
    }
    return o;
}
'''

# column n of the 16x16 weight tile of step s, channel tile zt, all 16 k, from NVIDIA's fragment layout (_conv.conv2)
FETCH_B = r'''
coopmat<float16_t, %(CM)s, gl_MatrixUseB> fetch_b(uint s)
{
    uint64_t wa = (wp + uint64_t((zt * 2u * %(S)du + s) * 256u)) + uint64_t((n >> 3) * %(S)du * 256u + (n & 7u) * 16u);
    uvec4 q0 = NvxR4(wa).v, q1 = NvxR4(wa + 128ul).v;
    coopmat<float16_t, %(CM)s, gl_MatrixUseB> m;
    NVX_SET8(m, 0u, q0)
    NVX_SET8(m, 8u, q1)
    return m;
}
'''

# The products of a task whose input tile is in shared memory (row stride RS, pixel stride CS halves); finish(acc, o, edge)
# takes every completed output row. SWEEP: all weights b[] in registers, PF input tiles are loaded ahead
SWEEP = r'''
    coopmat<float, %(CM)s, gl_MatrixUseAccumulator> acc[3];
    coopmat<float16_t, %(CM)s, gl_MatrixUseA> a[%(NQ)d];
    acc[0] = bias;
    [[unroll]] for (uint q = 0u; q < %(PF)du; q++)
        coopMatLoad(a[q], smh, (q / %(NC)du) * %(RS)du + ((q %% %(NC)du) / %(CB)du) * %(CS)du + (q %% %(CB)du) * 16u, %(CS)du, gl_CooperativeMatrixLayoutRowMajor);
    [[unroll]] for (uint r = 0u; r < %(TH)du + 2u; r++) {
        [[unroll]] for (uint s = 0u; s < %(NC)du; s++) {
            uint q0 = r * %(NC)du + s, q = q0 + %(PF)du;
            if (q < %(NQ)du)
                coopMatLoad(a[q], smh, (q / %(NC)du) * %(RS)du + ((q %% %(NC)du) / %(CB)du) * %(CS)du + (q %% %(CB)du) * 16u, %(CS)du, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint ky = 0u; ky < 3u; ky++) {
                uint o = r - ky;                        // the output row that has input row r at tap row ky
                if (ky <= r && o < %(TH)du) {
                    acc[o %% 3u] = coopMatMulAdd(a[q0], b[ky * %(NC)du + s], acc[o %% 3u]);
                    %(ROUND)s
                }
            }
        }
        if (r >= 2u)
            finish(acc[(r - 2u) %% 3u], r - 2u, edge);
        if (r + 1u < %(TH)du)
            acc[(r + 1u) %% 3u] = bias;
    }'''
# ROWS (64 input channels: the weights do not fit): TH output rows abreast, weights streamed NB steps ahead. The input rows
# of tap row ky start at base[ky]; with one base the compiler sees that two taps read the same tile and keeps a dozen of them
ROWS = r'''
    coopmat<float, %(CM)s, gl_MatrixUseAccumulator> acc[%(TH)d];
    [[unroll]] for (uint o = 0u; o < %(TH)du; o++)
        acc[o] = bias;
    uint z = nvx_opaque_zero(), base[3] = uint[3](0u, %(RS)du + z, %(RS)du * 2u + z * 2u);
    [[unroll]] for (uint s = 0u; s < %(S)du; s++) {
        if (s + %(NB)du < %(S)du)
            b[s + %(NB)du] = fetch_b(s + %(NB)du);
        [[unroll]] for (uint o = 0u; o < %(TH)du; o++) {
            coopmat<float16_t, %(CM)s, gl_MatrixUseA> a;
            coopMatLoad(a, smh, base[s / %(NC)du] + o * %(RS)du + ((s %% %(NC)du) / %(CB)du) * %(CS)du + (s %% %(CB)du) * 16u, %(CS)du, gl_CooperativeMatrixLayoutRowMajor);
            acc[o] = coopMatMulAdd(a, b[s], acc[o]);
            %(ROUND)s
        }
    }
    [[unroll]] for (uint o = 0u; o < %(TH)du; o++)
        finish(acc[o], o, edge);'''


def products(CB, TH, PF):
    """(GLSL, weight tiles loaded before the products): PF input tiles (up to 32 channels) or weight tiles (64) ahead"""
    sweep, S = CB <= 2, 9 * CB
    CS = 16 * CB + _conv.PAD
    g = dict(CM=CM, CB=CB, S=S, NC=3 * CB, CS=CS, RS=18 * CS, TH=TH, PF=PF, NB=S if sweep else PF, NQ=3 * CB * (TH + 2),
             ROUND=_conv.ROUND % {'m': 'acc[%s]' % ('o % 3u' if sweep else 'o')})
    return (SWEEP if sweep else ROWS) % g, g['NB']


POOL = r'''
uint64_t wp, bp, ip, op;
int H, W, H2, W2, x0, y0;
uint cout, cpair, lane, n, odd, zt;
coopmat<float16_t, %(CM)s, gl_MatrixUseB> b[%(S)d];
coopmat<float, %(CM)s, gl_MatrixUseAccumulator> bias;
'''
POOL_INPUT = r'''
uint64_t row[%(TH)d + 2];                                 // address of pixel x0 - 1 of every input row
uint off[3];                                            // the lane's pixel for every tap column, bytes from there
void rows()
{
    row[0] = ip + uint64_t(int64_t((y0 - 1) * W + x0 - 1) * int64_t(cpair * 4u));
    [[unroll]] for (uint r = 1u; r < %(TH)du + 2u; r++)
        row[r] = row[r - 1u] + uint64_t(uint(W) * cpair * 4u);
    [[unroll]] for (uint t = 0u; t < 3u; t++)
        off[t] = (n + t) * cpair * 4u;
}

// input tile q = row * %(NC)d + s of the task: 16 pixels of input row y0 - 1 + row, tap column s / %(CB)d, channels 16 (s %% %(CB)d) ..
coopmat<float16_t, %(CM)s, gl_MatrixUseA> fetch_a(uint q, bool edge)
{
    uint s = q %% %(NC)du, r = q / %(NC)du, tc = s / %(CB)du;
    int gy = y0 - 1 + int(r), gx = x0 - 1 + int(tc);
    uvec4 q0 = uvec4(0u), q1 = uvec4(0u);
    if (!edge || (gy >= 0 && gy < H && gx + int(n) >= 0 && gx + int(n) < W)) {
        uint64_t a = row[r] + uint64_t(off[tc]) + uint64_t((s %% %(CB)du) * 32u);
        %(LOADA)s
    }
    coopmat<float16_t, %(CM)s, gl_MatrixUseA> m;
    NVX_SET8(m, 0u, q0)
    NVX_SET8(m, 8u, q1)
    return m;
}
'''
POOL_SWEEP = r'''
void sweep(bool edge)
{
    const f16vec2 k001 = f16vec2(uint16BitsToFloat16(nvx_f2h(uintBitsToFloat(0x3C23D70AU)))), k6 = f16vec2(6.0);
    coopmat<float, %(CM)s, gl_MatrixUseAccumulator> acc[3];
    coopmat<float16_t, %(CM)s, gl_MatrixUseA> a[%(NQ)d];
    f16vec2 top[4];
    acc[0] = bias;
    [[unroll]] for (uint q = 0u; q < %(PF)du; q++)
        a[q] = fetch_a(q, edge);
    [[unroll]] for (uint r = 0u; r < %(TH)du + 2u; r++) {
        [[unroll]] for (uint s = 0u; s < %(NC)du; s++) {
            uint q = r * %(NC)du + s;
            if (q + %(PF)du < %(NQ)du)
                a[q + %(PF)du] = fetch_a(q + %(PF)du, edge);
            [[unroll]] for (uint ky = 0u; ky < 3u; ky++) {
                uint o = r - ky;                        // the output row that has input row r at tap row ky
                if (ky <= r && o < %(TH)du) {
                    acc[o %% 3u] = coopMatMulAdd(a[q], b[ky * %(NC)du + s], acc[o %% 3u]);
                    %(ROUND)s
                }
            }
        }
        if (r >= 2u) {
            // output row r - 2 is complete: acc[i] = channel n of pixel 2 i + odd
            uint o = r - 2u;
            f16vec2 v[4];
            [[unroll]] for (int i = 0; i < 4; i++) {
                v[i] = unpackFloat2x16(packFloat2x16(f16vec2(float16_t(acc[o %% 3u][2 * i]), float16_t(acc[o %% 3u][2 * i + 1]))));
                precise f16vec2 m1 = v[i] * k001;
                v[i] = min(max(max(m1, v[i]), -k6), k6);
            }
            if ((o & 1u) == 0u) {
                top = v;
            } else {
                // 2x2 pool (((v00 + v10) + v01) + v11) * 0.25: the even half does the pooled pixels 0-3, the odd half 4-7
                bool od = odd != 0u;
                int X = x0 / 2 + int(odd * 4u), Y = (y0 + int(o)) / 2;
                uint64_t oa = op + uint64_t(uint(Y * (W / 2) + x0 / 2) * cout * 2u) + uint64_t((odd * 4u * cout + zt * 16u + n) * 2u);
                [[unroll]] for (int i = 0; i < 2; i++) {
                    f16vec2 x_ = unpackFloat2x16(subgroupShuffleXor(packFloat2x16(od ? top[i] : top[i + 2]), 16u));
                    f16vec2 z_ = unpackFloat2x16(subgroupShuffleXor(packFloat2x16(od ? v[i] : v[i + 2]), 16u));
                    f16vec2 w_ = od ? v[i + 2] : v[i];
                    precise f16vec2 sum = x_ + (od ? top[i + 2] : top[i]);
                    sum = sum + (od ? z_ : w_);
                    sum = sum + (od ? w_ : z_);
                    sum = sum * f16vec2(0.25);
                    if (!edge || (Y < H2 && X + 2 * i < W2))
                        NvxU16(oa + uint64_t(cout) * uint64_t(4 * i)).v = float16BitsToUint16(sum.x);
                    if (!edge || (Y < H2 && X + 2 * i + 1 < W2))
                        NvxU16(oa + uint64_t(cout) * uint64_t(4 * i + 2)).v = float16BitsToUint16(sum.y);
                }
            }
        }
        if (r + 1u < %(TH)du)
            acc[(r + 1u) %% 3u] = bias;
    }
}
'''
POOL_TASK = r'''
void params()
{
    wp = nvx_p64(0u), bp = nvx_p64(8u), ip = nvx_p64(32u), op = nvx_p64(56u);
    cout = nvx_p32(16u), cpair = nvx_p32(52u) >> 1;      // 32-bit channel pairs per input pixel
    H = int(nvx_p32(44u)), W = int(nvx_p32(48u)), H2 = int(nvx_p32(68u)), W2 = int(nvx_p32(72u));
    lane = gl_SubgroupInvocationID, n = lane & 15u, odd = lane >> 4, zt = gl_SubgroupID;
}
void weights()
{
    [[unroll]] for (uint s = 0u; s < %(S)du; s++) {
        uint64_t wa = %(WADDR)s;
        uvec4 q0 = uvec4(0u), q1 = uvec4(0u);
        %(LOADB)s
        NVX_SET8(b[s], 0u, q0)
        NVX_SET8(b[s], 8u, q1)
    }
    bias = coopmat<float, %(CM)s, gl_MatrixUseAccumulator>(float(uint16BitsToFloat16(NvxU16(bp + uint64_t((zt * 16u + n) * 2u)).v)));
}
void task()                                             // the strip at x0, y0
{
    rows();
    if (x0 > 0 && y0 > 0 && x0 + 16 < W && y0 + %(TH)d < H && (x0 + 16) / 2 <= W2 && (y0 + %(TH)d) / 2 <= H2)
        sweep(false);                                   // all taps and all results inside the images
    else
        sweep(true);
}
'''
POOL_MAIN = r'''
void main() {
    params();
    x0 = int(gl_WorkGroupID.x) * 16, y0 = int(gl_WorkGroupID.y) * %(TH)d;
    if (x0 >= W || y0 >= H)
        return;
    weights();
    task();
}
'''


def pool_parts(CIN, COUT, TH, PF, wl):
    CB, NT = (CIN + 15) // 16, COUT // 16
    NC, S = 3 * CB, 9 * CB                 # input tiles per row, products per output element
    part = {16: 'q0 = NvxR4(a).v, q1 = NvxR4(a + 16ul).v;', 10: 'q0 = NvxR4(a).v, q1.x = NvxR1(a + 16ul).v;',
            2: 'q0.x = NvxR1(a).v;'}       # channels of the last block; the k beyond them are 0
    last = CIN - 16 * (CB - 1)
    g = dict(CM=CM, CB=CB, NC=NC, S=S, NQ=NC * (TH + 2), TH=TH, PF=PF, ROUND=_conv.ROUND % {'m': 'acc[o % 3u]'})
    g['LOADA'] = part[last] if last == 16 or CB == 1 else '''if (s %% %du != %du)
            %s
        else
            %s''' % (CB, CB - 1, part[16], part[last])
    if wl == 'frag':                       # NVIDIA's fragment layout per group of 8 channels (see _conv.conv2)
        g['WADDR'] = 'wp + uint64_t(((zt * 2u + (n >> 3)) * %du * 128u + (n & 7u) * 8u) * 2u) + uint64_t(s * 256u)' % S
        g['LOADB'] = 'q0 = NvxR4(wa).v, q1 = NvxR4(wa + 128ul).v;'
    else:                                  # 'oihw18' (block1 conv0): [channel][tap][18], a step with channels 0-15 and one with 16, 17
        assert wl == 'oihw18' and CIN == 18
        g['WADDR'] = 'wp + uint64_t((zt * 16u + n) * 324u) + uint64_t((s >> 1) * 36u)'
        g['LOADB'] = '''if ((s & 1u) == 0u)
            q0 = NvxR4(wa).v, q1 = NvxR4(wa + 16ul).v;
        else
            q0.x = NvxR1(wa + 32ul).v;'''
    return g


def conv_pool(CIN, COUT, rows=4, TH=8, PF=3, wl='frag'):
    """_conv.conv_pool's layers, CIN -> COUT channels. A wave does 16 x TH conv pixels of 16 output channels; the waves of a
    workgroup do all channels of the same strip (they share the L0 cache). rows: conv rows of NVIDIA's workgroup"""
    return (_conv.header(8) + READ + (POOL + POOL_INPUT + POOL_SWEEP + POOL_TASK + POOL_MAIN) % pool_parts(CIN, COUT, TH, PF, wl),
            ['t1_block 32 %d 1' % (COUT // 16), 't1_grid 1 2 %d %d 1 1' % (rows, TH)])


# The input tile of the bot layers. The output pixels (2m-1, 2m) x (2n-1, 2n) read the same four texels (m-1, m) x (n-1, n):
# an invocation does such a 2x2 block for 8 channels, a quarter of the loads of a pixel at a time
UPSAMPLE = r'''
    // 2x upsample (align_corners = false) into the tile; per element the PTX's operations (_up2x.py), outside: f16 +0
    bool edge_ = x0 == 0 || y0 == 0 || x0 + %(TW)d >= Wo || y0 + %(TH)d >= Ho;
    for (uint e = lid; e < %(NBLK)du * %(NQ)du; e += nthr) {
        uint h_ = e %% %(NQ)du, b_ = e / %(NQ)du, bx_ = b_ %% %(BLW)du, by_ = b_ / %(BLW)du;
        int m_ = (x0 >> 1) + int(bx_), n_ = (y0 >> 1) + int(by_), mw_ = int(Wi) - 1, mh_ = int(Hi) - 1;
        uint tx0_ = uint(min(max(m_ - 1, 0), mw_)), tx1_ = uint(min(m_, mw_));
        uint ty0_ = uint(min(max(n_ - 1, 0), mh_)) * Wi, ty1_ = uint(min(n_, mh_)) * Wi;
        uvec4 q00_ = NvxU32x4a4(ip + uint64_t(((ty0_ + tx0_) * cpi + 4u * h_) * 4u)).v;
        uvec4 q01_ = NvxU32x4a4(ip + uint64_t(((ty0_ + tx1_) * cpi + 4u * h_) * 4u)).v;
        uvec4 q10_ = NvxU32x4a4(ip + uint64_t(((ty1_ + tx0_) * cpi + 4u * h_) * 4u)).v;
        uvec4 q11_ = NvxU32x4a4(ip + uint64_t(((ty1_ + tx1_) * cpi + 4u * h_) * 4u)).v;
        // weights of the texels m-1, m: 0.75, 0.25 for the odd pixel 2m-1, 0.25, 0.75 for the even one, 1.25, -0.25 for pixel 0
        float16_t cl0_ = float16_t(0.75), cl1_ = float16_t(0.25);
        float16_t cr0_ = m_ == 0 ? float16_t(1.25) : cl1_, cr1_ = m_ == 0 ? float16_t(-0.25) : cl0_;
        float16_t cb0_ = n_ == 0 ? float16_t(1.25) : cl1_, cb1_ = n_ == 0 ? float16_t(-0.25) : cl0_;
        uvec4 oa_, ob_, oc_, od_;
        [[unroll]] for (uint c_ = 0u; c_ < 4u; c_++) {
            precise f16vec2 p00_ = unpackFloat2x16(q00_[c_]), p01_ = unpackFloat2x16(q01_[c_]);
            precise f16vec2 p10_ = unpackFloat2x16(q10_[c_]), p11_ = unpackFloat2x16(q11_[c_]);
            // row = fma(wx1, texel m, RNE(wx0 * texel m-1)), out = fma(wy1, row n, RNE(wy0 * row n-1))
            precise f16vec2 u_ = p00_ * cl0_, v_ = p10_ * cl0_;
            precise f16vec2 lt_ = fma(p01_, f16vec2(cl1_), u_), lb_ = fma(p11_, f16vec2(cl1_), v_);
            u_ = p00_ * cr0_, v_ = p10_ * cr0_;
            precise f16vec2 rt_ = fma(p01_, f16vec2(cr1_), u_), rb_ = fma(p11_, f16vec2(cr1_), v_);
            u_ = lt_ * cl0_, v_ = rt_ * cl0_;
            precise f16vec2 a_ = fma(lb_, f16vec2(cl1_), u_), d_ = fma(rb_, f16vec2(cl1_), v_);
            oa_[c_] = packFloat2x16(a_);
            ob_[c_] = packFloat2x16(d_);
            u_ = lt_ * cb0_, v_ = rt_ * cb0_;
            a_ = fma(lb_, f16vec2(cb1_), u_), d_ = fma(rb_, f16vec2(cb1_), v_);
            oc_[c_] = packFloat2x16(a_);
            od_[c_] = packFloat2x16(d_);
        }
        [[dont_flatten]] if (edge_) {
            bool l_ = m_ > 0 && 2 * m_ <= Wo, r_ = 2 * m_ < Wo, t_ = n_ > 0 && 2 * n_ <= Ho, d_ = 2 * n_ < Ho;
            oa_ = l_ && t_ ? oa_ : uvec4(0u);
            ob_ = r_ && t_ ? ob_ : uvec4(0u);
            oc_ = l_ && d_ ? oc_ : uvec4(0u);
            od_ = r_ && d_ ? od_ : uvec4(0u);
        }
        [[dont_flatten]] if (e < %(NBLK)du * %(NQ)du) {
            uint a0_ = by_ * %(RS2)du + bx_ * %(CS)du + h_ * 4u;
            [[unroll]] for (uint c_ = 0u; c_ < 4u; c_++) {
                smem[a0_ + c_] = oa_[c_];
                smem[a0_ + %(CS2)du + c_] = ob_[c_];
                smem[a0_ + %(RS)du + c_] = oc_[c_];
                smem[a0_ + %(RS)du + %(CS2)du + c_] = od_[c_];
            }
        }
    }
'''


def upsample(TW, TH, CB):
    """GLSL: TW x TH output pixels from (x0, y0) with a halo of one, 16 * CB channels, to shared memory (CS halves per pixel).
    Needs lid, nthr, ip, Hi, Wi, cpi, Ho, Wo"""
    CS = 16 * CB + _conv.PAD
    RS = (TW + 2) * CS // 2               # words per tile row
    return UPSAMPLE % dict(TW=TW, TH=TH, NQ=2 * CB, BLW=TW // 2 + 1, NBLK=(TW // 2 + 1) * (TH // 2 + 1), CS=CS, CS2=CS // 2, RS=RS, RS2=2 * RS)


BOT0 = r'''
uint64_t wp, op;
int Ho, Wo, x0, y0;
uint lane, n, odd, zt;
coopmat<float16_t, %(CM)s, gl_MatrixUseB> b[%(S)d];
coopmat<float, %(CM)s, gl_MatrixUseAccumulator> bias;
%(TRADE)s%(FETCH_B)s
void finish(coopmat<float, %(CM)s, gl_MatrixUseAccumulator> acc, uint o, bool edge)
{
    const f16vec2 k001 = f16vec2(uint16BitsToFloat16(nvx_f2h(uintBitsToFloat(0x3C23D70AU)))), k6 = f16vec2(6.0);
    uint v[4];
    [[unroll]] for (int i = 0; i < 4; i++) {
        // the maximum of a NaN and its product is that NaN, as in the PTX (_conv.bot0)
        f16vec2 h = unpackFloat2x16(packFloat2x16(f16vec2(float16_t(acc[2 * i]), float16_t(acc[2 * i + 1]))));
        precise f16vec2 m1 = h * k001;
        h = max(m1, h);
        if (zt / %(NTT)du >= %(CLAMPJ)du)
            h = min(max(h, -k6), k6);
        v[i] = packFloat2x16(h);
    }
    uvec4 c = trade(v);
    uint64_t row = op + uint64_t(((uint(y0 + int(o)) * uint(Wo) + uint(x0)) * %(CT)du + (zt %% %(NTT)du) * 16u) * 2u);
    [[unroll]] for (uint d = 0u; d < 4u; d++)
        if (!edge || (y0 + int(o) < Ho && x0 + int(out_px() + 2u * d) < Wo))
            NvxU32(row + uint64_t((out_px() * %(CT)du + (n & 14u)) * 2u) + uint64_t(d * %(CT)du * 4u)).v = c[d];
}

void products(bool edge)
{
%(MMA)s
}

void main() {
    uint64_t bp = nvx_p64(8u), ip = nvx_p64(32u);
    uint Hi = nvx_p32(44u), Wi = nvx_p32(48u), cpi = nvx_p32(52u) >> 1;
    Ho = int(nvx_p32(84u)), Wo = int(nvx_p32(88u)), wp = nvx_p64(0u);
    uint lid = gl_LocalInvocationIndex, nthr = gl_WorkGroupSize.x * gl_WorkGroupSize.y;
    x0 = int(gl_WorkGroupID.x) * 16, y0 = int(gl_WorkGroupID.y) * %(TH)d;
    if (x0 >= Wo || y0 >= Ho)
        return;
    lane = gl_SubgroupInvocationID, n = lane & 15u, odd = lane >> 4, zt = gl_WorkGroupID.z * %(NT)du + gl_SubgroupID;
    op = nvx_p64(56u + 8u * (zt / %(NTT)du));
    [[unroll]] for (uint s = 0u; s < %(NB)du; s++)
        b[s] = fetch_b(s);
    bias = coopmat<float, %(CM)s, gl_MatrixUseAccumulator>(float(uint16BitsToFloat16(NvxU16(bp + uint64_t((zt * 16u + n) * 2u)).v)));
%(UPSAMPLE)s
    barrier();
    if (x0 + 16 <= Wo && y0 + %(TH)d <= Ho)
        products(false);
    else
        products(true);
}
'''


def bot0(CIN, CT, clamp_from, grid, TH, NT, PF):
    """_conv.bot0's layers: CIN input channels, three tensors of CT channels (those from clamp_from on are clamped). A workgroup
    does 16 x TH output pixels of NT of the 16-channel tiles, one wave each; grid: NVIDIA's (pixel rows of a workgroup, z)."""
    CB = CIN // 16
    assert 3 * CT // 16 % NT == 0
    mma, NB = products(CB, TH, PF)
    g = dict(CM=CM, TRADE=TRADE, S=9 * CB, TH=TH, NT=NT, NB=NB, CT=CT, NTT=CT // 16, CLAMPJ=clamp_from, UPSAMPLE=upsample(16, TH, CB), MMA=mma)
    g['FETCH_B'] = FETCH_B % g
    return (_conv.header(18 * (CIN + _conv.PAD) * (TH + 2)) + READ + BOT0 % g,
            ['t1_block 32 %d 1' % NT, 't1_grid 1 2 %d %d %d %d' % (grid[0], TH, 3 * CT // 16 // NT, grid[1])])


BOT1 = r'''
void main() {
    uint z = gl_WorkGroupID.z;%(PARAMS)s
    uint lid = gl_LocalInvocationIndex, nthr = gl_WorkGroupSize.x * gl_WorkGroupSize.y;
    int x0 = int(gl_WorkGroupID.x) * %(TW)d, ys = int(gl_WorkGroupID.y) * %(TH)d;
    if (x0 >= Wo || ys >= Ho)
        return;
    uint lane = gl_SubgroupInvocationID, w = gl_SubgroupID, col = lane & 15u;
    // the lane's column: channel base + ci of the output row that takes the input row as its row ky
    uint ky = min(col / 5u, 2u), ci = min(col - ky * 5u, cnt - 1u);
    bool done = ky == 2u && col - ky * 5u < cnt;
    coopmat<float16_t, %(CM)s, gl_MatrixUseB> b[%(S)d];
    [[unroll]] for (uint s = 0u; s < %(S)du; s++) {
        uint64_t a = wp + uint64_t(((ky * %(S)du + s) * 128u + (base + ci) * 8u) * 2u);
        uvec4 q0 = NvxR4(a).v, q1 = NvxR4(a + 128ul).v;
        NVX_SET8(b[s], 0u, q0)
        NVX_SET8(b[s], 8u, q1)
    }
    float bias = float(uint16BitsToFloat16(NvxU16(bp + uint64_t((base + ci) * 2u)).v));
    coopmat<float, %(CM)s, gl_MatrixUseAccumulator> acc = coopmat<float, %(CM)s, gl_MatrixUseAccumulator>(bias);
    uint stg = (%(STG)du + w * %(STEP)du + (lane >> 4) * 3u) * 2u + ci;      // halves: pixel (lane >> 4), channel ci
    for (uint c = 0u; c < %(NC)du; c++) {
        int y0 = ys + int(c) * %(CR)d;                  // input rows y0 - 1 .., finishes the output rows y0 - 2 ..
        if (y0 - 2 >= Ho)
            break;
        if (c != 0u)
            barrier();                                  // the other waves are done with the window
%(UPSAMPLE)s
        barrier();
        [[unroll]] for (uint r = 0u; r < %(CR)du; r++) {
            [[unroll]] for (int i = 0; i < 8; i++) {
                float v = subgroupClusteredRotate(acc[i], 11u, 16u);         // 5 columns further
                acc[i] = ky == 0u ? bias : v;
            }
            [[unroll]] for (uint s = 0u; s < %(S)du; s++) {
                coopmat<float16_t, %(CM)s, gl_MatrixUseA> a;
                coopMatLoad(a, smh, (r * %(RS)du + w * %(CS)du * 8u) * 2u + (s / %(CB)du) * %(CS)du + (s %% %(CB)du) * 16u, %(CS)du, gl_CooperativeMatrixLayoutRowMajor);
                acc = coopMatMulAdd(a, b[s], acc);
                %(ROUND)s
            }
            [[dont_flatten]] if (done)
                [[unroll]] for (int i = 0; i < 8; i++)
                    smh[stg + (r * 16u + 2u * uint(i)) * 6u] = float16_t(acc[i]);
        }
        subgroupMemoryBarrierShared(); subgroupBarrier();
        [[unroll]] for (uint q = 0u; q < %(NEP)du; q++) {
            uint e = lane + 32u * q, sa = %(STG)du + w * %(STEP)du + e * 3u;
            int gx = x0 + int(w * 16u + (e & 15u)), gy = y0 - 2 + int(e >> 4);
            if (gx >= Wo || gy >= Ho || gy < ys)
                continue;
            uint k = uint(gy * Wo + gx);%(WHOLE)s
            for (uint i = 0u; i < cnt; i++) {
                float16_t d = smh[sa * 2u + i];%(ONE)s
            }
        }
    }
}
'''
BOT1_B0 = dict(PARAMS=r'''
    uint64_t wp = nvx_p64(0u), bp = nvx_p64(8u), ip = nvx_p64(32u + 8u * z);
    uint Hi = nvx_p32(60u), Wi = nvx_p32(64u), cpi = nvx_p32(68u) >> 1;
    int Ho = int(nvx_p32(84u + 24u * z)), Wo = int(nvx_p32(88u + 24u * z));
    uint cnt = nvx_p32(92u + 24u * z);
    uint base = z == 0u ? 0u : (z == 1u ? nvx_p32(92u) : nvx_p32(92u) + nvx_p32(116u));
    uint64_t op = nvx_p64(72u + 24u * z);''', WHOLE=r'''
            if (cnt == 4u) {                             // whole pairs
                f16vec2 o0 = unpackFloat2x16(smem[sa]), o1 = unpackFloat2x16(smem[sa + 1u]);
                if (z != 0u) {
                    o0 = min(max(o0, f16vec2(-6.0)), f16vec2(6.0));
                    o1 = min(max(o1, f16vec2(-6.0)), f16vec2(6.0));
                }
                NvxU32x2(op + uint64_t(k * 8u)).v = uvec2(packFloat2x16(o0), packFloat2x16(o1));
                continue;
            }''', ONE=r'''
                float16_t o = z == 0u ? d : min(max(d, float16_t(-6.0)), float16_t(6.0));
                NvxU16(op + uint64_t((k * cnt + i) * 2u)).v = float16BitsToUint16(o);''')
BOT1_B1 = dict(PARAMS=r'''
    uint64_t wp = nvx_p64(0u), bp = nvx_p64(8u), ip = nvx_p64(32u + 8u * z), rp = nvx_p64(56u + 8u * z);
    uint Hi = nvx_p32(84u), Wi = nvx_p32(88u), cpi = nvx_p32(92u) >> 1;
    int Ho = int(nvx_p32(108u + 16u * z)), Wo = int(nvx_p32(112u + 16u * z));
    uint cnt = nvx_p32(116u + 16u * z);
    uint base = z == 0u ? 0u : (z == 1u ? nvx_p32(116u) : nvx_p32(116u) + nvx_p32(132u));
    uint64_t op = nvx_p64(96u);''', WHOLE=r'''
            if (z == 0u && cnt == 4u) {                  // whole pairs
                uvec2 rs = NvxU32x2(rp + uint64_t(k * 8u)).v;
                precise f16vec2 o0 = fma(unpackFloat2x16(rs.x), f16vec2(2.0), unpackFloat2x16(smem[sa]));
                precise f16vec2 o1 = fma(unpackFloat2x16(rs.y), f16vec2(2.0), unpackFloat2x16(smem[sa + 1u]));
                NvxU32x2(op + uint64_t(k * 16u)).v = uvec2(packFloat2x16(o0), packFloat2x16(o1));
                continue;
            }''', ONE=r'''
                float16_t rs = uint16BitsToFloat16(NvxU16(rp + uint64_t((k * cnt + i) * 2u)).v);
                precise float16_t o0 = fma(rs, float16_t(2.0), d), o1 = min(max(d, float16_t(-6.0)), float16_t(6.0)) + rs;
                NvxU16(op + uint64_t((k * 8u + base + i) * 2u)).v = float16BitsToUint16(z == 0u ? o0 : o1);''')


def bot1(CIN, layer, grid, waves, CR, NC):
    """_conv.bot1's layers: CIN input channels, 8 output channels of which slice z keeps cnt <= 5. A workgroup does
    16 * waves pixels x (NC * CR - 2) output rows, in NC windows of CR input rows (shared memory holds one). Between two rows
    the sums move on to the next tap row, 5 columns further. grid: pixels and rows of NVIDIA's workgroup."""
    CB, TW, TH = CIN // 16, 16 * waves, NC * CR - 2
    CS = CIN + _conv.PAD
    RS = (TW + 2) * CS // 2
    STG = RS * CR                          # words: a window's results, [wave][row][16 pixels] of 6 halves
    g = dict(CM=CM, CB=CB, S=3 * CB, TW=TW, TH=TH, CR=CR, NC=NC, CS=CS, RS=RS, STG=STG, STEP=CR * 48, NEP=CR // 2,
             ROUND=_conv.ROUND % {'m': 'acc'}, UPSAMPLE=upsample(TW, CR - 2, CB), **layer)
    src = _conv.header((STG + waves * CR * 48) * 2).replace('#extension GL_EXT_shared_memory_block : require\n',
                                                          '#extension GL_EXT_shared_memory_block : require\n#extension GL_KHR_shader_subgroup_rotate : require\n', 1)
    return src + READ + BOT1 % g, ['t1_block 32 %d 1' % waves, 't1_grid %d %d %d %d 1 1' % (grid[0], TW, grid[1], TH)]
