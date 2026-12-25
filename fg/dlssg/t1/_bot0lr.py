# custom_block{0,1}_conv_bot0_hf_kernel computed at the resolution of its input (fast accumulation only, not bit-exact);
# see _bot1lr.py for the idea. Every warp makes 16 channels of one of the four output pixels an input pixel covers and
# keeps the folded weights for them in registers.
# Outermost output pixels: the 3 folded taps along an axis are an invertible combination of the layer's 3 taps, so
# "taps outside the upsampled image read zero" is the same product with other input values. With L1 the edge pixel and
# L2 its inner neighbour, the inputs (-L1/2, 3/2 L1, L2 - 3/2 L1) replace (L0 = L1, L1, L2).
import _conv
from _conv import CM, header


def bot0(CB, CT, NTENS, TH, NTW, groups, clamp_from):
    """params as _conv.bot0 (the output is 2x the input). Workgroup: 16 x TH input pixels, NTW 16-channel tiles x 4 phases."""
    S, CIN, CP = 9 * CB, 16 * CB, 8 * CB
    NTALL = NTENS * CT // 16
    NGRP = NTALL // NTW
    assert NTALL % NTW == 0 and groups % NGRP == 0 and TH <= 16
    warps = 4 * NTW
    CS = CIN + _conv.PAD
    TIN = 18 * (TH + 2) * CS            # clamped input tile
    ETB = TIN                           # its rows for the image's first / last output row [2][ly][18]
    ELR = ETB + 2 * 3 * 18 * CS         # its pixels for the first / last output column [phase][tap][row]
    STG = (max(ELR + (4 * 9 * TH + 16 - TH) * CS, warps * 3 * 256) + 7) // 8 * 8
    if _conv.SMALL_LDS:
        # a WMMA on an edge column reads 16 rows, of which TH exist: let the rest of the last one be results of other warps
        # (those rows of its product are never stored)
        STG = (max(ELR + 4 * 9 * TH * CS, warps * 3 * 256) + 7) // 8 * 8
    TOT = STG + warps * 256
    N = warps * 32
    NIN = 18 * (TH + 2) * (CIN // 8)
    g = dict(CB=CB, S=S, CIN=CIN, CP=CP, C8=CIN // 8, CS=CS, TH=TH, ETB=ETB, ELR=ELR, STG=STG, N=N, NIN=NIN, NTW=NTW,
             NPF=(NIN + N - 1) // N, CM=CM, NGRP=NGRP, NTT=CT // 16, CT=CT, CLAMPJ=clamp_from)
    g['PUTI'] = _conv.put8('p * %(CS)du + c8 * 8u' % g, 'pf[i_]')
    body = r'''
uint64_t op;
int Ho, Wo;
uint tt16, stg;
bool doclamp;

// leaky 0.01, clamp to [-6, 6]; 8 channels of an output pixel per invocation
void emit(int gx, int gy) {
    uvec4 v = smv[(stg >> 3) + gl_SubgroupInvocationID];
    [[unroll]] for (uint q = 0u; q < 4u; q++) {
        f16vec2 h = unpackFloat2x16(v[q]);
        h = max(h * unpackFloat2x16(0x211F211Fu), h);     // 0.01 rounded to nearest (glslang truncates a half literal)
        if (doclamp)
            h = min(max(h, f16vec2(-6.0)), f16vec2(6.0));
        v[q] = packFloat2x16(h);
    }
    NvxU32x4a4(op + uint64_t(uint(gy * Wo + gx) * %(CT)du + tt16 + (gl_SubgroupInvocationID & 1u) * 8u) * 2ul).v = v;
}

// taps of an edge pixel: value l = x * (centre pixel) + y * (pixel l)
vec2 edge(bool on, uint a, uint l) {
    if (!on)
        return vec2(0.0, 1.0);
    if (a != 0u)
        l = 2u - l;
    return l == 0u ? vec2(-0.5, 0.0) : (l == 1u ? vec2(1.5, 0.0) : vec2(-1.5, 1.0));
}

vec2 tilepx(uint row, uint px, uint kp) { return vec2(unpackFloat2x16(smem[((row * 18u + px) * %(CS)du >> 1) + kp])); }

// taps h of the upsampled image around output pixel 2x + a -> tap l of the input around x
vec4 fold(uint a, uint l, vec4 h0, vec4 h1, vec4 h2) {
    if (a == 0u)
        return l == 0u ? 0.75 * h0 + 0.25 * h1 : (l == 1u ? 0.25 * h0 + 0.75 * (h1 + h2) : 0.25 * h2);
    return l == 0u ? 0.25 * h0 : (l == 1u ? 0.75 * (h0 + h1) + 0.25 * h2 : 0.25 * h1 + 0.75 * h2);
}

vec4 up4(uvec4 v, uint q) { return vec4(vec2(unpackFloat2x16(v[q])), vec2(unpackFloat2x16(v[q + 1u]))); }
uvec2 pk4(vec4 v) { return uvec2(packFloat2x16(f16vec2(v.xy)), packFloat2x16(f16vec2(v.zw))); }

void main() {
    uint64_t wp = nvx_p64(0u), bp = nvx_p64(8u), ip = nvx_p64(32u);
    uint Hi = nvx_p32(44u), Wi = nvx_p32(48u), cpi = nvx_p32(52u) >> 1;
    Ho = int(nvx_p32(84u)); Wo = int(nvx_p32(88u));
    uint w = gl_SubgroupID, inv = gl_SubgroupInvocationID, lid = w * 32u + inv;
    uint T = (gl_WorkGroupID.x %% %(NGRP)du) * %(NTW)du + (w >> 2), ay = (w >> 1) & 1u, ax = w & 1u;
    uint j = T / %(NTT)du;
    op = nvx_p64(56u + 8u * j);     // pointer parameters: 0 8 32 56 64 72
    tt16 = (T %% %(NTT)du) * 16u;
    doclamp = j >= %(CLAMPJ)du;
    stg = %(STG)du + w * 256u;
    uint ntx = (Wi + 15u) / 16u, nty = (Hi + %(TH)du - 1u) / %(TH)du;
    uint tt = gl_WorkGroupID.x / %(NGRP)du, step_ = gl_NumWorkGroups.x / %(NGRP)du, nt = tt;
    uvec4 pf[%(NPF)d];
    #define FETCH() if (nt < ntx * nty) { \
        int nx0 = int(nt %% ntx) * 16, ny0 = int(nt / ntx) * %(TH)d; \
        [[unroll]] for (uint i_ = 0u; i_ < %(NPF)du; i_++) { \
            uint e = lid + %(N)du * i_, c8 = e %% %(C8)du, p = e / %(C8)du; \
            if (e < %(NIN)du) { \
                uint gx = uint(clamp(nx0 - 1 + int(p %% 18u), 0, int(Wi) - 1)), gy = uint(clamp(ny0 - 1 + int(p / 18u), 0, int(Hi) - 1)); \
                pf[i_] = NvxU32x4a4(ip + uint64_t(((gy * Wi + gx) * cpi + c8 * 4u) * 4u)).v; \
            } \
        } \
    }
    FETCH()
    // bias: the C operand, every row the same
    coopmat<float16_t, %(CM)s, gl_MatrixUseAccumulator> c16;
    {
        uint c = inv & 15u, bv = uint(NvxU16(bp + uint64_t(T * 16u + (c & 14u)) * 2ul).v) | (uint(NvxU16(bp + uint64_t(T * 16u + (c | 1u)) * 2ul).v) << 16);
        smem[(stg >> 1) + (c >> 1)] = bv;
        subgroupMemoryBarrierShared(); subgroupBarrier();
        coopMatLoad(c16, smh, stg, 0u, gl_CooperativeMatrixLayoutRowMajor);
        subgroupMemoryBarrierShared(); subgroupBarrier();
    }
    // folded weights: B[k][n] of channel T * 16 + n, for each channel block of the input 3 x 3 input taps, through LDS (built
    // in the registers directly, the loads of all blocks are issued first and the shader spills)
    coopmat<float16_t, %(CM)s, gl_MatrixUseB> bw[%(S)d];
    [[unroll]] for (uint cb = 0u; cb < %(CB)du; cb++) {
        uint n = inv >> 1, kh = inv & 1u, z = T * 2u + (n >> 3);
        uvec4 h[9];
        [[unroll]] for (uint t = 0u; t < 9u; t++)
            h[t] = NvxU32x4(wp + uint64_t(((z * %(S)du + t * %(CB)du + cb) * 128u + kh * 64u + (n & 7u) * 8u) * 2u)).v;
        [[unroll]] for (uint ly = 0u; ly < 3u; ly++) {
            vec4 a[3], b[3];
            [[unroll]] for (uint kx = 0u; kx < 3u; kx++) {
                a[kx] = fold(ay, ly, up4(h[kx], 0u), up4(h[kx + 3u], 0u), up4(h[kx + 6u], 0u));
                b[kx] = fold(ay, ly, up4(h[kx], 2u), up4(h[kx + 3u], 2u), up4(h[kx + 6u], 2u));
            }
            [[unroll]] for (uint lx = 0u; lx < 3u; lx++)
                smv[(w * 3u + lx) * 32u + n * 2u + kh] = uvec4(pk4(fold(ax, lx, a[0], a[1], a[2])), pk4(fold(ax, lx, b[0], b[1], b[2])));
            subgroupMemoryBarrierShared(); subgroupBarrier();
            [[unroll]] for (uint lx = 0u; lx < 3u; lx++)
                coopMatLoad(bw[(ly * 3u + lx) * %(CB)du + cb], smh, (w * 3u + lx) * 256u, 16u, gl_CooperativeMatrixLayoutColumnMajor);
            subgroupMemoryBarrierShared(); subgroupBarrier();
        }
    }
    for (; tt < ntx * nty; tt = nt) {
        barrier();
        [[unroll]] for (uint i_ = 0u; i_ < %(NPF)du; i_++) {
            uint e = lid + %(N)du * i_, c8 = e %% %(C8)du, p = e / %(C8)du;
            if (e < %(NIN)du)
                %(PUTI)s
        }
        nt = tt + step_;
        FETCH()
        int x0 = int(tt %% ntx) * 16, y0 = int(tt / ntx) * %(TH)d;
        barrier();
        bool top = y0 == 0, bot = y0 + %(TH)d >= int(Hi), lef = x0 == 0, rig = x0 + 16 >= int(Wi);
        if (top || bot)
            for (uint e = lid; e < 2u * 3u * 18u * %(CP)du; e += %(N)du) {
                uint kp = e %% %(CP)du, q = e / %(CP)du, p = q %% 18u, ly = q / 18u %% 3u, tb = q / 54u;
                if (tb == 0u ? top : bot) {
                    uint r = tb == 0u ? 0u : uint(int(Hi) - 1 - y0);
                    vec2 c = edge(true, tb, ly);
                    smem[((%(ETB)du + q * %(CS)du) >> 1) + kp] = packFloat2x16(f16vec2(c.x * tilepx(r + 1u, p, kp) + c.y * tilepx(r + ly, p, kp)));
                }
            }
        if (lef || rig)
            for (uint e = lid; e < 4u * 9u * %(TH)du * %(CP)du; e += %(N)du) {
                uint kp = e %% %(CP)du, q = e / %(CP)du, r = q %% %(TH)du, t = q / %(TH)du %% 9u, ph = q / %(TH)du / 9u;
                uint ex = ph & 1u, ey = ph >> 1, ly = t / 3u, lx = t %% 3u;
                if (ex == 0u ? lef : rig) {
                    uint i = ex == 0u ? 0u : uint(int(Wi) - 1 - x0);
                    vec2 cx = edge(true, ex, lx), cy = edge(ey == 0u ? y0 + int(r) == 0 : y0 + int(r) == int(Hi) - 1, ey, ly);
                    vec2 a = cx.x * tilepx(r + 1u, i + 1u, kp) + cx.y * tilepx(r + 1u, i + lx, kp);
                    vec2 b = cx.x * tilepx(r + ly, i + 1u, kp) + cx.y * tilepx(r + ly, i + lx, kp);
                    smem[((%(ELR)du + q * %(CS)du) >> 1) + kp] = packFloat2x16(f16vec2(cy.x * a + cy.y * b));
                }
            }
        if (top || bot || lef || rig)
            barrier();
        int ie = ax == 0u ? (lef ? 0 : -1) : (rig ? int(Wi) - 1 - x0 : -1);        // this phase's edge column in the tile
        for (uint r = 0u; r < %(TH)du; r++) {
            int y = y0 + int(r);
            if (y >= int(Hi))
                break;
            uint at = (ay == 0u ? y == 0 : y == int(Hi) - 1) ? %(ETB)du + ay * %(ETB1)du : r * %(ROW)du;
            coopmat<float, %(CM)s, gl_MatrixUseAccumulator> acc = coopmat<float, %(CM)s, gl_MatrixUseAccumulator>(c16);
            [[unroll]] for (uint s = 0u; s < %(S)du; s++) {
                uint t = s / %(CB)du, cb = s %% %(CB)du;
                coopmat<float16_t, %(CM)s, gl_MatrixUseA> a;
                coopMatLoad(a, smh, at + (t / 3u * 18u + t %% 3u) * %(CS)du + cb * 16u, %(CS)du, gl_CooperativeMatrixLayoutRowMajor);
                acc = coopMatMulAdd(a, bw[s], acc);
            }
            coopMatStore(coopmat<float16_t, %(CM)s, gl_MatrixUseAccumulator>(acc), smh, stg, 16u, gl_CooperativeMatrixLayoutRowMajor);
            subgroupMemoryBarrierShared(); subgroupBarrier();
            int i = int(inv >> 1);
            if (x0 + i < int(Wi) && i != ie)
                emit(2 * (x0 + i) + int(ax), 2 * y + int(ay));
            subgroupMemoryBarrierShared(); subgroupBarrier();
        }
        if (ie >= 0) {                                      // the edge column: 16 rows of one WMMA are rows of the tile
            uint at = %(ELR)du + (ay * 2u + ax) * %(ELR1)du;
            coopmat<float, %(CM)s, gl_MatrixUseAccumulator> acc = coopmat<float, %(CM)s, gl_MatrixUseAccumulator>(c16);
            [[unroll]] for (uint s = 0u; s < %(S)du; s++) {
                coopmat<float16_t, %(CM)s, gl_MatrixUseA> a;
                coopMatLoad(a, smh, at + s / %(CB)du * %(ELRT)du + s %% %(CB)du * 16u, %(CS)du, gl_CooperativeMatrixLayoutRowMajor);
                acc = coopMatMulAdd(a, bw[s], acc);
            }
            coopMatStore(coopmat<float16_t, %(CM)s, gl_MatrixUseAccumulator>(acc), smh, stg, 16u, gl_CooperativeMatrixLayoutRowMajor);
            subgroupMemoryBarrierShared(); subgroupBarrier();
            int r = int(inv >> 1);
            if (r < %(TH)d && y0 + r < int(Hi))
                emit(2 * (x0 + ie) + int(ax), 2 * (y0 + r) + int(ay));
            subgroupMemoryBarrierShared(); subgroupBarrier();
        }
    }
}
'''
    g.update(ROW=18 * CS, ETB1=3 * 18 * CS, ELR1=9 * TH * CS, ELRT=TH * CS)
    return header(TOT) + body % g, ['t1_block 32 %d 1' % warps, 't1_fixed %d 1 1' % groups]
