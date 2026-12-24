# 3x3 convolution + 2x2 average pool (params and epilogue of _conv.conv_pool) for layers whose channel count C_in is not
# a multiple of 16 (convPre: 10, block1 conv0: 18). Fast accumulation only, not bit-exact: the sums run in another order.
#
# One WMMA step per tap and 16-channel block leaves 6 of 16 (C_in = 10) or 7 of 16 (18) products of a step empty. The 3 taps
# of an image row are 3 * C_in consecutive halves of the input buffer, so here every pixel of the tile holds that strip and
# a step takes the next 16 halves of it whatever tap they belong to: 6 steps instead of 9, and 12 instead of 18.
# (One dense tile that the strips overlap in would be smaller, but its rows start at 4-byte addresses: twice the time.)
import _conv
from _conv import CM, header


def conv_pool(C, C_out, TH, NT, wl, groups):
    """Workgroup: `groups` persistent ones, 16 x TH conv pixels per tile, NT = all 16-channel tiles; warp = (tile nt, row r),
       weights in registers."""
    assert C % 2 == 0 and NT * 16 == C_out and TH % 2 == 0
    M = (3 * C + 15) // 16              # steps per image row of taps
    S = 3 * M
    warps, CW = TH * NT, NT * 16
    N = warps * 32
    CS = M * 16 + _conv.PAD
    TIN = 16 * (TH + 2) * CS            # input strips [row][pixel][3 taps x C, padded]
    WOFF = 0                            # weights: only until every warp has loaded its tiles
    TIN = max(TIN, S * NT * 256)
    BOFF = TIN
    STG = BOFF + NT * 256               # conv results [TH][16][CW]
    TOT = STG + TH * 16 * CW
    NIN = 16 * (TH + 2) * M * 2
    g = dict(C=C, CP=C // 2, C3=3 * C, M=M, S=S, TH=TH, NT=NT, CW=CW, CW2=CW // 2, N=N, NIN=NIN, NPF=(NIN + N - 1) // N, WOFF=WOFF,
             BOFF=BOFF, STG=STG, NW=S * NT * 128, NB=NT * 256, NP=8 * (TH // 2) * (CW // 2), CM=CM, NTRB=9 * ((C + 15) // 16))
    g['W'] = {'frag': 'NvxU32(wp + uint64_t(((nt * 2u + (n >> 3)) * %(NTRB)du * 128u + (ky * 3u + kx) * 128u + (ch >> 3) * 64u + (n & 7u) * 8u + (ch & 7u)) * 2u)).v',
              'oihw18': 'NvxU32(wp + uint64_t((nt * 16u + n) * 81u + (ky * 3u + kx) * 9u + (ch >> 1)) * 4ul).v'}[wl] % g
    assert wl != 'frag' or C <= 16
    g['PUTI'] = _conv.put8('(e / %du) * %du + (e %% %du) * 8u' % (M * 2, CS, M * 2), 'pf[i_]')
    body = r'''
void main() {
    uint64_t wp = nvx_p64(0u), bp = nvx_p64(8u), ip = nvx_p64(32u), op = nvx_p64(56u);
    uint cout2 = nvx_p32(16u) >> 1;
    int H = int(nvx_p32(44u)), W = int(nvx_p32(48u));
    uint cpair = nvx_p32(52u) >> 1;                       // input pixel stride (pairs); pairs >= cpair read 0
    int H2 = int(nvx_p32(68u)), W2 = int(nvx_p32(72u));
    uint w = gl_SubgroupID, r = w %% %(TH)du, wt = w / %(TH)du, lid = w * 32u + gl_SubgroupInvocationID;
    uint ntx = (uint(W) + 15u) / 16u, nty = (uint(H) + %(TH)du - 1u) / %(TH)du;
    uint tt = gl_WorkGroupID.x, nx = tt;
    uvec4 pf[%(NPF)d];
    #define FETCH() if (nx < ntx * nty) { \
        int fx0 = int(nx %% ntx) * 16, fy0 = int(nx / ntx) * %(TH)d; \
        [[unroll]] for (uint i_ = 0u; i_ < %(NPF)du; i_++) { \
            uint e = lid + %(N)du * i_, h = e %% %(M2)du, p = e / %(M2)du; \
            int gx = fx0 + int(p & 15u), gy = fy0 - 1 + int(p >> 4); \
            pf[i_] = uvec4(0u); \
            if (e < %(NIN)du && gx < W && gy >= 0 && gy < H) { \
                int at = (gy * W + gx - 1) * %(CP)d + int(h) * 4; \
                if (cpair == %(CP)du && gx > 0 && gx < W - 1 && at + 4 <= W * H * %(CP)d) \
                    pf[i_] = NvxU32x4a4(ip + uint64_t(uint(at)) * 4ul).v; \
                else \
                    for (uint q = 0u; q < 4u; q++) { \
                        uint v = h * 4u + q, c2 = v %% %(CP)du; \
                        int tx = gx - 1 + int(v / %(CP)du); \
                        if (v < 3u * %(CP)du && tx >= 0 && tx < W && c2 < cpair) \
                            pf[i_][q] = NvxU32(ip + uint64_t(uint(gy * W + tx) * cpair + c2) * 4ul).v; \
                    } \
            } \
        } \
    }
    FETCH()
    // weights: step (ky, m) takes the halves m*16 .. m*16+15 of the taps (ky, 0..2) x C_in channels
    for (uint e = lid; e < %(NW)du; e += %(N)du) {
        uint kp = e & 7u, n = (e >> 3) & 15u, s = (e >> 7) %% %(S)du, nt = (e >> 7) / %(S)du;
        uint ky = s / %(M)du, v = s %% %(M)du * 16u + kp * 2u, kx = v / %(C)du, ch = v %% %(C)du;
        smem[(%(WOFF)du >> 1) + e] = v < %(C3)du ? %(W)s : 0u;
    }
    for (uint e = lid; e < %(NB)du; e += %(N)du)
        smh[%(BOFF)du + e] = uint16BitsToFloat16(NvxU16(bp + uint64_t(((e >> 8) * 16u + (e & 15u)) * 2u)).v);
    barrier();
    coopmat<float16_t, %(CM)s, gl_MatrixUseB> bw[%(S)d];
    [[unroll]] for (uint s = 0u; s < %(S)du; s++)
        coopMatLoad(bw[s], smh, %(WOFF)du + (wt * %(S)du + s) * 256u, 16u, gl_CooperativeMatrixLayoutColumnMajor);
    f16vec2 k001 = unpackFloat2x16(0x211F211Fu);            // 0.01 rounded to nearest (glslang truncates a half literal)
    for (; tt < ntx * nty; tt = nx) {
        barrier();
        [[unroll]] for (uint i_ = 0u; i_ < %(NPF)du; i_++) {
            uint e = lid + %(N)du * i_;
            if (e < %(NIN)du)
                %(PUTI)s
        }
        nx = tt + gl_NumWorkGroups.x;
        FETCH()
        int x0 = int(tt %% ntx) * 16, y0 = int(tt / ntx) * %(TH)d;
        barrier();
        coopmat<float16_t, %(CM)s, gl_MatrixUseAccumulator> c16;
        coopMatLoad(c16, smh, %(BOFF)du + wt * 256u, 16u, gl_CooperativeMatrixLayoutRowMajor);
        coopmat<float, %(CM)s, gl_MatrixUseAccumulator> acc = coopmat<float, %(CM)s, gl_MatrixUseAccumulator>(c16);
        [[unroll]] for (uint s = 0u; s < %(S)du; s++) {
            coopmat<float16_t, %(CM)s, gl_MatrixUseA> a;
            coopMatLoad(a, smh, (r + s / %(M)du) * %(ROW)du + s %% %(M)du * 16u, %(CS)du, gl_CooperativeMatrixLayoutRowMajor);
            acc = coopMatMulAdd(a, bw[s], acc);
        }
        coopMatStore(coopmat<float16_t, %(CM)s, gl_MatrixUseAccumulator>(acc), smh,
                     %(STG)du + r * 16u * %(CW)du + wt * 16u, %(CW)du, gl_CooperativeMatrixLayoutRowMajor);
        barrier();
        for (uint e = lid; e < %(NP)du; e += %(N)du) {
            uint pr = e %% %(CW2)du, q = e / %(CW2)du, px = q & 7u, py = q >> 3;
            int X = x0 / 2 + int(px), Y = y0 / 2 + int(py);
            if (X >= W2 || Y >= H2)
                continue;
            f16vec2 sum = f16vec2(0.0);
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                f16vec2 v = unpackFloat2x16(smem[((%(STG)du + ((2u * py + (j >> 1)) * 16u + 2u * px + (j & 1u)) * %(CW)du) >> 1) + pr]);
                v = min(max(max(v * k001, v), f16vec2(-6.0)), f16vec2(6.0));
                sum = j == 0u ? v : sum + v;
            }
            NvxU32(op + uint64_t((uint(Y * (W / 2) + X) * cout2 + pr) * 4u)).v = packFloat2x16(sum * float16_t(0.25));
        }
    }
}
'''
    g.update(ROW=16 * CS, CS=CS, M2=M * 2)
    return header(TOT) + body % g, ['t1_block 32 %d 1' % warps, 't1_fixed %d 1 1' % groups]
