# T1: the 8 chained custom_block{0,1}_conv2 launches of DL2Net as ONE persistent kernel for RDNA4 (an nvxrt launch group).
# Same arithmetic, per element in the same order, as _conv.conv2 (and so as T0): see _chain.py. The schedule:
#   - a warp owns 16 output channels for the whole chain and keeps their S weight tiles in registers; the next layer's
#     are loaded while the warp computes its last tile of the current one ('pre') or right after it,
#   - a workgroup loops over a few 16 x TH tiles of a layer, the next tile's input is fetched while the current one computes,
#   - LDS holds one input tile and the staged results: 58 workgroups of 12 to 14 KB, where 112 of 30 KB had to be resident
#     together for the grid barrier between the layers (the card holds 128 of those): room for whatever runs next to it.
import _conv, _fuse
import ptxc

CM = _conv.CM


def conv2_chain(C, TH, NTW, n_members, pre):
    CB = C // 16
    S = 9 * CB
    NTALL = C // 16
    NGRP = NTALL // NTW
    assert NTALL % NTW == 0
    warps = TH * NTW
    N = 32 * warps
    CS = C + _conv.PAD
    TIN = 18 * (TH + 2) * CS
    STG = (TIN + 7) // 8 * 8            # per warp: 16 pixels x 16 channels
    TOT = STG + warps * 256
    words = (TOT + 7) // 8 * 4
    NIN = 18 * (TH + 2) * (C // 8)
    g = dict(C=C, CB=CB, S=S, CS=CS, TH=TH, NTW=NTW, NGRP=NGRP, N=N, C8=C // 8, NIN=NIN, NPF=(NIN + N - 1) // N, STG=STG, CM=CM,
             NM=n_members, GO=_fuse.GRIDOFF, ROUND=_conv.ROUND % {'m': 'acc'})
    g['PUTI'] = _conv.put8('p * %du + c8 * 8u' % CS, 'pf[i_]')
    g['PRE1'] = 'if (tt + step_ >= ntx * nty && k + 1u < count) fetch_w(bn, bb, reg, k + 1u, T);' if pre else ''
    g['POST1'] = ('if (gl_WorkGroupID.x / %du >= ntx * nty) ' % NGRP if pre else '') + 'fetch_w(bn, bb, reg, k + 1u, T);'
    src = (ptxc.HEADER +
           '#extension GL_EXT_shared_memory_block : require\n'
           '#extension GL_EXT_control_flow_attributes : require\n'
           'shared NvxSMU { uint smem[%d]; };\n'
           'shared NvxSMH { float16_t smh[%d]; };\n'
           'shared NvxSMV { uvec4 smv[%d]; };\n'
           'shared NvxSMV2 { uvec2 smv2[%d]; };\n' % (words, words * 2, words // 4, words // 2) + _fuse.group_rt(_conv.RT))
    src += _fuse.GSYNC % {'SPIN': _fuse.SPIN, 'SPIN0': _fuse.SPIN0}
    src += r'''
layout(buffer_reference, buffer_reference_align = 16) readonly buffer NvxW4 { uvec4 v; };   // weights: never written
layout(buffer_reference, buffer_reference_align = 4) readonly buffer NvxW1 { uint v; };

// weights and bias of member k for channels T * 16 ..: the tiles are built in the WMMA's register layout (lane l = column
// l & 15, K half l >> 4), see _chain.fetch_b; bias as the pair of channels (l & 15)
void fetch_w(out coopmat<float16_t, %(CM)s, gl_MatrixUseB> bw[%(S)d], out uint bias, uint64_t reg, uint k, uint T)
{
    uint64_t pb = reg + 256ul + uint64_t(k) * 256ul;
    uint64_t wp = packUint2x32(uvec2(NvxPW(pb).v, NvxPW(pb + 4ul).v)), bp = packUint2x32(uvec2(NvxPW(pb + 8ul).v, NvxPW(pb + 12ul).v));
    uint n = gl_SubgroupInvocationID & 15u, kh = gl_SubgroupInvocationID >> 4, z = T * 2u + (n >> 3);
    [[unroll]] for (uint s = 0u; s < %(S)du; s++) {
        uvec4 q = NvxW4(wp + uint64_t(((z * %(S)du + s) * 128u + kh * 64u + (n & 7u) * 8u) * 2u)).v;
        [[unroll]] for (uint t = 0u; t < 4u; t++) {
            f16vec2 h = unpackFloat2x16(q[t]);
            bw[s][2u * t] = h.x;
            bw[s][2u * t + 1u] = h.y;
        }
    }
    bias = NvxW1(bp + uint64_t(T * 16u + (n & 7u) * 2u) * 2ul).v;
}

void main()
{
    uint64_t reg = packUint2x32(uvec2(pc.w[0], pc.w[1]));
    uint count = min(NvxPW(reg).v, %(NM)du);
    uint w = gl_SubgroupID, inv = gl_SubgroupInvocationID, lid = w * 32u + inv;
    uint r = w %% %(TH)du, T = (gl_WorkGroupID.x %% %(NGRP)du) * %(NTW)du + w / %(TH)du, stg = %(STG)du + w * 256u;
    uint step_ = gl_NumWorkGroups.x / %(NGRP)du;
    coopmat<float16_t, %(CM)s, gl_MatrixUseB> bw[%(S)d], bn[%(S)d];
    uint bias, bb;
    fetch_w(bw, bias, reg, 0u, T);
    nvx_resident(reg);
    // 0x211F: 0.01 rounded to nearest (a 0.01 literal of type half is truncated by glslang: 0x211E)
    f16vec2 k001 = unpackFloat2x16(0x211F211Fu), k6 = f16vec2(6.0);
    for (uint k = 0u; k < count; k++) {
        nvx_pb = reg + 256ul + uint64_t(k) * 256ul;
        uint64_t ip = nvx_p64(32u), rp = nvx_p64(40u), op = nvx_p64(64u);
        int H = int(nvx_p32(52u)), W = int(nvx_p32(56u));
        uint cpair = nvx_p32(28u) >> 1, flag = nvx_p32(88u);
        uint ntx = (uint(W) + 15u) / 16u, nty = (uint(H) + %(TH)du - 1u) / %(TH)du;
        // the C operand of the first step: every row the bias
        coopmat<float16_t, %(CM)s, gl_MatrixUseAccumulator> c16;
        if (inv < 8u)
            smem[(stg >> 1) + inv] = bias;
        subgroupMemoryBarrierShared(); subgroupBarrier();
        coopMatLoad(c16, smh, stg, 0u, gl_CooperativeMatrixLayoutRowMajor);
        subgroupMemoryBarrierShared(); subgroupBarrier();
        if (k != 0u)
            nvx_gridsync(reg + 128ul);
        uint tt = gl_WorkGroupID.x / %(NGRP)du, nt = tt;
        uvec4 pf[%(NPF)d];
        #define FETCH() if (nt < ntx * nty) { \
            int nx0 = int(nt %% ntx) * 16, ny0 = int(nt / ntx) * %(TH)d; \
            [[unroll]] for (uint i_ = 0u; i_ < %(NPF)du; i_++) { \
                uint e = lid + %(N)du * i_, c8 = e %% %(C8)du, p = e / %(C8)du; \
                int gx = nx0 - 1 + int(p %% 18u), gy = ny0 - 1 + int(p / 18u); \
                pf[i_] = uvec4(0u); \
                if (e < %(NIN)du && gx >= 0 && gy >= 0 && gx < W && gy < H) \
                    pf[i_] = NvxU32x4(ip + uint64_t((uint(gy * W + gx) * %(C)du + c8 * 8u) * 2u)).v; \
            } \
        }
        FETCH()
        for (; tt < ntx * nty; tt = nt) {
            barrier();
            [[unroll]] for (uint i_ = 0u; i_ < %(NPF)du; i_++) {
                uint e = lid + %(N)du * i_, c8 = e %% %(C8)du, p = e / %(C8)du;
                if (e < %(NIN)du)
                    %(PUTI)s
            }
            nt = tt + step_;
            FETCH()
            %(PRE1)s
            int x0 = int(tt %% ntx) * 16, y = int(tt / ntx) * %(TH)d + int(r);
            barrier();
            coopmat<float, %(CM)s, gl_MatrixUseAccumulator> acc = coopmat<float, %(CM)s, gl_MatrixUseAccumulator>(c16);
            [[unroll]] for (uint s = 0u; s < %(S)du; s++) {
                uint t = s / %(CB)du, cb = s %% %(CB)du;
                coopmat<float16_t, %(CM)s, gl_MatrixUseA> a;
                coopMatLoad(a, smh, ((r + t / 3u) * 18u + t %% 3u) * %(CS)du + cb * 16u, %(CS)du, gl_CooperativeMatrixLayoutRowMajor);
                acc = coopMatMulAdd(a, bw[s], acc);
                %(ROUND)s
            }
            coopMatStore(coopmat<float16_t, %(CM)s, gl_MatrixUseAccumulator>(acc), smh, stg, 16u, gl_CooperativeMatrixLayoutRowMajor);
            subgroupMemoryBarrierShared(); subgroupBarrier();
            // leaky 0.01, clamp to [-6, 6], then the residual (or +0): 8 channels of a pixel per invocation
            int gx = x0 + int(inv >> 1);
            if (gx < W && y < H) {
                uvec4 v = smv[(stg >> 3) + inv], rs = uvec4(0u);
                uint64_t idx = uint64_t(uint(y * W + gx) * cpair + T * 8u + (inv & 1u) * 4u) * 4ul;
                if (int(flag) == 1)
                    rs = NvxU32x4a4(rp + idx).v;
                [[unroll]] for (uint q = 0u; q < 4u; q++) {
                    f16vec2 h = unpackFloat2x16(v[q]);
                    h = min(max(max(h * k001, h), -k6), k6);
                    v[q] = packFloat2x16(h + unpackFloat2x16(rs[q]));
                }
                NvxU32x4a4(op + idx).v = v;
            }
        }
        if (k + 1u < count) {
            %(POST1)s
            bw = bn;
            bias = bb;
        }
    }
}
''' % g
    return src, (32, warps, 1)
