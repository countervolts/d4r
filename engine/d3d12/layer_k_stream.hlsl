// Preset K's layers as layer_k_t.hlsl computes them (the same products, in the same order, with the same roundings), for a
// GPU whose waves wait for memory more than they compute: RDNA 4, D3D12.
// - The weights lie in the order of their use, in tiles of 512 bytes (compile_k.py stream_weights), and pass through one
//   queue of QD pairs of tiles: a pair is asked for QD products before its use, across matrices, heads and MLP branches.
// - Heads and branches are loops, not copies, of HEADS and BRANCHES a turn: a fraction of the code. The middle layers have
//   two waves a SIMD, and each of them paid for every line of it.
// AMD's compiler moves a load down to its use, but not past a point where paths join: HERE is a branch that is never taken,
// which the driver cannot know, and what was asked for before it stays before it.
#include "dialect_hlsl.h"
#ifndef PADT
#define PADT 4
#endif
#ifndef K_QK16
#define K_QK16 0
#endif
#ifndef QD          // divides C / 8 (C / 16 with a constant attention's odd counts)
#define QD (C / 16)
#endif
#ifndef HEADS
#define HEADS 2
#endif
#ifndef BRANCHES
#define BRANCHES 4
#endif
#ifndef ROLL
#define ROLL 1
#endif
#ifndef HOLD
#define HOLD 1
#endif
#if HOLD
#ifndef FENCE
#define FENCE DeviceMemoryBarrier();
#endif
#define HERE [branch] if (pW == 0) { FENCE }
#else
#define HERE
#endif

#if K_CHAIN
#define K_COHERENT globallycoherent
struct LayerConstants { int4 shape; uint4 offsets[27]; uint4 flow[2]; };
#else
#define K_COHERENT
struct LayerConstants { int4 shape; uint4 offsets[27]; };
#endif
ConstantBuffer<LayerConstants> layerConstants : register(b0);
#define pW layerConstants.shape.x
#define pH layerConstants.shape.y
#define pSx layerConstants.shape.z
#define pSy layerConstants.shape.w

RWByteAddressBuffer wb_w : register(u1);        // (never written)
K_COHERENT RWByteAddressBuffer inb_b : register(u2);
K_COHERENT RWByteAddressBuffer skb_b : register(u3);
K_COHERENT RWByteAddressBuffer out0_b : register(u4);
K_COHERENT RWByteAddressBuffer out1_b : register(u5);
#if K_CHAIN
globallycoherent RWByteAddressBuffer flowFlags : register(u6);
#define FLOW_FLAGS flowFlags
#define FLOW_WORD(i) layerConstants.flow[(i) / 4u][(i) % 4u]
#define FLOW_W pW
#define FLOW_H pH
#define FLOW_PIECES
#include "flow.hlsli"
#endif

static const uint UC = uint(C), NT = uint(C) / 16u;
#define MAX2(a, b) ((a) > (b) ? (a) : (b))
#define SQ (32 + PADT)
#define SV (64 + PADT)
#if POSATTN
#define VSH_OFF 0u
#define KV_WORDS ((32 * SV) / 2)
#define HEAD_STEPS (2 * (C / 16))       // V, O
#else
#define VSH_OFF (64u * uint(SQ))
#define KV_WORDS ((64 * SQ + 32 * SV) / 2)
#if K_QK16          // the queries and keys in 16 directions (compile_k.py qk16): a pair of tiles is one of Q's and one of K's
#define HEAD_STEPS (3 * (C / 16))
#else
#define HEAD_STEPS (4 * (C / 16))       // Q, K, V, O
#endif
#endif
#ifndef S4_PAD
#define S4_PAD 4
#endif
#define S4_C (4 * C + S4_PAD)
#define S4 uint(S4_C)
#define D4R_WMMA_SHARED_WORDS MAX2(KV_WORDS, (16 * S4_C) / 2)
#include "ags_wmma.hlsli"
#include "layer_k_fast.hlsli"

typedef Matrix16 MatH;
#define loadU4Mat words4
#define SYNC GroupMemoryBarrierWithGroupSync();

// a tile of the stream at byte `at`; a row of sixteen numbers of a bias
#define TILE(at) loadU4Mat(wb_w.Load4((at) + laneTile))
#define BIAS(at) loadU4Mat(wb_w.Load4((at) + laneBias))
// the queue: pair j of the run of pairs from byte `run` on. `run` has the lane in it and steps with the loop: the loads then
// differ by a constant only, and wait for no sum (which would queue behind the products)
#define ROWS(at) loadU4Mat(wb_w.Load4(at))
#define ASK(run, j) { ring[(j) % QD][0] = ROWS((run) + (j) * 1024u); ring[(j) % QD][1] = ROWS((run) + (j) * 1024u + 512u); }
#define NEXT(run, j) { ASK(run, (j) + QD) HERE }
#define PAIR(j) ring[(j) % QD]
// the lane's place among the window's 2x2 groups of tokens in shared memory, in words
#define GROUP_OF_FOUR (((row >> 1) & 3u) * (S4 / 2u) + ((row >> 3) * 2u + (row & 1u)) * (UC / 2u) + hf * 4u + 2u * S4 * mt)

[WaveSize(32)] [numthreads(128, 1, 1)]
void d4r_entry(uint3 lid : SV_GroupThreadID, uint3 wgid : SV_GroupID)
{
    // 0, which the driver cannot know: it would unroll the loops
#if ROLL
    const uint unknown = uint(pW) >> 24;
#else
    const uint unknown = 0u;
#endif
    const uint mt = WaveReadLaneFirst(lid.x >> 5), lane = lid.x & 31u, row = lane & 15u, hf = lane >> 4, tok = 16u * mt + row;
    const uint laneBias = hf * 16u + UNKNOWN_ZERO(wgid), laneTile = row * 32u + laneBias;
#if K_CHAIN
    wgid.xy += flowFrom;
#endif
    const int X0 = 8 * int(wgid.x) - pSx, Y0 = 8 * int(wgid.y) - pSy, ty = Y0 + int(tok >> 3), tx = X0 + int(tok & 7u);
    // the window lies in the picture: no token is mirrored or left out
    const bool whole = X0 >= 0 && Y0 >= 0 && X0 + 8 <= pW && Y0 + 8 <= pH;
    // the byte address of the lane's token at this layer's resolution
    const uint own = MAD24(8u, uint(pW) * (UC / 32u), 3u, (lane & 7u) * (UC * 2u) + laneBias);
    uint at;
    [branch] if (whole) at = own + uint((Y0 + 2 * int(mt)) * pW + X0) * (UC * 2u);
    else at = uint(mirror(ty, pH) * pW + mirror(tx, pW)) * (UC * 2u) + hf * 16u;
    MatH ring[QD][2], bo[C / 16];
    uint run = laneTile + S_MAIN;
    {
        [unroll] for (uint i = 0u; i < uint(QD); ++i) ASK(run, i)
        [unroll] for (uint n = 0u; n < NT; ++n) bo[n] = BIAS(S_BO + n * 32u);
        HERE
    }
    // ---- the patch expansion and the skip, or the tokens
    MatH residual[C / 16];
#if KIND == 2
#ifndef QE
#define QE 4
#endif
    {
        MatH ex[C / 16], qb[QE], qw[QE][C / 16];
        const uint mine = S_EXPAND + mt * (uint(XC) / 16u * NT * 512u);
#define ASK_W(k) { [unroll] for (uint n = 0u; n < NT; ++n) qw[(k) % QE][n] = TILE(mine + ((k) * NT + n) * 512u); }
#define ASK_B(k) qb[(k) % QE] = loadU4Mat(inb_b.Load4(low + (k) * 32u));
        {
            [unroll] for (uint n = 0u; n < NT; ++n) ex[n] = BIAS(S_EXPAND_B + mt * (UC * 2u) + n * 32u);
            [unroll] for (uint k = 0u; k < uint(QE); ++k) ASK_W(k)
            HERE
        }
#if K_CHAIN
        flowWait(lid.x, X0, Y0);
#endif
        // the merged token's (sizes and shifts are even)
        const int W2 = pW >> 1, H2 = pH >> 1, X2 = X0 >> 1, Y2 = Y0 >> 1;
        const uint ownLow = MAD24(12u, uint(W2) * (uint(XC) / 32u), 4u, (lane & 3u) * (XC * 2u) + laneBias);
        uint low;
        [branch] if (whole) low = ownLow + uint(Y2 * W2 + X2) * (XC * 2u);
        else low = uint(mirror(Y2 + int(row >> 2), H2) * W2 + mirror(X2 + int(row & 3u), W2)) * (XC * 2u) + hf * 16u;
        MatH skip[C / 16];
        {
            [unroll] for (uint k = 0u; k < uint(QE); ++k) ASK_B(k)
            [unroll] for (uint n = 0u; n < NT; ++n) skip[n] = loadU4Mat(skb_b.Load4(at + n * 32u));
            HERE
        }
        [unroll] for (uint k = 0u; k < uint(XC) / 16u; ++k) {
            [unroll] for (uint n = 0u; n < NT; ++n) ex[n] = matrixMultiplyAdd(qw[k % QE][n], qb[k % QE], ex[n]);
            if (k + uint(QE) < uint(XC) / 16u) { { ASK_W(k + QE) ASK_B(k + QE) HERE } }
        }
        [unroll] for (uint n = 0u; n < NT; ++n) matrixSharedStore(MatrixAcc16 | 0x80u, mt * (UC / 2u) + n * 8u, S4 >> 1u, ex[n]);
        SYNC
        const uint ownGroup = GROUP_OF_FOUR;
        [unroll] for (uint n = 0u; n < NT; ++n) {
            const uint ew = ownGroup + n * 8u;
            residual[n] = add16(loadU4Mat(uint4(matrixShared[ew], matrixShared[ew + 1u], matrixShared[ew + 2u], matrixShared[ew + 3u])), skip[n]);
        }
        SYNC
    }
#else
    {
#if K_CHAIN
        flowWait(lid.x, X0, Y0);
#endif
        [unroll] for (uint n = 0u; n < NT; ++n) residual[n] = loadU4Mat(inb_b.Load4(at + n * 32u));
    }
#endif
    // ---- the norm
    MatH acc[C / 16], xn[C / 16];
    {
        // the squares of the lane's own half, two numbers an instruction (v_dot2_f32_f16), and its neighbour's sum
        float sq[4] = { 0.0, 0.0, 0.0, 0.0 };
        [unroll] for (uint nt = 0u; nt < NT; ++nt) [unroll] for (uint i = 0u; i < 4u; ++i) { const float16_t2 v = halves(residual[nt].reg[i]); sq[i] = dot2add(v, v, sq[i]); }
        float s = (sq[0] + sq[1]) + (sq[2] + sq[3]);
        s += subgroupShuffleXor(s, 16u);
        const float16_t r = float16_t(inversesqrt(float(float16_t(s))));
        const MatH factor = filled(bits(float16_t2(r, r)));
        [unroll] for (uint nt = 0u; nt < NT; ++nt) {
            xn[nt] = mul16(residual[nt], factor);
            acc[nt] = bo[nt];
        }
    }
    // ---- the attention
    const MatH zero = matrixFill(MatrixAcc16, 0u);
    uint table = S_TABLE + laneTile + mt * 2048u;
#if HEADS == NH
    [unroll] for (uint h = 0u; h < uint(NH); ++h) {
#else
    [loop] for (uint h = 0u; h < uint(NH) / HEADS + unknown; ++h) [unroll] for (uint hs = 0u; hs < HEADS; ++hs) {
#endif
        MatH st[4];
        { [unroll] for (uint kt = 0u; kt < 4u; ++kt) st[kt] = loadU4Mat(wb_w.Load4(table + kt * 512u)); HERE }
#if !POSATTN
        MatH Q0 = zero, Q1 = zero, p0 = zero, p1 = zero;
#if K_QK16
        [unroll] for (uint k = 0u; k < NT; ++k) {
            Q0 = matrixMultiplyAdd(PAIR(k)[0], xn[k], Q0); p0 = matrixMultiplyAdd(PAIR(k)[1], xn[k], p0);
            NEXT(run, k)
        }
        matrixSharedStore(MatrixAcc16 | 0x80u, mt * (8u * uint(SQ)), uint(SQ) >> 1u, p0);
#define VSTEP NT
#else
        [unroll] for (uint k = 0u; k < NT; ++k) {
            Q0 = matrixMultiplyAdd(PAIR(k)[0], xn[k], Q0); Q1 = matrixMultiplyAdd(PAIR(k)[1], xn[k], Q1);
            NEXT(run, k)
        }
        [unroll] for (uint k1 = 0u; k1 < NT; ++k1) {
            p0 = matrixMultiplyAdd(PAIR(NT + k1)[0], xn[k1], p0); p1 = matrixMultiplyAdd(PAIR(NT + k1)[1], xn[k1], p1);
            NEXT(run, NT + k1)
        }
        matrixSharedStore(MatrixAcc16 | 0x80u, mt * (8u * uint(SQ)), uint(SQ) >> 1u, p0);
        matrixSharedStore(MatrixAcc16 | 0x80u, mt * (8u * uint(SQ)) + 8u, uint(SQ) >> 1u, p1);
#define VSTEP (2u * NT)
#endif
#else
#define VSTEP 0u
#endif
        {
            MatH v0 = zero, v1 = zero;
            [unroll] for (uint k = 0u; k < NT; ++k) {
                v0 = matrixMultiplyAdd(PAIR(VSTEP + k)[0], xn[k], v0); v1 = matrixMultiplyAdd(PAIR(VSTEP + k)[1], xn[k], v1);
                NEXT(run, VSTEP + k)
            }
            matrixSharedStore(MatrixAcc16, mt * 8u + VSH_OFF / 2u, uint(SV) >> 1u, v0);
            matrixSharedStore(MatrixAcc16, mt * 8u + VSH_OFF / 2u + 8u * uint(SV), uint(SV) >> 1u, v1);
        }
        SYNC
        MatH o0 = zero, o1 = zero;
        {
            MatH va[4][2];
            [unroll] for (uint kv = 0u; kv < 4u; ++kv) {
                va[kv][0] = matrixSharedLoad(MatrixA16, (VSH_OFF + kv * 16u) >> 1u, uint(SV) >> 1u);
                va[kv][1] = matrixSharedLoad(MatrixA16, (VSH_OFF + 16u * SV + kv * 16u) >> 1u, uint(SV) >> 1u);
            }
#if !POSATTN
            MatH ka[2][4];
            [unroll] for (uint kc = 0u; kc < (K_QK16 ? 1u : 2u); ++kc) [unroll] for (uint kt = 0u; kt < 4u; ++kt)
                ka[kc][kt] = matrixSharedLoad(MatrixA16, (kt * 16u * SQ + kc * 16u) >> 1u, uint(SQ) >> 1u);
            [unroll] for (uint kt1 = 0u; kt1 < 4u; ++kt1) st[kt1] = matrixMultiplyAdd(ka[0][kt1], Q0, st[kt1]);
#if !K_QK16
            [unroll] for (uint kt2 = 0u; kt2 < 4u; ++kt2) st[kt2] = matrixMultiplyAdd(ka[1][kt2], Q1, st[kt2]);
#endif
            float part[4] = { 0.0, 0.0, 0.0, 0.0 };
            const MatH curve = filled(0x91D591D5u), one = filled(0x3C003C00u);
            [unroll] for (uint kt3 = 0u; kt3 < 4u; ++kt3) {
                const float16_t2 lim = float16_t2(asfloat16(uint16_t(0x4D69)), asfloat16(uint16_t(0x4D69)));
                MatH t = st[kt3];
                [unroll] for (uint i2 = 0u; i2 < 4u; ++i2) t.reg[i2] = bits(min(max(halves(t.reg[i2]), -lim), lim));
                const MatH v = add16(mul16(mul16(t, t), curve), one);
                [unroll] for (uint i3 = 0u; i3 < 4u; ++i3) {
                    const float16_t2 e = float16_t2(exp2(float2(mad(halves(t.reg[i3]), halves(v.reg[i3]), asfloat16(uint16_t(0xC50D))))));       // (cut toward zero, as the card's)
                    st[kt3].reg[i3] = bits(e);
                    part[i3] = dot2add(e, float16_t2(1.0, 1.0), part[i3]);
                }
            }
            float tot = (part[0] + part[1]) + (part[2] + part[3]);
            tot += subgroupShuffleXor(tot, 16u);
            const float16_t rc = float16_t(1.0 / float(float16_t(tot)));
            [unroll] for (uint kt4 = 0u; kt4 < 4u; ++kt4) [unroll] for (uint i4 = 0u; i4 < 4u; ++i4) st[kt4].reg[i4] = bits(halves(st[kt4].reg[i4]) * rc);
#endif
            [unroll] for (uint k2 = 0u; k2 < 4u; ++k2) {
                o0 = matrixMultiplyAdd(va[k2][0], st[k2], o0); o1 = matrixMultiplyAdd(va[k2][1], st[k2], o1);
            }
        }
        [unroll] for (uint n = 0u; n < NT; ++n) {
            acc[n] = matrixMultiplyAdd(PAIR(VSTEP + NT + n)[1], o1, matrixMultiplyAdd(PAIR(VSTEP + NT + n)[0], o0, acc[n]));
            NEXT(run, VSTEP + NT + n)
        }
        run += uint(HEAD_STEPS) * 1024u; table += 8192u;
        SYNC
    }
    // ---- the residual and the MLP
    {
        MatH mm[C / 16], b2[C / 16], h0, h1;
        {
            [unroll] for (uint n = 0u; n < NT; ++n) b2[n] = BIAS(S_B2 + n * 32u);
            h0 = BIAS(S_B1); h1 = BIAS(S_B1 + 32u);
            HERE
        }
        [unroll] for (uint nt = 0u; nt < NT; ++nt) {
            mm[nt] = add16(acc[nt], residual[nt]);
            acc[nt] = add16(mm[nt], b2[nt]);
        }
        uint b1 = S_B1 + 64u + laneBias;
        [loop] for (uint ch = 0u; ch < UC / 8u / BRANCHES + unknown; ++ch) [unroll] for (uint cs = 0u; cs < BRANCHES; ++cs) {
            [unroll] for (uint k = 0u; k < NT; ++k) {
                h0 = matrixMultiplyAdd(PAIR(k)[0], mm[k], h0); h1 = matrixMultiplyAdd(PAIR(k)[1], mm[k], h1);
                NEXT(run, k)
            }
            const MatH g0 = gelu2(h0), g1 = gelu2(h1);
            { h0 = ROWS(b1); h1 = ROWS(b1 + 32u); HERE }
            [unroll] for (uint n = 0u; n < NT; ++n) {
                acc[n] = matrixMultiplyAdd(PAIR(NT + n)[1], g1, matrixMultiplyAdd(PAIR(NT + n)[0], g0, acc[n]));
                NEXT(run, NT + n)
            }
            run += 2u * NT * 1024u; b1 += 64u;
        }
    }
    // ---- the outputs
#if KIND == 1
#define OUT_TOKENS out1_b
#else
#define OUT_TOKENS out0_b
#endif
#define PUT_TOKENS [unroll] for (uint n = 0u; n < NT; ++n) OUT_TOKENS.Store4(at + n * 32u, uint4(acc[n].reg[0], acc[n].reg[1], acc[n].reg[2], acc[n].reg[3]));
    [branch] if (whole) { PUT_TOKENS }
    else if (ty >= 0 && ty < pH && tx >= 0 && tx < pW) { PUT_TOKENS }      // (in the picture, so not mirrored: [at] is its place)
#if KIND == 1
    // ---- the patch merge
    {
#ifndef QM
#define QM 8
#endif
        const uint ownGroup = GROUP_OF_FOUR;
        const uint MN = uint(MERGE_N) / 16u, NI = (MN + 3u) / 4u, KN = 4u * NT;
        MatH mg[(MERGE_N / 16 + 3) / 4], qw[QM][(MERGE_N / 16 + 3) / 4];
        const uint at0 = min(mt, MN - 1u), at1 = min(mt + 4u, MN - 1u), at2 = min(mt + 8u, MN - 1u);
#define MERGE_AT(i) ((i) == 0u ? at0 : (i) == 1u ? at1 : at2)
#define ASK_M(k) { [unroll] for (uint i = 0u; i < NI; ++i) qw[(k) % QM][i] = TILE(S_MERGE + (k) * 512u + MERGE_AT(i) * (KN * 512u)); }
        {
            [unroll] for (uint i = 0u; i < NI; ++i) mg[i] = BIAS(S_MERGE_B + MERGE_AT(i) * 32u);
            [unroll] for (uint k = 0u; k < uint(QM); ++k) ASK_M(k)
            HERE
        }
        [unroll] for (uint n = 0u; n < NT; ++n) {
            const uint w_ = ownGroup + n * 8u;
            matrixShared[w_] = acc[n].reg[0]; matrixShared[w_ + 1u] = acc[n].reg[1]; matrixShared[w_ + 2u] = acc[n].reg[2]; matrixShared[w_ + 3u] = acc[n].reg[3];
        }
        SYNC
        [unroll] for (uint k = 0u; k < KN; ++k) {
            const MatH b = matrixSharedLoad(MatrixB16 | 0x80u, (k * 16u) >> 1u, S4 >> 1u);
            [unroll] for (uint i = 0u; i < NI; ++i) mg[i] = matrixMultiplyAdd(qw[k % QM][i], b, mg[i]);
            if (k + uint(QM) < KN) { { ASK_M(k + QM) HERE } }
        }
        const int W2 = pW >> 1, X2 = X0 >> 1, Y2 = Y0 >> 1, ym = Y2 + int(row >> 2), xm = X2 + int(row & 3u);      // (sizes and shifts are even)
        const uint to = MAD24(12u, uint(W2) * (uint(XC) / 32u), 4u, (lane & 3u) * (XC * 2u) + laneBias) + uint(Y2 * W2 + X2) * (XC * 2u) + 32u * mt;
#define PUT_MERGED [unroll] for (uint i = 0u; i < NI; ++i) { [branch] if (mt + 4u * i < MN) out0_b.Store4(to + 128u * i, uint4(mg[i].reg[0], mg[i].reg[1], mg[i].reg[2], mg[i].reg[3])); }
        [branch] if (whole) { PUT_MERGED }
        else if (ym >= 0 && ym < pH >> 1 && xm >= 0 && xm < W2) { PUT_MERGED }
    }
#endif
#if K_CHAIN
    flowSignal(lid.x, wgid.xy);
#endif
}
