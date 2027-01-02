// Preset K's last layer (dec0) in its fast set (RDNA 4): one 64-lane wave for a window (layer_k_w64.hlsli). layer_k_t.hlsl (K_LEAN) has the formulas.
// The window's tokens are four matrices of sixteen columns, its 32 channels two of sixteen rows (n). The columns of a product do not touch each
// other, so the tokens may lie in them in any order: the matrix q holds those that the expansion makes of part q of the sixteen tokens below,
// (2 x + q % 2, 2 y + q / 2) in the column 4 y + x. So nothing has to be sorted in shared memory in between. Only as the attention's inputs, whose
// sum rounds by its order, do they lie as in layer_k_t.hlsl.
#include "layer_k_w64.hlsli"
#define NT 2u
ByteAddressBuffer wb : register(t1);
COHERENT RWByteAddressBuffer inb : register(u2);
COHERENT RWByteAddressBuffer skb : register(u3);
COHERENT RWByteAddressBuffer out0 : register(u4);
RWTexture2D<float4> tokOut : register(u5);
#if K_CHAIN
globallycoherent RWByteAddressBuffer flowFlags : register(u6);
#include "flow.hlsli"
#endif
#define HOLD_IN out0

// a byte address of the package's tensor i
#define AT(i) (2u * layerConstants.offsets[(i) / 4u][(i) % 4u])
static uint own16, own32, own128, ownToken, ownRow;     // the lane's place in a matrix of 16, 32 and 128 numbers a row, in the attention's table, in a vector: bytes
#define W16(at) wb.Load2(own16 + (at))
#define W32(at) wb.Load2(own32 + (at))
#define W128(at) wb.Load2(own128 + (at))
#define VEC(at) wb.Load2(ownRow + (at))
// Shared memory: the normalised tokens as the attention's inputs, two tokens a word, a row of SV words for such a pair (so that the lanes of half
// a wave read different banks)
#define SV 36u
groupshared uint SM[32u * SV];

[WaveSize(64)] [numthreads(64, 1, 1)]
void d4r_entry(uint index : SV_GroupIndex, uint3 group : SV_GroupID)
{
    lanes(group.xy);
    const uint lowX = col & 3u, lowY = col >> 2;        // the lane's token below
    own16 = 32u * col + 2u * cb; own32 = 64u * col + 2u * cb; own128 = 256u * col + 2u * cb; ownRow = 2u * cb;
    ownToken = 2048u * lowY + 256u * lowX + 2u * cb;
#if K_CHAIN
    group.xy += flowFrom;
#endif
    const int X0 = 8 * int(group.x) - pSx, Y0 = 8 * int(group.y) - pSy;
    const bool whole = X0 >= 0 && Y0 >= 0 && X0 + 8 <= pW && Y0 + 8 <= pH;      // the window lies in the picture (the same on every lane)
#define TX(q) (X0 + int(2u * lowX + ((q) & 1u)))
#define TY(q) (Y0 + int(2u * lowY + ((q) >> 1)))

    // ------------------------------------------------------------ the expansion of the tokens below, and the skip
    uint2 x[4][NT], e[4][NT], w[8], low[4];
#define EXPANSION(k) FOR(ew, 8) w[ew] = W128(AT(104u) + 4096u * (k) + 32u * ew);
    EXPANSION(0u)
    FOR(q0, 4) FOR(n0, NT) e[q0][n0] = VEC(AT(105u) + 64u * q0 + 32u * n0);
#if K_CHAIN
    flowWait(index, X0, Y0);
#endif
    {
        const int W2 = pW >> 1, H2 = pH >> 1, X2 = X0 >> 1, Y2 = Y0 >> 1;       // (sizes and shifts are even)
        uint lowAt, at[4];
        [branch] if (whole)
        {
            lowAt = MAD24(12u, W2, 5u, (lane & 3u) * 128u + 2u * cb) + 128u * uint(Y2 * W2 + X2);
            const uint own = MAD24(12u, pW, 5u, (lane & 3u) * 128u + 2u * cb);
            FOR(r, 2) { const uint row = own + 64u * uint((Y0 + int(r)) * pW + X0); at[2u * r] = row; at[2u * r + 1u] = row + 64u; }
        }
        else
        {
            lowAt = 128u * uint(mirror(Y2 + int(lowY), H2) * W2 + mirror(X2 + int(lowX), W2)) + 2u * cb;
            FOR(q, 4) at[q] = 64u * uint(mirror(TY(q), pH) * pW + mirror(TX(q), pW)) + 2u * cb;
        }
        FOR(k0, 4) low[k0] = inb.Load2(lowAt + 32u * k0);
        FOR(q1, 4) FOR(n1, NT) x[q1][n1] = skb.Load2(at[q1] + 32u * n1);
    }
    uint2 t[2][4], bo[NT];                              // t: the head's table by turns, a slice of tokens (k) at a time
#define TABLE(j, h, k) FOR(tq, 4) t[j][tq] = wb.Load2(ownToken + (AT(7u + 5u * (h)) + 1024u * (tq >> 1) + 128u * (tq & 1u) + 32u * (k)));
    [unroll] for (uint k1 = 0u; k1 < 4u; ++k1)
    {
        const uint2 a[8] = w;
        if (k1 < 3u) { EXPANSION(k1 + 1u) HOLD(FOR(hw, 8) { KEEP(w[hw]) }) }
        else { TABLE(0, 0u, 0u) TABLE(1, 0u, 1u) FOR(nb, NT) bo[nb] = VEC(AT(1u) + 32u * nb); HOLD(FOR(h0, 2) { FOR(h1, 4) { KEEP(t[h0][h1]) } KEEP(bo[h0]) }) }
        FOR(q2, 4) FOR(n2, NT) e[q2][n2] = mm(a[2u * q2 + n2], low[k1], e[q2][n2]);
    }
    FOR(q3, 4) FOR(n3, NT) x[q3][n3] = add16(e[q3][n3], x[q3][n3]);
    // ------------------------------------------------------------ the norm
    {
        float r[4];
        FOR(q, 4)
        {
            float2 sq = 0.0;
            FOR(n, NT) FOR(i, 2) { const float16_t2 v = pair(x[q][n][i]); sq[i] = dot2add(v, v, sq[i]); }
            r[q] = rsqrt(float(columnTotal(sq)));
        }
        // (cut to binary16 for two tokens at a time, and out of the driver's sight: it would multiply with the uncut root)
        const uint none = UNKNOWN_ZERO(group);
        const uint2 root = pack16(float4(r[0], r[1], r[2], r[3])) ^ uint2(none, none);
        // (the tokens of the matrices 2 p and 2 p + 1 lie beside each other)
        const uint to = mul24(lane & 12u, 2u * SV) + mul24(lane & 3u, SV) + cb;
        FOR(p, 2) FOR(n, NT)
        {
            const half2 f = pair(root[p]);
            uint v[4];
            FOR(i, 4) v[i] = word(half2(pair(x[2u * p][n][i >> 1])[i & 1u] * f.x, pair(x[2u * p + 1u][n][i >> 1])[i & 1u] * f.y));
            FOR(j, 4) SM[to + (4u * SV * p + 16u * n + j)] = v[j];
        }
    }
    WAVE_SYNC
    const uint from = mul24(cb & 12u, SV / 2u) + col;
#define INPUT(n, k) uint2(SM[from + (8u * SV * (k) + 16u * (n))], SM[from + (8u * SV * (k) + 16u * (n) + SV)])

    // ------------------------------------------------------------ the attention: its weights are the tokens' places alone
    uint2 acc[4][NT], o[NT][4], w4[4], a4[4], b2[2], w2[2];
    FOR(q4, 4) FOR(n4, NT) acc[q4][n4] = bo[n4];
#define PROJECTION(h) FOR(tp, 4) w4[tp] = W32(AT(8u + 5u * (h)) + 1024u * (tp >> 1) + 32u * (tp & 1u));
#define MLP_IN(c) { FOR(ti, 4) a4[ti] = W32(AT(44u + 3u * (c)) + 1024u * (ti >> 1) + 32u * (ti & 1u)); FOR(tb, 2) b2[tb] = VEC(AT(45u + 3u * (c)) + 32u * tb); }
#define MLP_OUT(c) FOR(to2, 2) w2[to2] = W16(AT(46u + 3u * (c)) + 512u * to2);
#define ATTEND(j, k) FOR(nk, NT) { const uint2 v = INPUT(nk, k); FOR(qk, 4) o[nk][qk] = mm(v, t[j][qk], (k) == 0u ? uint2(0u, 0u) : o[nk][qk]); }
#define PROJECT FOR(np, NT) FOR(sp, 2) FOR(qp, 4) acc[qp][np] = mm(w4[2u * sp + np], o[sp][qp], acc[qp][np]);
#define HOLD_T(j) HOLD(FOR(hh, 4) { KEEP(t[j][hh]) })
    ATTEND(0, 0u)
    TABLE(0, 0u, 2u)
    HOLD_T(0)
    ATTEND(1, 1u)
    TABLE(1, 0u, 3u)
    HOLD_T(1)
    ATTEND(0, 2u)
    PROJECTION(0u)
    TABLE(0, 1u, 0u)
    HOLD(FOR(hh, 4) { KEEP(w4[hh]) KEEP(t[0][hh]) })
    ATTEND(1, 3u)
    TABLE(1, 1u, 1u)
    HOLD_T(1)
    PROJECT
    ATTEND(0, 0u)
    TABLE(0, 1u, 2u)
    HOLD_T(0)
    ATTEND(1, 1u)
    TABLE(1, 1u, 3u)
    PROJECTION(1u)
    HOLD(FOR(hh, 4) { KEEP(w4[hh]) KEEP(t[1][hh]) })
    ATTEND(0, 2u)
    ATTEND(1, 3u)
    // the head's matrix, which is folded into the MLP's second ones (layer_k_t.hlsl)
    uint2 hw2[NT], ho[4];
    FOR(n5, NT) hw2[n5] = W16(AT(106u) + 512u * n5);
    const uint2 hb = VEC(AT(107u));
    MLP_IN(0u)
    HOLD(FOR(hh, 4) { KEEP(a4[hh]) } FOR(hi, 2) { KEEP(b2[hi]) KEEP(hw2[hi]) } KEEP(hb))
    PROJECT

    // ------------------------------------------------------------ the residual stream, and the MLP, 32 hidden channels at a time
    FOR(q5, 4)
    {
        ho[q5] = hb;
        FOR(n, NT) { x[q5][n] = add16(acc[q5][n], x[q5][n]); ho[q5] = mm(hw2[n], x[q5][n], ho[q5]); }
    }
    [unroll] for (uint c = 0u; c < 4u; ++c)
    {
        MLP_OUT(c)
        HOLD(FOR(hh, 2) { KEEP(w2[hh]) })
        FOR(mh, 4) FOR(j, 2) { o[j][mh] = b2[j]; FOR(k, NT) o[j][mh] = mm(a4[2u * k + j], x[mh][k], o[j][mh]); }
        if (c < 3u) { MLP_IN(c + 1u) HOLD(FOR(hh, 4) { KEEP(a4[hh]) } FOR(hi, 2) { KEEP(b2[hi]) }) }
        FOR(mg, 4) ho[mg] = mm(w2[1], gelu2(o[1][mg]), mm(w2[0], gelu2(o[0][mg]), ho[mg]));
    }

    // ------------------------------------------------------------ the sixteen numbers of a token that the output stage and the next frame read:
    // (c0 c1, mean c9) of a part of it a lane, and the token's feature, the means, normalised
#define PUT_FEATURE(q, h) \
    { \
        const half mine = pair((h).y).x; \
        const half two = asfloat16(uint16_t(WaveReadLaneAt((h).y, WaveGetLaneIndex() ^ 32u))); \
        const half2 near = half2(mine, two), far = pair(WaveReadLaneAt(word(near), WaveGetLaneIndex() ^ 16u)); \
        const float4 ms = float4(near, far); \
        const float s = -mad(-ms.w, ms.w, -mad(ms.z, ms.z, dot2add(near, near, 0.0))) + 1.0;     /* (two plain steps would become one) */ \
        if (INSIDE(q) && cb == 0u) tokOut[int2(TX(q), TY(q))] = ms * rsqrt(s); \
    }
    [branch] if (whole)
    {
        const uint own = MAD24(12u, pW, 4u, (lane & 3u) * 64u + 2u * cb);
        FOR(q, 4)
        {
            out0.Store2(own + 32u * uint((Y0 + int(q >> 1)) * pW + X0 + int(q & 1u)), uint2(ho[q].x, ho[q].y >> 16));
#define INSIDE(q) true
            PUT_FEATURE(q, ho[q])
#undef INSIDE
        }
    }
    else
    {
#define INSIDE(q) (TY(q) >= 0 && TY(q) < pH && TX(q) >= 0 && TX(q) < pW)
        FOR(q, 4)
        {
            const uint2 h = uint2(pinned(ho[q].x), pinned(ho[q].y));
            if (INSIDE(q)) out0.Store2(32u * uint(TY(q) * pW + TX(q)) + 2u * cb, uint2(h.x, h.y >> 16));
            PUT_FEATURE(q, h)
        }
#undef INSIDE
    }
#if K_CHAIN
    flowSignal(index, group.xy);
#endif
}
