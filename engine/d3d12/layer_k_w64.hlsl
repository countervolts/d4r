// Preset K's second and last but one layer (enc1, dec1) in its fast set (RDNA 4): one 64-lane wave for a window (layer_k_w64.hlsli).
// layer_k_stream.hlsl has the formulas, the bindings and the weights' layout.
// The results of a product stay in registers: a matrix whose sixteen columns are tokens, as a sum holds it, is the same registers as the one whose
// sixteen rows they are, as the left operand of the next product takes it. Shared memory only sorts the tokens for the merge and behind the
// expansion.
// (The layers below have too few windows for this: a compute unit has one or two of theirs, which would take longer in one wave each.)
#include "layer_k_w64.hlsli"
RWByteAddressBuffer wb : register(u1);          // (never written)
COHERENT RWByteAddressBuffer inb : register(u2);
COHERENT RWByteAddressBuffer skb : register(u3);
COHERENT RWByteAddressBuffer out0 : register(u4);
COHERENT RWByteAddressBuffer out1 : register(u5);
#if K_CHAIN
globallycoherent RWByteAddressBuffer flowFlags : register(u6);
#include "flow.hlsli"
#endif
static const uint UC = uint(C), NT = uint(C) / 16u;
// AMD's compiler moves a load down to its use, but not past a point where paths join: HERE is a branch that is never taken,
// which the driver cannot know, and what was asked for before it stays before it
#define HERE [branch] if (pW == 0) { DeviceMemoryBarrier(); }
// The queue of the weights: pair j of the run of pairs of tiles from byte `run` on, QD pairs ahead of their use. (A SIMD has four such waves:
// while one waits the others compute)
#ifndef QD
#define QD 2            // divides C / 16
#endif
#define ASK(j) { ring[(j) % QD][0] = wb.Load2(run + (j) * 1024u); ring[(j) % QD][1] = wb.Load2(run + (j) * 1024u + 512u); }
#define NEXT(j) { ASK((j) + QD) HERE }
#define TILE(j, i) ring[(j) % QD][i]
// Shared memory: the channels of two tiles of the window's sixteen groups of 2 x 2 tokens, 16 words a token, a group GROUP words (two more than its
// tokens', so that the lanes read different banks)
#define GROUP 66u
groupshared uint SM[16u * GROUP];

[WaveSize(64)] [numthreads(64, 1, 1)]
void d4r_entry(uint index : SV_GroupIndex, uint3 group : SV_GroupID)
{
    lanes(group.xy);
    const uint tileAt = 32u * col + 2u * cb, vecAt = 2u * cb, none = UNKNOWN_ZERO(group);
#if K_CHAIN
    group.xy += flowFrom;
#endif
    const int X0 = 8 * int(group.x) - pSx, Y0 = 8 * int(group.y) - pSy;
    const bool whole = X0 >= 0 && Y0 >= 0 && X0 + 8 <= pW && Y0 + 8 <= pH;      // the window lies in the picture (the same on every lane)
    // the lane's token of the window's slice s, sixteen tokens each
#define TX (X0 + int(col & 7u))
#define TY(s) (Y0 + 2 * int(s) + int(col >> 3))
#define VEC(at) wb.Load2(vecAt + (at))
    uint2 ring[QD][2], bo[NT], x[4][NT], acc[4][NT], xn[4][NT];
    uint run = tileAt + S_MAIN;
    FOR(j0, QD) ASK(j0)
    FOR(n0, NT) bo[n0] = VEC(S_BO + 32u * n0);
    HERE
    // where channel tile n (of two) of it lies in shared memory: a group's tokens one after the other
    const uint groupAt = ((col >> 1) & 3u) * GROUP + ((col >> 3) * 2u + (col & 1u)) * 16u + cb / 2u;
#define GROUP_AT(s, n) (groupAt + (4u * GROUP * (s) + 8u * ((n) & 1u)))
    uint at[4];
    [branch] if (whole)
    {
        const uint own = MAD24(8u, pW * int(UC / 32u), 3u, (lane & 7u) * (2u * UC) + 2u * cb);
        FOR(s, 4) at[s] = own + 2u * UC * uint((Y0 + 2 * int(s)) * pW + X0);
    }
    else FOR(s, 4) at[s] = 2u * UC * uint(mirror(TY(s), pH) * pW + mirror(TX, pW)) + 2u * cb;
    const int W2 = pW >> 1, H2 = pH >> 1, X2 = X0 >> 1, Y2 = Y0 >> 1;           // (sizes and shifts are even)
    // ------------------------------------------------------------ the tokens, or the patch expansion and the skip
#if KIND == 2
#define XT (uint(XC) / 16u)
    {
        uint2 w[2][4][2], e[4][2], low[XT];
        // (two of the channel tiles at a time: the window's parts of the expansion, one input tile after the other)
#define ASK_E(k, h) FOR(wq, 4) FOR(wn, 2) w[(k) & 1u][wq][wn] = wb.Load2(tileAt + (S_EXPAND + 512u * ((wq * XT + (k)) * NT + 2u * (h) + wn)));
#define BIAS_E(h) FOR(bq, 4) FOR(bn, 2) e[bq][bn] = VEC(S_EXPAND_B + 2u * UC * bq + 32u * (2u * (h) + bn));
        ASK_E(0u, 0u)
        ASK_E(1u, 0u)
        BIAS_E(0u)
        HERE
#if K_CHAIN
        flowWait(index, X0, Y0);
#endif
        uint lowAt;
        [branch] if (whole) lowAt = MAD24(12u, uint(W2) * (uint(XC) / 32u), 4u, (lane & 3u) * (XC * 2u) + 2u * cb) + (XC * 2u) * uint(Y2 * W2 + X2);
        else lowAt = (XC * 2u) * uint(mirror(Y2 + int(col >> 2), H2) * W2 + mirror(X2 + int(col & 3u), W2)) + 2u * cb;
        FOR(k0, XT) low[k0] = inb.Load2(lowAt + 32u * k0);
        FOR(s0, 4) FOR(n1, NT) x[s0][n1] = skb.Load2(at[s0] + 32u * n1);
        HERE
        const uint to = col * GROUP + cb / 2u;
        FOR(h, NT / 2u)
        {
            FOR(k, XT)
            {
                FOR(q, 4) FOR(n, 2) e[q][n] = mm(w[k & 1u][q][n], low[k], e[q][n]);
                if (k + 2u < XT) { ASK_E(k + 2u, h) HERE }
                else if (h + 1u < NT / 2u) { ASK_E(k + 2u - XT, h + 1u) HERE }
            }
            WAVE_SYNC
            FOR(q1, 4) FOR(n2, 2) { SM[to + (16u * q1 + 8u * n2)] = e[q1][n2].x; SM[to + (16u * q1 + 8u * n2 + 1u)] = e[q1][n2].y; }
            if (h + 1u < NT / 2u) BIAS_E(h + 1u)
            WAVE_SYNC
            FOR(s, 4) FOR(n3, 2) { const uint g = GROUP_AT(s, n3); x[s][2u * h + n3] = add16(uint2(SM[g], SM[g + 1u]), x[s][2u * h + n3]); }
        }
    }
#else
#if K_CHAIN
    flowWait(index, X0, Y0);
#endif
    FOR(s0, 4) FOR(n1, NT) x[s0][n1] = inb.Load2(at[s0] + 32u * n1);
#endif
    // ------------------------------------------------------------ the norm
    FOR(s1, 4)
    {
        float2 sq = 0.0;
        FOR(n, NT) FOR(i, 2) { const float16_t2 v = pair(x[s1][n][i]); sq[i] = dot2add(v, v, sq[i]); }
        const float16_t r = float16_t(rsqrt(float(columnTotal(sq))));
        const uint factor = word(float16_t2(r, r));
        FOR(n4, NT) xn[s1][n4] = mul16(x[s1][n4], uint2(factor, factor));
    }
    // ------------------------------------------------------------ the attention, a head at a time
    uint table = tileAt + S_TABLE;
#define TABLE(s) FOR(tt, 4) t[(s) & 1u][tt] = wb.Load2(table + (2048u * (s) + 512u * tt));
    // two tiles of results of every token, from the pairs FIRST on
#define PROJECT(FIRST, PRODUCT, RESULT) FOR(kp, NT) { FOR(mp, 2) FOR(sp, 4) RESULT[sp][mp] = PRODUCT(TILE((FIRST) + kp, mp), xn[sp][kp], kp > 0u ? RESULT[sp][mp] : uint2(0u, 0u)); NEXT((FIRST) + kp) }
#define TRANSPOSED(w, v, c) mm(v, w, c)
#if POSATTN
#define VALUES 0u
#else
#define VALUES (2u * NT)
#endif
    FOR(head, NH)
    {
        uint2 V[4][2], O[4][2], t[2][4];
#if !POSATTN
        uint2 Q[4][2], K[4][2];
        PROJECT(0u, mm, Q)
        PROJECT(NT, mm, K)
#endif
        TABLE(0u)
        TABLE(1u)
        PROJECT(VALUES, TRANSPOSED, V)          // (transposed: its rows are tokens)
        FOR(s, 4)
        {
            uint2 p[4] = { t[s & 1u][0], t[s & 1u][1], t[s & 1u][2], t[s & 1u][3] };
            if (s < 2u) { TABLE(s + 2u) HERE }
#if !POSATTN
            FOR(m0, 2) FOR(t0, 4) p[t0] = mm(K[t0][m0], Q[s][m0], p[t0]);
            float2 part = 0.0;
            FOR(t1, 4)
            {
                const float16_t lim = asfloat16(uint16_t(0x4D69));
                float4 e;
                FOR(i, 2)
                {
                    const float16_t2 v = min(max(pair(p[t1][i]), -lim), lim), u = mad(v * v, asfloat16(uint16_t(0x91D5)), float16_t(1.0));
                    const float2 power = exp2(mad(float2(v), float2(u), -5.05078125));      // (the exponent's sum is not rounded to binary16)
                    e[2u * i] = power.x; e[2u * i + 1u] = power.y;
                }
                p[t1] = pack16(e) ^ none;       // (cut toward zero; `none` keeps the two of a word together)
                FOR(i1, 2) part[i1] = dot2add(pair(p[t1][i1]), float16_t2(1.0, 1.0), part[i1]);
            }
            // (converted as a word: of a binary16 number the driver would take its own 16-bit reciprocal, which rounds in another way)
            const uint factor = low(f32tof16(1.0 / float(columnTotal(part))));
            FOR(t2, 4) p[t2] = mul16(p[t2], uint2(factor, factor));
#endif
            FOR(t3, 4) FOR(m1, 2) O[s][m1] = mm(V[t3][m1], p[t3], t3 > 0u ? O[s][m1] : uint2(0u, 0u));
        }
        FOR(n, NT)
        {
            FOR(s2, 4) FOR(i1, 2) acc[s2][n] = mm(TILE(VALUES + NT + n, i1), O[s2][i1], head + i1 > 0u ? acc[s2][n] : bo[n]);
            NEXT(VALUES + NT + n)
        }
        run += 1024u * (VALUES + 2u * NT); table += 8192u;
    }
    // ------------------------------------------------------------ the residual stream and the MLP, 32 hidden channels at a time
    {
        uint2 b2[NT], g[4][2], b1[2];
        FOR(n, NT) b2[n] = VEC(S_B2 + 32u * n);
        uint biasAt = vecAt + S_B1;
#define BIAS FOR(bm, 2) b1[bm] = wb.Load2(biasAt + 32u * bm);
        BIAS
        HERE
        FOR(s, 4) FOR(n1, NT) { xn[s][n1] = add16(acc[s][n1], x[s][n1]); acc[s][n1] = add16(xn[s][n1], b2[n1]); }
        ROLLED(branch_, UC / 8u)
        {
            FOR(k, NT) { FOR(m, 2) FOR(s3, 4) g[s3][m] = mm(TILE(k, m), xn[s3][k], k > 0u ? g[s3][m] : b1[m]); NEXT(k) }
            biasAt += 64u;
            BIAS
            FOR(s4, 4) FOR(m1, 2) g[s4][m1] = gelu2(g[s4][m1]);
            FOR(n2, NT) { FOR(s5, 4) FOR(m2, 2) acc[s5][n2] = mm(TILE(NT + n2, m2), g[s5][m2], acc[s5][n2]); NEXT(NT + n2) }
            run += 2048u * NT;
        }
    }
    // ------------------------------------------------------------ the outputs
#if KIND == 1
#define OUT_TOKENS out1
#else
#define OUT_TOKENS out0
#endif
    [branch] if (whole) { FOR(s, 4) FOR(n, NT) OUT_TOKENS.Store2(at[s] + 32u * n, acc[s][n]); }
    else FOR(s, 4)
    {
        uint2 y[NT];
        FOR(n, NT) y[n] = uint2(pinned(acc[s][n].x), pinned(acc[s][n].y));
        if (TY(s) >= 0 && TY(s) < pH && TX >= 0 && TX < pW) FOR(n1, NT) OUT_TOKENS.Store2(at[s] + 32u * n1, y[n1]);     // (in the picture, so not mirrored)
    }
#if KIND == 1
    // ------------------------------------------------------------ the patch merge
#define MT (uint(MERGE_N) / 16u)
    {
        uint2 w[2][MT], y[MT], b[4][NT];
#define ASK_M(k) FOR(wu, MT) w[(k) & 1u][wu] = wb.Load2(tileAt + (S_MERGE + 512u * (4u * NT * wu + (k))));
        ASK_M(0u)
        ASK_M(1u)
        FOR(u, MT) y[u] = VEC(S_MERGE_B + 32u * u);
        HERE
        const uint from = col * GROUP + cb / 2u;
        FOR(h, NT / 2u)
        {
            WAVE_SYNC
            FOR(s, 4) FOR(n, 2) { const uint to = GROUP_AT(s, n); SM[to] = acc[s][2u * h + n].x; SM[to + 1u] = acc[s][2u * h + n].y; }
            WAVE_SYNC
            FOR(q, 4) FOR(n1, 2) b[q][2u * h + n1] = uint2(SM[from + (16u * q + 8u * n1)], SM[from + (16u * q + 8u * n1 + 1u)]);
        }
        FOR(k, 4u * NT)
        {
            FOR(u1, MT) y[u1] = mm(w[k & 1u][u1], b[k / NT][k % NT], y[u1]);
            if (k + 2u < 4u * NT) { ASK_M(k + 2u) HERE }
        }
        [branch] if (whole)
        {
            const uint to = MAD24(12u, uint(W2) * (uint(XC) / 32u), 4u, (lane & 3u) * (XC * 2u) + 2u * cb) + (XC * 2u) * uint(Y2 * W2 + X2);
            FOR(u2, MT) out0.Store2(to + 32u * u2, y[u2]);
        }
        else
        {
            uint2 v[MT];
            FOR(u3, MT) v[u3] = uint2(pinned(y[u3].x), pinned(y[u3].y));
            const int ty = Y2 + int(col >> 2), tx = X2 + int(col & 3u);
            if (ty >= 0 && ty < H2 && tx >= 0 && tx < W2) FOR(u4, MT) out0.Store2((XC * 2u) * uint(ty * W2 + tx) + 2u * cb + 32u * u4, v[u4]);
        }
    }
#endif
#if K_CHAIN
    flowSignal(index, group.xy);
#endif
}
