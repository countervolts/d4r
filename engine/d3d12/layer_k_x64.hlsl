// Preset K's layers with every rounding that NVIDIA's code has, one 64-lane wave per window of 8x8 tokens: the same bits as
// NVIDIA's. layer_k_stream.hlsl has the algorithm and the bindings, w64.hlsli the arithmetic, compile_k.py exact_stream the
// weights' layout.
// The window's 64 tokens are four matrices of sixteen columns; rows are channels. The sum of sixteen products rounds by its
// order, so the channels of a tile and the tokens of a slice lie in the order in which NVIDIA's code adds them (SLOT); the
// token buffers between the layers hold them in it.
#include "layer_k_x64.hlsli"

#ifndef SPLIT
#define SPLIT 0             // 1: the first dispatch of a layer in several (layer_k_x64_tail.hlsl), one group a head: the attention
#endif
#if SPLIT
#define WAVES 4
#endif
#ifndef WAVES
#define WAVES 1             // waves a window: 1, 2 or 4, of 4, 2 or 1 slices each
#endif
#define WN (4 / WAVES)
#if WAVES > 1
#define MEET GroupMemoryBarrierWithGroupSync();
#else
#define MEET WAVE_SYNC
#endif

// The weights lie in the order of their use, in tiles of 512 bytes, and pass through one queue of QD pairs: a pair is asked for
// QD pairs before its use.
// `run` is the byte address of the lane's part of the first of a block's N pairs, `next` that of the block after it.
#ifndef QD
#define QD 4                // divides the pairs of a head and of an MLP branch
#endif
#define ASK(j, at) { ring[(j) % QD][0] = wb.Load2(at); ring[(j) % QD][1] = wb.Load2((at) + 512u); }
#define NEXT(j, N) { if ((j) + QD < (N)) ASK((j) + QD, run + ((j) + QD) * 1024u) else ASK((j) + QD, next + ((j) + QD - (N)) * 1024u) HERE }
#define T(j, i) ring[(j) % QD][i]

#define RESIDUAL_FIRST (C == 32)    // the output projection adds to the residual stream itself; elsewhere the stream is added to its sum
// Shared memory: 16 tokens of 4 C channels; with several waves also the keys and values of two heads by turns
#define SM_TOKENS (KIND != 0 && !SPLIT ? 16 * 2 * C : 0)
#if SPLIT                   // (of the one head)
#define SM_KV_AT 0
groupshared uint SM[2048];
#else
#define SM_KV_AT 0
#define SM_KV (WAVES > 1 ? (POSATTN ? 1 : 2) * 2 * 1024 : 0)
#if FRONT
#define SM_LEAST SM_TOKENS
#define WIDE (ROW == 24)                // (with more texels a row the memory of a compute unit would hold fewer groups)
#include "front_k64.hlsli"
#elif KIND != 0 || WAVES > 1
groupshared uint SM[SM_TOKENS > SM_KV ? SM_TOKENS : SM_KV];
#endif
#endif

[WaveSize(64)] [numthreads(64 * WAVES, 1, 1)]
void d4r_entry(uint index : SV_GroupIndex, uint3 id : SV_GroupID)
{
#if SPLIT
    const uint3 group = GROUP(id, uint(NH));
#else
    const uint3 group = id;
#endif
    lanes(id.xy);               // (not the window's: the quotient's upper bits would be known)
    const uint wave = index / 64u, first = wave * uint(WN), tk = SLOT(col);
    tileAt = 32u * col + 2u * cb; vecAt = 2u * cb;
    const int X0 = 8 * int(group.x) - pSx, Y0 = 8 * int(group.y) - pSy;
    const bool whole = X0 >= 0 && Y0 >= 0 && X0 + 8 <= pW && Y0 + 8 <= pH;      // the window lies in the picture (the same on every lane)
    // the lane's token of the wave's slice w, in the window and in the picture
#define LX (tk & 7u)
#define LY(w) (2u * (first + (w)) + (tk >> 3))
#define TX (X0 + int(LX))
#define TY(w) (Y0 + int(LY(w)))
#define INSIDE(w) (TY(w) >= 0 && TY(w) < pH && TX >= 0 && TX < pW)
    // where channel tile n of it lies in shared memory: 16 groups of 2x2 tokens
#define SM_AT(w, n) (((LY(w) >> 1) * 4u + (LX >> 1)) * 2u * UC + ((2u * (LY(w) & 1u) + (LX & 1u)) * UC + 16u * (n) + cb) / 2u)
    uint2 ring[QD][2], g1[NT], bo[NT], x0[WN][NT];
#if SPLIT
    const uint blocks = tileAt + S_MAIN + 3072u * NT * group.z;
    const uint windowAt = WINDOW_BYTES * WINDOW;
#else
    const uint blocks = tileAt + S_MAIN;
#endif
#if KIND == 2 && !SPLIT
#define EP (NT / 2u * (UXC / 16u))      // pairs of a quarter of the expansion
    uint run = tileAt + S_EXPAND + 1024u * EP * (4u / WAVES) * wave, next;
#else
    uint run = blocks, next;
#endif
#if FRONT
    // ------------------------------------------------------------ the input stage and the embedding
    {
        p = p_buf.Load<Params>(0);
        uint2 w16[NT], b16[NT], f[4];
        front(X0, Y0, whole, f);
        FOR(n, NT) { w16[n] = wb.Load2(tileAt + S_EMBED + 512u * n); b16[n] = VEC(S_EMBED_B + 32u * n); }       // (not before: front_k64.hlsli)
        FOR(w5, WN) FOR(n5, NT) x0[w5][n5] = h4(max(mul(w16[n5], f[w5], half4_(b16[n5])), 0.0));
    }
#endif
    {
        FOR(j, QD) ASK(j, run + j * 1024u)
        FOR(n, NT) { g1[n] = VEC(S_G1 + 32u * n); bo[n] = VEC(S_BO + 32u * n); }
        HERE
    }
#if KIND == 2 && !SPLIT
    // ------------------------------------------------------------ the patch expansion and the skip
    {
        float4 e[NT];
        uint bias = vecAt + S_EXPAND_B + 2u * UC * (4u / WAVES) * wave;
        FOR(n, NT) e[n] = half4_(wb.Load2(bias + 32u * n));
#if K_CHAIN
        flowWait(index, X0, Y0);
#endif
        const int W2 = pW / 2, H2 = pH / 2;
        const uint src = uint(mirror(tdiv2(Y0) + int(col >> 2), H2) * W2 + mirror(tdiv2(X0) + int(col & 3u), W2)) * UXC;
        uint2 low[XC / 16], skip[WN][NT];
        FOR(k0, XC / 16)
#if IN_NATURAL == NATURAL
            low[k0] = inb.Load2(2u * (src + 16u * k0 + cb));
#else
            low[k0] = uint2(inb.Load(2u * (src + 16u * k0 + cb / 2u)), inb.Load(2u * (src + 16u * k0 + cb / 2u + 8u)));
#endif
        FOR(w0, WN)
        {
            const uint sk = 2u * (uint(mirror(TY(w0), pH) * pW + mirror(TX, pW)) * UC + cb);
            FOR(n, NT) skip[w0][n] = skb.Load2(sk + 32u * n);
        }
        HERE
        ROLLED(q, 4 / WAVES)
        {
            next = q + 1u < 4u / WAVES ? run + 1024u * EP : blocks;
            [unroll] for (uint k = 0u; k < uint(XC) / 16u; ++k) FOR(p, NT / 2u)
            {
                FOR(i, 2)
                {
                    const uint n = 2u * p + i;
                    if (k > 0u) e[n] = STEP(e[n]);
                    e[n] = mul(T(NT / 2u * k + p, i), low[k], e[n]);
                }
                NEXT(NT / 2u * k + p, EP)
            }
            run = next; bias += 2u * UC;
            FOR(n1, NT)
            {
                const uint2 v = h4(e[n1]);
                const uint at = col * 2u * UC + (((4u / WAVES) * wave + q) * UC + 16u * n1 + cb) / 2u;
                SM[at] = v.x; SM[at + 1u] = v.y;
                e[n1] = half4_(wb.Load2(bias + 32u * n1));                              // (the last one's are not used)
            }
        }
        MEET
        FOR(w, WN) FOR(n, NT) x0[w][n] = add16(uint2(SM[SM_AT(w, n)], SM[SM_AT(w, n) + 1u]), skip[w][n]);
        MEET
    }
#elif FRONT
#elif EMBED
    {
#if K_CHAIN
        flowWait(index, X0, Y0);
#endif
        uint2 w16[NT];
        FOR(n, NT) w16[n] = wb.Load2(tileAt + S_EMBED + 512u * n);
        FOR(w, WN)
        {
            const uint at = 2u * (uint(mirror(TY(w), pH) * pW + mirror(TX, pW)) * 16u + cb / 2u);
            const uint2 f = uint2(inb.Load(at), inb.Load(at + 16u));        // (the input stage's values are in their natural order)
            FOR(n, NT) x0[w][n] = h4(max(mul(w16[n], f, half4_(VEC(S_EMBED_B + 32u * n))), 0.0));
        }
    }
#elif KIND == 2                         // (the patch expansion and the skip: the dispatch before)
#if K_CHAIN
    flowWaitParts(index, WINDOW, 0u, GROUPS_E);
#endif
    FOR(n, NT) x0[0][n] = scratch.Load2(windowAt + SCRATCH_X0 + 512u * (NT * first + n) + 8u * lane);
#else
#if K_CHAIN
    flowWait(index, X0, Y0);
#endif
    FOR(w, WN)
    {
        const uint at = 2u * (uint(mirror(TY(w), pH) * pW + mirror(TX, pW)) * UC + cb);
        FOR(n, NT) x0[w][n] = inb.Load2(at + 32u * n);
    }
#endif
    // the block's input, which is added again after the attention, waits in shared memory where there is room for it
#if KIND != 0 && !RESIDUAL_FIRST && WAVES == 1
#define PARK(w, n) (col * 2u * UC + (w) * (UC / 2u) + 8u * (n) + cb / 2u)
    FOR(w6, WN) FOR(n6, NT) { SM[PARK(w6, n6)] = x0[w6][n6].x; SM[PARK(w6, n6) + 1u] = x0[w6][n6].y; }
    WAVE_SYNC
#define PARKED(w, n) uint2(SM[PARK(w, n)], SM[PARK(w, n) + 1u])
#else
#define PARKED(w, n) x0[w][n]
#endif
    // ------------------------------------------------------------ the norm
    uint2 acc[WN][NT];                  // the residual stream (binary16: half the registers of the sums themselves)
    uint2 xn[WN][NT];
    FOR(w1, WN)
    {
        const uint r = norm(x0[w1]);
        FOR(n, NT)
        {
            xn[w1][n] = mul16(x0[w1][n], mulr16(g1[n], uint2(r, r)));
#if RESIDUAL_FIRST
            acc[w1][n] = add16(x0[w1][n], bo[n]);
#else
            acc[w1][n] = bo[n];
#endif
        }
    }
    // ------------------------------------------------------------ the attention, a head at a time
    // two matrices of sixteen results from every token of the wave, in NT pairs from FIRST on of the block's N
#define PROJECT(FIRST, N, PRODUCT, RESULT) \
    { \
        float4 a[WN][2]; \
        FOR(p0, WN) FOR(m0, 2) a[p0][m0] = 0.0; \
        [unroll] for (uint k = 0u; k < NT; ++k) \
        { \
            FOR(m, 2) \
            { \
                if (k > 0u) FOR(p1, WN) a[p1][m] = STEP(a[p1][m]); \
                FOR(p2, WN) a[p2][m] = PRODUCT(T((FIRST) + k, m), xn[p2][k], a[p2][m]); \
            } \
            NEXT((FIRST) + k, N) \
        } \
        FOR(p3, WN) FOR(m3, 2) RESULT[p3][m3] = h4(a[p3][m3]); \
    }
#define TRANSPOSED(t, x, a) mul(x, t, a)
#if POSATTN
#define FROM_V 0u
#else
#define FROM_V (2u * NT)
#endif
#if WAVES == 1                          // the head's table passes through the queue, too
#define FROM_O (FROM_V + NT + 8u)
#define TABLE(w, t) T(FROM_V + NT + 2u * (w) + (t) / 2u, (t) % 2u)
#define NEXT_TABLE(w, t) NEXT(FROM_V + NT + 2u * (w) + (t) / 2u, HP)
#else                                   // of which a wave takes its queries' part
#define FROM_O (FROM_V + NT)
#define TABLE(w, t) table[w][t]
#define NEXT_TABLE(w, t)
    uint tables = tileAt + S_TABLE + 2048u * first;
#endif
#if SPLIT
#define HP FROM_O                       // pairs of a head
    tables += 8192u * group.z;
    const uint h = 0u;
#else
#define HP (FROM_O + NT)
    uint2 g2[NT], b2[NT];
    ROLLED(h, NH)
#endif
    {
        next = run + 1024u * HP;
        uint2 V[4][2], O[WN][2];        // (V transposed: rows are tokens)
#if WAVES > 1
        uint2 table[WN][4];
        FOR(w5, WN) FOR(t6, 4) table[w5][t6] = wb.Load2(tables + 2048u * w5 + 512u * t6);
        tables += 8192u;
        HERE
#endif
#if !POSATTN
        uint2 Q[WN][2], K[4][2];
        PROJECT(0u, HP, mul, Q)
        PROJECT(NT, HP, mul, K)
#endif
        PROJECT(FROM_V, HP, TRANSPOSED, V)
#if WAVES > 1
        // the other waves' keys and values (two places by turns: whoever reaches a head's meeting has read the head before)
        {
            const uint at = SM_KV_AT + (h & 1u) * (POSATTN ? 1024u : 2048u) + 2u * lane;
            FOR(w7, WN) FOR(m7, 2)
            {
                const uint to = at + 256u * (first + w7) + 128u * m7;
                SM[to] = V[w7][m7].x; SM[to + 1u] = V[w7][m7].y;
#if !POSATTN
                SM[to + 1024u] = K[w7][m7].x; SM[to + 1025u] = K[w7][m7].y;
#endif
            }
            MEET
            FOR(t7, 4) FOR(m8, 2)
            {
                const uint from = at + 256u * t7 + 128u * m8;
                V[t7][m8] = uint2(SM[from], SM[from + 1u]);
#if !POSATTN
                K[t7][m8] = uint2(SM[from + 1024u], SM[from + 1025u]);
#endif
            }
        }
#endif
        FOR(w, WN)
        {
            float4 o[2] = { (float4)0.0, (float4)0.0 };
#if !POSATTN
            uint2 p[4];
            float4 s[4];
            FOR(t1, 4) s[t1] = mul(K[t1][0], Q[w][0], half4_(TABLE(w, t1)));
            NEXT_TABLE(w, 0u)
            FOR(t2, 4) s[t2] = mul(K[t2][1], Q[w][1], STEP(s[t2]));
            NEXT_TABLE(w, 2u)
            FOR(t4, 4)
            {
                const uint2 x = h4(clamp(s[t4], -21.640625, 21.640625));
                const uint2 v = add16(mul16(mulr16(x, x), TWICE(0x91D5u)), TWICE(0x3C00u));
                p[t4] = pack16(exp2(f32(add16(mul16(x, v), TWICE(0xC50Du)))));       // (cut toward zero, as the card's)
            }
            const float all = columnSum16(add16(add16(p[0], p[1]), add16(p[2], p[3])));
            const uint rc = h4(float4(1.0 / all, 0.0, 0.0, 0.0)).x;         // (below 2^-14 for a sum above 2^14: not r16)
            FOR(t5, 4) p[t5] = mul16(p[t5], TWICE(rc));
#endif
            [unroll] for (uint t = 0u; t < 4u; ++t)
            {
#if POSATTN
                const uint2 pt = TABLE(w, t);
#else
                const uint2 pt = p[t];
#endif
                if (t > 0u) FOR(m0, 2) o[m0] = STEP(o[m0]);
                FOR(m1, 2) o[m1] = mul(V[t][m1], pt, o[m1]);
#if POSATTN
                if (t % 2u == 1u) NEXT_TABLE(w, t)
#endif
            }
            FOR(m2, 2) O[w][m2] = h4(o[m2]);
        }
#if SPLIT
        FOR(m9, 2) scratch.Store2(windowAt + 4096u * group.z + 1024u * first + 512u * m9 + 8u * lane, O[0][m9]);
#if K_CHAIN
        flowSignalPart(index, WINDOW, FLAGS_A + group.z);
#endif
    }
#else
        FOR(n0, NT) { g2[n0] = VEC(S_G2 + 32u * n0); b2[n0] = VEC(S_B2 + 32u * n0); }     // (for the MLP, in the registers of V)
        FOR(n, NT)
        {
            FOR(i, 2) FOR(w2, WN) acc[w2][n] = h4(mul(T(FROM_O + n, i), O[w2][i], f32(acc[w2][n])));
            NEXT(FROM_O + n, HP)
        }
        run = next;
    }
    // ------------------------------------------------------------ the residual stream and the MLP, 32 hidden channels at a time
    FOR(w3, WN) FOR(n1, NT)
    {
#if RESIDUAL_FIRST
        const uint2 x1 = acc[w3][n1];
#else
        const uint2 x1 = add16(acc[w3][n1], PARKED(w3, n1));
#endif
        xn[w3][n1] = mul16(x1, g2[n1]);
        acc[w3][n1] = add16(x1, b2[n1]);
    }
    uint at1 = vecAt + S_B1;
    uint2 b1[2] = { wb.Load2(at1), wb.Load2(at1 + 32u) };
#define MP (2u * NT)                    // pairs of a branch
    ROLLED(c, C / 8)
    {
        next = run + 1024u * MP;
        uint2 g[WN][2];
        {
            float4 a[WN][2];
            FOR(p0, WN) FOR(m0, 2) a[p0][m0] = half4_(b1[m0]);
            [unroll] for (uint k = 0u; k < NT; ++k)
            {
                FOR(m, 2)
                {
                    if (k > 0u) FOR(p1, WN) a[p1][m] = STEP(a[p1][m]);
                    FOR(p2, WN) a[p2][m] = mul(T(k, m), xn[p2][k], a[p2][m]);
                }
                NEXT(k, MP)
            }
            FOR(p3, WN) FOR(m3, 2) g[p3][m3] = gelu16(a[p3][m3]);
        }
        at1 += 64u;
        b1[0] = wb.Load2(at1); b1[1] = wb.Load2(at1 + 32u);
        FOR(n, NT)
        {
            FOR(i, 2) FOR(w, WN) acc[w][n] = h4(mul(T(NT + n, i), g[w][i], f32(acc[w][n])));
            NEXT(NT + n, MP)
        }
        run = next;
    }
    // ------------------------------------------------------------ the outputs
#if HEAD
    // of the head's ten values for each of a token's four parts, the eight that the output stage and the next frame take: rows
    // 4 q ... 4 q + 3 of the first tile hold values 0, 1, 9 and 3 of part q, of the second 4 ... 7
    {
        const uint2 hb[2] = { VEC(S_HEAD_B), VEC(S_HEAD_B + 32u) };
        FOR(w4, WN)
        {
            float4 hd[2] = { half4_(hb[0]), half4_(hb[1]) };
            FOR(n, NT) FOR(u, 2) hd[u] = mul(T(n, u), acc[w4][n], n > 0u ? STEP(hd[u]) : hd[u]);
            const uint2 h0 = h4(hd[0]), h1 = h4(hd[1]);
            const float4 a = f32(h0), b = f32(h1);
            // the token's feature for the next frame's input: the means of values 3 ... 7, normalised
            const float mean = mad(mad(mad(mad(a.w, opaqueOne, b.x), opaqueOne, b.y), opaqueOne, b.z), opaqueOne, b.w) * 0.2;
            const float2 ab = float2(mean, WaveReadLaneAt(mean, WaveGetLaneIndex() ^ 32u));
            const float4 ms = float4(ab, WaveReadLaneAt(ab, WaveGetLaneIndex() ^ 16u));
            float s = mad(ms.x, ms.x, mad(ms.y, ms.y, asfloat(opaqueZero)));
            s = mad(ms.z, ms.z, s);
            s = mad(ms.w, ms.w, s);
            s = mad(s, opaqueOne, 1.0);
            const float4 feature = ms * rsqrt(s);
            const uint dst = 2u * (uint(TY(w4) * pW + TX) * 16u + cb);
            [branch] if (whole) { out0.Store2(dst, h0); if (cb == 0u) tokOut[int2(TX, TY(w4))] = feature; }
            else
            {
                const uint2 v = uint2(pinned(h0.x), pinned(h0.y));
                if (INSIDE(w4)) { out0.Store2(dst, v); if (cb == 0u) tokOut[int2(TX, TY(w4))] = feature; }
            }
        }
    }
#else
#if KIND == 1
#define OUT_TOKENS out1
    MEET
#else
#define OUT_TOKENS out0
#endif
    FOR(w4, WN)
    {
        const uint dst = 2u * (uint(TY(w4) * pW + TX) * UC + cb);
        uint2 y[NT];
        FOR(n, NT) y[n] = acc[w4][n];
#if KIND == 1
        FOR(n2, NT) { SM[SM_AT(w4, n2)] = y[n2].x; SM[SM_AT(w4, n2) + 1u] = y[n2].y; }
#endif
        [branch] if (whole) { FOR(n, NT) OUT_TOKENS.Store2(dst + 32u * n, y[n]); }
        else
        {
            FOR(n, NT) y[n] = uint2(pinned(y[n].x), pinned(y[n].y));
            if (INSIDE(w4)) FOR(n, NT) OUT_TOKENS.Store2(dst + 32u * n, y[n]);
        }
    }
#endif
#if KIND == 1
    // ------------------------------------------------------------ the patch merge: 2x2 tokens to one
    MEET
    {
        // a wave's part of the merged channels, MT tiles
#define MN (MERGE_N / 16)
#define MT ((MN + WAVES - 1) / WAVES)
        const uint u0 = min(wave * uint(MT), uint(MN - MT));
        float4 g[MT];
        FOR(u, MT) g[u] = half4_(VEC(S_MERGE_B + 32u * (u0 + u)));
#if WAVES == 1
#define MERGE_PAIRS (MN / 2)            // of a step; four steps at a time: a multiple of QD pairs
        ROLLED(k4, NT)
        {
            next = run + 4096u * MERGE_PAIRS;
            FOR(k, 4)
            {
                const uint sm = col * 2u * UC + (16u * (4u * k4 + k) + cb) / 2u;
                const uint2 b = uint2(SM[sm], SM[sm + 1u]);
                FOR(p, MERGE_PAIRS)
                {
                    FOR(i, 2) g[2u * p + i] = mul(T(MERGE_PAIRS * k + p, i), b, STEP(g[2u * p + i]));
                    NEXT(MERGE_PAIRS * k + p, 4u * MERGE_PAIRS)
                }
            }
            run = next;
        }
#else
#ifndef QM
#define QM 4                            // steps asked for ahead
#endif
        uint2 q[QM][MT];
        uint from = tileAt + S_MERGE + 512u * u0;
        FOR(k0, QM) FOR(u5, MT) q[k0][u5] = wb.Load2(from + 512u * (uint(MN) * k0 + u5));
        HERE
        ROLLED(k4, 4 * NT / QM)
        {
            FOR(k, QM)
            {
                const uint sm = col * 2u * UC + (16u * (uint(QM) * k4 + k) + cb) / 2u;
                const uint2 b = uint2(SM[sm], SM[sm + 1u]);
                FOR(u6, MT)
                {
                    g[u6] = mul(q[k][u6], b, STEP(g[u6]));
                    q[k][u6] = wb.Load2(from + 512u * (uint(MN) * (QM + k) + u6));
                }
                HERE
            }
            from += 512u * uint(MN) * QM;
        }
#endif
        const int ym = tdiv2(Y0) + int(col >> 2), xm = tdiv2(X0) + int(col & 3u);
        const uint dst = 2u * (uint(ym * (pW / 2) + xm) * UXC + 16u * u0 + cb);
        uint2 y[MT];
        FOR(u1, MT) y[u1] = h4(g[u1]);
        [branch] if (whole) { FOR(u2, MT) out0.Store2(dst + 32u * u2, y[u2]); }
        else
        {
            FOR(u3, MT) y[u3] = uint2(pinned(y[u3].x), pinned(y[u3].y));
            if (ym >= 0 && ym < pH / 2 && xm >= 0 && xm < pW / 2) FOR(u4, MT) out0.Store2(dst + 32u * u4, y[u4]);
        }
    }
#endif
#if K_CHAIN
    flowSignal(index, group.xy);
#endif
#endif
}
