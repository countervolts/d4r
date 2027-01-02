// Preset K's five middle layers with NVIDIA's roundings in two or three dispatches: so few windows as they have do not fill the GPU
// with one group each, and a group stays on one compute unit. layer_k_x64.hlsl has the attention (SPLIT 1, one group a head),
// this file the others:
// PART 0: a group takes a slice of the window, 16 tokens: the attention's projection, the residual stream and the MLP; its TW
//         waves share the channels and the MLP's branches out (a wave alone on its SIMD waits for its own sums half the time).
// PART 1: an encoder's patch merge, 16 merged tokens and MT tiles of their channels a group.
// PART 2: a decoder's patch expansion and the skip, before the attention: a group one of the merged tokens' 2x2 tokens, a wave NE
//         tiles of their channels.
// The weights lie as each wave uses them, one run of tiles, and pass through a queue of QT tiles.
#include "layer_k_x64.hlsli"
#ifndef QT
#define QT (2u * NT)
#endif
#define REFILL(j, i) ring[j] = wb.Load2(at + 512u * (QT + (i)));

#if PART == 0
#ifndef TW
#define TW (C == 160 ? 10 : C == 96 ? 6 : 4)
#endif
#ifndef STRIDE
#define STRIDE 2u
#endif
#define NP (NT / uint(TW))              // a wave's tiles of channels
#define NB (UC / 8u / uint(TW))         // and branches of the MLP, two hidden tiles each
#define HIDDEN (UC / 4u)                // hidden tiles of the group
#define RUN (2u * NH * NP + NB * 2u * NT + HIDDEN * NP)     // a wave's tiles of weights
groupshared uint SM[(C / 16 + C / 4) * 128];
#define SM_AT(tile) (128u * (tile) + 2u * lane)
// the run's tile i; behind every STRIDE of them the next ones are asked for
#define WEIGHT(i) ring[(i) % QT]
#define USED(i) if (((i) + 1u) % STRIDE == 0u && (i) + 1u - STRIDE + QT < RUN) { [unroll] for (uint r_ = 0u; r_ < STRIDE; ++r_) { const uint j_ = (i) + 1u - STRIDE + r_ + QT; if (j_ < RUN) ring[j_ % QT] = wb.Load2(run + 512u * j_); } HERE }

[WaveSize(64)] [numthreads(64 * TW, 1, 1)]
void d4r_entry(uint index : SV_GroupIndex, uint3 id : SV_GroupID)
{
    const uint3 group = GROUP(id, GROUPS_T);
    lanes(id.xy);
    const uint wave = index / 64u, n0 = wave * NP, tk = SLOT(col);
    tileAt = 32u * col + 2u * cb; vecAt = 2u * cb;
    const int X0 = 8 * int(group.x) - pSx, Y0 = 8 * int(group.y) - pSy + 2 * int(group.z);
    const int tx = X0 + int(tk & 7u), ty = Y0 + int(tk >> 3);
    const bool whole = X0 >= 0 && Y0 >= 0 && X0 + 8 <= pW && Y0 + 2 <= pH;      // the slice lies in the picture (the same on every lane)
    const uint windowAt = WINDOW_BYTES * WINDOW + 8u * lane, run = tileAt + S_TAIL + 512u * RUN * wave, at1 = vecAt + S_B1 + 64u * NB * wave;
    uint2 ring[QT], o[2u * NH], x0[NP], acc[NP], g2[NP], b2[NP], b1[NB][2];
    FOR(j0, QT) ring[j0] = wb.Load2(run + 512u * j0);
    FOR(n1, NP) { const uint n = n0 + n1; acc[n1] = VEC(S_BO + 32u * n); g2[n1] = VEC(S_G2 + 32u * n); b2[n1] = VEC(S_B2 + 32u * n); }
    FOR(c0, NB) FOR(m0, 2) b1[c0][m0] = wb.Load2(at1 + 64u * c0 + 32u * m0);
    HERE
#if K_CHAIN
    flowWaitParts(index, WINDOW, FLAGS_A, uint(NH));
#endif
    FOR(h0, 2u * NH) o[h0] = scratch.Load2(windowAt + 4096u * (h0 / 2u) + 1024u * group.z + 512u * (h0 % 2u));
#if KIND == 2
    FOR(n4, NP) x0[n4] = scratch.Load2(windowAt + SCRATCH_X0 + 512u * (NT * group.z + n0 + n4));
#else
    const uint src = 2u * (uint(mirror(ty, pH) * pW + mirror(tx, pW)) * UC + cb) + 32u * n0;
    FOR(n4, NP) x0[n4] = inb.Load2(src + 32u * n4);
#endif
    HERE
    uint i = 0u;
    // ------------------------------------------------------------ the attention's projection and the residual stream
    [unroll] for (uint q = 0u; q < 2u * NH; ++q) FOR(n, NP) { acc[n] = h4(mul(WEIGHT(i), o[q], f32(acc[n]))); USED(i) ++i; }
    FOR(n2, NP)
    {
        const uint2 x1 = add16(acc[n2], x0[n2]), y = mul16(x1, g2[n2]);
        SM[SM_AT(n0 + n2)] = y.x; SM[SM_AT(n0 + n2) + 1u] = y.y;
        acc[n2] = add16(x1, b2[n2]);
    }
    GroupMemoryBarrierWithGroupSync();
    // ------------------------------------------------------------ the MLP
    uint2 x[C / 16];
    FOR(k0, NT) x[k0] = uint2(SM[SM_AT(k0)], SM[SM_AT(k0) + 1u]);
    [unroll] for (uint c = 0u; c < NB; ++c)
    {
        float4 a[2] = { half4_(b1[c][0]), half4_(b1[c][1]) };
        [unroll] for (uint k = 0u; k < NT; ++k) FOR(m, 2) { a[m] = mul(WEIGHT(i), x[k], k > 0u ? STEP(a[m]) : a[m]); USED(i) ++i; }
        FOR(m2, 2)
        {
            const uint2 g = gelu16(a[m2]);
            const uint to = SM_AT(NT + 2u * (NB * wave + c) + m2);
            SM[to] = g.x; SM[to + 1u] = g.y;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint t = 0u; t < HIDDEN; ++t)
    {
        const uint from = SM_AT(NT + t);
        const uint2 g = uint2(SM[from], SM[from + 1u]);
        FOR(n, NP) { acc[n] = h4(mul(WEIGHT(i), g, f32(acc[n]))); USED(i) ++i; }
    }
#if KIND == 1
#define OUT_TOKENS out1
#else
#define OUT_TOKENS out0
#endif
    const uint dst = 2u * (uint(ty * pW + tx) * UC + 16u * n0 + cb);
    [branch] if (whole) { FOR(n, NP) OUT_TOKENS.Store2(dst + 32u * n, acc[n]); }
    else
    {
        FOR(n3, NP) acc[n3] = uint2(pinned(acc[n3].x), pinned(acc[n3].y));
        if (ty >= 0 && ty < pH && tx >= 0 && tx < pW) FOR(n, NP) OUT_TOKENS.Store2(dst + 32u * n, acc[n]);
    }
#if K_CHAIN
#if KIND == 1
    flowSignalPart(index, WINDOW, FLAGS_T + group.z);
#else
    flowSignalLast(index, WINDOW, FLAGS_T, GROUPS_T, group.z);
#endif
#endif
}

#elif PART == 2
#ifndef EW
#define EW 2                            // waves a quarter
#endif
#ifndef QE
#define QE 5u                           // steps asked for ahead
#endif
#define NE (NT / uint(EW))
[WaveSize(64)] [numthreads(64 * EW, 1, 1)]
void d4r_entry(uint index : SV_GroupIndex, uint3 id : SV_GroupID)
{
    const uint3 group = GROUP(id, GROUPS_E);
    lanes(id.xy);
    const uint wave = index / 64u, n0 = wave * NE, q = group.z, steps = UXC / 16u;
    tileAt = 32u * col + 2u * cb; vecAt = 2u * cb;
    const int X0 = 8 * int(group.x) - pSx, Y0 = 8 * int(group.y) - pSy;
    const uint ly = 2u * (col >> 2) + (q >> 1), lx = 2u * (col & 3u) + (q & 1u), mine = tileAt + S_EXPAND + 512u * steps * NE * (EW * q + wave);
    uint2 w[QE][NE], low[QE], skip[NE];
    float4 e[NE];
#define ASK_W(k) { FOR(n, NE) w[(k) % QE][n] = wb.Load2(mine + 512u * (NE * (k) + n)); }
#if IN_NATURAL == NATURAL
#define ASK_B(k) low[(k) % QE] = inb.Load2(src + 2u * cb + 32u * (k));
#else
#define ASK_B(k) low[(k) % QE] = uint2(inb.Load(src + cb + 32u * (k)), inb.Load(src + cb + 32u * (k) + 16u));
#endif
    FOR(k0, QE) ASK_W(k0)
    FOR(n1, NE) e[n1] = half4_(VEC(S_EXPAND_B + 2u * UC * q + 32u * (n0 + n1)));
    HERE
#if K_CHAIN
    flowWait(index, X0, Y0);
#endif
    const int W2 = pW >> 1, H2 = pH >> 1;       // (sizes and shifts are even)
    const uint src = 2u * (uint(mirror((Y0 >> 1) + int(col >> 2), H2) * W2 + mirror((X0 >> 1) + int(col & 3u), W2)) * UXC);
    const uint sk = 2u * (uint(mirror(Y0 + int(ly), pH) * pW + mirror(X0 + int(lx), pW)) * UC + cb) + 32u * n0;
    FOR(k1, QE) ASK_B(k1)
    FOR(n2, NE) skip[n2] = skb.Load2(sk + 32u * n2);
    HERE
    [unroll] for (uint k = 0u; k < steps; ++k)
    {
        FOR(n, NE) e[n] = mul(w[k % QE][n], low[k % QE], k > 0u ? STEP(e[n]) : e[n]);
        if (k + QE < steps) { ASK_W(k + QE) ASK_B(k + QE) HERE }
    }
    // (where the attention's lane of the token reads it)
    const uint token = 8u * ly + lx, to = WINDOW_BYTES * WINDOW + SCRATCH_X0 + 512u * (NT * (token >> 4) + n0) + 8u * (UNSLOT(token & 15u) | (lane & 48u));
    FOR(n3, NE) scratch.Store2(to + 512u * n3, add16(h4(e[n3]), skip[n3]));
#if K_CHAIN
    flowSignalPart(index, WINDOW, q);
#endif
}

#else
#ifndef MT
#define MT 2u
#endif
[WaveSize(64)] [numthreads(64, 1, 1)]
void d4r_entry(uint index : SV_GroupIndex, uint3 id : SV_GroupID)
{
    const uint3 group = GROUP(id, uint(MERGE_N) / 16u / MT);
    lanes(id.xy);
    tileAt = 32u * col + 2u * cb; vecAt = 2u * cb;
    const uint u0 = MT * group.z;
    const int ym = tdiv2(8 * int(group.y) - pSy) + int(col >> 2), xm = tdiv2(8 * int(group.x) - pSx) + int(col & 3u);
    uint at = tileAt + S_MERGE + 2048u * NT * u0;
    uint2 ring[QT], b[4 * NT];
    float4 g[MT];
    FOR(j0, QT) ring[j0] = wb.Load2(at + 512u * j0);
    FOR(u1, MT) g[u1] = half4_(VEC(S_MERGE_B + 32u * (u0 + u1)));
#if K_CHAIN
    HERE
    flowWaitParts(index, WINDOW, FLAGS_T, GROUPS_T);
#endif
    // the merged token's 2x2 tokens (one outside of the picture reads any)
    const uint yc = 2u * uint(clamp(ym, 0, pH / 2 - 1)), xc = 2u * uint(clamp(xm, 0, pW / 2 - 1));
    FOR(q, 4) FOR(t, NT) b[NT * q + t] = out1.Load2(2u * (((yc + (q >> 1)) * uint(pW) + xc + (q & 1u)) * UC + 16u * t + cb));
    HERE
    [unroll] for (uint k = 0u; k < 4u * NT; ++k)
    {
        FOR(u, MT) { g[u] = mul(ring[(MT * k + u) % QT], b[k], k > 0u ? STEP(g[u]) : g[u]); REFILL((MT * k + u) % QT, MT * k + u) }
        HERE
    }
    const uint dst = 2u * (uint(ym * (pW / 2) + xm) * UXC + 16u * u0 + cb);
    uint2 y[MT];
    FOR(u2, MT) { y[u2] = h4(g[u2]); y[u2] = uint2(pinned(y[u2].x), pinned(y[u2].y)); }
    if (ym >= 0 && ym < pH / 2 && xm >= 0 && xm < pW / 2) FOR(u3, MT) out0.Store2(dst + 32u * u3, y[u3]);
#if K_CHAIN
    flowSignalLast(index, WINDOW, FLAGS_M, uint(MERGE_N) / 16u / MT, group.z);
#endif
}
#endif
