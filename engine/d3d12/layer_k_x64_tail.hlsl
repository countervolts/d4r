// Preset K's three deep layers with NVIDIA's roundings in two dispatches, enc4 in three: so few windows as they have do not fill
// the GPU with one group each, and a group stays on one compute unit. layer_k_x64.hlsl is the first (SPLIT 1: the attention, one
// group a head), this file the others:
// PART 0: a group takes a slice of the window, 16 tokens: the attention's projection, the residual stream and the MLP; its two
//         waves half of the channels, and of the hidden ones, each.
// PART 1: the patch merge, 16 merged tokens and MT tiles of their channels a group.
// The weights lie as each wave uses them, one run of tiles, and pass through a queue of QT tiles.
#include "layer_k_x64.hlsli"
RWByteAddressBuffer scratch : register(u6);
#define QT (2u * NT)
#define REFILL(j, i) ring[j] = wb.Load2(at + 512u * (QT + (i)));

#if PART == 0
#define NP (NT / 2u)                // a wave's tiles of channels
#define HIDDEN (UC / 16u)           // a wave's branches of the MLP, two hidden tiles each
#define TAIL_TILES (2u * NH * NP + HIDDEN * 2u * NT + 4u * HIDDEN * NP)
groupshared uint SM[(NT + 4 * (C / 16)) * 128];
#define SM_AT(tile) (128u * (tile) + 2u * lane)

[WaveSize(64)] [numthreads(128, 1, 1)]
void d4r_entry(uint index : SV_GroupIndex, uint3 group : SV_GroupID)
{
    lanes(group.xy);
    const uint wave = index / 64u, n0 = wave * NP, tk = SLOT(col);
    tileAt = 32u * col + 2u * cb; vecAt = 2u * cb;
    const int X0 = 8 * int(group.x) - pSx, Y0 = 8 * int(group.y) - pSy + 2 * int(group.z);
    const int tx = X0 + int(tk & 7u), ty = Y0 + int(tk >> 3);
    const bool whole = X0 >= 0 && Y0 >= 0 && X0 + 8 <= pW && Y0 + 2 <= pH;      // the slice lies in the picture (the same on every lane)
    const uint windowAt = WINDOW_BYTES * (group.y * (uint(pW + pSx + 7) / 8u) + group.x) + 8u * lane;
    uint at = tileAt + S_TAIL + 512u * TAIL_TILES * wave, at1 = vecAt + S_B1 + 64u * HIDDEN * wave;
    uint2 ring[QT], o[NH][2], x0[NP], acc[NP], g2[NP], b2[NP], b1[2] = { wb.Load2(at1), wb.Load2(at1 + 32u) };
    FOR(j0, QT) ring[j0] = wb.Load2(at + 512u * j0);
    FOR(h0, NH) FOR(i0, 2) o[h0][i0] = scratch.Load2(windowAt + 4096u * h0 + 1024u * group.z + 512u * i0);
#if KIND != 2
    const uint src = 2u * (uint(mirror(ty, pH) * pW + mirror(tx, pW)) * UC + cb);
#endif
    FOR(n1, NP)
    {
        const uint n = n0 + n1;
#if KIND == 2
        x0[n1] = scratch.Load2(windowAt + SCRATCH_X0 + 512u * (NT * group.z + n));
#else
        x0[n1] = inb.Load2(src + 32u * n);
#endif
        acc[n1] = VEC(S_BO + 32u * n); g2[n1] = VEC(S_G2 + 32u * n); b2[n1] = VEC(S_B2 + 32u * n);
    }
    HERE
    // ------------------------------------------------------------ the attention's projection and the residual stream
    [unroll] for (uint q = 0u; q < 2u * NH; ++q)
    {
        FOR(n, NP) { acc[n] = h4(mul(ring[(q * NP + n) % QT], o[q / 2u][q % 2u], f32(acc[n]))); REFILL((q * NP + n) % QT, q * NP + n) }
        HERE
    }
    at += 1024u * NH * NP;
    FOR(n2, NP)
    {
        const uint2 x1 = add16(acc[n2], x0[n2]), y = mul16(x1, g2[n2]);
        SM[SM_AT(n0 + n2)] = y.x; SM[SM_AT(n0 + n2) + 1u] = y.y;
        acc[n2] = add16(x1, b2[n2]);
    }
    GroupMemoryBarrierWithGroupSync();
    // ------------------------------------------------------------ the MLP
    uint2 x[NT];
    FOR(k0, NT) x[k0] = uint2(SM[SM_AT(k0)], SM[SM_AT(k0) + 1u]);
    ROLLED(c, HIDDEN)
    {
        float4 a[2] = { half4_(b1[0]), half4_(b1[1]) };
        at1 += 64u; b1[0] = wb.Load2(at1); b1[1] = wb.Load2(at1 + 32u);
        [unroll] for (uint k = 0u; k < NT; ++k)
        {
            FOR(m, 2) { a[m] = mul(ring[2u * k + m], x[k], k > 0u ? STEP(a[m]) : a[m]); REFILL(2u * k + m, 2u * k + m) }
            HERE
        }
        at += 512u * QT;
        FOR(m2, 2)
        {
            const uint2 g = gelu16(a[m2]);
            const uint to = SM_AT(NT + 2u * (HIDDEN * wave + c) + m2);
            SM[to] = g.x; SM[to + 1u] = g.y;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    ROLLED(c4, HIDDEN)                  // four hidden tiles at a time
    {
        uint2 g[4];
        FOR(i, 4) { const uint from = SM_AT(NT + 4u * c4 + i); g[i] = uint2(SM[from], SM[from + 1u]); }
        FOR(i2, 4)
        {
            FOR(n, NP) { acc[n] = h4(mul(ring[i2 * NP + n], g[i2], f32(acc[n]))); REFILL(i2 * NP + n, i2 * NP + n) }
            HERE
        }
        at += 512u * QT;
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
}

#else
#ifndef MT
#define MT 2u
#endif
[WaveSize(64)] [numthreads(64, 1, 1)]
void d4r_entry(uint3 group : SV_GroupID)
{
    lanes(group.xy);
    tileAt = 32u * col + 2u * cb; vecAt = 2u * cb;
    const uint u0 = MT * group.z;
    const int ym = tdiv2(8 * int(group.y) - pSy) + int(col >> 2), xm = tdiv2(8 * int(group.x) - pSx) + int(col & 3u);
    uint at = tileAt + S_MERGE + 2048u * NT * u0;
    uint2 ring[QT], b[4 * NT];
    float4 g[MT];
    FOR(j0, QT) ring[j0] = wb.Load2(at + 512u * j0);
    FOR(u1, MT) g[u1] = half4_(VEC(S_MERGE_B + 32u * (u0 + u1)));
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
}
#endif
