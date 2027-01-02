// ../rr/rr2_x.comp with RR2_LEAN for AMD's D3D12 driver: preset F's 64-, 96- and 128-channel stages (KIND 0 - 3) with one
// 64-lane wave per 8x8-token window. See there for the algorithm and rr64.hlsli for the layouts. Differences:
//   - an AGS operation is a run of atomics on a reserved UAV, across which the driver moves no buffer load: the weight tiles
//     of a loop's products are loaded in front of them, so that they wait for memory once
//   - the guide is f32 up to its one rounding at the end
// compile_rr_dxil.py builds it with the stage's rr2_stage.h.
#include "rr2_stage.h"
// KIND 2: the expansion; then the scores (1280 words); then the merge's rows and, from AT_H on, the guide head of each token and then the guide
#if KIND < 2
#define AT_H (16u * uint(C))
groupshared uint SM[16 * C + 256];
#else
#define AT_H 1024u
groupshared uint SM[KIND == 2 && C > 80 ? 16 * C : 1280];
#endif
#include "rr64.hlsli"
#if KIND > 3 || (C != 32 && C != 64 && C != 96 && C != 128)
#error rr2_x.hlsl: a 64-, 96- or 128-channel stage
#endif
// The heads and the branches that a turn of their loops takes: the driver copies the running sums at a loop's back edge. Two pay
// in the decoders, in the encoders the longer code costs more (timed)
#define HEAD_STEPS (KIND >= 2 ? 2 : 1)
#define BRANCH_STEPS (KIND >= 2 ? 2 : 1)
static const uint MT = uint(C) / 16u, NT = MT, HEAD = W_WQK1 - W_WQK0, HEADX = W_WVT1 - W_WVT0, BRANCH = W_WD1 - W_WD0;

[WaveSize(64)] [numthreads(64, 1, 1)]
void d4r_entry(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    lanes(group.xy);
    const int ex = int(PRM(0u)), ey = int(PRM(1u)), hx = ex >> 1, hy = ey >> 1;
    const uint inOff = PRM(2u), skOff = PRM(4u), outOff = PRM(8u), mrgOff = PRM(10u), shift = PRM(20u);
    const uint gInOff = PRM(12u), gEncOff = PRM(14u), gOutOff = PRM(16u), gHalfOff = PRM(18u);
    const float2 s01 = unhalf(PRM(23u)), s23 = unhalf(PRM(24u));
    const int x0 = 8 * int(group.x) - int(shift & 0xffffu), y0 = 8 * int(group.y) - int(shift >> 16);
    const uint plane = uint(ex * ey) * 32u, lplane = uint(hx * hy) * 32u;
    win_find(x0, y0, ex, ey);
#if RR2_FLOW
    flowWait(index, x0, y0);
#endif
    // r = x + attention * s1 and y = r + MLP(r) * s2 with x / s1 and r / s2 in the accumulators from the start
    const float f1 = s01.y, f2 = s23.x, g1 = 1.0 / f1, g2 = f1 / f2;

    // ---------------------------------------------------------------- the block's input, [16-token slice][channel tile]
    uint x[4][MT];
    float4 AT[4][MT];
#if KIND == 0 || KIND == 3
    uint tb[4];
    win_read(inOff, tb);
    FOR(wv, 4) {
        FOR(m, MT) x[wv][m] = arena.Load(tb[wv] + (m >> 1) * plane + 16u * (m & 1u));
    }
#elif KIND == 1
    // enc1: the 2x2 group of encoder 0's 32-channel tokens, then x = W1 . group + b1
    {
        uint g[4][8];
        uint4 w[2u * MT];
        float4 b[MT];
        uint tb[4];
        const uint row = 64u * uint(ex);
        [branch] if (win_whole)
        {
            const uint l = mul24(WIN_LY, 2u * row) + 64u * WIN_LX + cb;
            FOR(wv, 4) tb[wv] = l + (inOff + 64u * uint(2 * (y0 + int(WIN_DY(wv))) * ex + x0));
        }
        else
        {
            const uint l = 64u * uint(mirror(x0 + int(WIN_LX), ex)) + cb + inOff;
            FOR(wv, 4) tb[wv] = 2u * row * uint(mirror(y0 + int(WIN_LY + WIN_DY(wv)), ey)) + l;
        }
        FOR(wv, 4) FOR(kt, 8) g[wv][kt] = arena.Load(tb[wv] + (kt >> 2) * row + 16u * (kt & 3u));
        FOR(m, MT) { b[m] = bias(W_B1_F + 64u * m); FOR(i, 2) w[2u * m + i] = T4(RW4, W_W1, 2u * m + i); }
        FOR(m, MT) FOR(wv, 4) {
            float4 a = b[m];
            [unroll] for (uint kt = 0u; kt < 8u; kt += 2u) a = k32(a, WORD(w, 8u * m + kt), g[wv][kt], WORD(w, 8u * m + kt + 1u), g[wv][kt + 1u]);
            x[wv][m] = q8(a);
        }
    }
#else
    // a decoder's first kernel: the 16 low tokens expanded to four sub-positions, x = dq(e) + dq(skip) * s3
    {
        const int X0 = x0 >> 1, Y0 = y0 >> 1;
        uint lb[CL / 16], sk[4][MT];
        uint lt, sb[4];
        [branch] if (win_whole) lt = mul24(col >> 2, 32u * uint(hx)) + 32u * (col & 3u) + cb + (inOff + 32u * uint(Y0 * hx + X0));
        else lt = inOff + uint(mirror(Y0 + int(col >> 2), hy) * hx + mirror(X0 + int(col & 3u), hx)) * 32u + cb;
        FOR(kt, CL / 16) lb[kt] = arena.Load(lt + (kt >> 1) * lplane + 16u * (kt & 1u));
        win_read(skOff, sb);
        FOR(wv, 4) FOR(m, MT) sk[wv][m] = arena.Load(sb[wv] + (m >> 1) * plane + 16u * (m & 1u));
        uint to = col * uint(C) + cb / 4u;
        ROLLED(s, 4) {
            uint4 w[MT * uint(CL) / 64u];
            float4 a[MT];
            FOR(m, MT) a[m] = bias(W_BE_F + 64u * MT * s + 64u * m);
            FOR(g, MT * uint(CL) / 64u) w[g] = T4(RW4 + 16u * uint(CL) * MT * s, W_WE, g);
            FOR(m, MT) {
                [unroll] for (uint kt = 0u; kt < CL / 16; kt += 2u) a[m] = k32(a[m], WORD(w, m * (uint(CL) / 16u) + kt), lb[kt], WORD(w, m * (uint(CL) / 16u) + kt + 1u), lb[kt + 1u]);
                SM[to + 4u * m] = q8(a[m]);
            }
            to += 4u * MT;
        }
        WAVE_SYNC
        float4 bo[MT];
        FOR(m, MT) bo[m] = bias(W_BO_F + 64u * m);
        FOR(wv, 4) {
            // the low token under this one and the sub-position in it: the lane's part, then the slice's
            const uint eb = ((WIN_LY * 2u + (WIN_LX >> 1)) * uint(C) + (WIN_LX & 1u) * (uint(C) / 4u) + cb / 4u) + ((WIN_DY(wv) >> 1) * 4u * uint(C) + (WIN_DY(wv) & 1u) * (uint(C) / 2u));
            FOR(m, MT) {
                const float4 v = mad(e4(sk[wv][m]), s23.y, e4(SM[eb + 4u * m]));
                AT[wv][m] = mad(v, g1, bo[m]);
                x[wv][m] = q8(v);
            }
        }
        WAVE_SYNC
    }
#endif

    // ---------------------------------------------------------------- attention
#if KIND != 2
    FOR(m, MT) { const float4 b = bias(W_BO_F + 64u * m); FOR(wv, 4) AT[wv][m] = mad(e4(x[wv][m]), g1, b); }
#endif
    uint4 wk[MT / 2u];
    uint hw = RW4, hv = RW4, hf = 4u * cb + 64u * col;
    FOR(g0, MT / 2u) wk[g0] = T4(hw, W_WQK0, g0);
    ROLLED(hd, NH / HEAD_STEPS) FOR(headStep, HEAD_STEPS) {
        uint key[4][2], val[2][4], o[4][2];
        uint4 wv_[MT / 2u], wo[MT / 2u];
        float4 pos[5];
        FOR(c1, 2) {
            FOR(n, 4) {
                float4 q = 0.0;
                [unroll] for (uint kt = 0u; kt < MT; kt += 2u) q = k32(q, WORD(wk, c1 * MT + kt), x[n][kt], WORD(wk, c1 * MT + kt + 1u), x[n][kt + 1u]);
                key[n][c1] = q8(q);
            }
            FOR(g, MT / 2u) if (HALF(g) == c1) wv_[g] = T4(hv, W_WVT0, g);
            HOLD(FOR(i, MT / 2u) if (HALF(i) == c1) keep ^= wv_[i].x;)
        }
        // The position bias depends on the tokens' distance alone: key tile kt, query tile wv has the tile (kt - wv, 0) of
        // the first query tile, except (2, 1), whose neighbours lie the other way round
#define ASK_POS(kt) pos[kt] = asfloat(weights.Load4(hf + (W_BIAS0_F + ((kt) == 4u ? 9u : (kt) * 4u) * 1024u)));
        FOR(c2, 2) {
            if (c2 == 0u) { FOR(j, 3) ASK_POS(j) HOLD(FOR(i, 3) keep ^= asuint(pos[i].x);) }
            FOR(n, 4) {
                float4 v = 0.0;
                [unroll] for (uint kt = 0u; kt < MT; kt += 2u) v = k32(v, x[n][kt], WORD(wv_, 2u * kt + c2), x[n][kt + 1u], WORD(wv_, 2u * kt + 2u + c2));
                val[c2][n] = q8(v);
            }
            if (c2 == 0u) { FOR(j, 2) ASK_POS(3u + j) HOLD(FOR(i, 2) keep ^= asuint(pos[3u + i].x);) }
        }
        FOR(wv, 4) {
            if (wv > 0u) WAVE_SYNC
            float4 e[4];         // [key tile]: this lane's keys
            FOR(kt, 4) {
                if (kt < wv) {
                    e[kt] = scoreGet(wv, kt);
                } else {
                    e[kt] = softmaxE(k32(pos[kt == 2u && wv == 1u ? 4u : kt - wv], key[kt][0], key[wv][0], key[kt][1], key[wv][1]));
                    if (kt > wv) scorePut(kt, wv, e[kt]);
                }
            }
            const float r = 1.0 / columnSum((e[0] + e[1]) + (e[2] + e[3]));
            uint p[4];
            FOR(kt, 4) p[kt] = q8(e[kt] * r);
            FOR(c, 2) o[wv][c] = q8(k32(k32(float4(0.0, 0.0, 0.0, 0.0), val[c][0], p[0], val[c][1], p[1]), val[c][2], p[2], val[c][3], p[3]));
            if (wv == 1u) { FOR(g, MT / 2u) wo[g] = T4(hw, W_WO0, g); HOLD(FOR(i, MT / 2u) keep ^= wo[i].x;) }
        }
        WAVE_SYNC
        hw += HEAD; hv += HEADX; hf += HEAD;
        FOR(m, MT) {
            FOR(wv, 4) AT[wv][m] = k32(AT[wv][m], WORD(wo, 2u * m), o[wv][0], WORD(wo, 2u * m + 1u), o[wv][1]);
            if ((m & 1u) != 0u) { wk[m >> 1] = T4(hw, W_WQK0, m >> 1); HOLD(keep ^= wk[m >> 1].x;) }
        }
    }

    // ---------------------------------------------------------------- r = x + attention * s1; y = r + MLP(r) * s2
    float4 ML[4][MT];
    FOR(m, MT) {
        const float4 b = bias(W_BU_F + 64u * m);
        FOR(wv, 4) { x[wv][m] = q8(AT[wv][m] * f1); ML[wv][m] = mad(AT[wv][m], g2, b); }
    }
    // the branches: into the 32 hidden channels for the four slices, then out of them
    uint4 wd[MT / 2u];
    float4 bd[2];
    uint bw = RW4, bb = 0u;
#define ASK_B FOR(i, 2) bd[i] = bias(bb + (W_BD0_F + 64u * i));
    ASK_B
    FOR(g3, MT / 2u) wd[g3] = T4(bw, W_WD0, g3);
    ROLLED(br, NB / BRANCH_STEPS) FOR(branchStep, BRANCH_STEPS) {
        uint4 wu[MT / 2u];
        uint h[4][2];
        FOR(c, 2) {
            FOR(j, 4) {
                float4 a = bd[c];
                [unroll] for (uint kt = 0u; kt < MT; kt += 2u) a = k32(a, WORD(wd, c * MT + kt), x[j][kt], WORD(wd, c * MT + kt + 1u), x[j][kt + 1u]);
                h[j][c] = q8(act2(a));
            }
            FOR(g, MT / 2u) if (HALF(g) == c) wu[g] = T4(bw, W_WU0, g);
            HOLD(FOR(i, MT / 2u) if (HALF(i) == c) keep ^= wu[i].x;)
        }
        bw += BRANCH; bb += BRANCH;
        ASK_B
        HOLD(FOR(i, 2) keep ^= asuint(bd[i].x);)
        FOR(m, MT) {
            FOR(j, 4) ML[j][m] = k32(ML[j][m], WORD(wu, 2u * m), h[j][0], WORD(wu, 2u * m + 1u), h[j][1]);
            if ((m & 1u) != 0u) { wd[m >> 1] = T4(bw, W_WD0, m >> 1); HOLD(keep ^= wd[m >> 1].x;) }
        }
    }

    // ---------------------------------------------------------------- the stage's tokens; the merge's rows
#if KIND != 2
    uint wh[MT];
    FOR(kt, MT) wh[kt] = TA(RW, W_WH, C, 0u, kt);
    const float4 bh = bias(W_BH_F);
#endif
#if KIND < 2
    // the merge's rows: the four tokens of a 2x2 group side by side
    const uint gl = (col >> 1) * uint(C) + (col & 1u) * (uint(C) / 4u) + cb / 4u;
#endif
    const uint hl = WIN_LX + 8u * WIN_LY;
    FOR(wv, 4) {
        const uint o = win_at(wv, outOff);   // (a token inside the picture is not mirrored)
        uint w[MT];
        FOR(m, MT) w[m] = q8(ML[wv][m] * f2);
        [branch] if (win_whole) { FOR(m, MT) arena.Store(o + (m >> 1) * plane + 16u * (m & 1u), w[m]); }
        else {
            FOR(m, MT) w[m] = pinned(w[m]);
            if (win_in(wv)) FOR(m, MT) arena.Store(o + (m >> 1) * plane + 16u * (m & 1u), w[m]);
        }
#if KIND < 2
        FOR(m, MT) SM[gl + (8u * uint(C) * (wv >> 1) + uint(C) / 2u * (wv & 1u) + 4u * m)] = w[m];
#endif
#if KIND != 2
        float4 hv = bh;
        [unroll] for (uint kt = 0u; kt < MT; kt += 2u) hv = r16(k32(hv, wh[kt], w[kt], wh[kt + 1u], w[kt + 1u]));
        if (lane < 16u) FOR(i, 4) FOURWORDS(AT_H + 32u * (wv & 1u) + 128u * (wv >> 1), hl, i) = asuint(hv[i]);
#endif
    }

#if KIND != 2
    // ---------------------------------------------------------------- the guide image, one token per lane
    WAVE_SYNC
    {
        // the lane's part of its token's place, and the window's
        const uint l = mul24(lane >> 3, 8u * uint(ex)) + 8u * (lane & 7u), u = 8u * uint(y0 * ex + x0), o = l + (u + gOutOff);
        const int2 at0 = int2(x0, y0), p = at0 + int2(lane & 7u, lane >> 3);
        float4 h;
        FOR(i, 4) h[i] = asfloat(FOURWORDS(AT_H, lane, i));
        const half4 s = sigmoidCut(h);
        const half3 gate = times(s.xyz, (half3)halves(PRM(23u)).x);
#if KIND == 3
        half3 low;
        [branch] if (upsampledInside(at0, int2(hx, hy))) low = upsampled4(gInOff, uint2(p), uint(hx));
        else low = upsampled(gInOff, p, int2(hx, hy));
        const uint2 w = words(min(mad(guide3(l + (u + gEncOff)), (half3)(half(1.0) - s.w), times(times(low, gate), (half3)s.w)), GUIDE_MAX));
#else
        const uint2 w = words(min(guide3(l + (u + gInOff)) * gate, GUIDE_MAX));
#endif
        [branch] if (win_whole)
        {
            arena.Store2(o, w);
#if KIND < 2
            FOR(j, 2) FOURWORDS(AT_H, lane, j) = w[j];
#endif
        }
        else
        {
            const bool in_ = and(all(p >= 0), all(p < int2(ex, ey)));
            if (in_) arena.Store2(o, w);
#if KIND < 2
            FOR(j, 2) FOURWORDS(AT_H, lane, j) = in_ ? w[j] : 0u;
#endif
        }
    }
#endif
#if KIND < 2
    WAVE_SYNC
    // ---------------------------------------------------------------- the 2x2 merge to the next level; the guide halved
    {
        const uint MM = uint(CM) / 16u;
        float4 a[MM];
        FOR(m, MM) a[m] = bias(W_BM_F + 64u * m);
        uint ma = col * uint(C) + cb / 4u, mw = RW4;
        ROLLED(kq, C / 16) {         // four of the group's channel tiles at a time
            uint4 w[MM];
            uint g[4];
            FOR(ks, 4) g[ks] = SM[ma + 4u * ks];
            FOR(n, MM) w[n] = T4(mw, W_WM, n * MT);
            FOR(m, MM) a[m] = k32(k32(a[m], w[m][0], g[0], w[m][1], g[1]), w[m][2], g[2], w[m][3], g[3]);
            ma += 16u; mw += 1024u;
        }
        // the group's token in the lower level
        const int X0 = x0 >> 1, Y0 = y0 >> 1;
        const uint mX = (col >> 1) & 3u, mY = 2u * (col >> 3) + (col & 1u);
        const uint o = mul24(mY, (32u * uint(hx)) | opaqueZero) + 32u * mX + cb + (mrgOff + 32u * uint(Y0 * hx + X0));
        uint q[MM];
        FOR(m, MM) q[m] = q8(a[m]);
        [branch] if (win_whole) { FOR(m, MM) arena.Store(o + (m >> 1) * lplane + 16u * (m & 1u), q[m]); }
        else {
            const int X = X0 + int(mX), Y = Y0 + int(mY);
            FOR(m, MM) q[m] = pinned(q[m]);
            if (X >= 0 && Y >= 0 && X < hx && Y < hy) FOR(m, MM) arena.Store(o + (m >> 1) * lplane + 16u * (m & 1u), q[m]);
        }
        if (lane < 16u)
        {
            const uint mx = lane & 3u, my = lane >> 2, t00 = 16u * my + 2u * mx;
            half3 q4[4];
            FOR(k, 4) q4[k] = three(uint2(FOURWORDS(AT_H + 4u * (k & 1u) + 32u * (k >> 1), t00, 0u), FOURWORDS(AT_H + 4u * (k & 1u) + 32u * (k >> 1), t00, 1u)));
            const uint2 hm = words(mean4(q4[0], q4[1], q4[2], q4[3]));
            const uint to = mul24(my, (8u * uint(hx)) | opaqueZero) + 8u * mx + (gHalfOff + 8u * uint(Y0 * hx + X0));
            [branch] if (win_whole) arena.Store2(to, hm);
            else
            {
                const int gx = x0 + 2 * int(mx), gy = y0 + 2 * int(my);
                if (gx >= 0 && gy >= 0 && gx < ex && gy < ey) arena.Store2(to, hm);
            }
        }
    }
#endif
#if RR2_FLOW
    flowSignal(index, group.xy);
#endif
}
