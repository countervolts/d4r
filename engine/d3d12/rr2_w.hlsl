// ../rr/rr2_w.comp with RR2_LEAN, RR2_WAVE64 and RR2_TILE for AMD's D3D12 driver: preset F's 32-channel stages
// with one 64-lane wave per 8x8-token window, a token a pixel. KIND 4 is encoder 0 with NVIDIA's feature gather and guide
// around its block (rr2_gather64.hlsli), KIND 2 decoder 0's first kernel, KIND 5 its second with the tail behind it
// (rr2_tail64.hlsli). See rr2_x.hlsl for what differs from the GLSL. The attention is not the Linux build's folded one
// (compile_rr2.py D4R_RR2_FOLD: 16 of a head's 32 query and key directions, the value and output projections in one): folded
// from the weights alone, these stages' outputs have other means, which tints a still picture by up to 0.4 / 255 a channel.
// RR2_QK16 (rr2_stage.h) is its first half with matrices fitted to recorded tokens (../rr/rr2_fold_fit.py), without that.
#include "rr2_stage.h"
groupshared uint SM[1280];    // KIND 2: the expansion, 4: the features; then the scores; then the output's twelve pairs of channels per pixel
#include "rr64.hlsli"
#if !(KIND == 2 || KIND == 4 || KIND == 5) || C != 32
#error rr2_w.hlsl: a 32-channel stage
#endif
#ifndef RR2_QK16
#define RR2_QK16 0
#endif
static const uint MT = 2u, QKC = RR2_QK16 ? 1u : 2u, HEAD = W_WQK1 - W_WQK0, HEADX = W_WVT1 - W_WVT0, BRANCH = W_WD1 - W_WD0;
#if KIND == 4
groupshared float4 HD[64];    // the guide head per pixel
#include "rr2_gather64.hlsli"
static const uint EBRANCH = W_EWD1 - W_EWD0;
#elif KIND == 5
#include "rr2_tail64.hlsli"
#endif

[WaveSize(64)] [numthreads(64, 1, 1)]
void d4r_entry(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    lanes(group.xy);
    const int ex = int(PRM(0u)), ey = int(PRM(1u)), hx = ex >> 1, hy = ey >> 1;
    const uint inOff = PRM(2u), skOff = PRM(4u), outOff = PRM(8u), shift = PRM(20u);
    const float s1 = unhalf(PRM(23u)).y;
    const float2 s23 = unhalf(PRM(24u));
    const int x0 = 8 * int(group.x) - int(shift & 0xffffu), y0 = 8 * int(group.y) - int(shift >> 16);
    const uint plane = uint(ex * ey) * 32u, lplane = uint(hx * hy) * 32u;
#if KIND == 4
    rr2_gather(int2(x0, y0));
    WAVE_SYNC
#endif
#if KIND != 4
    win_find(x0, y0, ex, ey);
#endif
#if RR2_FLOW && KIND != 4
    flowWait(index, x0, y0);
#endif
    const float f1 = s1, f2 = s23.x, g1 = 1.0 / f1, g2 = f1 / f2;   // (rr2_x.hlsl)
    uint x[4][MT];
    float4 AT[4][MT], bo[MT];
#if KIND == 4
    // ---------------------------------------------------------------- x = bu + sum over two branches of Wu . act(Wd . features + bd)
    {
        uint fb[4][3];
        float4 X[4][MT];
        const uint fat = (RW + opaqueWord) / 4u;
        FOR(wv, 4) FOR(kt, 3) fb[wv][kt] = SM[fat + 256u * kt + 64u * wv];
        FOR(m, MT) { const float4 b = bias(W_EBU_F + 64u * m); FOR(wv, 4) X[wv][m] = b; }
        FOR(br, 2) {
            uint4 wd[2];
            float4 bd[2];
            FOR(c, 2) { bd[c] = bias(W_EBD0_F + EBRANCH * br + 64u * c); wd[c] = T4(RW4, W_EWD0 + EBRANCH * br, c); }
            const uint4 wu = T4(RW4, W_EWU0 + EBRANCH * br, 0u);
            FOR(wv, 4) {
                uint h[2];
                FOR(c, 2) h[c] = q8(act2(mma(wd[c][2], fb[wv][2], k32(bd[c], wd[c][0], fb[wv][0], wd[c][1], fb[wv][1]))));
                FOR(m, MT) X[wv][m] = k32(X[wv][m], wu[2u * m], h[0], wu[2u * m + 1u], h[1]);
            }
        }
        FOR(wv, 4) FOR(m, MT) x[wv][m] = q8(X[wv][m]);
#ifdef RR2_KEEP_X       // (development, rr2_fold_fit.py: the tokens of the upper two thirds, in arena words nothing holds yet)
        win_find(x0, y0, ex, ey);
        FOR(wv, 4) if (win_in(wv) && y0 + 8 < ey * 2 / 3) FOR(m, MT) arena.Store(win_at(wv, outOff + plane / 2u * 3u) + 16u * m, x[wv][m]);
#endif
        WAVE_SYNC
    }
#elif KIND == 5
    uint tb[4];
    win_read(inOff, tb);
    FOR(wv, 4) FOR(m, MT) x[wv][m] = arena.Load(tb[wv] + 16u * m);
#else
    // ---------------------------------------------------------------- the 16 low tokens expanded to four sub-positions, x = dq(e) + dq(skip) * s3
    {
        const int X0 = x0 >> 1, Y0 = y0 >> 1;
        uint lb[CL / 16], sk[4][MT];
        uint lt, sb[4];
        [branch] if (win_whole) lt = mul24(col >> 2, 32u * uint(hx)) + 32u * (col & 3u) + cb + (inOff + 32u * uint(Y0 * hx + X0));
        else lt = inOff + uint(mirror(Y0 + int(col >> 2), hy) * hx + mirror(X0 + int(col & 3u), hx)) * 32u + cb;
        FOR(kt, CL / 16) lb[kt] = arena.Load(lt + (kt >> 1) * lplane + 16u * (kt & 1u));
        win_read(skOff, sb);
        FOR(wv, 4) FOR(m, MT) sk[wv][m] = arena.Load(sb[wv] + 16u * m);
        uint4 w[MT * uint(CL) / 16u];
        float4 a[4u * MT];
        FOR(n, 4u * MT) a[n] = bias(W_BE_F + 64u * n);
        FOR(g, MT * uint(CL) / 16u) w[g] = T4(RW4, W_WE, g);
        FOR(m, 4u * MT) {
            [unroll] for (uint kt = 0u; kt < CL / 16; kt += 2u) a[m] = k32(a[m], WORD(w, m * (uint(CL) / 16u) + kt), lb[kt], WORD(w, m * (uint(CL) / 16u) + kt + 1u), lb[kt + 1u]);
            SM[col * uint(C) + 4u * m + cb / 4u] = q8(a[m]);
        }
        WAVE_SYNC
        FOR(m, MT) bo[m] = bias(W_BO_F + 64u * m);
        FOR(wv, 4) {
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
    FOR(m, MT) bo[m] = bias(W_BO_F + 64u * m);
#if KIND == 5    // (both are asked for before the first is needed; in encoder 0 that gains nothing)
    HOLD(keep ^= asuint(bo[0].x) ^ asuint(bo[1].x) ^ x[3][1];)
#endif
    FOR(m, MT) FOR(wv, 4) AT[wv][m] = mad(e4(x[wv][m]), g1, bo[m]);
#endif
    // (both heads without a loop: at its back edge the driver copies the running sums, twice for two turns)
    FOR(hd, NH) {
        const uint hw = RW4 + HEAD * hd, hf = 4u * cb + 64u * col + HEAD * hd;
        uint key[4][QKC], val[2][4], o[4][2];
        const uint4 wk = T4(hw, W_WQK0, 0u), wv_ = T4(RW4 + HEADX * hd, W_WVT0, 0u);
        float4 pos[5];
        uint4 wo;
#define ASK_POS(kt) pos[kt] = asfloat(weights.Load4(hf + (W_BIAS0_F + ((kt) == 4u ? 9u : (kt) * 4u) * 1024u)));
        FOR(kt, KIND == 2 ? 4 : 5) ASK_POS(kt)
        FOR(n, 4) {
            FOR(d, QKC) key[n][d] = q8(k32(float4(0.0, 0.0, 0.0, 0.0), wk[2u * d], x[n][0], wk[2u * d + 1u], x[n][1]));
            FOR(c, 2) val[c][n] = q8(k32(float4(0.0, 0.0, 0.0, 0.0), x[n][0], wv_[c], x[n][1], wv_[2u + c]));
        }
#if KIND == 4            // (when a stage asks for the output's weights and the fifth position tile is timed)
        wo = T4(hw, W_WO0, 0u);
        HOLD(keep ^= wo.x;)
#endif
        FOR(wv, 4) {
            if (wv > 0u) WAVE_SYNC
            float4 e[4];         // [key tile]: this lane's keys
            FOR(kt, 4) {
                if (kt < wv) {
                    e[kt] = scoreGet(wv, kt);
                } else {
                    float4 s = pos[kt == 2u && wv == 1u ? 4u : kt - wv];
                    FOR(d, QKC) s = mma(key[kt][d], key[wv][d], s);
                    e[kt] = softmaxE(s);
                    if (kt > wv) scorePut(kt, wv, e[kt]);
                }
            }
            const float r = 1.0 / columnSum((e[0] + e[1]) + (e[2] + e[3]));
            uint p[4];
            FOR(kt, 4) p[kt] = q8(e[kt] * r);
            if (KIND == 2 && wv == 0u) { ASK_POS(4u) HOLD(keep ^= asuint(pos[4].x);) }
            FOR(c, 2) o[wv][c] = q8(k32(k32(float4(0.0, 0.0, 0.0, 0.0), val[c][0], p[0], val[c][1], p[1]), val[c][2], p[2], val[c][3], p[3]));
        }
        WAVE_SYNC
#if KIND != 4
        wo = T4(hw, W_WO0, 0u);
#endif
        FOR(m, MT) FOR(wv, 4) AT[wv][m] = k32(AT[wv][m], wo[2u * m], o[wv][0], wo[2u * m + 1u], o[wv][1]);
    }

    // ---------------------------------------------------------------- r = x + attention * s1; y = r + MLP(r) * s2
    float4 ML[4][MT];
    FOR(m, MT) {
        const float4 b = bias(W_BU_F + 64u * m);
        FOR(wv, 4) { x[wv][m] = q8(AT[wv][m] * f1); ML[wv][m] = mad(AT[wv][m], g2, b); }
    }
    ROLLED(bn, NB) {
        const uint bw = RW4 + BRANCH * bn;
        float4 bd[2];
        FOR(c, 2) bd[c] = bias(BRANCH * bn + (W_BD0_F + 64u * c));
        const uint4 wd = T4(bw, W_WD0, 0u), wu = T4(bw, W_WU0, 0u);
        FOR(j, 4) {
            uint h[2];
            FOR(c, 2) h[c] = q8(act2(k32(bd[c], wd[2u * c], x[j][0], wd[2u * c + 1u], x[j][1])));
            FOR(m, MT) ML[j][m] = k32(ML[j][m], wu[2u * m], h[0], wu[2u * m + 1u], h[1]);
        }
    }

#if KIND == 5
    // ---------------------------------------------------------------- y for the tail: the pairs of natural channels 2k, 2k + 1
    // for k < 9, sixteen words' room a pixel
    const uint to = 16u * inter(col) + cb / 4u + opaqueWord;
    FOR(wv, 4) {
        const uint t = to + 128u * (wv & 1u) + 512u * (wv >> 1);
        const uint2 a = h4(ML[wv][0] * f2), b = h4(ML[wv][1] * f2);
        SM[t] = a.x; SM[t + 4u] = b.x; SM[t + 8u] = a.y;
    }
    WAVE_SYNC
    const int2 at0 = int2(x0, y0);
    [branch] if (and(all(at0 >= 1), all(at0 + 9 <= int2(ex, ey) >> 1 << 1))) rr2_tail(true, at0);
    else rr2_tail(false, at0);
#else
    // ---------------------------------------------------------------- the stage's tokens
#if KIND == 4
    uint wh[MT];
    FOR(kt, MT) wh[kt] = TA(RW, W_WH, C, 0u, kt);
    const float4 bh = bias(W_BH_F);
    const uint hat = inter(col) + opaqueWord;
    win_find(x0, y0, ex, ey);           // (not needed earlier, and it keeps eight registers)
#endif
    FOR(wv, 4) {
        const uint o = win_at(wv, outOff);   // (a token inside the picture is not mirrored)
        uint w[MT];
        FOR(m, MT) w[m] = q8(ML[wv][m] * f2);
        [branch] if (win_whole) { FOR(m, MT) arena.Store(o + 16u * m, w[m]); }
        else {
            FOR(m, MT) w[m] = pinned(w[m]);
            if (win_in(wv)) FOR(m, MT) arena.Store(o + 16u * m, w[m]);
        }
#if KIND == 4
        const float4 hv = k32(bh, wh[0], w[0], wh[1], w[1]);
        if (lane < 16u) HD[hat + 8u * (wv & 1u) + 32u * (wv >> 1)] = hv;
#endif
    }
#if KIND == 4
    WAVE_SYNC
    rr2_guide();
#endif
#endif
#if RR2_FLOW && KIND != 5
    flowSignal(index, group.xy);
#endif
}
