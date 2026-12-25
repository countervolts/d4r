// ../rr/rr2_x.comp with RR2_LEAN for AMD's D3D12 driver: preset F's 64-, 96- and 128-channel stages (KIND 0 - 3) with one
// 64-lane wave per 8x8-token window. See there for the algorithm and rr64.hlsli for the layouts. Differences:
//   - an AGS operation is a run of atomics on a reserved UAV, across which the driver moves no buffer load: the weight tiles
//     of a loop's products are loaded in front of them, so that they wait for memory once
//   - the guide is f32 up to its one rounding at the end
// compile_rr_dxil.py builds it with the stage's rr2_stage.h.
#include "rr2_stage.h"
groupshared uint SM[C > 80 ? 16 * C : 1280];        // KIND 2: the expansion; then the scores; then the merge's rows
#include "rr64.hlsli"
#if KIND > 3 || (C != 32 && C != 64 && C != 96 && C != 128)
#error rr2_x.hlsl: a 64-, 96- or 128-channel stage
#endif
static const uint MT = uint(C) / 16u, HEAD = W_WQK1 - W_WQK0, HEADX = W_WVT1 - W_WVT0, BRANCH = W_WD1 - W_WD0;
#if KIND != 2
groupshared float4 HV[64];          // the guide head per token, then the guide output
#endif
float4 guideAt(uint off, int x, int y, int w) { const uint2 a = arena.Load2(off + uint(y * w + x) * 8u); return float4(unhalf(a.x), unhalf(a.y)); }
float3 sig(float3 v) { return 1.0 / (exp2(v * -1.4426950216293335) + 1.0); }

[WaveSize(64)] [numthreads(64, 1, 1)]
void d4r_entry(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    lanes(group.xy);
    const int ex = int(PRM(0u)), ey = int(PRM(1u)), hx = ex / 2, hy = ey / 2;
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
    const float f1 = s01.y, f2 = s23.x / ACT_SCALE, g1 = 1.0 / f1, g2 = f1 / f2;

    // ---------------------------------------------------------------- the block's input, [16-token slice][channel tile]
    uint x[4][MT];
    float4 AT[4][MT];
#if KIND == 0 || KIND == 3
    FOR(wv, 4) {
        const uint tb = 4u * win_at[wv] + inOff + cb;
        FOR(m, MT) x[wv][m] = arena.Load(tb + (m >> 1) * plane + 16u * (m & 1u));
    }
#elif KIND == 1
    // enc1: the 2x2 group of encoder 0's 32-channel tokens, then x = W1 . group + b1
    {
        uint g[4][8], w[MT][8];
        float4 b[MT];
        FOR(wv, 4) {
            const uint k = inter(16u * wv + col);
            const int xx = mirror(x0 + int(k & 7u), ex), yy = mirror(y0 + int(k >> 3), ey);
            const uint tb = inOff + uint(4 * yy * ex + 2 * xx) * 32u + cb, row = uint(2 * ex) * 32u;
            FOR(kt, 8) g[wv][kt] = arena.Load(tb + (kt >> 2) * row + 16u * (kt & 3u));
        }
        FOR(m, MT) { b[m] = bias(W_B1_F + 64u * m); FOR(kt, 8) w[m][kt] = TA(RW, W_W1, 128, m, kt); }
        FOR(m, MT) FOR(wv, 4) {
            float4 a = b[m];
            [unroll] for (uint kt = 0u; kt < 8u; kt += 2u) a = k32(a, w[m][kt], g[wv][kt], w[m][kt + 1u], g[wv][kt + 1u]);
            x[wv][m] = q8(a);
        }
    }
#else
    // a decoder's first kernel: the 16 low tokens expanded to four sub-positions, x = dq(e) + dq(skip) * s3
    {
        const int X0 = x0 >> 1, Y0 = y0 >> 1;
        uint lb[CL / 16], sk[4][MT];
        const uint lt = inOff + uint(mirror(Y0 + int(col >> 2), hy) * hx + mirror(X0 + int(col & 3u), hx)) * 32u + cb;
        FOR(kt, CL / 16) lb[kt] = arena.Load(lt + (kt >> 1) * lplane + 16u * (kt & 1u));
        FOR(wv, 4) FOR(m, MT) sk[wv][m] = arena.Load(4u * win_at[wv] + skOff + cb + (m >> 1) * plane + 16u * (m & 1u));
        ROLLED(s, 4) {
            const uint ws = RW + 256u * (uint(CL) / 16u) * MT * s;
            uint w[MT][CL / 16];
            float4 a[MT];
            FOR(m, MT) { a[m] = bias(W_BE_F + 64u * MT * s + 64u * m); FOR(kt, CL / 16) w[m][kt] = TA(ws, W_WE, CL, m, kt); }
            FOR(m, MT) {
                [unroll] for (uint kt = 0u; kt < CL / 16; kt += 2u) a[m] = k32(a[m], w[m][kt], lb[kt], w[m][kt + 1u], lb[kt + 1u]);
                SM[col * uint(C) + 4u * (MT * s + m) + cb / 4u] = q8(a[m]);
            }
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
    uint wk[2][MT];
    uint hw = RW, hv = RW, hf = 4u * cb + 64u * col;
#define ASK_K(c, kt) wk[c][kt] = TA(hw, W_WQK0, C, c, kt);
    FOR(c0, 2) FOR(k0, MT) ASK_K(c0, k0)
    ROLLED(hd, NH) {
        uint key[4][2], val[2][4], wv_[2][MT], wo[MT][2], o[4][2];
        float4 pos[5];
        FOR(c1, 2) {
            FOR(n, 4) {
                float4 q = 0.0;
                [unroll] for (uint kt = 0u; kt < MT; kt += 2u) q = k32(q, wk[c1][kt], x[n][kt], wk[c1][kt + 1u], x[n][kt + 1u]);
                key[n][c1] = q8(q);
            }
            FOR(j, MT) wv_[c1][j] = TV(hv, j, c1);
            HOLD(FOR(i, MT) keep ^= wv_[c1][i];)
        }
        // The position bias depends on the tokens' distance alone: key tile kt, query tile wv has the tile (kt - wv, 0) of
        // the first query tile, except (2, 1), whose neighbours lie the other way round
#define ASK_POS(kt) pos[kt] = asfloat(weights.Load4(hf + (W_BIAS0_F + ((kt) == 4u ? 9u : (kt) * 4u) * 1024u)));
        FOR(c2, 2) {
            if (c2 == 0u) { FOR(j, 3) ASK_POS(j) HOLD(FOR(i, 3) keep ^= asuint(pos[i].x);) }
            FOR(n, 4) {
                float4 v = 0.0;
                [unroll] for (uint kt = 0u; kt < MT; kt += 2u) v = k32(v, x[n][kt], wv_[c2][kt], x[n][kt + 1u], wv_[c2][kt + 1u]);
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
            if (wv == 1u) { FOR(m, MT) FOR(c, 2) wo[m][c] = TA(hw, W_WO0, 32, m, c); HOLD(FOR(m, MT) FOR(c, 2) keep ^= wo[m][c];) }
        }
        WAVE_SYNC
        hw += HEAD; hv += HEADX; hf += HEAD;
        FOR(m, MT) {
            FOR(wv, 4) AT[wv][m] = k32(AT[wv][m], wo[m][0], o[wv][0], wo[m][1], o[wv][1]);
            FOR(j, 2) ASK_K((2u * m + j) / MT, (2u * m + j) % MT)
            HOLD(FOR(i, 2) keep ^= wk[(2u * m + i) / MT][(2u * m + i) % MT];)
        }
    }

    // ---------------------------------------------------------------- r = x + attention * s1; y = r + MLP(r) * s2
    float4 ML[4][MT];            // times ACT_SCALE
    FOR(m, MT) {
        const float4 b = ACT_SCALE * bias(W_BU_F + 64u * m);
        FOR(wv, 4) { x[wv][m] = q8(AT[wv][m] * f1); ML[wv][m] = mad(AT[wv][m], g2, b); }
    }
    // the branches: into the 32 hidden channels for the four slices, then out of them
    uint wd[2][MT];
    float4 bd[2];
    uint bw = RW, bb = 0u;
#define ASK_D(c, kt) wd[c][kt] = TA(bw, W_WD0, C, c, kt);
#define ASK_B FOR(i, 2) bd[i] = bias(bb + (W_BD0_F + 64u * i));
    ASK_B
    FOR(c3, 2) FOR(k3, MT) ASK_D(c3, k3)
    ROLLED(br, NB) {
        uint wu[MT][2], h[4][2];
        FOR(c, 2) {
            FOR(j, 4) {
                float4 a = bd[c];
                [unroll] for (uint kt = 0u; kt < MT; kt += 2u) a = k32(a, wd[c][kt], x[j][kt], wd[c][kt + 1u], x[j][kt + 1u]);
                h[j][c] = q8(act2(a));
            }
            FOR(m, MT / 2u) FOR(i, 2) { const uint n = c * (MT / 2u) + m; wu[n][i] = TA(bw, W_WU0, 32, n, i); }
            HOLD(FOR(m, MT / 2u) FOR(i, 2) keep ^= wu[c * (MT / 2u) + m][i];)
        }
        bw += BRANCH; bb += BRANCH;
        ASK_B
        HOLD(FOR(i, 2) keep ^= asuint(bd[i].x);)
        FOR(m, MT) {
            FOR(j, 4) ML[j][m] = k32(ML[j][m], wu[m][0], h[j][0], wu[m][1], h[j][1]);
            FOR(i, 2) ASK_D((2u * m + i) / MT, (2u * m + i) % MT)
            HOLD(FOR(i, 2) keep ^= wd[(2u * m + i) / MT][(2u * m + i) % MT];)
        }
    }

    // ---------------------------------------------------------------- the stage's tokens; the merge's rows
#if KIND != 2
    uint wh[MT];
    FOR(kt, MT) wh[kt] = TA(RW, W_WH, C, 0u, kt);
    const float4 bh = bias(W_BH_F);
#endif
    FOR(wv, 4) {
        const uint t = inter(16u * wv + col), tx2 = t & 7u, ty2 = t >> 3;
        const uint o = 4u * win_at[wv] + outOff + cb;   // (a token inside the picture is not mirrored)
        uint w[MT];
        FOR(m, MT) w[m] = q8(ML[wv][m] * f2);
        [branch] if (win_whole) { FOR(m, MT) arena.Store(o + (m >> 1) * plane + 16u * (m & 1u), w[m]); }
        else {
            FOR(m, MT) w[m] = pinned(w[m]);
            if (win_in[wv]) FOR(m, MT) arena.Store(o + (m >> 1) * plane + 16u * (m & 1u), w[m]);
        }
#if KIND < 2
        const uint mr = (ty2 >> 1) < 2u ? 2u * (tx2 >> 1) + (ty2 >> 1) : 8u + 2u * (tx2 >> 1) + (ty2 >> 1) - 2u;
        const uint g = mr * uint(C) + (2u * (ty2 & 1u) + (tx2 & 1u)) * (uint(C) / 4u) + cb / 4u;
        FOR(m, MT) SM[g + 4u * m] = w[m];
#endif
#if KIND != 2
        float4 hv = bh;
        [unroll] for (uint kt = 0u; kt < MT; kt += 2u) hv = k32(hv, wh[kt], w[kt], wh[kt + 1u], w[kt + 1u]);
        hv = asfloat(uint4(asuint(hv)) | opaqueZero);
        if (lane < 16u) HV[t] = hv;
#endif
    }

#if KIND != 2
    // ---------------------------------------------------------------- the guide image, one token per lane
    WAVE_SYNC
    {
        const int tx = x0 + int(lane & 7u), ty = y0 + int(lane >> 3);
        const bool in_ = win_whole || (tx >= 0 && ty >= 0 && tx < ex && ty < ey);
        const float4 h = HV[lane];
        const float4 gate = float4(sig(h.xyz) * s01.x, 0.0);
#if KIND == 3
        const int bx = tx <= 0 ? 0 : (tx - 1) >> 1, by = ty <= 0 ? 0 : (ty - 1) >> 1;
        const float wx = tx <= 0 ? 0.0 : ((tx & 1) != 0 ? 0.25 : 0.75), wy = ty <= 0 ? 0.0 : ((ty & 1) != 0 ? 0.25 : 0.75);
        const int x1 = min(bx + 1, hx - 1), y1 = min(by + 1, hy - 1);
        const float4 up = lerp(lerp(guideAt(gInOff, bx, by, hx), guideAt(gInOff, x1, by, hx), wx),
                               lerp(guideAt(gInOff, bx, y1, hx), guideAt(gInOff, x1, y1, hx), wx), wy);
        const float al = sig(h.www).x;
        float4 o4 = min(mad(guideAt(gEncOff, tx, ty, ex), 1.0 - al, up * gate * al), 65504.0);
#else
        float4 o4 = min(guideAt(gInOff, tx, ty, ex) * gate, 65504.0);
#endif
        o4 = in_ ? o4 : 0.0;
        uint2 w = h4(o4);
        const uint a = gOutOff + uint(ty * ex + tx) * 8u;
        [branch] if (win_whole) arena.Store2(a, w);
        else { w.x = pinned(w.x); w.y = pinned(w.y); if (in_) arena.Store2(a, w); }
#if KIND < 2
        HV[lane] = o4;
#endif
    }
#endif
#if KIND < 2
    WAVE_SYNC
    // ---------------------------------------------------------------- the 2x2 merge to the next level; the guide halved
    {
        const uint MM = uint(CM) / 16u;
        float4 a[MM];
        FOR(m, MM) a[m] = bias(W_BM_F + 64u * m);
        const uint at = col * uint(C) + cb / 4u;
        ROLLED(kq, C / 16) {         // four of the group's channel tiles at a time
            const uint mw = RW + 1024u * kq;
            uint w[MM][4], g[4];
            FOR(ks, 4) { g[ks] = SM[at + 16u * kq + 4u * ks]; FOR(m, MM) w[m][ks] = TA(mw, W_WM, 4 * C, m, ks); }
            FOR(m, MM) a[m] = k32(k32(a[m], w[m][0], g[0], w[m][1], g[1]), w[m][2], g[2], w[m][3], g[3]);
        }
        const uint2 mxy = col < 8u ? uint2(col >> 1, col & 1u) : uint2((col - 8u) >> 1, 2u + (col & 1u));
        const int X = x0 / 2 + int(mxy.x), Y = y0 / 2 + int(mxy.y);
        const uint o = mrgOff + uint(Y * hx + X) * 32u + cb;
        uint q[MM];
        FOR(m, MM) q[m] = q8(a[m]);
        [branch] if (win_whole) { FOR(m, MM) arena.Store(o + (m >> 1) * lplane + 16u * (m & 1u), q[m]); }
        else {
            FOR(m, MM) q[m] = pinned(q[m]);
            if (X >= 0 && Y >= 0 && X < hx && Y < hy) FOR(m, MM) arena.Store(o + (m >> 1) * lplane + 16u * (m & 1u), q[m]);
        }
        const uint mx = lane & 3u, my = (lane >> 2) & 3u, t00 = 16u * my + 2u * mx;
        const int gx = x0 + 2 * int(mx), gy = y0 + 2 * int(my);
        uint2 hm = h4(0.25 * ((HV[t00] + HV[t00 + 1u]) + (HV[t00 + 8u] + HV[t00 + 9u])));
        hm.x = pinned(hm.x); hm.y = pinned(hm.y);
        if (lane < 16u && gx >= 0 && gy >= 0 && gx < ex && gy < ey) arena.Store2(gHalfOff + uint((gy / 2) * hx + gx / 2) * 8u, hm);
    }
#endif
#if RR2_FLOW
    flowSignal(index, group.xy);
#endif
}
