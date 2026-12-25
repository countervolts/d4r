// Preset F's 128- and 160-channel stages (enc3 - enc5, dec4, dec3) for AMD's D3D12 driver: a window is a group of WAVES
// 64-lane waves. These levels have few windows (28 of 160 channels at 1707x960, for 128 SIMDs), so one wave a window
// leaves the SIMDs waiting for its results; here the waves share a window's work and pass what each made through the
// group's shared memory. See rr2_x.hlsl for the algorithm and rr64.hlsli for the layouts:
//   the attention's heads, the hidden units' tiles: divided among the waves, each for all four 16-token slices
//   the sums over them: every wave adds up its own channel tiles, m = pw + WAVES * j, in the order of rr2_x.hlsl
// compile_rr_dxil.py builds it with the stage's rr2_stage.h.
#include "rr2_stage.h"
#ifndef WAVES
#define WAVES 4
#endif
#ifndef RB
#define RB (NB / 2)                  // the MLP's branches between two exchanges
#endif
#ifndef RC
#define RC (RB / 2)                  // ... and the branches whose hidden values and weights a wave holds at a time
#endif
#if (KIND != 0 && KIND != 2 && KIND != 3) || (C != 128 && C != 160) || (2 * RB) % WAVES || WAVES % 2 || NB % RB || RB % RC
#error rr2_d.hlsl: a 128- or 160-channel stage
#endif
#define P uint(WAVES)
static const uint MT = uint(C) / 16u, MO = (MT + P - 1u) / P;      // channel tiles, those of a wave (at most)
static const uint HEADS = (uint(NH) + P - 1u) / P;                 // heads of a wave
static const uint UNITS = 2u * uint(RB) / P;                       // hidden tiles of a wave between two exchanges
// shared memory: a tile (16 tokens of a slice wv, 16 channels) is 64 words, a word a lane
//   O: the heads' output, then the hidden values (or the expansion); X: the block's input, then r, then the output's rows;
//   H: the guide's four numbers a token
#if NH > RB
#define SLOTS NH
#else
#define SLOTS RB
#endif
#define AT_O 0u
#define AT_X (512u * uint(SLOTS))
#define AT_H (AT_X + 16u * uint(C))
groupshared uint SM[512 * SLOTS + 16 * C + 256];
#include "rr64.hlsli"
static const uint HEAD = W_WQK1 - W_WQK0, HEADX = W_WVT1 - W_WVT0, BRANCH = W_WD1 - W_WD0;
#define GROUP_SYNC GroupMemoryBarrierWithGroupSync();
#define OWN(j) [branch] if (MT % P == 0u || (j) + 1u < MO || P * (j) + pw < MT)       // the wave has a tile j
#define TILE(base, m, wv) SM[lane + opaqueWord + ((base) + 64u * (4u * (m) + (wv)))]
#define OWNTILE(base, j, wv) SM[lane + own64 + ((base) + 64u * (4u * P * (j) + (wv)))]
float4 guideAt(uint off, int x, int y, int w) { const uint2 a = arena.Load2(off + uint(y * w + x) * 8u); return float4(unhalf(a.x), unhalf(a.y)); }
float3 sig(float3 v) { return 1.0 / (exp2(v * -1.4426950216293335) + 1.0); }

[WaveSize(64)] [numthreads(64 * WAVES, 1, 1)]
void d4r_entry(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    lanes(group.xy);
    const uint pw = WaveReadLaneFirst(index >> 6);
    const uint own64 = 256u * pw + opaqueWord;
    const int ex = int(PRM(0u)), ey = int(PRM(1u)), hx = ex / 2, hy = ey / 2;
    const uint inOff = PRM(2u), skOff = PRM(4u), outOff = PRM(8u), mrgOff = PRM(10u), shift = PRM(20u);
    const uint gInOff = PRM(12u), gEncOff = PRM(14u), gOutOff = PRM(16u), gHalfOff = PRM(18u);
    const float2 s01 = unhalf(PRM(23u)), s23 = unhalf(PRM(24u));
    const int x0 = 8 * int(group.x) - int(shift & 0xffffu), y0 = 8 * int(group.y) - int(shift >> 16);
    const uint plane = uint(ex * ey) * 32u, lplane = uint(hx * hy) * 32u;
    win_find(x0, y0, ex, ey);

    // the first head's weights, asked for before the wait for the windows that this one reads
    uint wk[2][MT], wv_[2][MT];
    float4 pos[9];
    uint hw = RW + HEAD * pw, hv = RW + HEADX * pw, hf = 4u * cb + 64u * col + HEAD * pw;
#define ASK_K { FOR(c, 2) FOR(kt, MT) wk[c][kt] = TA(hw, W_WQK0, C, c, kt); HOLD(FOR(c, 2) FOR(kt, MT) keep ^= wk[c][kt];) }
#define ASK_V { FOR(c, 2) FOR(kt, MT) wv_[c][kt] = TV(hv, kt, c); HOLD(FOR(c, 2) FOR(kt, MT) keep ^= wv_[c][kt];) }
    // The position bias depends on the tokens' distance alone, so key tile kt and query tile wv have the tile of another
    // pair, POS(kt, wv) in the list of the nine that differ
    static const uint POSK[9] = { 0u, 1u, 2u, 3u, 2u, 0u, 0u, 0u, 1u }, POSQ[9] = { 0u, 0u, 0u, 0u, 1u, 1u, 2u, 3u, 2u };
#define POS(kt, wv) ((kt) >= (wv) ? ((kt) == 2u && (wv) == 1u ? 4u : (kt) - (wv)) : ((kt) == 1u && (wv) == 2u ? 8u : 4u + (wv) - (kt)))
#define ASK_POS { FOR(t, 9) pos[t] = asfloat(weights.Load4(hf + (W_BIAS0_F + (4u * POSK[t] + POSQ[t]) * 1024u))); HOLD(FOR(t, 9) keep ^= asuint(pos[t].x);) }
    ASK_K ASK_V
#if RR2_FLOW
    flowWait(index, x0, y0);
#endif
    // r = x + attention * s1 and y = r + MLP(r) * s2 with x / s1 and r / s2 in the accumulators from the start
    const float f1 = s01.y, f2 = s23.x / ACT_SCALE, g1 = 1.0 / f1, g2 = f1 / f2;
    const uint ow = RW + 512u * pw, ob = 64u * pw;          // the wave's tiles in the matrices with 32 inputs, in a bias

    // ---------------------------------------------------------------- the block's input, [16-token slice][channel tile]
    uint x[4][MT];
#if KIND != 2
    FOR(wv, 4) {
        const uint tb = 4u * win_at[wv] + inOff + cb;
        FOR(m, MT) x[wv][m] = arena.Load(tb + (m >> 1) * plane + 16u * (m & 1u));
    }
#else
    // (e stays in X until the sum over the heads starts from it; x goes through O)
#define EXPANDED(wv) AT_X + ((WIN_LY * 2u + (WIN_LX >> 1)) * uint(C) + (WIN_LX & 1u) * (uint(C) / 4u) + cb / 4u) + ((WIN_DY(wv) >> 1) * 4u * uint(C) + (WIN_DY(wv) & 1u) * (uint(C) / 2u))
#define SKIP(wv, m) arena.Load(4u * win_at[wv] + skOff + cb + ((m) >> 1) * plane + 16u * ((m) & 1u))
    // a decoder's first kernel: the 16 low tokens expanded to four sub-positions, x = dq(e) + dq(skip) * s3
    {
        const int X0 = x0 >> 1, Y0 = y0 >> 1;
        uint lb[CL / 16], sk[4][MO];
        const uint lt = inOff + uint(mirror(Y0 + int(col >> 2), hy) * hx + mirror(X0 + int(col & 3u), hx)) * 32u + cb;
        FOR(kt, CL / 16) lb[kt] = arena.Load(lt + (kt >> 1) * lplane + 16u * (kt & 1u));
        FOR(wv, 4) FOR(j, MO) sk[wv][j] = SKIP(wv, P * j + pw);
        const uint we = RW + 16u * uint(CL) * pw;
        FOR(s, 4) {
            uint w[MO][CL / 16];
            float4 a[MO];
            FOR(j, MO) { a[j] = bias(ob + (W_BE_F + 64u * (MT * s + P * j))); FOR(kt, CL / 16) w[j][kt] = TA(we, W_WE, CL, MT * s + P * j, kt); }
            FOR(j, MO) OWN(j) {
                [unroll] for (uint kt = 0u; kt < CL / 16; kt += 2u) a[j] = k32(a[j], w[j][kt], lb[kt], w[j][kt + 1u], lb[kt + 1u]);
                SM[AT_X + col * uint(C) + 4u * (MT * s + P * j + pw) + cb / 4u] = q8(a[j]);
            }
        }
        GROUP_SYNC
        FOR(wv, 4) {
            // the low token under this one and the sub-position in it: the lane's part, then the slice's
            const uint eb = EXPANDED(wv);
            FOR(j, MO) OWN(j) OWNTILE(AT_O, j, wv) = q8(mad(e4(sk[wv][j]), s23.y, e4(SM[eb + 4u * (P * j + pw)])));
        }
        GROUP_SYNC
        FOR(wv, 4) FOR(m, MT) x[wv][m] = TILE(AT_O, m, wv);
        GROUP_SYNC
    }
#endif

    // ---------------------------------------------------------------- attention: a wave's heads
    uint at = lane + 512u * pw + opaqueWord;
    ROLLED(i, HEADS) [branch] if (uint(NH) % P == 0u || P * i + pw < uint(NH)) {
        uint key[4][2], val[2][4];
        FOR(c, 2) FOR(n, 4) {
            float4 q = 0.0;
            [unroll] for (uint kt = 0u; kt < MT; kt += 2u) q = k32(q, wk[c][kt], x[n][kt], wk[c][kt + 1u], x[n][kt + 1u]);
            key[n][c] = q8(q);
        }
        ASK_POS
        FOR(c, 2) FOR(n, 4) {
            float4 v = 0.0;
            [unroll] for (uint kt = 0u; kt < MT; kt += 2u) v = k32(v, x[n][kt], wv_[c][kt], x[n][kt + 1u], wv_[c][kt + 1u]);
            val[c][n] = q8(v);
        }
        hw += HEAD * P;
        if (HEADS > 1u) ASK_K
        FOR(wv, 4) {
            float4 e[4];         // [key tile]: this lane's keys
            FOR(kt, 4) e[kt] = softmaxE(k32(pos[POS(kt, wv)], key[kt][0], key[wv][0], key[kt][1], key[wv][1]));
            const float r = 1.0 / columnSum((e[0] + e[1]) + (e[2] + e[3]));
            uint p[4];
            FOR(kt, 4) p[kt] = q8(e[kt] * r);
            FOR(c, 2) SM[at + (AT_O + 64u * (2u * wv + c))] = q8(k32(k32(float4(0.0, 0.0, 0.0, 0.0), val[c][0], p[0], val[c][1], p[1]), val[c][2], p[2], val[c][3], p[3]));
        }
        hf += HEAD * P; hv += HEADX * P; at += 512u * P;
        if (HEADS > 1u) ASK_V
    }
    // ... and the sum over all heads for the wave's channel tiles, from the residual
#ifndef HC
#define HC 4u
#endif
    float4 AT[4][MO];
    {
        uint wo[HC][MO][2], xo[4][MO];
#if KIND == 2
        uint ex_[4][MO];
        FOR(wv, 4) { const uint eb = EXPANDED(wv); FOR(j, MO) { xo[wv][j] = SKIP(wv, P * j + pw); ex_[wv][j] = SM[eb + 4u * (P * j + pw)]; } }
#else
        FOR(wv, 4) FOR(j, MO) { const uint m = P * j + pw; xo[wv][j] = arena.Load(4u * win_at[wv] + inOff + cb + (m >> 1) * plane + 16u * (m & 1u)); }
#endif
        uint uo = ow, so = lane + opaqueWord;
#define ASK_O { FOR(h, HC) FOR(j, MO) FOR(c, 2) wo[h][j][c] = TA(uo, W_WO0 + HEAD * h, 32, P * j, c); HOLD(FOR(h, HC) FOR(j, MO) FOR(c, 2) keep ^= wo[h][j][c];) }
        HOLD(FOR(wv, 4) FOR(j, MO) keep ^= xo[wv][j];)
        ASK_O
        GROUP_SYNC
        FOR(j, MO) {
            const float4 b = bias(ob + (W_BO_F + 64u * P * j));
#if KIND == 2
            FOR(wv, 4) AT[wv][j] = mad(mad(e4(xo[wv][j]), s23.y, e4(ex_[wv][j])), g1, b);
#else
            FOR(wv, 4) AT[wv][j] = mad(e4(xo[wv][j]), g1, b);
#endif
        }
        ROLLED(q, uint(NH) / HC) {
            uint o[HC][4][2];
            FOR(h, HC) FOR(wv, 4) FOR(c, 2) o[h][wv][c] = SM[so + (AT_O + 512u * h + 64u * (2u * wv + c))];
            FOR(j, MO) OWN(j) FOR(h, HC) FOR(wv, 4) AT[wv][j] = k32(AT[wv][j], wo[h][j][0], o[h][wv][0], wo[h][j][1], o[h][wv][1]);
            uo += HEAD * HC; so += 512u * HC;
            if (uint(NH) / HC > 1u) ASK_O
        }
    }

    // ---------------------------------------------------------------- r = x + attention * s1; y = r + MLP(r) * s2
    float4 ML[4][MO];            // times ACT_SCALE
    // a wave's hidden tiles: (branch, half) = (pw >> 1, pw & 1) and every WAVES / 2 branches from there
    uint wd[MT], wn[MT];         // the weights of the one that computes and of the next
    float4 bd, bn;
    uint bw = RW + BRANCH * (pw >> 1) + 16u * uint(C) * (pw & 1u), bb = BRANCH * (pw >> 1) + 64u * (pw & 1u);
#define ASK_D(b, w) { b = bias(bb + W_BD0_F); FOR(kt, MT) w[kt] = TA(bw, W_WD0, C, 0u, kt); HOLD(keep ^= asuint(b.x); FOR(kt, MT) keep ^= w[kt];) \
    bw += BRANCH * (P / 2u); bb += BRANCH * (P / 2u); }
    ASK_D(bd, wd)
    FOR(j, MO) {
        const float4 b = ACT_SCALE * bias(ob + (W_BU_F + 64u * P * j));
        FOR(wv, 4) ML[wv][j] = mad(AT[wv][j], g2, b);
        OWN(j) FOR(wv, 4) OWNTILE(AT_X, j, wv) = q8(AT[wv][j] * f1);
    }
    GROUP_SYNC
    uint uw = ow;
    ROLLED(r, NB / RB) {
        {
            uint y[4][MT];
            FOR(wv, 4) FOR(m, MT) y[wv][m] = TILE(AT_X, m, wv);
            uint to = lane + 512u * (pw >> 1) + 64u * (pw & 1u) + opaqueWord;
            ROLLED(i, UNITS) {
                ASK_D(bn, wn)
                FOR(wv, 4) {
                    float4 a = bd;
                    [unroll] for (uint kt = 0u; kt < MT; kt += 2u) a = k32(a, wd[kt], y[wv][kt], wd[kt + 1u], y[wv][kt + 1u]);
                    SM[to + (AT_O + 128u * wv)] = q8(act2(a));
                }
                to += 512u * (P / 2u);
                bd = bn; FOR(kt, MT) wd[kt] = wn[kt];
            }
        }
        uint wu[RC][MO][2];
#define ASK_U { FOR(b, RC) FOR(j, MO) FOR(c, 2) wu[b][j][c] = TA(uw, W_WU0 + BRANCH * b, 32, P * j, c); HOLD(FOR(b, RC) FOR(j, MO) FOR(c, 2) keep ^= wu[b][j][c];) }
        ASK_U
        uint so = lane + opaqueWord;
        GROUP_SYNC
        ROLLED(q, RB / RC) {
            uint h[RC][4][2];
            FOR(b, RC) FOR(wv, 4) FOR(c, 2) h[b][wv][c] = SM[so + (AT_O + 512u * b + 64u * (2u * wv + c))];
            FOR(j, MO) OWN(j) FOR(b, RC) FOR(wv, 4) ML[wv][j] = k32(ML[wv][j], wu[b][j][0], h[b][wv][0], wu[b][j][1], h[b][wv][1]);
            uw += BRANCH * RC; so += 512u * RC;
            if (RB / RC > 1) ASK_U
        }
        if (NB / RB > 1) GROUP_SYNC
    }

    // ---------------------------------------------------------------- the stage's tokens; the merge's rows
    uint row[4];
    FOR(wv, 4) {
        const uint t = inter(16u * wv + col), tx2 = t & 7u, ty2 = t >> 3;
        const uint o = 4u * win_at[wv] + outOff + cb;   // (a token inside the picture is not mirrored)
        const uint mr = (ty2 >> 1) < 2u ? 2u * (tx2 >> 1) + (ty2 >> 1) : 8u + 2u * (tx2 >> 1) + (ty2 >> 1) - 2u;
        row[wv] = AT_X + mr * uint(C) + (2u * (ty2 & 1u) + (tx2 & 1u)) * (uint(C) / 4u) + cb / 4u;
        FOR(j, MO) OWN(j) {
            const uint m = P * j + pw;
            uint w = q8(ML[wv][j] * f2);
            [branch] if (win_whole) arena.Store(o + (m >> 1) * plane + 16u * (m & 1u), w);
            else { w = pinned(w); if (win_in[wv]) arena.Store(o + (m >> 1) * plane + 16u * (m & 1u), w); }
#if KIND != 2
            SM[row[wv] + 4u * m] = w;
#endif
        }
    }

#if KIND != 2
    {
        uint wh[MT];
        FOR(kt, MT) wh[kt] = TA(RW, W_WH, C, 0u, kt);
        const float4 bh = bias(W_BH_F);
        GROUP_SYNC
        // the guide's head, four numbers a token
        FOR(wv, 4) [branch] if (wv % P == pw) {
            float4 v = bh;
            uint w[MT];
            FOR(kt, MT) w[kt] = SM[row[wv] + 4u * kt];
            [unroll] for (uint kt = 0u; kt < MT; kt += 2u) v = k32(v, wh[kt], w[kt], wh[kt + 1u], w[kt + 1u]);
            v = asfloat(uint4(asuint(v)) | opaqueZero);
            const uint t = inter(16u * wv + col);
            if (lane < 16u) FOR(i, 4) SM[AT_H + 4u * t + i] = asuint(v[i]);
        }
        GROUP_SYNC
    }
    // ---------------------------------------------------------------- the guide image, one token per lane
    [branch] if (pw == 0u)
    {
        const int tx = x0 + int(lane & 7u), ty = y0 + int(lane >> 3);
        const bool in_ = win_whole || (tx >= 0 && ty >= 0 && tx < ex && ty < ey);
        float4 h;
        FOR(i, 4) h[i] = asfloat(SM[AT_H + 4u * lane + i]);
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
#if CM
        FOR(i, 4) SM[AT_H + 4u * lane + i] = asuint(o4[i]);
        GroupMemoryBarrier();       // the wave's own
        const uint mx = lane & 3u, my = (lane >> 2) & 3u, t00 = AT_H + 4u * (16u * my + 2u * mx);
        const int gx = x0 + 2 * int(mx), gy = y0 + 2 * int(my);
        float4 g[4];
        FOR(k, 4) FOR(i, 4) g[k][i] = asfloat(SM[t00 + 4u * ((k & 1u) + 8u * (k >> 1)) + i]);
        uint2 hm = h4(0.25 * ((g[0] + g[1]) + (g[2] + g[3])));
        hm.x = pinned(hm.x); hm.y = pinned(hm.y);
        if (lane < 16u && gx >= 0 && gy >= 0 && gx < ex && gy < ey) arena.Store2(gHalfOff + uint((gy / 2) * hx + gx / 2) * 8u, hm);
#endif
    }
#endif
#if KIND == 0 && CM
    // ---------------------------------------------------------------- the 2x2 merge to the next level
    {
        const uint MM = uint(CM) / 16u, MG = (MM + P - 1u) / P;
        float4 a[MG];
        FOR(j, MG) a[j] = bias(ob + (W_BM_F + 64u * P * j));
        const uint at = AT_X + col * uint(C) + cb / 4u;
        uint mw = RW + 64u * uint(C) * pw, w[MG][4];
#define ASK_M { FOR(j, MG) FOR(ks, 4) w[j][ks] = TA(mw, W_WM, 4 * C, P * j, ks); HOLD(FOR(j, MG) FOR(ks, 4) keep ^= w[j][ks];) }
        ASK_M
        ROLLED(kq, C / 16) {      // four of the group's channel tiles at a time
            uint g[4];
            FOR(ks, 4) g[ks] = SM[at + 16u * kq + 4u * ks];
            FOR(j, MG) [branch] if (MM % P == 0u || j + 1u < MG || P * j + pw < MM) a[j] = k32(k32(a[j], w[j][0], g[0], w[j][1], g[1]), w[j][2], g[2], w[j][3], g[3]);
            mw += 1024u;
            ASK_M
        }
        const uint2 mxy = col < 8u ? uint2(col >> 1, col & 1u) : uint2((col - 8u) >> 1, 2u + (col & 1u));
        const int X = x0 / 2 + int(mxy.x), Y = y0 / 2 + int(mxy.y);
        const uint o = mrgOff + uint(Y * hx + X) * 32u + cb;
        FOR(j, MG) [branch] if (MM % P == 0u || j + 1u < MG || P * j + pw < MM) {
            const uint m = P * j + pw;
            uint q = q8(a[j]);
            [branch] if (win_whole) arena.Store(o + (m >> 1) * lplane + 16u * (m & 1u), q);
            else { q = pinned(q); if (X >= 0 && Y >= 0 && X < hx && Y < hy) arena.Store(o + (m >> 1) * lplane + 16u * (m & 1u), q); }
        }
    }
#endif
#if RR2_FLOW
    flowSignal(index, group.xy);
#endif
}
