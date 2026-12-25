// Preset M's network on AMD's D3D12 driver with one 64-lane wave per block of 8x8 tokens (four 4x4 windows):
// ../layer_m64.comp with M_FAST (f32 sums, no binary16 rounding between the products). See there for the algorithm and
// w64.hlsli for the matrices. KIND 0 plain, 1 encoder with the 2x2 patch merge, 2 decoder with the patch expand and skip;
// bindings, parameter block and weights: layer_m.hlsl.
#ifndef C
#define C 64
#endif
#ifndef NH
#define NH 2
#endif
#ifndef KIND
#define KIND 0
#endif
#ifndef XC
#define XC 16
#endif
#ifndef MLP_STEPS
#define MLP_STEPS 2
#endif
#ifndef HEAD_STEPS
#define HEAD_STEPS 1
#endif
#if KIND > 2
#error layer_m64.hlsl: KIND 0 - 2 (preset M's layers)
#endif
#include "w64.hlsli"
ByteAddressBuffer prm : register(t0);
#ifdef M_CHAIN   // no barrier between the layers (flow.hlsli); its words follow the tensor offsets
RWByteAddressBuffer w8 : register(u1);        // (never written, see HERE)
RWByteAddressBuffer w16 : register(u2);
globallycoherent RWByteAddressBuffer inb : register(u3);
globallycoherent RWByteAddressBuffer skb : register(u4);
globallycoherent RWByteAddressBuffer out0 : register(u5);
globallycoherent RWByteAddressBuffer out1 : register(u6);
globallycoherent RWByteAddressBuffer flowFlags : register(u7);
#define FLOW_WORD(i) prm.Load(304u + 4u * (i))
#define FLOW_W int(prm.Load(0))
#define FLOW_H int(prm.Load(4))
#define FLOW_FLAGS flowFlags
#include "flow.hlsli"
#else
ByteAddressBuffer w8 : register(t1);
ByteAddressBuffer w16 : register(t2);
ByteAddressBuffer inb : register(t3);
ByteAddressBuffer skb : register(t4);
RWByteAddressBuffer out0 : register(u5);
RWByteAddressBuffer out1 : register(u6);
#endif
static const uint UC = uint(C), NT = uint(C) / 16u, UXC = uint(XC), LT = uint(XC) / 16u;
// Where a weight sits in the layer's pack (test_m.py pack_layer; ../layer_m64.comp): FP8 in bytes, binary16 in values
static const uint HB = 32u * uint(NH) * UC, MB = 3u * HB, EB = MB + 8u * UC * UC;
static const uint HB16 = 34u * UC, MB16 = HB16 + 256u * uint(NH), EB16 = MB16 + 64u * UC;
#define TILE(rw, base, ks, stride, noff) w8.Load((rw) + ((base) + 256u * ((ks) * (uint(stride) / 16u) + (noff))))
float4 half4_(uint2 v) { return float4(unhalf(v.x), unhalf(v.y)); }
float4 vec(uint at) { return half4_(w16.Load2(2u * cb + 2u * at)); }                       // a vector's values cb ... cb + 3
float4 vecAt(uint rw, uint at) { return half4_(w16.Load2(rw + 2u * at)); }
// Two waves a SIMD do not hide a load that each of them waits for, so the weights of a step are asked for while the step
// before computes, into the registers it is done with. AMD's compiler moves a load down to its use, but not past a
// memory barrier nor a point where paths join: HERE is both, in a branch that is never taken, which the driver cannot know.
#define HERE [branch] if (opaqueZero != 0u) { DeviceMemoryBarrier(); }
int mirror(int v, int n) { v = abs(v); return min(v, 2 * n - 2 - v); }
// 1 / sqrt(the token's sum of squares), and the normalised token in FP8
float norm(float4 x[NT])
{
    float4 s = 0.0001220703125 / 16.0;    // (four lanes of four values share the sum)
    FOR(n, NT) s = mad(x[n], x[n], s);
    return rsqrt(columnSum(s));
}
uint normed(float4 x, float r, float4 g) { return q8(x * (r * g)); }
#if KIND != 0
groupshared uint SM[16 * C];        // KIND 2: the expanded tokens; 1: the block's output as 16 merged tokens of 4C channels
#endif

[WaveSize(64)] [numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    lanes(group.xy);
    // The token of a column: the order NVIDIA's keys have, which the bias tiles follow (layer_m64.comp)
    const uint tk = (col & 1u) | ((col & 0xCu) >> 1) | ((col & 2u) << 2);
    const int W = int(prm.Load(0)), H = int(prm.Load(4)), X0 = 8 * int(group.x) - int(prm.Load(8)), Y0 = 8 * int(group.y) - int(prm.Load(12));
#ifdef M_CHAIN
    flowWait(index, X0, Y0);
#endif
    const bool whole = X0 >= 0 && Y0 >= 0 && X0 + 8 <= W && Y0 + 8 <= H;     // (the same on every lane)
    // window w: the lane's token in the block, where its (mirrored) input is, and whether it lies in the picture
#define BXR(w) (4u * ((w) & 1u) + (tk & 3u))
#define BYR(w) (4u * ((w) >> 1) + (tk >> 2))
    uint at[4]; bool inside[4];
    [branch] if (whole)
    {
        const uint l = ((tk >> 2) * uint(W) + (tk & 3u)) * UC + cb, o = uint(Y0 * W + X0) * UC;
        FOR(w, 4) { at[w] = l + o + ((w >> 1) * 4u * uint(W) + (w & 1u) * 4u) * UC; inside[w] = true; }
    }
    else FOR(w, 4)
    {
        const int tx = X0 + int(BXR(w)), ty = Y0 + int(BYR(w));
        at[w] = uint(mirror(ty, H) * W + mirror(tx, W)) * UC + cb;
        inside[w] = tx >= 0 && ty >= 0 && tx < W && ty < H;
    }
    float4 RES[4][NT];                          // the residual stream: rows are channels, columns tokens
    uint H1[4][NT];                             // the normalised tokens, the K operand of every product
    uint X8[4][NT];                             // the block's input as it is stored, one term or two
#if KIND == 2
    uint S8[4][NT];
    // ------------------------------------------------------------ patch expand: x0 = q8(E) + skip
    {
        const int W2 = W / 2, H2 = H / 2;
        const uint lt = uint(mirror((Y0 >> 1) + int(col >> 2), H2) * W2 + mirror((X0 >> 1) + int(col & 3u), W2)) * UXC + cb;
        uint low[LT];
        FOR(k, LT) low[k] = inb.Load(lt + 16u * k);
        ROLLED(s, 4)
        {
            const uint rw = RW + 256u * NT * s;
            uint we[NT][LT];
            float4 e[NT];
            FOR(n, NT) { e[n] = vecAt(2u * cb + 32u * NT * s, EB16 + 16u * n); FOR(k, LT) we[n][k] = TILE(rw, EB, k, 4 * C, n); }
            FOR(n, NT)
            {
                [unroll] for (uint k = 0u; k < LT; k += 2u) e[n] = k32(e[n], we[n][k], low[k], we[n][k + 1u], low[k + 1u]);
                SM[col * UC + 4u * (NT * s + n) + cb / 4u] = q8sat(e[n]);
            }
        }
    }
    WAVE_SYNC
    FOR(w, 4)
    {
        const uint e = ((BYR(w) >> 1) * 4u + (BXR(w) >> 1)) * UC + ((BYR(w) & 1u) * 2u + (BXR(w) & 1u)) * (UC / 4u) + cb / 4u;
        FOR(n, NT) { X8[w][n] = SM[e + 4u * n]; S8[w][n] = skb.Load(at[w] + 16u * n); }
    }
#else
    FOR(w, 4) FOR(n, NT) X8[w][n] = inb.Load(at[w] + 16u * n);
#endif
    // ------------------------------------------------------------ norm 1
    {
        float4 gain[NT], off[NT];
        FOR(n, NT) { gain[n] = vec(16u * n); off[n] = vec(UC + 16u * n); }
        FOR(w, 4)
        {
            float4 x[NT];
            FOR(n, NT)
            {
                x[n] = e4(X8[w][n]);
#if KIND == 2
                x[n] += e4(S8[w][n]);
#endif
            }
            const float r = norm(x);
            FOR(n, NT) { RES[w][n] = x[n] + off[n]; H1[w][n] = normed(x[n], r, gain[n]); }
        }
    }
    // ------------------------------------------------------------ attention, one head at a time: the queries of the four
    // windows, the values, the products with the scores
    {
        uint wq[2][NT], wv[2][NT], wo[NT][2];
        uint2 bias;
        uint rq = RW, ro = RW, rb = 32u * tk + cb;
#define ASK_Q(at, m, k) wq[m][k] = TILE(at, HB, k, 32, m);
        FOR(m0, 2) FOR(k0, NT) ASK_Q(rq, m0, k0)
        ROLLED(hd, NH / HEAD_STEPS) FOR(headStep, HEAD_STEPS)
        {
            uint Q[4][2], o[4][2];
            uint2 V[4][2];
            FOR(m, 2)
            {
                FOR(w, 4)
                {
                    float4 q = 0.0;
                    [unroll] for (uint k = 0u; k < NT; k += 2u) q = k32(q, wq[m][k], H1[w][k], wq[m][k + 1u], H1[w][k + 1u]);
                    Q[w][m] = q8(q);
                }
                FOR(j, NT) wv[m][j] = TILE(rq, HB + 32u * UC, j, 32, m);
                HERE
            }
            // V transposed: rows are the tokens (the keys), columns the head's channels
            FOR(m1, 2)
            {
                FOR(w, 4)
                {
                    float4 v = 0.0;
                    [unroll] for (uint k = 0u; k < NT; k += 2u) v = k32(v, H1[w][k], wv[m1][k], H1[w][k + 1u], wv[m1][k + 1u]);
                    V[w][m1] = h4(v);
                }
                FOR(j, NT / 2u) FOR(i, 2) wo[m1 * (NT / 2u) + j][i] = TILE(ro, 0u, i, C, m1 * (NT / 2u) + j);
                if (m1 == 0u) bias = uint2(w16.Load(rb + 2u * HB16), w16.Load(rb + (2u * HB16 + 16u)));
                HERE
            }
            // (the scores: rows are the keys (token cb / 2, the next one, and both 8 further), columns the queries, on the
            // relative position bias [query][key])
            const float4 pos = float4(unhalf(bias.x), unhalf(bias.y));
            FOR(w2, 4)
            {
                const float4 e = softmaxE(k32(pos, Q[w2][0], Q[w2][0], Q[w2][1], Q[w2][1]));
                const uint2 p = h4(e * (1.0 / columnSum(e)));
                FOR(m, 2) o[w2][m] = q8(f4(mma16(uint4(V[w2][m], 0u, 0u), uint4(p, 0u, 0u), m4(float4(0.0, 0.0, 0.0, 0.0)))));
            }
            rq += 64u * UC; ro += 32u * UC; rb += 512u;
            FOR(n, NT)
            {
                FOR(w, 4) RES[w][n] = k32(RES[w][n], wo[n][0], o[w][0], wo[n][1], o[w][1]);
                FOR(j, 2) ASK_Q(rq, (2u * n + j) / NT, (2u * n + j) % NT)
                HERE
            }
        }
    }
    // ------------------------------------------------------------ norm 2; the residual stream then scaled as the activation
    {
        float4 gain[NT], off[NT];
        FOR(n, NT) { gain[n] = vec(17u * UC + 16u * n); off[n] = vec(18u * UC + 16u * n); }
        FOR(w, 4)
        {
            const float r = norm(RES[w]);
            FOR(n, NT) { H1[w][n] = normed(RES[w][n], r, gain[n]); RES[w][n] = ACT_SCALE * RES[w][n] + ACT_SCALE * off[n]; }
        }
    }
    // ------------------------------------------------------------ the MLP, 32 hidden channels at a time: into them for the four
    // windows, then out of them
    {
        uint w1[2][NT], w2[NT][2];
        uint2 b16[2];
        uint rw = RW, rb = 2u * cb;
#define ASK_1(at, m, k) w1[m][k] = TILE(at, MB, k, 32, m);
#define ASK_B(at) FOR(i, 2) b16[i] = w16.Load2((at) + (2u * MB16 + 32u * i));
        ASK_B(rb)
        FOR(m0, 2) FOR(k0, NT) ASK_1(rw, m0, k0)
        ROLLED(c, C / 8 / MLP_STEPS) FOR(step, MLP_STEPS)
        {
            uint g[4][2];
            FOR(m, 2)
            {
                const float4 b = half4_(b16[m]);
                FOR(w, 4)
                {
                    float4 h = b;
                    [unroll] for (uint k = 0u; k < NT; k += 2u) h = k32(h, w1[m][k], H1[w][k], w1[m][k + 1u], H1[w][k + 1u]);
                    g[w][m] = q8(act2(h));
                }
                FOR(j, NT / 2u) FOR(i, 2) w2[m * (NT / 2u) + j][i] = TILE(rw, MB + 32u * UC, i, C, m * (NT / 2u) + j);
                HERE
            }
            rw += 64u * UC; rb += 1024u;
            ASK_B(rb)
            FOR(n, NT)
            {
                FOR(w, 4) RES[w][n] = k32(RES[w][n], w2[n][0], g[w][0], w2[n][1], g[w][1]);
                FOR(j, 2) ASK_1(rw, (2u * n + j) / NT, (2u * n + j) % NT)
                HERE
            }
        }
    }
    // ------------------------------------------------------------ the block output, FP8
    FOR(w, 4)
    {
        uint y[NT];
        FOR(n, NT) y[n] = q8sat(RES[w][n] * (1.0 / ACT_SCALE));
        [branch] if (whole) { FOR(n, NT) out0.Store(at[w] + 16u * n, y[n]); }     // (a token in the picture is not mirrored)
        else
        {
            FOR(n, NT) y[n] = pinned(y[n]);
            if (inside[w]) FOR(n, NT) out0.Store(at[w] + 16u * n, y[n]);
        }
#if KIND == 1
        const uint g = ((BYR(w) >> 1) * 4u + (BXR(w) >> 1)) * UC + ((BYR(w) & 1u) * 2u + (BXR(w) & 1u)) * (UC / 4u) + cb / 4u;
        FOR(n, NT) SM[g + 4u * n] = y[n];
#endif
    }
#if KIND == 1
    // ------------------------------------------------------------ patch merge: 2x2 tokens (4C) -> XC, half resolution
    WAVE_SYNC
    {
        const int W2 = W / 2, H2 = H / 2, ym = (Y0 >> 1) + int(col >> 2), xm = (X0 >> 1) + int(col & 3u);
        float4 y[LT];
        FOR(u, LT) y[u] = vec(EB16 + 16u * u);
        ROLLED(q, C / 16)            // four of the group's channel tiles at a time
        {
            const uint rw = RW + 1024u * LT * q, sm = col * UC + cb / 4u + 16u * q;
            uint wm[LT][4], g[4];
            FOR(k, 4) { g[k] = SM[sm + 4u * k]; FOR(u, LT) wm[u][k] = TILE(rw, EB, k, XC, u); }
            FOR(u, LT) y[u] = k32(k32(y[u], wm[u][0], g[0], wm[u][1], g[1]), wm[u][2], g[2], wm[u][3], g[3]);
        }
        const uint o = uint(ym * W2 + xm) * UXC + cb;
        uint z[LT];
        FOR(u, LT) z[u] = q8(clamp(y[u], -6.2831855, 6.2831855));     // NVIDIA's encoders clamp the merged tokens
        [branch] if (whole) { FOR(u, LT) out1.Store(o + 16u * u, z[u]); }
        else
        {
            FOR(u, LT) z[u] = pinned(z[u]);
            if (ym >= 0 && ym < H2 && xm >= 0 && xm < W2) FOR(u, LT) out1.Store(o + 16u * u, z[u]);
        }
    }
#endif
#ifdef M_CHAIN
    flowSignal(index, group.xy);
#endif
}
