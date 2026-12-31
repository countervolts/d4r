// Preset M's and L's network on AMD's D3D12 driver with one 64-lane wave per block of 8x8 tokens (four 4x4 windows):
// ../layer_m64.comp with M_FAST (f32 sums, no binary16 rounding between the products). See there for the algorithm and
// w64.hlsli for the matrices. KIND 0 plain, 1 encoder with the 2x2 patch merge, 2 decoder with the patch expand and skip,
// 3 and 4 preset L's stages before and behind that network (layer_x64.hlsl); bindings, parameter block and weights: layer_m.hlsl.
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
#if KIND > 4
#error layer_m64.hlsl: KIND 0 - 4
#endif
#define MERGE (KIND == 1 || KIND == 3)
#define EXPAND (KIND == 2 || KIND == 4)
#if KIND == 3
// the input stage's registers 0 - 13 and its features (gather64); its weights, tokens and main are preset M's and go unused
#define STAGE 0
#define w8 featureW8
#define w32 featureW32
#define NT featureNT
#define SM featureSM
#define main featureMain
#include "front_m64.hlsl"
#undef w8
#undef w32
#undef NT
#undef SM
#undef main
#else
#include "w64.hlsli"
#endif
#if KIND == 3
ByteAddressBuffer prm : register(t14);
ByteAddressBuffer w8 : register(t15);
ByteAddressBuffer w32 : register(t16);
RWByteAddressBuffer out0 : register(u19);
RWByteAddressBuffer out1 : register(u20);
#else
ByteAddressBuffer prm : register(t0);
#ifdef M_CHAIN   // no barrier between the layers (flow.hlsli); its words follow the tensor offsets
ByteAddressBuffer w8 : register(t1);
ByteAddressBuffer w32 : register(t2);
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
ByteAddressBuffer w32 : register(t2);
ByteAddressBuffer inb : register(t3);
ByteAddressBuffer skb : register(t4);
RWByteAddressBuffer out0 : register(u5);
RWByteAddressBuffer out1 : register(u6);
#endif
#endif
#if KIND == 4
struct HeadParams { int2 size; int tokW; uint reset; float2 rndOffs, rnd2hi, hiSize, histOffs; float sigma, rho; float2 renderInv; };
ByteAddressBuffer headParams : register(t7);
RWTexture2D<float4> featOut : register(u8);
RWTexture2D<float4> gateOut : register(u9);
RWTexture2D<float4> mixOut : register(u10);
#include "head_m64.hlsli"
#endif
#define HOLD_IN out0
static const uint UC = uint(C), NT = uint(C) / 16u, UXC = uint(XC), LT = uint(XC) / 16u;
// Where a weight sits in the layer's pack (test_m.py pack_layer; ../layer_m64.comp): FP8 in bytes, binary16 in values
static const uint HB = 32u * uint(NH) * UC, MB = 3u * HB, EB = MB + 8u * UC * UC;
static const uint HB16 = 34u * UC, MB16 = HB16 + 256u * uint(NH), EB16 = MB16 + 64u * UC;
static const uint FB = EB + 4u * UC * UXC, FB16 = EB16 + 16u * UXC;     // the embedding's two matrices, and their biases
#define TILE(rw, base, ks, stride, noff) w8.Load((rw) + ((base) + 256u * ((ks) * (uint(stride) / 16u) + (noff))))
float4 vec(uint at) { return asfloat(w32.Load4(4u * cb + 4u * at)); }                 // a vector's values cb ... cb + 3
float4 vecAt(uint rw, uint at) { return asfloat(w32.Load4(rw + 4u * at)); }
#if C == 128            // a norm's, in binary16: in f32 they would take registers that a SIMD's third wave needs (min: or the driver converts them again for each window)
float4 normVec(uint at) { const uint2 v = w32.Load2(2u * cb + 2u * at); return min(float4(unhalf(v.x), unhalf(v.y)), 1e4); }
#define HOLD_NORM
#else                   // (held: or the wave waits for one after the other)
#define normVec vec
#define HOLD_NORM HOLD(FOR(i, NT) keep ^= asuint(gain[i].x) ^ asuint(off[i].x);)
#endif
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
#if KIND == 3
groupshared uint FE[64 * 5];        // the pixels' features, without those that are always zero (gather64)
#elif KIND == 4
groupshared uint HO[64 * C / 2];    // the block's output in binary16 pairs, a row of the block after the other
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
#if KIND == 3
    // ------------------------------------------------------------ the features of the block's pixels, one a lane, and their
    // embedding: 32 values, 32 hidden ones that are not negative, the block's input
    float4 X32[4][NT];
    {
        p = params.Load<InputParams>(0u);
        uint o[5];
        gather64(8 * int2(group.xy) - p.shift + int2(lane & 7u, lane >> 3), o);
        FOR(i, 5) FE[lane * 5u + i] = o[i];
    }
    WAVE_SYNC
    {
        uint e1[2][2], e2[NT][2];
        float4 b1[2], b2[NT];
        FOR(m, 2) { b1[m] = vecAt(4u * cb, FB16 + 16u * m); FOR(k, 2) e1[m][k] = TILE(RW, FB, k, 32, m); }
        FOR(n, NT) { b2[n] = vecAt(4u * cb, FB16 + 512u + 16u * n); FOR(k, 2) e2[n][k] = TILE(RW, FB + 1024u, k, C, n); }
        const uint q = cb >> 2;
        FOR(w, 4)
        {
            // the slots 8 - 31 are two values and two zeros in turn
            const uint f = (BYR(w) * 8u + BXR(w)) * 5u, u = FE[f + min(q, 2u)], v = FE[f + 3u + (q >> 1)];
            const uint lo = q < 2u ? u : q == 2u ? u & 0xffffu : u >> 16, hi = (q & 1u) != 0u ? v >> 16 : v & 0xffffu;
            uint h[2];
            FOR(m, 2) h[m] = q8sat(max(k32(b1[m], e1[m][0], lo, e1[m][1], hi), 0.0));
            FOR(n, NT) X32[w][n] = k32(b2[n], e2[n][0], h[0], e2[n][1], h[1]);
        }
    }
#else
    uint X8[4][NT];                             // the block's input as it is stored, one term or two
#endif
#if EXPAND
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
            FOR(n, NT) { e[n] = vecAt(4u * cb + 64u * NT * s, EB16 + 16u * n); FOR(k, LT) we[n][k] = TILE(rw, EB, k, 4 * C, n); }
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
#elif KIND != 3
    FOR(w, 4) FOR(n, NT) X8[w][n] = inb.Load(at[w] + 16u * n);
#endif
    // ------------------------------------------------------------ norm 1
    {
        float4 gain[NT], off[NT];
        FOR(n, NT) { gain[n] = normVec(16u * n); off[n] = normVec(UC + 16u * n); }
        HOLD_NORM
        FOR(w, 4)
        {
            float4 x[NT];
            FOR(n, NT)
            {
#if KIND == 3
                x[n] = X32[w][n];
#else
                x[n] = e4(X8[w][n]);
#endif
#if EXPAND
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
        float4 pos;
        uint rq = RW, ro = RW, rb = 64u * tk + 2u * cb;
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
                HOLD(FOR(i, NT) keep ^= wv[m][i];)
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
                if (m1 == 0u) pos = asfloat(uint4(w32.Load2(rb + 4u * HB16), w32.Load2(rb + (4u * HB16 + 32u))));
                HOLD(FOR(j, NT / 2u) FOR(i, 2) keep ^= wo[m1 * (NT / 2u) + j][i]; if (m1 == 0u) keep ^= asuint(pos.x) ^ asuint(pos.z);)
            }
            // (the scores: rows are the keys (token cb / 2, the next one, and both 8 further), columns the queries, on the
            // relative position bias [query][key])
            FOR(w2, 4)
            {
                const float4 e = softmaxE(k32(pos, Q[w2][0], Q[w2][0], Q[w2][1], Q[w2][1]));
                const uint2 p = h4(e * (1.0 / columnSum(e)));
                FOR(m, 2) o[w2][m] = q8(f4(mma16(uint4(V[w2][m], 0u, 0u), uint4(p, 0u, 0u), m4(float4(0.0, 0.0, 0.0, 0.0)))));
            }
            rq += 64u * UC; ro += 32u * UC; rb += 1024u;
            FOR(n, NT)
            {
                FOR(w, 4) RES[w][n] = k32(RES[w][n], wo[n][0], o[w][0], wo[n][1], o[w][1]);
                FOR(j, 2) ASK_Q(rq, (2u * n + j) / NT, (2u * n + j) % NT)
                HOLD(FOR(i, 2) keep ^= wq[(2u * n + i) / NT][(2u * n + i) % NT];)
            }
        }
    }
    // ------------------------------------------------------------ norm 2, and the bias of what the MLP adds to
    {
        float4 gain[NT], off[NT];
        FOR(n, NT) { gain[n] = normVec(17u * UC + 16u * n); off[n] = normVec(18u * UC + 16u * n); }
        HOLD_NORM
        FOR(w, 4)
        {
            const float r = norm(RES[w]);
            FOR(n, NT) { H1[w][n] = normed(RES[w][n], r, gain[n]); RES[w][n] += off[n]; }
        }
    }
    // ------------------------------------------------------------ the MLP, 32 hidden channels at a time: into them for the four
    // windows, then out of them
    {
        uint w1[2][NT], w2[NT][2];
        float4 b32[2];
        uint rw = RW, rb = 4u * cb;
#define ASK_1(at, m, k) w1[m][k] = TILE(at, MB, k, 32, m);
#define ASK_B(at) FOR(i, 2) b32[i] = asfloat(w32.Load4((at) + (4u * MB16 + 64u * i)));
        ASK_B(rb)
        FOR(m0, 2) FOR(k0, NT) ASK_1(rw, m0, k0)
        ROLLED(c, C / 8 / MLP_STEPS) FOR(step, MLP_STEPS)
        {
            uint g[4][2];
            FOR(m, 2)
            {
                const float4 b = b32[m];
                FOR(w, 4)
                {
                    float4 h = b;
                    [unroll] for (uint k = 0u; k < NT; k += 2u) h = k32(h, w1[m][k], H1[w][k], w1[m][k + 1u], H1[w][k + 1u]);
                    g[w][m] = q8(act2(h));
                }
                FOR(j, NT / 2u) FOR(i, 2) w2[m * (NT / 2u) + j][i] = TILE(rw, MB + 32u * UC, i, C, m * (NT / 2u) + j);
                HOLD(FOR(j, NT / 2u) FOR(i, 2) keep ^= w2[m * (NT / 2u) + j][i];)
            }
            rw += 64u * UC; rb += 2048u;
            ASK_B(rb)
            HOLD(FOR(i, 2) keep ^= asuint(b32[i].x);)
            FOR(n, NT)
            {
                FOR(w, 4) RES[w][n] = k32(RES[w][n], w2[n][0], g[w][0], w2[n][1], g[w][1]);
                FOR(j, 2) ASK_1(rw, (2u * n + j) / NT, (2u * n + j) % NT)
                HOLD(FOR(i, 2) keep ^= w1[(2u * n + i) / NT][(2u * n + i) % NT];)
            }
        }
    }
#if KIND == 4
    // ------------------------------------------------------------ the reconstruction's inputs, a pixel a lane
    FOR(w, 4) FOR(n, NT)
    {
        const uint2 v = h4(RES[w][n]);
        const uint o = (BYR(w) * 8u + BXR(w)) * (UC / 2u) + 8u * n + (cb >> 1);
        HO[o] = v.x; HO[o + 1u] = v.y;
    }
    WAVE_SYNC
    {
        const HeadParams d = headParams.Load<HeadParams>(0u);
        const int2 pix = int2(X0, Y0) + int2(lane & 7u, lane >> 3);
        const float K = 1.442695;
#define HEAD(c) f16tof32(HO[lane * (UC / 2u) + (c) / 2u] >> (16u * ((c) & 1u)))
        // (../l_head.glsl: gates 0, 1, 12, mix 13, 16, 17, covariance 20, 21, 24, feature 4, 5, 8, 9)
        const float3 gates = r16(1.0 / (exp2(float4(HEAD(0u), HEAD(1u), HEAD(12u), 0.0) * -K) + 1.0)).xyz, m = float3(HEAD(13u), HEAD(16u), HEAD(17u));
        const float3 ex = exp2((m - max(max(m.x, m.y), m.z)) * K);
        const float2 mix2 = ex.xy * (1.0 / (ex.x + ex.y + ex.z)), dev = rsqrt(exp2(float2(HEAD(20u), HEAD(21u)) * -K) + 1.0);
        const float rho01 = 1.0 / (exp2(HEAD(24u) * (d.rho * -2.0 * K)) + 1.0);
        const float4 feature = mad(1.0 / (exp2(float4(HEAD(4u), HEAD(5u), HEAD(8u), HEAD(9u)) * (2.0 * K)) + 1.0), -2.0, 1.0);
        [branch] if (pix.x >= 0 && pix.y >= 0 && pix.x < d.size.x && pix.y < d.size.y)
        {
            STORE_HEAD(pix, gates, mix2, dev, rho01)
            featOut[pix] = SNORM8(feature);
        }
    }
#else
    // ------------------------------------------------------------ the block output, FP8
    FOR(w, 4)
    {
        uint y[NT];
        FOR(n, NT) y[n] = q8sat(RES[w][n]);
        [branch] if (whole) { FOR(n, NT) out0.Store(at[w] + 16u * n, y[n]); }     // (a token in the picture is not mirrored)
        else
        {
            FOR(n, NT) y[n] = pinned(y[n]);
            if (inside[w]) FOR(n, NT) out0.Store(at[w] + 16u * n, y[n]);
        }
#if MERGE
        const uint g = ((BYR(w) >> 1) * 4u + (BXR(w) >> 1)) * UC + ((BYR(w) & 1u) * 2u + (BXR(w) & 1u)) * (UC / 4u) + cb / 4u;
        FOR(n, NT) SM[g + 4u * n] = y[n];
#endif
    }
#endif
#if MERGE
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
        FOR(u, LT) z[u] = q8(clamp(y[u], -6.28125, 6.28125));     // encoders clamp the merged tokens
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
