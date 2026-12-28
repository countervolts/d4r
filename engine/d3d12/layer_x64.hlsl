// layer_m64.hlsl with every rounding that NVIDIA's code has: preset M's and L's network with one 64-lane wave per block of 8x8 tokens
// (four 4x4 windows), the same bits as NVIDIA's. See there for the algorithm and w64.hlsli for the arithmetic. KIND 0 plain,
// 1 encoder with the 2x2 patch merge, 2 decoder with the patch expand and skip; 3 and 4 are preset L's stages before and behind
// that network, blocks of 8x8 pixels: 3 an encoder of the pixels' features (front_x64.hlsl's) after an embedding, 4 a decoder
// with the reconstruction's inputs of a pixel in place of its output. Bindings, parameter block and weights: layer_m.hlsl.
#define ROUNDED 1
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
#define MLP_STEPS 1
#endif
#ifndef HEAD_STEPS
#define HEAD_STEPS 1
#endif
#ifndef BLOCK_H
#define BLOCK_H 8            // rows of tokens in a wave's block: 8 (four windows), or 4 (two) for twice as many waves of half the length
#endif
#if KIND > 4 || (BLOCK_H != 8 && KIND != 0)
#error layer_x64.hlsl: KIND 0 - 4, two windows a wave only without a merge or an expansion
#endif
#define MERGE (KIND == 1 || KIND == 3)
#define EXPAND (KIND == 2 || KIND == 4)
#define WN (uint(BLOCK_H) / 2u)
#if KIND == 3
// the input stage's registers 0 - 13 and its gather(); its weights, tokens and main are preset M's and go unused
#define STAGE 0
#define w8 featureW8
#define w16 featureW16
#define SM featureSM
#define main featureMain
#include "front_x64.hlsl"
#undef w8
#undef w16
#undef SM
#undef main
#else
#include "w64.hlsli"
#endif
#if KIND == 3
ByteAddressBuffer prm : register(t14);
ByteAddressBuffer w8 : register(t15);
ByteAddressBuffer w16 : register(t16);
RWByteAddressBuffer out0 : register(u19);
RWByteAddressBuffer out1 : register(u20);
#else
ByteAddressBuffer prm : register(t0);
#ifdef M_CHAIN   // no barrier between the layers (flow.hlsli); its words follow the tensor offsets
ByteAddressBuffer w8 : register(t1);
ByteAddressBuffer w16 : register(t2);
globallycoherent RWByteAddressBuffer inb : register(u3);
globallycoherent RWByteAddressBuffer skb : register(u4);
globallycoherent RWByteAddressBuffer out0 : register(u5);
globallycoherent RWByteAddressBuffer out1 : register(u6);
globallycoherent RWByteAddressBuffer flowFlags : register(u7);
#define FLOW_WORD(i) prm.Load(304u + 4u * (i))
#define FLOW_W int(prm.Load(0))
#define FLOW_H int(prm.Load(4))
#define FLOW_FLAGS flowFlags
#define FLOW_ROWS BLOCK_H
#include "flow.hlsli"
#else
ByteAddressBuffer w8 : register(t1);
ByteAddressBuffer w16 : register(t2);
ByteAddressBuffer inb : register(t3);
ByteAddressBuffer skb : register(t4);
RWByteAddressBuffer out0 : register(u5);
RWByteAddressBuffer out1 : register(u6);
#endif
#endif
#if KIND == 4
#include "exact_m.hlsli"
struct HeadParams { int2 size; int tokW; uint reset; float2 rndOffs, rnd2hi, hiSize, histOffs; float sigma, rho; float2 renderInv; };
ByteAddressBuffer headParams : register(t7);
RWTexture2D<float4> featOut : register(u8);     // rgba8 snorm
RWTexture2D<float4> gateOut : register(u9);     // rgba8
RWTexture2D<float4> mixOut : register(u10);     // rgba8
RWTexture2D<float4> covOut : register(u11);     // rgba16f
#endif
#define HOLD_IN out0
static const uint UC = uint(C), NT = uint(C) / 16u, UXC = uint(XC), LT = uint(XC) / 16u;
// Where a weight sits in the layer's pack (test_m.py pack_layer; ../layer_m64.comp): FP8 in bytes, binary16 in values
static const uint HB = 32u * uint(NH) * UC, MB = 3u * HB, EB = MB + 8u * UC * UC;
static const uint HB16 = 34u * UC, MB16 = HB16 + 256u * uint(NH), EB16 = MB16 + 64u * UC;
static const uint FB = EB + 4u * UC * UXC, FB16 = EB16 + 16u * UXC;     // the embedding's two matrices, and their biases
#define TILE(rw, base, ks, stride, noff) w8.Load((rw) + ((base) + 256u * ((ks) * (uint(stride) / 16u) + (noff))))
float4 half4_(uint2 v) { return float4(unhalf(v.x), unhalf(v.y)); }
float4 vec(uint at) { return min(half4_(w16.Load2(2u * cb + 2u * at)), 1e4); }        // a vector's values cb ... cb + 3 (min: or the driver converts them again for each window)
float4 vecAt(uint rw, uint at) { return half4_(w16.Load2(rw + 2u * at)); }
uint2 raw(uint at) { return w16.Load2(2u * cb + 2u * at); }                             // the values as they are stored
// (a k32 step as NVIDIA's code has it: two k16 products on the f32 sum, then one binary16 rounding. The last step of a sum
// that is converted to binary16 anyway goes without)
int mirror(int v, int n) { v = abs(v); return min(v, 2 * n - 2 - v); }
// 1 / sqrt(the token's sum of squares) in both halves of a word, for every window: the sum in NVIDIA's order, per lane the tiles
// of each parity, the two parities, then the channels c + 4 (lane ^ 32), c + 8 (lane ^ 16) and the two sums. FP8: x holds FP8
// values, whose squares binary16 holds, so that fusing one with the sum changes nothing
void norms(uint2 x[WN][NT], bool fp8, out uint r[WN])
{
    uint2 s[WN];
    uint v[WN];
    FOR(w0, WN)
    {
        uint2 p[NT / 2u];           // two tiles a value, two channels each
        FOR(i, NT / 2u)
        {
            const uint2 a = uint2(x[w0][2u * i].x, x[w0][2u * i + 1u].x), b = uint2(x[w0][2u * i].y, x[w0][2u * i + 1u].y);
            if (fp8) p[i] = add16(mul16(a, a), mulr16(b, b)); else p[i] = add16(mulr16(a, a), mulr16(b, b));
        }
#if C == 128
        s[w0] = add16(add16(p[0], p[1]), add16(p[2], p[3]));
#else
        s[w0] = p[0];
        [unroll] for (uint j = 1u; j < NT / 2u; ++j) s[w0] = add16(s[w0], p[j]);
#endif
    }
    FOR(w1, WN) v[w1] = add16(uint2(s[w1].x, 0u), uint2(s[w1].y, 0u)).x;
    FOR(w2, WN) v[w2] = add16(uint2(v[w2], 0u), uint2(exchange(v[w2], 32u), 0u)).x;
    FOR(w3, WN) v[w3] = add16(uint2(v[w3], 0u), uint2(exchange(v[w3], 16u), 0u)).x;
    FOR(w4, WN) v[w4] = add16(add16(uint2(v[w4], 0u), uint2(v[w4] >> 16, 0u)), uint2(0x0800u, 0u)).x;
    FOR(w5, WN) r[w5] = f32tof16(r16(rsqrt(f16tof32(v[w5])))) * 0x10001u;
}
uint normed(uint2 x, uint r, uint2 g) { return q8(f32(mul16(x, mulr16(g, uint2(r, r))))); }
#if KIND != 0
groupshared uint SM[16 * C];        // KIND 2: the expanded tokens; 1: the block's output as 16 merged tokens of 4C channels
#endif
#if KIND == 3
groupshared uint FE[64 * 5];        // the pixels' features, without those that are always zero (gather)
#elif KIND == 4
groupshared uint HO[64 * C / 2];    // the block's output in binary16 pairs, a row of the block after the other
// NVIDIA's f32 activations of the head (../l_head.glsl): a sigmoid rounded to binary16; a tanh, a polynomial below 0.6
float4 sigmoid(float4 v) { return f32(h4(1.0 / (exp2(v * -1.442695) + 1.0))); }
float4 tanhL(float4 t)
{
    const float4 m = abs(t), s = MUL(t, t);
    const float4 big = select(m >= 9.0109138, 1.0, mad(1.0 / (exp2(m * 2.88539) + 1.0), -2.0, 1.0));
    const float4 near = mad(mad(mad(mad(mad(0.01573968306183815, s, -0.05230396240949631), s, 0.13315297663211823), s, -0.33332768082618713), s, 0.0), t, t);
    return select(m >= 0.6, select(t < 0.0, -big, big), near);
}
// values as 8-bit images keep them, rounded half away from zero
float3 unorm8(float3 v) { return floor(ADD(MUL(saturate(v), 255.0), 0.5)) * (1.0 / 255.0); }
float4 snorm8(float4 v) { return sign(v) * floor(ADD(MUL(min(abs(v), 1.0), 127.0), 0.5)) * (1.0 / 127.0); }
#endif

[WaveSize(64)] [numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    lanes(group.xy);
    // The token of a column: the order NVIDIA's keys have, which the bias tiles follow (layer_m64.comp)
    const uint tk = (col & 1u) | ((col & 0xCu) >> 1) | ((col & 2u) << 2);
    const int W = int(prm.Load(0)), H = int(prm.Load(4)), X0 = 8 * int(group.x) - int(prm.Load(8)), Y0 = BLOCK_H * int(group.y) - int(prm.Load(12));
#ifdef M_CHAIN
    flowWait(index, X0, Y0);
#endif
    const bool whole = X0 >= 0 && Y0 >= 0 && X0 + 8 <= W && Y0 + BLOCK_H <= H;     // (the same on every lane)
    // window w: the lane's token in the block, where its (mirrored) input is, and whether it lies in the picture. The windows go
    // through every step together: one after the other, a wave would wait for each of its own results
#define BXR(w) (4u * ((w) & 1u) + (tk & 3u))
#define BYR(w) (4u * ((w) >> 1) + (tk >> 2))
    uint at[WN]; bool inside[WN];
    [branch] if (whole)
    {
        const uint l = ((tk >> 2) * uint(W) + (tk & 3u)) * UC + cb, o = uint(Y0 * W + X0) * UC;
        FOR(w, WN) { at[w] = l + o + ((w >> 1) * 4u * uint(W) + (w & 1u) * 4u) * UC; inside[w] = true; }
    }
    else FOR(w, WN)
    {
        const int tx = X0 + int(BXR(w)), ty = Y0 + int(BYR(w));
        at[w] = uint(mirror(ty, H) * W + mirror(tx, W)) * UC + cb;
        inside[w] = tx >= 0 && ty >= 0 && tx < W && ty < H;
    }
    // the residual stream: rows are channels, columns tokens. A sum's rounding waits for the step that takes it, or
    // the driver copies the four values of a matrix out of its registers and back at every turn of the loops
    float4 RES[WN][NT];
    uint H1[WN][NT];                            // the normalised tokens, the K operand of every product
#if KIND == 3
    // ------------------------------------------------------------ the features of the block's pixels, one a lane, and their
    // embedding: 32 values, 32 hidden ones that are not negative, the block's input
    uint2 X16[WN][NT];
    {
        p = params.Load<InputParams>(0u);
        const uint px = lane & 7u, py = lane >> 3;
        uint o[5];
        gather(8 * int2(group.xy) - p.shift + int2(px, py), py, o);
        FOR(i, 5) FE[lane * 5u + i] = o[i];
    }
    WAVE_SYNC
    {
        uint e1[2][2], e2[NT][2];
        float4 b1[2], b2[NT];
        FOR(m, 2) { b1[m] = vecAt(2u * cb, FB16 + 16u * m); FOR(k, 2) e1[m][k] = TILE(RW, FB, k, 32, m); }
        FOR(n, NT) { b2[n] = vecAt(2u * cb, FB16 + 512u + 16u * n); FOR(k, 2) e2[n][k] = TILE(RW, FB + 1024u, k, C, n); }
        const uint q = cb >> 2;
        FOR(w, WN)
        {
            // the slots 8 - 31 are two values and two zeros in turn
            const uint f = (BYR(w) * 8u + BXR(w)) * 5u, u = FE[f + min(q, 2u)], v = FE[f + 3u + (q >> 1)];
            const uint lo = q < 2u ? u : q == 2u ? u & 0xffffu : u >> 16, hi = (q & 1u) != 0u ? v >> 16 : v & 0xffffu;
            uint h[2];
            FOR(m, 2) h[m] = q8sat(max(r16(k32(b1[m], e1[m][0], lo, e1[m][1], hi)), 0.0));
            FOR(n, NT) X16[w][n] = h4(k32(b2[n], e2[n][0], h[0], e2[n][1], h[1]));
        }
    }
#else
    uint X8[WN][NT];                            // the block's input as it is stored, one term or two
#endif
#if EXPAND
    uint S8[WN][NT];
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
            [unroll] for (uint k = 0u; k < LT; k += 2u)
            {
                FOR(n0, NT) e[n0] = mma(we[n0][k], low[k], e[n0]);
                FOR(n1, NT) e[n1] = mma(we[n1][k + 1u], low[k + 1u], e[n1]);
                FOR(n2, NT) e[n2] = r16(e[n2]);
            }
            FOR(n, NT) SM[col * UC + 4u * (NT * s + n) + cb / 4u] = q8sat(e[n]);
        }
    }
    WAVE_SYNC
    FOR(w, WN)
    {
        const uint e = ((BYR(w) >> 1) * 4u + (BXR(w) >> 1)) * UC + ((BYR(w) & 1u) * 2u + (BXR(w) & 1u)) * (UC / 4u) + cb / 4u;
        FOR(n, NT) { X8[w][n] = SM[e + 4u * n]; S8[w][n] = skb.Load(at[w] + 16u * n); }
    }
#elif KIND != 3
    FOR(w, WN) FOR(n, NT) X8[w][n] = inb.Load(at[w] + 16u * n);
#endif
    // ------------------------------------------------------------ norm 1
    {
        uint2 gain[NT], off[NT];
        FOR(n, NT) { gain[n] = raw(16u * n); off[n] = raw(UC + 16u * n); }
        uint2 x[WN][NT];
        uint r[WN];
#if EXPAND
        FOR(w, WN) FOR(n, NT) x[w][n] = h4(e4(X8[w][n]) + e4(S8[w][n]));
#elif KIND == 3
        FOR(w, WN) FOR(n, NT) x[w][n] = X16[w][n];
#else
        FOR(w, WN) FOR(n, NT) x[w][n] = pack16(e4(X8[w][n]));
#endif
        norms(x, KIND < 2, r);
        FOR(w1, WN) FOR(n, NT) { RES[w1][n] = sum32(x[w1][n], off[n]); H1[w1][n] = normed(x[w1][n], r[w1], gain[n]); }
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
            uint Q[WN][2], o[WN][2];
            uint2 V[WN][2];
            FOR(m, 2)
            {
                float4 q[WN];
                FOR(w, WN) q[w] = 0.0;
                [unroll] for (uint k = 0u; k < NT; k += 2u)
                {
                    FOR(w0, WN) q[w0] = mma(wq[m][k], H1[w0][k], q[w0]);
                    FOR(w1, WN) q[w1] = mma(wq[m][k + 1u], H1[w1][k + 1u], q[w1]);
                    FOR(w2, WN) q[w2] = r16(q[w2]);
                }
                FOR(w3, WN) Q[w3][m] = q8(q[w3]);
                FOR(j, NT) wv[m][j] = TILE(rq, HB + 32u * UC, j, 32, m);
                HOLD(FOR(i, NT) keep ^= wv[m][i];)
            }
            // V transposed: rows are the tokens (the keys), columns the head's channels
            FOR(m1, 2)
            {
                float4 v[WN];
                FOR(w, WN) v[w] = 0.0;
                [unroll] for (uint k = 0u; k < NT; k += 2u)
                {
                    if (k > 0u) FOR(w0, WN) v[w0] = r16(v[w0]);
                    FOR(w1, WN) v[w1] = mma(H1[w1][k], wv[m1][k], v[w1]);
                    FOR(w2, WN) v[w2] = mma(H1[w2][k + 1u], wv[m1][k + 1u], v[w2]);
                }
                FOR(w3, WN) V[w3][m1] = h4(v[w3]);
                FOR(j, NT / 2u) FOR(i, 2) wo[m1 * (NT / 2u) + j][i] = TILE(ro, 0u, i, C, m1 * (NT / 2u) + j);
                if (m1 == 0u) bias = uint2(w16.Load(rb + 2u * HB16), w16.Load(rb + (2u * HB16 + 16u)));
                HOLD(FOR(j, NT / 2u) FOR(i, 2) keep ^= wo[m1 * (NT / 2u) + j][i]; if (m1 == 0u) keep ^= bias.x ^ bias.y;)
            }
            // (the scores: rows are the keys (token cb / 2, the next one, and both 8 further), columns the queries, on the
            // relative position bias [query][key])
            const float4 pos = float4(unhalf(bias.x), unhalf(bias.y));
            float4 score[WN];
            uint2 p[WN];
            FOR(w0, WN) score[w0] = mma(Q[w0][0], Q[w0][0], pos);
            FOR(w1, WN) score[w1] = mma(Q[w1][1], Q[w1][1], score[w1]);
            uint2 e[WN];
            float rc[WN];
            FOR(w2, WN) e[w2] = softmax16(h4(score[w2]));
            columnSums16(e, rc);
            FOR(w3, WN) p[w3] = mul16(e[w3], TWICE(f32tof16(r16(1.0 / rc[w3]))));
            FOR(m2, 2)
            {
                float4 y[WN];
                FOR(w4, WN) y[w4] = f4(mma16(uint4(V[w4][m2], 0u, 0u), uint4(p[w4], 0u, 0u), m4(float4(0.0, 0.0, 0.0, 0.0))));
                FOR(w5, WN) o[w5][m2] = q8(r16(y[w5]));
            }
            rq += 64u * UC; ro += 32u * UC; rb += 512u;
            FOR(n, NT)
            {
                FOR(w6, WN) RES[w6][n] = mma(wo[n][0], o[w6][0], r16(RES[w6][n]));
                FOR(w7, WN) RES[w7][n] = mma(wo[n][1], o[w7][1], RES[w7][n]);
                FOR(j, 2) ASK_Q(rq, (2u * n + j) / NT, (2u * n + j) % NT)
                HOLD(FOR(i, 2) keep ^= wq[(2u * n + i) / NT][(2u * n + i) % NT];)
            }
        }
    }
    // ------------------------------------------------------------ norm 2; the residual stream then scaled as the activation
    {
        uint2 gain[NT], off[NT];
        FOR(n, NT) { gain[n] = raw(17u * UC + 16u * n); off[n] = raw(18u * UC + 16u * n); }
        uint2 x[WN][NT];
        uint r[WN];
        FOR(w, WN) FOR(n, NT) x[w][n] = h4(RES[w][n]);
        norms(x, false, r);
        FOR(w1, WN) FOR(n, NT) { H1[w1][n] = normed(x[w1][n], r[w1], gain[n]); RES[w1][n] = sum32(x[w1][n], off[n]); }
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
            uint g[WN][2];
            FOR(m, 2)
            {
                const float4 b = half4_(b16[m]);
                float4 h[WN];
                FOR(w, WN) h[w] = b;
                [unroll] for (uint k = 0u; k < NT; k += 2u)
                {
                    if (k > 0u) FOR(w0, WN) h[w0] = r16(h[w0]);
                    FOR(w1_, WN) h[w1_] = mma(w1[m][k], H1[w1_][k], h[w1_]);
                    FOR(w2_, WN) h[w2_] = mma(w1[m][k + 1u], H1[w2_][k + 1u], h[w2_]);
                }
                uint a8[WN];
                activations(h, a8);
                FOR(w3, WN) g[w3][m] = a8[w3];
                FOR(j, NT / 2u) FOR(i, 2) w2[m * (NT / 2u) + j][i] = TILE(rw, MB + 32u * UC, i, C, m * (NT / 2u) + j);
                HOLD(FOR(j, NT / 2u) FOR(i, 2) keep ^= w2[m * (NT / 2u) + j][i];)
            }
            rw += 64u * UC; rb += 1024u;
            ASK_B(rb)
            HOLD(FOR(i, 2) keep ^= b16[i].x;)
            FOR(n, NT)
            {
                FOR(w5, WN) RES[w5][n] = mma(w2[n][0], g[w5][0], r16(RES[w5][n]));
                FOR(w6, WN) RES[w6][n] = mma(w2[n][1], g[w6][1], RES[w6][n]);
                FOR(j, 2) ASK_1(rw, (2u * n + j) / NT, (2u * n + j) % NT)
                HOLD(FOR(i, 2) keep ^= w1[(2u * n + i) / NT][(2u * n + i) % NT];)
            }
        }
    }
#if KIND == 4
    // ------------------------------------------------------------ the reconstruction's inputs, a pixel a lane
    FOR(w, WN) FOR(n, NT)
    {
        const uint2 v = h4(RES[w][n]);
        const uint o = (BYR(w) * 8u + BXR(w)) * (UC / 2u) + 8u * n + (cb >> 1);
        HO[o] = v.x; HO[o + 1u] = v.y;
    }
    WAVE_SYNC
    {
        const HeadParams d = headParams.Load<HeadParams>(0u);
        const int2 pix = int2(X0, Y0) + int2(lane & 7u, lane >> 3);
#define HEAD(c) f16tof32(HO[lane * (UC / 2u) + (c) / 2u] >> (16u * ((c) & 1u)))
        // (../l_head.glsl: gates 0, 1, 12, mix 13, 16, 17, covariance 20, 21, 24, feature 4, 5, 8, 9)
        const float4 s = sigmoid(float4(HEAD(0u), HEAD(1u), HEAD(12u), clamp(HEAD(20u), -20.0, 20.0)));
        const float a = MUL(d.sigma, s.w), b = MUL(d.sigma, sigmoid(clamp(HEAD(21u), -20.0, 20.0).xxxx).x);
        const float3 m = float3(HEAD(13u), HEAD(16u), HEAD(17u)), ex = exp2(ADD(m, -max(max(m.x, m.y), m.z)) * 1.442695);
        const float4 feature = tanhL(float4(HEAD(4u), HEAD(5u), HEAD(8u), HEAD(9u)));
        const float corr = tanhL(MUL(HEAD(24u), d.rho).xxxx).x;
        [branch] if (pix.x >= 0 && pix.y >= 0 && pix.x < d.size.x && pix.y < d.size.y)
        {
            gateOut[pix] = float4(unorm8(s.xyz), 0.0);
            mixOut[pix] = float4(unorm8(ex * (1.0 / ADD(ex.z, ADD(ex.x, ex.y)))), 0.0);
            covOut[pix] = float4(a * a, b * b, MUL(a, b) * corr, 0.0);
            featOut[pix] = snorm8(feature);
        }
    }
#else
    // ------------------------------------------------------------ the block output, FP8
    FOR(w, WN)
    {
        uint y[NT];
        FOR(n, NT) y[n] = q8sat(r16(RES[w][n]));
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
            [unroll] for (uint i = 0u; i < 4u; i += 2u)
            {
                FOR(u0, LT) y[u0] = mma(wm[u0][i], g[i], y[u0]);
                FOR(u1, LT) y[u1] = mma(wm[u1][i + 1u], g[i + 1u], y[u1]);
                FOR(u2, LT) y[u2] = r16(y[u2]);
            }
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
