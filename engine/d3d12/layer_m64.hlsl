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
// The MLP's chunks and the heads that a turn of their loops takes. The driver copies the running sums at a loop's back edge, so
// fewer turns are less work; but the code grows, and past about 48 KB it no longer fits the instruction cache. Timed per layer
#ifndef MLP_STEPS
#if C == 32
#define MLP_STEPS 4
#elif C == 64 && KIND == 1
#define MLP_STEPS 1
#else
#define MLP_STEPS 2
#endif
#endif
#ifndef HEAD_STEPS
#if KIND == 0
#define HEAD_STEPS 1
#else
#define HEAD_STEPS 2
#endif
#endif
// The heads, by turns. All of them in one turn are no loop: at a loop's ends the driver copies the running sums, and its last turn asks for the
// weights of a next one. ONE_MORE: another head follows this one, as far as the code shows
#if NH == HEAD_STEPS
#define HEADS FOR(headStep, HEAD_STEPS)
#define ONE_MORE (headStep + 1u < HEAD_STEPS)
#else
#define HEADS ROLLED(hd, NH / HEAD_STEPS) FOR(headStep, HEAD_STEPS)
#define ONE_MORE true
#endif
// The same for the MLP's chunks
#if C / 8 == MLP_STEPS
#define CHUNKS FOR(step, MLP_STEPS)
#define ONE_MORE_CHUNK (step + 1u < MLP_STEPS)
#else
#define CHUNKS ROLLED(c, C / 8 / MLP_STEPS) FOR(step, MLP_STEPS)
#define ONE_MORE_CHUNK true
#endif
#if KIND > 4
#error layer_m64.hlsl: KIND 0 - 4
#endif
#define MERGE (KIND == 1 || KIND == 3)
#define EXPAND (KIND == 2 || KIND == 4)
// 1: preset M's input stage in front of its first layer, in one dispatch (KIND 1, M_CHAIN)
#ifndef FRONT
#define FRONT 0
#endif
// 1: preset M's expansion behind its last layer, in one dispatch (KIND 2, M_CHAIN)
#ifndef BACK
#define BACK 0
#endif
#if KIND == 3 || FRONT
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
#undef HOLD_IN
#else
#include "w64.hlsli"
#endif
#if KIND == 3 || FRONT
ByteAddressBuffer prm : register(t14);
ByteAddressBuffer w8 : register(t15);
ByteAddressBuffer w32 : register(t16);
#else
ByteAddressBuffer prm : register(t0);
ByteAddressBuffer w8 : register(t1);
ByteAddressBuffer w32 : register(t2);
#endif
#ifdef M_CHAIN   // no barrier between the layers (flow.hlsli); its words follow the tensor offsets
#if FRONT
globallycoherent RWByteAddressBuffer out0 : register(u19);
globallycoherent RWByteAddressBuffer out1 : register(u20);
globallycoherent RWByteAddressBuffer flowFlags : register(u21);
#else
globallycoherent RWByteAddressBuffer inb : register(u3);
globallycoherent RWByteAddressBuffer skb : register(u4);
globallycoherent RWByteAddressBuffer out0 : register(u5);
globallycoherent RWByteAddressBuffer out1 : register(u6);
globallycoherent RWByteAddressBuffer flowFlags : register(u7);
#endif
#define FLOW_WORD(i) prm.Load(304u + 4u * (i))
#define FLOW_W int(prm.Load(0))
#define FLOW_H int(prm.Load(4))
#define FLOW_FLAGS flowFlags
#include "flow.hlsli"
#elif KIND == 3
RWByteAddressBuffer out0 : register(u19);
RWByteAddressBuffer out1 : register(u20);
#else
ByteAddressBuffer inb : register(t3);
ByteAddressBuffer skb : register(t4);
RWByteAddressBuffer out0 : register(u5);
RWByteAddressBuffer out1 : register(u6);
#endif
#if KIND == 4
struct HeadParams { int2 size; int tokW; uint reset; float2 rndOffs, rnd2hi, hiSize, histOffs; float sigma, rho; float2 renderInv; };
ByteAddressBuffer headParams : register(t7);
RWTexture2D<float4> featOut : register(u8);
RWTexture2D<float4> gateOut : register(u9);
RWTexture2D<float4> mixOut : register(u10);
#include "head_m64.hlsli"
#endif
#if BACK
// the expansion's registers; the motion is what the first layer's dispatch left, and no barrier stands behind that one either
ByteAddressBuffer expandParams : register(t8);
globallycoherent RWTexture2D<float16_t2> motionImg : register(u9);
Texture2D<float4> featTex : register(t10);
SamplerState featSampler : register(s10);
RWTexture2D<float4> featOut : register(u11);
RWTexture2D<float4> gateOut : register(u12);
RWTexture2D<float4> mixOut : register(u13);
ByteAddressBuffer expandW8 : register(t14);                 // (as in front_m64.hlsl)
ByteAddressBuffer expandW32 : register(t15);
#include "expand_m64.hlsli"
StructuredBuffer<HeadValue> headTable : register(t16);      // head_table_m64.hlsl
#endif
#define HOLD_IN out0
static const uint UC = uint(C), NT = uint(C) / 16u, UXC = uint(XC), LT = uint(XC) / 16u;
// Where a weight sits (runtime_m_d3d12.cpp layOut). FP8: the tiles in the order of use, 1024 bytes for four side by side (w64.hlsli RW4); the
// expansion, the heads (HS bytes each: queries, values, output), the MLP's chunks (CS bytes each: in, out), the merge, the embedding.
// The vectors: the values of the layer's pack (test_m.py pack_layer; ../layer_m64.comp), in f32
static const uint HB = EXPAND ? 1024u * NT * LT : 0u, HS = 1536u * NT, MB = HB + uint(NH) * HS, CS = 1024u * NT, EB = MB + UC / 8u * CS, FB = EB + 1024u * NT * LT;
static const uint HB16 = 34u * UC, MB16 = HB16 + 256u * uint(NH), EB16 = MB16 + 64u * UC, FB16 = EB16 + 16u * UXC;
#define FOUR(at, base, g) w8.Load4((at) + ((base) + 1024u * (g)))
float4 vec(uint at) { return asfloat(w32.Load4(4u * cb + 4u * at)); }                 // a vector's values cb ... cb + 3
float4 vecAt(uint rw, uint at) { return asfloat(w32.Load4(rw + 4u * at)); }
// The vectors of a norm, and its two steps: a token plus the bias, the token times the gain
#if C == 128            // in binary16: in f32 they would take registers that a SIMD's third wave needs, and a fused multiply-add takes them as they are
typedef uint2 Vector;
Vector normVec(uint at) { return w32.Load2(2u * cb + 2u * at); }
float4 plus(float4 x, Vector v) { return mad(float4(unhalf(v.x), unhalf(v.y)), asfloat(0x3F800000u + opaqueZero), x); }
float4 times(float4 x, Vector v) { return mad(float4(unhalf(v.x), unhalf(v.y)), x, asfloat(0x80000000u | opaqueZero)); }
#else
typedef float4 Vector;
#define normVec vec
float4 plus(float4 x, Vector v) { return x + v; }
float4 times(float4 x, Vector v) { return x * v; }
#endif
int mirror(int v, int n) { v = abs(v); return min(v, 2 * n - 2 - v); }
// A norm of the four windows' tokens x: 1 / sqrt(a token's sum of squares), the normalised tokens in FP8, and the vector at `off` added to x.
// The sum of the factors: a NaN if x has one
float norms(inout float4 x[4][NT], uint at, out uint y[4][NT])
{
    Vector gain[NT], off[NT];
    FOR(n0, NT) { gain[n0] = normVec(at + 16u * n0); off[n0] = normVec(at + UC + 16u * n0); }
    HOLD(FOR(i, NT) keep ^= asuint(gain[i].x) ^ asuint(off[i].x);)        // (or the wave waits for one after the other)
    float all = 0.0;
    FOR(w, 4)
    {
        float4 s = 0.0001220703125 / 16.0;    // (four lanes of four values share the sum)
        FOR(n1, NT) s = mad(x[w][n1], x[w][n1], s);
        const float r = rsqrt(columnSum(s));
        FOR(n2, NT) { y[w][n2] = q8(times(x[w][n2], gain[n2]) * r); x[w][n2] = plus(x[w][n2], off[n2]); }
        all += r;
    }
    return all;
}
#if BACK
groupshared uint SM[4 * 320];        // the expanded tokens; then the 64 pixels of a window after the other, five words of values each
#elif KIND != 0
groupshared uint SM[16 * C];        // KIND 2: the expanded tokens; 1: the block's output as 16 merged tokens of 4C channels
#endif
#if KIND == 3 || FRONT
groupshared uint FE[64 * 5];        // the pixels' features, without those that are always zero (gather64)
#elif KIND == 4
#define HO SM                       // at the end: the block's output, a row of pixels after the other, eight pairs of binary16 each
#endif

[WaveSize(64)] [numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    lanes(group.xy);
    // The token of a column: the order NVIDIA's keys have, which the bias tiles follow (layer_m64.comp)
    const uint tk = (col & 1u) | ((col & 0xCu) >> 1) | ((col & 2u) << 2);
    const int W = int(prm.Load(0)), H = int(prm.Load(4)), X0 = 8 * int(group.x) - int(prm.Load(8)), Y0 = 8 * int(group.y) - int(prm.Load(12));
#if defined(M_CHAIN) && !FRONT     // (the input stage has a barrier in front of it)
    flowWait(lane, X0, Y0);
#endif
    const bool whole = X0 >= 0 && Y0 >= 0 && X0 + 8 <= W && Y0 + 8 <= H;     // (the same on every lane)
    // Window w: the lane's token in the block, its address in the picture (a part of the lane's own, worked out once, and one that all lanes
    // share), and the address of the token that is mirrored into the picture
    const uint ownX = (col & 1u) | ((col >> 1) & 2u), ownY = (col >> 3) | (col & 2u);      // (= tk & 3, tk >> 2)
#define BXR(w) (4u * ((w) & 1u) + ownX)
#define BYR(w) (4u * ((w) >> 1) + ownY)
    const uint own = mul24(ownY | opaqueZero, UC * uint(W)) + UC * ownX + cb;
#define TOKEN_AT(w) (own + UC * uint((Y0 + 4 * int((w) >> 1)) * W + X0 + 4 * int((w) & 1u)))
#define MIRRORED_AT(w) (uint(mirror(Y0 + int(BYR(w)), H) * W + mirror(X0 + int(BXR(w)), W)) * UC + cb)
#if KIND != 3 && !FRONT
    uint at[4];
    [branch] if (whole) { FOR(w, 4) at[w] = TOKEN_AT(w); }
    else FOR(w, 4) at[w] = MIRRORED_AT(w);
#endif
#if MERGE || EXPAND
    // Shared memory holds the 2x2 groups of tokens one after the other, a token's channels side by side. A group's number, the matrix column that it
    // is in the merge and in the expansion, is 4 (its place in the window) + the window: one address reaches the lane's tokens of all four windows
    const uint groupAt = 4u * UC * ((col >> 1) & 3u) + UC / 4u * ((col & 1u) | ((col >> 3) << 1)) + cb / 4u;
#define GROUP_AT(w) (groupAt + UC * (w))
    // and the column's own group in the lower level
    const uint lowX = (col >> 3) | ((col & 1u) << 1), lowY = ((col >> 2) & 1u) | (col & 2u);
    const int W2 = W >> 1, H2 = H >> 1, X2 = X0 >> 1, Y2 = Y0 >> 1;
#endif
#if BACK
    // (the motion of the windows' pixels, a pixel a lane: asked for with the tokens)
#define PIXEL_AT(w) (2 * int2(X0 + 4 * int((w) & 1u), Y0 + 4 * int((w) >> 1)) + int2(lane & 7u, lane >> 3))
    uint motion[4];
    FOR(wm, 4) { const uint16_t2 v = asuint16(motionImg[PIXEL_AT(wm)]); motion[wm] = uint(v.x) | (uint(v.y) << 16); }
#endif
    float4 RES[4][NT];                          // the residual stream: rows are channels, columns tokens
    uint H1[4][NT];                             // the normalised tokens, the K operand of every product
#if KIND == 3
    // ------------------------------------------------------------ the features of the block's pixels, one a lane, and their
    // embedding: 32 values, 32 hidden ones that are not negative, the block's input
    {
        p = params.Load<InputParams>(0u);
        uint o[5];
        const int2 block = 8 * int2(group.xy) - p.shift;
        gather64(block + int2(lane & 7u, lane >> 3), gatherWithin(block), o);
        FOR(i, 5) FE[lane * 5u + i] = o[i];
    }
    WAVE_SYNC
    {
        float4 b1[2], b2[NT];
        FOR(m, 2) b1[m] = vecAt(4u * cb, FB16 + 16u * m);
        FOR(n, NT) b2[n] = vecAt(4u * cb, FB16 + 512u + 16u * n);
        const uint4 e1 = FOUR(RW4, FB, 0u), e2 = FOUR(RW4, FB, 1u);
        const uint q = cb >> 2;
        FOR(w, 4)
        {
            // the slots 8 - 31 are two values and two zeros in turn
            const uint f = (BYR(w) * 8u + BXR(w)) * 5u, u = FE[f + min(q, 2u)], v = FE[f + 3u + (q >> 1)];
            const uint lo = q < 2u ? u : q == 2u ? u & 0xffffu : u >> 16, hi = (q & 1u) != 0u ? v >> 16 : v & 0xffffu;
            uint h[2];
            FOR(m, 2) h[m] = q8(clamp(k32(b1[m], e1[2u * m], lo, e1[2u * m + 1u], hi), 0.0, 448.0));
            FOR(n, NT) RES[w][n] = k32(b2[n], e2[2u * n], h[0], e2[2u * n + 1u], h[1]);
        }
    }
#endif
#if FRONT
    // ------------------------------------------------------------ preset M's input stage (front_m64.hlsl): the features of a window's 8 x 8 pixels, one a
    // lane, and their embedding, one window after the other. For all four side by side the wave would wait for the images fewer times, but
    // the code would not fit the instruction cache beside the rest, which takes longer
    {
        p = params.Load<InputParams>(0u);
        uint4 we[5];
        float4 bias[NT];
        FOR(g, 5) we[g] = featureW8.Load4(RW4 + 1024u * g);
        FOR(n, NT) bias[n] = asfloat(featureW32.Load4(64u * n + 4u * cb));
        // (the 20 words of a token's four pixels lie 4 apart, those of the four tokens of a row in between)
        const uint to = (((lane >> 1) & 3u) + 20u * (lane & 1u)) + (mul24(lane & 56u, 5u) + opaqueWord), from = (mul24(ownY, 80u) + ownX) + cb;
        const uint kept = 4u * lane + opaqueWord;
        ROLLED(w, 4)
        {
            const int2 first = int2(X0, Y0) + 4 * int2(w & 1u, w >> 1);        // the window's first token
            const bool within = gatherWithin(2 * first);
            int2 pixel = 2 * first + int2(lane & 7u, lane >> 3);
            [branch] if (!within)        // (its token may be mirrored into the picture)
                pixel = 2 * int2(mirror(first.x + int((lane >> 1) & 3u), W), mirror(first.y + int(lane >> 4), H)) + int2(lane & 1u, (lane >> 3) & 1u);
            uint o[5], b[5], v[NT];
            gather64(pixel, within, o);
            FOR(k, 5) FE[to + 4u * k] = o[k];
            WAVE_SYNC
            FOR(k1, 5) b[k1] = FE[from + 16u * k1];
            FOR(n1, NT)
            {
                float4 y = bias[n1];
                FOR(k2, 5) y = mma(WORD(we, n1 * 5u + k2), b[k2], y);
                v[n1] = q8(clamp(y, -6.28125, 6.28125));
            }
            FOR(n2, NT) SM[kept + 256u * w + n2] = v[n2];
            WAVE_SYNC
        }
        FOR(w1, 4) FOR(n3, NT) RES[w1][n3] = e4(SM[kept + (256u * w1 + n3)]);
    }
#endif
#if EXPAND
    // ------------------------------------------------------------ patch expand: x0 = q8(E) + skip
    {
        uint lt;
        [branch] if (whole) lt = mul24(lowY | opaqueZero, UXC * uint(W2)) + UXC * lowX + cb + UXC * uint(Y2 * W2 + X2);
        else lt = uint(mirror(Y2 + int(lowY), H2) * W2 + mirror(X2 + int(lowX), W2)) * UXC + cb;
        uint to = UC * col + cb / 4u, rw = RW4, rb = 4u * cb;
        uint low[LT];
        FOR(k, LT) low[k] = inb.Load(lt + 16u * k);
        ROLLED(s, 4)
        {
            uint4 we[NT * LT / 4u];
            float4 e[NT];
            FOR(n, NT) e[n] = vecAt(rb, EB16 + 16u * n);
            FOR(g, NT * LT / 4u) we[g] = FOUR(rw, 0u, g);
            rb += 64u * NT; rw += 256u * NT * LT;
            FOR(n, NT)
            {
                [unroll] for (uint k = 0u; k < LT; k += 2u) e[n] = k32(e[n], WORD(we, n * LT + k), low[k], WORD(we, n * LT + k + 1u), low[k + 1u]);
                SM[to + 4u * n] = q8(e[n]);
            }
            to += UC / 4u;
        }
    }
    WAVE_SYNC
    // (stored without FP8's limit: a value beyond 448 has become a NaN, which no other one can, and the token's norm shows it. Such a wave takes
    // them again; the zero keeps the driver from holding the first ones for it)
#define INPUT(READ, at, zero) FOR(w, 4) FOR(n, NT) RES[w][n] = e4(READ(SM[GROUP_AT(w) + 4u * n + zero])) + e4(skb.Load(at + 16u * n + zero));
#define AS_STORED(v) v
    INPUT(AS_STORED, at[w], 0u)
#elif KIND != 3 && !FRONT
    FOR(w, 4) FOR(n, NT) RES[w][n] = e4(inb.Load(at[w] + 16u * n));
#endif
    // ------------------------------------------------------------ norm 1, and the bias of what the heads add to
#if EXPAND
    [branch] if (WaveActiveAnyTrue(asuint(norms(RES, 0u, H1)) > 0x7F800000u))
    {
        INPUT(limited, MIRRORED_AT(w), opaqueZero)
        norms(RES, opaqueZero, H1);
    }
#else
    norms(RES, 0u, H1);
#endif
    // ------------------------------------------------------------ attention, one head at a time: the queries of the four
    // windows, the values, the products with the scores
    {
        uint4 wq[NT / 2u], wv[NT / 2u], wo[NT / 2u];
        float4 pos;
        uint rw = RW4, rb = 64u * tk + 4u * cb;
        FOR(g0, NT / 2u) wq[g0] = FOUR(rw, HB, g0);
        HEADS
        {
            uint Q[4][2], o[4][2];
            uint2 V[4][2];
            FOR(m, 2)
            {
                FOR(w, 4)
                {
                    float4 q = 0.0;
                    [unroll] for (uint k = 0u; k < NT; k += 2u) q = k32(q, WORD(wq, m * NT + k), H1[w][k], WORD(wq, m * NT + k + 1u), H1[w][k + 1u]);
                    Q[w][m] = q8(q);
                }
                FOR(g, NT / 2u) if (HALF(g) == m) wv[g] = FOUR(rw, HB + 512u * NT, g);
                HOLD(FOR(i, NT / 2u) if (HALF(i) == m) keep ^= wv[i].x;)
            }
            // V transposed: rows are the tokens (the keys), columns the head's channels
            FOR(m1, 2)
            {
                FOR(w, 4)
                {
                    float4 v = 0.0;
                    [unroll] for (uint k = 0u; k < NT; k += 2u) v = k32(v, H1[w][k], WORD(wv, m1 * NT + k), H1[w][k + 1u], WORD(wv, m1 * NT + k + 1u));
                    V[w][m1] = h4(v);
                }
                FOR(g, NT / 2u) if (HALF(g) == m1) wo[g] = FOUR(rw, HB + 1024u * NT, g);
                if (m1 == 0u) pos = vecAt(rb, HB16);
                HOLD(FOR(i, NT / 2u) if (HALF(i) == m1) keep ^= wo[i].x; if (m1 == 0u) keep ^= asuint(pos.x);)
            }
            // (the scores: rows are the keys (token cb / 2, the next one, and both 8 further), columns the queries, on the
            // relative position bias [query][key])
            FOR(w2, 4)
            {
                const float4 e = softmaxE(k32(pos, Q[w2][0], Q[w2][0], Q[w2][1], Q[w2][1]));
                const uint2 p = h4(e * (1.0 / columnSum(e)));
                FOR(m, 2) o[w2][m] = q8(f4(mma16(uint4(V[w2][m], 0u, 0u), uint4(p, 0u, 0u), m4(float4(0.0, 0.0, 0.0, 0.0)))));
            }
            rw += HS; rb += 1024u;
            FOR(n, NT)
            {
                FOR(w, 4) RES[w][n] = k32(RES[w][n], WORD(wo, 2u * n), o[w][0], WORD(wo, 2u * n + 1u), o[w][1]);
                if (ONE_MORE && (n & 1u) != 0u) { wq[n >> 1] = FOUR(rw, HB, n >> 1); HOLD(keep ^= wq[n >> 1].x;) }
            }
        }
    }
    // ------------------------------------------------------------ norm 2, and the bias of what the MLP adds to
    norms(RES, 17u * UC, H1);
#if KIND == 4
    // Behind the MLP only the head reads the tokens (../l_head.glsl: gates 0, 1, 12, mix 13, 16, 17, covariance 20, 21, 24, feature 4, 5, 8, 9), and
    // only ever the first two of four channels. So half of the 32 rows are left out: a lane has channels cb, cb + 1, cb + 16 and cb + 17, and the
    // weights' rows are in that order, in one row of tiles instead of two (runtime_m_d3d12.cpp layOut)
    float4 HD[4];
    FOR(wh, 4) HD[wh] = float4(RES[wh][0].xy, RES[wh][1].xy);
#endif
    // ------------------------------------------------------------ the MLP, 32 hidden channels at a time: into them for the four
    // windows, then out of them
    {
        uint4 w1[NT / 2u], w2[NT / 2u];
        float4 b32[2];
        uint rw = RW4, rb = 4u * cb;
#define ASK_B(at) FOR(i, 2) b32[i] = vecAt(at, MB16 + 16u * i);
        ASK_B(rb)
        FOR(g0, NT / 2u) w1[g0] = FOUR(rw, MB, g0);
        CHUNKS
        {
            uint g[4][2];
            FOR(m, 2)
            {
                const float4 b = b32[m];
                FOR(w, 4)
                {
                    float4 h = b;
                    [unroll] for (uint k = 0u; k < NT; k += 2u) h = k32(h, WORD(w1, m * NT + k), H1[w][k], WORD(w1, m * NT + k + 1u), H1[w][k + 1u]);
                    g[w][m] = q8(act2(h));
                }
#if KIND == 4
                if (m == 0u) w2[0] = uint4(w8.Load2(rw + (MB + 512u * NT)), 0u, 0u);        // (the tiles beside them are left out)
#else
                FOR(j, NT / 2u) if (HALF(j) == m) w2[j] = FOUR(rw, MB + 512u * NT, j);
#endif
                HOLD(FOR(i, NT / 2u) if (HALF(i) == m) keep ^= w2[i].x;)
            }
            rw += CS; rb += 2048u;
            if (ONE_MORE_CHUNK) { ASK_B(rb) HOLD(FOR(i, 2) keep ^= asuint(b32[i].x);) }
#if KIND == 4
            FOR(w3, 4) HD[w3] = k32(HD[w3], w2[0].x, g[w3][0], w2[0].y, g[w3][1]);
#endif
            FOR(n, NT)
            {
#if KIND != 4
                FOR(w, 4) RES[w][n] = k32(RES[w][n], WORD(w2, 2u * n), g[w][0], WORD(w2, 2u * n + 1u), g[w][1]);
#endif
                if (ONE_MORE_CHUNK && (n & 1u) != 0u) { w1[n >> 1] = FOUR(rw, MB, n >> 1); HOLD(keep ^= w1[n >> 1].x;) }
            }
        }
    }
#if KIND == 4
    // ------------------------------------------------------------ the reconstruction's inputs, a pixel a lane
    {
        const uint to = ((ownY << 3) | ownX) * 32u + cb;
        FOR(w, 4) { const uint2 h = h4(HD[w]); FOR(n, 2) HO[(to >> 2) + (32u * (w & 1u) + 256u * (w >> 1) + 4u * n)] = h[n]; }
    }
    WAVE_SYNC
    {
        const HeadParams d = headParams.Load<HeadParams>(0u);
        const int2 pix = int2(X0, Y0) + int2(lane & 7u, lane >> 3);
        const bool inside = X0 >= 0 && Y0 >= 0 && X0 + 8 <= d.size.x && Y0 + 8 <= d.size.y;      // (the same on every lane)
        uint pair[7];
        FOR(k, 7) pair[k] = HO[8u * lane + k];
        const float K = 1.442695;
#define HEAD(c) f16tof32(pair[(c) / 4u] >> (16u * ((c) & 1u)))
        const float3 gates = r16(1.0 / (exp2(float4(HEAD(0u), HEAD(1u), HEAD(12u), 0.0) * -K) + 1.0)).xyz;
        const float16_t3 mh = float16_t3(asfloat16(uint16_t(pair[3] >> 16)), asfloat16(uint16_t(pair[4])), asfloat16(uint16_t(pair[4] >> 16)));
        const float3 ex = exp2((float3(mh) - float(max(max(mh.x, mh.y), mh.z))) * K);
        const float2 mix2 = ex.xy * (1.0 / (ex.x + ex.y + ex.z)), dev = rsqrt(exp2(float2(HEAD(20u), HEAD(21u)) * -K) + 1.0);
        const float rho01 = 1.0 / (exp2(HEAD(24u) * (d.rho * -2.0 * K)) + 1.0);
        const float4 feature = mad(1.0 / (exp2(float4(HEAD(4u), HEAD(5u), HEAD(8u), HEAD(9u)) * (2.0 * K)) + 1.0), -2.0, 1.0);
#define LEAVE { STORE_HEAD(pix, gates, mix2, dev, rho01) featOut[pix] = SNORM8(feature); }
        [branch] if (inside) LEAVE
        else if (all(pix >= 0) && all(pix < d.size)) LEAVE
    }
#else
    // ------------------------------------------------------------ the block output, FP8
    // The limit at FP8's largest value, 448, takes two instructions' time a value; the sum of the squares, which shows that no value of the wave
    // needs it, one
    float4 squares = 0.0;
    FOR(w0, 4) FOR(n0, NT) squares = mad(RES[w0][n0], RES[w0][n0], squares);
#define BEYOND WaveActiveAnyTrue(asuint((squares.x + squares.y) + (squares.z + squares.w)) > asuint(448.0 * 448.0))
#if BACK
    // ------------------------------------------------------------ preset M's expansion (front_m64.hlsl STAGE 1): the tokens' 2 x 2 pixels, a pixel a lane
    {
        uint y[4][NT];
        FOR(w1, 4) FOR(n1, NT) y[w1][n1] = q8(RES[w1][n1]);
        [branch] if (BEYOND) FOR(w2, 4) FOR(n2, NT) y[w2][n2] = limited(y[w2][n2]);
        const ExpandParams d = expandParams.Load<ExpandParams>(0u);
        float4 before[4], bias[5];
        bool lost[4];
        uint4 we[5];
        FOR(w3, 4) before[w3] = featureBefore(d, PIXEL_AT(w3), unhalf(motion[w3]), lost[w3]);
        FOR(g, 5) we[g] = expandW8.Load4(RW4 + 1024u * g);
        FOR(n3, 5) bias[n3] = asfloat(expandW32.Load4(64u * n3 + 4u * cb));
        HOLD(FOR(i, 4) keep ^= asuint(before[i].x); FOR(j, 5) keep ^= we[j].x ^ asuint(bias[j].x);)
        uint v[4][5];
        FOR(w4, 4) FOR(n4, 5)
        {
            float4 e = bias[n4];
            FOR(k, NT) e = mma(WORD(we, n4 * NT + k), y[w4][k], e);
            v[w4][n4] = q8(e);          // (without FP8's limit: the table has it)
        }
        // (where a pixel's five words lie: see there)
        const uint high = (lane & 16u) >> 1, to = ownY * 320u + (ownX * 40u + cb), mid = high * 15u + to, from = mul24(lane, 20u);
        FOR(w5, 4)
        {
            const uint a = 320u * w5;
            SM[(to >> 2) + a] = v[w5][0]; SM[(to >> 2) + (a + 4u)] = v[w5][1]; SM[(mid >> 2) + (a + 8u)] = v[w5][2];
            SM[(to >> 2) + (a + 42u)] = v[w5][3]; SM[(to >> 2) + (a + 46u)] = v[w5][4];
        }
        WAVE_SYNC
        [branch] if (WaveActiveAnyTrue(or(or(lost[0], lost[1]), or(lost[2], lost[3])))) FOR(w6, 4) before[w6] = select(lost[w6], 0.0, before[w6]);
        float of[4][17];                // what the table has for the pixels' values
        FOR(w7, 4)
        {
            uint x[5];
            FOR(k, 5) x[k] = SM[(from >> 2) + (320u * w7 + k)];
#define LOOK_UP(i, what) of[w7][i] = headTable[(x[(i) / 4u] >> (8u * ((i) & 3u))) & 255u].what;
            LOOK_UP(0u, gate) LOOK_UP(1u, gate) LOOK_UP(2u, feature) LOOK_UP(3u, feature) LOOK_UP(4u, feature) LOOK_UP(5u, feature)
            LOOK_UP(6u, blend) LOOK_UP(7u, blend) LOOK_UP(8u, blend) LOOK_UP(9u, blend) LOOK_UP(10u, gate)
            LOOK_UP(11u, value) LOOK_UP(12u, value) LOOK_UP(13u, value) LOOK_UP(14u, rootDev) LOOK_UP(15u, rootDev) LOOK_UP(16u, rho01)
        }
        HOLD(FOR(i, 4) FOR(j, 17) keep ^= asuint(of[i][j]);)
        const bool inside = and(and(X0 >= 0, Y0 >= 0), and(2 * X0 + 16 <= d.size.x, 2 * Y0 + 16 <= d.size.y));      // (the same on every lane)
        FOR(w8, 4)
        {
            const float2 mix2 = UNORM8(mixOf(float3(of[w8][11], of[w8][12], of[w8][13])));
            const float4 now = float4(of[w8][2], of[w8][3], of[w8][4], of[w8][5]), blend = float4(of[w8][6], of[w8][7], of[w8][8], of[w8][9]);
            const float4 feature = SNORM8(mad(now - before[w8], blend, before[w8]));
            const int2 pix = PIXEL_AT(w8);
#define LEAVE { gateOut[pix] = float4(of[w8][0], of[w8][1], of[w8][10], mix2.x); mixOut[pix] = float4(mix2.y, of[w8][14], of[w8][15], of[w8][16]); featOut[pix] = feature; }
            [branch] if (inside) LEAVE
            else if (all(pix >= 0) && all(pix < d.size)) LEAVE
        }
    }
#else
    [branch] if (BEYOND) FOR(w1, 4) FOR(n1, NT) RES[w1][n1] = clamp(RES[w1][n1], -448.0, 448.0);
    FOR(w, 4)
    {
        uint y[NT];
        FOR(n, NT) y[n] = q8(RES[w][n]);
        const uint to = TOKEN_AT(w);
        [branch] if (whole) { FOR(n, NT) out0.Store(to + 16u * n, y[n]); }     // (a token in the picture is not mirrored)
        else
        {
            FOR(n, NT) y[n] = pinned(y[n]);
            const int tx = X0 + int(BXR(w)), ty = Y0 + int(BYR(w));
            if (tx >= 0 && ty >= 0 && tx < W && ty < H) FOR(n, NT) out0.Store(to + 16u * n, y[n]);
        }
#if MERGE
        const uint g = GROUP_AT(w);
        FOR(n, NT) SM[g + 4u * n] = y[n];
#endif
    }
#endif
#endif
#if MERGE
    // ------------------------------------------------------------ patch merge: 2x2 tokens (4C) -> XC, half resolution
    WAVE_SYNC
    {
        uint sm = UC * col + cb / 4u, rw = RW4;
        float4 y[LT];
        FOR(u, LT) y[u] = vec(EB16 + 16u * u);
        ROLLED(q, C / 16)            // four of the group's channel tiles at a time
        {
            uint4 wm[LT];
            uint g[4];
            FOR(k, 4) g[k] = SM[sm + 4u * k];
            FOR(u, LT) wm[u] = FOUR(rw, EB, u);
            sm += 16u; rw += 1024u * LT;
            FOR(u, LT) y[u] = k32(k32(y[u], wm[u][0], g[0], wm[u][1], g[1]), wm[u][2], g[2], wm[u][3], g[3]);
        }
        const int ym = Y2 + int(lowY), xm = X2 + int(lowX);
        const uint o = mul24(lowY | opaqueZero, UXC * uint(W2)) + UXC * lowX + cb + UXC * uint(Y2 * W2 + X2);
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
#if defined(M_CHAIN) && !BACK       // (a barrier stands behind the last layer)
    flowSignal(lane, group.xy);
#endif
}
