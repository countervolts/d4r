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
#ifndef MLP_STEPS             // the chunks and the heads that a turn takes: see layer_m64.hlsl
#if C == 32 || KIND == 0
#define MLP_STEPS 2
#else
#define MLP_STEPS 1
#endif
#endif
#ifndef HEAD_STEPS
#if C == 32
#define HEAD_STEPS 2
#else
#define HEAD_STEPS 1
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
#ifndef BLOCK_H
#define BLOCK_H 8            // rows of tokens in a wave's block: 8 (four windows), or 4 (two) for twice as many waves of half the length
#endif
#if KIND > 4 || (BLOCK_H != 8 && KIND != 0)
#error layer_x64.hlsl: KIND 0 - 4, two windows a wave only without a merge or an expansion
#endif
#define MERGE (KIND == 1 || KIND == 3)
#define EXPAND (KIND == 2 || KIND == 4)
#define WN (uint(BLOCK_H) / 2u)
// 1: preset M's input stage in front of its first layer, in one dispatch (KIND 1, M_CHAIN)
#ifndef FRONT
#define FRONT 0
#endif
#if C == 96 || (C == 64 && KIND == 2)
#define PINNED_BY_ALL 1      // (w64.hlsli: without it these layers hold fewer registers, and copy more than that is worth)
#endif
#if KIND == 3 || FRONT
// the input stage's registers 0 - 13 and its gather(); its weights, tokens and main are preset M's and go unused
#define STAGE 0
#define w8 featureW8
#define w32 featureW32
#define SM featureSM
#define main featureMain
#include "front_x64.hlsl"
#undef w8
#undef w32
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
#define FLOW_ROWS BLOCK_H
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
// Where a weight sits (runtime_m_d3d12.cpp layOut). FP8: the tiles in the order of use, 1024 bytes for four side by side (w64.hlsli RW4); the
// expansion, the heads (HS bytes each: queries, values, output), the MLP's chunks (CS bytes each: in, out), the merge, the embedding.
// The vectors: the values of the layer's pack (test_m.py pack_layer; ../layer_m64.comp), in f32
static const uint HB = EXPAND ? 1024u * NT * LT : 0u, HS = 1536u * NT, MB = HB + uint(NH) * HS, CS = 1024u * NT, EB = MB + UC / 8u * CS, FB = EB + 1024u * NT * LT;
static const uint HB16 = 34u * UC, MB16 = HB16 + 256u * uint(NH), EB16 = MB16 + 64u * UC, FB16 = EB16 + 16u * UXC;
#define FOUR(at, base, g) w8.Load4((at) + ((base) + 1024u * (g)))
float4 vec(uint at) { return asfloat(w32.Load4(4u * cb + 4u * at)); }                 // a vector's values cb ... cb + 3
float4 vecAt(uint rw, uint at) { return asfloat(w32.Load4(rw + 4u * at)); }
uint2 raw(uint at) { return w32.Load2(2u * cb + 2u * at); }                             // the values as they are stored
// (a k32 step as NVIDIA's code has it: two k16 products on the f32 sum, then one binary16 rounding. The last step of a sum
// that is converted to binary16 anyway goes without)
int mirror(int v, int n) { v = abs(v); return min(v, 2 * n - 2 - v); }
// A norm of the windows' tokens x: 1 / sqrt(a token's sum of squares), the normalised tokens in FP8, and x plus the vector behind the gains. The
// sum in NVIDIA's order, per lane the tiles of each parity, the two parities, then the channels c + 4 (lane ^ 32), c + 8 (lane ^ 16) and the
// two sums. FP8: x holds FP8 values, whose squares binary16 holds, so that fusing one with the sum changes nothing. Gives the sum of
// the factors, a NaN if x has one
float norms(uint2 x[WN][NT], bool fp8, uint at, out float4 sum[WN][NT], out uint y[WN][NT])
{
    uint2 gain[NT], off[NT], s[WN];
    uint v[WN], r[WN];
    FOR(n0, NT) { gain[n0] = raw(at + 16u * n0); off[n0] = raw(at + UC + 16u * n0); }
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
    FOR(w4, WN) v[w4] = add16(uint2(add16(uint2(v[w4], 0u), uint2(v[w4] >> 16, 0u)).x & 0xffffu, 0u), uint2(0x0800u, 0u)).x;
    FOR(w5, WN) r[w5] = both16(rsqrt(mad(f16tof32(v[w5]), opaqueOne, 0.0)));
    float all = 0.0;
    FOR(w6, WN)
    {
        FOR(n1, NT) { sum[w6][n1] = sum32(x[w6][n1], off[n1]); y[w6][n1] = q8(f32(mul16(x[w6][n1], mulr16(gain[n1], uint2(r[w6], r[w6]))))); }
        all = mad(f16tof32(r[w6]), opaqueOne, all);
    }
    return all;
}
#if KIND != 0
groupshared uint SM[16 * C];        // KIND 2: the expanded tokens; 1: the block's output as 16 merged tokens of 4C channels
#endif
#if KIND == 3 || FRONT
groupshared uint FE[64 * 5];        // the pixels' features, without those that are always zero (gather)
#elif KIND == 4
#define HO SM                       // at the end: the block's output, a row of pixels after the other, eight pairs of binary16 each
// NVIDIA's f32 activations of the head (../l_head.glsl): a sigmoid of -v, and a tanh, a polynomial below 0.6. Beyond 9.0109138 that is one: so is
// a line which gets there and lies lower before; a number in binary16 needs none, its first one behind the limit gives one by itself
float4 sigmoid(float4 minus) { return 1.0 / (exp2(minus) + 1.0); }
float4 tanhL(float4 t, bool binary16)
{
    const float4 m = abs(t), s = MUL(t, t);
    float4 far = mad(1.0 / (exp2(m * 2.88539) + 1.0), -2.0, 1.0);
    if (!binary16) far = max(far, saturate(m - asfloat(0x41002cb4u)));
    const float4 near = mad(mad(mad(mad(mad(0.01573968306183815, s, -0.05230396240949631), s, 0.13315297663211823), s, -0.33332768082618713), s, 0.0), t, t);
    return select(m >= 0.6, asfloat((asuint(far) & 0x7fffffffu) | (asuint(t) & 0x80000000u)), near);
}
#endif

[WaveSize(64)] [numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    lanes(group.xy);
    // The token of a column: the order NVIDIA's keys have, which the bias tiles follow (layer_m64.comp)
    const uint tk = (col & 1u) | ((col & 0xCu) >> 1) | ((col & 2u) << 2);
    const int W = int(prm.Load(0)), H = int(prm.Load(4)), X0 = 8 * int(group.x) - int(prm.Load(8)), Y0 = BLOCK_H * int(group.y) - int(prm.Load(12));
#if defined(M_CHAIN) && !FRONT     // (the input stage has a barrier in front of it)
    flowWait(lane, X0, Y0);
#endif
    const bool whole = X0 >= 0 && Y0 >= 0 && X0 + 8 <= W && Y0 + BLOCK_H <= H;     // (the same on every lane)
    // Window w: the lane's token in the block, its address in the picture (a part of the lane's own, worked out once, and one that all lanes
    // share), and the address of the token that is mirrored into the picture. The windows go through every step together: one after the
    // other, a wave would wait for each of its own results
    const uint ownX = (col & 1u) | ((col >> 1) & 2u), ownY = (col >> 3) | (col & 2u);      // (= tk & 3, tk >> 2)
#define BXR(w) (4u * ((w) & 1u) + ownX)
#define BYR(w) (4u * ((w) >> 1) + ownY)
    const uint own = mul24(ownY | opaqueZero, UC * uint(W)) + UC * ownX + cb;
#define TOKEN_AT(w) (own + UC * uint((Y0 + 4 * int((w) >> 1)) * W + X0 + 4 * int((w) & 1u)))
#define MIRRORED_AT(w) (uint(mirror(Y0 + int(BYR(w)), H) * W + mirror(X0 + int(BXR(w)), W)) * UC + cb)
#if KIND != 3 && !FRONT
    uint at[WN];
    [branch] if (whole) { FOR(w, WN) at[w] = TOKEN_AT(w); }
    else FOR(w, WN) at[w] = MIRRORED_AT(w);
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
    // the residual stream: rows are channels, columns tokens. A sum's rounding waits for the step that takes it, or
    // the driver copies the four values of a matrix out of its registers and back at every turn of the loops
    float4 RES[WN][NT];
    uint H1[WN][NT];                            // the normalised tokens, the K operand of every product
    uint2 x[WN][NT];                            // the block's input in binary16
#if KIND == 3
    // ------------------------------------------------------------ the features of the block's pixels, one a lane, and their
    // embedding: 32 values, 32 hidden ones that are not negative, the block's input
    {
        p = params.Load<InputParams>(0u);
        uint o[5];
        const int2 block = 8 * int2(group.xy) - p.shift;
        gather(block + int2(lane & 7u, lane >> 3), gatherWithin(block), lane < 32u, o);
        FOR(i, 5) FE[lane * 5u + i] = o[i];
    }
    WAVE_SYNC
    {
        float4 b1[2], b2[NT];
        FOR(m, 2) b1[m] = vecAt(4u * cb, FB16 + 16u * m);
        FOR(n, NT) b2[n] = vecAt(4u * cb, FB16 + 512u + 16u * n);
        const uint4 e1 = FOUR(RW4, FB, 0u), e2 = FOUR(RW4, FB, 1u);
        const uint q = cb >> 2;
        FOR(w, WN)
        {
            // the slots 8 - 31 are two values and two zeros in turn
            const uint f = (BYR(w) * 8u + BXR(w)) * 5u, u = FE[f + min(q, 2u)], v = FE[f + 3u + (q >> 1)];
            const uint lo = q < 2u ? u : q == 2u ? u & 0xffffu : u >> 16, hi = (q & 1u) != 0u ? v >> 16 : v & 0xffffu;
            uint h[2];
            FOR(m, 2) h[m] = q8(clamp(r16(k32(b1[m], e1[2u * m], lo, e1[2u * m + 1u], hi)), 0.0, 448.0));
            FOR(n, NT) x[w][n] = h4(k32(b2[n], e2[2u * n], h[0], e2[2u * n + 1u], h[1]));
        }
    }
#endif
#if FRONT
    // ------------------------------------------------------------ preset M's input stage (front_x64.hlsl): the features of a window's 8 x 8 pixels, one a
    // lane, and their embedding, one window after the other. For all four side by side the wave would wait for the images fewer times, but
    // the code would not fit the instruction cache beside the rest, which takes longer
    {
        p = params.Load<InputParams>(0u);
        uint4 we[5];
        float4 bias[NT];
        FOR(g, 5) we[g] = featureW8.Load4(RW4 + 1024u * g);
        FOR(n, NT) bias[n] = asfloat(featureW32.Load4(64u * n + 4u * cb));
        static const uint PIXEL[4] = {0u, 5u, 40u, 45u};        // a token's four pixels, from the first one's words
        const uint to = mul24(lane, 5u) + opaqueWord, kept = 4u * lane + opaqueWord;
        const uint token = (mul24(ownY, 80u) + 10u * ownX) + opaqueWord, word = token + (((lane & 16u) >> 3) | ((lane & 32u) >> 5));
        ROLLED(w, 4)
        {
            const int2 first = int2(X0, Y0) + 4 * int2(w & 1u, w >> 1);        // the window's first token
            const bool within = gatherWithin(2 * first);
            int2 pixel = 2 * first + int2(lane & 7u, lane >> 3);
            [branch] if (!within)        // (its token may be mirrored into the picture)
                pixel = 2 * int2(mirror(first.x + int((lane >> 1) & 3u), W), mirror(first.y + int(lane >> 4), H)) + int2(lane & 1u, (lane >> 3) & 1u);
            uint o[5], b[4], rest[4], v[NT];
            gather(pixel, within, ((pixel.y + p.shift.y) & 4) == 0, o);
            FOR(k, 5) FE[to + k] = o[k];
            WAVE_SYNC
            // a pixel's 32 slots are one step of the product, rounded after it: the first 16 that are not zero, then the other four,
            // whose weights share a tile with the other pixels'
            FOR(k0, 4) b[k0] = FE[word + PIXEL[k0]];
            FOR(k1, 4) rest[k1] = select((lane >> 4) == (k1 >> 1 | (k1 & 1u) << 1), FE[token + (PIXEL[k1] + 4u)], 0u);     // (its k is cb / 4)
            FOR(n1, NT)
            {
                float4 y = bias[n1];
                FOR(k2, 4) y = r16(mma(WORD(we, 5u * n1 + 4u), rest[k2], mma(WORD(we, 5u * n1 + k2), b[k2], y)));
                v[n1] = q8(clamp(y, -6.28125, 6.28125));
            }
            FOR(n2, NT) SM[kept + 256u * w + n2] = v[n2];
            WAVE_SYNC
        }
        FOR(w1, 4) FOR(n3, NT) x[w1][n3] = pack16(e4(SM[kept + (256u * w1 + n3)]));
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
            [unroll] for (uint k = 0u; k < LT; k += 2u)
            {
                FOR(n0, NT) e[n0] = mma(WORD(we, n0 * LT + k), low[k], e[n0]);
                FOR(n1, NT) e[n1] = mma(WORD(we, n1 * LT + k + 1u), low[k + 1u], e[n1]);
                FOR(n2, NT) e[n2] = r16(e[n2]);
            }
            FOR(n, NT) SM[to + 4u * n] = q8(e[n]);
            to += UC / 4u;
        }
    }
    WAVE_SYNC
    // (stored without FP8's limit: a value beyond 448 has become a NaN, which no other one can, and the token's norm shows it. Such a wave takes
    // them again; the zero keeps the driver from holding the first ones for it)
#define INPUT(READ, at, zero) FOR(w, WN) FOR(n, NT) x[w][n] = h4(e4(READ(SM[GROUP_AT(w) + 4u * n + zero])) + e4(skb.Load(at + 16u * n + zero)));
#define AS_STORED(v) v
    INPUT(AS_STORED, at[w], 0u)
#elif KIND != 3 && !FRONT
    FOR(w, WN) FOR(n, NT) x[w][n] = pack16(e4(inb.Load(at[w] + 16u * n)));
#endif
    // ------------------------------------------------------------ norm 1, and the bias of what the heads add to
#if EXPAND
    [branch] if (WaveActiveAnyTrue(asuint(norms(x, false, 0u, RES, H1)) > 0x7F800000u))
    {
        INPUT(limited, MIRRORED_AT(w), opaqueZero)
        norms(x, false, opaqueZero, RES, H1);
    }
#else
    norms(x, KIND < 2, 0u, RES, H1);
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
            uint Q[WN][2], o[WN][2];
            uint2 V[WN][2];
            FOR(m, 2)
            {
                float4 q[WN];
                FOR(w, WN) q[w] = 0.0;
                [unroll] for (uint k = 0u; k < NT; k += 2u)
                {
                    FOR(w0, WN) q[w0] = mma(WORD(wq, m * NT + k), H1[w0][k], q[w0]);
                    FOR(w1, WN) q[w1] = mma(WORD(wq, m * NT + k + 1u), H1[w1][k + 1u], q[w1]);
                    FOR(w2, WN) q[w2] = r16(q[w2]);
                }
                FOR(w3, WN) Q[w3][m] = q8(q[w3]);
                FOR(g, NT / 2u) if (HALF(g) == m) wv[g] = FOUR(rw, HB + 512u * NT, g);
                HOLD(FOR(i, NT / 2u) if (HALF(i) == m) keep ^= wv[i].x;)
            }
            // V transposed: rows are the tokens (the keys), columns the head's channels
            FOR(m1, 2)
            {
                float4 v[WN];
                FOR(w, WN) v[w] = 0.0;
                [unroll] for (uint k = 0u; k < NT; k += 2u)
                {
                    if (k > 0u) FOR(w0, WN) v[w0] = r16(v[w0]);
                    FOR(w1, WN) v[w1] = mma(H1[w1][k], WORD(wv, m1 * NT + k), v[w1]);
                    FOR(w2, WN) v[w2] = mma(H1[w2][k + 1u], WORD(wv, m1 * NT + k + 1u), v[w2]);
                }
                FOR(w3, WN) V[w3][m1] = h4(v[w3]);
                FOR(g, NT / 2u) if (HALF(g) == m1) wo[g] = FOUR(rw, HB + 1024u * NT, g);
                if (m1 == 0u) pos = vecAt(rb, HB16);
                HOLD(FOR(i, NT / 2u) if (HALF(i) == m1) keep ^= wo[i].x; if (m1 == 0u) keep ^= asuint(pos.x);)
            }
            // (the scores: rows are the keys (token cb / 2, the next one, and both 8 further), columns the queries, on the
            // relative position bias [query][key])
            float4 score[WN];
            uint2 p[WN];
            FOR(w0, WN) score[w0] = mma(Q[w0][0], Q[w0][0], pos);
            FOR(w1, WN) score[w1] = mma(Q[w1][1], Q[w1][1], score[w1]);
            uint2 e[WN];
            float rc[WN];
            FOR(w2, WN) e[w2] = softmax16(score[w2]);
            columnSums16(e, rc);
            FOR(w3, WN) p[w3] = mul16(e[w3], both16(1.0 / rc[w3]).xx);
            FOR(m2, 2)
            {
                float4 y[WN];
                FOR(w4, WN) y[w4] = f4(mma16(uint4(V[w4][m2], 0u, 0u), uint4(p[w4], 0u, 0u), m4(float4(0.0, 0.0, 0.0, 0.0))));
                FOR(w5, WN) o[w5][m2] = q8(r16(y[w5]));
            }
            rw += HS; rb += 1024u;
            FOR(n, NT)
            {
                FOR(w6, WN) RES[w6][n] = mma(WORD(wo, 2u * n), o[w6][0], r16(RES[w6][n]));
                FOR(w7, WN) RES[w7][n] = mma(WORD(wo, 2u * n + 1u), o[w7][1], RES[w7][n]);
                if (ONE_MORE && (n & 1u) != 0u) { wq[n >> 1] = FOUR(rw, HB, n >> 1); HOLD(keep ^= wq[n >> 1].x;) }
            }
        }
    }
    // ------------------------------------------------------------ norm 2, and the bias of what the MLP adds to
    FOR(wn, WN) FOR(nn, NT) x[wn][nn] = h4(RES[wn][nn]);
    norms(x, false, 17u * UC, RES, H1);
#if KIND == 4
    // Behind the MLP only the head reads the tokens (../l_head.glsl: gates 0, 1, 12, mix 13, 16, 17, covariance 20, 21, 24, feature 4, 5, 8, 9), and
    // only ever the first two of four channels. So half of the 32 rows are left out: a lane has channels cb, cb + 1, cb + 16 and cb + 17, and the
    // weights' rows are in that order, in one row of tiles instead of two (runtime_m_d3d12.cpp layOut)
    float4 HD[WN];
    FOR(wh, WN) HD[wh] = float4(RES[wh][0].xy, RES[wh][1].xy);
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
            uint g[WN][2];
            FOR(m, 2)
            {
                const float4 b = b32[m];
                float4 h[WN];
                FOR(w, WN) h[w] = b;
                [unroll] for (uint k = 0u; k < NT; k += 2u)
                {
                    if (k > 0u) FOR(w0, WN) h[w0] = r16(h[w0]);
                    FOR(w1_, WN) h[w1_] = mma(WORD(w1, m * NT + k), H1[w1_][k], h[w1_]);
                    FOR(w2_, WN) h[w2_] = mma(WORD(w1, m * NT + k + 1u), H1[w2_][k + 1u], h[w2_]);
                }
                uint a8[WN];
                activations(h, a8);
                FOR(w3, WN) g[w3][m] = a8[w3];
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
            FOR(w4, WN) HD[w4] = mma(w2[0].x, g[w4][0], r16(HD[w4]));
            FOR(w5, WN) HD[w5] = mma(w2[0].y, g[w5][1], HD[w5]);
#endif
            FOR(n, NT)
            {
#if KIND != 4
                FOR(w5, WN) RES[w5][n] = mma(WORD(w2, 2u * n), g[w5][0], r16(RES[w5][n]));
                FOR(w6, WN) RES[w6][n] = mma(WORD(w2, 2u * n + 1u), g[w6][1], RES[w6][n]);
#endif
                if (ONE_MORE_CHUNK && (n & 1u) != 0u) { w1[n >> 1] = FOUR(rw, MB, n >> 1); HOLD(keep ^= w1[n >> 1].x;) }
            }
        }
    }
#if KIND == 4
    // ------------------------------------------------------------ the reconstruction's inputs, a pixel a lane
    {
        const uint to = ((ownY << 3) | ownX) * 32u + cb;
        FOR(w, WN) { const uint2 h = h4(HD[w]); FOR(n, 2) HO[(to >> 2) + (32u * (w & 1u) + 256u * (w >> 1) + 4u * n)] = h[n]; }
    }
    WAVE_SYNC
    {
        const HeadParams d = headParams.Load<HeadParams>(0u);
        const int2 pix = int2(X0, Y0) + int2(lane & 7u, lane >> 3);
        const bool inside = X0 >= 0 && Y0 >= 0 && X0 + 8 <= d.size.x && Y0 + 8 <= d.size.y;      // (the same on every lane)
        uint pair[7];
        FOR(k, 7) pair[k] = HO[8u * lane + k];
#define HEAD(c) f16tof32(pair[(c) / 4u] >> (16u * ((c) & 1u)))
        // the sigmoids in binary16. The gates' limits come later (UNORM8); the deviations' arguments stop at -20, and at 20, where the sigmoid is
        // one long since
        const float3 gates = r16(sigmoid(float4(HEAD(0u), HEAD(1u), HEAD(12u), 0.0) * -1.442695)).xyz;
        const uint dev = h4(float4(sigmoid(min(float4(HEAD(20u), HEAD(21u), 0.0, 0.0) * -1.442695, 20.0f * 1.442695f)).xy, 0.0, 0.0)).x;
        const float a = MUL(d.sigma, f16tof32(dev)), b = MUL(d.sigma, f16tof32(dev >> 16));
        const float16_t3 mh = float16_t3(asfloat16(uint16_t(pair[3] >> 16)), asfloat16(uint16_t(pair[4])), asfloat16(uint16_t(pair[4] >> 16)));
        const float3 ex = exp2(ADD(float3(mh), -float(max(max(mh.x, mh.y), mh.z))) * 1.442695);
        const float4 feature = tanhL(MUL(float4(HEAD(4u), HEAD(5u), HEAD(8u), HEAD(9u)), 1.0), true);
        const float corr = tanhL(MUL(HEAD(24u), d.rho).xxxx, false).x;
#define LEAVE { gateOut[pix] = float4(UNORM8(gates), 0.0); mixOut[pix] = float4(UNORM8(ex * (1.0 / ADD(ex.z, ADD(ex.x, ex.y)))), 0.0); \
    covOut[pix] = float4(a * a, b * b, MUL(a, b) * corr, 0.0); featOut[pix] = SNORM8(feature); }
        [branch] if (inside) LEAVE
        else if (all(pix >= 0) && all(pix < d.size)) LEAVE
    }
#else
    // ------------------------------------------------------------ the block output, FP8
    // The limit at FP8's largest value, 448, takes two instructions' time a value; the sum of the squares, which shows that no value of the wave
    // needs it, one
    float4 squares = 0.0;
    FOR(w0, WN) FOR(n0, NT) { RES[w0][n0] = r16(RES[w0][n0]); squares = mad(RES[w0][n0], RES[w0][n0], squares); }
    [branch] if (WaveActiveAnyTrue(asuint((squares.x + squares.y) + (squares.z + squares.w)) > asuint(448.0 * 448.0)))
        FOR(w1, WN) FOR(n1, NT) RES[w1][n1] = clamp(RES[w1][n1], -448.0, 448.0);
    FOR(w, WN)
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
            [unroll] for (uint i = 0u; i < 4u; i += 2u)
            {
                FOR(u0, LT) y[u0] = mma(wm[u0][i], g[i], y[u0]);
                FOR(u1, LT) y[u1] = mma(wm[u1][i + 1u], g[i + 1u], y[u1]);
                FOR(u2, LT) y[u2] = r16(y[u2]);
            }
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
#ifdef M_CHAIN
    flowSignal(lane, group.xy);
#endif
}
