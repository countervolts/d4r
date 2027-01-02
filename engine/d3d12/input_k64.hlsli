// Preset K's input stage for 64-lane waves: what its two forms share. input_k64.hlsl is a stage of its own, front_k64.hlsli stands inside of
// the network's first layer. (The includer has w64.hlsli)
#include "nearest_k.hlsli"
#define MUL(a, b) mad(a, b, asfloat(opaqueZero))
#define ADD(a, b) mad(a, opaqueOne, b)
#define SUB(a, b) mad(b, -opaqueOne, a)
#ifndef LDR
#define LDR 0
#endif
struct Params
{
    float2 out2rnd, rndOffs, mvScale, mvOffs, invHist, invValid, tok2uv;
    int2 colOrigin, colSize, depOrigin, depSize, mvOrigin, mvSize;
    int tokW;
    uint flags;
    float expo, expoIn, expoRatio, minW;
};
ByteAddressBuffer p_buf : register(t0);
Texture2D<float4> colorTex : register(t1);
Texture2D<float16_t4> histTex : register(t2);   SamplerState histS : register(s2);    // (filtered in binary16, as an RTX card does)
Texture2D<float4> motionTex : register(t3);
Texture2D<float4> depthTex : register(t4);
Texture2D<float16_t4> featTex : register(t5);   SamplerState featS : register(s5);
Texture2D<float16_t4> histCgTex : register(t7); SamplerState histCgS : register(s7);
#if K_CHAIN
globallycoherent                                  // (the output stage does not wait for a barrier then)
#endif
RWByteAddressBuffer nearest_b : register(u8);    // (nearest_k.hlsli)
static Params p;

static const float KNEE = asfloat(0x3F7FBE88u), INF = asfloat(0x7F800000u);
#if LDR
float logK(float Y) { return mad(Y, 3.0, 1.0); }
#else
float logK(float Y) { const float m = max(Y, 0.0); return MUL(MUL(log2(mad(m, 12.0, 1.0)), asfloat(0x3F317218u)), 1.0 / ADD(m, 1e-6)); }
#endif
float2 srgb(float2 v)
{
    const float2 x = saturate(v);
    return select(x > asfloat(0x3B4D2E1Cu), mad(exp2(log2(x) * asfloat(0x3ED55555u)), asfloat(0x3F870A3Du), asfloat(0xBD6147AEu)), x * asfloat(0x414EB852u));
}
