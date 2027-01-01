// ../front_m64.comp for AMD's D3D12 driver: preset M's stages around the network, a 64-lane wave per block of 4x4 tokens
// (8x8 render pixels), a pixel a lane. STAGE 0 is the input stage (the features, gather_m64.hlsli, and their embedding),
// STAGE 1 the expansion of the last tokens and the reconstruction's per-pixel inputs (head_m64.hlsli). Its matrices are
// re-tiled by the runtime (runtime_m_d3d12.cpp layOut), 256 bytes [n16][k16] a tile.
#include "w64.hlsli"
#if STAGE == 0
struct InputParams {
    int2 size, shift, tok;
    float2 jitter, prevJitter, mvScale, mvOffs, rnd2hi, hi2rnd, hiSize;
    float changeScale, changeGain;
    uint depthFlag, reset, frame;
    float expo, expoPrev;
    float2 halfInv, renderInv;
    uint displayMv;
    int2 mvMax;
    float2 mvPix;
    int2 colOrigin, mvOrigin, depOrigin;        // of the frame's rectangles in the game's textures
};
ByteAddressBuffer params : register(t0);
Texture2D<float4> colorTex : register(t1);
Texture2D<float4> motionTex : register(t2);
Texture2D<float4> depthTex : register(t3);
Texture2D<float16_t4> prevMvTex : register(t4);
Texture2D<float4> halfTex : register(t5);
Texture2D<float4> featTex : register(t6);
SamplerState prevMvSampler : register(s4);
SamplerState halfSampler : register(s5);
SamplerState featSampler : register(s6);
RWTexture2D<float16_t4> mvAOut : register(u7);
RWTexture2D<float16_t4> mvBOut : register(u8);
RWTexture2D<float16_t4> mvCOut : register(u9);
ByteAddressBuffer w8 : register(t10);           // [4][5] tiles, four side by side (w64.hlsli RW4)
ByteAddressBuffer w32 : register(t11);          // the bias, 16 equal rows of 64
ByteAddressBuffer noise : register(t12);
RWByteAddressBuffer outTokens : register(u13);  // the tokens, 64 channels
#define HOLD_IN outTokens
static InputParams p;
static const uint KT = 5u, NT = 4u;
#include "gather_m64.hlsli"
#else
struct ExpandParams {
    int2 size;
    int tokW;
    uint reset;
    float2 rndOffs, rnd2hi, hiSize, histOffs;
    float sigma, rho;
    float2 renderInv;
};
ByteAddressBuffer params : register(t0);
Texture2D<float4> motionTex : register(t1);
Texture2D<float4> featTex : register(t2);
SamplerState featSampler : register(s2);
RWTexture2D<float4> featOut : register(u3);
RWTexture2D<float4> gateOut : register(u4);
RWTexture2D<float4> mixOut : register(u5);
ByteAddressBuffer tokens : register(t7);
ByteAddressBuffer w8 : register(t8);            // [5][4] tiles, four side by side (w64.hlsli RW4)
ByteAddressBuffer w32 : register(t9);           // the bias, 16 equal rows of 80
#include "head_m64.hlsli"
static const uint KT = 4u, NT = 5u;
#undef HOLD         // (the stage writes no raw buffer)
#define HOLD(x) [branch] if (opaqueZero != 0u) { uint keep = 0u; x featOut[uint2(0u, 0u)] = asfloat(keep); }
#endif
groupshared uint SM[16 * 20];       // the 16 tokens' 4 x 20 features, or the expansion's values, FP8

[WaveSize(64)] [numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    lanes(group.xy);
    uint b[KT];
#if STAGE == 0
    p = params.Load<InputParams>(0u);
    const int2 block = 8 * int2(group.xy) - p.shift;
    {
        uint o[5];
        gather64(block, o);
        // (the 20 words of a token's four pixels lie 4 apart, those of the four tokens of a row in between)
        const uint to = (((lane >> 1) & 3u) + 20u * (lane & 1u)) + (mul24(lane & 56u, 5u) + opaqueWord);
        FOR(k, 5) SM[to + 4u * k] = o[k];
    }
    WAVE_SYNC
    { const uint from = mul24(col & 12u, 20u) + (col & 3u) + cb; FOR(k, KT) b[k] = SM[from + 16u * k]; }
#else
    const ExpandParams p = params.Load<ExpandParams>(0u);
    const uint2 t = 4u * group.xy + uint2(col & 3u, col >> 2);
    { const uint4 v = 0u; const uint at = (t.y * uint(p.tokW) + t.x) * 64u + cb; FOR(k, KT) b[k] = tokens.Load(at + 16u * k); }
#endif
    // (all asked for at once: the driver would wait for each bias where it is used)
    uint4 w[KT * NT / 4u];
    float4 bias[NT];
    { FOR(g, KT * NT / 4u) w[g] = w8.Load4(RW4 + 1024u * g); }
    { FOR(n, NT) bias[n] = asfloat(w32.Load4(64u * n + 4u * cb)); }
    HOLD(FOR(g, KT * NT / 4u) keep ^= w[g].x; FOR(n, NT) keep ^= asuint(bias[n].x);)
#if STAGE == 0
    uint v[NT];
#endif
    FOR(n, NT)
    {
        float4 y = bias[n];
        FOR(k, KT) y = mma(WORD(w, n * KT + k), b[k], y);
#if STAGE == 0
        v[n] = q8(clamp(y, -6.28125, 6.28125));
#else
        SM[col * 20u + (4u * n + cb / 4u)] = q8sat(y);
#endif
    }
#if STAGE == 0
    const int2 t0 = block >> 1;                 // the block's first token
    const uint at = (mul24(col & 12u, 16u * uint(p.tok.x)) + 64u * (col & 3u) + cb) + 64u * uint(t0.y * p.tok.x + t0.x);
    [branch] if (and(all(t0 >= 0), all(t0 + 4 <= p.tok))) { FOR(n, NT) outTokens.Store(at + 16u * n, v[n]); }
    else
    {
        const int2 t = t0 + int2(col & 3u, col >> 2);
        FOR(n, NT) v[n] = pinned(v[n]);
        if (t.x >= 0 && t.y >= 0 && t.x < p.tok.x && t.y < p.tok.y) FOR(n, NT) outTokens.Store(at + 16u * n, v[n]);
    }
#else
    const uint px = lane & 7u, py = lane >> 3, slot = (((py >> 1) * 4u + (px >> 1)) * 4u + (py & 1u) * 2u + (px & 1u)) * 5u;
    WAVE_SYNC
    float4 v[5];
    { FOR(k, 5) v[k] = e4(SM[slot + k]); }
    const int2 at = 8 * int2(group.xy) + int2(px, py);
    if (at.x >= p.size.x || at.y >= p.size.y) return;
    // values: 0, 1, 10 gates; 2..5 feature; 6..9 its blend; 11..13 mix; 14, 15, 16 covariance
    const float K = 1.442695;
    const float3 gates = r16(1.0 / (exp2(float4(v[0].xy, v[2].z, 0.0) * -K) + 1.0)).xyz, m = float3(v[2].w, v[3].xy), ex = exp2((m - max(max(m.x, m.y), m.z)) * K);
    const float2 mix2 = ex.xy * (1.0 / (ex.x + ex.y + ex.z)), dev = rsqrt(exp2(v[3].zw * -K) + 1.0);
    STORE_HEAD(at, gates, mix2, dev, 1.0 / (exp2(v[4].x * (p.rho * -2.0 * K)) + 1.0))
    // the recurrent feature: the new value and its reprojected history
    const float2 f = mad(float2(at) + 0.5 - p.rndOffs, p.rnd2hi, motionTex.Load(int3(at, 0)).xy), ih = 2.0 / p.hiSize, size = float2(p.size);
    float4 hist = featTex.SampleLevel(featSampler, place21(clamp(mad(f, size / p.hiSize, p.histOffs) * p.renderInv, 0.5 * p.renderInv, (size - 0.5) * p.renderInv)), 0.0);
    if (p.reset != 0u || !(max(abs(mad(f.x, ih.x, -1.0)), abs(mad(f.y, ih.y, -1.0))) <= 1.0)) hist = 0.0;
    const uint2 now2 = tanh16(float4(v[0].zw, v[1].xy)), gate2 = tanh16(0.5 * float4(v[1].zw, v[2].xy));
    const float4 now = float4(unhalf(now2.x), unhalf(now2.y)), gate = r16(mad(float4(unhalf(gate2.x), unhalf(gate2.y)), 0.5, 0.5));
    featOut[at] = SNORM8(mad(now - hist, gate, hist));
#endif
}
