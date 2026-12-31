// Preset K's input stage with every rounding that NVIDIA's code has, on 64-lane waves of AMD's D3D12 driver for RDNA 4: the
// algorithm (INPUT_K_NOTES.md) and the bindings of ../input_k.comp's D3D12 build, one group for 8 x 8 tokens.
//   - a lane is one sub-block of 2 x 2 pixels, and four neighbouring lanes are a token, whose feature they average
//   - the sub-blocks' 3 x 3 texels and their pixels' depth neighbours overlap: the group reads the texels under its 32 x 32
//     pixels once, into shared memory, with what the statistics need of each
//   - the driver fuses and reorders plain sums and products: MUL, ADD and SUB keep a rounding
#define ROUNDED 1
#include "w64.hlsli"
#define MUL(a, b) mad(a, b, asfloat(opaqueZero))
#define ADD(a, b) mad(a, opaqueOne, b)
#define SUB(a, b) mad(b, -opaqueOne, a)
#ifndef LDR
#define LDR 0
#endif
// texels per row of the shared memory: 32 pixels at the smallest upscaling ratio, their neighbours and a texel of rounding
#ifndef ROW
#define ROW 36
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
RWStructuredBuffer<uint2> tokens : register(u6);
Texture2D<float16_t4> histCgTex : register(t7); SamplerState histCgS : register(s7);
static Params p;

groupshared float4 tileC[ROW * ROW];     // exposed Y, Co, Cg and the weight in the average
groupshared float tileK[ROW * ROW];      // logK of that Y
groupshared float tileD[ROW * ROW];      // depth, larger = nearer

static const float KNEE = asfloat(0x3F7FBE88u), INF = asfloat(0x7F800000u);
#if LDR
float logK(float Y) { return mad(Y, 3.0, 1.0); }
#else
float logK(float Y) { const float m = max(Y, 0.0); return MUL(MUL(log2(mad(m, 12.0, 1.0)), asfloat(0x3F317218u)), 1.0 / ADD(m, 1e-6)); }
// the expansion of a stored luma: 1 / (1 - v), logarithmic from the knee; a wave without any luma that high takes the first alone
float4 expandK(float4 v)
{
    const float4 low = 1.0 / (1.0 - v);
    [branch] if (WaveActiveAllTrue(all(v < KNEE))) return low;
    return select(v < KNEE, low, MUL(SUB(exp2(MUL(MUL(ADD(v, asfloat(0x3C4FAE29u)), 9.0), asfloat(0x3FB8AA3Bu))), 1.0), 1.0 / MUL(v, 9.0)));
}
#endif
float2 srgb(float2 v)
{
    const float2 x = saturate(v);
    return select(x > asfloat(0x3B4D2E1Cu), mad(exp2(log2(x) * asfloat(0x3ED55555u)), asfloat(0x3F870A3Du), asfloat(0xBD6147AEu)), x * asfloat(0x414EB852u));
}
// the render texel of a position in output pixels: to the nearest, halves away from zero (0x3EFFFFFF: the float below 0.5)
float4 nearest(float4 at, float4 scale, float4 offset)
{
    const float4 x = ADD(mad(at, scale, -0.5), offset);
    return trunc(x + select(x < 0.0, asfloat(0xBEFFFFFFu), asfloat(0x3EFFFFFFu)));
}
int2 texel(float2 v, int2 origin, int2 size) { return int2(min(max(v, 0.0) + float2(origin), float2(origin + size))); }

[WaveSize(64)] [numthreads(256, 1, 1)]
void d4r_entry(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    lanes(group.xy);
    p = p_buf.Load<Params>(0);
    const bool displayMv = (p.flags & 4u) != 0u;
    // Morton order: the lane's lowest bits are the sub-block, then the token
    const uint2 sub = uint2(index & 1u, (index >> 1) & 1u);
    const uint2 tok = group.xy * 8u + uint2(((index >> 2) & 1u) | ((index >> 3) & 2u) | ((index >> 4) & 4u), ((index >> 3) & 1u) | ((index >> 4) & 2u) | ((index >> 5) & 4u));

    // ------------------------------------------------------------ 1. the texels under the group's pixels
    const float2 g0 = float2(group.xy * 32u);
    const float4 ends = nearest(float4(g0 + 0.5, g0 + 31.5), p.out2rnd.xyxy, p.rndOffs.xyxy);
    const float2 t0 = ends.xy - 1.0;
    const int2 size = int2(ends.zw - ends.xy) + 3;
    const float rw = 1.0 / float(size.x);
    const float negate = (p.flags & 2u) != 0u ? -1.0 : 1.0;          // regular depth: larger = farther
    [loop] for (int i = int(index); i < size.x * size.y; i += 256)
    {
        const float row = floor((float(i) + 0.5) * rw), column = float(i) - row * float(size.x);
        const float2 g = t0 + float2(column, row);
        const uint at = uint(row * float(ROW) + column);
        const float3 rgb = MUL(p.expo, max(colorTex.Load(int3(texel(g, p.colOrigin, p.colSize), 0)).rgb, 0.0));
        const float Y = mad(rgb.b, 0.25, mad(rgb.r, 0.25, 0.5 * rgb.g));
        const float2 chroma = float2(mad(rgb.b, -0.5, 0.5 * rgb.r), mad(rgb.b, -0.25, mad(rgb.r, -0.25, 0.5 * rgb.g)));
        tileC[at] = float4(Y, chroma, max(1.0 / ADD(Y, 1.0), p.minW));
        tileK[at] = logK(Y);
        [branch] if (!displayMv) tileD[at] = negate * depthTex.Load(int3(texel(g, p.depOrigin, p.depSize), 0)).r;
    }
    GroupMemoryBarrierWithGroupSync();

    // ------------------------------------------------------------ 2. the four pixels' motion, from the nearest diagonal depth neighbour
    const float2 X = float2(tok * 4u + sub * 2u);
    const float4 pc = float4(X.x + 0.5, X.x + 1.5, X.y + 0.5, X.y + 1.5);                // the two columns and rows of pixel centres
    const float4 n = nearest(pc, p.out2rnd.xxyy, p.rndOffs.xxyy);
    const float kInverted = (p.flags & 2u) != 0u ? 0.0 : 0.001, kRegular = (p.flags & 2u) != 0u ? 0.001 : 0.0;
    float2 dq[4], q[4];
    float2 lowest = float2(1.0, 1.0), highest = float2(0.0, 0.0);
    [unroll] for (uint j = 0; j < 4; ++j)
    {
        const float2 centre = float2(pc[j & 1], pc[2 + (j >> 1)]);
        float2 at = centre - 0.5;                      // display-resolution vectors belong to the pixel itself
        [branch] if (!displayMv)
        {
            at = float2(n[j & 1], n[2 + (j >> 1)]);
            const float2 r = at - t0 - 1.0;
            const uint di = uint(r.y * float(ROW) + r.x);
            const float d0 = tileD[di + ROW + 1], dmm = tileD[di], dpm = tileD[di + 2], dmp = tileD[di + 2 * ROW], dpp = tileD[di + 2 * ROW + 2];
            // (one of the two factors is 0: the reference fuses the product with regular depth, and rounds it with inverted depth)
            const float edge = mad(d0, kRegular, mad(max(dmm + dpp, dpm + dmp), 0.5, -MUL(d0, kInverted)));
            const float most = max(max(dmm, dpm), max(dmp, dpp));
            const bool mm = dmm == most, up = mm || dpm == most, left = up ? mm : dmp == most, away = d0 < edge + min(most - edge, 0.0);
            at += float2(away ? (left ? -1.0 : 1.0) : 0.0, away ? (up ? -1.0 : 1.0) : 0.0);
        }
        dq[j] = MUL(p.mvScale, motionTex.Load(int3(texel(at, p.mvOrigin, p.mvSize), 0)).xy + p.mvOffs);
        q[j] = ADD(centre, dq[j]);
        const float2 qv = q[j] * p.invValid;
        lowest = min(lowest, qv); highest = max(highest, qv);
    }
    const bool invalid = (p.flags & 1u) != 0u || any(lowest < 0.0) || any(highest > 1.0);

    // ------------------------------------------------------------ the history's colour there, and the previous token feature at one of them
    float3 h[4];
    { [unroll] for (uint j = 0; j < 4; ++j) { const float2 uv = place21(q[j] * p.invHist); h[j] = float3(histTex.SampleLevel(histS, uv, 0.0).rg, histCgTex.SampleLevel(histCgS, uv, 0.0).r); } }
    const float2 dqr = sub.y != 0u ? (sub.x != 0u ? dq[2] : dq[0]) : (sub.x != 0u ? dq[3] : dq[1]);
    const float4 seen = featTex.SampleLevel(featS, place21(ADD((float2(tok) + 0.5) * 4.0, dqr) * p.tok2uv), 0.0);

    // ------------------------------------------------------------ 3. the 3 x 3 texels around the sub-block's centre
    const float4 c0 = nearest(float4(X + 1.0, 0.0, 0.0), float4(p.out2rnd, 0.0, 0.0), float4(p.rndOffs, 0.0, 0.0));
    const float2 first = c0.xy - t0 - 1.0;
    const uint ci = uint(first.y * float(ROW) + first.x);
    float3 S = float3(0.0, 0.0, 0.0), lo, hi;           // (nothing but broken texels: the range is no number, the mismatch 1)
    [unroll] for (uint y = 0; y < 3; ++y) [unroll] for (uint x = 0; x < 3; ++x)
    {
        const float4 c = tileC[ci + y * ROW + x];
#if LDR
        S = ADD(c.xyz, S);
#else
        S = mad(c.www, c.xyz, S);
#endif
        const float3 L = MUL(c.xyz, tileK[ci + y * ROW + x]);
        lo = x + y == 0u ? L : min(lo, L); hi = x + y == 0u ? L : max(hi, L);
    }
    const float3 mean = MUL(S, asfloat(0x3DE38E39u));
#if LDR
    const float3 average = mean;
#else
    const float3 average = MUL(mean, 1.0 / max(SUB(1.0, mean.x), p.minW));
#endif
    const float3 A = MUL(average, logK(average.x)), range = hi - lo, inside = 0.5 * range, scale = 1.0 / mad(range, 8.0, 1.0);

    // ------------------------------------------------------------ 4. how far the history lies outside of them
#if !LDR
    const float4 E = expandK(float4(h[0].x, h[1].x, h[2].x, h[3].x));
#endif
    float mismatch = 0.0, luma[4];
    { [unroll] for (uint j = 0; j < 4; ++j)
    {
#if LDR
        const float3 l = h[j];
#else
        const float3 l = MUL(MUL(h[j], E[j]), p.expoRatio);
#endif
        luma[j] = l.x;
        const float3 d = MUL(max(abs(SUB(A, MUL(l, logK(l.x)))) - inside, 0.0), scale);
        mismatch = ADD(min(mad(d.z, 0.5, mad(d.x, 2.0, 0.5 * d.y)), 1.0), mismatch);
    } }
    mismatch *= 0.25;

    // ------------------------------------------------------------ the sub-block's four values
    const float2 at = float2(sub.y != 0u ? n.x : n.y, sub.x != 0u ? n.w : n.z) - t0;
    const float now = tileC[uint(at.y * float(ROW) + at.x)].x;
    const float before = invalid ? now : sub.y != 0u ? (sub.x != 0u ? luma[2] : luma[0]) : (sub.x != 0u ? luma[3] : luma[1]);
    const float2 both = float2(now, before);
#if LDR
    const float2 t = MUL(p.expoIn, MUL(both, 1.0 / max(1.0 - both, 0.2)));
#else
    const float2 t = MUL(p.expoIn, both);
#endif
    const float2 lumas = srgb(MUL(t, max(1.0 / ADD(t, 1.0), p.minW)));
    // the token's average of the feature's channel of this sub-block: lanes (0 + 3) + (1 + 2)
    float4 f = invalid ? float4(0.0, 0.0, 0.0, 0.0) : seen;
    f = f + QuadReadAcrossDiagonal(f);
    f = f + QuadReadAcrossX(f);
    float feature = 0.25 * (sub.y != 0u ? (sub.x != 0u ? f.w : f.z) : (sub.x != 0u ? f.y : f.x));
    feature = abs(feature) < INF ? feature : 0.0;
    mismatch = !invalid && abs(mismatch) < INF ? mismatch : 0.0;
    tokens[(tok.y * uint(p.tokW) + tok.x) * 4u + (index & 3u)] = h4(float4(lumas, feature, mismatch));
}
