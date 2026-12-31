// ../post_m64.comp for AMD's D3D12 driver: preset M's and L's reconstruction for a 64-lane wave, a lane two pixels of a column.
// That file describes the method. Against it:
//   - the driver truncates f32 to binary16 in casts: a texel's values get half a place first, and its weights go through AGS's
//     conversion, which rounds, so that the colours have the weights of the sum they are divided by. The history's store truncates
//     as well, as the exact set's and NVIDIA's do, and a picture at rest gets darker. PostParams.historyUp ([DLSS] RoundHistory)
//     rounds it (windows-m-tuning.md has the numbers);
//   - PRESET_L is preset L's, as there;
//   - the picture goes to a buffer (PostParams.hiSize.x words a row), as on Vulkan, where the exact set has an image.
#include "w64.hlsli"
struct PostParams {
    int2 colOrigin, hiSize, rndSize;
    float2 hi2rnd, rndOffs, invRnd;
    float gain;
    uint reset;
    float expo, expoPrev;
    int2 mvSize;
    float2 mvScale, mvOffs;
    float sigma;
    float2 rcpHi;       // 1 / hiSize as an RTX card has it (rtx_rcp.h)
    int2 mvOrigin;      // of the motion's rectangle in the game's texture
    uint historyUp;     // added to the history's bits as it is stored: 0, or half a step of binary16 (0x1000), which rounds it
};
#ifndef DISPLAY_MV
#define DISPLAY_MV 1
#endif
#ifndef PRESET_L
#define PRESET_L 0
#endif
#define TAPS (PRESET_L ? 4u : 3u)       // texels each way under a pixel's Gaussians
#define QUADS ((TAPS * TAPS + 1u) / 2u)  // two rows' weights of them, by fours
#ifndef LDR
#define LDR 0
#endif
#ifndef TILE_W
#define TILE_W 10
#endif
#ifndef TILE_H
#define TILE_H 10
#endif
#if TILE_W * TILE_H > 256
#error "the tile fill assumes at most two tile entries per thread"
#endif
ByteAddressBuffer params : register(t0);
Texture2D<float4> colorTex : register(t1);
Texture2D<float4> mixTex : register(t2);
Texture2D<float4> gateTex : register(t3);
Texture2D<float16_t4> histTex : register(t5);
Texture2D<float4> mvATex : register(t6);
Texture2D<float4> mvBTex : register(t7);
Texture2D<float16_t4> mvCTex : register(t8);
Texture2D<float4> motionTex : register(t12);
SamplerState histSampler : register(s5);
SamplerState mvCSampler : register(s8);
RWTexture2D<float4> histOut : register(u9);     // rgba16f
RWTexture2D<float4> halfOut : register(u10);    // rgb10_a2
#if ROWS_FLOW       // in turns with the downsample, without a barrier
globallycoherent
#endif
RWByteAddressBuffer packedOut : register(u11);
#if ROWS_FLOW
globallycoherent RWByteAddressBuffer rowsDone : register(u13);
#define ROWS_BUFFER rowsDone
#include "rows64.hlsli"
#endif
static PostParams p;
#include "head_m64.hlsli"

static const uint TEXELS = TILE_W * TILE_H;
// a render texel in binary16 pairs. TA: colour and the first weight; TB: the second weight, the gates; TC: the
// exponent's three factors
groupshared uint2 TA[TEXELS], TB[TEXELS], TC[TEXELS];
uint pack2(float2 v) { v = asfloat(asuint(v) + 0x1000u); return f32tof16(v.x) | (f32tof16(v.y) << 16); }
uint2 packTile(float4 v) { return uint2(pack2(v.xy), pack2(v.zw)); }
float16_t4 halves(uint2 w) { return asfloat16(uint16_t4(uint16_t(w.x), uint16_t(w.x >> 16), uint16_t(w.y), uint16_t(w.y >> 16))); }

static const float INF = asfloat(0x7f800000u);
#if LDR
// display-referred colour: no exposure, no compression
static const float PACK = 1.0;
float3 mapped(float3 c) { return c; }
float3 pack(float3 m) { return m; }
float3 unpack(float3 v) { return v; }
#else
static const float G = 0.30103 * 0.36, PACK = 0.4081632490158081;
float3 mapped(float3 c) { return mad(c, 100.0, 1.0); }
float3 pack(float3 m) { return log2(m) * G; }
float3 unpack(float3 v) { return exp2(max(v * (3.3219281 / 0.36), 1e-4 * 3.3219281 / 0.36)); }
#endif
float3 fetchHistory(float x, float y) { return float3(histTex.SampleLevel(histSampler, float2(x, y), 0.0).rgb); }

// the previous result at q (pixels), five bilinear taps of a Catmull-Rom filter
float3 history(float2 q, float2 inv)
{
    const float2 base = floor(q - 0.5) + 0.5, t = q - base;
    const float2 h = 0.5 * mad(-t, t, t), w3 = -h * t, w0 = mad(h, t, -h), w12 = h + 1.0;
    const float2 w2 = t * mad(t, mad(t, -1.5, 2.0), 0.5);
    const float2 mid = place21(mad(w2, 1.0 / w12, base) * inv), lo = (base - 1.0) * inv, hi = (base + 2.0) * inv;
    const float2 n = w12 * (1.0 / mad(-h.x, h.y, 1.0));     // (the five weights' sum: 1 without the four corners)
    const float a = w0.x * n.y, b = w0.y * n.x, c = w12.x * n.y, d = w3.y * n.x, e = w3.x * n.y;
    return mad(fetchHistory(hi.x, mid.y), e, mad(fetchHistory(mid.x, hi.y), d, mad(fetchHistory(mid.x, mid.y), c,
           mad(fetchHistory(mid.x, lo.y), b, fetchHistory(lo.x, mid.y) * a))));
}

[WaveSize(64)] [numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint li : SV_GroupIndex)
{
#if ROWS_FLOW
    group.y += turn.row;
#endif
    p = params.Load<PostParams>(0u);
    const int2 lid = int2(li & 15u, li >> 4), gid = int2(group.xy) * int2(16, 8) + lid;
    const int2 origin = int2(p.hi2rnd * float2(16 * int2(group.xy))) - 2, last = p.rndSize - 1;
#if LDR
    const float e1 = 1.0, e2 = 1.0;
#else
    const float e1 = p.expo == 0.0 ? 1.0 : p.expo, e2 = p.expoPrev == 0.0 ? 1.0 : p.expoPrev;
#endif
    [unroll] for (uint e = 0u; e < (TEXELS + 127u) / 128u; ++e)
    {
        const uint te = e * 128u + li;
        [branch] if (te < TEXELS)
        {
            const int2 t = clamp(origin + int2(te % TILE_W, te / TILE_W), 0, last);
            const float3 c = e1 * colorTex.Load(int3(p.colOrigin + t, 0)).rgb;
            float3 l;
            [unroll] for (int k = 0; k < 3; ++k) l[k] = c[k] > -INF ? min(c[k], 32752.0) : 0.0;
#if !LDR
            l = log2(max(mad(l, 100.0, 1.0), 1e-4)) * G;
#endif
            const float4 g = gateTex.Load(int3(t, 0)), m = mixTex.Load(int3(t, 0));
            TA[te] = packTile(float4(l, g.w));
            TB[te] = packTile(float4(m.x, g.xyz));
            TC[te] = packTile(float4(headCov(m, p.sigma) * float3(-0.721325, -0.721325, -1.44265), 0.0));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // y0 is even; the odd row takes the even row's texel rows
    const int y0 = 2 * gid.y;
    const float2 posx = mad(float2(gid.x, y0) + 0.5, p.hi2rnd, p.rndOffs);
    const float posy[2] = {posx.y, mad(float(y0) + 1.5, p.hi2rnd.y, p.rndOffs.y)};
    const float2 cell = floor(posx - 0.5), d0 = (cell + 0.5) - posx;
    const float d1 = (cell.y + 0.5) - posy[1];
    const int2 first = int2(cell) - origin - 1;
    const uint k0 = uint(first.y * TILE_W + first.x) & 0xffu;
    float16_t4 s0[2] = {(float16_t4)0, (float16_t4)0}, s1[2] = {(float16_t4)0, (float16_t4)0};
    float W[2] = {0.0, 0.0};
    // the texels' weights, a pair for the two rows, and their sums; then to binary16, four at once
    float weight[QUADS * 4u];
    [unroll] for (uint z = 0u; z < QUADS * 4u; ++z) weight[z] = 0.0;
    [unroll] for (uint i0 = 0u; i0 < TAPS; ++i0)
    {
        const float dx = d0.x + (float(i0) - 1.0), sq = dx * dx;
        [unroll] for (uint j = 0u; j < TAPS; ++j)
        {
            const uint2 c = TC[k0 + (j * TILE_W + i0)];
            const float2 cxy = unhalf(c.x);
            const float ex = sq * cxy.x, ey = dx * f16tof32(c.y);
            const float dy[2] = {d0.y + (float(j) - 1.0), d1 + (float(j) - 1.0)};
            [unroll] for (uint r = 0u; r < 2u; ++r) { const float w = exp2(mad(dy[r], mad(dy[r], cxy.y, ey), ex)); W[r] += w; weight[2u * (i0 * TAPS + j) + r] = w; }
        }
    }
    uint2 w16[QUADS];
    [unroll] for (uint n = 0u; n < QUADS; ++n) w16[n] = h4(float4(weight[4u * n], weight[4u * n + 1u], weight[4u * n + 2u], weight[4u * n + 3u]));
    [unroll] for (uint i = 0u; i < TAPS; ++i) [unroll] for (uint j = 0u; j < TAPS; ++j)
    {
        const uint k = k0 + (j * TILE_W + i), at = i * TAPS + j, pair = (at & 1u) != 0u ? w16[at >> 1].y : w16[at >> 1].x;
        const float16_t4 t0 = halves(TA[k]), t1 = halves(TB[k]);
        const float16_t2 w = asfloat16(uint16_t2(uint16_t(pair), uint16_t(pair >> 16)));
        [unroll] for (uint r = 0u; r < 2u; ++r) { s0[r] = mad(w[r], t0, s0[r]); s1[r] = mad(w[r], t1, s1[r]); }
    }
    const float2 size = float2(p.hiSize), inv2 = 2.0 / size, invSize = p.rcpHi;
    const bool reset = p.reset != 0u, insideX = gid.x < p.hiSize.x;
    const float ratio = e1 / e2;
    float3 sum = 0.0;
    [unroll] for (uint r = 0u; r < 2u; ++r)
    {
        const float4 a0 = float4(s0[r]), a1 = float4(s1[r]);
        const int2 pix = int2(gid.x, y0 + int(r));
        const float2 centre = float2(pix) + 0.5, pos = float2(posx.x, posy[r]);
        const int2 near = int2(pos);
        const float inv = 1.0 / W[r];
        const float3 cur = inv * a0.rgb;
        // the two most likely of the three motion candidates (A, C, B)
        float2 mvA, mvB, mvC;
        bool displayMv = false;
#if DISPLAY_MV
        [branch] if (p.mvSize.x > 0)
        {
            // (kept in this order of products, which a zero that the driver does not know preserves: for every third pixel of 3 / 2 the
            // output's size the result is a whole number, and a last place less is the texel before)
            const int2 t = int2(mad(centre, invSize, asfloat(group.x >> 31)) * float2(p.mvSize));
            mvA = p.mvScale * (motionTex.Load(int3(p.mvOrigin + clamp(t, 0, p.mvSize - 1), 0)).xy + p.mvOffs);
            mvB = mvA; mvC = mvA; displayMv = true;
        }
        else
#endif
        {
            mvA = mvATex.Load(int3(near, 0)).xy; mvB = mvBTex.Load(int3(near, 0)).xy;
            mvC = float2(mvCTex.SampleLevel(mvCSampler, place21(clamp(pos, 0.5, float2(p.rndSize) - 0.5) * p.invRnd), 0.0).xy);
        }
        const float wa = a0.w, wc = a1.x, wb = W[r] - wa - wc;
        const bool s1st = wa < wc;
        const float2 v1 = s1st ? mvC : mvA;
        float2 v2 = s1st ? mvA : mvC;
        const float x1 = max(wa, wc), y1 = min(wa, wc);
        if (y1 < wb) v2 = mvB;
        const float y2 = max(y1, wb);
        const bool s2nd = x1 < y2;
        const float2 big = s2nd ? v2 : v1, small = s2nd ? v1 : v2;
        const float k1 = saturate(mad(max(x1, y2) * inv, 1.1, -0.05)), k2 = saturate(mad(min(x1, y2) * inv, 1.1, -0.05));
        float b2 = k2 / (k1 + k2);
        if (b2 < 1.0 / 255.0) b2 = 0.0;
        // the previous result there, or the frame's own colour where there is none
        const float2 q1 = centre + big, q2 = centre + small;
#define OUT(q) (reset || max(abs(mad(q.x, inv2.x, -1.0)), abs(mad(q.y, inv2.y, -1.0))) > 1.0)
        const bool out1 = OUT(q1), out2 = OUT(q2);
        const bool second = b2 > 0.0 && !displayMv && any(big != small);
        float3 h1 = history(q1, invSize), h2 = h1;
        [branch] if (second) h2 = history(q2, invSize);
#if PRESET_L        // L blends in linear light
        float seen = h1.z + h2.z;
        h1 = unpack(h1); h2 = unpack(h2);
#endif
        [branch] if (out1 || (second && out2))
        {
            float3 own = mapped(e2 * colorTex.Load(int3(p.colOrigin + clamp(near, 0, last), 0)).rgb);
#if !LDR && !PRESET_L
            own = pack(max(own, 1e-4));
#endif
            if (out1) h1 = own;
            if (second ? out2 : out1) h2 = own;
        }
        const float3 kept = mad(h2 - h1, b2, h1);
#if PRESET_L
        float3 hist = kept;
        seen += kept.z;
#else
        const float seen = kept.z;
        float3 hist = unpack(kept);
#endif
#if !LDR
        hist = mad(hist, ratio, 1.0 - ratio);
#endif
        const float3 lin = unpack(cur);
        // this frame's colour where a motion vector is not a number. unpack makes a number of it, hence seen
        if (!(abs(hist.x + hist.y + seen) < INF)) hist = lin;
        const float g0 = saturate(p.gain * a1.y);
        const float2 gg = a1.zw * inv, gate = mad(g0, 1.0 - gg, gg);
        const float3 diff = lin - hist, outA = mad(diff, gate.x, hist), outB = mad(diff, gate.y, hist);
        const float3 top = float3(2047.0, 2047.0, 1023.0);
        const uint3 u = uint3(clamp(mad(pack(outB), PACK * top, 0.5), 0.0, top));
        [branch] if (insideX && pix.y < p.hiSize.y)
        {
            histOut[pix] = float4(asfloat(asuint(pack(outA)) + p.historyUp), 0.0);
            packedOut.Store(4u * uint(pix.y * p.hiSize.x + pix.x), u.r | (u.g << 11) | (u.b << 22));
            sum += outA;
        }
    }
    // the half-resolution mean of the new history, over the pixels that exist
    const float3 both = sum + QuadReadAcrossX(sum);
    [branch] if ((lid.x & 1) == 0 && insideX && y0 < p.hiSize.y)
    {
        const float n = (y0 + 1 < p.hiSize.y ? 2.0 : 1.0) * (gid.x + 1 < p.hiSize.x ? 2.0 : 1.0);
        halfOut[int2(gid.x, y0) >> 1] = float4(CODE10(pack(both * (1.0 / n)), PACK) * (1.0 / 1023.0), 0.0);
    }
#if ROWS_FLOW
    rowSignal(group.y, li);
#endif
}
