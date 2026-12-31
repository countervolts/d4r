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
Texture2D<float16_t4> gateTex : register(t3);   // (a code of 8 bits in binary16: what rounding the f32 gives)
Texture2D<float16_t4> histTex : register(t5);
Texture2D<float16_t4> mvATex : register(t6);
Texture2D<float16_t4> mvBTex : register(t7);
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
// a render texel in binary16 pairs. TA: colour and motion C's weight; TB: the gates and motion A's weight; TC: the
// exponent's three factors
groupshared uint2 TA[TEXELS], TB[TEXELS], TC[TEXELS];
uint pack2(float2 v) { v = asfloat(asuint(v) + 0x1000u); return f32tof16(v.x) | (f32tof16(v.y) << 16); }
uint2 packTile(float4 v) { return uint2(pack2(v.xy), pack2(v.zw)); }
uint bits(float16_t2 v) { const uint16_t2 b = asuint16(v); return uint(b.x) | (uint(b.y) << 16); }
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

// a pixel's results: the history, and the picture's 11, 11 and 10 bits in a word
void store(int2 pix, uint place, float3 outA, uint3 code)
{
    [branch] if (p.historyUp != 0u) histOut[pix] = float4(asfloat(asuint(pack(outA)) + p.historyUp), 0.0);
    else histOut[pix] = float4(pack(outA), 0.0);
    packedOut.Store(place, code.r | (code.g << 11) | (code.b << 22));
}
void storeHalf(int2 pix, float3 mean) { halfOut[pix >> 1] = float4(CODE10(pack(mean), PACK) * (1.0 / 1023.0), 0.0); }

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
            const float tileRow = floor(mad(float(te), 1.0 / float(TILE_W), 0.5 / float(TILE_W)));
            int2 t = int2(float2(mad(tileRow, -float(TILE_W), float(te)), tileRow) + float2(origin));
            [branch] if (any(origin < 0) || any(origin + int2(TILE_W, TILE_H) - 1 > last)) t = clamp(t, 0, last);
            const float3 c = e1 * colorTex.Load(int3(p.colOrigin + t, 0)).rgb;
            float3 l = min(c, 32752.0);
            // (0 for what is not a number or minus infinity, which the sum shows)
            [branch] if (WaveActiveAnyTrue(!(c.r + c.g + c.b > -INF))) l = select(c > -INF, l, 0.0);
#if !LDR
            l = log2(max(mad(l, 100.0, 1.0), 1e-4)) * G;
#endif
            const float4 m = mixTex.Load(int3(t, 0));
            const float16_t4 g = gateTex.Load(int3(t, 0));
            TA[te] = packTile(float4(l, m.x));
            TB[te] = uint2(bits(g.xy), bits(g.zw));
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
    // the first texel's place in the tile, in f32 with two more bits, which take the driver's mask and shift into one instruction
    const float tile0 = -4.0 * (float(origin.y + 1) * float(TILE_W) + float(origin.x + 1));
    const uint k0 = (uint(int(mad(mad(cell.y, float(TILE_W), cell.x), 4.0, tile0))) & 0x3fcu) >> 2;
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
    const bool reset = p.reset != 0u;
    const bool edge = 16 * int(group.x) + 16 > p.hiSize.x || 16 * int(group.y) + 16 > p.hiSize.y;      // some pixels are outside
    const float ratio = e1 / e2;
    // the first pixel's place in the packed picture: a group's part on the scalar unit, a lane's in products of 16 bits
    const uint at = uint(uint16_t(li >> 4)) * uint(uint16_t(2u * uint(p.hiSize.x))) + uint(lid.x)
                  + WaveReadLaneFirst(16u * (group.y * uint(p.hiSize.x) + group.x));
    float3 sum = 0.0;
    [unroll] for (uint r = 0u; r < 2u; ++r)
    {
        const int2 pix = int2(gid.x, y0 + int(r));
        const float2 centre = float2(float(gid.x) + 0.5, float(y0) + (r == 0u ? 0.5 : 1.5)), pos = float2(posx.x, posy[r]);
        const float inv = 1.0 / W[r];
        const float3 cur = inv * float3(s0[r].rgb);
        // where the pixel was by the two most likely of the three motion candidates (A, C, B), the second one's share
        float2 q1, q2;
        float b2 = 0.0;
        bool second = false;
#if DISPLAY_MV
        [branch] if (p.mvSize.x > 0)
        {
            // (kept in this order of products, which a zero that the driver does not know preserves: for every third pixel of 3 / 2 the
            // output's size the result is a whole number, and a last place less is the texel before)
            const int2 t = int2(mad(centre, invSize, asfloat(group.x >> 31)) * float2(p.mvSize));
            // (the product with the same zero: the driver would fuse it with the sum, and leave out its rounding)
            q1 = centre + mad(p.mvScale, motionTex.Load(int3(p.mvOrigin + clamp(t, 0, p.mvSize - 1), 0)).xy + p.mvOffs, asfloat(group.x >> 31));
            q2 = q1;
        }
        else
#endif
        {
            // (a vector's two halves in a word: a choice takes one instruction)
            const int2 near = int2(pos);
            const uint mvA = bits(mvATex.Load(int3(near, 0)).xy), mvB = bits(mvBTex.Load(int3(near, 0)).xy);
            const uint mvC = bits(mvCTex.SampleLevel(mvCSampler, place21(clamp(pos, 0.5, float2(p.rndSize) - 0.5) * p.invRnd), 0.0).xy);
            const float wa = s1[r].w, wc = s0[r].w, wb = W[r] - wa - wc;
            const bool s1st = wa < wc;
            const uint v1 = select(s1st, mvC, mvA);
            const float x1 = max(wa, wc), y1 = min(wa, wc), y2 = max(y1, wb);
            const uint v2 = select(y1 < wb, mvB, select(s1st, mvA, mvC));
            const bool s2nd = x1 < y2;
            const uint big = select(s2nd, v2, v1), small = select(s2nd, v1, v2);
            const float k1 = saturate(mad(max(x1, y2) * inv, 1.1, -0.05)), k2 = saturate(mad(min(x1, y2) * inv, 1.1, -0.05));
            b2 = k2 / (k1 + k2);
            second = and(b2 >= 1.0 / 255.0, any(halves(big) != halves(small)));
            q1 = centre + unhalf(big); q2 = centre + unhalf(small);
        }
        // the previous result there, or the frame's own colour where there is none
#define OUT(q) (reset || max(abs(mad(q.x, inv2.x, -1.0)), abs(mad(q.y, inv2.y, -1.0))) > 1.0)
        const bool out1 = OUT(q1), out2 = OUT(q2);
        const bool anyOut = WaveActiveAnyTrue(or(out1, and(second, out2)));
        float3 own = 0.0;
        [branch] if (anyOut)
        {
            own = mapped(e2 * colorTex.Load(int3(p.colOrigin + clamp(int2(pos), 0, last), 0)).rgb);
#if !LDR && !PRESET_L
            own = pack(max(own, 1e-4));
#endif
        }
        float3 kept = history(q1, invSize);
#if PRESET_L        // L blends in linear light
        float seen = kept.z;
        kept = unpack(kept);
#endif
        [branch] if (anyOut) kept = select(out1, own, kept);
        [branch] if (second)
        {
            float3 h2 = history(q2, invSize);
#if PRESET_L
            seen += h2.z;
            h2 = unpack(h2);
#endif
            [branch] if (anyOut) h2 = select(out2, own, h2);
            kept = mad(h2 - kept, b2, kept);
        }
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
        bool lost = !(abs(hist.x + hist.y + seen) < INF);
        [branch] if (WaveActiveAnyTrue(lost))
        {
#if !LDR && !PRESET_L
            // (without a second candidate an infinite value counts as no number, as in the difference of two equal ones)
            hist = mad(unpack(asfloat(select(and(!second, asuint(kept) == 0x7F800000u), 0x7FC00000u, asuint(kept)))), ratio, 1.0 - ratio);
            lost = !(abs(hist.x + hist.y + seen) < INF);
#endif
            hist = select(lost, lin, hist);
        }
        const float g0 = saturate(p.gain * float(s1[r].x));
        const float2 gg = float2(s1[r].yz) * inv, gate = mad(g0, 1.0 - gg, gg);
        const float3 diff = lin - hist, outA = mad(diff, gate.x, hist), outB = mad(diff, gate.y, hist);
        const float3 top = float3(2047.0, 2047.0, 1023.0);
        const uint3 u = uint3(clamp(mad(pack(outB), PACK * top, 0.5), 0.0, top));
        const uint place = 4u * (at + r * uint(p.hiSize.x));
        [branch] if (!edge) { store(pix, place, outA, u); sum += outA; }
        else [branch] if (all(pix < p.hiSize)) { store(pix, place, outA, u); sum += outA; }
    }
    // the half-resolution mean of the new history, over the pixels that exist
    const float3 both = sum + QuadReadAcrossX(sum);
    [branch] if ((li & 1u) == 0u)
    {
        const int2 pix = int2(gid.x, y0);
        [branch] if (!edge) storeHalf(pix, both * 0.25);
        else [branch] if (all(pix < p.hiSize))      // (literals without the f are 64-bit floats to the driver)
            storeHalf(pix, both * ((pix.x + 1 < p.hiSize.x ? 0.5f : 1.0f) * (pix.y + 1 < p.hiSize.y ? 0.5f : 1.0f)));
    }
#if ROWS_FLOW
    rowSignal(group.y, li);
#endif
}
