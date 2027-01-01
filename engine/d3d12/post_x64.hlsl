// Preset M's and L's reconstruction with NVIDIA's arithmetic (../post_m.comp describes the algorithm and its roundings) for a 64-lane
// wave, a lane two pixels of a column. The expansion (front_x64.hlsl) has left the render texels in binary16, whose arithmetic
// goes through AGS's element-wise operations on two pairs at a time (w64.hlsli); ADD and MUL: exact_m.hlsli.
// PRESET_L: preset L's (../post_m.comp PRESET_L): the Gaussians cover 4 x 4 texels, the previous result is blended in linear light,
// and the render texels are still the game's colour and the images of the expansion (layer_x64.hlsl KIND 4).
struct PostParams {
    int2 colOrigin, hiSize, rndSize;
    float2 hi2rnd, rndOffs, invRnd;
    float gain;
    uint flags;         // 1: reset, 2: the half-resolution image is rgba32f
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
#define TAPS (PRESET_L ? 4u : 3u)
#ifndef TILE_W          // the render texels that a group of 16 x 8 pixels reaches (runtime_m_d3d12.cpp chooses the variant)
#define TILE_W 9
#endif
#ifndef TILE_H
#define TILE_H 7
#endif
#define ROUNDED 1
#include "w64.hlsli"
#include "exact_m.hlsli"
ByteAddressBuffer params : register(t0);
Texture2D<float4> colorTex : register(t1);
// a render texel: colour and the first weight, the other weights and two gates; the third gate and the exponent's three factors
#if PRESET_L
Texture2D<float16_t4> mixTex : register(t2);     // (a code of 8 bits in binary16: what rounding the f32 gives)
Texture2D<float16_t4> gateTex : register(t3);
Texture2D<float4> covTex : register(t4);
#elif ROWS_FLOW
globallycoherent RWByteAddressBuffer texels : register(u2);
#else
ByteAddressBuffer texels : register(t2);
#endif
Texture2D<float16_t4> histTex : register(t5);
Texture2D<float16_t4> mvATex : register(t6);
Texture2D<float16_t4> mvBTex : register(t7);
Texture2D<float16_t4> mvCTex : register(t8);
Texture2D<float4> motionTex : register(t12);
SamplerState histSampler : register(s5);
SamplerState mvCSampler : register(s8);
RWTexture2D<float4> histOut : register(u9);     // rgba16f: the driver's store truncates, as NVIDIA's (PostParams.historyUp rounds)
RWTexture2D<float4> halfOut : register(u10);    // rgb10a2, NVIDIA's format, or rgba32f (runtime_m_d3d12.cpp)
#if ROWS_FLOW       // in turns with the downsample, without a barrier
globallycoherent
#endif
RWByteAddressBuffer packedOut : register(u11);
#if ROWS_FLOW
globallycoherent RWByteAddressBuffer rowsDone : register(u13);
#include "tail64.hlsli"
#define PACKED_ROW(y) (uint(y) & turn.packedRows)
#else
#define PACKED_ROW(y) uint(y)
#endif
#if !PRESET_L
#include "texels64.hlsli"
#endif
static PostParams p;

static const uint TEXELS = TILE_W * TILE_H;
groupshared uint2 TA[TEXELS], TB[TEXELS], TC[TEXELS];
uint low(uint w) { return (w & 0xffffu) | (w << 16); }          // a word's low value in both halves
uint bits(float16_t2 v) { const uint16_t2 b = asuint16(v); return uint(b.x) | (uint(b.y) << 16); }

#if LDR
static const float PACK = 1.0;
#else
static const float PACK = 0.4081632490158081;
#endif
float3 fetchHistory(float x, float y) { return float3(histTex.SampleLevel(histSampler, float2(x, y), 0.0).rgb); }
// compress(v * scale), the scale a power of two
#if LDR
float2 compressScaled(float2 v, float scale) { return v * scale; }
#else
float2 compressScaled(float2 v, float scale) { return MUL(MUL(log2(max(mad(v, 100.0 * scale, 1.0), 1e-4)), 0.30103), 0.36); }
#endif

// a product by itself, its zero's sign included: the driver neither multiplies the factors first nor makes one of two branches'
#define PRODUCT(a, b) mad(a, b, asfloat(0x80000000u | opaqueZero))
// the previous result at q (pixels), five bilinear taps of a Catmull-Rom filter
float3 history(float2 q, float2 inv)
{
    const float2 base = floor(q - 0.5) + 0.5, t = saturate(q - base), t2 = t * t, t3 = t * t2;
    const float2 w0 = mad(ADD(t, t3), -0.5, t2), w1 = ADD(ADD(MUL(t3, 1.5), -MUL(t2, 2.5)), 1.0);
    const float2 w3 = ADD(t3, -t2) * 0.5, w2 = mad(ADD(t3, -t2), -0.5, ADD(1.0 - w0, -w1)), w12 = w1 + w2;       // (w2: less w3)
    const float2 mid = place21(inv * ADD(w2 * (1.0 / w12), base)), lo = inv * (base - 1.0), hi = inv * (base + 2.0);
#define TAP_L fetchHistory(lo.x, mid.y)
#define TAP_R fetchHistory(hi.x, mid.y)
#define TAP_T fetchHistory(mid.x, lo.y)
#define TAP_B fetchHistory(mid.x, hi.y)
    const float a = w0.x * w12.y, b = w0.y * w12.x, c = w12.x * w12.y, d = w3.y * w12.x, e = w3.x * w12.y;
    const float3 s = mad(TAP_R, e, mad(TAP_B, d, mad(fetchHistory(mid.x, mid.y), c, mad(TAP_T, b, TAP_L * a))));
    return PRODUCT(s, 1.0 / ADD(e, ADD(d, ADD(c, ADD(b, a)))));
}
// where the frame's own colour stands in for the previous result
bool outside(float2 q) { return (p.flags & 1u) != 0u || q.x < 0.0 || q.y < 0.0 || q.x > float(p.hiSize.x) || q.y > float(p.hiSize.y); }

// The motion of the three candidates at a pixel, a vector's two halves in a word, which a choice takes in one instruction. In display
// resolution one vector for all, in f32 as the game may have it, in the first two words
struct Motion { uint a, b, c; };
Motion motionAt(float2 centre, float2 pos)
{
    Motion v;
    [branch] if (DISPLAY_MV && p.mvSize.x > 0)
    {
        // (for every third pixel of 3 / 2 the output's size a whole number: a last place less is the texel before)
        const int2 t = int2(MUL(centre, p.rcpHi) * float2(p.mvSize));
        const float2 m = motionTex.Load(int3(p.mvOrigin + clamp(t, 0, p.mvSize - 1), 0)).xy;
        v.a = asuint(m.x); v.b = asuint(m.y); v.c = 0u;
    }
    else
    {
        const int3 near = int3(int2(floor(pos)), 0);
        v.a = bits(mvATex.Load(near).xy); v.b = bits(mvBTex.Load(near).xy);
        v.c = bits(mvCTex.SampleLevel(mvCSampler, place21(pos * p.invRnd), 0.0).xy);
    }
    return v;
}
// where the pixel was by the two most likely candidates (m: how likely A, C, B are), and their shares, times the shares' sum
struct Choice { float2 q1, q2, share; bool differ; };
Choice choose(float3 m, Motion v, float2 centre)
{
    Choice c;
    const float x1 = max(m.x, m.y), y1 = min(m.x, m.y);
    const bool ca = m.x < m.y, last = x1 < m.z, display = DISPLAY_MV && p.mvSize.x > 0;
    const uint one = select(ca, v.c, v.a), other = select(ca, v.a, v.c);
    const uint big = select(last, v.b, one), small = select(last, one, select(y1 < m.z, v.b, other));
    c.share = saturate(mad(float2(max(x1, m.z), min(x1, max(y1, m.z))), 1.1, -0.05));
    c.q1 = mad(unhalf(big), opaqueOne, centre); c.q2 = mad(unhalf(small), opaqueOne, centre); c.differ = and(big != small, !display);
    [branch] if (display) c.q1 = mad(p.mvScale, float2(asfloat(v.a), asfloat(v.b)) + p.mvOffs, centre);
    return c;
}
float2 shares(float2 k, out bool two)
{
    const float2 b = k * (1.0 / max(ADD(k.x, k.y), 1e-10));
    const bool alone = b.y < 1.0 / 255.0;
    two = !alone;
    return select(alone, float2(1.0, 0.0), b);
}
// L blends in linear light, M as it stores
#if PRESET_L
#if LDR
#define LINEAR(v) (v)
#else
#define LINEAR(v) MUL(expand(v), r2)
#endif
#define BLEND(v) (v)
#else
#define LINEAR(v) (v)
#define BLEND(v) MUL(expand(v), r2)
#endif
// what the sums over a pixel's texels give with the previous result: h1 along the most likely candidate, h2 along the second one times its share
struct Sums { uint2 s0, s1; uint s2; float W; };
struct Result { float3 lin, outA, outB; };
Result blended(Sums t, float3 h1, float3 h2, float share, float e1, float r2)
{
    Result o;
    const float inv = 1.0 / t.W;
    const float2 c3 = unhalf(t.s1.y), g = inv * float2(c3.y, f16tof32(t.s2));
    o.lin = expandColour(inv * float3(unhalf(t.s0.x), f16tof32(t.s0.y)));
    const float3 hist = BLEND(mad(h1, share, h2)) * e1, diff = ADD(o.lin, -hist);
    const float2 gate = mad(saturate(MUL(p.gain * t.W, inv * c3.x)), 1.0 - g, g);
    o.outA = mad(diff, gate.x, hist); o.outB = mad(diff, gate.y, hist);
    return o;
}

// a pixel's results: the history, and the picture's 11, 11 and 10 bits in a word
void store(int2 pix, uint place, float3 outA, float3 outB)
{
    const uint3 u = uint3(mad(saturate(MUL(compress(outB), PACK)), float3(2047.0, 2047.0, 1023.0), 0.5));
    [branch] if (p.historyUp != 0u) histOut[pix] = float4(asfloat(asuint(compress(outA)) + p.historyUp), 0.0);
    else histOut[pix] = float4(compress(outA), 0.0);
    packedOut.Store(place, u.r | (u.g << 11) | (u.b << 22));
}
// two channels of a pixel of the half-resolution history as codes of 10 bits, and its store
float2 halfCode(float2 sum, float scale) { return CODE10(saturate(MUL(compressScaled(sum, scale), PACK)), 1.0); }
void storeHalf(int2 pix, float3 code)
{
    float3 v = code * (1.0 / 1023.0);
    [branch] if ((p.flags & 2u) != 0u) v = mad(mad(v, -1023.0, code), 1.0 / 1023.0, v);     // the f32 nearest to the quotient
    halfOut[pix >> 1] = float4(v, 0.0);
}

[WaveSize(64)] [numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint li : SV_GroupIndex)
{
    lanes(group.xy);
    p = params.Load<PostParams>(0u);
#if ROWS_FLOW
    group.y += turn.row;
    {
        // two rows of blocks at a time, column by column: the half-resolution history has its compressed blocks whole
        const uint n = turn.blocks.y, j = (group.y & 1u) * n + group.x;
        group.x = j >> 1; group.y = (group.y & ~1u) + (j & 1u);
    }
#endif
    const int2 lid = int2(li & 15u, li >> 4), gid = int2(group.xy) * int2(16, 4) + lid;
    const int2 origin = int2(p.hi2rnd * float2(int2(16, 8) * int2(group.xy))) - 2, last = p.rndSize - 1;
#if LDR
    const float e1 = 1.0, e2 = 1.0;
#else
    const float e1 = p.expo == 0.0 ? 1.0 : p.expo, e2 = p.expoPrev == 0.0 ? 1.0 : p.expoPrev;
#endif
    // y0 is even; the odd row takes the even row's texel rows, as in NVIDIA's kernel, whose distance to them is rounded
    // from its own nearest row
    const int y0 = 2 * gid.y;
#if ROWS_FLOW
    {
        // the texels' rows, and the downsample's rows that read what this block writes over (down_x64.hlsl `base`)
        const int gone = 8 * int(group.y) - int(turn.packedRows) - 1;
#if !PRESET_L
        rowsWait(turn.expanded, turn.blocks.x, max(origin.y, 0) >> 3, min(origin.y + TILE_H - 1, last.y) >> 3, li);
#endif
        if (gone + 7 >= 0) rowsWait(turn.filtered, turn.blocks.z, max(gone - 2, 0) / 12, min((gone + 9) / 12, (2 * p.hiSize.y / 3 - 1) >> 3), li);
        DeviceMemoryBarrierWithGroupSync();
    }
#endif
    const float2 corner = float2(int2(16, 8) * int2(group.xy)) + 0.5;
    const float laneF = float(li), rowF = float(lid.y);
    const float3 centres = float3(float(lid.x) + corner.x, mad(rowF, 2.0, corner.y), mad(rowF, 2.0, corner.y + 1.0));
    const float2 posx = mad(centres.xy, p.hi2rnd, p.rndOffs);
    const float posy[2] = {posx.y, mad(centres.z, p.hi2rnd.y, p.rndOffs.y)};
    // what does not depend on the sums is asked for at once
    Motion v[2];
    { FOR(r, 2) v[r] = motionAt(float2(centres.x, r == 0u ? centres.y : centres.z), float2(posx.x, posy[r])); }
    // the tile's texels. Its rows and columns in f32, whose instructions take half as long as integer ones
    const bool within = all(origin >= 0) && all(origin + int2(TILE_W, TILE_H) - 1 <= last);
#if !PRESET_L
    const uint head = WaveReadLaneFirst(texelAt(origin, p.rndSize.x));
    const float stride = 16.0 * float(p.rndSize.x - int(TILE_W));
#if ROWS_FLOW
    const bool straight = within && (uint(origin.y) & turn.texelRows) + TILE_H - 1u <= turn.texelRows;
#else
    const bool straight = within;
#endif
#endif
    [unroll] for (uint e = 0u; e < (TEXELS + 63u) / 64u; ++e)
    {
        const float before = float(64u * e), tileRow = floor(mad(laneF, 1.0 / float(TILE_W), (before + 0.5) / float(TILE_W)));
#if PRESET_L
        const uint te = min(e * 64u + li, TEXELS - 1u);     // (no branch: conversions run on the whole wave)
        int2 t = int2(float2(mad(tileRow, -float(TILE_W), laneF) + (float(origin.x) + before), tileRow + float(origin.y)));
        [branch] if (!within) t = clamp(t, 0, last);
        const float3 c = MUL(colorTex.Load(int3(p.colOrigin + t, 0)).rgb, e1);
        const float16_t4 m = mixTex.Load(int3(t, 0)), g = gateTex.Load(int3(t, 0));
        const float3 cov = covTex.Load(int3(t, 0)).xyz;
        float3 l = min(c, COLOUR_MOST);
        [branch] if (WaveActiveAnyTrue(!(abs(c.r + c.g + c.b) < INF))) l = select(or(isnan(c), isinf(c)), 0.0, l);
        const uint2 e16 = h4(float4(cov * float3(-0.721325, -0.721325, -1.44265), 0.0)), l16 = h4(float4(compress(l), 0.0));
        [branch] if (e * 64u + li < TEXELS)
        {
        TA[te] = uint2(l16.x, (l16.y & 0xffffu) | (bits(m.xx) << 16));
        TB[te] = uint2(bits(m.yz), bits(g.xy));
        TC[te] = uint2((e16.x >> 16) | (bits(g.zz) << 16), (e16.y & 0xffffu) | (e16.x << 16));
        }
#else
        const uint te = e * 64u + li;
        [branch] if (li < TEXELS - 64u * e)
        {
            uint4 ab; uint2 cc;
            [branch] if (straight)
            {
                const uint at = uint(mad(tileRow, stride, 16.0 * laneF));
                ab = texels.Load4(at + (16u * head + 1024u * e)); cc = texels.Load2((at >> 1) + (texelsC(p.rndSize) + 8u * head + 512u * e));
            }
            else
            {
                const uint at = texelAt(clamp(origin + int2(int(mad(tileRow, -float(TILE_W), laneF + before)), int(tileRow)), 0, last), p.rndSize.x);
                ab = texels.Load4(16u * at); cc = texels.Load2(texelsC(p.rndSize) + 8u * at);
            }
            TA[te] = ab.xy; TB[te] = ab.zw; TC[te] = cc;
        }
#endif
    }
    [branch] if (opaqueZero != 0u) histOut[gid] = asfloat(uint4(v[0].a + v[0].b, v[0].c + v[1].a, v[1].b, v[1].c));       // (keeps the loads here)
    WAVE_SYNC
    const float2 cell = floor(posx - 0.5);
    const float own = floor(posy[1] - 0.5);
    const uint2 d0 = h4(float4((cell + 0.5) - posx, (own + 0.5) - posy[1], 0.0));
    const uint ONE = 0x3C00u;
    const uint dyb = (d0.x >> 16) | (add16(uint2(d0.y, 0u), uint2(own != cell.y ? ONE | 0x8000u : 0u, 0u)).x << 16);
    const uint xs = low(d0.x);
    const uint2 dx13 = add16(uint2(xs, xs), uint2(ONE * 0x10001u | 0x80008000u, ONE * 0x10001u)), dy13 = add16(uint2(dyb, dyb), uint2(ONE * 0x10001u | 0x80008000u, ONE * 0x10001u));
#if PRESET_L
    const uint2 d4 = add16(uint2(xs, dyb), uint2(0x40004000u, 0x40004000u));
    const uint dx[4] = {dx13.x, xs, dx13.y, d4.x}, dy[4] = {dy13.x, dyb, dy13.y, d4.y};
#else
    const uint dx[3] = {dx13.x, xs, dx13.y}, dy[3] = {dy13.x, dyb, dy13.y};
#endif
    const uint k0 = (uint(mad(mad(cell.y, float(TILE_W), cell.x), 8.0, -8.0 * (float(origin.y + 1) * float(TILE_W) + float(origin.x + 1)))) & 0x7f8u) >> 3;
    uint2 s0[2] = {uint2(0u, 0u), uint2(0u, 0u)}, s1[2] = {uint2(0u, 0u), uint2(0u, 0u)};
    uint s2[2] = {0u, 0u}, third = 0u;
    float W[2] = {0.0, 0.0};
    [unroll] for (uint i = 0u; i < TAPS; ++i)
    {
        [unroll] for (uint j = 0u; j < TAPS; ++j)
        {
            const uint k = k0 + (j * TILE_W + i);
            const uint2 t0 = TA[k], t1 = TB[k], t2 = TC[k];
            // the exponent (dx dx) xx + (dy dy) yy + (dx dy) xy of both rows, each sum with its product unrounded
            const uint xx = low(mulr16(uint2(mul16(uint2(dx[i], 0u), uint2(dx[i], 0u)).x, 0u), uint2(t2.y >> 16, 0u)).x);
            const uint2 q = mulr16(uint2(dy[j], dx[i]), uint2(dy[j], dy[j]));
            const uint ex = add16(mul16(uint2(q.y, 0u), uint2(low(t2.y), 0u)), add16(mul16(uint2(q.x, 0u), uint2(low(t2.x), 0u)), uint2(xx, 0u))).x;
            const float2 f = f32(uint2(ex, 0u)).xy, w = float2(exp2(f.x), exp2(f.y));
            W[0] = ADD(W[0], w.x); W[1] = ADD(W[1], w.y);
            // the weighted sums of the texel's pairs, and of the third gate, a half by itself
            const uint2 h = h4(float4(w.x, 0.0, w.y, 0.0));
            [unroll] for (uint r = 0u; r < 2u; ++r)
            {
                const uint both = low(r == 0u ? h.x : h.y);
                s0[r] = add16(mul16(uint2(both, both), t0), s0[r]); s1[r] = add16(mul16(uint2(both, both), t1), s1[r]);
                s2[r] = low(add16(mul16(uint2(both, 0u), uint2(t2.x >> 16, 0u)), uint2(s2[r], 0u)).x);
            }
        }
        if (i == TAPS - 1u) third = (s2[0] & 0xffffu) | (s2[1] << 16);
        // (never taken: the driver would otherwise load all the texels first, and ask for the history before it has summed
        // them; the registers decide how many waves share a SIMD, and they wait for memory most of the time)
        [branch] if (opaqueZero != 0u) histOut[gid] = asfloat(uint4(s0[0] + s0[1], s1[0] + s1[1] + (uint2(s2[0], s2[1]) & 0xffffu))) + W[0] + W[1];
    }
    const float2 invSize = p.rcpHi;
    const bool reset = (p.flags & 1u) != 0u;
    const float r2 = 1.0 / e2;
    const uint sane = asuint(1e30);
    const bool plain = (asuint(r2) & 0x7fffffffu) < sane && (asuint(e1) & 0x7fffffffu) < sane && (asuint(r2 * e1) & 0x7fffffffu) < sane;
    const bool edgeBlock = 16u * group.x + 16u > uint(p.hiSize.x) || 8u * group.y + 8u > uint(p.hiSize.y);
    // the first pixel's place in the packed picture: the block's on the scalar unit, a lane's in products of 16 bits
    const uint width = uint(p.hiSize.x);
    const uint at = uint(uint16_t(li >> 4)) * uint(uint16_t(2u * width)) + uint(lid.x) + WaveReadLaneFirst(PACKED_ROW(8u * group.y) * width + 16u * group.x);
    float3 outA[2];
#define LIKELY(r) ((1.0 / W[r]) * float3(f16tof32(s0[r].y >> 16), unhalf(s1[r].x)))
    FOR(r, 2)
    {
        const int2 pix = int2(gid.x, y0 + int(r));
        const float2 centre = float2(centres.x, r == 0u ? centres.y : centres.z);
        // the previous result along the most likely candidate, and along the second one; the second one's times its share
        const Choice c = choose(LIKELY(r), v[r], centre);
        const Sums t = {s0[r], s1[r], r == 0u ? third : third >> 16, W[r]};
        const float2 uv1 = c.q1 * invSize;
        bool two;
        const float2 b = shares(c.share, two);
        float3 h1 = LINEAR(history(c.q1, invSize)), h2;
        uint far = max(asuint(uv1.x), asuint(uv1.y));       // (a negative number and none have the largest bits)
        [branch] if (and(c.differ, two))
        {
            const float2 uv2 = c.q2 * invSize;
            far = max(far, max(asuint(uv2.x), asuint(uv2.y)));
            h2 = PRODUCT(LINEAR(history(c.q2, invSize)), b.y);
        }
        else h2 = b.y * h1;
        // Rare, and worked out again from the start, which leaves the registers to more waves: a position that may be outside the
        // picture, or that is no number, which leaves the pixel to this frame
        const bool rare = reset || WaveActiveAnyTrue(far > asuint(0.99999f));
        Result o;
        [branch] if (!LDR && plain && !rare) o = blended(t, h1, h2, b.x, e1, r2);
        else
        {
            bool lost = false;
            [branch] if (rare)
            {
                const float2 again = centre + float(opaqueZero), pos = mad(again, p.hi2rnd, p.rndOffs);
                const Choice d = choose(LIKELY(r), motionAt(again, pos), again);
                bool other;
                const float2 unused = shares(d.share, other);
                other = other && d.differ && any(d.q1 != d.q2);
                const bool out1 = outside(d.q1), out2 = other ? outside(d.q2) : out1;
#if PRESET_L
                const float3 own = colorTex.Load(int3(p.colOrigin + clamp(int2(floor(pos)), 0, last), 0)).rgb;
#else
                const float3 own = min(compress(MUL(colorTex.Load(int3(p.colOrigin + clamp(int2(floor(pos)), 0, last), 0)).rgb, e2)), 1e30);
#endif
                if (out1) h1 = own;
                if (out2) h2 = b.y * own;
                lost = (!out1 && (isnan(d.q1.x) || isnan(d.q1.y))) || (other && !out2 && (isnan(d.q2.x) || isnan(d.q2.y)));
#if LDR || PRESET_L     // (nor can a colour that is not finite stand in without a range compression)
                if ((out1 || out2) && !all(abs(own) < 1e30)) lost = true;
#endif
            }
            o = blended(t, h1, h2, b.x, e1, r2);
            // (the weights' sum is never zero and all the rest is finite: otherwise only exposures out of any range leave NaN, and
            // without a range compression sums of colours beyond binary16)
            [branch] if (LDR || !plain || lost)
            {
                if (lost || isnan(ADD(o.outA.x, o.outA.y) + o.outA.z)) o.outA = o.lin;
                if (lost || isnan(ADD(o.outB.x, o.outB.y) + o.outB.z)) o.outB = o.lin;
            }
        }
        outA[r] = o.outA;
        const uint place = 4u * (at + r * width);
        [branch] if (!edgeBlock) store(pix, place, o.outA, o.outB);
        else [branch] if (all(pix < p.hiSize)) store(pix, place, o.outA, o.outB);
    }
    // the half-resolution mean of the new history, over the pixels that exist: the sums of two columns. Of a pair of lanes the
    // left one works out red and green, the right one blue
    {
        const bool left = (li & 1u) == 0u;
        float3 sum = ADD(outA[0], outA[1]);
        [branch] if (!edgeBlock)
        {
            const float a = left ? sum.r : sum.b, got = QuadReadAcrossX(left ? sum.b : sum.r), green = QuadReadAcrossX(sum.g);
            const float2 code = halfCode(float2(ADD(a, got), ADD(sum.g, green)), 0.25f);
            const float blue = QuadReadAcrossX(code.x);
            [branch] if (left) storeHalf(int2(gid.x, y0), float3(code, blue));
        }
        else
        {
            const int x = gid.x & ~1;
            if (!(y0 + 1 < p.hiSize.y)) sum = outA[0];
            const bool two = x + 1 < p.hiSize.x, kept = x < p.hiSize.x && y0 < p.hiSize.y;
            const float a = left ? sum.r : sum.b, got = QuadReadAcrossX(left ? sum.b : sum.r), green = QuadReadAcrossX(sum.g);
            float2 both = float2(ADD(a, got), ADD(sum.g, green));
            if (!two) both = left ? sum.rg : float2(got, 0.0);
            const float2 code = halfCode(both, (two ? 0.5f : 1.0f) * (y0 + 1 < p.hiSize.y ? 0.5f : 1.0f));
            const float blue = QuadReadAcrossX(code.x);
            [branch] if (left && kept) storeHalf(int2(gid.x, y0), float3(code, blue));
        }
    }
#if ROWS_FLOW
    rowDone(turn.rebuilt, group.y, li);
#endif
}
