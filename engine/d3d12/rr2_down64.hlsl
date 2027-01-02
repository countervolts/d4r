// Preset F's downsampler on AMD's D3D12 driver for a 64-lane wave: engine/rr/rr2_down64.comp, which describes the method.
// A workgroup is one wave and 16 x 16 output pixels: 56 invocations filter eight outputs of one of the 28 source rows each, then
// each of the 64 four rows of an output column.
ByteAddressBuffer params : register(t0);
#if ROWS_FLOW       // in turns with the output filter, without a barrier
globallycoherent
#endif
RWByteAddressBuffer arena : register(u2);
#if ROWS_FLOW
#define ROWS_BUFFER arena
#include "rows64.hlsli"
#endif
#ifndef LAYER
#define LAYER 0             // 1: a game with a particle layer (DLSSD.ColorBeforeParticles), which is laid over the picture here
#endif
#define PI2(o) int2(params.Load2(o))
#define PU(o) params.Load(o)
#define FOR(i, n) [unroll] for (uint i = 0u; i < (n); ++i)
#if LAYER
Texture2D<float4> MOTION : register(t3);        // the picture's motion, at the render size
Texture2D<float16_t4> LAYER_IN : register(t4);  // the layer, its opacity in w
Texture2D<float16_t4> LAYER_OLD : register(t7); // what the frame before made of it, at the output's size
SamplerState sLINEAR : register(s7);
RWTexture2D<float4> S40 : register(u14);        // rgba16f
RWTexture2D<float4> LAYER_OUT : register(u16);  // rgba16f
RWByteAddressBuffer values : register(u19);
#define PF(o) asfloat(params.Load(o))
#define PF2(o) asfloat(params.Load2(o))
#else
RWTexture2D<float4> S40 : register(u3);   // rgba16f
RWByteAddressBuffer values : register(u5);
#endif
#include "rtx_texture.hlsli"
groupshared uint2 SM[28 * 16];      // the filtered rows; then the layer's texels, if there is anything in them
static uint opaqueZero;             // 0 (the driver does not know)
#define HOLD(x) [branch] if (opaqueZero != 0u) { uint keep = 0u; x arena.Store(0u, keep); }     // (never: w64.hlsli)

uint mad24(uint a, uint b, uint c) { return (a & 0xffffffu) * b + c; }       // (a 32-bit product takes four times as long)
uint joined(uint16_t2 v) { return uint(v.x) | (uint(v.y) << 16); }
float16_t3 rgb(uint rg, uint b) { return asfloat16(uint16_t3(uint16_t(rg), uint16_t(rg >> 16), uint16_t(b))); }
// the five taps of an even output coordinate, in binary16 from the first texel on; an odd one has the weights mirrored
float16_t3 taps(float16_t3 a, float16_t3 b, float16_t3 c, float16_t3 d, float16_t3 e)
{
    return mad(e, -0.038299560546875h, mad(d, 0.3720703125h, mad(c, 0.6201171875h, mad(b, 0.0872802734375h, a * -0.041351318359375h))));
}
float16_t3 odds(float16_t3 a, float16_t3 b, float16_t3 c, float16_t3 d, float16_t3 e)
{
    return mad(e, -0.041351318359375h, mad(d, 0.0872802734375h, mad(c, 0.6201171875h, mad(b, 0.3720703125h, a * -0.038299560546875h))));
}
// Four outputs of ten texels, each within the range of its taps: centred on texels 2, 4, 5 and 7, or 3, 4, 6 and 7 from an odd
// coordinate on
void evens(float16_t3 t[10], out float16_t3 v[4])
{
    const float16_t3 a0 = min(t[3], t[4]), a1 = min(t[5], t[6]), a2 = min(a0, a1), b0 = max(t[3], t[4]), b1 = max(t[5], t[6]), b2 = max(b0, b1);
    v[0] = clamp(taps(t[0], t[1], t[2], t[3], t[4]), min(min(t[0], t[1]), min(t[2], a0)), max(max(t[0], t[1]), max(t[2], b0)));
    v[1] = clamp(odds(t[2], t[3], t[4], t[5], t[6]), min(t[2], a2), max(t[2], b2));
    v[2] = clamp(taps(t[3], t[4], t[5], t[6], t[7]), min(t[7], a2), max(t[7], b2));
    v[3] = clamp(odds(t[5], t[6], t[7], t[8], t[9]), min(min(t[7], t[8]), min(t[9], a1)), max(max(t[7], t[8]), max(t[9], b1)));
}
void unevens(float16_t3 t[10], out float16_t3 v[4])
{
    const float16_t3 a1 = min(t[5], t[6]), a0 = min(min(t[2], t[3]), t[4]), a2 = min(min(t[7], t[8]), a1);
    const float16_t3 b1 = max(t[5], t[6]), b0 = max(max(t[2], t[3]), t[4]), b2 = max(max(t[7], t[8]), b1);
    v[0] = clamp(odds(t[1], t[2], t[3], t[4], t[5]), min(min(t[1], t[5]), a0), max(max(t[1], t[5]), b0));
    v[1] = clamp(taps(t[2], t[3], t[4], t[5], t[6]), min(a0, a1), max(b0, b1));
    v[2] = clamp(odds(t[4], t[5], t[6], t[7], t[8]), min(t[4], a2), max(t[4], b2));
    v[3] = clamp(taps(t[5], t[6], t[7], t[8], t[9]), min(t[9], a2), max(t[9], b2));
}
#if ROWS_FLOW       // (one tile for the whole picture, from its corner on)
#define FILTER(t, v, odd) evens(t, v);
#define ORIGIN(o) int2(0, 0)
#else
#define FILTER(t, v, odd) { [branch] if (odd) unevens(t, v); else evens(t, v); }
#define ORIGIN(o) PI2(o)
#endif
// eight outputs of sixteen texels of a source row: w their reds and greens, h two blues a word
void across(uint id, uint w[16], uint h[8], bool odd)
{
    float16_t3 t[16];
    FOR(k0, 16u) t[k0] = rgb(w[k0], (k0 & 1u) == 0u ? h[k0 >> 1] : h[k0 >> 1] >> 16);
    FOR(n, 2u)
    {
        float16_t3 part[10], v[4];
        FOR(k1, 10u) part[k1] = t[6u * n + k1];
        FILTER(part, v, odd)
        FOR(q, 4u) { const uint16_t3 b = asuint16(v[q]); SM[8u * id + 4u * n + q] = uint2(joined(b.xy), uint(b.z)); }
    }
}
// a lane's number in some of its bits by a factor, as one product of 24 bits with its sum
#define MAD24(mask, factor, c) ((id & (mask)) * (((factor) << 1) & 0xffffffu) + (c))
// 10^(v / 0.36), the curve's inverse. (Its argument's limits 1e-4 and 3.0 by the factor, rounded as such products are)
float3 curve(float16_t3 v)
{
    return exp2(clamp(mad(float3(v), 3.3219280948873622 / 0.36, asfloat(0x80000000u | opaqueZero)), asfloat(0x3a71e53au), asfloat(0x41dd763eu)));
}

#if LAYER
// The layer: its own picture blended with the one of the frame before, which is moved with the picture and kept within the range of
// the 3 x 3 texels around the pixel; then the picture under what the layer lets through. All at the exposure
struct Frame
{
    float2 exposure, size, jitter;      // this frame's and the last one's; 1 / the output's size; the layer's offset
    uint2 whole, used;                  // the layer's picture and the part of it in use
    bool history, moved, inside;        // whether there is a frame before, and motion; whether all of the block lies in the picture
    float lastCode;                     // outputCode's
};
#define SIDE 19u                        // the layer's texels under a block and one more on every side: 13 x 13 at 3/2 scaling, 19 x 19 at most
float awayOf(float v) { return trunc(v + asfloat((asuint(v) & 0x80000000u) | 0x3F000000u)); }   // to the nearest, a half away from zero
// the texel of the render size under an output pixel, by the pixel's centre
int texelX(float centre) { return int(awayOf(PF2(120).x + mad(centre, PF2(104).x, -0.5))); }
int texelY(float centre) { return int(awayOf(PF2(120).y + mad(centre, PF2(104).y, -0.5))); }
int2 texelOf(int2 p) { const float2 c = float2(p) + 0.5; return int2(texelX(c.x), texelY(c.y)); }
half4 texel(uint at) { const uint2 v = SM[at]; return asfloat16(uint16_t4(uint16_t(v.x & 0xffffu), uint16_t(v.x >> 16), uint16_t(v.y & 0xffffu), uint16_t(v.y >> 16))); }
uint2 words(uint16_t4 v) { return uint2(joined(v.xy), joined(v.zw)); }
bool filled(uint16_t4 v) { const half4 a = abs(asfloat16(v)); return max(max(a.x, a.y), max(a.z, a.w)) > half(0.0); }

// the picture of a lane's four pixels where nothing lies over it
void bare(const int2 pix, const int2 dst1, const float16_t3 v[4], const Frame f)
{
    const float back = 1.0 / f.exposure.x; float3 c[4];
    FOR(r0, 4u) c[r0] = outputCode(mad(curve(v[r0]), 0.01, -0.01) * back, f.lastCode);
    [branch] if (f.inside) FOR(r1, 4u) { const int2 p = pix + int2(0, r1); LAYER_OUT[p] = 0.0; S40[PI2(48) + p] = float4(c[r1], 1.0); }
    else [branch] if (pix.x < dst1.x) FOR(r2, 4u) { const int2 p = pix + int2(0, r2); if (p.y < dst1.y) { LAYER_OUT[p] = 0.0; S40[PI2(48) + p] = float4(c[r2], 1.0); } }
}
// and where something does. usual: a frame before, motion, a layer that is all in use, and no pixel half way between two texels of its own.
// some: whether it does over the lane's own half of the block. (A block with something has its texels in shared memory first)
void layered(const bool usual, const uint id, const int2 pix, const int2 dst1, const int2 low, const int2 side, const uint16_t4 under[3][3], const bool some,
    const float16_t3 v[4], const Frame f)
{
    const float one = asfloat(0x3F800000u | opaqueZero), share = PF(204);
    const float left = float(pix.x), top = float(pix.y), x = mad(left, one, 0.5);
    float y[4], weight[4], nowY[4], nowX = f.size.x * (f.jitter.x + x);
    FOR(r0, 4u) { y[r0] = mad(top, one, float(r0) + 0.5); nowY[r0] = f.size.y * (f.jitter.y + y[r0]); weight[r0] = share; }
    if (!usual)
    {
        // the layer's picture may be larger than the part in use, which begins at its origin: Unreal Engine pads its targets
        [branch] if (any(f.whole != f.used))
        {
            nowX = min(nowX * float(f.used.x), float(f.used.x) - 0.5) / float(f.whole.x);
            FOR(r1, 4u) nowY[r1] = min(nowY[r1] * float(f.used.y), float(f.used.y) - 0.5) / float(f.whole.y);
        }
        const float ownX = f.jitter.x + left;
        FOR(r2, 4u)
        {
            const float ownY = f.jitter.y + mad(top, one, float(r2));
            weight[r2] = select(and(abs(awayOf(ownX) - ownX) < 0.5, abs(awayOf(ownY) - ownY) < 0.5), share, share * share);
        }
    }
    // what does not depend on the neighbours is asked for first: the layer at the pixels, and their motion
    const int column = texelX(x); int row[4]; half4 sampled[4]; float2 motion[4];
    FOR(r3, 4u) sampled[r3] = LAYER_IN.SampleLevel(sLINEAR, place21(float2(nowX, nowY[r3])), 0.0);
    FOR(r4, 4u) { row[r4] = texelY(y[r4]); motion[r4] = MOTION.Load(int3(PI2(88) + clamp(int2(column, row[r4]), 0, PI2(96)), 0)).xy; }
    HOLD(FOR(r5, 4u) { const uint2 a = words(asuint16(sampled[r5])) ^ asuint(motion[r5]); keep ^= a.x ^ a.y; })
    GroupMemoryBarrierWithGroupSync();
    {
        const uint at = mad24(id >> 3, SIDE, id & 7u);
        SM[at] = words(under[0][0]); SM[at + 8u] = words(under[0][1]); SM[at + 8u * SIDE] = words(under[1][0]); SM[at + 8u * SIDE + 8u] = words(under[1][1]);
        [branch] if (any(side > 16))
        {
            const bool inX = int(id & 7u) + 16 < side.x, inY = int(id >> 3) + 16 < side.y;
            if (inX) { SM[at + 16u] = words(under[0][2]); SM[at + 8u * SIDE + 16u] = words(under[1][2]); }
            if (inY) { SM[at + 16u * SIDE] = words(under[2][0]); SM[at + 16u * SIDE + 8u] = words(under[2][1]); }
            if (and(inX, inY)) SM[at + 16u * SIDE + 16u] = words(under[2][2]);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    [branch] if (!some) { bare(pix, dst1, v, f); return; }
    half4 before[4];
    FOR(r6, 4u)
    {
        float2 to = mad(PF2(112), motion[r6], asfloat(0x80000000u | opaqueZero));       // (rounded on its own)
        if (!usual) to = select(f.moved, to, 0.0);
        before[r6] = LAYER_OLD.SampleLevel(sLINEAR, place21(f.size * (to + float2(x, y[r6]))), 0.0);
    }
    HOLD(FOR(r7, 4u) { const uint2 a = words(asuint16(before[r7])); keep ^= a.x ^ a.y; })
    const float back = 1.0 / f.exposure.x;
    const float4 light = float4(f.exposure.xxx, 1.0), older = float4((1.0 / max(f.exposure.y, 0.005) * f.exposure.x).xxx, 1.0);
    FOR(s, 2u)
    {
        // the texels around a pair of pixels: those of two rows that both have, and a third row's for each of them, which can be the same one
        const uint at = mad24(uint(row[2u * s] - low.y), SIDE, uint(column - low.x)) - (SIDE + 1u), third = at + (row[2u * s + 1u] > row[2u * s] ? 3u * SIDE : 0u);
        half4 least[2], most[2];
        {
            const half4 a = texel(at + SIDE), b = texel(at + SIDE + 1u), c = texel(at + SIDE + 2u), d = texel(at + 2u * SIDE), e = texel(at + 2u * SIDE + 1u), g = texel(at + 2u * SIDE + 2u);
            const half4 lo = min(min(min(a, b), c), min(min(d, e), g)), hi = max(max(max(a, b), c), max(max(d, e), g));
            FOR(k0, 2u)
            {
                const uint from = k0 == 0u ? at : third; const half4 h = texel(from), i = texel(from + 1u), j = texel(from + 2u);
                least[k0] = min(lo, min(min(h, i), j)); most[k0] = max(hi, max(max(h, i), j));
            }
        }
        FOR(k1, 2u)
        {
            const uint r = 2u * s + k1; const int2 p = pix + int2(0, r);
            const float4 now = float4(sampled[r]) * light;
            float4 old = clamp(float4(before[r]) * older, float4(least[k1]) * light, max(float4(most[k1]) * light, 1.17549435e-38));
            if (!usual) old = select(f.history, old, now);
            const float4 over = mad(weight[r], now, old * (1.0 - weight[r]));
            const float3 lin = mad(mad(curve(v[r]), 0.01, -0.01), 1.0 - over.w, over.rgb);
            if (all(p < dst1)) { LAYER_OUT[p] = over; S40[PI2(48) + p] = float4(outputCode(lin * back, f.lastCode), 1.0); }
        }
        if (s == 0u) HOLD()     // (or the driver asks for the second pair's texels while it works out the first one)
    }
}
#endif

[WaveSize(64)]
[numthreads(64, 1, 1)]
void d4r_entry(uint3 groupId : SV_GroupID, uint id : SV_GroupIndex)
{
    opaqueZero = groupId.x >> 31;
#if ROWS_FLOW
    groupId.y += turn.row;
#endif
    const int2 dst0 = ORIGIN(128), dst1 = min(PI2(136), PI2(8));
    // the tile's source rectangle holds every tap of its outputs
    const int2 src0 = ORIGIN(152), last = min(PI2(0), PI2(160)) - 1;
    const uint stride = PU(144);
    const int2 block = dst0 + 16 * int2(groupId.xy), base = ((3 * dst0) >> 1) + 24 * int2(groupId.xy) - 2;
#if LAYER           // the layer's texels, each read once, in cells of 8 x 8
    const int2 low = texelOf(block) - 1, side = min(texelOf(block + 15) + 2 - low, int(SIDE)), in8 = int2(id & 7u, id >> 3);
    const bool large = any(side > 16);
    uint16_t4 under[3][3];
    {
        const int2 origin = PI2(216), end = PI2(96), a = low + in8;
        const int2 a0 = origin + clamp(a, 0, end), a1 = origin + clamp(a + 8, 0, end), a2 = origin + clamp(a + 16, 0, end);
        under[0][0] = asuint16(LAYER_IN.Load(int3(a0, 0))); under[0][1] = asuint16(LAYER_IN.Load(int3(a1.x, a0.y, 0)));
        under[1][0] = asuint16(LAYER_IN.Load(int3(a0.x, a1.y, 0))); under[1][1] = asuint16(LAYER_IN.Load(int3(a1, 0)));
        under[0][2] = under[1][2] = under[2][0] = under[2][1] = under[2][2] = 0;
        [branch] if (large)
        {
            under[0][2] = asuint16(LAYER_IN.Load(int3(a2.x, a0.y, 0))); under[1][2] = asuint16(LAYER_IN.Load(int3(a2.x, a1.y, 0)));
            under[2][0] = asuint16(LAYER_IN.Load(int3(a0.x, a2.y, 0))); under[2][1] = asuint16(LAYER_IN.Load(int3(a1.x, a2.y, 0)));
            under[2][2] = asuint16(LAYER_IN.Load(int3(a2, 0)));
        }
    }
#endif
#if ROWS_FLOW       // the filter's rows of 32 pixels under the block's taps
    rowWait(max(base.y, 0) >> 5, min(base.y + 27, last.y) >> 5, (stride + 15u) >> 4, id);
#endif
    [branch] if (id < 56u)
    {
        const uint rgAt = PU(24), bAt = PU(32);
        const int2 from = base - src0;
        uint w[16], h[8];
        // away from the rectangle's sides a row's texels are one run, and in rows of an even length their blues lie two in a word
        [branch] if (all(from >= 0) && all(base + 27 <= last) && ((stride | uint(from.x) | (bAt >> 1)) & 1u) == 0u)
        {
            const uint a = uint(from.y) * stride + uint(from.x);
            const uint rg = MAD24(62u, stride, MAD24(1u, 24u + opaqueZero, rgAt + 4u * a)), b = MAD24(62u, stride >> 1, MAD24(1u, 12u + opaqueZero, bAt + 2u * a));
            FOR(k0, 4u) { const uint4 v = arena.Load4(rg + 16u * k0); w[4u * k0] = v.x; w[4u * k0 + 1u] = v.y; w[4u * k0 + 2u] = v.z; w[4u * k0 + 3u] = v.w; }
            FOR(k1, 2u) { const uint4 v = arena.Load4(b + 16u * k1); h[4u * k1] = v.x; h[4u * k1 + 1u] = v.y; h[4u * k1 + 2u] = v.z; h[4u * k1 + 3u] = v.w; }
            across(id, w, h, (block.x & 1) != 0);
        }
        else
        {
            const uint row = uint(clamp(base.y + int(id >> 1), src0.y, last.y) - src0.y) * stride;
            FOR(k2, 16u)
            {
                const uint a = row + uint(clamp(from.x + 12 * int(id & 1u) + int(k2), 0, last.x - src0.x)), b = uint(arena.Load<uint16_t>(bAt + 2u * a));
                w[k2] = arena.Load(rgAt + 4u * a);
                if ((k2 & 1u) == 0u) h[k2 >> 1] = b; else h[k2 >> 1] |= b << 16;
            }
            across(id, w, h, (block.x & 1) != 0);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    const int2 pix = block + int2(id & 15u, (id >> 4) * 4u);
    float16_t3 v[4];
    {
        const uint at = (id & 48u) * 5u + id;       // column id & 15, from row 6 (id >> 4) on
        float16_t3 t[10];
        FOR(k, 10u) { const uint2 a = SM[at + 16u * k]; t[k] = rgb(a.x, a.y); }
        FILTER(t, v, (block.y & 1) != 0)
    }
#if LAYER
    Frame f;
    f.exposure = WaveReadLaneFirst(asfloat(values.Load2(PU(72) & ~3u))); f.lastCode = asfloat(params.Load(424)); f.inside = all(block + 16 <= dst1);
    // Eight rows of pixels decide together whether anything lies over them: whether one of the texels around them is more or less than
    // nothing (what is no number is neither). Most blocks without particles are empty
    bool some;
    {
        const int pairs = (min(dst1.y - 1 - block.y, 15) >> 1) << 1;                // the last pair of rows inside of the picture
        const int right = texelOf(min(block + 15, dst1 - 1)).x + 1 - low.x, lower = texelOf(block + 8).y - 1 - low.y;
        const int first = min(texelOf(block + min(pairs, 6)).y + 2 - low.y, side.y - 1), second = pairs < 8 ? -1 : min(texelOf(block + pairs).y + 2 - low.y, side.y - 1);
        bool over[2] = {false, false};
        FOR(j, 3u)
        {
            const int y = in8.y + 8 * int(j); bool own = and(filled(under[j][0]), in8.x <= right);
            own = or(own, and(filled(under[j][1]), in8.x + 8 <= right));
            own = or(own, and(filled(under[j][2]), in8.x + 16 <= right));
            over[0] = or(over[0], and(own, y <= first)); over[1] = or(over[1], and(own, and(y >= lower, y <= second)));
        }
        const bool upper = WaveActiveAnyTrue(over[0]), under_ = WaveActiveAnyTrue(over[1]);
        [branch] if (!or(upper, under_)) { bare(pix, dst1, v, f); return; }
        some = select(id < 32u, upper, under_);
    }
    f.moved = any(params.Load2(80) != 0u); f.history = (PU(196) & 0xffffu) == 0u; f.jitter = PF2(288);
    const float2 area = float2(PI2(8)), about = 1.0 / area;
    f.size = mad(about, mad(-area, about, 1.0), about);                             // (rounded as an RTX card's; this card's own may be a last place short)
    LAYER_IN.GetDimensions(f.whole.x, f.whole.y); f.used = uint2(PI2(96) + 1);
    const bool between = or(any(abs(frac(f.jitter) - 0.5) < 0.01), !all(abs(f.jitter) < 1.0));      // (then it has to be looked at)
    [branch] if (and(and(f.history, f.moved), and(all(f.whole == f.used), !between))) layered(true, id, pix, dst1, low, side, under, some, v, f);
    else layered(false, id, pix, dst1, low, side, under, some, v, f);
#else
    const float inv = 0.01 / asfloat(values.Load(0)), lastCode = asfloat(params.Load(424));         // (outputCode's)
    float3 c[4];
    FOR(r0, 4u) c[r0] = outputCode(mad(curve(v[r0]), inv, -inv), lastCode);
    // (the store truncates to binary16, as the formatted one of NVIDIA's kernel does)
    [branch] if (all(block + 16 <= dst1)) FOR(r1, 4u) S40[PI2(48) + pix + int2(0, r1)] = float4(c[r1], 1.0);
    else [branch] if (pix.x < dst1.x) FOR(r2, 4u) if (pix.y + int(r2) < dst1.y) S40[PI2(48) + pix + int2(0, r2)] = float4(c[r2], 1.0);
#endif
}
