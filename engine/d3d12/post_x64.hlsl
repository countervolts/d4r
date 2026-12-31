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
Texture2D<float4> mixTex : register(t2);
Texture2D<float4> gateTex : register(t3);
Texture2D<float4> covTex : register(t4);
#elif ROWS_FLOW
globallycoherent RWByteAddressBuffer texels : register(u2);
#else
ByteAddressBuffer texels : register(t2);
#endif
Texture2D<float16_t4> histTex : register(t5);
Texture2D<float4> mvATex : register(t6);
Texture2D<float4> mvBTex : register(t7);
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
uint high(uint w) { return (w >> 16) | (w & 0xffff0000u); }

#if LDR
static const float PACK = 1.0;
#else
static const float PACK = 0.4081632490158081;
#endif
float3 fetchHistory(float x, float y) { return float3(histTex.SampleLevel(histSampler, float2(x, y), 0.0).rgb); }
#if LDR
float2 compress2(float2 v) { return v; }
#else
float2 compress2(float2 v) { return MUL(MUL(log2(max(mad(v, 100.0, 1.0), 1e-4)), 0.30103), 0.36); }
#endif

// the previous result at q (pixels), five bilinear taps of a Catmull-Rom filter
float3 history(float2 q, float2 inv)
{
    const float2 base = floor(q - 0.5) + 0.5, t = saturate(q - base), t2 = t * t, t3 = t * t2;
    const float2 w0 = mad(ADD(t, t3), -0.5, t2), w1 = ADD(ADD(MUL(t3, 1.5), -MUL(t2, 2.5)), 1.0);
    const float2 w3 = ADD(t3, -t2) * 0.5, w2 = ADD(ADD(1.0 - w0, -w1), -w3), w12 = w1 + w2;
    const float2 mid = place21(inv * ADD(w2 * (1.0 / w12), base)), lo = inv * (base - 1.0), hi = inv * (base + 2.0);
#define TAP_L fetchHistory(lo.x, mid.y)
#define TAP_R fetchHistory(hi.x, mid.y)
#define TAP_T fetchHistory(mid.x, lo.y)
#define TAP_B fetchHistory(mid.x, hi.y)
    const float a = w0.x * w12.y, b = w0.y * w12.x, c = w12.x * w12.y, d = w3.y * w12.x, e = w3.x * w12.y;
    const float3 s = mad(TAP_R, e, mad(TAP_B, d, mad(fetchHistory(mid.x, mid.y), c, mad(TAP_T, b, TAP_L * a))));
    return s * (1.0 / ADD(e, ADD(d, ADD(c, ADD(b, a)))));
}
// where the frame's own colour stands in for the previous result
bool outside(float2 q) { return (p.flags & 1u) != 0u || q.x < 0.0 || q.y < 0.0 || q.x > float(p.hiSize.x) || q.y > float(p.hiSize.y); }

// The motion of the three candidates at a pixel; one vector for all in display resolution.
struct Motion { float2 a, b, c; };
Motion motionAt(int2 pix, float2 pos)
{
    const int3 near = int3(int2(floor(pos)), 0);
    Motion v;
    v.a = mvATex.Load(near).xy; v.b = mvBTex.Load(near).xy; v.c = float2(mvCTex.SampleLevel(mvCSampler, place21(pos * p.invRnd), 0.0).xy);
    [branch] if (DISPLAY_MV && p.mvSize.x > 0)
    {
        // (for every third pixel of 3 / 2 the output's size a whole number: a last place less is the texel before)
        const int2 t = int2(MUL(float2(pix) + 0.5, p.rcpHi) * float2(p.mvSize));
        v.a = motionTex.Load(int3(p.mvOrigin + clamp(t, 0, p.mvSize - 1), 0)).xy; v.b = v.a; v.c = v.a;
    }
    return v;
}
// the two most likely candidates (m: how likely A, C, B are) and their shares, times the shares' sum
struct Choice { float2 big, small, share; };
Choice choose(float3 m, Motion v)
{
    Choice c;
    const float x1 = max(m.x, m.y), y1 = min(m.x, m.y);
    const bool ca = m.x < m.y, last = x1 < m.z;
    c.big = last ? v.b : ca ? v.c : v.a;
    c.small = last ? (ca ? v.c : v.a) : y1 < m.z ? v.b : ca ? v.a : v.c;
    c.share = saturate(mad(float2(max(x1, m.z), min(x1, max(y1, m.z))), 1.1, -0.05));
    return c;
}
float2 shares(float2 k)
{
    const float2 b = k * (1.0 / max(ADD(k.x, k.y), 1e-10));
    return b.y < 1.0 / 255.0 ? float2(1.0, 0.0) : b;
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
    // (the product of two numbers of 16 bits is a fast instruction)
    const uint width = uint(p.hiSize.x) & 0xffffu, rowAt = (PACKED_ROW(8u * group.y) & 0xffffu) * width + ((li >> 3) & 6u) * width;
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
    const float2 inBlock = float2(li & 15u, (li >> 3) & 6u), corner = float2(int2(16, 8) * int2(group.xy));
    const float3 centres = float3(inBlock.x + (corner.x + 0.5), inBlock.y + (corner.y + 0.5), inBlock.y + (corner.y + 1.5));
    const float2 posx = mad(centres.xy, p.hi2rnd, p.rndOffs);
    const float posy[2] = {posx.y, mad(centres.z, p.hi2rnd.y, p.rndOffs.y)};
    // what does not depend on the sums is asked for at once
    Motion v[2];
    { FOR(r, 2) v[r] = motionAt(int2(gid.x, y0 + int(r)), float2(posx.x, posy[r])); }
    [unroll] for (uint e = 0u; e < (TEXELS + 63u) / 64u; ++e)
    {
#if PRESET_L
        const uint te = min(e * 64u + li, TEXELS - 1u);     // (no branch: conversions run on the whole wave)
        const uint tq = te * ((2048u + TILE_W - 1u) / TILE_W);
        const int3 t = int3(clamp(origin + int2(((tq & 2047u) * TILE_W) >> 11, tq >> 11), 0, last), 0);
        const float3 c = MUL(colorTex.Load(int3(p.colOrigin + t.xy, 0)).rgb, e1);
        const float4 m = mixTex.Load(t), g = gateTex.Load(t);
        const uint2 e16 = h4(float4(covTex.Load(t).xyz * float3(-0.721325, -0.721325, -1.44265), g.z));
        TA[te] = h4(float4(compress(select(or(isnan(c), isinf(c)), 0.0, min(c, COLOUR_MOST))), m.x));
        TB[te] = h4(float4(m.yz, g.xy));
        TC[te] = uint2((e16.x >> 16) | (e16.y & 0xffff0000u), (e16.y & 0xffffu) | (e16.x << 16));
#else
        const uint te = e * 64u + li;
        const uint tq = te * ((2048u + TILE_W - 1u) / TILE_W);      // (te % TILE_W, te / TILE_W)
        const uint at = texelAt(clamp(origin + int2(((tq & 2047u) * TILE_W) >> 11, tq >> 11), 0, last), p.rndSize.x);
        if (te < TEXELS) { const uint4 ab = texels.Load4(16u * at); TA[te] = ab.xy; TB[te] = ab.zw; TC[te] = texels.Load2(texelsC(p.rndSize) + 8u * at); }
#endif
    }
    [branch] if (opaqueZero != 0u) histOut[gid] = float4(v[0].a + v[0].b + v[0].c, v[1].a + v[1].b + v[1].c);     // (keeps the loads here)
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
    const int2 first = int2(cell) - origin - 1;
    const uint k0 = (uint(mad(mad(cell.y, float(TILE_W), cell.x), 8.0, -8.0 * (float(origin.y + 1) * float(TILE_W) + float(origin.x + 1)))) & 0x7f8u) >> 3;
    uint2 s0[2] = {uint2(0u, 0u), uint2(0u, 0u)}, s1[2] = {uint2(0u, 0u), uint2(0u, 0u)}, s2 = uint2(0u, 0u);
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
            // the weighted sums of the texel's pairs (one half is not used)
            const uint2 h = h4(float4(w.x, 0.0, w.y, 0.0));
            const uint w0 = low(h.x), w1 = low(h.y);
            s0[0] = add16(mul16(uint2(w0, w0), t0), s0[0]); s1[0] = add16(mul16(uint2(w0, w0), t1), s1[0]);
            s0[1] = add16(mul16(uint2(w1, w1), t0), s0[1]); s1[1] = add16(mul16(uint2(w1, w1), t1), s1[1]);
            s2 = add16(mul16(uint2(w0, w1), uint2(t2.x, t2.x)), s2);
        }
        // (never taken: the driver would otherwise load all the texels first, and ask for the history before it has summed
        // them; the registers decide how many waves share a SIMD, and they wait for memory most of the time)
        [branch] if (opaqueZero != 0u) histOut[gid] = asfloat(uint4(s0[0] + s0[1], s1[0] + s1[1] + s2)) + W[0] + W[1];
    }
    const float2 invSize = p.rcpHi;
    const float edge = (p.flags & 1u) != 0u ? -1.0 : 0.49999;       // (a reset: everywhere)
    float3 h1[2], h2[2];
    float2 q2[2], b12[2];
    float far = 0.0, sum = 0.0;         // (the sum is NaN where a position is)
    bool second[2], lost[2] = {false, false};
#define LIKELY(r) ((1.0 / W[r]) * float3(f16tof32(s0[r].y >> 16), unhalf(s1[r].x)))
    FOR(r, 2)
    {
        // the previous result along the most likely candidate (render-resolution motion has a scale of one and no offset)
        const Choice c = choose(LIKELY(r), v[r]);
        const float2 centre = float2(centres.x, r == 0u ? centres.y : centres.z);
        const float2 q = mad(p.mvScale, c.big + p.mvOffs, centre), n = abs(mad(q, invSize, -0.5));
        h1[r] = history(q, invSize);
        far = max(far, max(n.x, n.y)); sum += n.x + n.y;
        b12[r] = shares(c.share); q2[r] = ADD(centre, c.small);
        second[r] = b12[r].y > 0.0 && any(c.big != c.small);
    }
    h2[0] = h1[0]; h2[1] = h1[1];
    [branch] if (!(DISPLAY_MV && p.mvSize.x > 0) && (second[0] || second[1]))
    {
        FOR(r, 2)
        {
            const float3 other = history(q2[r], invSize);
            const float2 n = abs(mad(q2[r], invSize, -0.5));
            if (second[r]) { h2[r] = other; far = max(far, max(n.x, n.y)); sum += n.x + n.y; }
        }
    }
#if PRESET_L
    const float r2 = 1.0 / e2;
#if LDR
#define LINEAR(v) (v)
#else
#define LINEAR(v) MUL(expand(v), r2)
#endif
    FOR(r, 2) { h1[r] = LINEAR(h1[r]); h2[r] = LINEAR(h2[r]); }
#endif
    // Rare, and worked out again from the start, which leaves the registers to more waves: a position that may be outside the
    // picture, or that is no number, which leaves the pixel to this frame
    [branch] if (far > edge || isnan(sum))
    {
        FOR(r, 2)
        {
            const int2 pix = int2(gid.x, y0 + int(r)) + int(opaqueZero);
            const float2 centre = float2(pix) + 0.5, pos = mad(centre, p.hi2rnd, p.rndOffs);
            const Choice c = choose(LIKELY(r), motionAt(pix, pos));
            const bool two = shares(c.share).y > 0.0 && !(DISPLAY_MV && p.mvSize.x > 0) && any(c.big != c.small);
            const float2 q = mad(p.mvScale, c.big + p.mvOffs, centre), other = ADD(centre, c.small);
            const bool out1 = outside(q), out2 = two ? outside(other) : out1;
#if PRESET_L
            const float3 own = colorTex.Load(int3(p.colOrigin + clamp(int2(floor(pos)), 0, last), 0)).rgb;
#else
            const float3 own = min(compress(MUL(colorTex.Load(int3(p.colOrigin + clamp(int2(floor(pos)), 0, last), 0)).rgb, e2)), 1e30);
#endif
            if (out1) h1[r] = own;
            if (out2) h2[r] = own;
            lost[r] = (!out1 && (isnan(q.x) || isnan(q.y))) || (two && !out2 && (isnan(other.x) || isnan(other.y)));
#if LDR || PRESET_L     // (nor can a colour that is not finite stand in without a range compression)
            if ((out1 || out2) && !all(abs(own) < 1e30)) lost[r] = true;
#endif
        }
    }
#if PRESET_L
#define BLEND(v) (v)
#else
    const float r2 = 1.0 / e2;
#define BLEND(v) MUL(expand(v), r2)
#endif
    const uint sane = asuint(1e30);
    const bool plain = (asuint(r2) & 0x7fffffffu) < sane && (asuint(e1) & 0x7fffffffu) < sane && (asuint(r2 * e1) & 0x7fffffffu) < sane;
    const float3 top = float3(2047.0, 2047.0, 1023.0);
    float3 outA[2];
    bool keep[2] = {true, true};
    const bool edgeBlock = 16u * group.x + 16u > uint(p.hiSize.x) || 8u * group.y + 8u > uint(p.hiSize.y);
    [branch] if (edgeBlock) { keep[0] = gid.x < p.hiSize.x && y0 < p.hiSize.y; keep[1] = gid.x < p.hiSize.x && y0 + 1 < p.hiSize.y; }
    FOR(r, 2)
    {
        const float inv = 1.0 / W[r];
        const float2 c3 = unhalf(s1[r].y), g = inv * float2(c3.y, f16tof32(s2[r] >> 16));
        const float3 lin = expandColour(inv * float3(unhalf(s0[r].x), f16tof32(s0[r].y))), hist = BLEND(mad(h1[r], b12[r].x, b12[r].y * h2[r])) * e1, diff = ADD(lin, -hist);
        const float2 gate = mad(saturate(MUL(p.gain * W[r], inv * c3.x)), 1.0 - g, g);
        outA[r] = mad(diff, gate.x, hist);
        float3 outB = mad(diff, gate.y, hist);
        // (the weights' sum is never zero and all the rest is finite: otherwise only exposures out of any range leave NaN, and
        // without a range compression sums of colours beyond binary16)
        [branch] if (LDR || !plain || lost[r])
        {
            if (lost[r] || isnan(ADD(outA[r].x, outA[r].y) + outA[r].z)) outA[r] = lin;
            if (lost[r] || isnan(ADD(outB.x, outB.y) + outB.z)) outB = lin;
        }
        // 11, 11 and 10 bits, rounded: red's and blue's codes in the first bits of a word, green's in the last
        const float3 v = mad(saturate(MUL(compress(outB), PACK)), float3(2047.0 * 2097152.0, 2047.0, 1023.0 * 4194304.0), float3(1048576.0, 0.5, 2097152.0));
        const uint3 u = uint3(v);
        const int2 pix = int2(gid.x, y0 + int(r));
        [branch] if (keep[r])
        {
            histOut[pix] = float4(asfloat(asuint(compress(outA[r])) + p.historyUp), 0.0);
            packedOut.Store(4u * (rowAt + r * width + uint(pix.x)), (u.b & 0xFFC00000u) | ((u.g << 11) | (u.r >> 21)));
        }
    }
    // the half-resolution mean of the new history, over the pixels that exist: the sums of two columns. Of a pair of lanes the
    // left one works out red and green, the right one blue
    {
        float3 sum = ADD(outA[0], outA[1]);
        float scale = 0.25;
        bool two = true, kept = true;
        [branch] if (edgeBlock)
        {
            const int x = gid.x & ~1;
            if (!(y0 + 1 < p.hiSize.y)) sum = outA[0];
            two = x + 1 < p.hiSize.x; kept = x < p.hiSize.x && y0 < p.hiSize.y;
            scale = (two ? 0.5f : 1.0f) * (y0 + 1 < p.hiSize.y ? 0.5f : 1.0f);
        }
        const bool left = (lid.x & 1) == 0;
        const float a = left ? sum.r : sum.b, sent = left ? sum.b : sum.r, got = QuadReadAcrossX(sent), green = QuadReadAcrossX(sum.g);
        float2 both = float2(ADD(a, got), ADD(sum.g, green));
        [branch] if (edgeBlock) { if (!two) both = left ? sum.rg : float2(got, 0.0); }
        const float2 code = CODE10(saturate(MUL(compress2(both * scale), PACK)), 1.0);
        const float blue = QuadReadAcrossX(code.x);
        [branch] if (left && kept)
        {
            const float3 c = float3(code, blue);
            float3 v = c * (1.0 / 1023.0);
            [branch] if ((p.flags & 2u) != 0u) v = mad(mad(v, -1023.0, c), 1.0 / 1023.0, v);     // the f32 nearest to the quotient
            halfOut[int2(gid.x, y0) >> 1] = float4(v, 0.0);
        }
    }
#if ROWS_FLOW
    rowDone(turn.rebuilt, group.y, li);
#endif
}
