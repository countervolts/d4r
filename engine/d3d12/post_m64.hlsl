// ../post_m64.comp for AMD's D3D12 driver: preset M's and L's reconstruction for a 64-lane wave, a lane two pixels of a column.
// That file describes the method. Against it:
//   - the driver truncates f32 to binary16 in casts: a texel's values get half a place first, and its weights go through AGS's
//     conversion, which rounds, so that the colours have the weights of the sum they are divided by. The history's store truncates
//     as well, as the exact set's and NVIDIA's do, and a picture at rest gets darker. PostParams.historyUp ([DLSS] RoundHistory)
//     rounds it (windows-m-tuning.md has the numbers);
//   - PRESET_L is preset L's, as there;
//   - the picture goes to a buffer (PostParams.hiSize.x words a row), as on Vulkan, where the exact set has an image.
#define ROUNDED 1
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
#undef HOLD         // (the stage has no raw buffer that it may write at any time)
#define HOLD(x) [branch] if (opaqueZero != 0u) { uint keep = 0u; x halfOut[uint2(0u, 0u)] = asfloat(keep); }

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

// The motion at a pixel: the candidates A, B and C, a vector's two halves in a word, which a choice takes in one instruction; or, at the
// output's size, the game's own in f32 in the first two
struct Motion { uint a, b, c; };
Motion motionAt(float2 centre)
{
    Motion m;
#if DISPLAY_MV
    [branch] if (p.mvSize.x > 0)
    {
        // (kept in this order of products, which a zero that the driver does not know preserves: for every third pixel of 3 / 2 the
        // output's size the result is a whole number, and a last place less is the texel before)
        const int2 t = int2(mad(centre, p.rcpHi, asfloat(opaqueZero)) * float2(p.mvSize));
        const float2 own = motionTex.Load(int3(p.mvOrigin + clamp(t, 0, p.mvSize - 1), 0)).xy;
        m.a = asuint(own.x); m.b = asuint(own.y); m.c = 0u;
    }
    else
#endif
    {
        const float2 pos = mad(centre, p.hi2rnd, p.rndOffs);
        const int2 near = int2(pos);
        m.a = bits(mvATex.Load(int3(near, 0)).xy); m.b = bits(mvBTex.Load(int3(near, 0)).xy);
        m.c = bits(mvCTex.SampleLevel(mvCSampler, place21(clamp(pos, 0.5, float2(p.rndSize) - 0.5) * p.invRnd), 0.0).xy);
    }
    return m;
}

// whether the previous result would come from outside the picture, and this frame's own colour, which then stands in for it
bool outside(float2 q)
{
    const float2 inv2 = 2.0 / float2(p.hiSize);
    return or(p.reset != 0u, max(abs(mad(q.x, inv2.x, -1.0)), abs(mad(q.y, inv2.y, -1.0))) > 1.0);
}
float3 ownColour(float2 centre, float e2)
{
    const int2 t = clamp(int2(mad(centre, p.hi2rnd, p.rndOffs)), 0, p.rndSize - 1);
    const float3 own = mapped(e2 * colorTex.Load(int3(p.colOrigin + t, 0)).rgb);
#if !LDR && !PRESET_L
    return pack(max(own, 1e-4));
#else
    return own;
#endif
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
    lanes(group.xy);
    p = params.Load<PostParams>(0u);
    const int2 origin = int2(p.hi2rnd * float2(16 * int2(group.xy))) - 2, last = p.rndSize - 1;
#if LDR
    const float e1 = 1.0, e2 = 1.0;
#else
    const float e1 = p.expo == 0.0 ? 1.0 : p.expo, e2 = p.expoPrev == 0.0 ? 1.0 : p.expoPrev;
#endif
    // The centre of a lane's pixel in the even row; the other's is one below. This is the only place that is kept, and all others are
    // worked out of it where they are needed: the fewer registers, the more waves share a SIMD, where most of them wait for memory
    const float2 centre0 = float2(float(li & 15u), 2.0 * float(li >> 4)) + (16.0 * float2(group.xy) + 0.5);
#define CENTRE(r) float2(centre0.x, (r) == 0u ? centre0.y : centre0.y + 1.0)
    // (asked for together with the tile's texels, so that the wave waits once)
    Motion motion[2];
    [unroll] for (uint rm = 0u; rm < 2u; ++rm) motion[rm] = motionAt(CENTRE(rm));
    [unroll] for (uint e = 0u; e < (TEXELS + 127u) / 128u; ++e)
    {
        const uint te = e * 128u + li;
        [branch] if (te < TEXELS)
        {
            const float tileRow = floor(mad(float(te), 1.0 / float(TILE_W), 0.5 / float(TILE_W)));
            int2 t = int2(float2(mad(tileRow, -float(TILE_W), float(te)), tileRow) + float2(origin));
            [branch] if (any(origin < 0) || any(origin + int2(TILE_W, TILE_H) - 1 > last)) t = clamp(t, 0, last);
            const float3 c0 = colorTex.Load(int3(p.colOrigin + t, 0)).rgb;
            const float4 m = mixTex.Load(int3(t, 0));
            const float16_t4 g = gateTex.Load(int3(t, 0));
            HOLD([unroll] for (uint ra = 0u; ra < 2u; ++ra) keep ^= motion[ra].a ^ motion[ra].b ^ motion[ra].c;
                 keep ^= asuint(c0.x) ^ asuint(m.x) ^ uint(asuint16(g.x));)
            const float3 c = e1 * c0;
            float3 l = min(c, 32752.0);
            // (0 for what is not a number or minus infinity, which the sum shows)
            [branch] if (WaveActiveAnyTrue(!(c.r + c.g + c.b > -INF))) l = select(c > -INF, l, 0.0);
#if !LDR
            l = log2(max(mad(l, 100.0, 1.0), 1e-4)) * G;
#endif
            TA[te] = packTile(float4(l, m.x));
            TB[te] = uint2(bits(g.xy), bits(g.zw));
            TC[te] = packTile(float4(headCov(m, p.sigma) * float3(-0.721325, -0.721325, -1.44265), 0.0));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // the two rows' sums over the texels: colour and motion C's weight, the gates and motion A's. In words of two halves, or each of the
    // sixteen sums takes a register of its own
    uint2 s0[2] = {uint2(0u, 0u), uint2(0u, 0u)}, s1[2] = {uint2(0u, 0u), uint2(0u, 0u)};
    float W[2] = {0.0, 0.0};
    float2 wide[2];     // motion C's and A's weight again with the last texel's share unrounded: what the differences of weights below are made of
    {
        // the odd row takes the even row's texel rows
        const float2 pos = mad(centre0, p.hi2rnd, p.rndOffs);
        const float below = mad(centre0.y + 1.0, p.hi2rnd.y, p.rndOffs.y);
        const float2 cell = floor(pos - 0.5), d0 = (cell + 0.5) - pos;
        const float d1 = (cell.y + 0.5) - below;
        // the first texel's place in the tile, in f32 with two more bits, which take the driver's mask and shift into one instruction
        const float tile0 = -4.0 * (float(origin.y + 1) * float(TILE_W) + float(origin.x + 1));
        const uint k0 = (uint(int(mad(mad(cell.y, float(TILE_W), cell.x), 4.0, tile0))) & 0x3fcu) >> 2;
        [unroll] for (uint i = 0u; i < TAPS; ++i)
        {
            const float dx = d0.x + (float(i) - 1.0), sq = dx * dx;
            [unroll] for (uint j = 0u; j < TAPS; ++j)
            {
                const uint k = k0 + (j * TILE_W + i);
                const uint2 c = TC[k], t0 = TA[k], t1 = TB[k];
                const float2 cxy = unhalf(c.x);
                const float ex = sq * cxy.x, ey = dx * f16tof32(c.y), dy0 = d0.y + (float(j) - 1.0), dy1 = d1 + (float(j) - 1.0);
                const float2 w = float2(exp2(mad(dy0, mad(dy0, cxy.y, ey), ex)), exp2(mad(dy1, mad(dy1, cxy.y, ey), ex)));
                W[0] += w.x; W[1] += w.y;
                const uint2 h = h4(float4(w.x, 0.0, w.y, 0.0));
                [unroll] for (uint r = 0u; r < 2u; ++r)
                {
                    const uint both = low(r == 0u ? h.x : h.y);
                    if (i == TAPS - 1u && j == TAPS - 1u)
                        wide[r] = mad(float2(f16tof32(t0.y >> 16), f16tof32(t1.y >> 16)), f16tof32(r == 0u ? h.x : h.y),
                                      float2(f16tof32(s0[r].y >> 16), f16tof32(s1[r].y >> 16)));
                    s0[r] = add16(mul16(uint2(both, both), t0), s0[r]); s1[r] = add16(mul16(uint2(both, both), t1), s1[r]);
                }
            }
        }
        // (or the driver works a part of the sums out behind the history's reads, and keeps the texels' weights until then)
        HOLD([unroll] for (uint r = 0u; r < 2u; ++r) keep ^= s0[r].x ^ s0[r].y ^ s1[r].x ^ s1[r].y ^ asuint(W[r]) ^ asuint(wide[r].x) ^ asuint(wide[r].y);)
    }
    const float2 invSize = p.rcpHi;
    const bool edge = 16 * int(group.x) + 16 > p.hiSize.x || 16 * int(group.y) + 16 > p.hiSize.y;      // some pixels are outside
    const float ratio = e1 / e2;
#if DISPLAY_MV
    const bool display = p.mvSize.x > 0;
#else
    const bool display = false;
#endif
    // Both rows' choice before the first history is read. Of each row: 1 / the texels' weights, the two most likely of the motion candidates
    // A, C and B, and the second one's share, 0 if there is none
    float invW[2], share[2];
    uint2 pair[2];
    [unroll] for (uint rc = 0u; rc < 2u; ++rc)
    {
        const Motion mv = motion[rc];
        const float inv = 1.0 / W[rc];
        float b2 = 0.0;
        uint big = mv.a, small = mv.b;
        [branch] if (!display)
        {
            const float wa = wide[rc].y, wc = wide[rc].x, wb = W[rc] - wa - wc;
            const bool s1st = halves(s1[rc]).w < halves(s0[rc]).w;
            const uint v1 = select(s1st, mv.c, mv.a);
            const float x1 = max(wa, wc), y1 = min(wa, wc), y2 = max(y1, wb);
            const uint v2 = select(y1 < wb, mv.b, select(s1st, mv.a, mv.c));
            const bool s2nd = x1 < y2;
            big = select(s2nd, v2, v1); small = select(s2nd, v1, v2);
            const float k1 = saturate(mad(max(x1, y2) * inv, 1.1, -0.05)), k2 = saturate(mad(min(x1, y2) * inv, 1.1, -0.05));
            b2 = select(any(halves(big) != halves(small)), k2 / (k1 + k2), 0.0);
        }
        invW[rc] = inv; share[rc] = b2; pair[rc] = uint2(big, small);
    }
    float3 sum = 0.0;
    int2 pix;
    uint place;     // the pixel's, in the packed picture
    [unroll] for (uint r = 0u; r < 2u; ++r)
    {
        const float2 centre = CENTRE(r);
        const float inv = invW[r], b2 = share[r];
        // where the pixel was by the two
        float2 q1, q2;
        [branch] if (display)
        {
            // (the product with a zero that the driver does not know: it would fuse it with the sum, and leave out its rounding)
            q1 = centre + mad(p.mvScale, asfloat(pair[r]) + p.mvOffs, asfloat(opaqueZero));
            q2 = q1;
        }
        else { q1 = centre + unhalf(pair[r].x); q2 = centre + unhalf(pair[r].y); }
#define SECOND (b2 >= 1.0 / 255.0)
        // the previous result there. Nearly no wave has a pixel that comes from outside the picture: that one's own colour is worked out behind
        // the history's reads, and not in registers that every wave would keep for it
        const bool anyOut = WaveActiveAnyTrue(or(outside(q1), and(SECOND, outside(q2))));
#define OR_OWN(q, v) [branch] if (anyOut) v = select(outside(q), ownColour(centre + float(opaqueZero), e2), v);
        float3 kept = history(q1, invSize);
#if PRESET_L        // L blends in linear light
        float seen = kept.z;
        kept = unpack(kept);
#endif
        OR_OWN(q1, kept)
        [branch] if (SECOND)
        {
            float3 h2 = history(q2, invSize);
#if PRESET_L
            seen += h2.z;
            h2 = unpack(h2);
#endif
            OR_OWN(q2, h2)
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
        const float3 cur = inv * float3(halves(s0[r]).rgb), lin = unpack(cur);
        // this frame's colour where a motion vector is not a number. unpack makes a number of it, hence seen
        bool lost = !(abs(hist.x + hist.y + seen) < INF);
        [branch] if (WaveActiveAnyTrue(lost))
        {
#if !LDR && !PRESET_L
            // (without a second candidate an infinite value counts as no number, as in the difference of two equal ones)
            hist = mad(unpack(asfloat(select(and(!SECOND, asuint(kept) == 0x7F800000u), 0x7FC00000u, asuint(kept)))), ratio, 1.0 - ratio);
            lost = !(abs(hist.x + hist.y + seen) < INF);
#endif
            hist = select(lost, lin, hist);
        }
        const float16_t4 gates = halves(s1[r]);
        const float g0 = saturate(p.gain * float(gates.x));
        const float2 gg = float2(gates.yz) * inv, gate = mad(g0, 1.0 - gg, gg);
        const float3 diff = lin - hist, outA = mad(diff, gate.x, hist), outB = mad(diff, gate.y, hist);
        const float3 top = float3(2047.0, 2047.0, 1023.0);
        const uint3 u = uint3(clamp(mad(pack(outB), PACK * top, 0.5), 0.0, top));
        if (r == 0u) { pix = int2(centre); place = mul24(uint(pix.y), 4u * uint(p.hiSize.x)) + 4u * uint(pix.x); }
        else { ++pix.y; place += 4u * uint(p.hiSize.x); }
        [branch] if (!edge) { store(pix, place, outA, u); sum += outA; }
        else [branch] if (all(pix < p.hiSize)) { store(pix, place, outA, u); sum += outA; }
    }
    // the half-resolution mean of the new history, over the pixels that exist
    const float3 both = sum + QuadReadAcrossX(sum);
    [branch] if ((li & 1u) == 0u)
    {
        [branch] if (!edge) storeHalf(pix, both * 0.25);
        else [branch] if (pix.x < p.hiSize.x && pix.y <= p.hiSize.y)        // (pix is the odd row's; literals without the f are 64-bit floats to the driver)
            storeHalf(pix, both * ((pix.x + 1 < p.hiSize.x ? 0.5f : 1.0f) * (pix.y < p.hiSize.y ? 0.5f : 1.0f)));
    }
#if ROWS_FLOW
    rowSignal(group.y, li);
#endif
}
