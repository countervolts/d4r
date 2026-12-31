// Preset F's downsampler on AMD's D3D12 driver for a 64-lane wave: engine/rr/rr2_down64.comp, which describes the method.
// A workgroup is 16 x 16 output pixels: 128 invocations filter four outputs of one of the 28 source rows each, then two rows
// of an output column.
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
// The layer's texels under a block and one more on every side, each read once: 13 x 13 at 3/2 scaling, 19 x 19 at most
#define SIDE 19
groupshared uint2 texels[SIDE * SIDE];
int2 away(float2 v) { return int2(trunc(v + asfloat((asuint(v) & 0x80000000u) | 0x3F000000u))); }     // to the nearest, a half away from zero
int2 texelOf(int2 p) { return away(PF2(120) + mad(float2(p) + 0.5, PF2(104), -0.5)); }                // of the render size, under an output pixel
half4 texel(int x, int y)
{
    const uint2 v = texels[y * SIDE + x];
    return asfloat16(uint16_t4(uint16_t(v.x & 0xffffu), uint16_t(v.x >> 16), uint16_t(v.y & 0xffffu), uint16_t(v.y >> 16)));
}
#else
RWTexture2D<float4> S40 : register(u3);   // rgba16f
RWByteAddressBuffer values : register(u5);
#endif
#include "rtx_texture.hlsli"
groupshared uint rows[32 * 16 * 3 / 2];      // two binary16 a word, of a pair of columns: red green, blue red, green blue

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

[WaveSize(64)]
[numthreads(16, 8, 1)]
void d4r_entry(uint3 groupId : SV_GroupID, uint3 threadId : SV_GroupThreadID, uint item : SV_GroupIndex)
{
    const int2 lid = int2(threadId.xy);
#if ROWS_FLOW
    groupId.y += turn.row;
#endif
    const int2 dst0 = PI2(128), dst1 = min(PI2(136), PI2(8));
    // the tile's source rectangle holds every tap of its outputs
    const int2 src0 = PI2(152), last = min(PI2(0), PI2(160)) - 1;
    const int stride = int(PU(144));
    const int2 block = dst0 + 16 * int2(groupId.xy), base = 3 * block / 2 - 2;
#if ROWS_FLOW       // the filter's rows of 32 pixels under the block's taps
    rowWait((max(base.y, src0.y) - src0.y) >> 5, (min(base.y + 27, last.y) - src0.y) >> 5, uint(stride + 15) >> 4, item);
#endif
    [branch] if (item < 112u)
    {
        const int x0 = base.x + 6 * int(item & 3u), row = stride * (clamp(base.y + int(item >> 2), src0.y, last.y) - src0.y) - src0.x;
        const uint rgAt = PU(24), bAt = PU(32);
        float16_t3 t[10];
        // away from the rectangle's sides the ten texels are one run
        [branch] if (base.x >= src0.x && base.x + 27 <= last.x)
        {
            const uint a = uint(row + x0), rg = rgAt + 4u * a, b = bAt + 2u * a;
            const uint4 w0 = arena.Load4(rg), w1 = arena.Load4(rg + 16u);
            const uint2 w2 = arena.Load2(rg + 32u);
            const uint w[10] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2.x, w2.y};
            // the ten blues lie in six words, from the first or the second half of the first one on
            const uint4 h0 = arena.Load4(b & ~3u);
            const uint2 h1 = arena.Load2((b & ~3u) + 16u);
            const uint h[6] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y};
            const bool odd = (b & 2u) != 0u;
            [unroll] for (uint k = 0u; k < 10u; ++k)
                t[k] = rgb(w[k], (k & 1u) == 0u ? (odd ? h[k >> 1] >> 16 : h[k >> 1]) : (odd ? h[(k + 1u) >> 1] : h[k >> 1] >> 16));
        }
        else
        {
            [unroll] for (int k = 0; k < 10; ++k)
            {
                const uint a = uint(row + clamp(x0 + k, src0.x, last.x));
                t[k] = rgb(arena.Load(rgAt + 4u * a), uint(arena.Load<uint16_t>(bAt + 2u * a)));
            }
        }
        // four outputs, each within the range of its taps: centred on texels 2, 4, 5 and 7, or 3, 4, 6 and 7 from an odd column on
        float16_t3 v[4];
        const float16_t3 a1 = min(t[5], t[6]), b1 = max(t[5], t[6]);
        [branch] if ((block.x & 1) == 0)
        {
            const float16_t3 a0 = min(t[3], t[4]), a2 = min(a0, a1), b0 = max(t[3], t[4]), b2 = max(b0, b1);
            v[0] = clamp(taps(t[0], t[1], t[2], t[3], t[4]), min(min(t[0], t[1]), min(t[2], a0)), max(max(t[0], t[1]), max(t[2], b0)));
            v[1] = clamp(odds(t[2], t[3], t[4], t[5], t[6]), min(t[2], a2), max(t[2], b2));
            v[2] = clamp(taps(t[3], t[4], t[5], t[6], t[7]), min(t[7], a2), max(t[7], b2));
            v[3] = clamp(odds(t[5], t[6], t[7], t[8], t[9]), min(min(t[7], t[8]), min(t[9], a1)), max(max(t[7], t[8]), max(t[9], b1)));
        }
        else
        {
            const float16_t3 a0 = min(min(t[2], t[3]), t[4]), a2 = min(min(t[7], t[8]), a1), b0 = max(max(t[2], t[3]), t[4]), b2 = max(max(t[7], t[8]), b1);
            v[0] = clamp(odds(t[1], t[2], t[3], t[4], t[5]), min(min(t[1], t[5]), a0), max(max(t[1], t[5]), b0));
            v[1] = clamp(taps(t[2], t[3], t[4], t[5], t[6]), min(a0, a1), max(b0, b1));
            v[2] = clamp(odds(t[4], t[5], t[6], t[7], t[8]), min(t[4], a2), max(t[4], b2));
            v[3] = clamp(taps(t[5], t[6], t[7], t[8], t[9]), min(t[9], a2), max(t[9], b2));
        }
        [unroll] for (uint q = 0u; q < 2u; ++q)
        {
            const uint3 a = asuint16(v[2u * q]), b = asuint16(v[2u * q + 1u]);
            const uint at = item * 6u + 3u * q;
            rows[at] = a.x | (a.y << 16); rows[at + 1u] = a.z | (b.x << 16); rows[at + 2u] = b.y | (b.z << 16);
        }
    }
#if LAYER
    const int2 low = texelOf(block) - 1, side = min(texelOf(block + 15) + 2 - low, SIDE);
    {
        const int2 at0 = PI2(216), end = PI2(96);
        [unroll] for (int part = 0; part < 6; ++part)
        {
            const int2 from = int2(part >= 3 ? 16 : 0, 8 * (part % 3));
            [branch] if (all(from < side))
            {
                const int2 cell = from + lid;
                [branch] if (all(cell < side))
                {
                    const float4 v = float4(LAYER_IN.Load(int3(at0 + clamp(low + cell, 0, end), 0)));
                    texels[cell.y * SIDE + cell.x] = uint2(f32tof16(v.x) | (f32tof16(v.y) << 16), f32tof16(v.z) | (f32tof16(v.w) << 16));
                }
            }
        }
    }
#endif
    GroupMemoryBarrierWithGroupSync();
    const int2 pix = block + int2(lid.x, 2 * lid.y);
    if (any(pix >= dst1)) return;
    const bool second = (lid.x & 1) != 0;       // of the pair of columns
    const uint o = uint(3 * lid.y * 8 + (lid.x >> 1)) * 3u + uint(lid.x & 1);
    float16_t3 t[7];
    { [unroll] for (uint k = 0u; k < 7u; ++k) { const uint a = rows[o + k * 24u], b = rows[o + k * 24u + 1u]; t[k] = second ? rgb((a >> 16) | (b << 16), b >> 16) : rgb(a, b); } }
    float16_t3 v[2];
    [branch] if ((block.y & 1) == 0)
    {
        const float16_t3 lo = min(min(t[2], t[3]), t[4]), hi = max(max(t[2], t[3]), t[4]);
        v[0] = clamp(taps(t[0], t[1], t[2], t[3], t[4]), min(min(t[0], t[1]), lo), max(max(t[0], t[1]), hi));
        v[1] = clamp(odds(t[2], t[3], t[4], t[5], t[6]), min(min(t[5], t[6]), lo), max(max(t[5], t[6]), hi));
    }
    else
    {
        const float16_t3 lo = min(min(t[2], t[3]), min(t[4], t[5])), hi = max(max(t[2], t[3]), max(t[4], t[5]));
        v[0] = clamp(odds(t[1], t[2], t[3], t[4], t[5]), min(t[1], lo), max(t[1], hi));
        v[1] = clamp(taps(t[2], t[3], t[4], t[5], t[6]), min(t[6], lo), max(t[6], hi));
    }
    const float lastCode = asfloat(params.Load(424));       // outputCode's
    // the curve's inverse, (10^(v / 0.36) - 1) / 100, and the exposure
    const float K = 3.3219280948873622 / 0.36;
#if LAYER
    // The layer: its own picture blended with the one of the frame before, which is moved with the picture and kept within the
    // range of the 3 x 3 texels around the pixel; then the picture under what the layer lets through. All at the exposure
    const float2 exposure = asfloat(values.Load2(PU(72) & ~3u));
    const float back = 1.0 / exposure.x, share = PF(204);
    const int2 c0 = texelOf(pix) - low, c1 = texelOf(pix + int2(0, 1)) - low;
    half4 lo[4], hi[4];
    { [unroll] for (int j = 0; j < 4; ++j)
    {
        const int y = min(c0.y - 1 + j, side.y - 1);
        const half4 a = texel(c0.x - 1, y), b = texel(c0.x, y), c = texel(c0.x + 1, y);
        lo[j] = min(min(a, b), c); hi[j] = max(max(a, b), c);
    } }
    const half4 loMid = min(lo[1], lo[2]), hiMid = max(hi[1], hi[2]);
    // most blocks without particles are empty: nothing to read or blend there
    const bool some = WaveActiveAnyTrue(any(max(hiMid, max(hi[0], hi[3])) > half(0.0)) || any(min(loMid, min(lo[0], lo[3])) < half(0.0)));
    const bool moved = any(params.Load2(80) != 0u), history = (PU(196) & 0xffffu) == 0u;
    const float2 area = float2(PI2(8)), about = 1.0 / area, jitter = PF2(288);
    const float2 size = mad(about, mad(-area, about, 1.0), about);        // (rounded as an RTX card's; this card's own may be a last place short)
    // the layer's picture may be larger than the part in use, which begins at its origin: Unreal Engine pads its targets
    uint2 whole;
    LAYER_IN.GetDimensions(whole.x, whole.y);
    const uint2 used = uint2(PI2(96) + 1);
    [unroll] for (int r = 0; r < 2; ++r)
    {
        const int2 p = pix + int2(0, r);
        float3 lin = mad(exp2(clamp(float3(v[r]), 1e-4, 3.0) * K), 0.01, -0.01);
        float4 over = 0.0;
        [branch] if (some)
        {
            const float2 q = float2(p), qc = q + 0.5, qj = jitter + q;
            const float a = all(abs(float2(away(qj)) - qj) < 0.5) ? share : share * share;
            float2 at = size * (jitter + qc);
            if (any(whole != used)) at = min(at * float2(used), float2(used) - 0.5) / float2(whole);
            const float4 now = float4(LAYER_IN.SampleLevel(sLINEAR, place21(at), 0.0)) * float4(exposure.xxx, 1.0);
            float4 old = now;
            [branch] if (history)
            {
                float2 motion = 0.0;
                [branch] if (moved) motion = PF2(112) * MOTION.Load(int3(PI2(88) + clamp(r == 0 ? c0 + low : c1 + low, 0, PI2(96)), 0)).xy;
                old = float4(LAYER_OLD.SampleLevel(sLINEAR, place21(size * (motion + qc)), 0.0)) * float4((1.0 / max(exposure.y, 0.005) * exposure.x).xxx, 1.0);
                const bool next = c1.y > c0.y;
                const float4 a0 = float4(r == 0 || !next ? min(loMid, lo[0]) : min(loMid, lo[3])), b0 = float4(r == 0 || !next ? max(hiMid, hi[0]) : max(hiMid, hi[3]));
                old = clamp(old, a0 * float4(exposure.xxx, 1.0), max(b0 * float4(exposure.xxx, 1.0), 1.17549435e-38));
            }
            over = mad(a, now, old * (1.0 - a));
            lin = mad(lin, 1.0 - over.w, over.rgb);
        }
        if (p.y < dst1.y)
        {
            LAYER_OUT[p] = over;
            S40[PI2(48) + p] = float4(outputCode(lin * back, lastCode), 1.0);
        }
    }
#else
    const float inv = 0.01 / asfloat(values.Load(0));
    [unroll] for (int r = 0; r < 2; ++r)
    {
        const float3 lin = mad(exp2(clamp(float3(v[r]), 1e-4, 3.0) * K), inv, -inv);
        // (the store truncates to binary16, as the formatted one of NVIDIA's kernel does)
        if (pix.y + r < dst1.y) S40[PI2(48) + pix + int2(0, r)] = float4(outputCode(lin, lastCode), 1.0);
    }
#endif
}
