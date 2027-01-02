// ../down_m64.comp for AMD's D3D12 driver: presets M's downsample for a 64-lane wave, which that file describes. A
// workgroup is 64 x 8 output pixels: an invocation filters eight columns of a source row, then four rows of an output column.
// (A wave then has the same output rows in all its lanes, and their places are the scalar unit's work.)
#include "w64.hlsli"
struct DownParams {
    int2 srcSize, outOrigin, colOrigin, colSize;
    float2 out2rnd, rndOffs;
    float expo, last;       // last: rtx_texture.hlsli's outputCode
};
#ifndef LDR
#define LDR 0
#endif
#define BLOCK_X 64
#define BLOCK_Y 8
#define TILE_H (3 * BLOCK_Y / 2 + 4)     // source rows of the block
ByteAddressBuffer params : register(t0);
Texture2D<float4> colorTex : register(t1);
#if OUTPUT_E5B9G9R9
RWTexture2D<uint> outImg : register(u2);        // copied raw into the R9G9B9E5 output (runtime_m_d3d12.cpp)
#else
RWTexture2D<float4> outImg : register(u2);
#endif
#if ROWS_FLOW       // in turns with the reconstruction, without a barrier
globallycoherent RWByteAddressBuffer src : register(u3);
globallycoherent RWByteAddressBuffer rowsDone : register(u4);
#define ROWS_BUFFER rowsDone
#include "rows64.hlsli"
#else
ByteAddressBuffer src : register(t3);
#endif
groupshared uint2 rows[TILE_H * BLOCK_X];       // red and green, blue

#if OUTPUT_E5B9G9R9
// ../output_store.glsl: rounded to nearest; NaN and negative values store zero, overflow the maximum
uint finalOutputValue(float4 value, float last)
{
    const float3 c = min(max(value.rgb, 0.0), float(511u << 16u));
    const float top = max(c.r, max(c.g, c.b));
    const int floorLog2 = top > 0.0 ? int((asuint(top) >> 23u) & 255u) - 127 : -127;
    int e = max(-16, floorLog2) + 16;
    float scale = asfloat(uint(9 + 15 - e + 127) << 23);
    if (uint(floor(top * scale + 0.5)) == 512u) { e += 1; scale *= 0.5; }
    const uint3 m = uint3(floor(c * scale + 0.5));
    return m.r | (m.g << 9u) | (m.b << 18u) | (uint(e) << 27u);
}
#else       // (rgba16f: the driver's store truncates, as the exact set's does)
float4 finalOutputValue(float4 value, float last) { return float4(outputCode(value.rgb, last), value.a); }
#endif

// the five taps of an even output coordinate, in binary16 from the first texel on; an odd one has the weights mirrored
float16_t3 taps(float16_t3 a, float16_t3 b, float16_t3 c, float16_t3 d, float16_t3 e)
{
    return mad(e, -0.038299560546875h, mad(d, 0.3720703125h, mad(c, 0.6201171875h, mad(b, 0.0872802734375h, a * -0.041351318359375h))));
}
float16_t3 odds(float16_t3 a, float16_t3 b, float16_t3 c, float16_t3 d, float16_t3 e)
{
    return mad(e, -0.041351318359375h, mad(d, 0.0872802734375h, mad(c, 0.6201171875h, mad(b, 0.3720703125h, a * -0.038299560546875h))));
}
#if LDR
static const float3 UNIT = float3(1.0 / 2047.0, 1.0 / 2047.0, 1.0 / 1023.0);        // a colour's step in the packed picture
#else
static const float3 UNIT = float3(0.0011968734906986356, 0.0011968734906986356, 0.002394916955381632);  // code / (2047 or 1023) / PACK
#endif
float16_t3 rgb(uint2 w) { return asfloat16(uint16_t3(uint16_t(w.x), uint16_t(w.x >> 16), uint16_t(w.y))); }
// Two colours of the packed picture. (A code of up to 11 bits is, as binary16's bits, code / 2^24. The green one is taken as an
// integer: a field in the middle of a word is one instruction then)
void unpack(uint a, uint b, out float16_t3 x, out float16_t3 y)
{
    const float R = UNIT.r * 16777216.0, B = UNIT.b * 16777216.0;
    const float2 g = float2(float((a >> 11) & 2047u), float((b >> 11) & 2047u)) * UNIT.g;
    const uint2 rg = h4(float4(f16tof32(a & 2047u) * R, g.x, f16tof32(b & 2047u) * R, g.y)), bb = h4(float4(f16tof32(a >> 22) * B, f16tof32(b >> 22) * B, 0.0, 0.0));
    x = float16_t3(halves(rg.x), halves(bb.x).x); y = float16_t3(halves(rg.y), halves(bb.x).y);
}
// four outputs from ten texels in a row: centred on the texels 2, 4, 5 and 7, each within the range of its taps
void filter4(float16_t3 t[10], out float16_t3 v[4])
{
    const float16_t3 a0 = min(t[3], t[4]), a1 = min(t[5], t[6]), a2 = min(a0, a1), b0 = max(t[3], t[4]), b1 = max(t[5], t[6]), b2 = max(b0, b1);
    v[0] = clamp(taps(t[0], t[1], t[2], t[3], t[4]), min(min(t[0], t[1]), min(t[2], a0)), max(max(t[0], t[1]), max(t[2], b0)));
    v[1] = clamp(odds(t[2], t[3], t[4], t[5], t[6]), min(t[2], a2), max(t[2], b2));
    v[2] = clamp(taps(t[3], t[4], t[5], t[6], t[7]), min(t[7], a2), max(t[7], b2));
    v[3] = clamp(odds(t[5], t[6], t[7], t[8], t[9]), min(min(t[7], t[8]), min(t[9], a1)), max(max(t[7], t[8]), max(t[9], b1)));
}

[WaveSize(64)] [numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint id : SV_GroupIndex)
{
    const DownParams p = params.Load<DownParams>(0u);
#if ROWS_FLOW
    group.y += turn.row;
#endif
    const int2 base = int2(3 * BLOCK_X / 2, 3 * BLOCK_Y / 2) * int2(group.xy) - 2;
#if ROWS_FLOW       // the reconstruction's rows of 16x16 pixels under the block's taps
    rowWait(max(base.y, 0) / 16, min(base.y + TILE_H - 1, p.srcSize.y - 1) / 16, uint(p.srcSize.x + 15) / 16u, id);
#endif
    // (16 rows of 8 segments: every invocation has one, 16 texels for 8 outputs)
    {
        uint w[16];
        // away from the picture's sides the codes are one run. (The row's place is one product of 16 bits with a sum)
        [branch] if (all(base >= 0) && base.x + 3 * BLOCK_X / 2 + 4 <= p.srcSize.x && base.y + TILE_H <= p.srcSize.y)
        {
            const uint at = uint(uint16_t(id >> 3)) * uint(uint16_t(4 * p.srcSize.x)) + 48u * (id & 7u) + WaveReadLaneFirst(4u * uint(base.y * p.srcSize.x + base.x));
            [unroll] for (uint k = 0u; k < 16u; k += 4u) { const uint4 v = src.Load4(at + 4u * k); w[k] = v.x; w[k + 1u] = v.y; w[k + 2u] = v.z; w[k + 3u] = v.w; }
        }
        else
        {
            const int x0 = base.x + 12 * int(id & 7u), row = clamp(base.y + int(id >> 3), 0, p.srcSize.y - 1) * p.srcSize.x;
            [unroll] for (int k = 0; k < 16; ++k) w[k] = src.Load(4u * uint(row + clamp(x0 + k, 0, p.srcSize.x - 1)));
        }
        float16_t3 t[16], o[8];
        { [unroll] for (uint k = 0u; k < 16u; k += 2u) unpack(w[k], w[k + 1u], t[k], t[k + 1u]); }
        [unroll] for (uint s = 0u; s < 2u; ++s)
        {
            float16_t3 part[10], v[4];
            { [unroll] for (uint k = 0u; k < 10u; ++k) part[k] = t[6u * s + k]; }
            filter4(part, v);
            { [unroll] for (uint q = 0u; q < 4u; ++q) o[4u * s + q] = v[q]; }
        }
        { [unroll] for (uint q = 0u; q < 8u; ++q) { const uint16_t3 h = asuint16(o[q]); rows[8u * id + q] = uint2(uint(h.x) | (uint(h.y) << 16), uint(h.z)); } }
    }
    GroupMemoryBarrierWithGroupSync();
    // (two waves, each with four output rows of the block's 64 columns)
    const int2 pix = int2(group.xy) * int2(BLOCK_X, BLOCK_Y) + int2(int(id & 63u), 4 * int(WaveReadLaneFirst(id >> 6) & 1u));
    const int2 end = (2 * p.srcSize + 1) / 3;       // 3 pix + 1 < 2 srcSize inside: the source is 1.5 times the output, rounded up
    [branch] if (pix.x < end.x && pix.y < end.y)
    {
        float16_t3 t[10], v[4];
        { [unroll] for (uint k = 0u; k < 10u; ++k) t[k] = rgb(rows[uint(uint16_t(id >> 6)) * (5u * BLOCK_X) + id + k * BLOCK_X]); }      // from row 6 * (id >> 6) on
        filter4(t, v);
        // (cut at 0, a position needs no rounding down)
        const int cx = clamp(int((float(pix.x) + 0.5) * p.out2rnd.x + p.rndOffs.x), 0, p.colSize.x - 1) + p.colOrigin.x;
        [unroll] for (int r = 0; r < 4; ++r)
        {
            const int2 q = pix + int2(0, r);
#if LDR
            const float3 lin = float3(v[r]);
#else
            // the logarithm's inverse (10^(v / 0.36) - 1) / 100, the exposure. (max(v, 1e-4) K, the constant rounded)
            const float K = 3.3219281 / 0.36, inv = 0.01 / (p.expo == 0.0 ? 1.0 : p.expo);
            const float3 lin = mad(exp2(max(float3(v[r]) * K, asfloat(0x3a71e53au))), inv, -inv);
#endif
            const int cy = clamp(int((float(q.y) + 0.5) * p.out2rnd.y + p.rndOffs.y), 0, p.colSize.y - 1) + p.colOrigin.y;
            [branch] if (q.y < end.y) outImg[p.outOrigin + q] = finalOutputValue(float4(lin, colorTex.Load(int3(cx, cy, 0)).a), p.last);
        }
    }
}
