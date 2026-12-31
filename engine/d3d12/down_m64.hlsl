// ../down_m64.comp for AMD's D3D12 driver: presets M's downsample for a 64-lane wave, which that file describes. A
// workgroup is 64 x 8 output pixels: an invocation filters four columns of a source row, then two rows of an output column.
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
// (a code of up to 11 bits is, as binary16's bits, code / 2^24)
float16_t3 unpack(uint w) { return rgb(h4(float4(f16tof32(uint3(w & 2047u, (w >> 11) & 2047u, w >> 22)) * (UNIT * 16777216.0), 0.0))); }

[WaveSize(64)] [numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint id : SV_GroupIndex)
{
    const DownParams p = params.Load<DownParams>(0u);
#if ROWS_FLOW
    group.y += turn.row;
#endif
    const int item = int(id);
    const int2 lid = int2(id & 63u, id >> 6);
    const int2 base = int2(3 * BLOCK_X / 2, 3 * BLOCK_Y / 2) * int2(group.xy) - 2;
#if ROWS_FLOW       // the reconstruction's rows of 16x16 pixels under the block's taps
    rowWait(max(base.y, 0) / 16, min(base.y + TILE_H - 1, p.srcSize.y - 1) / 16, uint(p.srcSize.x + 15) / 16u, id);
#endif
    // (16 rows of 16 segments: every invocation has one)
    {
        const int seg = item & (BLOCK_X / 4 - 1), x0 = base.x + 6 * seg, row = clamp(base.y + item / (BLOCK_X / 4), 0, p.srcSize.y - 1) * p.srcSize.x;
        float16_t3 t[10];
        // away from the picture's sides the ten codes are one run
        [branch] if (base.x >= 0 && base.x + 3 * BLOCK_X / 2 + 4 <= p.srcSize.x)
        {
            const uint at = 4u * uint(row + x0);
            const uint4 w0 = src.Load4(at), w1 = src.Load4(at + 16u);
            const uint2 w2 = src.Load2(at + 32u);
            const uint w[10] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2.x, w2.y};
            [unroll] for (uint k = 0u; k < 10u; ++k) t[k] = unpack(w[k]);
        }
        else
        {
            [unroll] for (int k = 0; k < 10; ++k) t[k] = unpack(src.Load(4u * uint(row + clamp(x0 + k, 0, p.srcSize.x - 1))));
        }
        // outputs centred on texels 2, 4, 5 and 7, each within the range of its taps
        const float16_t3 a0 = min(t[3], t[4]), a1 = min(t[5], t[6]), a2 = min(a0, a1), b0 = max(t[3], t[4]), b1 = max(t[5], t[6]), b2 = max(b0, b1);
        float16_t3 v[4];
        v[0] = clamp(taps(t[0], t[1], t[2], t[3], t[4]), min(min(t[0], t[1]), min(t[2], a0)), max(max(t[0], t[1]), max(t[2], b0)));
        v[1] = clamp(odds(t[2], t[3], t[4], t[5], t[6]), min(t[2], a2), max(t[2], b2));
        v[2] = clamp(taps(t[3], t[4], t[5], t[6], t[7]), min(t[7], a2), max(t[7], b2));
        v[3] = clamp(odds(t[5], t[6], t[7], t[8], t[9]), min(min(t[7], t[8]), min(t[9], a1)), max(max(t[7], t[8]), max(t[9], b1)));
        [unroll] for (uint q = 0u; q < 4u; ++q) { const uint3 h = asuint16(v[q]); rows[4u * id + q] = uint2(h.x | (h.y << 16), h.z); }
    }
    GroupMemoryBarrierWithGroupSync();
    const int2 pix = int2(group.xy) * int2(BLOCK_X, BLOCK_Y) + int2(lid.x, 2 * lid.y);
    if (3 * pix.x + 1 >= 2 * p.srcSize.x || 3 * pix.y + 1 >= 2 * p.srcSize.y) return;        // (1.5 times the output, rounded up)
    float16_t3 t[7];
    { [unroll] for (uint k = 0u; k < 7u; ++k) t[k] = rgb(rows[uint(3 * lid.y * BLOCK_X + lid.x) + k * BLOCK_X]); }
    const float16_t3 lo = min(min(t[2], t[3]), t[4]), hi = max(max(t[2], t[3]), t[4]);
    float16_t3 v[2];
    v[0] = clamp(taps(t[0], t[1], t[2], t[3], t[4]), min(min(t[0], t[1]), lo), max(max(t[0], t[1]), hi));
    v[1] = clamp(odds(t[2], t[3], t[4], t[5], t[6]), min(min(t[5], t[6]), lo), max(max(t[5], t[6]), hi));
    [unroll] for (int r = 0; r < 2; ++r)
    {
        const int2 q = pix + int2(0, r);
#if LDR
        const float3 lin = float3(v[r]);
#else
        // the logarithm's inverse (10^(v / 0.36) - 1) / 100, the exposure
        const float K = 3.3219281 / 0.36, inv = 0.01 / (p.expo == 0.0 ? 1.0 : p.expo);
        const float3 lin = mad(exp2(max(float3(v[r]), 1e-4) * K), inv, -inv);
#endif
        const int2 c = clamp(int2(floor((float2(q) + 0.5) * p.out2rnd + p.rndOffs)), 0, p.colSize - 1) + p.colOrigin;
        [branch] if (3 * q.y + 1 < 2 * p.srcSize.y) outImg[p.outOrigin + q] = finalOutputValue(float4(lin, colorTex.Load(int3(c, 0)).a), p.last);
    }
}
