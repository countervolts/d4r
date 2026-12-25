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
RWTexture2D<float4> S40 : register(u3);   // rgba16f
RWByteAddressBuffer values : register(u5);
#define PI2(o) int2(params.Load2(o))
#define PU(o) params.Load(o)
groupshared float rows[32 * 16 * 3];

float3 rgb(uint rg, uint b) { return float3(f16tof32(rg), f16tof32(rg >> 16), f16tof32(b)); }
// the five taps of an even output coordinate; an odd one takes them mirrored
float3 taps(float3 a, float3 b, float3 c, float3 d, float3 e)
{
    return mad(e, -0.038299560546875, mad(d, 0.3720703125, mad(c, 0.6201171875, mad(b, 0.08728027343750, a * -0.041351318359375))));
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
        float3 t[10];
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
        float3 v[4];
        const float3 a1 = min(t[5], t[6]), b1 = max(t[5], t[6]);
        [branch] if ((block.x & 1) == 0)
        {
            const float3 a0 = min(t[3], t[4]), a2 = min(a0, a1), b0 = max(t[3], t[4]), b2 = max(b0, b1);
            v[0] = clamp(taps(t[0], t[1], t[2], t[3], t[4]), min(min(t[0], t[1]), min(t[2], a0)), max(max(t[0], t[1]), max(t[2], b0)));
            v[1] = clamp(taps(t[6], t[5], t[4], t[3], t[2]), min(t[2], a2), max(t[2], b2));
            v[2] = clamp(taps(t[3], t[4], t[5], t[6], t[7]), min(t[7], a2), max(t[7], b2));
            v[3] = clamp(taps(t[9], t[8], t[7], t[6], t[5]), min(min(t[7], t[8]), min(t[9], a1)), max(max(t[7], t[8]), max(t[9], b1)));
        }
        else
        {
            const float3 a0 = min(min(t[2], t[3]), t[4]), a2 = min(min(t[7], t[8]), a1), b0 = max(max(t[2], t[3]), t[4]), b2 = max(max(t[7], t[8]), b1);
            v[0] = clamp(taps(t[5], t[4], t[3], t[2], t[1]), min(min(t[1], t[5]), a0), max(max(t[1], t[5]), b0));
            v[1] = clamp(taps(t[2], t[3], t[4], t[5], t[6]), min(a0, a1), max(b0, b1));
            v[2] = clamp(taps(t[8], t[7], t[6], t[5], t[4]), min(t[4], a2), max(t[4], b2));
            v[3] = clamp(taps(t[5], t[6], t[7], t[8], t[9]), min(t[9], a2), max(t[9], b2));
        }
        const uint at = item * 12u;
        [unroll] for (uint q = 0u; q < 4u; ++q) { rows[at + 3u * q] = v[q].x; rows[at + 3u * q + 1u] = v[q].y; rows[at + 3u * q + 2u] = v[q].z; }
    }
    GroupMemoryBarrierWithGroupSync();
    const int2 pix = block + int2(lid.x, 2 * lid.y);
    if (any(pix >= dst1)) return;
    const uint o = uint(3 * lid.y * 16 + lid.x) * 3u;
    float3 t[7];
    { [unroll] for (uint k = 0u; k < 7u; ++k) { const uint i = o + k * 48u; t[k] = float3(rows[i], rows[i + 1u], rows[i + 2u]); } }
    float3 v[2];
    [branch] if ((block.y & 1) == 0)
    {
        const float3 lo = min(min(t[2], t[3]), t[4]), hi = max(max(t[2], t[3]), t[4]);
        v[0] = clamp(taps(t[0], t[1], t[2], t[3], t[4]), min(min(t[0], t[1]), lo), max(max(t[0], t[1]), hi));
        v[1] = clamp(taps(t[6], t[5], t[4], t[3], t[2]), min(min(t[5], t[6]), lo), max(max(t[5], t[6]), hi));
    }
    else
    {
        const float3 lo = min(min(t[2], t[3]), min(t[4], t[5])), hi = max(max(t[2], t[3]), max(t[4], t[5]));
        v[0] = clamp(taps(t[5], t[4], t[3], t[2], t[1]), min(t[1], lo), max(t[1], hi));
        v[1] = clamp(taps(t[2], t[3], t[4], t[5], t[6]), min(t[6], lo), max(t[6], hi));
    }
    // the curve's inverse, (10^(v / 0.36) - 1) / 100, and the exposure
    const float K = 3.3219280948873622 / 0.36, inv = 0.01 / asfloat(values.Load(0));
    [unroll] for (int r = 0; r < 2; ++r)
    {
        const float3 lin = mad(exp2(clamp(v[r], 1e-4, 3.0) * K), inv, -inv);
        // half a binary16 place first: the driver's store truncates
        if (pix.y + r < dst1.y) S40[PI2(48) + pix + int2(0, r)] = float4(asfloat(asuint(lin) + 0x1000u), 1.0);
    }
}
