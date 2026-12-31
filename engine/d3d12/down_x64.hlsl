// Preset M's and L's downsample with NVIDIA's binary16 filter (../down_m.comp) for a 64-lane wave, in down_m64.hlsl's blocks: a workgroup
// is 64 x 8 output pixels, an invocation filters eight columns of a source row, then four rows of an output column.
#define ROUNDED 1
#include "w64.hlsli"
#include "exact_m.hlsli"
struct DownParams {
    int2 srcSize, outOrigin, colOrigin, colSize;
    float2 out2rnd, rndOffs;
    float expo, last;       // last: rtx_texture.hlsli's outputCode
};
#define BLOCK_X 64
#define BLOCK_Y 8
#define TILE_H (3 * BLOCK_Y / 2 + 4)     // source rows of the block
#ifndef POST_ROWS
#define POST_ROWS 8
#endif
ByteAddressBuffer params : register(t0);
Texture2D<float4> colorTex : register(t1);
#include "output_m64.hlsli"
#if ROWS_FLOW       // in turns with the reconstruction, without a barrier
globallycoherent RWByteAddressBuffer src : register(u3);
globallycoherent RWByteAddressBuffer rowsDone : register(u4);
#include "tail64.hlsli"
#define PACKED_ROW(y) (uint(y) & turn.packedRows)
#else
#define PACKED_ROW(y) uint(y)
ByteAddressBuffer src : register(t3);
#endif
groupshared uint2 rows[TILE_H * BLOCK_X];       // after the horizontal pass, binary16: red and green, blue

// The five taps of an output coordinate, summed in the picture's order; an odd coordinate's weights are an even one's mirrored.
// (The weights are sums with a zero that the driver does not know: with constants it shares a product between two filters and
// rounds it.)
static half TAP[5];
half3 taps(half3 a, half3 b, half3 c, half3 d, half3 e, bool odd)
{
    return odd ? mad(e, TAP[0], mad(d, TAP[1], mad(c, TAP[2], mad(b, TAP[3], a * TAP[4]))))
               : mad(e, TAP[4], mad(d, TAP[3], mad(c, TAP[2], mad(b, TAP[1], a * TAP[0]))));
}
// two colours of the packed picture. (A code of up to 11 bits is, as binary16's bits, code / 2^24; the green one is taken as an integer: a
// field in the middle of a word is one instruction then)
#if LDR
#define UNIT float3(1.0 / 2047.0, 1.0 / 2047.0, 1.0 / 1023.0)
#else
#define UNIT float3(0.0011968734906986356, 0.0011968734906986356, 0.002394916955381632)
#endif
void unpack(uint a, uint b, out half3 x, out half3 y)
{
    const float RED = UNIT.r * 16777216.0, BLUE = UNIT.b * 16777216.0;
    const float2 g = float2(float((a >> 11) & 2047u), float((b >> 11) & 2047u)) * UNIT.g;
    const uint2 rg = h4(float4(f16tof32(a & 2047u) * RED, g.x, f16tof32(b & 2047u) * RED, g.y)), bb = h4(float4(f16tof32(a >> 22) * BLUE, f16tof32(b >> 22) * BLUE, 0.0, 0.0));
    x = half3(halves(rg.x), halves(bb.x).x); y = half3(halves(rg.y), halves(bb.x).y);
}
// four outputs from ten texels in a row: centred on the texels 2, 4, 5 and 7, each within the range of its taps
void filter4(half3 t[10], out half3 v[4])
{
    const half3 a0 = min(t[3], t[4]), a1 = min(t[5], t[6]), a2 = min(a0, a1), b0 = max(t[3], t[4]), b1 = max(t[5], t[6]), b2 = max(b0, b1);
    v[0] = clamp(taps(t[0], t[1], t[2], t[3], t[4], false), min(min(t[0], t[1]), min(t[2], a0)), max(max(t[0], t[1]), max(t[2], b0)));
    v[1] = clamp(taps(t[2], t[3], t[4], t[5], t[6], true), min(t[2], a2), max(t[2], b2));
    v[2] = clamp(taps(t[3], t[4], t[5], t[6], t[7], false), min(t[7], a2), max(t[7], b2));
    v[3] = clamp(taps(t[5], t[6], t[7], t[8], t[9], true), min(min(t[7], t[8]), min(t[9], a1)), max(max(t[7], t[8]), max(t[9], b1)));
}

[WaveSize(64)] [numthreads(128, 1, 1)]
void main(uint3 group : SV_GroupID, uint id : SV_GroupIndex)
{
    lanes(group.xy);
    const DownParams p = params.Load<DownParams>(0u);
    {
        const uint bits[5] = {0xA94Bu, 0x2D96u, 0x38F6u, 0x35F4u, 0xA8E7u};
        FOR(i, 5) TAP[i] = asfloat16(uint16_t(bits[i] + opaqueZero));
    }
#if ROWS_FLOW
    group.y += turn.row;
#endif
    const int2 base = int2(3 * BLOCK_X / 2, 3 * BLOCK_Y / 2) * int2(group.xy) - 2;
#if ROWS_FLOW       // the reconstruction's rows of blocks, POST_ROWS pixels each, under the block's taps
    rowsWait(turn.rebuilt, turn.blocks.y, max(base.y, 0) / POST_ROWS, min(base.y + TILE_H - 1, p.srcSize.y - 1) / POST_ROWS, id);
    DeviceMemoryBarrierWithGroupSync();
#endif
    // (16 rows of 8 segments: every invocation has one, 16 texels for 8 outputs)
    {
        uint w[16];
        // away from the picture's sides the codes are one run
        [branch] if (all(base >= 0) && base.x + 3 * BLOCK_X / 2 + 4 <= p.srcSize.x && base.y + TILE_H <= p.srcSize.y)
        {
            const uint at = uint(uint16_t(PACKED_ROW(uint(base.y) + (id >> 3)))) * uint(uint16_t(4 * p.srcSize.x)) + 48u * (id & 7u) + 4u * uint(base.x);
            [unroll] for (uint k = 0u; k < 16u; k += 4u) { const uint4 v = src.Load4(at + 4u * k); w[k] = v.x; w[k + 1u] = v.y; w[k + 2u] = v.z; w[k + 3u] = v.w; }
        }
        else
        {
            const int x0 = base.x + 12 * int(id & 7u), row = int(PACKED_ROW(clamp(base.y + int(id >> 3), 0, p.srcSize.y - 1)) & 0xffffu) * p.srcSize.x;
            [unroll] for (int k = 0; k < 16; ++k) w[k] = src.Load(4u * uint(row + clamp(x0 + k, 0, p.srcSize.x - 1)));
        }
        half3 t[16], o[8];
        { [unroll] for (uint k = 0u; k < 16u; k += 2u) unpack(w[k], w[k + 1u], t[k], t[k + 1u]); }
        FOR(s, 2)
        {
            half3 part[10], v[4];
            { FOR(k, 10) part[k] = t[6u * s + k]; }
            filter4(part, v);
            { FOR(q, 4) o[4u * s + q] = v[q]; }
        }
        { FOR(q, 8) { const uint16_t3 h = asuint16(o[q]); rows[8u * id + q] = uint2(uint(h.x) | (uint(h.y) << 16), uint(h.z)); } }
    }
    GroupMemoryBarrierWithGroupSync();
    // (two waves, each with four output rows of the block's 64 columns)
    const int2 pix = int2(group.xy) * int2(BLOCK_X, BLOCK_Y) + int2(int(id & 63u), 4 * int(WaveReadLaneFirst(id >> 6) & 1u));
    const int2 end = (2 * p.srcSize + 1) / 3;       // 3 pix + 1 < 2 srcSize inside: the source is 1.5 times the output, rounded up
    [branch] if (pix.x < end.x && pix.y < end.y)
    {
        half3 t[10], v[4];
        { FOR(k, 10) { const uint2 r = rows[uint(uint16_t(id >> 6)) * (5u * BLOCK_X) + id + k * BLOCK_X]; t[k] = half3(halves(r.x), halves(r.y).x); } }      // from row 6 * (id >> 6) on
        filter4(t, v);
        // (cut at 0, a position needs no rounding down)
        const int cx = clamp(int(mad(float(pix.x) + 0.5, p.out2rnd.x, p.rndOffs.x)), 0, p.colSize.x - 1) + p.colOrigin.x;
        [unroll] for (int r = 0; r < 4; ++r)
        {
            const int2 q = pix + int2(0, r);
#if LDR
            const float3 lin = float3(v[r]);
#else
            const float3 lin = expand(float3(v[r])) * (1.0 / (p.expo == 0.0 ? 1.0 : p.expo));
#endif
            const int cy = clamp(int(mad(float(q.y) + 0.5, p.out2rnd.y, p.rndOffs.y)), 0, p.colSize.y - 1) + p.colOrigin.y;
            [branch] if (q.y < end.y) outImg[p.outOrigin + q] = finalOutputValue(float4(lin, colorTex.Load(int3(cx, cy, 0)).a), p.last);
        }
    }
#if ROWS_FLOW
    rowDone(turn.filtered, group.y, id);
#endif
}
