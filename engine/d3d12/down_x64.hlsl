// Preset M's and L's downsample with NVIDIA's binary16 filter (../down_m.comp) for a 64-lane wave, in down_m64.hlsl's blocks: a workgroup
// is 64 x 8 output pixels, an invocation filters four columns of a source row, then two rows of an output column.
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
// a colour of the packed picture. A code of up to 11 bits is, as binary16's bits, code / 2^24
#if LDR
#define UNIT float3(1.0 / 2047.0, 1.0 / 2047.0, 1.0 / 1023.0)
#else
#define UNIT float3(0.0011968734906986356, 0.0011968734906986356, 0.002394916955381632)
#endif
half3 unpack(uint w)
{
    const uint2 v = h4(float4(f16tof32(uint3(w & 2047u, (w >> 11) & 2047u, w >> 22)) * (UNIT * 16777216.0), 0.0));
    return half3(halves(v.x), halves(v.y).x);
}

[WaveSize(64)] [numthreads(256, 1, 1)]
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
    const int item = int(id);
    const int2 lid = int2(id & 63u, id >> 6);
    const int2 base = int2(3 * BLOCK_X / 2, 3 * BLOCK_Y / 2) * int2(group.xy) - 2;
#if ROWS_FLOW       // the reconstruction's rows of blocks, POST_ROWS pixels each, under the block's taps
    rowsWait(turn.rebuilt, turn.blocks.y, max(base.y, 0) / POST_ROWS, min(base.y + TILE_H - 1, p.srcSize.y - 1) / POST_ROWS, id);
    DeviceMemoryBarrierWithGroupSync();
#endif
    // (16 rows of 16 segments: every invocation has one)
    {
        const int seg = item & (BLOCK_X / 4 - 1), x0 = base.x + 6 * seg, row = int(PACKED_ROW(clamp(base.y + item / (BLOCK_X / 4), 0, p.srcSize.y - 1)) & 0xffffu) * p.srcSize.x;
        uint w[10];
        // away from the picture's sides the ten codes are one run
        [branch] if (base.x >= 0 && base.x + 3 * BLOCK_X / 2 + 4 <= p.srcSize.x)
        {
            const uint at = 4u * uint(row + x0);
            const uint4 w0 = src.Load4(at), w1 = src.Load4(at + 16u);
            const uint2 w2 = src.Load2(at + 32u);
            FOR(i, 4) { w[i] = w0[i]; w[4 + i] = w1[i]; }
            w[8] = w2.x; w[9] = w2.y;
        }
        else
        {
            [unroll] for (int k = 0; k < 10; ++k) w[k] = src.Load(4u * uint(row + clamp(x0 + k, 0, p.srcSize.x - 1)));
        }
        half3 t[10];
        { FOR(k, 10) t[k] = unpack(w[k]); }
        // outputs centred on texels 2, 4, 5 and 7, each within the range of its taps
        const half3 a0 = min(t[3], t[4]), a1 = min(t[5], t[6]), a2 = min(a0, a1), b0 = max(t[3], t[4]), b1 = max(t[5], t[6]), b2 = max(b0, b1);
        half3 v[4];
        v[0] = clamp(taps(t[0], t[1], t[2], t[3], t[4], false), min(min(t[0], t[1]), min(t[2], a0)), max(max(t[0], t[1]), max(t[2], b0)));
        v[1] = clamp(taps(t[2], t[3], t[4], t[5], t[6], true), min(t[2], a2), max(t[2], b2));
        v[2] = clamp(taps(t[3], t[4], t[5], t[6], t[7], false), min(t[7], a2), max(t[7], b2));
        v[3] = clamp(taps(t[5], t[6], t[7], t[8], t[9], true), min(min(t[7], t[8]), min(t[9], a1)), max(max(t[7], t[8]), max(t[9], b1)));
        FOR(q, 4)
        {
            const uint16_t3 h = asuint16(v[q]);
            rows[4u * id + q] = uint2(uint(h.x) | (uint(h.y) << 16), uint(h.z));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    const int2 pix = int2(group.xy) * int2(BLOCK_X, BLOCK_Y) + int2(lid.x, 2 * lid.y);
    // (the source is 1.5 times the output, rounded up)
    [branch] if (3 * pix.x + 1 < 2 * p.srcSize.x && 3 * pix.y + 1 < 2 * p.srcSize.y)
    {
    half3 t[7];
    { FOR(k, 7) { const uint2 r = rows[uint(3 * lid.y * BLOCK_X + lid.x) + k * BLOCK_X]; t[k] = half3(halves(r.x), halves(r.y).x); } }
    const half3 lo = min(min(t[2], t[3]), t[4]), hi = max(max(t[2], t[3]), t[4]);
    half3 v[2];
    v[0] = clamp(taps(t[0], t[1], t[2], t[3], t[4], false), min(min(t[0], t[1]), lo), max(max(t[0], t[1]), hi));
    v[1] = clamp(taps(t[2], t[3], t[4], t[5], t[6], true), min(min(t[5], t[6]), lo), max(max(t[5], t[6]), hi));
    [unroll] for (int r = 0; r < 2; ++r)
    {
        const int2 q = pix + int2(0, r);
#if LDR
        const float3 lin = float3(v[r]);
#else
        const float3 lin = expand(float3(v[r])) * (1.0 / (p.expo == 0.0 ? 1.0 : p.expo));
#endif
        const int2 c = clamp(int2(floor(mad(float2(q) + 0.5, p.out2rnd, p.rndOffs))), 0, p.colSize - 1) + p.colOrigin;
        [branch] if (3 * q.y + 1 < 2 * p.srcSize.y) outImg[p.outOrigin + q] = finalOutputValue(float4(lin, colorTex.Load(int3(c, 0)).a), p.last);
    }
    }
#if ROWS_FLOW
    rowDone(turn.filtered, group.y, id);
#endif
}
