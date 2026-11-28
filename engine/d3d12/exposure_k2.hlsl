#include "dialect_hlsl.h"

struct Params {
    int2 origin, size;
    float invCount, scale, key;
    uint flags, blocks, blocksX;
    int2 sampleSize;
    float gameScale, invPre;
};
ByteAddressBuffer p_buf : register(t0);
D4R_SAMPLER(colorTex, t1, s1)
globallycoherent RWByteAddressBuffer sums_b : register(u2);
struct State { float current, previous; };
RWStructuredBuffer<State> state_buf : register(u3);
RWStructuredBuffer<float> inp_w : register(u4);
RWStructuredBuffer<float> outp_w : register(u5);
D4R_SAMPLER(gameExposure, t6, s6)

groupshared float part[64];
groupshared uint isLastWg;

float truncatedHalf(float v) {
    uint bits = packHalf2x16(float2(v, 0.0)) & 65535u;
    if (unpackHalf2x16(bits).x > v) --bits;
    return unpackHalf2x16(bits).x;
}

[WaveSize(32)] [numthreads(64, 1, 1)]
void d4r_entry(uint3 lid : SV_GroupThreadID, uint3 wgid : SV_GroupID) {
    const Params p = p_buf.Load<Params>(0);
    const uint t = lid.x;
    if ((p.flags & 1u) != 0u) {
        const int2 base = int2(wgid.xy) * 32 + int2(t & 7u, t >> 3) * 4;
        const int2 grid = p.sampleSize;
        float sum = 0.0;
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 4; ++x) {
                const int2 at = base + int2(x, y);
                if (at.x >= grid.x || at.y >= grid.y) continue;
                const int2 sampleAt = int2(floor(mad(float2(at) / float2(grid - 1), float2(p.size - 1), float2(0.5, 0.5))));
                const float3 c = colorTex.Load(int3(p.origin + sampleAt, 0)).rgb;
                precise const float luma = p.scale * mad(c.b, 0.25, mad(c.r, 0.25, 0.5 * c.g));
                if (luma > 0.0 && !isinf(luma))
                    sum += (log2(luma + 1e-6) * asfloat(0x3F317218u)) * p.invCount;
            }
        part[t] = sum;
        GroupMemoryBarrierWithGroupSync();
        if (t == 0u) {
            float total = 0.0;
            for (uint i = 0u; i < 64u; ++i) total += part[i];
            const uint bidx = wgid.y * p.blocksX + wgid.x;
            sums_b.Store((1u + bidx) * 4u, asuint(total));
            DeviceMemoryBarrier();
            uint done;
            sums_b.InterlockedAdd(0u, 1u, done);
            isLastWg = (done == p.blocks - 1u) ? 1u : 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        if (isLastWg == 0u) return;
        DeviceMemoryBarrier();
        if (t == 0u) sums_b.Store(0u, 0u);
        GroupMemoryBarrierWithGroupSync();
        float rsum = 0.0;
        for (uint i = t; i < p.blocks; i += 64u) rsum += asfloat(sums_b.Load((1u + i) * 4u));
        part[t] = rsum;
        GroupMemoryBarrierWithGroupSync();
    }
    if (t != 0u) return;
    float current = state_buf[0].current, previous = current;
    if ((p.flags & 4u) != 0u) {
        float value = gameExposure.Load(int3(0, 0, 0)).r;
        if (value == 0.0) value = 1.0;
        previous = (p.flags & 2u) != 0u ? value : truncatedHalf(current);
        current = value;
    }
    if ((p.flags & 1u) != 0u) {
        float mean = 0.0;
        for (uint i = 0u; i < 64u; ++i) mean += part[i];
        float measured = truncatedHalf(p.key * exp2(asfloat(0xBFB8AA3Bu) * mean));
        if (!(measured > 0.0) || isinf(measured)) measured = 1.0;
        previous = (p.flags & 2u) != 0u ? measured : current;
        current = measured;
    }
    state_buf[0].current = current;
    state_buf[0].previous = previous;
    precise const float scaled = p.gameScale * current, scaledPrevious = p.gameScale * previous;
    precise const float exposure = p.invPre * scaled;
    precise const float ratio = scaled / scaledPrevious;
    inp_w[28] = exposure; inp_w[29] = 1.0; inp_w[30] = ratio;
    outp_w[37] = exposure; outp_w[38] = ratio;
}
