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
RWStructuredBuffer<float> post_w : register(u5);
RWStructuredBuffer<float> down_w : register(u6);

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
        // Sixteen blocks of 8x8 samples, a lane a sample of each: a load reads neighbouring texels, and all of them are on
        // their way before the first is waited for
        const int2 grid = p.sampleSize;
        const float2 toTexel = float2(p.size - 1);
        int2 at[16];
        float3 c[16];
        [unroll] for (uint i = 0u; i < 16u; ++i) {
            at[i] = int2(wgid.xy) * 32 + int2(i & 3u, i >> 2) * 8 + int2(t & 7u, t >> 3);
            c[i] = colorTex.Load(int3(p.origin + int2(floor(mad(float2(min(at[i], grid - 1)) / float2(grid - 1), toTexel, float2(0.5, 0.5)))), 0)).rgb;
        }
        float sum = 0.0;
        [unroll] for (uint k = 0u; k < 16u; ++k) {
            const float luma = p.scale * (0.25 * c[k].r + 0.5 * c[k].g + 0.25 * c[k].b);
            if (all(at[k] < grid)) sum += p.invCount * min(max(luma, 0.0), 10000.0);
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
    if ((p.flags & 1u) != 0u) {
        float mean = 0.0;
        for (uint i = 0u; i < 64u; ++i) mean += part[i];
        const float full = p.key / max(mean, 0.005);
        float measured = truncatedHalf(full);
        if (!(measured > 0.0) || isinf(measured)) measured = 1.0;
        previous = (p.flags & 2u) != 0u ? 0.0 : current;
        current = measured;
    }
    state_buf[0].current = current;
    state_buf[0].previous = previous;
    inp_w[25] = current; inp_w[26] = previous;
    post_w[14] = current; post_w[15] = previous;
    down_w[12] = current;
}
