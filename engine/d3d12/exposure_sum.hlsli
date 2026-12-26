// The mean of a value of the picture's texels over a grid, for the exposure of presets K and M in one dispatch: the last of its
// workgroups to finish adds up what they have. The includer defines sampleValue().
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
globallycoherent RWByteAddressBuffer sums_b : register(u2);     // the workgroups that are done, then the first pass's sums

// The order of the additions decides the sum's last bits, and so, once in some thousand measurements, the exposure. NGX's
// (cuda_reduce_sum_kernel): n values in the grid's reading order take ceil(n / 512) groups of 256 places. A place adds the
// value there and the one `groups * 256` further on. 32 places add up in a tree, those 16 apart first, then 8, 4, 2 and 1,
// and so do the group's eight sums, 4, 2 and 1 apart. The groups' sums are the next pass's values, until there is one.
groupshared float part[64];
groupshared float values[2048];     // the second pass: four of its groups at a time, both values of each place
groupshared float second[64];       // its sums (enough for a grid of 16.7 million)
groupshared uint isLastWg;

static float one, zero;     // of which the driver knows nothing: it fuses and reorders plain products and sums
#define MUL(a, b) mad(a, b, zero)
#define ADD(a, b) mad(a, one, b)
// the last step for 32 places, from the sums of those 4 apart; and for eight of these
float tree4(uint at) { return ADD(ADD(part[at], part[at + 2u]), ADD(part[at + 1u], part[at + 3u])); }
float tree8(float v[8]) { return ADD(ADD(ADD(v[0], v[4]), ADD(v[2], v[6])), ADD(ADD(v[1], v[5]), ADD(v[3], v[7]))); }

float sampleValue(float3 colour, Params p);

float truncatedHalf(float v) {
    uint bits = packHalf2x16(float2(v, 0.0)) & 65535u;
    if (unpackHalf2x16(bits).x > v) --bits;
    return unpackHalf2x16(bits).x;
}

// whether this workgroup is the last one, whose first lane then has measuredMean()
bool measure(Params p, uint2 wgid, uint t) {
    // Two of the first pass's groups in a workgroup: a lane has every fourth of 32 places, 8 places with two samples each.
    // All loads are on their way before the first is waited for
    const uint2 grid = uint2(p.sampleSize);
    const uint count = grid.x * grid.y, groups = (count + 511u) / 512u;
    const uint pair = 2u * (wgid.y * p.blocksX + wgid.x), group = pair + (t >> 5);
    const float2 toTexel = float2(p.size - 1);
    bool inside[16];
    float3 c[16];
    [unroll] for (uint run = 0u; run < 2u; ++run) {
        const uint from = 256u * (group + run * groups) + 32u * ((t >> 2) & 7u) + (t & 3u);
        const uint2 start = uint2(from % grid.x, from / grid.x);
        [unroll] for (uint i = 0u; i < 8u; ++i) {
            uint2 at = start + uint2(4u * i, 0u);
            if (at.x >= grid.x) at += uint2(-grid.x, 1u);
            inside[8u * run + i] = group < groups && at.y < grid.y;
            c[8u * run + i] = colorTex.Load(int3(int2(ADD(mad(float2(min(at, grid - 1u)) / float2(grid - 1u), toTexel, float2(p.origin)), 0.5)), 0)).rgb;
        }
    }
    float v[16];
    [unroll] for (uint k = 0u; k < 16u; ++k) v[k] = inside[k] ? sampleValue(c[k], p) : 0.0;
    [unroll] for (uint step = 8u; step > 0u; step >>= 1)
        [unroll] for (uint i = 0u; i < step; ++i) v[i] = ADD(v[i], v[i + step]);
    part[t] = v[0];
    GroupMemoryBarrierWithGroupSync();
    if (t == 0u) {
        [unroll] for (uint g = 0u; g < 2u; ++g) {
            float w[8];
            [unroll] for (uint i = 0u; i < 8u; ++i) w[i] = tree4(32u * g + 4u * i);
            sums_b.Store((1u + pair + g) * 4u, asuint(tree8(w)));
        }
        DeviceMemoryBarrier();
        uint done;
        sums_b.InterlockedAdd(0u, 1u, done);
        isLastWg = (done == p.blocks - 1u) ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (isLastWg == 0u) return false;
    DeviceMemoryBarrier();
    if (t == 0u) sums_b.Store(0u, 0u);
    second[t] = 0.0;
    const uint groups2 = (groups + 511u) / 512u;
    for (uint first = 0u; first < groups2; first += 4u) {
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint q = 0u; q < 8u; ++q) {
            const uint g = first + (q >> 1), at = 256u * (g + (q & 1u) * groups2) + 4u * t;
            const float4 s = asfloat(sums_b.Load4((1u + min(at, groups)) * 4u));
            [unroll] for (uint i = 0u; i < 4u; ++i) values[256u * q + 4u * t + i] = g < groups2 && at + i < groups ? s[i] : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();
        const uint place = 512u * (t >> 4) + 32u * ((t >> 1) & 7u) + (t & 1u);
        float x[16];
        [unroll] for (uint i = 0u; i < 16u; ++i) x[i] = ADD(values[place + 2u * i], values[place + 2u * i + 256u]);
        [unroll] for (uint step = 8u; step > 0u; step >>= 1)
            [unroll] for (uint i = 0u; i < step; ++i) x[i] = ADD(x[i], x[i + step]);
        part[t] = x[0];
        GroupMemoryBarrierWithGroupSync();
        if ((t & 15u) == 0u) {
            float w[8];
            [unroll] for (uint i = 0u; i < 8u; ++i) w[i] = ADD(part[t + 2u * i], part[t + 2u * i + 1u]);
            second[first + (t >> 4)] = tree8(w);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    return true;
}
// the last pass
float measuredMean() {
    float v[64];
    [unroll] for (uint i = 0u; i < 64u; ++i) v[i] = second[i];
    [unroll] for (uint step = 16u; step > 0u; step >>= 1)
        [unroll] for (uint i = 0u; i < step; ++i) { v[i] = ADD(v[i], v[i + step]); v[32u + i] = ADD(v[32u + i], v[32u + i + step]); }
    return ADD(v[0], v[32]);
}
