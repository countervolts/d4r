// Preset M's exposure (and L's) in one dispatch, from the mean of the luma
#include "exposure_sum.hlsli"
struct State { float current, previous; };
RWStructuredBuffer<State> state_buf : register(u3);
RWStructuredBuffer<float> inp_w : register(u4);
RWStructuredBuffer<float> post_w : register(u5);
RWStructuredBuffer<float> down_w : register(u6);

float sampleValue(float3 c, Params p) {
    return MUL(p.invCount, min(max(mad(c.b, 0.25, mad(c.r, 0.25, 0.5 * c.g)), 0.0), 10000.0));
}

[WaveSize(32)] [numthreads(64, 1, 1)]
void d4r_entry(uint3 lid : SV_GroupThreadID, uint3 wgid : SV_GroupID) {
    const Params p = p_buf.Load<Params>(0);
    const uint t = lid.x;
    zero = asfloat(p.flags >> 31); one = asfloat(0x3F800000u + (p.flags >> 31));
    if ((p.flags & 1u) != 0u && !measure(p, wgid.xy, t)) return;
    if (t != 0u) return;
    float current = state_buf[0].current, previous = current;
    if ((p.flags & 1u) != 0u) {
        // the quotient's nearest f32, which the exposure image keeps truncated
        const float mean = max(measuredMean(), 0.005), inverse = 1.0 / mean, near = MUL(p.key, inverse);
        float measured = truncatedHalf(mad(mad(-near, mean, p.key), inverse, near));
        if (!(measured > 0.0) || isinf(measured)) measured = 1.0;
        previous = current;     // also at a reset; 0, which the stages read as 1, before the first frame
        current = measured;
    }
    state_buf[0].current = current;
    state_buf[0].previous = previous;
    inp_w[25] = current; inp_w[26] = previous;
    post_w[14] = current; post_w[15] = previous;
    down_w[12] = current;
}
