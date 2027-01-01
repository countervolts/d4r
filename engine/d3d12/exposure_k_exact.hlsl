// Preset K's exposure as NGX has it, to the last bit, in one dispatch: from the mean of log(luma) on its grid
// (../exposure_grid.h). Without a measurement one workgroup sets it. exposure_k2.hlsl is the one for the other GPUs.
#include "exposure_sum.hlsli"
struct State { float current, previous; };
RWStructuredBuffer<State> state_buf : register(u3);
RWStructuredBuffer<float> inp_w : register(u4);
RWStructuredBuffer<float> outp_w : register(u5);
D4R_SAMPLER(gameExposure, t6, s6)

float sampleValue(float3 c, Params p) {
    const float luma = MUL(p.scale, mad(c.b, 0.25, mad(c.r, 0.25, 0.5 * c.g)));
    return select(and(luma > 0.0, !isinf(luma)), MUL(MUL(log2(luma + 1e-6), asfloat(0x3F317218u)), p.invCount), 0.0);
}

[WaveSize(32)] [numthreads(64, 1, 1)]
void d4r_entry(uint3 lid : SV_GroupThreadID, uint3 wgid : SV_GroupID) {
    const Params p = p_buf.Load<Params>(0);
    const uint t = lid.x;
    zero = asfloat(p.flags >> 31); one = asfloat(0x3F800000u + (p.flags >> 31));
    if ((p.flags & 1u) != 0u && !measure(p, wgid.xy, t)) return;
    if (t != 0u) return;
    float current = state_buf[0].current, previous = current;
    if ((p.flags & 4u) != 0u) {
        float value = gameExposure.Load(int3(0, 0, 0)).r;
        if (value == 0.0) value = 1.0;
        previous = (p.flags & 2u) != 0u ? value : truncatedHalf(current);
        current = value;
    }
    if ((p.flags & 1u) != 0u) {
        float measured = truncatedHalf(p.key * exp2(asfloat(0xBFB8AA3Bu) * measuredMean()));
        if (!(measured > 0.0) || isinf(measured)) measured = 1.0;
        previous = (p.flags & 2u) != 0u ? measured : current;
        current = measured;
    }
    state_buf[0].current = current;
    state_buf[0].previous = previous;
    precise const float scaled = p.gameScale * current, scaledPrevious = p.gameScale * previous;
    precise const float exposure = p.invPre * scaled;
    precise const float ratio = scaled / scaledPrevious;
    // The input stage's luma scale: NGX divides the scaled exposure by itself, through an approximate reciprocal, which is
    // one last bit below 1 for some exposures (0.375)
    precise const float lumaScale = scaled / scaled;
    inp_w[28] = exposure; inp_w[29] = lumaScale; inp_w[30] = ratio;
    outp_w[37] = exposure; outp_w[38] = ratio;
}
