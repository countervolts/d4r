// Preset M's expansion for the fast set: what a render pixel's 17 values, in FP8, and the feature of the frame before leave the reconstruction
// and the next frame. For the stage of its own (front_m64.hlsl STAGE 1), for the last layer with the expansion inside it (layer_m64.hlsl BACK),
// which both declare featTex, featSampler, featOut, gateOut and mixOut, and for that one's table (head_table_m64.hlsl, HEAD_TABLE).
// The values: 0, 1, 10 gates; 2..5 feature; 6..9 its blend; 11..13 mix; 14, 15, 16 covariance. All but the mix depend on one of them alone
static const float PER_LN2 = 1.442695;
float4 gateOf(float4 v) { return r16(1.0 / (exp2(v * -PER_LN2) + 1.0)); }
float4 blendOf(float4 v) { return r16(mad(tanhCut(0.5 * v), 0.5, 0.5)); }
float2 rootDevOf(float2 v) { return rsqrt(exp2(v * -PER_LN2) + 1.0); }
#define RHO_FACTOR (-2.0 * PER_LN2)         // (the value is multiplied by the product of this and the model's rho)
float rho01Of(float v, float factor) { return 1.0 / (exp2(v * factor) + 1.0); }
float2 mixOf(float3 v) { const float3 e = exp2((v - max(max(v.x, v.y), v.z)) * PER_LN2); return e.xy * (1.0 / (e.x + e.y + e.z)); }
// What the table has for a value: the above, the gate as its image takes it
struct HeadValue { float gate, blend, rootDev, rho01, feature, value, none0, none1; };
#ifndef HEAD_TABLE
struct ExpandParams {
    int2 size;
    int tokW;
    uint reset;
    float2 rndOffs, rnd2hi, hiSize, histOffs;
    float sigma, rho;
    float2 renderInv;
};
#include "head_m64.hlsli"
// The recurrent feature where the pixel was in the frame before; lost: outside that picture, where it counts as zero
float4 featureBefore(const ExpandParams p, const int2 at, const float2 motion, out bool lost)
{
    const float2 f = mad(float2(at) + 0.5 - p.rndOffs, p.rnd2hi, motion), ih = 2.0 / p.hiSize, size = float2(p.size);
    lost = or(p.reset != 0u, !(max(abs(mad(f.x, ih.x, -1.0)), abs(mad(f.y, ih.y, -1.0))) <= 1.0));
    return featTex.SampleLevel(featSampler, place21(clamp(mad(f, size / p.hiSize, p.histOffs) * p.renderInv, 0.5 * p.renderInv, (size - 0.5) * p.renderInv)), 0.0);
}
#endif
