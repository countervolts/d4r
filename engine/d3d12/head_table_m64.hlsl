// What preset M's expansion makes of a value (expand_m64.hlsli), for each of FP8's 256 codes: the last layer with the expansion inside it
// (layer_m64.hlsl BACK) looks it up, in place of 14 exponentials and as many reciprocals a pixel. Filled once, when the model is loaded, and by
// the card itself, as the last places of its exponential and reciprocal are its own. Four groups
#include "w64.hlsli"
#define HEAD_TABLE
#include "expand_m64.hlsli"
cbuffer Constants : register(b0) { float rho; };       // ExpandParams' own
RWStructuredBuffer<HeadValue> table : register(u0);
[WaveSize(64)] [numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    lanes(group.xy);
    const uint code = 64u * group.x + lane;
    const float v = e4(limited(code)).x;        // (the two codes that are no numbers come of values beyond FP8's largest)
    // (closed, or the driver multiplies the value by the one factor and then by the other)
    const float factor = mad(rho, RHO_FACTOR, asfloat(0x80000000u | opaqueZero));
    HeadValue h;
    h.gate = UNORM8(gateOf(v.xxxx)).x; h.blend = blendOf(v.xxxx).x; h.rootDev = rootDevOf(v.xx).x; h.rho01 = rho01Of(v, factor);
    h.feature = tanhCut(v.xxxx).x; h.value = v; h.none0 = 0.0; h.none1 = 0.0;
    table[code] = h;
}
