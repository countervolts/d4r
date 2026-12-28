// What preset M's and L's exact 64-lane stages share (front_x64.hlsl, post_x64.hlsl, down_x64.hlsl). AMD's D3D12 driver chooses how to
// contract and reorder plain float arithmetic. Here
//   - a sum that NVIDIA fuses with a product is a mad, one that it does not is ADD, a mad with a factor of one that the driver
//     does not know;
//   - a product that is multiplied again is MUL, a mad with a zero that the driver does not know, or it would multiply the
//     factors first.
#define ADD(a, b) mad(a, opaqueOne, b)
#define MUL(a, b) mad(a, b, asfloat(opaqueZero))
#ifndef LDR
#define LDR 0
#endif
static const float INF = asfloat(0x7f800000u);
static const float COLOUR_MOST = 32752.0;   // of a colour of the game
static const float MOST = 447.75;           // of a feature: the last one that the dither leaves FP8's range with
#if LDR
// display-referred colour: no exposure, no compression
float3 compress(float3 v) { return v; }
float compress(float v) { return v; }
float3 expand(float3 v) { return v; }
float3 expandColour(float3 v) { return v; }
#else
float3 compress(float3 v) { return MUL(MUL(log2(max(mad(v, 100.0, 1.0), 1e-4)), 0.30103), 0.36); }
float compress(float v) { return MUL(MUL(log2(max(mad(v, 100.0, 1.0), 1e-4)), 0.30103), 0.36); }
float3 expand(float3 v) { return MUL(ADD(exp2(MUL(clamp(v, 1e-4, 3.0), 1.0 / 0.36) * 3.3219281), -1.0), 0.01); }
// the same of a mean of colours, which are at most compress(COLOUR_MOST) = 2.345
float3 expandColour(float3 v) { return MUL(ADD(exp2(MUL(max(v, 1e-4), 1.0 / 0.36) * 3.3219281), -1.0), 0.01); }
#endif
