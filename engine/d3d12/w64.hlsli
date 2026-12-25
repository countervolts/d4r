// What the shaders for a 64-lane wave on AMD's D3D12 driver share, Ray Reconstruction's (rr64.hlsli) and preset M's
// (layer_m64.hlsl, front_m64.hlsl): matrices, activation and softmax.
// A lane of a 64-lane wave holds four elements of a 16x16 matrix: rows cb ... cb + 3 of column col for an accumulator and
// a B operand, columns cb ... cb + 3 of row col for an A operand, as RADV lays them out on gfx12. AGS passes them in the
// first registers of its matrix: four f32 for an accumulator, one word for an FP8 operand; the rest is ignored.
// An f32 instruction of a 64-lane wave issues on both of the SIMD's vector units at once, a binary16 or integer one
// does not: everything beside the products is f32 (../w64_math.glsl).
#define M_EXACT 0
#define D4R_WMMA_SHARED_WORDS 1
#include "ags_wmma.hlsli"
#include "m_wmma.hlsli"
#define FOR(i, n) [unroll] for (uint i = 0u; i < uint(n); ++i)

static uint lane, col, cb;
static uint opaqueWord;      // 0, of which the driver knows no bit: a constant added to a sum with it stays the instruction's offset, not an OR
static uint opaqueZero;      // 0 (the driver does not know): keeps it from unrolling the loops over heads and branches
void lanes(uint2 group)
{
    opaqueZero = group.x >> 31;
    opaqueWord = group.x >> 16;
    lane = WaveGetLaneIndex(); col = lane & 15u; cb = (((lane & 16u) >> 1) | ((lane & 32u) >> 3)) + opaqueWord;
}
#define ROLLED(i, n) [loop] for (uint i = 0u; i < uint(n) + opaqueZero; ++i)
// Two waves a SIMD do not hide a load that each of them waits for, so the weights of a step are asked for while the step
// before computes, into the registers it is done with. AMD's compiler moves a load down to its use, but not past a branch
// that reads it: HOLD(x) is one that is never taken, which the driver cannot know; x folds the loaded words into `keep`.
// (A UAV and a memory barrier keep them there too, but weights bound as a UAV cost RR F 3%.) The includer defines HOLD_IN,
// a RWByteAddressBuffer
#define HOLD(x) [branch] if (opaqueZero != 0u) { uint keep = 0u; x HOLD_IN.Store(0u, keep); }
// the lane's word of a 256-byte weight tile (byte address); the tile's constant offset is added to it last, for the
// load's immediate
#define RW (16u * col + cb)

// ---------------------------------------------------------------- matrices
Matrix16 m4(float4 v)
{
    Matrix16 m;
    [unroll] for (uint i = 0u; i < 4u; ++i) { m.reg[i] = asuint(v[i]); m.reg[i + 4u] = 0u; }
    return m;
}
float4 f4(Matrix16 m) { return asfloat(uint4(m.reg[0], m.reg[1], m.reg[2], m.reg[3])); }
float4 mma(uint a, uint b, float4 c) { return f4(mma8(uint2(a, 0u), uint2(b, 0u), m4(c))); }
float4 k32(float4 acc, uint a0, uint b0, uint a1, uint b1) { return mma(a1, b1, mma(a0, b0, acc)); }
// f32 to FP8, nearest even. Not saturating: the network's values stay below 448 (compile_rr_dxil.py RR_QUANT_NONE)
uint q8(float4 v)
{
#if RR64_CLAMP
    v = clamp(v, -448.0, 448.0);
#endif
    return convert(MatrixAcc32, MatrixB8, 0, m4(v)).reg[0];
}
uint q8sat(float4 v) { return convert(MatrixAcc32, MatrixB8, 0, m4(clamp(v, -448.0, 448.0))).reg[0]; }
float4 e4(uint w) { return f4(convert(MatrixB8, MatrixAcc32, 0, m16(uint2(w, 0u)))); }
// two pairs of binary16, nearest even (D3D12's own conversions truncate)
uint2 h4(float4 v) { const Matrix16 r = convert(MatrixAcc32, MatrixAcc16, 0, m4(v)); return uint2(r.reg[0], r.reg[1]); }
float2 unhalf(uint w) { return float2(f16tof32(w), f16tof32(w >> 16)); }
// The driver moves a conversion whose result is used in a divergent branch alone into that branch, where it reads lanes
// that are not running. A reduction over the wave keeps it outside.
uint pinned(uint v) { return v | (WaveActiveBitOr(v) & opaqueZero); }

// ---------------------------------------------------------------- ../w64_math.glsl (ACT_OPS 3, an operation less, is
// 1% faster and 0.2 dB further from the exact network, and settles the picture a little brighter)
#define ACT_SCALE 2.0
#ifndef ACT_OPS
#define ACT_OPS 4
#endif
float4 act2(float4 x)
{
    const float4 a = abs(x);
#if ACT_OPS == 4
    const float4 m = min(a, 2.0);
    return mad(a, m * mad(-m, 0.162109375, 0.82421875), x);
#else
    const float4 t = saturate(mad(-a, 1.0 / 2.35, 1.0));
    return mad(a, mad(-t, t, 1.0), x);
#endif
}
float4 softmaxE(float4 s)
{
    const float L = 0.55615234375, K = 0.92730712890625;
    const float4 u = saturate(mad(s, 0.0972222164273262 / 5.656854152679443 / (2.0 * L), 0.5));
    const float4 v = mad(mad(mad(u, -8.0 * L * L * L, 12.0 * L * L * L), u, 2.0 * L * K - 6.0 * L * L * L), u, 1.375 - K * L + L * L * L);
    return asfloat((asuint(v) << 5) + 0x48000000u);
}
// the sum of v over the four lanes that hold a matrix column
float columnSum(float4 v)
{
    float s = (v.x + v.y) + (v.z + v.w);
    s += WaveReadLaneAt(s, WaveGetLaneIndex() ^ 32u);
    s += WaveReadLaneAt(s, WaveGetLaneIndex() ^ 16u);
    return s;
}

#define WAVE_SYNC GroupMemoryBarrier();   // between lanes of the group's one wave
