// What the shaders for a 64-lane wave on AMD's D3D12 driver share, Ray Reconstruction's (rr64.hlsli) and preset M's
// (layer_m64.hlsl, front_m64.hlsl): matrices, activation and softmax.
// A lane of a 64-lane wave holds four elements of a 16x16 matrix: rows cb ... cb + 3 of column col for an accumulator and
// a B operand, columns cb ... cb + 3 of row col for an A operand, as RADV lays them out on gfx12. AGS passes them in the
// first registers of its matrix: four f32 for an accumulator, one word for an FP8 operand; the rest is ignored.
// An f32 instruction of a 64-lane wave issues on both of the SIMD's vector units at once, a binary16 or integer one
// does not: everything beside the products is f32 (../w64_math.glsl).
#ifndef ROUNDED
#define ROUNDED 0            // 1: NVIDIA's binary16 roundings (preset M's and L's exact set)
#endif
#define M_EXACT 0
#define D4R_WMMA_SHARED_WORDS 1
#include "ags_wmma.hlsli"
#include "m_wmma.hlsli"
#include "rtx_texture.hlsli"
#define FOR(i, n) [unroll] for (uint i = 0u; i < uint(n); ++i)

static uint lane, col, cb;
static uint opaqueWord;      // 0, of which the driver knows no bit: a constant added to a sum with it stays the instruction's offset, not an OR
static uint opaqueZero;      // 0 (the driver does not know): keeps it from unrolling the loops over heads and branches
#if ROUNDED
static float opaque8191, opaque8192, opaqueOne;      // 8191, 8192 and 1, the same way: r16, f32
#else
static const float opaque8191 = 8191.0;
#endif
void lanes(uint2 group)
{
    opaqueZero = group.x >> 31;
    opaqueWord = group.x >> 16;
#if ROUNDED
    opaque8191 = asfloat(0x45FFF800u + opaqueZero); opaque8192 = asfloat(0x46000000u + opaqueZero); opaqueOne = asfloat(0x3F800000u + opaqueZero);
#endif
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
// Four tiles side by side, so that one load brings the lane's words of all four: a SIMD spends about as long on a load of four bytes as on one
// of sixteen, whose data it waits for anyway (runtime_m_d3d12.cpp layOut puts a stage's tiles in the order of use). RW4: the lane's address in
// the first four; WORD: its word of the tile t of those that the vectors w hold
#define RW4 (64u * col + 4u * cb)
#define WORD(w, t) w[(t) >> 2][(t) & 3u]
// Two matrices of a loop's step share their registers: half of the first one's are free after the first half of its products. Which half the
// request for the second one's tiles 4g ... 4g + 3 follows, for NT tiles of channels
#define HALF(g) (NT > 2u && (g) >= NT / 4u ? 1u : 0u)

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
// an f32 value that binary16 holds, to it: a conversion that truncates takes two values an instruction
uint2 pack16(float4 v) { return uint2(f32tof16(v.x) | (f32tof16(v.y) << 16), f32tof16(v.z) | (f32tof16(v.w) << 16)); }
float2 unhalf(uint w) { return float2(f16tof32(w), f16tof32(w >> 16)); }
// The driver moves a conversion whose result is used in a divergent branch alone into that branch, where it reads lanes
// that are not running. One lane's value read outside of the branch keeps it there.
// PINNED_BY_ALL: with a reduction over the wave in its place, some 20 instructions more, but in a few layers the driver then copies less
#ifndef PINNED_BY_ALL
uint pinned(uint v) { return v | (WaveReadLaneFirst(v) & opaqueZero); }
#else
uint pinned(uint v) { return v | (WaveActiveBitOr(v) & opaqueZero); }
#endif
uint mul24(uint a, uint b) { return (a & 0xffffffu) * (b & 0xffffffu); }        // (of 32-bit factors a product takes four times as long)

// ---------------------------------------------------------------- activation and softmax
// The activation x (0.5 + y (0.412109375 - 0.0810546875 |y|)), y = clamp(x, -2, 2), itself: twice of it (../w64_math.glsl) and
// half of that again behind the matrix is another FP8 value below 2^-6, where FP8 has the fixed step 2^-9. |y| / 2 and the second
// factor (0.5 + x / 4 beyond +-2) are saturations, which cost nothing
float4 act2(float4 x)
{
    const float4 a = saturate(abs(x) * 0.5);
    return x * saturate(mad(x, mad(a, -0.162109375, 0.412109375), 0.5));
}
// A softmax's exponential, times a factor that the division by the sum takes out again: a cubic in steps of 2^-10, as in binary16.
// Its last ten bits become the number's exponent and mantissa, five bits each
float4 softmaxE(float4 s)
{
    const float L = 0.55615234375, K = 0.92724609375, SCALE = 0.017181396484375;       // the kernels' own: 0x3873, 0x3B6B, 0x2466
    const float4 m = mad(saturate(mad(s, SCALE / (2.0 * L), 0.5)), 2.0 * L, -L);
    const float4 v = mad(mad(-m, m, K), m, 1.375 + 12288.0);       // 12288: whose last place is 2^-10
    return asfloat((asuint(v) << 18) + 0x28000000u);
}
// the sum of v over the four lanes that hold a matrix column
float columnSum(float4 v)
{
    float s = (v.x + v.y) + (v.z + v.w);
    s += WaveReadLaneAt(s, WaveGetLaneIndex() ^ 32u);
    s += WaveReadLaneAt(s, WaveGetLaneIndex() ^ 16u);
    return s;
}

// An f32 value to binary16's precision, in f32 and two instructions of one cycle each (a conversion there and back takes
// three): v * 8191 rounds away the bits that the exact v * 8192 minus it then lacks. Right for every f32 mantissa, ties
// included; for results below binary16's normal range it keeps too many bits, which no sum of FP8 products reaches (they
// are multiples of 2^-18). The zero, which the driver does not know, keeps it from adding the two factors up. (So it does not
// know 8191 in the exact sets: as a literal it takes four bytes more each time, a twelfth of all the code of their layers)
float4 r16(float4 v) { return mad(v, 8192.0, mad(v, -opaque8191, asfloat(opaqueZero))); }
float r16(float v) { return mad(v, 8192.0, mad(v, -opaque8191, asfloat(opaqueZero))); }
// An RTX card's tanh and exponential in binary16 cut the rest off, as this driver's conversion does
float4 cut16(float4 v) { return float4(f16tof32(f32tof16(v.x)), f16tof32(f32tof16(v.y)), f16tof32(f32tof16(v.z)), f16tof32(f32tof16(v.w))); }
// tanh.approx.f16: the argument itself up to 1 / 256, one from 8 on, the rest cut off. Right for every FP8 value and for half of it, which are
// all that preset M's head has. Of their magnitudes 7.5 and 8 lie on the two sides of 8: a line between them, limited to one, is above the
// formula or cut to the same value at the first and one at the second
float4 tanhCut(float4 v)
{
    const float4 a = abs(v), t = max(min(mad(1.0 / (exp2(a * 2.88539) + 1.0), -2.000004, 1.000002), saturate(mad(a, 0.0001220703125, 0.999053955078125))), min(a, 0.00390625));
    return asfloat((asuint(t) & 0x7FFFE000u) | (asuint(v) & ~0x7FFFE000u));
}

half2 halves(uint w) { return asfloat16(uint16_t2(uint16_t(w & 0xffffu), uint16_t(w >> 16))); }

// what a limit at FP8's largest value, 448, makes of values that were converted without it: 0x7F, a NaN, is one beyond 448
uint limited(uint w) { return w - ((((w & 0x7F7F7F7Fu) + 0x01010101u) >> 7) & 0x01010101u); }

#if ROUNDED
// ---------------------------------------------------------------- NVIDIA's binary16 roundings (nearest even)
// Arithmetic in binary16, four values in two words: AGS's element-wise operations are the only ones that AMD's D3D12
// driver packs in a 64-lane wave (v_pk_add_f16, v_pk_mul_f16: two values an instruction of two cycles)
uint2 element16(uint op, uint2 a, uint2 b)
{
    const uint4 u = uint4(a, 0u, 0u), v = uint4(b, 0u, 0u);
    [unroll] for (uint i = 0; i < 4; ++i) amdOp(0x35, 0, matrixIO(i, 1), i < 2u ? u[2 * i] : 0u, i < 2u ? u[2 * i + 1u] : 0u);
    [unroll] for (uint j = 0; j < 4; ++j) amdOp(0x35, 0, matrixIO(j, 2), j < 2u ? v[2 * j] : 0u, j < 2u ? v[2 * j + 1u] : 0u);
    amdOp(0x35, 1, MatrixAcc16, op, 0);
    uint r[8];
    [unroll] for (uint k = 0; k < 8; ++k) r[k] = amdOp(0x35, 2, (k & 3u) | ((k >> 2) << 4), 0, 0);
    return uint2(r[0], r[1]);
}
uint2 add16(uint2 a, uint2 b) { return element16(1u, a, b); }
uint2 sub16(uint2 a, uint2 b) { return element16(2u, a, b); }
// The driver fuses a product with the sum it goes into: that is what NVIDIA's code does in the softmax (mul16 there). Where
// it rounds the product, mulr16 fuses it with a zero that the driver does not know, in the same time.
uint2 mul16(uint2 a, uint2 b) { return element16(3u, a, b); }
uint2 mulr16(uint2 a, uint2 b) { return add16(mul16(a, b), uint2(opaqueZero, opaqueZero)); }
#define TWICE(half) uint2((half) * 0x10001u, (half) * 0x10001u)
uint low(uint w) { return (w & 0xffffu) | (w << 16); }          // a word's low value in both halves (which costs nothing: element16 takes it from there)
uint both16(float v) { return low(h4(float4(v, 0.0, 0.0, 0.0)).x); }      // a value in binary16, in both halves
// binary16 to f32 (exact): as a fused multiply-add, which issues on both vector units, where the conversion does not
float4 f32(uint2 v) { return mad(float4(unhalf(v.x), unhalf(v.y)), opaqueOne, 0.0); }
float4 sum32(uint2 a, uint2 b) { return mad(float4(unhalf(a.x), unhalf(a.y)), opaqueOne, float4(unhalf(b.x), unhalf(b.y))); }
uint exchange(uint v, uint lanes) { return WaveReadLaneAt(v, WaveGetLaneIndex() ^ lanes); }
// The sums over a matrix column of two words of each lane, in NVIDIA's order: the lane's two, the lanes 32 and 16 further, the pair
#define COLUMN_SUMS(N) void columnSums16(uint2 v[N], out float r[N]) \
{ \
    uint s[N]; \
    FOR(i0, N) s[i0] = add16(uint2(v[i0].x, 0u), uint2(v[i0].y, 0u)).x; \
    FOR(i1, N) s[i1] = add16(uint2(s[i1], 0u), uint2(exchange(s[i1], 32u), 0u)).x; \
    FOR(i2, N) s[i2] = add16(uint2(s[i2], 0u), uint2(exchange(s[i2], 16u), 0u)).x; \
    FOR(i3, N) r[i3] = mad(f16tof32(add16(uint2(s[i3], 0u), uint2(s[i3] >> 16, 0u)).x), opaqueOne, 0.0); \
}
COLUMN_SUMS(4) COLUMN_SUMS(2)
// The softmax's numerator: v = 1.375 + (0.92725 - t t) t, whose bits shifted are its exponential; the even value's carry reaches the odd
// one, as in NVIDIA's. t = the score * 0.0972222164273262 / 5.656854152679443, which NVIDIA's code limits to +-0.55615234375; the score limited
// to 32.375, in front of both roundings, gives the same number
uint2 softmax16(float4 score)
{
    const uint2 t = mulr16(h4(clamp(score, -32.375, 32.375)), TWICE(0x2466u));
    const uint2 v = add16(mul16(t, sub16(TWICE(0x3B6Bu), mul16(t, t))), TWICE(0x3D80u));
    return (v << 5) + 0x7FF88000u;
}
// The activation of an f32 sum whose last rounding is still to come, in FP8: x (0.5 + y (0.412109375 - 0.0810546875 |y|)),
// y = clamp(x, -2, 2). The two sums take their product unrounded, as in the machine code that NVIDIA's compiler makes of its kernels
// for an RTX card; ZLUDA rounds it. |y| / 2 and the second factor (0.5 + x / 4 beyond +-2) are saturations, which cost nothing.
// (Single binary16 operations issue on both vector units too)
#define ACTIVATIONS(N) void activations(float4 sum[N], out uint r[N]) \
{ \
    half4 x[N], a[N], y[N]; \
    FOR(i0, N) { const uint2 w = h4(sum[i0]); x[i0] = half4(halves(w.x), halves(w.y)); } \
    FOR(i1, N) a[i1] = saturate(abs(x[i1]) * half(0.5)); \
    FOR(i2, N) y[i2] = mad(a[i2], (half4)half(-0.162109375), (half4)half(0.412109375)); \
    FOR(i4, N) y[i4] = saturate(mad(x[i4], y[i4], (half4)half(0.5))); \
    FOR(i6, N) y[i6] = x[i6] * y[i6]; \
    FOR(i7, N) r[i7] = q8(mad(float4(y[i7]), opaqueOne, 0.0)); \
}
ACTIVATIONS(4) ACTIVATIONS(2)
#endif

#define WAVE_SYNC GroupMemoryBarrier();   // between lanes of the group's one wave
