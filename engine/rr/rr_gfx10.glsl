// RDNA2 (gfx10, RR_GFX10) software cooperative matrices for the native Ray Reconstruction stages.
//
// gfx10 has neither FP8 matrices nor f16 WMMA nor (on RADV) VK_KHR_cooperative_matrix.  The stages therefore
// emulate RADV's gfx11 f16 cooperative-matrix arithmetic with v_dot2c_f32_f16 (SPV_VALVE_mixed_float_dot_product,
// capability 6912 / instruction 6916) and subgroup broadcasts.  The arithmetic matches engine/rr/rr_gfx11.glsl:
// operands are widened FP8 values (rr_gfx11.glsl g11_sc4 / g11_sc4p), every K pair is accumulated in f32 in the
// same order as gfx11's WMMA, and K32 keeps the same scale / binary16 rounding.
//
// Fragment layouts:
//   B8 (G10M): lane l holds B column l & 15, 8 packed f16x2 words in ZLUDA's K-pair order (positions 2d, 2d+1).
//              Both halves hold the same column (as in gfx11 WMMA).
//   A8 (G10M): lane l with (l & 1) == 0 holds logical row ((l & 15) >> 1) + 8 * (l >= 16), same 8 dwords.
//              DPP/ballot row_share:2i then broadcasts lane (l & 16) + 2i = row i + 8 * (l >> 4) to every
//              lane, so output element i of lane l is logical (row i + 8*(l>>4), column l & 15), the gfx12
//              accumulator layout the stages' elementwise code and codecs already use.
//   ACC/HAC (G10F8/G10H8): eight elements e[0..7] per lane in that gfx12 layout.
#ifndef RR_GFX10_GLSL
#define RR_GFX10_GLSL

struct G10F8 { float e[8]; };
struct G10H8 { float16_t e[8]; };
struct G10M { uint d[8]; };
#if defined(RR_G10_INT8)
// RDNA2 opt-in int8 DP4A operands (engine/rr/rr2_pack.py q8_tiles): 16 int8 values in four words and their
// per-row (A) / per-column (B) full-K float scale.
struct G10Q8M { uint q[4]; float s; };
#endif

#define ACC G10F8
#define HAC G10H8
#define A8 G10M
#define B8 G10M

// element access for accumulator-like matrices (coopmat in RR_GFX11, struct here)
#define RR_E(x, i) ((x).e[i])

spirv_instruction(extensions = ["SPV_VALVE_mixed_float_dot_product"], capabilities = [6912], id = 6916)
float g10_dot2(f16vec2 a, f16vec2 b, float c);

// row of A held by lane l (see header): duplicated in both 8-lane groups of each 16-lane half
uint g10_arow(uint l) { return (l & 7u) | ((l & 16u) >> 1u); }

G10F8 g10_zero()
{
    G10F8 z;
    [[unroll]] for (int i = 0; i < 8; ++i) z.e[i] = 0.0;
    return z;
}

// C = A * B + C, 16x16x16 f16 operands (already scaled by 2^-8), f32 accumulation in gfx11's WMMA order.
// DPP8 broadcast within each 8-lane group: ACO fuses swizzleInvocationsMaskedAMD(0x18, I, 0) into
// v_dot2c_f32_f16_dpp, unlike the row_share-style mask (separate v_permlane16 on gfx10).
#define G10_ROW(I, BD) { \
    const uint av_ = swizzleInvocationsMaskedAMD(a.d[d], uvec3(0x18u, (I), 0u)); \
    o.e[I] = g10_dot2(unpackFloat2x16(av_), unpackFloat2x16(BD), o.e[I]); }
#ifdef RR_G10_DP4A
// Experimental opt-in approximate product: quantize each lane's 16 A/B operands to signed int8 with one scale per
// 16-deep tile row/column, then use the hardware int8 dot product (v_dot4_i32_i8, twice v_dot2's MAC rate). This
// per-product form re-quantizes on every call; a production build would pre-quantize weights/activations once.
struct G10Q { int q[4]; float scale; };
G10Q g10_quant(G10M m)
{
    float v[16];
    float mx = 0.0;
    [[unroll]] for (int d = 0; d < 8; ++d) {
        const f16vec2 p = unpackFloat2x16(m.d[d]);
        v[2 * d] = float(p.x); v[2 * d + 1] = float(p.y);
        mx = max(mx, max(abs(v[2 * d]), abs(v[2 * d + 1])));
    }
    G10Q r;
    r.scale = mx > 0.0 ? mx * (1.0 / 127.0) : 0.0;
    const float inv = mx > 0.0 ? 127.0 / mx : 0.0;
    [[unroll]] for (int j = 0; j < 4; ++j) {
        const int q0 = int(roundEven(clamp(v[4 * j] * inv, -127.0, 127.0)));
        const int q1 = int(roundEven(clamp(v[4 * j + 1] * inv, -127.0, 127.0)));
        const int q2 = int(roundEven(clamp(v[4 * j + 2] * inv, -127.0, 127.0)));
        const int q3 = int(roundEven(clamp(v[4 * j + 3] * inv, -127.0, 127.0)));
        const uint w = (uint(q0) & 0xffu) | ((uint(q1) & 0xffu) << 8u) |
                       ((uint(q2) & 0xffu) << 16u) | ((uint(q3) & 0xffu) << 24u);
        r.q[j] = int(w);
    }
    return r;
}
#define G10_QROW(I) { int sum_ = 0; \
    [[unroll]] for (int k = 0; k < 4; ++k) { \
        const uint av = swizzleInvocationsMaskedAMD(uint(aq.q[k]), uvec3(0x18u, uint(I), 0u)); \
        sum_ += dotPacked4x8EXT(int(av), bq.q[k]); } \
    const uint sa_ = swizzleInvocationsMaskedAMD(floatBitsToUint(aq.scale), uvec3(0x18u, uint(I), 0u)); \
    o.e[I] = fma(float(sum_), uintBitsToFloat(sa_) * bq.scale, o.e[I]); }
G10F8 coopMatMulAdd(G10M a, G10M b, G10F8 c)
{
    const G10Q aq = g10_quant(a), bq = g10_quant(b);
    G10F8 o = c;
    G10_QROW(0) G10_QROW(1) G10_QROW(2) G10_QROW(3)
    G10_QROW(4) G10_QROW(5) G10_QROW(6) G10_QROW(7)
    return o;
}
#undef G10_QROW
#else
G10F8 coopMatMulAdd(G10M a, G10M b, G10F8 c)
{
    G10F8 o = c;
    [[unroll]] for (int d = 0; d < 8; ++d) {
        const uint bd = b.d[d];
        // source lane (lane & 16) + 2*I: row_share:2*I within each 16-lane half
        G10_ROW(0, bd) G10_ROW(1, bd) G10_ROW(2, bd) G10_ROW(3, bd)
        G10_ROW(4, bd) G10_ROW(5, bd) G10_ROW(6, bd) G10_ROW(7, bd)
    }
    return o;
}
#endif
#undef G10_ROW
#if defined(RR_G10_INT8)
// One K32 step (two 16-deep tiles) of an int8 product with full-K per-row/column scales: int32 sums of four
// v_dot4_i32_i8_dpp per tile and output row, one f32 dequantisation and add per output element.
G10F8 g10_q8_madd2(G10Q8M a0, G10Q8M b0, G10Q8M a1, G10Q8M b1, G10F8 c, int zacc)
{
    G10F8 o = c;
#define G10_Q8_ROW(I) { int sum_ = zacc; \
    [[unroll]] for (int d_ = 0; d_ < 4; ++d_) { \
        const uint av0 = swizzleInvocationsMaskedAMD(a0.q[d_], uvec3(0x18u, (I), 0u)); \
        sum_ += dotPacked4x8EXT(int(av0), int(b0.q[d_])); \
        const uint av1 = swizzleInvocationsMaskedAMD(a1.q[d_], uvec3(0x18u, (I), 0u)); \
        sum_ += dotPacked4x8EXT(int(av1), int(b1.q[d_])); \
    } \
    const uint sa_ = swizzleInvocationsMaskedAMD(floatBitsToUint(a0.s), uvec3(0x18u, (I), 0u)); \
    o.e[I] = fma(float(sum_), uintBitsToFloat(sa_) * b0.s, c.e[I]); }
    G10_Q8_ROW(0) G10_Q8_ROW(1) G10_Q8_ROW(2) G10_Q8_ROW(3)
    G10_Q8_ROW(4) G10_Q8_ROW(5) G10_Q8_ROW(6) G10_Q8_ROW(7)
    return o;
}
#undef G10_Q8_ROW
#endif

#endif
