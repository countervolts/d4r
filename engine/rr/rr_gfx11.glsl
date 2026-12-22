// RDNA3 (gfx11, RR_GFX11) forms of the native Ray Reconstruction stages' FP8 operations, included by rr_exact.glsl.
// gfx11 has no FP8 matrix instruction and RADV no VK_EXT_shader_float8, so the reference is ZLUDA's gfx11 lowering of
// mma.m16n8k32.f16.e4m3.e4m3.f16 (D4R_ZLUDA_WMMA_FP8, patches/zluda 0004), which these reproduce bit for bit:
//   - each e4m3 byte is widened on its bits to the binary16 of value * 2^-8 (magnitude at bits 7..14, the sign at 15,
//     the NaN code to a NaN), so the products carry 2^-16;
//   - the accumulator enters scaled by 2^-16, the two K halves (k 0..15, 16..31) run as two chained
//     v_wmma_f32_16x16x16_f16, the sum is scaled back and rounded to binary16 once;
//   - inside each K half the operand positions hold k in ZLUDA's order: position 2q + j holds k 4q + j and position
//     8 + 2q + j holds k 4q + 2 + j (q < 4, j < 2). The instruction's f32 sum depends on that order (tests on an
//     RX 7700 XT: 29% of the outputs change when the same products are permuted), so it is part of the arithmetic.
// FP8 values in registers are their codes (uint); an operand matrix is coopmat<float16_t> holding the widened values.
// RADV's gfx11 layouts: an A or B operand lane l holds row / column l & 15, element i = k i (both half-waves alike);
// an accumulator lane holds column l & 15, element i = row 2i + (l >> 4). The stages' elementwise code is written for
// gfx12's accumulator layout (element i = row i + 8 (l >> 4)), so every A operand is loaded with its rows permuted:
// lane l takes row g11_row(l & 15), and a product's physical row 2i + h is then row i + 8h, i.e. the gfx12 layout.
// That only relabels the outputs (each is its own dot product), so it is exact. Accumulators loaded or built
// elementwise therefore use the gfx12 positions too.
#ifndef RR_GFX10
#define A8 coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define B8 coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#endif

// cvt.rn.satfinite.e4m3 of binary16 bits as ZLUDA computes it on gfx11 (HIP's conversion after clamping infinities
// to 448): nearest even, |x| > 448 -> 0x7e, NaN -> 0x7f, the sign kept. Equal to it for all 65536 inputs.
#ifndef G11_HAVE_H2E4M3  // ptx2rr.py's preamble (a translated head before this file) defines the same
uint g11_h2e4m3(uint h)
{
    const uint s = (h >> 8u) & 0x80u, a = h & 0x7fffu;
    if (a > 0x7c00u) return s | 0x7fu;
    uint c;
    if (a >= 0x2400u) {   // |x| >= 2^-6: an e4m3 normal; rebias 15 -> 7 and round 10 -> 3 mantissa bits
        const uint t = a - 0x2000u;
        c = min((t + 0x3fu + ((t >> 7u) & 1u)) >> 7u, 0x7eu);
    } else {              // e4m3 subnormals: steps of 2^-9 (x * 2^9 is exact in f32)
        c = uint(roundEven(float(uint16BitsToFloat16(uint16_t(a))) * 512.0));
    }
    return s | c;
}
#endif
#ifdef RR_G11_FAST
// RR_G11_FAST: g11_h2e4m3 without its branches (both forms computed, then selected; the branch made every conversion
// a divergent region), and no NaN code (a NaN saturates to 0x7e). Normals: the bits less 8 in the exponent (the scaled
// pattern) rounded to a multiple of 128, nearest even, clamped to 0x7e. Subnormals (steps of 2^-9): |x| * 2^9 < 8 is
// exact in f32, and adding 2^23 rounds it to an integer (nearest even) in the f32 sum's own rounding.
uint g11_code(float16_t h)
{
    const uint b = uint(float16BitsToUint16(h)), a = b & 0x7fffu, t = a - 0x2000u;
    const uint cn = min((t + 0x3fu + ((t >> 7u) & 1u)) >> 7u, 0x7eu);
    precise float m = fma(abs(float(h)), 512.0, 8388608.0);
    return ((b >> 8u) & 0x80u) | (a >= 0x2400u ? cn : floatBitsToUint(m) - 0x4b000000u);
}
uint g11_codef(float x) { return g11_code(float16_t(x)); }
uint g11_code2f(float x, float y) { return g11_codef(x) | (g11_codef(y) << 8u); }
#else
uint g11_code(float16_t h) { return g11_h2e4m3(uint(float16BitsToUint16(h))); }
// an f32 that holds a binary16 value
uint g11_codef(float x) { return g11_code(float16_t(x)); }
uint g11_code2f(float x, float y) { return g11_codef(x) | (g11_codef(y) << 8u); }
#endif
// the exact binary16 value of a code (ZLUDA's e4m3_to_f16_bits; NaN -> 0x7fff with the sign)
float16_t g11_e4h(uint c)
{
#ifdef RR_G11_FAST
    // the scaled pattern times 2^8 (exact: a scaled subnormal becomes a normal); no NaN codes
    return uint16BitsToFloat16(uint16_t(((c & 0x7fu) << 7u) | ((c & 0x80u) << 8u))) * float16_t(256.0);
#endif
    const uint m = c & 0x7fu;
    uint h = m >= 8u ? (m << 7u) + 0x2000u : uint(float16BitsToUint16(float16_t(float(m & 7u) * 0.001953125)));
    h = m == 0x7fu ? 0x7fffu : h;
    return uint16BitsToFloat16(uint16_t(((c & 0x80u) << 8u) | h));
}

#ifndef G11_HAVE_FILL
// four codes -> the scaled binary16 pairs (bytes 0, 1) and (bytes 2, 3), ZLUDA's e4m3x4_to_scaled_f16x2x2
// Two codes at a time: the pair's bytes are spread to bits 0..7 and 16..23 first (one byte permute), then both halves
// are widened together: magnitude to bits 7..14 (the NaN code 0x7f gains bit 14 through the +1 carry), sign to bit 15.
// Bit-identical to the per-byte form for every pair of codes (checked exhaustively); fewer ALU operations per operand,
// which dominate the gfx11 stages (RX 7700 XT, RR D replay at 1024x576 -> 2048x1152: the widening is ~a third of it).
uint g11_w2(uint s)
{
    const uint m = s & 0x007f007fu;
    return ((m | ((m + 0x00010001u) & 0x00800080u)) << 7u) | ((s & 0x00800080u) << 8u);
}
uvec2 g11_sc4(uint packed)
{
#ifdef RR_G11_FAST
    // each code into the high byte of a 16-bit lane (byte permutes), one arithmetic shift per pair moves the magnitude to
    // bits 7..14 with the sign kept at 15 (and copied to 14, cleared). No NaN codes.
    const uint lo = ((packed & 0xffu) << 8u) | ((packed & 0xff00u) << 16u);
    const uint hi = ((packed >> 8u) & 0xff00u) | (packed & 0xff000000u);
    const i16vec2 l = (i16vec2(unpack16(lo)) >> int16_t(1)) & int16_t(0xbfff), h = (i16vec2(unpack16(hi)) >> int16_t(1)) & int16_t(0xbfff);
    return uvec2(pack32(l), pack32(h));
#else
    return uvec2(g11_w2((packed & 0xffu) | ((packed & 0xff00u) << 8u)),
                 g11_w2(((packed >> 16u) & 0xffu) | ((packed >> 8u) & 0x00ff0000u)));
#endif
}
// an operand from its lane's 16 codes in k order (four words): positions in ZLUDA's order
#ifdef RR_GFX10
// packed f16x2 dwords: d = [pair0..pair7] where pair p holds positions (2p, 2p+1)
#define G11_FILL(m, w0, w1, w2, w3) { const uvec2 s0_ = g11_sc4(w0), s1_ = g11_sc4(w1), s2_ = g11_sc4(w2), s3_ = g11_sc4(w3); \
    (m).d[0] = s0_.x; (m).d[1] = s1_.x; (m).d[2] = s2_.x; (m).d[3] = s3_.x; \
    (m).d[4] = s0_.y; (m).d[5] = s1_.y; (m).d[6] = s2_.y; (m).d[7] = s3_.y; }
#else
#define G11_FILL(m, w0, w1, w2, w3) { \
    const uvec2 s0_ = g11_sc4(w0), s1_ = g11_sc4(w1), s2_ = g11_sc4(w2), s3_ = g11_sc4(w3); f16vec2 l_; \
    l_ = unpackFloat2x16(s0_.x); (m)[0] = l_.x; (m)[1] = l_.y; l_ = unpackFloat2x16(s0_.y); (m)[8] = l_.x; (m)[9] = l_.y; \
    l_ = unpackFloat2x16(s1_.x); (m)[2] = l_.x; (m)[3] = l_.y; l_ = unpackFloat2x16(s1_.y); (m)[10] = l_.x; (m)[11] = l_.y; \
    l_ = unpackFloat2x16(s2_.x); (m)[4] = l_.x; (m)[5] = l_.y; l_ = unpackFloat2x16(s2_.y); (m)[12] = l_.x; (m)[13] = l_.y; \
    l_ = unpackFloat2x16(s3_.x); (m)[6] = l_.x; (m)[7] = l_.y; l_ = unpackFloat2x16(s3_.y); (m)[14] = l_.x; (m)[15] = l_.y; }
#endif
#endif
// the A operand row a lane holds: physical row r carries row (r >> 1) + 8 (r & 1)
uint g11_row(uint r) { return (r >> 1u) | ((r & 1u) << 3u); }
// an A operand row-major (rows permuted) or a B operand column-major from a shared byte image (word offset and
// stride, as coopMatLoad takes them for an FP8 matrix): the lane's row / column is 16 consecutive bytes
#ifdef RR_GFX10
#define LD8A(m, ARR, off, stride) { const uint b_ = (off) + g10_arow(gl_SubgroupInvocationID) * (stride); \
    G11_FILL(m, ARR[b_], ARR[b_ + 1u], ARR[b_ + 2u], ARR[b_ + 3u]) }
#define LD8B(m, ARR, off, stride) { const uint b_ = (off) + (gl_SubgroupInvocationID & 15u) * (stride); \
    G11_FILL(m, ARR[b_], ARR[b_ + 1u], ARR[b_ + 2u], ARR[b_ + 3u]) }
#else
#define LD8A(m, ARR, off, stride) { const uint b_ = (off) + g11_row(gl_SubgroupInvocationID & 15u) * (stride); \
    G11_FILL(m, ARR[b_], ARR[b_ + 1u], ARR[b_ + 2u], ARR[b_ + 3u]) }
#define LD8B(m, ARR, off, stride) { const uint b_ = (off) + (gl_SubgroupInvocationID & 15u) * (stride); \
    G11_FILL(m, ARR[b_], ARR[b_ + 1u], ARR[b_ + 2u], ARR[b_ + 3u]) }
#endif
// natural k order (a matrix loaded from the widened weights) -> ZLUDA's positions
#ifndef RR_GFX10
#define G11_PERM(d, s) { (d)[0] = (s)[0]; (d)[1] = (s)[1]; (d)[2] = (s)[4]; (d)[3] = (s)[5]; (d)[4] = (s)[8]; \
    (d)[5] = (s)[9]; (d)[6] = (s)[12]; (d)[7] = (s)[13]; (d)[8] = (s)[2]; (d)[9] = (s)[3]; (d)[10] = (s)[6]; \
    (d)[11] = (s)[7]; (d)[12] = (s)[10]; (d)[13] = (s)[11]; (d)[14] = (s)[14]; (d)[15] = (s)[15]; }
#endif

// FP8 vectors in the accumulator layout: element i of a lane (row i + 8 half) as byte i & 3 of word i >> 2
#define F8V uvec2
// the codes of an accumulator that holds binary16 values
// RR_G11_CODE1: a code per conversion (g11_code) instead of two (g11_code2), for a stage where that is faster
#if defined(RR_G11_FAST) && !defined(RR_G11_CODES) && !defined(RR_G11_CODE1)   // (G11_DIRECT, below: g11_code2)
#define G11_CODES(dst, src) { uint t_[4]; [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) \
    t_[i_ >> 1] = g11_w2c(g11_wid2(f16vec2(float16_t(RR_E(src, i_)), float16_t(RR_E(src, i_ + 1))))); \
    (dst) = uvec2(g11_c4(t_[0], t_[1]), g11_c4(t_[2], t_[3])); }
#else
#define G11_CODES(dst, src) { (dst) = uvec2(0u); [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) \
    (dst)[i_ >> 2] |= g11_code2f(float(RR_E(src, i_)), float(RR_E(src, i_ + 1))) << (8u * uint(i_ & 3)); }
#endif
// the B operand that is the accumulator-layout codes c (the gfx12 elementwise conversion of an accumulator into B):
// rows 0..7 are half-wave 0's codes, 8..15 half-wave 1's
#define G11_B(dst, c) { const uvec2 o_ = uvec2(subgroupShuffleXor((c).x, 16u), subgroupShuffleXor((c).y, 16u)); \
    const bool h_ = gl_SubgroupInvocationID >= 16u; const uvec2 e0_ = h_ ? o_ : (c), e1_ = h_ ? (c) : o_; \
    G11_FILL(dst, e0_.x, e0_.y, e1_.x, e1_.y) }
// store the codes c column-major as bytes (column j at word off + j * stride): what an FP8 B stored column-major or
// an FP8 A (the accumulator's transpose) stored row-major leaves; each half-wave writes its 8 rows
#define G11_ST(c, ARR, off, stride) { const uint b_ = (off) + (gl_SubgroupInvocationID & 15u) * (stride) + \
    (gl_SubgroupInvocationID >= 16u ? 2u : 0u); ARR[b_] = (c).x; ARR[b_ + 1u] = (c).y; }
// G11_DIRECT: the B operands built straight from binary16 values (below) instead of through the codes; RR_G11_CODES
// keeps the codes for a stage where that is faster (preset F's dec0_1 tail)
#if defined(RR_G11_FAST) && !defined(RR_G11_CODES)
#define G11_DIRECT
#endif
#ifdef RR_G11_FAST
// operands straight from binary16 values (engine/rr/hip/rr_hip.h wid2, in RR_G11_FAST's form): the widened value of two
// binary16 values' codes, g11_sc4(g11_code(x) | g11_code(y) << 8).x without the codes. Normals: RNE to 3 mantissa bits
// in the bits, saturated at 448 (infinities and NaN too, as g11_code), the bias change; e4m3 subnormals (|x| < 2^-6):
// |x| + 2 rounds |x| to a multiple of 2^-9 (nearest even) and the fma gives that times 2^-8 exactly; the sign kept.
// Equal for all 65536 inputs (checked on the CPU).
#if defined(RR_RELAXED) && !defined(RR_G11_RELAX_OFF)
// RR_RELAXED (ultra-fast build): the operand is the value itself clamped to +-448 and scaled by 2^-8, not rounded to an
// FP8 step first (more precise than the reference, ~40 dB from it). Codes made from it round half up (g11_w2c).
uint g11_wid2(f16vec2 v)
{
    const f16vec2 c = clamp(v, f16vec2(-448.0hf), f16vec2(448.0hf));
    return packFloat2x16(c * f16vec2(0.00390625hf));
}
#define G11_RELAX 1
// relaxed softmax numerators of two scores held scaled by 2^-16 in f32: the cubic exponent (enc1_ref.softmax_cubic) in
// packed binary16 arithmetic instead of the table, unnormalised (values in [2^-14, 256])
f16vec2 g11_cubic2(float s0, float s1)
{
    f16vec2 m = f16vec2(s0 * 1125.990234375, s1 * 1125.990234375);   // 65536 * 0.017181396484375
    m = clamp(m, f16vec2(-0.55615234375hf), f16vec2(0.55615234375hf));
    const f16vec2 t = fma(m, -m, f16vec2(0.92724609375hf));
    const f16vec2 u = fma(m, t, f16vec2(1.375hf));
    return unpackFloat2x16((packFloat2x16(u) << 5u) & 0x7fe07fe0u);
}
#else
uint g11_wid2(f16vec2 v)
{
    // clamp to 448 (also infinities and NaN), then round to e4m3 by adding and removing C = 2^(max(E, -6) + 7): the sum's
    // ulp is the e4m3 step at |x|'s exponent, nearest even; the fma gives (sum - C) * 2^-8 exactly. Equal to the
    // integer form for all 65536 inputs (checked on the CPU).
    const uint hv = pack32(float16BitsToUint16(v)), m = hv & 0x7fff7fffu;
    const uint mc = pack32(min(unpack16(m), u16vec2(uint16_t(0x5f00u))));
    const uint e = pack32(max(unpack16(mc & 0x7c007c00u), u16vec2(uint16_t(0x2400u))));
    // scaled by 2^-8 throughout: C' = C * 2^-8 (bits e - 0x400); |x| * 2^-8 + C' rounds like |x| + C, and the
    // subtraction of C' is exact
    const f16vec2 cp = unpackFloat2x16(e - 0x04000400u);
    precise f16vec2 sm = fma(unpackFloat2x16(mc), f16vec2(0.00390625hf), cp);
    precise f16vec2 w = sm - cp;
    return (hv & 0x80008000u) | packFloat2x16(w);
}
#endif
// two codes from one g11_wid2 word (a widened value is its code at bits 7..14 with the sign at 15, never bit 14 set):
// g11_code(v.x) | g11_code(v.y) << 8
// a g11_wid2 word with each half's code at its high byte: the magnitude up one bit (bit 14 is 0), the sign kept
#ifdef G11_RELAX
// relaxed: the operand need not be on an FP8 step; round its code half up (bits below the code's byte + half a step)
uint g11_w2c(uint w) { return (w & 0x80008000u) | ((((w << 1u) & 0x7fff7fffu) + 0x00800080u) & 0x7fff7fffu); }
#else
uint g11_w2c(uint w) { return (w & 0x80008000u) | ((w << 1u) & 0x7fff7fffu); }
#endif
// four codes from two such words (bytes 1 and 3 of each: one byte permute)
uint g11_c4(uint a, uint b) { return ((a >> 8u) & 0xffu) | ((a >> 16u) & 0xff00u) | ((b << 8u) & 0xff0000u) | (b & 0xff000000u); }
uint g11_code2(f16vec2 v)
{
    const uint t = g11_w2c(g11_wid2(v));
    return ((t >> 8u) & 0xffu) | ((t >> 16u) & 0xff00u);
}

// Shared-memory FP8 words in the P order (RDNA3): a word of codes c0 c1 c2 c3 is held as bytes c2 c0 c3 c1, so that the
// operand widening needs no byte moves: bytes 1 and 3 are the pair (c0, c1) at each 16-bit lane's high byte, bytes 0
// and 2 the pair (c2, c3) one byte down. The values are the same; only shared arrays use it (the arena keeps the
// standard order).
uint g11_toP(uint w) { return ((w >> 16u) & 0xffu) | ((w << 8u) & 0xff00u) | ((w >> 8u) & 0xff0000u) | ((w << 16u) & 0xff000000u); }
uint g11_fromP(uint p) { return ((p >> 8u) & 0xffu) | ((p >> 16u) & 0xff00u) | ((p << 16u) & 0xff0000u) | ((p << 8u) & 0xff000000u); }
uvec2 g11_sc4p(uint p)
{
    return uvec2(pack32(i16vec2(unpack16(p)) >> int16_t(1)) & 0xbf80bf80u, pack32(i16vec2(unpack16(p << 8u)) >> int16_t(1)) & 0xbf80bf80u);
}
#ifdef RR_GFX10
#define G11_FILLP(m, w0, w1, w2, w3) { const uvec2 s0_ = g11_sc4p(w0), s1_ = g11_sc4p(w1), s2_ = g11_sc4p(w2), s3_ = g11_sc4p(w3); \
    (m).d[0] = s0_.x; (m).d[1] = s1_.x; (m).d[2] = s2_.x; (m).d[3] = s3_.x; \
    (m).d[4] = s0_.y; (m).d[5] = s1_.y; (m).d[6] = s2_.y; (m).d[7] = s3_.y; }
#define LD8AP(m, ARR, off, stride) { const uint b_ = (off) + g10_arow(gl_SubgroupInvocationID) * (stride); \
    G11_FILLP(m, ARR[b_], ARR[b_ + 1u], ARR[b_ + 2u], ARR[b_ + 3u]) }
#define LD8BP(m, ARR, off, stride) { const uint b_ = (off) + (gl_SubgroupInvocationID & 15u) * (stride); \
    G11_FILLP(m, ARR[b_], ARR[b_ + 1u], ARR[b_ + 2u], ARR[b_ + 3u]) }
#else
#define G11_FILLP(m, w0, w1, w2, w3) { \
    const uvec2 s0_ = g11_sc4p(w0), s1_ = g11_sc4p(w1), s2_ = g11_sc4p(w2), s3_ = g11_sc4p(w3); f16vec2 l_; \
    l_ = unpackFloat2x16(s0_.x); (m)[0] = l_.x; (m)[1] = l_.y; l_ = unpackFloat2x16(s0_.y); (m)[8] = l_.x; (m)[9] = l_.y; \
    l_ = unpackFloat2x16(s1_.x); (m)[2] = l_.x; (m)[3] = l_.y; l_ = unpackFloat2x16(s1_.y); (m)[10] = l_.x; (m)[11] = l_.y; \
    l_ = unpackFloat2x16(s2_.x); (m)[4] = l_.x; (m)[5] = l_.y; l_ = unpackFloat2x16(s2_.y); (m)[12] = l_.x; (m)[13] = l_.y; \
    l_ = unpackFloat2x16(s3_.x); (m)[6] = l_.x; (m)[7] = l_.y; l_ = unpackFloat2x16(s3_.y); (m)[14] = l_.x; (m)[15] = l_.y; }
#define LD8AP(m, ARR, off, stride) { const uint b_ = (off) + g11_row(gl_SubgroupInvocationID & 15u) * (stride); \
    G11_FILLP(m, ARR[b_], ARR[b_ + 1u], ARR[b_ + 2u], ARR[b_ + 3u]) }
#define LD8BP(m, ARR, off, stride) { const uint b_ = (off) + (gl_SubgroupInvocationID & 15u) * (stride); \
    G11_FILLP(m, ARR[b_], ARR[b_ + 1u], ARR[b_ + 2u], ARR[b_ + 3u]) }
#endif
#if defined(RR_G11_FAST) && !defined(RR_G11_CODES) && !defined(RR_G11_CODE1)
// the codes of an accumulator straight in the P order: g11_w2c words hold (c0, c1) and (c2, c3) at bytes 1 and 3
#define G11_CODESP(dst, src) { uint t_[4]; [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) \
    t_[i_ >> 1] = g11_w2c(g11_wid2(f16vec2(float16_t(RR_E(src, i_)), float16_t(RR_E(src, i_ + 1))))); \
    (dst) = uvec2((t_[0] & 0xff00ff00u) | ((t_[1] >> 8u) & 0x00ff00ffu), (t_[2] & 0xff00ff00u) | ((t_[3] >> 8u) & 0x00ff00ffu)); }
#else
#define G11_CODESP(dst, src) { G11_CODES(dst, src) (dst) = uvec2(g11_toP((dst).x), g11_toP((dst).y)); }
#endif
#define Q8STAP(src, ARR, off, stride) { F8V c_; G11_CODESP(c_, src) G11_ST(c_, ARR, off, stride) }
// the B operand from the accumulator-layout widened pairs W_ (elements (0,1) (2,3) (4,5) (6,7) of each half-wave):
// G11_B without the codes; rows 0..7 are half-wave 0's
#ifdef RR_GFX10
#define G11_BW(dst, W_) { const uvec4 o_ = uvec4(subgroupShuffleXor((W_).x, 16u), subgroupShuffleXor((W_).y, 16u), \
    subgroupShuffleXor((W_).z, 16u), subgroupShuffleXor((W_).w, 16u)); const bool h_ = gl_SubgroupInvocationID >= 16u; \
    const uvec4 a_ = h_ ? o_ : (W_), b_ = h_ ? (W_) : o_; \
    (dst).d[0] = a_.x; (dst).d[1] = a_.z; (dst).d[2] = b_.x; (dst).d[3] = b_.z; \
    (dst).d[4] = a_.y; (dst).d[5] = a_.w; (dst).d[6] = b_.y; (dst).d[7] = b_.w; }
#elif defined(RR2_HIP)
// (HIP: each half straight from the half wave that has it, two lane reads, not one exchange and two selects)
#define G11_BW(dst, W_) { const uint la_ = gl_SubgroupInvocationID & 15u, lb_ = la_ | 16u; \
    const uvec4 a_ = uvec4(subgroupShuffle((W_).x, la_), subgroupShuffle((W_).y, la_), subgroupShuffle((W_).z, la_), subgroupShuffle((W_).w, la_)), \
        b_ = uvec4(subgroupShuffle((W_).x, lb_), subgroupShuffle((W_).y, lb_), subgroupShuffle((W_).z, lb_), subgroupShuffle((W_).w, lb_)); f16vec2 l_; \
    l_ = unpackFloat2x16(a_.x); (dst)[0] = l_.x; (dst)[1] = l_.y; l_ = unpackFloat2x16(a_.z); (dst)[2] = l_.x; (dst)[3] = l_.y; \
    l_ = unpackFloat2x16(b_.x); (dst)[4] = l_.x; (dst)[5] = l_.y; l_ = unpackFloat2x16(b_.z); (dst)[6] = l_.x; (dst)[7] = l_.y; \
    l_ = unpackFloat2x16(a_.y); (dst)[8] = l_.x; (dst)[9] = l_.y; l_ = unpackFloat2x16(a_.w); (dst)[10] = l_.x; (dst)[11] = l_.y; \
    l_ = unpackFloat2x16(b_.y); (dst)[12] = l_.x; (dst)[13] = l_.y; l_ = unpackFloat2x16(b_.w); (dst)[14] = l_.x; (dst)[15] = l_.y; }
#else
#define G11_BW(dst, W_) { const uvec4 o_ = uvec4(subgroupShuffleXor((W_).x, 16u), subgroupShuffleXor((W_).y, 16u), \
    subgroupShuffleXor((W_).z, 16u), subgroupShuffleXor((W_).w, 16u)); const bool h_ = gl_SubgroupInvocationID >= 16u; \
    const uvec4 a_ = h_ ? o_ : (W_), b_ = h_ ? (W_) : o_; f16vec2 l_; \
    l_ = unpackFloat2x16(a_.x); (dst)[0] = l_.x; (dst)[1] = l_.y; l_ = unpackFloat2x16(a_.z); (dst)[2] = l_.x; (dst)[3] = l_.y; \
    l_ = unpackFloat2x16(b_.x); (dst)[4] = l_.x; (dst)[5] = l_.y; l_ = unpackFloat2x16(b_.z); (dst)[6] = l_.x; (dst)[7] = l_.y; \
    l_ = unpackFloat2x16(a_.y); (dst)[8] = l_.x; (dst)[9] = l_.y; l_ = unpackFloat2x16(a_.w); (dst)[10] = l_.x; (dst)[11] = l_.y; \
    l_ = unpackFloat2x16(b_.y); (dst)[12] = l_.x; (dst)[13] = l_.y; l_ = unpackFloat2x16(b_.w); (dst)[14] = l_.x; (dst)[15] = l_.y; }
#endif
// an accumulator that holds binary16 values as that B operand
#define G11_BWA(dst, src) { uvec4 w_; [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) \
    w_[i_ >> 1] = g11_wid2(f16vec2(float16_t(RR_E(src, i_)), float16_t(RR_E(src, i_ + 1)))); G11_BW(dst, w_) }
#endif
