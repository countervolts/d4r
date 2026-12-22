// RDNA2 (gfx10) opt-in int8 DP4A helpers for the native Ray Reconstruction stages (rr2_q8.comp).
// All products are 16x16x16 int8 dotPacked4x8 (v_dot4c_i32_i8_dpp) accumulated in int32 over the full K of a
// product, then dequantised once with per-output-row (A) and per-output-column (B) float scales.  Weights are
// pre-quantised offline (rr2_pack.py) per output column over full K.
#ifndef RR_GFX10_INT8_GLSL
#define RR_GFX10_INT8_GLSL

struct Q8M { uint q[4]; };          // 16 int8 values per lane (4 packed words, natural byte order)
struct Q8I { int s[8]; };           // int32 sums for the 8 output rows of a lane
struct Q8P16 { uint p[4]; };        // 8 binary16 accumulator values per lane, packed f16x2 pairs

// zero-init from a shared zero vector: keeps the accumulator in VGPRs so ACO fuses every dot4 with DPP
#ifdef RR_G10_VZERO
// volatile loads: every product gets zero registers of its own (NIR would share one load), so the first dot of a sum is
// the fused v_dot4c_i32_i8_dpp as well instead of v_mov_b32_dpp + v_dot4_i32_i8
spirv_instruction(id = 61) uvec4 q8_vload(spirv_by_reference uvec4 p, spirv_literal int operands);
#define QZ0_ q8_vload(QZ4[0], 1)
#define QZ1_ q8_vload(QZ4[1], 1)
#else
#define QZ0_ QZ4[0]
#define QZ1_ QZ4[1]
#endif
#define Q8_ZERO(acc) { const uvec4 z0_ = QZ0_, z1_ = QZ1_; \
    (acc).s[0] = int(z0_.x); (acc).s[1] = int(z0_.y); (acc).s[2] = int(z0_.z); (acc).s[3] = int(z0_.w); \
    (acc).s[4] = int(z1_.x); (acc).s[5] = int(z1_.y); (acc).s[6] = int(z1_.z); (acc).s[7] = int(z1_.w); }

#define Q8_DOT_ROW(AC, I, aw, bw) { const uint av_ = swizzleInvocationsMaskedAMD((aw), uvec3(0x18u, uint(I), 0u)); \
    (AC).s[I] += dotPacked4x8EXT(int(av_), int(bw)); }
#define Q8_DOT_WORD(acc, aw_, bw_) { const uint A_ = (aw_), B_ = (bw_); \
    Q8_DOT_ROW(acc, 0, A_, B_) Q8_DOT_ROW(acc, 1, A_, B_) Q8_DOT_ROW(acc, 2, A_, B_) Q8_DOT_ROW(acc, 3, A_, B_) \
    Q8_DOT_ROW(acc, 4, A_, B_) Q8_DOT_ROW(acc, 5, A_, B_) Q8_DOT_ROW(acc, 6, A_, B_) Q8_DOT_ROW(acc, 7, A_, B_) }
#define Q8_DOT16(acc, aq, bq) { \
    Q8_DOT_WORD(acc, (aq).q[0], (bq).q[0]) Q8_DOT_WORD(acc, (aq).q[1], (bq).q[1]) \
    Q8_DOT_WORD(acc, (aq).q[2], (bq).q[2]) Q8_DOT_WORD(acc, (aq).q[3], (bq).q[3]) }

// float scale of A row I (A scale is per lane A-row; broadcast within the 8-lane group) times B column scale
#define Q8_SCALE_ROW(sa, sb, I) (uintBitsToFloat(swizzleInvocationsMaskedAMD(floatBitsToUint(sa), \
    uvec3(0x18u, uint(I), 0u))) * (sb))
// accumulate into an f32 element, or (RR_G10_ACC16) an f16 element through one f32 fma (v_fma_mix)
float q8_acc_fma(float a, float b, float c) { return fma(a, b, c); }
float16_t q8_acc_fma(float a, float b, float16_t c) { return float16_t(fma(a, b, float(c))); }
#define Q8_ADD_F32_I(dst, acc, sa, sb, I) { (dst).e[I] = q8_acc_fma(float((acc).s[I]), Q8_SCALE_ROW(sa, sb, I), (dst).e[I]); }
#define Q8_ADD_F32_R_I(dst, acc, sa, sb, I) { RR_E(dst, I) = q8_acc_fma(float((acc).s[I]), Q8_SCALE_ROW(sa, sb, I), RR_E(dst, I)); }
#define Q8_ADD_F32_R(dst, acc, sa, sb) { \
    Q8_ADD_F32_R_I(dst, acc, sa, sb, 0) Q8_ADD_F32_R_I(dst, acc, sa, sb, 1) \
    Q8_ADD_F32_R_I(dst, acc, sa, sb, 2) Q8_ADD_F32_R_I(dst, acc, sa, sb, 3) \
    Q8_ADD_F32_R_I(dst, acc, sa, sb, 4) Q8_ADD_F32_R_I(dst, acc, sa, sb, 5) \
    Q8_ADD_F32_R_I(dst, acc, sa, sb, 6) Q8_ADD_F32_R_I(dst, acc, sa, sb, 7) }
#define Q8_TO_H16_I(dst, acc, sa, sb, I) { RR_E(dst, I) = float16_t(float((acc).s[I]) * Q8_SCALE_ROW(sa, sb, I)); }
#define Q8_TO_H16_R(dst, acc, sa, sb) { \
    Q8_TO_H16_I(dst, acc, sa, sb, 0) Q8_TO_H16_I(dst, acc, sa, sb, 1) \
    Q8_TO_H16_I(dst, acc, sa, sb, 2) Q8_TO_H16_I(dst, acc, sa, sb, 3) \
    Q8_TO_H16_I(dst, acc, sa, sb, 4) Q8_TO_H16_I(dst, acc, sa, sb, 5) \
    Q8_TO_H16_I(dst, acc, sa, sb, 6) Q8_TO_H16_I(dst, acc, sa, sb, 7) }
#ifdef RR_G10_GRP8
// grouped A scales (one scale per 8 output rows, rr2_pack.py q8_tiles group 8): all eight elements of a lane's A
// half share the lane's loaded scale, so the single multiply per lane replaces eight DPP scale broadcasts.
#define Q8_ADD_F32(dst, acc, sa, sb) { const float q8sc_ = (sa) * (sb); \
    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) RR_E(dst, i_) = q8_acc_fma(float((acc).s[i_]), q8sc_, RR_E(dst, i_)); }
#define Q8_TO_H16(dst, acc, sa, sb) { const float q8sc_ = (sa) * (sb); \
    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) RR_E(dst, i_) = float16_t(float((acc).s[i_]) * q8sc_); }
#define Q8_DEQ_INIT(sa, sb) const float q8sc_ = (sa) * (sb);
#define Q8_DEQ_TERM(sa, sb, I) q8sc_
#else
#define Q8_ADD_F32(dst, acc, sa, sb) { \
    Q8_ADD_F32_I(dst, acc, sa, sb, 0) Q8_ADD_F32_I(dst, acc, sa, sb, 1) \
    Q8_ADD_F32_I(dst, acc, sa, sb, 2) Q8_ADD_F32_I(dst, acc, sa, sb, 3) \
    Q8_ADD_F32_I(dst, acc, sa, sb, 4) Q8_ADD_F32_I(dst, acc, sa, sb, 5) \
    Q8_ADD_F32_I(dst, acc, sa, sb, 6) Q8_ADD_F32_I(dst, acc, sa, sb, 7) }
#define Q8_TO_H16(dst, acc, sa, sb) { \
    Q8_TO_H16_I(dst, acc, sa, sb, 0) Q8_TO_H16_I(dst, acc, sa, sb, 1) \
    Q8_TO_H16_I(dst, acc, sa, sb, 2) Q8_TO_H16_I(dst, acc, sa, sb, 3) \
    Q8_TO_H16_I(dst, acc, sa, sb, 4) Q8_TO_H16_I(dst, acc, sa, sb, 5) \
    Q8_TO_H16_I(dst, acc, sa, sb, 6) Q8_TO_H16_I(dst, acc, sa, sb, 7) }
#define Q8_DEQ_INIT(sa, sb)
#define Q8_DEQ_TERM(sa, sb, I) Q8_SCALE_ROW(sa, sb, I)
#endif

// The exact path's FP8 operands are satfinite e4m3: activations are rounded to binary16 and clamped to +-448 (NaN to
// its zero code).  The int8 path quantises full f32/binary16 activations per token instead, so it must apply the same
// range: an extreme HDR/Inf input otherwise reaches activations above 448 (which exact saturates) and a single outlier
// token poisons a whole window's values.  A per-token maximum above 448 (or a non-finite maximum) takes a rare
// saturation path that clamps the operands to +-448 and sets the scale maximum to 448; the common path (all values
// within +-448) is unchanged and executes only a subgroup-uniform guard.
#define Q8_MAX_VAL 448.0
f16vec2 q8_sat2(f16vec2 v)
{
    return clamp(v, f16vec2(-Q8_MAX_VAL), f16vec2(Q8_MAX_VAL));
}
// Round-to-nearest int8 packing of four binary16 values (two packed words) into four bytes with one word.
// Adding 2^23 in the fma rounds to the nearest even integer for |x| <= 127; the low byte is the two's-complement
// signed byte (2^23 is a multiple of 256).  No clamp needed when |value * inv| <= 127.
// 1.5 * 2^23: adding a signed magnitude <= 127 stays in [2^23, 2^24), whose f32 spacing is exactly 1, so the low
// byte of the result's bits is the two's-complement int8 (negative halves no longer cross into the 0.5-spaced binade).
#define Q8_PACK_MAGIC 12582912.0
#ifdef RR_G10_LEAN
// RR_G10_LEAN: two elements per v_pk_fma_f16. v * (inv / 256) + 6.0 lands in [4, 8), whose binary16 step is 2^-8, so the
// low byte of each half is the two's-complement int8; one shift and one bit-field insert join the two words. The byte
// order of a word is e0 e2 e1 e3 (rr2_pack.py packs the weights' K order the same way).
uint q8_join(f16vec2 a, f16vec2 b)
{
    const uint x = packFloat2x16(a), y = packFloat2x16(b) << 8u;
    return (x & 0x00ff00ffu) | (y & 0xff00ff00u);
}
uint q8_pack4_16(uint w0, uint w1, f16vec2 i16)
{
    return q8_join(fma(unpackFloat2x16(w0), i16, f16vec2(6.0)), fma(unpackFloat2x16(w1), i16, f16vec2(6.0)));
}
uint q8_pack4_f16(uint w0, uint w1, float inv)
{
    return q8_pack4_16(w0, w1, f16vec2(float16_t(inv * 0.00390625)));
}
uint q8_pack4_old(uint w0, uint w1, float inv)
#else
uint q8_pack4_f16(uint w0, uint w1, float inv)
#endif
{
    const f16vec2 p0 = unpackFloat2x16(w0), p1 = unpackFloat2x16(w1);
    // The low byte of the magic-rounded f32 is the two's-complement signed byte (2^23 + q has mantissa q for
    // |q| <= 127; below 2^23 the mantissa borrow gives the same low byte).  Packing the bits directly with
    // floatBitsToUint lets ACO emit byte-select moves/or3 instead of four int conversions.
    const uint b0 = floatBitsToUint(fma(float(p0.x), inv, Q8_PACK_MAGIC));
    const uint b1 = floatBitsToUint(fma(float(p0.y), inv, Q8_PACK_MAGIC));
    const uint b2 = floatBitsToUint(fma(float(p1.x), inv, Q8_PACK_MAGIC));
    const uint b3 = floatBitsToUint(fma(float(p1.y), inv, Q8_PACK_MAGIC));
    return (b0 & 0xffu) | ((b1 & 0xffu) << 8u) | ((b2 & 0xffu) << 16u) | ((b3 & 0xffu) << 24u);
}
// Saturation path for q8_pack4_f16: clamp each binary16 operand to +-448 before scaling.  Only entered when a
// quantisation maximum exceeded 448 or was non-finite, so the fast path above keeps its original behaviour for every
// finite input in range.
uint q8_pack4_f16_sat(uint w0, uint w1, float inv)
{
    return q8_pack4_f16(packFloat2x16(q8_sat2(unpackFloat2x16(w0))), packFloat2x16(q8_sat2(unpackFloat2x16(w1))), inv);
}
// saturate a HAC accumulator's binary16 values in place (only used on the rare extreme-value path before packing)
void q8_sat_hac(inout HAC h)
{
    [[unroll]] for (int i = 0; i < 8; i += 2) {
        const f16vec2 v = q8_sat2(f16vec2(float16_t(RR_E(h, i)), float16_t(RR_E(h, i + 1))));
        RR_E(h, i) = float16_t(v.x);
        RR_E(h, i + 1) = float16_t(v.y);
    }
}
// four binary16 values in e4m3-widened form (value * 2^-8, rr_gfx11.glsl g11_sc4) -> signed int8
uint q8_pack4_wf16(uint w0, uint w1, float inv)
{
    return q8_pack4_f16(w0, w1, inv * 256.0);
}
// four e4m3 codes (natural byte order) -> signed int8 with inv = 127 / max_operand_value
uint q8_pack4_code(uint cw, float inv)
{
    const uvec2 w = g11_sc4(cw);
#ifdef RR_G10_LEAN
    return q8_pack4_16(w.x, w.y, f16vec2(float16_t(inv)));   // the codes are widened at 2^-8: no scale left
#else
    return q8_pack4_f16(w.x, w.y, inv * 256.0);
#endif
}
// four e4m3 codes in the P order (the gather record's layout, rr_gfx11.glsl g11_sc4p) -> signed int8
uint q8_pack4_codep(uint cw, float inv)
{
    const uvec2 w = g11_sc4p(cw);
#ifdef RR_G10_LEAN
    return q8_pack4_old(w.x, w.y, inv * 256.0);
#else
    return q8_pack4_f16(w.x, w.y, inv * 256.0);
#endif
}

#ifdef RR_G10_LEAN
// 2 * act(h): with A = |h|, Y = min(A, 2): act = h (0.5 + sign(h) Y (b - a Y)), so 2 act = h + A (2 Y (b - a Y)): five
// packed operations instead of seven; the factor 2 goes into the hidden scale
f16vec2 q8_act2(f16vec2 h)
{
    const f16vec2 A = abs(h), Y = min(A, f16vec2(2.0));
    const f16vec2 t = fma(Y, f16vec2(-0.162109375), f16vec2(0.82421875));
    return fma(A, t * Y, h);
}
#define Q8_ACT(d, x) const f16vec2 d = q8_act2(x);
#define Q8_HMAX 896.0
#define Q8_HSC (0.5 / 127.0)
#else
#define Q8_ACT(d, x) precise f16vec2 h_ = x; precise f16vec2 y_ = clamp(h_, f16vec2(-2.0), f16vec2(2.0)); \
    precise f16vec2 g_ = fma(y_, fma(-abs(y_), f16vec2(0.0810546875), f16vec2(0.412109375)), f16vec2(0.5)); \
    precise f16vec2 d = h_ * g_;
#define Q8_HMAX 448.0
#define Q8_HSC (1.0 / 127.0)
#endif
f16vec2 q8_sat2h(f16vec2 v) { return clamp(v, f16vec2(-Q8_HMAX), f16vec2(Q8_HMAX)); }
#ifdef RR_G10_LEAN
float16_t q8_max3(f16vec2 v, float16_t m) { return max(max(abs(v.x), abs(v.y)), m); }
#endif
// packed f16 max helpers: max of absolute f16 values as f16vec2
f16vec2 q8_max_abs(f16vec2 m, f16vec2 v) { return max(m, abs(v)); }
float q8_f16_vec_max_val(f16vec2 m)
{
    const uint b = max(uint(float16BitsToUint16(m.x)), uint(float16BitsToUint16(m.y)));
    return float(uint16BitsToFloat16(uint16_t(b)));
}
float q8_f16_bits_val(uint b)
{
    return float(uint16BitsToFloat16(uint16_t(b)));
}
// max magnitude f16 bit pattern of a packed word (two values) as uint16 in low bits
uint q8_f16max_word(uint w, uint m)
{
    const f16vec2 v = abs(unpackFloat2x16(w));
    const uint b = max(uint(float16BitsToUint16(v.x)), uint(float16BitsToUint16(v.y)));
    return max(m, b);
}
void q8_make_scale_inv(float mx, out float sc, out float inv)
{
    sc = mx * (1.0 / 127.0);
    inv = mx > 0.0 ? 127.0 / mx : 0.0;
}


uint q8_f16_vec_max_bits(f16vec2 m)
{
    return max(uint(float16BitsToUint16(m.x)), uint(float16BitsToUint16(m.y)));
}
// FP8-rounded operand helpers: g11_wid2 gives e4m3(value) * 2^-8 as binary16; inv scales that to int8
void q8_fp8_scale_inv(uint mxbits, out float sc_true, out float inv_f16)
{
    const uint mw = g11_wid2(f16vec2(hb(mxbits), hb(mxbits)));
    const float mf = float(uint16BitsToFloat16(uint16_t(mw & 0xffffu)));
    inv_f16 = mf > 0.0 ? 127.0 / mf : 0.0;
    sc_true = mf * (256.0 / 127.0);
}
void q8_wid_hac(HAC h, out uint w0, out uint w1, out uint w2, out uint w3)
{
    w0 = g11_wid2(f16vec2(float16_t(RR_E(h, 0)), float16_t(RR_E(h, 1))));
    w1 = g11_wid2(f16vec2(float16_t(RR_E(h, 2)), float16_t(RR_E(h, 3))));
    w2 = g11_wid2(f16vec2(float16_t(RR_E(h, 4)), float16_t(RR_E(h, 5))));
    w3 = g11_wid2(f16vec2(float16_t(RR_E(h, 6)), float16_t(RR_E(h, 7))));
}

// e4m3 code helpers: magnitude max over four codes in a word
uint q8_cmax_word(uint cw, uint m)
{
    const u8vec4 b = unpack8(cw & 0x7f7f7f7fu);
    const uint lo = max(max(uint(b.x), uint(b.y)), max(uint(b.z), uint(b.w)));
    return max(m, lo);
}
float q8_code_val(uint c) { return float(g11_e4h(c)); }
void q8_code_scale_inv(uint mx, out float sc, out float inv)
{
    const float v = q8_code_val(mx);
    sc = v * (1.0 / 127.0);
    inv = v > 0.0 ? 127.0 / v : 0.0;
}

// HAC accumulator layout -> packed f16 words of its 8 values (rows i + 8*hl, column lane & 15)
uint q8_pack_hac_lo(HAC h, float inv)
{
    return q8_pack4_f16(packFloat2x16(f16vec2(float16_t(RR_E(h, 0)), float16_t(RR_E(h, 1)))),
                        packFloat2x16(f16vec2(float16_t(RR_E(h, 2)), float16_t(RR_E(h, 3)))), inv);
}
uint q8_pack_hac_hi(HAC h, float inv)
{
    return q8_pack4_f16(packFloat2x16(f16vec2(float16_t(RR_E(h, 4)), float16_t(RR_E(h, 5)))),
                        packFloat2x16(f16vec2(float16_t(RR_E(h, 6)), float16_t(RR_E(h, 7)))), inv);
}
f16vec2 q8_hac_max(HAC h, f16vec2 m)
{
#ifdef RR_G10_LEAN
    float16_t t = m.x;
    [[unroll]] for (int i = 0; i < 8; i += 2) t = max(max(abs(float16_t(RR_E(h, i))), abs(float16_t(RR_E(h, i + 1)))), t);
    return f16vec2(t, m.y);
#endif
    m = q8_max_abs(m, f16vec2(float16_t(RR_E(h, 0)), float16_t(RR_E(h, 1))));
    m = q8_max_abs(m, f16vec2(float16_t(RR_E(h, 2)), float16_t(RR_E(h, 3))));
    m = q8_max_abs(m, f16vec2(float16_t(RR_E(h, 4)), float16_t(RR_E(h, 5))));
    m = q8_max_abs(m, f16vec2(float16_t(RR_E(h, 6)), float16_t(RR_E(h, 7))));
    return m;
}
// B operand tile from a HAC accumulator (columns are tokens, rows K split across the two 8-lane halves):
// words 0,1 = rows 0..7 (hl 0), words 2,3 = rows 8..15 (hl 1), duplicated in both halves
void q8_b_from_hac(out Q8M dst, HAC h, float inv)
{
    const uint lo = q8_pack_hac_lo(h, inv), hi = q8_pack_hac_hi(h, inv);
    const uint olo = subgroupShuffleXor(lo, 16u), ohi = subgroupShuffleXor(hi, 16u);
    const bool hh = gl_SubgroupInvocationID >= 16u;
    dst.q[0] = hh ? olo : lo;
    dst.q[1] = hh ? ohi : hi;
    dst.q[2] = hh ? lo : olo;
    dst.q[3] = hh ? hi : ohi;
}
// build a B operand tile from the two packed words of each lane half (already int8)
void q8_b_from_halves(out Q8M dst, uint lo, uint hi)
{
    const uint olo = subgroupShuffleXor(lo, 16u), ohi = subgroupShuffleXor(hi, 16u);
    const bool hh = gl_SubgroupInvocationID >= 16u;
    dst.q[0] = hh ? olo : lo;
    dst.q[1] = hh ? ohi : hi;
    dst.q[2] = hh ? lo : olo;
    dst.q[3] = hh ? hi : ohi;
}
f16vec2 q8_max_halves(f16vec2 m)
{
    const uint w = subgroupShuffleXor(packFloat2x16(m), 16u);
    return max(m, abs(unpackFloat2x16(w)));
}
// one half's two packed words (lo=rows0..3, hi=rows4..7 of this half), stored as separate helpers
void q8_hac_words(HAC h, float inv, out uint lo, out uint hi)
{
    lo = q8_pack_hac_lo(h, inv);
    hi = q8_pack_hac_hi(h, inv);
}

// weight loaders: each output tile block is 16 scale floats followed by K/16 tiles of 64 words
// (16 output rows/cols x 4 packed-K words); word offsets are W_Q_<NAME>.
#define Q8_BLK(K) (16u + 4u * (K))
#define Q8_LD_WORD(BASE, BITEM, K, KT, ROW) ((BASE) + (BITEM) * Q8_BLK(K) + 16u + (KT) * 64u + (ROW) * 4u)
#define LDA8(dst, base, k, mt, kt) { const uint b_ = Q8_LD_WORD((base), (mt), (k), (kt), g10_arow(gl_SubgroupInvocationID)); \
    const uvec4 q_ = w128.w[b_ >> 2u]; (dst).q[0] = q_.x; (dst).q[1] = q_.y; (dst).q[2] = q_.z; (dst).q[3] = q_.w; }
#define LDB8(dst, base, k, nt, kt) { const uint b_ = Q8_LD_WORD((base), (nt), (k), (kt), gl_SubgroupInvocationID & 15u); \
    const uvec4 q_ = w128.w[b_ >> 2u]; (dst).q[0] = q_.x; (dst).q[1] = q_.y; (dst).q[2] = q_.z; (dst).q[3] = q_.w; }
#define LDAS(dst, base, k, mt) (dst = w32f.w[(base) + (mt) * Q8_BLK(k) + g10_arow(gl_SubgroupInvocationID)])
#define LDBS(dst, base, k, nt) (dst = w32f.w[(base) + (nt) * Q8_BLK(k) + (gl_SubgroupInvocationID & 15u)])

// shared int8 operand loaders from a token-major layout [token][stride words]
#define LDQ_A(dst, ARR, off, stride) { const uint b_ = (off) + g10_arow(gl_SubgroupInvocationID) * (stride); \
    (dst).q[0] = ARR[b_]; (dst).q[1] = ARR[b_ + 1u]; (dst).q[2] = ARR[b_ + 2u]; (dst).q[3] = ARR[b_ + 3u]; }
#define LDQ_B(dst, ARR, off, stride) { const uint b_ = (off) + (gl_SubgroupInvocationID & 15u) * (stride); \
    (dst).q[0] = ARR[b_]; (dst).q[1] = ARR[b_ + 1u]; (dst).q[2] = ARR[b_ + 2u]; (dst).q[3] = ARR[b_ + 3u]; }
// the same for the KVS space, which RR2_KIND 5 aliases into one shared allocation (KV accessor)
#define LDKV_A(dst, off, stride) { const uint b_ = (off) + g10_arow(gl_SubgroupInvocationID) * (stride); \
    (dst).q[0] = KV(b_); (dst).q[1] = KV(b_ + 1u); (dst).q[2] = KV(b_ + 2u); (dst).q[3] = KV(b_ + 3u); }
#define LDKV_B(dst, off, stride) { const uint b_ = (off) + (gl_SubgroupInvocationID & 15u) * (stride); \
    (dst).q[0] = KV(b_); (dst).q[1] = KV(b_ + 1u); (dst).q[2] = KV(b_ + 2u); (dst).q[3] = KV(b_ + 3u); }

// persistent accumulator access (G10F8 f32 elements): pair of elements i, i+1 as binary16
#define Q8_ACC_PAIR(acc, i) f16vec2(float16_t(RR_E(acc, i)), float16_t(RR_E(acc, i + 1)))

// Two-element guide head product (RR_GFX10): each lane computes two output features instead of eight, so the
// unused rows of the 16-channel guide head (only 3 encoder gates / 4 decoder features are read) are not computed.
// Element 0 on half hl holds feature 2*hl, element 1 holds feature 2*hl+1: the source lane offset I of each 8-lane
// group supplies the weight row for element I (the same DPP8 broadcast and dot2 accumulation order as
// rr_gfx10.glsl's coopMatMulAdd, so the results are bit-identical to the four used rows of the full product).
struct Q8G2 { float e[2]; };
uint q8_grow(uint l) { return 2u * (l >> 4u) + (l & 1u); }
#define LDAG(dst, base, k, mt, kt) { const uint e_ = W_WIDE + (base) + 256u * ((mt) * ((k) / 16u) + (kt)) + \
    16u * q8_grow(gl_SubgroupInvocationID); const uvec4 u0_ = w128.w[e_ >> 3u], u1_ = w128.w[(e_ >> 3u) + 1u]; \
    (dst).d[0] = u0_.x; (dst).d[1] = u0_.z; (dst).d[2] = u1_.x; (dst).d[3] = u1_.z; \
    (dst).d[4] = u0_.y; (dst).d[5] = u0_.w; (dst).d[6] = u1_.y; (dst).d[7] = u1_.w; }
Q8G2 q8_g2_mma(G10M a, G10M b, Q8G2 c)
{
    Q8G2 o = c;
    [[unroll]] for (int d = 0; d < 8; ++d) {
        const uint bd = b.d[d];
        o.e[0] = g10_dot2(unpackFloat2x16(swizzleInvocationsMaskedAMD(a.d[d], uvec3(0x18u, 0u, 0u))),
                          unpackFloat2x16(bd), o.e[0]);
        o.e[1] = g10_dot2(unpackFloat2x16(swizzleInvocationsMaskedAMD(a.d[d], uvec3(0x18u, 1u, 0u))),
                          unpackFloat2x16(bd), o.e[1]);
    }
    return o;
}
Q8G2 q8_g2_k32b(Q8G2 acc, G10M a0, G10M b0, G10M a1, G10M b1)
{
    acc.e[0] *= 1.52587890625e-05; acc.e[1] *= 1.52587890625e-05;
    acc = q8_g2_mma(a1, b1, q8_g2_mma(a0, b0, acc));
    acc.e[0] = rnd16(acc.e[0] * 65536.0); acc.e[1] = rnd16(acc.e[1] * 65536.0);
    return acc;
}
f16vec2 q8_g2_k32bf(Q8G2 acc, G10M a0, G10M b0, G10M a1, G10M b1)
{
    acc.e[0] *= 1.52587890625e-05; acc.e[1] *= 1.52587890625e-05;
    acc = q8_g2_mma(a1, b1, q8_g2_mma(a0, b0, acc));
    return f16vec2(float16_t(acc.e[0] * 65536.0), float16_t(acc.e[1] * 65536.0));
}

// acc: current f32 accumulator (G10F8); full-K int8 product (tiles = K/16) accumulating int32 then dequant once
#define Q8_PRODUCT_F32(acc, sum, dst, ktiles, LDA_EXPR, LDB_EXPR, SCA, SCB) { \
    Q8_ZERO(sum) \
    [[unroll]] for (uint kt_ = 0u; kt_ < (ktiles); ++kt_) { Q8M a_, b_; LDA_EXPR; LDB_EXPR; Q8_DOT16(sum, a_, b_) } \
    float sa_, sb_; SCA; SCB; Q8_ADD_F32(dst, sum, sa_, sb_) }

#endif
