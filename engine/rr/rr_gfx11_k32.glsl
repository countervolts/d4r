// RR_GFX11: the weight loads and the 32-deep step of the native stages (rr_gfx11.glsl explains the arithmetic).
// Included after ACC / HAC / RM / CM and the binding-1 views. W_WIDE (a -D of the build) is the f16 element at which
// the weight file carries its widened copy: element W_WIDE + j is byte j of the image widened like an FP8 operand
// (value * 2^-8), so a stage's byte offsets address it unchanged.
layout(set = 0, binding = 1, std430) readonly buffer W128 { uvec4 w[]; } w128;
#ifndef W_WIDE
#error RR_GFX11 needs W_WIDE (the widened weight copy, engine/rr/widen_weights.py)
#endif
// A: the lane's (permuted) row is 16 consecutive f16, two 16-byte loads (base and tiles are multiples of 16 bytes)
#ifdef RR_GFX10
// gfx10 A layout: lane l holds logical row g10_arow(l) directly (no gfx11 row permutation)
#define LDA(dst, base, k, mt, kt) { const uint e_ = W_WIDE + (base) + 256u * ((mt) * ((k) / 16u) + (kt)) + \
    16u * g10_arow(gl_SubgroupInvocationID); const uvec4 u0_ = w128.w[e_ >> 3u], u1_ = w128.w[(e_ >> 3u) + 1u]; \
    (dst).d[0] = u0_.x; (dst).d[1] = u0_.z; (dst).d[2] = u1_.x; (dst).d[3] = u1_.z; \
    (dst).d[4] = u0_.y; (dst).d[5] = u0_.w; (dst).d[6] = u1_.y; (dst).d[7] = u1_.w; }
// B: widen_weights.py --gfx10-header reordered each 16x16 B tile so lane l holds column l & 15 as its 8 ZLUDA
// k-pair dwords (16 f16) contiguous: two 16-byte loads
#define LDB(dst, base, n, kt, nt) { const uint c_ = gl_SubgroupInvocationID & 15u; \
    const uint e_ = W_WIDE + (base) + 256u * ((kt) * ((n) / 16u) + (nt)) + 16u * c_; \
    const uvec4 u0_ = w128.w[e_ >> 3u], u1_ = w128.w[(e_ >> 3u) + 1u]; \
    (dst).d[0] = u0_.x; (dst).d[1] = u0_.y; (dst).d[2] = u0_.z; (dst).d[3] = u0_.w; \
    (dst).d[4] = u1_.x; (dst).d[5] = u1_.y; (dst).d[6] = u1_.z; (dst).d[7] = u1_.w; }
#define RND(m) [[unroll]] for (int i_ = 0; i_ < 8; ++i_) RR_E(m, i_) = rnd16(RR_E(m, i_));
#else
#define LDA(dst, base, k, mt, kt) { const uint e_ = W_WIDE + (base) + 256u * ((mt) * ((k) / 16u) + (kt)) + \
    16u * g11_row(gl_SubgroupInvocationID & 15u); const uvec4 u0_ = w128.w[e_ >> 3u], u1_ = w128.w[(e_ >> 3u) + 1u]; \
    f16vec2 l_; l_ = unpackFloat2x16(u0_.x); (dst)[0] = l_.x; (dst)[1] = l_.y; l_ = unpackFloat2x16(u0_.y); (dst)[8] = l_.x; (dst)[9] = l_.y; \
    l_ = unpackFloat2x16(u0_.z); (dst)[2] = l_.x; (dst)[3] = l_.y; l_ = unpackFloat2x16(u0_.w); (dst)[10] = l_.x; (dst)[11] = l_.y; \
    l_ = unpackFloat2x16(u1_.x); (dst)[4] = l_.x; (dst)[5] = l_.y; l_ = unpackFloat2x16(u1_.y); (dst)[12] = l_.x; (dst)[13] = l_.y; \
    l_ = unpackFloat2x16(u1_.z); (dst)[6] = l_.x; (dst)[7] = l_.y; l_ = unpackFloat2x16(u1_.w); (dst)[14] = l_.x; (dst)[15] = l_.y; }
#define LDB(dst, base, n, kt, nt) { B8 t_; coopMatLoad(t_, w16.w, W_WIDE + (base) + 256u * ((kt) * ((n) / 16u) + (nt)), 16u, RM); G11_PERM(dst, t_) }
#define RND(m) [[unroll]] for (int i_ = 0; i_ < 8; ++i_) (m)[i_] = rnd16((m)[i_]);
#endif
#if defined(RR_GFX10) && defined(RR_G10_INT8)
// RDNA2 int8 weight operands: each 16x16 tile is 80 words (64 data words: 16 rows x 4 packed-int8 words, then 16
// float32 full-K row/column scales), see engine/rr/rr2_pack.py q8_tiles. Base is a word offset (W_Q_*).
#define LDA8(dst, base, k, mt, kt) { const uint t_ = (base) + 80u * ((mt) * ((k) / 16u) + (kt)); \
    const uint r_ = g10_arow(gl_SubgroupInvocationID); const uvec4 q_ = w128.w[(t_ >> 2u) + r_]; \
    (dst).q[0] = q_.x; (dst).q[1] = q_.y; (dst).q[2] = q_.z; (dst).q[3] = q_.w; (dst).s = w32f.w[t_ + 64u + r_]; }
#define LDB8(dst, base, n, kt, nt) { const uint t_ = (base) + 80u * ((kt) * ((n) / 16u) + (nt)); \
    const uint r_ = gl_SubgroupInvocationID & 15u; const uvec4 q_ = w128.w[(t_ >> 2u) + r_]; \
    (dst).q[0] = q_.x; (dst).q[1] = q_.y; (dst).q[2] = q_.z; (dst).q[3] = q_.w; (dst).s = w32f.w[t_ + 64u + r_]; }
#endif
#if defined(RR_MIX)
#error RR_GFX11 has no RR_MIX build
#endif
#if (defined(RR_MIX) || defined(RR_RELAXED)) && !defined(RR_GFX10)
#error RR_GFX11 builds the exact arithmetic only
#endif
#define RAC ACC
#define RV(x) float(x)
// C * 2^-16 (exact), the two halves, * 2^16 (exact), one rounding to binary16
#ifdef RR_GFX10
// RR_GFX10: weight operands are widened scaled up by 2^8 (widen_weights.py --gfx10-header) while shared/accumulator
// operands carry the gfx11 2^-8 scale, so a weight product already is the true f32 value: the f32 accumulator enters
// and leaves directly (no *2^-16 / *2^16). K32B is the both-operands-scaled form (attention P V and the guide head,
// whose weight matrix is not scaled up: see widen_weights.py), identical to the gfx11 arithmetic.
#ifdef RR_G10_RELAXED
// opt-in approximate build (D4R_RR_GFX10_RELAXED=1): keep the f32 accumulator through the chain instead of
// rounding to binary16 after every 32-deep step (the final store/residual still rounds once)
#define K32(acc, a0, b0, a1, b1) { \
    (acc) = coopMatMulAdd((a1), (b1), coopMatMulAdd((a0), (b0), (acc))); }
#else
#define K32(acc, a0, b0, a1, b1) { \
    (acc) = coopMatMulAdd((a1), (b1), coopMatMulAdd((a0), (b0), (acc))); \
    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) RR_E(acc, i_) = rnd16(RR_E(acc, i_)); }
#endif
#define K32B(acc, a0, b0, a1, b1) { [[unroll]] for (int i_ = 0; i_ < 8; ++i_) RR_E(acc, i_) *= 1.52587890625e-05; \
    (acc) = coopMatMulAdd((a1), (b1), coopMatMulAdd((a0), (b0), (acc))); \
    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) RR_E(acc, i_) = rnd16(RR_E(acc, i_) * 65536.0); }
// final step of a chain: round straight to binary16 (HAC) instead of f32 (rnd16 widens back to f32 only for the next)
#define K32F(outh, acc, a0, b0, a1, b1) { ACC p_ = coopMatMulAdd((a1), (b1), coopMatMulAdd((a0), (b0), (acc))); \
    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) RR_E(outh, i_) = float16_t(RR_E(p_, i_)); }
#define K32BF(outh, acc, a0, b0, a1, b1) { ACC p_ = (acc); [[unroll]] for (int i_ = 0; i_ < 8; ++i_) RR_E(p_, i_) *= 1.52587890625e-05; \
    p_ = coopMatMulAdd((a1), (b1), coopMatMulAdd((a0), (b0), p_)); \
    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) RR_E(outh, i_) = float16_t(RR_E(p_, i_) * 65536.0); }
#define K32H(acc, a0, b0, a1, b1) { ACC p_ = acc; [[unroll]] for (int i_ = 0; i_ < 8; ++i_) RR_E(p_, i_) *= 1.52587890625e-05; \
    p_ = coopMatMulAdd((a1), (b1), coopMatMulAdd((a0), (b0), p_)); \
    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) RR_E(acc, i_) = float16_t(RR_E(p_, i_) * 65536.0); }
#else
#define K32(acc, a0, b0, a1, b1) { [[unroll]] for (int i_ = 0; i_ < 8; ++i_) (acc)[i_] *= 1.52587890625e-05; \
    (acc) = coopMatMulAdd((a1), (b1), coopMatMulAdd((a0), (b0), (acc))); \
    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) (acc)[i_] = rnd16((acc)[i_] * 65536.0); }
#define K32B(acc, a0, b0, a1, b1) K32(acc, a0, b0, a1, b1)
#define K32F(outh, acc, a0, b0, a1, b1) { K32(acc, a0, b0, a1, b1); \
    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) RR_E(outh, i_) = float16_t(RR_E(acc, i_)); }
#define K32BF(outh, acc, a0, b0, a1, b1) { K32B(acc, a0, b0, a1, b1); \
    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) RR_E(outh, i_) = float16_t(RR_E(acc, i_)); }
#define K32H(acc, a0, b0, a1, b1) { ACC p_ = ACC(acc); [[unroll]] for (int i_ = 0; i_ < 8; ++i_) p_[i_] *= 1.52587890625e-05; \
    p_ = coopMatMulAdd((a1), (b1), coopMatMulAdd((a0), (b0), p_)); \
    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) (acc)[i_] = float16_t(p_[i_] * 65536.0); }
#endif
#if defined(RR_GFX10) && defined(RR_G10_INT8)
// one 32-deep int8 DP4A step with gfx10's exact binary16 rounding at the K32 boundary
#define Q8K32(acc, a0, b0, a1, b1) { ACC qp_ = g10_q8_madd2((a0), (b0), (a1), (b1), (acc), qz0); RND(qp_) (acc) = qp_; }
#define Q8K32F(outh, acc, a0, b0, a1, b1) { ACC qp_ = g10_q8_madd2((a0), (b0), (a1), (b1), (acc), qz0); \
    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) RR_E(outh, i_) = float16_t(qp_.e[i_]); }
// FP8-code and f16 activation quantisation helpers for the shared operands: code magnitude is monotonic in the code
// (e4m3), so the per-token/per-column maximum is a byte max; scales are float32, values signed int8 (-127..127).
uint g10_q8_cmax(uint cw, uint mx)
{
    mx = max(mx, cw & 0x7fu);
    mx = max(mx, (cw >> 8u) & 0x7fu);
    mx = max(mx, (cw >> 16u) & 0x7fu);
    mx = max(mx, (cw >> 24u) & 0x7fu);
    return mx;
}
float g10_q8_scale(uint mx)
{
    return mx == 0u ? 0.0 : float(g11_e4h(mx)) * (1.0 / 127.0);
}
// pack four true binary16 values (two f16x2 words) scaled by inv into four signed bytes
uint g10_q8_pack_f16w2(uint w0, uint w1, float inv)
{
    const vec2 s = vec2(inv);
    const vec2 a = vec2(unpackFloat2x16(w0)) * s;
    const vec2 b = vec2(unpackFloat2x16(w1)) * s;
    const int q0 = int(a.x), q1 = int(a.y), q2 = int(b.x), q3 = int(b.y);
    return (uint(q0) & 0xffu) | ((uint(q1) & 0xffu) << 8u) |
           ((uint(q2) & 0xffu) << 16u) | ((uint(q3) & 0xffu) << 24u);
}
// the same for widened words (f16 value * 2^-8): the scale inv * 2^8 is applied in f32 (f16 would overflow)
uint g10_q8_pack_wf16w2(uint w0, uint w1, float inv)
{
    const vec2 s = vec2(inv * 256.0);
    const vec2 a = vec2(unpackFloat2x16(w0)) * s;
    const vec2 b = vec2(unpackFloat2x16(w1)) * s;
    const int q0 = int(a.x), q1 = int(a.y), q2 = int(b.x), q3 = int(b.y);
    return (uint(q0) & 0xffu) | ((uint(q1) & 0xffu) << 8u) |
           ((uint(q2) & 0xffu) << 16u) | ((uint(q3) & 0xffu) << 24u);
}
uint g10_q8_pack_code(uint cw, float inv)
{
    const uvec2 w = g11_sc4(cw);
    return g10_q8_pack_wf16w2(w.x, w.y, inv);
}
uint g10_q8_f16max(uint w, uint m)
{
    m = max(m, w & 0x7fffu);
    return max(m, (w >> 16u) & 0x7fffu);
}
float g10_q8_f16_scale(uint mxbits)
{
    return mxbits == 0u ? 0.0 : float(uint16BitsToFloat16(uint16_t(mxbits))) * (256.0 / 127.0);
}
float g10_q8_f16_inv(uint mxbits)
{
    return mxbits == 0u ? 0.0 : 127.0 / (float(uint16BitsToFloat16(uint16_t(mxbits))) * 256.0);
}
uint g10_q8_pack_f(float a, float b, float c, float d, float inv)
{
    const int q0 = int(roundEven(clamp(a * inv, -127.0, 127.0)));
    const int q1 = int(roundEven(clamp(b * inv, -127.0, 127.0)));
    const int q2 = int(roundEven(clamp(c * inv, -127.0, 127.0)));
    const int q3 = int(roundEven(clamp(d * inv, -127.0, 127.0)));
    return (uint(q0) & 0xffu) | ((uint(q1) & 0xffu) << 8u) | ((uint(q2) & 0xffu) << 16u) | ((uint(q3) & 0xffu) << 24u);
}
uint g10_q8_codes_max2(uint cw0, uint cw1)
{
    uint m = 0u;
    m = g10_q8_cmax(cw0, m);
    return g10_q8_cmax(cw1, m);
}
#endif
