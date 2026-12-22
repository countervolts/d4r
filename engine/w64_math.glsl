// The networks' activation and softmax numerator in f32, for the 64-lane shaders (layer_m64.comp, rr/rr2_x.comp,
// rr/rr2_w.comp): only operations a wave64 issues in one cycle. Not NVIDIA's roundings.

// The activation, doubled: NVIDIA's x (0.5 + y (0.41217 - 0.08108 |y|)), y = clamp(x, -2, 2), is half of
// x + |x| h(|x|), with h rising from 0 to 1. ACT_OPS 4: that polynomial. 3, one operation less: h = 1 - max(0, 1 -
// |x| / 2.35)^2, within 0.02 of the activation, a sixth of the step of the FP8 values it is rounded to there. That is
// enough for Ray Reconstruction F (140 frames at 55 dB either way), not for L: its error always has the same sign, L
// feeds its own output back, and the picture moved from 50 dB to 41 dB of the exact set within 140 frames. Curves fitted
// better drifted as well. The caller takes the factor 2 out again behind the MLP's second matrix (ACT_SCALE).
#ifndef ACT_OPS
#define ACT_OPS 4
#endif
#define ACT_SCALE 2.0
vec2 act2(vec2 x)
{
#if ACT_OPS == 4
    const vec2 m = min(abs(x), vec2(2.0));
    return fma(abs(x), m * fma(-m, vec2(0.162109375), vec2(0.82421875)), x);
#else
    const vec2 t = clamp(fma(-abs(x), vec2(1.0 / 2.35), vec2(1.0)), vec2(0.0), vec2(1.0));
    return fma(abs(x), fma(-t, t, vec2(1.0)), x);
#endif
}
// The softmax's numerator: a cubic v = 1.375 + 0.9273 t - t^3 of the clamped, scaled score t, whose mantissa bits become
// exponent and mantissa. The clamp here is a saturated 0..1, the cubic one in that variable; NVIDIA does the same in
// binary16, so with five mantissa bits left.
float softmaxE(float s)
{
    const float L = 0.55615234375, K = 0.92730712890625;
    const float u = clamp(fma(s, 0.0972222164273262 / 5.656854152679443 / (2.0 * L), 0.5), 0.0, 1.0);
    const float v = fma(fma(fma(u, -8.0 * L * L * L, 12.0 * L * L * L), u, 2.0 * L * K - 6.0 * L * L * L), u, 1.375 - K * L + L * L * L);
    return uintBitsToFloat((floatBitsToUint(v) << 5) + 0x48000000u);
}
