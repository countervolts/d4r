// d4r engine, presets M and L: the input stage's per-pixel features, shared by enc0_m.comp (M) and layer_m.comp
// KIND 3 (L, whose input stage gathers the same 32 feature slots). The including shader declares the parameter
// block (EP) and the bindings colorTex, motionTex, depthTex, prevMvTex, halfTex, featTex, mvAOut, mvBOut, mvCOut and
// noise. EP names the parameter block (default p). ENC0_DISPLAY_MV: the block has displayMv, mvMax and mvPix
// (enc0_m.comp), and display-resolution motion is taken when displayMv is set.
#ifndef EP
#define EP p
#endif
// ENC0_PAIRS (no FP8 hardware, fp8_soft.glsl, RDNA3's stages): the dither on a pair, in packed binary16, rounded by
// e4m3RoundHalf2 (equal to the scalar form for every binary16 value): the two values on the FP8 grid, one packFloat2x16
#ifndef ENC0_PAIRS
#define ENC0_PAIRS 0
#endif
// ENC0_DEDUP: a candidate along the same vector as an earlier one (uniform motion, display-resolution motion) takes
// that one's sample of the previous result instead of fetching and converting it again (the same value)
#ifndef ENC0_DEDUP
#define ENC0_DEDUP ENC0_PAIRS
#endif
#ifndef ENC0_DISPLAY_MV
#define ENC0_DISPLAY_MV 0
#endif
#ifndef ENC0_FAST
#define ENC0_FAST 0
#endif
// F8T: the type of an FP8 feature slot; F8OF(h): a binary16 value on the FP8 grid as one. Without FP8 support (the
// v_dot2 stages, fp8_soft.glsl) the slots are binary16 values on the FP8 grid.
#if !ENC0_PAIRS && !defined(F8T)
#define F8T floate4m3_t
#define F8OF(h) floate4m3_t(h)
#endif
const float L10 = 3.3219281;
// LDR (NGX's *_ldr_* kernels, the game did not set the HDR flag): display-referred colour, no exposure and no
// range compression anywhere.
#ifndef LDR
#define LDR 0
#endif
#if LDR
float compress1(float v) { return v; }
#elif ENC0_FAST
float compress1(float v) { return log2(max(fma(v, 100.0, 1.0), 1e-4)) * (0.30103 * 0.36); }
vec3 compressScaled(vec3 s, float e1) { return log2(max(fma(s, vec3(100.0 * e1), vec3(1.0)), vec3(1e-4))) * (0.30103 * 0.36); }
#else
float compress1(float v) {
    precise float mapped = fma(v, 100.0, 1.0);
    precise float lg = log2(max(mapped, 1e-4));
    precise float base10 = lg * 0.30103;
    precise float result = base10 * 0.36;
    return result;
}
#endif
vec3 compress(vec3 v) { return vec3(compress1(v.x), compress1(v.y), compress1(v.z)); }
#if LDR
float colour1(float v) { return isinf(v) || isnan(v) ? 0.0 : min(v, 32752.0); }
#else
float colour1(float v) { return compress1(isinf(v) || isnan(v) ? 0.0 : min(v, 32752.0)); }
#endif
ivec2 texel(ivec2 t) { return clamp(t, ivec2(0), EP.size - 1); }
vec2 motion(ivec2 t) { return EP.mvScale * (EP.mvOffs + texelFetch(motionTex, texel(t), 0).xy); }
#if !ENC0_PAIRS
// NGX's dithered truncation of an f16 value to the FP8 grid
F8T dither(float v, uint n)
{
    const float16_t h = float16_t(isinf(v) || isnan(v) ? 0.0 : min(v, 1024.0));
    const uint e = uint(float16BitsToUint16(h)) & 0xFC00u;
    precise float16_t added = h + uint16BitsToFloat16(uint16_t(e | n));
    precise float16_t t = added - uint16BitsToFloat16(uint16_t(e));
    const float16_t r = uint16BitsToFloat16(uint16_t(uint(float16BitsToUint16(t)) & 0xFF80u));
    return F8OF(clamp(r, float16_t(-448.0), float16_t(448.0)));
}
#endif
#if ENC0_PAIRS
uint ditherPair(vec2 v, uint n)
{
    const bvec2 bad = bvec2(isinf(v.x) || isnan(v.x), isinf(v.y) || isnan(v.y));
    const f16vec2 h = f16vec2(bad.x ? 0.0 : min(v.x, 1024.0), bad.y ? 0.0 : min(v.y, 1024.0));
    const u16vec2 e = float16BitsToUint16(h) & u16vec2(0xFC00u);
    precise const f16vec2 added = h + uint16BitsToFloat16(e | u16vec2(uint16_t(n)));
    precise const f16vec2 t = added - uint16BitsToFloat16(e);
    return e4m3RoundHalf2(uint16BitsToFloat16(float16BitsToUint16(t) & u16vec2(0xFF80u)));
}
#define ENC0_OUT uint fe[16]
#else
#define ENC0_OUT F8T fe[32]
#endif
#ifdef D4R_HLSL
#define MV16(v) (v)
#else
// NVIDIA's kernel rounds the three motion images to binary16 itself, to nearest even; an image store of an f32 value cuts
// it off on AMD. In integers: RADV folds a conversion there and back away (round_half.glsl).
float mv16(float v)
{
    const uint bits = floatBitsToUint(v), magnitude = bits & 0x7FFFFFFFu;
    if (magnitude < 0x38800000u) return roundEven(v * 16777216.0) * (1.0 / 16777216.0);
    if (magnitude >= 0x477FF000u) return magnitude > 0x7F800000u ? v : uintBitsToFloat((bits & 0x80000000u) | 0x7F800000u);
    return uintBitsToFloat((bits + 4095u + ((bits >> 13) & 1u)) & 0xFFFFE000u);
}
#define MV16(v) vec2(mv16((v).x), mv16((v).y))
#endif
// The 32 dithered FP8 feature slots of block pixel pi (16 per plane) and the motion candidates of the pixel.
void gatherFeatures(uint pi, ivec2 block, float e1, float e2, bool fusedFourth, out ENC0_OUT)
{
    const uint px = pi & 7u, py = pi >> 3;
    const ivec2 raw = block + ivec2(px, py), a = abs(raw);
    const ivec2 m = ivec2(a.x < EP.size.x ? a.x : 2 * EP.size.x - a.x - 2, a.y < EP.size.y ? a.y : 2 * EP.size.y - a.y - 2);
    const bool outside = raw.x < 0 || raw.y < 0 || a.x >= EP.size.x || a.y >= EP.size.y;
    const vec2 centre = vec2(m) + 0.5, f = centre - EP.jitter, inv = 1.0 / vec2(EP.size);
    vec2 mvA, mvB, mvC;
#if ENC0_DISPLAY_MV
    const bool displayMv = EP.displayMv != 0u;
    if (displayMv)
    {
        // one vector per pixel, no depth: the display-resolution texel the pixel's unjittered centre falls in
        const ivec2 t = ivec2(floor(f * EP.mvPix));
        mvA = EP.mvScale * (EP.mvOffs + texelFetch(motionTex, clamp(t, ivec2(0), EP.mvMax), 0).xy);
        mvB = mvA; mvC = mvA;
    }
    else
#else
    const bool displayMv = false;
#endif
    {
        // the neighbours with the smallest and the largest depth
        ivec2 lo = m, hi = m;
        float dlo = texelFetch(depthTex, texel(m), 0).r, dhi = dlo;
#ifdef D4R_HLSL
        const ivec2 offs[8] = {ivec2(-1, -1), ivec2(0, -1), ivec2(1, -1), ivec2(-1, 0), ivec2(1, 0), ivec2(-1, 1), ivec2(0, 1), ivec2(1, 1)};
#else
        const ivec2 offs[8] = ivec2[8](ivec2(-1, -1), ivec2(0, -1), ivec2(1, -1), ivec2(-1, 0), ivec2(1, 0), ivec2(-1, 1), ivec2(0, 1), ivec2(1, 1));
#endif
        for (int k = 0; k < 8; ++k)
        {
            const float d = texelFetch(depthTex, texel(m + offs[k]), 0).r;
            if (d < dlo) { dlo = d; lo = m + offs[k]; }
            if (d > dhi) { dhi = d; hi = m + offs[k]; }
        }
        // A: the nearest surface's motion (the largest depth when the flag is set, NGX's P216 byte; the ZLUDA capture
        // of the moving-box scene, flags 0x4b, matches this on every pixel and the opposite roles on 99.7%)
        mvA = motion(EP.depthFlag != 0u ? hi : lo); mvB = motion(EP.depthFlag != 0u ? lo : hi); mvC = motion(m);
    }
    if (!outside)
    {
        imageStore(mvAOut, m, vec4(MV16(mvA), 0.0, 0.0)); imageStore(mvBOut, m, vec4(MV16(mvB), 0.0, 0.0)); imageStore(mvCOut, m, vec4(MV16(mvC), 0.0, 0.0));
    }
    const vec3 own = texelFetch(colorTex, texel(m), 0).rgb;
    // how much the motion changed since the previous frame
    vec2 prevPixel = clamp(((f + EP.prevJitter) + mvA * EP.hi2rnd) * vec2(EP.renderInvX, EP.renderInvY), vec2(0.0), vec2(EP.size) * vec2(EP.renderInvX, EP.renderInvY));
    if (any(notEqual(textureSize(prevMvTex, 0), EP.size)))
        prevPixel = clamp(prevPixel, 0.5 * vec2(EP.renderInvX, EP.renderInvY),
                          (vec2(EP.size) - 0.5) * vec2(EP.renderInvX, EP.renderInvY));
    const vec2 prev = textureLod(prevMvTex, prevPixel, 0.0).xy;
    const vec2 dm = (EP.changeScale * 540.0 / float(EP.size.y)) * (mvA * EP.hi2rnd - EP.hi2rnd * prev);
    const float d2 = fma(dm.x, dm.x, dm.y * dm.y);
    const float change = EP.changeGain * (log2(d2 > 0.0 ? sqrt(d2) + 1.0 : 1.0) * 0.6931472);
    // the previous result along the candidates
    precise vec2 q[4];
    if (displayMv)
    {
        // the display-resolution kernel fuses the product into the one vector (rrlite_enc0_4x4_mvhi_*)
        q[0] = fma(f, EP.rnd2hi, mvA); q[1] = q[0]; q[2] = q[0];
    }
    else
    {
        q[0] = mvA + f * EP.rnd2hi; q[1] = mvC + f * EP.rnd2hi; q[2] = mvB + f * EP.rnd2hi;
    }
    // The captured PTX fuses the first pixel's fourth coordinate, but reuses a rounded
    // centre*scale product for the second pixel. A single FMA for both changes FP8 dither.
    q[3] = fusedFourth ? fma(centre, EP.rnd2hi, mvC) : centre * EP.rnd2hi + mvC;
    vec3 h[4];
    for (int k = 0; k < 4; ++k)
    {
#if ENC0_DEDUP
        // the same position as an earlier candidate (a NaN is never equal, and +0 and -0 sample the same texels)
        if (k > 0 && all(equal(q[k], q[0]))) { h[k] = h[0]; continue; }
        if (k > 1 && all(equal(q[k], q[1]))) { h[k] = h[1]; continue; }
#endif
        precise vec3 s = own;
        if (!(q[k].x < 0.0 || q[k].y < 0.0 || q[k].x > EP.hiSize.x || q[k].y > EP.hiSize.y || EP.reset != 0u))
#if LDR
            s = textureLod(halfTex, q[k] * vec2(EP.halfInvX, EP.halfInvY), 0.0).rgb;
#else
        {
#if ENC0_FAST
            vec3 packedHistory = textureLod(halfTex, q[k] * vec2(EP.halfInvX, EP.halfInvY), 0.0).rgb * (2.45 * L10 / 0.36);
            vec3 linear = exp2(clamp(packedHistory, (1e-4 * L10 / 0.36), (3.0 * L10 / 0.36))) - 1.0;
            s = linear * (1.0 / (100.0 * e2));
#else
            precise vec3 packedHistory = textureLod(halfTex, q[k] * vec2(EP.halfInvX, EP.halfInvY), 0.0).rgb * 2.45;
            precise vec3 scaled = clamp(packedHistory, 1e-4, 3.0) * (1.0 / 0.36);
            precise vec3 exponent = scaled * L10;
            precise vec3 linear = (exp2(exponent) - 1.0) * (1.0 / 100.0);
            s = linear * (1.0 / e2);
#endif
        }
#endif
#if ENC0_FAST && !LDR
        h[k] = compressScaled(s, e1);
#else
        h[k] = compress(e1 * s);
#endif
    }
    vec4 feat = vec4(0.0);
    float mf = 0.0;
    if (EP.reset == 0u)
    {
        mf = change;
        if (!(q[0].x < 0.0 || q[0].y < 0.0 || q[0].x > EP.hiSize.x || q[0].y > EP.hiSize.y))
        {
            precise vec2 normalized = fma(q[0], 1.0 / EP.hiSize, EP.prevJitter * inv);
            precise vec2 texels = normalized * vec2(EP.size);
            if (any(notEqual(textureSize(featTex, 0), EP.size)))
                texels = clamp(texels, vec2(0.5), vec2(EP.size) - 0.5);
            precise vec2 uv = texels * vec2(EP.renderInvX, EP.renderInvY);
            feat = textureLod(featTex, uv, 0.0);
        }
    }
    const vec3 c = e1 * own;
    const vec3 col = vec3(colour1(c.r), colour1(c.g), colour1(c.b));
#ifndef ENC0_NOISE
#define ENC0_NOISE(i) uint(noise.n[i])
#endif
    const uint n = ENC0_NOISE((EP.frame << 8) | uint((a.y & 15) << 4) | uint(a.x & 15)) >> 9;
    // 32 slots: 16 per plane
#if !ENC0_PAIRS
    float v[32];
#endif
#if ENC0_PAIRS
    // the slot pairs in packed binary16; the pairs (10, 11), (14, 15), ..., (30, 31) are always zero: a zero slot's dither
    // adds n < 128 to the subnormal range and the mask clears it again
    fe[0] = ditherPair(vec2(col.r, col.g), n); fe[1] = ditherPair(feat.xy, n); fe[2] = ditherPair(vec2(col.b, h[0].r), n); fe[3] = ditherPair(feat.zw, n);
    fe[4] = ditherPair(vec2(h[0].g, h[0].b), n); fe[5] = 0u; fe[6] = ditherPair(vec2(h[1].r, h[1].g), n); fe[7] = 0u;
    fe[8] = ditherPair(vec2(h[1].b, h[2].r), n); fe[9] = 0u; fe[10] = ditherPair(vec2(h[2].g, h[2].b), n); fe[11] = 0u;
    fe[12] = ditherPair(vec2(h[3].r, h[3].g), n); fe[13] = 0u; fe[14] = ditherPair(vec2(h[3].b, mf), n); fe[15] = 0u;
#else
    for (int k = 0; k < 32; ++k) v[k] = 0.0;
    v[0] = col.r; v[1] = col.g; v[2] = feat.x; v[3] = feat.y; v[4] = col.b; v[5] = h[0].r; v[6] = feat.z; v[7] = feat.w;
    v[8] = h[0].g; v[9] = h[0].b; v[12] = h[1].r; v[13] = h[1].g;
    v[16] = h[1].b; v[17] = h[2].r; v[20] = h[2].g; v[21] = h[2].b; v[24] = h[3].r; v[25] = h[3].g; v[28] = h[3].b; v[29] = mf;
    // Slots (10,11), (14,15), ..., (30,31) are always zero: dither(0.0, n) always yields 0.0 (exact).
    for (uint k = 0u; k < 32u; ++k) fe[k] = (k >= 10u && (k & 2u) != 0u) ? F8T(0.0) : dither(v[k], n);
#endif
}
