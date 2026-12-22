// Presets M and L on RDNA4: the input stage's per-pixel features (enc0_features.glsl) for a 64-lane wave, a pixel a
// lane, in operations a wave64 issues in one cycle. The same formulas, not the same roundings: f32 where NVIDIA has
// binary16, constants and transcendentals folded, the dither as one integer addition. front_m64.comp and
// layer_m64.comp (M_FAST, KIND 3) include it; EP is their parameter block.
#ifndef LDR
#define LDR 0
#endif
spirv_instruction(set = "GLSL.std.450", id = 79) float nminf(float a, float b);
spirv_instruction(set = "GLSL.std.450", id = 80) vec3 nmaxf(vec3 a, vec3 b);
const float G_TINY = 1e-20, G_LOG = 0.30103 * 0.36, G_UP = 2.45, G_TO2 = 3.3219281 / 0.36;
// A value goes to FP8 with the pixel's noise n = 0 .. 127 in place of rounding: the last place kept plus n / 128 of it,
// cut off. Here an addition to the f32's bits in front of the rounding conversion: n / 128 of an FP8 place, less the
// half that the conversion rounds by, plus half a binary16 place for the rounding to that and a whole one because
// NVIDIA's sum loses its last bit upwards at 127 / 128: the same codes for every binary16 value and n. (Without that
// place the features are 1 / 128 of a step low on average, which preset L's history sums up.) A zero must not reach it,
// so G_TINY is added to whatever can be one, in an operation that is there anyway where possible.
uint g_nz;
float g_d(float v) { return uintBitsToFloat(floatBitsToUint(v) + g_nz); }
uint g_pair(float a, float b) { fe4m3vec2 t_; saturatedConvertEXT(t_, vec2(g_d(a), g_d(b))); return uint(pack16(floate4m3BitsToUintEXT(t_))); }
uint g_word(float a, float b, float c, float d) { return g_pair(a, b) | (g_pair(c, d) << 16u); }
float g_fin(float v) { return abs(v) < uintBitsToFloat(0x7f800000u) ? nminf(v, 32752.0) : 0.0; }
#if LDR
vec3 g_enc(vec3 c) { return c + G_TINY; }
vec3 g_hist(vec3 s, float r) { return s + G_TINY; }
#else
vec3 g_enc(vec3 c) { return fma(log2(nmaxf(fma(c, vec3(100.0), vec3(1.0)), vec3(1e-4))), vec3(G_LOG), vec3(G_TINY)); }
// the previous result, kept as that logarithm / 2.45, with this frame's exposure in place of the previous one's
vec3 g_hist(vec3 s, float r) { return fma(log2(fma(exp2(s * (G_UP * G_TO2)), vec3(r), vec3(1.0 - r))), vec3(G_LOG), vec3(G_TINY)); }
#endif

// the features of the pixel raw (mirrored into the picture), four a word, without the slots that are always zero:
// slots 0-3, 4-7, 8 9 12 13, 16 17 20 21, 24 25 28 29. Writes the pixel's three motion candidates as well.
void gather64(ivec2 raw, out uint o[5])
{
    const ivec2 a = abs(raw), last = EP.size - 1, m = min(a, 2 * last - a);
    const float e1 = EP.expo == 0.0 ? 1.0 : EP.expo, e2 = EP.expoPrev == 0.0 ? 1.0 : EP.expoPrev;
    const vec2 centre = vec2(m) + 0.5, f = centre - EP.jitter, size = vec2(EP.size), renderInv = vec2(EP.renderInvX, EP.renderInvY);
    g_nz = ((uint(noise.n[(EP.frame << 8) | uint((a.y & 15) << 4) | uint(a.x & 15)]) >> 9) << 13) + (0x3000u - 0x80000u);
    const vec2 mb = EP.mvScale * EP.mvOffs;
#define GMV(at) fma(texelFetch(motionTex, at, 0).xy, EP.mvScale, mb)
    vec2 mvA, mvB, mvC;
#if ENC0_DISPLAY_MV
    [[branch]] if (EP.displayMv != 0u) { mvA = GMV(clamp(ivec2(floor(f * EP.mvPix)), ivec2(0), EP.mvMax)); mvB = mvA; mvC = mvA; }
    else
#endif
    {
        // the motion of the pixels with the smallest and the largest depth of 3 x 3, and the pixel's own
        const ivec2 lo = max(m - 1, ivec2(0)), hi = min(m + 1, last);
        const float dc = texelFetch(depthTex, m, 0).x;
        float dn = dc, df = dc;
        ivec2 qn = m, qf = m;
#define GSTEP(X, Y) { const float k_ = texelFetch(depthTex, ivec2(X, Y), 0).x; if (k_ < dn) qn = ivec2(X, Y); if (k_ > df) qf = ivec2(X, Y); dn = min(dn, k_); df = max(df, k_); }
        GSTEP(lo.x, lo.y) GSTEP(m.x, lo.y) GSTEP(hi.x, lo.y) GSTEP(lo.x, m.y) GSTEP(hi.x, m.y) GSTEP(lo.x, hi.y) GSTEP(m.x, hi.y) GSTEP(hi.x, hi.y)
        const bool flag = EP.depthFlag != 0u;
        mvA = GMV(flag ? qf : qn); mvB = GMV(flag ? qn : qf); mvC = GMV(m);
    }
    imageStore(mvAOut, m, vec4(mvA, 0.0, 0.0)); imageStore(mvBOut, m, vec4(mvB, 0.0, 0.0)); imageStore(mvCOut, m, vec4(mvC, 0.0, 0.0));
    // how much the motion changed since the previous frame
    const vec2 at = clamp(fma(mvA, EP.hi2rnd, f + EP.prevJitter) * renderInv, 0.5 * renderInv, (size - 0.5) * renderInv);
    const vec2 dm = (mvA - textureLod(prevMvTex, at, 0.0).xy) * (EP.hi2rnd * (EP.changeScale * 540.0 / size.y));
    const bool reset = EP.reset != 0u;
    const float mf = reset ? G_TINY : nminf(log2(sqrt(dot(dm, dm)) + 1.0) * (EP.changeGain * 0.6931472), 1000.0) + G_TINY;
    // this frame's colour, and the previous result along the candidates
    const vec3 own = e1 * texelFetch(colorTex, m, 0).rgb, c = g_enc(vec3(g_fin(own.x), g_fin(own.y), g_fin(own.z)));
    const vec2 base = f * EP.rnd2hi, ih = 2.0 / EP.hiSize, hinv = vec2(EP.halfInvX, EP.halfInvY);
    const vec2 qA = mvA + base, qC = mvC + base, qB = mvB + base, qD = fma(centre, EP.rnd2hi, mvC);
#define GOUT(q) (reset || max(abs(fma(q.x, ih.x, -1.0)), abs(fma(q.y, ih.y, -1.0))) > 1.0)
    const bool oA = GOUT(qA), oC = GOUT(qC), oB = GOUT(qB), oD = GOUT(qD);
    const float r = e1 / e2;
#define GHIST(q) g_hist(textureLod(halfTex, q * hinv, 0.0).rgb, r)
    vec3 h0 = GHIST(qA), h1 = GHIST(qC), h2 = GHIST(qB), h3 = GHIST(qD);
    vec4 ft = textureLod(featTex, clamp(fma(qA, size / EP.hiSize, EP.prevJitter) * renderInv, 0.5 * renderInv, (size - 0.5) * renderInv), 0.0) + G_TINY;
    if (oA) { h0 = c; ft = vec4(G_TINY); }
    if (oC) h1 = c;
    if (oB) h2 = c;
    if (oD) h3 = c;
    o[0] = g_word(c.r, c.g, ft.x, ft.y);
    o[1] = g_word(c.b, h0.r, ft.z, ft.w);
    o[2] = g_word(h0.g, h0.b, h1.r, h1.g);
    o[3] = g_word(h1.b, h2.r, h2.g, h2.b);
    o[4] = g_word(h3.r, h3.g, h3.b, mf);
}
