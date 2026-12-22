// Preset F on RDNA4: what NVIDIA's encoder 0 kernel does around its network block, written for the block's 64-lane wave
// (gen_rr2_enc0.py --merged): the feature gather in front of it and the guide tail behind it, a pixel a lane. The
// translated gather is a pass of its own on 32-lane waves and hands each window's features over in the arena (3.4 KB a
// window, 200 MB a frame at 2560x1440); here they stay in the wave's shared memory. The same formulas, not the same
// roundings: f32 where the kernel has binary16, transcendentals folded. rr2_gather10.glsl is RDNA2's version.
// The bindings (T<argument> textures, S<argument> images, param, xb104, GX256_32) are ptx2rr.py's for the kernel's arguments.
#define GP32(o) param.w[(o) >> 2]
#define GPF(o) uintBitsToFloat(param.w[(o) >> 2])
#define GP2F(o) vec2(GPF(o), GPF((o) + 4u))
#define GP8(o) ((param.w[(o) >> 2] >> (((o) & 3u) * 8u)) & 0xffu)
#define GSET(o) ((param.w[(o) >> 2] | param.w[((o) >> 2) + 1u]) != 0u)
#define GORG(o) ivec2(GP32(o), GP32((o) + 4u))
const float G_INF = uintBitsToFloat(0x7f800000u), G_TINY = 1e-20;
const float G_LOG = uintBitsToFloat(0x3E9A209Bu) * uintBitsToFloat(0x3EB851ECu);   // log10(2) * 0.36
float g_fin(float v) { return abs(v) <= G_INF ? v : 0.0; }
// The features go to FP8 with this pixel's noise n = 1 .. 128 in place of rounding: the last place kept plus n / 128 of it,
// cut off. As an addition of n - 63.5 to the f32's bits in front of the rounding conversion: half a step more than n - 64,
// because the kernel adds n to a binary16, which is itself rounded. A zero must not reach it:
// G_TINY is added to the values that can be one, in an operation they need anyway where there is one.
uint g_nz;
float g_d(float v) { return uintBitsToFloat(floatBitsToUint(v) + g_nz); }
uint g_pair(float a, float b) { fe4m3vec2 t_; saturatedConvertEXT(t_, vec2(g_d(a), g_d(b))); return uint(pack16(floate4m3BitsToUintEXT(t_))); }
uint g_word(float a, float b, float c, float d) { return g_pair(a, b) | (g_pair(c, d) << 16u); }
// 0.36 log10(1 + 100 c), and its signed form
spirv_instruction(set = "GLSL.std.450", id = 80) vec3 pmaxf3(vec3 a, vec3 b);
vec3 g_enc(vec3 c, float s) { return fma(log2(pmaxf3(fma(c, vec3(100.0), vec3(1.0)), vec3(uintBitsToFloat(0x38D1B717u)))), vec3(G_LOG * s), vec3(G_TINY)); }
float g_slog(float c) { const float l = log2(fma(abs(c), 100.0, 1.0)) * G_LOG; return pmaxf(pminf(c >= 0.0 ? l : -l, 8.0), -8.0) + G_TINY; }
// the previous output, stored as that logarithm / 0.41 ..., with this frame's exposure in place of the previous one's
vec3 g_hist(vec3 s, float ratio, float k)
{
    const float up = uintBitsToFloat(0x401CCCCDu), to2 = 3.3219280948873623 / uintBitsToFloat(0x3EB851ECu);
    const vec3 e = exp2(clamp(s * (up * to2), vec3(1e-4 * to2), vec3(3.0 * to2)));
    return fma(log2(fma(e, vec3(ratio), vec3(1.0 - ratio))), vec3(G_LOG * k), vec3(G_TINY));
}
vec3 g_color;    // the exposed colour, for the tail
ivec2 g_pixel;   // the lane's pixel in the padded picture, not mirrored

void rr2_gather(uvec2 window)
{
    const uint l = gl_SubgroupInvocationID;
    const ivec2 W = GORG(136u), R = GORG(128u), lim = GORG(468u);
    // the pixel, mirrored into the padded picture and then into the real one
    g_pixel = ivec2(window * 8u) - ivec2(param.w[20] & 0xffffu, param.w[20] >> 16) + ivec2(l & 7u, l >> 3u);
    ivec2 q = abs(g_pixel);
    q = abs(min(min(2 * W - 2 - q, q), W - 1));
    const ivec2 p = min(q, 2 * R - 2 - q);     // (q < R: q <= 2 R - 2 - q)
    const ivec2 pl = min(p, lim);
    const vec2 pc = vec2(p) + 0.5;
    g_nz = ((uint(xb104.h[(GP32(1032u) << 8) | uint((q.y & 15) << 4) | uint(q.x & 15)]) >> 9) << 13) + (0x3000u - 0x80000u);
    const float ex = uintBitsToFloat(GX256_32(0u)), exPrev = uintBitsToFloat(GX256_32(4u));

    // nearest and farthest depth of 3 x 3
    const bool lin = GP8(1028u) == 0u, inv = GP8(568u) != 0u;
    const float sgn = !lin && inv ? -1.0 : 1.0;
#define GKEY(v) (lin ? abs(v) : (v) * sgn)
    const ivec2 od = GORG(560u), lo = od + max(pl - 1, ivec2(0)), mi = od + pl, hi = od + min(pl + 1, lim);
    const float dc = texelFetch(T552, mi, 0).x;
    float dn = GKEY(dc), df = dn;
    ivec2 qn = mi, qf = mi;
#define GSTEP(X, Y) { const float k_ = GKEY(texelFetch(T552, ivec2(X, Y), 0).x); if (k_ < dn) qn = ivec2(X, Y); if (k_ > df) qf = ivec2(X, Y); dn = min(dn, k_); df = max(df, k_); }
    GSTEP(lo.x, lo.y) GSTEP(mi.x, lo.y) GSTEP(hi.x, lo.y) GSTEP(lo.x, mi.y) GSTEP(hi.x, mi.y) GSTEP(lo.x, hi.y) GSTEP(mi.x, hi.y) GSTEP(hi.x, hi.y)
    const vec2 ms = GP2F(448u), mb = GP2F(456u) * ms;
    const ivec2 om = GORG(200u), mp = om + pl;
#define GMV(t, at) fma(texelFetch(t, at, 0).xy, ms, mb)
    const vec2 mA = GMV(T192, qn + (om - od)), mB = GMV(T192, qf + (om - od)), mC = GMV(T192, mp);

    // normals, roughness
    vec4 nr = texelFetch(T224, GORG(232u) + pl, 0);
    if (GP8(464u) != 0u) nr.xyz = fma(nr.xyz, vec3(2.0), vec3(-1.0));
    if (GP8(466u) == 0u) nr.w = texelFetch(T240, GORG(248u) + pl, 0).x;

    // the reflection's motion: given, or from the hit distance
    vec2 mS = mC;
    [[branch]] if (GP8(569u) != 0u) {
        [[branch]] if (GSET(208u)) mS = GMV(T208, mp);
        else [[branch]] if (GSET(272u)) {
            const float hd = texelFetch(T272, GORG(280u) + pl, 0).x;
            const vec2 c = vec2(mi) + 0.5;
            float z = dc; bool ok = true;
            if (lin) { ok = abs(dc) < G_INF; const float a = fma(dc, GPF(748u), GPF(764u)); z = GPF(768u) < 1.0 ? a / (dc * GPF(752u)) : a; }
            ok = ok && z != (inv ? 0.0 : 1.0);
            [[branch]] if (ok) {
                float h = pminf(hd, 1e7); if (h <= 0.0) h = 1e7;
                const float w = GPF(960u) + fma(z, GPF(944u), fma(c.x, GPF(912u), c.y * GPF(928u)));
                if (w > 0.0) {
                    vec3 x = vec3(GPF(948u) + fma(z, GPF(932u), fma(c.x, GPF(900u), c.y * GPF(916u))), GPF(952u) + fma(z, GPF(936u), fma(c.x, GPF(904u), c.y * GPF(920u))), GPF(956u) + fma(z, GPF(940u), fma(c.x, GPF(908u), c.y * GPF(924u))));
                    x = x * (1.0 / w);
                    vec3 v = x - vec3(GPF(632u), GPF(636u), GPF(640u)); v = v * (1.0 / (length(v) + 1e-10));
                    // the mirrored ray's point seen from the camera: v by the ray's length beyond the surface (rr2_gather10.glsl)
                    const vec3 y = x + v * h;
                    const float yw = GPF(1024u) + dot(y, vec3(GPF(976u), GPF(992u), GPF(1008u)));
                    if (yw > 0.0) {
                        const vec2 t = (vec2(GPF(1012u) + dot(y, vec3(GPF(964u), GPF(980u), GPF(996u))), GPF(1016u) + dot(y, vec3(GPF(968u), GPF(984u), GPF(1000u)))) / yw - c) * GP2F(416u);
                        if (all(lessThan(abs(t), vec2(G_INF)))) mS = t;
                    }
                }
            }
        }
    }
    imageStore(S368, mp, vec4(mA, mS)); imageStore(S376, mp, vec4(mB, 0, 0)); imageStore(S384, mp, vec4(mC, 0, 0));

    float occ = 1.0;
    [[branch]] if (GP8(571u) != 0u) occ += texelFetch(T336, GORG(344u) + pl, 0).x;
    vec2 jp = GP2F(400u), jq = GP2F(392u);
    [[branch]] if (GP8(1036u) == 0u) { jp = texelFetch(T1040, p, 0).xy; jq = texelFetch(T1056, p, 0).xy; imageStore(S1064, p, vec4(jp, 0, 0)); }
    // how far this frame's motion is from the previous one's, both hypotheses
    const vec2 dim = GP2F(408u), idim = GP2F(424u), md = dim * (GPF(1072u) * GPF(572u)), at = (pc - jp + jq) * idim, st = dim * idim;
    const vec2 ta = (mA - textureLod(T264, fma(mA, st, at), 0.0).xy) * md, tb = (mS - textureLod(T264, fma(mS, st, at), 0.0).zw) * md;
    const vec2 err = sqrt(vec2(dot(ta, ta), dot(tb, tb))) + occ;

    // colour and albedos
    const ivec2 cq = GORG(152u) + pl;
    vec3 col = ex * texelFetch(T144, cq, 0).rgb;
    col = vec3(pminf(g_fin(col.x), 65504.0), pminf(g_fin(col.y), 65504.0), pminf(g_fin(col.z), 65504.0));
    g_color = col;
    vec3 al = texelFetch(T160, GORG(168u) + pl, 0).rgb, sp = texelFetch(T176, GORG(184u) + pl, 0).rgb;
    float x288 = G_TINY, x320 = G_TINY, x304 = G_TINY, x352 = GPF(592u);
    [[branch]] if (GSET(288u)) x288 = g_slog(g_fin(ex * texelFetch(T288, cq, 0).x));
    [[branch]] if (GSET(320u)) x320 = g_slog(g_fin(dot(col - ex * texelFetch(T320, cq, 0).rgb, vec3(0.25, 0.5, 0.25))));
    [[branch]] if (GSET(304u)) x304 = g_slog(g_fin(ex * texelFetch(T304, cq, 0).x));
    [[branch]] if (GSET(352u)) x352 = pmaxf(pminf(g_fin(fma(texelFetch(T352, GORG(360u) + pl, 0).x, GPF(588u), x352)), 8.0), -8.0);
    x352 += G_TINY;

    // history at four motions, one of them from the quarter picture too; this frame's colour where there is none
    const float hk = GPF(580u);
    const vec3 lc = g_enc(col, 1.0), hc = fma(lc, vec3(hk), vec3(G_TINY));
    const vec2 sz = vec2(GORG(488u)), is = GP2F(504u), hs = 0.5 * sz, ihs = 2.0 / sz;
    const bool reset = GP8(465u) != 0u;
    const vec2 g = (pc - GP2F(400u)) * GP2F(416u);
#define GOUT(h) (reset || max(abs(fma(h.x, ihs.x, -1.0)), abs(fma(h.y, ihs.y, -1.0))) > 1.0)
    const vec2 hA = mA + g, hB = mB + g, hC = mC + g, hS = mS + g;
    const bool oA = GOUT(hA), oB = GOUT(hB), oC = GOUT(hC), oS = GOUT(hS);
    const float ratio = ex / exPrev;
    vec3 h0 = g_hist(textureLod(T536, hA * is, 0.0).rgb, ratio, hk), h1 = g_hist(textureLod(T536, hC * is, 0.0).rgb, ratio, hk);
    vec3 h2 = g_hist(textureLod(T544, hC * (is * vec2(GORG(496u)) * GP2F(512u)), 0.0).rgb, ratio, hk);
    vec3 h3 = g_hist(textureLod(T536, hB * is, 0.0).rgb, ratio, hk), h4 = g_hist(textureLod(T536, hS * is, 0.0).rgb, ratio, hk);
    // the network's own recurrent features
    const vec2 rs = GP2F(432u), ro = GP2F(440u);
    vec4 fA = fma(textureLod(T528, fma(hA, rs, ro), 0.0), vec4(GPF(584u)), vec4(G_TINY)), fS = fma(textureLod(T528, fma(hS, rs, ro), 0.0), vec4(GPF(584u)), vec4(G_TINY));
    if (oA) { h0 = hc; fA = vec4(G_TINY); }
    if (oC) { h1 = hc; h2 = hc; }
    if (oB) h3 = hc;
    if (oS) { h4 = hc; fS = vec4(G_TINY); }
    if ((al.z + sp.z) + ((al.x + sp.x) + (al.y + sp.y)) == 0.0) nr = vec4(0);
    vec2 e = vec2(G_TINY);
    if (!reset) { const vec2 t = (GPF(576u) * uintBitsToFloat(0x3F317218u)) * log2(err); e = vec2(pminf(t.x, 1000.0), pminf(t.y, 1000.0)) + G_TINY; }

    nr = vec4(pminf(nr.x, 2.0), pminf(nr.y, 2.0), pminf(nr.z, 2.0), pminf(nr.w, 2.0)) + G_TINY;
    al = vec3(pminf(al.x, 2.0), pminf(al.y, 2.0), pminf(al.z, 2.0)) + G_TINY; sp = vec3(pminf(sp.x, 2.0), pminf(sp.y, 2.0), pminf(sp.z, 2.0)) + G_TINY;
    // the features of token slot rr2_uninter(l), 12 words (D4R_RR2_XF12: the slots whose weights are all zero left out)
    const uint r = 12u * ((l & ~31u) | (((l & 15u) >> 1u) << 2u) | (l & 1u) | (((l >> 4u) & 1u) << 1u));
    XF[r] = g_word(lc.x, lc.y, al.y, al.z);
    XF[r + 1u] = g_word(lc.z, h0.x, sp.x, sp.y);
    XF[r + 2u] = g_word(h0.y, h0.z, sp.z, nr.x);
    XF[r + 3u] = g_word(h1.x, h1.y, nr.y, nr.z);
    XF[r + 4u] = g_word(h1.z, h2.x, nr.w, e.x);
    XF[r + 5u] = g_word(h2.y, h2.z, fA.x, fA.y);
    XF[r + 6u] = g_word(h3.x, h3.y, fA.z, fA.w);
    XF[r + 7u] = g_word(h3.z, al.x, x320, x288);
    XF[r + 8u] = g_word(x304, x352, fS.y, fS.z);
    XF[r + 9u] = g_word(uintBitsToFloat(GX256_32(12u)) + G_TINY, h4.x, fS.w, G_TINY);
    XF[r + 10u] = g_pair(h4.y, h4.z);
    XF[r + 11u] = g_pair(e.y, fS.x);
}

// The guide: the exposed colour under the guide head's sigmoid, for each pixel and as the mean of 2 x 2 (post's inputs)
// (packHalf2x16 rounds toward zero here; the history sums that up)
void rr2_guide()
{
    const uint l = gl_SubgroupInvocationID;
    const uvec2 W = uvec2(GP32(0u), GP32(4u)), p = uvec2(g_pixel);
    const float scale = float(H(PARAM16(92u)));
    const vec3 s = vec3(HD[4u * l], HD[4u * l + 1u], HD[4u * l + 2u]);
    const vec3 v = min(g_color * scale / (exp2(s * uintBitsToFloat(0xBFB8AA3Bu)) + 1.0), vec3(65504.0));
    if (all(lessThan(p, W))) {
        const uint o = GP32(64u) / 4u + 2u * (W.x * p.y + p.x);
        arena.w[o] = packFloat2x16(f16vec2(v.xy)); arena.w[o + 1u] = packFloat2x16(f16vec2(v.z, 0.0));
    }
    vec3 m = v + subgroupShuffleXor(v, 1u);
    m = (m + subgroupShuffleXor(m, 8u)) * 0.25;
    if ((l & 9u) == 0u && all(lessThan(p, W))) {
        const uint o = GP32(72u) / 4u + 2u * ((W.x >> 1u) * (p.y >> 1u) + (p.x >> 1u));
        arena.w[o] = packFloat2x16(f16vec2(m.xy)); arena.w[o + 1u] = packFloat2x16(f16vec2(m.z, 0.0));
    }
}
