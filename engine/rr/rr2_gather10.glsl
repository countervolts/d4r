// Preset F on RDNA2, D4R_RR_G10_LEAN=1: encoder 0's feature gather, written for this shader (gen_rr2_enc0.py --gather puts it in
// front of the block). It runs in the first two of the block's four waves, a pixel a lane, and leaves the window's record
// in shared memory (GREC, rr2_q8.comp RR2_GATHER_SHARED), where the split build's gather pass writes it to the arena and the
// block reads it back (36 MB a frame at 960x540). It computes what NVIDIA's kernel does, but not in its exact roundings.
// The bindings (T<argument> textures, S<argument> images, param, xb104, GX256_32) are ptx2rr.py's for the kernel's arguments.
//  - GREC[14 slot + i]: the features of token slot `slot` as FP8 codes, 26 of them in 14 words (rr2_q8.comp RR2_XF14)
//  - GREC[896 + 6 lane + 3 half + c]: the exposed colour of the lane's two pixels as binary16, for the guide tail
#define GP32(o) param.w[(o) >> 2]
#define GPF(o) uintBitsToFloat(param.w[(o) >> 2])
#define GP8(o) ((param.w[(o) >> 2] >> (((o) & 3u) * 8u)) & 0xffu)
#define GSET(o) ((param.w[(o) >> 2] | param.w[((o) >> 2) + 1u]) != 0u)
ivec2 g_p, g_lim;
ivec2 g_at(uint o) { return ivec2(GP32(o), GP32(o + 4u)) + min(g_p, g_lim); }
ivec2 g_atq(uint o, ivec2 q) { return ivec2(GP32(o), GP32(o + 4u)) + clamp(q, ivec2(0), g_lim); }
float g_fin(float v) { return abs(v) <= uintBitsToFloat(0x7f800000u) ? v : 0.0; }
const float GK10 = uintBitsToFloat(0x3E9A209Bu), GK36 = uintBitsToFloat(0x3EB851ECu), GLO = uintBitsToFloat(0x38D1B717u);
float g_enc(float c) { float a = fma(c, 100.0, 1.0); a = pmaxf(a, GLO); float l = log2(a); l = l * GK10; l = l * GK36; return l; }
float g_slog(float c) { float l = log2(fma(abs(c), 100.0, 1.0)); l = l * GK10; l = l * (c >= 0.0 ? GK36 : -GK36); return pmaxf(pminf(g_fin(l), 8.0), -8.0); }
vec3 g_dec(vec3 t, float inv)   // the pooled history's curve back to linear
{
    vec3 v = t * uintBitsToFloat(0x401CCCCDu); v = clamp(v, vec3(GLO), vec3(3.0));
    v = v * (1.0 / GK36); v = exp2(log2(10.0) * v); v = v + -1.0; v = v * (1.0 / 100.0); v = v * inv; return v;
}
vec2 g_mv(ivec2 q) { vec2 t = texelFetch(T192, g_atq(200u, q), 0).xy; t = t + vec2(GPF(456u), GPF(460u)); t = t * vec2(GPF(448u), GPF(452u)); return t; }
uint g_noise;
uint g_pk(vec2 v) { return uint(float16BitsToUint16(float16_t(v.x))) | (uint(float16BitsToUint16(float16_t(v.y))) << 16); }
uint g_dith(uint h)
{
    return packUint2x16(unpackUint2x16(h) + unpackUint2x16(g_noise)) & 0xff80ff80u;
}
uint g_cod(uint h) { return packUint2x16(unpackUint2x16(packFloat2x16(unpackFloat2x16(h) * float16_t(0.00390625))) + uint16_t(0x40)); }
uint g_bfi(uint m, uint a, uint b) { return (a & m) | (b & ~m); }
// even features and odd features as pairs, so one shift and one bitfield insert place all four codes
uint g_wordp(vec4 f)   // non-negative features
{
    const uint e = g_cod(g_dith(g_pk(f.zw))), o = g_cod(g_dith(g_pk(f.xy)));
    return g_bfi(0x00ff00ffu, e >> 7u, o << 1u);
}
uint g_word(vec4 f)
{
    const uint e = g_cod(g_dith(g_pk(f.zw))), o = g_cod(g_dith(g_pk(f.xy)));
    const uint m = g_bfi(0x00ff00ffu, e >> 7u, o << 1u) & 0x7f7f7f7fu;
    return m | ((e >> 8u) & 0x00800080u) | (o & 0x80008000u);
}
uint g_half(vec2 f) { const uint o = g_cod(g_dith(g_pk(f))); return ((o << 1u) & 0x7f007f00u) | (o & 0x80008000u); }
vec3 g_hist(sampler2D t, vec2 uv, bool bad, vec3 cin, float inv, vec3 cenc, float k)
{
    if (bad) return cenc * GPF(580u);
    const vec3 s = textureLod(t, uv, 0.0).rgb;
    const vec3 c = g_dec(s, inv);
    vec3 l = c * k; l = vec3(g_enc(l.x), g_enc(l.y), g_enc(l.z)); l = l * GPF(580u);
    return l;
}
bool g_outside(vec2 q, vec2 sz) { return q.x < 0.0 || q.y < 0.0 || q.x > sz.x || q.y > sz.y; }
void rr2_gather(uvec2 window)
{
    const uint l = gl_LocalInvocationIndex;     // lanes 0 .. 63: the first two waves
    // the pixel, mirrored into the padded picture and then into the real one
    const ivec2 W = ivec2(GP32(136u), GP32(140u)), R = ivec2(GP32(128u), GP32(132u));
    ivec2 q = abs(ivec2(window * 8u + uvec2(l & 7u, l >> 3u)) - ivec2(param.w[20] & 0xffffu, param.w[20] >> 16));
    q = abs(min(min(2 * W - q - 2, q), W - 1));
    g_p = mix(q, 2 * R - 2 - q, greaterThanEqual(q, R));
    g_lim = ivec2(GP32(468u), GP32(472u));
    const vec2 pc = vec2(g_p) + 0.5;
    g_noise = (uint(xb104.h[(GP32(1032u) << 8) | uint((q.y & 15) << 4) | uint(q.x & 15)]) >> 9);
    ++g_noise;   // the original's sum rounds to even once: only 127 + 1 can carry, which one more step does too
    g_noise |= g_noise << 16;
    const float ex = uintBitsToFloat(GX256_32(0u)), exPrev = uintBitsToFloat(GX256_32(4u));

    // nearest and farthest depth of 3 x 3
    const bool lin = GP8(1028u) == 0u, inv = GP8(568u) != 0u;
    const uint fl = lin ? 0x7fffffffu : 0xffffffffu, fx = !lin && inv ? 0x80000000u : 0u;
#define GKEY(v) uintBitsToFloat((floatBitsToUint(v) & fl) ^ fx)
    float dc, dn, df; ivec2 qn = g_p, qf = g_p;
#define GSTEP(v, o) { const float k_ = GKEY(v); if (k_ < dn) qn = g_p + o; if (k_ > df) qf = g_p + o; dn = min(dn, k_); df = max(df, k_); }
    float d[9];
    [[unroll]] for (int i = 0; i < 9; ++i) d[i] = texelFetch(T552, g_atq(560u, g_p + ivec2(i % 3 - 1, i / 3 - 1)), 0).x;
    dc = d[4]; dn = df = GKEY(dc);
    GSTEP(d[0], ivec2(-1, -1)) GSTEP(d[1], ivec2(0, -1)) GSTEP(d[2], ivec2(1, -1)) GSTEP(d[3], ivec2(-1, 0)) GSTEP(d[5], ivec2(1, 0)) GSTEP(d[6], ivec2(-1, 1)) GSTEP(d[7], ivec2(0, 1)) GSTEP(d[8], ivec2(1, 1))
    const vec2 mA = g_mv(qn), mB = g_mv(qf), mC = g_mv(g_p);

    // normals, roughness
    vec4 nr = texelFetch(T224, g_at(232u), 0);
    if (GP8(464u) != 0u) { vec3 n = nr.xyz + -0.5; nr.xyz = n + n; }
    if (GP8(466u) == 0u) nr.w = texelFetch(T240, g_at(248u), 0).x;

    // the reflection's motion: given, or from the hit distance
    vec2 mS = mC;
    [[branch]] if (GP8(569u) != 0u) {
        [[branch]] if (GSET(208u)) { vec2 t = texelFetch(T208, g_at(200u), 0).xy; t = t + vec2(GPF(456u), GPF(460u)); t = t * vec2(GPF(448u), GPF(452u)); mS = t; }
        else [[branch]] if (GSET(272u)) {
            const float hd = texelFetch(T272, g_at(280u), 0).x;
            const ivec2 dq = g_at(560u); const vec2 c = vec2(dq) + 0.5;
            float z = dc; bool ok = true;
            if (lin) { ok = abs(dc) < uintBitsToFloat(0x7f800000u); float a = fma(dc, GPF(748u), GPF(764u)); z = GPF(768u) < 1.0 ? a * (1.0 / (dc * GPF(752u))) : a; }
            ok = ok && z != (inv ? 0.0 : 1.0);
            [[branch]] if (ok) {
                float h = pminf(hd, 1e7); if (h <= 0.0) h = 1e7;
                float w = GPF(960u) + fma(z, GPF(944u), fma(c.x, GPF(912u), c.y * GPF(928u)));
                if (w > 0.0) {
                    vec3 x = vec3(GPF(948u) + fma(z, GPF(932u), fma(c.x, GPF(900u), c.y * GPF(916u))), GPF(952u) + fma(z, GPF(936u), fma(c.x, GPF(904u), c.y * GPF(920u))), GPF(956u) + fma(z, GPF(940u), fma(c.x, GPF(908u), c.y * GPF(924u))));
                    float iw = 1.0 / w; x = x * iw;
                    vec3 n = nr.xyz * (1.0 / (length(nr.xyz) + 1e-10));
                    vec3 v = x - vec3(GPF(632u), GPF(636u), GPF(640u)); v = v * (1.0 / (length(v) + 1e-10));
                    // the mirrored ray's point seen from the camera: v scaled by the path's length in the tangent plane's
                    // frame. Its length does not depend on the frame (an orthonormal one): |m| (|r_t|^2 / r_n^2 + 1)^1/2
                    const vec3 r = h * (v - n * (2.0 * dot(n, v)));
                    const float rn = abs(dot(n, r)), nn = dot(n, n);
                    const float m = pmaxf(rn, 1e-5);
                    const vec3 rt = r - n * dot(n, r);
                    const float s = h;   // |r| = h for a unit normal, and for none
                    const vec3 y = x + v * s;
                    const float yw = GPF(1024u) + dot(y, vec3(GPF(976u), GPF(992u), GPF(1008u)));
                    if (yw > 0.0) {
                        const vec2 t = (vec2(GPF(1012u) + dot(y, vec3(GPF(964u), GPF(980u), GPF(996u))), GPF(1016u) + dot(y, vec3(GPF(968u), GPF(984u), GPF(1000u)))) / yw - c) * vec2(GPF(416u), GPF(420u));
                        if (all(lessThan(abs(t), vec2(uintBitsToFloat(0x7f800000u))))) mS = t;
                    }
                }
            }
        }
    }
    const ivec2 mp = g_at(200u);
    imageStore(S368, mp, vec4(mA, mS)); imageStore(S376, mp, vec4(mB, 0, 0)); imageStore(S384, mp, vec4(mC, 0, 0));

    float occ = 0.0;
    [[branch]] if (GP8(571u) != 0u) occ = texelFetch(T336, g_at(344u), 0).x;
    vec2 jp = vec2(GPF(400u), GPF(404u)), jq = vec2(GPF(392u), GPF(396u));
    [[branch]] if (GP8(1036u) == 0u) { jp = texelFetch(T1040, g_p, 0).xy; jq = texelFetch(T1056, g_p, 0).xy; imageStore(S1064, g_p, vec4(jp, 0, 0)); }
    // how far this frame's motion is from the previous one's, both hypotheses
    const vec2 dim = vec2(GPF(408u), GPF(412u)), idim = vec2(GPF(424u), GPF(428u)); const float ms = GPF(1072u), md = GPF(572u);
    vec2 o = pc - jp; o = o + jq;
    vec2 a = mA * dim; vec2 b = mS * dim;
    vec2 ua = o + a; ua = ua * idim; vec2 ub = o + b; ub = ub * idim;
    vec2 ta = dim * textureLod(T264, ua, 0.0).xy; ta = a - ta; ta = ms * ta; ta = clamp(ta, vec2(-1000), vec2(1000)); ta = md * ta;
    vec2 tb = dim * textureLod(T264, ub, 0.0).zw; tb = b - tb; tb = ms * tb; tb = clamp(tb, vec2(-1000), vec2(1000)); tb = md * tb;
    float la = fma(ta.x, ta.x, ta.y * ta.y), lb = fma(tb.x, tb.x, tb.y * tb.y);
    la = la > 0.0 ? sqrt(la) + 1.0 : 1.0; lb = lb > 0.0 ? sqrt(lb) + 1.0 : 1.0;

    // colour and albedos
    const ivec2 cq = g_at(152u);
    const vec3 raw = texelFetch(T144, cq, 0).rgb;
    vec3 col = ex * raw; col = vec3(pminf(g_fin(col.x), 65504.0), pminf(g_fin(col.y), 65504.0), pminf(g_fin(col.z), 65504.0));
#ifdef OPT_ENC
    col = mix(col, vec3(0.0), lessThan(col, vec3(-65504.0)));     // minus infinity counts as a NaN does: it would spread through the guides
#endif
    const vec3 al = texelFetch(T160, g_at(168u), 0).rgb, sp = texelFetch(T176, g_at(184u), 0).rgb;
    float x288 = 0.0, x320 = 0.0, x304 = 0.0;
    [[branch]] if (GSET(288u)) x288 = g_slog(ex * texelFetch(T288, cq, 0).x);
    [[branch]] if (GSET(320u)) { const vec3 t = col - ex * texelFetch(T320, cq, 0).rgb; x320 = g_slog(fma(t.z, 0.25, fma(t.x, 0.25, t.y * 0.5))); }
    [[branch]] if (GSET(304u)) x304 = g_slog(ex * texelFetch(T304, cq, 0).x);

    const vec3 lc = vec3(g_enc(col.x), g_enc(col.y), g_enc(col.z));
    // history at four motions, one of them from the quarter picture too
    const vec2 sz = vec2(ivec2(GP32(488u), GP32(492u))), is = vec2(GPF(504u), GPF(508u));
    const bool reset = GP8(465u) != 0u;
    vec2 g = pc - vec2(GPF(400u), GPF(404u)); g = g * vec2(GPF(416u), GPF(420u));
    const vec2 hA = mA + g, hB = mB + g, hC = mC + g, hS = mS + g;
    const bool oA = reset || g_outside(hA, sz), oB = reset || g_outside(hB, sz), oC = reset || g_outside(hC, sz), oS = reset || g_outside(hS, sz);
    // the fallback is this frame's colour, unclamped like the original's
    vec3 rc = ex * raw; rc = vec3(g_enc(rc.x), g_enc(rc.y), g_enc(rc.z));
    const float ip = 1.0 / exPrev;
    const vec3 h0 = g_hist(T536, hA * is, oA, raw, ip, rc, ex), h1 = g_hist(T536, hC * is, oC, raw, ip, rc, ex);
    const vec2 q2 = hC * is * vec2(ivec2(GP32(496u), GP32(500u))) * vec2(GPF(512u), GPF(516u));
    const vec3 h2 = g_hist(T544, q2, oC, raw, ip, rc, ex);
    const vec3 h3 = g_hist(T536, hB * is, oB, raw, ip, rc, ex), h4 = g_hist(T536, hS * is, oS, raw, ip, rc, ex);
    // the network's own recurrent features
    const vec2 rs = vec2(GPF(432u), GPF(436u)), ro = vec2(GPF(440u), GPF(444u));
    vec4 fA = vec4(0), fS = vec4(0);
    if (!oA) fA = textureLod(T528, fma(hA, rs, ro), 0.0);
    if (!oS) fS = textureLod(T528, fma(hS, rs, ro), 0.0);
    fA *= GPF(584u); fS *= GPF(584u);
    if ((al.z + sp.z) + ((al.x + sp.x) + (al.y + sp.y)) == 0.0) nr = vec4(0);
    float x352 = GPF(592u);
    [[branch]] if (GSET(352u)) x352 = pmaxf(pminf(g_fin(fma(texelFetch(T352, g_at(360u), 0).x, GPF(588u), x352)), 8.0), -8.0);
    float eA = 0.0, eS = 0.0;
    if (!reset) { eA = pminf(GPF(576u) * (log2(occ + la) * uintBitsToFloat(0x3F317218u)), 1000.0); eS = pminf(GPF(576u) * (log2(occ + lb) * uintBitsToFloat(0x3F317218u)), 1000.0); }

    nr = vec4(pminf(nr.x, 2.0), pminf(nr.y, 2.0), pminf(nr.z, 2.0), pminf(nr.w, 2.0));
    const vec3 a2 = vec3(pminf(al.x, 2.0), pminf(al.y, 2.0), pminf(al.z, 2.0)), s2 = vec3(pminf(sp.x, 2.0), pminf(sp.y, 2.0), pminf(sp.z, 2.0));
#ifdef OPT_ENC
    // the 43 features with weights as int8 with one scale (the byte order of rr2_q8.comp), rows of 11 words and a pad
    // (their 8-bit floats' dithered truncation stays: the network's input has it)
#define GD(v) unpackFloat2x16(g_dith(packFloat2x16(v)))
    const f16vec2 F0[22] = {f16vec2(lc.xy), f16vec2(a2.yz), f16vec2(lc.z, h0.x), f16vec2(s2.xy), f16vec2(h0.yz), f16vec2(s2.z, nr.x), f16vec2(h1.xy), f16vec2(nr.yz),
        f16vec2(h1.z, h2.x), f16vec2(nr.w, eA), f16vec2(h2.yz), f16vec2(fA.xy), f16vec2(h3.xy), f16vec2(fA.zw), f16vec2(h3.z, a2.x), f16vec2(x320, x288),
        f16vec2(x304, x352), f16vec2(uintBitsToFloat(GX256_32(12u)), h4.x), f16vec2(h4.yz), f16vec2(eS, fS.x), f16vec2(fS.yz), f16vec2(fS.w, 0.0)};
    f16vec2 F[22];
    [[unroll]] for (uint i = 0u; i < 22u; ++i) F[i] = GD(F0[i]);
#ifdef OPT_FSC
    // fixed power-of-two factors (rr2_pack.py FEATURE_FACTOR holds the inverses in the weights): the normals would otherwise set the scale of every
    // pixel and leave the histories and the recurrent features a fraction of the int8 range
    const f16vec2 FF[22] = {f16vec2(1.0), f16vec2(0.5), f16vec2(1.0, 2.0), f16vec2(0.5), f16vec2(2.0), f16vec2(0.5), f16vec2(2.0), f16vec2(0.5),
        f16vec2(2.0), f16vec2(0.5), f16vec2(2.0), f16vec2(4.0), f16vec2(2.0), f16vec2(4.0), f16vec2(2.0, 0.5), f16vec2(1.0),
        f16vec2(1.0), f16vec2(1.0, 2.0), f16vec2(2.0), f16vec2(0.5, 4.0), f16vec2(4.0), f16vec2(4.0, 0.0)};
    [[unroll]] for (uint i = 0u; i < 22u; ++i) if (FF[i] != f16vec2(1.0)) F[i] *= FF[i];
#endif
    float16_t fm = float16_t(0.0);
    [[unroll]] for (uint i = 0u; i < 22u; ++i) fm = q8_max3(F[i], fm);
    const bool fsat = !(float(fm) < Q8_MAX_VAL);     // the original's 8-bit floats end at 448
#ifdef OPT_FP2
    // 127 / fM a power of two: an 8-bit float has four significant bits, so all but the smallest features are exact int8 codes
    const float fM = fsat ? 508.0 : 0.9921875 * uintBitsToFloat((floatBitsToUint(max(float(fm), OPT_EFLOOR) * 1.00787401) + 0x7fffffu) & 0x7f800000u);
#else
    const float fM = fsat ? Q8_MAX_VAL : max(float(fm), OPT_EFLOOR);
#endif
    const f16vec2 finv = f16vec2(float16_t((127.0 / 256.0) / fM));
    const uint slot = uninter(l);
    if (subgroupAny(fsat)) {
        [[unroll]] for (uint i = 0u; i < 11u; ++i)
            KV(slot * Q8_FEAT_STRIDE + i) = q8_pack4_16(packFloat2x16(q8_sat2(F[2u * i])), packFloat2x16(q8_sat2(F[2u * i + 1u])), finv);
    } else {
        [[unroll]] for (uint i = 0u; i < 11u; ++i) KV(slot * Q8_FEAT_STRIDE + i) = q8_pack4_16(packFloat2x16(F[2u * i]), packFloat2x16(F[2u * i + 1u]), finv);
    }
    XTS[slot] = fM * (1.0 / 127.0);
#else
    const uint r = 14u * ((l & ~31u) | (((l & 15u) >> 1u) << 2u) | (l & 1u) | (((l >> 4u) & 1u) << 1u));
    GREC[r] = g_wordp(vec4(lc.xy, a2.yz));
    GREC[r + 1u] = g_word(vec4(lc.z, h0.x, s2.xy));
    GREC[r + 2u] = g_word(vec4(h0.yz, s2.z, nr.x));
    GREC[r + 3u] = g_word(vec4(h1.xy, nr.yz));
    GREC[r + 4u] = g_word(vec4(h1.z, h2.x, nr.w, eA));
    GREC[r + 5u] = g_word(vec4(h2.yz, fA.xy));
    GREC[r + 6u] = g_word(vec4(h3.xy, fA.zw));
    GREC[r + 7u] = g_word(vec4(h3.z, a2.x, x320, x288));
    GREC[r + 8u] = g_half(vec2(x304, x352));
    GREC[r + 9u] = g_half(vec2(uintBitsToFloat(GX256_32(12u)), h4.x));
    GREC[r + 10u] = g_half(h4.yz);
    GREC[r + 11u] = g_half(vec2(eS, fS.x));
    GREC[r + 12u] = g_half(fS.yz);
    GREC[r + 13u] = g_half(vec2(fS.w, 0.0));
#endif
    const uint cr = OPT_COL + 6u * (l & 31u) + 3u * (l >> 5u);
    GREC[cr] = uint(float16BitsToUint16(float16_t(col.x))); GREC[cr + 1u] = uint(float16BitsToUint16(float16_t(col.y))); GREC[cr + 2u] = uint(float16BitsToUint16(float16_t(col.z)));
}
