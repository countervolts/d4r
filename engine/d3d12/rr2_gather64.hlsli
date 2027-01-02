// ../rr/rr2_gather64.glsl for AMD's D3D12 driver (rr2_w.hlsl KIND 4): encoder 0's feature gather and its guide, a pixel a lane.
Texture2D<float4> T144 : register(t3), T160 : register(t4), T176 : register(t5), T192 : register(t6), T208 : register(t7), T224 : register(t8);
Texture2D<float16_t4> T264 : register(t10);
Texture2D<float4> T240 : register(t9), T272 : register(t11), T288 : register(t12), T304 : register(t13), T320 : register(t14);
Texture2D<float4> T336 : register(t15), T352 : register(t16), T528 : register(t17), T536 : register(t18), T544 : register(t19), T552 : register(t20);
Texture2D<float4> T1040 : register(t21), T1056 : register(t22);
SamplerState S264_ : register(s10), S528_ : register(s17), S536_ : register(s18), S544_ : register(s19);
RWTexture2D<float16_t4> S368 : register(u23), S376 : register(u24), S384 : register(u25), S1064 : register(u26);
RWByteAddressBuffer xb104 : register(u27);
RWByteAddressBuffer xb256 : register(u28);
#define GP32(o) params.Load(o)
#define GPF(o) asfloat(params.Load(o))
#define GP2F(o) asfloat(params.Load2(o))
#define GP8(o) ((params.Load((o) & ~3u) >> (((o) & 3u) * 8u)) & 0xffu)
#define GSET(o) (any(params.Load2(o) != 0u))
#define GORG(o) int2(params.Load2(o))
#define GTEX(t, at) t.Load(int3(at, 0))
static const float G_INF = asfloat(0x7f800000u);
static const float G_LOG = asfloat(0x3E9A209Bu) * asfloat(0x3EB851ECu);   // log10(2) * 0.36
float g_fin(float v) { return abs(v) <= G_INF ? v : 0.0; }
float3 g_fin(float3 v) { return float3(g_fin(v.x), g_fin(v.y), g_fin(v.z)); }
// the square of a motion's change, at most 1000 either way; one that is not a number counts as none
float g_change2(float2 v) { const float2 c = clamp(v, -1000.0, 1000.0); return all(abs(v) <= G_INF) ? mad(c.y, c.y, c.x * c.x) : 0.0; }
// Normals, roughness and albedos end at 2, as NVIDIA's do, and also at LEAST. Garbage beyond that makes the network's values
// grow without end and leaves NVIDIA's own picture black or in blotches; so does a disocclusion mask of -1 or infinity
// (one that is not a number ends at 2)
float4 g_unit(float4 v, float least) { return max(min(v, 2.0), least); }
float3 g_unit(float3 v, float least) { return max(min(v, 2.0), least); }
// FP8 with this pixel's noise n = 1 ... 128 in place of rounding: the value in binary16 (half a place more, cut off) plus
// n of its last places, cut to FP8's three; then the conversion, which rounds what is below FP8's normal range once more
static uint g_nz;
float g_cut(float v) { return asfloat((asuint(v) + g_nz) & 0xFFF00000u); }
// four values that went through g_cut (0 stays 0). WILD: one may lie beyond FP8's range or be no number
uint g_word(const bool wild, float4 n) { return wild ? q8sat(n) : q8(n); }
// 0.36 log10(1 + 100 c), and its signed form
float3 g_enc(float3 c, float s) { return log2(max(mad(c, 100.0, 1.0), asfloat(0x38D1B717u))) * (G_LOG * s); }
// (NVIDIA ends all of them at -8 and 8. LEAST and MOST keep a guide without sense, 1e6 and more, from doing what g_unit is about)
float g_slog(float c, float least, float most) { const float l = log2(mad(abs(c), 100.0, 1.0)) * G_LOG; return clamp(c >= 0.0 ? l : -l, least, most); }
// the previous output, stored as that logarithm / 0.41 ..., with this frame's exposure in place of the previous one's
float3 g_hist(float3 s, float ratio, float k)
{
    const float up = asfloat(0x401CCCCDu), to2 = 3.3219280948873623 / asfloat(0x3EB851ECu);
    const float3 e = exp2(clamp(s * (up * to2), 1e-4 * to2, 3.0 * to2));
    return log2(mad(e, ratio, 1.0 - ratio)) * (G_LOG * k);
}
static float3 g_color;    // the exposed colour, for the guide
static int2 g_pixel;      // the lane's pixel in the padded picture, not mirrored

void rr2_gather(int2 origin)
{
    const uint l = lane;
    const int2 W = GORG(136u), R = GORG(128u), lim = GORG(468u);
    g_pixel = origin + int2(l & 7u, l >> 3);
    // the pixel's place in the picture, whose margin shows its mirror image; most blocks have none, and lie a texel inside
    const bool within = and(all(origin >= 1), all(origin + 8 <= min(min(W, R) - 1, lim)));
    int2 p = g_pixel, pl = g_pixel;
    uint n = (uint(g_pixel.y) << 4 & 0xf0u) | (uint(g_pixel.x) & 15u);
    [branch] if (!within)
    {
        int2 q = abs(g_pixel);
        q = abs(min(min(2 * W - 2 - q, q), W - 1));
        p = min(q, 2 * R - 2 - q);     // (q < R: q <= 2 R - 2 - q)
        pl = min(p, lim);
        n = (uint(q.y) << 4 & 0xf0u) | (uint(q.x) & 15u);
    }
    const float2 pc = float2(p) + 0.5;
    g_nz = ((uint(xb104.Load<uint16_t>(2u * n + (GP32(1032u) << 9))) & 0xfe00u) << 4) + 0x3000u;
    const uint4 xb = xb256.Load4(0u);
    const float ex = asfloat(xb.x), exPrev = asfloat(xb.y);

    // nearest and farthest depth of 3 x 3
    const bool lin = GP8(1028u) == 0u, inv = GP8(568u) != 0u;
    const int2 od = GORG(560u), mi = od + pl;
    int2 lo = mi - 1, hi = mi + 1;
    [branch] if (!within) { lo = od + max(pl - 1, 0); hi = od + min(pl + 1, lim); }
    const float dc = GTEX(T552, mi).x;
    const float dv[8] = {GTEX(T552, lo).x, GTEX(T552, int2(mi.x, lo.y)).x, GTEX(T552, int2(hi.x, lo.y)).x, GTEX(T552, int2(lo.x, mi.y)).x,
                         GTEX(T552, int2(hi.x, mi.y)).x, GTEX(T552, int2(lo.x, hi.y)).x, GTEX(T552, int2(mi.x, hi.y)).x, GTEX(T552, hi).x};
    // where they are: the steps from the middle, across and down (times 65536) in one number
    static const int STEP[8] = {-65537, -65536, -65535, -1, 1, 65535, 65536, 65537};
    int qn = 0, qf = 0;
#define GSEARCH(KEY) { float dn = KEY(dc), df = dn; FOR(i, 8) { const float k_ = KEY(dv[i]); qn = k_ < dn ? STEP[i] : qn; qf = k_ > df ? STEP[i] : qf; dn = min(dn, k_); df = max(df, k_); } }
#define GSAME(v) (v)
#define GNEG(v) (-(v))
    [branch] if (lin) GSEARCH(abs) else [branch] if (inv) GSEARCH(GNEG) else GSEARCH(GSAME)
    const bool dok = abs(dc) <= G_INF;     // (nothing is nearer or farther than a depth that is not a number)
    qn = dok ? qn : 0; qf = dok ? qf : 0;
    const float2 ms = GP2F(448u), mb = GP2F(456u) * ms;
    const int2 om = GORG(200u), mp = om + pl;
    // (one word holds both places of a texel; at the picture's sides a step ends there)
#define GAPART(w) (int2((w) & 0xffffu, (w) >> 16) - 1)
    const uint corner = (uint(mp.y) << 16) + uint(mp.x) + 65537u;
    int2 pn = GAPART(corner + uint(qn)), pf = GAPART(corner + uint(qf));
    [branch] if (!within)
    {
        const int2 sn = GAPART(65537u + uint(qn)), sf = GAPART(65537u + uint(qf)), before = max(pl - 1, 0), behind = min(pl + 1, lim);
        pn = om + select(sn < 0, before, select(sn > 0, behind, pl)); pf = om + select(sf < 0, before, select(sf > 0, behind, pl));
    }
#define GMV(t, at) mad(GTEX(t, at).xy, ms, mb)
    const float2 mA = GMV(T192, pn), mB = GMV(T192, pf), mC = GMV(T192, mp);

    // normals, roughness
    float4 nr = GTEX(T224, GORG(232u) + pl);
    [branch] if (GP8(464u) != 0u) nr.xyz = mad(nr.xyz, 2.0, -1.0);
    [branch] if (GP8(466u) == 0u) nr.w = GTEX(T240, GORG(248u) + pl).x;

    // the reflection's motion: given, or from the hit distance
    float2 mS = mC;
    [branch] if (GP8(569u) != 0u) {
        [branch] if (GSET(208u)) mS = GMV(T208, mp);
        else [branch] if (GSET(272u)) {
            const float hd = GTEX(T272, GORG(280u) + pl).x;
            const float2 c = float2(mi) + 0.5;
            float z = dc; bool ok = true;
            if (lin) { ok = abs(dc) < G_INF; const float a = mad(dc, GPF(748u), GPF(764u)); z = GPF(768u) < 1.0 ? a / (dc * GPF(752u)) : a; }
            const float nn = dot(nr.xyz, nr.xyz);
            ok = ok && z != (inv ? 0.0 : 1.0) && nn < G_INF;
            [branch] if (ok) {
                float h = min(hd, 1e7); if (h <= 0.0) h = 1e7;
                if (nn == 0.0) h = 1e-5;     // no normal, no reflection: the surface itself
                const float w = GPF(960u) + mad(z, GPF(944u), mad(c.x, GPF(912u), c.y * GPF(928u)));
                if (w > 0.0 && w < G_INF) {
                    float3 x = float3(GPF(948u) + mad(z, GPF(932u), mad(c.x, GPF(900u), c.y * GPF(916u))), GPF(952u) + mad(z, GPF(936u), mad(c.x, GPF(904u), c.y * GPF(920u))), GPF(956u) + mad(z, GPF(940u), mad(c.x, GPF(908u), c.y * GPF(924u))));
                    x = x * (1.0 / w);
                    float3 v = x - float3(GPF(632u), GPF(636u), GPF(640u)); v = v * (1.0 / (length(v) + 1e-10));
                    // the mirrored ray's point seen from the camera: v by the ray's length beyond the surface (rr2_gather10.glsl)
                    const float3 y = x + v * h;
                    const float yw = GPF(1024u) + dot(y, float3(GPF(976u), GPF(992u), GPF(1008u)));
                    if (yw > 0.0 && yw < G_INF) {
                        const float2 t = (float2(GPF(1012u) + dot(y, float3(GPF(964u), GPF(980u), GPF(996u))), GPF(1016u) + dot(y, float3(GPF(968u), GPF(984u), GPF(1000u)))) / yw - c) * GP2F(416u);
                        if (all(abs(t) < G_INF)) mS = t;
                    }
                }
            }
        }
    }
    // rounded to binary16 as NVIDIA's are: the store cuts the rest off
    const uint2 mAS = h4(float4(mA, mS)), mBC = h4(float4(mB, mC));
    S368[mp] = half4(halves(mAS.x), halves(mAS.y)); S376[mp] = half4(halves(mBC.x), 0.0h, 0.0h); S384[mp] = half4(halves(mBC.y), 0.0h, 0.0h);

    float occ = 1.0;
    [branch] if (GP8(571u) != 0u) occ += GTEX(T336, GORG(344u) + pl).x;
    float2 jp = GP2F(400u), jq = GP2F(392u);
    [branch] if (GP8(1036u) == 0u) { jp = GTEX(T1040, p).xy; jq = GTEX(T1056, p).xy; S1064[p] = half4(halves(h4(float4(jp, 0.0, 0.0)).x), 0.0h, 0.0h); }
    // how far this frame's motion is from the previous one's, both hypotheses
    const float2 dim = GP2F(408u), idim = GP2F(424u), md = dim * GPF(1072u), at = (pc - jp + jq) * idim, st = dim * idim;
    const float2 ta = (mA - float2(T264.SampleLevel(S264_, place21(mad(mA, st, at)), 0.0).xy)) * md, tb = (mS - float2(T264.SampleLevel(S264_, place21(mad(mS, st, at)), 0.0).zw)) * md;
    // colour and albedos
    const int2 cq = GORG(152u) + pl;
    const float3 raw = ex * GTEX(T144, cq).rgb;
    float3 al = GTEX(T160, GORG(168u) + pl).rgb, sp = GTEX(T176, GORG(184u) + pl).rgb;
    // one test of a wave for what hardly ever happens: a change beyond 1000, a change or a colour that is not finite
    // (the squares in the order that the driver gave length(): which one is rounded by itself is not left to it)
    float2 far2 = float2(mad(ta.y, ta.y, ta.x * ta.x), mad(tb.y, tb.y, tb.x * tb.x));
    float3 col_ = raw;
    [branch] if (WaveActiveAnyTrue(!(mad(raw.x + raw.y + raw.z, asfloat(opaqueZero), (abs(ta.x) + abs(ta.y)) + (abs(tb.x) + abs(tb.y))) <= 1000.0)))
    {
        far2 = float2(g_change2(ta), g_change2(tb));
        col_ = g_fin(raw);
    }
    const float2 change = sqrt(far2);
    col_ = min(col_, 65504.0);
    const float2 err = change * GPF(572u) + occ;

    g_color = max(col_, -65504.0);     // (the guide is binary16 without infinities)
    // what few games pass (cut in here, which the 0 of a missing one does not need)
    float x288 = 0.0, x320 = 0.0, x304 = 0.0, x352 = 0.0;
    [branch] if (GSET(288u)) x288 = g_cut(g_slog(g_fin(ex * GTEX(T288, cq).x), -8.0, 8.0));
    [branch] if (GSET(320u)) x320 = g_cut(g_slog(g_fin(dot(col_ - ex * GTEX(T320, cq).rgb, float3(0.25, 0.5, 0.25))), -5.0, 8.0));
    [branch] if (GSET(304u)) x304 = g_cut(g_slog(g_fin(ex * GTEX(T304, cq).x), -3.0, 5.0));
    [branch] if (GSET(352u)) x352 = g_cut(clamp(g_fin(mad(GTEX(T352, GORG(360u) + pl).x, GPF(588u), GPF(592u))), -8.0, 8.0));
    else [branch] if (GPF(592u) != 0.0) x352 = g_cut(GPF(592u));

    // history at four motions, one of them from the quarter picture too; this frame's colour where there is none
    const float hk = GPF(580u);
    const float3 lc = g_enc(col_, 1.0);
    const float2 sz = float2(GORG(488u)), is = GP2F(504u), ihs = 2.0 / sz;
    const bool reset = GP8(465u) != 0u;
    const float2 g = (pc - GP2F(400u)) * GP2F(416u);
#define GOUT(h) (reset || GFAR(h) > 1.0)
    const float2 hA = mA + g, hB = mB + g, hC = mC + g, hS = mS + g;
#define GFAR(h) max(abs(mad(h.x, ihs.x, -1.0)), abs(mad(h.y, ihs.y, -1.0)))
    const float far = max(max(GFAR(hA), GFAR(hB)), max(GFAR(hC), GFAR(hS)));
    const float ratio = ex / exPrev;
#define GHIST(t, s, at) g_hist(t.SampleLevel(s, place21(at), 0.0).rgb, ratio, hk)
    float3 h0 = GHIST(T536, S536_, hA * is), h1 = GHIST(T536, S536_, hC * is);
    float3 h2 = GHIST(T544, S544_, hC * (is * float2(GORG(496u)) * GP2F(512u)));
    float3 h3 = GHIST(T536, S536_, hB * is), h4_ = GHIST(T536, S536_, hS * is);
    // the network's own recurrent features
    const float2 rs = GP2F(432u), ro = GP2F(440u);
    float4 fA = T528.SampleLevel(S528_, place21(mad(hA, rs, ro)), 0.0) * GPF(584u), fS = T528.SampleLevel(S528_, place21(mad(hS, rs, ro)), 0.0) * GPF(584u);
    if ((al.z + sp.z) + ((al.x + sp.x) + (al.y + sp.y)) == 0.0) nr = 0.0;
    nr = g_unit(nr, -2.0); al = g_unit(al, -0.25); sp = g_unit(sp, -0.25);
    float2 e = (GPF(576u) * asfloat(0x3F317218u)) * log2(clamp(err, 1.0 / 128.0, 131072.0));
    // the features of token slot rr2_uninter(l), three matrix tiles of 4 words each (D4R_RR2_XF12: the slots whose weights are all zero left out)
    const uint r = 4u * ((l & ~31u) | (((l & 15u) >> 1) << 2) | (l & 1u) | (((l >> 4) & 1u) << 1));
#define GCUT(a, b, c, d) float4(g_cut(a), g_cut(b), g_cut(c), g_cut(d))
#define GWORDS(WILD) { \
    SM[r] = g_word(WILD, GCUT(lc.x, lc.y, al.y, al.z)); \
    SM[r + 1u] = g_word(WILD, GCUT(lc.z, h0.x, sp.x, sp.y)); \
    SM[r + 2u] = g_word(WILD, GCUT(h0.y, h0.z, sp.z, nr.x)); \
    SM[r + 3u] = g_word(WILD, GCUT(h1.x, h1.y, nr.y, nr.z)); \
    SM[r + 256u] = g_word(WILD, GCUT(h1.z, h2.x, nr.w, e.x)); \
    SM[r + 257u] = g_word(WILD, GCUT(h2.y, h2.z, fA.x, fA.y)); \
    SM[r + 258u] = g_word(WILD, GCUT(h3.x, h3.y, fA.z, fA.w)); \
    SM[r + 259u] = g_word(WILD, float4(g_cut(h3.z), g_cut(al.x), x320, x288)); \
    SM[r + 512u] = g_word(WILD, float4(x304, x352, g_cut(fS.y), g_cut(fS.z))); \
    SM[r + 513u] = g_word(true, float4(g_cut(asfloat(xb.w)), g_cut(h4_.x), g_cut(fS.w), 0.0)); \
    SM[r + 514u] = g_word(WILD, float4(g_cut(h4_.y), g_cut(h4_.z), 0.0, 0.0)); \
    SM[r + 515u] = g_word(WILD, float4(g_cut(e.y), g_cut(fS.x), 0.0, 0.0)); \
}
    // Usually every position lies in the picture and the exposures' ratio is a sane one: every value is then bounded (but for the exposure's own
    // one) and needs no limit, and nothing has to be replaced
    const bool sane = and(!reset, and(ratio >= 0.0, ratio < 1e28));
    [branch] if (and(sane, !WaveActiveAnyTrue(far > 1.0))) GWORDS(false)
    else
    {
        // (a colour that is not a number is black, but in the history's place the curve's lowest value)
        const float3 hn = lc * hk;
        const float ln = log2(asfloat(0x38D1B717u)) * G_LOG * hk;
        const float3 hc = float3(abs(raw.x) <= G_INF ? hn.x : ln, abs(raw.y) <= G_INF ? hn.y : ln, abs(raw.z) <= G_INF ? hn.z : ln);
        const bool oA = GOUT(hA), oB = GOUT(hB), oC = GOUT(hC), oS = GOUT(hS);
        if (oA) { h0 = hc; fA = 0.0; }
        if (oC) { h1 = hc; h2 = hc; }
        if (oB) h3 = hc;
        if (oS) { h4_ = hc; fS = 0.0; }
        if (reset) e = 0.0;
        GWORDS(true)
    }
}

// The guide: the exposed colour under the guide head's sigmoid, for each pixel and as the mean of 2 x 2 (post's inputs)
void rr2_guide()
{
    const uint2 W = uint2(PRM(0u), PRM(1u)), p = uint2(g_pixel);
    const half3 v = min(half3(r16(float4(g_color, 0.0)).xyz) * times(sigmoid16(r16(HD[lane])).xyz, (half3)halves(PRM(23u)).x), GUIDE_MAX);
    const uint2 a = words(v), w1 = uint2(WaveReadLaneAt(a.x, WaveGetLaneIndex() ^ 1u), WaveReadLaneAt(a.y, WaveGetLaneIndex() ^ 1u));
    const half q = half(0.25);
    const uint2 s = words(v * q + three(w1) * q), s8 = uint2(WaveReadLaneAt(s.x, WaveGetLaneIndex() ^ 8u), WaveReadLaneAt(s.y, WaveGetLaneIndex() ^ 8u));
    const uint2 b = words(three(s) + three(s8));
    if (win_whole || all(p < W)) {
        arena.Store2(PRM(16u) + 8u * (uint(uint16_t(W.x)) * uint(uint16_t(p.y)) + p.x), a);
        if ((lane & 9u) == 0u) arena.Store2(PRM(18u) + 8u * (uint(uint16_t(W.x >> 1)) * uint(uint16_t(p.y >> 1)) + (p.x >> 1)), b);
    }
}
