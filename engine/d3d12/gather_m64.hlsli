// ../gather64.glsl for D3D12 (front_m64.hlsl STAGE 0): preset M's per-pixel features, a pixel a lane, and the pixel's
// three motion candidates. That file describes the formulas.
#ifndef LDR
#define LDR 0
#endif
static const float G_LOG = 0.30103 * 0.36, G_UP = 2.45, G_TO2 = 3.3219281 / 0.36;
// FP8 with the pixel's noise n = 1 ... 128 in place of rounding: the value in binary16 (half a place more, cut off) plus
// n of its last places, cut to FP8's three; then the conversion, which rounds what is below FP8's normal range once more.
// WILD: a value may lie beyond FP8's range or be no number
static uint g_nz;
float g_cut(float v) { return asfloat((asuint(v) + g_nz) & 0xFFF00000u); }
uint g_word(const bool wild, float a, float b, float c, float d)
{
    const float4 v = float4(g_cut(a), g_cut(b), g_cut(c), g_cut(d));
    return wild ? q8sat(v) : q8(v);
}
float g_fin(float v) { return v > -asfloat(0x7f800000u) ? min(v, 32752.0) : 0.0; }        // (NaN: 0, infinity: the most)
#if LDR
float3 g_enc(float3 c) { return c; }
float3 g_hist(float3 s, float r) { return s; }
#else
float3 g_enc(float3 c) { return log2(max(mad(c, 100.0, 1.0), 1e-4)) * G_LOG; }
// the previous result, kept as that logarithm / 2.45, with this frame's exposure in place of the previous one's
float3 g_hist(float3 s, float r) { return log2(mad(exp2(s * (G_UP * G_TO2)), r, 1.0 - r)) * G_LOG; }
#endif
float g_size(float3 v) { return abs(v.x) + abs(v.y) + abs(v.z); }

// whether no pixel of the 8 x 8 from `origin` on is mirrored into the picture, and all lie a texel inside it: so most do
bool gatherWithin(int2 origin) { return and(all(origin >= 1), all(origin + 8 <= p.size - 1)); }
// the features of the lane's pixel `raw` (mirrored into the picture), four a word, without the slots that are always zero: slots 0-3,
// 4-7, 8 9 12 13, 16 17 20 21, 24 25 28 29. within: gatherWithin() of the 8 x 8 that the lanes have
void gather64(const int2 raw, const bool within, out uint o[5])
{
    const int2 last = p.size - 1;
    int2 m = raw;
    uint n = (uint(raw.y) << 4 & 0xf0u) | (uint(raw.x) & 15u);
    [branch] if (!within) { const int2 a = abs(raw); m = min(a, 2 * last - a); n = (uint(a.y) << 4 & 0xf0u) | (uint(a.x) & 15u); }
    const float2 centre = float2(m) + 0.5, f = centre - p.jitter, size = float2(p.size), renderInv = p.renderInv;
    const uint nz = uint(noise.Load<uint16_t>(2u * n + (p.frame << 9)));
    const float2 mb = p.mvScale * p.mvOffs;
#define GMV(at) mad(motionTex.Load(int3(at, 0)).xy, p.mvScale, mb)
    float2 mvA, mvB, mvC;
    [branch] if (p.displayMv != 0u) { mvA = GMV(p.mvOrigin + clamp(int2(floor(f * p.mvPix)), 0, p.mvMax)); mvB = mvA; mvC = mvA; }
    else
    {
        // the motion of the pixels with the smallest and the largest depth of 3 x 3, and the pixel's own
        const int2 mi = p.depOrigin + m, mp = p.mvOrigin + m;
        int2 lo = mi - 1, hi = mi + 1;
        [branch] if (!within) { lo = p.depOrigin + max(m - 1, 0); hi = p.depOrigin + min(m + 1, last); }
#define GDEP(X, Y) depthTex.Load(int3(X, Y, 0)).x
        const float dc = GDEP(mi.x, mi.y);
        const float dv[8] = {GDEP(lo.x, lo.y), GDEP(mi.x, lo.y), GDEP(hi.x, lo.y), GDEP(lo.x, mi.y), GDEP(hi.x, mi.y), GDEP(lo.x, hi.y), GDEP(mi.x, hi.y), GDEP(hi.x, hi.y)};
        // where they are: the steps from the middle, across and down (times 65536) in one number
        static const int STEP[8] = {-65537, -65536, -65535, -1, 1, 65535, 65536, 65537};
        float dn = dc, df = dc;
        int qn = 0, qf = 0;
        FOR(i, 8) { const float k_ = dv[i]; qn = k_ < dn ? STEP[i] : qn; qf = k_ > df ? STEP[i] : qf; dn = min(dn, k_); df = max(df, k_); }
        [branch] if (p.depthFlag != 0u) { const int q = qn; qn = qf; qf = q; }     // (a branch: as a mask it would keep the comparisons out of VCC)
        // (one word holds both places of a texel; at the picture's sides a step ends there)
#define GAPART(w) int2((w) & 0xffffu, (w) >> 16)
        const uint corner = (uint(mp.y) << 16) + uint(mp.x);
        int2 pa = GAPART(corner + uint(qn)), pb = GAPART(corner + uint(qf));
        [branch] if (!within)
        {
            const int2 sa = GAPART(65537u + uint(qn)), sb = GAPART(65537u + uint(qf)), before = max(m - 1, 0), behind = min(m + 1, last);
            pa = p.mvOrigin + select(sa < 1, before, select(sa > 1, behind, m)); pb = p.mvOrigin + select(sb < 1, before, select(sb > 1, behind, m));
        }
        mvA = GMV(pa); mvB = GMV(pb); mvC = GMV(mp);
    }
    // rounded to binary16, as NVIDIA's are
    const uint2 ab16 = h4(float4(mvA, mvB)), c16 = h4(float4(mvC, 0.0, 0.0));
    mvAOut[m] = half4(halves(ab16.x), 0.0h, 0.0h); mvBOut[m] = half4(halves(ab16.y), 0.0h, 0.0h); mvCOut[m] = half4(halves(c16.x), 0.0h, 0.0h);
    // where the pixel was in the previous frame's motion, this frame's colour, the last feature image's texel, and the previous result along
    // the candidates
    const float2 inv21 = renderInv * 2097152.0, from21 = (0.5 * renderInv) * 2097152.0, to21 = ((size - 0.5) * renderInv) * 2097152.0;
#define GINSIDE(v) (floor(clamp((v) * inv21, from21, to21)) * (1.0 / 2097152.0))      // place21 of a position limited to the picture
    const float2 was = float2(prevMvTex.SampleLevel(prevMvSampler, GINSIDE(mad(mvA, p.hi2rnd, f + p.prevJitter)), 0.0).xy);
    const float3 colour = colorTex.Load(int3(p.colOrigin + m, 0)).rgb;
    const float2 base = f * p.rnd2hi, ih = 2.0 / p.hiSize, hinv = p.halfInv;
    const float2 qA = mvA + base, qC = mvC + base, qB = mvB + base, qD = mad(centre, p.rnd2hi, mvC);
#define GTEXEL(q) halfTex.SampleLevel(halfSampler, place21(q * hinv), 0.0).rgb
    const float3 t0 = GTEXEL(qA), t1 = GTEXEL(qC), t2 = GTEXEL(qB), t3 = GTEXEL(qD);
    float4 ft = featTex.SampleLevel(featSampler, GINSIDE(mad(qA, size / p.hiSize, p.prevJitter)), 0.0);
    HOLD(keep ^= nz ^ asuint(was.x) ^ asuint(colour.x) ^ asuint(ft.x) ^ asuint(t0.x) ^ asuint(t1.x) ^ asuint(t2.x) ^ asuint(t3.x);)       // (all asked for at once)
    g_nz = ((nz & 0xfe00u) << 4) + 0x3000u;
    // how much the motion changed since the previous frame (NaN: not at all; 447.75: the last one that the noise leaves FP8's range with)
    // (two roundings that the driver must neither regroup nor fuse: products with a one and a zero that it does not know)
    const float2 moved = mad(was, asfloat(0xBF800000u + opaqueZero), mvA), dm = mad(moved, p.hi2rnd * (p.changeScale * 540.0 / size.y), asfloat(0x80000000u | opaqueZero));
    float mf = min(max(log2(sqrt(mad(dm.y, dm.y, dm.x * dm.x)) + 1.0) * (p.changeGain * 0.6931472), 0.0), 447.75);
    const float e1 = p.expo == 0.0 ? 1.0 : p.expo, e2 = p.expoPrev == 0.0 ? 1.0 : p.expoPrev, r = e1 / e2;
    const float3 own = e1 * colour;
#define GFAR(q) max(abs(mad(q.x, ih.x, -1.0)), abs(mad(q.y, ih.y, -1.0)))
    const float far = max(max(GFAR(qA), GFAR(qB)), max(GFAR(qC), GFAR(qD)));
    float3 h0 = g_hist(t0, r), h1 = g_hist(t1, r), h2 = g_hist(t2, r), h3 = g_hist(t3, r), c = g_enc(own);
#define GWORDS(WILD) \
    o[0] = g_word(WILD, c.r, c.g, ft.x, ft.y); \
    o[1] = g_word(WILD, c.b, h0.r, ft.z, ft.w); \
    o[2] = g_word(WILD, h0.g, h0.b, h1.r, h1.g); \
    o[3] = g_word(WILD, h1.b, h2.r, h2.g, h2.b); \
    o[4] = g_word(WILD, h3.r, h3.g, h3.b, mf);
    // Usually every position lies in the previous picture and every value is a number that FP8 has: one test of the wave
    const float most = mad(g_size(own), LDR ? 1.0 : 1.0 / 64.0, (g_size(h0) + g_size(h1)) + (g_size(h2) + g_size(h3)));
    const bool reset = p.reset != 0u;
    [branch] if (or(reset, WaveActiveAnyTrue(or(far > 1.0, !(most <= 400.0)))))
    {
#define GOUT(q) (reset || GFAR(q) > 1.0)
        const bool oA = GOUT(qA), oC = GOUT(qC), oB = GOUT(qB), oD = GOUT(qD);
        c = g_enc(float3(g_fin(own.x), g_fin(own.y), g_fin(own.z)));
        if (oA) { h0 = c; ft = 0.0; }
        if (oC) h1 = c;
        if (oB) h2 = c;
        if (oD) h3 = c;
        if (reset) mf = 0.0;
        GWORDS(true)
    }
    else { GWORDS(false) }
}
