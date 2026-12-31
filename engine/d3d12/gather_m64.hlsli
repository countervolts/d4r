// ../gather64.glsl for D3D12 (front_m64.hlsl STAGE 0): preset M's per-pixel features, a pixel a lane, and the pixel's
// three motion candidates. That file describes the formulas.
#ifndef LDR
#define LDR 0
#endif
static const float G_LOG = 0.30103 * 0.36, G_UP = 2.45, G_TO2 = 3.3219281 / 0.36;
// FP8 with the pixel's noise n = 1 ... 128 in place of rounding: the value in binary16 (half a place more, cut off) plus
// n of its last places, cut to FP8's three; then the conversion, which rounds what is below FP8's normal range once more
static uint g_nz;
uint g_word(float a, float b, float c, float d) { return q8sat(asfloat((asuint(float4(a, b, c, d)) + g_nz) & 0xFFF00000u)); }
float g_fin(float v) { return v > -asfloat(0x7f800000u) ? min(v, 32752.0) : 0.0; }        // (NaN: 0, infinity: the most)
#if LDR
float3 g_enc(float3 c) { return c; }
float3 g_hist(float3 s, float r) { return s; }
#else
float3 g_enc(float3 c) { return log2(max(mad(c, 100.0, 1.0), 1e-4)) * G_LOG; }
// the previous result, kept as that logarithm / 2.45, with this frame's exposure in place of the previous one's
float3 g_hist(float3 s, float r) { return log2(mad(exp2(s * (G_UP * G_TO2)), r, 1.0 - r)) * G_LOG; }
#endif

// the features of the pixel raw (mirrored into the picture), four a word, without the slots that are always zero:
// slots 0-3, 4-7, 8 9 12 13, 16 17 20 21, 24 25 28 29
void gather64(int2 raw, out uint o[5])
{
    const int2 a = abs(raw), last = p.size - 1, m = min(a, 2 * last - a);
    const float e1 = p.expo == 0.0 ? 1.0 : p.expo, e2 = p.expoPrev == 0.0 ? 1.0 : p.expoPrev;
    const float2 centre = float2(m) + 0.5, f = centre - p.jitter, size = float2(p.size), renderInv = p.renderInv;
    g_nz = ((uint(noise.Load<uint16_t>(2u * ((p.frame << 8) | uint((a.y & 15) << 4) | uint(a.x & 15)))) >> 9) << 13) + 0x3000u;
    const float2 mb = p.mvScale * p.mvOffs;
#define GMV(at) mad(motionTex.Load(int3(p.mvOrigin + (at), 0)).xy, p.mvScale, mb)
    float2 mvA, mvB, mvC;
    [branch] if (p.displayMv != 0u) { mvA = GMV(clamp(int2(floor(f * p.mvPix)), 0, p.mvMax)); mvB = mvA; mvC = mvA; }
    else
    {
        // the motion of the pixels with the smallest and the largest depth of 3 x 3, and the pixel's own
        const int2 lo = max(m - 1, 0), hi = min(m + 1, last), dlo = p.depOrigin + lo, dm = p.depOrigin + m, dhi = p.depOrigin + hi;
        const float dc = depthTex.Load(int3(dm, 0)).x;
        float dn = dc, df = dc;
        int2 qn = m, qf = m;
#define GSTEP(X, Y) { const float k_ = depthTex.Load(int3(d##X, d##Y, 0)).x; if (k_ < dn) qn = int2(X, Y); if (k_ > df) qf = int2(X, Y); dn = min(dn, k_); df = max(df, k_); }
        GSTEP(lo.x, lo.y) GSTEP(m.x, lo.y) GSTEP(hi.x, lo.y) GSTEP(lo.x, m.y) GSTEP(hi.x, m.y) GSTEP(lo.x, hi.y) GSTEP(m.x, hi.y) GSTEP(hi.x, hi.y)
        const bool flag = p.depthFlag != 0u;
        mvA = GMV(flag ? qf : qn); mvB = GMV(flag ? qn : qf); mvC = GMV(m);
    }
    // rounded to binary16 first, as NVIDIA's are: the store cuts the rest off
    const uint2 ab16 = h4(float4(mvA, mvB)), c16 = h4(float4(mvC, 0.0, 0.0));
    mvAOut[m] = float4(unhalf(ab16.x), 0.0, 0.0); mvBOut[m] = float4(unhalf(ab16.y), 0.0, 0.0); mvCOut[m] = float4(unhalf(c16.x), 0.0, 0.0);
    // how much the motion changed since the previous frame (NaN: not at all)
    const float2 at = clamp(mad(mvA, p.hi2rnd, f + p.prevJitter) * renderInv, 0.5 * renderInv, (size - 0.5) * renderInv);
    const float2 dm = (mvA - float2(prevMvTex.SampleLevel(prevMvSampler, place21(at), 0.0).xy)) * (p.hi2rnd * (p.changeScale * 540.0 / size.y));
    const bool reset = p.reset != 0u;
    const float mf = reset ? 0.0 : min(max(log2(sqrt(dot(dm, dm)) + 1.0) * (p.changeGain * 0.6931472), 0.0), 1000.0);
    // this frame's colour, and the previous result along the candidates
    const float3 own = e1 * colorTex.Load(int3(p.colOrigin + m, 0)).rgb, c = g_enc(float3(g_fin(own.x), g_fin(own.y), g_fin(own.z)));
    const float2 base = f * p.rnd2hi, ih = 2.0 / p.hiSize, hinv = p.halfInv;
    const float2 qA = mvA + base, qC = mvC + base, qB = mvB + base, qD = mad(centre, p.rnd2hi, mvC);
#define GOUT(q) (reset || max(abs(mad(q.x, ih.x, -1.0)), abs(mad(q.y, ih.y, -1.0))) > 1.0)
    const bool oA = GOUT(qA), oC = GOUT(qC), oB = GOUT(qB), oD = GOUT(qD);
    const float r = e1 / e2;
#define GHIST(q) g_hist(halfTex.SampleLevel(halfSampler, place21(q * hinv), 0.0).rgb, r)
    float3 h0 = GHIST(qA), h1 = GHIST(qC), h2 = GHIST(qB), h3 = GHIST(qD);
    float4 ft = featTex.SampleLevel(featSampler, place21(clamp(mad(qA, size / p.hiSize, p.prevJitter) * renderInv, 0.5 * renderInv, (size - 0.5) * renderInv)), 0.0);
    if (oA) { h0 = c; ft = 0.0; }
    if (oC) h1 = c;
    if (oB) h2 = c;
    if (oD) h3 = c;
    o[0] = g_word(c.r, c.g, ft.x, ft.y);
    o[1] = g_word(c.b, h0.r, ft.z, ft.w);
    o[2] = g_word(h0.g, h0.b, h1.r, h1.g);
    o[3] = g_word(h1.b, h2.r, h2.g, h2.b);
    o[4] = g_word(h3.r, h3.g, h3.b, mf);
}
