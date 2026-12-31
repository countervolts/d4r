// Preset M's stages around the network with NVIDIA's arithmetic for a 64-lane wave: front_m64.hlsl's layout, the formulas and
// roundings of ../enc0_features.glsl and ../dec0_m.comp. STAGE 0 is the input stage, STAGE 1 the expansion of the last tokens
// with the reconstruction's per-texel inputs. ADD and MUL (exact_m.hlsli) keep the driver from fusing or reordering an operation.
#define ROUNDED 1
#include "w64.hlsli"
#include "exact_m.hlsli"
#if STAGE == 1
struct PostHead { int2 colOrigin, hiSize, rndSize; float2 hi2rnd, rndOffs, invRnd; float gain; uint reset; float expo; };
#endif
#if STAGE == 0
struct InputParams {
    int2 size, shift, tok;
    float2 jitter, prevJitter, mvScale, mvOffs, rnd2hi, hi2rnd, hiSize;
    float changeScale, changeGain;
    uint depthFlag, reset, frame;
    float expo, expoPrev;
    float2 halfInv, renderInv;
    uint displayMv;
    int2 mvMax;
    float2 mvPix;
    int2 colOrigin, mvOrigin, depOrigin;        // of the frame's rectangles in the game's textures
    float2 rcpHi, rcpSize;                      // 1 / hiSize and 1 / size as an RTX card has them (rtx_rcp.h)
};
ByteAddressBuffer params : register(t0);
Texture2D<float4> colorTex : register(t1);
Texture2D<float4> motionTex : register(t2);
Texture2D<float4> depthTex : register(t3);
Texture2D<float16_t4> prevMvTex : register(t4);
Texture2D<float4> halfTex : register(t5);
Texture2D<float4> featTex : register(t6);
SamplerState prevMvSampler : register(s4);
SamplerState halfSampler : register(s5);
SamplerState featSampler : register(s6);
RWTexture2D<float4> mvAOut : register(u7);
RWTexture2D<float4> mvBOut : register(u8);
RWTexture2D<float4> mvCOut : register(u9);
ByteAddressBuffer w8 : register(t10);           // [4][5] tiles, four side by side: 16 of the 20 feature slots of each of a token's four pixels, the other four of all
ByteAddressBuffer w32 : register(t11);          // the bias, 16 equal rows of 64
ByteAddressBuffer noise : register(t12);
RWByteAddressBuffer outTokens : register(u13);  // the tokens, 64 channels
static InputParams p;
static uint g_nz;                               // the pixel's noise, 1 to 128, in both halves
// a word of FP8 features. NVIDIA's dither adds the noise to the last bits of the binary16 value's mantissa and drops all but the
// first three: 2^E (1 + n / 1024) added and 2^E subtracted, in binary16, is this sum for every value and every n
uint g_word(float a, float b, float c, float d)
{
    return q8(f32((h4(float4(a, b, c, d)) + g_nz) & 0xFF80FF80u));
}
#if LDR
float3 g_hist(float3 s, float e1, float r2) { return s; }
#else
// the previous result (range-compressed / 2.45, with the previous exposure) with this frame's
float3 g_hist(float3 s, float e1, float r2) { return compress(MUL(MUL(expand(MUL(s, 2.45)), r2), e1)); }
#endif

// the features of the pixel raw (mirrored into the picture), four a word, without the slots that are always zero:
// slots 0-3, 4-7, 8 9 12 13, 16 17 20 21, 24 25 28 29
void gather(int2 raw, uint row, out uint o[5])
{
    const int2 a = abs(raw), last = p.size - 1, m = min(a, 2 * last - a);
    const float e1 = p.expo == 0.0 ? 1.0 : p.expo, r2 = 1.0 / (p.expoPrev == 0.0 ? 1.0 : p.expoPrev);
    const float2 centre = float2(m) + 0.5, f = centre - p.jitter, size = float2(p.size), inv = p.renderInv;
    g_nz = ((uint(noise.Load<uint16_t>(2u * ((p.frame << 8) | uint((a.y & 15) << 4) | uint(a.x & 15)))) >> 9) + 1u) * 0x10001u;
#define GMV(at) MUL(ADD(motionTex.Load(int3(p.mvOrigin + (at), 0)).xy, p.mvOffs), p.mvScale)
    const float2 fh = MUL(f, p.rnd2hi);
    float2 mvA, mvB, mvC, qA, qB, qC;
    [branch] if (p.displayMv != 0u)
    {
        // one vector per pixel, no depth: the display-resolution texel the pixel's unjittered centre falls in
        mvA = GMV(clamp(int2(floor(f * p.mvPix)), 0, p.mvMax)); mvB = mvA; mvC = mvA;
        qA = mad(f, p.rnd2hi, mvA); qB = qA; qC = qA;
    }
    else
    {
        // the motion of the pixels with the smallest and the largest depth of 3 x 3, and the pixel's own
        const int2 lo = max(m - 1, 0), hi = min(m + 1, last), dlo = p.depOrigin + lo, dm = p.depOrigin + m, dhi = p.depOrigin + hi;
        const float dc = depthTex.Load(int3(dm, 0)).x;
        float dn = isnan(dc) ? -INF : dc, df = isnan(dc) ? INF : dc;        // (a pixel without a depth keeps its own motion)
        int2 qn = m, qf = m;
#define GSTEP(X, Y) { const float k_ = depthTex.Load(int3(d##X, d##Y, 0)).x; if (k_ < dn) qn = int2(X, Y); if (k_ > df) qf = int2(X, Y); dn = min(dn, k_); df = max(df, k_); }
        GSTEP(lo.x, lo.y) GSTEP(m.x, lo.y) GSTEP(hi.x, lo.y) GSTEP(lo.x, m.y) GSTEP(hi.x, m.y) GSTEP(lo.x, hi.y) GSTEP(m.x, hi.y) GSTEP(hi.x, hi.y)
        const bool flag = p.depthFlag != 0u;
        mvA = GMV(flag ? qf : qn); mvB = GMV(flag ? qn : qf); mvC = GMV(m);
        qA = ADD(mvA, fh); qB = ADD(mvB, fh); qC = ADD(mvC, fh);
    }
    // rounded to binary16 first: the store cuts the rest off
    const uint2 ab16 = h4(float4(mvA, mvB)), c16 = h4(float4(mvC, 0.0, 0.0));
    mvAOut[m] = float4(unhalf(ab16.x), 0.0, 0.0); mvBOut[m] = float4(unhalf(ab16.y), 0.0, 0.0); mvCOut[m] = float4(unhalf(c16.x), 0.0, 0.0);
    // how much the motion changed since the previous frame
    const float2 moved = MUL(mvA, p.hi2rnd), at = clamp(MUL(ADD(ADD(f, p.prevJitter), moved), inv), 0.0, size * inv);
    const float2 dm = MUL(ADD(moved, -MUL(float2(prevMvTex.SampleLevel(prevMvSampler, place21(at), 0.0).xy), p.hi2rnd)), MUL(p.changeScale * 540.0, p.rcpSize.y));
    const float d2 = mad(dm.x, dm.x, dm.y * dm.y);
    const bool reset = p.reset != 0u;
    const float mf = reset ? 0.0 : min(MUL(log2(d2 > 0.0 ? ADD(sqrt(d2), 1.0) : 1.0), 0.6931472) * p.changeGain, MOST);
    // this frame's colour, unlimited where it stands in for a candidate outside the previous result
    const float3 own = MUL(colorTex.Load(int3(p.colOrigin + m, 0)).rgb, e1), c = LDR && any(isnan(own)) ? select(isnan(own), 0.0, min(own, MOST)) : min(compress(own), MOST);
    const float3 cur = select(isnan(own), 0.0, min(c, compress(COLOUR_MOST)));
    // the previous result along the candidates. NVIDIA's kernel computes the fourth position two ways, in the upper and the
    // lower half of a block
    const float2 qD = row < 4u ? mad(centre, p.rnd2hi, mvC) : ADD(MUL(centre, p.rnd2hi), mvC);
#define GOUT(q) (reset || q.x < 0.0 || q.y < 0.0 || q.x > p.hiSize.x || q.y > p.hiSize.y)
    const bool oA = GOUT(qA), oC = GOUT(qC), oB = GOUT(qB), oD = GOUT(qD);
#define GHIST(q) g_hist(halfTex.SampleLevel(halfSampler, place21(q * p.halfInv), 0.0).rgb, e1, r2)
    float3 h0 = GHIST(qA), h1 = GHIST(qC), h2 = GHIST(qB), h3 = GHIST(qD);
    float4 ft = featTex.SampleLevel(featSampler, place21(MUL(MUL(mad(qA, p.rcpHi, MUL(p.prevJitter, p.rcpSize)), size), inv)), 0.0);
    if (oA) { h0 = c; ft = 0.0; }
    if (oC) h1 = c;
    if (oB) h2 = c;
    if (oD) h3 = c;
    o[0] = g_word(cur.r, cur.g, ft.x, ft.y);
    o[1] = g_word(cur.b, h0.r, ft.z, ft.w);
    o[2] = g_word(h0.g, h0.b, h1.r, h1.g);
    o[3] = g_word(h1.b, h2.r, h2.g, h2.b);
    o[4] = g_word(h3.r, h3.g, h3.b, mf);
}
groupshared uint SM[16 * 20];       // the 16 tokens' 4 x 20 features, FP8

[WaveSize(64)] [numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    lanes(group.xy);
    const uint px = lane & 7u, py = lane >> 3, slot = (((py >> 1) * 4u + (px >> 1)) * 4u + (py & 1u) * 2u + (px & 1u)) * 5u, kq = cb / 4u;
    p = params.Load<InputParams>(0u);
    const int2 block = 8 * int2(group.xy) - p.shift;
    {
        uint o[5];
        gather(block + int2(px, py), py, o);
        FOR(k, 5) SM[slot + k] = o[k];
    }
    WAVE_SYNC
    const int2 t = (block >> 1) + int2(col & 3u, col >> 2);
    const bool inside = t.x >= 0 && t.y >= 0 && t.x < p.tok.x && t.y < p.tok.y;
    const uint token = uint(t.y * p.tok.x + t.x);
    // a pixel's 32 slots are one step of the product, rounded after it: the first 16 that are not zero, then the other four,
    // whose weights share a tile with the other pixels'
    uint b[5];
    { FOR(k, 4) b[k] = SM[col * 20u + 5u * k + kq]; b[4] = SM[col * 20u + 5u * kq + 4u]; }
    uint4 w[5];
    { FOR(g, 5) w[g] = w8.Load4(RW4 + 1024u * g); }
    FOR(n, 4)
    {
        const float4 bias = asfloat(w32.Load4(64u * n + 4u * cb));
        const uint rest = WORD(w, 5u * n + 4u);
        float4 y = bias;
        FOR(k, 4) y = r16(mma(kq == k ? rest : 0u, b[4], mma(WORD(w, 5u * n + k), b[k], y)));
        const uint v = pinned(q8(clamp(y, -6.28125, 6.28125)));
        [branch] if (inside) outTokens.Store(token * 64u + cb + 16u * n, v);
    }
}
#else
struct ExpandParams {
    int2 size;
    int tokW;
    uint reset;
    float2 rndOffs, rnd2hi, hiSize, histOffs;
    float sigma, rho;
    float2 renderInv, rcpHi, rcpSize;           // (the last two as in InputParams)
};
ByteAddressBuffer params : register(t0);
Texture2D<float4> motionTex : register(t1);
Texture2D<float4> featTex : register(t2);
SamplerState featSampler : register(s2);
RWTexture2D<float4> featOut : register(u3);
// what the reconstruction reads of a render texel, in binary16 pairs: colour and the first candidate's weight, the other weights
// and two gates; then the third gate and the exponent's factors
#if ROWS_FLOW
globallycoherent RWByteAddressBuffer texels : register(u4);
globallycoherent RWByteAddressBuffer rowsDone : register(u5);
#include "tail64.hlsli"
#else
RWByteAddressBuffer texels : register(u4);
#endif
#include "texels64.hlsli"
ByteAddressBuffer tokens : register(t7);
ByteAddressBuffer w8 : register(t8);            // [5][4] tiles, four side by side
ByteAddressBuffer w32 : register(t9);           // the bias, 16 equal rows of 80
Texture2D<float4> colorTex : register(t10);
ByteAddressBuffer postParams : register(t11);   // the reconstruction's: the colour's origin and exposure
groupshared uint SM[16 * 20];                   // the expansion's values, FP8

float4 sigmoid(float4 v) { return 1.0 / (exp2(v * -1.442695) + 1.0); }
// a value as an RTX card's 8-bit image keeps it
float3 code8(float3 v) { return CODE8(v) * (1.0 / 255.0); }

[WaveSize(64)] [numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    lanes(group.xy);
#if ROWS_FLOW
    group.y += turn.row;
#endif
    const uint px = lane & 7u, py = lane >> 3, slot = (((py >> 1) * 4u + (px >> 1)) * 4u + (py & 1u) * 2u + (px & 1u)) * 5u;
    const ExpandParams p = params.Load<ExpandParams>(0u);
    const PostHead q = postParams.Load<PostHead>(0u);
#if ROWS_FLOW
    {
        // the ring's rows that this block writes over: the reconstruction's rows whose texels they were (post_x64.hlsl `origin`,
        // which may be rounded down to one of them: hence more than the 10)
        const int gone = 8 * int(group.y) - int(turn.texelRows) - 1;
        const float rows = 1.0 / (8.0 * q.hi2rnd.y);
        if (gone + 7 >= 0) rowsWait(turn.rebuilt, turn.blocks.y, max(int(float(gone - 6) * rows), 0), min(int((float(gone) + 10.01) * rows), (q.hiSize.y - 1) >> 3), lane);
        DeviceMemoryBarrierWithGroupSync();
    }
#endif
    const int2 at = 8 * int2(group.xy) + int2(px, py);
    // everything the wave reads, asked for at once: the driver would wait for each load where it is used
    uint b[4];
    uint4 wt[5];
    float4 bias[5];
    {
        const uint2 t = 4u * group.xy + uint2(col & 3u, col >> 2);
        const uint from = (t.y * uint(p.tokW) + t.x) * 64u + cb;
        FOR(k, 4) b[k] = tokens.Load(from + 16u * k);
        FOR(n, 5) { bias[n] = asfloat(w32.Load4(64u * n + 4u * cb)); wt[n] = w8.Load4(RW4 + 1024u * n); }
    }
    const float3 colour = colorTex.Load(int3(q.colOrigin + min(at, p.size - 1), 0)).rgb;
    const float2 motion = motionTex.Load(int3(at, 0)).xy;
    [branch] if (opaqueZero != 0u)
    {
        uint keep = 0u;
        FOR(n, 5) keep ^= asuint(bias[n].x) ^ wt[n].x;
        FOR(k, 4) keep ^= b[k];
        texels.Store2(0u, uint2(keep, asuint(colour.x + colour.y + colour.z + motion.x + motion.y)));
    }
    FOR(n, 5)
    {
        float4 y = bias[n];
        FOR(k, 2) y = r16(k32(y, wt[n][2u * k], b[2u * k], wt[n][2u * k + 1u], b[2u * k + 1u]));
        SM[col * 20u + (4u * n + cb / 4u)] = q8sat(y);
    }
    WAVE_SYNC
    float4 v[5];
    { FOR(k, 5) v[k] = e4(SM[slot + k]); }
    // values: 0, 1, 10 gates; 2..5 feature; 6..9 its blend; 11..13 mix; 14, 15, 16 covariance
    const uint2 s0 = h4(sigmoid(float4(v[0].xy, v[2].z, v[3].z))), s1 = h4(float4(sigmoid(v[3].wwww).x, 0.0, 0.0, 0.0));
    const float4 sg = f32(s0);
    const float sd = f32(s1).x;
    const float3 gates = code8(sg.xyz);
    const float3 m = float3(v[2].w, v[3].xy), ex = exp2(ADD(m, -max(max(m.x, m.y), m.z)) * 1.442695);
    const float3 mix = code8(ex * (1.0 / ADD(ex.z, ADD(ex.x, ex.y))));
    // the texel's extent: its variances, and their covariance by a tanh
    const float dx = MUL(sg.w, p.sigma), dy = MUL(sd, p.sigma), r = MUL(v[4].x, p.rho), r2 = MUL(r, r), ra = abs(r);
    const float far = ra >= 9.0109138 ? 1.0 : mad(1.0 / (exp2(ra * 2.88539) + 1.0), -2.0, 1.0);
    const float near = mad(mad(mad(mad(mad(0.01573968306183815, r2, -0.05230396240949631), r2, 0.13315297663211823), r2, -0.33332768082618713), r2, 0.0), r, r);
    const float corr = ra >= 0.6 ? (r < 0.0 ? -far : far) : near;
    // rounded to f32 (the limit keeps the two roundings apart), then truncated as the image that NVIDIA keeps them in does
    const uint2 cov = pack16(min(float4(dx * dx, dy * dy, MUL(dx, dy) * corr, 0.0), opaque8192));
    // the texel's colour, range-compressed
#if LDR
    const float e1 = 1.0;
#else
    const float e1 = q.expo == 0.0 ? 1.0 : q.expo;
#endif
    const float3 c = MUL(colour, e1), l = compress(select(isnan(c), 0.0, min(c, COLOUR_MOST)));
    const uint2 ta = h4(float4(l, mix.x)), tb = h4(float4(mix.yz, gates.xy)), e = h4(float4(f32(cov).xyz * float3(-0.721325, -0.721325, -1.44265), gates.z));
    const uint2 tc = uint2((e.x >> 16) | (e.y & 0xffff0000u), (e.y & 0xffffu) | (e.x << 16));
    // the recurrent feature: the new value and its reprojected history, NVIDIA's four operations in binary16
    const float2 f = mad(float2(at) + 0.5 - p.rndOffs, p.rnd2hi, motion), size = float2(p.size);
    float4 hist = featTex.SampleLevel(featSampler, place21(MUL(MUL(mad(f, p.rcpHi, MUL(p.histOffs, p.rcpSize)), size), p.renderInv)), 0.0);
    if (p.reset != 0u || f.x < 0.0 || f.y < 0.0 || f.x > p.hiSize.x || f.y > p.hiSize.y) hist = 0.0;
    const uint2 now = tanh16(float4(v[0].zw, v[1].xy)), one = TWICE(0x3C00u), half = TWICE(0x3800u);
    const uint2 gate = add16(mulr16(tanh16(0.5 * float4(v[1].zw, v[2].xy)), half), half);
    const float4 feature = SNORM8(f32(add16(mul16(sub16(one, gate), h4(hist)), mulr16(gate, now))));      // (the sum takes the first product unrounded)
    [branch] if (at.x < p.size.x && at.y < p.size.y)
    {
        const uint i = texelAt(at, p.size.x);
        texels.Store4(16u * i, uint4(ta, tb)); texels.Store2(texelsC(p.size) + 8u * i, tc);
    }
    featOut[at] = feature;      // (past a picture smaller than the image too, where a later, larger one's history may be)
#if ROWS_FLOW
    rowDone(turn.expanded, group.y, lane);
#endif
}
#endif
