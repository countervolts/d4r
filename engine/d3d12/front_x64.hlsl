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
RWTexture2D<float16_t4> mvAOut : register(u7);
RWTexture2D<float16_t4> mvBOut : register(u8);
RWTexture2D<float16_t4> mvCOut : register(u9);
ByteAddressBuffer w8 : register(t10);           // [4][5] tiles, four side by side: 16 of the 20 feature slots of each of a token's four pixels, the other four of all
ByteAddressBuffer w32 : register(t11);          // the bias, 16 equal rows of 64
ByteAddressBuffer noise : register(t12);
RWByteAddressBuffer outTokens : register(u13);  // the tokens, 64 channels
#define HOLD_IN outTokens
static InputParams p;
static uint g_nz;                               // the pixel's noise, for g_word
// a word of FP8 features. NVIDIA's dither adds the noise n = 1 ... 128 to the last bits of the binary16 value's mantissa and drops all but
// the first three. This sum does so with the f32 value: 2^13 n, and 2^12 for binary16's rounding, half of its last place. A value half way
// goes to its even neighbour: where n is odd, the one that reaches the next step of FP8 is odd, and the sum is one less
uint g_word(float a, float b, float c, float d) { return q8(asfloat((asuint(float4(a, b, c, d)) + g_nz) & 0xFFF00000u)); }
#if LDR
float3 g_hist(float3 s, float e1, float r2) { return s; }
#else
// the previous result (range-compressed / 2.45, a code of 10 bits, with the previous exposure) with this frame's
float3 g_hist(float3 s, float e1, float r2) { return compress(MUL(MUL(expandColour(MUL(s, 2.45)), r2), e1)); }
#endif

// whether no pixel of the 8 x 8 from `origin` on is mirrored into the picture, and all lie a texel inside it: so most do
bool gatherWithin(int2 origin) { return and(all(origin >= 1), all(origin + 8 <= p.size - 1)); }
// the features of the lane's pixel `raw` (mirrored into the picture), four a word, without the slots that are always zero: slots 0-3,
// 4-7, 8 9 12 13, 16 17 20 21, 24 25 28 29. within: gatherWithin() of the 8 x 8 that the lanes have; upper: the pixel lies in the
// upper half of the input stage's block, 8 rows from a multiple of 8 less the shift on
void gather(const int2 raw, const bool within, const bool upper, out uint o[5])
{
    const int2 last = p.size - 1;
    int2 m = raw;
    uint n = (uint(raw.y) << 4 & 0xf0u) | (uint(raw.x) & 15u);
    [branch] if (!within) { const int2 a = abs(raw); m = min(a, 2 * last - a); n = (uint(a.y) << 4 & 0xf0u) | (uint(a.x) & 15u); }
    const float2 centre = float2(m) + 0.5, f = centre - p.jitter, size = float2(p.size), inv21 = p.renderInv * 2097152.0;
    const uint nz = uint(noise.Load<uint16_t>(2u * n + (p.frame << 9)));
#define GMV(at) MUL(ADD(motionTex.Load(int3(at, 0)).xy, p.mvOffs), p.mvScale)
    const float2 fh = MUL(f, p.rnd2hi);
    float2 mvA, mvB, mvC, qA, qB, qC;
    [branch] if (p.displayMv != 0u)
    {
        // one vector per pixel, no depth: the display-resolution texel the pixel's unjittered centre falls in
        mvA = GMV(p.mvOrigin + clamp(int2(floor(f * p.mvPix)), 0, p.mvMax)); mvB = mvA; mvC = mvA;
        qA = mad(f, p.rnd2hi, mvA); qB = qA; qC = qA;
    }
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
        // (a pixel without a depth keeps its own motion: of a limit and no number the limit is taken, which no neighbour passes)
        float dn = max(dc, asfloat(0xff800000u | opaqueZero)), df = min(dc, asfloat(0x7f800000u | opaqueZero));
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
        qA = ADD(mvA, fh); qB = ADD(mvB, fh); qC = ADD(mvC, fh);
    }
    // rounded to binary16
    const uint2 ab16 = h4(float4(mvA, mvB)), c16 = h4(float4(mvC, 0.0, 0.0));
    mvAOut[m] = half4(halves(ab16.x), 0.0h, 0.0h); mvBOut[m] = half4(halves(ab16.y), 0.0h, 0.0h); mvCOut[m] = half4(halves(c16.x), 0.0h, 0.0h);
    // where the pixel was in the previous frame's motion, this frame's colour, the last feature image's texel, and the previous result along
    // the candidates. NVIDIA's kernel computes the fourth position two ways, in the upper and the lower half of a block
#define GPLACE(v) (floor(v) * (1.0 / 2097152.0))        // place21 (rtx_texture.hlsli) of a position times 2^21
    const float2 moved = MUL(mvA, p.hi2rnd), at = clamp(MUL(ADD(ADD(f, p.prevJitter), moved), inv21), 0.0, (size * p.renderInv) * 2097152.0);
    const float2 was = float2(prevMvTex.SampleLevel(prevMvSampler, GPLACE(at), 0.0).xy);
    const float3 colour = colorTex.Load(int3(p.colOrigin + m, 0)).rgb;
    const float2 qD = upper ? mad(centre, p.rnd2hi, mvC) : ADD(MUL(centre, p.rnd2hi), mvC);
    float4 ft = featTex.SampleLevel(featSampler, GPLACE(MUL(MUL(mad(qA, p.rcpHi, MUL(p.prevJitter, p.rcpSize)), size), inv21)), 0.0);
#define GTEXEL(q) halfTex.SampleLevel(halfSampler, place21(q * p.halfInv), 0.0).rgb
    const float3 t0 = GTEXEL(qA), t1 = GTEXEL(qC), t2 = GTEXEL(qB), t3 = GTEXEL(qD);
    HOLD(keep ^= nz ^ asuint(was.x) ^ asuint(colour.x) ^ asuint(ft.x) ^ asuint(t0.x) ^ asuint(t1.x) ^ asuint(t2.x) ^ asuint(t3.x);)       // (all asked for at once)
    const uint n13 = (nz & 0xfe00u) << 4;       // 2^13 (n - 1)
    g_nz = n13 + 0x2fffu + ((n13 >> 13) & 1u);
    // how much the motion changed since the previous frame (NaN: not at all)
    const float2 dm = MUL(ADD(moved, -MUL(was, p.hi2rnd)), MUL(p.changeScale * 540.0, p.rcpSize.y));
    float mf = min(max(MUL(log2(ADD(sqrt(mad(dm.x, dm.x, dm.y * dm.y)), 1.0)), 0.6931472), 0.0) * p.changeGain, MOST);
    const float e1 = p.expo == 0.0 ? 1.0 : p.expo, r2 = 1.0 / (p.expoPrev == 0.0 ? 1.0 : p.expoPrev);
    const float3 own = MUL(colour, e1);
    float3 cur = min(compress(own), LDR ? MOST : compress(COLOUR_MOST));
    float3 h0 = g_hist(t0, e1, r2), h1 = g_hist(t1, e1, r2), h2 = g_hist(t2, e1, r2), h3 = g_hist(t3, e1, r2);
    // Usually every position lies in the previous picture and every colour is a number: one test of the wave
    const float2 least = min(min(qA, qB), min(qC, qD)), most = max(max(qA, qB), max(qC, qD)) - p.hiSize;
    const float beyond = max(max(most.x, most.y), -min(least.x, least.y));
    const bool reset = p.reset != 0u;
    [branch] if (or(reset, WaveActiveAnyTrue(!(mad(own.x + own.y + own.z, asfloat(opaqueZero), beyond) <= 0.0))))
    {
        // (this frame's colour, unlimited, stands in for a candidate outside of the previous result)
        const float3 c = LDR && any(isnan(own)) ? select(isnan(own), 0.0, min(own, MOST)) : min(compress(own), MOST);
#define GOUT(q) (reset || q.x < 0.0 || q.y < 0.0 || q.x > p.hiSize.x || q.y > p.hiSize.y)
        cur = select(isnan(own), 0.0, cur);
        if (GOUT(qA)) { h0 = c; ft = 0.0; }
        if (GOUT(qC)) h1 = c;
        if (GOUT(qB)) h2 = c;
        if (GOUT(qD)) h3 = c;
        if (reset) mf = 0.0;
    }
    o[0] = g_word(cur.r, cur.g, ft.x, ft.y);
    o[1] = g_word(cur.b, h0.r, ft.z, ft.w);
    o[2] = g_word(h0.g, h0.b, h1.r, h1.g);
    o[3] = g_word(h1.b, h2.r, h2.g, h2.b);
    o[4] = g_word(h3.r, h3.g, h3.b, mf);
}
groupshared uint SM[64 * 5];        // the pixels' features, FP8

[WaveSize(64)] [numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    lanes(group.xy);
    p = params.Load<InputParams>(0u);
    const int2 block = 8 * int2(group.xy) - p.shift;
    {
        uint o[5];
        gather(block + int2(lane & 7u, lane >> 3), gatherWithin(block), lane < 32u, o);
        const uint to = mul24(lane, 20u);
        FOR(k, 5) SM[(to >> 2) + k] = o[k];
    }
    WAVE_SYNC
    // a pixel's 32 slots are one step of the product, rounded after it: the first 16 that are not zero, then the other four,
    // whose weights share a tile with the other pixels'
    uint b[4], rest[4];
    {
        static const uint PIXEL[4] = {0u, 5u, 40u, 45u};        // a token's four pixels, from the first one's words
        const uint first = (lane & 12u) * 80u + (lane & 3u) * 40u, word = first + (((lane & 16u) >> 1) | ((lane & 32u) >> 3));
        FOR(k0, 4) b[k0] = SM[(word >> 2) + PIXEL[k0]];
        FOR(k1, 4) rest[k1] = select((lane >> 4) == (k1 >> 1 | (k1 & 1u) << 1), SM[(first >> 2) + PIXEL[k1] + 4u], 0u);     // (its k is cb / 4)
    }
    // (all asked for at once: the driver would wait for each bias where it is used)
    uint4 w[5];
    float4 bias[4];
    { FOR(g, 5) w[g] = w8.Load4(RW4 + 1024u * g); }
    { FOR(n, 4) bias[n] = asfloat(w32.Load4(64u * n + 4u * cb)); }
    HOLD(FOR(g, 5) keep ^= w[g].x; FOR(n, 4) keep ^= asuint(bias[n].x);)
    uint v[4];
    FOR(n, 4)
    {
        float4 y = bias[n];
        FOR(k, 4) y = r16(mma(WORD(w, 5u * n + 4u), rest[k], mma(WORD(w, 5u * n + k), b[k], y)));
        v[n] = q8(clamp(y, -6.28125, 6.28125));
    }
    const int2 t0 = block >> 1;                 // the block's first token
    const uint at = (mul24(col & 12u, 16u * uint(p.tok.x)) + 64u * (col & 3u) + cb) + 64u * uint(t0.y * p.tok.x + t0.x);
    [branch] if (and(all(t0 >= 0), all(t0 + 4 <= p.tok))) { FOR(n, 4) outTokens.Store(at + 16u * n, v[n]); }
    else
    {
        const int2 t = t0 + int2(col & 3u, col >> 2);
        FOR(n, 4) v[n] = pinned(v[n]);
        if (t.x >= 0 && t.y >= 0 && t.x < p.tok.x && t.y < p.tok.y) FOR(n, 4) outTokens.Store(at + 16u * n, v[n]);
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
groupshared uint SM[64 * 5];                    // the expansion's values, FP8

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
    const int2 corner = 8 * int2(group.xy), at = corner + int2(lane & 7u, lane >> 3);
    const bool whole = all(corner + 8 <= p.size);       // no pixel of the block lies beyond the picture's edge
    // everything the wave reads, asked for at once: the driver would wait for each load where it is used
    uint b[4];
    uint4 wt[5];
    float4 bias[5];
    {
        // the lane's part of its token's address, a product of 24 bits, and the group's, which all lanes share
        const uint from = ((lane & 12u) * ((uint(p.tokW) << 4) & 0xffffffu) + (64u * (lane & 3u) + cb)) + 256u * (group.y * uint(p.tokW) + group.x);
        FOR(k, 4) b[k] = tokens.Load(from + 16u * k);
        FOR(n, 5) { bias[n] = asfloat(w32.Load4(64u * n + 4u * cb)); wt[n] = w8.Load4(RW4 + 1024u * n); }
    }
    int2 lit = at;
    [branch] if (!whole) lit = min(at, p.size - 1);
    const float3 colour = colorTex.Load(int3(q.colOrigin + lit, 0)).rgb;
    const float2 motion = motionTex.Load(int3(at, 0)).xy;
    [branch] if (opaqueZero != 0u)
    {
        uint keep = 0u;
        FOR(n, 5) keep ^= asuint(bias[n].x) ^ wt[n].x;
        FOR(k, 4) keep ^= b[k];
        texels.Store2(0u, uint2(keep, asuint(colour.x + colour.y + colour.z + motion.x + motion.y)));
    }
    uint v[5];
    float squares = 0.0;
    FOR(n, 5)
    {
        float4 y = bias[n];
        FOR(k, 2) y = r16(k32(y, wt[n][2u * k], b[2u * k], wt[n][2u * k + 1u], b[2u * k + 1u]));
        v[n] = q8(y);
        FOR(i, 4) squares = mad(y[i], y[i], squares);
    }
    // (FP8 ends at 448, and a limit takes two instructions' time a value: the sum of the squares shows that none needs it)
    [branch] if (WaveActiveAnyTrue(!(squares <= 448.0 * 448.0))) FOR(n1, 5) v[n1] = limited(v[n1]);
    // A pixel's five words lie at 20 bytes times its lane. Of a token's twenty the first ten belong to the pixels of two lanes side by side,
    // the others to those a row of eight lanes further, 120 bytes more: a lane's third word lies on either side
    {
        const uint high = (lane & 16u) >> 1, word = high | ((lane & 32u) >> 3), to = (lane & 12u) * 80u + ((lane & 3u) * 40u + word), mid = high * 15u + to;
        SM[to >> 2] = v[0]; SM[(to >> 2) + 4u] = v[1]; SM[(mid >> 2) + 8u] = v[2]; SM[(to >> 2) + 42u] = v[3]; SM[(to >> 2) + 46u] = v[4];
    }
    WAVE_SYNC
    float4 x[5];
    { const uint from = mul24(lane, 20u); FOR(k, 5) x[k] = e4(SM[(from >> 2) + k]); }
    // values: 0, 1, 10 gates; 2..5 feature; 6..9 its blend; 11..13 mix; 14, 15, 16 covariance
    const float3 gates = code8(r16(sigmoid(float4(x[0].xy, x[2].z, 0.0))).xyz);
    const float3 m = float3(x[2].w, x[3].xy), ex = exp2(ADD(m, -max(max(m.x, m.y), m.z)) * 1.442695);
    const float3 mix = code8(ex * (1.0 / ADD(ex.z, ADD(ex.x, ex.y))));
    // the texel's extent: its variances, and their covariance by a tanh. Beyond 9.0109138 that is one: a line which gets there above it
    const uint s = h4(float4(sigmoid(x[3].zwzw).xy, 0.0, 0.0)).x;
    const float dx = MUL(f16tof32(s), p.sigma), dy = MUL(f16tof32(s >> 16), p.sigma), r = MUL(x[4].x, p.rho), r2 = MUL(r, r), ra = abs(r);
    const float far = max(mad(1.0 / (exp2(ra * 2.88539) + 1.0), -2.0, 1.0), saturate(ra - asfloat(0x41002cb4u)));
    const float near = mad(mad(mad(mad(mad(0.01573968306183815, r2, -0.05230396240949631), r2, 0.13315297663211823), r2, -0.33332768082618713), r2, 0.0), r, r);
    const float corr = select(ra >= 0.6, asfloat((asuint(far) & 0x7fffffffu) | (asuint(r) & 0x80000000u)), near);
    // rounded to f32 (the limit keeps the two roundings apart), then truncated as the image that NVIDIA keeps them in does
    const float3 cov = min(float3(dx * dx, dy * dy, MUL(dx, dy) * corr), opaque8192);
    const uint cov2 = f32tof16(cov.x) | (f32tof16(cov.y) << 16);
    // the texel's colour; the recurrent feature's place in the previous picture, and its history there
#if LDR
    const float e1 = 1.0;
#else
    const float e1 = q.expo == 0.0 ? 1.0 : q.expo;
#endif
    const float3 raw = MUL(colour, e1);
    float3 c = min(raw, COLOUR_MOST);
    const float2 f = mad(float2(at) + 0.5 - p.rndOffs, p.rnd2hi, motion), size = float2(p.size);
    float4 hist = featTex.SampleLevel(featSampler, place21(MUL(MUL(mad(f, p.rcpHi, MUL(p.histOffs, p.rcpSize)), size), p.renderInv)), 0.0);
    // Usually that place lies inside and the colour is a number: one test of the wave
    const float beyond = max(max(f.x - p.hiSize.x, f.y - p.hiSize.y), -min(f.x, f.y));
    [branch] if (or(p.reset != 0u, WaveActiveAnyTrue(!(mad(raw.x + raw.y + raw.z, asfloat(opaqueZero), beyond) <= 0.0))))
    {
        c = select(isnan(raw), 0.0, c);
        if (p.reset != 0u || f.x < 0.0 || f.y < 0.0 || f.x > p.hiSize.x || f.y > p.hiSize.y) hist = 0.0;
    }
    // the texel in binary16: the colour range-compressed, the weights, the gates, the exponent's factors
    const float3 l = compress(c), k = float3(unhalf(cov2), f16tof32(f32tof16(cov.z))) * float3(-0.721325, -0.721325, -1.44265);
    const uint2 ta = h4(float4(l, mix.x)), tb = h4(float4(mix.yz, gates.xy)), tc = h4(float4(k.y, gates.z, k.z, k.x));
    // the feature: the new value and its reprojected history, NVIDIA's four operations in binary16
    const uint2 now = pack16(tanhCut(float4(x[0].zw, x[1].xy))), one = TWICE(0x3C00u), half = TWICE(0x3800u);
    const uint2 gate = add16(mul16(pack16(tanhCut(0.5 * float4(x[1].zw, x[2].xy))), half), half);
    const uint2 sum = add16(mul16(sub16(one, gate), h4(hist)), mulr16(gate, now));      // (the sum takes the first product unrounded)
    const float4 feature = trunc(float4(unhalf(sum.x), unhalf(sum.y)) * 2048.0) * (0.99999904632568359375 / 2048.0);      // (SNORM8)
    {
        // 16 bytes times texelAt's number: the lane's part, a product of 24 bits, and the block's
        const uint i = ((lane & 56u) * ((uint(p.size.x) << 1) & 0xffffffu) + 16u * (lane & 7u)) + 16u * texelAt(corner, p.size.x), iC = (i >> 1) + texelsC(p.size);
        [branch] if (whole) { texels.Store4(i, uint4(ta, tb)); texels.Store2(iC, tc); }
        else if (at.x < p.size.x && at.y < p.size.y) { texels.Store4(i, uint4(ta, tb)); texels.Store2(iC, tc); }
    }
    featOut[at] = feature;      // (past a picture smaller than the image too, where a later, larger one's history may be)
#if ROWS_FLOW
    rowDone(turn.expanded, group.y, lane);
#endif
}
#endif
