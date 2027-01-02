// Preset K's output stage with every rounding that NVIDIA's code has, on 64-lane waves of AMD's D3D12 driver for RDNA 4: the
// arithmetic of ../output_k.comp's accuracy build, the bindings, head (the compact one) and history formats of its D3D12 build.
//   - a wave is 8 x 8 pixels in Morton order: four neighbouring lanes are 2 x 2 pixels, which is what the texture units
//     take at once and what the "bright" exchange needs
//   - NVIDIA filters the current frame in binary16. Single binary16 operations issue on both vector units of a 64-lane wave as
//     f32 ones do, and exp2 of a binary16 value is exactly rounded for all that the filter takes. Conversions from f32 truncate
//     in D3D12, so they go through AGS (h4), which rounds to the nearest
//   - the driver fuses and reorders plain sums and products: MUL and ADD keep a rounding
//   - what few waves need (the picture's edge, a texel beyond binary16, a history of more than 0.99) has branches of its own, which keep
//     to the reference's very steps, and what many waves do without (taps that weigh nothing, a choice that all pixels make alike) is left
//     out of those waves
//   - the kernels' tables come with what a pixel would work out of its entry (../k_frame.h, kPreparedTables)
#define ROUNDED 1
#include "w64.hlsli"
#include "nearest_k.hlsli"
#define MUL(a, b) mad(a, b, asfloat(opaqueZero))
#define ADD(a, b) mad(a, opaqueOne, b)
#define SUB(a, b) mad(b, -opaqueOne, a)
#ifndef LDR
#define LDR 0
#endif
#ifndef K_CHAIN
#define K_CHAIN 0           // 1 (output_k*_chain.dxil): no barrier behind the network
#endif
#ifndef LIN_BLEND
#define LIN_BLEND 0.0
#endif
struct Params
{
    float2 out2rnd, rndOffs, near2rnd, sub2rnd, out2tok, mvScale, mvOffs, invOut, invOutValid;
    int2 colOrigin, colMax, depOrigin, depMax, mvOrigin, mvMax, outOrigin, outSize;
    int tokW, tokH;
    uint flags;
    float expo, expoRatio, sharp, minAlpha, alphaThr, lutScale, kA, kB, c184, c186;
};
ByteAddressBuffer p_buf : register(t0);
Texture2D<float4> colorTex : register(t1);
Texture2D<float16_t4> histTex : register(t2);   SamplerState histS : register(s2);    // (filtered in binary16, as an RTX card does)
Texture2D<float16_t2> hiresTex : register(t3);  SamplerState hiresS : register(s3);
Texture2D<float4> motionTex : register(t4);
ByteAddressBuffer nearest_b : register(t5);     // which texel has a pixel's motion (nearest_k.hlsli)
RWTexture2D<float2> histOut : register(u6);
RWTexture2D<half4> hiresOut : register(u7);     // (two components; with half2 the driver fills the others by a copy first)
#if OUTPUT_RGB10
RWTexture2D<unorm float4> finalOut : register(u9);
#define LAST_CODE 1023.0
#else
RWTexture2D<float4> finalOut : register(u9);
#define LAST_CODE ((p.flags & 0x2000u) != 0u ? 255.0 : 0.0)        // (FrameFlagOutput8)
#endif
#if K_CHAIN
globallycoherent RWByteAddressBuffer flags_b : register(u16), head_b : register(u18);
ByteAddressBuffer seen_b : register(t17);       // (the flags once more: see waitForTokens())
#else
ByteAddressBuffer head_b : register(t10);
#endif
StructuredBuffer<uint4> lut_e : register(t11);
Texture2D<float16_t4> histCgTex : register(t12); SamplerState histCgS : register(s12);
Texture2D<float16_t4> histATex : register(t13);  SamplerState histAS : register(s13);
RWTexture2D<float> histCgOut : register(u14);
RWTexture2D<float> histAOut : register(u15);
static Params p;
static bool lit, beyond, every;                 // in the group's texels: a luma of 0.79 and more; one that binary16 or the compression does not have; one that is not finite
static float litAt;                             // from which luma on a wave looks closer
static float above;                             // 2^23, in a register of the scalar unit (the driver does not know it)
static bool inside;                             // no texel that the group reads lies beyond the picture's edge, which begins at its texture's first texel
// The stage waits for memory longer than it computes. What no earlier read decides is asked for first, and while that is under way the stage
// does what does not need it. The driver moves a read down to its use, but not past a branch that reads it: HOLD is one that is never taken,
// which the driver cannot know.
// Until all is asked for a wave should go before those that compute: the driver raises its priority at the start and lowers it behind the first
// load outside of every loop with about a hundred vector instructions in one piece behind it. Here that is the load of the kernels' table,
// the last one, as long as no HOLD cuts the arithmetic behind it too early, and no texel of the footprint is loaded in a loop
#define HOLD(x) [branch] if (opaqueZero != 0u) { uint keep = 0u; x histAOut[uint2(0u, 0u)] = asfloat(keep); }

#define ROW 24
// The footprint of the current frame, ROW texels per row: binary16 compressed Y, Co | Cg, alpha; from TILE on once more with rows
// and columns exchanged (Y, Co alone), so that the taps of a row of the filter lie side by side in either direction
#define TILE (ROW * ROW)
// The last 2 KB are not used: 11 KB a group keep a compute unit at five groups. Registers would allow six, which wait for the card's memory
// and for each other (up to 2 % longer); with four the stage takes up to 6 % longer
groupshared uint tileC[2 * (2 * TILE + 256)];
// What the waves found in their texels, the greatest of these marks on top of a number of the wave's own: without any, marks[0] * marks[1] + marks[2] + marks[3] < 0
groupshared float marks[4];
#define MARK_LIT 4.0
#define MARK_BEYOND 1024.0
#define MARK_INFINITE 1048576.0
// A texel's place in there is worked out in f32, in bytes and above 2^23, where the last place is one byte
#define PLACE(x) ((asuint(x) & 0xFFF8u) >> 2)

static const float KNEE = asfloat(0x3F7FBE88u), INF = asfloat(0x7F800000u);      // KNEE: the compressed luma of 1000
#if LDR
float4 compress4(float4 L) { return L; }
float4 expand4(float4 v) { return v; }
float expandK(float v) { return 1.0; }
float4 linExpand(float4 v) { const float4 c = saturate(v); return c / (1.02 - c); }
float4 linCompress(float4 L) { return (1.02 * L) / (1.0 + L); }
#else
// L * compressK(L): Reinhard below 1000, logarithmic above; a wave without any luma that high takes the first alone
float4 rcp4(float4 v) { return 1.0 / v; }
float4 compressLog(float4 L) { return MUL(ADD(MUL(MUL(log2(mad(L, 9.0, 1.0)), asfloat(0x3F317218u)), asfloat(0x3DE38E39u)), asfloat(0xBC4FAE29u)), 1.0 / L); }
float4 expandLog(float4 v) { return MUL(SUB(exp2(MUL(MUL(ADD(v, asfloat(0x3C4FAE29u)), 9.0), asfloat(0x3FB8AA3Bu))), 1.0), 1.0 / MUL(v, 9.0)); }
float4 compressK4(float4 L)
{
    [branch] if (WaveActiveAllTrue(all(L < 1000.0))) return rcp4(L + 1.0);
    return select(L < 1000.0, rcp4(L + 1.0), compressLog(L));
}
float4 expandK4(float4 v)
{
    [branch] if (WaveActiveAllTrue(all(v < KNEE))) return rcp4(1.0 - v);
    return select(v < KNEE, rcp4(1.0 - v), expandLog(v));
}
float expandK(float v) { return expandK4(v.xxxx).x; }
float4 compress4(float4 L) { return MUL(L, compressK4(L)); }
float4 expand4(float4 v) { return MUL(v, expandK4(v)); }
#define linExpand expand4
#define linCompress compress4
#endif
// to the nearest, halves away from zero (0x3EFFFFFF: the float below 0.5, which itself has to become 0)
float2 roundHalfAway(float2 x) { return trunc(x + asfloat((asuint(x) & 0x80000000u) | 0x3EFFFFFFu)); }
int2 clampOrigin(int2 v, int2 origin, int2 hi) { return clamp(v + origin, origin, hi); }
half4 halves4(uint2 v) { return half4(halves(v.x), halves(v.y)); }
uint pack2(half2 v) { const uint16_t2 b = asuint16(v); return uint(b.x) | (uint(b.y) << 16); }
uint2 words(uint i) { return uint2(tileC[i], tileC[i + 1u]); }
// A conversion takes the product or sum before it in one instruction with one rounding; the reference rounds that to f32 first
float2 once(float2 v) { return max(v, -65504.0); }
float4 once(float4 v) { return max(v, -65504.0); }
// The same for a number of the whole group, on the scalar unit (AGS converts on the vector unit); for results of 2^-14 or more
half near16(float v)
{
    const uint b = asuint(v), r = (b & 0x7fffffffu) + 0xfffu + ((b >> 13) & 1u);
    return asfloat16(uint16_t(((b >> 16) & 0x8000u) | ((r >> 13) - 0x1c000u)));
}
// a binary16 result to f32: the driver takes a multiply-add whose result is only widened in f32, without its rounding
float4 wide(half4 v) { return mad(float4(v), opaqueOne, 0.0); }
float2 wide(half2 v) { return mad(float2(v), opaqueOne, 0.0); }
float wide(half v) { return mad(float(v), opaqueOne, 0.0); }

// ---------------------------------------------------------------- the texels under the group's pixels
// 1 / v to 2^-16 or better, on the scalar unit (the driver takes a division to the vector unit)
float inverse(float v)
{
    float r = asfloat(0x7EF127EAu - asuint(v));
    r = r * mad(-v, r, 2.0);
    return r * mad(-v, r, 2.0);
}
// at, exchanged: the places of the first one in shared memory
struct Footprint { float width, row, last, at, exchanged; float2 from; };
Footprint footprint(int2 g0, int2 g1, int2 t0)
{
    Footprint g;
    const int2 size = g1 - g0 + 1, d = g0 - t0;
    g.width = float(size.x); g.row = inverse(g.width); g.last = float(size.x * size.y - 1); g.from = float2(g0 + p.colOrigin);
    g.at = float(8388608 + 8 * (d.y * ROW + d.x)); g.exchanged = float(8388608 + 8 * (TILE + d.x * ROW + d.y));
    return g;
}
// The column and row of texel i, which the group's lanes take in turn; behind the last one come copies of it
float2 cell(Footprint g, float i)
{
    const float r = g.row, n = min(i, g.last), row = floor(mad(n, r, 0.5 * r));       // n / width, n % width
    return float2(mad(row, -g.width, n), row);
}
float4 texelOf(Footprint g, float2 at)
{
    float2 from = at + g.from;
    [branch] if (!inside) from = clamp(from, float2(p.colOrigin), float2(p.colMax));
    return colorTex.Load(int3(int2(from), 0));
}
// LIT: a luma that is less than 0.7998 in the tile; HIGH: what has other formulas; BEYOND: what the tile may hold as an infinite one or as the lowest number
#if LDR
#define LIT 0.79
#define HIGH 65504.0
#define BEYOND 65504.0
#else
#define LIT 3.9
#define HIGH 1000.0
#define BEYOND 1e37
#endif
void put(Footprint g, float2 at, float4 c, inout float mark)
{
    const float3 rgb = max(c.rgb, 0.0);
    // (the sums times 4, 2 and 4, exactly: the exposure takes the factors)
    const float L = MUL(0.25 * p.expo, ADD(mad(rgb.g, 2.0, rgb.r), rgb.b));
    const float co = MUL(0.5 * p.expo, rgb.r - rgb.b), cg = MUL(0.25 * p.expo, SUB(mad(rgb.g, 2.0, -rgb.r), rgb.b));
    float3 v;                           // (rounded behind both branches: there the driver cannot fold a product into its conversion)
    bool high = false;
    [branch] if (WaveActiveAnyTrue(!(L < litAt))) { mark = max(mark, MARK_LIT); high = WaveActiveAnyTrue(!(L < (litAt < 0.0 ? litAt : HIGH))); }
#if LDR
    v = float3(L, co, cg);
#endif
    [branch] if (high)
    {
        const float r4 = 0.25 * rgb.r;
        const float L = MUL(p.expo, mad(rgb.b, 0.25, mad(rgb.g, 0.5, r4)));
        const float co = MUL(p.expo, mad(rgb.b, -0.5, 0.5 * rgb.r)), cg = MUL(p.expo, mad(rgb.b, -0.25, mad(rgb.g, 0.5, -r4)));
        const bool infinite = !(L < INF);
#if LDR
        v = float3(L, co, cg);
#else
        const float k = select(L < 1000.0, 1.0 / (L + 1.0), compressLog(L.xxxx).x);
        v = select(infinite, asfloat(0x7FC00000u).xxx, max(float3(L * k, co * k, cg * k), -65504.0));        // (compressed: not a number)
#endif
        [branch] if (WaveActiveAnyTrue(!(L < (litAt < 0.0 ? litAt : BEYOND)))) mark = WaveActiveAnyTrue(infinite) ? MARK_INFINITE : max(mark, MARK_BEYOND);
    }
#if !LDR
    else v = float3(L, co, cg) * (1.0 / (L + 1.0));
#endif
#if LDR
    const uint2 stored = h4(float4(v, c.a));
#else
    const uint2 stored = h4(float4(v, max(c.a, -65504.0)));         // (an alpha that is not a number: the lowest)
#endif
    const uint to = PLACE(mad(at.y, 8.0 * ROW, mad(at.x, 8.0, g.at)));
    tileC[to] = stored.x; tileC[to + 1u] = stored.y;
    tileC[PLACE(mad(at.x, 8.0 * ROW, mad(at.y, 8.0, g.exchanged)))] = stored.x;
}

// ---------------------------------------------------------------- where a pixel was
// a pixel's place in the render-size texels (or the output's, where motion has that size), to be rounded to the nearest, halves away from zero
float2 ownPlace(float2 pc)
{
    const bool displayMv = (p.flags & 4u) != 0u;
    return mad(pc, displayMv ? float2(1.0, 1.0) : p.near2rnd, displayMv ? float2(-0.5, -0.5) : p.rndOffs);
}
// (without the negative side of that rounding: a texel before the first is the first)
int2 ownTexel(float2 own)
{
    float2 from = own + asfloat(0x3EFFFFFFu);
    [branch] if (!inside) from = trunc(clamp(from, 0.0, float2(p.mvMax - p.mvOrigin))) + float2(p.mvOrigin);
    return int2(from);
}
// the nearest diagonal depth neighbour, as the input stage chose it
uint subBlock(uint index) { return ((index >> 2) & 1u) | ((index >> 3) & 2u) | ((index >> 1) & 4u) | ((index >> 2) & 8u); }
int2 neighbourTexel(float2 own, uint2 block, uint quadrant, uint index)
{
    const uint code = uint(nearest_b.Load<uint16_t>(nearestCodes(block, uint(p.tokW)) + (quadrant * 16u + subBlock(index)) * 2u)) >> ((index & 3u) * 4u);
    return clampOrigin(int2(roundHalfAway(own)) + int2(code & 3u, (code >> 2) & 3u) - 1, p.mvOrigin, p.mvMax);
}
// The place in memory of the network's outputs for a pixel's 2 x 2 sub-block: the order of a token's sub-blocks and of two tokens side by side, in bytes,
// from bits 2 to 4 of the lane, which are x in the token, y in the token and x of the token. Bit 5: the next row of tokens
uint headAt(uint2 corner, uint index)
{
    const uint2 token = corner >> 2;
    const uint tokW = uint(p.tokW) & 0x3fffu;
    return (index & 32u) * tokW + (((uint(int(0xB192A080u) >> (index & 0x1cu))) & 0x38u) | ((token.y & 0x7ffu) * tokW * 32u + token.x * 32u));
}

// ---------------------------------------------------------------- the luma history
// The filter of one axis around a fraction t: Catmull-Rom taps, whose sharpened part is added to a bilinear pair, in the
// reference's six terms with their roundings
struct Axis { float mid, split; float4 s; };
Axis axis(float t)
{
    // (half of a number is exact: it goes into the next sum or product)
    const float t2 = MUL(t, t), t3 = MUL(t2, t);
    const float w0 = mad(ADD(t, t3), -0.5, t2), w1 = ADD(SUB(MUL(t3, 1.5), MUL(t2, 2.5)), 1.0), twice3 = SUB(t3, t2);
    const float w2 = mad(twice3, -0.5, SUB(SUB(1.0, w0), w1));
    Axis a;
    a.mid = MUL(w1, 1.0 / ADD(w1, w2)); a.split = SUB(1.0, a.mid);
    a.s = float4(MUL(p.sharp, w0), MUL(p.sharp, SUB(w1, a.mid)), MUL(p.sharp, SUB(w2, a.split)), MUL(0.5 * p.sharp, twice3));
    return a;
}
// (the sharpened taps are saturated: s0 ... s3 are a ... d in [0, 1])
float pass6(float b, float c, float s0, float s1, float s2, float s3, Axis w)
{
    return mad(s3, w.s.w, mad(s2, w.s.z, mad(s1, w.s.y, mad(s0, w.s.x, mad(b, w.mid, MUL(c, w.split))))));
}
// Its filter at the four sub-pixels: 5 x 5 stored values around them, 2 x 2 results in the rows' order. A row's two results, and the ranges of the
// two pairs in its middle. The first pass takes its taps saturated, which only a luminance above 1000 (stored above 1) needs
float2 firstPass(float t[5], Axis w, bool clamped)
{
    float s[5];
    [unroll] for (uint c = 0; c < 5; ++c) s[c] = clamped ? saturate(t[c]) : t[c];
    return float2(pass6(t[1], t[2], s[0], s[1], s[2], s[3], w), pass6(t[2], t[3], s[1], s[2], s[3], s[4], w));
}
float4 secondPass(float2 R[5], Axis w, float4 least, float4 most)
{
    float2 Rs[5];
    { [unroll] for (uint r = 0; r < 5; ++r) Rs[r] = saturate(mad(R[r], opaqueOne, 0.0)); }
    float4 H;
    [unroll] for (uint s = 0; s < 4; ++s)
    {
        const uint y = s >> 1, c = s & 1;
        H[s] = max(min(pass6(R[y + 1][c], R[y + 2][c], Rs[y][c], Rs[y + 1][c], Rs[y + 2][c], Rs[y + 3][c], w), most[s]), least[s]);
    }
    return H;
}
// A texel holds two values of a row, and 2 x 2 texels' first or second ones come in one read. a, b, c: the values 0 and 2, 1 and 3, 4 of two rows
// (the first row's in .y, its left one in the upper half; the second row's in .x, its left one in the lower half)
// red: the first values of texels 1 and 2, green: the second ones of 0 and 1; third: of texels 0 and 1 the first ones, or the second ones of 1 and 2
// where the first stored value is its texel's second one (odd). All the same registers for both, so that nothing is copied, for which the stage
// would have to wait here
struct Around { uint2 green[3], red[3], third[3]; };
uint2 pairs(half4 v) { return uint2(pack2(v.xy), pack2(v.zw)); }
// from: one more than the first value's number in its row, and than the first row's. The places lie a quarter of a texel beside the corner between
// four texels, to the one side or to the other, or on it, as the first value is its texel's first or second one
Around around(float2 from, bool odd)
{
    const float2 ts = 0.5 * p.invOut;
    const float u0 = mad(from.x, ts.x, 0.5 * ts.x), u1 = mad(from.x, ts.x, 2.5 * ts.x);
    const float3 v = mad(from.y, ts.y, float3(0.0, 2.0, 4.0) * ts.y);
    Around n;
    { [unroll] for (uint i = 0; i < 3; ++i)
    {
        n.green[i] = pairs(hiresTex.GatherGreen(hiresS, float2(u0, v[i])));
        n.red[i] = pairs(hiresTex.GatherRed(hiresS, float2(u1, v[i])));
    } }
    [branch] if (odd) { [unroll] for (uint i = 0; i < 3; ++i) n.third[i] = pairs(hiresTex.GatherGreen(hiresS, float2(u1, v[i]))); }
    else { [unroll] for (uint i = 0; i < 3; ++i) n.third[i] = pairs(hiresTex.GatherRed(hiresS, float2(u0, v[i]))); }
    return n;
}
// one stored value, by its column and row
float storedLuma(int2 s)
{
    const float2 v = float2(hiresTex.Load(int3(s.x >> 1, s.y, 0)));
    return (s.x & 1) != 0 ? v.y : v.x;
}
// Inside of the picture, for a wave without a luma of `limit` or more there (false: there is one)
bool history(Around n, bool odd, float limit, float2 fr, out float4 Hq)
{
    half T[5][5];
    [unroll] for (uint r = 0; r < 5; ++r)
    {
        const uint i = r >> 1, k = 1 - (r & 1);
        const half2 a = halves(odd ? n.green[i][k] : n.third[i][k]), b = halves(odd ? n.red[i][k] : n.green[i][k]), c = halves(odd ? n.third[i][k] : n.red[i][k]);
        const bool second = (r & 1) != 0;
        T[r][0] = second ? a.x : a.y; T[r][1] = second ? b.x : b.y; T[r][2] = second ? a.y : a.x; T[r][3] = second ? b.y : b.x; T[r][4] = second ? c.y : c.x;
    }
    half2 lo[3], hi[3];
    { [unroll] for (uint r = 0; r < 3; ++r)
    {
        lo[r] = half2(min(T[r + 1][1], T[r + 1][2]), min(T[r + 1][2], T[r + 1][3]));
        hi[r] = half2(max(T[r + 1][1], T[r + 1][2]), max(T[r + 1][2], T[r + 1][3]));
    } }
    const half4 least = half4(min(lo[0], lo[1]), min(lo[1], lo[2])), most = half4(max(hi[0], hi[1]), max(hi[1], hi[2]));
    half top = max(max(most.x, most.y), max(most.z, most.w));       // (the greatest of the inner values)
    { [unroll] for (uint r = 0; r < 5; ++r) [unroll] for (uint c = 0; c < 5; ++c) if (r == 0u || r == 4u || c == 0u || c == 4u) top = max(top, T[r][c]); }
    const bool plain = !WaveActiveAnyTrue(wide(top) >= limit);
    [branch] if (plain)
    {
        float2 R[5];
        {
            const Axis w = axis(fr.x);
#define FIRST_PASS(r) { float t[5]; [unroll] for (uint c = 0; c < 5; ++c) t[c] = float(T[r][c]); R[r] = firstPass(t, w, false); }
            { [unroll] for (uint r = 0; r < 2; ++r) FIRST_PASS(r) }
            HOLD([unroll] for (uint r = 0; r < 2; ++r) keep ^= asuint(R[r].x) ^ asuint(R[r].y);)     // (the other axis' weights behind it: registers)
            { [unroll] for (uint r = 2; r < 5; ++r) FIRST_PASS(r) }
        }
        Hq = secondPass(R, axis(fr.y), wide(least), wide(most));
#if !LDR
        // The history was compressed with last frame's exposure: v -> compress(ratio * expand(v))
        const float4 L = MUL(MUL(Hq, 1.0 / (1.0 - Hq)), p.expoRatio);
        Hq = MUL(L, 1.0 / (L + 1.0));
#endif
    }
    return plain;
}

// ---------------------------------------------------------------- the network's kernel on the current luma, in binary16
// The filter's kernel in a pixel's own directions: exponents e0 A^2 + e1 B^2 + e2 A B of the distances, rows of three taps along B
// whose centre moves by slope from row to row. posA, posB: the sub-pixels' two positions each, in one word; cA, cB: the pixel's own. The
// exponents of a row peak at cB + lean (row - cA), and the table has lean. base: the place of the first row's texels in shared memory (PLACE)
struct Kernel
{
    half e0, e1, e2, slope, a0, along, cA, cB, lean; uint posA, posB; float base, order;
};
// Two sub-pixels a word: AMD's packed instructions. best is a sub-pixel's strongest tap, in one number: 140 + its exponent + 2^-17 times the
// bytes from the kernel's base to its texel, of which there are less than 1024. An exponent below -8 is a multiple of 2^-7, so the greater
// number is the stronger tap, and of two equal ones the later. Only the strongest taps below -12 count (best < 128); the tables have none
// below -73, so that those ten bits are the last ones of the f32 number
struct Sums { uint2 w, y; float4 best; };
uint2 both(half v) { return pack2(v.xx).xx; }
// 2^E, cut to binary16
uint2 weights(half4 E) { return pack16(exp2(wide(E))); }
void tap(uint2 e1w, uint db, uint2 lin, uint y, float order, inout Sums f, bool start)
{
    const uint db2 = mul16(uint2(db, 0u), uint2(db, 0u)).x;
    const half4 E = halves4(add16(mul16(uint2(db2, db2), e1w), lin));
    const uint2 ww = weights(E), yw = both(halves(y).x);
    const float4 strength = mad(float4(E), opaqueOne, order);
    if (start) { f.y = mulr16(ww, yw); f.w = ww; f.best = strength; }
    else { f.y = add16(mul16(ww, yw), f.y); f.w = add16(f.w, ww); f.best = max(f.best, strength); }
}
// One row of taps: all three, or the two on either side of its peak. start: they are the first of all
void taps(Kernel k, inout Sums f, uint r, uint count, bool start)
{
    const half zero = asfloat16(uint16_t(opaqueZero)), one = asfloat16(uint16_t(0x3C00u + opaqueZero)), row = k.a0 + half(r);
    half along = k.along;
    [unroll] for (uint n = 0u; n < r; ++n) along = mad(along, one, k.slope);     // (three sums, not a product)
    const half bs = mad(along, one, half(1536.0)) - half(1537.0);               // (to a whole number, of halves the even one; the tap before it)
    const half2 dA = row - halves(k.posA), ac = mad(dA, (half2)k.e2, (half2)zero), sq = mad(dA * dA, (half2)k.e0, (half2)zero);
    const uint2 across = uint2(both(ac.x).x, both(ac.y).x), square = uint2(both(sq.x).x, both(sq.y).x), e1w = both(k.e1);
    uint db = sub16(uint2(both(bs).x, 0u), uint2(k.posB, 0u)).x;
    uint2 lin = add16(mul16(uint2(db, db), across), square);
    float at = mad(float(bs), 8.0, k.base);
    if (count == 2u)
    {
        // 1 where the peak lies past the middle tap: the first one is left out there, the last one elsewhere
        const half past = saturate(mad(mad(row - k.cA, k.lean, k.cB - bs), half(2048.0), half(-2048.0)));
        const uint skip = both(past).x;
        at = mad(float(past), 8.0, at);
        db = add16(uint2(db, 0u), uint2(skip, 0u)).x; lin = add16(mul16(uint2(skip, skip), across), lin);
    }
    const uint ti = PLACE(at) + 2u * uint(ROW) * r;
    float order = mad(at, 1.0 / 131072.0, k.order + float(8u * uint(ROW) * r) / 131072.0);
    [unroll] for (uint j = 0u; j < count; ++j)
    {
        if (j > 0u) { db = add16(uint2(db, 0u), uint2(0x3C003C00u, 0u)).x; lin = add16(lin, across); order += 8.0 / 131072.0; }
        tap(e1w, db, lin, tileC[ti + 2u * j], order, f, start && j == 0u);
    }
}
// (the rows one after the other, not their instructions side by side: that takes more registers, and fewer waves would run)
#define ROW_DONE HOLD(keep ^= f.w.x ^ f.w.y ^ f.y.x ^ f.y.y ^ asuint(f.best.x) ^ asuint(f.best.y) ^ asuint(f.best.z) ^ asuint(f.best.w);)
// All rows of all three taps
void allTaps(Kernel k, inout Sums f)
{
    taps(k, f, 0u, 3u, true); ROW_DONE
    taps(k, f, 1u, 3u, false); ROW_DONE
    taps(k, f, 2u, 3u, false); ROW_DONE
    taps(k, f, 3u, 3u, false);
}
// Rows 0 to 3, the outer ones where they count (most3: no exponent of row 3 is higher). Returns what the sub-pixels' highest exponents are not below,
// or with `exact` the least of them (from -8 on downwards)
float rows(Kernel k, inout Sums f, uint count, bool allRows, bool first, float most3, const bool exact)
{
    [branch] if (first) { taps(k, f, 0u, count, true); ROW_DONE taps(k, f, 1u, count, false); }
    else taps(k, f, 1u, count, true);
    taps(k, f, 2u, count, false);
    float weakest = min(min(f.best.x, f.best.y), min(f.best.z, f.best.w));
    weakest = exact ? 2.0 * (floor(weakest * 128.0) / 128.0) - 280.0 : mad(weakest, 2.0, -280.015625);
    [branch] if (or(allRows, !WaveActiveAllTrue(most3 < min(-50.0, weakest)))) taps(k, f, 3u, count, false);
    return weakest;
}
// Row 0 after the later ones, where it has no weight but may hold a strongest tap
void lateRow(Kernel k, inout Sums f)
{
    const half bs = round(k.along) - half(1.0);
    const half2 dA = k.a0 - halves(k.posA), across = mad(dA, (half2)k.e2, (half2)asfloat16(uint16_t(opaqueZero))), square = (dA * dA) * k.e0;
    const half2 db0 = bs - halves(k.posB);
    const float order = mad(mad(float(bs), 8.0, k.base), 1.0 / 131072.0, k.order);
    half4 lin[3];
    lin[0] = mad(db0.xyxy, across.xxyy, square.xxyy); lin[1] = lin[0] + across.xxyy; lin[2] = lin[1] + across.xxyy;
    [unroll] for (uint j = 0u; j < 3u; ++j)
    {
        const half2 db = db0 + half(j);
        f.best = max(f.best, mad(float4(mad((db * db).xyxy, (half4)k.e1, lin[j])), opaqueOne, order + float(8u * j) / 131072.0));
    }
}
// a word's halves exchanged where turn is 16, as they are where it is 0 (the same number of bits to either side does both)
uint turned(uint v, uint turn) { return (v >> (turn & 31u)) | (v << (turn & 31u)); }
// the filter's results F where a texel was infinite: not a number where it had a weight
half4 unboundedF(Sums f, half4 F, uint turn)
{
    F = select(and(f.best >= 128.0, (asuint16(halves4(f.y)) & uint16_t(0x7C00)) == uint16_t(0x7C00)), asfloat16(uint16_t(0x7E00)), F);
    F.yz = halves(turned(pack2(F.yz), turn));
    return F;
}

// The table's entry ({e1, e0 | e2, slope | 16 where the rows lie along y, e5, negative where a row needs its third tap | e6, lean}): m is 16 (x + 8) + y + 8 of the steps x, y = round(8 v / (1 + |v|)) from -8 to 7 of the network's two values v (p.lutScale is
// 8), whose sum and quotient the reference rounds to binary16; what is not a number takes the lowest. In the last place of 1536 a binary16
// number is rounded to the step, and in that of 16384 an f32 sum is the whole number of 1/512
float steps(uint v)
{
    const half2 hm = halves(v), hd = half(1.0) + abs(hm);
    const half2 n = mad(halves(h4(float4(float2(hm) * (1.0 / wide(hd)), 0.0, 0.0)).x), (half2)8.0, (half2)1536.0);
    const float2 m = saturate(mad(wide(n), 1.0 / 15.0, -1528.0 / 15.0));          // 0 ... 15 fifteenths
    return mad(m.x, 240.0 / 512.0, mad(m.y, 15.0 / 512.0, float(16384u + 4u * ((p.flags >> 8) & 15u))));
}
// "bright" anywhere in the 2x2 pixels
float brightest(float y) { y = max(y, QuadReadAcrossX(y)); return max(y, QuadReadAcrossY(y)); }
// the network's weight of the current frame
float share(uint v)
{
    const float x = clamp(0.5 * f16tof32(v), -3.0, 3.0), x2 = MUL(x, x);
    return saturate(mad(MUL(MUL(x, ADD(x2, 27.0)), 1.0 / mad(x2, 9.0, 27.0)), 0.5, 0.5));
}
uint4 kernelOf(float steps, uint cur, float sig, float f343)
{
    // 1024: a luma above 0.8 (the next binary16 number below is 0.7998046875); 512: both weights below a quarter
    [branch] if (lit) steps = mad(saturate(mad(brightest(wide(halves(cur).x)), 4096.0, -4096.0 * 0.7998046875)), 2.0, steps);
    const float quiet = saturate(mad(f343, -134217728.0, 33554432.0)) * saturate(mad(sig, -134217728.0, 33554432.0));
    uint entry = asuint(steps + quiet) & 0x7FFFu;
    // 256: the tables of a settled pixel. Its weight in the history is minAlpha, which the store cuts to just under alphaThr; rounded it
    // would be alphaThr itself, and no pixel settled. 0x1000 (FrameFlagRoundHistory) leaves these tables out: they draw thin lines as dots
    const bool settled = p.alphaThr > f343 && (p.flags & 0x1000u) == 0u;
    [branch] if (WaveActiveAnyTrue(settled)) entry = entry + (settled ? 256u : 0u);
    return lut_e[entry];
}

// ---------------------------------------------------------------- the blend
void blend(float4 Hq, float3 hc, float4 lum, float3 now, float4 bl, float alphaC, out float4 N, out float Nm, out float3 C)
{
    N = mad(bl, lum - Hq, Hq);
    [branch] if (LIN_BLEND > 0.0)
    {
        // that share of the blend and of the resolve below in linear light
        const float4 HL = linExpand(Hq), FL = linExpand(lum);
        float4 NL = max(mad(bl, FL - HL, HL), 0.0);
        const float4 Nl = linCompress(NL);
        if (LIN_BLEND < 1.0) NL = lerp(linExpand(N), NL, LIN_BLEND);
        N = lerp(N, Nl, LIN_BLEND);
        Nm = lerp(0.25 * (N.x + N.y + N.z + N.w), linCompress(0.25 * (NL.x + NL.y + NL.z + NL.w)).x, LIN_BLEND);
    }
    else Nm = 0.25 * ADD(ADD(ADD(N.x, N.y), N.z), N.w);
    C = mad(hc, mad(alphaC, -opaqueOne, 1.0), MUL(now, alphaC));
}

#if K_CHAIN
// Without a barrier a group waits for the last layer's window that has its 4 x 4 tokens (that layer's shift is half a window), as the layers wait
// for theirs: flow.hlsli has the flags, and why the wait is bounded. That window has nearly always ended long before, and one look at its flag tells.
// The driver takes the look over the scalar unit, beside the stage's parameters, since the address is the whole group's and the view an SRV. What the
// scalar cache holds may be old, which is only too careful: a flag changes once a frame, to the frame's number.
// The motion's table stays an SRV as well. Its bits for eight blocks side by side share a line of that cache, but when a window of the last layer has
// ended, so have all of the first layer's, which write the table, within 62 blocks to either side (test_k_exact_set.py)
#define FLOW_SPINS (1u << 18)
// the last layer's first flag (0: no waiting), its window columns; the frame, never 0; the dispatch's first group, x | y << 16 (k_frame.h, kTwoParts)
cbuffer Flow : register(b0) { uint lastFlags, lastColumns, frame, firstGroup; };
uint flagAt(uint2 group) { return 4u * (lastFlags + ((group.y + 1u) >> 1) * lastColumns + ((group.x + 1u) >> 1)); }
void waitForTokens(uint2 group, uint seen)
{
    [branch] if (seen != frame)
    {
        DeviceMemoryBarrier();      // (or the driver works out the lane's number in front of this branch, for every wave)
        [branch] if (lane == 0u && lastFlags != 0u)
        {
            const uint at = flagAt(group);
            [loop] for (uint spin = 0u; spin < FLOW_SPINS; ++spin)
            {
                flags_b.InterlockedOr(at, 0u, seen);
                if (seen == frame) break;
            }
        }
    }
    DeviceMemoryBarrier();
}
#endif
// What a pixel leaves: the luma history, the colour history (truncated, as in the reference) and the picture
void leave(uint2 corner, uint2 pix, uint2 encoded, float3 kept, float a, float3 ycc, uint2 cur)
{
    hiresOut[uint2(pix.x, pix.y * 2)] = halves4(encoded);
    hiresOut[uint2(pix.x, pix.y * 2 + 1)] = halves4(encoded.yx);            // (two components; with the same pair twice the driver stores another second one)
    histOut[pix] = kept.xy; histCgOut[pix] = kept.z; histAOut[pix] = a;
    ycc = MUL(ycc, 1.0 / p.expo);
    const float3 rgb = float3(SUB(ADD(ycc.x, ycc.y), ycc.z), ADD(ycc.z, ycc.x), SUB(SUB(ycc.x, ycc.y), ycc.z));
    const float4 color = float4(outputCode(rgb, LAST_CODE), wide(halves(cur.y).y));
    // (the picture's right and lower edge, or a picture that does not begin at its texture's first texel)
    [branch] if (any(int2(corner) + 8 > p.outSize) || any(p.outOrigin != 0)) { if (all(int2(pix) < p.outSize)) finalOut[uint2(p.outOrigin) + pix] = color; }
    else finalOut[pix] = color;
}
// The filter's results and the blend, and everything that is stored
void finish(float4 Hq, float3 hc, uint4 le, float f343, float f344, uint2 cur, float2 pc, uint2 corner, Kernel k, Sums f, uint subB, half hv, uint turn, const bool apart)
{
    const half zero = asfloat16(uint16_t(opaqueZero));          // (keeps a product's rounding where a sum follows)
    const half e5 = abs(halves(le.z).y), e6 = halves(le.w).x, slope = k.slope;
    const half2 posA = halves(k.posA), posB = halves(subB);
    float4 F32; half2 farA; half4 farB;             // the filter's results; the distances to the nearest row and to the nearest tap along it
    {
        // where every exponent is below -12 the luma of the strongest tap
        // (bytes, of which the last three bits are 0: as words a field of eight bits)
        const uint4 strongest = ((asuint(k.base) >> 2) & 0x3FFFu) + ((asuint(f.best) >> 2) & 0xFFu);
        const half4 yMax = half4(halves(tileC[strongest.x]).x, halves(tileC[strongest.y]).x,
                                 halves(tileC[strongest.z]).x, halves(tileC[strongest.w]).x);
        F32 = float4(halves4(f.y)) * (1.0 / wide(halves4(f.w)));
        F32 = select(f.best < 128.0, wide(yMax), apart ? F32 : once(F32));             // (a texel beyond binary16 without a weight: not a number, which becomes the lowest)
        const half2 dA = round(posA) - posA;
        const half4 ln = mad(dA.xxyy, (half4)slope, posB.xyxy);
        farA = dA; farB = round(ln) - ln;
    }
    const uint2 Fw = h4(float4(F32.x, F32.w, F32.y, F32.z));
    half4 F = half4(halves(Fw.x).x, halves(turned(Fw.y, turn)), halves(Fw.x).y), conf;
    // (a texel that is not a number makes the sum one, which the rounding loses)
    if (!apart) [branch] if (every) F = unboundedF(f, half4(halves(Fw.x).x, halves(Fw.y), halves(Fw.x).y), turn);

    // ------------------------------------------------------------ 7. the blend
    {
        const half2 k2 = halves(turned(pack2(half2(near16(p.kA), near16(p.kB))), turn));        // along the rows of taps, across them
        const half2 sA = mad(saturate(mad(abs(farA), (half2)k2.y, (half2)4.5)), (half2)e5, (half2)e6);
        conf = mad(saturate(mad(abs(farB), (half4)k2.x, (half4)4.5)), sA.xxyy, (half4)zero);
        conf.yz = halves(turned(pack2(conf.yz), turn));          // (in the order of the picture's rows, as F)
    }
    const half2 c18 = half2(near16(p.c184), near16(p.c186));
    const half hv2 = half(0.1) + mad(half(0.9), hv, zero);
    const half lo = mad(hv - c18.x, c18.y, zero), hi = mad(hv2 - c18.x, c18.y, zero);
    const half one = asfloat16(uint16_t(0x3C00u + opaqueZero));  // (keeps the order of a sum)
    const half avg = half(0.25) * mad(mad(conf.x, one, conf.z), one, mad(conf.y, one, conf.w));
    const half alphaC = saturate(mad(avg, hv2 - hi, hi));
    const half4 bl = saturate(mad(conf, (half4)(hv - lo), (half4)lo));
    float3 C; float4 N; float Nm;
    blend(Hq, hc, float4(F), float3(float2(halves(cur.x)), float(halves(cur.y).x)), float4(bl), float(alphaC), N, Nm, C);
    const uint2 pix = uint2(pc);
    const float a = saturate(max(f344 / (f344 + 1.0), p.minAlpha));
    // Nearly every wave has neither a luma of 0.99 or more, nor a value that is not finite, nor a chroma beyond its limit: that is Y / lim where lim, the
    // greatest of Y, 1e-5 - Cg and 1e-5 + Cg + |Co|, is not Y. max(-Cg, Cg + |Co|) is |Co| / 2 + |Cg + |Co| / 2|, compared with more than the roundings to spare;
    // a luma or chroma that is not finite fails the comparison as well, and so does the blend's own luma, of which a billionth counts
    const float2 chroma = MUL(MUL(C.yz, 1.0 / max(C.x, 1e-5)), Nm);
    const float side = mad(abs(chroma.x), 0.5, chroma.y), most = mad(abs(chroma.x), 0.5, abs(side));
    const bool usual = and(and(apart, !lit), WaveActiveAllTrue(most < mad(Nm, 1.0 - 1.0 / 1048576.0, mad(abs(C.x), -1.0 / 1073741824.0, -1.1e-5))));
    [branch] if (usual)
#if LDR
        leave(corner, pix, h4(N), float3(Nm, chroma), a, float3(Nm, chroma), cur);
#else
        leave(corner, pix, h4(N), float3(Nm, chroma), a, MUL(float3(Nm, chroma), 1.0 / (1.0 - Nm)), cur);
#endif
    else
    {
        // a value that is not finite: the current frame counts as black there
        [branch] if (WaveActiveAnyTrue(!(abs(Nm + C.x + C.y + C.z) < INF)))
        {
            float3 now = float3(wide(halves(cur.x)), wide(halves(cur.y).x)); float4 lum = wide(F);
            const bool bad = !(abs(now.x + now.y + now.z + lum.x + lum.y + lum.z + lum.w) < INF);
            now = bad ? float3(0.0, 0.0, 0.0) : now; lum = bad ? float4(0.0, 0.0, 0.0, 0.0) : lum;
            blend(Hq, hc, lum, now, wide(bl), wide(alphaC), N, Nm, C);
            const bool still = !(abs(Nm + C.x + C.y + C.z) < INF);
            N = still ? float4(0.0, 0.0, 0.0, 0.0) : N; Nm = still ? 0.0 : Nm; C = still ? float3(0.0, 0.0, 0.0) : C;
        }
#if LDR
        float gain = 1.0;
#else
        float gain = 1.0 / (1.0 - Nm);
#endif
        float4 enc = N;
        [branch] if (WaveActiveAnyTrue(max(max(N.x, N.y), max(N.z, N.w)) >= 0.99))
        {
            enc = max(N, mad(SUB(N, 0.99), 1000.0, 0.99));                  // (the inverse of the decoding above)
            gain = expandK(Nm);
        }
        const float2 chroma = MUL(MUL(C.yz, 1.0 / max(C.x, 1e-5)), Nm);
        // chroma limited so that the RGB it stands for stays non-negative
        const float Y = max(Nm, 0.0);
        const float lim = max(max(Y, 1e-5 - chroma.y), max(chroma.y - chroma.x, chroma.x + chroma.y) + 1e-5);
        leave(corner, pix, h4(enc), float3(Y, chroma * (lim > Y ? Y / lim : 1.0)), a, MUL(float3(Nm, chroma), gain), cur);
    }
}
// The current luma through the kernel, then the rest
void resolve(float4 Hq, float3 hc, uint4 le, float f343, float f344, uint2 cur, float2 pc, uint2 corner, uint u2, float2 origin, int2 t0, const bool apart)
{
    // ------------------------------------------------------------ 6. the current luma through the kernel, in binary16
    const half zero = asfloat16(uint16_t(opaqueZero));          // (keeps a product's rounding where a sum follows)
    const half e1 = halves(le.x).x, e0 = halves(le.x).y, e2 = halves(le.y).x, slope = halves(le.y).y;
    const bool alongX = asuint16(halves(le.z).x) == uint16_t(0);     // rows of taps step in y, taps within a row in x
    const uint turn = le.z;                                          // (its last five bits: 0 along x, 16 along y; turned())
    // the sub-pixels as (A0 B0, A0 B1, A1 B0, A1 B1), A across the rows of taps and B along them
    uint2 sub;
    {
        const float2 n0 = mad(mad(pc, 2.0, -0.5), p.sub2rnd, p.rndOffs), n1 = mad(mad(pc, 2.0, 0.5), p.sub2rnd, p.rndOffs);
        const float4 at = float4(n0.x - origin.x, n1.x - origin.x, n0.y - origin.y, n1.y - origin.y);
        [branch] if (any(t0 < 0)) sub = h4(once(at)); else sub = h4(at);
    }
    const uint subA = alongX ? sub.y : sub.x, subB = alongX ? sub.x : sub.y;
    const half2 posA = halves(subA);
    // (the table's word is 0 or 16 there, which as a binary16 number is 2^-20)
    const float tile = mad(float(halves(le.z).x), 8.0 * TILE * 1048576.0, above);
    // (a texel that is not a number counts whatever its weight)
    Sums f; half hv; Kernel k;
    {
        k.e0 = e0; k.e2 = e2; k.slope = slope; k.posA = subA; k.posB = subB;
        k.e1 = e1; k.lean = halves(le.w).y;
        const half2 own = halves(turned(u2, turn)); k.cA = own.y; k.cB = own.x;
        k.a0 = floor(k.cA) - half(1.0);
        k.along = k.cB + mad(k.a0 - k.cA, slope, zero);
        // No exponent of a row exceeds dA^2 (e0 - e2^2 / (4 e1)) = dA^2 (e0 + lean e2 / 2), the most that its parabola reaches between the taps;
        // 1.5% of e0 cover the roundings. A row without a weight (2^-25 is 0 in binary16) and without a sub-pixel's strongest tap is left out
        const float d0 = float(posA.x - k.a0), d3 = float((k.a0 + half(3.0)) - posA.y);
        float most0, most3;             // (twice as much)
        if (apart) { const float ridge = mad(float(e2), float(k.lean), 1.97 * float(e0)); most0 = d0 * d0 * ridge; most3 = d3 * d3 * ridge; }
        else { const float ridge = mad(wide(e2) * wide(e2), -0.25 / wide(e1), 0.985 * wide(e0)); most0 = 2.0 * (d0 * d0 * ridge); most3 = 2.0 * (d3 * d3 * ridge); }
        k.base = mad(float(k.a0), 8.0 * ROW, tile); k.order = mad(k.base, -1.0 / 131072.0, 140.0);
        hv = halves(h4(float4(once(f343.xx).x, 0.0, 0.0, 0.0)).x).x;
        // Two taps a row where the third, a texel or more from the pixel's own peak, weighs nothing in the whole wave. The table says for each of its
        // entries whether that is so at all ratios it is for (kReconstructionTable), of which 1/1000 less leaves the third tap's weight at 0
        const float leastRatio = max(mad(float((p.flags >> 8) & 15u), 3.0 / 28.0, 11.0 / 28.0), 1.0);
        const bool fits = max(p.sub2rnd.x, p.sub2rnd.y) * leastRatio <= 0.5005;
        const bool allRows = !apart && every, first = or(allRows, !WaveActiveAllTrue(most0 < -50.0));
        // (a tap without a weight, or a whole row, shows where a texel is not finite: then the reference's very rows, of three taps each)
        const bool two = and(and(apart, fits), WaveActiveAllTrue(int(le.z) >= 0));
        [branch] if (or(two, !apart))
        {
            const float weakest = apart ? rows(k, f, 2u, false, first, most3, false) : rows(k, f, 3u, allRows, first, most3, true);
            [branch] if (and(!first, !WaveActiveAllTrue(most0 < weakest))) lateRow(k, f);
        }
        else allTaps(k, f);
    }
    finish(Hq, hc, le, f343, f344, cur, pc, corner, k, f, subB, hv, turn, apart);
}
[WaveSize(64)] [numthreads(256, 1, 1)]
void d4r_entry(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    lanes(group.xy); above = asfloat(0x4B000000u + opaqueZero);
#if K_CHAIN
    group.xy += uint2(firstGroup & 0xffffu, firstGroup >> 16);
    const uint seen = seen_b.Load(flagAt(group.xy));
#endif
    p = p_buf.Load<Params>(0);
#if K_CHAIN
    // (all of the scalar unit's loads side by side)
    HOLD(keep ^= seen ^ asuint(p.out2rnd.x) ^ asuint(p.rndOffs.y) ^ asuint(p.near2rnd.x) ^ asuint(p.near2rnd.y) ^ uint(p.colOrigin.x) ^ uint(p.colMax.y) ^ uint(p.mvOrigin.x) ^ uint(p.mvMax.y) ^ uint(p.tokW) ^ p.flags;)
#endif
#if LDR
    litAt = LIT;
#else
    // an exposure that is not a number, not above 0 or so great or small that a product could lose digits: every wave takes the other formulas, in the reference's order
    litAt = and(p.expo > 5e-20, p.expo < 2e19) ? LIT : -INF;
#endif
    const float2 block = float2(group.xy * 16u);
    // the group's four waves are its quadrants of 8 x 8 pixels; four neighbouring lanes are 2 x 2 pixels
    const uint quadrant = WaveReadLaneFirst(index) >> 6;
    const uint2 corner = group.xy * 16u + uint2((quadrant & 1u) * 8u, (quadrant >> 1) * 8u);
    // (a lane's bits 0, 2 and 3 are worth 1, 4 and 8, and 33/64 of their sum is x, rounded; its bits 1, 4 and 5 are worth 2, 16 and 32, and an
    // eighth of their sum is y, rounded up. In the last places of 2^23 they are a number at once, and sums of that size are whole numbers)
    const float2 bits2 = asfloat(0x4B000000u | (index & uint2(13u, 50u)));
    const float2 pc = mad(bits2, float2(33.0 / 64.0, 0.125), float2(4063232.0, 7340032.5)) + mad(float2(corner), opaqueOne, 0.5 - 8388608.0);
    const bool displayMv = (p.flags & 4u) != 0u;

    // ------------------------------------------------------------ 1. the block's footprint of the current frame
    const int2 t0 = int2(roundHalfAway((block + 0.5) * p.out2rnd + p.rndOffs) - 4.0);          // (the reference's first texel)
    // The rows of taps reach 2 texels from a pixel, shifted by up to 1 texel a row, and a tap to either side (the tables' slopes are
    // within [-1, 1]; 1/16 covers the roundings): 225 texels at a ratio of 2, one for each lane
    const int2 g0 = int2(ceil((block + 0.5) * p.out2rnd + p.rndOffs - 2.5625)) - 1, g1 = int2(floor((block + 15.5) * p.out2rnd + p.rndOffs + 2.5625)) + 1;
    const Footprint g = footprint(g0, g1, t0);
    inside = and(all(p.mvOrigin == 0), and(and(all(g0 >= 0), all(g1 <= p.colMax - p.colOrigin)), and(all(ownPlace(block + 0.5) >= 0.0), all(ownPlace(block + 15.5) <= float2(p.mvMax)))));
    const float2 at0 = cell(g, float(index)); float2 at1;
#if K_CHAIN
    waitForTokens(group.xy, seen);
#endif
    const float4 c0 = texelOf(g, at0); float4 c1;
    // ... the network's outputs for this pixel's 2x2 sub-block
    const uint2 hw = head_b.Load2(headAt(corner, index));
    // ... and motion: a pixel's own texel, for now
    const float2 own = ownPlace(pc);
    float2 mv = motionTex.Load(int3(ownTexel(own), 0)).xy;
    const uint2 bits = nearest_b.Load2(nearestBits(group.xy, uint(p.tokW)));
    // (the wave's sub-blocks with a neighbour's motion)
    const uint moved = displayMv ? 0u : ((quadrant & 2u) != 0u ? bits.y : bits.x) >> ((quadrant & 1u) * 16u) & 0xffffu;
    HOLD(keep ^= asuint(c0.x) ^ hw.x ^ asuint(mv.x) ^ moved;)
    // a wave takes one or two texels a lane, at a small ratio more
    const float first = float(quadrant * 64u + 256u);
    [branch] if (first <= g.last) { at1 = cell(g, float(index) + 256.0); c1 = texelOf(g, at1); }
    [branch] if (moved != 0u)
    {
        [branch] if ((moved >> subBlock(index) & 1u) != 0u) mv = motionTex.Load(int3(neighbourTexel(own, group.xy, quadrant, index), 0)).xy;
    }

    // ------------------------------------------------------------ 2. where this pixel was: the history's reads
    const float2 q = mad(p.mvScale, mv + p.mvOffs, pc);                 // in output pixels
    const float2 huv = place21(q * p.invOut);
    // the history's luma | Co, Cg and alpha, as words: values that a rare branch replaces stay where they were loaded
    uint hYCo = pack2(histTex.SampleLevel(histS, huv, 0.0).rg), hCg = pack2(histCgTex.SampleLevel(histCgS, huv, 0.0).rg);
    const uint hA = pack2(histATex.SampleLevel(histAS, huv, 0.0).rg);
    // the sub-pixels lie at 2 q - 1 and 2 q from the first stored value's centre; b: the first of 5 x 5 around them
    const float2 twice = (q - 0.5) * 2.0, from = floor(twice), fr = twice - from, last = float2(p.outSize * 2 - 4);      // (from: one more than its number)
    const bool odd = frac(q.x) >= 0.5;
    Around near = around(from, odd);
    // Nearly every wave lies inside of the picture and has no luma of 0.99 or more there, where the storage changes its encoding
    // and the compression its formula
    bool plain = and(and((p.flags & 1u) == 0u, and(p.expoRatio >= 0.0, p.expoRatio < INF)), WaveActiveAllTrue(and(and(from.x >= 1.0, from.y >= 1.0), and(from.x <= last.x, from.y <= last.y))));
#define ALL_OF(v) v[0].x ^ v[0].y ^ v[1].x ^ v[1].y ^ v[2].x ^ v[2].y
    HOLD(keep ^= hYCo ^ hCg ^ hA ^ ALL_OF(near.green) ^ ALL_OF(near.red) ^ ALL_OF(near.third);)

    // the group's tile
    float mark = 0.0;
    put(g, at0, c0, mark);
    [branch] if (first <= g.last) put(g, at1, c1, mark);
    // (near a ratio of 1 a few take a third: there are at most 23 x 23)
    [branch] if (first + 256.0 <= g.last) { const float2 at = cell(g, float(index) + 512.0); put(g, at, texelOf(g, at), mark); }
    marks[quadrant] = mark + (quadrant < 2u ? 1.0 : quadrant == 2u ? 0.0 : -1.5);
    GroupMemoryBarrierWithGroupSync();
    {
        const float4 m = float4(marks[0], marks[1], marks[2], marks[3]); const float some = mad(m.x, m.y, m.z);
        lit = WaveActiveAnyTrue(some > -m.w); beyond = every = false;
        [branch] if (lit) { const float most = max(max(m.x, m.y), max(m.z, m.w)); beyond = WaveActiveAnyTrue(most > 0.5 * MARK_BEYOND); every = WaveActiveAnyTrue(most > 0.5 * MARK_INFINITE); }
    }

    // ------------------------------------------------------------ 3. the current colour, bilinear from the tile, in binary16
    // The positions of the pixel and of its sub-pixels in the tile (x y; x of both columns, y of both rows). Behind the picture's first texels
    // the tile's origin comes off exactly, before the rounding; where it lies before them, that is a rounding of its own
    const float2 origin = float2(t0);
    const float2 c = mad(pc, p.out2rnd, p.rndOffs);
    uint u2;
    [branch] if (any(t0 < 0)) u2 = h4(once(float4(c - origin, 0.0, 0.0))).x; else u2 = h4(float4(c - origin, 0.0, 0.0)).x;
    uint2 cur;                                                  // (Y, Co | Cg, alpha)
    {
        const half2 u = halves(u2), uf0 = floor(u), uf = u - uf0, ug = half(1.0) - uf;
        const uint ci = PLACE(mad(float(uf0.y), 8.0 * ROW, mad(float(uf0.x), 8.0, above)));
        cur = mulr16(words(ci), both(ug.x * ug.y));
        cur = add16(mul16(words(ci + 2u), both(uf.x * ug.y)), cur);
        cur = add16(mul16(words(ci + 2u * ROW), both(ug.x * uf.y)), cur);
        cur = add16(mul16(words(ci + 2u * ROW + 2u), both(uf.x * uf.y)), cur);
    }

    // ------------------------------------------------------------ 4. the entry of the kernels' table for this sub-block, and the share of the history
    const float sig = share(hw.y);
    const float ha = wide(halves(hA).x), ss = MUL(sig, sig);
    float f343 = mad(sig, 1.0 - ha, ha), f344 = mad(ha, 1.0 - ss, ss);
    uint4 le = kernelOf(steps(hw.x), cur.x, sig, f343);
    HOLD(keep ^= le.x;)

    // ------------------------------------------------------------ 5. the luma history at the four sub-pixels
    float4 Hq;
    {
#if LDR
        const float limit = 0.99;
#else
        const float limit = min(0.99, mad(p.expoRatio, -1.0 / 98.9, 1.0));         // (less than 98.9 / (98.9 + ratio): the same luma now is below 0.99 as well)
#endif
        // In most waves all pixels are alike in where the first value lies
        [branch] if (plain)
        {
            [branch] if (!WaveActiveAnyTrue(odd)) plain = history(near, false, limit, fr, Hq);
            else [branch] if (WaveActiveAllTrue(odd)) plain = history(near, true, limit, fr, Hq);
            else
            {
                Around n;
                [unroll] for (uint i = 0; i < 3; ++i)
                {
                    n.third[i] = select(odd, near.green[i], near.third[i]);
                    n.green[i] = select(odd, near.red[i], near.green[i]);
                    n.red[i] = select(odd, near.third[i], near.red[i]);
                }
                plain = history(n, false, limit, fr, Hq);
            }
        }
        [branch] if (and(plain, !beyond)) resolve(Hq, float3(float2(halves(hYCo)), float(halves(hCg).x)), le, f343, f344, cur, pc, corner, u2, origin, t0, true);
        else
        {
            [branch] if (!plain)
            {
                // (what only this way needs is worked out again, from values that the driver does not know to be the same: the usual way would have
                // to keep it in registers)
                const float2 centre = asfloat(asuint(pc) ^ opaqueWord), own = ownPlace(centre);
                const uint2 pix = uint2(centre);
                const uint lane = (pix.x & 1u) | ((pix.x & 6u) << 1) | ((pix.y & 1u) << 1) | ((pix.y & 6u) << 3);
                float2 mv = motionTex.Load(int3(ownTexel(own), 0)).xy;
                [branch] if (moved != 0u)
                {
                    [branch] if ((moved >> subBlock(lane) & 1u) != 0u) mv = motionTex.Load(int3(neighbourTexel(own, group.xy, quadrant, lane), 0)).xy;
                }
                const float2 q = mad(p.mvScale, mv + p.mvOffs, centre), h = mad(q - 0.5, 2.0, 0.5), base = floor(h - 0.5) + 0.5, fr = h - base, b = base - 1.5;
                const Axis cx = axis(saturate(fr.x));
                // the history covers whole blocks; a motion vector that is not a number takes its first texel, as sampling there does
                const int2 hi = ((p.outSize + 15) >> 4) * 32 - 1, ib = int2(max(b, -8.0));
                // The reference takes the stored values as they are where the whole wave has none near 1 and lies inside of the picture, and cuts them to 0 ... 1 elsewhere.
                // That differs where one is below 0, which a texel beyond binary16 leaves behind
                const float2 end = float2(p.outSize * 2 - 5);
                bool asStored = and(and((p.flags & 1u) == 0u, p.expoRatio < INF), WaveActiveAllTrue(and(and(b.x >= 0.0, b.y >= 0.0), and(b.x <= end.x, b.y <= end.y))));
                [branch] if (asStored)
                {
                    float top = 0.0;
                    [unroll] for (int y = 0; y < 5; ++y)
                    {
                        [unroll] for (int x = 0; x < 5; ++x) top = max(top, storedLuma(clamp(ib + int2(x, y), 0, hi)));
                        HOLD(keep ^= asuint(top);)
                    }
#if LDR
                    asStored = WaveActiveAllTrue(top < 0.99);
#else
                    asStored = WaveActiveAllTrue(top < min(0.99, 999.0 / (999.0 + p.expoRatio)));
#endif
                }
                float2 R[5], lo[5], up[5];
                [unroll] for (int r = 0; r < 5; ++r)
                {
                    float t[5];
                    [unroll] for (int c = 0; c < 5; ++c)
                    {
                        const float w = storedLuma(clamp(ib + int2(c, r), 0, hi));
                        t[c] = w < 0.99 ? w : mad(SUB(w, 0.99), 0.001, 0.99);       // (what the storage does to [0.99, 1))
                    }
                    R[r] = firstPass(t, cx, !asStored);
                    lo[r] = float2(min(t[1], t[2]), min(t[2], t[3])); up[r] = float2(max(t[1], t[2]), max(t[2], t[3]));
                    HOLD(keep ^= asuint(R[r].x);)                                   // (or the reads of all rows are under way at once, with their registers)
                }
                Hq = secondPass(R, axis(saturate(fr.y)), float4(min(lo[1], lo[2]), min(lo[2], lo[3])), float4(max(up[1], up[2]), max(up[2], up[3])));
#if !LDR
                Hq = compress4(MUL(expand4(Hq), p.expoRatio));
#endif
                const float2 qv = q * p.invOutValid;
                const float ha = float(histATex.SampleLevel(histAS, place21(q * p.invOut), 0.0).r);
                const float all = Hq.x + Hq.y + Hq.z + Hq.w + float(halves(hYCo).x) + float(halves(hYCo).y) + float(halves(hCg).x) + ha;
                const bool none = and(!asStored, or(or((p.flags & 1u) != 0u, !(abs(all) < INF)), or(any(qv < 0.0), any(qv > 1.0))));
                Hq = none ? float4(0.0, 0.0, 0.0, 0.0) : Hq; hYCo = none ? 0u : hYCo; hCg = none ? 0u : hCg;
                f343 = none ? 1.0 : f343; f344 = none ? 1.0 : f344;
                const uint2 hw = head_b.Load2(headAt(corner, lane));
                le = kernelOf(steps(hw.x), cur.x ^ opaqueWord, share(hw.y), f343);
            }
            resolve(Hq, float3(float2(halves(hYCo)), float(halves(hCg).x)), le, f343, f344, cur, pc, corner, u2, origin, t0, false);
        }
    }
}
