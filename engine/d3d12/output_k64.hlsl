// Preset K's output stage with every rounding that NVIDIA's code has, on 64-lane waves of AMD's D3D12 driver for RDNA 4: the
// arithmetic of ../output_k.comp's accuracy build, the bindings, head (the compact one) and history formats of its D3D12 build.
//   - a wave is 8 x 8 pixels in Morton order: four neighbouring lanes are 2 x 2 pixels, which is what the texture units
//     take at once and what the "bright" exchange needs
//   - NVIDIA filters the current frame in binary16. Single binary16 operations issue on both vector units of a 64-lane wave as
//     f32 ones do, and exp2 of a binary16 value is exactly rounded for all that the filter takes. Conversions from f32 truncate
//     in D3D12, so they go through AGS (h4), which rounds to the nearest
//   - the driver fuses and reorders plain sums and products: MUL and ADD keep a rounding
#define ROUNDED 1
#include "w64.hlsli"
#include "nearest_k.hlsli"
#define MUL(a, b) mad(a, b, asfloat(opaqueZero))
#define ADD(a, b) mad(a, opaqueOne, b)
#define SUB(a, b) mad(b, -opaqueOne, a)
#ifndef LDR
#define LDR 0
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
Texture2D<float2> hiresTex : register(t3);      SamplerState hiresS : register(s3);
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
ByteAddressBuffer head_b : register(t10);
StructuredBuffer<uint4> lut_e : register(t11);
Texture2D<float16_t4> histCgTex : register(t12); SamplerState histCgS : register(s12);
Texture2D<float16_t4> histATex : register(t13);  SamplerState histAS : register(s13);
RWTexture2D<float> histCgOut : register(u14);
RWTexture2D<float> histAOut : register(u15);
static Params p;

#define ROW 24
// The footprint of the current frame, ROW texels per row: binary16 compressed Y, Co | Cg, alpha; from TILE on once more with rows
// and columns exchanged (Y, Co alone), so that the taps of a row of the filter lie side by side in either direction
#define TILE (ROW * ROW)
groupshared uint2 tileC[2 * TILE];
groupshared uint16_t4 unbounded;                // by wave: whether one of its texels is infinite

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
// The filter of one axis around a fraction t: Catmull-Rom taps, whose sharpened part is added to a bilinear pair, in the
// reference's six terms with their roundings
struct Axis { float mid, split; float4 s; };
Axis axis(float t)
{
    const float t2 = MUL(t, t), t3 = MUL(t2, t);
    const float w0 = SUB(t2, MUL(ADD(t, t3), 0.5)), w1 = ADD(SUB(MUL(t3, 1.5), MUL(t2, 2.5)), 1.0), w3 = MUL(SUB(t3, t2), 0.5);
    const float w2 = SUB(SUB(SUB(1.0, w0), w1), w3);
    Axis a;
    a.mid = MUL(w1, 1.0 / ADD(w1, w2)); a.split = SUB(1.0, a.mid);
    a.s = float4(MUL(p.sharp, w0), MUL(p.sharp, SUB(w1, a.mid)), MUL(p.sharp, SUB(w2, a.split)), MUL(p.sharp, w3));
    return a;
}
// (the sharpened taps are saturated: s0 ... s3 are a ... d in [0, 1])
float pass6(float b, float c, float s0, float s1, float s2, float s3, Axis w)
{
    return mad(s3, w.s.w, mad(s2, w.s.z, mad(s1, w.s.y, mad(s0, w.s.x, mad(b, w.mid, MUL(c, w.split))))));
}
half4 halves4(uint2 v) { return half4(halves(v.x), halves(v.y)); }
uint pack2(half2 v) { const uint16_t2 b = asuint16(v); return uint(b.x) | (uint(b.y) << 16); }
half4 texelC(uint i) { return halves4(tileC[i]); }
// A conversion takes the product or sum before it in one instruction with one rounding; the reference rounds that to f32 first
float2 once(float2 v) { return max(v, -65504.0); }
float4 once(float4 v) { return max(v, -65504.0); }
half2 round16(float2 v) { return halves(h4(float4(once(v), 0.0, 0.0)).x); }
half4 round16(float4 v) { return halves4(h4(once(v))); }
// The same for a number of the whole group, on the scalar unit (AGS converts on the vector unit); for results of 2^-14 or more
half near16(float v)
{
    const uint b = asuint(v), r = (b & 0x7fffffffu) + 0xfffu + ((b >> 13) & 1u);
    return asfloat16(uint16_t(((b >> 16) & 0x8000u) | ((r >> 13) - 0x1c000u)));
}
// a binary16 result to f32: the driver takes a multiply-add whose result is only widened in f32, without its rounding
float4 wide(half4 v) { return mad(float4(v), opaqueOne, 0.0); }
float wide(half v) { return mad(float(v), opaqueOne, 0.0); }
// The filter's kernel in a pixel's own directions: exponents e0 A^2 + e1 B^2 + e2 A B of the distances, rows of three taps along B
// whose centre moves by slope from row to row. posA, posB: the sub-pixels' two positions each, in one word. The exponents of a row r
// peak at top + 1 + r * lean along B (the pixel's own; f32); base: the index of the first row's texels in the tile
struct Kernel { half e0, e1, e2, slope, a0, along; uint posA, posB; float tile, lean, top, base; };
struct Sums { uint2 w, y; half4 eMax; uint4 yMax; };     // two sub-pixels a word: AMD's packed instructions
uint2 both(half v) { return pack2(v.xx).xx; }
void tap(uint2 e1w, uint db, uint2 lin, uint y, inout Sums f, bool start)
{
    const uint db2 = mul16(uint2(db, 0u), uint2(db, 0u)).x;
    const uint2 Ew = add16(mul16(uint2(db2, db2), e1w), lin);
    const half4 E = halves4(Ew);
    const uint2 ww = pack16(exp2(wide(E))), yw = both(halves(y).x);
    if (start) { f.y = mulr16(ww, yw); f.w = ww; f.yMax = y.xxxx; f.eMax = E; }
    else
    {
        f.y = add16(mul16(ww, yw), f.y); f.w = add16(f.w, ww);
        f.yMax = select(E >= f.eMax, y.xxxx, f.yMax); f.eMax = max(f.eMax, E);
    }
}
// One row of taps: all three, or the two on either side of its peak. start: they are the first of all
void taps(Kernel k, inout Sums f, uint r, uint count, bool start)
{
    const half row = k.a0 + half(r), zero = asfloat16(uint16_t(opaqueZero));
    half along = k.along;
    [unroll] for (uint n = 0u; n < r; ++n) along = mad(along, asfloat16(uint16_t(0x3C00u + opaqueZero)), k.slope);     // (three sums, not a product)
    const half bs = round(along) - half(1.0);
    const half2 dA = row - halves(k.posA), ac = mad(dA, (half2)k.e2, (half2)zero), sq = mad(dA * dA, (half2)k.e0, (half2)zero);
    const uint2 across = uint2(both(ac.x).x, both(ac.y).x), square = uint2(both(sq.x).x, both(sq.y).x), e1w = both(k.e1);
    uint db = sub16(uint2(both(bs).x, 0u), uint2(k.posB, 0u)).x, ti;
    uint2 lin = add16(mul16(uint2(db, db), across), square);
    if (count == 2u)
    {
        const float b0 = wide(bs);
        const bool past = mad(k.lean, float(r), k.top) > b0;         // the peak lies past the middle tap: leave out the first one
        const uint skip = past ? 0x3C003C00u : 0u;
        ti = uint(b0 + (past ? k.base + 1.0 : k.base)) + uint(ROW) * r;
        db = add16(uint2(db, 0u), uint2(skip, 0u)).x; lin = add16(mul16(uint2(skip, skip), across), lin);
    }
    else ti = uint(mad(float(row), float(ROW), float(bs) + k.tile));
    [unroll] for (uint j = 0u; j < count; ++j)
    {
        if (j > 0u) { db = add16(uint2(db, 0u), uint2(0x3C003C00u, 0u)).x; lin = add16(lin, across); }
        tap(e1w, db, lin, tileC[ti + j].x, f, start && j == 0u);
    }
}
// Rows 0 to 3, the outer ones where they count (most3: no exponent of row 3 is higher); the lowest of the sub-pixels' highest exponents
float rows(Kernel k, inout Sums f, uint count, bool every, bool first, float most3)
{
    [branch] if (first) { taps(k, f, 0u, count, true); taps(k, f, 1u, count, false); }
    else taps(k, f, 1u, count, true);
    taps(k, f, 2u, count, false);
    const float weakest = float(min(min(f.eMax.x, f.eMax.y), min(f.eMax.z, f.eMax.w)));
    [branch] if (every || !WaveActiveAllTrue(most3 < min(-25.0, weakest))) taps(k, f, 3u, count, false);
    return weakest;
}
// Row 0 after the later ones, where it has no weight but may hold a strongest tap: of two equal taps the later counts
void lateRow(Kernel k, inout Sums f)
{
    const half bs = round(k.along) - half(1.0);
    const half2 dA = k.a0 - halves(k.posA), across = mad(dA, (half2)k.e2, (half2)asfloat16(uint16_t(opaqueZero))), square = (dA * dA) * k.e0;
    const half2 db0 = bs - halves(k.posB);
    const uint ti = uint(mad(float(k.a0), float(ROW), float(bs) + k.tile));
    half4 lin[3];
    lin[0] = mad(db0.xyxy, across.xxyy, square.xxyy); lin[1] = lin[0] + across.xxyy; lin[2] = lin[1] + across.xxyy;
    [unroll] for (int j = 2; j >= 0; --j)
    {
        const half2 db = db0 + half(j);
        const half4 E = mad((db * db).xyxy, (half4)k.e1, lin[j]);
        f.yMax = select(E > f.eMax, tileC[ti + uint(j)].xxxx, f.yMax); f.eMax = max(f.eMax, E);
    }
}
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
    C = mad(hc, 1.0 - alphaC, MUL(now, alphaC));
}

// The luma history's filter at the four sub-pixels: 5 x 5 stored values around them, 2 x 2 results in the rows' order. The first
// pass takes its taps saturated, which only a luminance above 1000 (stored above 1) needs
float4 passes(float T[5][5], Axis cx, Axis cy, bool clamped)
{
    float R[5][2], Rs[5][2], lo[3][2], hi[3][2];
    { [unroll] for (uint r = 0; r < 5; ++r) [unroll] for (uint c = 0; c < 2; ++c)
    {
        R[r][c] = clamped ? pass6(T[r][c + 1], T[r][c + 2], saturate(T[r][c]), saturate(T[r][c + 1]), saturate(T[r][c + 2]), saturate(T[r][c + 3]), cx)
                          : pass6(T[r][c + 1], T[r][c + 2], T[r][c], T[r][c + 1], T[r][c + 2], T[r][c + 3], cx);
        Rs[r][c] = saturate(R[r][c]);
    } }
    { [unroll] for (uint r = 0; r < 3; ++r) [unroll] for (uint c = 0; c < 2; ++c)
    {
        lo[r][c] = min(T[r + 1][c + 1], T[r + 1][c + 2]); hi[r][c] = max(T[r + 1][c + 1], T[r + 1][c + 2]);
    } }
    float4 H;
    [unroll] for (uint s = 0; s < 4; ++s)
    {
        const uint sy = s >> 1, c = s & 1;
        const float v = pass6(R[sy + 1][c], R[sy + 2][c], Rs[sy][c], Rs[sy + 1][c], Rs[sy + 2][c], Rs[sy + 3][c], cy);
        H[s] = max(min(v, max(hi[sy][c], hi[sy + 1][c])), min(lo[sy][c], lo[sy + 1][c]));
    }
    return H;
}

[WaveSize(64)] [numthreads(256, 1, 1)]
void d4r_entry(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    lanes(group.xy);
    p = p_buf.Load<Params>(0);
    const float2 block = float2(group.xy * 16u);
    // the group's four waves are its quadrants of 8 x 8 pixels; four neighbouring lanes are 2 x 2 pixels
    const uint quadrant = WaveReadLaneFirst(index >> 6);
    const uint2 corner = group.xy * 16u + uint2((quadrant & 1u) * 8u, (quadrant >> 1) * 8u);
    const int2 pix = int2(corner + uint2((index & 1u) | ((index >> 1) & 6u), ((index >> 1) & 1u) | ((index >> 3) & 6u)));
    const float2 pc = float2(pix) + 0.5;
    const bool displayMv = (p.flags & 4u) != 0u;
    const uint2 bits = nearest_b.Load2(nearestBits(group.xy, uint(p.tokW)));
    const uint moved = ((quadrant & 2u) != 0u ? bits.y : bits.x) >> ((quadrant & 1u) * 16u) & 0xffffu;      // the wave's sub-blocks with a neighbour's motion

    // ------------------------------------------------------------ 1. the block's footprint of the current frame
    const int2 t0 = int2(roundHalfAway((block + 0.5) * p.out2rnd + p.rndOffs) - 4.0);          // (the reference's first texel)
    // The rows of taps reach 2 texels from a pixel, shifted by up to 1 texel a row, and a tap to either side (the tables' slopes are
    // within [-1, 1]; 1/16 covers the roundings): 225 texels at a ratio of 2, one for each lane
    const int2 g0 = int2(ceil((block + 0.5) * p.out2rnd + p.rndOffs - 2.5625)) - 1, g1 = int2(floor((block + 15.5) * p.out2rnd + p.rndOffs + 2.5625)) + 1;
    const int tw = g1.x - g0.x + 1, th = g1.y - g0.y + 1;
    const float rtw = 1.0 / float(tw);
    unbounded[quadrant] = uint16_t(0);
    [loop] for (int i = int(index); i < tw * th; i += 256)
    {
        const float row = floor(mad(float(i), rtw, 0.5 * rtw)), column = mad(row, -float(tw), float(i));       // i / tw, i % tw
        const float4 c = colorTex.Load(int3(int2(clamp(float2(column, row) + float2(g0 + p.colOrigin), float2(p.colOrigin), float2(p.colMax))), 0));
        const float3 rgb = max(c.rgb, 0.0);
        const float r4 = 0.25 * rgb.r;
        const float L = MUL(p.expo, mad(rgb.b, 0.25, mad(rgb.g, 0.5, r4)));
        const float co = MUL(p.expo, mad(rgb.b, -0.5, 0.5 * rgb.r)), cg = MUL(p.expo, mad(rgb.b, -0.25, mad(rgb.g, 0.5, -r4)));
#if LDR
        uint2 stored = h4(float4(L, co, cg, c.a));
        const bool high = WaveActiveAnyTrue(!(L < INF));
#else
        float k = 1.0 / (L + 1.0);
        const bool high = WaveActiveAnyTrue(!(L < 1000.0));
        [branch] if (high) k = select(L < 1000.0, k, compressLog(L.xxxx).x);
        uint2 stored = h4(once(float4(L * k, co * k, cg * k, c.a)));
#endif
        [branch] if (high)
        {
            const bool infinite = !(L < INF);
#if !LDR
            stored = infinite ? uint2(0x7E007E00u, (stored.y & 0xFFFF0000u) | 0x7E00u) : stored;        // (compressed: not a number)
#endif
            [branch] if (WaveActiveAnyTrue(infinite)) unbounded[quadrant] = uint16_t(1);
        }
        tileC[uint(mad(row, float(ROW), column)) + uint((g0.y - t0.y) * ROW + g0.x - t0.x)] = stored;
        tileC[uint(mad(column, float(ROW), row)) + uint(TILE + (g0.x - t0.x) * ROW + g0.y - t0.y)].x = stored.x;
    }
    GroupMemoryBarrierWithGroupSync();

    // ------------------------------------------------------------ the network's outputs for this pixel's 2x2 sub-block
    const uint2 token = corner >> 2;
    const uint headRow = (uint(p.tokW) & 0x3fffu) * 32u;             // bytes per row of tokens
    // the table: from bits 2 to 4 of the lane, which are x in the token, y in the token and x of the token, to the order in memory
    const uint2 hw = head_b.Load2(mad((index >> 5) & 1u, headRow, (((0x76325410u >> (index & 0x1cu)) & 7u) << 3) + ((token.y & 0x7ffu) * headRow + token.x * 32u)));
    const float x = clamp(0.5 * f16tof32(hw.y), -3.0, 3.0), x2 = MUL(x, x);
    const float sig = saturate(mad(MUL(MUL(x, ADD(x2, 27.0)), 1.0 / mad(x2, 9.0, 27.0)), 0.5, 0.5));

    // ------------------------------------------------------------ 2. motion: the nearest diagonal depth neighbour's, as the input stage chose it
    int2 mvAt;
    [branch] if (displayMv) mvAt = clampOrigin(pix, p.mvOrigin, p.mvMax);
    else
    {
        // (roundHalfAway without its negative side: a texel before the first is the first)
        const float2 x = pc * p.near2rnd + p.rndOffs;
        mvAt = int2(clamp(x + asfloat(0x3EFFFFFFu), 0.0, float2(p.mvMax - p.mvOrigin))) + p.mvOrigin;
        [branch] if (moved != 0u)
        {
            const uint sub = ((index >> 2) & 1u) | ((index >> 3) & 2u) | ((index >> 1) & 4u) | ((index >> 2) & 8u);
            [branch] if ((moved >> sub & 1u) != 0u)
            {
                const uint code = uint(nearest_b.Load<uint16_t>(nearestCodes(group.xy, uint(p.tokW)) + (quadrant * 16u + sub) * 2u)) >> ((index & 3u) * 4u);
                mvAt = clampOrigin(int2(roundHalfAway(x)) + int2(code & 3u, (code >> 2) & 3u) - 1, p.mvOrigin, p.mvMax);
            }
        }
    }
    const float2 mv = motionTex.Load(int3(mvAt, 0)).xy;
    const float2 q = mad(p.mvScale, mv + p.mvOffs, pc);                 // where this pixel was, in output pixels
    const float2 huv = place21(q * p.invOut);
    float3 hc = float3(histTex.SampleLevel(histS, huv, 0.0).rg, histCgTex.SampleLevel(histCgS, huv, 0.0).r);
    float ha = histATex.SampleLevel(histAS, huv, 0.0).r, s1 = sig;

    // ------------------------------------------------------------ 3. the luma history at the four sub-pixels
    float4 Hq;
    {
        const float2 h = mad(q - 0.5, 2.0, 0.5), base = floor(h - 0.5) + 0.5, fr = h - base;
        const Axis cx = axis(saturate(fr.x)), cy = axis(saturate(fr.y));
        // 5x5 sub-pixels from the first at b; a texel holds two in a row (x even, odd)
        const float2 b = base - 1.5, last = float2(p.outSize * 2 - 5);
        // Nearly every wave lies inside of the picture and has no luma of 0.99 or more there, where the storage changes its encoding
        // and the compression its formula
#if LDR
        const float limit = 0.99;
#else
        const float limit = min(0.99, 999.0 / (999.0 + p.expoRatio));
#endif
        bool plain = (p.flags & 1u) == 0u && p.expoRatio < INF && WaveActiveAllTrue(b.x >= 0.0 && b.y >= 0.0 && b.x <= last.x && b.y <= last.y);
        [branch] if (plain)
        {
            const float qx = floor(b.x * 0.5);
            const bool odd = b.x - 2.0 * qx > 0.5;
            const float2 ts = float2(p.invOut.x, 0.5 * p.invOut.y);
            float T[5][5];
            [unroll] for (uint r = 0; r < 4; r += 2)
            {
                const float v = ts.y * (b.y + 1.0 + float(r));
                const float2 u0 = float2(ts.x * (qx + 1.0), v), u1 = float2(ts.x * (qx + 2.0), v);
                const float4 r0 = hiresTex.GatherRed(hiresS, u0), g0 = hiresTex.GatherGreen(hiresS, u0);     // (w z over x y)
                const float4 r1 = hiresTex.GatherRed(hiresS, u1), g1 = hiresTex.GatherGreen(hiresS, u1);
                T[r][0] = odd ? g0.w : r0.w; T[r][1] = odd ? r0.z : g0.w; T[r][2] = odd ? g0.z : r0.z; T[r][3] = odd ? r1.z : g0.z; T[r][4] = odd ? g1.z : r1.z;
                T[r + 1][0] = odd ? g0.x : r0.x; T[r + 1][1] = odd ? r0.y : g0.x; T[r + 1][2] = odd ? g0.y : r0.y; T[r + 1][3] = odd ? r1.y : g0.y; T[r + 1][4] = odd ? g1.y : r1.y;
            }
            const int3 at = int3(int(qx), int(b.y) + 4, 0);
            const float2 f0 = hiresTex.Load(at), f1 = hiresTex.Load(at + int3(1, 0, 0)), f2 = hiresTex.Load(at + int3(2, 0, 0));
            T[4][0] = odd ? f0.y : f0.x; T[4][1] = odd ? f1.x : f0.y; T[4][2] = odd ? f1.y : f1.x; T[4][3] = odd ? f2.x : f1.y; T[4][4] = odd ? f2.y : f2.x;
            float most = 0.0;
            { [unroll] for (uint r = 0; r < 5; ++r) [unroll] for (uint c = 0; c < 5; ++c) most = max(most, T[r][c]); }
            plain = WaveActiveAllTrue(most < limit);
            [branch] if (plain)
            {
                Hq = passes(T, cx, cy, false);
#if !LDR
                // The history was compressed with last frame's exposure: v -> compress(ratio * expand(v))
                const float4 L = MUL(MUL(Hq, 1.0 / (1.0 - Hq)), p.expoRatio);
                Hq = MUL(L, 1.0 / (L + 1.0));
#endif
            }
        }
        [branch] if (!plain)
        {
            // the history covers whole blocks; a motion vector that is not a number takes its first texel, as sampling there does
            const int2 hi = ((p.outSize + 15) >> 4) * 32 - 1, ib = int2(max(b, -8.0));
            float T[5][5];
            [unroll] for (int r = 0; r < 5; ++r) [unroll] for (int c = 0; c < 5; ++c)
            {
                const int2 s = clamp(ib + int2(c, r), 0, hi);
                const float2 v = hiresTex.Load(int3(s.x >> 1, s.y, 0));
                const float t = (s.x & 1) != 0 ? v.y : v.x;
                T[r][c] = t < 0.99 ? t : mad(SUB(t, 0.99), 0.001, 0.99);        // (what the storage does to [0.99, 1))
            }
            Hq = passes(T, cx, cy, true);
#if !LDR
            Hq = compress4(MUL(expand4(Hq), p.expoRatio));
#endif
            const float2 qv = q * p.invOutValid;
            const bool none = (p.flags & 1u) != 0u || any(qv < 0.0) || any(qv > 1.0) || !(abs(Hq.x + Hq.y + Hq.z + Hq.w + hc.x + hc.y + hc.z + ha) < INF);
            Hq = none ? float4(0.0, 0.0, 0.0, 0.0) : Hq; hc = none ? float3(0.0, 0.0, 0.0) : hc; ha = none ? 1.0 : ha; s1 = none ? 1.0 : s1;
        }
    }
    const float f343 = mad(s1, 1.0 - ha, ha), ss = MUL(s1, s1), f344 = mad(ha, 1.0 - ss, ss);

    // ------------------------------------------------------------ the current colour, bilinear from the tile, in binary16
    // the positions of the pixel and of its sub-pixels in the tile
    const float2 origin = float2(t0);
    const float2 at = mad(pc, p.out2rnd, p.rndOffs) - origin;
    const half2 u = round16(at);
    const float2 near0 = mad(mad(pc, 2.0, -0.5), p.sub2rnd, p.rndOffs) - origin, near1 = mad(mad(pc, 2.0, 0.5), p.sub2rnd, p.rndOffs) - origin;
    const uint2 sub = h4(once(float4(near0.x, near1.x, near0.y, near1.y)));     // x of both columns, y of both rows
    const half2 uf0 = floor(u), uf = u - uf0, ug = half(1.0) - uf;
    const uint ci = uint(mad(float(uf0.y), float(ROW), float(uf0.x)));
    half4 cur = texelC(ci) * (ug.x * ug.y);
    cur = mad(texelC(ci + 1u), (half4)(uf.x * ug.y), cur);
    cur = mad(texelC(ci + ROW), (half4)(ug.x * uf.y), cur);
    cur = mad(texelC(ci + ROW + 1u), (half4)(uf.x * uf.y), cur);
    // "bright" anywhere in the 2x2 pixels
    float lit = wide(cur.x);
    lit = max(lit, QuadReadAcrossX(lit));
    lit = max(lit, QuadReadAcrossY(lit));

    // ------------------------------------------------------------ 4. the network's kernel on the current luma, in binary16
    const half zero = asfloat16(uint16_t(opaqueZero));          // (keeps a product's rounding where a sum follows)
    // round(8 v / (1 + |v|)) of the network's two values, whose sum and quotient the reference rounds to binary16. For every v of
    // binary16 the quotient in f32 leads to the same step (p.lutScale is 8; what is not a number takes the lowest)
    const half2 hm = halves(hw.x), hd = half(1.0) + abs(hm);
    const half2 mi = min(max(round(halves(h4(float4(float2(hm) * (8.0 / float2(hd)), 0.0, 0.0)).x)), half(-8.0)), half(7.0));
    // 256: the tables of a settled pixel. Its weight in the history is minAlpha, which the store cuts to just under alphaThr; rounded it
    // would be alphaThr itself, and no pixel settled. 0x1000 (FrameFlagRoundHistory) leaves these tables out: they draw thin lines as dots
    const bool settled = p.alphaThr > f343 && (p.flags & 0x1000u) == 0u;
    const float table = float((((p.flags >> 8) & 15u) << 11) + 136u);
    const float bright = lit > 0.8 ? table + 1024.0 : table, quiet = (sig < 0.25 && f343 < 0.25) ? 512.0 : 0.0;
    const uint entry = uint(mad(float(mi.x), 16.0, float(mi.y)) + bright + quiet) + (settled ? 256u : 0u);
    const uint4 le = lut_e[entry];
    Kernel k;
    k.e0 = halves(le.x).x; k.e2 = halves(le.y).x; k.slope = halves(le.y).y;
    k.e1 = mad(halves(le.x).y, asfloat16(uint16_t(0x3C00u + opaqueZero)), zero);     // (times 1: a register's low half goes into both halves for free)
    const half slope = k.slope, e5 = halves(le.z).y, e6 = halves(le.w).x;
    const bool alongX = asuint16(halves(le.z).x) == uint16_t(0);     // rows of taps step in y, taps within a row in x
    k.tile = alongX ? 0.0 : float(TILE);
    // the sub-pixels as (A0 B0, A0 B1, A1 B0, A1 B1), A across the rows of taps and B along them
    k.posA = alongX ? sub.y : sub.x; k.posB = alongX ? sub.x : sub.y;
    const half2 posA = halves(k.posA), posB = halves(k.posB);
    const half cA = alongX ? u.y : u.x, cB = alongX ? u.x : u.y;
    k.a0 = floor(cA) - half(1.0);
    k.along = cB + mad(k.a0 - cA, slope, zero);
    // No exponent of a row exceeds dA^2 (e0 - e2^2 / (4 e1)), the most that its parabola reaches between the taps; 1.5% of e0
    // cover the roundings. A row without a weight (2^-25 is 0 in binary16) and without a sub-pixel's strongest tap is left out
    const float e1 = float(halves(le.x).y), e2 = float(k.e2), a0 = wide(k.a0), lean = e2 * (-0.5 / e1), ridge = mad(e2, 0.5 * lean, 0.985 * float(k.e0));
    // (but a texel that is not a number counts whatever its weight)
    const bool every = WaveActiveAnyTrue(any(unbounded != uint16_t(0)));
    const float d0 = float(posA.x) - a0, d3 = a0 + 3.0 - float(posA.y);
    const float most0 = d0 * d0 * ridge, most3 = d3 * d3 * ridge;
    // Two taps a row where the third weighs nothing in the whole wave: one texel or more from the pixel's own peak, that is 1 - reach or
    // more from each sub-pixel's (0.008: a binary16 position's rounding). An exponent below -24.25 there is below -24 after all of its
    // roundings, and its weight, cut to binary16, 0. (-80: a reach of up to 0.45, so that it is no sub-pixel's strongest tap either)
    const float halfStep = 0.5 * max(abs(p.sub2rnd.x), abs(p.sub2rnd.y)) + 0.008, clear = mad(abs(lean), -halfStep, 1.0 - halfStep);
    const bool two = !every && WaveActiveAllTrue(max(e1, -80.0) * clear * clear < -24.25), first = every || !WaveActiveAllTrue(most0 < -25.0);
    k.lean = lean; k.top = mad(lean, a0 - (alongX ? at.y : at.x), (alongX ? at.x : at.y) - 1.0); k.base = mad(a0, float(ROW), k.tile);
    Sums f; float weakest;
    [branch] if (two) weakest = rows(k, f, 2u, every, first, most3);
    else weakest = rows(k, f, 3u, every, first, most3);
    [branch] if (!first && !WaveActiveAllTrue(most0 < weakest)) lateRow(k, f);
    // Where every exponent is below -12 the filter is the luma of its strongest tap, the later of two equal ones
    const half4 yMax = half4(halves(f.yMax.x).x, halves(f.yMax.y).x, halves(f.yMax.z).x, halves(f.yMax.w).x);
    half4 F = select(f.eMax < half(-12.0), yMax, round16(wide(halves4(f.y)) * (1.0 / wide(halves4(f.w))))), conf;
    const half4 filtered = F;
    // (a texel that is not a number makes the sum one, which round16 loses)
#define UNBOUNDED select(and(f.eMax >= half(-12.0), (asuint16(halves4(f.y)) & uint16_t(0x7C00)) == uint16_t(0x7C00)), asfloat16(uint16_t(0x7E00)), filtered)
    // A blend in linear light alone takes such a value for 0, and only another one in the wave leads to the rare branch: known before it
    const bool early = LIN_BLEND >= 1.0;
    if (early) [branch] if (every) F = UNBOUNDED;
    // ------------------------------------------------------------ 5. blend
    {
        const half2 dA = round(posA) - posA;
        const half4 ln = mad(dA.xxyy, (half4)slope, posB.xyxy), dB = abs(round(ln) - ln);
        const half2 k2 = half2(near16(p.kA), near16(p.kB));
        const half kA = alongX ? k2.y : k2.x, kB = alongX ? k2.x : k2.y;
        const half2 sA = mad(saturate(mad(abs(dA), (half2)kA, (half2)4.5)), (half2)e5, (half2)e6);
        conf = mad(saturate(mad(dB, (half4)kB, (half4)4.5)), sA.xxyy, (half4)zero);
    }
    { const half2 f2 = alongX ? F.yz : F.zy, c = alongX ? conf.yz : conf.zy; F.yz = f2; conf.yz = c; }
    const half2 c18 = half2(near16(p.c184), near16(p.c186));
    const half hv = round16(float2(f343, 0.0)).x, hv2 = half(0.1) + mad(half(0.9), hv, zero);
    const half lo = mad(hv - c18.x, c18.y, zero), hi = mad(hv2 - c18.x, c18.y, zero);
    const half one = asfloat16(uint16_t(0x3C00u + opaqueZero));  // (keeps the order of a sum)
    const half avg = half(0.25) * mad(mad(conf.x, one, conf.z), one, mad(conf.y, one, conf.w));
    const float alphaC = wide(saturate(mad(avg, hv2 - hi, hi)));
    const float4 bl = wide(saturate(mad(conf, (half4)(hv - lo), (half4)lo))), now4 = wide(cur);
    float3 now = now4.xyz, C; float4 lum = float4(F), N; float Nm;
    blend(Hq, hc, lum, now, bl, alphaC, N, Nm, C);
    // a value that is not finite: the current frame counts as black there
    [branch] if ((every && !early) || WaveActiveAnyTrue(!(abs(Nm + C.x + C.y + C.z) < INF)))
    {
        [branch] if (every && !early)
        {
            F = UNBOUNDED;
            const half2 f2 = alongX ? F.yz : F.zy; F.yz = f2; lum = float4(F);
        }
        const bool bad = !(abs(now.x + now.y + now.z + lum.x + lum.y + lum.z + lum.w) < INF);
        now = bad ? float3(0.0, 0.0, 0.0) : now; lum = bad ? float4(0.0, 0.0, 0.0, 0.0) : lum;
        blend(Hq, hc, lum, now, bl, alphaC, N, Nm, C);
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
        enc = max(N, mad(SUB(N, 0.99), 1000.0, 0.99));                      // (the inverse of the decoding above)
        gain = expandK(Nm);
    }
    const uint2 encoded = h4(enc);
    hiresOut[uint2(pix.x, pix.y * 2)] = halves4(encoded);
    hiresOut[uint2(pix.x, pix.y * 2 + 1)] = halves4(encoded.yx);
    const float2 chroma = MUL(MUL(C.yz, 1.0 / max(C.x, 1e-5)), Nm);
    {
        // chroma limited so that the RGB it stands for stays non-negative
        const float Y = max(Nm, 0.0);
        const float lim = max(max(Y, 1e-5 - chroma.y), max(chroma.y - chroma.x, chroma.x + chroma.y) + 1e-5);
        const float2 c = chroma * (lim > Y ? Y / lim : 1.0);
        const float a = saturate(max(f344 / (f344 + 1.0), p.minAlpha));
        histOut[uint2(pix)] = float2(Y, c.x); histCgOut[uint2(pix)] = c.y; histAOut[uint2(pix)] = a;      // (truncated, as in the reference)
    }
    [branch] if (any(int2(corner) + 8 > p.outSize)) { if (any(pix >= p.outSize)) return; }     // (at the picture's right and lower edge alone)
    const float3 ycc = MUL(MUL(float3(Nm, chroma), gain), 1.0 / p.expo);
    finalOut[uint2(p.outOrigin + pix)] = float4(outputCode(float3(SUB(ADD(ycc.x, ycc.y), ycc.z), ADD(ycc.z, ycc.x), SUB(SUB(ycc.x, ycc.y), ycc.z)), LAST_CODE), now4.a);
}
