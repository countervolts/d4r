// Preset K's input stage inside the waves of its first layer (layer_k_front.hlsl, and FRONT in layer_k_x64.hlsl): input_k64.hlsl's formulas for
// 8 x 2 tokens, 32 x 8 pixels, at a time, a sub-block of 2 x 2 pixels a lane. By itself that stage waits for the memory most of its time and
// writes tokens that the first layer reads again; here the waves that compute fill its waits.
// That takes the hardware's priority among waves: the driver raises a wave's at its start and lowers it behind the first load from memory that
// stands outside of every loop with a hundred vector instructions behind it. So all of the requests here stand inside of the loop over the
// window's four strips, the first one's too, and the layers ask for their weights behind it: until then a wave goes before those that compute.
#include "input_k64.hlsli"
// texels a row of the shared memory: 32 pixels at the smallest upscaling ratio, their neighbours and a texel of rounding. A lane fills one in
// each of TURNS blocks of BLOCK columns
#ifndef ROW
#define ROW 36
#endif
#if ROW == 24
#define TURNS 3
#define BLOCK 8u
#define ROWS 8u
#else
#define TURNS 6
#define BLOCK 6u
#define ROWS 10u
#endif
#define HOLD_IN nearest_b

// shared memory, in words, of the texel at: its exposed Y, Co, Cg and the weight in the average; logK of that Y; the depth, larger = nearer.
// WIDE: and the three times logK, which leaves the sums' loop nine products less for a third more memory.
// Once the strip has used the last two, its features and its pixels' mismatches lie there; and after the last one the values of all four
#define TEXELS (ROW * ROWS)
#if WIDE
#define DEPTH_(at) (4u * (at) + 3u)
#define SCALED(at) (4u * (at))
#define TILE_C (4u * TEXELS)
#define FRONT_WORDS (8u * TEXELS)
#else
#define DEPTH_(at) (at)
#define TILE_K TEXELS
#define TILE_C (2u * TEXELS)
#define FRONT_WORDS (6u * TEXELS)
#endif
groupshared uint SM[FRONT_WORDS > SM_LEAST ? FRONT_WORDS : SM_LEAST];

// the render texel of a position in output pixels: to the nearest, halves away from zero (0x3EFFFFFF: the float below 0.5)
#define PLACE_OF(at, scale, offset) ADD(mad(at, scale, -0.5), offset)
float rounded(float x) { return trunc(x + asfloat((asuint(x) & 0x80000000u) | 0x3EFFFFFFu)); }
// Three places at once, less the texel `base`: 0, or where one on any lane can lie before the first texel's middle (below) the least of all
uint3 nearest(float3 x, bool below, int base)
{
    uint3 n = uint3(int3(x + asfloat(0x3EFFFFFFu)));
    [branch] if (below) n = uint3(int3(select(x < 0.0, x - asfloat(0x3EFFFFFFu), x + asfloat(0x3EFFFFFFu))) - base);
    return n;
}
// a b + c, a below 2^24: of 32-bit factors a product takes four times as long
uint mad24(uint a, uint b, uint c) { return (a & 0xffffffu) * b + c; }
// an image's own texel of that number: the nearest one inside
int inside(int v, int origin, int size) { return min(max(v + origin, origin), origin + size); }
// The nearest of the diagonal neighbours, the first of equal ones, where the surface bends towards them: where d0 is less than this edge, or than
// the nearest if that is less. (One of the two factors is 0: the reference fuses the product with regular depth, and rounds it with inverted depth)
float bend(float d0, float dmm, float dpm, float dmp, float dpp)
{
    const bool regular = (p.flags & 2u) != 0u;
    return mad(d0, regular ? 0.001 : 0.0, mad(max(dmm + dpp, dpm + dmp), 0.5, -MUL(d0, regular ? 0.0 : 0.001)));
}
// The step to it, in texels; none where the pixel keeps its own. minus: -1, in a register of the lane's. (A choice between two constants takes an
// instruction that names the comparison's mask as an operand, and there AMD's compiler can leave out the wait for the comparison: windows-k-tuning.md)
int2 choose(float edge, float d0, float dmm, float dpm, float dmp, float dpp, int minus, inout bool moved)
{
    const float above = max(dmm, dpm), most = max(above, max(dmp, dpp));
    const bool up = above == most, left = (up ? dmm : dmp) == most, away = d0 < edge + min(most - edge, 0.0);
    moved = or(moved, away);
    return int2(away ? (left ? minus : 1) : 0, away ? (up ? minus : 1) : 0);
}
// Leaves the four pixels' choice to the output stage: of each of the strip's four groups of 2 x 2 tokens, which lie within a block, sixteen
// bits, and the codes of those that are set, four bits a pixel: x + 1 + 4 (y + 1). The pixels are in the lane's own order: pixel k is the
// sub-block's k ^ order. column: the lane's of tokens, top: the first of the strip's two rows, which lie in the same block. Tokens outside of
// the picture have no place there
void tell(int column, int top, bool moved)
{
    const uint2 bits = WaveActiveBallot(moved).xy;
    [branch] if (and(top >= 0, top < pH))
    {
        const uint at = nearestBits(uint2(0u, uint(top) >> 2), uint(p.tokW)) + (uint(top) & 2u) * 2u;
        [branch] if (and((lane & 15u) == 0u, uint(column) < uint(pW)))
            nearest_b.Store<uint16_t>((uint(column) >> 2) * 8u + ((uint(column) & 2u) + at), uint16_t((lane < 32u ? bits.x : bits.y) >> (lane & 16u)));
    }
}
void tell(int column, int top, bool moved, int2 step[4], uint order)
{
    tell(column, top, moved);
    [branch] if (and(top >= 0, top < pH))
    {
        const uint at = nearestCodes(uint2(0u, uint(top) >> 2), uint(p.tokW)) + (uint(top) & 2u) * 32u;
        [branch] if (and(moved, uint(column) < uint(pW)))
        {
            uint codes = 21845u;
            FOR(k, 4) codes += uint(step[k].x + 4 * step[k].y) << (4u * (k ^ order));
            nearest_b.Store<uint16_t>((uint(column) >> 2) * 128u + ((uint(column) & 2u) * 16u + ((lane & 15u) * 2u + at)), uint16_t(codes));
        }
    }
}
uint joined(half2 v) { const uint16_t2 b = asuint16(v); return uint(b.x) | (uint(b.y) << 16); }
#define TEXEL4(at) asfloat(uint4(SM[at], SM[(at) + 1u], SM[(at) + 2u], SM[(at) + 3u]))
// one of a sub-block's 3 x 3 texels, the one d behind the first: weighted sums, and the range
void add(uint first, uint d, inout float3 S, inout float3 lo, inout float3 hi)
{
    const float4 c = TEXEL4(first + (TILE_C + 4u * d));
#if LDR
    S = ADD(c.xyz, S);
#else
    S = mad(c.www, c.xyz, S);
#endif
#if WIDE
    const float3 L = asfloat(uint3(SM[first + SCALED(d)], SM[first + (SCALED(d) + 1u)], SM[first + (SCALED(d) + 2u)]));
#else
    const float3 L = MUL(c.xyz, asfloat(SM[(first >> 2) + (TILE_K + d)]));
#endif
    if (d == 0u) { lo = L; hi = L; }
    else { lo = min(lo, L); hi = max(hi, L); }
}

// The values of the window's 8 x 8 tokens, mirrored into the picture. f[w]: the lane's part of those of two rows of tokens as the first layer's
// operand. whole: all of the window's tokens lie in the picture
void front(const int X0, const int Y0, const bool whole, out uint2 f[4])
{
    const bool displayMv = (p.flags & 4u) != 0u;
    const float facing = 1.0 - float(p.flags & 2u);                                     // (1 or -1)
    // the lane's lowest bits are the sub-block, then the token of 2 x 2, whose four groups lie side by side
    const uint2 sub = uint2(lane & 1u, (lane >> 1) & 1u), own = uint2(((lane >> 2) & 1u) | ((lane >> 3) & 6u), (lane >> 3) & 1u);
    // Its pixels begin with the one whose luma and motion the network takes: column 1 - sub.y, row sub.x
    const uint order = (sub.y ^ 1u) | (sub.x << 1);
    const float2 alongX = sub.y != 0u ? float2(0.5, 1.5) : float2(1.5, 0.5), alongY = sub.x != 0u ? float2(1.5, 0.5) : float2(0.5, 1.5);

    // ------------------------------------------------------------ what all four strips have in common: the columns
    int column = X0 + int(own.x), box = X0;
    [branch] if (!whole) { column = mirror(column, pW); box = clamp(X0, 0, pW - 8); }
    const float X = float(uint(column) * 4u + sub.x * 2u), middleX = float(uint(column) * 4u + 2u);
    const float2 px = X + alongX;
    const float leastX = PLACE_OF(float(box * 4) + 0.5, p.out2rnd.x, p.rndOffs.x);
    const int firstX = int(rounded(leastX)) - 1, baseX = leastX < 0.0 ? firstX + 1 : 0;
    const uint3 nx = nearest(PLACE_OF(float3(px, X + 1.0), p.out2rnd.x, p.rndOffs.x), leastX < 0.0, baseX);     // (the third: the sub-block's centre)
    const uint3 ax = nx - uint(firstX + 1 - baseX);                                     // (of the texel one up and one to the left)
#if ROW == 24
    const uint fill = lane;
#else
    const uint fill = lane < BLOCK * ROWS ? lane : lane - BLOCK * ROWS;                 // (four lanes too many: they bring the first one's texels once more)
#endif
    int2 tx[TURNS], mx[2];
    FOR(j0, TURNS)
    {
        const int v = firstX + int(fill % BLOCK + BLOCK * j0);
        tx[j0] = int2(inside(v, p.colOrigin.x, p.colSize.x), inside(v, p.depOrigin.x, p.depSize.x));
    }
    FOR(k0, 2) { const int v = int(nx[k0]) + (baseX + p.mvOrigin.x); mx[k0] = int2(v, min(max(v, p.mvOrigin.x), p.mvOrigin.x + p.mvSize.x)); }      // (a pixel's texel, and inside of the picture)
    const uint to = (fill / BLOCK) * uint(ROW) + fill % BLOCK;

    // The output stage rounds once on the way to a pixel's texel, this one twice: a window where that may give another texel chooses anew for
    // the output stage. (x - (n - 0.5) has the sign of the exact difference; x - n is -0.5 at x = 0.49999997, n = 1 as well.) Half of the
    // lanes look at the columns, half at the rows
    bool odd;
    {
        const bool down = lane >= 32u;
        float at = float(lane & 31u) + (down ? float(4 * Y0) + 0.5 : float(4 * X0) + 0.5);
        [branch] if (!whole) at = float(uint(mirror((down ? Y0 : X0) + int((lane >> 2) & 7u), down ? pH : pW)) * 4u + (lane & 3u)) + 0.5;
        const float scale = down ? p.out2rnd.y : p.out2rnd.x, offset = down ? p.rndOffs.y : p.rndOffs.x;
        const float x = mad(at, scale, SUB(offset, 0.5)), off = SUB(x, SUB(rounded(PLACE_OF(at, scale, offset)), 0.5));
        odd = !WaveActiveAllTrue(off >= 0.0 && off < 1.0 && x > -0.5);
    }

    // the first row of a strip's texels, and the request for them
#define TOP(w) (whole ? Y0 + 2 * int(w) : min(mirror(Y0 + 2 * int(w), pH), mirror(Y0 + 2 * int(w) + 1, pH)))
#define LEAST_Y(w) PLACE_OF(float(TOP(w) * 4) + 0.5, p.out2rnd.y, p.rndOffs.y)
#define FIRST_Y(w) (int(rounded(LEAST_Y(w))) - 1)
#define ASK_TEXELS(w) \
    { \
        const int v = FIRST_Y(w) + int(fill / BLOCK), yc = inside(v, p.colOrigin.y, p.colSize.y), yd = inside(v, p.depOrigin.y, p.depSize.y); \
        FOR(j, TURNS) { colour[j] = colorTex.Load(int3(tx[j].x, yc, 0)).rgb; depth[j] = depthTex.Load(int3(tx[j].y, yd, 0)).r; } \
    }
    // and their way into the shared memory
#if WIDE
#define KEEP_DEPTH const float K = logK(Y); const float3 L = MUL(float3(Y, chroma), K); \
        SM[SCALED(at)] = asuint(L.x); SM[SCALED(at) + 1u] = asuint(L.y); SM[SCALED(at) + 2u] = asuint(L.z); SM[DEPTH_(at)] = asuint(facing * depth[t]);
#else
#define KEEP_DEPTH SM[DEPTH_(at)] = asuint(facing * depth[t]); SM[TILE_K + at] = asuint(logK(Y));
#endif
#define STORE_TEXELS \
    FOR(t, TURNS) \
    { \
        const uint at = to + BLOCK * t; \
        const float3 rgb = MUL(p.expo, max(colour[t], 0.0)); \
        const float Y = mad(rgb.b, 0.25, mad(rgb.r, 0.25, 0.5 * rgb.g)); \
        const float2 chroma = float2(mad(rgb.b, -0.5, 0.5 * rgb.r), mad(rgb.b, -0.25, mad(rgb.r, -0.25, 0.5 * rgb.g))); \
        KEEP_DEPTH \
        SM[TILE_C + 4u * at + 3u] = asuint(max(1.0 / ADD(Y, 1.0), p.minW)); \
        SM[TILE_C + 4u * at] = asuint(Y); SM[TILE_C + 4u * at + 1u] = asuint(chroma.x); SM[TILE_C + 4u * at + 2u] = asuint(chroma.y); \
    }

    const uint turn = (lane << 4) + opaqueWord;          // (by half a word on the sub-block's right)
    const int minus = ~int(lane & opaqueZero);
    const float ownY = float(own.y * 4u + sub.y * 2u), ownMiddleY = float(own.y * 4u + 2u);
    uint2 v[4];
    FOR(w0, 4) v[w0] = uint2(0u, 0u);
    ROLLED(w, 4)
    {
        float3 colour[TURNS]; float depth[TURNS];
        [branch] if (w == 0u)
        {
            ASK_TEXELS(0u)
            STORE_TEXELS
        }
        WAVE_SYNC

        // ------------------------------------------------------------ 2. the four pixels' motion, from the nearest diagonal depth neighbour
        const int top = Y0 + 2 * int(w);
        const float leastY = LEAST_Y(w);
        float Y = ownY + float(4 * top), middleY = ownMiddleY + float(4 * top);
        [branch] if (!whole) { const uint row = uint(mirror(top + int(own.y), pH)); Y = float(row * 4u + sub.y * 2u); middleY = float(row * 4u + 2u); }
        const float2 py = Y + alongY;
        const int least = int(rounded(leastY)), baseY = leastY < 0.0 ? least : 0;
        const uint3 ny = nearest(PLACE_OF(float3(py, Y + 1.0), p.out2rnd.y, p.rndOffs.y), leastY < 0.0, baseY);
        const uint ahead = uint(ROW * (baseY - least));
        const uint3 ay = uint3(mad24(ny.x, ROW, ahead), mad24(ny.y, ROW, ahead), mad24(ny.z, ROW, ahead));
        const float now = asfloat(SM[((ay.x + ax.x) << 2) + (TILE_C + 4u * (ROW + 1u))]);           // Y at the first pixel
        int2 at4[4];
        [branch] if (displayMv)                         // display-resolution vectors belong to the pixel itself
        {
            FOR(k, 4) at4[k] = int2(inside(int(px[k & 1u]), p.mvOrigin.x, p.mvSize.x), inside(int(py[k >> 1]), p.mvOrigin.y, p.mvSize.y));
        }
        else
        {
            // the five depths of each pixel. Where none of the wave's lies below its edge, and that is half of the strips, there is nothing to choose
            float edge[4], d0[4], dmm[4], dpm[4], dmp[4], dpp[4];
            FOR(k, 4)
            {
#if WIDE
                const uint at = (ay[k >> 1] + ax[k & 1u]) << 2;
#define DEPTH_AHEAD(n) asfloat(SM[at + (4u * (n) + 3u)])
#else
                const uint at = ay[k >> 1] + ax[k & 1u];
#define DEPTH_AHEAD(n) asfloat(SM[at + (n)])
#endif
                d0[k] = DEPTH_AHEAD(ROW + 1u); dmm[k] = DEPTH_AHEAD(0u); dpm[k] = DEPTH_AHEAD(2u); dmp[k] = DEPTH_AHEAD(2u * ROW); dpp[k] = DEPTH_AHEAD(2u * ROW + 2u);
                edge[k] = bend(d0[k], dmm[k], dpm[k], dmp[k], dpp[k]);
            }
            const int2 row = int2(ny.xy) + (p.mvOrigin.y + baseY);
            [branch] if (WaveActiveAnyTrue(or(or(d0[0] < edge[0], d0[1] < edge[1]), or(d0[2] < edge[2], d0[3] < edge[3]))))
            {
                int2 step[4]; bool moved = false;
                FOR(k2, 4)
                {
                    step[k2] = choose(edge[k2], d0[k2], dmm[k2], dpm[k2], dmp[k2], dpp[k2], minus, moved);
                    at4[k2] = min(max(int2(mx[k2 & 1u].x, row[k2 >> 1]) + step[k2], p.mvOrigin), p.mvOrigin + p.mvSize);
                }
                [branch] if (!odd) tell(X0 + int(own.x), top, moved, step, order);
            }
            else
            {
                FOR(k2, 4) at4[k2] = int2(mx[k2 & 1u].y, min(max(row[k2 >> 1], p.mvOrigin.y), p.mvOrigin.y + p.mvSize.y));
                [branch] if (!odd) tell(X0 + int(own.x), top, false);
            }
        }
        float2 vectors[4];
        FOR(k3, 4) vectors[k3] = motionTex.Load(int3(at4[k3], 0)).xy;
        [branch] if (w < 3u) ASK_TEXELS(w + 1u)
        HOLD(FOR(k4, 4) { keep ^= asuint(vectors[k4].x) ^ asuint(vectors[k4].y); } FOR(j2, TURNS) { keep ^= asuint(colour[j2].x) ^ asuint(colour[j2].y) ^ asuint(colour[j2].z) ^ asuint(depth[j2]); })

        // ------------------------------------------------------------ 3. the 3 x 3 texels around the sub-block's centre
        const uint ci = (ay.z + ax.z) << 2;
        float3 S = float3(0.0, 0.0, 0.0), lo = 0.0, hi = 0.0;       // (nothing but broken texels: the range is no number, the mismatch 1)
        // (row after row: nine reads under way at once would take more registers than anything else here)
#define ROW_DONE HOLD(FOR(ka, 3) { keep ^= asuint(S[ka]) ^ asuint(lo[ka]) ^ asuint(hi[ka]); })
        add(ci, 0u, S, lo, hi); add(ci, 1u, S, lo, hi); add(ci, 2u, S, lo, hi);
        ROW_DONE
        add(ci, ROW, S, lo, hi); add(ci, ROW + 1u, S, lo, hi); add(ci, ROW + 2u, S, lo, hi);
        ROW_DONE
        add(ci, 2u * ROW, S, lo, hi); add(ci, 2u * ROW + 1u, S, lo, hi); add(ci, 2u * ROW + 2u, S, lo, hi);

        // ------------------------------------------------------------ the history's colour at the pixels' places, and the previous feature at one
        [branch] if (or(p.mvOffs.x != 0.0, p.mvOffs.y != 0.0)) FOR(k5, 4) vectors[k5] += p.mvOffs;
        float2 q[4]; float2 dq0;
        FOR(k5a, 4)
        {
            const float2 dq = MUL(p.mvScale, vectors[k5a]);
            if (k5a == 0u) dq0 = dq;
            q[k5a] = ADD(float2(px[k5a & 1u], py[k5a >> 1]), dq);
        }
        // Whether one of the sub-block's lies outside. Seldom any of a wave's does: as numbers without a sign the negative ones are the greatest
        const uint2 utmost = max(max(asuint(q[0]), asuint(q[1])), max(asuint(q[2]), asuint(q[3])));
        const bool2 within = asuint(asfloat(utmost) * p.invValid) < 0x3F7FFFF0u;
        const bool border = (p.flags & 1u) != 0u || !WaveActiveAllTrue(and(within.x, within.y));
        uint outside;
        [branch] if (border)
        {
            const float2 lowest = min(min(q[0], q[1]), min(q[2], q[3])), highest = max(max(q[0], q[1]), max(q[2], q[3])) * p.invValid;
            outside = or((p.flags & 1u) != 0u, or(min(lowest.x, lowest.y) < 0.0, max(highest.x, highest.y) > 1.0)) ? 1u : 0u;
        }
        float16_t3 h[4];
        FOR(k6, 4) { const float2 uv = place21(q[k6] * p.invHist); h[k6] = float16_t3(histTex.SampleLevel(histS, uv, 0.0).rg, histCgTex.SampleLevel(histCgS, uv, 0.0).r); }
        const float16_t4 seen = featTex.SampleLevel(featS, place21(ADD(float2(middleX, middleY), dq0) * p.tok2uv), 0.0);
        HOLD(FOR(k7, 4) { keep ^= uint(asuint16(h[k7].x)) ^ uint(asuint16(h[k7].y)) ^ uint(asuint16(h[k7].z)); } keep ^= uint(asuint16(seen.x)) ^ uint(asuint16(seen.y)) ^ uint(asuint16(seen.z)) ^ uint(asuint16(seen.w));)

        const float3 mean = MUL(S, asfloat(0x3DE38E39u));
#if LDR
        const float3 average = mean;
#else
        const float3 average = MUL(mean, 1.0 / max(SUB(1.0, mean.x), p.minW));
#endif
        const float3 A = MUL(average, logK(average.x)), range = hi - lo, scale = 1.0 / mad(range, 8.0, 1.0);

        // ------------------------------------------------------------ 4. how far the history lies outside of them
#if !LDR
        // The expansion of a stored luma v: 1 / (1 - v), logarithmic from the knee. A wave without any luma that high takes the first alone
        // (1 - v is 0.00098 for the first number in binary16 beyond the knee, 0.00146 for the last one below)
        float rest[4], E[4];
        FOR(k8, 4) rest[k8] = mad(float(h[k8].x), -opaqueOne, 1.0);
        FOR(k9, 4) E[k9] = 1.0 / rest[k9];
        [branch] if (!WaveActiveAllTrue(min(min(rest[0], rest[1]), min(rest[2], rest[3])) > 0.0012))
            FOR(k10, 4)
            {
                const float l = float(h[k10].x);
                E[k10] = l < KNEE ? E[k10] : MUL(SUB(exp2(MUL(MUL(ADD(l, asfloat(0x3C4FAE29u)), 9.0), asfloat(0x3FB8AA3Bu))), 1.0), 1.0 / MUL(l, 9.0));
            }
#endif
        float3 l[4]; float m[4];
#if LDR
        FOR(k11, 4) l[k11] = float3(h[k11]);
#else
        FOR(k11, 4) l[k11] = MUL(MUL(float3(h[k11]), E[k11]), p.expoRatio);
#endif
        float before = l[0].x;
#define BEYOND(k) mad(range, -0.5, abs(SUB(A, MUL(l[k], logK(l[k].x)))))
        // The sum of the three parts ends at 1, and so can each of them. Not where a range is no number, or more than any: there the limits'
        // order matters
        [branch] if (WaveActiveAllTrue(scale.x * scale.y * scale.z > 0.0))
            FOR(k12, 4) { const float3 d = saturate(MUL(BEYOND(k12), scale) * float3(2.0, 0.5, 0.5)); m[k12] = saturate(d.z + (d.x + d.y)); }
        else
            FOR(k13, 4) { const float3 d = MUL(max(BEYOND(k13), 0.0), scale); m[k13] = min(mad(d.z, 0.5, mad(d.x, 2.0, 0.5 * d.y)), 1.0); }
        // (their sum in the order of the sub-block: both of the first row, then one by one those of the second)
        const bool swapped = sub.x != 0u;
        const float4 inRows = swapped ? float4(m[2], m[3], m[0], m[1]) : float4(m[0], m[1], m[2], m[3]);
        const float2 second = sub.y != 0u ? inRows.zw : inRows.wz;
        float mismatch = ADD(second.y, ADD(second.x, ADD(inRows.y, inRows.x))) * 0.25;

        // ------------------------------------------------------------ the sub-block's four values
        uint2 pairs = uint2(joined(seen.xy), joined(seen.zw));
        [branch] if (border) { const bool out_ = outside != 0u; before = out_ ? now : before; pairs = out_ ? uint2(0u, 0u) : pairs; mismatch = out_ ? 0.0 : mismatch; }
        const float2 both = float2(now, before);
#if LDR
        const float2 t = MUL(p.expoIn, MUL(both, 1.0 / max(1.0 - both, 0.2)));
#else
        const float2 t = MUL(p.expoIn, both);
#endif
        const float2 lumas = srgb(MUL(t, max(1.0 / ADD(t, 1.0), p.minW)));
        // the token's average of the feature's channel of this sub-block: lanes (0 + 3) + (1 + 2). Each lane lays its four channels in the order
        // in which the lanes across want them: for itself, for the one beside it, above or below it, and diagonally
        uint2 near = sub.y != 0u ? pairs.yx : pairs;
        near = (near >> (turn & 31u)) | (near << ((0u - turn) & 31u));
        const half2 self = halves(near.x), beside = halves(QuadReadAcrossX(near.x)), over = halves(QuadReadAcrossY(near.y)), across = halves(QuadReadAcrossDiagonal(near.y));
        float feature = 0.25 * (ADD(float(across.y), float(self.x)) + ADD(float(over.x), float(beside.y)));
        feature = abs(feature) < INF ? feature : 0.0;
        v[0] = v[1]; v[1] = v[2]; v[2] = v[3];
        v[3] = h4(float4(lumas, feature, mismatch));
        [branch] if (w < 3u) STORE_TEXELS

        // ------------------------------------------------------------ the rare choice for the output stage's own texels, whose neighbours can
        // lie outside of the shared memory (last, because this code slows the usual path down where it stands in the middle of it)
        [branch] if (odd && !displayMv)
        {
#define DEPTH_AT(H, V) (facing * depthTex.Load(int3(inside(int(H), p.depOrigin.x, p.depSize.x), inside(int(V), p.depOrigin.y, p.depSize.y), 0)).r)
            const float2 x = mad(px, p.out2rnd.x, SUB(p.rndOffs.x, 0.5)), y = mad(py, p.out2rnd.y, SUB(p.rndOffs.y, 0.5));
            const float2 mX = trunc(x + select(x < 0.0, asfloat(0xBEFFFFFFu), asfloat(0x3EFFFFFFu))), mY = trunc(y + select(y < 0.0, asfloat(0xBEFFFFFFu), asfloat(0x3EFFFFFFu)));
            int2 step[4]; bool moved = false;
            FOR(k, 4)
            {
                const float a = mX[k & 1u], b = mY[k >> 1];
                const float d0 = DEPTH_AT(a, b), dmm = DEPTH_AT(a - 1.0, b - 1.0), dpm = DEPTH_AT(a + 1.0, b - 1.0), dmp = DEPTH_AT(a - 1.0, b + 1.0), dpp = DEPTH_AT(a + 1.0, b + 1.0);
                step[k] = choose(bend(d0, dmm, dpm, dmp, dpp), d0, dmm, dpm, dmp, dpp, minus, moved);
            }
            tell(X0 + int(own.x), top, moved, step, order);
        }
    }

    // ------------------------------------------------------------ to the lanes of the first layer's matrices
    const uint word = ((own.y * 8u + own.x) * 4u + (lane & 3u)) * 2u;
    FOR(w1, 4) { SM[word + 128u * w1] = v[w1].x; SM[word + 128u * w1 + 1u] = v[w1].y; }
    WAVE_SYNC
#if NATURAL
    const uint from = col * 8u + (cb >> 1), then = 1u;
#else
    const uint from = SLOT(col) * 8u + (((cb >> 3) & 1u) * 2u + ((cb >> 2) & 1u)), then = 4u;
#endif
    FOR(w2, 4) f[w2] = uint2(SM[from + 128u * w2], SM[from + 128u * w2 + then]);
    WAVE_SYNC
}
