// Preset K's output stage on AMD's D3D12 driver for RDNA 4: ../output_k64.comp, with the bindings, head (the compact one)
// and history formats of ../output_k.comp's D3D12 build, so the runtime swaps the shader only. See output_k64.comp for what
// it does differently from output_k.comp; here besides:
//   - a wave is 8 x 8 pixels in Morton order: four neighbouring lanes are 2 x 2 pixels, which is what the texture units
//     take at once and what the "bright" exchange needs
//   - all arithmetic is f32 but the filter's positions, which are rounded to binary16 (nearest even) through AGS: a 64-lane
//     wave runs f32 on both vector units, and AMD's application profiles do not touch it (output_k.comp D4R_FILTER_F32)
#include "w64.hlsli"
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
Texture2D<float4> histTex : register(t2);       SamplerState histS : register(s2);
Texture2D<float2> hiresTex : register(t3);      SamplerState hiresS : register(s3);
Texture2D<float4> motionTex : register(t4);
Texture2D<float4> depthTex : register(t5);
RWTexture2D<float4> histOut : register(u6);
RWTexture2D<float2> hiresOut : register(u7);
#if OUTPUT_RGB10
RWTexture2D<unorm float4> finalOut : register(u9);
#else
RWTexture2D<float4> finalOut : register(u9);
#endif
ByteAddressBuffer head_b : register(t10);
StructuredBuffer<uint4> lut_e : register(t11);
Texture2D<float4> histCgTex : register(t12);    SamplerState histCgS : register(s12);
Texture2D<float4> histATex : register(t13);     SamplerState histAS : register(s13);
RWTexture2D<float4> histCgOut : register(u14);
RWTexture2D<float4> histAOut : register(u15);
static Params p;

#define ROW 24
#ifndef TIE
#define TIE 1e-4
#endif
groupshared uint2 tileC[576];      // binary16: compressed Y, Co | Cg, alpha of the footprint, ROW texels per row
groupshared float tileD[576];
groupshared float tileY[576];

static const float KNEE = asfloat(0x3F7FBE88u), INF = asfloat(0x7F800000u);      // KNEE: the compressed luma of 1000
#if LDR
float4 compress4(float4 L) { return L; }
float4 expand4(float4 v) { return v; }
float expandK(float v) { return 1.0; }
float4 linExpand(float4 v) { const float4 c = saturate(v); return c / (1.02 - c); }
float4 linCompress(float4 L) { return (1.02 * L) / (1.0 + L); }
#else
// L * compressK(L): Reinhard below 1000, logarithmic above; a wave without any luma that high takes the first alone
float4 compressK4(float4 L)
{
    [branch] if (WaveActiveAllTrue(all(L < 1000.0))) return 1.0 / (L + 1.0);
    return select(L < 1000.0, 1.0 / (L + 1.0), (log2(mad(L, 9.0, 1.0)) * 0.077016353607177734 + asfloat(0xBC4FAE29u)) / L);
}
float compressK(float L)
{
    [branch] if (WaveActiveAllTrue(L < 1000.0)) return 1.0 / (L + 1.0);
    return L < 1000.0 ? 1.0 / (L + 1.0) : (log2(mad(L, 9.0, 1.0)) * 0.077016353607177734 + asfloat(0xBC4FAE29u)) / L;
}
float4 expandK4(float4 v)
{
    [branch] if (WaveActiveAllTrue(all(v < KNEE))) return 1.0 / (1.0 - v);
    return select(v < KNEE, 1.0 / (1.0 - v), (exp2((v + asfloat(0x3C4FAE29u)) * 12.984255313873291) - 1.0) / (9.0 * v));
}
float expandK(float v)
{
    [branch] if (WaveActiveAllTrue(v < KNEE)) return 1.0 / (1.0 - v);
    return v < KNEE ? 1.0 / (1.0 - v) : (exp2((v + asfloat(0x3C4FAE29u)) * 12.984255313873291) - 1.0) / (9.0 * v);
}
float4 compress4(float4 L) { return L * compressK4(L); }
float4 expand4(float4 v) { return v * expandK4(v); }
#define linExpand expand4
#define linCompress compress4
#endif
// what an R16 store gets: the store's own conversion truncates on this driver, so the values are rounded here
#ifndef STORE_ROUND
#define STORE_ROUND 1
#endif
#if STORE_ROUND
float2 STORE16(float2 v) { return unhalf(h4(float4(v, 0.0, 0.0)).x); }
#else
#define STORE16(v) (v)
#endif
float2 roundHalfAway(float2 x) { return trunc(x + sign(x) * 0.5); }
int2 clampOrigin(int2 v, int2 origin, int2 hi) { return min(max(v, 0) + origin, hi); }
// the filter of one axis around a fraction t: sharpened Catmull-Rom taps, the middle two mixed with a bilinear pair
float4 axis(float t)
{
    const float t2 = t * t, t3 = t2 * t;
    const float w0 = mad(t + t3, -0.5, t2), w1 = mad(t3, 1.5, mad(t2, -2.5, 1.0)), w3 = 0.5 * (t3 - t2);
    const float mid = w1 / (1.0 - w0 - w3);
    const float a0 = p.sharp * w0, a1 = mad(w1 - mid, p.sharp, mid), a3 = p.sharp * w3;
    return float4(a0, a1, 1.0 - a0 - a1 - a3, a3);
}
float pass4(float a, float b, float c, float d, float4 w) { return mad(d, w.w, mad(c, w.z, mad(b, w.y, a * w.x))); }
uint TI(int y, int x) { return (uint(y) & 63u) * uint(ROW) + uint(x); }
float4 texelC(uint i) { const uint2 v = tileC[i]; return float4(unhalf(v.x), unhalf(v.y)); }
uint2 workgroup(uint2 group)       // the order output_k.comp's D3D12 build runs the 16 x 16 blocks in (D4R_OUT_SWZ_W 32)
{
    const uint2 n = (uint2(p.outSize) + 15u) >> 4;
    const uint idx = group.y * n.x + group.x, fullW = n.x & ~31u, fullN = fullW * n.y;
    if (idx < fullN)
    {
        const uint stripeN = 32u * n.y, stripe = idx / stripeN, rem = idx - stripe * stripeN, wy = rem >> 5;
        return uint2(stripe * 32u + (rem & 31u), (stripe & 1u) != 0u ? n.y - 1u - wy : wy);
    }
    const uint remW = n.x - fullW, rem = idx - fullN, wy = rem / remW;
    return uint2(fullW + (rem - wy * remW), wy);
}

[WaveSize(64)] [numthreads(256, 1, 1)]
void d4r_entry(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
    p = p_buf.Load<Params>(0);
    const uint2 wg = workgroup(group.xy);
    // Morton order in the wave's 8 x 8 pixels; the group's four waves are its quadrants
    const uint2 at8 = uint2((index & 1u) | ((index >> 1) & 2u) | ((index >> 2) & 4u), ((index >> 1) & 1u) | ((index >> 2) & 2u) | ((index >> 3) & 4u));
    const int2 pix = int2(wg * 16u + at8 + 8u * uint2((index >> 6) & 1u, index >> 7));
    const float2 pc = float2(pix) + 0.5;
    const bool displayMv = (p.flags & 4u) != 0u;

    // ------------------------------------------------------------ 1. the block's footprint of the current frame
    const int2 t0 = int2(roundHalfAway((float2(wg * 16u) + 0.5) * p.out2rnd + p.rndOffs) - 4.0);
    const int2 t1 = int2(roundHalfAway((float2(wg * 16u + 15u) + 0.5) * p.out2rnd + p.rndOffs) + 4.0);
    const int tw = t1.x - t0.x + 1, th = t1.y - t0.y + 1;
    const float rtw = 1.0 / float(tw);
    [loop] for (int i = int(index); i < tw * th; i += 256)
    {
        const uint qy = uint((float(i) + 0.5) * rtw) & 31u;          // i / tw, i % tw
        const int2 t = int2(i - int(qy * (uint(tw) & 63u)), int(qy)), g = t + t0;
        const uint at = TI(t.y, t.x);
        const float4 c = colorTex.Load(int3(clampOrigin(g, p.colOrigin, p.colMax), 0));
        const float3 rgb = max(c.rgb, 0.0);
        const float half_ = 0.25 * (rgb.r + rgb.b), L = p.expo * mad(rgb.g, 0.5, half_);
#if LDR
        const float k = p.expo, y = L;
#else
        const float kl = 1.0 / (L + 1.0) , kh = L < 1000.0 ? kl : (log2(mad(L, 9.0, 1.0)) * 0.077016353607177734 + asfloat(0xBC4FAE29u)) / L;
        const float k = p.expo * kh, y = L * kh;
#endif
        tileC[at] = h4(float4(y, 0.5 * k * (rgb.r - rgb.b), k * mad(rgb.g, 0.5, -half_), c.a));
        tileY[at] = y;
        // larger = nearer: regular depth is negated
        [branch] if (!displayMv)
        {
            const float depth = depthTex.Load(int3(clampOrigin(g, p.depOrigin, p.depMax), 0)).r;
            tileD[at] = (p.flags & 2u) != 0u ? -depth : depth;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // ------------------------------------------------------------ the network's outputs for this pixel's 2x2 sub-block
    const uint2 tku = uint2(pix) >> 1;
    const uint2 hw = head_b.Load2((((tku.y >> 1) & 0x7ffu) * (uint(p.tokW) & 0x3fffu) + (tku.x >> 1)) * 32u + ((tku.y & 1u) * 2u + (tku.x & 1u)) * 8u);
    const float x = clamp(0.5 * f16tof32(hw.y), -3.0, 3.0), x2 = x * x;
    const float sig = saturate(mad((x * (x2 + 27.0)) / mad(x2, 9.0, 27.0), 0.5, 0.5));

    // ------------------------------------------------------------ 2. motion: the nearest diagonal depth neighbour's
    int2 mvAt = pix;
    [branch] if (!displayMv)
    {
        const int2 ni = int2(roundHalfAway(pc * p.near2rnd + p.rndOffs));
        const uint di = TI(ni.y - t0.y, ni.x - t0.x);
        const float d0 = tileD[di], dmm = tileD[di - ROW - 1], dpp = tileD[di + ROW + 1], dpm = tileD[di - ROW + 1], dmp = tileD[di + ROW - 1];
        // the offset in f32, for selects on both vector units
        float2 dsel = 0.0; float m = d0;
        dsel = dmm > m ? float2(-1.0, -1.0) : dsel; m = max(m, dmm);
        dsel = dpm > m ? float2(1.0, -1.0) : dsel; m = max(m, dpm);
        dsel = dmp > m ? float2(-1.0, 1.0) : dsel; m = max(m, dmp);
        dsel = dpp > m ? float2(1.0, 1.0) : dsel;
        dsel = d0 + 0.001 * abs(d0) < 0.5 * max(dmm + dpp, dpm + dmp) ? dsel : float2(0.0, 0.0);
        mvAt = ni + int2(dsel);
    }
    const float2 mv = motionTex.Load(int3(clampOrigin(mvAt, p.mvOrigin, p.mvMax), 0)).xy;
    const float2 q = pc + p.mvScale * (mv + p.mvOffs);                 // where this pixel was, in output pixels
    const float2 qv = q * p.invOutValid;
    bool noHist = (p.flags & 1u) != 0u || any(saturate(qv) != qv);
    const float2 huv = q * p.invOut;
    const float4 hist = float4(histTex.SampleLevel(histS, huv, 0.0).rg, histCgTex.SampleLevel(histCgS, huv, 0.0).r, histATex.SampleLevel(histAS, huv, 0.0).r);

    // ------------------------------------------------------------ 3. the luma history at the four sub-pixels
    float4 Hq;
    {
        const float2 h = q * 2.0 - 0.5, base = floor(h - 0.5) + 0.5, fr = h - base;
        const float4 cx = axis(fr.x), cy = axis(fr.y);
        // 5x5 sub-pixels from the first at b; a texel holds two in a row (x even, odd)
        const float2 b = base - 1.5;
        const float qx = floor(b.x * 0.5);
        const bool odd = b.x - 2.0 * qx > 0.5;
        float T[5][5];
        const float2 last = float2(2 * p.outSize - 5);
        [branch] if (WaveActiveAllTrue(b.x >= 0.0 && b.y >= 0.0 && b.x <= last.x && b.y <= last.y))
        {
            const float2 ts = float2(p.invOut.x, 0.5 * p.invOut.y);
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
        }
        else
        {
            const int2 hi = 2 * p.outSize - 1, ib = int2(b);
            [unroll] for (int r = 0; r < 5; ++r) [unroll] for (int c = 0; c < 5; ++c)
            {
                const int2 s = clamp(ib + int2(c, r), 0, hi);
                const float2 v = hiresTex.Load(int3(s.x >> 1, s.y, 0));
                T[r][c] = (s.x & 1) != 0 ? v.y : v.x;
            }
        }
        // stored luma of 0.99 and above is an encoding of [0.99, 1)
        float gm = 0.0;
        { [unroll] for (uint r = 0; r < 5; ++r) [unroll] for (uint c = 0; c < 5; ++c) gm = max(gm, T[r][c]); }
        [branch] if (WaveActiveAnyTrue(gm >= 0.99))
        {
            [unroll] for (uint r = 0; r < 5; ++r) [unroll] for (uint c = 0; c < 5; ++c) T[r][c] = min(T[r][c], mad(T[r][c], 0.001, 0.98901));
        }
        float R[5][2], lo[3][2], hi[3][2];
        { [unroll] for (uint r = 0; r < 5; ++r) [unroll] for (uint c = 0; c < 2; ++c) R[r][c] = pass4(T[r][c], T[r][c + 1], T[r][c + 2], T[r][c + 3], cx); }
        { [unroll] for (uint r = 0; r < 3; ++r) [unroll] for (uint c = 0; c < 2; ++c)
        {
            lo[r][c] = min(T[r + 1][c + 1], T[r + 1][c + 2]); hi[r][c] = max(T[r + 1][c + 1], T[r + 1][c + 2]);
        } }
        [unroll] for (uint s = 0; s < 4; ++s)
        {
            const uint sy = s >> 1, c = s & 1;
            const float v = pass4(R[sy][c], R[sy + 1][c], R[sy + 2][c], R[sy + 3][c], cy);
            Hq[s] = max(min(v, max(hi[sy][c], hi[sy + 1][c])), min(lo[sy][c], lo[sy + 1][c]));
        }
#if !LDR
        // The history was compressed with last frame's exposure: v -> compress(ratio * expand(v)).
        [branch] if (p.expoRatio != 1.0)
        {
            const float4 den = mad(Hq, p.expoRatio - 1.0, 1.0);
            // (below 1000 before and after)
            [branch] if (WaveActiveAllTrue(all(Hq * max(p.expoRatio, 1.0) < KNEE * den) && all(Hq < KNEE))) Hq = Hq * p.expoRatio / den;
            else Hq = compress4(p.expoRatio * expand4(Hq));
        }
#endif
    }
    noHist = noHist || !(abs(hist.r + hist.g + hist.b + Hq.x + Hq.y + Hq.z + Hq.w + sig) < INF);
    const float s1 = noHist ? 1.0 : sig, ha = noHist ? 1.0 : hist.a;
    const float f343 = mad(s1, 1.0 - ha, ha), ss = s1 * s1, f344 = mad(ha, 1.0 - ss, ss);
    Hq = noHist ? float4(0.0, 0.0, 0.0, 0.0) : Hq;
    const float3 hc = noHist ? float3(0.0, 0.0, 0.0) : hist.rgb;

    // ------------------------------------------------------------ the current colour, bilinear from the tile
    // the positions of the pixel and of its sub-pixels in the tile, in binary16
    const float2 sq0 = mad(float2(pix * 2) + 0.5, p.sub2rnd, p.rndOffs) - float2(t0), sq1 = mad(float2(pix * 2 + 1) + 0.5, p.sub2rnd, p.rndOffs) - float2(t0);
    const uint2 uh = h4(float4(pc * p.out2rnd + p.rndOffs - float2(t0), 0.0, 0.0)), sh = h4(float4(sq0, sq1));
    const float2 u = unhalf(uh.x), sp0 = unhalf(sh.x), sp1 = unhalf(sh.y);
    const float2 uf0 = floor(u), uf = u - uf0, ug = 1.0 - uf;
    const uint ci = TI(int(uf0.y), int(uf0.x));
    float4 cur = texelC(ci) * (ug.x * ug.y);
    cur = mad(texelC(ci + 1u), uf.x * ug.y, cur);
    cur = mad(texelC(ci + ROW), ug.x * uf.y, cur);
    cur = mad(texelC(ci + ROW + 1u), uf.x * uf.y, cur);
    // "bright" anywhere in the 2x2 pixels
    float lit = max(cur.x, QuadReadAcrossX(cur.x));
    lit = max(lit, QuadReadAcrossY(lit));

    // ------------------------------------------------------------ 4. the network's kernel on the current luma
    const float2 hm = unhalf(hw.x), m = hm / (1.0 + abs(hm));
    const uint2 mi = uint2(clamp(round(m * p.lutScale) + 8.0, 0.0, 15.0));
    const uint fl = (lit > 0.8 ? 1024u : 0u) + ((sig < 0.25 && f343 < 0.25) ? 512u : 0u) + (p.alphaThr > f343 ? 256u : 0u);
    const uint4 le = lut_e[(((p.flags >> 8) & 15u) << 11) + fl + mi.x * 16u + mi.y];
    const float e0 = f16tof32(le.x), e1 = f16tof32(le.x >> 16), e2 = f16tof32(le.y), slope = f16tof32(le.y >> 16);
    const float e5 = f16tof32(le.z >> 16), e6 = f16tof32(le.w);
    const bool alongX = (le.z & 0xffffu) == 0u;                      // rows of taps step in y, taps within a row in x
    // the sub-pixels as (A0 B0, A0 B1, A1 B0, A1 B1), A across the rows of taps and B along them
    const float2 posA = alongX ? float2(sp0.y, sp1.y) : float2(sp0.x, sp1.x), posB = alongX ? float2(sp0.x, sp1.x) : float2(sp0.y, sp1.y);
    const float cA = alongX ? u.y : u.x, cB = alongX ? u.x : u.y;
    // the taps' places in the tile, in f32 (whole numbers)
    const float stepB = alongX ? 1.0 : float(ROW), stepA = alongX ? float(ROW) : 1.0;
    const float a0 = floor(cA) - 1.0;
    float4 sumW = 0.0, sumY = 0.0;
    // Where every exponent is below -12 the filter is the luma of its strongest tap, the later of two equal ones
    float4 eMax = -60000.0, yMax = 0.0;
    // (Skipping the outer two rows where a compact kernel gives them no weight costs more than it saves: 99% of the groups
    // have a pixel that needs them.)
    // Where the kernel falls by 2^-24 and more from one tap of a row to the next (all but one wave in 3000), a row's middle
    // tap and the nearer of its outer two are the whole row: the third is below an f32's last bit beside them. The outer
    // tap's exponent is the middle one's and the parabola's step.
    // (TIE: of two equally strong taps the later one counts, so the one before the middle loses a tie and the one after it wins.)
    [branch] if (WaveActiveAllTrue(e1 < -24.0))
    {
        [unroll] for (int r = 0; r < 4; ++r)
        {
            const float row = a0 + float(r), mid = round(mad(row - cA, slope, cB));
            const float2 dA = row - posA, db = mid - posB, cross_ = dA * e2, square = dA * dA * e0, fall = e1 * db;
            const uint ti = uint(mad(row, stepA, mid * stepB)), dt = alongX ? 1u : uint(ROW);
            const float y0 = tileY[ti - dt], y1 = tileY[ti], y2 = tileY[ti + dt];
            const float4 u = fall.xyxy + cross_.xxyy, step_ = u + (fall + TIE).xyxy;
            const float4 E1 = mad(u, db.xyxy, square.xxyy), E2 = E1 + (e1 + abs(step_));
            const float4 yo = select(step_ >= 0.0, y2.xxxx, y0.xxxx), w1 = exp2(E1), w2 = exp2(E2);
            const bool4 s1_ = E1 >= eMax; eMax = max(eMax, E1); yMax = select(s1_, y1.xxxx, yMax);
            const bool4 s2_ = E2 >= eMax; eMax = max(eMax, E2); yMax = select(s2_, yo, yMax);
            sumW += w1 + w2; sumY = mad(w2, yo, mad(w1, y1, sumY));
        }
    }
    else
    [unroll] for (int r = 0; r < 4; ++r)
    {
        const float row = a0 + float(r);
        const float bs = round(mad(row - cA, slope, cB)) - 1.0;
        const float2 dA = row - posA, cross_ = dA * e2, square = dA * dA * e0;
        const uint ti = uint(mad(row, stepA, bs * stepB));
        const float2 b0 = bs - posB;
        [unroll] for (int j = 0; j < 3; ++j)
        {
            const float2 db = b0 + float(j);
            const float4 E = mad(mad(e1, db.xyxy, cross_.xxyy), db.xyxy, square.xxyy);
            const float4 w = exp2(E);
            const float y = tileY[ti + uint(j) * (alongX ? 1u : uint(ROW))];
            const bool4 stronger = E >= eMax;
            eMax = max(eMax, E); yMax = select(stronger, y.xxxx, yMax);
            sumW += w; sumY = mad(w, y, sumY);
        }
    }
    float4 F = select(eMax < -12.0, yMax, sumY / sumW), conf;
    // ------------------------------------------------------------ 5. blend
    {
        const float2 dA = round(posA) - posA;
        const float4 ln = mad(dA.xxyy, slope, posB.xyxy), dB = abs(round(ln) - ln);
        const float kA = alongX ? p.kB : p.kA, kB = alongX ? p.kA : p.kB;
        const float2 sA = mad(saturate(mad(abs(dA), kA, 4.5)), e5, e6);
        conf = saturate(mad(dB, kB, 4.5)) * sA.xxyy;
    }
    { const float2 f = alongX ? F.yz : F.zy, c = alongX ? conf.yz : conf.zy; F.yz = f; conf.yz = c; }
    const float hv = f343, hv2 = mad(hv, 0.9, 0.1);
    const float lo = (hv - p.c184) * p.c186, hi = (hv2 - p.c184) * p.c186;
    const float avg = 0.25 * (conf.x + conf.y + conf.z + conf.w);
    const float alphaC = saturate(mad(avg, hv2 - hi, hi));
    const float4 bl = saturate(mad(conf, hv - lo, lo));
    const bool bad = !(abs(cur.x + F.x + F.y + F.z + F.w) < INF);
    cur.xyz = bad ? float3(0.0, 0.0, 0.0) : cur.xyz; F = bad ? float4(0.0, 0.0, 0.0, 0.0) : F;
    float4 N = mad(bl, F - Hq, Hq);
    float Nm;
    [branch] if (LIN_BLEND > 0.0)
    {
        // that share of the blend and of the resolve below in linear light
        const float4 HL = linExpand(Hq), FL = linExpand(F);
        float4 NL = max(mad(bl, FL - HL, HL), 0.0);
        const float4 Nl = linCompress(NL);
        if (LIN_BLEND < 1.0) NL = lerp(linExpand(N), NL, LIN_BLEND);
        N = lerp(N, Nl, LIN_BLEND);
        Nm = lerp(0.25 * (N.x + N.y + N.z + N.w), linCompress(0.25 * (NL.x + NL.y + NL.z + NL.w)).x, LIN_BLEND);
    }
    else Nm = 0.25 * (N.x + N.y + N.z + N.w);
    {
        const float4 enc = max(N, mad(N, 1000.0, -989.01));          // (the inverse of the decoding above)
        hiresOut[uint2(pix.x, pix.y * 2)] = STORE16(enc.xy);
        hiresOut[uint2(pix.x, pix.y * 2 + 1)] = STORE16(enc.zw);
    }
    const float3 C = mad(hc, 1.0 - alphaC, alphaC * cur.xyz);
    const float2 chroma = C.yz * (Nm / max(C.x, 1e-5));
    {
        // chroma limited so that the RGB it stands for stays non-negative
        const float Y = max(Nm, 0.0);
        const float lim = max(max(Y, 1e-5 - chroma.y), max(chroma.y - chroma.x, chroma.x + chroma.y) + 1e-5);
        const float2 c = chroma * (lim > Y ? Y / lim : 1.0);
        const float a = saturate(max(f344 / (f344 + 1.0), p.minAlpha));
#if HIST_ROUND
        histOut[uint2(pix)] = float4(STORE16(float2(Y, c.x)), 0.0, 0.0);
        const float2 ca = STORE16(float2(c.y, a));
#else
        histOut[uint2(pix)] = float4(Y, c.x, 0.0, 0.0);
        const float2 ca = float2(c.y, a);
#endif
        histCgOut[uint2(pix)] = ca.x; histAOut[uint2(pix)] = ca.y;
    }
    [branch] if (all(pix < p.outSize))
    {
        const float3 ycc = float3(Nm, chroma) * (expandK(Nm) * (1.0 / p.expo));
        const float t = ycc.x - ycc.z;
        finalOut[uint2(p.outOrigin + pix)] = float4(t + ycc.y, ycc.x + ycc.z, t - ycc.y, cur.a);
    }
}
