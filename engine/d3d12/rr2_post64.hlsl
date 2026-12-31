// Preset F's output filter on AMD's D3D12 driver for a 64-lane wave: engine/rr/rr2_post64.comp, which describes the method.
// One lane does two pixels, one above the other, of the intermediate image (1.5 times the output).
// Against the Vulkan shader:
//   - POST_WIDE 1 (post_1x.dxil) holds 16 x 28 input texels for a group's 16 x 32 pixels instead of 12 x 21: rendering
//     above 3/4 of the output's size, up to DLAA's step of 2/3 texel;
//   - AMD's D3D12 driver truncates f32 to binary16: the colours get half a place first.
#ifndef POST_WIDE
#define POST_WIDE 0
#endif
#if POST_WIDE
#define COLS 16u
#define TEXELS 448u
#else
#define COLS 12u
#define TEXELS 252u
#endif
#include "rtx_texture.hlsli"
ByteAddressBuffer params : register(t0);
ByteAddressBuffer PHASES : register(t1);    // the history filter's table, see history()
#if ROWS_FLOW       // in turns with the downsampler, without a barrier
globallycoherent
#endif
RWByteAddressBuffer arena : register(u2);
#if ROWS_FLOW
#define ROWS_BUFFER arena
#include "rows64.hlsli"
#endif
Texture2D<float4> FEAT : register(t3);      // the network's three features
Texture2D<float4> MVW : register(t4);       // the four motion vectors' weights
Texture2D<float4> KERNEL : register(t5);    // the texels' Gaussians
Texture2D<float16_t4> HIST : register(t6);
Texture2D<float4> MV03 : register(t7);      // motion vectors 0 and 3
Texture2D<float4> MV2 : register(t8);
Texture2D<float16_t4> MV1 : register(t9);
SamplerState sMVW : register(s4);
SamplerState sHIST : register(s6);
SamplerState sMV1 : register(s9);
RWTexture2D<float4> HIST_OUT : register(u10);   // rgba16f
RWTexture2D<float4> HALF_OUT : register(u11);   // rgb10_a2
RWByteAddressBuffer expo : register(u12);
#define PU(o) params.Load(o)
#define PI(o) int(params.Load(o))
#define PF(o) asfloat(params.Load(o))
#define PI2(o) int2(params.Load2(o))
#define PF2(o) asfloat(params.Load2(o))

static const float CURVE = 0.30103000998497009 * 0.36000001430511475;   // log2 -> log10, times 0.36
static const float UNCURVE = 3.3219280948873622 / 0.36000001430511475;
static const float LOW = 9.9999997473787516e-05, HIGH = 3.0;             // the curve's range
static const float EPS = 1.0000000133514320e-10;
// x colour r g, y colour b and feature 0, z features 1 and 2, w the Gaussian's x^2 and y^2; and its xy, twice
groupshared uint4 TEX[TEXELS];
groupshared uint XY[TEXELS];

float2 up(float2 v) { return asfloat(asuint(v) + 0x1000u); }   // half a binary16 place
float3 up(float3 v) { return asfloat(asuint(v) + 0x1000u); }
uint pack2(float2 v) { v = up(v); return f32tof16(v.x) | (f32tof16(v.y) << 16); }
float2 unhalf(uint w) { return float2(f16tof32(w), f16tof32(w >> 16)); }
float3 curve3(float3 l) { return log2(max(1.0 + l, LOW)) * CURVE; }
float3 uncurve3(float3 y, float n)   // y * n, limited to [LOW, HIGH] -> L
{
    return exp2(clamp(y * (n * UNCURVE), LOW * UNCURVE, HIGH * UNCURVE)) - 1.0;
}
bool nan(float v) { return (asuint(v) & 0x7fffffffu) > 0x7f800000u; }

struct Cand { float w; float2 mv; };
void order(inout Cand a, inout Cand b)   // the larger weight first
{
    const bool s = a.w < b.w;
    const Cand t = a;
    a.w = s ? b.w : a.w; a.mv.x = s ? b.mv.x : a.mv.x; a.mv.y = s ? b.mv.y : a.mv.y;
    b.w = s ? t.w : b.w; b.mv.x = s ? t.mv.x : b.mv.x; b.mv.y = s ? t.mv.y : b.mv.y;
}

// PHASES, 513 rows: for each 1 / 512 of a texel the outer weight, the merged
// one, the other outer weight and the merged tap's place, a whole 1 / 256 of a texel, for which the weights are corrected.
// In a buffer, not a table of constants in here: the driver reads that a word at a time, 64 loads for 16, and works its address out in the
// middle of the code, where it overwrote the test for "no history" (post.dxil's first picture mixed with nothing: 36.6 dB for 50.8).
// The history at p (in pixels), times w. Catmull-Rom with the middle taps of both axes merged, without the four corners.
float3 history(float2 p, float w, float2 mid, float2 inv, float3 cur, float scale)
{
    const float2 far = abs(p - mid) - mid;   // mid < 0: no history
    const float2 q = floor(p - 0.5) + 0.5;
    const uint2 row = 16u * uint2(mad(saturate(p - q), 512.0, 0.5));   // (a motion that is not a number: the first texel)
    const float4 tx = asfloat(PHASES.Load4(row.x)), ty = asfloat(PHASES.Load4(row.y));
    const float2 w0 = float2(tx.x, ty.x), wm = float2(tx.y, ty.y), w3 = float2(tx.z, ty.z);     // (their sum is 1)
    const float2 at = (q + float2(tx.w, ty.w)) * inv, a0 = (q - 1.0) * inv, a3 = (q + 2.0) * inv;
    const float n = w / mad(wm.y, -wm.x, wm.x + wm.y);      // the five weights' sum
    const float nx = n * wm.y, ny = n * wm.x;
    float3 r = float3(HIST.SampleLevel(sHIST, at, 0.0).rgb) * (nx * wm.x);
    r = mad(float3(HIST.SampleLevel(sHIST, float2(a0.x, at.y), 0.0).rgb), nx * w0.x, r);
    r = mad(float3(HIST.SampleLevel(sHIST, float2(at.x, a0.y), 0.0).rgb), ny * w0.y, r);
    r = mad(float3(HIST.SampleLevel(sHIST, float2(at.x, a3.y), 0.0).rgb), ny * w3.y, r);
    r = mad(float3(HIST.SampleLevel(sHIST, float2(a3.x, at.y), 0.0).rgb), nx * w3.x, r);
    [branch] if (max(far.x, far.y) > 0.0) r = curve3(cur * scale) * w;   // the picture itself, at the history's exposure
    return r;
}

// One pixel: out1 the new history (L), out2 the picture (encoded)
void blend(int2 px, float2 src, float2 invIn, float ws, float3 col, float3 feat, out float3 out1, out float3 out2)
{
    const float3 e = asfloat(expo.Load3(0));
    const float n = 1.0 / max(ws, EPS);
    const float3 cur = uncurve3(col, n);
    const int2 at = clamp(int2(floor(src)), 0, PI2(168) - 1);   // (the jitter can leave the image)
    const float2 uv = place21(src * invIn);
    const float4 mvw = MVW.SampleLevel(sMVW, uv, 0.0), m03 = MV03.Load(int3(at, 0));
    Cand c0, c1, c2, c3;
    c0.w = mvw.x; c0.mv = m03.xy; c1.w = mvw.y; c1.mv = float2(MV1.SampleLevel(sMV1, uv, 0.0).xy);
    c2.w = mvw.z; c2.mv = MV2.Load(int3(at, 0)).xy; c3.w = mvw.w; c3.mv = m03.zw;
    order(c0, c1); order(c2, c3); order(c0, c2); order(c1, c3); order(c1, c2);
    const float w0 = saturate(c0.w), w1 = saturate(c1.w), w2 = saturate(c2.w), w3 = saturate(c3.w);
    const float wn = 1.0 / max(w0 + w1 + w2 + w3, EPS);
    const float2 mid = (PU(208) & 0xffu) != 0u ? -1.0 : 0.5 * float2(PI2(148));
    const float2 inv = PF2(160), p = float2(px) + 0.5;
    const float scale = e.y * e.z;
    float t = w0 * wn;
    float3 h = history(p + c0.mv, t, mid, inv, cur, scale);
    [branch] if (t < 0.9)
    {
        h += history(p + c1.mv, w1 * wn, mid, inv, cur, scale);
        t += w1 * wn;
        [branch] if (t < 0.9)
        {
            h += history(p + c2.mv, w2 * wn, mid, inv, cur, scale);
            t += w2 * wn;
            [branch] if (t < 0.9)
            {
                h += history(p + c3.mv, w3 * wn, mid, inv, cur, scale);
                t += w3 * wn;
            }
        }
    }
    float3 old = uncurve3(h, 1.0 / t) * (e.x / e.y);
    const float a = saturate(PF(128) * feat.x);
    float2 m = feat.yz * n;
    m = mad(a, 1.0 - m, m);
    const bool bad = nan(old.x + old.y + old.z + m.x + m.y);   // then the picture alone
    old = bad ? cur : old;
    m = bad ? 1.0 : m;
    const float3 d = cur - old;
    out1 = mad(d, m.x, old);
    out2 = curve3(mad(d, m.y, old));
}

float16_t2 halves(uint w) { return asfloat16(uint16_t2(uint16_t(w), uint16_t(w >> 16))); }
// To the nearest binary16 number, of two the even one (float16_t() of the bits alone the driver would take from the number before them)
float3 even3(float3 v) { const uint3 b = asuint(v); return asfloat((b + 0xfffu + ((b >> 13) & 1u)) & 0xffffe000u); }

[WaveSize(64)]
[numthreads(256, 1, 1)]
void d4r_entry(uint3 groupId : SV_GroupID, uint id : SV_GroupIndex)
{
#if ROWS_FLOW
    groupId.y += turn.row;
#endif
    const int2 org = PI2(176), group = int2(groupId.xy) * int2(16, 32), inSize = PI2(168);
    const float2 step_ = PF2(132), jit = PF2(140), invIn = PF2(200);
    const int2 first = int2(step_ * float2(org + group));   // the window's texel (2, 2)
    const uint picture = PU(0), pitch = PU(8);
#if POST_WIDE
    [unroll] for (uint half_ = 0u; half_ < 2u; ++half_)
    {
        const uint cell = id + 256u * half_;
#else
    {
        const uint cell = id;
#endif
        [branch] if (cell < TEXELS)
        {
            const int2 at = clamp(first + int2(cell % COLS, cell / COLS) - 2, 0, inSize - 1);
            const uint2 c_ = arena.Load2(picture + 8u * (pitch * uint(at.y) + uint(at.x)));
            const float3 c = curve3(float3(unhalf(c_.x), f16tof32(c_.y)) * 100.0), f = FEAT.Load(int3(at, 0)).rgb,
                         k = KERNEL.Load(int3(at, 0)).rgb;      // (the Gaussian's factors as in M's filter, front_x64.hlsl)
            TEX[cell] = uint4(pack2(c.xy), pack2(float2(c.z, f.x)), pack2(f.yz), pack2(k.xy * -0.721325));
            XY[cell] = pack2((k.z * -1.44265).xx);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    const int2 loc = group + int2(id % 16u, 2u * (id / 16u)), px0 = org + loc, px1 = px0 + int2(0, 1);
    const float2 s0 = mad(float2(px0) + 0.5, step_, jit), s1 = float2(s0.x, mad(float(px1.y) + 0.5, step_.y, jit.y));
    const float2 b0 = floor(s0 - 0.5);
    const float b1 = floor(s1.y - 0.5);
    const uint tex0 = uint(int(COLS) * (int(b0.y) + 1 - first.y) + int(b0.x) + 1 - first.x);
    // The Gaussian in binary16, each operation rounded; a vector holds both pixels. The lower one uses the upper
    // one's rows, its distance rounded from its own nearest row. HIDE is 0, which the driver cannot know: else it adds up the constants
    // and leaves out the exponent's rounding (`precise` would do too, but splits the multiply-adds of the positions above). For the same
    // reason XY holds its number for both pixels: of one number the driver makes (number * dx) * dy, with another rounding
    const uint HIDE = uint(PI(148) >> 31);
    const float16_t2 left = halves(0x0000bc00u ^ HIDE), right = halves(0x40003c00u ^ HIDE);
    const float16_t steps[4] = {left.x, left.y, right.x, right.y};      // -1, 0, 1, 2
    const float3 d0 = even3(float3(b0.x, b0.y, b1) + 0.5 - float3(s0, s1.y));
    const float16_t2 dy0 = float16_t2(float16_t(d0.y), float16_t(d0.z) + (b1 != b0.y ? left.x : left.y));
    float16_t2 sr = 0.0h, sg = 0.0h, sb = 0.0h, f0 = 0.0h, f1 = 0.0h, f2 = 0.0h;
    float2 ws = 0.0;
    [loop] for (uint i = 0u; i < 4u; ++i)
    {
        const float16_t dx = float16_t(d0.x) + steps[i], dxx = dx * dx;
        [unroll] for (uint j = 0u; j < 4u; ++j)
        {
            const uint t = tex0 + (COLS * j + i);
            const uint4 v = TEX[t];
            const float16_t2 a = halves(v.x), b = halves(v.y), c = halves(v.z), k = halves(v.w), dy = dy0 + steps[j];
            const uint2 e = asuint16(mad(dx * dy, halves(XY[t]), mad(dy * dy, k.yy, (dxx * k.x).xx)));
            const uint e_ = (e.x | e.y << 16) ^ HIDE;
            const float2 w = exp2(float2(f16tof32(e_), f16tof32(e_ >> 16)));
            const float16_t2 h = halves(pack2(w) ^ HIDE);
            ws += w;
            sr = mad(h, a.xx, sr); sg = mad(h, a.yy, sg); sb = mad(h, b.xx, sb);
            f0 = mad(h, b.yy, f0); f1 = mad(h, c.xx, f1); f2 = mad(h, c.yy, f2);
        }
    }
    const float3 col0 = float3(sr.x, sg.x, sb.x), col1 = float3(sr.y, sg.y, sb.y), feat0 = float3(f0.x, f1.x, f2.x), feat1 = float3(f0.y, f1.y, f2.y);

    const int2 size = PI2(148), end = min(size, PI2(184)), tile = PI2(192);
    const bool x_ = px0.x < end.x, in0 = x_ && px0.y < end.y, in1 = x_ && px1.y < end.y;
    const uint rgAt = PU(104), bAt = PU(112);
    float3 sum = 0.0;
    float cnt = 0.0;
    [branch] if (in0)
    {
        float3 h, o;
        blend(px0, s0, invIn, ws.x, col0, feat0, h, o);
        HIST_OUT[px0] = float4(up(curve3(h)), 0.0);
        [branch] if (loc.x < tile.x && loc.y < tile.y)
        {
            const uint a = uint(tile.x * loc.y + loc.x);
            arena.Store(rgAt + 4u * a, pack2(o.xy)); arena.Store<uint16_t>(bAt + 2u * a, uint16_t(pack2(o.zz)));
        }
        sum = h; cnt = 1.0;
    }
    [branch] if (in1)
    {
        float3 h, o;
        blend(px1, s1, invIn, ws.y, col1, feat1, h, o);
        HIST_OUT[px1] = float4(up(curve3(h)), 0.0);
        [branch] if (loc.x < tile.x && loc.y + 1 < tile.y)
        {
            const uint a = uint(tile.x * (loc.y + 1) + loc.x);
            arena.Store(rgAt + 4u * a, pack2(o.xy)); arena.Store<uint16_t>(bAt + 2u * a, uint16_t(pack2(o.zz)));
        }
        sum += h; cnt += 1.0;
    }
    // the half size history: the mean of 2 x 2 pixels of it
    sum += QuadReadAcrossX(sum); cnt += QuadReadAcrossX(cnt);
    [branch] if ((px0.x & 1) == 0 && cnt > 0.0 && all((px0 >> 1) < ((size + 1) >> 1)))
        HALF_OUT[px0 >> 1] = float4(CODE10(curve3(sum / cnt), 0.40816324949264526) * (1.0 / 1023.0), 1.0);
#if ROWS_FLOW
    rowSignal(groupId.y, id);
#endif
}
