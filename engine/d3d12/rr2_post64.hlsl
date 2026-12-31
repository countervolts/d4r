// Preset F's output filter on AMD's D3D12 driver for a 64-lane wave: engine/rr/rr2_post64.comp, which describes the method.
// One lane does two pixels, one above the other, of the intermediate image (1.5 times the output).
// Against the Vulkan shader:
//   - POST_WIDE 1 (post_1x.dxil) holds 16 x 28 input texels for a group's 16 x 32 pixels instead of 12 x 21: rendering
//     above 3/4 of the output's size, up to DLAA's step of 2/3 texel;
//   - AMD's D3D12 driver truncates f32 to binary16. The colours get half a place first. The sums over the texels are f32.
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
ByteAddressBuffer params : register(t0);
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
Texture2D<float4> HIST : register(t6);
Texture2D<float4> MV03 : register(t7);      // motion vectors 0 and 3
Texture2D<float4> MV2 : register(t8);
Texture2D<float4> MV1 : register(t9);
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
// x colour r g, y colour b and feature 0, z features 1 and 2, w the Gaussian's x^2 and y^2; and its xy
groupshared uint4 TEX[TEXELS];
groupshared float XY[TEXELS];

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

// The history at p (in pixels), times w. Catmull-Rom with the middle taps of both axes merged, without the four corners. The
// merged tap's place is w2 / (w1 + w2) = f + fg (1 - 2 f) / (1 - fg), here within 0.00005 texel. (A place 0.001 beside it takes the
// sampler's next step of 1 / 256 for some motions; every frame adds that again, and a scene almost at rest drifted and got softer.)
float3 history(float2 p, float w, float2 mid, float2 inv, float3 cur, float scale)
{
    const float2 far = abs(p - mid) - mid;   // mid < 0: no history
    const float2 q = floor(p - 0.5) + 0.5;
    const float2 f = saturate(p - q), g = 1.0 - f, fg = -0.5 * f * g;   // (a motion that is not a number: the first texel)
    const float2 w0 = fg * g, w3 = fg * f, wm = 1.0 - fg;   // (w0 + w3 = fg)
    const float2 c = q * inv, at = mad(mad(fg * (1.0 - 2.0 * f), mad(fg, 0.886, 0.9975), f), inv, c), a0 = c - inv, a3 = mad(2.0, inv, c);
    const float n = w / mad(wm.y, -wm.x, wm.x + wm.y);      // the five weights' sum
    const float nx = n * wm.y, ny = n * wm.x;
    float3 r = HIST.SampleLevel(sHIST, at, 0.0).rgb * (nx * wm.x);
    r = mad(HIST.SampleLevel(sHIST, float2(a0.x, at.y), 0.0).rgb, nx * w0.x, r);
    r = mad(HIST.SampleLevel(sHIST, float2(at.x, a0.y), 0.0).rgb, ny * w0.y, r);
    r = mad(HIST.SampleLevel(sHIST, float2(at.x, a3.y), 0.0).rgb, ny * w3.y, r);
    r = mad(HIST.SampleLevel(sHIST, float2(a3.x, at.y), 0.0).rgb, nx * w3.x, r);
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
    const float2 uv = src * invIn;
    const float4 mvw = MVW.SampleLevel(sMVW, uv, 0.0), m03 = MV03.Load(int3(at, 0));
    Cand c0, c1, c2, c3;
    c0.w = mvw.x; c0.mv = m03.xy; c1.w = mvw.y; c1.mv = MV1.SampleLevel(sMV1, uv, 0.0).xy;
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

struct Sum { float2 a, b, c; float ws; };   // colour r g, colour b and feature 0, features 1 and 2; the weights
void texel(inout Sum s, uint4 v, float k, float u, float q, float dy)
{
    const float h = exp2(mad(dy, mad(dy, k, u), q));
    s.ws += h;
    s.a = mad(unhalf(v.x), h, s.a); s.b = mad(unhalf(v.y), h, s.b); s.c = mad(unhalf(v.z), h, s.c);
}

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
            XY[cell] = k.z * -1.44265;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    const int2 loc = group + int2(id % 16u, 2u * (id / 16u)), px0 = org + loc, px1 = px0 + int2(0, 1);
    const float2 s0 = mad(float2(px0) + 0.5, step_, jit), s1 = float2(s0.x, mad(float(px1.y) + 0.5, step_.y, jit.y));
    const float2 b0 = floor(s0 - 0.5);
    const float dx0 = b0.x + 0.5 - s0.x, dy0 = b0.y + 0.5 - s0.y;
    const float dy1 = b0.y + 0.5 - s1.y;   // (the lower pixel uses the upper one's rows, as NVIDIA's kernel)
    const uint tex0 = uint(int(COLS) * (int(b0.y) + 1 - first.y) + int(b0.x) + 1 - first.x);
    Sum p0 = (Sum)0, p1 = (Sum)0;
    [unroll] for (uint i = 0u; i < 4u; ++i)
    {
        const float dx = dx0 + (float(i) - 1.0), dxx = dx * dx;
        [unroll] for (uint j = 0u; j < 4u; ++j)
        {
            const uint t = tex0 + (COLS * j + i);
            const uint4 v = TEX[t];
            const float u = dx * XY[t];
            const float2 k = unhalf(v.w);
            const float q = dxx * k.x;
            texel(p0, v, k.y, u, q, dy0 + (float(j) - 1.0));
            texel(p1, v, k.y, u, q, dy1 + (float(j) - 1.0));
        }
    }
    const float3 col0 = float3(p0.a, p0.b.x), col1 = float3(p1.a, p1.b.x), feat0 = float3(p0.b.y, p0.c), feat1 = float3(p1.b.y, p1.c);

    const int2 size = PI2(148), end = min(size, PI2(184)), tile = PI2(192);
    const bool x_ = px0.x < end.x, in0 = x_ && px0.y < end.y, in1 = x_ && px1.y < end.y;
    const uint rgAt = PU(104), bAt = PU(112);
    float3 sum = 0.0;
    float cnt = 0.0;
    [branch] if (in0)
    {
        float3 h, o;
        blend(px0, s0, invIn, p0.ws, col0, feat0, h, o);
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
        blend(px1, s1, invIn, p1.ws, col1, feat1, h, o);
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
        HALF_OUT[px0 >> 1] = float4(curve3(sum / cnt) * 0.40816324949264526, 1.0);
#if ROWS_FLOW
    rowSignal(groupId.y, id);
#endif
}
