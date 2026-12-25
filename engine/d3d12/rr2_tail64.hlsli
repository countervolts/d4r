// ../rr/rr2_tail64.glsl for AMD's D3D12 driver (rr2_w.hlsl KIND 5): the pixel's output channels to the reconstruction's inputs.
RWTexture2D<float4> S176 : register(u3);
RWTexture2D<float4> S184 : register(u4);
RWTexture2D<float4> S192 : register(u5);
RWTexture2D<float4> S200 : register(u6);
#define TPF(o) asfloat(params.Load(o))
#define TSIG(x) (1.0 / (exp2((x) * asfloat(0xBFB8AA3Bu)) + 1.0))
float3 t_guide(uint at) { const uint2 w = arena.Load2(at); return float3(unhalf(w.x), unhalf(w.y).x); }
void rr2_tail(int2 origin)
{
    const int2 W = int2(PRM(0u), PRM(1u)), p = origin + int2(lane & 7u, lane >> 3);
    const uint4 a = uint4(SM[12u * lane], SM[12u * lane + 1u], SM[12u * lane + 2u], SM[12u * lane + 3u]);
    const uint4 b = uint4(SM[12u * lane + 4u], SM[12u * lane + 5u], SM[12u * lane + 6u], SM[12u * lane + 7u]);
    const float2 c0 = unhalf(a.x), c1 = unhalf(a.y), c2 = unhalf(a.z), c3 = unhalf(a.w), c4 = unhalf(b.x), c8 = unhalf(SM[12u * lane + 8u]);
    const float4 c56 = float4(unhalf(b.y), unhalf(b.z)), c78 = float4(unhalf(b.w), c8);
    const float mx = max(max(c56.x, c56.y), max(c56.z, c56.w));
    float4 w = exp2((c56 - mx) * asfloat(0x3FB8AA3Bu));
    w *= 1.0 / ((w.x + w.y) + (w.z + w.w));
    const float2 ab = unhalf(h4(float4(TPF(208u) * TSIG(clamp(float2(c3.y, c4.x), -20.0, 20.0)), 0.0, 0.0)).x);
    const float t = 2.0 / (exp2(c4.y * (TPF(212u) * 2.0 * asfloat(0xBFB8AA3Bu))) + 1.0) - 1.0;
    // the guide: the pixel's own (encoder 0's), and the half-resolution one sampled bilinearly and tinted
    const float2 tz = TSIG(c1);
    const float3 tint = float3(TSIG(c0), tz.x) * unhalf(PRM(23u)).x;
    const int2 h = W >> 1, i0 = max(p - 1, 0) >> 1, i1 = min(i0 + 1, h - 1);
    const float2 f = select(p <= 0, 0.0, select((p & 1) == 1, 0.25, 0.75));
    const uint lo = PRM(12u), r0 = lo + 8u * uint(i0.y * h.x), r1 = lo + 8u * uint(i1.y * h.x);
    const float3 g = lerp(lerp(t_guide(r0 + 8u * uint(i0.x)), t_guide(r0 + 8u * uint(i1.x)), f.x),
                          lerp(t_guide(r1 + 8u * uint(i0.x)), t_guide(r1 + 8u * uint(i1.x)), f.x), f.y);
    const uint px = 8u * uint(W.x * p.y + p.x);
    uint2 y = h4(float4(min(lerp(t_guide(PRM(14u) + px), g * tint, tz.y), 65504.0), 0.0));
    uint2 cov = h4(float4(ab * ab, t * (ab.x * ab.y), 0.0));   // NVIDIA rounds this image itself; the store cuts the others
    [branch] if (!win_whole) { y.x = pinned(y.x); y.y = pinned(y.y); cov.x = pinned(cov.x); cov.y = pinned(cov.y); }
    if (win_whole || all(uint2(p) < uint2(W)))
    {
        S184[p] = float4(TSIG(float3(c2, c3.x)), 0.0);
        S192[p] = w;
        S176[p] = 2.0 / (exp2(c78 * (2.0 * asfloat(0xBFB8AA3Bu))) + 1.0) - 1.0;
        S200[p] = float4(unhalf(cov.x), unhalf(cov.y));
        arena.Store2(PRM(16u) + px, y);
    }
}
