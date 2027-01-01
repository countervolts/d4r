// ../rr/rr2_tail64.glsl for AMD's D3D12 driver (rr2_w.hlsl KIND 5): the pixel's output channels to the reconstruction's inputs.
RWTexture2D<float4> S176 : register(u3);
RWTexture2D<float4> S184 : register(u4);
RWTexture2D<float4> S192 : register(u5);
RWTexture2D<float4> S200 : register(u6);
#define TPF(o) asfloat(params.Load(o))
#define TSIG(x) (1.0 / (exp2((x) * asfloat(0xBFB8AA3Bu)) + 1.0))
// upsampled() for a pixel p with four texels around it, which lie in two pairs side by side; p - 1 is not negative then
half3 upsampled4(uint low, uint2 p, uint w)
{
    const uint2 i0 = (p - 1u) >> 1;
    const uint r0 = low + 8u * (uint(uint16_t(i0.y)) * uint(uint16_t(w)) + i0.x);
    const uint4 a = arena.Load4(r0), b = arena.Load4(r0 + 8u * w);
    // the weights of the farther texel and of the nearer one: 0.25 and 0.75 for an odd p, else the other way round
    const uint2 fu = select((p & 1u) != 0u, 0x3A003400u, 0x34003A00u);
    const half2 x = halves(fu.x), y = halves(fu.y);
    half3 g = times(times(three(a.zw), (half3)x.x), (half3)y.y);
    g = mad(times(three(a.xy), (half3)x.y), (half3)y.y, g);
    g = mad(times(three(b.xy), (half3)x.y), (half3)y.x, g);
    return mad(times(three(b.zw), (half3)x.x), (half3)y.x, g);
}
// INSIDE: the window lies in the picture, and no pixel of it at the picture's sides
void rr2_tail(const bool INSIDE, int2 origin)
{
    const int2 W = int2(PRM(0u), PRM(1u)), p = origin + int2(lane & 7u, lane >> 3);
    const uint at = 16u * lane;
    const uint4 a = uint4(SM[at], SM[at + 1u], SM[at + 2u], SM[at + 3u]), b = uint4(SM[at + 4u], SM[at + 5u], SM[at + 6u], SM[at + 7u]);
    const float2 c0 = unhalf(a.x), c1 = unhalf(a.y), c2 = unhalf(a.z), c3 = unhalf(a.w), c4 = unhalf(b.x), c8 = unhalf(SM[at + 8u]);
    const float4 c56 = float4(unhalf(b.y), unhalf(b.z)), c78 = float4(unhalf(b.w), c8);
    const half2 h5 = halves(b.y), h6 = halves(b.z);
    // (the softmax in binary16, whose constant is 1.442695's: 0x3DC5)
    const float mx = max(max(h5.x, h5.y), max(h6.x, h6.y));
    float4 w = cut16(exp2(r16(r16(c56 - mx) * 1.4423828125)));
    w = r16(w * r16(1.0 / r16(r16(w.x + w.z) + r16(w.y + w.w))));
    const float2 ab = TPF(208u) * r16(float4(TSIG(float2(clamp(half2(halves(a.w).y, halves(b.x).x), half(-20.0), half(20.0)))), 0.0, 0.0)).xy;
    const float t = 2.0 / (exp2(c4.y * (TPF(212u) * 2.0 * asfloat(0xBFB8AA3Bu))) + 1.0) - 1.0;
    // the guide: the pixel's own (encoder 0's), and the half-resolution one sampled bilinearly and tinted
    const half4 s = sigmoid16(float4(c0, c1));
    const uint px = 8u * (INSIDE ? uint(uint16_t(W.x)) * uint(uint16_t(p.y)) + uint(p.x) : uint(W.x * p.y + p.x));
    const half3 low = INSIDE ? upsampled4(PRM(12u), uint2(p), uint(W.x) >> 1) : upsampled(PRM(12u), p, W >> 1);
    const uint2 y = words(min(mad(guide3(PRM(14u) + px), (half3)(half(1.0) - s.w), times(times(low, times(s.xyz, (half3)halves(PRM(23u)).x)), (half3)s.w)), GUIDE_MAX));
    uint2 cov = h4(float4(ab * ab, t * (ab.x * ab.y), 0.0));   // NVIDIA rounds this image itself; the store cuts the others
    if (!INSIDE) { [branch] if (!win_whole) { cov.x = pinned(cov.x); cov.y = pinned(cov.y); } }
    if (INSIDE || win_whole || all(uint2(p) < uint2(W)))
    {
        S184[p] = UNORM8(r16(float4(TSIG(float3(c2, c3.x)), 0.0)));
        S192[p] = UNORM8(w);
        S176[p] = SNORM8(2.0 / (exp2(c78 * (2.0 * asfloat(0xBFB8AA3Bu))) + 1.0) - 1.0);
        S200[p] = float4(unhalf(cov.x), unhalf(cov.y));
        arena.Store2(PRM(16u) + px, y);
    }
}
