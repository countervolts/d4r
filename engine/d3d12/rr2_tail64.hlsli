// ../rr/rr2_tail64.glsl for AMD's D3D12 driver (rr2_w.hlsl KIND 5): the pixel's output channels to the reconstruction's inputs.
RWTexture2D<float4> S176 : register(u3);
RWTexture2D<float4> S184 : register(u4);
RWTexture2D<float4> S192 : register(u5);
RWTexture2D<float4> S200 : register(u6);
#define TPF(o) asfloat(params.Load(o))
#define TSIG(x) (1.0 / (exp2((x) * asfloat(0xBFB8AA3Bu)) + 1.0))
void rr2_tail(int2 origin)
{
    const int2 W = int2(PRM(0u), PRM(1u)), p = origin + int2(lane & 7u, lane >> 3);
    const uint4 a = uint4(SM[12u * lane], SM[12u * lane + 1u], SM[12u * lane + 2u], SM[12u * lane + 3u]);
    const uint4 b = uint4(SM[12u * lane + 4u], SM[12u * lane + 5u], SM[12u * lane + 6u], SM[12u * lane + 7u]);
    const float2 c0 = unhalf(a.x), c1 = unhalf(a.y), c2 = unhalf(a.z), c3 = unhalf(a.w), c4 = unhalf(b.x), c8 = unhalf(SM[12u * lane + 8u]);
    const float4 c56 = float4(unhalf(b.y), unhalf(b.z)), c78 = float4(unhalf(b.w), c8);
    // (the softmax in binary16, whose constant is 1.442695's: 0x3DC5)
    const float mx = max(max(c56.x, c56.y), max(c56.z, c56.w));
    float4 w = cut16(exp2(r16(r16(c56 - mx) * 1.4423828125)));
    w = r16(w * r16(1.0 / r16(r16(w.x + w.z) + r16(w.y + w.w))));
    const float2 ab = TPF(208u) * r16(float4(TSIG(clamp(float2(c3.y, c4.x), -20.0, 20.0)), 0.0, 0.0)).xy;
    const float t = 2.0 / (exp2(c4.y * (TPF(212u) * 2.0 * asfloat(0xBFB8AA3Bu))) + 1.0) - 1.0;
    // the guide: the pixel's own (encoder 0's), and the half-resolution one sampled bilinearly and tinted
    const half4 s = sigmoid16(float4(c0, c1));
    const uint px = 8u * uint(W.x * p.y + p.x);
    const uint2 y = words(min(mad(guide3(PRM(14u) + px), (half3)(half(1.0) - s.w), times(times(upsampled(PRM(12u), p, W >> 1), times(s.xyz, (half3)halves(PRM(23u)).x)), (half3)s.w)), GUIDE_MAX));
    uint2 cov = h4(float4(ab * ab, t * (ab.x * ab.y), 0.0));   // NVIDIA rounds this image itself; the store cuts the others
    [branch] if (!win_whole) { cov.x = pinned(cov.x); cov.y = pinned(cov.y); }
    if (win_whole || all(uint2(p) < uint2(W)))
    {
        S184[p] = UNORM8(r16(float4(TSIG(float3(c2, c3.x)), 0.0)));
        S192[p] = UNORM8(w);
        S176[p] = SNORM8(2.0 / (exp2(c78 * (2.0 * asfloat(0xBFB8AA3Bu))) + 1.0) - 1.0);
        S200[p] = float4(unhalf(cov.x), unhalf(cov.y));
        arena.Store2(PRM(16u) + px, y);
    }
}
