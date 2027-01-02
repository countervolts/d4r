// What preset K's layers with NVIDIA's roundings share (layer_k_x64.hlsl, layer_k_x64_tail.hlsl): the bindings, the order of
// the channels and the arithmetic. w64.hlsli has the matrices, compile_k.py exact_stream the weights' layout.
#define ROUNDED 1
#include "w64.hlsli"
#ifndef NATURAL
#define NATURAL 0           // 1: the order is the natural one
#endif
#ifndef IN_NATURAL
#define IN_NATURAL NATURAL  // of the channels of the tokens read
#endif
#if NATURAL
#define SLOT(i) (i)
#define UNSLOT(t) (t)
#else
#define SLOT(i) (((i) & 1u) | (((i) & 0xCu) >> 1) | (((i) & 2u) << 2))
#define UNSLOT(t) (((t) & 1u) | (((t) & 8u) >> 2) | (((t) & 6u) << 1))
#endif

#ifndef FRONT
#define FRONT 0             // 1: the first layer with the input stage inside it (front_k64.hlsli), whose bindings it has, and its own behind them
#endif
#if K_CHAIN
#define K_COHERENT globallycoherent
struct LayerConstants { int4 shape; uint4 offsets[27]; uint4 flow[3]; };
#else
#define K_COHERENT
struct LayerConstants { int4 shape; uint4 offsets[27]; };
#endif
ConstantBuffer<LayerConstants> layerConstants : register(b0);
#define pW layerConstants.shape.x
#define pH layerConstants.shape.y
#define pSx layerConstants.shape.z
#define pSy layerConstants.shape.w
#if FRONT
RWByteAddressBuffer wb : register(u12);         // (never written)
K_COHERENT RWByteAddressBuffer out0 : register(u9);
K_COHERENT RWByteAddressBuffer out1 : register(u10);
#else
RWByteAddressBuffer wb : register(u1);          // (never written)
K_COHERENT RWByteAddressBuffer inb : register(u2);
K_COHERENT RWByteAddressBuffer skb : register(u3);
K_COHERENT RWByteAddressBuffer out0 : register(u4);
#if HEAD
RWTexture2D<float4> tokOut : register(u5);
#else
K_COHERENT RWByteAddressBuffer out1 : register(u5);
#endif
#endif
#if SPLIT || defined(PART)
K_COHERENT RWByteAddressBuffer scratch : register(u6);
#endif
#if K_CHAIN
#if SPLIT || defined(PART)      // (the groups of a window in each dispatch have flags of their own)
globallycoherent RWByteAddressBuffer flowFlags : register(u7);
#define FLOW_PARTS FLOW_WORD(8)
#elif FRONT
globallycoherent RWByteAddressBuffer flowFlags : register(u11);
#else
globallycoherent RWByteAddressBuffer flowFlags : register(u6);
#endif
#define FLOW_FLAGS flowFlags
#define FLOW_LOADS
#define FLOW_WORD(i) layerConstants.flow[(i) / 4u][(i) % 4u]
#define FLOW_W pW
#define FLOW_H pH
#include "flow.hlsli"
#endif
// AMD's compiler moves a load down to its use, but not past a point where paths join: HERE is a branch that is never taken,
// which the driver cannot know, and what was asked for before it stays before it.
#define HERE [branch] if (pW == 0) { DeviceMemoryBarrier(); }

static const uint UC = uint(C), NT = uint(C) / 16u, UXC = uint(XC);
#if SPLIT || defined(PART)      // (a layer in several dispatches)
#define WINDOW (group.y * (uint(pW + pSx + 7) / 8u) + group.x)
// without barriers a window's groups follow one another: the next dispatch's first windows soon have what they wait for.
// (lanes() gets the dispatch's own number all the same: the compiler knows the upper bits of a quotient, and the zero made of them)
#if K_CHAIN
#define GROUP(id, parts) uint3((id).x / (parts), (id).y, (id).x % (parts))
#else
#define GROUP(id, parts) (id)
#endif
// a window's groups in each dispatch (the decoder's first is its patch expansion), and where their flags begin
#define GROUPS_E (KIND == 2 ? 4u : 0u)
#define GROUPS_T 4u
#define FLAGS_A GROUPS_E
#define FLAGS_T (FLAGS_A + uint(NH))
#define FLAGS_M (FLAGS_T + GROUPS_T)
#endif
// A split layer's scratch memory, bytes of a window: the attention's result [head][slice][2 tiles][lane], the decoder's input
// [slice][tile][lane], 8 bytes a lane
#define SCRATCH_X0 (4096u * NH)
#define WINDOW_BYTES (SCRATCH_X0 + (KIND == 2 ? 2048u * NT : 0u))
static uint tileAt, vecAt;          // the lane's place in a tile of 512 bytes, in a vector's sixteen values
float4 mul(uint2 a, uint2 b, float4 c) { return f4(mma16(uint4(a, 0u, 0u), uint4(b, 0u, 0u), m4(c))); }
float4 half4_(uint2 v) { return float4(unhalf(v.x), unhalf(v.y)); }
#define VEC(at) wb.Load2((at) + vecAt)
// A sum's rounding to binary16. w64.hlsli's r16 keeps too many bits of results below 2^-14, which some of these sums are
// (ROUND 0: that; about one value in a thousand of a layer's output ends a step beside NVIDIA's)
#ifndef ROUND
#define ROUND 1
#endif
#if ROUND
#define STEP(v) f32(h4(v))
#else
#define STEP(v) r16(v)
#endif
int mirror(int v, int n) { v = abs(v); return min(v, 2 * n - 2 - v); }
int tdiv2(int v) { return v < 0 ? -((-v) / 2) : v / 2; }
// the sum over the lanes that hold a matrix column, of two words each: the even numbers and the odd ones, pairs of pairs
float columnSum16(uint2 v)
{
#if NATURAL
    v = add16(v, uint2(exchange(v.x, 16u), exchange(v.y, 16u)));
    uint s = add16(uint2(v.x, 0u), uint2(v.y, 0u)).x;
    s = add16(uint2(s, 0u), uint2(exchange(s, 32u), 0u)).x;
#else
    uint s = add16(uint2(v.x, 0u), uint2(v.y, 0u)).x;
    s = add16(uint2(s, 0u), uint2(exchange(s, 32u), 0u)).x;
    s = add16(uint2(s, 0u), uint2(exchange(s, 16u), 0u)).x;
#endif
    return f16tof32(add16(uint2(s, 0u), uint2(s >> 16, 0u)).x);
}
// 1 / sqrt(a token's sum of squares), in both halves of a word
uint norm(uint2 x[NT])
{
    uint2 p[NT];
    FOR(i, NT) p[i] = mulr16(x[i], x[i]);
#if C == 32
    const uint2 s = add16(p[0], p[1]);
#elif C == 64
    const uint2 s = add16(add16(p[0], p[1]), add16(p[2], p[3]));
#elif C == 96
    const uint2 s = add16(add16(add16(p[0], p[1]), add16(p[2], p[3])), add16(p[4], p[5]));
#else
    uint2 s = add16(add16(add16(p[0], p[1]), add16(p[2], p[3])), add16(add16(p[4], p[5]), add16(p[6], p[7])));
#if C == 160
    s = add16(s, add16(p[8], p[9]));
#endif
#endif
    return f32tof16(r16(rsqrt(columnSum16(s)))) * 0x10001u;
}
// the activation of a sum whose last rounding is still to come (w64.hlsli ACTIVATIONS), in binary16
uint2 gelu16(float4 sum)
{
    const half zero = asfloat16(uint16_t(opaqueZero));
    const uint2 w = h4(sum);
    const half4 x = half4(halves(w.x), halves(w.y)), a = saturate(abs(x) * half(0.5));
    half4 y = mad(a, (half4)half(0.162109375), (half4)zero);
    y = half(0.412109375) - y;
    y = mad(x, y, (half4)zero);
    y = saturate(half(0.5) + y);
    y = x * y;
    const uint16_t4 b = asuint16(y);
    return uint2(uint(b.x) | (uint(b.y) << 16), uint(b.z) | (uint(b.w) << 16));
}
