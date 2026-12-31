// Ray Reconstruction preset F's network on AMD's D3D12 driver with one 64-lane wave per 8x8-token window: what
// rr2_x.hlsl and rr2_w.hlsl (engine/rr/rr2_x.comp and rr2_w.comp with RR2_LEAN) share.
#include "w64.hlsli"
ByteAddressBuffer params : register(t0);
ByteAddressBuffer weights : register(t1);
#if RR2_FLOW
globallycoherent
#endif
RWByteAddressBuffer arena : register(u2);
#define HOLD_IN arena
#define PRM(i) params.Load(4u * (i))
#if RR2_FLOW     // without a barrier between the layers: RR2_FLOW is the place of the flow words in the parameters
#define FLOW_FLAGS arena
#define FLOW_WORD(i) params.Load(RR2_FLOW + 4u * (i))
#define FLOW_W int(PRM(0u))
#define FLOW_H int(PRM(1u))
#include "flow.hlsli"
#endif
// ---------------------------------------------------------------- weights
#define TA(rw, base, k, mt, kt) weights.Load((rw) + ((base) + 256u * ((mt) * (uint(k) / 16u) + (kt))))
#define TV(rw, kt, nt) weights.Load((rw) + (W_WVT0 + 256u * ((kt) * 2u + (nt))))
// The matrices of rr2_x.hlsl and rr2_w.hlsl, but for the guide's head: tiles four side by side (compile_rr_dxil.py woven, w64.hlsli RW4), in the
// order above: [output][input], the values' projections [input][output]. The lane's words of the tiles 4g ... 4g + 3
#define T4(rw, base, g) weights.Load4((rw) + ((base) + 1024u * (g)))
float4 bias(uint at) { return asfloat(weights.Load4(4u * cb + at)); }

// ---------------------------------------------------------------- the window (rr2_win.glsl)
uint inter(uint j) { return (j & ~31u) | (((j & 31u) >> 2) << 1) | (j & 1u) | (((j >> 1) & 1u) << 4); }
// (a level of six tokens or fewer has windows that reach past its mirror image too: they get its last token, as NVIDIA's
// kernels give them)
int mirror(int v, int n) { v = abs(v); return int(min(uint(min(v, 2 * n - 2 - v)), uint(n - 1))); }
#define WIN_LX ((col & 1u) | ((col >> 2) << 1))
#define WIN_LY (col & 2u)
#define WIN_DY(wv) (((wv) & 1u) + 4u * ((wv) >> 1))
static uint win_at[4];    // [slice]: the token's index in the level's picture times 8, a word index for a 32-channel plane
static bool win_in[4];    // the token lies in the picture, not in the mirrored margin
static bool win_whole;    // all of them do (the same on every lane)
void win_find(int x0, int y0, int ex, int ey)
{
    win_whole = x0 >= 0 && y0 >= 0 && x0 + 8 <= ex && y0 + 8 <= ey;
    [branch] if (win_whole)
    {
        const uint l = (WIN_LY != 0u ? 16u * uint(ex) : 0u) + 8u * WIN_LX;
        FOR(wv, 4) { win_at[wv] = l + 8u * uint((y0 + int(WIN_DY(wv))) * ex + x0); win_in[wv] = true; }
    }
    else
    {
        const int tx = x0 + int(WIN_LX);
        const uint mx = 8u * uint(mirror(tx, ex));
        const bool ix = tx >= 0 && tx < ex;
        FOR(wv, 4)
        {
            const int ty = y0 + int(WIN_LY + WIN_DY(wv));
            win_at[wv] = uint(mirror(ty, ey) * ex) * 8u + mx; win_in[wv] = ix && ty >= 0 && ty < ey;
        }
    }
}
// Score tiles are computed for key tiles >= the query tile, the others read back transposed: the score of key k and query q
// is the one of key q and query k, which another lane holds. Slots: the cross quadrant 0 - 3; (1, 0), then (3, 2) in 4.
#define SLOT(hi, lo) (((hi) == (lo) + 1u && ((lo) & 1u) == 0u ? 4u : ((hi) - 2u) * 2u + (lo)) * 256u)
// In the order of the lane that reads them: its four are one load. They lie in the stage's shared memory SM, which holds
// nothing else during the attention
void scorePut(uint hi, uint lo, float4 e)
{
    const uint at = 16u * cb + col + opaqueWord;
    FOR(i, 4) SM[at + SLOT(hi, lo) + 16u * i] = asuint(e[i]);
}
float4 scoreGet(uint hi, uint lo)
{
    const uint at = 16u * col + cb + opaqueWord;
    float4 e;
    FOR(i, 4) e[i] = asfloat(SM[at + SLOT(hi, lo) + i]);
    return e;
}

// ---------------------------------------------------------------- the guide: the picture itself on its way through the network, three
// binary16 a token. With RTX-matched roundings, single binary16 operations: a mad is one rounding, every other product has its own.
// The compiler regroups a chain of products, a * (b * c) to (a * b) * c, and in binary16 that is another value: up to a last place too
// bright in 4 of 10 pixels. times(a, b) is a product fused with a zero that the driver does not know: it stays where it stands, in the
// same time (`precise` does too, but it splits the multiply-adds of the whole network in front of it, 0.9% of the time)
half3 times(half3 a, half3 b) { return mad(a, b, (half3)asfloat16(uint16_t(opaqueZero))); }
// The mean of four, (a + b) + (c + d) of their quarters: the last sum is a product with a one that the driver does not know
half3 mean4(half3 a, half3 b, half3 c, half3 d)
{
    const half3 q = half(0.25);
    return mad(mad(a, q, times(b, q)), (half3)asfloat16(uint16_t(0x3C00u + opaqueZero)), mad(c, q, times(d, q)));
}
half3 guide3(uint at) { const uint2 a = arena.Load2(at); return half3(halves(a.x), halves(a.y).x); }
uint2 words(half3 v) { const uint3 w = asuint16(v); return uint2(w.x | (w.y << 16), w.z); }
half3 three(uint2 w) { return half3(halves(w.x), halves(w.y).x); }
half4 sigmoid16(float4 h) { return half4(r16(1.0 / (exp2(h * asfloat(0xBFB8AA3Bu)) + 1.0))); }
// the guide one level down, of the size h, at the token p of this one: bilinear, half-pixel centres
half3 upsampled(uint low, int2 p, int2 h)
{
    const int2 i0 = max(p - 1, 0) >> 1, i1 = min(i0 + 1, h - 1);
    const half2 f = select(p <= 0, (half2)half(0.0), select((p & 1) == 1, (half2)half(0.25), (half2)half(0.75))), u = half(1.0) - f;
    const uint r0 = low + 8u * uint(i0.y * h.x), r1 = low + 8u * uint(i1.y * h.x);
    half3 g = times(times(guide3(r0 + 8u * uint(i1.x)), (half3)f.x), (half3)u.y);
    g = mad(times(guide3(r0 + 8u * uint(i0.x)), (half3)u.x), (half3)u.y, g);
    g = mad(times(guide3(r1 + 8u * uint(i0.x)), (half3)u.x), (half3)f.y, g);
    return mad(times(guide3(r1 + 8u * uint(i1.x)), (half3)f.x), (half3)f.y, g);
}
#define GUIDE_MAX ((half3)half(65504.0))
