// Two binary16 values at a time (as the word they share), for the stages beside the network on RDNA 3 (endpoint_l.hlsl,
// enc0_m_wmma.hlsli): fp8_soft.glsl's scalar forms, bit for bit, in packed operations. Checked for all 65536 values.
#ifndef D4R_M_ENDPOINT_HLSLI
#define D4R_M_ENDPOINT_HLSLI
uint16_t2 u16pair(uint v) { return uint16_t2(uint16_t(v & 0xffffu), uint16_t(v >> 16)); }
uint u16word(uint16_t2 v) { return uint(v.x) | (uint(v.y) << 16); }
uint signMask(uint16_t2 v) { return u16word(uint16_t2(int16_t2(v) >> int16_t2(15, 15))); }
// e4m3Code of both, one in the low byte of each half (kernels/m/swin_common.h direct_codes8x2, SWIN_CODES_PK): code + 64
// for normals from the rounded bits, for subnormals from |h| + 2, whose last place is E4M3's subnormal step
uint e4m3Codes2(uint bits)
{
    const uint m = bits & 0x7fff7fffu, bit = u16word(u16pair(m) >> uint16_t2(7, 7)) & 0x00010001u;
    const uint normal = u16word(u16pair(m + bit + 0x003f003fu) >> uint16_t2(7, 7));
    precise const float16_t2 biased = asfloat16(u16pair(m)) + float16_t2(2.0, 2.0);
    const uint tinyCode = u16word(asuint16(biased) - uint16_t2(0x3fc0, 0x3fc0));
    const uint tiny = signMask(u16pair(m) - uint16_t2(0x2400, 0x2400));
    const uint code = u16word(min(u16pair((tinyCode & tiny) | (normal & ~tiny)), uint16_t2(0xbe, 0xbe)));
    const uint nan = signMask(uint16_t2(0x7c00, 0x7c00) - u16pair(m)) & 0x00010001u;
    return ((bits >> 8) & 0x00800080u) | u16word(u16pair(code | nan) - uint16_t2(0x40, 0x40));
}
uint codesWord(uint x, uint y) { return (x & 0xffu) | ((x >> 8) & 0xff00u) | ((y & 0xffu) << 16) | ((y << 8) & 0xff000000u); }
uint e4m3Codes4(uint a, uint b) { return codesWord(e4m3Codes2(a), e4m3Codes2(b)); }
// e4m3Code(clamp(v, -6.2831855, 6.2831855)) of both (6.28125 is the last binary16 value inside). Nothing saturates and
// no NaN is left, so the grid value (reluE4m3's v + M - M) times 2^-8 has the code's magnitude bits at bit 7.
uint e4m3Codes2Pi(uint bits)
{
    const float16_t2 lim = float16_t2(6.28125, 6.28125);
    const float16_t2 v = min(max(asfloat16(u16pair(bits)), -lim), lim);
    const uint b = u16word(asuint16(v));
    const float16_t2 m = asfloat16(max(u16pair(b & 0x7c007c00u), uint16_t2(9 << 10, 9 << 10)) + uint16_t2(0x1e00, 0x1e00));
    precise const float16_t2 up = v + m;
    precise const float16_t2 r = up - m;
    const uint h = u16word(asuint16(r * float16_t2(0.00390625, 0.00390625)));
    return ((h >> 7) & 0x007f007fu) | ((b >> 8) & 0x00800080u);
}
// max(v, 0) rounded to the E4M3 grid (e4m3PackF32): v + M - M with M = 1.5 * 2^(e + 7) for v's exponent e
uint reluE4m3(uint bits)
{
    const float16_t2 v = min(max(asfloat16(u16pair(bits)), float16_t2(0.0, 0.0)), float16_t2(448.0, 448.0));
    const uint16_t2 e = max(u16pair(u16word(asuint16(v)) & 0x7c007c00u), uint16_t2(9 << 10, 9 << 10));
    const float16_t2 m = asfloat16(e + uint16_t2((7 << 10) | 0x200, (7 << 10) | 0x200));
    precise const float16_t2 up = v + m;
    precise const float16_t2 r = up - m;
    return u16word(asuint16(r)) & 0x7fff7fffu;
}
// layer_m_wmma.hlsl's gelu of a binary16 value: the clamp's bounds are binary16 values, and the products read the halves
float geluHalf(uint bits)
{
    const float16_t x = asfloat16(uint16_t(bits & 0xffffu)), y = clamp(x, (float16_t)-2.0, (float16_t)2.0);
    return (float)x * mad((float)y, mad(-abs((float)y), 0.08108133, 0.41216981), 0.5);
}
#ifdef D4R_M_NO_Q8
// softmax numerators of two scores (expPair without its conversions: the scores are binary16 already)
uint expHalves(uint scores)
{
    const float16_t2 t = clamp(asfloat16(u16pair(scores)) * (float16_t)(0.0972222164273262 / 5.656854152679443),
                               (float16_t)-0.55615234375, (float16_t)0.55615234375);
    const float16_t2 q = mad(t, mad(t, -t, (float16_t2)0.92730712890625), (float16_t2)1.375);
    return (u16word(asuint16(q)) << 5) + 0x7ff88000;
}
#endif
#endif
