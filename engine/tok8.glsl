// Preset M's int8 tokens between the stages of the RDNA2 build (compile_m.py --rdna2, docs/rdna2-speedups.md): one fixed scale a
// channel, folded into the weights (m_shared.h foldTok8, which must agree with every format here). Used by the *_m_tok8.comp stages.
#ifndef D4R_TOK8_GL
#define D4R_TOK8_GL
// channels (0, 2) and (1, 3) of a word of int8 as binary16 integers: 1024 + (x + 128) has x + 128 in its low mantissa bits
void tok8Ints(uint w, out f16vec2 e, out f16vec2 o)
{
    const uint t = w ^ 0x80808080u;
    e = unpackFloat2x16((t & 0x00FF00FFu) | 0x64006400u) + f16vec2(-1152.0);
    o = unpackFloat2x16(((t >> 8) & 0x00FF00FFu) | 0x64006400u) + f16vec2(-1152.0);
}
// u in [0, 1] (saturated by the caller) to int8 -127 .. 127, channels (0, 2) and (1, 3) of a word
uint tok8Pack(f16vec2 e, f16vec2 o)
{
    const uint a = packFloat2x16(fma(e, f16vec2(254.0), f16vec2(1409.0))), b = packFloat2x16(fma(o, f16vec2(254.0), f16vec2(1409.0)));
    return (a & 0x00FF00FFu) | ((b << 8) & 0xFF00FF00u);
}
uint tok8Pack4(float a, float b, float c, float d)
{
    return tok8Pack(clamp(f16vec2(a, c), f16vec2(0.0), f16vec2(1.0)), clamp(f16vec2(b, d), f16vec2(0.0), f16vec2(1.0)));
}
// the same with one conversion less: odd channels come in units of 128 plus half a step and are saturated by the snorm16 conversion into the high bytes
// (m_shared.h foldTok8 Sn)
uint tok8Pack4n(float a, float b, float c, float d)
{
    const uint e = packFloat2x16(fma(f16vec2(clamp(float16_t(a), float16_t(0.0), float16_t(1.0)), clamp(float16_t(c), float16_t(0.0), float16_t(1.0))), f16vec2(254.0), f16vec2(1409.0)));
    return (0x00FF00FFu & e) | (~0x00FF00FFu & packSnorm2x16(vec2(b, d)));
}
// The input stage's tokens, the values the picture is most sensitive to: 8-bit floats with 3 exponent and 4 mantissa bits and a scale a channel. The code is a
// binary16 number below 2^-7 without its low six bits, so both ways are shifts. Largest value: E3Max = 1.9375 2^-8 (m_shared.h).
const float E3Max = 0.007568359375;
void e3m4Values(uint w, out f16vec2 e, out f16vec2 o)      // channels (0, 2) and (1, 3)
{
    // an arithmetic shift puts the sign at bits 15 to 13, the mask clears two of them
    e = unpackFloat2x16(pack32(unpack16(int(w << 8)) >> 2) & 0x9FC09FC0);
    o = unpackFloat2x16(pack32(unpack16(int(w)) >> 2) & 0x9FC09FC0);
}
uint e3m4Pack(f16vec2 e, f16vec2 o)     // |values| <= E3Max
{
    const uint a = packFloat2x16(e) + 0x00200020u, b = packFloat2x16(o) + 0x00200020u;
    const uint x = (0x007F007Fu & (a >> 6)) | (~0x007F007Fu & (a >> 8)), y = (0x7F007F00u & (b << 2)) | (~0x7F007F00u & b);
    return (0x00FF00FFu & x) | (~0x00FF00FFu & y);
}
#endif
