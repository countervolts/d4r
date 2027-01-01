// What preset K's fast layers share for RDNA 4 on D3D12 (layer_k_t.hlsl K_LEAN, layer_k_stream.hlsl, layer_k_deep.hlsl), behind
// ags_wmma.hlsli. In a matrix of binary16 a lane holds eight numbers of a row in four words; pW is the layer's width, lane the lane's number.
#ifndef D4R_LAYER_K_FAST
#define D4R_LAYER_K_FAST
float16_t2 halves(uint v) { return unpackFloat2x16(v); }
uint bits(float16_t2 v) { return packFloat2x16(v); }
// Sums and products element by element, to the nearest. They are packed instructions, which the language's own arithmetic does not always
// become; the driver fuses a product with the sum it goes into
Matrix16 add16(Matrix16 a, Matrix16 b) { return matrixElements(MatrixAcc16, 1u, a, b); }
Matrix16 mul16(Matrix16 a, Matrix16 b) { return matrixElements(MatrixAcc16, 3u, a, b); }
// a lane's four words of a matrix (the others are no part of it in a wave of 32 lanes)
Matrix16 words4(uint4 v)
{
    Matrix16 m;
    m.reg[0] = v.x; m.reg[1] = v.y; m.reg[2] = v.z; m.reg[3] = v.w;
    m.reg[4] = 0u; m.reg[5] = 0u; m.reg[6] = 0u; m.reg[7] = 0u;
    return m;
}
uint4 words(Matrix16 m) { return uint4(m.reg[0], m.reg[1], m.reg[2], m.reg[3]); }
Matrix16 filled(uint w) { return words4(uint4(w, w, w, w)); }

// Twice the GELU (compile_k.py halves the matrix that takes it): x + |x| m (2 a - 2 b m), m = min(|x|, 2)
Matrix16 gelu2(Matrix16 x)
{
    // (|x| by a mask that the driver does not know: it would take it as a modifier, which packed instructions lack)
    const uint mask = 0x7fff7fffu ^ (uint(pW) >> 24);
    Matrix16 a = x, p = x;
    [unroll] for (uint i = 0; i < 4; ++i) {
        a.reg[i] = x.reg[i] & mask;
        const float16_t2 m = min(halves(a.reg[i]), float16_t(2.0));
        p.reg[i] = bits(m * mad(m, float16_t(-0.1621621549129486), float16_t(0.8243243098258972)));
    }
    return add16(mul16(a, p), x);
}

// Addresses. Each is a part of the lane's own, worked out once, and one that the whole wave shares. A zero of which the driver knows no bit,
// in the lane's part, keeps the constants out of it, where they would cost an instruction for every load: they stay the loads' offsets
#define UNKNOWN_ZERO(group) uint(int((group).x) >> 16)
// (lane & mask) * (factor << shift) + c in one instruction (v_mad_u32_u24); a product of 32-bit factors takes four times as long. The driver
// takes it for forms like this one only: a mask of the lane's number, and a factor of the whole wave that is shifted and then masked
#define MAD24(mask, factor, shift, c) ((lane & (mask)) * ((uint(factor) << (shift)) & 0xffffffu) + (c))
int mirror(int v, int n) { v = abs(v); return min(v, 2 * n - 2 - v); }
#endif
