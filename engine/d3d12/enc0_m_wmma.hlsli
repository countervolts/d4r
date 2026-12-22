// Native M input product. Feature gathering and its DWORD layout stay shared
// with the scalar GLSL path. Each wave embeds its own 4x4-token block.
// D4R_M_INPUT_TILES (D4RML008): the matrix in 16x16 tiles (runtime_m_rdna3.inc) instead of [128][64], whose transposed
// tiles the driver gathers in 16-bit loads and lane exchanges
#ifndef D4R_M_INPUT_TILES
#define D4R_M_INPUT_TILES 0
#endif
// D4R_M_PLANES: the tokens in the HIP network's order, [2][tok.y][tok.x][32] (m_planes.hlsl), not [tok.y][tok.x][64]
#ifndef D4R_M_PLANES
#define D4R_M_PLANES 0
#endif
#include "m_endpoint.hlsli"
int2 blockOf(uint b) { return 8 * (2 * int2(gl_WorkGroupID.xy) + int2(b & 1u, b >> 1)) - p.shift; }
Matrix16 inputWeight(uint k, uint n)                // slots 16 k onwards to channels 16 n onwards
{
#if D4R_M_INPUT_TILES
    return matrixLoad(MatrixA16, w8_raw, (k * 4 + n) * 512, 32);
#else
    return matrixLoad(MatrixA16 | 0x80u, w8_raw, k * 2048 + n * 32, 128);
#endif
}
uint tokenWord(uint token, uint word)
{
#if D4R_M_PLANES
    return ((word >> 3) * uint(p.tok.x * p.tok.y) + token) * 8 + (word & 7);
#else
    return token * 16 + word;
#endif
}
void main()
{
    const uint lane = gl_SubgroupInvocationID, wave = gl_SubgroupID;
    const float e1 = p.expo == 0.0 ? 1.0 : p.expo, e2 = p.expoPrev == 0.0 ? 1.0 : p.expoPrev;
    gatherPixel(lane, blockOf(wave), 16u * wave, e1, e2, true);
    gatherPixel(lane + 32u, blockOf(wave), 16u * wave, e1, e2, false);
    const uint base = wave * 16 * 68;
    // Each step's weights are requested while the step before computes: AMD's compiler issues a load where the source
    // has it and waits right before its first use. Two sets of tiles by turns, not a copy: DXC makes a copied array an
    // alias of its source, which the next request then overwrites.
    Matrix16 acc[4], w[2][2][4];
    [unroll] for (uint j = 0; j < 2; ++j) [unroll] for (uint n = 0; n < 4; ++n) w[0][j][n] = inputWeight(j, n);
    [unroll] for (uint n = 0; n < 4; ++n) acc[n] = matrixLoad(MatrixAcc16 | 0x80u, w16_raw, n * 32, 128);
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint n = 0; n < 4; ++n) acc[n] = matrixConvert(MatrixAcc16, MatrixAcc32, acc[n]);
    [unroll] for (uint q = 0; q < 4; ++q) {         // 32 slots a step
        const Matrix16 b0 = matrixSharedLoad(MatrixB16 | 0x80u, base + 16 * q, 68);
        const Matrix16 b1 = matrixSharedLoad(MatrixB16 | 0x80u, base + 16 * q + 8, 68);
        if (q < 3) [unroll] for (uint j = 0; j < 2; ++j) [unroll] for (uint n = 0; n < 4; ++n)
            w[(q + 1) & 1][j][n] = inputWeight(2 * (q + 1) + j, n);
        [unroll] for (uint n = 0; n < 4; ++n) {
            Matrix16 sum = matrixFill(MatrixAcc32, 0);
            sum = matrixMultiplyAdd(w[q & 1][0][n], b0, sum);
            sum = matrixMultiplyAdd(w[q & 1][1][n], b1, sum);
            [unroll] for (uint i = 0; i < 8; ++i)
                acc[n].reg[i] = asuint(roundHalfSat(asfloat(sum.reg[i]) + asfloat(acc[n].reg[i])));
        }
    }
    // All input products finish before each wave reuses its feature region: rows of 64 binary16 values, 36 words apart
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint n = 0; n < 4; ++n)
        matrixSharedStore(MatrixAcc16 | 0x80u, base + 8 * n, 36, matrixConvert(MatrixAcc32, MatrixAcc16, acc[n]));
    GroupMemoryBarrierWithGroupSync();
    uint v[4][2][2];
    [unroll] for (uint n = 0; n < 4; ++n) [unroll] for (uint e = 0; e < 2; ++e) [unroll] for (uint h = 0; h < 2; ++h)
        v[n][e][h] = matrixShared[base + ((lane + 32 * e) / 4) * 36 + 8 * n + 2 * ((lane + 32 * e) % 4) + h];
    [unroll] for (uint e = 0; e < 2; ++e) {
        const uint i = lane + 32 * e, row = i / 4, ch = i % 4;
        const int2 pos = (blockOf(wave) >> 1) + int2(row & 3, row >> 2);
        if (all(pos >= 0) && pos.x < p.tok.x && pos.y < p.tok.y)
            [unroll] for (uint n = 0; n < 4; ++n)   // FP8 codes of the values clamped to +-2 pi
                outb.a[tokenWord(pos.y * p.tok.x + pos.x, 4 * n + ch)] = codesWord(e4m3Codes2Pi(v[n][e][0]), e4m3Codes2Pi(v[n][e][1]));
    }
}
