// Preset L's stages beside the HIP network on RDNA 3 (m_d3d12_build.py: enc0_l_planes and dec0_l_planes), each in one
// dispatch, which keeps the 32 to 64 bytes a pixel that the separate stages hand over out of memory:
//   FRONT 1: the features (enc0_l_features.comp), the embedding, the 4x4-window block and the patch merge
//   FRONT 0: the patch expansion, the block and the reconstruction's inputs (dec0_l_head.comp)
// The arithmetic is layer_m_wmma.hlsl's, merge_m_wmma.hlsl's and expand_m_wmma.hlsl's, every sum in the same order, so
// the values are the same bit for bit. The tokens are in the network's order, [2][h][w][32] (m_planes.hlsl).
// A group is 8x8 pixels, two waves of two windows each, and holds 4x4 whole parent tokens: one operand of the merge and
// of the expansion, whose products the waves share out.
// AMD's D3D12 compiler issues a load where the source has it and waits right before its first use, a memory round trip a
// weight tile. So every step requests the next step's weights before it computes, and a wave's windows share the tiles.
#ifndef FRONT
#define FRONT 1
#endif
#define WINDOWS 2                                   // a wave
#define C 32
#define NH 2
#define D4R_M_NO_Q8 1
#include "../dialect_hlsl.h"
#include "../fp8_soft.glsl"
#define STRIDE 20                                   // words a row of 32 binary16 channels (18 or 17 are no faster)
#define SCORES 12                                   // words a row of 16 scores
#define HALF_WORDS (16 * STRIDE)
#define WORDS (2 * HALF_WORDS)                      // a window's shared memory: X, then Q / scores / H
#define D4R_WMMA_SHARED_WORDS (2 * WINDOWS * WORDS)
#include "ags_wmma.hlsli"
#include "m_layer_params.hlsli"
#if FRONT
ByteAddressBuffer weights : register(t10), vectors : register(t11);
RWByteAddressBuffer skipOut : register(u14), tokensOut : register(u15);
#define ENC0_PARAMS t13
#define ENC0_ENDPOINT 1
#include "enc0_l_fused.hlsli"                       // t1-t6, u7-u9, t12 and the parameters
#else
ByteAddressBuffer weights : register(t1), vectors : register(t2), inputs : register(t3), skips : register(t4);
struct HeadParams { int2 size; int tokW; uint reset; float2 rndOffs, rnd2hi, hiSize, histOffs; float sigma, rho; float2 renderInv; };
RWStructuredBuffer<HeadParams> headParams : register(u7);
RWTexture2D<snorm float4> featOut : register(u8);
RWTexture2D<unorm float4> gateOut : register(u9), mixOut : register(u10);
RWTexture2D<float4> covOut : register(u11);
#include "../round_half.glsl"
#include "../normalized_store.glsl"
#include "../l_head.glsl"
#endif
static uint waveIndex;                              // the wave's place in its group
groupshared uint waveCounter;
// a wave reads only its own windows' shared memory between the group's two handoffs: order, no wait for the other wave
#define ORDER GroupMemoryBarrier()
#include "m_endpoint.hlsli"
#define X(win) ((waveIndex * WINDOWS + (win)) * WORDS)
#define H(win) (X(win) + HALF_WORDS)
#define EACH_WINDOW [unroll] for (uint win = 0; win < WINDOWS; ++win)
#define EACH(n) [unroll] for (uint n = 0; n < 2; ++n)
// a count the compiler cannot see through (the grid is far below 2^30), so that it keeps the loop
#define COUNT(n) ((n) + (mParameter(0) >> 30))
uint pk(float2 v) { return packHalf2x16(v); }
float2 unpk(uint v) { return unpackHalf2x16(v); }
Matrix16 toHalf(Matrix16 v) { return matrixConvert(MatrixAcc32, MatrixAcc16, v); }
Matrix16 toFloat(Matrix16 v) { return matrixConvert(MatrixAcc16, MatrixAcc32, v); }
Matrix16 floats(uint slot, uint n, uint stride) { return matrixLoad(MatrixAcc32 | 0x80u, vectors, 4 * (off(slot) + n), 4 * stride); }
Matrix16 halvesRaw(uint slot, uint n) { return matrixLoad(MatrixAcc16 | 0x80u, vectors, 2 * (off(slot) + n), 2 * C); }
Matrix16 weight(uint slot, uint tile) { return matrixLoad(MatrixA16, weights, 2 * off(slot) + tile * 512, 32); }
Matrix16 addAcc(Matrix16 a, Matrix16 b)
{
    Matrix16 r;
    [unroll] for (uint i = 0; i < 8; ++i) r.reg[i] = asuint(asfloat(a.reg[i]) + asfloat(b.reg[i]));
    return r;
}
struct Accs { Matrix16 of[WINDOWS][2]; };
struct Tiles { Matrix16 of[2][2]; };                // a 32 -> 32 matrix: [input channels / 16][output channels / 16]
Tiles tiles(uint slot)
{
    Tiles t;
    EACH(j) EACH(n) t.of[j][n] = weight(slot, 2 * j + n);
    return t;
}
struct Rows { Matrix16 of[WINDOWS][2]; };           // every window's 16 rows of 32 channels, as the products' operands
Rows rows(uint base)
{
    Rows b;
    EACH_WINDOW EACH(j) b.of[win][j] = matrixSharedLoad(MatrixB16 | 0x80u, X(win) + base + 8 * j, STRIDE);
    return b;
}
// acc[window][n] += t applied to the window's rows, input channels in order
void apply(inout Accs acc, Tiles t, Rows b)
{
    EACH(j) EACH(n) EACH_WINDOW acc.of[win][n] = matrixMultiplyAdd(t.of[j][n], b.of[win][j], acc.of[win][n]);
}
void fill(out Accs acc, Matrix16 v0, Matrix16 v1) { EACH_WINDOW { acc.of[win][0] = v0; acc.of[win][1] = v1; } }
void store(Accs acc, uint base)
{
    EACH_WINDOW EACH(n) matrixSharedStore(MatrixAcc16 | 0x80u, X(win) + base + 8 * n, STRIDE, toHalf(acc.of[win][n]));
}
// residual = half(residual + bias), the bias tiles as loaded (binary16)
void residualStep(inout Accs residual, Matrix16 b0, Matrix16 b1)
{
    b0 = toFloat(b0); b1 = toFloat(b1);
    EACH_WINDOW {
        residual.of[win][0] = toFloat(toHalf(addAcc(residual.of[win][0], b0)));
        residual.of[win][1] = toFloat(toHalf(addAcc(residual.of[win][1], b1)));
    }
}
void normalize(uint lane, uint gain)
{
    // Each token's sum in one lane, in channel order; the scaling over both lanes of the token.
    const uint token = lane & 15, upper = lane >> 4;
    uint g[C / 4], x[WINDOWS][C / 2];
    [unroll] for (uint e = 0; e < C / 4; ++e) g[e] = vectors.Load(2 * gain + 4 * (2 * e + upper));
    EACH_WINDOW [unroll] for (uint d = 0; d < C / 2; ++d) x[win][d] = matrixShared[X(win) + token * STRIDE + d];
    EACH_WINDOW {
        float sum = 0;
        [unroll] for (uint d = 0; d < C / 2; ++d) {
            const float2 v = unpk(x[win][d]);
            sum += dot(v, v);
        }
        const float r = d4rRne16(rsqrt(d4rRne16(d4rRne16(sum) + 0.0001220703125)));
        [unroll] for (uint e = 0; e < C / 4; ++e) {
            const uint d = 2 * e + upper;
            matrixShared[X(win) + token * STRIDE + d] = pk(unpk(upper ? x[win][2 * e + 1] : x[win][2 * e]) * (r * unpk(g[e])));
        }
    }
    ORDER;
}
void softmax(uint lane)
{
    const uint row = lane & 15, upper = lane >> 4;
    uint p[WINDOWS][4];
    EACH_WINDOW [unroll] for (uint k = 0; k < 4; ++k) p[win][k] = matrixShared[H(win) + row * SCORES + 2 * k + upper];
    EACH_WINDOW {
        [unroll] for (uint k = 0; k < 4; ++k) p[win][k] = expHalves(p[win][k]);
        float sum = 0;                              // the row's sum, in key order, in its lower lane
        [unroll] for (uint k = 0; k < 4; ++k) {
            const float2 a = unpk(p[win][k]), b = unpk(WaveReadLaneAt(p[win][k], lane ^ 16));
            sum += a.x + a.y;
            sum += b.x + b.y;
        }
        const float rc = WaveReadLaneAt(d4rRne16(1.0 / d4rRne16(sum)), row);
        [unroll] for (uint k = 0; k < 4; ++k) matrixShared[H(win) + row * SCORES + 2 * k + upper] = pk(unpk(p[win][k]) * rc);
    }
}
#if !FRONT
int mirror(int v, int n) { v = abs(v); return min(v, 2 * n - 2 - v); }
// the expansion of the group's 16 parent tokens: X = half(half(tokens * W + bias) + skip), all of the group's windows
void expand(uint lane, int2 origin, int w, int h)
{
    // Each wave expands two of a token's four pixels. The tokens pass through X before it is made: a plane a wave.
    const int2 parent = origin / 2, grid = int2(w / 2, h / 2);
    // a lane takes four neighbouring words of its token
    const uint row = lane & 15, part = 4 * (lane >> 4);
    const int2 tokenPos = parent + int2(row & 3, row >> 2);
    const uint4 token = inputs.Load4((((waveIndex * grid.y + mirror(tokenPos.y, grid.y)) * grid.x + mirror(tokenPos.x, grid.x)) * 8 + part) * 4);
    // two sets of tiles by turns: DXC makes a copied array an alias of its source, which the next request overwrites
    Matrix16 a[2][4][2], acc[2][2];
    uint4 skip[2];
#define REQUEST_PIXEL(q) { \
        [unroll] for (uint k = 0; k < 4; ++k) EACH(n) \
            a[(q) & 1][k][n] = matrixLoad(MatrixA16, weights, 2 * off(68) + (k * 8 + (2 * waveIndex + (q)) * 2 + n) * 512, 32); \
        EACH(n) acc[(q) & 1][n] = matrixLoad(MatrixAcc32 | 0x80u, vectors, 4 * (off(38) + (2 * waveIndex + (q)) * C + 16 * n), 16 * C); \
        const int2 pos = 2 * tokenPos + int2((q) & 1, waveIndex); \
        skip[(q) & 1] = skips.Load4(((mirror(pos.y, h) * w + mirror(pos.x, w)) * 8 + part) * 4); }
    REQUEST_PIXEL(0)
    [unroll] for (uint e = 0; e < 4; ++e) {
        const uint2 v = e4m3Unpack4(token[e]);
        const uint at = waveIndex * WORDS + row * STRIDE + 2 * (part + e);
        matrixShared[at] = v.x; matrixShared[at + 1] = v.y;
    }
    GroupMemoryBarrierWithGroupSync();
    Matrix16 b[4];
    [unroll] for (uint k = 0; k < 4; ++k) b[k] = matrixSharedLoad(MatrixB16 | 0x80u, (k >> 1) * WORDS + 8 * (k & 1), STRIDE);
    EACH(q) {
        if (q == 0) REQUEST_PIXEL(1)
        [unroll] for (uint k = 0; k < 4; ++k) EACH(n) acc[q][n] = matrixMultiplyAdd(a[q][k][n], b[k], acc[q][n]);
    }
    EACH(q) EACH(n) matrixSharedStore(MatrixAcc16 | 0x80u, H(q) + 8 * n, STRIDE, toHalf(acc[q][n]));
    ORDER;
    uint2 v[2][4];
    EACH(q) [unroll] for (uint e = 0; e < 4; ++e) {
        const uint at = H(q) + row * STRIDE + 2 * (part + e);
        v[q][e] = uint2(matrixShared[at], matrixShared[at + 1]);
    }
    GroupMemoryBarrierWithGroupSync();              // the other wave has read the tokens
    EACH(q) [unroll] for (uint e = 0; e < 4; ++e) {
        const uint tx = row & 3, ty = row >> 2;
        const uint2 s = e4m3Unpack4(skip[q][e]);
        // the pixel's window in the group and its row there
        const uint at = ((ty >> 1) * WINDOWS + (tx >> 1)) * WORDS + (((ty & 1) * 2 + waveIndex) * 4 + (tx & 1) * 2 + q) * STRIDE + 2 * (part + e);
        matrixShared[at] = packHalf2x16(unpackHalf2x16(v[q][e].x) + unpackHalf2x16(s.x));
        matrixShared[at + 1] = packHalf2x16(unpackHalf2x16(v[q][e].y) + unpackHalf2x16(s.y));
    }
    GroupMemoryBarrierWithGroupSync();
}
// dec0_l_head.comp for the lane's pixel of the wave's windows
void head(uint lane, int2 origin)
{
    const uint win = lane >> 4, row = lane & 15, at = X(win) + row * STRIDE;
    const int2 pixel = origin + int2(4 * win + (row & 3), 4 * waveIndex + (row >> 2));
    const HeadParams p = headParams[0];
    const float2 gate = unpk(matrixShared[at]), feat0 = unpk(matrixShared[at + 2]), feat1 = unpk(matrixShared[at + 4]), v12 = unpk(matrixShared[at + 6]);
    const float2 mix16 = unpk(matrixShared[at + 8]), v20 = unpk(matrixShared[at + 10]), v24 = unpk(matrixShared[at + 12]);
    if (any(pixel < 0) || pixel.x >= p.size.x || pixel.y >= p.size.y) return;
    gateOut[pixel] = unorm8Value(float4(sigmoidL(gate.x), sigmoidL(gate.y), sigmoidL(v12.x), 0.0));
    const float3 m = float3(v12.y, mix16.x, mix16.y), ex = exp2((m - max(max(m.x, m.y), m.z)) * 1.442695);
    mixOut[pixel] = unorm8Value(float4(ex * (1.0 / (ex.z + (ex.x + ex.y))), 0.0));
    const float a = p.sigma * sigmoidL(clamp(v20.x, -20.0, 20.0)), b = p.sigma * sigmoidL(clamp(v20.y, -20.0, 20.0));
    covOut[pixel] = float4(a * a, b * b, a * b * tanhL(v24.x * p.rho), 0.0);
    featOut[pixel] = snorm8Value(float4(tanhL(feat0.x), tanhL(feat0.y), tanhL(feat1.x), tanhL(feat1.y)));
}
#else
// the lane's pixel of the wave's windows, in the group's 8x8 block
uint2 blockPixel(uint lane) { return uint2(4 * (lane >> 4) + (lane & 3), 4 * waveIndex + ((lane & 15) >> 2)); }
void gather(uint lane, uint2 group)
{
    ep = p_buf.Load<Enc0Params>(0);
    const uint2 pixel = blockPixel(lane);
    uint fe[16];                                    // binary16 pairs on the FP8 grid (ENC0_PAIRS)
    // the block's upper half fuses its fourth history coordinate (enc0_l_features.comp)
    gatherFeatures(pixel.y * 8 + pixel.x, 8 * int2(group) - ep.shift, ep.expo == 0.0 ? 1.0 : ep.expo, ep.expoPrev == 0.0 ? 1.0 : ep.expoPrev, waveIndex == 0, fe);
    [unroll] for (uint d = 0; d < C / 2; ++d) matrixShared[X(lane >> 4) + (lane & 15) * STRIDE + d] = fe[d];
}
// the block's output as FP8 codes to the skip buffer, and the group's 16 parent tokens from the same
// values: each wave makes two of the four output tiles, one plane of the network's order, [2][h][w][32]
void merge(uint lane, int2 origin, int w, int h)
{
    Matrix16 a[2][2][2][2], acc[2];                 // two sets by turns (DXC aliases copied arrays): [set][pixel & 1][k][n]
#define REQUEST_PAIR(p) { [unroll] for (uint q = 0; q < 2; ++q) EACH(k) EACH(n) \
        a[(p) & 1][q][k][n] = matrixLoad(MatrixA16, weights, 2 * off(68) + ((2 * (p) + q) * 8 + k * 4 + 2 * waveIndex + n) * 512, 32); }
    REQUEST_PAIR(0)
    EACH(n) acc[n] = matrixLoad(MatrixAcc32 | 0x80u, vectors, 4 * (off(38) + 16 * (2 * waveIndex + n)), 4 * 64);
    const uint2 pixel = blockPixel(lane);
    const uint from = X(lane >> 4) + (lane & 15) * STRIDE;
    uint x[C / 2]; uint4 code[2];
    [unroll] for (uint d = 0; d < C / 2; ++d) x[d] = matrixShared[from + d];
    [unroll] for (uint e = 0; e < C / 4; ++e) code[e >> 2][e & 3] = e4m3Codes4(x[2 * e], x[2 * e + 1]);
    const int2 pos = origin + int2(pixel);
    if (all(pos >= 0) && pos.x < w && pos.y < h) EACH(n) skipOut.Store4((pos.y * w + pos.x) * 32 + 16 * n, code[n]);
    GroupMemoryBarrierWithGroupSync();              // both waves are done with their scratch halves
    // pixel q of parent token r to row r of scratch half q
    const uint to = ((pixel.y & 1) * 2 + (pixel.x & 1)) * WORDS + HALF_WORDS + ((pixel.y >> 1) * 4 + (pixel.x >> 1)) * STRIDE;
    [unroll] for (uint e = 0; e < C / 4; ++e) {
        const uint2 v = e4m3Unpack4(code[e >> 2][e & 3]);
        matrixShared[to + 2 * e] = v.x; matrixShared[to + 2 * e + 1] = v.y;
    }
    GroupMemoryBarrierWithGroupSync();
    Matrix16 b[4][2];
    [unroll] for (uint q = 0; q < 4; ++q) EACH(k) b[q][k] = matrixSharedLoad(MatrixB16 | 0x80u, q * WORDS + HALF_WORDS + 8 * k, STRIDE);
    EACH(p) {
        if (p == 0) REQUEST_PAIR(1)
        [unroll] for (uint q = 0; q < 2; ++q) EACH(k) EACH(n) acc[n] = matrixMultiplyAdd(a[p][q][k][n], b[2 * p + q][k], acc[n]);
    }
    EACH(n) matrixSharedStore(MatrixAcc16 | 0x80u, X(0) + 8 * n, STRIDE, toHalf(acc[n]));
    ORDER;
    const uint row = lane & 15, part = 4 * (lane >> 4);
    uint2 v[4]; uint4 words;
    [unroll] for (uint e = 0; e < 4; ++e) { const uint at = X(0) + row * STRIDE + 2 * (part + e); v[e] = uint2(matrixShared[at], matrixShared[at + 1]); }
    [unroll] for (uint e = 0; e < 4; ++e) words[e] = codesWord(e4m3Codes2Pi(v[e].x), e4m3Codes2Pi(v[e].y));
    const int2 token = origin / 2 + int2(row & 3, row >> 2), grid = int2(w / 2, h / 2);
    if (all(token >= 0) && token.x < grid.x && token.y < grid.y)
        tokensOut.Store4((((waveIndex * grid.y + token.y) * grid.x + token.x) * 8 + part) * 4, words);
}
#endif
[WaveSize(32)] [numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    const uint lane = WaveGetLaneIndex();
    const int w = asint(mParameter(0)), h = asint(mParameter(1));
    const int2 shift = int2(asint(mParameter(2)), asint(mParameter(3)));
    // Do not assume SV_GroupIndex / 32 equals the wave index (layer_k.hlsl)
    if (thread == 0) waveCounter = 0;
    GroupMemoryBarrierWithGroupSync();
    uint index = 0;
    if (WaveIsFirstLane()) InterlockedAdd(waveCounter, 1, index);
    waveIndex = WaveReadLaneFirst(index);
    const int2 origin = int2(group.xy) * 8 - shift;
#if FRONT
    gather(lane, group.xy);
    Tiles next = tiles(60);
    const Matrix16 embed0 = floats(39, 0, 32), embed1 = floats(39, 16, 32);
#else
    expand(lane, origin, w, h);
    Tiles next = tiles(4);
#endif
    const Matrix16 bo0 = halvesRaw(1, 0), bo1 = halvesRaw(1, 16);
    Accs acc, residual;
#if FRONT
    ORDER;
    {
        const Tiles t = next;
        next = tiles(62);
        const Matrix16 bias0 = floats(40, 0, 32), bias1 = floats(40, 16, 32);
        fill(acc, embed0, embed1);
        apply(acc, t, rows(0));
        store(acc, HALF_WORDS);
        ORDER;
        uint v[WINDOWS][8];
        EACH_WINDOW [unroll] for (uint e = 0; e < 8; ++e) v[win][e] = matrixShared[H(win) + ((lane + 32 * e) / 16) * STRIDE + (lane + 32 * e) % 16];
        EACH_WINDOW [unroll] for (uint e = 0; e < 8; ++e) matrixShared[H(win) + ((lane + 32 * e) / 16) * STRIDE + (lane + 32 * e) % 16] = reluE4m3(v[win][e]);
        ORDER;
        const Tiles t2 = next;
        next = tiles(4);
        fill(acc, bias0, bias1);
        apply(acc, t2, rows(HALF_WORDS));
    }
    EACH_WINDOW EACH(n) {
        const Matrix16 x = toHalf(acc.of[win][n]);
        matrixSharedStore(MatrixAcc16 | 0x80u, X(win) + 8 * n, STRIDE, x);
        residual.of[win][n] = toFloat(x);
    }
    ORDER;
#else
    EACH_WINDOW EACH(n) residual.of[win][n] = matrixSharedLoad(MatrixAcc16 | 0x80u, X(win) + 8 * n, STRIDE);
    EACH_WINDOW EACH(n) residual.of[win][n] = toFloat(residual.of[win][n]);
#endif
    residualStep(residual, bo0, bo1);
    normalize(lane, off(0));
    [loop] for (uint head = 0; head < COUNT(NH); ++head) {
        const Tiles q = next;
        const Tiles v = tiles(5 + 4 * head);
        const Matrix16 bias = matrixLoad(MatrixAcc32, vectors, 4 * off(36 + head), 64);
        const Rows x = rows(0);
        fill(acc, matrixFill(MatrixAcc32, 0), matrixFill(MatrixAcc32, 0));
        apply(acc, q, x);
        store(acc, HALF_WORDS);
        ORDER;
        const Tiles o = tiles(7 + 4 * head);
        {
            Matrix16 qa[WINDOWS][2];
            EACH_WINDOW EACH(k) qa[win][k] = matrixSharedLoad(MatrixA16, H(win) + 8 * k, STRIDE);
            const Rows qb = rows(HALF_WORDS);
            EACH_WINDOW {
                Matrix16 scores = bias;
                EACH(k) scores = matrixMultiplyAdd(qa[win][k], qb.of[win][k], scores);
                matrixSharedStore(MatrixAcc16, H(win), SCORES, toHalf(scores));
            }
        }
        ORDER;
        softmax(lane);
        ORDER;
        Matrix16 s[WINDOWS];
        EACH_WINDOW s[win] = matrixSharedLoad(MatrixB16 | 0x80u, H(win), SCORES);
        fill(acc, matrixFill(MatrixAcc32, 0), matrixFill(MatrixAcc32, 0));
        apply(acc, v, x);
        next = tiles(head == 0 ? 8 : 20);               // the next head's queries, or the first step of the MLP
        EACH_WINDOW EACH(n) acc.of[win][n] = matrixMultiplyAdd(matrixConvert(MatrixAcc32, MatrixA16, acc.of[win][n]), s[win], matrixFill(MatrixAcc32, 0));
        store(acc, HALF_WORDS);
        ORDER;
        apply(residual, o, rows(HALF_WORDS));
        ORDER;
    }
    const Matrix16 b20 = halvesRaw(3, 0), b21 = halvesRaw(3, 16);
    Matrix16 bias0 = floats(32, 0, 32), bias1 = floats(32, 16, 32);
    EACH_WINDOW EACH(n) {
        const Matrix16 r = toHalf(residual.of[win][n]);
        matrixSharedStore(MatrixAcc16 | 0x80u, X(win) + 8 * n, STRIDE, r);
        residual.of[win][n] = toFloat(r);
    }
    ORDER;
    residualStep(residual, b20, b21);
    normalize(lane, off(2));
    const Rows x = rows(0);
    [loop] for (uint chunk = 0; chunk < COUNT(C / 8); ++chunk) {
        const Tiles up = next, down = tiles(22 + 3 * chunk);
        fill(acc, bias0, bias1);
        const uint following = min(chunk + 1, C / 8 - 1);   // (the last chunk requests its own again)
        bias0 = floats(32 + following, 0, 32); bias1 = floats(32 + following, 16, 32);
        next = tiles(20 + 3 * following);
        apply(acc, up, x);
        EACH(k) {
            // binary16 before the GELU and, as the operand, after it; gfx11's binary16 accumulator holds element r in the
            // low half of register r (rne16_ags.hlsli)
            Matrix16 hidden[WINDOWS];
            EACH_WINDOW {
                hidden[win] = toHalf(acc.of[win][k]);
                [unroll] for (uint i = 0; i < 8; ++i) hidden[win].reg[i] = asuint(geluHalf(hidden[win].reg[i]));
                hidden[win] = matrixConvert(MatrixAcc32, MatrixB16, hidden[win]);
            }
            EACH(n) EACH_WINDOW residual.of[win][n] = matrixMultiplyAdd(down.of[k][n], hidden[win], residual.of[win][n]);
        }
    }
    store(residual, 0);
    ORDER;
#if FRONT
    merge(lane, origin, w, h);
#else
    head(lane, origin);
#endif
}
