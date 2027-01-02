// What preset K's fast layers in 64-lane waves share (layer_k_front.hlsl, layer_k_w64.hlsl, layer_k_back.hlsl): one wave for a window of 8 x 8
// tokens, where layer_k_t.hlsl and layer_k_stream.hlsl have four of 32 lanes. The values are theirs bit for bit: a product that sums in binary16
// rounds alike in waves of 32 and of 64 lanes, and everything between the products is written in the order in which the driver adds it there.
// So a wave asks for a tile of weights once for the whole window, not each of four waves for a quarter of it.
// A lane holds four rows, cb ... cb + 3, of a matrix's column col, in two words.
#define ROUNDED 1
#define D4R_ACCUMULATE_F16 1
#include "w64.hlsli"
#if K_CHAIN
#define COHERENT globallycoherent
struct LayerConstants { int4 shape; uint4 offsets[27]; uint4 flow[2]; };
#else
#define COHERENT
struct LayerConstants { int4 shape; uint4 offsets[27]; };
#endif
ConstantBuffer<LayerConstants> layerConstants : register(b0);
#define pW layerConstants.shape.x
#define pH layerConstants.shape.y
#define pSx layerConstants.shape.z
#define pSy layerConstants.shape.w
#define FLOW_FLAGS flowFlags
#define FLOW_WORD(i) layerConstants.flow[(i) / 4u][(i) % 4u]
#define FLOW_W pW
#define FLOW_H pH
#define FLOW_PIECES
// (layer_k_fast.hlsli has the reasons for these forms)
#define UNKNOWN_ZERO(group) uint(int((group).x) >> 16)
#define MAD24(mask, factor, shift, c) ((lane & (mask)) * ((uint(factor) << (shift)) & 0xffffffu) + (c))
int mirror(int v, int n) { v = abs(v); return min(v, 2 * n - 2 - v); }
#define KEEP(v) keep ^= (v).x ^ (v).y;

// c + a b, every sum rounded to binary16
uint2 mm(uint2 a, uint2 b, uint2 c)
{
    const Matrix16 r = matrixMultiplyAdd(m16(uint4(a, 0u, 0u)), m16(uint4(b, 0u, 0u)), m16(uint4(c, 0u, 0u)));
    return uint2(r.reg[0], r.reg[1]);
}
#define pair(w) halves(w)
uint word(half2 v) { return uint(asuint16(v.x)) | (uint(asuint16(v.y)) << 16); }
#define ADD(a, b) mad(a, opaqueOne, b)
// Twice the GELU, as layer_k_fast.hlsli has it: x + |x| m (2 a - 2 b m), m = min(|x|, 2). (The halves one by one: in a wave of 64 lanes that
// takes no longer than the operations on pairs, and those have no |x| of their own)
uint2 gelu2(uint2 x)
{
    uint2 r;
    FOR(j, 2)
    {
        const float16_t2 X = pair(x[j]), A = abs(X), M = min(A, float16_t(2.0));
        r[j] = word(mad(A, M * mad(M, float16_t(-0.1621621549129486), float16_t(0.8243243098258972)), X));
    }
    return r;
}
// The sum over a matrix column of a lane's two parts, in binary16. Of a column's half the lanes 0 ... 31 hold the words 0 and 1, the others 2 and
// 3, and the driver adds them as ((0 + 1) + 2) + 3 in those layers; then the two halves
float16_t columnTotal(float2 v)
{
    const float ahead = WaveReadLaneAt(v.x + v.y, WaveGetLaneIndex() ^ 32u), all = ADD(ADD(ahead, v.x), v.y);
    const float back = WaveReadLaneAt(all, WaveGetLaneIndex() ^ 32u);
    float s = select(lane < 32u, back, all);
    s += WaveReadLaneAt(s, WaveGetLaneIndex() ^ 16u);
    return float16_t(s);
}
