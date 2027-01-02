// Preset K's input stage and the first layer of its fast set in one (RDNA 4): a 64-lane wave for a window of 8 x 8 tokens. front_k64.hlsli has the
// input stage's formulas, layer_k_t.hlsl (K_LEAN, enc0) the layer's. The values are theirs bit for bit: a product that sums in binary16
// rounds alike in waves of 32 and of 64 lanes, and everything between the products is written in the order in which the driver adds it there.
// The window's tokens are four matrices of sixteen columns (mt), its 32 channels two of sixteen rows (n). A lane holds four rows of a column.
#define ROUNDED 1
#define D4R_ACCUMULATE_F16 1
#include "w64.hlsli"
#define NH 2
#define NT 2u
#define S4 66u                          // shared memory of a 2 x 2 group of tokens for the merge, in words (two more keep its columns on banks of their own)
#define SV 34u                          // and of a channel of the window's tokens
struct LayerConstants { int4 shape; uint4 offsets[27]; uint4 flow[2]; };
ConstantBuffer<LayerConstants> layerConstants : register(b0);
#define pW layerConstants.shape.x
#define pH layerConstants.shape.y
#define pSx layerConstants.shape.z
#define pSy layerConstants.shape.w
ByteAddressBuffer wb : register(t12);
globallycoherent RWByteAddressBuffer out0 : register(u9);
globallycoherent RWByteAddressBuffer out1 : register(u10);
globallycoherent RWByteAddressBuffer flowFlags : register(u11);
#define FLOW_FLAGS flowFlags
#define FLOW_WORD(i) layerConstants.flow[(i) / 4u][(i) % 4u]
#define FLOW_W pW
#define FLOW_H pH
#include "flow.hlsli"
// (layer_k_fast.hlsli)
#define MAD24(mask, factor, shift, c) ((lane & (mask)) * ((uint(factor) << (shift)) & 0xffffffu) + (c))
int mirror(int v, int n) { v = abs(v); return min(v, 2 * n - 2 - v); }
#define NATURAL 1
#define SLOT(i) (i)
#define SM_LEAST (32 * SV)
#include "front_k64.hlsli"

// a byte address of the package's tensor i
#define AT(i) (2u * layerConstants.offsets[(i) / 4u][(i) % 4u])
static uint own32, own64, ownRow;       // the lane's place in a matrix of 32 and of 64 numbers a row, in a vector: bytes
#define W32(at) wb.Load2(own32 + (at))
#define W64(at) wb.Load2(own64 + (at))
#define VEC(at) wb.Load2(ownRow + (at))
// c + a b, every sum rounded to binary16
uint2 mm(uint2 a, uint2 b, uint2 c)
{
    const Matrix16 r = matrixMultiplyAdd(m16(uint4(a, 0u, 0u)), m16(uint4(b, 0u, 0u)), m16(uint4(c, 0u, 0u)));
    return uint2(r.reg[0], r.reg[1]);
}
#define pair(w) halves(w)
uint word(half2 v) { return uint(asuint16(v.x)) | (uint(asuint16(v.y)) << 16); }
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
// a matrix's numbers one by one into shared memory, rows beside each other (the transposed order)
void sharedStore(uint at, uint stride, uint2 v)
{
    const uint address = amdOp(0x2e, 0, 0, at, stride);
    uint hook;
    InterlockedAdd(SM[address], 0, hook);
    matrixIn(0x2e, 1, 0, m16(uint4(v, 0u, 0u)));
    amdOp(0x2e, 2, MatrixAcc16, hook, 0);
}
#define KEEP(v) keep ^= (v).x ^ (v).y;
#define HOLD4(w) HOLD(FOR(hh, 4) { KEEP(w[hh]) })

[WaveSize(64)] [numthreads(64, 1, 1)]
void d4r_entry(uint index : SV_GroupIndex, uint3 group : SV_GroupID)
{
    lanes(group.xy);
    own32 = 64u * col + 2u * cb; own64 = 128u * col + 2u * cb; ownRow = 2u * cb;
    const int X0 = 8 * int(group.x) - pSx, Y0 = 8 * int(group.y) - pSy;
    const bool whole = X0 >= 0 && Y0 >= 0 && X0 + 8 <= pW && Y0 + 8 <= pH;      // the window lies in the picture (the same on every lane)
    const uint none = uint(int(group.x) >> 16);                                 // (0, of which the driver knows no bit)
    p = p_buf.Load<Params>(0);
    uint2 f[4];
    front(X0, Y0, whole, f);

    // ------------------------------------------------------------ the embedding (no HOLD on its weights: behind them the wave's priority falls)
    uint2 x[4][2], acc[4][2], v[2][4], o[2][4];
    uint2 e[2], eb[2], bo[2], t[2][4];          // t: the head's table by turns, a slice of tokens (k) at a time
#define TABLE(j, h, k) FOR(tj, 4) t[j][tj] = W64(AT(7u + 5u * (h)) + 2048u * tj + 32u * (k));
    FOR(n0, NT) { e[n0] = W32(AT(106u) + 32u * n0); eb[n0] = VEC(AT(107u) + 32u * n0); bo[n0] = VEC(AT(1u) + 32u * n0); }
    FOR(m0, 4) FOR(n1, NT)
    {
        const uint2 r = mm(e[n1], f[m0], eb[n1]);
        FOR(i, 2) x[m0][n1][i] = word(max(pair(r[i]), float16_t(0.0))) ^ none;      // (as it is the driver keeps the halves apart, each in a register)
    }
    // ------------------------------------------------------------ the norm
    FOR(m1, 4)
    {
        float sq[2] = { 0.0, 0.0 };
        FOR(n, NT) FOR(i, 2) { const float16_t2 w = pair(x[m1][n][i]); sq[i] = dot2add(w, w, sq[i]); }
        // (of a column's half the lanes 0 ... 31 hold the words 0 and 1, the others 2 and 3: ((0 + 1) + 2) + 3)
        const float ahead = WaveReadLaneAt(sq[0] + sq[1], WaveGetLaneIndex() ^ 32u), all = ADD(ADD(ahead, sq[0]), sq[1]);
        const float back = WaveReadLaneAt(all, WaveGetLaneIndex() ^ 32u);
        float s = select(lane < 32u, back, all);
        s += WaveReadLaneAt(s, WaveGetLaneIndex() ^ 16u);
        const float16_t r = float16_t(rsqrt(float(float16_t(s))));
        const uint factor = word(float16_t2(r, r));
        FOR(n2, NT) sharedStore(8u * m1 + 16u * SV * n2, SV, mul16(x[m1][n2], uint2(factor, factor)));
    }
    TABLE(0, 0u, 0u)
    TABLE(1, 0u, 1u)
    HOLD(FOR(h0, 2) { FOR(h1, 4) { KEEP(t[h0][h1]) } })
    WAVE_SYNC
    const uint atV = SV * col + cb / 2u;
    FOR(n3, NT) FOR(k0, 4) { const uint at = atV + 16u * SV * n3 + 8u * k0; v[n3][k0] = uint2(SM[at], SM[at + 1u]); }
    FOR(m2, 4) FOR(n4, NT) acc[m2][n4] = bo[n4];

    // ------------------------------------------------------------ the attention: its weights are the tokens' places alone
    uint2 w4[4], a4[4], b2[2], g2[2];           // (the next matrices and vectors)
#define PROJECTION(h) FOR(tp, 4) w4[tp] = W32(AT(8u + 5u * (h)) + 1024u * (tp >> 1) + 32u * (tp & 1u));
#define MLP_IN(c) { FOR(ti, 4) a4[ti] = W32(AT(44u + 3u * (c)) + 1024u * (ti >> 1) + 32u * (ti & 1u)); FOR(tb, 2) b2[tb] = VEC(AT(45u + 3u * (c)) + 32u * tb); }
#define MLP_OUT(c) FOR(to4, 4) w4[to4] = W32(AT(46u + 3u * (c)) + 1024u * (to4 >> 1) + 32u * (to4 & 1u));
#define ATTEND(j, k) FOR(mk, 4) FOR(nk, NT) o[nk][mk] = mm(v[nk][k], t[j][mk], (k) == 0u ? uint2(0u, 0u) : o[nk][mk]);
#define PROJECT FOR(np, NT) FOR(sp, 2) FOR(mp, 4) acc[mp][np] = mm(w4[2u * sp + np], o[sp][mp], acc[mp][np]);
    ATTEND(0, 0u)
    TABLE(0, 0u, 2u)
    HOLD4(t[0])
    ATTEND(1, 1u)
    TABLE(1, 0u, 3u)
    HOLD4(t[1])
    ATTEND(0, 2u)
    PROJECTION(0u)
    TABLE(0, 1u, 0u)
    HOLD(FOR(hh, 4) { KEEP(w4[hh]) KEEP(t[0][hh]) })
    ATTEND(1, 3u)
    TABLE(1, 1u, 1u)
    HOLD4(t[1])
    PROJECT
    ATTEND(0, 0u)
    TABLE(0, 1u, 2u)
    HOLD4(t[0])
    ATTEND(1, 1u)
    TABLE(1, 1u, 3u)
    PROJECTION(1u)
    HOLD(FOR(hh, 4) { KEEP(w4[hh]) KEEP(t[1][hh]) })
    ATTEND(0, 2u)
    ATTEND(1, 3u)
    FOR(n5, NT) g2[n5] = VEC(AT(3u) + 32u * n5);
    MLP_IN(0u)
    HOLD(FOR(hh, 4) { KEEP(a4[hh]) } FOR(hi, 2) { KEEP(b2[hi]) KEEP(g2[hi]) })
    PROJECT

    // ------------------------------------------------------------ the residual stream and the MLP, 32 hidden channels at a time
    FOR(m3, 4) FOR(n6, NT) { x[m3][n6] = add16(acc[m3][n6], x[m3][n6]); acc[m3][n6] = add16(x[m3][n6], g2[n6]); }
    [unroll] for (uint c = 0u; c < 4u; ++c)
    {
        MLP_OUT(c)
        HOLD4(w4)
        FOR(mh, 4) FOR(j, 2) { o[j][mh] = b2[j]; FOR(k, NT) o[j][mh] = mm(a4[2u * k + j], x[mh][k], o[j][mh]); }
        if (c < 3u) { MLP_IN(c + 1u) HOLD(FOR(hh, 4) { KEEP(a4[hh]) } FOR(hi, 2) { KEEP(b2[hi]) }) }
        FOR(mg, 4) FOR(jg, 2) o[jg][mg] = gelu2(o[jg][mg]);
        PROJECT
    }

    // ------------------------------------------------------------ the outputs: the tokens for the skip, and four of them merged into one
    const uint to = MAD24(8u, pW, 3u, (lane & 7u) * 64u + 2u * cb);             // (64 bytes a token)
    const uint atG = ((col >> 1) & 3u) * S4 + ((col >> 3) * 2u + (col & 1u)) * 16u + cb / 2u;
    FOR(m4_, 4)
    {
        const int ty = Y0 + 2 * int(m4_) + int(col >> 3), tx = X0 + int(col & 7u);
        [branch] if (whole)
        {
            const uint at = to + 64u * uint((Y0 + 2 * int(m4_)) * pW + X0);
            FOR(n, NT) out1.Store2(at + 32u * n, acc[m4_][n]);
        }
        else
        {
            uint2 q[2];
            FOR(n, NT) q[n] = uint2(pinned(acc[m4_][n].x), pinned(acc[m4_][n].y));
            const uint at = 64u * uint(ty * pW + tx) + 2u * cb;
            if (ty >= 0 && ty < pH && tx >= 0 && tx < pW) FOR(n7, NT) out1.Store2(at + 32u * n7, q[n7]);
        }
        FOR(n8, NT) { const uint at = atG + 4u * S4 * m4_ + 8u * n8; SM[at] = acc[m4_][n8].x; SM[at + 1u] = acc[m4_][n8].y; }
    }
    WAVE_SYNC
    uint2 y[4];
    FOR(u0, 4) y[u0] = VEC(AT(105u) + 32u * u0);
    const uint atM = S4 * col + cb / 2u;
#define MERGE(k) FOR(uw, 4) a4[uw] = W64(AT(104u) + 2048u * (k) + 32u * uw);
    MERGE(0u)
    [unroll] for (uint kt = 0u; kt < 8u; ++kt)
    {
        const uint2 b = uint2(SM[atM + 8u * kt], SM[atM + 8u * kt + 1u]);
        const uint2 w[4] = { a4[0], a4[1], a4[2], a4[3] };
        if (kt < 7u) MERGE(kt + 1u)
        HOLD4(a4)
        FOR(u, 4) y[u] = mm(w[u], b, y[u]);
    }
    const int W2 = pW >> 1, H2 = pH >> 1, X2 = X0 >> 1, Y2 = Y0 >> 1;           // (sizes and shifts are even)
    [branch] if (whole)
    {
        const uint at = MAD24(12u, W2, 5u, (lane & 3u) * 128u + 2u * cb) + 128u * uint(Y2 * W2 + X2);
        FOR(u, 4) out0.Store2(at + 32u * u, y[u]);
    }
    else
    {
        uint2 q[4];
        FOR(u, 4) q[u] = uint2(pinned(y[u].x), pinned(y[u].y));
        const int ty = Y2 + int(col >> 2), tx = X2 + int(col & 3u);
        const uint at = 128u * uint(ty * W2 + tx) + 2u * cb;
        if (ty >= 0 && ty < H2 && tx >= 0 && tx < W2) FOR(u1, 4) out0.Store2(at + 32u * u1, q[u1]);
    }
    flowSignal(index, group.xy);
}
