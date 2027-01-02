// Preset K's three deep layers (enc4, dec5, dec4) in two or three dispatches each, for RDNA 4 on D3D12: the products, sums and
// roundings of layer.comp. With so few windows one group a window leaves most of the GPU idle: a group stays on one compute unit. PHASE
//   0: dec4: the patch expansion and the skip, a group for each quarter of the merged tokens' 2x2 tokens, EW waves with some channels each
//   1: the attention, a group for each head: four waves of 16 tokens
//   2: the attention's projection, the residual stream and the MLP, a group for 16 tokens: its TW waves share the channels and the
//      MLP's branches out, and hand each other the tokens and the activations through shared memory
//   3: enc4: the patch merge, MW waves a group, each with 16 merged tokens and 16 of their channels
// The weights lie in tiles of 512 bytes in the order in which each wave uses them (compile_k.py stream_weights), and pass through a queue.
// AMD's compiler moves a load down to its use, but not past a point where paths join: HERE is a branch that is never taken, which
// the driver cannot know, and what was asked for before it stays before it. (Loads inside of a branch that is always taken are no
// way to hold them: where the paths join their values are copied, and the wave waits for every one of them.)
#include "dialect_hlsl.h"
#define HERE [branch] if (pW == 0) { DeviceMemoryBarrier(); }
// K_CHAIN: no barriers around and between these dispatches: a group waits for the flags of those that wrote what it reads (flow.hlsli)
#if K_CHAIN
#define K_COHERENT globallycoherent
#define WAIT(what) what;
struct LayerConstants { int4 shape; uint4 offsets[27]; uint4 flow[3]; };
#else
#define K_COHERENT
#define WAIT(what)
struct LayerConstants { int4 shape; uint4 offsets[27]; };
#endif
ConstantBuffer<LayerConstants> layerConstants : register(b0);
#define pW layerConstants.shape.x
#define pH layerConstants.shape.y
#define pSx layerConstants.shape.z
#define pSy layerConstants.shape.w
RWByteAddressBuffer wb : register(u1);          // the weights (never written)
K_COHERENT RWByteAddressBuffer inb : register(u2);
K_COHERENT RWByteAddressBuffer skb : register(u3);
K_COHERENT RWByteAddressBuffer out0 : register(u4);
K_COHERENT RWByteAddressBuffer out1 : register(u5);
K_COHERENT RWByteAddressBuffer scratch : register(u6);     // a window: the heads' results, 1 KB for 16 tokens; dec4: then its tokens

static const uint UC = uint(C), NT = uint(C) / 16u, BRANCHES = uint(C) / 8u;
#define AT_X0 (4096u * NH)
#define WINDOW_BYTES (AT_X0 + (KIND == 2 ? 128u * UC : 0u))
#ifndef EW
#define EW 2
#endif
#ifndef TW                  // (divides C / 16)
#define TW (C == 160 ? 10 : 4)
#endif
#ifndef MW
#define MW 2
#endif
// the groups of a window in each dispatch, and the first of their flags
#define GROUPS_E (KIND == 2 ? 4u : 0u)
#define GROUPS_A uint(NH)
#define GROUPS_T 4u
#define GROUPS_M (uint(MERGE_N) / 16u / uint(MW))
#define FLAGS_A GROUPS_E
#define FLAGS_T (FLAGS_A + GROUPS_A)
#define FLAGS_M (FLAGS_T + GROUPS_T)
#if PHASE == 0
#define GROUP_WAVES EW
#define PARTS GROUPS_E
#elif PHASE == 1
#define GROUP_WAVES 4
#define PARTS GROUPS_A
#elif PHASE == 2
#define GROUP_WAVES TW
#define PARTS GROUPS_T
#else
#define GROUP_WAVES MW
#define PARTS GROUPS_M
#endif

#if K_CHAIN
globallycoherent RWByteAddressBuffer flowFlags : register(u7);
#define FLOW_FLAGS flowFlags
#define FLOW_WORD(i) layerConstants.flow[(i) / 4u][(i) % 4u]
#define FLOW_W pW
#define FLOW_H pH
#define FLOW_PARTS FLOW_WORD(8)
#define FLOW_PIECES
#include "flow.hlsli"
#else
#define flowFrom uint2(0u, 0u)
#endif
#if PHASE == 1
#define SQ 36           // rows of the keys' and of the values' matrices in shared memory
#define SV 68
#define VSH_OFF (64u * uint(SQ))
#define D4R_WMMA_SHARED_WORDS ((64 * SQ + 32 * SV) / 2)
#endif
#include "ags_wmma.hlsli"
#include "layer_k_fast.hlsli"

typedef Matrix16 Mat;       // a lane's part of sixteen numbers of 16 rows: four words, row lane & 15, numbers 8 (lane >> 4) ...
#define m4 words4
uint neighbour(uint v) { return subgroupShuffleXor(v, 16u); }       // the lane with the row's other eight numbers
static float one;           // 1, which the driver cannot know
// the residual stream's sums, cut toward zero
Mat cutSum(Mat a, Mat b)
{
    Mat r = a;
    [unroll] for (uint i = 0; i < 4; ++i) {
        const float16_t2 x = halves(a.reg[i]), y = halves(b.reg[i]);
        r.reg[i] = bits(float16_t2(mad(float(x.x), one, float(y.x)), mad(float(x.y), one, float(y.y))));
    }
    return r;
}
Mat gelu(Mat m)
{
    [unroll] for (uint i = 0; i < 4; ++i) {
        const float16_t2 x = halves(m.reg[i]), c = clamp(x, float16_t(-2.0), float16_t(2.0));
        const float16_t2 u = mad(abs(c), float16_t(-0.08108107745647430), float16_t(0.4121621549129486)), y = mad(c, u, float16_t(0.5));
        m.reg[i] = bits(x * y);
    }
    return m;
}

// The sums over a row's numbers. Their order decides the last bits: it is that of layer.comp's as AMD's compiler has it, one step a product
// with an unknown 1, for it would put plain sums in an order of its own. A row's numbers lie in two lanes, and each of them adds up one half
// of the tiles: [own] its words of them, [give] its words of the other half's, which its neighbour asks it for.
//   dec4: four sums, of every fourth number. enc4 and dec5: one sum of the lane's own numbers and then the neighbour's
#define ADD(s, v) s = mad(v, one, s)
#define SQUARE(s, v) s = mad(v, v, s)
#define ONE_OF(w, h) float(halves(w).h)
float rowSum(uint own[2 * 4], uint give[2 * 4], uint hf)        // the softmax: two tiles a half
{
    uint other[8];
    [unroll] for (uint i = 0u; i < 8u; ++i) other[i] = neighbour(give[i]);
#if KIND == 2
    uint low[8], high[8];       // numbers 0 ... 7 and 8 ... 15 of a tile
    const bool first = hf == 0u;
    [unroll] for (uint j = 0u; j < 8u; ++j) { low[j] = first ? own[j] : other[j]; high[j] = first ? other[j] : own[j]; }
#define FOUR_MORE(s, t, w, h) ADD(s, ONE_OF(low[t + w], h)); ADD(s, ONE_OF(low[t + w + 2u], h)); ADD(s, ONE_OF(high[t + w], h)); ADD(s, ONE_OF(high[t + w + 2u], h));
    float sx = 0.0, sy = 0.0, sz = 0.0, sw = 0.0;
    [unroll] for (uint t = 0u; t < 8u; t += 4u) { FOUR_MORE(sx, t, 0u, x) FOUR_MORE(sy, t, 0u, y) FOUR_MORE(sz, t, 1u, x) FOUR_MORE(sw, t, 1u, y) }
    return mad(sw, one, mad(sz, one, mad(sy, one, sx)));
#else
    float s = float(halves(own[0]).x);
    [unroll] for (uint n = 1u; n < 16u; ++n) ADD(s, float((n & 1u) == 0u ? halves(own[n >> 1]).x : halves(own[n >> 1]).y));
    [unroll] for (uint m = 0u; m < 16u; ++m) ADD(s, float((m & 1u) == 0u ? halves(other[m >> 1]).x : halves(other[m >> 1]).y));
    return s;
#endif
}
float squareSum(uint own[4 * (C / 32)], uint give[4 * (C / 32)], uint hf)      // the norm: half of the token's tiles
{
    static const uint N = 2u * (uint(C) / 16u);
    uint other[4 * (C / 32)];
    [unroll] for (uint i = 0u; i < N; ++i) other[i] = neighbour(give[i]);
    // (the driver joins two squares one after the other into an instruction that rounds otherwise: the second one with its sign turned round)
#if KIND == 2
    uint low[4 * (C / 32)], high[4 * (C / 32)];
    const bool first = hf == 0u;
    [unroll] for (uint j = 0u; j < N; ++j) { low[j] = first ? own[j] : other[j]; high[j] = first ? other[j] : own[j]; }
#define TWO_SQUARES(s, a, b, h) SQUARE(s, ONE_OF(a, h)); s = -mad(-ONE_OF(b, h), ONE_OF(b, h), -s);
    float sx = 0.0, sy = 0.0, sz = 0.0, sw = 0.0;
    [unroll] for (uint t = 0u; t < N; t += 4u) {
        TWO_SQUARES(sx, low[t], low[t + 2u], x) TWO_SQUARES(sx, high[t], high[t + 2u], x)
        TWO_SQUARES(sy, low[t], low[t + 2u], y) TWO_SQUARES(sy, high[t], high[t + 2u], y)
        TWO_SQUARES(sz, low[t + 1u], low[t + 3u], x) TWO_SQUARES(sz, high[t + 1u], high[t + 3u], x)
        TWO_SQUARES(sw, low[t + 1u], low[t + 3u], y) TWO_SQUARES(sw, high[t + 1u], high[t + 3u], y)
    }
    return mad(sw, one, mad(sz, one, mad(sy, one, sx)));
#else
    float s = 0.0;
    [unroll] for (uint t = 0u; t < NT / 2u; ++t) {
        // (the lane's own: two squares an instruction, v_dot2_f32_f16)
        const float16_t2 a = halves(own[4u * t]), b = halves(own[4u * t + 1u]), c = halves(own[4u * t + 2u]), d = halves(own[4u * t + 3u]);
        const float16_t2 p0 = float16_t2(a.x, c.x), p1 = float16_t2(b.x, d.x), p2 = float16_t2(a.y, c.y), p3 = float16_t2(b.y, d.y);
        s = dot2add(p0, p0, s); s = dot2add(p1, p1, s); s = dot2add(p2, p2, s); s = dot2add(p3, p3, s);
    }
    [unroll] for (uint i2 = 0u; i2 < N; ++i2) {
        const float x = ONE_OF(other[i2], x), y = ONE_OF(other[i2], y);
        SQUARE(s, x); s = -mad(-y, y, -s);
    }
    return s;
#endif
}
float ofBothHalves(float s) { s += subgroupShuffleXor(s, 16u); return float(float16_t(s)); }

#define TILE(at) m4(wb.Load4(at))
#define MMA(a, b, acc) matrixMultiplyAdd(a, b, acc)
#define SYNC GroupMemoryBarrierWithGroupSync();
#if PHASE == 2
groupshared uint SM[(C / 16 + C / 4) * 128];        // the tokens' tiles, then the activations'
#define SM_AT(tile) (128u * (tile) + smLane)
#endif

[WaveSize(32)] [numthreads(32 * GROUP_WAVES, 1, 1)]
void d4r_entry(uint index : SV_GroupIndex, uint3 id : SV_GroupID)
{
#if K_CHAIN     // (a window's groups follow one another, so that the next dispatch's first windows soon have what they wait for)
    const uint3 group = uint3(uint2(id.x / PARTS, id.y) + flowFrom, id.x % PARTS);
#else
    const uint3 group = id;
#endif
    const uint none = UNKNOWN_ZERO(id);         // (the driver knows upper bits of group.x)
    const uint wave = WaveReadLaneFirst(index >> 5), lane = index & 31u, row = lane & 15u, hf = lane >> 4;
    one = asfloat(0x3F800000u + none);
    const uint laneHalf = hf * 16u + none, laneTile = row * 32u + laneHalf;
    const uint nWx = uint(pW + pSx + 7) / 8u, window = group.y * nWx + group.x;
    const int X0 = 8 * int(group.x) - pSx, Y0 = 8 * int(group.y) - pSy;

#if PHASE == 0
    // ------------------------------------------------------------ the patch expansion
#define NE (NT / EW)
#ifndef QE
#define QE 5                // steps of loads in flight
#endif
    const uint q = group.z, n0 = wave * NE, steps = uint(XC) / 16u;
    const uint mine = laneTile + S_EXPAND + 512u * steps * NE * (EW * q + wave);
    const int W2 = pW >> 1, H2 = pH >> 1;        // (sizes and shifts are even)
    const uint low = uint(mirror((Y0 >> 1) + int(row >> 2), H2) * W2 + mirror((X0 >> 1) + int(row & 3u), W2)) * (uint(XC) * 2u) + laneHalf;
    const uint tok = ((row >> 2) * 2u + (q >> 1)) * 8u + (row & 3u) * 2u + (q & 1u);
    const uint at = uint(mirror(Y0 + int(tok >> 3), pH) * pW + mirror(X0 + int(tok & 7u), pW)) * (UC * 2u) + laneHalf + 32u * n0;
    Mat e[NE], skip[NE], b[QE], w[QE][NE];
#define ASK_TOKENS(k) b[(k) % QE] = m4(inb.Load4(low + 32u * (k)));
#define ASK_WEIGHTS(k) { [unroll] for (uint n = 0u; n < NE; ++n) w[(k) % QE][n] = TILE(mine + 512u * (NE * (k) + n)); }
    [unroll] for (uint n1 = 0u; n1 < NE; ++n1) e[n1] = TILE(laneHalf + S_EXPAND_B + q * (UC * 2u) + 32u * (n0 + n1));
#if K_CHAIN
    [unroll] for (uint k0 = 0u; k0 < QE; ++k0) ASK_WEIGHTS(k0)
    HERE
    flowWait(index, X0, Y0);
    [unroll] for (uint n3 = 0u; n3 < NE; ++n3) skip[n3] = m4(skb.Load4(at + 32u * n3));
    [unroll] for (uint k1 = 0u; k1 < QE; ++k1) ASK_TOKENS(k1)
#else
    [unroll] for (uint n3 = 0u; n3 < NE; ++n3) skip[n3] = m4(skb.Load4(at + 32u * n3));
    [unroll] for (uint k0 = 0u; k0 < QE; ++k0) { ASK_TOKENS(k0) ASK_WEIGHTS(k0) }
#endif
    HERE
    [unroll] for (uint k = 0u; k < steps; ++k) {
        [unroll] for (uint n = 0u; n < NE; ++n) e[n] = MMA(w[k % QE][n], b[k % QE], e[n]);
        if (k + QE < steps) { ASK_TOKENS(k + QE) ASK_WEIGHTS(k + QE) HERE }
    }
    const uint to = WINDOW_BYTES * window + AT_X0 + tok * (UC * 2u) + laneHalf + 32u * n0;
    [unroll] for (uint n2 = 0u; n2 < NE; ++n2) scratch.Store4(to + 32u * n2, words(add16(e[n2], skip[n2])));
    WAIT(flowSignalPart(index, window, q))

#elif PHASE == 1
    // ------------------------------------------------------------ the attention of head group.z
#ifndef QA
#define QA 5                // steps of loads in flight (six tiles each)
#endif
    const uint tok = 16u * wave + row, head = group.z;
    const uint blocks = laneTile + S_MAIN + 3072u * NT * head;
    Mat x[C / 16], w[QA][6], st[4];
#define ASK(k) { [unroll] for (uint i = 0u; i < 6u; ++i) w[(k) % QA][i] = TILE(blocks + 3072u * (k) + 512u * i); }
#define ASK_FIRST { [unroll] for (uint k0 = 0u; k0 < QA; ++k0) ASK(k0) [unroll] for (uint t0 = 0u; t0 < 4u; ++t0) st[t0] = TILE(laneTile + S_TABLE + 8192u * head + 2048u * wave + 512u * t0); HERE }
#if K_CHAIN
    ASK_FIRST
#endif
#if KIND == 2
    WAIT(flowWaitParts(index, window, 0u, GROUPS_E))
    const uint at = WINDOW_BYTES * window + AT_X0 + tok * (UC * 2u) + laneHalf;
    [unroll] for (uint n0 = 0u; n0 < NT; ++n0) x[n0] = m4(scratch.Load4(at + 32u * n0));
#else
    WAIT(flowWait(index, X0, Y0))
    const uint at = uint(mirror(Y0 + int(tok >> 3), pH) * pW + mirror(X0 + int(tok & 7u), pW)) * (UC * 2u) + laneHalf;
    [unroll] for (uint n0 = 0u; n0 < NT; ++n0) x[n0] = m4(inb.Load4(at + 32u * n0));
#endif
#if !K_CHAIN
    ASK_FIRST
#endif
    {
        uint own[4 * (C / 32)], give[4 * (C / 32)];
        [unroll] for (uint i = 0u; i < 2u * NT; ++i) {
            const uint a = x[i / 4u].reg[i % 4u], b = x[NT / 2u + i / 4u].reg[i % 4u];
            own[i] = hf == 0u ? a : b; give[i] = hf == 0u ? b : a;
        }
        const float16_t r = float16_t(rsqrt(ofBothHalves(squareSum(own, give, hf))));
        const Mat factor = filled(bits(float16_t2(r, r)));
        [unroll] for (uint n = 0u; n < NT; ++n) x[n] = mul16(x[n], factor);
    }
    Mat p[6]; { const Mat zero = matrixFill(MatrixAcc16, 0u); [unroll] for (uint i = 0u; i < 6u; ++i) p[i] = zero; }       // Q, K, V
    [unroll] for (uint k = 0u; k < NT; ++k) {
        [unroll] for (uint i = 0u; i < 6u; ++i) p[i] = MMA(w[k % QA][i], x[k], p[i]);
        if (k + QA < NT) { ASK(k + QA) HERE }
    }
    matrixSharedStore(MatrixAcc16 | 0x80u, wave * (8u * uint(SQ)), uint(SQ) >> 1u, p[2]);
    matrixSharedStore(MatrixAcc16 | 0x80u, wave * (8u * uint(SQ)) + 8u, uint(SQ) >> 1u, p[3]);
    matrixSharedStore(MatrixAcc16, wave * 8u + VSH_OFF / 2u, uint(SV) >> 1u, p[4]);
    matrixSharedStore(MatrixAcc16, wave * 8u + VSH_OFF / 2u + 8u * uint(SV), uint(SV) >> 1u, p[5]);
    SYNC
    Mat key[2][4], value[4][2];
    [unroll] for (uint i1 = 0u; i1 < 2u; ++i1) [unroll] for (uint t = 0u; t < 4u; ++t) {
        key[i1][t] = matrixSharedLoad(MatrixA16, (t * 16u * SQ + i1 * 16u) >> 1u, uint(SQ) >> 1u);
        value[t][i1] = matrixSharedLoad(MatrixA16, (VSH_OFF + i1 * 16u * SV + t * 16u) >> 1u, uint(SV) >> 1u);
    }
    [unroll] for (uint i2 = 0u; i2 < 2u; ++i2) [unroll] for (uint t = 0u; t < 4u; ++t) st[t] = MMA(key[i2][t], p[i2], st[t]);
    {
        const Mat curve = filled(0x91D591D5u), ones = filled(0x3C003C00u);
        const float16_t2 lim = float16_t2(asfloat16(uint16_t(0x4D69)), asfloat16(uint16_t(0x4D69)));
        [unroll] for (uint t = 0u; t < 4u; ++t) {
            Mat s = st[t];
            [unroll] for (uint i = 0u; i < 4u; ++i) s.reg[i] = bits(min(max(halves(s.reg[i]), -lim), lim));
            const Mat v = add16(mul16(mul16(s, s), curve), ones);
            [unroll] for (uint j = 0u; j < 4u; ++j)     // (the exponent in f32, its power cut toward zero)
                st[t].reg[j] = bits(float16_t2(exp2(float2(mad(halves(s.reg[j]), halves(v.reg[j]), asfloat16(uint16_t(0xC50D)))))));
        }
        uint own[8], give[8];
        [unroll] for (uint i = 0u; i < 8u; ++i) {
            const uint a = st[i / 4u].reg[i % 4u], b = st[2u + i / 4u].reg[i % 4u];
            own[i] = hf == 0u ? a : b; give[i] = hf == 0u ? b : a;
        }
        const float16_t r = float16_t(1.0 / ofBothHalves(rowSum(own, give, hf)));
        const Mat factor = filled(bits(float16_t2(r, r)));
        [unroll] for (uint t2 = 0u; t2 < 4u; ++t2) st[t2] = mul16(st[t2], factor);
    }
    Mat o[2]; { const Mat zero = matrixFill(MatrixAcc16, 0u); o[0] = zero; o[1] = zero; }
    [unroll] for (uint t3 = 0u; t3 < 4u; ++t3) [unroll] for (uint i = 0u; i < 2u; ++i) o[i] = MMA(value[t3][i], st[t3], o[i]);
    const uint to = WINDOW_BYTES * window + 4096u * head + 1024u * wave + laneTile;
    scratch.Store4(to, words(o[0])); scratch.Store4(to + 512u, words(o[1]));
    WAIT(flowSignalPart(index, window, FLAGS_A + head))

#elif PHASE == 2
    // ------------------------------------------------------------ the projection, the residual stream and the MLP of tokens 16 group.z ...
#define NP (NT / uint(TW))              // a wave's tiles of channels
#define NB (BRANCHES / uint(TW))        // and branches of the MLP, two tiles of hidden numbers each
#define RUN (2u * NH * NP + NB * 2u * NT + 2u * BRANCHES * NP)          // its tiles of weights
#ifndef QT
#define QT 16               // tiles in flight
#endif
#ifndef STRIDE
#define STRIDE 4            // and asked for at a time
#endif
    const uint tok = 16u * group.z + row, n0 = wave * NP, smLane = 4u * (lane ^ none);
    const uint run = laneTile + S_TAIL + 512u * RUN * wave, b1 = laneHalf + S_B1 + 64u * NB * wave;
    Mat ring[QT], o[2 * NH], acc[NP], x0[NP], b2[NP], h[NB][2];
    // the run's tile i, and the next ones, asked for behind every STRIDE of them
#define WEIGHT(i) ring[(i) % QT]
#define USED(i) if (((i) + 1u) % STRIDE == 0u && (i) + 1u - STRIDE + QT < RUN) { [unroll] for (uint r_ = 0u; r_ < STRIDE; ++r_) { const uint j_ = (i) + 1u - STRIDE + r_ + QT; if (j_ < RUN) ring[j_ % QT] = TILE(run + 512u * j_); } HERE }
#define ASK_RESULTS { [unroll] for (uint q0 = 0u; q0 < 2u * NH; ++q0) o[q0] = m4(scratch.Load4(WINDOW_BYTES * window + 1024u * group.z + laneTile + 4096u * (q0 / 2u) + 512u * (q0 % 2u))); }
#if !K_CHAIN
    ASK_RESULTS
#endif
    [unroll] for (uint j0 = 0u; j0 < QT; ++j0) ring[j0] = TILE(run + 512u * j0);
#if KIND == 2
    const uint at = WINDOW_BYTES * window + AT_X0 + tok * (UC * 2u) + laneHalf + 32u * n0;
#define TOKENS scratch
#else
    const uint at = uint(mirror(Y0 + int(tok >> 3), pH) * pW + mirror(X0 + int(tok & 7u), pW)) * (UC * 2u) + laneHalf + 32u * n0;
#define TOKENS inb
#endif
    [unroll] for (uint n1 = 0u; n1 < NP; ++n1) { acc[n1] = TILE(laneHalf + S_BO + 32u * (n0 + n1)); b2[n1] = TILE(laneHalf + S_B2 + 32u * (n0 + n1)); }
    [unroll] for (uint c0 = 0u; c0 < NB; ++c0) { h[c0][0] = TILE(b1 + 64u * c0); h[c0][1] = TILE(b1 + 64u * c0 + 32u); }
    HERE
#if K_CHAIN
    flowWaitParts(index, window, FLAGS_A, GROUPS_A);
    ASK_RESULTS
#endif
    [unroll] for (uint n3 = 0u; n3 < NP; ++n3) x0[n3] = m4(TOKENS.Load4(at + 32u * n3));
    HERE
    uint i = 0u;
    [unroll] for (uint q = 0u; q < 2u * NH; ++q) [unroll] for (uint n = 0u; n < NP; ++n) { acc[n] = MMA(WEIGHT(i), o[q], acc[n]); USED(i) ++i; }
    [unroll] for (uint n2 = 0u; n2 < NP; ++n2) {
        const Mat m = cutSum(acc[n2], x0[n2]);
        [unroll] for (uint j = 0u; j < 4u; ++j) SM[SM_AT(n0 + n2) + j] = m.reg[j];
        acc[n2] = cutSum(m, b2[n2]);
    }
    SYNC
    Mat x[C / 16];
    [unroll] for (uint k0 = 0u; k0 < NT; ++k0) x[k0] = m4(uint4(SM[SM_AT(k0)], SM[SM_AT(k0) + 1u], SM[SM_AT(k0) + 2u], SM[SM_AT(k0) + 3u]));
    [unroll] for (uint c = 0u; c < NB; ++c) {
        [unroll] for (uint k = 0u; k < NT; ++k) [unroll] for (uint m = 0u; m < 2u; ++m) { h[c][m] = MMA(WEIGHT(i), x[k], h[c][m]); USED(i) ++i; }
        [unroll] for (uint m2 = 0u; m2 < 2u; ++m2) {
            const Mat g = gelu(h[c][m2]);
            [unroll] for (uint j = 0u; j < 4u; ++j) SM[SM_AT(NT + 2u * (NB * wave + c) + m2) + j] = g.reg[j];
        }
    }
    SYNC
    [unroll] for (uint a = 0u; a < 2u * BRANCHES; ++a) {
        const uint from = SM_AT(NT + a);
        const Mat g = m4(uint4(SM[from], SM[from + 1u], SM[from + 2u], SM[from + 3u]));
        [unroll] for (uint n = 0u; n < NP; ++n) { acc[n] = MMA(WEIGHT(i), g, acc[n]); USED(i) ++i; }
    }
#if KIND == 1
#define OUT_TOKENS out1
#else
#define OUT_TOKENS out0
#endif
    const int tx = X0 + int(tok & 7u), ty = Y0 + int(tok >> 3), y1 = Y0 + 2 * int(group.z);
    const uint dst = uint(ty * pW + tx) * (UC * 2u) + laneHalf + 32u * n0;
#define PUT_TOKENS { [unroll] for (uint n = 0u; n < NP; ++n) OUT_TOKENS.Store4(dst + 32u * n, words(acc[n])); }
    [branch] if (X0 >= 0 && y1 >= 0 && X0 + 8 <= pW && y1 + 2 <= pH) PUT_TOKENS
    else {
        // (AMD's compiler would move the products into the branch of some lanes only: they need the whole wave)
        [unroll] for (uint n = 0u; n < NP; ++n) acc[n].reg[0] = neighbour(neighbour(acc[n].reg[0]));
        if (ty >= 0 && ty < pH && tx >= 0 && tx < pW) PUT_TOKENS
    }
#if KIND == 1
    WAIT(flowSignalPart(index, window, FLAGS_T + group.z))
#else
    WAIT(flowSignalLast(index, window, FLAGS_T, GROUPS_T, group.z))
#endif

#else
    // ------------------------------------------------------------ the patch merge
#ifndef QM
#define QM 10               // steps of loads in flight, asked for two at a time
#endif
    static const uint STEPS = 4u * NT;
    const uint u0 = MW * group.z + wave;
    const int W2 = pW >> 1, H2 = pH >> 1, ym = (Y0 >> 1) + int(row >> 2), xm = (X0 >> 1) + int(row & 3u);
    const uint mine = laneTile + S_MERGE + 512u * STEPS * u0;
    // the merged token's 2x2 tokens (one outside of the picture reads any)
    const uint at = 2u * uint(clamp(ym, 0, H2 - 1)) * uint(pW) * (UC * 2u) + 2u * uint(clamp(xm, 0, W2 - 1)) * (UC * 2u) + laneHalf;
    Mat g, b[QM], w[QM];
#define TOKEN_AT(k) (at + ((k) / NT >> 1) * (uint(pW) * (UC * 2u)) + ((k) / NT & 1u) * (UC * 2u) + 32u * ((k) % NT))
#define ASK_TOKENS(k) b[(k) % QM] = m4(out1.Load4(TOKEN_AT(k)));
#define ASK_WEIGHTS(k) w[(k) % QM] = TILE(mine + 512u * (k));
    g = TILE(laneHalf + S_MERGE_B + 32u * u0);
#if K_CHAIN
    [unroll] for (uint k0 = 0u; k0 < QM; ++k0) ASK_WEIGHTS(k0)
    HERE
    flowWaitParts(index, window, FLAGS_T, GROUPS_T);
    [unroll] for (uint k1 = 0u; k1 < QM; ++k1) ASK_TOKENS(k1)
#else
    [unroll] for (uint k0 = 0u; k0 < QM; ++k0) { ASK_TOKENS(k0) ASK_WEIGHTS(k0) }
#endif
    HERE
    [unroll] for (uint k = 0u; k < STEPS; ++k) {
        g = MMA(w[k % QM], b[k % QM], g);
        if ((k & 1u) == 1u && k - 1u + QM < STEPS) {
            ASK_TOKENS(k - 1u + QM) ASK_WEIGHTS(k - 1u + QM)
            if (k + QM < STEPS) { ASK_TOKENS(k + QM) ASK_WEIGHTS(k + QM) }
            HERE
        }
    }
    const uint dst = uint(ym * W2 + xm) * (uint(XC) * 2u) + laneHalf + 32u * u0;
    g.reg[0] = neighbour(neighbour(g.reg[0]));      // (the products need the whole wave, as above)
    if (ym >= 0 && ym < H2 && xm >= 0 && xm < W2) out0.Store4(dst, words(g));
    WAIT(flowSignalLast(index, window, FLAGS_M, GROUPS_M, group.z))
#endif
}
