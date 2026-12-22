// d4r engine, preset K on RDNA 3 (D3D12, AMD's WMMA through AGS): a deep layer as two dispatches of many thread groups
// a window instead of one group a window. The deep layers have few windows (dec5: 6 to 12 at 1440p output), and a thread
// group stays on one compute unit, so with one group a window most of the GPU idles while a window's long chain of
// products runs. The products, the order of every sum and every rounding are those of layer.comp.
//
//   K_GROUPS_PHASE 0  attention, a group per window and head (z = NH), four waves, one per 16-token tile:
//                     x0 -> normalised input -> Q, K, V -> scores, softmax -> the head's 32 output channels -> scratch
//   K_GROUPS_PHASE 1  projection and MLP, a group per window and 16-token tile (z = 4), C / 16 waves, one per
//                     16-channel output tile: output projection + x0 -> fc1, activation (four hidden tiles a wave) -> fc2
//   K_GROUPS_PHASE 2  a decoder's first dispatch, a group per window and quarter (z = 4), C / 16 waves, one per 16 channels:
//                     patch expand + skip -> x0 -> scratch
//   K_GROUPS_PHASE 3  an encoder's last dispatch, z = MERGE_GROUPS groups per window, a wave per 16 merged channels: the patch
//                     merge of the block's output, which phase 1 leaves in scratch as well
//
// A wave's weight tiles pass through one queue in the order of their products (QUEUE_A steps of six, QUEUE_P tiles), so
// that loads overlap. Shared matrices are contiguous 16x16 tiles: the 16 rows of a load spread over all banks.
// Bindings are the phase-split kernels' (layer_k_t_split.hlsl): u6 is the runtime's scratch buffer.
#include "dialect_hlsl.h"
#if POSATTN || EMBED || HEAD || C % 32 != 0 || !FOLD_GAINS || !D4R_ACCUMULATE_F16 || !D4R_WEIGHT_TILES_COLMAJOR
#error layer_k_groups.hlsl: a layer without position-only attention, embedding or head, C divisible by 32, folded gains, binary16 accumulators and tiled weights
#endif
#ifndef QUEUE_A
#define QUEUE_A 3
#endif
#ifndef QUEUE_P
#define QUEUE_P 10
#endif
#ifndef QUEUE_X   // expand and merge
#define QUEUE_X 10
#endif
#ifndef MERGE_GROUPS
#define MERGE_GROUPS 2
#endif

struct LayerConstants { int4 shape; uint4 offsets[27]; };
ConstantBuffer<LayerConstants> layerConstants : register(b0);
#define pW layerConstants.shape.x
#define pH layerConstants.shape.y
#define pSx layerConstants.shape.z
#define pSy layerConstants.shape.w
#define WEIGHT_OFFSET(i) layerConstants.offsets[(i) / 4u][(i) % 4u]
ByteAddressBuffer wb_w : register(t1);
RWByteAddressBuffer inb_b : register(u2);
RWByteAddressBuffer skb_b : register(u3);
RWByteAddressBuffer out0_b : register(u4);
RWByteAddressBuffer out1_b : register(u5);
RWByteAddressBuffer scr_b : register(u6);

static const uint UC = uint(C), NT = UC / 16u, HC = UC / 2u, HEADS = uint(NH);
#define TILE 128u   // words of a shared 16x16 binary16 matrix
#if K_GROUPS_PHASE == 0
#define WAVES 4
// X: a tile's normalised input, then its Q, then its scores and probabilities, then its attention output; K, V: 64 x 32 each
#define X_TILE(mt, t) (((mt) * NT + (t)) * TILE)
#define K_TILE(mt, j) ((4u * NT + (mt) * 2u + (j)) * TILE)
#define V_TILE(mt, j) ((4u * NT + 8u + (mt) * 2u + (j)) * TILE)
#define D4R_WMMA_SHARED_WORDS ((4 * (C / 16) + 16) * 128)
#elif K_GROUPS_PHASE == 2
#define WAVES (C / 16)
// the low-resolution tokens, XC / 16 tiles, then each wave's expanded tile
#define L_TILE(t) ((t) * TILE)
#define E_TILE(n) ((uint(XC) / 16u + (n)) * TILE)
#define D4R_WMMA_SHARED_WORDS ((XC / 16 + C / 16) * 128)
#elif K_GROUPS_PHASE == 3
#define WAVES (MERGE_N / 16 / MERGE_GROUPS)
#if MERGE_N / 16 % MERGE_GROUPS != 0
#error MERGE_GROUPS must divide the merged tiles
#endif
// the 16 merged tokens of 4 C channels, then each wave's merged tile
#define G_TILE(t) ((t) * TILE)
#define O_TILE(w) ((4u * NT + (w)) * TILE)
#define D4R_WMMA_SHARED_WORDS ((C / 4 + WAVES) * 128)
#else
#define WAVES (C / 16)
// M: x0, then the MLP's input, then the output, C / 16 tiles; H: the heads' outputs, then the hidden activations, C / 4 tiles
#define M_TILE(t) ((t) * TILE)
#define H_TILE(t) ((NT + (t)) * TILE)
#define D4R_WMMA_SHARED_WORDS ((C / 16 + C / 4) * 128)
#endif
#include "coopmat_ags.hlsli"
typedef D4rAcc ACC;
typedef D4rAcc HACC;
typedef D4rMatA MA;
typedef D4rMatB MB;
#define SYNC GroupMemoryBarrierWithGroupSync();
#define LOAD_TILE(m, word) d4r_load_h(m, uint(word), 0u, 16u, 0u)
#define LOAD_TILE_T(m, word) d4r_load_h(m, uint(word), 0u, 16u, 1u)
#define STORE_TILE(m, word) d4r_store_h(d4r_hacc(m), uint(word), 0u, 16u, 0u)
#define LDW(m, off, stride) d4r_load_h(m, wb_w, off, stride, 1u)
ACC bias_tile(uint off) { HACC b; d4r_load_h(b, wb_w, off, 0u, 0u); return d4r_acc(b); }

f16vec4 halves(uint a, uint b)
{
    return float16_t4(asfloat16(uint16_t(a)), asfloat16(uint16_t(a >> 16)), asfloat16(uint16_t(b)), asfloat16(uint16_t(b >> 16)));
}
void shareU4(uint word, uint4 v) { matrixShared[word] = v.x; matrixShared[word + 1u] = v.y; matrixShared[word + 2u] = v.z; matrixShared[word + 3u] = v.w; }
uint4 sharedU4(uint word) { return uint4(matrixShared[word], matrixShared[word + 1u], matrixShared[word + 2u], matrixShared[word + 3u]); }

// layer.comp's functions, unchanged
int mirror(int v, int n) { v = abs(v); return min(v, 2 * n - 2 - v); }
int tdiv2(int v) { return v < 0 ? -((-v) / 2) : v / 2; }
f16vec4 softmax_exp(f16vec4 s)
{
    const f16vec4 t = clamp(s, f16vec4(uint16BitsToFloat16(uint16_t(0xCD69))), f16vec4(uint16BitsToFloat16(uint16_t(0x4D69))));
    const f16vec4 v = fma(t * t, f16vec4(uint16BitsToFloat16(uint16_t(0x91D5))), f16vec4(1.0));
#if D4R_RNE16_EXACT && !D4R_RNE16_EXTERNAL
    return float16_t4(d4rRne16PosFinite(exp2(vec4(fma(t, v, f16vec4(uint16BitsToFloat16(uint16_t(0xC50D))))))));
#else
    return f16vec4(exp2(vec4(fma(t, v, f16vec4(uint16BitsToFloat16(uint16_t(0xC50D)))))));
#endif
}
f16vec4 gelu(f16vec4 x)
{
    const f16vec4 c = clamp(x, f16vec4(-2.0), f16vec4(2.0));
    precise f16vec4 u = f16vec4(0.41216981) - f16vec4(0.08108133) * abs(c);
    precise f16vec4 y = f16vec4(0.5) + c * u;
    return x * y;
}

// The number of a wave in its group: AMD's compiler may pack the threads otherwise than SV_GroupIndex / 32
groupshared uint waveCounter;
uint waveNumber(uint thread)
{
    if (thread == 0u) waveCounter = 0u;
    SYNC
    uint number = 0u;
    if (WaveIsFirstLane()) InterlockedAdd(waveCounter, 1u, number);
    return WaveReadLaneFirst(number);
}
// the scratch buffer: 16x16 tiles (512 bytes); a window has its heads' outputs (four token tiles of 2 NH), then x0 of a
// decoder or the block's output of an encoder (four of C / 16)
#if KIND == 0
#define WINDOW_TILES (8u * HEADS)
#else
#define WINDOW_TILES (8u * HEADS + 4u * NT)
#endif
uint headTile(uint window, uint mt, uint t) { return (window * WINDOW_TILES + mt * 2u * HEADS + t) * 512u; }
uint blockTile(uint window, uint mt, uint t) { return (window * WINDOW_TILES + 8u * HEADS + mt * NT + t) * 512u; }

#if K_GROUPS_PHASE == 0
// tile q of the head's Q, K, V products: K step q / 6, matrix q % 6 / 2, its 16-channel half q & 1
#define REQUEST(q) LDW(queue[(q) % (6u * QUEUE_A)], qkv[(q) % 6u / 2u] + (q) / 6u * 512u + 16u * ((q) & 1u), 32u);
#elif K_GROUPS_PHASE == 1
// tile q of a wave's products: 2 NH of the output projection, 4 NT of fc1 (K steps of its four hidden tiles), 4 NT of fc2
void place(uint q, uint n, uint2 ow1, out uint off, out uint stride)
{
    const uint a = 2u * HEADS, b = a + 4u * NT;
    off = 0u; stride = UC;
    if (q < a) off = WEIGHT_OFFSET(8u + 5u * (q / 2u)) + 16u * UC * (q & 1u) + n * 16u;
    else if (q < b) { off = ow1[(q - a) % 4u / 2u] + (q - a) / 4u * 512u + 16u * ((q - a) & 1u); stride = 32u; }
    else off = WEIGHT_OFFSET(46u + 3u * ((q - b) / 2u)) + 16u * UC * ((q - b) & 1u) + n * 16u;
}
#define TILES (2u * HEADS + 8u * NT)
#define REQUEST(q) { uint at, by; place(q, n, ow1, at, by); LDW(queue[(q) % uint(QUEUE_P)], at, by); }
#endif

[WaveSize(32)] [numthreads(WAVES * 32, 1, 1)]
void d4r_entry(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    const uint lane = WaveGetLaneIndex(), row = lane & 15u, hf = lane >> 4;
    const uint window = group.y * (uint(pW + pSx + 7) / 8u) + group.x;
    const int X0 = 8 * int(group.x) - pSx, Y0 = 8 * int(group.y) - pSy;
#if K_GROUPS_PHASE == 0
    const uint h = group.z;
    const uint3 qkv = uint3(WEIGHT_OFFSET(4u + 5u * h), WEIGHT_OFFSET(5u + 5u * h), WEIGHT_OFFSET(6u + 5u * h));
    const uint otab = WEIGHT_OFFSET(7u + 5u * h);
    MB queue[6 * QUEUE_A];
    [unroll] for (uint q = 0u; q < 6u * QUEUE_A; ++q) REQUEST(q)
    const uint mt = waveNumber(thread);
    const uint tok = 16u * mt + row, ch0 = hf * HC;
    const int ty = Y0 + int(tok >> 3), tx = X0 + int(tok & 7u);
    // ---------------------------------------------------------------- x0 * rsqrt(sum x0^2)
    {
        const uint src = uint(mirror(ty, pH) * pW + mirror(tx, pW)) * UC + ch0;
        uint4 raw[C / 16];
#if KIND == 2
        [unroll] for (uint j = 0u; j < HC / 8u; ++j) raw[j] = scr_b.Load4(blockTile(window, mt, (ch0 + 8u * j) / 16u) + (row * 16u + (ch0 + 8u * j) % 16u) * 2u);
#else
        [unroll] for (uint j = 0u; j < HC / 8u; ++j) raw[j] = inb_b.Load4((src + 8u * j) * 2u);
#endif
        vec4 s4 = vec4(0.0);
        f16vec4 x[C / 8];
        [unroll] for (uint c = 0u; c < HC; c += 4u)
        {
            const uint4 v = raw[c / 8u];
            x[c / 4u] = (c & 4u) == 0u ? halves(v.x, v.y) : halves(v.z, v.w);
            const vec4 f = vec4(x[c / 4u]); s4 += f * f;
        }
        float s = s4.x + s4.y + s4.z + s4.w;
        s += subgroupShuffleXor(s, 16u);
        const float16_t r = float16_t(inversesqrt(float(float16_t(s))));
        [unroll] for (uint c = 0u; c < HC; c += 4u)
            d4rLdsWrite4(X_TILE(mt, (ch0 + c) / 16u) + row * 8u + (c & 15u) / 2u, x[c / 4u] * r);
    }
    // ---------------------------------------------------------------- Q, K, V of the wave's 16 tokens
    ACC p[6];
    [unroll] for (uint m = 0u; m < 6u; ++m) p[m] = d4r_acc(0.0);
    HACC table[4];
    MA xn[2];
    LOAD_TILE(xn[0], X_TILE(mt, 0u));
    [unroll] for (uint kt = 0u; kt < NT; ++kt)
    {
        if (kt + 1u < NT) LOAD_TILE(xn[(kt + 1u) & 1u], X_TILE(mt, kt + 1u));
        [unroll] for (uint m = 0u; m < 6u; ++m)
        {
            p[m] = coopMatMulAdd(xn[kt & 1u], queue[(kt * 6u + m) % (6u * QUEUE_A)], p[m]);
            if (kt + QUEUE_A < NT) REQUEST((kt + QUEUE_A) * 6u + m)
        }
        if (kt + QUEUE_A == NT) { [unroll] for (uint nt = 0u; nt < 4u; ++nt) d4r_load_h(table[nt], wb_w, otab + mt * 1024u + nt * 16u, 64u, 0u); }
    }
    [unroll] for (uint j = 0u; j < 2u; ++j)
    {
        STORE_TILE(p[j], X_TILE(mt, j));
        STORE_TILE(p[2u + j], K_TILE(mt, j));
        STORE_TILE(p[4u + j], V_TILE(mt, j));
    }
    SYNC
    // ---------------------------------------------------------------- scores, softmax over the token's 64: 32 a lane
    {
        ACC s[4];
        [unroll] for (uint nt = 0u; nt < 4u; ++nt) s[nt] = d4r_acc(table[nt]);
        MA qa[2]; LOAD_TILE(qa[0], X_TILE(mt, 0u)); LOAD_TILE(qa[1], X_TILE(mt, 1u));
        MB k[8];
        [unroll] for (uint i = 0u; i < 8u; ++i) LOAD_TILE_T(k[i], K_TILE(i & 3u, i >> 2));   // K transposed
        [unroll] for (uint i = 0u; i < 8u; ++i) s[i & 3u] = coopMatMulAdd(qa[i >> 2], k[i], s[i & 3u]);
        [unroll] for (uint nt = 0u; nt < 4u; ++nt) STORE_TILE(s[nt], X_TILE(mt, nt));
        f16vec4 e[8];
        vec4 sum = vec4(0.0);
        [unroll] for (uint j = 0u; j < 8u; ++j) { e[j] = softmax_exp(d4rLdsRead4(X_TILE(mt, 2u * hf + j / 4u) + row * 8u + (j & 3u) * 2u)); sum += vec4(e[j]); }
        float tot = sum.x + sum.y + sum.z + sum.w;
        tot += subgroupShuffleXor(tot, 16u);
        const float16_t rc = float16_t(1.0 / float(float16_t(tot)));
        [unroll] for (uint j = 0u; j < 8u; ++j) d4rLdsWrite4(X_TILE(mt, 2u * hf + j / 4u) + row * 8u + (j & 3u) * 2u, e[j] * rc);
    }
    // ---------------------------------------------------------------- the head's output
    {
        ACC o[2]; o[0] = d4r_acc(0.0); o[1] = d4r_acc(0.0);
        MA a[4]; MB v[8];
        [unroll] for (uint kt = 0u; kt < 4u; ++kt)
        {
            LOAD_TILE(a[kt], X_TILE(mt, kt));
            LOAD_TILE(v[2u * kt], V_TILE(kt, 0u)); LOAD_TILE(v[2u * kt + 1u], V_TILE(kt, 1u));
        }
        [unroll] for (uint kt = 0u; kt < 4u; ++kt)
        {
            o[0] = coopMatMulAdd(a[kt], v[2u * kt], o[0]);
            o[1] = coopMatMulAdd(a[kt], v[2u * kt + 1u], o[1]);
        }
        [unroll] for (uint j = 0u; j < 2u; ++j)
        {
            STORE_TILE(o[j], X_TILE(mt, j));
            scr_b.Store4(headTile(window, mt, 2u * h + j) + (row * 8u + hf * 4u) * 4u, sharedU4(X_TILE(mt, j) + row * 8u + hf * 4u));
        }
    }
#elif K_GROUPS_PHASE == 1
    const uint mt = group.z;
    const uint n = waveNumber(thread);
    const uint tok = 16u * mt + row;
    const int ty = Y0 + int(tok >> 3), tx = X0 + int(tok & 7u);
    const uint2 ow1 = uint2(WEIGHT_OFFSET(44u + 6u * n), WEIGHT_OFFSET(47u + 6u * n));      // fc1 of chunks 2 n, 2 n + 1
    MB queue[QUEUE_P];
    [unroll] for (uint q = 0u; q < uint(QUEUE_P); ++q) REQUEST(q)
    ACC acc = bias_tile(WEIGHT_OFFSET(1) + n * 16u);
    // ---------------------------------------------------------------- x0's tile n; the heads' outputs, a tile or two a wave
    {
        const uint word = row * 8u + hf * 4u;
#if KIND == 2
        const uint4 x0 = scr_b.Load4(blockTile(window, mt, n) + word * 4u);
#else
        const uint4 x0 = inb_b.Load4((uint(mirror(ty, pH) * pW + mirror(tx, pW)) * UC + n * 16u + hf * 8u) * 2u);
#endif
        uint4 o[(2 * NH + C / 16 - 1) / (C / 16)];
        [unroll] for (uint i = 0u; i * NT < 2u * HEADS; ++i) if (i * NT + n < 2u * HEADS) o[i] = scr_b.Load4(headTile(window, mt, i * NT + n) + word * 4u);
        shareU4(M_TILE(n) + word, x0);
        [unroll] for (uint i = 0u; i * NT < 2u * HEADS; ++i) if (i * NT + n < 2u * HEADS) shareU4(H_TILE(i * NT + n) + word, o[i]);
    }
    SYNC
    HACC residual; LOAD_TILE(residual, M_TILE(n));
    // ---------------------------------------------------------------- output projection, the heads in order
    MA a[4];
    [unroll] for (uint i = 0u; i < 3u; ++i) LOAD_TILE(a[i], H_TILE(i));
    [unroll] for (uint q = 0u; q < 2u * HEADS; ++q)
    {
        if (q + 3u < 2u * HEADS) LOAD_TILE(a[(q + 3u) & 3u], H_TILE(q + 3u));
        acc = coopMatMulAdd(a[q & 3u], queue[q % uint(QUEUE_P)], acc);
        if (q + uint(QUEUE_P) < TILES) REQUEST(q + uint(QUEUE_P))
    }
    // ---------------------------------------------------------------- MLP: hidden tiles 4 n .. 4 n + 3
    acc = d4r_acc(d4r_hacc(acc) + residual);
    STORE_TILE(acc, M_TILE(n));
    ACC hidden[4];
    [unroll] for (uint j = 0u; j < 4u; ++j) hidden[j] = bias_tile(WEIGHT_OFFSET(45u + 3u * (2u * n + j / 2u)) + 16u * (j & 1u));
    const HACC b2 = bias_tile(WEIGHT_OFFSET(3) + n * 16u);
    SYNC      // every wave's tile of the MLP's input is there, and nobody reads the heads' outputs any more
    acc = d4r_acc(d4r_hacc(acc) + d4r_hacc(b2));
    LOAD_TILE(a[0], M_TILE(0u));
    [unroll] for (uint kt = 0u; kt < NT; ++kt)
    {
        if (kt + 1u < NT) LOAD_TILE(a[(kt + 1u) & 1u], M_TILE(kt + 1u));
        [unroll] for (uint j = 0u; j < 4u; ++j)
        {
            const uint q = 2u * HEADS + 4u * kt + j;
            hidden[j] = coopMatMulAdd(a[kt & 1u], queue[q % uint(QUEUE_P)], hidden[j]);
            if (q + uint(QUEUE_P) < TILES) REQUEST(q + uint(QUEUE_P))
        }
    }
    [unroll] for (uint j = 0u; j < 4u; ++j)
    {
        STORE_TILE(hidden[j], H_TILE(4u * n + j));
        [unroll] for (uint i = 0u; i < 2u; ++i)
        {
            const uint word = H_TILE(4u * n + j) + row * 8u + hf * 4u + i * 2u;
            d4rLdsWrite4(word, gelu(d4rLdsRead4(word)));
        }
    }
    SYNC      // the activations of every chunk are there, and nobody reads the MLP's input any more
    [unroll] for (uint i = 0u; i < 3u; ++i) LOAD_TILE(a[i], H_TILE(i));
    [unroll] for (uint t = 0u; t < 4u * NT; ++t)
    {
        const uint q = 2u * HEADS + 4u * NT + t;
        if (t + 3u < 4u * NT) LOAD_TILE(a[(t + 3u) & 3u], H_TILE(t + 3u));
        acc = coopMatMulAdd(a[t & 3u], queue[q % uint(QUEUE_P)], acc);
        if (q + uint(QUEUE_P) < TILES) REQUEST(q + uint(QUEUE_P))
    }
    // ---------------------------------------------------------------- the block's output, tile n
    STORE_TILE(acc, M_TILE(n));
    const uint4 y = sharedU4(M_TILE(n) + row * 8u + hf * 4u);
    const bool inside = ty >= 0 && ty < pH && tx >= 0 && tx < pW;
    const uint dst = (uint(ty * pW + tx) * UC + n * 16u + hf * 8u) * 2u;
#if KIND == 1
    scr_b.Store4(blockTile(window, mt, n) + (row * 8u + hf * 4u) * 4u, y);
    if (inside) out1_b.Store4(dst, y);
#else
    if (inside) out0_b.Store4(dst, y);
#endif
#elif K_GROUPS_PHASE == 2
    // sub-token q of the 16 low-resolution tokens: tokens 2 ly + (q >> 1), 2 lx + (q & 1)
    const uint quarter = group.z, n = waveNumber(thread), word = row * 8u + hf * 4u, KX = uint(XC) / 16u;
#define REQUEST(q) LDW(queue[(q) % uint(QUEUE_X)], WEIGHT_OFFSET(104) + (q) * 16u * 4u * UC + quarter * UC + n * 16u, 4u * UC);
    MB queue[QUEUE_X];
    [unroll] for (uint q = 0u; q < min(uint(QUEUE_X), KX); ++q) REQUEST(q)
    ACC acc = bias_tile(WEIGHT_OFFSET(105) + quarter * UC + n * 16u);
    const uint tok = ((row >> 2) * 2u + (quarter >> 1)) * 8u + (row & 3u) * 2u + (quarter & 1u);
    const int ty = Y0 + int(tok >> 3), tx = X0 + int(tok & 7u);
    const uint4 sv = skb_b.Load4((uint(mirror(ty, pH) * pW + mirror(tx, pW)) * UC + n * 16u + hf * 8u) * 2u);
    {
        const int W2 = pW / 2, H2 = pH / 2;
        const uint src = uint(mirror(tdiv2(Y0) + int(row >> 2), H2) * W2 + mirror(tdiv2(X0) + int(row & 3u), W2)) * uint(XC);
        uint4 v[(XC / 16 + WAVES - 1) / WAVES];
        [unroll] for (uint i = 0u; i * NT < KX; ++i) if (i * NT + n < KX) v[i] = inb_b.Load4((src + (i * NT + n) * 16u + hf * 8u) * 2u);
        [unroll] for (uint i = 0u; i * NT < KX; ++i) if (i * NT + n < KX) shareU4(L_TILE(i * NT + n) + word, v[i]);
    }
    SYNC
    MA a[4];
    [unroll] for (uint i = 0u; i < 3u; ++i) LOAD_TILE(a[i], L_TILE(i));
    [unroll] for (uint q = 0u; q < KX; ++q)
    {
        if (q + 3u < KX) LOAD_TILE(a[(q + 3u) & 3u], L_TILE(q + 3u));
        acc = coopMatMulAdd(a[q & 3u], queue[q % uint(QUEUE_X)], acc);
        if (q + uint(QUEUE_X) < KX) REQUEST(q + uint(QUEUE_X))
    }
    STORE_TILE(acc, E_TILE(n));
    const f16vec4 x0 = d4rLdsRead4(E_TILE(n) + word) + f16vec4(unpackFloat2x16(sv.x), unpackFloat2x16(sv.y));
    const f16vec4 x1 = d4rLdsRead4(E_TILE(n) + word + 2u) + f16vec4(unpackFloat2x16(sv.z), unpackFloat2x16(sv.w));
    scr_b.Store4(blockTile(window, tok >> 4, n) + ((tok & 15u) * 8u + hf * 4u) * 4u,
                 uint4(packFloat2x16(x0.xy), packFloat2x16(x0.zw), packFloat2x16(x1.xy), packFloat2x16(x1.zw)));
#else
    const uint w = waveNumber(thread), n = group.z * uint(WAVES) + w, word = row * 8u + hf * 4u, KG = 4u * NT, MN = uint(MERGE_N);
#define REQUEST(q) LDW(queue[(q) % uint(QUEUE_X)], WEIGHT_OFFSET(104) + (q) * 16u * MN + n * 16u, MN);
    MB queue[QUEUE_X];
    [unroll] for (uint q = 0u; q < min(uint(QUEUE_X), KG); ++q) REQUEST(q)
    ACC acc = bias_tile(WEIGHT_OFFSET(105) + n * 16u);
    {
        // K tile t: channels t % NT of sub-token t / NT of the 16 merged tokens
        uint4 v[(C / 4 + WAVES - 1) / WAVES];
        [unroll] for (uint i = 0u; i * uint(WAVES) < KG; ++i) if (i * uint(WAVES) + w < KG)
        {
            const uint t = i * uint(WAVES) + w, sub = t / NT, tok = 8u * (2u * (row >> 2) + (sub >> 1)) + 2u * (row & 3u) + (sub & 1u);
            v[i] = scr_b.Load4(blockTile(window, tok >> 4, t % NT) + ((tok & 15u) * 8u + hf * 4u) * 4u);
        }
        [unroll] for (uint i = 0u; i * uint(WAVES) < KG; ++i) if (i * uint(WAVES) + w < KG) shareU4(G_TILE(i * uint(WAVES) + w) + word, v[i]);
    }
    SYNC
    MA a[4];
    [unroll] for (uint i = 0u; i < 3u; ++i) LOAD_TILE(a[i], G_TILE(i));
    [unroll] for (uint q = 0u; q < KG; ++q)
    {
        if (q + 3u < KG) LOAD_TILE(a[(q + 3u) & 3u], G_TILE(q + 3u));
        acc = coopMatMulAdd(a[q & 3u], queue[q % uint(QUEUE_X)], acc);
        if (q + uint(QUEUE_X) < KG) REQUEST(q + uint(QUEUE_X))
    }
    STORE_TILE(acc, O_TILE(w));
    const uint4 y = sharedU4(O_TILE(w) + word);
    const int ym = tdiv2(Y0) + int(row >> 2), xm = tdiv2(X0) + int(row & 3u);
    const uint c = n * 16u + hf * 8u, dst = (uint(ym * (pW / 2) + xm) * uint(XC) + c) * 2u;
    if (ym >= 0 && ym < pH / 2 && xm >= 0 && xm < pW / 2)
    {
        if (c + 8u <= uint(XC)) out0_b.Store4(dst, y);
        else if (c + 4u <= uint(XC)) out0_b.Store2(dst, y.xy);
    }
#endif
}
