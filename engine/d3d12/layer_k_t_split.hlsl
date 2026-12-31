// Multi-WG WMMA phase-split layer kernel for Preset K deep layers (dec5, enc4, dec4 on gfx1200 Wave32, D3D12).
// Eliminates 53-81% CU starvation, 60-98 KB ISA I$ thrash, and 96 B scratch spill on dec5/enc4/dec4
// while preserving 100% bit-exact (inf dB) arithmetic order vs layer.comp / layer_k_t.hlsl.
//
// Phases (selected via -DK_SPLIT_PHASE=0..5):
//   0: [KIND==2] Patch expand + skip -> X0, + RMSNorm1 -> XN   (grid: nWx, nWy, 4; 32 thr/WG; 0 LDS)
//      [KIND!=2] Load inb_b + RMSNorm1 -> XN                   (grid: nWx, nWy, 4; 32 thr/WG; 0 LDS)
//   1: Attention Q/K/V + Softmax + O -> AO                     (grid: nWx, nWy, NH; 128 thr/WG; ~8.9 KB LDS)
//   2: Attention Wo + residual -> MM (aliases XN)              (grid: nWx, nWy, NT/2; 128 thr/WG; 0 LDS)
//   3: MLP fc1 + GELU -> GA (aliases AO)                       (grid: nWx, nWy, (C/8)/CH_PER_WG; 128 thr/WG; 0 LDS)
//   4: MLP fc2 + (MM + b2) -> out0_b / (out1_b + Y)            (grid: nWx, nWy, NT/2; 128 thr/WG; 0 LDS)
//   5: [KIND==1] Patch merge Y -> out0_b                       (grid: nWx, nWy, MERGE_N/32; 32 thr/WG; 0 LDS)

#include "dialect_hlsl.h"
#ifndef PADT
#define PADT 4
#endif
#ifndef CH_PER_WG
#define CH_PER_WG 2
#endif
#ifndef N_PER_WG
#define N_PER_WG 2
#endif
// A wave's chain of products reads a tile of tokens and some of weights a step. These layers have too few waves to fill the
// GPU, so a wave that waits for each load before it issues the next one spends its life waiting: it keeps QUEUE_* steps of
// loads in flight. The products and their order are the same.
#ifndef QUEUE_X     // the expansion: C / 16 + 1 tiles a step
#define QUEUE_X 4
#endif
#ifndef QUEUE_A     // Q, K, V: 7
#define QUEUE_A 5
#endif
#ifndef QUEUE_O     // the attention's projection: 2 + 2 N_PER_WG
#define QUEUE_O 5
#endif
#ifndef QUEUE_F     // fc1: 1 + 2 CH_PER_WG
#define QUEUE_F 8
#endif
#ifndef QUEUE_G     // fc2: 2 + 2 N_PER_WG
#define QUEUE_G 10
#endif
#ifndef QUEUE_M     // the merge: 3
#define QUEUE_M 14
#endif
// AMD's compiler moves a load down to its use, which undoes that, but not out of a branch: each step's loads are in one that is
// always taken (AHEAD, which the driver does not know).
#ifndef HOLD
#define HOLD 1
#endif
#if HOLD
#define AHEAD [branch] if (pW > 0)
#else
#define AHEAD
#endif
#define STEPS(n, depth) const uint QN = uint(n), QD = min(uint(n), uint(depth)); AHEAD { [unroll] for (uint q_ = 0u; q_ < QD; ++q_) { LOAD_STEP(q_, q_) } } \
    [unroll] for (uint kt = 0u; kt < QN; ++kt) { const uint q = kt % QD; USE_STEP(q, kt) if (kt + QD < QN) { AHEAD { LOAD_STEP(q, (kt + QD)) } } }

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

#if K_SPLIT_PHASE == 1
#define SQ (32 + PADT)
#define SV (64 + PADT)
#define VSH_OFF (64u * uint(SQ))
#define D4R_WMMA_SHARED_WORDS ((64 * SQ + 32 * SV) / 2)
#endif

static const uint UC = uint(C), NT = uint(C) / 16u;
#include "ags_wmma.hlsli"
#if D4R_ACCUMULATE_F16
static const uint D4rAccumulatorType = MatrixAcc16;
#else
static const uint D4rAccumulatorType = MatrixAcc32;
#endif

typedef Matrix16 MatF;
typedef Matrix16 MatH;

MatH loadU4Mat(uint4 v) {
    MatH m;
    m.reg[0] = v.x; m.reg[1] = v.y; m.reg[2] = v.z; m.reg[3] = v.w;
    [unroll] for (uint i = 4; i < 8; ++i) m.reg[i] = 0u;
    return m;
}
#define loadWtA(offH, strideH) loadU4Mat(wb_w.Load4(((offH) + row * (strideH) + ch0) * 2u))
#define loadBiasT_Acc(offH) loadU4Mat(wb_w.Load4(((offH) + ch0) * 2u))
#define loadRawT_AccCMJ(offH, strideH) loadU4Mat(wb_w.Load4(((offH) + row * (strideH) + ch0) * 2u))

MatH toHalfAcc(MatF m) {
#if D4R_ACCUMULATE_F16
    return m;
#else
    return matrixConvert(MatrixAcc32, MatrixAcc16, m);
#endif
}
MatF accZero() { return matrixFill(D4rAccumulatorType, 0u); }
f16vec4 mLo4(MatH m) { return f16vec4(unpackFloat2x16(m.reg[0]), unpackFloat2x16(m.reg[1])); }
f16vec4 mHi4(MatH m) { return f16vec4(unpackFloat2x16(m.reg[2]), unpackFloat2x16(m.reg[3])); }
MatH packM(f16vec4 lo, f16vec4 hi) {
    MatH m;
    m.reg[0] = packFloat2x16(lo.xy); m.reg[1] = packFloat2x16(lo.zw);
    m.reg[2] = packFloat2x16(hi.xy); m.reg[3] = packFloat2x16(hi.zw);
    [unroll] for (uint i = 4; i < 8; ++i) m.reg[i] = 0u;
    return m;
}
MatH haccAdd(MatH a, MatH b) {
    return packM(f16vec4(vec4(mLo4(a)) + vec4(mLo4(b))), f16vec4(vec4(mHi4(a)) + vec4(mHi4(b))));
}

int mirror(int v, int n) { v = abs(v); return min(v, 2 * n - 2 - v); }
int tdiv2(int v) { return v < 0 ? -((-v) / 2) : v / 2; }

f16vec4 softmax_exp4(f16vec4 s) {
    const f16vec4 t = clamp(s, f16vec4(uint16BitsToFloat16(uint16_t(0xCD69))), f16vec4(uint16BitsToFloat16(uint16_t(0x4D69))));
    const f16vec4 v = fma(t * t, f16vec4(uint16BitsToFloat16(uint16_t(0x91D5))), f16vec4(1.0));
    return f16vec4(exp2(vec4(fma(t, v, f16vec4(uint16BitsToFloat16(uint16_t(0xC50D)))))));
}
f16vec4 gelu4(f16vec4 x) {
    const f16vec4 c = clamp(x, f16vec4(-2.0), f16vec4(2.0));
    precise f16vec4 u = f16vec4(0.4121621549129486) - f16vec4(0.08108107745647430) * abs(c);
    precise f16vec4 y = f16vec4(0.5) + c * u;
    return x * y;
}

#if K_SPLIT_PHASE == 1
void storeK_LDS(MatH m, uint offH, uint strideH) { matrixSharedStore(MatrixAcc16 | 0x80u, offH >> 1u, strideH >> 1u, m); }
void storeVT_LDS(MatH m, uint offH, uint strideH) { matrixSharedStore(MatrixAcc16, offH >> 1u, strideH >> 1u, m); }
MatH loadK_A(uint offH, uint strideH) { return matrixSharedLoad(MatrixA16, offH >> 1u, strideH >> 1u); }
MatH loadVT_A(uint offH, uint strideH) { return matrixSharedLoad(MatrixA16, offH >> 1u, strideH >> 1u); }
#endif

// Scratch layout in half units:
//   KIND==2 (dec4): X0 [nWin*64*C], XN/MM [nWin*64*C], AO/GA [nWin*(C/8)*64*32]
//   KIND==1 (enc4): Y  [nWin*64*C], XN/MM [nWin*64*C], AO/GA [nWin*(C/8)*64*32]
//   KIND==0 (dec5): XN/MM [nWin*64*C], AO/GA [nWin*(C/8)*64*32]
#if KIND == 0
#define OFF_XN_H(nWin) (0u)
#define OFF_AO_H(nWin) ((nWin) * 64u * UC)
#else
#define OFF_XY_H(nWin) (0u)
#define OFF_XN_H(nWin) ((nWin) * 64u * UC)
#define OFF_AO_H(nWin) ((nWin) * 128u * UC)
#endif

// Tile-major addressing: [wi][tileIdx][tok][16] -> 1024 halfs per (wi, tileIdx)
uint scrTileOff(uint baseH, uint wi, uint strideTiles, uint tileIdx, uint tok, uint ch0) {
    return (baseH + (wi * strideTiles + tileIdx) * 1024u + tok * 16u + ch0) * 2u;
}
void storeScrMat(uint byteOff, MatH m) { scr_b.Store4(byteOff, uint4(m.reg[0], m.reg[1], m.reg[2], m.reg[3])); }
MatH loadScrMat(uint byteOff) { return loadU4Mat(scr_b.Load4(byteOff)); }

#if K_SPLIT_PHASE == 0 || K_SPLIT_PHASE == 5
[WaveSize(32)] [numthreads(32, 1, 1)]
#else
[WaveSize(32)] [numthreads(128, 1, 1)]
#endif
void d4r_entry(uint3 lid : SV_GroupThreadID, uint3 wgid : SV_GroupID) {
    const uint lane = lid.x & 31u;
    const uint row = lane & 15u, hf = lane >> 4, ch0 = hf * 8u;
    const uint nWx = uint(pW + pSx + 7) / 8u;
    const uint nWy = uint(pH + pSy + 7) / 8u;
    const uint nWin = nWx * nWy;
    const uint wi = wgid.y * nWx + wgid.x;
    const int X0 = 8 * int(wgid.x) - pSx, Y0 = 8 * int(wgid.y) - pSy;
    const uint z = wgid.z;

#if K_SPLIT_PHASE == 0
    // Phase 0: 1 Wave32 per WG, z = 0..3
    MatH residual[C / 16];
#if KIND == 2
    // Patch expand for sub-token q = z + skip -> X0, then RMSNorm1 -> XN
    const uint q = z;
    const int W2 = pW / 2, H2 = pH / 2;
    const uint src = uint(mirror(tdiv2(Y0) + int(row >> 2), H2) * W2 + mirror(tdiv2(X0) + int(row & 3u), W2)) * uint(XC);
    MatF ex[C / 16];
    [unroll] for (uint nt = 0u; nt < NT; ++nt) ex[nt] = loadBiasT_Acc(WEIGHT_OFFSET(105) + q * UC + nt * 16u);
    {
        MatH qb[QUEUE_X], qa[QUEUE_X][C / 16];
#define LOAD_STEP(s, k) qb[s] = loadU4Mat(inb_b.Load4((src + (k) * 16u + ch0) * 2u)); \
        { [unroll] for (uint n = 0u; n < NT; ++n) qa[s][n] = loadWtA(WEIGHT_OFFSET(104) + (k) * 16u * 4u * UC + z * UC + n * 16u, 4u * UC); }
#define USE_STEP(s, k) { [unroll] for (uint n = 0u; n < NT; ++n) ex[n] = matrixMultiplyAdd(qa[s][n], qb[s], ex[n]); }
        STEPS(uint(XC) / 16u, QUEUE_X)
#undef LOAD_STEP
#undef USE_STEP
    }
    const uint tok = ((row >> 2) * 2u + (q >> 1)) * 8u + ((row & 3u) * 2u + (q & 1u));
    const int ty = Y0 + int(tok >> 3), tx = X0 + int(tok & 7u);
    const uint sk = uint(mirror(ty, pH) * pW + mirror(tx, pW)) * UC;
    const uint offX0 = OFF_XY_H(nWin);
    [unroll] for (uint nt = 0u; nt < NT; ++nt) {
        const uint4 sv = skb_b.Load4((sk + nt * 16u + ch0) * 2u);
        const MatH eh = toHalfAcc(ex[nt]);
        const f16vec4 s0 = f16vec4(unpackFloat2x16(sv.x), unpackFloat2x16(sv.y));
        const f16vec4 s1 = f16vec4(unpackFloat2x16(sv.z), unpackFloat2x16(sv.w));
        residual[nt] = packM(mLo4(eh) + s0, mHi4(eh) + s1);
        storeScrMat(scrTileOff(offX0, wi, NT, nt, tok, ch0), residual[nt]);
    }
#else
    const uint tok = 16u * z + row;
    const int ty = Y0 + int(tok >> 3), tx = X0 + int(tok & 7u);
    const uint src = uint(mirror(ty, pH) * pW + mirror(tx, pW)) * UC;
    [unroll] for (uint nt = 0u; nt < NT; ++nt)
        residual[nt] = loadU4Mat(inb_b.Load4((src + nt * 16u + ch0) * 2u));
#endif
    // Exact RMSNorm1 -> write XN (matches layer.comp FMA contraction order)
    vec4 s4L = vec4(0.0), s4R = vec4(0.0);
    [unroll] for (uint nt = 0u; nt < NT / 2u; ++nt) {
        const vec4 f0 = vec4(mLo4(residual[nt])), f1 = vec4(mHi4(residual[nt]));
        const vec4 g0 = subgroupShuffleXor(f0, 16u), g1 = subgroupShuffleXor(f1, 16u);
        s4L += f0 * f0; s4L += f1 * f1; s4L += g0 * g0; s4L += g1 * g1;
    }
    [unroll] for (uint nt = NT / 2u; nt < NT; ++nt) {
        const vec4 f0 = vec4(mLo4(residual[nt])), f1 = vec4(mHi4(residual[nt]));
        const vec4 g0 = subgroupShuffleXor(f0, 16u), g1 = subgroupShuffleXor(f1, 16u);
        s4R += g0 * g0; s4R += g1 * g1; s4R += f0 * f0; s4R += f1 * f1;
    }
    float s = (hf == 0u) ? (((s4L.x + s4L.y) + s4L.z) + s4L.w) : (((s4R.x + s4R.y) + s4R.z) + s4R.w);
    s += subgroupShuffleXor(s, 16u);
    const float16_t r = float16_t(inversesqrt(float(float16_t(s))));
    const uint offXN = OFF_XN_H(nWin);
    [unroll] for (uint nt = 0u; nt < NT; ++nt) {
        const MatH xnh = packM(mLo4(residual[nt]) * r, mHi4(residual[nt]) * r);
        storeScrMat(scrTileOff(offXN, wi, NT, nt, tok, ch0), xnh);
    }

#elif K_SPLIT_PHASE == 1
    // Phase 1: Attention head h = z, 4 Wave32s (mt = 0..3)
    const uint mt = lid.x >> 5, tok = 16u * mt + row;
    const uint h = z;
    const uint offXN = OFF_XN_H(nWin);
    const uint oq = WEIGHT_OFFSET(4u + 5u * h), ok = WEIGHT_OFFSET(5u + 5u * h), ov = WEIGHT_OFFSET(6u + 5u * h);
    const uint otab = WEIGHT_OFFSET(7u + 5u * h);
    MatF q0 = accZero(), q1 = accZero(), k0 = accZero(), k1 = accZero(), v0 = accZero(), v1 = accZero();
    MatF st[4];
    [unroll] for (uint t_ = 0u; t_ < 4u; ++t_) st[t_] = loadRawT_AccCMJ(otab + mt * 1024u + t_ * 16u, 64u);
    {
        MatH qx[QUEUE_A], qw[QUEUE_A][6];
#define LOAD_STEP(s, k) qx[s] = loadScrMat(scrTileOff(offXN, wi, NT, k, tok, ch0)); \
        qw[s][0] = loadWtA(oq + (k) * 512u, 32u); qw[s][1] = loadWtA(oq + (k) * 512u + 16u, 32u); \
        qw[s][2] = loadWtA(ok + (k) * 512u, 32u); qw[s][3] = loadWtA(ok + (k) * 512u + 16u, 32u); \
        qw[s][4] = loadWtA(ov + (k) * 512u, 32u); qw[s][5] = loadWtA(ov + (k) * 512u + 16u, 32u);
#define USE_STEP(s, k) q0 = matrixMultiplyAdd(qw[s][0], qx[s], q0); q1 = matrixMultiplyAdd(qw[s][1], qx[s], q1); \
        k0 = matrixMultiplyAdd(qw[s][2], qx[s], k0); k1 = matrixMultiplyAdd(qw[s][3], qx[s], k1); \
        v0 = matrixMultiplyAdd(qw[s][4], qx[s], v0); v1 = matrixMultiplyAdd(qw[s][5], qx[s], v1);
        STEPS(NT, QUEUE_A)
#undef LOAD_STEP
#undef USE_STEP
    }
    storeK_LDS(toHalfAcc(k0), mt * 16u * SQ + 0u, SQ);
    storeK_LDS(toHalfAcc(k1), mt * 16u * SQ + 16u, SQ);
    storeVT_LDS(toHalfAcc(v0), VSH_OFF + 0u * SV + mt * 16u, SV);
    storeVT_LDS(toHalfAcc(v1), VSH_OFF + 16u * SV + mt * 16u, SV);
    GroupMemoryBarrierWithGroupSync();

    const MatH qa0 = toHalfAcc(q0), qa1 = toHalfAcc(q1);
    [unroll] for (uint kt = 0u; kt < 4u; kt += 2u) {
        const MatH ka0 = loadK_A(kt * 16u * SQ, SQ);
        const MatH ka1 = loadK_A((kt + 1u) * 16u * SQ, SQ);
        st[kt]      = matrixMultiplyAdd(ka0, qa0, st[kt]);
        st[kt + 1u] = matrixMultiplyAdd(ka1, qa0, st[kt + 1u]);
    }
    [unroll] for (uint kt = 0u; kt < 4u; kt += 2u) {
        const MatH ka0 = loadK_A(kt * 16u * SQ + 16u, SQ);
        const MatH ka1 = loadK_A((kt + 1u) * 16u * SQ + 16u, SQ);
        st[kt]      = matrixMultiplyAdd(ka0, qa1, st[kt]);
        st[kt + 1u] = matrixMultiplyAdd(ka1, qa1, st[kt + 1u]);
    }
    f16vec4 e[8];
    [unroll] for (uint kt = 0u; kt < 4u; ++kt) {
        const MatH sh = toHalfAcc(st[kt]);
        e[2u * kt]      = softmax_exp4(mLo4(sh));
        e[2u * kt + 1u] = softmax_exp4(mHi4(sh));
    }
    // Exact {0..31} + {32..63} reduction order matching layer.comp bit-for-bit
    vec4 sumL = vec4(0.0), sumR = vec4(0.0);
    [unroll] for (uint kt = 0u; kt < 2u; ++kt) {
        const vec4 f0 = vec4(e[2u * kt]), f1 = vec4(e[2u * kt + 1u]);
        const vec4 g0 = subgroupShuffleXor(f0, 16u), g1 = subgroupShuffleXor(f1, 16u);
        sumL += f0; sumL += f1; sumL += g0; sumL += g1;
    }
    [unroll] for (uint kt = 2u; kt < 4u; ++kt) {
        const vec4 f0 = vec4(e[2u * kt]), f1 = vec4(e[2u * kt + 1u]);
        const vec4 g0 = subgroupShuffleXor(f0, 16u), g1 = subgroupShuffleXor(f1, 16u);
        sumR += g0; sumR += g1; sumR += f0; sumR += f1;
    }
    float tot = (hf == 0u) ? (((sumL.x + sumL.y) + sumL.z) + sumL.w) : (((sumR.x + sumR.y) + sumR.z) + sumR.w);
    tot += subgroupShuffleXor(tot, 16u);
    const float16_t rc = float16_t(1.0 / float(float16_t(tot)));
    MatF o0 = accZero(), o1 = accZero();
    [unroll] for (uint k2 = 0u; k2 < 4u; ++k2) {
        const MatH pb = packM(e[2u * k2] * rc, e[2u * k2 + 1u] * rc);
        const MatH va0 = loadVT_A(VSH_OFF + 0u  * SV + k2 * 16u, SV);
        const MatH va1 = loadVT_A(VSH_OFF + 16u * SV + k2 * 16u, SV);
        o0 = matrixMultiplyAdd(va0, pb, o0);
        o1 = matrixMultiplyAdd(va1, pb, o1);
    }
    const uint offAO = OFF_AO_H(nWin);
    storeScrMat(scrTileOff(offAO, wi, uint(NH) * 2u, h * 2u + 0u, tok, ch0), toHalfAcc(o0));
    storeScrMat(scrTileOff(offAO, wi, uint(NH) * 2u, h * 2u + 1u, tok, ch0), toHalfAcc(o1));

#elif K_SPLIT_PHASE == 2
    // Phase 2: Wo projection + residual -> MM (written to offXN), z = 0 .. NT/N_PER_WG - 1
    const uint mt = lid.x >> 5, tok = 16u * mt + row;
    const uint nt0 = uint(N_PER_WG) * z;
    const uint offAO = OFF_AO_H(nWin), offMM = OFF_XN_H(nWin);
    MatF acc[N_PER_WG];
    [unroll] for (uint ni = 0u; ni < uint(N_PER_WG); ++ni)
        acc[ni] = loadBiasT_Acc(WEIGHT_OFFSET(1) + (nt0 + ni) * 16u);
    {
        MatH qo[QUEUE_O][2], qw[QUEUE_O][N_PER_WG][2];
#define LOAD_STEP(s, h) { const uint owo = WEIGHT_OFFSET(8u + 5u * (h)); \
        qo[s][0] = loadScrMat(scrTileOff(offAO, wi, uint(NH) * 2u, (h) * 2u + 0u, tok, ch0)); \
        qo[s][1] = loadScrMat(scrTileOff(offAO, wi, uint(NH) * 2u, (h) * 2u + 1u, tok, ch0)); \
        [unroll] for (uint n = 0u; n < uint(N_PER_WG); ++n) { \
            qw[s][n][0] = loadWtA(owo + (nt0 + n) * 16u, UC); qw[s][n][1] = loadWtA(owo + 16u * UC + (nt0 + n) * 16u, UC); } }
#define USE_STEP(s, h) { [unroll] for (uint n = 0u; n < uint(N_PER_WG); ++n) \
            acc[n] = matrixMultiplyAdd(qw[s][n][1], qo[s][1], matrixMultiplyAdd(qw[s][n][0], qo[s][0], acc[n])); }
        STEPS(NH, QUEUE_O)
#undef LOAD_STEP
#undef USE_STEP
    }
#if KIND == 2
    const uint offX0 = OFF_XY_H(nWin);
    [unroll] for (uint ni = 0u; ni < uint(N_PER_WG); ++ni) {
        const MatH x0_i = loadScrMat(scrTileOff(offX0, wi, NT, nt0 + ni, tok, ch0));
        storeScrMat(scrTileOff(offMM, wi, NT, nt0 + ni, tok, ch0), haccAdd(toHalfAcc(acc[ni]), x0_i));
    }
#else
    const int ty = Y0 + int(tok >> 3), tx = X0 + int(tok & 7u);
    const uint src = uint(mirror(ty, pH) * pW + mirror(tx, pW)) * UC;
    [unroll] for (uint ni = 0u; ni < uint(N_PER_WG); ++ni) {
        const MatH x0_i = loadU4Mat(inb_b.Load4((src + (nt0 + ni) * 16u + ch0) * 2u));
        storeScrMat(scrTileOff(offMM, wi, NT, nt0 + ni, tok, ch0), haccAdd(toHalfAcc(acc[ni]), x0_i));
    }
#endif

#elif K_SPLIT_PHASE == 3
    // Phase 3: MLP fc1 + GELU -> GA (at offAO), z = 0 .. (C/8)/CH_PER_WG - 1
    const uint mt = lid.x >> 5, tok = 16u * mt + row;
    const uint chBase = z * uint(CH_PER_WG);
    const uint offMM = OFF_XN_H(nWin), offGA = OFF_AO_H(nWin);
    MatF H0[CH_PER_WG], H1[CH_PER_WG];
    [unroll] for (uint c_ = 0u; c_ < uint(CH_PER_WG); ++c_) {
        const uint ob1 = WEIGHT_OFFSET(45u + 3u * (chBase + c_));
        H0[c_] = loadBiasT_Acc(ob1);
        H1[c_] = loadBiasT_Acc(ob1 + 16u);
    }
    {
        MatH qm[QUEUE_F], qw[QUEUE_F][CH_PER_WG][2];
#define LOAD_STEP(s, k) qm[s] = loadScrMat(scrTileOff(offMM, wi, NT, k, tok, ch0)); \
        { [unroll] for (uint c = 0u; c < uint(CH_PER_WG); ++c) { const uint ow1 = WEIGHT_OFFSET(44u + 3u * (chBase + c)); \
            qw[s][c][0] = loadWtA(ow1 + (k) * 512u, 32u); qw[s][c][1] = loadWtA(ow1 + (k) * 512u + 16u, 32u); } }
#define USE_STEP(s, k) { [unroll] for (uint c = 0u; c < uint(CH_PER_WG); ++c) { \
            H0[c] = matrixMultiplyAdd(qw[s][c][0], qm[s], H0[c]); H1[c] = matrixMultiplyAdd(qw[s][c][1], qm[s], H1[c]); } }
        STEPS(NT, QUEUE_F)
#undef LOAD_STEP
#undef USE_STEP
    }
    [unroll] for (uint c_ = 0u; c_ < uint(CH_PER_WG); ++c_) {
        const MatH h0h = toHalfAcc(H0[c_]), h1h = toHalfAcc(H1[c_]);
        const MatH ga0 = packM(gelu4(mLo4(h0h)), gelu4(mHi4(h0h)));
        const MatH ga1 = packM(gelu4(mLo4(h1h)), gelu4(mHi4(h1h)));
        storeScrMat(scrTileOff(offGA, wi, (UC / 8u) * 2u, (chBase + c_) * 2u + 0u, tok, ch0), ga0);
        storeScrMat(scrTileOff(offGA, wi, (UC / 8u) * 2u, (chBase + c_) * 2u + 1u, tok, ch0), ga1);
    }

#elif K_SPLIT_PHASE == 4
    // Phase 4: MLP fc2 + (MM + b2) -> out0_b (KIND!=1) or out1_b + Y (KIND==1), z = 0 .. NT/N_PER_WG - 1
    const uint mt = lid.x >> 5, tok = 16u * mt + row;
    const uint nt0 = uint(N_PER_WG) * z;
    const uint offMM = OFF_XN_H(nWin), offGA = OFF_AO_H(nWin);
    MatF acc[N_PER_WG];
    [unroll] for (uint ni = 0u; ni < uint(N_PER_WG); ++ni) {
        const MatH mmi = loadScrMat(scrTileOff(offMM, wi, NT, nt0 + ni, tok, ch0));
        acc[ni] = haccAdd(mmi, toHalfAcc(loadBiasT_Acc(WEIGHT_OFFSET(3) + (nt0 + ni) * 16u)));
    }
    {
        MatH qg[QUEUE_G][2], qw[QUEUE_G][N_PER_WG][2];
#define LOAD_STEP(s, h) { const uint ow2 = WEIGHT_OFFSET(46u + 3u * (h)); \
        qg[s][0] = loadScrMat(scrTileOff(offGA, wi, (UC / 8u) * 2u, (h) * 2u + 0u, tok, ch0)); \
        qg[s][1] = loadScrMat(scrTileOff(offGA, wi, (UC / 8u) * 2u, (h) * 2u + 1u, tok, ch0)); \
        [unroll] for (uint n = 0u; n < uint(N_PER_WG); ++n) { \
            qw[s][n][0] = loadWtA(ow2 + (nt0 + n) * 16u, UC); qw[s][n][1] = loadWtA(ow2 + 16u * UC + (nt0 + n) * 16u, UC); } }
#define USE_STEP(s, h) { [unroll] for (uint n = 0u; n < uint(N_PER_WG); ++n) \
            acc[n] = matrixMultiplyAdd(qw[s][n][1], qg[s][1], matrixMultiplyAdd(qw[s][n][0], qg[s][0], acc[n])); }
        STEPS(UC / 8u, QUEUE_G)
#undef LOAD_STEP
#undef USE_STEP
    }
    const int ty = Y0 + int(tok >> 3), tx = X0 + int(tok & 7u);
    const bool inside = ty >= 0 && ty < pH && tx >= 0 && tx < pW;
    const uint dst = uint(ty * pW + tx);
#if KIND == 1
    const uint offY = OFF_XY_H(nWin);
    [unroll] for (uint ni = 0u; ni < uint(N_PER_WG); ++ni) {
        const MatH ahi = toHalfAcc(acc[ni]);
        if (inside)
            out1_b.Store4((dst * UC + (nt0 + ni) * 16u + ch0) * 2u, uint4(ahi.reg[0], ahi.reg[1], ahi.reg[2], ahi.reg[3]));
        storeScrMat(scrTileOff(offY, wi, NT, nt0 + ni, tok, ch0), ahi);
    }
#else
    MatH ah[N_PER_WG];
    // Cross-lane identity guard prevents AMD's backend from sinking WMMA under divergent `if (inside)`
    // (WMMA requires uniform full-wave EXEC=0xFFFFFFFF on horizontally-clipped boundary windows).
    [unroll] for (uint ni = 0u; ni < uint(N_PER_WG); ++ni) {
        ah[ni] = toHalfAcc(acc[ni]);
        ah[ni].reg[0] = subgroupShuffleXor(subgroupShuffleXor(ah[ni].reg[0], 16u), 16u);
    }
    if (inside) {
        [unroll] for (uint ni = 0u; ni < uint(N_PER_WG); ++ni)
            out0_b.Store4((dst * UC + (nt0 + ni) * 16u + ch0) * 2u, uint4(ah[ni].reg[0], ah[ni].reg[1], ah[ni].reg[2], ah[ni].reg[3]));
    }
#endif

#elif K_SPLIT_PHASE == 5
    // Phase 5 (KIND==1 only): Patch merge Y -> out0_b, 1 Wave32 (16 merged tokens), z = 0 .. MERGE_N/32 - 1
    const uint MN = uint(MERGE_N);
    const uint n0 = 2u * z, n1 = n0 + 1u;
    const uint offY = OFF_XY_H(nWin);
    MatF mg0 = loadBiasT_Acc(WEIGHT_OFFSET(105) + n0 * 16u);
    MatF mg1 = loadBiasT_Acc(WEIGHT_OFFSET(105) + n1 * 16u);
    const uint ry = row >> 2, rx = row & 3u;
    {
        MatH qb[QUEUE_M], qw[QUEUE_M][2];
        // step k: tile k % NT of the patch's token k / NT
#define LOAD_STEP(s, k) qb[s] = loadScrMat(scrTileOff(offY, wi, NT, (k) % NT, (ry * 2u + (((k) / NT) >> 1)) * 8u + (rx * 2u + (((k) / NT) & 1u)), ch0)); \
        qw[s][0] = loadWtA(WEIGHT_OFFSET(104) + (k) * 16u * MN + n0 * 16u, MN); qw[s][1] = loadWtA(WEIGHT_OFFSET(104) + (k) * 16u * MN + n1 * 16u, MN);
#define USE_STEP(s, k) mg0 = matrixMultiplyAdd(qw[s][0], qb[s], mg0); mg1 = matrixMultiplyAdd(qw[s][1], qb[s], mg1);
        STEPS(4u * NT, QUEUE_M)
#undef LOAD_STEP
#undef USE_STEP
    }
    const int ym = tdiv2(Y0) + int(ry), xm = tdiv2(X0) + int(rx);
    if (ym >= 0 && ym < pH / 2 && xm >= 0 && xm < pW / 2) {
        const uint ob = uint(ym * (pW / 2) + xm) * uint(XC);
        const MatH mh0 = toHalfAcc(mg0), mh1 = toHalfAcc(mg1);
        const uint c0 = n0 * 16u + ch0, c1 = n1 * 16u + ch0;
        if (c0 + 8u <= uint(XC)) out0_b.Store4((ob + c0) * 2u, uint4(mh0.reg[0], mh0.reg[1], mh0.reg[2], mh0.reg[3]));
        else if (c0 + 4u <= uint(XC)) out0_b.Store2((ob + c0) * 2u, uint2(mh0.reg[0], mh0.reg[1]));
        if (c1 + 8u <= uint(XC)) out0_b.Store4((ob + c1) * 2u, uint4(mh1.reg[0], mh1.reg[1], mh1.reg[2], mh1.reg[3]));
        else if (c1 + 4u <= uint(XC)) out0_b.Store2((ob + c1) * 2u, uint2(mh1.reg[0], mh1.reg[1]));
    }
#endif
}
