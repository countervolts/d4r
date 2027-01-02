// Transposed W^T x X^T layer kernel for Preset K (gfx1200 Wave32, D3D12).
// Reads weights_d3d12.bin directly (16x16 weight tiles are already W^T in row-major order).
// MatrixB16 / MatrixAcc16 / MatrixAcc32 share the same lane->(chan, tok) mapping on gfx1200:
//   lane l (0..31): row_tok = l & 15, half hf = l >> 4
//   MatrixAcc16 / MatrixB16: chan (8*hf + 2*j + k, tok = row_tok) in reg[j] (j=0..3)
//   MatrixAcc32:             chan (8*hf + i, tok = row_tok) in reg[i] (i=0..7)
//   MatrixA16 (W^T):         (out_chan = row_tok, in_chan = 8*hf + 2*j + k) in reg[j]
// K_LEAN (enc0, dec0): what their weights allow (compile_k.py fold_ends) and packed 16-bit arithmetic between the products.
// Keeps X0 -> RMSNorm1 -> Q/O -> S -> softmax -> P -> O -> M -> H -> GELU -> GA -> output in registers,
// eliminating intermediate LDS round-trips for the layer intermediates.

#include "dialect_hlsl.h"
#ifndef PADT
#define PADT 4
#endif
#ifndef TPW
#define TPW 1
#endif
#ifndef PREFETCH_K
#define PREFETCH_K (C / 16)
#endif
#ifndef PREFETCH_N
#define PREFETCH_N (C / 16)
#endif

// K_CHAIN: no barrier before or after this layer where the runtime says so; its windows wait for the previous layer's
// (flow.hlsli). The eight words follow the tensor offsets.
#if K_CHAIN
#define K_COHERENT globallycoherent
struct LayerConstants { int4 shape; uint4 offsets[27]; uint4 flow[2]; };
#else
#define K_COHERENT
struct LayerConstants { int4 shape; uint4 offsets[27]; };
#endif
ConstantBuffer<LayerConstants> layerConstants : register(b0);
#define pW layerConstants.shape.x
#define pH layerConstants.shape.y
#define pSx layerConstants.shape.z
#define pSy layerConstants.shape.w
#define WEIGHT_OFFSET(i) layerConstants.offsets[(i) / 4u][(i) % 4u]

ByteAddressBuffer wb_w : register(t1);
K_COHERENT RWByteAddressBuffer inb_b : register(u2);
K_COHERENT RWByteAddressBuffer skb_b : register(u3);
K_COHERENT RWByteAddressBuffer out0_b : register(u4);
#if HEAD && D4R_DEC0_TOKOUT
RWTexture2D<float4> tokOut : register(u5);
#else
K_COHERENT RWByteAddressBuffer out1_b : register(u5);
#endif
#if K_CHAIN
globallycoherent RWByteAddressBuffer flowFlags : register(u6);
#define FLOW_FLAGS flowFlags
#define FLOW_WORD(i) layerConstants.flow[(i) / 4u][(i) % 4u]
#define FLOW_W pW
#define FLOW_H pH
#define FLOW_PIECES
#include "flow.hlsli"
#endif

#define SQ (32 + PADT)
#define SV (64 + PADT)
#if POSATTN
#define NREG_K 0
#define VSH_OFF 0u
#else
#define NREG_K 1
#define VSH_OFF (64u * uint(SQ))
#endif
#define KV_WORDS ((NREG_K * 64 * SQ + 32 * SV) / 2)
#define MAX2(a, b) ((a) > (b) ? (a) : (b))

#if EMBED
#define SEM 24u
#define EMB_WORDS ((64 * 24) / 2)
#else
#define EMB_WORDS 0
#endif

#if KIND == 2
#ifndef SLO_PAD
#define SLO_PAD 8
#endif
#ifndef S4_PAD
#define S4_PAD 4
#endif
#define SLO_C (XC + SLO_PAD)
#define S4_C (4 * C + S4_PAD)
#define SLO uint(SLO_C)
#define S4 uint(S4_C)
#define ALT_WORDS MAX2(EMB_WORDS, (16 * SLO_C + 16 * S4_C) / 2)
#elif KIND == 1
#ifndef S4_PAD
#define S4_PAD 4
#endif
#define S4_C (4 * C + S4_PAD)
#define SMG_C (MERGE_N + 8)
#define S4 uint(S4_C)
#define SMG uint(SMG_C)
#define ALT_WORDS MAX2(EMB_WORDS, MAX2(16 * S4_C, 16 * SMG_C) / 2)
#else
#define ALT_WORDS EMB_WORDS
#endif

#if HEAD
#define HEAD_WORDS ((64 * 40) / 2)
#else
#define HEAD_WORDS 0
#endif

#define D4R_WMMA_SHARED_WORDS MAX2(KV_WORDS, MAX2(ALT_WORDS, HEAD_WORDS))
static const uint UC = uint(C), NT = uint(C) / 16u, HC = uint(C) / 2u;
#include "coopmat_ags.hlsli"
#include "layer_k_fast.hlsli"

f16vec4 unpackFloat2x16_4(uint a, uint b) { return f16vec4(unpackFloat2x16(a), unpackFloat2x16(b)); }
typedef Matrix16 MatF;
typedef Matrix16 MatH;

Matrix16 loadU4Mat(uint4 v) {
    Matrix16 m;
    m.reg[0] = v.x; m.reg[1] = v.y; m.reg[2] = v.z; m.reg[3] = v.w;
    [unroll] for (uint i = 4; i < 8; ++i) m.reg[i] = 0u;
    return m;
}
#if K_DIRECT_LOAD && D4R_ACCUMULATE_F16
#define loadWtA(offH, strideH) loadU4Mat(wb_w.Load4(((offH) + row * (strideH) + ch0) * 2u))
#define loadRawB_CMJ(offH, strideH) loadU4Mat(wb_w.Load4(((offH) + row * (strideH) + ch0) * 2u))
#define loadBiasT_Acc(offH) loadU4Mat(wb_w.Load4(((offH) + ch0) * 2u))
#define loadRawT_AccCMJ(offH, strideH) loadU4Mat(wb_w.Load4(((offH) + row * (strideH) + ch0) * 2u))
#else
Matrix16 loadWtA(uint offH, uint strideH) { return matrixLoad(MatrixA16, wb_w, offH * 2u, strideH * 2u); }
Matrix16 loadRawB_CMJ(uint offH, uint strideH) { return matrixLoad(MatrixB16 | 0x80u, wb_w, offH * 2u, strideH * 2u); }
Matrix16 loadBiasT_Acc(uint offH) {
    return matrixConvert(MatrixAcc16, D4rAccumulatorType, matrixLoad(MatrixAcc16 | 0x80u, wb_w, offH * 2u, 0u));
}
Matrix16 loadRawT_AccCMJ(uint offH, uint strideH) {
    return matrixConvert(MatrixAcc16, D4rAccumulatorType, matrixLoad(MatrixAcc16 | 0x80u, wb_w, offH * 2u, strideH * 2u));
}
#endif
Matrix16 loadRawA_CMJ(uint offH, uint strideH) { return matrixLoad(MatrixA16 | 0x80u, wb_w, offH * 2u, strideH * 2u); }

MatH toHalfAcc(MatF m) {
#if D4R_ACCUMULATE_F16
    return m;
#else
    return matrixConvert(MatrixAcc32, MatrixAcc16, m);
#endif
}
MatF toAccF(MatH h) {
#if D4R_ACCUMULATE_F16
    return h;
#else
    return matrixConvert(MatrixAcc16, MatrixAcc32, h);
#endif
}
MatH haccZero() { return matrixFill(MatrixAcc16, 0u); }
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
#if K_LEAN      // (a sum of two binary16 rounds the same through binary32)
    return add16(a, b);
#elif K_NATIVE_F32_HADD && D4R_ACCUMULATE_F16 && D4R_NATIVE_HALF
    return packM(f16vec4(vec4(mLo4(a)) + vec4(mLo4(b))), f16vec4(vec4(mHi4(a)) + vec4(mHi4(b))));
#elif D4R_AGS_ELEMENTWISE_ADD && D4R_ACCUMULATE_F16
    return matrixAdd(MatrixAcc16, a, b);
#else
    Matrix16 a32 = matrixConvert(MatrixAcc16, MatrixAcc32, a);
    Matrix16 b32 = matrixConvert(MatrixAcc16, MatrixAcc32, b);
    Matrix16 r;
    [unroll] for (uint i = 0; i < 8; ++i) r.reg[i] = asuint(d4rRne16(asfloat(a32.reg[i]) + asfloat(b32.reg[i])));
    return matrixConvert(MatrixAcc32, MatrixAcc16, r);
#endif
}

void storeK_LDS(MatH m, uint offH, uint strideH) {
    matrixSharedStore(MatrixAcc16 | 0x80u, offH >> 1u, strideH >> 1u, m);
}
MatH loadK_A(uint offH, uint strideH) { return matrixSharedLoad(MatrixA16, offH >> 1u, strideH >> 1u); }
MatH loadVT_A(uint offH, uint strideH) { return matrixSharedLoad(MatrixA16, offH >> 1u, strideH >> 1u); }
#define loadB_LDS(offH, strideH) matrixSharedLoad(MatrixB16 | 0x80u, (offH) >> 1u, (strideH) >> 1u)
#define storeEx_LDS(offH, strideH, m) matrixSharedStore(MatrixAcc16 | 0x80u, (offH) >> 1u, (strideH) >> 1u, (m))
void storeVT_LDS(MatH m, uint offH, uint strideH) {
    matrixSharedStore(MatrixAcc16, offH >> 1u, strideH >> 1u, m);
}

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

MatH relu(MatH x) {
    [unroll] for (uint i = 0; i < 4; ++i) x.reg[i] = bits(max(halves(x.reg[i]), float16_t(0.0)));
    return x;
}

#define SYNC GroupMemoryBarrierWithGroupSync();

[WaveSize(32)] [numthreads(128 / TPW, 1, 1)]
void d4r_entry(uint3 lid : SV_GroupThreadID, uint3 wgid : SV_GroupID) {
#if K_LEAN
    const uint mt0 = WaveReadLaneFirst(lid.x >> 5) * uint(TPW), lane = lid.x & 31u;
#else
    const uint mt0 = (lid.x >> 5) * uint(TPW), lane = lid.x & 31u;
#endif
    const uint row = lane & 15u, hf = lane >> 4;
    const uint ch0 = hf * 8u;
#if K_CHAIN
    wgid.xy += flowFrom;
#endif
    const int X0 = 8 * int(wgid.x) - pSx, Y0 = 8 * int(wgid.y) - pSy;
#if K_CHAIN
    flowWait(lid.x, X0, Y0);
#endif

#define FORW [unroll] for (uint w = 0u; w < uint(TPW); ++w)
#define WINV const uint mt = mt0 + w, tok = 16u * mt + row; const int ty = Y0 + int(tok >> 3), tx = X0 + int(tok & 7u);
#if TPW == 1
#define TILES
#define TILE
#else
#define TILES [TPW]
#define TILE [w]
#endif

    MatF acc_ TILES[C / 16];
    MatH res_ TILES[C / 16];
    MatH xn_  TILES[C / 16];
#define acc acc_ TILE
#define residual res_ TILE
#define xn xn_ TILE

#if K_LEAN
    // at32: the place in the picture of the lane's token of each tile, mirrored into it, in units of 32 bytes. In a window that lies in the
    // picture (whole) no token is mirrored or left out
    const uint none = UNKNOWN_ZERO(wgid), ownHalf = hf * 16u + none;
    const bool whole = X0 >= 0 && Y0 >= 0 && X0 + 8 <= pW && Y0 + 8 <= pH;
    uint at32_ TILES;
#define at32 at32_ TILE
    [branch] if (whole) { FORW { at32 = MAD24(8u, pW, 2u, (lane & 7u) * 32u) + 32u * uint((Y0 + 2 * int(mt0 + w)) * pW + X0); } }
    else { FORW { WINV at32 = 32u * uint(mirror(ty, pH) * pW + mirror(tx, pW)); } }
    // the lane's place among the window's 2x2 groups of tokens in shared memory, in words
    const uint ownGroup = ((row >> 1) & 3u) * (S4 / 2u) + ((row >> 3) * 2u + (row & 1u)) * (UC / 2u) + hf * 4u;
#define GROUP_AT(mt) (ownGroup + 2u * S4 * (mt))
    // and its token at half the resolution, in bytes (sizes and shifts are even)
    const int W2 = pW >> 1, H2 = pH >> 1, X2 = X0 >> 1, Y2 = Y0 >> 1;
#define LOW_AT (MAD24(12u, uint(W2) * (uint(XC) / 32u), 4u, (lane & 3u) * (uint(XC) * 2u)) + uint(Y2 * W2 + X2) * (uint(XC) * 2u))
#endif

    // ---- 1. Input embed / patch-expand + skip / token load ----
#if EMBED
    {
#if K_CLEAN_K1
        MatH embA[C / 16];
        MatF embB[C / 16];
        [unroll] for (uint nt = 0u; nt < NT; ++nt) {
            embA[nt] = loadWtA(WEIGHT_OFFSET(106) + nt * 16u, UC);
            embB[nt] = loadBiasT_Acc(WEIGHT_OFFSET(107) + nt * 16u);
        }
        FORW {
            WINV
#if K_LEAN
            const MatH b = loadU4Mat(inb_b.Load4(at32 + ownHalf));
#else
            const uint src = uint(mirror(ty, pH) * pW + mirror(tx, pW)) * 16u + ch0;
            const MatH b = loadU4Mat(inb_b.Load4(src * 2u));
#endif
            [unroll] for (uint nt = 0u; nt < NT; ++nt) {
                const MatH rh = toHalfAcc(matrixMultiplyAdd(embA[nt], b, embB[nt]));
#if K_LEAN
                residual[nt] = relu(rh);
#else
                residual[nt] = packM(max(mLo4(rh), f16vec4(0.0)), max(mHi4(rh), f16vec4(0.0)));
#endif
            }
        }
#else
        FORW {
            WINV
            const uint src = uint(mirror(ty, pH) * pW + mirror(tx, pW)) * 16u + ch0;
            const uint4 v = inb_b.Load4(src * 2u);
            const uint w_ = (tok * SEM + ch0) >> 1u;
            matrixShared[w_] = v.x; matrixShared[w_+1u] = v.y; matrixShared[w_+2u] = v.z; matrixShared[w_+3u] = v.w;
        }
        FORW {
            WINV
            MatH b = matrixSharedLoad(MatrixB16 | 0x80u, (mt * 16u * SEM) >> 1u, SEM >> 1u);
            [unroll] for (uint nt = 0u; nt < NT; ++nt) {
                MatH a = loadWtA(WEIGHT_OFFSET(106) + nt * 16u, UC);
                const MatH rh = toHalfAcc(matrixMultiplyAdd(a, b, loadBiasT_Acc(WEIGHT_OFFSET(107) + nt * 16u)));
                residual[nt] = packM(max(mLo4(rh), f16vec4(0.0)), max(mHi4(rh), f16vec4(0.0)));
            }
        }
        SYNC
#endif
    }
#elif KIND == 2
    {
        const uint part = uint(XC) / 8u;
#if K_LEAN      // (part is a multiple of eight)
        uint src;
        [branch] if (whole) src = LOW_AT;
        else src = uint(mirror(Y2 + int(row >> 2), H2) * W2 + mirror(X2 + int(row & 3u), W2)) * (uint(XC) * 2u);
        src += hf * (part * 2u) + none;
        const uint lowAt = row * (SLO / 2u) + hf * (part / 2u);
        FORW {
            const uint mt = mt0 + w;
            [unroll] for (uint j = 0u; j < part; j += 8u) {
                const uint4 v = inb_b.Load4(src + mt * (part * 4u) + j * 2u);
                const uint w_ = lowAt + mt * part + j / 2u;
                matrixShared[w_] = v.x; matrixShared[w_+1u] = v.y; matrixShared[w_+2u] = v.z; matrixShared[w_+3u] = v.w;
            }
        }
#else
        const int W2 = pW / 2, H2 = pH / 2;
        const uint src = uint(mirror(tdiv2(Y0) + int(row >> 2), H2) * W2 + mirror(tdiv2(X0) + int(row & 3u), W2)) * uint(XC);
        FORW {
            WINV
            const uint c0 = (mt * 2u + hf) * part;
            for (uint j = 0u; j < (part & ~7u); j += 8u) {
                const uint4 v = inb_b.Load4((src + c0 + j) * 2u);
                const uint w_ = (row * SLO + c0 + j) >> 1u;
                matrixShared[w_] = v.x; matrixShared[w_+1u] = v.y; matrixShared[w_+2u] = v.z; matrixShared[w_+3u] = v.w;
            }
            if ((part & 4u) != 0u) {
                const uint2 v = inb_b.Load2((src + c0 + (part & ~7u)) * 2u);
                const uint w_ = (row * SLO + c0 + (part & ~7u)) >> 1u;
                matrixShared[w_] = v.x; matrixShared[w_+1u] = v.y;
            }
        }
#endif
        SYNC
        const uint eBase = 16u * SLO;
        FORW {
            WINV
            MatF ex[C / 16];
            [unroll] for (uint nt = 0u; nt < NT; ++nt) ex[nt] = loadBiasT_Acc(WEIGHT_OFFSET(105) + mt * UC + nt * 16u);
            for (uint kt = 0u; kt < uint(XC) / 16u; ++kt) {
                MatH b = loadB_LDS(kt * 16u, SLO);
                [unroll] for (uint nt = 0u; nt < NT; ++nt) {
                    MatH a = loadWtA(WEIGHT_OFFSET(104) + kt * 16u * 4u * UC + mt * UC + nt * 16u, 4u * UC);
                    ex[nt] = matrixMultiplyAdd(a, b, ex[nt]);
                }
            }
            [unroll] for (uint nt = 0u; nt < NT; ++nt)
#if K_LEAN
                matrixSharedStore(MatrixAcc16 | 0x80u, mt * (UC / 2u) + eBase / 2u + nt * 8u, S4 / 2u, ex[nt]);
#else
                storeEx_LDS(eBase + mt * UC + nt * 16u, S4, toHalfAcc(ex[nt]));
#endif
        }
        SYNC
        FORW {
            WINV
#if K_LEAN
            const uint sk = at32 * (UC / 16u) + ownHalf;
#else
            const uint ly = (tok >> 3) >> 1, lx = (tok & 7u) >> 1, q = ((tok >> 3) & 1u) * 2u + (tok & 1u);
            const uint sk = uint(mirror(ty, pH) * pW + mirror(tx, pW)) * UC;
#endif
            [unroll] for (uint nt = 0u; nt < NT; ++nt) {
#if K_LEAN
                const uint4 sv = skb_b.Load4(sk + nt * 32u);
                const uint ew = GROUP_AT(mt) + eBase / 2u + nt * 8u;
#else
                const uint4 sv = skb_b.Load4((sk + nt * 16u + ch0) * 2u);
                const uint ew = (eBase + (ly * 4u + lx) * S4 + q * UC + nt * 16u + ch0) >> 1u;
#endif
                const f16vec4 s0 = f16vec4(unpackFloat2x16(sv.x), unpackFloat2x16(sv.y));
                const f16vec4 s1 = f16vec4(unpackFloat2x16(sv.z), unpackFloat2x16(sv.w));
                const f16vec4 e0 = f16vec4(unpackFloat2x16(matrixShared[ew]), unpackFloat2x16(matrixShared[ew + 1u]));
                const f16vec4 e1 = f16vec4(unpackFloat2x16(matrixShared[ew + 2u]), unpackFloat2x16(matrixShared[ew + 3u]));
                residual[nt] = packM(e0 + s0, e1 + s1);
            }
        }
#if !K_CLEAN_K1
        SYNC
#endif
    }
#else
    FORW {
        WINV
        const uint src = uint(mirror(ty, pH) * pW + mirror(tx, pW)) * UC;
        [unroll] for (uint nt = 0u; nt < NT; ++nt) {
            const uint4 v = inb_b.Load4((src + nt * 16u + ch0) * 2u);
            MatH xh; xh.reg[0] = v.x; xh.reg[1] = v.y; xh.reg[2] = v.z; xh.reg[3] = v.w;
            [unroll] for (uint k_ = 4; k_ < 8; ++k_) xh.reg[k_] = 0u;
            residual[nt] = xh;
        }
    }
#endif

    // ---- 2. RMSNorm1 + init acc = bias_o ----
    FORW {
#if K_LEAN
        // the squares of the lane's own half, two numbers an instruction (v_dot2_f32_f16), and its neighbour's sum
        float sq[4] = { 0.0, 0.0, 0.0, 0.0 };
        [unroll] for (uint nq = 0u; nq < NT; ++nq) [unroll] for (uint i = 0u; i < 4u; ++i) { const float16_t2 v = halves(residual[nq].reg[i]); sq[i] = dot2add(v, v, sq[i]); }
        float s = (sq[0] + sq[1]) + (sq[2] + sq[3]);
#else
        precise vec4 s4L = vec4(0.0), s4R = vec4(0.0);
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
        precise float s = (hf == 0u) ? (((s4L.x + s4L.y) + s4L.z) + s4L.w) : (((s4R.x + s4R.y) + s4R.z) + s4R.w);
#endif
        s += subgroupShuffleXor(s, 16u);
        const float16_t r = float16_t(inversesqrt(float(float16_t(s))));
#if K_LEAN
        const MatH factor = filled(bits(float16_t2(r, r)));
#endif
        [unroll] for (uint nt = 0u; nt < NT; ++nt) {
#if K_LEAN      // (shared memory takes a token's numbers one by one: the driver would work half of a packed product out twice)
            xn[nt] = mul16(residual[nt], factor);
#else
            xn[nt] = packM(mLo4(residual[nt]) * r, mHi4(residual[nt]) * r);
#endif
            acc[nt] = loadBiasT_Acc(WEIGHT_OFFSET(1) + nt * 16u);
        }
    }

    // ---- 3. Attention (Q, S, P, O in registers; K/V shared across window in LDS) ----
#if K_WVO_SCALED && POSATTN && C == 32
    // K_LEAN: W_VO = W_V @ W_O as it is, straight into the sum.
    // Opt-in D4R_K_WVO_SCALED=1: pre-fused W_VO = (W_V @ W_O) * 0.125 (max|w| < 1.0, HDR-safe).
    // Eliminates per-head V projection + LDS round-trip; scales attention delta by 8.0 in f32 + bias_o.
    {
#if K_CLEAN_K1 && KIND == 2
        SYNC
#endif
        FORW { WINV
#if K_LEAN
            matrixSharedStore(MatrixAcc16, mt * 8u + VSH_OFF / 2u, SV / 2u, xn[0]);
            matrixSharedStore(MatrixAcc16, mt * 8u + VSH_OFF / 2u + 8u * SV, SV / 2u, xn[1]);
#else
            storeVT_LDS(xn[0], VSH_OFF + 0u * SV + mt * 16u, SV);
            storeVT_LDS(xn[1], VSH_OFF + 16u * SV + mt * 16u, SV);
#endif
        }
        SYNC
#if !K_LEAN
        MatH ad_ TILES[2];
        FORW { ad_ TILE[0] = haccZero(); ad_ TILE[1] = haccZero(); }
#endif
        for (uint h = 0u; h < uint(NH); ++h) {
            const uint otab = WEIGHT_OFFSET(7u + 5u * h), owo = WEIGHT_OFFSET(8u + 5u * h);
            MatH OA0 TILES, OA1 TILES;
            FORW {
                WINV
                MatF o0 = accZero(), o1 = accZero();
                for (uint k2 = 0u; k2 < 4u; k2 += 2u) {
                    MatH pb0 = loadRawB_CMJ(otab + mt * 1024u + k2 * 16u, 64u);
                    MatH pb1 = loadRawB_CMJ(otab + mt * 1024u + (k2 + 1u) * 16u, 64u);
                    MatH v00 = loadVT_A(VSH_OFF + 0u  * SV + k2 * 16u, SV);
                    MatH v10 = loadVT_A(VSH_OFF + 16u * SV + k2 * 16u, SV);
                    o0 = matrixMultiplyAdd(v00, pb0, o0); o1 = matrixMultiplyAdd(v10, pb0, o1);
                    MatH v01 = loadVT_A(VSH_OFF + 0u  * SV + (k2 + 1u) * 16u, SV);
                    MatH v11 = loadVT_A(VSH_OFF + 16u * SV + (k2 + 1u) * 16u, SV);
                    o0 = matrixMultiplyAdd(v01, pb1, o0); o1 = matrixMultiplyAdd(v11, pb1, o1);
                }
                OA0 TILE = toHalfAcc(o0); OA1 TILE = toHalfAcc(o1);
            }
            MatH a0[2], a1[2];
            [unroll] for (uint i = 0u; i < 2u; ++i) {
                a0[i] = loadWtA(owo + i * 16u, UC);
                a1[i] = loadWtA(owo + 16u * UC + i * 16u, UC);
            }
            FORW { [unroll] for (uint i = 0u; i < 2u; ++i) {
#if K_LEAN      // (the fused matrices as they are)
                acc[i] = matrixMultiplyAdd(a1[i], OA1 TILE, matrixMultiplyAdd(a0[i], OA0 TILE, acc[i]));
#else
                ad_ TILE[i] = matrixMultiplyAdd(a1[i], OA1 TILE, matrixMultiplyAdd(a0[i], OA0 TILE, ad_ TILE[i]));
#endif
            } }
        }
#if !K_LEAN
        FORW { [unroll] for (uint i = 0u; i < 2u; ++i) {
            const vec4 rlo = vec4(mLo4(ad_ TILE[i])) * 8.0 + vec4(mLo4(acc[i]));
            const vec4 rhi = vec4(mHi4(ad_ TILE[i])) * 8.0 + vec4(mHi4(acc[i]));
            acc[i] = packM(f16vec4(rlo), f16vec4(rhi));
        } }
#endif
#if KIND == 1
        SYNC
#endif
    }
#else
    for (uint h = 0u; h < uint(NH); ++h) {
        const uint otab = WEIGHT_OFFSET(7u + 5u * h), owo = WEIGHT_OFFSET(8u + 5u * h);
#if !POSATTN
        MatH QA TILES[2];
        {
            MatF p0 TILES, p1 TILES;
            FORW { p0 TILE = accZero(); p1 TILE = accZero(); }
            for (uint kt = 0u; kt < NT; kt += uint(PREFETCH_K)) {
                MatH aw[2 * PREFETCH_K];
                [unroll] for (uint i = 0u; i < uint(PREFETCH_K) && kt + i < NT; ++i) {
                    aw[2u * i]      = loadWtA(WEIGHT_OFFSET(4u + 5u * h) + (kt + i) * 512u, 32u);
                    aw[2u * i + 1u] = loadWtA(WEIGHT_OFFSET(4u + 5u * h) + (kt + i) * 512u + 16u, 32u);
                }
                FORW { [unroll] for (uint i = 0u; i < uint(PREFETCH_K) && kt + i < NT; ++i) {
                    p0 TILE = matrixMultiplyAdd(aw[2u * i], xn[kt + i], p0 TILE);
                    p1 TILE = matrixMultiplyAdd(aw[2u * i + 1u], xn[kt + i], p1 TILE);
                } }
            }
            FORW { QA TILE[0] = toHalfAcc(p0 TILE); QA TILE[1] = toHalfAcc(p1 TILE); }
        }
        {
            MatF p0 TILES, p1 TILES;
            FORW { p0 TILE = accZero(); p1 TILE = accZero(); }
            for (uint kt = 0u; kt < NT; kt += uint(PREFETCH_K)) {
                MatH aw[2 * PREFETCH_K];
                [unroll] for (uint i = 0u; i < uint(PREFETCH_K) && kt + i < NT; ++i) {
                    aw[2u * i]      = loadWtA(WEIGHT_OFFSET(5u + 5u * h) + (kt + i) * 512u, 32u);
                    aw[2u * i + 1u] = loadWtA(WEIGHT_OFFSET(5u + 5u * h) + (kt + i) * 512u + 16u, 32u);
                }
                FORW { [unroll] for (uint i = 0u; i < uint(PREFETCH_K) && kt + i < NT; ++i) {
                    p0 TILE = matrixMultiplyAdd(aw[2u * i], xn[kt + i], p0 TILE);
                    p1 TILE = matrixMultiplyAdd(aw[2u * i + 1u], xn[kt + i], p1 TILE);
                } }
            }
#if K_CLEAN_K1 && KIND == 2
            if (h == 0u) { SYNC }
#endif
            FORW { WINV
                storeK_LDS(toHalfAcc(p0 TILE), mt * 16u * SQ + 0u, SQ);
                storeK_LDS(toHalfAcc(p1 TILE), mt * 16u * SQ + 16u, SQ);
            }
        }
#endif
        {
            MatF p0 TILES, p1 TILES;
            FORW { p0 TILE = accZero(); p1 TILE = accZero(); }
            for (uint kt = 0u; kt < NT; kt += uint(PREFETCH_K)) {
                MatH aw[2 * PREFETCH_K];
                [unroll] for (uint i = 0u; i < uint(PREFETCH_K) && kt + i < NT; ++i) {
                    aw[2u * i]      = loadWtA(WEIGHT_OFFSET(6u + 5u * h) + (kt + i) * 512u, 32u);
                    aw[2u * i + 1u] = loadWtA(WEIGHT_OFFSET(6u + 5u * h) + (kt + i) * 512u + 16u, 32u);
                }
                FORW { [unroll] for (uint i = 0u; i < uint(PREFETCH_K) && kt + i < NT; ++i) {
                    p0 TILE = matrixMultiplyAdd(aw[2u * i], xn[kt + i], p0 TILE);
                    p1 TILE = matrixMultiplyAdd(aw[2u * i + 1u], xn[kt + i], p1 TILE);
                } }
            }
#if K_CLEAN_K1 && KIND == 2 && POSATTN
            if (h == 0u) { SYNC }
#endif
            FORW { WINV
                storeVT_LDS(toHalfAcc(p0 TILE), VSH_OFF + 0u * SV + mt * 16u, SV);
                storeVT_LDS(toHalfAcc(p1 TILE), VSH_OFF + 16u * SV + mt * 16u, SV);
            }
        }
        SYNC

        MatH OA0 TILES, OA1 TILES;
        FORW {
            WINV
            MatF o0 = accZero(), o1 = accZero();
#if !POSATTN
            MatF st[4];
            [unroll] for (uint kt = 0u; kt < 4u; ++kt) st[kt] = loadRawT_AccCMJ(otab + mt * 1024u + kt * 16u, 64u);
            for (uint kc = 0u; kc < 2u; ++kc) {
#if K_CLEAN_K1
                [unroll] for (uint kt = 0u; kt < 4u; kt += 2u) {
                    MatH k0 = loadK_A(kt * 16u * SQ + kc * 16u, SQ);
                    MatH k1 = loadK_A((kt + 1u) * 16u * SQ + kc * 16u, SQ);
                    st[kt]      = matrixMultiplyAdd(k0, QA TILE[kc], st[kt]);
                    st[kt + 1u] = matrixMultiplyAdd(k1, QA TILE[kc], st[kt + 1u]);
                }
#else
                MatH ka[4];
                [unroll] for (uint kt = 0u; kt < 4u; ++kt) ka[kt] = loadK_A(kt * 16u * SQ + kc * 16u, SQ);
                [unroll] for (uint kt = 0u; kt < 4u; ++kt) st[kt] = matrixMultiplyAdd(ka[kt], QA TILE[kc], st[kt]);
#endif
            }
            f16vec4 e[8];
            vec4 sum = vec4(0.0);
            [unroll] for (uint kt = 0u; kt < 4u; ++kt) {
                const MatH sh = toHalfAcc(st[kt]);
                e[2u * kt]      = softmax_exp4(mLo4(sh)); sum += vec4(e[2u * kt]);
                e[2u * kt + 1u] = softmax_exp4(mHi4(sh)); sum += vec4(e[2u * kt + 1u]);
            }
            float tot = sum.x + sum.y + sum.z + sum.w;
            tot += subgroupShuffleXor(tot, 16u);
            const float16_t rc = float16_t(1.0 / float(float16_t(tot)));
            [unroll] for (uint k2 = 0u; k2 < 4u; k2 += 2u) {
                MatH pb0 = packM(e[2u * k2] * rc, e[2u * k2 + 1u] * rc);
                MatH pb1 = packM(e[2u * k2 + 2u] * rc, e[2u * k2 + 3u] * rc);
#if K_CLEAN_K1
                MatH v00 = loadVT_A(VSH_OFF + 0u  * SV + k2 * 16u, SV);
                MatH v10 = loadVT_A(VSH_OFF + 16u * SV + k2 * 16u, SV);
                o0 = matrixMultiplyAdd(v00, pb0, o0); o1 = matrixMultiplyAdd(v10, pb0, o1);
                MatH v01 = loadVT_A(VSH_OFF + 0u  * SV + (k2 + 1u) * 16u, SV);
                MatH v11 = loadVT_A(VSH_OFF + 16u * SV + (k2 + 1u) * 16u, SV);
                o0 = matrixMultiplyAdd(v01, pb1, o0); o1 = matrixMultiplyAdd(v11, pb1, o1);
#else
                MatH v00 = loadVT_A(VSH_OFF + 0u  * SV + k2 * 16u, SV);
                MatH v10 = loadVT_A(VSH_OFF + 16u * SV + k2 * 16u, SV);
                MatH v01 = loadVT_A(VSH_OFF + 0u  * SV + (k2 + 1u) * 16u, SV);
                MatH v11 = loadVT_A(VSH_OFF + 16u * SV + (k2 + 1u) * 16u, SV);
                o0 = matrixMultiplyAdd(v00, pb0, o0); o1 = matrixMultiplyAdd(v10, pb0, o1);
                o0 = matrixMultiplyAdd(v01, pb1, o0); o1 = matrixMultiplyAdd(v11, pb1, o1);
#endif
            }
#else
            for (uint k2 = 0u; k2 < 4u; k2 += 2u) {
                MatH pb0 = loadRawB_CMJ(otab + mt * 1024u + k2 * 16u, 64u);
                MatH pb1 = loadRawB_CMJ(otab + mt * 1024u + (k2 + 1u) * 16u, 64u);
#if K_CLEAN_K1
                MatH v00 = loadVT_A(VSH_OFF + 0u  * SV + k2 * 16u, SV);
                MatH v10 = loadVT_A(VSH_OFF + 16u * SV + k2 * 16u, SV);
                o0 = matrixMultiplyAdd(v00, pb0, o0); o1 = matrixMultiplyAdd(v10, pb0, o1);
                MatH v01 = loadVT_A(VSH_OFF + 0u  * SV + (k2 + 1u) * 16u, SV);
                MatH v11 = loadVT_A(VSH_OFF + 16u * SV + (k2 + 1u) * 16u, SV);
                o0 = matrixMultiplyAdd(v01, pb1, o0); o1 = matrixMultiplyAdd(v11, pb1, o1);
#else
                MatH v00 = loadVT_A(VSH_OFF + 0u  * SV + k2 * 16u, SV);
                MatH v10 = loadVT_A(VSH_OFF + 16u * SV + k2 * 16u, SV);
                MatH v01 = loadVT_A(VSH_OFF + 0u  * SV + (k2 + 1u) * 16u, SV);
                MatH v11 = loadVT_A(VSH_OFF + 16u * SV + (k2 + 1u) * 16u, SV);
                o0 = matrixMultiplyAdd(v00, pb0, o0); o1 = matrixMultiplyAdd(v10, pb0, o1);
                o0 = matrixMultiplyAdd(v01, pb1, o0); o1 = matrixMultiplyAdd(v11, pb1, o1);
#endif
            }
#endif
            OA0 TILE = toHalfAcc(o0); OA1 TILE = toHalfAcc(o1);
        }

        for (uint n0 = 0u; n0 < NT; n0 += uint(PREFETCH_N)) {
            MatH a0[PREFETCH_N], a1[PREFETCH_N];
            [unroll] for (uint i = 0u; i < uint(PREFETCH_N) && n0 + i < NT; ++i) {
                a0[i] = loadWtA(owo + (n0 + i) * 16u, UC);
                a1[i] = loadWtA(owo + 16u * UC + (n0 + i) * 16u, UC);
            }
            FORW { [unroll] for (uint i = 0u; i < uint(PREFETCH_N) && n0 + i < NT; ++i) {
                acc[n0 + i] = matrixMultiplyAdd(a1[i], OA1 TILE, matrixMultiplyAdd(a0[i], OA0 TILE, acc[n0 + i]));
            } }
        }
#if K_CLEAN_K1 && KIND != 1
        if (h + 1u < uint(NH)) { SYNC }
#else
        SYNC
#endif
    }
#endif

    // ---- 4. Residual + MLP (in registers) ----
#if K_LEAN && HEAD
    // The head's matrix is folded into the MLP's second ones and reduced to the sixteen numbers of a token that the output
    // stage and the token feature read (compile_k.py head16): the layer's own output is never formed.
    MatF ho TILES;
    {
        MatH m_ TILES[C / 16], hw[C / 16];
        [unroll] for (uint n = 0u; n < NT; ++n) hw[n] = loadWtA(WEIGHT_OFFSET(106) + n * 256u, 16u);
        FORW {
            ho TILE = loadBiasT_Acc(WEIGHT_OFFSET(107));
            [unroll] for (uint n = 0u; n < NT; ++n) {
                m_ TILE[n] = haccAdd(acc[n], residual[n]);
                ho TILE = matrixMultiplyAdd(hw[n], m_ TILE[n], ho TILE);
            }
        }
        for (uint ch = 0u; ch < (UC / 8u); ++ch) {
            const uint ow1 = WEIGHT_OFFSET(44u + 3u * ch), ob1 = WEIGHT_OFFSET(45u + 3u * ch), ow2 = WEIGHT_OFFSET(46u + 3u * ch);
            MatH aw[2 * NT], b0 = loadBiasT_Acc(ob1), b1 = loadBiasT_Acc(ob1 + 16u), w2a = loadWtA(ow2, 16u), w2b = loadWtA(ow2 + 256u, 16u);
            [unroll] for (uint i = 0u; i < 2u * NT; ++i) aw[i] = loadWtA(ow1 + (i >> 1) * 512u + (i & 1u) * 16u, 32u);
            FORW {
                MatH h0 = b0, h1 = b1;
                [unroll] for (uint k = 0u; k < NT; ++k) { h0 = matrixMultiplyAdd(aw[2u * k], m_ TILE[k], h0); h1 = matrixMultiplyAdd(aw[2u * k + 1u], m_ TILE[k], h1); }
                ho TILE = matrixMultiplyAdd(w2b, gelu2(h1), matrixMultiplyAdd(w2a, gelu2(h0), ho TILE));
            }
        }
    }
#else
    {
        MatH m_ TILES[C / 16];
#define mm m_ TILE
        FORW {
            [unroll] for (uint nt = 0u; nt < NT; ++nt) {
                const MatH s_ = haccAdd(toHalfAcc(acc[nt]), residual[nt]);
                mm[nt] = s_;
                acc[nt] = toAccF(haccAdd(s_, toHalfAcc(loadBiasT_Acc(WEIGHT_OFFSET(3) + nt * 16u))));
            }
        }

        for (uint ch = 0u; ch < (UC / 8u); ++ch) {
            const uint ow1 = WEIGHT_OFFSET(44u + 3u * ch), ob1 = WEIGHT_OFFSET(45u + 3u * ch), ow2 = WEIGHT_OFFSET(46u + 3u * ch);
            MatF H0 TILES, H1 TILES;
            FORW { H0 TILE = loadBiasT_Acc(ob1); H1 TILE = loadBiasT_Acc(ob1 + 16u); }
            for (uint kt = 0u; kt < NT; kt += uint(PREFETCH_K)) {
                MatH aw[2 * PREFETCH_K];
                [unroll] for (uint i = 0u; i < uint(PREFETCH_K) && kt + i < NT; ++i) {
                    aw[2u * i]      = loadWtA(ow1 + (kt + i) * 512u, 32u);
                    aw[2u * i + 1u] = loadWtA(ow1 + (kt + i) * 512u + 16u, 32u);
                }
                FORW { [unroll] for (uint i = 0u; i < uint(PREFETCH_K) && kt + i < NT; ++i) {
                    H0 TILE = matrixMultiplyAdd(aw[2u * i], mm[kt + i], H0 TILE);
                    H1 TILE = matrixMultiplyAdd(aw[2u * i + 1u], mm[kt + i], H1 TILE);
                } }
            }
            MatH w2a[PREFETCH_N], w2b[PREFETCH_N];
            [unroll] for (uint i = 0u; i < uint(PREFETCH_N) && i < NT; ++i) {
                w2a[i] = loadWtA(ow2 + i * 16u, UC);
                w2b[i] = loadWtA(ow2 + 16u * UC + i * 16u, UC);
            }
            MatH GA0 TILES, GA1 TILES;
            FORW {
                const MatH h0h = toHalfAcc(H0 TILE), h1h = toHalfAcc(H1 TILE);
#if K_LEAN
                GA0 TILE = gelu2(h0h); GA1 TILE = gelu2(h1h);
#else
                GA0 TILE = packM(gelu4(mLo4(h0h)), gelu4(mHi4(h0h)));
                GA1 TILE = packM(gelu4(mLo4(h1h)), gelu4(mHi4(h1h)));
#endif
            }
            FORW { [unroll] for (uint i = 0u; i < uint(PREFETCH_N) && i < NT; ++i) {
                acc[i] = matrixMultiplyAdd(w2b[i], GA1 TILE, matrixMultiplyAdd(w2a[i], GA0 TILE, acc[i]));
            } }
            for (uint n0 = uint(PREFETCH_N); n0 < NT; n0 += uint(PREFETCH_N)) {
                [unroll] for (uint i = 0u; i < uint(PREFETCH_N) && n0 + i < NT; ++i) {
                    w2a[i] = loadWtA(ow2 + (n0 + i) * 16u, UC);
                    w2b[i] = loadWtA(ow2 + 16u * UC + (n0 + i) * 16u, UC);
                }
                FORW { [unroll] for (uint i = 0u; i < uint(PREFETCH_N) && n0 + i < NT; ++i) {
                    acc[n0 + i] = matrixMultiplyAdd(w2b[i], GA1 TILE, matrixMultiplyAdd(w2a[i], GA0 TILE, acc[n0 + i]));
                } }
            }
        }
#undef mm
    }
#endif

    // ---- 5. Outputs ----
#define OUTV const bool inside = ty >= 0 && ty < pH && tx >= 0 && tx < pW; const uint dst = uint(ty * pW + tx);
#if HEAD && K_LEAN
    FORW {
        WINV
        // (c0 c1, mean c9) of two sub-blocks a half
        const MatH h = ho TILE;
#if D4R_DEC0_TOKOUT
        const float2 mine = float2(halves(h.reg[1]).x, halves(h.reg[3]).x);
        const float4 ms = float4(mine, subgroupShuffleXor(mine, 16u));
#define PUT_TOKEN_FEATURE if (hf == 0u) tokOut[ivec2(tx, ty)] = ms * inversesqrt(1.0 + dot(ms, ms));
#else
#define PUT_TOKEN_FEATURE
#endif
#define PUT_HEAD { out0_b.Store4(at32 + ownHalf, uint4(h.reg[0], h.reg[1] >> 16u, h.reg[2], h.reg[3] >> 16u)); PUT_TOKEN_FEATURE }
        [branch] if (whole) PUT_HEAD
        else if (ty >= 0 && ty < pH && tx >= 0 && tx < pW) PUT_HEAD
    }
#elif HEAD
    {
        MatF HO TILES[3];
        FORW { [unroll] for (uint nt = 0u; nt < 3u; ++nt) HO TILE[nt] = loadBiasT_Acc(WEIGHT_OFFSET(107) + nt * 16u); }
        for (uint kt = 0u; kt < NT; ++kt) {
            MatH a[3];
            [unroll] for (uint nt = 0u; nt < 3u; ++nt) a[nt] = loadWtA(WEIGHT_OFFSET(106) + kt * 16u * 48u + nt * 16u, 48u);
            FORW {
                const MatH ak = toHalfAcc(acc[kt]);
                [unroll] for (uint nt = 0u; nt < 3u; ++nt) HO TILE[nt] = matrixMultiplyAdd(a[nt], ak, HO TILE[nt]);
            }
        }
        FORW {
            WINV OUTV
            const MatH h0 = toHalfAcc(HO TILE[0]), h1 = toHalfAcc(HO TILE[1]), h2 = toHalfAcc(HO TILE[2]);
#if D4R_COMPACT_HEAD
            // Compact head: pack only [h0, h1, h9, 0] per sub-block (4 x 8B = 32B/tok instead of 80B/tok).
            // Both hf=0 and hf=1 issue one uniform 16-byte aligned Store4 (zero partial-line writes!).
            const uint p_h0_r0 = subgroupShuffleXor(h0.reg[0], 16u);
            const uint p_h0_r1 = subgroupShuffleXor(h0.reg[1], 16u);
            const uint p_h1_r2 = subgroupShuffleXor(h1.reg[2], 16u);
            const uint p_h2_r3 = subgroupShuffleXor(h2.reg[3], 16u);
            if (inside) {
                if (hf == 0u) {
                    // sub0: ch 0,1 = h0.reg[0], ch 9 = p_h0_r0 >> 16
                    // sub1: ch 10,11 = p_h0_r1, ch 19 = h1.reg[1] >> 16
                    out0_b.Store4(dst * 32u + 0u, uint4(h0.reg[0], p_h0_r0 >> 16u, p_h0_r1, h1.reg[1] >> 16u));
                } else {
                    // sub2: ch 20,21 = p_h1_r2, ch 29 = h1.reg[2] >> 16
                    // sub3: ch 30,31 = h1.reg[3], ch 39 = p_h2_r3 >> 16
                    out0_b.Store4(dst * 32u + 16u, uint4(p_h1_r2, h1.reg[2] >> 16u, h1.reg[3], p_h2_r3 >> 16u));
                }
#else
            if (inside) {
                if (hf == 0u) {
                    out0_b.Store4((dst * 40u + 0u) * 2u,  uint4(h0.reg[0], h0.reg[1], h0.reg[2], h0.reg[3]));
                    out0_b.Store4((dst * 40u + 16u) * 2u, uint4(h1.reg[0], h1.reg[1], h1.reg[2], h1.reg[3]));
                    out0_b.Store4((dst * 40u + 32u) * 2u, uint4(h2.reg[0], h2.reg[1], h2.reg[2], h2.reg[3]));
                } else {
                    out0_b.Store4((dst * 40u + 8u) * 2u,  uint4(h0.reg[0], h0.reg[1], h0.reg[2], h0.reg[3]));
                    out0_b.Store4((dst * 40u + 24u) * 2u, uint4(h1.reg[0], h1.reg[1], h1.reg[2], h1.reg[3]));
                }
#endif
#if D4R_DEC0_TOKOUT
                const f16vec4 c0_lo = mLo4(h0), c0_hi = mHi4(h0);
                const f16vec4 c1_lo = mLo4(h1), c1_hi = mHi4(h1);
                const f16vec4 c2_lo = mLo4(h2), c2_hi = mHi4(h2);
                const f16vec4 p_c0hi = unpackFloat2x16_4(subgroupShuffleXor(h0.reg[2], 16u), subgroupShuffleXor(h0.reg[3], 16u));
                const f16vec4 p_c1lo = unpackFloat2x16_4(subgroupShuffleXor(h1.reg[0], 16u), subgroupShuffleXor(h1.reg[1], 16u));
                if (hf == 0u) {
                    const float m0 = 0.2 * (float(c0_lo.w) + float(c0_hi.x) + float(c0_hi.y) + float(c0_hi.z) + float(c0_hi.w));
                    const float m1 = 0.2 * (float(p_c0hi.y) + float(p_c0hi.z) + float(p_c0hi.w) + float(c1_lo.x) + float(c1_lo.y));
                    const float m2 = 0.2 * (float(c1_hi.w) + float(p_c1lo.x) + float(p_c1lo.y) + float(p_c1lo.z) + float(p_c1lo.w));
                    const float m3 = 0.2 * (float(c2_lo.y) + float(c2_lo.z) + float(c2_lo.w) + float(c2_hi.x) + float(c2_hi.y));
                    precise const vec4 ms = vec4(m0, m1, m2, m3);
                    precise float norm = fma(ms.x, ms.x, ms.y * ms.y);
                    norm = fma(ms.z, ms.z, norm);
                    norm = fma(ms.w, ms.w, norm);
                    norm += 1.0;
                    tokOut[ivec2(tx, ty)] = ms * inversesqrt(norm);
                }
#endif
            }
        }
    }
#elif KIND != 1
    FORW {
        WINV OUTV
        if (inside) {
            [unroll] for (uint nt = 0u; nt < NT; ++nt) {
                const MatH ah = toHalfAcc(acc[nt]);
                out0_b.Store4((dst * UC + nt * 16u + ch0) * 2u, uint4(ah.reg[0], ah.reg[1], ah.reg[2], ah.reg[3]));
            }
        }
    }
#else
    FORW {
#if K_LEAN
        WINV
        const uint dst = at32 * (UC / 16u) + ownHalf, baseW = GROUP_AT(mt);
#define PUT_TOKEN { [unroll] for (uint nt = 0u; nt < NT; ++nt) { \
            const MatH ah = acc[nt]; out1_b.Store4(dst + nt * 32u, uint4(ah.reg[0], ah.reg[1], ah.reg[2], ah.reg[3])); } }
        [branch] if (whole) PUT_TOKEN
        else if (ty >= 0 && ty < pH && tx >= 0 && tx < pW) PUT_TOKEN
#else
        WINV OUTV
        if (inside) {
            [unroll] for (uint nt = 0u; nt < NT; ++nt) {
                const MatH ah = toHalfAcc(acc[nt]);
                out1_b.Store4((dst * UC + nt * 16u + ch0) * 2u, uint4(ah.reg[0], ah.reg[1], ah.reg[2], ah.reg[3]));
            }
        }
        const uint by_ = tok >> 3, bx_ = tok & 7u;
        const uint mrow = (by_ >> 1) * 4u + (bx_ >> 1), qq = (by_ & 1u) * 2u + (bx_ & 1u);
        const uint baseW = (mrow * S4 + qq * UC + ch0) >> 1u;
#endif
        [unroll] for (uint nt = 0u; nt < NT; ++nt) {
            const MatH ah = toHalfAcc(acc[nt]);
            const uint w_ = baseW + (nt * 8u);
            matrixShared[w_] = ah.reg[0]; matrixShared[w_+1u] = ah.reg[1]; matrixShared[w_+2u] = ah.reg[2]; matrixShared[w_+3u] = ah.reg[3];
        }
    }
    SYNC
    {
        const uint MN = uint(MERGE_N), NI = (MN / 16u + 3u) / 4u;
        MatF MG TILES[(MERGE_N / 16 + 3) / 4];
        FORW {
            WINV
            [unroll] for (uint i = 0u; i < NI; ++i) MG TILE[i] = loadBiasT_Acc(WEIGHT_OFFSET(105) + min(mt + 4u * i, MN / 16u - 1u) * 16u);
            for (uint kt = 0u; kt < 4u * UC / 16u; kt += 2u) {
                MatH b0 = loadB_LDS(kt * 16u, S4);
                MatH b1 = loadB_LDS((kt + 1u) * 16u, S4);
                [unroll] for (uint i = 0u; i < NI; ++i) {
                    const uint nidx = min(mt + 4u * i, MN / 16u - 1u);
                    MatH a0 = loadWtA(WEIGHT_OFFSET(104) + kt * 16u * MN + nidx * 16u, MN);
                    MatH a1 = loadWtA(WEIGHT_OFFSET(104) + (kt + 1u) * 16u * MN + nidx * 16u, MN);
                    MG TILE[i] = matrixMultiplyAdd(a1, b1, matrixMultiplyAdd(a0, b0, MG TILE[i]));
                }
            }
        }
#if K_LEAN
        const int ym = Y2 + int(row >> 2), xm = X2 + int(row & 3u);
        const uint ob = LOW_AT + ownHalf;
#define PUT_MERGED FORW { const uint mt = mt0 + w; [unroll] for (uint i = 0u; i < NI; ++i) [branch] if (mt + 4u * i < MN / 16u) { \
            const MatH mh = MG TILE[i]; out0_b.Store4(ob + 32u * mt + 128u * i, uint4(mh.reg[0], mh.reg[1], mh.reg[2], mh.reg[3])); } }
        [branch] if (whole) { PUT_MERGED }
        else if (ym >= 0 && ym < H2 && xm >= 0 && xm < W2) { PUT_MERGED }
#else
        const int ym = tdiv2(Y0) + int(row >> 2), xm = tdiv2(X0) + int(row & 3u);
        if (ym >= 0 && ym < pH / 2 && xm >= 0 && xm < pW / 2) {
            const uint ob = uint(ym * (pW / 2) + xm) * uint(XC);
            FORW {
                const uint mt = mt0 + w;
                const uint ntn = (MN / 16u + 3u - mt) / 4u;
                [unroll] for (uint i = 0u; i < NI; ++i) {
                    if (i < ntn) {
                        const uint u = mt + 4u * i;
                        const uint ch = u * 16u + ch0;
                        if (ch < uint(XC)) {
                            const MatH mh = toHalfAcc(MG TILE[i]);
                            if (ch + 8u <= uint(XC))
                                out0_b.Store4((ob + ch) * 2u, uint4(mh.reg[0], mh.reg[1], mh.reg[2], mh.reg[3]));
                            else if (ch + 4u <= uint(XC))
                                out0_b.Store2((ob + ch) * 2u, uint2(mh.reg[0], mh.reg[1]));
                        }
                    }
                }
            }
        }
#endif
    }
#endif
#if K_CHAIN
    flowSignal(lid.x, wgid.xy);
#endif
}
