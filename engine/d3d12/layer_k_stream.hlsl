// Preset K's layers as layer_k_t.hlsl computes them (the same products, in the same order, with the same roundings), for a
// GPU whose waves wait for memory more than they compute: RDNA 4, D3D12.
// - The weights lie in the order of their use, in tiles of 512 bytes (compile_k.py stream_weights), and pass through one
//   queue of QD pairs of tiles: a pair is asked for QD products before its use, across matrices, heads and MLP branches.
// - Heads and branches are loops, not copies: a third to a tenth of the code. The middle layers have two waves a SIMD, and
//   each of them paid for every line of it.
// AMD's compiler moves a load down to its use, but not past a point where paths join: HERE is a branch that is never taken,
// which the driver cannot know, and what was asked for before it stays before it.
#include "dialect_hlsl.h"
#ifndef PADT
#define PADT 4
#endif
#ifndef K_QK16
#define K_QK16 0
#endif
#ifndef QD          // divides C / 8 (C / 16 with a constant attention's odd counts)
#define QD (C / 16)
#endif
#ifndef ROLL
#define ROLL 1
#endif
#ifndef HOLD
#define HOLD 1
#endif
#if HOLD
#ifndef FENCE
#define FENCE DeviceMemoryBarrier();
#endif
#define HERE [branch] if (pW == 0) { FENCE }
#else
#define HERE
#endif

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

RWByteAddressBuffer wb_w : register(u1);        // (never written)
K_COHERENT RWByteAddressBuffer inb_b : register(u2);
K_COHERENT RWByteAddressBuffer skb_b : register(u3);
K_COHERENT RWByteAddressBuffer out0_b : register(u4);
K_COHERENT RWByteAddressBuffer out1_b : register(u5);
#if K_CHAIN
globallycoherent RWByteAddressBuffer flowFlags : register(u6);
#define FLOW_FLAGS flowFlags
#define FLOW_WORD(i) layerConstants.flow[(i) / 4u][(i) % 4u]
#define FLOW_W pW
#define FLOW_H pH
#include "flow.hlsli"
#endif

static const uint UC = uint(C), NT = uint(C) / 16u;
#define MAX2(a, b) ((a) > (b) ? (a) : (b))
#define SQ (32 + PADT)
#define SV (64 + PADT)
#if POSATTN
#define VSH_OFF 0u
#define KV_WORDS ((32 * SV) / 2)
#define HEAD_STEPS (2 * (C / 16))       // V, O
#else
#define VSH_OFF (64u * uint(SQ))
#define KV_WORDS ((64 * SQ + 32 * SV) / 2)
#if K_QK16          // the queries and keys in 16 directions (compile_k.py qk16): a pair of tiles is one of Q's and one of K's
#define HEAD_STEPS (3 * (C / 16))
#else
#define HEAD_STEPS (4 * (C / 16))       // Q, K, V, O
#endif
#endif
#ifndef S4_PAD
#define S4_PAD 4
#endif
#define S4_C (4 * C + S4_PAD)
#define S4 uint(S4_C)
#define D4R_WMMA_SHARED_WORDS MAX2(KV_WORDS, (16 * S4_C) / 2)
#include "ags_wmma.hlsli"

typedef Matrix16 MatH;
MatH loadU4Mat(uint4 v)
{
    MatH m;
    m.reg[0] = v.x; m.reg[1] = v.y; m.reg[2] = v.z; m.reg[3] = v.w;
    [unroll] for (uint i = 4; i < 8; ++i) m.reg[i] = 0u;
    return m;
}
f16vec4 mLo4(MatH m) { return f16vec4(unpackFloat2x16(m.reg[0]), unpackFloat2x16(m.reg[1])); }
f16vec4 mHi4(MatH m) { return f16vec4(unpackFloat2x16(m.reg[2]), unpackFloat2x16(m.reg[3])); }
MatH packM(f16vec4 lo, f16vec4 hi)
{
    return loadU4Mat(uint4(packFloat2x16(lo.xy), packFloat2x16(lo.zw), packFloat2x16(hi.xy), packFloat2x16(hi.zw)));
}
#ifndef K_ADD16
#define K_ADD16 1
#endif
#ifndef K_DOT2
#define K_DOT2 1
#endif
#ifndef K_SOFTMAX16
#define K_SOFTMAX16 1
#endif
#ifndef K_GELU5
#define K_GELU5 1
#endif
float16_t2 halves(uint v) { return unpackFloat2x16(v); }
uint bits(float16_t2 v) { return packFloat2x16(v); }
MatH haccAdd(MatH a, MatH b)
{
#if K_ADD16
    // (a sum of two binary16 rounds the same through binary32)
    MatH r = a;
    [unroll] for (uint i = 0; i < 4; ++i) r.reg[i] = bits(halves(a.reg[i]) + halves(b.reg[i]));
    return r;
#elif K_NATIVE_F32_HADD
    return packM(f16vec4(vec4(mLo4(a)) + vec4(mLo4(b))), f16vec4(vec4(mHi4(a)) + vec4(mHi4(b))));
#else
    const Matrix16 a32 = matrixConvert(MatrixAcc16, MatrixAcc32, a), b32 = matrixConvert(MatrixAcc16, MatrixAcc32, b);
    Matrix16 r;
    [unroll] for (uint i = 0; i < 8; ++i) r.reg[i] = asuint(d4rRne16(asfloat(a32.reg[i]) + asfloat(b32.reg[i])));
    return matrixConvert(MatrixAcc32, MatrixAcc16, r);
#endif
}
int mirror(int v, int n) { v = abs(v); return min(v, 2 * n - 2 - v); }
int tdiv2(int v) { return v < 0 ? -((-v) / 2) : v / 2; }
f16vec4 softmax_exp4(f16vec4 s)
{
    const f16vec4 t = clamp(s, f16vec4(uint16BitsToFloat16(uint16_t(0xCD69))), f16vec4(uint16BitsToFloat16(uint16_t(0x4D69))));
    const f16vec4 v = fma(t * t, f16vec4(uint16BitsToFloat16(uint16_t(0x91D5))), f16vec4(1.0));
    return f16vec4(exp2(vec4(fma(t, v, f16vec4(uint16BitsToFloat16(uint16_t(0xC50D)))))));
}
f16vec4 gelu4(f16vec4 x)
{
    const f16vec4 c = clamp(x, f16vec4(-2.0), f16vec4(2.0));
    precise f16vec4 u = f16vec4(0.4121621549129486) - f16vec4(0.08108107745647430) * abs(c);
    precise f16vec4 y = f16vec4(0.5) + c * u;
    return x * y;
}
// twice the GELU (compile_k.py halves the matrix that takes it): x + |x| m (2 a - 2 b m), m = min(|x|, 2)
MatH gelu2(MatH x)
{
    [unroll] for (uint i = 0; i < 4; ++i) {
        const float16_t2 v = halves(x.reg[i]), a = abs(v), m = min(a, float16_t(2.0));
        const float16_t2 u = mad(m, float16_t(-0.1621621549129486), float16_t(0.8243243098258972));
        x.reg[i] = bits(mad(a, m * u, v));
    }
    return x;
}
#define SYNC GroupMemoryBarrierWithGroupSync();

// a tile of the stream at byte `at`; a row of sixteen numbers of a bias
#define TILE(at) loadU4Mat(wb_w.Load4((at) + laneTile))
#define BIAS(at) loadU4Mat(wb_w.Load4((at) + laneBias))
// the queue: pair j of the run of pairs from byte `run` on. `run` has the lane in it and steps with the loop: the loads then
// differ by a constant only, and wait for no sum (which would queue behind the products)
#define ROWS(at) loadU4Mat(wb_w.Load4(at))
#define ASK(run, j) { ring[(j) % QD][0] = ROWS((run) + (j) * 1024u); ring[(j) % QD][1] = ROWS((run) + (j) * 1024u + 512u); }
#define NEXT(run, j) { ASK(run, (j) + QD) HERE }
#define PAIR(j) ring[(j) % QD]

[WaveSize(32)] [numthreads(128, 1, 1)]
void d4r_entry(uint3 lid : SV_GroupThreadID, uint3 wgid : SV_GroupID)
{
    const uint mt = lid.x >> 5, lane = lid.x & 31u, row = lane & 15u, hf = lane >> 4, ch0 = hf * 8u, tok = 16u * mt + row;
    const uint laneBias = hf * 16u, laneTile = row * 32u + laneBias;
    const int X0 = 8 * int(wgid.x) - pSx, Y0 = 8 * int(wgid.y) - pSy, ty = Y0 + int(tok >> 3), tx = X0 + int(tok & 7u);

    // 0, which the driver cannot know: it would unroll the loops
#if ROLL
    const uint unknown = uint(pW) >> 24;
#else
    const uint unknown = 0u;
#endif
    MatH ring[QD][2], bo[C / 16];
    uint run = laneTile + S_MAIN;
    {
        [unroll] for (uint i = 0u; i < uint(QD); ++i) ASK(run, i)
        [unroll] for (uint n = 0u; n < NT; ++n) bo[n] = BIAS(S_BO + n * 32u);
            HERE
        }
    // ---- the patch expansion and the skip, or the tokens
    MatH residual[C / 16];
#if KIND == 2
#ifndef QE
#define QE 4
#endif
    {
        MatH ex[C / 16], qb[QE], qw[QE][C / 16];
        const uint mine = S_EXPAND + mt * (uint(XC) / 16u * NT * 512u);
#define ASK_W(k) { [unroll] for (uint n = 0u; n < NT; ++n) qw[(k) % QE][n] = TILE(mine + ((k) * NT + n) * 512u); }
#define ASK_B(k) qb[(k) % QE] = loadU4Mat(inb_b.Load4((src + (k) * 16u + ch0) * 2u));
        {
            [unroll] for (uint n = 0u; n < NT; ++n) ex[n] = BIAS(S_EXPAND_B + mt * (UC * 2u) + n * 32u);
            [unroll] for (uint k = 0u; k < uint(QE); ++k) ASK_W(k)
            HERE
        }
#if K_CHAIN
        flowWait(lid.x, X0, Y0);
#endif
        const int W2 = pW / 2, H2 = pH / 2;
        const uint src = uint(mirror(tdiv2(Y0) + int(row >> 2), H2) * W2 + mirror(tdiv2(X0) + int(row & 3u), W2)) * uint(XC);
        const uint sk = uint(mirror(ty, pH) * pW + mirror(tx, pW)) * UC;
        MatH skip[C / 16];
        {
            [unroll] for (uint k = 0u; k < uint(QE); ++k) ASK_B(k)
            [unroll] for (uint n = 0u; n < NT; ++n) skip[n] = loadU4Mat(skb_b.Load4((sk + n * 16u + ch0) * 2u));
            HERE
        }
        [unroll] for (uint k = 0u; k < uint(XC) / 16u; ++k) {
            [unroll] for (uint n = 0u; n < NT; ++n) ex[n] = matrixMultiplyAdd(qw[k % QE][n], qb[k % QE], ex[n]);
            if (k + uint(QE) < uint(XC) / 16u) { { ASK_W(k + QE) ASK_B(k + QE) HERE } }
        }
        [unroll] for (uint n = 0u; n < NT; ++n) matrixSharedStore(MatrixAcc16 | 0x80u, (mt * UC + n * 16u) >> 1u, S4 >> 1u, ex[n]);
        SYNC
        const uint ly = (tok >> 3) >> 1, lx = (tok & 7u) >> 1, q = ((tok >> 3) & 1u) * 2u + (tok & 1u);
        [unroll] for (uint n = 0u; n < NT; ++n) {
            const uint ew = ((ly * 4u + lx) * S4 + q * UC + n * 16u + ch0) >> 1u;
            const f16vec4 e0 = f16vec4(unpackFloat2x16(matrixShared[ew]), unpackFloat2x16(matrixShared[ew + 1u]));
            const f16vec4 e1 = f16vec4(unpackFloat2x16(matrixShared[ew + 2u]), unpackFloat2x16(matrixShared[ew + 3u]));
            residual[n] = packM(e0 + mLo4(skip[n]), e1 + mHi4(skip[n]));
        }
        SYNC
    }
#else
    {
#if K_CHAIN
        flowWait(lid.x, X0, Y0);
#endif
        const uint src = uint(mirror(ty, pH) * pW + mirror(tx, pW)) * UC;
        [unroll] for (uint n = 0u; n < NT; ++n) residual[n] = loadU4Mat(inb_b.Load4((src + n * 16u + ch0) * 2u));
    }
#endif
    // ---- the norm
    MatH acc[C / 16], xn[C / 16];
    {
#if K_DOT2
        // the squares of the lane's own half, two numbers an instruction (v_dot2_f32_f16), and its neighbour's sum
        float sq[4] = { 0.0, 0.0, 0.0, 0.0 };
        [unroll] for (uint nt = 0u; nt < NT; ++nt) [unroll] for (uint i = 0u; i < 4u; ++i) { const float16_t2 v = halves(residual[nt].reg[i]); sq[i] = dot2add(v, v, sq[i]); }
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
        [unroll] for (uint nt = 0u; nt < NT; ++nt) {
            xn[nt] = packM(mLo4(residual[nt]) * r, mHi4(residual[nt]) * r);
            acc[nt] = bo[nt];
        }
    }
    // ---- the attention
    const MatH zero = matrixFill(MatrixAcc16, 0u);
    uint table = S_TABLE + laneTile + mt * 2048u;
    [loop] for (uint h = 0u; h < uint(NH) + unknown; ++h) {
        MatH st[4];
        { [unroll] for (uint kt = 0u; kt < 4u; ++kt) st[kt] = loadU4Mat(wb_w.Load4(table + kt * 512u)); HERE }
#if !POSATTN
        MatH Q0 = zero, Q1 = zero, p0 = zero, p1 = zero;
#if K_QK16
        [unroll] for (uint k = 0u; k < NT; ++k) {
            Q0 = matrixMultiplyAdd(PAIR(k)[0], xn[k], Q0); p0 = matrixMultiplyAdd(PAIR(k)[1], xn[k], p0);
            NEXT(run, k)
        }
        matrixSharedStore(MatrixAcc16 | 0x80u, (mt * 16u * SQ) >> 1u, uint(SQ) >> 1u, p0);
#define VSTEP NT
#else
        [unroll] for (uint k = 0u; k < NT; ++k) {
            Q0 = matrixMultiplyAdd(PAIR(k)[0], xn[k], Q0); Q1 = matrixMultiplyAdd(PAIR(k)[1], xn[k], Q1);
            NEXT(run, k)
        }
        [unroll] for (uint k1 = 0u; k1 < NT; ++k1) {
            p0 = matrixMultiplyAdd(PAIR(NT + k1)[0], xn[k1], p0); p1 = matrixMultiplyAdd(PAIR(NT + k1)[1], xn[k1], p1);
            NEXT(run, NT + k1)
        }
        matrixSharedStore(MatrixAcc16 | 0x80u, (mt * 16u * SQ) >> 1u, uint(SQ) >> 1u, p0);
        matrixSharedStore(MatrixAcc16 | 0x80u, (mt * 16u * SQ + 16u) >> 1u, uint(SQ) >> 1u, p1);
#define VSTEP (2u * NT)
#endif
#else
#define VSTEP 0u
#endif
        {
            MatH v0 = zero, v1 = zero;
            [unroll] for (uint k = 0u; k < NT; ++k) {
                v0 = matrixMultiplyAdd(PAIR(VSTEP + k)[0], xn[k], v0); v1 = matrixMultiplyAdd(PAIR(VSTEP + k)[1], xn[k], v1);
                NEXT(run, VSTEP + k)
            }
            matrixSharedStore(MatrixAcc16, (VSH_OFF + mt * 16u) >> 1u, uint(SV) >> 1u, v0);
            matrixSharedStore(MatrixAcc16, (VSH_OFF + 16u * SV + mt * 16u) >> 1u, uint(SV) >> 1u, v1);
        }
        SYNC
        MatH o0 = zero, o1 = zero;
        {
            MatH va[4][2];
            [unroll] for (uint kv = 0u; kv < 4u; ++kv) {
                va[kv][0] = matrixSharedLoad(MatrixA16, (VSH_OFF + kv * 16u) >> 1u, uint(SV) >> 1u);
                va[kv][1] = matrixSharedLoad(MatrixA16, (VSH_OFF + 16u * SV + kv * 16u) >> 1u, uint(SV) >> 1u);
            }
#if !POSATTN
            MatH ka[2][4];
            [unroll] for (uint kc = 0u; kc < (K_QK16 ? 1u : 2u); ++kc) [unroll] for (uint kt = 0u; kt < 4u; ++kt)
                ka[kc][kt] = matrixSharedLoad(MatrixA16, (kt * 16u * SQ + kc * 16u) >> 1u, uint(SQ) >> 1u);
            [unroll] for (uint kt1 = 0u; kt1 < 4u; ++kt1) st[kt1] = matrixMultiplyAdd(ka[0][kt1], Q0, st[kt1]);
#if !K_QK16
            [unroll] for (uint kt2 = 0u; kt2 < 4u; ++kt2) st[kt2] = matrixMultiplyAdd(ka[1][kt2], Q1, st[kt2]);
#endif
#if K_SOFTMAX16
            float part[4] = { 0.0, 0.0, 0.0, 0.0 };
            [unroll] for (uint kt3 = 0u; kt3 < 4u; ++kt3) [unroll] for (uint i3 = 0u; i3 < 4u; ++i3) {
                const float16_t2 lim = float16_t2(asfloat16(uint16_t(0x4D69)), asfloat16(uint16_t(0x4D69)));
                const float16_t2 t = min(max(halves(st[kt3].reg[i3]), -lim), lim);
                const float16_t2 v = mad(t * t, asfloat16(uint16_t(0x91D5)), float16_t(1.0));
                const float16_t2 e = float16_t2(exp2(float2(mad(t, v, asfloat16(uint16_t(0xC50D))))));       // (cut toward zero, as the card's)
                st[kt3].reg[i3] = bits(e);
                part[i3] = dot2add(e, float16_t2(1.0, 1.0), part[i3]);
            }
            float tot = (part[0] + part[1]) + (part[2] + part[3]);
            tot += subgroupShuffleXor(tot, 16u);
            const float16_t rc = float16_t(1.0 / float(float16_t(tot)));
            [unroll] for (uint kt4 = 0u; kt4 < 4u; ++kt4) [unroll] for (uint i4 = 0u; i4 < 4u; ++i4) st[kt4].reg[i4] = bits(halves(st[kt4].reg[i4]) * rc);
#else
            f16vec4 e[8];
            vec4 sum = vec4(0.0);
            [unroll] for (uint kt3 = 0u; kt3 < 4u; ++kt3) {
                e[2u * kt3]      = softmax_exp4(mLo4(st[kt3])); sum += vec4(e[2u * kt3]);
                e[2u * kt3 + 1u] = softmax_exp4(mHi4(st[kt3])); sum += vec4(e[2u * kt3 + 1u]);
            }
            float tot = sum.x + sum.y + sum.z + sum.w;
            tot += subgroupShuffleXor(tot, 16u);
            const float16_t rc = float16_t(1.0 / float(float16_t(tot)));
            [unroll] for (uint kt4 = 0u; kt4 < 4u; ++kt4) st[kt4] = packM(e[2u * kt4] * rc, e[2u * kt4 + 1u] * rc);
#endif
#endif
            [unroll] for (uint k2 = 0u; k2 < 4u; ++k2) {
                o0 = matrixMultiplyAdd(va[k2][0], st[k2], o0); o1 = matrixMultiplyAdd(va[k2][1], st[k2], o1);
            }
        }
        [unroll] for (uint n = 0u; n < NT; ++n) {
            acc[n] = matrixMultiplyAdd(PAIR(VSTEP + NT + n)[1], o1, matrixMultiplyAdd(PAIR(VSTEP + NT + n)[0], o0, acc[n]));
            NEXT(run, VSTEP + NT + n)
        }
        run += uint(HEAD_STEPS) * 1024u; table += 8192u;
        SYNC
    }
    // ---- the residual and the MLP
    {
        MatH mm[C / 16], b2[C / 16], h0, h1;
        {
            [unroll] for (uint n = 0u; n < NT; ++n) b2[n] = BIAS(S_B2 + n * 32u);
            h0 = BIAS(S_B1); h1 = BIAS(S_B1 + 32u);
            HERE
        }
        [unroll] for (uint nt = 0u; nt < NT; ++nt) {
            mm[nt] = haccAdd(acc[nt], residual[nt]);
            acc[nt] = haccAdd(mm[nt], b2[nt]);
        }
        uint b1 = S_B1 + 64u + laneBias;
        [loop] for (uint ch = 0u; ch < UC / 8u + unknown; ++ch) {
            [unroll] for (uint k = 0u; k < NT; ++k) {
                h0 = matrixMultiplyAdd(PAIR(k)[0], mm[k], h0); h1 = matrixMultiplyAdd(PAIR(k)[1], mm[k], h1);
                NEXT(run, k)
            }
#if K_GELU5
            const MatH g0 = gelu2(h0), g1 = gelu2(h1);
#else
            const MatH g0 = packM(gelu4(mLo4(h0)), gelu4(mHi4(h0))), g1 = packM(gelu4(mLo4(h1)), gelu4(mHi4(h1)));
#endif
            { h0 = ROWS(b1); h1 = ROWS(b1 + 32u); HERE }
            [unroll] for (uint n = 0u; n < NT; ++n) {
                acc[n] = matrixMultiplyAdd(PAIR(NT + n)[1], g1, matrixMultiplyAdd(PAIR(NT + n)[0], g0, acc[n]));
                NEXT(run, NT + n)
            }
            run += 2u * NT * 1024u; b1 += 64u;
        }
    }
    // ---- the outputs
    const bool inside = ty >= 0 && ty < pH && tx >= 0 && tx < pW;
    const uint dst = uint(ty * pW + tx) * UC;
#if KIND == 1
#define OUT_TOKENS out1_b
#else
#define OUT_TOKENS out0_b
#endif
    if (inside) {
        [unroll] for (uint n = 0u; n < NT; ++n)
            OUT_TOKENS.Store4((dst + n * 16u + ch0) * 2u, uint4(acc[n].reg[0], acc[n].reg[1], acc[n].reg[2], acc[n].reg[3]));
    }
#if KIND == 1
    // ---- the patch merge
    {
#ifndef QM
#define QM 8
#endif
        const uint by_ = tok >> 3, bx_ = tok & 7u, mrow = (by_ >> 1) * 4u + (bx_ >> 1), qq = (by_ & 1u) * 2u + (bx_ & 1u);
        const uint MN = uint(MERGE_N) / 16u, NI = (MN + 3u) / 4u, KN = 4u * NT;
        MatH mg[(MERGE_N / 16 + 3) / 4], qw[QM][(MERGE_N / 16 + 3) / 4];
        const uint at0 = min(mt, MN - 1u), at1 = min(mt + 4u, MN - 1u), at2 = min(mt + 8u, MN - 1u);
#define MERGE_AT(i) ((i) == 0u ? at0 : (i) == 1u ? at1 : at2)
#define ASK_M(k) { [unroll] for (uint i = 0u; i < NI; ++i) qw[(k) % QM][i] = TILE(S_MERGE + (k) * 512u + MERGE_AT(i) * (KN * 512u)); }
        {
            [unroll] for (uint i = 0u; i < NI; ++i) mg[i] = BIAS(S_MERGE_B + MERGE_AT(i) * 32u);
            [unroll] for (uint k = 0u; k < uint(QM); ++k) ASK_M(k)
            HERE
        }
        const uint baseW = (mrow * S4 + qq * UC + ch0) >> 1u;
        [unroll] for (uint n = 0u; n < NT; ++n) {
            const uint w_ = baseW + n * 8u;
            matrixShared[w_] = acc[n].reg[0]; matrixShared[w_ + 1u] = acc[n].reg[1]; matrixShared[w_ + 2u] = acc[n].reg[2]; matrixShared[w_ + 3u] = acc[n].reg[3];
        }
        SYNC
        [unroll] for (uint k = 0u; k < KN; ++k) {
            const MatH b = matrixSharedLoad(MatrixB16 | 0x80u, (k * 16u) >> 1u, S4 >> 1u);
            [unroll] for (uint i = 0u; i < NI; ++i) mg[i] = matrixMultiplyAdd(qw[k % QM][i], b, mg[i]);
            if (k + uint(QM) < KN) { { ASK_M(k + QM) HERE } }
        }
        const int ym = tdiv2(Y0) + int(row >> 2), xm = tdiv2(X0) + int(row & 3u);
        if (ym >= 0 && ym < pH / 2 && xm >= 0 && xm < pW / 2) {
            const uint ob = uint(ym * (pW / 2) + xm) * uint(XC);
            [unroll] for (uint i = 0u; i < NI; ++i) {
                const uint ch = (mt + 4u * i) * 16u + ch0;
                if (ch < uint(XC)) out0_b.Store4((ob + ch) * 2u, uint4(mg[i].reg[0], mg[i].reg[1], mg[i].reg[2], mg[i].reg[3]));
            }
        }
    }
#endif
#if K_CHAIN
    flowSignal(lid.x, wgid.xy);
#endif
}
