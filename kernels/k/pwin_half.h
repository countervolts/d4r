// RDNA3 layout of the preset K layers with one token per lane (gfx11 only; same arithmetic as pwin_layer.h /
// pwin_pos.h, byte-identical results).
//
// A gfx11 wave32 v_wmma_f32_16x16x16_f16 is two independent products, one per half-wave: result VGPR i of lane l is
// row A[lane 2 i] (lanes 0-15) or A[lane 16 + 2 i + 1] (lanes 16-31) times column B[lane l], and the other 16 A lanes
// are never read (measured on gfx1101: 1M results bit-identical to the replicated form). The older templates give both
// halves the same operands, so each result tile's 16 rows are spread over two lanes and every result needs a
// half-wave exchange and a byte permutation before it can be the next product's operand. Here
//   - a B operand is one token per lane, 32 tokens per wave (two waves per window);
//   - an A operand is 8 rows (output channels, V^T channels or key tokens): lanes 2 i, 2 i + 1, 16 + 2 i, 16 + 2 i + 1
//     load row i, so both halves compute the same 8 rows for their own tokens;
//   - two products of consecutive row groups give a lane all 16 channels of its token in K order: the f32 -> f16
//     conversions alone make the next operand.
// Every accumulator is the same chain (same operands, K order and roundings) as before.
//
// Weight operands are stored in the order the block uses them (8 rows: 256 bytes, K 0-7 of the rows, then K 8-15), so a
// block reads them as one stream, HALF_DW operands ahead of the products. Scheduling fences keep that distance: without
// them the compiler starts many chains at once, runs out of registers and waits for every load.
#pragma once
#include "pwin_layer.h"
#if D4R_WMMA_LAYOUT != 11 || defined(D4R_WMMA_SOFT)
#error "pwin_half.h is the gfx11 WMMA layout"
#endif
#ifndef HALF_DW
#define HALF_DW 8 // weight operands in flight (a power of two)
#endif
#ifndef HALF_DL
#define HALF_DL 4 // shared-memory operands in flight
#endif
#ifndef HALF_DB
#define HALF_DB 2 // score-bias or P tiles in flight
#endif

#define HFN __device__ __forceinline__
template <class T> using hconst = const __attribute__((address_space(4))) T;

HFN void hfence() { __builtin_amdgcn_sched_barrier(0); }
// barrier for shared memory only (block_sync() also drops the vector L0 cache in WGP mode)
HFN void hsync()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
HFN f8v hmma(const op_t& a, const op_t& b, const f8v& c) { return wm_mma(a, b, c); }
HFN op_t hop(const u4v& a, const u4v& b) { return (op_t){a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]}; }
HFN hv2 hpair(uint32_t v) { return __builtin_bit_cast(hv2, v); }
HFN uint32_t hbits(hv2 v) { return __builtin_bit_cast(uint32_t, v); }

// 16 bytes at img + vo + so + im (im a constant: its low 12 bits stay in the instruction, the rest is scalar)
HFN u4v hload(const uint8_t* img, uint32_t vo, uint32_t so, uint32_t im)
{
    const __amdgpu_buffer_rsrc_t r = __builtin_amdgcn_make_buffer_rsrc((void*)img, (short)0, 0x7fffffff, 0x31004000);
    return __builtin_amdgcn_raw_buffer_load_b128(r, vo + (im & 4095u), so + (im & ~4095u), 0);
}
HFN op_t hload2(const uint8_t* img, uint32_t vo, uint32_t so, uint32_t im) { return hop(hload(img, vo, so, im), hload(img, vo, so, im + 128)); }
HFN op_t hlds2(const uint8_t* s, uint32_t vo, uint32_t lo, uint32_t hi) { return hop(*(const u4v*)(s + vo + lo), *(const u4v*)(s + vo + hi)); }

// packed minimum / maximum with a constant half c. The elementwise builtins quiet signalling NaNs first (one more
// operation); every input here is the result of an f32 -> f16 conversion, which is never one.
HFN uint32_t hmin2(uint32_t v, uint32_t c)
{
    uint32_t r;
    if (__builtin_constant_p(c) && c == 0x4000) asm("v_pk_min_f16 %0, %1, 2.0 op_sel_hi:[1,0]" : "=v"(r) : "v"(v));
    else asm("v_pk_min_f16 %0, %1, %2 op_sel_hi:[1,0]" : "=v"(r) : "v"(v), "s"(c));
    return r;
}
HFN uint32_t hmax2(uint32_t v, uint32_t c)
{
    uint32_t r;
    if (__builtin_constant_p(c) && c == 0) asm("v_pk_max_f16 %0, %1, 0" : "=v"(r) : "v"(v));
    else asm("v_pk_max_f16 %0, %1, %2 op_sel_hi:[1,0]" : "=v"(r) : "v"(v), "s"(c));
    return r;
}

// the 8 results of a product chain as f16 pairs in K order
HFN u4v hpack(const f8v& d)
{
    u4v r;
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        uint32_t v;
        asm("v_cvt_f16_f32 %0.l, %1" : "=v"(v) : "v"(d[2 * j]));
        asm("v_cvt_f16_f32 %0.h, %1" : "+v"(v) : "v"(d[2 * j + 1]));
        r[j] = v;
    }
    return r;
}
// gelu8_math on two chains' results, one operation of all 8 pairs after the other: no operation waits for the one before
// it. The clamp of the last sum stands for the signed clamp of x: gelu(+-2) has the factors 1 and 0 exactly, and beyond
// +-2 the sum only grows (all 65536 inputs give the same bits).
HFN void hgelu16(const f8v& d0, const f8v& d1, op_t& r)
{
    const hv2 k1 = (hv2)(half_t)__builtin_bit_cast(float, 0x3ED306EBu), k2 = (hv2)(half_t)__builtin_bit_cast(float, 0x3DA60DD6u);
    const u4v x0 = hpack(d0), x1 = hpack(d1);
    uint32_t x[8], a[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = j < 4 ? x0[j] : x1[j - 4];
    hfence();
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = x[j] & 0x7fff7fffu;
    hfence();
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = hmin2(a[j], 0x4000);
    hfence();
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = hbits(k2 * hpair(a[j]));
    hfence();
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = hbits(k1 - hpair(a[j]));
    hfence();
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = hbits(hpair(x[j]) * hpair(a[j]));
    hfence();
#pragma unroll
    for (int j = 0; j < 8; ++j) asm("v_pk_add_f16 %0, 0.5, %1 op_sel_hi:[0,1] clamp" : "=v"(a[j]) : "v"(a[j]));
    hfence();
#pragma unroll
    for (int j = 0; j < 8; ++j) r[j] = hbits(hpair(x[j]) * hpair(a[j]));
    hfence();
}
// c + (float)h in one operation (v_fma_mix_f32 by an opaque 1.0: the bits of the conversion and sum it replaces)
struct HOne
{
    float one;
    HFN HOne() { asm("s_mov_b32 %0, 1.0" : "=s"(one)); }
    HFN float add(float c, half_t h) const { return __builtin_fmaf((float)h, one, c); }
};
// softmax_e on the 8 scores of a chain. v_exp_f16 gives the bits of v_exp_f32 and a rounding for all 65536 scores. The
// exponentials are one block ending in the wait gfx11 needs before a transcendental result is read.
HFN u4v hsoftmax(const f8v& d)
{
    const hv2 a = (hv2)__builtin_bit_cast(half_t, (uint16_t)0x91D5), c = (hv2)__builtin_bit_cast(half_t, (uint16_t)0xC50D);
    const u4v s = hpack(d);
    uint32_t x[4], e[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const hv2 t = hpair(hmax2(hmin2(s[j], 0x4D69), 0xCD69));
        x[j] = hbits(__builtin_elementwise_fma(t, __builtin_elementwise_fma(t * t, a, (hv2)(half_t)1.0f), c));
    }
    asm("v_exp_f16 %0.l, %4.l\n v_exp_f16 %0.h, %4.h\n v_exp_f16 %1.l, %5.l\n v_exp_f16 %1.h, %5.h\n"
        "v_exp_f16 %2.l, %6.l\n v_exp_f16 %2.h, %6.h\n v_exp_f16 %3.l, %7.l\n v_exp_f16 %3.h, %7.h\n s_waitcnt_depctr 0x0fff"
        : "=&v"(e[0]), "=&v"(e[1]), "=&v"(e[2]), "=v"(e[3]) : "v"(x[0]), "v"(x[1]), "v"(x[2]), "v"(x[3]));
    return (u4v){e[0], e[1], e[2], e[3]};
}

// ---------------------------------------------------------------- the packed head (PWIN_HEAD_PACKED, dec0)
// What the output stage takes from a token's 32 values (engine/vkhip/head32.h's order: 0, 1, 3 - 7, 9 of each 2x2 sub-block),
// computed here, so that it reads 16 bytes per token instead of 64 and stores no token feature:
//   word s (sub-block s): value 9 in the high half; in the low byte the filter table's index 16 i(value 0) + i(value 1),
//     i(h) = clamp(roundEven(8 m) + 8, 0, 15), m = half(h / half(1 + |h|)) (8 for the infinities and NaNs);
//   the token feature, four halves: M / sqrt(1 + |M|^2), M_s the mean of the sub-block's values 3 - 7, rounded toward zero
//     as an image store into rgba16f does it.
// The operations are engine/output_k.comp's. The index was compared for all 65536 values, the feature for 13 million tokens.
HFN void packed_head(const uint32_t (&r)[16], u4v& words, uint32_t (&feature)[2])
{
    uint32_t a[4], sum[4], m[4];
    float q[8], mean[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) a[s] = r[4 * s] & 0x7fff7fffu;
#pragma unroll
    for (int s = 0; s < 4; ++s) sum[s] = hbits(hpair(a[s]) + (hv2)(half_t)1.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = (float)hpair(sum[i >> 1])[i & 1];
    // one block that ends in the wait gfx11 needs before a transcendental result is read: the compiler does not see that the
    // assembly below reads them
    asm("v_rcp_f32 %0, %0\n v_rcp_f32 %1, %1\n v_rcp_f32 %2, %2\n v_rcp_f32 %3, %3\n v_rcp_f32 %4, %4\n v_rcp_f32 %5, %5\n v_rcp_f32 %6, %6\n"
        "v_rcp_f32 %7, %7\n s_waitcnt_depctr 0x0fff"
        : "+v"(q[0]), "+v"(q[1]), "+v"(q[2]), "+v"(q[3]), "+v"(q[4]), "+v"(q[5]), "+v"(q[6]), "+v"(q[7]));
#pragma unroll
    for (int s = 0; s < 4; ++s)
    {
        // |m| in [0, 1], 0 for a NaN; then 1032 +- 8 |m|: the index is that half's low mantissa bits, rounded to even as 8 m is
        asm("v_fma_mixlo_f16 %0, %1, %2, 0 op_sel_hi:[1,0,0] clamp" : "=v"(m[s]) : "v"(a[s]), "v"(q[2 * s]));
        asm("v_fma_mixhi_f16 %0, %1, %2, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0] clamp" : "+v"(m[s]) : "v"(a[s]), "v"(q[2 * s + 1]));
        const uint32_t s8 = (r[4 * s] & 0x80008000u) | 0x48004800u; // +-8
        const uint32_t i = hmin2(hbits(__builtin_elementwise_fma(hpair(m[s]), hpair(s8), (hv2)(half_t)1032.0f)), 0x640f);
        words[s] = __builtin_amdgcn_udot4(i, 0x00010010u, r[4 * s + 3] & 0xffff0000u, false);
    }
    const HOne one;
#pragma unroll
    for (int s = 0; s < 4; ++s)
    {
        const hv2 h34 = hpair(r[4 * s + 1]), h56 = hpair(r[4 * s + 2]), h79 = hpair(r[4 * s + 3]);
        mean[s] = 0.2f * one.add(one.add(one.add(one.add((float)h34[0], h34[1]), h56[0]), h56[1]), h79[0]);
    }
    float n = __builtin_fmaf(mean[0], mean[0], mean[1] * mean[1]);
    n = __builtin_fmaf(mean[2], mean[2], n);
    n = __builtin_fmaf(mean[3], mean[3], n);
    n = __builtin_amdgcn_rsqf(n + 1.0f);
    feature[0] = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(mean[0] * n, mean[1] * n));
    feature[1] = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(mean[2] * n, mean[3] * n));
}

// ---------------------------------------------------------------- layer images
// operand stream, then f32 accumulator-init vectors (8 consecutive channels = 32 bytes per group), then the f16 vectors
// g1, g2, b2; the P or score-bias table is separate.
template <class B_, bool DEC_> struct HLayer : B_
{
    using L = B_;
    static constexpr bool DEC = DEC_;
    static constexpr int C = L::C, KT = L::KT, H = L::H, NG = C / 8;
    static constexpr int kin() { if constexpr (DEC) return L::KL; else return L::CIN ? L::KE : 0; }
    static constexpr int nx() { if constexpr (DEC) return L::NOUTA ? L::NOUT / 8 * KT : 0; else return L::PMT / 2 * 4 * KT; }
    // products by phase: input (embedding or patch expand), Q and K, V (one operand for four products), output
    // projection, MLP chunks, then the merge or the head
    static constexpr int KIN = kin(), P_QK = KIN * NG, P_V = P_QK + (L::POS ? 0 : H * 2 * 4 * KT), P_O = P_V + H * KT, P_M = P_O + NG * H * 2, NCH = 2 * (2 * KT + NG),
        P_X = P_M + NCH * L::NMLP, NOP = P_X + nx();
    static constexpr int S_IN = DEC ? 1024 : 256, S_X = DEC ? 256 : 1024;
    static constexpr int O_QK = S_IN * P_QK, O_V = O_QK + 256 * (P_V - P_QK), O_O = O_V + 1024 * (P_O - P_V), O_M = O_O + 256 * (P_M - P_O), O_X = O_M + 256 * (P_X - P_M),
        VF = O_X + S_X * (NOP - P_X);
    static constexpr int off(int n)
    {
        return n < P_QK ? S_IN * n : n < P_V ? O_QK + 256 * (n - P_QK) : n < P_O ? O_V + 1024 * (n - P_V) : n < P_M ? O_O + 256 * (n - P_O) : n < P_X ? O_M + 256 * (n - P_M) : O_X + S_X * (n - P_X);
    }
    // f32 vector groups: output projection, MLP hidden, then the layer's own (merge, embedding, expand, head)
    static constexpr int F_BO = 0, F_B1 = F_BO + NG, F_X = F_B1 + 4 * NG, NF = F_X + 64;
    static constexpr int VH = VF + 32 * NF, UNITS = (VH + 3 * 2 * C + 15) / 16;
    // P: [head][16-key tile][K half][query] 16 bytes; score bias: [head][8-key group][key half][query] 16 bytes (f32)
    static constexpr int TAB_UNITS = H * (L::POS ? 8 : 16) * 64;
};
// the window token of lane l of wave wv. Encoders: token rows 4 wv .. 4 wv + 3. Decoders: one sub-token of the 2x2 patch
// expand per half-wave (the expand's output rows differ per sub-token), so wave wv holds the token rows of parity wv.
template <bool DEC> HFN int htoken(int wv, int l)
{
    if (!DEC) return 32 * wv + l;
    const int m = l & 15;
    return 8 * (2 * (m >> 2) + wv) + 2 * (m & 3) + (l >> 4);
}

// row r of operand n: its 16x16 fragment (weights base, byte offset) and the row in the fragment
template <class T> HFN void hsrc(const uint8_t* w0, int n, int r, const uint8_t*& w, int& src, int& row)
{
    using L = typename T::L;
    constexpr int C = T::C, KT = T::KT, H = T::H, NG = T::NG;
    w = w0 + L::CB;
    row = r;
    int t;
    if (n < T::P_QK)
    {
        w = w0;
        if constexpr (T::KIN > 0)
        {
            const int g = n / T::KIN, ks = n % T::KIN;
            if constexpr (T::DEC) { const int o = C * (r >> 3) + 8 * g + (r & 7); src = 512 * ks + 32 * L::CL * (o >> 4); row = o & 15; }
            else { src = 2 * C + 512 * ks + 512 * L::KE * (g >> 1); row = 8 * (g & 1) + r; }
        }
        return;
    }
    if (n < T::P_V) { n -= T::P_QK; const int kt = n % KT, g = n / KT % 4, j = n / (4 * KT) % 2, h = n / (8 * KT); t = L::T_QKV + ((h * 3 + j) * KT + kt) * 2 + (g >> 1); row += 8 * (g & 1); }
    else if (n < T::P_O) { n -= T::P_V; t = L::T_QKV + ((n / KT * 3 + 2) * KT + n % KT) * 2 + (r >> 4); row = r & 15; }
    else if (n < T::P_M) { n -= T::P_O; const int hs = n % (2 * H), g = n / (2 * H); t = L::T_WO + hs * KT + (g >> 1); row += 8 * (g & 1); }
    else if (n < T::P_X)
    {
        n -= T::P_M;
        const int c = n / T::NCH, ks = n % T::NCH / (T::NCH / 2), i = n % (T::NCH / 2);
        const int g = i < 2 * KT ? i / KT : i - 2 * KT;
        t = 2 * KT * c + (i < 2 * KT ? L::T_W1 + i % KT * 2 + ks : L::T_W2 + ks * KT + (g >> 1));
        row += 8 * (g & 1);
    }
    else
    {
        n -= T::P_X;
        if constexpr (T::DEC)
        {
            const int kt = n % KT, g = n / KT;
            src = L::HW + 512 * kt + 512 * KT * (g >> 1);
            row += 8 * (g & 1);
            return;
        }
        else { t = L::T_PM + n % (4 * KT) * L::PMT + 2 * (n / (4 * KT)) + (r >> 4); row = r & 15; }
    }
    src = L::src_of(t);
}
// f32 vector group g: 8 halves at byte offset src of w
template <class T> HFN bool hvec(const uint8_t* w0, int g, const uint8_t*& w, int& src)
{
    using L = typename T::L;
    w = w0 + L::CB;
    if (g < T::F_B1) { src = L::BO + 16 * g; return true; }
    if (g < T::F_X) { src = L::B1 + 16 * (g - T::F_B1); return true; }
    g -= T::F_X;
    if constexpr (!T::DEC)
    {
        if (g < 2 * L::PMT) { src = L::PMB + 16 * g; return true; }
        g -= 2 * L::PMT;
        if (L::CIN != 0 && g < T::NG) { w = w0; src = 16 * g; return true; }
    }
    else
    {
        if (g < 2 * L::EXPN) { w = w0; src = L::EXPB + 16 * g; return true; }
        g -= 2 * L::EXPN;
        if (g < L::NOUTA / 8) { src = L::HB + 16 * g; return true; }
    }
    return false;
}
template <class T> __device__ void half_prep(const PwinParams& p, uint8_t* img, uint8_t* tab)
{
    using L = typename T::L;
    const int idx = blockIdx.x * 128 + threadIdx.x, at = 16 * idx;
    if (at < T::VF)
    {
        // operand and row: 256 bytes per 8 rows
        int n, r;
        const bool wide = (T::DEC && at < T::O_QK) || (at >= T::O_V && at < T::O_O) || (!T::DEC && at >= T::O_X);
        n = at < T::O_QK ? at / T::S_IN : at < T::O_V ? T::P_QK + (at - T::O_QK) / 256 : at < T::O_O ? T::P_V + (at - T::O_V) / 1024 : at < T::O_M ? T::P_O + (at - T::O_O) / 256
            : at < T::O_X ? T::P_M + (at - T::O_M) / 256 : T::P_X + (at - T::O_X) / T::S_X;
        const int in = at - T::off(n); // byte in the operand
        r = (wide ? 8 * (in >> 8) : 0) + (in >> 4 & 7);
        const uint8_t* w; int src, row;
        hsrc<T>(p.w, n, r, w, src, row);
        const u8v v = img_tile(w, src, row);
        const int kh = in >> 7 & 1;
        ((u4v*)img)[idx] = (u4v){v[4 * kh], v[4 * kh + 1], v[4 * kh + 2], v[4 * kh + 3]};
        return;
    }
    if (at < T::VH)
    {
        const int u = (at - T::VF) / 16;
        const uint8_t* w; int src;
        if (hvec<T>(p.w, u >> 1, w, src))
        {
            float f[4];
            for (int i = 0; i < 4; ++i) f[i] = (float)wload(w, src + 8 * (u & 1) + 2 * i);
            ((u4v*)img)[idx] = (u4v){__builtin_bit_cast(uint32_t, f[0]), __builtin_bit_cast(uint32_t, f[1]), __builtin_bit_cast(uint32_t, f[2]), __builtin_bit_cast(uint32_t, f[3])};
        }
        return;
    }
    if (idx < T::UNITS)
    {
        const int b = at - T::VH, k = b / (2 * L::C), src = (k == 0 ? L::G1 : k == 1 ? L::G2 : L::B2) + b % (2 * L::C);
        u4v v;
        for (int j = 0; j < 4; ++j) v[j] = pack2(wload(p.w + L::CB, src + 4 * j), wload(p.w + L::CB, src + 4 * j + 2));
        ((u4v*)img)[idx] = v;
        return;
    }
    const int b = idx - T::UNITS;
    if (b >= T::TAB_UNITS) return;
    // table entries (query q, key) of head h: pwin_prep_at's fragment order
    const int slot = b & 63, q = htoken<T::DEC>(slot >> 5, slot & 31), qt = q >> 4, r = q & 15;
    const auto entry = [&](int h, int key) {
        const int kt = key >> 4, c = key & 15;
        return wload(p.w + L::CB, L::BIAS + 8192 * h + 512 * (4 * kt + qt) + 64 * (r & 7) + 16 * ((c & 7) >> 1) + 2 * (c & 1) + 4 * (r >> 3) + 8 * (c >> 3));
    };
    u4v v;
    if (L::POS)
        for (int j = 0; j < 4; ++j) { const int h = b >> 9, k = 8 * (b >> 6 & 7) + 2 * j; v[j] = pack2(entry(h, k), entry(h, k + 1)); }
    else
        for (int j = 0; j < 4; ++j) v[j] = __builtin_bit_cast(uint32_t, (float)entry(b >> 10, 4 * (b >> 6 & 15) + j));
    ((u4v*)tab)[b] = v;
}

// ---------------------------------------------------------------- the block
// Shared memory of a window. V^T operands: head h, key tile kt, channel group cg (8 channels), K half: 128 bytes each.
// The normalised rows a wave feeds its V products from (its own 32 tokens only) lie in the very bytes its V^T results
// go to, which it writes after its last read, so they need no memory of their own.
HFN constexpr uint32_t hvt(int h, int kt, int cg, int kh) { return 4096u * h + 1024u * kt + 256u * cg + 128u * kh; }

template <class T> struct HWave
{
    static constexpr bool DEC = T::DEC;
    uint32_t l, hf, m, a, b; // lane; half; lane in the half; byte offset of an 8-row operand's row, of a 32-row one's
    int wv, tok, tx, ty;
    uint32_t wo;             // byte offset of this wave's token rows inside a head's V^T
    uint32_t awo, bwo, m16;  // a + wo, b + wo, 16 m
    HFN HWave()
    {
        l = lane_id(); hf = l >> 4; m = l & 15; a = (m >> 1) * 16; b = (l >> 3) * 256 + (l & 7) * 16;
        wv = __builtin_amdgcn_readfirstlane(threadIdx.z);
        tok = htoken<DEC>(wv, (int)l); tx = tok & 7; ty = tok >> 3;
        wo = DEC ? 128u * wv : 2048u * wv;
        awo = a + wo; bwo = b + wo; m16 = 16 * m;
        // opaque: the constant parts of an address then stay in the instruction's offset field
        asm("" : "+v"(a), "+v"(b), "+v"(awo), "+v"(bwo), "+v"(m16));
    }
    // this wave's token row r (0..3), relative to wo
    static HFN uint32_t row(int r) { return DEC ? 1024u * r : 1024u * (r >> 1) + 128u * (r & 1); }
};
// normalised rows: K half kk (2 ks + kh) of the 8 tokens of a row; one head's V^T bytes for C = 32 (head 1's), both for 64
template <class T> HFN constexpr uint32_t hrow(int kk) { return T::KT == 2 ? 4096u + 256u * kk : 4096u * (kk >> 2) + 256u * (kk & 3); }
template <class T> HFN u4v hf16(const uint8_t* img, int k, int g) { return *(hconst<u4v>*)(hconst<uint8_t>*)(img + T::VH + 2 * T::C * k + 16 * g); }

template <class T> struct HBlock
{
    using L = typename T::L;
    static constexpr int C = T::C, KT = T::KT, H = T::H, NG = T::NG, D = HALF_DW;
    const PwinParams& p; const uint8_t* img; const uint8_t* tab; uint8_t* s;
    const HWave<T> w;
    const HOne o;
    op_t q[D];           // weight operands in flight
    uint32_t la, lb;     // w.a and w.b again, opaque in every phase: constant offsets then fold into the loads instead of
                         // becoming registers that live through the whole block
    uint32_t X[C / 2];   // x0
    uint32_t Y[C / 2];   // result
    f8v acc[NG];

    HFN HBlock(const PwinParams& p_, const uint8_t* img_, const uint8_t* tab_, uint8_t* s_) : p(p_), img(img_), tab(tab_), s(s_) { base(); }
    HFN void base() { la = w.a; lb = w.b; asm volatile("" : "+v"(la)); asm volatile("" : "+v"(lb)); }

    // weight operand n (c1: byte offset of the MLP chunk)
    HFN void fill(int n, uint32_t c1 = 0)
    {
        if (n >= T::NOP) return;
        const int at = T::off(n);
        if ((T::DEC && n < T::P_QK) || (!T::DEC && n >= T::P_X)) q[n % D] = hload2(img, la + 256 * w.hf, c1 + 512u * w.wv, at); // an operand per half-wave and wave
        else if (n >= T::P_V && n < T::P_O) q[n % D] = hload2(img, lb, c1, at);
        else q[n % D] = hload2(img, la, c1, at);
    }
    // product n, then the request for operand n + D
    HFN f8v step(int n, const op_t& b, const f8v& c, uint32_t c1 = 0)
    {
        hfence();
        const f8v d = hmma(q[n % D], b, c);
        hfence();
        fill(n + D, c1);
        return d;
    }
    // f32 vector g (the same 8 values in every lane)
    HFN f8v vec(int g, uint32_t vo = 0, uint32_t so = 0) const
    {
        const uint32_t im = T::VF + 32 * g;
        return __builtin_bit_cast(f8v, hop(hload(img, vo, so, im), hload(img, vo, so, im + 16)));
    }
    HFN f8v lvec(uint32_t vo, uint32_t so, uint32_t im) const { return __builtin_bit_cast(f8v, hop(hload(tab, vo, so, im), hload(tab, vo, so, im + 1024))); }

    HFN void start()
    {
#pragma unroll
        for (int i = 0; i < D; ++i) fill(i);
    }
    // ---- input: rows, their embedding, or the patch expand of the low-resolution rows + skip rows
    HFN void input()
    {
        const int X0 = 8 * (int)blockIdx.x - p.sx, Y0 = 8 * (int)blockIdx.y - p.sy;
        if constexpr (T::DEC)
        {
            const int W2 = p.W / 2, H2 = p.H / 2;
            const half_t* xl = (const half_t*)p.in + (size_t)(mirror(Y0 / 2 + (int)(w.m >> 2), H2) * W2 + mirror(X0 / 2 + (int)(w.m & 3), W2)) * L::CL;
            const half_t* sk = (const half_t*)p.skip + (size_t)(mirror(Y0 + w.ty, p.H) * p.W + mirror(X0 + w.tx, p.W)) * C;
            op_t x[T::KIN];
#pragma unroll
            for (int ks = 0; ks < T::KIN; ++ks) x[ks] = gload_row16(xl + 16 * ks);
            rows(sk);
            f8v b[NG];
#pragma unroll
            for (int g = 0; g < 2; ++g) b[g] = vec(T::F_X + g, 32 * NG * w.hf, 64u * NG * w.wv);
#pragma unroll
            for (int g = 0; g < NG; ++g)
            {
                f8v d = b[g];
#pragma unroll
                for (int ks = 0; ks < T::KIN; ++ks)
                {
                    d = step(g * T::KIN + ks, x[ks], d);
                    if (ks == 0 && g + 2 < NG) b[g + 2] = vec(T::F_X + g + 2, 32 * NG * w.hf, 64u * NG * w.wv);
                }
                const u4v e = hpack(d);
#pragma unroll
                for (int j = 0; j < 4; ++j) { const uint32_t ej = e[j]; X[4 * g + j] = hbits(hpair(ej) + hpair(X[4 * g + j])); }
            }
        }
        else
        {
            const int at = mirror(Y0 + w.ty, p.H) * p.W + mirror(X0 + w.tx, p.W);
            if constexpr (L::CIN != 0)
            {
                op_t x[T::KIN];
#pragma unroll
                for (int ks = 0; ks < T::KIN; ++ks) x[ks] = gload_row16((const half_t*)p.in + (size_t)at * L::CIN + 16 * ks);
                f8v b[NG];
#pragma unroll
                for (int g = 0; g < NG; ++g) b[g] = vec(T::F_X + 2 * L::PMT + g);
#pragma unroll
                for (int g = 0; g < NG; ++g)
                {
#pragma unroll
                    for (int ks = 0; ks < T::KIN; ++ks) b[g] = step(g * T::KIN + ks, x[ks], b[g]);
                    const u4v e = hpack(b[g]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) X[4 * g + j] = hmax2(e[j], 0); // relu
                }
            }
            else
                rows((const half_t*)p.in + (size_t)at * C);
        }
    }
    HFN void rows(const half_t* x)
    {
#pragma unroll
        for (int g = 0; g < NG; ++g)
        {
            const u4v v = *(const u4v*)(x + 8 * g);
#pragma unroll
            for (int j = 0; j < 4; ++j) X[4 * g + j] = v[j];
        }
    }
    // ---- L2 norm: rows x0 * (rsqrt(sum x0^2) * g1), as operands and in shared memory for this wave's V products
    HFN void norm(op_t (&R)[KT])
    {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < C / 2; ++j)
        {
            const hv2 v = hpair(X[j]), sq = v * v;
            ss = o.add(ss, sq[0]);
            ss = o.add(ss, sq[1]);
        }
        asm("" : "+v"(ss)); // the compiler would merge the last sum with the rounding to f16 (one rounding instead of two)
        const hv2 r16 = (hv2)half_rsqrt((half_t)ss);
        const uint32_t at = w.wo + (T::DEC ? 1024u * (w.m >> 2) : 1024u * (w.l >> 4) + 128u * (w.l >> 3 & 1)) + 16u * w.tx;
#pragma unroll
        for (int kk = 0; kk < 2 * KT; ++kk)
        {
            const u4v g = hf16<T>(img, 0, kk);
            u4v h;
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const uint32_t gj = g[j];
                h[j] = hbits(hpair(X[4 * kk + j]) * (r16 * hpair(gj)));
                R[kk >> 1][4 * (kk & 1) + j] = h[j];
            }
            *(u4v*)(s + at + hrow<T>(kk)) = h;
        }
    }
    // ---- V^T of this wave's 32 keys: result rows = keys, lanes = a head's 32 channels
    HFN void values()
    {
        u4v v[H][4];
        const auto row = [&](int i) { const uint32_t r = HWave<T>::row(i % 4); const int ks = i / 4 % KT; return hlds2(s, w.awo, r + hrow<T>(2 * ks), r + hrow<T>(2 * ks + 1)); };
        constexpr int N = H * KT * 4;
        op_t x[HALF_DL];
#pragma unroll
        for (int i = 0; i < HALF_DL; ++i) x[i] = row(i);
#pragma unroll
        for (int h = 0; h < H; ++h)
        {
            f8v d[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) d[r] = splat8(0.0f);
#pragma unroll
            for (int ks = 0; ks < KT; ++ks)
            {
                const int n = T::P_V + h * KT + ks;
#pragma unroll
                for (int r = 0; r < 4; ++r)
                {
                    const int i = 4 * (h * KT + ks) + r;
                    hfence();
                    d[r] = hmma(x[i % HALF_DL], q[n % D], d[r]);
                    hfence();
                    if (i + HALF_DL < N) x[i % HALF_DL] = row(i + HALF_DL);
                    if (ks == KT - 1) v[h][r] = hpack(d[r]);
                }
                fill(n + D);
            }
        }
        // the rows read above are dead: their bytes take the results
#pragma unroll
        for (int h = 0; h < H; ++h)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                *(u4v*)(s + w.bwo + (HWave<T>::row(r) + 4096u * h)) = v[h][r];
    }
    // ---- position-only attention: O = P V
    HFN void attend_pos(op_t (&O)[H][2])
    {
        {
            op_t R[KT];
            norm(R);
        }
        values();
        const auto table = [&](int i) { const uint32_t at = 2048u * i; return hop(hload(tab, 16 * w.l, 512u * w.wv, at), hload(tab, 16 * w.l, 512u * w.wv, at + 1024)); };
        const auto rows_v = [&](int i) { const int h = i / 16, kt = i / 4 % 4, g = i % 4; return hlds2(s, w.a, hvt(h, kt, g, 0), hvt(h, kt, g, 1)); };
        op_t P[HALF_DB], x[HALF_DL];
#pragma unroll
        for (int i = 0; i < HALF_DB; ++i) P[i] = table(i);
        hsync();
#pragma unroll
        for (int i = 0; i < HALF_DL; ++i) x[i] = rows_v(i);
#pragma unroll
        for (int h = 0; h < H; ++h)
        {
            f8v d[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) d[g] = splat8(0.0f);
#pragma unroll
            for (int kt = 0; kt < 4; ++kt)
            {
                const int t = 4 * h + kt;
#pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    const int i = 4 * t + g;
                    hfence();
                    d[g] = hmma(x[i % HALF_DL], P[t % HALF_DB], d[g]);
                    hfence();
                    if (i + HALF_DL < 16 * H) x[i % HALF_DL] = rows_v(i + HALF_DL);
                    if (kt == 3)
                    {
                        const u4v v = hpack(d[g]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) O[h][g >> 1][4 * (g & 1) + j] = v[j];
                    }
                }
                if (t + HALF_DB < 4 * H) P[t % HALF_DB] = table(t + HALF_DB);
            }
        }
    }
    // ---- learned attention: query x key + bias, softmax over the 64 keys, O = P V. Shared memory: V^T as above, then
    // the keys' rows (8-key group kg = token row, 16 channels per tile ds)
    static HFN constexpr uint32_t hkey(int h, int kg, int ds, int kh) { return 4096u * H + 4096u * h + 512u * kg + 256u * ds + 128u * kh; }
    HFN void attend(op_t (&O)[H][2])
    {
        op_t Q[H][2];
        {
            op_t R[KT];
            norm(R);
            const uint32_t ka = hkey(0, 0, 0, 0) + 512u * w.ty + 16u * w.tx;
#pragma unroll
            for (int h = 0; h < H; ++h)
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int g = 0; g < 4; ++g)
                    {
                        f8v d = splat8(0.0f);
#pragma unroll
                        for (int kt = 0; kt < KT; ++kt) d = step(T::P_QK + ((h * 2 + j) * 4 + g) * KT + kt, R[kt], d);
                        const u4v v = hpack(d);
                        if (j == 1)
                            *(u4v*)(s + ka + 4096u * h + 128u * g) = v;
                        else
#pragma unroll
                            for (int i = 0; i < 4; ++i) Q[h][g >> 1][4 * (g & 1) + i] = v[i];
                    }
        }
        values();
        const auto bias = [&](int i) { return lvec(16 * w.l, 512u * w.wv, 2048u * i); };
        const auto keys = [&](int i) { const int h = i / 16, kg = i / 2 % 8, ds = i % 2; return hlds2(s, w.a, hkey(h, kg, ds, 0), hkey(h, kg, ds, 1)); };
        f8v b[HALF_DB];
#pragma unroll
        for (int i = 0; i < HALF_DB; ++i) b[i] = bias(i);
        hsync();
#pragma unroll
        for (int h = 0; h < H; ++h)
        {
            op_t P[4], x[HALF_DL];
#pragma unroll
            for (int i = 0; i < HALF_DL; ++i) x[i] = keys(16 * h + i);
            float rs[2] = {0.0f, 0.0f}; // even and odd keys, as the two half-waves summed them
#pragma unroll
            for (int kg = 0; kg < 8; ++kg)
            {
                const int t = 8 * h + kg;
                f8v d = b[t % HALF_DB];
#pragma unroll
                for (int ds = 0; ds < 2; ++ds)
                {
                    const int i = 2 * kg + ds;
                    hfence();
                    d = hmma(x[i % HALF_DL], Q[h][ds], d);
                    hfence();
                    if (i + HALF_DL < 16) x[i % HALF_DL] = keys(16 * h + i + HALF_DL);
                    if (ds == 0 && t + HALF_DB < 8 * H) b[t % HALF_DB] = bias(t + HALF_DB);
                }
                const u4v sm = hsoftmax(d);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const uint32_t ej = sm[j];
                    const hv2 e = hpair(ej);
                    rs[0] = o.add(rs[0], e[0]);
                    rs[1] = o.add(rs[1], e[1]);
                    P[kg >> 1][4 * (kg & 1) + j] = ej;
                }
            }
            const hv2 rc = (hv2)half_reciprocal((half_t)(rs[0] + rs[1]));
#pragma unroll
            for (int kt = 0; kt < 4; ++kt)
#pragma unroll
                for (int j = 0; j < 8; ++j) { const uint32_t e = P[kt][j]; P[kt][j] = hbits(hpair(e) * rc); }
            const auto rows_v = [&](int i) { return hlds2(s, w.a, hvt(h, i % 4, i / 4, 0), hvt(h, i % 4, i / 4, 1)); };
#pragma unroll
            for (int i = 0; i < HALF_DL; ++i) x[i] = rows_v(i);
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                f8v e = splat8(0.0f);
#pragma unroll
                for (int kt = 0; kt < 4; ++kt)
                {
                    const int i = 4 * g + kt;
                    hfence();
                    e = hmma(x[i % HALF_DL], P[kt], e);
                    hfence();
                    if (i + HALF_DL < 16) x[i % HALF_DL] = rows_v(i + HALF_DL);
                }
                const u4v v = hpack(e);
#pragma unroll
                for (int j = 0; j < 4; ++j) O[h][g >> 1][4 * (g & 1) + j] = v[j];
            }
        }
    }
    // ---- output projection, residuals, MLP
    HFN f8v bias1(int c4, uint32_t vb) const { return vec(T::F_B1 + c4, 0, vb); }
    template <bool LAST> HFN void chunk(const op_t (&M)[KT], f8v (&b)[2], uint32_t c1, uint32_t vb)
    {
        base();
        constexpr int P0 = LAST ? T::P_X - T::NCH : T::P_M; // LAST: the operands ahead are the next phase's
        const uint32_t cc = LAST ? 0 : c1;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
        {
            const int n = P0 + ks * (T::NCH / 2);
            op_t h;
#pragma unroll
            for (int g = 0; g < 2; ++g)
#pragma unroll
                for (int kt = 0; kt < KT; ++kt) b[g] = step(n + g * KT + kt, M[kt], b[g], cc);
            hgelu16(b[0], b[1], h);
            if (!LAST || ks == 0)
#pragma unroll
                for (int g = 0; g < 2; ++g) b[g] = bias1(2 * (ks + 1) + g, vb); // the next 16 channels'
#pragma unroll
            for (int g = 0; g < NG; ++g) acc[g] = step(n + 2 * KT + g, h, acc[g], cc);
        }
    }
    HFN void mlp(const op_t (&O)[H][2])
    {
        op_t M[KT]; // MLP input x1 * g2: already the operands
        f8v b[2];
#pragma unroll
        for (int g = 0; g < 2; ++g) acc[g] = vec(T::F_BO + g);
#pragma unroll
        for (int g = 0; g < NG; ++g)
        {
#pragma unroll
            for (int hs = 0; hs < 2 * H; ++hs)
            {
                acc[g] = step(T::P_O + g * 2 * H + hs, O[hs >> 1][hs & 1], acc[g]);
                if (hs == 0 && g + 2 < NG) acc[g + 2] = vec(T::F_BO + g + 2);
                if (hs == 0 && g == NG - 1) b[0] = bias1(0, 0), b[1] = bias1(1, 0);
            }
            const u4v g2 = hf16<T>(img, 1, g), b2 = hf16<T>(img, 2, g);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const uint32_t gj = g2[j], bj = b2[j];
                const hv2 x1 = hpair(wm_cvt2(acc[g][2 * j], acc[g][2 * j + 1])) + hpair(X[4 * g + j]);
                M[g >> 1][4 * (g & 1) + j] = hbits(x1 * hpair(gj));
                const hv2 y = x1 + hpair(bj);
                acc[g][2 * j] = (float)y[0];
                acc[g][2 * j + 1] = (float)y[1];
            }
        }
#pragma unroll 1
        for (int c = 0; c < L::NMLP - 1; ++c) chunk<false>(M, b, 256u * T::NCH * c, 128u * c);
        chunk<true>(M, b, 0, 128u * (L::NMLP - 1));
#pragma unroll
        for (int g = 0; g < NG; ++g)
        {
            const u4v y = hpack(acc[g]);
#pragma unroll
            for (int j = 0; j < 4; ++j) Y[4 * g + j] = y[j];
        }
    }
    // ---- output
    template <int N> static HFN void store(half_t* dst, const uint32_t (&v)[N])
    {
#pragma unroll
        for (int i = 0; i < N; i += 4) gstore16(dst + 2 * i, (u4v){v[i], v[i + 1], v[i + 2], v[i + 3]});
    }
    HFN void output()
    {
        const int X0 = 8 * (int)blockIdx.x - p.sx, Y0 = 8 * (int)blockIdx.y - p.sy, x = X0 + w.tx, y = Y0 + w.ty;
        const bool in = y >= 0 && y < p.H && x >= 0 && x < p.W;
        const size_t at = (size_t)(y * p.W + x);
        if constexpr (!T::DEC)
        {
            if (in) store((half_t*)p.out32 + at * C, Y);
            merge(X0, Y0);
        }
        else if constexpr (L::NOUTA != 0)
        {
            op_t v[KT];
#pragma unroll
            for (int i = 0; i < C / 2; ++i) v[i >> 3][i & 7] = Y[i];
            uint32_t r[L::NOUT / 2];
            f8v b[L::NOUT / 8];
#pragma unroll
            for (int g = 0; g < L::NOUT / 8; ++g) b[g] = vec(T::F_X + 2 * L::EXPN + g);
#pragma unroll
            for (int g = 0; g < L::NOUT / 8; ++g)
            {
#pragma unroll
                for (int kt = 0; kt < KT; ++kt) b[g] = step(T::P_X + g * KT + kt, v[kt], b[g]);
                const u4v e = hpack(b[g]);
#pragma unroll
                for (int j = 0; j < 4; ++j) r[4 * g + j] = e[j];
            }
#ifdef PWIN_HEAD_PACKED
            static_assert(L::NOUT == 32, "the packed head is made from the compact one");
            u4v words;
            uint32_t feature[2];
            packed_head(r, words, feature);
            if (in)
            {
                gstore16((half_t*)p.out24 + at * 8, words);
                *(uint64_t*)(p.out24 + (size_t)(p.W * p.H) * 16 + at * 8) = (uint64_t)feature[1] << 32 | feature[0];
            }
#else
            if (in) store((half_t*)p.out24 + at * L::NOUT, r);
#endif
        }
        else if (in)
            store((half_t*)p.out24 + at * C, Y);
    }
    // 2x2 patch merge: 16 merged tokens, each half-wave 8 of an output tile's 16 channels
    HFN void merge(int X0, int Y0)
    {
        hsync(); // every wave has read the V^T rows these replace
        // rows by (sub-token, K tile, K half, merged token)
        const uint32_t to = 512u * KT * (2 * (w.ty & 1) + (w.tx & 1)) + 16u * (4 * (w.ty >> 1) + (w.tx >> 1));
#pragma unroll
        for (int kk = 0; kk < 2 * KT; ++kk)
            *(u4v*)(s + to + 256u * kk) = (u4v){Y[4 * kk], Y[4 * kk + 1], Y[4 * kk + 2], Y[4 * kk + 3]};
        const int Ym = Y0 / 2 + (int)(w.m >> 2), Xm = X0 / 2 + (int)(w.m & 3);
        const bool in = Ym >= 0 && Ym < p.H / 2 && Xm >= 0 && Xm < p.W / 2;
        half_t* out = (half_t*)p.out24 + (size_t)(Ym * (p.W / 2) + Xm) * L::COUT;
        f8v b[L::PMT / 2];
#pragma unroll
        for (int v = 0; v < L::PMT / 2; ++v) b[v] = vec(T::F_X + 4 * v, 32 * w.hf, 64u * w.wv);
        hsync();
        constexpr int N = L::PMT / 2 * 4 * KT;
        const auto row = [&](int i) { const uint32_t r = 512u * (i % (4 * KT)); return hlds2(s, w.m16, r, r + 256); };
        op_t x[HALF_DL];
#pragma unroll
        for (int i = 0; i < HALF_DL; ++i) x[i] = row(i);
#pragma unroll
        for (int v = 0; v < L::PMT / 2; ++v)
        {
#pragma unroll
            for (int ks = 0; ks < 4 * KT; ++ks)
            {
                const int i = v * 4 * KT + ks;
                b[v] = step(T::P_X + i, x[i % HALF_DL], b[v]);
                if (i + HALF_DL < N) x[i % HALF_DL] = row(i + HALF_DL);
            }
            const int t = 2 * v + w.wv, g = t / (L::NPA / 16), u = t % (L::NPA / 16);
            const u4v r = hpack(b[v]);
            if (in && L::NPW - 16 * u > 8 * (int)w.hf) gstore16(out + L::NPW * g + 16 * u + 8 * w.hf, r);
        }
    }
};

template <class T> __device__ __forceinline__ void half_layer(const PwinParams& p, const uint8_t* __restrict__ img, const uint8_t* __restrict__ tab)
{
    constexpr int V = 4096 * T::H * (T::L::POS ? 1 : 2);
    __shared__ __attribute__((aligned(256))) uint8_t s[V > 128 * T::C ? V : 128 * T::C];
    HBlock<T> b(p, img, tab, s);
    b.start();
    b.input();
    {
        op_t O[T::H][2];
        if constexpr (T::L::POS) b.attend_pos(O); else b.attend(O);
        b.mlp(O);
    }
    b.output();
}

// While a chained window waits for its producers, its waves read the layer's weights once (4 KB per wave and load), so
// that the first products find them in the cache instead of waiting for the memory.
#ifndef PWIN_TOUCH_N
#define PWIN_TOUCH_N 1
#endif
#if defined(PWIN_DATAFLOW) && PWIN_TOUCH_N > 0
HFN uint32_t pwin_touch_at(uint32_t width, uint32_t waves, uint32_t bytes)
{
    const uint32_t wave = (blockIdx.y * ((width + 15u) / 8u) + blockIdx.x) * waves + threadIdx.z;
    return (4096u * wave) % bytes + 128u * threadIdx.x;
}
#define PWIN_TOUCH(WAVES, BYTES)                                                                                       \
    uint32_t touched[PWIN_TOUCH_N];                                                                                    \
    {                                                                                                                  \
        const uint32_t at = pwin_touch_at(p.W, WAVES, BYTES);                                                          \
        _Pragma("unroll") for (int i = 0; i < PWIN_TOUCH_N; ++i)                                                       \
            touched[i] = *(const uint32_t*)(g_img + (at + (uint32_t)i * (BYTES / PWIN_TOUCH_N / 4096u * 4096u)) % BYTES); \
        asm volatile("" ::: "memory");                                                                                 \
    }
#define PWIN_TOUCHED                                                                                                   \
    _Pragma("unroll") for (int i = 0; i < PWIN_TOUCH_N; ++i) asm volatile("" : : "v"(touched[i]));
#else
#define PWIN_TOUCH(WAVES, BYTES)
#define PWIN_TOUCHED
#endif

#define HALF_LAYER(NAME, DEC, ...)                                                                                     \
    using NAME##_L = __VA_ARGS__;                                                                                      \
    using NAME##_T = HLayer<NAME##_L, DEC>;                                                                            \
    __device__ __attribute__((aligned(256))) uint8_t g_img[16 * NAME##_T::UNITS];                                      \
    __device__ __attribute__((aligned(256))) uint8_t g_tab[16 * NAME##_T::TAB_UNITS];                                  \
    extern "C" __device__ __attribute__((used)) uint32_t d4r_prep_blocks = (NAME##_T::UNITS + NAME##_T::TAB_UNITS + 127) / 128; \
    extern "C" __device__ __attribute__((used)) uint32_t d4r_block_z = 2;                                              \
    extern "C" __device__ __attribute__((used)) uint32_t d4r_prep_key_offset = 64; /* prep reads only p.w */           \
    extern "C" __global__ void __launch_bounds__(128) NAME##_prep(PwinParams p) { half_prep<NAME##_T>(p, g_img, g_tab); } \
    extern "C" __global__ void __launch_bounds__(64) PWIN_VGPR NAME(PwinParams p)                                      \
    {                                                                                                                  \
        PWIN_TOUCH(2, 16u * NAME##_T::UNITS)                                                                           \
        PWIN_FLOW_WAIT(p);                                                                                             \
        PWIN_TOUCHED                                                                                                   \
        half_layer<NAME##_T>(p, g_img, g_tab);                                                                         \
        PWIN_FLOW_SIGNAL(p);                                                                                           \
    }
#define HALF_POS_ENCODER(NAME, H, C, COUT, CIN) HALF_LAYER(NAME, false, PwinEmbLayout<H, C, COUT, true, CIN>)
#define HALF_POS_DECODER(NAME, H, C, CL, NOUT, NOUTA) HALF_LAYER(NAME, true, PwinDecLayout<H, C, CL, true, NOUT, NOUTA>)
#define HALF_ENCODER(NAME, H, C, COUT) HALF_LAYER(NAME, false, PwinEmbLayout<H, C, COUT, false, 0>)
#define HALF_DECODER(NAME, H, C, CL) HALF_LAYER(NAME, true, PwinDecLayout<H, C, CL, false, 0, 0>)
