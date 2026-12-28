// The token-lane Swin block (../m/swin_tok.h) for the native parts of ZLUDA-compiled texture kernels: preset L's
// enc0 (enc0l_tail.hip) and dec0 (dec0l_block.hip).
#pragma once

// The Swin sources are written against the HIP headers; a texture tail is built without them. These are the
// runtime names they use.
#ifndef HIP_INCLUDE_HIP_HIP_RUNTIME_H
#define D4R_NO_HIP_RUNTIME
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __forceinline__ inline __attribute__((always_inline))
#define __shared__ __attribute__((shared))
typedef __SIZE_TYPE__ size_t;
struct d4r_tid_t
{
    struct X { __attribute__((device, always_inline)) operator unsigned() const { return __builtin_amdgcn_workitem_id_x(); } } x;
    struct Z { __attribute__((device, always_inline)) operator unsigned() const { return __builtin_amdgcn_workitem_id_z(); } } z;
};
static const d4r_tid_t threadIdx;
__attribute__((device, always_inline)) static inline void __syncthreads()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}
#endif

// 1.0 for the k32 rounding of the D4R_SWIN_K32_MIX variant (see mix2 in ../m/swin_common.h). The prep kernel stores
// it, so that it is not a constant to the compiler.
__attribute__((device, used)) float d4r_swin_one = 1.0f;
#define MIX_ONE d4r_swin_one

namespace d4r_swin
{
#ifdef D4R_L_WIDENED
// The vkhip stages (enc0l_net.hip, dec0l_net.hip): the numerics of the shared layers (docs/approximations.md), which keep
// more precision than NVIDIA's: f32 accumulators through the GEMM chains, f16 intermediate activations, FP8 only where a
// result is stored. The P V key order and Q's K grouping stay out: they only move rare f32 roundings.
#define SWIN_F32ACC
#define SWIN_NO_Q8
#define SWIN_TOK_NATURAL
#define SWIN_APPROX_RECIP
#define SWIN_UNSCALED // true f16 operands: no 2^-16 and 2^16 factors around every k32 step
#else
#define SWIN_EXACT
// The original code is ZLUDA's compile of the PTX; these make the f32 arithmetic the same instruction for
// instruction where it is not exact (see ../m/swin_tok.h, ../m/swin_common.h): the K order and the C operand of
// the FP8 WMMAs, the key order of the f16 P V product, and the hardware reciprocals.
#define SWIN_TOK_NATURAL
#ifndef D4R_SWIN_K32_MIX
#define K32_NO_MIX
#endif
#define SWIN_PV_ZLUDA_ORDER
#define SWIN_APPROX_RECIP
#endif
#ifdef D4R_TEX_GFX11
#ifdef D4R_TEX_GFX11_SCALED
#define SWIN_GFX11_ROW
#define SWIN_GFX11_SCALED
#else
#error "D4R_TEX_GFX11 requires the validated scaled-half operand path"
#endif
#endif
#if !defined(D4R_FP8_WMMA) && !defined(D4R_TEX_GFX11_SCALED)
#define D4R_FP8_WMMA
#endif
#include "../m/swin_common.h"
#include "../m/swin_tok.h"

#ifdef D4R_L_WIDENED
// ---- e4m3 rounding for the vkhip stages. Equal to direct_codes8x2 / decode4 of it for every f16 input but NaN (which
// becomes +-448; the stages' inputs are decoded e4m3 codes and their sums stay finite).
// With e = the exponent bits of max(|v|, 2^-6), |v| + 128 e has an ulp of e / 8, the e4m3 spacing at v (2^-9 below 2^-6):
// one fma rounds to nearest even, its low mantissa bits hold the code, and subtracting 128 e again leaves the value.
struct l_round
{
    uint32_t e, t; // two halves each: 2^exponent and the rounded sum
};
__device__ __forceinline__ hv2 l_pk_min(hv2 v, float c)
{
    hv2 r; // asm: the builtin would first canonicalize v
    asm("v_pk_min_f16 %0, %1, %2 op_sel_hi:[1,0]" : "=v"(r) : "v"(v), "s"((uint32_t)__builtin_bit_cast(uint16_t, (half_t)c)));
    return r;
}
__device__ __forceinline__ hv2 l_pk_max(hv2 v, float c)
{
    hv2 r;
    asm("v_pk_max_f16 %0, %1, %2 op_sel_hi:[1,0]" : "=v"(r) : "v"(v), "s"((uint32_t)__builtin_bit_cast(uint16_t, (half_t)c)));
    return r;
}
// mag: |v|, at most 448
__device__ __forceinline__ l_round l_quant(hv2 mag)
{
    l_round r;
    r.e = __builtin_bit_cast(uint32_t, l_pk_max(mag, 0.015625f)) & 0x7c007c00u;
    r.t = __builtin_bit_cast(uint32_t, __builtin_elementwise_fma(__builtin_bit_cast(hv2, r.e), (hv2){128.0f16, 128.0f16}, mag));
    return r;
}
__device__ __forceinline__ hv2 l_abs(hv2 v) { return __builtin_bit_cast(hv2, __builtin_bit_cast(uint32_t, v) & 0x7fff7fffu); }
// the rounded magnitudes
__device__ __forceinline__ hv2 l_mag(l_round r)
{
    return __builtin_elementwise_fma(__builtin_bit_cast(hv2, r.e), (hv2){-128.0f16, -128.0f16}, __builtin_bit_cast(hv2, r.t));
}
__device__ __forceinline__ hv2 l_signed(hv2 mag, hv2 sign)
{
    return __builtin_bit_cast(hv2, (__builtin_bit_cast(uint32_t, mag) & 0x7fff7fffu) | (__builtin_bit_cast(uint32_t, sign) & 0x80008000u));
}
#ifdef SWIN_LEAN
// four codes with the signs of a and b, in element order. t = (E + 7) 1024 + k for a code 8 (E - 9) + k: the code is
// t + (t >> 7) - 128 in its low byte, which the 16-bit product with 258 has in its high byte.
__device__ __forceinline__ uint32_t l_pack(l_round ra, l_round rb, hv2 a, hv2 b)
{
    const u16x2 k = {258, 258}, o = {0x8000, 0x8000};
    const uint32_t ca = __builtin_bit_cast(uint32_t, (u16x2)(__builtin_bit_cast(u16x2, ra.t) * k + o));
    const uint32_t cb = __builtin_bit_cast(uint32_t, (u16x2)(__builtin_bit_cast(u16x2, rb.t) * k + o));
    const uint32_t m = __builtin_amdgcn_perm(cb, ca, 0x07050301u);
    const uint32_t s = __builtin_amdgcn_perm(__builtin_bit_cast(uint32_t, b), __builtin_bit_cast(uint32_t, a), 0x07050301u);
    return (s & 0x80808080u) | (m & 0x7f7f7f7fu);
}
#else
// their codes, in the low byte of each half (plain 32-bit ops: neither half borrows or carries)
__device__ __forceinline__ uint32_t l_code(l_round r) { return (r.t - r.e) + (r.e >> 7) - 0x1c481c48u; }
// four codes with the signs of a and b, in element order
__device__ __forceinline__ uint32_t l_pack(l_round ra, l_round rb, hv2 a, hv2 b)
{
    const uint32_t m = __builtin_amdgcn_perm(l_code(rb), l_code(ra), 0x06040200u);
    const uint32_t s = __builtin_amdgcn_perm(__builtin_bit_cast(uint32_t, b), __builtin_bit_cast(uint32_t, a), 0x07050301u);
    return (s & 0x80808080u) | (m & 0x7f7f7f7fu);
}
#endif
__device__ __forceinline__ uint32_t l_codes4(hv2 a, hv2 b) { return l_pack(l_quant(l_pk_min(l_abs(a), 448.0f)), l_quant(l_pk_min(l_abs(b), 448.0f)), a, b); }
__device__ __forceinline__ hv2 l_q8(hv2 v) { return l_signed(l_mag(l_quant(l_pk_min(l_abs(v), 448.0f))), v); }
// a matrix operand whose complete 16 K values are already in this lane
__device__ __forceinline__ void l_k32(T16& acc, h16 a0, wm_u8v b0, h16 a1, wm_u8v b1)
{
    acc.f = wm_mma11(__builtin_bit_cast(wm_u8v, a0), b0, acc.f);
    acc.f = wm_mma11(__builtin_bit_cast(wm_u8v, a1), b1, acc.f);
}
typedef uint32_t l_u4 __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(3))) l_u4 l_lds4;
typedef __attribute__((address_space(3))) uint32_t l_lds1;
#endif
} // namespace d4r_swin
