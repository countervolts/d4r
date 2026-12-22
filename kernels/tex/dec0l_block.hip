// Native block of preset L's unfolded rrlite_dec0_4x4, RDNA4 native FP8 or gfx11 scaled FP16 WMMA.
//
// The original kernel is, per 8x8-pixel block (one wave): the patch expand of the block's 16 half-resolution
// tokens (K 64 -> 4 x 32 channels), x0 = f16(q8(expand) + skip) with enc0's pixel tokens as the skip input, a
// Swin block (C 32, 2 heads, 4x4 windows), and output code that turns the block's f16 result into four surfaces.
// make_ptx.py keeps the output code as ZLUDA's compile of the PTX and replaces everything before it with a call
// of d4r_dec0l_block. The function leaves the block's result in shared memory in the register layout the
// output code reads (the D fragments of NVIDIA's last 16 MMAs), which the edited PTX loads back.
// The arithmetic is the token-lane block of ../m/swin_tok.h in the order of ZLUDA's lowering (see
// enc0l_tail.hip): harness frames are byte-identical to the original kernel's.
#ifdef D4R_TEX_GFX11
#define D4R_WMMA_LAYOUT 12
#endif
#include "tex_common.h"

#if (!defined(D4R_TEX_FP8) && !defined(D4R_TEX_GFX11)) || D4R_WMMA_LAYOUT != 12
#error "dec0l_block.hip needs gfx12 native FP8 or D4R_TEX_GFX11 scaled operands"
#endif

#include "swin_tex.h"

namespace
{
using namespace d4r_swin;
constexpr int DC = 32, DNH = 2, DCIN = 64, DNT = DC / 16;
using DL = TokLayout<DC, DNH, 0, DCIN>;
constexpr TokTables<DC, DNH, 0, DCIN> g_dl_tok = make_tok_tables<DC, DNH, 0, DCIN>();
} // namespace

__attribute__((device)) d4r_swin::wslot g_dl_w16[DL::TOTAL];
__attribute__((device)) d4r_swin::h8 g_dl_c16[DL::CTOTAL];
#if SWIN_TOK_T16F_ON
__attribute__((device)) d4r_swin::f8v g_dl_c32[DL::CTOTAL]; // g_dl_c16 widened, for the accumulator tiles' starts
#endif
#ifdef D4R_TEX_PARALLEL_WINDOWS
DEV __attribute__((used)) uint32_t d4r_block_z = 4;
#endif
DEV __attribute__((used)) uint32_t d4r_prep_blocks = ((DL::TOTAL > DL::CTOTAL ? DL::TOTAL : DL::CTOTAL) + 127) / 128;
#ifdef D4R_TEX_GFX11_SCALED
// Re-read weights on both runtimes: NGX may recycle an address on feature
// recreation. This single-image module intentionally has no persistent cache.
DEV __attribute__((used)) uint32_t d4r_prep_key_at = 0;
DEV __attribute__((used)) uint32_t d4r_prep_identity_at = 0;
#else
// Existing gfx12 path: preserve its preparation policy.
DEV __attribute__((used)) uint32_t d4r_prep_key_at = 0 + 1;
#endif

struct Dec0LParams
{
    uint64_t w;
    uint8_t rest[160]; // 168-byte parameter block
};

KERNEL __attribute__((amdgpu_flat_work_group_size(128, 128))) void rrlite_dec0_4x4_prep(Dec0LParams prm)
{
    const int idx = (int)(__builtin_amdgcn_workgroup_id_x() * 128 + __builtin_amdgcn_workitem_id_x());
    const uint8_t* w = (const uint8_t*)prm.w;
    if (idx == 0)
        d4r_swin_one = (float)(prm.w != 0);
    if (idx < DL::TOTAL)
        expand_tok_weights(w, g_dl_w16, g_dl_tok.d, DL::NDESC, idx);
    if (idx < DL::CTOTAL)
    {
        expand_tok_consts(w, g_dl_c16, g_dl_tok.c, DL::NCONST, idx);
#if SWIN_TOK_T16F_ON
        for (int i = 0; i < 8; ++i)
            g_dl_c32[idx][i] = (float)g_dl_c16[idx][i];
#endif
    }
}

// in: e4m3 planes of 32 channels (two) over tw / 2 x th / 2 tokens; skip: one such plane over tw x th tokens
// (pixels). (sx, sy): offset of the block grid against the token grid; (bx, by): this block.
// Returns the shared-memory address of the result image: register R = 2 (4 m + j) + h of lane L (4 bytes at
// 4 (32 R + L)) is D register h of NVIDIA's MMA for token tile m (window) and column tile j, i.e. rows
// 16 m + (L >> 2) + 8 h, pair-order columns 8 j + 2 (L & 3), + 1 of the block's f16 output.
DEV uint32_t d4r_dec0l_block(uint64_t wp, uint64_t inp, uint64_t skipp, int32_t sx, int32_t sy, int32_t tw, int32_t th,
                             int32_t bx, int32_t by, uint32_t* direct = nullptr)
{
    using K = DL;
    constexpr int C = DC, NT = DNT, CIN = DCIN;
    const int lane = (int)lane_id(), l16 = lane & 15, hf = lane >> 4;
    (void)wp; // the images were prepared from it
#ifdef D4R_TEX_GFX11_SCALED
    const h8* const ch = g_dl_c16 + hf;
#if SWIN_TOK_T16F_ON
    const f8v* const cf = g_dl_c32 + hf;
#else
    const f8v* const cf = nullptr;
#endif
    const tok_weight* const wl = (const tok_weight*)g_dl_w16 + l16;
#ifdef SWIN_L_BUFFER_WEIGHTS
    auto wt = [&](int dst, int nt_count, int kc, int st, int nt) { return tok_weight_image(wl, dst + ((kc * 2 + st) * nt_count + nt) * 16, l16); };
#else
    auto wt = [&](int dst, int nt_count, int kc, int st, int nt) { return wl[dst + ((kc * 2 + st) * nt_count + nt) * 16]; };
#endif
#else
    uintptr_t chv = (uintptr_t)(g_dl_c16 + hf), wlv = (uintptr_t)((const gop*)g_dl_w16 + 2 * l16 + hf);
    asm("" : "+v"(chv));
    asm("" : "+v"(wlv));
    const h8* const ch = (const h8*)chv;
    const f8v* const cf = nullptr; // the gfx12 path keeps the f16 constants
    const gop* const wl = (const gop*)wlv;
    auto wt = [&](int dst, int nt_count, int kc, int st, int nt) { return wl[2 * (dst + ((kc * 2 + st) * nt_count + nt) * 16)]; };
#endif

#ifdef D4R_L_WIDENED
    // q8(expand) as f16: 4 dwords per tile and half-wave; the result goes straight to the caller's buffer (direct)
    __shared__ __attribute__((aligned(16))) uint32_t E16[64 * 16];
#else
    __shared__ __attribute__((aligned(16))) uint8_t E8[64 * C];
    __shared__ __attribute__((aligned(16))) uint32_t X2[32 * 32];
#endif

    // patch expand: lanes = the block's 16 half-resolution tokens, one sub-position (quadrant) after the other;
    // the codes of q8(expand) go to their child tokens' rows of E8 (as swin_tok_block, which uses a wave each)
    {
        const int W2 = tw / 2, H2 = th / 2;
        const int MX = mirror((8 * bx - sx) / 2 + (l16 & 3), W2), MY = mirror((8 * by - sy) / 2 + (l16 >> 2), H2);
        gop pa[CIN / 32][2];
#pragma unroll
        for (int kc = 0; kc < CIN / 32; ++kc)
        {
            const uint8_t* b = (const uint8_t*)inp + ((size_t)(kc * H2 + MY) * W2 + MX) * 32 + tok_half(hf);
#pragma unroll
            for (int st = 0; st < 2; ++st)
                pa[kc][st] = tok_operand(*(const uint32_t*)(b + tok_word(st, 0)), *(const uint32_t*)(b + tok_word(st, 1)));
        }
#pragma unroll 1
        for (int q =
#ifdef D4R_TEX_PARALLEL_WINDOWS
             __builtin_amdgcn_workitem_id_z(); q < 4; q += 4)
#else
             0; q < 4; ++q)
#endif
        {
            const int tx = 2 * (l16 & 3) + (q & 1), ty = 2 * (l16 >> 2) + (q >> 1);
            const int Tc = (tx & 3) + 4 * (ty & 3) + 16 * (tx >> 2) + 32 * (ty >> 2);
            const int pew = K::pe(0) + q * (CIN * C / 16);
#pragma unroll
            for (int ct = 0; ct < NT; ++ct)
            {
                T16 e = tok_bias(ch, cf, K::CPEB + 2 * (NT * q + ct));
#pragma unroll
                for (int kc = 0; kc < CIN / 32; ++kc)
                    tok_weight_k32(e, wt(pew, NT, kc, 0, ct), pa[kc][0], wt(pew, NT, kc, 1, ct), pa[kc][1]);
#ifdef D4R_L_WIDENED
                *(l_lds4*)(E16 + Tc * 16 + 8 * ct + 4 * hf) = (l_u4){__builtin_bit_cast(uint32_t, l_q8(e.pair(0))), __builtin_bit_cast(uint32_t, l_q8(e.pair(1))),
                                                                   __builtin_bit_cast(uint32_t, l_q8(e.pair(2))), __builtin_bit_cast(uint32_t, l_q8(e.pair(3)))};
#else
                *(u2v*)(E8 + Tc * C + 16 * ct + 8 * hf) = (u2v){codes4(e.pair(0), e.pair(1)), codes4(e.pair(2), e.pair(3))};
#endif
            }
        }
    }
#ifdef D4R_TEX_PARALLEL_WINDOWS
    __syncthreads();
#else
    wave_sync();
#endif

#ifdef D4R_TEX_PARALLEL_WINDOWS
    const int window_wave = __builtin_amdgcn_workitem_id_z();
#endif
#pragma unroll 1
    for (int wv =
#ifdef D4R_TEX_PARALLEL_WINDOWS
         window_wave; wv < 4; wv += 4)
#else
         0; wv < 4; ++wv)
#endif
    {
        const int T = 16 * wv + l16;
        const int Xm = mirror(8 * bx - sx + tok_x(T), tw), Ym = mirror(8 * by - sy + tok_y(T), th);
        const uint8_t* const sb = (const uint8_t*)skipp + ((size_t)Ym * (size_t)tw + (size_t)Xm) * 32 + tok_half(hf);
        hv2 v[NT][4];
#pragma unroll
        for (int t = 0; t < NT; ++t)
#ifdef D4R_L_WIDENED
        {
            const l_u4 ew = *(const l_lds4*)(E16 + T * 16 + 8 * t + 4 * hf);
#pragma unroll
            for (int g = 0; g < 2; ++g)
            {
                const h4 sw = decode4(*(const uint32_t*)(sb + tok_word(t, g)));
                const uint32_t e0 = ew[2 * g], e1 = ew[2 * g + 1]; // scalars: a bit_cast of a vector element reads element 0
                v[t][2 * g] = __builtin_bit_cast(hv2, e0) + (hv2){sw[0], sw[1]};
                v[t][2 * g + 1] = __builtin_bit_cast(hv2, e1) + (hv2){sw[2], sw[3]};
            }
        }
#else
#pragma unroll
            for (int g = 0; g < 2; ++g)
            {
                const uint32_t ew = *(const uint32_t*)(E8 + T * C + tok_word(t, g) + tok_half(hf));
                const uint32_t sw = *(const uint32_t*)(sb + tok_word(t, g));
                v[t][2 * g] = tok_dec2<false>(ew) + tok_dec2<false>(sw);
                v[t][2 * g + 1] = tok_dec2<true>(ew) + tok_dec2<true>(sw);
            }
#endif

        uint32_t co[NT][2];
        hv2 x2[NT][4];
        swin_tok_core<DC, DNH, 0, DCIN>(ch, cf, wl, l16, v, co, x2); // f32 constants only with SWIN_TOK_T16F
        (void)co;

        // pair k of tile t holds natural channels 16 t + 8 half + 2 k, + 1: pair-order columns 8 j + 2 u, + 1 with
        // j = t + 2 (k & 1), u = 2 half + (k >> 1); token row l16 of tile wv
#ifdef D4R_L_WIDENED
        (void)0;
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int k = 0; k < 2; ++k)
                *(u2v*)(direct + 32 * (2 * (4 * wv + t + 2 * k) + (l16 >> 3)) + 4 * (l16 & 7) + 2 * hf) =
                    (u2v){__builtin_bit_cast(uint32_t, x2[t][k]), __builtin_bit_cast(uint32_t, x2[t][k + 2])};
#else
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const int R = 2 * (4 * wv + t + 2 * (k & 1)) + (l16 >> 3), L = 4 * (l16 & 7) + 2 * hf + (k >> 1);
                X2[32 * R + L] = __builtin_bit_cast(uint32_t, x2[t][k]);
            }
#endif
    }
#ifdef D4R_L_WIDENED
    return 0;
#else
#ifdef D4R_TEX_PARALLEL_WINDOWS
    __syncthreads();
#else
    wave_sync();
#endif
    return (uint32_t)(uintptr_t)(__attribute__((address_space(3))) void*)X2;
#endif
}
