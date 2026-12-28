// CU mode: the waves of a window share one L0 cache (1-6% faster here; slower in the wide layers). The WMMA half
// exchange goes through ds_bpermute (VALU-bound layer: -1..-3%)
// f32 -> f16 pairs converted straight into one register (WM_CVT_ASM: no v_pack copies; -1..-3 %)
// norm / residual / embedding ReLU on packed f16 pairs (PWIN_PK_ELEM with the packed g2/b2 table; same ops, -1 %)
// attention -> residual cross-wave barrier (POS_HB_SYNC): same as in enc0, whose comment spells the race out. One
// s_barrier per window; no slowdown measured on gfx1201, and it is what keeps this layer reproducible run to run.
// d4r-build-flags: -mcumode -DWM_HALF_BPERMUTE -DWM_CVT_ASM -DPWIN_PK_ELEM -DPWIN_PACKED_RESIDUAL -DPOS_HB_SYNC
// RDNA3: one token per lane in the norm (POS_NORM_LANE: the same sums, half the norm work; 0.299 -> 0.296 ms at 1440p,
// byte-identical)
// d4r-build-flags-gfx11: -mcumode -DWM_HALF_BPERMUTE -DWM_CVT_ASM -DPWIN_PK_ELEM -DPWIN_PACKED_RESIDUAL -DPOS_NORM_LANE -DPOS_HB_SYNC
// RDNA4: native f16-accumulator WMMA (256 VGPR/12B scratch -> 235 VGPR/0 scratch, occ 5 -> 6) + POS_NORM_LANE (-11.4% at 4K)
// d4r-build-flags-gfx12: -mcumode -DWM_HALF_BPERMUTE -DPWIN_PK_ELEM -DPWIN_PACKED_RESIDUAL -DPOS_NORM_LANE -DPOS_HB_SYNC -DPWIN_F16ACC_NATIVE
// RDNA3, vkhip sets (D4R_K_HALF): one token per lane (pwin_half.h), byte-identical
// d4r-build-flags-half: -mcumode -DWM_CVT_ASM
#define PWIN_F32ACC
#ifdef PWIN_HALF
#include "pwin_half.h"
#define DEC0_LAYER HALF_POS_DECODER
#else
// the reference folds the residual into the output projection in this layer (accuracy builds follow it)
#ifdef D4R_ACCURACY
#define PWIN_RESIDUAL_IN_WO
#endif
#include "pwin_pos.h"
#define DEC0_LAYER(NAME, H, C, CL, NOUT, NOUTA) POS_DECODER(NAME, H, C, CL, NOUT, NOUTA, 2)
#endif
// PWIN_HEAD32 (dltss_pwin_dec0_layer_h32.hsaco, vkhip only): the head without the two channels of each sub-block that
// nothing reads (2 and 8 of 10), 32 values per token: one cache line per token for the output stage, two N tiles
// instead of three here. The host packs the head's bias and weights accordingly (engine/vkhip/head32.h, from the two
// globals below); every stored value is the same accumulation as before.
// PWIN_HEAD_PACKED (with PWIN_HEAD32 and the half-wave layout; dltss_pwin_dec0_layer_packed.hsaco): the layer goes on to what
// the output stage makes of those values (pwin_half.h packed_head): four words per token, then the token feature of all
// tokens where the next frame's input stage samples it (d4r_head_packed: the words' bytes per token).
#ifdef PWIN_HEAD32
DEC0_LAYER(dltss_pwin_dec0_layer, 2, 32, 64, 32, 32)
extern "C" __device__ __attribute__((used)) uint32_t d4r_head_at = dltss_pwin_dec0_layer_L::CB + dltss_pwin_dec0_layer_L::HB;
extern "C" __device__ __attribute__((used)) uint32_t d4r_head_kt = dltss_pwin_dec0_layer_L::KT;
#ifdef PWIN_HEAD_PACKED
extern "C" __device__ __attribute__((used)) uint32_t d4r_head_packed = 16;
#endif
#else
DEC0_LAYER(dltss_pwin_dec0_layer, 2, 32, 64, 40, 48)
#endif
