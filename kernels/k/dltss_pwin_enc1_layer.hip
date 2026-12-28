// Exact single-buffer enc1: reload the original input for the residual, preserve WGP mode.
// d4r-build-flags: -DPOS_VSHARE1 -DPWIN_VEC_SCALAR -DPWIN_PK_ELEM
// RDNA3: two waves normalize one token per lane straight from global memory (POS_DIRECT_NORM: no raw-input LDS
// staging; 237 -> 213 VGPRs, 0.175 -> 0.172 ms at 1440p, byte-identical)
// RDNA3: PWIN_VSH_SWZ spreads the shared V operands over all LDS banks (pwin_layer.h; RX 7700 XT, 1440p Quality:
// 151 -> 146 us, byte-identical)
// d4r-build-flags-gfx11: -DPOS_VSHARE1 -DPWIN_VEC_SCALAR -DPWIN_PK_ELEM -DPOS_DIRECT_NORM -DPWIN_VSH_SWZ
// RDNA4: native f16-accumulator WMMA + direct norm (210 -> 173 VGPRs, occ 7 -> 8, -10.2% at 4K)
// d4r-build-flags-gfx12: -DPOS_VSHARE1 -DPWIN_VEC_SCALAR -DPWIN_PK_ELEM -DPOS_DIRECT_NORM -DPWIN_F16ACC_NATIVE
// RDNA3, vkhip sets (D4R_K_HALF): one token per lane (pwin_half.h), byte-identical
// d4r-build-flags-half: -DWM_CVT_ASM
#ifdef PWIN_HALF
#define PWIN_F32ACC
#include "pwin_half.h"
HALF_POS_ENCODER(dltss_pwin_enc1_layer, 2, 64, 64, 0)
#else
#define PWIN_F32ACC
#include "pwin_pos_recompute.h"
POS_RECOMPUTE_ENCODER(dltss_pwin_enc1_layer, 2, 64, 64, 0, 1)
#endif
