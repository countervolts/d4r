// CU mode: the waves of a window share one L0 cache (1-6% faster here; slower in the wide layers). The WMMA half
// exchange goes through ds_bpermute (VALU-bound layer: -1..-3%)
// f32 -> f16 pairs converted straight into one register (WM_CVT_ASM: no v_pack copies; -1..-3 %)
// accumulator-init vectors: f32 table read with scalar loads + one select per value (PWIN_VEC_SCALAR, -2 %; replaces
// PWIN_VEC_FROM_WEIGHTS)
// norm / residual / embedding ReLU on packed f16 pairs (PWIN_PK_ELEM with the packed g2/b2 table; same ops, -1 %)
// attention -> residual cross-wave barrier (POS_HB_SYNC): pos_core's head loop reads the hb rows of all 64 tokens and
// the residual then rewrites this wave's own rows, so without a barrier a wave that finishes its heads first can
// overwrite rows another wave is still reading. One s_barrier per window, no slowdown measured on gfx1201; it is what
// makes the layer reproducible run to run (2 of 6 bench runs diverged without it, 64 of 64 identical with it).
// d4r-build-flags: -mcumode -DWM_HALF_BPERMUTE -DPWIN_VEC_SCALAR -DWM_CVT_ASM -DPWIN_PK_ELEM -DPWIN_PACKED_RESIDUAL -DPOS_HB_SYNC
// RDNA3: one token per lane in the norm (POS_NORM_LANE: the same sums, half the norm work; 0.288 -> 0.286 ms at 1440p,
// byte-identical)
// d4r-build-flags-gfx11: -mcumode -DWM_HALF_BPERMUTE -DPWIN_VEC_SCALAR -DWM_CVT_ASM -DPWIN_PK_ELEM -DPWIN_PACKED_RESIDUAL -DPOS_NORM_LANE -DPOS_HB_SYNC
// RDNA4: native f16-accumulator WMMA (v_wmma_f16_16x16x16_f16, 4 VGPRs/acc, 0 spills) + POS_NORM_LANE (-18.5% at 4K)
// d4r-build-flags-gfx12: -mcumode -DWM_HALF_BPERMUTE -DPWIN_VEC_SCALAR -DPWIN_PK_ELEM -DPWIN_PACKED_RESIDUAL -DPOS_NORM_LANE -DPOS_HB_SYNC -DPWIN_F16ACC_NATIVE
// PWIN_DATAFLOW (D4R_VKHIP_LAYERS, vkhip's chain): not this layer. A chained block sets its flag only once its stores
// have landed, which costs enc0 more than the overlap with enc1 saves (RX 7700 XT, 1706x960 -> 2560x1440: 215 ->
// 239 us); vkhip_net.cpp chains a boundary only where both layers export d4r_dataflow.
// RDNA3, vkhip sets (D4R_K_HALF): one token per lane (pwin_half.h), byte-identical. This layer chains into enc1 then: it
// is bound by its vector operations, so a block that waits for its stores costs nothing, and enc1 fills enc0's tail.
// d4r-build-flags-half: -mcumode -DWM_CVT_ASM
#ifdef PWIN_HALF
#define PWIN_F32ACC
#define PWIN_TOUCH_N 0 // the first layer waits for nothing
#include "pwin_half.h"
HALF_POS_ENCODER(dltss_pwin_enc0_layer, 2, 32, 64, 16)
#else
#undef PWIN_DATAFLOW
#define PWIN_F32ACC
// the reference folds the residual into the output projection in this layer (accuracy builds follow it)
#ifdef D4R_ACCURACY
#define PWIN_RESIDUAL_IN_WO
#endif
#include "pwin_pos.h"
#ifdef D4R_ACCURACY
// The reference restarts its eight-phase window schedule on an NGX reset. The inline network loader reads
// this accuracy-set contract; older/fast sets keep their existing evaluation-counter schedule.
extern "C" __device__ __attribute__((used)) uint32_t d4r_reset_window_cycle = 1;
#endif
POS_ENCODER(dltss_pwin_enc0_layer, 2, 32, 64, 16, 2)
#endif
