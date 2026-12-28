// WGP mode: with the padded LDS rows (PWIN_PAD) this layer is 2-5% faster in WGP mode than in CU mode
// (CU mode was 1-6% faster before the padding)
// accumulator init vectors from the weights (the prepared f32 table is 2-4% slower here)
// Q, K, V chains two at a time (fewer live accumulators, spills 164 -> 68 B; -2 %)
// d4r-build-flags: -DPWIN_VEC_FROM_WEIGHTS -DPWIN_QKV_SPLIT
// RDNA3: distinct per-lane norm ownership; unchanged arithmetic, full producer/consumer barriers.
// gfx11: the compiler raises the wave priority while a wave issues its first loads (amdgpu-set-wave-priority;
// otherwise the same code, byte-identical output): -3.3 / -5.2 us at 1080p / 1440p Q
// d4r-build-flags-gfx11: -DPWIN_VEC_FROM_WEIGHTS -DPWIN_QKV_SPLIT -DPWIN_NORM_OWNER -mllvm -amdgpu-set-wave-priority
// RDNA4: native f16-accumulator WMMA, no QKV split, one owner per norm row (which spills 40 bytes and is still the
// faster build: 1.01 against 1.12 ms for the 4K network without it in dec1, dec2 and enc2)
// d4r-build-flags-gfx12: -DPWIN_VEC_FROM_WEIGHTS -DPWIN_NORM_OWNER -DPWIN_PK_ELEM -DPWIN_F16ACC_NATIVE -mllvm -amdgpu-set-wave-priority
// RDNA3, vkhip sets (D4R_K_HALF): one token per lane (pwin_half.h), byte-identical
// d4r-build-flags-half: -DWM_CVT_ASM
#ifdef PWIN_HALF
#define PWIN_F32ACC
#include "pwin_half.h"
HALF_DECODER(dltss_pwin_dec1_layer, 2, 64, 64)
#else
#define PWIN_F32ACC
#include "pwin_layer.h"
PWIN_DECODER(dltss_pwin_dec1_layer, 2, 64, 64)
#endif
