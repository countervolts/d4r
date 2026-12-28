// WGP mode: with the padded LDS rows (PWIN_PAD) this layer is 2-5% faster in WGP mode than in CU mode
// (CU mode was 1-6% faster before the padding)
// weight images through plain global loads here (buffer loads were 1-3% slower in this layer)
// d4r-build-flags: -DPWIN_NO_BUFFER_IMG -DPWIN_VEC_FROM_WEIGHTS
// RDNA3: distinct per-lane norm ownership; unchanged arithmetic, full producer/consumer barriers.
// gfx11: the compiler raises the wave priority while a wave issues its first loads (amdgpu-set-wave-priority;
// otherwise the same code, byte-identical output): -0.5 / -1.9 us
// d4r-build-flags-gfx11: -DPWIN_NO_BUFFER_IMG -DPWIN_VEC_FROM_WEIGHTS -DPWIN_NORM_OWNER -mllvm -amdgpu-set-wave-priority
// RDNA4: native f16-accumulator WMMA + norm owner + wave priority (spills 64 bytes, still faster; see dec1)
// d4r-build-flags-gfx12: -DPWIN_NO_BUFFER_IMG -DPWIN_VEC_FROM_WEIGHTS -DPWIN_NORM_OWNER -DPWIN_PK_ELEM -DPWIN_F16ACC_NATIVE -mllvm -amdgpu-set-wave-priority
// RDNA3, vkhip sets (D4R_K_HALF): one token per lane (pwin_half.h), byte-identical
// d4r-build-flags-half: -DWM_CVT_ASM
#ifdef PWIN_HALF
#define PWIN_F32ACC
#include "pwin_half.h"
HALF_ENCODER(dltss_pwin_enc2_layer, 2, 64, 96)
#else
#define PWIN_F32ACC
#include "pwin_layer.h"
PWIN_ENCODER(dltss_pwin_enc2_layer, 2, 64, 96)
#endif
