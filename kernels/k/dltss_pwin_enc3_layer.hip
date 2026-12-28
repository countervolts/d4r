// gfx11: the compiler raises the wave priority while a wave issues its first loads (amdgpu-set-wave-priority;
// otherwise the same code, byte-identical output): -0.9 / -2.4 us
// d4r-build-flags-gfx11: -mllvm -amdgpu-set-wave-priority
// RDNA4: native f16-accumulator WMMA + wave priority (-11.1% at 4K)
// d4r-build-flags-gfx12: -DPWIN_F16ACC_NATIVE -DPWIN_PK_ELEM -mllvm -amdgpu-set-wave-priority
// RDNA3, vkhip accuracy sets (D4R_K_HALF): half-wave products (pwin_deep.h), byte-identical to the accuracy build below
// d4r-build-flags-half-accuracy: -O3
#ifdef PWIN_HALF
#include "pwin_deep.h"
DEEP_ENCODER(dltss_pwin_enc3_layer, 4, 96, 128, 2)
#else
#include "pwin_wide.h"
WIDE_ENCODER(dltss_pwin_enc3_layer, 4, 96, 128, 2)
#endif
