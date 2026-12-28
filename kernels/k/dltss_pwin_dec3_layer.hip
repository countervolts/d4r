// the WMMA half exchange through ds_bpermute instead of v_permlanex16: -1.5% here
// d4r-build-flags: -DWM_HALF_BPERMUTE
// gfx11: the compiler raises the wave priority while a wave issues its first loads (amdgpu-set-wave-priority;
// otherwise the same code, byte-identical output): -0.7 / -2.2 us
// d4r-build-flags-gfx11: -DWM_HALF_BPERMUTE -mllvm -amdgpu-set-wave-priority
// RDNA4: native f16-accumulator WMMA + wave priority (-6.5% at 4K)
// d4r-build-flags-gfx12: -DWM_HALF_BPERMUTE -DPWIN_F16ACC_NATIVE -DPWIN_PK_ELEM -mllvm -amdgpu-set-wave-priority
// RDNA3, vkhip accuracy sets (D4R_K_HALF): half-wave products (pwin_deep.h), byte-identical to the accuracy build below
// d4r-build-flags-half-accuracy: -O3
#ifdef PWIN_HALF
#include "pwin_deep.h"
DEEP_DECODER(dltss_pwin_dec3_layer, 4, 96, 128, 2)
#else
#include "pwin_wide.h"
WIDE_DECODER(dltss_pwin_dec3_layer, 4, 96, 128, 2)
#endif
