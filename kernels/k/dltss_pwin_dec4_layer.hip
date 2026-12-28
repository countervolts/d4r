// NG = 8 (32 waves per window): with the padded LDS rows faster than NG = 4 here
// RDNA4: native f16-accumulator WMMA (-48.0% at 4K)
// d4r-build-flags-gfx12: -DPWIN_F16ACC_NATIVE -DPWIN_PK_ELEM
// RDNA3, vkhip accuracy sets (D4R_K_HALF): half-wave products (pwin_deep.h), byte-identical to the accuracy build below
// d4r-build-flags-half-accuracy: -O3
#ifdef PWIN_HALF
#include "pwin_deep.h"
DEEP_DECODER(dltss_pwin_dec4_layer, 4, 128, 160, 4)
#else
#include "pwin_wide.h"
WIDE_DECODER(dltss_pwin_dec4_layer, 4, 128, 160, 8)
#endif
