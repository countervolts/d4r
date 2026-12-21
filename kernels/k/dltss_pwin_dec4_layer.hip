// NG = 8 (32 waves per window): with the padded LDS rows faster than NG = 4 here
// RDNA4: native f16-accumulator WMMA (-48.0% at 4K)
// d4r-build-flags-gfx12: -DPWIN_F16ACC_NATIVE -DPWIN_PK_ELEM
#include "pwin_wide.h"
WIDE_DECODER(dltss_pwin_dec4_layer, 4, 128, 160, 8)
