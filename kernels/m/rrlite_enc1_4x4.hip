// fast numerics: intermediate activations f16 (no FP8 re-quantisation), f32 accumulation through GEMM chains
// Uniform-offset weight loads on RX 7700 XT; same weight bytes and neural arithmetic.
// RX 7700 XT: packed FP8 input decode, output staging at one base per tile (SWIN_XO_LINEAR); byte-identical,
// M 1080p Quality: 0.619 -> 0.607 ms per launch (the tube, at 159 VGPRs with either, is slower: keep it off there);
// patch merge codes two per packed op and its stores at one base per lane (SWIN_MERGE_PK, SWIN_MERGE_ADDR): 0.583 ms
// d4r-build-flags-gfx1101: -DSWIN_BUFFER_BLOAD_FAST -DSWIN_PACKED_INPUT -DSWIN_XO_LINEAR -DSWIN_MERGE_PK -DSWIN_MERGE_ADDR
#define SWIN_NO_Q8
#define SWIN_F32ACC
#ifndef SWIN_MAX_VGPR
#define SWIN_MAX_VGPR 192
#endif
#ifndef SWIN_MLP_R
#define SWIN_MLP_R(NW) 1
#endif
#define SWIN_SCALAR_BLOAD // scalar-base weight loads: faster here (no spills), slower in the 8-wave layers
// RDNA4 native FP8 builds use the token-lane block (swin_tok.h); -DSWIN_NO_TOKEN_LANES keeps swin_block.h
#ifndef SWIN_NO_TOKEN_LANES
#define SWIN_TOKEN_LANES
#endif
#include "swin_block.h"
#ifndef SWIN_NW
#define SWIN_NW 4
#endif
SWIN_MODULE_W(rrlite_enc1_4x4, 64, 2, SWIN_NW, 96, false, CommonParams, 0)
