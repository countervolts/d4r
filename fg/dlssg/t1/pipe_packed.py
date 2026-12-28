# T1 set for DLSS-G 310.9.16 on RDNA3: BlendCandidatesFused -> OutputPull -> OutputPushFine with packed images between them.
# These kernels wait for memory, and what they hand over carries much less than its format: OutputPull never uses the fourth
# channel of the two candidate images, and the mask and the hole flags are 0 or 1. Each image has one writer and one reader
# (all three in this set), so the set stores its own layout in them:
#   candidate 1 (RGBA16F), texel (x, y):      r, g, b of candidate 1 and r of candidate 2 for pixel (x, y)
#   candidate 2 (RGBA16F), texel (x / 2, y):  g, b of candidate 2 for the pixels x (even) and x + 1; right half unused
#   mask (R8), texels (x / 8 * 4 + 0 .. 3, y / 4):        one bit per pixel of an 8x4 block, in Morton order
#   hole flags (R8), texels (x / 8 * 4 + 0 .. 3, y / 4):  one bit per pixel of an 8x4 block, row by row
# The candidates still pass through the same fp16 store and load, so no result changes. 0.75 of the bytes for the candidates,
# an eighth for the flags.
import _conv, _pack_blend, _pack_pull, _pack_push
APPLIES = _conv.IMAGES11
SET = [(m.HASH, m.ENTRY, m.patch) for m in (_pack_blend, _pack_pull, _pack_push)]
