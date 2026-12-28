# T1: custom_block1_conv_bot0_hf_kernel (upsample 160x92x32 -> conv at 320x184,
# 32 -> 3 tensors x 16), full replacement, see _conv.py.
import _bot0lr, _conv, _sweep
HASH = 'b27e85d62a69dffa28a3d8b6b2a42c0b0fb398918799c06f18552c2cf72ddf50'
ENTRY = 'custom_block1_conv_bot0_hf_kernel'

def build(src):
    if _conv.RADV11:
        return _sweep.bot0(32, 16, clamp_from=99, grid=(4, 1), TH=8, NT=3, PF=2)
    if _conv.RDNA4 and _conv.FAST_ACC:
        return _bot0lr.bot0(CB=2, CT=16, NTENS=3, TH=4, NTW=3, groups=_conv.fit_tiles(230, 1), clamp_from=99)
    # the PTX clamps only when ctaid.z != 0; this layer is launched with grid z = 1: never
    glsl, meta = _conv.bot0(CB=2, CT=16, NTENS=3, TH=4, NT=3, warps=12, clamp_from=99, persistent=_conv.fit_tiles(230, 1) if _conv.RDNA4 else 56)
    return glsl, meta
