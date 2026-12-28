# T1: custom_block1_conv_bot1_hf_kernel (3 slices: upsample 320x184x16 -> conv at
# 640x368, 16 -> 8 channels + residual), full replacement, see _conv.py.
import _bot1lr, _conv, _sweep
HASH = 'b5286e1335e4a3c4258fdd247d32a9e78e52ee092e26740f75966f4b321ee20b'
ENTRY = 'custom_block1_conv_bot1_hf_kernel'

def build(src):
    if _conv.RADV11:
        return _sweep.bot1(16, _sweep.BOT1_B1, (16, 8), waves=4, CR=4, NC=4)
    if _conv.RDNA4 and _conv.FAST_ACC:
        if _conv.SMALL_LDS:             # 32 KB of shared memory (D3D12): smaller tiles
            return _bot1lr.bot1(CB=1, TH=4, variant='b1', groups=_conv.fit_tiles(920, 2))
        return _bot1lr.bot1(CB=1, TH=8, variant='b1', groups=_conv.fit_tiles(460, 1))
    glsl, meta = _conv.bot1(CB=1, TH=8, warps=8, variant='b1')
    return glsl, meta + ['t1_grid 1 1 1 1 1 1']     # same 16x8 tiles as NVIDIA
