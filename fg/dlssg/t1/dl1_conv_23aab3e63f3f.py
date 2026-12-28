# T1: DL1Net k_conv_fp16_nhwc 23aab3e63f3f: 1x1, 128 -> 128 channels,
# chain order c, epilogue leaky (see _dl1.py; parameters read from this instance's PTX).
import _dl1, _dl1_sweep
HASH = '23aab3e63f3fd2610f9c6e0ba51d8a2a4d93b710405243ac84d1e07ebf960a1f'
ENTRY = 'k_conv_fp16_nhwc'

def build(src, hooks=None):
    if _dl1._conv.RADV11 and not hooks:
        return _dl1_sweep.layer(HASH)
    if _dl1._conv.GFX11:
        args, grid = dict(NT=2, NTALL=8, BIAS=32768, order='c', TH=8, R=2, warps=8), '1 1 1 2 1 2'
    else:
        # RDNA 4 (gfx1201, 64 CUs) retune from #83: 16x4 pixels, 4 warps, PF=1 (0.0066 -> 0.0059 ms/frame); bit-identical
        args, grid = dict(NT=1, NTALL=8, BIAS=32768, order='c', TH=4, R=1, warps=4, PF=1), '1 1 1 1 1 1'
    glsl, meta = _dl1.kconv_g(KS=1, NCH=8, act='leaky', hooks=hooks, **args)
    return glsl, meta + ['t1_grid ' + grid]
