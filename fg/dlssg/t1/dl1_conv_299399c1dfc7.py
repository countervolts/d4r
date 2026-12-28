# T1: DL1Net k_conv_fp16_nhwc 299399c1dfc7: 1x1, 128 -> 64 channels,
# chain order c, epilogue leaky (see _dl1.py; parameters read from this instance's PTX).
import _dl1, _dl1_sweep
HASH = '299399c1dfc7fe5141148eae8e3f63cd11a956b0e0a5214fef4205bd16345eaf'
ENTRY = 'k_conv_fp16_nhwc'

def build(src, hooks=None):
    if _dl1._conv.RADV11 and not hooks:
        return _dl1_sweep.layer(HASH)
    if _dl1._conv.WIN11:
        # 16x4 pixels, 2 warps (0.0271 -> 0.0215 ms/frame); bit-identical
        args, grid = dict(NT=2, NTALL=4, BIAS=16384, order='c', TH=4, R=4, warps=2, PF=1), '1 1 1 4 1 1'
    elif _dl1._conv.GFX11:
        args, grid = dict(NT=2, NTALL=4, BIAS=16384, order='c', TH=8, R=4, warps=4), '1 1 1 8 1 1'
    else:
        # RDNA 4 (gfx1201, 64 CUs) retune from #83: 8 warps, R=2, PF=1 (0.0087 -> 0.0078 ms/frame); bit-identical
        args, grid = dict(NT=2, NTALL=4, BIAS=16384, order='c', TH=8, R=2, warps=8, PF=1), '1 1 1 8 1 1'
    glsl, meta = _dl1.kconv_g(KS=1, NCH=8, act='leaky', hooks=hooks, **args)
    return glsl, meta + ['t1_grid ' + grid]
