# T1: DL1Net k_conv_fp16_nhwc e97423838c9a: 1x1, 256 -> 128 channels,
# chain order c, epilogue leaky (see _dl1.py; parameters read from this instance's PTX).
import _dl1
HASH = 'e97423838c9a9060411bca04480f0c2cf02d9037be53ee88cc6fd7442d3f1bbb'
ENTRY = 'k_conv_fp16_nhwc'

def build(src, hooks=None):
    # tile chosen by a gfx11 harness sweep (smaller tiles / 32 output channels per workgroup: more workgroups on
    # this small layer); every output element runs the same chain, output bit-identical
    if _dl1._conv.GFX11:
        args, grid = dict(NT=2, NTALL=8, BIAS=65536, order='c', TH=8, R=2, warps=8), '1 1 1 2 1 2'
    else:
        # RDNA 4 (gfx1201, 64 CUs) retune from #83: 16x4 pixels, 4 warps, PF=1 (0.0081 -> 0.0071 ms/frame); bit-identical
        args, grid = dict(NT=1, NTALL=8, BIAS=65536, order='c', TH=4, R=1, warps=4, PF=1), '1 1 1 1 1 1'
    glsl, meta = _dl1.kconv_g(KS=1, NCH=16, act='leaky', hooks=hooks, **args)
    return glsl, meta + ['t1_grid ' + grid]
