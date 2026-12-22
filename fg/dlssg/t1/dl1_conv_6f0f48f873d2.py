# T1: DL1Net k_conv_fp16_nhwc 6f0f48f873d2: 3x3, 64 -> 128 channels,
# chain order ckxky, epilogue leaky (see _dl1.py; parameters read from this instance's PTX).
import _dl1
HASH = '6f0f48f873d2c03e8538d4b66806340e2079ee5da7565e7778dbe001562424d8'
ENTRY = 'k_conv_fp16_nhwc'

def build(src, hooks=None):
    # tile chosen by a gfx11 harness sweep (smaller tiles / 16 output channels per workgroup: more workgroups on
    # this small layer); every output element runs the same chain, output bit-identical
    if _dl1._conv.WIN11:
        # as on RDNA 4: 16x16 pixels, 32 ch/wg, 8 warps, PF=1 (0.0990 -> 0.0711 ms/frame with rdna3_opt.loads_ahead); bit-identical
        args, grid = dict(NT=2, NTALL=8, BIAS=147456, order='ckxky', TH=16, R=4, warps=8, PF=1), '1 1 1 16 4 1'
    elif _dl1._conv.GFX11:
        args, grid = dict(NT=1, NTALL=8, BIAS=147456, order='ckxky', TH=8, R=4, warps=2), '1 1 1 8 8 1'
    else:
        # RDNA 4 (gfx1201, 64 CUs) retune from #83: 16x16 pixels, 32 ch/wg, 8 warps, PF=1 (0.0445 -> 0.0278 ms/frame); bit-identical
        args, grid = dict(NT=2, NTALL=8, BIAS=147456, order='ckxky', TH=16, R=4, warps=8, PF=1), '1 1 1 16 4 1'
    glsl, meta = _dl1.kconv_g(KS=3, NCH=4, act='leaky', hooks=hooks, **args)
    return glsl, meta + ['t1_grid ' + grid]
