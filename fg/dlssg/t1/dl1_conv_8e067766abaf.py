# T1: DL1Net k_conv_fp16_nhwc 8e067766abaf: 3x3, 128 -> 256 channels,
# chain order kxcky, epilogue leaky (see _dl1.py; parameters read from this instance's PTX).
import _dl1
HASH = '8e067766abaf7e6889cf9c42523c55752cc9bb8d348290537f667e26a6895d15'
ENTRY = 'k_conv_fp16_nhwc'

def build(src, hooks=None):
    # tile chosen by a gfx11 harness sweep (smaller tiles / 16 output channels per workgroup: more workgroups on
    # this small layer); every output element runs the same chain, output bit-identical
    if _dl1._conv.WIN11:
        # 16x16 pixels, 32 ch/wg, 8 warps, PF=1 (0.0593 -> 0.0384 ms/frame with rdna3_opt.loads_ahead); bit-identical
        args, grid = dict(NT=2, NTALL=16, BIAS=589824, order='kxcky', TH=16, R=4, warps=8, PF=1), '1 1 1 16 4 1'
    elif _dl1._conv.GFX11:
        args, grid = dict(NT=1, NTALL=16, BIAS=589824, order='kxcky', TH=8, R=4, warps=2), '1 1 1 8 8 1'
    else:
        # RDNA 4 (gfx1201, 64 CUs) retune from #83: 16x4 pixels, 4 warps, PF=1 (0.0696 -> 0.0229 ms/frame); bit-identical
        args, grid = dict(NT=1, NTALL=16, BIAS=589824, order='kxcky', TH=4, R=1, warps=4, PF=1), '1 1 1 4 8 1'
    glsl, meta = _dl1.kconv_g(KS=3, NCH=8, act='leaky', hooks=hooks, **args)
    return glsl, meta + ['t1_grid ' + grid]
