# T1: custom_block0_convPre_kernel (640x368, 10 -> 32, pool -> 320x184), see _conv.py.
import _conv, _pooldense, _sweep
HASH = '0d411707c1e30062aa4b8f07230541de7e4db85453edc134fba1806d9a620d9d'
ENTRY = 'custom_block0_convPre_kernel'

def build(src):
    if _conv.RADV11:
        return _sweep.conv_pool(10, 32)
    # persistent: 168 workgroups (3 per CU) stage the weights once and loop over the 16x4 conv tiles
    if _conv.RDNA4 and _conv.FAST_ACC:
        return _pooldense.conv_pool(C=10, C_out=32, TH=4, NT=2, wl='frag', groups=_conv.fit_tiles(3680, 3))
    return _conv.conv_pool(CB=1, C_out=32, TH=4, NT=2, persistent=_conv.fit_tiles(3680, 3) if _conv.RDNA4 else 168, breg=_conv.RDNA4)
