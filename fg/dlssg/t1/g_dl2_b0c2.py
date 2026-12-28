# T1 group: the 8 chained custom_block0_conv2 launches of DL2Net (80x46, 64 channels)
# as one persistent dispatch: _chain2 on RDNA4 (_conv.RDNA4); else _chain.conv2_chain, 120 workgroups = 16x4-pixel blocks x 2
# channel halves, weights streamed from the (L0-cached) weight buffer.
import _chain, _chain2, _conv, _tasks
import b0_conv2 as M
NAME = 'dl2_b0c2'
MEMBERS = [(M.HASH, M.ENTRY)] * 8
# RDNA4: at most one per CU, 115 tiles of 16x2 pixels per layer; _tasks.py's (RDNA3 on Linux) are single waves, two per SIMD
GRID = (_conv.fit_tiles(115, 1) if _conv.RDNA4 else _conv.fit_persistent(224, 1) if _conv.RADV11 else 120, 1, 1)


def build_group(get_t0):
    if M.build(get_t0(M.HASH, M.ENTRY)) is None:
        return None
    if _conv.RDNA4:
        return _chain2.conv2_chain(C=64, TH=2, NTW=4, n_members=len(MEMBERS), pre=False)
    if _conv.RADV11:
        return _tasks.conv2_tasks(64, TH=4, PF=4, n_members=len(MEMBERS)), (32, 1, 1)
    return _chain.conv2_chain(C=64, BW=16, BH=4, NTW=2, bmode='glob', n_members=len(MEMBERS)), (32, 8, 1)
