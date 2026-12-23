# T1 group: the 8 chained custom_block1_conv2 launches of DL2Net (160x92, 32 channels)
# as one persistent dispatch with a grid barrier between layers: _chain2 on RDNA4; on RDNA3 _fuse.fuse over the
# per-launch T1 body, 112 workgroups (two per CU: 32 KB LDS each) that loop over the 10x23 virtual tiles of a layer.
import _chain2, _conv, _fuse
import b1_conv2 as M
NAME = 'dl2_b1c2'
MEMBERS = [(M.HASH, M.ENTRY)] * 8
# RDNA3: two per CU (scaled to NVXRT_CUS, see _conv); RDNA4: at most one per CU, 230 tiles of 16x4 pixels per layer
GRID = (_conv.fit_persistent(112, 1) if _conv.GFX11 else _conv.fit_tiles(230, 1), 1, 1)


def build_group(get_t0):
    if not _conv.GFX11:
        return _chain2.conv2_chain(C=32, TH=4, NTW=2, n_members=len(MEMBERS), pre=True)
    r = M.build(get_t0(M.HASH, M.ENTRY))
    if r is None:
        return None
    glsl, meta = r
    mem = {'glsl': glsl, 'grid': _fuse.t1_grid(meta)}
    return _fuse.fuse([mem] * len(MEMBERS), _conv.RT), _fuse.t1_block(meta)
