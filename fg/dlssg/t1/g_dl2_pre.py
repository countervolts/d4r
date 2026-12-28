# T1 group: k_initial_merge and custom_block0_convPre of DL2Net as one launch, see _merge.py.
import _conv, _merge
import convPre as M
NAME = 'dl2_pre'
MEMBERS = [('9b79bd4e3a96bd15eb45d5a8b211436eb21bea9789ae597e73ae45b9cb70af8b', 'k_initial_merge'), (M.HASH, M.ENTRY)]
APPLIES = _conv.RADV11
GRID = (2048, 1, 1)                       # about one workgroup per 16x8 strip (1840 at 2560x1440), round robin beyond


def build_group(get_t0):
    return _merge.merge_pool(32)
