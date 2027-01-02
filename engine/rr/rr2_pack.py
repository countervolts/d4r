#!/usr/bin/env python3
"""Pack a preset F stage's weights, read from the user's nvngx_dlssd.dll (engine/rr/rr2_ref.dll_weights), for
engine/rr/rr2_m.comp.

usage: rr2_pack.py STAGE NVNGX_DLSSD_DLL OUT.bin OUT.h

swin_pack.py's layout: transposed products as 16 x 16 tiles, every tensor's outputs in slot order (slot j holds the
natural index inter(j)); a merge's or the expand's inputs are sub-positions of C channels each. OUT.h also defines
the stage's shape for the shader (KIND, C, NH, NB, CM, CL, GUIDE).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from enc1_ref import inter  # noqa: E402
from enc1_pack import a_tiles, b_tiles, cubic_table, act_table  # noqa: E402
from rr2_ref import STAGES, EXPAND, dll_weights, find_tables  # noqa: E402
from rrmath import e4m3, q8  # noqa: E402


# rr2_q8.comp RR_G10_LEAN (compile_rr2.py D4R_RR_G10_LEAN=1): the K order of a word's four bytes, and the factor of its cubic
# softmax polynomial, which the shader folds into the position biases
LEAN_BYTES = (0, 2, 1, 3)
LEAN_CUBIC_SCALE = np.float32(0.017181396484375)


def _q8_pack_float(v, group=1, order=(0, 1, 2, 3), largest=None):
    """order: the K row in each byte of a word; largest: the columns' largest magnitudes, for a scale several matrices share"""
    k, n = v.shape
    if k % 16 or n % 16:
        raise SystemExit(f'q8_tiles: tensor shape {v.shape} is not 16-tile aligned')
    if group > 1:
        if n % group:
            raise SystemExit(f'q8_tiles: n {n} not a multiple of group {group}')
        mxg = np.max(np.abs(v).reshape(k, n // group, group), axis=(0, 2))
        mx = np.repeat(mxg, group)
    else:
        mx = np.max(np.abs(v), axis=0)
    if largest is not None:
        mx = np.asarray(largest, np.float32)
    scale = (mx / np.float32(127.0)).astype(np.float32)
    inv = np.where(mx > 0, np.float32(127.0) / mx, np.float32(0.0)).astype(np.float32)
    q = np.clip(np.rint(v * inv[None, :]), -127, 127).astype(np.int8)
    qu = q.view(np.uint8)
    kt, nt = k // 16, n // 16
    qr = qu.reshape(kt, 4, 4, nt, 16).transpose(3, 0, 4, 1, 2)   # [nt][kt][n_in][k_word][byte]
    qr = qr[..., list(order)]
    qw = (qr[..., 0].astype(np.uint32) | (qr[..., 1].astype(np.uint32) << 8) |
          (qr[..., 2].astype(np.uint32) << 16) | (qr[..., 3].astype(np.uint32) << 24))
    words = qw.reshape(nt, kt * 16 * 4)
    sb = scale.astype('<f4').view(np.uint32).reshape(nt, 16)
    block = 16 + kt * 64
    out = np.zeros((nt, block), np.uint32)
    out[:, :16] = sb
    out[:, 16:16 + kt * 64] = words
    return out.reshape(-1).astype('<u4').tobytes()

def q8_tiles(a, group=1, order=(0, 1, 2, 3)):
    """RDNA2 int8 DP4A copy of an A/B weight tensor a (K x N e4m3 codes in slot order).  Per output column n over
    full K: float scale, signed int8 values (group 8: one scale per 8 output columns, matching the eight elements of
    a lane's accumulator half so the dequant needs one multiply per lane).  Layout: [n_tile][16 float32
    scales][kt][16 rows (n%16) x 4 word of 4 consecutive K bytes], so one output tile's 16 scales are contiguous and
    each 16-deep K tile is 64 words (16 rows of 4 packed words).  Returned as little-endian uint32 bytes."""
    return _q8_pack_float(e4m3(a).astype(np.float32), group, order)

def q8_tiles_f(v, group=1, order=(0, 1, 2, 3)):
    return _q8_pack_float(np.asarray(v, np.float32), group, order)


def qk_rank_env():
    """D4R_RR_G10_QK16: the stages whose attention scores keep the top 16 of 32 query/key directions per head"""
    return set(os.environ.get('D4R_RR_G10_QK16', '').split()) if os.environ.get('D4R_RR_GFX10_INT8') == '1' else set()


def qk_triangular(wqk):
    """D4R_RR2_QKTRI: a head's Wqk (C x 32) times an orthogonal matrix that leaves zeros where the first 16 inputs meet the
    last 16 outputs. The scores are q . q^T with q = x . Wqk, and (Wqk R)(Wqk R)^T = Wqk Wqk^T: the same scores with one
    16 x 16 tile less to multiply."""
    r, _ = np.linalg.qr(wqk[:16].T, mode='complete')
    t = wqk @ r
    assert np.abs(t[:16, 16:]).max() < 1e-9 and np.abs(t @ t.T - wqk @ wqk.T).max() < 1e-9
    t[:16, 16:] = 0.0
    return t


def qk_low_rank(dll, stage, r=16):
    """Opt-in lossy (D4R_RR_G10_QK16): each head's scores are q.q with q = Wqk x, i.e. x^T (Wqk^T Wqk) x. Replace
    Wqk (32 x C, binary16 in the DLL image) by its rank-r part S_r V_r^T, which gives the same scores up to the dropped
    singular values, and put the r rows at the natural outputs that land in k-order slots 0..r-1 (inter(32)), so the
    shader computes and multiplies only the first r query channels (rr2_q8.comp RR_G10_QK16). The other rows are 0."""
    if stage in EXPAND:
        c, _, nh, _ = EXPAND[stage]
    else:
        c, _, _, nh, _ = STAGES[stage]
    off = find_tables(bytes(dll))[stage] + nh * 8192
    a = np.frombuffer(bytes(dll[off:off + 2 * nh * 32 * c]), np.float16).astype(np.float64).reshape(nh, 32, c)
    slots = inter(32)[:r]
    for h in range(nh):
        _, sv, vt = np.linalg.svd(a[h], full_matrices=False)
        n = np.zeros((32, c))
        n[slots] = sv[:r, None] * vt[:r]
        a[h] = n
    dll[off:off + 2 * nh * 32 * c] = a.astype(np.float16).tobytes()
    return dll


OPT_FLOOR, OPT_DEF = [], []
EWD_KEEP = list(range(34)) + [36, 37, 40, 41, 44, 45, 48, 49, 52]   # 43 live embedding feature rows

# OPT_FSC ("fsc"): the factors of the 43 features in rr2_gather10.glsl, in that order (F0's pairs)
FEATURE_FACTOR = [1, 1, .5, .5, 1, 2, .5, .5, 2, 2, .5, .5, 2, 2, .5, .5, 2, 2, .5, .5, 2, 2, 4, 4, 2, 2, 4, 4, 2, .5, 1, 1, 1, 1, 1, 2, 2, 2, .5, 4, 4, 4, 4]


def round_weights(v, scale, cov, damp=0.3):
    """int8 codes for v (inputs x outputs) at the outputs' scales, chosen one input at a time so that the errors made so far cancel for inputs
    with this covariance (GPTQ, Frantar et al. 2022); the mean's share goes into the biases"""
    k = v.shape[0]
    w, q = np.asarray(v, np.float64) / np.maximum(scale, 1e-30), np.zeros(v.shape)
    h = np.asarray(cov, np.float64).copy()
    dead = np.diag(h) <= 1e-12
    h[dead, dead] = 1.0
    h[np.diag_indices(k)] += damp * np.mean(np.diag(h)[~dead])
    order = np.argsort(-np.diag(h))
    w, h = w[order], h[np.ix_(order, order)]
    u = np.linalg.cholesky(np.linalg.inv(h)).T      # upper triangular
    qo = np.zeros_like(w)
    for i in range(k):
        qo[i] = np.clip(np.rint(w[i]), -127, 127)
        w[i + 1:] -= np.outer(u[i, i + 1:] / u[i, i], w[i] - qo[i])
    q[order] = qo
    return (q * scale).astype(np.float32)


def feature_factors():
    return np.asarray(FEATURE_FACTOR, np.float32)


CUBIC_C, CUBIC_K = 0.55615234375, 0.92724609375     # the softmax cubic: u = 1.375 + K m - m^3 for m clamped to +-C


def x_head(stage):
    """rr2_q8.comp OPT_HEAD (D4R_RR_G10_OPT "head"): the single-shader stages"""
    return 'head' in os.environ.get('D4R_RR_G10_OPT', '').split() and not stage.startswith(('enc3', 'enc4', 'enc5', 'dec4', 'dec3'))


def own_first(raw, k, nt):
    """q8 tiles whose output rows 8 .. 15 have their K words in the order 2 3 0 1"""
    a = np.frombuffer(raw, '<u4').copy().reshape(nt, 16 + 4 * k)
    t = a[:, 16:].reshape(nt, k // 16, 16, 4)
    t[:, :, 8:] = t[:, :, 8:, [2, 3, 0, 1]].copy()
    return a.tobytes()


def main():
    stage, dll, out_bin, out_h = sys.argv[1:5]
    image = bytearray(open(dll, 'rb').read())
    dll_image = bytes(image)
    if stage in qk_rank_env():
        image = qk_low_rank(image, stage)
    w = dll_weights(bytes(image), stage)
    # compile_rr2.py FOLD, set for ultra, the RDNA4 fast profile and the default RDNA4 build
    fold = os.environ.get('D4R_RR2_FOLD', os.environ.get('D4R_RR_ULTRA', '0')) == '1'
    # (D4R_RR2_QK16): queries / keys of rank 16. The scores are q . q^T with q = x . Wqk, so
    # Wqk = U S V^T gives the same scores from x . U S; its first 16 columns go to the head's first channel tile
    # (slots 0 - 15), the rest are zero and rr2_m.comp RR2_QK16 skips them
    # D4R_RR2_FOLDFIT: a directory of rr2_fold_fit.py's STAGE.npz, the same with the matrices and biases fitted to recorded tokens
    fitted = os.path.join(os.environ.get('D4R_RR2_FOLDFIT', ''), stage + '.npz')
    fitted = dict(np.load(fitted)) if os.environ.get('D4R_RR2_FOLDFIT') and os.path.exists(fitted) else {}
    if fitted:
        rows = np.zeros((len(w['wqk']), 32, 32))
        rows[:, :, inter(32)[:16]] = fitted['qk']
        w['wqk'] = np.array([q8(m) for m in rows], np.asarray(w['wqk'][0]).dtype)
        w['bias'], w['bo'] = fitted['bias'].astype(np.float16), fitted['bo'].astype(np.float16)
    elif fold and stage in os.environ.get('D4R_RR2_QK16', '').split():
        i32 = inter(32)
        heads = []
        for m in w['wqk']:   # C (k order) x 32 FP8 codes
            u, s, _ = np.linalg.svd(e4m3(m).astype(np.float64), full_matrices=False)
            r = np.zeros((m.shape[0], 32))
            for j in range(16):
                r[:, i32[j]] = u[:, j] * s[j]
            heads.append(q8(r))
        w['wqk'] = np.array(heads, w['wqk'].dtype)
    # (D4R_RR2_VO, C = 32 only): each head's value projection times its out-projection, one C x C
    # matrix in the value projection's place (V' = x Wv Wo, so P V' is the head's share of the attention sum). The
    # FP8 image gets its rounding; the exact product goes to the binary16 position copy (OUT.h.f16pos.npz, read by
    # widen_weights.py --pos)
    f16pos = {}
    vo = fold and stage in os.environ.get('D4R_RR2_VO', '').split()
    tri = fold and stage in os.environ.get('D4R_RR2_QKTRI', '').split()   # (its weights take the same way as VO's)
    if stage in EXPAND:
        C, CL, NH, NB = EXPAND[stage]
        kind, CM, guide = 2, 0, 0
    else:
        C, c_up, CM, NH, NB = STAGES[stage]
        kind, CL = (4 if stage == 'enc0' else 5 if stage == 'dec0_1' else 3 if stage.startswith('dec') else 1 if c_up else 0), 0
        guide = 0 if kind >= 3 else 1
    # fastest (ultra + D4R_RR2_MLPK="stage:keep,...")  [experiment dropped 2026-12-17: no build uses it]: the MLP cut to its `keep`
    # most important hidden units (a multiple of 32),
    # repacked into keep / 32 branches: the MLP is a sum over hidden units, so the shader just runs fewer branches.
    # Importance: |Wu row| (|Wd column| + |bd|), or a calibration file (D4R_RR2_MLPCAL=DIR/STAGE.npz: 'order', and
    # optionally refitted 'wu' / 'bu')
    mlpk = {k: int(v) for k, v in (x.split(':') for x in os.environ.get('D4R_RR2_MLPK', '').split(',') if x)}
    if os.environ.get('D4R_RR_ULTRA') == '1' and stage in mlpk:
        keep, i32 = mlpk[stage], list(inter(32))
        assert keep % 32 == 0 and 0 < keep < 32 * NB, (stage, keep, NB)
        cal = os.path.join(os.environ.get('D4R_RR2_MLPCAL', ''), stage + '.npz')
        cal = dict(np.load(cal)) if os.environ.get('D4R_RR2_MLPCAL') and os.path.exists(cal) else {}
        if 'order' in cal:
            units = [tuple(u) for u in cal['order'][:keep]]   # (branch, natural hidden index), most important first
        else:
            imp = []
            for b in range(NB):
                wd_, wu_ = e4m3(w['wd'][b]).astype(np.float64), e4m3(w['wu'][b]).astype(np.float64)
                bd_ = np.asarray(w['bd'][b], np.float64)
                for j in range(32):
                    imp.append((-np.linalg.norm(wu_[i32.index(j)]) * (np.linalg.norm(wd_[:, j]) + abs(bd_[j])), b, j))
            units = [(b, j) for _, b, j in sorted(imp)[:keep]]
        nwd, nbd, nwu = [], [], []
        for nb_ in range(keep // 32):
            wd_ = np.zeros_like(w['wd'][0]); bd_ = np.zeros_like(w['bd'][0]); wu_ = np.zeros_like(w['wu'][0])
            for jn in range(32):
                b, j = units[32 * nb_ + jn]
                wd_[:, jn] = w['wd'][b][:, j]; bd_[jn] = w['bd'][b][j]
                wu_[i32.index(jn)] = w['wu'][b][i32.index(j)]
            nwd.append(wd_); nbd.append(bd_); nwu.append(wu_)
        if 'wu' in cal:   # refitted Wu (keep x C, rows in `units` order, natural values) -> FP8 codes in slot order
            for nb_ in range(keep // 32):
                for jn in range(32):
                    nwu[nb_][i32.index(jn)] = q8(cal['wu'][32 * nb_ + jn])
        if 'bu' in cal:
            w['bu'] = np.asarray(cal['bu'], np.asarray(w['bu']).dtype)
        w['wd'], w['bd'], w['wu'] = np.array(nwd), np.array(nbd), np.array(nwu)
        NB = keep // 32
    # fastest (ultra + D4R_RR2_HEADS="stage:KEPT,..." with KEPT the kept head numbers, e.g. dec0_0:0): the other heads dropped;
    # D4R_RR2_HEADCAL=DIR/STAGE.npz: refitted out-projections of the kept heads ('wo', heads x 32 x C, k order rows,
    # float) and the bias change ('dbo')
    hk = {k: [int(c) for c in v] for k, v in (x.split(':') for x in os.environ.get('D4R_RR2_HEADS', '').split(',') if x)}
    wo_f = None
    if os.environ.get('D4R_RR_ULTRA') == '1' and stage in hk:
        keep = hk[stage]
        cal = os.path.join(os.environ.get('D4R_RR2_HEADCAL', ''), stage + '.npz')
        cal = dict(np.load(cal)) if os.environ.get('D4R_RR2_HEADCAL') and os.path.exists(cal) else {}
        for k in ('wqk', 'wv', 'wo', 'bias'):
            w[k] = np.array([w[k][h] for h in keep])
        if 'wo' in cal:
            wo_f = np.asarray(cal['wo'], np.float64)
            w['wo'] = np.array([q8(m) for m in wo_f], w['wo'].dtype)
            w['bo'] = (np.asarray(w['bo'], np.float64) + cal['dbo']).astype(np.asarray(w['bo']).dtype)
        NH = len(keep)
    I32, I64, IC = inter(32), inter(64), inter(C)
    e = {}
    if kind == 1:
        e['w1'], e['b1'] = ('A', w['w1'][:, IC]), ('H', w['b1'][IC])
    if kind == 4 and os.environ.get('D4R_RR2_XF12') == '1':   # (set by compile_rr2.py)
        # XF12 (gen_rr2_enc0.py): the gather puts features 48 + 4t + j (j = 0, 1) in slots 34 + 4t + j and drops
        # 50 + 4t + j; the embedding's input rows move with them (every slot involved must have zero weights)
        ewd = np.array(w['ewd'])
        for b in range(2):
            v = e4m3(ewd[b]).astype(np.float64)
            src = ewd[b].copy()
            for t in range(4):
                for j in range(2):
                    assert not v[34 + 4 * t + j].any() and not v[50 + 4 * t + j].any(), 'XF12: slot with weights'
                    src[34 + 4 * t + j] = ewd[b][48 + 4 * t + j]
            src[48:] = ewd[b][34:35].copy()   # (a zero row's codes)
            ewd[b] = src
        w['ewd'] = ewd
    if kind == 4:   # encoder 0's embedding branches
        for b in range(2):
            e[f'ewd{b}'] = ('A', w['ewd'][b][:, I32])
            e[f'ebd{b}'] = ('H', w['ebd'][b][I32])
            e[f'ewu{b}'] = ('A', w['ewu'][b][:, IC])
        e['ebu'] = ('H', w['ebu'][IC])
    if kind == 2:
        I4C = [C * (j // C) + IC[j % C] for j in range(4 * C)]
        e['we'], e['be'] = ('A', w['we'][:, I4C]), ('H', w['be'][I4C])
    if vo:
        assert C == 32, stage
        # (the out-projection's input k is the value projection's output slot k, which holds its natural column I32[k])
        wvo = [e4m3(w['wv'][h]).astype(np.float64)[:, I32] @ (wo_f[h] if wo_f is not None else e4m3(w['wo'][h]).astype(np.float64))
               for h in range(NH)]
    for h in range(NH):
        if tri:
            f16pos[f'wqk{h}'] = qk_triangular(e4m3(w['wqk'][h]).astype(np.float64)[:, I32])
            e[f'wqk{h}'] = ('A', q8(f16pos[f'wqk{h}']))
        else:
            e[f'wqk{h}'] = ('A', w['wqk'][h][:, I32])
        if vo:
            e[f'wv{h}'] = ('B', q8(wvo[h][:, IC]))
            f16pos[f'wv{h}'] = wvo[h][:, IC]
        else:
            e[f'wv{h}'] = ('B', w['wv'][h][:, I32])
        e[f'wo{h}'] = ('A', w['wo'][h][:, IC])
        e[f'bias{h}'] = ('H', w['bias'][h][np.ix_(I64, I64)])   # [key slot][query slot]; symmetric
    e['bo'] = ('H', w['bo'][IC])
    for b in range(NB):
        e[f'wd{b}'] = ('A', w['wd'][b][:, I32])
        e[f'bd{b}'] = ('H', w['bd'][b][I32])
        e[f'wu{b}'] = ('A', w['wu'][b][:, IC])
    e['bu'] = ('H', w['bu'][IC])
    if CM:
        e['wm'], e['bm'] = ('A', w['wm'][:, inter(CM)]), ('H', w['bm'][inter(CM)])
    if 'wh' in w:
        e['wh'], e['bh'] = ('A', w['wh']), ('H', w['bh'])
    if kind == 5:   # dec0's output tail: tanh of every binary16 value, correctly rounded, by its bits
        with np.errstate(all='ignore'):
            x = np.arange(65536, dtype=np.uint32).astype(np.uint16).view(np.float16).astype(np.float64)
            e['tanh'] = ('U', np.tanh(x).astype(np.float16).view(np.uint16))
    cubic = cubic_table()
    if os.environ.get('D4R_RR2_LAYOUT') == '1' and os.environ.get('D4R_RR_ULTRA') != '1':
        # the exact RDNA3 model: half of each numerator (rr2_m.comp g11_wid2p; the softmax does not depend on the scale)
        half = (cubic.view(np.float16).astype(np.float32) * np.float32(0.5)).astype(np.float16)
        assert np.array_equal(half.astype(np.float32) * 2, cubic.view(np.float16).astype(np.float32)), 'halved numerators'
        cubic = half.view(np.uint16)
    e['cubic'] = ('U', cubic)
    e['act'] = ('Y', act_table())
    # every binary16 vector and position bias also as float32 ("_f"), for the shaders' f32 accumulators: the same
    # values without a conversion per element (a bias table as 16 x 16 tiles [key tile][query tile], each column-major:
    # one accumulator's elements per lane are contiguous)
    int8_stages = set(os.environ.get('D4R_RR_GFX10_INT8_STAGES', 'all').split())
    int8_stage = os.environ.get('D4R_RR_GFX10_INT8') == '1' and ('all' in int8_stages or stage in int8_stages)
    lean = int8_stage and os.environ.get('D4R_RR_G10_LEAN') == '1'
    f = {}
    for name, (kd, a) in e.items():
        f[name] = (kd, a)
        if kd == 'H' and name.startswith('bias'):
            t = np.asarray(a, np.float32).reshape(4, 16, 4, 16).transpose(0, 2, 3, 1)   # [kt][qt][query][key]
            if os.environ.get('D4R_RR_GFX10') == '1' and not int8_stage:
                # gfx10's both-scaled K32 arithmetic enters the accumulator at 2^-16 (rr_gfx11_k32.glsl): store the
                # copy pre-scaled (a power of two, exact) and skip the multiply on every element load.  The int8
                # shader (rr2_q8.comp) uses the unscaled table directly.
                t = (t * np.float32(2.0 ** -16)).astype(np.float32)
            if lean:
                t = (t * LEAN_CUBIC_SCALE).astype(np.float32)
                if x_head(stage):   # the score mapped so that the cubic's clamp range is [0, 1]
                    t = (t / np.float32(2 * CUBIC_C) + np.float32(0.5)).astype(np.float32)
            f[name + '_f'] = ('F', t)
        elif kd == 'H':
            f[name + '_f'] = ('F', np.asarray(a, np.float32))
    e = f
    # the value weights with every 16 x 16 tile transposed as well (compile_rr2.py WAVE64, the 64-lane shaders): they are
    # the only weights that are the second factor of a product, whose elements a lane finds next to each other only so.
    # After the other entries, which stay where they are
    if os.environ.get('D4R_RR_WAVE64') == '1':
        for h in range(NH):
            e[f'wvt{h}'] = ('T', e[f'wv{h}'][1])
    if int8_stage:
        m_over = {}
        wofold = set(os.environ.get('D4R_RR_G10_INT8_WOFOLD', 'enc0 dec0_0 dec0_1').split())
        grp8 = set(os.environ.get('D4R_RR_G10_INT8_GRP8', '').split())
        pair8 = set(os.environ.get('D4R_RR_G10_MLP_PAIR', '').split())
        pair_on = 'all' in pair8 or stage in pair8
        fold_on = C == 32 and ('all' in wofold or stage in wofold)
        grp_on = 'all' in grp8 or stage in grp8
        order = LEAN_BYTES if lean else (0, 1, 2, 3)
        if lean:
            if grp_on or pair_on:
                raise SystemExit(f'{stage}: D4R_RR_G10_LEAN does not combine with GRP8 or MLP_PAIR')
            # the output projections of all heads share their column scales, and so do the MLP's second matrices of all
            # branches: one integer sum over them; a head's query/key matrix has one scale for all its columns
            tensor = lambda name: e4m3(np.asarray(e[name][1]).astype(np.uint8)).astype(np.float32)
            for name, count in (('wo', NH), ('wu', NB)):
                largest = np.max([np.abs(tensor(f'{name}{k}')).max(0) for k in range(count)], axis=0)
                for k in range(count):
                    m_over[f'q_{name}{k}'] = _q8_pack_float(tensor(f'{name}{k}'), 1, order, largest)
            for h in range(NH):
                v = tensor(f'wqk{h}')
                m_over[f'q_wqk{h}'] = _q8_pack_float(v, 1, order, np.full(v.shape[1], np.abs(v).max(), np.float32))
        if fold_on:
            # C == 32 stages: fold each head's V and out-projection weights into one square C x C map (Wv Wo) so the
            # int8 kernel computes P (x Wv Wo) directly in its PV-shaped product and drops O quantisation/projection.
            for h in range(NH):
                wvf = e4m3(e[f'wv{h}'][1].astype(np.uint8)).astype(np.float32)
                wof = e4m3(e[f'wo{h}'][1].astype(np.uint8)).astype(np.float32)
                m_over[f'q_wv{h}'] = q8_tiles_f(wvf @ wof, 1, order)
        X = set(os.environ.get('D4R_RR_G10_OPT', '').split())
        if lean:
            # the residuals' factors s1 and s2 (constants of the DLL, the argument blocks' bytes 94 .. 97) folded into the scales
            # and biases of the attention's and the MLP's sums
            from rr2_templates import values
            s1, s2 = (float(v) for v in np.frombuffer(values(bytes(dll_image))[stage][94], np.float16))
            if kind == 5:   # dec0's translated tail multiplies by s2 itself
                s2 = 1.0
            scales = lambda name: np.max([np.abs(tensor(f'{name}{k}')).max(0) for k in range(NH if name == 'wo' else NB)], axis=0) / np.float32(127.0)
            fold_ = C == 32 and ('all' in wofold or stage in wofold)
            ats = np.full(C, s1) if fold_ else scales('wo') * s1
            if stage in os.environ.get('D4R_RR_G10_ACC16', '').split():   # their sums are held at 1 / 64 (rr2_q8.comp Q8_JOINT_SCALE)
                ats = np.asarray(ats) * 64.0
            f32 = lambda name: np.asarray(e[name + '_f'][1], np.float64)
            e['ats_f'], e['atb_f'] = ('F', np.asarray(ats, np.float32)), ('F', np.asarray(f32('bo') * s1, np.float32))
            e['atb'] = ('H', np.asarray(f32('bo') * s1, np.float16))
            e['mlb'] = ('H', np.asarray(f32('bu') * s2, np.float16))
            e['mls_f'], e['mlb_f'] = ('F', np.asarray(scales('wu') * s2 * (64.0 if stage in os.environ.get('D4R_RR_G10_ACC16', '').split() else 1.0), np.float32)), ('F', np.asarray(f32('bu') * s2, np.float32))
            if 'wh' in w:   # the guide head's four used rows in int8, one scale a row; rows 2 and 3 with their K words in the order 2 3 0 1
                v = tensor('wh')[:, :4]
                sc = np.maximum(np.abs(v).max(0), 1e-9) / 127.0
                c8 = np.clip(np.rint(v / sc), -127, 127).astype(np.int8).view(np.uint8).reshape(C // 16, 4, 4, 4)   # [kt][word][byte][row]
                c8 = c8.transpose(0, 3, 1, 2)[..., list(order)]
                words = np.ascontiguousarray(c8).view('<u4')[..., 0]
                words[:, 2:] = words[:, 2:, [2, 3, 0, 1]].copy()
                e['whq_f'], e['whs_f'] = ('F', np.ascontiguousarray(words).view(np.float32)), ('F', np.asarray(sc, np.float32))
            if kind == 4 and 'enc' in X:    # the embedding: one scale per branch, output scales shared by both
                floor, inverse, big = 0.0, [], np.max([np.abs(tensor(f'ewu{b}')).max(0) for b in range(2)], axis=0)
                for b in range(2):
                    v = np.zeros((48, 32), np.float32)
                    v[:len(EWD_KEEP)] = tensor(f'ewd{b}')[EWD_KEEP]
                    if 'fsc' in X:
                        v[:len(EWD_KEEP)] /= feature_factors()[:, None]
                    top = float(np.abs(v).max())
                    m_over[f'q_ewd{b}'] = _q8_pack_float(v, 1, order, None)
                    m_over[f'q_ewu{b}'] = _q8_pack_float(tensor(f'ewu{b}'), 1, order, big)
                    inverse.append(127.0 / top)
                    floor = max(floor, float(np.abs(f32(f'ebd{b}')).max()) * 127.0 / top * 127.0 / 2 ** 21)
                if 'cal' in X:     # better rounding of the embedding's matrices from sample features (rows of the 43 features)
                    act = lambda h: h * (0.5 + np.clip(h, -2, 2) * (0.412109375 - 0.0810546875 * np.abs(np.clip(h, -2, 2))))
                    fs = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rr2_calib.npz'))['features'] / 64.0
                    ff = fs * (feature_factors() if 'fsc' in X else 1.0)
                    hidden = []
                    for b in range(2):
                        bd_ = f32(f'ebd{b}')
                        v = np.zeros((48, 32), np.float32)
                        v[:43] = tensor(f'ewd{b}')[EWD_KEEP]
                        true = fs @ v[:43].astype(np.float64)
                        if 'fsc' in X:
                            v[:43] /= feature_factors()[:, None]
                        sc = np.abs(v).max(0) / 127.0
                        c = np.zeros((48, 48)); c[:43, :43] = np.cov(ff.T)
                        n = round_weights(v, sc, c)
                        m_over[f'q_ewd{b}'] = _q8_pack_float(n, 1, order, sc * np.float32(127.0))
                        e[f'ebd{b}_f'] = ('F', np.asarray(f32(f'ebd{b}') - ff.mean(0) @ (n - v)[:43], np.float32))
                        hidden.append(act(true + bd_))
                    hs, v = np.concatenate(hidden, 1), np.concatenate([tensor(f'ewu{b}') for b in range(2)])
                    n = round_weights(v, big / 127.0, np.cov(hs.T))
                    for b in range(2):
                        m_over[f'q_ewu{b}'] = _q8_pack_float(n[32 * b:32 * b + 32], 1, order, big)
                    cal_x = hs @ v + f32('ebu')      # the block's tokens for the sample windows
                    e['ebu_f'] = ('F', np.asarray(f32('ebu') - hs.mean(0) @ (n - v), np.float32))
                    err = lambda q: 10 * np.log10(np.mean((hs - hs.mean(0)) @ (q - v)) ** 2 + np.var((hs - hs.mean(0)) @ (q - v)))
                    print('calibrated: ewu error', round(err(np.rint(v / (big / 127)) * (big / 127)), 2), '->', round(err(n), 2), 'dB')
                e['ewdi_f'], e['ews_f'] = ('F', np.asarray(inverse, np.float32)), ('F', np.asarray(big / 127.0, np.float32))
                OPT_DEF.append(f'#define OPT_EFLOOR {max(floor, 1e-3):.9g}')
            if kind == 5 and 'tail' in X:   # the 18 output channels the output pass reads, 10 and 8 per half
                cols = list(range(10)) + [None] * 6 + list(range(10, 18)) + [None] * 8
                nat = {int(c): i for i, c in enumerate(IC)}     # natural channel -> slot
                pick = lambda a: np.stack([a[..., nat[c]] if c is not None else np.zeros(a.shape[:-1], a.dtype) for c in cols], -1)
                wu_ = [pick(tensor(f'wu{b}')) for b in range(NB)]
                big = np.maximum(np.max([np.abs(v).max(0) for v in wu_], axis=0), 1e-9)
                for b in range(NB):
                    m_over[f'q_wu{b}'] = _q8_pack_float(wu_[b], 1, order, big)
                s2t = float(np.frombuffer(values(bytes(dll_image))[stage][94], np.float16)[1])
                e['tls_f'], e['tlb_f'] = ('F', np.asarray(big / 127.0 * s2t, np.float32)), ('F', np.asarray(pick(f32('bu')) * s2t, np.float32))
            if x_head(stage):
                assert fold_ or C != 32, stage
                big = []
                if fold_:   # one channel scale over the heads, applied to their sum
                    wvo = [tensor(f'wv{h}') @ tensor(f'wo{h}') for h in range(NH)]
                    largest = np.max([np.abs(v).max(0) for v in wvo], axis=0)
                    for h in range(NH):
                        m_over[f'q_wv{h}'] = _q8_pack_float(wvo[h], 1, order, largest)
                    vs = largest / np.float32(127.0)
                    e['ats_f'] = ('F', np.asarray(vs * s1, np.float32))
                else:   # the value matrix's channel scales go into the out-projection's rows
                    vs = np.concatenate([np.abs(tensor(f'wv{h}')).max(0) / np.float32(127.0) for h in range(NH)])
                    wo_ = [tensor(f'wo{h}') * vs[32 * h:32 * h + 32, None] for h in range(NH)]
                    largest = np.max([np.abs(v).max(0) for v in wo_], axis=0)
                    for h in range(NH):
                        m_over[f'q_wo{h}'] = own_first(_q8_pack_float(wo_[h], 1, order, largest), 32, C // 16)
                    e['ats_f'] = ('F', np.asarray(largest / 127.0 * s1, np.float32))
                e['vs_f'] = ('F', np.asarray(vs, np.float32))
                k0 = 1.375 - CUBIC_K * CUBIC_C + CUBIC_C ** 3
                k2 = 12 * CUBIC_C ** 3 + 2 * CUBIC_C * (CUBIC_K - 3 * CUBIC_C ** 2)
                OPT_DEF.extend([f'#define OPT_VSMAX {vs.max():.9g}', f'#define OPT_VLIM {448.0 / vs.min():.9g}',
                              f'#define OPT_CUBIC_IN {float(LEAN_CUBIC_SCALE) / (2 * CUBIC_C):.9g}',
                              f'#define OPT_CUBIC_0 {k0:.9g}', f'#define OPT_CUBIC_2 {k2:.9g}', f'#define OPT_CUBIC_3 {-8 * CUBIC_C ** 3:.9g}'])
            if 'mlp' in X:
                floor, inverse = 0.0, []
                for b in range(NB):   # one scale for all 32 hidden units of a branch, and its inverse
                    v = tensor(f'wd{b}')
                    big = float(np.abs(v).max())
                    m_over[f'q_wd{b}'] = _q8_pack_float(v, 1, order, np.full(v.shape[1], big, np.float32))
                    inverse.append(127.0 / big)
                    floor = max(floor, float(np.abs(f32(f'bd{b}')).max()) * 127.0 / big * 127.0 / 2 ** 21)
                OPT_FLOOR.append(floor)
                e['wdi_f'] = ('F', np.asarray(inverse, np.float32))
        if lean and kind == 4 and 'cal' in X:   # the block's own matrices, from its activations on the sample windows
            x = cal_x.reshape(-1, 64, C)[:, inter(64)]
            at_ = np.zeros_like(x)
            for h in range(NH):
                qk = x @ tensor(f'wqk{h}').astype(np.float64)
                m = np.clip((qk @ qk.transpose(0, 2, 1) + np.asarray(e[f'bias{h}'][1], np.float64)) * float(LEAN_CUBIC_SCALE), -CUBIC_C, CUBIC_C)
                u = np.asarray(1.375 + CUBIC_K * m - m ** 3, np.float16).view(np.uint16)
                pr = ((u.astype(np.uint32) << 5) & 0x7fe0).astype(np.uint16).view(np.float16).astype(np.float64)
                px = (pr / pr.sum(2, keepdims=True)) @ x
                at_ += px @ wvo[h].astype(np.float64)
            r_ = (x + s1 * (at_ + f32('bo'))).reshape(-1, C)
            act = lambda h: h * (0.5 + np.clip(h, -2, 2) * (0.412109375 - 0.0810546875 * np.abs(np.clip(h, -2, 2))))
            hs = []
            for b in range(NB):
                v, bd_ = tensor(f'wd{b}'), f32(f'bd{b}')
                hs.append(act(r_ @ v.astype(np.float64) + bd_))
                top = np.full(32, np.abs(v).max(), np.float32)
                n = round_weights(v, top / 127.0, np.cov(r_.T))
                m_over[f'q_wd{b}'] = _q8_pack_float(n, 1, order, top)
                bd_ = bd_ - r_.mean(0) @ (n - v)
                e[f'bd{b}'], e[f'bd{b}_f'] = ('H', np.asarray(bd_, np.float16)), ('F', np.asarray(bd_, np.float32))
            hs, v = np.concatenate(hs, 1), np.concatenate([tensor(f'wu{b}') for b in range(NB)])
            top = np.abs(v).max(0)
            n = round_weights(v, top / 127.0, np.cov(hs.T))
            for b in range(NB):
                m_over[f'q_wu{b}'] = _q8_pack_float(n[32 * b:32 * b + 32], 1, order, top)
            bu_ = (f32('bu') - hs.mean(0) @ (n - v)) * s2
            e['mlb_f'], e['mlb'] = ('F', np.asarray(bu_, np.float32)), ('H', np.asarray(bu_, np.float16))
        q = {}
        ewd_keep = EWD_KEEP
        for name, (kd, a) in e.items():
            if kd in ('A', 'B') and name != 'wh':
                if ('q_' + name) in m_over:
                    q['q_' + name] = ('Q', m_over['q_' + name])
                else:
                    if name.startswith('ewd'):
                        # KIND 4 embedding: compact the 43 live K rows to 48 rows (3 K tiles), matching rr2_q8.comp
                        live = np.zeros(a.shape[0], bool)
                        live[ewd_keep] = True
                        if np.any(a[~live]):
                            raise SystemExit(f'{stage}: {name} has nonzero embedding rows outside the compacted layout')
                        ac = np.zeros((48, a.shape[1]), dtype=a.dtype)
                        ac[:len(ewd_keep)] = a[ewd_keep]
                        a = ac
                    # (the embedding's rows are quantised one by one: their words keep the plain order)
                    q['q_' + name] = ('Q', q8_tiles(a, 8 if (kd == 'A' and grp_on) else 1, (0, 1, 2, 3) if name.startswith('ewd') else order))
        if pair_on:
            if NB % 2 or NB < 2:
                raise SystemExit(f'{stage}: MLP_PAIR needs an even NB (got {NB})')
            for pr in range(0, NB, 2):
                ap = np.vstack([e[f'wu{pr}'][1], e[f'wu{pr + 1}'][1]])
                e[f'q_wup{pr // 2}'] = ('Q', q8_tiles(ap, 8 if grp_on else 1))
        e = dict(e)
        e.update(q)
    blob, defines = bytearray(), []
    for name, (kd, a) in e.items():
        while len(blob) % 256:
            blob.append(0)
        off = len(blob)
        if kd == 'A':
            blob += a_tiles(a).tobytes()
        elif kd == 'B':
            blob += b_tiles(a).tobytes()
        elif kd == 'T':
            blob += b_tiles(a).reshape(-1, 16, 16).transpose(0, 2, 1).tobytes()
        elif kd == 'Y':
            blob += np.ascontiguousarray(a, np.uint8).tobytes()
        elif kd == 'U':
            blob += np.ascontiguousarray(a, np.uint16).tobytes()
        elif kd == 'F':
            blob += np.ascontiguousarray(a, np.float32).tobytes()
        elif kd == 'Q':
            blob += a
        else:
            blob += np.ascontiguousarray(a, np.float16).tobytes()
        if kd == 'Q':
            defines.append(f'#define W_{name.upper()} {off // 4}u   // Q {len(a)}')
        else:
            defines.append(f'#define W_{name.upper()} {off}u   // {kd} {a.shape}')
    shape = (['#define RR2_QK16 1'] if fitted else []) + [f'#define KIND {kind}', f'#define C {C}', f'#define NH {NH}', f'#define NB {NB}', f'#define CM {CM}',
             f'#define CL {CL}', f'#define GUIDE {guide}', f'#define LEVEL {stage[3]}'] + [f'#define OPT_RFLOOR {v:.9g}' for v in OPT_FLOOR] + OPT_DEF
    side = out_h + '.f16pos.npz'
    if os.path.exists(side):
        os.remove(side)
    if f16pos:
        np.savez(side, **{f'W_{k.upper()}': v for k, v in f16pos.items()})
    open(out_bin, 'wb').write(bytes(blob))
    open(out_h, 'w').write(f'// generated by engine/rr/rr2_pack.py for {stage}\n' + '\n'.join(shape + defines) + '\n')
    print(f'{stage}: {len(blob)} bytes, {len(e)} entries')


if __name__ == '__main__':
    main()
