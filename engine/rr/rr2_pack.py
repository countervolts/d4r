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
from rr2_ref import STAGES, EXPAND, dll_weights  # noqa: E402
from rrmath import e4m3  # noqa: E402


def q8_tiles(a, kind):
    """RDNA2 int8 DP4A copy of an A/B weight tensor a (K x N FP8 codes in slot order).
    Each 16x16 tile is 80 uint32 words: 64 int8 words (16 rows x 4 words, four consecutive k per word)
    followed by 16 float32 per-column full-K scales (duplicated in every k tile). Layout A: [mt][kt];
    layout B: [kt][nt]."""
    k, n = a.shape
    if k % 16 or n % 16:
        raise SystemExit(f'q8_tiles: tensor shape {a.shape} is not 16-tile aligned')
    v = e4m3(a).astype(np.float32)
    scale = np.max(np.abs(v), axis=0) / np.float32(127.0)
    inv = np.where(scale > 0, np.float32(1.0) / scale, np.float32(0.0)).astype(np.float32)
    q = np.clip(np.rint(v * inv[None, :]), -127, 127).astype(np.int8)
    kt_n, nt_n = k // 16, n // 16
    out = np.zeros((kt_n, nt_n, 80), np.uint32)
    # vectorised packing: q (K, N) -> per k tile [kt][N][4 words]
    qk = q.reshape(kt_n, 16, n).transpose(0, 2, 1)  # [kt][n][16 k]
    qw = qk.reshape(kt_n, n, 4, 4).astype(np.uint8)  # [kt][n][word][4 bytes]
    words = (qw[..., 0].astype(np.uint32) | (qw[..., 1].astype(np.uint32) << 8) |
             (qw[..., 2].astype(np.uint32) << 16) | (qw[..., 3].astype(np.uint32) << 24))
    # words [kt][n][4]
    if kind == 'A':
        # tiles [mt][kt], tile rows are n within nt; data row r -> words[kt][nt*16+r]
        for mt in range(nt_n):
            for kt in range(kt_n):
                tile = out[kt, mt]
                tile[:64] = words[kt, mt * 16:(mt + 1) * 16].reshape(-1)
                tile[64:] = scale[mt * 16:(mt + 1) * 16].view(np.uint32)
    else:
        # tiles [kt][nt], data rows are n within nt
        for kt in range(kt_n):
            for nt in range(nt_n):
                tile = out[kt, nt]
                tile[:64] = words[kt, nt * 16:(nt + 1) * 16].reshape(-1)
                tile[64:] = scale[nt * 16:(nt + 1) * 16].view(np.uint32)
    # A layout order [mt][kt]; B layout order [kt][nt]
    if kind == 'A':
        arr = out.transpose(1, 0, 2).reshape(-1)
    else:
        arr = out.reshape(-1)
    return arr.astype('<u4').tobytes()


def main():
    stage, dll, out_bin, out_h = sys.argv[1:5]
    w = dll_weights(open(dll, 'rb').read(), stage)
    # ultra (compile_rr2.py D4R_RR2_QK16): queries / keys of rank 16. The scores are q . q^T with q = x . Wqk, so
    # Wqk = U S V^T gives the same scores from x . U S; its first 16 columns go to the head's first channel tile
    # (slots 0 - 15), the rest are zero and rr2_m.comp RR2_QK16 skips them
    if os.environ.get('D4R_RR_ULTRA') == '1' and stage in os.environ.get('D4R_RR2_QK16', '').split():
        from rrmath import e4m3, q8
        i32 = inter(32)
        heads = []
        for m in w['wqk']:   # C (k order) x 32 FP8 codes
            u, s, _ = np.linalg.svd(e4m3(m).astype(np.float64), full_matrices=False)
            r = np.zeros((m.shape[0], 32))
            for j in range(16):
                r[:, i32[j]] = u[:, j] * s[j]
            heads.append(q8(r))
        w['wqk'] = np.array(heads, w['wqk'].dtype)
    # ultra (compile_rr2.py D4R_RR2_VO, C = 32 only): each head's value projection times its out-projection, one C x C
    # matrix in the value projection's place (V' = x Wv Wo, so P V' is the head's share of the attention sum). The
    # FP8 image gets its rounding; the exact product goes to the binary16 position copy (OUT.h.f16pos.npz, read by
    # widen_weights.py --pos)
    f16pos = {}
    vo = os.environ.get('D4R_RR_ULTRA') == '1' and stage in os.environ.get('D4R_RR2_VO', '').split()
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
        from rrmath import e4m3, q8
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
        from rrmath import e4m3, q8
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
    if kind == 4 and os.environ.get('D4R_RR_ULTRA') == '1' and os.environ.get('D4R_RR2_XF12', '1') != '0':
        # ultra XF12 (gen_rr2_enc0.py): the gather puts features 48 + 4t + j (j = 0, 1) in slots 34 + 4t + j and drops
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
        from rrmath import e4m3, q8
        assert C == 32, stage
        # (the out-projection's input k is the value projection's output slot k, which holds its natural column I32[k])
        wvo = [e4m3(w['wv'][h]).astype(np.float64)[:, I32] @ (wo_f[h] if wo_f is not None else e4m3(w['wo'][h]).astype(np.float64))
               for h in range(NH)]
    for h in range(NH):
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
    e['cubic'] = ('U', cubic_table())
    e['act'] = ('Y', act_table())
    # every binary16 vector and position bias also as float32 ("_f"), for the shaders' f32 accumulators: the same
    # values without a conversion per element (a bias table as 16 x 16 tiles [key tile][query tile], each column-major:
    # one accumulator's elements per lane are contiguous)
    f = {}
    for name, (kd, a) in e.items():
        f[name] = (kd, a)
        if kd == 'H' and name.startswith('bias'):
            t = np.asarray(a, np.float32).reshape(4, 16, 4, 16).transpose(0, 2, 3, 1)   # [kt][qt][query][key]
            if os.environ.get('D4R_RR_GFX10') == '1':
                # gfx10's both-scaled K32 arithmetic enters the accumulator at 2^-16 (rr_gfx11_k32.glsl): store the
                # copy pre-scaled (a power of two, exact) and skip the multiply on every element load
                t = (t * np.float32(2.0 ** -16)).astype(np.float32)
            f[name + '_f'] = ('F', t)
        elif kd == 'H':
            f[name + '_f'] = ('F', np.asarray(a, np.float32))
    e = f
    int8_stages = set(os.environ.get('D4R_RR_GFX10_INT8_STAGES', 'dec1_1 dec2_1').split())
    if os.environ.get('D4R_RR_GFX10_INT8') == '1' and ('all' in int8_stages or stage in int8_stages):
        q = {}
        for name, (kd, a) in e.items():
            if kd in ('A', 'B') and name != 'wh':
                q['q_' + name] = ('Q', q8_tiles(a, kd))
        q['qz'] = ('F', np.zeros(1, np.float32))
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
            # word offset into the weight buffer for the int8 weight loader (rr_gfx11_k32.glsl LDA8/LDB8)
            defines.append(f'#define W_{name.upper()} {off // 4}u   // Q {len(a)}')
        else:
            defines.append(f'#define W_{name.upper()} {off}u   // {kd} {a.shape}')
    shape = [f'#define KIND {kind}', f'#define C {C}', f'#define NH {NH}', f'#define NB {NB}', f'#define CM {CM}',
             f'#define CL {CL}', f'#define GUIDE {guide}']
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
