#!/usr/bin/env python3
"""Preset F's 32-channel stages (enc0, dec0_0, dec0_1): each head's queries and keys in 16 directions instead of 32, fitted
to recorded tokens, for d3d12/rr2_w.hlsl RR2_QK16.

usage: rr2_fold_fit.py NVNGX_DLSSD_DLL OUT_DIR DUMP_DIR...
  OUT_DIR/STAGE.npz: qk (heads x 32 x 16), bias (heads x 64 x 64), bo (32). They are made from NVIDIA's weights: they stay on
  the machine, as a built model does. compile_rr2.py takes them with D4R_RR2_FOLDFIT=OUT_DIR.
  DUMP_DIR: the network's memory after the stages of one frame, by the replay (engine/d3d12/replay_rr_d3d12.cpp) with
  D4R_ENGINE_RR_CHAIN=0 D4R_RR_TMP_STAGEDUMP=DUMP_DIR D4R_RR_TMP_STAGEDUMP_FRAME=N, of a model whose enc0.dxil is compiled with
  -DRR2_KEEP_X; and size.txt: "size RENDER_W RENDER_H PARITY" (PARITY: N & 1, the windows' shift). Several scenes, first
  frames (no history) among them.

A head's scores are q . q^T with q = x Wqk. Wqk Wqk^T has rank 16 to 0.2 - 1.5% of its energy, less in the directions that
tokens take, but its best 16 columns rounded to FP8 (as the Linux build folds it) shift the stages' means, which tints the
picture. So: the 16 columns that are best for the tokens' second moment, turned so that they round well (an orthogonal
matrix changes no score), rounded one input at a time with the errors so far cancelled on the tokens (GPTQ), and what is left
of the mean error put into the position biases and the output bias. RX 9070 XT, 1708x961 -> 2560x1440, over 8 frames of a game
recording: 45.13 dB from NVIDIA's frames against 45.20 with all 32 (45.22 with exact arithmetic; 44.69 from the weights
alone), the same tint and block error, 75 us less. The value and output projections merged as well, fitted the same way: 44.80
dB, so they stay apart."""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from enc1_ref import inter  # noqa: E402
from rr2_ref import dll_weights  # noqa: E402
from rr2_templates import values  # noqa: E402
from rrmath import e4m3, q8  # noqa: E402

STAGES = ('enc0', 'dec0_0', 'dec0_1')
UNITS = 3152                                    # the network's memory, in 1 / 32 of a byte a render pixel (NGX's units)
FP8 = np.nan_to_num(e4m3(np.arange(256, dtype=np.uint8)).astype(np.float32))
C32, WINDOWS, TURNS = np.array(inter(32)), 1500, 1500


def fp8(x):
    return FP8[q8(np.asarray(x, np.float32))]


def codes(m):
    return FP8[np.asarray(m)]


# ---------------------------------------------------------------- the recorded tokens, as windows x 64 x 32 in the k order
def plane(path, size, unit, channels, level=0, rows=None):
    w, h = ((v + 31) // 32 * 32 for v in size)
    data = np.memmap(path, np.uint8, 'r')
    if data.size != UNITS * (w * h // 32):
        raise SystemExit(f'{path}: not the network memory of {size}')
    at, w, h = unit * (w * h // 32), w >> level, (h >> level) if rows is None else rows
    return FP8[np.asarray(data[at:at + w * h * channels])].reshape(channels // 32, h, w, 32).transpose(1, 2, 0, 3).reshape(h, w, channels)


def windows(t, stage, odd, scale=1):
    sx, sy = {'enc0': ((2, 6), (6, 2)), 'dec0_0': ((4, 0), (0, 4)), 'dec0_1': ((0, 4), (4, 0))}[stage][odd]
    n = 8 // scale
    t = t[(8 - sy) % 8 // scale:, (8 - sx) % 8 // scale:]
    h, w, c = t.shape[0] // n, t.shape[1] // n, t.shape[2]
    return t[:h * n, :w * n].reshape(h, n, w, n, c).transpose(0, 2, 1, 3, 4).reshape(-1, n * n, c)


def tokens(dll, stage, directory):
    _, w, h, odd = open(os.path.join(directory, 'size.txt')).read().split()
    size, odd = (int(w), int(h)), int(odd)
    read = lambda name, *a, **k: plane(os.path.join(directory, name), size, *a, **k)
    if stage == 'enc0':
        rows = (size[1] + 31) // 32 * 32 * 2 // 3 // 8 * 8 - 16
        x = windows(read('01-enc0.bin', 1536, 32, rows=rows), stage, odd)
        x = x[:len(x) * 9 // 10]
    elif stage == 'dec0_1':
        x = windows(read('15-dec0_0.bin', 1024, 32), stage, odd)
    else:
        w = dll_weights(dll, stage)
        low, skip = windows(read('14-dec1_1.bin', 2048, 64, 1), stage, odd, 2), windows(read('01-enc0.bin', 0, 32), stage, odd)
        e = fp8(low @ codes(w['we']) + np.asarray(w['be'], np.float32))
        e = e.reshape(-1, 4, 4, 2, 2, 32).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 64, 32)
        s3 = float(np.frombuffer(values(bytes(dll))[stage][98], np.float16)[0])
        x = fp8(e + skip[..., np.argsort(C32)] * s3)[..., C32]
    return x[np.sort(np.random.default_rng(3).choice(len(x), min(WINDOWS, len(x)), False))]


# ---------------------------------------------------------------- the attention, with FP8 where the shader rounds
def softmax(s):
    m = np.clip(s * np.float32(0.017181396484375), -0.55615234375, 0.55615234375)
    u = (1.375 + 0.92730712890625 * m - m ** 3).astype(np.float16).view(np.uint16).astype(np.uint32)
    e = ((u << 5) & 0x7fe0).astype(np.uint16).view(np.float16).astype(np.float32)
    return e / e.sum(-1, keepdims=True)


def scores(x, qk):
    q = fp8(x @ qk)
    return q @ q.transpose(0, 2, 1)


def attention(x, qk, bias, v, o):
    return sum(fp8(fp8(softmax(scores(x, qk[h]) + bias[h])) @ fp8(x @ v[h]))[..., C32] @ o[h] for h in range(len(qk)))


# ---------------------------------------------------------------- the fit
def rounded(w, second):
    """w (inputs x outputs) in FP8, an input at a time, the errors so far cancelled for inputs of this second moment"""
    order = np.argsort(-np.diag(second))
    h = second[np.ix_(order, order)] + np.eye(len(w)) * 0.05 * np.trace(second) / len(w)
    u, w, q = np.linalg.cholesky(np.linalg.inv(h)).T, w[order].astype(np.float64), np.zeros(w.shape)
    for i in range(len(w)):
        q[order[i]] = fp8(w[i])
        w[i + 1:] -= np.outer(u[i, i + 1:] / u[i, i], w[i] - q[order[i]])
    return q


def fit(dll, stage, dumps):
    w = dll_weights(dll, stage)
    x = np.concatenate([tokens(dll, stage, d) for d in dumps])
    flat, some, rng = x.reshape(-1, 32).astype(np.float64), x[::max(1, len(x) // 150)], np.random.default_rng(0)
    second = flat.T @ flat / len(flat)
    e, turn = np.linalg.eigh(second)
    e = np.sqrt(np.maximum(e, e.max() * 1e-5))
    full, bias = [codes(m) for m in w['wqk']], np.stack([np.asarray(b, np.float32) for b in w['bias']])
    v, o, new, moved = [codes(m) for m in w['wv']], [codes(m) for m in w['wo']], [], bias.copy()
    hadamard = np.array([[(-1) ** bin(i & j).count('1') for j in range(16)] for i in range(16)]) / 4.0
    for h, m in enumerate(full):
        half = (turn * e).T @ m.astype(np.float64)
        s, u = np.linalg.eigh(half @ half.T)
        best16 = turn / e @ (u[:, -16:] * np.sqrt(np.maximum(s[-16:], 0)))
        want, best = some @ m, None
        want = want @ want.transpose(0, 2, 1)
        for t in range(TURNS):      # (by turns: any rotation, and one that spreads every direction over all columns)
            mix = np.linalg.qr(rng.normal(size=(16, 16)))[0] if t & 1 else (hadamard * rng.choice([-1, 1], 16))[:, rng.permutation(16)].T
            q = rounded(best16 @ mix, second)
            d = scores(some, q) - want
            error = ((d - d.mean(0)) ** 2).mean()
            if best is None or error < best[0]:
                best = error, q
        new.append(best[1].astype(np.float32))
        moved[h] += sum((scores(c, m) - scores(c, new[h])).sum(0) for c in np.array_split(x, len(x) // 500 + 1)) / len(x)
    shift = sum((attention(c, full, bias, v, o) - attention(c, new, moved, v, o)).sum((0, 1)) for c in np.array_split(x, len(x) // 500 + 1))
    return dict(qk=np.stack(new), bias=moved, bo=np.asarray(w['bo'], np.float32) + shift / len(flat))


def main():
    if sys.argv[1] == '--stage':
        stage, dll, out, *dumps = sys.argv[2:]
        np.savez(os.path.join(out, stage + '.npz'), **fit(open(dll, 'rb').read(), stage, dumps))
        return
    os.makedirs(sys.argv[2], exist_ok=True)
    jobs = [subprocess.Popen([sys.executable, __file__, '--stage', stage, *sys.argv[1:]]) for stage in STAGES]
    if any([j.wait() for j in jobs]):
        raise SystemExit('rr2_fold_fit.py: a stage failed')


if __name__ == '__main__':
    main()
