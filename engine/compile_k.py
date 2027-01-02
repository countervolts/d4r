#!/usr/bin/env python3
"""Package extracted K weights and compile d4r's shaders. No PTX translator is used.

compile_k.py MODEL_PREFIX LUT.bin OUTPUT_DIRECTORY
LUT.bin holds NGX's sixteen anisotropic reconstruction tables (2048 sixteen-byte entries each): the whole
allocation behind the output launch's argument 280, as prepare_k.py writes it. NGX picks one by upscaling
ratio. A single 32768-byte table (older captures) is accepted and then serves every ratio.

--hip KERNEL_DIR --capture CAPTURE_DIR also packages the network for the native
HIP layer kernels (engine/hip_net.h): hipnet.bin ("D4RKHIP1", the eleven layers in
network order with the weight allocations exactly as NGX uploads them, which the
native kernels read) and hip/dltss_pwin_*_layer.hsaco copied from KERNEL_DIR. With --hip-accuracy, hip/ takes the
accuracy build for the five deep layers listed in HIP_ROUNDED_LAYERS (same speed, closer to NVIDIA; RDNA3 only).
CAPTURE_DIR/replay must hold one captured launch of each dltss_pwin_*_layer with
its weight allocation (D4R_CUDA_REPLAY_DUMP_DIR, filter dltss_pwin). HDR and LDR
share the weights, so one hipnet.bin serves both variants.
"""
# D4RK0002 couples the package to the exposure stage's sample grid: the engine passes automatic exposure the
# native output/2 source grid (mandatory dispatch size and uniform sampleSize), and the K1 package's exposure
# shader and dispatch assume the render grid, so a K1 offsets blob is not interchangeable with this runtime.
# Nothing else in the package changed meaning: the tensor offsets and the layer/input/output stages are the same.
import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import numpy as np

from extract_k import LAYERS
from test_k import defines, params
import hlsl_build
import shader_pool

HERE = Path(__file__).resolve().parent
MAGIC = b'D4RK0002'
MANIFEST_VERSION = 2

# Native HIP packaging (hipnet.bin). The layer order is the network order of extract_k.LAYERS; NGX uploads every
# layer's weights back to back into one allocation in the layout the native kernels read
# (kernels/tools/pwin_model.Layout), so each blob is the launch's PwinParams.w up to the next layer's weights
# pointer. `divisor` is the token-grid divisor of makeKShape (2**shift); the sx/sy written per entry are the
# frame-0 window shifts (the backend recomputes the whole eight-frame cycle itself).
HIP_ORDER = ['enc0', 'enc1', 'enc2', 'enc3', 'enc4', 'dec5', 'dec4', 'dec3', 'dec2', 'dec1', 'dec0']
HIP_KERNEL = 'dltss_pwin_{}_layer'
HIP_DIVISOR = {'enc0': 1, 'enc1': 2, 'enc2': 4, 'enc3': 8, 'enc4': 16, 'dec5': 32,
               'dec4': 16, 'dec3': 8, 'dec2': 4, 'dec1': 2, 'dec0': 1}
# makeKWindows (engine/k_frame.cpp): an eight-frame cycle of per-axis shifts; the five deepest layers move and
# every shallower one follows from the one below as (2 * shift + 4) mod 8. depth 0 = dec5, 1 = enc4/dec4,
# 2 = enc3/dec3; the rest keep shift 4.
HIP_CYCLE = ((0, 2), (5, 6), (4, 0), (1, 4), (7, 5), (2, 1), (3, 7), (6, 3))
HIP_ROLE = {'dec5': 0, 'enc4': 1, 'dec4': 1, 'enc3': 2, 'dec3': 2}


def hip_shift(role, frame):
    x, y = HIP_CYCLE[frame % 8]
    for _ in range(role):
        x, y = (2 * x + 4) % 8, (2 * y + 4) % 8
    return x, y


def hip_weight_place(launch, offset=64):
    """The weight allocation a launch's PwinParams.w (argument at `offset`) points into: (base, size, path, ptr)."""
    ptr = struct.unpack_from('<Q', open(f'{launch}/args.bin', 'rb').read(), offset)[0]
    if ptr == 0:
        raise ValueError(f'{launch}: no weight pointer')
    for line in open(f'{launch}/manifest.txt'):
        q = line.split()
        if q and q[0] == 'alloc':
            path = f'{launch}/alloc-{q[1]}.bin'; base = int(q[2], 16); size = os.path.getsize(path)
            if base <= ptr < base + size:
                return (base, size, path, ptr)
    raise ValueError(f'{launch}: the weights allocation is missing')


# The fast build of a layer keeps extra precision (f32) where NVIDIA's kernels round to f16 after every k16 step; the
# accuracy build rounds as NVIDIA does. For these five deep layers the accuracy build runs at the same speed (RDNA3,
# gfx1101, 960x540 -> 1080p: network 0.6846 ms with them vs 0.6873 ms all-fast, inside the 0.005 ms frame-to-frame
# noise) and brings K's output much closer to NVIDIA's (identical pixels against pure NVIDIA code, 40-frame pan:
# 94.5% -> 99.2% on frame 1, 33% -> 61% on frame 40). The six shallow layers cost +0.007 .. +0.032 ms each in
# accuracy form (+0.12 ms in all), so they keep the fast build. hip/ takes the accuracy build for these layers when the
# accuracy set is packaged too; hip-accuracy/ is unchanged. Only measured on RDNA3 (gfx110x): other architectures keep
# the fast build until their timings are checked. D4R_K_ROUNDED_LAYERS="enc3,enc4" overrides the list; set it empty
# to package the fast build everywhere.
HIP_ROUNDED_LAYERS = ('enc3', 'enc4', 'dec5', 'dec4', 'dec3')
HIP_ROUNDED_ARCH = 'gfx110'


def hip_rounded_layers(kernels, accuracy):
    """The layers hip/ takes from the accuracy set: none without an accuracy set."""
    if accuracy is None:
        return ()
    override = os.environ.get('D4R_K_ROUNDED_LAYERS')
    if override is not None:
        names = tuple(n.strip() for n in override.split(',') if n.strip())
        unknown = [n for n in names if n not in HIP_ORDER]
        if unknown:
            raise ValueError(f'D4R_K_ROUNDED_LAYERS: unknown layer(s) {unknown}; the layers are {HIP_ORDER}')
        return names
    return HIP_ROUNDED_LAYERS if Path(kernels).name.startswith(HIP_ROUNDED_ARCH) else ()


def package_hip(output, kernels, capture, accuracy=None):
    """Writes hipnet.bin + hip/*.hsaco. The kernels' PwinParams.w is the launch's argument at byte 64.
    NGX packs the eleven layers back to back in one allocation, so a layer's blob is its region up to the
    next layer's weights pointer (the last one to the end of the allocation)."""
    place = {}
    for name in HIP_ORDER:
        found = sorted(glob.glob(f'{capture}/replay/replay-*-{HIP_KERNEL.format(name)}'))
        if not found:
            raise ValueError(f'{capture}: no captured launch of {HIP_KERNEL.format(name)}')
        place[name] = hip_weight_place(found[0])
    # The per-layer region rule below needs the layers to be packed in network order inside one allocation;
    # NGX does that (and packs it identically for HDR and LDR), so a different order must be noticed here.
    offsets = [(place[name][3] - place[name][0]) for name in HIP_ORDER]
    if offsets != sorted(offsets) or len(set(offsets)) != len(offsets) or offsets[0] != 0:
        raise ValueError(f'{capture}: the layers are not packed in network order: {offsets}')
    blobs, at = [], 16 + 64 * len(HIP_ORDER)
    head = struct.pack('<8sI4x', b'D4RKHIP1', len(HIP_ORDER))
    for name in HIP_ORDER:
        base, size, path, ptr = place[name]
        following = [p for b, _, _, p in place.values() if b == base and p > ptr]
        end = min(following) if following else base + size
        with open(path, 'rb') as f:
            f.seek(ptr - base)
            w = bytearray(f.read(end - ptr))
        pad = (-len(w)) % 64
        role = HIP_ROLE.get(name)
        sx, sy = hip_shift(role, 0) if role is not None else (4, 4)
        head += struct.pack('<32siiIIQQ', HIP_KERNEL.format(name).encode(), sx, sy, HIP_DIVISOR[name], 0, at, len(w))
        blobs += [w, bytes(pad)]; at += len(w) + pad
    (output / 'hipnet.bin').write_bytes(head + b''.join(blobs))
    # hip/: the layers vkhip runs by default; hip-accuracy/ (optional): the accuracy set, taken with
    # [Kernels] PreferAccuracy. Both read the same hipnet.bin.
    rounded = hip_rounded_layers(kernels, accuracy)
    for folder, source in (('hip', kernels), ('hip-accuracy', accuracy)):
        if source is None:
            continue
        (output / folder).mkdir(exist_ok=True)
        for name in HIP_ORDER:
            # hip/ takes the accuracy build for the layers in `rounded` (see HIP_ROUNDED_LAYERS)
            src = (accuracy if folder == 'hip' and name in rounded else source) / f'{HIP_KERNEL.format(name)}.hsaco'
            if not src.exists():
                raise ValueError(f'{src} is missing')
            (output / folder / src.name).write_bytes(src.read_bytes())
        # dec0 with the compact head (kernels/build.sh builds it for RDNA3) and with the packed one (gfx1101 on Linux): vkhip
        # takes one when the fast set has it, and its presence makes the engine create the output stages' variant for it
        for suffix in ('_h32', '_packed'):
            variant = source / f'{HIP_KERNEL.format("dec0")}{suffix}.hsaco'
            target = output / folder / variant.name
            if folder == 'hip' and variant.exists() and 'dec0' not in rounded:
                target.write_bytes(variant.read_bytes())
            else:
                target.unlink(missing_ok=True)
    if rounded:
        print(f'hip/: accuracy build for {", ".join(rounded)} (same speed, closer to NVIDIA); fast build for the other layers')


def tensor_spans(e):
    c, h, x = e['C'], e['H'], e['X']
    for key in ('g1', 'bo', 'g2', 'b2'):
        yield e[key], 16 * c
    for key, size in (('qkv', c * 32), ('table', 64 * 64), ('wo', 32 * c),
                      ('w1', c * 32), ('b1', 16 * 32), ('w2', 32 * c)):
        expected = {'qkv': h * 3, 'table': h, 'wo': h, 'w1': c // 8, 'b1': c // 8, 'w2': c // 8}[key]
        if len(e[key]) != expected:
            raise ValueError(f'{key}: expected {expected} tensors')
        for offset in e[key]:
            yield offset, size
    for key, size in {'embed_w': 16 * c, 'embed_b': 16 * c,
                      'merge_w': 4 * c * e.get('merge_n', 0), 'merge_b': 16 * e.get('merge_n', 0),
                      'expand_w': x * 4 * c, 'expand_b': 16 * 4 * c,
                      'head_w': c * 48, 'head_b': 16 * 48}.items():
        if key in e:
            yield e[key], size


def validate(index, weight_bytes):
    if list(index) != list(LAYERS):
        raise ValueError('expected the eleven preset K layers in network order')
    if weight_bytes <= 0 or weight_bytes % 2:
        raise ValueError('weights must be nonempty f16 data')
    for name, (kind, heads, c, x, pos) in LAYERS.items():
        e = index[name]
        if (e['kind'], e['H'], e['C'], e['X'], e['posattn']) != (kind, heads, c, x, pos):
            raise ValueError(f'{name}: incompatible layer shape')
        required = ('embed_w', 'embed_b') if kind == 'enc0' else ()
        required += ('merge_w', 'merge_b', 'merge_n') if kind in ('enc', 'enc0') else ()
        required += ('expand_w', 'expand_b') if kind in ('dec', 'dec0') else ()
        required += ('head_w', 'head_b') if kind == 'dec0' else ()
        for key in required:
            if key not in e:
                raise ValueError(f'{name}: missing {key}')
        if kind in ('enc', 'enc0') and e['merge_n'] != (x + 15) // 16 * 16:
            raise ValueError(f'{name}: invalid merge stride')
        for offset, size in tensor_spans(e):
            if not isinstance(offset, int) or offset < 0 or offset % 16 or (offset + size) * 2 > weight_bytes:
                raise ValueError(f'{name}: tensor at {offset} with {size} elements is outside/alignment-invalid')


def pack_i8_weights(weights_path, index, qkv, wo, mlp=False, w1g=0, fast=False, f16_layers=()):
    """Quality-gated int8 K approximation (K_I8_QKV/K_I8_WO/K_I8_MLP): repack qkv/wo and optionally the MLP w1/w2
    matrices in place inside their unchanged f16 spans, and write int8_qkvwo.bin (D4K8 + flags bit0 qkv/bit1 wo/
    bit2 MLP) for the runtime.  MLP w1 is symmetric per-column int8 over the K rows (one K group or K-group w1g=32);
    w2 is per-column int8 with the fixed 0.18 f16 shift encoding (scale, 128*scale*rowsum and the summed f32 shift
    constant at slotbase+10*C dwords), matching layer_dot2*.comp D4R_K_I8_MLP.
    fast: the bytes of a word in D4R_K_I8_FAST's order. f16_layers keep binary16 products; the runtime leaves the matrices
    of an int8 package as they are, so theirs get its pair interleave ([K/2][N] pairs) here."""
    w = np.fromfile(weights_path, dtype='<f2')
    buf = bytearray(w.tobytes())
    CSHIFT = 0.1800537109375

    def pack_words_cols(wf, group=None):
        k, n = wf.shape
        G = k if group is None else int(group)
        assert k % G == 0 and k % 4 == 0
        q = np.zeros((k, n), np.int8); scs = []; rsums = []
        for g in range(k // G):
            blk = wf[g * G:(g + 1) * G]
            mx = np.max(np.abs(blk), axis=0).astype(np.float32)
            sc = (mx * (np.float32(1.0) / np.float32(127.0))).astype(np.float32)
            inv = np.where(mx > 0, np.float32(127.0) / np.where(mx > 0, mx, np.float32(1.0)), np.float32(0.0)).astype(np.float32)
            qq = np.clip(np.rint(blk * inv[None, :]), -127, 127).astype(np.int8)
            q[g * G:(g + 1) * G] = qq
            scs.append(sc)
            rsums.append(np.sum(qq.astype(np.float32), axis=0).astype(np.float32))
        qu = q.reshape(k // 4, 4, n).astype(np.uint32) & 0xff
        b = (0, 2, 1, 3) if fast else (0, 1, 2, 3)
        words = (qu[:, b[0], :] | (qu[:, b[1], :] << 8) | (qu[:, b[2], :] << 16) | (qu[:, b[3], :] << 24)).astype('<u4')
        return words, np.stack(scs, 0), np.stack(rsums, 0)

    # qkv/wo packing (K_I8_QKV/K_I8_WO)
    def pack(off, k, n):
        if off % 16 or k % 4:
            raise ValueError('int8 weight slot alignment: offset must be 16 and K a multiple of 4')
        wf = w[off:off + k * n].reshape(k, n).astype(np.float32)
        words, scs, _ = pack_words_cols(wf)
        data = words.tobytes() + scs.reshape(-1).astype('<f4').tobytes()
        if len(data) > k * n * 2:
            raise ValueError('int8 matrix packing exceeds its f16 tensor span')
        d0 = (off // 2) * 4
        buf[d0:d0 + len(data)] = data
    def interleave(off, k, n):
        pairs = np.frombuffer(bytes(buf[off * 2:(off + k * n) * 2]), '<u2').reshape(k // 2, 2, n).transpose(0, 2, 1)
        buf[off * 2:(off + k * n) * 2] = pairs.tobytes()
    for name in f16_layers:
        e = index[name]; c = e['C']
        for key, k, n, packed in (('qkv', c, 32, qkv), ('wo', 32, c, wo), ('w1', c, 32, mlp), ('w2', 32, c, mlp)):
            for off in e[key] if packed else ():
                interleave(off, k, n)
    layers = [e for name, e in index.items() if name not in f16_layers]
    for e in layers:
        c, h = e['C'], e['H']
        for hh in range(h):
            if qkv:
                for j in range(3):
                    pack(e['qkv'][3 * hh + j], c, 32)
            if wo:
                pack(e['wo'][hh], 32, c)
    if mlp:
        for e in layers:
            c = e['C']; gw = c if not w1g else int(w1g)
            if c % gw != 0:
                raise ValueError('K_I8_MLP_W1G must divide C')
            const = np.zeros(c, np.float64)
            for ch in range(c // 8):
                off1 = e['w1'][ch]
                w1 = w[off1:off1 + c * 32].reshape(c, 32).astype(np.float32)
                words1, sc1, _ = pack_words_cols(w1, group=(None if not w1g else gw))
                data1 = words1.tobytes() + sc1.astype('<f4').tobytes()
                d1 = (off1 // 2) * 4
                if d1 + len(data1) > (off1 + c * 32) * 2:
                    raise ValueError('int8 MLP w1 packing exceeds its f16 tensor span')
                buf[d1:d1 + len(data1)] = data1
                off2 = e['w2'][ch]
                w2 = w[off2:off2 + 32 * c].reshape(32, c).astype(np.float32)
                words2, sc2, rs2 = pack_words_cols(w2, group=32)
                A = sc2[0].astype(np.float32)
                B = (np.float32(128.0) * A * rs2[0]).astype(np.float32)
                data2 = words2.tobytes() + A.astype('<f4').tobytes() + B.astype('<f4').tobytes()
                d2 = (off2 // 2) * 4
                if d2 + len(data2) + (4 * c if ch == 0 else 0) > (off2 + 32 * c) * 2:
                    raise ValueError('int8 MLP w2 packing exceeds its f16 tensor span')
                buf[d2:d2 + len(data2)] = data2
                const += -CSHIFT * A.astype(np.float64) * rs2[0].astype(np.float64)
            off2_0 = e['w2'][0]; d2_0 = (off2_0 // 2) * 4
            vec = const.astype(np.float32).astype('<f4').tobytes()
            boff = d2_0 + 10 * c * 4
            if boff + len(vec) > (off2_0 + 32 * c) * 2:
                raise ValueError('int8 MLP w2 shift constant exceeds its f16 tensor span')
            buf[boff:boff + len(vec)] = vec
    Path(weights_path).write_bytes(buf)
    flags = (1 if qkv else 0) | (2 if wo else 0) | (4 if mlp else 0)
    (Path(weights_path).parent / 'int8_qkvwo.bin').write_bytes(b'D4K8' + struct.pack('<I', flags))


# compile_k.py --rdna2 (docs/rdna2-speedups.md): the layers whose value and output projections are folded into one matrix, and
# which keep binary16 products. They have the most tokens and lose the most from int8 (K_RDNA2_INT8=0: no int8 at all).
RDNA2_F16_LAYERS = ('enc0', 'dec0')


def fold_rdna2_weights(weights_path, index):
    """--rdna2: rewrites weights.bin for layer_dot2.comp's D4R_K_FOLD_WO and D4R_K_FOLD_HEAD.  In enc0 and dec0 every head's
    value matrix becomes W_V x W_O.  dec0's head matrix is reduced to the sixteen values a token output_k.comp reads (of a
    sub-block's ten: 0, 1, the mean of 3 .. 7, and 9) in its first columns; the MLP's W2 become W2 x W_H and the head's
    bias takes in b2 x W_H, so the residual is never formed."""
    source = np.fromfile(weights_path, dtype='<f2')
    out = source.copy()
    def read(off, k, n):
        return source[off:off + k * n].reshape(k, n).astype(np.float64)
    def write(off, k, n, m):   # the matrix's first columns; the others are not read
        f = np.zeros((k, n)); f[:, :m.shape[1]] = m
        out[off:off + k * n] = f.astype(np.float16).ravel()
    for name in RDNA2_F16_LAYERS:
        e = index[name]; c = e['C']
        for h in range(e['H']):
            v = e['qkv'][3 * h + 2]
            write(v, c, 32, read(v, c, 32) @ read(e['wo'][h], 32, c))
    e = index['dec0']; c = e['C']
    head, bias = head16(read(e['head_w'], c, 48)), head16(read(e['head_b'], 1, 48))
    write(e['head_w'], c, 48, head)
    for off in e['w2']:
        write(off, 32, c, read(off, 32, c) @ head)
    write(e['head_b'], 1, 48, bias + read(e['b2'], 1, c) @ head)
    out.tofile(weights_path)


def constant_offsets(e):
    """-D for layer_dot2*.comp K_CONST_OFFS (k_offsets.glsl): the layer's weight offsets, compiled in"""
    step = lambda v: v[1] - v[0]
    heads = {step(e['qkv'][j::3]) for j in range(3)} | {step(e['table']), step(e['wo'])}
    if len(heads) != 1:
        raise ValueError('the heads\' weights are not evenly spaced')
    slots = {'H4': e['qkv'][0], 'H5': e['qkv'][1], 'H6': e['qkv'][2], 'H7': e['table'][0], 'H8': e['wo'][0], 'HS': heads.pop(),
             'C44': e['w1'][0], 'C44S': step(e['w1']), 'C45': e['b1'][0], 'C45S': step(e['b1']), 'C46': e['w2'][0], 'C46S': step(e['w2']),
             'F1': e['bo'], 'F3': e['b2'], 'F104': e.get('merge_w', e.get('expand_w', 0)), 'F105': e.get('merge_b', e.get('expand_b', 0)),
             'F106': e.get('embed_w', e.get('head_w', 0)), 'F107': e.get('embed_b', e.get('head_b', 0))}
    return ['-DK_CONST_OFFS=1'] + [f'-DK_{name}={value}u' for name, value in slots.items()]


def d3d12_weight_tiles(index, weights, llpc=False, wvo_scaled=False):
    """Transpose individual 16x16 B-operand tiles, preserving binary16 bits and
    all offsets/strides. Nonmatrix data and the canonical Vulkan file are untouched.
    llpc: also the patch merge / expansion, embedding and head weights (weights_llpc.bin).
    wvo_scaled: opt-in D4R_K_WVO_SCALED=1 fuses (W_V @ W_O) * 0.125 into enc0/dec0 wo tiles."""
    source = np.frombuffer(weights, dtype='<u2')
    packed = source.copy()
    matrices = {}
    unpacked_offsets = set()
    for e in index.values():
        for key, value in e.items():
            if key in ('g1', 'bo', 'g2', 'b2', 'table', 'b1', 'embed_b', 'merge_b', 'expand_b', 'head_b') or                     (not llpc and key in ('embed_w', 'merge_w', 'expand_w', 'head_w')):
                unpacked_offsets.update(value if isinstance(value, list) else [value])
        if llpc:
            c = e['C']
            shapes = {'embed_w': (16, c), 'merge_w': (4 * c, e.get('merge_n', 0)), 'expand_w': (e['X'], 4 * c),
                      'head_w': (c, 48)}
            for key, (k, n) in shapes.items():
                if key in e:
                    if e[key] in matrices and matrices[e[key]] != (k, n):
                        raise ValueError('incompatible aliased LLPC weight matrices')
                    matrices[e[key]] = (k, n)
        for key in ('qkv', 'wo', 'w1', 'w2'):
            k, n = (e['C'], 32) if key in ('qkv', 'w1') else (32, e['C'])
            for offset in e[key]:
                if offset in matrices and matrices[offset] != (k, n):
                    raise ValueError('incompatible aliased D3D12 weight matrices')
                matrices[offset] = (k, n)
    # A transposed tile cannot share storage with a tensor read in its original
    # layout. Exact aliases of the same matrix are supported.
    spans = sorted(set(span for e in index.values() for span in tensor_spans(e)))
    for offset, (k, n) in matrices.items():
        end = offset + k * n
        if offset in unpacked_offsets:
            raise ValueError('D3D12 weight matrix aliases a tensor that must remain row-major')
        if offset < 0 or end > source.size or k % 16 or n % 16:
            raise ValueError('invalid D3D12 weight matrix span')
        if any(other < end and offset < other + size and (other, size) != (offset, k * n)
               for other, size in spans):
            raise ValueError('overlapping D3D12 weight tensors cannot be tile-transposed')
        packed[offset:end] = source[offset:end].reshape(k // 16, 16, n // 16, 16).transpose(0, 3, 2, 1).ravel()
    if wvo_scaled:
        for lname in ('enc0', 'dec0'):
            e = index[lname]
            c = e['C']
            for h in range(e['H']):
                ov, oo = e['qkv'][3 * h + 2], e['wo'][h]
                wv = source[ov:ov + c * 32].reshape(c, 32).view(np.float16).astype(np.float32)
                wo = source[oo:oo + 32 * c].reshape(32, c).view(np.float16).astype(np.float32)
                wvo = ((wv @ wo) * 0.125).astype(np.float16).view('<u2')
                packed[oo:oo + c * c] = wvo.reshape(c // 16, 16, c // 16, 16).transpose(0, 3, 2, 1).ravel()
    return packed.tobytes()


# the output stage's stores (output_store.glsl): define, name
OUTPUT_STORES = ((None, 'output_k'), ('OUTPUT_RGB10', 'output_k_rgb10'), ('OUTPUT_RGBA8', 'output_k_store_rgba8'),
                 ('OUTPUT_R11G11B10', 'output_k_store_r11g11b10'), ('OUTPUT_RGBA32F', 'output_k_store_rgba32f'),
                 ('OUTPUT_BGRA8', 'output_k_store_bgra8'), ('OUTPUT_E5B9G9R9', 'output_k_store_e5b9g9r9'))


def packed_stages(output, ldr, hist):
    """The fast output stages once more for the packed head (output_k.comp K_PACKED_HEAD), in a package with the dec0 that
    writes it (kernels/build.sh _packed). The runtime takes that head when every stage it could need has its twin."""
    packed = (output / 'hip' / f'{HIP_KERNEL.format("dec0")}_packed.hsaco').exists()
    for blend, suffix in ((None, ''),) + (() if ldr else (('0.5', '_lin50'), ('1.0', '_lin100'))):
        for define, store in OUTPUT_STORES:
            target = output / f'{store}{suffix}_packed.spv'
            if not packed:
                target.unlink(missing_ok=True)
                continue
            shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *hist, '-DK_PACKED_HEAD=1',
                             *([f'-DLIN_BLEND={blend}'] if blend else []), *([f'-D{define}=1'] if define else []),
                             *(['-DLDR=1'] if ldr else []), str(HERE / 'output_k.comp'), '-o', str(target)])


# The network for RDNA4 on RADV, for 64-lane waves: these layers have one wave per window and wait for each other's windows
# instead of a barrier (layer_k64.comp, k_flow.glsl: <layer>_w64.spv). The three deepest have few windows and more channels
# than one wave's registers hold: up to six dispatches of many groups per window (layer_k64_split.comp: <layer>_w64_s1.spv ...
# and <layer>_w64_split.bin, the phases' group counts per window, 0: none).
WAVE64_LAYERS = ('enc0', 'enc1', 'enc2', 'enc3', 'dec3', 'dec2', 'dec1', 'dec0')


def head16(m):
    """dec0's head for the output stage, of the 48 columns of m: of the ten channels of each of a token's four sub-blocks 0, 1,
    the mean of 3 .. 7 (all that the token feature takes of them) and 9"""
    return np.concatenate([np.stack([m[:, 10 * q], m[:, 10 * q + 1], 0.2 * m[:, 10 * q + 3:10 * q + 8].sum(1), m[:, 10 * q + 9]], 1)
                           for q in range(4)], 1)


def wave64_split(output, name, e):
    tiles = e['C'] // 16
    groups = [tiles if e['kind'] == 'dec' else 0, e['H'], tiles, 2 * tiles, tiles, -(-e['X'] // 16) if e['kind'] == 'enc' else 0, 0]
    for phase, count in enumerate(groups, 1):
        if count:
            subprocess.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *defines(e, [f'-DPHASE={phase}']),
                            str(HERE / 'layer_k64_split.comp'), '-o', str(output / f'{name}_w64_s{phase}.spv')], check=True)
    (output / f'{name}_w64_split.bin').write_bytes(struct.pack('<7I', *groups))


def wave64_stages(output, ldr, planar):
    """The stages around that network for RDNA4 (input_k64.comp, output_k64.comp): input_k_w64.spv, with the colour tiled
    input_k_w64t.spv, and beside every output stage <stage>_w64.spv"""
    def build(source, name, *flags):
        subprocess.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *(['-DHIST_PLANAR=1'] if planar else []),
                        *(['-DLDR=1'] if ldr else []), *flags, str(HERE / source), '-o', str(output / f'{name}_w64{"t" if "-DCTILE=1" in flags else ""}.spv')],
                       check=True)
    build('input_k64.comp', 'input_k')
    build('input_k64.comp', 'input_k', '-DCTILE=1')
    for blend, suffix in ((None, ''), *(() if ldr else (('0.5', '_lin50'), ('1.0', '_lin100')))):
        for define, store in OUTPUT_STORES:
            build('output_k64.comp', store + suffix, *([f'-D{define}=1'] if define else []), *([f'-DLIN_BLEND={blend}'] if blend else []))


def folds(index):
    """Whether fold_ends applies: enc0 and dec0 have 32 channels, a constant attention and their gains in the matrices"""
    return all(index[name]['C'] == 32 and index[name]['posattn'] and index[name].get('fold_gains', True) for name in ('enc0', 'dec0'))


def fold_ends(index, weights, gelu=1.0):
    """The 32-channel layers' matrices multiplied together where nothing lies between them: d3d12_weight_tiles(llpc=True),
    except in the places of
    - enc0's and dec0's output projections: Wv Wo (C x C) as binary16. Their attention is a constant matrix P, so
      P (X Wv) Wo = P (X (Wv Wo)) takes half the products; about 85 dB from the two-step form, as far as that is from
      the reference with exact sums
    - dec0's head: the sixteen values of head16, C x 16. The head is linear, so the MLP's second matrices take it in
      (W2 W_H, 32 x 16) and its bias takes b2 W_H: the block's output itself is never formed
    gelu: a factor on the MLPs' second matrices (layer_k_t.hlsl K_LEAN's activation is twice the GELU: 0.5)"""
    source = np.frombuffer(weights, dtype='<f2')
    packed = np.frombuffer(d3d12_weight_tiles(index, weights, llpc=True), dtype='<f2').copy()
    if not folds(index):
        raise ValueError('the value and output projections cannot be folded')
    def matrix(offset, k, n):
        return source[offset:offset + k * n].reshape(k, n).astype(np.float64)
    def write(offset, w):
        k, n = w.shape
        w = w.astype(np.float16)
        if not np.isfinite(w).all():
            raise ValueError('a folded matrix leaves binary16')
        packed[offset:offset + k * n] = w.reshape(k // 16, 16, n // 16, 16).transpose(0, 3, 2, 1).ravel()
    for name in ('enc0', 'dec0'):
        e = index[name]
        c = e['C']
        for h in range(e['H']):
            write(e['wo'][h], matrix(e['qkv'][3 * h + 2], c, 32) @ matrix(e['wo'][h], 32, c))
        head = head16(matrix(e['head_w'], c, 48)) if name == 'dec0' else None
        for o in e['w2']:
            if head is not None or gelu != 1.0:
                write(o, gelu * (matrix(o, 32, c) if head is None else matrix(o, 32, c) @ head))
        if head is not None:
            write(e['head_w'], head)
            packed[e['head_b']:e['head_b'] + 16] = (head16(matrix(e['head_b'], 1, 48)) + matrix(e['b2'], 1, c) @ head).astype(np.float16).ravel()
    return packed.tobytes()


# the layers of d3d12/layer_k_stream.hlsl
STREAM_LAYERS = ('enc1', 'enc2', 'enc3', 'dec3', 'dec2', 'dec1')
# Those with so many windows that one 64-lane wave for each pays (d3d12/layer_k_w64.hlsli), with the same weights and bindings.
# K_LAYERS_64=0: four waves of 32 lanes a window, as in the others. (enc0: d3d12/layer_k_front.hlsl)
WIDE_LAYERS = {'enc1': 'layer_k_w64.hlsl', 'dec1': 'layer_k_w64.hlsl', 'dec0': 'layer_k_back.hlsl'}


def wide_layer(name, flags=()):
    """the source of a layer of the fast set in 64-lane waves, or None. FLAGS: stream_weights' for it (K_QK16=1 has another order)"""
    return WIDE_LAYERS.get(name) if os.environ.get('K_LAYERS_64', '1') != '0' and '-DK_QK16=1' not in flags else None


# and those of d3d12/layer_k_deep.hlsl, in several dispatches each, with the waves of a group that share its channels out: TW in the
# projection with the MLP (and its branches), MW in the patch merge, EW in the patch expansion
DEEP_LAYERS = {'enc4': {'TW': 4, 'MW': 2}, 'dec5': {'TW': 10}, 'dec4': {'TW': 4, 'EW': 2}}


def deep_parts(name, e):
    """the dispatches of a layer of d3d12/layer_k_deep.hlsl: (PHASE, groups a window)"""
    return (([(0, 4)] if e['kind'] == 'dec' else []) + [(1, e['H']), (2, 4)] +
            ([(3, e['merge_n'] // 16 // DEEP_LAYERS[name]['MW'])] if e['kind'] == 'enc' else []))


def qk16(e, source, limit=1e-3):
    """A layer's query and key matrices (C x 32 each) as C x 16 with the same scores, or None. The scores need the product
    Wq Wk^T only, and in the middle layers that has rank 16: what the rest holds (its share of the energy) is below LIMIT in
    every head. The directions are mixed by an orthogonal matrix, so that no column carries most of a score.
    It is close to the full matrices, not the same, so stream_weights takes the whole ones; K_QK16=1 asks for these."""
    if e['posattn']:
        return None
    mix, pairs, c = np.ones((1, 1)), [], e['C']
    while len(mix) < 16:
        mix = np.block([[mix, mix], [mix, -mix]])
    for h in range(e['H']):
        q, k = (source[o:o + c * 32].view('<f2').reshape(c, 32).astype(np.float64) for o in e['qkv'][3 * h:3 * h + 2])
        u, s, v = np.linalg.svd(q @ k.T)
        if (s[16:] ** 2).sum() > limit * (s ** 2).sum():
            return None
        root = np.sqrt(s[:16])
        pairs.append([(m * root @ mix / 4.0).astype('<f2').view('<u2') for m in (u[:, :16], v[:16].T)])
    return pairs


class WeightStream:
    """tensors one after the other, each from a multiple of 512 bytes on"""
    def __init__(self):
        self.parts, self.size = [], 0

    def add(self, data):
        start, data = self.size, np.ascontiguousarray(data).tobytes()
        self.parts.append(data + b'\0' * (-len(data) % 512))
        self.size += len(self.parts[-1])
        return start

    def file(self, layers):
        """D4RWST01, a bit for each layer it holds, the tensors"""
        return b'D4RWST01' + struct.pack('<II', sum(1 << i for i in layers), 0) + b''.join(self.parts)


def stream_weights(index, weights, names):
    """weights_stream_d3d12.bin, and per layer of NAMES the byte offsets layer_k_stream.hlsl or layer_k_deep.hlsl is compiled
    with. The numbers are d3d12_weight_tiles', but the MLPs' second matrices are halved for the former (its activation is twice
    the GELU); every 16x16 tile lies in one piece, and the tiles lie in the order of their use."""
    source, stream = np.frombuffer(weights, dtype='<u2'), WeightStream()
    add = stream.add
    def tiles(offset, k, n):        # K x N -> [K / 16][N / 16][n][k]
        return source[offset:offset + k * n].reshape(k // 16, 16, n // 16, 16).transpose(0, 2, 3, 1)
    offsets = {}
    for name in names:
        e = index[name]
        c, d, deep = e['C'], {}, DEEP_LAYERS.get(name)
        # a head: Q, K, V by channel tile (a constant attention: V), then O by output tile; an MLP branch: the same
        projected = lambda o: tiles(o, 32, c).transpose(1, 0, 2, 3).ravel()
        half = lambda w: (w.view('<f2') * np.float16(0.5)).view('<u2')
        low = qk16(e, source) if os.environ.get('K_QK16', '0') != '0' and not deep else None
        narrow = lambda m: m.reshape(c // 16, 16, 16).transpose(0, 2, 1)       # C x 16 -> [C / 16][n][k]
        # (in 16 directions: a tile of Q and one of K by turns)
        asked = lambda h: ([np.stack([narrow(m) for m in low[h]], 1).ravel(), tiles(e['qkv'][3 * h + 2], c, 32).ravel()] if low else
                           [tiles(o, c, 32).ravel() for o in e['qkv'][3 * h + (2 if e['posattn'] else 0):3 * h + 3]])
        if deep:        # a head: Q, K and V, a channel tile of each by turns
            main = [np.stack([tiles(o, c, 32) for o in e['qkv'][3 * h:3 * h + 3]], 1).ravel() for h in range(e['H'])]
        else:
            main = ([np.concatenate(asked(h) + [projected(e['wo'][h])]) for h in range(e['H'])] +
                    [np.concatenate([tiles(a, c, 32).ravel(), half(projected(b))]) for a, b in zip(e['w1'], e['w2'])])
        d['S_MAIN'] = add(np.concatenate(main))
        d['S_TABLE'] = add(np.concatenate([source[o:o + 4096].reshape(4, 16, 4, 16).transpose(0, 2, 1, 3).ravel() for o in e['table']]))
        if deep:        # a run for each wave of a slice: its channels of every head's O, its MLP branches, its channels of all the branches' sums
            part = lambda w, n: slice(w * n // deep['TW'], (w + 1) * n // deep['TW'])
            d['S_TAIL'] = add(np.concatenate([m.ravel() for w in range(deep['TW']) for m in (
                *(tiles(o, 32, c)[:, part(w, c // 16)] for o in e['wo']), *(tiles(o, c, 32) for o in e['w1'][part(w, c // 8)]),
                *(tiles(o, 32, c)[:, part(w, c // 16)] for o in e['w2']))]))
        d['S_BO'], d['S_B2'] = (add(source[e[key]:e[key] + c]) for key in ('bo', 'b2'))
        d['S_B1'] = add(np.concatenate([source[o:o + 32] for o in e['b1']]))
        if e['kind'] == 'enc':
            d['S_MERGE'], d['S_MERGE_B'] = add(tiles(e['merge_w'], 4 * c, e['merge_n']).transpose(1, 0, 2, 3)), add(source[e['merge_b']:e['merge_b'] + e['merge_n']])
        if e['kind'] == 'dec':
            waves = deep['EW'] if deep else 1
            d['S_EXPAND'] = add(tiles(e['expand_w'], e['X'], 4 * c).reshape(-1, 4, waves, c // 16 // waves, 16, 16).transpose(1, 2, 0, 3, 4, 5))
            d['S_EXPAND_B'] = add(source[e['expand_b']:e['expand_b'] + 4 * c])
        offsets[name] = [f'-D{key}={value}u' for key, value in d.items()] + (['-DK_QK16=1'] if low else []) + [f'-D{k}={v}' for k, v in (deep or {}).items()]
    return stream.file(list(index).index(name) for name in names), offsets


# Preset K with every rounding that NVIDIA's kernels have (d3d12/*_x64.hlsl, RDNA 4 on AMD's D3D12 driver).
# Waves a window of 8x8 tokens; 0: two or three dispatches of several groups a window (layer_k_x64_tail.hlsl), for the layers
# whose few windows do not fill the GPU
EXACT_WAVES = {'enc0': 1, 'enc1': 1, 'enc2': 2, 'enc3': 0, 'enc4': 0, 'dec5': 0, 'dec4': 0, 'dec3': 0, 'dec2': 4, 'dec1': 1, 'dec0': 1}
# and there, by the layer's channels, the waves that share the channels and the MLP's branches of a slice of the window out, and
# those of a quarter of the patch expansion
EXACT_TAIL_WAVES = {96: 6, 128: 4, 160: 10}
EXACT_EXPAND_WAVES = 2
# the layers whose channels lie in their natural order
EXACT_NATURAL = ('enc4', 'dec5', 'dec4')
# Of the head's ten values for each of a token's four parts, the eight that layer_k_x64.hlsl computes, in two tiles
EXACT_HEAD = np.array([10 * part + value for values in ((0, 1, 9, 3), (4, 5, 6, 7)) for part in range(4) for value in values])


def exact_stream(index, weights):
    """weights_x64_d3d12.bin, and the defines each layer's layer_k_x64.hlsl is compiled with. Every 16x16 tile lies in one
    piece, [n][k], and the tiles in the order of their use. A product's sixteen terms are added in a fixed order, which decides
    the sum's last bits: channels, and the tokens of a quarter of the window, lie in layer_k_x64.hlsli's order (SLOT)."""
    source, stream, flags, names = np.frombuffer(weights, dtype='<u2'), WeightStream(), {}, list(index)
    slots = np.array([(i & 1) | (i & 12) >> 1 | (i & 2) << 2 for i in range(16)])
    def order(n, name):
        return np.arange(n) if name in EXACT_NATURAL else (16 * np.arange(n // 16)[:, None] + slots).ravel()
    for name, e in index.items():
        c, waves, d = e['C'], EXACT_WAVES[name], {}
        def tiles(offset, k, n, columns=None):          # K x N -> [K / 16][N / 16][n][k]
            m = source[offset:offset + k * n].reshape(k, n)[order(k, name)][:, order(n, name) if columns is None else columns]
            return m.reshape(k // 16, 16, -1, 16).transpose(0, 2, 3, 1)
        def vector(offset, n, columns=None):
            return source[offset:offset + n][order(n, name) if columns is None else columns]
        def run(*tensors):
            return stream.add(np.concatenate([t.ravel() for t in tensors]))
        # by channel tile: into the 32 values of a head or of an MLP branch, and out of them; [queries][keys] of a table by quarters
        into = lambda o: tiles(o, c, 32)
        out_of = lambda o: tiles(o, 32, c).transpose(1, 0, 2, 3)
        table = lambda o: source[o:o + 4096].reshape(64, 64)[order(64, name)][:, order(64, name)].reshape(4, 16, 4, 16).transpose(0, 2, 1, 3)
        merge = []
        if 'merge_w' in e:              # (its channels in the order of the layer that reads them)
            after = order(e['merge_n'], names[names.index(name) + 1])
            merge = [tiles(e['merge_w'], 4 * c, e['merge_n'], after)]
            d['S_MERGE_B'] = stream.add(vector(e['merge_b'], e['merge_n'], after))
        if 'expand_w' in e:             # by quarters of the merged token, and then by their waves' channels
            parts = 1 if waves else EXACT_EXPAND_WAVES
            d['S_EXPAND'] = stream.add(tiles(e['expand_w'], e['X'], 4 * c).reshape(e['X'] // 16, 4, parts, c // 16 // parts, 16, 16).transpose(1, 2, 0, 3, 4, 5))
            d['S_EXPAND_B'] = stream.add(vector(e['expand_b'], 4 * c))
        if waves == 0:
            # the heads' projections; then a run for each wave of a slice, with its part of the channels and of the branches; the
            # merge by pairs of tiles
            d['S_MAIN'] = run(*map(into, e['qkv']))
            count = EXACT_TAIL_WAVES[c]
            share, branches, tail = c // 16 // count, c // 8 // count, []
            for w in range(count):
                part = slice(w * share, (w + 1) * share)
                tail += [tiles(o, 32, c)[:, part] for o in e['wo']] + [into(o) for o in e['w1'][w * branches:(w + 1) * branches]]
                tail += [tiles(o, 32, c)[:, part] for o in e['w2']]
            d['S_TAIL'] = run(*tail)
            if merge:
                d['S_MERGE'] = stream.add(merge[0].reshape(4 * c // 16, -1, 2, 16, 16).transpose(1, 0, 2, 3, 4))
        else:
            main = []
            for h in range(e['H']):     # (a constant attention has no queries and keys)
                main += [into(o) for o in e['qkv'][3 * h + (2 if e['posattn'] else 0):3 * h + 3]]
                main += ([table(e['table'][h])] if waves == 1 else []) + [out_of(e['wo'][h])]
            for a, b in zip(e['w1'], e['w2']):
                main += [into(a), out_of(b)]
            if waves == 1:
                main += merge
            elif merge:
                d['S_MERGE'] = run(*merge)
            if 'head_w' in e:
                main.append(tiles(e['head_w'], c, 48, EXACT_HEAD))
                d['S_HEAD_B'] = stream.add(vector(e['head_b'], 48, EXACT_HEAD))
            d['S_MAIN'] = run(*main)
        if waves != 1:
            d['S_TABLE'] = run(*map(table, e['table']))
        for key in ('g1', 'bo', 'g2', 'b2'):
            d['S_' + key.upper()] = stream.add(vector(e[key], c))
        d['S_B1'] = run(*(vector(o, 32) for o in e['b1']))
        if 'embed_w' in e:
            d['S_EMBED'], d['S_EMBED_B'] = stream.add(tiles(e['embed_w'], 16, c)), stream.add(vector(e['embed_b'], c))
        flags[name] = [f'-D{key}={value}u' for key, value in d.items()] + [f'-DNATURAL={int(name in EXACT_NATURAL)}']
        flags[name] += ([f'-DWAVES={waves}'] if waves else []) + (['-DIN_NATURAL=1'] if name == 'dec3' else [])
    return stream.file(range(len(index))), flags


def exact_parts(e):
    """a layer's dispatches where EXACT_WAVES is 0: (source, defines, groups a window)"""
    return (([('layer_k_x64_tail.hlsl', ['-DPART=2', f'-DEW={EXACT_EXPAND_WAVES}'], 4)] if 'expand_w' in e else []) +
            [('layer_k_x64.hlsl', ['-DSPLIT=1'], e['H']), ('layer_k_x64_tail.hlsl', ['-DPART=0', f"-DTW={EXACT_TAIL_WAVES[e['C']]}"], 4)] +
            ([('layer_k_x64_tail.hlsl', ['-DPART=1'], e['merge_n'] // 32)] if 'merge_w' in e else []))


def exact_layers(index, flags, ldr=False):
    """preset K's exact network (d3d12/layer_k_x64*.hlsl): (file, source, defines)"""
    stages = []
    for name, e in index.items():
        layer = defines(e, flags[name])
        parts = [('layer_k_x64.hlsl', [], 1)] if EXACT_WAVES[name] else exact_parts(e)
        for n, (source, part, _) in enumerate(parts):
            stem = f'{name}_x64' + ('' if EXACT_WAVES[name] else f'_s{n}')      # (_chain: without barriers to its neighbours, flow.hlsli)
            stages += [(stem, source, layer + part), (stem + '_chain', source, layer + part + ['-DK_CHAIN=1'])]
        if name == 'enc0':
            stages += [(f'input_k{INPUT_ROWS[rows]}_{stem}_chain', source, layer + ['-DK_CHAIN=1', '-DFRONT=1', f'-DROW={rows}'] + (['-DLDR=1'] if ldr else []))
                       for rows in FRONT_ROWS]
    return stages


def compile_exact_layers(output, model, dxc, ldr=False):
    """RDNA 4 on AMD's D3D12 driver: preset K's network for 64-lane waves with every rounding that NVIDIA's kernels have,
    from MODEL, (index, weights) with the gains apart. With input_k64.hlsl and output_k64.hlsl it gives the same pictures as
    theirs (d3d12/windows-k-tuning.md). It stays beside the other network: runtime_d3d12.cpp takes it wherever the fast one
    is not asked for. MODEL None: the package has none."""
    for old in [*output.glob('*_x64*.dxil'), *output.glob('*_x64_split.bin'), output / 'weights_x64_d3d12.bin']:
        old.unlink(missing_ok=True)         # (an earlier build's in the same folder: the runtime would take them)
    if model is None:
        return
    index, weights = model
    stream, flags = exact_stream(index, weights)
    (output / 'weights_x64_d3d12.bin').write_bytes(stream)
    for name, e in index.items():
        if not EXACT_WAVES[name]:
            groups = [z for _, _, z in exact_parts(e)]
            (output / f'{name}_x64_split.bin').write_bytes(struct.pack('<6I', *groups, *[0] * (6 - len(groups))))
    for stem, source, layer in exact_layers(index, flags, ldr):
        shader_pool.run([dxc, '-nologo', '-T', 'cs_6_6', '-E', 'd4r_entry', '-HV', '2021', '-enable-16bit-types', '-O2',
                         '-I', str(HERE), '-I', str(HERE / 'd3d12'), *layer, str(HERE / 'd3d12' / source), '-Fo', str(output / (stem + '.dxil'))])


# Texels a row of input_k64.hlsl's shared memory, which limits the waves in flight (1280x720 -> 2560x1440: 52 us with 20, 75 with
# 36): the runtime takes the least that a frame's upscaling ratio needs, input_k.dxil has them for all
INPUT_ROWS = {36: '', 24: '_r24', 20: '_r20'}
# and those of the input stage inside the network's first layer (d3d12/front_k64.hlsli), which takes its place wherever the layers run
# without barriers: a strip of eight rows of pixels at a time needs little of that memory
FRONT_ROWS = (36, 24)


def gfx12_layout(arch):
    """Whether the transposed (layer_k_t.hlsl) and phase-split (layer_k_t_split.hlsl) layer kernels are built: both read
    the WMMA registers in RDNA 4's (gfx12) lane layout, which RDNA 3 (gfx11) does not share (issue #75: on an RX 7900
    XTX they filled the frame with coloured speckles). ARCH is the GPU target the package is built on ('' unknown: built;
    runtime_d3d12.cpp then keeps such a package's DXIL network off any GPU other than RDNA 4)."""
    return not arch or arch.startswith('gfx12')


def build_dxil(index, output, ldr, target='windows', arch='', exact=None):
    """Package K's native D3D12 kernels alongside Vulkan's SPIR-V. Windows
    D3D12 keeps native half on the network and input stages (with 4-half shared
    padding where LDS fits and wave64 input), uses f32 Gaussian reconstruction
    for AMD game-profile stability, and applies exact software RNE16 rounding
    in output_k. These backend choices do not change Vulkan's kernels or
    canonical weights.

    Both targets filter every subpixel as Vulkan does. The centre Gaussian
    estimate the 'windows' target used to share between the four subpixels of
    an output pixel (D4R_GAUSSIAN_CENTER, still in output_k.comp) misplaces
    detail near the render pixel pitch (harness blinds; 17-19 dB against the
    ZLUDA reference on reset frames, 48-51 dB without it) and loses 9-14 dB on
    HDR highlights; exact filtering costs 615 against 588 us a frame at 720p
    (RX 9070 XT, 2026-10-23).
    target 'windows' is AMD's D3D12 driver. target 'vkd3d' (vkd3d-proton with
    patches/vkd3d-proton, on RADV) builds output_k as Shader Model 6.9,
    whose DXIL keeps f16 vector arithmetic that
    RADV packs (output_k 2577 -> 2178 instructions, 95 -> 71 VGPRs, with
    patch 0007's fused precise mad), adds AGS element-wise accumulator sums
    (dxil-spirv translates no register arithmetic on matrices; patch 0006
    covers the rest) and runs dec0 with one token tile per wave (329 -> 307
    us at 4K, bit-identical). RX 9070 XT, 250 W, five interleaved trials,
    2026-10-23: 2880 us at 4K and 1552 us at 1440p, against Vulkan's 2867 and
    1528 us. The input now uses four threads per token in wave64, compiled as
    SM6.6 (DXC fails on the SM6.9 version of that schedule); reconstruction
    uses wave shuffles for its highlight quad on RADV. RDNA4 measurements and
    the pending RDNA3 qualification are recorded in linux-k-stage-tuning.md."""
    if target not in ('windows', 'vkd3d'):
        raise ValueError('D3D12 target must be windows or vkd3d')
    if os.environ.get('K_I8_QKV', '0') == '1' or os.environ.get('K_I8_WO', '0') == '1' or os.environ.get('K_I8_MLP', '0') == '1' or os.environ.get('K_I8_QK', '0') == '1':
        raise ValueError('K_I8_QKV/K_I8_WO/K_I8_MLP/K_I8_QK int8 packing is Vulkan dot2 only; DXIL/D3D12 packaging is not supported')
    vkd3d = target == 'vkd3d'
    k_exact = os.environ.get('K_EXACT') == '1'
    fast_approx = os.environ.get('D4R_K_FAST_APPROX') == '1'
    explicit_wvo = os.environ.get('D4R_K_WVO_SCALED')
    wvo_scaled = explicit_wvo == '1'
    if (fast_approx or wvo_scaled) and k_exact:
        raise ValueError('D4R_K_FAST_APPROX=1 / D4R_K_WVO_SCALED=1 cannot be combined with K_EXACT=1')
    # Windows default uses D4R_NATIVE_HALF=1 on input_k/layer.comp and AGS scalar RNE16 on output_k.
    # K_EXACT=1 switches input_k and layer.comp to hardware AGS scalar RNE16 as well (and f32 WMMA
    # accumulation unless K_EXACT_F16_ACC=1), matching NVIDIA CUDA rounding more closely.
    rounding = ['-DD4R_RNE16_EXTERNAL=1', '-DD4R_RNE16_AGS_SCALAR=1'] if (k_exact and not vkd3d) else ['-DD4R_NATIVE_HALF=1']
    output_rounding = ['-DD4R_NATIVE_HALF=1'] if vkd3d else ['-DD4R_RNE16_EXTERNAL=1', '-DD4R_RNE16_AGS_SCALAR=1']
    acc_f16 = 0 if (k_exact and os.environ.get('K_EXACT_F16_ACC') != '1') else 1
    ldr_define = (['-DLDR=1'] if ldr else []) + rounding
    out_ldr_define = (['-DLDR=1'] if ldr else []) + output_rounding
    stage_profile = 'cs_6_9' if vkd3d else 'cs_6_6'
    # AMD's Cyberpunk application profile changes native half accumulation.
    # Keep Gaussian sums in f32 on Windows and round only the filter result;
    # vkd3d/RADV keeps its existing native-half implementation.
    # Ghost of Tsushima's half exponents too (black speckles in game only): the whole filter in f32 (D4R_FILTER_F32).
    reconstruction = [] if vkd3d else ['-DD4R_FILTER_ACCUM_F32=1', '-DD4R_FILTER_F32=1']
    # d3d12_k_layout.bin records which layout the layers were built for (gfx12: RDNA 4 only; portable: any WMMA GPU),
    # as the transposed dec0's compact head (D4RCBV09) ties output_k to it as well: runtime_d3d12.cpp keeps a gfx12
    # package's DXIL network off other GPUs.
    gfx12 = not vkd3d and gfx12_layout(arch)
    transposed = gfx12 and os.environ.get('K_TRANSPOSED', '1') != '0'
    # Transposed W^T x X^T layer kernel for gfx1200/D3D12: keeps Q, S, P, O, M, H, GA in registers
    # without intermediate LDS round-trips for the layers where reduced LDS increases CU occupancy.
    use_r16g16 = not vkd3d and not fast_approx
    # The portable (RDNA3) layers' dec0 writes the same compact head (layer.comp D4R_COMPACT_HEAD). RX 7700 XT, 26.10.1,
    # harness, DXIL network, 2026-12-16: 2.055 -> 2.009 ms at 1706x960 -> 2560x1440, 3.875 -> 3.805 at 1080p -> 4K;
    # the same frames. External networks keep the 40-value head through the _h40 output stages.
    use_compact_head = not vkd3d and not k_exact and not fast_approx and os.environ.get('K_COMPACT_HEAD', '1') != '0'
    use_wmma_split = not vkd3d and gfx12 and not k_exact and os.environ.get('K_WMMA_SPLIT', '1') != '0'
    transposed_schedule = {}
    # The full-width layers with folded matrices and packed arithmetic (layer_k_t.hlsl K_LEAN), the ones between with their
    # weights in the order of use (layer_k_stream.hlsl). K_LEAN=0 / K_STREAM=0: layer_k_t.hlsl as it was
    lean = transposed and use_compact_head and not wvo_scaled and folds(index) and os.environ.get('K_LEAN', '1') != '0'
    stream = STREAM_LAYERS if lean and os.environ.get('K_STREAM', '1') != '0' and all(index[n].get('fold_gains', True) for n in STREAM_LAYERS) else ()
    # the three with the fewest windows in several dispatches too (layer_k_deep.hlsl)
    deep = tuple(DEEP_LAYERS) if stream and use_wmma_split and all(index[n].get('fold_gains', True) for n in DEEP_LAYERS) else ()
    streamed, stream_offsets = stream_weights(index, (output / 'weights.bin').read_bytes(), stream + deep) if stream else (b'', {})
    if transposed:
        wvo_flag = ['-DK_WVO_SCALED=1'] if wvo_scaled else []
        transposed_schedule = {
            'enc0': (2, 2, ['-DTPW=2', '-DK_CLEAN_K1=1', '-DK_NATIVE_F32_HADD=1'] + wvo_flag),
            'enc1': (4, 4, []),
            'enc2': (2, 2, ['-DK_DIRECT_LOAD=1']),
            'enc3': (2, 2, ['-DK_DIRECT_LOAD=1']),
            'dec3': (2, 2, ['-DSLO_PAD=0', '-DS4_PAD=0']),
            'dec2': (2, 2, []),
            'dec1': (4, 4, []),
        }
        if not k_exact:
            dec0_flags = (['-DK_CLEAN_K1=1', '-DK_NATIVE_F32_HADD=1'] +
                          (['-DD4R_COMPACT_HEAD=1'] if use_compact_head else []) + wvo_flag)
            transposed_schedule['dec0'] = (2, 2, dec0_flags)
        if lean:
            for name in ('enc0', 'dec0'):
                transposed_schedule[name][2].extend(['-DK_WVO_SCALED=1', '-DK_LEAN=1'])
    # Multi-WG WMMA phase-split schedule for CU-starved deep layers on gfx1200 (100% inf dB bit-exact).
    # Maps layer -> (CH_PER_WG, N_PER_WG, extra_dxc_flags). Monolithic fallback .dxil is still emitted.
    wmma_split_schedule = {
        'enc4': (2, 1, []),
        'dec5': (1, 1, []),
        'dec4': (2, 1, ['-Gis']),
    } if use_wmma_split else {}
    # RDNA 3 (the portable layers on AMD's driver). Times: RX 7700 XT, 32.0.32031, 1280x720 -> 2560x1440; the products, their
    # order and every rounding stay, and so does every frame.
    # - The layers with many windows pass their weight tiles through one queue that asks for a tile 4 to 8 products before
    #   its use, across matrices, heads and MLP chunks (layer.comp AHEAD).
    portable = not vkd3d and not gfx12 and not k_exact
    ahead, ahead_deep = ['-DAHEAD=1', '-DQUEUE_H=8'], ['-DAHEAD=1', '-DQUEUE_H=6', '-DQUEUE_M=8', '-DTABLE_AHEAD=0']
    portable_extra = {'dec0': ['-DAHEAD=1', '-DQUEUE_H=4'], **{name: ahead for name in ('enc1', 'enc2', 'dec2', 'dec1')},
                      **{name: ahead_deep for name in ('enc3', 'dec3')}} if portable else {}
    # - The three layers with the fewest windows run as two or three dispatches of many thread groups a window
    #   (d3d12/layer_k_groups.hlsl; <layer>_s<n>.dxil, <layer>_split.bin: the groups per window of each). A thread group
    #   stays on one compute unit, so one group a window left most of the GPU idle: enc4 0.056 -> 0.030 ms, dec5 0.143 ->
    #   0.022, dec4 0.056 -> 0.033. The one-dispatch layers are still built: the runtime falls back to them when the
    #   driver refuses a split shader, and with D4R_K_NO_SPLIT=1.
    portable_groups = ('enc4', 'dec5', 'dec4') if portable and os.environ.get('K_GROUPS', '1') != '0' else ()
    dxc = hlsl_build.dxc_path() if transposed_schedule or not vkd3d else None
    layer_builds = []
    for name, e in index.items():
        layer_ov = os.environ.get('K_DEFS_' + name.upper(), '').split()
        for old in (output / f'{name}_split.bin', *output.glob(f'{name}_s[0-5]*.dxil')):       # of an earlier build for another target
            old.unlink(missing_ok=True)
        if name in transposed_schedule:
            pk, pn, kt_extra = transposed_schedule[name]
            source, level = 'layer_k_stream.hlsl' if name in stream else 'layer_k_t.hlsl', '-O3'
            extra = (['-DD4R_WAVE_SIZE=32'] + rounding + [f'-DD4R_ACCUMULATE_F16={acc_f16}',
                     f'-DPREFETCH_K={pk}', f'-DPREFETCH_N={pn}'] + kt_extra +
                     (['-DD4R_DEC0_TOKOUT=1'] if name == 'dec0' else []) + stream_offsets.get(name, []) + layer_ov)
            wide64 = wide_layer(name, stream_offsets.get(name, [])) if lean and (name in stream or name == 'dec0') else None
            if wide64:      # (-O2: DXC's unrolling takes up to half a minute at -O3, and the driver makes the same code of both)
                source, level, extra = wide64, '-O2', stream_offsets.get(name, []) + layer_ov
            shader_pool.run([dxc, '-nologo', '-T', 'cs_6_6', '-E', 'd4r_entry', '-HV', '2021', '-enable-16bit-types', level,
                             '-I', str(HERE), '-I', str(HERE / 'd3d12'), *defines(e, extra),
                             str(HERE / 'd3d12' / source), '-Fo', str(output / (name + '.dxil'))])
            # the same layer without barriers to its neighbours (d3d12/flow.hlsli); K_CHAIN=0: none
            (output / (name + '_chain.dxil')).unlink(missing_ok=True)
            if os.environ.get('K_CHAIN', '1') != '0':
                shader_pool.run([dxc, '-nologo', '-T', 'cs_6_6', '-E', 'd4r_entry', '-HV', '2021', '-enable-16bit-types', level,
                                 '-I', str(HERE), '-I', str(HERE / 'd3d12'), *defines(e, extra + ['-DK_CHAIN=1']),
                                 str(HERE / 'd3d12' / source), '-Fo', str(output / (name + '_chain.dxil'))])
            continue
        tpw = 2 if vkd3d and e['C'] == 32 and e['kind'] != 'dec0' else 1
        if e['C'] == 128:
            pad_defs = ['-DPADX=0', '-DPAD4=0']
        elif vkd3d:
            pad_defs = []
        else:
            pad_defs = ['-DPADX=4', '-DPAD4=4']
        extra = ['-DCOLUMN_MAJOR_ENC0=0', f'-DTPW={tpw}'] + pad_defs + ([] if vkd3d else ['-DPADT=4'])
        extra += ['-DD4R_LAYER_CBV=1', '-DD4R_WEIGHT_TILES_COLMAJOR=1']
        extra += rounding + [f'-DD4R_ACCUMULATE_F16={acc_f16}',
                             f'-DPREFETCH_K={e["C"] // 16}', f'-DPREFETCH_N={e["C"] // 16}']
        extra += ['-DD4R_DEC0_TOKOUT=1'] if name == 'dec0' and not vkd3d else []
        extra += ['-DD4R_COMPACT_HEAD=1'] if name == 'dec0' and use_compact_head else []
        extra += ['-DD4R_TOKEN_RAW_U4=1', '-DD4R_LLPC_LOADS=1'] if not vkd3d else []
        extra += ['-DD4R_AGS_ELEMENTWISE_ADD=1'] if vkd3d else []
        extra += portable_extra.get(name, [])
        extra += layer_ov
        layer_builds.append((output / (name + '.dxil'), defines(e, extra)))
        if name in deep:
            parts = deep_parts(name, e)
            (output / f'{name}_split.bin').write_bytes(struct.pack('<6I', *(z for _, z in parts), *[0] * (6 - len(parts))))
            for n, (phase, _) in enumerate(parts):
                flags = ['-DD4R_WAVE_SIZE=32'] + rounding + [f'-DD4R_ACCUMULATE_F16={acc_f16}', f'-DPHASE={phase}'] + stream_offsets[name] + layer_ov
                # (_chain: without barriers, as above)
                for suffix, chain in (('', []), ('_chain', ['-DK_CHAIN=1']))[:1 if os.environ.get('K_CHAIN', '1') == '0' else 2]:
                    shader_pool.run([dxc, '-nologo', '-T', 'cs_6_6', '-E', 'd4r_entry', '-HV', '2021', '-enable-16bit-types', '-O3',
                                     '-I', str(HERE), '-I', str(HERE / 'd3d12'), *defines(e, flags + chain),
                                     str(HERE / 'd3d12' / 'layer_k_deep.hlsl'), '-Fo', str(output / f'{name}_s{n}{suffix}.dxil')])
        elif name in wmma_split_schedule:
            chpw, npw, sp_flags = wmma_split_schedule[name]
            C, NH, kind = e['C'], e['H'], e['kind']
            z = [4, NH, (C // 16) // npw, (C // 8) // chpw, (C // 16) // npw,
                 (e.get('merge_n', 0) // 32) if kind == 'enc' else 0]
            (output / f'{name}_split.bin').write_bytes(struct.pack('<6I', *z))
            for p, gz in enumerate(z):
                if gz == 0:
                    continue
                sp_extra = (['-DD4R_WAVE_SIZE=32'] + rounding + [f'-DD4R_ACCUMULATE_F16={acc_f16}',
                            f'-DK_SPLIT_PHASE={p}', f'-DCH_PER_WG={chpw}', f'-DN_PER_WG={npw}'] + layer_ov)
                shader_pool.run([dxc, '-nologo', '-T', 'cs_6_6', '-E', 'd4r_entry', '-HV', '2021', '-enable-16bit-types', '-O3',
                                 *sp_flags, '-I', str(HERE), '-I', str(HERE / 'd3d12'), *defines(e, sp_extra),
                                 str(HERE / 'd3d12' / 'layer_k_t_split.hlsl'), '-Fo', str(output / f'{name}_s{p}.dxil')])
        if name in portable_groups:
            # (K_GROUPS_PHASE, groups per window): patch expand, attention per head, projection and MLP per token tile, merge
            phases = ([(2, 4)] if e['kind'] == 'dec' else []) + [(0, e['H']), (1, 4)] + ([(3, 2)] if e['kind'] == 'enc' else [])
            (output / f'{name}_split.bin').write_bytes(struct.pack('<6I', *([z for _, z in phases] + [0] * (6 - len(phases)))))
            for n, (phase, _) in enumerate(phases):
                # -Gis: layer.comp's sums keep their order because gelu's precise reaches them through shared memory;
                # only phase 1 has a gelu here
                shader_pool.run([dxc, '-nologo', '-T', 'cs_6_6', '-E', 'd4r_entry', '-HV', '2021', '-enable-16bit-types', '-O3',
                                 *([] if phase == 1 else ['-Gis']), '-I', str(HERE), '-I', str(HERE / 'd3d12'),
                                 *defines(e, ['-DD4R_WAVE_SIZE=32', f'-DK_GROUPS_PHASE={phase}', '-DMERGE_GROUPS=2', f'-DD4R_ACCUMULATE_F16={acc_f16}',
                                              '-DD4R_WEIGHT_TILES_COLMAJOR=1'] + rounding + layer_ov),
                                 str(HERE / 'd3d12' / 'layer_k_groups.hlsl'), '-Fo', str(output / f'{name}_s{n}.dxil')])
    for job in layer_builds:
        shader_pool.submit(hlsl_build.build, HERE / 'layer.comp', *job, wave=32, unroll=True)
    for name in ('weights_stream_d3d12.bin', 'warm_k.dxil', 'warm_k_stream.dxil'):
        (output / name).unlink(missing_ok=True)
    if stream:
        (output / 'weights_stream_d3d12.bin').write_bytes(streamed)
        for name, flag in (('warm_k', 0), ('warm_k_stream', 1)):
            shader_pool.run([dxc, '-nologo', '-T', 'cs_6_6', '-E', 'd4r_entry', '-HV', '2021', '-O3', f'-DK_WEIGHTS_UAV={flag}',
                             str(HERE / 'd3d12' / 'warm_k.hlsl'), '-Fo', str(output / (name + '.dxil'))])
    out_approx = ['-DK_AMD_HIRES_BILINEAR=1'] if fast_approx else []
    hires_def = ['-DD4R_HIRES_R16G16=1'] if use_r16g16 else []
    win_out_base = ['-DD4R_NO_TOKOUT=1', '-DD4R_OUT_SWZ_W=32', '-DD4R_OUT_SWZ_REV=0',
                    '-DK_OUT_FLAT1D=1', '-DK_OUT_ROW4_FETCH=1', '-DK_OUT_FAST_LIN=1']
    win_out_opt = (win_out_base + (['-DD4R_COMPACT_HEAD=1'] if use_compact_head else []) +
                   (['-DK_OUT_2X1=1'] if (use_r16g16 and use_compact_head and os.environ.get('K_OUT_2X1', '1') != '0') else []))
    # The colour history as three images, as the Vulkan stages' (compile_k.py's HIST_PLANAR below): the D3D12 runtime
    # follows its own marker, d3d12_history_planes.bin (a package's history_planes.bin predates the D3D12 stages' planes)
    hist = ['-DHIST_PLANAR=1'] if os.environ.get('K_HIST_PLANAR', '1') != '0' else []
    if hist:
        (output / 'd3d12_history_planes.bin').write_bytes(b'D4RH0001')
    else:
        (output / 'd3d12_history_planes.bin').unlink(missing_ok=True)
    # RDNA 4: the two stages for 64-lane waves with NVIDIA's roundings (d3d12/input_k64.hlsl, output_k64.hlsl), beside the
    # network's compact head, and its exposure to the last bit (exposure_k_exact.hlsl). runtime_d3d12.cpp knows them by the
    # input_k_r*.dxil. K_STAGES_64=0: input_k.comp, output_k.comp and exposure_k2.hlsl, as for the other GPUs
    wide = lean and bool(hist) and use_r16g16 and os.environ.get('K_STAGES_64', '1') != '0'
    for old in (*output.glob('input_k_*.dxil'), *output.glob('output_k*_chain.dxil')): old.unlink()
    if wide:
        stages = [(f'input_k{suffix}', 'input_k64.hlsl', [f'-DROW={rows}']) for rows, suffix in INPUT_ROWS.items()]
        # (not beside an enc0 with defines of its own)
        if os.environ.get('K_CHAIN', '1') != '0' and not os.environ.get('K_DEFS_ENC0'):
            stages += [(f'input_k{INPUT_ROWS[rows]}_enc0_chain', 'layer_k_front.hlsl', [f'-DROW={rows}']) for rows in FRONT_ROWS]
        for blend, suffix in (([], ''),) + (((['-DLIN_BLEND=0.5'], '_lin50'), (['-DLIN_BLEND=1.0'], '_lin100')) if not ldr else ()):
            for store, flags in (('', []), ('_rgb10', ['-DOUTPUT_RGB10=1'])):
                stages.append((f'output_k{store}{suffix}', 'output_k64.hlsl', flags + blend))
                # (_chain: without a barrier behind the network, as its layers)
                if os.environ.get('K_CHAIN', '1') != '0':
                    stages.append((f'output_k{store}{suffix}_chain', 'output_k64.hlsl', flags + blend + ['-DK_CHAIN=1']))
        for stem, source, flags in stages:
            shader_pool.run([dxc, '-nologo', '-T', 'cs_6_6', '-E', 'd4r_entry', '-HV', '2021', '-enable-16bit-types',
                             '-O2' if source == 'layer_k_front.hlsl' else '-O3',        # (as for WIDE_LAYERS)
                             '-I', str(HERE), '-I', str(HERE / 'd3d12'), *flags, *(['-DLDR=1'] if ldr else []),
                             str(HERE / 'd3d12' / source), '-Fo', str(output / (stem + '.dxil'))])
    else:
        shader_pool.submit(hlsl_build.build, HERE / 'input_k.comp', output / 'input_k.dxil',
                           hist + ldr_define + ['-DD4R_INPUT_SUBBLOCK=1'] + (['-DK_IN_ROLL_3X3=1'] if not vkd3d else []) +
                           os.environ.get('K_DEFS_INPUT_K', '').split(), wave=64, profile='cs_6_6')
    compile_exact_layers(output, exact if wide else None, dxc, ldr)

    def output_stages(opt, tag=''):
        # Four lanes share each token's input feature reduction. On RADV and
        # RDNA4 Windows D3D12, wave64 SM6.6 cuts input-stage latency cleanly.
        base = hist + out_ldr_define + reconstruction + out_approx + hires_def + (opt if not vkd3d else ['-DD4R_OUTPUT_WAVE_BRIGHT=1'])
        base += ['-DD4R_OUTPUT_UNROLL=1'] if portable else []
        shader_pool.submit(hlsl_build.build, HERE / 'output_k.comp', output / f'output_k{tag}.dxil',
                           base + os.environ.get('K_DEFS_OUTPUT_K', '').split(), wave=64, profile=stage_profile)
        shader_pool.submit(hlsl_build.build, HERE / 'output_k.comp', output / f'output_k_rgb10{tag}.dxil', ['-DOUTPUT_RGB10=1'] + base,
                           wave=64, profile=stage_profile)
        # [DLSS] LinearLighting (half = 0.5, full = 1.0): HDR only; LDR models keep reference output_k to avoid
        # Reinhard-inverse clipping/distortion on display-referred inputs.
        if not k_exact and not ldr:
            for blend, suffix in (('0.5', '_lin50'), ('1.0', '_lin100')):
                shader_pool.submit(hlsl_build.build, HERE / 'output_k.comp', output / f'output_k{suffix}{tag}.dxil',
                                   [f'-DLIN_BLEND={blend}'] + base, wave=64, profile=stage_profile)
                shader_pool.submit(hlsl_build.build, HERE / 'output_k.comp', output / f'output_k_rgb10{suffix}{tag}.dxil',
                                   ['-DOUTPUT_RGB10=1', f'-DLIN_BLEND={blend}'] + base, wave=64, profile=stage_profile)
    if not wide:
        output_stages(win_out_opt)
    # The compact head is the DXIL dec0's: an external network (d3dhip, d3daco: the HIP layers) writes all 40 values,
    # which these read (runtime_d3d12.cpp takes them for an engine with an external network)
    win_out_h40 = [d for d in win_out_base if d != '-DD4R_NO_TOKOUT=1']
    if not vkd3d:
        output_stages(win_out_h40, '_h40')
    for stage in '01':
        shader_pool.submit(hlsl_build.build, HERE / 'exposure_k.comp', output / f'exposure_k{stage}.dxil', ['-DPASS=' + stage, '-DD4R_NATIVE_HALF=1'],
                           wave=64 if vkd3d else 32)
    if not vkd3d:
        shader_pool.run([dxc, '-nologo', '-T', 'cs_6_6', '-E', 'd4r_entry', '-HV', '2021', '-enable-16bit-types', '-O3',
                         '-I', str(HERE), '-I', str(HERE / 'd3d12'), '-DD4R_WAVE_SIZE=32', '-DD4R_NATIVE_HALF=1',
                         str(HERE / 'd3d12' / ('exposure_k_exact.hlsl' if wide else 'exposure_k2.hlsl')), '-Fo', str(output / 'exposure_k2.dxil')])
    if not vkd3d:
        (output / 'd3d12_k_layout.bin').write_bytes(b'D4RKLY01' + (b'gfx12\0\0\0' if gfx12 else b'portable'))
    # d3d12_k_relu.bin: portable layers whose enc0 is right on RDNA3 (coopmat_ags.hlsli d4rReluAcc). Portable packages from
    # before 2026-12-22 have no such file; the runtime keeps their DXIL network off RDNA3 where the HIP layers can run.
    if vkd3d or gfx12:
        (output / 'd3d12_k_relu.bin').unlink(missing_ok=True)
    else:
        (output / 'd3d12_k_relu.bin').write_bytes(b'D4RKRL01')
    marker = output / 'd3d12_layer_cbv.bin'
    packed_weights = output / 'weights_d3d12.bin'
    source = (output / 'weights.bin').read_bytes()
    packed_weights.write_bytes(b'D4RWTB01' + (fold_ends(index, source, gelu=0.5) if lean else
                                              d3d12_weight_tiles(index, source, llpc=not vkd3d, wvo_scaled=wvo_scaled and transposed)))
    # (12: input_k64.hlsl tells output_k64.hlsl the texels of the motion, a dispatch of a fast layer can begin at any window, and output_k64.hlsl
    # reads the reconstruction tables as k_frame.h's kPreparedTables makes them)
    marker.write_bytes(b'D4RCBV02' if vkd3d else b'D4RCBV12' if wide else b'D4RCBV09' if use_compact_head else b'D4RCBV08' if use_r16g16 else b'D4RCBV07')
# layer_dot2_split.comp: the deep layers as up to seven dispatches over many small workgroups (the runtime takes
# <layer>_dot2_s<k>.spv and <layer>_dot2_split.bin, each phase's z group count, 0 for none). For the same build
# defines it follows layer_dot2.comp's arithmetic and sum order; the RDNA2 K dot2 package as a whole is not
# bit-identical to the cooperative-matrix route (the dot2 input/output stages use D4R_K_DOT2_STAGE relaxed paths, and
# the int8 defines are approximate). Narrow column blocks win (latency-bound), narrower still for the layers with the
# fewest windows. RDNA2 proxy (7700 XT with AMD_CU_MASK=0x3F, 720p -> 1080p): enc3 .147 -> .089, enc4 .130 -> .060,
# dec5 .149 -> .052, dec4 .120 -> .059, dec3 .132 -> .088 ms. The C = 64 layers stay whole: enc2 split .139 against
# .127 whole with layer_dot2.comp's SWZ (five windows per CU), dec2 and dec1 are slower split, and enc1's
# position-only attention has no split. K_DOT2_SPLIT=0 builds none.
SPLIT_NARROW = {'QS': 2, 'NN2': 8, 'NN4': 4, 'NN5': 8, 'NN6': 4, 'NN7': 4}
SPLIT_TUNED = {'QS': 2, 'NN2': 16, 'NN4': 8, 'NN5': 32, 'NN6': 4, 'NN7': 4}
SPLIT_ENC3 = {'QS': 2, 'NN2': 32, 'NN4': 8, 'NN5': 32, 'NN6': 8, 'NN7': 8}
SPLIT_DEC3 = {'QS': 2, 'NN2': 32, 'NN4': 8, 'NN5': 32, 'NN6': 8}
# enc3/dec3 have retuned split phases (marker dot2_split_adaptive.bin). The runtime runs them split only where the
# geometry has enough windows (worst-case windows >= 36: not 720p, yes 1080p/4K) and whole elsewhere.
DOT2_SPLIT = {'enc3': SPLIT_ENC3, 'enc4': SPLIT_TUNED, 'dec5': SPLIT_NARROW, 'dec4': SPLIT_TUNED, 'dec3': SPLIT_DEC3}
# layer_dot2.comp defines per layer, before K_DOT2_DEFS. enc0, dec1 and dec0 use SWZ=1 (unpadded, piece-swizzled
# shared rows; dec1's is explicit so out0 is declared readable for the decoder's parked x0). It is a shared-memory
# layout change, not an arithmetic one: RX 6600 XT 32 CU, 640x360 -> 1280x720, dec1 SWZ=1 (SEQATT=1, 5 waves/SIMD
# instead of 4) measured 24-32 us/frame faster than SWZ=0 and matched the four synthetic frames before the RDNA2
# relaxed stage changes; the old 6-CU proxy measured the swizzled build .005 ms slower.
DOT2_DEFS = {'dec1': ['-DSWZ=1'], 'enc0': ['-DSWZ=1'], 'dec0': ['-DSWZ=1']}


def split_groups(e, t):
    """The seven phases' z group counts (layer_dot2_split.comp's header), 0 for a phase the layer does not have."""
    c, h, x, k = e['C'], e['H'], e['X'], e['kind']
    return [c // 16 if k == 'dec' else 0, 3 * h * 32 // t['NN2'], h * t['QS'], c // t['NN4'], 4 * c // t['NN5'],
            c // t['NN6'], -(-x // t['NN7']) if k == 'enc' else 0]


# Fused Q,K,V + attention phase (PHASE 8): one dispatch per (window, head) replaces phases 2 and 3. Measured on
# RX 6600 XT at 1080p output: enc3/enc4/dec4/dec3 win, dec5 (96 groups of 8 outputs, 4 windows) loses, so dec5 stays
# on the split phases. K_DOT2_FUSE_QA=0 disables it.
FUSE_QA = frozenset({'enc3', 'enc4', 'dec4', 'dec3'})
# Fused phases 4+5+6 (PHASE 9, int8 WO + int8 MLP only): one multi-wave WG per (window, token half), LDS staging.
# K_DOT2_FUSE_MLP=0 rebuilds the original three phases; dec5 stays split (only 4 windows, underfills SIMDs).
FUSE_MLP = frozenset({'enc3', 'enc4', 'dec4', 'dec3'})
FUSE_MLP_NW = {'enc3': 6, 'dec3': 6, 'enc4': 16, 'dec4': 16}


def compile_split(output, name, e, extra, i8_mlp=False, fuse_qa=False, fuse_mlp=False):
    t = dict(DOT2_SPLIT[name])
    if i8_mlp:
        t['NN5'] = 32
    z = split_groups(e, t)
    fuse = fuse_qa and name in FUSE_QA
    if fuse:
        z[1], z[2] = e['H'], 0   # phase 2 slot runs the fused QKV+attention kernel, phase 3 is empty
    fmlp = fuse_mlp and i8_mlp and name in FUSE_MLP
    if fmlp:
        z[3], z[4], z[5] = 2, 0, 0   # phase 4 slot = fused MLP, one WG per token half; phases 5/6 empty
    tuning = [f'-D{key}={value}' for key, value in t.items()]
    # Weight offsets in the phase-4/6 loops are arithmetic progressions (per head / per MLP chunk): pass base and
    # stride so the loops do not reload p.o and wait on scalar memory each iteration (same values, no arithmetic change).
    offs = []
    if len(e.get('wo', [])) > 1:
        offs += [f"-DK_WO_BASE={e['wo'][0] // 2}", f"-DK_WO_STEP={(e['wo'][1] - e['wo'][0]) // 2}"]
    if len(e.get('w2', [])) > 1:
        offs += [f"-DK_W2_BASE={e['w2'][0] // 2}", f"-DK_W2_STEP={(e['w2'][1] - e['w2'][0]) // 2}"]
    for phase, groups in enumerate(z, 1):
        if groups:
            ph = '-DPHASE=8' if fuse and phase == 2 else ('-DPHASE=9' if fmlp and phase == 4 else f'-DPHASE={phase}')
            extra_f = [f'-DMLP_NW={FUSE_MLP_NW[name]}'] if fmlp and phase == 4 else []
            shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3',
                             *defines(e, [*extra, ph, *extra_f, *tuning, *offs]),
                             str(HERE / 'layer_dot2_split.comp'), '-o', str(output / f'{name}_dot2_s{phase}.spv')])
    (output / f'{name}_dot2_split.bin').write_bytes(struct.pack('<7I', *z))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model_prefix', type=Path)
    p.add_argument('lut', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--ldr', action='store_true', help='display-referred NGX LDR input and reconstruction')
    p.add_argument('--exact', type=Path, metavar='MODEL_PREFIX', help='the same weights from extract_k.py --unfold-gains: with '
                   "them the D3D12 shaders for RDNA 4 also come with every rounding of NVIDIA's kernels")
    p.add_argument('--hip', type=Path, metavar='KERNEL_DIR', help='also package the network for the native HIP layers: '
                   'hipnet.bin (the eleven layers and their weight allocations as NGX uploads them) and '
                   'hip/dltss_pwin_*_layer.hsaco from KERNEL_DIR (kernels/build.sh output)')
    p.add_argument('--capture', type=Path, metavar='CAPTURE_DIR', help='with --hip: the dump directory holding one '
                   'captured frame of the eleven dltss_pwin_*_layer launches (D4R_CUDA_REPLAY_DUMP_DIR)')
    p.add_argument('--dxil', choices=('auto', 'yes', 'no'), default='auto', help='also build the D3D12 backend DXIL '
                   '(hlsl_build.py, needs dxc): auto builds it on Windows when dxc is found')
    p.add_argument('--d3d12-target', choices=('windows', 'vkd3d'), default='windows', help='the D3D12 implementation '
                   'the DXIL is built for: AMD\'s Windows driver, or vkd3d-proton with patches/vkd3d-proton '
                   '(exact per-subpixel reconstruction, SM6.6 input / SM6.9 reconstruction; see build_dxil)')
    p.add_argument('--gpu-arch', default=os.environ.get('D4R_GPU_ARCH', ''), metavar='GFX',
                   help='the GPU target the package is for (gfx1100, gfx1201; default D4R_GPU_ARCH): a target other than '
                   'gfx12* builds the layers that run on any WMMA GPU instead of the RDNA 4 ones (transposed, phase-split)')
    p.add_argument('--hip-accuracy', type=Path, metavar='KERNEL_DIR', help='with --hip: also package the accuracy '
                   'layers as hip-accuracy/ and the accuracy reconstruction shaders '
                   '(selected with [Kernels] PreferAccuracy)')
    p.add_argument('--rdna2', action='store_true', help='build the v_dot2 network and its output stages for RDNA2 '
                   '(docs/rdna2-speedups.md): folded matrices, int8 layers (K_RDNA2_INT8=0: without them) and rdna2.txt for the '
                   'runtime. The package then runs on the v_dot2 network only')
    a = p.parse_args()
    dxil = a.dxil == 'yes'
    if a.dxil == 'auto' and os.name == 'nt':
        try:
            hlsl_build.dxc_path()
            dxil = True
        except FileNotFoundError:
            print('note: dxc not found; the package has no D3D12 shaders', file=sys.stderr)
    if a.hip and a.capture is None:
        p.error('--hip needs --capture (the weights come from a captured frame)')
    if a.hip_accuracy and not a.hip:
        p.error('--hip-accuracy needs --hip')
    i8_qkv = os.environ.get('K_I8_QKV', '0') == '1'
    i8_wo = os.environ.get('K_I8_WO', '0') == '1'
    i8_mlp = os.environ.get('K_I8_MLP', '0') == '1'
    i8_mlp_w1g = int(os.environ.get('K_I8_MLP_W1G', '0'))
    i8_qk = os.environ.get('K_I8_QK', '0') == '1'
    f16_layers = ()
    if a.rdna2:
        if a.hip or dxil:
            p.error('--rdna2 packages the Vulkan v_dot2 network alone (no --hip, no D3D12 shaders)')
        if i8_qkv or i8_wo or i8_mlp or i8_qk or os.environ.get('K_DOT2_RELAXED', '0') == '1':
            p.error('--rdna2 chooses its own arithmetic: unset K_I8_* and K_DOT2_RELAXED')
        i8_qkv = i8_wo = i8_mlp = os.environ.get('K_RDNA2_INT8', '1') != '0'
        i8_mlp_w1g = 0
        f16_layers = RDNA2_F16_LAYERS if i8_mlp else ()
    if i8_mlp and not (i8_qkv and i8_wo):
        raise ValueError('K_I8_MLP=1 requires K_I8_QKV=1 and K_I8_WO=1 (the int8 MLP prototype builds on int8 QKV/WO)')
    if i8_qk and not (i8_qkv and i8_wo):
        raise ValueError('K_I8_QK=1 requires K_I8_QKV=1 and K_I8_WO=1 (the int8 QK prototype builds on int8 QKV/WO)')
    i8_extra = (['-DD4R_K_I8_QKV=1'] if i8_qkv else []) + (['-DD4R_K_I8_WO=1'] if i8_wo else [])
    if i8_mlp:
        i8_extra += ['-DD4R_K_I8_MLP=1', f'-DD4R_K_I8_MLP_W1G={i8_mlp_w1g}']
    if i8_qk:
        i8_extra += ['-DD4R_K_I8_QK=1']
    def load(prefix):
        weights = Path(str(prefix) + '.bin')
        index = json.loads(Path(str(prefix) + '.json').read_text())
        validate(index, weights.stat().st_size)
        return index, weights
    index, weights = load(a.model_prefix)
    exact = None
    if a.exact:
        exact_index, exact_weights = load(a.exact)
        if any(e.get('fold_gains', True) for e in exact_index.values()):
            p.error('--exact needs a model that extract_k.py wrote with --unfold-gains')
        exact = exact_index, exact_weights.read_bytes()
    # All sixteen tables (prepare_k.py's lut.bin; NGX picks one by upscaling ratio) or, from older captures,
    # the single table of the captured ratio, which the engine then uses for every ratio.
    if a.lut.stat().st_size not in (32768, 16 * 32768):
        raise ValueError('the K reconstruction tables must be one or sixteen tables of 2048 sixteen-byte entries')
    if a.lut.stat().st_size == 32768:
        print('warning: one reconstruction table only; output at other upscaling ratios will not match NGX', file=sys.stderr)
    a.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(weights, a.output / 'weights.bin')
    if a.rdna2:
        fold_rdna2_weights(a.output / 'weights.bin', index)
        (a.output / 'rdna2.txt').write_text('D4RRDNA2\noverlap\nlight-barriers\n', newline='\n')
    else:
        (a.output / 'rdna2.txt').unlink(missing_ok=True)
    if i8_qkv or i8_wo or i8_mlp:
        pack_i8_weights(a.output / 'weights.bin', index, i8_qkv, i8_wo, i8_mlp, i8_mlp_w1g,
                        fast=a.rdna2, f16_layers=f16_layers)
    else:
        (a.output / 'int8_qkvwo.bin').unlink(missing_ok=True)
    shutil.copyfile(a.lut, a.output / 'lut.bin')
    # Only offsets; dimensions and window shifts belong to the Engine, not the Model.
    class ZeroShape:
        def i32x2(self, offset):
            return (0, 0)
    offsets = b''.join(params(ZeroShape(), e)[0][16:] for e in index.values())
    (a.output / 'offsets.bin').write_bytes(MAGIC + struct.pack('<II', 11, weights.stat().st_size) + offsets)
    for name, e in index.items():
        shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *defines(e, os.environ.get('K_DEFS_' + name.upper(), '').split()),   # per layer, e.g. K_DEFS_DEC0=-DTPW=2
                         str(HERE / 'layer.comp'), '-o', str(a.output / (name + '.spv'))])
        # the same layer without cooperative matrices (RDNA2: v_dot2_f32_f16); the runtime interleaves the weights.
        # The deep layers (C >= 96) have few windows: up to eight waves per window instead of one per head
        # (Steam Deck, 1920x1080 output: enc3 485 -> 435, enc4 306 -> 259, dec5 182 -> 94, dec4 257 -> 215,
        # dec3 436 -> 383 us). K_DOT2_DEFS / K_DOT2_DEFS_<LAYER> add or override defines.
        if e.get('fold_gains', True):
            nw = [f"-DNW={min(2 * e['H'], 8)}"] if e['C'] >= 96 else []
            # patch merge: the most merged tokens per lane (reuse of each weight load) that keeps 60% of the lanes busy
            # (Steam Deck, 640x360 -> 1280x720: enc2 392 -> 369, enc3 352 -> 340, enc4 278 -> 270 us)
            if e['kind'] in ('enc', 'enc0'):
                waves, pairs = (min(2 * e['H'], 8) if e['C'] >= 96 else e['H']), e['X'] // 2
                def busy(mmt):
                    step = 32 * waves * mmt // 16
                    return pairs / (-(-pairs // step) * step)
                nw.append(f"-DMMT={max(m for m in (2, 4, 8, 16) if waves * m % 16 == 0 and busy(m) >= 0.6)}")
            i8 = i8_extra if name not in f16_layers else []
            if a.rdna2:
                nw += constant_offsets(e) + (['-DD4R_K_I8_FAST=1'] if i8 else [])
                nw += ['-DD4R_K_FOLD_WO=1'] if name in RDNA2_F16_LAYERS else []
                nw += ['-DD4R_K_FOLD_HEAD=1'] if name == 'dec0' else []
            extra = os.environ.get('K_DOT2_DEFS', '').split() + os.environ.get('K_DOT2_DEFS_' + name.upper(), '').split()
            given = {d.split('=')[0] for d in extra}
            nw = [d for d in nw + DOT2_DEFS.get(name, []) if d.split('=')[0] not in given]
            shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *defines(e, nw + extra + i8),
                             str(HERE / 'layer_dot2.comp'), '-o', str(a.output / (name + '_dot2.spv'))])
            # AMD's Windows driver (LLPC) rejects SPV_VALVE_mixed_float_dot_product (capability 6912): the same layer
            # with the f16 pair products as two f32 FMAs (runtime.cpp loads it on that driver only)
            shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *defines(e, nw + extra + ['-DD4R_PORTABLE_DOT2=1'] + i8),
                             str(HERE / 'layer_dot2.comp'), '-o', str(a.output / (name + '_dot2_llpc.spv'))])
            if name in DOT2_SPLIT and os.environ.get('K_DOT2_SPLIT', '1') != '0':
                compile_split(a.output, name, e, nw + extra + i8, i8_mlp=i8_mlp,
                              fuse_qa=i8_qkv and i8_wo and os.environ.get('K_DOT2_FUSE_QA', '1') != '0',
                              fuse_mlp=os.environ.get('K_DOT2_FUSE_MLP', '1') != '0')
    # enc3/dec3 split-phase tuning marker (runtime.cpp: geometry-adaptive schedule; absent on older packages)
    adaptive = os.environ.get('K_DOT2_SPLIT', '1') != '0' and 'enc3' in DOT2_SPLIT and 'dec3' in DOT2_SPLIT
    if adaptive:
        (a.output / 'dot2_split_adaptive.bin').write_bytes(b'D4RSPL01')
    else:
        (a.output / 'dot2_split_adaptive.bin').unlink(missing_ok=True)
    # Split phase 7 (the encoders' patch merge) processes two adjacent windows per workgroup: runtime.cpp halves its
    # x dispatch only for packages with this marker, so older phase-7 shaders keep the full-grid dispatch.
    if adaptive:
        (a.output / 'dot2_split_pairmerge.bin').write_bytes(b'D4RSP02\0')
    else:
        (a.output / 'dot2_split_pairmerge.bin').unlink(missing_ok=True)

    # The colour history as three images (Y and Co; Cg; alpha) instead of one RGBA16F image: the input stage takes no
    # alpha and is bound by the memory it reads (RX 7700 XT, 2560x1440: whole frame 28 us faster; the same frames).
    # The runtime follows the marker. K_HIST_PLANAR=0 builds the single image, which the replay tool's readback wants.
    HIST = ['-DHIST_PLANAR=1'] if os.environ.get('K_HIST_PLANAR', '1') != '0' else []
    # --rdna2: the output stages read the sixteen-value head, share its pass and take the leaner filters (output_k.comp)
    OUT = ['-DD4R_K_HEAD16=1', '-DK_OUT_HEAD_SHARED=1', '-DD4R_K_OUT_LEAN=1'] if a.rdna2 else []
    if HIST:
        (a.output / 'history_planes.bin').write_bytes(b'D4RH0001')
    else:
        (a.output / 'history_planes.bin').unlink(missing_ok=True)
    for name in ('input_k', 'output_k'):
        shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *HIST, *(['-DLDR=1'] if a.ldr else []),
                         *(OUT if name == 'output_k' else []), str(HERE / (name + '.comp')), '-o', str(a.output / (name + '.spv'))])
    # final stores straight into the game's packed output textures (output_store.glsl); RGBA16F is output_k.spv
    # (output_k_rgb10.spv keeps its name; the newer stores are output_k_store_*.spv, so a stale output_k_rgba8.spv
    # left in a model folder by older experimental builds is never picked up)
    # The last three have no accuracy build: the accuracy stages keep the CUDA backend's half store and blit
    for define, store in (('OUTPUT_RGB10', 'rgb10'), ('OUTPUT_RGBA8', 'store_rgba8'), ('OUTPUT_R11G11B10', 'store_r11g11b10'),
                          ('OUTPUT_RGBA32F', 'store_rgba32f'), ('OUTPUT_BGRA8', 'store_bgra8'), ('OUTPUT_E5B9G9R9', 'store_e5b9g9r9')):
        shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *HIST, f'-D{define}=1',
                         *(['-DLDR=1'] if a.ldr else []), *OUT, str(HERE / 'output_k.comp'),
                         '-o', str(a.output / f'output_k_{store}.spv')])
    # [DLSS] LinearLighting: the fast HDR stages with half and all of the blend in linear light (output_k.comp LIN_BLEND)
    if not a.ldr:
        for blend, suffix in (('0.5', '_lin50'), ('1.0', '_lin100')):
            for define, store in ((None, 'output_k'), ('OUTPUT_RGB10', 'output_k_rgb10'), ('OUTPUT_RGBA8', 'output_k_store_rgba8'),
                                  ('OUTPUT_R11G11B10', 'output_k_store_r11g11b10'), ('OUTPUT_RGBA32F', 'output_k_store_rgba32f'),
                                  ('OUTPUT_BGRA8', 'output_k_store_bgra8'), ('OUTPUT_E5B9G9R9', 'output_k_store_e5b9g9r9')):
                shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *HIST, f'-DLIN_BLEND={blend}',
                                 *([f'-D{define}=1'] if define else []), *(['-DLDR=1'] if a.ldr else []), *OUT, str(HERE / 'output_k.comp'),
                                 '-o', str(a.output / f'{store}{suffix}.spv')])
    # RDNA2 (dot2) stage set: the history/head/input-tile optimisations are compiled only into the *_dot2.spv stages
    # the runtime takes for the dot2 network. The architecture-independent stages above keep the upstream code for
    # the cooperative-matrix network (RDNA3/RDNA4). The dot2 output/input stages are intentionally relaxed relative
    # to upstream (four-tap bilinear history fetch, crPassRow without tap clamps, shared head pass, motion-tiled input
    # path); they are not bit-identical to the cooperative-matrix stages, so they are opt-in (K_DOT2_RELAXED=1). Without
    # them the runtime takes the upstream stages for the dot2 network as well (runtime.cpp: *_dot2.spv when present).
    K_DOT2 = ['-DD4R_K_DOT2_STAGE=1']
    dot2_stages = os.environ.get('K_DOT2_RELAXED', '0') == '1'
    for name in (('input_k', 'output_k') if dot2_stages else ()):
        shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *HIST, *K_DOT2, *(['-DLDR=1'] if a.ldr else []),
                         str(HERE / (name + '.comp')), '-o', str(a.output / (name + '_dot2.spv'))])
    for define, store in ((('OUTPUT_RGB10', 'rgb10'), ('OUTPUT_RGBA8', 'store_rgba8'), ('OUTPUT_R11G11B10', 'store_r11g11b10'),
                           ('OUTPUT_RGBA32F', 'store_rgba32f'), ('OUTPUT_BGRA8', 'store_bgra8'), ('OUTPUT_E5B9G9R9', 'store_e5b9g9r9'))
                          if dot2_stages else ()):
        shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *HIST, *K_DOT2, f'-D{define}=1',
                         *(['-DLDR=1'] if a.ldr else []), str(HERE / 'output_k.comp'),
                         '-o', str(a.output / f'output_k_{store}_dot2.spv')])
    if dot2_stages and not a.ldr:
        for blend, suffix in (('0.5', '_lin50'), ('1.0', '_lin100')):
            for define, store in ((None, 'output_k'), ('OUTPUT_RGB10', 'output_k_rgb10'), ('OUTPUT_RGBA8', 'output_k_store_rgba8'),
                                  ('OUTPUT_R11G11B10', 'output_k_store_r11g11b10'), ('OUTPUT_RGBA32F', 'output_k_store_rgba32f'),
                                  ('OUTPUT_BGRA8', 'output_k_store_bgra8'), ('OUTPUT_E5B9G9R9', 'output_k_store_e5b9g9r9')):
                shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *HIST, *K_DOT2, f'-DLIN_BLEND={blend}',
                                 *([f'-D{define}=1'] if define else []), *(['-DLDR=1'] if a.ldr else []), str(HERE / 'output_k.comp'),
                                 '-o', str(a.output / f'{store}{suffix}_dot2.spv')])
    if a.hip_accuracy:
        for define, store in ((None, ''), ('OUTPUT_RGB10', '_rgb10'), ('OUTPUT_RGBA8', '_store_rgba8'),
                              ('OUTPUT_R11G11B10', '_store_r11g11b10')):
            shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *HIST, '-DD4R_ACCURACY=1',
                             *([f'-D{define}=1'] if define else []), *(['-DLDR=1'] if a.ldr else []),
                             str(HERE / 'output_k.comp'), '-o', str(a.output / f'output_k{store}_accuracy.spv')])
        shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', '-DD4R_ACCURACY=1', '-DPASS=1',
                         str(HERE / 'exposure_k.comp'), '-o', str(a.output / 'exposure_k1_accuracy.spv')])
    for stage in '01':
        shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', '-DPASS=' + stage, str(HERE / 'exposure_k.comp'),
                         '-o', str(a.output / f'exposure_k{stage}.spv')])
    # Shader revision marker. Packages without it double-added the motion origin (the adapter uses copies for
    # their nonzero rectangles); revision 1 shaders ignore the frame flags, so they cannot take regular depth.
    # Revision 2 reads the frame flags; revision 3 also reads the display-motion flag and the game's exposure
    # texture (exposure flag 4).
    (a.output / 'direct_origins.bin').write_bytes(b'D4RO0003')
    if dxil:
        build_dxil(index, a.output, a.ldr, a.d3d12_target, a.gpu_arch, exact)
        # AMD's Windows Vulkan driver (LLPC) loads a row-major cooperative-matrix B operand one 16-bit element at a
        # time: the network layers again with column-major loads of every weight matrix's transposed 16x16 tiles
        # (weights_llpc.bin, the same logical operands) and stride-0 bias tiles (layer.comp D4R_LLPC_LOADS).
        # runtime.cpp takes these on that driver only, with the same output.
        (a.output / 'weights_llpc.bin').write_bytes(b'D4RWTL01' + d3d12_weight_tiles(index, (a.output / 'weights.bin').read_bytes(), llpc=True))
        for name, e in index.items():
            shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3',
                             *defines(e, os.environ.get('K_DEFS_' + name.upper(), '').split() +
                                      ['-DD4R_WEIGHT_TILES_COLMAJOR=1', '-DD4R_LLPC_LOADS=1']),
                             str(HERE / 'layer.comp'), '-o', str(a.output / (name + '_llpc.spv'))])
    # (not from weights packed for the v_dot2 network: --rdna2 and K_I8_*)
    if os.name != 'nt' and not (a.rdna2 or i8_qkv or i8_wo or i8_mlp) and all(e.get('fold_gains', True) for e in index.values()):
        # RDNA4 on RADV (runtime.cpp MatrixRdna4): the layers for a 64-lane wave, their weights and the stages around them
        (a.output / 'weights_w64.bin').write_bytes(b'D4RW6402' + fold_ends(index, (a.output / 'weights.bin').read_bytes()))
        for name, e in index.items():
            if name in WAVE64_LAYERS:
                subprocess.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *defines(e, []),
                                str(HERE / 'layer_k64.comp'), '-o', str(a.output / (name + '_w64.spv'))], check=True)
            else:
                wave64_split(a.output, name, e)
        wave64_stages(a.output, a.ldr, bool(HIST))
    shader_pool.wait()
    if a.hip:
        package_hip(a.output, a.hip, a.capture, a.hip_accuracy)
        packed_stages(a.output, a.ldr, HIST)
        shader_pool.wait()
    files = sorted(a.output.glob('*.bin')) + sorted(a.output.glob('*.spv')) + sorted(a.output.glob('*.dxil'))
    if a.hip:
        files += sorted(a.output.glob('hip/*.hsaco'))
    accuracy_files = sorted(a.output.glob('hip-accuracy/*.hsaco')) if a.hip_accuracy else []
    manifest = {'format': 'd4r-k', 'version': MANIFEST_VERSION, 'layers': list(index),
                'variant': 'ldr' if a.ldr else 'hdr',
                'numerics': 'folded-gains' if all(e.get('fold_gains', True) for e in index.values()) else 'explicit-f16-gains',
                'sha256': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    if dxil:
        manifest['d3d12_target'] = a.d3d12_target
        manifest['d3d12_input_schedule'] = 'four-threads-per-token'
        manifest['d3d12_input_wave_size'] = 64
        manifest['d3d12_input_shader_model'] = '6.6'
        manifest['d3d12_highlight_quad'] = 'wave-shuffle' if a.d3d12_target == 'vkd3d' else 'shared-memory'
        manifest['d3d12_reconstruction'] = 'exact'
        manifest['d3d12_gaussian_accumulation'] = ('native-f16' if a.d3d12_target == 'vkd3d'
                                                 else 'f32-sums-f16-result')
        manifest['d3d12_weight_layout'] = 'tile16-column-major'
    if accuracy_files:  # the same names as hip/: keyed by their path
        manifest['sha256'].update({f'hip-accuracy/{f.name}': hashlib.sha256(f.read_bytes()).hexdigest() for f in accuracy_files})
    (a.output / 'model.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Compiled native preset K model in {a.output}' + (f' with native HIP kernels from {a.hip}' if a.hip else ''))


if __name__ == '__main__':
    main()
