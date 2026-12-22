#!/usr/bin/env python3
"""Append the RDNA3/RDNA2 (RR_GFX11 / RR_GFX10) widened copy of a native stage's weight file and print its f16 element
offset (W_WIDE).

usage: widen_weights.py WEIGHTS.bin [OUT.bin]   (default: in place)
       widen_weights.py --pos STAGE.h [--unscaled] WEIGHTS.bin [OUT.bin]   (preset F, RDNA3: also the position copy, below)
       widen_weights.py --gfx10-header HEADER.h WEIGHTS.bin [OUT.bin]   (RDNA2: gfx10 weight layout, below)

Element W_WIDE + j of the file's f16 view is byte j of the original image as ZLUDA widens an FP8 operand on gfx11
(rr_gfx11.glsl): the magnitude at bits 7..14, the sign at bit 15, the NaN code with bit 14 set too, i.e. the binary16
of value * 2^-8. Bytes that are not FP8 (tables, binary16 data) are widened as well and never read. W_WIDE is the
original size rounded up to 512 bytes, halved.

--pos (engine/rr/rr2_m.comp RR2_WPOS): after the widened copy, at the next multiple of 512 bytes, a second widened copy
of the A and B weight tiles (the 'A' and 'B' tensors of the stage header engine/rr/rr2_pack.py writes) in which each
operand lane's 16 values are consecutive and in ZLUDA's position order (rr_gfx11.glsl: position 2q + j holds k 4q + j,
position 8 + 2q + j holds k 4q + 2 + j): an A tile row as it is, a B tile column (the tile transposed). An operand is
then two 16-byte loads straight into its registers. Then, at the next multiple of 512 bytes, the image's float32 tensors
(the 'F' entries) times 2^-16, the scale a gfx11 accumulator carries inside its products (exact: they are binary16
values), at their own offsets; zero elsewhere. The widened copy's activation table (W_ACT) loses bit 14, which only its
NaN code sets and every reader would mask off (rr2_m.comp RR2_ACT14). Prints the f16 element offsets of the two copies
and the byte offset of the scaled one (W_WIDE W_WPOS W_FSC).
--gfx10-header (RR_GFX10): the header rr2_pack.py wrote for the stage names each weight tensor and its byte range.
The A/B weight matrices (except the guide head W_WH, whose values exceed 255) are stored scaled up by 2^8 (the
binary16 of the e4m3 value * 2^8): the gfx10 K32 products then pair a weight operand (value * 2^8) with an
activation/accumulator operand widened as on gfx11 (value * 2^-8), so every product carries the true value and the
f32 accumulator needs no * 2^-16 / * 2^16 scaling. The two products whose operands both come from shared memory or
accumulators (attention scores, P V) and the guide head keep the gfx11 arithmetic with the scaled both sides
(rr_gfx11_k32.glsl K32B), and tables stay scaled like gfx11 (ACTW's bit-14 mask).
"""
import re
import sys
from pathlib import Path

import numpy as np

# unscaled binary16 bits of the seven e4m3 subnormals 1..7 (value m * 2^-9); normals are (m << 7) + 0x2000
_SUB = np.array([0x0000, 0x1800, 0x1c00, 0x1e00, 0x2000, 0x2100, 0x2200, 0x2300], '<u2')
# high (+2^8): value m * 2^-1 for subnormals; normals are (m << 7) + 0x4000
_SUB_HI = np.array([0x0000, 0x3800, 0x3c00, 0x3e00, 0x4000, 0x4100, 0x4200, 0x4300], '<u2')


def widen(image):
    b = np.frombuffer(image, np.uint8).astype(np.uint16)
    mag = b & 0x7f
    mag = mag | ((mag + 1) & 0x80)
    return ((mag << 7) | ((b & 0x80) << 8)).astype('<u2').tobytes()


def act14(copy, header):
    """the widened copy with bit 14 cleared in the activation table's 65,536 entries"""
    at = re.search(r'#define W_ACT (\d+)u', Path(header).read_text())
    if not at:
        return copy
    w = np.frombuffer(copy, '<u2').copy()
    w[int(at.group(1)):int(at.group(1)) + 65536] &= 0xbfff
    return w.tobytes()


POS = np.array([0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15])


def pos_copy(image, header, unscaled=False):
    """the widened image with every A tile row and every B tile column as 16 consecutive values in position order;
    unscaled (ultra, rr2_m.comp RR2_WU): the values times 2^8 instead of 2^-8 (saturated to binary16; only tensors
    no operand reads, such as dec0_1's translated head, come near it)"""
    w = np.frombuffer(widen(image), '<u2').copy()
    qv = lambda name: re.fullmatch(r'(WQK|WV)\d+', name) is not None   # (unscaled: the query / key and value
    # projections stay at 2^0, so their accumulators come out times 2^-8, the shared arrays' scale: rr2_m.comp RR2_QVS)
    if unscaled:
        with np.errstate(over='ignore'):
            v = w.view(np.float16).astype(np.float32) * np.float32(65536.0)
            for line in Path(header).read_text().splitlines():
                m = re.match(r'#define W_(\w+) (\d+)u\s+// ([AB]) \((\d+), (\d+)\)', line)
                if m and qv(m.group(1)):
                    off, n = int(m.group(2)), int(m.group(4)) * int(m.group(5))
                    v[off:off + n] *= np.float32(2.0 ** -8)
        w = np.clip(np.nan_to_num(v, nan=0.0), -65504.0, 65504.0).astype(np.float16).view('<u2').copy()
    side = Path(str(header) + '.f16pos.npz')
    exact = dict(np.load(side)) if side.exists() else {}   # rr2_pack.py D4R_RR2_VO: tensors whose values are not FP8
    for line in Path(header).read_text().splitlines():
        m = re.match(r'#define W_(\w+) (\d+)u\s+// ([AB]) \((\d+), (\d+)\)', line)
        if not m:
            continue
        off, kind, n = int(m.group(2)), m.group(3), int(m.group(4)) * int(m.group(5))
        assert off % 256 == 0 and n % 256 == 0, line
        if f'W_{m.group(1)}' in exact:
            from enc1_pack import a_tiles, b_tiles
            v = exact[f'W_{m.group(1)}']
            v = (a_tiles(v) if kind == 'A' else b_tiles(v)) * ((1.0 if qv(m.group(1)) else 2.0 ** 8) if unscaled else 2.0 ** -8)
            w[off:off + n] = np.clip(v, -65504.0, 65504.0).astype(np.float16).view('<u2')
        t = w[off:off + n].reshape(-1, 16, 16)
        if kind == 'B':   # [k][n] -> [n][k]
            t = t.transpose(0, 2, 1)
        w[off:off + n] = t[:, :, POS].reshape(-1)
    return w.astype('<u2').tobytes()


def scaled_copy(image, header):
    """the image's float32 tensors times 2^-16 at their offsets, zero elsewhere"""
    f = np.zeros(len(image) // 4, np.float32)
    src = np.frombuffer(image[:len(image) // 4 * 4], '<f4')
    for line in Path(header).read_text().splitlines():
        m = re.match(r'#define W_(\w+) (\d+)u\s+// F \(([\d, ]+)\)', line)
        if not m:
            continue
        off, n = int(m.group(2)), int(np.prod([int(v) for v in m.group(3).split(',') if v.strip()]))
        assert off % 4 == 0, line
        f[off // 4:off // 4 + n] = src[off // 4:off // 4 + n] * np.float32(2.0 ** -16)
    return f.astype('<f4').tobytes()
def tensors(header):
    """(name, byte offset, kind, shape) of the A/B weight tensors in rr2_pack.py's weight image"""
    out = []
    for line in Path(header).read_text().splitlines():
        m = re.match(r'#define W_(\w+) (\d+)u\s+//\s+([AB]) \(([^)]*)\)', line)
        if not m:
            continue
        dims = [int(v) for v in m.group(4).split(',') if v.strip()]
        out.append((m.group(1), int(m.group(2)), m.group(3), dims))
    return out


# LDB's ZLUDA K-pair order within a 16x16 B tile: row pairs (k) of the 8 dwords
_LDB_ROWS = [[0, 1], [4, 5], [8, 9], [12, 13], [2, 3], [6, 7], [10, 11], [14, 15]]


def widen_gfx10(image, header):
    b = np.frombuffer(image, np.uint8).astype(np.uint16)
    mag, sign = b & 0x7f, (b & 0x80) << 8
    # gfx11 scaled pattern everywhere, and the weight matrices scaled up by 2^8 more
    scaled = ((mag | ((mag + 1) & 0x80)) << 7) | sign
    normal = ((mag << 7) + 0x4000) & 0x7fff
    sub = _SUB_HI[np.minimum(mag, 7)]
    high = np.where(mag == 0x7f, 0x7f80, np.where(mag >= 8, normal, sub)) | sign
    out = scaled.copy()
    for name, off, kind, dims in tensors(header):
        if name == 'WH':   # its values include codes >= 256: kept scaled and multiplied with K32B
            continue
        n = int(np.prod(dims)) if dims else 1
        lo, hi = off, off + n
        if np.any(mag[lo:hi] >= 0x78):
            raise SystemExit(f'widen_weights: {name} has an e4m3 code >= 256, which the +2^8 weight scaling cannot hold')
        vals = high[lo:hi]
        if kind == 'B' and len(dims) == 2:
            k, nn = dims
            if k % 16 or nn % 16:
                raise SystemExit(f'widen_weights: B tensor {name} shape {dims} is not 16-tile aligned')
            # rr2_pack's b_tiles order [kt][nt][row k][col n]; reorder each 16x16 tile so lane n reads its 16
            # widened values (8 dwords in LDB's ZLUDA k-pair order) as two contiguous 16-byte loads
            t = vals.reshape(k // 16, nn // 16, 16, 16)
            rows = np.array(_LDB_ROWS)
            t = t[:, :, rows, :].transpose(0, 1, 4, 2, 3).reshape(-1)
            vals = t
        out[lo:hi] = vals
    return out.astype('<u2').tobytes()


def main():
    args = sys.argv[1:]
    header = None
    pos_header = None
    gfx10_header = None
    if args and args[0] == '--pos':
        pos_header, args = args[1], args[2:]
    if '--gfx10-header' in args:
        i = args.index('--gfx10-header')
        gfx10_header = args[i + 1]
        del args[i:i + 2]
    unscaled = bool(args) and args[0] == '--unscaled'
    if unscaled:
        args = args[1:]
    src = Path(args[0]); dst = Path(args[1]) if len(args) > 1 else src
    image = src.read_bytes()
    base = (len(image) + 511) // 512 * 512
    copy = widen_gfx10(image, gfx10_header) if gfx10_header else widen(image)
    if pos_header is not None:
        copy = act14(copy, pos_header)
    out = image + bytes(base - len(image)) + copy
    if pos_header is None:
        dst.write_bytes(out)
        print(base // 2)
        return
    at = (len(out) + 511) // 512 * 512
    out = out + bytes(at - len(out)) + pos_copy(image, pos_header, unscaled)
    fsc = (len(out) + 511) // 512 * 512
    dst.write_bytes(out + bytes(fsc - len(out)) + scaled_copy(image, pos_header))
    print(base // 2, at // 2, fsc)


if __name__ == '__main__':
    main()
