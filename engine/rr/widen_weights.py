#!/usr/bin/env python3
"""Append the RDNA3 (RR_GFX11) widened copy of a native stage's weight file and print its f16 element offset (W_WIDE).

usage: widen_weights.py WEIGHTS.bin [OUT.bin]   (default: in place)
       widen_weights.py --pos STAGE.h WEIGHTS.bin   (preset F, RDNA3: also the position copy, below)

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
values), at their own offsets; zero elsewhere. Prints the f16 element offsets of the two copies and the byte offset of
the scaled one (W_WIDE W_WPOS W_FSC).
"""
import re
import sys
from pathlib import Path

import numpy as np


def widen(image):
    b = np.frombuffer(image, np.uint8).astype(np.uint16)
    mag = b & 0x7f
    mag = mag | ((mag + 1) & 0x80)
    return ((mag << 7) | ((b & 0x80) << 8)).astype('<u2').tobytes()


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


def main():
    args = sys.argv[1:]
    header = None
    if args and args[0] == '--pos':
        header, args = args[1], args[2:]
    unscaled = bool(args) and args[0] == '--unscaled'
    if unscaled:
        args = args[1:]
    src = Path(args[0]); dst = Path(args[1]) if len(args) > 1 else src
    image = src.read_bytes()
    base = (len(image) + 511) // 512 * 512
    out = image + bytes(base - len(image)) + widen(image)
    if header is None:
        dst.write_bytes(out)
        print(base // 2)
        return
    at = (len(out) + 511) // 512 * 512
    out = out + bytes(at - len(out)) + pos_copy(image, header, unscaled)
    fsc = (len(out) + 511) // 512 * 512
    dst.write_bytes(out + bytes(fsc - len(out)) + scaled_copy(image, header))
    print(base // 2, at // 2, fsc)


if __name__ == '__main__':
    main()
