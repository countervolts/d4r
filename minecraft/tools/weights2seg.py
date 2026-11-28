#!/usr/bin/env python3 -I
"""Replace a script's `initdata BUF weights.bin` by `initseg BUF OFF SRC LEN` lines that point into nvngx_dlssg.dll.

The recorded weights.bin is a snapshot of the DLL's 16 MiB arena: constant weights (verbatim slices of the DLL) plus stale scratch that
the replay overwrites. Every maximal run that matches the DLL byte for byte is kept; the rest stays zero. The result needs no NVIDIA data
in the script directory (the engine reads the slices from the user's own DLL, D4R_FG_DLL).
usage: weights2seg.py SCRIPT_DIR DLL [--keep]
"""
import sys, os, re
d, dll = sys.argv[1], sys.argv[2]
keep = "--keep" in sys.argv
sp = os.path.join(d, "script.txt"); wp = os.path.join(d, "weights.bin")
w = open(wp, "rb").read(); D = open(dll, "rb").read()
B = 1024; z = bytes(B)
anchors = []
for i in range(0, len(w) - B + 1, B):
    x = w[i:i + B]
    if x == z: continue
    k = D.find(x)
    if k >= 0 and D.find(x, k + 1) < 0: anchors.append((i, k))
segs = []; seen = bytearray(len(w))
for i, k in anchors:
    if seen[i]: continue
    s = i; e = i + B; sh = k - i
    while s > 0 and w[s - 1] == D[s - 1 + sh]: s -= 1
    while e < len(w) and w[e] == D[e + sh]: e += 1
    for j in range(s, e): seen[j] = 1
    segs.append((s, s + sh, e - s))
segs.sort()
# trim runs that are only zeros at the edges (identical anyway) and merge neighbours with the same shift and no gap
m = []
for s in segs:
    if m and m[-1][0] + m[-1][2] == s[0] and m[-1][1] + m[-1][2] == s[1]: m[-1] = (m[-1][0], m[-1][1], m[-1][2] + s[2])
    else: m.append(s)
txt = open(sp).read()
mm = re.search(r"^initdata (\S+) weights\.bin$", txt, re.M)
assert mm, "no initdata line"
buf = mm.group(1)
txt = txt.replace(mm.group(0), "\n".join("initseg %s %d %d %d" % (buf, a, b, c) for a, b, c in m))
open(sp, "w").write(txt)
if not keep: os.remove(wp)
print(d, "->", len(m), "segments,", sum(c for _, _, c in m), "bytes")
