"""The layers for a 64-lane wave (RDNA4 on RADV): which recipes build them, their manifest lines and weights."""
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'engine'
sys.path.insert(0, str(ENGINE))
import compile_k  # noqa: E402


class KWeightTests(unittest.TestCase):
    def test_folded_projection_and_compact_head(self):
        rng = np.random.default_rng(7)
        at, index, blocks = 0, {}, []

        def put(w):
            nonlocal at
            blocks.append(np.asarray(w, '<f2').ravel())
            at += w.size
            return at - w.size
        kept = {}
        for name in ('enc0', 'dec0'):
            c, heads = 32, 2
            e = dict(C=c, H=heads, X=64, posattn=True, qkv=[], wo=[], w1=[put(rng.uniform(-1, 1, (c, 32)))],
                     w2=[put(rng.uniform(-1, 1, (32, c)))])
            for h in range(heads):
                e['qkv'] += [put(rng.uniform(-1, 1, (c, 32))) for _ in range(3)]
                e['wo'].append(put(rng.uniform(-1, 1, (32, c))))
            index[name] = kept[name] = e
        index['dec0'].update(head_w=put(rng.uniform(-1, 1, (32, 48))), head_b=put(rng.uniform(-1, 1, 48)))
        source = np.concatenate(blocks).astype('<f2')
        spans = lambda e: ([(o, 1024) for key in ('qkv', 'wo', 'w1', 'w2') for o in e[key]] +
                           ([(e['head_w'], 1536), (e['head_b'], 48)] if 'head_w' in e else []))
        with unittest.mock.patch.object(compile_k, 'tensor_spans', spans):
            packed = np.frombuffer(compile_k.wave64_weights(index, source.tobytes()), '<f2')
        self.assertEqual(packed.size, source.size)
        plain = lambda o, k, n: packed[o:o + k * n].reshape(k // 16, 16, n // 16, 16).transpose(0, 3, 2, 1).reshape(k, n)
        for name, e in kept.items():
            for h in range(2):
                v, o = (source[at:at + 1024].reshape(32, 32).astype(float) for at in (e['qkv'][3 * h + 2], e['wo'][h]))
                np.testing.assert_array_equal(plain(e['wo'][h], 32, 32), (v @ o).astype(np.float16))
                np.testing.assert_array_equal(plain(e['qkv'][3 * h], 32, 32), source[e['qkv'][3 * h]:][:1024].reshape(32, 32))
        e = index['dec0']
        self.assertEqual(len(set(compile_k.HEAD32)), 32)
        np.testing.assert_array_equal(plain(e['head_w'], 32, 32), source[e['head_w']:][:1536].reshape(32, 48)[:, compile_k.HEAD32])
        np.testing.assert_array_equal(packed[e['head_b']:][:32], source[e['head_b']:][:48][compile_k.HEAD32])


FLOW_CHECK = r"""
#include "k_frame.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
using std::max; using std::min;
struct ivec2 { int x, y; ivec2(int a, int b) : x(a), y(b) {} };
ivec2 operator+(ivec2 v, int s) { return {v.x + s, v.y + s}; }
ivec2 operator>>(ivec2 v, int s) { return {v.x >> s, v.y >> s}; }
struct { struct { int mode; } flow; } p;
@FLOW_RANGE@
int mirrored(int v, int n) { v = std::abs(v); return min(v, 2 * n - 2 - v); }
int main() {
    long checked = 0;
    for (uint32_t size = 256; size <= 8192; size += size < 1024 ? 4 : 20)
        for (uint32_t frame = 0; frame < 8; ++frame) {
            d4r::Shape shape = d4r::makeKShape(size, size);
            shape.layers = d4r::makeKWindows(shape, frame);
            for (bool trim : {true, false}) {
                const auto groups = d4r::kLayerGroups(shape, trim);
                for (unsigned i = 1; i < d4r::KLayers; ++i)
                    for (int axis = 0; axis < 2; ++axis) {
                        const auto& to = shape.layers[i]; const auto& from = shape.layers[i - 1];
                        const int n = axis ? to.h : to.w, shift = axis ? to.sy : to.sx, before = axis ? from.sy : from.sx;
                        const bool decoder = i > 5;
                        p.flow.mode = decoder ? 2 : 1;
                        for (int w = 0; w < int(groups[i][axis]); ++w) {
                            const int origin = 8 * w - shift;
                            const ivec2 waits = flowRange(origin, before, n);
                            // nine lanes: three windows per axis; each of them must run, or the wait runs to its limit
                            if (waits.x < 0 || waits.y - waits.x > 2 || waits.y >= int(groups[i - 1][axis])) {
                                std::printf("size %u frame %u trim %d layer %u window %d waits for %d..%d of %u\n", size, frame, trim, i, w, waits.x, waits.y, groups[i - 1][axis]);
                                return 1;
                            }
                            for (int t = 0; t < (decoder ? 4 : 8); ++t) {
                                const int token = decoder ? mirrored(origin / 2 + t, n / 2) : mirrored(origin + t, n);
                                for (int part = 0; part < (decoder ? 1 : 2); ++part) {   // a merged token: from two per axis
                                    const int window = ((decoder ? token : 2 * token + part) + before) >> 3;
                                    if (window < waits.x || window > waits.y) {
                                        std::printf("size %u frame %u layer %u window %d reads window %d, waits for %d..%d\n", size, frame, i, w, window, waits.x, waits.y);
                                        return 1;
                                    }
                                    ++checked;
                                }
                            }
                        }
                    }
            }
        }
    std::printf("%ld\n", checked);
}
"""


class KFlowTests(unittest.TestCase):
    """k_flow.glsl: K's windows wait for the previous layer's instead of a barrier"""
    @unittest.skipUnless(shutil.which('g++'), 'needs g++')
    def test_windows_wait_for_what_they_read_and_only_for_windows_that_run(self):
        shader = (ENGINE / 'k_flow.glsl').read_text()
        flow_range = re.search(r'^ivec2 flowRange\(.*?^\}', shader, re.M | re.S).group(0)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'flow.cpp'
            source.write_text(FLOW_CHECK.replace('@FLOW_RANGE@', flow_range))
            subprocess.run(['g++', '-std=c++20', '-O2', '-I', str(ENGINE), str(source), str(ENGINE / 'k_frame.cpp'),
                            '-o', f'{tmp}/flow'], check=True)
            run = subprocess.run([f'{tmp}/flow'], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertGreater(int(run.stdout), 100000)

    def test_inputs_are_not_reordered_over_the_wait(self):
        shader = (ENGINE / 'k_flow.glsl').read_text()
        for name in ('inb', 'skb', 'out0', 'out1'):
            line = next(l for l in shader.splitlines() if re.search(rf'\}} {name};', l))
            self.assertIn(' coherent buffer', line)
            self.assertNotIn('readonly', line)

    def test_split_layers(self):
        layers = {'enc4': dict(C=512, H=16, X=1024, kind='enc'), 'dec4': dict(C=512, H=16, X=1024, kind='dec')}
        built = []
        with tempfile.TemporaryDirectory() as tmp, \
                unittest.mock.patch.object(compile_k, 'defines', lambda e, extra: extra), \
                unittest.mock.patch.object(compile_k.subprocess, 'run', lambda command, **_: built.append(command)):
            for name, e in layers.items():
                self.assertNotIn(name, compile_k.WAVE64_LAYERS)
                compile_k.wave64_split(Path(tmp), name, e)
            counts = {n: struct.unpack('<7I', (Path(tmp) / f'{n}_w64_split.bin').read_bytes()) for n in layers}
        self.assertEqual(counts, {'enc4': (0, 16, 32, 64, 32, 64, 0), 'dec4': (32, 16, 32, 64, 32, 0, 0)})
        self.assertEqual(sorted(Path(c[-1]).name for c in built),
                         sorted(f'{n}_w64_s{i + 1}.spv' for n in layers for i, z in enumerate(counts[n]) if z))


if __name__ == '__main__':
    unittest.main()
