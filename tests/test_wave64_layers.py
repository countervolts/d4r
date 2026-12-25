"""The layers for a 64-lane wave (RDNA4 on RADV): which recipes build them, their manifest lines and weights."""
import json
import os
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

from platform_support import bash

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'engine'
sys.path[:0] = [str(ENGINE), str(ENGINE / 'rr')]
import compile_k  # noqa: E402
import gen_rr2_enc0  # noqa: E402


def recipe(**variables):
    """compile_rr2.py's choices under these D4R_RR variables"""
    environment = {k: v for k, v in os.environ.items() if not k.startswith(('D4R_RR', 'M_'))}
    code = ('import json, os, sys; sys.path.insert(0, "engine"); import compile_rr2 as c; print(json.dumps(dict('
            'stages=sorted(c.WAVE64), bands=c.BANDS, down=c.NATIVE_DOWN, xf12=os.environ.get("D4R_RR2_XF12"), '
            'fold=c.FOLD, post=c.NATIVE_POST)))')
    return json.loads(subprocess.run([sys.executable, '-c', code], cwd=ROOT, env={**environment, **variables},
                                     capture_output=True, text=True, check=True).stdout)


class RecipeTests(unittest.TestCase):
    @unittest.skipIf(sys.platform == 'win32', 'the Windows builds have none')
    def test_default_build_has_them(self):
        r = recipe(D4R_RR_RELAXED='3')
        self.assertEqual(r['stages'], sorted('enc0 enc1 enc2 enc3 dec3_0 dec3_1 dec2_0 dec2_1 dec1_0 dec1_1 dec0_0 dec0_1'.split()))
        self.assertEqual((r['bands'], r['down'], r['xf12']), (4, True, '1'))
        self.assertEqual((r['fold'], r['post']), (True, True))
        lean = recipe(D4R_RR_RELAXED='3', D4R_RR2_LEAN='0')
        self.assertEqual((lean['stages'], lean['fold'], lean['post']), (r['stages'], False, False))
        off = recipe(D4R_RR_RELAXED='3', D4R_RR2_WAVE64='0', D4R_RR2_BANDS='0', D4R_RR2_XF12='0', D4R_RR2_NATIVE_DOWN='0')
        self.assertEqual((off['stages'], off['bands'], off['down'], off['xf12']), ([], 0, False, None))

    def test_exact_and_other_gpus_do_not(self):
        # (the exact RDNA3 build has the bands and the gather records too: compile_rr2.py LAYOUT)
        for layout, variables in ((False, dict(D4R_RR_RELAXED='0')), (True, dict(D4R_RR_GFX11='1')), (False, dict(D4R_RR_GFX10='1')),
                                  (False, dict(D4R_RR_GFX11='1', D4R_RR_G11_LAYOUT='0')),
                                  (False, dict(D4R_RR_GFX10='1', D4R_RR_GFX10_INT8='1'))):
            with self.subTest(**variables):
                if layout and sys.platform == 'win32':
                    continue
                r = recipe(**variables)
                self.assertEqual((r['stages'], r['bands'], r['down'], r['xf12']), ([], 4 if layout else 0, False, '1' if layout else None))
                self.assertEqual((r['fold'], r['post']), (False, False))


class PackagingTests(unittest.TestCase):
    def test_builder_places_the_manifest_s_wave64_files(self):
        builder = (ROOT / 'packaging/build_engine_models.sh').read_text()
        function = re.search(r'^model_files\(\) \{.*?^\}', builder, re.M | re.S).group(0)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'rr.txt').write_text('D4RR0002\nwave64 enc1 enc1_w64.spv\nwave64 enc0 enc0_w64.spv enc0_a64.spv\n'
                                              'stage enc1 enc1_m.spv 32 weights-enc1m.bin enc1.args - - - 8:0\n')
            files = subprocess.run(bash('-c', function + '\nmodel_files "$1"', '-', tmp), capture_output=True,
                                   text=True, check=True).stdout.split()
        self.assertEqual(sorted(files), ['enc0_a64.spv', 'enc0_w64.spv', 'enc1.args', 'enc1_m.spv', 'enc1_w64.spv', 'rr.txt',
                                         'weights-enc1m.bin'])

    def test_builder_clears_the_variables(self):
        builder = (ROOT / 'packaging/build_engine_models.sh').read_text()
        cleared = re.search(r'RR_COMPILER_VARS=\((.*?)\)', builder, re.S).group(1).split()
        for name in ('D4R_RR2_WAVE64', 'D4R_RR2_WAVE64_HYBRID', 'D4R_RR2_NATIVE_DOWN', 'D4R_RR_WAVE64', 'D4R_RR2_LEAN', 'D4R_RR2_FOLD',
                     'D4R_RR2_MERGED', 'D4R_RR2_NATIVE_POST'):
            self.assertIn(name, cleared)


class GeneratorTests(unittest.TestCase):
    def test_translated_code_stays_on_half_the_wave(self):
        text = ('layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;\n#define RR2_EMBED 1\n'
                'void main()\n{\n    const bool rr2_valid = gl_SubgroupID < 1u;\n}\n')
        wide = gen_rr2_enc0.on_wave64(text)
        self.assertIn('local_size_x = 64', wide)
        self.assertIn('#define RR2_WAVE64 1', wide)
        self.assertIn('rr2_valid = gl_SubgroupInvocationID < 32u && gl_SubgroupID < 1u;', wide)
        with self.assertRaises(SystemExit):
            gen_rr2_enc0.on_wave64(text.replace('32', '128'))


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
                     w2=[put(rng.uniform(-1, 1, (32, c)))], b2=put(rng.uniform(-1, 1, c)))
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
        # the head's sixteen values, folded into the MLP's second matrix and the bias
        e = index['dec0']
        w_h, b_h = (source[o:][:n * 48].reshape(n, 48).astype(float) for o, n in ((e['head_w'], 32), (e['head_b'], 1)))
        w2, b2 = (source[o:][:n * 32].reshape(n, 32).astype(float) for o, n in ((e['w2'][0], 32), (e['b2'], 1)))
        kept = [f(w_h) for q in range(4) for f in (lambda m, q=q: m[:, 10 * q], lambda m, q=q: m[:, 10 * q + 1],
                                                   lambda m, q=q: m[:, 10 * q + 3:10 * q + 8].mean(1), lambda m, q=q: m[:, 10 * q + 9])]
        head = np.stack(kept, 1)
        np.testing.assert_allclose(plain(e['head_w'], 32, 16), head, atol=1e-3)
        np.testing.assert_allclose(plain(e['w2'][0], 32, 16), w2 @ head, atol=4e-3)
        np.testing.assert_allclose(packed[e['head_b']:][:16], (compile_k.head16(b_h) + b2 @ head)[0], atol=4e-3)


class MFastSetTests(unittest.TestCase):
    """M's and L's stages in f32 for a 64-lane wave (compile_m.py compile_fast_wave64)"""
    def test_every_stage_the_runtime_asks_for(self):
        import compile_m
        layers = {'m_enc1', 'm_enc2', 'm_tube', 'm_dec2', 'm_dec1'}
        for preset_l, p in ((False, 'm'), (True, 'l')):
            stages = compile_m.fast_stages(preset_l, ['-DLDR=1'])
            expected = layers | {f'{s}0_{p}{v}' for s in ('enc', 'dec') for v in ('', '_planes')} | \
                {f'post_{p}{v}' for v in ('', '_q', '_c')} | {'down_m', 'down_m_rgb10', 'down_m_r11g11b10'}
            self.assertEqual({stem for stem, _, _ in stages}, expected)
            self.assertEqual(len(stages), len(expected))
            for stem, source, flags in stages:
                self.assertTrue((ENGINE / source).exists(), source)
                self.assertEqual('-DLDR=1' in flags, stem.startswith(('enc0_', 'post_', 'down_')), stem)

    def test_exact_builds_have_none(self):
        import compile_m
        with tempfile.TemporaryDirectory() as tmp, unittest.mock.patch.object(compile_m, 'EXACT_FP8', True), \
                unittest.mock.patch.dict(os.environ, M_EXACT='1'), unittest.mock.patch.object(compile_m.subprocess, 'run') as run:
            stale = Path(tmp) / 'down_m_w64f.spv'
            stale.write_bytes(b'')
            compile_m.compile_fast_wave64(Path(tmp), False, [])
            self.assertFalse(stale.exists())
            run.assert_not_called()

    def test_shader_constants_are_the_pack_s_offsets(self):
        import compile_m
        import m_model as mm
        from test_m import pack_layer
        for name in [*compile_m.SHADERS, 'enc0l', 'dec0l']:
            c, heads, merge, expand = mm.LAYERS[name]
            z = lambda *shape: np.zeros(shape)
            t = dict(g1=z(c), g2=z(c), bo=z(c), b2=z(c), wo=z(32 * heads, c), q=[z(c, 32)] * heads, v=[z(c, 32)] * heads,
                     bias=[z(16, 16)] * heads, w1=[z(c, 32)] * (c // 8), b1=[z(32)] * (c // 8), w2=[z(32, c)] * (c // 8))
            if merge: t.update(merge_w=z(4 * c, merge), merge_b=z(merge))
            if expand: t.update(expand_w=z(expand, 4 * c), expand_b=z(4 * c))
            if name == 'enc0l': t.update(emb_w1=z(32, 32), emb_b1=z(32), emb_w2=z(32, c), emb_b2=z(c))
            offsets = pack_layer(t, name)[0]
            compile_m.check_offsets(name, offsets)
            with self.assertRaises(ValueError):
                compile_m.check_offsets(name, [o + 16 for o in offsets])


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


class FeedbackTests(unittest.TestCase):
    """errors too small for a short picture test, which the networks' feedback adds up over a hundred frames"""
    def test_dither_gives_the_kernels_codes(self):
        # the kernels: (binary16 value + noise + 1) with the low 7 bits cut off; the f32 stages: one integer addition in
        # front of the conversion, which rounds to nearest even
        h = np.arange(0x3000, 0x3800, dtype=np.int64)[:, None]      # two binades of binary16
        n = np.arange(128, dtype=np.int64)[None, :]
        for name in ('gather64.glsl', 'rr/rr2_gather64.glsl'):
            line = next(l for l in (ENGINE / name).read_text().splitlines() if 'g_nz = ' in l)
            add, half = re.search(r'>> 9\) << 13\) \+ \((0x[0-9a-fA-F]+)u - (0x[0-9a-fA-F]+)u\)', line).groups()
            f32 = (h << 13) + (112 << 23) + (n << 13) + int(add, 16) - int(half, 16)
            code = (f32 + 0x7ffff + ((f32 >> 20) & 1)) >> 20
            self.assertTrue(np.array_equal(code, ((h + n + 1) >> 7) + (112 << 3)), name)

    def test_history_filter_keeps_the_level(self):
        # post_m64.comp leaves out the four corner taps, of weight c = h.x h.y, and scales the others by 1 / (1 - c)
        shader = (ENGINE / 'post_m64.comp').read_text()
        self.assertIn('const vec2 n = w12 * fma(corners, corners + 1.0, 1.0);', shader)
        t = np.linspace(0, 1, 101)
        h = 0.5 * (t - t * t)
        c = np.outer(h, h)
        self.assertLess(np.abs((1 - c) * (1 + c * (c + 1)) - 1).max(), 5e-6)

    def test_history_is_rounded_before_the_store(self):
        shader = (ENGINE / 'rr/rr2_post64.comp').read_text()
        stores = re.findall(r'imageStore\(HIST_OUT, \w+, (\w+)\(', shader)
        self.assertEqual(stores, ['half4', 'half4'])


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
