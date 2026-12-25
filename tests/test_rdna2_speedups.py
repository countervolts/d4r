"""The RDNA2 builds of K, L, M and RR F fast (docs/rdna2-speedups.md): who gets them, and what the builders write."""
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from platform_support import bash

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'engine'), str(ROOT / 'engine/rr')]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BuilderTests(unittest.TestCase):
    def test_only_rdna2_without_exact_gets_the_flag(self):
        text = (ROOT / 'packaging/build_engine_models.sh').read_text()
        rule = re.search(r'^  rdna2=\(\)\n.*\n', text, re.M)[0]
        for arch, exact, expected in (('gfx1032', 0, '--rdna2'), ('gfx1033', 0, '--rdna2'), ('gfx1032', 1, ''), ('gfx1101', 0, ''),
                                      ('gfx1201', 0, ''), ('', 0, '')):
            with self.subTest(arch=arch, exact=exact):
                out = subprocess.run(bash('-euc', f'arch="{arch}"; RR_EXACT={exact}\n{rule}printf %s "${{rdna2[*]}}"'),
                                     capture_output=True, text=True, check=True).stdout
                self.assertEqual(out, expected)
        for compiler in ('compile_k.py', 'compile_m.py'):
            self.assertRegex(text.replace('\\\n', ''), re.escape(compiler) + r'[^\n]*"\$\{rdna2\[@\]\}"')

    def test_lean_ray_reconstruction_is_the_fast_rdna2_recipe_only(self):
        text = (ROOT / 'packaging/build_engine_models.sh').read_text()
        recipes = dict(re.findall(r'^(RR_\w+_FLAGS)=\((.*?)^\)', text, re.M | re.S))
        self.assertEqual([n for n, body in recipes.items() if 'D4R_RR_G10_LEAN=1' in body], ['RR_F_GFX10_FAST_FLAGS'])
        self.assertIn(' D4R_RR_G10_LEAN ', re.search(r'^RR_COMPILER_VARS=\((.*?)^\)', text, re.M | re.S)[1])
        self.assertRegex(text, r'place rr-f-gfx10-fast [^\n]* rdna2\.txt ')

    def test_lean_refuses_grouped_scales(self):
        env = dict(os.environ, D4R_RR_GFX10='1', D4R_RR_GFX10_INT8='1', D4R_RR_G10_LEAN='1', D4R_RR_G10_INT8_GRP8='enc2')
        result = subprocess.run([sys.executable, str(ROOT / 'engine/compile_rr2.py'), '--help'], env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('D4R_RR_G10_LEAN does not combine', result.stderr)


class PresetKTests(unittest.TestCase):
    def setUp(self):
        self.compile_k = load('compile_k_rdna2', 'engine/compile_k.py')

    def layer(self, at, c, heads, head=False):
        e, step = {'C': c, 'H': heads, 'qkv': [], 'wo': [], 'w2': []}, c * 32
        for _ in range(heads):
            e['qkv'] += [at, at + step, at + 2 * step]
            e['wo'].append(at + 3 * step)
            at += 4 * step
        for _ in range(c // 8):
            e['w2'].append(at); at += step
        e['b2'] = at; at += c
        if head:
            e['head_w'], e['head_b'] = at, at + 48 * c
            at += 48 * (c + 1)
        return e, at

    def test_folded_matrices_give_the_same_products(self):
        enc0, at = self.layer(0, 32, 2)
        dec0, at = self.layer(at, 32, 2, head=True)
        rng = np.random.default_rng(1)
        w = (rng.standard_normal(at) * 0.1).astype('<f2')
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / 'weights.bin'; w.tofile(path)
            self.compile_k.fold_rdna2_weights(path, {'enc0': enc0, 'dec0': dec0})
            f = np.fromfile(path, '<f2')
        m = lambda a, off, k, n: a[off:off + k * n].reshape(k, n).astype(np.float64)
        for e in (enc0, dec0):
            for h in range(2):
                v, o = e['qkv'][3 * h + 2], e['wo'][h]
                np.testing.assert_allclose(m(f, v, 32, 32), m(w, v, 32, 32) @ m(w, o, 32, 32), atol=2e-3)
        # head(y + b2 + hidden x W2) from the folded matrices: values 0, 1, 9 and the mean of 3 .. 7 of every ten
        y, hidden = rng.standard_normal((5, 32)), rng.standard_normal((5, 32))
        off = dec0['w2'][1]
        full = (y + m(w, dec0['b2'], 1, 32) + hidden @ m(w, off, 32, 32)) @ m(w, dec0['head_w'], 32, 48) + m(w, dec0['head_b'], 1, 48)
        lean = (y @ m(f, dec0['head_w'], 32, 48) + hidden @ m(f, off, 32, 32)[:, :16] @ np.eye(16, 48) + m(f, dec0['head_b'], 1, 48))[:, :16]
        for q in range(4):
            block = full[:, 10 * q:10 * q + 10]
            want = np.stack([block[:, 0], block[:, 1], block[:, 3:8].mean(1), block[:, 9]], 1)
            np.testing.assert_allclose(lean[:, 4 * q:4 * q + 4], want, atol=2e-2)
        kept = np.ones(at, bool)     # nothing else changes
        for off, n in [(e['qkv'][3 * h + 2], 1024) for e in (enc0, dec0) for h in range(2)] + [(o, 1024) for o in dec0['w2']] + [(dec0['head_w'], 48 * 33)]:
            kept[off:off + n] = False
        np.testing.assert_array_equal(f[kept], w[kept])

    def test_it_refuses_other_arithmetic(self):
        with tempfile.TemporaryDirectory() as t:
            command = [sys.executable, str(ROOT / 'engine/compile_k.py'), f'{t}/model', f'{t}/lut.bin', f'{t}/out', '--rdna2']
            for name in ('K_DOT2_RELAXED', 'K_I8_QKV'):
                result = subprocess.run(command, env=dict(os.environ, **{name: '1'}), capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('--rdna2 chooses its own arithmetic', result.stderr)


class PresetMTests(unittest.TestCase):
    def setUp(self):
        self.compile_m = load('compile_m_rdna2', 'engine/compile_m.py')

    def test_tuning_file_and_runtime_agree(self):
        known = set(re.findall(r'word == "([a-z-]+)"', (ROOT / 'engine/runtime.cpp').read_text()))
        with tempfile.TemporaryDirectory() as t:
            a = types.SimpleNamespace(output=Path(t), rdna2=True)
            for preset in 'ML':
                self.compile_m.write_tuning(a, preset)
                words = (Path(t) / 'rdna2.txt').read_text().split()
                self.assertEqual(words[0], 'D4RRDNA2')
                at = words.index('fixed-ranges')
                self.assertLessEqual(set(words[1:at + 1]), known)
                self.assertEqual('folded-outer' in words, preset == 'L')
                self.assertEqual(len(words) - at - 1, 30)
                self.assertTrue(all(float(x) > 0 for x in words[at + 1:]))
            a.rdna2 = False      # a rebuild without it leaves no stale file
            self.compile_m.write_tuning(a, 'M')
            self.assertFalse((Path(t) / 'rdna2.txt').exists())

    @unittest.skipUnless(shutil.which('glslangValidator'), 'glslangValidator is not installed')
    def test_the_shaders_compile(self):
        with tempfile.TemporaryDirectory() as t:
            def glsl(src, out, flags=()):
                r = subprocess.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *flags, str(ROOT / 'engine' / src), '-o', f'{t}/{out}'],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout[-600:])
            flags = ['-DD4R_FP8_DOT2=1']
            self.compile_m.network_dot2(types.SimpleNamespace(rdna2=True), glsl, flags)
            for kind in (['-DKIND=3'], ['-DKIND=3', '-DLDR=1'], ['-DKIND=4']):
                glsl('layer_l_rdna2.comp', 'outer.spv', kind + flags)
            self.assertEqual(len(list(Path(t).glob('m_*_dot2.spv'))), 7)


FOLD_TEST = r"""
#include "m_shared.h"
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <sstream>
#include <string>
using namespace d4r::m_detail;
// foldTok8 on random weights: a head's queries keep their scores, and the shader's left-out blocks are zero
int main(int, char** arg) {
    std::ifstream table(arg[1]), offsets(arg[2]);
    std::map<std::string, std::vector<double>> T;
    std::string line, key; std::getline(table, line);                       // the weights' line
    unsigned layer; size_t n;
    while (table >> key >> layer >> n) { auto& v = T[key + " " + std::to_string(layer)]; v.resize(n); for (double& x : v) table >> x; }
    std::map<unsigned, std::array<uint32_t, 72>> po;                        // the shaders' offsets by channel count
    for (unsigned c; offsets >> c;) for (uint32_t& o : po[c]) offsets >> o;
    std::array<std::array<uint32_t, 74>, MLayers> layers{};
    uint32_t at8 = 0, at16 = 0; const uint32_t enc0[3] = {0, 0, 0}, dec0[2] = {8192, 256};
    at8 = 8192 + 8192; at16 = 1024;
    for (unsigned i = 0; i < MLayers; ++i) {
        layers[i][0] = at8; layers[i][1] = at16; std::copy(po[MChannels[i]].begin(), po[MChannels[i]].end(), layers[i].begin() + 2);
        at8 += 300000; at8 -= at8 % 64; at16 += 40000;
    }
    std::mt19937 g(1); std::vector<char> b8(at8), b16(at16);
    for (char& c : b8) c = char((0x20 + g() % 0x18) | (g() & 0x80));
    for (size_t i = 0; i + 1 < b16.size(); i += 2) { b16[i] = 0; b16[i + 1] = 0x3c; }      // every gain and bias 1
    const auto original = layers;
    auto wide = widenM(b8, layers, enc0, dec0, true, true, nullptr, nullptr, true);
    foldTok8(wide, b16, b8, layers, enc0, dec0, T);
    const auto code = [&](size_t i) { const uint8_t c = uint8_t(b8[i]); const unsigned m = c & 127; const double v = std::ldexp(1.0 + (m & 7) / 8.0, int(m >> 3) - 7); return c & 128 ? -v : v; };
    double worst = 0; int nonzero = 0;
    for (unsigned i = 0; i < MLayers; ++i) for (unsigned h = 0; h < MHeads[i]; ++h) {
        const unsigned C = MChannels[i]; const size_t off = original[i][0] + original[i][2 + 4 + 4 * h];
        const bool nf = i == 0 || MExpanded[i];
        const auto& in = T[nf ? "h1 " + std::to_string(i) : i <= 2 ? "merge " + std::to_string(i - 1) : "out " + std::to_string(i - 1)];
        std::vector<double> A(C * 32), B(C * 32);
        for (unsigned k = 0; k < C; ++k) for (unsigned j = 0; j < 32; ++j) {
            A[k * 32 + j] = code(off + 256 * ((k / 16) * 2 + j / 16) + (j % 16) * 16 + k % 16);
            uint32_t w; float s; std::memcpy(&w, wide.data() + 4 * (off / 2 + (k / 4) * 32 + j), 4); std::memcpy(&s, wide.data() + 4 * (off / 2 + (C / 4) * 32 + j), 4);
            const int q = int8_t(w >> (8 * (k % 4)));
            if (k / 4 < 8 && j / 4 > k / 4 && q) ++nonzero;
            B[k * 32 + j] = q * double(s) * 127.0 / in[k];
        }
        double aa = 0, bb = 0, ab = 0;                                      // the scores' matrices up to one factor
        for (unsigned a = 0; a < C; ++a) for (unsigned b = 0; b < C; ++b) {
            double x = 0, y = 0; for (unsigned j = 0; j < 32; ++j) { x += A[a * 32 + j] * A[b * 32 + j]; y += B[a * 32 + j] * B[b * 32 + j]; }
            aa += x * x; bb += y * y; ab += x * y;
        }
        worst = std::max(worst, 1 - ab / std::sqrt(aa * bb));
    }
    std::printf("%d %.6f\n", nonzero, worst);
}
"""


class PresetMInt8Tests(unittest.TestCase):
    """preset M's int8 stages (*_tok8.spv)"""
    def setUp(self):
        self.compile_m = load('compile_m_tok8', 'engine/compile_m.py')
        self.shared = (ROOT / 'engine/m_shared.h').read_text()
        self.fold = self.shared[self.shared.index('inline void foldTok8'):]
        self.table = {}
        for line in self.compile_m.TOK8_RANGES.read_text().splitlines()[1:]:
            key, layer, count, *values = line.split()
            self.table[key, int(layer)] = np.array(values, float)
            self.assertEqual(len(values), int(count))

    def record(self, call):
        calls = []
        call(lambda src, out, flags=(): calls.append((src, out, list(flags))))
        return calls

    def test_only_preset_m_gets_the_int8_stages(self):
        a = types.SimpleNamespace(rdna2=True)
        l = self.record(lambda glsl: self.compile_m.network_dot2(a, glsl, []))
        self.assertEqual({src for src, _, _ in l}, {'layer_m_rdna2.comp', 'merge_m_rdna2.comp'})
        m = self.record(lambda glsl: self.compile_m.stages_tok8(glsl, [], ['-DLDR=1']))
        self.assertTrue(all('_tok8' in out for _, out, _ in m))
        # beside them the plain stages, which AMD's Windows driver runs, as in a model built without --rdna2
        plain = self.record(lambda glsl: self.compile_m.network_dot2(a, glsl, [], True))
        self.assertEqual(plain, self.record(lambda glsl: self.compile_m.network_dot2(types.SimpleNamespace(rdna2=False), glsl, [])))
        self.assertFalse({out for _, out, _ in plain} & {out for _, out, _ in m})
        text = (ROOT / 'engine/compile_m.py').read_text()
        self.assertNotIn('tok8', text[text.index('def compile_l('):text.index('def package_rdna3(')])

    def test_an_older_runtime_refuses_the_model(self):
        with tempfile.TemporaryDirectory() as t:
            a = types.SimpleNamespace(output=Path(t), rdna2=True)
            self.compile_m.write_tuning(a, 'M', 'h1 0 1 1\n')
            words = (Path(t) / 'rdna2.txt').read_text().split()
            self.assertEqual(words, ['D4RRDNA2', 'overlap', 'light-barriers', 'tok8', str(self.compile_m.TOK8_FORMATS)])
            self.assertEqual((Path(t) / 'm_tok8_ranges.txt').read_text(), 'h1 0 1 1\n')
            (Path(t) / 'm_enc1_tok8.spv').write_bytes(b'')
            self.compile_m.write_tuning(a, 'M')         # built again without them: nothing stale stays
            self.assertEqual([p.name for p in Path(t).iterdir()], ['rdna2.txt'])
            self.assertNotIn('tok8', (Path(t) / 'rdna2.txt').read_text())
        runtime = (ROOT / 'engine/runtime.cpp').read_text()
        self.assertIn('throw std::runtime_error("unknown setting " + word', runtime)
        self.assertEqual(int(re.search(r'formats != (\d+)', runtime)[1]), self.compile_m.TOK8_FORMATS)

    def test_other_weights_do_not_take_the_table(self):
        first = self.compile_m.TOK8_RANGES.read_text().split('\n', 1)[0].split()
        self.assertEqual(first[0], 'weights')
        self.assertRegex(first[1], r'^[0-9a-f]{64}$')
        self.assertIsNotNone(self.compile_m.tok8_table(first[1]))
        with mock.patch('sys.stderr'):
            self.assertIsNone(self.compile_m.tok8_table('0' * 64))

    def test_the_table_is_complete_and_ships(self):
        channels, heads = (64, 96) + (128,) * 6 + (96, 64), (2, 4) + (4,) * 7 + (2,)
        want = {('in', 0): 64, ('merge', 0): 96, ('merge', 1): 128, ('mean.head', 9): 64, ('mean.mi', 0): 256, ('mean.mi', 1): 384, ('mean.ei', 8): 128, ('mean.ei', 9): 96}
        for i, (c, h) in enumerate(zip(channels, heads)):
            want |= {('h1', i): c, ('h2', i): c, ('out', i): c, ('hid', i): 4 * c, ('Ot', i): 32 * h, ('vt', i): 32 * h}
            want |= {('mean.h1', i): c, ('mean.h2', i): c, ('mean.hid', i): 4 * c, ('mean.O', i): 32 * h, ('mean.Ot', i): 32 * h}
        want |= {('rms' + k[4:], i): n for (k, i), n in want.items() if k.startswith('mean.')}
        self.assertEqual({k: len(v) for k, v in self.table.items()}, want)
        for (key, _), values in self.table.items():
            self.assertTrue(np.isfinite(values).all())
            if '.' not in key: self.assertTrue((values > 0).all(), key)
        kit = (ROOT / 'scripts/stage_engine_kit.sh').read_text()
        self.assertRegex(kit, r"copy engine \"\$KIT/engine\" [^\n]*'m_tok8_ranges\.txt'")

    def test_shaders_and_folded_weights_use_the_same_formats(self):
        read = lambda name: (ROOT / 'engine' / name).read_text()
        largest = re.search(r'const float E3Max = ([\d.]+);', read('tok8.glsl'))[1]
        self.assertEqual(float(largest), 1.9375 * 2 ** -8)
        self.assertEqual(self.fold.count(largest), 2)                       # where the input stage writes and the first layer reads
        layer = read('layer_m_tok8.comp')
        self.assertIn('const int KI = 0x4B400000;', layer)                  # an integer sum's start and its value
        self.assertIn('constexpr double Start = 12582912.0;', self.fold)
        self.assertEqual(np.array([0x4B400000], np.uint32).view(np.float32)[0], 12582912)
        # the expansion's deviations are stored as shares of sigma, which the final stages multiply back in
        sigma = float(re.search(r'e\.model\.lConst\[2\] : ([\d.]+)f', read('runtime_m.inc'))[1])
        self.assertIn(f'float16_t({sigma})', read('postdown_m_tok8.comp'))
        self.assertIn(f'* {sigma};      // MDec0Params::sigma', read('post_m.comp'))
        for shader in ('layer_m_tok8.comp', 'merge_m_tok8.comp'):           # the layers' offsets are upstream's
            tables = re.findall(r'const uint PO\[72\] = [^\n]*', read(shader))
            self.assertLessEqual(set(tables), set(re.findall(r'const uint PO\[72\] = [^\n]*', read('layer_m_rdna2.comp'))))

    @unittest.skipUnless(shutil.which('g++'), 'g++ is not installed')
    def test_the_heads_new_basis_keeps_the_scores(self):
        text = (ROOT / 'engine/layer_m_tok8.comp').read_text()
        offsets = re.findall(r'C == (\d+) && NH == \d+\nconst uint PO\[72\] = uint\[72\]\(([^)]*)\)', text)
        self.assertEqual([c for c, _ in offsets], ['64', '96', '128'])
        with tempfile.TemporaryDirectory() as t:
            Path(t, 'fold.cpp').write_text(FOLD_TEST)
            Path(t, 'offsets').write_text('\n'.join(c + ' ' + po.replace('u', '').replace(',', '') for c, po in offsets))
            subprocess.run(['g++', '-std=c++20', '-O1', '-I', str(ROOT / 'engine'), f'{t}/fold.cpp', '-o', f'{t}/fold'], check=True)
            nonzero, worst = subprocess.run([f'{t}/fold', str(self.compile_m.TOK8_RANGES), f'{t}/offsets'],
                                            capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual(nonzero, '0')
        self.assertLess(float(worst), 1e-3)

    @unittest.skipUnless(shutil.which('glslangValidator'), 'glslangValidator is not installed')
    def test_the_shaders_compile(self):
        with tempfile.TemporaryDirectory() as t:
            def glsl(src, out, flags=()):
                r = subprocess.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *flags, str(ROOT / 'engine' / src), '-o', f'{t}/{out}'],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout[-600:])
            for ldr in ([], ['-DLDR=1']):
                self.compile_m.stages_tok8(glsl, ['-DD4R_FP8_DOT2=1'], ldr)
            self.assertEqual(len(list(Path(t).glob('*_tok8*.spv'))), 18)


class RayReconstructionTests(unittest.TestCase):
    def test_lean_words_only_reorder_the_bytes(self):
        pack = load('rr2_pack_rdna2', 'engine/rr/rr2_pack.py')
        v = np.random.default_rng(2).standard_normal((32, 32)).astype(np.float32)
        plain = np.frombuffer(pack.q8_tiles_f(v), np.uint8).reshape(2, -1)
        lean = np.frombuffer(pack.q8_tiles_f(v, 1, pack.LEAN_BYTES), np.uint8).reshape(2, -1)
        np.testing.assert_array_equal(plain[:, :64], lean[:, :64])      # the column scales
        np.testing.assert_array_equal(plain[:, 64:].reshape(2, -1, 4)[..., [0, 2, 1, 3]], lean[:, 64:].reshape(2, -1, 4))

    def test_output_pass_edits_check_what_they_replace(self):
        lean = load('rr_lean_post_rdna2', 'engine/rr/rr_lean_post.py')
        lines = ['  p1 = (f1 >= 3.0);', '  f2 = p1 ? 3.0 : f1;', f'  p2 = (f1 <= {lean.FLOOR});', f'  f3 = p2 ? {lean.FLOOR} : f2;',
                 '  p3 = (f9 >= 3.0);', '  f8 = p3 ? 2.0 : f9;']
        self.assertEqual(lean._clamps(list(lines)), [lines[0], '  f2 = min(f1, 3.0);', lines[2], f'  f3 = max(f2, {lean.FLOOR});'] + lines[4:])
        with self.assertRaisesRegex(SystemExit, 'another form'):
            lean._clamps([f'  p2 = (f1 <= {lean.FLOOR});', f'  f3 = p2 ? {lean.FLOOR} : f7;'])
        with self.assertRaisesRegex(SystemExit, 'filter weights'):
            lean.lean_post('float lg2_ftz(float x) { return 0.0; }\nvoid main()\n{\n}\n')


class RayReconstructionRoundTwoTests(unittest.TestCase):
    def recipe(self):
        text = (ROOT / 'packaging/build_engine_models.sh').read_text()
        block = re.search(r'^RR_F_GFX10_FAST_FLAGS=\((.*?)^\)', text, re.S | re.M)[1]
        return dict((k, v.strip('"')) for k, v in re.findall(r'(D4R_\w+)=("[^"]*"|\S*)', block))

    def stages(self, env, code):
        clean = {k: v for k, v in os.environ.items() if not k.startswith('D4R_RR')}
        return subprocess.run([sys.executable, '-c', "import sys; sys.path.insert(0, 'engine'); import compile_rr2 as c; " + code],
                              cwd=ROOT, env={**clean, **env}, capture_output=True, text=True)

    def test_recipe_reaches_the_stages(self):
        code = "print([sorted(d for d in c.gfx11_defs(s) if d.startswith(('-DOPT_', '-DXG='))) for s in ('enc0', 'enc4', 'dec1_1', 'dec2_0')])"
        run = self.stages(self.recipe(), code)
        self.assertEqual(run.returncode, 0, run.stderr[-400:])
        enc0, enc4, dec1_1, dec2_0 = eval(run.stdout)
        common = {'-DOPT_MLP', '-DOPT_RES', '-DOPT_IO', '-DOPT_TAIL', '-DOPT_ENC', '-DOPT_POST', '-DOPT_OVERLAP', '-DOPT_FSC', '-DOPT_FP2', '-DOPT_CAL',
                  f'-DOPT_ARENA16={load("rr2_arena_defs", "engine/rr/rr2_arena.py").ARENA16}'}
        self.assertEqual(set(enc0), common | {'-DOPT_HEAD', '-DOPT_OFF', '-DXG=4'})
        self.assertEqual(set(enc4), common)                       # runs in phases: the standard attention
        self.assertEqual(set(dec1_1), common | {'-DOPT_HEAD', '-DOPT_SYM', '-DOPT_SCH'})
        self.assertEqual(set(dec2_0), common | {'-DOPT_HEAD', '-DOPT_K2Q8', '-DXG=1'})

    def test_other_models_get_none_of_it(self):
        code = "print([d for s in c.NETWORK for d in c.gfx11_defs(s) if d.startswith(('-DOPT_', '-DXG='))])"
        for change in ({'D4R_RR_G10_LEAN': '0'}, {'D4R_RR_GFX10_INT8': '0'}):
            run = self.stages({**self.recipe(), **change}, code)
            self.assertEqual((run.returncode, run.stdout.strip()), (0, '[]'), run.stderr[-400:])

    def test_unknown_names_are_refused(self):
        run = self.stages({**self.recipe(), 'D4R_RR_G10_OPT': 'mlp prune'}, 'pass')
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("unknown ['prune']", run.stderr)

    def test_runtime_knows_the_tuning_words(self):
        known = set(re.findall(r'word == "([a-z-]+)"', (ROOT / 'engine/runtime.cpp').read_text()))
        self.assertLessEqual({'light-barriers', 'short-tiles', 'skip-padding', 'token-scales', 'overlap'}, known)

    def test_own_half_first_only_reorders_the_second_rows(self):
        pack = load('rr2_pack_round2', 'engine/rr/rr2_pack.py')
        raw = np.random.default_rng(3).integers(0, 2 ** 32, 2 * (16 + 4 * 32), np.uint32).astype('<u4')
        a, b = raw.reshape(2, -1), np.frombuffer(pack.own_first(raw.tobytes(), 32, 2), '<u4').reshape(2, -1)
        np.testing.assert_array_equal(a[:, :16], b[:, :16])
        x, y = a[:, 16:].reshape(2, 2, 16, 4), b[:, 16:].reshape(2, 2, 16, 4)
        np.testing.assert_array_equal(x[:, :, :8], y[:, :, :8])
        np.testing.assert_array_equal(x[:, :, 8:][..., [2, 3, 0, 1]], y[:, :, 8:])

    def test_output_pass_filter_weights_sum_to_one(self):
        # rr2_post_opt.comp's Catmull-Rom: outer taps w0, w3 and the two inner ones as one bilinear tap
        f = np.linspace(0, 1, 257)
        w0, w3, w2 = f * (f * (-.5 * f + 1) - .5), f * f * (.5 * f - .5), f * (f * (-1.5 * f + 2) + .5)
        np.testing.assert_allclose(1 - w0 - w3 - w2, 1 + f * f * (1.5 * f - 2.5), atol=1e-12)
        text = (ROOT / 'engine/rr/rr2_post_opt.comp').read_text()
        for piece in ('fma(f, fma(f, vec2(-0.5), vec2(1.0)), vec2(-0.5))', 'fma(f, vec2(0.5), vec2(-0.5))', 'fma(f, fma(f, vec2(-1.5), vec2(2.0)), vec2(0.5))'):
            self.assertIn(piece, text)

    @unittest.skipUnless(shutil.which('glslangValidator'), 'glslangValidator is not installed')
    def test_the_output_pass_compiles(self):
        with tempfile.TemporaryDirectory() as t:
            r = subprocess.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', str(ROOT / 'engine/rr/rr2_post_opt.comp'), '-o', f'{t}/post.spv'],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-600:])


class RayReconstructionRoundThreeTests(unittest.TestCase):
    def test_the_arena_never_reuses_what_the_stage_before_may_still_read(self):
        # a made-up model with NVIDIA's habit: every stage writes where the stage before it read
        arena = load('rr2_arena_layout', 'engine/rr/rr2_arena.py')
        lines, before, skips = ['a', 'b', 'c'], None, {}
        for k, stage in enumerate(arena.STAGES):
            level, _, merged = arena.STAGES[stage]
            p = {32: 1000.0 * (k % 2), 72: 5000.0 + 1000 * (k % 2)}
            if before is not None:
                p[8] = before
            if stage.startswith('enc') and level < 5:      # its tokens wait for the decoder of its level
                p[32] = skips[level] = 9000.0 + 1000 * level
            elif stage.endswith('_0'):
                p[16] = skips[level]
            if merged:
                p[40] = 1000.0 * (k % 2)
            before = p[40 if merged else 32]
            lines.append(f'stage {stage} f a t w x y z ' + ','.join(f'{a}:{b:g}' for a, b in p.items()))
        with mock.patch.object(arena, 'ARENA16', self.units(arena, lines)):
            out = arena.relayout(lines)
        self.assertEqual(out[3], f'arena {16 * self.units(arena, lines)}')
        self.assertEqual(len(out), len(lines) + 1)
        writes, reads = [], []
        for line in out[4:]:
            w = line.split()
            level, channels, merged = arena.STAGES[w[1]]
            p = {int(a): float(b) for a, b in (x.split(':') for x in w[9].split(','))}
            size = {32: channels * 32 / 4 ** level, 40: merged * 32 / 4 ** (level + 1), 72: 256 / 4 ** (level + 1)}
            writes.append([(p[o], p[o] + size[o]) for o in size if o in p])
            reads.append([p[o] for o in (8, 16) if o in p])
        for k in range(1, len(writes)):
            for a, b in writes[k]:
                self.assertTrue(all(b <= c or d <= a for c, d in writes[k - 1]), (k, a, b))
                self.assertFalse(any(a <= r < b for r in reads[k] + reads[k - 1]), (k, a, b))

    @staticmethod
    def units(arena, lines):
        for n in range(1, 2000):
            with mock.patch.object(arena, 'ARENA16', n):
                try:
                    arena.relayout(lines)
                    return n
                except AssertionError:
                    pass
        raise AssertionError('no size fits')

    def test_feature_factors_are_the_same_in_the_shader_and_the_weights(self):
        pack = load('rr2_pack_round3', 'engine/rr/rr2_pack.py')
        text = (ROOT / 'engine/rr/rr2_gather10.glsl').read_text()
        body = re.search(r'const f16vec2 FF\[22\] = \{(.*?)\};', text, re.S)[1]
        pairs = [[float(x) for x in p.split(',')] for p in re.findall(r'f16vec2\(([^)]*)\)', body)]
        flat = [x for p in pairs for x in (p * 2 if len(p) == 1 else p)]
        self.assertEqual(flat, pack.FEATURE_FACTOR + [0.0])
        self.assertTrue(all(np.log2(x).is_integer() for x in pack.FEATURE_FACTOR))

    def test_rounding_beats_nearest_for_the_sample_inputs(self):
        pack = load('rr2_pack_rounding', 'engine/rr/rr2_pack.py')
        rng = np.random.default_rng(4)
        x = rng.standard_normal((4000, 6)) @ rng.standard_normal((6, 32)) + 0.05 * rng.standard_normal((4000, 32))
        v = rng.standard_normal((32, 16)).astype(np.float32)
        scale = np.abs(v).max(0) / 127
        n = pack.round_weights(v, scale, np.cov(x.T))
        codes = n / scale
        np.testing.assert_allclose(codes, np.rint(codes), atol=1e-3)
        self.assertLessEqual(np.abs(codes).max(), 127.001)
        nearest = np.rint(v / scale) * scale
        self.assertLess(np.var(x @ (n - v)), 0.5 * np.var(x @ (nearest - v)))

    def test_the_installer_ships_the_sample_features(self):
        sample = np.load(ROOT / 'engine/rr/rr2_calib.npz')['features']
        self.assertEqual((sample.dtype, sample.shape[1], sample.shape[0] % 64), (np.int8, 43, 0))
        kit = (ROOT / 'scripts/stage_engine_kit.sh').read_text()
        self.assertRegex(kit, r"copy engine/rr [^\n]*'\*\.npz'")


if __name__ == '__main__':
    unittest.main()
