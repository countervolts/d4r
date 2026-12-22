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

import numpy as np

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
                out = subprocess.run(['bash', '-euc', f'arch="{arch}"; RR_EXACT={exact}\n{rule}printf %s "${{rdna2[*]}}"'],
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


if __name__ == '__main__':
    unittest.main()
