"""Preset K's sets for RDNA 4 on Windows: the exact one's stages, weight file and input stage's sizes, and the fast one's outer and deep layers."""
from pathlib import Path
import re
import sys
import tempfile
import unittest
import unittest.mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'engine'
sys.path[:0] = [str(ENGINE)]
import compile_k  # noqa: E402
from test_model import minimal_index  # noqa: E402

RUNTIME = (ENGINE / 'd3d12/runtime_d3d12.cpp').read_text(encoding='utf-8')
INPUT, SHARED, FRONT = ((ENGINE / f'd3d12/{name}').read_text(encoding='utf-8') for name in ('input_k64.hlsl', 'layer_k_x64.hlsli', 'front_k64.hlsli'))


def model():
    """K's tensors one after the other, each value of them another number"""
    index, at = minimal_index(), 0
    for e in index.values():
        c, x, one = e['C'], e['X'], {}
        sizes = dict(g1=c, bo=c, g2=c, b2=c, qkv=32 * c, table=4096, wo=32 * c, w1=32 * c, b1=32, w2=32 * c, merge_w=4 * c * x,
                     merge_b=x, expand_w=x * 4 * c, expand_b=4 * c, embed_w=16 * c, embed_b=c, head_w=48 * c, head_b=48)
        for key, size in sizes.items():
            if key in e:
                many = e[key] if isinstance(e[key], list) else [0]
                one[key] = [at + i * size for i in range(len(many))]
                at += len(many) * size
                if not isinstance(e[key], list): one[key] = one[key][0]
        e.update(one)
    return index, np.arange(at, dtype='<u4')


class StageTests(unittest.TestCase):
    def test_every_stage_the_runtime_asks_for(self):
        index = minimal_index()
        split = {name: len(compile_k.exact_parts(index[name])) for name, waves in compile_k.EXACT_WAVES.items() if not waves}
        expected = [f'{name}_x64{v}' for name in index if name not in split for v in ('', '_chain')] + \
            [f'{name}_x64_s{n}{v}' for name, parts in split.items() for n in range(parts) for v in ('', '_chain')] + \
            [f'input_k{v}_enc0_x64_chain' for v in ('', '_r24')]
        stages = compile_k.exact_layers(index, dict.fromkeys(index, []))
        self.assertEqual(sorted(stem for stem, _, _ in stages), sorted(expected))
        for stem, source, flags in stages:
            self.assertTrue((ENGINE / 'd3d12' / source).exists(), source)
            self.assertEqual('-DK_CHAIN=1' in flags, stem.endswith('_chain'), stem)
        self.assertIn('const std::string set = m.exact ? "_x64" : "";', RUNTIME)
        # the split layers have no whole one: D4R_K_NO_SPLIT=1 takes the fast network, which has
        self.assertIn('const bool exactSet = allowSplit && ', RUNTIME)
        self.assertIn('m.exact = exactSet && ', RUNTIME)

    def test_other_builds_have_none(self):
        with tempfile.TemporaryDirectory() as tmp, unittest.mock.patch.object(compile_k.shader_pool, 'run') as run:
            stale = [Path(tmp) / name for name in ('enc0_x64.dxil', 'enc0_x64_chain.dxil', 'input_k_enc0_x64_chain.dxil', 'enc4_x64_s0.dxil', 'enc4_x64_split.bin',
                                                   'weights_x64_d3d12.bin')]
            kept = Path(tmp) / 'enc0.dxil'
            for file in [*stale, kept]: file.write_bytes(b'')
            compile_k.compile_exact_layers(Path(tmp), None, 'dxc')
            self.assertEqual([p.name for p in Path(tmp).iterdir()], [kept.name])
            run.assert_not_called()

    def test_speed_and_accuracy(self):
        self.assertIn('(!on("D4R_ENGINE_K_FAST") || on("D4R_PREFER_ACCURACY"));', RUNTIME)


class WeightTests(unittest.TestCase):
    def setUp(self):
        self.index, values = model()
        # exact_stream moves binary16 bits: the low and the high half of every value's number in two runs
        files, flags = zip(*(compile_k.exact_stream(self.index, ((values >> s) & 0xffff).astype('<u2').tobytes()) for s in (0, 16)))
        self.assertEqual(flags[0], flags[1])
        self.assertEqual(files[0][:16], b'D4RWST01' + bytes((255, 7, 0, 0)) + bytes(4))
        low, high = (np.frombuffer(f, '<u2', offset=16).astype(np.uint32) for f in files)
        self.stream, self.count = low | high << 16, len(values)
        self.at = {name: {k: int(v[:-1]) for k, v in re.findall(r'-D(S_\w+)=(\w+)', ' '.join(f))} for name, f in flags[0].items()}

    def test_every_value_is_there(self):
        used = np.zeros(self.count, bool)
        used[self.stream] = True
        for name, e in self.index.items():      # not: a constant attention's queries and keys, two of the head's ten values
            for h in range(e['H'] if e['posattn'] else 0):
                for o in e['qkv'][3 * h:3 * h + 2]: self.assertFalse(used[o:o + 32 * e['C']].any()); used[o:o + 32 * e['C']] = True
        e, unused = self.index['dec0'], [10 * part + value for part in range(4) for value in (2, 8)] + list(range(40, 48))
        for w in (used[e['head_w']:][:32 * 48].reshape(32, 48), used[e['head_b']:][:48].reshape(1, 48)):
            self.assertFalse(w[:, unused].any())
            w[:, unused] = True
        self.assertTrue(used.all())

    def test_tensors_start_at_whole_tiles(self):
        for name, at in self.at.items():
            self.assertTrue(at and all(o % 512 == 0 and o < 2 * len(self.stream) for o in at.values()), name)

    def test_order_of_the_channels(self):
        """layer_k_x64.hlsli's SLOT and the file have the same: a lane's channel in a tile, and so NVIDIA's order of a sum"""
        macros = re.search(r'#else\n#define SLOT\(i\) (.*)\n#define UNSLOT\(t\) (.*)\n#endif', SHARED).groups()
        slot, unslot = ([eval(re.sub(r'(?<=\d)u\b', '', re.sub(r'0x([0-9A-F]+)u', r'0x\1', macro)), {name: i}) for i in range(16)]
                        for name, macro in zip('it', macros))
        self.assertEqual(sorted(slot), list(range(16)))
        self.assertEqual([unslot[s] for s in slot], list(range(16)))
        for name, e in self.index.items():
            order = list(range(16)) if name in compile_k.EXACT_NATURAL else slot
            bias = self.stream[self.at[name]['S_BO'] // 2:][:e['C']] - e['bo']
            self.assertEqual(bias.tolist(), [16 * t + s for t in range(e['C'] // 16) for s in order], name)


class DeepLayerTests(unittest.TestCase):
    """the fast set's layers in several dispatches (layer_k_deep.hlsl), their weights behind those of layer_k_stream.hlsl's"""
    def setUp(self):
        self.index, self.names = minimal_index(), compile_k.STREAM_LAYERS + tuple(compile_k.DEEP_LAYERS)

    def test_the_dispatches_of_a_window_have_a_flag_each(self):
        words = int(re.search(r'PartWords = (\d+);', RUNTIME).group(1))
        for name in compile_k.DEEP_LAYERS:
            self.assertLessEqual(sum(z for _, z in compile_k.deep_parts(name, self.index[name])), words, name)
        for name in (n for n, waves in compile_k.EXACT_WAVES.items() if not waves):
            self.assertLessEqual(sum(z for _, _, z in compile_k.exact_parts(self.index[name])), words, name)

    def test_the_waves_share_the_channels_out(self):
        for name, waves in compile_k.DEEP_LAYERS.items():
            for count in waves.values(): self.assertEqual(self.index[name]['C'] // 16 % count, 0, name)
        for c, count in compile_k.EXACT_TAIL_WAVES.items(): self.assertEqual(c // 16 % count, 0, c)

    def test_the_weights_are_all_there(self):
        """every value of the three layers once, and the other layers' tensors where they were without them"""
        index, values = model()
        with np.errstate(invalid='ignore'):     # (the numbers stand for any binary16 value, those that are none too)
            runs = [compile_k.stream_weights(index, ((values >> s) & 0xffff).astype('<u2').tobytes(), self.names) for s in (0, 16)]
            before = compile_k.stream_weights(index, (values & 0xffff).astype('<u2').tobytes(), compile_k.STREAM_LAYERS)
        self.assertEqual(runs[0][1], runs[1][1])
        layers = sum(1 << list(index).index(name) for name in self.names)
        self.assertEqual(runs[0][0][:16], b'D4RWST01' + layers.to_bytes(4, 'little') + bytes(4))
        self.assertEqual(runs[0][0][16:][:len(before[0]) - 16], before[0][16:])
        low, high = (np.frombuffer(run[0], '<u2', offset=len(before[0])).astype(np.uint32) for run in runs)
        stream = low | high << 16
        used = np.bincount(stream[stream > 0], minlength=len(values))
        for name in compile_k.DEEP_LAYERS:
            e, c = index[name], index[name]['C']
            self.assertEqual(before[1].get(name), None)
            for o in e['qkv'] + e['wo'] + e['w1'] + e['w2']: self.assertTrue((used[o:o + 32 * c] == 1).all(), name)
            for o in e['table']: self.assertTrue((used[o:o + 4096] == 1).all(), name)
            for o in [e['bo'], e['b2']]: self.assertTrue((used[o:o + c] == 1).all(), name)
            for o in e['b1']: self.assertTrue((used[o:o + 32] == 1).all(), name)
            if 'merge_w' in e: self.assertTrue((used[e['merge_w']:][:4 * c * e['merge_n']] == 1).all() and (used[e['merge_b']:][:e['merge_n']] == 1).all())
            if 'expand_w' in e: self.assertTrue((used[e['expand_w']:][:4 * c * e['X']] == 1).all() and (used[e['expand_b']:][:4 * c] == 1).all())

    def test_a_layer_without_its_dispatches_reads_the_plain_weights(self):
        """D4R_K_NO_SPLIT=1, or a driver that refuses one: the whole layer knows nothing of the stream"""
        self.assertIn('if (m.streamed[i] && !m.split[i].active && fileExists(splitMeta)) m.streamed[i] = false;', RUNTIME)


def number(expression, **names):
    """a shader's integer expression in Python"""
    return eval(re.sub(r'(?<=\d)u\b', '', expression).replace('/', '//'), {'mul24': lambda a, b: a * b, **names})


class WideLayerTests(unittest.TestCase):
    """the fast set's layers in one 64-lane wave a window (layer_k_w64.hlsli): a lane holds the rows cb ... cb + 3 of a matrix's column col"""
    LANES = [(lane, lane & 15, (lane & 16) >> 1 | (lane & 32) >> 3) for lane in range(64)]

    def test_which_layers(self):
        index, wide = minimal_index(), lambda flags=(): [name for name in index if compile_k.wide_layer(name, flags)]
        with unittest.mock.patch.dict('os.environ', {'K_LAYERS_64': '1'}):
            self.assertEqual(wide(), ['enc1', 'dec1', 'dec0'])
            self.assertEqual(wide(['-DK_QK16=1']), [])          # (queries and keys in another order)
        with unittest.mock.patch.dict('os.environ', {'K_LAYERS_64': '0'}): self.assertEqual(wide(), [])
        for name in ('enc1', 'dec1'):
            self.assertIn(name, compile_k.STREAM_LAYERS)
            self.assertEqual((index[name]['C'], index[name]['H']), (64, 2))
        for source in {*compile_k.WIDE_LAYERS.values(), 'layer_k_front.hlsl'}:
            self.assertIn('#include "layer_k_w64.hlsli"', (ENGINE / 'd3d12' / source).read_text(encoding='utf-8'), source)

    def test_four_tokens_and_their_merged_one(self):
        """layer_k_w64.hlsl sorts the window's 8 x 8 tokens by groups of 2 x 2, for the merge and behind the expansion"""
        text = (ENGINE / 'd3d12/layer_k_w64.hlsl').read_text(encoding='utf-8')
        group = int(re.search(r'#define GROUP (\d+)u\n', text).group(1))
        base, token = re.search(r'const uint groupAt = (.*);\n#define GROUP_AT\(s, n\) (.*)\n', text).groups()
        merged, = set(re.findall(r'const uint (?:from|to) = (col \* GROUP .*);\n', text))
        self.assertIn('SM[to + (16u * q1 + 8u * n2)] = e[q1][n2].x;', text)
        self.assertIn('b[q][2u * h + n1] = uint2(SM[from + (16u * q + 8u * n1)], ', text)
        seen = set()
        for _, col, cb in self.LANES:
            for s in range(4):
                x, y = col & 7, 2 * s + (col >> 3)
                for n in range(2):
                    at = number(token, s=s, n=n, GROUP=group, groupAt=number(base, col=col, cb=cb, GROUP=group))
                    self.assertEqual(at, number(merged, col=x // 2 + y // 2 * 4, cb=cb, GROUP=group) + 16 * (x % 2 + y % 2 * 2) + 8 * n)
                    seen |= {at, at + 1}
        self.assertEqual((len(seen), max(seen) < 16 * group), (64 * 16, True))

    def test_the_last_layer_s_inputs(self):
        """layer_k_back.hlsl: matrix q holds the tokens that the expansion makes of part q, the attention reads them in rows"""
        text = (ENGINE / 'd3d12/layer_k_back.hlsl').read_text(encoding='utf-8')
        row, size = int(re.search(r'#define SV (\d+)u\n', text).group(1)), re.search(r'groupshared uint SM\[(.*)\];', text).group(1)
        to, store = re.search(r'const uint to = (.*);', text).group(1), re.search(r'SM\[to \+ (.*)\] = v\[j\];', text).group(1)
        source = re.search(r'const uint from = (.*);\n#define INPUT\(n, k\) uint2\(SM\[from \+ (.*)\], SM\[from \+ (.*)\]\)', text).groups()
        held = {}
        for lane, col, cb in self.LANES:
            for p in range(2):
                for n in range(2):
                    for j in range(4):
                        at = number(to, lane=lane, cb=cb, SV=row) + number(store, p=p, n=n, j=j, SV=row)
                        self.assertNotIn(at, held)
                        held[at] = 16 * n + cb + j, [(2 * (col & 3) + q % 2, 2 * (col >> 2) + q // 2) for q in (2 * p, 2 * p + 1)]
        self.assertEqual((len(held), max(held) < number(size, SV=row)), (64 * 16, True))
        for _, col, cb in self.LANES:
            for k in range(4):
                for n in range(2):
                    for w, word in enumerate(source[1:]):
                        first = 16 * k + cb + 2 * w
                        at = number(source[0], col=col, cb=cb, SV=row) + number(word, n=n, k=k, SV=row)
                        self.assertEqual(held[at], (16 * n + col, [(t % 8, t // 8) for t in (first, first + 1)]))


LEAST = np.float32(np.uint32(0x3EFFFFFF).view(np.float32))


def nearest(at, scale, offset):
    """the texel of a position in output pixels (one or two roundings: the driver may fuse)"""
    f = np.float32
    x = (f(at * scale) + f(-0.5)) + offset
    return np.trunc(x + np.where(x < 0, -LEAST, LEAST))


class InputStageTests(unittest.TestCase):
    """input_k64.hlsl reads the texels under a group's 32 x 32 pixels into shared memory with ROW texels a row"""
    def test_every_size_is_built(self):
        rows = [int(v) for v in re.search(r'InputRows\{([\d, ]+)\}', RUNTIME).group(1).split(',')]
        self.assertEqual({r: f'_r{r}' for r in rows} | {36: ''}, compile_k.INPUT_ROWS)
        self.assertEqual(rows, sorted(rows))        # (the runtime takes the first that is large enough)
        self.assertIn('#define ROW 36', INPUT)

    def test_a_group_s_texels_fit(self):
        self.assertIn('const float4 ends = nearest(float4(g0 + 0.5, g0 + 31.5), p.out2rnd.xyxy, p.rndOffs.xyxy);', INPUT)
        self.assertIn('const int2 size = int2(ends.zw - ends.xy) + 3;', INPUT)
        a, b = map(np.float32, re.search(r'const float texels = ([\d.]+)f \* std::max\(p.out2rnd\[0\], p.out2rnd\[1\]\) \+ ([\d.]+)f;', RUNTIME).groups())
        f = np.float32
        rows, checked = sorted(compile_k.INPUT_ROWS), 0
        for output in [*range(256, 1100, 28), 1080, 1440, 1600, 2160, 2560, 3440, 3840, 5120, 7680]:
            g0 = np.arange(0, output, 32, dtype=np.float32)[:, None]
            jitter = np.linspace(-0.5, 0.5, 33, dtype=np.float32)[None, :]
            for render in {*range(-(-output // 3), output + 1, max(output // 97, 1)), output // 2, output * 2 // 3, output}:
                scale = f(render) * f(f(1) / f(output))
                needed = int((nearest(g0 + f(31.5), scale, jitter) - nearest(g0 + f(0.5), scale, jitter)).max()) + 3
                room = next(r for r in rows if r == 36 or a * scale + b <= r)
                self.assertLessEqual(needed, room, (render, output))
                checked += 1
        self.assertGreater(checked, 1000)


class MergedStageTests(unittest.TestCase):
    """front_k64.hlsli, the input stage inside the first layer, holds the texels under eight rows of 32 pixels: ROWS rows of ROW"""
    def setUp(self):
        sizes = re.search(r'#if ROW == (\d+)\n(.*?)#else\n(.*?)#endif', FRONT, re.S)
        small, large = ({k: int(v) for k, v in re.findall(r'#define (TURNS|BLOCK|ROWS) (\d+)', text)} for text in sizes.groups()[1:])
        self.tiles = {int(sizes.group(1)): small, 36: large}

    def test_the_runtime_asks_for_what_is_built(self):
        self.assertEqual(sorted(self.tiles), sorted(compile_k.FRONT_ROWS))
        self.assertIn('const std::string layer = "_" + std::string(KLayerNames[0]) + set + "_chain";', RUNTIME)
        self.assertIn('const std::string name = (i ? "input_k" : "input_k_r24") + layer;', RUNTIME)

    def test_the_lanes_fill_the_tile(self):
        self.assertIn('const uint fill = lane < BLOCK * ROWS ? lane : lane - BLOCK * ROWS;', FRONT)
        self.assertIn('const uint to = (fill / BLOCK) * uint(ROW) + fill % BLOCK;', FRONT)
        self.assertIn('const uint at = to + BLOCK * t;', FRONT)
        for row, n in self.tiles.items():
            fill = [lane % (n['BLOCK'] * n['ROWS']) for lane in range(64)]
            at = {(v // n['BLOCK']) * row + v % n['BLOCK'] + n['BLOCK'] * t for v in fill for t in range(n['TURNS'])}
            self.assertEqual(at, set(range(row * n['ROWS'])), row)

    def test_a_strip_s_rows_fit(self):
        # (frontHolds: the other frames take the input stage by itself)
        a, b, c, d = map(float, re.search(r'return ([\d.]+)f \* ratio \+ ([\d.]+)f <= ([\d.]+)f \|\| \(ratio == 1\.f && std::abs\(jitter - \.5f\) > ([\d.]+)f\);', RUNTIME).groups())
        self.assertEqual((a, int(c)), (7.0, self.tiles[36]['ROWS']))
        f, checked, left = np.float32, 0, 0
        for output in [*range(256, 1100, 28), 1080, 1440, 1600, 2160, 4320]:
            top = np.arange(0, output, 8, dtype=np.float32)[:, None]
            jitter = np.linspace(-0.5, 0.5, 33, dtype=np.float32)[None, :]
            for render in {*range(-(-output // 3), output + 1, max(output // 97, 1)), output // 2, output * 2 // 3, output - 1, output}:
                scale = f(render) * f(f(1) / f(output))
                room = self.tiles[24 if 31 * scale + 3.01 <= 24 else 36]['ROWS']
                held = a * scale + b <= c or (scale == 1) & (np.abs(jitter - np.floor(jitter) - 0.5) > d)
                needed = (nearest(top + f(7.5), scale, jitter) - nearest(top + f(0.5), scale, jitter)).max(0) + 3
                self.assertFalse((np.broadcast_to(held, jitter.shape)[0] & (needed > room)).any(), (render, output))
                checked += 1
                left += int((needed > room).sum())
        self.assertGreater(checked, 1000)
        self.assertGreater(left, 0)         # (so the rule is needed)


if __name__ == '__main__':
    unittest.main()
