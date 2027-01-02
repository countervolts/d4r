"""Preset M's and L's exact set for a 64-lane wave (RDNA 4 on Windows): its stages, and the waits that replace the barriers.

A wait for a block that never runs, or that is dispatched later, ends at its limit: 26 ms and wrong pixels. The conditions
are taken from the runtime's and the shaders' own text and tried for every kind of size."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'engine'
sys.path[:0] = [str(ENGINE)]
RUNTIME = (ENGINE / 'd3d12/runtime_m_d3d12.cpp').read_text(encoding='utf-8')
HELPERS = (ENGINE / 'd3d12/runtime_helpers.h').read_text(encoding='utf-8')
FRONT, POST, DOWN = ((ENGINE / f'd3d12/{name}_x64.hlsl').read_text(encoding='utf-8') for name in ('front', 'post', 'down'))


def between(text, start, end):
    at = text.index(start)
    return text[at:text.index(end, at)]


def run_host(code):
    with tempfile.TemporaryDirectory() as tmp:
        source, exe = Path(tmp) / 'waits.cpp', Path(tmp) / 'waits.exe'
        source.write_text(code, encoding='utf-8')
        subprocess.run(['g++', '-std=c++20', '-O2', str(source), '-o', str(exe)], check=True)
        return subprocess.run([str(exe)], capture_output=True, text=True)


class StageTests(unittest.TestCase):
    def test_every_stage_the_runtime_asks_for(self):
        import compile_m
        layers = ['m_enc1', 'm_enc2', 'm_tube', 'm_dec2', 'm_dec1']
        for preset_l, p, single, own in ((False, 'm', ['enc0_m', 'enc0_m_enc1'], ['dec0_m']), (True, 'l', ['enc0_l', 'dec0_l'], [])):
            tail = own + [f'post_{p}', f'post_{p}_q', f'post_{p}_c', 'down_m', 'down_m_rgb10', 'down_m_e5']
            expected = [f'{s}_x64v2{v}' for s in layers for v in ('', '_chain')] + ['m_tube_x64v2_half_chain'] + [f'{s}_x64v2' + ('_chain' if s == 'enc0_m_enc1' else '') for s in single] + \
                [f'{s}_x64v2{v}' for s in tail for v in ('', '_turns')]
            self.check(compile_m.exact_dxil_stages(['-DLDR=1'], preset_l), expected, preset_l)

    def test_every_stage_of_the_fast_set(self):
        import compile_m
        layers = ['m_enc1', 'm_enc2', 'm_tube', 'm_dec2', 'm_dec1']
        for preset_l, p in ((False, 'm'), (True, 'l')):
            tail = [f'post_{p}', f'post_{p}_q', f'post_{p}_c', 'down_m', 'down_m_rgb10', 'down_m_e5']
            expected = [f'{s}_w64v2{v}' for s in layers for v in ('', '_chain')] + [f'enc0_{p}_w64v2', f'dec0_{p}_w64v2'] + ([] if preset_l else ['enc0_m_enc1_w64v2_chain', 'dec1_dec0_m_w64v2_chain', 'head_table_m_w64v2']) + \
                [f'{s}_w64v2{v}' for s in tail for v in ('', '_turns')]
            self.check(compile_m.fast_dxil_stages(['-DLDR=1'], preset_l), expected, preset_l)

    def test_the_expansion_s_table(self):
        """The runtime gives the buffer of what the expansion makes of a value (head_table_m64.hlsl) the stride of the shaders' struct"""
        values = re.search(r'struct HeadValue \{ float ([\w, ]+); \};', (ENGINE / 'd3d12/expand_m64.hlsli').read_text(encoding='utf-8')).group(1).split(', ')
        self.assertEqual(int(re.search(r'constexpr UINT HeadValue = (\d+);', RUNTIME).group(1)), 4 * len(values))

    def check(self, stages, expected, preset_l):
        self.assertEqual(sorted(stem for stem, _, _ in stages), sorted(expected))
        for stem, source, flags in stages:
            self.assertTrue((ENGINE / 'd3d12' / source).exists(), source)
            if not stem.startswith('dec0_'): self.assertEqual('-DLDR=1' in flags, not stem.startswith(('m_', 'dec1_dec0_', 'head_table_')), stem)
            self.assertEqual('-DM_CHAIN=1' in flags, stem.endswith('_chain'), stem)
            self.assertEqual('-DROWS_FLOW=1' in flags, stem.endswith('_turns'), stem)
            self.assertEqual('-DPRESET_L=1' in flags, preset_l and stem.startswith('post_'), stem)

    def test_l_has_m_s_network(self):
        import compile_m
        for stages in (compile_m.exact_dxil_stages, compile_m.fast_dxil_stages):
            m, l = ([s for s in stages([], preset_l) if s[0].startswith(('m_', 'down_m'))] for preset_l in (False, True))
            self.assertEqual(m, l)
        # its own blocks: 32 channels and two heads of pixels, 64 channels of tokens on the other side
        for source in ('layer_x64.hlsl', 'layer_m64.hlsl'):
            stages = compile_m.exact_dxil_stages([], True) if source == 'layer_x64.hlsl' else compile_m.fast_dxil_stages([], True)
            kinds = {f for stem, s, flags in stages if stem.startswith(('enc0_l', 'dec0_l')) for f in flags if s == source}
            self.assertEqual(kinds, {'-DC=32', '-DNH=2', '-DXC=64', '-DKIND=3', '-DKIND=4'})

    def test_other_builds_have_none(self):
        import compile_m
        for exact, variables in ((False, {}), (True, {'M_EXACT64_SET': '0'})):
            with tempfile.TemporaryDirectory() as tmp, unittest.mock.patch.object(compile_m, 'EXACT', exact), \
                    unittest.mock.patch.dict(os.environ, variables), unittest.mock.patch.object(compile_m.shader_pool, 'run') as run:
                for preset_l in (False, True):
                    stale = [Path(tmp) / f'down_m{name}.dxil' for name in ('_x64', compile_m.EXACT_SET)]
                    for file in stale: file.write_bytes(b'')
                    compile_m.compile_exact_dxil(Path(tmp), [], 'dxc', preset_l)
                    self.assertFalse(any(file.exists() for file in stale))
                    run.assert_not_called()

    def test_the_names_stand_for_the_order_of_the_weights(self):
        """The runtime gives the 64-lane sets the weights in an order of its own. Those of an older package, which an older runtime
        takes, read them as the package has them: neither may find the other's files"""
        import compile_m
        sets = re.search(r'constexpr char MFastSet\[\] = "(\w+)", MExactSet\[\] = "(\w+)";', RUNTIME).groups()
        self.assertEqual(sets, (compile_m.FAST_SET, compile_m.EXACT_SET))
        self.assertFalse({'_w64', '_x64'} & set(sets))
        for preset_l in (False, True):
            for name, stages in zip(sets, (compile_m.fast_dxil_stages([], preset_l), compile_m.exact_dxil_stages([], preset_l))):
                for stem, _, _ in stages: self.assertRegex(stem, name + '(_|$)')


LAYERS = r"""
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
using std::max; using std::min; using uint = unsigned;
struct int2 { int x, y; int2(int a, int b) : x(a), y(b) {} };
int2 operator+(int2 v, int s) { return {v.x + s, v.y + s}; }
int2 operator>>(int2 v, uint s) { return {v.x >> s, v.y >> s}; }
@FLOW_RANGE@
@TOKENS_READ@
constexpr unsigned MLayers = 10;
@SHIFTS@
struct Engine {
    struct { struct { bool state; } tubeHalf; bool lanes64 = true, presetL; } model;
    uint32_t gw, gh, gridW, gridH, frame, epoch = 0, flagsAt[MLayers]{};
    bool flags = true;
@BLOCKS@
} e;
int mirrored(int v, int n) { v = std::abs(v); return min(v, 2 * n - 2 - v); }
long checked = 0;
// a layer's blocks along an axis: `count` tokens each, on the tokens 0 ... size - 1
bool axis(unsigned l, int blocks, int shift, int count, int size, int before, uint mode, uint block, int others) {
    for (int b = 0; b < blocks; ++b) {
        const int origin = count * b - shift;
        const int2 waits = flowRange(origin, count, before, size, mode, block);
        // nine lanes: three blocks per axis; each of them must run
        bool good = waits.x >= 0 && waits.y - waits.x <= 2 && waits.y < others;
        for (int t = 0; t < (mode == 2 ? count / 2 : count); ++t) {
            const int token = mode == 2 ? mirrored((origin >> 1) + t, size / 2) : mirrored(origin + t, size);
            for (int part = 0; part < (mode == 1 ? 2 : 1); ++part, ++checked) {       // a merged token: from two per axis
                const int read = ((mode == 1 ? 2 * token + part : token) + before) >> block;
                good = good && read >= waits.x && read <= waits.y;
            }
        }
        if (!good) { std::printf("layer %u, %d tokens, block %d waits for %d..%d of %d\n", l, size, b, waits.x, waits.y, others); return false; }
    }
    return true;
}
int main() {
    for (e.gw = 64; e.gw <= 8192; e.gw += 32)
        for (uint32_t padding : {0, 1, 2, 7, 14, 15, 16, 17, 22, 23, 30, 31})       // between the frame and the grid
            for (unsigned kind = 0; kind < 8; ++kind) {
                e.gh = e.gw; e.gridW = e.gridH = e.gw - padding; e.frame = kind & 1; e.model.tubeHalf.state = kind & 2; e.model.presetL = kind & 4;
                uint32_t columns = 0, rows = 0;
                std::array<uint32_t, 2> run{};
                for (unsigned l = 0; l < MLayers; ++l) {
                    const int32_t grid[4] = {int32_t(e.gw / 2 / MScale[l]), int32_t(e.gh / 2 / MScale[l]), MShift[l] ^ int32_t((e.frame & 1u) * 2u), MShift[l]};
@WORDS@
                    if (l && (flow[2] != columns || flow[3] != rows)) { std::printf("layer %u waits for another grid\n", l); return 1; }
                    columns = flow[6]; rows = e.rowsOf(l);
                    const uint mode = flow[5] & 0xffu;
                    const auto before = run;
                    run = e.blocksOf(l);
                    if (run[0] > columns || run[1] > rows || (l < 8 && (run[0] != columns || run[1] != rows))) { std::printf("layer %u runs %u x %u blocks\n", l, run[0], run[1]); return 1; }
                    if (l && !(axis(l, run[0], grid[2], 8, grid[0], int(flow[4] & 0xffffu), mode, 3u, before[0]) &&
                               axis(l, run[1], grid[3], e.blockRows(l), grid[1], int(flow[4] >> 16), mode, 3u - (flow[5] >> 8), before[1]))) return 1;
                }
                // what the last stage reads of the last layer: preset M's the tokens of the frame, 2 x 2 pixels each, L's those of its own blocks of pixels
                const int phase = int(e.frame & 1u) * 2;
                const auto last = [](uint32_t render, int shift, int size, int before, int others) {
                    return e.model.presetL ? axis(MLayers, (render + shift + 7) / 8, shift, 8, size, before, 2, 3u, others) : axis(MLayers, (render + 1) / 2, 0, 1, size / 2, before, 0, 3u, others);
                };
                if (!last(e.gridW, phase, e.gw, MShift[9] ^ phase, run[0]) || !last(e.gridH, 0, e.gh, MShift[9], run[1])) return 1;
            }
    std::printf("%ld\n", checked);
}
"""

TURNS = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
using std::max; using std::min; using UINT = unsigned;
struct uint3 { unsigned x, y, z; }; struct int2 { int x, y; }; struct float2 { float x, y; };
@POWER@
struct Model { int dec0 = 0; uint32_t postRow = 8; bool pairs = true; @POST_ROWS@ };
struct Dispatch { int stage; uint32_t from, to; };
struct Engine {
    Model model; uint32_t rh, gridH, hh, oh; struct { float hi2rnd[2]; } post;
@RINGS@
    std::vector<Dispatch> order;
    bool expand = true;             // preset L's expansion is not one of the turns
    void takeTurns(int post, int down) {
        const int expandTable = 0, postTable = 1, downTable = 2;
        @TOTALS@
        const struct { uint32_t blocks[3]; } turn{};
        const auto rows = [&](int, int stage, uint32_t, uint32_t from, uint32_t to) { if (from < to) order.push_back({stage, from, to}); };
@ORDER@
    }
} e;
struct Rows { int stage, first, last; };
std::vector<Rows> waits;
struct Turn { uint3 blocks; int texelRows, packedRows; int expanded = 0, rebuilt = 1, filtered = 2; } turn;
#define rowsWait(stage, blocks, first, last, lane) waits.push_back({stage, first, last})
void expandWaits(uint3 group, int2 hiSize, float2 hi2rnd, float round) {
    struct { int2 hiSize; float2 hi2rnd; } q{hiSize, hi2rnd};
    @EXPAND_GONE@
    const float rows = std::nextafter(float(1.0 / (8.0 * q.hi2rnd.y)), round);
    @EXPAND_WAIT@
}
void postWaits(uint3 group, int2 origin, int2 last, int2 hiSize, int TILE_H) {
    struct { int2 hiSize; } p{hiSize};
    @POST_WAITS@
}
void downWaits(uint3 group, int2 base, int2 srcSize, int TILE_H, int POST_ROWS) {
    struct { int2 srcSize; } p{srcSize};
    @DOWN_WAIT@
}
long checked = 0;
// (grid: the largest render height, whose rows the network and the expansion run over, those past the picture too)
bool size(uint32_t oh, uint32_t rh, int tile, uint32_t grid) {
    const uint32_t hh = (3 * oh + 1) / 2;
    e.rh = rh; e.gridH = grid; e.hh = hh; e.oh = oh; e.post.hi2rnd[1] = float(rh) / float(hh);
    e.chooseRings(); e.order.clear(); e.takeTurns(1, 2);
    const int ring[2] = {int(e.tailRing[0]), int(e.tailRing[1])}, total[3] = {int(grid + 7) / 8, int(e.model.postRows(hh)), int(oh + 7) / 8};
    const auto bad = [&](const char* what, int stage, int row) {
        std::printf("%u of %u -> %u, tiles of %d: %s (stage %d, row %d; rings %d %d)\n", rh, grid, oh, tile, what, stage, row, ring[0], ring[1]); return false; };
    if (ring[0] > 256 || ring[1] > 256) return bad("a ring larger than its buffer", 0, 0);
    // every row once; the reconstruction's two rows of a pair in one dispatch (post_x64.hlsl)
    std::vector<int> at[3]; for (int s = 0; s < 3; ++s) at[s].assign(total[s], -1);
    for (size_t i = 0; i < e.order.size(); ++i) {
        const auto& d = e.order[i];
        if (d.stage == 1 && (d.from % 2 || d.to % 2)) return bad("half a pair of rows", 1, d.from);
        for (uint32_t r = d.from; r < d.to; ++r) { if (int(r) >= total[d.stage] || at[d.stage][r] >= 0) return bad("a row twice or too many", d.stage, r); at[d.stage][r] = int(i); }
    }
    for (int s = !e.expand; s < 3; ++s) for (int r = 0; r < total[s]; ++r) if (at[s][r] < 0) return bad("a row that does not run", s, r);
    turn.texelRows = ring[0] - 1; turn.packedRows = ring[1] - 1;
    // the picture rows that a row of blocks reads: the reconstruction's texels, the downsample's packed pixels
    const auto texels = [&](int row) { const int y = int(e.post.hi2rnd[1] * float(8 * row)) - 2; return int2{max(y, 0), min(y + tile - 1, int(rh) - 1)}; };
    const auto packed = [&](int row) { const int y = 12 * row - 2; return int2{max(y, 0), min(y + 15, int(hh) - 1)}; };
    const auto waited = [&](int stage, int row) { for (const auto& w : waits) if (w.stage == stage && row >= w.first && row <= w.last) return true; return false; };
    for (int s = !e.expand; s < 3; ++s) for (int r = 0; r < total[s]; ++r) for (float round : {-1e9f, 0.f, 1e9f}) {
        if (s && round) continue;
        const uint3 group{0, unsigned(r), 0}; const int2 hi{0, int(hh)};
        waits.clear();
        if (s == 0) expandWaits(group, hi, {0, e.post.hi2rnd[1]}, round ? round : float(1.0 / (8.0 * e.post.hi2rnd[1])));
        if (s == 1) postWaits(group, {0, int(e.post.hi2rnd[1] * float(8 * r)) - 2}, {0, int(rh) - 1}, hi, tile);
        if (s == 2) downWaits(group, {0, 12 * r - 2}, hi, 16, 8);
        for (const auto& w : waits) for (int k = w.first; k <= w.last; ++k, ++checked) {
            if (w.last - w.first > 63) return bad("more rows than lanes", s, r);
            if (k < 0 || k >= total[w.stage]) return bad("a wait for no row", s, r);
            if (at[w.stage][k] >= at[s][r]) return bad("a wait for a later row", s, r);
        }
        // what it reads has been written
        if (s == 1 && e.expand) { const auto t = texels(r); for (int y = t.x; y <= t.y; ++y) if (!waited(0, y / 8)) return bad("reads texels that it does not wait for", s, r); }
        if (s == 2) { const auto t = packed(r); for (int y = t.x; y <= t.y; ++y) if (!waited(1, y / 8)) return bad("reads pixels that it does not wait for", s, r); }
        // what it writes over has been read
        if (s < 2) {
            const int from = max(8 * r - ring[s], 0), to = 8 * r + 7 - ring[s], readers = s ? 2 : 1;
            if (to < 0 || (s == 0 && 8 * r >= int(rh))) continue;
            const double rows = s ? 1.0 / 12 : 1.0 / (8.0 * e.post.hi2rnd[1]);
            for (int k = max(int((from - 20) * rows) - 2, 0); k < min(int((to + 20) * rows) + 3, total[readers]); ++k) {
                const auto t = s ? packed(k) : texels(k);
                if (t.x <= to && t.y >= from && !waited(readers, k)) return bad("writes over rows that are still read", s, r);
            }
        }
    }
    return true;
}
int main() {
    for (bool expand : {false, true}) { e.expand = expand;
    for (uint32_t oh = 32; oh <= 8192; oh += oh < 400 ? 7 : oh < 2200 ? 29 : 509)       // (odd ones too)
        for (uint32_t rh = max(oh / 4, 1u); rh <= oh; rh += 1 + (oh - oh / 4) / 31)
            for (int tile : {7, 8, 9, 10}) for (uint32_t grid : {rh, (rh + oh) / 2, oh}) if (!size(oh, rh, tile, grid)) return 1;
    for (uint32_t oh : {720u, 1080u, 1440u, 1600u, 2160u})        // and every render height of the usual outputs
        for (uint32_t rh = oh / 3; rh <= oh; ++rh) if (!size(oh, rh, 9, rh) || !size(oh, rh, 9, oh)) return 1;
    }
    std::printf("%ld\n", checked);
}
"""


@unittest.skipUnless(shutil.which('g++'), 'needs g++')
class WaitTests(unittest.TestCase):
    def check(self, code, least):
        self.assertNotIn('@', re.sub(r'"[^"]*"', '', code))
        run = run_host(code)
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertGreater(int(run.stdout), least)

    def test_layers_wait_for_what_they_read_and_only_for_blocks_that_run(self):
        flow = (ENGINE / 'd3d12/flow.hlsli').read_text(encoding='utf-8')
        words = between(RUNTIME, '            uint32_t flow[8] = {', '            put(e.layerP.Get(), 512 * l + sizeof(MLayerParams)')
        self.check(LAYERS.replace('@FLOW_RANGE@', between(flow, 'int2 flowRange(', 'void flowWait('))
                   .replace('@TOKENS_READ@', between(HELPERS, 'uint32_t tokensRead(', '\n}') + '\n}')
                   .replace('@SHIFTS@', '\n'.join(l for l in RUNTIME.splitlines() if re.match(r'constexpr \w+ (MShift|MScale)\[', l)))
                   .replace('@BLOCKS@', between(RUNTIME, '    uint32_t blockRows(unsigned l) const {', '    // the network without barriers'))
                   .replace('@WORDS@', words), 1000000)

    def test_the_last_stages_wait_for_the_right_rows(self):
        self.assertIn('const int2 origin = int2(p.hi2rnd * float2(int2(16, 8) * int2(group.xy))) - 2, last = p.rndSize - 1;', POST)
        self.assertIn('const int2 base = int2(3 * BLOCK_X / 2, 3 * BLOCK_Y / 2) * int2(group.xy) - 2;', DOWN)
        turns = between(RUNTIME, '    static constexpr uint32_t BandRows', '    uint32_t counters() const')
        line = lambda text, start: next(l for l in text.splitlines() if start in l).strip()
        self.check(TURNS.replace('@POWER@', line(RUNTIME, 'uint32_t powerOf2(uint32_t v)'))
                   .replace('@POST_ROWS@', line(RUNTIME, 'uint32_t postRows(uint32_t high) const'))
                   .replace('@RINGS@', between(turns, '    static constexpr', '    void takeTurns('))
                   .replace('@TOTALS@', line(turns, 'const UINT expandRows'))
                   .replace('@ORDER@', between(turns, '        uint32_t expanded = 0;', '        D3D12_RESOURCE_BARRIER'))
                   .replace('@EXPAND_GONE@', line(FRONT, 'const int gone')).replace('@EXPAND_WAIT@', line(FRONT, 'rowsWait('))
                   .replace('@POST_WAITS@', between(POST, 'const int gone', '        DeviceMemoryBarrier')
                            .replace('#if !PRESET_L', 'if (e.expand)').replace('#endif', ''))
                   .replace('@DOWN_WAIT@', line(DOWN, 'rowsWait(')), 1000000)


if __name__ == '__main__':
    unittest.main()
