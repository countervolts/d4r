"""Preset K's network in two parts (k_frame.cpp kTwoParts): the order in which the D3D12 runtime launches the fast set's windows, without barriers."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'engine'
sys.path[:0] = [str(ENGINE)]
import compile_k  # noqa: E402
from test_model import minimal_index  # noqa: E402

RUNTIME, FLOW = ((ENGINE / f'd3d12/{name}').read_text(encoding='utf-8') for name in ('runtime_d3d12.cpp', 'flow.hlsli'))

CHECK = r"""
#include "k_frame.h"
#include <algorithm>
#include <cstdio>
#include <vector>
using std::max; using std::min;
typedef unsigned uint;
struct int2 { int x, y; int2(int a = 0, int b = 0) : x(a), y(b) {} };
int2 operator+(int2 v, int s) { return {v.x + s, v.y + s}; }
int2 operator>>(int2 v, uint s) { return {v.x >> s, v.y >> s}; }
@RANGE@
constexpr uint Phases[d4r::KLayers + 1] = {@PHASES@};       // the dispatches of each layer, and of the output stage
struct Windows {
    uint w = 0, h = 0; std::vector<char> is;
    void clear(uint x, uint y) { w = x; h = y; is.assign(size_t(x) * y, 0); }
    bool all(int2 x, int2 y) const {      // those of x and y that there are
        for (int j = y.x; j <= min(y.y, int(h) - 1); ++j) for (int i = x.x; i <= min(x.y, int(w) - 1); ++i) if (!is[size_t(j) * w + i]) return false;
        return x.x < int(w) && y.x < int(h);
    }
};
long windows = 0;
int check(uint width, uint height, uint frame, bool trim) {
    d4r::Shape shape = d4r::makeKShape(width, height);
    shape.layers = d4r::makeKWindows(shape, frame);
    const auto run = d4r::kLayerGroups(shape, trim);
    const auto& l = shape.layers; constexpr uint Output = d4r::KLayers;
    static Windows launched[d4r::KLayers + 1][3];
    for (uint i = 0; i <= Output; ++i) for (uint p = 0; p < Phases[i]; ++p)
        launched[i][p].clear(i < Output ? run[i][0] : (width + 15) / 16, i < Output ? run[i][1] : (height + 15) / 16);
    for (const d4r::KPiece& p : d4r::kTwoParts(shape, run)) {
        const uint i = p.layer;
        auto failed = [&](const char* why, uint x, uint y) { std::printf("%s: %ux%u frame %u layer %u phase %u window %u %u\n", why, width, height, frame, i, p.phase, x, y); return 1; };
        if (i > Output || p.phase >= Phases[i] || !p.width || !p.height) return failed("no such dispatch", p.x, p.y);
        Windows& own = launched[i][p.phase];
        for (uint y = p.y; y < p.y + p.height; ++y)
            for (uint x = p.x; x < p.x + p.width; ++x, ++windows) {
                if (x >= own.w || y >= own.h) return failed("no such window", x, y);
                if (own.is[size_t(y) * own.w + x]) return failed("launched twice", x, y);
                own.is[size_t(y) * own.w + x] = 1;
                if (p.phase) { if (!launched[i][p.phase - 1].all({int(x), int(x)}, {int(y), int(y)})) return failed("before its own phase", x, y); continue; }
                if (i == 0) continue;
                const Windows& before = launched[i - 1][Phases[i - 1] - 1];
                if (i == Output) { const uint g[2] = {x, y}; const int wx = @WX@, wy = @WY@; if (!before.all({wx, wx}, {wy, wy})) return failed("before the last layer", x, y); continue; }
                const int x0 = 8 * int(x) - l[i].sx, y0 = 8 * int(y) - l[i].sy;
                if (!before.all(flowRange(x0, 8, l[i - 1].sx, l[i].w, i <= 5 ? 1 : 2, 3u), flowRange(y0, 8, l[i - 1].sy, l[i].h, i <= 5 ? 1 : 2, 3u))) return failed("before the last layer", x, y);
                // a decoder also reads the tokens of an encoder, which its windows wait for through those between
                if (i > 5 && !launched[10 - i][Phases[10 - i] - 1].all(flowRange(x0, 8, l[10 - i].sx, l[i].w, 0, 3u), flowRange(y0, 8, l[10 - i].sy, l[i].h, 0, 3u))) return failed("before its encoder", x, y);
            }
    }
    for (uint i = 0; i <= Output; ++i) for (uint p = 0; p < Phases[i]; ++p) for (char c : launched[i][p].is)
        if (!c) { std::printf("never launched: %ux%u frame %u layer %u phase %u\n", width, height, frame, i, p); return 1; }
    return 0;
}
int main() {
    auto pays = [](uint w, uint h) { return d4r::kTwoPartsPay(d4r::makeKShape(w, h), 4096); };
    for (uint w = 256, step; w <= 8192; w += step) {
        bool any = false;
        for (uint h : {256u, 1080u, 1296u, 1440u, 1600u, 1728u, 2160u}) if (pays(w, h)) { any = true; for (uint f = 0; f < 8; ++f) if (check(w, h, f, true)) return 1; }
        step = any ? 16 : 32;
    }
    for (uint h = 256; h <= 8192; h += 8)
        for (uint w : {2304u, 2564u, 3440u}) if (pays(w, h)) for (uint f = 0; f < 8; ++f) if (check(w, h, f, h % 16 == 0)) return 1;
    std::printf("%ld", windows);
    for (auto [w, h] : {@SIZES@}) std::printf(" %d", int(pays(w, h)));
    std::printf(" %d\n", int(d4r::kTwoPartsPay(d4r::makeKShape(2560, 1440), 2048)));
}
"""
PAYS = [(2304, 1296), (2560, 1080), (2560, 1440), (2560, 1600), (2880, 1800), (3072, 1728), (3440, 1440), (3840, 1080), (3840, 1200)]
NOT = [(1920, 1080), (1920, 1200), (2240, 1260), (1440, 2560), (3840, 1600), (3840, 2160), (5120, 1440)]


class TwoPartTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('g++'), 'needs g++')
    def test_every_window_once_and_behind_those_it_waits_for(self):
        index = minimal_index()
        phases = [len(compile_k.deep_parts(name, index[name])) if name in ('enc4', 'dec5', 'dec4') else 1 for name in index] + [1]
        window = re.search(r'return 4u \* \(lastFlags \+ \((.*?)\) \* lastColumns \+ \((.*?)\)\);', (ENGINE / 'd3d12/output_k64.hlsl').read_text(encoding='utf-8'))
        text = CHECK.replace('@RANGE@', re.search(r'^int2 flowRange\(.*?^\}', FLOW, re.M | re.S).group(0)).replace('@PHASES@', ', '.join(map(str, phases)))
        text = text.replace('@WX@', f"int({window.group(2).replace('group.x', 'g[0]')})").replace('@WY@', f"int({window.group(1).replace('group.y', 'g[1]')})")
        text = text.replace('@SIZES@', ', '.join(f'std::pair{{{w}u, {h}u}}' for w, h in PAYS + NOT))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'parts.cpp'
            source.write_text(text)
            subprocess.run(['g++', '-std=c++20', '-O2', '-I', str(ENGINE), str(source), str(ENGINE / 'k_frame.cpp'), '-o', f'{tmp}/parts'], check=True)
            run = subprocess.run([f'{tmp}/parts'], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout)
        windows, *pays = map(int, run.stdout.split())
        self.assertGreater(windows, 10 ** 7)
        self.assertEqual(pays, [1] * len(PAYS) + [0] * len(NOT) + [0])

    def test_every_fast_layer_can_begin_at_any_window(self):
        for name, shared in (('front', 'layer_k_w64.hlsli'), ('w64', 'layer_k_w64.hlsli'), ('back', 'layer_k_w64.hlsli'), ('stream', ''), ('t', ''), ('deep', '')):
            text = (ENGINE / f'd3d12/layer_k_{name}.hlsl').read_text(encoding='utf-8')
            self.assertIn('#define FLOW_PIECES\n', (ENGINE / 'd3d12' / shared).read_text(encoding='utf-8') if shared else text, name)
            self.assertEqual(len(re.findall(r'\+=? flowFrom', text)), 1, name)
        # the package says so, and the runtime asks
        marker = re.search(r"b'D4RCBV(\d+)' if wide", (ENGINE / 'compile_k.py').read_text(encoding='utf-8')).group(1)
        self.assertIn('m.pieces = revision >= 11;', RUNTIME)
        self.assertGreaterEqual(int(marker), 11)
        self.assertIn('m.pieces = m.pieces && !m.exact && m.front[0].state;', RUNTIME)

    def test_the_first_window_is_a_root_constant_beside_the_layer_s_buffer(self):
        self.assertIn('cbuffer FlowPiece : register(b1) { uint2 flowFrom; };', FLOW)
        self.assertIn('root32.Constants = {layerCbv ? 1u : 0u, 0, constants};', RUNTIME)
        self.assertIn('const UINT firstWindow = m.exact ? 0 : 2;', RUNTIME)
        self.assertIn('cbuffer Flow : register(b0) { uint lastFlags, lastColumns, frame, firstGroup; };', (ENGINE / 'd3d12/output_k64.hlsl').read_text(encoding='utf-8'))
        self.assertIn('e.epoch, x | y << 16}', RUNTIME)


if __name__ == '__main__':
    unittest.main()
