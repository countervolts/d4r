"""Preset F on D3D12: the runtime leaves out the windows in the padding behind the picture. One that another window waits for, and that
never runs, would cost 26 ms and give wrong pixels. The counts are taken from the runtime's own text and tried for every kind of size."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ENGINE = Path(__file__).resolve().parents[1] / 'engine'
RUNTIME, HELPERS, FLOW, WINDOW = ((ENGINE / 'd3d12' / name).read_text(encoding='utf-8') for name in ('runtime_rr2_d3d12.inc', 'runtime_helpers.h', 'flow.hlsli', 'rr64.hlsli'))
CODE = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
using std::abs; using std::max; using std::min; using uint = unsigned;
struct int2 { int x, y; int2(int a, int b) : x(a), y(b) {} };
int2 operator+(int2 v, int s) { return {v.x + s, v.y + s}; }
int2 operator>>(int2 v, uint s) { return {v.x >> s, v.y >> s}; }
@CUTS@
struct Engine {
    struct { struct { uint32_t group; } stages[R2Network]; } model;
    uint32_t w0, h0, rw, rh;
@WINDOWS@
} e;
long checked = 0;
bool axis(int grid, int render, uint32_t frame, int at) {
    int all[R2Network], run[R2Network], written[R2Network];        // the windows of a stage, those that run, and the tokens they write
    for (unsigned s = 0; s < R2Network; ++s) {
        const auto count = e.windowsOf(s, frame);
        const int size = grid >> R2Level[s], shift = r2Shift(s, frame) >> at & 0xffff, group = at ? 1 : e.model.stages[s].group;
        all[s] = (size + shift + 7) / 8;
        run[s] = min((int(at ? count.second : count.first) + group - 1) / group * group, all[s]);
        written[s] = min(8 * run[s] - shift, size);
        if (s == 0) continue;
        const int from = R2Level[s - 1], to = R2Level[s], before = r2Shift(s - 1, frame) >> at & 0xffff, mode = from < to ? 1 : from > to ? 2 : 0;
        bool good = s > R2Enc5 || run[s] == all[s];
        for (int w = 0; w < run[s]; ++w) {
            const int2 waits = flowRange(8 * w - shift, 8, before, size, mode, 3u);
            good = good && waits.x >= 0 && waits.y < run[s - 1];
            for (int t = 8 * w - shift; t < 8 * w - shift + 8; ++t, ++checked) {
                const int token = mode == 2 ? mirror(t >> 1, size / 2) : mirror(t, size), first = mode == 1 ? 2 * token : token, last = mode == 1 ? first + 1 : token;
                good = good && last < written[s - 1] && (first + before) >> 3 >= waits.x && (last + before) >> 3 <= waits.y;
            }
        }
        // a decoder's second stage also reads the guide of the level below it, bilinearly
        if (s > R2Enc5 && mode == 0) good = good && min(written[s] / 2, size / 2 - 1) < written[s == R2Enc5 + 2 ? R2Enc5 : s - 2];
        if (!good) { std::printf("stage %u, %d of %d pixels, frame %u: %d of %d windows\n", s, render, grid, frame, run[s], all[s]); return false; }
    }
    return written[R2Dec0B] >= render;
}
int main() {
    for (uint32_t grid = 64; grid <= 8192; grid += 32)
        for (uint32_t padding : {0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 24, 30, 31})
            for (uint32_t group : {1, 2, 3}) for (uint32_t frame : {0, 1}) {
                e.w0 = e.h0 = grid; e.rw = e.rh = grid - padding;
                for (auto &s : e.model.stages) s.group = group;
                if (!axis(grid, e.rw, frame, 0) || !axis(grid, e.rh, frame, 16)) return 1;
            }
    std::printf("%ld\n", checked);
}
"""


def between(text, start, end):
    at = text.index(start)
    return text[at:text.index(end, at)]


@unittest.skipUnless(shutil.which('g++'), 'needs g++')
class WindowTests(unittest.TestCase):
    def test_what_runs_reads_and_waits_for_what_runs(self):
        cuts = [re.search(rf'^constexpr [^\n]*\b{name}\b[^;]*;', RUNTIME, re.M)[0] for name in ('R2Network', 'R2Dec0B', 'R2Level')]
        cuts += [between(RUNTIME, 'uint32_t r2Shift(', '\n}') + '\n}', between(HELPERS, 'uint32_t tokensRead(', '\n}') + '\n}', between(FLOW, 'int2 flowRange(', 'void flowWait('), re.search(r'^int mirror\(.*$', WINDOW, re.M)[0]]
        code = CODE.replace('@CUTS@', '\n'.join(cuts)).replace('@WINDOWS@', between(RUNTIME, '    std::pair<uint32_t, uint32_t> windowsOf(', '    uint32_t tileSlot('))
        with tempfile.TemporaryDirectory() as tmp:
            source, exe = Path(tmp) / 'windows.cpp', Path(tmp) / 'windows.exe'
            source.write_text(code, encoding='utf-8')
            subprocess.run(['g++', '-std=c++20', '-O2', str(source), '-o', str(exe)], check=True)
            run = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertGreater(int(run.stdout), 1000000)


if __name__ == '__main__':
    unittest.main()
