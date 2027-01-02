"""Preset K's reconstruction tables in the form that d3d12/output_k64.hlsl reads (k_frame.cpp kPreparedTables)."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'engine'
SHADER, RUNTIME = ((ENGINE / f'd3d12/{name}').read_text(encoding='utf-8') for name in ('output_k64.hlsl', 'runtime_d3d12.cpp'))

# Kernels of every shape, in the shader's arithmetic: one rounding to binary16 a step, at random pixels, places and ratios of each table
CHECK = r"""
#include "k_frame.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
double half(double v) {
    if (v == 0) return v;
    const double place = std::ldexp(1.0, std::max(std::ilogb(v), -14) - 10);
    return std::nearbyint(v / place) * place;
}
uint16_t bits(double v) {           // (of a number that is one)
    const int e = v == 0 ? -14 : std::max(std::ilogb(v), -14);
    return uint16_t((std::signbit(v) ? 0x8000 : 0) | (((e + 14) << 10) + int(std::ldexp(std::abs(v), 10 - e))));
}
double number(uint16_t h) { const double v = h & 0x7C00 ? std::ldexp(1024.0 + (h & 1023), (h >> 10 & 31) - 25) : std::ldexp(double(h & 1023), -24); return h & 0x8000 ? -v : v; }
double mad(double a, double b, double c) { return half(a * b + c); }
std::mt19937 random32(20270102);
double any(double a, double b) { return a + (b - a) * (random32() / 4294967296.0); }
double size(double a, double b) { return std::exp(any(std::log(a), std::log(b))); }
int main() {
    std::vector<char> model(d4r::KTableBytes * d4r::KTableCount);
    for (size_t at = 0; at < model.size(); at += 16) {
        // along a row the exponent falls by -e1 a squared texel from its peak, from row to row by `down`
        const double e1 = half(-size(0.5, 400)), lean = any(-1, 1), down = -size(0.25, 400), e2 = half(-2 * e1 * lean);
        const uint16_t h[8] = {bits(half(1.001 * (down + 0.25 * e2 * e2 / e1))), bits(e1), bits(e2), bits(half(std::clamp(lean + any(-0.3, 0.3), -1.0, 1.0))),
                               uint16_t(random32() & 1), bits(half(any(0, 2))), bits(half(any(0, 2))), 0};
        std::memcpy(model.data() + at, h, 16);
    }
    const auto own = d4r::kPreparedTables(model);
    if (own.size() != model.size()) return std::puts("another size"), 1;
    long long two = 0, timid = 0, checked = 0;
    for (size_t at = 0; at < own.size(); at += 16) {
        uint16_t m[8], h[8]; std::memcpy(m, model.data() + at, 16); std::memcpy(h, own.data() + at, 16);
        const double e1 = number(h[0]), e0 = number(h[1]), e2 = number(h[2]), slope = number(h[3]), lean = number(h[7]);
        if (h[0] != m[1] || h[1] != m[0] || h[2] != m[2] || h[3] != m[3] || h[4] != 16 * m[4] || (h[5] & 0x7FFF) != m[5] || h[6] != m[6] || lean != half(-0.5 * e2 / e1)) return std::puts("another entry"), 1;
        const bool pair = !(h[5] & 0x8000);
        const double table = double(at / d4r::KTableBytes), least = std::max(@LEAST@, 1.0);
        const double clear = 1 - (0.25 / least + 0.03) * (1 + std::abs(lean));
        two += pair; timid += !pair && clear > 0.56 && -e1 * clear * clear > 25;
        for (int n = 0; n < 12; ++n, ++checked) {
            const double ratio = n % 3 ? least + any(0, 6.0 / 28) : 0.5 / @FITS@ * least, step = 0.5 / ratio;      // (in every third the least that `fits` lets through)
            double at2[2][2], own1[2];      // the sub-pixels' and the pixel's place, across the rows of taps and along them
            for (int a = 0; a < 2; ++a) {
                const double pixel = random32() % 16 + 0.5; double from = any(2.5, 4.5);
                // (in half of them the peak of some row lies on a tap, or just beside it, and the third tap as near to it as it can)
                if (a && n % 2) { const double peak = 2 * pixel * step + from + lean * (std::floor(own1[0]) - 1 + random32() % 4 - own1[0]); from += std::nearbyint(peak) - peak + any(-0.02, 0.02); }
                for (int s = 0; s < 2; ++s) at2[a][s] = half((2 * pixel - 0.5 + s) * step + from);
                own1[a] = half(2 * pixel * step + from);
            }
            const double row0 = std::floor(own1[0]) - 1, ridge = e2 * lean + @RIDGE@ * e0;
            double along = mad(half(row0 - own1[0]), slope, own1[1]), best[4], rest[4];
            std::fill(best, best + 4, -1e9); std::fill(rest, rest + 4, -1e9);
            for (int r = 0; r < 4; ++r, along = half(along + slope)) {
                const double row = row0 + r, first = std::nearbyint(along) - 1;
                const int past = mad(half(row - own1[0]), lean, half(own1[1] - first)) > 1, left = past ? 0 : 2;
                const double d = r ? half(row - at2[0][1]) : half(at2[0][0] - row), bound = d * d * ridge;       // (the nearer sub-pixel's, twice)
                for (int s = 0; s < 4; ++s) {
                    const double dA = half(row - at2[0][s >> 1]), across = half(dA * e2), square = half(half(dA * dA) * e0);
                    double dB = half(first - at2[1][s & 1]), line = mad(dB, across, square);
                    for (int tap = 0; tap < 3; ++tap) {
                        if (tap) { dB = half(dB + 1); line = half(line + across); }
                        const double e = mad(half(dB * dB), e1, line);
                        best[s] = std::max(best[s], e);
                        if (!pair || tap != left) rest[s] = std::max(rest[s], e);
                        else if (e >= -24) return std::printf("a tap that weighs something is left out: entry %zu, ratio %f, exponent %f\n", at / 16, ratio, e), 1;
                        if ((r == 0 || r == 3) && 2 * e > bound) return std::printf("row %d above its bound: entry %zu, %f > %f\n", r, at / 16, 2 * e, bound), 1;
                    }
                }
            }
            for (int s = 0; s < 4; ++s) if (rest[s] < best[s]) return std::printf("a strongest tap is left out: entry %zu, ratio %f\n", at / 16, ratio), 1;
        }
    }
    // what the stage could not work with
    int refused = 0;
    for (auto [k, v] : {std::pair<int, uint16_t>{0, 0x3C00}, {1, 0}, {2, 0x7000}, {3, 0x7E00}, {4, 2}, {5, 0xBC00}, {6, 0x7C00}}) {
        auto other = model; std::memcpy(other.data() + 16 * 777 + 2 * k, &v, 2);
        try { d4r::kPreparedTables(other); } catch (const std::exception&) { ++refused; }
    }
    std::printf("%lld %lld %lld %d\n", checked, two, timid, refused);
}
"""


class TableTests(unittest.TestCase):
    def one(self, pattern, text):
        found = re.findall(pattern, text)
        self.assertEqual(len(found), 1, pattern)
        return found[0]

    @unittest.skipUnless(shutil.which('g++'), 'needs g++')
    def test_two_taps_only_where_the_third_weighs_nothing(self):
        number = lambda text: text.replace('float((p.flags >> 8) & 15u)', 'table')
        least = number(self.one(r'const float leastRatio = max\(mad\((.*?), 1\.0\);', SHADER)).rstrip(')')
        table, by, plus = (part.strip() for part in least.split(','))
        text = CHECK.replace('@LEAST@', f'{table} * {by} + {plus}')
        text = text.replace('@FITS@', self.one(r'const bool fits = max\(p\.sub2rnd\.x, p\.sub2rnd\.y\) \* leastRatio <= (0\.\d+);', SHADER))
        text = text.replace('@RIDGE@', self.one(r'ridge = mad\(float\(e2\), float\(k\.lean\), ([\d.]+) \* float\(e0\)\);', SHADER))
        self.assertNotIn('@', text)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'tables.cpp'
            source.write_text(text)
            subprocess.run(['g++', '-std=c++20', '-O2', '-I', str(ENGINE), str(source), str(ENGINE / 'k_frame.cpp'), '-o', f'{tmp}/tables'], check=True)
            run = subprocess.run([f'{tmp}/tables'], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout)
        checked, two, timid, refused = map(int, run.stdout.split())
        self.assertEqual(checked, 12 * 16 * 2048)
        self.assertGreater(two, 16 * 2048 // 5)     # (or the test would say nothing)
        self.assertEqual((timid, refused), (0, 7))

    def test_the_package_and_the_runtime_agree_on_the_form(self):
        marker = int(self.one(r"b'D4RCBV(\d+)' if wide", (ENGINE / 'compile_k.py').read_text(encoding='utf-8')))
        since = int(self.one(r'if \(revision >= (\d+)\) \{\s+const auto prepared = kPreparedTables\(m\.data\.lut\);', RUNTIME))
        self.assertGreaterEqual(marker, since)
        self.assertEqual(int(self.one(r'revision < 1 \|\| revision > (\d+)\)', RUNTIME)), marker)
        # output_k*_h40, for an external network's head, is output_k.comp and reads the model's own tables
        self.assertIn('bufferView(so + 11, model.lut.Get(), ou[11], external ? 0 : model.tablesAt);', RUNTIME)


if __name__ == '__main__':
    unittest.main()
