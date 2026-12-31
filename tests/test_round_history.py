"""[DLSS] RoundHistory: K, M and L as if the picture that they keep for the next frame were rounded. The store of AMD's driver cuts an
f32 toward zero, as NVIDIA's does; with the setting M's and L's stages for RDNA 4 add half a step of binary16 to the f32's bits
first, and K's choose their tables as with a rounded weight."""
import configparser
from pathlib import Path
import re
import unittest

import numpy as np

from shim_source import definition_body, shim_source
from test_ngx_numbers import run_host

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'engine'
HALF_STEP = 0x1000


def read(name):
    return (ENGINE / name).read_text(encoding='utf-8')


def stored(value, add=0):
    """an f32 as it lies in the history: ADD goes to its bits, the store cuts it to binary16 toward zero"""
    value = (np.asarray(value, np.float32).view(np.uint32) + np.uint32(add)).view(np.float32)
    with np.errstate(over='ignore'):
        half = value.astype(np.float16)                                     # (the nearest)
    over = np.abs(half.astype(np.float32)) > np.abs(value)
    return np.where(over, np.nextafter(half, np.float16(0)), half).astype(np.float64)


class ArithmeticTests(unittest.TestCase):
    def values(self, low, high):
        rng = np.random.default_rng(1)
        bits = np.concatenate([rng.integers(low, high, 200000, dtype=np.uint32), np.arange(low, low + 0x8000, dtype=np.uint32)])
        return np.concatenate([bits, bits | np.uint32(1 << 31)]).view(np.float32)   # both signs

    def test_half_a_step_makes_the_store_round(self):
        value = self.values(0x38800000, 0x477FE000)                         # binary16's normal numbers, 2^-14 to 65504
        exact, step = value.astype(np.float64), 2.0 ** (np.floor(np.log2(np.abs(value.astype(np.float64)))) - 10)
        cut, rounded = stored(value), stored(value, HALF_STEP)
        np.testing.assert_array_equal(np.abs(rounded - exact), np.abs(value.astype(np.float16).astype(np.float64) - exact))
        self.assertAlmostEqual(np.mean((np.abs(cut) - np.abs(exact)) / step), -0.5, delta=0.01)     # what a frame loses
        self.assertAlmostEqual(np.mean((np.abs(rounded) - np.abs(exact)) / step), 0, delta=0.01)

    def test_smaller_numbers_are_never_further_away(self):
        value = self.values(0, 0x38800000)
        exact = value.astype(np.float64)
        self.assertFalse(np.any(np.abs(stored(value, HALF_STEP) - exact) > np.abs(stored(value) - exact)))

    def test_the_ends_stay_what_they_are(self):
        for value in (0.0, 1.0, 65504.0, 65519.0):                          # black, the history's top, binary16's (no infinity)
            self.assertEqual(stored([value], HALF_STEP)[0], min(value, 65504.0))

    def test_a_still_picture_keeps_its_light(self):
        rng = np.random.default_rng(2)
        for add, low, high in ((0, -6.0, -3.0), (HALF_STEP, -0.5, 0.5)):
            history = np.full(4096, 0.3)
            for _ in range(300):                                            # the same light with a frame's noise, a tenth of it new
                history = stored(history + 0.1 * (0.3 + rng.normal(0, 0.01, history.size) - history), add)
            self.assertTrue(low < (history.mean() - 0.3) * 4096 < high, (add, (history.mean() - 0.3) * 4096))     # in steps


class StageTests(unittest.TestCase):
    def test_k_has_no_settled_pixels_as_with_a_rounded_weight(self):
        source, params = read('d3d12/output_k64.hlsl'), read('k_frame.cpp')
        weight, limit = (np.float32(re.search(rf'out\.{name} = ([\d.]+)f;', params).group(1)) for name in ('minAlpha', 'alphaThr'))
        self.assertLess(stored(weight), limit)                              # cut, a settled pixel is found,
        self.assertEqual(stored(weight, HALF_STEP), limit)                  # rounded, it is not
        flag = re.search(r'constexpr uint32_t FrameFlagRoundHistory = (0x\w+);', read('k_frame.h')).group(1)
        self.assertIn(f'const bool settled = p.alphaThr > f343 && (p.flags & {flag}u) == 0u;', source)
        self.assertIn(' + (settled ? 256u : 0u);', source)

    def test_k_changes_that_flag_alone_and_accepts_it(self):
        got = run_host(r'''
#include "k_frame.h"
#include <cstdio>
#include <cstring>
int main() {
    const auto shape = d4r::makeKShape(2560, 1440);
    d4r::FrameSettings s; s.renderWidth = 1280; s.renderHeight = 720; s.strict = true;
    const auto off = d4r::makeKFrameParams(shape, s);
    s.roundHistory = true;
    auto on = d4r::makeKFrameParams(shape, s);
    d4r::validateKFrame(shape, d4r::KModelData{}, on.input, on.output, nullptr, true);      // throws where it refuses a frame
    std::printf("flags %u %u\n", off.output.flags & d4r::FrameFlagRoundHistory, on.output.flags ^ off.output.flags);
    on.output.flags = off.output.flags;
    std::printf("rest %d\n", std::memcmp(&on, &off, sizeof on));
}
''', ENGINE / 'k_frame.cpp')
        self.assertEqual((got['flags'], got['rest']), ([0, HALF_STEP], [0]))

    def test_m_and_l_read_the_block_that_the_runtime_writes(self):
        runtime = read('d3d12/runtime_m_d3d12.cpp')
        self.assertIn('s.roundHistory ? 0x1000u : 0u};', runtime)
        block = re.search(r'struct MPostParams \{(.*?)\n\};', runtime, re.S).group(1)
        self.assertRegex(block, r'uint32_t historyUp;\s*(//.*)?$')
        sizes = {'int2': 8, 'float2': 8, 'float': 4, 'uint': 4}
        for name in ('post_m64.hlsl', 'post_x64.hlsl'):
            source = read('d3d12/' + name)
            fields = re.findall(r'^\s*(int2|float2|float|uint) ([\w, ]+);', re.search(r'struct PostParams \{(.*?)\n\};', source, re.S).group(1), re.M)
            self.assertEqual(fields[-1], ('uint', 'historyUp'), name)
            self.assertIn(f'sizeof(MPostParams) == {sum(sizes[kind] * len(names.split(",")) for kind, names in fields)}', runtime, name)
            self.assertRegex(source, r'histOut\[pix\] = float4\(asfloat\(asuint\(\w+\(outA(\[r\])?\)\) \+ p\.historyUp\), 0\.0\);', name)


class SettingTests(unittest.TestCase):
    def test_off_by_default_and_prefer_accuracy_wins(self):
        shim = shim_source(ROOT)
        ini = configparser.ConfigParser(inline_comment_prefixes=(';',))
        ini.read(ROOT / 'packaging/d4r.ini', encoding='utf-8')
        self.assertFalse(ini.getboolean('DLSS', 'RoundHistory'))
        self.assertIn('portable_set("D4R_ENGINE_ROUND_HISTORY", ini_flag(ini, "dlss", "RoundHistory", 0) ? "1" : "0");', shim)
        self.assertIn('env_uint("D4R_ENGINE_ROUND_HISTORY", 0) != 0 && env_uint("D4R_PREFER_ACCURACY", 0) == 0;',
                      definition_body(shim, 'static bool round_history('))

    def test_only_the_stages_that_have_it_are_asked(self):
        shim = shim_source(ROOT)
        self.assertIn('s.roundHistory = model->has64Lanes() && round_history();', shim)
        strict = shim[shim.index('if (model->strict())'):]
        self.assertIn('game.settings.roundHistory = round_history();', strict[:strict.index('\n    }')])


if __name__ == '__main__':
    unittest.main()
