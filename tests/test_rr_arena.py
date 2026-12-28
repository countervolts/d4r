"""Preset F's arena on D3D12: stages without a barrier between them never share memory, whichever barriers are kept."""
from pathlib import Path
import os
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / 'engine/d3d12/runtime_rr2_d3d12.inc').read_text(encoding='utf-8')


def between(text, start, end):
    at = text.index(start)
    return text[at:text.index(end, at)]


class RrArenaTests(unittest.TestCase):
    def test_no_region_is_reused_too_early(self):
        templates = (ROOT / 'engine/rr/rr2_templates.py').read_text(encoding='utf-8')
        arena = re.findall(r"'(\w+)': '([\d:,]+)'", between(templates, 'ARENA = {', '\n}'))
        self.assertEqual(len(arena), 16)
        pointers = ',\n'.join('{' + ', '.join('{%s, %s}' % tuple(p.split(':')) for p in regions.split(',')) + '}' for _, regions in arena)
        constants = '\n'.join(re.search(rf'^constexpr [^\n]*\b{name}\b[^;]*;', SOURCE, re.M)[0]
                              for name in ('R2Network', 'R2Dec0B', 'R2Level', 'R2ArenaUnits', 'R2ChainMask'))
        code = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
''' + constants + r'''
using Pointers = std::vector<std::pair<uint32_t, double>>;
struct Stage { Pointers pointers; struct { bool state; } chained; };
struct Model { std::array<Stage, R2Network> stages; };
struct Engine {
    Model &model;
    std::array<bool, R2Network> split{}, chained{};
    std::array<Pointers, R2Network> regions;
    uint32_t arenaUnits = R2ArenaUnits;
''' + between(SOURCE, '    void planChains(bool never)', '    struct Rect\n') + r'''
};
const Pointers given[R2Network] = {
''' + pointers + r'''
};
bool writes(uint32_t offset) { return offset == 32 || offset == 40 || offset == 64 || offset == 72; }
uint32_t units(unsigned stage, uint32_t offset) {
    static const uint32_t channels[] = {32, 64, 96, 128, 160, 160};
    const uint32_t level = R2Level[stage] + (offset == 40 || offset == 72);
    return std::max(1u, (offset == 32 || offset == 40 ? channels[std::min(level, 5u)] * 32 : 256) >> 2 * level);
}
struct Access { unsigned stage; uint32_t at, end; bool write; size_t from; };
void check(const Engine &e) {
    std::vector<Access> all;
    std::map<uint32_t, size_t> latest;
    for (unsigned stage = 0; stage < R2Network; ++stage)
        for (bool write : {false, true})
            for (size_t k = 0; k < given[stage].size(); ++k) {
                const auto [offset, place] = given[stage][k];
                if (writes(offset) != write) continue;
                const uint32_t at = uint32_t(e.regions[stage][k].second);
                if (write) {
                    latest[uint32_t(place)] = all.size();
                    all.push_back({stage, at, at + units(stage, offset), true, all.size()});
                } else {
                    const Access &from = all[latest.at(uint32_t(place))];
                    if (at != from.at) throw std::runtime_error("a stage reads another place than was written");
                    all.push_back({stage, at, from.end, false, latest.at(uint32_t(place))});
                }
            }
    std::array<unsigned, R2Network> chain{};
    for (unsigned stage = 1; stage < R2Network; ++stage) chain[stage] = chain[stage - 1] + !e.chained[stage];
    for (const Access &a : all) {
        if (a.end > e.arenaUnits) throw std::runtime_error("a region ends after the arena");
        for (const Access &b : all) {
            if (!b.write || b.from == a.from || a.at >= b.end || b.at >= a.end) continue;
            // B overwrites A's memory: not beside A, nor between A's writer and A
            if (chain[a.stage] == chain[b.stage]) throw std::runtime_error("stages that run together share memory");
            if (!a.write && all[a.from].stage < b.stage && b.stage < a.stage) throw std::runtime_error("overwritten before it is read");
        }
    }
}
int main(int argc, char **argv) try {
    Model model;
    for (unsigned stage = 0; stage < R2Network; ++stage) model.stages[stage] = {given[stage], {stage < 14}};
    if (argc > 1) { // one mask from the environment, or none
        Engine e{model};
        e.planChains(false);
        check(e);
        std::printf("%u\n", e.arenaUnits);
        return 0;
    }
    for (uint32_t mask = 0; mask < 1u << 13; ++mask) {
        Engine e{model};
        for (unsigned stage = 1; stage < 14; ++stage) e.chained[stage] = mask >> (stage - 1) & 1;
        for (unsigned stage = 0; stage < R2Network; ++stage) e.regions[stage] = given[stage];
        if (mask) e.chainRegions();
        check(e);
    }
} catch (const std::exception &e) { std::printf("%s\n", e.what()); return 1; }
'''
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'arena.exe'
            subprocess.run(['c++', '-O2', '-std=c++20', '-x', 'c++', '-', '-o', str(exe)], input=code, text=True, check=True)
            every = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
            self.assertEqual(every.returncode, 0, every.stdout)

            def size(mask):
                env = {k: v for k, v in os.environ.items() if k != 'D4R_ENGINE_RR_CHAIN'}
                if mask is not None:
                    env['D4R_ENGINE_RR_CHAIN'] = mask
                done = subprocess.run([str(exe), 'one'], capture_output=True, text=True, env=env, timeout=60)
                self.assertEqual(done.returncode, 0, done.stdout)
                return int(done.stdout)
            self.assertEqual(size('0'), 3152)
            self.assertEqual(size('13ffe'), 4699)
            for default in (None, ''):
                self.assertEqual(size(default), 3403)


if __name__ == '__main__':
    unittest.main()
