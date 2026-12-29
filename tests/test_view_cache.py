"""The game's textures as K, M and L borrow them: which views leave the cache, when, and what happens to their descriptor sets."""
import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def run(source):
    with tempfile.TemporaryDirectory() as folder:
        code, binary = pathlib.Path(folder, 'test.cpp'), pathlib.Path(folder, 'test')
        code.write_text(source)
        subprocess.run(['c++', '-std=c++20', '-Wall', '-Wextra', '-Werror', '-I', ROOT, code, '-o', binary], check=True)
        subprocess.run([binary], check=True)


class ViewCacheTest(unittest.TestCase):
    def test_views_leave_only_when_idle(self):
        run(r'''
#undef NDEBUG
#include "tools/d4r_view_cache.h"
#include <cassert>
#include <deque>
#include <set>
#include <vector>
struct View { uint64_t bytes = 0; uint32_t lastFrame = 0; int id = 0, holds = 0; bool idle() const { return holds == 0; } };
using Cache = D4rViewCache<View>;
constexpr uint64_t MB = 1024 * 1024;
std::vector<int> dropped;
auto drop = [](Cache::Pointer view) { assert(view->idle()); dropped.push_back(view->id); };
View* add(Cache& cache, int id, uint64_t bytes, uint32_t frame) {
    Cache::Pointer view(new View{bytes, frame, id, 0});
    return cache.add(std::move(view));
}
int main() {
    {   // a game that replaces four textures every frame, with three frames in flight, never runs out
        Cache cache; std::deque<std::vector<View*>> flight; int id = 0;
        for (uint32_t frame = 1; frame <= 5000; ++frame) {
            if (flight.size() == 3) { for (View* view : flight.front()) --view->holds; flight.pop_front(); }
            std::vector<View*> now;
            cache.trim(frame, drop);
            for (int k = 0; k < 4; ++k) {
                assert(cache.reserve(30 * MB, frame, true, drop));
                View* view = add(cache, ++id, 30 * MB, frame); ++view->holds; now.push_back(view);
            }
            flight.push_back(now);
            assert(cache.bytes() <= Cache::kBytes && cache.size() <= Cache::kViews);
        }
        // room goes to the longest unused first, each once
        for (size_t i = 0; i < dropped.size(); ++i) assert(dropped[i] == int(i) + 1);
        dropped.clear();
    }
    {   // without permission to drop (E/F, Ray Reconstruction) the cache fills and stays full
        Cache cache;
        for (int i = 0; i < 17; ++i) { assert(cache.reserve(30 * MB, 1, false, drop)); add(cache, i, 30 * MB, 1); }
        assert(!cache.reserve(30 * MB, 9999, false, drop) && dropped.empty() && cache.size() == 17);
        // views the GPU may still read stay, as do this frame's
        for (int i = 0; i < 17; ++i) cache.find([&](View& v) { return v.id == i; })->holds = 1;
        assert(!cache.reserve(30 * MB, 9999, true, drop) && cache.trim(9999, drop) == 0 && dropped.empty());
        View* five = cache.find([](View& v) { return v.id == 5; }); five->holds = 0; five->lastFrame = 9999;
        assert(!cache.reserve(30 * MB, 9999, true, drop) && dropped.empty());
        assert(cache.reserve(30 * MB, 10000, true, drop) && dropped == std::vector<int>{5});
        dropped.clear();
    }
    {   // unused views go after kIdleFrames without any pressure; used ones and a texture over the budget change nothing
        Cache cache; add(cache, 1, 8 * MB, 10); View* used = add(cache, 2, 8 * MB, 10);
        assert(cache.trim(10 + Cache::kIdleFrames, drop) == 0);
        used->lastFrame = 11 + Cache::kIdleFrames;
        assert(cache.trim(11 + Cache::kIdleFrames, drop) == 1 && dropped == std::vector<int>{1} && cache.bytes() == 8 * MB);
        assert(!cache.reserve(Cache::kBytes + 1, 500, true, drop) && cache.size() == 1);
        dropped.clear();
    }
    {   // tiny views have a budget of their own, and make room among themselves only
        Cache cache; add(cache, 0, 8 * MB, 1);
        for (int i = 1; i <= int(Cache::kTinyViews); ++i) { assert(cache.reserve(4, 2, true, drop)); add(cache, i, 4, i == 7 ? 1 : 2); }
        assert(cache.bytes() == 8 * MB && cache.reserve(4, 3, true, drop) && dropped == std::vector<int>{7});
        dropped.clear();
    }
    {   // the frame counter may wrap
        Cache cache; add(cache, 1, 8 * MB, 0xFFFFFFF0u);
        assert(cache.trim(5, drop) == 0 && cache.trim(200, drop) == 1);
    }
}
''')

    def test_sets_of_a_dropped_view_are_recycled(self):
        run(r'''
#undef NDEBUG
#include "engine/view_bindings.h"
#include <cassert>
struct Images { int color, motion, depth, exposure; };
struct Output { int view; };
struct Binding { Images images; Output finalOutput; int sets; };
int main() {
    std::vector<Binding> bindings{{{1, 2, 3, 0}, {4}, 100}, {{5, 2, 3, 0}, {4}, 101}, {{5, 6, 7, 8}, {9}, 102}}, spare;
    d4r::recycleBindings(bindings, spare, 0);                    // an absent view names nothing
    assert(bindings.size() == 3 && spare.empty());
    d4r::recycleBindings(bindings, spare, 2);                    // shared by two combinations
    assert(bindings.size() == 1 && bindings[0].sets == 102 && spare.size() == 2 && spare[0].sets == 100 && spare[1].sets == 101);
    for (int view : {5, 6, 7, 8, 9}) {                           // every role counts
        std::vector<Binding> one{bindings[0]}, freed;
        d4r::recycleBindings(one, freed, view);
        assert(one.empty() && freed.size() == 1);
    }
    d4r::recycleBindings(bindings, spare, 42);
    assert(bindings.size() == 1);
}
''')


if __name__ == '__main__':
    unittest.main()
