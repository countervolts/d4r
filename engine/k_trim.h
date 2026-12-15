// Preset K's trimmed dispatch grid, shared by the vkhip network and the HIP one.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace d4r {
// The windows of each layer (x, y group counts) the frame's results depend on: engine/runtime.cpp's kLayerGroups
// (the same rule, kept identical): nothing reads the windows that only cover the padded token grid's rows and
// columns past the output, so they are not launched. w/h/sx/sy per layer, out = output width or height.
inline void trimmedGroups(const int32_t (&size)[2][11], const int32_t (&shift)[2][11], const uint32_t (&out)[2],
                   uint32_t (&groups)[2][11]) {
    auto mirror = [](int v, int n) { v = std::abs(v); return std::min(v, 2 * n - 2 - v); };
    auto tdiv2 = [](int v) { return v < 0 ? -(-v / 2) : v / 2; };
    for (unsigned a = 0; a < 2; ++a) {
        auto full = [&](unsigned i) { return uint32_t(size[a][i] + shift[a][i] + 7) / 8; };
        for (unsigned i = 0; i < 11; ++i) groups[a][i] = full(i);
        auto windows = [&](unsigned i, int n) { return std::clamp(uint32_t(n + shift[a][i] + 7) / 8, 1u, full(i)); };
        auto reads = [&](unsigned i, bool half) {
            int last = 0;
            for (int w = 0; w < int(groups[a][i]); ++w)
                for (int t = 0; t < (half ? 4 : 8); ++t) {
                    const int origin = 8 * w - shift[a][i];
                    last = std::max(last, half ? mirror(tdiv2(origin) + t, size[a][i] / 2) : mirror(origin + t, size[a][i]));
                }
            return last + 1;
        };
        int need = std::min(size[a][10], int(out[a] + 3) / 4 + 2), skip[5] = {};
        for (unsigned i = 10; i >= 6; --i) {
            groups[a][i] = windows(i, need);
            skip[10 - i] = reads(i, false);
            need = reads(i, true);
        }
        groups[a][5] = windows(5, need);
        int merged = reads(5, false);
        for (int i = 4; i >= 0; --i) {
            groups[a][i] = windows(unsigned(i), std::max(skip[i], 2 * merged));
            merged = reads(unsigned(i), false);
        }
    }
}
} // namespace d4r
