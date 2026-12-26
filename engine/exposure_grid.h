// The grid NVIDIA measures the exposure on, in every preset (its luma kernel's launches at 200 pairs of sizes, 2026-12-26):
// half the output, or half the render size where that is less than a share of the output on either axis. The share depends on
// the quality mode (NGX's PerfQualityValue) the feature was created with, not on its sizes: 0.49, 0.97 for DLAA (5), and Ultra
// Performance (3) always takes the render size. Never fewer than 256 samples a side. (Within 0.0003 of a share, where no mode's
// sizes are, NVIDIA's choice changes from size to size.)
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>

namespace d4r {
inline std::array<uint32_t, 2> exposureGrid(uint32_t renderWidth, uint32_t renderHeight, uint32_t outputWidth, uint32_t outputHeight, int quality = 2) {
    const float share = quality == 5 ? .97f : .49f;
    const bool fromRender = quality == 3 || float(renderWidth) * (1.f / float(outputWidth)) < share || float(renderHeight) * (1.f / float(outputHeight)) < share;
    return {std::max((fromRender ? renderWidth : outputWidth) / 2, 256u), std::max((fromRender ? renderHeight : outputHeight) / 2, 256u)};
}
// The most groups of 32x32 samples it takes at an output size, whatever the frames' render size.
inline uint64_t exposureBlocks(uint32_t outputWidth, uint32_t outputHeight) {
    return uint64_t((std::max(outputWidth / 2, 256u) + 31) / 32) * ((std::max(outputHeight / 2, 256u) + 31) / 32);
}
} // namespace d4r
