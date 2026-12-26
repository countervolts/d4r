#pragma once
#include <algorithm>
#include <cstdint>
namespace d4r {
// The pictures of presets M and L at an output size, as NVIDIA's constants have them (60 sizes, 2026-12-26). The reconstruction is
// 1.5 times the output, rounded up. Its half-resolution image has a texel for every pair begun, and is sampled as if the last
// pair were whole. So does the downsample with the output, whose pixels it makes two at a time.
struct MSizes {
    uint32_t hiW, hiH, halfW, halfH, evenW, evenH;
    MSizes(uint32_t outputW, uint32_t outputH)
        : hiW((3 * outputW + 1) / 2), hiH((3 * outputH + 1) / 2), halfW((hiW + 1) / 2), halfH((hiH + 1) / 2), evenW((outputW + 1) / 2 * 2),
          evenH((outputH + 1) / 2 * 2) {}
};
// The width or height of the render size that NVIDIA's preset M makes its buffers for when a frame is larger than they are, which
// also is the grid its network runs on. It makes new ones at most four times: `growth` counts from 1, with a first frame above the
// size the feature was created with as one of them. First they fit the frame, then at least four, five and six sixths of the
// output (120 random sequences, 2026-12-26). Each time the history starts anew.
inline uint32_t grownCapacity(uint32_t output, uint32_t render, uint32_t growth) {
    return growth < 2 ? render : std::max(render, (output * std::min(growth + 2, 6u) + 5) / 6);
}
} // namespace d4r
