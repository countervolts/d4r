// The compact K head (dec0 built with PWIN_HEAD32): of the ten channels of each of a token's four sub-blocks the output
// stage reads 0, 1 and 9 and the token feature 3 to 7, so the layer computes and stores those eight, 32 values per
// token in the order {0, 1, 3, 4, 5, 6, 7, 9} per sub-block. This packs the layer's head bias (48 halves at `at`) and
// weights (after them: three N tiles of `kt` 512-byte fragments, logical B[k][n] at frag(k, n)) into that order, in
// place: 32 halves of bias, then two N tiles.
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
namespace d4r {
inline bool compactHeadWeights(uint8_t* weights, uint64_t bytes, uint32_t at, uint32_t kt) {
    const uint64_t old = 96 + 3ull * kt * 512;
    if (!kt || at > bytes || old > bytes - at) return false;
    const std::vector<uint8_t> src(weights + at, weights + at + old);
    auto frag = [](uint32_t k, uint32_t n) { return 64 * (n & 7) + 16 * ((k & 7) >> 1) + 8 * (n >> 3) + 4 * (k >> 3) + 2 * (k & 1); };
    static constexpr uint32_t keep[8] = {0, 1, 3, 4, 5, 6, 7, 9};
    uint8_t* dst = weights + at;
    for (uint32_t j = 0; j < 32; ++j) {
        const uint32_t o = j / 8 * 10 + keep[j % 8];
        std::memcpy(dst + 2 * j, src.data() + 2 * o, 2);
        for (uint32_t ks = 0; ks < kt; ++ks)
            for (uint32_t k = 0; k < 16; ++k)
                std::memcpy(dst + 64 + 512ull * ks + 512ull * kt * (j / 16) + frag(k, j % 16),
                            src.data() + 96 + 512ull * ks + 512ull * kt * (o / 16) + frag(k, o % 16), 2);
    }
    return true;
}
} // namespace d4r
