#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace d4r {
// Keep borrowed descriptors alive for recorded GPU work. Once their budget is exhausted, the adapter copies every
// input and output through stable images. Eight optional inputs leave at most 256 further descriptor combinations.
inline constexpr size_t kRRDirectBindings = 16;
inline constexpr size_t kRROptionalBindings = 1u << 8;
inline constexpr size_t kRRMaxBindings = kRRDirectBindings + kRROptionalBindings;

template<class View> class RRBindingCache {
public:
    using Views = std::array<View, 16>; // colour, motion, depth, twelve guides, output; null means copied/absent
    // layoutMask records the descriptor layout of each borrowed view (bit i: non-GENERAL, e.g. SHADER_READ_ONLY_OPTIMAL):
    // the same views in different layouts need different descriptor sets, so they count as distinct combinations.
    bool useCopies(const Views& views, uint8_t optionalMask, uint32_t layoutMask = 0) {
        if (copyAll) return true;
        for (size_t i = 0; i < count; ++i)
            if (combinations[i].views == views && combinations[i].optionalMask == optionalMask &&
                combinations[i].layoutMask == layoutMask) return false;
        if (count == combinations.size()) {
            copyAll = true;
            return true;
        }
        combinations[count++] = {views, optionalMask, layoutMask};
        return false;
    }
private:
    struct Combination { Views views{}; uint8_t optionalMask = 0; uint32_t layoutMask = 0; };
    std::array<Combination, kRRDirectBindings> combinations{};
    size_t count = 0;
    bool copyAll = false;
};
} // namespace d4r
