#pragma once
#include <cstddef>
#include <utility>
#include <vector>

namespace d4r {
// K, M and L cache their descriptor sets per combination of borrowed views. Before a view is destroyed, every
// combination that names it leaves the cache: the driver may hand its handle out again for another texture, which must
// not find the old sets. The caller has seen all frames that used the view complete, so the sets are free to rewrite.
template<class Binding, class View>
void recycleBindings(std::vector<Binding>& bindings, std::vector<Binding>& spare, View view) {
    if (!view) return;
    for (std::size_t i = 0; i < bindings.size();) {
        const auto& images = bindings[i].images;
        if (images.color != view && images.motion != view && images.depth != view && images.exposure != view &&
            bindings[i].finalOutput.view != view) {
            ++i;
            continue;
        }
        spare.push_back(std::move(bindings[i]));
        bindings.erase(bindings.begin() + static_cast<std::ptrdiff_t>(i));
    }
}
} // namespace d4r
