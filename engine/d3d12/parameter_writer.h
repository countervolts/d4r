// A frame's parameter blocks, copied from a slot of a ring in system memory. WriteBufferImmediate, a packet a word, takes
// 50 ns a word on RDNA 4 (preset K's 187: 9 of a frame's 790 us); a copy takes that for a whole block.
// Every recorded frame has a slot of its own, so frames may be recorded while earlier ones are queued: up to Slots - 1.
#pragma once
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <d3d12.h>
#include <wrl/client.h>

namespace d4r::dx {
class ParameterWriter {
  public:
    // What a block holds between the frame's values: one copy covers all from its first value to its last
    void known(ID3D12Resource* target, UINT64 offset, const void* data, size_t bytes) {
        auto& b = block(target);
        if (b.bytes.size() < offset + bytes) b.bytes.resize(size_t(offset) + bytes);
        std::memcpy(b.bytes.data() + offset, data, bytes);
    }
    void put(ID3D12Resource* target, UINT64 offset, const void* data, size_t bytes) {
        known(target, offset, data, bytes);
        auto& b = block(target);
        b.first = std::min(b.first, offset); b.last = std::max(b.last, offset + bytes);
    }
    // Copies what was put since the last call. The targets are in the state COPY_DEST.
    void record(ID3D12GraphicsCommandList* list) {
        UINT64 need = 0;
        for (const auto& b : blocks) if (b.last) need += aligned(b.last - b.first);
        if (!need) return;
        if (need > slotBytes) grow(list, need);
        slot = (slot + 1) % Slots;
        UINT64 at = slot * slotBytes;
        for (auto& b : blocks) {
            if (!b.last) continue;
            std::memcpy(mapped + at, b.bytes.data() + b.first, size_t(b.last - b.first));
            list->CopyBufferRegion(b.target, b.first, ring.Get(), at, b.last - b.first);
            at += aligned(b.last - b.first);
            b.first = UINT64_MAX; b.last = 0;
        }
    }

  private:
    static constexpr UINT Slots = 64;
    struct Block { ID3D12Resource* target; std::vector<char> bytes; UINT64 first = UINT64_MAX, last = 0; };
    std::vector<Block> blocks;
    std::vector<Microsoft::WRL::ComPtr<ID3D12Resource>> outgrown;      // queued frames may read them
    Microsoft::WRL::ComPtr<ID3D12Resource> ring;
    char* mapped = nullptr;
    UINT64 slotBytes = 0;
    UINT slot = 0;

    static UINT64 aligned(UINT64 bytes) { return (bytes + 15) / 16 * 16; }
    Block& block(ID3D12Resource* target) {
        for (auto& b : blocks) if (b.target == target) return b;
        blocks.push_back({target, {}});
        return blocks.back();
    }
    void grow(ID3D12GraphicsCommandList* list, UINT64 need) {
        Microsoft::WRL::ComPtr<ID3D12Device> device;
        if (FAILED(list->GetDevice(IID_PPV_ARGS(&device)))) throw std::runtime_error("the command list's device");
        if (ring) outgrown.push_back(ring);
        slotBytes = (need + 1023) / 1024 * 1024;
        D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_UPLOAD};
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; desc.Width = slotBytes * Slots;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1; desc.SampleDesc.Count = 1; desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ring.Reset();
        const D3D12_RANGE none{0, 0};
        void* memory = nullptr;
        if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&ring))) ||
            FAILED(ring->Map(0, &none, &memory)))
            throw std::runtime_error("the parameters' upload buffer");
        mapped = static_cast<char*>(memory);
    }
};
}
