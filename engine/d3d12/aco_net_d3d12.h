// d3daco: preset K's network as the model's native HIP layers (hipnet.bin, hip/*.hsaco), run as D3D12 compute
// pipelines inside the game's own command list. No HIP runtime, no second queue and no hand-off: the engine's front
// writes the tokens, record() adds the network's dispatches and the engine's back reads the head, all in one list.
//
// AMD's D3D12 driver extension (amdxc64.dll, IAmdExtD3DDevice5::CreateComputePipelineFromElf) takes a PAL pipeline
// ELF. Each HIP kernel becomes one (pal_elf.h): the code object's .text with its PC-relative globals redirected into a
// D3D12 buffer (vkhip's injector, engine/vkhip), put into the pipeline ELF AMD's Vulkan driver compiles from a tiny
// template (pal_template.comp), behind a prologue moving the root descriptor's two user-data dwords into s[0:1], where
// a HIP kernel expects its kernarg pointer. The kernels run unchanged: the output is
// byte-identical to a hipModuleLaunchKernel run of the same code objects.
//
// RDNA3 (gfx11) only; the code objects must not spill (no scratch). Every buffer the kernels touch is a committed
// resource this object owns and is reached by GPU virtual address (like a bindless descriptor, nothing references them
// per submission: committed resources stay resident, as the game's own textures do). The weights are prepared (the layers' prep kernels) when the object is
// created, on a queue of its own, which it waits for.
//
// Construction throws std::runtime_error with the reason (no extension, no Vulkan, not gfx11, a missing or unsuitable
// code object); the caller then keeps another network.
#pragma once
#include <d3d12.h>
#include <wrl/client.h>
#include <cstdint>
#include <memory>
#include <string>

namespace d4r::dx {
class AcoNetworkDx {
public:
    // width/height: the output dimensions (as HipNetworkDx for preset K); tokensBytes/headBytes: the payload of the two
    // buffers (Engine::networkTokenBytes/networkHeadBytes). log: receives status lines (may be null).
    AcoNetworkDx(ID3D12Device* device, const std::string& modelDirectory, uint32_t width, uint32_t height,
                 uint64_t tokensBytes, uint64_t headBytes, void (*log)(const char*) = nullptr);
    ~AcoNetworkDx();
    AcoNetworkDx(const AcoNetworkDx&) = delete;
    AcoNetworkDx& operator=(const AcoNetworkDx&) = delete;
    // The two buffers (COMMON, ALLOW_UNORDERED_ACCESS, owned here) the engine's external network contract names.
    ID3D12Resource* tokens() const;
    ID3D12Resource* head() const;
    // Records one evaluation (the next of the eight window phases) after the engine's front and before its back. Sets the
    // compute root signature and pipelines; the caller's other state is the engine's to restore, as after any recording.
    void record(ID3D12GraphicsCommandList* list);
    // One per record(), never reset.
    uint32_t recorded() const;
    // Dispatches of one evaluation (diagnostics).
    uint32_t nodes() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace d4r::dx
