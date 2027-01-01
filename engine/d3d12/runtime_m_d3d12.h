// Preset M on D3D12: the Vulkan runtime's M frame (../runtime_m.inc: parameters, bindings, dispatches, the per-frame
// window shift and the two history sets), recorded into the caller's command list on the caller's device. The
// network's matrices are AMD WMMA through AGS's reserved register space (m_wmma.hlsli); the other stages are their
// GLSL through ../hlsl_build.py. The package is compile_m.py's with its DXIL (--dxil). Binding N is register tN / uN
// (sampler sN), as in replay_m_d3d12.cpp, which runs the same stages on raw frames.
//
// Host contract (host-contract.md, as runtime_d3d12.h): a recording sets d4r's descriptor heap, root signatures and
// pipelines (the caller restores its own); every engine-owned resource ends the recording in the state it started
// in, so a recording may be discarded. Each recorded frame is reported exactly once, submitted or discarded.
#pragma once
#include "runtime_d3d12.h"

namespace d4r::dx {

class MModel {
public:
    // directory: an M or L package with its DXIL; throws std::runtime_error when files or device capabilities are missing.
    MModel(ID3D12Device* device, const std::string& directory);
    ~MModel();
    MModel(const MModel&) = delete;
    MModel& operator=(const MModel&) = delete;
    // Uploads the weights on the model's own queue and waits (once; later calls return at once).
    void upload();
    bool isLdr() const;              // NGX's LDR stages: no exposure measurement
    bool isPresetL() const;          // a preset L package (offsets.bin D4RL0002): its own input, expansion and reconstruction
    bool isFast() const;             // the fast set, [DLSS] Speed = fast (*_w64.dxil)
    bool has64Lanes() const;         // that or the exact set for a 64-lane wave (*_x64.dxil): RDNA 4
    bool isOlder() const;            // neither: the package's sets for such a wave are older than this runtime (d3d12_woven.bin)
    uint32_t leastRender() const;    // the smallest render width and height its engines take
    bool hasDisplayMotion() const;
    bool hasOrigins() const;         // MFrameSettings' origins: the sets for a 64-lane wave
    bool hasRgb10Output() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
    friend class MEngine;
};

struct MFrameSettings {
    uint32_t renderWidth = 0, renderHeight = 0;     // up to the engine's capacity
    float jitter[2] = {0, 0};
    float motionScale[2] = {1, 1};                  // (motion texel + motionOffset) * this = render pixels (output
                                                    // pixels with displayMotion)
    float motionOffset[2] = {0, 0};
    bool reset = false, depthInverted = true, displayMotion = false;
    int quality = 2;                                // NGX's quality mode (PerfQualityValue): the exposure's grid (exposure_grid.h)
    // the corners of the frame's rectangles in the game's textures; other than zero with MModel::hasOrigins() only
    int32_t colorOrigin[2] = {0, 0}, motionOrigin[2] = {0, 0}, depthOrigin[2] = {0, 0}, outputOrigin[2] = {0, 0};
    // Round the history to the nearest binary16 as it is stored ([DLSS] RoundHistory). NVIDIA's store, and so the default, cuts
    // toward zero, which takes a little off every frame. Read by the sets for a 64-lane wave only (MModel::has64Lanes())
    bool roundHistory = false;
};

// The network run by something else (the native HIP layers, d3d12/hip_net_d3d12.h): ExternalNetworkDx, declared by
// runtime_d3d12.h because both engines share it. The caller owns the two resources, each
// MEngine::networkBufferBytes and shared with that network. The front stage writes the tokens, the back's expansion
// reads the head, both in NGX's plane layout ([2][tok.y][tok.x][32], the token grid of the render size rounded up to
// 32 and halved). Both resources must be in D3D12_RESOURCE_STATE_COMMON (D3D12's all-access buffer state) with
// D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS and must not be used by another queue while this engine's frames run.

class MEngine {
public:
    // Render sizes up to renderWidth x renderHeight (each frame's within that); the history is cleared by the first
    // frame's reset.
    MEngine(MModel& model, uint32_t renderWidth, uint32_t renderHeight, uint32_t outputWidth, uint32_t outputHeight);
    // With an external network (the native HIP layers, d3d12/hip_net_d3d12.h) the caller owns the token and head
    // buffers: the front writes the tokens (NGX's plane layout, both buffers MEngine::networkBufferBytes) and the back
    // reads the head. The model then needs its plane-layout DXIL stages (enc0_m_planes/dec0_m_planes). recordFrame is
    // not available on such an engine.
    MEngine(MModel& model, uint32_t renderWidth, uint32_t renderHeight, uint32_t outputWidth, uint32_t outputHeight,
            const ExternalNetworkDx* external);
    ~MEngine();
    // The bytes of each of an external network's two buffers (as the Vulkan MEngine's networkBufferBytes): the token
    // grid is the render size rounded up to 32 and halved, 64 bytes a token.
    static uint64_t networkBufferBytes(uint32_t renderWidth, uint32_t renderHeight);
    MEngine(const MEngine&) = delete;
    MEngine& operator=(const MEngine&) = delete;
    // Before this engine's first frame: takes over from one whose capacity a frame exceeded, as NVIDIA's M does with larger
    // buffers. The history starts anew, but the frame counter (the windows' shifts), the previous frame's jitter and the exposure
    // go on. `previous` is of the same model and may be destroyed as soon as its own frames have retired.
    void continueFrom(const MEngine& previous);
    // The game's colour, motion and depth in NON_PIXEL_SHADER_RESOURCE; the output in
    // UNORDERED_ACCESS with typed UAV stores (RGB10A2 through the packaged rgb10 downsample). Retained until the frames
    // using them retire.
    void setFrame(const FrameTextures& textures, const MFrameSettings& settings, FrameOutput output);
    // Profiler boundaries: 0 at entry, 1 after the parameters, 2 after exposure, 3 after the input stage, 4 after the
    // network, 5 after the expansion, 6 after the reconstruction and 7 after the downsample (the end).
    void recordFrame(ID3D12GraphicsCommandList* list, const FrameProfiler& profiler = {});
    // The external network's halves, in the Vulkan runtime's order (../runtime_m.inc): the front (exposure and the input
    // stage, which writes the external tokens; submit it and wait on a fence) and the back (expansion, reconstruction
    // and downsample, which read the external head; record it only after the external network has finished). Together
    // they dispatch exactly what recordFrame does. The external resources stay in COMMON and are never transitioned.
    // Profiler boundaries: the front's 0 to 3 and the back's 0, then 1 to 3 for its three stages, as recordFrame's.
    void recordFront(ID3D12GraphicsCommandList* list, const FrameProfiler& profiler = {});
    void recordBack(ID3D12GraphicsCommandList* list, const FrameProfiler& profiler = {});
    void submitted(ID3D12Fence* fence, uint64_t value);
    void discarded();
    bool idle() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace d4r::dx
