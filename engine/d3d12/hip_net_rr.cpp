// d3dhip: the Ray Reconstruction network on HIP. See hip_net_rr.h.
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include "hip_net_rr.h"
#include "hip_net_d3d12.h"
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <d3d12.h>
#include <hip/hip_runtime_api.h>
#include <wrl/client.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace d4r::dx {
namespace {
void hipCheck(hipError_t error, const char* what) {
    if (error != hipSuccess) throw std::runtime_error(std::string("HIP: ") + what + ": " + hipGetErrorString(error));
}

std::vector<uint8_t> readFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot read " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

// The stage kernels' parameter block, by value: kernels/rr/rrvk_swin.hip's Args (shared with the Vulkan vkhip route,
// which passes the address of this block as a push constant).
struct RrArgs {
    uint64_t arena, w;
    int32_t ex, ey;
    uint32_t inOff, skOff, outOff, mrgOff, shift;
    float iw, ih;
    uint32_t biasF;
    alignas(32) int32_t t88[8];
    int32_t t96[8], t104[8], s112[8], s120[8], s128[8];
    alignas(16) int32_t linear[4];
};
static_assert(offsetof(RrArgs, t88) == 64 && offsetof(RrArgs, linear) == 256 && sizeof(RrArgs) == 288, "rr stage ABI");

// The online weights: the model's packed stage weights with the V tiles transposed in place and the attention bias
// converted to f32 [head][query][key] after them (as engine/vkhip/vkhip_net.cpp does for vkhip, from
// kernels/rr/rrvk_swin.hip's layout global rrvk_layout: C, ..., NH, NW, wv0, bias0, head).
uint32_t halfToFloatBits(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 31u, m = h & 1023u;
    float v = e == 0 ? std::ldexp(float(m), -24) : (e == 31 ? (m ? NAN : INFINITY) : std::ldexp(float(m | 1024u), int(e) - 25));
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    return bits | sign;
}

// RDNA3 (gfx11 D / E models): engine/rr/hip's stages (rr_swin.hip, rr_swin_wide.hip, rr_dec0.hip; the Vulkan vkhip route's
// RDNA3 Swin stages, engine/runtime_rr.inc RHipArgs), by value: the engine's own parameter block, the stage's weights,
// the arena and the descriptor table (T88 T96 T104 S112 S120 S128, 8 dwords each, then the linear sampler's 4)
struct G11Args {
    uint64_t param, weights, arena, desc;
    uint32_t weightBytes, arenaBytes;
    uint64_t aux;
    uint32_t auxBytes, pad;
};
static_assert(sizeof(G11Args) == 56, "engine/rr/hip RrArgs");
constexpr uint32_t G11ParamBytes = 4096;   // a stage's parameter block, at most
constexpr uint32_t G11DescDwords = 56;
// The kernels' B operands from weight tiles (engine/rr/hip W_WIDT): the widened copy, block-transposed, appended in
// memory at the file size rounded up to 512 bytes (engine/runtime_rr.inc rAppendTransposedWide)
void appendTransposedWide(std::vector<uint8_t>& blob) {
    const size_t total = blob.size();
    size_t base = 0;
    for (; base <= total; base += 512) {
        const size_t n = (total - base) / 2;
        if ((total - base) % 2 == 0 && (n + 511) / 512 * 512 == base) break;
    }
    if (base > total || base == 0) return;
    const size_t wide = base / 2, elements = (total - base) / 2, blocks = (elements + 255) / 256;
    const size_t at = (total + 511) / 512 * 512;
    blob.resize(at + blocks * 512, 0);
    const uint16_t* src = reinterpret_cast<const uint16_t*>(blob.data()) + wide;
    uint16_t* dst = reinterpret_cast<uint16_t*>(blob.data() + at);
    for (size_t b = 0; b < blocks; ++b)
        for (size_t i = 0; i < 16; ++i)
            for (size_t j = 0; j < 16; ++j) {
                const size_t e = 256 * b + 16 * i + j;
                dst[256 * b + 16 * j + i] = e < elements ? src[e] : 0;
            }
}

constexpr uint32_t SamplerClamp = 0x00000049u;   // CLAMP on all three axes
constexpr uint32_t SamplerLinear = 0x00100000u;  // gfx12's FILTER_MODE = bilinear in the sampler descriptor's word 2

constexpr uint64_t AllocationGranularity = 65536;
uint64_t alignedBytes(uint64_t bytes) {
    return std::max<uint64_t>((bytes + AllocationGranularity - 1) / AllocationGranularity * AllocationGranularity, AllocationGranularity);
}

// A pitch-linear image in HIP memory with the hardware descriptor the stage kernels load, sample and store it with.
// HIP builds the descriptor for a pitched 2D resource; the model's kernels take it raw (llvm.amdgcn.image.*), so the
// 8 dwords of its texture object are copied out. Format: RGBA16F or RGBA8_SNORM.
struct Image {
    hipTextureObject_t object = nullptr;
    void* memory = nullptr;
    uint64_t bytes = 0;
    uint32_t width = 0, height = 0, pitch = 0, pixelBytes = 0;
    uint32_t t[8]{};
    ~Image() {
        if (object) (void)hipTexObjectDestroy(object);
        if (memory) (void)hipFree(memory);
    }
    Image() = default;
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
};

uint32_t pitchFor(uint32_t width, uint32_t pixelBytes) { return (width * pixelBytes + 255) / 256 * 256; }

// over: existing memory of that layout (an imported shared buffer), which the image then neither owns nor frees
void createImage(Image& image, uint32_t width, uint32_t height, hipArray_Format format, uint32_t channels, void* over = nullptr) {
    image.width = width;
    image.height = height;
    image.pixelBytes = channels * (format == HIP_AD_FORMAT_HALF ? 2 : 1);
    image.pitch = pitchFor(width, image.pixelBytes);
    image.bytes = uint64_t(image.pitch) * height;
    if (over) image.memory = over;
    else hipCheck(hipMalloc(&image.memory, size_t(image.bytes)), "hipMalloc(image)");
    HIP_RESOURCE_DESC desc{};
    desc.resType = HIP_RESOURCE_TYPE_PITCH2D;
    desc.res.pitch2D.devPtr = image.memory;
    desc.res.pitch2D.format = format;
    desc.res.pitch2D.numChannels = channels;
    desc.res.pitch2D.width = width;
    desc.res.pitch2D.height = height;
    desc.res.pitch2D.pitchInBytes = image.pitch;
    HIP_TEXTURE_DESC texture{};
    texture.addressMode[0] = texture.addressMode[1] = texture.addressMode[2] = HIP_TR_ADDRESS_MODE_CLAMP;
    texture.filterMode = HIP_TR_FILTER_MODE_POINT;
    texture.mipmapFilterMode = HIP_TR_FILTER_MODE_POINT;
    hipCheck(hipTexObjectCreate(&image.object, &desc, &texture, nullptr), "hipTexObjectCreate(image)");
    // the first 8 dwords of the object are the image resource descriptor (the sampler follows at 12)
    std::memcpy(image.t, image.object, sizeof(image.t));
    if (over) image.memory = nullptr;   // not this image's to free
}

constexpr uint32_t RGBA16FChannels = 4;

// A D3D12 buffer shared with the network as an opaque NT handle and the HIP image it stages into.
struct Staging {
    ComPtr<ID3D12Resource> resource;
    void* imported = nullptr;
    void* external = nullptr;
    Image image;
    uint32_t width = 0, height = 0, pitch = 0, pixelBytes = 0;
};

// direct: the HIP image is the shared buffer itself (no copy between them; the network writes the engine's buffer)
void createStaging(ID3D12Device* device, Staging& staging, uint32_t width, uint32_t height, hipArray_Format format,
                   uint32_t channels, bool direct = false) {
    staging.width = width;
    staging.height = height;
    staging.pixelBytes = channels * (format == HIP_AD_FORMAT_HALF ? 2 : 1);
    staging.pitch = pitchFor(width, staging.pixelBytes);
    staging.resource = createSharedBuffer(device, uint64_t(staging.pitch) * height);
    staging.imported = importSharedBuffer(device, staging.resource.Get(), uint64_t(staging.pitch) * height, &staging.external);
    createImage(staging.image, width, height, format, channels, direct ? staging.imported : nullptr);
    if (staging.image.pitch != staging.pitch)
        throw std::runtime_error("the staged image's row pitch differs from the shared buffer's");
}

// The presets D and E network's stages in network order (engine/rr_frame_parameters.h RNames' enums, the code objects
// kernels/rr/build_vkhip.sh builds): encoder 0 and the output stage stay on the engine.
constexpr const char* DeStages[] = {"enc1", "enc2", "enc3", "enc4", "enc5", "dec4", "dec3", "dec2", "dec1", "dec0"};
// Preset F's (engine/runtime_rr2.inc R2Names' indices, kernels/rr/build_vkhip_f.sh). Encoder 0 is the first one when
// the package has its code object (the Vulkan vkhip route's stage 0, which runs after the gather pass and reads only
// the gather's records: kernels/rr/enc0_hip_prep.py); see Enc0Switch.
constexpr const char* FStages[] = {"enc0", "enc1", "enc2", "enc3", "enc4", "enc5", "dec4_0", "dec4_1", "dec3_0",
                                   "dec3_1", "dec2_0", "dec2_1", "dec1_0", "dec1_1", "dec0_0", "dec0_1"};
// Decoder 0's second block (stage 15, the last) when the package has its code object (hip/rr2_dec0_1.hsaco, built with
// GLSL_IMAGE_TABLE_AT = F_TABLE_AT: its four storage images' descriptor table is the 64-bit word there in its
// parameters); D4R_HIP_RR_DEC0B=0 leaves it on the engine's back
constexpr unsigned FDec0B = 15;
constexpr uint32_t F_TABLE_AT = 2048;
// D4R_HIP_RR_ENC0=0 (or "dxil"): keep encoder 0 on the engine's DXIL front, as before. Any other value (the default)
// takes the package's rr2_enc0.hsaco when it has one; without it the engine keeps its own encoder 0 anyway.
constexpr const char* Enc0Switch = "D4R_HIP_RR_ENC0";
bool enc0Wanted() {
    const char* value = std::getenv(Enc0Switch);
    return !(value && (!std::strcmp(value, "0") || !std::strcmp(value, "dxil") || !std::strcmp(value, "off")));
}
constexpr unsigned DeCount = sizeof(DeStages) / sizeof(DeStages[0]);
constexpr unsigned FCount = sizeof(FStages) / sizeof(FStages[0]);

// "enc3" and "dec4_1" name their level (the network's RLevel / R2Level)
int levelOf(const std::string& name) {
    const size_t digits = name.find_first_of("0123456789");
    if (digits == std::string::npos) return -1;
    return std::atoi(name.c_str() + digits);
}
bool isEncoder(const std::string& name) { return name.compare(0, 3, "enc") == 0; }
} // namespace

struct HipNetworkRr::Impl {
    bool presetF = false;
    uint32_t w0 = 0, h0 = 0;
    uint32_t frame = 0;
    hipStream_t stream = nullptr;
    hipEvent_t start = nullptr, stop = nullptr;
    float milliseconds = 0;
    std::vector<hipModule_t> modules;
    void* arena = nullptr;
    void* arenaExternal = nullptr;

    // presets D and E: the images (the three the engine stages in and the three it takes back are separate)
    std::vector<std::unique_ptr<Image>> owned;
    Image* s112[6]{};
    Image* s120[6]{};
    Image* s128[5]{};
    Image* d112[5]{};
    Image* d120[5]{};
    Staging staging[6];   // 0..2 the front's (surface 128/112/120 level 0), 3..5 the back's (d112[0], r[0], r[1])
    struct DeStage {
        std::string name;
        unsigned index = 0;
        int level = 0;
        bool encoder = false, decoder0 = false;
        hipFunction_t function = nullptr;
        uint32_t blockZ = 1;
        void* weights = nullptr;
        uint32_t biasF = 0;
        uint32_t ex = 0, ey = 0;             // this frame's level dimensions (from the engine's block)
        uint64_t in = 0, skip = 0, out = 0, merge = 0;
        uint32_t gx = 0, gy = 0, shift = 0;
        const Image* t88 = nullptr;
        const Image* t96 = nullptr;
        const Image* t104 = nullptr;
        const Image* surface112 = nullptr;
        const Image* surface120[2]{};        // decoder 0's surface 144 per frame parity
        const Image* surface128 = nullptr;
        // RDNA3: the kernel's workgroup size and its two descriptor tables (decoder 0's surface 144 by frame parity)
        uint32_t threads = 128, weightBytes = 0;
        void* desc[2]{};
    };
    std::vector<DeStage> de;
    // presets D and E on RDNA3 (gfx11 models with hip/enc1.hsaco ...): the parameter blocks of a frame, copied from
    // pinned memory in one transfer; the arena's size for the kernels' bounds-checked buffers
    bool g11 = false;
    // RDNA3: encoder 0 too (hip/enc0.hsaco, engine/rr/hip/rr_enc0.hip) when the model has the engine's gather pass
    // (enc0g.dxil): it reads the gather's window records from the arena and writes encoder 0's three surfaces itself
    bool g11Enc0 = false;
    DeStage enc0;
    void* g11Params = nullptr;
    void* g11ParamsHost = nullptr;
    hipEvent_t g11ParamsDone = nullptr;
    bool g11ParamsPending = false;
    uint64_t arenaBytes = 0;

    // preset F: one kernel per network stage, the stage's parameter block in HIP memory, and its weights
    struct FStage {
        std::string name;
        unsigned index = 0;
        hipFunction_t function = nullptr;
        uint32_t threads = 32;
        void* weights = nullptr;
        // the stage split over several workgroups per window (engine/rr/rr2_m.comp RR2_PHASE 1 - 4, and 5 for a decoder's
        // first kernel: hip/rr2_<stage>_p<k>.hsaco), as the engine dispatches its phase shaders; null: the whole stage
        hipFunction_t phase[5]{};
        uint32_t phaseThreads[5]{};
        uint32_t heads = 0, branches = 0;
    };
    std::vector<FStage> f;
    std::vector<FStage*> stageAt;        // index -> kernel (null: the engine dispatches that stage itself)
    // preset F's parameter areas and graphs, one per frame parity (see hip_net_rr.h)
    struct FSlot {
        void* device = nullptr;              // the stages' blocks at `offsets`
        void* host = nullptr;                // pinned staging for the copy into `device`
        size_t bytes = 0;
        std::vector<uint8_t> held;           // what `device` holds (or is about to)
        std::vector<uint64_t> key;           // per stage: index, grid, block offset (the graph's launches)
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        hipEvent_t done = nullptr;           // after the last launch reading `host`
        bool pending = false;
    };
    FSlot slots[2];
    uint32_t slot = 0;
    // decoder 0's second block on the network: its surfaces 176, 184, 192, 200 (the engine's rec, ka, kb, kc) as HIP
    // images staged into shared buffers, and their descriptor table
    Staging fOut[4];
    void* fTable = nullptr;
    bool fDec0b = false;
    void copyFOut() {}   // (the images are the shared buffers themselves: createStaging direct)
    hipExternalSemaphore_t fence = nullptr;
    ID3D12Device* device = nullptr;

    struct Queued {
        unsigned index = 0;
        uint32_t gx = 0, gy = 0, shift = 0;
        uint32_t ex = 0, ey = 0;
        uint64_t in = 0, skip = 0, out = 0, merge = 0;
        uint64_t gatherAt = 0, gatherBytes = 0;   // encoder 0 on RDNA3: the gather's records in the arena
        std::vector<uint8_t> block;
    };
    std::vector<Queued> queued;

    ~Impl() {
        if (stream) (void)hipStreamSynchronize(stream);
        for (auto& s : slots) {
            if (s.exec) (void)hipGraphExecDestroy(s.exec);
            if (s.graph) (void)hipGraphDestroy(s.graph);
            if (s.device) (void)hipFree(s.device);
            if (s.host) (void)hipHostFree(s.host);
            if (s.done) (void)hipEventDestroy(s.done);
        }
        if (fence) (void)hipDestroyExternalSemaphore(fence);
        if (fTable) (void)hipFree(fTable);
        for (auto& image : owned) image.reset();
        if (enc0.weights) (void)hipFree(enc0.weights);
        for (void* d : enc0.desc)
            if (d) (void)hipFree(d);
        for (auto& stage : de) {
            if (stage.weights) (void)hipFree(stage.weights);
            for (void* d : stage.desc)
                if (d) (void)hipFree(d);
        }
        if (g11ParamsDone) (void)hipEventDestroy(g11ParamsDone);
        if (g11Params) (void)hipFree(g11Params);
        if (g11ParamsHost) (void)hipHostFree(g11ParamsHost);
        for (auto& stage : f) {
            if (stage.weights) (void)hipFree(stage.weights);
        }
        for (auto module : modules) (void)hipModuleUnload(module);
        if (arenaExternal) (void)hipDestroyExternalMemory(arenaExternal);
        if (start) (void)hipEventDestroy(start);
        if (stop) (void)hipEventDestroy(stop);
        if (stream) (void)hipStreamDestroy(stream);
    }

    Image& image(uint32_t width, uint32_t height, hipArray_Format format, uint32_t channels) {
        owned.push_back(std::make_unique<Image>());
        createImage(*owned.back(), width, height, format, channels);
        return *owned.back();
    }

    void launch(const DeStage& stage, const Queued& q) {
        RrArgs args{};
        args.arena = uint64_t(reinterpret_cast<uintptr_t>(arena));
        args.w = uint64_t(reinterpret_cast<uintptr_t>(stage.weights));
        args.ex = int32_t(q.ex);
        args.ey = int32_t(q.ey);
        args.inOff = uint32_t(q.in);
        args.skOff = uint32_t(q.skip);
        args.outOff = uint32_t(q.out);
        args.mrgOff = uint32_t(q.merge);
        args.shift = q.shift;
        args.iw = q.ex ? 1.0f / float(q.ex) : 0.0f;
        args.ih = q.ey ? 1.0f / float(q.ey) : 0.0f;
        args.biasF = stage.biasF;
        auto set = [](int32_t (&dst)[8], const Image* from) {
            if (from) std::memcpy(dst, from->t, sizeof(dst));
            else std::memset(dst, 0, sizeof(dst));
        };
        set(args.t88, stage.t88);
        set(args.t96, stage.t96);
        set(args.t104, stage.t104);
        set(args.s112, stage.surface112);
        // decoder 0's surface 144 is the frame parity's: it takes the odd shift on odd frames
        set(args.s120, stage.surface120[stage.decoder0 && q.shift == 0x00060002u ? 1 : 0]);
        set(args.s128, stage.surface128);
        args.linear[0] = int32_t(SamplerClamp);
        args.linear[1] = 0;
        args.linear[2] = int32_t(SamplerLinear);
        args.linear[3] = 0;
        void* arguments[] = {&args};
        hipCheck(hipModuleLaunchKernel(stage.function, q.gx, q.gy, 1, 32, 1, stage.blockZ, 0, stream, arguments, nullptr),
                 "hipModuleLaunchKernel(rr)");
    }

    void launchG11(const DeStage& stage, const Queued& q) {
        const bool odd = stage.decoder0 && q.shift == 0x00060002u;
        G11Args args{uint64_t(reinterpret_cast<uintptr_t>(g11Params)) + uint64_t(stage.index) * G11ParamBytes,
                     uint64_t(reinterpret_cast<uintptr_t>(stage.weights)), uint64_t(reinterpret_cast<uintptr_t>(arena)),
                     uint64_t(reinterpret_cast<uintptr_t>(stage.desc[odd ? 1 : 0])), stage.weightBytes,
                     uint32_t(std::min<uint64_t>(arenaBytes, 0xffffffffu)),
                     q.gatherBytes ? uint64_t(reinterpret_cast<uintptr_t>(arena)) + q.gatherAt : 0, uint32_t(q.gatherBytes), 0};
        size_t bytes = sizeof(args);
        void* config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_END};
        hipCheck(hipModuleLaunchKernel(stage.function, q.gx, q.gy, 1, stage.threads, 1, 1, 0, stream, nullptr, config),
                 "hipModuleLaunchKernel(rr gfx11)");
    }
    // presets D and E: the engine's three staged images in, the stages, the results out (all on `stream`)
    void launchDe() {
        // the network's encoder 0 writes the three surfaces the engine's would have staged in; on RDNA3 the images are
        // the shared buffers themselves (createStaging direct), so nothing is copied either way
        const bool ownEnc0 = !queued.empty() && queued.front().index == 0;
        for (int i = 0; i < 3 && !ownEnc0 && !g11; ++i) {
            const Staging& s = staging[i];
            hipCheck(hipMemcpy2DAsync(s.image.memory, s.image.pitch, s.imported, s.pitch, uint64_t(s.width) * s.pixelBytes,
                                      s.height, hipMemcpyDeviceToDevice, stream),
                     "hipMemcpy2DAsync(front)");
        }
        if (g11) {
            if (g11ParamsPending) hipCheck(hipEventSynchronize(g11ParamsDone), "hipEventSynchronize(rr parameters)");
            for (const auto& q : queued) {
                if (q.block.size() > G11ParamBytes) throw std::runtime_error("a Ray Reconstruction stage block is too large");
                std::memcpy(static_cast<uint8_t*>(g11ParamsHost) + size_t(q.index) * G11ParamBytes, q.block.data(), q.block.size());
            }
            hipCheck(hipMemcpyAsync(g11Params, g11ParamsHost, size_t(G11ParamBytes) * (DeCount + 1), hipMemcpyHostToDevice, stream),
                     "hipMemcpyAsync(rr parameters)");
            hipCheck(hipEventRecord(g11ParamsDone, stream), "hipEventRecord(rr parameters)");
            g11ParamsPending = true;
        }
        for (const auto& q : queued) {
            if (q.index == 0) launchG11(enc0, q);
            else if (g11) launchG11(de[q.index - 1], q);
            else launch(de[q.index - 1], q);
        }
        for (int i = 3; i < 6 && !g11; ++i) {
            const Staging& s = staging[i];
            hipCheck(hipMemcpy2DAsync(s.imported, s.pitch, s.image.memory, s.image.pitch, uint64_t(s.width) * s.pixelBytes,
                                      s.height, hipMemcpyDeviceToDevice, stream),
                     "hipMemcpy2DAsync(back)");
        }
    }

    // The queued stages' blocks into this frame parity's area (copied on the stream only when they changed) and its
    // graph (recaptured when the launches changed). Returns the graph to launch on `stream`.
    hipGraphExec_t prepareF() {
        FSlot& s = slots[slot];
        slot ^= 1;
        std::vector<uint8_t> staged;
        std::vector<uint64_t> key;
        for (const auto& q : queued) {
            const uint64_t offset = staged.size();
            staged.insert(staged.end(), q.block.begin(), q.block.end());
            if (q.index == FDec0B && fDec0b) {   // its image table's address at F_TABLE_AT
                if (q.block.size() > F_TABLE_AT) throw std::runtime_error("decoder 0's second block parameters overlap its image table");
                staged.resize(offset + F_TABLE_AT);
                const uint64_t table = uint64_t(reinterpret_cast<uintptr_t>(fTable));
                staged.insert(staged.end(), reinterpret_cast<const uint8_t*>(&table), reinterpret_cast<const uint8_t*>(&table) + 8);
            }
            staged.resize((staged.size() + 255) / 256 * 256);
            key.insert(key.end(), {q.index, q.gx, q.gy, offset});
        }
        if (staged.size() > s.bytes) {
            if (s.pending) hipCheck(hipEventSynchronize(s.done), "hipEventSynchronize(param area)");
            hipCheck(hipStreamSynchronize(stream), "hipStreamSynchronize(param area)");
            if (s.device) (void)hipFree(s.device);
            if (s.host) (void)hipHostFree(s.host);
            s.device = s.host = nullptr;
            s.bytes = staged.size();
            hipCheck(hipMalloc(&s.device, s.bytes), "hipMalloc(param area)");
            hipCheck(hipHostMalloc(&s.host, s.bytes, hipHostMallocDefault), "hipHostMalloc(param area)");
            if (!s.done) hipCheck(hipEventCreateWithFlags(&s.done, hipEventDisableTiming), "hipEventCreate(param area)");
            s.held.clear();
            s.key.clear();
        }
        if (staged != s.held) {
            if (s.pending) hipCheck(hipEventSynchronize(s.done), "hipEventSynchronize(param area)");
            std::memcpy(s.host, staged.data(), staged.size());
            hipCheck(hipMemcpyAsync(s.device, s.host, staged.size(), hipMemcpyHostToDevice, stream), "hipMemcpyAsync(param area)");
            hipCheck(hipEventRecord(s.done, stream), "hipEventRecord(param area)");
            s.pending = true;
            s.held = std::move(staged);
        }
        if (key != s.key) {
            if (s.exec) (void)hipGraphExecDestroy(s.exec);
            if (s.graph) (void)hipGraphDestroy(s.graph);
            s.exec = nullptr;
            s.graph = nullptr;
            hipCheck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "hipStreamBeginCapture");
            for (size_t i = 0; i < queued.size(); ++i)
                launchF(*stageAt[queued[i].index], queued[i], static_cast<uint8_t*>(s.device) + key[4 * i + 3]);
            hipCheck(hipStreamEndCapture(stream, &s.graph), "hipStreamEndCapture");
            hipCheck(hipGraphInstantiate(&s.exec, s.graph, nullptr, nullptr, 0), "hipGraphInstantiate");
            s.key = std::move(key);
        }
        return s.exec;
    }

    void launchF(FStage& stage, const Queued& q, void* params) {
        // the kernel's one by-value argument: the parameter block, its weights and the arena (vkhip's kernarg layout)
        struct { uint64_t param, weights, arena; } args{uint64_t(reinterpret_cast<uintptr_t>(params)),
                                                       uint64_t(reinterpret_cast<uintptr_t>(stage.weights)),
                                                       uint64_t(reinterpret_cast<uintptr_t>(arena))};
        void* arguments[] = {&args};
        // the phases pay only where a level has few windows for the GPU (D4R_HIP_RR_SPLIT_WINDOWS: the most windows split).
        // RX 7700 XT, 2560x1440 output, 2026-12-16: encoder 5 (15 - 28 windows) 0.365 -> 0.195 ms at 853x480, 0.348 ->
        // 0.321 at 1280x720; level 4 (40 - 91) and 3 (112 - 336) are slower split at every size (phase 1 spills)
        static const uint32_t splitWindows = [] {
            const char* v = std::getenv("D4R_HIP_RR_SPLIT_WINDOWS");
            return v && *v ? uint32_t(std::strtoul(v, nullptr, 10)) : 32u;
        }();
        if (stage.phase[0] && q.gx * q.gy <= splitWindows) {
            // the phases: a decoder's input pass, then the heads, their sum and r, the MLP branches, the rest; the window's
            // values pass through its record in the arena (argument 104, which the engine sets for a shared arena)
            if (stage.phase[4])
                hipCheck(hipModuleLaunchKernel(stage.phase[4], q.gx, q.gy, 1, stage.phaseThreads[4], 1, 1, 0, stream, arguments, nullptr),
                         "hipModuleLaunchKernel(rr2 phase 5)");
            const uint32_t parts[4] = {stage.heads, 1, stage.branches, 1};
            for (int k = 0; k < 4; ++k)
                hipCheck(hipModuleLaunchKernel(stage.phase[k], q.gx * parts[k], q.gy, 1, stage.phaseThreads[k], 1, 1, 0, stream,
                                               arguments, nullptr),
                         "hipModuleLaunchKernel(rr2 phase)");
            return;
        }
        hipCheck(hipModuleLaunchKernel(stage.function, q.gx, q.gy, 1, stage.threads, 1, 1, 0, stream, arguments, nullptr),
                 "hipModuleLaunchKernel(rr2)");
    }
};

HipNetworkRr::HipNetworkRr(ID3D12Device* device, const std::string& modelDirectory, bool presetF, uint32_t renderWidth,
                           uint32_t renderHeight, uint32_t outputWidth, uint32_t outputHeight, ID3D12Resource* arena,
                           uint64_t arenaBytes)
    : impl(std::make_unique<Impl>()) {
    auto& n = *impl;
    if (!device) throw std::runtime_error("no D3D12 device");
    if (!renderWidth || !renderHeight || renderWidth > outputWidth || renderHeight > outputHeight)
        throw std::runtime_error("unsupported Ray Reconstruction dimensions");
    if (!arena || !arenaBytes) throw std::runtime_error("the Ray Reconstruction network needs the engine's arena");
    const std::string kernels = modelDirectory + "/hip";
    if (!std::filesystem::is_directory(kernels)) throw std::runtime_error("the model has no native HIP network (" + kernels + ")");
    checkHipAdapter(device);

    n.presetF = presetF;
    n.device = device;
    n.w0 = (renderWidth + 31) / 32 * 32;
    n.h0 = (renderHeight + 31) / 32 * 32;
    hipCheck(hipInit(0), "hipInit");
    int least = 0, greatest = 0;
    hipCheck(hipDeviceGetStreamPriorityRange(&least, &greatest), "hipDeviceGetStreamPriorityRange");
    hipCheck(hipStreamCreateWithPriority(&n.stream, hipStreamNonBlocking, greatest), "hipStreamCreateWithPriority");
    hipCheck(hipEventCreate(&n.start), "hipEventCreate");
    hipCheck(hipEventCreate(&n.stop), "hipEventCreate");
    n.arena = importSharedBuffer(device, arena, arenaBytes, &n.arenaExternal);
    n.arenaBytes = arenaBytes;
    // an RDNA3 (gfx11) D / E model's HIP stages are engine/rr/hip's (hip/enc1.hsaco, built by engine/rr/hip/build.sh);
    // an RDNA4 one's are kernels/rr/rrvk_swin.hip's (hip/rr_enc1.hsaco)
    n.g11 = !presetF && std::filesystem::exists(kernels + "/enc1.hsaco");

    const auto lw = [&](int l) { return n.w0 >> l; };
    const auto lh = [&](int l) { return n.h0 >> l; };

    if (!presetF) {
        // The images of the ten stages. The three the engine fills are staged into HIP images; so are the three it
        // takes back. Level l is (w0 >> l) x (h0 >> l) texels; surface 128 holds the 2x2 merge of level l + 1.
        const uint32_t half4 = RGBA16FChannels;
        for (int i = 0; i < 3; ++i) {
            const uint32_t w = i == 0 ? lw(1) : lw(0), h = i == 0 ? lh(1) : lh(0);
            createStaging(device, n.staging[i], w, h, HIP_AD_FORMAT_HALF, half4, n.g11);
        }
        createStaging(device, n.staging[3], lw(0), lh(0), HIP_AD_FORMAT_HALF, half4, n.g11);
        // decoder 0's surface 144 is the engine's r[par] texture: the render size, not the 32-aligned one
        for (int i = 4; i < 6; ++i)
            createStaging(device, n.staging[i], renderWidth, renderHeight, HIP_AD_FORMAT_SIGNED_INT8, 4, n.g11);
        // the engine's images become HIP images through the staging copies
        n.s112[0] = &n.staging[1].image;
        n.s120[0] = &n.staging[2].image;
        n.s128[0] = &n.staging[0].image;
        n.d112[0] = &n.staging[3].image;
        for (int l = 1; l < 6; ++l) {
            n.s112[l] = &n.image(lw(l), lh(l), HIP_AD_FORMAT_HALF, half4);
            n.s120[l] = &n.image(lw(l), lh(l), HIP_AD_FORMAT_HALF, half4);
        }
        for (int l = 1; l < 5; ++l) {
            n.s128[l] = &n.image(lw(l + 1), lh(l + 1), HIP_AD_FORMAT_HALF, half4);
            n.d112[l] = &n.image(lw(l), lh(l), HIP_AD_FORMAT_HALF, half4);
            n.d120[l] = &n.image(lw(l), lh(l), HIP_AD_FORMAT_HALF, half4);
        }
        // RDNA3: the linear sampler the stages sample with (dwords of a linear, normalized-coordinate texture object's
        // sampler) and a 1x1 image for the table slots a stage does not use
        uint32_t sampler[4]{};
        const Image* unused = nullptr;
        if (n.g11) {
            unused = &n.image(1, 1, HIP_AD_FORMAT_HALF, half4);
            HIP_RESOURCE_DESC rd{};
            rd.resType = HIP_RESOURCE_TYPE_PITCH2D;
            rd.res.pitch2D.devPtr = unused->memory;
            rd.res.pitch2D.format = HIP_AD_FORMAT_HALF;
            rd.res.pitch2D.numChannels = half4;
            rd.res.pitch2D.width = 1;
            rd.res.pitch2D.height = 1;
            rd.res.pitch2D.pitchInBytes = unused->pitch;
            HIP_TEXTURE_DESC td{};
            td.addressMode[0] = td.addressMode[1] = td.addressMode[2] = HIP_TR_ADDRESS_MODE_CLAMP;
            td.filterMode = HIP_TR_FILTER_MODE_LINEAR;
            td.flags = HIP_TRSF_NORMALIZED_COORDINATES;
            hipTextureObject_t linear = nullptr;
            hipCheck(hipTexObjectCreate(&linear, &rd, &td, nullptr), "hipTexObjectCreate(linear sampler)");
            std::memcpy(sampler, reinterpret_cast<const uint32_t*>(linear) + HIP_SAMPLER_OBJECT_OFFSET_DWORD, sizeof(sampler));
            (void)hipTexObjectDestroy(linear);
            hipCheck(hipMalloc(&n.g11Params, size_t(G11ParamBytes) * (DeCount + 1)), "hipMalloc(rr parameters)");
            hipCheck(hipMemset(n.g11Params, 0, size_t(G11ParamBytes) * (DeCount + 1)), "hipMemset(rr parameters)");
            hipCheck(hipHostMalloc(&n.g11ParamsHost, size_t(G11ParamBytes) * (DeCount + 1), hipHostMallocDefault), "hipHostMalloc(rr parameters)");
            std::memset(n.g11ParamsHost, 0, size_t(G11ParamBytes) * (DeCount + 1));
            hipCheck(hipEventCreateWithFlags(&n.g11ParamsDone, hipEventDisableTiming), "hipEventCreate(rr parameters)");
        }
        // the stages: kernels + weights (weights-<stage>m.bin, rearranged as vkhip does)
        n.de.reserve(DeCount);
        for (unsigned i = 0; i < DeCount; ++i) {
            Impl::DeStage stage;
            stage.name = DeStages[i];
            stage.index = i + 1;
            stage.level = levelOf(stage.name);
            stage.encoder = isEncoder(stage.name);
            stage.decoder0 = stage.name == "dec0";
            if (!stage.encoder && stage.level < 0) throw std::runtime_error("invalid stage " + stage.name);
            if (n.g11) {
                auto code = readFile(kernels + "/" + stage.name + ".hsaco");
                hipModule_t module = nullptr;
                hipCheck(hipModuleLoadData(&module, code.data()), ("hipModuleLoadData(" + stage.name + ")").c_str());
                n.modules.push_back(module);
                // rr_swin_wide.hip's sixteen-wave kernel, else rr_swin.hip's / rr_dec0.hip's four waves
                stage.threads = 512;
                if (hipModuleGetFunction(&stage.function, module, "rr_swin_w16") != hipSuccess) {
                    stage.threads = 128;
                    hipCheck(hipModuleGetFunction(&stage.function, module, stage.decoder0 ? "rr_dec0" : "rr_swin"),
                             ("hipModuleGetFunction(" + stage.name + ")").c_str());
                }
                auto weights = readFile(modelDirectory + "/weights-" + stage.name + "m.bin");
                appendTransposedWide(weights);
                stage.weightBytes = uint32_t(weights.size());
                hipCheck(hipMalloc(&stage.weights, weights.size() + 4096), "hipMalloc(weights)");
                hipCheck(hipMemset(stage.weights, 0, weights.size() + 4096), "hipMemset(weights)");
                hipCheck(hipMemcpy(stage.weights, weights.data(), weights.size(), hipMemcpyHostToDevice), "hipMemcpy(weights)");
            } else {
            const std::string file = kernels + "/rr_" + stage.name + ".hsaco";
            auto code = readFile(file);
            hipModule_t module = nullptr;
            hipCheck(hipModuleLoadData(&module, code.data()), ("hipModuleLoadData(" + stage.name + ")").c_str());
            n.modules.push_back(module);
            hipCheck(hipModuleGetFunction(&stage.function, module, ("rr_" + stage.name).c_str()),
                     ("hipModuleGetFunction(" + stage.name + ")").c_str());
            uint32_t layout[8]{};
            hipDeviceptr_t global = nullptr;
            size_t bytes = 0;
            if (hipModuleGetGlobal(&global, &bytes, module, "rrvk_layout") != hipSuccess || bytes != sizeof(layout))
                throw std::runtime_error("rr_" + stage.name + ".hsaco has no rrvk_layout");
            hipCheck(hipMemcpyDtoH(layout, global, sizeof(layout)), "hipMemcpyDtoH(rrvk_layout)");
            stage.blockZ = layout[4] ? layout[4] : 1;
            auto weights = readFile(modelDirectory + "/weights-" + stage.name + "m.bin");
            const uint32_t C = layout[1], NH = layout[3], wv0 = layout[5], bias0 = layout[6], head = layout[7];
            if (!C || !NH || !head || !layout[4] ||
                uint64_t(bias0) + uint64_t(head) * (NH - 1) + 96 * 64 * 2 > weights.size() ||
                uint64_t(wv0) + uint64_t(head) * (NH - 1) + 256 * (C / 8) > weights.size())
                throw std::runtime_error("rr_" + stage.name + ": weights do not match its layout");
            for (uint32_t hd = 0; hd < NH; ++hd) {
                uint8_t* v = weights.data() + wv0 + head * hd;
                for (uint32_t t = 0; t < (C / 16) * 2; ++t)
                    for (int r = 0; r < 16; ++r)
                        for (int c = 0; c < r; ++c) std::swap(v[256 * t + 16 * r + c], v[256 * t + 16 * c + r]);
            }
            stage.biasF = uint32_t((weights.size() + 255) / 256 * 256);
            weights.resize(size_t(stage.biasF) + size_t(NH) * 96 * 64 * 4);
            for (uint32_t hd = 0; hd < NH; ++hd) {
                uint16_t bias[96 * 64];
                std::memcpy(bias, weights.data() + bias0 + head * hd, sizeof(bias));
                uint32_t* out = reinterpret_cast<uint32_t*>(weights.data() + stage.biasF) + hd * 96 * 64;
                for (int key = 0; key < 96; ++key)
                    for (int q = 0; q < 64; ++q) out[q * 96 + key] = halfToFloatBits(bias[key * 64 + q]);
            }
            hipCheck(hipMalloc(&stage.weights, weights.size()), "hipMalloc(weights)");
            hipCheck(hipMemcpy(stage.weights, weights.data(), weights.size(), hipMemcpyHostToDevice), "hipMemcpy(weights)");
            }
            // (the module stays loaded: its functions are what the stages launch)
            // the stage's images, by the engine's wiring (runtime_rr.inc REngine::resolve)
            const int l = stage.level;
            if (stage.encoder) {
                stage.t88 = n.s128[l - 1];
                stage.surface112 = n.s112[l];
                stage.surface120[0] = stage.surface120[1] = n.s120[l];
                stage.surface128 = l < 5 ? n.s128[l] : nullptr;
            } else if (stage.name == "dec4") {
                stage.t88 = n.s112[5];
                stage.t96 = n.s112[l];
                stage.t104 = n.s120[l];
                stage.surface112 = n.d112[l];
                stage.surface120[0] = stage.surface120[1] = n.d120[l];
            } else if (stage.name == "dec0") {
                stage.t88 = n.d112[1];
                stage.t96 = n.s112[0];
                stage.t104 = n.s120[0];
                stage.surface112 = n.d112[0];
                stage.surface120[0] = &n.staging[4].image;
                stage.surface120[1] = &n.staging[5].image;
            } else {
                stage.t88 = n.d112[l + 1];
                stage.t96 = n.s112[l];
                stage.t104 = n.s120[l];
                stage.surface112 = n.d112[l];
                stage.surface120[0] = stage.surface120[1] = n.d120[l];
            }
            if (n.g11)
                for (int par = 0; par < 2; ++par) {
                    uint32_t table[G11DescDwords]{};
                    const Image* slots[6] = {stage.t88, stage.t96, stage.t104, stage.surface112, stage.surface120[par],
                                             stage.surface128};
                    for (int k = 0; k < 6; ++k) std::memcpy(table + 8 * k, (slots[k] ? slots[k] : unused)->t, 32);
                    std::memcpy(table + 48, sampler, sizeof(sampler));
                    hipCheck(hipMalloc(&stage.desc[par], sizeof(table)), "hipMalloc(descriptors)");
                    hipCheck(hipMemcpy(stage.desc[par], table, sizeof(table), hipMemcpyHostToDevice), "hipMemcpy(descriptors)");
                }
            n.de.push_back(std::move(stage));
        }
        if (n.g11 && std::filesystem::exists(kernels + "/enc0.hsaco") && std::filesystem::exists(modelDirectory + "/enc0g.dxil") &&
            enc0Wanted()) {
            Impl::DeStage& stage = n.enc0;
            stage.name = "enc0";
            stage.index = 0;
            stage.encoder = true;
            auto code = readFile(kernels + "/enc0.hsaco");
            hipModule_t module = nullptr;
            hipCheck(hipModuleLoadData(&module, code.data()), "hipModuleLoadData(enc0)");
            n.modules.push_back(module);
            hipCheck(hipModuleGetFunction(&stage.function, module, "rr_enc0"), "hipModuleGetFunction(enc0)");
            stage.threads = 128;
            auto weights = readFile(modelDirectory + "/weights-enc0m.bin");
            appendTransposedWide(weights);
            stage.weightBytes = uint32_t(weights.size());
            hipCheck(hipMalloc(&stage.weights, weights.size() + 4096), "hipMalloc(weights)");
            hipCheck(hipMemset(stage.weights, 0, weights.size() + 4096), "hipMemset(weights)");
            hipCheck(hipMemcpy(stage.weights, weights.data(), weights.size(), hipMemcpyHostToDevice), "hipMemcpy(weights)");
            // its surfaces 112, 120 and 128 at level 0: the images the engine's encoder 0 would have staged in
            stage.surface112 = n.s112[0];
            stage.surface120[0] = stage.surface120[1] = n.s120[0];
            stage.surface128 = n.s128[0];
            for (int par = 0; par < 2; ++par) {
                uint32_t table[G11DescDwords]{};
                const Image* slots[6] = {nullptr, nullptr, nullptr, stage.surface112, stage.surface120[par], stage.surface128};
                for (int k = 0; k < 6; ++k) std::memcpy(table + 8 * k, (slots[k] ? slots[k] : unused)->t, 32);
                std::memcpy(table + 48, sampler, sizeof(sampler));
                hipCheck(hipMalloc(&stage.desc[par], sizeof(table)), "hipMalloc(descriptors)");
                hipCheck(hipMemcpy(stage.desc[par], table, sizeof(table), hipMemcpyHostToDevice), "hipMemcpy(descriptors)");
            }
            n.g11Enc0 = true;
        }
    } else {
        // preset F: the kernels and their weights (the V tiles transposed first, as vkhip's F route). Encoder 0 is the
        // one the package may lack (a package built before the vkhip route took it): the engine then keeps its own.
        const bool wantEnc0 = enc0Wanted() && std::filesystem::exists(kernels + "/rr2_enc0.hsaco");
        // rr.txt's "phases STAGE P1 P2 P3 P4 HEADS BRANCHES WORDS" ("phasesx ... P5": a decoder's first kernel)
        struct PhaseLine { uint32_t heads = 0, branches = 0; bool extended = false; };
        std::map<std::string, PhaseLine> phaseLines;
        {
            std::ifstream rr(modelDirectory + "/rr.txt");
            std::string line;
            while (std::getline(rr, line)) {
                std::istringstream f(line);
                std::string key, name, p1, p2, p3, p4;
                PhaseLine pl;
                uint32_t words = 0;
                if (!(f >> key) || (key != "phases" && key != "phasesx")) continue;
                if (!(f >> name >> p1 >> p2 >> p3 >> p4 >> pl.heads >> pl.branches >> words) || !pl.heads || !pl.branches) continue;
                pl.extended = key == "phasesx";
                phaseLines[name] = pl;
            }
        }
        n.f.reserve(FCount);
        const char* dec0bSwitch = std::getenv("D4R_HIP_RR_DEC0B");
        const bool wantDec0b = std::filesystem::exists(kernels + "/rr2_dec0_1.hsaco") && !(dec0bSwitch && !std::strcmp(dec0bSwitch, "0"));
        for (unsigned i = 0; i < FCount; ++i) {
            if (i == 0 && !wantEnc0) continue;   // encoder 0 stays on the engine's front
            if (i == FDec0B && !wantDec0b) continue;   // and decoder 0's second block on its back
            Impl::FStage stage;
            stage.name = FStages[i];
            stage.index = i;
            const std::string code_name = "rr2_" + stage.name;
            auto code = readFile(kernels + "/" + code_name + ".hsaco");
            hipModule_t module = nullptr;
            hipCheck(hipModuleLoadData(&module, code.data()), ("hipModuleLoadData(" + code_name + ")").c_str());
            n.modules.push_back(module);
            hipCheck(hipModuleGetFunction(&stage.function, module, code_name.c_str()),
                     ("hipModuleGetFunction(" + code_name + ")").c_str());
            // the kernels' own weight file (RDNA3's operand layouts, packaging/build_engine_models.py), else the model's
            const std::string weightName = "/weights-" + stage.name + "m.bin";
            auto weights = readFile((std::filesystem::exists(kernels + weightName) ? kernels : modelDirectory) + weightName);
            uint32_t layout[4]{};
            hipDeviceptr_t global = nullptr;
            size_t bytes = 0;
            if (hipModuleGetGlobal(&global, &bytes, module, "rr2_v_layout") == hipSuccess && bytes == sizeof(layout)) {
                hipCheck(hipMemcpyDtoH(layout, global, sizeof(layout)), "hipMemcpyDtoH(rr2_v_layout)");
                const uint32_t count = layout[0], heads = layout[1];
                if (!count || count % 16 || !heads ||
                    uint64_t(layout[2]) + uint64_t(layout[3]) * (heads - 1) + uint64_t(count / 16) * 512 > weights.size())
                    throw std::runtime_error(code_name + ": weights do not match its V layout");
                for (uint32_t h = 0; h < heads; ++h)
                    for (uint32_t t = 0; t < count / 16 * 2; ++t) {
                        uint8_t* tile = weights.data() + layout[2] + layout[3] * h + 256 * t;
                        for (int r = 0; r < 16; ++r)
                            for (int c = 0; c < r; ++c) std::swap(tile[16 * r + c], tile[16 * c + r]);
                    }
            }
            // the kernel's own weight offsets are compile-time constants: keep a zero tail past the file, as vkhip's
            // carve did for these stages
            const size_t tail = 65536;
            hipCheck(hipMalloc(&stage.weights, weights.size() + tail), "hipMalloc(weights)");
            hipCheck(hipMemset(stage.weights, 0, weights.size() + tail), "hipMemset(weights)");
            hipCheck(hipMemcpy(stage.weights, weights.data(), weights.size(), hipMemcpyHostToDevice), "hipMemcpy(weights)");
            uint32_t threads = 32;
            if (hipModuleGetGlobal(&global, &bytes, module, "rr2_threads") == hipSuccess && bytes == 4)
                hipCheck(hipMemcpyDtoH(&threads, global, 4), "hipMemcpyDtoH(rr2_threads)");
            if (threads < 32 || threads > 1024 || threads % 32) throw std::runtime_error(code_name + ": invalid workgroup size");
            stage.threads = threads;
            // the phases, when the package has all of them and the model's rr.txt their parts (D4R_HIP_RR_PHASES lists
            // the stages that take them, default all; empty: none)
            const auto phased = phaseLines.find(stage.name);
            static const char* only = std::getenv("D4R_HIP_RR_PHASES");
            const bool wanted = !only || (std::string(" ") + only + " ").find(" " + stage.name + " ") != std::string::npos;
            if (phased != phaseLines.end() && wanted) {
                const int count = phased->second.extended ? 5 : 4;
                bool all = true;
                for (int k = 0; k < count; ++k)
                    all = all && std::filesystem::exists(kernels + "/" + code_name + "_p" + std::to_string(k + 1) + ".hsaco");
                for (int k = 0; all && k < count; ++k) {
                    const std::string phaseName = code_name + "_p" + std::to_string(k + 1);
                    auto phaseCode = readFile(kernels + "/" + phaseName + ".hsaco");
                    hipModule_t phaseModule = nullptr;
                    hipCheck(hipModuleLoadData(&phaseModule, phaseCode.data()), ("hipModuleLoadData(" + phaseName + ")").c_str());
                    n.modules.push_back(phaseModule);
                    hipCheck(hipModuleGetFunction(&stage.phase[k], phaseModule, phaseName.c_str()),
                             ("hipModuleGetFunction(" + phaseName + ")").c_str());
                    uint32_t t = 32;
                    if (hipModuleGetGlobal(&global, &bytes, phaseModule, "rr2_threads") == hipSuccess && bytes == 4)
                        hipCheck(hipMemcpyDtoH(&t, global, 4), "hipMemcpyDtoH(rr2_threads)");
                    if (t < 32 || t > 1024 || t % 32) throw std::runtime_error(phaseName + ": invalid workgroup size");
                    stage.phaseThreads[k] = t;
                }
                if (all) {
                    stage.heads = phased->second.heads;
                    stage.branches = phased->second.branches;
                }
                else
                    std::fill(std::begin(stage.phase), std::end(stage.phase), nullptr);
            }
            n.f.push_back(std::move(stage));
        }
        // the block's launches are per stage index (encoder 0's is the graph's first)
        n.stageAt.assign(FCount, nullptr);
        for (auto& stage : n.f) n.stageAt[stage.index] = &stage;
        if (n.stageAt[FDec0B]) {
            // its surfaces at the render size: 176 RGBA8 SNORM, 184 and 192 RGBA8, 200 RGBA16F (the table's order)
            const hipArray_Format formats[4] = {HIP_AD_FORMAT_SIGNED_INT8, HIP_AD_FORMAT_UNSIGNED_INT8, HIP_AD_FORMAT_UNSIGNED_INT8,
                                                HIP_AD_FORMAT_HALF};
            uint32_t table[32]{};
            for (int k = 0; k < 4; ++k) {
                createStaging(device, n.fOut[k], renderWidth, renderHeight, formats[k], 4, true);
                std::memcpy(table + 8 * k, n.fOut[k].image.t, 32);
            }
            hipCheck(hipMalloc(&n.fTable, sizeof(table)), "hipMalloc(decoder 0 descriptors)");
            hipCheck(hipMemcpy(n.fTable, table, sizeof(table), hipMemcpyHostToDevice), "hipMemcpy(decoder 0 descriptors)");
            n.fDec0b = true;
        }
    }

    // the engine's half of the interface
    link.network = this;
    if (n.fDec0b) {
        const DXGI_FORMAT formats[4] = {DXGI_FORMAT_R8G8B8A8_SNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
                                        DXGI_FORMAT_R16G16B16A16_FLOAT};
        for (int k = 0; k < 4; ++k)
            link.fBack[k] = {n.fOut[k].resource.Get(), formats[k], n.fOut[k].width, n.fOut[k].height, n.fOut[k].pitch};
    }
    if (!presetF) {
        for (int i = 0; i < 3; ++i) {
            link.front[i] = {n.staging[i].resource.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, n.staging[i].width,
                                  n.staging[i].height, n.staging[i].pitch};
            const int back = i + 3;
            link.back[i] = {n.staging[back].resource.Get(),
                                 i == 0 ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R8G8B8A8_SNORM,
                                 n.staging[back].width, n.staging[back].height, n.staging[back].pitch};
        }
    }
}
HipNetworkRr::~HipNetworkRr() = default;

const ExternalNetworkRr& HipNetworkRr::external() const { return link; }
bool HipNetworkRr::runs(unsigned index) const {
    if (impl->presetF) return index < impl->stageAt.size() && impl->stageAt[index] != nullptr;
    return (index >= 1 && index <= DeCount) || (index == 0 && impl->g11Enc0);
}
void HipNetworkRr::stage(unsigned index, const void* block, size_t bytes, uint32_t gx, uint32_t gy, uint32_t shift) {
    auto& n = *impl;
    if (!runs(index)) throw std::runtime_error("the network has no stage " + std::to_string(index));
    if (!block || !bytes) throw std::runtime_error("a network stage needs its parameter block");
    Impl::Queued q;
    q.index = index;
    q.gx = gx;
    q.gy = gy;
    q.shift = shift;
    if (n.presetF) {
        q.block.assign(static_cast<const uint8_t*>(block), static_cast<const uint8_t*>(block) + bytes);
    } else {
        // the engine's stage block: the level's dimensions and the arena's input, skip, output and merge regions
        if (bytes < 64) throw std::runtime_error("unexpected Ray Reconstruction stage block");
        const uint8_t* b = static_cast<const uint8_t*>(block);
        std::memcpy(&q.ex, b + 0, 4);
        std::memcpy(&q.ey, b + 4, 4);
        std::memcpy(&q.in, b + 8, 8);
        std::memcpy(&q.skip, b + 24, 8);
        std::memcpy(&q.out, b + 48, 8);
        std::memcpy(&q.merge, b + 56, 8);
        if (n.g11) q.block.assign(b, b + bytes);
        if (index == 0) {   // encoder 0: the block, then the gather records' offset and size in the arena
            if (bytes < 16 + 64) throw std::runtime_error("encoder 0's block has no gather records");
            std::memcpy(&q.gatherAt, b + bytes - 16, 8);
            std::memcpy(&q.gatherBytes, b + bytes - 8, 8);
            q.block.resize(bytes - 16);
            if (!q.gatherBytes || q.gatherAt + q.gatherBytes > n.arenaBytes) throw std::runtime_error("the gather records lie outside the arena");
        }
    }
    // A frame records its stages in ascending order. A lower or equal index starts a new frame: the stages still
    // queued belong to one that never ran (a discarded command list or a missed split).
    if (!n.queued.empty() && index <= n.queued.back().index) n.queued.clear();
    n.queued.push_back(std::move(q));
}
void HipNetworkRr::run() {
    auto& n = *impl;
    if (n.queued.empty()) throw std::runtime_error("no Ray Reconstruction stage was recorded");
    hipCheck(hipEventRecord(n.start, n.stream), "hipEventRecord");
    static const char* stageTimes = std::getenv("D4R_HIP_RR_STAGE_TIMES");
    if (n.presetF && stageTimes && *stageTimes) {
        // timing only (D4R_HIP_RR_STAGE_TIMES=FILE, with D4R_D3DHIP_SYNC=cpu): the stages one by one between events, their
        // average times written to FILE every 60 frames
        const hipGraphExec_t graph = n.prepareF();
        (void)graph;
        Impl::FSlot& s = n.slots[n.slot ^ 1];
        static std::vector<hipEvent_t> marks;
        static std::vector<double> sums;
        static uint32_t timed = 0;
        if (marks.size() < n.queued.size() + 1) {
            marks.resize(n.queued.size() + 1);
            for (auto& e : marks) hipCheck(hipEventCreate(&e), "hipEventCreate(stage times)");
            sums.assign(n.queued.size(), 0.0);
        }
        hipCheck(hipEventRecord(marks[0], n.stream), "hipEventRecord");
        for (size_t i = 0; i < n.queued.size(); ++i) {
            n.launchF(*n.stageAt[n.queued[i].index], n.queued[i], static_cast<uint8_t*>(s.device) + s.key[4 * i + 3]);
            hipCheck(hipEventRecord(marks[i + 1], n.stream), "hipEventRecord");
        }
        hipCheck(hipStreamSynchronize(n.stream), "hipStreamSynchronize");
        for (size_t i = 0; i < n.queued.size(); ++i) {
            float ms = 0;
            hipCheck(hipEventElapsedTime(&ms, marks[i], marks[i + 1]), "hipEventElapsedTime");
            sums[i] += ms;
        }
        if (++timed % 60 == 0) {
            if (FILE* f = std::fopen(stageTimes, "w")) {
                double total = 0;
                for (size_t i = 0; i < n.queued.size(); ++i) {
                    std::fprintf(f, "%-8s %8.3f ms\n", n.stageAt[n.queued[i].index]->name.c_str(), sums[i] / timed);
                    total += sums[i] / timed;
                }
                std::fprintf(f, "total    %8.3f ms (%u frames)\n", total, timed);
                std::fclose(f);
            }
        }
    } else if (n.presetF) {
        hipCheck(hipGraphLaunch(n.prepareF(), n.stream), "hipGraphLaunch(rr2)");
    } else {
        n.launchDe();
    }
    if (n.presetF) n.copyFOut();
    hipCheck(hipEventRecord(n.stop, n.stream), "hipEventRecord");
    hipCheck(hipStreamSynchronize(n.stream), "hipStreamSynchronize");
    float milliseconds = 0;
    hipCheck(hipEventElapsedTime(&milliseconds, n.start, n.stop), "hipEventElapsedTime");
    n.milliseconds = milliseconds;
    ++n.frame;
    n.queued.clear();
}
void HipNetworkRr::useFence(ID3D12Fence* fence) {
    if (!fence) throw std::runtime_error("no shared fence");
    HANDLE handle = nullptr;
    if (FAILED(impl->device->CreateSharedHandle(fence, nullptr, GENERIC_ALL, nullptr, &handle)))
        throw std::runtime_error("CreateSharedHandle failed for the network's fence (create it with D3D12_FENCE_FLAG_SHARED)");
    hipExternalSemaphoreHandleDesc desc{};
    desc.type = hipExternalSemaphoreHandleTypeD3D12Fence;
    desc.handle.win32.handle = handle;
    hipExternalSemaphore_t imported = nullptr;
    const hipError_t result = hipImportExternalSemaphore(&imported, &desc);
    CloseHandle(handle);   // the import holds its own reference
    hipCheck(result, "hipImportExternalSemaphore (D3D12 fence)");
    if (impl->fence) (void)hipDestroyExternalSemaphore(impl->fence);
    impl->fence = imported;
}
void HipNetworkRr::launchAfter(uint64_t wait, uint64_t signal) {
    auto& n = *impl;
    if (!n.fence) throw std::runtime_error("launchAfter() needs useFence() first");
    if (n.queued.empty()) throw std::runtime_error("no Ray Reconstruction stage was recorded");
    // the parameter copy (when there is one) goes ahead of the wait: the blocks are the network's own memory
    const hipGraphExec_t graph = n.presetF ? n.prepareF() : nullptr;
    hipExternalSemaphoreWaitParams waitParams{};
    waitParams.params.fence.value = wait;
    hipCheck(hipWaitExternalSemaphoresAsync(&n.fence, &waitParams, 1, n.stream), "hipWaitExternalSemaphoresAsync");
    hipCheck(hipEventRecord(n.start, n.stream), "hipEventRecord");
    if (n.presetF) {
        hipCheck(hipGraphLaunch(graph, n.stream), "hipGraphLaunch(rr2)");
        n.copyFOut();
    }
    else n.launchDe();   // presets D and E: the staged images' copies around the stages are on the stream too
    hipCheck(hipEventRecord(n.stop, n.stream), "hipEventRecord");
    hipExternalSemaphoreSignalParams signalParams{};
    signalParams.params.fence.value = signal;
    hipCheck(hipSignalExternalSemaphoresAsync(&n.fence, &signalParams, 1, n.stream), "hipSignalExternalSemaphoresAsync");
    ++n.frame;
    n.queued.clear();
}
void HipNetworkRr::finish() {
    auto& n = *impl;
    hipCheck(hipStreamSynchronize(n.stream), "hipStreamSynchronize");
    if (n.frame) {
        float milliseconds = 0;
        if (hipEventElapsedTime(&milliseconds, n.start, n.stop) == hipSuccess) n.milliseconds = milliseconds;
    }
}
float HipNetworkRr::lastMilliseconds() { return impl->milliseconds; }
uint32_t HipNetworkRr::frames() const { return impl->frame; }
} // namespace d4r::dx
