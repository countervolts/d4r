#include "runtime_d3d12.h"
#include "parameter_writer.h"
#include "runtime_m_rdna3.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace d4r::dx {
namespace {
void check(HRESULT result, const char* operation) {
    if (FAILED(result)) {
        char text[32]; std::snprintf(text, sizeof(text), "0x%08lx", static_cast<unsigned long>(result));
        throw std::runtime_error(std::string(operation) + ": HRESULT " + text);
    }
}
#define DXCHECK(call) check((call), #call)

// The reserved register space AMD's driver reads the WMMA intrinsics from (ags_wmma.hlsli).
constexpr UINT AgsSpace = 0x7fff0ade;
// Engine-owned per-frame parameter blocks, one buffer: copied into place (parameter_writer.h) at the start of every
// recording, read by the stages as structured views (and the exposure pass writes its fields into the first two).
// Structured views use multiples of their block size. CBV layers instead use
// 256-byte-aligned addresses and a 512-byte stride for their 448-byte blocks.
constexpr UINT64 alignParamOffset(UINT64 minOffset, UINT64 elementSize, UINT64 align = 16) {
    UINT64 step = elementSize;
    while (step % align != 0) step += elementSize;
    return ((minOffset + step - 1) / step) * step;
}
constexpr UINT64 InputOffset = 0;
constexpr UINT64 OutputOffset = alignParamOffset(sizeof(InputParams), sizeof(OutputParams));
constexpr UINT64 ExposureOffset = alignParamOffset(OutputOffset + sizeof(OutputParams), sizeof(ExposureParams));
constexpr UINT64 LayerOffset = alignParamOffset(ExposureOffset + sizeof(ExposureParams), sizeof(KLayerParams));
constexpr UINT64 CbvLayerOffset = ((LayerOffset + 255) / 256) * 256, CbvLayerStride = 512;
constexpr UINT64 ParamsBytes = CbvLayerOffset + uint64_t(KLayers) * CbvLayerStride;
static_assert(CbvLayerOffset % D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT == 0 &&
              CbvLayerStride % D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT == 0 && CbvLayerStride >= sizeof(KLayerParams));
static_assert(OutputOffset % 16 == 0 && OutputOffset % sizeof(OutputParams) == 0 && OutputOffset >= sizeof(InputParams));
static_assert(ExposureOffset % 16 == 0 && ExposureOffset % sizeof(ExposureParams) == 0 && ExposureOffset >= OutputOffset + sizeof(OutputParams));
static_assert(LayerOffset % sizeof(KLayerParams) == 0 && LayerOffset >= ExposureOffset + sizeof(ExposureParams));

ComPtr<ID3D12Resource> buffer(ID3D12Device* device, UINT64 bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state,
                              D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    D3D12_HEAP_PROPERTIES properties{heap};
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; desc.Width = std::max<UINT64>(bytes, 16);
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1; desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; desc.Flags = flags;
    ComPtr<ID3D12Resource> resource;
    DXCHECK(device->CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&resource)));
    return resource;
}
ComPtr<ID3D12Resource> texture(ID3D12Device* device, UINT width, UINT height, DXGI_FORMAT format) {
    D3D12_HEAP_PROPERTIES properties{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; desc.Width = width; desc.Height = height;
    desc.DepthOrArraySize = desc.MipLevels = 1; desc.Format = format; desc.SampleDesc.Count = 1;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> resource;
    DXCHECK(device->CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                            nullptr, IID_PPV_ARGS(&resource)));
    return resource;
}
D3D12_RESOURCE_BARRIER transition(ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
    return barrier;
}
void uavBarrier(ID3D12GraphicsCommandList* list, ID3D12Resource* resource = nullptr) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.UAV.pResource = resource;
    list->ResourceBarrier(1, &barrier);
}
void uavBarriers(ID3D12GraphicsCommandList* list, std::initializer_list<ID3D12Resource*> resources) {
    D3D12_RESOURCE_BARRIER b[8]{};
    UINT n = 0;
    for (ID3D12Resource* r : resources) {
        if (!r || n >= 8) continue;
        b[n].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b[n].UAV.pResource = r;
        ++n;
    }
    if (n) list->ResourceBarrier(n, b);
}
// The shader-readable format of a game texture
DXGI_FORMAT readFormat(DXGI_FORMAT format) {
    switch (format) {
    case DXGI_FORMAT_D32_FLOAT: case DXGI_FORMAT_R32_TYPELESS: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_D24_UNORM_S8_UINT: case DXGI_FORMAT_R24G8_TYPELESS: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: case DXGI_FORMAT_R32G8X24_TYPELESS: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    case DXGI_FORMAT_D16_UNORM: case DXGI_FORMAT_R16_TYPELESS: return DXGI_FORMAT_R16_UNORM;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case DXGI_FORMAT_R16G16_TYPELESS: return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R32G32_TYPELESS: return DXGI_FORMAT_R32G32_FLOAT;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
    default: return format;
    }
}
DXGI_FORMAT textureFormat(const FrameTexture& t) {
    return t.format != DXGI_FORMAT_UNKNOWN ? t.format : readFormat(t.resource->GetDesc().Format);
}

#include "capture_d3d12.h"

// ---------------------------------------------------------------- pipelines
// A stage's bindings, in the shaders' numbering: binding N is register tN or uN (one descriptor table, slot N).
enum class Bind { None, Texture, Raw, Structured, RwStructured, RwRaw, RwTexture, Typed, RwTyped, Typed4, RwTyped4 };
struct Binding { Bind kind = Bind::None; UINT stride = 0; bool linear = false; DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN; };
struct Pipeline {
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> state;
    std::vector<Binding> bindings;
    bool ags = false;     // root parameter 1: the AGS intrinsic UAV
    bool layerCbv = false;
    UINT constants = 0;    // the last root parameter: 32-bit constants, b0 (warm_k.hlsl, output_k64.hlsl); b1 beside a layer's buffer (flow.hlsli)
    void create(ID3D12Device* device, const std::vector<char>& dxil, std::vector<Binding> table, bool wmma, bool cbv = false, const char* name = nullptr, UINT words = 0) {
        bindings = std::move(table); ags = wmma; layerCbv = cbv; constants = words;
        std::vector<D3D12_DESCRIPTOR_RANGE> ranges;
        std::vector<D3D12_STATIC_SAMPLER_DESC> samplers;
        for (UINT i = 0; i < bindings.size(); ++i) {
            const auto kind = bindings[i].kind;
            if (kind == Bind::None) continue;
            const bool srv = kind == Bind::Texture || kind == Bind::Raw || kind == Bind::Structured || kind == Bind::Typed || kind == Bind::Typed4;
            ranges.push_back({srv ? D3D12_DESCRIPTOR_RANGE_TYPE_SRV : D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, i, 0, i});
            if (kind == Bind::Texture) {
                D3D12_STATIC_SAMPLER_DESC s{};
                s.Filter = bindings[i].linear ? D3D12_FILTER_MIN_MAG_MIP_LINEAR : D3D12_FILTER_MIN_MAG_MIP_POINT;
                s.AddressU = s.AddressV = s.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
                s.MaxLOD = D3D12_FLOAT32_MAX; s.ShaderRegister = i; s.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
                s.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
                samplers.push_back(s);
            }
        }
        D3D12_ROOT_PARAMETER parameters[4]{};
        parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        parameters[0].DescriptorTable = {UINT(ranges.size()), ranges.data()};
        parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        parameters[1].Descriptor = {0, AgsSpace};
        parameters[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        UINT count = ags ? 2 : 1;
        if (layerCbv) {
            auto& cb = parameters[count++];
            cb.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
            cb.Descriptor = {0, 0}; cb.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        }
        if (constants) {
            auto& root32 = parameters[count++];
            root32.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            root32.Constants = {layerCbv ? 1u : 0u, 0, constants}; root32.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        }
        D3D12_ROOT_SIGNATURE_DESC desc{count, parameters, UINT(samplers.size()), samplers.data(), D3D12_ROOT_SIGNATURE_FLAG_NONE};
        ComPtr<ID3DBlob> blob, error;
        if (FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error)))
            throw std::runtime_error(std::string("root signature: ") + (error ? static_cast<const char*>(error->GetBufferPointer()) : "?"));
        DXCHECK(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)));
        D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature = root.Get(); pso.CS = {dxil.data(), dxil.size()};
        DXCHECK(device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&state)));
        if (const char* directory = std::getenv("D4R_D3D12_DUMP_DIR"); directory && *directory && name) {
            std::filesystem::create_directories(directory);
            auto save = [&](const char* suffix, const void* data, size_t bytes) {
                const auto path = std::filesystem::path(directory) / (std::string(name) + suffix);
                std::ofstream file(path, std::ios::binary);
                file.write(static_cast<const char*>(data), std::streamsize(bytes));
                if (!file) throw std::runtime_error("cannot write pipeline diagnostic: " + path.string());
            };
            save(".dxil", dxil.data(), dxil.size());
            save(".rootsig", blob->GetBufferPointer(), blob->GetBufferSize());
            ComPtr<ID3DBlob> cached;
            if (SUCCEEDED(state->GetCachedBlob(&cached)))
                save(".cached-pso", cached->GetBufferPointer(), cached->GetBufferSize());
        }
    }
    explicit operator bool() const { return state != nullptr; }
};
const Binding T{Bind::Texture}, TL{Bind::Texture, 0, true}, N{};
Binding rw(UINT stride) { return {Bind::RwStructured, stride}; }
std::vector<Binding> layerBindings(bool cbv = false, bool srvInputs = false, bool headTokOut = false, bool rawTokens = false) {
    const Binding sr{Bind::Structured, 8};
    const Binding tok = rawTokens ? Binding{Bind::RwRaw} : rw(8);
    return {cbv ? N : rw(sizeof(KLayerParams)), {Bind::Raw}, srvInputs ? sr : tok, srvInputs ? sr : tok, tok, headTokOut ? Binding{Bind::RwTexture} : tok};
}
std::vector<Binding> layerSplitBindings(bool cbv = false) {
    const Binding tok{Bind::RwRaw};
    return {cbv ? N : rw(sizeof(KLayerParams)), {Bind::Raw}, tok, tok, tok, tok, tok};
}
// planes: the colour history as three images (d3d12_history_planes.bin): input binding 7 and output bindings 12 - 15
// nearest: the input stage (binding 8) tells the output stage (binding 5, else the depth texture) which texel has a pixel's motion
// waits: an output stage without a barrier in front of it (output_k64.hlsl K_CHAIN), with the layers' flags (16, 17) and a coherent head (18)
std::vector<Binding> inputBindings(bool srvParams = false, bool cbvParams = false, bool planes = false, bool nearest = false) {
    std::vector<Binding> b{cbvParams ? Binding{Bind::None} : (srvParams ? Binding{Bind::Raw} : rw(sizeof(InputParams))), T, TL, T, T, TL, rw(8)};
    if (planes) b.push_back(TL);
    if (nearest) { b.resize(8); b.push_back({Bind::RwRaw}); }
    return b;
}
// the input stage inside the first layer (front_k64.hlsli): that stage's, then the layer's outputs, the flags and the layer's weights
std::vector<Binding> frontBindings(bool streamed) {
    auto b = inputBindings(true, false, true, true);
    b.insert(b.end(), 3, {Bind::RwRaw});
    b.push_back({streamed ? Bind::RwRaw : Bind::Raw});
    return b;
}
std::vector<Binding> outputBindings(bool srvParamsHead = false, bool cbvParams = false, bool planes = false, bool waits = false) {
    const Binding image{Bind::RwTexture};
    std::vector<Binding> b{cbvParams ? Binding{Bind::None} : (srvParamsHead ? Binding{Bind::Raw} : rw(sizeof(OutputParams))), T, TL, TL, T, T, image, image, image, image,
                           srvParamsHead ? Binding{Bind::Raw} : Binding{Bind::RwRaw}, {Bind::Structured, 16}};
    if (planes) b.insert(b.end(), {TL, TL, image, image});
    if (waits) { b.resize(16); b.insert(b.end(), {{Bind::RwRaw}, {Bind::Raw}, {Bind::RwRaw}}); }
    return b;
}
std::vector<Binding> exposure0Bindings() { return {rw(sizeof(ExposureParams)), T, rw(4)}; }
std::vector<Binding> exposure1Bindings() { return {rw(sizeof(ExposureParams)), rw(4), rw(8), rw(4), rw(4), T}; }
std::vector<Binding> exposure2Bindings() { return {{Bind::Raw}, T, {Bind::RwRaw}, rw(8), rw(4), rw(4), T}; }

// int casts: older mingw-w64 headers (the glibc 2.41 build image) declare the enum's operator| without constexpr
constexpr D3D12_RESOURCE_STATES ParamsReadState = static_cast<D3D12_RESOURCE_STATES>(
    int(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) | int(D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER));

const char* const Stages[] = {"input_k", "output_k", "exposure_k0", "exposure_k1"};
} // namespace

// ---------------------------------------------------------------- descriptors
struct Heap {
    ComPtr<ID3D12DescriptorHeap> gpu, cpu;     // shader-visible, and its CPU-only twin for UAV clears
    UINT increment = 0, size = 0;
    void create(ID3D12Device* device, UINT count) {
        size = count;
        D3D12_DESCRIPTOR_HEAP_DESC desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, count, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
        DXCHECK(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&gpu)));
        desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
        DXCHECK(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&cpu)));
        increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
    D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle(UINT i) const { auto h = gpu->GetCPUDescriptorHandleForHeapStart(); h.ptr += SIZE_T(i) * increment; return h; }
    D3D12_CPU_DESCRIPTOR_HANDLE cpuOnly(UINT i) const { auto h = cpu->GetCPUDescriptorHandleForHeapStart(); h.ptr += SIZE_T(i) * increment; return h; }
    D3D12_GPU_DESCRIPTOR_HANDLE gpuHandle(UINT i) const { auto h = gpu->GetGPUDescriptorHandleForHeapStart(); h.ptr += UINT64(i) * increment; return h; }
};

struct Model::Impl {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12Resource> weights, lut, upload;
    UINT64 tablesAt = 0;        // where the tables that output_k reads begin in lut: behind the model's own, which output_k*_h40 reads, those of kPreparedTables
    // the network with every rounding of NVIDIA's kernels (<layer>_x64*.dxil, compile_k.py exact_layers) instead of the fast one
    bool exact = false;
    bool fast = false; // [DLSS] Speed = fast, where the package has both sets
    // layer_k_stream.hlsl's and layer_k_x64.hlsl's layers: their weights in the order of use, in a buffer of their own that the
    // shaders could write (they never do: AMD's compiler keeps the loads of such a buffer where they are, between barriers)
    ComPtr<ID3D12Resource> stream;
    std::vector<char> streamData;
    std::array<bool, KLayers> streamed{};
    Pipeline warm, warmStream;      // warm_k.hlsl
    KModelData data;
    struct SplitLayer {
        std::array<Pipeline, 6> phase, chain;       // chain: <layer>_s<n>_chain.dxil, without barriers between the phases either
        std::array<uint32_t, 6> z{};
        bool active = false, chains = false;
    };
    std::array<Pipeline, KLayers> network;
    std::array<SplitLayer, KLayers> split;
    // <layer>_chain.dxil: the layer without a barrier to its neighbours that have one too (layer_k_t.hlsl K_CHAIN)
    std::array<Pipeline, KLayers> chain;
    bool outputWaits = false;       // the same for the output stage (output_k*_chain.dxil), layer KLayers here
    bool pieces = false;            // a dispatch of any layer can have some of its windows (kTwoParts)
    uint32_t lanes = 0;             // the GPU's
    bool links(unsigned i) const { return i == KLayers ? outputWaits : chain[i].state || split[i].chains; }
    bool chained(unsigned i) const { return i > 0 && i <= KLayers && links(i) && links(i - 1); }  // no barrier before layer i
    bool chains(unsigned i) const { return split[i].chains || chained(i) || chained(i + 1); }     // runs its chain shaders
    bool hasChain = false;
    bool hasSplit = false;
    Pipeline input, output, outputRgb10, tok;
    // input_k64.hlsl with fewer texels a row of its shared memory (compile_k.py INPUT_ROWS), for the ratios of render to output at
    // which a group's 32 pixels, a neighbour at either side and one of rounding need no more
    static constexpr std::array<unsigned, 2> InputRows{20, 24};
    std::array<Pipeline, InputRows.size()> inputRows;
    // input_k*_enc0*_chain.dxil: the input stage inside the first layer (front_k64.hlsli), with 24 texels a row, and for the ratios that need more
    std::array<Pipeline, 2> front;
    bool strict = false;        // the package has them, with output_k64.hlsl: stages with NVIDIA's roundings
    const Pipeline& inputStage(const InputParams& p) const {
        const float texels = 31.f * std::max(p.out2rnd[0], p.out2rnd[1]) + 3.01f;
        for (size_t i = 0; i < InputRows.size(); ++i)
            if (inputRows[i].state && texels <= float(InputRows[i])) return inputRows[i];
        return input;
    }
    const Pipeline& frontStage(const InputParams& p) const { return front[&inputStage(p) == &input]; }
    // The second one holds ten rows of texels for eight of pixels. At (nearly) the output's size the rounding can ask for an eleventh, where a
    // pixel lies half a texel from two of them: such a frame takes the input stage by itself
    static bool frontHolds(const InputParams& p) {
        const float ratio = p.out2rnd[1], jitter = p.rndOffs[1] - std::floor(p.rndOffs[1]);
        return 7.f * ratio + 3.01f <= 10.f || (ratio == 1.f && std::abs(jitter - .5f) > .01f);
    }
    // a compact-head package's output stages for the 40 head values an external network writes (output_k*_h40)
    Pipeline outputH40, outputRgb10H40;
    std::array<Pipeline, 2> exposure;
    Pipeline exposureOne;
    bool uploaded = false, hasExposure = false, hasExpOne = false, layerCbv = false, srvParamsHead = false, srvLayerInputs = false, cbvParams = false, dec0TokOut = false, rawLayerTokens = false, hiresR16G16 = false, compactHead = false, historyPlanes = false, nearestTexels = false;
    bool dxilNetwork = true, portableRelu = false;
    unsigned linearLighting = 0;
    UINT64 layerParamOffset(UINT i) const { return layerCbv ? CbvLayerOffset + i * CbvLayerStride : LayerOffset + i * sizeof(KLayerParams); }
    std::mutex setup; // execute: one setup list at a time
};

std::string Model::missingShaders(const std::string& directory) {
    std::string missing;
    auto need = [&](const std::string& name) { if (!fileExists(directory + "/" + name + ".dxil")) missing += (missing.empty() ? "" : ", ") + name + ".dxil"; };
    for (auto name : KLayerNames) need(name);
    need("input_k"); need("output_k");
    return missing;
}

Model::Model(ID3D12Device* device, const std::string& directory, bool gfx12Wmma) : impl(std::make_unique<Impl>()) {
    auto& m = *impl;
    m.device = device;
    D3D12_FEATURE_DATA_SHADER_MODEL model{D3D_SHADER_MODEL_6_6};
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 options1{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 options4{};
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model))) || model.HighestShaderModel < D3D_SHADER_MODEL_6_6)
        throw std::runtime_error("the device does not support Shader Model 6.6");
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &options1, sizeof(options1))) ||
        !options1.WaveOps || options1.WaveLaneCountMin > 32 || options1.WaveLaneCountMax < 64)
        throw std::runtime_error("the device does not run both wave32 and wave64 compute shaders");
    m.lanes = options1.TotalLaneCount;
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &options4, sizeof(options4))) || !options4.Native16BitShaderOpsSupported)
        throw std::runtime_error("the device has no native 16-bit shader operations");
    if (auto missing = missingShaders(directory); !missing.empty())
        throw std::runtime_error("the model has no D3D12 shaders (" + missing + "): rebuild it with compile_k.py on Windows");
    m.data = loadKModel(directory, false);
    m.layerCbv = fileExists(directory + "/d3d12_layer_cbv.bin");
    bool tiledWeights = false;
    if (m.layerCbv) {
        const auto marker = readFile(directory + "/d3d12_layer_cbv.bin");
        const unsigned revision = marker.size() == 8 && !std::memcmp(marker.data(), "D4RCBV", 6) ? unsigned(marker[6] - '0') * 10 + unsigned(marker[7] - '0') : 0;
        if (revision < 1 || revision > 12)
            throw std::runtime_error("incompatible D3D12 layer constant-buffer marker");
        tiledWeights = revision >= 2;
        m.srvParamsHead = revision >= 3;
        m.srvLayerInputs = revision == 4;
        m.cbvParams = revision == 5;
        m.dec0TokOut = revision >= 6;
        m.rawLayerTokens = revision >= 7;
        m.hiresR16G16 = revision >= 8;
        m.compactHead = revision >= 9;
        m.nearestTexels = revision >= 10;
        m.pieces = revision >= 11;
        if (revision >= 12) {
            const auto prepared = kPreparedTables(m.data.lut);
            m.tablesAt = m.data.lut.size();
            m.data.lut.insert(m.data.lut.end(), prepared.begin(), prepared.end());
        }
    }
    if (fileExists(directory + "/d3d12_history_planes.bin")) {
        const auto marker = readFile(directory + "/d3d12_history_planes.bin");
        if (marker.size() != 8 || std::memcmp(marker.data(), "D4RH0001", 8))
            throw std::runtime_error("unsupported history layout: " + directory + "/d3d12_history_planes.bin");
        m.historyPlanes = true;
    }
    const std::string packedPath = directory + "/weights_d3d12.bin";
    if (tiledWeights) {
        const auto packed = readFile(packedPath);
        if (packed.size() != m.data.weights.size() + 8 || std::memcmp(packed.data(), "D4RWTB01", 8))
            throw std::runtime_error("incompatible D3D12 tiled weights");
        m.data.weights.assign(packed.begin() + 8, packed.end());
    } else if (fileExists(packedPath)) {
        throw std::runtime_error("D3D12 tiled weights require the D4RCBV02 package marker");
    }
    m.weights = buffer(device, m.data.weights.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
    m.lut = buffer(device, m.data.lut.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
    auto shader = [&](const std::string& name) { return readFile(directory + "/" + name + ".dxil"); };
    // Pipeline creation fails on a driver without AGS's WMMA: the network then cannot run on this device.
    // A Windows package's layers are built for one WMMA register layout (compile_k.py, d3d12_k_layout.bin): "gfx12"
    // (the transposed and phase-split kernels, layer_k_t*.hlsl, and the compact head output_k reads with them) runs on
    // RDNA 4 only, "portable" (layer.comp) on any WMMA GPU. A package without the marker is a gfx12 one, which the
    // Windows build always was. On another GPU a gfx12 package's DXIL network is unusable (dxilNetwork).
    bool portable = false;
    if (m.layerCbv && fileExists(directory + "/d3d12_k_layout.bin")) {
        const auto layout = readFile(directory + "/d3d12_k_layout.bin");
        portable = layout.size() == 16 && !std::memcmp(layout.data(), "D4RKLY01portable", 16);
    }
    if (portable && fileExists(directory + "/d3d12_k_relu.bin")) {
        const auto relu = readFile(directory + "/d3d12_k_relu.bin");
        m.portableRelu = relu.size() == 8 && !std::memcmp(relu.data(), "D4RKRL01", 8);
    }
    if (!gfx12Wmma && m.layerCbv) {
        const auto marker = readFile(directory + "/d3d12_layer_cbv.bin");
        const bool vkd3d = marker.size() == 8 && (!std::memcmp(marker.data(), "D4RCBV01", 8) || !std::memcmp(marker.data(), "D4RCBV02", 8));
        m.dxilNetwork = vkd3d || portable;
    }
    // the layers in several dispatches: a gfx12 package's (layer_k_deep.hlsl) on RDNA 4, a portable package's
    // (layer_k_groups.hlsl) on the other GPUs. Those have not been run on RDNA 4, which keeps the portable whole layers
    const auto on = [](const char* name) { const char* v = std::getenv(name); return v && !std::strcmp(v, "1"); };
    const bool allowSplit = gfx12Wmma != portable && !on("D4R_K_NO_SPLIT");
    const bool exactSet = allowSplit && !portable && m.compactHead && fileExists(directory + "/weights_x64_d3d12.bin");
    m.exact = exactSet && (!on("D4R_ENGINE_K_FAST") || on("D4R_PREFER_ACCURACY"));
    m.fast = exactSet && !m.exact; // elsewhere there is one set, and the setting changes nothing
    const std::string set = m.exact ? "_x64" : "";      // of the network's files
    const std::string streamPath = directory + (m.exact ? "/weights_x64_d3d12.bin" : "/weights_stream_d3d12.bin");
    if (m.dxilNetwork && fileExists(streamPath)) {
        m.streamData = readFile(streamPath);
        uint32_t layers = 0;
        if (m.streamData.size() <= 16 || std::memcmp(m.streamData.data(), "D4RWST01", 8) || !m.layerCbv || !m.rawLayerTokens || m.srvLayerInputs)
            throw std::runtime_error("incompatible D3D12 weight stream");
        std::memcpy(&layers, m.streamData.data() + 8, 4);
        for (unsigned i = 0; i < KLayers; ++i) m.streamed[i] = layers >> i & 1;
        m.streamData.erase(m.streamData.begin(), m.streamData.begin() + 16);
        m.stream = buffer(device, m.streamData.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (fileExists(directory + "/warm_k.dxil") && fileExists(directory + "/warm_k_stream.dxil")) {
            m.warm.create(device, shader("warm_k"), {N, {Bind::Raw}, {Bind::RwRaw}}, false, false, "warm_k", 1);
            m.warmStream.create(device, shader("warm_k_stream"), {N, {Bind::RwRaw}, {Bind::RwRaw}}, false, false, "warm_k_stream", 1);
        }
    }
    const char* chainEnv = std::getenv("D4R_ENGINE_K_CHAIN");      // 0: a barrier before every layer
    const bool mayChain = !(chainEnv && !std::strcmp(chainEnv, "0")) && m.layerCbv && m.rawLayerTokens && !m.srvLayerInputs;
    const UINT firstWindow = m.exact ? 0 : 2;       // words of root constants: the fast set's layers (flow.hlsli FLOW_PIECES)
    // an unusable network's pipelines are not even created (only an external network runs with this model)
    for (unsigned i = 0; m.dxilNetwork && i < KLayers; ++i) {
        const std::string layer = KLayerNames[i] + set;
        const std::string splitMeta = directory + "/" + layer + "_split.bin";
        if (allowSplit && m.layerCbv && m.rawLayerTokens && !m.srvLayerInputs && fileExists(splitMeta)) {
            const auto sb = readFile(splitMeta);
            if (sb.size() == 24) {
                std::memcpy(m.split[i].z.data(), sb.data(), 24);
                bool ok = true;
                auto table = layerSplitBindings(m.layerCbv);
                if (m.streamed[i]) table[1] = {Bind::RwRaw};
                for (unsigned p = 0; p < 6; ++p) {
                    if (m.split[i].z[p] == 0) continue;
                    const std::string sname = layer + "_s" + std::to_string(p);
                    if (!fileExists(directory + "/" + sname + ".dxil")) { ok = false; break; }
                    // a driver that does not take a phase: the whole layer, below
                    try { m.split[i].phase[p].create(device, shader(sname), table, true, m.layerCbv, sname.c_str()); }
                    catch (const std::exception&) { ok = false; break; }
                }
                if (ok) { m.split[i].active = true; m.hasSplit = true; }
                bool all = ok && mayChain;
                for (unsigned p = 0; p < 6; ++p)
                    all = all && (m.split[i].z[p] == 0 || fileExists(directory + "/" + layer + "_s" + std::to_string(p) + "_chain.dxil"));
                table.push_back({Bind::RwRaw});
                for (unsigned p = 0; all && p < 6; ++p) {
                    if (m.split[i].z[p] == 0) continue;
                    const std::string sname = layer + "_s" + std::to_string(p) + "_chain";
                    m.split[i].chain[p].create(device, shader(sname), table, true, true, sname.c_str(), firstWindow);
                }
                m.split[i].chains = all;
            }
        }
        // (the stream holds the weights as the dispatches read them, not as the whole layer does)
        if (m.streamed[i] && !m.split[i].active && fileExists(splitMeta)) m.streamed[i] = false;
        // A portable package's whole layer is only the fallback of its split one, and AMD's compiler takes long for the deep
        // ones (offline for gfx1101: enc4, dec5 and dec4 27 s of the 47 s for all layers, whole and split). A split layer with
        // its weights in the stream has no whole one
        if ((portable || m.streamed[i]) && m.split[i].active) continue;
        auto whole = layerBindings(m.layerCbv, m.srvLayerInputs, i == KLayers - 1 && m.dec0TokOut, m.rawLayerTokens);
        if (m.streamed[i]) whole[1] = {Bind::RwRaw};
        try { m.network[i].create(device, shader(layer), std::move(whole), true, m.layerCbv, layer.c_str()); }
        catch (const std::exception& e) { throw std::runtime_error(layer + " (AMD WMMA): " + e.what()); }
        if (mayChain && !m.split[i].active && fileExists(directory + "/" + layer + "_chain.dxil")) {
            auto table = layerBindings(true, false, i == KLayers - 1 && m.dec0TokOut, true);
            if (m.streamed[i]) table[1] = {Bind::RwRaw};
            table.push_back({Bind::RwRaw});
            m.chain[i].create(device, shader(layer + "_chain"), std::move(table), true, true, (layer + "_chain").c_str(), firstWindow);
        }
    }
    m.input.create(device, shader("input_k"), inputBindings(m.srvParamsHead, m.cbvParams, m.historyPlanes, m.nearestTexels), true, m.cbvParams, "input_k");
    for (size_t i = 0; i < m.InputRows.size(); ++i) {
        const std::string name = "input_k_r" + std::to_string(m.InputRows[i]);
        if (fileExists(directory + "/" + name + ".dxil"))
            m.inputRows[i].create(device, shader(name), inputBindings(m.srvParamsHead, m.cbvParams, m.historyPlanes, m.nearestTexels), true, m.cbvParams, name.c_str());
    }
    m.strict = m.inputRows[0].state && m.inputRows[1].state;
    if (const std::string layer = "_" + std::string(KLayerNames[0]) + set + "_chain"; m.strict && m.chains(0) && m.chain[0].state && m.srvParamsHead && !m.cbvParams && m.historyPlanes &&
        m.nearestTexels && fileExists(directory + "/input_k" + layer + ".dxil") && fileExists(directory + "/input_k_r24" + layer + ".dxil"))
        for (unsigned i = 0; i < 2; ++i) {
            const std::string name = (i ? "input_k" : "input_k_r24") + layer;
            m.front[i].create(device, shader(name), frontBindings(m.streamed[0]), true, true, name.c_str(), firstWindow);
        }
    unsigned linear = 0;
    if (const char* v = std::getenv("D4R_ENGINE_K_LINEAR_LIGHTING")) linear = unsigned(std::strtoul(v, nullptr, 10));
    auto isLdrDir = [](const std::string& dir) {
        size_t end = dir.size();
        while (end > 0 && (dir[end - 1] == '/' || dir[end - 1] == '\\')) --end;
        if (end < 4) return false;
        std::string tail = dir.substr(end - 4, 4);
        for (char& c : tail) if (c >= 'A' && c <= 'Z') c = char(c + 32);
        return tail == "-ldr" || tail == "_ldr";
    };
    const std::string linSuffix = !isLdrDir(directory) ? (linear == 50 ? "_lin50" : linear == 100 ? "_lin100" : "") : "";
    m.linearLighting = !linSuffix.empty() && fileExists(directory + "/output_k" + linSuffix + ".dxil") ? linear : 0u;
    const std::string outName = m.linearLighting ? ("output_k" + linSuffix) : "output_k";
    const std::string outRgb10Name = (m.linearLighting && fileExists(directory + "/output_k_rgb10" + linSuffix + ".dxil"))
                                         ? ("output_k_rgb10" + linSuffix) : "output_k_rgb10";
    const bool hasRgb10 = fileExists(directory + "/" + outRgb10Name + ".dxil");
    m.outputWaits = m.links(KLayers - 1) && kRecordedLayers() == KLayers && m.srvParamsHead && !m.cbvParams && m.historyPlanes && m.nearestTexels &&
                    fileExists(directory + "/" + outName + "_chain.dxil") && (!hasRgb10 || fileExists(directory + "/" + outRgb10Name + "_chain.dxil"));
    for (unsigned i = 0; i < KLayers; ++i) m.hasChain = m.hasChain || m.chains(i);
    m.pieces = m.pieces && !m.exact && m.front[0].state;
    for (unsigned i = 1; i <= KLayers; ++i) m.pieces = m.pieces && m.chained(i);
    auto createOutput = [&](Pipeline& pipeline, std::string name) {
        if (m.outputWaits) name += "_chain";
        pipeline.create(device, shader(name), outputBindings(m.srvParamsHead, m.cbvParams, m.historyPlanes, m.outputWaits), true, m.cbvParams, name.c_str(),
                        m.outputWaits ? 4 : 0);
    };
    createOutput(m.output, outName);
    if (hasRgb10) createOutput(m.outputRgb10, outRgb10Name);
    if ((m.compactHead || m.dec0TokOut) && fileExists(directory + "/" + outName + "_h40.dxil")) {
        m.outputH40.create(device, shader(outName + "_h40"), outputBindings(m.srvParamsHead, m.cbvParams, m.historyPlanes), true, m.cbvParams, (outName + "_h40").c_str());
        if (fileExists(directory + "/" + outRgb10Name + "_h40.dxil"))
            m.outputRgb10H40.create(device, shader(outRgb10Name + "_h40"), outputBindings(m.srvParamsHead, m.cbvParams, m.historyPlanes), true, m.cbvParams, (outRgb10Name + "_h40").c_str());
    }
    if (fileExists(directory + "/tok_k.dxil")) m.tok.create(device, shader("tok_k"), outputBindings(m.srvParamsHead, m.cbvParams, m.historyPlanes), false, m.cbvParams, "tok_k");
    if (fileExists(directory + "/exposure_k2.dxil")) {
        m.exposureOne.create(device, shader("exposure_k2"), exposure2Bindings(), false, false, "exposure_k2");
        m.hasExpOne = true;
        m.hasExposure = true;
    }
    if (fileExists(directory + "/exposure_k0.dxil") && fileExists(directory + "/exposure_k1.dxil")) {
        m.exposure[0].create(device, shader("exposure_k0"), exposure0Bindings(), false, false, "exposure_k0");
        m.exposure[1].create(device, shader("exposure_k1"), exposure1Bindings(), false, false, "exposure_k1");
        m.hasExposure = true;
    }
    (void)Stages;
}
Model::~Model() = default;
bool Model::uploadRecorded() const { return impl->uploaded; }
void Model::execute(const std::function<void(ID3D12GraphicsCommandList*)>& commands) {
    auto& m = *impl;
    std::lock_guard<std::mutex> lock(m.setup);
    D3D12_COMMAND_QUEUE_DESC desc{D3D12_COMMAND_LIST_TYPE_DIRECT};
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    DXCHECK(m.device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)));
    DXCHECK(m.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)));
    DXCHECK(m.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&list)));
    DXCHECK(m.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
    commands(list.Get());
    DXCHECK(list->Close());
    ID3D12CommandList* lists[] = {list.Get()};
    queue->ExecuteCommandLists(1, lists);
    DXCHECK(queue->Signal(fence.Get(), 1));
    if (fence->GetCompletedValue() < 1) {
        HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event) throw std::runtime_error("CreateEvent failed");
        const HRESULT hr = fence->SetEventOnCompletion(1, event);
        if (SUCCEEDED(hr)) WaitForSingleObject(event, INFINITE);
        CloseHandle(event);
        DXCHECK(hr);
    }
    if (FAILED(m.device->GetDeviceRemovedReason())) throw std::runtime_error("the device was removed during setup");
}
bool Model::hasAutoExposure() const { return impl->hasExposure; }
bool Model::isFast() const { return impl->fast; }
bool Model::hasRegularDepth() const { return impl->data.hasRegularDepth; }
bool Model::hasDisplayMotion() const { return impl->data.hasDisplayMotion; }
bool Model::hasGameExposure() const { return impl->data.hasGameExposure; }
bool Model::hasRgb10Output() const { return bool(impl->outputRgb10); }
bool Model::hasDirectOrigins() const { return impl->data.hasDirectOrigins; }
unsigned Model::linearLighting() const { return impl->linearLighting; }
bool Model::dxilNetwork() const { return impl->dxilNetwork; }
bool Model::portableRelu() const { return impl->portableRelu; }
bool Model::compactHead() const { return impl->compactHead; }
bool Model::exact() const { return impl->exact; }
bool Model::strict() const { return impl->strict; }
bool Model::externalHead() const { return (!impl->compactHead && !impl->dec0TokOut) || bool(impl->outputH40); }
void Model::recordUpload(ID3D12GraphicsCommandList* list) {
    auto& m = *impl;
    if (m.uploaded) throw std::runtime_error("model upload already recorded");
    const UINT64 lutAt = (m.data.weights.size() + 255) / 256 * 256;
    const UINT64 streamAt = (lutAt + m.data.lut.size() + 255) / 256 * 256;
    m.upload = buffer(m.device.Get(), streamAt + m.streamData.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mapped = nullptr;
    D3D12_RANGE none{0, 0};
    DXCHECK(m.upload->Map(0, &none, &mapped));
    std::memcpy(mapped, m.data.weights.data(), m.data.weights.size());
    std::memcpy(static_cast<char*>(mapped) + lutAt, m.data.lut.data(), m.data.lut.size());
    if (m.stream) std::memcpy(static_cast<char*>(mapped) + streamAt, m.streamData.data(), m.streamData.size());
    m.upload->Unmap(0, nullptr);
    if (m.stream) {
        list->CopyBufferRegion(m.stream.Get(), 0, m.upload.Get(), streamAt, m.streamData.size());
        const auto ready = transition(m.stream.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list->ResourceBarrier(1, &ready);
        std::vector<char>().swap(m.streamData);
    }
    list->CopyBufferRegion(m.weights.Get(), 0, m.upload.Get(), 0, m.data.weights.size());
    list->CopyBufferRegion(m.lut.Get(), 0, m.upload.Get(), lutAt, m.data.lut.size());
    const D3D12_RESOURCE_BARRIER barriers[] = {
        transition(m.weights.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        transition(m.lut.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)};
    list->ResourceBarrier(2, barriers);
    m.uploaded = true;
    std::vector<char>().swap(m.data.weights); std::vector<char>().swap(m.data.lut);   // only the sizes are kept below
}

// ---------------------------------------------------------------- engine
struct Engine::Impl {
    Model::Impl& model;
    Shape shape;
    ID3D12Device* device;
    ParameterWriter values;                 // the frame's blocks in params and expParams
    ComPtr<ID3D12Resource> params, expParams, dummy, dummySrv, exposureSums, exposureState;
    std::array<ComPtr<ID3D12Resource>, 2> main;
    std::array<ComPtr<ID3D12Resource>, 5> skip;
    ComPtr<ID3D12Resource> splitScratch;
    // with chained layers a buffer per layer boundary (else the two of `main` in turn), and the windows' flags
    std::array<ComPtr<ID3D12Resource>, KLayers - 1> between;
    ComPtr<ID3D12Resource> flags;
    bool strict = false;
    std::array<uint32_t, KLayers> flagsAt{}, partsAt{};     // the layers' first flags; and of their dispatches' groups, PartWords a window
    std::array<UINT64, KLayers> scratchAt{};                // each split layer has a part of splitScratch of its own
    static constexpr uint32_t PartWords = 16;
    uint32_t epoch = 0;
    ID3D12Resource* activation(unsigned i) const {      // layer i's input, layer i - 1's output
        return between[0] && i > 0 && i < KLayers ? between[i - 1].Get() : main[i % 2].Get();
    }
    std::array<uint32_t, 12> flow(unsigned i) const {   // flow.hlsli's words
        std::array<uint32_t, 12> f{};
        const auto& to = shape.layers[i];
        if (model.chained(i + 1)) f[1] = flagsAt[i];
        f[6] = uint32_t(to.w + to.sx + 7) / 8; f[7] = epoch; f[8] = partsAt[i];
        if (model.chained(i)) {
            const auto& from = shape.layers[i - 1];
            f[0] = flagsAt[i - 1]; f[2] = uint32_t(from.w + from.sx + 7) / 8; f[3] = uint32_t(from.h + from.sy + 7) / 8;
            f[4] = uint32_t(from.sx) | uint32_t(from.sy) << 16; f[5] = i <= 5 ? 1 : 2;
        }
        return f;
    }
    // color: RGBA16F, or with the model's history planes the Y, Co image (RG16F) beside cg and alpha (R16F)
    struct History {
        ComPtr<ID3D12Resource> color, luma, feature, cg, alpha;
        std::vector<ID3D12Resource*> all() const {
            std::vector<ID3D12Resource*> r{color.Get(), luma.Get(), feature.Get()};
            if (cg) r.insert(r.end(), {cg.Get(), alpha.Get()});
            return r;
        }
    };
    DXGI_FORMAT colorFormat() const { return model.historyPlanes ? DXGI_FORMAT_R16G16_FLOAT : DXGI_FORMAT_R16G16B16A16_FLOAT; }
    std::array<History, 2> history;
    ComPtr<ID3D12Resource> final;           // the engine's own output, created on first use
    Heap heap;
    // Static descriptors: the layers' tables (plus an alternate parity table for dec0 tokOut), split layer tables, then history clear UAVs.
    static constexpr UINT LayerSlots = 6, Dec0AltSlot = KLayers * LayerSlots, SplitSlots = 7, SplitBase = (KLayers + 1) * LayerSlots, ClearBase = SplitBase + KLayers * SplitSlots, ClearCount = 11,
                          ChainSlots = 7, ChainBase = ClearBase + ClearCount, SplitChainSlots = 8, SplitChainBase = ChainBase + (KLayers + 1) * ChainSlots,
                          BindingBase = SplitChainBase + KLayers * SplitChainSlots;
    // One block per distinct set of borrowed resources (the Vulkan runtime's cached descriptor sets): exposure
    // passes 0 and 1, then input and output for each history parity (OutputStride: bindings 0 - 18).
    static constexpr UINT BlockSlots = 88, ExposureSlot0 = 0, ExposureSlot1 = 8, InputSlot = 16, InputStride = 13, OutputSlot = 42, OutputStride = 19,
                          ExposureOneSlot = 80, Blocks = 32;
    struct Bindings {
        FrameTextures textures{};
        FrameOutput output{};
        ComPtr<ID3D12Resource> retained[5];
        ComPtr<ID3D12Fence> fence;          // null: retired by frame count (submitted without a fence)
        uint64_t value = 0, lastUse = 0;
        bool pending = false, inFlight = false;
        UINT block = 0;
    };
    std::vector<Bindings> bindings;
    size_t current = 0;                     // the frame's bindings (setFrame)
    size_t recorded = SIZE_MAX;             // the bindings of the recording awaiting submitted/discarded
    uint64_t uses = 0;
    std::string captureDirectory;
    std::vector<std::unique_ptr<FrameCapture>> captures;
    FrameCapture* recordingCapture = nullptr;
    InputParams input{}; OutputParams output{};
    ExposureParams exposure{};
    bool exposureOn = false, initialized = false, frameSet = false, reset = false, rgb10 = false, borrowedOutput = false;
    bool trim = true;
    bool external = false, frontDone = false;
    bool front = false;                     // the input stage runs inside the first layer
    bool parts = false;                     // the picture goes through the network in two parts (kTwoParts)
    // where the input stage leaves the motion's texels (nearest_k.hlsli: 34 bytes for 4 tokens) in the head's buffer: it has room for
    // the 40 values of a whole head, of which a compact one takes 16. An external network's output stage reads the depth
    UINT64 nearestAt = 0, nearestBytes = 0;
    // the output stage for this engine's head: the external network's 40 values of a compact-head package
    const Pipeline& outputStage(bool rgb10) const {
        if (external && (model.compactHead || model.dec0TokOut)) return rgb10 ? model.outputRgb10H40 : model.outputH40;
        return rgb10 ? model.outputRgb10 : model.output;
    }
    ID3D12Resource* externalTokens = nullptr;   // the caller's (an external network's), in COMMON, never transitioned
    ID3D12Resource* externalHead = nullptr;
    unsigned previous = 0;
    Impl(Model::Impl& m, const Shape& s) : model(m), shape(s), device(m.device.Get()) {
        if (const char* dir = std::getenv("D4R_D3D12_CAPTURE_DIR")) captureDirectory = dir;
    }

    void bufferView(UINT slot, ID3D12Resource* resource, const Binding& b, UINT64 offset = 0, UINT64 bytes = 0) {
        const auto handle = heap.cpuHandle(slot);
        if (!bytes && resource) bytes = resource->GetDesc().Width - offset;
        switch (b.kind) {
        case Bind::Raw: case Bind::Structured: {
            D3D12_SHADER_RESOURCE_VIEW_DESC v{};
            v.ViewDimension = D3D12_SRV_DIMENSION_BUFFER; v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            if (b.kind == Bind::Raw) { v.Format = DXGI_FORMAT_R32_TYPELESS; v.Buffer = {offset / 4, UINT(bytes / 4), 0, D3D12_BUFFER_SRV_FLAG_RAW}; }
            else v.Buffer = {offset / b.stride, UINT(bytes / b.stride), b.stride, D3D12_BUFFER_SRV_FLAG_NONE};
            device->CreateShaderResourceView(resource, &v, handle);
            break;
        }
        case Bind::RwRaw: case Bind::RwStructured: {
            D3D12_UNORDERED_ACCESS_VIEW_DESC v{};
            v.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            if (b.kind == Bind::RwRaw) { v.Format = DXGI_FORMAT_R32_TYPELESS; v.Buffer = {offset / 4, UINT(bytes / 4), 0, 0, D3D12_BUFFER_UAV_FLAG_RAW}; }
            else v.Buffer = {offset / b.stride, UINT(bytes / b.stride), b.stride, 0, D3D12_BUFFER_UAV_FLAG_NONE};
            device->CreateUnorderedAccessView(resource, nullptr, &v, handle);
            break;
        }
        default: throw std::logic_error("buffer view of a texture binding");
        }
    }
    void textureView(UINT slot, ID3D12Resource* resource, DXGI_FORMAT format) {
        D3D12_SHADER_RESOURCE_VIEW_DESC v{};
        v.Format = format; v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; v.Texture2D.MipLevels = 1;
        device->CreateShaderResourceView(resource, &v, heap.cpuHandle(slot));
    }
    void imageView(D3D12_CPU_DESCRIPTOR_HANDLE handle, ID3D12Resource* resource, DXGI_FORMAT format) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC v{};
        v.Format = format; v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        device->CreateUnorderedAccessView(resource, nullptr, &v, handle);
    }
    void writeBindings(Bindings& b);
    void clearPlanes(ID3D12GraphicsCommandList* list) {   // both parities' cg and alpha planes, in UNORDERED_ACCESS
        if (!model.historyPlanes) return;
        const float zero[4] = {};
        for (UINT i = 0; i < 4; ++i) {
            const UINT c = ClearBase + 7 + i;
            auto& h = history[i / 2];
            list->ClearUnorderedAccessViewFloat(heap.gpuHandle(c), heap.cpuOnly(c), (i % 2 ? h.alpha : h.cg).Get(), zero, 0, nullptr);
        }
    }
    void dispatch(ID3D12GraphicsCommandList* list, const Pipeline& p, UINT table, UINT x, UINT y, UINT64 cbvOffset = UINT64_MAX, UINT z = 1,
                  const std::array<UINT, 4>& words = {}) {
        list->SetComputeRootSignature(p.root.Get());
        list->SetPipelineState(p.state.Get());
        list->SetComputeRootDescriptorTable(0, heap.gpuHandle(table));
        if (p.ags) list->SetComputeRootUnorderedAccessView(1, dummy->GetGPUVirtualAddress());
        if (p.constants) list->SetComputeRoot32BitConstants((p.ags ? 2 : 1) + (p.layerCbv ? 1 : 0), p.constants, words.data(), 0);
        if (p.layerCbv) {
            UINT64 off = cbvOffset;
            if (off == UINT64_MAX) {
                const UINT layerIdx = table >= ChainBase && table < BindingBase ? std::min((table - ChainBase) / ChainSlots, KLayers - 1)
                                    : (table >= SplitBase && table < ClearBase) ? ((table - SplitBase) / SplitSlots)
                                    : (table == Dec0AltSlot ? (KLayers - 1) : (table / LayerSlots));
                off = model.layerParamOffset(layerIdx);
            }
            list->SetComputeRootConstantBufferView(p.ags ? 2 : 1, params->GetGPUVirtualAddress() + off);
        }
        list->Dispatch(x, y, z);
    }
    // A host that cannot name a fence (submitted(nullptr)) gets its frames retired this many frames later.
    static constexpr uint64_t UnfencedFrames = 16;
    void retire() {
        for (auto it = captures.begin(); it != captures.end();) {
            auto& c = **it;
            if (!c.pending && (c.fence ? c.fence->GetCompletedValue() >= c.value : uses >= c.value + UnfencedFrames)) {
                for (auto& data : c.data) data.save();
                if (!c.data.empty()) {
                    std::ofstream complete(std::filesystem::path(c.data[0].path).parent_path() / "complete");
                    complete << "GPU submission retired\n";
                }
                it = captures.erase(it);
            } else ++it;
        }
        for (auto& b : bindings)
            if (b.inFlight && (b.fence ? b.fence->GetCompletedValue() >= b.value : uses >= b.value + UnfencedFrames)) {
                b.inFlight = false; b.fence.Reset();
            }
    }
};

void Engine::Impl::writeBindings(Bindings& b) {
    const UINT base = BindingBase + b.block * BlockSlots;
    const auto& t = b.textures;
    const DXGI_FORMAT color = textureFormat(t.color), motion = textureFormat(t.motion), depth = textureFormat(t.depth);
    auto out = b.output.resource ? b.output.resource : final.Get();
    const DXGI_FORMAT outFormat = b.output.resource ? (b.output.format != DXGI_FORMAT_UNKNOWN ? b.output.format : readFormat(b.output.resource->GetDesc().Format))
                                                    : DXGI_FORMAT_R16G16B16A16_FLOAT;
    // the exposure texture is read only in game mode; the colour stands in otherwise. A game without one (FrameSettings::unitExposure)
    // gets a null view, which reads as 0, and that counts as an exposure of 1
    const auto exposureView = [&](UINT slot) {
        if (t.exposure.resource) textureView(slot, t.exposure.resource, textureFormat(t.exposure));
        else if (model.strict) textureView(slot, nullptr, DXGI_FORMAT_R32_FLOAT);
        else textureView(slot, t.color.resource, color);
    };
    if (model.hasExposure) {
        const auto e0 = exposure0Bindings(), e1 = exposure1Bindings();
        bufferView(base + ExposureSlot0 + 0, params.Get(), e0[0], ExposureOffset, sizeof(ExposureParams));
        textureView(base + ExposureSlot0 + 1, t.color.resource, color);
        bufferView(base + ExposureSlot0 + 2, exposureSums.Get(), e0[2]);
        bufferView(base + ExposureSlot1 + 0, params.Get(), e1[0], ExposureOffset, sizeof(ExposureParams));
        bufferView(base + ExposureSlot1 + 1, exposureSums.Get(), e1[1]);
        bufferView(base + ExposureSlot1 + 2, exposureState.Get(), e1[2]);
        bufferView(base + ExposureSlot1 + 3, params.Get(), e1[3], InputOffset, sizeof(InputParams));
        bufferView(base + ExposureSlot1 + 4, params.Get(), e1[4], OutputOffset, sizeof(OutputParams));
        exposureView(base + ExposureSlot1 + 5);
    }
    if (model.hasExpOne) {
        const auto e2 = exposure2Bindings();
        bufferView(base + ExposureOneSlot + 0, expParams.Get(), e2[0]);
        textureView(base + ExposureOneSlot + 1, t.color.resource, color);
        bufferView(base + ExposureOneSlot + 2, exposureSums.Get(), e2[2]);
        bufferView(base + ExposureOneSlot + 3, exposureState.Get(), e2[3]);
        bufferView(base + ExposureOneSlot + 4, params.Get(), e2[4], InputOffset, sizeof(InputParams));
        bufferView(base + ExposureOneSlot + 5, params.Get(), e2[5], OutputOffset, sizeof(OutputParams));
        exposureView(base + ExposureOneSlot + 6);
    }
    const auto in = inputBindings(model.srvParamsHead, model.cbvParams, model.historyPlanes, model.nearestTexels), ou = outputBindings(model.srvParamsHead, model.cbvParams, model.historyPlanes, model.outputWaits);
    for (unsigned i = 0; i < 2; ++i) {
        const UINT si = base + InputSlot + i * InputStride, so = base + OutputSlot + i * OutputStride;
        auto& h = history[i]; auto& dest = history[1 - i];
        if (!model.cbvParams) bufferView(si + 0, params.Get(), in[0], InputOffset, sizeof(InputParams));
        textureView(si + 1, t.color.resource, color);
        textureView(si + 2, h.color.Get(), colorFormat());
        textureView(si + 3, t.motion.resource, motion);
        textureView(si + 4, t.depth.resource, depth);
        textureView(si + 5, h.feature.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);
        bufferView(si + 6, external ? externalTokens : main[0].Get(), in[6]);
        if (model.historyPlanes) textureView(si + 7, h.cg.Get(), DXGI_FORMAT_R16_FLOAT);
        if (model.nearestTexels) bufferView(si + 8, external ? dummy.Get() : main[1].Get(), in[8], nearestAt, nearestBytes);
        if (front) {
            const auto fb = frontBindings(model.streamed[0]);
            ID3D12Resource* const r[] = {activation(1), skip[0].Get(), flags.Get(), model.streamed[0] ? model.stream.Get() : model.weights.Get()};
            for (UINT k = 9; k < fb.size(); ++k) bufferView(si + k, r[k - 9], fb[k]);
        }
        if (!model.cbvParams) bufferView(so + 0, params.Get(), ou[0], OutputOffset, sizeof(OutputParams));
        textureView(so + 1, t.color.resource, color);
        textureView(so + 2, h.color.Get(), colorFormat());
        textureView(so + 3, h.luma.Get(), model.hiresR16G16 ? DXGI_FORMAT_R16G16_FLOAT : DXGI_FORMAT_R16_FLOAT);
        textureView(so + 4, t.motion.resource, motion);
        if (nearestBytes) bufferView(so + 5, main[1].Get(), {Bind::Raw}, nearestAt, nearestBytes);
        else textureView(so + 5, t.depth.resource, depth);
        imageView(heap.cpuHandle(so + 6), dest.color.Get(), colorFormat());
        imageView(heap.cpuHandle(so + 7), dest.luma.Get(), model.hiresR16G16 ? DXGI_FORMAT_R16G16_FLOAT : DXGI_FORMAT_R16_UINT);
        imageView(heap.cpuHandle(so + 8), dest.feature.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);
        imageView(heap.cpuHandle(so + 9), out, outFormat);
        bufferView(so + 10, external ? externalHead : main[1].Get(), ou[10]);
        bufferView(so + 11, model.lut.Get(), ou[11], external ? 0 : model.tablesAt);
        if (model.historyPlanes) {
            textureView(so + 12, h.cg.Get(), DXGI_FORMAT_R16_FLOAT);
            textureView(so + 13, h.alpha.Get(), DXGI_FORMAT_R16_FLOAT);
            imageView(heap.cpuHandle(so + 14), dest.cg.Get(), DXGI_FORMAT_R16_FLOAT);
            imageView(heap.cpuHandle(so + 15), dest.alpha.Get(), DXGI_FORMAT_R16_FLOAT);
        }
        if (model.outputWaits && !external)
            for (UINT k = 16; k < ou.size(); ++k) bufferView(so + k, k == 18 ? main[1].Get() : flags.Get(), ou[k]);
    }
}

Engine::Engine(Model& model, const Shape& shape) : Engine(model, shape, nullptr) {}

Engine::Engine(Model& model, const Shape& shape, const ExternalNetworkDx* external)
    : impl(std::make_unique<Impl>(*model.impl, shape)) {
    auto& e = *impl; auto* d = e.device;
    validateKShape(shape);
    if (external) {
        if (!external->tokens || !external->head) throw std::runtime_error("an external network needs its tokens and head resources");
        if ((model.impl->compactHead || model.impl->dec0TokOut) && !model.impl->outputH40)
            throw std::runtime_error("output_k.dxil (compact-head / D4R_NO_TOKOUT) is incompatible with 40-channel external HIP networks "
                                     "(the package has no output_k_h40.dxil: rebuild it with the current compile_k.py)");
        e.external = true; e.externalTokens = external->tokens; e.externalHead = external->head;
    } else if (!model.impl->dxilNetwork) {
        throw std::runtime_error("the K package's DXIL network was built for RDNA 4 only and would corrupt the frame on "
                                 "this GPU: rebuild the engine models on this GPU (install.cmd)");
    }
    e.strict = e.model.strict && !external;     // (an external network's head goes through output_k.comp)
    if (const char* trim = std::getenv("D4R_ENGINE_K_TRIM")) e.trim = std::strcmp(trim, "0") != 0;
    const auto base = shape.layers[0];
    e.params = buffer(d, ParamsBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    e.dummy = buffer(d, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (e.model.srvLayerInputs)
        e.dummySrv = buffer(d, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    const auto capacity = kActivationBytes(shape);
    if (!e.external) {
        for (unsigned i = 0; i < 2; ++i)
            e.main[i] = buffer(d, capacity[i], D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (e.model.nearestTexels) {
            e.nearestBytes = UINT64(base.w) * base.h / 4 * 34;
            e.nearestAt = (capacity[1] - e.nearestBytes) / 256 * 256;
        }
        for (unsigned i = 0; i < 5; ++i)
            e.skip[i] = buffer(d, kSkipBytes(shape, i), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (e.model.hasChain) {
            uint32_t words = 1;     // (0: none)
            for (unsigned i = 0; i < KLayers; ++i) {
                const uint32_t windows = uint32_t((shape.layers[i].w + 14) / 8) * uint32_t((shape.layers[i].h + 14) / 8);
                e.flagsAt[i] = words;
                words += windows;
                if (e.model.split[i].chains) { e.partsAt[i] = words; words += windows * Impl::PartWords; }
                if (i + 1 < KLayers)
                    e.between[i] = buffer(d, kLayerInputBytes(shape, i + 1), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            }
            e.flags = buffer(d, UINT64(words) * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        }
        if (e.model.hasSplit) {
            UINT64 need = 256, chains = 0;
            for (unsigned i = 0; i < KLayers; ++i) {
                if (!e.model.split[i].active) continue;
                const auto& ls = shape.layers[i];
                const UINT64 nWin = UINT64((ls.w + 14) / 8) * UINT64((ls.h + 14) / 8);
                const UINT64 c = KChannels[i];
                const UINT64 kindFactor = (i == 5) ? 64u : 128u;
                const UINT64 halfs = nWin * (kindFactor * c + (c / 8u) * 64u * 32u);
                need = std::max(need, halfs * 2u);
                // (a window of layer_k_deep.hlsl or layer_k_x64.hlsli: 4 KB a head, and a decoder's 64 tokens)
                if (e.model.split[i].chains) { e.scratchAt[i] = chains; chains += nWin * (KHeads[i] * 4096u + 128u * c); }
            }
            e.splitScratch = buffer(d, std::max(need, chains), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        }
    }
    // Stages with NVIDIA's roundings have its whole blocks of 16 pixels too: the output stage writes them, and the history is
    // sampled up to their edge. The others' histories cover the output itself
    const UINT block = e.strict ? 16 : 1, hw = (shape.outputWidth + block - 1) / block * block, hh = (shape.outputHeight + block - 1) / block * block;
    for (auto& h : e.history) {
        h.color = texture(d, hw, hh, e.colorFormat());
        if (e.model.historyPlanes) {
            h.cg = texture(d, hw, hh, DXGI_FORMAT_R16_FLOAT);
            h.alpha = texture(d, hw, hh, DXGI_FORMAT_R16_FLOAT);
        }
        h.luma = texture(d, e.model.hiresR16G16 ? hw : hw * 2, hh * 2,
                         e.model.hiresR16G16 ? DXGI_FORMAT_R16G16_FLOAT : DXGI_FORMAT_R16_TYPELESS);
        h.feature = texture(d, base.w, base.h, DXGI_FORMAT_R16G16B16A16_FLOAT);
    }
    if (e.model.hasExposure) {
        e.exposureSums = buffer(d, (2 * exposureBlocks(shape.outputWidth, shape.outputHeight) + 4) * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        e.exposureState = buffer(d, 8, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (e.model.hasExpOne)
            e.expParams = buffer(d, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    e.front = !e.external && e.flags && e.model.front[0].state && kRecordedLayers() > 0;
    const char* partsEnv = std::getenv("D4R_ENGINE_K_PARTS");       // 0: the whole picture at once
    e.parts = e.front && e.model.pieces && kTwoPartsPay(shape, e.model.lanes) && !(partsEnv && !std::strcmp(partsEnv, "0"));
    e.heap.create(d, Impl::BindingBase + Impl::Blocks * Impl::BlockSlots);
    if (!e.external)     // an external network runs the layers itself: their tables would have no buffers
    for (unsigned i = 0; i < KLayers; ++i) {
        const UINT s = i * Impl::LayerSlots;
        auto lb = layerBindings(e.model.layerCbv, e.model.srvLayerInputs, false, e.model.rawLayerTokens);
        ID3D12Resource* const weights = e.model.streamed[i] ? e.model.stream.Get() : e.model.weights.Get();
        if (e.model.streamed[i]) lb[1] = {Bind::RwRaw};
        if (!e.model.layerCbv) e.bufferView(s + 0, e.params.Get(), lb[0], e.model.layerParamOffset(i), sizeof(KLayerParams));
        e.bufferView(s + 1, weights, lb[1]);
        e.bufferView(s + 2, e.activation(i), lb[2]);
        e.bufferView(s + 3, i >= 6 ? e.skip[10 - i].Get() : (e.model.srvLayerInputs ? e.dummySrv.Get() : e.dummy.Get()), lb[3]);
        e.bufferView(s + 4, e.activation(i + 1), lb[4]);
        if (i == KLayers - 1 && e.model.dec0TokOut) {
            e.imageView(e.heap.cpuHandle(s + 5), e.history[1].feature.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);
            const UINT a = Impl::Dec0AltSlot;
            if (!e.model.layerCbv) e.bufferView(a + 0, e.params.Get(), lb[0], e.model.layerParamOffset(i), sizeof(KLayerParams));
            e.bufferView(a + 1, weights, lb[1]);
            e.bufferView(a + 2, e.activation(i), lb[2]);
            e.bufferView(a + 3, e.skip[10 - i].Get(), lb[3]);
            e.bufferView(a + 4, e.activation(i + 1), lb[4]);
            e.imageView(e.heap.cpuHandle(a + 5), e.history[0].feature.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);
        } else {
            e.bufferView(s + 5, i < 5 ? e.skip[i].Get() : e.dummy.Get(), lb[5]);
        }
        if (e.model.split[i].active) {
            auto sb = layerSplitBindings(e.model.layerCbv);
            if (e.model.streamed[i]) sb[1] = {Bind::RwRaw};
            const auto views = [&](UINT sp) {
                e.bufferView(sp + 1, weights, sb[1]);
                e.bufferView(sp + 2, e.activation(i), sb[2]);
                e.bufferView(sp + 3, i >= 6 ? e.skip[10 - i].Get() : e.dummy.Get(), sb[3]);
                e.bufferView(sp + 4, e.activation(i + 1), sb[4]);
                e.bufferView(sp + 5, i < 5 ? e.skip[i].Get() : e.dummy.Get(), sb[5]);
            };
            const UINT sp = Impl::SplitBase + i * Impl::SplitSlots, sc = Impl::SplitChainBase + i * Impl::SplitChainSlots;
            if (!e.model.layerCbv) e.bufferView(sp + 0, e.params.Get(), sb[0], e.model.layerParamOffset(i), sizeof(KLayerParams));
            views(sp);
            e.bufferView(sp + 6, e.splitScratch.Get(), sb[6]);
            if (e.model.split[i].chains) {
                views(sc);
                e.bufferView(sc + 6, e.splitScratch.Get(), sb[6], e.scratchAt[i], e.splitScratch->GetDesc().Width - e.scratchAt[i]);
                e.bufferView(sc + 7, e.flags.Get(), {Bind::RwRaw});
            }
        } else if (e.model.chains(i)) {        // the layer's table and the flags; dec0 has one more for the other feature history
            const auto copy = [&](UINT to, UINT from) {
                for (UINT k = 1; k < Impl::LayerSlots; ++k)
                    if (k != 5 || i != KLayers - 1 || !e.model.dec0TokOut) {
                        ID3D12Resource* r[] = {nullptr, weights, e.activation(i), i >= 6 ? e.skip[10 - i].Get() : e.dummy.Get(),
                                               e.activation(i + 1), i < 5 ? e.skip[i].Get() : e.dummy.Get()};
                        e.bufferView(to + k, r[k], lb[k]);
                    } else e.imageView(e.heap.cpuHandle(to + k), e.history[from].feature.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);
                e.bufferView(to + 6, e.flags.Get(), {Bind::RwRaw});
            };
            copy(Impl::ChainBase + i * Impl::ChainSlots, 1);
            if (i == KLayers - 1) copy(Impl::ChainBase + KLayers * Impl::ChainSlots, 0);
        }
    }
    for (unsigned i = 0; i < 2; ++i) {
        auto& h = e.history[i];
        const UINT c = Impl::ClearBase + i * 3;
        for (auto handle : {e.heap.cpuHandle(c), e.heap.cpuOnly(c)}) e.imageView(handle, h.color.Get(), e.colorFormat());
        for (auto handle : {e.heap.cpuHandle(c + 1), e.heap.cpuOnly(c + 1)}) e.imageView(handle, h.luma.Get(), e.model.hiresR16G16 ? DXGI_FORMAT_R16G16_FLOAT : DXGI_FORMAT_R16_UINT);
        for (auto handle : {e.heap.cpuHandle(c + 2), e.heap.cpuOnly(c + 2)}) e.imageView(handle, h.feature.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT);
        if (e.model.historyPlanes)   // the planes' clear views: ClearBase + 7 + 2 * parity, + 1
            for (UINT k = 0; k < 2; ++k) {
                const UINT pc = Impl::ClearBase + 7 + 2 * i + k;
                for (auto handle : {e.heap.cpuHandle(pc), e.heap.cpuOnly(pc)}) e.imageView(handle, (k ? h.alpha : h.cg).Get(), DXGI_FORMAT_R16_FLOAT);
            }
    }
}
Engine::~Engine() = default;

void Engine::recordInitialize(ID3D12GraphicsCommandList* list) {
    auto& e = *impl;
    if (e.initialized) throw std::runtime_error("engine initialization already recorded");
    ComPtr<ID3D12GraphicsCommandList2> list2;
    DXCHECK(list->QueryInterface(IID_PPV_ARGS(&list2)));
    ID3D12DescriptorHeap* heaps[] = {e.heap.gpu.Get()};
    list->SetDescriptorHeaps(1, heaps);
    std::vector<D3D12_RESOURCE_BARRIER> toUav, toSrv;
    for (auto& h : e.history)
        for (auto* r : h.all()) {
            toUav.push_back(transition(r, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
            toSrv.push_back(transition(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
        }
    list->ResourceBarrier(UINT(toUav.size()), toUav.data());
    const float zero[4] = {}; const UINT zeroes[4] = {};
    for (UINT i = 0; i < 6; ++i) {
        const UINT c = Impl::ClearBase + i;
        auto* r = (i % 3 == 0) ? e.history[i / 3].color.Get() : (i % 3 == 1) ? e.history[i / 3].luma.Get() : e.history[i / 3].feature.Get();
        if (i % 3 == 1 && !e.model.hiresR16G16) list->ClearUnorderedAccessViewUint(e.heap.gpuHandle(c), e.heap.cpuOnly(c), r, zeroes, 0, nullptr);
        else list->ClearUnorderedAccessViewFloat(e.heap.gpuHandle(c), e.heap.cpuOnly(c), r, zero, 0, nullptr);
    }
    e.clearPlanes(list);
    list->ResourceBarrier(UINT(toSrv.size()), toSrv.data());
    if (e.model.hasExposure) {
        std::vector<D3D12_RESOURCE_BARRIER> toCopy{transition(e.exposureState.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)};
        if (e.model.hasExpOne) toCopy.push_back(transition(e.exposureSums.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST));
        list->ResourceBarrier(UINT(toCopy.size()), toCopy.data());
        const float one = 1;
        UINT32 bits; std::memcpy(&bits, &one, 4);
        const auto at = e.exposureState->GetGPUVirtualAddress();
        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER values[3] = {{at, bits}, {at + 4, bits}, {e.exposureSums->GetGPUVirtualAddress(), 0u}};
        list2->WriteBufferImmediate(e.model.hasExpOne ? 3 : 2, values, nullptr);
        for (auto& b : toCopy) std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        list->ResourceBarrier(UINT(toCopy.size()), toCopy.data());
    }
    // Model tensor offsets are immutable. Upload them once; each frame updates
    // only the layer shapes/window shifts, in its own command list.
    auto writableParams = transition(e.params.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
    list->ResourceBarrier(1, &writableParams);
    std::vector<D3D12_WRITEBUFFERIMMEDIATE_PARAMETER> constants;
    const std::vector<char> zeros(ParamsBytes);
    e.values.known(e.params.Get(), 0, zeros.data(), zeros.size());
    for (unsigned i = 0; i < KLayers; ++i) {
        const auto address = e.params->GetGPUVirtualAddress() + e.model.layerParamOffset(i) + sizeof(LayerShape);
        e.values.known(e.params.Get(), e.model.layerParamOffset(i) + sizeof(LayerShape), e.model.data.offsets[i].data(), sizeof(e.model.data.offsets[i]));
        for (unsigned j = 0; j < e.model.data.offsets[i].size(); ++j)
            constants.push_back({address + j * sizeof(UINT32), e.model.data.offsets[i][j]});
    }
    list2->WriteBufferImmediate(UINT(constants.size()), constants.data(), nullptr);
    auto readableParams = transition(e.params.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    list->ResourceBarrier(1, &readableParams);
    e.initialized = true;
}

void Engine::setFrame(const FrameTextures& textures, const InputParams& input, const OutputParams& output,
                      const std::array<LayerShape, KLayers>* windows, const ExposureControl* exposure, FrameOutput finalOutput) {
    auto& e = *impl;
    if (e.recorded != SIZE_MAX) throw std::runtime_error("the previous recording was neither submitted nor discarded");
    if (!e.captures.empty()) e.retire();
    if (finalOutput.resource) {
        const DXGI_FORMAT f = finalOutput.format != DXGI_FORMAT_UNKNOWN ? finalOutput.format : readFormat(finalOutput.resource->GetDesc().Format);
        if (f == DXGI_FORMAT_R10G10B10A2_UNORM && !e.outputStage(true))
            throw std::runtime_error("RGB10A2 output needs the packaged output_k_rgb10 shader");
    }
    ExposureParams exposureParams{};
    if (exposure) {
        if (!e.model.hasExposure) throw std::runtime_error("the model has no exposure shaders (recompile it with compile_k.py)");
        if (exposure->game && (!e.model.data.hasGameExposure || (!textures.exposure.resource && !e.model.strict)))
            throw std::runtime_error("game exposure needs recompiled K shaders and an exposure texture");
        exposureParams = makeKExposureParams(e.shape, *exposure);
    }
    if (!textures.color.resource || !textures.motion.resource || !textures.depth.resource) throw std::runtime_error("frame has a null texture");
    validateKFrame(e.shape, e.model.data, input, output, windows, finalOutput.resource != nullptr);
    if (windows) e.shape.layers = *windows;
    e.input = input; e.output = output;
    // makeKFrameParams sets the history uv over the 16-padded history of the Vulkan backend (as NGX's)
    if (!e.strict)
        for (unsigned axis = 0; axis < 2; ++axis)
            e.input.invHist[axis] = e.output.invOut[axis] = 1.f / float(axis ? e.shape.outputHeight : e.shape.outputWidth);
    if (!e.model.data.hasRatioTables) e.output.flags &= ~FrameFlagTableMask;
    e.exposureOn = exposure != nullptr;
    if (exposure) e.exposure = exposureParams;
    if (!finalOutput.resource && !e.final) e.final = texture(e.device, e.shape.outputWidth, e.shape.outputHeight, DXGI_FORMAT_R16G16B16A16_FLOAT);
    auto same = [](const FrameTexture& a, const FrameTexture& b) { return a.resource == b.resource && a.format == b.format; };
    auto found = std::find_if(e.bindings.begin(), e.bindings.end(), [&](const Impl::Bindings& b) {
        return same(b.textures.color, textures.color) && same(b.textures.motion, textures.motion) && same(b.textures.depth, textures.depth) &&
               same(b.textures.exposure, textures.exposure) && b.output.resource == finalOutput.resource && b.output.format == finalOutput.format;
    });
    if (found == e.bindings.end()) {
        e.retire();
        UINT block = UINT(e.bindings.size());
        if (e.bindings.size() >= Impl::Blocks) {
            // reuse the least recently used block whose frames have all retired
            auto victim = e.bindings.end();
            for (auto it = e.bindings.begin(); it != e.bindings.end(); ++it)
                if (!it->inFlight && !it->pending && (victim == e.bindings.end() || it->lastUse < victim->lastUse)) victim = it;
            if (victim == e.bindings.end()) throw std::runtime_error("too many distinct frame resources in flight");
            block = victim->block;
            e.bindings.erase(victim);
        }
        Impl::Bindings b;
        b.textures = textures; b.output = finalOutput; b.block = block;
        ID3D12Resource* keep[] = {textures.color.resource, textures.motion.resource, textures.depth.resource, textures.exposure.resource, finalOutput.resource};
        for (unsigned i = 0; i < 5; ++i) b.retained[i] = keep[i];
        e.writeBindings(b);
        e.bindings.push_back(std::move(b));
        found = e.bindings.end() - 1;
    }
    e.current = size_t(found - e.bindings.begin());
    e.borrowedOutput = finalOutput.resource != nullptr;
    const DXGI_FORMAT outFormat = !e.borrowedOutput ? DXGI_FORMAT_UNKNOWN : finalOutput.format != DXGI_FORMAT_UNKNOWN ? finalOutput.format : readFormat(finalOutput.resource->GetDesc().Format);
    e.rgb10 = outFormat == DXGI_FORMAT_R10G10B10A2_UNORM;
    if (outFormat == DXGI_FORMAT_R8G8B8A8_UNORM || outFormat == DXGI_FORMAT_B8G8R8A8_UNORM) e.output.flags |= FrameFlagOutput8;
    e.reset = (input.flags & FrameFlagReset) != 0; e.frameSet = true;
}

void Engine::recordFrame(ID3D12GraphicsCommandList* list, const FrameProfiler& profiler) {
    auto& e = *impl;
    if (e.external) throw std::runtime_error("this engine's network is external: record the front and the back");
    if (!e.initialized || !e.model.uploaded || !e.frameSet) throw std::runtime_error("initialize/upload/setFrame before recording inference");
    if (e.recorded != SIZE_MAX) throw std::runtime_error("the previous recording was neither submitted nor discarded");
    auto& b = e.bindings[e.current];
    const UINT base = Impl::BindingBase + b.block * Impl::BlockSlots;
    const auto& src = e.history[e.previous]; const auto& dest = e.history[1 - e.previous];
    auto mark = [&](uint32_t boundary) { if (profiler.mark) profiler.mark(list, boundary, profiler.user); };
    mark(0);
    ID3D12DescriptorHeap* heaps[] = {e.heap.gpu.Get()};
    list->SetDescriptorHeaps(1, heaps);
    const auto srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    // entry: the parameters become writable, this frame's history destinations and the own output storage
    std::vector<D3D12_RESOURCE_BARRIER> entry, exit;
    entry.push_back(transition(e.params.Get(), uav, D3D12_RESOURCE_STATE_COPY_DEST));
    if (e.exposureOn && e.model.hasExpOne) entry.push_back(transition(e.expParams.Get(), srv, D3D12_RESOURCE_STATE_COPY_DEST));
    for (auto* r : dest.all()) { entry.push_back(transition(r, srv, uav)); exit.push_back(transition(r, uav, srv)); }
    if (!e.borrowedOutput) { entry.push_back(transition(e.final.Get(), srv, uav)); exit.push_back(transition(e.final.Get(), uav, srv)); }
    if (e.reset) for (auto* r : src.all()) entry.push_back(transition(r, srv, uav));
    list->ResourceBarrier(UINT(entry.size()), entry.data());
    auto put = [&](UINT64 offset, const void* data, size_t bytes) { e.values.put(e.params.Get(), offset, data, bytes); };
    put(InputOffset, &e.input, sizeof(InputParams));
    put(OutputOffset, &e.output, sizeof(OutputParams));
    if (e.exposureOn) {
        if (e.model.hasExpOne) e.values.put(e.expParams.Get(), 0, &e.exposure, sizeof(ExposureParams));
        else put(ExposureOffset, &e.exposure, sizeof(ExposureParams));
    }
    // The offsets that follow the shape were initialized once in recordInitialize.
    for (unsigned i = 0; i < KLayers; ++i) {
        put(e.model.layerParamOffset(i), &e.shape.layers[i], sizeof(LayerShape));
        if (e.flags) {
            if (i == 0 && ++e.epoch == 0) e.epoch = 1;      // never the flags' initial value
            if (!e.model.chains(i)) continue;
            const auto flow = e.flow(i);
            put(e.model.layerParamOffset(i) + sizeof(KLayerParams), flow.data(), sizeof(flow));
        }
    }
    e.values.record(list);
    const bool readParamsAfterWrite = e.model.srvParamsHead && !e.exposureOn;
    std::vector<D3D12_RESOURCE_BARRIER> wr{transition(e.params.Get(), D3D12_RESOURCE_STATE_COPY_DEST, readParamsAfterWrite ? ParamsReadState : uav)};
    if (e.exposureOn && e.model.hasExpOne) wr.push_back(transition(e.expParams.Get(), D3D12_RESOURCE_STATE_COPY_DEST, srv));
    list->ResourceBarrier(UINT(wr.size()), wr.data());
    if (e.model.srvParamsHead) exit.push_back(transition(e.params.Get(), ParamsReadState, uav));
    if (e.reset) {
        const float zero[4] = {}; const UINT zeroes[4] = {};
        for (UINT i = 0; i < 6; ++i) {
            const UINT c = Impl::ClearBase + i;
            auto& h = e.history[i / 3];
            auto* r = (i % 3 == 0) ? h.color.Get() : (i % 3 == 1) ? h.luma.Get() : h.feature.Get();
            if (i % 3 == 1 && !e.model.hiresR16G16) list->ClearUnorderedAccessViewUint(e.heap.gpuHandle(c), e.heap.cpuOnly(c), r, zeroes, 0, nullptr);
            else list->ClearUnorderedAccessViewFloat(e.heap.gpuHandle(c), e.heap.cpuOnly(c), r, zero, 0, nullptr);
        }
        e.clearPlanes(list);
        std::vector<D3D12_RESOURCE_BARRIER> back;
        for (auto* r : src.all()) back.push_back(transition(r, uav, srv));
        for (auto* r : dest.all()) {
            D3D12_RESOURCE_BARRIER ub{}; ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ub.UAV.pResource = r; back.push_back(ub);
        }
        list->ResourceBarrier(UINT(back.size()), back.data());
    }
    uavBarriers(list, {e.main[0].Get(), e.exposureOn ? e.exposureSums.Get() : nullptr,
                       e.exposureOn ? e.exposureState.Get() : nullptr,
                       e.borrowedOutput ? b.output.resource : nullptr});
    mark(1);
    if (e.exposureOn) {
        if (e.model.hasExpOne) {
            if (e.exposure.flags & 1u) e.dispatch(list, e.model.exposureOne, base + Impl::ExposureOneSlot, e.exposure.blocksX, e.exposure.blocks / e.exposure.blocksX);
            else e.dispatch(list, e.model.exposureOne, base + Impl::ExposureOneSlot, 1, 1);
        } else {
            if (e.exposure.flags & 1u) {
                e.dispatch(list, e.model.exposure[0], base + Impl::ExposureSlot0, e.exposure.blocksX, e.exposure.blocks / e.exposure.blocksX);
                uavBarrier(list, e.exposureSums.Get());
            }
            e.dispatch(list, e.model.exposure[1], base + Impl::ExposureSlot1, 1, 1);
        }
        if (e.model.srvParamsHead) {
            const D3D12_RESOURCE_BARRIER b = transition(e.params.Get(), uav, ParamsReadState);
            list->ResourceBarrier(1, &b);
        } else {
            uavBarriers(list, {e.params.Get(), e.exposureState.Get()});
        }
    }
    mark(2);
    std::string capturePath;
    if (!e.captureDirectory.empty() && std::filesystem::exists(e.captureDirectory + "/capture-now")) {
        std::filesystem::remove(e.captureDirectory + "/capture-now");
        capturePath = e.captureDirectory + "/frame-" + std::to_string(e.uses);
        const auto captureBase = capturePath;
        for (unsigned suffix = 1; std::filesystem::exists(capturePath); ++suffix)
            capturePath = captureBase + "-" + std::to_string(suffix);
        std::filesystem::create_directories(capturePath);
        e.captures.push_back(std::make_unique<FrameCapture>());
        e.recordingCapture = e.captures.back().get();
        auto add = [&](ID3D12Resource* resource, D3D12_RESOURCE_STATES state, const char* name) {
            e.recordingCapture->add(e.device, list, resource, state, capturePath + "/" + name);
        };
        add(e.model.srvParamsHead ? e.params.Get() : e.params.Get(), e.model.srvParamsHead ? ParamsReadState : uav, "params.bin");
        add(e.model.lut.Get(), srv, "lut.bin");
        add(b.textures.color.resource, srv, "color.bin");
        add(b.textures.motion.resource, srv, "motion.bin");
        add(b.textures.depth.resource, srv, "depth.bin");
        add(src.color.Get(), srv, "history-color.bin");
        add(src.luma.Get(), srv, "history-luma.bin");
        add(src.feature.Get(), srv, "history-feature.bin");
        std::ofstream shapeFile(capturePath + "/shape.bin", std::ios::binary);
        shapeFile.write(reinterpret_cast<const char*>(&e.shape), sizeof(e.shape));
        std::ofstream metadata(capturePath + "/textures.txt");
        for (const auto* texture : {&b.textures.color, &b.textures.motion, &b.textures.depth}) {
            const auto desc = texture->resource->GetDesc();
            metadata << desc.Width << ' ' << desc.Height << ' ' << unsigned(textureFormat(*texture)) << '\n';
        }
    }
    const auto lb = e.shape.layers[0];
    const bool front = e.front && Model::Impl::frontHolds(e.input);
    if (!front)
        e.dispatch(list, e.model.inputStage(e.input), base + Impl::InputSlot + e.previous * Impl::InputStride, UINT(lb.w) / 8, UINT(lb.h) / 8,
                   e.model.cbvParams ? InputOffset : UINT64_MAX);
    mark(3);
    if (e.model.layerCbv && !e.model.srvParamsHead) {
        auto readable = transition(e.params.Get(), uav, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
        list->ResourceBarrier(1, &readable);
    }
    const auto groups = kLayerGroups(e.shape, e.trim);
    const unsigned layers = kRecordedLayers();
    // one of the dispatches of a layer without barriers, with a rectangle of its windows
    auto launch = [&](unsigned i, unsigned phase, UINT x, UINT y, UINT width, UINT height) {
        const auto& split = e.model.split[i];
        const UINT64 params = e.model.layerParamOffset(i);
        if (i == 0 && front)
            e.dispatch(list, e.model.frontStage(e.input), base + Impl::InputSlot + e.previous * Impl::InputStride, width, height, params, 1, {x, y});
        else if (split.chains)
            e.dispatch(list, split.chain[phase], Impl::SplitChainBase + i * Impl::SplitChainSlots, width * split.z[phase], height, params, 1, {x, y});
        else
            e.dispatch(list, e.model.chain[i], Impl::ChainBase + (i == KLayers - 1 && e.model.dec0TokOut && e.previous ? KLayers : i) * Impl::ChainSlots,
                       width, height, params, 1, {x, y});
    };
    // An output stage that waits for the last layer's windows itself needs no barrier, and the head stays writable. (A group's 4 x 4 tokens lie in
    // one window with that layer's shift in every frame of makeKWindows; with another one a barrier comes in front, and no flag to wait for)
    const auto& last = e.shape.layers[KLayers - 1];
    const bool noBarrier = e.model.chained(KLayers), waits = noBarrier && last.sx == 4 && last.sy == 4;
    auto output = [&](UINT x, UINT y, UINT width, UINT height) {
        e.dispatch(list, e.outputStage(e.rgb10), base + Impl::OutputSlot + e.previous * Impl::OutputStride, width, height,
                   e.model.cbvParams ? OutputOffset : UINT64_MAX, 1,
                   {waits ? e.flagsAt[KLayers - 1] : 0, UINT(last.w + last.sx + 7) / 8, e.epoch, x | y << 16});
    };
    // The weights of the middle layers (3 MB) are read once a frame and by few waves, which each wait for theirs: a small
    // dispatch beside enc2 fetches them into the L2 cache first
    auto warm = [&](unsigned layer) {
        if (layer != 2 || !e.model.warm.state) return;
        auto first = [&](unsigned i) {
            uint32_t at = UINT32_MAX;
            for (uint32_t offset : e.model.data.offsets[i]) if (offset) at = std::min(at, offset);
            return at * 2 / 256;        // binary16 values -> blocks of 256 bytes
        };
        const UINT from = first(4), to = first(7), stream = UINT(e.model.stream->GetDesc().Width / 256);        // enc4, dec5, dec4
        if (to > from && !e.model.streamed[4]) e.dispatch(list, e.model.warm, 4 * Impl::LayerSlots, (to - from + 63) / 64, 1, UINT64_MAX, 1, {from});
        e.dispatch(list, e.model.warmStream, 3 * Impl::LayerSlots, (stream + 63) / 64, 1);
    };
    const bool parts = e.parts && front && waits;
    if (parts) {
        uavBarrier(list);
        bool warmed = false;
        for (const KPiece& p : kTwoParts(e.shape, groups)) {
            if (p.layer == KLayers) output(p.x, p.y, p.width, p.height);
            else launch(p.layer, p.phase, p.x, p.y, p.width, p.height);
            if (p.layer == 2 && !warmed) { warm(2); warmed = true; }
        }
    } else if (e.model.srvLayerInputs) {
        for (unsigned i = 0; i < layers; ++i) {
            std::vector<D3D12_RESOURCE_BARRIER> lb;
            lb.push_back(transition(e.main[i % 2].Get(), uav, srv));
            if (i > 0) lb.push_back(transition(e.main[(i + 1) % 2].Get(), srv, uav));
            if (i >= 6) lb.push_back(transition(e.skip[10 - i].Get(), uav, srv));
            list->ResourceBarrier(UINT(lb.size()), lb.data());
            const UINT table = (i == KLayers - 1 && e.model.dec0TokOut && e.previous) ? Impl::Dec0AltSlot : (i * Impl::LayerSlots);
            e.dispatch(list, e.model.network[i], table, groups[i][0], groups[i][1]);
            mark(4 + i);
        }
    } else {
        bool scratchUsed = false;
        for (unsigned i = 0; i < layers; ++i) {
            D3D12_RESOURCE_BARRIER ub[2]{};
            ub[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            ub[0].UAV.pResource = e.activation(i);
            if (i >= 6) {
                ub[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                ub[1].UAV.pResource = e.skip[10 - i].Get();
            }
            if (e.flags) { if (!e.model.chained(i)) uavBarrier(list); }     // (all of them: a chain reads and writes skips, too)
            else list->ResourceBarrier(i >= 6 ? 2u : 1u, ub);
            if ((i == 0 && front) || (e.model.chains(i) && !e.model.split[i].active)) {
                launch(i, 0, 0, 0, groups[i][0], groups[i][1]);
            } else if (e.model.split[i].chains) {
                for (unsigned p = 0; p < 6; ++p)
                    if (e.model.split[i].z[p]) launch(i, p, 0, 0, groups[i][0], groups[i][1]);
            } else if (e.model.split[i].active) {
                if (scratchUsed) uavBarrier(list, e.splitScratch.Get());
                scratchUsed = true;
                const UINT sp = Impl::SplitBase + i * Impl::SplitSlots;
                bool first = true;
                for (unsigned p = 0; p < 6; ++p) {
                    const UINT gz = e.model.split[i].z[p];
                    if (gz == 0) continue;
                    if (!first) uavBarrier(list, e.model.streamed[i] ? nullptr : e.splitScratch.Get());     // (those merge their skip tokens)
                    e.dispatch(list, e.model.split[i].phase[p], sp, groups[i][0], groups[i][1], UINT64_MAX, gz);
                    first = false;
                }
            } else {
                const UINT table = (i == KLayers - 1 && e.model.dec0TokOut && e.previous) ? Impl::Dec0AltSlot : (i * Impl::LayerSlots);
                e.dispatch(list, e.model.network[i], table, groups[i][0], groups[i][1]);
            }
            warm(i);
            mark(4 + i);
        }
    }
    if (e.model.layerCbv && !e.model.srvParamsHead) {
        auto writable = transition(e.params.Get(), D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, uav);
        list->ResourceBarrier(1, &writable);
    }
    if (noBarrier) {
        if (!waits) uavBarrier(list);
    } else if (e.model.srvParamsHead) {
        const D3D12_RESOURCE_BARRIER hb = transition(e.main[1].Get(), uav, srv);
        list->ResourceBarrier(1, &hb);
        exit.push_back(transition(e.main[1].Get(), srv, uav));
        if (e.model.srvLayerInputs) {
            exit.push_back(transition(e.main[0].Get(), srv, uav));
            for (unsigned i = 0; i < 5; ++i) exit.push_back(transition(e.skip[i].Get(), srv, uav));
        }
    } else {
        uavBarrier(list, e.main[1].Get());
    }
    if (e.model.tok.state) {
        const auto lb = e.shape.layers[0];
        e.dispatch(list, e.model.tok, base + Impl::OutputSlot + e.previous * Impl::OutputStride, (UINT(lb.w) + 7) / 8, (UINT(lb.h) + 7) / 8,
                   e.model.cbvParams ? OutputOffset : UINT64_MAX);
    }
    if (!parts) output(0, 0, (e.shape.outputWidth + 15) / 16, (e.shape.outputHeight + 15) / 16);
    mark(4 + KLayers);
    if (!e.recordingCapture) {
        if (e.borrowedOutput) uavBarrier(list, b.output.resource);
    } else {
        uavBarriers(list, {b.output.resource ? b.output.resource : e.final.Get(),
                           dest.color.Get(), dest.luma.Get(), dest.feature.Get()});
    }
    if (e.recordingCapture) {
        e.recordingCapture->add(e.device, list, e.main[1].Get(), e.model.srvParamsHead && !noBarrier ? srv : uav, capturePath + "/head.bin");
        e.recordingCapture->add(e.device, list, b.output.resource ? b.output.resource : e.final.Get(), uav, capturePath + "/output.bin");
        e.recordingCapture->add(e.device, list, dest.color.Get(), uav, capturePath + "/next-color.bin");
        e.recordingCapture->add(e.device, list, dest.luma.Get(), uav, capturePath + "/next-luma.bin");
        e.recordingCapture->add(e.device, list, dest.feature.Get(), uav, capturePath + "/next-feature.bin");
    }
    list->ResourceBarrier(UINT(exit.size()), exit.data());
    mark(KTimingStages);
    b.pending = true; b.lastUse = ++e.uses;
    e.recorded = e.current;
    e.previous = 1 - e.previous;
}


// The front of an external network's frame (the Vulkan Engine::recordFront): setup, exposure and the input stage, which
// writes the caller's tokens. The engine's own resources are back in their resting states when this returns; the
// tokens stay in COMMON and are never transitioned (hip_net_d3d12.h).
void Engine::recordFront(ID3D12GraphicsCommandList* list, const FrameProfiler& profiler) {
    auto& e = *impl;
    if (!e.external) throw std::runtime_error("recordFront needs an engine with an external network");
    if (!e.initialized || !e.model.uploaded || !e.frameSet) throw std::runtime_error("initialize/upload/setFrame before recording inference");
    if (e.recorded != SIZE_MAX) throw std::runtime_error("the previous recording was neither submitted nor discarded");
    if (e.frontDone) throw std::runtime_error("recordFront before recordBack");
    auto& b = e.bindings[e.current];
    const UINT base = Impl::BindingBase + b.block * Impl::BlockSlots;
    const auto& src = e.history[e.previous]; const auto& dest = e.history[1 - e.previous];
    auto mark = [&](uint32_t boundary) { if (profiler.mark) profiler.mark(list, boundary, profiler.user); };
    mark(0);
    ID3D12DescriptorHeap* heaps[] = {e.heap.gpu.Get()};
    list->SetDescriptorHeaps(1, heaps);
    const auto srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    std::vector<D3D12_RESOURCE_BARRIER> entry, exit;
    entry.push_back(transition(e.params.Get(), uav, D3D12_RESOURCE_STATE_COPY_DEST));
    if (e.exposureOn && e.model.hasExpOne) entry.push_back(transition(e.expParams.Get(), srv, D3D12_RESOURCE_STATE_COPY_DEST));
    for (auto* r : dest.all()) { entry.push_back(transition(r, srv, uav)); exit.push_back(transition(r, uav, srv)); }
    if (!e.borrowedOutput) { entry.push_back(transition(e.final.Get(), srv, uav)); exit.push_back(transition(e.final.Get(), uav, srv)); }
    if (e.reset) for (auto* r : src.all()) entry.push_back(transition(r, srv, uav));
    list->ResourceBarrier(UINT(entry.size()), entry.data());
    auto put = [&](UINT64 offset, const void* data, size_t bytes) { e.values.put(e.params.Get(), offset, data, bytes); };
    put(InputOffset, &e.input, sizeof(InputParams));
    put(OutputOffset, &e.output, sizeof(OutputParams));
    if (e.exposureOn) {
        if (e.model.hasExpOne) e.values.put(e.expParams.Get(), 0, &e.exposure, sizeof(ExposureParams));
        else put(ExposureOffset, &e.exposure, sizeof(ExposureParams));
    }
    e.values.record(list);
    const bool readParamsAfterWrite = e.model.srvParamsHead && !e.exposureOn;
    std::vector<D3D12_RESOURCE_BARRIER> wr{transition(e.params.Get(), D3D12_RESOURCE_STATE_COPY_DEST, readParamsAfterWrite ? ParamsReadState : uav)};
    if (e.exposureOn && e.model.hasExpOne) wr.push_back(transition(e.expParams.Get(), D3D12_RESOURCE_STATE_COPY_DEST, srv));
    list->ResourceBarrier(UINT(wr.size()), wr.data());
    if (e.model.srvParamsHead) exit.push_back(transition(e.params.Get(), ParamsReadState, uav));
    if (e.reset) {
        const float zero[4] = {}; const UINT zeroes[4] = {};
        for (UINT i = 0; i < 6; ++i) {
            const UINT c = Impl::ClearBase + i;
            auto& h = e.history[i / 3];
            auto* r = (i % 3 == 0) ? h.color.Get() : (i % 3 == 1) ? h.luma.Get() : h.feature.Get();
            if (i % 3 == 1 && !e.model.hiresR16G16) list->ClearUnorderedAccessViewUint(e.heap.gpuHandle(c), e.heap.cpuOnly(c), r, zeroes, 0, nullptr);
            else list->ClearUnorderedAccessViewFloat(e.heap.gpuHandle(c), e.heap.cpuOnly(c), r, zero, 0, nullptr);
        }
        e.clearPlanes(list);
        std::vector<D3D12_RESOURCE_BARRIER> back;
        for (auto* r : src.all()) back.push_back(transition(r, uav, srv));
        for (auto* r : dest.all()) {
            D3D12_RESOURCE_BARRIER ub{}; ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ub.UAV.pResource = r; back.push_back(ub);
        }
        list->ResourceBarrier(UINT(back.size()), back.data());
    }
    uavBarriers(list, {e.externalTokens, e.exposureOn ? e.exposureSums.Get() : nullptr,
                       e.exposureOn ? e.exposureState.Get() : nullptr,
                       e.borrowedOutput ? b.output.resource : nullptr});
    mark(1);
    if (e.exposureOn) {
        if (e.model.hasExpOne) {
            if (e.exposure.flags & 1u) e.dispatch(list, e.model.exposureOne, base + Impl::ExposureOneSlot, e.exposure.blocksX, e.exposure.blocks / e.exposure.blocksX);
            else e.dispatch(list, e.model.exposureOne, base + Impl::ExposureOneSlot, 1, 1);
        } else {
            if (e.exposure.flags & 1u) {
                e.dispatch(list, e.model.exposure[0], base + Impl::ExposureSlot0, e.exposure.blocksX, e.exposure.blocks / e.exposure.blocksX);
                uavBarrier(list, e.exposureSums.Get());
            }
            e.dispatch(list, e.model.exposure[1], base + Impl::ExposureSlot1, 1, 1);
        }
        if (e.model.srvParamsHead) {
            const D3D12_RESOURCE_BARRIER b = transition(e.params.Get(), uav, ParamsReadState);
            list->ResourceBarrier(1, &b);
        } else {
            uavBarriers(list, {e.params.Get(), e.exposureState.Get()});
        }
    }
    mark(2);
    const auto lb = e.shape.layers[0];
    e.dispatch(list, e.model.inputStage(e.input), base + Impl::InputSlot + e.previous * Impl::InputStride, UINT(lb.w) / 8, UINT(lb.h) / 8,
               e.model.cbvParams ? InputOffset : UINT64_MAX);
    uavBarrier(list, e.externalTokens);
    list->ResourceBarrier(UINT(exit.size()), exit.data());
    mark(3);
    e.frontDone = true;
}

// The back of an external network's frame (the Vulkan Engine::recordBack): the final store, which reads the caller's
// head. Record and submit it only after the external network has finished; the head stays in COMMON.
void Engine::recordBack(ID3D12GraphicsCommandList* list, const FrameProfiler& profiler) {
    auto& e = *impl;
    if (!e.external) throw std::runtime_error("recordBack needs an engine with an external network");
    if (!e.frontDone) throw std::runtime_error("recordFront before recordBack");
    auto& b = e.bindings[e.current];
    const UINT base = Impl::BindingBase + b.block * Impl::BlockSlots;
    const auto& dest = e.history[1 - e.previous];
    auto mark = [&](uint32_t boundary) { if (profiler.mark) profiler.mark(list, boundary, profiler.user); };
    mark(0);
    ID3D12DescriptorHeap* heaps[] = {e.heap.gpu.Get()};
    list->SetDescriptorHeaps(1, heaps);
    const auto srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    std::vector<D3D12_RESOURCE_BARRIER> entry, exit;
    for (auto* r : dest.all()) { entry.push_back(transition(r, srv, uav)); exit.push_back(transition(r, uav, srv)); }
    if (!e.borrowedOutput) { entry.push_back(transition(e.final.Get(), srv, uav)); exit.push_back(transition(e.final.Get(), uav, srv)); }
    if (e.model.srvParamsHead) { entry.push_back(transition(e.params.Get(), uav, ParamsReadState)); exit.push_back(transition(e.params.Get(), ParamsReadState, uav)); }
    list->ResourceBarrier(UINT(entry.size()), entry.data());
    // the external network wrote the head after the front retired on the CPU: this UAV barrier invalidates the caches
    // the final store reads it through
    uavBarrier(list, e.externalHead);
    if (e.model.tok.state) {
        const auto lb = e.shape.layers[0];
        e.dispatch(list, e.model.tok, base + Impl::OutputSlot + e.previous * Impl::OutputStride, (UINT(lb.w) + 7) / 8, (UINT(lb.h) + 7) / 8,
                   e.model.cbvParams ? OutputOffset : UINT64_MAX);
    }
    e.dispatch(list, e.outputStage(e.rgb10), base + Impl::OutputSlot + e.previous * Impl::OutputStride,
               (e.shape.outputWidth + 15) / 16, (e.shape.outputHeight + 15) / 16,
               e.model.cbvParams ? OutputOffset : UINT64_MAX);
    mark(1);
    if (e.borrowedOutput) uavBarrier(list, b.output.resource);
    list->ResourceBarrier(UINT(exit.size()), exit.data());
    mark(2);
    b.pending = true; b.lastUse = ++e.uses;
    e.recorded = e.current;
    e.previous = 1 - e.previous;
    e.frontDone = false;
}

void Engine::submitted(ID3D12Fence* fence, uint64_t value) {
    auto& e = *impl;
    if (e.recorded == SIZE_MAX) throw std::runtime_error("no recording to report");
    auto& b = e.bindings[e.recorded];
    b.pending = false; b.inFlight = true; b.fence = fence; b.value = fence ? value : e.uses;
    if (e.recordingCapture) {
        e.recordingCapture->pending = false; e.recordingCapture->fence = fence;
        e.recordingCapture->value = fence ? value : e.uses;
        e.recordingCapture = nullptr;
    }
    e.recorded = SIZE_MAX; e.frameSet = false;
}
bool Engine::idle() const {
    auto& e = *impl;
    if (e.recorded != SIZE_MAX) return false;
    e.retire();
    return std::none_of(e.bindings.begin(), e.bindings.end(), [](const Impl::Bindings& b) { return b.inFlight; });
}
void Engine::discarded() {
    auto& e = *impl;
    if (e.recorded == SIZE_MAX) throw std::runtime_error("no recording to report");
    e.bindings[e.recorded].pending = false;
    if (e.recordingCapture) {
        e.captures.erase(std::remove_if(e.captures.begin(), e.captures.end(), [&](const auto& c) {
            return c.get() == e.recordingCapture;
        }), e.captures.end());
        e.recordingCapture = nullptr;
    }
    e.recorded = SIZE_MAX; e.frameSet = false;
    e.previous = 1 - e.previous;     // the history stays at the last submitted frame
    e.frontDone = false;
}
ID3D12Resource* Engine::outputImage() const { return impl->final.Get(); }
ID3D12Resource* Engine::headBuffer() const { return impl->external ? impl->externalHead : impl->main[1].Get(); }
ID3D12Resource* Engine::tokenBuffer() const { return impl->external ? impl->externalTokens : impl->main[0].Get(); }
uint64_t Engine::headBytes() const { auto s = impl->shape.layers[0]; return uint64_t(s.w) * s.h * 40 * 2; }
uint64_t Engine::networkTokenBytes(const Shape& shape) { const auto s = shape.layers[0]; return uint64_t(s.w) * s.h * 16 * 2; }
uint64_t Engine::networkHeadBytes(const Shape& shape) { const auto s = shape.layers[0]; return uint64_t(s.w) * s.h * 40 * 2; }
std::array<ID3D12Resource*, 3> Engine::historyImages() const {
    // the replay's history seeds and readbacks are RGBA16F colour images
    if (impl->model.historyPlanes)
        throw std::runtime_error("the history images need K stages built with K_HIST_PLANAR=0 (the package has d3d12_history_planes.bin)");
    auto& h = impl->history[impl->previous]; return {h.color.Get(), h.luma.Get(), h.feature.Get()};
}
#include "runtime_m_rdna3.inc"
} // namespace d4r::dx
