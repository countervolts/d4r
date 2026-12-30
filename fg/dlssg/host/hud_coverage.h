// How much of the scene the HUD covers, for DLSS-G's HUD model. A caller hands over the finished picture and the same one
// without the HUD ("bare"), seldom the HUD itself. DLSS-G then takes parts of the HUD for the scene, drags them along with it
// and smears the scene next to them. Given the HUD's coverage (its alpha), it keeps the two apart; the HUD's colour it gets
// from the two pictures itself.
//
// One real frame cannot tell the coverage: a grey box looks like white glass over black. Two can. Behind a HUD that stays as it
// is, the finished picture changes by "through" times what the bare one does, 0 for a solid HUD, 1 for no HUD. A HUD that is
// new or has changed counts as solid. A compute pass, once per real frame and before DLSS-G.
#pragma once
#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace hud {
inline constexpr char kShader[] = R"HLSL(
#define ROOT "RootConstants(num32BitConstants=10, b0), " \
             "DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0, numDescriptors=2)), UAV(u2)"
cbuffer Constants : register(b0)
{
    uint2 finishedAt, bareAt, size;           // where the pictures start in their textures, and their size
    uint number, numberBefore;                // of this real frame and the last one, 1 to 15
    float noise;                              // colours this close are the same (dithering)
    uint hide;                                // 1: the coverage is 0, whatever is found
};
Texture2D<float4> Finished : register(t0);
Texture2D<float4> Bare : register(t1);
RWTexture2D<unorm float> Coverage : register(u0);
RWTexture2D<uint2> Notes : register(u1);      // the last HUD here: finished, bare (10 bits per colour), its frame (2 bits each)
RWByteAddressBuffer Counts : register(u2);    // one of 64 pixels: the HUD's in all real frames so far, those as in the frame before

uint pack(float3 c) { const uint3 v = (uint3)(saturate(c) * 1023.0 + 0.5); return v.x | v.y << 10 | v.z << 20; }
float3 unpack(uint v) { return float3(v & 1023, v >> 10 & 1023, v >> 20 & 1023) / 1023.0; }
float most(float3 v) { return max(v.x, max(v.y, v.z)); }

[RootSignature(ROOT)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= size)) return;
    const float3 finished = Finished[finishedAt + id.xy].rgb, bare = Bare[bareAt + id.xy].rgb, added = finished - bare;
    const float strength = most(abs(added));
    if (strength <= noise) {
        Coverage[id.xy] = 0.0;
        return;
    }
    // no less than the pixel's own colours need: a HUD adds no less than black and no more than white
    const float least = saturate(most(added < 0.0 ? -added / max(bare, 1e-4) : added / max(1.0 - bare, 1e-4)));
    float coverage = strength > 10.0 / 255.0 ? 1.0 : least;   // a faint one is a glow, or grain
    bool stayed = false;
    const uint2 before = Notes[id.xy];
    const uint numberThen = before.x >> 30 | before.y >> 30 << 2;
    if (numberThen != 0) {
        const float3 finishedBy = finished - unpack(before.x), bareBy = bare - unpack(before.y);
        const float through = clamp(dot(finishedBy, bareBy) / (dot(bareBy, bareBy) + 1.2e-5), 0.0, 1.0 - least);
        stayed = most(abs(finishedBy - through * bareBy)) <= 4.0 / 255.0 + 0.1 * most(abs(bareBy));
        if (stayed) coverage = 1.0 - through;
    }
    Coverage[id.xy] = hide ? 0.0 : coverage;
    Notes[id.xy] = uint2(pack(finished) | number << 30, pack(bare) | number >> 2 << 30);
    if (((id.x | id.y) & 7) == 0) {
        Counts.InterlockedAdd(0, 1);
        if (stayed && numberThen == numberBefore) Counts.InterlockedAdd(4, 1);
    }
}
)HLSL";

// The format to read a picture in; UNKNOWN: none the pass takes (an sRGB type would convert on the way, and linear light has no
// even steps)
inline DXGI_FORMAT viewFormat(DXGI_FORMAT f)
{
    switch (f) {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_UNORM: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: case DXGI_FORMAT_R10G10B10A2_UNORM: return DXGI_FORMAT_R10G10B10A2_UNORM;
    default: return DXGI_FORMAT_UNKNOWN;
    }
}

struct Picture {
    ID3D12Resource* texture = nullptr;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;   // viewFormat
    UINT x = 0, y = 0;                          // where it starts in the texture
};

// Whether the two pictures differ by a HUD: for some frames now, on a part of the screen and mostly as in the frame before.
// Where the bare picture is another one than it should be (a frame old, from before the tone mapping), they differ nearly
// everywhere or in other places each time.
struct Trust {
    float covered = 0.0f, stayed = 0.0f;   // shares of the screen, a few frames ago
    unsigned known = 0, good = 0;          // frames so far, and in a row
    bool hud() const { return good >= 8; }
    void take(float coveredThen, float stayedThen)
    {
        covered = coveredThen, stayed = stayedThen, ++known;
        const float changed = covered - stayed;
        // What is taken for a HUD has more leeway: parts of it come, go and move, and little can go wrong on 1 % of the screen
        const bool passed = hud() ? covered <= 0.55f && changed <= 0.4f * covered + 0.01f
                                  : covered <= 0.5f && changed <= 0.25f * covered + 0.002f;
        good = passed ? good + 1 : 0;
    }
};

// The pass of one DLSS-G feature. It goes away with the feature, whose frames are done then.
class Pass {
public:
    const char* problem = nullptr;   // why there is none
    Trust trust;

    Pass() = default;
    Pass(const Pass&) = delete;
    Pass& operator=(const Pass&) = delete;
    ~Pass()
    {
        const std::initializer_list<IUnknown*> own{rootSignature_, pipeline_, heap_, coverage_, notes_, counts_, answers_};
        for (IUnknown* o : own)
            if (o) o->Release();
        for (ID3D12Resource* r : outgrown_) r->Release();
    }

    // 0: no HUD, 1: solid. As large as the picture, in NON_PIXEL_SHADER_RESOURCE.
    ID3D12Resource* coverage() const { return coverage_; }

    // Ready for pictures of this size
    bool prepare(ID3D12Device* device, UINT width, UINT height)
    {
        if (!problem && !pipeline_) create(device);
        if (problem) return false;
        if (width == width_ && height == height_) return true;
        for (ID3D12Resource** r : {&coverage_, &notes_}) {
            if (*r) outgrown_.push_back(*r);   // the GPU may still use it
            *r = nullptr;
        }
        width_ = width, height_ = height;
        const auto texture = [&](DXGI_FORMAT f, D3D12_RESOURCE_STATES state) {
            D3D12_RESOURCE_DESC d{};
            d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D, d.Width = width, d.Height = height, d.Format = f;
            d.DepthOrArraySize = d.MipLevels = 1, d.SampleDesc.Count = 1, d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            return resource(device, D3D12_HEAP_TYPE_DEFAULT, d, state);
        };
        coverage_ = texture(DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        notes_ = texture(DXGI_FORMAT_R32G32_UINT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);   // zeros: no number
        if (!coverage_ || !notes_) problem = "no memory";
        return !problem;
    }

    // Before each record(): the counts of kLater frames ago go to trust. Nothing waits for the GPU: a count that is not there yet
    // is an old one, and gives no possible share.
    void judge()
    {
        if (frames_ > kLater) {
            const uint32_t then = frames_ - kLater + 1;
            const float all = float((width_ + 7) / 8) * float((height_ + 7) / 8);
            const auto share = [&](int which) {
                return (known_[then % kAnswers * 2 + which] - known_[(then - 1) % kAnswers * 2 + which]) / all;
            };
            const float covered = share(0), stayed = share(1);
            if (covered <= 1.0f && stayed <= covered) trust.take(covered, stayed);
        }
    }

    // Once per real frame. The finished and the bare picture in NON_PIXEL_SHADER_RESOURCE.
    void record(ID3D12Device* device, ID3D12GraphicsCommandList* list, const Picture& finished, const Picture& bare, bool hide)
    {
        ++frames_;
        const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        const UINT at = frames_ % kTables * kViews * step;
        D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap_->GetCPUDescriptorHandleForHeapStart();
        D3D12_GPU_DESCRIPTOR_HANDLE gpu = heap_->GetGPUDescriptorHandleForHeapStart();
        cpu.ptr += at, gpu.ptr += at;
        for (const Picture& p : {finished, bare}) {
            D3D12_SHADER_RESOURCE_VIEW_DESC v{};
            v.Format = p.format, v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D, v.Texture2D.MipLevels = 1;
            v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            device->CreateShaderResourceView(p.texture, &v, cpu);
            cpu.ptr += step;
        }
        for (ID3D12Resource* r : {coverage_, notes_}) {
            device->CreateUnorderedAccessView(r, nullptr, nullptr, cpu);
            cpu.ptr += step;
        }
        const bool fine = finished.format == DXGI_FORMAT_R10G10B10A2_UNORM && bare.format == finished.format;
        const struct {
            UINT finishedAt[2], bareAt[2], size[2], number, numberBefore;
            float noise;
            UINT hide;
        } c = {{finished.x, finished.y}, {bare.x, bare.y}, {width_, height_}, frames_ % 15 + 1, (frames_ + 14) % 15 + 1,
               fine ? 4.5f / 1023 : 2.5f / 255, hide};
        static_assert(sizeof c == 10 * 4);

        const auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        D3D12_RESOURCE_BARRIER b[2] = {change(coverage_, kRead, kWrite), {}};
        b[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;   // the last frame's notes
        list->ResourceBarrier(2, b);
        list->SetDescriptorHeaps(1, &heap_);
        list->SetComputeRootSignature(rootSignature_);
        list->SetPipelineState(pipeline_);
        list->SetComputeRoot32BitConstants(0, sizeof c / 4, &c, 0);
        list->SetComputeRootDescriptorTable(1, gpu);
        list->SetComputeRootUnorderedAccessView(2, counts_->GetGPUVirtualAddress());
        list->Dispatch((width_ + 7) / 8, (height_ + 7) / 8, 1);
        b[0] = change(coverage_, kWrite, kRead), b[1] = change(counts_, kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->ResourceBarrier(2, b);
        list->CopyBufferRegion(answers_, frames_ % kAnswers * kCounts, counts_, 0, kCounts);
        b[1] = change(counts_, D3D12_RESOURCE_STATE_COPY_SOURCE, kWrite);
        list->ResourceBarrier(1, &b[1]);
    }

private:
    static constexpr uint32_t kTables = 16, kViews = 4;   // descriptors for more frames than are ever under way
    static constexpr uint32_t kAnswers = 64, kLater = 4, kCounts = 2 * sizeof(uint32_t);
    ID3D12RootSignature* rootSignature_ = nullptr;
    ID3D12PipelineState* pipeline_ = nullptr;
    ID3D12DescriptorHeap* heap_ = nullptr;
    ID3D12Resource *coverage_ = nullptr, *notes_ = nullptr, *counts_ = nullptr, *answers_ = nullptr;
    std::vector<ID3D12Resource*> outgrown_;
    const volatile uint32_t* known_ = nullptr;   // answers_, mapped
    UINT width_ = 0, height_ = 0;
    uint32_t frames_ = 0;                        // recorded so far

    static D3D12_RESOURCE_BARRIER change(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
    {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {r, 0, from, to};
        return b;
    }

    static ID3D12Resource* resource(ID3D12Device* device, D3D12_HEAP_TYPE heap, const D3D12_RESOURCE_DESC& d,
                                    D3D12_RESOURCE_STATES state)
    {
        const D3D12_HEAP_PROPERTIES h{heap};
        ID3D12Resource* r = nullptr;
        return SUCCEEDED(device->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, __uuidof(ID3D12Resource),
                                                         (void**)&r)) ? r : nullptr;
    }

    void create(ID3D12Device* device)
    {
        static ID3DBlob* const code = [] {   // once per process: the compiler takes its time
            const HMODULE compiler = LoadLibraryExW(L"d3dcompiler_47.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            const auto compile = compiler ? reinterpret_cast<pD3DCompile>(GetProcAddress(compiler, "D3DCompile")) : nullptr;
            ID3DBlob *made = nullptr, *errors = nullptr;
            if (compile)
                compile(kShader, std::strlen(kShader), "hud", nullptr, nullptr, "main", "cs_5_1", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
                        &made, &errors);
            if (errors) errors->Release();
            return made;
        }();
        if (!code) {
            problem = "d3dcompiler_47.dll does not compile the shader";
            return;
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
        p.CS = {code->GetBufferPointer(), code->GetBufferSize()};
        if (SUCCEEDED(device->CreateRootSignature(0, p.CS.pShaderBytecode, p.CS.BytecodeLength, __uuidof(ID3D12RootSignature),
                                                  (void**)&rootSignature_))) {
            p.pRootSignature = rootSignature_;
            device->CreateComputePipelineState(&p, __uuidof(ID3D12PipelineState), (void**)&pipeline_);
        }
        const D3D12_DESCRIPTOR_HEAP_DESC h{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kViews * kTables,
                                           D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
        device->CreateDescriptorHeap(&h, __uuidof(ID3D12DescriptorHeap), (void**)&heap_);
        D3D12_RESOURCE_DESC b{};
        b.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER, b.Width = kAnswers * kCounts, b.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        b.Height = b.DepthOrArraySize = b.MipLevels = 1, b.SampleDesc.Count = 1;
        answers_ = resource(device, D3D12_HEAP_TYPE_READBACK, b, D3D12_RESOURCE_STATE_COPY_DEST);
        b.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        counts_ = resource(device, D3D12_HEAP_TYPE_DEFAULT, b, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        void* data = nullptr;
        D3D12_FEATURE_DATA_FORMAT_SUPPORT s{DXGI_FORMAT_R32G32_UINT, {}, {}};
        if (!pipeline_) problem = "the driver does not take the shader";
        else if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &s, sizeof s)) ||
                 !(s.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD)) problem = "the driver cannot read a texture it writes";
        else if (!heap_ || !counts_ || !answers_ || FAILED(answers_->Map(0, nullptr, &data))) problem = "no memory";
        known_ = static_cast<const uint32_t*>(data);
    }
};
} // namespace hud
