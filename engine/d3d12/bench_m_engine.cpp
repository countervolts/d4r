// d4r-m-engine MODEL RW RH OW OH OUTPUT_PREFIX|- REPEATS -- COLOR MOTION DEPTH JX JY ...
// Preset M (or K: a package with d3d12_layer_cbv.bin, through GameUpscaler) through the engine the shim uses (runtime_m_d3d12.cpp), on replay_m_d3d12.cpp's raw frames: the frames once as a
// sequence (each output written unless the prefix is -), then REPEATS times more, without a reset, for the stages' median GPU times.
// D4R_BENCH_BUSY=1: a timed frame of M follows an untimed one without a gap.
// D4R_BENCH_IDLE=MS: a pause before every frame, in which the GPU's clocks drop, and the time of each frame of the sequence. D4R_BENCH_EXPOSURE=1: preset K measures the exposure. D4R_BENCH_OUTPUT=rgb10|e5|rgba8: the output's format (the frames are
// written as raw texels of it).
#include "game_d3d12.h"
#include "runtime_m_d3d12.h"
#include <memory>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dxgi1_6.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
using Microsoft::WRL::ComPtr;
#define CK(x) do { const HRESULT hr_ = (x); if (FAILED(hr_)) throw std::runtime_error(#x + std::string(": ") + std::to_string(hr_)); } while (0)
namespace {
#include "replay_resources.h"
void copy(Device& d, ID3D12Resource* image, D3D12_RESOURCE_STATES state, std::vector<char>& data, bool up, UINT texel) {
    const auto desc = image->GetDesc();
    UINT64 size; D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    d.dev->GetCopyableFootprints(&desc, 0, 1, 0, &fp, nullptr, nullptr, &size);
    const size_t row = size_t(desc.Width) * texel;
    if (up && data.size() != row * desc.Height) throw std::runtime_error("wrong input size");
    data.resize(row * desc.Height);
    auto staging = d.buffer(size, up ? D3D12_HEAP_TYPE_UPLOAD : D3D12_HEAP_TYPE_READBACK);
    char* at;
    auto walk = [&] { CK(staging.r->Map(0, nullptr, reinterpret_cast<void**>(&at)));
        for (UINT y = 0; y < desc.Height; ++y) { char *t = at + size_t(fp.Footprint.RowPitch) * y, *o = data.data() + row * y; std::memcpy(up ? t : o, up ? o : t, row); }
        staging.r->Unmap(0, nullptr); };
    if (up) walk();
    D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition = {image, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, state, up ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COPY_SOURCE};
    d.list->ResourceBarrier(1, &b);
    D3D12_TEXTURE_COPY_LOCATION t{image, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}}, s{staging.get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
    s.PlacedFootprint = fp;
    d.list->CopyTextureRegion(up ? &t : &s, 0, 0, 0, up ? &s : &t, nullptr);
    std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
    d.list->ResourceBarrier(1, &b);
    d.submit();
    if (!up) walk();
}
}
int main(int argc, char** argv) try {
    int sep = 0;
    for (int i = 1; i < argc; ++i) if (!std::strcmp(argv[i], "--")) sep = i;
    if (sep != 8 || (argc - sep - 1) % 5 || argc == sep + 1) { std::fprintf(stderr, "usage: see bench_m_engine.cpp\n"); return 2; }
    const UINT rw = std::atoi(argv[2]), rh = std::atoi(argv[3]), ow = std::atoi(argv[4]), oh = std::atoi(argv[5]);
    const std::string prefix = argv[6]; const int repeats = std::atoi(argv[7]), frames = (argc - sep - 1) / 5;
    Device d; ComPtr<IDXGIFactory6> factory; ComPtr<IDXGIAdapter1> adapter; ComPtr<ID3D12Debug> debug;
    if (std::getenv("D4R_D3D12_DEBUG")) { CK(D3D12GetDebugInterface(IID_PPV_ARGS(&debug))); debug->EnableDebugLayer(); }
    CK(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)));
    CK(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)));
    CK(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&d.dev)));
    D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
    CK(d.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&d.queue)));
    CK(d.dev->CreateCommandAllocator(qd.Type, IID_PPV_ARGS(&d.alloc)));
    CK(d.dev->CreateCommandList(0, qd.Type, d.alloc.Get(), nullptr, IID_PPV_ARGS(&d.list)));
    CK(d.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&d.fence)));
    const bool k = std::ifstream(std::string(argv[1]) + "/d3d12_layer_cbv.bin").good();
    std::unique_ptr<d4r::dx::MModel> model; std::unique_ptr<d4r::dx::MEngine> engine;
    std::unique_ptr<d4r::dx::Model> modelK; std::unique_ptr<d4r::dx::GameUpscaler> engineK;
    if (k) { modelK = std::make_unique<d4r::dx::Model>(d.dev.Get(), argv[1]); engineK = std::make_unique<d4r::dx::GameUpscaler>(*modelK, ow, oh, rw, rh); }
    else { model = std::make_unique<d4r::dx::MModel>(d.dev.Get(), argv[1]); engine = std::make_unique<d4r::dx::MEngine>(*model, rw, rh, ow, oh); }
    const UINT marks = k ? d4r::KTimingStages + 1 : 8;
    struct Input { Res color, motion, depth; float jitter[2]; };
    std::vector<Input> in(frames);
    for (int f = 0; f < frames; ++f) {
        char** a = argv + sep + 1 + 5 * f; auto& i = in[f];
        i.color = d.texture(rw, rh, DXGI_FORMAT_R16G16B16A16_FLOAT); i.motion = d.texture(rw, rh, DXGI_FORMAT_R16G16_FLOAT); i.depth = d.texture(rw, rh, DXGI_FORMAT_R32_FLOAT);
        i.jitter[0] = float(std::atof(a[3])); i.jitter[1] = float(std::atof(a[4]));
        Res* r[] = {&i.color, &i.motion, &i.depth}; const UINT texel[] = {8, 4, 4};
        for (int k = 0; k < 3; ++k) { d.use(*r[k], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); d.flushBarriers(); auto data = slurp(a[k]); copy(d, r[k]->get(), r[k]->state, data, true, texel[k]); }
    }
    const char* outputEnv = std::getenv("D4R_BENCH_OUTPUT"); const std::string outputName = outputEnv ? outputEnv : "";
    const DXGI_FORMAT outputFormat = outputName == "rgb10" ? DXGI_FORMAT_R10G10B10A2_UNORM : outputName == "e5" ? DXGI_FORMAT_R9G9B9E5_SHAREDEXP :
                                     outputName == "rgba8" ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_R16G16B16A16_FLOAT;
    const UINT outputTexel = outputFormat == DXGI_FORMAT_R16G16B16A16_FLOAT ? 8 : 4;
    const bool measure = std::getenv("D4R_BENCH_EXPOSURE") != nullptr;
    const bool busy = std::getenv("D4R_BENCH_BUSY") != nullptr;
    const DWORD idle = std::getenv("D4R_BENCH_IDLE") ? DWORD(std::atoi(std::getenv("D4R_BENCH_IDLE"))) : 0;
    auto output = d.texture(ow, oh, outputFormat);
    d.use(output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); d.submit();
    ComPtr<ID3D12QueryHeap> queries; D3D12_QUERY_HEAP_DESC qh{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, marks, 0};
    CK(d.dev->CreateQueryHeap(&qh, IID_PPV_ARGS(&queries)));
    auto stamps = d.buffer(256, D3D12_HEAP_TYPE_READBACK); UINT64 hz; CK(d.queue->GetTimestampFrequency(&hz));
    d4r::dx::FrameProfiler profiler{[](ID3D12GraphicsCommandList* l, uint32_t i, void* u) { l->EndQuery(static_cast<ID3D12QueryHeap*>(u), D3D12_QUERY_TYPE_TIMESTAMP, i); }, queries.Get()};
    std::vector<std::vector<double>> times(marks);
    for (int run = 0; run <= repeats; ++run) for (int f = 0; f < frames; ++f) {
        d4r::dx::MFrameSettings s; s.jitter[0] = in[f].jitter[0]; s.jitter[1] = in[f].jitter[1]; s.reset = !run && f == 0;
        d4r::dx::FrameTextures t{}; t.color = {in[f].color.get(), DXGI_FORMAT_R16G16B16A16_FLOAT}; t.motion = {in[f].motion.get(), DXGI_FORMAT_R16G16_FLOAT}; t.depth = {in[f].depth.get(), DXGI_FORMAT_R32_FLOAT};
        if (k) {
            d4r::dx::GameFrame g{}; g.settings = d4r::FrameSettings{rw, rh}; g.settings.reset = !run && f == 0;
            for (int a = 0; a < 2; ++a) g.settings.jitter[a] = in[f].jitter[a];
            const auto srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            g.color = {in[f].color.get(), srv, t.color.format}; g.motion = {in[f].motion.get(), srv, t.motion.format}; g.depth = {in[f].depth.get(), srv, t.depth.format};
            g.output = {output.get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, outputFormat};
            g.settings.autoExposure = measure;
            engineK->record(d.list.Get(), g, profiler);
        } else {
        // (behind another frame of the same list the GPU's clocks are up, as in a game)
        if (run && busy) { engine->setFrame(t, s, {output.get(), outputFormat}); engine->recordFrame(d.list.Get(), {}); engine->submitted(d.fence.Get(), d.fenceValue + 1); }
        engine->setFrame(t, s, {output.get(), outputFormat});
        engine->recordFrame(d.list.Get(), profiler);
        }
        d.list->ResolveQueryData(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, marks, stamps.get(), 0);
        if (k) engineK->submitted(d.fence.Get(), d.fenceValue + 1); else engine->submitted(d.fence.Get(), d.fenceValue + 1);
        if (idle) Sleep(idle);
        d.submit();
        UINT64* v; CK(stamps.r->Map(0, nullptr, reinterpret_cast<void**>(&v)));
        if (idle && !run) std::printf("%.0f ", double(v[marks - 1] - v[0]) * 1e6 / hz);
        if (run) { for (UINT m = 1; m < marks; ++m) times[m].push_back(double(v[m] - v[m - 1]) * 1e6 / hz); times[0].push_back(double(v[marks - 1] - v[0]) * 1e6 / hz); }
        stamps.r->Unmap(0, nullptr);
        if (!run && prefix != "-") { std::vector<char> data; copy(d, output.get(), output.state, data, false, outputTexel); std::ofstream(prefix + "-" + std::to_string(f) + ".rgba16f", std::ios::binary).write(data.data(), std::streamsize(data.size())); }
    }
    const char* names[] = {"total", "parameters", "exposure", "input", "network", "expansion", "reconstruction", "downsample"};
    const char* namesK[] = {"total", "parameters", "exposure", "input", "enc0", "enc1", "enc2", "enc3", "enc4", "dec5", "dec4", "dec3", "dec2", "dec1", "dec0", "reconstruction", "end"};
    if (repeats) for (UINT m = 0; m < marks; ++m) { auto& t = times[m]; std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end()); std::printf("%s %.0f  ", (k ? namesK : names)[m], t[t.size() / 2]); }
    std::printf("\n");
    if (ComPtr<ID3D12InfoQueue> info; debug && SUCCEEDED(d.dev.As(&info))) for (UINT64 i = 0; i < info->GetNumStoredMessages(); ++i) {
        SIZE_T bytes = 0; info->GetMessage(i, nullptr, &bytes);
        std::vector<char> storage(bytes); auto* m = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
        CK(info->GetMessage(i, m, &bytes));
        if (m->Severity <= D3D12_MESSAGE_SEVERITY_WARNING) std::printf("debug layer %d: %s\n", int(m->Severity), m->pDescription);
    }
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
