// Modified in this fork for CUDA Ray Reconstruction support and validation (2026).
// Drives d4r_nvngx.dll through the NGX D3D12 API the way a game (or
// OptiScaler's DLSS backend) does: a D3D12 device and command queue, input
// textures in NON_PIXEL_SHADER_RESOURCE, an output UAV, and one
// EvaluateFeature per recorded command list. The inputs reproduce the CUDA
// probe's synthetic frame (ngx_cuda_probe.cpp) so the D3D12 result can be
// compared with the direct CUDA result.
//
// usage: d3d12_dlss_harness.exe SHIM_DLL OUTPUT_RAW [FRAMES [IN_W IN_H OUT_W OUT_H]]
#define WIDL_EXPLICIT_AGGREGATE_RETURNS
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <tlhelp32.h>
#include "d4r_vkd3d_interop.h"
#include "d4r_rr_bench_scene.h"

using NgxResult = unsigned int;
constexpr NgxResult NGX_SUCCESS = 1;
struct NgxHandle
{
    unsigned int Id;
};

extern "C"
{
    void d4r_ngx_set_ull(void* parameters, const char* name, unsigned long long value);
    void d4r_ngx_set_float(void* parameters, const char* name, float value);
    void d4r_ngx_set_uint(void* parameters, const char* name, unsigned int value);
    void d4r_ngx_set_int(void* parameters, const char* name, int value);
    void d4r_ngx_set_d3d12_resource(void* parameters, const char* name, ID3D12Resource* value);
    void d4r_ngx_set_void(void* parameters, const char* name, void* value);
    NgxResult d4r_ngx_get_int(void* parameters, const char* name, int* value);
    NgxResult d4r_ngx_get_uint(void* parameters, const char* name, unsigned int* value);
    NgxResult d4r_ngx_get_ull(void* parameters, const char* name, unsigned long long* value);
    NgxResult d4r_ngx_get_float(void* parameters, const char* name, float* value);
    NgxResult d4r_ngx_get_void(void* parameters, const char* name, void** value);
}

using PFN_Init = NgxResult (*)(unsigned long long, const wchar_t*, ID3D12Device*, const void*, unsigned int);
using PFN_Init_Ext = NgxResult (*)(unsigned long long, const wchar_t*, ID3D12Device*, unsigned int, const void*);
using PFN_Init_ProjectID = NgxResult (*)(const char*, int, const char*, const wchar_t*, ID3D12Device*, unsigned int, const void*);
using PFN_Parameters = NgxResult (*)(void**);
using PFN_DestroyParameters = NgxResult (*)(void*);
using PFN_GetScratchBufferSize = NgxResult (*)(unsigned int, const void*, size_t*);
using PFN_CreateFeature = NgxResult (*)(ID3D12GraphicsCommandList*, unsigned int, void*, NgxHandle**);
using PFN_Evaluate = NgxResult (*)(ID3D12GraphicsCommandList*, const NgxHandle*, void*, void*);
using PFN_Release = NgxResult (*)(NgxHandle*);
using PFN_Shutdown = NgxResult (*)();
using PFN_Shutdown1 = NgxResult (*)(ID3D12Device*);

struct NgxPathListInfo
{
    const wchar_t* const* Path;
    unsigned int Length;
};
struct NgxLoggingInfo
{
    void* LoggingCallback;
    int MinimumLoggingLevel;
    bool DisableOtherLoggingSinks;
};
struct NgxFeatureCommonInfo
{
    NgxPathListInfo PathListInfo;
    void* InternalData;
    NgxLoggingInfo LoggingInfo;
};

struct NgxApplicationIdentifier
{
    unsigned int type;
    union
    {
        unsigned long long applicationId;
        struct
        {
            const char* id;
            int engineType;
            const char* engineVersion;
        } project;
    } value;
};
struct NgxFeatureDiscovery
{
    unsigned int sdkVersion;
    unsigned int feature;
    NgxApplicationIdentifier identifier;
    const wchar_t* dataPath;
    const void* featureInfo;
};
struct NgxFeatureRequirement
{
    unsigned int supported;
    unsigned int minArchitecture;
    char minOsVersion[255];
};
using PFN_Requirements = NgxResult (*)(void*, const NgxFeatureDiscovery*, NgxFeatureRequirement*);

static ID3D12Device* g_device;
static ID3D12CommandQueue* g_queue;
static ID3D12CommandAllocator* g_allocator;
static ID3D12GraphicsCommandList* g_list;
static ID3D12Fence* g_fence;
static HANDLE g_event;
static UINT64 g_fenceValue;

static unsigned long long process_vram_kib()
{
    std::vector<unsigned long long> clients;
    unsigned long long total = 0;
    for (int fd = 0; fd < 4096; ++fd)
    {
        char path[64];
        std::snprintf(path, sizeof(path), "Z:\\proc\\self\\fdinfo\\%d", fd);
        FILE* file = std::fopen(path, "r");
        if (file == nullptr)
            continue;
        unsigned long long client = 0, vram = 0;
        bool drm = false;
        char line[256];
        while (std::fgets(line, sizeof(line), file) != nullptr)
            if (std::sscanf(line, "drm-client-id: %llu", &client) == 1)
                drm = true;
            else
                std::sscanf(line, "drm-memory-vram: %llu", &vram);
        std::fclose(file);
        if (drm && std::find(clients.begin(), clients.end(), client) == clients.end())
        {
            clients.push_back(client);
            total += vram;
        }
    }
    return total;
}

static bool check(HRESULT hr, const char* what)
{
    if (FAILED(hr))
        std::printf("%s failed: 0x%08lx\n", what, hr);
    return SUCCEEDED(hr);
}

// --- Diagnostics -----------------------------------------------------------------------------------------------
// Every log line the harness writes for a reference run can be placed in time, and a run that stops always says
// where: the last stage reached, the frame, and why it ended (watchdog, Ctrl+C, crash, GPU timeout).
static const auto g_startTime = std::chrono::steady_clock::now();
static std::atomic<const char*> g_stage{"startup"};
static std::atomic<int> g_stageFrame{0};
static std::atomic<long long> g_progressMs{0};

static double elapsed_s()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - g_startTime).count();
}
static void touch_progress()
{
    g_progressMs = static_cast<long long>(elapsed_s() * 1000.0);
}
// Records the current stage (a string literal) without printing; the watchdog and crash reports name it.
static void stage_quiet(const char* name, int frame = 0)
{
    g_stage = name;
    g_stageFrame = frame;
    touch_progress();
}
// Records and prints a stage with the time since the process started.
static void stage(const char* name, int frame = 0)
{
    stage_quiet(name, frame);
    if (frame > 0)
        std::printf("[%8.3fs] stage: %s (frame %d)\n", elapsed_s(), name, frame);
    else
        std::printf("[%8.3fs] stage: %s\n", elapsed_s(), name);
    std::fflush(stdout);
}

static void print_gpu_state(FILE* out)
{
    if (g_fence != nullptr && g_device != nullptr)
        std::fprintf(out, "  gpu: fence submitted=%llu completed=%llu device_removed_reason=0x%08lx\n",
                     static_cast<unsigned long long>(g_fenceValue),
                     static_cast<unsigned long long>(g_fence->GetCompletedValue()),
                     static_cast<unsigned long>(g_device->GetDeviceRemovedReason()));
}

static BOOL WINAPI console_ctrl_handler(DWORD type)
{
    const char* what = type == CTRL_C_EVENT ? "Ctrl+C" : type == CTRL_BREAK_EVENT ? "Ctrl+Break"
                     : type == CTRL_CLOSE_EVENT ? "console window closed" : "logoff/shutdown";
    std::printf("[%8.3fs] INTERRUPTED: %s received during stage '%s' (frame %d); %.1f s since last progress\n",
                elapsed_s(), what, g_stage.load(), g_stageFrame.load(),
                elapsed_s() - static_cast<double>(g_progressMs.load()) / 1000.0);
    print_gpu_state(stdout);
    std::fflush(stdout);
    return FALSE; // let the default handler end the process
}

static std::atomic<bool> g_safeTeardown{false};
static std::atomic<int> g_safeExitCode{0};

static LONG WINAPI unhandled_exception_filter(EXCEPTION_POINTERS* info)
{
    const DWORD code = info->ExceptionRecord->ExceptionCode;
    void* address = info->ExceptionRecord->ExceptionAddress;
    if (g_safeTeardown.load())
    {
        std::printf("[%8.3fs] teardown exception 0x%08lx ignored after run succeeded\n",
                    elapsed_s(), static_cast<unsigned long>(code));
        std::fflush(stdout);
        std::fflush(stderr);
        TerminateProcess(GetCurrentProcess(), static_cast<UINT>(g_safeExitCode.load()));
    }
    char module[MAX_PATH] = "?";
    HMODULE owner = nullptr;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           static_cast<LPCSTR>(address), &owner))
        GetModuleFileNameA(owner, module, MAX_PATH);
    std::printf("[%8.3fs] CRASH: exception 0x%08lx at %p (%s+0x%llx) during stage '%s' (frame %d)\n",
                elapsed_s(), static_cast<unsigned long>(code), address, module,
                owner != nullptr ? static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(address) - reinterpret_cast<uintptr_t>(owner)) : 0ULL,
                g_stage.load(), g_stageFrame.load());
    if (code == EXCEPTION_ACCESS_VIOLATION && info->ExceptionRecord->NumberParameters >= 2)
        std::printf("  access violation: %s address 0x%llx\n",
                    info->ExceptionRecord->ExceptionInformation[0] == 0 ? "read" :
                    info->ExceptionRecord->ExceptionInformation[0] == 1 ? "write" : "execute",
                    static_cast<unsigned long long>(info->ExceptionRecord->ExceptionInformation[1]));
    print_gpu_state(stdout);
    std::fflush(stdout);
    return EXCEPTION_EXECUTE_HANDLER;
}

// D4R_HARNESS_WATCHDOG_S=N: end the process with exit code 125 when no stage made progress for N seconds,
// reporting where it stopped (a CPU hang inside NGX has no other timeout; the GPU fence wait has its own).
static void start_watchdog()
{
    const char* setting = std::getenv("D4R_HARNESS_WATCHDOG_S");
    const int limit = setting != nullptr ? std::atoi(setting) : 0;
    if (limit <= 0)
        return;
    std::thread([limit]() {
        for (;;)
        {
            Sleep(1000);
            const double idle = elapsed_s() - static_cast<double>(g_progressMs.load()) / 1000.0;
            if (idle >= limit)
            {
                std::printf("[%8.3fs] WATCHDOG: no progress for %.0f s (limit %d s); stuck in stage '%s' (frame %d)\n",
                            elapsed_s(), idle, limit, g_stage.load(), g_stageFrame.load());
                print_gpu_state(stdout);
                std::fflush(stdout);
                std::_Exit(125);
            }
        }
    }).detach();
}

// Every D4R_HARNESS_* setting of this run, so a reference can be rerun with identical synthetic inputs.
static void print_harness_environment()
{
    char* block = GetEnvironmentStringsA();
    if (block == nullptr)
        return;
    for (const char* entry = block; *entry != '\0'; entry += std::strlen(entry) + 1)
        if (std::strncmp(entry, "D4R_", 4) == 0)
            std::printf("env: %s\n", entry);
    FreeEnvironmentStringsA(block);
}

// File version of a module without linking version.lib.
static std::string file_version(const wchar_t* path)
{
    static HMODULE version = LoadLibraryA("version.dll");
    if (version == nullptr)
        return "?";
    using SizeFn = DWORD(WINAPI*)(LPCWSTR, LPDWORD);
    using InfoFn = BOOL(WINAPI*)(LPCWSTR, DWORD, DWORD, LPVOID);
    using QueryFn = BOOL(WINAPI*)(LPCVOID, LPCWSTR, LPVOID*, PUINT);
    const auto sizeFn = reinterpret_cast<SizeFn>(reinterpret_cast<void*>(GetProcAddress(version, "GetFileVersionInfoSizeW")));
    const auto infoFn = reinterpret_cast<InfoFn>(reinterpret_cast<void*>(GetProcAddress(version, "GetFileVersionInfoW")));
    const auto queryFn = reinterpret_cast<QueryFn>(reinterpret_cast<void*>(GetProcAddress(version, "VerQueryValueW")));
    if (sizeFn == nullptr || infoFn == nullptr || queryFn == nullptr)
        return "?";
    DWORD handle = 0;
    const DWORD size = sizeFn(path, &handle);
    if (size == 0)
        return "none";
    std::vector<uint8_t> data(size);
    VS_FIXEDFILEINFO* fixed = nullptr;
    UINT length = 0;
    if (!infoFn(path, 0, size, data.data()) || !queryFn(data.data(), L"\\", reinterpret_cast<void**>(&fixed), &length) || fixed == nullptr)
        return "?";
    char text[64];
    std::snprintf(text, sizeof(text), "%lu.%lu.%lu.%lu",
                  static_cast<unsigned long>(HIWORD(fixed->dwFileVersionMS)), static_cast<unsigned long>(LOWORD(fixed->dwFileVersionMS)),
                  static_cast<unsigned long>(HIWORD(fixed->dwFileVersionLS)), static_cast<unsigned long>(LOWORD(fixed->dwFileVersionLS)));
    return text;
}

// The NGX / DLSS modules actually loaded in this process (which nvngx_dlss.dll the driver picked: the local copy,
// an OTA model or the driver's own), with path, file version and size.
static void report_ngx_modules(const char* when)
{
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, GetCurrentProcessId());
    if (snapshot == INVALID_HANDLE_VALUE)
        return;
    MODULEENTRY32W entry{};
    entry.dwSize = sizeof(entry);
    int count = 0;
    for (BOOL ok = Module32FirstW(snapshot, &entry); ok; ok = Module32NextW(snapshot, &entry))
    {
        std::wstring name = entry.szModule;
        for (wchar_t& c : name) c = static_cast<wchar_t>(towlower(c));
        if (name.find(L"ngx") == std::wstring::npos && name.find(L"dlss") == std::wstring::npos)
            continue;
        WIN32_FILE_ATTRIBUTE_DATA attributes{};
        unsigned long long bytes = 0;
        if (GetFileAttributesExW(entry.szExePath, GetFileExInfoStandard, &attributes))
            bytes = (static_cast<unsigned long long>(attributes.nFileSizeHigh) << 32) | attributes.nFileSizeLow;
        std::printf("NGX module (%s): %ls | ver=%s | size=%llu\n", when, entry.szExePath,
                    file_version(entry.szExePath).c_str(), bytes);
        ++count;
    }
    CloseHandle(snapshot);
    if (count == 0)
        std::printf("NGX module (%s): none loaded\n", when);
}

// D4R_HARNESS_NGX_LOG=<file>: NGX's own log (NVSDK_NGX_LoggingInfo callback), at
// D4R_HARNESS_NGX_LOG_LEVEL (0 off, 1 on, 2 verbose; default 2).
static FILE* g_ngxLog = nullptr;
static std::mutex g_ngxLogMutex;
static void ngx_log_callback(const char* message, int level, int feature)
{
    std::lock_guard<std::mutex> lock(g_ngxLogMutex);
    if (g_ngxLog == nullptr || message == nullptr)
        return;
    const size_t length = std::strlen(message);
    std::fprintf(g_ngxLog, "[%8.3fs] L%d F%d %s%s", elapsed_s(), level, feature, message,
                 length > 0 && message[length - 1] == '\n' ? "" : "\n");
    std::fflush(g_ngxLog);
}

// Dedicated VRAM this process uses (DXGI budget query), for comparing NGX's footprint with d4r's.
static void report_vram(const char* when)
{
    using CreateFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
    static const auto createFactory = reinterpret_cast<CreateFactoryFn>(
        reinterpret_cast<void*>(GetProcAddress(LoadLibraryA("dxgi.dll"), "CreateDXGIFactory1")));
    if (createFactory == nullptr || g_device == nullptr)
        return;
    IDXGIFactory4* factory = nullptr;
    IDXGIAdapter3* adapter = nullptr;
    if (FAILED(createFactory(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))))
        return;
    LUID luid{};
    g_device->GetAdapterLuid(&luid);
    if (SUCCEEDED(factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter))))
    {
        DXGI_QUERY_VIDEO_MEMORY_INFO local{};
        if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)))
            std::printf("VRAM (%s): process local usage %.1f MiB, budget %.1f MiB\n", when,
                        static_cast<double>(local.CurrentUsage) / (1024.0 * 1024.0),
                        static_cast<double>(local.Budget) / (1024.0 * 1024.0));
        adapter->Release();
    }
    factory->Release();
}

static void submit_and_wait()
{
    if (!check(g_list->Close(), "Close command list")) std::_Exit(1);
    ID3D12CommandList* lists[] = {g_list};
    g_queue->ExecuteCommandLists(1, lists);
    if (!check(g_queue->Signal(g_fence, ++g_fenceValue), "Signal fence")) std::_Exit(1);
    if (g_fence->GetCompletedValue() < g_fenceValue)
    {
        if (!check(g_fence->SetEventOnCompletion(g_fenceValue, g_event), "SetEventOnCompletion")) std::_Exit(1);
        DWORD timeout = 60000;
        if (const char* value = std::getenv("D4R_HARNESS_GPU_TIMEOUT_MS"))
        {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(value, &end, 10);
            if (end != value && *end == '\0' && parsed >= 1 && parsed <= 600000) timeout = parsed;
        }
        const DWORD waited = WaitForSingleObject(g_event, timeout);
        if (waited != WAIT_OBJECT_0)
        {
            std::fprintf(stderr, "[%8.3fs] GPU fence wait failed during stage '%s' (frame %d): wait=0x%lx timeout=%lu ms fence=%llu completed=%llu device=0x%08lx\n",
                         elapsed_s(), g_stage.load(), g_stageFrame.load(),
                         waited, timeout, g_fenceValue, g_fence->GetCompletedValue(), g_device->GetDeviceRemovedReason());
            std::fflush(stderr);
            // The capture is an isolated diagnostic process. Do not enter teardown with outstanding GPU work.
            std::_Exit(waited == WAIT_TIMEOUT ? 124 : 1);
        }
    }
    g_allocator->Reset();
    g_list->Reset(g_allocator, nullptr);
}

class LifetimeProbe final : public IUnknown
{
public:
    explicit LifetimeProbe(std::atomic<bool>& destroyed) : destroyed_(destroyed) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** out) override
    {
        if (!out) return E_POINTER;
        *out = nullptr;
        if (iid != __uuidof(IUnknown)) return E_NOINTERFACE;
        *out = this; AddRef(); return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override
    {
        ULONG refs = --refs_;
        if (!refs) { destroyed_ = true; delete this; }
        return refs;
    }
private:
    std::atomic<ULONG> refs_{1};
    std::atomic<bool>& destroyed_;
};

static void lifecycle_report(const char* message)
{
    std::printf("%s\n", message);
    std::fflush(stdout);
    if (const char* path = std::getenv("D4R_HARNESS_TEST_REPORT"))
        if (FILE* file = std::fopen(path, "a"))
        {
            std::fprintf(file, "%s\n", message);
            std::fclose(file);
        }
}

static bool test_external_lifetime()
{
    ID3D12DXVKInteropDeviceD4R2* interop = nullptr;
    if (!check(g_device->QueryInterface(__uuidof(ID3D12DXVKInteropDeviceD4R2),
                                       reinterpret_cast<void**>(&interop)), "lifetime interface"))
        return false;
    for (bool submitted : {false, true})
    {
        std::atomic<bool> destroyed{false};
        auto* owner = new LifetimeProbe(destroyed);
        const HRESULT retained = interop->RetainExternalResources(g_list, owner);
        const HRESULT repeated = interop->RetainExternalResources(g_list, owner);
        owner->Release();
        if (!check(retained, "retain resources") || !check(repeated, "deduplicate resources") || destroyed)
            return false;
        g_list->Close();
        ID3D12Fence* gate = nullptr;
        if (submitted)
        {
            if (!check(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence),
                                            reinterpret_cast<void**>(&gate)), "lifetime gate")) return false;
            g_queue->Wait(gate, 1);
            ID3D12CommandList* lists[] = {g_list};
            g_queue->ExecuteCommandLists(1, lists);
            Sleep(20);
            g_allocator->Reset(); // Pending submissions must keep their external owners.
            if (destroyed) { gate->Signal(1); return false; }
            gate->Signal(1);
            g_queue->Signal(g_fence, ++g_fenceValue);
            if (g_fence->GetCompletedValue() < g_fenceValue)
            {
                g_fence->SetEventOnCompletion(g_fenceValue, g_event);
                if (WaitForSingleObject(g_event, 5000) != WAIT_OBJECT_0) return false;
            }
            gate->Release();
        }
        // The fence callback may take a moment to drop the submission's allocator ref.
        const ULONGLONG start = GetTickCount64();
        do { g_allocator->Reset(); if (!destroyed) Sleep(1); }
        while (!destroyed && GetTickCount64() - start < 5000);
        if (!destroyed) return false;
        if (!check(g_list->Reset(g_allocator, nullptr), "lifetime list reset")) return false;
        lifecycle_report(submitted ? "LIFETIME submitted: retained until safe allocator reset"
                                   : "LIFETIME discarded: retained until safe allocator reset");
    }
    interop->Release();
    return true;
}

static ID3D12Resource* create_buffer(D3D12_HEAP_TYPE type, UINT64 size, D3D12_RESOURCE_STATES state)
{
    D3D12_HEAP_PROPERTIES heap = {};
    heap.Type = type;
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* buffer = nullptr;
    check(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                            __uuidof(ID3D12Resource), reinterpret_cast<void**>(&buffer)),
          "CreateCommittedResource(buffer)");
    return buffer;
}

static ID3D12Resource* create_texture(UINT width, UINT height, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags)
{
    D3D12_HEAP_PROPERTIES heap = {};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = width;
    desc.Height = height;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = format;
    desc.SampleDesc.Count = 1;
    desc.Flags = flags;
    ID3D12Resource* texture = nullptr;
    check(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                            nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(&texture)),
          "CreateCommittedResource(texture)");
    return texture;
}

static void barrier(ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = resource;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    g_list->ResourceBarrier(1, &b);
}

// Uploads tightly packed rows into a texture, leaving it in finalState.
static void upload(ID3D12Resource* texture, const void* data, UINT rowBytes, D3D12_RESOURCE_STATES finalState)
{
    D3D12_RESOURCE_DESC desc;
    texture->GetDesc(&desc);
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout;
    UINT rows;
    UINT64 rowSize, total;
    g_device->GetCopyableFootprints(&desc, 0, 1, 0, &layout, &rows, &rowSize, &total);
    ID3D12Resource* staging = create_buffer(D3D12_HEAP_TYPE_UPLOAD, total, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint8_t* mapped = nullptr;
    D3D12_RANGE none = {0, 0};
    staging->Map(0, &none, reinterpret_cast<void**>(&mapped));
    for (UINT y = 0; y < rows; ++y)
        std::memcpy(mapped + layout.Offset + static_cast<size_t>(y) * layout.Footprint.RowPitch,
                    static_cast<const uint8_t*>(data) + static_cast<size_t>(y) * rowBytes, rowBytes);
    staging->Unmap(0, nullptr);
    D3D12_TEXTURE_COPY_LOCATION destination = {};
    destination.pResource = texture;
    destination.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    D3D12_TEXTURE_COPY_LOCATION source = {};
    source.pResource = staging;
    source.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    source.PlacedFootprint = layout;
    g_list->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
    barrier(texture, D3D12_RESOURCE_STATE_COPY_DEST, finalState);
    submit_and_wait();
    staging->Release();
}

static void update_texture(ID3D12Resource* texture, const void* data, UINT rowBytes,
                           D3D12_RESOURCE_STATES currentState)
{
    barrier(texture, currentState, D3D12_RESOURCE_STATE_COPY_DEST);
    submit_and_wait();
    upload(texture, data, rowBytes, currentState);
}

static std::vector<uint8_t> read_back(ID3D12Resource* texture, D3D12_RESOURCE_STATES state, UINT rowBytes)
{
    D3D12_RESOURCE_DESC desc;
    texture->GetDesc(&desc);
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout;
    UINT rows;
    UINT64 rowSize, total;
    g_device->GetCopyableFootprints(&desc, 0, 1, 0, &layout, &rows, &rowSize, &total);
    ID3D12Resource* staging = create_buffer(D3D12_HEAP_TYPE_READBACK, total, D3D12_RESOURCE_STATE_COPY_DEST);
    barrier(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION destination = {};
    destination.pResource = staging;
    destination.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    destination.PlacedFootprint = layout;
    D3D12_TEXTURE_COPY_LOCATION source = {};
    source.pResource = texture;
    source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    g_list->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
    barrier(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state);
    submit_and_wait();
    std::vector<uint8_t> result(static_cast<size_t>(rowBytes) * rows);
    uint8_t* mapped = nullptr;
    D3D12_RANGE range = {0, static_cast<SIZE_T>(total)};
    staging->Map(0, &range, reinterpret_cast<void**>(&mapped));
    for (UINT y = 0; y < rows; ++y)
        std::memcpy(result.data() + static_cast<size_t>(y) * rowBytes,
                    mapped + layout.Offset + static_cast<size_t>(y) * layout.Footprint.RowPitch, rowBytes);
    staging->Unmap(0, nullptr);
    staging->Release();
    return result;
}

static UINT alpha_texel_bytes(DXGI_FORMAT format)
{
    return format == DXGI_FORMAT_R32_FLOAT ? 4 : (format == DXGI_FORMAT_R8_UNORM ? 1 : 2);
}

// Saved alpha stays float32 regardless of the caller's texture format.
static std::vector<uint8_t> read_alpha(ID3D12Resource* texture, DXGI_FORMAT format, UINT width, UINT height)
{
    const UINT texel = alpha_texel_bytes(format);
    auto raw = read_back(texture, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, width * texel);
    if (format == DXGI_FORMAT_R32_FLOAT)
        return raw;
    const size_t pixels = static_cast<size_t>(width) * height;
    raw.resize(pixels * sizeof(float));
    for (size_t pixel = pixels; pixel-- > 0;)
    {
        float value;
        if (texel == 1)
            value = raw[pixel] / 255.0f;
        else
        {
            uint16_t packed;
            std::memcpy(&packed, raw.data() + pixel * texel, sizeof(packed));
            value = format == DXGI_FORMAT_R16_FLOAT ? static_cast<float>(std::bit_cast<_Float16>(packed))
                                                   : packed / 65535.0f;
        }
        std::memcpy(raw.data() + pixel * sizeof(float), &value, sizeof(value));
    }
    return raw;
}

static void trace_stage(const char* stage)
{
    const char* path = std::getenv("D4R_HARNESS_TRACE");
    if (path == nullptr || path[0] == '\0')
        return;
    if (FILE* file = std::fopen(path, "a"))
    {
        std::fprintf(file, "%s\n", stage);
        std::fclose(file);
    }
}

// A CPU-rasterized, subpixel-shifted version of the synthetic fence scene.
// Positive jitter moves the image right/down in screen space, so a render
// pixel samples the scene at (pixel - jitter). Four-by-four coverage samples
// make thin-line and checkerboard changes visible to temporal DLSS.
static void render_jittered_background(std::vector<uint16_t>& color, UINT width, UINT height, UINT stride,
                                       float jitterX, float jitterY)
{
    for (UINT y = 0; y < height; ++y)
        for (UINT x = 0; x < width; ++x)
        {
            float sum[3] = {};
            for (int sy = 0; sy < 4; ++sy)
                for (int sx = 0; sx < 4; ++sx)
                {
                    const float sampleX = float(x) + (float(sx) + 0.5f) * 0.25f - 0.5f - jitterX;
                    const float sampleY = float(y) + (float(sy) + 0.5f) * 0.25f - 0.5f - jitterY;
                    const int ix = std::clamp(int(std::floor(sampleX)), 0, int(width) - 1);
                    const int iy = std::clamp(int(std::floor(sampleY)), 0, int(height) - 1);
                    const bool fence = (ix % 24 == 0) || (iy % 24 == 0);
                    const bool checker = (((ix / 4) + (iy / 4)) & 1) != 0;
                    sum[0] += fence ? 1.0f : (checker ? 0.25f : 0.05f);
                    sum[1] += ((ix + iy) % 32 < 2) ? 0.8f : (checker ? 0.05f : 0.25f);
                    sum[2] += (((ix / 8) ^ (iy / 8)) & 1) ? 0.8f : 0.05f;
                }
            const size_t pixel = static_cast<size_t>(y) * stride + x;
            for (size_t channel = 0; channel < 3; ++channel)
                color[pixel * 4 + channel] = std::bit_cast<uint16_t>(static_cast<_Float16>(sum[channel] / 16.0f));
            color[pixel * 4 + 3] = 0x3c00u;
        }
}

// Quality scene (D4R_HARNESS_QUALITY_SCENE=<report file, Windows path>): a static analytic scene with
// detail near and below the render pixel pitch (blinds, thin poles, fine
// diagonals), rendered like a game feeds DLSS: one jittered point sample per
// render pixel. Coordinates are in output pixels.
// vulkan_dlss_harness.cpp's panning pattern (D4R_HARNESS_PAN), in output pixels: edges and gradients at several scales
static float pan_scene(float x, float y, int channel)
{
    const float checker = (int(std::floor(x / 24)) + int(std::floor(y / 24))) & 1 ? 0.8f : 0.2f;
    const float waves = 0.5f + 0.5f * std::sin(x * 0.045f + channel * 1.7f) * std::cos(y * 0.031f - channel);
    const float ring = std::fmod(std::sqrt((x - 640) * (x - 640) + (y - 360) * (y - 360)) / 9.0f, 1.0f);
    return 0.45f * checker + 0.35f * waves + 0.2f * ring;
}

static float quality_scene_hdr(float x, float y, UINT outWidth, UINT outHeight);
static float quality_scene_hdr_inverse(float x, float y, UINT outWidth, UINT outHeight);
static bool quality_hdr();
static bool quality_inverse()
{
    static const bool inv = std::getenv("D4R_HARNESS_QUALITY_INVERSE") != nullptr &&
                            std::atoi(std::getenv("D4R_HARNESS_QUALITY_INVERSE")) != 0;
    return inv;
}
static float quality_scene(float x, float y, UINT outWidth, UINT outHeight)
{
    if (quality_hdr())
        return quality_inverse() ? quality_scene_hdr_inverse(x, y, outWidth, outHeight)
                                 : quality_scene_hdr(x, y, outWidth, outHeight);
    const float u = x / outWidth, v = y / outHeight;
    auto frac = [](float value) { return value - std::floor(value); };
    if (quality_inverse())
    {
        if (u > 0.05f && u < 0.45f && v > 0.1f && v < 0.9f) // inverse blinds: dark slats on bright field
            return frac(y / 5.0f) < 0.35f ? 0.06f : 0.90f;
        if (u > 0.55f && u < 0.95f && v > 0.1f && v < 0.45f) // inverse thin poles: dark wires on bright sky
            return frac(x / 7.0f) < 0.2f ? 0.08f : 0.88f;
        if (u > 0.55f && u < 0.95f && v > 0.55f && v < 0.9f) // inverse diagonals
            return frac((x + y) / 6.0f) < 0.25f ? 0.10f : 0.86f;
        return 0.72f + 0.12f * std::sin(u * 6.0f) * std::cos(v * 5.0f);
    }
    if (u > 0.05f && u < 0.45f && v > 0.1f && v < 0.9f) // blinds: 5 px period, 35% slat
        return frac(y / 5.0f) < 0.35f ? 0.9f : 0.08f;
    if (u > 0.55f && u < 0.95f && v > 0.1f && v < 0.45f) // thin poles: 7 px period, 1.4 px wide
        return frac(x / 7.0f) < 0.2f ? 0.85f : 0.1f;
    if (u > 0.55f && u < 0.95f && v > 0.55f && v < 0.9f) // fine diagonals: 6 px period
        return frac((x + y) / 6.0f) < 0.25f ? 0.8f : 0.12f;
    return 0.3f + 0.1f * std::sin(u * 6.0f) * std::cos(v * 5.0f);
}

// HDR quality scene (D4R_HARNESS_QUALITY_HDR=1 with the quality scene): scene-referred content far above 1, where
// the space an upscaler accumulates in decides how much light survives. Four regions, in output pixels:
//   0 sparkles: point lights of radius 0.35 px (value 40) on a 9 px grid over 0.04, far below the render pitch,
//     so each is sampled only on some jitter phases (specular glints, small lamps);
//   1 neon: diagonal lines 0.8 px wide (value 6) every 11 px over 0.05;
//   2 bright blinds: 5 px period, 35% slat at 4.0 over 0.08 (a window against a dark room);
//   3 gradient: smooth 0.2 .. 8 ramp (content without detail, which should not change).
// Everything else is the dim 0.3 background. D4R_HARNESS_QUALITY_HDR=2 feeds it tone mapped (x / (1 + x)), as an LDR
// game does (run it with LDR create flags); the metrics then expand the output with the inverse curve.
static int quality_hdr_region(float u, float v)
{
    if (u > 0.05f && u < 0.45f && v > 0.1f && v < 0.45f) return 0;
    if (u > 0.55f && u < 0.95f && v > 0.1f && v < 0.45f) return 1;
    if (u > 0.05f && u < 0.45f && v > 0.55f && v < 0.9f) return 2;
    if (u > 0.55f && u < 0.95f && v > 0.55f && v < 0.9f) return 3;
    return -1;
}
static float quality_scene_hdr(float x, float y, UINT outWidth, UINT outHeight)
{
    const float u = x / outWidth, v = y / outHeight;
    auto frac = [](float value) { return value - std::floor(value); };
    switch (quality_hdr_region(u, v))
    {
    case 0: { const float dx = frac(x / 9.0f) * 9.0f - 4.5f, dy = frac(y / 9.0f) * 9.0f - 4.5f;
              return dx * dx + dy * dy < 0.35f * 0.35f ? 40.0f : 0.04f; }
    case 1: return frac((x - y) / 11.0f) * 11.0f < 0.8f * 1.41421356f ? 6.0f : 0.05f;
    case 2: return frac(y / 5.0f) < 0.35f ? 4.0f : 0.08f;
    case 3: return 0.2f * std::pow(40.0f, (u - 0.55f) / 0.4f);
    default: return 0.3f;
    }
}
static float quality_scene_hdr_inverse(float x, float y, UINT outWidth, UINT outHeight)
{
    const float u = x / outWidth, v = y / outHeight;
    auto frac = [](float value) { return value - std::floor(value); };
    switch (quality_hdr_region(u, v))
    {
    case 0: { const float dx = frac(x / 9.0f) * 9.0f - 4.5f, dy = frac(y / 9.0f) * 9.0f - 4.5f;
              return dx * dx + dy * dy < 0.45f * 0.45f ? 0.02f : 20.0f; }
    case 1: return frac((x - y) / 11.0f) * 11.0f < 0.8f * 1.41421356f ? 0.02f : 6.0f;
    case 2: return frac(y / 5.0f) < 0.35f ? 0.03f : 4.0f;
    case 3: return 8.0f * std::pow(0.05f / 8.0f, (u - 0.55f) / 0.4f);
    default: return 3.0f;
    }
}
static int quality_hdr_mode()
{
    static const int mode = std::getenv("D4R_HARNESS_QUALITY_HDR") ? std::atoi(std::getenv("D4R_HARNESS_QUALITY_HDR")) : 0;
    return mode;
}
static bool quality_hdr() { return quality_hdr_mode() != 0; }

// Disocclusion + camera-cut scene (D4R_HARNESS_DISOCCLUSION=1): crisp moving foreground occluder sweeping across
// a high-frequency background with sharp depth & motion discontinuities, plus a mid-run camera cut (Reset=1).
struct DisoccBox
{
    float x0, y0, x1, y1, vx;
    bool postCut;
};
static DisoccBox disocc_box_at(int frame, UINT outWidth, UINT outHeight, int cutFrame)
{
    const bool postCut = frame >= cutFrame;
    const float bw = outWidth * 0.22f, bh = outHeight * 0.50f;
    const float y0 = outHeight * 0.25f;
    if (!postCut)
    {
        const float vx = 12.0f;
        const float x0 = outWidth * 0.15f + static_cast<float>(frame - 1) * vx;
        return {x0, y0, x0 + bw, y0 + bh, vx, false};
    }
    const float vx = -12.0f;
    const float x0 = outWidth * 0.58f + static_cast<float>(frame - cutFrame) * vx;
    return {x0, y0, x0 + bw, y0 + bh, vx, true};
}
static float disocc_scene_sample(float x, float y, UINT outWidth, UINT outHeight, const DisoccBox& box, bool* outOccluder = nullptr)
{
    const bool hit = x >= box.x0 && x < box.x1 && y >= box.y0 && y < box.y1;
    if (outOccluder) *outOccluder = hit;
    auto frac = [](float value) { return value - std::floor(value); };
    if (hit)
    {
        const float lx = x - box.x0, ly = y - box.y0;
        const bool grid = (frac(lx / 4.0f) < 0.25f) || (frac(ly / 4.0f) < 0.25f);
        return box.postCut ? (grid ? 0.85f : 0.16f) : (grid ? 0.15f : 0.78f);
    }
    const float u = x / outWidth, v = y / outHeight;
    float bg = 0.3f + 0.1f * std::sin(u * 6.0f) * std::cos(v * 5.0f);
    if (u > 0.05f && u < 0.45f && v > 0.1f && v < 0.9f)
        bg = frac(y / 5.0f) < 0.35f ? 0.9f : 0.08f;
    else if (u > 0.55f && u < 0.95f && v > 0.1f && v < 0.45f)
        bg = frac(x / 7.0f) < 0.2f ? 0.85f : 0.1f;
    else if (u > 0.55f && u < 0.95f && v > 0.55f && v < 0.9f)
        bg = frac((x + y) / 6.0f) < 0.25f ? 0.8f : 0.12f;
    return box.postCut ? (1.0f - bg) : bg;
}

// Adversarial numerical edge-case stress (D4R_HARNESS_STRESS_EDGE=1): injects small isolated patches of
// NaN, +Inf, -Inf, FP16-max (65504), negative RGB (-4.0), and FP16 subnormals (~6e-8..1.8e-6) into color.
struct StressPatch { UINT x0, y0, w, h; uint16_t bits; bool subnormal; };
static std::array<StressPatch, 6> stress_patches(UINT inWidth, UINT inHeight)
{
    return {{
        {inWidth / 8,       inHeight / 8,     4,  4,  0x7e00u, false}, // NaN
        {inWidth * 3 / 8,   inHeight / 8,     4,  4,  0x7c00u, false}, // +Inf
        {inWidth * 5 / 8,   inHeight / 8,     4,  4,  0xfc00u, false}, // -Inf
        {inWidth * 7 / 8,   inHeight / 8,     8,  8,  0x7bffu, false}, // HDR 65504 overflow
        {inWidth / 8,       inHeight * 7 / 8, 8,  8,  0xc400u, false}, // Negative -4.0
        {inWidth * 5 / 8,   inHeight * 7 / 8, 32, 32, 0x0001u, true},  // Subnormals 0x0001..0x001f
    }};
}
static void inject_stress_edge_patches(std::vector<uint16_t>& color, UINT inWidth, UINT inHeight, UINT stride)
{
    for (const StressPatch& sp : stress_patches(inWidth, inHeight))
    {
        for (UINT dy = 0; dy < sp.h && sp.y0 + dy < inHeight; ++dy)
            for (UINT dx = 0; dx < sp.w && sp.x0 + dx < inWidth; ++dx)
            {
                const size_t p = (static_cast<size_t>(sp.y0 + dy) * stride + (sp.x0 + dx)) * 4;
                const uint16_t v = sp.subnormal ? static_cast<uint16_t>(1u + ((dx + dy) & 0x1fu)) : sp.bits;
                color[p + 0] = color[p + 1] = color[p + 2] = v;
                color[p + 3] = 0x3c00u;
            }
    }
}
static void evaluate_stress_edge(const uint16_t* halves, UINT outWidth, UINT outHeight, UINT inWidth, UINT inHeight,
                                 const std::vector<float>* truth, int canvasWidth, int canvasX0, int canvasY0,
                                 int shiftX, int shiftY, const char* reportPath, int frame)
{
    const auto patches = stress_patches(inWidth, inHeight);
    const float sx = static_cast<float>(outWidth) / inWidth, sy = static_cast<float>(outHeight) / inHeight;
    auto in_box = [&](UINT x, UINT y, const StressPatch& sp, int pad) {
        const int ox0 = static_cast<int>(sp.x0 * sx) - pad, oy0 = static_cast<int>(sp.y0 * sy) - pad;
        const int ox1 = static_cast<int>((sp.x0 + sp.w) * sx) + pad, oy1 = static_cast<int>((sp.y0 + sp.h) * sy) + pad;
        return static_cast<int>(x) >= ox0 && static_cast<int>(x) < ox1 &&
               static_cast<int>(y) >= oy0 && static_cast<int>(y) < oy1;
    };
    size_t nonfinite = 0, negChannels = 0, hdr65504Nf = 0, cleanCount = 0;
    float maxOut = 0.0f, subnormalMax = 0.0f, hdr65504Max = 0.0f;
    double cleanSq = 0.0;
    for (UINT y = 0; y < outHeight; ++y)
        for (UINT x = 0; x < outWidth; ++x)
        {
            const size_t idx = static_cast<size_t>(y) * outWidth + x;
            const bool isHdr = in_box(x, y, patches[3], 4);
            const bool isSub = in_box(x, y, patches[5], -4);
            bool anyPatchNear = false;
            for (const auto& sp : patches)
                if (in_box(x, y, sp, 24)) { anyPatchNear = true; break; }
            float luma = 0.0f;
            bool finitePx = true;
            for (int c = 0; c < 3; ++c)
            {
                const float v = static_cast<float>(std::bit_cast<_Float16>(halves[idx * 4 + c]));
                if (!std::isfinite(v))
                {
                    ++nonfinite;
                    if (isHdr) ++hdr65504Nf;
                    finitePx = false;
                }
                else
                {
                    if (v < -0.01f) ++negChannels;
                    if (v > maxOut) maxOut = v;
                    if (isHdr && v > hdr65504Max) hdr65504Max = v;
                    luma += v;
                }
            }
            if (finitePx)
            {
                luma /= 3.0f;
                if (isSub && std::fabs(luma) > subnormalMax) subnormalMax = std::fabs(luma);
                if (!anyPatchNear && truth != nullptr && !truth->empty())
                {
                    const int cx = static_cast<int>(x) - shiftX, cy = static_cast<int>(y) - shiftY;
                    const float t = (*truth)[static_cast<size_t>(cy - canvasY0) * canvasWidth + (cx - canvasX0)];
                    const float d = std::clamp(luma, 0.0f, 1.0f) - std::clamp(t, 0.0f, 1.0f);
                    cleanSq += static_cast<double>(d) * d;
                    ++cleanCount;
                }
            }
        }
    const double cleanPsnr = cleanCount ? 10.0 * std::log10(1.0 / std::max(cleanSq / cleanCount, 1e-12)) : -1.0;
    const int pass = (nonfinite == 0 && subnormalMax < 0.05f) ? 1 : 0;
    FILE* out = (reportPath && *reportPath) ? std::fopen(reportPath, "a") : stdout;
    if (!out) out = stdout;
    std::fprintf(out, "STRESS summary frame=%d nonfinite=%zu neg=%zu max_out=%.4f subnormal_max=%.6f hdr65504_nf=%zu hdr65504_max=%.2f clean_psnr=%.2f pass=%d\n",
                 frame, nonfinite, negChannels, maxOut, subnormalMax, hdr65504Nf, hdr65504Max, cleanPsnr, pass);
    if (out != stdout) std::fclose(out);
}

// Actionable image-quality diagnostics vs Ground Truth (tone-mapped x/(1+x) for HDR, linear [0,1] for SDR):
//   bias         = mean(out - gt): >0 too bright, <0 too dark (exposure / tone curve mismatch)
//   sharp_ratio  = grad(out) / grad(gt): <0.90 blurrier than GT, >1.10 oversharpened/ringing/noisy
//   p99_abs/max  = 99th-percentile & peak |err|: distinguishes localized edge/clamp bugs from global drift
//   dark/mid/hi  = RMSE split by GT luminance (<0.10 shadows, 0.10..0.80 midtones, >0.80 highlights)
static void emit_quality_diag(const std::vector<float>& outImg, const std::vector<float>& gtImg,
                              UINT width, UINT height, const char* reportPath, const char* tag)
{
    const size_t n = static_cast<size_t>(width) * height;
    if (outImg.size() < n || gtImg.size() < n || n == 0) return;
    double biasSum = 0.0, darkSq = 0.0, midSq = 0.0, hiSq = 0.0;
    size_t darkN = 0, midN = 0, hiN = 0;
    double outGrad = 0.0, gtGrad = 0.0;
    std::vector<float> absErr;
    absErr.reserve(n / 4 + 1);
    float maxAbs = 0.0f;
    for (UINT y = 0; y < height; ++y)
        for (UINT x = 0; x < width; ++x)
        {
            const size_t i = static_cast<size_t>(y) * width + x;
            const float o = outImg[i], g = gtImg[i];
            const float d = o - g, ad = std::fabs(d);
            biasSum += d;
            if (ad > maxAbs) maxAbs = ad;
            if (((x | y) & 1u) == 0u) absErr.push_back(ad);
            if (g < 0.10f) { darkSq += static_cast<double>(d) * d; ++darkN; }
            else if (g <= 0.80f) { midSq += static_cast<double>(d) * d; ++midN; }
            else { hiSq += static_cast<double>(d) * d; ++hiN; }
            if (x + 1 < width && y + 1 < height)
            {
                const size_t ir = i + 1, id = i + width;
                outGrad += std::fabs(outImg[ir] - o) + std::fabs(outImg[id] - o);
                gtGrad  += std::fabs(gtImg[ir] - g)  + std::fabs(gtImg[id] - g);
            }
        }
    float p99 = 0.0f;
    if (!absErr.empty())
    {
        const size_t k = std::min(absErr.size() - 1, static_cast<size_t>(absErr.size() * 0.99));
        std::nth_element(absErr.begin(), absErr.begin() + k, absErr.end());
        p99 = absErr[k];
    }
    const double bias = biasSum / static_cast<double>(n);
    const double sharp = gtGrad > 1e-6 ? (outGrad / gtGrad) : 1.0;
    const double darkR = darkN ? std::sqrt(darkSq / darkN) : 0.0;
    const double midR  = midN  ? std::sqrt(midSq / midN)   : 0.0;
    const double hiR   = hiN   ? std::sqrt(hiSq / hiN)     : 0.0;
    FILE* out = (reportPath && *reportPath) ? std::fopen(reportPath, "a") : stdout;
    if (!out) out = stdout;
    std::fprintf(out, "DIAG summary tag=%s bias=%+.5f sharp_ratio=%.4f p99_abs=%.4f max_abs=%.4f dark_rmse=%.4f mid_rmse=%.4f hi_rmse=%.4f\n",
                 tag, bias, sharp, p99, maxAbs, darkR, midR, hiR);
    if (out != stdout) std::fclose(out);
}

// Pole and cable geometry resembling the reported Townfall failure. All
// positions are in output pixels, so both resource-width cases get identical
// active samples and only their three padding columns differ.
static float pole_scene(float x, float y, UINT outWidth, UINT outHeight)
{
    const float u = x / outWidth, v = y / outHeight;
    auto line = [](float px, float py, float ax, float ay, float bx, float by, float width) {
        const float dx = bx - ax, dy = by - ay;
        const float t = std::clamp(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0.0f, 1.0f);
        const float ex = px - ax - t * dx, ey = py - ay - t * dy;
        return ex * ex + ey * ey < width * width;
    };
    if (std::abs(u - 0.52f) < 0.004f && v > 0.15f)
        return 0.035f;
    for (float height : {0.24f, 0.36f, 0.52f, 0.68f})
        if (line(u, v, 0.49f, height, 0.55f, height - 0.004f, 0.00045f))
            return 0.045f;
    if (line(u, v, 0.0f, 0.37f, 1.0f, 0.21f, 0.00036f) ||
        line(u, v, 0.1f, 0.02f, 0.93f, 0.85f, 0.00030f) ||
        line(u, v, 0.02f, 0.7f, 0.95f, 0.44f, 0.00025f))
        return 0.04f;
    return 0.46f + 0.03f * v;
}

// --- Ray Reconstruction guide inputs ------------------------------------------
//
// A denoiser guide only proves it reached the network when its content changes the
// result, and only proves its layout when a transposed, channel-swapped,
// half-a-row-off or previous frame's copy changes it differently again. The guides
// are therefore filled with deterministic nonuniform patterns that depend on the
// texel's position, its channel, the plane it belongs to and the frame's phase, and
// the harness can perturb exactly one of those per probe evaluation.
struct GuideFormat
{
    DXGI_FORMAT format;
    unsigned channels;
    unsigned bytes;      // per texel
    const char* token;
};

// The formats a game plausibly passes, one per path the shim treats differently:
// verbatim GPU copies (rgba16f, rgba8unorm, rgba16unorm), Vulkan blits of packed
// or byte-swapped images (bgra8unorm, rgb10a2unorm, rgb11b10float) and the integer
// guides Vulkan cannot blit into floats, which stay on the host (r32uint, r32sint).
static bool guide_format(const char* token, GuideFormat& format)
{
    static const GuideFormat table[] = {
        {DXGI_FORMAT_R16G16B16A16_FLOAT, 4, 8, "rgba16f"},
        {DXGI_FORMAT_R32G32B32A32_FLOAT, 4, 16, "rgba32f"},
        {DXGI_FORMAT_R16G16B16A16_UNORM, 4, 8, "rgba16unorm"},
        {DXGI_FORMAT_R8G8B8A8_UNORM, 4, 4, "rgba8unorm"},
        {DXGI_FORMAT_R8G8B8A8_SNORM, 4, 4, "rgba8snorm"},
        {DXGI_FORMAT_B8G8R8A8_UNORM, 4, 4, "bgra8unorm"},
        {DXGI_FORMAT_R10G10B10A2_UNORM, 4, 4, "rgb10a2unorm"},
        {DXGI_FORMAT_R11G11B10_FLOAT, 4, 4, "rgb11b10float"},
        {DXGI_FORMAT_R16G16_FLOAT, 2, 4, "rg16f"},
        {DXGI_FORMAT_R32_FLOAT, 1, 4, "r32f"},
        {DXGI_FORMAT_R32_UINT, 1, 4, "r32uint"},
        {DXGI_FORMAT_R32_SINT, 1, 4, "r32sint"},
    };
    for (const GuideFormat& entry : table)
        if (std::strcmp(entry.token, token) == 0)
        {
            format = entry;
            return true;
        }
    return false;
}

// One guide texel's value. Plane, channel and phase each shift it, and every plane
// ramps along a different axis with its own checker period, so a guide that arrives
// transposed, from the wrong channel, from another plane or from another frame is a
// visibly different image rather than an indistinguishable one.
static float guide_value(unsigned plane, unsigned channel, UINT x, UINT y, UINT width, UINT height,
                         unsigned phase)
{
    if (channel == 3)
        return 1.0f;
    const float u = width > 1 ? static_cast<float>(x) / static_cast<float>(width - 1) : 0.0f;
    const float v = height > 1 ? static_cast<float>(y) / static_cast<float>(height - 1) : 0.0f;
    const float offset = 0.37f * static_cast<float>(plane) + 0.19f * static_cast<float>(channel) +
                         0.5f * static_cast<float>(phase);
    const float ramp = (plane % 2u) != 0 ? v : u;
    const float wave = 0.22f * std::sin(6.2831853f * (2.0f * u + 3.0f * v + offset));
    const unsigned shift = plane % 4u;
    const float checker = ((((x >> shift) ^ (y >> shift)) & 1u) != 0) ? 0.05f : -0.05f;
    const float value = 0.45f + 0.25f * ramp + wave + checker;
    if (plane == 0) // normals: keep a unit-length, position-dependent normal
    {
        const float nx = 2.0f * value - 1.0f, ny = 2.0f * (0.45f + 0.25f * v + wave + checker) - 1.0f;
        const float nzSquared = std::max(0.0f, 1.0f - nx * nx - ny * ny);
        if (channel == 2)
            return std::sqrt(nzSquared);
        return 0.5f * (nx + 1.0f);
    }
    return std::clamp(value, 0.0f, 1.0f);
}

// Packs one value into a small float field: 6 mantissa bits for R11G11B10_FLOAT's
// two 11-bit channels, 5 for its 10-bit channel. Values are clamped into range
// first, so everything this writes the format can represent.
static uint16_t pack_small_float(float value, unsigned mantissaBits)
{
    if (!(value > 0.0f))
        return 0;
    constexpr int bias = 15;
    const unsigned mantissaScale = 1u << mantissaBits;
    const float limit = std::ldexp(1.0f, (1 << 5) - 2 - bias);
    value = std::min(value, limit);
    int exponent = 0;
    std::frexp(value, &exponent);
    --exponent; // floor(log2(value))
    const int clamped = std::clamp(exponent + bias, 1, (1 << 5) - 2);
    const float scaled = std::ldexp(value, static_cast<int>(mantissaBits) - clamped + bias);
    const int mantissa = std::clamp(static_cast<int>(std::lround(scaled)) - static_cast<int>(mantissaScale), 0,
                                    static_cast<int>(mantissaScale) - 1);
    return static_cast<uint16_t>((static_cast<unsigned>(clamped) << mantissaBits) |
                                 static_cast<unsigned>(mantissa));
}

static void encode_guide_texel(const GuideFormat& format, const float* values, uint8_t* destination)
{
    switch (format.format)
    {
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16_FLOAT:
        for (unsigned channel = 0; channel < format.channels; ++channel)
        {
            const uint16_t packed = std::bit_cast<uint16_t>(static_cast<_Float16>(values[channel]));
            std::memcpy(destination + channel * 2, &packed, sizeof(packed));
        }
        return;
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
    case DXGI_FORMAT_R32_FLOAT:
        for (unsigned channel = 0; channel < format.channels; ++channel)
            std::memcpy(destination + channel * 4, &values[channel], sizeof(float));
        return;
    case DXGI_FORMAT_R16G16B16A16_UNORM:
        for (unsigned channel = 0; channel < format.channels; ++channel)
        {
            const uint16_t packed =
                static_cast<uint16_t>(std::lround(std::clamp(values[channel], 0.0f, 1.0f) * 65535.0f));
            std::memcpy(destination + channel * 2, &packed, sizeof(packed));
        }
        return;
    case DXGI_FORMAT_R8G8B8A8_SNORM:
        for (unsigned channel = 0; channel < format.channels; ++channel)
            destination[channel] = static_cast<uint8_t>(
                static_cast<int8_t>(std::clamp(std::lround(values[channel] * 127.0f), -127L, 127L)));
        return;
    case DXGI_FORMAT_B8G8R8A8_UNORM:
        // Stored B, G, R, A: a verbatim copy would hand the denoiser swapped channels.
        for (unsigned channel = 0; channel < format.channels; ++channel)
            destination[channel < 3 ? 2 - channel : 3] =
                static_cast<uint8_t>(std::lround(std::clamp(values[channel], 0.0f, 1.0f) * 255.0f));
        return;
    case DXGI_FORMAT_R8G8B8A8_UNORM:
        for (unsigned channel = 0; channel < format.channels; ++channel)
            destination[channel] = static_cast<uint8_t>(std::lround(std::clamp(values[channel], 0.0f, 1.0f) * 255.0f));
        return;
    case DXGI_FORMAT_R10G10B10A2_UNORM: {
        uint32_t packed = 0;
        for (unsigned channel = 0; channel < format.channels; ++channel)
        {
            const unsigned bits = channel == 3 ? 2u : 10u;
            const unsigned maximum = (1u << bits) - 1u;
            const unsigned value =
                static_cast<unsigned>(std::lround(std::clamp(values[channel], 0.0f, 1.0f) * maximum));
            packed |= (value & maximum) << (channel * 10u);
        }
        std::memcpy(destination, &packed, sizeof(packed));
        return;
    }
    case DXGI_FORMAT_R11G11B10_FLOAT: {
        const uint32_t packed = static_cast<uint32_t>(pack_small_float(values[0], 6)) |
                                (static_cast<uint32_t>(pack_small_float(values[1], 6)) << 11u) |
                                (static_cast<uint32_t>(pack_small_float(values[2], 5)) << 22u);
        std::memcpy(destination, &packed, sizeof(packed));
        return;
    }
    case DXGI_FORMAT_R32_UINT: {
        const uint32_t packed = static_cast<uint32_t>(std::lround(values[0] * 4096.0f));
        std::memcpy(destination, &packed, sizeof(packed));
        return;
    }
    case DXGI_FORMAT_R32_SINT: {
        const int32_t packed =
            static_cast<int32_t>(std::lround((values[0] - 0.5f) * 8192.0f)); // roughly [-4096, 4096]
        std::memcpy(destination, &packed, sizeof(packed));
        return;
    }
    default:
        break;
    }
    std::memset(destination, 0, format.bytes);
}

// --- comparing rendered frames ------------------------------------------------
static float luma_of(const uint8_t* pixel, bool rgba8)
{
    float sum = 0.0f;
    for (int channel = 0; channel < 3; ++channel)
        sum += rgba8 ? static_cast<float>(pixel[channel]) / 255.0f
                     : static_cast<float>(std::bit_cast<_Float16>(
                           *reinterpret_cast<const uint16_t*>(pixel + channel * 2)));
    return std::clamp(sum / 3.0f, 0.0f, 1.0f);
}

// True once a guide plane has been uploaded, so later phases update rather than create.
static bool g_uploadedGuides = false;

static std::string join_guide_formats(const std::array<std::string, 4>& names)
{
    std::string joined;
    for (const std::string& name : names)
        joined += joined.empty() ? name : ", " + name;
    return joined;
}

// Writes each guide plane's nonuniform pattern for one phase. With `push` set the content
// also goes to the plane's texture: the first write creates it, later ones are copy updates,
// exactly as a game re-renders its G-buffer every frame. `leftBias` adds a constant to every
// texel of the left half only, which is what the guide response probe needs: a change the
// denoiser can only reproduce if that texel's guide value reached it, in that place.
template <size_t Planes>
static void fill_guide_planes(std::array<ID3D12Resource*, Planes>& planes,
                              const std::array<GuideFormat, Planes>& specs,
                              std::array<std::vector<uint8_t>, Planes>& data, UINT width, UINT height,
                              unsigned phase, bool push, D3D12_RESOURCE_STATES srv, float leftBias = 0.0f)
{
    for (size_t input = 0; input < Planes; ++input)
    {
        const GuideFormat& spec = specs[input];
        data[input].assign(static_cast<size_t>(width) * height * spec.bytes, 0);
        for (UINT y = 0; y < height; ++y)
            for (UINT x = 0; x < width; ++x)
            {
                float values[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                for (unsigned channel = 0; channel < spec.channels; ++channel)
                    values[channel] = std::clamp(
                        guide_value(static_cast<unsigned>(input), channel, x, y, width, height, phase) +
                            (leftBias != 0.0f && x < width / 2 ? leftBias : 0.0f),
                        channel == 3 ? 1.0f : 0.0f, 1.0f);
                encode_guide_texel(spec, values,
                                    data[input].data() +
                                        (static_cast<size_t>(y) * width + x) * spec.bytes);
            }
        if (!push || planes[input] == nullptr)
            continue;
        if (g_uploadedGuides)
            update_texture(planes[input], data[input].data(), width * spec.bytes, srv);
        else
            upload(planes[input], data[input].data(), width * spec.bytes, srv);
    }
    g_uploadedGuides = true;
}


// D4R_HARNESS_REPLAY_DIR=<dir> replays frames captured in a game by the shim
// (D4R_SHIM_INPUT_DUMP_DIR + D4R_SHIM_CAPTURE_COUNT): frame-NNNNNN-color.rgba16f,
// -depth.r32f, -motion.rg16f and -params.txt, starting at D4R_HARNESS_REPLAY_START.
// A Ray Reconstruction capture adds -guides.txt, -guide-NN.bin and the exposure plane:
// the denoiser's own inputs, recorded in the format the game passed them, so the replay
// runs the same conversions over the same bytes the game rendered.
struct ReplayGuide
{
    std::vector<std::string> sources; // parameter names the caller registered it under
    std::vector<std::string> publish;  // names the denoiser reads it as
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    unsigned width = 0, height = 0, texelBytes = 0;
    bool converted = false;            // the shim unpacks this format into floats
    std::vector<uint8_t> bytes;
};

// A captured guide's texture, kept across frames so a game that reuses one G-buffer surface
// is replayed as the same resource rather than a fresh one per frame.
struct ReplayTexture
{
    ID3D12Resource* resource = nullptr;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    unsigned width = 0, height = 0;
    bool uploaded = false;
};

// Room for the camera matrices a capture records. Fixed, because the parameter object holds
// the pointer until a later frame replaces it: storage that moved would dangle the denoiser's
// read. A capture with more matrices than this is refused rather than truncated.
constexpr size_t kReplayMatrices = 8;

struct ReplayFrame
{
    std::vector<uint8_t> color, depth, motion;
    float jitterX = 0, jitterY = 0, mvScaleX = 1, mvScaleY = 1, sharpness = 0;
    float preExposure = 1, exposureScale = 1, frameTime = 16.666667f;
    int reset = 0, hasExposure = 0;
    unsigned renderWidth = 0, renderHeight = 0;
    unsigned colorBaseX = 0, colorBaseY = 0, depthBaseX = 0, depthBaseY = 0, mvBaseX = 0, mvBaseY = 0;
    // Ray Reconstruction: the guides the game bound this frame and the settings, origins and
    // camera matrices it gave the denoiser with them. matrixPresent says which of those
    // matrices the caller actually registered, so an absent one is cleared rather than
    // silently kept from an earlier frame.
    std::vector<ReplayGuide> guides;
    std::vector<std::pair<std::string, int>> scalars;
    std::vector<std::pair<std::string, unsigned>> subrects;
    std::vector<std::pair<std::string, std::array<float, 16>>> matrices;
    std::vector<std::pair<std::string, bool>> matrixPresent;
    // The exposure texture the game actually bound: its own geometry and the captured plane.
    // A capture that says a frame had an exposure texture but carries no plane for it cannot be
    // replayed exactly, so this is a missing plane, not a value to invent.
    unsigned exposureWidth = 0, exposureHeight = 0;
    std::vector<uint8_t> exposure;
    int invertX = 0, invertY = 0;
    unsigned outputBaseX = 0, outputBaseY = 0;
    // How the game created this feature. Recorded per frame because it is part of what the
    // replay has to reproduce: a different model, resolution, quality mode, create flag set,
    // Output.Subrect setting or render preset is a different NVIDIA reference.
    struct Creation
    {
        unsigned width = 0, height = 0, outWidth = 0, outHeight = 0;
        int quality = 0, flags = 0, outputSubrects = 0;
        unsigned preset = 0;
        bool recorded = false;
    } creation;
};

static bool read_file(const std::string& path, std::vector<uint8_t>& bytes, size_t expected)
{
    FILE* file = std::fopen(path.c_str(), "rb");
    if (file == nullptr)
        return false;
    bytes.resize(expected);
    const size_t got = std::fread(bytes.data(), 1, expected, file);
    const bool extra = std::fgetc(file) != EOF;
    std::fclose(file);
    return got == expected && !extra;
}

// Reads one frame's params.txt. Returns false when a parameter the replay needs was truncated,
// so a partial read never leaves a plausible-looking default in place.
static bool read_replay_params(FILE* file, uint32_t frame, ReplayFrame& out)
{
    char key[64];
    while (std::fscanf(file, "%63s", key) == 1)
    {
        const std::string name = key;
        int read = 0, expected = 0;
        if (name == "jitter")
            read = std::fscanf(file, "%f %f", &out.jitterX, &out.jitterY), expected = 2;
        else if (name == "mv_scale")
            read = std::fscanf(file, "%f %f", &out.mvScaleX, &out.mvScaleY), expected = 2;
        else if (name == "sharpness") read = std::fscanf(file, "%f", &out.sharpness), expected = 1;
        else if (name == "pre_exposure") read = std::fscanf(file, "%f", &out.preExposure), expected = 1;
        else if (name == "exposure_scale") read = std::fscanf(file, "%f", &out.exposureScale), expected = 1;
        else if (name == "frame_time") read = std::fscanf(file, "%f", &out.frameTime), expected = 1;
        else if (name == "reset") read = std::fscanf(file, "%d", &out.reset), expected = 1;
        else if (name == "invert") read = std::fscanf(file, "%d %d", &out.invertX, &out.invertY), expected = 2;
        else if (name == "has_exposure") read = std::fscanf(file, "%d", &out.hasExposure), expected = 1;
        else if (name == "render")
            read = std::fscanf(file, "%u %u", &out.renderWidth, &out.renderHeight), expected = 2;
        else if (name == "color_base")
            read = std::fscanf(file, "%u %u", &out.colorBaseX, &out.colorBaseY), expected = 2;
        else if (name == "depth_base")
            read = std::fscanf(file, "%u %u", &out.depthBaseX, &out.depthBaseY), expected = 2;
        else if (name == "mv_base") read = std::fscanf(file, "%u %u", &out.mvBaseX, &out.mvBaseY), expected = 2;
        else if (name == "output_base")
            read = std::fscanf(file, "%u %u", &out.outputBaseX, &out.outputBaseY), expected = 2;
        else if (name == "exposure_size")
            read = std::fscanf(file, "%u %u", &out.exposureWidth, &out.exposureHeight), expected = 2;
        else if (name == "create")
        {
            read = std::fscanf(file, "%u %u %u %u %d %d %d %u", &out.creation.width, &out.creation.height,
                               &out.creation.outWidth, &out.creation.outHeight, &out.creation.quality,
                               &out.creation.flags, &out.creation.outputSubrects, &out.creation.preset);
            expected = 8;
            if (read == expected)
                out.creation.recorded = true;
        }
        else
        {
            std::fscanf(file, "%*[^\n]");
            continue;
        }
        // Every value the line promised, not merely some of them: a half-read line would leave
        // the rest at its default, which is exactly the invented value this refuses.
        if (read != expected)
        {
            std::fprintf(stderr, "replay frame %u: the capture's '%s' line is truncated (%d of %d values)\n",
                         frame, name.c_str(), read, expected);
            return false;
        }
    }
    return true;
}

static bool load_replay_frame(const char* directory, uint32_t frame, size_t colorBytes, size_t depthBytes,
                              size_t motionBytes, ReplayFrame& out)
{
    char prefix[MAX_PATH];
    std::snprintf(prefix, sizeof(prefix), "%s\\frame-%06u-", directory, frame);
    const std::string base = prefix;
    FILE* file = std::fopen((base + "params.txt").c_str(), "r");
    if (file == nullptr)
    {
        std::fprintf(stderr, "replay frame %u: no params\n", frame);
        return false;
    }
    const bool params = read_replay_params(file, frame, out);
    std::fclose(file);
    if (!params)
        return false;
    if (!read_file(base + "color.rgba16f", out.color, colorBytes) ||
        !read_file(base + "depth.r32f", out.depth, depthBytes) ||
        !read_file(base + "motion.rg16f", out.motion, motionBytes))
    {
        std::fprintf(stderr, "replay frame %u: missing or mis-sized plane under %s\n", frame, prefix);
        return false;
    }
    // The exposure plane, in the geometry the capture recorded: the game may have passed a 1x1
    // scalar or a per-pixel buffer, and only its own size says which. Geometry missing under a
    // claimed exposure texture is refused, not filled in with the harness's 1.0.
    if (out.hasExposure != 0)
    {
        if (out.exposureWidth == 0 || out.exposureHeight == 0)
        {
            std::fprintf(stderr, "replay frame %u: the capture claims an exposure texture but records no "
                                 "geometry for it\n",
                         frame);
            return false;
        }
        const size_t bytes = static_cast<size_t>(out.exposureWidth) * out.exposureHeight * sizeof(float);
        if (!read_file(base + "exposure.r32f", out.exposure, bytes))
        {
            std::fprintf(stderr, "replay frame %u: the exposure plane (%ux%u) is missing or mis-sized: %s\n",
                         frame, out.exposureWidth, out.exposureHeight, (base + "exposure.r32f").c_str());
            return false;
        }
    }
    return true;
}

// Splits a comma-separated name list, as the capture writes it.
static std::vector<std::string> split_names(const std::string& joined)
{
    std::vector<std::string> names;
    size_t start = 0;
    while (start <= joined.size())
    {
        const size_t comma = joined.find(',', start);
        names.push_back(joined.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
        if (comma == std::string::npos)
            break;
        start = comma + 1;
    }
    return names;
}

static std::string join_names(const std::vector<std::string>& names)
{
    std::string joined;
    for (const std::string& name : names)
        joined += joined.empty() ? name : ", " + name;
    return joined;
}

// Reads one frame's guides.txt and its guide planes. A Ray Reconstruction replay with no
// guide descriptor is refused: without the game's own guides the denoiser would be handed a
// different scene than the game rendered, and the comparison against the game's own image
// would be meaningless while still producing a plausible picture.
static bool load_replay_guides(const char* directory, uint32_t frame, ReplayFrame& out)
{
    char prefix[MAX_PATH];
    std::snprintf(prefix, sizeof(prefix), "%s\\frame-%06u-", directory, frame);
    const std::string base = prefix;
    FILE* file = std::fopen((base + "guides.txt").c_str(), "r");
    if (file == nullptr)
    {
        std::fprintf(stderr, "replay frame %u: no guides descriptor (%sguides.txt); a Ray Reconstruction replay "
                             "requires the guides the game bound\n",
                     frame, prefix);
        return false;
    }
    bool declared = false;
    unsigned guides = 0, parsed = 0;
    char key[64];
    while (std::fscanf(file, "%63s", key) == 1)
    {
        const std::string name = key;
        if (name == "guides")
        {
            if (std::fscanf(file, "%u", &guides) != 1)
                break;
            declared = true;
            parsed = 0;
            out.guides.clear();
            out.guides.resize(guides);
            continue;
        }
        if (name == "guide")
        {
            unsigned index = 0, format = 0, width = 0, height = 0, texelBytes = 0, converted = 0;
            char sources[512], publish[512];
            if (!declared || std::fscanf(file, "%u %511s %511s %u %u %u %u %u", &index, sources, publish, &format,
                                        &width, &height, &texelBytes, &converted) != 8 ||
                index >= out.guides.size() || texelBytes == 0)
            {
                std::fprintf(stderr, "replay frame %u: malformed guide descriptor in %sguides.txt\n", frame, prefix);
                std::fclose(file);
                return false;
            }
            ++parsed;
            ReplayGuide& guide = out.guides[index];
            guide.sources = split_names(sources);
            guide.publish = split_names(publish);
            guide.format = static_cast<DXGI_FORMAT>(format);
            guide.width = width;
            guide.height = height;
            guide.texelBytes = texelBytes;
            guide.converted = converted != 0;
            char path[MAX_PATH];
            std::snprintf(path, sizeof(path), "%s\\frame-%06u-guide-%02u.bin", directory, frame, index);
            if (!read_file(path, guide.bytes, static_cast<size_t>(texelBytes) * width * height))
            {
                std::fprintf(stderr, "replay frame %u: guide %u (%s) is missing or mis-sized: %s\n", frame, index,
                             publish, path);
                std::fclose(file);
                return false;
            }
            continue;
        }
        if (name == "scalar")
        {
            char parameter[96];
            int value = 0;
            if (std::fscanf(file, "%95s %d", parameter, &value) != 2)
                break;
            out.scalars.emplace_back(parameter, value);
            continue;
        }
        if (name == "subrect")
        {
            char parameter[128];
            unsigned value = 0;
            if (std::fscanf(file, "%127s %u", parameter, &value) != 2)
                break;
            out.subrects.emplace_back(parameter, value);
            continue;
        }
        if (name == "matrix")
        {
            char parameter[128];
            int present = 0;
            if (std::fscanf(file, "%127s %d", parameter, &present) != 2)
                break;
            std::array<float, 16> values{};
            if (present != 0)
            {
                int read = 0;
                for (; read < 16; ++read)
                    if (std::fscanf(file, "%f", &values[static_cast<size_t>(read)]) != 1)
                        break;
                if (read != 16)
                    break;
            }
            // A matrix the caller did not register this frame is recorded as absent, so the
            // replay clears it rather than leaving the previous frame's camera in place.
            out.matrices.emplace_back(parameter, present != 0 ? values : std::array<float, 16>{});
            out.matrixPresent.emplace_back(parameter, present != 0);
            continue;
        }
        std::fscanf(file, "%*[^\n]");
    }
    std::fclose(file);
    if (!declared)
    {
        std::fprintf(stderr, "replay frame %u: %sguides.txt lists no guides\n", frame, prefix);
        return false;
    }
    for (size_t index = 0; index < out.guides.size(); ++index)
        if (out.guides[index].bytes.size() !=
            static_cast<size_t>(out.guides[index].texelBytes) * out.guides[index].width * out.guides[index].height)
        {
            std::fprintf(stderr, "replay frame %u: guide %zu has no recorded plane\n", frame, index);
            return false;
        }
    // A descriptor that lists fewer guides than it declares is refused rather than partly read:
    // the missing ones would otherwise be fed to the denoiser as nothing at all.
    if (parsed != guides)
    {
        std::fprintf(stderr, "replay frame %u: %sguides.txt declares %u guides but %u were read\n", frame, prefix,
                     guides, parsed);
        return false;
    }
    return true;
}

static float halton(uint32_t index, uint32_t base)
{
    float result = 0.0f, fraction = 1.0f;
    for (; index > 0; index /= base)
    {
        fraction /= static_cast<float>(base);
        result += fraction * static_cast<float>(index % base);
    }
    return result;
}

int main(int argc, char** argv)
{
    // The installer redirects output to a file. Keep the last stage visible even if HIP/Wine stalls or crashes.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    trace_stage("entered main");
    SetUnhandledExceptionFilter(unhandled_exception_filter);
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
    {
        SYSTEMTIME now{};
        GetSystemTime(&now);
        std::printf("harness start: %04u-%02u-%02u %02u:%02u:%02u UTC, pid %lu, args:",
                    now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute, now.wSecond, GetCurrentProcessId());
        for (int index = 1; index < argc; ++index)
            std::printf(" \"%s\"", argv[index]);
        std::printf("\n");
    }
    print_harness_environment();
    stage("startup");
    start_watchdog();
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: %s SHIM_DLL OUTPUT_RAW [FRAMES]\n", argv[0]);
        return 2;
    }
    const int frames = argc > 3 ? std::atoi(argv[3]) : 6;
    const char* replayDir = std::getenv("D4R_HARNESS_REPLAY_DIR");
    const uint32_t replayStart = std::getenv("D4R_HARNESS_REPLAY_START") != nullptr
        ? static_cast<uint32_t>(std::atoi(std::getenv("D4R_HARNESS_REPLAY_START"))) : 1;
    // A replay creates the feature the game created: same render and output dimensions, quality
    // mode, create flag set, Output.Subrect setting and render preset. These are read before any
    // texture is sized or any parameter allocated, so the reference the replay compares against
    // is the one the game asked for rather than the harness's own defaults. A capture without
    // that state is refused rather than replayed against guessed settings.
    ReplayFrame::Creation replayCreation;
    if (replayDir != nullptr)
    {
        ReplayFrame probe;
        char paramsPath[MAX_PATH];
        std::snprintf(paramsPath, sizeof(paramsPath), "%s\\frame-%06u-params.txt", replayDir, replayStart);
        FILE* paramsFile = std::fopen(paramsPath, "r");
        if (paramsFile == nullptr)
        {
            std::fprintf(stderr, "replay frame %u: no params at %s\n", replayStart, paramsPath);
            return 1;
        }
        const bool parsed = read_replay_params(paramsFile, replayStart, probe);
        std::fclose(paramsFile);
        if (!parsed)
            return 1;
        if (!probe.creation.recorded)
        {
            std::fprintf(stderr, "replay frame %u: the capture records no creation state (%s), so the feature "
                                 "would have to be recreated from guessed settings\n",
                         replayStart, paramsPath);
            return 1;
        }
        replayCreation = probe.creation;
    }
    // The capture's own dimensions win: its planes are exactly this size, so anything else would
    // upload a truncated or padded image rather than the game's.
    UINT inWidth = argc > 7 ? static_cast<UINT>(std::atoi(argv[4])) : 640;
    UINT inHeight = argc > 7 ? static_cast<UINT>(std::atoi(argv[5])) : 360;
    UINT outWidth = argc > 7 ? static_cast<UINT>(std::atoi(argv[6])) : 1280;
    UINT outHeight = argc > 7 ? static_cast<UINT>(std::atoi(argv[7])) : 720;
    if (replayDir != nullptr)
    {
        inWidth = replayCreation.width;
        inHeight = replayCreation.height;
        outWidth = replayCreation.outWidth;
        outHeight = replayCreation.outHeight;
        std::printf("replay feature: %ux%u -> %ux%u quality=%d flags=0x%x output_subrects=%d preset=%u\n",
                    inWidth, inHeight, outWidth, outHeight, replayCreation.quality, replayCreation.flags,
                    replayCreation.outputSubrects, replayCreation.preset);
    }
    const char* resourceWidthSetting = std::getenv("D4R_HARNESS_RESOURCE_WIDTH");
    UINT resourceWidth = resourceWidthSetting != nullptr
        ? static_cast<UINT>(std::atoi(resourceWidthSetting)) : inWidth;
    if (resourceWidth < inWidth || resourceWidth > inWidth + 256)
    {
        std::fprintf(stderr, "Resource width must be between active width and active width + 256\n");
        return 2;
    }
    const bool motionScene = std::getenv("D4R_HARNESS_MOTION_SCENE") != nullptr;
    const bool jitterScene = std::getenv("D4R_HARNESS_JITTER_SCENE") != nullptr;
    if (motionScene && jitterScene)
    {
        std::fprintf(stderr, "Choose one synthetic temporal scene at a time\n");
        return 2;
    }
    const bool qualityScene = std::getenv("D4R_HARNESS_QUALITY_SCENE") != nullptr;
    const bool poleScene = std::getenv("D4R_HARNESS_POLE_SCENE") != nullptr;
    const bool disoccScene = std::getenv("D4R_HARNESS_DISOCCLUSION") != nullptr &&
                             std::atoi(std::getenv("D4R_HARNESS_DISOCCLUSION")) != 0;
    const bool stressEdge = std::getenv("D4R_HARNESS_STRESS_EDGE") != nullptr &&
                            std::atoi(std::getenv("D4R_HARNESS_STRESS_EDGE")) != 0;
    const bool rrGtRequested = std::getenv("D4R_HARNESS_RR_GT") != nullptr &&
                               std::atoi(std::getenv("D4R_HARNESS_RR_GT")) != 0;
    const bool exposureRGBA32 = std::getenv("D4R_HARNESS_EXPOSURE_RGBA32") != nullptr;
    const bool rgba8 = std::getenv("D4R_HARNESS_RGBA8") != nullptr;
    // D4R_HARNESS_OUTPUT_RGB10A2=1: an R10G10B10A2_UNORM output texture (inputs unchanged), as some games pass
    // D4R_HARNESS_OUTPUT_R11G11B10=1: an R11G11B10_FLOAT output texture instead (the other packed HDR format games pass)
    // D4R_HARNESS_OUTPUT_RGB9E5=1: an R9G9B9E5_SHAREDEXP output texture (Resident Evil Requiem's RR output, issue 65)
    // D4R_HARNESS_OUTPUT_DXGI=<DXGI_FORMAT number>: any other output texture, inputs unchanged. D4R_HARNESS_OUTPUT_NO_UAV=1
    // drops its unordered access and leaves it in COPY_DEST (run with D4R_SHIM_OUTPUT_STATE=0x400); both take K's copy path.
    const bool rgb9 = std::getenv("D4R_HARNESS_OUTPUT_RGB9E5") != nullptr;
    const bool rgb11 = !rgb9 && std::getenv("D4R_HARNESS_OUTPUT_R11G11B10") != nullptr;
    const bool rgb10 = !rgb9 && !rgb11 && std::getenv("D4R_HARNESS_OUTPUT_RGB10A2") != nullptr;
    const DXGI_FORMAT otherOutput = std::getenv("D4R_HARNESS_OUTPUT_DXGI") != nullptr
        ? static_cast<DXGI_FORMAT>(std::atoi(std::getenv("D4R_HARNESS_OUTPUT_DXGI"))) : DXGI_FORMAT_UNKNOWN;
    const DXGI_FORMAT packedOutput = otherOutput != DXGI_FORMAT_UNKNOWN ? otherOutput
        : rgb9 ? DXGI_FORMAT_R9G9B9E5_SHAREDEXP : rgb11 ? DXGI_FORMAT_R11G11B10_FLOAT : DXGI_FORMAT_R10G10B10A2_UNORM;
    const UINT packedTexel = otherOutput == DXGI_FORMAT_R32G32B32A32_FLOAT ? 16
        : otherOutput == DXGI_FORMAT_R16G16B16A16_FLOAT ? 8 : 4;
    const bool outputNoUav = std::getenv("D4R_HARNESS_OUTPUT_NO_UAV") != nullptr;
    const D3D12_RESOURCE_FLAGS outputFlags = outputNoUav ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    const D3D12_RESOURCE_STATES outputState = outputNoUav ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    if ((rgb9 || rgb10 || rgb11 || otherOutput != DXGI_FORMAT_UNKNOWN) && (rgba8 || std::getenv("D4R_HARNESS_QUALITY_SCENE") != nullptr))
    {
        std::fprintf(stderr, "packed (RGB10A2 / R11G11B10) output cannot be combined with RGBA8 or the quality scene\n");
        return 2;
    }
    const bool packed = rgb9 || rgb10 || rgb11 || otherOutput != DXGI_FORMAT_UNKNOWN;
    if (rgba8 && (qualityScene || replayDir != nullptr))
    {
        std::fprintf(stderr, "RGBA8 format probe supports static, motion and jitter scenes\n");
        return 2;
    }
    // D4R_HARNESS_PAN=N: vulkan_dlss_harness.cpp's panning scene (the same pattern, N output pixels per frame, and
    // render-resolution motion), so references made with that harness (NGX on the native Vulkan frontend) check
    // this harness's D3D12 output
    const int vulkanPan = std::getenv("D4R_HARNESS_PAN") != nullptr ? std::atoi(std::getenv("D4R_HARNESS_PAN")) : 0;
    const bool temporal = std::getenv("D4R_HARNESS_TEMPORAL") != nullptr || motionScene || jitterScene || qualityScene ||
                          disoccScene || rrGtRequested || replayDir != nullptr || vulkanPan != 0;
    const bool forceReset = std::getenv("D4R_HARNESS_FORCE_RESET") != nullptr;
    const bool saveFrames = std::getenv("D4R_HARNESS_SAVE_FRAMES") != nullptr;
    const char* waitSetting = std::getenv("D4R_HARNESS_FRAME_WAIT_MS");
    const int requestedWait = waitSetting != nullptr ? std::atoi(waitSetting) : 200;
    const DWORD frameWaitMs = requestedWait >= 0 && requestedWait <= 10000 ? requestedWait : 200;
    trace_stage(temporal ? "temporal history enabled" : "reset each frame");

    HMODULE shim = nullptr;
    if (std::getenv("D4R_HARNESS_LOAD_NGX_EARLY") != nullptr)
    {
        trace_stage("loading NGX DLL before D3D12 setup");
        shim = LoadLibraryA(argv[1]);
        trace_stage(shim != nullptr ? "early NGX DLL load succeeded" : "early NGX DLL load failed");
        if (shim == nullptr)
            return 1;
    }

    HMODULE d3d12 = LoadLibraryA("d3d12.dll");
    HMODULE dxgi = LoadLibraryA("dxgi.dll");
    auto createDevice = reinterpret_cast<HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**)>(
        reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")));
    using CreateFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
    const auto createFactory = reinterpret_cast<CreateFactoryFn>(
        reinterpret_cast<void*>(dxgi != nullptr ? GetProcAddress(dxgi, "CreateDXGIFactory1") : nullptr));
    IDXGIAdapter1* selectedAdapter = nullptr;
    if (const char* vendorEnv = std::getenv("D4R_HARNESS_VENDOR"); vendorEnv != nullptr && *vendorEnv != '\0' && createFactory != nullptr)
    {
        UINT targetVendor = 0;
        if (_stricmp(vendorEnv, "nvidia") == 0 || _stricmp(vendorEnv, "nv") == 0) targetVendor = 0x10DE;
        else if (_stricmp(vendorEnv, "amd") == 0) targetVendor = 0x1002;
        else if (_stricmp(vendorEnv, "intel") == 0) targetVendor = 0x8086;
        IDXGIFactory1* enumFactory = nullptr;
        if (targetVendor != 0 && SUCCEEDED(createFactory(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&enumFactory))))
        {
            IDXGIAdapter1* candidate = nullptr;
            for (UINT idx = 0; enumFactory->EnumAdapters1(idx, &candidate) != DXGI_ERROR_NOT_FOUND; ++idx)
            {
                DXGI_ADAPTER_DESC1 desc{};
                if (SUCCEEDED(candidate->GetDesc1(&desc)) && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 &&
                    desc.VendorId == targetVendor)
                {
                    selectedAdapter = candidate;
                    break;
                }
                candidate->Release();
            }
            enumFactory->Release();
        }
        if (targetVendor != 0 && selectedAdapter == nullptr)
        {
            std::fprintf(stderr, "No hardware DXGI adapter found for D4R_HARNESS_VENDOR=%s (0x%04x)\n", vendorEnv, targetVendor);
            return 1;
        }
    }
    if (createDevice == nullptr ||
        !check(createDevice(selectedAdapter, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device)),
               "D3D12CreateDevice"))
    {
        if (selectedAdapter != nullptr) selectedAdapter->Release();
        return 1;
    }
    if (selectedAdapter != nullptr)
    {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(selectedAdapter->GetDesc1(&desc)))
            std::printf("D3D12 adapter: %ls (vendor=0x%04x device=0x%04x vram=%llu MiB)\n",
                        desc.Description, desc.VendorId, desc.DeviceId,
                        static_cast<unsigned long long>(desc.DedicatedVideoMemory / (1024ULL * 1024ULL)));
        selectedAdapter->Release();
    }
    else if (createFactory != nullptr)
    {
        IDXGIFactory4* infoFactory = nullptr;
        IDXGIAdapter1* activeAdapter = nullptr;
        LUID luid{};
        g_device->GetAdapterLuid(&luid);
        if (SUCCEEDED(createFactory(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&infoFactory))))
        {
            if (SUCCEEDED(infoFactory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter1), reinterpret_cast<void**>(&activeAdapter))))
            {
                DXGI_ADAPTER_DESC1 desc{};
                if (SUCCEEDED(activeAdapter->GetDesc1(&desc)))
                    std::printf("D3D12 adapter: %ls (vendor=0x%04x device=0x%04x vram=%llu MiB)\n",
                                desc.Description, desc.VendorId, desc.DeviceId,
                                static_cast<unsigned long long>(desc.DedicatedVideoMemory / (1024ULL * 1024ULL)));
                activeAdapter->Release();
            }
            infoFactory->Release();
        }
    }
    D3D12_COMMAND_QUEUE_DESC queueDesc = {};
    // D4R_HARNESS_QUEUE=compute: evaluate on a compute queue and list, as Unreal Engine's async compute does
    char queueType[16] = {};
    GetEnvironmentVariableA("D4R_HARNESS_QUEUE", queueType, sizeof(queueType));
    queueDesc.Type = std::strcmp(queueType, "compute") == 0 ? D3D12_COMMAND_LIST_TYPE_COMPUTE : D3D12_COMMAND_LIST_TYPE_DIRECT;
    check(g_device->CreateCommandQueue(&queueDesc, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(&g_queue)),
          "CreateCommandQueue");
    check(g_device->CreateCommandAllocator(queueDesc.Type, __uuidof(ID3D12CommandAllocator),
                                           reinterpret_cast<void**>(&g_allocator)),
          "CreateCommandAllocator");
    check(g_device->CreateCommandList(0, queueDesc.Type, g_allocator, nullptr,
                                      __uuidof(ID3D12GraphicsCommandList), reinterpret_cast<void**>(&g_list)),
          "CreateCommandList");
    check(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), reinterpret_cast<void**>(&g_fence)),
          "CreateFence");
    g_event = CreateEventA(nullptr, FALSE, FALSE, nullptr);
    std::printf("D3D12 device ready\n");
    trace_stage("D3D12 device ready");
    stage("D3D12 device ready");

    // Synthetic inputs, identical to ngx_cuda_probe.cpp.
    std::vector<uint16_t> color(static_cast<size_t>(resourceWidth) * inHeight * 4);
    constexpr uint16_t dark = 0x2a66u, mid = 0x3400u, bright = 0x3a66u, white = 0x3c00u;
    for (UINT y = 0; y < inHeight; ++y)
        for (UINT x = 0; x < inWidth; ++x)
        {
            const size_t pixel = static_cast<size_t>(y) * resourceWidth + x;
            const bool fence = (x % 24u == 0u) || (y % 24u == 0u);
            const bool checker = (((x / 4u) + (y / 4u)) & 1u) != 0;
            color[pixel * 4 + 0] = fence ? white : (checker ? mid : dark);
            color[pixel * 4 + 1] = ((x + y) % 32u < 2u) ? bright : (checker ? dark : mid);
            color[pixel * 4 + 2] = (((x / 8u) ^ (y / 8u)) & 1u) ? bright : dark;
            color[pixel * 4 + 3] = white;
        }
    for (UINT y = 0; y < inHeight; ++y)
        for (UINT x = inWidth; x < resourceWidth; ++x)
        {
            const size_t pixel = (static_cast<size_t>(y) * resourceWidth + x) * 4;
            color[pixel] = white;
            color[pixel + 1] = color[pixel + 2] = 0;
            color[pixel + 3] = white;
        }
    const std::vector<uint16_t> backgroundColor = color;
    std::vector<float> depth(static_cast<size_t>(resourceWidth) * inHeight, 0.5f);
    for (UINT y = 0; y < inHeight; ++y)
        for (UINT x = inWidth; x < resourceWidth; ++x)
            depth[static_cast<size_t>(y) * resourceWidth + x] = 0.0f;
    // D4R_HARNESS_MV_HIRES=1 gives DLSS display-resolution motion vectors,
    // what it expects without the MVLowRes create flag (as games pass them).
    const bool motionHighRes = std::getenv("D4R_HARNESS_MV_HIRES") != nullptr;
    const UINT motionWidth = motionHighRes ? outWidth : resourceWidth, motionHeight = motionHighRes ? outHeight : inHeight;
    std::vector<uint16_t> motion(static_cast<size_t>(motionWidth) * motionHeight * 2, 0);
    const float exposureValue = 1.0f;
    const std::array<float, 4> exposureRGBA = {exposureValue, 0.25f, 0.5f, 0.75f};
    // D4R_HARNESS_EXPOSURE_VALUES=v1,v2,...: exposure texture values, one per frame.
    std::vector<float> exposureSchedule;
    if (const char* values = std::getenv("D4R_HARNESS_EXPOSURE_VALUES"))
        for (const char* cursor = values;;)
        {
            char* end = nullptr;
            exposureSchedule.push_back(std::strtof(cursor, &end));
            if (*end != ',')
                break;
            cursor = end + 1;
        }
    std::vector<uint16_t> outputInit(static_cast<size_t>(outWidth) * outHeight * 4, 0);
    std::vector<uint8_t> color8;
    std::vector<uint8_t> outputInit8;
    if (rgba8)
    {
        color8.resize(color.size());
        for (size_t index = 0; index < color.size(); ++index)
            color8[index] = static_cast<uint8_t>(std::lround(
                std::clamp(static_cast<float>(std::bit_cast<_Float16>(color[index])), 0.0f, 1.0f) * 255.0f));
        if (std::getenv("D4R_HARNESS_RGBA8_RAMP") != nullptr)
            for (size_t i = 0; i < color8.size(); ++i) color8[i] = static_cast<uint8_t>(i);
        outputInit8.resize(static_cast<size_t>(outWidth) * outHeight * 4);
    }

    const auto srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const char* featureSetting = std::getenv("D4R_HARNESS_FEATURE_ID");
    const unsigned int featureId = featureSetting ? static_cast<unsigned int>(std::strtoul(featureSetting, nullptr, 0)) : 1;
    const bool reconstruction = featureId == 13;
    // The four G-buffer planes a game registers, one per parameter. D4R_HARNESS_GUIDE_FORMATS
    // picks the format each is passed in, one token per plane in registration order
    // (GBuffer.Normals, GBuffer.Roughness, GBuffer.DiffuseAlbedo, GBuffer.SpecularAlbedo),
    // so a single run can cover the paths the shim treats differently. The default keeps
    // the formats games actually pass for these planes.
    const char* guideFormatSetting = std::getenv("D4R_HARNESS_GUIDE_FORMATS");
    static const char* const kDefaultGuideFormats[] = {"rgba16f", "rgba16f", "rgba8unorm", "rgba8unorm"};
    std::vector<std::string> guideTokens;
    if (guideFormatSetting != nullptr && guideFormatSetting[0] != '\0')
    {
        std::string rest = guideFormatSetting;
        while (!rest.empty())
        {
            const size_t comma = rest.find(',');
            guideTokens.push_back(comma == std::string::npos ? rest : rest.substr(0, comma));
            rest = comma == std::string::npos ? std::string() : rest.substr(comma + 1);
        }
    }
    std::array<GuideFormat, 4> guideSpecs{};
    std::array<std::string, 4> guideNames{};
    for (size_t input = 0; input < guideSpecs.size(); ++input)
    {
        guideNames[input] = input < guideTokens.size() ? guideTokens[input] : kDefaultGuideFormats[input];
        if (!guide_format(guideNames[input].c_str(), guideSpecs[input]))
        {
            std::fprintf(stderr, "Unknown guide format '%s' for guide %zu of 4\n",
                         guideNames[input].c_str(), input);
            return 2;
        }
    }
    // D4R_HARNESS_RR_GUIDE_PHASE=1 rewrites the guides with the next pattern phase on every
    // frame, so a stale or one-frame-late guide upload shows up as an output whose guides
    // belong to a different frame.
    const bool guidePhase = std::getenv("D4R_HARNESS_RR_GUIDE_PHASE") != nullptr;
    std::array<std::vector<uint8_t>, 4> guideData{};
    std::array<ID3D12Resource*, 4> guides{};
    // A replay feeds the denoiser the guides the game itself bound, so no synthetic plane is
    // created here: a pattern-filled guide would stand in for a scene the game never rendered.
    if (reconstruction && replayDir == nullptr)
    {
        for (size_t input = 0; input < guides.size(); ++input)
        {
            guides[input] = create_texture(resourceWidth, inHeight, guideSpecs[input].format,
                                           D3D12_RESOURCE_FLAG_NONE);
            if (!guides[input]) return 1;
        }
        fill_guide_planes(guides, guideSpecs, guideData, resourceWidth, inHeight, 0, true, srv);
        std::printf("Ray Reconstruction guides: %s%s\n", join_guide_formats(guideNames).c_str(),
                    guidePhase ? " (rewritten every frame)" : "");
    }
    const bool alphaScenario = reconstruction && std::getenv("D4R_HARNESS_RR_ALPHA") != nullptr;
    const UINT alphaBaseX = 4, alphaBaseY = 2;
    const UINT alphaWidth = outWidth + 8, alphaHeight = outHeight + 4;
    ID3D12Resource* alphaInput = nullptr;
    ID3D12Resource* alphaOutput = nullptr;
    DXGI_FORMAT alphaFormat = DXGI_FORMAT_R32_FLOAT;
    if (const char* format = std::getenv("D4R_HARNESS_RR_ALPHA_FORMAT"))
    {
        if (std::strcmp(format, "r16f") == 0) alphaFormat = DXGI_FORMAT_R16_FLOAT;
        else if (std::strcmp(format, "r8unorm") == 0) alphaFormat = DXGI_FORMAT_R8_UNORM;
        else if (std::strcmp(format, "r16unorm") == 0) alphaFormat = DXGI_FORMAT_R16_UNORM;
        else if (std::strcmp(format, "r32f") != 0)
        {
            std::fprintf(stderr, "Unknown RR alpha output format: %s\n", format);
            return 1;
        }
    }
    const bool alphaUnorm = alphaFormat == DXGI_FORMAT_R8_UNORM || alphaFormat == DXGI_FORMAT_R16_UNORM;
    const float alphaSentinel = alphaUnorm ? 0.0f : -2.0f;
    if (alphaScenario)
    {
        // A varying coverage guide and a padded destination expose dropped alpha writes and
        // copies that overwrite pixels outside the caller's nonzero output subrect.
        std::vector<float> coverage(static_cast<size_t>(resourceWidth) * inHeight);
        for (UINT y = 0; y < inHeight; ++y)
            for (UINT x = 0; x < resourceWidth; ++x)
                coverage[static_cast<size_t>(y) * resourceWidth + x] =
                    0.25f + 0.5f * static_cast<float>(x) / std::max(1u, resourceWidth - 1);
        alphaInput = create_texture(resourceWidth, inHeight, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE);
        alphaOutput = create_texture(alphaWidth, alphaHeight, alphaFormat,
                                     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (!alphaInput || !alphaOutput) return 1;
        upload(alphaInput, coverage.data(), resourceWidth * sizeof(float), srv);
        const UINT texel = alpha_texel_bytes(alphaFormat);
        std::vector<uint8_t> sentinel(static_cast<size_t>(alphaWidth) * alphaHeight * texel, 0);
        if (!alphaUnorm)
            for (size_t pixel = 0; pixel < static_cast<size_t>(alphaWidth) * alphaHeight; ++pixel)
            {
                if (texel == 4)
                    std::memcpy(sentinel.data() + pixel * texel, &alphaSentinel, sizeof(alphaSentinel));
                else
                {
                    const uint16_t packed = std::bit_cast<uint16_t>(static_cast<_Float16>(alphaSentinel));
                    std::memcpy(sentinel.data() + pixel * texel, &packed, sizeof(packed));
                }
            }
        upload(alphaOutput, sentinel.data(), alphaWidth * texel, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    // D4R_HARNESS_RR_EXTRA=hit,mask: the two optional denoiser inputs RE Requiem passes, in its formats: the specular
    // hit distance (R32_FLOAT) and the disocclusion mask (R16_FLOAT), each a pattern that varies over the frame so a
    // capture shows where the denoiser reads them.
    ID3D12Resource* hitDistance = nullptr;
    ID3D12Resource* disocclusionMask = nullptr;
    ID3D12Resource* colorBeforeParticles = nullptr;
    ID3D12Resource* subsurfaceGuide = nullptr;
    bool rrGtHitDistance = false;
    if (reconstruction && rrGtRequested && replayDir == nullptr)
    {
        hitDistance = create_texture(resourceWidth, inHeight, DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_FLAG_NONE);
        if (!hitDistance) return 1;
        std::vector<uint16_t> initHit(static_cast<size_t>(resourceWidth) * inHeight, d4r_rr_scene::to_half(100.0f));
        upload(hitDistance, initHit.data(), resourceWidth * sizeof(uint16_t), srv);
        rrGtHitDistance = true;
    }
    if (const char* extra = reconstruction ? std::getenv("D4R_HARNESS_RR_EXTRA") : nullptr)
    {
        if (std::strstr(extra, "hit") != nullptr)
        {
            std::vector<float> distance(static_cast<size_t>(resourceWidth) * inHeight);
            for (UINT y = 0; y < inHeight; ++y)
                for (UINT x = 0; x < resourceWidth; ++x)
                    distance[static_cast<size_t>(y) * resourceWidth + x] =
                        0.5f + 20.0f * static_cast<float>((x / 16 + y / 16) % 7) / 6.0f + 0.01f * static_cast<float>(x % 16);
            hitDistance = create_texture(resourceWidth, inHeight, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE);
            if (!hitDistance) return 1;
            upload(hitDistance, distance.data(), resourceWidth * sizeof(float), srv);
        }
        if (std::strstr(extra, "mask") != nullptr)
        {
            std::vector<uint16_t> mask(static_cast<size_t>(resourceWidth) * inHeight);
            for (UINT y = 0; y < inHeight; ++y)
                for (UINT x = 0; x < resourceWidth; ++x)
                    mask[static_cast<size_t>(y) * resourceWidth + x] = std::bit_cast<uint16_t>(static_cast<_Float16>(
                        ((x / 24 + y / 24) % 5 == 0) ? 1.0f : ((x / 24 + y / 24) % 5 == 1 ? 0.5f : 0.0f)));
            disocclusionMask = create_texture(resourceWidth, inHeight, DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_FLAG_NONE);
            if (!disocclusionMask) return 1;
            upload(disocclusionMask, mask.data(), resourceWidth * sizeof(uint16_t), srv);
        }
        // "particles" / "sss": Cyberpunk 2077's DLSSD.ColorBeforeParticles (RGBA16F) and
        // DLSSD.ScreenSpaceSubsurfaceScatteringGuide (R16F)
        if (std::strstr(extra, "particles") != nullptr)
        {
            std::vector<uint16_t> before(static_cast<size_t>(resourceWidth) * inHeight * 4);
            for (UINT y = 0; y < inHeight; ++y)
                for (UINT x = 0; x < resourceWidth; ++x)
                    for (UINT c = 0; c < 4; ++c)
                        before[(static_cast<size_t>(y) * resourceWidth + x) * 4 + c] = std::bit_cast<uint16_t>(static_cast<_Float16>(
                            c == 3 ? 1.0f : 0.05f + 0.6f * static_cast<float>((x / 20 + 2 * (y / 20) + c) % 5) / 4.0f));
            colorBeforeParticles = create_texture(resourceWidth, inHeight, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE);
            if (!colorBeforeParticles) return 1;
            upload(colorBeforeParticles, before.data(), resourceWidth * 4 * sizeof(uint16_t), srv);
        }
        if (std::strstr(extra, "sss") != nullptr)
        {
            std::vector<uint16_t> guide(static_cast<size_t>(resourceWidth) * inHeight);
            for (UINT y = 0; y < inHeight; ++y)
                for (UINT x = 0; x < resourceWidth; ++x)
                    guide[static_cast<size_t>(y) * resourceWidth + x] = std::bit_cast<uint16_t>(static_cast<_Float16>(
                        ((x / 28 + y / 28) % 3 == 0) ? 0.75f : 0.0f));
            subsurfaceGuide = create_texture(resourceWidth, inHeight, DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_FLAG_NONE);
            if (!subsurfaceGuide) return 1;
            upload(subsurfaceGuide, guide.data(), resourceWidth * sizeof(uint16_t), srv);
        }
        std::printf("Ray Reconstruction extra inputs:%s%s\n", hitDistance ? " DLSSD.SpecularHitDistance" : "",
                    disocclusionMask ? " DLSS.DisocclusionMask" : "");
    }
    // D4R_HARNESS_COLOR_F32=1 / _COLOR_RGB10A2=1 / _COLOR_BGRA8=1: the same colour in that format (the UNORM ones
    // clamp to [0, 1]). D4R_HARNESS_MV_F32=1: motion in R32G32_FLOAT.
    const bool colorF32 = std::getenv("D4R_HARNESS_COLOR_F32") != nullptr;
    const bool colorRgb10 = std::getenv("D4R_HARNESS_COLOR_RGB10A2") != nullptr;
    const bool colorBgra8 = std::getenv("D4R_HARNESS_COLOR_BGRA8") != nullptr;
    const bool colorOther = colorF32 || colorRgb10 || colorBgra8;
    ID3D12Resource* colorTexture = create_texture(resourceWidth, inHeight,
        colorF32 ? DXGI_FORMAT_R32G32B32A32_FLOAT : colorRgb10 ? DXGI_FORMAT_R10G10B10A2_UNORM : colorBgra8 ? DXGI_FORMAT_B8G8R8A8_UNORM :
        rgba8 ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE);
    std::vector<uint32_t> colorConverted;
    const auto converted_color = [&]() -> const void* {
        const size_t pixels = static_cast<size_t>(resourceWidth) * inHeight;
        colorConverted.resize(pixels * (colorF32 ? 4 : 1));
        const auto half = [&](size_t pixel, int channel) { return static_cast<float>(std::bit_cast<_Float16>(color[pixel * 4 + channel])); };
        const auto code = [&](size_t pixel, int channel, float top) {
            return static_cast<uint32_t>(std::lround(std::clamp(half(pixel, channel), 0.0f, 1.0f) * top)); };
        for (size_t pixel = 0; pixel < pixels; ++pixel)
        {
            if (colorF32)
                for (int channel = 0; channel < 4; ++channel)
                    colorConverted[pixel * 4 + channel] = std::bit_cast<uint32_t>(half(pixel, channel));
            else if (colorRgb10)
                colorConverted[pixel] = code(pixel, 0, 1023.0f) | code(pixel, 1, 1023.0f) << 10 | code(pixel, 2, 1023.0f) << 20 | code(pixel, 3, 3.0f) << 30;
            else
                colorConverted[pixel] = code(pixel, 2, 255.0f) | code(pixel, 1, 255.0f) << 8 | code(pixel, 0, 255.0f) << 16 | code(pixel, 3, 255.0f) << 24;
        }
        return colorConverted.data();
    };
    const UINT colorRowBytes = resourceWidth * (colorF32 ? 16 : colorOther || rgba8 ? 4 : 8);
    ID3D12Resource* depthTexture = create_texture(resourceWidth, inHeight, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE);
    // D4R_HARNESS_MV_RGBA16=1: motion vectors in an R16G16B16A16_TYPELESS texture (as some games pass them), the
    // unused components filled with junk that must not reach DLSS.
    const bool mvRgba16 = std::getenv("D4R_HARNESS_MV_RGBA16") != nullptr && std::atoi(std::getenv("D4R_HARNESS_MV_RGBA16")) != 0;
    const bool mvF32 = std::getenv("D4R_HARNESS_MV_F32") != nullptr;
    ID3D12Resource* motionTexture = create_texture(motionWidth, motionHeight,
        mvF32 ? DXGI_FORMAT_R32G32_FLOAT : mvRgba16 ? DXGI_FORMAT_R16G16B16A16_TYPELESS : DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE);
    std::vector<uint16_t> motionWide;
    std::vector<float> motionF32;
    auto motion_rows = [&](const uint16_t* rg) -> const void* {
        if (mvF32)
        {
            motionF32.resize(static_cast<size_t>(motionWidth) * motionHeight * 2);
            for (size_t i = 0; i < motionF32.size(); ++i)
                motionF32[i] = static_cast<float>(std::bit_cast<_Float16>(rg[i]));
            return motionF32.data();
        }
        if (!mvRgba16)
            return rg;
        const size_t pixels = static_cast<size_t>(motionWidth) * motionHeight;
        motionWide.resize(pixels * 4);
        for (size_t pixel = 0; pixel < pixels; ++pixel)
        {
            motionWide[pixel * 4 + 0] = rg[pixel * 2 + 0];
            motionWide[pixel * 4 + 1] = rg[pixel * 2 + 1];
            motionWide[pixel * 4 + 2] = 0x5640; // 100.0
            motionWide[pixel * 4 + 3] = 0xd640; // -100.0
        }
        return motionWide.data();
    };
    const UINT motionRowBytes = motionWidth * (mvF32 || mvRgba16 ? 8 : 4);
    ID3D12Resource* exposureTexture = create_texture(1, 1,
        exposureRGBA32 ? DXGI_FORMAT_R32G32B32A32_FLOAT : DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE);
    ID3D12Resource* outputTexture = create_texture(outWidth, outHeight,
                                                   rgba8 ? DXGI_FORMAT_R8G8B8A8_UNORM
                                                   : packed ? packedOutput
                                                           : DXGI_FORMAT_R16G16B16A16_FLOAT,
                                                   outputFlags);
    // Moving/jittered RGBA8 fixtures quantize the same canonical half input as the initial upload.
    // Never upload the half byte layout into an RGBA8 resource: that would make a format test silently
    // exercise different content instead of checking the conversion/packing route used by the game.
    const auto update_color = [&] {
        if (rgba8)
            for (size_t i = 0; i < color.size(); ++i)
                color8[i] = static_cast<uint8_t>(std::lround(std::clamp(
                    static_cast<float>(std::bit_cast<_Float16>(color[i])), 0.0f, 1.0f) * 255.0f));
        update_texture(colorTexture, colorOther ? converted_color() : rgba8 ? static_cast<const void*>(color8.data())
                                          : static_cast<const void*>(color.data()), colorRowBytes, srv);
    };
    upload(colorTexture, colorOther ? converted_color() : rgba8 ? static_cast<const void*>(color8.data()) : static_cast<const void*>(color.data()),
           colorRowBytes, srv);
    upload(depthTexture, depth.data(), resourceWidth * 4, srv);
    upload(motionTexture, motion_rows(motion.data()), motionRowBytes, srv);
    upload(exposureTexture, exposureRGBA32 ? static_cast<const void*>(exposureRGBA.data())
                                          : static_cast<const void*>(&exposureValue),
           exposureRGBA32 ? 16 : 4, srv);
    // D4R_HARNESS_EXPOSURE_ROTATE=N: N equal exposure textures, another one each frame, as games with transient textures do
    std::vector<ID3D12Resource*> exposureRing;
    if (const char* count = std::getenv("D4R_HARNESS_EXPOSURE_ROTATE"))
        for (int index = 0; index < std::atoi(count); ++index)
        {
            exposureRing.push_back(create_texture(1, 1, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE));
            if (exposureRing.back() == nullptr)
                return 1;
            upload(exposureRing.back(), &exposureValue, 4, srv);
        }
    const std::vector<uint8_t> outputInit10(packed ? static_cast<size_t>(outWidth) * outHeight * packedTexel : 0);
    upload(outputTexture, rgba8 ? static_cast<const void*>(outputInit8.data())
                          : packed ? static_cast<const void*>(outputInit10.data()) : static_cast<const void*>(outputInit.data()),
           outWidth * (rgba8 ? 4 : packed ? packedTexel : 8), outputState);
    std::printf("synthetic inputs uploaded\n");
    trace_stage("synthetic inputs uploaded");

    if (shim == nullptr)
    {
        trace_stage("loading NGX DLL");
        shim = LoadLibraryA(argv[1]);
        trace_stage(shim != nullptr ? "NGX DLL loaded" : "NGX DLL load failed");
    }
    if (shim == nullptr)
    {
        std::printf("LoadLibraryA(%s) failed: %lu\n", argv[1], GetLastError());
        return 1;
    }
    auto init = reinterpret_cast<PFN_Init_Ext>(reinterpret_cast<void*>(GetProcAddress(shim, "NVSDK_NGX_D3D12_Init_Ext")));
    auto initLegacy = reinterpret_cast<PFN_Init>(reinterpret_cast<void*>(GetProcAddress(shim, "NVSDK_NGX_D3D12_Init")));
    auto initProjectId = reinterpret_cast<PFN_Init_ProjectID>(reinterpret_cast<void*>(GetProcAddress(shim, "NVSDK_NGX_D3D12_Init_ProjectID")));
    auto capability = reinterpret_cast<PFN_Parameters>(reinterpret_cast<void*>(GetProcAddress(shim, "NVSDK_NGX_D3D12_GetCapabilityParameters")));
    auto allocate = reinterpret_cast<PFN_Parameters>(reinterpret_cast<void*>(GetProcAddress(shim, "NVSDK_NGX_D3D12_AllocateParameters")));
    auto destroyParameters = reinterpret_cast<PFN_DestroyParameters>(reinterpret_cast<void*>(GetProcAddress(shim, "NVSDK_NGX_D3D12_DestroyParameters")));
    auto getScratchBufferSize = reinterpret_cast<PFN_GetScratchBufferSize>(reinterpret_cast<void*>(GetProcAddress(shim, "NVSDK_NGX_D3D12_GetScratchBufferSize")));
    auto createFeature = reinterpret_cast<PFN_CreateFeature>(reinterpret_cast<void*>(GetProcAddress(shim, "NVSDK_NGX_D3D12_CreateFeature")));
    auto evaluate = reinterpret_cast<PFN_Evaluate>(reinterpret_cast<void*>(GetProcAddress(shim, "NVSDK_NGX_D3D12_EvaluateFeature")));
    auto release = reinterpret_cast<PFN_Release>(reinterpret_cast<void*>(GetProcAddress(shim, "NVSDK_NGX_D3D12_ReleaseFeature")));
    auto shutdown = reinterpret_cast<PFN_Shutdown>(reinterpret_cast<void*>(GetProcAddress(shim, "NVSDK_NGX_D3D12_Shutdown")));
    auto shutdown1 = reinterpret_cast<PFN_Shutdown1>(reinterpret_cast<void*>(GetProcAddress(shim, "NVSDK_NGX_D3D12_Shutdown1")));
    if ((init == nullptr && initLegacy == nullptr && initProjectId == nullptr) || capability == nullptr || allocate == nullptr ||
        createFeature == nullptr || evaluate == nullptr || release == nullptr)
    {
        std::fprintf(stderr, "Missing required NVSDK_NGX_D3D12 exports in %s\n", argv[1]);
        return 1;
    }

    wchar_t dataPath[MAX_PATH];
    GetTempPathW(MAX_PATH, dataPath);
    // D4R_HARNESS_NGX_DATA_PATH=<dir>: NGX's application data path, where NGX writes its own nvngx*.log files.
    if (const char* ngxData = std::getenv("D4R_HARNESS_NGX_DATA_PATH"); ngxData != nullptr && *ngxData != '\0')
    {
        CreateDirectoryA(ngxData, nullptr);
        MultiByteToWideChar(CP_ACP, 0, ngxData, -1, dataPath, MAX_PATH);
        std::printf("NGX data path: %s\n", ngxData);
    }
    std::vector<std::wstring> featureDirsWide;
    std::vector<const wchar_t*> featurePaths;
    NgxFeatureCommonInfo featureCommonInfo{};
    const NgxFeatureCommonInfo* featureInfoPtr = nullptr;
    if (const char* featureDirEnv = std::getenv("D4R_HARNESS_FEATURE_DIR"); featureDirEnv != nullptr && *featureDirEnv != '\0')
    {
        std::string remaining = featureDirEnv;
        while (!remaining.empty())
        {
            const size_t sep = remaining.find(';');
            std::string item = sep == std::string::npos ? remaining : remaining.substr(0, sep);
            remaining = sep == std::string::npos ? std::string() : remaining.substr(sep + 1);
            if (item.empty()) continue;
            const int needed = MultiByteToWideChar(CP_UTF8, 0, item.c_str(), -1, nullptr, 0);
            if (needed > 1)
            {
                std::wstring w(static_cast<size_t>(needed - 1), L'\0');
                MultiByteToWideChar(CP_UTF8, 0, item.c_str(), -1, w.data(), needed);
                featureDirsWide.push_back(std::move(w));
            }
        }
        if (!featureDirsWide.empty())
        {
            for (const auto& w : featureDirsWide)
            {
                featurePaths.push_back(w.c_str());
                std::printf("NGX feature search path: %ls\n", w.c_str());
            }
            featureCommonInfo.PathListInfo.Path = featurePaths.data();
            featureCommonInfo.PathListInfo.Length = static_cast<unsigned int>(featurePaths.size());
            featureInfoPtr = &featureCommonInfo;
            // Also register the first feature directory with the Windows loader so _nvngx.dll
            // can always resolve nvngx_dlss.dll / nvngx_dlssd.dll cleanly.
            SetDllDirectoryW(featureDirsWide[0].c_str());
        }
    }
    if (const char* ngxLogPath = std::getenv("D4R_HARNESS_NGX_LOG"); ngxLogPath != nullptr && *ngxLogPath != '\0')
    {
        g_ngxLog = std::fopen(ngxLogPath, "a");
        if (g_ngxLog != nullptr)
        {
            const char* level = std::getenv("D4R_HARNESS_NGX_LOG_LEVEL");
            featureCommonInfo.LoggingInfo.LoggingCallback = reinterpret_cast<void*>(&ngx_log_callback);
            featureCommonInfo.LoggingInfo.MinimumLoggingLevel = level != nullptr ? std::atoi(level) : 2;
            featureCommonInfo.LoggingInfo.DisableOtherLoggingSinks = false;
            featureInfoPtr = &featureCommonInfo;
            std::printf("NGX log callback: level %d -> %s\n", featureCommonInfo.LoggingInfo.MinimumLoggingLevel, ngxLogPath);
        }
        else
            std::printf("NGX log callback: cannot open %s\n", ngxLogPath);
    }
    const char* appIdSetting = std::getenv("D4R_HARNESS_APP_ID");
    const unsigned long long appId = appIdSetting != nullptr ? std::strtoull(appIdSetting, nullptr, 10) : 241534723ULL;
    const unsigned int sdkVersion = std::getenv("D4R_HARNESS_SDK_VERSION") != nullptr
        ? static_cast<unsigned int>(std::strtoul(std::getenv("D4R_HARNESS_SDK_VERSION"), nullptr, 0)) : 0x15u;
    const bool probeOnly = std::getenv("D4R_HARNESS_PROBE_ONLY") != nullptr;
    const char* dllBase = std::strrchr(argv[1], '\\');
    const char* dllBaseSlash = std::strrchr(argv[1], '/');
    if (dllBaseSlash != nullptr && (dllBase == nullptr || dllBaseSlash > dllBase))
        dllBase = dllBaseSlash;
    const char* dllName = dllBase != nullptr ? dllBase + 1 : argv[1];
    const bool isD4rShim = _strnicmp(dllName, "d4r", 3) == 0 ||
        GetProcAddress(shim, "d4r_WindowsBackendVersion") != nullptr;
    const char* vendorEnv = std::getenv("D4R_HARNESS_VENDOR");
    const bool skipDriverTeardown = !isD4rShim && std::getenv("D4R_HARNESS_FULL_TEARDOWN") == nullptr &&
        (_stricmp(dllName, "_nvngx.dll") == 0 ||
         (vendorEnv != nullptr && (_stricmp(vendorEnv, "nvidia") == 0 || _stricmp(vendorEnv, "nv") == 0)));
    // Games discover RR before Init; an initialized-only capability answer hides the mode.
    auto requirements = reinterpret_cast<PFN_Requirements>(
        reinterpret_cast<void*>(GetProcAddress(shim, "NVSDK_NGX_D3D12_GetFeatureRequirements")));
    if (requirements != nullptr && createFactory != nullptr)
    {
        IDXGIFactory4* factory = nullptr;
        IDXGIAdapter* adapter = nullptr;
        LUID adapterLuid{};
        g_device->GetAdapterLuid(&adapterLuid);
        if (FAILED(createFactory(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) ||
            FAILED(factory->EnumAdapterByLuid(adapterLuid, __uuidof(IDXGIAdapter), reinterpret_cast<void**>(&adapter))))
            return 1;
        auto check_req = [&](unsigned int feat) {
            NgxFeatureDiscovery discovery{};
            discovery.sdkVersion = sdkVersion;
            discovery.feature = feat;
            discovery.identifier.value.applicationId = appId;
            discovery.dataPath = dataPath;
            discovery.featureInfo = featureInfoPtr;
            NgxFeatureRequirement requirement{};
            const NgxResult r = requirements(adapter, &discovery, &requirement);
            std::printf("GetFeatureRequirements before Init -> 0x%08x, feature=%u supported=%u\n",
                        r, discovery.feature, requirement.supported);
            return r == NGX_SUCCESS && requirement.supported == 0;
        };
        if (probeOnly)
        {
            check_req(1);
            check_req(13);
        }
        else
        {
            check_req(reconstruction ? 13u : 1u);
        }
        adapter->Release();
        factory->Release();
    }
    auto call_init_project = [&](unsigned int ver) -> NgxResult {
        if (initProjectId == nullptr) return 0xBAD00001u;
        return initProjectId("24480451-f00d-face-1304-0308dabad187", 0, "1.0", dataPath, g_device, ver, featureInfoPtr);
    };
    auto call_init_appid = [&](unsigned int ver) -> NgxResult {
        if (init != nullptr)
            return init(appId, dataPath, g_device, ver, featureInfoPtr);
        if (initLegacy != nullptr)
            return initLegacy(appId, dataPath, g_device, featureInfoPtr, ver);
        return 0xBAD00001u;
    };
    auto check_available = [&](int& srAvail, int& srInit, int& rrAvail, int& rrInit) -> bool {
        void* caps = nullptr;
        if (capability(&caps) != NGX_SUCCESS || caps == nullptr) return false;
        d4r_ngx_get_int(caps, "SuperSampling.Available", &srAvail);
        d4r_ngx_get_int(caps, "SuperSampling.FeatureInitResult", &srInit);
        d4r_ngx_get_int(caps, "SuperSamplingDenoising.Available", &rrAvail);
        d4r_ngx_get_int(caps, "SuperSamplingDenoising.FeatureInitResult", &rrInit);
        // NOTE: Do NOT call DestroyParameters on GetCapabilityParameters() — official NVIDIA _nvngx.dll
        // owns this singleton and destroying it causes an access violation on subsequent calls/shutdown.
        return true;
    };
    // Modern NVIDIA NGX drivers (including Blackwell / RTX 50-series) require ProjectID init when
    // AppID init reports SuperSampling.Available=0. Try ProjectID first when available.
    stage("NGX init");
    NgxResult result = 0xBAD00001u;
    bool usedProjectId = false;
    if (initProjectId != nullptr)
    {
        result = call_init_project(sdkVersion);
        if (result != NGX_SUCCESS && sdkVersion != 0x13u)
            result = call_init_project(0x13u);
        usedProjectId = (result == NGX_SUCCESS);
        std::printf("NVSDK_NGX_D3D12_Init_ProjectID -> 0x%08x\n", result);
    }
    if (result != NGX_SUCCESS)
    {
        result = call_init_appid(sdkVersion);
        if (result != NGX_SUCCESS && sdkVersion != 0x13u)
        {
            std::printf("NGX Init(0x%x) -> 0x%08x, retrying with 0x13\n", sdkVersion, result);
            result = call_init_appid(0x13u);
        }
        std::printf("NVSDK_NGX_D3D12_Init_Ext -> 0x%08x\n", result);
    }
    if (result != NGX_SUCCESS)
        return 1;
    int srAvail = -1, srInit = 0, rrAvail = -1, rrInit = 0;
    check_available(srAvail, srInit, rrAvail, rrInit);
    std::printf("Capabilities: SuperSampling.Available=%d (init=0x%08x), SuperSamplingDenoising.Available=%d (init=0x%08x)\n",
                srAvail, static_cast<unsigned int>(srInit), rrAvail, static_cast<unsigned int>(rrInit));
    // If ProjectID succeeded but SR is unavailable, also try AppID fallback just in case
    if (usedProjectId && srAvail <= 0 && (init != nullptr || initLegacy != nullptr))
    {
        if (shutdown1 != nullptr) shutdown1(g_device);
        else if (shutdown != nullptr) shutdown();
        NgxResult r2 = call_init_appid(sdkVersion);
        std::printf("Fallback NVSDK_NGX_D3D12_Init_Ext -> 0x%08x\n", r2);
        if (r2 == NGX_SUCCESS)
        {
            srAvail = -1; srInit = 0; rrAvail = -1; rrInit = 0;
            check_available(srAvail, srInit, rrAvail, rrInit);
            std::printf("Fallback Capabilities: SuperSampling.Available=%d (init=0x%08x), SuperSamplingDenoising.Available=%d (init=0x%08x)\n",
                        srAvail, static_cast<unsigned int>(srInit), rrAvail, static_cast<unsigned int>(rrInit));
        }
        else
        {
            std::fflush(stdout);
            std::fflush(stderr);
            g_safeExitCode = 1;
            g_safeTeardown = true;
            return 1;
        }
    }
    trace_stage("NGX init succeeded");
    stage("NGX init done");
    report_ngx_modules("after init");
    if (void* caps = nullptr; capability(&caps) == NGX_SUCCESS && caps != nullptr)
    {
        for (const char* prefix : {"SuperSampling", "SuperSamplingDenoising", "FrameGeneration", "FrameInterpolation"})
            for (const char* key : {"Available", "NeedsUpdatedDriver", "MinDriverVersionMajor", "MinDriverVersionMinor", "FeatureInitResult"})
            {
                char name[96];
                std::snprintf(name, sizeof(name), "%s.%s", prefix, key);
                int value = 0;
                if (d4r_ngx_get_int(caps, name, &value) == NGX_SUCCESS)
                    std::printf("caps: %s=%d (0x%08x)\n", name, value, static_cast<unsigned int>(value));
            }
    }
    if (probeOnly)
    {
        // NGX's optimal render sizes and sharpness per quality mode (NGX_DLSS_GET_OPTIMAL_SETTINGS), the numbers a
        // game takes its render resolution from; d4r must answer the same.
        using PFN_ParamCallback = NgxResult (*)(void*);
        void* optimalParams = nullptr;
        if (allocate(&optimalParams) == NGX_SUCCESS && optimalParams != nullptr)
        {
            const char* sizes = std::getenv("D4R_HARNESS_OPTIMAL_SIZES");
            std::string sizeList = sizes != nullptr ? sizes : "1920x1080,2560x1440,3840x2160";
            static const char* modeNames[] = {"Performance", "Balanced", "Quality", "UltraPerformance", "UltraQuality", "DLAA"};
            for (const auto& [featureName, callbackName] : {std::pair<const char*, const char*>{"SR", "DLSSOptimalSettingsCallback"},
                                                            std::pair<const char*, const char*>{"RR", "DLSSDOptimalSettingsCallback"}})
            {
                void* callback = nullptr;
                if (d4r_ngx_get_void(optimalParams, callbackName, &callback) != NGX_SUCCESS || callback == nullptr)
                {
                    void* caps = nullptr;
                    if (capability(&caps) == NGX_SUCCESS && caps != nullptr)
                        d4r_ngx_get_void(caps, callbackName, &callback);
                }
                if (callback == nullptr)
                {
                    std::printf("OPTIMAL %s: %s not provided\n", featureName, callbackName);
                    continue;
                }
                for (size_t start = 0; start < sizeList.size();)
                {
                    const size_t end = std::min(sizeList.find(',', start), sizeList.size());
                    unsigned int width = 0, height = 0;
                    if (std::sscanf(sizeList.substr(start, end - start).c_str(), "%ux%u", &width, &height) == 2)
                        for (int mode = 0; mode < 6; ++mode)
                        {
                            d4r_ngx_set_uint(optimalParams, "Width", width);
                            d4r_ngx_set_uint(optimalParams, "Height", height);
                            d4r_ngx_set_int(optimalParams, "PerfQualityValue", mode);
                            d4r_ngx_set_int(optimalParams, "RTXValue", 0);
                            d4r_ngx_set_uint(optimalParams, "OutWidth", 0);
                            d4r_ngx_set_uint(optimalParams, "OutHeight", 0);
                            const NgxResult r = reinterpret_cast<PFN_ParamCallback>(callback)(optimalParams);
                            unsigned int renderW = 0, renderH = 0, minW = 0, minH = 0, maxW = 0, maxH = 0;
                            float sharpness = 0.0f;
                            d4r_ngx_get_uint(optimalParams, "OutWidth", &renderW);
                            d4r_ngx_get_uint(optimalParams, "OutHeight", &renderH);
                            d4r_ngx_get_float(optimalParams, "Sharpness", &sharpness);
                            d4r_ngx_get_uint(optimalParams, "DLSS.Get.Dynamic.Min.Render.Width", &minW);
                            d4r_ngx_get_uint(optimalParams, "DLSS.Get.Dynamic.Min.Render.Height", &minH);
                            d4r_ngx_get_uint(optimalParams, "DLSS.Get.Dynamic.Max.Render.Width", &maxW);
                            d4r_ngx_get_uint(optimalParams, "DLSS.Get.Dynamic.Max.Render.Height", &maxH);
                            std::printf("OPTIMAL %s out=%ux%u mode=%s(%d) -> 0x%08x render=%ux%u dyn_min=%ux%u dyn_max=%ux%u sharpness=%.3f\n",
                                        featureName, width, height, modeNames[mode], mode, r, renderW, renderH, minW, minH, maxW, maxH, sharpness);
                        }
                    start = end + 1;
                }
            }
            if (!skipDriverTeardown && destroyParameters != nullptr)
                destroyParameters(optimalParams);
        }
        const int probeExit = srAvail > 0 ? 0 : 1;
        std::fflush(stdout);
        std::fflush(stderr);
        g_safeExitCode = probeExit;
        g_safeTeardown = true;
        if (!skipDriverTeardown)
        {
            stage("probe NGX shutdown");
            if (shutdown1 != nullptr) shutdown1(g_device);
            else if (shutdown != nullptr) shutdown();
        }
        return probeExit;
    }

    void* parameters = nullptr;
    result = allocate(&parameters);
    std::printf("AllocateParameters -> 0x%08x\n", result);
    // D4R_HARNESS_CREATE_SIZE=WxH creates the feature for another render size than the frames use, as
    // Streamline does for a frame or more after a quality change (PRAGMATA: 1280x720 feature, 854x480 frames).
    unsigned int createWidth = inWidth, createHeight = inHeight;
    if (const char* size = std::getenv("D4R_HARNESS_CREATE_SIZE"))
        std::sscanf(size, "%ux%u", &createWidth, &createHeight);
    d4r_ngx_set_uint(parameters, "Width", createWidth);
    d4r_ngx_set_uint(parameters, "Height", createHeight);
    d4r_ngx_set_uint(parameters, "OutWidth", outWidth);
    d4r_ngx_set_uint(parameters, "OutHeight", outHeight);
    d4r_ngx_set_uint(parameters, "CreationNodeMask", 1u);
    d4r_ngx_set_uint(parameters, "VisibilityNodeMask", 1u);
    // D4R_HARNESS_QUALITY selects NVSDK_NGX_PerfQuality_Value (default 2,
    // MaxQuality; 0 MaxPerf, 1 Balanced, 3 UltraPerformance, 5 DLAA).
    const char* quality = std::getenv("D4R_HARNESS_QUALITY");
    d4r_ngx_set_int(parameters, "PerfQualityValue", quality != nullptr && *quality != '\0' ? std::atoi(quality) : 2);
    // D4R_HARNESS_CREATE_FLAGS mirrors a game's NVSDK_NGX_DLSS_Feature_Flags
    // (e.g. 0x49 = HDR | DepthInverted | AutoExposure).
    // Transformer RR requires HDR color and low-resolution motion vectors.
    const char* createFlags = std::getenv("D4R_HARNESS_CREATE_FLAGS");
    d4r_ngx_set_int(parameters, "DLSS.Feature.Create.Flags",
                    (createFlags != nullptr ? static_cast<int>(std::strtol(createFlags, nullptr, 0)) :
                                             (reconstruction ? (motionHighRes ? 1 : 3) : 0)) |
                    (alphaScenario ? 0x80 : 0));
    if (alphaScenario)
        d4r_ngx_set_int(parameters, "DLSS.Enable.Output.Subrects", 1);
    // D4R_HARNESS_RR_MATRICES="w0,...,w15;c0,...,c15": the camera's WorldToView and ViewToClip matrices
    // (row-major as the SDK passes them) instead of identities, for Ray Reconstruction.
    static std::array<float, 16> worldToView{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    static std::array<float, 16> viewToClip = worldToView;
    if (const char* matrices = std::getenv("D4R_HARNESS_RR_MATRICES"))
    {
        const char* cursor = matrices;
        for (std::array<float, 16>* matrix : {&worldToView, &viewToClip})
            for (float& value : *matrix)
            {
                char* end = nullptr;
                value = std::strtof(cursor, &end);
                if (end == cursor)
                {
                    std::fprintf(stderr, "D4R_HARNESS_RR_MATRICES needs 32 numbers\n");
                    return 2;
                }
                cursor = *end != '\0' ? end + 1 : end;
            }
    }
    const bool rrGtScene = reconstruction && rrGtRequested;
    const int rrRoughMode = std::getenv("D4R_HARNESS_RR_ROUGHNESS_MODE") != nullptr
        ? std::atoi(std::getenv("D4R_HARNESS_RR_ROUGHNESS_MODE")) : (rrGtScene ? 1 : 0);
    const int rrHwDepth = std::getenv("D4R_HARNESS_RR_HW_DEPTH") != nullptr
        ? std::atoi(std::getenv("D4R_HARNESS_RR_HW_DEPTH")) : (rrGtScene ? 1 : 0);
    if (reconstruction)
    {
        d4r_ngx_set_int(parameters, "DLSS.Denoise.Mode", 1);
        // D4R_HARNESS_RR_ROUGHNESS_MODE=1: the roughness is packed in the normals' w (RE Requiem / fsr_rr_scene)
        d4r_ngx_set_int(parameters, "DLSS.Roughness.Mode", rrRoughMode);
        // D4R_HARNESS_RR_HW_DEPTH=1: the depth is the hardware (nonlinear) depth buffer, as Cyberpunk 2077 declares it
        d4r_ngx_set_int(parameters, "DLSS.Use.HW.Depth", rrHwDepth);
        d4r_ngx_set_void(parameters, "WorldToViewMatrix", worldToView.data());
        d4r_ngx_set_void(parameters, "ViewToClipMatrix", viewToClip.data());
    }
    // Supply the first creation's hint as OptiScaler does when its override was
    // already enabled at launch; recreation tests cover later menu changes.
    if (const char* preset = std::getenv(reconstruction ? "D4R_HARNESS_RR_PRESET" : "D4R_HARNESS_DLSS_PRESET"))
        for (const char* mode : {"DLAA", "Quality", "Balanced", "Performance", "UltraPerformance", "UltraQuality"})
            d4r_ngx_set_uint(parameters, (std::string(reconstruction ? "RayReconstruction.Hint.Render.Preset." : "DLSS.Hint.Render.Preset.") + mode).c_str(),
                             static_cast<unsigned int>(std::strtoul(preset, nullptr, 0)));
    // A replay overrides the environment's guesses with what the game actually created: the
    // quality mode, the create flags (HDR, depth inversion, auto exposure), whether Output.Subrect
    // origins are read at all, and the render preset. Each of these selects a different model or
    // a different reference, so substituting a default here would compare against the wrong one.
    if (replayDir != nullptr)
    {
        d4r_ngx_set_int(parameters, "PerfQualityValue", replayCreation.quality);
        d4r_ngx_set_int(parameters, "DLSS.Feature.Create.Flags", replayCreation.flags);
        d4r_ngx_set_int(parameters, "DLSS.Enable.Output.Subrects", replayCreation.outputSubrects);
        static const char* const kRayReconstructionPresets[6] = {
            "RayReconstruction.Hint.Render.Preset.DLAA", "RayReconstruction.Hint.Render.Preset.Quality",
            "RayReconstruction.Hint.Render.Preset.Balanced", "RayReconstruction.Hint.Render.Preset.Performance",
            "RayReconstruction.Hint.Render.Preset.UltraPerformance",
            "RayReconstruction.Hint.Render.Preset.UltraQuality"};
        static const char* const kSuperSamplingPresets[6] = {
            "DLSS.Hint.Render.Preset.DLAA", "DLSS.Hint.Render.Preset.Quality", "DLSS.Hint.Render.Preset.Balanced",
            "DLSS.Hint.Render.Preset.Performance", "DLSS.Hint.Render.Preset.UltraPerformance",
            "DLSS.Hint.Render.Preset.UltraQuality"};
        const char* const* const presetNames = reconstruction ? kRayReconstructionPresets : kSuperSamplingPresets;
        for (int index = 0; index < 6; ++index)
            d4r_ngx_set_uint(parameters, presetNames[index], replayCreation.preset);
    }
    ID3D12Resource* scratchBuffer = nullptr;
    if (getScratchBufferSize != nullptr)
    {
        size_t scratchSize = 0;
        if (getScratchBufferSize(featureId, parameters, &scratchSize) == NGX_SUCCESS && scratchSize > 0)
        {
            scratchBuffer = create_buffer(D3D12_HEAP_TYPE_DEFAULT, static_cast<UINT64>(scratchSize), D3D12_RESOURCE_STATE_COMMON);
            if (scratchBuffer != nullptr)
            {
                d4r_ngx_set_d3d12_resource(parameters, "Scratch", scratchBuffer);
                d4r_ngx_set_ull(parameters, "Scratch.SizeInBytes", static_cast<unsigned long long>(scratchSize));
            }
        }
    }
    NgxHandle* feature = nullptr;
    if (std::getenv("D4R_HARNESS_LIFETIME_TEST") != nullptr && !test_external_lifetime())
        return 1;
    stage("CreateFeature");
    report_vram("before CreateFeature");
    result = createFeature(g_list, featureId, parameters, &feature);
    std::printf("CreateFeature -> 0x%08x handle=%p\n", result, static_cast<void*>(feature));
    if (result != NGX_SUCCESS)
        return 1;
    stage("CreateFeature done");
    report_ngx_modules("after CreateFeature");
    report_vram("after CreateFeature");
    {
        // NGX_DLSS_GET_STATS: the feature's own VRAM footprint as NGX reports it.
        using PFN_ParamCallback = NgxResult (*)(void*);
        const char* statsName = reconstruction ? "DLSSDGetStatsCallback" : "DLSSGetStatsCallback";
        void* callback = nullptr;
        if (d4r_ngx_get_void(parameters, statsName, &callback) != NGX_SUCCESS || callback == nullptr)
        {
            void* caps = nullptr;
            if (capability(&caps) == NGX_SUCCESS && caps != nullptr)
                d4r_ngx_get_void(caps, statsName, &callback);
        }
        if (callback != nullptr)
        {
            unsigned long long bytes = 0;
            const NgxResult r = reinterpret_cast<PFN_ParamCallback>(callback)(parameters);
            d4r_ngx_get_ull(parameters, "SizeInBytes", &bytes);
            std::printf("NGX stats: %s -> 0x%08x SizeInBytes=%llu (%.1f MiB)\n", statsName, r, bytes,
                        static_cast<double>(bytes) / (1024.0 * 1024.0));
        }
        else
            std::printf("NGX stats: %s not provided\n", statsName);
    }
    // Feature parameters as NGX left them after creation (the preset/quality it may have resolved).
    for (const char* key : {"DLSS.Hint.Render.Preset.DLAA", "DLSS.Hint.Render.Preset.Quality", "DLSS.Hint.Render.Preset.Balanced",
                            "DLSS.Hint.Render.Preset.Performance", "DLSS.Hint.Render.Preset.UltraPerformance",
                            "DLSS.Hint.Render.Preset.UltraQuality", "RayReconstruction.Hint.Render.Preset.Quality",
                            "RayReconstruction.Hint.Render.Preset.Performance", "PerfQualityValue", "DLSS.Feature.Create.Flags",
                            "Width", "Height", "OutWidth", "OutHeight"})
    {
        int value = 0;
        if (d4r_ngx_get_int(parameters, key, &value) == NGX_SUCCESS)
            std::printf("param after create: %s=%d\n", key, value);
    }

    d4r_ngx_set_d3d12_resource(parameters, "Color", colorTexture);
    d4r_ngx_set_d3d12_resource(parameters, "Depth", depthTexture);
    d4r_ngx_set_d3d12_resource(parameters, "MotionVectors", motionTexture);
    d4r_ngx_set_d3d12_resource(parameters, "Output", outputTexture);
    d4r_ngx_set_d3d12_resource(parameters, "ExposureTexture", exposureTexture);
    // A replay binds each guide under the names the capture recorded, per frame; the
    // synthetic planes and the alpha scenario's own guide belong to the static probe only.
    if (reconstruction && replayDir == nullptr)
    {
        // The SDK's caller-facing names (nvsdk_ngx_defs.h: NVSDK_NGX_Parameter_GBuffer_Normals,
        // _Roughness, _DiffuseAlbedo, _SpecularAlbedo), which is what a game registers. The
        // shim republishes the two albedos under the names the denoiser reads.
        const char* names[] = {"GBuffer.Normals", "GBuffer.Roughness",
                               "GBuffer.DiffuseAlbedo", "GBuffer.SpecularAlbedo"};
        for (size_t input = 0; input < guides.size(); ++input)
            d4r_ngx_set_d3d12_resource(parameters, names[input],
                                       (rrGtScene && rrRoughMode == 1 && input == 1) ? nullptr : guides[input]);
    }
    if (hitDistance != nullptr && replayDir == nullptr)
        d4r_ngx_set_d3d12_resource(parameters, "DLSSD.SpecularHitDistance", hitDistance);
    if (disocclusionMask != nullptr && replayDir == nullptr)
        d4r_ngx_set_d3d12_resource(parameters, "DLSS.DisocclusionMask", disocclusionMask);
    if (colorBeforeParticles != nullptr && replayDir == nullptr)
        d4r_ngx_set_d3d12_resource(parameters, "DLSSD.ColorBeforeParticles", colorBeforeParticles);
    if (subsurfaceGuide != nullptr && replayDir == nullptr)
        d4r_ngx_set_d3d12_resource(parameters, "DLSSD.ScreenSpaceSubsurfaceScatteringGuide", subsurfaceGuide);
    // DLSSD.Alpha is a guide the capture records in its own right, so the synthetic alpha
    // scenario would double-bind that name; it belongs to the static probe only.
    if (alphaScenario && replayDir == nullptr)
    {
        d4r_ngx_set_d3d12_resource(parameters, "DLSSD.Alpha", alphaInput);
        d4r_ngx_set_d3d12_resource(parameters, "DLSSD.OutputAlpha", alphaOutput);
        d4r_ngx_set_uint(parameters, "DLSSD.OutputAlpha.Subrect.Base.X", alphaBaseX);
        d4r_ngx_set_uint(parameters, "DLSSD.OutputAlpha.Subrect.Base.Y", alphaBaseY);
    }
    d4r_ngx_set_float(parameters, "Jitter.Offset.X", 0.0f);
    d4r_ngx_set_float(parameters, "Jitter.Offset.Y", 0.0f);
    d4r_ngx_set_float(parameters, "MV.Scale.X", 1.0f);
    d4r_ngx_set_float(parameters, "MV.Scale.Y", 1.0f);
    d4r_ngx_set_float(parameters, "Sharpness", 0.0f);
    d4r_ngx_set_float(parameters, "DLSS.Pre.Exposure", 1.0f);
    d4r_ngx_set_float(parameters, "DLSS.Exposure.Scale", 1.0f);
    d4r_ngx_set_float(parameters, "FrameTimeDeltaInMsec", 16.666667f);
    d4r_ngx_set_uint(parameters, "DLSS.Render.Subrect.Dimensions.Width", inWidth);
    d4r_ngx_set_uint(parameters, "DLSS.Render.Subrect.Dimensions.Height", inHeight);
    // Default to the proven single-frame reference. Temporal probes reset only
    // the first frame and let the same official NGX feature accumulate history.
    d4r_ngx_set_int(parameters, "Reset", 1);
    // D4R_HARNESS_INDICATOR_INVERT=1 sets NGX's DLSS.Indicator.Invert.X/Y.Axis, which games set to place the
    // DLSS debug indicator; compare against an unset run to see whether they reach the image.
    if (const char* invert = std::getenv("D4R_HARNESS_INDICATOR_INVERT"); invert != nullptr && std::atoi(invert) != 0)
    {
        d4r_ngx_set_int(parameters, "DLSS.Indicator.Invert.X.Axis", 1);
        d4r_ngx_set_int(parameters, "DLSS.Indicator.Invert.Y.Axis", 1);
    }

    // Quality scene ground truth (8x8 supersampled output pixels) and metrics.
    // D4R_HARNESS_QUALITY_PAN="vx,vy" scrolls the scene content by whole
    // output pixels per frame (motion vectors report it), so every frame's
    // truth is an exact shift of one canvas that covers the whole scroll.
    int panX = 0, panY = 0;
    if (const char* pan = std::getenv("D4R_HARNESS_QUALITY_PAN"))
        std::sscanf(pan, "%d,%d", &panX, &panY);
    const int canvasX0 = std::min(0, -frames * panX), canvasY0 = std::min(0, -frames * panY);
    const int canvasWidth = static_cast<int>(outWidth) + std::abs(frames * panX);
    const int canvasHeight = static_cast<int>(outHeight) + std::abs(frames * panY);
    std::vector<float> truth;
    std::vector<float> previousError;
    double flickerSum = 0.0;
    int flickerFrames = 0;
    if (qualityScene && !poleScene && !disoccScene && !rrGtScene)
    {
        truth.resize(static_cast<size_t>(canvasWidth) * canvasHeight);
        const int truthSamples = poleScene ? 2 : quality_hdr() ? 12 : 8;
        stage("ground truth (CPU supersampling)");
        std::printf("ground truth: %dx%d canvas, %dx%d samples per pixel\n", canvasWidth, canvasHeight, truthSamples, truthSamples);
        const double truthStart = elapsed_s();
        const unsigned threadCount = std::clamp(std::thread::hardware_concurrency(), 1u, 32u);
        std::atomic<int> nextRow{0};
        auto worker = [&]() {
            for (int y = nextRow++; y < canvasHeight; y = nextRow++)
            {
                if ((y & 63) == 0)
                    touch_progress();
                for (int x = 0; x < canvasWidth; ++x)
                {
                float sum = 0.0f;
                for (int sy = 0; sy < truthSamples; ++sy)
                    for (int sx = 0; sx < truthSamples; ++sx)
                        sum += poleScene
                            ? pole_scene(x + canvasX0 + (sx + 0.5f) / truthSamples,
                                         y + canvasY0 + (sy + 0.5f) / truthSamples, outWidth, outHeight)
                            : quality_scene(x + canvasX0 + (sx + 0.5f) / truthSamples,
                                            y + canvasY0 + (sy + 0.5f) / truthSamples, outWidth, outHeight);
                truth[static_cast<size_t>(y) * canvasWidth + x] = sum / (truthSamples * truthSamples);
                }
            }
        };
        std::vector<std::thread> workers;
        for (unsigned index = 1; index < threadCount; ++index)
            workers.emplace_back(worker);
        worker();
        for (std::thread& thread : workers)
            thread.join();
        std::printf("ground truth: done in %.2f s on %u threads\n", elapsed_s() - truthStart, threadCount);
        stage("ground truth done");
    }
    const float scaleX = static_cast<float>(outWidth) / inWidth, scaleY = static_cast<float>(outHeight) / inHeight;
    const uint32_t phases = static_cast<uint32_t>(std::lround(8.0f * scaleX * scaleY));

    // A discarded recording followed by a submitted frame must not make the
    // discarded inputs appear ready, or contaminate the new feature's history.
    if (std::getenv("D4R_HARNESS_SKIP_RECORDED_INPUT") != nullptr)
    {
        if (evaluate(g_list, feature, parameters, nullptr) != NGX_SUCCESS ||
            !check(g_list->Close(), "skip input list close") ||
            !check(g_allocator->Reset(), "skip input allocator reset") ||
            !check(g_list->Reset(g_allocator, nullptr), "skip input list reset"))
            return 1;
        lifecycle_report("SKIP input: discarded recording before submitting the next frame");
    }

    // Ray Reconstruction replay state. The textures follow the capture's guide identity so a
    // game that reuses a surface replays it as the same resource; the names remember what was
    // bound last frame, so a guide the game dropped is cleared rather than left in place; the
    // matrices outlive the per-frame ReplayFrame, because the parameter object holds their
    // pointer until a later frame replaces it.
    std::map<std::string, ReplayTexture> replayTextures;
    std::vector<std::string> replayGuideNames;
    // The exposure texture the capture recorded, at the geometry it recorded: a 1x1 scalar and a
    // per-pixel buffer are different textures, and the game chose which.
    ID3D12Resource* replayExposureTexture = nullptr;
    UINT replayExposureWidth = 0, replayExposureHeight = 0;
    bool replayExposureUploaded = false;
    std::array<std::array<float, 16>, kReplayMatrices> replayMatrices{};

    const int disoccCutFrame = std::max(6, frames / 2 + 1);
    double disoccGtSqSum = 0.0, disoccStripSqSum = 0.0, disoccCutPsnr = -1.0, disoccFlickerSum = 0.0;
    size_t disoccGtCount = 0, disoccStripCount = 0, disoccNonFinite = 0;
    int disoccFlickerFrames = 0;
    std::vector<float> disoccPrevBgErr;

    const int rrMoveStart = std::max(2, frames / 3 + 1);
    const int rrCutFrame = std::max(rrMoveStart + 2, frames * 2 / 3 + 1);
    const d4r_rr_scene::M4 rrInProj = d4r_rr_scene::projection_matrix(1.0f, static_cast<float>(inWidth) / inHeight, 0.1f, 1000.0f);
    const d4r_rr_scene::M4 rrOutProj = d4r_rr_scene::projection_matrix(1.0f, static_cast<float>(outWidth) / outHeight, 0.1f, 1000.0f);
    auto rr_camera_at = [&](int frame1) -> d4r_rr_scene::Camera {
        if (frame1 >= rrCutFrame)
            return {{3.2f, 1.35f, 1.4f}, {-0.3f, -0.35f, 8.2f}};
        const float t = frame1 >= rrMoveStart ? static_cast<float>(frame1 - rrMoveStart) : 0.0f;
        return {{-0.6f + 0.05f * t, 0.55f, -0.8f}, {0.1f + 0.025f * t, 0.05f, 7.2f}};
    };
    d4r_rr_scene::Frame rrScene, rrTruth;
    d4r_rr_scene::Camera rrPrevCam = rr_camera_at(1);
    std::vector<float> rrPrevTm;
    double rrPreCutPsnr = -1.0, rrAtCutPsnr = -1.0, rrFinalPsnr = -1.0;
    double rrReflPsnr = -1.0, rrDetailPsnr = -1.0, rrDarkPsnr = -1.0, rrHdrPsnr = -1.0, rrMovingPsnr = -1.0;
    double rrNoisyPsnr = -1.0, rrFinalRmse = -1.0, rrNoisyRmse = -1.0, rrFlickerSum = 0.0;
    int rrFlickerFrames = 0;
    size_t rrNonFiniteTotal = 0;

    // D4R_HARNESS_REPLACE_TEXTURES=N: the game's side of a real frame loop instead of one that waits for each frame: three
    // frames in flight on allocators of their own, and new colour, depth, motion and output textures every N frames (0:
    // the same ones throughout), as Unreal's pool hands them out. The content is the same for every N, and so must the
    // printed hashes of the output be.
    const char* const replaceSetting = std::getenv("D4R_HARNESS_REPLACE_TEXTURES");
    if (replaceSetting != nullptr)
    {
        const int replaceEvery = std::max(0, std::atoi(replaceSetting));
        struct InFlight { ID3D12CommandAllocator* allocator = nullptr; UINT64 fence = 0; std::vector<ID3D12Resource*> old; };
        std::array<InFlight, 3> flight;
        flight[0].allocator = g_allocator;
        for (size_t index = 1; index < flight.size(); ++index)
            if (!check(g_device->CreateCommandAllocator(g_list->GetType(), __uuidof(ID3D12CommandAllocator),
                                                        reinterpret_cast<void**>(&flight[index].allocator)), "replace allocator"))
                return 1;
        const D3D12_RESOURCE_STATES source = D3D12_RESOURCE_STATE_COPY_SOURCE, target = D3D12_RESOURCE_STATE_COPY_DEST;
        const auto same_kind = [&](ID3D12Resource* texture) {
            D3D12_RESOURCE_DESC desc;
            texture->GetDesc(&desc);
            return create_texture(static_cast<UINT>(desc.Width), desc.Height, desc.Format, desc.Flags);
        };
        // what the "game" renders: four pictures, so a frame that read another frame's texture shows in the hash
        const uint8_t* const pixels = static_cast<const uint8_t*>(colorOther ? converted_color() : rgba8
            ? static_cast<const void*>(color8.data()) : static_cast<const void*>(color.data()));
        std::array<ID3D12Resource*, 4> pictures{};
        for (size_t index = 0; index < pictures.size(); ++index)
        {
            std::vector<uint8_t> rolled(static_cast<size_t>(colorRowBytes) * inHeight);
            const size_t shift = static_cast<size_t>(colorRowBytes) * (inHeight / 8 * index);
            std::copy(pixels + shift, pixels + rolled.size(), rolled.begin());
            std::copy(pixels, pixels + shift, rolled.end() - static_cast<std::ptrdiff_t>(shift));
            pictures[index] = same_kind(colorTexture);
            upload(pictures[index], rolled.data(), colorRowBytes, source);
        }
        ID3D12Resource* const depthSource = same_kind(depthTexture);
        upload(depthSource, depth.data(), resourceWidth * 4, source);
        ID3D12Resource* const motionSource = same_kind(motionTexture);
        upload(motionSource, motion_rows(motion.data()), motionRowBytes, source);
        for (int frame = 1; frame <= frames; ++frame)
        {
            stage_quiet("replaced textures", frame);
            const size_t slot = static_cast<size_t>(frame - 1) % flight.size();
            if (frame > 1) // the list was closed with the last frame
            {
                if (g_fence->GetCompletedValue() < flight[slot].fence)
                {
                    check(g_fence->SetEventOnCompletion(flight[slot].fence, g_event), "replace fence");
                    if (WaitForSingleObject(g_event, 20000) != WAIT_OBJECT_0)
                    {
                        std::fprintf(stderr, "REPLACE frame %d: the GPU did not finish (device 0x%08lx)\n", frame,
                                     g_device->GetDeviceRemovedReason());
                        std::fflush(stderr);
                        std::_Exit(124);
                    }
                }
                g_allocator = flight[slot].allocator;
                if (!check(g_allocator->Reset(), "replace allocator reset") ||
                    !check(g_list->Reset(g_allocator, nullptr), "replace list reset"))
                    return 1;
                for (ID3D12Resource* texture : flight[slot].old)
                    texture->Release();
                flight[slot].old.clear();
            }
            const struct { ID3D12Resource** texture; ID3D12Resource* content; const char* name; D3D12_RESOURCE_STATES state; } bound[] = {
                {&colorTexture, pictures[static_cast<size_t>(frame) % pictures.size()], "Color", srv},
                {&depthTexture, depthSource, "Depth", srv},
                {&motionTexture, motionSource, "MotionVectors", srv},
                {&outputTexture, nullptr, "Output", outputState},
            };
            for (const auto& [texture, content, name, state] : bound)
            {
                if (replaceEvery != 0 && (frame - 1) % replaceEvery == 0)
                {
                    // earlier frames still read the old one: it goes once this slot's frame has completed
                    flight[slot].old.push_back(*texture);
                    *texture = same_kind(*texture);
                    if (content == nullptr) barrier(*texture, target, state);
                    d4r_ngx_set_d3d12_resource(parameters, name, *texture);
                }
                else if (content != nullptr)
                    barrier(*texture, state, target);
                if (content != nullptr)
                {
                    g_list->CopyResource(*texture, content);
                    barrier(*texture, target, state);
                }
            }
            d4r_ngx_set_int(parameters, "Reset", frame == 1);
            result = evaluate(g_list, feature, parameters, nullptr);
            if (result != NGX_SUCCESS)
            {
                std::fprintf(stderr, "REPLACE frame %d: EvaluateFeature 0x%08x\n", frame, static_cast<unsigned>(result));
                return 1;
            }
            if (frame % std::max(1, frames / 8) == 0 || frame == frames)
            {
                uint64_t hash = 0xcbf29ce484222325ull;
                for (uint8_t value : read_back(outputTexture, outputState, outWidth * (rgba8 ? 4 : packed ? packedTexel : 8)))
                    hash = (hash ^ value) * 0x100000001b3ull;
                std::printf("REPLACE frame %d: output %016llx\n", frame, static_cast<unsigned long long>(hash));
                report_vram("replaced textures");
            }
            if (!check(g_list->Close(), "replace list close"))
                return 1;
            ID3D12CommandList* const lists[] = {g_list};
            g_queue->ExecuteCommandLists(1, lists);
            check(g_queue->Signal(g_fence, ++g_fenceValue), "replace signal");
            flight[slot].fence = g_fenceValue;
        }
        check(g_fence->SetEventOnCompletion(g_fenceValue, g_event), "replace drain");
        WaitForSingleObject(g_event, 20000);
        for (InFlight& each : flight)
        {
            each.allocator->Reset();
            for (ID3D12Resource* texture : each.old)
                texture->Release();
        }
        g_list->Reset(g_allocator, nullptr);
    }

    stage("frame loop", 0);
    std::vector<double> gpuFrameUs;
    for (int frame = replaceSetting != nullptr ? frames + 1 : 1; frame <= frames; ++frame)
    {
        stage_quiet("frame inputs", frame);
        // D4R_HARNESS_RENDER_SHRINK_AT=N: from frame N the render size is 3/4 of the feature's (dynamic resolution)
        if (const char* shrinkAt = std::getenv("D4R_HARNESS_RENDER_SHRINK_AT"); shrinkAt != nullptr && frame == static_cast<UINT>(std::atoi(shrinkAt)))
        {
            d4r_ngx_set_uint(parameters, "DLSS.Render.Subrect.Dimensions.Width", inWidth * 3 / 4);
            d4r_ngx_set_uint(parameters, "DLSS.Render.Subrect.Dimensions.Height", inHeight * 3 / 4);
        }
        // Recreate the game's output between completed frames to exercise imported-memory handle reuse.
        if (frame > 1 && std::getenv("D4R_HARNESS_RECREATE_OUTPUT") != nullptr)
        {
            outputTexture->Release();
            outputTexture = create_texture(outWidth, outHeight,
                rgba8 ? DXGI_FORMAT_R8G8B8A8_UNORM
                : packed ? packedOutput : DXGI_FORMAT_R16G16B16A16_FLOAT,
                outputFlags);
            upload(outputTexture, rgba8 ? static_cast<const void*>(outputInit8.data())
                                  : packed ? static_cast<const void*>(outputInit10.data())
                                          : static_cast<const void*>(outputInit.data()),
                   outWidth * (rgba8 ? 4 : packed ? packedTexel : 8), outputState);
            d4r_ngx_set_d3d12_resource(parameters, "Output", outputTexture);
        }
        // A replay's guides come from the capture; rewriting them with a pattern would
        // replace the game's own data with an invented one.
        if (reconstruction && replayDir == nullptr && guidePhase && frame > 1)
        {
            // The guides this frame are a different pattern, so the output can only be right
            // if this frame's own guides were the ones the denoiser read.
            fill_guide_planes(guides, guideSpecs, guideData, resourceWidth, inHeight,
                              static_cast<unsigned>(frame), true, srv);
        }
        if (qualityScene && !disoccScene && !rrGtScene)
        {
            // Halton(2,3) jitter in render pixels, [-0.5, 0.5); a render pixel
            // samples the scene at its centre plus the jitter.
            const uint32_t index = static_cast<uint32_t>(frame - 1) % phases + 1;
            const float jx = halton(index, 2) - 0.5f, jy = halton(index, 3) - 0.5f;
            // DLSS's Jitter.Offset is minus the sample offset (verified: the other
            // signs lose ~9 dB). D4R_HARNESS_JITTER_SIGNS="sx,sy" overrides it.
            float signX = -1.0f, signY = -1.0f;
            if (const char* signs = std::getenv("D4R_HARNESS_JITTER_SIGNS"))
                std::sscanf(signs, "%f,%f", &signX, &signY);
            // Scene content at frame f sits f * pan output pixels further along.
            const float shiftX = static_cast<float>(frame * panX), shiftY = static_cast<float>(frame * panY);
            for (UINT y = 0; y < inHeight; ++y)
                for (UINT x = 0; x < inWidth; ++x)
                {
                    const float sampleX = (x + 0.5f + jx) * scaleX - shiftX;
                    const float sampleY = (y + 0.5f + jy) * scaleY - shiftY;
                    const float value = poleScene
                        ? pole_scene(sampleX, sampleY, outWidth, outHeight)
                        : quality_scene(sampleX, sampleY, outWidth, outHeight);
                    const float fed = quality_hdr_mode() == 2 ? value / (1.0f + value) : value;
                    const size_t pixel = static_cast<size_t>(y) * resourceWidth + x;
                    const uint16_t half = std::bit_cast<uint16_t>(static_cast<_Float16>(fed));
                    color[pixel * 4 + 0] = color[pixel * 4 + 1] = color[pixel * 4 + 2] = half;
                    color[pixel * 4 + 3] = 0x3c00u;
                }
            if (stressEdge)
                inject_stress_edge_patches(color, inWidth, inHeight, resourceWidth);
            update_color();
            if (frame == 1 && (panX != 0 || panY != 0))
            {
                // Current position -> previous position. Without MVLowRes DLSS
                // reads display-resolution vectors in output pixels (its input
                // kernel adds them to the output pixel position); render-size
                // vectors are in render pixels. D4R_HARNESS_MV_MULT scales them
                // (convention checks).
                const char* multiplier = std::getenv("D4R_HARNESS_MV_MULT");
                const float mvScale = multiplier != nullptr ? std::strtof(multiplier, nullptr) : 1.0f;
                const float unitX = motionHighRes ? 1.0f : 1.0f / scaleX, unitY = motionHighRes ? 1.0f : 1.0f / scaleY;
                // D4R_HARNESS_MV_SCALE="sx,sy": the same motion expressed in other units, as games do
                // (e.g. "-640,-360": negated, normalised vectors); MV.Scale carries the factor back.
                float gameScaleX = 1.0f, gameScaleY = 1.0f;
                if (const char* gameScale = std::getenv("D4R_HARNESS_MV_SCALE"))
                    std::sscanf(gameScale, "%f,%f", &gameScaleX, &gameScaleY);
                const uint16_t mvX = std::bit_cast<uint16_t>(static_cast<_Float16>(-mvScale * panX * unitX / gameScaleX));
                const uint16_t mvY = std::bit_cast<uint16_t>(static_cast<_Float16>(-mvScale * panY * unitY / gameScaleY));
                for (size_t pixel = 0; pixel < motion.size() / 2; ++pixel)
                {
                    motion[pixel * 2 + 0] = mvX;
                    motion[pixel * 2 + 1] = mvY;
                }
                update_texture(motionTexture, motion_rows(motion.data()), motionRowBytes, srv);
            }
            d4r_ngx_set_float(parameters, "Jitter.Offset.X", signX * jx);
            d4r_ngx_set_float(parameters, "Jitter.Offset.Y", signY * jy);
            if (const char* gameScale = std::getenv("D4R_HARNESS_MV_SCALE"))
            {
                float gameScaleX = 1.0f, gameScaleY = 1.0f;
                std::sscanf(gameScale, "%f,%f", &gameScaleX, &gameScaleY);
                d4r_ngx_set_float(parameters, "MV.Scale.X", gameScaleX);
                d4r_ngx_set_float(parameters, "MV.Scale.Y", gameScaleY);
            }
        }
        if (disoccScene)
        {
            const uint32_t index = static_cast<uint32_t>(frame - 1) % phases + 1;
            const float jx = halton(index, 2) - 0.5f, jy = halton(index, 3) - 0.5f;
            const DisoccBox box = disocc_box_at(frame, outWidth, outHeight, disoccCutFrame);
            const bool resetNow = frame == 1 || frame == disoccCutFrame;
            const float mvOccX = resetNow ? 0.0f : (motionHighRes ? -box.vx : -box.vx / scaleX);
            const uint16_t mvOccBits = std::bit_cast<uint16_t>(static_cast<_Float16>(mvOccX));
            for (UINT y = 0; y < inHeight; ++y)
                for (UINT x = 0; x < inWidth; ++x)
                {
                    const float sampleX = (x + 0.5f + jx) * scaleX;
                    const float sampleY = (y + 0.5f + jy) * scaleY;
                    bool occ = false;
                    const float value = disocc_scene_sample(sampleX, sampleY, outWidth, outHeight, box, &occ);
                    const size_t pixel = static_cast<size_t>(y) * resourceWidth + x;
                    const uint16_t half = std::bit_cast<uint16_t>(static_cast<_Float16>(value));
                    color[pixel * 4 + 0] = color[pixel * 4 + 1] = color[pixel * 4 + 2] = half;
                    color[pixel * 4 + 3] = 0x3c00u;
                    depth[pixel] = occ ? 0.20f : 0.85f;
                    if (!motionHighRes)
                    {
                        motion[pixel * 2 + 0] = occ ? mvOccBits : 0u;
                        motion[pixel * 2 + 1] = 0u;
                    }
                }
            if (motionHighRes)
            {
                for (UINT y = 0; y < outHeight; ++y)
                    for (UINT x = 0; x < outWidth; ++x)
                    {
                        const bool occ = (x + 0.5f) >= box.x0 && (x + 0.5f) < box.x1 &&
                                         (y + 0.5f) >= box.y0 && (y + 0.5f) < box.y1;
                        const size_t p = static_cast<size_t>(y) * outWidth + x;
                        motion[p * 2 + 0] = occ ? mvOccBits : 0u;
                        motion[p * 2 + 1] = 0u;
                    }
            }
            if (stressEdge)
                inject_stress_edge_patches(color, inWidth, inHeight, resourceWidth);
            update_color();
            update_texture(depthTexture, depth.data(), resourceWidth * 4, srv);
            update_texture(motionTexture, motion_rows(motion.data()), motionRowBytes, srv);
            d4r_ngx_set_float(parameters, "Jitter.Offset.X", -jx);
            d4r_ngx_set_float(parameters, "Jitter.Offset.Y", -jy);
            d4r_ngx_set_int(parameters, "Reset", resetNow ? 1 : 0);
        }
        if (rrGtScene)
        {
            const d4r_rr_scene::Camera cam = rr_camera_at(frame);
            const bool resetNow = frame == 1 || frame == rrCutFrame;
            const uint32_t phase = static_cast<uint32_t>(frame - 1) % 16 + 1;
            const float jx = halton(phase, 2) - 0.5f, jy = halton(phase, 3) - 0.5f;
            d4r_rr_scene::render(rrScene, inWidth, inHeight, cam, resetNow ? cam : rrPrevCam, rrInProj,
                                 static_cast<uint32_t>(frame - 1), jx, jy, false, resetNow);
            for (UINT y = 0; y < inHeight; ++y)
            {
                std::memcpy(&color[static_cast<size_t>(y) * resourceWidth * 4],
                            &rrScene.color[static_cast<size_t>(y) * inWidth * 4], inWidth * 8);
                if (rrHwDepth)
                    std::memcpy(&depth[static_cast<size_t>(y) * resourceWidth],
                                &rrScene.hardwareDepth[static_cast<size_t>(y) * inWidth], inWidth * 4);
                else
                    std::memcpy(&depth[static_cast<size_t>(y) * resourceWidth],
                                &rrScene.linearDepth[static_cast<size_t>(y) * inWidth], inWidth * 4);
                if (!motionHighRes)
                    std::memcpy(&motion[static_cast<size_t>(y) * resourceWidth * 2],
                                &rrScene.motionPixels[static_cast<size_t>(y) * inWidth * 2], inWidth * 4);
            }
            if (stressEdge)
                inject_stress_edge_patches(color, inWidth, inHeight, resourceWidth);
            update_color();
            update_texture(depthTexture, depth.data(), resourceWidth * 4, srv);
            update_texture(motionTexture, motion_rows(motion.data()), motionRowBytes, srv);
            auto upload_guide_strided = [&](ID3D12Resource* res, const void* src, UINT elemBytes) {
                std::vector<uint8_t> buf(static_cast<size_t>(resourceWidth) * inHeight * elemBytes, 0);
                for (UINT y = 0; y < inHeight; ++y)
                    std::memcpy(buf.data() + static_cast<size_t>(y) * resourceWidth * elemBytes,
                                static_cast<const uint8_t*>(src) + static_cast<size_t>(y) * inWidth * elemBytes,
                                inWidth * elemBytes);
                update_texture(res, buf.data(), resourceWidth * elemBytes, srv);
            };
            upload_guide_strided(guides[0], rrScene.normalsRoughness.data(), 8);
            upload_guide_strided(guides[2], rrScene.diffuseAlbedo.data(), 4);
            upload_guide_strided(guides[3], rrScene.specularAlbedo.data(), 4);
            if (rrGtHitDistance && hitDistance != nullptr)
                upload_guide_strided(hitDistance, rrScene.specularHitDist.data(), 2);
            const d4r_rr_scene::M4 vm = d4r_rr_scene::view_matrix(cam.eye, cam.target);
            std::memcpy(worldToView.data(), &vm, 64);
            std::memcpy(viewToClip.data(), &rrInProj, 64);
            d4r_ngx_set_void(parameters, "WorldToViewMatrix", worldToView.data());
            d4r_ngx_set_void(parameters, "ViewToClipMatrix", viewToClip.data());
            d4r_ngx_set_float(parameters, "Jitter.Offset.X", -jx);
            d4r_ngx_set_float(parameters, "Jitter.Offset.Y", -jy);
            d4r_ngx_set_int(parameters, "Reset", resetNow ? 1 : 0);
            rrPrevCam = cam;
        }
        if (vulkanPan != 0)
        {
            const float shift = static_cast<float>((frame - 1) * vulkanPan);
            for (UINT y = 0; y < inHeight; ++y)
                for (UINT x = 0; x < inWidth; ++x)
                    for (int c = 0; c < 4; ++c)
                        color[(static_cast<size_t>(y) * resourceWidth + x) * 4 + c] = std::bit_cast<uint16_t>(static_cast<_Float16>(
                            c == 3 ? 1.0f : pan_scene((x + 0.5f) * outWidth / inWidth - shift, (y + 0.5f) * outHeight / inHeight, c)));
            update_color();
            const float vector = motionHighRes ? -static_cast<float>(vulkanPan) : -static_cast<float>(vulkanPan) * inWidth / outWidth;
            const uint16_t mvX = std::bit_cast<uint16_t>(static_cast<_Float16>(frame > 1 ? vector : 0.0f));
            for (size_t pixel = 0; pixel < motion.size() / 2; ++pixel)
            {
                motion[pixel * 2 + 0] = mvX;
                motion[pixel * 2 + 1] = 0;
            }
            update_texture(motionTexture, motion_rows(motion.data()), motionRowBytes, srv);
        }
        if (jitterScene)
        {
            constexpr std::array<float, 8> jitterX =
                {0.0f, -0.25f, 0.25f, -0.375f, 0.125f, 0.375f, -0.125f, 0.0f};
            constexpr std::array<float, 8> jitterY =
                {0.0f, 0.25f, -0.25f, -0.125f, 0.375f, 0.125f, -0.375f, 0.0f};
            const size_t phase = static_cast<size_t>(frame - 1) % jitterX.size();
            render_jittered_background(color, inWidth, inHeight, resourceWidth, jitterX[phase], jitterY[phase]);
            update_color();
            d4r_ngx_set_float(parameters, "Jitter.Offset.X", jitterX[phase]);
            d4r_ngx_set_float(parameters, "Jitter.Offset.Y", jitterY[phase]);
        }
        // D4R_HARNESS_GPU_SCENE=1: the motion scene's frames are drawn on the GPU in the evaluation's own list (a copy
        // of the background and of the box, the same texels as the CPU scene), as a game renders its inputs right
        // before DLSS, instead of six CPU uploads with a wait each. Timed runs need it: the uploads leave the GPU idle
        // about 7 ms per frame, and the driver then lowers the clock about 35%.
        static const bool gpuScene = motionScene && std::getenv("D4R_HARNESS_GPU_SCENE") != nullptr && !rgba8 &&
                                     !mvRgba16 && !motionHighRes;
        if (gpuScene)
        {
            static ID3D12Resource *backgroundTextures[3] = {}, *boxTextures[3] = {};
            ID3D12Resource* targets[3] = {colorTexture, depthTexture, motionTexture};
            if (backgroundTextures[0] == nullptr)
            {
                const DXGI_FORMAT formats[3] = {DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R16G16_FLOAT};
                const std::vector<float> backgroundDepth(static_cast<size_t>(resourceWidth) * inHeight, 0.5f);
                const std::vector<uint16_t> backgroundMotion(static_cast<size_t>(motionWidth) * motionHeight * 2, 0);
                std::vector<uint16_t> boxColor(80 * 80 * 4), boxMotion(80 * 80 * 2);
                const std::vector<float> boxDepth(80 * 80, 0.2f);
                for (size_t pixel = 0; pixel < 80 * 80; ++pixel)
                {
                    boxColor[pixel * 4 + 0] = white;
                    boxColor[pixel * 4 + 1] = dark;
                    boxColor[pixel * 4 + 2] = dark;
                    boxColor[pixel * 4 + 3] = white;
                    boxMotion[pixel * 2 + 0] = 0xc400u;
                    boxMotion[pixel * 2 + 1] = 0;
                }
                const void* backgroundData[3] = {backgroundColor.data(), backgroundDepth.data(), backgroundMotion.data()};
                const UINT backgroundRows[3] = {resourceWidth * 8, resourceWidth * 4, motionWidth * 4};
                const void* boxData[3] = {boxColor.data(), boxDepth.data(), boxMotion.data()};
                const UINT boxRows[3] = {80 * 8, 80 * 4, 80 * 4};
                for (int i = 0; i < 3; ++i)
                {
                    D3D12_RESOURCE_DESC desc;
                    targets[i]->GetDesc(&desc);
                    backgroundTextures[i] = create_texture(static_cast<UINT>(desc.Width), desc.Height, formats[i], D3D12_RESOURCE_FLAG_NONE);
                    boxTextures[i] = create_texture(80, 80, formats[i], D3D12_RESOURCE_FLAG_NONE);
                    upload(backgroundTextures[i], backgroundData[i], backgroundRows[i], D3D12_RESOURCE_STATE_COPY_SOURCE);
                    upload(boxTextures[i], boxData[i], boxRows[i], D3D12_RESOURCE_STATE_COPY_SOURCE);
                }
            }
            const UINT left = 220u + 4u * static_cast<UINT>(frame - 1);
            for (int i = 0; i < 3; ++i)
            {
                barrier(targets[i], srv, D3D12_RESOURCE_STATE_COPY_DEST);
                g_list->CopyResource(targets[i], backgroundTextures[i]);
                if (left < inWidth && inHeight > 100)
                {
                    D3D12_TEXTURE_COPY_LOCATION destination = {}, source = {};
                    destination.pResource = targets[i];
                    destination.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                    source.pResource = boxTextures[i];
                    source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                    const D3D12_BOX box = {0, 0, 0, std::min(80u, inWidth - left), std::min(80u, inHeight - 100u), 1};
                    g_list->CopyTextureRegion(&destination, left, 100, 0, &source, &box);
                }
                barrier(targets[i], D3D12_RESOURCE_STATE_COPY_DEST, srv);
            }
        }
        else if (motionScene)
        {
            color = backgroundColor;
            std::fill(depth.begin(), depth.end(), 0.5f);
            std::fill(motion.begin(), motion.end(), 0);
            const UINT left = 220u + 4u * static_cast<UINT>(frame - 1);
            for (UINT py = 100; py < 180 && py < inHeight; ++py)
                for (UINT px = left; px < left + 80 && px < inWidth; ++px)
                {
                    const size_t pixel = static_cast<size_t>(py) * resourceWidth + px;
                    color[pixel * 4 + 0] = white;
                    color[pixel * 4 + 1] = dark;
                    color[pixel * 4 + 2] = dark;
                    color[pixel * 4 + 3] = white;
                    depth[pixel] = 0.2f;
                    const size_t motionPixel = static_cast<size_t>(py) * motionWidth + px;
                    motion[motionPixel * 2 + 0] = 0xc400u; // -4 render pixels: current position -> previous
                    motion[motionPixel * 2 + 1] = 0;
                }
            update_color();
            update_texture(depthTexture, depth.data(), resourceWidth * 4, srv);
            update_texture(motionTexture, motion_rows(motion.data()), motionRowBytes, srv);
        }
        if (replayDir != nullptr)
        {
            ReplayFrame replay;
            if (!load_replay_frame(replayDir, replayStart + static_cast<uint32_t>(frame - 1),
                                   color.size() * sizeof(uint16_t), depth.size() * sizeof(float),
                                   motion.size() * sizeof(uint16_t), replay))
                return 1;
            update_texture(colorTexture, replay.color.data(), resourceWidth * 8, srv);
            update_texture(depthTexture, replay.depth.data(), resourceWidth * 4, srv);
            update_texture(motionTexture, motion_rows(reinterpret_cast<const uint16_t*>(replay.motion.data())), motionRowBytes, srv);
            d4r_ngx_set_float(parameters, "Jitter.Offset.X", replay.jitterX);
            d4r_ngx_set_float(parameters, "Jitter.Offset.Y", replay.jitterY);
            d4r_ngx_set_float(parameters, "MV.Scale.X", replay.mvScaleX);
            d4r_ngx_set_float(parameters, "MV.Scale.Y", replay.mvScaleY);
            d4r_ngx_set_float(parameters, "Sharpness", replay.sharpness);
            d4r_ngx_set_float(parameters, "DLSS.Pre.Exposure", replay.preExposure);
            d4r_ngx_set_float(parameters, "DLSS.Exposure.Scale", replay.exposureScale);
            d4r_ngx_set_float(parameters, "FrameTimeDeltaInMsec", replay.frameTime);
            d4r_ngx_set_uint(parameters, "DLSS.Render.Subrect.Dimensions.Width", replay.renderWidth);
            d4r_ngx_set_uint(parameters, "DLSS.Render.Subrect.Dimensions.Height", replay.renderHeight);
            d4r_ngx_set_uint(parameters, "DLSS.Input.Color.Subrect.Base.X", replay.colorBaseX);
            d4r_ngx_set_uint(parameters, "DLSS.Input.Color.Subrect.Base.Y", replay.colorBaseY);
            d4r_ngx_set_uint(parameters, "DLSS.Input.Depth.Subrect.Base.X", replay.depthBaseX);
            d4r_ngx_set_uint(parameters, "DLSS.Input.Depth.Subrect.Base.Y", replay.depthBaseY);
            d4r_ngx_set_uint(parameters, "DLSS.Input.MV.Subrect.Base.X", replay.mvBaseX);
            d4r_ngx_set_uint(parameters, "DLSS.Input.MV.Subrect.Base.Y", replay.mvBaseY);
            d4r_ngx_set_int(parameters, "Reset", frame == 1 || replay.reset != 0 ? 1 : 0);
            // The indicator axes and the Output.Subrect origin, as the game set them: the origin is
            // only read at all when the feature was created with DLSS.Enable.Output.Subrects, and
            // both are set every frame rather than left at whatever the previous frame wrote.
            d4r_ngx_set_int(parameters, "DLSS.Indicator.Invert.X.Axis", replay.invertX);
            d4r_ngx_set_int(parameters, "DLSS.Indicator.Invert.Y.Axis", replay.invertY);
            d4r_ngx_set_uint(parameters, "DLSS.Output.Subrect.Base.X", replay.outputBaseX);
            d4r_ngx_set_uint(parameters, "DLSS.Output.Subrect.Base.Y", replay.outputBaseY);
            // The exposure texture the game actually bound this frame, with its own geometry and
            // its own contents. A capture claiming one but carrying no plane for it was already
            // refused above, so no substituted 1.0 can reach the denoiser here.
            if (replay.hasExposure != 0)
            {
                if (replayExposureTexture == nullptr || replayExposureWidth != replay.exposureWidth ||
                    replayExposureHeight != replay.exposureHeight)
                {
                    if (replayExposureTexture != nullptr)
                    {
                        replayExposureTexture->Release();
                        replayExposureTexture = nullptr;
                    }
                    replayExposureTexture = create_texture(replay.exposureWidth, replay.exposureHeight,
                                                            DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE);
                    if (replayExposureTexture == nullptr)
                    {
                        std::fprintf(stderr, "replay frame %u: the %ux%u exposure texture could not be created\n",
                                     replayStart + static_cast<uint32_t>(frame - 1), replay.exposureWidth,
                                     replay.exposureHeight);
                        return 1;
                    }
                    replayExposureWidth = replay.exposureWidth;
                    replayExposureHeight = replay.exposureHeight;
                    replayExposureUploaded = false;
                }
                if (!replayExposureUploaded)
                {
                    upload(replayExposureTexture, replay.exposure.data(), replayExposureWidth * 4, srv);
                    replayExposureUploaded = true;
                }
                else
                {
                    update_texture(replayExposureTexture, replay.exposure.data(), replayExposureWidth * 4, srv);
                }
                d4r_ngx_set_d3d12_resource(parameters, "ExposureTexture", replayExposureTexture);
            }
            else
            {
                // A game with AutoExposure binds no exposure texture; nothing is left bound.
                d4r_ngx_set_d3d12_resource(parameters, "ExposureTexture", nullptr);
            }

            // Ray Reconstruction: the guides the game bound this frame, in its own formats, plus
            // the settings, origins and camera matrices it gave them with. A capture without
            // them is refused rather than filled with synthetic planes - a denoiser handed
            // invented guides would produce a plausible image that matches nothing the game
            // rendered, which is the one outcome this replay exists to rule out.
            if (reconstruction)
            {
                const uint32_t replayFrame = replayStart + static_cast<uint32_t>(frame - 1);
                if (!load_replay_guides(replayDir, replayFrame, replay))
                    return 1;
                std::vector<std::string> bound;
                for (size_t guide = 0; guide < replay.guides.size(); ++guide)
                {
                    const ReplayGuide& captured = replay.guides[guide];
                    if (captured.sources.empty() || captured.publish.empty() || captured.texelBytes == 0 ||
                        captured.width == 0 || captured.height == 0)
                    {
                        std::fprintf(stderr, "replay frame %u: guide %zu has an incomplete descriptor\n",
                                     replayFrame, guide);
                        return 1;
                    }
                    // Keyed on the first name the caller registered it under, so the texture the
                    // game kept across frames is created once and only its contents are replaced.
                    ReplayTexture& texture = replayTextures[captured.sources.front()];
                    if (texture.resource == nullptr || texture.format != captured.format ||
                        texture.width != captured.width || texture.height != captured.height)
                    {
                        if (texture.resource != nullptr)
                        {
                            texture.resource->Release();
                            texture = {};
                        }
                        texture.resource = create_texture(captured.width, captured.height, captured.format,
                                                          D3D12_RESOURCE_FLAG_NONE);
                        if (texture.resource == nullptr)
                        {
                            std::fprintf(stderr, "replay frame %u: the %ux%u fmt=0x%x guide could not be created\n",
                                         replayFrame, captured.width, captured.height,
                                         static_cast<unsigned>(captured.format));
                            return 1;
                        }
                        texture.format = captured.format;
                        texture.width = captured.width;
                        texture.height = captured.height;
                        texture.uploaded = false;
                    }
                    const UINT rowBytes = captured.width * captured.texelBytes;
                    if (!texture.uploaded)
                    {
                        upload(texture.resource, captured.bytes.data(), rowBytes, srv);
                        texture.uploaded = true;
                    }
                    else
                    {
                        update_texture(texture.resource, captured.bytes.data(), rowBytes, srv);
                    }
                    for (const std::string& source : captured.sources)
                    {
                        d4r_ngx_set_d3d12_resource(parameters, source.c_str(), texture.resource);
                        bound.push_back(source);
                    }
                    if (frame == 1)
                        std::printf("replay guide %zu: %ux%u fmt=0x%x, %s as %s\n", guide, captured.width,
                                    captured.height, static_cast<unsigned>(captured.format),
                                    join_names(captured.sources).c_str(), join_names(captured.publish).c_str());
                }
                // A guide the game stopped registering is cleared: the parameter object outlives
                // the frame, so leaving its texture bound would hand the denoiser a guide the game
                // had already dropped, exactly as the shim clears the names it published before.
                for (const std::string& name : replayGuideNames)
                    if (std::find(bound.begin(), bound.end(), name) == bound.end())
                        d4r_ngx_set_d3d12_resource(parameters, name.c_str(), nullptr);
                replayGuideNames = bound;
                for (const auto& [name, value] : replay.scalars)
                    d4r_ngx_set_int(parameters, name.c_str(), value);
                for (const auto& [name, value] : replay.subrects)
                    d4r_ngx_set_uint(parameters, name.c_str(), value);
                if (replay.matrices.size() != replay.matrixPresent.size() || replay.matrices.size() > kReplayMatrices)
                {
                    std::fprintf(stderr, "replay frame %u: %zu camera matrices recorded, which this replay cannot hold\n",
                                 replayFrame, replay.matrices.size());
                    return 1;
                }
                // Copied into storage that lives for the whole run, because the parameter object
                // keeps the pointer until the next frame replaces it.
                for (size_t index = 0; index < replay.matrices.size(); ++index)
                {
                    replayMatrices[index] = replay.matrices[index].second;
                    d4r_ngx_set_void(parameters, replay.matrices[index].first.c_str(),
                                     replay.matrixPresent[index].second ? replayMatrices[index].data() : nullptr);
                }
            }
        }
        else if (temporal && !disoccScene && !rrGtScene)
            d4r_ngx_set_int(parameters, "Reset", forceReset || frame == 1 ? 1 : 0);
        // D4R_HARNESS_PRE_EXPOSURE / D4R_HARNESS_EXPOSURE_SCALE: non-neutral values, as games with their own
        // exposure pipeline pass them. A comma list gives one value per frame (the last repeats).
        auto scheduled = [frame](const char* list) {
            float value = 1.0f;
            const char* cursor = list;
            for (int index = 1; index <= frame; ++index)
            {
                char* end = nullptr;
                value = std::strtof(cursor, &end);
                if (*end != ',')
                    break;
                cursor = end + 1;
            }
            return value;
        };
        if (const char* value = std::getenv("D4R_HARNESS_PRE_EXPOSURE"))
            d4r_ngx_set_float(parameters, "DLSS.Pre.Exposure", scheduled(value));
        if (const char* value = std::getenv("D4R_HARNESS_EXPOSURE_SCALE"))
            d4r_ngx_set_float(parameters, "DLSS.Exposure.Scale", scheduled(value));
        // D4R_HARNESS_NGX_FLOATS="Name=value,Name=value": float evaluation parameters set on every frame after the
        // defaults (e.g. MV.Scale.X=2,FrameTimeDeltaInMsec=8), to see how NGX passes them on.
        if (const char* list = std::getenv("D4R_HARNESS_NGX_FLOATS"))
        {
            std::string entries(list);
            for (size_t start = 0; start < entries.size();)
            {
                const size_t end = std::min(entries.find(',', start), entries.size());
                const std::string entry = entries.substr(start, end - start);
                const size_t equals = entry.find('=');
                if (equals != std::string::npos)
                    d4r_ngx_set_float(parameters, entry.substr(0, equals).c_str(),
                                      std::strtof(entry.c_str() + equals + 1, nullptr));
                start = end + 1;
            }
        }
        // D4R_HARNESS_RR_MATRIX_STEP="32 numbers": added to D4R_HARNESS_RR_MATRICES' two matrices once per frame
        // (frame N uses base + (N - 1) * step), so the camera moves and turns between evaluations.
        if (const char* step = std::getenv("D4R_HARNESS_RR_MATRIX_STEP"); step != nullptr && reconstruction)
        {
            static const std::array<float, 16> baseView = worldToView, baseClip = viewToClip;
            const char* cursor = step;
            for (int m = 0; m < 2; ++m)
                for (int i = 0; i < 16; ++i)
                {
                    char* end = nullptr;
                    const float value = std::strtof(cursor, &end);
                    cursor = end != nullptr && *end != '\0' ? end + 1 : end;
                    (m == 0 ? worldToView : viewToClip)[i] =
                        (m == 0 ? baseView : baseClip)[i] + static_cast<float>(frame - 1) * value;
                }
        }
        // Change exposure after initial frames to exercise temporal/backend transitions.
        // CUDA supports this scale; the native K adapter currently accepts only a neutral scale.
        if (const char* changeFrame = std::getenv("D4R_HARNESS_EXPOSURE_CHANGE_FRAME"))
            if (frame == std::atoi(changeFrame))
                d4r_ngx_set_float(parameters, "DLSS.Exposure.Scale", 0.5f);
        // D4R_HARNESS_EXPOSURE_VALUES: the exposure texture's value on each frame (the last value repeats).
        if (!exposureSchedule.empty())
        {
            const float value = exposureSchedule[std::min(static_cast<size_t>(frame - 1), exposureSchedule.size() - 1)];
            const std::array<float, 4> rgba = {value, 0.25f, 0.5f, 0.75f};
            update_texture(exposureTexture, exposureRGBA32 ? static_cast<const void*>(rgba.data()) : static_cast<const void*>(&value),
                           exposureRGBA32 ? 16 : 4, srv);
        }
        if (!exposureRing.empty())
            d4r_ngx_set_d3d12_resource(parameters, "ExposureTexture",
                                       exposureRing[static_cast<size_t>(frame - 1) % exposureRing.size()]);
        const DWORD start = GetTickCount();
        LARGE_INTEGER counterStart, counterRecorded, counterEnd, counterFrequency;
        QueryPerformanceFrequency(&counterFrequency);
        QueryPerformanceCounter(&counterStart);
        // D4R_HARNESS_THRASH_MB=N: copy N MB between two private buffers ahead of the evaluation, as a game's
        // own rendering does, so DLSS starts with its weights and history evicted from L2 and Infinity Cache
        // instead of finding them warm from the previous back-to-back frame. D4R_HARNESS_THRASH_REPEAT=N: N times. The
        // GPU's clocks follow its load over some 50 ms: with less than that ahead, most frames of a replay (an RX 9070 XT
        // idles while the next one is read) run in a state 1.5 times slower. 16 x 1024 MB hold them up.
        static const UINT64 thrashBytes = std::getenv("D4R_HARNESS_THRASH_MB") != nullptr
            ? std::clamp<UINT64>(std::strtoull(std::getenv("D4R_HARNESS_THRASH_MB"), nullptr, 10), 0, 1024) << 20 : 0;
        static ID3D12Resource* thrashSource = nullptr;
        static ID3D12Resource* thrashTarget = nullptr;
        if (thrashBytes != 0 && thrashSource == nullptr)
        {
            thrashSource = create_buffer(D3D12_HEAP_TYPE_DEFAULT, thrashBytes, D3D12_RESOURCE_STATE_COMMON);
            thrashTarget = create_buffer(D3D12_HEAP_TYPE_DEFAULT, thrashBytes, D3D12_RESOURCE_STATE_COMMON);
        }
        if (thrashSource != nullptr && thrashTarget != nullptr)
        {
            static const char* const thrashRepeat = std::getenv("D4R_HARNESS_THRASH_REPEAT");
            for (int copy = 0; copy < (thrashRepeat != nullptr ? std::clamp(std::atoi(thrashRepeat), 1, 100) : 1); ++copy)
                g_list->CopyBufferRegion(thrashTarget, 0, thrashSource, 0, thrashBytes);
        }
        // D4R_HARNESS_GPU_TIMING=<file>: one "frame gpu_us" line per frame, from two queue timestamps written into the
        // game's list right before and right after EvaluateFeature. A list the shim splits records the second one into
        // its second part, so the figure covers everything the game's queue waits for: input copies, cross-queue
        // handoffs, the engine and the output copy.
        static const char* gpuTimingPath = std::getenv("D4R_HARNESS_GPU_TIMING");
        static ID3D12QueryHeap* timingHeap = nullptr;
        static ID3D12Resource* timingReadback = nullptr;
        if (gpuTimingPath != nullptr && timingHeap == nullptr)
        {
            D3D12_QUERY_HEAP_DESC heapDesc = {};
            heapDesc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
            heapDesc.Count = 2;
            if (!check(g_device->CreateQueryHeap(&heapDesc, __uuidof(ID3D12QueryHeap), reinterpret_cast<void**>(&timingHeap)), "CreateQueryHeap"))
                return 1;
            timingReadback = create_buffer(D3D12_HEAP_TYPE_READBACK, 16, D3D12_RESOURCE_STATE_COPY_DEST);
        }
        if (timingHeap != nullptr)
            g_list->EndQuery(timingHeap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
        stage_quiet("EvaluateFeature call (CPU, inside NGX)", frame);
        result = evaluate(g_list, feature, parameters, nullptr);
        if (timingHeap != nullptr)
        {
            g_list->EndQuery(timingHeap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            g_list->ResolveQueryData(timingHeap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, timingReadback, 0);
        }
        QueryPerformanceCounter(&counterRecorded);
        if (const char* delay = std::getenv("D4R_HARNESS_DELAY_SUBMIT_MS"))
            Sleep(static_cast<DWORD>(std::clamp(std::atoi(delay), 0, 4000)));
        stage_quiet("GPU execution (fence wait)", frame);
        submit_and_wait();
        QueryPerformanceCounter(&counterEnd);
        stage_quiet("frame readback/metrics", frame);
        double gpuUs = -1.0;
        if (timingHeap != nullptr)
        {
            UINT64 frequency = 0;
            g_queue->GetTimestampFrequency(&frequency);
            UINT64* stamps = nullptr;
            const D3D12_RANGE range = {0, 16};
            if (SUCCEEDED(timingReadback->Map(0, &range, reinterpret_cast<void**>(&stamps))))
            {
                if (frequency != 0 && stamps[1] >= stamps[0])
                    gpuUs = 1e6 * static_cast<double>(stamps[1] - stamps[0]) / static_cast<double>(frequency);
                const D3D12_RANGE none = {0, 0};
                timingReadback->Unmap(0, &none);
            }
            if (gpuUs >= 0.0)
                gpuFrameUs.push_back(gpuUs);
        }
        // The list holds only the evaluation, so the second figure is its whole cost when it is recorded into
        // the list (the engine backend): recording, submission, GPU execution and the fence.
        (void)start;
        std::printf("[%8.3fs] frame %d: EvaluateFeature -> 0x%08x (call %.0f us, call + submit + wait %.0f us, gpu %.1f us)\n",
                    elapsed_s(), frame, result,
                    1e6 * static_cast<double>(counterRecorded.QuadPart - counterStart.QuadPart) / counterFrequency.QuadPart,
                    1e6 * static_cast<double>(counterEnd.QuadPart - counterStart.QuadPart) / counterFrequency.QuadPart, gpuUs);
        // D4R_HARNESS_TIMING=<file>: one "frame call_us total_us start_us" line per frame.
        if (const char* timingPath = std::getenv("D4R_HARNESS_TIMING"))
            if (FILE* timingFile = std::fopen(timingPath, "a"))
            {
                std::fprintf(timingFile, "%d %.1f %.1f %.1f\n", frame,
                             1e6 * static_cast<double>(counterRecorded.QuadPart - counterStart.QuadPart) / counterFrequency.QuadPart,
                             1e6 * static_cast<double>(counterEnd.QuadPart - counterStart.QuadPart) / counterFrequency.QuadPart,
                             1e6 * static_cast<double>(counterStart.QuadPart) / counterFrequency.QuadPart);
                std::fclose(timingFile);
            }
        if (timingHeap != nullptr)
            if (FILE* timingFile = std::fopen(gpuTimingPath, "a"))
            {
                std::fprintf(timingFile, "%d %.2f\n", frame, gpuUs);
                std::fclose(timingFile);
            }
        // NGX rejecting an evaluation outright is reported here; only a failure raised later,
        // on the shim's worker, is invisible in this return value and shows up in the image.
        if (result != NGX_SUCCESS)
        {
            std::fprintf(stderr, "EvaluateFeature rejected frame %d: 0x%08x\n", frame, result);
            return 1;
        }
        Sleep(frameWaitMs); // let the CUDA worker finish before the next presentation
        if (qualityScene && !poleScene && !disoccScene && !rrGtScene && frame > frames - 17)
        {
            // Luma of the presented result vs the ground truth at this frame's
            // scroll position, and the frame-to-frame change of that error
            // (ideally 0; for a static scene it is the change of the output).
            const std::vector<uint8_t> raw = read_back(outputTexture, outputState, outWidth * 8);
            const uint16_t* halves = reinterpret_cast<const uint16_t*>(raw.data());
            const size_t pixels = static_cast<size_t>(outWidth) * outHeight;
            // The shim presents the previous evaluation's result (one frame of
            // pipeline latency), so compare with the truth of that frame.
            static const int presentedAge = std::getenv("D4R_HARNESS_QUALITY_AGE") != nullptr
                ? std::atoi(std::getenv("D4R_HARNESS_QUALITY_AGE")) : 1;
            const int shownFrame = frame - presentedAge;
            std::vector<float> error(pixels);
            double squared = 0.0, blindsSquared = 0.0;
            size_t blindsPixels = 0;
            for (size_t pixel = 0; pixel < pixels; ++pixel)
            {
                float value = 0.0f;
                for (int channel = 0; channel < 3; ++channel)
                    value += static_cast<float>(std::bit_cast<_Float16>(halves[pixel * 4 + channel]));
                const float luma = std::clamp(value / 3.0f, 0.0f, 1.0f);
                // Content coordinates: the screen pixel minus the scroll.
                const int cx = static_cast<int>(pixel % outWidth) - shownFrame * panX;
                const int cy = static_cast<int>(pixel / outWidth) - shownFrame * panY;
                const float target = truth[static_cast<size_t>(cy - canvasY0) * canvasWidth + (cx - canvasX0)];
                error[pixel] = luma - target;
                squared += static_cast<double>(error[pixel]) * error[pixel];
                const float u = static_cast<float>(cx) / outWidth;
                const float v = static_cast<float>(cy) / outHeight;
                if (u > 0.05f && u < 0.45f && v > 0.1f && v < 0.9f)
                {
                    blindsSquared += static_cast<double>(error[pixel]) * error[pixel];
                    ++blindsPixels;
                }
            }
            if (quality_hdr())
            {
                // Scene-referred metrics: unclamped luma per region, its energy against the truth's, and the
                // error and frame-to-frame change after a Reinhard tone map x / (1 + x) (what a display shows).
                double outSum[5] = {}, truthSum[5] = {}, tmSquared[5] = {};
                size_t count[5] = {};
                double tmChange = 0.0;
                static std::vector<float> previousTm;
                std::vector<float> tm(pixels);
                for (size_t pixel = 0; pixel < pixels; ++pixel)
                {
                    float value = 0.0f;
                    for (int channel = 0; channel < 3; ++channel)
                        value += static_cast<float>(std::bit_cast<_Float16>(halves[pixel * 4 + channel]));
                    float luma = std::max(value / 3.0f, 0.0f);
                    if (quality_hdr_mode() == 2) { const float c = std::min(luma, 0.999f); luma = c / (1.0f - c); }
                    const int cx = static_cast<int>(pixel % outWidth) - shownFrame * panX;
                    const int cy = static_cast<int>(pixel / outWidth) - shownFrame * panY;
                    const float target = truth[static_cast<size_t>(cy - canvasY0) * canvasWidth + (cx - canvasX0)];
                    const int region = quality_hdr_region(static_cast<float>(cx) / outWidth, static_cast<float>(cy) / outHeight);
                    const int slot = region < 0 ? 4 : region;
                    tm[pixel] = luma / (1.0f + luma) - target / (1.0f + target);
                    outSum[slot] += luma; truthSum[slot] += target;
                    tmSquared[slot] += static_cast<double>(tm[pixel]) * tm[pixel]; ++count[slot];
                    if (!previousTm.empty())
                        tmChange += std::fabs(tm[pixel] - previousTm[pixel]);
                }
                if (!previousTm.empty())
                    tmChange /= static_cast<double>(pixels);
                const bool haveChange = !previousTm.empty();
                previousTm = tm;
                static double accRatio[5], accPsnr[5], accFlicker;
                static int accFrames, accFlickerFrames;
                FILE* hdrReport = std::fopen(std::getenv("D4R_HARNESS_QUALITY_SCENE"), "a");
                if (hdrReport == nullptr)
                    hdrReport = stdout;
                std::fprintf(hdrReport, "HDRQ frame=%d", frame);
                static const char* names[5] = {"sparkle", "neon", "blinds", "gradient", "bg"};
                for (int r = 0; r < 5; ++r)
                {
                    const double ratio = truthSum[r] > 0.0 ? outSum[r] / truthSum[r] : 0.0;
                    const double psnr = 10.0 * std::log10(1.0 / std::max(tmSquared[r] / std::max<size_t>(count[r], 1), 1e-12));
                    accRatio[r] += ratio; accPsnr[r] += psnr;
                    std::fprintf(hdrReport, " %s_energy=%.4f %s_tm_psnr=%.2f", names[r], ratio, names[r], psnr);
                }
                ++accFrames;
                if (haveChange) { accFlicker += tmChange; ++accFlickerFrames; }
                std::fprintf(hdrReport, " tm_flicker=%.5f\n", tmChange);
                if (frame == frames)
                {
                    std::fprintf(hdrReport, "HDRQ summary");
                    for (int r = 0; r < 5; ++r)
                        std::fprintf(hdrReport, " %s_energy=%.4f %s_tm_psnr=%.2f", names[r], accRatio[r] / accFrames, names[r], accPsnr[r] / accFrames);
                    std::fprintf(hdrReport, " tm_flicker=%.5f\n", accFlickerFrames ? accFlicker / accFlickerFrames : 0.0);
                }
                if (hdrReport != stdout)
                    std::fclose(hdrReport);
            }
            double change = 0.0;
            if (!previousError.empty())
            {
                for (size_t pixel = 0; pixel < pixels; ++pixel)
                    change += std::fabs(error[pixel] - previousError[pixel]);
                change /= static_cast<double>(pixels);
                flickerSum += change;
                ++flickerFrames;
            }
            previousError = error;
            if (const char* dump = std::getenv("D4R_HARNESS_QUALITY_DUMP"))
            {
                // Every measured frame's raw RGBA16F output, for crops and videos.
                char path[MAX_PATH];
                std::snprintf(path, sizeof(path), "%s.%03d", dump, frame);
                if (FILE* file = std::fopen(path, "wb"))
                {
                    std::fwrite(raw.data(), 1, raw.size(), file);
                    std::fclose(file);
                }
            }
            FILE* report = std::fopen(std::getenv("D4R_HARNESS_QUALITY_SCENE"), "a");
            if (report == nullptr)
                report = stdout;
            std::fprintf(report, "QUALITY frame=%d psnr=%.2f blinds_psnr=%.2f flicker=%.5f\n", frame,
                        10.0 * std::log10(1.0 / (squared / pixels)),
                        10.0 * std::log10(1.0 / (blindsSquared / blindsPixels)), change);
            if (frame == frames)
            {
                std::fprintf(report, "QUALITY summary psnr=%.2f blinds_psnr=%.2f mean_flicker=%.5f\n",
                             10.0 * std::log10(1.0 / (squared / pixels)),
                             10.0 * std::log10(1.0 / (blindsSquared / blindsPixels)),
                             flickerFrames != 0 ? flickerSum / flickerFrames : 0.0);
                std::vector<float> diagOut(pixels), diagGt(pixels);
                for (size_t pixel = 0; pixel < pixels; ++pixel)
                {
                    float value = 0.0f;
                    for (int channel = 0; channel < 3; ++channel)
                        value += static_cast<float>(std::bit_cast<_Float16>(halves[pixel * 4 + channel]));
                    float luma = std::max(value / 3.0f, 0.0f);
                    if (quality_hdr_mode() == 2) { const float c = std::min(luma, 0.999f); luma = c / (1.0f - c); }
                    const int cx = static_cast<int>(pixel % outWidth) - shownFrame * panX;
                    const int cy = static_cast<int>(pixel / outWidth) - shownFrame * panY;
                    const float target = truth[static_cast<size_t>(cy - canvasY0) * canvasWidth + (cx - canvasX0)];
                    diagOut[pixel] = quality_hdr() ? (luma / (1.0f + luma)) : std::clamp(luma, 0.0f, 1.0f);
                    diagGt[pixel]  = quality_hdr() ? (target / (1.0f + target)) : std::clamp(target, 0.0f, 1.0f);
                }
                if (report != stdout) { std::fclose(report); report = stdout; }
                emit_quality_diag(diagOut, diagGt, outWidth, outHeight, std::getenv("D4R_HARNESS_QUALITY_SCENE"),
                                  quality_hdr() ? "sr_hdr_tm" : "sr_luma");
            }
            if (frame == frames && stressEdge)
                evaluate_stress_edge(halves, outWidth, outHeight, inWidth, inHeight, &truth,
                                     canvasWidth, canvasX0, canvasY0, shownFrame * panX, shownFrame * panY,
                                     std::getenv("D4R_HARNESS_QUALITY_SCENE"), frame);
            if (report != stdout)
                std::fclose(report);
        }
        if (disoccScene && (frame >= 4 || frame == disoccCutFrame))
        {
            const std::vector<uint8_t> raw = read_back(outputTexture, outputState, outWidth * 8);
            const uint16_t* halves = reinterpret_cast<const uint16_t*>(raw.data());
            const DisoccBox box = disocc_box_at(frame, outWidth, outHeight, disoccCutFrame);
            const bool isCut = frame == disoccCutFrame;
            // Trailing disocclusion strip just vacated by the moving occluder
            const float stripX0 = box.vx > 0.0f ? (box.x0 - box.vx) : box.x1;
            const float stripX1 = box.vx > 0.0f ? box.x0 : (box.x1 - box.vx);
            double frameSq = 0.0, stripSq = 0.0, flk = 0.0;
            size_t frameN = 0, stripN = 0, flkN = 0, nf = 0;
            std::vector<float> curBgErr(static_cast<size_t>(outWidth) * outHeight, 0.0f);
            for (UINT y = 0; y < outHeight; ++y)
                for (UINT x = 0; x < outWidth; ++x)
                {
                    const size_t idx = static_cast<size_t>(y) * outWidth + x;
                    float sum = 0.0f;
                    bool finitePx = true;
                    for (int c = 0; c < 3; ++c)
                    {
                        const float v = static_cast<float>(std::bit_cast<_Float16>(halves[idx * 4 + c]));
                        if (!std::isfinite(v)) { ++nf; finitePx = false; }
                        else sum += v;
                    }
                    if (!finitePx) continue;
                    const float luma = std::clamp(sum / 3.0f, 0.0f, 1.0f);
                    float gt = 0.0f;
                    for (int sy = 0; sy < 4; ++sy)
                        for (int sx = 0; sx < 4; ++sx)
                            gt += disocc_scene_sample(x + (sx + 0.5f) * 0.25f, y + (sy + 0.5f) * 0.25f, outWidth, outHeight, box);
                    gt *= (1.0f / 16.0f);
                    const float err = luma - gt;
                    frameSq += static_cast<double>(err) * err;
                    ++frameN;
                    const bool inOcc = (x + 0.5f) >= box.x0 && (x + 0.5f) < box.x1 && (y + 0.5f) >= box.y0 && (y + 0.5f) < box.y1;
                    if (!isCut && !inOcc && (x + 0.5f) >= stripX0 && (x + 0.5f) < stripX1 && (y + 0.5f) >= box.y0 && (y + 0.5f) < box.y1)
                    {
                        stripSq += static_cast<double>(err) * err;
                        ++stripN;
                    }
                    curBgErr[idx] = inOcc ? 0.0f : err;
                    if (!isCut && !inOcc && !disoccPrevBgErr.empty())
                    {
                        flk += std::fabs(err - disoccPrevBgErr[idx]);
                        ++flkN;
                    }
                }
            disoccNonFinite += nf;
            const double framePsnr = frameN ? 10.0 * std::log10(1.0 / std::max(frameSq / frameN, 1e-12)) : -1.0;
            if (isCut)
            {
                disoccCutPsnr = framePsnr;
                disoccPrevBgErr.clear();
            }
            else
            {
                disoccGtSqSum += frameSq; disoccGtCount += frameN;
                disoccStripSqSum += stripSq; disoccStripCount += stripN;
                if (flkN) { disoccFlickerSum += flk / static_cast<double>(flkN); ++disoccFlickerFrames; }
                disoccPrevBgErr = std::move(curBgErr);
            }
            if (frame == frames)
            {
                const double avgGt = disoccGtCount ? 10.0 * std::log10(1.0 / std::max(disoccGtSqSum / disoccGtCount, 1e-12)) : -1.0;
                const double avgStrip = disoccStripCount ? 10.0 * std::log10(1.0 / std::max(disoccStripSqSum / disoccStripCount, 1e-12)) : -1.0;
                const double avgFlk = disoccFlickerFrames ? disoccFlickerSum / disoccFlickerFrames : 0.0;
                const char* rpath = std::getenv("D4R_HARNESS_QUALITY_SCENE");
                FILE* out = (rpath && *rpath) ? std::fopen(rpath, "a") : stdout;
                if (!out) out = stdout;
                std::fprintf(out, "DISOCC summary gt_psnr=%.2f disocc_psnr=%.2f cut_psnr=%.2f flicker=%.5f nonfinite=%zu\n",
                             avgGt, avgStrip, disoccCutPsnr, avgFlk, disoccNonFinite);
                if (out != stdout) std::fclose(out);
                if (stressEdge)
                    evaluate_stress_edge(halves, outWidth, outHeight, inWidth, inHeight, nullptr, 0, 0, 0, 0, 0, rpath, frame);
            }
        }
        if (rrGtScene && (frame == rrCutFrame - 1 || frame == rrCutFrame || frame == rrCutFrame + 1 ||
                          frame == frames - 1 || frame == frames))
        {
            const std::vector<uint8_t> raw = read_back(outputTexture, outputState, outWidth * 8);
            const uint16_t* halves = reinterpret_cast<const uint16_t*>(raw.data());
            const d4r_rr_scene::Camera cam = rr_camera_at(frame);
            const bool resetNow = frame == 1 || frame == rrCutFrame;
            d4r_rr_scene::render(rrTruth, outWidth, outHeight, cam, cam, rrOutProj,
                                 static_cast<uint32_t>(frame - 1), 0.0f, 0.0f, true, resetNow);
            const size_t pixels = static_cast<size_t>(outWidth) * outHeight;
            std::vector<float> curTm(pixels * 3, 0.0f);
            double errSq = 0.0, reflSq = 0.0, detailSq = 0.0, darkSq = 0.0, hdrSq = 0.0, movingSq = 0.0, noisySq = 0.0, flk = 0.0;
            size_t n = 0, reflN = 0, detailN = 0, darkN = 0, hdrN = 0, movingN = 0, nf = 0;
            for (UINT y = 0; y < outHeight; ++y)
                for (UINT x = 0; x < outWidth; ++x)
                {
                    const size_t i = static_cast<size_t>(y) * outWidth + x;
                    const size_t s = static_cast<size_t>(y * inHeight / outHeight) * inWidth + (x * inWidth / outWidth);
                    const d4r_rr_scene::V3 t = rrTruth.colorClean[i];
                    const float tv[3] = {t.x, t.y, t.z};
                    const uint8_t reg = rrTruth.regionMask[i];
                    const bool isRefl = (reg & d4r_rr_scene::kRegRefl) != 0;
                    const bool isDetail = (reg & d4r_rr_scene::kRegDetail) != 0;
                    const bool isDark = (reg & d4r_rr_scene::kRegDark) != 0;
                    const bool isHdr = (reg & d4r_rr_scene::kRegHdr) != 0;
                    const bool isMoving = (reg & d4r_rr_scene::kRegMoving) != 0;
                    for (int c = 0; c < 3; ++c)
                    {
                        const float v = static_cast<float>(std::bit_cast<_Float16>(halves[i * 4 + c]));
                        const float ttm = tv[c] / (1.0f + std::max(0.0f, tv[c]));
                        const float nv = std::max(0.0f, d4r_rr_scene::from_half(rrScene.color[s * 4 + c]));
                        const double nd = nv / (1.0f + nv) - ttm;
                        noisySq += nd * nd;
                        if (!std::isfinite(v)) { ++nf; continue; }
                        const float otm = std::max(0.0f, v) / (1.0f + std::max(0.0f, v));
                        curTm[i * 3 + c] = otm - ttm;
                        const double d = static_cast<double>(otm - ttm);
                        errSq += d * d;
                        ++n;
                        if (isRefl)   { reflSq += d * d; ++reflN; }
                        if (isDetail) { detailSq += d * d; ++detailN; }
                        if (isDark)   { darkSq += d * d; ++darkN; }
                        if (isHdr)    { hdrSq += d * d; ++hdrN; }
                        if (isMoving) { movingSq += d * d; ++movingN; }
                        if (!rrPrevTm.empty() && frame != rrCutFrame)
                            flk += std::fabs(curTm[i * 3 + c] - rrPrevTm[i * 3 + c]);
                    }
                }
            rrNonFiniteTotal += nf;
            auto to_psnr = [](double sq, size_t cnt) {
                return cnt ? 10.0 * std::log10(1.0 / std::max(sq / cnt, 1e-12)) : -1.0;
            };
            const double rmse = n ? std::sqrt(errSq / n) : 1.0;
            const double nrmse = std::sqrt(noisySq / (3.0 * pixels));
            const double psnr = to_psnr(errSq, n);
            const double npsnr = to_psnr(noisySq, 3 * pixels);
            if (!rrPrevTm.empty() && frame != rrCutFrame)
            {
                rrFlickerSum += flk / (3.0 * pixels);
                ++rrFlickerFrames;
            }
            rrPrevTm = std::move(curTm);
            if (frame == rrCutFrame - 1) rrPreCutPsnr = psnr;
            if (frame == rrCutFrame)     rrAtCutPsnr = psnr;
            if (frame == frames)
            {
                rrFinalPsnr = psnr; rrNoisyPsnr = npsnr;
                rrReflPsnr = to_psnr(reflSq, reflN);
                rrDetailPsnr = to_psnr(detailSq, detailN);
                rrDarkPsnr = to_psnr(darkSq, darkN);
                rrHdrPsnr = to_psnr(hdrSq, hdrN);
                rrMovingPsnr = to_psnr(movingSq, movingN);
                rrFinalRmse = rmse; rrNoisyRmse = nrmse;
                const char* rpath = std::getenv("D4R_HARNESS_QUALITY_SCENE");
                FILE* out = (rpath && *rpath) ? std::fopen(rpath, "a") : stdout;
                if (!out) out = stdout;
                std::fprintf(out, "RRGT summary pre_cut_psnr=%.2f at_cut_psnr=%.2f final_psnr=%.2f noisy_psnr=%.2f gain_db=%.2f "
                                  "refl_psnr=%.2f detail_psnr=%.2f dark_psnr=%.2f hdr_psnr=%.2f moving_psnr=%.2f "
                                  "tm_rmse=%.5f noisy_rmse=%.5f flicker=%.5f nonfinite=%zu\n",
                             rrPreCutPsnr, rrAtCutPsnr, rrFinalPsnr, rrNoisyPsnr, rrFinalPsnr - rrNoisyPsnr,
                             rrReflPsnr, rrDetailPsnr, rrDarkPsnr, rrHdrPsnr, rrMovingPsnr,
                             rrFinalRmse, rrNoisyRmse,
                             rrFlickerFrames ? rrFlickerSum / rrFlickerFrames : 0.0, rrNonFiniteTotal);
                if (out != stdout) std::fclose(out);
                std::vector<float> diagOut(pixels, 0.0f), diagGt(pixels, 0.0f);
                for (size_t i = 0; i < pixels; ++i)
                {
                    const d4r_rr_scene::V3 t = rrTruth.colorClean[i];
                    const float gtL = std::max(0.0f, (t.x + t.y + t.z) / 3.0f);
                    float oL = 0.0f;
                    for (int c = 0; c < 3; ++c)
                    {
                        const float v = static_cast<float>(std::bit_cast<_Float16>(halves[i * 4 + c]));
                        if (std::isfinite(v)) oL += std::max(0.0f, v);
                    }
                    oL /= 3.0f;
                    diagOut[i] = oL / (1.0f + oL);
                    diagGt[i]  = gtL / (1.0f + gtL);
                }
                emit_quality_diag(diagOut, diagGt, outWidth, outHeight, rpath, "rr_tm");
                if (stressEdge)
                    evaluate_stress_edge(halves, outWidth, outHeight, inWidth, inHeight, nullptr, 0, 0, 0, 0, 0, rpath, frame);
            }
        }
        if (stressEdge && !qualityScene && !disoccScene && !rrGtScene && frame == frames)
        {
            const std::vector<uint8_t> raw = read_back(outputTexture, outputState, outWidth * 8);
            const uint16_t* halves = reinterpret_cast<const uint16_t*>(raw.data());
            evaluate_stress_edge(halves, outWidth, outHeight, inWidth, inHeight, nullptr, 0, 0, 0, 0, 0,
                                 std::getenv("D4R_HARNESS_QUALITY_SCENE"), frame);
        }
        // D4R_HARNESS_SAVE_FRAME_EVERY=N: save frame 1 and every Nth frame (a reference that keeps the temporal
        // trajectory without every frame's bytes). The last frame is the output file itself, so it is not repeated.
        static const int saveEvery = std::getenv("D4R_HARNESS_SAVE_FRAME_EVERY") != nullptr
            ? std::max(1, std::atoi(std::getenv("D4R_HARNESS_SAVE_FRAME_EVERY"))) : 0;
        if (saveFrames || (saveEvery > 0 && frame != frames && (frame == 1 || frame % saveEvery == 0)))
        {
            const std::vector<uint8_t> frameOutput =
                read_back(outputTexture, outputState, outWidth * (rgba8 ? 4 : packed ? packedTexel : 8));
            const std::string framePath = std::string(argv[2]) + ".frame" + std::to_string(frame);
            if (FILE* frameFile = std::fopen(framePath.c_str(), "wb"))
            {
                std::fwrite(frameOutput.data(), 1, frameOutput.size(), frameFile);
                std::fclose(frameFile);
            }
        }
        // The alpha the denoiser produced for this frame, so a host and a GPU guide run can be
        // compared frame by frame and not only on the last one.
        if (saveFrames && alphaScenario)
        {
            const std::vector<uint8_t> alphaFrame = read_alpha(alphaOutput, alphaFormat, alphaWidth, alphaHeight);
            const std::string alphaPath = std::string(argv[2]) + ".alpha" + std::to_string(frame);
            if (FILE* alphaFile = std::fopen(alphaPath.c_str(), "wb"))
            {
                std::fwrite(alphaFrame.data(), 1, alphaFrame.size(), alphaFile);
                std::fclose(alphaFile);
            }
        }
    }

    stage("frame loop done");
    if (!gpuFrameUs.empty())
    {
        // Steady state: the first frames (feature warm-up, clocks ramping) are left out when there are enough.
        std::vector<double> steady(gpuFrameUs.begin() + (gpuFrameUs.size() > 10 ? std::min<size_t>(10, gpuFrameUs.size() / 3) : 0),
                                   gpuFrameUs.end());
        std::sort(steady.begin(), steady.end());
        double sum = 0.0;
        for (double value : steady) sum += value;
        std::printf("GPU timing: first %.1f us, steady median %.1f us, mean %.1f us, min %.1f us, max %.1f us over %zu frames\n",
                    gpuFrameUs.front(), steady[steady.size() / 2], sum / steady.size(), steady.front(), steady.back(), steady.size());
    }
    report_vram("after frames");
    const std::vector<uint8_t> output = read_back(outputTexture, outputState,
                                                  outWidth * (rgba8 ? 4 : packed ? packedTexel : 8));
    FILE* file = std::fopen(argv[2], "wb");
    if (file != nullptr)
    {
        std::fwrite(output.data(), 1, output.size(), file);
        std::fclose(file);
    }
    size_t nonzero = 0;
    for (uint8_t value : output)
        nonzero += value != 0;
    std::printf("output read back: %zu of %zu bytes nonzero, written to %s\n", nonzero, output.size(), argv[2]);
    // Two reset evaluations with identical colour and depth, perturbing only the
    // left-half guides, check that guide changes affect the rendered scene.
    // Transformer attention can spread the response beyond the changed half;
    // exact plane identity and layout are checked separately by VRAM verification.
    if (reconstruction && std::getenv("D4R_HARNESS_RR_GUIDE_PROBE") != nullptr)
    {
        auto evaluate_reset_once = [&]() {
            d4r_ngx_set_int(parameters, "Reset", 1);
            const NgxResult evaluated = evaluate(g_list, feature, parameters, nullptr);
            submit_and_wait();
            Sleep(frameWaitMs);
            return evaluated;
        };
        fill_guide_planes(guides, guideSpecs, guideData, resourceWidth, inHeight, 0, true, srv);
        if (evaluate_reset_once() != NGX_SUCCESS)
        {
            std::fprintf(stderr, "Guide probe: the baseline evaluation was refused\n");
            return 1;
        }
        const std::vector<uint8_t> baseline =
            read_back(outputTexture, outputState, outWidth * (rgba8 ? 4 : 8));
        fill_guide_planes(guides, guideSpecs, guideData, resourceWidth, inHeight, 0, true, srv, 0.4f);
        if (evaluate_reset_once() != NGX_SUCCESS)
        {
            std::fprintf(stderr, "Guide probe: the left-half evaluation was refused\n");
            return 1;
        }
        const std::vector<uint8_t> shifted =
            read_back(outputTexture, outputState, outWidth * (rgba8 ? 4 : 8));
        const size_t texel = rgba8 ? 4u : 8u;
        double left = 0.0, right = 0.0;
        size_t leftCount = 0, rightCount = 0, nonfinite = 0;
        for (UINT y = 0; y < outHeight; ++y)
            for (UINT x = 0; x < outWidth; ++x)
            {
                const size_t pixel = (static_cast<size_t>(y) * outWidth + x) * texel;
                const float first = luma_of(baseline.data() + pixel, rgba8);
                const float second = luma_of(shifted.data() + pixel, rgba8);
                nonfinite += !std::isfinite(first) || !std::isfinite(second);
                const double delta = std::fabs(static_cast<double>(first) - static_cast<double>(second));
                if (x < outWidth / 2)
                {
                    left += delta;
                    ++leftCount;
                }
                else
                {
                    right += delta;
                    ++rightCount;
                }
            }
        const double leftMean = leftCount ? left / leftCount : 0.0;
        const double rightMean = rightCount ? right / rightCount : 0.0;
        auto report_probe = [&](FILE* report) {
            std::fprintf(report, "Guide probe: left-half mean |delta| %.6f, right-half %.6f, ratio %.4f, "
                         "nonfinite %zu\n",
                         leftMean, rightMean, leftMean > 0.0 ? rightMean / leftMean : 0.0, nonfinite);
        };
        report_probe(stdout);
        const std::string probePath = std::string(argv[2]) + ".probe.txt";
        if (FILE* report = std::fopen(probePath.c_str(), "w"))
        {
            report_probe(report);
            std::fclose(report);
        }
        // Require a visible response, not locality: transformer attention can
        // legitimately change both halves even when only one guide half changes.
        if (!(leftMean + rightMean > 0.002) || nonfinite != 0)
        {
            std::fprintf(stderr,
                         "Ray Reconstruction guide changes did not affect the rendered image: "
                         "left-half mean |delta| %.6f, right-half %.6f\n",
                         leftMean, rightMean);
            return 1;
        }
    }
    // The shim queues each evaluation on its own worker, so a failure inside the denoiser is
    // invisible in this thread's EvaluateFeature return value: the frame is accepted and the
    // output texture is simply never written. The image is the only observable. On the static
    // scene the denoiser reconstructs, so the output must carry that scene's structure:
    // compare block-averaged luma against the same average of the input. Averaging first makes
    // this about scene structure rather than per-pixel detail a denoiser is free to change. An
    // untouched output buffer (the initial fill) has no variance and cannot correlate.
    // Temporal scenes move content between the input and the frame presented, and replay
    // frames come from a capture, so neither is checked here.
    if (reconstruction && !rgba8 && replayDir == nullptr && !motionScene && !jitterScene && !qualityScene)
    {
        const uint16_t* const halves = reinterpret_cast<const uint16_t*>(output.data());
        constexpr UINT block = 8;
        const UINT blocksX = (outWidth + block - 1) / block, blocksY = (outHeight + block - 1) / block;
        std::vector<double> outBlocks, inBlocks;
        outBlocks.reserve(static_cast<size_t>(blocksX) * blocksY);
        inBlocks.reserve(static_cast<size_t>(blocksX) * blocksY);
        for (UINT by = 0; by < blocksY; ++by)
            for (UINT bx = 0; bx < blocksX; ++bx)
            {
                double outSum = 0.0, inSum = 0.0;
                size_t count = 0;
                for (UINT y = by * block; y < std::min(by * block + block, outHeight); ++y)
                    for (UINT x = bx * block; x < std::min(bx * block + block, outWidth); ++x)
                    {
                        const size_t outPixel = (static_cast<size_t>(y) * outWidth + x) * 4;
                        // The same output block mapped back onto the render grid: the denoiser
                        // upsamples exactly this scene, so no filter assumption is needed.
                        const UINT sourceY = static_cast<UINT>(static_cast<uint64_t>(y) * inHeight / outHeight);
                        const UINT sourceX = static_cast<UINT>(static_cast<uint64_t>(x) * inWidth / outWidth);
                        const size_t inPixel = (static_cast<size_t>(sourceY) * resourceWidth + sourceX) * 4;
                        for (int channel = 0; channel < 3; ++channel)
                        {
                            outSum += static_cast<double>(std::bit_cast<_Float16>(halves[outPixel + channel]));
                            inSum += static_cast<double>(std::bit_cast<_Float16>(color[inPixel + channel]));
                        }
                        ++count;
                    }
                outBlocks.push_back(outSum / (3.0 * static_cast<double>(count)));
                inBlocks.push_back(inSum / (3.0 * static_cast<double>(count)));
            }
        const double n = static_cast<double>(outBlocks.size());
        double sumOut = 0.0, sumIn = 0.0, sumOutOut = 0.0, sumInIn = 0.0, sumProduct = 0.0;
        for (size_t index = 0; index < outBlocks.size(); ++index)
        {
            sumOut += outBlocks[index];
            sumIn += inBlocks[index];
            sumOutOut += outBlocks[index] * outBlocks[index];
            sumInIn += inBlocks[index] * inBlocks[index];
            sumProduct += outBlocks[index] * inBlocks[index];
        }
        const double outVariance = sumOutOut - sumOut * sumOut / n;
        const double inVariance = sumInIn - sumIn * sumIn / n;
        const double correlation = (sumProduct - sumOut * sumIn / n) /
                                   (std::sqrt(outVariance) * std::sqrt(inVariance));
        std::printf("RR output block correlation with the input scene: %.6f over %zu blocks "
                    "(mean luma %.6f vs %.6f)\n",
                    correlation, outBlocks.size(), sumOut / n, sumIn / n);
        // A scene-structure floor, not a quality comparison with NVIDIA output. Unwritten
        // output has zero variance and produces NaN here; nonfinite or unrelated output also
        // fails. Denoising may change individual pixels without losing the scene's structure.
        if (!(correlation >= 0.5))
        {
            std::fprintf(stderr,
                         "Ray Reconstruction produced no usable image: block correlation with the "
                         "input scene is %.6f (unwritten, unrelated, or nonfinite output)\n",
                         correlation);
            return 1;
        }
    }
    if (alphaScenario)
    {
        const std::vector<uint8_t> raw = read_alpha(alphaOutput, alphaFormat, alphaWidth, alphaHeight);
        const float* values = reinterpret_cast<const float*>(raw.data());
        size_t invalid = 0, overwritten = 0, leftCount = 0, rightCount = 0;
        double left = 0, right = 0;
        for (UINT y = 0; y < alphaHeight; ++y)
            for (UINT x = 0; x < alphaWidth; ++x)
            {
                const float value = values[static_cast<size_t>(y) * alphaWidth + x];
                const bool inside = x >= alphaBaseX && x < alphaBaseX + outWidth &&
                                    y >= alphaBaseY && y < alphaBaseY + outHeight;
                if (!inside)
                {
                    overwritten += value != alphaSentinel;
                    continue;
                }
                invalid += !std::isfinite(value) || value < -0.001f || value > 1.001f;
                const UINT localX = x - alphaBaseX;
                if (localX < outWidth / 4)
                {
                    left += value;
                    ++leftCount;
                }
                if (localX >= outWidth * 3 / 4)
                {
                    right += value;
                    ++rightCount;
                }
            }
        const double leftMean = leftCount ? left / leftCount : 0;
        const double rightMean = rightCount ? right / rightCount : 0;
        std::printf("RR alpha: invalid=%zu outside-overwritten=%zu left=%.6f right=%.6f\n",
                    invalid, overwritten, leftMean, rightMean);
        if (FILE* alphaFile = std::fopen((std::string(argv[2]) + ".alpha.raw").c_str(), "wb"))
        {
            std::fwrite(raw.data(), 1, raw.size(), alphaFile);
            std::fclose(alphaFile);
        }
        if (invalid || overwritten || !leftCount || !rightCount || !(rightMean - leftMean > 0.1))
        {
            std::fprintf(stderr, "RR alpha coverage or subrect preservation failed\n");
            return 1;
        }
    }

    if (std::getenv("D4R_HARNESS_DISCARD_EVALUATION") != nullptr)
    {
        const NgxResult queued = evaluate(g_list, feature, parameters, nullptr);
        const ULONGLONG start = GetTickCount64();
        const NgxResult retired = release(feature);
        feature = nullptr;
        if (queued != NGX_SUCCESS || retired != NGX_SUCCESS || GetTickCount64() - start > 2000)
        {
            std::fprintf(stderr, "DISCARD evaluation release failed or blocked\n");
            return 1;
        }
        g_list->Close();
        g_allocator->Reset();
        g_list->Reset(g_allocator, nullptr);
        result = createFeature(g_list, featureId, parameters, &feature);
        if (result != NGX_SUCCESS) return 1;
        lifecycle_report("DISCARD evaluation: release completed without submitting inputs");
    }

    // D4R_HARNESS_RECREATE=N: N more release/create cycles at alternating render sizes (as when a game's DLSS
    // quality setting changes), a few evaluations each, logging this process's VRAM to find leaks per cycle.
    const int recreateCycles = std::getenv("D4R_HARNESS_RECREATE") != nullptr ? std::atoi(std::getenv("D4R_HARNESS_RECREATE")) : 0;
    const bool verifyRecreation = std::getenv("D4R_HARNESS_VERIFY_RECREATION") != nullptr;
    std::vector<uint8_t> recreationReference[2];
    for (int cycle = 1; cycle <= recreateCycles; ++cycle)
    {
        if (release(feature) != NGX_SUCCESS) return 1;
        feature = nullptr;
        const UINT width = cycle % 2 != 0 ? inWidth * 10 / 13 : inWidth;
        const UINT height = cycle % 2 != 0 ? inHeight * 10 / 13 : inHeight;
        d4r_ngx_set_uint(parameters, "Width", width);
        d4r_ngx_set_uint(parameters, "Height", height);
        d4r_ngx_set_uint(parameters, "DLSS.Render.Subrect.Dimensions.Width", width);
        d4r_ngx_set_uint(parameters, "DLSS.Render.Subrect.Dimensions.Height", height);
        // D4R_HARNESS_RECREATE_PRESETS=11,5,13: every Super Sampling preset slot of cycle N takes entry N-1 (cycling),
        // as OptiScaler's Render Presets Override + Apply Changes recreates the feature with the picked model
        if (const char* list = std::getenv("D4R_HARNESS_RECREATE_PRESETS"); list != nullptr && *list != '\0')
        {
            std::vector<unsigned int> presets;
            for (const char* cursor = list; *cursor != '\0';)
            {
                char* end = nullptr;
                presets.push_back(static_cast<unsigned int>(std::strtoul(cursor, &end, 0)));
                cursor = *end != '\0' ? end + 1 : end;
            }
            const unsigned int preset = presets[(cycle - 1) % presets.size()];
            for (const char* mode : {"DLAA", "Quality", "Balanced", "Performance", "UltraPerformance", "UltraQuality"})
                d4r_ngx_set_uint(parameters, (std::string("DLSS.Hint.Render.Preset.") + mode).c_str(), preset);
            std::printf("RECREATE cycle %d: presets %u\n", cycle, preset);
        }
        result = createFeature(g_list, featureId, parameters, &feature);
        if (result != NGX_SUCCESS)
        {
            std::printf("RECREATE cycle %d: CreateFeature -> 0x%08x\n", cycle, result);
            return 1;
        }
        for (int frame = 0; frame < 4; ++frame)
        {
            d4r_ngx_set_int(parameters, "Reset", frame == 0 ? 1 : 0);
            if (evaluate(g_list, feature, parameters, nullptr) != NGX_SUCCESS) return 1;
            submit_and_wait();
            Sleep(frameWaitMs);
        }
        const std::vector<uint8_t> cycleOutput = read_back(outputTexture, outputState,
                                                           outWidth * (rgba8 ? 4 : packed ? packedTexel : 8));
        if (verifyRecreation)
        {
            auto& reference = recreationReference[cycle % 2];
            if (reference.empty())
                reference = cycleOutput;
            else if (reference != cycleOutput)
            {
                lifecycle_report("RECREATE coherence FAILED: identical inputs and render size changed output");
                return 1;
            }
        }
        if (FILE* cycleFile = std::fopen((std::string(argv[2]) + ".cycle" + std::to_string(cycle)).c_str(), "wb"))
        {
            std::fwrite(cycleOutput.data(), 1, cycleOutput.size(), cycleFile);
            std::fclose(cycleFile);
        }
        // Also to the quality report file, which survives when Proton drops stdout.
        const char* reportPath = std::getenv("D4R_HARNESS_QUALITY_SCENE");
        FILE* report = reportPath != nullptr ? std::fopen(reportPath, "a") : nullptr;
        for (FILE* out : {stdout, report})
            if (out != nullptr)
                std::fprintf(out, "RECREATE cycle %d (%ux%u): process VRAM %llu KiB\n", cycle, width, height,
                             process_vram_kib());
        if (report != nullptr)
            std::fclose(report);
    }
    if (verifyRecreation && recreateCycles >= 4)
        lifecycle_report("RECREATE coherence: repeated render sizes match byte-for-byte");

    // D4R_HARNESS_SWITCH_OUTPUT=WxH[,N]: a second feature for output WxH while the first still lives, as a game makes when
    // its resolution changes (Subliminal: 2560x1440 -> 3840x2160), then N evaluations (default 60) with up to three lists
    // on the queue. The first feature is released halfway, between two lists.
    if (const char* target = std::getenv("D4R_HARNESS_SWITCH_OUTPUT"))
    {
        UINT width = 0, height = 0;
        int count = 60;
        if (std::sscanf(target, "%ux%u,%d", &width, &height, &count) < 2 || width == 0 || height == 0 || count < 2)
        {
            std::fprintf(stderr, "D4R_HARNESS_SWITCH_OUTPUT is WxH[,N]\n");
            return 2;
        }
        constexpr int kLists = 3;
        ID3D12CommandAllocator* allocators[kLists] = {};
        ID3D12GraphicsCommandList* lists[kLists] = {};
        UINT64 fences[kLists] = {};
        const D3D12_COMMAND_LIST_TYPE type = g_list->GetType();
        for (int index = 0; index < kLists; ++index)
        {
            if (!check(g_device->CreateCommandAllocator(type, IID_PPV_ARGS(&allocators[index])), "Create switch allocator") ||
                !check(g_device->CreateCommandList(0, type, allocators[index], nullptr, IID_PPV_ARGS(&lists[index])), "Create switch list"))
                return 1;
            lists[index]->Close();
        }
        const D3D12_RESOURCE_DESC desc = outputTexture->GetDesc();
        ID3D12Resource* const switched = create_texture(width, height, desc.Format, desc.Flags);
        if (switched == nullptr)
            return 1;
        const size_t texel = rgba8 ? 4 : packed ? packedTexel : 8;
        const std::vector<uint8_t> blank(static_cast<size_t>(width) * height * texel, 0);
        upload(switched, blank.data(), static_cast<UINT>(width * texel), outputState);
        NgxHandle* const old = feature;
        feature = nullptr;
        d4r_ngx_set_uint(parameters, "Width", inWidth);
        d4r_ngx_set_uint(parameters, "Height", inHeight);
        d4r_ngx_set_uint(parameters, "DLSS.Render.Subrect.Dimensions.Width", inWidth);
        d4r_ngx_set_uint(parameters, "DLSS.Render.Subrect.Dimensions.Height", inHeight);
        d4r_ngx_set_uint(parameters, "OutWidth", width);
        d4r_ngx_set_uint(parameters, "OutHeight", height);
        d4r_ngx_set_d3d12_resource(parameters, "Output", switched);
        const auto wait = [&](UINT64 value) {
            if (g_fence->GetCompletedValue() >= value)
                return;
            g_fence->SetEventOnCompletion(value, g_event);
            if (WaitForSingleObject(g_event, 8000) != WAIT_OBJECT_0)
            {
                std::fprintf(stderr, "SWITCH: GPU stuck at fence %llu of %llu, device 0x%08lx\n", g_fence->GetCompletedValue(),
                             value, g_device->GetDeviceRemovedReason());
                std::fflush(stderr);
                std::_Exit(124);
            }
        };
        for (int frame = 0; frame < count; ++frame)
        {
            const int index = frame % kLists;
            wait(fences[index]);
            allocators[index]->Reset();
            lists[index]->Reset(allocators[index], nullptr);
            if (frame == 0 && createFeature(lists[index], featureId, parameters, &feature) != NGX_SUCCESS)
                return 1;
            d4r_ngx_set_int(parameters, "Reset", frame == 0 ? 1 : 0);
            if (evaluate(lists[index], feature, parameters, nullptr) != NGX_SUCCESS)
                return 1;
            if (!check(lists[index]->Close(), "Close switch list"))
                return 1;
            ID3D12CommandList* const submitted[] = {lists[index]};
            g_queue->ExecuteCommandLists(1, submitted);
            g_queue->Signal(g_fence, ++g_fenceValue);
            fences[index] = g_fenceValue;
            if (frame == count / 2 && release(old) != NGX_SUCCESS)
                return 1;
        }
        wait(g_fenceValue);
        const std::vector<uint8_t> pixels = read_back(switched, outputState, static_cast<UINT>(width * texel));
        if (FILE* file = std::fopen((std::string(argv[2]) + ".switch").c_str(), "wb"))
        {
            std::fwrite(pixels.data(), 1, pixels.size(), file);
            std::fclose(file);
        }
        for (int index = 0; index < kLists; ++index)
        {
            lists[index]->Release();
            allocators[index]->Release();
        }
        std::printf("SWITCH %ux%u -> %ux%u: %d frames done, device 0x%08lx\n", outWidth, outHeight, width, height, count,
                    g_device->GetDeviceRemovedReason());
    }

    std::fflush(stdout);
    std::fflush(stderr);
    g_safeExitCode = 0;
    g_safeTeardown = true;
    stage("release and shutdown");
    if (feature != nullptr)
        release(feature);
    if (!skipDriverTeardown)
    {
        if (destroyParameters != nullptr && parameters != nullptr)
            destroyParameters(parameters);
        if (shutdown1 != nullptr)
            shutdown1(g_device);
        else if (shutdown != nullptr)
            shutdown();
    }
    for (ID3D12Resource* guide : guides)
        if (guide) guide->Release();
    if (alphaInput) alphaInput->Release();
    if (alphaOutput) alphaOutput->Release();
    std::printf("[%8.3fs] harness finished OK\n", elapsed_s());
    std::fflush(stdout);
    return 0;
}
