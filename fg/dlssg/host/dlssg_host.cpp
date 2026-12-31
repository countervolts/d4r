// nvngx.dll_dlssg_host.dll: an NGX core layer that runs NVIDIA's own DLSS Frame Generation DLL (the game's
// nvngx_dlssg.dll, unmodified) for NGX feature 11 and forwards everything else to the next NGX core.
//
// The chain:  game -> Streamline (sl.dlss_g) -> OptiScaler (dxgi.dll, NvngxPath = this DLL)
//             -> feature 11: nvngx_dlssg.dll here;  everything else: the next core (d4r: DLSS SR / RR), or none
//
// What an NVIDIA NGX core does for a feature DLL ("snippet") and therefore this DLL does for nvngx_dlssg.dll:
//  - D3D12_Init_Ext(appId, dataPath, device, sdkVersion, initParams) once per device; initParams carries
//    Context.GPU.ArchID (the snippet then skips its own NVAPI GPU query; 0x1b0 = Blackwell: multi-frame generation and
//    the PTX kernel path), the logging level and a log callback (into this DLL's log).
//  - capability parameters: FrameGeneration.Available etc. plus the snippet's PopulateParameters_Impl
//    (DLSSG.MultiFrameCountMax, DLSSG.ModelVersion, ...).
//  - Create/Evaluate/Release with the application's parameter maps; handles are wrapped so their ids cannot clash
//    with the other cores' ids (OptiScaler keys its bookkeeping by handle id).
// nvngx_dlssg.dll accepts calls only from a module whose path contains "nvngx.dll" (it checks the caller with
// GetModuleHandleEx), hence this DLL's name. The name must not end in "nvngx.dll": OptiScaler answers such loads.
//
// Config: dlssg_host.ini next to this DLL, section [Host]: Next=<next core | none> (default: d4r\d4r_dlssg_next.dll
// when present, else none; none as d4r.asi's DLSS-G provider, D4R_DLSSG_PLUGIN=1), FG=<DLSS-G DLL> (default
// nvngx_dlssg.dll; relative paths are taken from this DLL's folder when the file is there, else from the game's
// executable folder), ArchID=0x1b0, FlipMeterBridge=1 and CameraMotion=1 (see EvalFixup; CameraMotion=2: without the check),
// KeepHud=1 (see HudStep; 2: without the check), FGEnabled=1, LogLevel=1 (0 off, 1 on, 2 verbose), Timing=1, Log=1, Lite=0
// (1: FG Lite, DLSS-G >= 310.9.16, UI recomposition off), RrCreateMatrices=1 (see rrCreateMatrices), DumpDir/DumpAt/DumpReal
// (test captures).
// Log: dlssg_host.log next to this DLL.
#define WIDL_EXPLICIT_AGGREGATE_RETURNS
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <setupapi.h>
#include <devguid.h>
#include <vulkan/vulkan.h>
#include <cwchar>
#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "camera_fix.h"
#include "cubin_d3d12.h"
#include "hud_coverage.h"
#include "../../../tools/windows/driver_profile.h"

using NgxResult = unsigned int;
struct NgxHandle { unsigned int Id; };
static const NgxResult kOk = 0x1, kFail = 0xBAD00000u, kNotInit = 0xBAD00007u, kNotFound = 0xBAD00004u;
static const unsigned int kFeatureFG = 11;
static bool failed(NgxResult r) { return (r & 0xFFF00000u) == 0xBAD00000u; }

// ------------------------------------------------------------------------------------------------ MSVC-ABI parameters
// NVSDK_NGX_Parameter is a C++ interface with overloaded virtuals. MSVC (which built NVIDIA's DLLs, Streamline and
// OptiScaler) groups overloads and lays them out in reverse declaration order; this table is that layout (checked with
// clang-cl -fdump-vtable-layouts). On x64 Windows `this` is simply the first argument, so plain functions work.
enum : int { kSetPtr = 0, kSetD3D12 = 1, kSetD3D11 = 2, kSetI = 3, kSetU = 4, kSetD = 5, kSetF = 6, kSetULL = 7,
             kGetPtr = 8, kGetD3D12 = 9, kGetD3D11 = 10, kGetI = 11, kGetU = 12, kGetD = 13, kGetF = 14, kGetULL = 15,
             kReset = 16 };

namespace ms {
template <typename F> F slot(void* obj, int i) { return reinterpret_cast<F>((*reinterpret_cast<void***>(obj))[i]); }
void setU(void* p, const char* n, unsigned v) { slot<void (*)(void*, const char*, unsigned)>(p, kSetU)(p, n, v); }
void setI(void* p, const char* n, int v) { slot<void (*)(void*, const char*, int)>(p, kSetI)(p, n, v); }
void setF(void* p, const char* n, float v) { slot<void (*)(void*, const char*, float)>(p, kSetF)(p, n, v); }
void setPtr(void* p, const char* n, void* v) { slot<void (*)(void*, const char*, void*)>(p, kSetPtr)(p, n, v); }
NgxResult getU(void* p, const char* n, unsigned* v) { return slot<NgxResult (*)(void*, const char*, unsigned*)>(p, kGetU)(p, n, v); }
NgxResult getI(void* p, const char* n, int* v) { return slot<NgxResult (*)(void*, const char*, int*)>(p, kGetI)(p, n, v); }
NgxResult getULL(void* p, const char* n, unsigned long long* v)
{
    return slot<NgxResult (*)(void*, const char*, unsigned long long*)>(p, kGetULL)(p, n, v);
}
NgxResult getPtr(void* p, const char* n, void** v) { return slot<NgxResult (*)(void*, const char*, void**)>(p, kGetPtr)(p, n, v); }
NgxResult getF(void* p, const char* n, float* v) { return slot<NgxResult (*)(void*, const char*, float*)>(p, kGetF)(p, n, v); }
void setD3D12(void* p, const char* n, ID3D12Resource* v) { slot<void (*)(void*, const char*, ID3D12Resource*)>(p, kSetD3D12)(p, n, v); }
NgxResult getD3D12(void* p, const char* n, ID3D12Resource** v)
{
    return slot<NgxResult (*)(void*, const char*, ID3D12Resource**)>(p, kGetD3D12)(p, n, v);
}
} // namespace ms

// A small parameter map with that layout, for the Init call (the snippet only reads from it).
struct Param {
    const void* const* vtbl;
    struct V { int type; unsigned long long u; double d; void* p; };
    std::map<std::string, V> m;
    enum { TU = 1, TI, TF, TD, TP };
    void put(const char* n, V v) { if (n) m[n] = v; }
    const V* find(const char* n) const { auto it = n ? m.find(n) : m.end(); return it == m.end() ? nullptr : &it->second; }
};
namespace pm {
void setPtr(Param* s, const char* n, void* v) { s->put(n, {Param::TP, 0, 0, v}); }
void setI(Param* s, const char* n, int v) { s->put(n, {Param::TI, (unsigned long long)(long long)v, (double)v, nullptr}); }
void setU(Param* s, const char* n, unsigned v) { s->put(n, {Param::TU, v, (double)v, nullptr}); }
void setD(Param* s, const char* n, double v) { s->put(n, {Param::TD, (unsigned long long)v, v, nullptr}); }
void setF(Param* s, const char* n, float v) { s->put(n, {Param::TF, (unsigned long long)v, v, nullptr}); }
void setULL(Param* s, const char* n, unsigned long long v) { s->put(n, {Param::TU, v, (double)v, nullptr}); }
template <typename T> NgxResult num(const Param* s, const char* n, T* o)
{
    auto v = s->find(n);
    if (!v || v->type == Param::TP || !o) return 0xBAD00010u; // unsupported parameter
    *o = (v->type == Param::TF || v->type == Param::TD) ? (T)v->d : (T)v->u;
    return kOk;
}
NgxResult getPtr(const Param* s, const char* n, void** o)
{
    auto v = s->find(n);
    if (!v || !o) return 0xBAD00010u;
    *o = v->type == Param::TP ? v->p : (void*)(uintptr_t)v->u;
    return kOk;
}
NgxResult getI(const Param* s, const char* n, int* o) { return num(s, n, o); }
NgxResult getU(const Param* s, const char* n, unsigned* o) { return num(s, n, o); }
NgxResult getD(const Param* s, const char* n, double* o) { return num(s, n, o); }
NgxResult getF(const Param* s, const char* n, float* o) { return num(s, n, o); }
NgxResult getULL(const Param* s, const char* n, unsigned long long* o) { return num(s, n, o); }
void reset(Param* s) { s->m.clear(); }
} // namespace pm
static const void* const kParamVtbl[17] = {
    (void*)pm::setPtr, (void*)pm::setPtr, (void*)pm::setPtr, (void*)pm::setI, (void*)pm::setU, (void*)pm::setD,
    (void*)pm::setF, (void*)pm::setULL, (void*)pm::getPtr, (void*)pm::getPtr, (void*)pm::getPtr, (void*)pm::getI,
    (void*)pm::getU, (void*)pm::getD, (void*)pm::getF, (void*)pm::getULL, (void*)pm::reset};

// ------------------------------------------------------------------------------------------------ state
namespace {

std::mutex g_lock, g_logLock;
HMODULE g_next = nullptr, g_fg = nullptr;
bool g_loaded = false, g_fgEnabled = true, g_fgInited = false, g_standalone = false;
unsigned g_arch = 0x1b0, g_logLevel = 1, g_timing = 1;
unsigned g_rrCreateMatrices = 1; // RrCreateMatrices=1: camera matrices on Ray Reconstruction's CreateFeature (see rrCreateMatrices)
unsigned g_lite = 0;             // Lite=1: create DLSS-G with DLSSG.LiteCandidateBlendingEnabled (DLSS-G >= 310.9.16)
std::wstring g_dumpDir;          // DumpDir=<dir>: write the inputs + parameters of DumpReal real frames (test captures)
unsigned g_dumpAt = 600, g_dumpReal = 0;
bool g_flipMeterBridge = true;   // FlipMeterBridge=0: leave the inputs of IsRecording = 1 evaluates as they come (EvalFixup)
unsigned g_cameraMotion = 1;     // CameraMotion=0: leave ClipToPrevClip an identity when the caller does (EvalFixup::fixMotion)
unsigned g_keepHud = 0;          // d4r.ini [FrameGeneration] KeepHud: DLSS-G's HUD model, with the HUD's coverage (HudStep)
std::atomic<unsigned> g_hudFrames{0};   // real frames in which it got that since the last GPU time in the log
unsigned g_mfcOverride = 0;      // d4r.ini [FrameGeneration] MultiFrameCountMax (0 = auto): the multi-frame capability published
unsigned g_mfcSeen = 0;          // the highest DLSSG.MultiFrameCountMax DLSS-G reported in this process
void* g_device = nullptr;
HANDLE g_log = INVALID_HANDLE_VALUE;
std::wstring g_base; // this DLL's path without ".dll"
unsigned g_nextId = 0x7d000;
struct FgHandle
{
    NgxHandle pub;
    NgxHandle* inner;
    int uiInputs = -1; // which of HUDLess / UI / UIAlpha the caller passed (bit mask); -1 before the first evaluate
    unsigned frames = ~0u; // DLSSG.MultiFrameCount of the last evaluate (generated frames per real frame)
    bool stale = false;    // a real frame DLSS-G did not get through: its history misses that one (evalFg)
    bool lost = false;     // no more frames are generated for the current real frame; the evaluates return lostResult
    bool restart = false;  // the current real frame's evaluates run with DLSSG.Reset
    NgxResult lostResult = 0;
    camfix::Camera camera{}, cameraBefore{};   // of the current real frame, where the caller gives one (EvalFixup::fixMotion)
    bool cameraSet = false;
    bool cameraMoved = false;                  // the two matrices below hold the way from the frame before
    float clipToPrevClip[16], prevClipToClip[16];
    bool hudModel = false;                     // d4r chose DLSS-G's HUD model, not the caller. The rest: HudStep
    std::unique_ptr<hud::Pass> hudPass{};      // once the caller gives a picture without the HUD
    enum { kNew, kHeld, kHud, kNoHud } hud = kNew;
};
std::map<const void*, FgHandle*> g_handles; // keyed by the public handle pointer

void logf(const char* fmt, ...)
{
    if (g_log == INVALID_HANDLE_VALUE) return;
    char buf[2048];
    SYSTEMTIME t; GetLocalTime(&t);
    int n = snprintf(buf, sizeof(buf), "[%02d:%02d:%02d.%03d tid %lu] ", t.wHour, t.wMinute, t.wSecond,
                     t.wMilliseconds, GetCurrentThreadId());
    va_list ap; va_start(ap, fmt); n += vsnprintf(buf + n, sizeof(buf) - n - 2, fmt, ap); va_end(ap);
    if (n > (int)sizeof(buf) - 2) n = sizeof(buf) - 2;
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) n--;
    buf[n++] = '\n';
    std::lock_guard<std::mutex> l(g_logLock);
    DWORD w; WriteFile(g_log, buf, n, &w, nullptr);
}

void __cdecl snippetLog(const char* message, int level, int feature)
{
    logf("dlssg[%d/%d]: %s", level, feature, message ? message : "(null)");
}

std::wstring iniString(const wchar_t* key, const wchar_t* def)
{
    wchar_t buf[1024] = {};
    GetPrivateProfileStringW(L"Host", key, def, buf, 1024, (g_base + L".ini").c_str());
    return buf;
}
unsigned iniUInt(const wchar_t* key, unsigned def)
{
    std::wstring s = iniString(key, L"");
    return s.empty() ? def : (unsigned)wcstoul(s.c_str(), nullptr, 0);
}

// The player's settings: d4r.ini [FrameGeneration] (Backend, Model, Exact, KernelCache; env D4R_FG_BACKEND,
// D4R_FG_MODEL, D4R_FG_EXACT). dlssg_host.ini [Host] keys are developer overrides and win when present.
std::wstring g_d4rIni;
// d4r's folder: a copy of this DLL in OptiScaler's custom\d4r\dlssg finds DLSS-G's DLLs and dxc there
std::wstring d4rDir() { return g_d4rIni.substr(0, g_d4rIni.find_last_of(L"\\/") + 1); }
bool isFile(const std::wstring& path) { return GetFileAttributesW(path.c_str()) != INVALID_FILE_ATTRIBUTES; }
std::wstring d4rString(const wchar_t* key, const wchar_t* env, const wchar_t* def)
{
    wchar_t buf[1024] = {};
    if (env && GetEnvironmentVariableW(env, buf, 1024)) return buf;
    if (g_d4rIni.empty()) return def;
    GetPrivateProfileStringW(L"FrameGeneration", key, def, buf, 1024, g_d4rIni.c_str());
    std::wstring s = buf;
    size_t c = s.find(L';');   // inline comments
    if (c != std::wstring::npos) s.resize(c);
    while (!s.empty() && iswspace(s.back())) s.pop_back();
    while (!s.empty() && iswspace(s.front())) s.erase(s.begin());
    return s.empty() ? def : s;
}
bool d4rBool(const wchar_t* key, const wchar_t* env, bool def)
{
    std::wstring s = d4rString(key, env, def ? L"true" : L"false");
    return !_wcsicmp(s.c_str(), L"true") || !_wcsicmp(s.c_str(), L"1") || !_wcsicmp(s.c_str(), L"on") || !_wcsicmp(s.c_str(), L"yes");
}

// d4r.ini [Debug] Logging or the switch in OptiScaler's menu, both through d4r's shim (D4R_LOG)
bool loggingOn()
{
    wchar_t value[4] = {};
    return !GetEnvironmentVariableW(L"D4R_LOG", value, 4) || value[0] != L'0';
}

bool wrapGetProcAddress(HMODULE module);
bool g_cubin = false; // NVIDIA's cubin interface is served here (native Windows; under Proton dxvk-nvapi does it)

// Native Windows: no vkd3d-proton, so nothing implements the D3D12 cubin calls DLSS-G makes; cubin_d3d12.cpp does.
// The translated kernels' folder: d4r.ini [FrameGeneration] KernelCache (install.ps1 writes the one it built), or for
// auto the cache of this GPU's generation, %LOCALAPPDATA%\d4r\nvxrt-gfx11 (RDNA3) or %LOCALAPPDATA%\d4r\nvxrt (RDNA4,
// when only that one exists). dlssg_host.ini [Host] Cache= overrides it.
int gpuGeneration();
std::wstring fgCacheDir()
{
    wchar_t local[MAX_PATH] = {};
    GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH);
    std::wstring cache = d4rString(L"KernelCache", nullptr, L"");
    if (cache.empty() || !_wcsicmp(cache.c_str(), L"auto")) {
        const std::wstring rdna3 = std::wstring(local) + L"\\d4r\\nvxrt-gfx11", rdna4 = std::wstring(local) + L"\\d4r\\nvxrt";
        // the GPU's own generation when the PnP tree names it (an RDNA4 GPU with an old RDNA3 cache beside its own
        // took the RDNA3 one), else the cache that is there alone
        const int generation = gpuGeneration();
        const bool only4 = GetFileAttributesW((rdna4 + L"\\arch").c_str()) != INVALID_FILE_ATTRIBUTES &&
                           GetFileAttributesW((rdna3 + L"\\arch").c_str()) == INVALID_FILE_ATTRIBUTES;
        cache = (generation >= 3 ? generation == 4 : only4) ? rdna4 : rdna3;
    }
    return iniString(L"Cache", cache.c_str());
}
// The GPU generation a cache was translated for (its "arch" file, written by dlssg-setup / dlssg_setup.py): gfx12 is
// RDNA4, anything else (gfx11, or no file yet) RDNA3
bool fgCacheRdna4(const std::wstring& cache)
{
    FILE* f = _wfopen((cache + L"\\arch").c_str(), L"rb");
    if (!f) return false;
    char text[16] = {};
    fread(text, 1, sizeof(text) - 1, f);
    fclose(f);
    return !strncmp(text, "gfx12", 5);
}

// The newest AMD GPU generation in the PnP tree: 4 (RDNA4), 3 (RDNA 3/3.5), 2 (an older AMD GPU), 0 (none / unreadable).
// Model auto used to go by the kernel cache's arch file alone, so an RDNA4 GPU whose cache was not there yet (or had
// an RDNA3 cache beside it) got the Lite model, which generates one frame: the game was offered 1 generated frame in
// one run and 5 in the next (#71). OptiScaler's SetupAPI spoofing leaves callers in the d4r folder alone.
int pnpAmdGeneration()
{
    const HDEVINFO set = SetupDiGetClassDevsW(nullptr, L"PCI", nullptr, DIGCF_PRESENT | DIGCF_ALLCLASSES);
    if (set == INVALID_HANDLE_VALUE) return 0;
    int newest = 0;
    SP_DEVINFO_DATA data{};
    data.cbSize = sizeof(data);
    for (DWORD index = 0; SetupDiEnumDeviceInfo(set, index, &data); ++index) {
        wchar_t ids[512] = {};
        unsigned vendor = 0, device = 0;
        if (!SetupDiGetDeviceRegistryPropertyW(set, &data, SPDRP_HARDWAREID, nullptr, reinterpret_cast<PBYTE>(ids),
                                               sizeof(ids) - sizeof(wchar_t), nullptr) ||
            swscanf(ids, L"PCI\\VEN_%4x&DEV_%4x", &vendor, &device) != 2 || vendor != 0x1002)
            continue;
        // the same ids as the NGX shim's amd_generation (tools/d4r_nvngx_shim_native_d3d12.cpp); only display devices
        // count as "older" (an AMD chipset's PCI functions share the vendor id)
        int generation = 0;
        if (device == 0x7550 || device == 0x7551 || device == 0x7590) generation = 4;
        else if ((device >= 0x7440 && device <= 0x749f) || device == 0x15bf || device == 0x15c8 || device == 0x1900 ||
                 device == 0x1901 || device == 0x150e || device == 0x1586 || device == 0x1114) generation = 3;
        else if (IsEqualGUID(data.ClassGuid, GUID_DEVCLASS_DISPLAY)) generation = 2;
        newest = std::max(newest, generation);
    }
    SetupDiDestroyDeviceInfoList(set);
    return newest;
}
int gpuGeneration()
{
    static const int generation = pnpAmdGeneration();
    return generation;
}

bool exactWanted() { return iniUInt(L"Exact", d4rBool(L"Exact", L"D4R_FG_EXACT", false) ? 1 : 0) != 0; }

// Cubin=auto (default): on unless running under Wine; 0 / 1 force it.
void setupCubin(const std::wstring& dir)
{
    unsigned mode = iniUInt(L"Cubin", 2);
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    bool wine = ntdll && GetProcAddress(ntdll, "wine_get_version");
    g_cubin = mode == 1 || (mode == 2 && !wine);
    logf("cubin interface: %s", g_cubin ? "served by this DLL (native D3D12)" : wine ? "left to dxvk-nvapi (Wine)" : "off");
    if (!g_cubin) return;
    cux::Config c;
    c.cacheDir = fgCacheDir();
    if (loggingOn()) c.logPath = dir + L"nvxrt.log";
    const bool exact = exactWanted();
    c.accFast = !exact && iniUInt(L"AccFast", 1) != 0;
    c.texHw = !exact && iniUInt(L"TexHw", 1) != 0;
    c.groups = iniUInt(L"Groups", 1) != 0;
    // off: a launch group (Vulkan only) costs the DXIL route two hand-offs, more than the group saves. RX 9070 XT, 1440p,
    // GPU ms per real frame with / without: full 2x 3.52 / 2.80, 4x 7.09 / 5.90; Lite 2x 2.07 / 1.56, 4x 2.58 / 2.08
    c.groupsFirst = iniUInt(L"GroupsFirst", 0) != 0;
    c.trace = iniUInt(L"Trace", 0) != 0;
    c.gpuSync = iniUInt(L"GpuSync", 1) != 0;
    c.splitBarriers = iniUInt(L"SplitBarriers", 0) != 0;
    c.vkClears = iniUInt(L"VkClears", 1) != 0;
    c.vkCopies = iniUInt(L"VkCopies", 1) != 0;
    c.queuePriority = iniUInt(L"QueuePriority", 0);
    // dxil (default): the kernels as D3D12 compute in DLSS-G's own command lists - no Vulkan hand-off per kernel batch
    // (faster), and the game's memory stays with the device that owns it. vulkan: every kernel on the private Vulkan
    // device. A kernel without DXIL (no HLSL from build_hlsl.py, no dxc, a failed compile, a buffer outside the pointer
    // heap such as Kernel_InputMvecProcessing's and Kernel_ZeroBuffer's in a game) keeps the Vulkan route either way.
    // Ghost of Tsushima 2026-11-16: clean at 2x-6x once glsl2hlsl.py kept the scatter kernels' 64-bit sentinel 64-bit.
    c.dxil = !_wcsicmp(iniString(L"Route", L"dxil").c_str(), L"dxil");
    c.ptrHeapMB = iniUInt(L"PtrHeapMB", 0);   // #83: peak use measured 96 MB (Lite) / 136 MB (full) at 4K 4x
    {
        // [Host] CopyFmt (#88): the output-size RGBA16F copies in the backbuffer's own 10- or 8-bit format (opt-in)
        std::wstring cf = iniString(L"CopyFmt", L"0");
        if (!_wcsicmp(cf.c_str(), L"auto") || cf == L"1") c.copyFmt = 1;
        else if (!_wcsicmp(cf.c_str(), L"r10a2") || cf == L"24") c.copyFmt = 24;
        else if (!_wcsicmp(cf.c_str(), L"rgba8") || cf == L"28") c.copyFmt = 28;
        else c.copyFmt = 0;
    }
    std::wstring dxc = dir + L"dxc\\dxc.exe";
    if (!isFile(dxc)) dxc = dir + L"..\\..\\tools\\models\\bin\\dxc.exe";   // the release: d4r\tools\models\bin
    if (!isFile(dxc) && !g_d4rIni.empty()) dxc = d4rDir() + L"tools\\models\\bin\\dxc.exe";
    c.dxc = iniString(L"Dxc", dxc.c_str());
    c.dxilKernels = iniString(L"DxilKernels", L"");
    c.dxilCompare = iniString(L"DxilCompare", L"");
    c.dxilCompareOut = iniUInt(L"DxilCompareOut", 128);
    c.splitQueries = iniUInt(L"SplitQueries", 0) != 0;
    c.splitLog = iniUInt(L"SplitLog", 0) != 0;
    c.kernelTiming = iniUInt(L"KernelTiming", 0) != 0;
    c.computeQueue = iniUInt(L"ComputeQueue", 1) != 0;
    cux::configure(c);
}

void load()
{
    std::lock_guard<std::mutex> l(g_lock);
    if (g_loaded) return;
    g_loaded = true;
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&load), &self);
    wchar_t path[MAX_PATH] = {};
    GetModuleFileNameW(self, path, MAX_PATH);
    // Companion files must not have "nvngx.dll" in their names: OptiScaler's CreateFileW hook redirects any such
    // path (outside the Windows directory) to the game's nvngx_dlss.dll (its signature-check trick).
    std::wstring self_path = path;
    std::wstring dir = self_path.substr(0, self_path.find_last_of(L"\\/") + 1);
    g_base = dir + L"dlssg_host";
    if (iniUInt(L"Log", 1) && loggingOn())
        g_log = CreateFileW((g_base + L".log").c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                            CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    // relative Next/FG paths: next to this DLL when the file is there (a host deployed in OptiScaler's
    // custom\d4r\dlssg\ folder, #76), else the game's executable folder (and the defaults are taken from there)
    wchar_t exe[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    std::wstring exe_path = exe;
    std::wstring exe_dir = exe_path.substr(0, exe_path.find_last_of(L"\\/") + 1);
    auto resolve = [&](std::wstring p) {
        bool abs = (p.size() > 1 && p[1] == L':') || (!p.empty() && (p[0] == L'\\' || p[0] == L'/'));
        if (abs || _wcsicmp(p.c_str(), L"none") == 0) return p;
        const std::wstring local = dir + p;
        return GetFileAttributesW(local.c_str()) != INVALID_FILE_ATTRIBUTES ? local : exe_dir + p;
    };
    // default next core: d4r's shim under a name OptiScaler's nvngx.dll load hook leaves alone (dlssg-install
    // keeps that copy in sync), else none
    // As d4r.asi's DLSS-G provider in OptiScaler (it sets D4R_DLSSG_PLUGIN=1) there is no next core: the plugin serves
    // DLSS SR and RR, and an older install's d4r folder beside the game must not add a second d4r to the process.
    wchar_t plugin_env[4] = {};
    const bool plugin = GetEnvironmentVariableW(L"D4R_DLSSG_PLUGIN", plugin_env, 4) && plugin_env[0] == L'1';
    std::wstring d4r_core = exe_dir + L"d4r\\d4r_dlssg_next.dll";
    std::wstring next = resolve(iniString(L"Next",
        !plugin && GetFileAttributesW(d4r_core.c_str()) != INVALID_FILE_ATTRIBUTES ? d4r_core.c_str() : L"none"));
    // d4r.ini: next to this DLL (#76), the game's d4r folder, or two levels above this DLL (d4r\fg\dlssg)
    // (the plugin's own d4r folder first, for the same reason as above)
    const std::wstring game_ini = exe_dir + L"d4r\\d4r.ini", own_ini = dir + L"..\\..\\d4r.ini";
    for (std::wstring p : {dir + L"d4r.ini", plugin ? own_ini : game_ini, plugin ? game_ini : own_ini})
        if (g_d4rIni.empty() && GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES) g_d4rIni = p;
    // Model: full (DLSS-G's full model) or lite (NVIDIA FG Lite, DLSS-G >= 310.9.16); auto: Lite on RDNA3, full on
    // RDNA4 (as on Linux), by the GPU in the PnP tree, else by the kernel cache's generation. Each model has its DLL:
    // fg\dlssg\<model>\nvngx_dlssg.dll (install.ps1 downloads them), beside this DLL or in d4r's folder, else the
    // game's own nvngx_dlssg.dll.
    std::wstring model = d4rString(L"Model", L"D4R_FG_MODEL", L"auto");
    const int generation = gpuGeneration();
    const bool autoRdna4 = generation >= 3 ? generation == 4 : fgCacheRdna4(fgCacheDir());
    bool lite = !_wcsicmp(model.c_str(), L"lite") || (!_wcsicmp(model.c_str(), L"auto") && !autoRdna4);
    logf("GPU: %s; Model auto would be %s", generation == 4 ? "RDNA4" : generation == 3 ? "RDNA 3" :
         generation == 2 ? "AMD, older than RDNA 3" : "not identified (by the kernel cache instead)",
         autoRdna4 ? "full" : "lite");
    const std::wstring modelFile = lite ? L"lite\\nvngx_dlssg.dll" : L"full\\nvngx_dlssg.dll";
    std::wstring modelDll = dir + modelFile;
    if (!isFile(modelDll) && !g_d4rIni.empty()) modelDll = d4rDir() + L"fg\\dlssg\\" + modelFile;
    if (!isFile(modelDll)) modelDll = L"nvngx_dlssg.dll";
    std::wstring fg = resolve(iniString(L"FG", modelDll.c_str()));
    std::wstring backend = d4rString(L"Backend", L"D4R_FG_BACKEND", L"dlssg");
    g_fgEnabled = iniUInt(L"FGEnabled", _wcsicmp(backend.c_str(), L"off") ? 1 : 0) != 0;
    g_arch = iniUInt(L"ArchID", 0x1b0);
    g_logLevel = iniUInt(L"LogLevel", 1);
    g_timing = iniUInt(L"Timing", 1);
    g_lite = iniUInt(L"Lite", lite ? 1 : 0);
    // Under Proton d4r_boot.dll resolves d4r.ini [FrameGeneration] itself (Model auto: Lite on RDNA3, full on RDNA4)
    // and passes D4R_DLSSG_ENABLED (0 = pass-through: every feature goes to the next core) and D4R_DLSSG_LITE, which
    // win over the above. Native Windows has no d4r_boot.dll and leaves them unset.
    wchar_t fg_env[8] = {};
    if (GetEnvironmentVariableW(L"D4R_DLSSG_ENABLED", fg_env, 8) && fg_env[0])
        g_fgEnabled = wcstoul(fg_env, nullptr, 0) != 0;
    wchar_t lite_env[8] = {};
    if (GetEnvironmentVariableW(L"D4R_DLSSG_LITE", lite_env, 8) && lite_env[0])
        g_lite = wcstoul(lite_env, nullptr, 0) != 0;
    logf("settings:%ls (Backend %ls, Model %ls -> %s)", g_d4rIni.empty() ? L"no d4r.ini" : g_d4rIni.c_str(),
         backend.c_str(), model.c_str(), g_lite ? "lite" : "full");
    g_rrCreateMatrices = iniUInt(L"RrCreateMatrices", 1);
    g_dumpDir = iniString(L"DumpDir", L"");
    g_dumpAt = iniUInt(L"DumpAt", 600);
    g_dumpReal = iniUInt(L"DumpReal", 0);
    g_flipMeterBridge = iniUInt(L"FlipMeterBridge", 1) != 0;
    g_cameraMotion = iniUInt(L"CameraMotion", 1);
    {
        const std::wstring frames = d4rString(L"MultiFrameCountMax", L"D4R_FG_MULTI_FRAME_MAX", L"auto");
        wchar_t* end = nullptr;
        const unsigned long value = wcstoul(frames.c_str(), &end, 10);
        if (_wcsicmp(frames.c_str(), L"auto") && end != frames.c_str() && *end == 0 && value >= 1 && value <= 5)
            g_mfcOverride = (unsigned)value;
        else if (_wcsicmp(frames.c_str(), L"auto"))
            logf("d4r.ini [FrameGeneration] MultiFrameCountMax must be auto or 1-5, not '%ls'; using auto", frames.c_str());
        g_mfcOverride = iniUInt(L"MultiFrameCountMax", g_mfcOverride);
    }
    setupCubin(dir);
    // not with Exact (the HUD as the caller has it done), nor under Wine, where it has not been tried
    g_keepHud = iniUInt(L"KeepHud", g_cubin && !exactWanted() && d4rBool(L"KeepHud", L"D4R_FG_KEEP_HUD", true) ? 1 : 0);
    // Next=none: no next core (test harness); this DLL then hands out its own parameter maps
    g_standalone = _wcsicmp(next.c_str(), L"none") == 0;
    if (!g_standalone) {
        g_next = LoadLibraryW(next.c_str());
        logf("next core %ls: %s (error %lu)", next.c_str(), g_next ? "loaded" : "FAILED",
             g_next ? 0 : GetLastError());
    } else {
        logf("standalone (no next core)");
    }
    if (g_fgEnabled) {
        g_fg = LoadLibraryW(fg.c_str());
        logf("frame generation %ls: %s (error %lu), ArchID 0x%x", fg.c_str(), g_fg ? "loaded" : "FAILED",
             g_fg ? 0 : GetLastError(), g_arch);
        if (g_fg && ((g_arch && iniUInt(L"NvapiArch", 1)) || g_cubin))
            logf("NVAPI architecture query of DLSS-G %s", wrapGetProcAddress(g_fg) ? "wrapped" : "NOT wrapped");
    } else {
        logf("frame generation disabled (FGEnabled=0)");
    }
}

template <typename F> F fn(HMODULE m, const char* name) { return m ? reinterpret_cast<F>(GetProcAddress(m, name)) : nullptr; }

// DLSS-G 310.7 ignores Context.GPU.ArchID and asks NVAPI (NvAPI_GPU_GetArchInfo) for the architecture. The process
// reports Ada (DXVK_NVAPI_GPU_ARCH=AD100), which DLSS SR's network weights need; DLSS-G would then pick its sm_89 SASS
// kernels, which nvxrt cannot run. So nvngx_dlssg.dll alone gets ArchID from that query: its imported GetProcAddress
// hands out a wrapped nvapi_QueryInterface (NvapiArch=0 turns this off).
using QueryInterfaceFn = void*(__cdecl*)(unsigned);
using GetArchInfoFn = int(__cdecl*)(void*, unsigned*);
QueryInterfaceFn g_realQueryInterface = nullptr;
GetArchInfoFn g_realGetArchInfo = nullptr;
const unsigned kNvAPI_GPU_GetArchInfo = 0xD8265D24u;

int __cdecl fgGetArchInfo(void* gpu, unsigned* info)
{
    int status = g_realGetArchInfo(gpu, info);
    // NV_GPU_ARCH_INFO: version, architecture, implementation, revision
    if (status == 0 && info && info[1] != g_arch) {
        logf("NvAPI_GPU_GetArchInfo for DLSS-G: architecture 0x%x reported as 0x%x", info[1], g_arch);
        info[1] = g_arch;
    }
    return status;
}

void* __cdecl fgQueryInterface(unsigned id)
{
    if (g_cubin)
        if (void* own = cux::queryInterface(id)) return own;
    void* f = g_realQueryInterface ? g_realQueryInterface(id) : nullptr;
    if (g_logLevel >= 2) logf("nvapi_QueryInterface(0x%08x) -> %p", id, f);
    if (id == kNvAPI_GPU_GetArchInfo && f) {
        g_realGetArchInfo = reinterpret_cast<GetArchInfoFn>(f);
        return reinterpret_cast<void*>(fgGetArchInfo);
    }
    return f;
}

FARPROC WINAPI fgGetProcAddress(HMODULE module, LPCSTR name)
{
    FARPROC f = GetProcAddress(module, name);
    bool named = reinterpret_cast<uintptr_t>(name) > 0xffff;
    if (named && strcmp(name, "nvapi_QueryInterface") == 0 && (f || g_cubin)) {
        g_realQueryInterface = reinterpret_cast<QueryInterfaceFn>(f);
        logf("DLSS-G resolves nvapi_QueryInterface (real %p)", reinterpret_cast<void*>(f));
        return reinterpret_cast<FARPROC>(fgQueryInterface);
    }
    return f;
}

// DLSS-G loads nvapi64.dll itself (from System32 only, which AMD systems lack). Native Windows: the copy already in
// the process (OptiScaler's / d4r's), else one next to this DLL or the game's d4r\nvapi folder.
HMODULE nvapiModule(HMODULE loaded)
{
    if (loaded) return loaded;
    if (HMODULE m = GetModuleHandleW(L"nvapi64.dll")) return m;
    wchar_t self[MAX_PATH] = {}, exe[MAX_PATH] = {};
    HMODULE me = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&nvapiModule), &me);
    GetModuleFileNameW(me, self, MAX_PATH);
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    std::wstring s = self, e = exe;
    for (std::wstring p : {s.substr(0, s.find_last_of(L"\\/") + 1) + L"nvapi64.dll",
                           e.substr(0, e.find_last_of(L"\\/") + 1) + L"nvapi64.dll",
                           e.substr(0, e.find_last_of(L"\\/") + 1) + L"d4r\\nvapi\\nvapi64.dll"})
        if (HMODULE m = LoadLibraryW(p.c_str())) { logf("nvapi64.dll for DLSS-G: %ls", p.c_str()); return m; }
    return nullptr;
}
bool isNvapi(const wchar_t* n) { return n && wcsstr(_wcslwr(std::wstring(n).data()), L"nvapi64") != nullptr; }
bool isNvapiA(const char* n) { std::string s = n ? n : ""; for (char& c : s) c = (char)tolower(c); return s.find("nvapi64") != std::string::npos; }

HMODULE WINAPI fgLoadLibraryExW(LPCWSTR name, HANDLE file, DWORD flags)
{
    HMODULE m = LoadLibraryExW(name, file, flags);
    if (g_cubin && isNvapi(name)) { m = nvapiModule(m); logf("DLSS-G LoadLibraryExW(%ls, 0x%lx) -> %p", name, flags, (void*)m); }
    return m;
}
HMODULE WINAPI fgLoadLibraryW(LPCWSTR name)
{
    HMODULE m = LoadLibraryW(name);
    if (g_cubin && isNvapi(name)) { m = nvapiModule(m); logf("DLSS-G LoadLibraryW(%ls) -> %p", name, (void*)m); }
    return m;
}
HMODULE WINAPI fgLoadLibraryExA(LPCSTR name, HANDLE file, DWORD flags)
{
    HMODULE m = LoadLibraryExA(name, file, flags);
    if (g_cubin && isNvapiA(name)) { m = nvapiModule(m); logf("DLSS-G LoadLibraryExA(%s) -> %p", name, (void*)m); }
    return m;
}
HMODULE WINAPI fgLoadLibraryA(LPCSTR name)
{
    HMODULE m = LoadLibraryA(name);
    if (g_cubin && isNvapiA(name)) { m = nvapiModule(m); logf("DLSS-G LoadLibraryA(%s) -> %p", name, (void*)m); }
    return m;
}

// redirects MODULE's bound imports of kernel32!GetProcAddress (and LoadLibrary* with the cubin executor)
bool wrapGetProcAddress(HMODULE module)
{
    auto base = reinterpret_cast<BYTE*>(module);
    auto dos = reinterpret_cast<IMAGE_DOS_HEADER*>(base);
    auto nt = reinterpret_cast<IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
    IMAGE_DATA_DIRECTORY dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dir.VirtualAddress) return false;
    const struct { const char* name; void* hook; bool always; } hooks[] = {
        {"GetProcAddress", reinterpret_cast<void*>(fgGetProcAddress), true},
        {"LoadLibraryW", reinterpret_cast<void*>(fgLoadLibraryW), false},
        {"LoadLibraryExW", reinterpret_cast<void*>(fgLoadLibraryExW), false},
        {"LoadLibraryA", reinterpret_cast<void*>(fgLoadLibraryA), false},
        {"LoadLibraryExA", reinterpret_cast<void*>(fgLoadLibraryExA), false}};
    bool wrapped = false;
    for (auto d = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + dir.VirtualAddress); d->Name; d++) {
        if (_stricmp(reinterpret_cast<char*>(base + d->Name), "kernel32.dll") != 0 || !d->OriginalFirstThunk) continue;
        auto names = reinterpret_cast<IMAGE_THUNK_DATA*>(base + d->OriginalFirstThunk);
        auto slots = reinterpret_cast<IMAGE_THUNK_DATA*>(base + d->FirstThunk);
        for (; names->u1.AddressOfData; names++, slots++) {
            if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal)) continue;
            auto ibn = reinterpret_cast<IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData);
            for (auto& h : hooks) {
                if (strcmp(reinterpret_cast<char*>(ibn->Name), h.name) != 0 || !(h.always || g_cubin)) continue;
                DWORD old;
                VirtualProtect(&slots->u1.Function, sizeof(void*), PAGE_READWRITE, &old);
                slots->u1.Function = reinterpret_cast<ULONG_PTR>(h.hook);
                VirtualProtect(&slots->u1.Function, sizeof(void*), old, &old);
                wrapped |= h.always;
            }
        }
    }
    return wrapped;
}

FgHandle* fgHandle(const void* h)
{
    std::lock_guard<std::mutex> l(g_lock);
    auto it = g_handles.find(h);
    return it == g_handles.end() ? nullptr : it->second;
}

// Initialise nvngx_dlssg.dll on this device (once). Called after the next core's Init succeeded.
void initFg(unsigned long long appId, const wchar_t* dataPath, void* device, unsigned sdkVersion)
{
    if (!g_fg || g_fgInited) return;
    using T = NgxResult (*)(unsigned long long, const wchar_t*, void*, unsigned, const void*);
    auto init = fn<T>(g_fg, "NVSDK_NGX_D3D12_Init_Ext");
    if (!init) { logf("nvngx_dlssg.dll has no NVSDK_NGX_D3D12_Init_Ext"); return; }
    Param p; p.vtbl = kParamVtbl;
    pm::setU(&p, "Minimum.Logging.Level", g_logLevel);
    pm::setPtr(&p, "Log.Callback", reinterpret_cast<void*>(&snippetLog));
    pm::setU(&p, "Disable.Other.Logging.Sinks", 0);
    if (g_arch) pm::setU(&p, "Context.GPU.ArchID", g_arch);
    if (g_cubin) cux::attach(device);
    cux::FgScope scope;
    NgxResult r = init(appId, dataPath, device, sdkVersion, &p);
    g_fgInited = !failed(r);
    g_device = device;
    logf("dlssg Init_Ext(app %llu, device %p, sdk 0x%x) -> 0x%08X", appId, device, sdkVersion, r);
}

void addFgCaps(void* params)
{
    if (!params || !g_fg) return;
    // OptiScaler's Nvngx_Custom asks for the capabilities before NVSDK_NGX_D3D12_Init_Ext (#76) and gives up on FG
    // when it is reported unavailable then: with FG enabled and its DLL loaded it is offered, with the session's
    // multi-frame capability (d4r.ini MultiFrameCountMax, else DLSS-G's 5), until init answers for itself.
    const int available = g_fgInited || g_fgEnabled ? 1 : 0;
    ms::setI(params, "FrameGeneration.Available", available);
    ms::setI(params, "FrameGeneration.NeedsUpdatedDriver", 0);
    ms::setI(params, "FrameGeneration.FeatureInitResult", available);
    ms::setU(params, "FrameGeneration.MinDriverVersionMajor", 0);
    ms::setU(params, "FrameGeneration.MinDriverVersionMinor", 0);
    ms::setI(params, "FrameInterpolation.Available", available);
    ms::setI(params, "FrameInterpolation.NeedsUpdatedDriver", 0);
    ms::setI(params, "FrameInterpolation.FeatureInitResult", available);
    ms::setU(params, "FrameInterpolation.MinDriverVersionMajor", 0);
    ms::setU(params, "FrameInterpolation.MinDriverVersionMinor", 0);
    if (!g_fgInited) {
        if (available) {
            std::lock_guard<std::mutex> l(g_lock);
            ms::setU(params, "DLSSG.MultiFrameCountMax", g_mfcOverride ? g_mfcOverride : g_mfcSeen ? g_mfcSeen : 5u);
        }
        return;
    }
    using T = NgxResult (*)(void*);
    auto pop = fn<T>(g_fg, "NVSDK_NGX_D3D12_PopulateParameters_Impl");
    NgxResult r = pop ? pop(params) : kFail;
    unsigned mfc = 0, model = 0;
    ms::getU(params, "DLSSG.MultiFrameCountMax", &mfc);
    ms::getU(params, "DLSSG.ModelVersion", &model);
    // One capability for the whole session (#71): Streamline and OptiScaler read it once and cap the game's (and
    // OptiScaler's override) frame count with it, and DLSS-G answered 1 in some calls and 5 in others. Publish the
    // highest value DLSS-G reported in this process, or d4r.ini [FrameGeneration] MultiFrameCountMax.
    unsigned published = 0;
    {
        std::lock_guard<std::mutex> l(g_lock);
        if (!failed(r)) g_mfcSeen = std::max(g_mfcSeen, mfc);
        published = g_mfcOverride ? g_mfcOverride : std::max(g_mfcSeen, mfc);
    }
    if (published && published != mfc) ms::setU(params, "DLSSG.MultiFrameCountMax", published);
    static unsigned lastReported = ~0u, lastPublished = ~0u;
    if (mfc != lastReported || published != lastPublished || failed(r)) {
        lastReported = mfc;
        lastPublished = published;
        logf("capabilities: dlssg PopulateParameters_Impl -> 0x%08X, MultiFrameCountMax %u (published %u%s), "
             "ModelVersion %u", r, mfc, published, g_mfcOverride ? ", d4r.ini MultiFrameCountMax" : "", model);
    }
}

} // namespace

#define EXPORT extern "C" __declspec(dllexport)

#define NEXT(type, name, ...)                                                                        \
    load();                                                                                          \
    auto f = fn<type>(g_next, name);                                                                 \
    if (!f) { logf("%s: missing in the next core", name); return kFail; }                            \
    return f(__VA_ARGS__)

EXPORT NgxResult NVSDK_NGX_D3D12_Init(unsigned long long appId, const wchar_t* dataPath, void* device,
                                      const void* featureInfo, unsigned int sdkVersion)
{
    using T = NgxResult (*)(unsigned long long, const wchar_t*, void*, const void*, unsigned int);
    load();
    d4r_driver_profile::device_ready(device, logf);
    auto f = fn<T>(g_next, "NVSDK_NGX_D3D12_Init");
    NgxResult r = f ? f(appId, dataPath, device, featureInfo, sdkVersion) : g_standalone ? kOk : kFail;
    logf("D3D12_Init -> next 0x%08X", r);
    if (!failed(r)) initFg(appId, dataPath, device, sdkVersion);
    return r;
}

EXPORT NgxResult NVSDK_NGX_D3D12_Init_Ext(unsigned long long appId, const wchar_t* dataPath, void* device,
                                          unsigned int sdkVersion, const void* featureInfo)
{
    using T = NgxResult (*)(unsigned long long, const wchar_t*, void*, unsigned int, const void*);
    load();
    d4r_driver_profile::device_ready(device, logf);
    auto f = fn<T>(g_next, "NVSDK_NGX_D3D12_Init_Ext");
    NgxResult r = f ? f(appId, dataPath, device, sdkVersion, featureInfo) : g_standalone ? kOk : kFail;
    logf("D3D12_Init_Ext(app %llu) -> next 0x%08X", appId, r);
    if (!failed(r)) initFg(appId, dataPath, device, sdkVersion);
    return r;
}

EXPORT NgxResult NVSDK_NGX_D3D12_Init_ProjectID(const char* projectId, int engineType, const char* engineVersion,
                                                const wchar_t* dataPath, void* device, unsigned int sdkVersion,
                                                const void* featureInfo)
{
    using T = NgxResult (*)(const char*, int, const char*, const wchar_t*, void*, unsigned int, const void*);
    load();
    d4r_driver_profile::device_ready(device, logf);
    d4r_driver_profile::learn(engineType, engineVersion);
    auto f = fn<T>(g_next, "NVSDK_NGX_D3D12_Init_ProjectID");
    NgxResult r = f ? f(projectId, engineType, engineVersion, dataPath, device, sdkVersion, featureInfo)
                    : g_standalone ? kOk : kFail;
    logf("D3D12_Init_ProjectID(%s) -> next 0x%08X", projectId ? projectId : "", r);
    if (!failed(r)) initFg(0, dataPath, device, sdkVersion);
    return r;
}

static void shutdownFg(void* device)
{
    if (!g_fgInited) return;
    using T1 = NgxResult (*)(void*);
    using T0 = NgxResult (*)();
    NgxResult r = kFail;
    if (auto s1 = fn<T1>(g_fg, "NVSDK_NGX_D3D12_Shutdown1")) r = s1(device ? device : g_device);
    else if (auto s0 = fn<T0>(g_fg, "NVSDK_NGX_D3D12_Shutdown")) r = s0();
    g_fgInited = false;
    logf("dlssg shutdown -> 0x%08X", r);
}

EXPORT NgxResult NVSDK_NGX_D3D12_Shutdown()
{
    using T = NgxResult (*)();
    load();
    shutdownFg(nullptr);
    if (g_standalone) return kOk;
    NEXT(T, "NVSDK_NGX_D3D12_Shutdown");
}

EXPORT NgxResult NVSDK_NGX_D3D12_Shutdown1(void* device)
{
    using T = NgxResult (*)(void*);
    load();
    shutdownFg(device);
    if (g_standalone) return kOk;
    NEXT(T, "NVSDK_NGX_D3D12_Shutdown1", device);
}

static NgxResult ownParams(void** params, bool caps)
{
    if (!params) return 0xBAD00005u;
    auto* p = new Param;
    p->vtbl = kParamVtbl;
    *params = p;
    if (caps) addFgCaps(p);
    return kOk;
}

EXPORT NgxResult NVSDK_NGX_D3D12_GetParameters(void** params)
{
    using T = NgxResult (*)(void**);
    load();
    if (g_standalone) return ownParams(params, true);
    auto f = fn<T>(g_next, "NVSDK_NGX_D3D12_GetParameters");
    NgxResult r = f ? f(params) : kFail;
    if (!failed(r) && params) addFgCaps(*params);
    return r;
}

EXPORT NgxResult NVSDK_NGX_D3D12_AllocateParameters(void** params)
{
    using T = NgxResult (*)(void**);
    load();
    if (g_standalone) return ownParams(params, false);
    NEXT(T, "NVSDK_NGX_D3D12_AllocateParameters", params);
}

EXPORT NgxResult NVSDK_NGX_D3D12_GetCapabilityParameters(void** params)
{
    using T = NgxResult (*)(void**);
    load();
    if (g_standalone) return ownParams(params, true);
    auto f = fn<T>(g_next, "NVSDK_NGX_D3D12_GetCapabilityParameters");
    NgxResult r = f ? f(params) : kFail;
    if (!failed(r) && params) addFgCaps(*params);
    return r;
}

EXPORT NgxResult NVSDK_NGX_D3D12_DestroyParameters(void* params)
{
    using T = NgxResult (*)(void*);
    load();
    if (g_standalone) { delete static_cast<Param*>(params); return kOk; }
    NEXT(T, "NVSDK_NGX_D3D12_DestroyParameters", params);
}

EXPORT NgxResult NVSDK_NGX_D3D12_PopulateParameters_Impl(void* params)
{
    using T = NgxResult (*)(void*);
    load();
    auto f = fn<T>(g_next, "NVSDK_NGX_D3D12_PopulateParameters_Impl");
    NgxResult r = f ? f(params) : kOk;
    addFgCaps(params);
    return r;
}

EXPORT NgxResult NVSDK_NGX_D3D12_GetScratchBufferSize(unsigned int feature, const void* params, size_t* size)
{
    using T = NgxResult (*)(unsigned int, const void*, size_t*);
    load();
    if (feature == kFeatureFG && g_fgInited) {
        auto f = fn<T>(g_fg, "NVSDK_NGX_D3D12_GetScratchBufferSize");
        return f ? f(feature, params, size) : kFail;
    }
    // no next core (#76): FG before init is not initialized yet, any other feature is not this host's
    if (g_standalone) return feature == kFeatureFG && g_fg ? kNotInit : kNotFound;
    NEXT(T, "NVSDK_NGX_D3D12_GetScratchBufferSize", feature, params, size);
}

// NVSDK_NGX_FeatureDiscoveryInfo: SDKVersion (4 bytes), then FeatureID.
EXPORT NgxResult NVSDK_NGX_D3D12_GetFeatureRequirements(void* adapter, const void* discovery, void* requirement)
{
    using T = NgxResult (*)(void*, const void*, void*);
    load();
    unsigned int feature = discovery ? reinterpret_cast<const unsigned int*>(discovery)[1] : 0;
    if (feature == kFeatureFG && g_fg) {
        auto f = fn<T>(g_fg, "NVSDK_NGX_D3D12_GetFeatureRequirements");
        NgxResult r = f ? f(adapter, discovery, requirement) : kFail;
        struct Req { int supported; unsigned minArch; char os[255]; };
        auto* q = static_cast<Req*>(requirement);
        if (q && failed(r)) {
            // the snippet asks NVAPI for the adapter (Ada identity here); answer what a Blackwell driver would
            q->supported = 0;
            q->minArch = 0x190;
            strcpy(q->os, "10.0.0");
            logf("GetFeatureRequirements(FG): dlssg 0x%08X -> answered supported", r);
            r = kOk;
        } else if (q) {
            logf("GetFeatureRequirements(FG): dlssg 0x%08X supported %d minArch 0x%x os %s", r, q->supported,
                 q->minArch, q->os);
        }
        return r;
    }
    NEXT(T, "NVSDK_NGX_D3D12_GetFeatureRequirements", adapter, discovery, requirement);
}

EXPORT NgxResult NVSDK_NGX_UpdateFeature(const void* appId, unsigned int feature)
{
    using T = NgxResult (*)(const void*, unsigned int);
    load();
    if (feature == kFeatureFG && g_fg) return kOk;
    NEXT(T, "NVSDK_NGX_UpdateFeature", appId, feature);
}

// Ray Reconstruction (feature 13) camera matrices at creation. In The Witcher 3 with DLSS-G on, Streamline creates the
// denoiser before the game's first camera constants exist, so the parameter block carries no WorldToViewMatrix or
// ViewToClipMatrix yet. d4r checks for them once, on the feature's first evaluate, and without them serves Ray
// Reconstruction from its CUDA backend for the whole session (RX 9070 XT, 1280x720 -> 1440p: about 10 ms more per
// frame). A missing matrix gets an identity placeholder in the block at creation; the host does not touch evaluates,
// and the game's own matrices replace the placeholder once it registers them (The Witcher 3 does on every evaluate).
static const unsigned int kFeatureRR = 13;

static void rrCreateMatrices(void* params)
{
    static float identity[2][16];
    static const char* const names[2] = {"WorldToViewMatrix", "ViewToClipMatrix"};
    if (!g_rrCreateMatrices || !params) return;
    for (int i = 0; i < 2; ++i) {
        void* v = nullptr;
        if (!failed(ms::getPtr(params, names[i], &v)) && v) continue;
        std::memset(identity[i], 0, sizeof identity[i]);
        for (int k = 0; k < 4; ++k) identity[i][k * 5] = 1.0f;
        ms::setPtr(params, names[i], identity[i]);
        logf("CreateFeature(Ray Reconstruction): no %s yet, identity placeholder for creation", names[i]);
    }
}

EXPORT NgxResult NVSDK_NGX_D3D12_CreateFeature(void* list, unsigned int feature, void* params, NgxHandle** handle)
{
    using T = NgxResult (*)(void*, unsigned int, void*, NgxHandle**);
    load();
    if (feature == kFeatureFG && g_fg) {
        if (!g_fgInited) { logf("CreateFeature(FG) before dlssg init"); return kNotInit; }
        if (params) {
            // OptiScaler's FlipMeterFG_Dx12 calls NGX directly and passes Width/Height, not DLSSG.Width/Height (#76)
            for (const char* axis : {"Width", "Height"}) {
                unsigned value = 0;
                const std::string key = std::string("DLSSG.") + axis;
                if ((failed(ms::getU(params, key.c_str(), &value)) || !value) && !failed(ms::getU(params, axis, &value)) && value) {
                    ms::setU(params, key.c_str(), value);
                    logf("CreateFeature(FG): %s %u taken from %s", key.c_str(), value, axis);
                }
            }
        }
        if (params && g_lite) {
            // FG Lite (DLSS-G >= 310.9.16): lighter candidate blending, no DL2Net refinement pass. DLSS-G uses it only
            // when UI recomposition is off (measured: with UserInterfaceRecompositionEnabled = 1 at create it silently
            // runs the full model), so Lite=1 also switches UI recomposition off: the HUD is interpolated with the scene.
            ms::setU(params, "DLSSG.LiteCandidateBlendingEnabled", 1);
            ms::setU(params, "DLSSG.UserInterfaceRecompositionEnabled", 0);
            logf("CreateFeature(FG): Lite=1: DLSSG.LiteCandidateBlendingEnabled = 1, UserInterfaceRecompositionEnabled = 0");
        }
        // DLSS-G's HUD model ("UI recomposition") is chosen here; what it needs comes with each evaluate (HudStep). Lite has none
        bool hudModel = false;
        if (params && g_keepHud && !g_lite) {
            unsigned own = 0;
            hudModel = failed(ms::getU(params, "DLSSG.UserInterfaceRecompositionEnabled", &own)) || !own;
            if (hudModel) ms::setU(params, "DLSSG.UserInterfaceRecompositionEnabled", 1);
        }
        auto f = fn<T>(g_fg, "NVSDK_NGX_D3D12_CreateFeature");
        NgxHandle* inner = nullptr;
        NgxResult r;
        bool compiling = false;
        {
            unsigned w = 0, hh = 0, bfmt = 0;
            if (params) {
                ms::getU(params, "DLSSG.Width", &w);
                ms::getU(params, "DLSSG.Height", &hh);
                if (failed(ms::getU(params, "DLSSG.BackbufferFormat", &bfmt)))
                    ms::getU(params, "BackbufferFormat", &bfmt);
            }
            if (g_cubin) { cux::newFeature(); cux::setCopyFmtExtent(w, hh, bfmt); }
            compiling = g_cubin && cux::kernelsPending();
            cux::FgScope scope;
            r = f ? f(list, feature, params, &inner) : kFail;
        }
        // the kernels compiled before are being loaded since; creating a feature is the moment to wait for that (not for
        // kernels that an evaluate found missing: compiling those takes long)
        if (g_cubin && !failed(r) && !compiling) cux::waitKernels(1000);
        if (hudModel) ms::setU(params, "DLSSG.UserInterfaceRecompositionEnabled", 0);   // it is the caller's, for the next one, too
        if (!failed(r) && inner && handle) {
            auto* h = new FgHandle{{0}, inner};
            h->hudModel = hudModel;
            std::lock_guard<std::mutex> l(g_lock);
            h->pub.Id = g_nextId++;
            g_handles[&h->pub] = h;
            *handle = &h->pub;
        }
        unsigned w = 0, hh = 0;
        if (params) { ms::getU(params, "DLSSG.Width", &w); ms::getU(params, "DLSSG.Height", &hh); }
        logf("CreateFeature(FG %ux%u) -> dlssg 0x%08X, handle id %u (inner id %u)", w, hh, r,
             (handle && *handle) ? (*handle)->Id : 0, inner ? inner->Id : 0);
        return r;
    }
    auto f = fn<T>(g_next, "NVSDK_NGX_D3D12_CreateFeature");
    if (feature == kFeatureRR) rrCreateMatrices(params);
    NgxResult r = f ? f(list, feature, params, handle) : kFail;
    logf("CreateFeature(feature %u) -> next 0x%08X", feature, r);
    return r;
}

static uint64_t g_evals = 0;

// GPU time of every frame-generation evaluate: timestamps around the snippet's work in the caller's command list,
// resolved into a readback buffer and read back ~100 evaluates later. Logged as medians per MultiFrameIndex.
struct GpuTimer {
    static const unsigned kSlots = 512;
    bool tried = false, ok = false;
    ID3D12QueryHeap* heap = nullptr;
    ID3D12Resource* rb = nullptr;
    double ms_per_tick = 0;
    struct Slot { uint64_t eval = 0; unsigned idx = 0, mfc = 0; };
    Slot slots[kSlots];
    uint64_t readUpTo = 0;
    std::vector<double> samples[8];
    uint64_t lastReport = 0;
    uint64_t realFrames = 0;      // evaluates with MultiFrameIndex 1 since the last report
    ULONGLONG lastReportMs = 0;

    void init(ID3D12Device* dev)
    {
        tried = true;
        D3D12_QUERY_HEAP_DESC qd{};
        qd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qd.Count = 2 * kSlots;
        if (FAILED(dev->CreateQueryHeap(&qd, IID_ID3D12QueryHeap, (void**)&heap))) return;
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width = 16 * kSlots;
        d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1; d.Format = DXGI_FORMAT_UNKNOWN;
        d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                IID_ID3D12Resource, (void**)&rb))) return;
        ID3D12CommandQueue* q = nullptr;
        D3D12_COMMAND_QUEUE_DESC cq{};
        cq.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        UINT64 freq = 0;
        if (SUCCEEDED(dev->CreateCommandQueue(&cq, IID_ID3D12CommandQueue, (void**)&q))) {
            q->GetTimestampFrequency(&freq);
            q->Release();
        }
        if (!freq) return;
        ms_per_tick = 1000.0 / (double)freq;
        ok = true;
    }
    void before(ID3D12GraphicsCommandList* cl, uint64_t n)
    {
        cl->EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * (unsigned)(n % kSlots));
    }
    void after(ID3D12GraphicsCommandList* cl, uint64_t n, unsigned idx, unsigned mfc)
    {
        unsigned s = (unsigned)(n % kSlots);
        cl->EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * s + 1);
        cl->ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * s, 2, rb, 16 * (UINT64)s);
        slots[s] = {n, idx, mfc};
        if (idx <= 1) realFrames++;
        collect(n);
    }
    void collect(uint64_t n)
    {
        // results of evaluates older than 128 are certainly on the GPU by now
        if (n < readUpTo + 192) return;
        uint64_t upto = n - 128;
        D3D12_RANGE r{0, 16 * kSlots};
        uint64_t* m = nullptr;
        if (FAILED(rb->Map(0, &r, (void**)&m)) || !m) return;
        for (uint64_t e = std::max<uint64_t>(readUpTo + 1, n > kSlots ? n - kSlots + 1 : 1); e <= upto; e++) {
            const Slot& sl = slots[e % kSlots];
            if (sl.eval != e) continue;
            uint64_t t0 = m[2 * (e % kSlots)], t1 = m[2 * (e % kSlots) + 1];
            if (t1 > t0 && sl.idx < 8) samples[sl.idx].push_back((double)(t1 - t0) * ms_per_tick);
        }
        D3D12_RANGE w{0, 0};
        rb->Unmap(0, &w);
        readUpTo = upto;
        if (n - lastReport >= 2000) report(n);
    }
    void report(uint64_t n)
    {
        lastReport = n;
        char buf[512];
        int o = snprintf(buf, sizeof buf, "GPU ms per evaluate (median/p90 by MultiFrameIndex, last %llu evals):",
                         (unsigned long long)(n - (n >= 2000 ? n - 2000 : 0)));
        double total = 0;
        for (unsigned i = 0; i < 8; i++) {
            auto& v = samples[i];
            if (v.empty()) continue;
            std::sort(v.begin(), v.end());
            double med = v[v.size() / 2], p90 = v[(v.size() * 9) / 10];
            total += med;
            o += snprintf(buf + o, sizeof buf - o, " [%u] %.3f/%.3f (n=%zu)", i, med, p90, v.size());
            v.clear();
        }
        ULONGLONG now = GetTickCount64();
        double secs = lastReportMs ? (now - lastReportMs) / 1000.0 : 0;
        o += snprintf(buf + o, sizeof buf - o, "; per real frame %.3f ms; %.1f real frames/s", total,
                      secs > 0 ? realFrames / secs : 0.0);
        if (const unsigned hud = g_hudFrames.exchange(0))
            snprintf(buf + o, sizeof buf - o, "; with the HUD's coverage in %.0f %% of them", 100.0 * hud / std::max<uint64_t>(realFrames, hud));
        lastReportMs = now;
        realFrames = 0;
        logf("%s", buf);
    }
};
static GpuTimer g_timer;

// Test captures (DumpDir/DumpAt/DumpReal in dlssg_host.ini): for DumpReal consecutive real frames starting at real
// frame DumpAt, every evaluate's parameters (text) and, at the first evaluate of each real frame, the input resources
// (copied into readback buffers after the evaluate in the same command list, written ~128 evaluates later). Used to
// replay real game frames through the D3D12 harness (--replay). Off unless DumpReal > 0.
struct Dumper {
    struct Pending { uint64_t eval; std::string file; ID3D12Resource* rb; D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp; UINT rows; UINT64 rowBytes; };
    std::vector<Pending> pend;
    uint64_t real = 0, first = 0;
    unsigned done = 0;
    unsigned polls = 0;
    bool active(unsigned idx)
    {
        if (!g_dumpReal || g_dumpDir.empty()) return false;
        // the inputs' real states, from the game's barriers, for resources() (seen from now until the trigger)
        if (!first && g_cubin) cux::trackResourceStates(true);
        if (idx <= 1) real++;
        if (real < g_dumpAt) return false;
        if (!first) {
            // starts at the first real frame after DumpDir\trigger appears (the test script creates it)
            if (idx > 1 || (polls++ & 15)) return false;
            std::wstring t = g_dumpDir + L"\\trigger";
            if (GetFileAttributesW(t.c_str()) == INVALID_FILE_ATTRIBUTES) return false;
            DeleteFileW(t.c_str());
            first = real;
            logf("dump: triggered at real frame %llu", (unsigned long long)real);
        }
        if (real >= first + g_dumpReal) { cux::trackResourceStates(false); return false; }
        return true;
    }
    static std::string narrow(const std::wstring& w) { std::string r; for (wchar_t c : w) r += (char)c; return r; }
    void writeFile(const std::string& name, const void* data, size_t n)
    {
        std::wstring p = g_dumpDir + L"\\";
        for (char c : name) p += (wchar_t)c;
        HANDLE f = CreateFileW(p.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f == INVALID_HANDLE_VALUE) { logf("dump: cannot write %s", name.c_str()); return; }
        DWORD w; WriteFile(f, data, (DWORD)n, &w, nullptr); CloseHandle(f);
    }
    void params(void* p, uint64_t eval, unsigned rf, unsigned idx)
    {
        static const char* fl[] = {"MvecScaleX", "MvecScaleY", "JitterOffsetX", "JitterOffsetY", "CameraPinholeOffsetX",
            "CameraPinholeOffsetY", "CameraPosX", "CameraPosY", "CameraPosZ", "CameraUpX", "CameraUpY", "CameraUpZ",
            "CameraRightX", "CameraRightY", "CameraRightZ", "CameraFwdX", "CameraFwdY", "CameraFwdZ", "CameraNear",
            "CameraFar", "CameraFOV", "CameraAspectRatio", "LinearizedDepth_Scale", "LinearizedDepth_NearFarPartition",
            "MinRelativeLinearDepthObjectSeparation", "BidirectionalDistortionFieldLowPrecision.Bias",
            "BidirectionalDistortionFieldLowPrecision.Scale", "MvecInvalidValue", "TargetFrameRate"};
        static const char* ui[] = {"Width", "Height", "BackbufferFormat", "ColorBuffersHDR", "DepthInverted",
            "CameraMotionIncluded", "Reset", "AutomodeOverrideReset", "NotRenderingGameFrames", "OrthoProjection",
            "InvertXAxis", "InvertYAxis", "MvecDilated", "MvecJittered", "MenuDetectionEnabled", "MultiFrameCount",
            "MultiFrameIndex", "EvalFlags", "FullscreenMode", "DynamicResolution", "InternalWidth", "InternalHeight",
            "UserInterfaceRecompositionEnabled", "ResourceAlwaysProvidedFlags", "ResourceNeverProvidedFlags",
            "BidirectionalDistortionFieldLowPrecision.IsLowPrecision", "OutputDisableInterpolation",
            "InputBackbufferSubrectBaseX", "InputBackbufferSubrectBaseY", "InputBackbufferSubrectWidth",
            "InputBackbufferSubrectHeight", "MVecsSubrectBaseX", "MVecsSubrectBaseY", "MVecsSubrectWidth",
            "MVecsSubrectHeight", "DepthSubrectBaseX", "DepthSubrectBaseY", "DepthSubrectWidth", "DepthSubrectHeight",
            "HUDLessSubrectBaseX", "HUDLessSubrectBaseY", "HUDLessSubrectWidth", "HUDLessSubrectHeight",
            "UISubrectBaseX", "UISubrectBaseY", "UISubrectWidth", "UISubrectHeight", "UIAlphaSubrectBaseX",
            "UIAlphaSubrectBaseY", "UIAlphaSubrectWidth", "UIAlphaSubrectHeight", "OutputInterpolatedSubrectBaseX",
            "OutputInterpolatedSubrectBaseY", "OutputInterpolatedSubrectWidth", "OutputInterpolatedSubrectHeight",
            "OutputRealSubrectBaseX", "OutputRealSubrectBaseY", "OutputRealSubrectWidth", "OutputRealSubrectHeight",
            "BackbufferSubrectBaseX", "BackbufferSubrectBaseY", "BackbufferSubrectWidth", "BackbufferSubrectHeight"};
        static const char* mats[] = {"CameraViewToClip", "ClipToCameraView", "ClipToLensClip", "ClipToPrevClip", "PrevClipToClip"};
        static const char* res[] = {"Backbuffer", "HUDLess", "Depth", "MVecs", "UI", "UIAlpha",
            "BidirectionalDistortionField", "OutputInterpolated", "OutputReal"};
        std::string t;
        char b[512];
        snprintf(b, sizeof b, "eval %llu real %u index %u\n", (unsigned long long)eval, rf, idx); t += b;
        for (auto n : fl) {
            float v; std::string k = std::string("DLSSG.") + n;
            if (!failed(ms::getF(p, k.c_str(), &v))) { snprintf(b, sizeof b, "f %s %.9g\n", k.c_str(), v); t += b; }
        }
        for (auto n : ui) {
            unsigned v; std::string k = std::string("DLSSG.") + n;
            if (!failed(ms::getU(p, k.c_str(), &v))) { snprintf(b, sizeof b, "u %s %u\n", k.c_str(), v); t += b; }
        }
        unsigned long long id = 0;
        if (!failed(ms::getULL(p, "DLSSG.BackbufferFrameID", &id))) { snprintf(b, sizeof b, "ull DLSSG.BackbufferFrameID %llu\n", id); t += b; }
        for (auto n : mats) {
            void* m = nullptr; std::string k = std::string("DLSSG.") + n;
            if (!failed(ms::getPtr(p, k.c_str(), &m)) && m) {
                const float* f = (const float*)m;
                int o = snprintf(b, sizeof b, "m %s", k.c_str());
                for (int i = 0; i < 16; i++) o += snprintf(b + o, sizeof b - o, " %.9g", f[i]);
                snprintf(b + o, sizeof b - o, "\n"); t += b;
            }
        }
        for (auto n : res) {
            ID3D12Resource* r = nullptr; std::string k = std::string("DLSSG.") + n;
            if (!failed(ms::getD3D12(p, k.c_str(), &r)) && r) {
                D3D12_RESOURCE_DESC d = r->GetDesc();
                unsigned state = 0;
                const bool known = cux::resourceState(r, &state);
                snprintf(b, sizeof b, "r %s %p %llux%u fmt %u flags 0x%x state %s0x%x\n", k.c_str(), (void*)r,
                         (unsigned long long)d.Width, d.Height, (unsigned)d.Format, (unsigned)d.Flags,
                         known ? "" : "unknown ", state);
                t += b;
            }
        }
        snprintf(b, sizeof b, "params_r%02u_e%u.txt", rf, idx);
        writeFile(b, t.data(), t.size());
    }
    void resources(ID3D12GraphicsCommandList* cl, void* p, uint64_t eval, unsigned rf)
    {
        static const char* res[] = {"Backbuffer", "HUDLess", "Depth", "MVecs", "UI", "UIAlpha", "BidirectionalDistortionField"};
        auto* dev = static_cast<ID3D12Device*>(g_device);
        for (auto n : res) {
            ID3D12Resource* r = nullptr; std::string k = std::string("DLSSG.") + n;
            if (failed(ms::getD3D12(p, k.c_str(), &r)) || !r) continue;
            // The copy needs the resource's real state. This assumed ALL_SHADER_RESOURCE, but a backbuffer is often in
            // PRESENT/RENDER_TARGET and depth in DEPTH_*: the mismatched transition hung the GPU right after
            // "dump: triggered" (#72, only the params files were written). Unknown state: skip the copy, never guess.
            unsigned tracked = 0;
            if (!cux::resourceState(r, &tracked)) {
                logf("dump: %s skipped (no transition of it seen, its state is unknown)", n);
                continue;
            }
            const auto state = (D3D12_RESOURCE_STATES)tracked;
            // COMMON promotes to COPY_SOURCE by itself; a read state that includes COPY_SOURCE needs no transition
            const bool transition = state != D3D12_RESOURCE_STATE_COMMON && !(state & D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_RESOURCE_DESC d = r->GetDesc();
            if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count != 1) {
                logf("dump: %s skipped (not a single-sample 2D texture)", n);
                continue;
            }
            Pending pe{}; UINT64 total = 0;
            dev->GetCopyableFootprints(&d, 0, 1, 0, &pe.fp, &pe.rows, &pe.rowBytes, &total);
            D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_READBACK;
            // whole rows, as flush() maps and writes them: the footprint's total ends with the last row's pixels, and a Map
            // range beyond the buffer fails (1708-wide motion and depth were left out of the capture without a word)
            total = std::max<UINT64>(total, (UINT64)pe.fp.Footprint.RowPitch * pe.rows);
            D3D12_RESOURCE_DESC bd{}; bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; bd.Width = total; bd.Height = 1;
            bd.DepthOrArraySize = 1; bd.MipLevels = 1; bd.Format = DXGI_FORMAT_UNKNOWN; bd.SampleDesc.Count = 1;
            bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                    IID_ID3D12Resource, (void**)&pe.rb))) { logf("dump: readback alloc failed"); continue; }
            D3D12_RESOURCE_BARRIER br{}; br.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            br.Transition.pResource = r; br.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            br.Transition.StateBefore = state;
            br.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            if (transition) cl->ResourceBarrier(1, &br);
            D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
            dst.pResource = pe.rb; dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; dst.PlacedFootprint = pe.fp;
            src.pResource = r; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; src.SubresourceIndex = 0;
            cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            std::swap(br.Transition.StateBefore, br.Transition.StateAfter);
            if (transition) cl->ResourceBarrier(1, &br);
            char b[256];
            snprintf(b, sizeof b, "res_r%02u_%s_%llux%u_fmt%u_pitch%u.bin", rf, n, (unsigned long long)d.Width, d.Height,
                     (unsigned)d.Format, pe.fp.Footprint.RowPitch);
            pe.file = b; pe.eval = eval;
            pend.push_back(pe);
        }
    }
    void flush(uint64_t eval, bool all = false)
    {
        for (size_t i = 0; i < pend.size();) {
            Pending& pe = pend[i];
            if (!all && eval < pe.eval + 128) { i++; continue; }
            void* m = nullptr; D3D12_RANGE rr{0, (SIZE_T)(pe.fp.Footprint.RowPitch * pe.rows)};
            if (SUCCEEDED(pe.rb->Map(0, &rr, &m)) && m) {
                writeFile(pe.file, m, (size_t)pe.fp.Footprint.RowPitch * pe.rows);
                D3D12_RANGE w{0, 0}; pe.rb->Unmap(0, &w);
                logf("dump: wrote %s", pe.file.c_str());
            } else {
                logf("dump: cannot map %s", pe.file.c_str());
            }
            pe.rb->Release();
            pend.erase(pend.begin() + i);
        }
    }
};
static Dumper g_dump;

// DLSS-G's rectangles: base and size, the whole texture when they are not set
static D3D12_BOX rectangle(void* params, const std::string& what, const D3D12_RESOURCE_DESC& d)
{
    unsigned x = 0, y = 0, w = 0, h = 0;
    ms::getU(params, (what + "SubrectBaseX").c_str(), &x);
    ms::getU(params, (what + "SubrectBaseY").c_str(), &y);
    ms::getU(params, (what + "SubrectWidth").c_str(), &w);
    ms::getU(params, (what + "SubrectHeight").c_str(), &h);
    x = std::min<unsigned>(x, (unsigned)d.Width), y = std::min<unsigned>(y, d.Height);
    w = std::min<unsigned>(w ? w : ~0u, (unsigned)d.Width - x), h = std::min<unsigned>(h ? h : ~0u, d.Height - y);
    return D3D12_BOX{x, y, 0, x + w, y + h, 1};
}

// The evidence for camfix::Trust: now and then some rows of a frame's depth and motion vectors are copied out and, 128
// evaluates later, compared with the camera's motion as rebuilt for that frame (EvalFixup::fixMotion).
struct MotionCheck {
    static constexpr uint64_t kLater = 128, kSeldom = 2000;
    struct Plane { ID3D12Resource* texture; D3D12_RESOURCE_STATES state; D3D12_BOX box; };   // box: DLSS-G's rectangle
    ID3D12Device* device = nullptr;
    ID3D12Resource* buffer = nullptr;
    UINT64 size = 0;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT at[2] = {};   // depth, motion vectors
    D3D12_BOX box[2] = {};
    DXGI_FORMAT format[2] = {};
    bool whole[2] = {};
    float matrices[1 + camfix::kDoubts][16] = {}, scale[2] = {}, sky = 0;
    uint64_t asked = 0, next = 0;   // the evaluate of the copy under way (0: none), and the first that may ask again
    camfix::Trust trust;
    bool told = false;

    bool due(uint64_t n) const { return !asked && n >= next; }

    static unsigned pixelSize(DXGI_FORMAT f)   // of the formats read here
    {
        switch (f) {
        case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_D16_UNORM: return 2;
        case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_D32_FLOAT:
        case DXGI_FORMAT_R32G8X24_TYPELESS: case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
        case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_D24_UNORM_S8_UINT: case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
        case DXGI_FORMAT_R16G16_TYPELESS: case DXGI_FORMAT_R16G16_FLOAT: return 4;
        case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT:
        case DXGI_FORMAT_R32G32_TYPELESS: case DXGI_FORMAT_R32G32_FLOAT: return 8;
        case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT: return 16;
        default: return 0;
        }
    }
    static float half(const uint8_t* p)
    {
        uint16_t h;
        std::memcpy(&h, p, 2);
        const int e = (h >> 10) & 31, m = h & 1023;
        const float v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(1024.0f + m, e - 25) : std::ldexp(float(m), -24);
        return h & 0x8000 ? -v : v;
    }
    static float real(const uint8_t* p)
    {
        float v;
        std::memcpy(&v, p, 4);
        return v;
    }
    static float depthAt(const uint8_t* p, DXGI_FORMAT f)
    {
        uint32_t v = 0;
        switch (f) {
        case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_D16_UNORM:
            std::memcpy(&v, p, 2);
            return v / 65535.0f;
        case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_D24_UNORM_S8_UINT: case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
            std::memcpy(&v, p, 4);
            return (v & 0xffffff) / 16777215.0f;
        default: return real(p);
        }
    }

    UINT rowOf(int i, int r) const { return box[i].top + UINT(camfix::place(r, camfix::kRows) * (box[i].bottom - box[i].top)); }

    void ask(ID3D12GraphicsCommandList* cl, ID3D12Device* dev, uint64_t n, const Plane (&planes)[2],
             const float (&vectorScale)[2], const FgHandle& frame)
    {
        D3D12_RESOURCE_BARRIER to[2] = {}, back[2] = {};
        UINT transitions = 0;
        UINT64 total = 0;
        next = n + kSeldom;   // for a frame that cannot be read
        std::copy(frame.clipToPrevClip, frame.clipToPrevClip + 16, matrices[0]);
        if (!camfix::doubts(frame.camera, frame.cameraBefore, matrices + 1)) return;
        for (int i = 0; i < 2; ++i) {
            const D3D12_RESOURCE_DESC d = planes[i].texture->GetDesc();
            if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count != 1 || !pixelSize(d.Format)) return;
            UINT rows = 0;
            UINT64 rowBytes = 0, bytes = 0;
            dev->GetCopyableFootprints(&d, 0, 1, total, &at[i], &rows, &rowBytes, &bytes);
            box[i] = planes[i].box, format[i] = d.Format;
            whole[i] = (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;   // D3D12 copies those in one piece only
            if (!whole[i]) at[i].Footprint.Height = rows = camfix::kRows;
            total = (at[i].Offset + UINT64(at[i].Footprint.RowPitch) * rows + 511) & ~511ull;
            if (planes[i].state & D3D12_RESOURCE_STATE_COPY_SOURCE) continue;
            to[transitions].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            to[transitions].Transition = {planes[i].texture, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, planes[i].state,
                                          D3D12_RESOURCE_STATE_COPY_SOURCE};
            back[transitions] = to[transitions];
            std::swap(back[transitions].Transition.StateBefore, back[transitions].Transition.StateAfter);
            ++transitions;
        }
        if (total > size || dev != device) {   // the old one is idle: its copy has been answered
            if (buffer) buffer->Release();
            buffer = nullptr, size = 0, device = dev;
            const D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_READBACK};
            D3D12_RESOURCE_DESC b{};
            b.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER, b.Width = total, b.Height = b.DepthOrArraySize = b.MipLevels = 1;
            b.SampleDesc.Count = 1, b.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            if (FAILED(dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                    __uuidof(ID3D12Resource), (void**)&buffer))) return;
            size = total;
        }
        if (transitions) cl->ResourceBarrier(transitions, to);
        for (int i = 0; i < 2; ++i) {
            D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
            dst.pResource = buffer, dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, dst.PlacedFootprint = at[i];
            src.pResource = planes[i].texture, src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            if (whole[i]) cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            for (int r = 0; r < camfix::kRows && !whole[i]; ++r) {
                const D3D12_BOX row{0, rowOf(i, r), 0, at[i].Footprint.Width, rowOf(i, r) + 1, 1};
                cl->CopyTextureRegion(&dst, 0, UINT(r), 0, &src, &row);
            }
        }
        if (transitions) cl->ResourceBarrier(transitions, back);
        scale[0] = vectorScale[0], scale[1] = vectorScale[1], sky = frame.camera.inverted ? 0.0f : 1.0f, asked = n;
    }

    void answer(uint64_t n)
    {
        if (!asked || n < asked + kLater) return;
        asked = 0, next = n;
        const D3D12_RANGE all{0, SIZE_T(size)}, none{0, 0};
        uint8_t* data = nullptr;
        if (FAILED(buffer->Map(0, &all, (void**)&data)) || !data) return;
        const auto pixel = [&](int i, int column, int row) {
            const UINT x = box[i].left + UINT(camfix::place(column, camfix::kColumns) * (box[i].right - box[i].left));
            const UINT y = whole[i] ? rowOf(i, row) : UINT(row);
            return data + at[i].Offset + size_t(y) * at[i].Footprint.RowPitch + size_t(x) * pixelSize(at[i].Footprint.Format);
        };
        const bool halves = pixelSize(format[1]) == 4 || format[1] == DXGI_FORMAT_R16G16B16A16_TYPELESS ||
                            format[1] == DXGI_FORMAT_R16G16B16A16_FLOAT;
        const camfix::Motion m = camfix::compare(
            matrices, float(box[1].right - box[1].left), float(box[1].bottom - box[1].top),
            [&](int column, int row, float* depth, float* x, float* y) {
                const uint8_t* vector = pixel(1, column, row);
                *depth = depthAt(pixel(0, column, row), format[0]);
                *x = (halves ? half(vector) : real(vector)) * scale[0];
                *y = (halves ? half(vector + 2) : real(vector + 4)) * scale[1];
                return *depth != sky;
            });
        buffer->Unmap(0, &none);
        const bool before = trust.given();
        if (!trust.judge(m)) return;
        if (trust.settled()) next = n + kSeldom;
        if (trust.given() == before && (told || (!trust.against && trust.answers < 8))) return;
        told = true;
        logf("Evaluate(FG): the caller says where the camera is, not how it moved. The motion rebuilt from that leaves %.2f of the "
             "picture's %.2f pixels (medians): %s", m.left[0], m.seen,
             trust.given()   ? "DLSS-G gets it from now on (CameraMotion=0 in dlssg_host.ini turns this off)"
             : trust.against ? "not used"
                             : "not used before it has explained a turn to the side, one up or down and a change of place");
    }
};
static MotionCheck g_motionCheck;

// Corrections to an evaluate's parameters for callers that do not follow Streamline's contract (#76), undone once
// DLSS-G has recorded, as the caller owns the parameter block and the resources' states:
// - DLSSG.ClipToPrevClip / PrevClipToClip / ClipToLensClip passed as all zeros (some OptiScaler/Streamline paths) break
//   DLSS-G's reprojection (heavy ghosting and warping): an identity matrix stands in.
// - ClipToPrevClip and PrevClipToClip empty or an identity although the camera moves (OptiScaler's own frame generation
//   outputs, always): both are built from the position and axes that such callers do pass on, see fixMotion.
// - DLSSG.CameraViewToClip / ClipToCameraView passed as zeros or not finite, and a CameraAspectRatio that is no number
//   (OptiScaler with some games' FSR frame generation, camera_fix.h): both are built from the near and far plane, the
//   field of view and the back buffer's size.
// - OptiScaler's FlipMeterFG_Dx12 (AMD frame pacing) calls NGX directly with DLSSG.IsRecording = 1: its depth, motion
//   and HUD-less inputs are still in COPY_DEST, and it fills only BackbufferSubrect*, not InputBackbufferSubrect*. A
//   state the barrier tracker has seen is used instead of COPY_DEST (a mismatched transition hangs the GPU, as in #72).
//   Newer Streamline versions set IsRecording as well. FlipMeterBridge=0 turns this part off.
// DLSSG.MvecScaleX/Y stay as the caller set them: DLSS-G takes them in motion vector pixels (1.0 for vectors in pixels)
// and divides by the motion vectors' size itself. Dividing here as well left it without motion: the full model then
// guesses it from the two pictures (-5 to -10 dB against the exact frame in a camera turn), Lite only cross-fades them.
struct EvalFixup {
    static constexpr int kMatrices = 3, kInputs = 3;
    void* p = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    FgHandle& feature;
    uint64_t evaluate = 0;
    bool newFrame = true;   // the first generated frame of a real one
    void* savedMatrix[kMatrices] = {};
    void* savedView[2] = {};
    float viewToClip[16], clipToView[16], savedAspect = 0.0f;
    bool aspectFixed = false;
    D3D12_RESOURCE_BARRIER barriers[kInputs] = {};
    UINT transitions = 0;

    static constexpr const char* kMatrixKeys[kMatrices] = {"DLSSG.ClipToPrevClip", "DLSSG.PrevClipToClip", "DLSSG.ClipToLensClip"};

    static bool zero(const void* matrix)
    {
        const float* f = static_cast<const float*>(matrix);
        for (int i = 0; i < 16; ++i)
            if (f[i] != 0.0f) return false;
        return true;
    }
    static bool identical(const void* matrix)   // an identity
    {
        const float* f = static_cast<const float*>(matrix);
        for (int i = 0; i < 16; ++i)
            if (f[i] != (i % 5 ? 0.0f : 1.0f)) return false;
        return true;
    }

    bool readCamera(camfix::Camera& c) const
    {
        const auto axis = [&](const char* name, float* v) {
            const std::string key = std::string("DLSSG.Camera") + name;
            return !failed(ms::getF(p, (key + "X").c_str(), v)) && !failed(ms::getF(p, (key + "Y").c_str(), v + 1)) &&
                   !failed(ms::getF(p, (key + "Z").c_str(), v + 2));
        };
        unsigned inverted = 0;
        ms::getU(p, "DLSSG.DepthInverted", &inverted);
        c.inverted = inverted != 0;
        return axis("Pos", c.pos) && axis("Right", c.right) && axis("Up", c.up) && axis("Fwd", c.forward) &&
               !failed(ms::getF(p, "DLSSG.CameraNear", &c.nearPlane)) && !failed(ms::getF(p, "DLSSG.CameraFar", &c.farPlane)) &&
               !failed(ms::getF(p, "DLSSG.CameraFOV", &c.fov)) &&
               !failed(ms::getF(p, "DLSSG.CameraAspectRatio", &c.aspect)) && camfix::usable(c);
    }

    // How the camera moved since the last real frame, from where it was then and is now. DLSS-G reprojects with it: with an
    // identity, frames of recorded Cyberpunk 2077 scenes were 0.1 to 0.8 dB further from the real ones (most in turns).
    // Never where the caller has a motion of its own, and only once it has explained motion vectors (MotionCheck).
    void fixMotion()
    {
        void* motion[2] = {};
        for (int i = 0; i < 2; ++i)
            if (failed(ms::getPtr(p, kMatrixKeys[i], &motion[i])) || !motion[i] || !identical(motion[i])) {
                feature.cameraSet = feature.cameraMoved = false;
                return;
            }
        if (newFrame) {   // the real frame's other generated frames take the same motion
            feature.cameraBefore = feature.camera;
            unsigned reset = 0, flat = 0;
            ms::getU(p, "DLSSG.Reset", &reset);
            ms::getU(p, "DLSSG.OrthoProjection", &flat);
            const bool known = feature.cameraSet && !reset;
            feature.cameraSet = !flat && readCamera(feature.camera);
            feature.cameraMoved = known && feature.cameraSet &&
                                  camfix::reprojection(feature.camera, feature.cameraBefore, feature.clipToPrevClip) &&
                                  camfix::reprojection(feature.cameraBefore, feature.camera, feature.prevClipToClip);
        }
        if (!feature.cameraMoved || !(g_motionCheck.trust.given() || g_cameraMotion == 2)) return;
        float* rebuilt[2] = {feature.clipToPrevClip, feature.prevClipToClip};
        for (int i = 0; i < 2; ++i) {
            if (!savedMatrix[i]) savedMatrix[i] = motion[i];
            ms::setPtr(p, kMatrixKeys[i], rebuilt[i]);
        }
    }

    // A copy of this frame's depth and motion vectors for MotionCheck, when one is due. state: what they are in now; -1 is
    // not known, and a copy out of a texture in another state than named hangs the GPU (#72).
    void checkMotion(ID3D12Resource* const* textures, const int* state)
    {
        g_motionCheck.answer(evaluate);
        if (!newFrame || !feature.cameraMoved || !g_motionCheck.due(evaluate) || state[0] < 0 || state[1] < 0 || !g_device) return;
        unsigned included = 1;   // the camera's motion, in the motion vectors
        float scale[2] = {};
        ms::getU(p, "DLSSG.CameraMotionIncluded", &included);
        if (!included || failed(ms::getF(p, "DLSSG.MvecScaleX", &scale[0])) || failed(ms::getF(p, "DLSSG.MvecScaleY", &scale[1])))
            return;
        MotionCheck::Plane planes[2] = {};
        for (int i = 0; i < 2; ++i)
            planes[i] = {textures[i], D3D12_RESOURCE_STATES(state[i]),
                         rectangle(p, i ? "DLSSG.MVecs" : "DLSSG.Depth", textures[i]->GetDesc())};
        g_motionCheck.ask(cl, static_cast<ID3D12Device*>(g_device), evaluate, planes, scale, feature);
    }

    void fixCamera()
    {
        static constexpr const char *kView = "DLSSG.CameraViewToClip", *kInverse = "DLSSG.ClipToCameraView",
                                    *kAspect = "DLSSG.CameraAspectRatio";
        float aspect = 0.0f;
        if (!failed(ms::getF(p, kAspect, &aspect)) && !(std::isfinite(aspect) && aspect > 0.0f)) {
            ID3D12Resource* back = nullptr;
            if (!failed(ms::getD3D12(p, "DLSSG.Backbuffer", &back)) && back) {
                const D3D12_RESOURCE_DESC d = back->GetDesc();
                savedAspect = aspect;
                aspectFixed = true;
                aspect = float(d.Width) / float(d.Height);
                ms::setF(p, kAspect, aspect);
            }
        }
        void *view = nullptr, *inverse = nullptr;
        if (failed(ms::getPtr(p, kView, &view)) || !view || failed(ms::getPtr(p, kInverse, &inverse)) || !inverse) return;
        if (camfix::usable(static_cast<const float*>(view)) && camfix::usable(static_cast<const float*>(inverse))) return;
        float nearPlane = 0.0f, farPlane = 0.0f, fov = 0.0f;
        unsigned inverted = 0;
        ms::getF(p, "DLSSG.CameraNear", &nearPlane);
        ms::getF(p, "DLSSG.CameraFar", &farPlane);
        ms::getF(p, "DLSSG.CameraFOV", &fov);
        ms::getU(p, "DLSSG.DepthInverted", &inverted);
        const bool built = camfix::projection(nearPlane, farPlane, fov, aspect, inverted != 0, viewToClip, clipToView);
        if (built) {
            savedView[0] = view;
            savedView[1] = inverse;
            ms::setPtr(p, kView, viewToClip);
            ms::setPtr(p, kInverse, clipToView);
        }
        static std::atomic<bool> logged[2] = {};
        if (!logged[built].exchange(true))
            logf("Evaluate(FG): the caller gave no camera projection; %s (near %g, far %g, fov %g, aspect %g, inverted "
                 "depth %u; logged once)", built ? "built one" : "its values are not enough to build one", nearPlane, farPlane,
                 fov, aspect, inverted);
    }

    EvalFixup(void* params, ID3D12GraphicsCommandList* list, FgHandle& handle, uint64_t number, unsigned index)
        : p(params), cl(list), feature(handle), evaluate(number), newFrame(index <= 1)
    {
        if (!p) return;
        static float identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        static std::atomic<bool> loggedMatrix{false};
        for (int i = 0; i < kMatrices; ++i) {
            void* m = nullptr;
            if (failed(ms::getPtr(p, kMatrixKeys[i], &m)) || !m || !zero(m)) continue;
            savedMatrix[i] = m;
            ms::setPtr(p, kMatrixKeys[i], identity);
            if (!loggedMatrix.exchange(true))
                logf("Evaluate(FG): %s is all zeros; an identity matrix stands in (logged once)", kMatrixKeys[i]);
        }
        fixCamera();
        if (g_cameraMotion) fixMotion();
        unsigned recording = 0;
        if (!g_flipMeterBridge || !cl || failed(ms::getU(p, "DLSSG.IsRecording", &recording)) || recording != 1) return;
        static const char* inputs[kInputs] = {"DLSSG.Depth", "DLSSG.MVecs", "DLSSG.HUDLess"};
        // Streamline passes OutputDisableInterpolation. Its inputs seem to take the transition from COPY_DEST just as well, but
        // that is no reason to copy out of them.
        ID3D12Resource *flag = nullptr, *textures[kInputs] = {};
        const bool flipMeter = failed(ms::getD3D12(p, "DLSSG.OutputDisableInterpolation", &flag)) || !flag;
        int state[kInputs] = {-1, -1, -1};
        for (int i = 0; i < kInputs; ++i) {
            ID3D12Resource* r = nullptr;
            if (failed(ms::getD3D12(p, inputs[i], &r)) || !r) continue;
            bool seen = false;
            for (UINT j = 0; j < transitions; ++j) seen |= barriers[j].Transition.pResource == r;
            if (seen) continue;
            unsigned tracked = 0;
            const bool known = g_cubin && cux::resourceState(r, &tracked);
            const auto before = known ? (D3D12_RESOURCE_STATES)tracked : D3D12_RESOURCE_STATE_COPY_DEST;
            const bool readable = before & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            textures[i] = r;
            if (known || flipMeter) state[i] = readable ? before : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            if (readable) continue; // as it is
            D3D12_RESOURCE_BARRIER& b = barriers[transitions++];
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = r;
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            b.Transition.StateBefore = before;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        }
        if (transitions) cl->ResourceBarrier(transitions, barriers);
        if (g_cameraMotion == 1) checkMotion(textures, state);
        unsigned inputWidth = 0, w = 0, h = 0, x = 0, y = 0;
        if ((failed(ms::getU(p, "DLSSG.InputBackbufferSubrectWidth", &inputWidth)) || !inputWidth) &&
            !failed(ms::getU(p, "DLSSG.BackbufferSubrectWidth", &w)) && w &&
            !failed(ms::getU(p, "DLSSG.BackbufferSubrectHeight", &h)) && h) {
            ms::getU(p, "DLSSG.BackbufferSubrectBaseX", &x);
            ms::getU(p, "DLSSG.BackbufferSubrectBaseY", &y);
            ms::setU(p, "DLSSG.InputBackbufferSubrectBaseX", x);
            ms::setU(p, "DLSSG.InputBackbufferSubrectBaseY", y);
            ms::setU(p, "DLSSG.InputBackbufferSubrectWidth", w);
            ms::setU(p, "DLSSG.InputBackbufferSubrectHeight", h);
        }
        static std::atomic<bool> loggedBridge{false};
        if (!loggedBridge.exchange(true)) {
            float sx = 0.0f, sy = 0.0f;
            ms::getF(p, "DLSSG.MvecScaleX", &sx);
            ms::getF(p, "DLSSG.MvecScaleY", &sy);
            logf("Evaluate(FG): IsRecording = 1 (OptiScaler FlipMeter or Streamline): MvecScale %.6f,%.6f, %u input "
                 "transition%s (FlipMeterBridge=0 in dlssg_host.ini turns this off; logged once)", sx, sy, transitions,
                 transitions == 1 ? "" : "s");
        }
    }

    ~EvalFixup()
    {
        if (!p) return;
        if (transitions) {
            for (UINT i = 0; i < transitions; ++i)
                std::swap(barriers[i].Transition.StateBefore, barriers[i].Transition.StateAfter);
            cl->ResourceBarrier(transitions, barriers);
        }
        for (int i = 0; i < kMatrices; ++i)
            if (savedMatrix[i]) ms::setPtr(p, kMatrixKeys[i], savedMatrix[i]);
        if (savedView[0]) {
            ms::setPtr(p, "DLSSG.CameraViewToClip", savedView[0]);
            ms::setPtr(p, "DLSSG.ClipToCameraView", savedView[1]);
        }
        if (aspectFixed) ms::setF(p, "DLSSG.CameraAspectRatio", savedAspect);
    }
};

// The back buffer's part DLSS-G takes (OptiScaler's flip meter sets BackbufferSubrect* only, see EvalFixup)
static D3D12_BOX backRectangle(void* params, const D3D12_RESOURCE_DESC& d)
{
    unsigned own = 0;
    ms::getU(params, "DLSSG.InputBackbufferSubrectWidth", &own);
    return rectangle(params, own ? "DLSSG.InputBackbuffer" : "DLSSG.Backbuffer", d);
}

// The HUD for DLSS-G's HUD model, for one evaluate: its coverage, worked out from the caller's pictures with and without the HUD
// (hud_coverage.h). Only where d4r chose that model (CreateFeature).
// DLSS-G starts anew, and shows a real frame instead of a generated one, whenever the coverage or the picture without the HUD
// comes or goes. So both stay once DLSS-G has them. While the two pictures do not differ by a HUD (a fade, a menu over the whole
// screen), the finished one stands in for the other and the coverage is 0: that is a picture without a HUD.
// A game whose pictures never differ by a HUD soon gets the frames DLSS-G makes without its HUD model: for them it must miss
// either the picture without the HUD or the HUD and its coverage.
struct HudStep {
    enum { kAlpha, kHud, kBare, kInputs };
    static constexpr const char* kInput[kInputs] = {"DLSSG.UIAlpha", "DLSSG.UI", "DLSSG.HUDLess"};
    static constexpr const char* kPlace[8] = {"DLSSG.UIAlphaSubrectBaseX", "DLSSG.UIAlphaSubrectBaseY", "DLSSG.UIAlphaSubrectWidth",
                                              "DLSSG.UIAlphaSubrectHeight", "DLSSG.HUDLessSubrectBaseX", "DLSSG.HUDLessSubrectBaseY",
                                              "DLSSG.HUDLessSubrectWidth", "DLSSG.HUDLessSubrectHeight"};
    static constexpr unsigned kPatience = 300;   // real frames for a HUD to show up, a few seconds
    void* p = nullptr;   // null: DLSS-G gets the caller's inputs as they are
    ID3D12Resource* given[kInputs] = {};
    unsigned place[8] = {};

    // newFrame: the first generated frame of a real one. After EvalFixup, which brings the inputs into the state DLSS-G takes.
    HudStep(void* params, ID3D12GraphicsCommandList* cl, FgHandle& feature, bool newFrame)
    {
        if (!feature.hudModel || !params || !cl || !g_device) return;
        for (int i = 0; i < kInputs; ++i)
            if (failed(ms::getD3D12(params, kInput[i], &given[i]))) given[i] = nullptr;
        ID3D12Resource* back = nullptr;
        if (failed(ms::getD3D12(params, "DLSSG.Backbuffer", &back))) back = nullptr;
        const bool keep = feature.hud == FgHandle::kHeld || feature.hud == FgHandle::kHud;   // DLSS-G has both
        if (!given[kBare] && !keep) return;
        hud::Picture finished, bare;
        unsigned size[2] = {};
        const bool usable = back && (keep || given[kBare] != back) && pictures(params, back, finished, bare, size) && ready(feature, size);
        if (usable && newFrame) look(feature, cl, finished, bare);
        const bool known = usable && feature.hud != FgHandle::kNoHud;
        if (!known && !given[kAlpha] && !given[kHud]) return;
        p = params;
        for (int i = 0; i < 8; ++i) ms::getU(p, kPlace[i], &place[i]);
        if (!known) {
            ms::setD3D12(p, kInput[kBare], nullptr);
            return;
        }
        ms::setD3D12(p, kInput[kAlpha], feature.hudPass->coverage());
        ms::setD3D12(p, kInput[kHud], nullptr);
        for (int i = 0; i < 4; ++i) ms::setU(p, kPlace[i], i < 2 ? 0 : size[i - 2]);
        if (feature.hud == FgHandle::kHud && given[kBare]) return;
        ms::setD3D12(p, kInput[kBare], finished.texture);
        const unsigned at[4] = {finished.x, finished.y, size[0], size[1]};
        for (int i = 0; i < 4; ++i) ms::setU(p, kPlace[4 + i], at[i]);
    }

    ~HudStep()
    {
        if (!p) return;
        for (int i = 0; i < kInputs; ++i) ms::setD3D12(p, kInput[i], given[i]);
        for (int i = 0; i < 8; ++i) ms::setU(p, kPlace[i], place[i]);
    }

private:
    // Two pictures of the same size in formats the pass takes. Without one without the HUD, both are the finished one.
    bool pictures(void* params, ID3D12Resource* back, hud::Picture& finished, hud::Picture& bare, unsigned (&size)[2]) const
    {
        for (int i = 0; i < 2; ++i) {
            ID3D12Resource* const r = i && given[kBare] ? given[kBare] : back;
            const D3D12_RESOURCE_DESC d = r->GetDesc();
            const D3D12_BOX box = r == back ? backRectangle(params, d) : rectangle(params, "DLSSG.HUDLess", d);
            const unsigned w = box.right - box.left, h = box.bottom - box.top;
            if (!i) size[0] = w, size[1] = h;
            hud::Picture& picture = i ? bare : finished;
            picture = {r, hud::viewFormat(d.Format), box.left, box.top};
            const bool plain = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.DepthOrArraySize == 1 && d.SampleDesc.Count == 1;
            if (!plain || picture.format == DXGI_FORMAT_UNKNOWN || !w || !h || w != size[0] || h != size[1]) return false;
        }
        return true;
    }

    static bool ready(FgHandle& feature, const unsigned (&size)[2])
    {
        if (!feature.hudPass) feature.hudPass = std::make_unique<hud::Pass>();
        hud::Pass& pass = *feature.hudPass;
        const bool told = pass.problem;
        const bool r = pass.prepare(static_cast<ID3D12Device*>(g_device), size[0], size[1]);
        if (!r && !told) logf("Evaluate(FG): no coverage of the HUD for DLSS-G: %s", pass.problem);
        return r;
    }

    static void look(FgHandle& feature, ID3D12GraphicsCommandList* cl, const hud::Picture& finished, const hud::Picture& bare)
    {
        static std::atomic<int> game{0};   // 1: its pictures do differ by a HUD; -1: they have not, for kPatience
        hud::Pass& pass = *feature.hudPass;
        pass.judge();
        const auto was = feature.hud;
        if (g_keepHud == 2 || pass.trust.hud()) feature.hud = FgHandle::kHud, game = 1;
        else if (was == FgHandle::kNew) feature.hud = game < 0 ? FgHandle::kNoHud : FgHandle::kHeld;
        else if (was == FgHandle::kHud) feature.hud = FgHandle::kHeld;
        else if (was == FgHandle::kHeld && !game && pass.trust.known >= kPatience) feature.hud = FgHandle::kNoHud, game = -1;
        // The first frame after kHud keeps its coverage: DLSS-G still has a picture without the HUD of the frame before
        pass.record(static_cast<ID3D12Device*>(g_device), cl, finished, bare, feature.hud != FgHandle::kHud && was != FgHandle::kHud);
        g_hudFrames += feature.hud == FgHandle::kHud;
        static std::atomic<unsigned> lines{0};
        if (feature.hud == was || was == FgHandle::kNew || lines++ >= 8) return;
        const hud::Trust& now = pass.trust;
        logf("Evaluate(FG): the picture without the HUD differs from the finished one on %.1f %% of the screen, %.0f %% of that is "
             "the same from frame to frame: %s", now.covered * 100.0f, now.covered > 0.0f ? now.stayed / now.covered * 100.0f : 100.0f,
             feature.hud == FgHandle::kHud    ? "DLSS-G's HUD model gets the HUD's coverage (KeepHud = false in d4r.ini turns this off)"
             : feature.hud == FgHandle::kHeld ? "that is no HUD, or a menu; DLSS-G gets the finished picture only"
                                              : "that is no HUD; DLSS-G works without its HUD model");
    }
};

// A frame that was not generated (DLSS-G refused the evaluate, or a kernel did not run) must not be shown: its texture
// holds an older frame or half of one. Streamline drops a generated frame when DLSSG.OutputDisableInterpolation, a buffer
// of the caller's, holds 1; DLSS-G writes it in the same list, so this comes after it. A caller without that buffer
// (OptiScaler's flip meter) shows the texture, and nothing says that every caller reads the flag: the texture gets the
// real frame as well. The inputs are in the states DLSS-G takes them in: the back buffer NON_PIXEL_SHADER_RESOURCE, the
// outputs UNORDERED_ACCESS.
// False: neither was possible.
static bool showRealFrame(ID3D12GraphicsCommandList* cl, void* params)
{
    if (!cl || !params) return false;
    bool safe = false;
    auto barrier = [](ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to};
        return b;
    };
    const auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ID3D12Resource* flag = nullptr;
    ID3D12GraphicsCommandList2* cl2 = nullptr;
    if (!failed(ms::getD3D12(params, "DLSSG.OutputDisableInterpolation", &flag)) && flag &&
        flag->GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_BUFFER &&
        SUCCEEDED(cl->QueryInterface(__uuidof(ID3D12GraphicsCommandList2), (void**)&cl2))) {
        D3D12_RESOURCE_BARRIER b = barrier(flag, kWrite, D3D12_RESOURCE_STATE_COPY_DEST);
        cl->ResourceBarrier(1, &b);
        const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER one{flag->GetGPUVirtualAddress(), 1};
        cl2->WriteBufferImmediate(1, &one, nullptr);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        cl->ResourceBarrier(1, &b);
        cl2->Release();
        safe = true;
    }
    ID3D12Resource* back = nullptr;
    if (failed(ms::getD3D12(params, "DLSSG.Backbuffer", &back)) || !back) return safe;
    const D3D12_RESOURCE_DESC from = back->GetDesc();
    const D3D12_BOX source = backRectangle(params, from);
    // a copy takes formats of one family (typeless, unorm, srgb)
    auto family = [](DXGI_FORMAT f) {
        switch (f) {
        case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return DXGI_FORMAT_R8G8B8A8_TYPELESS;
        case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8A8_TYPELESS;
        case DXGI_FORMAT_R10G10B10A2_UNORM: return DXGI_FORMAT_R10G10B10A2_TYPELESS;
        case DXGI_FORMAT_R16G16B16A16_FLOAT: return DXGI_FORMAT_R16G16B16A16_TYPELESS;
        default: return f;
        }
    };
    for (const char* output : {"DLSSG.OutputInterpolated", "DLSSG.OutputReal"}) {
        ID3D12Resource* to = nullptr;
        if (failed(ms::getD3D12(params, output, &to)) || !to || to == back) continue;
        const D3D12_RESOURCE_DESC d = to->GetDesc();
        if (d.Dimension != from.Dimension || family(d.Format) != family(from.Format) || d.SampleDesc.Count != from.SampleDesc.Count) {
            static std::atomic<bool> told{false};
            if (!told.exchange(true)) logf("%s (format %u) cannot take the back buffer (format %u): only the flag is written",
                                           output, (unsigned)d.Format, (unsigned)from.Format);
            continue;
        }
        const D3D12_BOX target = rectangle(params, output, d);
        D3D12_BOX box = source;
        box.right = std::min(box.right, box.left + (target.right - target.left));
        box.bottom = std::min(box.bottom, box.top + (target.bottom - target.top));
        if (box.left >= box.right || box.top >= box.bottom) continue;
        D3D12_RESOURCE_BARRIER b[2] = {barrier(back, kRead, D3D12_RESOURCE_STATE_COPY_SOURCE),
                                       barrier(to, kWrite, D3D12_RESOURCE_STATE_COPY_DEST)};
        cl->ResourceBarrier(2, b);
        D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
        dst.pResource = to; dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.pResource = back; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        cl->CopyTextureRegion(&dst, target.left, target.top, 0, &src, &box);
        for (auto& t : b) std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
        cl->ResourceBarrier(2, b);
        safe |= !strcmp(output, "DLSSG.OutputInterpolated");
    }
    return safe;
}

static NgxResult evalFg(const char* name, void* list, FgHandle* h, void* params, void* cb)
{
    using T = NgxResult (*)(void*, const NgxHandle*, void*, void*);
    auto f = fn<T>(g_fg, name);
    if (!f) f = fn<T>(g_fg, "NVSDK_NGX_D3D12_EvaluateFeature");
    uint64_t n = ++g_evals;
    unsigned mfc = 0, idx = 0;
    if (params) { ms::getU(params, "DLSSG.MultiFrameCount", &mfc); ms::getU(params, "DLSSG.MultiFrameIndex", &idx); }
    if (params) {
        // The HUD inputs DLSS-G gets decide how it treats the UI (HUD breakup reports): logged on the first evaluate
        // of each feature and whenever the set changes, e.g. when the caller (OptiScaler's OptiFG input or the
        // game through Streamline) starts or stops passing one.
        static const char* names[] = {"HUDLess", "UI", "UIAlpha"};
        ID3D12Resource* res[3] = {};
        int mask = 0;
        for (int i = 0; i < 3; i++) {
            std::string k = std::string("DLSSG.") + names[i];
            if (!failed(ms::getD3D12(params, k.c_str(), &res[i])) && res[i]) mask |= 1 << i;
        }
        if (mask != h->uiInputs) {
            std::string t;
            char b[128];
            for (int i = 0; i < 3; i++) {
                if (res[i]) {
                    D3D12_RESOURCE_DESC d = res[i]->GetDesc();
                    snprintf(b, sizeof b, " %s %llux%u fmt %u;", names[i], (unsigned long long)d.Width, d.Height,
                             (unsigned)d.Format);
                } else {
                    snprintf(b, sizeof b, " %s none;", names[i]);
                }
                t += b;
            }
            unsigned recomposition = 0;
            const bool hasRecomposition = !failed(ms::getU(params, "DLSSG.UserInterfaceRecompositionEnabled", &recomposition));
            logf("Evaluate(FG) #%llu: HUD inputs from the caller:%s UserInterfaceRecompositionEnabled %s",
                 (unsigned long long)n, t.c_str(), hasRecomposition ? (recomposition ? "1" : "0") : "not set");
            h->uiInputs = mask;
        }
    }
    if (params && mfc != h->frames) {
        // what the caller (the game through Streamline, or OptiScaler's override) applies, next to what was offered
        unsigned published = 0;
        {
            std::lock_guard<std::mutex> l(g_lock);
            published = g_mfcOverride ? g_mfcOverride : g_mfcSeen;
        }
        const unsigned frames = mfc ? mfc : 1; // DLSSG.MultiFrameCount unset: one generated frame
        logf("Evaluate(FG) #%llu: the caller generates %u frame%s per real frame (%ux); capability published: %u",
             (unsigned long long)n, frames, frames == 1 ? "" : "s", frames + 1, published);
        h->frames = mfc;
    }
    auto* cl = static_cast<ID3D12GraphicsCommandList*>(list);
    bool timed = false;
    if (g_timing && cl && g_device) {
        std::lock_guard<std::mutex> l(g_lock);
        if (!g_timer.tried) g_timer.init(static_cast<ID3D12Device*>(g_device));
        timed = g_timer.ok;
        if (timed) g_timer.before(cl, n);
    }
    if (params && g_cubin) {
        ID3D12Resource* bb = nullptr;
        ID3D12Resource* hl = nullptr;
        unsigned bf = 0, hf = 0;
        if (!failed(ms::getD3D12(params, "DLSSG.Backbuffer", &bb)) && bb) bf = (unsigned)bb->GetDesc().Format;
        if (!failed(ms::getD3D12(params, "DLSSG.HUDLess", &hl)) && hl) hf = (unsigned)hl->GetDesc().Format;
        if (!bf) ms::getU(params, "DLSSG.BackbufferFormat", &bf);
        cux::noteEvalColorFormats(bf, hf);
    }
    // After a frame that was not generated the rest of its real frame is not either (the later indices use what the first
    // one computed), and the next one starts DLSS-G's history anew: without that it interpolates from the last real
    // frame it saw, with motion vectors that reach back only one. DLSS-G shows the real frame for a reset itself. While
    // kernels are being compiled DLSS-G is not called at all.
    const bool compiling = g_cubin && cux::kernelsPending();
    if (idx <= 1) {
        h->lost = compiling;
        h->lostResult = kOk;
        h->restart = !compiling && h->stale;
        h->stale = compiling;
    }
    NgxResult r = h->lostResult;
    if (!h->lost) {
        unsigned reset = 0;
        if (params && h->restart) {
            ms::getU(params, "DLSSG.Reset", &reset);
            ms::setU(params, "DLSSG.Reset", 1);
        }
        {
            EvalFixup fixup(params, cl, *h, n, idx);
            HudStep hud(params, cl, *h, idx <= 1);
            cux::FgScope scope(g_cubin ? list : nullptr);
            r = f ? f(list, h->inner, params, cb) : kFail;
        }
        if (params && h->restart) ms::setU(params, "DLSSG.Reset", reset);
        const bool skipped = g_cubin && cux::launchSkipped();
        if (failed(r) || skipped) {
            static std::atomic<unsigned> told{0};
            if (told++ < 8)
                logf("Evaluate(FG) #%llu (%u/%u): not generated (%s): the real frame is shown", (unsigned long long)n, idx, mfc,
                     failed(r) ? "DLSS-G failed" : cux::kernelsPending() ? "kernels are being compiled" : "a kernel did not run");
            if (const char* kernel = skipped ? cux::unusableKernel() : nullptr) {
                static std::atomic<bool> off{false};
                if (!off.exchange(true))
                    logf("Generated frames stay off: DLSS-G needs the kernel %s, which has no usable translation in KernelCache "
                         "(another nvngx_dlssg.dll than the one set up, or an incomplete cache; set up frame generation again)", kernel);
            }
            h->lost = h->stale = true;
            h->lostResult = r;
        }
    }
    if (h->lost && !showRealFrame(cl, params) && !failed(r)) r = kFail;
    if (timed) {
        std::lock_guard<std::mutex> l(g_lock);
        g_timer.after(cl, n, idx, mfc);
    }
    if (g_dumpReal && params && cl && g_device) {
        std::lock_guard<std::mutex> l(g_lock);
        if (g_dump.active(idx)) {
            unsigned rf = (unsigned)(g_dump.real - g_dump.first);
            g_dump.params(params, n, rf, idx);
            if (idx <= 1) g_dump.resources(cl, params, n, rf);
        }
        g_dump.flush(n);
    }
    if (failed(r) || n <= 3 || (n % 10000) == 0)
        logf("Evaluate(FG) #%llu (%u/%u) -> 0x%08X%s%s", (unsigned long long)n, idx, mfc, r, g_cubin ? "; " : "",
             g_cubin ? cux::summary().c_str() : "");
    return r;
}

EXPORT NgxResult NVSDK_NGX_D3D12_EvaluateFeature(void* list, const NgxHandle* handle, void* params, void* cb)
{
    using T = NgxResult (*)(void*, const NgxHandle*, void*, void*);
    load();
    if (FgHandle* h = fgHandle(handle)) return evalFg("NVSDK_NGX_D3D12_EvaluateFeature", list, h, params, cb);
    auto f = fn<T>(g_next, "NVSDK_NGX_D3D12_EvaluateFeature");
    return f ? f(list, handle, params, cb) : kFail;
}

EXPORT NgxResult NVSDK_NGX_D3D12_EvaluateFeature_C(void* list, const NgxHandle* handle, void* params, void* cb)
{
    using T = NgxResult (*)(void*, const NgxHandle*, void*, void*);
    load();
    if (FgHandle* h = fgHandle(handle)) return evalFg("NVSDK_NGX_D3D12_EvaluateFeature_C", list, h, params, cb);
    auto f = fn<T>(g_next, "NVSDK_NGX_D3D12_EvaluateFeature_C");
    if (!f) f = fn<T>(g_next, "NVSDK_NGX_D3D12_EvaluateFeature");
    return f ? f(list, handle, params, cb) : kFail;
}

EXPORT NgxResult NVSDK_NGX_D3D12_ReleaseFeature(NgxHandle* handle)
{
    using T = NgxResult (*)(NgxHandle*);
    load();
    if (FgHandle* h = fgHandle(handle)) {
        {
            std::lock_guard<std::mutex> l(g_lock);
            g_handles.erase(handle);
            // pending test captures: the feature is released, its frames are done (the harness waits per frame)
            g_dump.flush(g_evals, true);
        }
        auto f = fn<T>(g_fg, "NVSDK_NGX_D3D12_ReleaseFeature");
        NgxResult r = f ? f(h->inner) : kFail;
        logf("ReleaseFeature(FG id %u) -> dlssg 0x%08X", h->pub.Id, r);
        delete h;
        return r;
    }
    NEXT(T, "NVSDK_NGX_D3D12_ReleaseFeature", handle);
}

// For the installer (fg_install.py): compiles the kernels games launch into the cache, so that no game has to. The block
// shape a kernel is launched with, part of the compiled kernel, is known only when DLSS-G records a frame: this records
// frames of both models on a device of its own and submits none (cux::compileOnly).
// 0: done, else the step that failed.
static HRESULT makeResource(ID3D12Device* device, const D3D12_RESOURCE_DESC& d, D3D12_RESOURCE_STATES state, ID3D12Resource** r)
{
    const D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
    return device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, __uuidof(ID3D12Resource), (void**)r);
}
static void recordFrames(ID3D12Device* device, ID3D12CommandAllocator* alloc, ID3D12GraphicsCommandList* list, bool lite,
                         DXGI_FORMAT format, unsigned recomposition)
{
    const unsigned w = 1920, h = 1080, rw = 1280, rh = 720;
    auto texture = [&](unsigned tw, unsigned th, DXGI_FORMAT f, bool output) {
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = tw, d.Height = th, d.DepthOrArraySize = d.MipLevels = 1, d.Format = f, d.SampleDesc.Count = 1;
        d.Flags = output ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
        ID3D12Resource* r = nullptr;
        makeResource(device, d, output ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, &r);
        return r;
    };
    D3D12_RESOURCE_DESC b{};
    b.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER, b.Width = 16, b.Height = b.DepthOrArraySize = b.MipLevels = 1;
    b.SampleDesc.Count = 1, b.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR, b.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource* flag = nullptr;
    makeResource(device, b, D3D12_RESOURCE_STATE_COMMON, &flag);
    ID3D12Resource* back = texture(w, h, format, false);
    ID3D12Resource* hudless = texture(w, h, format, false);
    ID3D12Resource* ui = texture(w, h, DXGI_FORMAT_R8G8B8A8_UNORM, false);
    ID3D12Resource* depth = texture(rw, rh, DXGI_FORMAT_R32_FLOAT, false);
    ID3D12Resource* motion = texture(rw, rh, DXGI_FORMAT_R16G16_FLOAT, false);
    ID3D12Resource* out = texture(w, h, format, true);
    static float identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    Param p;
    p.vtbl = kParamVtbl;
    pm::setU(&p, "CreationNodeMask", 1);
    pm::setU(&p, "VisibilityNodeMask", 1);
    pm::setU(&p, "DLSSG.Width", w);
    pm::setU(&p, "DLSSG.Height", h);
    pm::setU(&p, "DLSSG.BackbufferFormat", format);
    pm::setU(&p, "DLSSG.RenderWidth", rw);
    pm::setU(&p, "DLSSG.RenderHeight", rh);
    pm::setU(&p, "DLSSG.UserInterfaceRecompositionEnabled", recomposition);
    g_lite = lite;
    NgxHandle* feature = nullptr;
    NgxResult r = kFail;
    if (flag && back && hudless && ui && depth && motion && out) r = NVSDK_NGX_D3D12_CreateFeature(list, kFeatureFG, &p, &feature);
    for (unsigned frame = 0; !failed(r) && feature && frame < 16; ++frame) {
        // a reset, then every combination of what a caller may leave out or set otherwise
        const unsigned v = frame ? frame - 1 : 0, count = v & 1 ? 5 : 1;
        pm::setPtr(&p, "DLSSG.Backbuffer", back);
        pm::setPtr(&p, "DLSSG.HUDLess", v & 2 ? nullptr : hudless);
        pm::setPtr(&p, "DLSSG.UI", v & 4 ? ui : nullptr);
        pm::setPtr(&p, "DLSSG.Depth", depth);
        pm::setPtr(&p, "DLSSG.MVecs", motion);
        pm::setPtr(&p, "DLSSG.OutputInterpolated", out);
        pm::setPtr(&p, "DLSSG.OutputDisableInterpolation", flag);
        for (const char* m : {"CameraViewToClip", "ClipToCameraView", "ClipToLensClip", "ClipToPrevClip", "PrevClipToClip"})
            pm::setPtr(&p, (std::string("DLSSG.") + m).c_str(), identity);
        pm::setF(&p, "DLSSG.MvecScaleX", 1.0f);
        pm::setF(&p, "DLSSG.MvecScaleY", 1.0f);
        pm::setF(&p, "DLSSG.CameraNear", 0.1f);
        pm::setF(&p, "DLSSG.CameraFar", 1000.0f);
        pm::setF(&p, "DLSSG.CameraFOV", 1.2f);
        pm::setF(&p, "DLSSG.CameraAspectRatio", (float)w / h);
        pm::setU(&p, "DLSSG.ColorBuffersHDR", format == DXGI_FORMAT_R8G8B8A8_UNORM ? 0 : 1);
        pm::setU(&p, "DLSSG.CameraMotionIncluded", v & 8 ? 0 : 1);
        pm::setU(&p, "DLSSG.DepthInverted", v & 8 ? 1 : 0);
        pm::setU(&p, "DLSSG.MvecDilated", v & 8 ? 1 : 0);
        pm::setU(&p, "DLSSG.Reset", frame ? 0 : 1);
        pm::setU(&p, "DLSSG.MultiFrameCount", count);
        for (unsigned i = 1; i <= count; ++i) {
            pm::setU(&p, "DLSSG.MultiFrameIndex", i);
            // past evalFg, which would call DLSS-G no more once the first kernel is being compiled
            using T = NgxResult (*)(void*, const NgxHandle*, void*, void*);
            FgHandle* handle = fgHandle(feature);
            auto f = fn<T>(g_fg, "NVSDK_NGX_D3D12_EvaluateFeature");
            cux::FgScope scope(list);
            if (f && handle) f(list, handle->inner, &p, nullptr);
        }
        list->Close();
        alloc->Reset();
        list->Reset(alloc, nullptr);
    }
    logf("kernels for %s, format %u, UI recomposition %u: 0x%08X", lite ? "lite" : "full", (unsigned)format, recomposition, r);
    if (feature) NVSDK_NGX_D3D12_ReleaseFeature(feature);
    for (ID3D12Resource* t : {flag, back, hudless, ui, depth, motion, out})
        if (t) t->Release();
}

EXPORT int D4R_DLSSG_CompileKernels()
{
    load();
    if (!g_fg || !g_cubin) return 1;
    // the AMD card with the most memory, as the installer chooses the kernels' target
    auto factory = fn<HRESULT(WINAPI*)(REFIID, void**)>(LoadLibraryW(L"dxgi.dll"), "CreateDXGIFactory1");
    auto create = fn<HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**)>(LoadLibraryW(L"d3d12.dll"), "D3D12CreateDevice");
    IDXGIFactory1* dxgi = nullptr;
    if (!factory || !create || FAILED(factory(__uuidof(IDXGIFactory1), (void**)&dxgi))) return 2;
    IDXGIAdapter1 *best = nullptr, *adapter = nullptr;
    SIZE_T memory = 0;
    for (UINT i = 0; dxgi->EnumAdapters1(i, &adapter) == S_OK; ++i) {
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(adapter->GetDesc1(&d)) && d.VendorId == 0x1002 && d.DedicatedVideoMemory > memory) {
            memory = d.DedicatedVideoMemory;
            best = adapter;
        }
    }
    ID3D12Device* device = nullptr;
    ID3D12CommandAllocator* alloc = nullptr;
    ID3D12GraphicsCommandList* list = nullptr;
    if (!best || FAILED(create(best, D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), (void**)&device)) ||
        FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, __uuidof(ID3D12CommandAllocator), (void**)&alloc)) ||
        FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, __uuidof(ID3D12GraphicsCommandList),
                                         (void**)&list)))
        return 3;
    cux::compileOnly();
    g_keepHud = 0;   // each model as recordFrames asks for it
    initFg(0, L"", device, 0x15);
    if (!g_fgInited) return 4;
    for (bool lite : {false, true})
        for (DXGI_FORMAT format : {DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT})
            for (unsigned recomposition : {0u, 1u})
                if (!(lite && recomposition)) recordFrames(device, alloc, list, lite, format, recomposition);
    return cux::waitKernels(300000) ? 0 : 5;   // (the process ends here: nothing is released)
}

// ---------------------------------------------------------------------------------------------- Vulkan NGX host
// The D3D12 side above hosts nvngx_dlssg.dll's D3D12 feature through NGX's D3D12 exports. This is the same core
// layer for Vulkan: feature 11 is routed to nvngx_dlssg.dll's NVSDK_NGX_VULKAN_* (the snippet's *_Init_Ext2 takes an
// NVSDK_NGX_Parameter* init map, confirmed from its disassembly; the public host API still takes a FeatureCommonInfo
// and passes it to the next core), other features go to the next core's Vulkan exports. The parameter maps and
// FgHandle wrappers are shared with the D3D12 side, so handles cannot clash.
static bool g_fgInitedVk = false;
static VkInstance g_vkInstance = VK_NULL_HANDLE;
static VkPhysicalDevice g_vkPd = VK_NULL_HANDLE;
static VkDevice g_vkDevice = VK_NULL_HANDLE;
static PFN_vkGetInstanceProcAddr g_vkGipa = nullptr;
static PFN_vkGetDeviceProcAddr g_vkGdpa = nullptr;
static uint64_t g_evalsVk = 0;

using FnVkInitExt2 = NgxResult (*)(unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice,
                                   PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, unsigned, const void*);
using FnVkInitExt = NgxResult (*)(unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice,
                                  unsigned, const void*);
using FnVkPopDevice = NgxResult (*)(VkInstance, VkPhysicalDevice, VkDevice, PFN_vkGetInstanceProcAddr,
                                    PFN_vkGetDeviceProcAddr, void*);
using FnVkCreate = NgxResult (*)(VkCommandBuffer, unsigned, void*, NgxHandle**);
using FnVkCreate1 = NgxResult (*)(VkDevice, VkCommandBuffer, unsigned, void*, NgxHandle**);
using FnVkEval = NgxResult (*)(VkCommandBuffer, const NgxHandle*, void*, void*);
using FnVkRelease = NgxResult (*)(NgxHandle*);
using FnVkShutdown1 = NgxResult (*)(VkDevice);
using FnVkShutdown = NgxResult (*)();
using FnVkScratch = NgxResult (*)(unsigned, const void*, size_t*);
using FnVkGetReq = NgxResult (*)(VkInstance, VkPhysicalDevice, const void*, void*);
using FnVkPopParams = NgxResult (*)(void*);
using FnVkParamList = NgxResult (*)(void**);
using FnVkParamOne = NgxResult (*)(void*);
using FnVkInitPublic = NgxResult (*)(unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice,
                                     PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, const void*, unsigned);

static void initFgVk(unsigned long long appId, const wchar_t* dataPath, VkInstance instance, VkPhysicalDevice pd,
                     VkDevice device, PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa, unsigned sdkVersion)
{
    if (!g_fg || g_fgInitedVk) return;
    g_vkInstance = instance;
    g_vkPd = pd;
    g_vkDevice = device;
    g_vkGipa = gipa;
    g_vkGdpa = gdpa;
    Param p;
    p.vtbl = kParamVtbl;
    pm::setU(&p, "Minimum.Logging.Level", g_logLevel);
    pm::setPtr(&p, "Log.Callback", reinterpret_cast<void*>(&snippetLog));
    pm::setU(&p, "Disable.Other.Logging.Sinks", 0);
    if (g_arch) pm::setU(&p, "Context.GPU.ArchID", g_arch);
    NgxResult r = kFail;
    if (auto f = fn<FnVkInitExt2>(g_fg, "NVSDK_NGX_VULKAN_Init_Ext2")) {
        r = f(appId, dataPath, instance, pd, device, gipa, gdpa, sdkVersion, &p);
    } else if (auto f = fn<FnVkInitExt>(g_fg, "NVSDK_NGX_VULKAN_Init_Ext")) {
        r = f(appId, dataPath, instance, pd, device, sdkVersion, &p);
    } else {
        logf("nvngx_dlssg.dll has no NVSDK_NGX_VULKAN_Init_Ext2/Init_Ext");
        return;
    }
    g_fgInitedVk = !failed(r);
    logf("dlssg Vulkan Init(app %llu, instance %p, pd %p, device %p, sdk 0x%x) -> 0x%08X", appId, (void*)instance,
         (void*)pd, (void*)device, sdkVersion, r);
    if (g_fgInitedVk) {
        if (auto pop = fn<FnVkPopDevice>(g_fg, "NVSDK_NGX_VULKAN_PopulateDeviceParameters_Impl")) {
            NgxResult r2 = pop(instance, pd, device, gipa, gdpa, &p);
            logf("dlssg Vulkan PopulateDeviceParameters_Impl -> 0x%08X", r2);
        }
    }
}

static void shutdownFgVk(VkDevice device)
{
    if (!g_fgInitedVk) return;
    NgxResult r = kFail;
    if (auto s1 = fn<FnVkShutdown1>(g_fg, "NVSDK_NGX_VULKAN_Shutdown1"))
        r = s1(device ? device : g_vkDevice);
    else if (auto s0 = fn<FnVkShutdown>(g_fg, "NVSDK_NGX_VULKAN_Shutdown"))
        r = s0();
    g_fgInitedVk = false;
    logf("dlssg Vulkan shutdown -> 0x%08X", r);
}

static void addFgCapsVk(void* params)
{
    if (!params || !g_fg) return;
    const int avail = (g_fgInitedVk || g_fgEnabled) ? 1 : 0;
    ms::setI(params, "FrameGeneration.Available", avail);
    ms::setI(params, "FrameGeneration.NeedsUpdatedDriver", 0);
    ms::setI(params, "FrameGeneration.FeatureInitResult", avail);
    ms::setU(params, "FrameGeneration.MinDriverVersionMajor", 0);
    ms::setU(params, "FrameGeneration.MinDriverVersionMinor", 0);
    ms::setI(params, "FrameInterpolation.Available", avail);
    ms::setI(params, "FrameInterpolation.NeedsUpdatedDriver", 0);
    ms::setI(params, "FrameInterpolation.FeatureInitResult", avail);
    ms::setU(params, "FrameInterpolation.MinDriverVersionMajor", 0);
    ms::setU(params, "FrameInterpolation.MinDriverVersionMinor", 0);
    if (!g_fgInitedVk) {
        if (avail) {
            unsigned published = g_mfcOverride ? g_mfcOverride : 5u;
            ms::setU(params, "DLSSG.MultiFrameCountMax", published);
        }
        return;
    }
    auto pop = fn<FnVkPopParams>(g_fg, "NVSDK_NGX_VULKAN_PopulateParameters_Impl");
    NgxResult r = pop ? pop(params) : kFail;
    unsigned mfc = 0, model = 0;
    ms::getU(params, "DLSSG.MultiFrameCountMax", &mfc);
    ms::getU(params, "DLSSG.ModelVersion", &model);
    unsigned published = 0;
    {
        std::lock_guard<std::mutex> l(g_lock);
        if (!failed(r)) g_mfcSeen = std::max(g_mfcSeen, mfc);
        published = g_mfcOverride ? g_mfcOverride : std::max(g_mfcSeen, mfc);
    }
    if (published && published != mfc) ms::setU(params, "DLSSG.MultiFrameCountMax", published);
    static unsigned lastReported = ~0u, lastPublished = ~0u;
    if (mfc != lastReported || published != lastPublished || failed(r)) {
        lastReported = mfc;
        lastPublished = published;
        logf("capabilities(vulkan): dlssg PopulateParameters_Impl -> 0x%08X, MultiFrameCountMax %u (published %u), "
             "ModelVersion %u", r, mfc, published, model);
    }
}

static NgxResult ownParamsVk(void** params, bool caps)
{
    if (!params) return 0xBAD00005u;
    auto* p = new Param;
    p->vtbl = kParamVtbl;
    *params = p;
    if (caps) addFgCapsVk(p);
    return kOk;
}

static void fgCreateFixupsVk(void* params)
{
    if (!params) return;
    unsigned gw = 0, gh = 0;
    if ((failed(ms::getU(params, "DLSSG.Width", &gw)) || !gw) && !failed(ms::getU(params, "Width", &gw)) && gw)
        ms::setU(params, "DLSSG.Width", gw);
    if ((failed(ms::getU(params, "DLSSG.Height", &gh)) || !gh) && !failed(ms::getU(params, "Height", &gh)) && gh)
        ms::setU(params, "DLSSG.Height", gh);
    if (g_lite) {
        ms::setU(params, "DLSSG.LiteCandidateBlendingEnabled", 1);
        ms::setU(params, "DLSSG.UserInterfaceRecompositionEnabled", 0);
        logf("CreateFeature(Vulkan FG): Lite=1: DLSSG.LiteCandidateBlendingEnabled = 1, "
             "UserInterfaceRecompositionEnabled = 0");
    }
}

static PFN_vkGetDeviceProcAddr getVkGdpa(VkInstance instance, PFN_vkGetInstanceProcAddr& gipa)
{
    HMODULE vk = GetModuleHandleW(L"vulkan-1.dll");
    if (!vk) vk = LoadLibraryW(L"vulkan-1.dll");
    if (!vk) return nullptr;
    gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(vk, "vkGetInstanceProcAddr"));
    return (gipa && instance) ? reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(instance, "vkGetDeviceProcAddr"))
                              : nullptr;
}

// A Vulkan game launched without the nvxrt layer still loads this DLL (OptiScaler and Streamline are present),
// but every VK_NVX device function is null and native DLSS-G CreateFeature returns BAD00002.  Detect that once,
// explain the launcher requirement, skip the doomed native call, and throttle the otherwise huge retry log.
static const NgxResult kBadNvx = 0xBAD00002u;
static std::mutex g_nvxLogLock;
static ULONGLONG g_nvxLastLog = 0;
static unsigned long long g_nvxFails = 0, g_nvxSuppressed = 0;
static bool g_nvxBannerLogged = false;
static const char* const kNvxDeviceFunctions[] = {
    "vkCreateCuModuleNVX", "vkCreateCuFunctionNVX", "vkDestroyCuModuleNVX", "vkDestroyCuFunctionNVX",
    "vkCmdCuLaunchKernelNVX", "vkGetImageViewHandleNVX", "vkGetImageViewHandle64NVX", "vkGetImageViewAddressNVX"
};

static int missingNvxFunctions(VkDevice device, PFN_vkGetDeviceProcAddr gdpa, char* names, size_t namesSize)
{
    if (!device || !gdpa)
        return -1;
    if (names && namesSize)
        names[0] = 0;
    int missing = 0;
    for (const char* name : kNvxDeviceFunctions) {
        if (gdpa(device, name) != nullptr)
            continue;
        ++missing;
        if (names && namesSize) {
            size_t used = strlen(names);
            if (used + (used ? 2 : 0) + strlen(name) + 1 < namesSize) {
                if (used)
                    strncat(names, ", ", namesSize - used - 1);
                strncat(names, name, namesSize - strlen(names) - 1);
            }
        }
    }
    return missing;
}

static bool nvxMissingShortCircuit(const char* call, VkDevice device, PFN_vkGetDeviceProcAddr gdpa, unsigned w,
                                   unsigned h)
{
    char names[512];
    const int missing = missingNvxFunctions(device, gdpa, names, sizeof(names));
    if (missing <= 0)
        return false;

    std::lock_guard<std::mutex> lock(g_nvxLogLock);
    ++g_nvxFails;
    const ULONGLONG now = GetTickCount64();
    if (!g_nvxBannerLogged) {
        g_nvxBannerLogged = true;
        g_nvxLastLog = now;
        logf("%s(Vulkan FG %ux%u) -> dlssg 0xBAD00002 refused by d4r host", call, w, h);
        logf("D4R ROOT CAUSE: VkLayer_nvxrt.dll is NOT loaded - %d/8 VK_NVX device functions are missing (%s).",
             missing, names);
        logf("D4R 根因：VkLayer_nvxrt.dll 未加载（8 个 NVX 函数缺失）。直接双击 bg3.exe 不会带上 Vulkan 层，"
             "DLSS-G 必然创建失败。");
        logf("D4R 修复：关闭游戏，双击 d4r-vk\\launch_P.bat（或 launch_E.bat）启动；不要直接启动 bg3.exe。");
        logf("D4R FIX: close the game and start it via d4r-vk\\launch_P.bat or launch_E.bat "
             "(or run_vulkan_game_isolated.ps1 -Config P). Starting bg3.exe directly cannot load the layer.");
        logf("D4R 说明：NVX 缺失期间跳过原生 CreateFeature；后续重复 BAD00002 失败最多每 10 秒输出一行摘要。");
        return true;
    }
    if (now - g_nvxLastLog >= 10000) {
        const unsigned long long suppressed = g_nvxSuppressed;
        g_nvxSuppressed = 0;
        g_nvxLastLog = now;
        logf("D4R THROTTLE: VkLayer_nvxrt.dll is still missing; %llu CreateFeature request%s refused, %llu "
             "suppressed since the last report. Use d4r-vk\\launch_P.bat or launch_E.bat, not bg3.exe.",
             g_nvxFails, g_nvxFails == 1 ? "" : "s", suppressed);
        return true;
    }
    ++g_nvxSuppressed;
    return true;
}

EXPORT NgxResult NVSDK_NGX_VULKAN_Init_Ext2(unsigned long long appId, const wchar_t* dataPath, VkInstance instance,
                                            VkPhysicalDevice pd, VkDevice device, PFN_vkGetInstanceProcAddr gipa,
                                            PFN_vkGetDeviceProcAddr gdpa, unsigned sdkVersion, const void* featureInfo)
{
    using T = FnVkInitExt2;
    load();
    NgxResult r = kOk;
    if (!g_standalone) {
        if (auto f = fn<T>(g_next, "NVSDK_NGX_VULKAN_Init_Ext2"))
            r = f(appId, dataPath, instance, pd, device, gipa, gdpa, sdkVersion, featureInfo);
        else {
            logf("NVSDK_NGX_VULKAN_Init_Ext2: missing in the next core");
            r = kFail;
        }
    }
    logf("VULKAN_Init_Ext2(app %llu) -> next 0x%08X", appId, r);
    if (!failed(r)) initFgVk(appId, dataPath, instance, pd, device, gipa, gdpa, sdkVersion);
    return r;
}

EXPORT NgxResult NVSDK_NGX_VULKAN_Init_Ext(unsigned long long appId, const wchar_t* dataPath, VkInstance instance,
                                           VkPhysicalDevice pd, VkDevice device, unsigned sdkVersion,
                                           const void* featureInfo)
{
    using T = FnVkInitExt;
    load();
    NgxResult r = kOk;
    if (!g_standalone) {
        if (auto f = fn<T>(g_next, "NVSDK_NGX_VULKAN_Init_Ext"))
            r = f(appId, dataPath, instance, pd, device, sdkVersion, featureInfo);
        else {
            logf("NVSDK_NGX_VULKAN_Init_Ext: missing in the next core");
            r = kFail;
        }
    }
    logf("VULKAN_Init_Ext(app %llu) -> next 0x%08X", appId, r);
    if (!failed(r)) {
        PFN_vkGetInstanceProcAddr gipa = nullptr;
        PFN_vkGetDeviceProcAddr gdpa = getVkGdpa(instance, gipa);
        initFgVk(appId, dataPath, instance, pd, device, gipa, gdpa, sdkVersion);
    }
    return r;
}

EXPORT NgxResult NVSDK_NGX_VULKAN_Init(unsigned long long appId, const wchar_t* dataPath, VkInstance instance,
                                       VkPhysicalDevice pd, VkDevice device, PFN_vkGetInstanceProcAddr gipa,
                                       PFN_vkGetDeviceProcAddr gdpa, const void* featureInfo, unsigned sdkVersion)
{
    load();
    NgxResult r = kOk;
    if (!g_standalone) {
        if (auto f = fn<FnVkInitPublic>(g_next, "NVSDK_NGX_VULKAN_Init"))
            r = f(appId, dataPath, instance, pd, device, gipa, gdpa, featureInfo, sdkVersion);
        else {
            logf("NVSDK_NGX_VULKAN_Init: missing in the next core");
            r = kFail;
        }
    }
    logf("VULKAN_Init(app %llu) -> next 0x%08X", appId, r);
    if (!failed(r)) initFgVk(appId, dataPath, instance, pd, device, gipa, gdpa, sdkVersion);
    return r;
}

EXPORT NgxResult NVSDK_NGX_VULKAN_PopulateDeviceParameters_Impl(VkInstance instance, VkPhysicalDevice pd,
                                                                VkDevice device, PFN_vkGetInstanceProcAddr gipa,
                                                                PFN_vkGetDeviceProcAddr gdpa, void* params)
{
    load();
    if (g_fg)
        if (auto f = fn<FnVkPopDevice>(g_fg, "NVSDK_NGX_VULKAN_PopulateDeviceParameters_Impl"))
            return f(instance, pd, device, gipa, gdpa, params);
    return kFail;
}

EXPORT NgxResult NVSDK_NGX_VULKAN_PopulateParameters_Impl(void* params)
{
    using T = FnVkPopParams;
    load();
    auto f = fn<T>(g_next, "NVSDK_NGX_VULKAN_PopulateParameters_Impl");
    NgxResult r = f ? f(params) : kOk;
    addFgCapsVk(params);
    return r;
}

EXPORT NgxResult NVSDK_NGX_VULKAN_GetParameters(void** params)
{
    using T = FnVkParamList;
    load();
    if (g_standalone) return ownParamsVk(params, true);
    auto f = fn<T>(g_next, "NVSDK_NGX_VULKAN_GetParameters");
    NgxResult r = f ? f(params) : kFail;
    if (!failed(r) && params) addFgCapsVk(*params);
    return r;
}

EXPORT NgxResult NVSDK_NGX_VULKAN_AllocateParameters(void** params)
{
    using T = FnVkParamList;
    load();
    if (g_standalone) return ownParamsVk(params, false);
    NEXT(T, "NVSDK_NGX_VULKAN_AllocateParameters", params);
}

EXPORT NgxResult NVSDK_NGX_VULKAN_GetCapabilityParameters(void** params)
{
    using T = FnVkParamList;
    load();
    if (g_standalone) return ownParamsVk(params, true);
    auto f = fn<T>(g_next, "NVSDK_NGX_VULKAN_GetCapabilityParameters");
    NgxResult r = f ? f(params) : kFail;
    if (!failed(r) && params) addFgCapsVk(*params);
    return r;
}

EXPORT NgxResult NVSDK_NGX_VULKAN_DestroyParameters(void* params)
{
    using T = FnVkParamOne;
    load();
    if (g_standalone) {
        delete static_cast<Param*>(params);
        return kOk;
    }
    NEXT(T, "NVSDK_NGX_VULKAN_DestroyParameters", params);
}

EXPORT NgxResult NVSDK_NGX_VULKAN_GetScratchBufferSize(unsigned int feature, const void* params, size_t* size)
{
    using T = FnVkScratch;
    load();
    if (feature == kFeatureFG && g_fg) {
        if (!g_fgInitedVk) return kNotInit;
        auto f = fn<T>(g_fg, "NVSDK_NGX_VULKAN_GetScratchBufferSize");
        return f ? f(feature, params, size) : kFail;
    }
    if (g_standalone) return (feature == kFeatureFG && g_fg) ? kNotInit : kNotFound;
    NEXT(T, "NVSDK_NGX_VULKAN_GetScratchBufferSize", feature, params, size);
}

EXPORT NgxResult NVSDK_NGX_VULKAN_GetFeatureRequirements(VkInstance instance, VkPhysicalDevice pd,
                                                         const void* discovery, void* requirement)
{
    using T = FnVkGetReq;
    load();
    unsigned feature = discovery ? reinterpret_cast<const unsigned int*>(discovery)[1] : 0;
    if (feature == kFeatureFG && g_fg) {
        auto f = fn<T>(g_fg, "NVSDK_NGX_VULKAN_GetFeatureRequirements");
        NgxResult r = f ? f(instance, pd, discovery, requirement) : kFail;
        struct Req { int supported; unsigned minArch; char os[255]; };
        auto* q = static_cast<Req*>(requirement);
        if (q && failed(r)) {
            q->supported = 0;
            q->minArch = 0x190;
            strcpy(q->os, "10.0.0");
            logf("GetFeatureRequirements(Vulkan FG): dlssg 0x%08X -> answered supported", r);
            r = kOk;
        } else if (q) {
            logf("GetFeatureRequirements(Vulkan FG): dlssg 0x%08X supported %d minArch 0x%x os %s", r, q->supported,
                 q->minArch, q->os);
        }
        return r;
    }
    NEXT(T, "NVSDK_NGX_VULKAN_GetFeatureRequirements", instance, pd, discovery, requirement);
}

EXPORT NgxResult NVSDK_NGX_VULKAN_CreateFeature(VkCommandBuffer cmd, unsigned int feature, void* params,
                                                NgxHandle** handle)
{
    using T = FnVkCreate;
    load();
    if (feature == kFeatureFG && g_fg) {
        if (!g_fgInitedVk) {
            logf("CreateFeature(Vulkan FG) before dlssg Vulkan init");
            return kNotInit;
        }
        unsigned w = 0, hh = 0;
        if (params) {
            ms::getU(params, "DLSSG.Width", &w);
            ms::getU(params, "DLSSG.Height", &hh);
        }
        if (nvxMissingShortCircuit("CreateFeature", g_vkDevice, g_vkGdpa, w, hh))
            return kBadNvx;
        fgCreateFixupsVk(params);
        auto f = fn<T>(g_fg, "NVSDK_NGX_VULKAN_CreateFeature");
        NgxHandle* inner = nullptr;
        NgxResult r = f ? f(cmd, feature, params, &inner) : kFail;
        if (!failed(r) && inner && handle) {
            auto* h = new FgHandle{{0}, inner};
            std::lock_guard<std::mutex> l(g_lock);
            h->pub.Id = g_nextId++;
            g_handles[&h->pub] = h;
            *handle = &h->pub;
        }
        logf("CreateFeature(Vulkan FG %ux%u) -> dlssg 0x%08X, handle id %u (inner id %u)", w, hh, r,
             (handle && *handle) ? (*handle)->Id : 0, inner ? inner->Id : 0);
        return r;
    }
    auto f = fn<T>(g_next, "NVSDK_NGX_VULKAN_CreateFeature");
    return f ? f(cmd, feature, params, handle) : kFail;
}

EXPORT NgxResult NVSDK_NGX_VULKAN_CreateFeature1(VkDevice device, VkCommandBuffer cmd, unsigned int feature,
                                                 void* params, NgxHandle** handle)
{
    using T = FnVkCreate1;
    load();
    if (feature == kFeatureFG && g_fg) {
        if (!g_fgInitedVk) {
            logf("CreateFeature1(Vulkan FG) before dlssg Vulkan init");
            return kNotInit;
        }
        unsigned w = 0, hh = 0;
        if (params) {
            ms::getU(params, "DLSSG.Width", &w);
            ms::getU(params, "DLSSG.Height", &hh);
        }
        if (nvxMissingShortCircuit("CreateFeature1", device ? device : g_vkDevice, g_vkGdpa, w, hh))
            return kBadNvx;
        fgCreateFixupsVk(params);
        auto f = fn<T>(g_fg, "NVSDK_NGX_VULKAN_CreateFeature1");
        NgxHandle* inner = nullptr;
        NgxResult r = kFail;
        if (f)
            r = f(device, cmd, feature, params, &inner);
        else if (auto f0 = fn<FnVkCreate>(g_fg, "NVSDK_NGX_VULKAN_CreateFeature"))
            r = f0(cmd, feature, params, &inner);
        if (!failed(r) && inner && handle) {
            auto* h = new FgHandle{{0}, inner};
            std::lock_guard<std::mutex> l(g_lock);
            h->pub.Id = g_nextId++;
            g_handles[&h->pub] = h;
            *handle = &h->pub;
        }
        logf("CreateFeature1(Vulkan FG %ux%u) -> dlssg 0x%08X, handle id %u (inner id %u)", w, hh, r,
             (handle && *handle) ? (*handle)->Id : 0, inner ? inner->Id : 0);
        return r;
    }
    auto f = fn<T>(g_next, "NVSDK_NGX_VULKAN_CreateFeature1");
    return f ? f(device, cmd, feature, params, handle) : kFail;
}

EXPORT NgxResult NVSDK_NGX_VULKAN_EvaluateFeature(VkCommandBuffer cmd, const NgxHandle* handle, void* params,
                                                  void* cb)
{
    using T = FnVkEval;
    load();
    if (FgHandle* h = fgHandle(handle)) {
        auto f = fn<T>(g_fg, "NVSDK_NGX_VULKAN_EvaluateFeature");
        uint64_t n = ++g_evalsVk;
        unsigned mfc = 0, idx = 0;
        if (params) {
            ms::getU(params, "DLSSG.MultiFrameCount", &mfc);
            ms::getU(params, "DLSSG.MultiFrameIndex", &idx);
        }
        NgxResult r = f ? f(cmd, h->inner, params, cb) : kFail;
        if (failed(r) || n <= 3 || (n % 10000) == 0)
            logf("Evaluate(Vulkan FG) #%llu (%u/%u) -> 0x%08X", (unsigned long long)n, idx, mfc, r);
        return r;
    }
    auto f = fn<T>(g_next, "NVSDK_NGX_VULKAN_EvaluateFeature");
    return f ? f(cmd, handle, params, cb) : kFail;
}

EXPORT NgxResult NVSDK_NGX_VULKAN_ReleaseFeature(NgxHandle* handle)
{
    using T = FnVkRelease;
    load();
    if (FgHandle* h = fgHandle(handle)) {
        {
            std::lock_guard<std::mutex> l(g_lock);
            g_handles.erase(handle);
        }
        auto f = fn<T>(g_fg, "NVSDK_NGX_VULKAN_ReleaseFeature");
        NgxResult r = f ? f(h->inner) : kFail;
        logf("ReleaseFeature(Vulkan FG id %u) -> dlssg 0x%08X", h->pub.Id, r);
        delete h;
        return r;
    }
    NEXT(T, "NVSDK_NGX_VULKAN_ReleaseFeature", handle);
}

EXPORT NgxResult NVSDK_NGX_VULKAN_Shutdown()
{
    using T = FnVkShutdown;
    load();
    shutdownFgVk(nullptr);
    if (g_standalone) return kOk;
    NEXT(T, "NVSDK_NGX_VULKAN_Shutdown");
}

EXPORT NgxResult NVSDK_NGX_VULKAN_Shutdown1(VkDevice device)
{
    using T = FnVkShutdown1;
    load();
    shutdownFgVk(device);
    if (g_standalone) return kOk;
    NEXT(T, "NVSDK_NGX_VULKAN_Shutdown1", device);
}

BOOL WINAPI DllMain(HINSTANCE self, DWORD reason, LPVOID)
{
    // the AMD driver's engine profile, before the game creates its device (driver_profile.h)
    if (reason == DLL_PROCESS_ATTACH) d4r_driver_profile::start(self);
    return TRUE;
}
