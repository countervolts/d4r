// d4r_nvngx_shim_native_d3d12.cpp: the native D3D12 engine (engine/d3d12). Preset K on Windows
// without vkd3d-proton, driven through d4r's submission hooks and, where the package has it,
// the d3dhip network behind d4r_hip_net.dll.

// the command-list stubs live in d4r_nvngx_shim.cpp, which assembles them once
#define D4R_D3D12_SPLIT_DECL 1
#include "d4r_nvngx_shim_internal.h"
#include "../engine/m_sizes.h"

#ifdef D4R_ENGINE_D3DHIP

static bool g_hipLoaded = false;

static bool load_hip_net()
{
    if (g_hipLoaded)
        return g_hipApi.create != nullptr;
    g_hipLoaded = true;
    // d4r_hip_net.dll sits in the d4r folder: beside nvngx.dll, but one level below d4r.asi (OptiScaler's plugins folder)
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&load_hip_net), &self);
    std::wstring path;
    if (self != nullptr)
    {
        wchar_t file[MAX_PATH * 3] = {};
        const DWORD length = GetModuleFileNameW(self, file, DWORD(std::size(file)));
        if (length > 0 && length < std::size(file))
        {
            path.assign(file, length);
            const size_t slash = path.find_last_of(L"\\/");
            path.resize(slash == std::wstring::npos ? 0 : slash + 1);
            path += L"d4r_hip_net.dll";
        }
    }
    if (!g_portable.dir.empty() && file_exists(g_portable.dir + L"\\d4r_hip_net.dll"))
        path = g_portable.dir + L"\\d4r_hip_net.dll";
    else if (!g_portable.sharedDir.empty() && file_exists(g_portable.sharedDir + L"\\d4r_hip_net.dll"))
        path = g_portable.sharedDir + L"\\d4r_hip_net.dll";
    else if (!g_portable.sharedDir.empty() && file_exists(g_portable.sharedDir + L"\\runtime\\d4r_hip_net.dll"))
        path = g_portable.sharedDir + L"\\runtime\\d4r_hip_net.dll";
    HMODULE module = path.empty() ? nullptr : LoadLibraryW(path.c_str());
    const DWORD pathError = GetLastError();
    if (module == nullptr)
        module = LoadLibraryW(L"d4r_hip_net.dll");
    if (module == nullptr)
    {
        logf("engine backend (D3D12, d3dhip): d4r_hip_net.dll could not be loaded (error %lu); using the DXIL network",
             pathError);
        return false;
    }
    g_hipApi.create = reinterpret_cast<decltype(g_hipApi.create)>(GetProcAddress(module, "d4rHipNetCreate"));
    g_hipApi.tokens = reinterpret_cast<decltype(g_hipApi.tokens)>(GetProcAddress(module, "d4rHipNetTokens"));
    g_hipApi.head = reinterpret_cast<decltype(g_hipApi.head)>(GetProcAddress(module, "d4rHipNetHead"));
    g_hipApi.run = reinterpret_cast<decltype(g_hipApi.run)>(GetProcAddress(module, "d4rHipNetRun"));
    g_hipApi.destroy = reinterpret_cast<decltype(g_hipApi.destroy)>(GetProcAddress(module, "d4rHipNetDestroy"));
    if (g_hipApi.create == nullptr || g_hipApi.tokens == nullptr || g_hipApi.head == nullptr || g_hipApi.run == nullptr ||
        g_hipApi.destroy == nullptr)
    {
        logf("engine backend (D3D12, d3dhip): d4r_hip_net.dll lacks the network's exports; using the DXIL network");
        g_hipApi = HipNetApi{};
        return false;
    }
    g_hipApi.useFence = reinterpret_cast<decltype(g_hipApi.useFence)>(GetProcAddress(module, "d4rHipNetUseFence"));
    g_hipApi.launchAfter = reinterpret_cast<decltype(g_hipApi.launchAfter)>(GetProcAddress(module, "d4rHipNetLaunchAfter"));
    g_hipApi.rrCreate = reinterpret_cast<decltype(g_hipApi.rrCreate)>(GetProcAddress(module, "d4rHipRrCreate"));
    g_hipApi.rrExternal = reinterpret_cast<decltype(g_hipApi.rrExternal)>(GetProcAddress(module, "d4rHipRrExternal"));
    g_hipApi.rrRun = reinterpret_cast<decltype(g_hipApi.rrRun)>(GetProcAddress(module, "d4rHipRrRun"));
    g_hipApi.rrUseFence = reinterpret_cast<decltype(g_hipApi.rrUseFence)>(GetProcAddress(module, "d4rHipRrUseFence"));
    g_hipApi.rrLaunchAfter = reinterpret_cast<decltype(g_hipApi.rrLaunchAfter)>(GetProcAddress(module, "d4rHipRrLaunchAfter"));
    g_hipApi.rrDestroy = reinterpret_cast<decltype(g_hipApi.rrDestroy)>(GetProcAddress(module, "d4rHipRrDestroy"));
    if (!g_hipApi.rrCreate || !g_hipApi.rrExternal || !g_hipApi.rrRun || !g_hipApi.rrUseFence || !g_hipApi.rrLaunchAfter ||
        !g_hipApi.rrDestroy)
        g_hipApi.rrCreate = nullptr;   // all or nothing: Ray Reconstruction keeps its DXIL network
    logf("engine backend (D3D12, d3dhip): d4r_hip_net.dll loaded (%s)",
         g_hipApi.useFence && g_hipApi.launchAfter ? "GPU-fence handoff available" : "CPU-serialized handoff only");
    return true;
}

#endif

static EngineBackendDx g_engineDx;

static std::string engine_model_directory(const char* variable, const wchar_t* folder)
{
    std::string directory = env_string(variable);
    if (!directory.empty())
        return directory;
    auto wideToAcp = [](const std::wstring& w) {
        char path[MAX_PATH * 3] = {};
        WideCharToMultiByte(CP_ACP, 0, w.c_str(), -1, path, sizeof(path), nullptr, nullptr);
        return std::string(path);
    };
    auto dirExists = [](const std::wstring& w) {
        const DWORD attr = GetFileAttributesW(w.c_str());
        return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
    };
    // 1. Primary: <portable_dir><folder> (e.g. plugins\d4r\engine\k or <game>\d4r\engine\k)
    const std::wstring primary = g_portable.dir + folder;
    if (dirExists(primary))
        return wideToAcp(primary);
    // 2. Parent fallback: if d4r.asi sits in <game>\plugins\d4r.asi while models are in <game>\d4r\engine\...
    const size_t slash = g_portable.dir.find_last_of(L"\\/");
    if (slash != std::wstring::npos)
    {
        const std::wstring parent = g_portable.dir.substr(0, slash);
        const size_t parentSlash = parent.find_last_of(L"\\/");
        if (parentSlash != std::wstring::npos)
        {
            const std::wstring sibling = parent.substr(0, parentSlash) + L"\\d4r" + folder;
            if (dirExists(sibling))
                return wideToAcp(sibling);
        }
    }
    // 3. Shared user cache fallback: <sharedDir>\engine-models\<newest>\<model> (or %LOCALAPPDATA%\d4r\engine-models)
    // Lets a clean 2-file d4r.asi + d4r.ini drop-in use the universal built K/M/L/RR models with no duplication.
    const wchar_t* sub = folder;
    if (_wcsnicmp(sub, L"\\engine\\", 8) == 0)
        sub += 8;
    else if (sub[0] == L'\\' || sub[0] == L'/')
        ++sub;
    std::wstring cacheBase = g_portable.sharedDir;
    if (cacheBase.empty())
    {
        wchar_t local[MAX_PATH] = {};
        const DWORD localLen = GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH);
        if (localLen > 0 && localLen < MAX_PATH)
            cacheBase = std::wstring(local, localLen) + L"\\d4r";
    }
    if (!cacheBase.empty() && *sub != L'\0')
    {
        const std::wstring root = cacheBase + L"\\engine-models";
        WIN32_FIND_DATAW fd{};
        HANDLE h = FindFirstFileW((root + L"\\*").c_str(), &fd);
        if (h != INVALID_HANDLE_VALUE)
        {
            std::wstring best;
            FILETIME bestTime{};
            do
            {
                if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0)
                    continue;
                if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0)
                    continue;
                const std::wstring cand = root + L"\\" + fd.cFileName + L"\\" + sub;
                if (dirExists(cand) && (best.empty() || CompareFileTime(&fd.ftLastWriteTime, &bestTime) > 0))
                {
                    best = cand;
                    bestTime = fd.ftLastWriteTime;
                }
            } while (FindNextFileW(h, &fd));
            FindClose(h);
            if (!best.empty())
                return wideToAcp(best);
        }
    }
    return wideToAcp(primary);
}

static bool rdna4_installed();

// d3dhip could not split the game's list this frame (native_split_frame logged why): the frame completes in the
// game's list with the network's previous results. True: give d3dhip up for this feature, its next frame runs on the
// DXIL engine. One miss used to do that at once, and a game whose list cannot be split for a frame or two (Path of
// Exile 2 on Windows, RX 7900 XTX: frame 2, at its first render-size change) then ran on the DXIL network for the
// rest of the session; on RDNA 3 that is the portable layout (since 12-06), and the user saw heavy smearing on the
// moving character that 11-10 (d3dhip throughout) did not have. d3dhip is now retried and only given up after
// kHipSplitGiveUp misses in a row or kHipSplitGiveUpTotal in all; D4R_D3DHIP_SPLIT_RETRY=0 gives up at once as before.
// A split that never saw its list's Close (engineHipSplitNever) ends it at once too: each retry would wait 2 s in vain.
static bool engine_dx_hip_split_missed(Feature& feature, uint32_t frame, const char* engine)
{
    constexpr unsigned kHipSplitGiveUp = 16, kHipSplitGiveUpTotal = 64;
    const unsigned run = ++feature.engineHipSplitMisses, total = ++feature.engineHipSplitMissTotal;
    const bool giveUp = env_uint("D4R_D3DHIP_SPLIT_RETRY", 1) == 0 || feature.engineHipSplitNever ||
                        run >= kHipSplitGiveUp || total >= kHipSplitGiveUpTotal;
    if (giveUp)
        logf("engine backend (D3D12%s, d3dhip): feature %u could not split its list at frame %u (%u in a row, %u in all); "
             "the DXIL engine replaces it", engine, feature.handle.Id, frame, run, total);
    else if (total <= 8)
        logf("engine backend (D3D12%s, d3dhip): feature %u could not split its list at frame %u; this frame keeps the "
             "network's previous results, d3dhip is tried again next frame", engine, feature.handle.Id, frame);
    return giveUp;
}

// a split that worked: a miss before it was transient
static void engine_dx_hip_split_ok(Feature& feature, uint32_t frame, const char* engine)
{
    if (feature.engineHipSplitMisses != 0)
        logf("engine backend (D3D12%s, d3dhip): feature %u split its list again at frame %u after %u miss(es)", engine,
             feature.handle.Id, frame, feature.engineHipSplitMisses);
    feature.engineHipSplitMisses = 0;
}

static void load_engine_dx_model(std::unique_ptr<d4r::dx::Model>& model, const char* variable, const wchar_t* folder)
{
    const std::string directory = engine_model_directory(variable, folder);
    try
    {
        // a K package built for RDNA 4 reads the WMMA registers in RDNA 4's layout: its DXIL network stays off other
        // GPUs (issue #75)
        const bool gfx12 = rdna4_installed();
        model = std::make_unique<d4r::dx::Model>(g.device, directory, gfx12);
        logf("engine backend (D3D12): model %s loaded%s%s%s", directory.c_str(), model->exact() ? " (exact)" : "",
             model->linearLighting() == 100 ? ", linear lighting full" :
             model->linearLighting() == 50  ? ", linear lighting half" : "",
             !model->dxilNetwork() ? "; its DXIL network was built for RDNA 4 only (rebuild the engine models on this "
                                     "GPU with install.cmd): preset K runs only with the HIP layers (d3dhip) here" : "");
    }
    catch (const std::exception& error)
    {
        logf("engine backend (D3D12): model %s: %s", directory.c_str(), error.what());
    }
}

// Preset M's package with its DXIL (compile_m.py --dxil on Windows): D4R_ENGINE_M_MODEL_DIR or d4r\engine\m
// (D4R_ENGINE_M_MODEL_LDR_DIR or d4r\engine\m-ldr for games without the HDR flag); preset L's likewise from
// D4R_ENGINE_L_MODEL_DIR or d4r\engine\l (D4R_ENGINE_L_MODEL_LDR_DIR, d4r\engine\l-ldr).

static std::string engine_m_directory(bool ldr, bool presetL)
{
    return presetL ? (ldr ? engine_model_directory("D4R_ENGINE_L_MODEL_LDR_DIR", L"\\engine\\l-ldr")
                          : engine_model_directory("D4R_ENGINE_L_MODEL_DIR", L"\\engine\\l"))
                   : (ldr ? engine_model_directory("D4R_ENGINE_M_MODEL_LDR_DIR", L"\\engine\\m-ldr")
                          : engine_model_directory("D4R_ENGINE_M_MODEL_DIR", L"\\engine\\m"));
}

// The AMD architecture of a PCI device id, for the shaders the native D3D12 engine may create: all of them use WMMA
// (RDNA 3 and later), and M's, L's and RR's FP8 WMMA ones RDNA 4 only. Creating a pipeline the GPU cannot run does
// not just fail: AMD's driver removes the game's device (FP8 shaders on an RX 7700 XT in Ghost of Tsushima; RDNA 3
// shaders on an RX 6800 in Delta Force, at the first pipeline). An id not listed counts as older.

static AmdGeneration amd_generation(unsigned device)
{
    // Navi 48 (RX 9070 XT / 9070 / 9070 GRE 0x7550, Radeon AI PRO R9700 0x7551), Navi 44 (RX 9060 XT / 9060)
    if (device == 0x7550 || device == 0x7551 || device == 0x7590)
        return AmdGeneration::Rdna4;
    // Navi 31/32/33 (RX 7000, Radeon PRO W7000, mobile), and the RDNA 3/3.5 APUs: Phoenix, Hawk Point, Strix Point,
    // Strix Halo, Krackan Point
    if ((device >= 0x7440 && device <= 0x749f) || device == 0x15bf || device == 0x15c8 || device == 0x1900 ||
        device == 0x1901 || device == 0x150e || device == 0x1586 || device == 0x1114)
        return AmdGeneration::Rdna3;
    return AmdGeneration::Older;
}

// The render adapter's PCI address through the kernel thunks (D3DKMTOpenAdapterFromLuid, KMTQAITYPE_ADAPTERADDRESS):
// DXGI reports OptiScaler's NVIDIA identity to every caller in the game, but not a different LUID or bus address.

static bool render_adapter_address(const LUID& luid, DWORD& bus, DWORD& address)
{
    struct OpenFromLuid { LUID luid; UINT adapter; };
    struct Query { UINT adapter; UINT type; void* data; UINT size; };
    struct Address { UINT bus, device, function; };
    struct Close { UINT adapter; };
    const HMODULE gdi = GetModuleHandleW(L"gdi32.dll") != nullptr ? GetModuleHandleW(L"gdi32.dll") : LoadLibraryW(L"gdi32.dll");
    if (gdi == nullptr)
        return false;
    const auto open = reinterpret_cast<LONG(WINAPI*)(OpenFromLuid*)>(
        reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTOpenAdapterFromLuid")));
    const auto query = reinterpret_cast<LONG(WINAPI*)(Query*)>(
        reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTQueryAdapterInfo")));
    const auto close = reinterpret_cast<LONG(WINAPI*)(Close*)>(
        reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTCloseAdapter")));
    if (open == nullptr || query == nullptr || close == nullptr)
        return false;
    OpenFromLuid adapter{luid, 0};
    if (open(&adapter) != 0)
        return false;
    Address location{};
    Query request{adapter.adapter, 6 /* KMTQAITYPE_ADAPTERADDRESS */, &location, sizeof(location)};
    const bool found = query(&request) == 0;
    Close closing{adapter.adapter};
    close(&closing);
    bus = location.bus;
    address = (location.device << 16) | location.function; // SPDRP_ADDRESS's encoding for PCI
    return found;
}

// The render adapter's PCI address as "0000:bb:dd.f" (empty when the kernel thunks cannot answer). The CUDA bridge
// selects its native kernels by the GPU target of the rendering GPU; with an iGPU beside the Radeon card it can only
// tell them apart by this address, and a native Windows device (not vkd3d-proton's) has no other source for it.
std::string render_adapter_pci_address(ID3D12Device* device)
{
    DWORD bus = 0, address = 0;
    LUID luid{};
    if (device == nullptr)
        return {};
    device->GetAdapterLuid(&luid);
    if (!render_adapter_address(luid, bus, address))
        return {};
    char text[32];
    std::snprintf(text, sizeof(text), "0000:%02x:%02x.%x", static_cast<unsigned>(bus & 0xff),
                  static_cast<unsigned>((address >> 16) & 0x1f), static_cast<unsigned>(address & 0x7));
    return text;
}

// The architecture of the AMD GPU the game renders on, from the PnP tree's PCI ids. When the render adapter's
// address cannot be read, the newest AMD GPU installed (an iGPU beside a Radeon card is the older one).
// Unknown: no AMD GPU found, or the PnP tree could not be read. luid: the render adapter's, null while no device is known.

static AmdGeneration find_amd_render_generation(const LUID* luid)
{
    DWORD renderBus = 0, renderAddress = 0;
    const bool located = luid != nullptr && render_adapter_address(*luid, renderBus, renderAddress);
    const HDEVINFO set = SetupDiGetClassDevsW(nullptr, L"PCI", nullptr, DIGCF_PRESENT | DIGCF_ALLCLASSES);
    if (set == INVALID_HANDLE_VALUE) return AmdGeneration::Unknown;
    AmdGeneration newest = AmdGeneration::Unknown, render = AmdGeneration::Unknown;
    unsigned renderId = 0;
    SP_DEVINFO_DATA data{};
    data.cbSize = sizeof(data);
    for (DWORD index = 0; SetupDiEnumDeviceInfo(set, index, &data); ++index)
    {
        wchar_t ids[512] = {};
        unsigned vendor = 0, device = 0;
        if (!SetupDiGetDeviceRegistryPropertyW(set, &data, SPDRP_HARDWAREID, nullptr, reinterpret_cast<PBYTE>(ids),
                                               sizeof(ids) - sizeof(wchar_t), nullptr) ||
            std::swscanf(ids, L"PCI\\VEN_%4x&DEV_%4x", &vendor, &device) != 2 || vendor != 0x1002)
            continue;
        const AmdGeneration found = amd_generation(device);
        newest = std::max(newest, found);
        DWORD bus = 0, address = 0;
        if (located &&
            SetupDiGetDeviceRegistryPropertyW(set, &data, SPDRP_BUSNUMBER, nullptr, reinterpret_cast<PBYTE>(&bus), sizeof(bus), nullptr) &&
            SetupDiGetDeviceRegistryPropertyW(set, &data, SPDRP_ADDRESS, nullptr, reinterpret_cast<PBYTE>(&address), sizeof(address), nullptr) &&
            bus == renderBus && address == renderAddress)
        {
            render = found;
            renderId = device;
            const wchar_t* const revision = std::wcsstr(ids, L"&REV_");
            g_renderPciId = device << 8 | (revision ? std::wcstoul(revision + 5, nullptr, 16) & 0xff : 0);
            // the render GPU's driver version ("32.0.32015.7029" is AMD Software 26.10.1), from its PnP driver key:
            // the real one, whatever DXGI reports to a game OptiScaler spoofs
            if (const HKEY key = SetupDiOpenDevRegKey(set, &data, DICS_FLAG_GLOBAL, 0, DIREG_DRV, KEY_READ);
                key != INVALID_HANDLE_VALUE)
            {
                wchar_t text[64] = {};
                DWORD size = sizeof(text) - sizeof(wchar_t);
                unsigned v[4] = {};
                if (RegQueryValueExW(key, L"DriverVersion", nullptr, nullptr, reinterpret_cast<LPBYTE>(text), &size) == ERROR_SUCCESS &&
                    std::swscanf(text, L"%u.%u.%u.%u", &v[0], &v[1], &v[2], &v[3]) == 4)
                    g_renderDriverVersion = (uint64_t(v[0]) << 48) | (uint64_t(v[1]) << 32) | (uint64_t(v[2]) << 16) | v[3];
                RegCloseKey(key);
            }
        }
    }
    SetupDiDestroyDeviceInfoList(set);
    const char* names[] = {"unknown", "older than RDNA 3", "RDNA 3", "RDNA 4"};
    if (render != AmdGeneration::Unknown)
        logf("render GPU: AMD 1002:%04x (%s), driver %u.%u.%u.%u", renderId, names[int(render)],
             unsigned(g_renderDriverVersion >> 48), unsigned(g_renderDriverVersion >> 32 & 0xffff),
             unsigned(g_renderDriverVersion >> 16 & 0xffff), unsigned(g_renderDriverVersion & 0xffff));
    else
        logf("render GPU: not identified (%s); the newest AMD GPU installed is %s",
             located ? "no PnP device at its PCI address" : luid ? "no kernel adapter address" : "no game device yet",
             names[int(newest)]);
    return render != AmdGeneration::Unknown ? render : newest;
}

// Looked up once the render adapter is known: the game's device, or for a Vulkan game (no D3D12 device) the LUID its
// frontend noted for the CUDA bridge. A game may ask for DLSS's requirements before it has a device: that answer is not
// kept, or the card and its driver would stay unknown.

AmdGeneration amd_render_generation(ID3D12Device* renderDevice)
{
    static std::atomic<int> known{-1};
    if (const int value = known.load(std::memory_order_acquire); value >= 0) return AmdGeneration(value);
    static std::mutex mutex;
    static int early = -1;
    std::lock_guard<std::mutex> lock(mutex);
    if (const int value = known.load(std::memory_order_acquire); value >= 0) return AmdGeneration(value);
    LUID luid{};
    bool haveLuid = renderDevice != nullptr;
    if (haveLuid)
        renderDevice->GetAdapterLuid(&luid);
    else if (const std::string low = env_string("D4R_CUDA_LUID_LOW"), high = env_string("D4R_CUDA_LUID_HIGH");
             !low.empty() && !high.empty())
    {
        luid.LowPart = std::strtoul(low.c_str(), nullptr, 0);
        luid.HighPart = static_cast<LONG>(std::strtoul(high.c_str(), nullptr, 0));
        haveLuid = true;
    }
    if (!haveLuid && early >= 0) return AmdGeneration(early);
    const AmdGeneration generation = find_amd_render_generation(haveLuid ? &luid : nullptr);
    if (haveLuid) known.store(int(generation), std::memory_order_release);
    else early = int(generation);
    return generation;
}

// Whether the game renders on an RDNA4 GPU (FP8 WMMA). Only asked once the game's device is known (g.device).

static bool rdna4_installed()
{
    return amd_render_generation(g.device) == AmdGeneration::Rdna4;
}

d4r::dx::MModel* native_engine_m(bool ldr, bool presetL)
{
    std::call_once(g_engineDx.mOnce[presetL][ldr], [ldr, presetL] {
        const std::string directory = engine_m_directory(ldr, presetL);
        const char* name = presetL ? "L" : "M";
        if (GetFileAttributesA((directory + "/offsets.bin").c_str()) == INVALID_FILE_ATTRIBUTES)
            return;
        // The FP8 WMMA shaders (RDNA 4) only with an RDNA 4 GPU installed (rdna4_installed): elsewhere the package's
        // rdna3/ ones. D4R_ENGINE_M_BACKEND=rdna3 or fp8 forces either.
        const std::string backend = env_string("D4R_ENGINE_M_BACKEND");
        if (backend == "fp8" || (backend != "rdna3" && rdna4_installed()))
        {
            try
            {
                auto model = std::make_unique<d4r::dx::MModel>(g.device, directory);
                if (model->isPresetL() != presetL)
                {
                    logf("engine backend (D3D12): %s holds a preset %s package, not %s", directory.c_str(), presetL ? "M" : "L", name);
                    return;
                }
                g_engineDx.modelM[presetL][ldr] = std::move(model);
                const auto& loaded = *g_engineDx.modelM[presetL][ldr];
                logf("engine backend (D3D12): preset %s model %s loaded%s", name, directory.c_str(),
                     loaded.isFast() ? " (Speed = fast)" : loaded.has64Lanes() ? " (exact, 64-lane waves)" :
                     loaded.isOlder() ? " (slower 32-lane waves: it is older than this DLL, install d4r again)" : "");
                return;
            }
            catch (const std::exception& error)
            {
                logf("engine backend (D3D12): preset %s model %s: %s", name, directory.c_str(), error.what());
            }
        }
        // GPUs without FP8 WMMA (RDNA 3): FP16 WMMA with software FP8 storage, from compile_m.py's rdna3/ shaders
        if (GetFileAttributesA((directory + "/rdna3/d3d12_ml.bin").c_str()) == INVALID_FILE_ATTRIBUTES)
            return;
        try
        {
            auto model = std::make_unique<d4r::dx::rdna3::MModel>(g.device, directory);
            if (model->isPresetL() != presetL)
            {
                logf("engine backend (D3D12): %s holds a preset %s package, not %s", directory.c_str(), presetL ? "M" : "L", name);
                return;
            }
            g_engineDx.modelMRdna3[presetL][ldr] = std::move(model);
            logf("engine backend (D3D12): preset %s model %s loaded (RDNA 3 shaders)", name, directory.c_str());
        }
        catch (const std::exception& error)
        {
            logf("engine backend (D3D12): preset %s model %s (RDNA 3 shaders): %s", name, directory.c_str(), error.what());
        }
    });
    return g_engineDx.modelM[presetL][ldr].get();
}

// [RayReconstruction] Speed = fast (D4R_RR_SPEED; ultra and fastest are its old names), read at every feature creation
// so OptiScaler's menu can switch it: preset F's RDNA 3 model built with D4R_RR_ULTRA=1 (compile_rr2.py, then
// compile_rr_dxil.py: the same network in this GPU's own arithmetic, not bit-exact), engine\rr-f-gfx11-fast
// (D4R_ENGINE_MODEL_RR_F_FAST_GFX11_DIR), model slot 3. Without its package (logged once) F runs the exact model.

static std::string native_engine_rr_fast_directory()
{
    return engine_model_directory("D4R_ENGINE_MODEL_RR_F_FAST_GFX11_DIR", L"\\engine\\rr-f-gfx11-fast");
}

static bool native_engine_rr_fast_package(const std::string& directory)
{
    std::string metadata;
    return GetFileAttributesA((directory + "/rr-d3d12.txt").c_str()) != INVALID_FILE_ATTRIBUTES &&
           read_whole_file(widen(directory + "\\rr.txt"), metadata) &&
           metadata.find("\narithmetic gfx11") != std::string::npos;
}

// Whether Speed = fast changes anything here, for OptiScaler's menu
bool native_engine_rr_fast_offered()
{
    if (!g.nativeD3d12Only)
        return GetFileAttributesA((rr_model_directory(6) + "\\rr.txt").c_str()) != INVALID_FILE_ATTRIBUTES;
    if (rdna4_installed() || env_string("D4R_ENGINE_M_BACKEND") == "fp8" ||
        amd_render_generation(g.device) != AmdGeneration::Rdna3 || env_uint("D4R_D3D12_RR_GFX11", 1) == 0)
        return false;
    static const bool haveFast = native_engine_rr_fast_package(native_engine_rr_fast_directory());
    return haveFast;
}

static bool native_engine_rr_fast_selected()
{
    const std::string speed = env_string("D4R_RR_SPEED");
    if (speed != "fast" && speed != "ultra" && speed != "fastest")
        return false;
    // RDNA 4's own model already runs that GPU's arithmetic: no fast model there
    if (rdna4_installed() || env_string("D4R_ENGINE_M_BACKEND") == "fp8" ||
        amd_render_generation(g.device) != AmdGeneration::Rdna3 || env_uint("D4R_D3D12_RR_GFX11", 1) == 0)
        return false;
    // checked once: this runs at every evaluate
    static const bool haveFast = native_engine_rr_fast_package(native_engine_rr_fast_directory());
    if (haveFast)
        return true;
    static std::once_flag noted;
    std::call_once(noted, [] {
        logf("engine backend (D3D12 RR F): Speed = fast needs %s (an RDNA 3 fast package); using the exact model",
             native_engine_rr_fast_directory().c_str());
    });
    return false;
}

static d4r::dx::RModel* native_engine_rr_fast()
{
    std::call_once(g_engineDx.rrOnce[3], [] {
        const std::string directory = native_engine_rr_fast_directory();
        try
        {
            auto model = std::make_unique<d4r::dx::RModel>(g.device, directory);
            if (model->preset() != 6)
                throw std::runtime_error("RR model preset mismatch");
            g_engineDx.rrModel[3] = std::move(model);
            logf("engine backend (D3D12 RR F): loaded %s (Speed = fast)", directory.c_str());
        }
        catch (const std::exception& e)
        {
            logf("engine backend (D3D12 RR F, Speed = fast): %s; using the exact model", e.what());
        }
    });
    return g_engineDx.rrModel[3].get();
}

bool native_engine_rr_reads_every_guide(unsigned preset) { return preset == 6 && rdna4_installed(); }

d4r::dx::RModel* native_engine_rr(unsigned preset)
{
    if(preset<4 || preset>6) return nullptr;
    if(preset==6 && native_engine_rr_fast_selected())
        if(auto* fast=native_engine_rr_fast()) return fast;
    const unsigned i=preset-4;
    std::call_once(g_engineDx.rrOnce[i],[i,preset]{
        static const char* variables[] = {"D4R_ENGINE_MODEL_RR_D_DIR", "D4R_ENGINE_MODEL_RR_E_DIR", "D4R_ENGINE_MODEL_RR_F_DIR"};
        static const wchar_t* folders[] = {L"\\engine\\rr-d", L"\\engine\\rr-e", L"\\engine\\rr-f"};
        // RDNA 3 (no FP8 matrices): presets D and E from the RDNA 3 packages engine\rr-d-gfx11 / rr-e-gfx11
        // (build_native_model.sh with D4R_RR_GFX11=1, then compile_rr_dxil.py: f16 WMMA, ZLUDA's gfx11 FP8 arithmetic
        // exactly, no FP8 instruction), as the Vulkan route takes them; D4R_ENGINE_MODEL_RR_D/E_GFX11_DIR override.
        // Preset F likewise from engine\rr-f-gfx11 (compile_rr2.py with D4R_RR_GFX11=1, then compile_rr_dxil.py).
        static const char* gfx11Variables[] = {"D4R_ENGINE_MODEL_RR_D_GFX11_DIR", "D4R_ENGINE_MODEL_RR_E_GFX11_DIR",
                                              "D4R_ENGINE_MODEL_RR_F_GFX11_DIR"};
        static const wchar_t* gfx11Folders[] = {L"\\engine\\rr-d-gfx11", L"\\engine\\rr-e-gfx11", L"\\engine\\rr-f-gfx11"};
        const bool fp8 = rdna4_installed() || env_string("D4R_ENGINE_M_BACKEND")=="fp8";
        const bool gfx11 = !fp8 && amd_render_generation(g.device) == AmdGeneration::Rdna3 &&
                           env_uint("D4R_D3D12_RR_GFX11", 1) != 0;
        const auto directory=gfx11 ? engine_model_directory(gfx11Variables[i],gfx11Folders[i]) : engine_model_directory(variables[i],folders[i]);
        if(GetFileAttributesA((directory+"/rr-d3d12.txt").c_str())==INVALID_FILE_ATTRIBUTES){
            if(gfx11)logf("engine backend (D3D12 RR %c): no RDNA 3 package (%s); not loaded",char('D'+i),directory.c_str());
            return;}
        // the package's arithmetic must match the GPU: an FP8 package's pipelines remove an RDNA 3 device (as M's do:
        // Ghost of Tsushima, RX 7700 XT), and a gfx11 package's register layouts are wrong on RDNA 4
        std::string metadata;
        const bool packageGfx11 = read_whole_file(widen(directory + "\\rr.txt"), metadata) &&
                                  metadata.find("\narithmetic gfx11") != std::string::npos;
        if(!fp8 && !packageGfx11){
            logf("engine backend (D3D12 RR %c): needs an RDNA 4 GPU (FP8 WMMA)%s; not loaded",char('D'+i),
                 " or an RDNA 3 package (engine\\rr-d-gfx11, rr-e-gfx11, rr-f-gfx11)");return;}
        if(fp8 && packageGfx11){
            logf("engine backend (D3D12 RR %c): %s is an RDNA 3 package; not loaded on this GPU",char('D'+i),directory.c_str());return;}
        try { auto model=std::make_unique<d4r::dx::RModel>(g.device,directory);
            if(model->preset()!=preset)throw std::runtime_error("RR model preset mismatch");
            g_engineDx.rrModel[i]=std::move(model);logf("engine backend (D3D12 RR %c): loaded %s",char('D'+i),directory.c_str());
        } catch(const std::exception& e){logf("engine backend (D3D12 RR): %s",e.what());}
    });
    return g_engineDx.rrModel[i].get();
}

// The RDNA 3 package of a preset (see native_engine_m, which loads both); null when the FP8 WMMA one is in use.

d4r::dx::rdna3::MModel* native_engine_m_rdna3(bool ldr, bool presetL)
{
    native_engine_m(ldr, presetL);
    return g_engineDx.modelMRdna3[presetL][ldr].get();
}

bool native_engine_package_present(bool ldr)
{
    const std::string directory = ldr ? engine_model_directory("D4R_ENGINE_MODEL_LDR_DIR", L"\\engine\\k-ldr")
                                      : engine_model_directory("D4R_ENGINE_MODEL_DIR", L"\\engine\\k");
    return GetFileAttributesA((directory + "/output_k.dxil").c_str()) != INVALID_FILE_ATTRIBUTES &&
           GetFileAttributesA((directory + "/weights.bin").c_str()) != INVALID_FILE_ATTRIBUTES;
}

bool native_engine_m_present(bool ldr, bool presetL)
{
    const std::string directory = engine_m_directory(ldr, presetL);
    if (GetFileAttributesA((directory + "/offsets.bin").c_str()) == INVALID_FILE_ATTRIBUTES)
        return false;
    const std::string backend = env_string("D4R_ENGINE_M_BACKEND");
    if (backend == "fp8" || (backend != "rdna3" && rdna4_installed()))
        return GetFileAttributesA((directory + "/d3d12_ml.bin").c_str()) != INVALID_FILE_ATTRIBUTES ||
               GetFileAttributesA((directory + (presetL ? "/enc0_lf.dxil" : "/enc0_m.dxil")).c_str()) != INVALID_FILE_ATTRIBUTES;
    return GetFileAttributesA((directory + "/rdna3/d3d12_ml.bin").c_str()) != INVALID_FILE_ATTRIBUTES;
}

bool native_engine_rr_present(unsigned preset)
{
    if (preset < 4 || preset > 6) return false;
    if (preset == 6 && native_engine_rr_fast_selected())
        return true;
    const unsigned i = preset - 4;
    static const char* variables[] = {"D4R_ENGINE_MODEL_RR_D_DIR", "D4R_ENGINE_MODEL_RR_E_DIR", "D4R_ENGINE_MODEL_RR_F_DIR"};
    static const wchar_t* folders[] = {L"\\engine\\rr-d", L"\\engine\\rr-e", L"\\engine\\rr-f"};
    static const char* gfx11Variables[] = {"D4R_ENGINE_MODEL_RR_D_GFX11_DIR", "D4R_ENGINE_MODEL_RR_E_GFX11_DIR",
                                              "D4R_ENGINE_MODEL_RR_F_GFX11_DIR"};
    static const wchar_t* gfx11Folders[] = {L"\\engine\\rr-d-gfx11", L"\\engine\\rr-e-gfx11", L"\\engine\\rr-f-gfx11"};
    const bool fp8 = rdna4_installed() || env_string("D4R_ENGINE_M_BACKEND") == "fp8";
    const bool gfx11 = !fp8 && amd_render_generation(g.device) == AmdGeneration::Rdna3 &&
                       env_uint("D4R_D3D12_RR_GFX11", 1) != 0;
    const auto directory = gfx11 ? engine_model_directory(gfx11Variables[i], gfx11Folders[i])
                                 : engine_model_directory(variables[i], folders[i]);
    if (GetFileAttributesA((directory + "/rr-d3d12.txt").c_str()) == INVALID_FILE_ATTRIBUTES)
        return false;
    std::string metadata;
    const bool packageGfx11 = read_whole_file(widen(directory + "\\rr.txt"), metadata) &&
                              metadata.find("\narithmetic gfx11") != std::string::npos;
    return fp8 ? !packageGfx11 : packageGfx11;
}

bool native_engine_available(bool ldr)
{
    if (ldr)
        std::call_once(g_engineDx.ldrOnce, [] { load_engine_dx_model(g_engineDx.modelLdr, "D4R_ENGINE_MODEL_LDR_DIR", L"\\engine\\k-ldr"); });
    else
        std::call_once(g_engineDx.once, [] { load_engine_dx_model(g_engineDx.model, "D4R_ENGINE_MODEL_DIR", L"\\engine\\k"); });
    return (ldr ? g_engineDx.modelLdr : g_engineDx.model) != nullptr;
}

static void engine_dx_submitted(void* owner, ID3D12Fence* fence, uint64_t value, uint64_t frequency)
{
    auto* state = static_cast<EngineDxFeature*>(owner);
    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->denoiser && !fence)
    {
        // The list already ran. Without a fence there is no proof of completion, so neither discard nor reuse is safe.
        logf("engine backend (D3D12 RR): no submission fence; the recording's resources are kept");
        return;
    }
    if (state->pending)
        state->submitted(fence, value);
    if (state->pendingTiming >= 0)
    {
        auto& sample = state->timings[state->pendingTiming];
        sample.fence = fence; sample.value = value;
        sample.frequency = frequency;
        state->pendingTiming = -1;
    }
    state->pending = false;
}

static void engine_dx_discarded(void* owner)
{
    auto* state = static_cast<EngineDxFeature*>(owner);
    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->pending)
        state->discarded();
    if (state->pendingTiming >= 0)
    {
        state->timings[state->pendingTiming].busy = false;
        state->pendingTiming = -1;
    }
    state->pending = false;
}

// A recording no hook will report (taken back from the tracker, or recorded without hooks): kept as executed
// without a fence, so its resources stay alive for the engine's unfenced frame count.

static void engine_dx_settle(EngineDxFeature& state)
{
    // RR cannot retire a recording without a fence. It stays pending, and in the retired list after a release, until
    // the hooks report the list executed, reset or destroyed.
    if (state.denoiser) return;
    const bool forgotten = d4r_submit::forget(&state) != 0;
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.pending && (forgotten || !g_engineDx.hooks))
    {
        state.submitted(nullptr, 0);
        state.pending = false;
    }
}

// Destroys released features once their frames have retired. Frames reported without a fence never retire on
// their own once the feature stops recording, so those features go after a few seconds.

static void reap_engine_dx()
{
    std::lock_guard<std::mutex> lock(g_engineDx.retiredMutex);
    const auto now = std::chrono::steady_clock::now();
    auto& retired = g_engineDx.retired;
    retired.erase(std::remove_if(retired.begin(), retired.end(), [&](const std::unique_ptr<EngineDxFeature>& state) {
        // a d3dhip split recorded before the release and not executed yet still runs this state's network between
        // its parts (issue #75); asked before the state's lock, which the split's hook takes under the split's
        if (d4r_split::uses(state.get()))
            return false;
        std::lock_guard<std::mutex> stateLock(state->mutex);
        return !state->pending && (state->idle() ||
            (!state->denoiser && now - state->released > std::chrono::seconds(5)));
    }), retired.end());
}

// A game texture smaller than the rectangle the engine would read or write this frame. That is a per-frame state
// (Marvel's Spider-Man 2 hands NGX such a frame mid-session, issue #66), not a property of the feature: skip only this
// frame (the game keeps its own output for it), keep the feature and its engine, and restart the temporal history on
// the next frame that is recorded. Returns false, as a refusal does.
static bool engine_dx_skip_uncovered(Feature& feature, const char* path, const char* plane, uint32_t x, uint32_t y,
                                     uint32_t width, uint32_t height, const D3D12_RESOURCE_DESC& desc, uint32_t frame)
{
    feature.engineHistoryLost = true;
    feature.engineFrameSkipped = true;
    if (++feature.engineRectMisses <= 3 || feature.engineRectMisses % 600 == 0)
        logf("engine backend (D3D12%s): the %s texture (%llux%u) does not cover its rectangle (%u,%u %ux%u); feature %u "
             "skips frame %u (%u such frames so far) and restarts its history on the next one",
             path, plane, static_cast<unsigned long long>(desc.Width), desc.Height, x, y, width, height,
             feature.handle.Id, frame, feature.engineRectMisses);
    return false;
}

void release_engine_dx(Feature& feature)
{
    if (feature.engineDx == nullptr)
        return;
    engine_dx_settle(*feature.engineDx);
    feature.engineDx->released = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(g_engineDx.retiredMutex);
        g_engineDx.retired.push_back(std::move(feature.engineDx));
    }
    reap_engine_dx();
}

// D4R_PROFILE stage names per D3D12 path: boundary 0 is the shim's, before the adapter's entry barriers, and the last
// one follows the adapter's exit barriers (restore); the engines' own boundaries lie between (FrameProfiler)

static const char* const kEngineDxStagesK[] = {"prepare", "setup", "exposure", "input", "enc0", "enc1", "enc2", "enc3",
    "enc4", "dec5", "dec4", "dec3", "dec2", "dec1", "dec0", "output", "finish", "restore"};

static const char* const kEngineDxStagesKHip[] = {"prepare", "setup", "exposure", "input", "external_network_wait",
    "output", "finish", "restore"};

static const char* const kEngineDxStagesM[] = {"prepare", "setup", "exposure", "input", "network", "expansion",
    "reconstruction", "downsample", "restore"};

static const char* const kEngineDxStagesMHip[] = {"prepare", "setup", "exposure", "input", "external_network_wait",
    "expansion", "reconstruction", "downsample", "restore"};

static const char* const kEngineDxStagesMRdna3[] = {"prepare", "setup", "exposure", "input", "network", "expansion",
    "reconstruction", "downsample", "finish"};

static const char* const kEngineDxStagesRR[] = {"prepare", "setup", "enc0", "enc1", "enc2", "enc3", "enc4", "enc5",
    "dec4", "dec3", "dec2", "dec1", "dec0", "output", "restore"};

static const char* const kEngineDxStagesRRHip[] = {"front", "external_network_wait", "back"};

// Resolve only completed submissions, without a CPU wait or queue flush. A
// discarded list never contributes a sample and an occupied slot is not reused.
// Returns the slot for this evaluation's boundaries (-1: not profiled); labels[i] names the stage ending at boundary
// i + 1 and must outlive the sample (string literals).

static int engine_dx_timing(EngineDxFeature& state, uint32_t frame, const char* preset, bool fast, const char* const* labels,
                            uint32_t stages, uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh)
{
    if (std::strncmp(preset, "RR_", 3) != 0) g_srRunsFast.store(fast, std::memory_order_relaxed);
    if (!g_engineDx.hooks || stages >= EngineDxFeature::TimingQueries) return -1;
    const bool share = share_wants(preset);
    if (!profile_enabled() && !share) return -1;
    constexpr uint32_t Q = EngineDxFeature::TimingQueries;
    if (!state.queries)
    {
        D3D12_QUERY_HEAP_DESC q{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, EngineDxFeature::TimingSlots * Q, 0};
        D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = uint64_t(EngineDxFeature::TimingSlots) * Q * 8;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(g.device->CreateQueryHeap(&q, IID_PPV_ARGS(&state.queries))) ||
            FAILED(g.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&state.readback))))
        {
            state.queries.Reset(); state.readback.Reset();
            logf("D4R_ENGINE_STAGE_PROFILE: GPU timestamps unavailable; inference continues without stage profiling");
            return -1;
        }
    }
    for (unsigned i = 0; i < state.timings.size(); ++i)
    {
        auto& t = state.timings[i];
        if (!t.busy || !t.fence || t.fence->GetCompletedValue() < t.value) continue;
        void* mapped = nullptr; D3D12_RANGE range{size_t(i) * Q * 8, size_t(i + 1) * Q * 8};
        const bool logged = !t.totalOnly && profile_log_frame(t.frame);
        if (t.frequency && (logged || t.share) && SUCCEEDED(state.readback->Map(0, &range, &mapped)))
        {
            uint64_t stamps[Q]; std::memcpy(stamps, static_cast<char*>(mapped) + range.Begin, sizeof(stamps));
            D3D12_RANGE none{0, 0}; state.readback->Unmap(0, &none);
            auto ms = [&](uint32_t a, uint32_t b) { return double(stamps[b] - stamps[a]) * 1000.0 / double(t.frequency); };
            // a boundary without a timestamp (a stage that did not run) folds its time into the next stage
            std::string stagesText;
            uint32_t previous = 0;
            char field[96];
            for (uint32_t boundary = 1; boundary <= t.stages; ++boundary)
            {
                if (!(t.written & (1u << boundary))) continue;
                std::snprintf(field, sizeof(field), " %s=%.3f", t.labels[boundary - 1], ms(previous, boundary));
                stagesText += field;
                previous = boundary;
            }
            if (t.share && (t.written & 1u) && previous > 0)
                share_sample(t.preset, t.fast, t.rw, t.rh, t.ow, t.oh, ms(0, previous));
            if (logged && (t.written & 1u) && previous > 0)
                logf("D4R_ENGINE_STAGE_PROFILE preset=%s gpu_frame=%u render=%ux%u output=%ux%u gpu_eval=%.3f%s "
                     "cpu_record=%.3f game_interval=%.3f", t.preset, t.frame, t.rw, t.rh, t.ow, t.oh, ms(0, previous),
                     stagesText.c_str(), t.cpuRecord, t.gameInterval);
        }
        t.busy = false; t.fence.Reset();
    }
    const auto now = ProfileClock::now();
    const double interval = state.profileAt.time_since_epoch().count() ? profile_ms(state.profileAt, now) : -1.0;
    state.profileAt = now;
    for (unsigned i = 0; i < state.timings.size(); ++i)
        if (!state.timings[i].busy)
        {
            auto& t = state.timings[i];
            t.busy = true; t.fast = fast; t.share = share; t.totalOnly = !profile_enabled(); t.frame = frame; t.preset = preset; t.labels = labels; t.stages = stages; t.written = 0;
            t.rw = rw; t.rh = rh; t.ow = ow; t.oh = oh;
            t.cpuRecord = -1; t.gameInterval = interval;
            state.profileRecordAt = now;
            return int(i);
        }
    return -1;
}

void engine_dx_mark(EngineDxFeature& state, int slot, ID3D12GraphicsCommandList* list, uint32_t boundary)
{
    if (slot < 0) return;
    auto& t = state.timings[slot];
    if (boundary > t.stages || (t.totalOnly && boundary != 0 && boundary != t.stages)) return;
    list->EndQuery(state.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, uint32_t(slot) * EngineDxFeature::TimingQueries + boundary);
    t.written |= 1u << boundary;
}

// The last boundary, then the timestamps into the readback buffer from the list that records the frame's last work

static void engine_dx_end_timing(EngineDxFeature& state, int slot, ID3D12GraphicsCommandList* list)
{
    if (slot < 0) return;
    auto& t = state.timings[slot];
    engine_dx_mark(state, slot, list, t.stages);
    const uint32_t first = uint32_t(slot) * EngineDxFeature::TimingQueries;
    for (uint32_t boundary = 0; boundary <= t.stages; ++boundary)
        if (t.written & (1u << boundary))
            list->ResolveQueryData(state.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, first + boundary, 1,
                                   state.readback.Get(), uint64_t(first + boundary) * 8);
    t.cpuRecord = profile_ms(state.profileRecordAt, ProfileClock::now());
    state.pendingTiming = slot;
}

#ifdef D4R_ENGINE_D3DHIP
static bool engine_dx_split_ready();
static void engine_dx_hip_fence(EngineDxFeature& state);
static void engine_dx_hip_network(void* owner, ID3D12CommandQueue* queue);
// M's and L's HIP layers exist in the fast arithmetic only, so PreferAccuracy keeps the DXIL network.
static bool rdna4_installed();
static bool engine_m_hip_allowed()
{
    if (env_uint("D4R_PREFER_ACCURACY", 0) != 0 || env_string("D4R_DX_NET") == "dxil")
        return false;
    // 0 = never, 1 = force on any GPU, 2 (default) = auto (RDNA 3 only; RDNA 4 keeps pure DXIL and avoids
    // command-list splits / d4r_hip_net.dll interaction, matching D4R_D3DHIP_K=2).
    const unsigned mode = env_uint("D4R_D3DHIP_M", 2);
    return mode == 1 || (mode == 2 && !rdna4_installed());
}
#endif

// The render size a D3D12 engine for presets M and L is made for: the one the feature was created with (NGX's maximum) until
// a frame is larger, then what NVIDIA's buffers grow to (engine/m_sizes.h). A dynamic resolution that keeps climbing thus starts a
// new engine, and with it a new history, four times at most. True when this frame made it grow.
static bool grow_m_capacity(Feature& feature, uint32_t width, uint32_t height)
{
    uint32_t (&capacity)[2] = feature.engineMCapacity;
    if (feature.engineMGrowths == 0)
    {
        capacity[0] = std::min(feature.width, feature.outWidth);
        capacity[1] = std::min(feature.height, feature.outHeight);
    }
    if (width <= capacity[0] && height <= capacity[1])
        return false;
    ++feature.engineMGrowths;
    capacity[0] = d4r::grownCapacity(feature.outWidth, width, feature.engineMGrowths);
    capacity[1] = d4r::grownCapacity(feature.outHeight, height, feature.engineMGrowths);
    return true;
}

// Presets M and L on GPUs without FP8 WMMA (engine/d3d12/runtime_m_rdna3.h): the same frame, recorded into the game's
// command list with FP16 WMMA and software FP8 storage. Same contract as engine_evaluate_d3d12_m.
// d3dhip (default when the package has them; D4R_D3DHIP_M=0 or D4R_DX_NET=dxil: the DXIL network): the ten Swin layers on the package's native HIP layers (compile_m.py --hip with a gfx110x
// kernel folder) between the engine's front and back, as for RDNA 4; the RDNA 3 engine converts its token-major
// tokens / dec1 to and from the network's plane layout (m_planes.hlsl), so its own input and expansion stages stay.

static bool engine_evaluate_d3d12_m_rdna3(Feature& feature, d4r::dx::rdna3::MModel& model, ID3D12GraphicsCommandList* list,
                                          ID3D12Resource* color, ID3D12Resource* depth, ID3D12Resource* motion,
                                          ID3D12Resource* output, const FrameParams& p, uint32_t frame)
{
    auto refuse = [&](const char* reason) {
        feature.engineRefused = true;
        logf("engine backend (D3D12, RDNA 3 M/L): %s; native feature %u rejected at frame %u", reason, feature.handle.Id, frame);
        release_engine_dx(feature);
        return false;
    };
    const bool ldr = (feature.flags & 0x1) == 0, presetL = feature.preset == 12;
    if (output == color || output == motion || output == depth)
        return refuse("input/output texture aliasing is not supported");
    if (p.colorBaseX || p.colorBaseY || p.depthBaseX || p.depthBaseY || p.mvBaseX || p.mvBaseY)
        return refuse("nonzero input texture origins are not implemented");
    std::call_once(g_engineDx.hooksOnce, [] {
        const char* failure = "";
        g_engineDx.hooks = d4r_submit::install(g.device, &failure);
        if (g_engineDx.hooks)
            logf("engine backend (D3D12): submission hooks installed");
        else
            logf("engine backend (D3D12): submission hooks unavailable (%s): frames retire by count", failure);
    });
    reap_engine_dx();
    const uint32_t capacityWidth = std::min(feature.outWidth, std::max(feature.width, p.renderWidth));
    const uint32_t capacityHeight = std::min(feature.outHeight, std::max(feature.height, p.renderHeight));
    bool reset = p.reset != 0 || feature.engineDx == nullptr;
    if (feature.engineDx != nullptr && feature.engineDx->upscalerRdna3 &&
        (p.renderWidth > feature.engineDx->upscalerRdna3->maxRenderWidth() || p.renderHeight > feature.engineDx->upscalerRdna3->maxRenderHeight()))
    {
        logf("engine backend (D3D12, RDNA 3 M/L): render size %ux%u beyond the engine's %ux%u: a new engine (history restarts)",
             p.renderWidth, p.renderHeight, feature.engineDx->upscalerRdna3->maxRenderWidth(), feature.engineDx->upscalerRdna3->maxRenderHeight());
        release_engine_dx(feature);
        reset = true;
    }
#ifdef D4R_ENGINE_D3DHIP
    // the HIP network's token grid is fixed: another render size needs a new network
    if (feature.engineDx != nullptr && feature.engineDx->hip != nullptr &&
        (p.renderWidth != feature.engineDx->hipWidth || p.renderHeight != feature.engineDx->hipHeight))
    {
        logf("engine backend (D3D12, RDNA 3 M/L, d3dhip): render size %ux%u, the network's is %ux%u: a new engine (history restarts)",
             p.renderWidth, p.renderHeight, feature.engineDx->hipWidth, feature.engineDx->hipHeight);
        release_engine_dx(feature);
        reset = true;
    }
#endif
    try
    {
        if (feature.engineDx == nullptr)
        {
#ifdef D4R_ENGINE_D3DHIP
            const std::string directory = engine_m_directory(ldr, presetL);
            const bool hipWanted = engine_m_hip_allowed() && !feature.engineMHipFailed && model.hasExternalStages() &&
                                   GetFileAttributesA((directory + "/hipnet.bin").c_str()) != INVALID_FILE_ATTRIBUTES &&
                                   GetFileAttributesA((directory + "/hip").c_str()) != INVALID_FILE_ATTRIBUTES;
            if (hipWanted && engine_dx_split_ready() && (feature.splitFence != nullptr || create_native_split(feature)) && load_hip_net())
            {
                try
                {
                    // the network's two buffers hold the token grid of this render size (as the RDNA 4 engine's)
                    const uint64_t bytes = d4r::dx::MEngine::networkBufferBytes(p.renderWidth, p.renderHeight);
                    auto state = std::make_unique<EngineDxFeature>();
                    char error[256] = {};
                    state->hip = g_hipApi.create(g.device, directory.c_str(), p.renderWidth, p.renderHeight, bytes, bytes,
                                                 error, sizeof(error));
                    if (state->hip == nullptr)
                        throw std::runtime_error(error[0] != '\0' ? error : "the HIP network could not be created");
                    engine_dx_hip_fence(*state);
                    state->hipTokens = g_hipApi.tokens(state->hip);
                    state->hipHead = g_hipApi.head(state->hip);
                    const d4r::dx::ExternalNetworkDx external{state->hipTokens.Get(), state->hipHead.Get()};
                    state->upscalerRdna3 = std::make_unique<d4r::dx::rdna3::GameUpscalerM>(model, feature.outWidth, feature.outHeight,
                                                                                            p.renderWidth, p.renderHeight, &external);
                    state->hipWidth = p.renderWidth;
                    state->hipHeight = p.renderHeight;
                    feature.engineDx = std::move(state);
                    logf("engine backend (D3D12): feature %u runs preset %c in the game's command list (%ux%u -> %ux%u%s), RDNA 3, "
                         "with its network on the model's HIP layers (d3dhip)", feature.handle.Id, presetL ? 'L' : 'M',
                         p.renderWidth, p.renderHeight, feature.outWidth, feature.outHeight, ldr ? ", LDR" : "");
                }
                catch (const std::exception& error)
                {
                    logf("engine backend (D3D12, RDNA 3 M/L, d3dhip): %s; using the DXIL network", error.what());
                }
            }
#endif
            if (feature.engineDx == nullptr)
            {
                auto state = std::make_unique<EngineDxFeature>();
                state->upscalerRdna3 = std::make_unique<d4r::dx::rdna3::GameUpscalerM>(model, feature.outWidth, feature.outHeight,
                                                                                        capacityWidth, capacityHeight);
                feature.engineDx = std::move(state);
                logf("engine backend (D3D12): feature %u runs preset %c in the game's command list (%ux%u -> %ux%u, capacity %ux%u%s), FP16 WMMA, no CUDA",
                     feature.handle.Id, presetL ? 'L' : 'M', p.renderWidth, p.renderHeight, feature.outWidth, feature.outHeight, capacityWidth,
                     capacityHeight, ldr ? ", LDR" : "");
            }
        }
    }
    catch (const std::exception& error)
    {
        logf("engine backend (D3D12, RDNA 3 M/L): %s", error.what());
        return refuse("the engine could not be created");
    }
    EngineDxFeature& state = *feature.engineDx;
    engine_dx_settle(state); // the previous frame, when no hook reported it
    d4r::dx::rdna3::MGameFrame game;
    const auto inputState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_INPUT_STATE", 0x40));
    const auto depthState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_DEPTH_STATE", 0x40));
    const auto outputState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_OUTPUT_STATE", 0x8));
    game.color = {color, inputState}; game.motion = {motion, inputState}; game.depth = {depth, depthState};
    game.output = {output, outputState, DXGI_FORMAT_UNKNOWN, p.outputBaseX, p.outputBaseY};
    auto& s = game.settings;
    s.jitter[0] = p.jitterX; s.jitter[1] = p.jitterY;
    s.motionScale[0] = p.mvScaleX; s.motionScale[1] = p.mvScaleY;
    s.renderWidth = p.renderWidth; s.renderHeight = p.renderHeight;
    s.displayMotion = (feature.flags & 0x2) == 0; s.depthInverted = (feature.flags & 0x8) != 0;
    s.reset = reset;
    try
    {
#ifdef D4R_ENGINE_D3DHIP
        const bool hip = state.hip != nullptr;
#else
        const bool hip = false;
#endif
        int timing = -1;
        EngineDxMarks marks{&state, -1, 0};
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            if ((feature.flags & 0x4) != 0 && p.mvScaleX != 0.0f && p.mvScaleY != 0.0f)
            {
                s.motionOffset[0] = (p.jitterX - state.committedJitter[0]) / p.mvScaleX;
                s.motionOffset[1] = (p.jitterY - state.committedJitter[1]) / p.mvScaleY;
            }
            timing = engine_dx_timing(state, frame, presetL ? "L" : "M", false, kEngineDxStagesMRdna3,
                                      stage_count(kEngineDxStagesMRdna3), p.renderWidth, p.renderHeight,
                                      feature.outWidth, feature.outHeight);
            marks.slot = timing;
            engine_dx_mark(state, timing, list, 0);
            if (hip) state.upscalerRdna3->recordFront(list, game, marks.profiler(1));
            else state.upscalerRdna3->record(list, game, marks.profiler(1));
        }
#ifdef D4R_ENGINE_D3DHIP
        if (hip)
        {
            // as engine_evaluate_d3d12_m: the split's mutex without state.mutex (the between-parts hook takes them the other way)
            ID3D12GraphicsCommandList* back = nullptr;
            const bool split = native_split_frame(feature, list, frame, engine_dx_hip_network, &state, &back);
            std::lock_guard<std::mutex> lock(state.mutex);
            if (split)
            {
                engine_dx_hip_split_ok(feature, frame, ", RDNA 3 M/L");
                state.upscalerRdna3->recordBack(back, marks.profiler(1));
                engine_dx_end_timing(state, timing, back);
            }
            else
            {
                if (engine_dx_hip_split_missed(feature, frame, ", RDNA 3 M/L"))
                    feature.engineMHipFailed = true;
                state.upscalerRdna3->recordBack(list, marks.profiler(1));
                engine_dx_end_timing(state, timing, list);
            }
            state.pendingJitter[0] = p.jitterX; state.pendingJitter[1] = p.jitterY;
            state.pending = true;
        }
        else
#endif
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            engine_dx_end_timing(state, timing, list);
            state.pendingJitter[0] = p.jitterX; state.pendingJitter[1] = p.jitterY;
            state.pending = true;
        }
    }
    catch (const std::exception& error)
    {
        logf("engine backend (D3D12, RDNA 3 M/L): %s", error.what());
        return refuse("the frame could not be recorded");
    }
    if (g_engineDx.hooks)
        d4r_submit::track(list, {&state, engine_dx_submitted, engine_dx_discarded});
    if (frame <= 3 || frame % 600 == 0)
        logf("engine frame %u recorded on D3D12 (RDNA 3), preset %c (reset %d, render %ux%u)", frame,
             presetL ? 'L' : 'M', s.reset, p.renderWidth, p.renderHeight);
    return true;
}

#ifdef D4R_ENGINE_D3DHIP

// d3dhip for presets M and L (engine/d3d12/hip_net_bridge.cpp): the model's native HIP layers run the network between
// the D3D12 engine's front and back. The game's command list is split there (d4r_d3d12_split.h): the front is
// submitted, its fence retires on the CPU, the HIP graph runs, and the back follows on the same queue. HDR and LDR
// packages use the same network; LDR only skips the exposure stages in front of it. L's front and back are its own
// plane-layout stages (enc0_l_planes / dec0_l_planes).

static bool engine_m_d3dhip_package(const std::string& directory, const d4r::dx::MModel& model)
{
    // The sets for a 64-lane wave are faster than the HIP layers, the default one with NVIDIA's own roundings (RX 9070 XT,
    // 720p -> 1440p: M 1.25 against 1.74 ms, [DLSS] Speed = fast 1.02; L 1.80 against 2.61, 1.42)
    if (!engine_m_hip_allowed() || model.has64Lanes()) return false;
    const bool presetL = model.isPresetL();
    auto exists = [&](const char* name) {
        return GetFileAttributesA((directory + "/" + name).c_str()) != INVALID_FILE_ATTRIBUTES;
    };
    return exists("hipnet.bin") && exists("hip") && exists(presetL ? "enc0_l_planes.dxil" : "enc0_m_planes.dxil") &&
           exists(presetL ? "dec0_l_planes.dxil" : "dec0_m_planes.dxil");
}

// The split hooks patch the command lists' vtable: installed once, only when the HIP route is used.

static bool engine_dx_split_ready()
{
    static std::once_flag once;
    static bool ready = false;
    std::call_once(once, [] {
        const char* failure = "";
        ready = d4r_split::install(g.device, &failure);
        if (ready)
            logf("engine backend (D3D12, d3dhip): command-list split available");
        else
            logf("engine backend (D3D12, d3dhip): command-list split unavailable (%s)", failure);
    });
    return ready;
}

// The front fence of a d3dhip feature: shared with HIP for the GPU-side handoff unless D4R_D3DHIP_SYNC=cpu, the bridge
// is older or the import fails (then the CPU-serialized one). Throws when no fence can be created at all.

static void engine_dx_hip_fence(EngineDxFeature& state)
{
    const bool gpu = env_string("D4R_D3DHIP_SYNC") != "cpu" &&
                     (state.hipRr != nullptr ? g_hipApi.rrUseFence && g_hipApi.rrLaunchAfter
                                             : g_hipApi.useFence && g_hipApi.launchAfter);
    if (FAILED(g.device->CreateFence(0, gpu ? D3D12_FENCE_FLAG_SHARED : D3D12_FENCE_FLAG_NONE,
                                     IID_PPV_ARGS(state.front.GetAddressOf()))))
        throw std::runtime_error("the front fence could not be created");
    if (!gpu)
        return;
    char error[256] = {};
    state.hipFenced = (state.hipRr != nullptr ? g_hipApi.rrUseFence(state.hipRr, state.front.Get(), error, sizeof(error))
                                              : g_hipApi.useFence(state.hip, state.front.Get(), error, sizeof(error))) == 0;
    logf("engine backend (D3D12, d3dhip): %s", state.hipFenced ? "GPU-fence handoff (no CPU wait between the parts)"
                                                                : (std::string("CPU-serialized handoff: ") + error).c_str());
}

// d4r_split's between-parts hook: the front has been submitted on `queue`. Wait for it on the CPU, run the network's
// graph (blocking, the documented d3dhip round trip), and return; the split then runs the back.

static void engine_dx_hip_network(void* owner, ID3D12CommandQueue* queue)
{
    auto& state = *static_cast<EngineDxFeature*>(owner);
    std::lock_guard<std::mutex> lock(state.mutex);
    if ((!state.hip && !state.hipRr) || !state.front)
        return;
    if (state.hipFenced)
    {
        // GPU-side: the queue signals the front, HIP waits for it, runs the network and signals; the queue's Wait
        // keeps the back (the split's second part) behind the network
        const uint64_t front = ++state.frontValue, network = ++state.frontValue;
        char error[256] = {};
        if (FAILED(queue->Signal(state.front.Get(), front)) ||
            (state.hipRr != nullptr ? g_hipApi.rrLaunchAfter(state.hipRr, front, network, error, sizeof(error))
                                    : g_hipApi.launchAfter(state.hip, front, network, error, sizeof(error))) != 0 ||
            FAILED(queue->Wait(state.front.Get(), network)))
        {
            // the back must not wait for a signal that never comes: release it, then fall back to the CPU handoff
            state.front->Signal(network);
            state.hipFenced = false;
            logf("engine backend (D3D12, d3dhip): the GPU-fence handoff failed (%s); CPU-serialized from the next frame",
                 error[0] != '\0' ? error : "a fence operation failed");
        }
        return;
    }
    const uint64_t value = ++state.frontValue;
    if (FAILED(queue->Signal(state.front.Get(), value)))
    {
        logf("engine backend (D3D12, d3dhip): signalling the front fence failed; the network did not run");
        return;
    }
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    const bool done = event != nullptr && SUCCEEDED(state.front->SetEventOnCompletion(value, event)) &&
                      WaitForSingleObject(event, 2000) == WAIT_OBJECT_0;
    if (event != nullptr) CloseHandle(event);
    if (!done)
    {
        logf("engine backend (D3D12, d3dhip): the front did not complete within 2 s; the network did not run");
        return;
    }
    char error[256] = {};
    if ((state.hipRr != nullptr ? g_hipApi.rrRun(state.hipRr, error, sizeof(error))
                                : g_hipApi.run(state.hip, error, sizeof(error))) != 0)
        logf("engine backend (D3D12, d3dhip): %s", error[0] != '\0' ? error : "the network failed");
}

#endif

// [DLSS] RoundHistory: K, M and L as if the picture that they keep for the next frame were rounded to the nearest binary16. NVIDIA's
// store, and so the default, cuts toward zero: M and L lose a little light every frame, and K draws thin lines as rows of dots
// (FrameSettings::roundHistory). The stages for RDNA 4 have it, exact and fast. Read every frame: the menu and a reload of
// d4r.ini switch it in the game. PreferAccuracy keeps NVIDIA's way.
static bool round_history()
{
    const bool on = env_uint("D4R_ENGINE_ROUND_HISTORY", 0) != 0 && env_uint("D4R_PREFER_ACCURACY", 0) == 0;
    static std::atomic<bool> logged{false};
    if (logged.exchange(on) != on)
        logf("engine backend (D3D12): RoundHistory %s", on ? "on (models built before this version ignore it)" : "off");
    return on;
}

// Preset M on the native D3D12 engine (engine/d3d12/runtime_m_d3d12.h). NGX measures the exposure for this preset, so
// the exposure flags and texture are ignored, as on the Vulkan engine (engine_evaluate_m).

static bool engine_evaluate_d3d12_m(Feature& feature, ID3D12GraphicsCommandList* list, ID3D12Resource* color,
                                    ID3D12Resource* depth, ID3D12Resource* motion, ID3D12Resource* output,
                                    const FrameParams& p, uint32_t frame)
{
    auto refuse = [&](const char* reason) {
        feature.engineRefused = true;
        logf("engine backend (D3D12, M): %s; native feature %u rejected at frame %u", reason, feature.handle.Id, frame);
        release_engine_dx(feature);
        return false;
    };
    const bool ldr = (feature.flags & 0x1) == 0, presetL = feature.preset == 12;
    d4r::dx::MModel* const model = native_engine_m(ldr, presetL);
    if (model == nullptr)
        if (d4r::dx::rdna3::MModel* const rdna3 = native_engine_m_rdna3(ldr, presetL))
            return engine_evaluate_d3d12_m_rdna3(feature, *rdna3, list, color, depth, motion, output, p, frame);
    if (model == nullptr)
        return refuse(presetL ? (ldr ? "no D3D12 L model (engine\\l-ldr) for a game without the HDR flag" : "no D3D12 L model (engine\\l)")
                              : (ldr ? "no D3D12 M model (engine\\m-ldr) for a game without the HDR flag" : "no D3D12 M model (engine\\m)"));
    const bool displayMotion = (feature.flags & 0x2) == 0;
    if (displayMotion && !model->hasDisplayMotion())
        return refuse(presetL ? "display-resolution motion vectors need an L model rebuilt by the current compile_m.py"
                              : "display-resolution motion vectors need an M model rebuilt by the current compile_m.py");
    if (output == color || output == motion || output == depth)
        return refuse("input/output texture aliasing is not supported");
    if (!model->hasOrigins() &&
        (p.colorBaseX || p.colorBaseY || p.depthBaseX || p.depthBaseY || p.mvBaseX || p.mvBaseY || p.outputBaseX || p.outputBaseY))
        return refuse("texture rectangles with nonzero origins need the model's stages for RDNA 4 (compile_m.py *_x64v2.dxil)");
    std::call_once(g_engineDx.hooksOnce, [] {
        const char* failure = "";
        g_engineDx.hooks = d4r_submit::install(g.device, &failure);
        if (g_engineDx.hooks)
            logf("engine backend (D3D12): submission hooks installed");
        else
            logf("engine backend (D3D12): submission hooks unavailable (%s): frames retire by count", failure);
    });
    reap_engine_dx();

    d4r::dx::GameFrameM game;
    const auto inputState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_INPUT_STATE", 0x40));
    const auto depthState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_DEPTH_STATE", 0x40));
    const auto outputState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_OUTPUT_STATE", 0x8));
    struct Source
    {
        ID3D12Resource* resource;
        d4r::dx::GameTexture* texture;
        uint32_t x, y, width, height;
        D3D12_RESOURCE_STATES state;
        const char* plane;
    };
    const Source sources[4] = {
        {color, &game.color, p.colorBaseX, p.colorBaseY, p.renderWidth, p.renderHeight, inputState, "color"},
        {depth, &game.depth, p.depthBaseX, p.depthBaseY, p.renderWidth, p.renderHeight, depthState, "depth"},
        {motion, &game.motion, p.mvBaseX, p.mvBaseY, displayMotion ? feature.outWidth : p.renderWidth,
         displayMotion ? feature.outHeight : p.renderHeight, inputState, "motion"},
        {output, &game.output, p.outputBaseX, p.outputBaseY, feature.outWidth, feature.outHeight, outputState, "output"},
    };
    for (const Source& source : sources)
    {
        if (source.resource == nullptr)
            return refuse("a texture is missing");
        *source.texture = {source.resource, source.state, DXGI_FORMAT_UNKNOWN, source.x, source.y};
        const char* reason = nullptr;
        if (source.texture != &game.output && !d4r::dx::gameInputTexture(g.device, *source.texture, &reason))
            return refuse(reason);
        D3D12_RESOURCE_DESC desc;
        source.resource->GetDesc(&desc);
        if (source.texture == &game.output && !(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
            return refuse("the output does not allow unordered access");
        if (uint64_t(source.x) + source.width > desc.Width || uint64_t(source.y) + source.height > desc.Height)
            return engine_dx_skip_uncovered(feature, ", M", source.plane, source.x, source.y, source.width, source.height, desc, frame);
    }
    auto& s = game.settings;
    s.renderWidth = p.renderWidth; s.renderHeight = p.renderHeight;
    s.jitter[0] = p.jitterX; s.jitter[1] = p.jitterY;
    s.motionScale[0] = p.mvScaleX; s.motionScale[1] = p.mvScaleY;
    s.displayMotion = displayMotion;
    jittered_motion_offset(feature, p, feature.engineJitter, s.motionOffset);
    s.reset = p.reset != 0 || feature.engineDx == nullptr || feature.engineHistoryLost;
    s.depthInverted = (feature.flags & 0x8) != 0;
    s.quality = feature.quality;
    s.roundHistory = model->has64Lanes() && round_history();
#ifdef D4R_ENGINE_D3DHIP
    // the HIP network's code objects are built for one render size: a different one starts a new engine at its size
    if (feature.engineDx != nullptr && feature.engineDx->hip &&
        (p.renderWidth != feature.engineDx->hipWidth || p.renderHeight != feature.engineDx->hipHeight))
    {
        logf("engine backend (D3D12, d3dhip): render size %ux%u differs from the network's %ux%u: a new engine (history restarts)",
             p.renderWidth, p.renderHeight, feature.engineDx->hipWidth, feature.engineDx->hipHeight);
        release_engine_dx(feature);
        s.reset = true;
    }
    // a failed split leaves this frame's engine external: the next frame is created with the DXIL network instead
    if (feature.engineMHipFailed && feature.engineDx != nullptr && feature.engineDx->hip)
    {
        release_engine_dx(feature);
        s.reset = true;
    }
#endif
    // a frame beyond the engine's capacity starts a new engine, which goes on from the old one's exposure, jitter and frame counter
    grow_m_capacity(feature, p.renderWidth, p.renderHeight);
    const uint32_t capacityWidth = feature.engineMCapacity[0], capacityHeight = feature.engineMCapacity[1];
    const bool outgrown = feature.engineDx != nullptr && feature.engineDx->upscalerM &&
        (p.renderWidth > feature.engineDx->upscalerM->maxRenderWidth() || p.renderHeight > feature.engineDx->upscalerM->maxRenderHeight());
    if (outgrown)
    {
        logf("engine backend (D3D12, M): render size %ux%u beyond the engine's %ux%u: a new engine for %ux%u (history restarts)",
             p.renderWidth, p.renderHeight, feature.engineDx->upscalerM->maxRenderWidth(), feature.engineDx->upscalerM->maxRenderHeight(),
             capacityWidth, capacityHeight);
        s.reset = true;
    }
    try
    {
        if (feature.engineDx == nullptr || outgrown)
        {
#ifdef D4R_ENGINE_D3DHIP
            if (!feature.engineMHipFailed && !outgrown)
            {
                const std::string directory = engine_m_directory(ldr, presetL);
                if (engine_m_d3dhip_package(directory, *model) && engine_dx_split_ready() &&
                    (feature.splitFence != nullptr || create_native_split(feature)) && load_hip_net())
                {
                    try
                    {
                        // the input stage writes the token grid of this render size; the network's two buffers both hold it
                        const uint64_t bytes = d4r::dx::MEngine::networkBufferBytes(p.renderWidth, p.renderHeight);
                        auto state = std::make_unique<EngineDxFeature>();
                        char error[256] = {};
                        state->hip = g_hipApi.create(g.device, directory.c_str(), p.renderWidth, p.renderHeight, bytes,
                                                     bytes, error, sizeof(error));
                        if (state->hip == nullptr)
                            throw std::runtime_error(error[0] != '\0' ? error : "the HIP network could not be created");
                        // the state destroys the network if the rest of the creation throws
                        engine_dx_hip_fence(*state);
                        state->hipTokens = g_hipApi.tokens(state->hip);
                        state->hipHead = g_hipApi.head(state->hip);
                        const d4r::dx::ExternalNetworkDx external{state->hipTokens.Get(), state->hipHead.Get()};
                        state->upscalerM = std::make_unique<d4r::dx::GameUpscalerM>(*model, feature.outWidth, feature.outHeight,
                                                                                    p.renderWidth, p.renderHeight, &external);
                        state->hipWidth = p.renderWidth;
                        state->hipHeight = p.renderHeight;
                        feature.engineDx = std::move(state);
                        logf("engine backend (D3D12): feature %u runs preset %c in the game's command list (%ux%u -> %ux%u) with "
                             "its network on the model's HIP layers (d3dhip)",
                             feature.handle.Id, presetL ? 'L' : 'M', p.renderWidth, p.renderHeight, feature.outWidth,
                             feature.outHeight);
                    }
                    catch (const std::exception& error)
                    {
                        logf("engine backend (D3D12, d3dhip): %s; using the DXIL network", error.what());
                    }
                }
            }
#endif
            if (feature.engineDx == nullptr || outgrown)
            {
                auto state = std::make_unique<EngineDxFeature>();
                state->upscalerM = std::make_unique<d4r::dx::GameUpscalerM>(*model, feature.outWidth, feature.outHeight,
                                                                            capacityWidth, capacityHeight);
                if (outgrown)
                {
                    state->upscalerM->continueFrom(*feature.engineDx->upscalerM);
                    release_engine_dx(feature);
                }
                feature.engineDx = std::move(state);
                logf("engine backend (D3D12): feature %u runs preset %c in the game's command list (%ux%u -> %ux%u, capacity %ux%u%s)",
                     feature.handle.Id, presetL ? 'L' : 'M', p.renderWidth, p.renderHeight, feature.outWidth, feature.outHeight, capacityWidth,
                     capacityHeight, ldr ? ", LDR" : "");
            }
        }
    }
    catch (const std::exception& error)
    {
        logf("engine backend (D3D12, M): %s", error.what());
        return refuse("the engine could not be created");
    }
    EngineDxFeature& state = *feature.engineDx;
    engine_dx_settle(state); // the previous frame, when no hook reported it
    try
    {
        int timing = -1;
#ifdef D4R_ENGINE_D3DHIP
        const bool hip = state.hip != nullptr;
#else
        const bool hip = false;
#endif
        EngineDxMarks marks{&state, -1, 0};
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            timing = engine_dx_timing(state, frame, presetL ? "L" : "M", model->isFast(), hip ? kEngineDxStagesMHip : kEngineDxStagesM,
                                      hip ? stage_count(kEngineDxStagesMHip) : stage_count(kEngineDxStagesM),
                                      p.renderWidth, p.renderHeight, feature.outWidth, feature.outHeight);
            marks.slot = timing;
            engine_dx_mark(state, timing, list, 0);
#ifdef D4R_ENGINE_D3DHIP
            if (hip) state.upscalerM->recordFront(list, game, marks.profiler(1));
            else
#endif
            state.upscalerM->record(list, game, marks.profiler(1));
        }
        // the end timestamp goes into the list that records the frame's last work (the split's second part, if any)
        auto endTiming = [&](ID3D12GraphicsCommandList* recorded) { engine_dx_end_timing(state, timing, recorded); };
#ifdef D4R_ENGINE_D3DHIP
        if (hip)
        {
            // the split's mutex is taken here without state.mutex: the between-parts hook takes them the other way
            ID3D12GraphicsCommandList* back = nullptr;
            const bool split = native_split_frame(feature, list, frame, engine_dx_hip_network, &state, &back);
            std::lock_guard<std::mutex> lock(state.mutex);
            if (split)
            {
                engine_dx_hip_split_ok(feature, frame, " M/L");
                state.upscalerM->recordBack(back, marks.profiler(5));
                endTiming(back);
            }
            else
            {
                // no second part: complete the frame in the game's list (the network's head is the previous frame's);
                // repeated misses have the next frame's engine run the DXIL network instead
                if (engine_dx_hip_split_missed(feature, frame, " M/L"))
                    feature.engineMHipFailed = true;
                state.upscalerM->recordBack(list, marks.profiler(5));
                endTiming(list);
            }
            state.pending = true;
        }
        else
#endif
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            endTiming(list);
            state.pending = true;
        }
    }
    catch (const std::exception& error)
    {
        logf("engine backend (D3D12, M): %s", error.what());
        return refuse("the frame could not be recorded");
    }
    if (g_engineDx.hooks)
        d4r_submit::track(list, {&state, engine_dx_submitted, engine_dx_discarded});
    feature.engineJitter[0] = p.jitterX;
    feature.engineJitter[1] = p.jitterY;
    feature.engineHistoryLost = false;
    if (frame <= 3 || frame % 600 == 0)
        logf("engine frame %u recorded on D3D12, preset %c (jitter %.6f,%.6f, reset %d, mvScale %.3f,%.3f, render %ux%u)", frame,
             presetL ? 'L' : 'M', p.jitterX, p.jitterY, s.reset, p.mvScaleX, p.mvScaleY, p.renderWidth, p.renderHeight);
    return true;
}

// A frame Ray Reconstruction cannot run for a reason that may pass: something the game gave this frame, or an exception
// (`failed`; out of video memory, for one), after which the caller has released the engine. As
// engine_dx_skip_uncovered: only this frame is skipped, and the next one that runs restarts the history, which also
// carries over a Reset the game sent with this one. A new engine is only tried after a pause, in which the old one's
// memory is freed (`why` null: a frame of that pause). True: give the engine up, after kRrGiveUp frames in a row or
// kRrFailuresGiveUp engines in all.
static bool engine_dx_rr_skip(Feature& feature, uint32_t frame, const char* why, bool failed)
{
    constexpr uint32_t kRrGiveUp = 240, kRrRetryPause = 30, kRrFailuresGiveUp = 64;
    if (failed)
    {
        ++feature.engineFailures;
        feature.engineRetryAt = frame + kRrRetryPause;
    }
    ++feature.engineSkips;
    if (why != nullptr && (feature.engineSkips >= kRrGiveUp || feature.engineFailures >= kRrFailuresGiveUp))
        return true;
    feature.engineHistoryLost = true;
    // before its first picture the game hears of the failure, as an engine that never runs has always reported it
    feature.engineFrameSkipped = feature.engineFrames != 0;
    if (feature.engineSkips == 1 && ++feature.engineSkipRuns <= 8)
        logf("engine backend (D3D12 RR): feature %u skips frame %u: %s; %s", feature.handle.Id, frame, why,
             failed ? "a new engine is tried after a pause" : "it goes on with the next frame that can run");
    return false;
}

static bool engine_evaluate_d3d12_rr(Feature &feature, ID3D12GraphicsCommandList *list, ID3D12Resource *color,
                                     ID3D12Resource *depth, ID3D12Resource *motion, ID3D12Resource *output,
                                     void *parameters, const FrameParams &p, uint32_t frame)
{
    auto refuse = [&](const char *why) {
        feature.engineRefused = true;
        logf("engine backend (D3D12 RR): feature %u frame %u refused: %s", feature.handle.Id, frame, why);
        release_engine_dx(feature);
        return false;
    };
    // what the feature was created with cannot change (refuse); what comes with a frame can (skip)
    auto skip = [&](const char *why, bool failed = false) {
        if (!engine_dx_rr_skip(feature, frame, why, failed))
            return false;
        return refuse(("given up after " + std::to_string(feature.engineSkips) + " frames in a row and " +
                       std::to_string(feature.engineFailures) + " failed engines in all: " + why).c_str());
    };
    auto *model = native_engine_rr(feature.preset);
    if (!model)
        return refuse("a matching native D/E/F model is missing");
    // Preset F's kernels take the colour as HDR whatever flag 1 says, and jittered vectors (flag 4) with the change of the jitter
    const bool anyColor = model->preset() == 6 && !model->gfx11();
    if ((feature.flags & 2) == 0 || (!anyColor && ((feature.flags & 1) == 0 || (feature.flags & 4) != 0)))
        return refuse(anyColor ? "requires render-resolution motion" : "requires HDR and unjittered render-resolution motion");
    // Below 4/3 scaling (DLAA and near-native) the ordinary post kernel's 12x21 cache does not cover the output tile: a
    // model without the wider one (post_1x.dxil, for NGX's rr2_post_kernel_3_2) refuses instead of recording garbage.
    if (model->preset() == 6 && d4r_rr_needs_post_3_2(feature.outWidth, feature.outHeight, p.renderWidth, p.renderHeight) &&
        !model->hasPost32())
        return skip("preset F below 4/3 scaling needs rr2_post_kernel_3_2, which the model lacks (rebuild it with compile_rr_dxil.py)");
    if (get_resource(parameters, "DLSSD.OutputAlpha"))
        return skip("RR output alpha is unsupported");
    if (!p.auxMatrixSet[0] || !p.auxMatrixSet[1])
        return skip("camera matrices missing");
    if (p.colorBaseX || p.colorBaseY || p.depthBaseX || p.depthBaseY || p.mvBaseX || p.mvBaseY || p.outputBaseX ||
        p.outputBaseY)
        return skip("nonzero texture origins are unsupported");
    for (auto &origin : p.auxSubrect)
        if (origin[0] || origin[1])
            return skip("nonzero guide origins are unsupported");
    d4r::dx::GameFrameR game;
    ID3D12Resource *normals = get_resource(parameters, "GBuffer.Normals");
    ID3D12Resource *roughness = get_resource(parameters, "GBuffer.Roughness");
    const bool packed = p.auxScalar[AuxRoughnessMode] == 1 &&
                        (model->preset() == 6 || !roughness);
    if (packed)
        roughness = normals;
    ID3D12Resource *diffuse = get_resource(parameters, "DLSS.Input.DiffuseAlbedo");
    if (!diffuse)
        diffuse = get_resource(parameters, "GBuffer.DiffuseAlbedo");
    ID3D12Resource *specular = get_resource(parameters, "DLSS.Input.SpecularAlbedo");
    if (!specular)
        specular = get_resource(parameters, "GBuffer.SpecularAlbedo");
    if (!normals || !roughness || !diffuse || !specular)
        return skip("missing required RR guides");
    // Preset F's stages for RDNA 4 read every guide that NVIDIA's do. NGX has one place for the fog's and the subsurface guide; the
    // fog's wins
    const bool every = model->preset() == 6 && !model->gfx11();
    auto spare = [&](const char *name) { return every ? get_resource(parameters, name) : nullptr; };
    ID3D12Resource *fogOrSubsurface = spare("DLSSD.ColorBeforeFog");
    if (!fogOrSubsurface)
        fogOrSubsurface = get_resource(parameters, "DLSSD.ScreenSpaceSubsurfaceScatteringGuide");
    // The transparency layer is the particle layer under its other name, which NGX reads when the game gives no colour before
    // particles. Its opacity and motion belong to either.
    ID3D12Resource *particles = get_resource(parameters, "DLSSD.ColorBeforeParticles");
    const bool transparencyLayer = particles == nullptr;
    if (transparencyLayer)
        particles = spare("DLSS.TransparencyLayer");
    auto inputState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_INPUT_STATE", 0x40));
    auto depthState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_DEPTH_STATE", 0x40));
    auto outputState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_OUTPUT_STATE", 0x8));
    struct Source
    {
        ID3D12Resource *resource;
        d4r::dx::GameTexture *texture;
        D3D12_RESOURCE_STATES state;
        const char *plane;
        bool spare = false; // left out where it cannot be read or does not cover the render size
    };
    Source sources[] = {
        {color, &game.color, inputState, "color"},
        {depth, &game.depth, depthState, "depth"},
        {motion, &game.motion, inputState, "motion"},
        {normals, &game.normals, inputState, "normals"},
        {roughness, &game.roughness, inputState, "roughness"},
        {diffuse, &game.diffuseAlbedo, inputState, "diffuse albedo"},
        {specular, &game.specularAlbedo, inputState, "specular albedo"},
        {get_resource(parameters, "DLSSD.SpecularHitDistance"), &game.specularHitDistance, inputState, "specular hit distance"},
        {get_resource(parameters, "DLSS.DisocclusionMask"), &game.disocclusionMask, inputState, "disocclusion mask"},
        {fogOrSubsurface, &game.subsurfaceGuide, inputState, "fog or subsurface guide", every},
        {particles, &game.colorBeforeParticles, inputState, transparencyLayer ? "transparency layer" : "color before particles",
         transparencyLayer},
        {particles ? spare("DLSS.TransparencyLayerOpacity") : nullptr, &game.particleOpacity, inputState,
         "transparency layer opacity", true},
        {particles ? spare("DLSS.TransparencyLayerMvecs") : nullptr, &game.particleMotion, inputState,
         "transparency layer motion", true},
        {spare("GBuffer.SpecularMvec"), &game.specularMotion, inputState, "specular motion", true},
        {spare("DLSSD.DepthOfFieldGuide"), &game.depthOfFieldGuide, inputState, "depth of field guide", true},
        {spare("DLSSD.ColorBeforeTransparency"), &game.colorBeforeTransparency, inputState, "color before transparency", true},
        {spare("DLSSD.ResponsivityMask"), &game.responsivityMask, inputState, "responsivity mask", true},
        {output, &game.output, outputState, "output"}};
    for (auto &source : sources)
    {
        if (!source.resource)
            continue;
        *source.texture = {source.resource, source.state, DXGI_FORMAT_UNKNOWN, 0, 0};
        D3D12_RESOURCE_DESC desc;
        source.resource->GetDesc(&desc);
        if (source.texture == &game.output)
        {
            // the engine would throw for these, and an exception costs the engine
            if (desc.Width != feature.outWidth || desc.Height != feature.outHeight ||
                !(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
                return skip("the output has another size than the feature's or allows no unordered access");
            continue;
        }
        if (source.resource == output)
            return skip("input/output texture aliasing is not supported");
        const char *why = nullptr;
        const bool readable = d4r::dx::gameInputTexture(g.device, *source.texture, &why);
        if (!readable && !source.spare)
            return skip(why);
        // An input larger than the render size is read from its origin (Unreal Engine pads its targets: 2295x961 in
        // 2296x964). A smaller one is a per-frame state (a resolution or menu change, issue #71): skip only this frame
        // and restart the history on the next, as the SR path does (#66), instead of ending the feature.
        if (source.spare && (!readable || desc.Width < p.renderWidth || desc.Height < p.renderHeight))
        {
            *source.texture = {};
            if (!std::exchange(feature.engineGuideLeftOut, true))
                logf("engine backend (D3D12 RR): feature %u: the %s texture (%llux%u, format %d) is left out: %s", feature.handle.Id,
                     source.plane, static_cast<unsigned long long>(desc.Width), desc.Height, int(desc.Format),
                     readable ? "smaller than the render size" : why);
            continue;
        }
        if (desc.Width < p.renderWidth || desc.Height < p.renderHeight)
            return engine_dx_skip_uncovered(feature, " RR", source.plane, 0, 0, p.renderWidth, p.renderHeight, desc,
                                            frame);
    }
    auto &s = game.settings;
    s.jitter[0] = p.jitterX;
    s.jitter[1] = p.jitterY;
    s.motionScale[0] = p.mvScaleX;
    s.motionScale[1] = p.mvScaleY;
    if (every)
        jittered_motion_offset(feature, p, feature.engineJitter, s.motionOffset);
    s.preExposure = p.preExposure;
    s.frameTimeMs = p.frameTime;
    s.reset = p.reset != 0 || !feature.engineDx || feature.engineHistoryLost;
    s.depthInverted = (feature.flags & 8) != 0;
    s.hardwareDepth = p.auxScalar[AuxHardwareDepth] != 0;
    s.roughnessPacked = packed;
    std::copy_n(p.auxMatrix[0], 16, s.worldToView);
    std::copy_n(p.auxMatrix[1], 16, s.viewToClip);
    std::call_once(g_engineDx.hooksOnce, [] {
        const char *why = "";
        g_engineDx.hooks = d4r_submit::install(g.device, &why);
        if (!g_engineDx.hooks)
            logf("D3D12 RR submission hooks: %s", why);
    });
    if (!g_engineDx.hooks)
        return refuse("RR requires submission hooks to retire resources");
    reap_engine_dx();
    if (frame < feature.engineRetryAt)
        return skip(nullptr);
    if (feature.engineDx &&
        (feature.engineDx->rrWidth != p.renderWidth || feature.engineDx->rrHeight != p.renderHeight))
    {
        logf("engine backend (D3D12 RR): feature %u render size %ux%u -> %ux%u at frame %u; the engine is rebuilt and "
             "its history restarts", feature.handle.Id, feature.engineDx->rrWidth, feature.engineDx->rrHeight,
             p.renderWidth, p.renderHeight, frame);
        release_engine_dx(feature);
        s.reset = true;
    }
    // Speed switched while the feature lives (OptiScaler's menu reinitialises features, but a game may keep its
    // handle): the engine is rebuilt on the other model and its history restarts
    if (feature.engineDx && feature.engineDx->denoiser && feature.engineDx->rrModel != model)
    {
        logf("engine backend (D3D12 RR): feature %u changes model at frame %u; the engine is rebuilt and its history "
             "restarts", feature.handle.Id, frame);
        release_engine_dx(feature);
        s.reset = true;
    }
#ifdef D4R_ENGINE_D3DHIP
    // a failed split leaves this frame's engine external: the next frame is created with the DXIL network instead
    if (feature.engineMHipFailed && feature.engineDx && feature.engineDx->hipRr)
    {
        release_engine_dx(feature);
        s.reset = true;
    }
#endif
    try
    {
#ifdef D4R_ENGINE_D3DHIP
        // d3dhip for preset F: the network's fourteen stages as the package's HIP code objects (hip/rr2_*.hsaco,
        // engine/d3d12/hip_net_rr.h) between the engine's front and back, which run in the game's list split around
        // them, as presets M and L do. D4R_DX_NET=dxil or D4R_RR_DX_NET=dxil keeps the DXIL network. An RDNA 3 model
        // (rr-f-gfx11) takes the code objects of its own folder: the RR_GFX11 stages translated to HIP
        // (kernels/rr/build_vkhip_f.sh's gfx11 route, every network stage). Presets D and E on RDNA 3 likewise, from
        // rr-d-gfx11 / rr-e-gfx11's hip/ (engine/rr/hip/build.sh: the Vulkan vkhip route's RDNA3 stages enc1 - dec0).
        const bool presetF = model->preset() == 6;
        if (!feature.engineDx && (presetF || model->gfx11()) && !feature.engineMHipFailed && env_string("D4R_DX_NET") != "dxil" &&
            env_string("D4R_RR_DX_NET") != "dxil")
        {
            // the fast model (Speed = fast) takes only its own folder's code objects: the exact ones' weights differ
            const std::string directory =
                model == g_engineDx.rrModel[3].get() ? native_engine_rr_fast_directory()
                : presetF ? (model->gfx11() ? engine_model_directory("D4R_ENGINE_MODEL_RR_F_GFX11_DIR", L"\\engine\\rr-f-gfx11")
                                          : engine_model_directory("D4R_ENGINE_MODEL_RR_F_DIR", L"\\engine\\rr-f"))
                : model->preset() == 4 ? engine_model_directory("D4R_ENGINE_MODEL_RR_D_GFX11_DIR", L"\\engine\\rr-d-gfx11")
                                       : engine_model_directory("D4R_ENGINE_MODEL_RR_E_GFX11_DIR", L"\\engine\\rr-e-gfx11");
            if (GetFileAttributesA((directory + (presetF ? "/hip/rr2_dec0_0.hsaco" : "/hip/dec0.hsaco")).c_str()) != INVALID_FILE_ATTRIBUTES &&
                engine_dx_split_ready() && (feature.splitFence != nullptr || create_native_split(feature)) &&
                load_hip_net() && g_hipApi.rrCreate != nullptr)
            {
                try
                {
                    auto state = std::make_unique<EngineDxFeature>();
                    state->denoiser = std::make_unique<d4r::dx::GameDenoiser>(*model, feature.outWidth, feature.outHeight,
                                                                              p.renderWidth, p.renderHeight, true);
                    char error[256] = {};
                    state->hipRr = g_hipApi.rrCreate(g.device, directory.c_str(), presetF ? 1 : 0, p.renderWidth, p.renderHeight,
                                                     feature.outWidth, feature.outHeight, state->denoiser->arena(),
                                                     state->denoiser->arenaBytes(), error, sizeof(error));
                    if (state->hipRr == nullptr)
                        throw std::runtime_error(error[0] != '\0' ? error : "the HIP network could not be created");
                    engine_dx_hip_fence(*state);
                    state->denoiser->setExternalNetwork(
                        static_cast<const d4r::dx::ExternalNetworkRr *>(g_hipApi.rrExternal(state->hipRr)));
                    state->rrModel = model;
                    state->rrWidth = p.renderWidth;
                    state->rrHeight = p.renderHeight;
                    feature.engineDx = std::move(state);
                    logf("engine backend (D3D12 RR %c): feature %u runs in the game's command list (%ux%u -> %ux%u) with "
                         "its network on the model's HIP layers (d3dhip)", char('D' + feature.preset - 4),
                         feature.handle.Id, p.renderWidth, p.renderHeight, feature.outWidth, feature.outHeight);
                }
                catch (const std::exception &error)
                {
                    logf("engine backend (D3D12 RR %c, d3dhip): %s; using the DXIL network", char('D' + feature.preset - 4), error.what());
                }
            }
        }
#endif
        if (!feature.engineDx)
        {
            auto state = std::make_unique<EngineDxFeature>();
            state->denoiser = std::make_unique<d4r::dx::GameDenoiser>(*model, feature.outWidth, feature.outHeight,
                                                                      p.renderWidth, p.renderHeight);
            state->rrModel = model;
            state->rrWidth = p.renderWidth;
            state->rrHeight = p.renderHeight;
            feature.engineDx = std::move(state);
        }
        auto &state = *feature.engineDx;
#ifdef D4R_ENGINE_D3DHIP
        const bool hip = state.hipRr != nullptr;
#else
        const bool hip = false;
#endif
        int timing = -1;
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            // A second evaluation before the first list executed: only the hooks may resolve that recording. Skip this
            // frame and restart the history on the next one.
            if (state.pending)
            {
                feature.engineHistoryLost = true;
                feature.engineFrameSkipped = true;
                return false;
            }
            const char *name = feature.preset == 6 ? "RR_F" : (feature.preset == 4 ? "RR_D" : "RR_E");
            const bool fast = model == g_engineDx.rrModel[3].get();
            timing = hip ? engine_dx_timing(state, frame, name, fast, kEngineDxStagesRRHip, stage_count(kEngineDxStagesRRHip),
                                            p.renderWidth, p.renderHeight, feature.outWidth, feature.outHeight)
                         : engine_dx_timing(state, frame, name, fast, kEngineDxStagesRR, stage_count(kEngineDxStagesRR),
                                            p.renderWidth, p.renderHeight, feature.outWidth, feature.outHeight);
            EngineDxMarks marks{&state, timing, 0};
            engine_dx_mark(state, timing, list, 0);
            if (hip)
            {
                state.denoiser->record(list, game);
                engine_dx_mark(state, timing, list, 1);
            }
            else
            {
                state.denoiser->record(list, game, marks.profiler(1));
                engine_dx_end_timing(state, timing, list);
                state.pending = true;
            }
        }
#ifdef D4R_ENGINE_D3DHIP
        if (hip)
        {
            // the split's mutex is taken here without state.mutex: the between-parts hook takes them the other way
            ID3D12GraphicsCommandList *back = nullptr;
            const bool split = native_split_frame(feature, list, frame, engine_dx_hip_network, &state, &back);
            std::lock_guard<std::mutex> lock(state.mutex);
            if (split)
                engine_dx_hip_split_ok(feature, frame, " RR F");
            else
            {
                // no second part: complete the frame in the game's list (the network's results are an earlier
                // frame's); repeated misses have the next frame's engine run the DXIL network instead
                if (engine_dx_hip_split_missed(feature, frame, " RR F"))
                    feature.engineMHipFailed = true;
                back = list;
            }
            engine_dx_mark(state, timing, back, 2);
            state.denoiser->recordBack(back);
            engine_dx_end_timing(state, timing, back);
            state.pending = true;
        }
#endif
        d4r_submit::track(list, {&state, engine_dx_submitted, engine_dx_discarded});
    }
    catch (const std::exception &e)
    {
        if (feature.engineDx)
        {
            // the game's list may refer to the engine's resources already: they live until it has run
            EngineDxFeature &state = *feature.engineDx;
            bool track = false;
            {
                std::lock_guard<std::mutex> lock(state.mutex);
                if (!state.pending)
                    state.pending = state.cutShort = track = true;
            }
            if (track)
                d4r_submit::track(list, {&state, engine_dx_submitted, engine_dx_discarded});
            release_engine_dx(feature);
        }
        return g.device->GetDeviceRemovedReason() != S_OK ? refuse(e.what()) : skip(e.what(), true);
    }
    feature.engineSkips = 0;
    if (feature.engineHistoryLost && feature.engineSkipRuns <= 8)
        logf("engine backend (D3D12 RR): feature %u records again at frame %u (history restarted, render %ux%u)",
             feature.handle.Id, frame, p.renderWidth, p.renderHeight);
    feature.engineHistoryLost = false;
    feature.engineJitter[0] = p.jitterX;
    feature.engineJitter[1] = p.jitterY;
    if (frame <= 3)
        logf("engine frame %u recorded on D3D12, RR preset %c", frame, char('D' + feature.preset - 4));
    return true;
}

static bool engine_evaluate_d3d12(Feature& feature, ID3D12GraphicsCommandList* list, ID3D12Resource* color,
                                  ID3D12Resource* depth, ID3D12Resource* motion, ID3D12Resource* output,
                                  ID3D12Resource* exposure, const FrameParams& p, uint32_t frame)
{
    auto refuse = [&](const char* reason) {
        feature.engineRefused = true;
        if (feature.nativeD3d12)
            logf("engine backend (D3D12): %s; native feature %u rejected at frame %u", reason, feature.handle.Id, frame);
        else
            logf("engine backend (D3D12): %s; feature %u uses the CUDA backend from frame %u", reason, feature.handle.Id, frame);
        if (feature.engineDx != nullptr && !feature.nativeD3d12)
            logf("engine backend (D3D12): the temporal history restarts in the CUDA backend");
        release_engine_dx(feature);
        return false;
    };
    if (!feature.rayReconstruction && (feature.preset == 13 || feature.preset == 12))
        return engine_evaluate_d3d12_m(feature, list, color, depth, motion, output, p, frame);
    if (feature.rayReconstruction || feature.preset != 11)
        return refuse("the native D3D12 engine runs presets K, L and M Super Resolution only");
    // Without the HDR flag NGX runs its LDR input and output kernels: a model directory of its own.
    const bool ldr = (feature.flags & 0x1) == 0;
    if (ldr)
        std::call_once(g_engineDx.ldrOnce, [] { load_engine_dx_model(g_engineDx.modelLdr, "D4R_ENGINE_MODEL_LDR_DIR", L"\\engine\\k-ldr"); });
    else
        std::call_once(g_engineDx.once, [] { load_engine_dx_model(g_engineDx.model, "D4R_ENGINE_MODEL_DIR", L"\\engine\\k"); });
    d4r::dx::Model* const model = ldr ? g_engineDx.modelLdr.get() : g_engineDx.model.get();
    if (model == nullptr)
        return refuse(ldr ? "no D3D12 LDR model (engine\\k-ldr) for a game without the HDR flag" : "no D3D12 model (engine\\k)");
    const bool displayMotion = (feature.flags & 0x2) == 0;
    const bool autoExposure = (feature.flags & 0x40) != 0;
    const bool gameExposure = !ldr && !autoExposure;
    if (const char* reason = engine_k_refusal(*model, p, ldr, displayMotion, autoExposure, (feature.flags & 0x8) != 0, model->strict()))
        return refuse(reason);
    if (output == color || output == motion || output == depth)
        return refuse("input/output texture aliasing is not supported");
    std::call_once(g_engineDx.hooksOnce, [] {
        const char* failure = "";
        g_engineDx.hooks = d4r_submit::install(g.device, &failure);
        if (g_engineDx.hooks)
            logf("engine backend (D3D12): submission hooks installed");
        else
            logf("engine backend (D3D12): submission hooks unavailable (%s): frames retire by count", failure);
    });
    reap_engine_dx();

    d4r::dx::GameFrame game;
    const auto inputState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_INPUT_STATE", 0x40));
    const auto depthState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_DEPTH_STATE", 0x40));
    const auto outputState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_OUTPUT_STATE", 0x8));
    struct Source
    {
        ID3D12Resource* resource;
        d4r::dx::GameTexture* texture;
        uint32_t x, y, width, height;
        D3D12_RESOURCE_STATES state;
        const char* plane;
    };
    const Source sources[5] = {
        {color, &game.color, p.colorBaseX, p.colorBaseY, p.renderWidth, p.renderHeight, inputState, "color"},
        {depth, &game.depth, p.depthBaseX, p.depthBaseY, p.renderWidth, p.renderHeight, depthState, "depth"},
        {motion, &game.motion, p.mvBaseX, p.mvBaseY, displayMotion ? feature.outWidth : p.renderWidth,
         displayMotion ? feature.outHeight : p.renderHeight, inputState, "motion"},
        {output, &game.output, p.outputBaseX, p.outputBaseY, feature.outWidth, feature.outHeight, outputState, "output"},
        {exposure, &game.exposure, 0, 0, 1, 1, inputState, "exposure"},
    };
    for (size_t index = 0; index < (gameExposure && exposure != nullptr ? 5u : 4u); ++index) // sources[4] (exposure): the game's own only
    {
        const Source& source = sources[index];
        if (source.resource == nullptr)
            return refuse("a texture is missing");
        *source.texture = {source.resource, source.state, DXGI_FORMAT_UNKNOWN, source.x, source.y};
        const char* reason = nullptr;
        const bool usable = source.texture == &game.output
            ? d4r::dx::gameOutputTexture(g.device, *source.texture, *model, &reason)
            : d4r::dx::gameInputTexture(g.device, *source.texture, &reason);
        if (!usable)
            return refuse(reason);
        D3D12_RESOURCE_DESC desc;
        source.resource->GetDesc(&desc);
        if (uint64_t(source.x) + source.width > desc.Width || uint64_t(source.y) + source.height > desc.Height)
            return engine_dx_skip_uncovered(feature, "", source.plane, source.x, source.y, source.width, source.height,
                                            desc, frame);
    }
#ifdef D4R_ENGINE_D3DHIP
    // a failed split leaves this frame's engine external: the next frame is created with the DXIL network instead
    if (feature.engineKHipFailed && feature.engineDx != nullptr && feature.engineDx->hip)
        release_engine_dx(feature);
#endif
    game.settings = engine_k_settings(feature, p, ldr, displayMotion, autoExposure,
                                      feature.engineDx == nullptr || feature.engineHistoryLost);
    if (model->strict())
    {
        // NGX's numbers to the last bit. The motion's scale is a quotient, by render * (1 / output), or with display-resolution
        // vectors by output * (1 / output) (0.99999994 at 933)
        const float toRender = float(displayMotion ? feature.outWidth : p.renderWidth) * (1.0f / float(feature.outWidth));
        const float toRenderY = float(displayMotion ? feature.outHeight : p.renderHeight) * (1.0f / float(feature.outHeight));
        game.settings.motionScale[0] = p.mvScaleX / toRender;
        game.settings.motionScale[1] = p.mvScaleY / toRenderY;
        jittered_motion_offset(feature, p, feature.engineJitter, game.settings.motionOffset);
        game.settings.quality = feature.quality;
        game.settings.unitExposure = gameExposure && exposure == nullptr;
        game.settings.roundHistory = round_history();
    }
    try
    {
#ifdef D4R_ENGINE_D3DHIP
        // D4R_D3DACO_K: the same HIP layers, but as D3D12 compute pipelines recorded into the game's own list (engine/d3d12/
        // aco_net_d3d12.h): no HIP runtime, no second queue, no hand-off and no command-list split. Supports RDNA 3 (gfx11)
        // and RDNA 4 (gfx12, with native flat scratch). Default 0 (off) until verified with packaged hipnet.bin; 2: on in the
        // fast set when the package has the HIP layers and AMD's D3D12 and Vulkan drivers take them; 1 even in the accuracy
        // set. A package or driver it cannot use falls through to d3dhip and then the DXIL network.
        const unsigned d3dacoK = env_uint("D4R_D3DACO_K", 0);
        const AmdGeneration gen = amd_render_generation(g.device);
        if (feature.engineDx == nullptr && !feature.engineKAcoFailed && model->externalHead() && d3dacoK != 0 &&
            (d3dacoK == 1 || env_uint("D4R_PREFER_ACCURACY", 0) == 0) &&
            (gen == AmdGeneration::Rdna3 || gen == AmdGeneration::Rdna4))
        {
            const std::string directory = ldr ? engine_model_directory("D4R_ENGINE_MODEL_LDR_DIR", L"\\engine\\k-ldr")
                                              : engine_model_directory("D4R_ENGINE_MODEL_DIR", L"\\engine\\k");
            if (GetFileAttributesA((directory + "/hipnet.bin").c_str()) == INVALID_FILE_ATTRIBUTES)
            {
                logf("engine backend (D3D12, d3daco): %s has no HIP layers (hipnet.bin)", directory.c_str());
                feature.engineKAcoFailed = true;
            }
            else
            {
                try
                {
                    auto state = std::make_unique<EngineDxFeature>();
                    state->aco = std::make_unique<d4r::dx::AcoNetworkDx>(
                        g.device, directory, feature.outWidth, feature.outHeight,
                        d4r::dx::GameUpscaler::networkTokenBytes(feature.outWidth, feature.outHeight),
                        d4r::dx::GameUpscaler::networkHeadBytes(feature.outWidth, feature.outHeight),
                        [](const char* text) { logf("engine backend (D3D12, d3daco): %s", text); });
                    state->hipTokens = state->aco->tokens();
                    state->hipHead = state->aco->head();
                    const d4r::dx::ExternalNetworkDx external{state->hipTokens.Get(), state->hipHead.Get()};
                    state->upscaler = std::make_unique<d4r::dx::GameUpscaler>(*model, feature.outWidth, feature.outHeight,
                                                                              feature.outWidth, feature.outHeight, &external);
                    feature.engineDx = std::move(state);
                    logf("engine backend (D3D12): feature %u runs preset K in the game's command list (%ux%u -> %ux%u%s) "
                         "with its network on the model's HIP layers as D3D12 pipelines (d3daco)",
                         feature.handle.Id, p.renderWidth, p.renderHeight, feature.outWidth, feature.outHeight,
                         ldr ? ", LDR" : "");
                }
                catch (const std::exception& error)
                {
                    logf("engine backend (D3D12, d3daco): %s; trying the other networks", error.what());
                    feature.engineKAcoFailed = true;
                }
            }
        }
        // D4R_D3DHIP_K=1: the network on the model's native HIP layers (compile_k.py --hip; engine\k\hipnet.bin and
        // hip\), between the engine's front and back in the game's split list. 0 never, 1 on any GPU. Default (2): only where
        // the package's DXIL network is slower or wrong, in the fast set ([Kernels] PreferAccuracy = false) and when the
        // package has the HIP layers.
        // RDNA3 runs the DXIL network: RX 7700 XT, 32.0.32031, harness, 1706x960 -> 1440p, interleaved: 1.67 against 2.14 ms
        // in SDR, 1.77 against 2.22 in HDR (docs/windows-k-d3dhip.md). A package from before 2026-12-22 (no
        // d3d12_k_relu.bin) gives a wrong picture on it there, so that one takes the HIP layers.
        // On RDNA4 with D4RCBV09 (transposed + phase-split WMMA DXIL + compactHead + K_OUT_2X1), native DXIL beats
        // both d3dhip and d3daco by 7-16% at equal GPU clock while saving 50-185 MiB VRAM and avoiding command-list
        // splits. Only auto-select d3dhip on RDNA4 for older non-compact-head models (or if forced via D4R_D3DHIP_K=1).
        const unsigned d3dhipK = env_uint("D4R_D3DHIP_K", 2);
        const bool rdna3Hip = amd_render_generation(g.device) == AmdGeneration::Rdna3 && !model->portableRelu();
        if (rdna3Hip && feature.engineDx == nullptr)
            logf("engine backend (D3D12): this K package was built before 2026-12-22 and its DXIL network is wrong on RDNA 3: "
                 "rebuild the engine models (install.cmd)");
        const bool rdna4AutoHip = rdna4_installed() && (!model->compactHead() || !model->dxilNetwork());
        if (feature.engineDx == nullptr && !feature.engineKHipFailed && model->externalHead() &&
            (d3dhipK == 1 || (d3dhipK == 2 && env_uint("D4R_PREFER_ACCURACY", 0) == 0 && (rdna4AutoHip || rdna3Hip))))
        {
            const std::string directory = ldr ? engine_model_directory("D4R_ENGINE_MODEL_LDR_DIR", L"\\engine\\k-ldr")
                                              : engine_model_directory("D4R_ENGINE_MODEL_DIR", L"\\engine\\k");
            if (GetFileAttributesA((directory + "/hipnet.bin").c_str()) == INVALID_FILE_ATTRIBUTES)
                logf("engine backend (D3D12, d3dhip): %s has no HIP layers (hipnet.bin); preset K keeps the DXIL network",
                     directory.c_str());
            else if (engine_dx_split_ready() && (feature.splitFence != nullptr || create_native_split(feature)) &&
                     load_hip_net())
            {
                try
                {
                    auto state = std::make_unique<EngineDxFeature>();
                    char error[256] = {};
                    state->hip = g_hipApi.create(g.device, directory.c_str(), feature.outWidth, feature.outHeight,
                                                 d4r::dx::GameUpscaler::networkTokenBytes(feature.outWidth, feature.outHeight),
                                                 d4r::dx::GameUpscaler::networkHeadBytes(feature.outWidth, feature.outHeight),
                                                 error, sizeof(error));
                    if (state->hip == nullptr)
                        throw std::runtime_error(error[0] != '\0' ? error : "the HIP network could not be created");
                    engine_dx_hip_fence(*state);
                    state->hipTokens = g_hipApi.tokens(state->hip);
                    state->hipHead = g_hipApi.head(state->hip);
                    const d4r::dx::ExternalNetworkDx external{state->hipTokens.Get(), state->hipHead.Get()};
                    state->upscaler = std::make_unique<d4r::dx::GameUpscaler>(*model, feature.outWidth, feature.outHeight,
                                                                              feature.outWidth, feature.outHeight, &external);
                    feature.engineDx = std::move(state);
                    logf("engine backend (D3D12): feature %u runs preset K in the game's command list (%ux%u -> %ux%u%s) "
                         "with its network on the model's HIP layers (d3dhip)",
                         feature.handle.Id, p.renderWidth, p.renderHeight, feature.outWidth, feature.outHeight,
                         ldr ? ", LDR" : "");
                }
                catch (const std::exception& error)
                {
                    logf("engine backend (D3D12, d3dhip): %s; preset K keeps the DXIL network", error.what());
                    feature.engineKHipFailed = true;
                }
            }
        }
#endif
        if (feature.engineDx == nullptr)
        {
            auto state = std::make_unique<EngineDxFeature>();
            state->upscaler = std::make_unique<d4r::dx::GameUpscaler>(*model, feature.outWidth, feature.outHeight,
                                                                      feature.outWidth, feature.outHeight);
            feature.engineDx = std::move(state);
            logf("engine backend (D3D12): feature %u runs preset K in the game's command list (%ux%u -> %ux%u%s)",
                 feature.handle.Id, p.renderWidth, p.renderHeight, feature.outWidth, feature.outHeight, ldr ? ", LDR" : "");
        }
    }
    catch (const std::exception& error)
    {
        logf("engine backend (D3D12): %s", error.what());
        return refuse("the engine could not be created");
    }
    EngineDxFeature& state = *feature.engineDx;
    engine_dx_settle(state); // the previous frame, when no hook reported it
    try
    {
        int timing = -1;
        EngineDxMarks marks{&state, -1, 0};
        auto startTiming = [&](const char* const* stages, uint32_t count) {
            timing = engine_dx_timing(state, frame, "K", model->isFast(), stages, count, p.renderWidth, p.renderHeight,
                                      feature.outWidth, feature.outHeight);
            marks.slot = timing;
            engine_dx_mark(state, timing, list, 0);
        };
        // the end timestamp goes into the list that records the frame's last work (the split's second part, if any)
        auto endTiming = [&](ID3D12GraphicsCommandList* recorded) { engine_dx_end_timing(state, timing, recorded); };
#ifdef D4R_ENGINE_D3DHIP
        if (state.aco != nullptr)
        {
            // d3daco: front, network and back in this one list, nothing to hand off
            std::lock_guard<std::mutex> lock(state.mutex);
            startTiming(kEngineDxStagesKHip, stage_count(kEngineDxStagesKHip));
            state.upscaler->recordFront(list, game, marks.profiler(1));
            state.aco->record(list);
            state.upscaler->recordBack(list, marks.profiler(5));
            endTiming(list);
            state.pending = true;
        }
        else if (state.hip != nullptr)
        {
            {
                std::lock_guard<std::mutex> lock(state.mutex);
                startTiming(kEngineDxStagesKHip, stage_count(kEngineDxStagesKHip));
                state.upscaler->recordFront(list, game, marks.profiler(1));
            }
            // the split's mutex is taken here without state.mutex: the between-parts hook takes them the other way
            ID3D12GraphicsCommandList* back = nullptr;
            const bool split = native_split_frame(feature, list, frame, engine_dx_hip_network, &state, &back);
            std::lock_guard<std::mutex> lock(state.mutex);
            if (split)
            {
                engine_dx_hip_split_ok(feature, frame, "");
                state.upscaler->recordBack(back, marks.profiler(5));
                endTiming(back);
            }
            else
            {
                // no second part: complete the frame in the game's list (the head is the previous frame's); repeated
                // misses have the next frame's engine run the DXIL network instead
                if (engine_dx_hip_split_missed(feature, frame, ""))
                    feature.engineKHipFailed = true;
                state.upscaler->recordBack(list, marks.profiler(5));
                endTiming(list);
            }
            state.pending = true;
        }
        else
#endif
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            startTiming(kEngineDxStagesK, stage_count(kEngineDxStagesK));
            state.upscaler->record(list, game, marks.profiler(1));
            endTiming(list);
            state.pending = true;
        }
    }
    catch (const std::exception& error)
    {
        logf("engine backend (D3D12): %s", error.what());
        return refuse("the frame could not be recorded");
    }
    if (g_engineDx.hooks)
        d4r_submit::track(list, {&state, engine_dx_submitted, engine_dx_discarded});
    feature.engineJitter[0] = p.jitterX;
    feature.engineJitter[1] = p.jitterY;
    if (feature.engineHistoryLost)
        logf("engine backend (D3D12): feature %u records again at frame %u (history restarted)", feature.handle.Id, frame);
    feature.engineHistoryLost = false;
    if (frame <= 3 || frame % 600 == 0)
        logf("engine frame %u recorded on D3D12 (jitter %.6f,%.6f, reset %d, mvScale %.3f,%.3f, render %ux%u, "
             "exposure %s, preExposure %.6g, exposureScale %.6g)", frame,
             p.jitterX, p.jitterY, game.settings.reset, p.mvScaleX, p.mvScaleY, p.renderWidth, p.renderHeight,
             ldr ? "none (LDR)" : (gameExposure ? "game texture" : "automatic"), p.preExposure, p.exposureScale);
    return true;
}

// Records the whole evaluation of `frame` into `list`. False: nothing usable was recorded and the
// CUDA backend takes this feature over.

bool engine_evaluate(Feature& feature, ID3D12GraphicsCommandList* list, ID3D12Resource* color,
                            ID3D12Resource* depth, ID3D12Resource* motion, ID3D12Resource* output,
                            ID3D12Resource* exposure, void* parameters, const FrameParams& p, uint32_t frame)
{
    if (feature.engineRefused)
        return false;
    auto refuse = [&](const char* reason) {
        feature.engineRefused = true;
        logf("engine backend: %s; feature %u uses the CUDA backend from frame %u", reason, feature.handle.Id, frame);
        if (feature.engine != nullptr)
            logf("engine backend: the temporal history restarts in the CUDA backend");
        return false;
    };
    // Windows without vkd3d-proton: the native D3D12 engine (preset K)
    if (feature.nativeD3d12 && feature.rayReconstruction)
        return engine_evaluate_d3d12_rr(feature, list, color, depth, motion, output, parameters, p, frame);
    if (feature.nativeD3d12)
        return engine_evaluate_d3d12(feature, list, color, depth, motion, output, exposure, p, frame);
    std::call_once(g_engine.vulkanOnce, init_engine_vulkan);
    if (feature.rayReconstruction)
        return engine_evaluate_rr(feature, list, color, depth, motion, output, parameters, p, frame);
    if (feature.preset == 13 || feature.preset == 12)
        return engine_evaluate_m(feature, list, color, depth, motion, output, p, frame);
    if (feature.preset == 5 || feature.preset == 6)
        return engine_evaluate_e(feature, list, color, depth, motion, output, exposure, p, frame);
    if (feature.preset == 11 && engine_k_refused())
        return refuse("[Engine] Enabled = auto keeps K on the native kernels on RDNA3 (faster than the Vulkan network)");
    // Without the HDR flag NGX runs its LDR input and output kernels: a model directory of its own.
    const bool ldr = (feature.flags & 0x1) == 0;
    if (ldr)
        std::call_once(g_engine.ldrOnce, init_engine_backend_ldr);
    else
        std::call_once(g_engine.once, init_engine_backend);
    d4r::Model* const model = ldr ? g_engine.modelLdr.get() : g_engine.model.get();
    if (model == nullptr)
        return refuse(ldr ? "no LDR model (engine\\k-ldr) for a game without the HDR flag" : "not available");
    // NVSDK_NGX_DLSS_Feature_Flags: IsHDR 1, MVLowRes 2, MVJittered 4, DepthInverted 8.
    if (feature.preset != 11)
        return refuse("only presets E, F, K, L and M are implemented");
    // MVLowRes (0x2) clear: vectors are at output resolution (engine revision D4RO0003).
    const bool displayMotion = (feature.flags & 0x2) == 0;
    const bool autoExposure = (feature.flags & 0x40) != 0;
    const bool gameExposure = !ldr && !autoExposure;
    if (const char* reason = engine_k_refusal(*model, p, ldr, displayMotion, autoExposure, (feature.flags & 0x8) != 0))
        return refuse(reason);
    if (output == color || output == motion || output == depth)
        return refuse("input/output texture aliasing is not supported");

    d4r::GameFrame game;
    game.profile = engine_stage_profile(frame, "K");
    using Source = EngineFrameSource;
    const auto inputState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_INPUT_STATE", 0x40));
    const auto depthState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_DEPTH_STATE", 0x40));
    const auto outputState = static_cast<D3D12_RESOURCE_STATES>(env_uint("D4R_SHIM_OUTPUT_STATE", 0x8));
    Source sources[5] = {
        {color, &game.color, p.colorBaseX, p.colorBaseY, p.renderWidth, p.renderHeight, inputState,
         D3D12_RESOURCE_STATE_COPY_SOURCE},
        {depth, &game.depth, p.depthBaseX, p.depthBaseY, p.renderWidth, p.renderHeight, depthState,
         D3D12_RESOURCE_STATE_COPY_SOURCE},
        {motion, &game.motion, p.mvBaseX, p.mvBaseY, displayMotion ? feature.outWidth : p.renderWidth,
         displayMotion ? feature.outHeight : p.renderHeight, inputState, D3D12_RESOURCE_STATE_COPY_SOURCE},
        {output, &game.output, p.outputBaseX, p.outputBaseY, feature.outWidth, feature.outHeight, outputState,
         D3D12_RESOURCE_STATE_COPY_DEST},
        {exposure, &game.exposure, 0, 0, 1, 1, inputState, D3D12_RESOURCE_STATE_COPY_SOURCE},
    };
    const size_t sourceCount = gameExposure ? 5 : 4;
    for (size_t index = 0; index < sourceCount; ++index)
    {
        Source& source = sources[index];
        UINT64 handle = 0, offset = 0;
        D3D12_RESOURCE_DESC desc;
        source.resource->GetDesc(&desc);
        if (FAILED(g_vk.interop->GetVulkanResourceInfo1(source.resource, &handle, &offset, &source.image->format)) ||
            handle == 0 || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1 ||
            source.x + source.width > desc.Width || source.y + source.height > desc.Height)
            return refuse("a texture is not a single-sample 2D image covering its rectangle");
        source.image->image = reinterpret_cast<VkImage>(handle);
        source.image->x = source.x;
        source.image->y = source.y;
        const bool isOutput = source.image == &game.output;
        prepare_engine_view(feature, list, frame, source.resource, desc, *source.image, isOutput,
                            (source.x == 0 && source.y == 0) || model->hasDirectOrigins(), source.copyState);
        g_vk.interop->GetVulkanImageLayout(source.resource, source.copyState, &source.image->layout);
    }
    if (gameExposure && (game.exposure.view == VK_NULL_HANDLE || (game.exposure.format != VK_FORMAT_R32G32_SFLOAT &&
                                                                  game.exposure.format != VK_FORMAT_R16G16_SFLOAT &&
                                                                  game.exposure.format != VK_FORMAT_R32_SFLOAT &&
                                                                  game.exposure.format != VK_FORMAT_R16_SFLOAT &&
                                                                  game.exposure.format != VK_FORMAT_R32G32_SFLOAT &&
                                                                  game.exposure.format != VK_FORMAT_R16G16_SFLOAT &&
                                                                  game.exposure.format != VK_FORMAT_R32G32B32A32_SFLOAT &&
                                                                  game.exposure.format != VK_FORMAT_R16G16B16A16_SFLOAT &&
                                                                  game.exposure.format != VK_FORMAT_R8G8B8A8_UNORM)))
        return refuse("the exposure texture must be a float or unorm texture the engine samples directly");
    if (game.depth.format == VK_FORMAT_D32_SFLOAT || game.depth.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
        game.depth.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    if (!d4r::gameColorFormat(game.color.format) || !d4r::gameMotionFormat(game.motion.format) ||
        !d4r::gameDepthFormat(game.depth.format, game.depth.aspect) || !d4r::gameOutputFormat(game.output.format))
    {
        logf("engine backend: Vulkan formats colour %d, depth %d, motion %d, output %d", game.color.format,
             game.depth.format, game.motion.format, game.output.format);
        return refuse("a texture format is not implemented");
    }
    if (frame <= 2)
        logf("engine direct textures: color %d, motion %d, depth %d, output %d (format %d, final store for it %d)",
             game.color.view != VK_NULL_HANDLE, game.motion.view != VK_NULL_HANDLE,
             game.depth.view != VK_NULL_HANDLE, game.output.view != VK_NULL_HANDLE,
             game.output.format, model->hasDirectOutput(game.output.format));
    game.settings = engine_k_settings(feature, p, ldr, displayMotion, autoExposure, feature.engine == nullptr);
    // The CUDA backend converts other colour and motion formats to binary16 (toward zero) before NGX reads them.
    // Only the accuracy stages repeat that, to stay byte-identical to it, and these formats do not need it (exact in
    // binary16). The default reads the game's texels as they are, as NVIDIA's kernels do (f32), which is also faster.
    const bool halfInputs = model->hasAccuracyStages();
    game.settings.canonicalColor = halfInputs && game.color.format != VK_FORMAT_R16G16B16A16_SFLOAT &&
                                   game.color.format != VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    game.settings.canonicalMotion = halfInputs && game.motion.format != VK_FORMAT_R16G16_SFLOAT &&
                                    game.motion.format != VK_FORMAT_R16G16B16A16_SFLOAT;
    try
    {
        if (feature.engine == nullptr)
        {
            const size_t tokenBytes = static_cast<size_t>(d4r::Engine::networkTokenBytes(feature.outWidth, feature.outHeight));
            const size_t headBytes = static_cast<size_t>(d4r::Engine::networkHeadBytes(feature.outWidth, feature.outHeight));
            const std::string& directory = ldr ? g_engine.directoryLdr : g_engine.directory;
            feature.engineHeadValues = model->headValues();
            const bool vkhip = engine_k_wants_vkhip(*model) &&
                               create_engine_vkhip(feature, directory, tokenBytes, headBytes);
            if (!vkhip && !g.engineOnly && engine_k_native_rdna3())
                return refuse("vkhip is unavailable, and [Engine] Enabled = auto keeps K on the native kernels on "
                              "RDNA3 (faster than the Vulkan network)");
            const bool hip = !vkhip &&
                create_engine_network(feature, directory, "K", true,
                                      feature.outWidth, feature.outHeight, tokenBytes, headBytes);
            const d4r::ExternalNetwork external = vkhip ?
                d4r::ExternalNetwork{feature.engineVkHip->tokens(), feature.engineVkHip->head(), feature.engineVkHip->headValues(),
                                     feature.engineVkHip->featureMemory(), feature.engineVkHip->featureAt()} :
                d4r::ExternalNetwork{feature.engineTokens.buffer, feature.engineHead.buffer};
            feature.engine = std::make_unique<d4r::GameUpscaler>(*model, g_vk.physical, g_vk.device,
                                                                 feature.outWidth, feature.outHeight,
                                                                 feature.outWidth, feature.outHeight,
                                                                 (hip || vkhip) ? &external : nullptr);
            if (const std::string dump = env_string("D4R_ENGINE_HISTORY_DUMP_DIR"); !dump.empty())
                feature.engine->enableHistoryDump(dump, env_uint("D4R_VKHIP_DUMP_FRAMES", 4));
            logf("engine backend: feature %u runs preset K in the game's command list (%ux%u -> %ux%u), network on %s",
                 feature.handle.Id, p.renderWidth, p.renderHeight, feature.outWidth, feature.outHeight,
                 vkhip ? "experimental vkhip (one Vulkan command list)" :
                 hip ? "the native HIP layers (list split around it)" : "Vulkan");
        }
    }
    catch (const std::exception& error)
    {
        logf("engine backend: %s", error.what());
        release_engine_network(feature);
        return refuse("the engine could not be created");
    }
    if (feature.engineNet != nullptr)
    {
        // The native HIP network: the game's list is split around it. Its native completion callback releases
        // the second part, which records the final store (or the conversion blit for incompatible outputs).
        auto recordPart = [&](bool front) -> const char* {
            VkCommandBuffer command = VK_NULL_HANDLE;
            if (FAILED(g_vk.interop->BeginVkCommandBufferInterop(list, &command)))
                return "BeginVkCommandBufferInterop failed";
            const char* failure = nullptr;
            try
            {
                if (front)
                {
                    feature.engine->recordFront(command, game);
                    // The HIP network's stream waits for this frame's number (record_engine_input_ready): the
                    // fill is part of the first half, so the network starts the moment the front's GPU work ends.
                    if (feature.engineGpuWait.load())
                        record_engine_input_ready(feature, command, frame);
                }
                else
                    feature.engine->recordBack(command, game);
            }
            catch (const std::exception& error)
            {
                logf("engine backend (K): %s", error.what());
                failure = "the frame could not be recorded";
            }
            if (FAILED(g_vk.interop->EndVkCommandBufferInterop(list)) && failure == nullptr)
                failure = "EndVkCommandBufferInterop failed";
            return failure;
        };
        auto abandon = [&](const char* reason) {
            feature.engineRefused = true;
            logf("engine backend (K): %s; feature %u uses the CUDA backend after frame %u", reason, feature.handle.Id, frame);
            return true;
        };
        return record_engine_network_frame(feature, list, sources, frame, "K", game.settings.reset,
                                           game.settings.motionScale[0], game.settings.motionScale[1], p.jitterX,
                                           p.jitterY, recordPart, refuse, abandon);
    }
    if (FAILED(g_vk.lifetime->RetainExternalResources(list, feature.resources)))
        return refuse("the command list cannot retain the engine's resources");
    // D4R_PROFILE: the Vulkan network's GPU time on the game's queue (timestamps around the whole recording)
    const bool profile = profile_enabled() && env_uint("D4R_PROFILE_GPU_TIMESTAMPS", 1) != 0 &&
        profile_timestamps_ready(feature);
    if (profile)
    {
        FrameTiming measured;
        read_profile_timestamps(feature, frame, measured);
        const auto now = ProfileClock::now();
        const double interval = feature.engineRProfileAt.time_since_epoch().count() ?
            profile_ms(feature.engineRProfileAt, now) : 0.0;
        feature.engineRProfileAt = now;
        if (profile_log_frame(frame) && measured.vkTotal >= 0)
            logf("D4R_ENGINE_K_PROFILE frame=%u gpu_frame=%u render=%ux%u output=%ux%u gpu_eval=%.3f "
                 "game_interval=%.3f age=0", frame, frame - kOutputSlots, p.renderWidth, p.renderHeight,
                 feature.outWidth, feature.outHeight, measured.vkTotal, interval);
        profile_timestamp(feature, list, frame, 0);
        profile_timestamp(feature, list, frame, 1);
    }
    for (size_t index = 0; index < sourceCount; ++index) // sources[4] (exposure) is null under AutoExposure
        transition(list, sources[index].resource, sources[index].state, sources[index].copyState);
    VkCommandBuffer command = VK_NULL_HANDLE;
    bool recorded = SUCCEEDED(g_vk.interop->BeginVkCommandBufferInterop(list, &command));
    const char* failure = recorded ? nullptr : "BeginVkCommandBufferInterop failed";
    if (recorded)
    {
        try
        {
            if (feature.engineVkHip) {
                feature.engine->recordFront(command, game);
                feature.engineVkHip->record(command, game.settings.reset);
                feature.engine->recordBack(command, game);
            } else feature.engine->record(command, game);
        }
        catch (const std::exception& error)
        {
            logf("engine backend: %s", error.what());
            failure = "the frame could not be recorded";
            recorded = false;
        }
        if (FAILED(g_vk.interop->EndVkCommandBufferInterop(list)) && recorded)
        {
            failure = "EndVkCommandBufferInterop failed";
            recorded = false;
        }
    }
    for (size_t index = 0; index < sourceCount; ++index) // sources[4] (exposure) is null under AutoExposure
        transition(list, sources[index].resource, sources[index].copyState, sources[index].state);
    if (!recorded)
        return refuse(failure);
    if (profile)
    {
        profile_timestamp(feature, list, frame, 2);
        profile_timestamp(feature, list, frame, 3);
    }
    feature.engineJitter[0] = p.jitterX;
    feature.engineJitter[1] = p.jitterY;
    if (frame <= 3 || frame % 600 == 0)
        logf("engine frame %u recorded (jitter %.6f,%.6f, reset %d, mvScale %.3f,%.3f, render %ux%u)", frame,
             p.jitterX, p.jitterY, game.settings.reset, p.mvScaleX, p.mvScaleY, p.renderWidth, p.renderHeight);
    return true;
}
