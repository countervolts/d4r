#pragma once
// The AMD driver's game and engine profiles, for games that see an NVIDIA GPU.
//
// The Radeon driver keeps performance profiles per game and per engine. Unreal Engine picks them by registering its
// project name and engine name when it creates the D3D12 device through AGS (agsDriverExtensionsDX12_CreateDevice), which
// it does only for an AMD vendor id. With the NVIDIA identity DLSS needs, the engine creates a plain device and the
// driver runs without the profile. Phantom Blade Zero (UE 5.7), RX 9070 XT, driver 26.12.1, 1440p TSR Quality with ray
// tracing, the same spot: 67.8 fps as AMD, 61.2 as AMD with -novendordevice (Unreal's switch for this step), 60.2 as
// NVIDIA, 67.0 as NVIDIA with this. The engine name alone changed nothing there: AMD's profile is the game's.
//
// D3D12 gives a process one device per adapter: at the game's first D3D12CreateDevice d4r creates the device through AGS
// with the names, on that thread and for that adapter, and the game's own call then returns that same device. The
// reference is dropped at the first NGX init, when the game holds its own. The call is seen through d3d12.dll's export
// table (Unreal loads d3d12.dll late, so it asks for the address after d4r's DLL is there; OptiScaler's hook inside the
// function stays as it is). Doing it on a thread at process start instead held up Phantom Blade Zero for 12 to 25 s:
// the program was still unpacking itself, and the driver was reading its shader cache (preload below). No AMD GPU, no
// amd_ags_x64.dll, Wine, an engine d4r does not know yet: the game runs as before.
//
// Which engine: a game built from Epic's own branch carries that branch's name ("++UE5+Release-5.4"), read from its file
// before the first device exists, so the profile is there from the first start. A studio's own engine branch does not
// name it. For those NGX tells (NVSDK_NGX_*_Init_ProjectID carries the engine type and version), but only after the
// device exists, so it is kept per game in %LOCALAPPDATA%\d4r\driver-profile.ini and used from the next start on; the
// driver then compiles its shaders again once, when the profile first applies.
// amd_ags_x64.dll: d4r\ags, else %LOCALAPPDATA%\d4r\ags (one copy for every game, for packages without it).
// d4r.ini [Driver] EngineProfile = auto | off | a name to register (UnrealEngine5.4); AppName = auto | a project name.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace d4r_driver_profile {

// amd_ags.h 6.3 (MIT, GPUOpen AGS_SDK): the part used here
struct AgsContext;
struct AgsGpuInfo { const char* driverVersion; const char* radeonSoftwareVersion; int numDevices; void* devices; };
struct AgsDeviceParams { IDXGIAdapter* adapter; IID iid; D3D_FEATURE_LEVEL featureLevel; };
struct AgsExtensionParams { const WCHAR* appName; const WCHAR* engineName; unsigned appVersion, engineVersion, uavSlot; };
struct AgsReturned { ID3D12Device* device; unsigned extensions; };
constexpr unsigned kAgsUnspecified = 0xFFFFAD00u;
constexpr unsigned kAgsAppRegistration = 1u << 3;
using AgsGetVersionNumber = int (*)();
using AgsInitialize = int (*)(int, const void*, AgsContext**, AgsGpuInfo*);
using AgsDeInitialize = int (*)(AgsContext*);
using AgsCreateDevice = int (*)(AgsContext*, const AgsDeviceParams*, const AgsExtensionParams*, AgsReturned*);
using AgsDestroyDevice = int (*)(AgsContext*, ID3D12Device*, unsigned*);

struct State {
    HMODULE self = nullptr, ags = nullptr;
    AgsContext* context = nullptr;
    ID3D12Device* device = nullptr;
    std::atomic<int> phase{0};   // 0 not ready, 1 waiting for the game's device, 2 done (note is final), 3 released
    std::mutex lock;
    void* real = nullptr;        // d3d12.dll's own D3D12CreateDevice
    std::atomic<unsigned> preloadMs{0}, preloadMB{0};
    std::wstring root, engine, app;
    bool evenAsAmd = false;      // tests: register although DXGI shows the real card
    char note[512] = {};
};
inline State& state() { static State s; return s; }

template <typename... A> void say(const char* format, A... args)
{
    State& s = state();
    const size_t used = strlen(s.note);
    if (used + 1 < sizeof(s.note)) snprintf(s.note + used, sizeof(s.note) - used, format, args...);
}

// NGX engine type 1 is Unreal; its version comes as "5.7". Unreal registers "UnrealEngine5.7", so the same name here.
inline std::wstring engine_name(int engineType, const char* version)
{
    if (engineType != 1 || !version) return {};
    unsigned major = 0, minor = 0;
    if (sscanf(version, "%u.%u", &major, &minor) != 2 || major < 4 || major > 9 || minor > 99) return {};
    return L"UnrealEngine" + std::to_wstring(major) + L"." + std::to_wstring(minor);
}

// The same from the branch name Unreal compiles in (BUILT_FROM_BRANCH, UTF-16): L"++UE5+Release-5.4", also with a changelist
// behind it. BYTES: a program file or a part of one.
inline std::wstring engine_in(const unsigned char* bytes, size_t size)
{
    static const wchar_t mark[] = L"++UE";
    unsigned long long want = 0, have = 0;
    static_assert(sizeof(wchar_t) == 2, "UTF-16");
    memcpy(&want, mark, 8);
    for (size_t at = 0; at + 64 <= size; at += 2) {      // a string literal is aligned to its characters
        memcpy(&have, bytes + at, 8);
        if (have != want) continue;
        wchar_t text[33] = {};
        memcpy(text, bytes + at, 64);
        unsigned branch = 0, major = 0, minor = 0;
        if (swscanf(text, L"++UE%u+Release-%u.%u", &branch, &major, &minor) != 3 || branch != major) continue;
        const std::string version = std::to_string(major) + "." + std::to_string(minor);
        const std::wstring name = engine_name(1, version.c_str());
        if (!name.empty()) return name;
    }
    return {};
}
// From the program's file rather than its memory: a protected program is still unpacking itself at this point. Only its
// read-only data is looked at (some tens of MB).
inline std::wstring engine_in_file(const std::wstring& exe)
{
    HANDLE file = CreateFileW(exe.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                              OPEN_EXISTING, 0, nullptr);
    if (file == INVALID_HANDLE_VALUE) return {};
    std::wstring name;
    LARGE_INTEGER size{};
    std::vector<unsigned char> head(4096), data;
    DWORD got = 0;
    if (GetFileSizeEx(file, &size) && ReadFile(file, head.data(), DWORD(head.size()), &got, nullptr) && got == head.size()) {
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(head.data());
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(head.data() + dos->e_lfanew);
        if (dos->e_magic == IMAGE_DOS_SIGNATURE && dos->e_lfanew > 0 && size_t(dos->e_lfanew) + sizeof(*nt) < head.size() &&
            nt->Signature == IMAGE_NT_SIGNATURE) {
            const auto* section = IMAGE_FIRST_SECTION(nt);
            for (unsigned i = 0; i < nt->FileHeader.NumberOfSections && name.empty(); ++i, ++section) {
                if (reinterpret_cast<const unsigned char*>(section + 1) > head.data() + head.size()) break;
                if (memcmp(section->Name, ".rdata", 7) || section->SizeOfRawData > (512u << 20)) continue;
                LARGE_INTEGER at{};
                at.QuadPart = section->PointerToRawData;
                constexpr DWORD kBlock = 8u << 20, kOverlap = 64;
                data.resize(kBlock + kOverlap);
                size_t kept = 0;
                if (!SetFilePointerEx(file, at, nullptr, FILE_BEGIN)) break;
                for (DWORD left = section->SizeOfRawData; left && name.empty();) {
                    if (!ReadFile(file, data.data() + kept, (std::min)(left, kBlock), &got, nullptr) || !got) break;
                    left -= got;
                    const size_t have = kept + got;
                    name = engine_in(data.data(), have);
                    kept = (std::min)(have, size_t(kOverlap));       // a name across two blocks
                    memmove(data.data(), data.data() + have - kept, kept);
                }
            }
        }
    }
    CloseHandle(file);
    return name;
}

// The Unreal project's name, as FApp::GetProjectName() has it: <Project>-Win64-Shipping.exe, else the folder above
// Binaries\Win64 in the program's path or on its command line (a launcher passes it), else the version resource's
// internal name (Unreal's own default there names the engine, not the game).
inline std::wstring project_name(const std::wstring& exe, const std::wstring& commandLine, const std::wstring& internalName)
{
    std::wstring file = exe.substr(exe.find_last_of(L"\\/") + 1);
    const size_t dot = file.find_last_of(L'.');
    if (dot != std::wstring::npos) file.resize(dot);
    for (const wchar_t* platform : {L"-Win64", L"-WinGDK", L"-WinGRTS"}) {
        const size_t at = file.find(platform);
        if (at != std::wstring::npos && at > 0) return file.substr(0, at);
    }
    for (const std::wstring* text : {&exe, &commandLine})
        for (const wchar_t* folder : {L"/Binaries/Win64", L"/Binaries/WinGDK"}) {
            std::wstring path = *text;
            for (wchar_t& c : path) if (c == L'\\') c = L'/';
            const size_t at = path.find(folder), start = at == std::wstring::npos || at == 0 ? at : path.find_last_of(L'/', at - 1);
            if (at == std::wstring::npos || at == 0) continue;
            const std::wstring name = path.substr(start == std::wstring::npos ? 0 : start + 1, at - (start == std::wstring::npos ? 0 : start + 1));
            if (!name.empty() && _wcsicmp(name.c_str(), L"Engine")) return name;
        }
    if (_wcsnicmp(internalName.c_str(), L"Unreal", 6) && internalName.find(L'.') == std::wstring::npos) return internalName;
    return {};
}
// System32's version.dll by its path: a game folder may hold a mod of that name
inline std::wstring internal_name(const std::wstring& exe)
{
    wchar_t system[MAX_PATH] = {};
    if (!GetSystemDirectoryW(system, MAX_PATH)) return {};
    HMODULE version = LoadLibraryW((std::wstring(system) + L"\\version.dll").c_str());
    if (!version) return {};
    auto entry = [&](const char* symbol) { return reinterpret_cast<void*>(GetProcAddress(version, symbol)); };
    auto size = reinterpret_cast<DWORD(WINAPI*)(LPCWSTR, DWORD*)>(entry("GetFileVersionInfoSizeW"));
    auto info = reinterpret_cast<BOOL(WINAPI*)(LPCWSTR, DWORD, DWORD, void*)>(entry("GetFileVersionInfoW"));
    auto query = reinterpret_cast<BOOL(WINAPI*)(const void*, LPCWSTR, void**, UINT*)>(entry("VerQueryValueW"));
    std::wstring name;
    DWORD ignored = 0;
    const DWORD bytes = size && info && query ? size(exe.c_str(), &ignored) : 0;
    std::string block(bytes, '\0');
    if (bytes && info(exe.c_str(), 0, bytes, &block[0])) {
        struct Translation { WORD language, codePage; }* translation = nullptr;
        wchar_t* text = nullptr;
        UINT length = 0;
        if (query(block.data(), L"\\VarFileInfo\\Translation", reinterpret_cast<void**>(&translation), &length) &&
            length >= sizeof(Translation)) {
            wchar_t path[64] = {};
            swprintf(path, 64, L"\\StringFileInfo\\%04x%04x\\InternalName", translation->language, translation->codePage);
            if (query(block.data(), path, reinterpret_cast<void**>(&text), &length) && text && length > 1) name = text;
        }
    }
    FreeLibrary(version);
    return name;
}

inline std::wstring game_path()
{
    wchar_t path[MAX_PATH * 2] = {};
    const DWORD n = GetModuleFileNameW(nullptr, path, MAX_PATH * 2);
    return n > 0 && n < MAX_PATH * 2 ? std::wstring(path, n) : std::wstring();
}
// an INI key cannot hold '=' and must not start with '[' or ';'
inline std::wstring game_key()
{
    std::wstring key = game_path();
    for (wchar_t& c : key) if (c == L'=') c = L'_';
    return key;
}
inline std::wstring store_path()
{
    wchar_t local[MAX_PATH] = {};
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH);
    return n > 0 && n < MAX_PATH ? std::wstring(local, n) + L"\\d4r\\driver-profile.ini" : std::wstring();
}
inline std::wstring ini_value(const std::wstring& file, const wchar_t* section, const wchar_t* key);
inline void remember(const wchar_t* section, const std::wstring& value)
{
    const std::wstring file = store_path(), key = game_key();
    if (value.empty() || file.empty() || key.empty() || ini_value(file, section, key.c_str()) == value) return;
    CreateDirectoryW(file.substr(0, file.find_last_of(L'\\')).c_str(), nullptr);
    if (GetFileAttributesW(file.c_str()) == INVALID_FILE_ATTRIBUTES)   // UTF-16, so any path survives
        if (FILE* f = _wfopen(file.c_str(), L"wb")) { fwrite("\xff\xfe", 1, 2, f); fclose(f); }
    WritePrivateProfileStringW(section, key.c_str(), value.c_str(), file.c_str());
}
// The d4r folder: the one with d4r.ini, beside this DLL (the NGX shim) or above it (d4r\fg\dlssg\, the DLSS-G host)
inline std::wstring d4r_folder(HMODULE self)
{
    wchar_t path[MAX_PATH * 2] = {};
    const DWORD n = GetModuleFileNameW(self, path, MAX_PATH * 2);
    if (n == 0 || n >= MAX_PATH * 2) return {};
    std::wstring dir(path, n);
    for (int up = 0; up < 3; ++up) {
        const size_t slash = dir.find_last_of(L"\\/");
        if (slash == std::wstring::npos) return {};
        dir.resize(slash);
        if (GetFileAttributesW((dir + L"\\d4r.ini").c_str()) != INVALID_FILE_ATTRIBUTES) return dir;
    }
    return {};
}
inline std::wstring ini_value(const std::wstring& file, const wchar_t* section, const wchar_t* key)
{
    wchar_t text[256] = {};
    GetPrivateProfileStringW(section, key, L"", text, 256, file.c_str());
    std::wstring value = text;
    const size_t comment = value.find_first_of(L";#");
    if (comment != std::wstring::npos) value.resize(comment);
    while (!value.empty() && iswspace(value.back())) value.pop_back();
    return value;
}

// The adapter the game names, or the first one when it leaves the choice to D3D12 (AGS wants one named); its vendor as
// DXGI shows it in this process, so with OptiScaler's identity
inline IDXGIAdapter* game_adapter(IUnknown* named, UINT& vendor)
{
    vendor = 0;
    IDXGIAdapter* adapter = nullptr;
    if (named) named->QueryInterface(__uuidof(IDXGIAdapter), reinterpret_cast<void**>(&adapter));
    else {
        HMODULE dxgi = LoadLibraryW(L"dxgi.dll");
        using Create = HRESULT(WINAPI*)(REFIID, void**);
        auto create = dxgi ? reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1"))) : nullptr;
        IDXGIFactory1* factory = nullptr;
        if (create && SUCCEEDED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) && factory) {
            factory->EnumAdapters(0, &adapter);
            factory->Release();
        }
    }
    DXGI_ADAPTER_DESC desc{};
    if (adapter && SUCCEEDED(adapter->GetDesc(&desc))) vendor = desc.VendorId;
    return adapter;
}

// With a profile the driver keeps one shader cache per registered name and reads all of it, in small pieces, while it
// creates the device: 13.6 s for Phantom Blade Zero's 4.9 GB when Windows no longer has the file in memory, 0.3 s when it
// has. So the files the driver mapped last time (the name's hash starts theirs) are read ahead in large blocks as soon
// as the process starts, 1.8 s for the same 4.9 GB, while the game is still busy with itself.
inline std::wstring mapped_driver_cache()
{
    using MappedName = DWORD(WINAPI*)(HANDLE, void*, LPWSTR, DWORD);
    auto name = reinterpret_cast<MappedName>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "K32GetMappedFileNameW")));
    if (!name) return {};
    std::wstring best;
    SIZE_T largest = 0;
    MEMORY_BASIC_INFORMATION info{};
    for (unsigned char* at = nullptr; VirtualQuery(at, &info, sizeof(info)); at = static_cast<unsigned char*>(info.BaseAddress) + info.RegionSize) {
        if (info.State != MEM_COMMIT || info.Type != MEM_MAPPED || info.RegionSize <= largest) continue;
        wchar_t path[MAX_PATH * 2] = {};
        if (!name(GetCurrentProcess(), info.BaseAddress, path, MAX_PATH * 2)) continue;
        const std::wstring file = path;
        const size_t folder = file.rfind(L"\\DxcCache\\");
        if (folder == std::wstring::npos) continue;
        const std::wstring leaf = file.substr(folder + 10);
        if (leaf.find(L'.') != std::wstring::npos) { best = leaf.substr(0, leaf.find(L'.')); largest = info.RegionSize; }
    }
    return best;
}

inline void preload(const std::wstring& hash)
{
    if (hash.empty() || hash.find_first_not_of(L"0123456789abcdefABCDEF") != std::wstring::npos) return;
    wchar_t local[MAX_PATH] = {};
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH);
    if (!n || n >= MAX_PATH) return;
    const std::wstring folder = std::wstring(local, n) + L"\\AMD\\DxcCache\\";
    struct File { std::wstring path; unsigned long long size; };
    std::vector<File> files;
    unsigned long long total = 0;
    WIN32_FIND_DATAW found{};
    HANDLE search = FindFirstFileW((folder + hash + L".*").c_str(), &found);
    if (search == INVALID_HANDLE_VALUE) return;
    do {
        const unsigned long long size = (static_cast<unsigned long long>(found.nFileSizeHigh) << 32) | found.nFileSizeLow;
        files.push_back({folder + found.cFileName, size});
        total += size;
    } while (FindNextFileW(search, &found));
    FindClose(search);
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    // never at the cost of what is in use: only into memory that is free, and at most half of that
    if (!GlobalMemoryStatusEx(&memory) || total == 0 || total > memory.ullAvailPhys / 2) return;
    constexpr unsigned long long kBlock = 8ull << 20;
    struct Job { const File* file; unsigned long long offset; };
    std::vector<Job> jobs;
    for (const File& file : files)
        for (unsigned long long offset = 0; offset < file.size; offset += kBlock) jobs.push_back({&file, offset});
    std::atomic<size_t> next{0};
    auto reader = [&] {
        std::vector<char> block(kBlock);
        const File* open = nullptr;
        HANDLE handle = INVALID_HANDLE_VALUE;
        for (size_t i; (i = next++) < jobs.size();) {
            if (jobs[i].file != open) {
                if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
                open = jobs[i].file;
                handle = CreateFileW(open->path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                     nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            }
            if (handle == INVALID_HANDLE_VALUE) continue;
            OVERLAPPED where{};
            where.Offset = static_cast<DWORD>(jobs[i].offset);
            where.OffsetHigh = static_cast<DWORD>(jobs[i].offset >> 32);
            DWORD read = 0;
            ReadFile(handle, block.data(), static_cast<DWORD>(kBlock), &read, &where);
        }
        if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
    };
    const DWORD begin = GetTickCount();
    std::thread readers[4];
    for (std::thread& t : readers) t = std::thread(reader);
    for (std::thread& t : readers) t.join();
    state().preloadMs = GetTickCount() - begin;
    state().preloadMB = static_cast<unsigned>(total >> 20);
}

// What to register, decided before the game asks for a device. False: nothing to do (the note says why).
inline bool plan()
{
    State& s = state();
    s.root = d4r_folder(s.self);
    if (s.root.empty()) { say("no d4r.ini above this DLL"); return false; }
    const std::wstring ini = s.root + L"\\d4r.ini";
    s.engine = ini_value(ini, L"Driver", L"EngineProfile");
    if (!_wcsicmp(s.engine.c_str(), L"off") || !_wcsicmp(s.engine.c_str(), L"false")) { say("off in d4r.ini"); return false; }
    if (s.engine.empty() || !_wcsicmp(s.engine.c_str(), L"auto")) s.engine = ini_value(store_path(), L"Engine", game_key().c_str());
    if (s.engine.empty()) s.engine = engine_in_file(game_path());
    if (s.engine.empty()) { say("engine not known yet (used from the next start if NGX names one)"); return false; }
    s.app = ini_value(ini, L"Driver", L"AppName");
    if (s.app.empty() || !_wcsicmp(s.app.c_str(), L"auto"))
        s.app = project_name(game_path(), GetCommandLineW(), internal_name(game_path()));
    return true;
}

// Creates and keeps the registered device. False: this adapter is not the one to do it for (WARP); try the next call.
inline bool register_device(IUnknown* named)
{
    State& s = state();
    struct Held { IDXGIAdapter* adapter; ~Held() { if (adapter) adapter->Release(); } };
    UINT vendor = 0;
    const Held held{game_adapter(named, vendor)};
    if (!held.adapter || vendor == 0x1414) return false;
    if (vendor == 0x1002 && !s.evenAsAmd) { say("the game sees the AMD GPU and registers itself"); return true; }
    s.ags = LoadLibraryW((s.root + L"\\ags\\amd_ags_x64.dll").c_str());
    if (!s.ags && !store_path().empty())
        s.ags = LoadLibraryW((store_path().substr(0, store_path().find_last_of(L'\\')) + L"\\ags\\amd_ags_x64.dll").c_str());
    if (!s.ags) { say("no ags\\amd_ags_x64.dll (error %lu)", GetLastError()); return true; }
    auto entry = [&](const char* symbol) { return reinterpret_cast<void*>(GetProcAddress(s.ags, symbol)); };
    auto initialize = reinterpret_cast<AgsInitialize>(entry("agsInitialize"));
    auto create = reinterpret_cast<AgsCreateDevice>(entry("agsDriverExtensionsDX12_CreateDevice"));
    auto version = reinterpret_cast<AgsGetVersionNumber>(entry("agsGetVersionNumber"));
    // the structures above are AGS 6's
    if (!version || (version() >> 22) != 6) { say("amd_ags_x64.dll is not AGS 6"); return true; }
    if (!initialize || !create || !entry("agsDeInitialize") || !entry("agsDriverExtensionsDX12_DestroyDevice")) {
        say("amd_ags_x64.dll lacks an entry point"); return true;
    }
    AgsGpuInfo gpu{};
    int result = initialize(version(), nullptr, &s.context, &gpu);
    if (result != 0) { s.context = nullptr; say("agsInitialize failed (%d): no AMD driver?", result); return true; }
    const AgsDeviceParams params{held.adapter, __uuidof(ID3D12Device), D3D_FEATURE_LEVEL_11_0};
    const AgsExtensionParams extension{s.app.c_str(), s.engine.c_str(), kAgsUnspecified, kAgsUnspecified, 0};
    AgsReturned out{};
    const DWORD begin = GetTickCount();
    result = create(s.context, &params, &extension, &out);
    if (result != 0 || !out.device) { say("AGS device creation failed (%d)", result); return true; }
    s.device = out.device;
    remember(L"DriverCache", mapped_driver_cache());
    say("registered \"%ls\", %ls with the AMD driver (%s) in %lu ms, visible vendor 0x%x%s", s.app.c_str(), s.engine.c_str(),
        gpu.radeonSoftwareVersion ? gpu.radeonSoftwareVersion : "?", GetTickCount() - begin, vendor,
        out.extensions & kAgsAppRegistration ? "" : " (driver without registration)");
    return true;
}

using CreateDevice = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
inline HRESULT WINAPI create_device(IUnknown* adapter, D3D_FEATURE_LEVEL level, REFIID iid, void** device)
{
    State& s = state();
    // AGS comes back here for the device itself, on the same thread; a second game thread waits for the first
    static thread_local bool inside = false;
    if (!inside && s.phase == 1) {
        inside = true;
        {
            std::lock_guard<std::mutex> lock(s.lock);
            if (s.phase == 1 && register_device(adapter)) s.phase = 2;
        }
        inside = false;
    }
    return reinterpret_cast<CreateDevice>(s.real)(adapter, level, iid, device);
}

// Points MODULE's export NAME at REPLACEMENT for every later GetProcAddress; the function itself is not touched.
// An export is a 32-bit offset from the module, so a jump goes into free memory above it.
inline void* replace_export(HMODULE module, const char* name, void* replacement)
{
    auto* base = reinterpret_cast<unsigned char*>(module);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + reinterpret_cast<const IMAGE_DOS_HEADER*>(base)->e_lfanew);
    const IMAGE_DATA_DIRECTORY& where = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
    if (!where.VirtualAddress) return nullptr;
    const auto* table = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(base + where.VirtualAddress);
    const auto* names = reinterpret_cast<const DWORD*>(base + table->AddressOfNames);
    const auto* ordinals = reinterpret_cast<const WORD*>(base + table->AddressOfNameOrdinals);
    DWORD* slot = nullptr;
    for (DWORD i = 0; i < table->NumberOfNames && !slot; ++i)
        if (!strcmp(reinterpret_cast<const char*>(base + names[i]), name))
            slot = reinterpret_cast<DWORD*>(base + table->AddressOfFunctions) + ordinals[i];
    if (!slot || (*slot >= where.VirtualAddress && *slot < where.VirtualAddress + where.Size)) return nullptr;   // a forwarder
    unsigned char* jump = nullptr;
    const auto end = reinterpret_cast<ULONG_PTR>(base) + nt->OptionalHeader.SizeOfImage;
    for (ULONG_PTR at = (end + 0xffff) & ~static_cast<ULONG_PTR>(0xffff); !jump && at < reinterpret_cast<ULONG_PTR>(base) + 0xf0000000u;) {
        MEMORY_BASIC_INFORMATION info{};
        if (!VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof(info))) break;
        if (info.State == MEM_FREE)
            jump = static_cast<unsigned char*>(VirtualAlloc(reinterpret_cast<void*>(at), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        const ULONG_PTR next = reinterpret_cast<ULONG_PTR>(info.BaseAddress) + info.RegionSize;
        at = (std::max(next, at + 1) + 0xffff) & ~static_cast<ULONG_PTR>(0xffff);
    }
    if (!jump) return nullptr;
    const unsigned char code[] = {0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xe0};   // mov rax, imm64; jmp rax
    memcpy(jump, code, sizeof(code));
    memcpy(jump + 2, &replacement, sizeof(replacement));
    DWORD before = 0;
    if (!VirtualProtect(jump, 4096, PAGE_EXECUTE_READ, &before) || !VirtualProtect(slot, sizeof(*slot), PAGE_READWRITE, &before)) {
        VirtualFree(jump, 0, MEM_RELEASE);
        return nullptr;
    }
    void* original = base + *slot;
    InterlockedExchange(reinterpret_cast<LONG*>(slot), static_cast<LONG>(jump - base));
    VirtualProtect(slot, sizeof(*slot), before, &before);
    return original;
}

inline DWORD WINAPI prepare(void*)
{
    State& s = state();
    if (!plan()) { s.phase = 2; return 0; }
    HMODULE d3d12 = LoadLibraryW(L"d3d12.dll");
    // the replacement can be called as soon as the export changes, so the address is there first
    s.real = d3d12 ? reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")) : nullptr;
    s.phase = 1;
    if (!s.real || !replace_export(d3d12, "D3D12CreateDevice", reinterpret_cast<void*>(&create_device))) {
        say("d3d12.dll's D3D12CreateDevice cannot be followed");
        s.phase = 2;
        return 0;
    }
    preload(ini_value(store_path(), L"DriverCache", game_key().c_str()));
    return 0;
}

// From DllMain. Once per process, whichever of d4r's DLLs comes first.
inline void start(HMODULE self)
{
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    if (ntdll && GetProcAddress(ntdll, "wine_get_version")) return;
    wchar_t mine[32] = {}, seen[32] = {};
    swprintf(mine, 32, L"%lu", GetCurrentProcessId());
    if (GetEnvironmentVariableW(L"D4R_DRIVER_PROFILE_PID", seen, 32) && !wcscmp(mine, seen)) return;
    SetEnvironmentVariableW(L"D4R_DRIVER_PROFILE_PID", mine);
    State& s = state();
    s.self = self;
    HMODULE pinned = nullptr;   // the thread outlives a FreeLibrary
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                       reinterpret_cast<LPCWSTR>(&prepare), &pinned);
    if (HANDLE handle = CreateThread(nullptr, 0, prepare, nullptr, 0, nullptr)) CloseHandle(handle);
}

// From NGX's D3D12 init: the game has its device. LOG gets one line; the reference goes, the registration stays with
// the device.
inline void device_ready(void* gameDevice, void (*log)(const char*, ...))
{
    State& s = state();
    int done = 2;
    if (!s.phase.compare_exchange_strong(done, 3)) return;
    if (!s.device) { log("driver profile: %s", s.note); }
    else {
        log("driver profile: %s, shader cache %u MB read ahead in %u ms; the game's device is %s", s.note, s.preloadMB.load(),
            s.preloadMs.load(), gameDevice == s.device ? "this one" : "another object (wrapped, or created earlier)");
        unsigned references = 0;
        reinterpret_cast<AgsDestroyDevice>(reinterpret_cast<void*>(GetProcAddress(s.ags, "agsDriverExtensionsDX12_DestroyDevice")))(
            s.context, s.device, &references);
        s.device = nullptr;
    }
    if (s.context) reinterpret_cast<AgsDeInitialize>(reinterpret_cast<void*>(GetProcAddress(s.ags, "agsDeInitialize")))(s.context);
    s.context = nullptr;
}

// From NGX's *_Init_ProjectID: remember the engine for the next start
inline void learn(int engineType, const char* version) { remember(L"Engine", engine_name(engineType, version)); }

}  // namespace d4r_driver_profile
