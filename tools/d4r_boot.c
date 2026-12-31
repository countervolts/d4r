/* d4r_boot.dll: the NVIDIA identity that the Steam launch options PROTON_FORCE_NVAPI=1 DXVK_NVAPI_GPU_ARCH=AD100
 * used to provide, set up inside the game process instead.
 *
 * The release patches OptiScaler (the game folder's dxgi.dll) to import this DLL first (scripts/pe_add_import.py),
 * and d4r's d3d12core.dll imports dxgi.dll, so DllMain below runs before OptiScaler's DllMain and before anything
 * creates a DXGI factory, a D3D12 device or calls NvAPI_Initialize.
 *
 * What PROTON_FORCE_NVAPI=1 does, and what replaces it here:
 * - DXVK_NVAPI_ALLOW_OTHER_DRIVERS=1, DXVK_NVAPI_DRIVER_VERSION=99999 (and DXVK_NVAPI_GPU_ARCH from the launch
 *   options): dxvk-nvapi reads them from the Windows environment when the game initializes NVAPI, so they are set
 *   here (unless already set).
 * - WINE_HIDE_AMD_GPU=1: Proton's win32u then reports AMD GPUs as PCI 10de:2487 in EnumDisplayDevices and in
 *   vkGetPhysicalDeviceProperties(2) (driver id and name unchanged). win32u reads it from the Unix environment at
 *   startup, which a running process cannot change, so the same rewrite is applied to those entry points here:
 *   the export tables of user32, vulkan-1 and winevulkan point at small stubs (allocated above each module, as
 *   export RVAs must be), and already-bound import tables of loaded modules (OptiScaler's) are redirected the same
 *   way. vkGetInstanceProcAddr is wrapped so DXVK, vkd3d-proton and dxvk-nvapi receive the wrapped property
 *   queries. No code of Wine's modules is modified. WINE_HIDE_AMD_GPU=1 is also put into the Windows environment,
 *   so processes the game starts get Proton's own rewrite.
 * - nvapi64.dll in the prefix, which GE-Proton 11-17 and newer leave out without an NVIDIA driver: see ensure_nvapi.
 * - for the plugin, NVIDIA's _nvngx.dll in the prefix: see ensure_ngx_core.
 *
 * Nothing is done when an NVIDIA GPU is already visible (a real one, or the launch options are still set), apart
 * from defaulting DXVK_NVAPI_GPU_ARCH when WINE_HIDE_AMD_GPU says the visible one is a hidden AMD GPU.
 * d4r\d4r.ini [Identity] SpoofGpu = false (env D4R_SPOOF_GPU=0) turns this off; GpuArch selects the architecture.
 *
 * DLSS frame generation (fg/dlssg, d4r.ini [FrameGeneration] Backend = dlssg, set by d4r-features.py --fg dlssg)
 * needs its Vulkan layer in the game's Unix environment before the first VkInstance: VK_ADD_LAYER_PATH,
 * VK_INSTANCE_LAYERS and the layer's NVXRT_* options are set through the Wine CUDA bridge's d4rSetEnv (the only
 * Unix-side code in the folder), which a launch wrapper did before. The host loads d4r's shim as
 * d4r\d4r_dlssg_next.dll (OptiScaler answers loads of names ending in nvngx.dll itself); that copy is refreshed
 * here from d4r\nvngx.dll, before OptiScaler's file hooks exist.
 *
 * As a plugin of the user's own OptiScaler (d4r.asi) nothing imports this DLL: d4r.asi loads it as d4r\d4r_boot.dll
 * from InitializeASI. OptiScaler loads its plugins from its DllMain, so this still runs before the game creates
 * anything; but OptiScaler's hooks are in place by then, so the adapters are asked below them (win32u), and there is
 * no next core for the DLSS-G host (d4r.asi serves the rest itself).
 * The outcome is written to d4r\d4r_boot.log. */
#include <windows.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#define AMD_VENDOR 0x1002u
#define NV_VENDOR 0x10deu
#define NV_DEVICE 0x2487u /* what Proton's WINE_HIDE_AMD_GPU reports */

static wchar_t g_dir[MAX_PATH]; /* the folder holding d4r\ (the game executable's; as a plugin, OptiScaler's plugins) */
static int g_plugin;            /* loaded by d4r.asi, as d4r\d4r_boot.dll */
static FILE *g_log;

static void logf_(const char *fmt, ...)
{
    if (!g_log)
        return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(g_log, fmt, ap);
    va_end(ap);
    fputc('\n', g_log);
    fflush(g_log);
}

/* ---------------------------------------------------------------- configuration */

static int env_set(const wchar_t *name)
{
    return GetEnvironmentVariableW(name, NULL, 0) != 0;
}

/* 1 on, 0 off, -1 auto */
static int ini_bool(const wchar_t *value)
{
    if (!_wcsicmp(value, L"true") || !_wcsicmp(value, L"1") || !_wcsicmp(value, L"on"))
        return 1;
    if (!_wcsicmp(value, L"false") || !_wcsicmp(value, L"0") || !_wcsicmp(value, L"off"))
        return 0;
    return -1;
}

static void ini_read(const wchar_t *key, wchar_t *out, DWORD size)
{
    wchar_t path[MAX_PATH + 32];
    _snwprintf(path, MAX_PATH + 32, L"%ls\\d4r\\d4r.ini", g_dir);
    path[MAX_PATH + 31] = 0;
    GetPrivateProfileStringW(L"Identity", key, L"auto", out, size, path);
}

/* sets NAME=VALUE in the Windows environment unless it is set, and in the C runtimes' copies of it for getenv()
 * readers (dxvk-nvapi links msvcrt, this DLL ucrt) */
static void env_default(const wchar_t *name, const wchar_t *value)
{
    if (env_set(name))
        return;
    SetEnvironmentVariableW(name, value);
    wchar_t both[128];
    _snwprintf(both, 128, L"%ls=%ls", name, value);
    both[127] = 0;
    _wputenv(both);
    /* Each C runtime keeps its own copy of the environment from its start, which SetEnvironmentVariable does not
     * change: update both, whichever this DLL links (the release toolchain links msvcrt, others UCRT). Proton's
     * amdxc64.dll reads DXIL_SPIRV_CONFIG through ucrtbase's getenv; without it there, AMD's FSR RR denoiser finds no
     * FP8 support and offers no provider. The values are ASCII, so the narrow copies get them too. */
    char narrow[128];
    WideCharToMultiByte(CP_ACP, 0, both, -1, narrow, sizeof(narrow), NULL, NULL);
    narrow[127] = 0;
    static const wchar_t *const crts[] = {L"msvcrt.dll", L"ucrtbase.dll"};
    for (size_t i = 0; i < sizeof(crts) / sizeof(crts[0]); ++i)
    {
        HMODULE crt = LoadLibraryW(crts[i]);
        if (!crt)
            continue;
        int(__cdecl * crt_wputenv)(const wchar_t *) = (int(__cdecl *)(const wchar_t *))(void *)GetProcAddress(crt, "_wputenv");
        int(__cdecl * crt_putenv)(const char *) = (int(__cdecl *)(const char *))(void *)GetProcAddress(crt, "_putenv");
        if (crt_wputenv)
            crt_wputenv(both);
        if (crt_putenv)
            crt_putenv(narrow);
    }
    logf_("set %ls=%ls", name, value);
}

/* ---------------------------------------------------------------- PE helpers */

static IMAGE_NT_HEADERS64 *nt_headers(HMODULE module)
{
    IMAGE_DOS_HEADER *dos = (IMAGE_DOS_HEADER *)module;
    if (dos->e_magic != IMAGE_DOS_SIGNATURE)
        return NULL;
    IMAGE_NT_HEADERS64 *nt = (IMAGE_NT_HEADERS64 *)((BYTE *)module + dos->e_lfanew);
    return nt->Signature == IMAGE_NT_SIGNATURE ? nt : NULL;
}

/* A 14-byte absolute jump to TARGET placed above MODULE within 4 GiB of its base, so an export RVA can name it. */
static void *stub_near(HMODULE module, void *target)
{
    static BYTE *page;
    static BYTE *page_module_end;
    static size_t used;
    IMAGE_NT_HEADERS64 *nt = nt_headers(module);
    if (!nt)
        return NULL;
    BYTE *base = (BYTE *)module;
    BYTE *end = base + nt->OptionalHeader.SizeOfImage;
    if (!page || page_module_end != end || used + 16 > 4096) {
        page = NULL;
        used = 0;
        for (uintptr_t at = ((uintptr_t)end + 0xffff) & ~(uintptr_t)0xffff;
             at < (uintptr_t)base + 0xf0000000u; at += 0x10000) {
            page = VirtualAlloc((void *)at, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
            if (page)
                break;
        }
        if (!page)
            return NULL;
        page_module_end = end;
    }
    BYTE *stub = page + used;
    stub[0] = 0xff;
    stub[1] = 0x25;
    memset(stub + 2, 0, 4); /* jmp [rip+0] */
    memcpy(stub + 6, &target, 8);
    used += 16;
    FlushInstructionCache(GetCurrentProcess(), stub, 16);
    return stub;
}

static int write_protected(void *at, const void *value, size_t size)
{
    DWORD old;
    if (!VirtualProtect(at, size, PAGE_READWRITE, &old))
        return 0;
    memcpy(at, value, size);
    VirtualProtect(at, size, old, &old);
    return 1;
}

/* Points MODULE's export NAME at WRAPPER; returns the original address (NULL if not exported, a forwarder - then
 * the target module's export is the one to patch - or not patched). REAL, a function pointer, gets it before the export
 * changes: another thread can look the export up and call WRAPPER at once. */
static int g_forwarder;
static void *patch_export(HMODULE module, const char *name, void *wrapper, void *real)
{
    g_forwarder = 0;
    IMAGE_NT_HEADERS64 *nt = nt_headers(module);
    if (!nt)
        return NULL;
    IMAGE_DATA_DIRECTORY dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
    if (!dir.VirtualAddress)
        return NULL;
    BYTE *base = (BYTE *)module;
    IMAGE_EXPORT_DIRECTORY *exp = (IMAGE_EXPORT_DIRECTORY *)(base + dir.VirtualAddress);
    DWORD *functions = (DWORD *)(base + exp->AddressOfFunctions);
    DWORD *names = (DWORD *)(base + exp->AddressOfNames);
    WORD *ordinals = (WORD *)(base + exp->AddressOfNameOrdinals);
    for (DWORD i = 0; i < exp->NumberOfNames; i++) {
        if (strcmp((const char *)(base + names[i]), name))
            continue;
        DWORD *slot = &functions[ordinals[i]];
        if (*slot >= dir.VirtualAddress && *slot < dir.VirtualAddress + dir.Size) {
            g_forwarder = 1;
            return NULL;
        }
        void *original = base + *slot;
        BYTE *stub = stub_near(module, wrapper);
        if (!stub)
            return NULL;
        DWORD rva = (DWORD)(stub - base);
        memcpy(real, &original, sizeof(original));
        if (write_protected(slot, &rva, sizeof(rva)))
            return original;
        memset(real, 0, sizeof(original));
        return NULL;
    }
    return NULL;
}

/* Redirects every bound import of ORIGINAL in the loaded modules to WRAPPER. */
static void patch_imports(void *original, void *wrapper)
{
    HMODULE self = NULL;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       (LPCWSTR)(void *)patch_imports, &self);
    /* the loader's module list, through the PEB */
    BYTE *peb;
    __asm__("movq %%gs:0x60, %0" : "=r"(peb)); /* not __readgsqword: GCC 14 flags it with -Warray-bounds */
    LIST_ENTRY *head = (LIST_ENTRY *)(*(BYTE **)(peb + 0x18) + 0x10); /* PEB_LDR_DATA.InLoadOrderModuleList */
    for (LIST_ENTRY *e = head->Flink; e != head; e = e->Flink) {
        HMODULE module = *(HMODULE *)((BYTE *)e + 0x30); /* LDR_DATA_TABLE_ENTRY.DllBase */
        if (!module || module == self)
            continue;
        IMAGE_NT_HEADERS64 *nt = nt_headers(module);
        if (!nt)
            continue;
        IMAGE_DATA_DIRECTORY dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
        if (!dir.VirtualAddress)
            continue;
        BYTE *base = (BYTE *)module;
        for (IMAGE_IMPORT_DESCRIPTOR *d = (IMAGE_IMPORT_DESCRIPTOR *)(base + dir.VirtualAddress); d->Name; d++) {
            for (void **slot = (void **)(base + d->FirstThunk); *slot; slot++) {
                if (*slot == original)
                    write_protected(slot, &wrapper, sizeof(wrapper));
            }
        }
    }
}

/* ---------------------------------------------------------------- EnumDisplayDevices */

typedef BOOL(WINAPI *EnumDisplayDevicesA_fn)(LPCSTR, DWORD, PDISPLAY_DEVICEA, DWORD);
typedef BOOL(WINAPI *EnumDisplayDevicesW_fn)(LPCWSTR, DWORD, PDISPLAY_DEVICEW, DWORD);
static EnumDisplayDevicesA_fn real_EnumDisplayDevicesA;
static EnumDisplayDevicesW_fn real_EnumDisplayDevicesW;

/* "PCI\VEN_1002&DEV_xxxx..." -> "PCI\VEN_10DE&DEV_2487...", as win32u does */
#define REWRITE_PCI_ID(id)                                                                                         \
    do {                                                                                                           \
        if (!memcmp((id), PCI_PREFIX, 8 * sizeof((id)[0])) && (id)[8] == '1' && (id)[9] == '0' &&                  \
            (id)[10] == '0' && (id)[11] == '2' && !memcmp((id) + 12, DEV_PREFIX, 5 * sizeof((id)[0]))) {             \
            (id)[10] = 'D', (id)[11] = 'E';                                                                        \
            (id)[17] = '2', (id)[18] = '4', (id)[19] = '8', (id)[20] = '7';                                       \
        }                                                                                                          \
    } while (0)

static BOOL WINAPI wrap_EnumDisplayDevicesA(LPCSTR device, DWORD index, PDISPLAY_DEVICEA info, DWORD flags)
{
    BOOL ok = real_EnumDisplayDevicesA(device, index, info, flags);
    if (ok && info && info->cb >= offsetof(DISPLAY_DEVICEA, DeviceID) + 21) {
#define PCI_PREFIX "PCI\\VEN_"
#define DEV_PREFIX "&DEV_"
        REWRITE_PCI_ID(info->DeviceID);
#undef PCI_PREFIX
#undef DEV_PREFIX
    }
    return ok;
}

static BOOL WINAPI wrap_EnumDisplayDevicesW(LPCWSTR device, DWORD index, PDISPLAY_DEVICEW info, DWORD flags)
{
    BOOL ok = real_EnumDisplayDevicesW(device, index, info, flags);
    if (ok && info && info->cb >= offsetof(DISPLAY_DEVICEW, DeviceID) + 21 * sizeof(WCHAR)) {
#define PCI_PREFIX L"PCI\\VEN_"
#define DEV_PREFIX L"&DEV_"
        REWRITE_PCI_ID(info->DeviceID);
#undef PCI_PREFIX
#undef DEV_PREFIX
    }
    return ok;
}

/* ---------------------------------------------------------------- Vulkan */

/* VkPhysicalDeviceProperties begins apiVersion, driverVersion, vendorID, deviceID; VkPhysicalDeviceProperties2 has
 * sType and pNext in front of it. */
typedef void(WINAPI *props_fn)(void *physical_device, void *properties);
typedef void(WINAPI *(WINAPI *gipa_fn)(void *instance, const char *name))(void);

struct vk_module {
    props_fn props, props2, props2khr;
    gipa_fn gipa;
};
static struct vk_module g_vk[2]; /* vulkan-1.dll, winevulkan.dll */

static void hide_amd(uint32_t *vendor_device)
{
    if (vendor_device[0] == AMD_VENDOR) {
        vendor_device[0] = NV_VENDOR;
        vendor_device[1] = NV_DEVICE;
    }
}

#define VK_WRAPPERS(n)                                                                                             \
    static void WINAPI wrap_props_##n(void *pd, void *p)                                                          \
    {                                                                                                              \
        g_vk[n].props(pd, p);                                                                                      \
        hide_amd((uint32_t *)p + 2);                                                                               \
    }                                                                                                              \
    static void WINAPI wrap_props2_##n(void *pd, void *p)                                                         \
    {                                                                                                              \
        g_vk[n].props2(pd, p);                                                                                     \
        hide_amd((uint32_t *)((BYTE *)p + 16) + 2);                                                                \
    }                                                                                                              \
    static void WINAPI wrap_props2khr_##n(void *pd, void *p)                                                      \
    {                                                                                                              \
        g_vk[n].props2khr(pd, p);                                                                                  \
        hide_amd((uint32_t *)((BYTE *)p + 16) + 2);                                                                \
    }                                                                                                              \
    static void(WINAPI *WINAPI wrap_gipa_##n(void *instance, const char *name))(void)                             \
    {                                                                                                              \
        void(WINAPI * f)(void) = g_vk[n].gipa(instance, name);                                                    \
        if (!f || !name)                                                                                           \
            return f;                                                                                              \
        if (!strcmp(name, "vkGetInstanceProcAddr"))                                                                \
            return (void(WINAPI *)(void))wrap_gipa_##n;                                                            \
        if (!strcmp(name, "vkGetPhysicalDeviceProperties")) {                                                      \
            g_vk[n].props = (props_fn)f;                                                                           \
            return (void(WINAPI *)(void))wrap_props_##n;                                                           \
        }                                                                                                          \
        if (!strcmp(name, "vkGetPhysicalDeviceProperties2")) {                                                     \
            g_vk[n].props2 = (props_fn)f;                                                                          \
            return (void(WINAPI *)(void))wrap_props2_##n;                                                          \
        }                                                                                                          \
        if (!strcmp(name, "vkGetPhysicalDeviceProperties2KHR")) {                                                  \
            g_vk[n].props2khr = (props_fn)f;                                                                       \
            return (void(WINAPI *)(void))wrap_props2khr_##n;                                                       \
        }                                                                                                          \
        return f;                                                                                                  \
    }
VK_WRAPPERS(0)
VK_WRAPPERS(1)

static int hook_vulkan(int n, const wchar_t *dll, void *gipa_w, void *props_w, void *props2_w)
{
    HMODULE module = LoadLibraryW(dll);
    if (!module)
        return 0;
    void *gipa = patch_export(module, "vkGetInstanceProcAddr", gipa_w, &g_vk[n].gipa);
    if (!gipa) {
        logf_(g_forwarder ? "%ls: forwards to winevulkan.dll" : "%ls: vkGetInstanceProcAddr not patched", dll);
        return 0;
    }
    patch_imports(gipa, gipa_w);
    void *p = patch_export(module, "vkGetPhysicalDeviceProperties", props_w, &g_vk[n].props);
    if (p)
        patch_imports(p, props_w);
    p = patch_export(module, "vkGetPhysicalDeviceProperties2", props2_w, &g_vk[n].props2);
    if (p)
        patch_imports(p, props2_w);
    logf_("%ls: Vulkan GPU identity wrapped", dll);
    return 1;
}

/* ---------------------------------------------------------------- setup */

/* The adapters as win32u reports them, below OptiScaler's [Spoofing] hook of user32, which would show an NVIDIA GPU
 * already. Returns 0 when win32u has no such call. */
static int win32u_vendor(int *amd, int *nvidia)
{
    /* the name ends the list, not the result: it has been a BOOL and an NTSTATUS in different Wine versions */
    typedef LONG(WINAPI * enum_fn)(void *, DWORD, DISPLAY_DEVICEW *, DWORD);
    HMODULE win32u = GetModuleHandleW(L"win32u.dll");
    enum_fn enumerate = win32u ? (enum_fn)(void *)GetProcAddress(win32u, "NtUserEnumDisplayDevices") : NULL;
    if (!enumerate)
        return 0;
    DISPLAY_DEVICEW dd;
    int found = 0;
    for (DWORD i = 0; i < 64; i++) {
        memset(&dd, 0, sizeof(dd));
        dd.cb = sizeof(dd);
        enumerate(NULL, i, &dd, 0);
        if (!dd.DeviceName[0])
            break;
        found = 1;
        if (!(dd.StateFlags & DISPLAY_DEVICE_ACTIVE))
            continue;
        if (wcsstr(dd.DeviceID, L"VEN_1002"))
            *amd = 1;
        if (wcsstr(dd.DeviceID, L"VEN_10DE"))
            *nvidia = 1;
    }
    return found;
}

static int visible_vendor(int *amd, int *nvidia)
{
    DISPLAY_DEVICEA dd;
    *amd = *nvidia = 0;
    if (g_plugin && win32u_vendor(amd, nvidia))
        return *amd || *nvidia;
    for (DWORD i = 0;; i++) {
        memset(&dd, 0, sizeof(dd));
        dd.cb = sizeof(dd);
        if (!EnumDisplayDevicesA(NULL, i, &dd, 0))
            break;
        if (!(dd.StateFlags & DISPLAY_DEVICE_ACTIVE))
            continue;
        if (strstr(dd.DeviceID, "VEN_1002"))
            *amd = 1;
        if (strstr(dd.DeviceID, "VEN_10DE"))
            *nvidia = 1;
    }
    return *amd || *nvidia;
}

typedef char *(CDECL *wine_get_unix_file_name_fn)(const wchar_t *);

/* PROTON_FORCE_NVAPI=1 also puts dxvk-nvapi into the prefix. GE-Proton 11-17 and newer delete it from there at every
 * launch without an NVIDIA driver, and then NGX does not start and games see no DLSS. Take it from the running Proton
 * (Wine gives its DLL folders as WINEDLLDIR0, 1, ...), so the version always is that Proton's own. Without d4r the next
 * launch deletes it again. */
static void ensure_nvapi(void)
{
    wchar_t target[MAX_PATH + 32], staged[MAX_PATH + 64], value[8];
    UINT length = GetSystemDirectoryW(target, MAX_PATH);
    if (!length || length >= MAX_PATH)
        return;
    wcscat(target, L"\\nvapi64.dll");
    if (GetFileAttributesW(target) != INVALID_FILE_ATTRIBUTES)
        return;
    if (GetEnvironmentVariableW(L"PROTON_DISABLE_NVAPI", value, 8) && ini_bool(value) == 1) {
        logf_("no nvapi64.dll: PROTON_DISABLE_NVAPI is set (remove it, DLSS needs NVAPI)");
        return;
    }
    static const wchar_t *const layouts[] = {L"nvapi\\x86_64-windows", L"nvapi"};
    for (int n = 0; n < 8; n++) {
        wchar_t name[16], dir[1024], source[1100];
        _snwprintf(name, 16, L"WINEDLLDIR%d", n);
        DWORD got = GetEnvironmentVariableW(name, dir, 1024);
        if (!got || got >= 1024)
            continue;
        if (!wcsncmp(dir, L"\\??\\", 4))
            dir[1] = L'\\';
        for (int i = 0; i < 2; i++) {
            _snwprintf(source, 1100, L"%ls\\%ls\\nvapi64.dll", dir, layouts[i]);
            source[1099] = 0;
            if (GetFileAttributesW(source) == INVALID_FILE_ATTRIBUTES)
                continue;
            /* another process of the game may be here too: only a complete file gets the name */
            _snwprintf(staged, MAX_PATH + 64, L"%ls.d4r-%lu", target, (unsigned long)GetCurrentProcessId());
            if (CopyFileW(source, staged, FALSE) && MoveFileExW(staged, target, MOVEFILE_REPLACE_EXISTING)) {
                logf_("this Proton left nvapi64.dll out: added its own (%ls)", source);
                return;
            }
            logf_("cannot add nvapi64.dll from %ls: error %lu (use PROTON_FORCE_NVAPI=1)", source, GetLastError());
            DeleteFileW(staged);
            return;
        }
    }
    logf_("no nvapi64.dll in the prefix and none in this Proton: DLSS cannot start (use PROTON_FORCE_NVAPI=1)");
}

/* The plugin only. Newer DLSS libraries in games (310.9.16, Subliminal) look for NVIDIA's NGX core where its driver puts
 * it. An AMD GPU's prefix has none, so NGX fails with 0xbad00001 and the game does not offer DLSS. With the core in
 * system32 the game loads it by that path and OptiScaler answers with itself; it does not answer for the nvngx.dll beside
 * the game, as d4r needs HookOriginalNvngxOnly=true to load the real core. Proton leaves the file there, so its path is
 * noted in d4r\prefix-files.txt for uninstall.sh. */
static void ensure_ngx_core(void)
{
    wchar_t target[MAX_PATH + 32], staged[MAX_PATH + 64], source[MAX_PATH + 32], list[MAX_PATH + 32];
    UINT length = GetSystemDirectoryW(target, MAX_PATH);
    if (!g_plugin || !length || length >= MAX_PATH)
        return;
    wcscat(target, L"\\_nvngx.dll");
    if (GetFileAttributesW(target) != INVALID_FILE_ATTRIBUTES)
        return;
    _snwprintf(source, MAX_PATH + 32, L"%ls\\d4r\\ngx\\_nvngx.dll", g_dir);
    source[MAX_PATH + 31] = 0;
    if (GetFileAttributesW(source) == INVALID_FILE_ATTRIBUTES) {
        logf_("d4r\\ngx\\_nvngx.dll is missing: the game may not offer DLSS (run install.sh again)");
        return;
    }
    /* as in ensure_nvapi: only a complete file gets the name */
    _snwprintf(staged, MAX_PATH + 64, L"%ls.d4r-%lu", target, (unsigned long)GetCurrentProcessId());
    if (!CopyFileW(source, staged, FALSE) || !MoveFileExW(staged, target, MOVEFILE_REPLACE_EXISTING)) {
        logf_("cannot add _nvngx.dll to system32: error %lu; the game may not offer DLSS", GetLastError());
        DeleteFileW(staged);
        return;
    }
    logf_("no _nvngx.dll in the prefix: added d4r's, so the game finds NGX");
    wine_get_unix_file_name_fn unix_name = (wine_get_unix_file_name_fn)(void *)GetProcAddress(
        GetModuleHandleW(L"kernel32.dll"), "wine_get_unix_file_name");
    char *path = unix_name ? unix_name(target) : NULL;
    if (!path)
        return;
    _snwprintf(list, MAX_PATH + 32, L"%ls\\d4r\\prefix-files.txt", g_dir);
    list[MAX_PATH + 31] = 0;
    FILE *f = _wfopen(list, L"ab");
    if (f) {
        fprintf(f, "%s\n", path);
        fclose(f);
    }
    HeapFree(GetProcessHeap(), 0, path);
}

static void setup(void)
{
    wchar_t value[64];
    int mode = -1;
    if (GetEnvironmentVariableW(L"D4R_SPOOF_GPU", value, 64))
        mode = ini_bool(value);
    else {
        ini_read(L"SpoofGpu", value, 64);
        mode = ini_bool(value);
    }
    wchar_t arch[32];
    ini_read(L"GpuArch", arch, 32);
    if (!_wcsicmp(arch, L"auto") || !arch[0])
        wcscpy(arch, L"AD100");

    if (mode == 0) {
        logf_("SpoofGpu = false: identity left to the launch options");
        return;
    }
    int amd, nvidia;
    visible_vendor(&amd, &nvidia);
    if (nvidia) {
        if (env_set(L"WINE_HIDE_AMD_GPU")) {
            /* the launch options still hide the AMD GPU; only the architecture may be missing */
            env_default(L"DXVK_NVAPI_GPU_ARCH", arch);
            ensure_nvapi();
            ensure_ngx_core();
            logf_("an NVIDIA identity is already visible (WINE_HIDE_AMD_GPU)");
        } else
            logf_("an NVIDIA GPU is visible: nothing to do");
        return;
    }
    if (!amd && mode != 1) {
        logf_("no AMD display adapter found: nothing to do");
        return;
    }

    env_default(L"DXVK_ENABLE_NVAPI", L"1");
    env_default(L"DXVK_NVAPI_ALLOW_OTHER_DRIVERS", L"1");
    env_default(L"DXVK_NVAPI_DRIVER_VERSION", L"99999");
    env_default(L"DXVK_NVAPI_GPU_ARCH", arch);
    env_default(L"WINE_HIDE_AMD_GPU", L"1");
    ensure_nvapi();
    ensure_ngx_core();

    HMODULE user32 = LoadLibraryW(L"user32.dll");
    patch_export(user32, "EnumDisplayDevicesA", (void *)wrap_EnumDisplayDevicesA, &real_EnumDisplayDevicesA);
    patch_export(user32, "EnumDisplayDevicesW", (void *)wrap_EnumDisplayDevicesW, &real_EnumDisplayDevicesW);
    if (real_EnumDisplayDevicesA)
        patch_imports((void *)real_EnumDisplayDevicesA, (void *)wrap_EnumDisplayDevicesA);
    if (real_EnumDisplayDevicesW)
        patch_imports((void *)real_EnumDisplayDevicesW, (void *)wrap_EnumDisplayDevicesW);
    logf_("EnumDisplayDevices wrapped: A %s, W %s", real_EnumDisplayDevicesA ? "yes" : "no",
          real_EnumDisplayDevicesW ? "yes" : "no");

    /* Proton 11's vulkan-1.dll forwards to winevulkan.dll; DXVK loads winevulkan.dll itself */
    hook_vulkan(1, L"winevulkan.dll", (void *)wrap_gipa_1, (void *)wrap_props_1, (void *)wrap_props2_1);
    hook_vulkan(0, L"vulkan-1.dll", (void *)wrap_gipa_0, (void *)wrap_props_0, (void *)wrap_props2_0);
    logf_("AMD GPU shown as NVIDIA %04x:%04x, architecture %ls", NV_VENDOR, NV_DEVICE, arch);
}

/* ---------------------------------------------------------------- DLSS frame generation */

static void ini_read_section(const wchar_t *section, const wchar_t *key, const wchar_t *def, wchar_t *out, DWORD size)
{
    wchar_t path[MAX_PATH + 32];
    _snwprintf(path, MAX_PATH + 32, L"%ls\\d4r\\d4r.ini", g_dir);
    path[MAX_PATH + 31] = 0;
    GetPrivateProfileStringW(section, key, def, out, size, path);
}

/* The process's Linux start-up environment (Z:\proc\self\environ): Wine leaves some Unix variables, such as the
 * VK_* ones the Steam Linux Runtime sets, out of the Windows environment, so getenv cannot see them. Copies NAME's
 * value into OUT; returns 0 when it is unset. */
static int unix_startup_env(const char *name, char *out, size_t size)
{
    HANDLE file = CreateFileW(L"Z:\\proc\\self\\environ", GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
    if (file == INVALID_HANDLE_VALUE)
        return 0;
    static char data[256 * 1024];
    DWORD total = 0, got = 0;
    while (total < sizeof(data) - 1 && ReadFile(file, data + total, (DWORD)(sizeof(data) - 1 - total), &got, NULL) && got)
        total += got;
    CloseHandle(file);
    data[total] = 0;
    const size_t length = strlen(name);
    for (DWORD i = 0; i < total; i += (DWORD)strlen(data + i) + 1)
        if (!strncmp(data + i, name, length) && data[i + length] == '=') {
            _snprintf(out, size, "%s", data + i + length + 1);
            out[size - 1] = 0;
            return 1;
        }
    return 0;
}

static int same_file_contents(const wchar_t *a, const wchar_t *b)
{
    WIN32_FILE_ATTRIBUTE_DATA x, y;
    if (!GetFileAttributesExW(a, GetFileExInfoStandard, &x) || !GetFileAttributesExW(b, GetFileExInfoStandard, &y))
        return 0;
    return x.nFileSizeHigh == y.nFileSizeHigh && x.nFileSizeLow == y.nFileSizeLow &&
           CompareFileTime(&x.ftLastWriteTime, &y.ftLastWriteTime) == 0;
}

/* The Wine CUDA bridge, an ELF module: current Wine loads those only from a name ending in .so (error 126 otherwise).
 * Installs from before that have it as nvcuda.dll. */
static void bridge_path(wchar_t *out, size_t size)
{
    _snwprintf(out, size, L"%ls\\d4r\\nvcuda.dll.so", g_dir);
    out[size - 1] = 0;
    if (GetFileAttributesW(out) == INVALID_FILE_ATTRIBUTES) {
        _snwprintf(out, size, L"%ls\\d4r\\nvcuda.dll", g_dir);
        out[size - 1] = 0;
    }
}

typedef int(WINAPI *d4rSetEnv_fn)(const char *, const char *, int);

static void setup_dlssg(void)
{
    wchar_t backend[32];
    if (!GetEnvironmentVariableW(L"D4R_FG_BACKEND", backend, 32))
        ini_read_section(L"FrameGeneration", L"Backend", L"off", backend, 32);
    /* the DLSS-G host (if OptiScaler routes through it) passes everything to d4r's shim unless the layer is enabled
     * below: D4R_DLSSG_ENABLED stays 0 on every early return */
    SetEnvironmentVariableW(L"D4R_DLSSG_ENABLED", L"0");
    if (_wcsicmp(backend, L"dlssg"))
        return;
    wchar_t layer[MAX_PATH + 64], shim[MAX_PATH + 32], next[MAX_PATH + 32], bridge[MAX_PATH + 32];
    _snwprintf(layer, MAX_PATH + 64, L"%ls\\d4r\\fg\\dlssg\\layer\\nvxrt_layer.json", g_dir);
    _snwprintf(shim, MAX_PATH + 32, L"%ls\\d4r\\nvngx.dll", g_dir);
    _snwprintf(next, MAX_PATH + 32, L"%ls\\d4r\\d4r_dlssg_next.dll", g_dir);
    bridge_path(bridge, MAX_PATH + 32);
    if (GetFileAttributesW(layer) == INVALID_FILE_ATTRIBUTES) {
        logf_("frame generation: %ls missing (re-extract the d4r zip)", layer);
        return;
    }
    if (!g_plugin && !same_file_contents(shim, next)) {
        BOOL ok = CopyFileW(shim, next, FALSE);
        logf_("frame generation: d4r\\d4r_dlssg_next.dll %s from d4r\\nvngx.dll", ok ? "refreshed" : "NOT refreshed");
    }
    wine_get_unix_file_name_fn unix_name = (wine_get_unix_file_name_fn)(void *)GetProcAddress(
        GetModuleHandleW(L"kernel32.dll"), "wine_get_unix_file_name");
    HMODULE bridge_module = LoadLibraryW(bridge);
    const DWORD bridge_error = bridge_module ? 0 : GetLastError();
    d4rSetEnv_fn set_env = bridge_module ? (d4rSetEnv_fn)(void *)GetProcAddress(bridge_module, "d4rSetEnv") : NULL;
    wchar_t layer_dir[MAX_PATH + 64];
    _snwprintf(layer_dir, MAX_PATH + 64, L"%ls\\d4r\\fg\\dlssg\\layer", g_dir);
    char *unix_layer = unix_name ? unix_name(layer_dir) : NULL;
    if (!set_env || !unix_layer) {
        char overrides[512];
        DWORD n = GetEnvironmentVariableA("WINEDLLOVERRIDES", overrides, sizeof(overrides));
        logf_("frame generation: cannot reach the Linux environment (bridge %p, d4rSetEnv %p, path %s)",
              (void *)bridge_module, (void *)set_env, unix_layer ? unix_layer : "-");
        /* a bridge that fails to load by path is usually Proton's nvcuda override ('d', or builtin only) refusing the file */
        logf_("frame generation: LoadLibrary(%ls) error %lu, wine_get_unix_file_name %s, WINEDLLOVERRIDES=%s", bridge,
              (unsigned long)bridge_error, unix_name ? "present" : "missing",
              n > 0 && n < sizeof(overrides) ? overrides : "(unset)");
        return;
    }
    char value[4096];
    const char *old = getenv("VK_ADD_LAYER_PATH"); /* the Windows copy mirrors the start-up environment */
    _snprintf(value, sizeof(value), "%s%s%s", unix_layer, old && *old ? ":" : "", old ? old : "");
    value[sizeof(value) - 1] = 0;
    set_env("VK_ADD_LAYER_PATH", value, 1);
    /* The Steam Linux Runtime (pressure-vessel) sets VK_LAYER_PATH, which replaces the loader's search path and makes
     * it ignore VK_ADD_LAYER_PATH ("Layer VK_LAYER_NVXRT_nvx was not found"): add the layer folder there as well */
    static char layer_path[4096];
    if (unix_startup_env("VK_LAYER_PATH", layer_path, sizeof(layer_path)) && layer_path[0] && !strstr(layer_path, unix_layer)) {
        _snprintf(value, sizeof(value), "%s:%s", unix_layer, layer_path);
        value[sizeof(value) - 1] = 0;
        set_env("VK_LAYER_PATH", value, 1);
        logf_("frame generation: layer folder added to VK_LAYER_PATH (set by the Steam Linux Runtime)");
    }
    old = getenv("VK_INSTANCE_LAYERS");
    if (!old || !strstr(old, "VK_LAYER_NVXRT_nvx")) {
        _snprintf(value, sizeof(value), "%s%sVK_LAYER_NVXRT_nvx", old && *old ? old : "", old && *old ? ":" : "");
        value[sizeof(value) - 1] = 0;
        set_env("VK_INSTANCE_LAYERS", value, 1);
    }
    /* [FrameGeneration] KernelCache: the translated kernels for this GPU generation (d4r-features.py writes it) */
    wchar_t cache[MAX_PATH];
    ini_read_section(L"FrameGeneration", L"KernelCache", L"", cache, MAX_PATH);
    if (cache[0]) {
        WideCharToMultiByte(CP_UTF8, 0, cache, -1, value, sizeof(value), NULL, NULL);
        set_env("NVXRT_CACHE", value, 0);
    }
    _snprintf(value, sizeof(value), "%s/../nvxrt.log", unix_layer);
    value[sizeof(value) - 1] = 0;
    set_env("NVXRT_LOG", value, 0);
    /* [FrameGeneration] Exact = false: texture-unit filtering, fp32 accumulation and RGBA8 storage for the hudless copy
     * and two other intermediates, read without the fp16 fix-up (r), 15-20% less GPU time (Ghost of Tsushima capture:
     * 58 dB against the exact kernels, 0.004% of pixels off by more than 2/255) */
    wchar_t exact[16];
    ini_read_section(L"FrameGeneration", L"Exact", L"false", exact, 16);
    if (ini_bool(exact) != 1) {
        set_env("NVXRT_TEX", "hw", 0);
        set_env("NVXRT_ACC", "fast", 0);
        set_env("NVXRT_SHADOW", "b,c,r", 0);
    }
    /* [FrameGeneration] Model = auto | full | lite (env D4R_FG_MODEL): NVIDIA's FG Lite needs DLSS-G >= 310.9.16; the
     * host reads D4R_DLSSG_LITE, which wins over its own dlssg_host.ini Lite. auto: Lite on RDNA3 (the kernel cache was
     * built for gfx11: about 3.3 instead of 10.9 ms per real frame at 4x), the full model on RDNA4 */
    wchar_t model[16];
    if (!GetEnvironmentVariableW(L"D4R_FG_MODEL", model, 16))
        ini_read_section(L"FrameGeneration", L"Model", L"auto", model, 16);
    int lite = !_wcsicmp(model, L"lite");
    if (_wcsicmp(model, L"lite") && _wcsicmp(model, L"full") && cache[0]) {
        wchar_t arch_path[MAX_PATH + 16], arch[16] = {0};
        _snwprintf(arch_path, MAX_PATH + 16, L"Z:%ls/arch", cache);
        arch_path[MAX_PATH + 15] = 0;
        for (wchar_t *c = arch_path; *c; c++)
            if (*c == L'/')
                *c = L'\\';
        FILE *f = _wfopen(arch_path, L"r");
        if (f) {
            if (fgetws(arch, 16, f))
                lite = !wcsncmp(arch, L"gfx11", 5);
            fclose(f);
        }
    }
    SetEnvironmentVariableW(L"D4R_DLSSG_LITE", lite ? L"1" : L"0");
    SetEnvironmentVariableW(L"D4R_DLSSG_ENABLED", L"1");
    logf_("frame generation: DLSS-G layer enabled from %s (%s kernels, %s model)", unix_layer,
          ini_bool(exact) == 1 ? "exact" : "fast", lite ? "Lite" : "full");
    HeapFree(GetProcessHeap(), 0, unix_layer);
}

/* ---------------------------------------------------------------- FSR Ray Regeneration */

/* [RayReconstruction] Backend = fsr runs AMD's denoiser, whose FP8 matrix shaders need dxil-spirv's RDNA 3 emulation
 * (and enable d4r's vkd3d built-in replacements of its slowest layers): DXIL_SPIRV_CONFIG=wmma_rdna3_workaround,
 * read by vkd3d-proton through GetEnvironmentVariableA after this runs, so only when the game creates its device. The
 * patched OptiScaler's menu can switch Ray Reconstruction to FSR RR later in the game, so it is also set whenever AMD's
 * denoiser is installed (d4r\amd_fidelityfx_denoiser_dx12.dll or [RayReconstruction] FsrDenoiser). A value already in
 * the environment wins. */
/* ---------------------------------------------------------------- experimental: one 64-bit game value */

/* D4R_BOOT_PATCH_U64=VALUE:BITS (hex): a thread waits for VALUE to appear in the game's committed read-write memory,
 * ORs BITS into every 8-byte-aligned copy (only when there are 1 to 16 of them), and checks again for 30 seconds in
 * case the game recomputes it. Diagnostics for per-game feature flags (Crimson Desert's "Graphics features value",
 * where 0x80000 is AMD FSR Ray Regeneration). Memory is read and written through Read/WriteProcessMemory, so a page
 * that goes away during the scan fails the call instead of faulting. Results go to d4r\d4r_boot.log. */
static unsigned long long g_patchValue, g_patchBits;

static void patch_log(const char *fmt, ...)
{
    wchar_t path[MAX_PATH + 32];
    _snwprintf(path, MAX_PATH + 32, L"%ls\\d4r\\d4r_boot.log", g_dir);
    path[MAX_PATH + 31] = 0;
    FILE *f = _wfopen(path, L"a");
    if (!f)
        return;
    va_list args;
    va_start(args, fmt);
    vfprintf(f, fmt, args);
    va_end(args);
    fputc('\n', f);
    fclose(f);
}

static int patch_scan(int write)
{
    static unsigned char buffer[1 << 20];
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    unsigned char *at = (unsigned char *)si.lpMinimumApplicationAddress;
    const unsigned long long patched = g_patchValue | g_patchBits;
    int hits = 0;
    MEMORY_BASIC_INFORMATION mbi;
    while (at < (unsigned char *)si.lpMaximumApplicationAddress && VirtualQuery(at, &mbi, sizeof(mbi)) == sizeof(mbi)) {
        unsigned char *next = (unsigned char *)mbi.BaseAddress + mbi.RegionSize;
        const DWORD p = mbi.Protect;
        /* the region holding this scan's own buffer is skipped: a copy read into it would count again */
        const int ownBuffer = buffer >= (unsigned char *)mbi.BaseAddress && buffer < next;
        if (mbi.State == MEM_COMMIT && !(p & (PAGE_GUARD | PAGE_NOACCESS)) && (p & (PAGE_READWRITE | PAGE_WRITECOPY)) &&
            !ownBuffer) {
            for (SIZE_T off = 0; off < mbi.RegionSize; off += sizeof(buffer)) {
                SIZE_T want = mbi.RegionSize - off < sizeof(buffer) ? mbi.RegionSize - off : sizeof(buffer), got = 0;
                unsigned char *src = (unsigned char *)mbi.BaseAddress + off;
                if (!ReadProcessMemory(GetCurrentProcess(), src, buffer, want, &got))
                    continue;
                for (SIZE_T i = 0; i + 8 <= got; i += 8) {
                    unsigned long long v;
                    memcpy(&v, buffer + i, 8);
                    if (v != g_patchValue)
                        continue;
                    ++hits;
                    if (write)
                        WriteProcessMemory(GetCurrentProcess(), src + i, &patched, 8, NULL);
                }
            }
        }
        at = next;
    }
    return hits;
}

static DWORD WINAPI patch_thread(LPVOID unused)
{
    (void)unused;
    int patchedAt = -1;
    for (int second = 0; second < 300; ++second) {
        Sleep(1000);
        const int hits = patch_scan(0);
        if (hits == 0) {
            if (patchedAt >= 0 && second - patchedAt >= 30)
                break;
            continue;
        }
        if (hits > 16) {
            patch_log("patch: %d copies of 0x%016llx at %d s; not patching", hits, g_patchValue, second);
            break;
        }
        patch_scan(1);
        patch_log("patch: %d copies of 0x%016llx at %d s set to 0x%016llx", hits, g_patchValue, second,
                  g_patchValue | g_patchBits);
        patchedAt = second;
    }
    patch_log("patch: watcher finished");
    return 0;
}

static void setup_patch(void)
{
    wchar_t spec[96];
    if (!GetEnvironmentVariableW(L"D4R_BOOT_PATCH_U64", spec, 96))
        return;
    wchar_t *colon = wcschr(spec, L':');
    if (!colon)
        return;
    *colon = 0;
    g_patchValue = wcstoull(spec, NULL, 16);
    g_patchBits = wcstoull(colon + 1, NULL, 16);
    if (!g_patchValue || !g_patchBits)
        return;
    logf_("patch: watching for 0x%016llx, setting 0x%llx", g_patchValue, g_patchBits);
    HANDLE thread = CreateThread(NULL, 0, patch_thread, NULL, 0, NULL);
    if (thread)
        CloseHandle(thread);
}

/* [Compat] SteamOverlay = auto | on | off (env D4R_STEAM_OVERLAY): the Steam overlay's Vulkan layer can block the
 * game's present for good waiting on the overlay process (gameoverlayui): MH Wilds and RE Requiem froze in
 * vkQueuePresentKHR -> recvmsg on its socket, also with the overlay switched off for a non-Steam shortcut. auto turns
 * the layer off in RE Engine games (re_chunk_000.pak beside the executable), off turns it off in every game; Shift+Tab is then gone. */
static void setup_steam_overlay(void)
{
    wchar_t mode[16];
    if (!GetEnvironmentVariableW(L"D4R_STEAM_OVERLAY", mode, 16))
        ini_read_section(L"Compat", L"SteamOverlay", L"auto", mode, 16);
    if (!_wcsicmp(mode, L"on"))
        return;
    if (_wcsicmp(mode, L"off")) {
        wchar_t pak[MAX_PATH + 32], game[MAX_PATH];
        wcscpy(game, g_dir);
        if (g_plugin && GetModuleFileNameW(NULL, game, MAX_PATH)) {
            wchar_t *slash = wcsrchr(game, L'\\');
            if (slash)
                *slash = 0;
        }
        _snwprintf(pak, MAX_PATH + 32, L"%ls\\re_chunk_000.pak", game);
        pak[MAX_PATH + 31] = 0;
        if (GetFileAttributesW(pak) == INVALID_FILE_ATTRIBUTES)
            return;
    }
    wchar_t bridge[MAX_PATH + 32];
    bridge_path(bridge, MAX_PATH + 32);
    HMODULE module = LoadLibraryW(bridge);
    d4rSetEnv_fn set_env = module ? (d4rSetEnv_fn)(void *)GetProcAddress(module, "d4rSetEnv") : NULL;
    if (!set_env) {
        logf_("Steam overlay: cannot reach the Linux environment; its Vulkan layer stays on");
        return;
    }
    set_env("DISABLE_VK_LAYER_VALVE_steam_overlay_1", "1", 1);
    logf_("Steam overlay: Vulkan layer turned off (%ls; [Compat] SteamOverlay = on keeps it)",
          _wcsicmp(mode, L"off") ? L"RE Engine game" : L"SteamOverlay = off");
}

static void setup_fsr_rr(void)
{
    wchar_t backend[32];
    if (!GetEnvironmentVariableW(L"D4R_RR_BACKEND", backend, 32))
        ini_read_section(L"RayReconstruction", L"Backend", L"dlss", backend, 32);
    if (_wcsicmp(backend, L"fsr")) {
        wchar_t denoiser[MAX_PATH], path[MAX_PATH + 64];
        ini_read_section(L"RayReconstruction", L"FsrDenoiser", L"", denoiser, MAX_PATH);
        _snwprintf(path, MAX_PATH + 64, L"%ls\\d4r\\amd_fidelityfx_denoiser_dx12.dll", g_dir);
        path[MAX_PATH + 63] = 0;
        const int installed = (denoiser[0] && _wcsicmp(denoiser, L"auto")) ||
                              GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES;
        if (!installed)
            return;
        logf_("FSR RR: AMD's denoiser is installed, so Ray Reconstruction can switch to it in game");
    }
    env_default(L"DXIL_SPIRV_CONFIG", L"wmma_rdna3_workaround");
}

/* imported by name by the patched OptiScaler DLL */
/* ---------------------------------------------------------------- vkd3d-proton from d4r\vkd3d */

/* Installs outside the game folder (GE-Proton's system32\umu, which its ntdll loads as dxgi.dll when
 * WINE_OPTISCALER_NAME is set; anti-cheat games such as The Outlast Trials crash on unsigned DLLs loaded from the
 * game folder) cannot put d4r's d3d12.dll next to the executable, and Proton rewrites system32's on every launch.
 * d4r\vkd3d\d3d12core.dll and d3d12.dll are loaded here by full path instead: later loads by name (the game's
 * d3d12.dll, vkd3d-proton's d3d12core.dll, an Agility SDK D3D12Core.dll in the game folder) find them loaded. */
static void preload_vkd3d(void)
{
    static const wchar_t *const names[] = {L"d3d12core.dll", L"d3d12.dll"};
    wchar_t path[MAX_PATH + 32];
    for (int i = 0; i < 2; i++) {
        _snwprintf(path, MAX_PATH + 32, L"%ls\\d4r\\vkd3d\\%ls", g_dir, names[i]);
        path[MAX_PATH + 31] = 0;
        if (GetFileAttributesW(path) == INVALID_FILE_ATTRIBUTES)
            return;
        HMODULE loaded = GetModuleHandleW(names[i]);
        if (loaded) {
            wchar_t other[MAX_PATH];
            other[0] = 0;
            GetModuleFileNameW(loaded, other, MAX_PATH);
            logf_("vkd3d: %ls already loaded from %ls; d4r\\vkd3d not used", names[i], other);
            return;
        }
        HMODULE module = LoadLibraryW(path);
        logf_("vkd3d: d4r\\vkd3d\\%ls %s (error %lu)", names[i], module ? "loaded" : "NOT loaded",
              module ? 0ul : GetLastError());
        if (!module)
            return;
    }
}

__declspec(dllexport) int d4r_boot(void)
{
    return 1;
}

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    (void)reserved;
    if (reason != DLL_PROCESS_ATTACH)
        return TRUE;
    DisableThreadLibraryCalls(instance);
    DWORD n = GetModuleFileNameW(instance, g_dir, MAX_PATH);
    if (n && n < MAX_PATH) {
        wchar_t *slash = wcsrchr(g_dir, L'\\');
        if (slash)
            *slash = 0;
        wchar_t path[MAX_PATH + 32];
        /* the plugin's copy is inside d4r\ itself */
        slash = wcsrchr(g_dir, L'\\');
        _snwprintf(path, MAX_PATH + 32, L"%ls\\d4r.ini", g_dir);
        path[MAX_PATH + 31] = 0;
        if (slash && !_wcsicmp(slash + 1, L"d4r") && GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES) {
            g_plugin = 1;
            *slash = 0;
        }
        /* next to d4r_nvngx.log, when the d4r folder is there */
        _snwprintf(path, MAX_PATH + 32, L"%ls\\d4r", g_dir);
        path[MAX_PATH + 31] = 0;
        DWORD attributes = GetFileAttributesW(path);
        /* GE-Proton's umu loader: OptiScaler is system32\umu\dxgi.dll, and its imports are searched in system32,
         * so this DLL sits there; d4r is next to the loaded dxgi.dll */
        HMODULE dxgi = g_plugin ? NULL : GetModuleHandleW(L"dxgi.dll");
        if ((attributes == INVALID_FILE_ATTRIBUTES || !(attributes & FILE_ATTRIBUTE_DIRECTORY)) && dxgi) {
            wchar_t other[MAX_PATH];
            DWORD m = GetModuleFileNameW(dxgi, other, MAX_PATH);
            wchar_t *end = m && m < MAX_PATH ? wcsrchr(other, L'\\') : NULL;
            if (end) {
                *end = 0;
                _snwprintf(path, MAX_PATH + 32, L"%ls\\d4r", other);
                path[MAX_PATH + 31] = 0;
                attributes = GetFileAttributesW(path);
                if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY))
                    wcscpy(g_dir, other);
            }
        }
        if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY)) {
            wcscat(path, L"\\d4r_boot.log");
            g_log = _wfopen(path, L"w");
        }
    }
    setup();
    setup_dlssg();
    setup_steam_overlay();
    setup_fsr_rr();
    setup_patch();
    preload_vkd3d();
    if (g_log) {
        fclose(g_log);
        g_log = NULL;
    }
    return TRUE;
}
