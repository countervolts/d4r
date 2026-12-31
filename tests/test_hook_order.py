"""Hooks other threads can run into while they are installed: a hook must know the original before anything leads to it.

Both programs let "the game" call in from inside VirtualProtect, which both installers call right after each change."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MINGW = shutil.which('x86_64-w64-mingw32-gcc')

# the parts of Windows and D3D12 that d4r_d3d12_submit.h uses; the interfaces have the real ones' slot numbers
D3D12 = r'''
#pragma once
#include <cstdint>
#include <cstring>
#define STDMETHODCALLTYPE
#define SUCCEEDED(hr) ((hr) >= 0)
#define FAILED(hr) ((hr) < 0)
#undef __uuidof
#define __uuidof(type) type##_id
#define IID_PPV_ARGS(out) GUID{}, reinterpret_cast<void**>(&*(out))
using HRESULT = int; using ULONG = unsigned; using UINT = unsigned; using DWORD = unsigned; using HANDLE = void*;
struct GUID { unsigned a = 0; unsigned short b = 0, c = 0; unsigned char d[8] = {}; };
using REFIID = const GUID&;
inline bool operator==(REFIID x, REFIID y) { return !std::memcmp(&x, &y, sizeof(GUID)); }
constexpr HRESULT S_OK = 0, E_POINTER = -1, E_NOINTERFACE = -2, E_FAIL = -3;
constexpr DWORD PAGE_READWRITE = 4, PAGE_READONLY = 2, PAGE_EXECUTE_READWRITE = 0x40;
struct MEMORY_BASIC_INFORMATION { DWORD Protect; };
bool VirtualProtect(void*, size_t, DWORD, DWORD*);
size_t VirtualQuery(const void*, MEMORY_BASIC_INFORMATION*, size_t);
inline HANDLE GetCurrentProcess() { return nullptr; }
inline void FlushInstructionCache(HANDLE, const void*, size_t) {}

constexpr GUID IUnknown_id{1};
struct IUnknown {
    ULONG references = 1;
    virtual HRESULT QueryInterface(REFIID, void**) { return E_NOINTERFACE; }
    virtual ULONG AddRef() { return ++references; }
    virtual ULONG Release() { return --references; }   // the test's objects live until it ends
};
struct ID3D12Object : IUnknown {
    IUnknown* data = nullptr;
    virtual HRESULT GetPrivateData(REFIID, UINT* bytes, void* out) {
        if (!data) return E_FAIL;
        *bytes = sizeof(data);
        if (out) { data->AddRef(); std::memcpy(out, &data, sizeof(data)); }
        return S_OK;
    }
    virtual HRESULT SetPrivateData(REFIID, UINT, const void*) { return E_FAIL; }
    virtual HRESULT SetPrivateDataInterface(REFIID, IUnknown* value) { value->AddRef(); data = value; return S_OK; }
    virtual HRESULT SetName(const wchar_t*) { return S_OK; }
};
struct ID3D12Device;
struct ID3D12DeviceChild : ID3D12Object {
    virtual HRESULT GetDevice(REFIID, void**);
};
struct ID3D12Fence : ID3D12DeviceChild {};
struct ID3D12CommandAllocator : ID3D12DeviceChild {};
struct ID3D12PipelineState;
struct ID3D12CommandList : ID3D12DeviceChild { virtual int GetType() { return 0; } };
struct ID3D12GraphicsCommandList : ID3D12CommandList {
    virtual HRESULT Close() { return S_OK; }
    virtual HRESULT Reset(ID3D12CommandAllocator*, ID3D12PipelineState*);
};
struct ID3D12CommandQueue : ID3D12DeviceChild {
    virtual void UpdateTileMappings() {}
    virtual void CopyTileMappings() {}
    virtual void ExecuteCommandLists(UINT, ID3D12CommandList* const*);
    virtual HRESULT Signal(ID3D12Fence*, uint64_t) { return S_OK; }
    virtual HRESULT GetTimestampFrequency(uint64_t* out) { *out = 1; return S_OK; }
};
enum { D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FENCE_FLAG_NONE };
struct D3D12_COMMAND_QUEUE_DESC { int Type; };
struct ID3D12Device : ID3D12Object {
    HRESULT CreateCommandQueue(const D3D12_COMMAND_QUEUE_DESC*, REFIID, void**);
    HRESULT CreateCommandAllocator(int, REFIID, void** out) { *out = new ID3D12CommandAllocator; return S_OK; }
    HRESULT CreateCommandList(UINT, int, ID3D12CommandAllocator*, ID3D12PipelineState*, REFIID, void**);
    HRESULT CreateFence(uint64_t, int, REFIID, void** out) { *out = new ID3D12Fence; return S_OK; }
};
'''
CLIENT = r'''
#pragma once
namespace Microsoft::WRL {
template <typename T> class ComPtr {
public:
    ComPtr() = default;
    ComPtr(const ComPtr& other) : p_(other.p_) { if (p_) p_->AddRef(); }
    ComPtr& operator=(ComPtr other) { T* p = p_; p_ = other.p_; other.p_ = p; return *this; }
    ~ComPtr() { if (p_) p_->Release(); }
    T* Get() const { return p_; }
    T* operator->() const { return p_; }
    explicit operator bool() const { return p_ != nullptr; }
    T** operator&() { return &p_; }
    T** GetAddressOf() { return &p_; }
private:
    T* p_ = nullptr;
};
}
'''


class SubmissionHookTests(unittest.TestCase):
    def test_the_game_draws_while_the_hooks_are_installed(self):
        program = r'''
#include "d4r_d3d12_submit.h"
#undef NDEBUG
#include <cassert>
#include <cstdio>
static unsigned executed, wasReset, calls, failing;
static bool drawing = true, privateTable;
static ID3D12Device* device = new ID3D12Device;
static ID3D12CommandQueue* queue;
static ID3D12GraphicsCommandList* list;
HRESULT ID3D12DeviceChild::GetDevice(REFIID, void** out) { *out = device; device->AddRef(); return S_OK; }
void ID3D12CommandQueue::ExecuteCommandLists(UINT, ID3D12CommandList* const*) { ++executed; }
HRESULT ID3D12GraphicsCommandList::Reset(ID3D12CommandAllocator*, ID3D12PipelineState*) { ++wasReset; return S_OK; }

// one writable table for every object of a class, as in D3D12's runtime
template <typename T, size_t N> static T* made(void* (&table)[N]) {
    T* object = new T;
    void**& own = *reinterpret_cast<void***>(object);
    if (!table[0]) std::memcpy(table, own, sizeof(table));
    own = table;
    return object;
}
static void* queues[13];
static void* lists[11];
HRESULT ID3D12Device::CreateCommandQueue(const D3D12_COMMAND_QUEUE_DESC*, REFIID, void** out) {
    *out = made<ID3D12CommandQueue>(queues); return S_OK;
}
HRESULT ID3D12Device::CreateCommandList(UINT, int, ID3D12CommandAllocator*, ID3D12PipelineState*, REFIID, void** out) {
    *out = made<ID3D12GraphicsCommandList>(lists); return S_OK;
}

// the game's own threads go on: every call has to reach D3D12, once
static void draw() {
    const unsigned e = executed, r = wasReset;
    ID3D12CommandList* batch[] = {list};
    queue->ExecuteCommandLists(1, batch);
    assert(executed == e + 1);
    assert(list->Reset(nullptr, nullptr) == S_OK && wasReset == r + 1);
}
bool VirtualProtect(void*, size_t, DWORD wanted, DWORD* old) {
    if (++calls == failing) return false;
    *old = wanted == PAGE_READONLY ? PAGE_EXECUTE_READWRITE : PAGE_READONLY;
    if (drawing) draw();
    return true;
}
size_t VirtualQuery(const void*, MEMORY_BASIC_INFORMATION* memory, size_t size) {
    memory->Protect = privateTable ? PAGE_READWRITE : PAGE_READONLY; return size;
}

// an overlay that hooks ExecuteCommandLists as well
static d4r_submit::detail::Execute below;
static unsigned overlay;
static void STDMETHODCALLTYPE overlaid(ID3D12CommandQueue* q, UINT n, ID3D12CommandList* const* l) { ++overlay; below(q, n, l); }

int main() {
    using namespace d4r_submit;
    setvbuf(stdout, nullptr, _IONBF, 0);
    void* out;
    device->CreateCommandQueue(nullptr, GUID{}, &out); queue = static_cast<ID3D12CommandQueue*>(out);
    device->CreateCommandList(0, 0, nullptr, nullptr, GUID{}, &out); list = static_cast<ID3D12GraphicsCommandList*>(out);

    void* const reset = lists[10];

    std::puts("one patch works, the other does not");
    failing = 3;
    const char* why = nullptr;
    assert(!install(device, &why) && why && !installed());
    draw();

    std::puts("the next attempt, with an overlay over the first hook");
    below = reinterpret_cast<detail::Execute>(queues[10]);
    queues[10] = reinterpret_cast<void*>(&overlaid);
    assert(install(device) && installed());
    const unsigned before = overlay;
    draw();
    assert(overlay == before + 1);
    assert(install(device));

    std::puts("submitted and discarded recordings");
    static unsigned submitted, discarded;
    const Pending p{&submitted, [](void*, ID3D12Fence* fence, uint64_t value, uint64_t) { assert(fence && value); ++submitted; },
                    [](void*) { ++discarded; }};
    track(list, p);
    ID3D12CommandList* batch[] = {list};
    queue->ExecuteCommandLists(1, batch);
    assert(submitted == 1 && discarded == 0);
    track(list, p);
    list->Reset(nullptr, nullptr);
    assert(submitted == 1 && discarded == 1);

    std::puts("a list with a table of its own");
    drawing = false;
    for (const bool heap : {true, false}) {
        privateTable = heap;
        void* table[11];
        std::memcpy(table, lists, sizeof(table));
        table[10] = reset;
        auto* own = new ID3D12GraphicsCommandList;
        *reinterpret_cast<void***>(own) = table;
        const unsigned d = discarded, r = wasReset;
        track(own, p);
        own->Reset(nullptr, nullptr);
        assert(discarded == d + 1 && wasReset == r + 1);
    }
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in (('d3d12.h', D3D12), ('wrl/client.h', CLIENT), ('hooks.cpp', program)):
                (Path(tmp) / name).parent.mkdir(exist_ok=True)
                (Path(tmp) / name).write_text(text)
            exe = Path(tmp) / 'hooks.exe'
            subprocess.run(['c++', '-std=c++17', '-I', tmp, '-I', ROOT / 'tools', Path(tmp) / 'hooks.cpp', '-o', exe], check=True)
            result = subprocess.run([exe], cwd=tmp, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(MINGW and (os.name == 'nt' or shutil.which('wine')), 'needs MinGW, and Wine on Linux')
class BootHookTests(unittest.TestCase):
    def test_exports_are_called_while_they_are_patched(self):
        exports = r'''
#include <windows.h>
#define EXPORT __declspec(dllexport)
EXPORT BOOL WINAPI EnumDisplayDevicesA(LPCSTR d, DWORD i, PDISPLAY_DEVICEA o, DWORD f) { (void)d; (void)i; (void)o; (void)f; return 71; }
EXPORT BOOL WINAPI EnumDisplayDevicesW(LPCWSTR d, DWORD i, PDISPLAY_DEVICEW o, DWORD f) { (void)d; (void)i; (void)o; (void)f; return 72; }
EXPORT void WINAPI vkGetPhysicalDeviceProperties(void *d, unsigned *p) { (void)d; p[2] = 0x1002; }
EXPORT void WINAPI vkGetPhysicalDeviceProperties2(void *d, unsigned *p) { (void)d; p[6] = 0x1002; }
EXPORT FARPROC WINAPI vkGetInstanceProcAddr(void *i, const char *n) { (void)i; (void)n; return (FARPROC)(INT_PTR)73; }
'''
        program = r'''
#include <windows.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>
static HMODULE stand_in;
static int calls;
static void check(int ok, const char *what) { if (!ok) { printf("failed: %s\n", what); fflush(stdout); ExitProcess(1); } }
/* what another thread of the game may do at any moment */
static void game(void)
{
    unsigned p[8] = {0};
    void *f = (void *)GetProcAddress(stand_in, "EnumDisplayDevicesA");
    check(((BOOL(WINAPI *)(LPCSTR, DWORD, void *, DWORD))f)(NULL, 0, NULL, 0) == 71, "EnumDisplayDevicesA");
    f = (void *)GetProcAddress(stand_in, "EnumDisplayDevicesW");
    check(((BOOL(WINAPI *)(LPCWSTR, DWORD, void *, DWORD))f)(NULL, 0, NULL, 0) == 72, "EnumDisplayDevicesW");
    f = (void *)GetProcAddress(stand_in, "vkGetInstanceProcAddr");
    check(((INT_PTR(WINAPI *)(void *, const char *))f)(NULL, "vkCmdDraw") == 73, "vkGetInstanceProcAddr");
    f = (void *)GetProcAddress(stand_in, "vkGetPhysicalDeviceProperties");
    ((void(WINAPI *)(void *, unsigned *))f)(NULL, p);
    check(p[2] == 0x1002 || p[2] == 0x10de, "vkGetPhysicalDeviceProperties");
    f = (void *)GetProcAddress(stand_in, "vkGetPhysicalDeviceProperties2");
    ((void(WINAPI *)(void *, unsigned *))f)(NULL, p);
    check(p[6] == 0x1002 || p[6] == 0x10de, "vkGetPhysicalDeviceProperties2");
    ++calls;
}
static BOOL WINAPI protect(void *at, SIZE_T size, DWORD wanted, DWORD *old)
{
    BOOL ok = VirtualProtect(at, size, wanted, old);
    if (wanted != PAGE_READWRITE)   /* the change is made, its page is put back */
        game();
    return ok;
}
static HMODULE WINAPI load(const wchar_t *name)
{
    if (!wcscmp(name, L"user32.dll") || !wcscmp(name, L"vulkan-1.dll"))
        return stand_in;
    return wcscmp(name, L"winevulkan.dll") ? LoadLibraryW(name) : NULL;
}
static BOOL WINAPI adapters(const char *device, DWORD i, DISPLAY_DEVICEA *dd, DWORD flags)
{
    (void)device; (void)flags;
    dd->StateFlags = DISPLAY_DEVICE_ACTIVE;
    strcpy(dd->DeviceID, "PCI\\VEN_1002&DEV_0000");
    return i == 0;
}
#define VirtualProtect protect
#define LoadLibraryW load
#define EnumDisplayDevicesA adapters
#include "d4r_boot.c"
int main(void)
{
    stand_in = LoadLibraryA("exports.dll");
    check(stand_in != NULL, "exports.dll");
    SetEnvironmentVariableW(L"D4R_SPOOF_GPU", L"1");
    SetEnvironmentVariableW(L"PROTON_DISABLE_NVAPI", L"1");
    setup();
    check(calls == 5, "five exports changed");
    unsigned p[8] = {0};
    ((void(WINAPI *)(void *, unsigned *))(void *)GetProcAddress(stand_in, "vkGetPhysicalDeviceProperties"))(NULL, p);
    check(p[2] == 0x10de, "the wrapper is in place");
    return 0;
}
'''
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            for output, text, *flags in (('exports.dll', exports.replace('WINAPI EnumDisplay', 'WINAPI fake_EnumDisplay'), '-shared', 'exports.def'),
                                         ('boot.exe', program, '-I', str(ROOT / 'tools'))):
                (Path(tmp) / 'exports.def').write_text('EXPORTS\nEnumDisplayDevicesA = fake_EnumDisplayDevicesA\nEnumDisplayDevicesW = fake_EnumDisplayDevicesW\n'
                                                      'vkGetPhysicalDeviceProperties\nvkGetPhysicalDeviceProperties2\nvkGetInstanceProcAddr\n')
                source = Path(tmp) / (output + '.c')
                source.write_text(text)
                subprocess.run([MINGW, '-std=c11', '-O2', '-o', output, source.name, *flags], cwd=tmp, check=True)
            command = [str(Path(tmp) / 'boot.exe')] if os.name == 'nt' else ['wine', str(Path(tmp) / 'boot.exe')]
            result = subprocess.run(command, cwd=tmp, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
