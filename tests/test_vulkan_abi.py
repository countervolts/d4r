"""Lock down the x64 NGX Vulkan resource ABI used by game-owned descriptors."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from platform_support import WINDOWS

ROOT = Path(__file__).resolve().parents[1]


class VulkanAbiTests(unittest.TestCase):
    def test_x64_resource_layout_on_host_and_windows(self):
        code = r'''
#include <cstddef>
#include "d4r_vulkan_ngx.h"
static_assert(sizeof(void*) == 8);
// NVIDIA nvsdk_ngx_defs_vk.h x64 ABI: union + enum + bool.
static_assert(sizeof(NgxVkImage) == 48);
static_assert(offsetof(NgxVkImage, view) == 0);
static_assert(offsetof(NgxVkImage, image) == 8);
static_assert(offsetof(NgxVkImage, range) == 16);
static_assert(offsetof(NgxVkImage, format) == 36);
static_assert(offsetof(NgxVkImage, width) == 40);
static_assert(offsetof(NgxVkImage, height) == 44);
static_assert(sizeof(NgxVkResource) == 56);
static_assert(offsetof(NgxVkResource, resource) == 0);
static_assert(offsetof(NgxVkResource, type) == 48);
static_assert(offsetof(NgxVkResource, readWrite) == 52);
'''
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / 'abi.cpp'
            source.write_text(code)
            include = directory / 'include'
            if WINDOWS:   # the Vulkan SDK's headers (no /usr/include to borrow them from)
                if not os.environ.get('VULKAN_SDK'):
                    self.skipTest('needs the Vulkan SDK (VULKAN_SDK)')
                include = Path(os.environ['VULKAN_SDK']) / 'Include'
            else:
                include.mkdir()
                (include / 'vulkan').symlink_to('/usr/include/vulkan', target_is_directory=True)
                (include / 'vk_video').symlink_to('/usr/include/vk_video', target_is_directory=True)
            for compiler in ('c++', 'x86_64-w64-mingw32-g++'):
                with self.subTest(compiler=compiler):
                    if not shutil.which(compiler):
                        continue
                    subprocess.run([compiler, '-std=c++20', '-Wall', '-Wextra', '-Werror',
                                    '-I', str(ROOT / 'tools'), '-I', str(include),
                                    '-c', str(source), '-o', str(directory / 'abi.o')],
                                   check=True, capture_output=True, text=True)

    def test_devices_older_than_the_core_names(self):
        """A game's Vulkan 1.0 / 1.1 device resolves only the KHR names of what 1.1 and 1.2 made core (Red Dead Redemption 2)"""
        if not shutil.which('c++'):
            self.skipTest('needs a C++ compiler')
        include = Path(os.environ.get('VULKAN_SDK', '')) / 'Include' if WINDOWS else Path('/usr/include')
        if not (include / 'vulkan/vulkan.h').is_file():
            self.skipTest('needs the Vulkan headers')
        code = r'''
#undef NDEBUG
#include <cassert>
#include <cstring>
#include <string>
#include "engine/vk_dispatch.h"
static bool core, khr, base;   // what the device resolves
static void khrName() {}
static void coreName() {}
static PFN_vkVoidFunction find(const char* name)
{
    const std::string n = name;
    const bool extension = n.size() > 3 && n.substr(n.size() - 3) == "KHR";
    const std::string plain = extension ? n.substr(0, n.size() - 3) : n;
    const bool promoted = plain == "vkGetPhysicalDeviceProperties2" || plain == "vkGetBufferDeviceAddress" || plain == "vkCmdDispatchBase";
    if (!promoted) return extension ? nullptr : coreName;
    if (plain == "vkCmdDispatchBase" && !base) return nullptr;
    return extension ? (khr ? khrName : nullptr) : core ? coreName : nullptr;
}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL deviceProc(VkDevice, const char* name) { return find(name); }
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL instanceProc(VkInstance, const char* name)
{
    if (!std::strcmp(name, "vkGetDeviceProcAddr")) return reinterpret_cast<PFN_vkVoidFunction>(deviceProc);
    return find(name);
}
template <class F> static bool is(F f, void (*g)()) { return reinterpret_cast<void (*)()>(f) == g; }
static bool load(bool c, bool k, bool b)
{
    core = c; khr = k; base = b; d4r::vkTable = {};
    return d4r::loadVulkan(instanceProc, nullptr, nullptr);
}
int main()
{
    const auto& t = d4r::vkTable;
    assert(load(true, true, true) && d4r::hasDispatchBase());
    assert(is(t.GetPhysicalDeviceProperties2, coreName) && is(t.GetBufferDeviceAddress, coreName) && is(t.CmdDispatchBase, coreName));
    assert(load(false, true, true) && d4r::hasDispatchBase());
    assert(is(t.GetPhysicalDeviceProperties2, khrName) && is(t.GetBufferDeviceAddress, khrName) && is(t.CmdDispatchBase, khrName));
    assert(load(false, true, false) && !d4r::hasDispatchBase());   // no VK_KHR_device_group: runs, without bands
    assert(!load(false, false, true));
}
'''
        with tempfile.TemporaryDirectory() as temporary:
            source, runner = Path(temporary) / 'load.cpp', Path(temporary) / 'load.exe'
            source.write_text(code, encoding='utf-8')
            headers = include
            if not WINDOWS:   # (only Vulkan's: -I /usr/include would reorder the compiler's own)
                headers = Path(temporary)
                for name in ('vulkan', 'vk_video'):
                    (headers / name).symlink_to(include / name, target_is_directory=True)
            built = subprocess.run(['c++', '-std=c++20', '-DD4R_ENGINE_VK_TABLE', '-I', str(ROOT), '-I', str(headers), str(source),
                                    str(ROOT / 'engine/vk_dispatch.cpp'), '-o', str(runner)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            ran = subprocess.run([str(runner)], capture_output=True, text=True, timeout=30)
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)

    def test_every_lookup_on_the_games_device_has_its_khr_name(self):
        for file in ('engine/vk_dispatch.cpp', 'engine/vkhip/vkhip_net.cpp', 'tools/d4r_nvngx_shim_native.cpp', 'tools/d4r_vulkan_frontend.inl'):
            text = (ROOT / file).read_text(encoding='utf-8')
            for name in ('vkGetPhysicalDeviceProperties2', 'vkGetPhysicalDeviceFeatures2', 'vkGetBufferDeviceAddress', 'vkCmdDispatchBase'):
                with self.subTest(file=file, name=name):
                    self.assertEqual(text.count(f'"{name}"'), text.count(f'"{name}KHR"'))

    def test_project_id_init_takes_both_argument_lists(self):
        """OptiScaler passed 11 arguments up to nightly-20261029 and passes 9 since, as NVIDIA's core takes them"""
        if not shutil.which('c++'):
            self.skipTest('needs a C++ compiler')
        text = (ROOT / 'tools/d4r_vulkan_frontend.inl').read_text(encoding='utf-8')
        start = text.index('D4R_EXPORT NgxResult NVSDK_NGX_VULKAN_Init_ProjectID_Ext(')
        exports = text[start:text.index('D4R_EXPORT NgxResult NVSDK_NGX_VULKAN_GetParameters(')]
        code = r'''
#include <cassert>
#include <cstdint>
#include <cstring>
#ifdef _WIN32
#define ABI
#else
#define ABI __attribute__((ms_abi))
#endif
#define D4R_EXPORT extern "C" __attribute__((noinline)) ABI
using NgxResult = unsigned; using VkInstance = void*; using VkPhysicalDevice = void*; using VkDevice = void*;
using PFN_vkGetInstanceProcAddr = void (*)(); using PFN_vkGetDeviceProcAddr = void (*)();
struct NgxFeatureCommonInfo { int unused; };
static struct { const char* id; void* device; PFN_vkGetInstanceProcAddr ip; PFN_vkGetDeviceProcAddr dp; const void* info; unsigned version; } got;
D4R_EXPORT NgxResult NVSDK_NGX_VULKAN_Init_with_ProjectID(const char* id, int, const char*, const wchar_t*, VkInstance,
    VkPhysicalDevice, VkDevice device, PFN_vkGetInstanceProcAddr ip, PFN_vkGetDeviceProcAddr dp, const NgxFeatureCommonInfo* info,
    unsigned int version)
{ got = {id, device, ip, dp, info, version}; return 1; }
''' + exports + r'''
static void instanceProc() {}
static void deviceProc() { got.version = 0; }
using New = ABI NgxResult (*)(const char*, int, const char*, const wchar_t*, void*, void*, void*, unsigned, const NgxFeatureCommonInfo*);
using Old = ABI NgxResult (*)(const char*, int, const char*, const wchar_t*, void*, void*, void*, PFN_vkGetInstanceProcAddr,
                              PFN_vkGetDeviceProcAddr, unsigned, const NgxFeatureCommonInfo*);
int main()
{
    int a, b, c; NgxFeatureCommonInfo info{};
    void* volatile any = reinterpret_cast<void*>(&NVSDK_NGX_VULKAN_Init_ProjectID);
    New now; Old before; void* p = any;
    std::memcpy(&now, &p, sizeof p); std::memcpy(&before, &p, sizeof p);
    assert(now("game", 0, "1", L"", &a, &b, &c, 0x15, &info) == 1);
    assert(!std::strcmp(got.id, "game") && got.device == &c && !got.ip && !got.dp && got.info == &info && got.version == 0x15);
    got = {};
    assert(before("game", 0, "1", L"", &a, &b, &c, instanceProc, deviceProc, 0x14, &info) == 1);
    assert(got.device == &c && got.ip == instanceProc && got.dp == deviceProc && got.info == &info && got.version == 0x14);
    got = {};
    assert(before("game", 0, "1", L"", &a, &b, &c, nullptr, nullptr, 0x14, nullptr) == 1);
    assert(!got.ip && !got.dp && !got.info && got.version == 0x14);
}
'''
        with tempfile.TemporaryDirectory() as temporary:
            source, runner = Path(temporary) / 'init.cpp', Path(temporary) / 'init.exe'
            source.write_text(code, encoding='utf-8')
            for level in ('-O0', '-O2'):
                with self.subTest(level=level):
                    built = subprocess.run(['c++', level, '-std=c++20', '-Wall', '-Wextra', str(source), '-o', str(runner)],
                                           capture_output=True, text=True)
                    self.assertEqual(built.returncode, 0, built.stderr)
                    ran = subprocess.run([str(runner)], capture_output=True, text=True, timeout=30)
                    self.assertEqual(ran.returncode, 0, ran.stderr)


if __name__ == '__main__':
    unittest.main()
