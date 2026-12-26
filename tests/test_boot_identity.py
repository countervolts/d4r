"""d4r_boot.dll (the in-process NVIDIA identity), the PE import injection that loads it before OptiScaler, and how the
plugin (d4r.asi) loads it and finds the CUDA bridge."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from pe_add_import import add_import, import_names  # noqa: E402
from shim_source import definition_body  # noqa: E402

MINGW = shutil.which('x86_64-w64-mingw32-gcc')
OBJDUMP = shutil.which('x86_64-w64-mingw32-objdump') or 'objdump'   # MinGW-w64 on Windows has no prefixed one


def imports(path):
    out = subprocess.run([OBJDUMP, '-p', str(path)], text=True, capture_output=True,
                         check=True).stdout
    return re.findall(r'DLL Name: (\S+)', out)


@unittest.skipUnless(MINGW, 'x86_64-w64-mingw32-gcc not installed')
class BootIdentityTests(unittest.TestCase):
    def test_import_is_first_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            dll = Path(directory) / 'opti.dll'
            subprocess.run([MINGW, '-shared', '-x', 'c', '-o', str(dll), '-'], check=True, text=True,
                           input='#include <windows.h>\n__declspec(dllexport) int f(void) '
                                 '{ return (int)(INT_PTR)GetModuleHandleA(0); }\n')
            before = imports(dll)
            data, changed = add_import(dll.read_bytes(), 'd4r_boot.dll', 'd4r_boot')
            self.assertTrue(changed)
            out = Path(directory) / 'dxgi.dll'
            out.write_bytes(data)
            self.assertEqual(import_names(data), ['d4r_boot.dll'] + before)
            again, changed = add_import(data, 'd4r_boot.dll', 'd4r_boot')
            self.assertFalse(changed)
            self.assertEqual(again, data)

    def test_not_a_pe(self):
        with self.assertRaises(ValueError):
            add_import(b'fixture', 'd4r_boot.dll', 'd4r_boot')

    def test_boot_dll_builds_and_exports_its_import(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'd4r_boot.dll'
            subprocess.run([MINGW, '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-shared', '-municode',
                            str(ROOT / 'tools/d4r_boot.c'), '-o', str(out)], check=True)
            dump = subprocess.run([OBJDUMP, '-p', str(out)], text=True, capture_output=True,
                                  check=True).stdout
            self.assertRegex(dump, r'(?m)\+base\[\s*1\]\s+\w+\s+d4r_boot$')
            # only modules every Windows/Wine process has; needs a UCRT compiler, as the releases use (Ubuntu's is not one)
            macros = subprocess.run([MINGW, '-dM', '-E', '-include', 'stdio.h', '-x', 'c', '-'], input='', text=True,
                                    capture_output=True, check=True).stdout
            if '#define _UCRT' not in macros:
                return
            self.assertLessEqual({n.lower() for n in imports(out)} - {'kernel32.dll', 'user32.dll'},
                                 {n.lower() for n in imports(out) if n.lower().startswith('api-ms-win-crt-')})

    def test_release_ini_documents_identity(self):
        text = (ROOT / 'packaging/d4r.ini').read_text()
        self.assertIn('[Identity]', text)
        self.assertRegex(text, r'(?m)^SpoofGpu = auto$')
        self.assertRegex(text, r'(?m)^GpuArch = auto$')


class PluginLoadTests(unittest.TestCase):
    def test_the_plugin_loads_its_own_boot_dll_under_wine(self):
        shim = (ROOT / 'tools/d4r_nvngx_shim.cpp').read_text()
        body = definition_body(shim, 'void InitializeASI(')
        # OptiScaler also loads its plugins in launchers and crash reporters: those are left alone
        filtered, wine, boot = (body.index(text) for text in (
            'if (!d4r_asi_game_process(exe)) return;', '"wine_get_version") != nullptr', r'asi_directory() + L"\\d4r\\d4r_boot.dll"'))
        self.assertLess(filtered, wine)
        self.assertLess(wine, boot)
        self.assertIn('LoadLibraryW(boot.c_str())', body[boot:])

    def test_the_plugin_finds_the_denoiser_in_its_d4r_folder(self):
        # d4r.asi is one folder above nvngx_dlssd.dll: without this Ray Reconstruction is reported as unavailable
        shim = (ROOT / 'tools/d4r_nvngx_shim.cpp').read_text()
        body = definition_body(shim, 'static bool load_denoiser_library(')
        config, beside, fallback, path = (body.index(text) for text in (
            'ensure_portable_config();', r'!file_exists(directory + L"\\nvngx_dlssd.dll") && !g_portable.dir.empty()',
            'directory = g_portable.dir;', r'g.denoiserPath = directory + L"\\nvngx_dlssd.dll"'))
        self.assertTrue(config < beside < fallback < path)
        # and it does not take that file for one the game ships
        native = (ROOT / 'tools/d4r_nvngx_shim_native.cpp').read_text()
        self.assertIn(r'identify(g_portable.dir + L"\\nvngx_dlssd.dll", own)',
                      definition_body(native, 'static bool game_ships_denoiser('))

    @unittest.skipUnless(shutil.which('c++'), 'needs a C++ compiler')
    def test_shim_bridge_name(self):
        config = (ROOT / 'tools/d4r_nvngx_shim_config.cpp').read_text()
        begin = config.index('    const std::wstring elfBridge')
        end = config.index(';', config.index('portable_set(L"D4R_NVCUDA_BRIDGE"', begin)) + 1
        program = r'''
#include <cassert>
#include <string>
static struct { bool nativeWindows; } g_portable;
static bool elf;
static std::wstring chosen;
static bool file_exists(const std::wstring& path) { assert(path == L"D\\nvcuda.dll.so"); return elf; }
static void portable_set(const wchar_t*, const std::wstring& value) { chosen = value; }
static std::wstring pick(bool windows, bool present) {
    g_portable.nativeWindows = windows; elf = present;
    const std::wstring dir = L"D";
''' + config[begin:end] + r'''
    return chosen;
}
int main() {
    assert(pick(false, true) == L"D\\nvcuda.dll.so");
    assert(pick(false, false) == L"D\\nvcuda.dll");   // an install from before the new name
    assert(pick(true, true) == L"D\\nvcuda.dll" && pick(true, false) == L"D\\nvcuda.dll");
}
'''
        with tempfile.TemporaryDirectory() as directory:
            runner = Path(directory) / 'bridge-name'
            subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-x', 'c++', '-', '-o', str(runner)],
                           input=program, text=True, check=True)
            subprocess.run([str(runner)], check=True)


@unittest.skipUnless(MINGW and shutil.which('wine') and shutil.which('wineserver'), 'needs Wine and MinGW')
class BootFolderTests(unittest.TestCase):
    """The DLL in Wine, in both of its places. The identity itself is off, so no graphics driver is involved."""

    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix='d4r-boot-test-', ignore_cleanup_errors=True)
        cls.addClassCleanup(temporary.cleanup)
        cls.directory = Path(temporary.name).resolve()
        cls.env = {k: v for k, v in os.environ.items() if not k.startswith(('D4R_', 'WINE', 'DXVK_', 'VK_'))}
        cls.env.update(WINEPREFIX=str(cls.directory / 'prefix'), WINEDEBUG='-all',
                       WINEDLLOVERRIDES='mscoree,mshtml=;winemenubuilder.exe,winedbg.exe=d')
        cls.addClassCleanup(subprocess.run, ['wineserver', '-k'], env=cls.env, capture_output=True)

        def compile_c(output, *args, source='-', text=None):
            subprocess.run([MINGW, '-std=c11', '-O2', '-static', '-municode', '-x', 'c', source, '-o', str(output), *args],
                           input=text, text=True, check=True)
        cls.compile_c = staticmethod(compile_c)
        cls.boot, cls.bridge, cls.probe = (cls.directory / n for n in ('boot.dll', 'bridge.dll', 'probe.exe'))
        compile_c(cls.boot, '-shared', source=str(ROOT / 'tools/d4r_boot.c'))
        # stands in for the ELF bridge: notes beside itself what it was asked to set
        compile_c(cls.bridge, '-shared', text=r'''
#include <windows.h>
#include <stdio.h>
static HINSTANCE self;
BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved) { (void)reason; (void)reserved; self = instance; return TRUE; }
__declspec(dllexport) int WINAPI d4rSetEnv(const char *name, const char *value, int overwrite) {
    wchar_t path[MAX_PATH + 8]; (void)overwrite;
    GetModuleFileNameW(self, path, MAX_PATH); wcscat(path, L".called");
    FILE *file = _wfopen(path, L"a"); if (file) { fprintf(file, "%s=%s\n", name, value); fclose(file); }
    return 0;
}
''')
        compile_c(cls.probe, text=r'''
#include <windows.h>
int wmain(int argc, wchar_t **argv) { return argc == 2 && LoadLibraryW(argv[1]) ? 0 : 3; }
''')

    def load(self, holder, boot, bridges):
        """loads BOOT with HOLDER/d4r as the runtime; what each bridge was asked, by its name"""
        d4r = holder / 'd4r'
        (d4r / 'fg/dlssg/layer').mkdir(parents=True)
        (d4r / 'fg/dlssg/layer/nvxrt_layer.json').write_text('{}')
        (d4r / 'nvngx.dll').write_bytes(b'the shim')
        (d4r / 'd4r.ini').write_text('[Identity]\nSpoofGpu = false\n[FrameGeneration]\nBackend = dlssg\n[Compat]\nSteamOverlay = on\n')
        for name in bridges:
            shutil.copy2(self.bridge, d4r / name)
        shutil.copy2(self.boot, boot)
        result = subprocess.run(['wine', str(self.probe), 'Z:' + str(boot).replace('/', '\\')], env=self.env,
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        log = (d4r / 'd4r_boot.log').read_text()
        self.assertIn('SpoofGpu = false', log)
        return {name: (d4r / (name + '.called')).read_text() for name in bridges if (d4r / (name + '.called')).is_file()}, log

    def test_plugin_and_proxy_places(self):
        plugins = self.directory / 'game/OptiScaler/plugins'
        called, log = self.load(plugins, plugins / 'd4r/d4r_boot.dll', ('nvcuda.dll', 'nvcuda.dll.so'))
        self.assertEqual(set(called), {'nvcuda.dll.so'}, log)
        self.assertIn(f'{plugins}/d4r/fg/dlssg/layer', called['nvcuda.dll.so'])
        self.assertFalse((plugins / 'd4r/d4r_dlssg_next.dll').exists())   # d4r.asi answers what the host does not
        self.assertFalse((plugins / 'd4r/d4r').exists())

        game = self.directory / 'proxy game'
        called, log = self.load(game, game / 'd4r_boot.dll', ('nvcuda.dll.so',))
        self.assertEqual(set(called), {'nvcuda.dll.so'}, log)
        self.assertEqual((game / 'd4r/d4r_dlssg_next.dll').read_bytes(), b'the shim')

        old = self.directory / 'old game'   # updated boot DLL, the bridge still under its old name
        called, log = self.load(old, old / 'd4r_boot.dll', ('nvcuda.dll',))
        self.assertEqual(set(called), {'nvcuda.dll'}, log)

    def test_nvapi_comes_from_the_running_proton(self):
        """setup() with made-up display adapters, against a system32 and Proton folders made here"""
        base = self.directory / 'nvapi'
        for folder, layout in (('new', 'nvapi/x86_64-windows'), ('old', 'nvapi')):
            (base / folder / layout).mkdir(parents=True)
            (base / folder / layout / 'nvapi64.dll').write_bytes(f'{folder} proton'.encode())
        (base / 'none').mkdir()
        cases = {   # adapters, SpoofGpu, hidden by the launch options, PROTON_DISABLE_NVAPI, Proton's folder, in system32
            'amd': ('VEN_1002', 'auto', 0, '', 'new', ''),
            'hidden amd': ('VEN_10DE', 'auto', 1, '', 'new', ''),
            'older layout': ('VEN_1002', 'auto', 0, '', 'old', ''),
            'nt path': ('VEN_1002', 'auto', 0, '', 'nt:new', ''),
            'already there': ('VEN_1002', 'auto', 0, '', 'new', "the prefix's"),
            'nvidia': ('VEN_10DE', 'auto', 0, '', 'new', ''),
            'spoofing off': ('VEN_1002', 'false', 0, '', 'new', ''),
            'disabled': ('VEN_1002', 'auto', 0, '1', 'new', ''),
            'not disabled': ('VEN_1002', 'auto', 0, '0', 'new', ''),
            'none in proton': ('VEN_1002', 'auto', 0, '', 'none', ''),
        }
        harness, arguments = base / 'nvapi.exe', []
        for name, (vendor, spoof, hidden, disabled, proton, present) in cases.items():
            (base / name / 'system32').mkdir(parents=True)
            if present:
                (base / name / 'system32/nvapi64.dll').write_text(present)
            path = 'Z:' + str(base / proton.removeprefix('nt:')).replace('/', '\\')
            arguments += [name, vendor, spoof, str(hidden), disabled or '-', '\\??\\' + path if proton.startswith('nt:') else path]
        self.compile_c(harness, '-I', str(ROOT / 'tools'), text=r'''
#include <windows.h>
#include <stdio.h>
#include <string.h>
static wchar_t system32[MAX_PATH];
static const char *vendor;
static UINT WINAPI fake_system(wchar_t *out, UINT size) { (void)size; wcscpy(out, system32); return (UINT)wcslen(out); }
static BOOL WINAPI fake_adapters(const char *device, DWORD i, DISPLAY_DEVICEA *dd, DWORD flags) {
    (void)device; (void)flags;
    if (i) return FALSE;
    dd->StateFlags = DISPLAY_DEVICE_ACTIVE; strcpy(dd->DeviceID, vendor);
    return TRUE;
}
/* no graphics driver, and the harness's own user32 stays as it is */
static HMODULE WINAPI fake_load(const wchar_t *name) {
    return wcscmp(name, L"user32.dll") ? NULL : GetModuleHandleW(L"ntdll.dll");   /* which has no display functions */
}
#define GetSystemDirectoryW fake_system
#define EnumDisplayDevicesA fake_adapters
#define LoadLibraryW fake_load
#include "d4r_boot.c"
int wmain(int argc, wchar_t **argv) {
    static const wchar_t *const clear[] = {L"DXVK_ENABLE_NVAPI", L"DXVK_NVAPI_ALLOW_OTHER_DRIVERS", L"DXVK_NVAPI_DRIVER_VERSION",
                                           L"DXVK_NVAPI_GPU_ARCH", L"WINE_HIDE_AMD_GPU"};
    static char id[64];
    vendor = id; g_log = stdout;
    for (int n = 0; n < 8; n++) { wchar_t name[16]; _snwprintf(name, 16, L"WINEDLLDIR%d", n); SetEnvironmentVariableW(name, NULL); }
    for (wchar_t **a = argv + 1; a + 6 <= argv + argc; a += 6) {
        for (int i = 0; i < 5; i++) SetEnvironmentVariableW(clear[i], NULL);
        _snwprintf(system32, MAX_PATH, L"%ls\\system32", a[0]);
        _snprintf(id, 64, "PCI\\%ls&DEV_0000", a[1]);
        SetEnvironmentVariableW(L"D4R_SPOOF_GPU", a[2]);
        if (a[3][0] == L'1') SetEnvironmentVariableW(L"WINE_HIDE_AMD_GPU", L"1");
        SetEnvironmentVariableW(L"PROTON_DISABLE_NVAPI", a[4][0] == L'-' ? NULL : a[4]);
        SetEnvironmentVariableW(L"WINEDLLDIR3", a[5]);   /* the folders are searched in turn */
        printf("== %ls\n", a[0]);
        setup();
    }
    return 0;
}
''')
        result = subprocess.run(['wine', str(harness), *arguments], env=self.env, cwd=base, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        logs = dict(part.split('\n', 1) for part in result.stdout.replace('\r', '').split('== ')[1:])
        self.assertEqual(set(logs), set(cases))
        expected = {'amd': 'new proton', 'hidden amd': 'new proton', 'older layout': 'old proton', 'nt path': 'new proton',
                    'already there': "the prefix's", 'not disabled': 'new proton'}
        for name in cases:
            with self.subTest(name):
                # nothing else either: the staged copy got the real name
                found = {p.name: p.read_text() for p in (base / name / 'system32').iterdir()}
                self.assertEqual(found, {'nvapi64.dll': expected[name]} if name in expected else {}, logs[name])
        self.assertIn('added its own', logs['amd'])
        self.assertIn('already visible (WINE_HIDE_AMD_GPU)', logs['hidden amd'])
        self.assertIn('nothing to do', logs['nvidia'])
        self.assertNotIn('nvapi64', logs['already there'])
        self.assertIn('PROTON_DISABLE_NVAPI is set', logs['disabled'])
        self.assertIn('none in this Proton', logs['none in proton'])

    def test_plugin_puts_the_ngx_core_into_the_prefix(self):
        base = self.directory / 'ngx core'
        cases = {   # as the plugin, d4r's own core, in system32 before
            'added': (1, b'the core', None), 'already there': (1, b'the core', b"the driver's"),
            'not installed': (1, None, None), 'full release': (0, b'the core', None),
        }
        harness, arguments = base / 'ngx.exe', []
        for name, (plugin, core, present) in cases.items():
            for folder, data in (('system32', present), ('plugins/d4r/ngx', core)):
                (base / name / folder).mkdir(parents=True)
                if data:
                    (base / name / folder / '_nvngx.dll').write_bytes(data)
            arguments += ['Z:' + str(base / name).replace('/', '\\'), str(plugin)]
        self.compile_c(harness, '-I', str(ROOT / 'tools'), text=r'''
#include <windows.h>
#include <stdio.h>
static wchar_t system32[MAX_PATH];
static UINT WINAPI fake_system(wchar_t *out, UINT size) { (void)size; wcscpy(out, system32); return (UINT)wcslen(out); }
#define GetSystemDirectoryW fake_system
#include "d4r_boot.c"
int wmain(int argc, wchar_t **argv) {
    g_log = stdout;
    for (wchar_t **a = argv + 1; a + 2 <= argv + argc; a += 2) {
        _snwprintf(system32, MAX_PATH, L"%ls\\system32", a[0]);
        _snwprintf(g_dir, MAX_PATH, L"%ls\\plugins", a[0]);
        g_plugin = a[1][0] == L'1';
        printf("== %ls\n", a[0]);
        ensure_ngx_core();
        ensure_ngx_core();   /* the next start: nothing to do */
    }
    return 0;
}
''')
        result = subprocess.run(['wine', str(harness), *arguments], env=self.env, cwd=base, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        logs = {p.split('\n', 1)[0].rsplit('\\', 1)[-1]: p for p in result.stdout.replace('\r', '').split('== ')[1:]}
        expected = {'added': b'the core', 'already there': b"the driver's"}
        for name in cases:
            with self.subTest(name):
                found = {p.name: p.read_bytes() for p in (base / name / 'system32').iterdir()}
                self.assertEqual(found, {'_nvngx.dll': expected[name]} if name in expected else {}, logs[name])
                note = base / name / 'plugins/d4r/prefix-files.txt'
                self.assertEqual(note.is_file(), name == 'added')
        # uninstall.sh reads the path on the Linux side
        noted = (base / 'added/plugins/d4r/prefix-files.txt').read_text().splitlines()
        self.assertEqual([Path(line).resolve() for line in noted], [base / 'added/system32/_nvngx.dll'])
        self.assertEqual(logs['added'].count('added d4r'), 1)
        self.assertIn('run install.sh again', logs['not installed'])

    def test_nvapi_is_staged_before_it_gets_its_name(self):
        """a second process of the game must never load half a file"""
        body = definition_body((ROOT / 'tools/d4r_boot.c').read_text(), 'static void ensure_nvapi(')
        copy, rename = body.index('CopyFileW(source, staged'), body.index('MoveFileExW(staged, target')
        self.assertLess(copy, rename)
        self.assertNotIn('CopyFileW(source, target', body)
        self.assertIn('GetCurrentProcessId()', body[:copy])   # each process has a staged file of its own


if __name__ == '__main__':
    unittest.main()
