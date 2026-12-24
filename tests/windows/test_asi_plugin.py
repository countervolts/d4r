"""d4r.asi as an OptiScaler plugin: what it registers and what it hands to OptiScaler, against the plugin SDK's own
header (tools/optiscaler_plugin.h). A child process plays OptiScaler; no GPU device is created."""
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
ASI = ROOT / 'build' / 'd4r.asi'
HOST = ROOT / 'fg' / 'dlssg' / 'host' / 'build' / 'nvngx.dll_dlssg_host.dll'
DLSS, DLSSG, DLSSD = 4, 5, 6   # OptiProviderKind

# what stock OptiScaler needs from a provider before it uses it (proxies/Nvngx_Proxy.h LoadCustom, Nvngx_RRDllProxy.h)
NEEDED = {
    DLSS: ['Init_ProjectID', 'Init_Ext', 'CreateFeature', 'EvaluateFeature', 'ReleaseFeature', 'Shutdown'],
    DLSSD: ['Init_Ext', 'CreateFeature', 'EvaluateFeature', 'ReleaseFeature', 'Shutdown1', 'PopulateParameters_Impl'],
    DLSSG: ['Init_Ext', 'CreateFeature', 'EvaluateFeature', 'ReleaseFeature', 'Shutdown1', 'PopulateParameters_Impl'],
}


def api_functions():
    """The function pointers of OptiPluginApi, in the header's order"""
    text = (ROOT / 'tools/optiscaler_plugin.h').read_text(encoding='utf-8')
    body = text[text.index('typedef struct OptiPluginApi'):text.index('} OptiPluginApi;')]
    return re.findall(r'^\s*\w+ \(\*(\w+)\)\(', body, re.MULTILINE)


def child(folder, settings):
    """Runs in a process of its own: load d4r.asi from FOLDER, answer its calls as OptiScaler would, report as JSON"""
    names = api_functions()
    void_p, get_proc_t = ctypes.c_void_p, ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)
    providers, tabs, log = {}, [], []

    def register_provider(_plugin, name, kind, get_proc, user):
        providers[kind] = (name.decode(), get_proc_t(get_proc), user)
        return True

    def register_tab(_plugin, name, _description, _draw, _user):
        tabs.append(name.decode())
        return True

    def get_string(_plugin, key, buffer, size, default):
        value = settings.get(key.decode())
        data = (value.encode() if value is not None else default or b'')[:size - 1] + b'\0'
        ctypes.memmove(buffer, data, len(data))
        return value is not None

    b, s, p = ctypes.c_bool, ctypes.c_char_p, void_p
    implemented = {
        'RegisterProvider': ctypes.CFUNCTYPE(b, p, s, ctypes.c_int, p, p)(register_provider),
        'RegisterTab': ctypes.CFUNCTYPE(b, p, s, s, p, p)(register_tab),
        'GetString': ctypes.CFUNCTYPE(b, p, s, p, ctypes.c_size_t, s)(get_string),
        'Log': ctypes.CFUNCTYPE(None, p, ctypes.c_int, s)(lambda _plugin, _level, text: log.append(text.decode())),
    }

    class Api(ctypes.Structure):
        _fields_ = [('size', ctypes.c_uint32), ('version', ctypes.c_uint32)] + [(n, void_p) for n in names]

    api = Api(size=ctypes.sizeof(Api), version=3)
    for name, function in implemented.items():
        setattr(api, name, ctypes.cast(function, void_p).value)

    asi = ctypes.WinDLL(str(Path(folder) / 'd4r.asi'))
    init = asi.OptiPluginInit
    init.restype, init.argtypes = ctypes.c_bool, [ctypes.POINTER(Api), void_p]
    accepted = init(ctypes.byref(api), 0x1234)

    def proc(kind, name):
        _, function, user = providers[kind]
        return function(user, name.encode()) or 0

    kernel32 = ctypes.WinDLL('kernel32')
    kernel32.GetProcAddress.restype, kernel32.GetProcAddress.argtypes = void_p, [void_p, s]
    exported = lambda name: kernel32.GetProcAddress(asi._handle, name.encode()) or 0

    # an NVSDK_NGX_Parameter as MSVC lays it out (dlssg_host.cpp has the table): only the int and unsigned setters
    values = {}
    unused = ctypes.CFUNCTYPE(ctypes.c_uint)(lambda: 0xBAD00010)
    set_int = ctypes.CFUNCTYPE(None, p, s, ctypes.c_int)(lambda _self, key, value: values.__setitem__(key.decode(), value))
    table = (void_p * 17)(*[ctypes.cast(unused, void_p).value] * 17)
    table[3] = table[4] = ctypes.cast(set_int, void_p).value
    parameters = (void_p * 1)(ctypes.addressof(table))

    def populate(kind):
        function = proc(kind, 'NVSDK_NGX_D3D12_PopulateParameters_Impl')
        return ctypes.CFUNCTYPE(ctypes.c_uint, p)(function)(ctypes.addressof(parameters)) if function else None

    report = {
        'accepted': accepted, 'tabs': tabs, 'log': log,
        'providers': {str(k): v[0] for k, v in providers.items()},
        'missing': [f'{k}:{n}' for k in providers for n in NEEDED[k] if not proc(k, 'NVSDK_NGX_D3D12_' + n)],
        'sr_init_is_core': proc(DLSS, 'NVSDK_NGX_D3D12_Init_Ext') == exported('NVSDK_NGX_D3D12_Init_Ext'),
        'rr_init_is_core': [n for n in ('D3D12_Init_Ext', 'VULKAN_Init_Ext', 'VULKAN_Init_Ext2')
                            if proc(DLSSD, 'NVSDK_NGX_' + n) == exported('NVSDK_NGX_' + n)],
        'rr_create_is_core': proc(DLSSD, 'NVSDK_NGX_D3D12_CreateFeature') == exported('NVSDK_NGX_D3D12_CreateFeature'),
        'd3d11_exported': bool(exported('NVSDK_NGX_D3D11_CreateFeature')),
        'd3d11_offered': bool(proc(DLSS, 'NVSDK_NGX_D3D11_CreateFeature')),
        'unknown': proc(DLSS, 'NVSDK_NGX_D3D12_NoSuchFunction'),
    }
    report['rr_populate'] = [populate(DLSSD), dict(values)]
    if DLSSG in providers:
        values.clear()
        report['fg_populate'] = [populate(DLSSG), dict(values)]
    print('REPORT ' + json.dumps(report), flush=True)
    os._exit(0)   # the DLLs' worker threads are not part of the test


@unittest.skipUnless(os.name == 'nt' and ASI.is_file(), 'needs Windows and build/d4r.asi')
class AsiPluginTests(unittest.TestCase):
    def run_plugin(self, settings=None, host=False, old_install=False, env=None):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        game = Path(self.temp.name) / 'Game [1]'
        self.plugins = game / 'OptiScaler' / 'plugins'
        (self.plugins / 'd4r').mkdir(parents=True)
        shutil.copy2(ASI, self.plugins / 'd4r.asi')
        (self.plugins / 'd4r' / 'd4r.ini').write_text('[FrameGeneration]\nMultiFrameCountMax = 3\n')
        # The game's exe is the interpreter's copy: the DLSS-G host looks for an older install beside the exe
        base = Path(sys.base_prefix)
        for name in ('python.exe', 'python3.dll', *(p.name for p in base.glob('python3??.dll')),
                     *(p.name for p in base.glob('vcruntime*.dll'))):
            shutil.copy2(base / name, game / name)
        if host:
            folder = self.plugins / 'd4r' / 'fg' / 'dlssg'
            folder.mkdir(parents=True)
            shutil.copy2(HOST, folder / HOST.name)
        if old_install:
            (game / 'd4r').mkdir()
            shutil.copy2(ASI, game / 'd4r' / 'd4r_dlssg_next.dll')
            (game / 'd4r' / 'd4r.ini').write_text('[FrameGeneration]\nMultiFrameCountMax = 1\n')
        clean = {k: v for k, v in os.environ.items() if not k.startswith(('D4R_', 'PYTHON'))}
        clean.update(LOCALAPPDATA=self.temp.name, PYTHONHOME=str(base), **(env or {}))
        result = subprocess.run([str(game / 'python.exe'), '-B', str(Path(__file__).resolve()), str(self.plugins),
                                 json.dumps(settings or {})], env=clean, capture_output=True, text=True, timeout=60)
        report = next((l for l in result.stdout.splitlines() if l.startswith('REPORT ')), None)
        self.assertIsNotNone(report, f'exit {result.returncode}\n{result.stdout}\n{result.stderr}')
        return json.loads(report[7:])

    def test_registers_upscaler_and_ray_reconstruction(self):
        report = self.run_plugin()
        self.assertTrue(report['accepted'])
        self.assertEqual(report['tabs'], ['d4r'])
        self.assertEqual(report['providers'], {str(DLSS): 'd4r', str(DLSSD): 'd4r'})
        self.assertEqual(report['missing'], [])
        self.assertEqual(report['unknown'], 0)

    def test_ray_reconstruction_init_does_not_read_the_parameter_map_as_feature_info(self):
        report = self.run_plugin()
        self.assertTrue(report['sr_init_is_core'])
        self.assertEqual(report['rr_init_is_core'], [])   # nvngx_dlssd.dll's signature, not the NGX core's
        self.assertTrue(report['rr_create_is_core'])

    def test_d3d11_games_take_the_d3d12_interop_on_native_windows(self):
        report = self.run_plugin()
        self.assertTrue(report['d3d11_exported'])
        self.assertFalse(report['d3d11_offered'])

    def test_ray_reconstruction_switched_off_is_reported_to_the_game(self):
        code, values = self.run_plugin(env={'D4R_RR_ENABLE': '0'})['rr_populate']
        self.assertEqual(code, 1)
        self.assertEqual(values['SuperSamplingDenoising.Available'], 0)
        # not initialised yet: no answer, so OptiScaler's own stands
        self.assertEqual(self.run_plugin()['rr_populate'], [1, {}])

    @unittest.skipUnless(HOST.is_file(), 'needs fg/dlssg/host/build')
    def test_frame_generation_host_ignores_an_older_install(self):
        report = self.run_plugin(host=True, old_install=True)
        self.assertEqual(report['providers'][str(DLSSG)], 'd4r')
        self.assertEqual(report['missing'], [])
        log = (self.plugins / 'd4r' / 'fg' / 'dlssg' / 'dlssg_host.log').read_text(errors='replace')
        self.assertIn('standalone (no next core)', log)
        self.assertNotIn('d4r_dlssg_next.dll', log)
        self.assertIn('OptiScaler\\plugins\\d4r\\fg\\dlssg\\..\\..\\d4r.ini', log)


if __name__ == '__main__':
    if len(sys.argv) == 3 and Path(sys.argv[1]).is_dir():
        child(sys.argv[1], json.loads(sys.argv[2]))
    unittest.main()
