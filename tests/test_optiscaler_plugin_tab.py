"""d4r.asi's tab in OptiScaler's menu: the built plugin is loaded by a stand-in for OptiScaler's plugin API that records
what is drawn and saved. No GPU, no NGX init. Windows only, needs build/d4r.asi (scripts/build_d4r_nvngx_shim.sh)."""
import ctypes as C
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ASI = ROOT / 'build' / 'd4r.asi'
HOST = ROOT / 'fg' / 'dlssg' / 'host' / 'build' / 'nvngx.dll_dlssg_host.dll'
P, S, B, I, F, V = C.c_void_p, C.c_char_p, C.c_bool, C.c_int32, C.c_float, None
# OptiPluginApi after size and version, in the order of tools/optiscaler_plugin.h
FIELDS = [('RegisterTab', B, P, S, S, P, P), ('Section', V, S), ('Separator', V), ('SameLine', V), ('Spacing', V),
          ('Disabled', V, B), ('ItemTooltip', V, S), ('ItemDeactivatedAfterEdit', B), ('Text', V, S), ('TextDisabled', V, S),
          ('TextColored', V, F, F, F, F, S), ('Button', B, S), ('Checkbox', B, S, C.POINTER(B)),
          ('SliderFloat', B, S, C.POINTER(F), F, F, S), ('SliderInt', B, S, C.POINTER(I), I, I, S),
          ('Combo', B, S, C.POINTER(I), C.POINTER(S), I, C.POINTER(B)), ('InputText', B, S, P, C.c_size_t),
          ('ColorEdit', B, S, P, B), ('IsMenuOpen', B), ('GetBool', B, P, S, B), ('GetInt', I, P, S, I),
          ('GetFloat', F, P, S, F), ('GetString', B, P, S, P, C.c_size_t, S), ('SetBool', V, P, S, B), ('SetInt', V, P, S, I),
          ('SetFloat', V, P, S, F), ('SetString', V, P, S, S), ('ResetValue', V, P, S), ('SaveSettings', B, P),
          ('Log', V, P, I, S), ('ReInitUpscalers', B, P), ('RegisterProvider', B, P, S, I, P, P)]


def child(asi, saved, clicks):
    """Draws the tab once per click plus once more; CLICKS: [label, new index or bool]."""
    out = {'frames': [], 'saved': dict(saved), 'reinit': 0, 'providers': [], 'provider_names': [], 'tabs': []}
    frame, click, draw = [], [None], []

    def combo(label, current, items, count, disabled):
        label = label.decode()
        frame.append(['combo', label, current[0], [items[i].decode() for i in range(count)],
                      [bool(disabled[i]) for i in range(count)] if disabled else []])
        if click[0] and click[0][0] == label:
            current[0] = click[0][1]
            return True
        return False

    def checkbox(label, value):
        frame.append(['checkbox', label.decode(), bool(value[0])])
        if click[0] and click[0][0] == label.decode():
            value[0] = click[0][1]
            return True
        return False

    def button(label):
        frame.append(['button', label.decode()])
        return bool(click[0] and click[0][0] == label.decode())

    def get_string(plugin, key, buffer, size, default):
        value = out['saved'].get(key.decode())
        C.memmove(buffer, (value.encode() if value is not None else default) + b'\0', len(value or default.decode()) + 1)
        return value is not None

    def reinit(plugin):
        out['reinit'] += 1
        return True

    own = {'RegisterTab': lambda p, n, d, fn, u: bool(out['tabs'].append(n.decode()) or draw.append(C.CFUNCTYPE(None, P)(fn))) or True,
           'Section': lambda t: frame.append(['section', t.decode()]),
           'TextDisabled': lambda t: frame.append(['text', t.decode()]),
           'ItemTooltip': lambda t: frame.append(['tooltip', t.decode()]),
           'Text': lambda t: frame.append(['text', t.decode()]), 'Button': button, 'Combo': combo, 'Checkbox': checkbox, 'GetString': get_string, 'GetFloat': lambda p, k, d: d,
           'SetString': lambda p, k, v: out['saved'].__setitem__(k.decode(), v.decode()), 'ReInitUpscalers': reinit,
           'RegisterProvider': lambda p, n, k, g, u: bool(out['provider_names'].append(n.decode()) or out['providers'].append(k)) or True}
    types = [(name, C.CFUNCTYPE(*signature)) for name, *signature in FIELDS]
    api_type = type('Api', (C.Structure,), {'_fields_': [('size', C.c_uint32), ('version', C.c_uint32), *types]})
    zero = lambda *a: 0
    api = api_type(C.sizeof(api_type), 3, *[t(own.get(n, zero if t._restype_ else lambda *a: None)) for n, t in types])
    dll = C.CDLL(asi)
    dll.OptiPluginInit.restype = B
    dll.OptiPluginInit.argtypes = [P, P]
    assert dll.OptiPluginInit(C.byref(api), None)
    get = C.windll.kernel32.GetEnvironmentVariableW

    def environment():
        values = {}
        for name in ('D4R_LOG', 'D4R_FG_MODEL', 'D4R_FG_EXACT', 'D4R_FG_MULTI_FRAME_MAX', 'D4R_DLSS_PRESET', 'D4R_ENGINE_K_LINEAR_LIGHTING',
                     'D4R_ENGINE_ROUND_HISTORY'):
            buffer = C.create_unicode_buffer(64)
            values[name] = buffer.value if get(name, buffer, 64) else None
        return values
    out['start'] = environment()
    for click[0] in [*clicks, None]:
        frame.clear()
        draw[0](None)
        out['frames'].append(json.loads(json.dumps(frame)))
    out['end'] = environment()
    print(json.dumps(out), flush=True)
    os._exit(0)


@unittest.skipUnless(sys.platform == 'win32' and ASI.is_file() and HOST.is_file(), 'needs Windows and the built plugin')
class PluginTabTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.site = 'http://127.0.0.1:1'   # nothing answers there: a test never talks to the real site
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / 'd4r' / 'fg' / 'dlssg').mkdir(parents=True)
        shutil.copy(ASI, self.tmp / 'd4r.asi')
        shutil.copy(HOST, self.tmp / 'd4r' / 'fg' / 'dlssg')
        shutil.copy(ROOT / 'packaging' / 'd4r.ini', self.tmp / 'd4r')
        (self.tmp / 'd4r' / 'nvngx.dll').write_bytes(b'')
        self.log = self.tmp / 'd4r' / 'd4r_nvngx.log'

    def draw(self, saved={}, clicks=[]):
        environment = {k: v for k, v in os.environ.items() if not k.startswith('D4R_')}
        environment['LOCALAPPDATA'] = str(self.tmp)   # where sharing keeps its ID
        environment['D4R_SHARE_URL'] = self.site
        result = subprocess.run([sys.executable, __file__, str(self.tmp / 'd4r.asi'), json.dumps(saved), json.dumps(clicks)],
                                env=environment, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout.splitlines()[-1])

    def widgets(self, frame):
        return {item[1]: item for item in frame if item[0] in ('combo', 'checkbox')}

    def test_layout(self):
        out = self.draw()
        frame = out['frames'][0]
        self.assertEqual([item[1] for item in frame if item[0] == 'section'],
                         ['Super Resolution', 'Ray Reconstruction', "Frame Generation (D4R's DLSS-G)", 'Share Performance', 'Logging & Status', 'Contributors'])
        widgets = self.widgets(frame)
        self.assertTrue({'DLSS Model', 'Round history', 'RR Model', 'FG Model', 'FG Speed', 'FG Maximum', "Write D4R's log"} <= set(widgets))
        self.assertFalse([label for label in widgets if 'Linear' in label])
        for index, item in enumerate(frame):   # every setting has a tooltip
            if item[0] in ('combo', 'checkbox'):
                self.assertEqual(frame[index + 1][0], 'tooltip', item[1])
        self.assertEqual(out['tabs'], ['D4R'])
        self.assertEqual(out['provider_names'], ['D4R', 'D4R', 'D4R'])
        self.assertEqual(sorted(out['providers']), [4, 5, 6])
        self.assertIsNone(out['start']['D4R_FG_MODEL'])

    def test_frame_generation_settings(self):
        out = self.draw(clicks=[['FG Model', 2], ['FG Speed', 2], ['FG Maximum', 3]])
        self.assertEqual((out['saved']['FgModel'], out['saved']['FgExact'], out['saved']['FgMaxFrames']), ('lite', 'true', '3'))
        self.assertEqual(out['reinit'], 0)
        widgets = self.widgets(out['frames'][-1])
        self.assertEqual([widgets[k][2] for k in ('FG Model', 'FG Speed', 'FG Maximum')], [2, 2, 3])
        self.assertEqual(widgets['FG Maximum'][3][3], '4x')
        start = self.draw(saved=out['saved'])['start']
        self.assertEqual((start['D4R_FG_MODEL'], start['D4R_FG_EXACT'], start['D4R_FG_MULTI_FRAME_MAX']), ('lite', 'true', '3'))
        self.assertIsNone(self.draw(saved=out['saved'], clicks=[['FG Model', 0]])['end']['D4R_FG_MODEL'])

    def test_round_history_is_saved_and_kept(self):
        out = self.draw(clicks=[['Round history', True]])
        self.assertEqual([self.widgets(frame)['Round history'][2] for frame in out['frames']], [False, True])
        self.assertEqual((out['start']['D4R_ENGINE_ROUND_HISTORY'], out['end']['D4R_ENGINE_ROUND_HISTORY']), ('0', '1'))
        self.assertEqual((out['saved'], out['reinit']), ({'RoundHistory': 'true'}, 0))      # at once, without a restart
        self.assertEqual(self.draw(saved=out['saved'])['start']['D4R_ENGINE_ROUND_HISTORY'], '1')
        ini = self.tmp / 'd4r' / 'd4r.ini'
        ini.write_text(ini.read_text(encoding='utf-8').replace('RoundHistory = false', 'RoundHistory = true'), encoding='utf-8')
        self.assertEqual(self.draw()['start']['D4R_ENGINE_ROUND_HISTORY'], '1')             # d4r.ini's,
        self.assertEqual(self.draw(saved={'RoundHistory': 'false'})['start']['D4R_ENGINE_ROUND_HISTORY'], '0')     # unless the menu has one

    def test_sharing_needs_a_press(self):
        share_id, link = self.tmp / 'd4r' / 'share-id-local', 'Your report: http://127.0.0.1:1/'
        frame = self.draw()['frames'][0]
        self.assertIn(['button', 'Share my DLSS times'], frame)
        self.assertIn(['button', 'Privacy'], frame)
        self.assertIn(['text', 'Nothing is measured or sent unless you press the button.'], frame)
        frame = self.draw(clicks=[['Share my DLSS times', True]])['frames'][-1]
        self.assertTrue([item for item in frame if item[0] == 'text' and item[1].startswith(('Asking the site', 'Not started'))])
        self.assertFalse([item for item in frame if item[1].startswith(link)])
        self.assertFalse(share_id.exists())   # no model runs here, so nothing was sent
        share_id.write_text('id=00000000-0000-4000-8000-000000000000\n')
        frame = self.draw()['frames'][0]
        self.assertIn(['text', link + '7ccs3-q558-znry-pzb4w'], frame)
        self.assertIn(['button', 'Delete my results'], frame)

    def test_logging(self):
        self.assertTrue(self.widgets(self.draw()['frames'][0])["Write D4R's log"][2])
        self.assertIn('plugin API v3', self.log.read_text())
        out = self.draw(clicks=[["Write D4R's log", False], ['DLSS Model', 2]])
        self.assertEqual((out['saved']['Logging'], out['end']['D4R_LOG']), ('false', '0'))
        text = self.log.read_text()
        self.assertIn('switched off', text)
        self.assertNotIn('Super Resolution model', text)
        self.log.unlink()
        out = self.draw(saved={'Logging': 'false'})
        self.assertFalse(self.widgets(out['frames'][0])["Write D4R's log"][2])
        self.assertFalse(self.log.exists())
        ini = self.tmp / 'd4r' / 'd4r.ini'
        ini.write_text(ini.read_text(encoding='utf-8').replace('Logging = true', 'Logging = false'), encoding='utf-8')
        self.assertFalse(self.widgets(self.draw()['frames'][0])["Write D4R's log"][2])
        self.assertFalse(self.log.exists())
        self.draw(clicks=[["Write D4R's log", True]])   # and on again while the game runs
        self.assertIn('switched on', self.log.read_text())

    def test_old_linear_lighting_choice_is_ignored(self):
        self.assertNotIn(self.draw(saved={'LinearLighting': 'full'})['start']['D4R_ENGINE_K_LINEAR_LIGHTING'], ('50', '100'))


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1].endswith('.asi'):
        child(sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3]))
    unittest.main()
