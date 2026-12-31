"""packaging/windows/fg_install.py: a game with its own DLSS-G keeps its Frame Generation setting as the switch, other
games get OptiScaler's DLSS-G output; where the game's plugins are looked for; the kernels compiled by the host."""
import configparser
import importlib.util
import io
import re
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('fg_install', ROOT / 'packaging/windows/fg_install.py')
fg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fg)


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


class FgInstallTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_steam_game_with_exe_outside_the_project(self):
        install = self.root / 'steamapps/common/PBZ'
        game = install / 'platform/steam'
        game.mkdir(parents=True)
        plugin = install / 'Engine/Plugins/Runtime/Nvidia/StreamlineCore/Binaries/ThirdParty/Win64/sl.dlss_g.dll'
        self.assertIsNone(fg.game_streamline(game, game / 'OptiScaler'))
        touch(game / 'OptiScaler/streamline/sl.dlss_g.dll')   # what this setup puts there for games without DLSS-G
        touch(install / 'd4r/sl.dlss_g.dll')
        self.assertIsNone(fg.game_streamline(game, game / 'OptiScaler'))
        touch(plugin)
        self.assertEqual(fg.game_streamline(game, game / 'OptiScaler'), plugin)

    def test_steam_search_stays_in_the_game(self):
        game = self.root / 'steamapps/common/A/bin'
        game.mkdir(parents=True)
        touch(self.root / 'steamapps/common/B/sl.dlss_g.dll')
        self.assertIsNone(fg.game_streamline(game, game / 'OptiScaler'))

    def test_other_stores(self):
        unreal = self.root / 'Games/Title/Project/Binaries/Win64'
        unreal.mkdir(parents=True)
        touch(self.root / 'Games/Other/sl.dlss_g.dll')
        self.assertIsNone(fg.game_streamline(unreal, unreal / 'OptiScaler'))
        plugin = self.root / 'Games/Title/Engine/Plugins/sl.dlss_g.dll'
        touch(plugin)
        self.assertEqual(fg.game_streamline(unreal, unreal / 'OptiScaler'), plugin)
        plain = self.root / 'Games/Plain'   # the .exe in the install root: nothing above it is searched
        plain.mkdir()
        self.assertEqual(fg.install_roots(plain), [plain])

    def test_flat_game_and_optiscalers_own_streamline(self):
        game = self.root / 'Cyberpunk/bin/x64'
        game.mkdir(parents=True)
        touch(game / 'streamline/sl.dlss_g.dll')   # [Libraries] OptiDllPath is the game's folder
        self.assertIsNone(fg.game_streamline(game, game))
        touch(game / 'sl.dlss_g.dll')
        self.assertEqual(fg.game_streamline(game, game), game / 'sl.dlss_g.dll')

    def test_plugin_table_follows_the_full_release(self):
        rows = re.findall(r'(?m)^(fg|native)\s+(\w+)\.(\w+)=(.*)$', (ROOT / 'packaging/plugin.settings').read_text(encoding='utf-8'))
        plugin = {(s, k): v for when in ('fg', 'native') for w, s, k, v in rows if w == when}
        # d4r.asi is OptiScaler's provider, not its NGX library
        self.assertEqual((plugin.pop(('FrameGen', 'FGInput')), plugin.pop(('FrameGen', 'FGNvngxReplacement'))), ('nvngxfg', 'D4R'))
        plugin['fakenvapi', 'LatencyFlexMode'] = plugin.pop(('fakenvapi', 'LatencyFlex1Mode'))   # the name nightlies have now
        full = {(s, k): v for s, k, v in fg.OPTISCALER_GAME} | {('Spoofing', k): v for k, v in fg.SPOOFED_GPU}
        self.assertEqual(plugin, {name: full[name] for name in plugin})
        driver = re.findall(r'(?m)^driver\s+\w+\.(\w+)=(.*)$', (ROOT / 'packaging/plugin.settings').read_text(encoding='utf-8'))
        self.assertEqual(dict(driver), {k: v for k, v in fg.DRIVER_PACING.items() if k != 'FGNvngxReplacement'})

    def test_settings_switch_both_ways(self):
        def read(text):
            parsed = configparser.ConfigParser(interpolation=None)
            parsed.read_string(text)
            return parsed
        text = '[FrameGen]\r\nEnabled=auto\r\nFGInput=auto\r\n[Spoofing]\r\nDxgi=auto\r\n[fakenvapi]\r\nForceReflex=auto\r\n'
        opti = fg.update_ini(text, fg.OPTISCALER)
        self.assertEqual(read(opti)['FrameGen']['FGOutput'], 'DLSSG')
        own = read(fg.update_ini(opti, fg.OPTISCALER_GAME))
        self.assertEqual((own['FrameGen']['Enabled'], own['FrameGen']['FGInput'], own['FrameGen']['FGOutput']),
                         ('false', 'nofg', 'nofg'))
        # the game's Reflex setting is followed (auto ran as force disable), through LatencyFlex by Reflex frame ids
        self.assertEqual((own['fakenvapi']['ForceReflex'], own['fakenvapi']['LowLatencyOutput'],
                          own['fakenvapi']['LatencyFlexMode'], own['Spoofing']['StreamlineSpoofing']),
                         ('0', '2', '2', 'auto'))
        self.assertEqual({(s, k) for s, k, _ in fg.OPTISCALER}, {(s, k) for s, k, _ in fg.OPTISCALER_GAME})
        # AMD's driver times the frames: only these five differ, and going back leaves nothing of it
        driver = fg.update_ini(opti, fg.OPTISCALER_DRIVER)
        self.assertEqual({k: v for (_, k, v), row in zip(fg.OPTISCALER_DRIVER, fg.OPTISCALER_GAME) if row[2] != v}, fg.DRIVER_PACING)
        self.assertEqual({k: read(driver)['FrameGen'][k] for k in ('Enabled', 'FGInput', 'FGOutput', 'FGNvngxReplacement')},
                         {'Enabled': 'auto', 'FGInput': 'dlssg', 'FGOutput': 'flipmeter', 'FGNvngxReplacement': 'd4r'})
        self.assertEqual(read(driver)['fakenvapi']['LowLatencyOutput'], '3')
        self.assertEqual(read(fg.update_ini(driver, fg.OPTISCALER_GAME)), own)

    def test_optiscaler_provider(self):
        """the copy of the host for the flip meter output: refreshed, and removed without touching other people's files"""
        opti = self.root / 'OptiScaler'
        host = self.root / fg.HOST
        host.write_bytes(b'host 1')
        folder = opti / 'custom/d4r/dlssg'
        self.assertFalse(fg.driver_paced(opti))
        fg.remove_provider(opti)   # nothing there
        fg.place_provider(host, opti)
        self.assertTrue(fg.driver_paced(opti))
        self.assertEqual({p.name for p in folder.iterdir()}, {'_nvngx.dll_dlssg_host.dll', 'dlssg_host.ini'})
        # an update of d4r replaces the copy; keys added to its ini by hand stay
        host.write_bytes(b'host 2')
        ini = folder / 'dlssg_host.ini'
        ini.write_text(ini.read_text().replace('[Host]\n', '[Host]\nLogLevel=2\n'))
        fg.place_provider(host, opti)
        self.assertEqual((folder / fg.PROVIDER).read_bytes(), b'host 2')
        self.assertEqual(ini.read_text(), '[Host]\nLogLevel=2\nNext=none\n[Installer]\nFramePacing=driver\n')
        # what the host writes goes with it, another provider stays
        touch(folder / 'dlssg_host.log')
        touch(folder / 'nvxrt.log')
        touch(opti / 'custom/other/dlssg/nvngx_dlssg.dll')
        fg.remove_provider(opti)
        self.assertFalse(folder.parent.exists())
        self.assertTrue((opti / 'custom/other/dlssg/nvngx_dlssg.dll').is_file())
        # a host somebody put there by hand (fg/dlssg/README.md) is not this setup's
        touch(folder / fg.PROVIDER)
        ini.write_text('[Host]\nNext=none\n')
        fg.remove_provider(opti)
        self.assertEqual({p.name for p in folder.iterdir()}, {'_nvngx.dll_dlssg_host.dll', 'dlssg_host.ini'})

    def test_kernels_are_compiled_by_the_host_and_a_failure_is_not_fatal(self):
        runs = []

        def run(code):
            def call(command, env, **_):
                runs.append((command[-2:], env['D4R_FG_MODEL'], env['D4R_DLSSG_PLUGIN']))
                if isinstance(code, Exception):
                    raise code
                return subprocess.CompletedProcess(command, code)
            return mock.patch.object(fg.subprocess, 'run', call)
        host = [str(self.root / 'nvapi/nvapi64.dll'), str(self.root / 'fg/dlssg' / fg.HOST)]
        with run(0):
            self.assertTrue(fg.compile_kernels(self.root, ['full', 'lite']))
        self.assertEqual(runs, [(host, 'full', '1'), (host, 'lite', '1')])
        for code in (3, 0xC0000005, subprocess.TimeoutExpired('python', 600), OSError('blocked')):
            text = io.StringIO()
            with run(code), redirect_stdout(text):
                self.assertFalse(fg.compile_kernels(self.root, ['full']))
            self.assertIn('in the background', text.getvalue().replace('\n', ' '))

    def test_a_host_that_does_not_load(self):
        """the release's files are checked before; a damaged DLL must neither stop the setup nor open a message box"""
        for name in ('nvapi/nvapi64.dll', 'fg/dlssg/' + fg.HOST):
            touch(self.root / name)
        with redirect_stdout(io.StringIO()):
            self.assertFalse(fg.compile_kernels(self.root, ['full']))


if __name__ == '__main__':
    unittest.main()
