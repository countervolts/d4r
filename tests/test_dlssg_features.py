"""d4r-features.py --fg dlssg: OptiScaler routing through the DLSS-G host and back, d4r.ini, the prefix's HAGS key; --plugin, for d4r.asi."""
import configparser
import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('d4r_features', ROOT / 'packaging/d4r-features.py')
features = importlib.util.module_from_spec(spec)
spec.loader.exec_module(features)

OPTISCALER_INI = """[Upscalers]\r\nDx12Upscaler=dlss\r\n[FrameGen]\r\nEnabled=false\r\nFGInput=nofg\r\nFGOutput=nofg\r\n\
[Libraries]\r\nOptiDllPath=d4r\r\nNvngxPath=d4r\\nvngx.dll\r\n[Spoofing]\r\nDxgi=auto\r\n[fakenvapi]\r\nUseFakenvapi=false\r\n"""


def read(path):
    parsed = configparser.ConfigParser(interpolation=None)
    parsed.read_string(path.read_text())
    return parsed


class DlssgFeatureTests(unittest.TestCase):
    def test_route_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            game = Path(directory)
            ini = game / 'OptiScaler.ini'
            ini.write_bytes(OPTISCALER_INI.encode())
            (game / 'd4r').mkdir()
            backup = features.configure(ini, game / 'd4r', 'dlssg', None, 'auto')
            self.assertTrue(backup and backup.read_bytes() == OPTISCALER_INI.encode())
            cfg = read(ini)
            self.assertEqual(cfg['Libraries']['NvngxPath'], 'd4r\\fg\\dlssg\\nvngx.dll_dlssg_host.dll')
            self.assertEqual(cfg['Spoofing']['Dxgi'], 'true')
            self.assertEqual(cfg['Spoofing']['SpoofHAGS'], 'true')
            self.assertEqual(cfg['FrameGen']['Enabled'], 'false')
            self.assertIn(b'\r\n', ini.read_bytes())  # line endings kept
            features.configure(ini, game / 'd4r', 'off', None, 'auto')
            self.assertEqual(read(ini)['Libraries']['NvngxPath'], 'd4r\\nvngx.dll')

    def test_d4r_ini_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Path(directory)
            (runtime / 'd4r.ini').write_text((ROOT / 'packaging/d4r.ini').read_text())
            features.set_d4r_ini(runtime, 'dlssg', False, Path('/home/u/.cache/nvxrt-gfx11'))
            cfg = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(';',))
            cfg.read(runtime / 'd4r.ini')
            self.assertEqual(cfg['FrameGeneration']['Backend'], 'dlssg')
            self.assertEqual(cfg['FrameGeneration']['Exact'], 'false')
            self.assertEqual(cfg['FrameGeneration']['KernelCache'], str(Path('/home/u/.cache/nvxrt-gfx11')))
            self.assertEqual(cfg['FrameGeneration']['Model'], 'auto')
            features.set_d4r_ini(runtime, 'dlssg', False, Path('/c'), lite=True)
            cfg.read(runtime / 'd4r.ini')
            self.assertEqual(cfg['FrameGeneration']['Model'], 'lite')
            # a later setup (install.sh again) keeps the user's Model and Exact
            text = (runtime / 'd4r.ini').read_text().replace('Exact=false', 'Exact=true').replace('Exact = false', 'Exact = true')
            (runtime / 'd4r.ini').write_text(text)
            features.set_d4r_ini(runtime, 'dlssg', False, Path('/c'))
            cfg.read(runtime / 'd4r.ini')
            self.assertEqual(cfg['FrameGeneration']['Model'], 'lite')
            self.assertEqual(cfg['FrameGeneration']['Exact'], 'true')
            features.set_d4r_ini(runtime, 'off')
            cfg.read(runtime / 'd4r.ini')
            self.assertEqual(cfg['FrameGeneration']['Backend'], 'off')

    def test_hags_once(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory)
            reg = prefix / 'system.reg'
            reg.write_text('WINE REGISTRY Version 2\n\n[System\\\\ControlSet001\\\\Control\\\\GraphicsDrivers] 1\n'
                           '#time=1\n"HwSchMode"=dword:00000001\n\n[Other] 1\n"x"="y"\n')
            self.assertTrue(features.set_hags(prefix))
            text = reg.read_text()
            self.assertIn('"HwSchMode"=dword:00000002', text)
            self.assertNotIn('"HwSchMode"=dword:00000001', text)
            self.assertIn('[Other] 1\n"x"="y"', text)
            self.assertFalse(features.set_hags(prefix))

    def test_install_root_lookup(self):
        with tempfile.TemporaryDirectory() as directory:
            steamapps = Path(directory) / 'steamapps'
            game = steamapps / 'common' / 'Game'
            (game / 'sub').mkdir(parents=True)
            (game / 'sub/nvngx_dlssg.dll').write_bytes(b'x')
            (steamapps / 'common/Other').mkdir()
            (steamapps / 'common/Other/nvngx_dlssg.dll').write_bytes(b'y')
            (steamapps / 'appmanifest_42.acf').write_text('"AppState"\n{\n\t"appid"\t\t"42"\n\t"installdir"\t\t"Game"\n}\n')
            (steamapps / 'compatdata/42/pfx').mkdir(parents=True)
            (steamapps / 'compatdata/42/pfx/system.reg').write_text('')
            self.assertEqual(features.find_dlssg(game), game / 'sub/nvngx_dlssg.dll')
            self.assertEqual(features.proton_prefix(game), steamapps / 'compatdata/42/pfx')
            self.assertEqual(features.proton_prefix(game / 'sub'), steamapps / 'compatdata/42/pfx')

    def test_optiscaler_dlssg_for_games_without_dlssg(self):
        with tempfile.TemporaryDirectory() as directory:
            steamapps = Path(directory) / 'steamapps'
            game = steamapps / 'common' / 'Game'
            (game / 'd4r').mkdir(parents=True)
            self.assertFalse(features.game_streamline(game))
            (game / 'Engine/Streamline').mkdir(parents=True)
            (game / 'Engine/Streamline/sl.dlss_g.dll').write_bytes(b'x')
            self.assertTrue(features.game_streamline(game))
            other = steamapps / 'common' / 'Other'
            (other / 'OptiScaler/streamline').mkdir(parents=True)
            (other / 'OptiScaler/streamline/sl.dlss_g.dll').write_bytes(b'x')   # ours from an earlier run: not the game's
            self.assertFalse(features.game_streamline(other))
            ini = other / 'OptiScaler.ini'
            ini.write_bytes(OPTISCALER_INI.replace('OptiDllPath=d4r', 'OptiDllPath=OptiScaler').encode())
            src = Path(directory) / 'sl'
            src.mkdir()
            for name in features.STREAMLINE_DLLS + ('nvngx_dlssg.dll',):
                (src / name).write_bytes(name.encode())
            folder = features.stage_streamline(ini, src)
            self.assertEqual(folder, other / 'OptiScaler/streamline')
            self.assertEqual((folder / 'nvngx_dlssg.dll').read_bytes(), b'nvngx_dlssg.dll')
            (other / 'd4r').mkdir()
            features.configure(ini, other / 'd4r', 'dlssg', None, 'auto', optifg=True)
            cfg = read(ini)
            self.assertEqual(cfg['FrameGen']['Enabled'], 'true')
            self.assertEqual(cfg['FrameGen']['FGInput'], 'upscaler')
            self.assertEqual(cfg['FrameGen']['FGOutput'], 'dlssg')
            self.assertEqual(cfg['Libraries']['NvngxPath'], 'd4r\\fg\\dlssg\\nvngx.dll_dlssg_host.dll')

    def runtime(self, folder):
        """a d4r/ with what setup_dlssg looks for; dlssg-setup, the kernel translator, only notes that it ran"""
        for name in ('nvngx.dll', 'nvcuda.dll.so', 'fg/dlssg/' + features.DLSSG_HOST, 'fg/dlssg/layer/libVkLayer_nvxrt.so',
                     'fg/dlssg/layer/nvxrt_layer.json'):
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(name.encode())
        (folder / 'fg/dlssg/tools').mkdir()
        (folder / 'fg/dlssg/tools/dlssg-setup').write_text('echo "$NVXRT_ARCH $1" > "$HOME/translated"\n')
        (folder / 'd4r.ini').write_text((ROOT / 'packaging/d4r.ini').read_text())
        return folder

    @unittest.skipIf(os.name == 'nt', 'Linux setup')
    def test_plugin_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            game, home, opti = base / 'common/game', base / 'home', base / 'opti dlls'
            for folder in (game, home, opti / 'streamline'):
                folder.mkdir(parents=True)
            (game / 'OptiScaler.ini').write_bytes(OPTISCALER_INI.encode())
            runtime = self.runtime(base / 'plugins/d4r')
            src = base / 'sl'
            src.mkdir()
            for name in features.STREAMLINE_DLLS + ('nvngx_dlssg.dll',):
                (src / name).write_bytes(b'new ' + name.encode())
            mine, logged, *rest = features.STREAMLINE_DLLS
            (opti / 'streamline' / mine).write_bytes(b'the user has this one')
            (opti / 'streamline' / logged).write_bytes(b'from an earlier install.sh')
            (runtime / 'installed-files.sha256').write_text(
                hashlib.sha256(b'from an earlier install.sh').hexdigest() + f'  {opti}/streamline/{logged}\n')

            def run(*args):
                return subprocess.run([sys.executable, '-B', str(ROOT / 'packaging/d4r-features.py'), str(game), *map(str, args)],
                                      env={**os.environ, 'HOME': str(home)}, capture_output=True, text=True)
            result = run('--fg', 'dlssg', '--force', '--plugin', '--runtime', runtime, '--opti-dir', opti,
                         '--dll', src / 'nvngx_dlssg.dll', '--streamline', src)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((home / 'translated').read_text().endswith(f' {src}/nvngx_dlssg.dll\n'))
            # d4r.asi hands OptiScaler the host: no route in its INI, no next core, the DLL beside the host
            self.assertEqual((game / 'OptiScaler.ini').read_bytes(), OPTISCALER_INI.encode())
            self.assertEqual(sorted(p.name for p in game.iterdir()), ['OptiScaler.ini'])
            self.assertFalse((runtime / 'd4r_dlssg_next.dll').exists())
            host = read(runtime / 'fg/dlssg/dlssg_host.ini')['Host']
            self.assertEqual((host['Next'], host['FG']), ('none', 'nvngx_dlssg.dll'))
            self.assertEqual((runtime / 'fg/dlssg/nvngx_dlssg.dll').read_bytes(), b'new nvngx_dlssg.dll')
            cfg = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(';',))
            cfg.read(runtime / 'd4r.ini')
            self.assertEqual(cfg['FrameGeneration']['Backend'], 'dlssg')
            # Streamline: the user's own file stays, d4r's own is updated, the missing ones are added
            folder = opti / 'streamline'
            self.assertEqual((folder / mine).read_bytes(), b'the user has this one')
            self.assertIn(f'Kept your own {folder / mine}', result.stdout)
            for name in (logged, *rest, 'nvngx_dlssg.dll'):
                self.assertEqual((folder / name).read_bytes(), b'new ' + name.encode())
            self.assertEqual({p.name for p in folder.iterdir()}, {*features.STREAMLINE_DLLS, 'nvngx_dlssg.dll'})

            # the proxy release's setup is as before
            result = run('--fg', 'dlssg', '--force', '--runtime', runtime, '--dll', src / 'nvngx_dlssg.dll')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((runtime / 'd4r_dlssg_next.dll').is_file())
            self.assertEqual(read(runtime / 'fg/dlssg/dlssg_host.ini')['Host']['Next'], 'd4r\\d4r_dlssg_next.dll')

    def test_plugin_mode_needs_its_folders(self):
        for args in (['--plugin'], ['--plugin', '--fg', 'dlssg'], ['--plugin', '--fg', 'dlssg', '--runtime', 'd4r'],
                     ['--plugin', '--fg', 'xefg', '--runtime', 'd4r', '--opti-dir', 'OptiScaler']):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run([sys.executable, '-B', str(ROOT / 'packaging/d4r-features.py'), directory, *args],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn('--plugin needs', result.stderr)

    @unittest.skipIf(os.name == 'nt', 'Linux setup')
    def test_bridge_names(self):
        with tempfile.TemporaryDirectory() as directory:
            game = Path(directory).resolve() / 'common/game'   # below "common" nothing above the game is searched
            runtime = self.runtime(game / 'd4r')
            (runtime / 'nvcuda.dll.so').unlink()
            with self.assertRaisesRegex(ValueError, r'nvcuda\.dll\.so'):
                features.setup_dlssg(game, runtime, None, False, False, True)
            (runtime / 'nvcuda.dll').touch()   # an install from before it was renamed: gets past the check
            with self.assertRaisesRegex(ValueError, r'no nvngx_dlssg\.dll'):
                features.setup_dlssg(game, runtime, None, False, False, True)


class SearchTests(unittest.TestCase):
    def test_the_dll_search_stays_inside_the_game(self):
        with tempfile.TemporaryDirectory() as directory:
            top = Path(directory).resolve()
            steam = top / 'common/Game'
            (top / 'Games/X/Engine').mkdir(parents=True)
            for game, roots in (
                    (steam, [steam]),
                    (steam / 'P/Binaries/Win64', [steam / 'P/Binaries/Win64', steam / 'P/Binaries', steam / 'P', steam]),
                    (top / 'Games/Y', [top / 'Games/Y']),   # Heroic, Lutris: not the other games in Games
                    (top / 'Games/Y/bin/x64', [top / 'Games/Y/bin/x64', top / 'Games/Y/bin', top / 'Games/Y']),
                    (top / 'Games/X/P/Binaries/Win64', [top / 'Games/X/P/Binaries/Win64', top / 'Games/X/P/Binaries',
                                                        top / 'Games/X/P', top / 'Games/X']),
                    (Path.home().resolve() / 'bin', [Path.home().resolve() / 'bin'])):
                with self.subTest(game=game):
                    self.assertEqual(features.search_roots(game), roots)


if __name__ == '__main__':
    unittest.main()
