"""The Windows plugin package's installer and uninstaller (install.ps1, uninstall.ps1, packaging/windows/
optiscaler_plugin.ps1) and the shared key table (packaging/plugin.settings), run for real in fake game folders.

Every file is a small dummy, OptiScaler included (a file with the texts the installer looks for). NVIDIA's DLLs come
from a fake cache whose hashes replace the pins in a copy of install.ps1, so nothing is downloaded; no model is built,
no GPU is used and no game folder of this PC is touched. That OptiScaler really loads the plugin is not tested here.
Runs in Windows PowerShell 5.1, and the main flow also in PowerShell 7 (pwsh on PATH, or D4R_TEST_PWSH).
"""
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile

from platform_support import BASH, WINDOWS, bash

ROOT = Path(__file__).resolve().parents[1]
PWSH = os.environ.get('D4R_TEST_PWSH') or shutil.which('pwsh')
SHELLS = ['powershell.exe'] + ([PWSH] if PWSH else [])
QUIET = ['-Yes', '-NoEngine', '-NoFrameGeneration', '-NoFsrRr', '-NoOptiPatcher']
STOCK = b'MZ stock OptiScaler\0OptiPluginInit\0[{}] Registering provider {}\0'
OLD = b'MZ old OptiScaler\0LoadAsiPlugins\0'
INI = """; -------------------------------------------------------
[Upscalers]
; xess, fsr22, dlss
Dx11Upscaler=auto
Dx12Upscaler=auto
VulkanUpscaler=auto
RRUpscaler=auto

[FrameGen]
Enabled=auto
FGInput=auto
FGOutput=auto
FGNvngxReplacement=auto

[Libraries]
OptiDllPath=auto
NvngxPath=auto

[Spoofing]
Dxgi=auto
SpoofHAGS=auto
SpoofedDeviceId=auto
SpoofedGPUName=auto

[Plugins]
; default is plugins under OptiDllPath
Path=auto
; true or false - Default (auto) is true
LoadAsiPlugins=auto

[fakenvapi]
UseFakenvapi=auto
LatencyFlex1Mode=auto
ForceReflex=auto
LowLatencyOutput=auto

[Hooks]
HookOriginalNvngxOnly=auto

[Menu]
ShowFps=true
"""
BASE_KEYS = {'LoadAsiPlugins=auto': 'LoadAsiPlugins=true', 'Dx12Upscaler=auto': 'Dx12Upscaler=D4R',
             'RRUpscaler=auto': 'RRUpscaler=D4R'}
LINUX_KEYS = {**BASE_KEYS, 'HookOriginalNvngxOnly=auto': 'HookOriginalNvngxOnly=true',
              'UseFakenvapi=auto': 'UseFakenvapi=false'}
FG_KEYS = {'FGNvngxReplacement=auto': 'FGNvngxReplacement=D4R', 'FGInput=auto': 'FGInput=Upscaler',
           'FGOutput=auto': 'FGOutput=DLSSG', '\nEnabled=auto': '\nEnabled=true', 'SpoofHAGS=auto': 'SpoofHAGS=true',
           'ForceReflex=auto': 'ForceReflex=2', 'LowLatencyOutput=auto': 'LowLatencyOutput=4'}
# a game with its own DLSS-G
NATIVE_KEYS = {'FGNvngxReplacement=auto': 'FGNvngxReplacement=D4R', 'FGInput=auto': 'FGInput=nvngxfg',
               'FGOutput=auto': 'FGOutput=nofg', '\nEnabled=auto': '\nEnabled=false', 'SpoofHAGS=auto': 'SpoofHAGS=true',
               'SpoofedDeviceId=auto': 'SpoofedDeviceId=0x2C05',
               'SpoofedGPUName=auto': 'SpoofedGPUName=NVIDIA GeForce RTX 5070 Ti', 'ForceReflex=auto': 'ForceReflex=0',
               'LowLatencyOutput=auto': 'LowLatencyOutput=2', 'LatencyFlex1Mode=auto': 'LatencyFlex1Mode=2'}
# such a game with AMD's driver timing the frames; Enabled stays auto
DRIVER_KEYS = {**{k: v for k, v in NATIVE_KEYS.items() if 'Enabled' not in k}, 'FGInput=auto': 'FGInput=dlssg',
               'FGOutput=auto': 'FGOutput=flipmeter', 'LowLatencyOutput=auto': 'LowLatencyOutput=3'}
WINDOWS_ONLY = ('ForceReflex', 'LowLatencyOutput', 'LatencyFlex1Mode', 'Spoofed')
UNREAL = 'Engine/Plugins/Runtime/Nvidia/StreamlineCore/Binaries/ThirdParty/Win64'


def replaced(text, pairs):
    for old, new in pairs.items():
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tree(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob('*')) if p.is_file()}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode('utf-8') if isinstance(data, str) else data)
    return path


class PluginCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temporary.cleanup)
        self.tmp = Path(self.temporary.name).resolve()
        self.cache = self.tmp / 'cache'
        self.nvidia = {'nvngx_dlss.dll': b'fake dlss', 'nvngx_dlssd.dll': b'fake dlssd', '_nvngx.dll': b'fake ngx'}
        for name, data in self.nvidia.items():
            write(self.cache / 'nvidia' / name, data)

    def installer(self):
        """install.ps1 with the fake DLLs' hashes as its pins"""
        text = (ROOT / 'install.ps1').read_bytes().decode('utf-8')
        for pin, name in (('Dlss', 'nvngx_dlss.dll'), ('Dlssd', 'nvngx_dlssd.dll'), ('Ngx', '_nvngx.dll')):
            text, count = re.subn(rf"(?m)^\${pin}Sha256 = '[0-9a-f]+'", f"${pin}Sha256 = '{sha(self.nvidia[name])}'", text)
            self.assertEqual(count, 1)
        return text.encode('utf-8')

    def package(self, folder, extra=None, ini=None):
        files = {'d4r.asi': b'MZ d4r plugin 1', 'd4r/nvngx.dll': b'MZ d4r plugin 1', 'd4r/zluda/nvcuda.dll': b'MZ zluda',
                 'd4r/kernels/gfx1201/layer.hsaco': b'kernel 1', 'd4r/d4r.ini': (ROOT / 'packaging/d4r.ini').read_bytes(),
                 'd4r/optiscaler_plugin.ps1': (ROOT / 'packaging/windows/optiscaler_plugin.ps1').read_bytes(),
                 'd4r/plugin.settings': (ROOT / 'packaging/plugin.settings').read_bytes(),
                 'd4r/README.txt': b'readme', 'D4R_README.txt': b'readme', 'install.ps1': self.installer()}
        for name in ('install.cmd', 'uninstall.cmd', 'uninstall.ps1'):
            files[name] = (ROOT / name).read_bytes()
        files.update(extra or {})
        files = {k: v for k, v in files.items() if v is not None}
        if ini is not None:
            files['d4r/d4r.ini'] = ini
        for name, data in files.items():
            write(folder / name, data)
        write(folder / 'd4r/package-files.sha256', ''.join(f'{sha(d)}  {n}\n' for n, d in sorted(files.items())))
        return folder

    def game(self, name='game', dll='dxgi.dll', data=STOCK, ini=INI, opti_folder=True):
        game = self.tmp / name
        write(game / 'Game.exe', b'MZ game')
        if data is not None:
            write(game / dll, data)
        if ini is not None:
            write(game / 'OptiScaler.ini', ini)
        if opti_folder:
            write(game / 'OptiScaler/libxess.dll', b'MZ xess')
            (game / 'OptiScaler/plugins').mkdir(exist_ok=True)
        return game

    def run_script(self, script, *args, shell='powershell.exe', ok=True, cmd=False, env=None):
        command = ['cmd.exe', '/d', '/c', 'call', str(script), *map(str, args)] if cmd else \
            [shell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(script), *map(str, args)]
        environment = {k: v for k, v in os.environ.items() if not k.startswith('D4R_') and k.upper() != 'PSMODULEPATH'}
        environment.update({'D4R_CACHE_DIR': str(self.cache), 'LOCALAPPDATA': str(self.tmp / 'local'), **(env or {})})
        result = subprocess.run(command, env=environment, stdin=subprocess.DEVNULL, capture_output=True, cwd=str(script.parent))
        out = (result.stdout + result.stderr).decode('utf-8', 'replace')
        # the console's line width breaks long error lines only in redirected 5.1 errors, not in Write-Host's output
        self.assertEqual(result.returncode == 0, ok, out)
        return out

    def install(self, package, *args, **options):
        return self.run_script(package / 'install.ps1', *QUIET, *args, **options)

    def ini(self, game):
        return (game / 'OptiScaler.ini').read_bytes()

    def backups(self, game):
        return sorted(p for p in game.glob('OptiScaler.ini.d4r-backup.*'))


@unittest.skipUnless(WINDOWS, 'Windows PowerShell installer')
class InstallTests(PluginCase):
    def test_install_second_run_and_uninstall(self):
        for number, (shell, newline, bom) in enumerate((s, n, b) for s, n, b in (
                (SHELLS[0], '\n', b''), (SHELLS[0], '\r\n', b'\xef\xbb\xbf'), (SHELLS[-1], '\r\n', b''))):
            with self.subTest(shell=shell, newline=repr(newline), bom=bool(bom)):
                original = bom + INI.replace('\n', newline).encode()
                game = self.game(f'game{number}', ini=original)
                before = tree(game)
                package = self.package(self.tmp / f'package{number}')
                out = self.install(package, '-Game', game, shell=shell)
                plugins = game / 'OptiScaler/plugins'
                expected = bom + replaced(INI, BASE_KEYS).replace('\n', newline).encode()
                self.assertEqual(self.ini(game), expected)
                self.assertEqual([b.read_bytes() for b in self.backups(game)], [original])
                self.assertEqual((plugins / 'd4r.asi').read_bytes(), b'MZ d4r plugin 1')
                self.assertEqual({p.name for p in plugins.iterdir()}, {'d4r.asi', 'd4r'})
                for name, path in (('nvngx_dlss.dll',) * 2, ('nvngx_dlssd.dll',) * 2, ('_nvngx.dll', 'ngx/_nvngx.dll')):
                    self.assertEqual((plugins / 'd4r' / path).read_bytes(), self.nvidia[name])
                for name in ('install.cmd', 'install.ps1', 'uninstall.cmd', 'uninstall.ps1', 'd4r.ini', 'nvngx.dll'):
                    self.assertTrue((plugins / 'd4r' / name).is_file(), name)
                self.assertIn('Done.', out)
                self.assertNotIn('Warning', out)
                # OptiScaler itself is untouched
                for name in ('dxgi.dll', 'Game.exe', 'OptiScaler/libxess.dll'):
                    self.assertEqual((game / name).read_bytes(), before[name])
                # again, from the package and from the installed copy: nothing changes
                installed = tree(game)
                self.install(package, '-Game', game, shell=shell)
                self.assertEqual(tree(game), installed)
                self.run_script(plugins / 'd4r/install.ps1', *QUIET, shell=shell)
                self.assertEqual(tree(game), installed)
                # a dry run changes nothing; the uninstall leaves the game as it was, plus the INI's copies
                out = self.run_script(plugins / 'd4r/uninstall.ps1', '-Yes', '-DryRun', shell=shell)
                self.assertIn('[Upscalers] Dx12Upscaler: D4R -> auto', out)
                self.assertEqual(tree(game), installed)
                self.run_script(plugins / 'd4r/uninstall.ps1', '-Yes', shell=shell)
                left = {k: v for k, v in tree(game).items() if 'backup' not in k}
                self.assertEqual(left, before)
                self.assertTrue(plugins.is_dir())   # OptiScaler's own folder
                self.assertTrue((self.cache / 'nvidia/nvngx_dlss.dll').is_file())
                self.assertTrue((package / 'd4r.asi').is_file())

    def test_full_uninstall_keeps_the_key_to_shared_times(self):
        local = self.tmp / 'local/d4r'   # the default cache, which is also where the plugin keeps share-id
        for shared in (True, False):
            with self.subTest(shared=shared):
                game = self.game(f'game{shared}')
                for name, data in self.nvidia.items():
                    write(local / 'nvidia' / name, data)
                self.install(self.package(self.tmp / f'package{shared}'), '-Game', game, env={'D4R_CACHE_DIR': ''})
                if shared:
                    write(local / 'share-id', 'id=00000000-0000-4000-8000-000000000000\n')
                uninstall = game / 'OptiScaler/plugins/d4r/uninstall.ps1'
                out = self.run_script(uninstall, '-Yes', '-Full', env={'D4R_CACHE_DIR': ''})
                self.assertEqual('share-id stays' in out, shared)
                self.assertEqual(set(tree(local)) if local.exists() else None, {'share-id'} if shared else None)
                shutil.rmtree(local, ignore_errors=True)

    def test_command_files_and_special_paths(self):
        game = self.game('Gäme [GOTY] ελ 日本 & (x) 100%')
        before = tree(game)
        package = self.package(self.tmp / "pack [1] it's & ü")
        self.run_script(package / 'install.cmd', *QUIET, '-Game', game, cmd=True)
        self.assertEqual(self.ini(game).decode(), replaced(INI, BASE_KEYS))
        self.assertEqual((game / 'OptiScaler/plugins/d4r/ngx/_nvngx.dll').read_bytes(), b'fake ngx')
        # started in the folder it deletes, as a double-click does
        self.run_script(game / 'OptiScaler/plugins/d4r/uninstall.cmd', '-Yes', cmd=True)
        self.assertEqual({k: v for k, v in tree(game).items() if 'backup' not in k}, before)
        self.assertFalse((game / 'OptiScaler/plugins/d4r').exists())

    def test_finds_the_game(self):
        # extracted into the game folder: found above, and the uninstaller removes the extracted package too
        game = self.game('one')
        before = tree(game)
        self.package(game)
        self.install(game)
        self.assertEqual((game / 'OptiScaler/plugins/d4r.asi').read_bytes(), b'MZ d4r plugin 1')
        self.run_script(game / 'OptiScaler/plugins/d4r/uninstall.ps1', '-Yes')
        self.assertEqual({k: v for k, v in tree(game).items() if 'backup' not in k}, before)
        # the game's top folder is enough; with two installs below it the installer does not guess
        game = self.game('top/bin/x64')
        package = self.package(self.tmp / 'package')
        self.install(package, '-Game', self.tmp / 'top')
        self.assertTrue((game / 'OptiScaler/plugins/d4r.asi').is_file())
        self.game('top/other')
        self.assertIn('more than one OptiScaler.ini', self.install(package, '-Game', self.tmp / 'top', ok=False))
        # the uninstaller of an extracted package that is somewhere else
        out = self.run_script(package / 'uninstall.ps1', '-Yes', ok=False)
        self.assertIn('which game?', out)
        self.run_script(package / 'uninstall.ps1', '-Yes', '-Game', game)
        self.assertEqual(self.ini(game).decode(), INI)
        self.assertFalse((game / 'OptiScaler/plugins/d4r').exists())
        self.assertTrue((package / 'd4r.asi').is_file())

    def test_extracted_into_the_plugin_folder(self):
        game = self.game()
        before = tree(game)
        other = write(game / 'OptiScaler/plugins/other.asi', b'other plugin')
        plugins = self.package(game / 'OptiScaler/plugins')
        self.install(plugins)
        self.assertEqual(self.ini(game).decode(), replaced(INI, BASE_KEYS))
        self.run_script(plugins / 'uninstall.ps1', '-Yes')
        self.assertEqual(other.read_bytes(), b'other plugin')
        other.unlink()
        self.assertEqual({k: v for k, v in tree(game).items() if 'backup' not in k}, before)

    def test_refuses_without_a_suitable_optiscaler(self):
        package = self.package(self.tmp / 'package')
        nightly = 'github.com/optiscaler/OptiScaler-nightly/releases'
        for name, options, text in (
                ('no ini', dict(ini=None, data=None, opti_folder=False), 'no OptiScaler'),
                ('dll without ini', dict(ini=None), 'no OptiScaler.ini'),
                ('ini without dll', dict(data=None), 'but not OptiScaler itself'),
                ("another program's dxgi.dll", dict(data=b'MZ ReShade'), 'but not OptiScaler itself'),
                ('too old', dict(data=OLD), 'is too old'),
                ('plugin API 1 or 2', dict(data=b'MZ OptiScaler\0OptiPluginInit\0'), 'is too old')):
            with self.subTest(name):
                game = self.game(name, **options)
                before = tree(game)
                out = self.install(package, '-Game', game, ok=False)
                self.assertIn(text, out)
                self.assertIn(nightly, out)
                self.assertEqual(tree(game), before)
        out = self.install(package, ok=False)   # nothing above the package, and nobody to ask
        self.assertIn('no OptiScaler.ini found in or above', out)
        self.assertIn('-Game', out)
        # d4r's own full release: its patched OptiScaler, even one that has the plugin API
        game = self.game('proxy')
        write(game / 'd4r/package-files.sha256', f'{sha(STOCK)} *dxgi.dll\n')
        before = tree(game)
        self.assertIn("from d4r's own full release", self.install(package, '-Game', game, ok=False))
        self.assertEqual(tree(game), before)

    def test_other_loader_names(self):
        package = self.package(self.tmp / 'package')
        for name in ('winmm.dll', 'OptiScaler.asi', 'OptiScaler.dll'):
            with self.subTest(name):
                game = self.game(name + ' game', dll=name)
                out = self.install(package, '-Game', game)
                self.assertTrue((game / 'OptiScaler/plugins/d4r.asi').is_file())
                self.assertEqual('setup_windows.bat' in out, name == 'OptiScaler.dll')

    def test_incomplete_package(self):
        game = self.game()
        before = tree(game)
        package = self.package(self.tmp / 'package')
        (package / 'd4r.asi').unlink()
        self.assertIn('files missing: d4r.asi)', self.install(package, '-Game', game, ok=False))
        self.assertEqual(tree(game), before)

    def test_missing_runtime_is_named(self):
        game = self.game("Marvel's Spider-Man 2")
        package = game / 'OptiScaler' / 'plugins'
        self.package(package)
        (package / 'd4r' / 'nvngx.dll').unlink()
        for cmd in (False, True):
            out = self.run_script(package / ('install.cmd' if cmd else 'install.ps1'), *QUIET, ok=False, cmd=cmd)
            self.assertIn('nvngx.dll.', out)
            self.assertNotIn('d4r.ini.', out)
            for text in ('missing from', 'virus scanner', 'installer: ', 'package: ', 'GPU: ', 'PowerShell '):
                self.assertIn(text, out)
        shutil.rmtree(package / 'd4r')
        self.assertIn('there is no d4r folder beside this installer', self.install(package, ok=False))

    def test_game_list(self):
        games = self.tmp / 'library'
        for path in ("Marvel's Spider-Man 2", 'Subliminal/Subliminal/Binaries/Win64', 'No OptiScaler/bin', 'Deep/1/2/3/4/5'):
            (games / path).mkdir(parents=True)
            if not path.startswith('No'):
                (games / path / 'OptiScaler.ini').write_text('')
        script = self.tmp / 'list.ps1'
        script.write_text(f"""
. '{ROOT / 'packaging' / 'windows' / 'optiscaler_plugin.ps1'}'
$roots = [IO.Directory]::GetDirectories('{games}')
$games = @(Find-Games $roots | Sort-Object)
$games | ForEach-Object {{ "GAME $_" }}
"ONE $(Pick-Game '1' $games)"
"NONE [$(Pick-Game '3' $games)]"
"FOLDER $(Pick-Game (Join-Path '{games}' 'Subliminal') $games)"
"ROOTS $(@(Game-Roots).Count -ge 0)"
""", encoding='utf-8-sig')
        out = self.run_script(script)
        spider, subliminal = games / "Marvel's Spider-Man 2", games / 'Subliminal/Subliminal/Binaries/Win64'
        self.assertEqual([line for line in out.splitlines() if line.startswith('GAME')], [f'GAME {spider}', f'GAME {subliminal}'])
        for line in (f'ONE {spider}', 'NONE []', f'FOLDER {subliminal}', 'ROOTS True'):
            self.assertIn(line, out)

    def test_plugin_folder_follows_the_ini(self):
        package = self.package(self.tmp / 'package')
        outside = self.tmp / 'shared plugins'
        outside.mkdir()
        for number, (path, opti, folder, expected) in enumerate((
                ('my plugins', 'auto', True, 'my plugins'), (str(outside), 'auto', True, None),
                ('missing folder', 'auto', True, 'OptiScaler/plugins'), ('auto', 'auto', False, 'plugins'),
                ('auto', 'libs', True, 'libs/plugins'))):
            with self.subTest(path=path, opti=opti):
                ini = INI.replace('Path=auto\n; true', f'Path={path}\n; true').replace('OptiDllPath=auto', f'OptiDllPath={opti}')
                game = self.game(f'g{number}', ini=ini, opti_folder=folder)
                for name in ('my plugins', 'libs'):
                    (game / name).mkdir()
                self.install(package, '-Game', game)
                plugins = game / expected if expected else outside
                self.assertTrue((plugins / 'd4r.asi').is_file())
                self.assertEqual(self.ini(game).decode(), replaced(ini, BASE_KEYS))   # Path is never changed
                self.run_script(plugins / 'd4r/uninstall.ps1', '-Yes')   # also from outside the game
                self.assertFalse((plugins / 'd4r').exists() or (plugins / 'd4r.asi').exists())
                self.assertEqual(self.ini(game).decode(), ini)

    def test_keeps_choices_and_restores_values(self):
        ini = replaced(INI, {'Dx12Upscaler=auto': 'dx12upscaler = fsr22', 'LoadAsiPlugins=auto': 'LoadAsiPlugins=false',
                             'RRUpscaler=auto\n': ''}) + '; no line end \xe9'
        game = self.game(ini=ini.encode('latin-1'))   # not UTF-8: the other bytes stay as they are
        write(game / 'OptiScaler/plugins/other.asi', b'other')
        out = self.install(self.package(self.tmp / 'package'), '-Game', game)
        self.assertIn('kept your [Upscalers] Dx12Upscaler=fsr22', out)
        text = self.ini(game).decode('latin-1')
        self.assertIn('dx12upscaler = fsr22\n', text)
        self.assertIn('LoadAsiPlugins=true\n', text)
        self.assertIn('VulkanUpscaler=auto\nRRUpscaler=D4R\n', text)
        out = self.run_script(game / 'OptiScaler/plugins/d4r/uninstall.ps1', '-Yes')
        self.assertIn('LoadAsiPlugins goes back to false', out)
        self.assertEqual(self.ini(game), ini.encode('latin-1'))

    def test_uninstall_leaves_changed_values(self):
        game = self.game()
        self.install(self.package(self.tmp / 'package'), '-Game', game)
        later = replaced(replaced(INI, BASE_KEYS), {'Dx12Upscaler=D4R': 'Dx12Upscaler=xess', 'Dx11Upscaler=auto': 'Dx11Upscaler=D4R',
                                                    'ShowFps=true': 'ShowFps=false'})
        write(game / 'OptiScaler.ini', later)
        self.run_script(game / 'OptiScaler/plugins/d4r/uninstall.ps1', '-Yes')
        self.assertEqual(self.ini(game).decode(), replaced(INI, {'Dx12Upscaler=auto': 'Dx12Upscaler=xess', 'ShowFps=true': 'ShowFps=false'}))
        self.assertEqual((game / 'OptiScaler.ini.d4r-uninstall-backup').read_bytes().decode(), later)

    def test_update_sets_the_linux_key_back(self):
        old = (ROOT / 'packaging/plugin.settings').read_text(encoding='utf-8').replace('linux   Hooks.', 'default Hooks.')
        for chosen, after in (('true', 'auto'), ('false', 'false')):   # as the old version left it; changed by the user
            with self.subTest(chosen):
                game = self.game(name='game ' + chosen)
                self.install(self.package(self.tmp / ('v1' + chosen), {'d4r/plugin.settings': old.encode()}), '-Game', game)
                before = self.ini(game).decode()
                self.assertIn('HookOriginalNvngxOnly=true', before)
                write(game / 'OptiScaler.ini', before.replace('NvngxOnly=true', 'NvngxOnly=' + chosen))
                self.install(self.package(self.tmp / ('v2' + chosen)), '-Game', game)
                self.assertEqual(self.ini(game).decode(), replaced(replaced(INI, BASE_KEYS), {'NvngxOnly=auto': 'NvngxOnly=' + after}))
                self.assertNotIn('HookOriginal', (game / 'OptiScaler/plugins/d4r/plugin-install.txt').read_text())

    def test_uninstall_without_optiscaler(self):
        game = self.game()
        self.install(self.package(self.tmp / 'package'), '-Game', game)
        (game / 'OptiScaler.ini').unlink()
        (game / 'dxgi.dll').unlink()
        self.run_script(game / 'OptiScaler/plugins/d4r/uninstall.ps1', '-Yes')
        self.assertEqual(list((game / 'OptiScaler/plugins').iterdir()), [])

    def test_update(self):
        shipped = (ROOT / 'packaging/d4r.ini').read_bytes().decode()
        game = self.game()
        self.install(self.package(self.tmp / 'v1', {'d4r/old/gone.bin': b'only in version 1'}), '-Game', game)
        d4r = game / 'OptiScaler/plugins/d4r'
        self.assertEqual(shipped.count('\nBackend = off\n'), 1)
        write(d4r / 'd4r.ini', shipped.replace('\nBackend = off\n', '\nBackend = dlssg\n'))
        write(d4r / 'engine/k/weights.bin', b'a built model')
        installed = self.ini(game)
        newer = shipped.replace('\n[FrameGeneration]\n', '\n[Brand]\nNew = 1\n\n[FrameGeneration]\n')
        package = self.package(self.tmp / 'v2', {'d4r.asi': b'MZ d4r plugin 2', 'd4r/nvngx.dll': b'MZ d4r plugin 2',
                                                 'd4r/kernels/gfx1201/new.hsaco': b'kernel 2'}, ini=newer.encode())
        for path in package.rglob('*'):   # files from a read-only medium
            if path.is_file():
                path.chmod(stat.S_IREAD)
        out = self.install(package, '-Game', game)
        self.assertIn('kept your settings: [FrameGeneration] Backend=dlssg', out)
        self.assertEqual((game / 'OptiScaler/plugins/d4r.asi').read_bytes(), b'MZ d4r plugin 2')
        self.assertEqual((d4r / 'nvngx.dll').read_bytes(), b'MZ d4r plugin 2')
        self.assertEqual((d4r / 'kernels/gfx1201/new.hsaco').read_bytes(), b'kernel 2')
        self.assertFalse((d4r / 'old/gone.bin').exists())
        self.assertEqual((d4r / 'engine/k/weights.bin').read_bytes(), b'a built model')
        self.assertEqual((d4r / 'd4r.ini').read_bytes().decode().replace('Backend=dlssg', 'Backend = off'), newer)
        self.assertEqual(self.ini(game), installed)
        self.assertEqual(len(self.backups(game)), 1)
        self.run_script(d4r / 'uninstall.ps1', '-Yes')
        self.assertEqual(self.ini(game).decode(), INI)
        for path in package.rglob('*'):
            if path.is_file():
                path.chmod(stat.S_IWRITE)

    def test_from_a_proxy_install(self):
        """OptiScaler was replaced by a stock one, d4r's INI values and d4r folder are still there"""
        host = r'C:\Games\X\d4r\fg\dlssg\nvngx.dll_dlssg_host.dll'
        for number, (route, frame_generation) in enumerate(((r'd4r\nvngx.dll', ('false', 'nofg', 'nofg', 'auto')),
                                                           (host, ('true', 'Upscaler', 'DLSSG', 'None')))):
            with self.subTest(route=route):
                enabled, source, output, replacement = frame_generation
                ini = replaced(INI, {'NvngxPath=auto': f'NvngxPath={route}', 'Dx12Upscaler=auto': 'Dx12Upscaler=dlss',
                                     '\nEnabled=auto': f'\nEnabled={enabled}', 'FGInput=auto': f'FGInput={source}',
                                     'FGOutput=auto': f'FGOutput={output}', 'FGNvngxReplacement=auto': f'FGNvngxReplacement={replacement}'})
                game = self.game(f'moved{number}', ini=ini)
                write(game / 'd4r/nvngx.dll', b'MZ proxy')
                out = self.install(self.package(self.tmp / f'package{number}'), '-Game', game)
                self.assertIn('left from another d4r install', out)
                self.assertEqual(self.ini(game).decode(), replaced(INI, BASE_KEYS))
                self.run_script(game / 'OptiScaler/plugins/d4r/uninstall.ps1', '-Yes')
                self.assertEqual(self.ini(game).decode(), INI)   # not back to the route that is gone
        # "dlss" without d4r's route is the user's choice
        game = self.game('user', ini=INI.replace('Dx12Upscaler=auto', 'Dx12Upscaler=dlss'))
        self.install(self.package(self.tmp / 'package'), '-Game', game)
        self.assertIn('Dx12Upscaler=dlss', self.ini(game).decode())

    def test_running_game(self):
        real = Path(os.environ['SystemRoot']) / 'System32/version.dll'
        package = self.package(self.tmp / 'package')
        holder = [sys.executable, '-c', 'import ctypes, sys; ctypes.WinDLL(sys.argv[1]); print("loaded", flush=True); sys.stdin.read()']
        game = self.game()
        self.install(package, '-Game', game)
        asi = game / 'OptiScaler/plugins/d4r.asi'
        shutil.copyfile(real, asi)
        installed = tree(game)
        process = subprocess.Popen([*holder, str(asi)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            self.assertEqual(process.stdout.readline().strip(), b'loaded')
            self.assertIn('is in use. Close the game', self.install(package, '-Game', game, ok=False))
            self.assertIn('is in use. Close the game', self.run_script(asi.parent / 'd4r/uninstall.ps1', '-Yes', ok=False))
            self.assertEqual(tree(game), installed)
        finally:
            process.communicate()
        self.install(package, '-Game', game)
        self.assertEqual(asi.read_bytes(), b'MZ d4r plugin 1')

    def test_read_only_ini(self):
        game = self.game()
        ini = game / 'OptiScaler.ini'
        ini.chmod(stat.S_IREAD)
        self.install(self.package(self.tmp / 'package'), '-Game', game)
        self.assertEqual(self.ini(game).decode(), replaced(INI, BASE_KEYS))
        self.assertFalse(ini.stat().st_mode & stat.S_IWRITE)
        ini.chmod(stat.S_IWRITE)

    def test_utf16_ini_is_refused(self):
        game = self.game(ini=INI.encode('utf-16'))
        before = tree(game)
        self.assertIn('UTF-16', self.install(self.package(self.tmp / 'package'), '-Game', game, ok=False))
        self.assertEqual(tree(game), before)

    def test_missing_dlss_dll_is_reported(self):
        game = self.game()
        package = self.package(self.tmp / 'package')
        out = self.install(package, '-Game', game, '-EngineOnly', ok=False)   # no model builder in this package
        self.assertIn('no engine-model builder', out)
        write(package / 'd4r/tools/build-engine-models.py', 'print("none")\n')
        out = self.install(package, '-Game', game)
        self.assertNotIn('Warning', out)

    def test_optipatcher_of_the_user_stays(self):
        game = self.game()
        mine = write(game / 'OptiScaler/plugins/OptiPatcher_v0.30.asi', b'my version')
        out = self.run_script(self.package(self.tmp / 'package') / 'install.ps1', *QUIET[:-1], '-Game', game)
        self.assertIn('OptiPatcher is already installed.', out)
        self.assertEqual(mine.read_bytes(), b'my version')

    def test_full_release_is_unchanged(self):
        """without d4r\\optiscaler_plugin.ps1 (the proxy release) nothing of the plugin applies"""
        game = self.game(data=b'MZ patched OptiScaler')
        files = {'install.ps1': self.installer(), 'uninstall.ps1': (ROOT / 'uninstall.ps1').read_bytes(), 'd4r/nvngx.dll': b'MZ',
                 'd4r/d4r.ini': b'[DLSS]\n', 'd4r/optiscaler.settings': b'Upscalers.Dx12Upscaler=dlss\nLibraries.NvngxPath=d4r\\nvngx.dll\n'}
        for name, data in files.items():
            write(game / name, data)
        listed = {**files, 'dxgi.dll': b'MZ patched OptiScaler'}
        write(game / 'd4r/package-files.sha256', ''.join(f'{sha(d)}  {n}\n' for n, d in listed.items()))
        self.assertIn('-Game is for the plugin package', self.install(game, '-Game', game, ok=False))
        self.run_script(game / 'install.ps1', *QUIET, game)   # the folder as the only positional argument
        text = self.ini(game).decode()
        self.assertIn('Dx12Upscaler=dlss\n', text)
        self.assertIn('NvngxPath=d4r\\nvngx.dll\n', text)
        self.assertFalse((game / 'd4r/plugin-install.txt').exists())
        self.assertFalse((game / 'OptiScaler/plugins/d4r.asi').exists())
        self.run_script(game / 'uninstall.ps1', '-Yes')
        self.assertEqual(set(tree(game)), {'Game.exe'})


@unittest.skipUnless(WINDOWS, 'Windows PowerShell installer')
class FrameGenerationTests(PluginCase):
    def keys(self, game, package, *groups):
        script = write(self.tmp / 'keys.ps1', "param($Helper, $Ini, $Runtime, $Groups)\n$ErrorActionPreference = 'Stop'\n"
                       "function Fail([string]$m) { Write-Host $m; exit 1 }\nfunction Interactive { $false }\n"
                       ". $Helper\nforeach ($group in $Groups -split ',') { Set-PluginKeys $Ini $Runtime $group }\n")
        runtime = package / 'd4r'
        return self.run_script(script, runtime / 'optiscaler_plugin.ps1', game / 'OptiScaler.ini', runtime, ','.join(groups))

    def test_frame_generation_keys(self):
        for number, (changes, expected, told) in enumerate((
                ({}, FG_KEYS, False),
                ({'FGInput=auto': 'FGInput=nofg', 'FGOutput=auto': 'FGOutput=nofg'}, FG_KEYS, False),
                ({'FGInput=auto': 'FGInput=fsrfg', 'FGOutput=auto': 'FGOutput=xefg'},
                 {'FGNvngxReplacement=auto': 'FGNvngxReplacement=D4R'}, True),
                ({'FGOutput=auto': 'FGOutput=dlssg', 'FGNvngxReplacement=auto': 'FGNvngxReplacement=nukems'}, {}, True),
                ({'ForceReflex=auto': 'ForceReflex=1'}, FG_KEYS, False))):
            with self.subTest(changes=changes):
                before = replaced(INI, changes)
                game = self.game(f'fg{number}', ini=before)
                package = self.package(self.tmp / f'package{number}')
                out = self.keys(game, package, 'fg')
                self.assertEqual('already has a frame generation choice' in out, told)
                wanted = before.replace('FGInput=nofg', 'FGInput=auto').replace('FGOutput=nofg', 'FGOutput=auto')
                after = replaced(wanted, {k: v for k, v in expected.items() if k in wanted})
                self.assertEqual(self.ini(game).decode(), after)
                # again: nothing new, and no advice about a choice that is d4r's own
                out = self.keys(game, package, 'fg')
                self.assertEqual(self.ini(game).decode(), after)
                self.assertEqual('already has a frame generation choice' in out, told)

    def test_undo(self):
        game = self.game()
        package = self.package(self.tmp / 'package')
        self.install(package, '-Game', game)
        d4r = game / 'OptiScaler/plugins/d4r'
        self.keys(game, d4r.parent, 'fg')
        self.assertEqual(self.ini(game).decode(), replaced(replaced(INI, BASE_KEYS), FG_KEYS))
        # Streamline as the installer adds and logs it, and one file of the user's
        streamline = game / 'OptiScaler/streamline'
        ours = write(streamline / 'sl.common.dll', b'streamline')
        write(d4r / 'installed-files.sha256', f'{sha(b"streamline")}  {ours.as_posix()}\n')
        self.run_script(d4r / 'uninstall.ps1', '-Yes')
        self.assertEqual(self.ini(game).decode(), INI)
        self.assertFalse(streamline.exists())

    def test_own_dlssg_keys(self):
        """the ini before; what the user or OptiScaler's menu did after a first run with FIRST; the ini after a native run"""
        menu = {'FGInput=nvngxfg': 'FGInput=NvngxFG', 'FGOutput=nofg': 'FGOutput=auto', 'ForceReflex=0': 'ForceReflex=auto',
                '0x2C05': '0x2c05'}   # saved: its own defaults become auto
        old, native = replaced(INI, FG_KEYS), replaced(INI, NATIVE_KEYS)
        off = {'FGInput=Upscaler': 'FGInput=auto', 'FGOutput=DLSSG': 'FGOutput=auto'}
        for number, (first, changes, expected, told) in enumerate((
                (None, {}, native, False),
                (None, {'FGInput=auto': 'FGInput=nofg', 'FGOutput=auto': 'FGOutput=nofg'}, native, False),
                (None, {'FGInput=auto': 'FGInput=fsrfg', 'FGOutput=auto': 'FGOutput=xefg'}, None, True),
                (None, {'FGInput=auto': 'FGInput=NvngxFG'}, native.replace('nvngxfg', 'NvngxFG'), False),
                (None, {'SpoofedDeviceId=auto': 'SpoofedDeviceId=0x2684', 'ForceReflex=auto': 'ForceReflex=1'},
                 native.replace('0x2C05', '0x2684').replace('ForceReflex=0', 'ForceReflex=1'), False),
                ('fg', {}, native, False),   # an install from before the native route
                ('fg', {'ForceReflex=2': 'ForceReflex=1', 'LowLatencyOutput=4': 'LowLatencyOutput=auto'},
                 native.replace('ForceReflex=0', 'ForceReflex=1').replace('LowLatencyOutput=2', 'LowLatencyOutput=auto'), False),
                ('fg', {'FGOutput=DLSSG': 'FGOutput=FSRFG'}, replaced(old, {'FGOutput=DLSSG': 'FGOutput=FSRFG'}), True),
                ('fg', off, replaced(old, off), True),
                ('fg', {'FGInput=Upscaler': 'FGInput=NvngxFG', 'FGOutput=DLSSG': 'FGOutput=auto'},
                 replaced(native, {'FGInput=nvngxfg': 'FGInput=NvngxFG', 'FGOutput=nofg': 'FGOutput=auto'}), False),
                ('native', menu, replaced(native, menu), False),
                ('native', {'LowLatencyOutput=2': 'LowLatencyOutput=auto'},
                 replaced(native, {'LowLatencyOutput=2': 'LowLatencyOutput=auto'}), False))):
            with self.subTest(first=first, changes=changes):
                game = self.game(f'own{number}')
                package = self.package(self.tmp / f'package{number}')
                if first:
                    self.keys(game, package, first)
                changed = replaced(self.ini(game).decode(), changes)
                write(game / 'OptiScaler.ini', changed)
                if expected is None:
                    expected = replaced(changed, {'FGNvngxReplacement=auto': 'FGNvngxReplacement=D4R'})
                out = self.keys(game, package, 'native', 'native')   # again: nothing new
                self.assertEqual(self.ini(game).decode(), expected)
                self.assertEqual(out.count('DLSSG via Nvngx'), 2 * told)
                self.assertTrue(out.rstrip().endswith('nothing to change for frame generation.'), out)

    def test_own_dlssg_gone_again(self):
        menu = {'FGOutput=nofg': 'FGOutput=auto', 'ForceReflex=0': 'ForceReflex=auto'}
        for number, changes in enumerate(({}, menu)):
            with self.subTest(changes=changes):
                game = self.game(f'gone{number}')
                package = self.package(self.tmp / f'package{number}')
                self.keys(game, package, 'native')
                write(game / 'OptiScaler.ini', replaced(self.ini(game).decode(), changes))
                self.keys(game, package, 'fg')
                self.assertEqual(self.ini(game).decode(), replaced(INI, FG_KEYS))

    def test_driver_pacing_keys(self):
        """the group of a first run; what the user or OptiScaler's menu did after it; the next run's group; the ini after it"""
        native, driver = replaced(INI, NATIVE_KEYS), replaced(INI, DRIVER_KEYS)
        saved = {'ForceReflex=0': 'ForceReflex=auto', '0x2C05': '0x2c05'}   # OptiScaler saves its own defaults as auto
        picked = {'FGInput=nvngxfg': 'FGInput=dlssg', 'FGOutput=nofg': 'FGOutput=flipmeter'}
        other = {'FGInput=auto': 'FGInput=fsrfg', 'FGOutput=auto': 'FGOutput=xefg'}
        for number, (first, changes, group, expected, told) in enumerate((
                (None, {}, 'driver', driver, False),
                (None, other, 'driver', replaced(INI, {**other, 'FGNvngxReplacement=auto': 'FGNvngxReplacement=D4R'}), True),
                ('native', {}, 'driver', driver, False),
                ('native', {**saved, 'FGOutput=nofg': 'FGOutput=auto'}, 'driver', replaced(driver, saved), False),
                ('native', picked, 'driver', driver, False),   # in OptiScaler's menu: the rest is still the other route's
                ('native', {'LowLatencyOutput=2': 'LowLatencyOutput=8'}, 'driver',
                 driver.replace('LowLatencyOutput=3', 'LowLatencyOutput=8'), False),
                ('fg', {}, 'driver', driver, False),
                ('driver', saved, 'driver', replaced(driver, saved), False),
                ('driver', {'FGOutput=flipmeter': 'FGOutput=xefg'}, 'driver', driver.replace('flipmeter', 'xefg'), True),
                ('driver', {}, 'native', native, False),
                ('driver', saved, 'native', replaced(native, saved), False),
                ('driver', {}, 'fg', replaced(INI, FG_KEYS), False))):
            with self.subTest(first=first, changes=changes, group=group):
                game = self.game(f'driver{number}')
                package = self.package(self.tmp / f'package{number}')
                if first:
                    self.keys(game, package, first)
                write(game / 'OptiScaler.ini', replaced(self.ini(game).decode(), changes))
                out = self.keys(game, package, group, group)   # again: nothing new
                self.assertEqual(self.ini(game).decode(), expected)
                self.assertEqual(out.count('DLSSG via Streamline", the FG output "Flip Meter"'), 2 * told)
                self.assertTrue(out.rstrip().endswith('nothing to change for frame generation.'), out)
        # all of it picked in OptiScaler's menu: a run changes nothing, but takes it over, so the next one can go back
        game, package = self.game('menu'), self.package(self.tmp / 'menu package')
        self.keys(game, package, 'native')
        write(game / 'OptiScaler.ini', driver)
        self.assertIn('nothing to change', self.keys(game, package, 'driver'))
        self.assertIn('FGInput=nvngxfg', self.keys(game, package, 'native'))
        self.assertEqual(self.ini(game).decode(), native)

    def test_both_installers_write_the_same(self):
        for number, (own, first, changes) in enumerate((
                (False, False, {}), (True, False, {}), (True, True, {}), (True, True, {'FGOutput=DLSSG': 'FGOutput=XeFG'}),
                (True, True, {'SpoofHAGS=true': 'SpoofHAGS=false'}), (True, True, {'FGInput=Upscaler': 'FGInput=auto'}))):
            with self.subTest(own=own, first=first, changes=changes):
                results = []
                for name in ('ps', 'py'):
                    game = self.game(f'{name}{number}/Title/Project/Binaries/Win64')
                    plugins = self.package(game / 'OptiScaler/plugins', {f'd4r/{n}': (ROOT / 'packaging' / n).read_bytes()
                                                                        for n in ('d4r_asi_install.py', 'd4r-features.py')})
                    write(game / 'OptiScaler/streamline/sl.dlss_g.dll', b'')   # OptiScaler's, not the game's
                    (game.parents[2] / 'Engine').mkdir()

                    def run(native):
                        if name == 'ps':
                            return self.keys(game, plugins, 'native' if native else 'fg')
                        # on Linux the game's own DLSS-G is only used when asked for (d4r_asi_install.py own_dlssg)
                        result = subprocess.run([sys.executable, '-B', str(plugins / 'd4r/d4r_asi_install.py'), '--fg', str(plugins)],
                                                capture_output=True, text=True, env={**os.environ, 'D4R_OWN_DLSSG': '1'})
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    if first:
                        run(False)
                    write(game / 'OptiScaler.ini', replaced(self.ini(game).decode(), changes))
                    if own:
                        write(game.parents[2] / UNREAL / 'sl.dlss_g.dll', b'')
                    run(own)
                    results.append([l for l in self.ini(game).decode().splitlines() if not l.startswith(WINDOWS_ONLY)])
                self.assertEqual(*results)
                self.assertIn('FGNvngxReplacement=D4R', results[0])

    def fg_files(self):
        """install.ps1 with fg_install.py, a stand-in for the kernel translation and this Python"""
        names = FrameGenerationSetupTests.NAMES
        for name in names:
            write(self.cache / 'nvidia/dlssg' / name, b'new ' + name.encode())
        text = self.installer().decode()
        for name in names:
            text, count = re.subn(rf"('{re.escape(name)}' = )'[0-9a-f]{{64}}'", rf"\1'{sha(b'new ' + name.encode())}'", text)
            self.assertEqual(count, 1, name)
        text = text.replace('function Get-Python {', f"function Get-Python {{ return '{sys.executable}'", 1)
        files = {f'd4r/{name}': b'fixture' for name in FrameGenerationSetupTests.FILES}
        files.update({'d4r/fg/dlssg/tools/dlssg_setup.py': b'', 'install.ps1': text.encode(),
                      'd4r/tools/fg_install.py': (ROOT / 'packaging/windows/fg_install.py').read_bytes()})
        return files

    def test_whole_install(self):
        package = self.package(self.tmp / 'package', self.fg_files())
        for name, exe, dlls in (('flat', 'Flat/bin/x64', 'Flat/bin/x64'), ('unreal', 'Title/Project/Binaries/Win64', f'Title/{UNREAL}'),
                                ('none', 'Other/bin/x64', None)):
            with self.subTest(name):
                game = self.game(exe)
                if dlls:
                    for dll in ('sl.dlss_g.dll', 'nvngx_dlssg.dll', 'sl.interposer.dll'):
                        write(self.tmp / dlls / dll, b'')
                before = tree(game)
                expected = replaced(replaced(INI, BASE_KEYS), NATIVE_KEYS if dlls else FG_KEYS)
                for _ in range(2):
                    out = self.run_script(package / 'install.ps1', '-Yes', '-NoEngine', '-NoFsrRr', '-NoOptiPatcher', '-Game', game,
                                          env={'D4R_GPU_ARCH': 'gfx1201'})
                    self.assertEqual(self.ini(game).decode(), expected)
                    self.assertEqual('has its own DLSS Frame Generation' in out, bool(dlls))
                    self.assertNotIn('not set up', out)
                self.run_script(game / 'OptiScaler/plugins/d4r/uninstall.ps1', '-Yes')
                self.assertEqual({k: v for k, v in tree(game).items() if 'backup' not in k}, before)

    def test_plugin_driver_pacing(self):
        """-FramePacing driver, a run without it, one after a choice in OptiScaler's menu, normal again, and the uninstall"""
        package = self.package(self.tmp / 'package', self.fg_files())
        base = replaced(INI, BASE_KEYS)
        native, driver = replaced(base, NATIVE_KEYS), replaced(base, DRIVER_KEYS)
        menu = {'FGInput=nvngxfg': 'FGInput=dlssg', 'FGOutput=nofg': 'FGOutput=flipmeter'}

        def run(game, expected, *args, arch='gfx1201'):
            out = self.run_script(package / 'install.ps1', '-Yes', '-NoEngine', '-NoFsrRr', '-NoOptiPatcher', '-Game', game, *args,
                                  env={'D4R_GPU_ARCH': arch})
            self.assertNotIn('not set up', out)
            self.assertEqual(self.ini(game).decode(), expected)
            self.assertEqual("AMD's driver times the frames" in out, expected == driver)
            self.assertFalse((game / 'OptiScaler/custom').exists())   # d4r.asi is OptiScaler's provider already
            return out
        game = self.game('Own/bin/x64')
        write(game / 'sl.dlss_g.dll', b'')
        before = tree(game)
        run(game, driver, '-FramePacing', 'driver')
        run(game, driver)
        run(game, native, '-FramePacing', 'normal')
        run(game, native)
        write(game / 'OptiScaler.ini', replaced(native, menu))
        run(game, driver)
        self.assertIn('normal frame pacing', run(game, native, arch='gfx1101'))   # another card since
        run(game, driver, '-FramePacing', 'driver')
        self.run_script(game / 'OptiScaler/plugins/d4r/uninstall.ps1', '-Yes')
        self.assertEqual({k: v for k, v in tree(game).items() if 'backup' not in k}, before)
        self.assertIn('normal frame pacing', run(self.game('Other/bin/x64'), replaced(base, FG_KEYS), '-FramePacing', 'driver'))
        # the flip meter with another input is a choice of the user's, not this route
        other = {'FGInput=auto': 'FGInput=upscaler', 'FGOutput=auto': 'FGOutput=flipmeter'}
        game = self.game('Mine/bin/x64', ini=replaced(INI, other))
        write(game / 'sl.dlss_g.dll', b'')
        out = run(game, replaced(base, {**other, 'FGNvngxReplacement=auto': 'FGNvngxReplacement=D4R'}))
        self.assertIn('already has a frame generation choice', out)

    def test_full_release_driver_pacing(self):
        """install.cmd -FramePacing driver in the full release, a run without it, normal again, and the uninstall"""
        files = self.fg_files()
        game = self.game(data=b'MZ patched OptiScaler')
        write(game / 'sl.dlss_g.dll', b'')
        files.update({'install.cmd': (ROOT / 'install.cmd').read_bytes(), 'uninstall.ps1': (ROOT / 'uninstall.ps1').read_bytes(),
                      'd4r/d4r.ini': (ROOT / 'packaging/d4r.ini').read_bytes(),
                      'd4r/optiscaler.settings': b'Libraries.NvngxPath=d4r\\nvngx.dll\n'})
        for name, data in files.items():
            write(game / name, data)
        write(game / 'd4r/package-files.sha256', ''.join(f'{sha(d)}  {n}\n' for n, d in {**files, 'dxgi.dll': b'MZ patched OptiScaler'}.items()))
        provider = game / 'OptiScaler/custom/d4r/dlssg/_nvngx.dll_dlssg_host.dll'
        for args, driver in ((('-FramePacing', 'driver'), True), ((), True), (('-FramePacing', 'normal'), False), ((), False)):
            with self.subTest(args):
                out = self.run_script(game / 'install.cmd', '-Yes', '-NoEngine', '-NoFsrRr', '-NoOptiPatcher', *args, cmd=True,
                                      env={'D4R_GPU_ARCH': 'gfx1201'})
                self.assertNotIn('not set up', out)
                self.assertEqual("AMD's driver times the frames" in out, driver)
                self.assertEqual('FGOutput=flipmeter' in self.ini(game).decode(), driver)
                self.assertEqual(provider.is_file(), driver)
        self.assertIn('FramePacing', self.run_script(game / 'install.cmd', '-FramePacing', 'fast', cmd=True, ok=False))
        self.run_script(game / 'install.cmd', '-Yes', '-NoEngine', '-NoFsrRr', '-NoOptiPatcher', '-FramePacing', 'driver', cmd=True,
                        env={'D4R_GPU_ARCH': 'gfx1201'})
        self.run_script(game / 'uninstall.ps1', '-Yes')
        self.assertEqual(set(tree(game)), {'Game.exe', 'sl.dlss_g.dll'})


@unittest.skipUnless(WINDOWS, 'Windows PowerShell installer')
class CheckTests(PluginCase):
    """packaging/d4r-check.ps1, d4r's check of an install of the full release"""
    def test_ngx_route(self):
        """the shim or, with frame generation set up, the DLSS-G host is right for NvngxPath, and nothing else"""
        game = self.game(ini=None)
        script = write(game / 'd4r/d4r-check.ps1', (ROOT / 'packaging/d4r-check.ps1').read_bytes())
        host = write(game / 'd4r/fg/dlssg/nvngx.dll_dlssg_host.dll', b'')
        shim_ok, host_ok, wrong = r'ok .*\(d4r shim\)', r'ok .*\(DLSS-G host, then the d4r shim\)', 'CONFIG .*NGX routing'
        for path, line in ((game / 'd4r/nvngx.dll', shim_ok), (host, host_ok), ('d4r/fg/dlssg/nvngx.dll_dlssg_host.dll', host_ok),
                           ('d4r\\ngx\\_nvngx.dll', wrong), (self.tmp / host.name, wrong)):
            with self.subTest(path):
                write(game / 'OptiScaler.ini', f'[Libraries]\r\nNvngxPath={path}\r\n')
                out = self.run_script(script, ok=False)     # the dummy install lacks other files
                self.assertRegex(out, line)
                self.assertEqual('CONFIG' in out, line == wrong, out)
                self.assertNotRegex(out, 'MISSING .*dlssg_host')
        host.unlink()
        write(game / 'OptiScaler.ini', f'[Libraries]\r\nNvngxPath={host}\r\n')
        self.assertRegex(self.run_script(script, ok=False), r'MISSING .*dlssg_host.*run install.cmd again')


@unittest.skipUnless(WINDOWS, 'Windows PowerShell installer')
class BundledPythonTests(PluginCase):
    """install.ps1's Get-Python with the release's archives (small stand-ins: a real python.exe is not needed here)"""
    def archive(self, files):
        data = io.BytesIO()
        with zipfile.ZipFile(data, 'w') as z:
            for name, content in files.items():
                z.writestr(name, content)
        return data.getvalue()

    def runtime(self, damage=False):
        """a d4r folder with both archives, install.ps1's Python functions with their hashes, and a script around them"""
        text = (ROOT / 'install.ps1').read_bytes().decode('utf-8').replace('\r\n', '\n')
        version = re.search(r"(?m)^\$PythonVersion = '([0-9.]+)'", text)[1]
        # where.exe stands in for python.exe: like it, it starts, and it fails on arguments it does not know
        archives = {'Python': self.archive({'python.exe': b'fixture', 'python314.zip': b'standard library', 'python314._pth': b'isolated'}),
                    'Numpy': self.archive({'numpy/__init__.py': b'', 'numpy-1.dist-info/METADATA': b''})}
        runtime = self.tmp / 'd4r release'
        pins = []
        for pin, data in archives.items():
            url = re.search(rf'(?m)^\${pin}Url = ["\'](.*)["\']', text)[1].replace('$PythonVersion', version)
            write(runtime / 'python' / url.split('/')[-1], b'damaged' if damage else data)
            pins.append(f"${pin}Url = '{url}'; ${pin}Sha256 = '{sha(data)}'")
        functions = text[text.index('function Get-Python {'):text.index('function Install-Engine {')]
        helpers = '\n'.join(re.search(rf'(?ms)^function {name}\b.*?(?:^}}|}}$)', text)[0] for name in ('Sha256', 'Valid', 'Verify'))
        tests = '''
function Test-Python([string]$Dir) { Test-Path -LiteralPath (Join-Path $Dir 'Lib\\site-packages\\numpy\\__init__.py') }
function Fail([string]$Message) { Write-Host "failed: $Message"; exit 1 }
function Download([string]$Url, [string]$Path) { Fail "download $Url" }
$first = Get-Python; $script:PythonExe = $null; $second = Get-Python
Write-Host "python=$first"; Write-Host "same=$($first -eq $second)"
Write-Host "home=[$env:PYTHONHOME] path=[$env:PYTHONPATH] user=[$env:PYTHONNOUSERSITE]"
'''
        script = write(self.tmp / 'python-test.ps1', '\n'.join([
            "$ErrorActionPreference = 'Stop'", f"$PythonVersion = '{version}'", *pins, f"$Runtime = '{runtime}'",
            '$Cache = $env:D4R_CACHE_DIR', f"$Tmp = '{self.tmp}'", helpers, functions, tests]).encode())
        return script, version

    def test_unpacks_once_and_ignores_the_users_python(self):
        script, version = self.runtime()
        out = self.run_script(script, env={'PYTHONHOME': r'C:\nowhere', 'PYTHONPATH': r'C:\elsewhere'})
        folder = self.cache / f'python-{version}'
        self.assertIn(f'python={folder}\\python.exe', out)
        self.assertIn('same=True', out)
        self.assertEqual(out.count('Unpacking the installer'), 1)
        self.assertIn('home=[] path=[] user=[1]', out)
        self.assertTrue((folder / 'Lib/site-packages/numpy/__init__.py').is_file())
        self.assertFalse((folder / 'python314._pth').exists())
        self.assertFalse((self.cache / f'python-{version}.tmp').exists())
        # a folder that an interrupted install left is replaced
        (folder / 'Lib/site-packages/numpy/__init__.py').unlink()
        write(self.cache / f'python-{version}.tmp' / 'half', b'')
        self.assertIn('same=True', self.run_script(script))
        self.assertFalse((self.cache / f'python-{version}.tmp').exists())

    def test_damaged_archives_are_downloaded_again(self):
        script, version = self.runtime(damage=True)
        out = self.run_script(script, ok=False)
        self.assertIn(f'python-{version}-embed-amd64.zip is missing or damaged', out)
        self.assertIn('failed: download https://www.python.org/', out)
        self.assertFalse((self.cache / f'python-{version}').exists())

    def test_installer_asks_for_no_other_python(self):
        text = (ROOT / 'install.ps1').read_text(encoding='utf-8')
        self.assertNotRegex(text, r"'py', '-3'|Get-Command (py|python)\b")
        packager = (ROOT / 'scripts/package_release_windows.sh').read_text(encoding='utf-8')
        self.assertIn('cp "$PYTHON_ZIP" "$NUMPY_WHEEL" "$STAGE/d4r/python/"', packager)
        for name in ('Python', 'numpy'):
            self.assertIn(f'"$L/{name}-LICENSE.txt"', packager)

    def test_both_frame_generation_models_from_install_sh_s_dll(self):
        text = (ROOT / 'install.ps1').read_text(encoding='utf-8')
        pin = re.search(r"'nvngx_dlssg\.dll' = '([0-9a-f]{64})'", text)[1]
        self.assertIn(f'"nvngx_dlssg.dll {pin}"', (ROOT / 'install.sh').read_text(encoding='utf-8'))
        self.assertIn("$dlssg = Join-Path $dir 'nvngx_dlssg.dll'", text)
        self.assertIn('--full $dlssg --lite $dlssg', text)


class FrameGenerationSetupTests(unittest.TestCase):
    """packaging/windows/fg_install.py with a stand-in for the kernel translation"""
    NAMES = ('sl.interposer.dll', 'sl.common.dll', 'sl.dlss_g.dll', 'sl.reflex.dll', 'sl.pcl.dll', 'nvngx_dlssg.dll')
    FILES = ('fg/dlssg/nvngx.dll_dlssg_host.dll', 'fg/dlssg/nvxrt-scan.exe', 'fg/dlssg/bin/spirv-val.exe',
             'tools/models/bin/glslangValidator.exe', 'nvngx.dll')

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name).resolve()

    def runtime(self, folder):
        for name in self.FILES:
            write(folder / name, b'fixture')
        write(folder / 'fg/dlssg/tools/dlssg_setup.py', '')
        write(folder / 'd4r.ini', (ROOT / 'packaging/d4r.ini').read_bytes())
        for name in self.NAMES:
            write(self.tmp / 'sl' / name, b'new ' + name.encode())
        write(self.tmp / 'full.dll', b'full')
        return folder

    def run_setup(self, runtime, *args, code=0, arch='gfx1101'):
        environment = {**os.environ, 'D4R_GPU_ARCH': arch, 'LOCALAPPDATA': str(self.tmp / 'local')}
        result = subprocess.run([sys.executable, '-B', str(ROOT / 'packaging/windows/fg_install.py'), str(runtime), '--full',
                                 str(self.tmp / 'full.dll'), '--lite', str(self.tmp / 'sl/nvngx_dlssg.dll'), '--streamline',
                                 str(self.tmp / 'sl'), *args], env=environment, capture_output=True, text=True)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result.stdout

    def test_plugin_mode(self):
        game = self.tmp / 'game'
        runtime = self.runtime(game / 'OptiScaler/plugins/d4r')
        write(game / 'OptiScaler.ini', INI)
        streamline = game / 'OptiScaler/streamline'
        write(streamline / 'sl.common.dll', b"the user's")
        write(streamline / 'sl.pcl.dll', b"an older d4r's")
        write(runtime / 'installed-files.sha256', sha(b"an older d4r's") + '  OptiScaler/streamline/sl.pcl.dll\n')
        plugin = ('--plugin', '--opti-dir', str(game / 'OptiScaler'), '--game', str(game))
        out = self.run_setup(runtime, *plugin)
        self.assertIn('kept your own', out)
        self.assertIn("in OptiScaler's menu", out)
        self.assertEqual((game / 'OptiScaler.ini').read_bytes().decode(), INI)   # install.ps1's part
        self.assertFalse((runtime / 'd4r_dlssg_next.dll').exists())
        self.assertEqual({p.name: p.read_bytes() for p in streamline.iterdir()},
                         {**{n: b'new ' + n.encode() for n in self.NAMES}, 'sl.common.dll': b"the user's"})
        self.assertEqual((runtime / 'fg/dlssg/full/nvngx_dlssg.dll').read_bytes(), b'full')
        self.assertIn('Backend=dlssg', (runtime / 'd4r.ini').read_text(encoding='utf-8'))
        # the exit code tells install.ps1 that the game has its own DLSS-G
        write(game / 'sl.dlss_g.dll', b'')
        self.assertIn('has its own DLSS Frame Generation', self.run_setup(runtime, *plugin, code=4))
        self.assertEqual((game / 'OptiScaler.ini').read_bytes().decode(), INI)

    def test_proxy_mode_is_unchanged(self):
        game = self.tmp / 'game'
        runtime = self.runtime(game / 'd4r')
        write(game / 'OptiScaler.ini', INI)
        write(game / 'OptiScaler/streamline/sl.common.dll', b'before')
        self.run_setup(runtime)
        text = (game / 'OptiScaler.ini').read_bytes().decode()
        self.assertIn(f"NvngxPath={runtime / 'fg/dlssg/nvngx.dll_dlssg_host.dll'}\n", text)
        for line in ('FGInput=Upscaler', 'FGOutput=DLSSG', 'FGNvngxReplacement=None', 'UseFakenvapi=true', 'StreamlineSpoofing=false'):
            self.assertIn(line + '\n', text)
        self.assertEqual((runtime / 'd4r_dlssg_next.dll').read_bytes(), b'fixture')
        self.assertEqual((game / 'OptiScaler/streamline/sl.common.dll').read_bytes(), b'new sl.common.dll')

    def test_driver_pacing(self):
        """--frame-pacing driver: only on RDNA4 with the game's own DLSS-G, kept by later runs, undone by normal"""
        game = self.tmp / 'game'
        runtime = self.runtime(game / 'd4r')
        write(game / 'OptiScaler.ini', INI)
        provider = game / 'OptiScaler/custom/d4r/dlssg/_nvngx.dll_dlssg_host.dll'
        host, shim = runtime / 'fg/dlssg/nvngx.dll_dlssg_host.dll', runtime / 'nvngx.dll'

        def run(route, *args, arch='gfx1201'):
            out = self.run_setup(runtime, *args, arch=arch)
            text = (game / 'OptiScaler.ini').read_bytes().decode()
            driver = route == shim
            self.assertIn(f'NvngxPath={route}\n', text)
            self.assertEqual('FGOutput=flipmeter\n' in text, driver)
            self.assertEqual("AMD's driver times the frames" in out, driver)
            self.assertEqual(provider.is_file(), driver)
            return out, text
        for arch, own in (('gfx1201', False), ('gfx1101', True)):
            if own:
                write(game / 'sl.dlss_g.dll', b'')
            self.assertIn('normal frame pacing', run(host, '--frame-pacing', 'driver', arch=arch)[0])
        normal = run(host)[1]
        text = run(shim, '--frame-pacing', 'driver')[1]
        for line in ('Enabled=auto', 'FGInput=dlssg', 'FGNvngxReplacement=d4r', 'LowLatencyOutput=3', 'ForceReflex=0',
                     'SpoofedDeviceId=0x2C05'):
            self.assertIn(line + '\n', text)
        write(host, b'a newer d4r')
        write(game / 'OptiScaler.ini', INI)   # as from the newer release's ZIP
        self.assertEqual(run(shim)[1], text)
        self.assertEqual(provider.read_bytes(), b'a newer d4r')
        self.assertEqual(run(host, '--frame-pacing', 'normal')[1], normal)
        self.assertFalse((game / 'OptiScaler/custom').exists())
        self.assertEqual(run(host)[1], normal)

    def test_driver_pacing_with_the_plugin(self):
        """d4r.asi is OptiScaler's provider already: the exit code tells install.ps1 which keys to set"""
        game = self.tmp / 'game'
        runtime = self.runtime(game / 'OptiScaler/plugins/d4r')
        write(game / 'OptiScaler.ini', INI)
        plugin = ('--plugin', '--opti-dir', str(game / 'OptiScaler'), '--game', str(game), '--frame-pacing')
        self.assertIn('normal frame pacing', self.run_setup(runtime, *plugin, 'driver', arch='gfx1201'))
        write(game / 'sl.dlss_g.dll', b'')
        self.assertIn('normal frame pacing', self.run_setup(runtime, *plugin, 'driver', code=4))
        self.assertIn("AMD's driver times the frames", self.run_setup(runtime, *plugin, 'driver', code=5, arch='gfx1201'))
        self.assertNotIn("AMD's driver", self.run_setup(runtime, *plugin, 'normal', code=4, arch='gfx1201'))
        self.assertFalse((game / 'OptiScaler/custom').exists())
        self.assertEqual((game / 'OptiScaler.ini').read_bytes().decode(), INI)

    def test_a_failed_kernel_compile_leaves_the_exit_code(self):
        """the host here is no DLL; the setup goes on and still tells install.ps1 about the game's own DLSS-G"""
        game = self.tmp / 'game'
        runtime = self.runtime(game / 'OptiScaler/plugins/d4r')
        write(runtime / 'fg/dlssg/translator/build_hlsl.py', '')
        write(game / 'OptiScaler.ini', INI)
        plugin = ('--plugin', '--opti-dir', str(game / 'OptiScaler'), '--game', str(game))
        self.assertIn('not all compiled', self.run_setup(runtime, *plugin))
        write(game / 'sl.dlss_g.dll', b'')
        self.assertIn('not all compiled', self.run_setup(runtime, *plugin, code=4))
        release = self.runtime(self.tmp / 'other/d4r')
        write(release / 'fg/dlssg/translator/build_hlsl.py', '')
        write(self.tmp / 'other/OptiScaler.ini', INI)
        self.assertIn('not all compiled', self.run_setup(release))


class LinuxConnectorTests(unittest.TestCase):
    """packaging/d4r_asi_install.py reads the same table; uninstall.sh undoes what it recorded"""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.game = Path(temporary.name).resolve() / 'my game'
        self.plugins = self.game / 'OptiScaler/plugins'
        self.d4r = self.plugins / 'd4r'
        for name in ('d4r_asi_install.py', 'plugin.settings', 'd4r.ini'):
            write(self.d4r / name, (ROOT / 'packaging' / name).read_bytes())
        write(self.d4r / 'nvngx.dll', b'MZ d4r')
        write(self.plugins / 'd4r.asi', b'MZ d4r')

    def connect(self, ini):
        write(self.game / 'OptiScaler.ini', ini)
        result = subprocess.run([sys.executable, '-B', str(self.d4r / 'd4r_asi_install.py'), str(self.plugins)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return (self.game / 'OptiScaler.ini').read_bytes().decode()

    def uninstall(self, *args):
        home = self.game.parent / 'home'
        home.mkdir(exist_ok=True)
        environment = {**os.environ, 'HOME': home.as_posix(), 'D4R_CACHE_DIR': (home / 'cache').as_posix()}
        result = subprocess.run(bash(ROOT / 'uninstall.sh', '--yes', *args, self.d4r), env=environment, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    @unittest.skipUnless(BASH, 'needs bash')
    def test_plugin_route_and_undo(self):
        for ini in (INI, INI.replace('\n', '\r\n')):
            with self.subTest(crlf='\r' in ini):
                self.setUp()
                newline = '\r\n' if '\r' in ini else '\n'
                after = self.connect(ini)
                self.assertEqual(after, replaced(INI, LINUX_KEYS).replace('\n', newline))   # Path: already the default folder
                self.assertEqual(self.connect(after), after)
                self.assertIn('[Upscalers] Dx12Upscaler: D4R -> auto', self.uninstall('--dry-run'))
                self.assertEqual((self.game / 'OptiScaler.ini').read_bytes().decode(), after)
                self.uninstall()
                self.assertEqual((self.game / 'OptiScaler.ini').read_bytes().decode(), ini)
                self.assertFalse(self.d4r.exists())

    @unittest.skipUnless(BASH, 'needs bash')
    def test_choices_and_the_old_route(self):
        after = self.connect(replaced(INI, {'Dx12Upscaler=auto': 'Dx12Upscaler=xess', 'LoadAsiPlugins=auto': 'LoadAsiPlugins=false'}))
        self.assertIn('Dx12Upscaler=xess\n', after)
        self.assertIn('LoadAsiPlugins=true\n', after)
        write(self.game / 'OptiScaler.ini', after.replace('RRUpscaler=D4R', 'RRUpscaler=dlssd'))
        self.uninstall()
        self.assertEqual((self.game / 'OptiScaler.ini').read_bytes().decode(), replaced(INI, {
            'Dx12Upscaler=auto': 'Dx12Upscaler=xess', 'LoadAsiPlugins=auto': 'LoadAsiPlugins=false', 'RRUpscaler=auto': 'RRUpscaler=dlssd'}))
        self.setUp()
        after = self.connect(replaced(INI, {'Dx12Upscaler=auto': 'Dx12Upscaler=dlss', 'NvngxPath=auto': r'NvngxPath=Z:\g\plugins\d4r.asi'}))
        self.assertEqual(after, replaced(INI, LINUX_KEYS))

    def test_legacy_optiscaler_keeps_its_route(self):
        after = self.connect('[Upscalers]\nDx12Upscaler=auto\n[Libraries]\nNvngxPath=auto\n[Plugins]\nPath=auto\nLoadAsiPlugins=auto\n')
        self.assertRegex(after, r'(?m)^NvngxPath=.*d4r\.asi$')
        self.assertIn('Dx12Upscaler=auto\n', after)
        self.assertIn('Enabled=true\n', after)
        self.assertFalse((self.d4r / 'plugin-install.txt').exists())


if __name__ == '__main__':
    unittest.main()
