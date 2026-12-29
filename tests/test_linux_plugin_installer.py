"""The Linux plugin package's installer and uninstaller (install.sh, uninstall.sh, packaging/d4r_asi_install.py), run for
real in fake game folders: the counterpart of test_windows_plugin_installer.py.

Every file is a small dummy, OptiScaler included (a file with the texts the installer looks for). The downloads come from
a fake cache whose hashes replace the pins in a copy of install.sh, and curl is a stand-in that fails, so nothing is
downloaded; HOME is a temporary folder, no model is built and no GPU is used. d4r's own Python is a stand-in for
d4r/d4r-python.sh that runs this one, and the python3 in PATH, the system's, only notes that it was called: no script may.
The real one is tested where its archives are in ~/.cache/d4r-python (package_release.sh puts them there). That OptiScaler really loads the plugin is
not tested here.
"""
import io
import json
import mmap
import os
from pathlib import Path
import re
import select
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest import mock

from platform_support import WINDOWS

if WINDOWS:
    raise unittest.SkipTest('the Linux plugin package')

import pty   # not on Windows

from test_windows_plugin_installer import FG_KEYS, INI, LINUX_KEYS, NATIVE_KEYS, OLD, STOCK, UNREAL, WINDOWS_ONLY, replaced, sha, tree, write

ROOT = Path(__file__).resolve().parents[1]
LINUX_FG_KEYS = {k: v for k, v in FG_KEYS.items() if not k.startswith(WINDOWS_ONLY)}
LINUX_NATIVE_KEYS = {k: v for k, v in NATIVE_KEYS.items() if not k.startswith(WINDOWS_ONLY)}
STREAMLINE = ('nvngx_dlssg.dll', 'sl.interposer.dll', 'sl.common.dll', 'sl.dlss_g.dll', 'sl.reflex.dll', 'sl.pcl.dll')
QUIET = ('--yes', '--no-engine', '--no-fg', '--no-fsr-rr', '--no-optipatcher')
ARCHIVES = Path(os.environ.get('D4R_PYTHON_DIR') or Path.home() / '.cache/d4r-python')
PAIR = {'d3d12.dll': b'MZ vkd3d', 'd3d12core.dll': b'MZ vkd3d core'}
OLD_PAIR = {'d3d12.dll': b'MZ vkd3d, loads d4r12core.dll', 'd4r12core.dll': b'MZ vkd3d core 1'}   # up to 2026-12-25


class PluginCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name).resolve()
        self.home, self.cache = self.tmp / 'home', self.tmp / 'cache'
        self.home.mkdir()
        self.nvidia = {'nvngx_dlss.dll': b'fake dlss', 'nvngx_dlssd.dll': b'fake dlssd', '_nvngx.dll': b'fake ngx'}
        self.streamline = {name: b'fake ' + name.encode() for name in STREAMLINE}
        for name, data in self.nvidia.items():
            write(self.cache / 'nvidia' / name, data)
        for name, data in self.streamline.items():
            write(self.cache / 'nvidia/dlssg' / name, data)
        curl = write(self.tmp / 'bin/curl', f'#!/bin/sh\necho "$@" >> "{self.tmp}/downloads"\nexit 22\n')
        curl.chmod(0o755)
        for file, script in {'bin/python3': f'#!/bin/sh\necho "$@" >> "{self.tmp}/system-python"\nexit 99\n',
                             'own/python3': f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'}.items():
            write(self.tmp / file, script).chmod(0o755)
        self.own_python = (f'd4r_python() {{\n  echo set up >> "{self.tmp}/own-python"\n'
                           f'  export PATH="{self.tmp}/own:$PATH"\n}}\n').encode()

    def tearDown(self):
        self.assertFalse((self.tmp / 'downloads').exists(), 'the installer tried to download')
        self.assertFalse((self.tmp / 'system-python').exists(), "the system's python3 was used")

    def installer(self):
        """install.sh with the fake files' hashes as its pins"""
        text = (ROOT / 'install.sh').read_text()
        version = re.search(r'(?m)^OPTIPATCHER_VERSION=(\S+)$', text)[1]
        write(self.cache / f'optipatcher/OptiPatcher_v{version}.asi', b'fake optipatcher')
        pins = {'DLSS': b'fake dlss', 'DLSSD': b'fake dlssd', 'NGX': b'fake ngx', 'OPTIPATCHER': b'fake optipatcher'}
        for pin, data in pins.items():
            text, count = re.subn(rf'(?m)^{pin}_SHA256=[0-9a-f]+$', f'{pin}_SHA256={sha(data)}', text)
            self.assertEqual(count, 1, pin)
        for name, data in self.streamline.items():
            text, count = re.subn(rf'(?m)^(  "{re.escape(name)}) [0-9a-f]+"$', rf'\1 {sha(data)}"', text)
            self.assertEqual(count, 1, name)
        return text.encode()

    def package(self, name='package', extra=None):
        folder = self.tmp / name
        # the GPU is made up, the rest of the feature script is real
        features = (ROOT / 'packaging/d4r-features.py').read_text()
        self.assertEqual(features.count('\n\ndef main():'), 1)
        features = features.replace('\n\ndef main():', "\n\ndef gpu_target():\n    return 'gfx1201'\n\n\ndef main():")
        files = {'d4r.asi': b'MZ d4r plugin 1', 'd4r/nvngx.dll': b'MZ d4r plugin 1', 'd4r/nvcuda.dll.so': b'ELF bridge',
                 'd4r/d4r_boot.dll': b'MZ boot', 'd4r/zluda/libcuda.so': b'ELF zluda',
                 'd4r/kernels/gfx1201/layer.hsaco': b'kernel 1', 'd4r/d4r-features.py': features.encode(),
                 'd4r/d4r-python.sh': self.own_python, 'd4r/python/python.tar.gz': b'archive 1',
                 'd4r/fg/dlssg/nvngx.dll_dlssg_host.dll': b'MZ host', 'd4r/fg/dlssg/layer/libVkLayer_nvxrt.so': b'ELF layer',
                 'd4r/fg/dlssg/layer/nvxrt_layer.json': b'{}', 'd4r/fg/dlssg/tools/dlssg-setup': b'echo translated\n',
                 'install.sh': self.installer(), 'uninstall.sh': (ROOT / 'uninstall.sh').read_bytes()}
        files.update({f'd4r/{n}': d for n, d in PAIR.items()})
        files.update({f'd4r/{n}': (ROOT / 'packaging' / n).read_bytes() for n in ('d4r.ini', 'plugin.settings', 'd4r_asi_install.py')})
        files.update(extra or {})
        files = {k: v for k, v in files.items() if v is not None}
        for file, data in files.items():
            write(folder / file, data)
        write(folder / 'd4r/package-files.sha256', ''.join(f'{sha(d)}  {n}\n' for n, d in sorted(files.items())))
        return folder

    def game(self, name='my game', dll='dxgi.dll', data=STOCK, ini=INI, extra=None):
        game = self.tmp / name
        for file, content in {'Game.exe': b'MZ game', dll: data, 'OptiScaler.ini': ini,
                              'OptiScaler/libxess.dll': b'MZ xess', **(extra or {})}.items():
            if content is not None:
                write(game / file, content)
        return game

    def environment(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith(('D4R_', 'XDG_'))}
        env.update(HOME=str(self.home), D4R_CACHE_DIR=str(self.cache), PYTHONDONTWRITEBYTECODE='1',
                   PATH=f"{self.tmp / 'bin'}{os.pathsep}{env['PATH']}", LC_ALL='C.UTF-8')
        return env

    def run_command(self, *command, ok=True):
        result = subprocess.run([str(c) for c in command], env=self.environment(), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=self.tmp)
        self.assertEqual(result.returncode == 0, ok, result.stdout)
        return result.stdout

    def install(self, package, *args, ok=True):
        return self.run_command('bash', package / 'install.sh', *(args or QUIET), ok=ok)

    def uninstall(self, folder, *args, ok=True):
        return self.run_command('bash', folder / 'uninstall.sh', '--yes', *args, ok=ok)

    def on_terminal(self, answers, *command):
        """COMMAND on a terminal of its own, with one of ANSWERS for each line that waits for one: (status, output)"""
        pid, terminal = pty.fork()
        if pid == 0:
            os.chdir(self.tmp)
            os.execvpe(str(command[0]), [str(c) for c in command], self.environment())
        output, answered, answers = b'', 0, list(answers)
        end = time.monotonic() + 60
        while time.monotonic() < end:
            if not select.select([terminal], [], [], 0.2)[0]:
                prompt = output[answered:].rsplit(b'\n', 1)[-1].strip()
                if prompt.endswith((b':', b']')):
                    os.write(terminal, (answers.pop(0) if answers else '').encode() + b'\n')
                    answered = len(output)
                continue
            try:
                data = os.read(terminal, 65536)
            except OSError:   # Linux: the other end is closed
                break
            if not data:
                break
            output += data
        os.close(terminal)
        text = output.decode(errors='replace').replace('\r\n', '\n')
        self.assertEqual(answers, [], text)
        return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), text

    def ini(self, game):
        return (game / 'OptiScaler.ini').read_bytes().decode()

    def files(self, game):
        """everything in the game but the INI backups, which stay"""
        return {n: d for n, d in tree(game).items() if '.d4r-backup.' not in n and not n.endswith('.d4r-uninstall-backup')}


class InstallTests(PluginCase):
    def test_install_second_run_and_uninstall(self):
        for number, original in enumerate((INI, '\ufeff' + INI.replace('\n', '\r\n'))):
            with self.subTest(number=number):
                own = {'d3d12.dll': b"MZ the game's own d3d12"} if number == 1 else {}
                game = self.game(f'my game {number}', ini=original, extra=own)
                before = self.files(game)
                package = self.package(f'package {number}')
                unpacked = tree(package)
                out = self.install(package, '--game', game, *QUIET)
                self.assertIn('no Steam launch options', out)
                expected = replaced(original.replace('\r\n', '\n'), LINUX_KEYS)
                self.assertEqual(self.ini(game), expected.replace('\n', '\r\n') if '\r' in original else expected)
                plugins = game / 'OptiScaler/plugins'
                installed = tree(plugins)
                for name in ('d4r.asi', 'd4r/nvcuda.dll.so', 'd4r/d4r_boot.dll', 'd4r/zluda/libcuda.so', 'd4r/d4r.ini',
                             'd4r/d4r-python.sh', 'd4r/python/python.tar.gz'):
                    self.assertEqual(installed[name], unpacked[name])
                for name in ('install.sh', 'uninstall.sh'):   # for later, when the package is gone
                    self.assertEqual(installed[f'd4r/{name}'], unpacked[name])
                    self.assertNotIn(name, installed)
                self.assertEqual(installed['d4r/nvngx_dlss.dll'], b'fake dlss')
                self.assertEqual(installed['d4r/ngx/_nvngx.dll'], b'fake ngx')
                for name, data in PAIR.items():
                    self.assertEqual((game / name).read_bytes(), data)
                self.assertEqual(tree(package), unpacked)   # the extracted package stays as it was

                again = self.files(game)
                out = self.run_command('bash', plugins / 'd4r/install.sh', *QUIET)   # the installed copy finds its game
                self.assertIn('OptiScaler.ini: nothing to change', out)
                self.assertEqual(self.files(game), again)

                listed = tree(game)
                self.assertIn('Dry run', self.uninstall(plugins / 'd4r', '--dry-run'))
                self.assertEqual(tree(game), listed)
                self.uninstall(plugins / 'd4r')
                self.assertEqual(self.files(game), before)
                self.assertTrue(self.cache.is_dir())

    def test_ini_without_a_final_newline(self):
        game = self.game(ini=INI.rstrip('\n'))
        self.install(self.package(), '--game', game, *QUIET)
        self.assertEqual(self.ini(game), replaced(INI, LINUX_KEYS).rstrip('\n'))
        self.uninstall(game / 'OptiScaler/plugins/d4r')
        self.assertEqual(self.ini(game), INI.rstrip('\n'))

    def test_finds_the_game_above_the_package(self):
        game = self.game()
        before = self.files(game)
        package = self.package('my game/extracted here/d4r-asi')
        self.install(package)
        self.assertTrue((game / 'OptiScaler/plugins/d4r.asi').is_file())
        # the uninstaller of the installed plugin takes the package along, as it is inside the game folder
        self.uninstall(game / 'OptiScaler/plugins/d4r')
        self.assertFalse((package / 'd4r').exists())
        self.assertFalse((package / 'd4r.asi').exists())
        self.assertEqual(self.files(game), before)

    def test_extracted_into_the_plugin_folder(self):
        game = self.game()
        before = self.files(game)
        plugins = self.package('my game/OptiScaler/plugins')
        self.install(plugins)
        self.assertEqual(self.ini(game), replaced(INI, LINUX_KEYS))
        self.assertTrue((plugins / 'd4r/d4r.ini.default').is_file())
        self.uninstall(plugins)
        self.assertEqual({n: d for n, d in self.files(game).items() if n != 'OptiScaler/plugins/install.sh'}, before)

    def test_game_argument(self):
        game = self.game('games/one/bin/x64')
        package = self.package()
        self.install(package, '--game', self.tmp / 'games/one', *QUIET)   # a folder above it
        self.assertTrue((game / 'OptiScaler/plugins/d4r.asi').is_file())
        self.uninstall(package, f"--game={self.tmp / 'games/one'}")
        self.assertFalse((game / 'OptiScaler/plugins/d4r.asi').exists())
        self.assertEqual(self.ini(game), INI)
        self.assertTrue((package / 'd4r.asi').is_file())
        self.game('games/two')
        self.assertIn('There is no folder /nowhere', self.install(package, '--game', '/nowhere', *QUIET, ok=False))
        self.assertIn('--game', self.install(package, ok=False))   # which one? nobody to ask
        self.assertIn('not installed', self.uninstall(package, '--game', self.tmp / 'games/two', ok=False))

    def test_a_folder_with_two_games_is_ambiguous(self):
        for second in ('games/two/bin/x64', 'games/two'):   # also when one is further down than the other
            with self.subTest(second):
                games = [self.game('games/one/bin/x64'), self.game(second)]
                before = [tree(g) for g in games]
                out = self.install(self.package(), '--game', self.tmp / 'games', *QUIET, ok=False)
                self.assertIn('more than one OptiScaler.ini', out)
                self.assertEqual([tree(g) for g in games], before)
                shutil.rmtree(self.tmp / 'games')

    def test_game_list(self):
        steam = self.home / '.local/share/Steam'
        library = self.tmp / 'second library'
        write(steam / 'steamapps/libraryfolders.vdf', f'"libraryfolders"\n{{\n"1"\n{{\n"path"\t\t"{library}"\n}}\n}}\n')
        one = self.game('home/.local/share/Steam/steamapps/common/A Game/bin')
        two = self.game('second library/steamapps/common/B Game')
        heroic = self.game('Heroic Game')
        write(self.home / '.config/heroic/gog_store/installed.json', f'{{"installed": [{{"install_path": "{heroic}"}}]}}')
        (library / 'steamapps/common/No OptiScaler').mkdir()
        package = self.package()
        status, out = self.on_terminal(['9', str(self.tmp / 'nowhere'), '2'], 'bash', package / 'install.sh', '--no-engine',
                                       '--no-fg', '--no-fsr-rr', '--no-optipatcher')
        self.assertEqual(status, 0, out)
        for number, game in enumerate(sorted((one, two, heroic)), 1):
            self.assertIn(f'  {number}. {game}\n', out)
        chosen = sorted((one, two, heroic))[1]
        self.assertNotIn('No OptiScaler', out)
        self.assertIn('There is no number 9', out)
        self.assertIn(f"There is no folder {self.tmp / 'nowhere'}", out)
        for game in (one, two, heroic):
            self.assertEqual((game / 'OptiScaler/plugins/d4r.asi').is_file(), game == chosen)
        # Enter stops; the installed one is marked
        status, out = self.on_terminal([''], 'bash', package / 'install.sh')
        self.assertNotEqual(status, 0)
        self.assertRegex(out, rf'(?m)^  2\. {re.escape(str(chosen))} .*has d4r')
        # the uninstaller has the same list
        status, out = self.on_terminal(['2', '1', 'y'], 'bash', package / 'uninstall.sh')
        self.assertEqual(status, 0, out)
        self.assertFalse((chosen / 'OptiScaler/plugins/d4r').exists())
        self.assertEqual(self.ini(chosen), INI)

    def test_refusals_change_nothing(self):
        cases = {
            'proxy': (dict(data=STOCK + b'd4r_boot.dll\0'), "d4r's own full release"),
            'old': (dict(data=OLD), 'no Plugin API v3'),
            'no dll': (dict(data=None), 'not OptiScaler itself'),
            'another dxgi': (dict(data=b'MZ some other dxgi'), 'not OptiScaler itself'),
            'as d3d12': (dict(dll='d3d12.dll'), 'OptiScaler is installed as d3d12.dll'),
            'utf-16': (dict(ini=INI.encode('utf-16')), 'UTF-16'),
        }
        package = self.package()
        for name, (options, message) in cases.items():
            with self.subTest(name):
                game = self.game(name, **options)
                before = tree(game)
                self.assertIn(message, self.install(package, '--game', game, *QUIET, ok=False))
                self.assertEqual(tree(game), before)

    def optiscaler(self, **changed):
        """a small OptiScaler archive in the cache and its d4r/optiscaler-release.json; 7zz is a stand-in that runs tar"""
        files = {'OptiScaler.dll': STOCK, 'OptiScaler.ini': INI.encode(), 'OptiScaler/libxess.dll': b'MZ xess',
                 'OptiScaler/custom/README.txt': b'custom', 'Licenses/XeSS_LICENSE.txt': b'licence'}
        packed = io.BytesIO()
        with tarfile.open(fileobj=packed, mode='w') as archive:
            for name, data in {**files, 'setup_linux.sh': b'exit 1', **changed}.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        write(self.cache / 'optiscaler/OptiScaler_test.7z', packed.getvalue())
        write(self.tmp / 'bin/7zz', '#!/bin/sh\nexec tar -xf "$4" -C "${3#-o}"\n').chmod(0o755)
        release = {'tag': 'nightly-test', 'url': 'https://localhost/OptiScaler_test.7z', 'sha256': sha(packed.getvalue()),
                   'files': {n: sha(d) for n, d in files.items()}}
        return {'d4r/optiscaler-release.json': json.dumps(release).encode()}

    def test_adds_optiscaler_when_asked(self):
        package = self.package(extra=self.optiscaler())
        game = self.tmp / 'unreal game'
        exe = game / 'Name/Binaries/Win64'
        write(exe / 'Name-Win64-Shipping.exe', b'MZ game')
        write(game / 'Name.exe', b'MZ launcher')
        write(game / 'Engine/Binaries/Win64/Crash-Win64-Shipping.exe', b'MZ')
        before = tree(game)
        self.assertIn('--with-optiscaler', self.install(package, '--game', game, *QUIET, ok=False))   # never by itself
        self.assertEqual(tree(game), before)
        self.install(package, '--game', game, '--with-optiscaler', *QUIET)
        self.assertEqual((exe / 'dxgi.dll').read_bytes(), STOCK)
        self.assertEqual((exe / 'OptiScaler/Licenses/XeSS_LICENSE.txt').read_bytes(), b'licence')
        self.assertTrue((exe / 'OptiScaler/plugins/d4r.asi').is_file())
        self.assertIn('Dx12Upscaler=D4R', self.ini(exe))
        for name in ('Licenses', 'setup_linux.sh', 'OptiScaler.dll'):
            self.assertFalse((exe / name).exists(), name)
        self.install(package, '--game', game, '--with-optiscaler', *QUIET)   # it has one now: an update
        self.uninstall(exe / 'OptiScaler/plugins/d4r')
        self.assertEqual((exe / 'dxgi.dll').read_bytes(), STOCK)
        self.assertEqual(self.ini(exe), INI)

    def test_asks_before_adding_optiscaler(self):
        package = self.package(extra=self.optiscaler())
        game = self.tmp / 'plain game'
        write(game / 'Game.exe', b'MZ game')
        command = ('bash', package / 'install.sh', '--game', game, *QUIET[1:])
        before = tree(game)
        self.assertNotEqual(self.on_terminal(['n'], *command)[0], 0)
        self.assertEqual(tree(game), before)
        status, out = self.on_terminal(['y'], *command)
        self.assertEqual(status, 0, out)
        self.assertTrue((game / 'OptiScaler/plugins/d4r.asi').is_file())

    def test_adding_optiscaler_changes_nothing_when_it_cannot(self):
        cases = {'another dxgi': ({'dxgi.dll': b'MZ reshade'}, {}, 'already exists'),
                 'a folder of that name': ({'OptiScaler/mine.txt': b'mine'}, {}, 'already exists'),
                 'no exe': ({'Game.exe': None}, {}, "holds the game's .exe"),
                 'other files': ({}, {'OptiScaler/libxess.dll': b'other'}, 'could not be unpacked')}
        for name, (files, changed, message) in cases.items():
            with self.subTest(name):
                package = self.package(extra=self.optiscaler(**changed))
                game = self.tmp / name
                for file, data in {'Game.exe': b'MZ game', 'data.pak': b'pak', **files}.items():
                    if data is not None:
                        write(game / file, data)
                before = tree(game)
                self.assertIn(message, self.install(package, '--game', game, '--with-optiscaler', *QUIET, ok=False))
                self.assertEqual(tree(game), before)

    def test_incomplete_package(self):
        game = self.game()
        before = tree(game)
        package = self.package()
        (package / 'd4r/zluda/libcuda.so').unlink()
        self.assertIn('d4r/zluda/libcuda.so', self.install(package, '--game', game, *QUIET, ok=False))
        (package / 'd4r/package-files.sha256').unlink()
        self.assertIn('package-files.sha256 is missing', self.install(package, '--game', game, *QUIET, ok=False))
        self.assertEqual(tree(game), before)

    def test_running_game(self):
        game = self.game()
        package = self.package()
        self.install(package, '--game', game, *QUIET)
        newer = self.package('newer', {'d4r.asi': b'MZ d4r plugin 2'})
        for name in ('OptiScaler/plugins/d4r.asi', 'OptiScaler/plugins/d4r/zluda/libcuda.so', 'dxgi.dll'):
            with self.subTest(name), open(game / name, 'rb') as handle, \
                    mmap.mmap(handle.fileno(), 0, prot=mmap.PROT_READ):   # as Wine maps a DLL it loads
                before = tree(game)
                self.assertIn('in use', self.install(newer, '--game', game, *QUIET, ok=False))
                if name != 'dxgi.dll':
                    self.assertIn('in use', self.uninstall(game / 'OptiScaler/plugins/d4r', ok=False))
                self.assertEqual(tree(game), before)
        self.install(newer, '--game', game, *QUIET)
        self.assertEqual((game / 'OptiScaler/plugins/d4r.asi').read_bytes(), b'MZ d4r plugin 2')

    def test_other_loader_names_and_plugin_folder(self):
        game = self.game('winmm', dll='winmm.dll')
        self.install(self.package(), '--game', game, *QUIET)
        self.assertTrue((game / 'OptiScaler/plugins/d4r.asi').is_file())
        elsewhere = self.tmp / 'shared plugins'
        elsewhere.mkdir()
        ini = replaced(INI, {'\nPath=auto': f"\nPath=Z:{str(elsewhere).replace('/', chr(92))}"})
        game = self.game('own folder', ini=ini)
        before = self.files(game)
        self.install(self.tmp / 'package', '--game', game, *QUIET)
        self.assertTrue((elsewhere / 'd4r.asi').is_file())
        self.assertFalse((game / 'OptiScaler/plugins').exists())
        self.uninstall(elsewhere / 'd4r')   # not below the game: the install record names its INI
        self.assertFalse((elsewhere / 'd4r').exists())
        self.assertEqual(self.files(game), before)

    def test_choices_stay(self):
        ini = replaced(INI, {'Dx12Upscaler=auto': 'Dx12Upscaler=xess', 'LoadAsiPlugins=auto': 'LoadAsiPlugins=false'})
        game = self.game(ini=ini)
        out = self.install(self.package(), '--game', game, *QUIET)
        self.assertIn('kept your [Upscalers] Dx12Upscaler=xess', out)
        self.assertIn('\nLoadAsiPlugins=true\n', self.ini(game))   # the plugin cannot load without it
        write(game / 'OptiScaler.ini', self.ini(game).replace('RRUpscaler=D4R', 'RRUpscaler=dlssd'))   # changed since
        self.uninstall(game / 'OptiScaler/plugins/d4r')
        self.assertEqual(self.ini(game), replaced(ini, {'RRUpscaler=auto': 'RRUpscaler=dlssd'}))


class UpdateTests(PluginCase):
    def test_update(self):
        game = self.game()
        before = self.files(game)
        self.install(self.package('one', {'d4r/old.dll': b'only in version 1', 'd4r/nvcuda.dll': b'the old bridge name'}),
                     '--game', game, *QUIET)
        d4r = game / 'OptiScaler/plugins/d4r'
        shipped = (ROOT / 'packaging/d4r.ini').read_text()
        self.assertRegex(shipped, r'(?m)^SpoofGpu = auto$')
        write(d4r / 'd4r.ini', re.sub(r'(?m)^SpoofGpu = auto$', 'SpoofGpu = false', shipped) + '\n[Mine]\nOwn = 1\n')
        write(d4r / 'engine/k/model.json', b'built here')
        # version 2 has another default and a new key; neither is the user's change
        newer = re.sub(r'(?m)^GpuArch = auto$', 'GpuArch = AD102', shipped) + '\n[New]\nKey = 2\n'
        self.assertNotEqual(newer, shipped)
        out = self.install(self.package('two', {
            'd4r.asi': b'MZ d4r plugin 2', 'd4r/nvngx.dll': b'MZ d4r plugin 2', 'd4r/d4r.ini': newer.encode()}),
            '--game', game, *QUIET)
        self.assertIn('kept your settings: [Identity] SpoofGpu=false, [Mine] Own=1', out)
        merged = (d4r / 'd4r.ini').read_text()
        self.assertIn('\nSpoofGpu=false\n', merged)
        self.assertIn('\nGpuArch = AD102\n', merged)
        self.assertIn('\nKey = 2\n', merged)
        self.assertIn('\nOwn=1\n', merged)
        self.assertEqual((d4r.parent / 'd4r.asi').read_bytes(), b'MZ d4r plugin 2')
        self.assertFalse((d4r / 'old.dll').exists())
        self.assertFalse((d4r / 'nvcuda.dll').exists())
        self.assertEqual((d4r / 'engine/k/model.json').read_bytes(), b'built here')
        self.assertEqual(self.ini(game), replaced(INI, LINUX_KEYS))
        # the same version again keeps them too
        self.install(self.tmp / 'two', '--game', game, *QUIET)
        self.assertEqual((d4r / 'd4r.ini').read_text(), merged)
        self.uninstall(d4r)
        self.assertEqual(self.files(game), before)

    def test_update_replaces_the_pair(self):
        """from the core's old name, and from an earlier version; the game's own files come back at the end"""
        for number, own in enumerate(({}, {'d3d12.dll': b"MZ the game's d3d12", 'D3D12Core.dll': b'MZ the Agility SDK'})):
            for old in (OLD_PAIR, {n: d + b' 1' for n, d in PAIR.items()}):
                with self.subTest(own=number, old=sorted(old)):
                    game = self.game(f'game {number} {len(old["d3d12.dll"])}', extra=own)
                    before = self.files(game)
                    core = next((n for n in own if n.lower() == 'd3d12core.dll'), 'd3d12core.dll')
                    first = {f'd4r/{n}': None for n in PAIR} | {f'd4r/{n}': d for n, d in old.items()}
                    one = self.package('one', first)
                    if 'd4r12core.dll' in old:   # what that version's installer did
                        self.install(self.package('now'), '--game', game, *QUIET)
                        d4r = game / 'OptiScaler/plugins/d4r'
                        for name, data in {**{n: None for n in PAIR}, core: own.get(core), **old}.items():
                            for folder in (game, d4r):
                                if data is None:
                                    (folder / name).unlink(missing_ok=True)
                                else:
                                    write(folder / name, data)
                        (d4r / core).unlink(missing_ok=True)
                        for backup in game.glob(f'{core}.d4r-backup.*'):
                            backup.unlink()
                        shutil.copy2(one / 'd4r/package-files.sha256', d4r / 'package-files.sha256')
                        (d4r / 'installed-files.sha256').unlink()
                    else:
                        self.install(one, '--game', game, *QUIET)
                    self.install(self.package('two'), '--game', game, *QUIET)
                    self.assertFalse((game / 'd4r12core.dll').exists())
                    self.assertEqual((game / 'd3d12.dll').read_bytes(), PAIR['d3d12.dll'])
                    self.assertEqual((game / core).read_bytes(), PAIR['d3d12core.dll'])
                    # only the game's own files are kept as backups
                    kept = {p.read_bytes() for p in game.glob('*.d4r-backup.*') if not p.name.startswith('OptiScaler.ini')}
                    self.assertEqual(kept, set(own.values()))
                    self.uninstall(game / 'OptiScaler/plugins/d4r')
                    self.assertEqual(self.files(game), before)
                    for name in ('one', 'two', 'now'):
                        shutil.rmtree(self.tmp / name, ignore_errors=True)

    def test_uninstall_removes_the_ngx_core_from_the_prefix(self):
        """d4r_boot.dll put it there and noted the path"""
        for number, (data, kept) in enumerate(((b'fake ngx', False), (b"a newer driver's", True))):
            with self.subTest(kept=kept):
                game = self.game(f'game {number}')
                self.install(self.package(f'package {number}'), '--game', game, *QUIET)
                system32 = self.tmp / f'compatdata/{number}/pfx/dosdevices/c:/windows/system32'
                core = write(system32 / '_nvngx.dll', data)
                other = write(self.tmp / f'elsewhere {number}/_nvngx.dll', b'fake ngx')
                d4r = game / 'OptiScaler/plugins/d4r'
                write(d4r / 'prefix-files.txt', f'{core}\n{core}\n{other}\n{system32}/gone/_nvngx.dll\n')
                self.uninstall(d4r)
                self.assertEqual(core.is_file(), kept)
                self.assertTrue(other.is_file())
                self.assertFalse(d4r.exists())

    def test_from_an_nvngx_path_install(self):
        """what an ASI install from before the Plugin API left in OptiScaler's INI"""
        ini = replaced(INI, {'Dx12Upscaler=auto': 'Dx12Upscaler=dlss',
                             'NvngxPath=auto': r'NvngxPath=Z:\g\OptiScaler\plugins\d4r.asi'})
        game = self.game(ini=ini)
        self.install(self.package(), '--game', game, *QUIET)
        self.assertEqual(self.ini(game), replaced(INI, LINUX_KEYS))


class FeatureTests(PluginCase):
    ARGS = ('--yes', '--no-engine', '--no-fsr-rr')

    def test_frame_generation_and_optipatcher(self):
        # below "common", where the search for the game's own Streamline ends at the game
        game = self.game('common/my game')
        before = self.files(game)
        package = self.package()
        out = self.install(package, '--game', game, *self.ARGS)
        self.assertIn('DLSS Frame Generation: ready', out)
        self.assertEqual(self.ini(game), replaced(INI, {**LINUX_KEYS, **LINUX_FG_KEYS}))
        plugins = game / 'OptiScaler/plugins'
        self.assertEqual((plugins / 'OptiPatcher.asi').read_bytes(), b'fake optipatcher')
        self.assertIn('Next=none', (plugins / 'd4r/fg/dlssg/dlssg_host.ini').read_text())
        self.assertEqual({p.name: p.read_bytes() for p in (game / 'OptiScaler/streamline').iterdir()}, self.streamline)
        # the translated kernels' newer version: files an earlier run added are replaced, and still go with d4r
        self.streamline['sl.common.dll'] = b'a newer sl.common.dll'
        write(self.cache / 'nvidia/dlssg/sl.common.dll', self.streamline['sl.common.dll'])
        self.install(self.package('newer'), '--game', game, *self.ARGS)
        self.assertEqual((game / 'OptiScaler/streamline/sl.common.dll').read_bytes(), b'a newer sl.common.dll')
        self.uninstall(plugins / 'd4r')
        self.assertEqual(self.files(game), before)
        self.assertFalse((game / 'OptiScaler/streamline').exists())

    def test_game_with_its_own_dlssg(self):
        for name, exe, dlls in (('flat', 'common/Flat/bin/x64', 'common/Flat/bin/x64'),
                                ('unreal', 'common/Title/Project/Binaries/Win64', f'common/Title/{UNREAL}')):
            with self.subTest(name):
                game = self.game(exe)
                before = self.files(game)
                package = self.package('package ' + name)
                self.assertIn("in OptiScaler's menu", self.install(package, '--game', game, *self.ARGS))
                self.assertEqual(self.ini(game), replaced(INI, {**LINUX_KEYS, **LINUX_FG_KEYS}))   # what every game got before
                dll = write(self.tmp / dlls / 'sl.dlss_g.dll', b'')
                self.assertIn("in OptiScaler's menu", self.install(package, '--game', game, *self.ARGS))
                self.assertEqual(self.ini(game), replaced(INI, {**LINUX_KEYS, **LINUX_FG_KEYS}))   # the same route
                with mock.patch.object(self, 'environment', lambda env=self.environment(): {**env, 'D4R_OWN_DLSSG': '1'}):
                    for _ in range(2):
                        self.assertIn('This game has its own', self.install(package, '--game', game, *self.ARGS))
                        self.assertEqual(self.ini(game), replaced(INI, {**LINUX_KEYS, **LINUX_NATIVE_KEYS}))
                # an install of 2026-12-28 has the game's route: an update moves it back
                self.assertIn("in OptiScaler's menu", self.install(package, '--game', game, *self.ARGS))
                self.assertEqual(self.ini(game), replaced(INI, {**LINUX_KEYS, **LINUX_FG_KEYS}))
                self.uninstall(game / 'OptiScaler/plugins/d4r')
                dll.unlink()
                self.assertEqual(self.files(game), before)

    def test_the_users_own_files_stay(self):
        own = {'OptiScaler/streamline/sl.common.dll': b'the user has this one',
               'OptiScaler/plugins/OptiPatcher_v0.30.asi': b'an OptiPatcher of the user'}
        ini = replaced(INI, {'FGInput=auto': 'FGInput=fsrfg', 'FGOutput=auto': 'FGOutput=xefg'})
        game = self.game('common/my game', ini=ini, extra=own)
        before = self.files(game)
        out = self.install(self.package(), '--game', game, *self.ARGS)
        self.assertIn('OptiPatcher is already installed', out)
        self.assertIn('Kept your own', out)
        for name, data in own.items():
            self.assertEqual((game / name).read_bytes(), data)
        self.assertFalse((game / 'OptiScaler/plugins/OptiPatcher.asi').exists())
        self.assertTrue((game / 'OptiScaler/streamline/sl.dlss_g.dll').is_file())
        self.assertIn('already has a frame generation choice', out)
        self.assertEqual(self.ini(game), replaced(ini, {**LINUX_KEYS, 'FGNvngxReplacement=auto': 'FGNvngxReplacement=D4R'}))
        self.uninstall(game / 'OptiScaler/plugins/d4r')
        self.assertEqual(self.files(game), before)


class ModeTests(PluginCase):
    """d4r_asi_install.py's modes, as the two scripts call them"""

    def run_mode(self, folder, *args, ok=True):
        result = self.tmp / 'result'
        result.write_text('')
        out = self.run_command(sys.executable, folder / 'd4r/d4r_asi_install.py', *args, ok=ok)
        return out, result.read_text().splitlines()

    def test_place_and_locate(self):
        game = self.game()
        opti, plugins = game / 'OptiScaler', game / 'OptiScaler/plugins'
        package = self.package()
        result = ('--result', self.tmp / 'result', '--yes')
        self.run_mode(package, '--locate', package, '--game', game, *result, ok=False)   # not installed yet
        out, folders = self.run_mode(package, '--place', package, '--game', game, *result)
        self.assertEqual(folders, [str(game), str(plugins), str(opti)])
        self.assertEqual(self.ini(game), INI)   # placing changes no setting
        self.assertFalse((game / 'd3d12.dll').exists())
        before = tree(game)
        for folder, args in ((package, ('--game', game)), (plugins, ())):
            _, folders = self.run_mode(folder, '--locate', folder, *args, *result)
            self.assertEqual(folders[:2], [str(game), str(plugins)])
        self.assertEqual(tree(game), before)
        self.assertIn('up to date', self.run_mode(package, '--place', package, '--game', game, *result)[0])

    def test_frame_generation_keys(self):
        game = self.game()
        package = self.package()
        self.install(package, '--game', game, *QUIET)
        plugins = game / 'OptiScaler/plugins'
        self.run_mode(plugins, '--fg', plugins)
        both = replaced(INI, {**LINUX_KEYS, **LINUX_FG_KEYS})
        self.assertEqual(self.ini(game), both)   # not the fakenvapi ones, which are for Windows
        self.assertIn('nothing to change', self.run_mode(plugins, '--fg', plugins)[0])
        self.uninstall(plugins / 'd4r')
        self.assertEqual(self.ini(game), INI)


class PythonTests(PluginCase):
    """d4r's own Python is the only one any script uses"""

    def without_python(self):
        """a PATH with every tool of this system but no Python"""
        tools = self.tmp / 'tools'
        tools.mkdir()
        for folder in dict.fromkeys(os.environ['PATH'].split(os.pathsep)):
            for tool in Path(folder).iterdir() if Path(folder).is_dir() else ():
                if not tool.name.startswith('python') and not (tools / tool.name).is_symlink():
                    (tools / tool.name).symlink_to(tool)
        (self.tmp / 'bin/python3').unlink()
        environment = self.environment
        self.environment = lambda: {**environment(), 'PATH': f"{self.tmp / 'bin'}{os.pathsep}{tools}"}
        self.assertIsNone(shutil.which('python3', path=self.environment()['PATH']))

    def test_no_python_on_the_system(self):
        self.without_python()
        game = self.game('common/my game')
        before = self.files(game)
        package = self.package()
        out = self.install(package, '--game', game, *FeatureTests.ARGS)
        self.assertIn('DLSS Frame Generation: ready', out)
        self.assertEqual((self.tmp / 'own-python').read_text(), 'set up\n')   # once for the whole install
        self.uninstall(package, '--game', game)
        self.assertEqual(self.files(game), before)

    def test_only_when_it_is_needed(self):
        game = self.game()
        package = self.package()
        for script in ('install.sh', 'uninstall.sh'):
            self.run_command('bash', package / script, '--help')
        self.install(package, '--game', game, *QUIET)
        (self.tmp / 'own-python').unlink()
        self.uninstall(game / 'OptiScaler/plugins/d4r')   # the installed plugin knows its game
        self.assertFalse((self.tmp / 'own-python').exists())

    def test_cannot_be_set_up(self):
        game = self.game()
        before = tree(game)
        for number, helper in enumerate((None, b'd4r_python() { echo broken >&2; return 1; }\n')):
            with self.subTest(number=number):
                package = self.package(f'package {number}', {'d4r/d4r-python.sh': helper})
                unpacked = tree(package)
                out = self.install(package, '--game', game, *QUIET, ok=False)
                self.assertIn("d4r's own Python could not be set up", out)
                self.assertIn('Nothing was changed', self.uninstall(package, '--game', game, ok=False))
                self.assertEqual(tree(game), before)
                self.assertEqual(tree(package), unpacked)
        # an installed plugin is removed without it
        self.install(self.package(), '--game', game, *QUIET)
        (game / 'OptiScaler/plugins/d4r/d4r-python.sh').unlink()
        self.uninstall(game / 'OptiScaler/plugins/d4r')
        self.assertEqual(self.files(game), self.files_of(before))

    @staticmethod
    def files_of(files):
        return {n: d for n, d in files.items() if '.d4r-backup.' not in n}

    def test_update_replaces_the_archives(self):
        game = self.game()
        self.install(self.package(), '--game', game, *QUIET)
        new = {'d4r/python/python.tar.gz': None, 'd4r/python/python-2.tar.gz': b'archive 2'}
        self.install(self.package('newer', new), '--game', game, *QUIET)
        archives = game / 'OptiScaler/plugins/d4r/python'
        self.assertEqual({p.name: p.read_bytes() for p in archives.iterdir()}, {'python-2.tar.gz': b'archive 2'})

    def test_model_builder(self):
        builder = write(self.tmp / 'd4r/tools/build-engine-models.sh', (ROOT / 'packaging/build_engine_models.sh').read_bytes())
        write(self.tmp / 'd4r/tools/models/engine/x', b'')
        write(self.tmp / 'd4r/d4r.ini', b'')
        self.assertIn('k-ldr', self.run_command('bash', builder, '--list-sr-models'))
        self.assertIn('d4r-python.sh is missing', self.run_command('bash', builder, ok=False))
        write(self.tmp / 'd4r/d4r-python.sh', self.own_python)
        write(self.tmp / 'd4r/tools/models/bin/glslangValidator', '#!/bin/sh\n').chmod(0o755)
        self.assertIn('model_tools.py', self.run_command('bash', builder, ok=False))   # past Python: the kit is not here
        self.assertTrue((self.tmp / 'own-python').is_file())

    def test_frame_generation_translator(self):
        """the real dlssg-setup in a d4r folder, with a translator that notes which Python runs it"""
        fg = self.tmp / 'd4r/fg/dlssg'
        setup = write(fg / 'tools/dlssg-setup', (ROOT / 'fg/dlssg/tools/dlssg-setup').read_bytes())
        write(self.tmp / 'd4r/d4r-python.sh', self.own_python)
        for file in (fg / 'tools/nvxrt-scan', self.tmp / 'bin/glslangValidator'):
            write(file, '#!/bin/sh\necho 0123456789ab module kernel\n').chmod(0o755)
        write(fg / 'translator/build_cache.py', f'open({str(self.tmp / "translated")!r}, "a").write("run\\n")\nprint("done")\n')
        for name in ('ptxc.py', 'rt.glsl', 't1_apply.py'):
            write(fg / 'translator' / name, b'')
        dll = write(self.tmp / 'nvngx_dlssg.dll', b'fake dlssg')
        for _ in range(2):   # the second run has nothing to do and needs no Python
            self.run_command('bash', setup, dll, self.tmp / 'kernels')
            self.assertEqual((self.tmp / 'translated').read_text(), 'run\n')
            self.assertEqual((self.tmp / 'own-python').read_text(), 'set up\n')

    def test_the_real_one(self):
        helper = (ROOT / 'packaging/d4r-python.sh').read_text()
        archives = [ARCHIVES / re.search(rf'(?m)^D4R_{pin}_URL=.*/(\S+)$', helper)[1].replace('%2B', '+') for pin in ('PYTHON', 'NUMPY')]
        if not all(a.is_file() for a in archives):
            self.skipTest(f"no archives of d4r's own Python in {ARCHIVES}")
        self.without_python()
        game = self.game('common/my game')
        before = self.files(game)
        package = self.package(extra={'d4r/d4r-python.sh': helper.encode(), 'd4r/python/python.tar.gz': None,
                                      **{f'd4r/python/{a.name}': a.read_bytes() for a in archives}})
        out = self.install(package, '--game', game, *FeatureTests.ARGS)
        self.assertIn("Unpacking d4r's own Python", out)
        self.assertIn('DLSS Frame Generation: ready', out)
        unpacked = [p for p in self.cache.glob('python-*') if p.is_dir()]
        self.assertEqual(len(unpacked), 1)
        self.uninstall(package, '--game', game, '--partial')
        self.assertEqual(self.files(game), before)
        self.assertTrue((unpacked[0] / 'bin/python3').exists())
        package = self.package('again', {'d4r/d4r-python.sh': helper.encode()})
        self.assertNotIn('Unpacking', self.install(package, '--game', game, *FeatureTests.ARGS))
        self.uninstall(package, '--game', game, '--full')   # found with the Python that this deletes
        self.assertEqual(self.files(game), before)
        self.assertFalse(self.cache.exists())


if __name__ == '__main__':
    unittest.main()
