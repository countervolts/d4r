#!/usr/bin/env python3
"""Puts d4r.asi into an OptiScaler that is already in a game, and connects it. Run by install.sh and uninstall.sh; the
Linux counterpart of packaging/windows/optiscaler_plugin.ps1, with the same steps, checks and install record.

  d4r_asi_install.py --place PACKAGE --result FILE [--game DIR] [--yes]
      Finds the game (above PACKAGE, --game, or from a list) and its OptiScaler, checks both and the package, and copies
      d4r.asi and d4r/ into OptiScaler's plugin folder. Over an older d4r there only what differs is copied, and the
      values the user changed in d4r.ini stay. FILE gets the game, plugin and OptiScaler DLL folders, one a line.
  d4r_asi_install.py --locate PACKAGE --result FILE [--game DIR] [--yes]
      The game (an empty line when it is not known) and plugin folders for the uninstaller; changes nothing.
  d4r_asi_install.py PLUGIN_DIR [--game DIR] [--ini FILE]
      PLUGIN_DIR holds d4r.asi and d4r/. Copies d4r/d3d12.dll and d4r/d3d12core.dll beside the game's exe (keeping a
      .d4r-backup copy of a file of the game's or the user's that it replaces) and sets d4r's keys in OptiScaler.ini.
      For OptiScaler v10 they come from plugin.settings beside this file, and d4r/plugin-install.txt records them for
      uninstall.sh; for OptiScaler 0.9, which has no Plugin API, NvngxPath points at d4r.asi.
  d4r_asi_install.py --fg PLUGIN_DIR [--game DIR] [--ini FILE]
      The keys for DLSS Frame Generation, after it was set up: another route for a game with its own DLSS-G, as
      d4r-features.py beside this file finds it.
All of it can be repeated. The user's own choices in OptiScaler.ini are never changed."""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

OPTI_NIGHTLY_URL = 'https://github.com/optiscaler/OptiScaler-nightly/releases'
# The names OptiScaler works under, and OptiScaler.dll as its archive has it
OPTI_NAMES = ('dxgi.dll', 'winmm.dll', 'version.dll', 'dbghelp.dll', 'd3d12.dll', 'wininet.dll', 'winhttp.dll',
              'OptiScaler.asi', 'OptiScaler.dll')

# OptiScaler 0.9. (section, key, value, always): "always" settings are the route to d4r and follow the plugin when it
# moves; the rest are defaults, written only when the key is missing.
DEFAULTS_LEGACY = [
    ('Upscalers', 'Dx12Upscaler', 'dlss', False),
    ('DLSS', 'Enabled', 'true', False),
    ('Spoofing', 'Dxgi', 'true', False),
    ('Inputs', 'EnableDlssInputs', 'true', False),
    ('Hooks', 'HookOriginalNvngxOnly', 'true', False),
    ('Hooks', 'UseNtdllHooks', 'false', False),
    ('FSR', 'FsrAgilitySDKUpgrade', 'false', False),
    ('Plugins', 'LoadAsiPlugins', 'true', True),
    ('Plugins', 'Path', None, True),
    ('Libraries', 'NvngxPath', None, True),
]

# in d4r/, tab separated:
#   package  FOLDER                                   an extracted package inside the game folder
#   ini      FILE  Section.Key  OUR-VALUE  BEFORE     a key the installer changed
RECORD = 'plugin-install.txt'
MISSING = '<missing>'
SCRIPTS = ('install.sh', 'uninstall.sh')

# d4r's vkd3d-proton, beside the game's exe. The core keeps its real name: OptiScaler takes Vulkan calls from any module
# it does not know by name for the game's own, sets up its Vulkan side for a D3D12 game and crashes at start (Subliminal,
# nightly-20261226). Releases before that named it d4r12core.dll.
PAIR = ('d3d12.dll', 'd3d12core.dll')
OLD_CORE = 'd4r12core.dll'


def fail(message):
    sys.stdout.flush()   # piped, what was printed before would come after this
    print(f'd4r ASI install: {message}', file=sys.stderr)
    sys.exit(1)


def no_optiscaler(why):
    fail(f'{why}\nThis package is a plugin for OptiScaler and does not contain it. Put a current OptiScaler nightly in '
         f'the game first:\n  {OPTI_NIGHTLY_URL}\nExtract it next to the game\'s .exe and run its setup_linux.sh. Then '
         'run this installer again. Or let it do that: bash install.sh --with-optiscaler --game "/path/to/the game"')


# --- paths ------------------------------------------------------------------------------------------------------------

def child(folder: Path, name: str) -> Path:
    """NAME in FOLDER as Wine finds it: in any letter case, the exact one first"""
    exact = folder / name
    if not exact.exists():
        try:
            for entry in os.scandir(folder):
                if entry.name.lower() == name.lower():
                    return folder / entry.name
        except OSError:
            pass
    return exact


def windows_path(path: Path) -> str:
    """The path as the game (Wine/Proton on Linux, or Windows) opens it."""
    if os.name == 'nt':
        return str(path)
    return 'Z:' + str(path).replace('/', '\\')


def linux_path(base: Path, value: str):
    """A path from OptiScaler.ini (relative to BASE), or None when it is on a drive only the prefix knows"""
    value = value.strip().strip('"').replace('\\', '/')
    if os.name == 'nt':
        return Path(os.path.normpath(base / value))
    drive = re.match(r'([a-zA-Z]):', value)
    if drive:
        if drive[1].lower() != 'z':
            return None
        base, value = Path('/'), value[2:]
    elif value.startswith('/'):
        base = Path('/')
    for part in value.split('/'):
        if part == '..':
            base = base.parent
        elif part not in ('', '.'):
            base = child(base, part)
    return base


def inside(path: Path, folder: Path) -> bool:
    return path == folder or folder in path.parents


# --- OptiScaler.ini ---------------------------------------------------------------------------------------------------

class Ini:
    """Read as OptiScaler does: names in any case, the last one counts when a key is there twice, "auto" is the
    default. Every byte is one character, so an INI in any 8-bit encoding is written back as it was."""

    def __init__(self, path: Path):
        self.path = path
        data = path.read_bytes()
        if data[:2] in (b'\xff\xfe', b'\xfe\xff'):
            fail(f'{path} is saved as UTF-16, which OptiScaler cannot read. Save it as UTF-8 and run this again.')
        self.lines = data.decode('latin-1').split('\n')

    def data(self) -> bytes:
        return '\n'.join(self.lines).encode('latin-1')

    def rows(self):
        """(line number, section, key, value) of every key, and key None for a section's own line"""
        section = ''
        for i, line in enumerate(self.lines):
            if i == 0 and line.startswith('\xef\xbb\xbf'):
                line = line[3:]
            line = line.strip()
            if not line or line[0] in ';#':
                continue
            if line[0] == '[':
                section = line[1:].split(']', 1)[0].strip()
                yield i, section, None, None
            elif section:
                key, equals, value = line.partition('=')
                yield (i, section, key.strip() if equals else '',
                       value.strip().encode('latin-1').decode('utf-8', 'replace'))

    def find(self, name):
        """the key's line, the line to insert it after, its value"""
        section, key = name.lower().split('.', 1)
        line = after = value = None
        for i, s, k, v in self.rows():
            if s.lower() != section:
                continue
            after = i
            if k is not None and k.lower() == key:
                line, value = i, v
        return line, after, value

    def get(self, name):
        return self.find(name)[2]

    def set(self, name, value):
        """VALUE, or MISSING to take the key out"""
        section, key = name.split('.', 1)
        line, after, _ = self.find(name)
        text = f'{key}={value}'.encode('utf-8').decode('latin-1')
        if line is not None:
            if value == MISSING:
                del self.lines[line]
            else:
                self.lines[line] = text + ('\r' if self.lines[line].endswith('\r') else '')
            return
        if value == MISSING:
            return
        cr = '\r' if len(self.lines) > 1 and self.lines[0].endswith('\r') else ''
        new, at = ([text], after + 1) if after is not None else ([f'[{section}]', text], len(self.lines))
        if at == len(self.lines):   # the file's last line has no line end of its own ('' after a final newline)
            if self.lines[-1] == '':
                at -= 1
            else:
                self.lines[-1] = self.lines[-1].rstrip('\r') + cr
                self.lines.append('')
        self.lines[at:at] = [line + cr for line in new]


def is_auto(value) -> bool:   # also a key that is missing or empty
    return not value or value.lower() == 'auto'


def same(a, b) -> bool:
    return (a or '').lower() == (b or '').lower()


def is_d4r_route(value) -> bool:
    """[Libraries] NvngxPath names d4r's shim, its ASI or its DLSS-G host: how installs without the Plugin API ran d4r"""
    path = '/' + (value or '').strip().strip('"').replace('\\', '/').lower()
    return path.endswith(('/d4r.asi', '/d4r/nvngx.dll')) or '/d4r/fg/dlssg/' in path


def is_optiscaler_v10(text: str) -> bool:
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith((';', '#')):
            continue
        if '=' in line and line.split('=', 1)[0].strip().lower() == 'rrupscaler':
            return True
    return False


def write_atomic(path: Path, data: bytes):
    """also over a read-only file, which stays read-only"""
    mode = path.stat().st_mode & 0o777 if path.is_file() else 0o644
    target = path.resolve() if path.is_symlink() else path
    tmp = target.with_name(target.name + '.d4r-tmp')
    tmp.write_bytes(data)
    os.chmod(tmp, mode)
    os.replace(tmp, target)


def backup(path: Path):
    """a copy beside PATH that no later run overwrites"""
    if not path.is_file():
        return None
    base = f'{path.name}.d4r-backup.{time.strftime("%Y%m%d-%H%M%S")}'
    copy, number = path.with_name(base), 0
    while copy.exists():
        number += 1
        copy = path.with_name(f'{base}-{number}')
    shutil.copy2(path, copy)
    os.chmod(copy, 0o644)
    return copy


# --- the game folder, OptiScaler and its plugin folder ----------------------------------------------------------------

def find_optiscaler(folder: Path):
    """The OptiScaler DLL in FOLDER: (path, it has Plugin API v3, it is d4r's own patched one), or None. Its bytes are
    only read: "OptiPluginInit" is the export it looks up in plugins, "Registering provider" is RegisterProvider's log
    line, and only d4r's full release makes it import d4r_boot.dll."""
    old = None
    for name in OPTI_NAMES:
        file = child(folder, name)
        if not file.is_file():
            continue
        data = file.read_bytes()
        if b'OptiScaler' not in data:
            continue
        found = (file, b'OptiPluginInit' in data and b'Registering provider' in data, b'd4r_boot.dll' in data)
        if found[1]:
            return found
        old = old or found
    return old


def game_above(folder: Path):
    """The folder with OptiScaler.ini in or above FOLDER; one that also holds OptiScaler itself is preferred"""
    first = None
    for d in (folder, *folder.parents):
        if not child(d, 'OptiScaler.ini').is_file():
            continue
        if find_optiscaler(d):
            return d
        first = first or d
    return first


def scan(roots, depth, seconds=15.0):
    """The folders with OptiScaler.ini in ROOTS, at most DEPTH levels down, not below one that has it"""
    end = time.monotonic() + seconds
    for root in roots:
        level = [root]
        for _ in range(depth + 1):
            below = []
            for d in level:
                if time.monotonic() > end:
                    return
                try:
                    with os.scandir(d) as listing:
                        entries = list(listing)
                except OSError:
                    continue
                if any(e.name.lower() == 'optiscaler.ini' for e in entries):
                    yield d
                    continue
                below += [Path(e.path) for e in entries if e.is_dir(follow_symlinks=False)]
            level = sorted(below)


def folder_of(answer: str):
    """The folder for a path the user gave, a file in it included: (folder or None, the path as text)"""
    text = answer.strip().strip('"\'')
    if text.startswith('file://'):   # dragged from a file manager
        from urllib.parse import unquote, urlparse
        text = unquote(urlparse(text).path)
    path = Path(os.path.abspath(os.path.expanduser(text)))
    if not path.exists() and '\\' in text:   # dragged into a terminal: "\ " for a space
        path = Path(os.path.abspath(os.path.expanduser(re.sub(r'\\(.)', r'\1', text))))
    if path.is_file():
        path = path.parent
    return (path.resolve() if path.is_dir() else None), text


def game_in(answer: str):
    """The folder with OptiScaler.ini for a path the user gave: the game's folder, a folder above it, or a file in it.
    Prints why when there is none, and returns None."""
    path, text = folder_of(answer)
    if path is None:
        print(f'  There is no folder {text}')
        return None
    found = sorted(scan([path], 6))
    if len(found) == 1:
        return found[0]
    if found:
        print(f'  There is more than one OptiScaler.ini in {path}. Give the folder of the one to use:')
        for d in found:
            print(f'    {d}')
    elif find_optiscaler(path):
        print(f'  {path} has OptiScaler, but no OptiScaler.ini. Copy the one from OptiScaler\'s archive there.')
    else:
        print(f'  There is no OptiScaler in {path} (no OptiScaler.ini).')
    return None


# --- OptiScaler itself, for a game without it -------------------------------------------------------------------------

def exe_folder(path: Path):
    """Where OptiScaler goes in the game folder PATH: beside Unreal's *-Shipping.exe, else PATH when it has an .exe"""
    unreal, level = set(), [path]
    for _ in range(6):
        below = []
        for d in level:
            try:
                entries = list(os.scandir(d))
            except OSError:
                continue
            if any(re.fullmatch(r'.*-(win64|wingdk)-shipping\.exe', e.name.lower()) for e in entries):
                unreal.add(d)
            below += [Path(e.path) for e in entries if e.is_dir(follow_symlinks=False) and e.name.lower() != 'engine']
        level = below
    if unreal:
        return unreal.pop() if len(unreal) == 1 else None
    return path if any(f.suffix.lower() == '.exe' and f.is_file() for f in path.iterdir()) else None


def fetch_optiscaler(release) -> Path:
    """the pinned archive, from the cache or downloaded, with its SHA-256 checked"""
    cache = Path(os.environ.get('D4R_CACHE_DIR') or
                 Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'd4r') / 'optiscaler'
    archive = cache / release['url'].rsplit('/', 1)[1]
    if archive.is_file() and sha256(archive) == release['sha256']:
        return archive
    if not shutil.which('curl'):
        fail('Missing curl. Install it and run this script again. Nothing was changed.')
    cache.mkdir(parents=True, exist_ok=True)
    partial = archive.with_name(archive.name + '.part')
    print(f"Downloading OptiScaler {release['tag']}...", flush=True)
    try:
        done = subprocess.run(['curl', '--fail', '--location', '--show-error', '--retry', '3', '--connect-timeout', '30',
                               '--progress-bar', '--proto', '=https', '--proto-redir', '=https', '--output', str(partial),
                               release['url']])
        if done.returncode or not partial.is_file():
            fail('OptiScaler could not be downloaded. Nothing was changed.')
        if sha256(partial) != release['sha256']:
            fail('The downloaded OptiScaler does not have the expected SHA-256. Nothing was changed.')
        os.replace(partial, archive)
    finally:
        partial.unlink(missing_ok=True)
    return archive


def add_optiscaler(package: Path, game: Path):
    """The stock OptiScaler d4r was tested with (d4r/optiscaler-release.json) into GAME, as dxgi.dll. Never over a file
    that is there; a failed copy is taken back."""
    release = json.loads((package / 'd4r/optiscaler-release.json').read_text())
    for name in ('dxgi.dll', 'OptiScaler', 'OptiScaler.ini'):
        if os.path.lexists(child(game, name)):
            fail(f'{child(game, name)} already exists, and OptiScaler would replace it. If you do not need it, move it away '
                 'and run this again; otherwise set OptiScaler up yourself with another name. Nothing was changed.')
    seven = next((tool for tool in map(shutil.which, ('7zz', '7z', '7za')) if tool), None)
    if not seven:
        fail('Missing 7-Zip. Install 7zip (or p7zip) and run this script again. Nothing was changed.')
    archive = fetch_optiscaler(release)
    with tempfile.TemporaryDirectory(prefix='d4r-optiscaler-') as temporary:
        source = Path(temporary)
        done = subprocess.run([seven, 'x', '-y', f'-o{source}', str(archive)], stdout=subprocess.DEVNULL)
        wrong = [name for name, digest in release['files'].items()
                 if not (source / name).is_file() or sha256(source / name) != digest]
        if done.returncode or wrong:
            fail(f"OptiScaler's archive could not be unpacked{': ' + wrong[0] if wrong else ''}. Nothing was changed.")
        made = []
        try:
            for name in release['files']:
                # its licences go into its own folder, not beside the game's files
                target = game / ('dxgi.dll' if name == 'OptiScaler.dll' else
                                 f'OptiScaler/{name}' if name.startswith('Licenses/') else name)
                folder, new = target.parent, []
                while not folder.exists():
                    new.append(folder)
                    folder = folder.parent
                target.parent.mkdir(parents=True, exist_ok=True)
                made += reversed(new)
                made.append(target)
                shutil.copyfile(source / name, target)
                os.chmod(target, 0o644)
        except BaseException:
            for path in reversed(made):
                path.rmdir() if path.is_dir() else path.unlink(missing_ok=True)
            raise
    print(f"Added OptiScaler {release['tag']} to {game}. d4r's uninstall.sh leaves it there; to remove it as well, delete\n"
          'dxgi.dll, OptiScaler.ini and the OptiScaler folder afterwards.')


def offer_optiscaler(package: Path, answer: str, wanted: bool, yes: bool):
    """For the folder ANSWER of a game without OptiScaler: adds it when asked to, and returns the game's folder"""
    path = folder_of(answer)[0]
    if path is None or find_optiscaler(path) or next(scan([path], 6), None):
        return None
    if not wanted and (yes or not (sys.stdin.isatty() and sys.stdout.isatty())):
        return None
    game = exe_folder(path)
    if not game:
        print(f"  To add OptiScaler there as well, give the folder that holds the game's .exe (Unreal games: "
              'GAME/Binaries/Win64).')
        return None
    if not wanted:
        try:
            reply = input(f'Download OptiScaler and add it to {game}? [Y/n] ').strip().lower()
        except EOFError:
            return None
        if reply and not reply.startswith('y'):
            return None
    add_optiscaler(package, game)
    return game


def game_roots():
    """The folders Steam, Heroic (Epic, GOG, Amazon), Legendary and Lutris installed games in"""
    home = Path.home()
    roots = []
    for steam in ('.local/share/Steam', '.steam/steam', '.steam/root', '.var/app/com.valvesoftware.Steam/.local/share/Steam',
                  '.var/app/com.valvesoftware.Steam/data/Steam', 'snap/steam/common/.local/share/Steam'):
        steam = home / steam
        libraries = [steam]
        try:
            text = (steam / 'steamapps/libraryfolders.vdf').read_text(encoding='utf-8', errors='replace')
            libraries += [Path(p.replace('\\\\', '\\')) for p in re.findall(r'"path"\s+"([^"]+)"', text)]
        except OSError:
            pass
        for library in libraries:
            try:
                roots += [d for d in (library / 'steamapps/common').iterdir()]
            except OSError:
                pass

    def install_paths(node):   # every "install_path" of a launcher's list, whatever its layout
        if isinstance(node, dict):
            if isinstance(node.get('install_path'), str):
                yield node['install_path']
            for value in node.values():
                yield from install_paths(value)
        elif isinstance(node, list):
            for value in node:
                yield from install_paths(value)

    heroic = [home / '.config/heroic', home / '.var/app/com.heroicgameslauncher.hgl/config/heroic']
    lists = [home / '.config/legendary/installed.json']
    for config in heroic:
        lists += [config / name for name in ('legendaryConfig/legendary/installed.json', 'gog_store/installed.json',
                                             'nile_config/nile/installed.json', 'sideload_apps/library.json')]
    for file in lists:
        try:
            roots += [Path(p) for p in install_paths(json.loads(file.read_text(encoding='utf-8')))]
        except (OSError, ValueError):
            pass
    for lutris in ('.local/share/lutris/pga.db', '.var/app/net.lutris.Lutris/data/lutris/pga.db'):
        if not (home / lutris).is_file():
            continue
        try:
            database = sqlite3.connect(f'file:{home / lutris}?mode=ro', uri=True)
            try:
                roots += [Path(row[0]) for row in database.execute('SELECT directory FROM games WHERE installed = 1') if row[0]]
            finally:
                database.close()
        except sqlite3.Error:
            pass
    seen = {}
    for root in roots:
        try:
            if root.is_absolute() and root.is_dir():
                seen.setdefault(root.resolve())
        except OSError:
            pass
    return sorted(seen)


def pick_game(answer: str, games):
    """ANSWER is a number from the list GAMES, or a folder"""
    if answer.isdigit() and not Path(answer).is_dir():
        if 1 <= int(answer) <= len(games):
            return games[int(answer) - 1]
        print(f'  There is no number {answer} in the list.')
        return None
    return game_in(answer)


def ask_game(yes: bool, there_text='   (has d4r: updates it)', package=None, wanted=False):
    if yes or not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None
    print('Looking for games with OptiScaler...')
    games = list(scan(game_roots(), 4))
    if games:
        print('Which game?')
        for number, game in enumerate(games, 1):
            there = there_text if child(plugin_folder(game, Ini(child(game, 'OptiScaler.ini')), quiet=True), 'd4r.asi').is_file() else ''
            print(f'  {number}. {game}{there}')
        print('Not in the list? Give the folder that holds OptiScaler (OptiScaler.ini, next to the game\'s .exe).')
    else:
        print('Which game? Give the folder that holds OptiScaler (OptiScaler.ini, next to the game\'s .exe).')
    while True:
        try:
            answer = input('Number or folder (Enter to stop): ' if games else 'Folder (Enter to stop): ').strip()
        except EOFError:
            return None
        if not answer:
            return None
        game = pick_game(answer, games)
        if not game and package:
            game = offer_optiscaler(package, answer, wanted, yes)
        if game:
            return game


def opti_folder(game: Path, ini: Ini) -> Path:
    """[Libraries] OptiDllPath: OptiScaler's DLLs, and streamline/"""
    value = ini.get('Libraries.OptiDllPath')
    folder = linux_path(game, 'OptiScaler' if is_auto(value) else value)
    return folder if folder and folder.is_dir() else game


def plugin_folder(game: Path, ini: Ini, quiet=False) -> Path:
    """where OptiScaler looks for *.asi; it may not exist yet"""
    value = ini.get('Plugins.Path')
    if not is_auto(value):
        folder = linux_path(game, value)
        if folder and folder.is_dir():
            return folder
        if folder is None and not quiet:
            fail(f'OptiScaler.ini: [Plugins] Path={value} is on a drive of the game\'s Proton prefix. Set it to auto, '
                 'or to a path relative to the game, and run this again.')
        if not quiet:
            print(f'OptiScaler.ini: [Plugins] Path={value} is not a folder, so OptiScaler uses its default one.')
    return child(opti_folder(game, ini), 'plugins')


# --- files ------------------------------------------------------------------------------------------------------------

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def in_use(files):
    """The first of FILES that a running program has mapped (Wine maps the DLLs it loads), or None"""
    paths = {str(file.resolve()) for file in files if file.is_file()}
    for maps in Path('/proc').glob('[0-9]*/maps'):
        try:
            text = maps.read_text(errors='surrogateescape')
        except OSError:   # another user's process, or gone
            continue
        for line in text.splitlines():
            cells = line.split(None, 5)
            if len(cells) == 6 and cells[5] in paths:
                return Path(cells[5])
    return None


def assert_writable(folder: Path):
    probe = folder / f'.d4r-write-test-{os.getpid()}'
    try:
        probe.write_bytes(b'')
        probe.unlink()
    except OSError as error:
        fail(f'cannot write to {folder} ({error.strerror}). Give your user write access to the game folder.')


def copy_over(source: Path, destination: Path):
    """whole or not at all; also over a read-only file, and the copy is writable"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + '.d4r-tmp')
    shutil.copy2(source, tmp)
    os.chmod(tmp, (source.stat().st_mode & 0o755) | 0o600)
    os.replace(tmp, destination)


def read_package_list(runtime: Path):
    """d4r/package-files.sha256: path (relative to the folder holding d4r/) -> SHA-256"""
    files = {}
    try:
        text = (runtime / 'package-files.sha256').read_text(encoding='utf-8')
    except OSError:
        return files
    for line in text.splitlines():
        match = re.fullmatch(r'([0-9a-f]{64}) [ *](.+)', line)
        if match:
            files[match[2].replace('\\', '/')] = match[1]
    return files


def merge_d4r_ini(new: Path, old: Path, defaults):
    """d4r.ini on an update: the new file with the values the user changed. DEFAULTS is the d4r.ini the old version
    shipped (None when unknown: then every value that differs from the new file counts as the user's)."""
    merged, user = Ini(new), Ini(old)
    shipped = Ini(defaults) if defaults else None
    kept = []
    for _, section, key, _ in list(user.rows()):
        if not key:
            continue
        name = f'{section}.{key}'
        value = user.get(name)
        if (shipped and value == shipped.get(name)) or value == merged.get(name):
            continue
        merged.set(name, value)
        kept.append(f'[{section}] {key}={value}')
    return merged.data(), kept


def copy_plugin(package: Path, plugins: Path, files):
    """The package's files into PLUGINS, over an older d4r there: only what differs is copied, files only the old
    version had go, and what the installer and the user added (NVIDIA's DLLs, the models, logs) stays. d4r.asi last."""
    target = plugins / 'd4r'
    old = read_package_list(target)
    for name, digest in old.items():
        file = plugins / name
        # beside d4r/: the scripts of a package that was extracted right into the plugin folder; they are in d4r/ now
        gone = name not in files if name.startswith('d4r/') else name != 'd4r.asi'
        if gone and '..' not in Path(name).parts and name != 'd4r/d4r.ini' and file.is_file() and sha256(file) == digest:
            file.unlink()
    stale = target / 'nvcuda.dll'   # the bridge's old name, also in an install without a file list
    if 'd4r/nvcuda.dll.so' in files and 'd4r/nvcuda.dll' not in files and stale.is_file():
        stale.unlink()
    names = [n for n in files if n.startswith('d4r/') and n != 'd4r/d4r.ini'] + ['d4r.asi']
    if not old:
        print('Copying the plugin...')
    # the d4r.ini first: a run that is interrupted later must not take the new one for the user's
    new_ini, user_ini, defaults = package / 'd4r/d4r.ini', target / 'd4r.ini', target / 'd4r.ini.default'
    if user_ini.is_file() and sha256(user_ini) != old.get('d4r/d4r.ini'):
        data, kept = merge_d4r_ini(new_ini, user_ini, defaults if defaults.is_file() else None)
        write_atomic(user_ini, data)
        if kept:
            print(f"d4r.ini: kept your settings: {', '.join(kept)}")
    else:
        copy_over(new_ini, user_ini)
    copy_over(new_ini, defaults)
    copied = 0
    for name in names:
        file = plugins / name
        if file.is_file() and sha256(file) == files[name]:
            continue
        copy_over(package / name, file)
        copied += 1
    # what is here now: without the package's files beside d4r/, which stay in the package
    write_atomic(target / 'package-files.sha256', ''.join(
        f'{digest}  {name}\n' for name, digest in files.items() if name.startswith('d4r/') or name == 'd4r.asi').encode())
    print(f'Installed: {plugins}/d4r.asi and {target} ({copied} of {len(names)} files new or changed)' if copied else
          f'{plugins}/d4r.asi and {target} are up to date.')


# --- the install record -----------------------------------------------------------------------------------------------

def read_record(runtime: Path):
    file = runtime / RECORD
    return [line.split('\t') for line in file.read_text(encoding='utf-8').splitlines() if line] if file.is_file() else []


def write_record(runtime: Path, rows):
    write_atomic(runtime / RECORD, ''.join('\t'.join(row) + '\n' for row in rows).encode('utf-8'))


def find_row(ini: Ini, rows, name):
    return next((row for row in rows if row[0] == 'ini' and len(row) == 5 and row[1] == str(ini.path) and row[2] == name), None)


def holds(current, value) -> bool:
    """VALUE is what CURRENT says; OptiScaler's menu saves its own defaults (0, nofg) as auto"""
    return same(current, value) or (is_auto(current) and value.lower() in ('0', 'nofg'))


def set_recorded(ini: Ini, rows, name, value):
    """Sets NAME=VALUE and notes it in ROWS; the value from before the first install stays the one to go back to"""
    before = ini.get(name)
    ini.set(name, value)
    row = find_row(ini, rows, name)
    if row:
        row[3] = value
        return
    rows.append(['ini', str(ini.path), name, value, MISSING if before is None else before])


# --- place ------------------------------------------------------------------------------------------------------------

def d3d12_conflict(game: Path, runtime: Path):
    """OptiScaler as d3d12.dll would be replaced by d4r's own d3d12.dll"""
    current, ours = child(game, 'd3d12.dll'), runtime / 'd3d12.dll'
    if ours.is_file() and current.is_file():
        data = current.read_bytes()
        return b'optiscaler' in data.lower() and data != ours.read_bytes()
    return False


def result(path, *folders):
    if path:
        Path(path).write_text(''.join(f'{folder}\n' for folder in folders), encoding='utf-8')


def find_target(package: Path, game_path, yes, what, add=False, wanted=False):
    if game_path:
        game = game_in(game_path)
        if not game and add:
            game = offer_optiscaler(package, game_path, wanted, yes)
        if not game:
            no_optiscaler(f'no OptiScaler to {what} in {game_path}.')
        return game
    game = game_above(package) or ask_game(yes, package=package if add else None, wanted=wanted)
    if not game:
        no_optiscaler(f'no OptiScaler.ini found in or above {package}. Name the game\'s folder: '
                      'bash install.sh --game "/path/to/the game"')
    return game


def place(package: Path, game_path, yes, result_file, wanted=False):
    source = package / 'd4r'
    files = read_package_list(source)
    absent = [name for name in files if not (package / name).is_file()]
    if not files or absent:
        fail('this package is not complete (' + (
            f"{len(absent)} of {len(files)} files missing: {', '.join(absent[:5])}{', ...' if len(absent) > 5 else ''}"
            if absent else 'd4r/package-files.sha256 is missing') + '). Extract the whole zip again.')
    game = find_target(package, game_path, yes, 'add d4r to', add=True, wanted=wanted)
    ini = Ini(child(game, 'OptiScaler.ini'))
    # OptiScaler 0.9 has no Plugin API: there the plugin runs from where the user put it, which [Plugins] Path names then
    legacy = not is_optiscaler_v10(ini.data().decode('latin-1')) and package != game and inside(package, game)
    plugins = package if legacy else plugin_folder(game, ini)
    target = plugins / 'd4r'
    opti = find_optiscaler(game)
    if not opti:
        no_optiscaler(f'{game} has an OptiScaler.ini, but not OptiScaler itself ({", ".join(OPTI_NAMES[:8])}).')
    # d4r's own release brings a patched OptiScaler: that install has its own route to d4r and its own uninstaller
    if opti[2]:
        no_optiscaler(f'{opti[0]} is the OptiScaler from d4r\'s own full release, not a stock one. Run '
                      f'bash uninstall.sh in {game} first.')
    if not opti[1] and not legacy:
        no_optiscaler(f'{opti[0]} is too old: it has no Plugin API v3, which the current nightlies have. If it came with '
                      'd4r\'s own full release, run that release\'s uninstall.sh first.')
    print(f'OptiScaler: {opti[0]}')
    print(f'Plugin folder: {plugins}')
    if opti[0].name.lower() == 'optiscaler.dll':
        print('Note: OptiScaler.dll still has its original name, so the game does not load it by itself. Run its setup_linux.sh.')
    if d3d12_conflict(game, source):
        fail('OptiScaler is installed as d3d12.dll. Use another loader name (dxgi.dll or winmm.dll), then run this again')
    dlls = [p for p in target.rglob('*') if p.suffix.lower() in ('.dll', '.asi', '.so')] if target.is_dir() else []
    busy = in_use([opti[0], plugins / 'd4r.asi', *(child(game, n) for n in (*PAIR, OLD_CORE)), *dlls])
    if busy:
        fail(f'{busy} is in use. Close the game, then run this installer again. Nothing was changed.')
    assert_writable(game)
    plugins.mkdir(parents=True, exist_ok=True)
    assert_writable(plugins)

    if package != plugins:
        copy_plugin(package, plugins, files)
    elif sha256(target / 'd4r.ini') == files.get('d4r/d4r.ini'):
        copy_over(target / 'd4r.ini', target / 'd4r.ini.default')   # what an update compares with
    for name in SCRIPTS:
        script = next((f for f in (package / name, source / name) if f.is_file()), None)
        if script and script != target / name:
            copy_over(script, target / name)
    if package != plugins and inside(package, game):
        rows = read_record(target)
        if ['package', str(package)] not in rows:
            write_record(target, rows + [['package', str(package)]])
    if game / 'd4r' not in (target, source) and (game / 'd4r/nvngx.dll').is_file():
        print(f'Note: {game}/d4r is left from another d4r install and is not used by the plugin. If you changed settings '
              f'in its d4r.ini, set them in {target}/d4r.ini too; then you can delete that folder.')
    result(result_file, game, plugins, opti_folder(game, ini))


def locate(package: Path, game_path, yes, result_file):
    """for uninstall.sh: the installed plugin, from an extracted package or from the plugin itself"""
    runtime = package / 'd4r'
    installed = (runtime / RECORD).is_file()
    game = game_in(game_path) if game_path else game_above(package)
    if not game and installed:   # a plugin folder outside the game: the INI the installer changed names it
        game = next((Path(row[1]).parent for row in read_record(runtime) if row[0] == 'ini' and Path(row[1]).is_file()), None)
    if installed and not game_path:
        result(result_file, game or '', package)
        return
    if not game and not game_path:
        game = ask_game(yes, '   (has d4r)')
    if not game:
        fail('which game? Run uninstall.sh in the game\'s OptiScaler/plugins/d4r folder, or: '
             'bash uninstall.sh --game "/path/to/the game"')
    plugins = plugin_folder(game, Ini(child(game, 'OptiScaler.ini')))
    if (plugins / 'd4r.asi').is_file() or (plugins / 'd4r').is_dir():
        result(result_file, game, plugins)
    elif inside(package, game):
        result(result_file, game, package)
    else:
        fail(f'd4r is not installed in {game} (no d4r.asi in {plugins})')


# --- connect ----------------------------------------------------------------------------------------------------------

def plugin_table(*groups):
    """(when, Section.Key, value) of plugin.settings, the one table both installers read"""
    for line in Path(__file__).resolve().with_name('plugin.settings').read_text(encoding='utf-8').splitlines():
        match = re.fullmatch(r'\s*(need|default|fg|native|linux)\s+([^=\s]+)\s*=\s*(.*?)\s*', line)
        if match and match[1] in groups:
            yield match[1], match[2], match[3]


def find_game(plugin_dir: Path, game, ini):
    if ini:
        ini = Path(ini).resolve()
        return (Path(game).resolve() if game else ini.parent), ini
    game = Path(game).resolve() if game else game_above(plugin_dir)
    if not game:
        fail(f'no OptiScaler.ini found in or above {plugin_dir}. Install OptiScaler first (its OptiScaler.ini must exist), '
             'or pass --game DIR / --ini FILE.')
    return game, child(game, 'OptiScaler.ini')


def plugin_keys(ini: Ini, rows, plugin_dir: Path):
    """OptiScaler v10 with OptiPluginApi v3 RegisterProvider: d4r.asi registers itself as the "D4R" DLSS SR and DLSS RR
    provider, so it needs no NvngxPath. Returns what was set."""
    changed = []
    # From a d4r proxy install, or an ASI install from before the Plugin API: NvngxPath's route to d4r goes, "dlss",
    # which meant d4r through that route, becomes the plugin's name, and its frame generation choice is made anew
    route = ini.get('Libraries.NvngxPath')
    if is_d4r_route(route):
        ini.set('Libraries.NvngxPath', 'auto')
        changed.append(f'[Libraries] NvngxPath=auto (was {route})')
        if same(ini.get('Upscalers.Dx12Upscaler'), 'dlss'):
            ini.set('Upscalers.Dx12Upscaler', 'auto')
        host = '/d4r/fg/dlssg/' in '/' + route.replace('\\', '/').lower()
        for key in ('Enabled', 'FGInput', 'FGOutput', 'FGNvngxReplacement'):
            value = ini.get(f'FrameGen.{key}')
            if value is not None and (host or value.lower() in ('false', 'nofg')):
                ini.set(f'FrameGen.{key}', 'auto')
                row = find_row(ini, rows, f'FrameGen.{key}')
                if row:
                    row[3] = 'auto'   # not a choice of the user's
    if plugin_folder(ini.path.parent, ini, quiet=True).resolve() != plugin_dir:
        # the user's own plugin folder, which OptiScaler does not look in by itself
        value = windows_path(plugin_dir)
        set_recorded(ini, rows, 'Plugins.Path', value)
        changed.append(f'[Plugins] Path={value}')
    return changed + set_keys(ini, rows, plugin_table('need', 'default', 'linux'))


def own_dlssg(game: Path, opti: Path) -> bool:
    """whether to leave FG to the game's own DLSS-G (the full release's search, in d4r-features.py). Only when asked for:
    Subliminal (UE 5.8, Proton) once stayed on a black screen with that route, and starts with OptiScaler's"""
    if os.environ.get('D4R_OWN_DLSSG') != '1':
        return False
    spec = importlib.util.spec_from_file_location('d4r_features', Path(__file__).resolve().with_name('d4r-features.py'))
    features = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(features)
    return features.game_streamline(game, opti)


def fg_keys(ini: Ini, rows, own):
    """OWN: the game has its own DLSS-G"""
    # the fakenvapi ones are for Windows: under Proton Reflex goes through DXVK-NVAPI (UseFakenvapi=false). So is the
    # GPU's name: there d4r_boot.dll gives NVAPI the identity, and the full release sets none in OptiScaler.ini
    native = [row for row in plugin_table('native') if not row[1].startswith(('fakenvapi.', 'Spoofing.Spoofed'))]
    replaced = [row[1] for row in native] if own else []
    wanted = [row for row in plugin_table('fg') if not row[1].startswith('fakenvapi.') and row[1] not in replaced]
    if own:
        wanted += native
    changed, picked, there = [], [], True
    for _, name, value in wanted:
        if name in ('FrameGen.FGInput', 'FrameGen.FGOutput'):
            row = find_row(ini, rows, name)
            there = there and holds(ini.get(name), value)
            if not holds(ini.get(name), row[3] if row else 'nofg'):
                picked.append(name)
    # nothing more to set when the route is there, unless the user picked the game's own DLSS-G before d4r did
    if (not own or 'FrameGen.FGInput' not in picked) if there else picked:
        wanted = [row for row in wanted if row[1] == 'FrameGen.FGNvngxReplacement']
        if not there:
            choice = 'input "DLSSG via Nvngx"' if own else 'output DLSSG'
            print('OptiScaler.ini already has a frame generation choice, so it stays. To use d4r\'s DLSS Frame Generation: '
                  f'in OptiScaler\'s\n  menu (Insert) pick the FG {choice} and "D4R" as the FG Nvngx replacement, save '
                  'the INI and restart the game.')
    else:
        # what only the other route has goes back to the value from before
        for _, name, _ in native:
            row = find_row(ini, rows, name)
            if name not in (w[1] for w in wanted) and row and holds(ini.get(name), row[3]):
                ini.set(name, row[4])
                rows.remove(row)
                changed.append('[{}] {}={}'.format(*name.split('.', 1), row[4]))
    return changed + set_keys(ini, rows, wanted)


def set_keys(ini: Ini, rows, wanted):
    changed = []
    for when, name, value in wanted:
        current = ini.get(name)
        if same(current, value):
            continue
        section, key = name.split('.', 1)
        free = is_auto(current) or when == 'need' or \
            (name in ('FrameGen.FGInput', 'FrameGen.FGOutput') and same(current, 'nofg'))
        # set by d4r before: the user's when changed since (OptiScaler saves an FGNvngxReplacement it does not use as auto)
        row = find_row(ini, rows, name) if when in ('fg', 'native') and key != 'FGNvngxReplacement' else None
        if row:
            if holds(current, value):
                continue
            free = holds(current, row[3])
        if not free:
            print(f'OptiScaler.ini: kept your [{section}] {key}={current} (d4r\'s would be {value})')
            continue
        set_recorded(ini, rows, name, value)
        changed.append(f'[{section}] {key}={value}')
    return changed


def save_keys(ini: Ini, runtime: Path, rows, changed):
    """one backup, the record, then the INI"""
    saved = backup(ini.path)
    write_record(runtime, rows)
    write_atomic(ini.path, ini.data())
    print(f"OptiScaler.ini: set {', '.join(changed)}\n  The file from before is {saved}")


def merge_legacy(text: str, plugin: Path, asi: Path) -> str:
    bom = '\ufeff' if text.startswith('\ufeff') else ''
    text = text[len(bom):]
    newline = '\r\n' if '\r\n' in text else '\n'
    lines = text.splitlines(keepends=True)
    values = {('Plugins', 'Path'): windows_path(plugin), ('Libraries', 'NvngxPath'): windows_path(asi)}
    for section, key, value, always in DEFAULTS_LEGACY:
        if value is None:   # a path of this install
            value = values[section, key]
        starts = [i for i, l in enumerate(lines) if l.strip().lower() == f'[{section.lower()}]']
        if len(starts) > 1:
            fail(f'OptiScaler.ini has [{section}] twice; remove one')
        if not starts:
            if lines and not lines[-1].endswith('\n'):
                lines[-1] += newline
            lines += [f'[{section}]{newline}', f'{key}={value}{newline}']
            continue
        end = len(lines)
        match = None
        for i in range(starts[0] + 1, len(lines)):
            line = lines[i].strip()
            if line.startswith('['):
                end = i
                break
            if '=' in line and line.split('=', 1)[0].strip().lower() == key.lower() and not line.startswith((';', '#')):
                if match is not None:
                    fail(f'OptiScaler.ini sets {key} twice in [{section}]; remove one')
                match = i
        if match is not None:
            if always and lines[match].split('=', 1)[1].strip() != value:
                ending = '\r\n' if lines[match].endswith('\r\n') else '\n' if lines[match].endswith('\n') else ''
                lines[match] = f'{key}={value}{ending}'
        else:
            # insert after the last non-blank line of the section
            at = end
            while at > starts[0] + 1 and not lines[at - 1].strip():
                at -= 1
            if not lines[at - 1].endswith('\n'):
                lines[at - 1] += newline
            lines.insert(at, f'{key}={value}{newline}')
    return bom + ''.join(lines)


def install_pair(game: Path, runtime: Path) -> bool:
    """d4r's D3D12 beside the game's exe, where the game's own import of d3d12.dll finds it. The hashes go to
    installed-files.sha256: by them an update and uninstall.sh tell d4r's files from the game's."""
    changed = False
    log = runtime / 'installed-files.sha256'
    logged = log.read_text(encoding='utf-8').splitlines() if log.is_file() else []
    ours = {line.split('  ', 1)[0] for line in logged if '.d4r-backup' not in line}   # those are the game's
    for name in PAIR:
        source, destination = runtime / name, child(game, name)
        if not source.is_file():
            continue
        digest = sha256(source)
        if not destination.is_file() or sha256(destination) != digest:
            if destination.is_file() and sha256(destination) not in ours and OLD_CORE.encode() not in destination.read_bytes():
                backup(destination)
            copy_over(source, destination)
            print(f'installed {destination}')
            changed = True
        line = f'{digest}  {destination}'
        if line not in logged:
            logged.append(line)
            write_atomic(log, ('\n'.join(logged) + '\n').encode('utf-8'))
    old_core = child(game, OLD_CORE)
    if old_core.is_file() and (runtime / PAIR[1]).is_file():
        old_core.unlink()
        changed = True
    return changed


def connect(plugin_dir: Path, game, ini_path, frame_generation):
    asi, runtime = plugin_dir / 'd4r.asi', plugin_dir / 'd4r'
    if not asi.is_file():
        fail(f'd4r.asi not found in {plugin_dir}; run this installer from the folder that holds d4r.asi')
    if not (runtime / 'd4r.ini').is_file():
        fail(f'{runtime}{os.sep}d4r.ini not found; keep the d4r folder next to d4r.asi')
    game, ini_path = find_game(plugin_dir, game, ini_path)
    if not ini_path.is_file():
        fail(f'{ini_path} not found. Install OptiScaler first (its OptiScaler.ini must exist)')
    ini = Ini(ini_path)
    before = ini.data()
    if not is_optiscaler_v10(before.decode('latin-1')):
        if frame_generation:
            return
        if d3d12_conflict(game, runtime):
            fail('OptiScaler is installed as d3d12.dll. Use another loader name (dxgi.dll or winmm.dll), then run this again')
        after = merge_legacy(before.decode('utf-8'), plugin_dir, asi).encode('utf-8')
        changed = install_pair(game, runtime)
        if after != before:
            backup(ini_path)
            write_atomic(ini_path, after)
            print(f'updated {ini_path}')
        elif not changed:
            print('already set up')
        print(f'game folder: {game}')
        return
    rows = read_record(runtime)
    if frame_generation:
        keys = fg_keys(ini, rows, own_dlssg(game, opti_folder(game, ini)))
    else:
        if d3d12_conflict(game, runtime):
            fail('OptiScaler is installed as d3d12.dll. Use another loader name (dxgi.dll or winmm.dll), then run this again')
        keys = plugin_keys(ini, rows, plugin_dir)
        install_pair(game, runtime)
    if ini.data() == before:
        print(f"OptiScaler.ini: nothing to change{' for frame generation' if frame_generation else ''}.")
    else:
        save_keys(ini, runtime, rows, keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path, help='PACKAGE or PLUGIN_DIR')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--place', action='store_true')
    mode.add_argument('--locate', action='store_true')
    mode.add_argument('--fg', action='store_true')
    parser.add_argument('--game')
    parser.add_argument('--ini')
    parser.add_argument('--yes', action='store_true', help='no questions')
    parser.add_argument('--with-optiscaler', action='store_true', help='--place: add OptiScaler to a game without it')
    parser.add_argument('--result', help='--place, --locate: the file for the folders')
    args = parser.parse_args()
    folder = args.folder.resolve()
    try:
        if args.place:
            place(folder, args.game, args.yes, args.result, args.with_optiscaler)
        elif args.locate:
            locate(folder, args.game, args.yes, args.result)
        else:
            connect(folder, args.game, args.ini, args.fg)
    except OSError as error:
        fail(f'{error.filename}: {error.strerror}' if error.filename else str(error))
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == '__main__':
    main()
