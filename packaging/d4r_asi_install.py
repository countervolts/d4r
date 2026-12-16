#!/usr/bin/env python3
"""Connects d4r.asi to OptiScaler. Run by install.sh / install.ps1 from the folder holding d4r.asi.

  d4r_asi_install.py PLUGIN_DIR [--game DIR] [--ini FILE]

PLUGIN_DIR holds d4r.asi and d4r/. The game folder (the one with OptiScaler.ini and the game's .exe) is found by
walking up from there. Does three things, all repeatable:
  - copies d4r/d3d12.dll and d4r/d4r12core.dll beside the game's exe (if the release has them), keeping a
    .d4r-backup copy of a file it replaces;
  - points OptiScaler.ini at d4r.asi ([Libraries] NvngxPath, [Plugins] Path, LoadAsiPlugins);
  - sets the d4r defaults OptiScaler.ini lacks, never touching a value the user already chose.
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

# (section, key, value, always): "always" settings are the route to d4r and follow the plugin when it moves; the rest
# are defaults, written only when the key is missing (or "auto" for OptiScaler v10's provider selectors).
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

# OptiScaler v10 with OptiPluginApi v3 RegisterProvider: d4r.asi registers itself as the "d4r" DLSS SR, DLSS RR,
# and DLSS-G provider without replacing OptiScaler's NvngxPath or shipping a custom OptiScaler.ini.
DEFAULTS_V10 = [
    ('Upscalers', 'Dx12Upscaler', 'd4r', False),
    ('Upscalers', 'RRUpscaler', 'd4r', False),
    ('Plugins', 'LoadAsiPlugins', 'true', True),
    ('Plugins', 'Path', None, True),
]


def is_optiscaler_v10(text: str) -> bool:
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith((';', '#')):
            continue
        if '=' in line and line.split('=', 1)[0].strip().lower() == 'rrupscaler':
            return True
    return False


def fail(message):
    print(f'd4r ASI install: {message}', file=sys.stderr)
    sys.exit(1)


def windows_path(path: Path) -> str:
    """The path as the game (Wine/Proton on Linux, or Windows) opens it."""
    if os.name == 'nt':
        return str(path)
    return 'Z:' + str(path).replace('/', '\\')


def find_game(plugin_dir: Path, game, ini):
    if ini:
        ini = Path(ini).resolve()
        return (Path(game).resolve() if game else ini.parent), ini
    if game:
        game = Path(game).resolve()
        return game, game / 'OptiScaler.ini'
    here = plugin_dir
    for _ in range(5):
        if (here / 'OptiScaler.ini').is_file():
            return here, here / 'OptiScaler.ini'
        if here.parent == here:
            break
        here = here.parent
    fail(f'no OptiScaler.ini found in or above {plugin_dir}. Install OptiScaler first (its OptiScaler.ini must exist), '
         'or pass --game DIR / --ini FILE.')


def merge(text: str, plugin: Path, asi: Path) -> str:
    bom = '﻿' if text.startswith('﻿') else ''
    text = text[len(bom):]
    newline = '\r\n' if '\r\n' in text else '\n'
    lines = text.splitlines(keepends=True)
    v10 = is_optiscaler_v10(text)
    defaults = DEFAULTS_V10 if v10 else DEFAULTS_LEGACY
    values = {('Plugins', 'Path'): windows_path(plugin), ('Libraries', 'NvngxPath'): windows_path(asi)}
    for section, key, value, always in defaults:
        value = values.get((section, key), value)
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
            current_val = lines[match].split('=', 1)[1].strip()
            # In v10 mode, keep Plugins.Path=auto when d4r.asi is already in the default OptiScaler\plugins folder,
            # and promote auto Dx12Upscaler/RRUpscaler to d4r without overriding an explicit user choice.
            if v10 and (section, key) == ('Plugins', 'Path') and current_val.lower() == 'auto' and \
                    plugin.name.lower() == 'plugins' and plugin.parent.name.lower() == 'optiscaler':
                continue
            should_update = (always and current_val != value) or \
                            (v10 and section == 'Upscalers' and current_val.lower() == 'auto')
            if should_update:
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


def write_atomic(path: Path, data: bytes):
    tmp = path.with_name(path.name + '.d4r-tmp')
    tmp.write_bytes(data)
    os.replace(tmp, path)


def backup(path: Path):
    if path.is_file():
        stamp = time.strftime('%Y%m%d-%H%M%S')
        shutil.copy2(path, path.with_name(f'{path.name}.d4r-backup.{stamp}'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('plugin_dir')
    parser.add_argument('--game')
    parser.add_argument('--ini')
    args = parser.parse_args()

    plugin_dir = Path(args.plugin_dir).resolve()
    asi = plugin_dir / 'd4r.asi'
    runtime = plugin_dir / 'd4r'
    if not asi.is_file():
        fail(f'd4r.asi not found in {plugin_dir}; run this installer from the folder that holds d4r.asi')
    if not (runtime / 'd4r.ini').is_file():
        fail(f'{runtime}{os.sep}d4r.ini not found; keep the d4r folder next to d4r.asi')
    game, ini = find_game(plugin_dir, args.game, args.ini)
    if not ini.is_file():
        fail(f'{ini} not found. Install OptiScaler first (its OptiScaler.ini must exist)')

    # OptiScaler as d3d12.dll would be replaced by d4r's own d3d12.dll
    pair = [n for n in ('d3d12.dll', 'd4r12core.dll') if (runtime / n).is_file()]
    current = game / 'd3d12.dll'
    if pair and current.is_file() and b'optiscaler' in current.read_bytes().lower() \
            and current.read_bytes() != (runtime / 'd3d12.dll').read_bytes():
        fail('OptiScaler is installed as d3d12.dll. Use another loader name (dxgi.dll or winmm.dll), then run this again')

    raw = ini.read_bytes()
    encoded = merge(raw.decode('utf-8'), plugin_dir, asi).encode('utf-8')

    changed = []
    for name in pair:
        src, dst = runtime / name, game / name
        if not dst.is_file() or dst.read_bytes() != src.read_bytes():
            changed.append((src, dst))
    for src, dst in changed:
        backup(dst)
        tmp = dst.with_name(dst.name + '.d4r-tmp')
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        print(f'installed {dst}')
    if encoded != raw:
        backup(ini)
        write_atomic(ini, encoded)
        print(f'updated {ini}')
    if not changed and encoded == raw:
        print('already set up')
    print(f'game folder: {game}')


if __name__ == '__main__':
    main()
