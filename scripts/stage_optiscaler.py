#!/usr/bin/env python3
"""Stage OptiScaler v10 with its complete upstream dependency layout and licenses.

usage: stage_optiscaler.py [--patched BUILD] [--boot BOOT_DLL] [--stock-ini] SOURCE DESTINATION [SETTINGS...]
With --stock-ini (native Windows), OptiScaler.ini is the release's own file, unchanged, and the settings go to
d4r/optiscaler.settings instead, which install.ps1 writes into it on the user's machine.
With BOOT_DLL (build/d4r_boot.dll), the staged dxgi.dll imports it first and it is staged next to dxgi.dll: d4r's
in-process NVIDIA identity, so games need no Steam launch options (tools/d4r_boot.c)."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

from configure_optiscaler import configure
from patch_optiscaler_tls import patch_bytes as patch_tls
from pe_add_import import add_import

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ('amd_fidelityfx_loader_dx12.dll', 'amd_fidelityfx_upscaler_dx12.dll',
            'amd_fidelityfx_framegeneration_dx12.dll', 'libxell.dll', 'libxess_fg.dll',
            'dlssg_to_fsr3_amd_is_better.dll')


def merged_settings(*settings):
    """packaging/optiscaler.settings and then SETTINGS as one Section.Key=Value list, a later value winning, in the
    order the keys first appear"""
    values = {}
    for path in (ROOT / 'packaging/optiscaler.settings', *settings):
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith('#'):
                key, value = line.split('=', 1)
                values[key] = value
    return values


def stage(source, destination, *settings, patched=None, boot=None, stock_ini=False):
    """SETTINGS: further settings files, applied after packaging/optiscaler.settings (a later value wins).
    PATCHED: a scripts/build_optiscaler_windows.sh output folder; its OptiScaler.dll and OptiScaler.ini replace the
    release's, and the release keeps supplying everything else.
    BOOT: d4r_boot.dll, imported first by the staged dxgi.dll (Linux releases).
    STOCK_INI: ship the release's OptiScaler.ini unchanged and the settings as d4r/optiscaler.settings (install.ps1
    applies them, keeping values the user already chose)."""
    source, destination = Path(source), Path(destination)
    built = Path(patched) if patched else source
    required = ['OptiScaler.dll', 'OptiScaler.ini', 'Licenses/FidelityFX_v2_LICENSE.md',
                'Licenses/XeSS_LICENSE.txt'] + ['OptiScaler/' + name for name in REQUIRED]
    for name in required:
        if not (source / name).is_file():
            raise ValueError(f'OptiScaler v10 release is missing {name}')
    for name in ('OptiScaler.dll', 'OptiScaler.ini'):
        if not (built / name).is_file():
            raise ValueError(f'OptiScaler build is missing {name}')
    if stock_ini:
        config = None
    else:
        with (built / 'OptiScaler.ini').open(encoding='utf-8-sig', newline='') as handle:
            config = configure(handle.read(), '\n'.join(Path(p).read_text() for p in
                                                        (ROOT / 'packaging/optiscaler.settings', *settings)))
    # Keep all of upstream's providers, including nested interop DLLs, together.
    shutil.copytree(source / 'OptiScaler', destination / 'OptiScaler', dirs_exist_ok=True)
    shutil.copy2(built / 'OptiScaler.dll', destination / 'dxgi.dll')
    # Its LdrUnloadDll hook must not touch TLS on threads that have none (Overwatch's loader threads). OptiScaler does
    # this itself since its commit 5237984a (2026-12-15), so only older builds are patched here.
    dxgi = destination / 'dxgi.dll'
    data, status = patch_tls(dxgi.read_bytes())
    dxgi.write_bytes(data)
    if status == 'not found':
        print('note: no old LdrUnloadDll hook to patch (OptiScaler builds since 2026-12-15 need no TLS guard)',
              file=sys.stderr)
    if boot:
        dxgi.write_bytes(add_import(dxgi.read_bytes(), 'd4r_boot.dll', 'd4r_boot')[0])
        shutil.copy2(boot, destination / 'd4r_boot.dll')
    if stock_ini:
        shutil.copy2(source / 'OptiScaler.ini', destination / 'OptiScaler.ini')
        out = destination / 'd4r/optiscaler.settings'
        out.parent.mkdir(parents=True, exist_ok=True)
        # CRLF: read by install.ps1, and by people, on Windows
        out.write_bytes(('# d4r\'s OptiScaler.ini values; install.ps1 sets each key that is missing or auto\r\n' +
                         ''.join(f'{k}={v}\r\n' for k, v in merged_settings(*settings).items())).encode())
    else:
        with (destination / 'OptiScaler.ini').open('w', encoding='utf-8', newline='') as handle:
            handle.write(config)
    licenses = destination / 'd4r/licenses'
    licenses.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / 'Licenses', licenses / 'OptiScaler', dirs_exist_ok=True)
    for original, name in [('FidelityFX_v2_LICENSE.md', 'FidelityFX-LICENSE.txt'),
                           ('XeSS_LICENSE.txt', 'XeSS-LICENSE.txt')]:
        shutil.copy2(source / 'Licenses' / original, licenses / name)
    lock = json.loads((ROOT / 'packaging/optiscaler-release.json').read_text())
    files = [destination / 'dxgi.dll', destination / 'OptiScaler.ini']
    if boot:
        files.append(destination / 'd4r_boot.dll')
    files += sorted(p for p in (destination / 'OptiScaler').rglob('*') if p.is_file())
    hashes = {p.relative_to(destination).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    incoming = {p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()
                and (p.relative_to(source).parts[0] in ('OptiScaler', 'Licenses')
                     or p.name in ('OptiScaler.dll', 'OptiScaler.ini'))}
    pinned = incoming == set(lock['files']) and all((source / name).is_file() and
                 hashlib.sha256((source / name).read_bytes()).hexdigest() == digest
                 for name, digest in lock['files'].items())
    provenance = {'release': lock if pinned else {'version': 'custom v10 input'},
                  'files': hashes}
    if patched:
        # The release's OptiScaler.dll and INI, rebuilt from its source commit with these patches.
        provenance['patched'] = {
            'source_commit': lock['source_commit'],
            'patches': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(built.glob('*.patch'))},
            'replaces': ['OptiScaler.dll'] + ([] if stock_ini else ['OptiScaler.ini'])}
    output = destination / 'd4r/source/optiscaler.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(provenance, indent=2) + '\n')


if __name__ == '__main__':
    try:
        arguments = sys.argv[1:]
        options = {}
        while arguments[:1] in (['--patched'], ['--boot'], ['--stock-ini']):
            if arguments[0] == '--stock-ini':
                options['stock_ini'], arguments = True, arguments[1:]
            else:
                options[arguments[0][2:]], arguments = arguments[1], arguments[2:]
        stage(*arguments, **options)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
