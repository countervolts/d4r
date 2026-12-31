#!/usr/bin/env python3
"""fg_install.py RUNTIME --full DLL --lite DLL --streamline DIR: NVIDIA DLSS Frame Generation for the native Windows
release (install.ps1 runs it after the engine models; the Windows counterpart of install.sh's setup_fg). On an RDNA3
(gfx11) or RDNA4 (gfx12) GPU it
  - translates both DLSS-G DLLs' CUDA kernels for this GPU's generation (d4r\\fg\\dlssg\\tools\\dlssg_setup.py) into
    %LOCALAPPDATA%\\d4r\\nvxrt-gfx11 (RDNA3) or %LOCALAPPDATA%\\d4r\\nvxrt (RDNA4), and converts them to HLSL for the
    host's D3D12 (DXIL) route (d4r\\fg\\dlssg\\translator\\build_hlsl.py), which it then has compiled by the host itself: the
    game compiles only what is missing, in the background, without generated frames until that is done,
  - puts the DLLs in d4r\\fg\\dlssg\\full and lite (both DLSS-G 310.9.16), Streamline's DLLs in OptiScaler's
    streamline folder (its DLSS-G output) and d4r's shim beside them as the host's next core,
  - writes d4r.ini [FrameGeneration] and routes OptiScaler's NGX path through the DLSS-G host, with the OptiScaler
    settings frame generation was set up and run with on RDNA3 (Ghost of Tsushima, 2026-11-03). A game that ships
    Streamline's DLSS-G (sl.dlss_g.dll) drives it itself: there OptiScaler's own frame generation stays off, the game
    sees an RTX 50 GPU, and its own Frame Generation setting is the switch (as d4r-features.py does under Proton).
--frame-pacing driver (RDNA4, a game with its own DLSS-G): AMD's driver times the generated frames instead of the game's
Streamline, through OptiScaler's flip meter output, which gets a copy of the host as its provider "d4r"
(custom\\d4r\\dlssg in OptiScaler's folder; with d4r.asi, already a provider, only OptiScaler.ini differs). normal goes
back; without the option it stays as the last setup left it.
--check only reports whether this GPU can run it (install.ps1 asks before downloading NVIDIA's DLLs).
--plugin --opti-dir DIR --game GAME: for d4r.asi, a plugin of the user's own OptiScaler, whose DLLs are in DIR. d4r.asi
hands OptiScaler the DLSS-G host itself, so there is no NGX route and no next core, and OptiScaler.ini is left to install.ps1
(d4r\\plugin.settings). Streamline files that are already in DIR\\streamline stay, unless d4r's installer put them there.
Exit codes: 0 set up (or supported), 4 set up with --plugin for a game with its own DLSS-G, 5 the same with the frames
timed by AMD's driver, 3 not an RDNA3/RDNA4 GPU (nothing changed), 1 failure (reason printed)."""
import argparse
import configparser
import filecmp
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HOST = 'nvngx.dll_dlssg_host.dll'
# The host as OptiScaler's own provider: DLSS-G only takes callers with nvngx.dll in their path, and OptiScaler's load hook
# leaves only _nvngx.dll alone
PROVIDER, PROVIDER_INI = '_nvngx.dll_dlssg_host.dll', 'dlssg_host.ini'
STREAMLINE = ('sl.interposer.dll', 'sl.common.dll', 'sl.dlss_g.dll', 'sl.reflex.dll', 'sl.pcl.dll', 'nvngx_dlssg.dll')
# OptiScaler.ini values DLSS-G ran with on RDNA3 (OptiScaler generates the frames from its upscaler's inputs through its
# DLSS-G output; Streamline needs Reflex, which OptiScaler's fakenvapi provides, and hardware scheduling, spoofed)
OPTISCALER = [('FrameGen', 'Enabled', 'true'), ('FrameGen', 'FGInput', 'Upscaler'), ('FrameGen', 'FGOutput', 'DLSSG'),
              ('FrameGen', 'FGNvngxReplacement', 'None'), ('Spoofing', 'Dxgi', 'true'),
              ('Spoofing', 'SpoofHAGS', 'true'), ('Spoofing', 'StreamlineSpoofing', 'false'),
              ('fakenvapi', 'UseFakenvapi', 'true'), ('fakenvapi', 'ForceReflex', '2'),
              ('fakenvapi', 'LowLatencyOutput', '4'), ('fakenvapi', 'LatencyFlexMode', 'auto'),
              ('Inputs', 'EnableXeSSInputs', 'auto'), ('Inputs', 'EnableFsr2Inputs', 'auto'),
              ('Inputs', 'EnableFsr3Inputs', 'auto'), ('Inputs', 'EnableFfxInputs', 'auto')]
# The same for a game with its own DLSS-G: the game's calls reach the host through Streamline and OptiScaler's NGX
# pass-through. ForceReflex 0 follows the game's Reflex setting: with auto, OptiScaler v10 ran as "Force Disable", which left
# the game's frame queue unlimited (Phantom Blade Zero, 1440p on an RX 9070 XT, mouse to screen: 122 ms at 2x, 131 ms at
# 4x; 55 / 61 ms with these values at the same frame rate). LatencyFlex by Reflex frame ids (output 2, mode 2): Anti-Lag 2
# is as quick at 2x but stops the game for 200 ms about once a second with more than one generated frame.
OPTISCALER_GAME = [('FrameGen', 'Enabled', 'false'), ('FrameGen', 'FGInput', 'nofg'), ('FrameGen', 'FGOutput', 'nofg'),
                   ('FrameGen', 'FGNvngxReplacement', 'None'), ('Spoofing', 'Dxgi', 'true'),
                   ('Spoofing', 'SpoofHAGS', 'true'), ('Spoofing', 'StreamlineSpoofing', 'auto'),
                   ('fakenvapi', 'UseFakenvapi', 'true'), ('fakenvapi', 'ForceReflex', '0'),
                   ('fakenvapi', 'LowLatencyOutput', '2'), ('fakenvapi', 'LatencyFlexMode', '2'),
                   # such a game has DLSS itself, so its FSR and XeSS settings stay what they say (OptiScaler would run DLSS)
                   ('Inputs', 'EnableXeSSInputs', 'false'), ('Inputs', 'EnableFsr2Inputs', 'false'),
                   ('Inputs', 'EnableFsr3Inputs', 'false'), ('Inputs', 'EnableFfxInputs', 'false')]
# The same with the frames timed by AMD's driver (--frame-pacing driver). Enabled auto follows the game's own switch. Anti-Lag 2
# (output 3): 32 ms from the game to the screen in a test program at 60 real frames per second, against 64 ms with
# LatencyFlex and 46 ms on the route above; the driver shows one generated frame per real one, so its 200 ms stops do not
# come up. RX 9070 XT, 1440p.
DRIVER_PACING = {'Enabled': 'auto', 'FGInput': 'dlssg', 'FGOutput': 'flipmeter', 'FGNvngxReplacement': 'd4r',
                 'LowLatencyOutput': '3'}
OPTISCALER_DRIVER = [(section, key, DRIVER_PACING.get(key, value)) for section, key, value in OPTISCALER_GAME]
# The adapter those games see, only where the user has not chosen one: OptiScaler's default, an RTX 4090, makes games
# offer 2x only (Phantom Blade Zero, #71); DLSS-G itself gets Blackwell from the host in any case.
SPOOFED_GPU = [('SpoofedDeviceId', '0x2C05'), ('SpoofedGPUName', 'NVIDIA GeForce RTX 5070 Ti')]
BINARY_FOLDERS = {'win64', 'wingdk', 'x64', 'bin', 'binaries', 'bin64', 'retail'}
D4R_INI_SECTION = """[FrameGeneration]
; NVIDIA DLSS Frame Generation (2x-6x) on RDNA3 and RDNA4 through d4r\\fg\\dlssg (install.cmd sets it up). dlssg: on.
; off: no DLSS-G (the game sees no frame generation). Takes effect at the next launch. Env: D4R_FG_BACKEND
Backend = dlssg
; true: bit-exact kernels. false: texture-unit filtering and fp32 accumulation, less GPU time.
Exact = false
; full: DLSS-G's full model (DLSS-G 310.9.16, d4r\\fg\\dlssg\\full). lite: NVIDIA's FG Lite, much faster and a little
; softer (DLSS-G 310.9.16, d4r\\fg\\dlssg\\lite). auto: Lite on RDNA3, full on RDNA4. Env: D4R_FG_MODEL
Model = auto
; Folder of the translated kernels for this GPU (install.cmd writes it). auto: %LOCALAPPDATA%\\d4r\\nvxrt-gfx11 on
; RDNA3, %LOCALAPPDATA%\\d4r\\nvxrt on RDNA4
KernelCache = auto
; Generated frames per real frame offered to the game (Streamline / OptiScaler cap their frame count with it). auto:
; what DLSS-G reports, kept at its highest for the session; 1-5 forces it (3 = up to 4x). Env: D4R_FG_MULTI_FRAME_MAX
MultiFrameCountMax = auto
; Full model, Exact = false: d4r works out how much of the scene the game's HUD covers and gives that to DLSS-G, which then
; smears the HUD and the picture around it less. Needs a game that hands over its picture without the HUD.
; false: DLSS-G gets the game's two pictures only. Env: D4R_FG_KEEP_HUD
KeepHud = true
"""

# HIP's devices through AMD's driver runtime (as packaging/build_engine_models.py lists them): "bytes target" each
HIP_DEVICES = r'''
import ctypes
hip = ctypes.WinDLL("amdhip64_7.dll")
if hip.hipInit(0) == 0:
    count = ctypes.c_int(0); hip.hipGetDeviceCount(ctypes.byref(count))
    for i in range(count.value):
        size = ctypes.c_size_t(0); hip.hipDeviceTotalMem(ctypes.byref(size), i)
        props = ctypes.create_string_buffer(1472 + 512)
        arch = "-"
        if hip.hipGetDevicePropertiesR0600(props, i) == 0:
            arch = props.raw[1160:1160 + 256].split(b"\0")[0].split(b":")[0].decode(errors="replace") or "-"
        print(size.value, arch)
'''


# the DLSS-G host compiles every kernel games launch into the cache (D4R_DLSSG_CompileKernels, dlssg_host.cpp); it asks NVAPI
COMPILE_KERNELS = r"""
import ctypes, sys
ctypes.WinDLL("kernel32").SetErrorMode(0x8003)   # no message boxes
nvapi = ctypes.WinDLL(sys.argv[1])
sys.exit(ctypes.WinDLL(sys.argv[2]).D4R_DLSSG_CompileKernels())
"""


def compile_kernels(runtime, models):
    """in a process of its own per model DLL; the kernels a failure leaves out are compiled in the game"""
    host = runtime / 'fg' / 'dlssg' / HOST
    for model in models:
        # (D4R_DLSSG_PLUGIN: without a next core)
        env = dict(os.environ, D4R_FG_BACKEND='dlssg', D4R_FG_MODEL=model, D4R_DLSSG_PLUGIN='1')
        try:
            result = subprocess.run([sys.executable, '-c', COMPILE_KERNELS, str(runtime / 'nvapi' / 'nvapi64.dll'), str(host)],
                                    env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
            reason = f'exit code {result.returncode}' if result.returncode else ''
        except (OSError, subprocess.TimeoutExpired) as error:
            reason = str(error)
        if reason:
            print(f'DLSS Frame Generation: its kernels were not all compiled ({reason}); the game compiles the rest in the '
                  'background, and generated frames start when that is done')
            return False
    return True


def gpu_target():
    """D4R_GPU_ARCH, else the target of the AMD GPU with the most memory (a Radeon card beside integrated graphics)"""
    if os.environ.get('D4R_GPU_ARCH'):
        return os.environ['D4R_GPU_ARCH']
    try:
        out = subprocess.run([sys.executable, '-c', HIP_DEVICES], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ''
    devices = [l.split() for l in out.splitlines() if len(l.split()) == 2 and l.split()[0].isdigit()]
    return max(devices, key=lambda d: int(d[0]))[1] if devices else ''


def update_ini(text, settings):
    """packaging/d4r-features.py's update(): keep comments, unknown settings and line endings"""
    configparser.ConfigParser(interpolation=None).read_string(text.lstrip('﻿'))   # rejects malformed INIs
    lines = text.splitlines(keepends=True)
    newline = '\r\n' if '\r\n' in text else '\n'
    for section, key, value in settings:
        starts = [i for i, line in enumerate(lines) if line.strip().casefold() == f'[{section}]'.casefold()]
        if len(starts) > 1:
            raise ValueError(f'duplicate [{section}]')
        if not starts:
            if lines and not lines[-1].endswith('\n'):
                lines[-1] += newline
            lines.extend([f'[{section}]{newline}', f'{key}={value}{newline}'])
            continue
        start = starts[0]
        end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith('[')), len(lines))
        matches = [i for i in range(start + 1, end) if re.match(rf'\s*{re.escape(key)}\s*=', lines[i], re.IGNORECASE)]
        if len(matches) > 1:
            raise ValueError(f'duplicate [{section}] {key}')
        if matches:
            ending = '\r\n' if lines[matches[0]].endswith('\r\n') else '\n' if lines[matches[0]].endswith('\n') else ''
            lines[matches[0]] = f'{key}={value}{ending}'
        else:
            if end and not lines[end - 1].endswith('\n'):
                lines[end - 1] += newline
            lines.insert(end, f'{key}={value}{newline}')
    return ''.join(lines)


def install_roots(game):
    """the folders that can hold the game's plugins: the executable's, then up to the install root (Steam's
    steamapps\\common\\NAME; elsewhere above the binary folders only, and never a whole drive)"""
    roots = [game]
    steam = next((p for p in (game, *game.parents) if p.parent.name.lower() == 'common'), None)
    if steam:
        return roots if steam == game else [game, steam]
    folder, unreal = game, False
    while folder.name.lower() in BINARY_FOLDERS and folder.parent != folder:
        unreal = folder.name.lower() == 'binaries'
        folder = folder.parent
    if unreal:   # ROOT\\PROJECT\\Binaries\\Win64, with the engine's plugins in ROOT\\Engine
        folder = folder.parent
    if folder != game and folder.parent != folder:
        roots.append(folder)
    return roots


def game_streamline(game, opti_dir):
    """the game's own sl.dlss_g.dll (it drives DLSS-G itself), or None; OPTI_DIR\\streamline holds OptiScaler's"""
    theirs = opti_dir.resolve() / 'streamline'
    for root in install_roots(game):
        for path in root.rglob('sl.dlss_g.dll'):
            if not {'d4r', 'optiscaler'} & {part.lower() for part in path.relative_to(root).parts} and \
                    path.parent.resolve() != theirs:
                return path
    return None


def write_text(path, text):
    staged = path.with_name(path.name + '.fg-install')
    staged.write_bytes(text.encode('utf-8'))
    os.replace(staged, path)


def place(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and filecmp.cmp(source, destination, shallow=False):
        return
    staged = destination.with_name(destination.name + '.fg-install')
    shutil.copy2(source, staged)
    os.replace(staged, destination)


def place_streamline(runtime, source, destination):
    """plugin: only a missing file, or one that d4r's installer added (d4r\\installed-files.sha256), never the user's"""
    if destination.is_file() and not filecmp.cmp(source, destination, shallow=False):
        log = runtime / 'installed-files.sha256'
        added = log.read_text(encoding='utf-8').lower().split() if log.is_file() else []
        if hashlib.sha256(destination.read_bytes()).hexdigest() not in added:
            print(f'DLSS Frame Generation: kept your own {destination}')
            return
    place(source, destination)


def provider_folder(opti_dir):
    return opti_dir / 'custom' / 'd4r' / 'dlssg'


def driver_paced(opti_dir):
    """whether the last setup chose --frame-pacing driver"""
    ini = provider_folder(opti_dir) / PROVIDER_INI
    return ini.is_file() and re.search(rb'(?mi)^\s*FramePacing\s*=\s*driver\s*$', ini.read_bytes()) is not None


def place_provider(host, opti_dir):
    """the host for OptiScaler's flip meter output; without a next core, since the shim serves DLSS SR and RR itself"""
    folder = provider_folder(opti_dir)
    place(host, folder / PROVIDER)
    ini = folder / PROVIDER_INI
    text = ini.read_bytes().decode('utf-8-sig') if ini.is_file() else ''
    write_text(ini, update_ini(text, [('Host', 'Next', 'none'), ('Installer', 'FramePacing', 'driver')]))


def remove_provider(opti_dir):
    """only what this setup put there, and what the host wrote beside it"""
    if not driver_paced(opti_dir):
        return
    folder = provider_folder(opti_dir)
    for name in (PROVIDER, 'dlssg_host.log', 'nvxrt.log', PROVIDER_INI):
        (folder / name).unlink(missing_ok=True)
    for empty in (folder, folder.parent, folder.parent.parent):
        if any(empty.iterdir()):
            break
        empty.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runtime', type=Path, help='the game\'s d4r folder')
    parser.add_argument('--check', action='store_true', help='only check the GPU (exit 0 supported, 3 not)')
    parser.add_argument('--full', type=Path, help='nvngx_dlssg.dll for the full model (install.ps1: DLSS-G 310.9.16)')
    parser.add_argument('--lite', type=Path, help='nvngx_dlssg.dll for FG Lite (DLSS-G 310.9.16 or newer)')
    parser.add_argument('--streamline', type=Path, help='folder with Streamline 2.14.16\'s DLLs')
    parser.add_argument('--frame-pacing', choices=('normal', 'driver'),
                        help='who times the generated frames: the game (normal) or AMD\'s driver (RDNA4, a game with its own '
                             'DLSS-G); default: as the last setup left it')
    parser.add_argument('--plugin', action='store_true', help='d4r is a plugin of the user\'s OptiScaler (d4r.asi)')
    parser.add_argument('--opti-dir', type=Path, help='--plugin: OptiScaler\'s folder of DLLs ([Libraries] OptiDllPath)')
    parser.add_argument('--game', type=Path, help='--plugin: the folder of the game\'s .exe')
    a = parser.parse_args()
    if not a.check and not (a.full and a.lite and a.streamline):
        parser.error('--full, --lite and --streamline are required')
    if a.plugin and not a.check and not (a.opti_dir and a.game):
        parser.error('--plugin needs --opti-dir and --game')
    runtime = a.runtime.resolve()
    game = a.game.resolve() if a.plugin and a.game else runtime.parent
    fg = runtime / 'fg' / 'dlssg'
    target = gpu_target()
    arch = 'gfx12' if target.startswith('gfx12') else 'gfx11' if target.startswith('gfx11') else None
    if arch is None:
        print(f'DLSS Frame Generation: not set up (it runs on RDNA3 and RDNA4 GPUs; this GPU is {target or "unknown"}).')
        return 3
    if a.check:
        print(f'DLSS Frame Generation: this GPU ({target}) can run it.')
        return 0
    for f in (fg / HOST, fg / 'nvxrt-scan.exe', fg / 'tools' / 'dlssg_setup.py', fg / 'bin' / 'spirv-val.exe',
              runtime / 'tools' / 'models' / 'bin' / 'glslangValidator.exe', runtime / 'nvngx.dll',
              *(() if a.plugin else (game / 'OptiScaler.ini',))):
        if not f.is_file():
            raise SystemExit(f'DLSS Frame Generation: missing {f} (extract the complete release ZIP)')
    local = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local'))
    cache = local / 'd4r' / ('nvxrt' if arch == 'gfx12' else 'nvxrt-gfx11')
    # the kernels, translated for this GPU's generation (a minute or two the first time, then a no-op)
    env = dict(os.environ)
    env['PATH'] = os.pathsep.join([str(fg / 'bin'), str(runtime / 'tools' / 'models' / 'bin'), env.get('PATH', '')])
    print(f'DLSS Frame Generation: translating its kernels for this GPU ({target}, {"RDNA4" if arch == "gfx12" else "RDNA3"}); '
          'a minute or two the first time...', flush=True)
    result = subprocess.run([sys.executable, str(fg / 'tools' / 'dlssg_setup.py'), '--arch', arch, '--cache', str(cache),
                             '--scan', str(fg / 'nvxrt-scan.exe'), str(a.full), str(a.lite)], env=env)
    if result.returncode:
        raise SystemExit('DLSS Frame Generation: not set up (the kernel translation failed, reason above)')
    # the D3D12 route's sources (the host's default route); without them every kernel runs on the Vulkan route
    build_hlsl = fg / 'translator' / 'build_hlsl.py'
    if build_hlsl.is_file():
        hl = subprocess.run([sys.executable, str(build_hlsl), str(cache)], env=env)
        if hl.returncode:
            print('DLSS Frame Generation: the kernels\' D3D12 sources were not written (reason above); '
                  'they run on the Vulkan route')
    # the DLLs: both models in d4r\fg\dlssg, Streamline for OptiScaler's DLSS-G output, d4r's shim as the next core
    place(a.full, fg / 'full' / 'nvngx_dlssg.dll')
    place(a.lite, fg / 'lite' / 'nvngx_dlssg.dll')
    if a.plugin:
        opti_dir = a.opti_dir
        for name in STREAMLINE:
            place_streamline(runtime, a.lite if name == 'nvngx_dlssg.dll' else a.streamline / name,
                             opti_dir / 'streamline' / name)
    else:
        ini = game / 'OptiScaler.ini'
        if ini.is_symlink():
            raise SystemExit('DLSS Frame Generation: OptiScaler.ini must be a regular file, not a symlink')
        text = ini.read_bytes().decode('utf-8-sig')
        parsed = configparser.ConfigParser(interpolation=None)
        parsed.read_string(text)
        opti = parsed.get('Libraries', 'OptiDllPath', fallback='auto')
        opti_dir = game / ('OptiScaler' if opti.lower() == 'auto' else opti.replace('\\', '/'))
        for name in STREAMLINE:
            place(a.lite if name == 'nvngx_dlssg.dll' else a.streamline / name, opti_dir / 'streamline' / name)
        place(runtime / 'nvngx.dll', runtime / 'd4r_dlssg_next.dll')
    # d4r.ini [FrameGeneration]: on, with the cache it was translated into
    d4r_ini = runtime / 'd4r.ini'
    d4r_text = d4r_ini.read_bytes().decode('utf-8-sig')
    if not re.search(r'(?mi)^\[FrameGeneration\]', d4r_text):
        newline = '\r\n' if '\r\n' in d4r_text else '\n'
        d4r_text = d4r_text.rstrip('\r\n') + newline * 2 + D4R_INI_SECTION.replace('\n', newline)
    write_text(d4r_ini, update_ini(d4r_text, [('FrameGeneration', 'Backend', 'dlssg'), ('FrameGeneration', 'KernelCache', str(cache))]))
    if build_hlsl.is_file():
        print('DLSS Frame Generation: compiling its kernels...', flush=True)
        compile_kernels(runtime, ['full'] if filecmp.cmp(a.full, a.lite, shallow=False) else ['full', 'lite'])
    own = game_streamline(game, opti_dir)
    driver = a.frame_pacing == 'driver' or not a.frame_pacing and not a.plugin and driver_paced(opti_dir)
    if driver and (arch != 'gfx12' or not own):
        driver = False
        print('DLSS Frame Generation: normal frame pacing; AMD\'s driver can time the frames on RDNA4 only, and only in a game '
              'with its own DLSS Frame Generation.')
    if not a.plugin:
        # OptiScaler: NGX through the DLSS-G host, and its DLSS-G output on. The path is absolute: OptiScaler builds
        # without patches/optiscaler/0006 test a relative NvngxPath against the process's working directory, which is
        # not the executable's folder for every game (Phantom Blade Zero runs PBZ.exe from ...\PBZ\platform\steam with
        # the working directory ...\PBZ, issue #71), and DLSS then silently falls back to FSR.
        route = fg / HOST
        settings = list(OPTISCALER)
        if own:
            settings = OPTISCALER_GAME + [('Spoofing', key, value) for key, value in SPOOFED_GPU
                                          if parsed.get('Spoofing', key, fallback='auto').strip().lower() in ('', 'auto')]
        if driver:
            # OptiScaler loads the host itself, so NGX goes to d4r's shim
            place_provider(route, opti_dir)
            route = runtime / 'nvngx.dll'
            settings = OPTISCALER_DRIVER + settings[len(OPTISCALER_GAME):]
        write_text(ini, update_ini(text, settings + [('Libraries', 'NvngxPath', str(route))]))
        if not driver:
            remove_provider(opti_dir)
    print(f'DLSS Frame Generation: ready ({"full model" if arch == "gfx12" else "Lite"} by default; kernels in {cache}).')
    if own:
        print(f'  This game has its own DLSS Frame Generation ({own}): select DLSS and turn it on in the game\'s settings.')
    else:
        print('  Select DLSS in the game, then turn frame generation on in OptiScaler\'s menu (Insert).')
    if driver:
        print('  AMD\'s driver times the frames, one generated per real one (new; install.cmd -FramePacing normal goes back). '
              'Play in full screen or borderless full screen, with V-Sync off and no overlay over the game: elsewhere only the '
              'game\'s own frames are shown.')
    print('  d4r\\d4r.ini [FrameGeneration]: Model = auto / full / lite, Backend = off turns it off.')
    if arch == 'gfx12':
        print('  RDNA4 frame generation on Windows is new and untested: please report how it runs.')
    return (5 if driver else 4) if a.plugin and own else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(f'DLSS Frame Generation: not set up ({error})')
        sys.exit(1)
