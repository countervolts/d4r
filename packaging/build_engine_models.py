#!/usr/bin/env python3
"""Builds the native engine's models on native Windows, from the NVIDIA DLLs in the d4r folder.
The Windows counterpart of build-engine-models.sh (which renders its test frames under GE-Proton): the same model
compilers and checks (model_tools.py), with the test frames rendered natively, and every model gets its D3D12
shaders (the bundled dxc), which the native Windows engine runs. Shipped as d4r\\tools\\build-engine-models.py;
install.ps1 runs it.

usage: python build-engine-models.py [--models rr-d,rr-e,rr-f,k,k-ldr,...] [D4R_FOLDER]

Super Resolution: NVIDIA's DLSS keeps the weights packed in nvngx_dlss.dll; they are read where NGX unpacks them. The
bundled Vulkan test app renders one frame per model through this d4r folder's nvngx.dll, which runs NGX's CUDA backend
on ZLUDA (zluda\\), and the bridge (nvcuda.dll) saves what NGX uploads. The d4r folder's kernels run DLSS's
networks on RDNA3 and RDNA4, so a test frame takes seconds even with ZLUDA's cache empty (17 s for K on an RX 9070
XT). On RDNA2 ZLUDA would compile K's, L's and M's network layers with emulated matrix products (minutes each), so
their test frames run them as empty kernels (stub_network): only their launches are read.
Ray Reconstruction (rr-d, rr-e, rr-f): everything comes from nvngx_dlssd.dll 310.9.1 itself, as on Linux (about half
a minute each; no test frame, no ZLUDA).
Everything written is derived from NVIDIA's DLLs: it stays in this folder and must not be redistributed.
"""
import argparse
import hashlib
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

DLSS_SHA256 = 'be6e434a94ca32499515eb62ca0e6c274526055d568d0426e4c652dcdfb6ee6e'   # nvngx_dlss.dll 310.7.0
DLSSD_SHA256 = '4bc7ea5fcb2f32cf86bc2cb072e8d2860914a0be511cbdcb2fc206c1d9d83b80'  # nvngx_dlssd.dll 310.9.1
# model -> (preset, create flags, the dump the model is compiled from)
FRAMES = {'k': (11, 0x4b), 'e': (5, 0xa), 'f': (6, 0xa), 'l': (12, 0x4b), 'm': (13, 0x4b)}
RR_MODELS = ('rr-d', 'rr-e', 'rr-f')
# RDNA3's Ray Reconstruction packages (no FP8 matrices: build_native_model.py, or compile_rr2.py for F, with
# D4R_RR_GFX11=1, then compile_rr_dxil.py's gfx11 build). On an RDNA3 GPU they are built with rr-d / rr-e / rr-f: the
# Vulkan route and the D3D12 engine load them there instead of the FP8 packages (docs/rr-d3d12-rdna3.md).
RR_GFX11_MODELS = ('rr-d-gfx11', 'rr-e-gfx11', 'rr-f-gfx11', 'rr-f-gfx11-fast')
# [RayReconstruction] Speed = fast: F's RDNA3 model in this GPU's own arithmetic (compile_rr2.py D4R_RR_ULTRA=1, not
# bit-exact), built after rr-f-gfx11 on an RDNA3 GPU
RR_FAST_MODELS = ('rr-f-gfx11-fast',)
# the fast model's stages whose D3D12 kernels come from rr-f-gfx11 (Builder.exact_decoders)
EXACT_DECODERS = ('dec4_0', 'dec3_0', 'dec2_0', 'dec1_0', 'dec0_0')
# the RDNA3 models that get their network as HIP code objects too (Builder.hip_network)
RR_HIP_MODELS = ('rr-f-gfx11', 'rr-f-gfx11-fast')
MODELS = RR_MODELS + RR_GFX11_MODELS + ('k', 'k-ldr', 'e', 'f', 'l', 'l-ldr', 'm', 'm-ldr')
# what the native D3D12 engine runs (E and F, DLSS 3's CNN, run on the Vulkan engine only)
DEFAULT_MODELS = RR_MODELS + ('k', 'k-ldr', 'm', 'm-ldr', 'l', 'l-ldr')
# RDNA2 (gfx103x): none. Every native D3D12 shader uses WMMA (RDNA 3 and later), so the shim keeps the engine off on
# older GPUs and takes the CUDA (ZLUDA) route (D4R_ENGINE_GPU_CHECK); building models there took the longest part of
# an RDNA2 install (ZLUDA test frames) for nothing.
RDNA2_MODELS = ()


def gpu_models(arch):
    """the models the native D3D12 engine can run on GPU target ARCH (every model when ARCH is unknown); RDNA3 also
    its own RR packages, so install.ps1 caches and validates them with the rest"""
    if arch.startswith('gfx110'):
        return RR_MODELS + RR_GFX11_MODELS + DEFAULT_MODELS[len(RR_MODELS):]
    return RDNA2_MODELS if arch.startswith('gfx103') else DEFAULT_MODELS


def minutes(seconds):
    return f'{int(seconds // 60)}m {int(seconds % 60):02d}s' if seconds >= 60 else f'{seconds:.0f}s'


def fail(message):
    print(f'build-engine-models: {message}', file=sys.stderr)
    sys.exit(1)


def sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


# the targets whose K layers the model gets as its HIP network: RDNA3 (vkhip), RDNA4 (d3dhip and vkhip), RDNA2
# (unofficially, on AMD's driver only)
HIP_K_ARCHS = ('gfx110', 'gfx120', 'gfx103')


def vkhip_kernels(runtime, arch=''):
    """The release's native K layers for the model's HIP network (RDNA3 and RDNA4; RDNA2 unofficially, on AMD's driver
    only): kernels/<ARCH>, the target hip_device_only() read from HIP (D4R_GPU_ARCH overrides it there), or, when that
    is unknown, the one gfx110x / gfx120x / gfx103x folder the release holds. A release ships every gfx110x folder, so
    without ARCH this found none and K was packaged without its HIP layers (7800 XT / 7900 XT: "k has no HIP layers
    (hipnet.bin)"); RDNA4 was left out altogether, which sent its Vulkan games' K to the slow Vulkan network. None when
    no folder fits."""
    arch = arch or os.environ.get('D4R_GPU_ARCH', '')
    candidates = [runtime / 'kernels' / arch] if arch else \
        sorted((runtime / 'kernels').glob('gfx110[0-3]')) + sorted((runtime / 'kernels').glob('gfx120[01]')) + \
        sorted((runtime / 'kernels').glob('gfx103[0-6]'))
    candidates = [c for c in candidates if c.name.startswith(HIP_K_ARCHS) and
                  (c / 'dltss_pwin_enc0_layer.hsaco').is_file()]
    return candidates[0] if len(candidates) == 1 else None


# Lists HIP's devices in a process of its own (a HIP runtime fault there cannot take the builder down): "index bytes
# target name" per line, through AMD's driver runtime. The target is hipDeviceProp_tR0600's gcnArchName (offset 1160,
# as tools/wine_nvcuda_bridge.c reads it), "-" when unreadable.
HIP_DEVICES = r'''
import ctypes
hip = ctypes.WinDLL("amdhip64_7.dll")
if hip.hipInit(0) == 0:
    count = ctypes.c_int(0); hip.hipGetDeviceCount(ctypes.byref(count))
    for i in range(count.value):
        size = ctypes.c_size_t(0); name = ctypes.create_string_buffer(256)
        hip.hipDeviceTotalMem(ctypes.byref(size), i); hip.hipDeviceGetName(name, 256, i)
        props = ctypes.create_string_buffer(1472 + 512)
        arch = "-"
        if hip.hipGetDevicePropertiesR0600(props, i) == 0:
            arch = props.raw[1160:1160 + 256].split(b"\0")[0].split(b":")[0].decode(errors="replace") or "-"
        print(i, size.value, arch, name.value.decode(errors="replace"))
'''


def hip_device_only(quiet=False):
    """With more than one AMD GPU (a Ryzen CPU's integrated graphics beside a Radeon card), AMD's Windows HIP runtime
    has crashed in its own worker thread on the frames' first allocations (RX 7900 XTX with an iGPU: 0xC0000005 in
    amdhip64_7.dll at cuMemAlloc). The test frames then see only the card with the most memory - the dedicated one, as
    integrated graphics have a share of system memory - through HIP_VISIBLE_DEVICES. A value the user set is kept.
    Returns the GPU target of the device the test frames use ("gfx1031"), '' when unknown. D4R_GPU_ARCH overrides
    the target (not the device selection)."""
    if os.environ.get('D4R_GPU_ARCH') and quiet:
        return os.environ['D4R_GPU_ARCH']
    try:
        listed = subprocess.run([sys.executable, '-c', HIP_DEVICES], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return ''
    devices = []
    for line in listed.splitlines():
        index, size, arch, *name = line.split(' ', 3)
        devices.append((int(size), int(index), arch if arch != '-' else '', name[0] if name else ''))
    if not devices:
        return ''
    size, index, arch, name = max(devices)
    # with HIP_VISIBLE_DEVICES set, the listing only has the devices it names
    if len(devices) > 1 and not os.environ.get('HIP_VISIBLE_DEVICES'):
        os.environ['HIP_VISIBLE_DEVICES'] = str(index)
        if not quiet:
            print(f'{len(devices)} AMD GPUs: the test frames use HIP device {index} ({name}, {size >> 20} MiB) only')
    return os.environ.get('D4R_GPU_ARCH') or arch


def stub_network(arch):
    """The K, L and M test frames only provide their network layers' launches (arguments and weight uploads): on RDNA2
    those layers run as empty kernels (model_tools.py stub-ptx), so ZLUDA does not compile them with emulated matrix
    products for minutes each. D4R_ENGINE_STUB_NETWORK=0 / 1 forces either, as in build-engine-models.sh."""
    forced = os.environ.get('D4R_ENGINE_STUB_NETWORK', 'auto')
    if forced in ('0', '1'):
        return forced == '1'
    return arch.startswith('gfx103')


class Builder:
    def __init__(self, runtime, kit, work, timeout):
        self.runtime, self.kit, self.work, self.timeout = runtime, kit, work, timeout
        self.tools = kit / 'model_tools.py'
        self.dll = runtime / 'nvngx_dlss.dll'
        self.total, self.done = 0, 0   # models to build and built, for the progress line
        self.stubs = None              # the empty network modules (stub_network), when the frames use them
        self.timings = []              # (seconds, log) per step, for the summary and WORK/timings.txt

    def status(self, log):
        """the progress line for the step that writes LOG: a bar of the models built and the step in words"""
        step = Path(log).with_suffix('').as_posix()
        model, _, part = step.partition('/')
        for suffix, words in (('-d3d12', 'D3D12 shaders'), ('-hip', 'HIP network'), ('-manifest', 'checking'), ('-extract', 'reading weights'),
                              ('-lut', 'tables')):
            if step.endswith(suffix):
                model, part = step.removesuffix(suffix), words
                break
        else:
            if part.startswith('run'):
                part = 'test frame' + (' (again)' if part != 'run' else '')
            elif step.startswith('ptx'):
                model, part = 'DLSS', 'extracting kernels'
            elif step == 'stubs':
                model, part = 'DLSS', 'emptying the network kernels'
            else:
                part = 'compiling'
        filled = 24 * self.done // max(self.total, 1)
        return f'  [{"#" * filled}{"-" * (24 - filled)}] {self.done}/{self.total}  {model}: {part}'

    def python(self, log, *args):
        """python ARGS... bounded by the timeout, its output in WORK/LOG (shown when it fails)"""
        self.run(log, sys.executable, *map(str, args))

    def run(self, log, *command, env=None, cwd=None, check=True):
        """COMMAND bounded by the timeout, its output in WORK/LOG; False when it failed and not CHECK"""
        started = time.monotonic()
        result = subprocess.run([sys.executable, str(self.tools), 'run', '--log', str(self.work / log),
                                 '--timeout', str(self.timeout), '--status', self.status(log),
                                 '--', *map(str, command)], env=env, cwd=cwd)
        self.timings.append((time.monotonic() - started, log))
        self.write_timings()
        if result.returncode and check:
            fail(f'failed: {log} (see {self.work / log})')
        return not result.returncode

    def write_timings(self):
        """WORK/timings.txt: every step so far, in order (kept with the logs, also when a step fails)"""
        lines = [f'{seconds:8.1f} s  {log}' for seconds, log in self.timings]
        lines.append(f'{sum(s for s, _ in self.timings):8.1f} s  total')
        (self.work / 'timings.txt').write_text('\n'.join(lines) + '\n')

    def summary(self):
        """one line: the total and the slowest steps"""
        total = sum(s for s, _ in self.timings)
        slowest = ', '.join(f'{log.removesuffix(".log")} {minutes(s)}' for s, log in sorted(self.timings, reverse=True)[:3])
        return f'{minutes(total)} (slowest: {slowest})' if slowest else minutes(total)

    def place(self, name, source, ignore=()):
        """replace RUNTIME/engine/NAME with the built model (renames: safe while a game runs)"""
        engine = self.runtime / 'engine'
        staged = self.work / 'place' / name
        shutil.rmtree(staged, ignore_errors=True)
        shutil.copytree(source, staged, ignore=shutil.ignore_patterns(*ignore))
        self.python(f'{name}-manifest.log', self.tools, 'manifest', staged)
        target, new, old = engine / name, engine / f'{name}.new', engine / f'{name}.old'
        engine.mkdir(exist_ok=True)
        for stale in (new, old):
            shutil.rmtree(stale, ignore_errors=True)
        shutil.move(staged, new)
        if target.exists():
            target.rename(old)
        new.rename(target)
        shutil.rmtree(old, ignore_errors=True)
        self.done += 1
        print(f'  engine\\{name} ({sum(1 for _ in target.iterdir())} files)')

    def frame(self, name):
        """one test frame of model NAME through this d4r folder; its uploads in WORK/NAME/replay"""
        preset, flags = FRAMES[name]
        w = self.work / name
        env = dict(os.environ)
        env.update({
            # the d4r folder's own files (the shim reads d4r.ini only for a game; these are its developer settings)
            'D4R_NVCUDA_BRIDGE': str(self.runtime / 'nvcuda.dll'),
            'D4R_NGX_CORE': str(self.runtime / 'ngx' / '_nvngx.dll'),
            'D4R_NGX_FEATURE_DIR': str(self.runtime),
            'D4R_NVAPI': str(self.runtime / 'nvapi' / 'nvapi64.dll'),
            'D4R_ZLUDA_LIBCUDA': str(self.runtime / 'zluda' / 'nvcuda.dll'),
            # NGX's CUDA backend, not the engine; CPU input polling, which the replay dump's synchronization needs
            'D4R_ENGINE': '0', 'D4R_SHIM_GPU_INPUT_WAIT': '0',
            'D4R_DLSS_PRESET': str(preset), 'D4R_HARNESS_CREATE_FLAGS': hex(flags),
            'D4R_SHIM_LOG': str(w / 'shim.log'), 'D4R_CUDA_TRACE': str(w / 'cuda.log'), 'D4R_CUDA_VERBOSE': '1',
            'D4R_CUDA_CAPTURE': '0',
            'D4R_CUDA_REPLAY_DUMP_DIR': str(w / 'replay'), 'D4R_CUDA_REPLAY_DUMP_LIMIT': '60',
        })
        # two frames: NGX's first (reset) frame comes out black in the Vulkan test app, so the second is the one
        # checked; the model tools read the first frame's launches
        env['D4R_HARNESS_ALLOW_BLACK'] = '1'
        # K, L and M with empty network kernels (stub_network): their frame's pixels are not checked
        stubbed = self.stubs is not None and name in ('k', 'l', 'm')
        if stubbed:
            env['D4R_CUDA_REPLACE_DIR'] = str(self.stubs)
        app = self.work / 'app'
        # AMD's Windows driver now and then loses the device in one of DLSS's kernels under ZLUDA (seen with L);
        # the next run gets through
        for attempt in (1, 2):
            shutil.rmtree(w / 'replay', ignore_errors=True)
            (w / 'replay').mkdir(parents=True)
            if self.run(f'{name}/run{"" if attempt == 1 else attempt}.log', app / 'vulkan_dlss_harness.exe',
                        self.runtime / 'nvngx.dll', w / 'out.raw', 2, env=env, cwd=app, check=attempt == 2):
                break
            print(f'  the test frame of {name} failed (log {w / "run.log"}); rendering it again...')
        result = subprocess.run([sys.executable, str(self.tools), 'capture', str(w), name,
                                 *(['--stubbed'] if stubbed else [])])
        if result.returncode:
            log = w / 'shim.log'
            if log.is_file():
                print('\n'.join(log.read_text(errors='replace').splitlines()[-15:]), file=sys.stderr)
            fail(f'model {name}: incomplete or invalid test frame (diagnostics in {w})')

    def rr(self, name):
        """Ray Reconstruction model NAME from nvngx_dlssd.dll alone, with its D3D12 shaders"""
        dll, engine, out = self.runtime / 'nvngx_dlssd.dll', self.kit / 'engine', self.work / name
        gfx11 = name in RR_GFX11_MODELS
        # a D4R_RR_* / D4R_RR2_* / D4R_PTX2RR_* variable left in the user's environment must not change the model
        # (build-engine-models.sh clears them the same way)
        previous = {k: v for k, v in os.environ.items() if k.startswith(('D4R_RR_', 'D4R_RR2_', 'D4R_PTX2RR_'))}
        for variable in previous: del os.environ[variable]
        os.environ['D4R_RR_GFX11'] = '1' if gfx11 else '0'
        os.environ['D4R_RR_ULTRA'] = '1' if name in RR_FAST_MODELS else '0'
        try:
            if name.startswith('rr-f'):
                if not (self.work / 'ptx-rr').is_dir():
                    self.python('ptx-rr.log', self.kit / 'kernels' / 'tools' / 'extract_dlss_ptx.py', dll, self.work / 'ptx-rr')
                self.python(f'{name}.log', engine / 'compile_rr2.py', '--dll', dll, out, '--ptx-dir', self.work / 'ptx-rr')
            else:
                self.python(f'{name}.log', engine / 'rr' / 'build_native_model.py', '--dll', dll,
                            name.removesuffix('-gfx11')[-1].upper(), out)
        finally:
            for variable in ('D4R_RR_GFX11', 'D4R_RR_ULTRA'): os.environ.pop(variable, None)
            os.environ.update(previous)
        self.python(f'{name}-d3d12.log', engine / 'compile_rr_dxil.py', out)
        if name in RR_FAST_MODELS and not self.exact_decoders(out):
            print(f'  {name}: skipped (no rr-f-gfx11 to take its decoders from); Speed = fast runs exact')
            return
        if name in RR_HIP_MODELS:
            self.hip_network(name, out)
        # native-work holds the generated sources the shaders were built from; the runtime reads none of it
        self.place(name, out, ignore=('native-work',))
        if name in RR_FAST_MODELS:   # the trimmed model of 2026-12-16 was dropped: Speed = fastest is fast
            shutil.rmtree(self.runtime / 'engine' / 'rr-f-gfx11-fastest', ignore_errors=True)

    def hip_network(self, name, out):
        """OUT/hip: preset F's network for d3dhip (build_rr_hip.py; docs/rr-d3d12-rdna3.md: Quality at 1440p 42 -> 27 ms
        exact, 31 -> 18 fast on an RX 7700 XT), when a HIP compiler is at hand (the release's tools/models/hip, or the AMD
        HIP SDK). Without one, or when it fails, the model keeps the DXIL network."""
        tool = self.kit / 'build_rr_hip.py'
        if not self.arch.startswith('gfx110') or not tool.is_file():
            return
        if subprocess.run([sys.executable, str(tool), '--find-rocm'], capture_output=True).returncode:
            print(f'  {name}: no HIP compiler; the DXIL network (slower)')
            return
        if name == 'rr-f-gfx11' and sys.platform == 'win32' and self.hip_layout(name, out, tool):
            return
        if not self.run(f'{name}-hip.log', sys.executable, tool, out, '--arch', self.arch,
                        *(['--fast'] if name in RR_FAST_MODELS else []), check=False):
            shutil.rmtree(out / 'hip', ignore_errors=True)
            print(f'  {name}: the HIP network failed (log {self.work / f"{name}-hip.log"}); the DXIL network (slower)')

    def hip_layout(self, name, out, tool):
        """OUT/hip from the same model in RDNA3's operand layouts (compile_rr2.py D4R_RR_G11_LAYOUT=1): the same output in
        19-20% less time (RX 7700 XT, 2026-12-22). AMD's D3D12 compiler crashes on that model's decoders, so only what the
        HIP network needs of it goes into OUT/hip: the code objects, their weights and encoder 0's gather. OUT itself stays
        as it is, for the DXIL network and the Vulkan route. False when it failed: OUT's own layout then."""
        layout, engine = self.work / f'{name}-layout', self.kit / 'engine'
        env = {k: v for k, v in os.environ.items() if not k.startswith(('D4R_RR_', 'D4R_RR2_', 'D4R_PTX2RR_'))}
        env.update(D4R_RR_GFX11='1', D4R_RR_ULTRA='0', D4R_RR_G11_LAYOUT='1')
        stages = lambda d: [re.sub(r' (b\d+|r\d+)(?= |$)', '', l) if l.startswith(('stage enc0 ', 'stage enc0g ')) else l
                            for l in (d / 'rr.txt').read_text().splitlines()]   # (without encoder 0's bands and record size)
        try:
            if not (self.run(f'{name}-layout-hip.log', sys.executable, engine / 'compile_rr2.py', '--dll', self.runtime / 'nvngx_dlssd.dll',
                             layout, '--ptx-dir', self.work / 'ptx-rr', env=env, check=False) and
                    self.run(f'{name}-gather-hip.log', sys.executable, engine / 'compile_rr_dxil.py', layout, '--stages', 'enc0g', check=False) and
                    self.run(f'{name}-kernels-hip.log', sys.executable, tool, layout, '--arch', self.arch, check=False)):
                print(f'  {name}: the faster HIP layout failed (logs {self.work}); the plain one')
                return False
            if stages(layout) != stages(out) or any(f.read_bytes() != (layout / f.name).read_bytes() for f in out.glob('*.args')):
                print(f'  {name}: the faster HIP layout does not fit the model; the plain one')
                return False
            for source in [*layout.glob('weights-*m.bin'), layout / 'enc0g.dxil']:
                shutil.copy2(source, layout / 'hip' / source.name)
            shutil.rmtree(out / 'hip', ignore_errors=True)
            shutil.move(layout / 'hip', out / 'hip')
            return True
        except OSError as error:   # (a file the layout model should have is missing)
            print(f'  {name}: the faster HIP layout failed ({error}); the plain one')
            return False
        finally:
            shutil.rmtree(layout, ignore_errors=True)

    def exact_decoders(self, out):
        """the fast model's D3D12 decoders' first kernels from rr-f-gfx11: AMD's D3D12 compiler (driver 32.0.32029,
        RX 7700 XT) crashes creating the fast ones' pipelines, docs/rr-d3d12-rdna3.md. Only their DXIL and D3D12
        weights; the Vulkan route's SPIR-V stays fast. The stages' arena layouts and arguments are the same in both
        models (checked here: their rr-d3d12.txt lines). False when there is no exact model to take them from."""
        exact = next((d for d in (self.work / 'rr-f-gfx11', self.runtime / 'engine' / 'rr-f-gfx11')
                      if (d / 'rr-d3d12.txt').is_file()), None)
        if exact is None:
            return False
        lines = lambda d: sorted(l for l in (d / 'rr-d3d12.txt').read_text().splitlines()
                                 if len(l.split()) > 1 and l.split()[1] in EXACT_DECODERS)
        if lines(exact) != lines(out):
            fail(f'{exact} and {out}: the decoders\' D3D12 metadata differ; their kernels cannot be swapped')
        for stage in EXACT_DECODERS:
            for source in [*exact.glob(f'{stage}_*.dxil'), exact / f'weights-{stage}m-dx.bin']:
                shutil.copy2(source, out / source.name)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runtime', nargs='?', type=Path, help='the d4r folder (default: the one above tools)')
    parser.add_argument('--models', help=f'comma-separated, from {",".join(MODELS)} (default: what this GPU runs, '
                        f'{",".join(DEFAULT_MODELS)}; none on RDNA2)')
    parser.add_argument('--list-models', action='store_true',
                        help='only print the default models for this GPU, comma-separated, or "none" (install.ps1 asks)')
    parser.add_argument('--timeout', type=float, default=float(os.environ.get('D4R_MODEL_TIMEOUT', 3600)),
                        help='seconds allowed for each step (default 3600: the first frame compiles DLSS)')
    parser.add_argument('--keep', action='store_true', help='keep the captures and logs')
    a = parser.parse_args()
    if a.list_models:
        print(','.join(gpu_models(hip_device_only(quiet=True))) or 'none')
        return 0
    if os.name != 'nt':
        fail('this builder renders its frames natively on Windows; on Linux run build-engine-models.sh')
    tools = Path(__file__).resolve().parent
    kit = tools / 'models'
    runtime = (a.runtime or tools.parent).resolve()
    arch = hip_device_only()
    models = [m for m in (a.models if a.models is not None else ','.join(gpu_models(arch))).split(',') if m]
    if a.models is None and not models:
        print(f'{arch} (RDNA2): no engine models to build (the native engine needs RDNA 3 or later; d4r runs DLSS '
              'through ZLUDA on this GPU)')
        return 0
    for model in models:
        if model not in MODELS:
            fail(f'unknown model {model} (choose from {", ".join(MODELS)})')
    if not (runtime / 'nvngx.dll').is_file() or not (kit / 'engine').is_dir():
        fail(f'no d4r folder with the model tools at {runtime}')
    try:
        import numpy  # noqa: F401
    except ImportError:
        fail('numpy is missing (install.ps1 sets up a Python with numpy)')
    rr_models = [m for m in models if m in RR_MODELS + RR_GFX11_MODELS]
    sr_models = [m for m in models if m not in RR_MODELS + RR_GFX11_MODELS]
    if rr_models:
        dlssd = runtime / 'nvngx_dlssd.dll'
        if not dlssd.is_file() or sha256(dlssd) != DLSSD_SHA256:
            fail(f'Ray Reconstruction models need nvngx_dlssd.dll 310.9.1 in {runtime} (run install.ps1)')
    dll = runtime / 'nvngx_dlss.dll'
    if sr_models:
        if not dll.is_file() or sha256(dll) != DLSS_SHA256:
            fail(f'Super Resolution models need nvngx_dlss.dll 310.7.0 in {runtime} (run install.ps1)')
        for required in ('ngx/_nvngx.dll', 'nvcuda.dll', 'zluda/nvcuda.dll', 'nvapi/nvapi64.dll'):
            if not (runtime / required).is_file():
                fail(f'missing {runtime / required} (an incomplete d4r folder; extract the release again)')
    # the bundled glslangValidator and dxc (the native engine's D3D12 shaders; dxc.exe needs dxcompiler.dll and
    # dxil.dll beside it)
    os.environ['PATH'] = str(kit / 'bin') + os.pathsep + os.environ.get('PATH', '')
    if shutil.which('glslangValidator') is None:
        fail(f'glslangValidator is missing from {kit / "bin"}')
    for required in ('dxc.exe', 'dxcompiler.dll', 'dxil.dll'):
        if not (kit / 'bin' / required).is_file():
            fail(f'{required} is missing from {kit / "bin"} (an incomplete d4r folder; extract the release again)')
    os.environ['D4R_DXC'] = str(kit / 'bin' / 'dxc.exe')
    # SPIRV-Tools' optimizer: AMD's Windows driver (LLPC) compiles RR F's enc0 / dec0_1 and preset L's matrix stages
    # only after spirv-opt -O (<stage>_llpc.spv); without it RR F crashes on the Vulkan route and L runs its slow
    # soft-dot2 stages there
    if not (kit / 'bin' / 'spirv-opt.exe').is_file():
        fail(f'spirv-opt.exe is missing from {kit / "bin"} (an incomplete d4r folder; extract the release again)')
    os.environ['D4R_SPIRV_OPT'] = str(kit / 'bin' / 'spirv-opt.exe')
    # an RDNA3 GPU: its own RR D / E / F packages beside the FP8 ones (which only an RDNA4 GPU loads)
    if arch.startswith('gfx110'):
        for name in ('rr-d', 'rr-e', 'rr-f'):
            if name in models and f'{name}-gfx11' not in models:
                models.insert(models.index(name) + 1, f'{name}-gfx11')
        if 'rr-f-gfx11' in models and 'rr-f-gfx11-fast' not in models:
            models.insert(models.index('rr-f-gfx11') + 1, 'rr-f-gfx11-fast')
        rr_models = [m for m in models if m in RR_MODELS + RR_GFX11_MODELS]

    root = Path(os.environ.get('D4R_MODEL_LOG_DIR') or Path(os.environ.get('LOCALAPPDATA', tempfile.gettempdir()))
                / 'd4r' / 'model-builds')
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='build.', dir=root))
    b = Builder(runtime, kit, work, a.timeout)
    b.arch = arch
    b.total = len(models)
    engine = kit / 'engine'
    try:
        if rr_models:
            print(f'Building the Ray Reconstruction models ({", ".join(rr_models)}) from nvngx_dlssd.dll...')
            for name in rr_models:
                b.rr(name)
        if sr_models:
            print(f'Building the Super Resolution models ({", ".join(sr_models)}) from what NGX uploads...')
            (work / 'app').mkdir()
            shutil.copy2(kit / 'bin' / 'vulkan_dlss_harness.exe', work / 'app')
            if any(m.removesuffix('-ldr') in ('k', 'l', 'm') for m in sr_models) and stub_network(arch):
                b.python('stubs.log', b.tools, 'stub-ptx', dll, work / 'stubs')
                b.stubs = work / 'stubs'
                print(f'  {arch}: the network layers run as empty kernels in the test frames', flush=True)
        frames = []
        for model in sr_models:
            base = model.removesuffix('-ldr')
            if base not in frames:
                frames.append(base)
        for name in frames:
            b.frame(name)
            if name in ('e', 'f'):
                b.python('ptx.log', kit / 'kernels' / 'tools' / 'extract_dlss_ptx.py', dll, work / 'ptx')
                b.python(f'{name}.log', engine / 'compile_sr_e.py', work / name / 'replay', dll, work / f'{name}-out',
                         '--preset', name.upper(), '--ptx-dir', work / 'ptx')
                b.place(name, work / f'{name}-out')
            elif name == 'k':
                b.python('k-extract.log', engine / 'extract_k.py', work / 'k' / 'replay', work / 'k' / 'model')
                b.python('k-lut.log', engine / 'prepare_k.py', work / 'k', work / 'k' / 'case', '--lut-only')
                # RDNA3 vkhip (games on d4r's vkd3d-proton) uses these same captured weights and the release's native
                # layers, as build_engine_models.sh packages them on Linux
                hip_args = []
                kernels = vkhip_kernels(runtime, arch)
                if kernels is not None:
                    hip_args = ['--hip', kernels, '--capture', work / 'k']
                    accuracy = runtime / 'kernels' / 'accuracy' / kernels.name
                    if (accuracy / 'dltss_pwin_enc0_layer.hsaco').is_file():
                        hip_args += ['--hip-accuracy', accuracy]
                for v in ('k', 'k-ldr'):
                    if v in models:
                        b.python(f'{v}.log', engine / 'compile_k.py', work / 'k' / 'model', work / 'k' / 'case' /
                                 'lut.bin', work / f'{v}-out', '--dxil', 'yes', *hip_args,
                                 # the D3D12 layers for this GPU's WMMA layout: RDNA 4's kernels corrupt the frame on
                                 # RDNA 3 (issue #75)
                                 *(['--gpu-arch', arch] if arch else []),
                                 *(['--ldr'] if v == 'k-ldr' else []))
                        b.place(v, work / f'{v}-out')
            else:
                # RDNA 3 and RDNA 4: the ten Swin layers as the native HIP network (the release's
                # kernels/<target>-swin-hip, the dataflow set), which the D3D12 engine runs between its own stages
                # (d3dhip) and Vulkan games through vkhip: M 8.3 -> 5.5 ms, L 11.4 -> 8.9 ms at 720p -> 1440p on an
                # RX 7700 XT; on an RX 9070 XT without it Vulkan M fell back to CUDA staging (29.6 ms) and L crashed
                swin = runtime / 'kernels' / f'{arch}-swin-hip'
                m_hip = ['--hip', swin] if arch.startswith(('gfx110', 'gfx120')) and \
                    (swin / 'rrlite_enc1_4x4.hsaco').is_file() else []
                for v in (name, f'{name}-ldr'):
                    if v in models:
                        b.python(f'{v}.log', engine / 'compile_m.py', work / name, work / f'{v}-out', '--dxil', 'yes',
                                 *(['--ldr'] if v.endswith('-ldr') else []), *m_hip)
                        b.place(v, work / f'{v}-out')
            if not a.keep:
                shutil.rmtree(work / name, ignore_errors=True)
    except BaseException:
        print(f'build-engine-models: failed build and captures preserved at {work}', file=sys.stderr)
        raise
    if b.timings:
        print(f'Model build time: {b.summary()} (every step: {work / "timings.txt"})')
    if not a.keep:
        for leftover in work.iterdir():
            if leftover.is_dir() and not any(leftover.rglob('*.log')):
                shutil.rmtree(leftover, ignore_errors=True)
    print(f'Model build diagnostics: {work}')
    print(f'Engine models are in {runtime / "engine"}.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
