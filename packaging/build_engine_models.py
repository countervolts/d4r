#!/usr/bin/env python3
"""Builds the native engine's models on native Windows, from the NVIDIA DLLs in the d4r folder.
The Windows counterpart of build-engine-models.sh (which renders its test frames under GE-Proton): the same model
compilers and checks (model_tools.py), with the test frames rendered natively, and every model gets its D3D12
shaders (the bundled dxc), which the native Windows engine runs. Shipped as d4r\\tools\\build-engine-models.py;
install.ps1 runs it.

usage: python build-engine-models.py [--models rr-d,rr-e,rr-f,k,k-ldr,...] [D4R_FOLDER]

Super Resolution: NVIDIA's DLSS keeps the weights packed in nvngx_dlss.dll; they are read where NGX unpacks them. The
bundled Vulkan test app renders one frame per model through this d4r folder's nvngx.dll, which runs NGX's CUDA backend
on ZLUDA (zluda\\), and the bridge (nvcuda.dll) saves what NGX uploads. The test frames run K's, L's and M's network
layers as empty kernels (stub_network), as only their launches are read: ZLUDA would take minutes for each of them on
RDNA2, and for a DLSS version that the d4r folder's own kernels do not know.
Ray Reconstruction (rr-d, rr-e, rr-f): everything comes from nvngx_dlssd.dll 310.9.16 itself, as on Linux (no test
frame, no ZLUDA).
The test frames run first, one at a time. Everything after them is compiling on the CPU: the models build side by side,
as many as the free memory holds (room(); D4R_MODEL_JOBS sets the number, 1 builds them one after the other).
Everything written is derived from NVIDIA's DLLs: it stays in this folder and must not be redistributed.
"""
import argparse
from concurrent import futures
import contextlib
import ctypes
import hashlib
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time

DLSS_SHA256 = 'd00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e'   # nvngx_dlss.dll 310.9.16
DLSSD_SHA256 = 'b49435ae346f227feafe7bbe937d88277ea0ee7323975ec06488f377fdb46cee'  # nvngx_dlssd.dll 310.9.16
# model -> (preset, create flags, the dump the model is compiled from)
FRAMES = {'k': (11, 0x4b), 'e': (5, 0xa), 'f': (6, 0xa), 'l': (12, 0x4b), 'm': (13, 0x4b)}
RR_MODELS = ('rr-d', 'rr-e', 'rr-f')
# RDNA3's Ray Reconstruction packages (no FP8 matrices: build_native_model.py, or compile_rr2.py for F, with
# D4R_RR_GFX11=1, then compile_rr_dxil.py's gfx11 build). On an RDNA3 GPU they are built instead of rr-d / rr-e / rr-f:
# neither the Vulkan route nor the D3D12 engine loads the FP8 packages there (docs/rr-d3d12-rdna3.md).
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


def rdna3(arch):
    """RDNA3 and RDNA3.5 (gfx115x: Strix, Strix Halo, Krackan), which have no FP8 matrices; the engine takes both for
    RDNA3 (tools/d4r_nvngx_shim_native_d3d12.cpp amd_generation)"""
    return arch.startswith(('gfx110', 'gfx115'))


def gpu_models(arch):
    """the models the native D3D12 engine can run on GPU target ARCH: Ray Reconstruction for its own arithmetic only.
    Both kinds when ARCH is unknown."""
    if arch.startswith('gfx103'):
        return RDNA2_MODELS
    rr = RR_GFX11_MODELS if rdna3(arch) else RR_MODELS if arch else RR_MODELS + RR_GFX11_MODELS
    return rr + DEFAULT_MODELS[len(RR_MODELS):]


def own_rr_models(models, arch):
    """MODELS as asked for, but on RDNA3 `rr-d` alone means the package that GPU loads (rr-d-gfx11; F with its fast
    model). A list that names both kinds is built as it is."""
    if not rdna3(arch) or any(m in RR_GFX11_MODELS for m in models):
        return list(models)
    return [own for m in models for own in ((f'{m}-gfx11', *(RR_FAST_MODELS if m == 'rr-f' else ())) if m in RR_MODELS else (m,))]


# What a step of the build needs in memory: a model's compiler script (Python and numpy with the DLL's weights) takes up
# to ~1.5-1.9 GB peak, a script that runs shader compilers ~0.9 GB plus 80-100 MB per compiler process.
STEP_MB, SCRIPT_MB, COMPILER_MB = 1500, 900, 100


def memory():
    """(free, total) physical memory in MB, (0, 0) when it cannot be read"""
    if os.name != 'nt':
        return 0, 0
    class Status(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong), ('total', ctypes.c_ulonglong),
                    ('free', ctypes.c_ulonglong), ('rest', ctypes.c_ulonglong * 5)]
    status = Status(length=ctypes.sizeof(Status))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return 0, 0
    return status.free >> 20, status.total >> 20


def room(lanes, free, total, cpus):
    """(steps at once, shader compilers in each) for LANES models: keep at least 10% of RAM (1.5 GB min) free for
    Windows and other apps, and split CPU threads evenly across concurrent lanes to avoid oversubscription."""
    spare = max(0, free - max(1500, total // 10))
    asked = os.environ.get('D4R_MODEL_JOBS', '')
    steps = int(asked) if asked.isdigit() and int(asked) else min(spare // STEP_MB, max(1, cpus // 2))
    steps = max(1, min(steps, lanes))
    mem_compilers = (max(STEP_MB, spare // steps) - SCRIPT_MB) // COMPILER_MB
    cpu_share = max(2, cpus // steps) if steps > 1 else cpus
    return steps, max(1, min(mem_compilers, cpu_share, cpus))


def prune_old_builds(root, keep=2):
    """Removes old finished build.* diagnostic folders so model-builds does not grow without bound."""
    try:
        dirs = sorted((p for p in root.iterdir() if p.is_dir() and p.name.startswith('build.')),
                      key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return
    for old in dirs[keep:]:
        shutil.rmtree(old, ignore_errors=True)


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
    """The K, L and M test frames only provide their network layers' launches (arguments and weight uploads); their
    rendered pixels are never checked (model_tools.py capture --stubbed). Replace those network layers with empty
    kernels (model_tools.py stub-ptx) on every GPU by default so ZLUDA does not spend minutes translating or hanging on
    new DLSS PTX kernels (e.g. 310.9.16). D4R_ENGINE_STUB_NETWORK=0 / 1 forces either, as in build-engine-models.sh."""
    del arch
    forced = os.environ.get('D4R_ENGINE_STUB_NETWORK', 'auto')
    if forced in ('0', '1'):
        return forced == '1'
    return True


class Stopped(SystemExit):
    """ends a model's thread after another one failed (which has said why)"""


class Builder:
    def __init__(self, runtime, kit, work, timeout, engine_dir=None, keep=False):
        self.runtime, self.kit, self.work, self.timeout = runtime, kit, work, timeout
        self.engine_dir = Path(engine_dir) if engine_dir else runtime / 'engine'
        self.keep = keep
        self.tools = kit / 'model_tools.py'
        self.dll = runtime / 'nvngx_dlss.dll'
        self.arch = ''
        self.total, self.done = 0, 0   # models to build and built, for the progress line
        self.stubs = None              # the empty network modules (stub_network), when the frames use them
        self.started = time.monotonic()
        self.timings = []              # (start, seconds, log) per step, for the summary and WORK/timings.txt
        self.lock = threading.Condition()   # the state below, and the console
        self.steps, self.compilers = 1, os.cpu_count() or 4   # room() of the models being built
        self.running = {}              # the steps running now: log -> (start, child)
        self.order = threading.local() # a thread's place among together()'s lanes
        self.queue = []                # the places of the threads that wait for their turn()
        self.stopping = False          # a model failed: no further steps
        self.ready = {}                # what another model waits for (built(), after())
        self.live = sys.stdout.isatty()
        self.shown = 0                 # the progress line's length on the console
        self.said = self.started

    def step(self, log):
        """the step that writes LOG, in words"""
        step = Path(log).with_suffix('').as_posix()
        model, _, part = step.partition('/')
        for suffix, words in (('-d3d12', 'D3D12 shaders'), ('-hip', 'HIP network'), ('-manifest', 'checking'), ('-extract', 'reading weights'),
                              ('-lut', 'tables')):
            if step.endswith(suffix):
                return f'{step.removesuffix(suffix)}: {words}'
        if part.startswith('run'):
            return f'{model}: test frame' + (' (again)' if part != 'run' else '')
        if step == 'stubs':
            return 'DLSS: emptying the network kernels'
        return 'DLSS: extracting kernels' if step.startswith('ptx') else f'{step}: compiling'

    def say(self, text, stream=None):
        """a line on the console, in place of the progress line (progress() draws that again)"""
        with self.lock:
            self.clear()
            print(text, file=stream or sys.stdout, flush=True)

    def fail(self, message):
        self.say(f'build-engine-models: {message}', sys.stderr)
        raise SystemExit(1)

    def clear(self):
        if self.shown:
            sys.stdout.write('\r' + ' ' * self.shown + '\r')
            sys.stdout.flush()
            self.shown = 0

    def progress(self):
        """the progress line: a bar of the models built, the steps running and the time so far. Without a console (a log
        file) a line of it every half minute."""
        with self.lock:
            now = time.monotonic()
            if not self.running or not self.live and now - self.said < 30:
                return
            filled = 24 * self.done // max(self.total, 1)
            steps = [self.step(log) for log in self.running]
            tail = f'  {minutes(now - self.started)}'
            line = f'  [{"#" * filled}{"-" * (24 - filled)}] {self.done}/{self.total}  '
            if self.live:
                width = shutil.get_terminal_size().columns - 1 - len(line) - len(tail)
                text = ', '.join(steps)
                if len(text) > width:     # as many as fit, and how many more
                    fit = next((n for n in range(len(steps) - 1, 0, -1)
                                if len(', '.join(steps[:n])) + len(f' +{len(steps) - n}') <= width), 0)
                    text = ', '.join(steps[:fit]) + f' +{len(steps) - fit}' if fit else f'{len(steps)} steps'
                line = (line + text + tail)[:shutil.get_terminal_size().columns - 1]
                sys.stdout.write('\r' + line.ljust(self.shown))
                sys.stdout.flush()
                self.shown = len(line)
            else:
                self.said = now
                print(line + ', '.join(steps) + tail, flush=True)

    def together(self, lanes):
        """run the functions LANES (a model each) side by side, their steps as room() allows, the first ones first; the
        first failure stops the others' steps and is raised here"""
        free, total = memory()
        self.steps, self.compilers = room(len(lanes), free, total, os.cpu_count() or 4)
        self.stopping = False
        with futures.ThreadPoolExecutor(max(1, len(lanes))) as pool:
            try:
                waiting = {pool.submit(self.lane, i, work) for i, work in enumerate(lanes)}
                while waiting:
                    done, waiting = futures.wait(waiting, timeout=.25, return_when=futures.FIRST_COMPLETED)
                    for lane in done:
                        lane.result()
                    self.progress()
            except BaseException:
                self.stop()
                raise
            finally:
                with self.lock:
                    self.clear()

    def lane(self, order, work):
        self.order.value = order
        work()

    @contextlib.contextmanager
    def turn(self, log, light=False):
        """wait until step LOG may run beside the others; light steps bypass the heavy memory/lane cap."""
        order = getattr(self.order, 'value', 0)
        with self.lock:
            if not light:
                self.queue.append(order)
            try:
                while not light and not self.stopping and (order != min(self.queue) or len(self.running) >= self.steps or
                                                           self.running and 0 < memory()[0] < STEP_MB):
                    self.lock.wait(1)
            finally:
                if not light:
                    self.queue.remove(order)
                    self.lock.notify_all()
            if self.stopping:
                raise Stopped(1)
            self.running[log] = (time.monotonic(), None)
        try:
            yield
        finally:
            with self.lock:
                self.running.pop(log)
                self.lock.notify_all()

    def stop(self):
        """end the running steps with everything they started; none starts after this"""
        with self.lock:
            self.stopping = True
            children = [child for _, child in self.running.values() if child]
            self.lock.notify_all()
        for child in children:
            if child.poll() is not None:
                continue
            if os.name == 'nt':
                subprocess.run(['taskkill', '/T', '/F', '/PID', str(child.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                child.terminate()   # (model_tools.py run ends its child's process group)

    def built(self, name):
        """what after(NAME) waits for is there"""
        with self.lock:
            self.ready[name] = True
            self.lock.notify_all()

    def after(self, name):
        with self.lock:
            while not self.ready.get(name) and not self.stopping:
                self.lock.wait(1)
            if self.stopping:
                raise Stopped(1)

    def python(self, log, *args, env=None, light=False):
        """python ARGS... bounded by the timeout, its output in WORK/LOG (shown when it fails)"""
        self.run(log, sys.executable, *map(str, args), env=env, light=light)

    def run(self, log, *command, env=None, cwd=None, check=True, background=True, light=False):
        """COMMAND bounded by the timeout, its output in WORK/LOG; False when it failed and not CHECK. Compilers run in
        the BACKGROUND: below normal priority, so the PC stays usable."""
        env = dict(os.environ if env is None else env)
        env.setdefault('D4R_DXC_JOBS', str(self.compilers))
        with self.turn(log, light=light):
            started = time.monotonic()
            child = subprocess.Popen([sys.executable, str(self.tools), 'run', '--log', str(self.work / log),
                                      '--timeout', str(self.timeout), *(['--background'] if background else []),
                                      '--', *map(str, command)], env=env, cwd=cwd, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, errors='replace')
            with self.lock:
                self.running[log] = (started, child)
                stopping = self.stopping   # (stop() did not see this child)
            if stopping:
                self.stop()
            output = child.communicate()[0]
            with self.lock:
                self.timings.append((started - self.started, time.monotonic() - started, log))
                self.write_timings()
                if self.stopping:
                    raise Stopped(1)
        if child.returncode:
            self.say(output.rstrip(), sys.stderr)
            if check:
                self.fail(f'failed: {log} (see {self.work / log})')
        elif not self.live:
            self.say(f'  {self.step(log)} ({minutes(time.monotonic() - started)})')
        return not child.returncode

    def write_timings(self):
        """WORK/timings.txt: every step so far with its start (kept with the logs, also when a step fails)"""
        lines = [f'{seconds:8.1f} s  from {start:6.1f}  {log}' for start, seconds, log in self.timings]
        lines.append(f'{time.monotonic() - self.started:8.1f} s  total, {self.steps} steps at once, {self.compilers} compilers each')
        (self.work / 'timings.txt').write_text('\n'.join(lines) + '\n')

    def summary(self):
        """one line: the total and the slowest steps"""
        slowest = ', '.join(f'{log.removesuffix(".log")} {minutes(s)}' for _, s, log in sorted(self.timings, key=lambda t: -t[1])[:3])
        return minutes(time.monotonic() - self.started) + (f' (slowest: {slowest})' if slowest else '')

    def place(self, name, source, ignore=()):
        """replace ENGINE_DIR/NAME with the built model (renames: safe while a game runs; skips redundant copy when not --keep)"""
        engine = self.engine_dir
        target, new, old = engine / name, engine / f'{name}.new', engine / f'{name}.old'
        engine.mkdir(parents=True, exist_ok=True)
        for stale in (new, old):
            shutil.rmtree(stale, ignore_errors=True)
        if self.keep or ignore:
            staged = self.work / 'place' / name
            shutil.rmtree(staged, ignore_errors=True)
            shutil.copytree(source, staged, ignore=shutil.ignore_patterns(*ignore))
            source = staged
        self.python(f'{name}-manifest.log', self.tools, 'manifest', source, light=True)
        try:
            shutil.move(str(source), str(new))
        except OSError:
            shutil.copytree(source, new)
        if target.exists():
            target.rename(old)
        new.rename(target)
        shutil.rmtree(old, ignore_errors=True)
        with self.lock:
            self.done += 1
        self.say(f'  {engine}\\{name} ({sum(1 for _ in target.iterdir())} files)')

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
            'D4R_ZLUDA_NATIVE_DIR': str(self.runtime / 'kernels'),
            'D4R_ZLUDA_CACHE_HOME': str(os.environ.get('D4R_HOME') or os.environ.get('D4R_CACHE_DIR')
                                        or Path(os.environ.get('LOCALAPPDATA', tempfile.gettempdir())) / 'd4r'),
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
                        self.runtime / 'nvngx.dll', w / 'out.raw', 2, env=env, cwd=app, check=attempt == 2, background=False):
                break
            self.say(f'  the test frame of {name} failed (log {w / "run.log"}); rendering it again...')
        result = subprocess.run([sys.executable, str(self.tools), 'capture', str(w), name,
                                 *(['--stubbed'] if stubbed else [])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors='replace')
        if result.stdout.strip():
            self.say(result.stdout.rstrip())
        if result.returncode:
            log = w / 'shim.log'
            if log.is_file():
                self.say('\n'.join(log.read_text(errors='replace').splitlines()[-15:]), sys.stderr)
            self.fail(f'model {name}: incomplete or invalid test frame (diagnostics in {w})')

    rr_fold = None   # (--rr-fold)

    def rr_environment(self, name=None):
        """the environment RR model NAME is compiled in, or without NAME its later steps'. A D4R_RR_* / D4R_RR2_* / D4R_PTX2RR_* variable left in the user's
        must not change the model (build-engine-models.sh clears them the same way)."""
        env = {k: v for k, v in os.environ.items() if not k.startswith(('D4R_RR_', 'D4R_RR2_', 'D4R_PTX2RR_'))}
        if name:
            env.update(D4R_RR_GFX11='1' if name in RR_GFX11_MODELS else '0', D4R_RR_ULTRA='1' if name in RR_FAST_MODELS else '0')
        if name == 'rr-f' and self.rr_fold:
            env['D4R_RR2_FOLDFIT'] = str(self.rr_fold)
        return env

    def rr_lanes(self, models):
        """what together() runs for the Ray Reconstruction MODELS. F first: it takes longest, and its fast model takes
        some shaders from it (exact_decoders)."""
        order = sorted(models, key=lambda m: (m not in ('rr-f-gfx11', 'rr-f'), m not in RR_FAST_MODELS))
        lanes = [lambda name=name: self.rr(name, models) for name in order]
        if 'rr-f-gfx11' in models and self.hip_compiler('rr-f-gfx11') and sys.platform == 'win32':
            self.layout = False
            lanes.insert(1, self.hip_layout_build)
        return lanes

    def rr(self, name, models=()):
        """Ray Reconstruction model NAME from nvngx_dlssd.dll alone, with its D3D12 shaders; MODELS: the ones built beside it.
        F's need WORK/ptx-rr."""
        dll, engine, out = self.runtime / 'nvngx_dlssd.dll', self.kit / 'engine', self.work / name
        env = self.rr_environment(name)
        if name.startswith('rr-f'):
            self.python(f'{name}.log', engine / 'compile_rr2.py', '--dll', dll, out, '--ptx-dir', self.work / 'ptx-rr', env=env)
        else:
            self.python(f'{name}.log', engine / 'rr' / 'build_native_model.py', '--dll', dll,
                        name.removesuffix('-gfx11')[-1].upper(), out, env=env)
        self.python(f'{name}-d3d12.log', engine / 'compile_rr_dxil.py', out, env=self.rr_environment())
        self.built(name)
        if name in RR_FAST_MODELS:
            if 'rr-f-gfx11' in models:
                self.after('rr-f-gfx11')
            if not self.exact_decoders(out):
                self.say(f'  {name}: skipped (no rr-f-gfx11 to take its decoders from); Speed = fast runs exact')
                return
        if name in RR_HIP_MODELS:
            self.hip_network(name, out)
        # native-work holds the generated sources the shaders were built from; the runtime reads none of it
        self.place(name, out, ignore=('native-work',))
        if name in RR_FAST_MODELS:   # the trimmed model of 2026-12-16 was dropped: Speed = fastest is fast
            shutil.rmtree(self.runtime / 'engine' / 'rr-f-gfx11-fastest', ignore_errors=True)

    def hip_compiler(self, name):
        """whether model NAME's network can be compiled for HIP: an RDNA3 card (the code objects are not made for RDNA3.5)
        and a HIP compiler at hand (the release's tools/models/hip, or the AMD HIP SDK)"""
        tool = self.kit / 'build_rr_hip.py'
        if not self.arch.startswith('gfx110') or not tool.is_file():
            return False
        if not hasattr(self, 'rocm'):
            self.rocm = not subprocess.run([sys.executable, str(tool), '--find-rocm'], capture_output=True).returncode
        return self.rocm

    def hip_network(self, name, out):
        """OUT/hip: preset F's network for d3dhip (build_rr_hip.py; docs/rr-d3d12-rdna3.md: Quality at 1440p 42 -> 27 ms
        exact, 31 -> 18 fast on an RX 7700 XT). Without a HIP compiler, or when it fails, the model keeps the DXIL network."""
        if not self.hip_compiler(name):
            if self.arch.startswith('gfx110'):
                self.say(f'  {name}: no HIP compiler; the DXIL network (slower)')
            return
        if name == 'rr-f-gfx11' and sys.platform == 'win32' and self.hip_layout(name, out):
            return
        if not self.run(f'{name}-hip.log', sys.executable, self.kit / 'build_rr_hip.py', out, '--arch', self.arch,
                        *(['--fast'] if name in RR_FAST_MODELS else []), check=False):
            shutil.rmtree(out / 'hip', ignore_errors=True)
            self.say(f'  {name}: the HIP network failed (log {self.work / f"{name}-hip.log"}); the DXIL network (slower)')

    def hip_layout_build(self, name='rr-f-gfx11'):
        """WORK/NAME-layout: the same model in RDNA3's operand layouts (compile_rr2.py D4R_RR_G11_LAYOUT=1), as far as its
        HIP network needs it: the same output in 19-20% less time (RX 7700 XT, 2026-12-22). Built beside the model itself."""
        layout, engine = self.work / f'{name}-layout', self.kit / 'engine'
        env = {**self.rr_environment(name), 'D4R_RR_G11_LAYOUT': '1'}
        self.layout = (
            self.run(f'{name}-layout-hip.log', sys.executable, engine / 'compile_rr2.py', '--dll', self.runtime / 'nvngx_dlssd.dll',
                     layout, '--ptx-dir', self.work / 'ptx-rr', env=env, check=False) and
            self.run(f'{name}-gather-hip.log', sys.executable, engine / 'compile_rr_dxil.py', layout, '--stages', 'enc0g',
                     env=self.rr_environment(), check=False) and
            self.run(f'{name}-kernels-hip.log', sys.executable, self.kit / 'build_rr_hip.py', layout, '--arch', self.arch, check=False))
        self.built(f'{name}-layout')

    def hip_layout(self, name, out):
        """OUT/hip from hip_layout_build()'s model. AMD's D3D12 compiler crashes on that model's decoders, so only what the
        HIP network needs of it goes into OUT/hip: the code objects, their weights and encoder 0's gather. OUT itself stays
        as it is, for the DXIL network and the Vulkan route. False when it failed: OUT's own layout then."""
        layout = self.work / f'{name}-layout'
        stages = lambda d: [re.sub(r' (b\d+|r\d+)(?= |$)', '', l) if l.startswith(('stage enc0 ', 'stage enc0g ')) else l
                            for l in (d / 'rr.txt').read_text().splitlines()]   # (without encoder 0's bands and record size)
        self.after(f'{name}-layout')
        try:
            if not self.layout:
                self.say(f'  {name}: the faster HIP layout failed (logs {self.work}); the plain one')
                return False
            if stages(layout) != stages(out) or any(f.read_bytes() != (layout / f.name).read_bytes() for f in out.glob('*.args')):
                self.say(f'  {name}: the faster HIP layout does not fit the model; the plain one')
                return False
            for source in [*layout.glob('weights-*m.bin'), layout / 'enc0g.dxil']:
                shutil.copy2(source, layout / 'hip' / source.name)
            shutil.rmtree(out / 'hip', ignore_errors=True)
            shutil.move(layout / 'hip', out / 'hip')
            return True
        except OSError as error:   # (a file the layout model should have is missing)
            self.say(f'  {name}: the faster HIP layout failed ({error}); the plain one')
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
            self.fail(f'{exact} and {out}: the decoders\' D3D12 metadata differ; their kernels cannot be swapped')
        for stage in EXACT_DECODERS:
            for source in [*exact.glob(f'{stage}_*.dxil'), exact / f'weights-{stage}m-dx.bin']:
                shutil.copy2(source, out / source.name)
        return True

    def frames(self, names, rendered):
        """the test frames of NAMES in turn, with nothing beside them; each good one goes into RENDERED"""
        for name in names:
            self.frame(name)
            rendered.append(name)

    def sr_prepare(self, name):
        """what the variants of a Super Resolution model share"""
        engine, w = self.kit / 'engine', self.work / name
        if name in ('e', 'f'):
            self.python(f'ptx-{name}.log', self.kit / 'kernels' / 'tools' / 'extract_dlss_ptx.py', self.dll, w / 'ptx')
        elif name == 'k':
            self.python('k-extract.log', engine / 'extract_k.py', w / 'replay', w / 'model', light=True)
            self.python('k-exact-extract.log', engine / 'extract_k.py', w / 'replay', w / 'model-exact', '--unfold-gains', light=True)
            self.python('k-lut.log', engine / 'prepare_k.py', w, w / 'case', '--lut-only', light=True)

    def sr(self, name):
        """Super Resolution model NAME (k, k-ldr, ...) from its test frame, which both variants read"""
        base, engine, out = name.removesuffix('-ldr'), self.kit / 'engine', self.work / f'{name}-out'
        w, ldr = self.work / base, ['--ldr'] if name.endswith('-ldr') else []
        if base in ('e', 'f'):
            self.python(f'{name}.log', engine / 'compile_sr_e.py', w / 'replay', self.dll, out, '--preset', base.upper(), '--ptx-dir', w / 'ptx')
        elif base == 'k':
            # RDNA3 vkhip (games on d4r's vkd3d-proton) uses these same captured weights and the release's native
            # layers, as build_engine_models.sh packages them on Linux
            hip = []
            kernels = vkhip_kernels(self.runtime, self.arch)
            if kernels is not None:
                hip = ['--hip', kernels, '--capture', w]
                accuracy = self.runtime / 'kernels' / 'accuracy' / kernels.name
                if (accuracy / 'dltss_pwin_enc0_layer.hsaco').is_file():
                    hip += ['--hip-accuracy', accuracy]
            self.python(f'{name}.log', engine / 'compile_k.py', w / 'model', w / 'case' / 'lut.bin', out, '--dxil', 'yes', *hip,
                        '--exact', w / 'model-exact',       # (RDNA 4's D3D12 stages with NVIDIA's roundings)
                        # the D3D12 layers for this GPU's WMMA layout: RDNA 4's kernels corrupt the frame on RDNA 3 (issue #75)
                        *(['--gpu-arch', self.arch] if self.arch else []), *ldr)
        else:
            # RDNA 3 and RDNA 4: the ten Swin layers as the native HIP network (the release's
            # kernels/<target>-swin-hip, the dataflow set), which the D3D12 engine runs between its own stages
            # (d3dhip) and Vulkan games through vkhip: M 8.3 -> 5.5 ms, L 11.4 -> 8.9 ms at 720p -> 1440p on an
            # RX 7700 XT; on an RX 9070 XT without it Vulkan M fell back to CUDA staging (29.6 ms) and L crashed
            swin = self.runtime / 'kernels' / f'{self.arch}-swin-hip'
            hip = ['--hip', swin] if self.arch.startswith(('gfx110', 'gfx120')) and (swin / 'rrlite_enc1_4x4.hsaco').is_file() else []
            # L's own input and expansion stages, which Vulkan games need on RDNA 3, are in the main kernel folder
            stages = [self.runtime / 'kernels' / self.arch / f'rrlite_{s}_net.hsaco' for s in ('enc0l', 'dec0l')]
            if hip and base == 'l' and all(f.is_file() for f in stages):
                layers = self.work / f'{name}-hip'
                shutil.copytree(swin, layers, dirs_exist_ok=True)
                for f in stages: shutil.copy(f, layers)
                hip = ['--hip', layers]
            self.python(f'{name}.log', engine / 'compile_m.py', w, out, '--dxil', 'yes', *ldr, *hip)
        self.place(name, out)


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
    parser.add_argument('--output-engine', type=Path, metavar='DIR',
                        help='destination folder for built models (default: RUNTIME/engine)')
    parser.add_argument('--rr-fold', type=Path, metavar='DIR',
                        help="rr-f: engine/rr/rr2_fold_fit.py's output (faster, not NVIDIA's exact weights)")
    a = parser.parse_args()
    if a.list_models:
        print(','.join(gpu_models(hip_device_only(quiet=True))) or 'none')
        return 0
    if os.name != 'nt':
        fail('this builder renders its frames natively on Windows; on Linux run build-engine-models.sh')
    tools = Path(__file__).resolve().parent
    kit = tools / 'models'
    runtime = (a.runtime or tools.parent).resolve()
    # (Ray Reconstruction alone renders no test frame: D4R_GPU_ARCH then decides without asking HIP)
    asked = [m for m in (a.models or '').split(',') if m]
    arch = hip_device_only(quiet=bool(asked) and all(m.startswith('rr-') for m in asked))
    models = own_rr_models(asked, arch) if a.models is not None else list(gpu_models(arch))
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
            fail(f'Ray Reconstruction models need nvngx_dlssd.dll 310.9.16 in {runtime} (run install.ps1)')
    dll = runtime / 'nvngx_dlss.dll'
    if sr_models:
        if not dll.is_file() or sha256(dll) != DLSS_SHA256:
            fail(f'Super Resolution models need nvngx_dlss.dll 310.9.16 in {runtime} (run install.ps1)')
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

    cache_home = Path(os.environ.get('D4R_HOME') or os.environ.get('D4R_CACHE_DIR')
                      or Path(os.environ.get('LOCALAPPDATA', tempfile.gettempdir())) / 'd4r')
    root = Path(os.environ.get('D4R_MODEL_LOG_DIR') or cache_home / 'model-builds')
    root.mkdir(parents=True, exist_ok=True)
    prune_old_builds(root, keep=2)
    work = Path(tempfile.mkdtemp(prefix='build.', dir=root))
    b = Builder(runtime, kit, work, a.timeout, engine_dir=a.output_engine, keep=a.keep)
    if a.rr_fold:
        if not any(a.rr_fold.glob('*.npz')):
            fail(f'--rr-fold {a.rr_fold}: no fitted stages in it')
        b.rr_fold = a.rr_fold.resolve()
    b.arch = arch
    b.total = len(models)
    failed = False
    try:
        if rr_models:
            print(f'Building the Ray Reconstruction models ({", ".join(rr_models)}) from nvngx_dlssd.dll...', flush=True)
            if any(m.startswith('rr-f') for m in rr_models):
                b.together([lambda: b.python('ptx-rr.log', kit / 'kernels' / 'tools' / 'extract_dlss_ptx.py',
                                             runtime / 'nvngx_dlssd.dll', work / 'ptx-rr')])
            b.together(b.rr_lanes(rr_models))
        if sr_models:
            print(f'Building the Super Resolution models ({", ".join(sr_models)}) from what NGX uploads...', flush=True)
            (work / 'app').mkdir()
            shutil.copy2(kit / 'bin' / 'vulkan_dlss_harness.exe', work / 'app')
            if any(m.removesuffix('-ldr') in ('k', 'l', 'm') for m in sr_models) and stub_network(arch):
                b.together([lambda: b.python('stubs.log', b.tools, 'stub-ptx', dll, work / 'stubs')])
                b.stubs = work / 'stubs'
                print(f'  {arch}: the network layers run as empty kernels in the test frames', flush=True)
            # the GPU's part first and by itself; a frame that fails still leaves the models of the good ones
            rendered = []
            try:
                b.together([lambda: b.frames(list(dict.fromkeys(m.removesuffix('-ldr') for m in sr_models)), rendered)])
            except SystemExit:
                if not rendered:
                    raise
                failed = True
            b.together([lambda name=name: b.sr_prepare(name) for name in rendered])
            b.together([lambda name=name: b.sr(name) for name in sr_models if name.removesuffix('-ldr') in rendered])
        if failed:
            fail('a test frame failed (above); the other models are built')
    except BaseException:
        print(f'build-engine-models: failed build and captures preserved at {work}', file=sys.stderr)
        raise
    if b.timings:
        print(f'Model build time: {b.summary()} (every step: {work / "timings.txt"})')
    if not a.keep:   # the steps' logs and timings.txt stay
        for leftover in work.iterdir():
            if leftover.is_dir():
                shutil.rmtree(leftover, ignore_errors=True)
    print(f'Model build diagnostics: {work}')
    print(f'Engine models are in {b.engine_dir}.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
