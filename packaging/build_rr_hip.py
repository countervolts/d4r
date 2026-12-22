#!/usr/bin/env python3
"""Builds a preset F RDNA3 model's HIP network, MODEL/hip/rr2_*.hsaco, which the native D3D12 engine runs between its
own stages (d3dhip: engine/d3d12/hip_net_rr.cpp; docs/rr-d3d12-rdna3.md). The Windows builder's port of
kernels/rr/build_vkhip_f.sh's gfx11 route with D4R_RRVK_GFX11_D3DHIP=1: the same preprocessing, translation, compiler
and flags, so the same code objects. --fast: the Speed = fast model (compile_rr2.py D4R_RR_ULTRA=1), whose stages
compile as compile_rr2.py recorded them (native-work/<stage>/defs.json).

usage: build_rr_hip.py MODEL [--fast] [--arch gfx1101] [--rocm DIR] [--jobs N]
       build_rr_hip.py --find-rocm    (prints the HIP compiler folder it would use, or exits 1)
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# a release's kit (tools/models: kernels/, engine/ beside this file) or the repository (packaging/)
ROOT = HERE if (HERE / 'kernels' / 'rr').is_dir() else HERE.parent
KERNELS = ROOT / 'kernels' / 'rr'
ENGINE_RR = ROOT / 'engine' / 'rr'

# every network stage after encoder 0 (build_vkhip_f.sh D4R_RRVK_GFX11_STAGES for d3dhip); the deep stages' phases follow
# no C++ standard library (kernels/rr/hip_freestanding.h): clang would take Visual Studio's, which users seldom have;
# the code objects are the same as with it
FREESTANDING = ['-nostdlibinc', '-nostdinc++', '-D__HIPCC_RTC__', '-include', 'hip_freestanding.h']
EXTRA = os.environ.get('D4R_HIP_FLAGS', '').split()   # (experiments)
STAGES = 'enc1 enc2 enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1 dec2_0 dec2_1 dec1_0 dec1_1 dec0_0 dec0_1'.split()


def clang_in(rocm):
    """the HIP compiler of a ROCm folder: lib/llvm/bin (Linux, the rocm-sdk wheels), or bin (the Windows HIP SDK)"""
    for sub in ('lib/llvm/bin', 'bin'):
        for name in ('clang++.exe', 'clang++'):
            if (Path(rocm) / sub / name).is_file():
                return Path(rocm) / sub / name
    return None


def find_rocm(given=None):
    """the HIP compiler folder: --rocm, D4R_ROCM_DIR, the release's own (tools/models/hip), HIP_PATH (the HIP SDK's
    installer sets it), then the newest C:/Program Files/AMD/ROCm/<version>"""
    candidates = [given, os.environ.get('D4R_ROCM_DIR'), HERE / 'hip', os.environ.get('HIP_PATH')]
    programs = Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'AMD' / 'ROCm'
    if programs.is_dir():
        candidates += sorted(programs.iterdir(), key=lambda p: [int(x) if x.isdigit() else x for x in p.name.split('.')],
                             reverse=True)
    return next((Path(c) for c in candidates if c and clang_in(c)), None)


def wide(weights):
    """the f16 element where the weight file's widened copy starts (engine/rr/widen_weights.py appended it): as
    compile_rr2.py recorded it (the file may carry more copies after that one), else from the file's size"""
    weights = Path(weights)
    defs = weights.parent / 'native-work' / weights.name[len('weights-'):-len('m.bin')] / 'defs.json'
    if defs.is_file():
        for d in json.loads(defs.read_text())['defs']:
            if d.startswith('-DW_WIDE='):
                return int(d[len('-DW_WIDE='):].rstrip('u'))
    t = os.path.getsize(weights)
    return next((n + 511) // 512 * 256 for n in range(t // 3 - 600, t // 3 + 600) if (n + 511) // 512 * 512 + 2 * n == t)


# the exact model's whole stages that other settings run faster (measured per stage on an RX 7700 XT, Windows; the same
# arithmetic, so the same output): the deep levels have few windows and gain from the whole workgroup processor's memory
EXACT_FLAGS = {
    'enc1': ['-mno-cumode', '-mllvm', '-amdgpu-sched-strategy=max-memory-clause'],
    'enc4': ['-mno-cumode'],
    'enc5': ['-mcumode', '-mllvm', '-amdgpu-sched-strategy=max-ilp'],
    'dec4_0': ['-mno-cumode'],
    'dec4_1': ['-mno-cumode', '-mllvm', '-amdgpu-sched-strategy=max-ilp'],
    'dec1_0': ['-mno-cumode'],
}


def stage_flags(stage, fast):
    """build_vkhip_f.sh d3dhipFlags"""
    if fast:
        if stage in ('enc4', 'dec4_1'):
            return ['-mno-cumode']
        if stage == 'enc3':
            return ['-mllvm', '-amdgpu-sched-strategy=max-ilp']
        if stage == 'dec4_0':
            return ['-mllvm', '-amdgpu-sched-strategy=max-memory-clause']
    elif stage in EXACT_FLAGS:
        return EXACT_FLAGS[stage]
    base = stage.rsplit('_p', 1)[0] if stage[-3:-1] == '_p' else stage
    if base in ('enc2', 'enc3', 'enc5', 'dec3_0', 'dec3_1', 'dec2_0', 'dec2_1'):
        return ['-mno-cumode', '-mllvm', '-amdgpu-set-wave-priority']
    if base == 'dec4_0':
        return ['-mllvm', '-amdgpu-sched-strategy=max-ilp']
    image = [] if fast else ['-DGLSL_IMAGE_CONST']   # (glsl_hip_hybrid.h)
    if base == 'dec0_1':
        return ['-DGLSL_IMAGE_TABLE_AT=2048', *image]
    return image if base == 'enc0' else []


def run(cmd, stdout=None):
    result = subprocess.run([str(c) for c in cmd], stdout=stdout, stderr=subprocess.PIPE, text=True)
    if result.returncode:
        raise RuntimeError(f'{Path(str(cmd[0])).name} failed ({result.returncode}): {result.stderr.strip()[-2000:]}')


def build(model, fast, arch, rocm, jobs):
    model = Path(model)
    lines = (model / 'rr.txt').read_text().splitlines()
    if not lines or lines[0] != 'D4RR0002':
        raise SystemExit('preset F model required')
    if 'arithmetic gfx11' not in lines or not any(l.startswith('stage enc0g ') for l in lines):
        raise SystemExit('the gfx11 F model with its gather pass (enc0g) is required (D4R_RR_GFX11=1)')
    if not (model / 'native-work' / 'dec0_0' / 'rr2_stage.h').is_file():
        raise SystemExit('rebuild the F model with compile_rr2.py to retain native-work')
    clang = clang_in(rocm)
    # the folder's own HIP headers, not the HIP SDK's that HIP_PATH points clang at
    os.environ.pop('HIP_PATH', None)
    glslang = next((p for p in (ROOT / 'bin' / 'glslangValidator.exe', shutil.which('glslangValidator'),
                                shutil.which('glslangValidator.exe')) if p and Path(p).is_file()), None)
    if glslang is None:
        raise SystemExit('glslangValidator is missing')
    stages = ['enc0'] + STAGES
    for line in lines:
        f = line.split()
        if f and f[0] in ('phases', 'phasesx'):
            stages += [f'{f[1]}_p{k}' for k in range(1, 6 if f[0] == 'phasesx' else 5)]
    lib = []
    if (rocm / 'lib' / 'llvm' / 'amdgcn' / 'bitcode').is_dir():
        lib.append(f'--rocm-device-lib-path={rocm / "lib" / "llvm" / "amdgcn" / "bitcode"}')
    if os.name == 'nt':
        lib += ['-Xclang', '-fno-cuda-host-device-constexpr']
    out = model / 'hip'
    out.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='d4r-rr-hip-'))

    def one(stage):
        base, phase = stage, []
        if stage[-3:-1] == '_p':
            base, phase = stage[:-3], ['-DRR2_GXW_PARAM', f'-DRR2_PHASE={stage[-1]}']
        inc, src = [f'-I{ENGINE_RR}'], ENGINE_RR / 'rr2_m.comp'
        recorded = model / 'native-work' / base / 'defs.json'
        d = json.loads(recorded.read_text()) if recorded.is_file() else {'defs': []}
        if fast or '-DRR2_WPOS' in d['defs']:   # (or an exact model with the same layouts: compile_rr2.py LAYOUT)
            # without the defines of compile_rr2.py RADV_DEFS, as the D3D12 text (the engine may mix the two)
            defs, inc, src = [x for x in d['defs'] if x not in ('-DRR2_RADV', '-DRR2_TOKP')] + ['-DRR2_HIP', *phase], d['include'], Path(d['source'])
        else:
            widen = ['-DRR_G11_WIDE'] if not phase and stage == 'dec0_0' else []
            defs = ['-DRR_EXACT_CONVERT', '-DRR_GFX11', '-DRR_G11_FAST', *widen, *phase,
                    f'-DW_WIDE={wide(model / f"weights-{base}m.bin")}u']
        hip = tmp / f'rr2_{stage}.hip'
        if stage in ('enc0', 'dec0_1'):   # the hybrid stages (dec0_1's image table in its parameters at byte 2048)
            pre = tmp / f'{stage}_m.preprocessed.comp'
            with open(pre, 'w') as f:
                run([glslang, '-E', *defs, f'-I{model / "native-work" / stage}', *inc,
                     model / 'native-work' / stage / f'{stage}_m.comp'], stdout=f)
            run([sys.executable, KERNELS / 'rr2_hybrid_prep.py', pre, tmp / f'{stage}.comp'])
            run([sys.executable, KERNELS / 'glsl2hip.py', '--rolled=hd,br', '--include=glsl_hip_hybrid.h',
                 tmp / f'{stage}.comp', f'rr2_{stage}', hip])
        else:
            with open(tmp / f'{stage}.comp', 'w') as f:
                run([glslang, '-E', *defs, f'-I{model / "native-work" / base}', *inc, src], stdout=f)
            run([sys.executable, KERNELS / 'glsl2hip.py', '--rolled=hd,br,ks>2', tmp / f'{stage}.comp', f'rr2_{stage}', hip])
        code = tmp / f'rr2_{stage}.hsaco'
        run([clang, '-x', 'hip', f'--offload-arch={arch}', '--offload-device-only', '-O3', '-mcumode', '-DGLSL_GFX11',
             '-fno-hip-fp32-correctly-rounded-divide-sqrt', *stage_flags(stage, fast), f'--rocm-path={rocm}', *lib,
             f'-I{KERNELS}', '-mllvm', '-amdgpu-use-amdgpu-trackers=1', *FREESTANDING, *EXTRA, '--no-gpu-bundle-output', '-o', code, hip])
        return stage, code

    try:
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            built = list(pool.map(one, stages))
        for stage, code in built:
            shutil.copy2(code, out / code.name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f'{model.name}: {len(built)} HIP code objects ({arch}, {clang})')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('model', nargs='?', type=Path)
    ap.add_argument('--fast', action='store_true', help='the Speed = fast model (compile_rr2.py D4R_RR_ULTRA=1)')
    ap.add_argument('--arch', default=os.environ.get('D4R_GPU_ARCH', 'gfx1101'))
    ap.add_argument('--rocm', help='the HIP compiler folder (default: see find_rocm)')
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--find-rocm', action='store_true')
    a = ap.parse_args()
    rocm = find_rocm(a.rocm)
    if a.find_rocm:
        if rocm is None:
            return 1
        print(rocm)
        return 0
    if a.model is None:
        ap.error('MODEL is required')
    if rocm is None:
        raise SystemExit('no HIP compiler (the AMD HIP SDK, D4R_ROCM_DIR or --rocm)')
    build(a.model, a.fast, a.arch, rocm, a.jobs)
    return 0


if __name__ == '__main__':
    sys.exit(main())
