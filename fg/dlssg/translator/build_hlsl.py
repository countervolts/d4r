#!/usr/bin/env python3
"""build_hlsl.py CACHE: the DXIL route's kernel sources, for native Windows (cubin_d3d12.cpp, [Host] Route=dxil).

Converts every translated kernel of the cache (CACHE/kernels/<module>/<entry>[.fa][.hw][.t1].comp, the files the
Vulkan route compiles) with glsl2hlsl.py into CACHE/hlsl/<module8>_<entry>[.fa][.hw].hlsl, next to the runtime it
includes (rt.hlsl, rt_smem.hlsli, ags_wmma.hlsli copied into CACHE/hlsl). A T1 file replaces the translated one of its
variant, as in the Vulkan cache. The host compiles each source per block shape (dxc.exe), at the end of the setup or in
the background of a game, and keeps the DXIL in CACHE/dxil. The generated sources derive from the translated kernels: they stay in the local cache.
A T1 kernel that uses more of GLSL than the converter knows falls back to the plain translation of the same kernel when
that has the same dispatch. A kernel that does not convert is listed in CACHE/hlsl/failed.txt (with the T1 kernels that
fell back) and keeps the Vulkan route. With dxc on PATH (the installer's), rdna3_sweep.py's kernels are compiled at once.
"""
import glob
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import glsl2hlsl  # noqa: E402
import rdna3_opt  # noqa: E402
import rdna4_opt  # noqa: E402

# ags_wmma.hlsli: beside this script in the release (scripts/package_release_windows.sh), the engine's in the repository
AGS_WMMA = os.path.join(HERE, 'ags_wmma.hlsli')
if not os.path.exists(AGS_WMMA):
    AGS_WMMA = os.path.join(HERE, '..', '..', '..', 'engine', 'd3d12', 'ags_wmma.hlsli')
# NVX_HLSL_FAST=1: rt.hlsl's NVX_RDNA4_FAST path (faster on RDNA 4, not exact; see rt.hlsl)
FAST = os.environ.get('NVX_HLSL_FAST') == '1'
# rdna4_opt.py's kernel transforms on a gfx12 cache (CACHE/arch, dlssg_setup.py); NVX_HLSL_RDNA4_OPT=0 skips them
RDNA4_OPT = os.environ.get('NVX_HLSL_RDNA4_OPT', '1') != '0'
# rdna3_opt.py's Full kernel transforms on a gfx11 cache; NVX_HLSL_RDNA3_OPT=0 skips them
RDNA3_OPT = os.environ.get('NVX_HLSL_RDNA3_OPT', '1') != '0'
RUNTIME = [os.path.join(HERE, 'rt.hlsl'), os.path.join(HERE, 'rt_smem.hlsli'), os.path.join(HERE, 'wmma_emul.hlsli'),
           AGS_WMMA]


# t1/pipe_packed.py's kernels hand images on in a layout of their own: as T1 kernels they convert together, or none of them
# has HLSL and the Vulkan route runs all three. The plain translation of one beside the others would read the wrong layout.
# The first is the mark of the set: no other T1 file replaces it (RDNA4 has T1 kernels of its own for the other two:
# RDNA4_IMAGES).
PACKED = ('76f335da_Kernel_BlendCandidatesFused', '6d656fea_Kernel_OutputPull', '940f071f_Kernel_OutputPushFine')

# RDNA4's own T1 image passes that are faster here than their plain translation with rdna4_opt.py's changes, and the lanes of
# a wave they run in (RX 9070 XT, 310.9.16 Full at 1440p, us per generated frame at 4x: 940f071f 64 -> 12, 7185c71d 17 -> 13,
# 6d656fea 139 -> 136). 7947c805's T1 kernel is slower than its plain translation and keeps the fallback. Not taken from RDNA 3:
# its motion splat (slower here) and its packed images (0.9% of the frame, these three 6%).
RDNA4_IMAGES = {'940f071f_Kernel_OutputPushFine': 64, '7185c71d_Kernel_Prev2CurrUnpackPull': 64, '6d656fea_Kernel_OutputPull': 64}
if not RDNA4_OPT or os.environ.get('NVX_T1_WIN_IMAGES') == '0':
    RDNA4_IMAGES = {}


def plain_translation(directory, entry, variant):
    """the plain (T0) source of a T1 kernel, or None: only when the T1 kernel keeps the plain kernel's dispatch, which
    the host takes from the T1 kernel's .meta"""
    base = os.path.join(directory, entry)
    metas = [base + '.meta'] + ([base + '.fa.meta'] if variant.startswith('.fa') else [])
    for meta in metas:
        if os.path.exists(meta) and any(l.split()[:1] in (['t1_block'], ['t1_grid'], ['t1_fixed'])
                                        for l in open(meta, encoding='utf-8')):
            return None
    source = base + variant + '.comp'
    return open(source, encoding='utf-8').read() if os.path.exists(source) else None


def precompile(out, dxil, dxc, workers=4):
    """Compile the kernels that state their own group (// t1_block: rdna3_sweep.py) as the host would on their first use, with
    its file names and flags (cubin_d3d12.cpp dxPso): they take dxc seconds, which a game would stand still for. A kernel that
    fails here is left to the host. -> (compiled, failed)"""
    def one(source):
        with open(source, encoding='utf-8') as f:
            lines = [next(f, '') for _ in range(2)]
        if not (lines[0].startswith('// dxc: ') and lines[1].startswith('// t1_block ')):
            return None
        block = lines[1].split()[2:5]
        target = os.path.join(dxil, '%s.%s.dxil' % (os.path.basename(source)[:-5], 'x'.join(block)))
        defs = ['-DNVX_B%s=%s' % (axis, n) for axis, n in zip('XYZ', block)]
        r = subprocess.run([dxc, '-nologo', *lines[0].split()[2:], *defs, '-I', out, '-Fo', target + '.tmp', source],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode == 0:
            os.replace(target + '.tmp', target)
        elif os.path.exists(target + '.tmp'):
            os.remove(target + '.tmp')
        return r.returncode == 0
    os.makedirs(dxil, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        done = list(pool.map(one, sorted(glob.glob(os.path.join(out, '*.hlsl')))))
    return done.count(True), done.count(False)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cache = sys.argv[1]
    out = os.path.join(cache, 'hlsl')
    os.makedirs(out, exist_ok=True)
    for f in RUNTIME:
        shutil.copy(f, out)
    ok, failed, fell_back = 0, [], []
    arch_file = os.path.join(cache, 'arch')
    arch = open(arch_file, encoding='utf-8').read().strip() if os.path.exists(arch_file) else ''
    gfx12, gfx11 = arch == 'gfx12', arch == 'gfx11'
    opt_applied, opt_missed = [], []
    packed_set = bool(glob.glob(os.path.join(cache, 'kernels', PACKED[0][:8] + '*', PACKED[0][9:] + '.t1.comp')))
    packed_failed = False
    for d in sorted(glob.glob(os.path.join(cache, 'kernels', '*', ''))):
        module = os.path.basename(os.path.dirname(d))
        for f in sorted(glob.glob(d + '*.comp')):
            b = os.path.basename(f)
            entry = b.split('.')[0]
            parts = b.split('.')[1:-1]
            variant = ''.join('.' + p for p in parts if p in ('fa', 'hw'))
            if 't1' not in parts and os.path.exists(os.path.join(d, entry + variant + '.t1.comp')):
                continue
            name = '%s_%s%s' % (module[:8], entry, variant)
            # (t1_apply.py writes a T1 kernel's texture-unit variant without the t1 in its name)
            t1 = 't1' in parts or os.path.exists(os.path.join(d, entry + '.t1.comp'))
            packed = packed_set and name.startswith(PACKED)
            lanes4 = RDNA4_IMAGES.get(name) if gfx12 and t1 else None
            try:
                text, flags, modes = glsl2hlsl.convert(open(f, encoding='utf-8').read(), lanes=bool((gfx11 or lanes4) and t1))
                if lanes4:
                    text = '#undef NVX_WAVE\n#define NVX_WAVE %d\n%s' % (lanes4, text)
            except glsl2hlsl.Err as e:
                lanes4 = None
                plain = plain_translation(d, entry, variant) if 't1' in parts and not packed else None
                packed_failed |= packed
                try:
                    if plain is None:
                        raise e
                    text, flags, modes = glsl2hlsl.convert(plain)
                except glsl2hlsl.Err as e2:
                    failed.append('%s: %s' % (name, e2))
                    continue
                # the plain kernel is written for 32 lanes, whatever the T1 kernel's meta says
                text = '#undef NVX_WAVE\n#define NVX_WAVE 32\n' + text
                fell_back.append('%s: %s' % (name, e))
            # the dxc flags the kernel's float modes need, for the host (first line)
            if FAST:
                flags = flags + ['-DNVX_RDNA4_FAST']
            if (gfx11 and RDNA3_OPT) or (gfx12 and RDNA4_OPT):
                flags = flags + ['-DNVX_OFF32'] + (['-DNVX_AGS_F16'] if gfx12 else [])
            source = '// dxc: %s\n%s' % (' '.join(flags), text)
            if gfx12 and RDNA4_OPT:
                # (its changes are for the plain translation, not for a pass of RDNA4_IMAGES)
                optimized, missed = (source, None) if lanes4 else rdna4_opt.apply(name, source, FAST)
                if missed:
                    opt_missed.append('%s: %s' % (name, missed))
                elif optimized != source:
                    opt_applied.append(name)
                source = optimized
            if gfx11 and RDNA3_OPT:
                optimized, missed = rdna3_opt.apply(name, source)
                if missed:
                    opt_missed.append('%s: %s' % (name, missed))
                elif optimized != source:
                    opt_applied.append(name)
                source = optimized
            open(os.path.join(out, name + '.hlsl'), 'w', encoding='utf-8', newline='\n').write(source)
            ok += 1
    if packed_failed:
        for name in PACKED:
            for f in glob.glob(os.path.join(out, name + '*.hlsl')):
                os.remove(f)
        failed.append('t1/pipe_packed.py: not all of its kernels converted: all three on the Vulkan route')
    open(os.path.join(out, 'failed.txt'), 'w', encoding='utf-8', newline='\n').write(
        '\n'.join(failed + ['plain translation used for ' + f for f in fell_back]) + '\n')
    if (gfx12 and RDNA4_OPT) or (gfx11 and RDNA3_OPT):
        # which RDNA 4 / RDNA 3 transforms applied, and why the others kept the generated source
        rdna = 'rdna4' if gfx12 else 'rdna3'
        open(os.path.join(out, rdna + '_opt.txt'), 'w', encoding='utf-8', newline='\n').write(
            ''.join('applied %s\n' % n for n in opt_applied) + ''.join('kept %s\n' % m for m in opt_missed))
        print('build_hlsl: RDNA %s transforms on %d kernels, %d kept their source (%s_opt.txt)'
              % (rdna[4], len(opt_applied), len(opt_missed), rdna))
    print('build_hlsl: %d kernel sources in %s, %d not converted, %d T1 kernels as their plain translation (failed.txt)'
          % (ok, out, len(failed), len(fell_back)))
    dxc = shutil.which('dxc')
    if gfx11 and RDNA3_OPT and rdna3_opt.SWEEP and dxc:
        print('build_hlsl: %d kernels compiled ahead, %d left to their first use' % precompile(out, os.path.join(cache, 'dxil'), dxc))


if __name__ == '__main__':
    main()
