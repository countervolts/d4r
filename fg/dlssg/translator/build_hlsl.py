#!/usr/bin/env python3
"""build_hlsl.py CACHE: the DXIL route's kernel sources, for native Windows (cubin_d3d12.cpp, [Host] Route=dxil).

Converts every translated kernel of the cache (CACHE/kernels/<module>/<entry>[.fa][.hw][.t1].comp, the files the
Vulkan route compiles) with glsl2hlsl.py into CACHE/hlsl/<module8>_<entry>[.fa][.hw].hlsl, next to the runtime it
includes (rt.hlsl, rt_smem.hlsli, ags_wmma.hlsli copied into CACHE/hlsl). A T1 file replaces the translated one of its
variant, as in the Vulkan cache. The host compiles each source per block shape on first use (dxcompiler.dll) and keeps
the DXIL in CACHE/dxil. The generated sources derive from the translated kernels: they stay in the local cache.
A kernel that does not convert is listed in CACHE/hlsl/failed.txt and keeps the Vulkan route.
"""
import glob
import os
import shutil
import sys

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
# rdna4_opt.py's Lite kernel transforms on a gfx12 cache (CACHE/arch, dlssg_setup.py); NVX_HLSL_RDNA4_OPT=0 skips them
RDNA4_OPT = os.environ.get('NVX_HLSL_RDNA4_OPT', '1') != '0'
# rdna3_opt.py's Full kernel transforms on a gfx11 cache; NVX_HLSL_RDNA3_OPT=0 skips them
RDNA3_OPT = os.environ.get('NVX_HLSL_RDNA3_OPT', '1') != '0'
RUNTIME = [os.path.join(HERE, 'rt.hlsl'), os.path.join(HERE, 'rt_smem.hlsli'), os.path.join(HERE, 'wmma_emul.hlsli'),
           AGS_WMMA]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cache = sys.argv[1]
    out = os.path.join(cache, 'hlsl')
    os.makedirs(out, exist_ok=True)
    for f in RUNTIME:
        shutil.copy(f, out)
    ok, failed = 0, []
    arch_file = os.path.join(cache, 'arch')
    arch = open(arch_file, encoding='utf-8').read().strip() if os.path.exists(arch_file) else ''
    gfx12, gfx11 = arch == 'gfx12', arch == 'gfx11'
    opt_applied, opt_missed = [], []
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
            try:
                text, flags, modes = glsl2hlsl.convert(open(f, encoding='utf-8').read())
            except glsl2hlsl.Err as e:
                failed.append('%s: %s' % (name, e))
                continue
            # the dxc flags the kernel's float modes need, for the host (first line)
            if FAST:
                flags = flags + ['-DNVX_RDNA4_FAST']
            if gfx11 and RDNA3_OPT:
                flags = flags + ['-DNVX_OFF32']
            source = '// dxc: %s\n%s' % (' '.join(flags), text)
            if gfx12 and RDNA4_OPT:
                optimized, missed = rdna4_opt.apply(name, source, FAST)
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
    open(os.path.join(out, 'failed.txt'), 'w', encoding='utf-8', newline='\n').write('\n'.join(failed) + '\n')
    if (gfx12 and RDNA4_OPT) or (gfx11 and RDNA3_OPT):
        # which RDNA 4 / RDNA 3 transforms applied, and why the others kept the generated source
        rdna = 'rdna4' if gfx12 else 'rdna3'
        open(os.path.join(out, rdna + '_opt.txt'), 'w', encoding='utf-8', newline='\n').write(
            ''.join('applied %s\n' % n for n in opt_applied) + ''.join('kept %s\n' % m for m in opt_missed))
        print('build_hlsl: RDNA %s transforms on %d kernels, %d kept their source (%s_opt.txt)'
              % (rdna[4], len(opt_applied), len(opt_missed), rdna))
    print('build_hlsl: %d kernel sources in %s, %d not converted (failed.txt)' % (ok, out, len(failed)))


if __name__ == '__main__':
    main()
