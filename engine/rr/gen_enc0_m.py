#!/usr/bin/env python3
"""Generate engine/rr/enc0_m.comp's source: encoder 0 with ptx2rr.py's translation of NVIDIA's per-pixel feature gather
(run by wave 0, as NVIDIA runs it in one warp) and the native rest (engine/rr/enc0_m_decl.glsl, enc0_m_tail.glsl).

usage: gen_enc0_m.py ENC0.generated.comp OUT.comp [--gather | --gather-hip | --wave64]

--gather: the feature gather alone (enc0_g.spv, for vkhip's encoder 0: kernels/rr/build_vkhip.sh), which writes sh to
the scratch after the arena, window i (row-major) at the arena's end - (i + 1) x 4000 bytes (engine/runtime.h
RGatherBytes)
--gather-hip: only the translated gather, then each window's shared buffer sh (1000 words: the noise grid, then the two
feature planes) to the binding after the stage's last (23 for preset D) at word 1000 x (window), for engine/rr/hip/rr_enc0.hip's native
rest (vkhip).
--wave64: the gather and the native rest (swin_x.comp, SX 2) on one 64-lane wave: its two 32-lane halves are NVIDIA's
warp at steps 0 and 1 of the pixel loop, the first half also runs step 2 and the corners

The translation's main is cut at its first workgroup barrier: by then the 10 x 10 pixels' features and the noise grid
are in its shared buffer sh and the state surfaces 304 / 1016 are written. Model data derived from the user's DLL is in
the translated part; do not commit the output.
"""
import re
import sys
from pathlib import Path


GATHER_TAIL = '''    memoryBarrierShared(); barrier();
    {   // sh (noise grid, feature planes) to this window's scratch
        const uint at = arena.w.length() - (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x + 1u) * 1000u;
        for (uint i = gl_LocalInvocationIndex; i < 1000u; i += 128u) arena.w[at + i] = sh[i];
    }
'''


def main():
    src, out = sys.argv[1:3]
    gather = '--gather' in sys.argv[3:]
    gather_hip = '--gather-hip' in sys.argv[3:]
    lines = open(src).read().split('\n')
    m = next(i for i, l in enumerate(lines) if l.startswith('void main()'))
    head = '\n'.join(lines[:m]).replace('layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;',
                                         'layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;')
    body = lines[m + 2:]
    first = next(i for i, l in enumerate(body) if not re.match(r'    (precise |bool |uint64_t |float |uint |int )', l))
    bar = next(i for i, l in enumerate(body) if l.strip() == 'memoryBarrierShared(); barrier();')
    decls, prologue = body[:first], body[first:bar]
    # NVIDIA's warp gathers the 96 key pixels in a loop of three 32-pixel steps, then the four corners: the steps go to
    # waves 0-2 (the setup before the loop runs in every wave, the corners in wave 0)
    do_ = next(i for i, l in enumerate(prologue) if l.strip() == 'do')
    end = next(i for i, l in enumerate(prologue) if l.strip().startswith('} while (again_'))
    loop = '\n'.join(prologue[do_ - 1:end + 1])
    inc = re.search(r'(r\d+) = uint\((r\d+) \+ 32u\);\n\s+(p\d+) = \(\1 < 96u\);', loop)
    counter = inc.group(1)
    loop = loop.replace(inc.group(0), inc.group(0).replace('+ 32u', '+ 96u'))
    pre = [l.replace(f'{counter} = uint(0u);', f'{counter} = uint(32u * gl_SubgroupID);') for l in prologue[:do_ - 1]]
    post = prologue[end + 1:]
    head = head.replace('shared uint mms[384];', 'shared uint mms[384 * 4];')
    if '--wave64' in sys.argv[3:]:
        head = '\n'.join(lines[:m]).replace('layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;',
                                            'layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;')
        pre = [l.replace('gl_SubgroupID', '(gl_LocalInvocationIndex >> 5u)') for l in pre]
        loop = loop.replace('+ 96u);', '+ 64u);', 1)
        x = (Path(__file__).resolve().parent / 'swin_x.comp').read_text().split('\n', 1)[1]
        decl, _, body = re.split(r'\nvoid main\(\)(.*)\n', x)
        text = (head + '\n#define SX 2\n' + decl + '\nvoid main()\n{\n' + '\n'.join(decls) +
                '\n    // the translated feature gather (NVIDIA\'s one warp on each half of the wave)\n' +
                '\n'.join(pre) + '\n' + loop + '\n    if (gl_LocalInvocationIndex < 32u) {\n' + '\n'.join(post) +
                '\n    }\n    WAVE_SYNC\n' + body + '}\n')
    elif gather_hip:
        # after the stage's buffers, textures and surfaces, as engine/runtime_rr.inc binds it (23 for preset D; preset
        # E's encoder 0 has five more textures and one more surface: 29)
        binding = 1 + max(int(b) for b in re.findall(r'layout\(set = 0, binding = (\d+)', head))
        decl = f'layout(set = 0, binding = {binding}, std430) writeonly buffer GatherOut {{ uint g[]; }} gout;\n'
        tail = ('    memoryBarrierShared(); barrier();\n'
                '    {   // the window\'s sh to the gather buffer\n'
                '        const uint win = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;\n'
                '        for (uint i = gl_LocalInvocationIndex; i < 1000u; i += 128u) gout.g[win * 1000u + i] = sh[i];\n'
                '    }\n')
        text = (head + '\n' + decl + '\nvoid main()\n{\n' + '\n'.join(decls) +
                '\n    // the translated feature gather (NVIDIA\'s one warp, its pixel loop split over the waves)\n' +
                '\n'.join(pre) + '\n    if (gl_SubgroupID < 3u) {\n' + loop + '\n    }\n    if (gl_SubgroupID == 0u) {\n' +
                '\n'.join(post) + '\n    }\n' + tail + '}\n')
    else:
        text = (head + '\n#extension GL_GOOGLE_include_directive : require\n#include "enc0_m_decl.glsl"\n\nvoid main()\n{\n' +
                '\n'.join(decls) + '\n    // the translated feature gather (NVIDIA\'s one warp, its pixel loop split over the waves)\n' +
                '\n'.join(pre) + '\n    if (gl_SubgroupID < 3u) {\n' + loop + '\n    }\n    if (gl_SubgroupID == 0u) {\n' +
                '\n'.join(post) + '\n    }\n' + (GATHER_TAIL if gather else '#include "enc0_m_tail.glsl"\n') + '}\n')
    open(out, 'w').write(text)
    print(f'{out}: {len(decls)} declaration lines, {len(prologue)} prologue lines')


if __name__ == '__main__':
    main()
