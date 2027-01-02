#!/usr/bin/env python3
"""Add native D3D12/AGS shaders to an RR native Vulkan model.

Usage: compile_rr_dxil.py MODEL_DIR [--output DIR] [--dxc DXC] [--d3d12-target windows|vkd3d]
D/E (D4RR0001): the model is built with rr/build_native_model.sh (relaxed gfx12
arithmetic). Reuses its preprocessed sources when supplied by the Linux handoff;
otherwise preprocesses the native stage sources and their generated weight
headers. Private weights and generated code remain in the user's model directory.
F (D4RR0002): the model is built by compile_rr2.py; stages, four-phase shaders
and exposures use preprocessed handoff sources or the generated model sources.
D/E/F use the relaxed arithmetic of rr_hlsl.relaxed_math (quality:
windows-rr-tuning.md).
--d3d12-target vkd3d builds for vkd3d-proton with patches/vkd3d-proton (RADV): the
network stages reach the AGS matrices' scalar registers through AGS element
operations (d3d12/ags_wmma.hlsli D4R_AGS_SCALAR_REGISTERS), same arithmetic.
"""
import argparse
import json
import hashlib
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hlsl_build
from d3d12.rr_hlsl import translate, vectorize_attention_bias

HERE = Path(__file__).resolve().parent
PARAM_BYTES = dict(zip(('enc0','enc1','enc2','enc3','enc4','enc5','dec4','dec3','dec2','dec1','dec0','hkpn'),
                      (1032,144,144,144,144,144,144,144,144,144,152,480)))
# F stages whose translated source is the per-pixel reconstruction: the
# Vulkan build of these is unguarded (no `precise`), so they use the same
# relaxation (engine/rr/compile_rr2.py D4R_RR2_UNGUARDED).
F_UNGUARDED = frozenset(('post', 'down', 'pooled', 'downp'))


def dxil_inputs(hlsl):
    return [hlsl, HERE/'d3d12/rr_wmma.hlsli', HERE/'d3d12/m_wmma.hlsli',
            HERE/'d3d12/ags_wmma.hlsli', HERE/'dialect_hlsl.h']


# dxc runs single-threaded and nothing reads a DXIL before the build ends: the
# compiles are queued on a pool and build() waits for them (D4R_DXC_JOBS).
_POOL = ThreadPoolExecutor(int(os.environ.get('D4R_DXC_JOBS') or os.cpu_count() or 4))
_JOBS = []
_TARGET_DEFINES = []    # build()'s --d3d12-target
# DXC's optimization level: -O2 for both targets. The driver optimizes again: on
# AMD's D3D12 driver -O3 gave bit-identical output and the same GPU time (D, E
# and F within 0.3%, RX 9070 XT) for 18 times the compile (D's dec4 164 s
# against 5 s); for vkd3d-proton (RADV) D's dec3 took more than an hour at -O3
_OPT = ['-O2']
_F_O3_STAGES = frozenset((
    'enc0g', 'enc0', 'dec0_0', 'dec0_1', 'post', 'post_1x', 'down', 'down_1x', 'downp', 'pooled',
    'enc1', 'dec1_0', 'dec1_1',
))


# The D3D12 shaders written for a 64-lane wave (AMD's Windows driver): the network's stages from the weights that
# compile_rr2.py leaves in native-work/<stage>/w64, and the output passes. D4R_RR2_D3D12_WAVE64=0: all stages translated
WAVE64_STAGES = {**{s: 'rr2_x.hlsl' for s in ('enc1', 'enc2', 'dec2_0', 'dec2_1', 'dec1_0', 'dec1_1')},
                 **{s: 'rr2_d.hlsl' for s in ('enc3', 'enc4', 'enc5', 'dec4_0', 'dec4_1', 'dec3_0', 'dec3_1')},
                 **{s: 'rr2_w.hlsl' for s in ('enc0', 'dec0_0', 'dec0_1')}}
WAVE64_HEADERS = ('w64.hlsli', 'rtx_texture.hlsli', 'rr64.hlsli', 'rr2_gather64.hlsli', 'rr2_tail64.hlsli', 'ags_wmma.hlsli', 'm_wmma.hlsli', 'flow.hlsli', 'rows64.hlsli')


def woven(blob, header):
    """A stage's weights with the 16x16 tiles of its matrices (rr2_pack.py's A and T) four by four side by side, for rr64.hlsli's
    T4: a lane's words of four tiles are one load. Every matrix keeps its place; the guide head is read tile by tile."""
    import numpy as np
    words=np.frombuffer(blob,np.uint32).copy()
    for name,at,rows,columns in re.findall(r'#define W_(\w+) (\d+)u\s*// [AT] \((\d+), (\d+)\)',header):
        if name=='WH':continue
        at,size=int(at)//4,int(rows)*int(columns)//4
        if size%256:raise ValueError(f'W_{name}: its tiles do not come in fours')
        words[at:at+size]=words[at:at+size].reshape(-1,4,64).transpose(0,2,1).reshape(-1)
    return words.tobytes()


def compile_wave64(source, output, compiler, name, defs=(), include=None):
    """Queue one of them, skipping an unchanged result."""
    _JOBS.append(_POOL.submit(_compile_wave64, HERE/'d3d12'/source, output, compiler, name, tuple(defs), include))


def _compile_wave64(source, output, compiler, name, defs, include):
    inputs = [source, *(HERE/'d3d12'/h for h in WAVE64_HEADERS)] + ([include/'rr2_stage.h'] if include else [])
    digest = hashlib.sha256(f'cs_6_6|d4r_entry|2021|16bit|O2|wave64|{" ".join(defs)}|'.encode() + b''.join(p.read_bytes() for p in inputs)).hexdigest()
    stamp = output/(name+'.dxil.sha256')
    if stamp.exists() and stamp.read_text()==digest and (output/(name+'.dxil')).exists():
        return
    subprocess.run([compiler,'-nologo','-T','cs_6_6','-E','d4r_entry','-HV','2021','-enable-16bit-types','-O2',
                    *(['-I',str(include)] if include else []),'-I',str(HERE/'d3d12'),*defs,str(source),
                    '-Fo',str(output/(name+'.dxil'))],check=True)
    stamp.write_text(digest)


def compile_dxil(hlsl, output, compiler, wave, name=None, extra_defs=(), opt=None):
    """Queue one HLSL file's compile, skipping an unchanged result (content stamp)."""
    _JOBS.append(_POOL.submit(_compile_dxil, hlsl, output, compiler, wave, name, tuple(extra_defs), opt))


def _compile_dxil(hlsl, output, compiler, wave, name, extra_defs=(), opt=None):
    name = name or hlsl.stem
    # The emitted HLSL already carries the translator's output; the key is its
    # text, the headers and the flags that change code generation (not the
    # Python scripts, whose unrelated edits would rebuild every shader).
    opt_flag = opt or _OPT[0]
    defs = list(_TARGET_DEFINES) + list(extra_defs)
    key = f'cs_6_6|d4r_entry|2021|16bit|{opt_flag[1:]}|M_EXACT=1|wave={wave}|{" ".join(defs)}|'.encode()
    digest = hashlib.sha256(key + b''.join(p.read_bytes() for p in dxil_inputs(hlsl))).hexdigest()
    stamp = output/(name+'.dxil.sha256')
    if stamp.exists() and stamp.read_text()==digest and (output/(name+'.dxil')).exists():
        return
    cmd=[compiler,'-nologo','-T','cs_6_6','-E','d4r_entry','-HV','2021','-enable-16bit-types',opt_flag,
         '-I',str(HERE),'-I',str(HERE/'d3d12'),f'-DD4R_WAVE_SIZE={wave}','-DM_EXACT=1',*defs,
         str(hlsl),'-Fo',str(output/(name+'.dxil'))]
    subprocess.run(cmd,check=True)
    stamp.write_text(digest)


def copy_model(model, lines, f_model=False):
    """The files the runtime reads, for --output pointed elsewhere."""
    needed=set()
    for line in lines:
        f=line.split()
        if not f:continue
        if f[0]=='stage':
            if len(f)>4 and f[4]!='-':needed.add(f[4])
            if f_model and len(f)>5 and f[5]!='-':needed.add(f[5])
        elif f[0]=='template':needed.add(f[2])
    needed.add('rr.txt')
    if (model/'enc0-aux.bin').exists():needed.add('enc0-aux.bin')
    return needed


def wide_offset(path):
    """W_WIDE of a gfx11 native weight file (rr/widen_weights.py appended the widened copy): the original size rounded
    up to 512 bytes, halved; the file is that rounded size plus twice the original."""
    total=Path(path).stat().st_size
    for size in range(max(0,total//3-512),total//3+512):
        base=(size+511)//512*512
        if base+2*size==total:return base//2
    raise ValueError(f'{path}: not a gfx11 (widened) RR weight file')


def build_de(model, output, lines, compiler, gfx11=False):
    """gfx11: an RDNA3 model (build_native_model.sh with D4R_RR_GFX11=1, exact arithmetic): the stages' RR_GFX11
    sources on f16 WMMA (rr_hlsl.translate gfx11), no FP8 instruction anywhere."""
    preset=int(next(l.split()[1] for l in lines if l.startswith('preset ')))
    if preset not in (4,5):raise ValueError('requires RR D or E')
    if output!=model:
        for name in copy_model(model, lines):shutil.copy2(model/name, output/name)
    scratch=[]
    for line in lines:
        f=line.split()
        if not f or f[0]!='stage':continue
        name,shader,wave=f[1],Path(f[2]).stem,int(f[3])
        if name!='hkpn' and shader!=name+'_m':raise ValueError('model must use native network stages')
        pre=model/(shader+'.preprocessed.comp')
        if pre.exists() and not gfx11:source=pre.read_text()
        else:
            work=model/'native-work'/name
            src=(work/'enc0_m.comp') if name=='enc0' else (model/'hkpn.generated.comp') if name=='hkpn' else HERE/'rr'/('dec0_m.comp' if name=='dec0' else 'swin_m.comp')
            defs=['-DRR_EXACT_CONVERT','-DRR_RELAXED=2','-DRR_NATIVE']+(['-DRR_PRESET_D'] if preset==4 else [])
            if gfx11:
                # build_native_model.sh's RDNA3 defines; the output stage (translated) takes RR_GFX11 alone, as
                # compile_rr.py compiles it
                defs=['-DRR_GFX11'] if name=='hkpn' else ['-DRR_EXACT_CONVERT','-DRR_GFX11',f'-DW_WIDE={wide_offset(model/f[4])}u']+(['-DRR_PRESET_D'] if preset==4 else [])
            exe=shutil.which('glslangValidator') or str(Path(os.environ.get('VULKAN_SDK','C:/VulkanSDK/1.4.341.1'))/'Bin/glslangValidator.exe')
            source=subprocess.check_output([exe,'-E',*defs,'-I'+str(work),'-I'+str(HERE/'rr'),str(src)],text=True)
        if gfx11:
            # f16 weights from the widened copy: no transposed FP8 tiles, no attention-bias copy
            if name!='hkpn':
                file=Path(f[4]).stem+'-dx.bin'
                shutil.copy2(model/f[4],output/file)
                scratch.append(f'weights {name} {file}')
            scratch.append(f'loopzero {name} {PARAM_BYTES[name]}')
            translated=translate(source,0,speed=True,loop_zero_offset=PARAM_BYTES[name],precise=name!='hkpn',gfx11=True)
            hlsl=output/(shader+'.hlsl');hlsl.write_text(translated)
            words=int(re.search(r'#define RR_SPILL_WORDS (\d+)',translated)[1])
            if words:scratch.append(f'scratch {name} {words}')
            compile_dxil(hlsl, output, compiler, wave)
            print(f'RR {chr(64+preset)} {name}: HLSL (gfx11)',flush=True)
            continue
        transpose=0
        if name!='hkpn':
            import numpy as np
            blob=(model/f[4]).read_bytes()
            if len(blob)%256:raise ValueError('unaligned RR weight tiles')
            transpose=len(blob)
            tiled=np.frombuffer(blob,np.uint8).reshape(-1,16,16).transpose(0,2,1).copy().tobytes()
            file=Path(f[4]).stem+'-dx.bin'
            scratch.append(f'weights {name} {file}')
        scratch.append(f'loopzero {name} {PARAM_BYTES[name]}')
        # the output stage alone without `precise` (rr_hlsl.relaxed_math)
        translated=translate(source,transpose,speed=True,loop_zero_offset=PARAM_BYTES[name],precise=name!='hkpn')
        if transpose:
            translated,bias=vectorize_attention_bias(translated,blob)
            (output/file).write_bytes(blob+tiled+bias)
        # vkd3d-proton: decoder 0's head and MLP loops unrolled again, as the Vulkan
        # build's are (RADV compiles both; the rolled form is for AMD's D3D12 compiler).
        # RX 9070 XT, RR D 4K: dec0 1930 -> 1873 us; encoder 0's, unrolled, 2357 -> 2408
        if name=='dec0' and '-DD4R_VKD3D=1' in _TARGET_DEFINES:
            translated=re.sub(r'\[loop\] for \(uint (hd|br) = 0u; \1 < \((\d+)u \+ rrB0\.Load\(\d+u\)\); \+\+ \1\)',
                              r'[unroll] for (uint \1 = 0u; \1 < \2u; ++ \1)',translated)
        if name=='enc0' and not gfx11:
            from d3d12 import rr2_native_opt, rr2_pixel_opt
            translated,_=rr2_native_opt.half_bits_roundtrip(translated)
            translated=rr2_pixel_opt.optimize(translated,'enc0',exact_only=True)
        hlsl=output/(shader+'.hlsl');hlsl.write_text(translated)
        words=int(re.search(r'#define RR_SPILL_WORDS (\d+)',hlsl.read_text())[1])
        if words:scratch.append(f'scratch {name} {words}')
        compile_dxil(hlsl, output, compiler, wave)
        print(f'RR {chr(64+preset)} {name}: HLSL',flush=True)
    if gfx11 and (model/'enc0.generated.comp').is_file() and (model/'native-work'/'enc0').is_dir():
        # encoder 0's translated feature gather alone (gen_enc0_m.py --gather-hip: each window's 1000 words to binding
        # 23), for d3dhip's encoder 0 on HIP (engine/rr/hip/rr_enc0.hip): the runtime takes it when the file is there
        work=model/'native-work'/'enc0'
        gather=work/'enc0_gather.comp'
        subprocess.run([sys.executable,str(HERE/'rr'/'gen_enc0_m.py'),str(model/'enc0.generated.comp'),str(gather),'--gather-hip'],
                       check=True,stdout=subprocess.DEVNULL)
        enc0=next(l.split() for l in lines if l.startswith('stage enc0 '))
        defs=['-DRR_EXACT_CONVERT','-DRR_GFX11',f'-DW_WIDE={wide_offset(model/enc0[4])}u']+(['-DRR_PRESET_D'] if preset==4 else [])
        exe=shutil.which('glslangValidator') or str(Path(os.environ.get('VULKAN_SDK','C:/VulkanSDK/1.4.341.1'))/'Bin/glslangValidator.exe')
        source=subprocess.check_output([exe,'-E',*defs,'-I'+str(work),'-I'+str(HERE/'rr'),str(gather)],text=True)
        hlsl=output/'enc0g.hlsl'
        # param_groups: its records' window index needs the dispatch grid (D3D12 has no gl_NumWorkGroups)
        hlsl.write_text(translate(source,0,speed=True,loop_zero_offset=PARAM_BYTES['enc0'],precise=True,param_groups=1,gfx11=True))
        compile_dxil(hlsl, output, compiler, int(enc0[3]))
        print(f'RR {chr(64+preset)} enc0g: HLSL (gfx11, the gather for encoder 0 on HIP)',flush=True)
    for p in (0,1):hlsl_build.build(HERE/'exposure_k.comp',output/f'exposure_rr{p}.dxil',[f'PASS={p}','MODE=2'],dxc=compiler)
    # gfx11: the runtime accepts the model's `arithmetic gfx11` only with this line (shaders built for it)
    (output/'rr-d3d12.txt').write_text('D4RRDX01\n'+('arithmetic gfx11\n' if gfx11 else '')+'\n'.join(scratch)+'\n',newline='\n')
    (output/'rr-d3d12.json').write_text(json.dumps({'preset':preset,'arithmetic':('gfx11 exact' if os.environ.get('D4R_RR_GFX11_EXACT')=='1' else 'gfx11 relaxed') if gfx11 else 'gfx12 relaxed','builder':'compile_rr_dxil.py','shader_model':'6.6'},indent=2)+'\n')


def glslang_path():
    return shutil.which('glslangValidator') or str(Path(os.environ.get('VULKAN_SDK','C:/VulkanSDK/1.4.341.1'))/'Bin/glslangValidator.exe')


def _f_exact():
    """True when F_EXACT=1 (or legacy D4R_TMP_EXACT_F) selects exact NVIDIA arithmetic for preset F."""
    return os.environ.get('F_EXACT') == '1' or bool(os.environ.get('D4R_TMP_EXACT_F'))


def preprocess_f(model, stem, stage, phase=None):
    """Preprocess a fresh compile_rr2.py model (no handoff preprocessed source).

    Uses the stage's build.json when its recorded paths exist, otherwise the
    same definitions/includes and sources compile_rr2.py uses: the native
    rr2_m.comp/rr2_w.comp plus native-work/rr2_stage.h, the hybrid generated
    enc0/dec0_1/enc0g sources, or a generated output-pass source.
    """
    exe=glslang_path()
    exact=_f_exact()
    use_dec0_4w = (stage == 'dec0_0' and '-DD4R_VKD3D=1' not in _TARGET_DEFINES
                   and os.environ.get('D4R_DEC0_1WAVE') != '1')
    build=model/(stem+'.build.json')
    if build.is_file() and not exact and not use_dec0_4w:
        try:
            cmd=json.loads(build.read_text()).get('preprocess')
            if cmd:
                cmd=list(cmd);cmd[0]=exe
                sources=[a for a in cmd if not a.startswith('-') and a.endswith('.comp')]
                if sources and all(Path(a).is_file() for a in sources):
                    return subprocess.check_output(cmd,text=True)
        except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError):
            pass
    work=model/'native-work'/('enc0' if stage=='enc0g' else stage)
    defs=['-DRR_EXACT_CONVERT'] if exact else ['-DRR_EXACT_CONVERT','-DRR_RELAXED=2','-DRR_NATIVE']
    includes=[]
    if stage=='enc0' and (work/'enc0_m.comp').is_file():
        source=work/'enc0_m.comp';includes=[work,HERE/'rr']
    elif stage=='enc0g' and (work/'enc0_g.comp').is_file():
        source=work/'enc0_g.comp';includes=[work,HERE/'rr']
    elif stage=='dec0_1' and (work/'dec0_1_m.comp').is_file():
        source=work/'dec0_1_m.comp';includes=[work,HERE/'rr']
    elif (work/'rr2_stage.h').is_file():
        # Windows D3D12 uses 4-wave rr2_m.comp on dec0_0 (V=93, LDS=8192, 16w/SIMD,
        # inf dB bit-exact, -143 us vs 1-wave rr2_w.comp); vkd3d keeps rr2_w.comp.
        source=HERE/'rr'/'rr2_m.comp'
        if phase:defs.append(f'-DRR2_PHASE={phase}')
        elif stage=='dec0_0' and not exact and not use_dec0_4w:source=HERE/'rr'/'rr2_w.comp'
        includes=[work,HERE/'rr']
    elif (model/(stage+'.generated.comp')).is_file():
        source=model/(stage+'.generated.comp');defs=[]
    else:
        raise ValueError(f'cannot preprocess F stage {stage} ({stem}): no handoff source, build.json, native-work or generated source')
    return subprocess.check_output([exe,'-E',*defs,*[f'-I{p}' for p in includes],str(source)],text=True)


def exposure_f_source(model, p):
    pre=model/f'exposure_f{p}.preprocessed.comp'
    if pre.is_file():return pre.read_text()
    return subprocess.check_output([glslang_path(),'-E',f'-DPASS={p}',str(HERE/'rr'/'exposure_f.comp')],text=True)


# exposure_f.comp PASS 2's 64-bit atomics on the block sums (u2), which rr_hlsl.translate leaves as GLSL calls: the
# relaxed ones as plain interlocked operations, the count's acquire-release with a device memory barrier either side
_EXPOSURE_ATOMICS = '''uint64_t rrAtomicAdd64(RWByteAddressBuffer b, uint at, uint64_t v) { uint64_t o; b.InterlockedAdd64(at, v, o); return o; }
uint64_t rrAtomicAdd64AcqRel(RWByteAddressBuffer b, uint at, uint64_t v)
{
    DeviceMemoryBarrier();
    uint64_t o;
    b.InterlockedAdd64(at, v, o);
    DeviceMemoryBarrier();
    return o;
}
uint64_t rrAtomicExchange64(RWByteAddressBuffer b, uint at, uint64_t v) { uint64_t o; b.InterlockedExchange64(at, v, o); return o; }
'''


def exposure_one_pass(source):
    def atomic(m):
        op='Add' if m[1]=='atomicAdd' else 'Exchange'
        order='AcqRel' if m[5]=='gl_SemanticsAcquireRelease' else ''
        return f'rrAtomic{op}64{order}(rrB{m[2]}, {int(m[3])*8}u, {m[4]})'
    source,n=re.subn(r'(atomicAdd|atomicExchange)\(rrB(\d+)\.Load<uint64_t>\(\((\d+)\) \* 8u\), ([^,]+), gl_ScopeDevice, [^,]+, (gl_Semantics\w+)\)',atomic,source)
    if n!=4 or 'atomic' in source.replace('rrAtomic',''):raise ValueError('unexpected exposure_f PASS 2 atomics')
    return source.replace('void main()',_EXPOSURE_ATOMICS+'void main()',1)


# The network stages that need no barrier before them (enc1 to dec1_1, as runtime_rr2.inc's R2ChainMask) and encoder 0, which
# they start on: each also as <shader>_chain.dxil, whose windows wait for the previous stage's (d3d12/flow.hlsli).
# rr-d3d12-chain.txt: "STAGE FILE BYTE", the flow words' place in the parameter block. D4R_RR2_CHAIN=0: none
CHAIN_STAGES=('enc0','enc1','enc2','enc3','enc4','enc5','dec4_0','dec4_1','dec3_0','dec3_1','dec2_0','dec2_1','dec1_0','dec1_1')


def chain_source(source, at):
    arena='RWByteAddressBuffer rrB2 : register(u2);\n'
    origin=re.compile(r'( *const int x0 = 8 \* int\(.*\) - int\(shift & 0xffffu\), y0 = 8 \* int\(.*\) - int\(shift >> 16u\);\n)')
    tail='\n#define D4R_HLSL_INIT_CALL'
    end=source.rfind('}',0,source.find(tail))
    if source.count(arena)!=1 or len(origin.findall(source))!=1 or source.count('\nvoid main()')!=1 or source.count(tail)!=1:
        raise ValueError('unexpected RR F stage source')
    source=source[:end]+'    flowSignal(gl_LocalInvocationIndex, flowWindow);\n'+source[end:]
    source=origin.sub(lambda m:m[1]+'    flowWindow = uint2(int2(x0, y0) + int2(shift & 0xffffu, shift >> 16u)) / 8u;   // (not always the group)\n    flowWait(gl_LocalInvocationIndex, x0, y0);\n',source)
    return source.replace(arena,'globallycoherent '+arena+f"""#define FLOW_FLAGS rrB2
#define FLOW_WORD(i) rrB0.Load({at}u + 4u * (i))
#define FLOW_W int(rrB0.Load(0u))
#define FLOW_H int(rrB0.Load(4u))
#include "flow.hlsli"
static uint2 flowWindow;
""")


def within_render_size(glsl_text):
    """The particle layer and its opacity (the downsampler's textures 208 and 224) are read between texels, at positions that are
    parts of the render size (arguments 96 and 100, less one). A game's picture can be larger, with the frame in its first texels:
    Unreal Engine pads its targets."""
    text,found=re.subn(r'textureLod\(T(208|224), (vec2\(\w+, \w+\)), \w+\)',r'layer\1(\2)',glsl_text)
    after=re.search(r'^uint PARAM32\(uint o\).*\n',text,re.M)
    if found!=3 or not after:raise ValueError('the downsampler with a particle layer reads its textures 208 and 224 in another way than expected')
    return text[:after.end()]+''.join(
        f'vec4 layer{t}(vec2 uv) {{ const vec2 used = vec2(ivec2(PARAM32(96u), PARAM32(100u)) + 1), whole = vec2(textureSize(T{t}, 0)); '
        f'return textureLod(T{t}, used.x == whole.x && used.y == whole.y ? uv : min(uv * used, used - 0.5) / whole, 0.0); }}\n' for t in (208,224))+text[after.end():]


def build_f(model, output, lines, compiler):
    import numpy as np
    from d3d12 import rr2_native_opt, rr2_pixel_opt
    f_exact = _f_exact()
    f_exact_unopt = os.environ.get('F_EXACT_UNOPT') == '1'
    fast_approx = os.environ.get('D4R_F_FAST_APPROX') == '1'
    strict_clamp = os.environ.get('D4R_F_STRICT_CLAMP') == '1'
    safe_quant_none = os.environ.get('D4R_F_SAFE_QUANT_NONE') == '1' or (not f_exact and not strict_clamp)
    unclamped_fp8 = os.environ.get('D4R_F_UNCLAMPED_FP8') == '1'
    if (fast_approx or os.environ.get('D4R_F_SAFE_QUANT_NONE') == '1' or unclamped_fp8) and f_exact:
        raise ValueError('D4R_F_FAST_APPROX / D4R_F_SAFE_QUANT_NONE / D4R_F_UNCLAMPED_FP8 cannot be combined with F_EXACT=1')
    softmax_mode = os.environ.get('D4R_F_SOFTMAX_MODE', 'lut')
    # Unless F_EXACT=1 or D4R_F_STRICT_CLAMP=1, RR_QUANT_NONE=1 removes per-element FP8 clamp(-448, 448)
    # across the 16 downstream network stages while keeping enc0g clamped (RR_QUANT_CLAMPONLY=1).
    # Verified 100% inf dB on finite/HDR inputs and 0 non-finite outputs on STRESS_EDGE.
    approx_unclamped_stages = frozenset(('enc0', 'enc1', 'enc2', 'enc3', 'enc4', 'enc5',
                                         'dec4_0', 'dec4_1', 'dec3_0', 'dec3_1', 'dec2_0', 'dec2_1',
                                         'dec1_0', 'dec1_1', 'dec0_0', 'dec0_1'))
    net_extra = ('-DRR_QUANT_NONE=1',) if unclamped_fp8 else ()
    # Verified bit-exact (inf dB) on Windows D3D12: scalar AGS v_cvt_f16_f32 avoids Matrix16
    # register/fence overhead on post/down/pooled/enc0g/enc0 (enc0g VGPRs 109->96 = 16w/SIMD).
    ags_scalar_stages = frozenset(('post', 'downp', 'down', 'pooled', 'enc0g', 'enc0'))
    is_win = '-DD4R_VKD3D=1' not in _TARGET_DEFINES
    def optimize(source,stage,layer=False):
        if f_exact and f_exact_unopt:
            return source
        if stage!='enc0g' and stage not in F_UNGUARDED:
            source=rr2_native_opt.optimize(source,stage,exact_only=f_exact)
            if fast_approx:
                source,_=rr2_native_opt.fast_approx_f16_fma(source,stage)
                if softmax_mode in ('cubic', 'exp2'):
                    source,_=rr2_native_opt.fast_approx_softmax_alu(source,stage,mode=softmax_mode)
        if stage in ('enc0','dec0_1','enc0g') or stage in F_UNGUARDED:
            source=rr2_pixel_opt.optimize(source,stage,exact_only=f_exact,fast_approx=fast_approx,layer=layer)
            if is_win and stage in ags_scalar_stages and not f_exact:
                # D3D12 flushes f32 denorms to zero in hardware; verified bit-exact (inf dB)
                source = source.replace(
                    'float lg2_ftz(float x) { return log2(abs(x) < 1.17549435e-38 ? 0.0 : x); }',
                    'float lg2_ftz(float x) { return log2(x); }',
                )
            if fast_approx:
                source,_=rr2_native_opt.fast_approx_pixel_math(source,stage)
        return source
    # the Linux default's folded projections (compile_rr2.py FOLD) change the weights these stages read
    for recorded in sorted((model/'native-work').glob('*/defs.json')):
        if {'-DRR2_QK16','-DRR2_VO'} & set(json.loads(recorded.read_text())['defs']):
            raise ValueError(f'{recorded.parent.name} has folded projections: build the F model with D4R_RR2_FOLD=0 for D3D12')
    stages={};phases={}
    for line in lines:
        f=line.split()
        if not f:continue
        if f[0]=='stage':stages[f[1]]=f
        elif f[0]=='phases':phases[f[1]]=f
    needed=copy_model(model,lines,True)
    unguarded=F_UNGUARDED
    missing=[n for n in needed if not (model/n).is_file()]
    if not (model/'enc0-aux.bin').is_file():missing.append('enc0-aux.bin')
    if missing:raise ValueError('incomplete F model: missing '+', '.join(sorted(set(missing))))
    if output!=model:
        for name in needed:shutil.copy2(model/name, output/name)
    def source_of(spv, stage, phase=None):
        stem=Path(spv).stem
        pre=model/(stem+'.preprocessed.comp')
        use_dec0_4w = (stage=='dec0_0' and is_win and os.environ.get('D4R_DEC0_1WAVE') != '1')
        if pre.is_file() and not f_exact and not use_dec0_4w:return pre.read_text()
        return preprocess_f(model, stem, stage, phase)
    def tiled_weights(source, blob):
        # FP8 B operands loaded row-major from the weights need the transposed
        # 16x16 tiles the translator appends (D/E's builder does the same).
        return bool(blob) and len(blob)%256==0 and bool(re.search(
            r'coopMatLoad\s*\([^;]*\bw8\.w\b[^;]*gl_CooperativeMatrixLayoutRowMajor',source))
    scratch=[];written=0;exposure=[];chain=[]
    wave64=is_win and not f_exact and os.environ.get('D4R_RR2_D3D12_WAVE64','1')!='0'
    folded={s for s in WAVE64_STAGES if wave64 and s in stages and (model/'native-work'/s/'w64'/'rr2_stage.h').is_file()
            and (model/'native-work'/s/'w64'/'weights.bin').is_file()}
    if 'enc0' in stages and 'enc0g' not in stages and 'enc0' not in folded:
        raise ValueError('encoder 0 has no gather pass (enc0g): rebuild the F model with compile_rr2.py')
    # the bindings that rr2_post64.hlsl and rr2_down64.hlsl are written for
    native_output={s for s,b in (('post',['24,32,40,48,56,64,72','96:rgba16f,120:rgb10_a2','16,256,264']),
                                 ('down',['-','40:rgba16f,56:r16f','72,168,176'])) if wave64 and s in stages and stages[s][6:9]==b}
    if 'post' in native_output and (model/stages['post'][4]).stat().st_size!=513*16:   # its table of the history's filter
        native_output.remove('post')
    # and with a particle layer (-DLAYER=1), whose opacity and motion of its own only the translated program reads (downp_layer.dxil)
    native_layer=native_output=={'post','down'} and stages.get('downp',[])[6:9]==[
        '80,208,224,240,256,272,320,328,336,352,368','40:rgba16f,56:r16f,264:rgba16f,280:rgba16f,376:r16f','72,168,176']
    enc0_embed_offsets = None
    enc0_embed_active = False
    enc0_h = model/'native-work'/'enc0'/'rr2_stage.h'
    if (is_win and not f_exact and 'enc0' in stages and 'enc0g' in stages and 'enc0' not in folded and
            enc0_h.is_file() and 'r1216' in stages['enc0g'] and
            os.environ.get('D4R_NO_ENC0G_EMBED') != '1'):
        h_txt = enc0_h.read_text()
        def _hof(k):
            m = re.search(rf'#define\s+{k}\s+(\d+)u\b', h_txt)
            return int(m.group(1)) if m else None
        vals = (_hof('W_EWD0'), _hof('W_EBD0_F'), _hof('W_EWU0'), _hof('W_EWD1'), _hof('W_EBU_F'))
        if all(v is not None for v in vals):
            enc0_embed_offsets = (vals[0], vals[1], vals[2], vals[3] - vals[0], vals[4])
    for name,f in stages.items():
        shader=f[2];wave=int(f[3]);weight=f[4];argfile=f[5]
        args=(model/argfile).stat().st_size
        if name=='enc0g' and 'enc0' in folded:continue    # its gather is in encoder 0's own shader
        if name in folded:
            work=model/'native-work'/name/'w64';stem=Path(shader).stem;weight_file=Path(weight).stem+'-dx.bin'
            blob=(work/'weights.bin').read_bytes()
            if WAVE64_STAGES[name]!='rr2_d.hlsl':blob=woven(blob,(work/'rr2_stage.h').read_text())
            (output/weight_file).write_bytes(blob)
            scratch.append(f'weights {name} {weight_file}')
            compile_wave64(WAVE64_STAGES[name],output,compiler,stem,include=work)
            if name in CHAIN_STAGES and os.environ.get('D4R_RR2_CHAIN','1')!='0':
                at=(max(args+8,112)+15)//16*16
                compile_wave64(WAVE64_STAGES[name],output,compiler,stem+'_chain',[f'-DRR2_FLOW={at}u'],work)
                chain.append(f'{name} {stem}_chain.dxil {at}')
            written+=1
            print(f'RR F {name}: {WAVE64_STAGES[name]}, a 64-lane wave',flush=True)
            continue
        if name in native_output:
            compile_wave64(f'rr2_{name}64.hlsl',output,compiler,Path(shader).stem)
            if native_output=={'post','down'} and os.environ.get('D4R_RR2_CHAIN','1')!='0':   # the two in turns (rows64.hlsli)
                compile_wave64(f'rr2_{name}64.hlsl',output,compiler,f'{name}_turns',['-DROWS_FLOW=1'])
            if name=='post':   # below 4/3 scaling (DLAA and near-native), and for D4R_RR2_POST_SCALE with down_1x
                compile_wave64('rr2_post64.hlsl',output,compiler,'post_1x',['-DPOST_WIDE=1'])
            else:compile_dxil(HERE/'d3d12'/'down_1x.hlsl',output,compiler,wave,name='down_1x')
            if weight!='-':
                weight_file=Path(weight).stem+'-dx.bin'
                shutil.copyfile(model/weight,output/weight_file)
                scratch.append(f'weights {name} {weight_file}')
            written+=1
            print(f'RR F {name}: rr2_{name}64.hlsl, a 64-lane wave',flush=True)
            continue
        phased=bool(phases.get(name))
        # The phased stages' Vulkan ABI writes the phase records' arena address
        # at byte offset args (word 26); the rolled-loop guard must read a zero
        # word after it, which the runtime appends (and the sidecar declares).
        guard=args+4 if phased else args
        source=source_of(shader,name)
        if is_win and name=='downp' and not f_exact:source=within_render_size(source)
        blob=(model/weight).read_bytes() if weight!='-' else b''
        tiled=tiled_weights(source,blob)
        if tiled and len(blob)%256:raise ValueError('unaligned F weight tiles')
        wb=len(blob) if tiled else 0
        hlsl=output/(Path(shader).stem+'.hlsl')
        translated=translate(source,wb,speed=True,loop_zero_offset=guard,
                             precise=True if f_exact else (name not in unguarded),
                             param_groups=1 if ('gl_NumWorkGroups.x' in source or 'gl_NumWorkGroups.y' in source) else False,
                             exact_math=f_exact)
        bias=b''
        if weight!='-' and tiled:
            translated,bias=vectorize_attention_bias(translated,blob)
        layered=optimize(translated,name,layer=True) if is_win and name=='downp' and not f_exact else None
        translated=optimize(translated,name)
        # Prepare phase shaders together so Double-K weight repacking applies atomically to main + all phases.
        info=phases.get(name)
        phase_items=[]
        for pshader in (info[2:6] if info else []):
            phlsl=output/(Path(pshader).stem+'.hlsl')
            phase=int(Path(pshader).stem.rsplit('_p',1)[1])
            scale=int(info[6]) if phase==1 else int(info[7]) if phase==3 else 1
            psrc=source_of(pshader,name,phase)
            ptrans=translate(psrc,wb,speed=True,loop_zero_offset=guard,precise=True,
                             param_groups=scale if ('gl_NumWorkGroups.x' in psrc or 'gl_NumWorkGroups.y' in psrc) else False,
                             exact_math=f_exact)
            if tiled:ptrans,_=vectorize_attention_bias(ptrans,blob)
            ptrans=optimize(ptrans,Path(pshader).stem)
            phase_items.append((phlsl, ptrans))
        # Double-K Super-Tile In-Place Weight Packing + rrB1.Load4 (100% bit-exact inf dB, -50% weight bytes)
        use_dk = False
        dk_descs = []
        stage_h = model/'native-work'/name/'rr2_stage.h'
        if (is_win and tiled and not bias and not (f_exact and f_exact_unopt) and
                stage_h.is_file() and os.environ.get('D4R_NO_DOUBLE_K') != '1'):
            dk_descs = rr2_native_opt.parse_double_k_descs(stage_h.read_text())
            if dk_descs:
                t_dk, n_dk = rr2_native_opt.double_k_load4(translated, name)
                p_dks = [rr2_native_opt.double_k_load4(pt, ph.stem) for ph, pt in phase_items]
                if n_dk > 0 and all(pn > 0 for _, pn in p_dks):
                    translated, _ = rr2_native_opt.mlp_w2_hoist(t_dk, name)
                    translated, _ = rr2_native_opt.attn_wo_hoist(translated, name)
                    if not f_exact and os.environ.get('D4R_F_NO_VO') != '1':
                        translated, n_vo = rr2_native_opt.attention_vo_c32(translated, name)
                        if n_vo:
                            blob = rr2_native_opt.fold_vo_c32_weights(blob, dk_descs)
                    phase_items = [(ph, pt_dk) for (ph, _), (pt_dk, _) in zip(phase_items, p_dks)]
                    use_dk = True
        if name == 'enc0' and use_dk and enc0_embed_offsets is not None:
            translated_xt, ok_xt = rr2_pixel_opt.enc0_load_xt(translated, 'enc0')
            if ok_xt:
                translated = translated_xt
                enc0_embed_active = True
        elif name == 'enc0g' and enc0_embed_active:
            translated_emb, ok_emb = rr2_pixel_opt.enc0g_micro_embed(translated, 'enc0g', enc0_embed_offsets)
            if not ok_emb:
                raise ValueError('enc0_load_xt enabled on enc0 but enc0g_micro_embed failed on enc0g')
            translated = translated_emb
            scratch.append('weights enc0g weights-enc0m-dx.bin')
        weight_file=None
        if weight!='-':
            weight_file=Path(weight).stem+'-dx.bin'
            if tiled:
                if use_dk:
                    (output/weight_file).write_bytes(rr2_native_opt.repack_double_k_weights(blob, dk_descs))
                else:
                    transposed=np.frombuffer(blob,np.uint8).reshape(-1,16,16).transpose(0,2,1).copy().tobytes()
                    (output/weight_file).write_bytes(blob+transposed+bias)
            else:(output/weight_file).write_bytes(blob)
            scratch.append(f'weights {name} {weight_file}')
        hlsl.write_text(translated)
        words=int(re.search(r'#define RR_SPILL_WORDS (\d+)',hlsl.read_text())[1])
        if words:scratch.append(f'scratch {name} {words}')
        stage_net_extra = list(net_extra)
        if (fast_approx or safe_quant_none) and name in approx_unclamped_stages and '-DRR_QUANT_NONE=1' not in stage_net_extra:
            stage_net_extra.append('-DRR_QUANT_NONE=1')
        # the four-phase shaders share the stage's weights, arguments and regions
        loads_zero=bool(re.search(rf'rrB0\.Load\({guard}u\)',translated))
        for phlsl, ptrans in phase_items:
            phlsl.write_text(ptrans)
            loads_zero=loads_zero or bool(re.search(rf'rrB0\.Load\({guard}u\)',ptrans))
            compile_dxil(phlsl,output,compiler,wave,extra_defs=stage_net_extra)
        if loads_zero:scratch.append(f'loopzero {name} {guard}')
        stage_extra = list(stage_net_extra) if (name not in F_UNGUARDED and (name != 'enc0g' or enc0_embed_active)) else []
        if is_win and name in ags_scalar_stages and not (f_exact and f_exact_unopt):
            stage_extra.append('-DD4R_RNE16_AGS_SCALAR=1')
        stage_opt = '-O3' if (is_win and not (f_exact and f_exact_unopt) and name in _F_O3_STAGES) else None
        if name=='downp' and native_layer:
            compile_wave64('rr2_down64.hlsl',output,compiler,hlsl.stem,['-DLAYER=1'])
            if os.environ.get('D4R_RR2_CHAIN','1')!='0':compile_wave64('rr2_down64.hlsl',output,compiler,'downp_turns',['-DROWS_FLOW=1','-DLAYER=1'])
        else:compile_dxil(hlsl, output, compiler, wave, extra_defs=stage_extra, opt=stage_opt)
        if is_win and name in CHAIN_STAGES and os.environ.get('D4R_RR2_CHAIN','1')!='0':
            at=(max(args+8,112)+15)//16*16
            chain_hlsl=output/(Path(shader).stem+'_chain.hlsl')
            chain_hlsl.write_text(chain_source(translated,at))
            compile_dxil(chain_hlsl, output, compiler, wave, extra_defs=stage_extra, opt=stage_opt)
            chain.append(f'{name} {chain_hlsl.stem}.dxil {at}')
        # The output filter with a 16x28 cache: NGX's rr2_post_kernel_3_2, which runs below 4/3 scaling (DLAA and near-native),
        # is rr2_post_kernel with a larger cache (15x27) and otherwise the same. Also for D4R_RR2_POST_SCALE=1, with down_1x.
        if is_win and name == 'post':
            post1x_src, ok_p1x = rr2_pixel_opt.post_1x_cache(translated)
            if not ok_p1x:
                print('RR F post: no larger cache (post_1x.dxil), so no DLAA with this model',flush=True)
            if ok_p1x:
                p1x_hlsl = output / 'post_1x.hlsl'
                p1x_hlsl.write_text(post1x_src)
                compile_dxil(p1x_hlsl, output, compiler, wave, name='post_1x', extra_defs=stage_extra, opt=stage_opt)
        elif layered is not None:   # for a game that gives the particle layer's own opacity or motion
            layer_hlsl = output / 'downp_layer.hlsl'
            layer_hlsl.write_text(layered)
            compile_dxil(layer_hlsl, output, compiler, wave, name='downp_layer', extra_defs=stage_extra, opt=stage_opt)
        elif is_win and not f_exact and name == 'down':
            down1x_src = HERE / 'd3d12' / 'down_1x.hlsl'
            if down1x_src.is_file():
                compile_dxil(down1x_src, output, compiler, wave, name='down_1x', opt=stage_opt)
        written+=1
        print(f'RR F {name}: HLSL' + (', four phases' if name in phases and phases[name] else ''),flush=True)
    if folded:    # encoder 0's gather is in its own shader, and the other stages' phases are written for other weights
        drop={('stage','enc0g')} if 'enc0' in folded else set()
        drop|={(kind,name) for kind in ('phases','phasesx') for name in folded}
        rr_txt_out = output/'rr.txt'
        rr_txt_out.write_text(''.join(l for l in rr_txt_out.read_text().splitlines(True) if tuple(l.split()[:2]) not in drop), newline='\n')
        phases={k:v for k,v in phases.items() if k not in folded}
    if enc0_embed_active:
        rr_txt_out = output/'rr.txt'
        rr_txt_out.write_text(re.sub(r'\br1216\b', 'r608', rr_txt_out.read_text()), newline='\n')
    for p in (0,1):
        hlsl=output/f'exposure_f{p}.hlsl'
        # The exposure passes are tiny and their pipelines do not bind the AGS
        # intrinsic; dialect_hlsl.h's software d4rRne16 rounds to nearest even
        # as the Vulkan build does (no truncating D3D12 cast).
        hlsl.write_text(translate(exposure_f_source(model,p),0,speed=False,precise=True))
        compile_dxil(hlsl,output,compiler,64 if '-DD4R_VKD3D=1' in _TARGET_DEFINES else 32)
        exposure.append(f'exposure_f{p}.dxil')
    # Single-pass 64-bit atomic exposure (exposure_f2.dxil): avoids the second single-workgroup
    # pass + UAV barrier (verified bit-exact inf dB on Windows D3D12: exposure 49.0 -> 33.4 us).
    hlsl=output/'exposure_f2.hlsl'
    hlsl.write_text(exposure_one_pass(translate(exposure_f_source(model,2),0,speed=False,precise=True)))
    compile_dxil(hlsl,output,compiler,64 if '-DD4R_VKD3D=1' in _TARGET_DEFINES else 32)
    exposure.append('exposure_f2.dxil')
    (output/'rr-d3d12.txt').write_text('D4RRDX01\n'+'\n'.join(scratch)+'\n',newline='\n')
    (output/'rr-d3d12-chain.txt').unlink(missing_ok=True)
    if chain:(output/'rr-d3d12-chain.txt').write_text('\n'.join(chain)+'\n',newline='\n')
    arith = ('gfx12 exact' if f_exact else
             'gfx12 fast_approx' if fast_approx else
             'gfx12 safe_quant_none vo_sec1' if (safe_quant_none and os.environ.get('D4R_F_NO_VO') != '1') else
             'gfx12 safe_quant_none' if safe_quant_none else
             'gfx12 relaxed')
    (output/'rr-d3d12.json').write_text(json.dumps({'preset':6,'format':'D4RR0002','arithmetic':arith,
        'builder':'compile_rr_dxil.py','shader_model':'6.6','stages':list(stages),'wave64':sorted(folded|native_output|({'downp'} if native_layer else set())),
        'phases':{k:{'shaders':v[2:6],'heads':int(v[6]),'branches':int(v[7]),'words':int(v[8])} for k,v in phases.items()},'exposure':exposure},indent=2)+'\n')
    print(f'RR F: {written} stages, {len(phases)} four-phase stages',flush=True)


def build_f_gfx11(model, output, lines, compiler, only=None):
    """An RDNA3 preset F model (compile_rr2.py with D4R_RR_GFX11=1): every stage's and phase's RR_GFX11 source as
    compile_rr2.py preprocessed it (<shader>.preprocessed.comp) on f16 WMMA (rr_hlsl.translate gfx11), the f16 weights
    from the widened copies as they are (no FP8 tiles), and the phases' input pass (phasesx P5). None of the gfx12
    builder's FP8 rewrites apply. ONLY: just these stages' DXIL, no metadata (build_engine_models.py hip_layout)."""
    stages={};phases={}
    for line in lines:
        f=line.split()
        if not f:continue
        if f[0]=='stage':stages[f[1]]=f
        elif f[0] in ('phases','phasesx'):phases[f[1]]=f
    needed=copy_model(model,lines,True)
    missing=[n for n in needed if not (model/n).is_file()]
    if missing:raise ValueError('incomplete F model: missing '+', '.join(sorted(set(missing))))
    if output!=model:
        for name in needed:shutil.copy2(model/name, output/name)
    def source_of(spv):
        pre=model/(Path(spv).stem+'.preprocessed.comp')
        if not pre.is_file():raise ValueError(f'{pre.name} is missing: rebuild the gfx11 F model with the current compile_rr2.py')
        return pre.read_text()
    scratch=['arithmetic gfx11'];exposure=[]
    # the translated pixel stages (decoder 0's second kernel, the output passes): the gfx12 build's peepholes
    # (rr2_pixel_opt, exact rules only) and DXC -O3 (D4R_F_G11_PIXEL_OPT=0: neither). RX 7700 XT, 2560x1440 output,
    # 2026-12-16: 16.95 -> 16.51 ms at 1280x720, 9.49 -> 9.13 at 853x480, the same quality-scene figures. Not encoder 0's
    # gather: its gfx11 translation breaks under them (quality-scene PSNR 23.3 -> 14.0)
    from d3d12 import rr2_pixel_opt
    pixel_opt=os.environ.get('D4R_F_G11_PIXEL_OPT','1')!='0'
    pixel_stages=('dec0_1','post','down','pooled','downp')
    if only and not set(only)<=set(stages):raise ValueError('no such stage: '+', '.join(sorted(set(only)-set(stages))))
    for name,f in stages.items():
        if only and name not in only:continue
        shader=f[2];wave=int(f[3]);weight=f[4];argfile=f[5]
        args=(model/argfile).stat().st_size
        info=phases.get(name)
        # the phased stages' ABI appends the records' arena address (word 26) to the arguments: the rolled-loop guard
        # reads the zero word after it
        guard=args+4 if info else args
        precise=name not in F_UNGUARDED
        def emit(spv,scale):
            src=source_of(spv)
            groups=scale if ('gl_NumWorkGroups.x' in src or 'gl_NumWorkGroups.y' in src) else False
            hlsl=output/(Path(spv).stem+'.hlsl')
            translated=translate(src,0,speed=True,loop_zero_offset=guard,precise=precise,param_groups=groups,gfx11=True)
            pixel=pixel_opt and name in pixel_stages
            if pixel:translated=rr2_pixel_opt.optimize(translated,name,exact_only=True)
            hlsl.write_text(translated)
            compile_dxil(hlsl,output,compiler,wave,opt='-O3' if pixel else None)
            return hlsl.read_text()
        translated=emit(shader,1)
        loads_zero=bool(re.search(rf'rrB0\.Load\({guard}u\)',translated))
        if info:
            pshaders=info[2:6]+(info[9:10] if info[0]=='phasesx' else [])
            for k,pshader in enumerate(pshaders,1):
                ptrans=emit(pshader,int(info[6]) if k==1 else int(info[7]) if k==3 else 1)
                loads_zero=loads_zero or bool(re.search(rf'rrB0\.Load\({guard}u\)',ptrans))
        if loads_zero:scratch.append(f'loopzero {name} {guard}')
        if weight!='-':
            file=Path(weight).stem+'-dx.bin'
            shutil.copy2(model/weight,output/file)
            scratch.append(f'weights {name} {file}')
        words=int(re.search(r'#define RR_SPILL_WORDS (\d+)',translated)[1])
        if words:scratch.append(f'scratch {name} {words}')
        print(f'RR F {name}: HLSL (gfx11)' + (', phases' if info else ''),flush=True)
    if only:return
    for p in (0,1):
        hlsl=output/f'exposure_f{p}.hlsl'
        hlsl.write_text(translate(exposure_f_source(model,p),0,speed=False,precise=True))
        compile_dxil(hlsl,output,compiler,32)
        exposure.append(f'exposure_f{p}.dxil')
    hlsl=output/'exposure_f2.hlsl'
    hlsl.write_text(exposure_one_pass(translate(exposure_f_source(model,2),0,speed=False,precise=True)))
    compile_dxil(hlsl,output,compiler,32)
    exposure.append('exposure_f2.dxil')
    (output/'rr-d3d12.txt').write_text('D4RRDX01\n'+'\n'.join(scratch)+'\n',newline='\n')
    (output/'rr-d3d12.json').write_text(json.dumps({'preset':6,'format':'D4RR0002','arithmetic':'gfx11 relaxed',
        'builder':'compile_rr_dxil.py','shader_model':'6.6','stages':list(stages),
        'phases':{k:{'shaders':v[2:6]+(v[9:10] if v[0]=='phasesx' else []),'heads':int(v[6]),'branches':int(v[7]),
                     'words':int(v[8])} for k,v in phases.items()},'exposure':exposure},indent=2)+'\n')
    print(f'RR F (gfx11): {len(stages)} stages, {len(phases)} phased stages',flush=True)


def build(model, output=None, dxc=None, target='windows', only=None):
    if target not in ('windows','vkd3d'):raise ValueError('D3D12 target must be windows or vkd3d')
    _TARGET_DEFINES[:]=['-DD4R_AGS_SCALAR_REGISTERS=1','-DD4R_VKD3D=1'] if target=='vkd3d' else []
    model=Path(model).resolve();output=Path(output).resolve() if output else model
    output.mkdir(parents=True,exist_ok=True)
    lines=(model/'rr.txt').read_text().splitlines()
    if not lines:raise ValueError('empty RR model')
    compiler=hlsl_build.dxc_path(dxc)
    if only and not (lines[0]=='D4RR0002' and 'arithmetic gfx11' in lines):raise ValueError('--stages is for a gfx11 RR F model')
    if lines[0]=='D4RR0002':
        if 'arithmetic gfx11' in lines:
            if target=='vkd3d':raise ValueError('a gfx11 RR F model is for AMD\'s Windows driver (RADV runs its Vulkan shaders)')
            build_f_gfx11(model,output,lines,compiler,only)
        else:build_f(model,output,lines,compiler)
    elif lines[0]=='D4RR0001':
        gfx11='arithmetic gfx11' in lines
        if gfx11 and target=='vkd3d':raise ValueError('a gfx11 RR D/E model is for AMD\'s Windows driver (RADV runs its Vulkan shaders)')
        build_de(model,output,lines,compiler,gfx11)
    else:raise ValueError('unknown RR model format: '+lines[0])
    for job in _JOBS:job.result()
    _JOBS.clear()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model',type=Path)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--dxc')
    ap.add_argument('--d3d12-target',choices=('windows','vkd3d'),default='windows',help='AMD\'s Windows driver, or '
                    'vkd3d-proton with patches/vkd3d-proton')
    ap.add_argument('--stages',nargs='+',help='a gfx11 RR F model: only these stages, without the model\'s metadata')
    a=ap.parse_args()
    build(a.model,a.output,a.dxc,a.d3d12_target,a.stages)
