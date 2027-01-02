#!/usr/bin/env python3
"""Build the engine's preset M or preset L model directory from a capture of one frame.

usage: compile_m.py CAPTURE_DIR OUT_DIR [--frame N]
  CAPTURE_DIR/replay must hold the frame's rrlite_enc0 and rrlite_dec0 launches and its ten Swin layer launches,
  with their weight allocations (D4R_CUDA_REPLAY_DUMP_DIR, filter `rrlite_`). A capture of preset M has the `_folded`
  input and expansion kernels; one of preset L (DLSS preset 12) has the unfolded ones, and gets an L model directory
  (offsets.bin `D4RL0002`, L_NOTES.md): the same network, layer_m.comp's L input and expansion stages, post_m.comp's
  L reconstruction.
Writes weights8.bin (the layers' FP8 matrices in the blocked fixed-16 tile layout of test_m.pack8, with the front-end
enc0/dec0 matrices plain and NGX-ordered as their own stages read them, plus the 64 KiB activation table for exact
Linux FP8 shaders), weights16.bin (f16 vectors and the dither table), offsets.bin and the compiled shaders.
The weights are values read from NVIDIA's DLSS and are not redistributable with d4r. The shaders are d4r's own.
"""
# D4RM0007 makes the dot2 expansion stage's and decoders' expansion products int8 (dec0_m.comp INT8, layer_m_dot2.comp
# EXPAND_INT8; runtime_m.inc widenM packs them so).
# D4RM0006 makes the dot2 layers' Q and V int8 (runtime_m.inc widenM packs them so; older packages keep binary16).
# D4RM0005 adds display-resolution motion to M (enc0_m.comp displayMv, post_m.comp binding 12; NGX's *_mvhi_* kernels).
# D4RM0004 / D4RL0002 add active-rectangle sampling for dynamic input sizes.
# D4RM0003 coupled the blocked FP8 operands, RGBA32F half-history backing and 8x64 downsample dispatch;
# the previous package's shader workgroup dimensions are not interchangeable with this runtime.
import argparse, glob, hashlib, itertools, json, os, re, shutil, struct, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m_model as mm
import l_model as lm
import model_enc3 as me
import swin_model as sm
import m_d3d12_build
from test_m import pack_layer, defines, dot2_defines, dot2_merge_defines
import hlsl_build
import shader_pool

# Default to NVIDIA's roundings. M_EXACT=0 or M_RELAXED=1 selects the relaxed arithmetic.
EXACT = os.environ.get('M_RELAXED', '0') != '1' and os.environ.get('M_EXACT', '1') != '0'
# Linux FP8 cooperative matrices (RDNA4): preserve the half conversions in registers,
# pack FP8 in pairs and look up the exact activation in the model's FP8 buffer.
EXACT_FP8 = EXACT and sys.platform.startswith('linux') and '-DM_RELAXED' not in os.environ.get('M_DEFS', '')
FAST = [] if EXACT or '-DM_RELAXED' in os.environ.get('M_DEFS', '').split() else ['-DM_RELAXED']
FAST_WPW = [] if EXACT or os.environ.get('M_WPW') or 'WPW=' in os.environ.get('M_DEFS', '') else ['-DWPW=2']
# preset L's expansion stage (dec0l) two windows per wave as well, and its input stage (enc0l) since that keeps its FP8
# buffers in its binary16 one (7.5 KiB of shared memory, layer_m.comp): 445 -> 415 us at 1280x720, the same values
L_WPW = [] if EXACT or 'WPW=' in os.environ.get('M_DEFS', '') + os.environ.get('M_DEFS_DEC0L', '') else ['-DWPW=2']
L_WPW_ENC0 = [] if EXACT or 'WPW=' in os.environ.get('M_DEFS', '') + os.environ.get('M_DEFS_ENC0L', '') else ['-DWPW=2']
# M_RESIDUAL_F32 (on by default in the relaxed build; M_RESIDUAL_F32=0 turns it off, and M_EXACT=1 implies 0): every
# layer_m.comp stage keeps the residual stream f32 across the MLP's 32-channel chunks, one binary16 rounding after them
# instead of one per chunk (engine/README.md)
RESF32 = ['-DM_RESIDUAL_F32'] if os.environ.get('M_RESIDUAL_F32', '0' if EXACT else '1') == '1' else []
if RESF32 and EXACT:
    raise SystemExit('M_RESIDUAL_F32 is part of the relaxed arithmetic: not with M_EXACT=1')
# preset L's input and expansion stages (enc0_l, dec0_l) in the relaxed build: their vector work trimmed for this GPU
# (layer_m.comp M_F32ACT, M_RES32, M_PK16, M_BIAS32, M_LDAU; docs/amd-vector-issue-limit.md): 4.24 -> 4.03 ms at
# 1920x1080 -> 3840x2160 on an RX 9070 XT. M_L_FAST=0 builds them as before.
L_FAST = [] if EXACT or os.environ.get('M_L_FAST', '1') == '0' else \
    ['-DM_F32ACT', '-DM_PK16', '-DM_BIAS32', '-DM_LDAU'] + (['-DM_RES32'] if RESF32 else [])
SHADERS = {'enc1': 'm_enc1', 'enc2': 'm_enc2', 'enc3_tube': 'm_tube', 'dec2': 'm_dec2', 'dec1': 'm_dec1'}


# --rdna2 (docs/rdna2-speedups.md): the fixed int8 ranges of layer_m_rdna2.comp, per layer in the runtime's order (enc1, enc2, six tube
# blocks, dec2, dec1): of the normalised tokens before the attention, of the attention's output and of the normalised
# tokens before the MLP. Values outside saturate. Measured as the largest of synthetic scenes (HDR and LDR, moving,
# with very bright and very dark parts); no game content went into them.
RDNA2_RANGES = {
    'M': ((3.3326, 5.4482, 4.0105), (2.7871, 4.3552, 2.9139), (2.4744, 5.0218, 3.4465), (3.4836, 5.4165, 3.8166), (3.9055, 4.7331, 3.8296),
          (3.6629, 5.2916, 4.0102), (3.9299, 6.9543, 3.8845), (3.8405, 6.1424, 4.6063), (4.2036, 9.2957, 3.8088), (4.0417, 7.7826, 4.8324)),
    'L': ((0.9555, 2.2216, 2.0166), (0.7956, 2.0031, 1.7350), (1.3716, 2.7258, 1.6777), (0.8561, 2.3711, 1.9091), (1.2804, 3.2205, 1.8403),
          (1.3419, 3.0727, 2.0722), (1.5076, 4.8220, 1.7823), (1.7561, 5.5038, 2.2617), (2.5663, 4.7383, 1.8506), (3.0511, 4.0256, 2.3866)),
}


# Preset M's int8 stages (--rdna2; docs/rdna2-speedups.md): the table m_shared.h foldTok8 reads when the model loads, copied into the
# model. Its first line names the weights it was measured with (weights_id): the queries' and values' ranges hold in a basis made
# from the weights, so other weights take the stages on RDNA2_RANGES instead. It holds ranges and statistics of the network's
# activations on d4r's own synthetic scenes, no weights.
TOK8_RANGES = HERE / 'm_tok8_ranges.txt'
TOK8_FORMATS = 1    # of the formats the shaders and foldTok8 share (runtime.cpp Rdna2Tuning)


def weights_id(w8, w16):
    return hashlib.sha256(np.concatenate(w8).tobytes() + np.concatenate(w16).tobytes()).hexdigest()


def tok8_table(weights):
    """the table's text for the model folder, or None when it belongs to other weights"""
    first, table = TOK8_RANGES.read_text().split('\n', 1)
    if first.split() == ['weights', weights]: return table
    print(f'note: {TOK8_RANGES.name} was measured with other preset M weights; building the RDNA2 stages without int8 tokens', file=sys.stderr)
    return None


def stages_tok8(glsl, flags, ldr=()):
    """preset M's int8 stages, *_tok8.spv: every stage of the v_dot2 route that reads or writes one of their formats. The runtime takes
    them for rdna2.txt's "tok8" (RADV); the plain *_dot2.spv stay in the model for AMD's Windows driver (LLPC)."""
    ldr = list(ldr)
    for name, out in SHADERS.items():
        c, heads, _, expand = mm.LAYERS[name]
        # UNROLL as in network_dot2
        glsl('layer_m_tok8.comp', out + '_tok8.spv', [f'-DC={c}', f'-DNH={heads}', f'-DKIND={2 if expand else 0}', f'-DXC={expand or 16}']
             + ([] if name == 'enc3_tube' else ['-DUNROLL=1']) + flags)
    for name, out in (('enc1', 'm_merge1'), ('enc2', 'm_merge2')):
        glsl('merge_m_tok8.comp', out + '_tok8.spv', dot2_merge_defines(name) + (['-DUNROLL=1'] if name == 'enc1' else []) + flags)
    glsl('enc0_m_tok8.comp', 'enc0_m_tok8.spv', flags + ldr)
    glsl('dec0_m_tok8.comp', 'dec0_m_tok8.spv', flags)
    # only the formats a v_dot2 model writes directly (runtime_m.inc MModel::Impl::downFor)
    for (define, store), (tier, hmax) in itertools.product((('', ''), ('OUTPUT_RGB10', '_rgb10'), ('OUTPUT_R11G11B10', '_r11g11b10')),
                                                           (('', []), ('_q', ['-DHMAX_N=9', '-DHMAX_D=20']))):
        glsl('postdown_m_tok8.comp', f'postdown_m{tier}_tok8{store}.spv', hmax + ([f'-D{define}=1'] if define else []) + flags + ldr)
    for out, tile in (('post_m', []), ('post_m_q', ['-DTILE_W=15', '-DTILE_H=15']), ('post_m_c', ['-DTILE_W=11', '-DTILE_H=11'])):
        glsl('post_m.comp', out + '_tok8.spv', ['-DHALF_RGB10=1', '-DM_TOK8=1'] + tile + flags + ldr)


def network_dot2(a, glsl, flags, tok8=False):
    """the v_dot2 network's stages; with --rdna2 the ones on fixed ranges, for RADV (AMD's Windows driver keeps the others). tok8: the
    model has stages_tok8 for that, so these are the standard ones"""
    merges = (('enc1', 'm_merge1'), ('enc2', 'm_merge2'))
    if not a.rdna2 or tok8:
        for name, out in SHADERS.items(): glsl('layer_m_dot2.comp', out + '_dot2.spv', dot2_defines(name) + flags)
        for name, out in merges: glsl('merge_m_dot2.comp', out + '_dot2.spv', dot2_merge_defines(name) + flags)
        return
    # UNROLL: not where the unrolled loop needs more registers than it saves
    for name, out in SHADERS.items():
        c, heads, _, expand = mm.LAYERS[name]
        glsl('layer_m_rdna2.comp', out + '_dot2.spv', [f'-DC={c}', f'-DNH={heads}', f'-DKIND={2 if expand else 0}', f'-DXC={expand or 16}', '-DGROUPS=2']
             + ([] if name == 'enc3_tube' else ['-DUNROLL=1']) + flags)
    for name, out in merges: glsl('merge_m_rdna2.comp', out + '_dot2.spv', dot2_merge_defines(name) + (['-DUNROLL=1'] if name == 'enc1' else []) + flags)


def write_tuning(a, preset, tok8=None):
    """rdna2.txt: what the --rdna2 stages need from the runtime (runtime.cpp Rdna2Tuning). tok8: preset M's int8 stages, their range table.
    A runtime that does not know them refuses the word instead of running them with weights in another format."""
    file, table = a.output / 'rdna2.txt', a.output / TOK8_RANGES.name
    if tok8 is None:
        table.unlink(missing_ok=True)
        for stale in a.output.glob('*_tok8*.spv'): stale.unlink()
    if not a.rdna2:
        file.unlink(missing_ok=True)
        return
    if tok8 is not None:
        table.write_text(tok8, newline='\n')
        file.write_text(f'D4RRDNA2\noverlap\nlight-barriers\ntok8 {TOK8_FORMATS}\n', newline='\n')
        return
    lines = ['D4RRDNA2', 'overlap', 'light-barriers'] + (['folded-outer'] if preset == 'L' else []) + ['fixed-ranges']
    file.write_text('\n'.join(lines + [' '.join(map(str, r)) for r in RDNA2_RANGES[preset]]) + '\n', newline='\n')


def gelu_table():
    """layer_m.comp gelu1 followed by CL8 and e4m3 encoding, indexed by the binary16 bits."""
    from rr.rrmath import q8
    h = np.float16
    x = np.arange(65536, dtype=np.uint16).view(h)
    with np.errstate(invalid='ignore', over='ignore'):
        c = np.clip(x, h(-2), h(2))
        y = x * (h(0.5) + c * (h(0.41216981) - h(0.08108133) * np.abs(c)))
        # Match the shader's min(max(y, -448), 448), including NaNs.
        return q8(np.fmin(np.fmax(y, h(-448)), h(448)))


def fp8_blob(weights):
    # bindRange binds each layer through the end of the buffer. Keep the table
    # last, with no trailing padding, so every layer can find it via w8.w.length().
    return np.concatenate([*weights, gelu_table()] if EXACT_FP8 else weights)


def compile_fp8_layers(output, ldr=None):
    """Compile the shared M/L network. Passing L's input defines (even []) also builds its outer stages."""
    def layer(name, stem, extra):
        flags = defines(name) + FAST + RESF32 + extra
        exact_fp8 = EXACT_FP8 and not any(f.startswith('-DM_RELAXED') for f in flags)
        if exact_fp8:
            flags.append('-DM_EXACT_FP8')
            if not any(f.startswith('-DWPW=') for f in flags):
                flags.append('-DWPW=2')
        def compile(source, spv):
            subprocess.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *flags,
                            str(HERE / source), '-o', str(spv)], check=True, stdout=subprocess.DEVNULL)
            if exact_fp8:
                subprocess.run([sys.executable, str(HERE / 'rr/spv_exact_convert.py'), str(spv)],
                               check=True, stdout=subprocess.DEVNULL)
        shader_pool.submit(compile, 'layer_m.comp', output / (stem + '.spv'))
        if exact_fp8:
            # the same layer for a 64-lane wave (layer_m64.comp): the same values, faster on RDNA4; the runtime takes
            # these when the model has them all
            shader_pool.submit(compile, 'layer_m64.comp', output / (stem + '_w64.spv'))

    for name, stem in SHADERS.items():
        layer(name, stem, ['-DTEXL=1'] + FAST_WPW)
    if ldr is not None:
        for planes, suffix in ((0, ''), (1, '_planes')):
            flags = [f'-DPLANES={planes}'] + L_FAST
            layer('enc0l', 'enc0_l' + suffix, ldr + flags + L_WPW_ENC0)
            layer('dec0l', 'dec0_l' + suffix, flags + L_WPW)
    shader_pool.wait()   # (compile_l optimizes these)


def shader_offsets(name):
    """{index in the parameter block's o[72]: weight offset} of a layer as layer_m64.comp's constants have it"""
    text = (HERE / 'layer_m64.comp').read_text()
    text = text[text.index('// Where a weight sits'):]
    text = re.sub(r'//.*', '', text[:text.index('\nuint col, cb;')])
    channels, heads, merge, expand = mm.LAYERS[name]
    value = {'UC': channels, 'NH': heads, 'UXC': merge or expand or 16, 'uint': int}
    clean = lambda e: re.sub(r'\b(\d+)u\b', r'\1', e)
    for line in re.findall(r'^const uint (.*?);', text, re.M):
        for item in re.split(r',\s*', line):
            key, expression = item.split(' = ')
            value[key] = eval(clean(expression), {}, value)
    macros = {}
    for key, parameter, expression in re.findall(r'^#define (O_\w+)(?:\((\w)\))? (.+)$', text, re.M):
        macros[key] = lambda i=0, p=parameter, e=clean(expression): eval(e, {}, {**value, **({p: i} if p else {})})
        if not parameter: value[key] = macros[key]()
    at = {i: macros[k]() for i, k in enumerate(('O_GAIN1', 'O_OFF1', 'O_GAIN2', 'O_OFF2'))}
    for h in range(heads):
        at.update({4 + 4 * h + i: macros[k](h) for i, k in enumerate(('O_Q', 'O_V', 'O_BIAS', 'O_WO'))})
    for c in range(channels // 8):
        at.update({20 + 3 * c + i: macros[k](c) for i, k in enumerate(('O_W1', 'O_B1', 'O_W2'))})
    if merge or expand: at.update({68: macros['O_WX'](), 69: macros['O_BX']()})
    if name == 'enc0l': at.update({60 + i: macros[k]() for i, k in enumerate(('O_WE1', 'O_BE1', 'O_WE2', 'O_BE2'))})
    return at


def check_offsets(name, o):
    """the pack against the constants the layers for a 64-lane wave are compiled with"""
    wrong = {i: (o[i], at) for i, at in shader_offsets(name).items() if o[i] != at}
    if wrong:
        raise ValueError(f'{name}: layer_m64.comp and test_m.py pack_layer place the weights differently: {wrong}')


def fast_stages(preset_l, ldr):
    """the stages of the fast wave64 set (runtime_m.inc `fast`): (stem, source, defines) of each <stem>_w64f.spv"""
    p = 'l' if preset_l else 'm'
    layer = ['-DTEXL=1', '-DM_FAST=1']
    stages = [(stem, 'layer_m64.comp', layer + defines(name)) for name, stem in SHADERS.items()]
    for planes, suffix in ((0, ''), (1, '_planes')):
        flags = [f'-DPLANES={planes}']
        if preset_l:
            stages += [('enc0_l' + suffix, 'layer_m64.comp', layer + defines('enc0l') + flags + ldr),
                       ('dec0_l' + suffix, 'layer_m64.comp', layer + defines('dec0l') + flags)]
        else:
            stages += [('enc0_m' + suffix, 'front_m64.comp', ['-DSTAGE=0'] + flags + ldr),
                       ('dec0_m' + suffix, 'front_m64.comp', ['-DSTAGE=1'] + flags)]
    # the reconstruction's tiles: as post_m.comp's builds of the same names
    for tier, tile in zip(('', '_q', '_c'), (11, 16, 12) if preset_l else (10, 15, 11)):
        stages.append((f'post_{p}{tier}', 'post_m64.comp', (['-DPRESET_L=1'] if preset_l else []) +
                       ['-DHALF_RGB10=1', f'-DTILE_W={tile}', f'-DTILE_H={tile}'] + ldr))
    for store, flags in (('', []), ('_rgb10', ['-DOUTPUT_RGB10=1']), ('_r11g11b10', ['-DOUTPUT_R11G11B10=1'])):
        stages.append(('down_m' + store, 'down_m64.comp', flags + ldr))
    return stages


def compile_fast_wave64(output, preset_l, ldr):
    """RDNA4 on RADV: the whole evaluation for a 64-lane wave in f32, without NVIDIA's binary16 roundings between the
    products (layer_m64.comp M_FAST, front_m64.comp, post_m64.comp, down_m64.comp). It reads the exact set's weights;
    the exact set stays beside it for [Kernels] PreferAccuracy (engine/README.md). M_EXACT=1 in the environment (the
    model builder's --exact) leaves the fast set out."""
    if not EXACT_FP8 or os.environ.get('M_EXACT') == '1':
        for old in [*output.glob('*_w64f.spv'), *output.glob('*_w64c.spv')]: old.unlink()   # (an earlier build's in the same folder: the runtime would take them)
        return
    for stem, source, flags in fast_stages(preset_l, ldr):
        shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *flags, str(HERE / source),
                         '-o', str(output / (stem + '_w64f.spv'))], stdout=subprocess.DEVNULL)
    for name, stem in SHADERS.items():   # the network's layers once more, for a schedule without barriers (flow64.glsl)
        shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', '-DTEXL=1', '-DM_FAST=1', '-DM_CHAIN=1', *defines(name),
                         str(HERE / 'layer_m64.comp'), '-o', str(output / (stem + '_w64c.spv'))], stdout=subprocess.DEVNULL)
    for stem, source, flags in fast_stages(preset_l, ldr):   # and the reconstruction and downsample, in turns (rows64.glsl)
        if source in ('post_m64.comp', 'down_m64.comp'):
            shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', '-DROWS_FLOW=1', *flags, str(HERE / source),
                             '-o', str(output / (stem + '_w64c.spv'))], stdout=subprocess.DEVNULL)


# The two sets for a 64-lane wave on AMD's D3D12 driver read the weights in the order that runtime_m_d3d12.cpp gives them (layOut,
# widen), and their files' names say which (MFastSet, MExactSet there; the first order's were _w64 and _x64): a runtime with another
# order, older or newer than the package, does not find its set and takes the 32-lane one, which reads them as the package has them.
FAST_SET, EXACT_SET = '_w64v2', '_x64v2'


def l_dxil_blocks(ldr):
    """preset L's stages before and behind the network it shares with M (layer_x64.hlsl, layer_m64.hlsl KIND 3 and 4): (stem, defines)"""
    C, heads, npm, _ = mm.LAYERS['enc0l']
    flags = [f'-DC={C}', f'-DNH={heads}', f'-DXC={npm}']
    return [('enc0_l', flags + ['-DKIND=3'] + ldr), ('dec0_l', flags + ['-DKIND=4'])]


def fast_dxil_stages(ldr, preset_l=False):
    """the fast set of preset M or L for AMD's D3D12 driver (d3d12/*_m64.hlsl): (file, source, defines)"""
    stages = []
    for name, stem in SHADERS.items():
        C, heads, npm, cin = mm.LAYERS[name]
        flags = [f'-DC={C}', f'-DNH={heads}', f'-DKIND={1 if npm else 2 if cin else 0}', f'-DXC={npm or cin or 16}']
        stages += [(stem + FAST_SET, 'layer_m64.hlsl', flags), (stem + FAST_SET + '_chain', 'layer_m64.hlsl', flags + ['-DM_CHAIN=1'])]
        if stem == 'm_enc1' and not preset_l:       # M's input stage and the first layer in one
            stages.append((f'enc0_m_enc1{FAST_SET}_chain', 'layer_m64.hlsl', flags + ['-DM_CHAIN=1', '-DFRONT=1'] + ldr))
        if stem == 'm_dec1' and not preset_l:       # the last layer and M's expansion in one, and the table that it reads
            stages += [(f'dec1_dec0_m{FAST_SET}_chain', 'layer_m64.hlsl', flags + ['-DM_CHAIN=1', '-DBACK=1']), ('head_table_m' + FAST_SET, 'head_table_m64.hlsl', [])]
    if preset_l: stages += [(stem + FAST_SET, 'layer_m64.hlsl', flags) for stem, flags in l_dxil_blocks(ldr)]
    else: stages += [('enc0_m' + FAST_SET, 'front_m64.hlsl', ['-DSTAGE=0'] + ldr), ('dec0_m' + FAST_SET, 'front_m64.hlsl', ['-DSTAGE=1'])]
    for tier, tile in (('', 10), ('_q', 15), ('_c', 11)):       # (L's Gaussians reach a texel further)
        flags = ['-DPRESET_L=1', f'-DTILE_W={tile + 1}', f'-DTILE_H={tile + 1}'] if preset_l else [f'-DTILE_W={tile}', f'-DTILE_H={tile}']
        stages.append((('post_l' if preset_l else 'post_m') + tier + FAST_SET, 'post_m64.hlsl', flags + ldr))
    for store, flags in (('', []), ('_rgb10', ['-DOUTPUT_RGB10=1']), ('_e5', ['-DOUTPUT_E5B9G9R9=1'])):
        stages.append(('down_m' + store + FAST_SET, 'down_m64.hlsl', flags + ldr))
    # the reconstruction and the downsample in turns (rows64.hlsli)
    stages += [(stem + '_turns', source, flags + ['-DROWS_FLOW=1']) for stem, source, flags in stages if stem.startswith(('post_', 'down_m'))]
    return stages


def exact_dxil_stages(ldr, preset_l=False):
    """the exact set of preset M or L for AMD's D3D12 driver on RDNA 4 (d3d12/*_x64.hlsl): (file, source, defines)"""
    stages = []
    for name, stem in SHADERS.items():
        C, heads, npm, cin = mm.LAYERS[name]
        flags = [f'-DC={C}', f'-DNH={heads}', f'-DKIND={1 if npm else 2 if cin else 0}', f'-DXC={npm or cin or 16}']
        stages += [(stem + EXACT_SET, 'layer_x64.hlsl', flags), (stem + EXACT_SET + '_chain', 'layer_x64.hlsl', flags + ['-DM_CHAIN=1'])]
        if stem == 'm_enc1' and not preset_l:       # M's input stage and the first layer in one
            stages.append((f'enc0_m_enc1{EXACT_SET}_chain', 'layer_x64.hlsl', flags + ['-DM_CHAIN=1', '-DFRONT=1'] + ldr))
        if name == 'enc3_tube':     # the layers with the fewest blocks: twice as many of half the height
            stages.append((stem + EXACT_SET + '_half_chain', 'layer_x64.hlsl', flags + ['-DM_CHAIN=1', '-DBLOCK_H=4']))
    if preset_l:
        stages += [(stem + EXACT_SET, 'layer_x64.hlsl', flags) for stem, flags in l_dxil_blocks(ldr)]
        tail = []
    else:
        stages.append(('enc0_m' + EXACT_SET, 'front_x64.hlsl', ['-DSTAGE=0'] + ldr))
        tail = [('dec0_m', 'front_x64.hlsl', ['-DSTAGE=1'] + ldr)]
    for tier, w, h in (('', 9, 7), ('_q', 15, 9), ('_c', 11, 7)):       # (L's Gaussians reach a texel further)
        flags = ['-DPRESET_L=1', f'-DTILE_W={w + 1}', f'-DTILE_H={h + 1}'] if preset_l else [f'-DTILE_W={w}', f'-DTILE_H={h}']
        tail.append((('post_l' if preset_l else 'post_m') + tier, 'post_x64.hlsl', flags + ldr))
    for store, flags in (('', []), ('_rgb10', ['-DOUTPUT_RGB10=1']), ('_e5', ['-DOUTPUT_E5B9G9R9=1'])):
        tail.append(('down_m' + store, 'down_x64.hlsl', flags + ldr))
    # the last three stages (L: two) one after the other, and in turns (tail64.hlsli)
    return stages + [(stem + EXACT_SET + way, source, flags + rows) for stem, source, flags in tail
                     for way, rows in (('', []), ('_turns', ['-DROWS_FLOW=1']))]


def compile_exact_dxil(output, ldr, dxc, preset_l=False):
    """RDNA 4 on AMD's D3D12 driver: preset M or L for a 64-lane wave with every rounding that NVIDIA's kernels have, the same
    pictures as theirs (d3d12/windows-m-tuning.md). It reads the 32-lane set's weights and stays beside it: runtime_m_d3d12.cpp takes
    it wherever the fast set is not asked for. M_EXACT64_SET=0 leaves it out."""
    for old in output.glob('*_x64*.dxil'): old.unlink()     # (an earlier build's in the same folder: the runtime would take them)
    if not EXACT or os.environ.get('M_EXACT64_SET') == '0': return
    for stem, source, flags in exact_dxil_stages(ldr, preset_l):
        shader_pool.run([dxc, '-nologo', '-T', 'cs_6_6', '-E', 'main', '-HV', '2021', '-enable-16bit-types', '-O2',
                         '-I', str(HERE / 'd3d12'), *flags, str(HERE / 'd3d12' / source), '-Fo', str(output / (stem + '.dxil'))])


def compile_fast_dxil(output, ldr, dxc, preset_l=False):
    """RDNA4 on AMD's D3D12 driver: preset M's or L's whole evaluation for a 64-lane wave in f32, without NVIDIA's binary16
    roundings between the products, as compile_fast_wave64 on Linux. It reads the other set's weights and stays beside it:
    runtime_m_d3d12.cpp takes it for [DLSS] Speed = fast unless [Kernels] PreferAccuracy is on. M_FAST_SET=0 leaves it out.
    RX 9070 XT, preset M, the exact set and this one: 1061 -> 675 us (960x540 -> 1920x1080), 1781 -> 1044 (1280x720 -> 2560x1440),
    3981 -> 2303 (1920x1080 -> 3840x2160); 48 dB from the exact set over 100 frames."""
    for old in output.glob('*_w64*.dxil'): old.unlink()     # (an earlier build's in the same folder: the runtime would take them)
    if os.environ.get('M_FAST_SET') == '0': return
    for stem, source, flags in fast_dxil_stages(ldr, preset_l):
        shader_pool.run([dxc, '-nologo', '-T', 'cs_6_6', '-E', 'main', '-HV', '2021', '-enable-16bit-types', '-O2',
                         '-I', str(HERE / 'd3d12'), *flags, str(HERE / 'd3d12' / source),
                         '-Fo', str(output / (stem + '.dxil'))])


def build_dxil(output, ldr, preset_l=False, target='windows'):
    """the D3D12 backend's shaders (d3d12/, AMD's driver): the network layers from d3d12/layer_m.hlsl (AGS WMMA, the
    relaxed arithmetic; M_EXACT=1 selects NVIDIA's roundings), the other stages from their GLSL
    (hlsl_build.py). M_D3D12_DEFS adds layer_m.hlsl defines. Preset L: its input stage as two shaders, the feature
    slots (enc0_m.comp L_FEATURES, enc0_lf) and the embedding, block and patch merge (layer_m.hlsl KIND 3, enc0_l), its
    expansion (KIND 4, dec0_l) and the reconstruction's L tiers (post_l*).
    target 'windows' is AMD's D3D12 driver. target 'vkd3d' (vkd3d-proton with patches/vkd3d-proton, on RADV) reaches
    the AGS matrices' scalar registers through AGS element operations (ags_wmma.hlsli D4R_AGS_SCALAR_REGISTERS): the
    shaders that use AGS WMMA (the layers, enc0/dec0, enc0_lf) keep the same arithmetic. Relaxed vkd3d network builds
    use O1 and two windows per wave in the encoders, decoders and L input/expansion; tubes keep one window. Exact and
    Windows targets retain their original settings. RX 9070 XT, 2026-10-25: against
    Vulkan built from the same source, final RGB 47.6 dB (M, 854x480 -> 2560x1440) and 50.3 dB (L, 1280x720 ->
    2560x1440) over four frames; the native binary16 conversion (D4R_NATIVE_HALF) rounds toward zero on both D3D12
    implementations, and with emulated rounding M agrees at 51.9 dB, Vulkan's own relaxed against exact build."""
    if target not in ('windows', 'vkd3d'):
        raise ValueError('D3D12 target must be windows or vkd3d')
    dxc = hlsl_build.dxc_path()
    exact = ['-DM_EXACT=1'] if EXACT else []
    fast_approx = os.environ.get('D4R_M_FAST_APPROX') == '1'
    if fast_approx and EXACT:
        raise ValueError('D4R_M_FAST_APPROX=1 cannot be combined with M_EXACT=1')
    # D4R_VKD3D: RADV compiles the shaders, as for Vulkan, so they skip the workarounds for AMD's D3D12 compiler
    # (binary16 casts round to nearest even there; post_m.comp D4R_AMD_DXC, m_wmma.hlsli fp8Of)
    ags = ['-DD4R_AGS_SCALAR_REGISTERS=1', '-DD4R_VKD3D=1'] if target == 'vkd3d' else []
    tuned = target == 'vkd3d' and not EXACT
    # O1 avoids DXC's expensive optimization of expanded AGS element operations. RADV still optimizes
    # the resulting SPIR-V.
    # Two windows per wave, f32 accumulators outside the tube (layer_m.hlsl M_ACC32; the tube's f32 Q and V lose 1.2 dB
    # over 32 recurrent frames). The tube also as m_tube_w2 with two windows, which the runtime takes for large
    # dispatches (runtime_m_d3d12.cpp MTubeW2Groups), m_tube keeping one. RX 9070 XT, M 1280x720 -> 3840x2160:
    # network 1009 -> 874 us with the saturating FP8 conversion, Vulkan 829 us.
    layers = dict(SHADERS)
    if preset_l: layers.update({'enc0l': 'enc0_l', 'dec0l': 'dec0_l'})
    builds = [(name, out, None) for name, out in layers.items()]
    if tuned: builds.append(('enc3_tube', 'm_tube_w2', 2))
    # Windows D3D12 M_EXACT per-layer schedule tuned on gfx1200 (100% bit-exact inf dB, -213 us network at 1440pQ):
    # enc1/dec2/dec1 run 2 windows/wave with -O1 (avoids DXC -O3 explosion on expanded AGS ops),
    # enc2 keeps WPW=1 with PF=4/PFN=4, and enc3_tube keeps WPW=1 with PF=2/PFN=2.
    win_exact_sched = {
        'enc0l':     (2, 4, 8, '-O1'),
        'enc1':      (2, 2, 4, '-O1'),
        'enc2':      (1, 4, 4, '-O3'),
        'enc3_tube': (1, 2, 2, '-O3'),
        'dec2':      (2, 2, 4, '-O1'),
        'dec1':      (2, 4, 8, '-O1'),
        'dec0l':     (2, 4, 8, '-O1'),
    } if (target == 'windows' and EXACT and not os.environ.get('M_D3D12_DEFS')) else {}
    for name, out, wpw in builds:
        C, heads, NPM, CIN = mm.LAYERS[name]
        kind = {'enc0l': 3, 'dec0l': 4}.get(name, 1 if NPM else 2 if CIN else 0)
        if name in win_exact_sched:
            w_wpw, w_pf, w_pfn, opt_flag = win_exact_sched[name]
            schedule = [f'-DWPW={w_wpw}', f'-DPF={w_pf}', f'-DPFN={w_pfn}']
        else:
            opt_flag = '-O1' if tuned else '-O3'
            schedule = (([f'-DWPW={wpw or (1 if name == "enc3_tube" else 2)}'] if tuned else []) +
                        (['-DM_ACC32=1'] if (not EXACT and (name != 'enc3_tube' or fast_approx)) else []))
        args = [dxc, '-nologo', '-T', 'cs_6_6', '-E', 'main', '-HV', '2021', '-enable-16bit-types',
                opt_flag,
                '-I', str(HERE / 'd3d12'), f'-DC={C}', f'-DNH={heads}', f'-DKIND={kind}', f'-DXC={NPM or CIN or 16}',
                *exact, *ags, *schedule, *os.environ.get('M_D3D12_DEFS', '').split(), str(HERE / 'd3d12' / 'layer_m.hlsl')]
        shader_pool.run(args + ['-Fo', str(output / (out + '.dxil'))])
        # the same layer without barriers to its neighbours (d3d12/flow.hlsli; preset M on AMD's driver); M_CHAIN=0: none
        (output / (out + '_chain.dxil')).unlink(missing_ok=True)
        if target == 'windows' and not preset_l and os.environ.get('M_CHAIN', '1') != '0':
            shader_pool.run(args + ['-DM_CHAIN=1', '-Fo', str(output / (out + '_chain.dxil'))])
        # L's input and expansion stages again with the token buffers in NGX's plane layout, for the native HIP network
        # (layer_m.hlsl PLANES; the same flags as the stage above, as the SPIR-V plane builds are layer_m.comp's)
        if preset_l and name in ('enc0l', 'dec0l'):
            # two windows per wave for these two, as the vkd3d build above takes them: a wave walks two of its block's
            # four 4x4 windows and loads each weight tile once for both (layer_m.hlsl WPW). They are issue-bound
            # (RGA: 1947 / 2555 instructions a wave, 75 / 78 VGPRs, no spills) and the tiles' loads are ~100 of those
            # slots; sharing them costs 128 / 119 VGPRs. RX 9070 XT, d3dhip, D4R_PROFILE=1: input 490 -> 469 us and
            # expansion 374 -> 348 us at 1280x720, 1206 -> 1160 / 879 -> 847 at 1920x1080; gpu_eval 2.354 -> 2.321 ms
            # (1280x720 -> 2560x1440) and 5.238 -> 5.133 (1920x1080 -> 3840x2160), output byte-identical.
            # M_D3D12_DEFS still overrides it; the non-planes L stages keep one window (not measured there).
            lwpw = [] if tuned or 'WPW=' in os.environ.get('M_D3D12_DEFS', '') else ['-DWPW=2']
            shader_pool.run(args + lwpw + ['-DPLANES=1', '-Fo', str(output / (out + '_planes.dxil'))])
    ldr_define = ['-DLDR=1'] if ldr else []
    if preset_l and (tuned or target == 'windows'):
        # L's input stage in one dispatch (enc0_lx, layer_m.hlsl KIND 3 with L_FUSED and d3d12/enc0_l_fused.hlsli):
        # the layer gathers its block's feature slots into LDS itself, eliminating enc0_lf's 32 B/pixel VRAM round-trip
        # and UAV barrier. Verified 100% bit-exact (0 byte diff, inf dB) on Windows RDNA4: input -0.38 ms @ 1440p Q,
        # -1.97 ms @ 4K P.
        C, heads, NPM, CIN = mm.LAYERS['enc0l']
        lx_flags = (['-DM_ACC32=1'] if (tuned and not EXACT) else
                    [*exact, '-DD4R_RNE16_EXTERNAL=1', '-DD4R_RNE16_AGS_SCALAR=1'])
        def fused():
            with tempfile.TemporaryDirectory(prefix='d4r-enc0lx.') as tmp:
                features = HERE / 'enc0_features.glsl'
                lines, _ = hlsl_build.translate(features.read_text(), False, HERE, features.as_posix())
                (Path(tmp) / 'enc0_features_hlsl.hlsli').write_text('\n'.join(lines) + '\n')
                subprocess.run([dxc, '-nologo', '-T', 'cs_6_6', '-E', 'main', '-HV', '2021', '-enable-16bit-types', '-O1',
                                '-I', str(HERE / 'd3d12'), '-I', str(HERE), '-I', tmp, f'-DC={C}', f'-DNH={heads}', '-DKIND=3',
                                f'-DXC={NPM or CIN or 16}', '-DD4R_WAVE_SIZE=32', '-DL_FUSED=1', '-DWPW=2',
                                *lx_flags, *ags, *ldr_define, *os.environ.get('M_D3D12_DEFS', '').split(),
                                str(HERE / 'd3d12' / 'layer_m.hlsl'), '-Fo', str(output / 'enc0_lx.dxil')], check=True)
        shader_pool.submit(fused)
    # the reconstruction and the downsample convert to binary16 on the hardware (round to nearest even through f32tof16,
    # dialect_hlsl.h D4R_NATIVE_HALF) instead of the emulated rounding: RX 9070 XT, 854x480 -> 2560x1440, 326 -> 304 us
    # and 107 -> 91 us, the same PSNR against the ZLUDA capture. The input and expansion stages keep the emulation (0.1 dB
    # each for 2-4 us: their values become FP8 network inputs), as does M_EXACT
    # vkd3d: the plain casts, which round to nearest even there (RX 9070 XT, M reconstruction 657 -> 597 us, Vulkan 565)
    native = ['-DD4R_VKD3D=1'] if target == 'vkd3d' else [] if EXACT else ['-DD4R_NATIVE_HALF=1']
    rne_ags = ['-DD4R_RNE16_EXTERNAL=1', '-DD4R_RNE16_AGS_SCALAR=1'] if (target == 'windows' and EXACT) else []
    rne_ags_front = ['-DD4R_RNE16_EXTERNAL=1', '-DD4R_RNE16_AGS_SCALAR=1'] if target == 'windows' else []
    if preset_l:
        marker = output / 'l_display_mv.bin'
        marker.unlink(missing_ok=True)
        shader_pool.submit(hlsl_build.build, HERE / 'enc0_m.comp', output / 'enc0_lf.dxil', ['-DL_FEATURES=1'] + ldr_define + ags + rne_ags_front, wave=32)
        # the reconstruction one render texel wider per tier than M's (compile_l). DISPLAY_MV: the game's
        # display-resolution motion (binding 12) when mvSize is set, as post_l_dot2 and the RDNA 3 stages take it; the
        # input stage (enc0_lf, enc0_lx) reads it through enc0_features.glsl. l_display_mv.bin tells the runtime
        # (runtime_m_d3d12.cpp) that these stages have it; an older L package keeps render-resolution motion only
        tiers = (('post_l', 11), ('post_l_q', 16), ('post_l_c', 12))
        for out, tile in tiers:
            shader_pool.submit(hlsl_build.build, HERE / 'post_m.comp', output / (out + '.dxil'),
                               ['-DPRESET_L=1', '-DDISPLAY_MV=1', f'-DTILE_W={tile}', f'-DTILE_H={tile}'] + ldr_define + exact + native + rne_ags, wave=64)
        marker.write_bytes(b'D4RLDMV1')
    else:
        shader_pool.submit(hlsl_build.build, HERE / 'enc0_m.comp', output / 'enc0_m.dxil', ldr_define + ags + rne_ags_front, wave=32)
        shader_pool.submit(hlsl_build.build, HERE / 'dec0_m.comp', output / 'dec0_m.dxil', ags + rne_ags_front, wave=32)
        # the same stages with the token buffers in NGX's plane layout, for the native HIP network (runtime_m_d3d12.cpp)
        shader_pool.submit(hlsl_build.build, HERE / 'enc0_m.comp', output / 'enc0_m_planes.dxil', ['-DPLANES=1'] + ldr_define + ags + rne_ags_front, wave=32)
        shader_pool.submit(hlsl_build.build, HERE / 'dec0_m.comp', output / 'dec0_m_planes.dxil', ['-DPLANES=1'] + ags + rne_ags_front, wave=32)
        post_approx = ['-DM_AMD_POST_MATH=1', '-DM_AMD_HISTORY_HYBRID=1'] if fast_approx else []
        for out, flags in (('post_m', []), ('post_m_q', ['-DTILE_W=15', '-DTILE_H=15']), ('post_m_c', ['-DTILE_W=11', '-DTILE_H=11'])):
            shader_pool.submit(hlsl_build.build, HERE / 'post_m.comp', output / (out + '.dxil'), flags + ldr_define + exact + native + rne_ags + post_approx, wave=64)
    # down_m_e5: R9G9B9E5 outputs, encoded into R32_UINT and copied raw (runtime_m_d3d12.cpp; AMD's typed RGB9E5 store loses green)
    for out, flags in (('down_m', []), ('down_m_rgb10', ['-DOUTPUT_RGB10=1']), ('down_m_e5', ['-DOUTPUT_E5B9G9R9=1'])):
        shader_pool.submit(hlsl_build.build, HERE / 'down_m.comp', output / (out + '.dxil'), flags + ldr_define + native + rne_ags, wave=64)
    for p in '01':
        shader_pool.submit(hlsl_build.build, HERE / 'exposure_k.comp', output / f'exposure_m{p}.dxil', ['-DMODE=1', '-DPASS=' + p] + rne_ags,
                           wave=32 if target == 'windows' else 64)
    if target == 'windows':
        shader_pool.run([dxc, '-nologo', '-T', 'cs_6_6', '-E', 'd4r_entry', '-HV', '2021', '-enable-16bit-types',
                         '-I', str(HERE), '-I', str(HERE / 'd3d12'), str(HERE / 'd3d12' / 'exposure_m2.hlsl'),
                         '-Fo', str(output / 'exposure_m2.dxil')])
        compile_exact_dxil(output, ldr_define, dxc, preset_l)
        compile_fast_dxil(output, ldr_define, dxc, preset_l)


def blob_of(directory, ptr_offset=0):
    args = open(f'{directory}/args.bin', 'rb').read()
    ptr = struct.unpack_from('<Q', args, ptr_offset)[0]
    for line in open(f'{directory}/manifest.txt'):
        q = line.split()
        if q and q[0] == 'alloc':
            base = int(q[2], 16); size = os.path.getsize(f'{directory}/alloc-{q[1]}.bin')
            if base <= ptr < base + size:
                return np.fromfile(f'{directory}/alloc-{q[1]}.bin', np.uint8)[ptr - base:]
    raise ValueError(f'{directory}: the weights allocation is missing')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('capture'); ap.add_argument('output', type=Path); ap.add_argument('--frame', type=int, default=0)
    ap.add_argument('--ldr', action='store_true', help="NGX's *_ldr_* stages, for games without the HDR flag (the weights may come from an HDR capture)")
    ap.add_argument('--hip', type=Path, metavar='KERNEL_DIR', help='also package the network for the native HIP layers: the layer '
                    'weights as NGX uploads them (hipnet.bin) and the rrlite_*_4x4.hsaco kernels of KERNEL_DIR (kernels/build.sh output)')
    ap.add_argument('--dxil', choices=('auto', 'yes', 'no'), default='auto', help='also build the D3D12 backend DXIL '
                    '(build_dxil, needs dxc): auto builds it on Windows when dxc is found')
    ap.add_argument('--rdna3', choices=('auto', 'yes', 'no'), default='auto', help='also package the RDNA 3 D3D12 backend (FP16 WMMA with '
                    'software FP8 storage, d3d12_ml.bin; m_d3d12_build.py): auto builds it on Windows when dxc is found')
    ap.add_argument('--rdna3-math', choices=('fast', 'fp8'), default='fast', help='RDNA 3 network arithmetic; fast follows the Linux HIP '
                    'fast switches (no intermediate FP8 rounding, f32 accumulation)')
    ap.add_argument('--d3d12-target', choices=('windows', 'vkd3d'), default='windows', help='the D3D12 implementation '
                    'the DXIL is built for: AMD\'s Windows driver, or vkd3d-proton with patches/vkd3d-proton (see build_dxil)')
    ap.add_argument('--rdna2', action='store_true', help="build the v_dot2 network (and preset L's outer stages) for RDNA2 "
                    '(docs/rdna2-speedups.md): fixed int8 ranges and rdna2.txt for the runtime')
    a = ap.parse_args()
    if a.rdna2 and a.hip:
        ap.error('--rdna2 is for the Vulkan v_dot2 network: not with --hip')
    dxil = a.dxil == 'yes'
    if a.dxil == 'auto' and os.name == 'nt':
        try:
            hlsl_build.dxc_path()
            dxil = True
        except FileNotFoundError:
            print('note: dxc not found; the package has no D3D12 shaders', file=sys.stderr)
    a.dxil = dxil
    a.rdna3_enabled = a.rdna3 == 'yes' or (a.rdna3 == 'auto' and dxil)
    a.output.mkdir(parents=True, exist_ok=True)
    def one(kernel):
        d = sorted(glob.glob(f'{a.capture}/replay/replay-*-{kernel}'))
        if len(d) <= a.frame: raise ValueError(f'no launch of {kernel} for frame {a.frame}')
        return d[a.frame]
    R = 'ldr' if a.ldr else 'hdr'
    # NGX's HDR and LDR stages read the same weights and constants (RE Requiem's m / m-ldr and l / l-ldr packages,
    # built from separate captures, are identical but for the shaders): an LDR model can come from an HDR capture
    if a.ldr and not glob.glob(f'{a.capture}/replay/replay-*-rrlite_enc0_4x4_mvlo_ldr*'):
        R = 'hdr'
    preset_l = bool(glob.glob(f'{a.capture}/replay/replay-*-rrlite_enc0_4x4_mvlo_{R}'))
    if preset_l == bool(glob.glob(f'{a.capture}/replay/replay-*-rrlite_enc0_4x4_mvlo_{R}_folded')):
        raise ValueError(f'the capture must hold the input stage of exactly one of preset M or L ({R})')
    if preset_l:
        return compile_l(a, one, R)
    w8, w16 = [], []
    n8 = n16 = 0
    def add8(x):
        nonlocal n8
        x = np.ascontiguousarray(x, np.uint8).ravel(); pad = (-x.size) % 64
        off = n8; w8.append(x); w8.append(np.zeros(pad + 64, np.uint8)); n8 += x.size + pad + 64
        return off
    def add16(x):
        nonlocal n16
        x = np.ascontiguousarray(x).view(np.uint8).ravel(); pad = (-x.size) % 64
        off = n16; w16.append(x); w16.append(np.zeros(pad + 64, np.uint8)); n16 += x.size + pad + 64
        return off
    table = []      # (w8 offset, w16 offset) per stage, then the layers' offset blocks
    # input stage: embedding [128][64] in natural output order, bias tile, dither table
    wb = blob_of(one(f'rrlite_enc0_4x4_mvlo_{R}_folded'))
    g = sm.gp(np.arange(64))
    enc0 = (add8(wb[sm.woff_table(4096, 512, 2048, 128, 64)][:, g]), add16(np.tile(wb[12288:12288 + 128].view(np.float16)[g][None, :], (16, 1))), add16(wb[:4096]))
    # expansion: the 20 columns per sub-position the stage uses
    wb = blob_of(one('rrlite_dec0_4x4_folded'))
    cols = (np.arange(4)[:, None] * 32 + np.arange(20)[None, :]).ravel()
    dec0 = (add8(wb[sm.woff_table(0, 512, 1024, 64, 128)][:, cols]), add16(np.tile(wb[8192:8192 + 256].view(np.float16)[cols][None, :], (16, 1))))
    Ps, dirs = mm.launches(a.capture, a.frame)
    layers = []
    for P, name in zip(Ps, mm.ORDER):
        o, b8, b16 = pack_layer(mm.plain_layer(P, name), name)
        check_offsets(name, o)
        layers.append((add8(b8), add16(b16), o))
    tok8 = tok8_table(weights_id(w8, w16)) if a.rdna2 else None
    blob8, blob16 = fp8_blob(w8), np.concatenate(w16)
    blob8.tofile(a.output / 'weights8.bin'); blob16.tofile(a.output / 'weights16.bin')
    head = struct.pack('<8sII', b'D4RM0007', blob8.size, blob16.size) + struct.pack('<5I', *enc0, *dec0)
    for o8, o16, o in layers: head += struct.pack('<2I72I', o8, o16, *o)
    (a.output / 'offsets.bin').write_bytes(head)
    def glsl(src, out, flags=()):
        shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *flags, str(HERE / src), '-o', str(a.output / out)], stdout=subprocess.DEVNULL)
    # the network in the arithmetic of ZLUDA's lowering of NVIDIA's PTX (TEXL): byte-identical to the CUDA backend
    # with NVIDIA's translated kernels in the harness (2026-10-11), where the native accuracy kernels' K32_MIX order
    # drifted to 36-41 dB through the FP8 tube
    compile_fp8_layers(a.output)
    compile_fast_wave64(a.output, False, ['-DLDR=1'] if a.ldr else [])
    for s in ('enc0_m', 'dec0_m', 'post_m', 'down_m'): glsl(s + '.comp', s + '.spv', ['-DLDR=1'] if a.ldr and s != 'dec0_m' else [])
    glsl('down_m.comp', 'down_m_rgb10.spv', ['-DOUTPUT_RGB10=1'] + (['-DLDR=1'] if a.ldr else []))
    # the final store into an R11G11B10F output (Indiana Jones on its native Vulkan route)
    glsl('down_m.comp', 'down_m_r11g11b10.spv', ['-DOUTPUT_R11G11B10=1'] + (['-DLDR=1'] if a.ldr else []))
    glsl('post_m.comp', 'post_m_q.spv', ['-DTILE_W=15', '-DTILE_H=15'] + (['-DLDR=1'] if a.ldr else []))
    glsl('post_m.comp', 'post_m_c.spv', ['-DTILE_W=11', '-DTILE_H=11'] + (['-DLDR=1'] if a.ldr else []))
    # the same stages with the token buffers in NGX's plane layout, for a network that runs outside the engine
    for s in ('enc0_m', 'dec0_m'): glsl(s + '.comp', s + '_planes.spv', ['-DPLANES=1'] + (['-DLDR=1'] if a.ldr and s != 'dec0_m' else []))
    # the same for GPUs with f16 matrices but no FP8 (RDNA3, whose HIP network runs inside Vulkan: engine/vkhip), and the
    # final stores of its output formats, in f32
    for s in ('enc0_m', 'dec0_m'): glsl(s + '.comp', s + '_planes_wide.spv', ['-DPLANES=1', '-DWIDE=1'] + (['-DLDR=1'] if a.ldr and s != 'dec0_m' else []))
    # its reconstruction writes the half-resolution mean as NGX's surface has it, RGB10A2
    for out, tile in (('post_m_wide', 10), ('post_m_q_wide', 15), ('post_m_c_wide', 11)):
        glsl('post_m.comp', out + '.spv', ['-DHALF_RGB10=1', f'-DTILE_W={tile}', f'-DTILE_H={tile}'] + (['-DLDR=1'] if a.ldr else []))
    for define, store in (('OUTPUT_RGB10', 'rgb10'), ('OUTPUT_RGBA8', 'rgba8'), ('OUTPUT_R11G11B10', 'r11g11b10'),
                          ('OUTPUT_RGBA32F', 'rgba32f'), ('OUTPUT_BGRA8', 'bgra8'), ('OUTPUT_E5B9G9R9', 'e5b9g9r9')):
        glsl('down_m.comp', f'down_m_wide_{store}.spv', ['-DWIDE_STORE=1', f'-D{define}=1'] + (['-DLDR=1'] if a.ldr else []))
    # the reconstruction and downsample as one stage (postdown_m.comp), with each final store: the base tier's build
    # and the quality build, for render / reconstruction ratios up to 9/20 (runtime_m.inc: the compact tier's)
    for (define, store), (tier, hmax) in itertools.product((('', ''),) + STORES, (('', []), ('_q', ['-DHMAX_N=9', '-DHMAX_D=20']))):
        glsl('postdown_m.comp', f'postdown_m{tier}_wide{store}.spv', ['-DHALF_RGB10=1'] + hmax + (['-DWIDE_STORE=1', f'-D{define}=1'] if define else [])
             + (['-DLDR=1'] if a.ldr else []))
    # preset M on RDNA2 (dot2): the reconstruction and downsample as one stage as well (postdown_m.comp with the
    # RGB10A2 half-resolution mean, EXCHANGE=1 and SEG=4; runtime_m.inc takes postdown_m*_dot2*.spv when present).
    # M's dot2 stages use the relaxed RDNA2 arithmetic (see FP8_DOT2 below), not the cooperative-matrix path's values.
    for (define, store), (tier, hmax) in itertools.product((('', ''),) + STORES, (('', []), ('_q', ['-DHMAX_N=9', '-DHMAX_D=20']))):
        glsl('postdown_m.comp', f'postdown_m{tier}_dot2{store}.spv', ['-DHALF_RGB10=1', '-DEXCHANGE=1', '-DSEG=4'] + hmax
             + ([f'-D{define}=1'] if define else []) + (['-DLDR=1'] if a.ldr else []))
    # the network, input and expansion stages for GPUs without cooperative matrices or FP8 (RDNA2): v_dot2 on the
    # matrices widened to binary16 at load (layer_m_dot2.comp, runtime_m.inc widenM dot2Layout), the relaxed build's
    # arithmetic. These dot2 stages are intentionally approximate relative to the cooperative-matrix stages.
    FP8_DOT2 = ['-DD4R_FP8_DOT2=1']
    network_dot2(a, glsl, FP8_DOT2, tok8 is not None)
    if tok8 is not None: stages_tok8(glsl, FP8_DOT2, ['-DLDR=1'] if a.ldr else [])
    glsl('enc0_m.comp', 'enc0_m_dot2.spv', ['-DDOT2=1'] + FP8_DOT2 + (['-DLDR=1'] if a.ldr else []))
    glsl('dec0_m.comp', 'dec0_m_dot2.spv', ['-DDOT2=1', '-DINT8=1'] + FP8_DOT2)
    # AMD's Windows driver (LLPC) crashes compiling the FP8 cooperative-matrix network and front stages and rejects
    # SPV_VALVE_mixed_float_dot_product (capability 6912): the Vulkan network there is the v_dot2 route with these
    # variants of the stages that use it, the f16 pair products as two f32 FMAs (runtime_m.inc loads them on that
    # driver only)
    for name, out in SHADERS.items(): glsl('layer_m_dot2.comp', out + '_dot2_llpc.spv', dot2_defines(name) + FP8_DOT2 + ['-DD4R_PORTABLE_DOT2=1'])
    glsl('enc0_m.comp', 'enc0_m_dot2_llpc.spv', ['-DDOT2=1', '-DD4R_PORTABLE_DOT2=1'] + FP8_DOT2 + (['-DLDR=1'] if a.ldr else []))
    glsl('dec0_m.comp', 'dec0_m_dot2_llpc.spv', ['-DDOT2=1', '-DINT8=1', '-DD4R_PORTABLE_DOT2=1'] + FP8_DOT2)
    # the reconstruction with its half-resolution mean in RGB10A2 (post_m.comp HALF_RGB10)
    for out, flags in (('post_m_dot2', []), ('post_m_q_dot2', ['-DTILE_W=15', '-DTILE_H=15']), ('post_m_c_dot2', ['-DTILE_W=11', '-DTILE_H=11'])):
        glsl('post_m.comp', out + '.spv', ['-DHALF_RGB10=1'] + flags + (['-DLDR=1'] if a.ldr else []))
    for out, flags in (('down_m_dot2', []), ('down_m_rgb10_dot2', ['-DOUTPUT_RGB10=1']),
                       ('down_m_r11g11b10_dot2', ['-DOUTPUT_R11G11B10=1'])):
        glsl('down_m.comp', out + '.spv', ['-DSEG=2'] + flags + (['-DLDR=1'] if a.ldr else []))
    if a.hip:
        package_hip(a, Ps)
    write_tuning(a, 'M', tok8)
    marker = a.output / 'ldr'      # tells the runtime to skip exposure
    if a.ldr: marker.write_text('1\n')
    elif marker.exists(): marker.unlink()
    for p in '01': glsl('exposure_k.comp', f'exposure_m{p}.spv', ['-DMODE=1', '-DPASS=' + p])
    if a.dxil: build_dxil(a.output, a.ldr, target=a.d3d12_target)
    package_rdna3(a)
    shader_pool.wait()
    files = (sorted(a.output.glob('*.bin')) + sorted(a.output.glob('*.spv')) + sorted(a.output.glob('*.dxil')) + sorted(a.output.glob('rdna3/*.dxil')) + sorted(a.output.glob('rdna3/*.bin')) +
             sorted(a.output.glob('hip/*.hsaco')))
    (a.output / 'model.json').write_text(json.dumps({'format': 'D4RM0007', 'preset': 'M', 'files': {str(f.relative_to(a.output)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}, indent=1))
    print(f'Compiled native preset M model in {a.output} ({blob8.size} FP8 bytes, {blob16.size} bytes of f16 data)')


# the wide final stores (postdown_m.comp's suffixes: runtime_m.inc MModel::Impl::fusedFor)
STORES = (('OUTPUT_RGB10', '_rgb10'), ('OUTPUT_RGBA8', '_rgba8'), ('OUTPUT_R11G11B10', '_r11g11b10'),
          ('OUTPUT_RGBA32F', '_rgba32f'), ('OUTPUT_BGRA8', '_bgra8'), ('OUTPUT_E5B9G9R9', '_e5b9g9r9'))
def compile_l(a, one, R):
    """preset L: the network's layers plus the input (KIND 3) and expansion (KIND 4) stages, each packed as a layer"""
    w8, w16 = [], []
    n8 = n16 = 0
    def add(lst, x, n):
        x = np.ascontiguousarray(x).view(np.uint8).ravel(); pad = (-x.size) % 64
        lst.append(x); lst.append(np.zeros(pad + 64, np.uint8)); return x.size + pad + 64
    blocks = []
    def layer(t, name):
        nonlocal n8, n16
        o, b8, b16 = pack_layer(t, name)
        check_offsets(name, o)
        blocks.append((n8, n16, o)); n8 += add(w8, b8, n8); n16 += add(w16, b16, n16)
    wb = blob_of(one(f'rrlite_enc0_4x4_mvlo_{R}'))
    dither = n16; n16 += add(w16, wb[:4096], n16)
    layer(lm.enc0_layer(wb), 'enc0l')
    Ps, dirs = mm.launches(a.capture, a.frame)
    for P, name in zip(Ps, mm.ORDER): layer(mm.plain_layer(P, name), name)
    layer(lm.dec0_layer(blob_of(one('rrlite_dec0_4x4'))), 'dec0l')
    blob8, blob16 = fp8_blob(w8), np.concatenate(w16)
    blob8.tofile(a.output / 'weights8.bin'); blob16.tofile(a.output / 'weights16.bin')
    # the stages' constants, as NGX passes them (they differ from preset M's): the input stage's motion-change scale and
    # gain, the expansion's covariance sigma and rho, the reconstruction's first-gate gain
    arg = lambda kernel, off: struct.unpack_from('<f', open(f'{one(kernel)}/args.bin', 'rb').read(), off)[0]
    consts = (arg(f'rrlite_enc0_4x4_mvlo_{R}', 268), arg(f'rrlite_enc0_4x4_mvlo_{R}', 272), arg('rrlite_dec0_4x4', 160),
              arg('rrlite_dec0_4x4', 164), arg(next(k for k in (f'rrlite_post_3_1_mvlo_{R}', f'rrlite_post_3_2_mvlo_{R}')
                                                       if glob.glob(f'{a.capture}/replay/replay-*-{k}')), 120))
    head = struct.pack('<8sIII5f', b'D4RL0002', blob8.size, blob16.size, dither, *consts)
    for o8, o16, o in blocks: head += struct.pack('<2I72I', o8, o16, *o)
    (a.output / 'offsets.bin').write_bytes(head)
    def glsl(src, out, flags=()):
        shader_pool.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *flags, str(HERE / src), '-o', str(a.output / out)], stdout=subprocess.DEVNULL)
    ldr = ['-DLDR=1'] if a.ldr else []
    # the network in the arithmetic of ZLUDA's lowering of NVIDIA's PTX (TEXL), as for preset M (L_NOTES.md)
    compile_fp8_layers(a.output, ldr)
    compile_fast_wave64(a.output, True, ldr)
    # AMD's Windows driver (LLPC) crashes compiling these FP8 cooperative-matrix modules as glslang writes them, and
    # compiles them after SPIRV-Tools' -O (as preset F's enc0_llpc.spv, compile_rr2.py). RX 9070 XT, driver 26.10.1,
    # 1280x720 -> 2560x1440: the input and expansion stages 0.61 / 0.47 ms against 2.16 / 1.83 ms of the soft-dot2
    # stages that driver ran before, 51.8 dB against the D3D12 engine (soft-dot2: 48.7-51.2). runtime_m.inc loads
    # <stem>_llpc.spv only on that driver; RADV keeps the modules above byte for byte.
    opt = os.environ.get('D4R_SPIRV_OPT') or shutil.which('spirv-opt') or shutil.which('spirv-opt.exe')
    # D4R_M_LLPC_SAT (on by default on Windows hosts, off elsewhere): the input and expansion stages' _planes_llpc.spv compiled
    # with M_LLPC_SAT, their FP8 conversions as a clamp and the plain conversion (layer_m.comp SAT2_), which LLPC
    # compiles without the per-element compare and select: the same images (a NaN gives +-448 instead of the NaN code).
    llpc_sat = os.environ.get('D4R_M_LLPC_SAT', '1' if os.name == 'nt' else '0') == '1'
    if opt:
        def optimized(stem):
            src = a.output / f'{stem}.spv'
            if llpc_sat and stem in ('enc0_l_planes', 'dec0_l_planes'):   # (the runtime's matrix stages on that driver)
                kind, planes = ('enc0l', 'dec0l')[stem.startswith('dec0_l')], 1
                src = a.output / f'{stem}_llpc_sat.spv'
                flags = (defines(kind) + (ldr if kind == 'enc0l' else []) + [f'-DPLANES={planes}'] + FAST +
                         (L_WPW_ENC0 if kind == 'enc0l' else L_WPW) + RESF32 + L_FAST + ['-DM_LLPC_SAT'])
                subprocess.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', *flags, str(HERE / 'layer_m.comp'), '-o', str(src)],
                               check=True, stdout=subprocess.DEVNULL)
            subprocess.run([opt, '-O', str(src), '-o', str(a.output / f'{stem}_llpc.spv')], check=True)
            if src.name.endswith('_llpc_sat.spv'):
                src.unlink()
        for stem in [*SHADERS.values(), 'enc0_l', 'dec0_l', 'enc0_l_planes', 'dec0_l_planes']:
            shader_pool.submit(optimized, stem)
    else:
        print("no spirv-opt: AMD's Windows driver runs preset L's soft-dot2 stages (D4R_SPIRV_OPT)")
    # the reconstruction one render texel wider per tier than M's (4x4 taps): 11 (reconstruction/render >= 3),
    # 16 (the whole post_3_2 range), 12 (the compact tier: render/reconstruction <= 0.45, jitter within half a texel)
    for out, tile in (('post_l', 11), ('post_l_q', 16), ('post_l_c', 12)):
        glsl('post_m.comp', out + '.spv', ['-DPRESET_L=1', f'-DTILE_W={tile}', f'-DTILE_H={tile}'] + ldr)
    glsl('down_m.comp', 'down_m.spv', ldr)
    glsl('down_m.comp', 'down_m_rgb10.spv', ['-DOUTPUT_RGB10=1'] + ldr)
    glsl('down_m.comp', 'down_m_r11g11b10.spv', ['-DOUTPUT_R11G11B10=1'] + ldr)
    # the stages for GPUs without cooperative matrices or FP8 (RDNA2): preset M's network, the input stage
    # (layer_l_dot2.comp KIND 3, ENC0_FAST and fixed FIX activation clamps folded into widenM, its patch merge
    # merge_l_dot2.comp) and the expansion stage (KIND 4) on v_dot2 / v_dot4 (runtime_m.inc widenM dot2Layout: int8 as
    # preset M's D4RM0007), the relaxed post_m reconstruction (D4R_L_DOT2) and RGB10A2 half-resolution mean; these take
    # display-resolution motion as M's do (post_m.comp DISPLAY_MV, enc0_features.glsl). Not bit-identical to the
    # cooperative-matrix stages.
    FP8_DOT2 = ['-DD4R_FP8_DOT2=1']
    network_dot2(a, glsl, FP8_DOT2)
    outer = 'layer_l_rdna2.comp' if a.rdna2 else 'layer_l_dot2.comp'
    glsl(outer, 'enc0_l_dot2.spv', ['-DKIND=3'] + FP8_DOT2 + ldr)
    glsl('merge_l_dot2.comp', 'merge_l_dot2.spv', FP8_DOT2)
    glsl(outer, 'dec0_l_dot2.spv', ['-DKIND=4'] + FP8_DOT2)
    # LLPC: as preset M's *_dot2_llpc.spv (the network, the input and expansion stages without capability 6912)
    for name, out in SHADERS.items(): glsl('layer_m_dot2.comp', out + '_dot2_llpc.spv', dot2_defines(name) + FP8_DOT2 + ['-DD4R_PORTABLE_DOT2=1'])
    glsl('layer_l_dot2.comp', 'enc0_l_dot2_llpc.spv', ['-DKIND=3', '-DDOT2_SOFT=1'] + FP8_DOT2 + ldr)
    glsl('layer_l_dot2.comp', 'dec0_l_dot2_llpc.spv', ['-DKIND=4', '-DDOT2_SOFT=1'] + FP8_DOT2)
    # the same stages with the token buffers in NGX's plane layout, for the native HIP network (vkhip/HIP, runtime_m.inc):
    # AMD's Windows driver (LLPC) crashes compiling the FP8 cooperative-matrix plane stages (enc0_l_planes.spv) and rejects
    # SPV_VALVE_mixed_float_dot_product (capability 6912) when a shader module is created, so preset L takes these there
    # (runtime_m.inc: the driver gate) and they are built with DOT2_SOFT (the f16 pair products as f32 FMAs of the f16
    # products; the int8 dot4 and the ballot swizzle are the intrinsics). The merge is the dot2 route's writer of the
    # network's tokens.
    glsl('layer_l_dot2.comp', 'enc0_l_planes_dot2.spv', ['-DKIND=3', '-DPLANES=1', '-DDOT2_SOFT=1'] + FP8_DOT2 + ldr)
    glsl('merge_l_dot2.comp', 'merge_l_dot2_planes.spv', ['-DPLANES=1'] + FP8_DOT2)
    glsl('layer_l_dot2.comp', 'dec0_l_planes_dot2.spv', ['-DKIND=4', '-DPLANES=1', '-DDOT2_SOFT=1'] + FP8_DOT2)
    for out, tile in (('post_l_dot2', 11), ('post_l_q_dot2', 16), ('post_l_c_dot2', 12)):
        glsl('post_m.comp', out + '.spv', ['-DPRESET_L=1', '-DD4R_L_DOT2=1', '-DHALF_RGB10=1', '-DDISPLAY_MV=1', f'-DTILE_W={tile}', f'-DTILE_H={tile}'] + ldr)
    for out, flags in (('down_m_dot2', []), ('down_m_rgb10_dot2', ['-DOUTPUT_RGB10=1']),
                       ('down_m_r11g11b10_dot2', ['-DOUTPUT_R11G11B10=1'])):
        glsl('down_m.comp', out + '.spv', ['-DSEG=2'] + flags + ldr)
    # RDNA3, whose native layers and stages run inside Vulkan (engine/vkhip): the texture work of the two stages around
    # them, and the final stores in f32
    glsl('enc0_l_gather.comp', 'enc0_l_gather.spv', ldr)
    glsl('dec0_l_head_wide.comp', 'dec0_l_head.spv')
    for out, tile in (('post_l_wide', 11), ('post_l_q_wide', 16), ('post_l_c_wide', 12)):
        glsl('post_m.comp', out + '.spv', ['-DPRESET_L=1', '-DHALF_RGB10=1', f'-DTILE_W={tile}', f'-DTILE_H={tile}'] + ldr)
    for define, store in (('OUTPUT_RGB10', 'rgb10'), ('OUTPUT_RGBA8', 'rgba8'), ('OUTPUT_R11G11B10', 'r11g11b10'),
                          ('OUTPUT_RGBA32F', 'rgba32f'), ('OUTPUT_BGRA8', 'bgra8'), ('OUTPUT_E5B9G9R9', 'e5b9g9r9')):
        glsl('down_m.comp', f'down_m_wide_{store}.spv', ['-DWIDE_STORE=1', f'-D{define}=1'] + ldr)
    for (define, store), (tier, hmax) in itertools.product((('', ''),) + STORES, (('', []), ('_q', ['-DHMAX_N=9', '-DHMAX_D=20']))):
        glsl('postdown_m.comp', f'postdown_l{tier}_wide{store}.spv', ['-DPRESET_L=1', '-DHALF_RGB10=1'] + hmax
             + (['-DWIDE_STORE=1', f'-D{define}=1'] if define else []) + ldr)
    if a.hip:
        package_hip(a, Ps)
        # the stages' weights as NGX uploads them, and their native kernels (kernels/tex/enc0l_net.hip, dec0l_net.hip),
        # which kernels/build.sh builds only for the RDNA3 targets that run them (engine/vkhip)
        for name, kernel in (('enc0l', f'rrlite_enc0_4x4_mvlo_{R}'), ('dec0l', 'rrlite_dec0_4x4')):
            src = a.hip / f'rrlite_{name}_net.hsaco'
            if not src.exists(): continue
            w = np.ascontiguousarray(blob_of(one(kernel))); w.tofile(a.output / f'{name}_weights.bin')
            (a.output / 'hip' / src.name).write_bytes(src.read_bytes())
    write_tuning(a, 'L')
    marker = a.output / 'ldr'
    if a.ldr: marker.write_text('1\n')
    elif marker.exists(): marker.unlink()
    for p in '01': glsl('exposure_k.comp', f'exposure_m{p}.spv', ['-DMODE=1', '-DPASS=' + p])
    if a.dxil: build_dxil(a.output, a.ldr, preset_l=True, target=a.d3d12_target)
    package_rdna3(a)
    shader_pool.wait()
    for stale in ('enc0_m.spv', 'dec0_m.spv', 'post_m.spv', 'post_m_q.spv', 'post_m_c.spv', 'enc0_m_planes.spv', 'dec0_m_planes.spv',
                  'enc0_m_dot2.spv', 'dec0_m_dot2.spv', 'post_m_dot2.spv', 'post_m_q_dot2.spv', 'post_m_c_dot2.spv',
                  'enc0_m.dxil', 'dec0_m.dxil', 'post_m.dxil', 'post_m_q.dxil', 'post_m_c.dxil'):
        (a.output / stale).unlink(missing_ok=True)
    files = (sorted(a.output.glob('*.bin')) + sorted(a.output.glob('*.spv')) + sorted(a.output.glob('*.dxil')) + sorted(a.output.glob('rdna3/*.dxil')) + sorted(a.output.glob('rdna3/*.bin')) +
             sorted(a.output.glob('hip/*.hsaco')))
    (a.output / 'model.json').write_text(json.dumps({'format': 'D4RL0002', 'preset': 'L', 'files': {str(f.relative_to(a.output)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}, indent=1))
    print(f'Compiled native preset L model in {a.output} ({blob8.size} FP8 bytes, {blob16.size} bytes of f16 data)')


def package_rdna3(a):
    if a.rdna3_enabled:
        m_d3d12_build.build(a.output, a.rdna3_math)
    else:
        # a rebuild without it must not leave a stale RDNA 3 package behind
        (a.output / 'd3d12_ml.bin').unlink(missing_ok=True)


def package_hip(a, Ps):
    """hipnet.bin: "D4RMHIP1", layer count, then per layer {kernel name[32], shift x, y, token grid divisor, weight
    offset, weight bytes} and the weight allocations as NGX uploads them (the native kernels read that layout)"""
    scale = {'enc1': 1, 'enc2': 2, 'enc3_tube': 4, 'dec2': 2, 'dec1': 1}
    blobs, head, at = [], struct.pack('<8sI4x', b'D4RMHIP1', len(Ps)), 16 + 64 * len(Ps)
    for P, name in zip(Ps, mm.ORDER):
        w = np.ascontiguousarray(P.wbuf); pad = (-w.size) % 64
        head += struct.pack('<32siiIIQQ', f'rrlite_{name}_4x4'.encode(), P.sx, P.sy, scale[name], 0, at, w.size)
        blobs += [w, np.zeros(pad, np.uint8)]; at += w.size + pad
    (a.output / 'hipnet.bin').write_bytes(head + np.concatenate(blobs).tobytes())
    (a.output / 'hip').mkdir(exist_ok=True)
    for name in sorted(set(mm.ORDER)):
        src = a.hip / f'rrlite_{name}_4x4.hsaco'
        if not src.exists(): raise ValueError(f'{src} is missing')
        (a.output / 'hip' / src.name).write_bytes(src.read_bytes())


if __name__ == '__main__':
    main()
