"""RDNA 4: DLSS-G's network layers on the DXIL route with their weights in registers (overrides/rdna4_layer.hlsl).

rdna4_opt.py replaces the body of the T1 kernels below (their .fa variants, the fp32 accumulation that is the default) by
that template. The products and their order are the T1 kernels', so the frames are the same bits; only the shape differs:
`rows` image rows and `tiles` output channel tiles (waves) a group, for which the source carries its own t1_block and
t1_grid lines (cubin_d3d12.cpp dxShape), next to those of the cached Vulkan kernel.

RX 9070 XT, 1440p: Full's layers from 0.75 to 0.42 ms a frame, Lite's from 0.29 to 0.24.
"""
import collections
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, 'overrides', 'rdna4_layer.hlsl')

# kind: 'dl1' k_conv_fp16_nhwc | 'pool' a block's convPre / conv0 / conv1, a 2x2 mean after it | 'conv2' with its residual
# ks: kernel size; cin, cout: channels; bias: its place in dl1's weights (halves)
# dense: cin channels a pixel side by side (else rounded up to 16); oihw: the weights as [oc][ky][kx][c]
# order: the T1 kernel's order of the products, outermost first (y, x: taps; c: 16 inputs; C: 32 inputs)
# grid: NVIDIA's grid of the layer, y and z: the image rows and channel tiles a group stood for
# rows, tiles: a group's image rows and waves; window: steps the weights are loaded ahead
Layer = collections.namedtuple('Layer', 'kind ks cin cout grid rows tiles window order bias act dense oihw')


def _dl1(ks, cin, cout, bias, grid, rows, tiles, window, order='cxy', act='leaky'):
    return Layer('dl1', ks, cin, cout, grid, rows, tiles, window, order, bias, act, False, False)


def _pool(cin, cout, grid, rows, tiles, window, dense=False, oihw=False):
    return Layer('pool', 3, cin, cout, grid, rows, tiles, window, 'yxc', 0, 'leaky', dense, oihw)


def _conv2(c, grid, rows, tiles):
    return Layer('conv2', 3, c, c, grid, rows, tiles, 9 * c // 16, 'Cyxc', 0, 'leaky', False, False)


LAYERS = {
    'fcda7303_k_conv_fp16_nhwc.fa': _dl1(3, 48, 32, 27648, (12, 2), 4, 2, 27),
    '6f0f48f8_k_conv_fp16_nhwc.fa': _dl1(3, 64, 128, 147456, (1, 8), 4, 4, 36),
    '43c9ce68_k_conv_fp16_nhwc.fa': _dl1(3, 128, 128, 294912, (2, 8), 4, 4, 36),
    '8e067766_k_conv_fp16_nhwc.fa': _dl1(3, 128, 256, 589824, (1, 8), 2, 4, 36, order='xcy'),
    '97d6598f_k_conv_fp16_nhwc.fa': _dl1(1, 32, 32, 2048, (4, 2), 4, 2, 2),
    '07993acc_k_conv_fp16_nhwc.fa': _dl1(1, 32, 16, 1024, (4, 1), 2, 1, 2, act='none'),
    '03cff5c4_k_conv_fp16_nhwc.fa': _dl1(1, 64, 32, 4096, (4, 2), 2, 2, 4),
    '8a0bffe1_k_conv_fp16_nhwc.fa': _dl1(1, 64, 64, 8192, (2, 4), 2, 4, 4),
    '2555f8db_k_conv_fp16_nhwc.fa': _dl1(1, 32, 64, 4096, (2, 4), 4, 4, 2),
    '23aab3e6_k_conv_fp16_nhwc.fa': _dl1(1, 128, 128, 32768, (4, 1), 4, 2, 8),
    '299399c1_k_conv_fp16_nhwc.fa': _dl1(1, 128, 64, 16384, (1, 2), 4, 4, 8),
    'a9c155ea_k_conv_fp16_nhwc.fa': _dl1(1, 128, 128, 32768, (1, 8), 2, 4, 8),
    'e9742383_k_conv_fp16_nhwc.fa': _dl1(1, 256, 128, 65536, (4, 1), 1, 1, 16),
    '6f38b9a8_k_conv_fp16_nhwc.fa': _dl1(1, 256, 256, 131072, (4, 1), 1, 1, 16),
    '10f7d864_k_conv_fp16_nhwc.fa': _dl1(1, 256, 512, 262144, (4, 1), 2, 1, 16),
    '5857a9d2_k_conv_fp16_nhwc.fa': _dl1(1, 512, 256, 262144, (1, 1), 2, 1, 32),
    '0d411707_custom_block0_convPre_kernel.fa': _pool(10, 32, (4, 2), 8, 2, 6, dense=True),
    'b79f8d20_custom_block0_conv0_c8_kernel.fa': _pool(32, 32, (4, 2), 4, 2, 18),
    '7040b327_custom_block0_conv1_kernel.fa': _pool(32, 64, (2, 4), 4, 4, 18),
    'ff1be329_custom_block0_conv2_kernel.fa': _conv2(64, (2, 4), 2, 4),
    '8562841e_custom_block1_conv0_kernel.fa': _pool(18, 16, (4, 1), 4, 1, 12, dense=True, oihw=True),
    'c39431b3_custom_block1_conv1_kernel.fa': _pool(16, 32, (4, 2), 4, 2, 9),
    '8a9652e8_custom_block1_conv2_kernel.fa': _conv2(32, (4, 2), 4, 2),
}

# where each kind's parameters are: input, height, width, output, the output's height and width, and the words from a pixel to
# the next in the input and in the output (conv2: the residual and its flag; its output has the input's size)
PARAMETERS = {
    ('dl1', 1): dict(P_IN='8u', P_W='16u', P_H='20u', P_OUT='24u', P_WO='32u', P_HO='36u', P_CIN='(CIN / 2u)', P_COUT='(COUT / 2u)'),
    ('dl1', 3): dict(P_IN='8u', P_W='16u', P_H='20u', P_OUT='32u', P_WO='40u', P_HO='44u', P_CIN='(CIN / 2u)', P_COUT='(COUT / 2u)'),
    ('pool', 3): dict(P_IN='32u', P_H='44u', P_W='48u', P_OUT='56u', P_HO='68u', P_WO='72u', P_CIN='(nvx_p32(52u) >> 1)',
                      P_COUT='(nvx_p32(16u) >> 1)'),
    ('conv2', 3): dict(P_IN='32u', P_H='52u', P_W='56u', P_OUT='64u', P_HO='52u', P_WO='56u', P_CIN='(CIN / 2u)',
                       P_COUT='(nvx_p32(28u) >> 1)', P_RES='40u', P_RESON='88u'),
}
# step s of the products -> its tap and its 16 inputs, by order (N: 16-input blocks a tap)
ORDERS = {
    'cxy': ('(s / 3u % 3u)', '(s % 3u)', '(s / 9u)'),
    'xcy': ('(s / (3u * N))', '(s % 3u)', '(s / 3u % N)'),
    'yxc': ('(s / N % 3u)', '(s / N / 3u)', '(s % N)'),
    'Cyxc': ('(s % 18u / 2u % 3u)', '(s % 18u / 6u)', '(s / 18u * 2u + s % 2u)'),
    'yc': ('0u', '(s / N)', '(s % N)'),                            # dense: a row's taps are one run
}


def source(layer, text):
    """the kernel's HLSL (glsl2hlsl.py's, which gives the flags and the entry point) with the template as its body, or None"""
    entry = text.find('// A flat group')
    if not text.startswith('// dxc: ') or 'matrixMultiplyAdd' not in text or entry < 0:
        return None
    n = (3 * layer.cin + 15) // 16 if layer.dense else (layer.cin + 15) // 16
    taps = 3 if layer.dense else layer.ks ** 2
    tap_x, tap_y, chunk = ('0u', '0u', '(s)') if layer.ks == 1 else ORDERS['yc' if layer.dense else layer.order]
    cin = layer.cin if layer.dense else 16 * n
    # words of an input row. dense: the last pixel's operand reads past its three taps (its weights are 0 there), so the row has
    # those words too: what shared memory holds at first can be an infinity, and 0 times that is not 0
    row = (max(18 * (cin // 2), 15 * (cin // 2) + 8 * n) + 3) // 4 * 4 if layer.dense else 18 * (cin // 2 + 2)
    parameters = PARAMETERS[layer.kind, layer.ks]
    names = {
        'DL1': int(layer.kind == 'dl1'), 'POOL': int(layer.kind == 'pool'), 'RESIDUAL': int(layer.kind == 'conv2'),
        'DENSE': int(layer.dense), 'OIHW': int(layer.oihw), 'KS': '%du' % layer.ks, 'CIN': '%du' % cin,
        'COUT': '%du' % layer.cout, 'ROW': '%du' % row, 'S': '%du' % (taps * n), 'N': '%du' % n, 'R': '%du' % layer.rows, 'NT': '%du' % layer.tiles,
        'WIN': '%du' % layer.window, 'BIAS': '%du' % layer.bias, 'LEAKY': str(layer.act == 'leaky').lower(),
        'CLAMP': str(layer.kind != 'dl1').lower(), 'TAP_X(s)': tap_x, 'TAP_Y(s)': tap_y, 'CHUNK(s)': chunk, **parameters}
    shared = 0 if layer.ks == 1 else row * (layer.rows + 2)
    # the pointers' places, for cubin_d3d12.cpp dxCollectExactP64Offsets
    pointers = [0] + [int(parameters[p][:-1]) for p in ('P_IN', 'P_RES', 'P_OUT') if p in parameters] + ([] if layer.kind == 'dl1' else [8])
    head = ['// t1_block 32 %d 1' % layer.tiles,
            '// t1_grid 1 %d %d %d %d %d' % (1 if layer.kind == 'dl1' else 2, layer.grid[0], layer.rows, layer.grid[1], layer.tiles),
            '// a layer of overrides/rdna4_layer.hlsl (rdna4_layers.py)', '// pointer parameters: ' + ' '.join(map(str, sorted(pointers))),
            '#undef NVX_WAVE', '#define NVX_WAVE 32', '#include "rt.hlsl"']
    head += ['#define D4R_WMMA_SHARED_WORDS %du' % shared] if shared else []
    head += ['#include "ags_wmma.hlsli"', '#define smem matrixShared'] + ['#define %s %s' % kv for kv in names.items()]
    with open(TEMPLATE, encoding='utf-8') as f:
        body = f.read()
    return text.split('\n', 1)[0] + '\n' + '\n'.join(head) + '\n' + body + '\n' + text[entry:]
