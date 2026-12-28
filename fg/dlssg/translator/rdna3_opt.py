"""RDNA 3 source transforms for the DXIL route's DLSS-G kernels (RX 7700 XT, AMD's Windows driver, 2026-12-22).

build_hlsl.py applies these to the generated CACHE/hlsl sources of a gfx11 cache (CACHE/arch), like rdna4_opt.py on RDNA 4
(NVX_HLSL_RDNA3_OPT=0 skips them): a transform matches the exact text the translator writes and leaves the kernel alone when
it is not there. The Vulkan route's sources do not change. With them all of Full's convolutions run on the DXIL route, and
the host no longer starts launch groups on RDNA 3 (groupsFirst), which saves most hand-offs to Vulkan and back. The frames stay
byte-identical.

- weights_from_memory: a convolution's weights go from their buffer into the matrix registers. The Vulkan kernels stage them
  in shared memory first, which puts five Full kernels (b0_conv0, b0_conv1, b0_conv2, b0_bot0, b1_bot0) over D3D12's 32 KiB
  of it (33,632 to 61,280 bytes): DXC refuses them, and the host runs them on the Vulkan route in the middle of its D3D12
  list. The same values in the same register order, so the same sums. A step's loads start before the products of the step
  before it.
- loads_ahead: DL1Net's 3x3 convolutions (Full and Lite) load all operands of a column before its products, and the next input
  chunk before this chunk's. In the generator's order every product waited for its own loads.
- literal_zero: nvx_cvt_f16(0.0) is ambiguous in HLSL (a literal converts to half, float and double alike)
- separate_products: the four hf convolutions and three k_upscale kernels interpolate with binary16 a * b + c * d. AMD's D3D12
  compiler fuses a product into the sum, also when the source says precise, and its Vulkan compiler does not: one rounding
  less, other images. A zero that the compiler does not know between the product and the sum keeps the Vulkan route's result.

build_hlsl.py also adds -DNVX_OFF32 (rt.hlsl: 32-bit heap offsets) to every kernel.

BlendCandidatesFused of DLSS-G 310.7.0 (99eae6a2) stays on the Vulkan route. It converts, but AMD's D3D12 compiler has no fused
multiply-add for its fma (two roundings instead of one), and single frames came out different.

Of the convolutions only the normal mode's (NAME.fa) change. Exact mode's round after every product, and on the DXIL
route that is slower than the hand-offs it saves: 1440p 2x took 17.8 ms instead of 9.8 with the block convolutions there, and
36.7 ms with the k_conv kernels as well (same frames). They keep their source, which DXC refuses, and so the Vulkan route.

- sweep (rdna3_sweep.py; NVX_HLSL_RDNA3_SWEEP=0 skips it): eight of DL2Net's convolutions as row sweeps, kernels of
  their own instead of a transform. The same chain of products for every output element, so the same bytes.
"""
import os
import re

import rdna3_sweep

SWEEP = os.environ.get('NVX_HLSL_RDNA3_SWEEP') != '0'

STAGE = re.compile(
    r'    for \(uint e = lid; e < \d+u; e \+= [^\n]+\) \{\n'
    r'        uint kh = e & 1u, n = \(e >> 1\) & 15u, q = e >> 5, nt = q % (\d+)u, s = q / \1u;\n'
    r'        uint z = \(([^\n]+?) \+ nt\) \* 2u \+ \(n >> 3\);\n'
    r'        \{ uvec4 v_ = nvx_ld_NvxU32x4\(wp \+ uint64_t\(\(z \* (\d+)u \* 128u \+ s \* 128u \+ kh \* 64u \+ \(n & 7u\) \* 8u\) \* 2u\)\); '
    r'uint d_ = \((\d+)u \+ s \* (\d+)u \+ nt \* 16u \+ n \* (\d+)u \+ kh \* 8u\) >> 1; [^\n]*\n'
    r'    \}\n')
CHAIN = re.compile(
    r'    \[unroll\] for \(uint s = 0u; s < (?P<n>\d+)u; s\+\+\) \{\n(?P<index>        uint t = [^\n]+\n        uint ky = [^\n]+\n)'
    r'        Matrix16 a;\n        a = (?P<a>[^\n]+);\n        Matrix16 b;\n(?P<b>        \{ uint4 l_ = .*?\}\n)'
    r'        acc = matrixMultiplyAdd\(a, b, acc\);\n(?P<round>[^\n]*)\n    \}\n', re.S)
WORDS = re.compile(r'(#define NVX_SMEM_WORDS_U \(\()(\d+)(\)\)\n#define NVX_SMEM_WORDS_H \(\(\()(\d+)'
                   r'(\) \+ 1u\) / 2u\)\n#define NVX_SMEM_WORDS_V \(\()(\d+)(\) \* 4u\)\n)')


def weights_from_memory(text):
    """(new text, None), or (text, why not)"""
    stage = STAGE.findall(text)
    if len(stage) != 1:
        return text, '%d weight staging loops' % len(stage)
    tiles, zt, steps, base, step, column = stage[0]
    steps, base, step, column = int(steps), int(base), int(step), int(column)
    if step != 16 * column:
        return text, 'weight columns not dense'
    use = ('        Matrix16 b;\n        b = matrixSharedLoad(MatrixB16 | 0x80u, ((%du + s * %du + nt * 16u) / 2u), ((%du) / 2u));\n'
           % (base, step, column))
    loop = '    [unroll] for (uint s = 0u; s < %du; s++) {\n' % steps
    words = WORDS.findall(text)
    if text.count(use) != 1 or text.count(loop) != 1 or text.count('matrixSharedLoad(MatrixB16') != 1 or len(words) != 1:
        return text, 'another form of the convolution'
    source = text
    size, end, total = steps * step, base + steps * step, int(words[0][3])
    text = STAGE.sub('', text)
    # B[k][n], n = the invocation of 16 (both halves of the wave alike): the values k = 0..7 and 8..15 are 16 bytes each
    text = text.replace(loop, '    // the weights of column n: steps of 256 bytes from here (the offset clamped as nvx_off does)\n'
                              '    uint wn_ = gl_SubgroupInvocationID & 15u;\n'
                              '    uint wo_ = min(nvx_off(wp) + ((((%s) + nt) * 2u + (wn_ >> 3)) * %du * 128u + (wn_ & 7u) * 8u) * 2u, nvx_ext.memLast - %du);\n'
                              % (zt, steps, 256 * steps) + loop)
    text = text.replace(use, '        Matrix16 b;\n'
                             '        { uint4 l_ = nvx_mem.Load4(wo_ + s * 256u), h_ = nvx_mem.Load4(wo_ + s * 256u + 128u);\n'
                             '          b.reg[0] = l_.x; b.reg[1] = l_.y; b.reg[2] = l_.z; b.reg[3] = l_.w;\n'
                             '          b.reg[4] = h_.x; b.reg[5] = h_.y; b.reg[6] = h_.z; b.reg[7] = h_.w; }\n')

    # what came after the weights in shared memory moves down, also where a variable holds the offset (stg)
    left = []

    def moved(line):
        old = [int(n) for n in re.findall(r'\b(\d+)u\b', line) if end <= int(n) <= total]
        if not old:
            return line
        if 'smem[' not in line and 'nvx_smh_' not in line and 'matrixShared' not in line and not re.match(r' *uint stg = \d+u \+ w \* 256u;$', line):
            left.append(line.strip())
            return line
        return re.sub(r'\b(\d+)u\b', lambda m: '%du' % (int(m[1]) - size) if end <= int(m[1]) <= total else m[0], line)
    moved_text = '\n'.join(moved(line) for line in text.split('\n'))
    if left:
        return source, 'an offset behind the weights in another form: ' + left[0]
    text = moved_text
    chain = CHAIN.search(text)
    if not chain:
        return source, 'another form of the products'
    # a step's operands start to load before the products of the step before it: the products wait less for memory. The loop
    # counter has to be an int: with a uint DXC leaves the loop as it is, without a warning, and the arrays in memory (50 times slower)
    text = text[:chain.start()] + (
        '    Matrix16 aq_[%(n)s], bq_[%(n)s];\n'
        '    [unroll] for (int s_ = 0; s_ < %(end)s; s_++) {\n'
        '        if (s_ < %(n)s) {\n        uint s = uint(s_);\n%(index)s%(b)s        aq_[s] = %(a)s;\n        }\n'
        '        if (s_ > 0) {\n        acc = matrixMultiplyAdd(aq_[s_ - 1], bq_[s_ - 1], acc);\n%(round)s\n        }\n    }\n'
        % {**chain.groupdict(), 'end': int(chain['n']) + 1, 'b': chain['b'].replace('b.reg', 'bq_[s].reg')}) + text[chain.end():]
    text = WORDS.sub(lambda m: '%s%d%s%d%s%d%s' % (m[1], (total - size + 1) // 2, m[3], total - size, m[5], (total - size + 7) // 8, m[7]), text)
    return text, None


PRODUCT = re.compile(r'^( +(?:uint )?r\w+ = packFloat2x16\(unpackFloat2x16\(r\w+\) \* unpackFloat2x16\(r\w+\)\));$', re.M)
# the upscales a launch group begins with (dl1_dec4, dl1_dec16, dl1_dec8): on the Vulkan route until the host stopped
# starting groups on RDNA 3. 38ebc163's upscale always ran on the DXIL route, fused: it stays as it is.
# DL1Net's 3x3 convolutions (fg/dlssg/t1/dl1_conv_*.py)
KCONV3 = re.compile(r'(fcda7303|6f0f48f8|8e067766|43c9ce68)_k_conv_fp16_nhwc\.fa$')
UPSCALE = re.compile(r'(4d5821c9|79161b8d|7f2b2e87)_k_upscale$')


def separate_products(text, count):
    """(new text, None), or (text, why not)"""
    new, n = PRODUCT.subn(r'\1 ^ nvx_opaque_zero();', text)
    return (new, None) if n == count else (text, '%d products in the interpolation' % n)


# a 3x3 k_conv's loop over the input chunks: LOADS (chunk cl to registers), the barrier that frees shared memory, the stores,
# a barrier, then for each column kx the steps ky: B and R rows of A from shared memory, R products
CHUNKS = re.compile(
    r'(?P<head>(?:    for \(uint kx_ = 0u; kx_ < 3u; kx_\+\+\) \{\n)?    for \(uint c = 0u; c < (?P<nch>\d+)u; c\+\+\) \{\n        uint s = [^\n]+;\n)'
    r'\n        \{\n        uint cl = c;(?P<loads>\n.*?\n        \})\n        \}(?P<stores>\n        GroupMemoryBarrierWithGroupSync\(\);\n.*?\n'
    r'        GroupMemoryBarrierWithGroupSync\(\);)\n', re.S)
STEPS = re.compile(
    r'\[unroll\] for \(uint ky = 0u; ky < 3u; ky\+\+\)\n                \{\n                    Matrix16 b;\n                    b = (?P<b>matrixSharedLoad\([^\n]+\));\n'
    r'                    \[unroll\] for \(uint i = 0u; i < (?P<r>\d+)u; i\+\+\) \{\n                        uint row = (?P<row>[^\n]+) \+ i;\n                        Matrix16 a;\n'
    r'                        a = (?P<a>matrixSharedLoad\([^\n]+\));\n                        acc\[i\] = matrixMultiplyAdd\(a, b, acc\[i\]\);\n(?P<round>[^\n]*)\n                    \}\n                \}')


def loads_ahead(text):
    """a 3x3 k_conv: the next chunk's loads start before this chunk's products (as its generator's PF=1), and a column's three B
    and R + 2 rows of A are loaded before its products. The same products in the same order"""
    steps = STEPS.findall(text)
    if len(steps) != 1 or '(row + ky)' not in STEPS.search(text)['a']:
        return text, 'steps not found'
    m = STEPS.search(text)
    r = int(m['r'])
    text = text[:m.start()] + (
        '{\n                    Matrix16 b[3]; Matrix16 a[%d];\n'
        '                    [unroll] for (uint ky = 0u; ky < 3u; ky++) b[ky] = %s;\n'
        '                    [unroll] for (uint j = 0u; j < %du; j++) { uint row = %s + j; a[j] = %s; }\n'
        '                    [unroll] for (uint ky = 0u; ky < 3u; ky++) [unroll] for (uint i = 0u; i < %du; i++) { acc[i] = matrixMultiplyAdd(a[i + ky], b[ky], acc[i]);\n'
        '%s\n                    }\n                }' % (r + 2, m['b'], r + 2, m['row'], m['a'].replace('(row + ky)', '(row)'), r, m['round'])) + text[m.end():]
    if 'uint cl = (s + 1u) %' in text:
        return text, None   # (loads ahead already)
    m = CHUNKS.search(text)
    if not m or len(CHUNKS.findall(text)) != 1:
        return text, 'chunk loop not found'
    n = int(m['nch'])
    total = 3 * n if 'kx_' in m['head'] else n
    return (text[:m.start()] + '    {\n        uint cl = 0u;' + m['loads'] + '\n    }\n' + m['head'] + m['stores'] +
            '\n        if (s + 1u < %du) {\n            uint cl = (s + 1u) %% %du;' % (total, n) + m['loads'] + '\n        }\n' + text[m.end():]), None


def apply(name, text):
    """(new text, None) when a transform applied, (text, reason) when it did not, (text, None) for other kernels."""
    if SWEEP and (sweep := rdna3_sweep.kernel(name)):
        return sweep, None
    if UPSCALE.match(name):
        return separate_products(text, 24)
    if KCONV3.match(name):
        new, missed = loads_ahead(text)
        return (text, missed) if missed else (new, None)
    hf = re.search(r'_custom_block\d_conv_bot([01])_hf_kernel\.fa$', name)
    if not hf:
        return weights_from_memory(text) if re.search(r'_custom_block\d_conv\d(_c8)?_kernel\.fa$', name) else (text, None)
    # all of them or none: half a transform would compile and give other images
    new, missed = separate_products(text.replace('nvx_cvt_f16(0.0)', 'nvx_cvt_f16(0.0f)'), 6)   # literal_zero
    if not missed and hf[1] == '0':
        new, missed = weights_from_memory(new)
    return (text, missed) if missed else (new, None)
