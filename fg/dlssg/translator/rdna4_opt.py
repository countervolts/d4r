"""RDNA 4 source transforms for the DXIL route's DLSS-G kernels: Lite (issue #88, RX 9070 XT, Lite 310.9.16) and Full
310.7.0 (the end of this text).

build_hlsl.py applies these to the generated CACHE/hlsl sources of a gfx12 cache (CACHE/arch). Each transform
matches the exact text the translator writes and raises Miss when it is not there (another DLSS-G version or a
translator change); the kernel then keeps its generated source.

The issue's tree ran the DXIL route with NVX_HLSL_FAST=1 (rt.hlsl NVX_RDNA4_FAST): its numbers and its "bit-identical"
checks are against that runtime. Here:
- always on a gfx12 cache: the changes exact by construction (2D group ids, wave64 whose halves are the kernel's 32-lane
  warps, 128-bit loads and stores of the same values, the same products in registers): aff0f846, the image kernels at the
  end of this text and the network's layers
- also always on: the direct UAV writes of 7185c71d / 6323b61a (their surface handles are launch parameters, the same
  for the whole wave) and the 2b9970f9 / d5bd8c06 rewrite (byte-identical frames)
- only with NVX_HLSL_FAST=1, like the runtime's other assumptions: the direct UAV writes of 7947c805 (they read the
  surface handle once per wave, NVX_RDNA4_FAST's wave-uniform descriptor assumption); without it, two warps a wave

Measured with [Host] AccFast=1 TexHw=1 (the defaults), so they apply to the .fa / .hw variants those load:
- aff0f846 BlendCandidatesFGLite.hw: native 2D 16x16 groups + wave64 (0.351 -> 0.277 ms)
- 7947c805 DownsampleRGBAndEstimateUIFused: surface stores as direct UAV writes + wave64 with 32-lane shuffles
  (0.224 -> 0.180 ms)
- 7185c71d Prev2CurrUnpackPull: direct UAV writes
- the network's layers: rdna4_layers.py; a k_conv_fp16_nhwc.fa it does not know: 32-bit bias loads (issue #109) and
  128-bit output stores (stvec4)
- 2b9970f9 EstimateIntermMvecsScatter: replaced by overrides/2b9970f9_fast2_unroll.hlsl (0.134 -> 0.101 ms)

Full 310.7.0 (its kernels are all called main_kernel; 1440p 2x, ms per generated frame, all exact: byte-identical frames).
With the f16 rounding in one instruction (-DNVX_AGS_F16), 32-bit heap offsets (-DNVX_OFF32; both build_hlsl.py) and the
stores without a bounds test (rt.hlsl) its kernels take 2.18 ms instead of 2.74; the Vulkan route takes 2.43. 310.9.16's
Full went from 2.68 to 2.20 and Lite from 1.48 to 1.21 before the one-instruction rounding:
- WAVE64: kernels that nothing ties to a wave size, as wave64 (0.52 -> 0.42 ms for the thirteen). The Vulkan route has
  its own list (t1/wave64-gfx12.txt), and other kernels gain there.
- 90fdbb7d (the output's pull step): its byte array in shared memory as one word per byte, no atomics; its shuffles by
  1, 2, 4, 8, 16 as xor exchanges like 99eae6a2's; two warps a wave of 64 (0.220 -> 0.142 ms)
- 99eae6a2 (BlendCandidatesFused): the xor exchanges of t1/pipe_bcf_3107.py, two warps a wave (0.211 -> 0.151 ms; the
  bandwidth of its loads and stores alone takes 0.13)
- 39e86087, 6323b61a: two warps a wave (0.100 -> 0.087 and 0.061 -> 0.053 ms)
- GROUPS: the layers whose groups share out the image's tiles in a loop (t1/_up2x.py): a number of groups that fills the
  GPU's 32 workgroup processors evenly, instead of 45, 46 and 103 (0.143 -> 0.114 ms for the four)

Full 310.9.16 has the same kernels under other names (6d656fea is 90fdbb7d, 940f071f is ca6fa2e7), but for two: 7947c805
and BlendCandidatesFused (76f335da), which is faster than 99eae6a2 as it is. 940f071f and 7947c805 with two warps a wave:
1440p 2x 1.45 -> 1.41 ms, 4x 2.94 -> 2.85 ms (310.7.0: 1.42 and 2.86), byte-identical frames. Lite, which runs 7947c805
too: 2x the same, 4x 1.148 -> 1.163 ms.
"""
import os
import re

import rdna4_layers

HERE = os.path.dirname(os.path.abspath(__file__))


class Miss(Exception):
    pass


def rep1(s, old, new, label):
    c = s.count(old)
    if c != 1:
        raise Miss('%s: expected 1 match, found %d' % (label, c))
    return s.replace(old, new, 1)


def to_2d(s, label):
    s = rep1(s, '[numthreads(NVX_BX * NVX_BY * NVX_BZ, 1, 1)]', '[numthreads(NVX_BX, NVX_BY, NVX_BZ)]', label + ' numthreads')
    return rep1(s,
                'void main(uint3 nvx_g : SV_GroupID, uint nvx_i : SV_GroupIndex)\n{\n    nvx_gid = nvx_g;\n'
                '    nvx_lid = uint3(nvx_i % NVX_BX, (nvx_i / NVX_BX) % NVX_BY, nvx_i / (NVX_BX * NVX_BY));',
                'void main(uint3 nvx_g : SV_GroupID, uint3 nvx_l : SV_GroupThreadID)\n{\n    nvx_gid = nvx_g;\n'
                '    nvx_lid = nvx_l;',
                label + ' main')


def wave64(s, label):
    return rep1(s, '[WaveSize(NVX_WAVE)]', '[WaveSize(64)]', label + ' wave64')


def sub_sust_img(s, expect, label):
    # a surface store whose handle is wave-uniform as a direct RWTexture2D<float4> write
    pat = re.compile(r'nvx_sust_p\(([^,]+), ([^,]+), ([^,]+), ([^;]+)\);')
    s2, n = pat.subn(r'nvx_img(WaveReadLaneFirst(uint(\1) & 0xfffffu))[int2(\2, \3)] = asfloat(\4);', s)
    if n != expect:
        raise Miss('%s: expected %d surface stores, found %d' % (label, expect, n))
    return s2


# shfl.sync.down within each 32-lane half of a wave64 wave: the kernel's warps stay 32 lanes wide
SHFL_DOWN_W64 = '''
uint nvx_shfl_down_w64(uint a, uint b, uint c, out bool p)
{
    uint gl = WaveGetLaneIndex();
    uint base = gl & 32u, lane = gl & 31u;
    uint segmask = (c >> 8) & 31u, cval = c & 31u;
    uint maxl = (lane & segmask) | (cval & ~segmask);
    uint j = lane + (b & 31u);
    p = j <= maxl;
    if (!p) j = lane;
    return WaveReadLaneAt(a, base | j);
}
'''


STVEC4 = re.compile(
    r"""    uint16_t h001 = nvx_f2h\(uintBitsToFloat\(0x3C23D70AU\)\);
    for \(uint e = lid; e < (\d+)u; e \+= nthr\) \{
        uint pr = e % (\d+)u, q = e / \2u, px = q % (\d+)u, py = q / \3u;
        int gx = x0 \+ int\(px\), gy = y0 \+ int\(py\);
        if \(gx >= Wo \|\| gy >= Ho\)
            continue;
        uint v = smem\[\(q \* (\d+)u >> 1\) \+ pr\];
        uint16_t lo = uint16_t\(v & 0xffffu\), hi = uint16_t\(v >> 16\);
        uint16_t ml = float16BitsToUint16\(\(uint16BitsToFloat16\(h001\) \* uint16BitsToFloat16\(lo\)\)\);
        uint16_t mh = float16BitsToUint16\(\(uint16BitsToFloat16\(h001\) \* uint16BitsToFloat16\(hi\)\)\);
        lo = float16BitsToUint16\(\(nvx_hmax\(uint16BitsToFloat16\(lo\), uint16BitsToFloat16\(ml\)\)\)\);
        hi = float16BitsToUint16\(\(nvx_hmax\(uint16BitsToFloat16\(hi\), uint16BitsToFloat16\(mh\)\)\)\);
        nvx_st_NvxU32\(op \+ uint64_t\(\(uint\(gy \* Wo \+ gx\) \* (\d+)u \+ zt \* 8u \+ pr\) \* 4u\), uint\(lo\) \| \(uint\(hi\) << 16\)\);
    \}""")


def patch_conv_stvec4(s, label):
    m = STVEC4.search(s)
    if not m:
        raise Miss(label + ': no leaky-ReLU output store')
    tot, pr_mod, px_mod, s_stride, o_stride = map(int, m.groups())
    if pr_mod % 4 or tot % 4 or o_stride % 4:
        raise Miss(label + ': output store not 128-bit aligned')
    pr4_mod = pr_mod // 4
    # nvx_hmax's NaN handling is kept: max(hv, hv * h001) only differs from it for NaN inputs, which the leaky ReLU
    # passes through either way (NaN * 0.01 is NaN)
    new = f"""    uint16_t h001 = nvx_f2h(uintBitsToFloat(0x3C23D70AU));
    f16vec2 h001_2 = f16vec2(uint16BitsToFloat16(h001), uint16BitsToFloat16(h001));
    for (uint e = lid; e < {tot // 4}u; e += nthr) {{
        uint pr4 = e % {pr4_mod}u, q = e / {pr4_mod}u, px = q % {px_mod}u, py = q / {px_mod}u;
        int gx = x0 + int(px), gy = y0 + int(py);
        if (gx >= Wo || gy >= Ho)
            continue;
        uint sb = (q * {s_stride}u >> 1) + pr4 * 4u;
        uvec4 out4;
        [unroll] for (uint j = 0u; j < 4u; j++) {{
            f16vec2 hv = unpackFloat2x16(smem[sb + j]);
            hv = max(hv, hv * h001_2);
            out4[j] = packFloat2x16(hv);
        }}
        nvx_st_NvxU32x4(op + uint64_t((uint(gy * Wo + gx) * {o_stride}u + zt * 8u + pr4 * 4u) * 4u), out4);
    }}"""
    return s[:m.start()] + new + s[m.end():]


BIAS = re.compile(r"""    for \(uint e = lid; e < (256|512)u; e \+= nthr\) \{
        uint col = e & 15u, t = e >> 8, gg = \(zt \+ t\) \* 2u \+ \(col >> 3\);
        nvx_smh_st\((\d+)u \+ e, uint16BitsToFloat16\(nvx_ld_NvxU16\(wp \+ uint64_t\(\((\d+)u \+ 128u \* gg \+ \(col & 7u\)\) \* 2u\)\)\)\);
    \}""")


def conv_bias32(s, label):
    """the bias rows two values at a time: a 16-bit store into shared memory is two atomics (rt_smem.hlsli)"""
    m = BIAS.search(s)
    if not m or len(BIAS.findall(s)) != 1:
        raise Miss(label + ' bias32: no bias loop')
    count, at, bias = map(int, m.groups())
    if at % 2 or bias % 2:
        raise Miss(label + ' bias32: not 32-bit aligned')
    new = f"""    for (uint e2 = lid; e2 < {count // 2}u; e2 += nthr) {{
        uint col2 = e2 & 7u, t = e2 >> 7, gg = (zt + t) * 2u + (col2 >> 2);
        smem[({at}u >> 1) + e2] = nvx_ld_NvxU32(wp + uint64_t(({bias}u + 128u * gg + (col2 & 3u) * 2u) * 2u));
    }}"""
    return s[:m.start()] + new + s[m.end():]


def _aff0(s, fast):
    return wave64(to_2d(s, 'aff0f846'), 'aff0f846')


def _7947(s, fast):
    if not fast:
        return _warps64(s, fast)
    s = sub_sust_img(s, 38, '7947c805')
    s = rep1(s, 'void nvx_main() {', SHFL_DOWN_W64 + 'void nvx_main() {', '7947c805 helper')
    if 'nvx_shfl_down(' not in s:
        raise Miss('7947c805: no shuffles')
    s = s.replace('nvx_shfl_down(', 'nvx_shfl_down_w64(')
    return wave64(s, '7947c805')


SUST_IMG_U_HELPER = '\nRWTexture2D<float4> nvx_img_u(uint s) { return ResourceDescriptorHeap[NVX_UAV_BASE + WaveReadLaneFirst(s)]; }\n'


def sub_sust_img_u(s, expect, label):
    # a surface store whose handle comes from nvx_p64 (wave-uniform CBV) and targets an internal float/unorm UAV
    pat = re.compile(r'nvx_sust_p\(([^,]+), ([^,]+), ([^,]+), ([^;]+)\);')
    s2, n = pat.subn(r'nvx_img_u(uint(\1) & 0xfffffu)[int2(\2, \3)] = asfloat(\4);', s)
    if n != expect:
        raise Miss('%s: expected %d surface stores, found %d' % (label, expect, n))
    return rep1(s2, '#include "rt.hlsl"\n', '#include "rt.hlsl"\n' + SUST_IMG_U_HELPER, label + ' img_u')


def vec_store2(s, expect, label):
    # merge adjacent 32-bit global stores at ptr and ptr + 4 into one 64-bit nvx_st_NvxU32x2
    lines = s.splitlines()
    out, i, count = [], 0, 0
    while i < len(lines):
        m1 = re.match(r'^(\s*)nvx_st_NvxU32\((r_rd\d+),\s*(r_r\d+)\);$', lines[i])
        if m1:
            indent, ptr, v0 = m1.groups()
            found, v1 = -1, None
            for j in range(i + 1, min(i + 7, len(lines))):
                m2 = re.match(r'^\s*nvx_st_NvxU32\(\(%s \+ 4ull\),\s*(r_r\d+)\);$' % ptr, lines[j])
                if m2:
                    found, v1 = j, m2.group(1)
                    break
                if re.search(r'\b%s\s*=|if\s*\(|goto|nvx_st_|nvx_ld_|nvx_sust|nvx_atom|barrier' % ptr, lines[j]):
                    break
            if found > 0:
                out.extend(lines[i + 1:found])
                out.append('%snvx_st_NvxU32x2(%s, uvec2(%s, %s));' % (indent, ptr, v0, v1))
                count += 1
                i = found + 1
                continue
        out.append(lines[i])
        i += 1
    if count != expect:
        raise Miss('%s: expected %d Store2 pairs, found %d' % (label, expect, count))
    return '\n'.join(out) + '\n'


def vec_load2(s, expect, label):
    # merge adjacent 32-bit global loads at ptr and ptr + 4 into one 64-bit nvx_ld_NvxU32x2
    lines = s.splitlines()
    out, i, count = [], 0, 0
    while i < len(lines):
        m1 = re.match(r'^(\s*)(r_r\d+) = nvx_ld_NvxU32\((r_rd\d+)\);$', lines[i])
        if m1:
            indent, r0, ptr = m1.groups()
            found, r1 = -1, None
            for j in range(i + 1, min(i + 10, len(lines))):
                m2 = re.match(r'^\s*(r_r\d+) = nvx_ld_NvxU32\(\(%s \+ 4ull\)\);$' % ptr, lines[j])
                if m2:
                    found, r1 = j, m2.group(1)
                    break
                if re.search(r'\b%s\s*=|if\s*\(|goto|nvx_st_|nvx_ld_|nvx_sust|nvx_atom|barrier' % ptr, lines[j]):
                    break
            if found > 0:
                out.append('%s{ uvec2 _v2 = nvx_ld_NvxU32x2(%s); %s = _v2.x; %s = _v2.y; }' % (indent, ptr, r0, r1))
                out.extend(lines[i + 1:found])
                count += 1
                i = found + 1
                continue
        out.append(lines[i])
        i += 1
    if count != expect:
        raise Miss('%s: expected %d Load2 pairs, found %d' % (label, expect, count))
    return '\n'.join(out) + '\n'


LOAD4_SEQ = re.compile(
    r'(r_r\d+) = nvx_ld_NvxU32\((r_rd\d+)\);\n'
    r'\s*(r_r\d+) = nvx_ld_NvxU32\(\(\2 \+ 4ull\)\);\n'
    r'\s*(r_r\d+) = nvx_ld_NvxU32\(\(\2 \+ 8ull\)\);\n'
    r'\s*(r_r\d+) = nvx_ld_NvxU32\(\(\2 \+ 12ull\)\);'
)


def _7e65(s, fast):
    s2, n = LOAD4_SEQ.subn(r'{ uvec4 _v4 = nvx_ld_NvxU32x4(\2); \1 = _v4.x; \3 = _v4.y; \4 = _v4.z; \5 = _v4.w; }', s)
    if n == 0:
        raise Miss('7e656600: no contiguous Load4 sequences')
    return s2


def _7185(s, fast):
    if fast:
        return sub_sust_img(s, 2, '7185c71d')
    return sub_sust_img_u(shfl_xor(_warps64(s, fast), 24, '7185c71d'), 2, '7185c71d')


def _6323(s, fast):
    return sub_sust_img_u(shfl_xor(_warps64(s, fast), 24, '6323b61a'), 2, '6323b61a')


def _ca6f(s, fast):
    return vec_load2(_wave64(s, fast), 4, 'ca6fa2e7')


def _bias32_stvec4(s, fast):
    return patch_conv_stvec4(conv_bias32(s, 'k_conv'), 'k_conv')


def _override(file):
    def f(s, fast):
        path = os.path.join(HERE, 'overrides', file)
        try:
            with open(path, encoding='utf-8') as src:
                body = src.read()
        except OSError as e:
            raise Miss('%s: %s' % (file, e))
        # the generated source's dxc line (its float modes, -DNVX_RDNA4_FAST with NVX_HLSL_FAST=1) replaces the file's
        if not (s.startswith('// dxc:') and body.startswith('// dxc:')):
            raise Miss(file + ': no dxc line')
        return s.split('\n', 1)[0] + '\n' + body.split('\n', 1)[1]
    return f


# what ties a kernel to its wave size: warp operations, the subgroup's ids and count, cooperative matrices
WAVE_BOUND = re.compile(r'nvx_shfl|nvx_sdx|nvx_clustered|gl_Subgroup|gl_NumSubgroups|NVX_NSUB|Wave[A-Z]\w*\(|[mM]atrix|Quad[A-Z]')
# rt.hlsl's shuffles stay in the 32-lane half of a wave of 64
WARP_SHUFFLE = re.compile(r'\bnvx_(?:shfl_(?:down|down_k|bfly|up|idx)|sdx)\(')


def _wave64(s, fast, warps=False):
    """the kernel as wave64 (glsl2hlsl.py's NVX_WAVE): the group's invocations do not change, only how many share a wave;
    warps: with shuffles, whose 32 lanes are then a half of the wave"""
    body = re.sub(r'//[^\n]*', '', s[s.index('void nvx_main()' if warps else '#include "rt.hlsl"'):s.index('[RootSignature(')])
    m = WAVE_BOUND.search(WARP_SHUFFLE.sub('(', body) if warps else body)
    if m:
        raise Miss('wave64: the kernel uses %s' % m[0])
    dxc, rest = s.split('\n', 1)
    # build_hlsl.py's line for a T1 kernel that fell back to its plain translation would undo it
    rest = rest.replace('#undef NVX_WAVE\n#define NVX_WAVE 32\n', '', 1)
    return dxc + '\n#undef NVX_WAVE\n#define NVX_WAVE 64\n' + rest


def _warps64(s, fast):
    return _wave64(s, fast, warps=True)


SHFL_XOR = '''
// shfl.sync.down by a power of two as an exchange with lane ^ b (t1/_shfl.py): the same value on the lanes a tree
// reduction reads in the end, and a lane swap for the GPU instead of an indexed read
uint nvx_sdx(uint a, uint b, uint c, out bool p)
{
    uint lane = NVX_WARP_LANE, segmask = (c >> 8) & 31u, cval = c & 31u;
    p = lane + b <= ((lane & segmask) | (cval & ~segmask));
    return WaveReadLaneAt(a, NVX_WARP_AT(lane ^ b));
}
'''
SHFL_DOWN = re.compile(r'nvx_shfl_down\(([^,()]+), (1|2|4|8|16)u, ([0-9]+)u, ([^()]+)\)')


def shfl_xor(s, expect, label):
    s, n = SHFL_DOWN.subn(r'nvx_sdx(\1, \2u, \3u, \4)', s)
    if n != expect:
        raise Miss('%s: expected %d shuffles, found %d' % (label, expect, n))
    return rep1(s, '#include "rt.hlsl"\n', '#include "rt.hlsl"\n' + SHFL_XOR, label + ' include')


BYTE_STORE = re.compile(r'\{ uint sh_ = \((_t\d+) & 3u\) \* 8u; InterlockedAnd\(smem\[\1 >> 2\], ~\(0xffu << sh_\)\); '
                        r'InterlockedOr\(smem\[\1 >> 2\], (\(uint\(\w+\) & 0xffu\)) << sh_\); \}')
BYTE_LOAD = re.compile(r'\(\(smem\[(\(\w+ \+ \d+u\)|\w+) >> 2\] >> \(\(\1 & 3u\) \* 8u\)\) & 0xffu\)')


def _90fd(s, fast):
    label = 'output pull'
    # the first phase keeps a 20x20 mask of bytes in shared memory, the later ones words: a byte load only ever reads
    # what a byte store wrote, so the mask can live in an array of its own, one word a byte
    s, stores = BYTE_STORE.subn(r'smem8[\1] = \2;', s)
    s, loads = BYTE_LOAD.subn(r'smem8[\1]', s)
    if (stores, loads) != (2, 25) or 'Interlocked' in s:
        raise Miss('%s: %d byte stores, %d byte loads' % (label, stores, loads))
    s = rep1(s, 'groupshared uint smem[196];\n', 'groupshared uint smem[196];\ngroupshared uint smem8[784];\n', label + ' smem')
    s = _warps64(shfl_xor(s, 32, label), fast)
    try:
        s = vec_store2(s, 4, label)
    except Miss:
        pass
    return s


def _99ea(s, fast):
    return vec_store2(_warps64(shfl_xor(s, 180, '99eae6a2'), fast), 10, '99eae6a2')


# Full 310.7.0's kernels that ran faster as wave64 on this route (RX 9070 XT); the others gained nothing or lost
# (k_element_wise 1d6dd912 and 34c059d1, k_central_block 08ccdfa2)
WAVE64 = ('920229a6_main_kernel', 'bb4e0d78_main_kernel',
          '18eeda2b_main_kernel', 'f6e77607_main_kernel', '71d62bb4_main_kernel', '6f583385_main_kernel',
          'a1000fe8_k_pooling', '4d5821c9_k_upscale', '7f2b2e87_k_upscale', '79161b8d_k_upscale',
          '6b71a77f_custom_upsample_hf_kernel', '6b71a77f_custom_upsample_hf_kernel.fa',
          # 310.9.16
          'c7af1550_Kernel_DL1Net_Input', 'c7af1550_Kernel_DL1Net_Input.hw', '62f162bb_Kernel_DL1Net_Output',
          '25b494d3_Kernel_InputMvecProcessing', 'c5e79e25_Kernel_EstimatePrev2CurrScatter', '6a891670_Kernel_Scatter3d',
          '4a622621_Kernel_Prev2CurrPushFine', '059a2302_Kernel_WarpBlendingWeights',
          '059a2302_Kernel_WarpBlendingWeights.hw', '9b79bd4e_k_initial_merge', '0d287dd0_Kernel_InitMvecQualityMask')

# kernels whose groups each make every n-th tile of the image: how many groups (three of them share a tile in 5f3520a3)
GROUPS = {
    '5f3520a3_custom_block0_conv_bot0_hf_kernel.fa': 96, 'b27e85d6_custom_block1_conv_bot0_hf_kernel.fa': 64,
    'b5286e13_custom_block1_conv_bot1_hf_kernel.fa': 96, 'c7a5b3be_custom_block0_conv_bot1_hf_kernel.fa': 96,
}


def _groups(n):
    def f(s, fast):
        if 'gl_NumWorkGroups.x' not in s:
            raise Miss('groups: no loop over the tiles')
        dxc, rest = s.split('\n', 1)
        return dxc + '\n// t1_fixed %d 1 1\n' % n + rest
    return f


def _layer(layer):
    def f(s, fast):
        out = rdna4_layers.source(layer, s)
        if out is None:
            raise Miss('layer: not a T1 kernel with matrices')
        return out
    return f


def _2b99(s, fast):
    return _override('2b9970f9_fast2_unroll.hlsl')(s, fast)


# generated source name (CACHE/hlsl/<module8>_<entry><variant>.hlsl) -> transform
TRANSFORMS = {
    'aff0f846_Kernel_BlendCandidatesFGLite.hw': _aff0,
    '7947c805_Kernel_DownsampleRGBAndEstimateUIFused': _7947,
    '7185c71d_Kernel_Prev2CurrUnpackPull': _7185,
    '2b9970f9_Kernel_EstimateIntermMvecsScatter': _2b99,
    'd5bd8c06_main_kernel': _2b99,
    '90fdbb7d_main_kernel': _90fd,
    '6d656fea_Kernel_OutputPull': _90fd,
    '99eae6a2_main_kernel': _99ea,
    '39e86087_main_kernel': _warps64,
    '6323b61a_main_kernel': _6323,
    'ca6fa2e7_main_kernel': _ca6f,
    '940f071f_Kernel_OutputPushFine': _ca6f,
    '7e656600_k_element_wise': _7e65,
    **{name: _wave64 for name in WAVE64},
    **{name: _groups(n) for name, n in GROUPS.items()},
    **{name: _layer(layer) for name, layer in rdna4_layers.LAYERS.items()},
}
# the k_conv_fp16_nhwc.fa kernels rdna4_layers.py does not know: the 32-bit bias loads and the 128-bit output store
CONV_SUFFIX = '_k_conv_fp16_nhwc.fa'


def apply(name, text, fast=False):
    """(new text, None) when a transform applied, (text, reason) when it did not, (text, None) for other kernels."""
    f = TRANSFORMS.get(name)
    if f is None and name.endswith(CONV_SUFFIX):
        f = _bias32_stvec4
    if f is None:
        return text, None
    try:
        return f(text, fast), None
    except Miss as e:
        return text, str(e)
