"""RDNA 4 source transforms for the DXIL route's DLSS-G Lite kernels (issue #88, RX 9070 XT, Lite 310.9.16).

build_hlsl.py applies these to the generated CACHE/hlsl sources of a gfx12 cache (CACHE/arch). Each transform
matches the exact text the translator writes and raises Miss when it is not there (another DLSS-G version or a
translator change); the kernel then keeps its generated source.

The issue's tree ran the DXIL route with NVX_HLSL_FAST=1 (rt.hlsl NVX_RDNA4_FAST): its numbers and its "bit-identical"
checks are against that runtime. Here:
- always on a gfx12 cache: the changes exact by construction (2D group ids, wave64 without cross-lane operations,
  128-bit loads and stores of the same values): aff0f846 and the k_conv_fp16_nhwc.fa kernels
- only with NVX_HLSL_FAST=1, like the runtime's other assumptions: the direct UAV writes of 7947c805 / 7185c71d (they
  read the surface handle once per wave, NVX_RDNA4_FAST's wave-uniform descriptor assumption), the 2b9970f9 rewrite
  (written against NVX_RDNA4_FAST's texture helpers) and the 8e067766 loop order (max 1/1023 on the issue's captures)

Measured with [Host] AccFast=1 TexHw=1 (the defaults), so they apply to the .fa / .hw variants those load:
- aff0f846 BlendCandidatesFGLite.hw: native 2D 16x16 groups + wave64 (0.351 -> 0.277 ms)
- 7947c805 DownsampleRGBAndEstimateUIFused: surface stores as direct UAV writes + wave64 with 32-lane shuffles
  (0.224 -> 0.180 ms)
- 7185c71d Prev2CurrUnpackPull: direct UAV writes
- k_conv_fp16_nhwc.fa: 128-bit weight loads (wv4), 128-bit output stores (stvec4), 32-bit bias loads (fcda7303)
- 2b9970f9 EstimateIntermMvecsScatter: replaced by overrides/2b9970f9_fast2_unroll.hlsl (0.134 -> 0.101 ms)
"""
import os
import re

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
    return rep1(s, '[WaveSize(32)]', '[WaveSize(64)]', label + ' wave64')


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


def patch_conv_wv4(s, nthr, nt, C, smem_base, label):
    n_wv4 = 9 * nt * 32
    it_cnt = (n_wv4 + nthr - 1) // nthr
    s = rep1(s, 'uint wv[9];', 'uvec4 wv4[%d];' % it_cnt, label + ' wv decl')
    old_ld = f"""        [unroll] for (uint it = 0u; it < 9u; it++) {{
            uint e = min(lid + it * {nthr}u, 9u * {nt}u * 128u - 1u);
            uint kp = e & 7u, n = (e >> 3) & 15u, q = e >> 7, t = q % {nt}u, tap = q / {nt}u;
            uint kx = tap / 3u, ky = tap % 3u, gg = (zt + t) * 2u + (n >> 3), k = kp * 2u;
            uint blk = ((gg * 3u + ky) * 3u + kx) * {C}u + cl;
            uint pos = 16u * (n & 7u) + 4u * ((k & 7u) >> 1) + ((k & 8u) != 0u ? 2u : 0u);
            wv[it] = nvx_ld_NvxU32(wp + uint64_t((blk * 128u + pos) * 2u));
        }}"""
    t_expr = '0u' if nt == 1 else 'q & 1u'
    tap_expr = 'e2 >> 5' if nt == 1 else 'q >> 1'
    new_ld = f"""        [unroll] for (uint it = 0u; it < {it_cnt}u; it++) {{
            uint e2 = min(lid + it * {nthr}u, {n_wv4}u - 1u);
            uint hn = e2 & 1u, n = (e2 >> 1) & 15u, q = e2 >> 5, t = {t_expr}, tap = {tap_expr};
            uint kx = tap / 3u, ky = tap % 3u, gg = (zt + t) * 2u + (n >> 3);
            uint blk = ((gg * 3u + ky) * 3u + kx) * {C}u + cl;
            uint pos = 16u * (n & 7u) + hn * 8u;
            wv4[it] = nvx_ld_NvxU32x4a4(wp + uint64_t((blk * 128u + pos) * 2u));
        }}"""
    old_st = f"""        [unroll] for (uint it = 0u; it < 9u; it++) {{
            uint e = lid + it * {nthr}u;
            uint kp = e & 7u, n = (e >> 3) & 15u, q = e >> 7, t = q % {nt}u, tap = q / {nt}u;
            if (e < 9u * {nt}u * 128u)
                smem[(({smem_base}u + (tap * {nt}u + t) * 256u + n * 16u) >> 1) + kp] = wv[it];
        }}"""
    new_st = f"""        [unroll] for (uint it = 0u; it < {it_cnt}u; it++) {{
            uint e2 = lid + it * {nthr}u;
            if (e2 < {n_wv4}u) {{
                uint hn = e2 & 1u, n = (e2 >> 1) & 15u, q = e2 >> 5, t = {t_expr}, tap = {tap_expr};
                uint sb = (({smem_base}u + (tap * {nt}u + t) * 256u + n * 16u) >> 1) + hn * 2u;
                smem[sb + 0u] = wv4[it].x;
                smem[sb + 1u] = wv4[it].z;
                smem[sb + 4u] = wv4[it].y;
                smem[sb + 5u] = wv4[it].w;
            }}
        }}"""
    c = s.count(old_ld)
    if c not in (1, 2):
        raise Miss('%s: expected 1-2 weight loads, found %d' % (label, c))
    s = s.replace(old_ld, new_ld)
    return rep1(s, old_st, new_st, label + ' wv store')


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


def fcda_bias32(s, label):
    return rep1(s, """    for (uint e = lid; e < 512u; e += nthr) {
        uint col = e & 15u, t = e >> 8, gg = (zt + t) * 2u + (col >> 3);
        nvx_smh_st(12384u + e, uint16BitsToFloat16(nvx_ld_NvxU16(wp + uint64_t((27648u + 128u * gg + (col & 7u)) * 2u))));
    }""", """    {
        uint e2 = lid;
        uint col2 = e2 & 7u, t = e2 >> 7, gg = (zt + t) * 2u + (col2 >> 2);
        smem[(12384u >> 1) + e2] = nvx_ld_NvxU32(wp + uint64_t((27648u + 128u * gg + (col2 & 3u) * 2u) * 2u));
    }""", label + ' bias32')


def conv_8e06_ckxky(s, label):
    # channels outside, taps inside: no 3x reloads of the input row (not exact: max 1/1023 on the issue's captures)
    s = rep1(s, '    for (uint kx_ = 0u; kx_ < 3u; kx_++) {\n    for (uint c = 0u; c < 8u; c++) {\n        uint s = kx_ * 8u + c;',
             '    for (uint c = 0u; c < 8u; c++) {\n        uint s = c;', label + ' head')
    s = rep1(s, 'if (s + 1u < 24u) {', 'if (s + 1u < 8u) {', label + ' prefetch')
    s = rep1(s, 'uint kx = kx_;', '[unroll] for (uint kx = 0u; kx < 3u; kx++) {', label + ' kx')
    return rep1(s, """                        { /* fast accumulation: no per-step fp16 rounding of acc[i] (NVX_T1_ACC=fast) */ }
                    }
                }
    }
    }""", """                        { /* fast accumulation: no per-step fp16 rounding of acc[i] (NVX_T1_ACC=fast) */ }
                    }
                }
        }
    }""", label + ' tail')


def _aff0(s, fast):
    return wave64(to_2d(s, 'aff0f846'), 'aff0f846')


def _fast_only(f):
    def g(s, fast):
        if not fast:
            return s   # not a miss: these need NVX_HLSL_FAST=1
        return f(s, fast)
    return g


def _7947(s, fast):
    s = sub_sust_img(s, 38, '7947c805')
    s = rep1(s, 'void nvx_main() {', SHFL_DOWN_W64 + 'void nvx_main() {', '7947c805 helper')
    if 'nvx_shfl_down(' not in s:
        raise Miss('7947c805: no shuffles')
    s = s.replace('nvx_shfl_down(', 'nvx_shfl_down_w64(')
    return wave64(s, '7947c805')


def _7185(s, fast):
    return sub_sust_img(s, 2, '7185c71d')


def _conv(nthr, nt, C, smem_base, bias=False, ckxky=False):
    def f(s, fast):
        label = 'k_conv %d/%d/%d' % (nthr, nt, C)
        if bias:
            s = fcda_bias32(s, label)
        if ckxky and fast:
            s = conv_8e06_ckxky(s, label)
        s = patch_conv_wv4(s, nthr, nt, C, smem_base, label)
        return patch_conv_stvec4(s, label)
    return f


def _stvec4(s, fast):
    return patch_conv_stvec4(s, 'k_conv')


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


# generated source name (CACHE/hlsl/<module8>_<entry><variant>.hlsl) -> transform
TRANSFORMS = {
    'aff0f846_Kernel_BlendCandidatesFGLite.hw': _aff0,
    '7947c805_Kernel_DownsampleRGBAndEstimateUIFused': _fast_only(_7947),
    '7185c71d_Kernel_Prev2CurrUnpackPull': _fast_only(_7185),
    '2b9970f9_Kernel_EstimateIntermMvecsScatter': _fast_only(_override('2b9970f9_fast2_unroll.hlsl')),
    'fcda7303_k_conv_fp16_nhwc.fa': _conv(256, 2, 3, 7776, bias=True),
    '6f0f48f8_k_conv_fp16_nhwc.fa': _conv(256, 2, 4, 7776),
    '43c9ce68_k_conv_fp16_nhwc.fa': _conv(128, 1, 8, 2592),
    '8e067766_k_conv_fp16_nhwc.fa': _conv(128, 1, 8, 2592, ckxky=True),
}
# the other k_conv_fp16_nhwc.fa kernels: the 128-bit output store only (when they have its pattern)
STVEC4_SUFFIX = '_k_conv_fp16_nhwc.fa'


def apply(name, text, fast=False):
    """(new text, None) when a transform applied, (text, reason) when it did not, (text, None) for other kernels."""
    f = TRANSFORMS.get(name)
    if f is None and name.endswith(STVEC4_SUFFIX):
        f = _stvec4
    if f is None:
        return text, None
    try:
        return f(text, fast), None
    except Miss as e:
        return text, str(e)
