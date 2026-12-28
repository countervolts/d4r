# T1: Kernel_OutputPushFine of nvngx_dlssg 310.9.16 (full model): fills the holes of the output (pixels neither warped
# frame covers) from the pull pyramid: per 16x16 tile the levels are upsampled with 9/16, 3/16, 3/16, 1/16 weights down
# to the pixels, and only the pixels marked in the hole mask are stored.
# Holes are rare, and Kernel_OutputPull leaves the tile's mean pixel weight in level 4 (1 for a covered pixel, 0 for a
# hole or outside the image; the mean of 256 is 1.0 in fp16 only without a hole, and Kernel_OutputPush only changes
# texels of weight 0): a tile without a hole is done after one load. Otherwise the plain translation's steps with whole
# texels in shared memory; the stored pixels are bit-identical.
import _conv
HASH = '940f071f868e81e4c9e48e8d8ec0f9fcabc33a019236e12b0292e236c1ae147a'
ENTRY = 'Kernel_OutputPushFine'
T0_HANDLES = True
APPLIES = _conv.RDNA4

BODY = r'''
// the tile's texels of level 1 (10x10), 2 (6x6), 3 (4x4) and 4 (3x3), one more than the tile on every side
shared vec4 nvx_lv[161];
uint nvx_base(uint k) { return k == 1u ? 0u : (k == 2u ? 100u : (k == 3u ? 136u : 152u)); }
uint nvx_side(uint k) { return (16u >> k) + 2u; }

// texel p of level k of the pyramid, 0 outside
vec4 nvx_texel(uint k, ivec2 p, uvec2 sz)
{
    uvec2 n = (sz + (1u << k) - 1u) >> k;
    if (uint(p.x) >= n.x || uint(p.y) >= n.y) return vec4(0.0);
    uvec2 v = NvxU32x2a4(nvx_p64(16u + 8u * k) + uint64_t((uint(p.y) * n.x + uint(p.x)) * 8u)).v;
    return vec4(unpackFloat2x16(v.x), unpackFloat2x16(v.y));
}
// p's weighted sum over the four texels of level k around it; hi: the last texel of the level
vec4 nvx_up(uint k, ivec2 p, ivec2 org, int hi)
{
    ivec2 a = ivec2(p.x < 0 ? 0 : p.x >> 1, p.y < 0 ? 0 : p.y >> 1), b = a + ivec2((p.x & 1) * 2 - 1, (p.y & 1) * 2 - 1);
    b = clamp(b, ivec2(0), ivec2(hi));
    ivec2 o = (org >> k) - 1;
    a -= o;
    b -= o;
    int c = int(nvx_base(k)), n = int(nvx_side(k));
    precise vec4 t = nvx_lv[c + a.y * n + a.x], r;
    t.xyz = t.xyz * t.w;
    r = fma(t, vec4(0.5625), vec4(0.0));
    t = nvx_lv[c + a.y * n + b.x];
    t.xyz = t.xyz * t.w;
    r = fma(t, vec4(0.1875), r);
    t = nvx_lv[c + b.y * n + a.x];
    t.xyz = t.xyz * t.w;
    r = fma(t, vec4(0.1875), r);
    t = nvx_lv[c + b.y * n + b.x];
    t.xyz = t.xyz * t.w;
    r = fma(t, vec4(0.0625), r);
    return r;
}
vec3 nvx_mean(vec4 s)
{
    float eps = uintBitsToFloat(0x2B8CBCCCU);
    precise float r = 1.0 / (s.w <= eps ? eps : (s.w >= 1.0 ? 1.0 : s.w));
    precise vec3 c = s.xyz * r;
    return c;
}

void main() {
    uint lid = gl_LocalInvocationID.x, bits = nvx_p32(56u), top = bits - 9u;
    if (top - 1u > 3u) return;
    ivec2 org = ivec2(gl_WorkGroupID.xy << 4u), px = org + ivec2(lid & 15u, lid >> 4u);
    uvec2 sz = uvec2(nvx_p32(60u), nvx_p32(64u));
    // the tile's mean weight (OutputPull's level 4) is exactly 1 if every pixel of it was covered
    uvec2 nt = (sz + 15u) >> 4u;
    if (gl_WorkGroupID.x >= nt.x || gl_WorkGroupID.y >= nt.y) return;
    if (NvxTile(nvx_p64(48u) + uint64_t((gl_WorkGroupID.y * nt.x + gl_WorkGroupID.x) * 8u)).v.y >> 16u == 0x3c00u) return;

    uint n = nvx_side(top);
    if (lid < n * n)
        nvx_lv[nvx_base(top) + lid] = nvx_texel(top, (org >> top) - 1 + ivec2(lid % n, lid / n), sz);
    barrier();
    for (uint k = top - 1u; k > 0u; k--) {
        n = nvx_side(k);
        if (lid < n * n) {
            ivec2 p = (org >> k) - 1 + ivec2(lid % n, lid / n);
            vec4 v = nvx_texel(k, p, sz);
            if (v.w <= 0.0) {
                vec4 s = nvx_up(k + 1u, p, org, (1 << (bits - k - 1u)) - 1);
                v = vec4(nvx_mean(s), s.w);
            }
            nvx_lv[nvx_base(k) + lid] = v;
        }
        barrier();
    }
    if (uint(px.x) < sz.x && uint(px.y) < sz.y && nvx_tex_fetch_i(nvx_p64(0u), px.x, px.y).x > 0.0) {
        vec3 c = nvx_mean(nvx_up(1u, px, org, int(~(0xffffffffu << bits))));
        nvx_sust_p(nvx_p64(8u), int(nvx_p32(16u)) + px.x, int(nvx_p32(20u)) + px.y, uvec4(floatBitsToUint(c), 0x3f800000u));
    }
}
'''


def build(src):
    head, sep, _ = src.partition('\nvoid main() {')
    if not _conv.RDNA4 or not sep or 'shared uint smem[544];\n' not in head:     # (_conv.py)
        return None
    head = head.replace('shared uint smem[544];\n', '', 1)
    return head + '\nlayout(buffer_reference, buffer_reference_align = 4, scalar) buffer NvxU32x2a4 { uvec2 v; };\n' \
        'layout(buffer_reference, buffer_reference_align = 8, scalar) readonly buffer NvxTile { uvec2 v; };\n' + BODY, ['t1_wave 64']
