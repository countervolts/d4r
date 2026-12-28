# T1: Kernel_OutputPull of nvngx_dlssg 310.9.16 (full model): per pixel a 3x3 closing of the hole mask, the final blend of
# the two warped frames, and four levels of the pull pyramid (sums over 2x2 .. 16x16 pixels).
# The plain translation keeps the 20x20 mask window as bytes in shared memory, two atomics per byte and up to 25 byte
# loads per pixel. Here the window is 20 row bit masks, filled by one textureGather per 2x2 pixels, and the closing (every
# 3x3 window inside the pixel's 5x5 neighbourhood has a set texel) is a few shifts. The pyramid adds the same values in the
# same order (the lanes that store are the only ones whose sums matter), so the output is bit-identical.
import _conv
HASH = '6d656fea6ca8e6ebe9f3d31098a1c829f71c65a39c8cd0ab9e56af1750958e14'
ENTRY = 'Kernel_OutputPull'
T0_HANDLES = True
APPLIES = _conv.RDNA4

BODY = r'''
shared uint nvx_rows[20];
shared vec4 nvx_l4[16];
layout(buffer_reference, buffer_reference_align = 4, scalar) buffer NvxU32x2a4 { uvec2 v; };

// one pyramid texel: colour sums over the weight sum, and the mean weight
void nvx_level(uint64_t base, uint i, precise vec4 s, float n)
{
    precise float r = 1.0 / nvx_fmax(s.w, uintBitsToFloat(0x2B8CBCCCU));
    precise vec3 c = s.xyz * r;
    precise float w = s.w * n;
    uvec2 o = uvec2(uint(nvx_f2h(c.x)) | (uint(nvx_f2h(c.y)) << 16), uint(nvx_f2h(c.z)) | (uint(nvx_f2h(w)) << 16));
    NvxU32x2a4(base + uint64_t((i + i) * 4u)).v = o;
}
vec4 nvx_down(vec4 v, uint d) { precise vec4 r = v + subgroupShuffleXor(v, d); return r; }
// bilinear sample at p from four point fetches with clamped coordinates
vec3 nvx_warp(uint64_t h, precise vec2 p, ivec2 hi)
{
    ivec2 i0 = ivec2(floor(p));
    precise vec2 f = p - vec2(i0);
    ivec2 a = max(min(i0, hi), ivec2(0)), b = max(min(i0 + 1, hi), ivec2(0));
    vec3 t00 = nvx_tex_fetch_i(h, a.x, a.y).xyz, t10 = nvx_tex_fetch_i(h, b.x, a.y).xyz;
    vec3 t01 = nvx_tex_fetch_i(h, a.x, b.y).xyz, t11 = nvx_tex_fetch_i(h, b.x, b.y).xyz;
    precise vec2 g = 1.0 - f;
    precise float w00 = g.x * g.y, w10 = f.x * g.y, w01 = f.y * g.x, w11 = f.x * f.y;
    precise vec3 r = w10 * t10;
    r = fma(vec3(w00), t00, r);
    r = fma(vec3(w01), t01, r);
    r = fma(vec3(w11), t11, r);
    return r;
}

void main() {
    uint lid = gl_LocalInvocationID.x;
    ivec2 org = ivec2(gl_WorkGroupID.xy << 4u);
    ivec2 sz = ivec2(nvx_p32(136u), nvx_p32(140u));
    // mask window: texels org - 2 .. org + 17, a texel outside the image counts as set; 16 lanes per pair of rows
    if (lid < 160u) {
        uint q = lid & 15u, rp = lid >> 4u;
        uvec2 bits = uvec2(0u);
        if (q < 10u) {
            uint64_t h = nvx_p64(72u);
            uint ti = nvx_ti(h), si = nvx_si(h);
            ivec2 p = org - 2 + 2 * ivec2(q, rp);
            vec4 m = textureGather(sampler2D(nvx_tex[nonuniformEXT(ti)], nvx_smp[nonuniformEXT(si)]),
                                   (vec2(p) + 1.0) / vec2(textureSize(nvx_tex[nonuniformEXT(ti)], 0)), 0);
            bvec2 o0 = bvec2(p.x < 0 || p.x >= sz.x, p.x + 1 < 0 || p.x + 1 >= sz.x);
            bool y0 = p.y < 0 || p.y >= sz.y, y1 = p.y + 1 < 0 || p.y + 1 >= sz.y;
            bits.x = (m.w > 0.0 || o0.x || y0 ? 1u : 0u) | (m.z > 0.0 || o0.y || y0 ? 2u : 0u);
            bits.y = (m.x > 0.0 || o0.x || y1 ? 1u : 0u) | (m.y > 0.0 || o0.y || y1 ? 2u : 0u);
            bits <<= 2u * q;
        }
        bits = subgroupClusteredOr(bits, 16u);
        if (q == 0u) {
            nvx_rows[2u * rp] = bits.x;
            nvx_rows[2u * rp + 1u] = bits.y;
        }
    }
    barrier();
    uvec2 l = uvec2((lid & 7u) | ((lid >> 4u) & 8u), (lid >> 3u) & 15u), px = uvec2(org) + l;
    vec4 v = vec4(0.0);
    if (px.x < uint(sz.x) && px.y < uint(sz.y)) {
        uint r0 = nvx_rows[l.y], r1 = nvx_rows[l.y + 1u], r2 = nvx_rows[l.y + 2u], r3 = nvx_rows[l.y + 3u], r4 = nvx_rows[l.y + 4u];
        uint d0 = r0 | r1 | r2, d1 = r1 | r2 | r3, d2 = r2 | r3 | r4;
        d0 = d0 | (d0 >> 1u) | (d0 >> 2u);
        d1 = d1 | (d1 >> 1u) | (d1 >> 2u);
        d2 = d2 | (d2 >> 1u) | (d2 >> 2u);
        bool hole = bitfieldExtract(d0 & d1 & d2, int(l.x), 3) == 7u;
        if (!hole) {
            ivec2 fs = ivec2(nvx_p32(128u), nvx_p32(132u));
            precise float sc = float(int(nvx_p32(148u)));
            precise float rs = nvx_rcp(sc);
            precise vec2 fp = vec2(px);
            precise vec2 q = rs * fp;
            precise vec2 lim = vec2(fs) + vec2(-1.0);
            q = vec2(nvx_fmin(q.x, lim.x), nvx_fmin(q.y, lim.y));
            ivec2 i0 = ivec2(trunc(floor(q))), i1 = min(i0 + 1, fs - 1);
            precise vec2 f = q - vec2(i0);
            precise vec2 g = 1.0 - f;
            uint64_t fb = nvx_p64(64u);
            uvec4 a = NvxU32x4(fb + uint64_t(int64_t(i0.y * fs.x + i0.x) * int64_t(16))).v;
            uvec4 b = NvxU32x4(fb + uint64_t(int64_t(i1.x + i0.y * fs.x) * int64_t(16))).v;
            uvec4 c = NvxU32x4(fb + uint64_t(int64_t(i1.y * fs.x + i0.x) * int64_t(16))).v;
            uvec4 d = NvxU32x4(fb + uint64_t(int64_t(i1.y * fs.x + i1.x) * int64_t(16))).v;
            precise vec4 fa = vec4(unpackFloat2x16(a.x), unpackFloat2x16(a.y)), fbv = vec4(unpackFloat2x16(b.x), unpackFloat2x16(b.y));
            precise vec4 fc = vec4(unpackFloat2x16(c.x), unpackFloat2x16(c.y)), fd = vec4(unpackFloat2x16(d.x), unpackFloat2x16(d.y));
            precise vec4 top = f.x * fbv;
            top = fma(vec4(g.x), fa, top);
            precise vec4 bot = f.x * fd;
            bot = fma(vec4(g.x), fc, bot);
            precise vec4 mv = f.y * bot;
            mv = fma(vec4(g.y), top, mv);
            mv = mv * sc;
            precise vec4 e = vec4(unpackFloat2x16(a.z).x, unpackFloat2x16(b.z).x, unpackFloat2x16(c.z).x, unpackFloat2x16(d.z).x);
            e = e * uintBitsToFloat(0xBFB8AA3BU);
            e = exp2(e);
            e = e + 1.0;
            e = 1.0 / e;
            precise float wt = f.x * e.y;
            wt = fma(g.x, e.x, wt);
            precise float wb = f.x * e.w;
            wb = fma(g.x, e.z, wb);
            precise float w = f.y * wb;
            w = fma(g.y, wt, w);
            precise vec2 p0 = mv.xy + fp, p1 = mv.zw + fp;
            vec3 c0 = nvx_warp(nvx_p64(16u), p0, sz - 1), c1 = nvx_warp(nvx_p64(24u), p1, sz - 1);
            precise float w1 = 1.0 - w;
            precise vec3 o = w1 * c1;
            o = fma(vec3(w), c0, o);
            v = vec4(nvx_sat(o.x), nvx_sat(o.y), nvx_sat(o.z), 1.0);
        }
        nvx_sust_p(nvx_p64(112u), int(px.x), int(px.y), uvec4(floatBitsToUint(hole ? 1.0 : 0.0), 0u, 0u, 0x3f800000u));
        nvx_sust_p(nvx_p64(0u), int(nvx_p32(8u) + px.x), int(nvx_p32(12u) + px.y), uvec4(floatBitsToUint(v.xyz), 0x3f800000u));
    }
    uvec2 us = uvec2(sz);
    v = nvx_down(nvx_down(v, 1u), 8u);
    if ((lid & 9u) == 0u) {
        uvec2 c = px >> 1u, n = (us + 1u) >> 1u;
        if (c.x < n.x && c.y < n.y)
            nvx_level(nvx_p64(80u), n.x * c.y + c.x, v, 0.25);
    }
    v = nvx_down(nvx_down(v, 2u), 16u);
    if ((lid & 27u) == 0u) {
        uvec2 c = px >> 2u, n = (us + 3u) >> 2u;
        if (c.x < n.x && c.y < n.y)
            nvx_level(nvx_p64(88u), n.x * c.y + c.x, v, 0.0625);
        nvx_l4[(l.y & 12u) | (l.x >> 2u)] = v;
    }
    barrier();
    if (lid < 4u) {
        uint i = (lid & 1u) * 2u + (lid & 2u) * 4u;
        precise vec4 s0 = nvx_l4[i] + nvx_l4[i + 1u];
        precise vec4 s1 = nvx_l4[i + 4u] + nvx_l4[i + 5u];
        precise vec4 s = s0 + s1;
        uvec2 c = (uvec2(org) >> 3u) + uvec2(lid & 1u, lid >> 1u), n = (us + 7u) >> 3u;
        if (c.x < n.x && c.y < n.y)
            nvx_level(nvx_p64(96u), n.x * c.y + c.x, s, 0.015625);
        s = nvx_down(nvx_down(s, 1u), 2u);
        c = uvec2(org) >> 4u;
        n = (us + 15u) >> 4u;
        if (lid == 0u && c.x < n.x && c.y < n.y)
            nvx_level(nvx_p64(104u), n.x * c.y + c.x, s, 0.00390625);
    }
}
'''


def patch(src):
    head, sep, _ = src.partition('\nvoid main() {')
    if not _conv.RDNA4 or not sep or 'shared uint smem[196];' not in head:     # (_conv.py)
        return None
    head = head.replace('shared uint smem[196];\n', '', 1)
    return head.replace('#extension GL_KHR_shader_subgroup_shuffle : require',
                        '#extension GL_KHR_shader_subgroup_shuffle : require\n#extension GL_KHR_shader_subgroup_clustered : require', 1) + '\n' + BODY
