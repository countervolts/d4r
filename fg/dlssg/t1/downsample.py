# T1: Kernel_DownsampleRGBAndEstimateUIFused of nvngx_dlssg 310.9.16 (full model and Lite), the variant for a network at
# half the output's resolution with a HUD-less image and no separate UI image: per pixel a copy to RGBA16F, the UI estimate
# (backbuffer against HUD-less) and the luminance change since the last frame; per 2x2 pixels their mean, minimum and OR.
# All other variants run the plain translation.
# RDNA4 compresses images in 256-byte blocks (8x4 pixels of RGBA16F). The plain translation's lanes are rows of 16 pixels,
# so every store covers parts of blocks. Here 32 lanes are 8x4 pixels, and the half resolution texels go through shared
# memory to 64 lanes that store them as 8x8. Same arithmetic in the same order: bit-identical.
import _conv
HASH = '7947c805931c02ebbd468b4a8f27a7fce1b2a5cd55c1cfa5ffe067581aa14049'
ENTRY = 'Kernel_DownsampleRGBAndEstimateUIFused'
T0_HANDLES = True
APPLIES = _conv.RDNA4 or _conv.RADV11     # (nothing gained on Windows, measured)

BODY = r'''
shared vec4 nvx_half[64];
shared uint nvx_ui[64];
vec4 nvx_xor(vec4 v, uint d) { return subgroupShuffleXor(v, d); }
float nvx_luma(precise vec3 c)
{
    precise float y = c.y * uintBitsToFloat(0x3F1645A2U);
    y = fma(c.x, uintBitsToFloat(0x3E991687U), y);
    y = fma(c.z, uintBitsToFloat(0x3DE978D5U), y);
    return nvx_sat(y);
}
// NVIDIA's coordinate in the image's sub-rectangle, half a texel inside its border
float nvx_sub(float t, uint off, uint size, float scale)
{
    precise float o = float(off), s = float(size);
    precise float c = fma(t, s, o);
    c = scale * c;
    precise float a = o + 0.5, b = o + s;
    b = b - 0.5;
    float lo = nvx_mul_rp(a, scale), hi = nvx_mul_rm(b, scale);
    return c <= lo ? lo : (c >= hi ? hi : c);
}
void nvx_half_ui()
{
    uint lid = gl_LocalInvocationID.x;
    // 8x8 pixels per 64 lanes
    uvec2 l = uvec2((lid & 7u) | ((lid >> 3u) & 8u), ((lid >> 3u) & 7u) | ((lid >> 4u) & 8u)), org = gl_WorkGroupID.xy << 4u, px = org + l;
    uvec2 sz = uvec2(nvx_p32(152u), nvx_p32(156u));
    vec4 v = vec4(0.0);
    bool ui = false;
    if (px.x < sz.x && px.y < sz.y) {
        v.xyz = nvx_tex_fetch_i(nvx_p64(0u), int(nvx_p32(8u) + px.x), int(nvx_p32(12u) + px.y)).xyz;
        precise vec2 t = vec2(px) + 0.5, r = 1.0 / vec2(sz);
        t = t * r;
        vec3 h = nvx_tex2d_m(nvx_p64(16u), nvx_sub(nvx_sat(t.x), nvx_p32(24u), nvx_p32(32u), uintBitsToFloat(nvx_p32(40u))),
                             nvx_sub(nvx_sat(t.y), nvx_p32(28u), nvx_p32(36u), uintBitsToFloat(nvx_p32(44u))), 7u).xyz;
        vec3 o = nvx_tex_fetch_i(nvx_p64(80u), int(px.x), int(px.y)).xyz;
        precise vec3 d = v.xyz - h;
        d = abs(d);
        ui = nvx_fmax(nvx_fmax(d.x, d.y), d.z) > uintBitsToFloat(0x3D8F5C29U);
        precise float e = nvx_luma(v.xyz) - nvx_luma(o);
        v.w = abs(e);
        if (nvx_p8(136u) != 0u)
            nvx_sust_p(nvx_p64(128u), int(px.x), int(px.y), uvec4(floatBitsToUint(h), 0u));
        nvx_sust_p(nvx_p64(120u), int(px.x), int(px.y), uvec4(floatBitsToUint(v.xyz), nvx_p32(144u) != 0u && ui ? 0x3f800000u : 0u));
    }
    vec4 q = nvx_xor(v, 1u);
    precise vec3 s = v.xyz + q.xyz;
    v = vec4(s, nvx_fmin(v.w, q.w));
    q = nvx_xor(v, 8u);
    s = v.xyz + q.xyz;
    s = s * 0.25;
    v = vec4(s, nvx_fmin(v.w, q.w));
    uint u = ui ? 1u : 0u;
    u |= subgroupShuffleXor(u, 1u);
    u |= subgroupShuffleXor(u, 8u);
    if ((lid & 9u) == 0u) {
        uint i = (l.y >> 1u) * 8u + (l.x >> 1u);
        nvx_half[i] = v;
        nvx_ui[i] = u;
    }
    barrier();
    uvec2 c = (org >> 1u) + uvec2(lid & 7u, lid >> 3u);
    if (lid < 64u && c.x < nvx_p32(160u) && c.y < nvx_p32(164u)) {
        v = nvx_half[lid];
        nvx_sust_p(nvx_p64(96u), int(c.x), int(c.y), uvec4(floatBitsToUint(v.xyz), 0u));
        nvx_sust_p(nvx_p64(104u), int(c.x), int(c.y), uvec4(floatBitsToUint(v.w), 0u, 0u, 0x3f800000u));
        nvx_sust_p(nvx_p64(112u), int(c.x), int(c.y), uvec4(nvx_ui[lid] != 0u ? 0x3f800000u : 0u, 0u, 0u, 0x3f800000u));
    }
}
'''
CALL = '    if (nvx_p32(140u) == 2u && nvx_p8(168u) == 0u && nvx_p8(149u) == 0u && nvx_p8(148u) != 0u) {\n        nvx_half_ui();\n        return;\n    }\n'


def patch(src):
    head, sep, body = src.partition('\nvoid main() {\n')
    if not sep:     # (_conv.py)
        return None
    return head + '\n' + BODY + '\nvoid main() {\n' + CALL + body
