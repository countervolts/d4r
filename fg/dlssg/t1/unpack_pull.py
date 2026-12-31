# T1: Kernel_Prev2CurrUnpackPull of nvngx_dlssg 310.9.16 (full model and Lite): per pixel the motion from the previous to
# the current frame (from the scattered vectors or from the reprojection of the depth), a 3x3 closing of the
# occlusion mask, and four levels of the pull pyramid (sums over 2x2 .. 16x16 pixels).
# The plain translation computes everything for the 20x20 pixels of the closing's window, keeps the masks as bytes in
# shared memory (two atomics to write one, 25 loads per pixel) and passes the motion through shared memory to the lane
# that stores it. Here a lane computes the pixel it stores, the 144 border pixels only get their mask bit (no
# reprojection, no motion fetch), and the window is 20 row bit masks written with one byte per 8 pixels. The arithmetic
# of every value and the order of the pyramid's sums are the plain translation's, so the output is bit-identical.
import _conv
HASH = '7185c71d8c2d6e76e2a330f5281c329740398ee1c85ea55101ec8999afa95d49'
ENTRY = 'Kernel_Prev2CurrUnpackPull'
T0_HANDLES = True
APPLIES = _conv.RDNA4 or _conv.IMAGES11

SHARED = '''#extension GL_EXT_shared_memory_block : require
// one word per window row: pixels 0-7, pixels 8-15, then the pixels -2, -1, 16, 17
shared NvxRowsW { uint nvx_rows[20]; };
shared NvxRowsB { uint8_t nvx_rowb[80]; };
shared NvxRowsH { uint16_t nvx_rowh[40]; };
shared NvxL4 { layout(offset = 80) vec4 nvx_l4[16]; };
'''

BODY = r'''
const uint64_t NVX_NONE = 0x7fffffff7ffffffful;  // no vector was scattered to the pixel

// one pyramid texel: the mean vector and the mean weight
void nvx_level(uint64_t base, uint i, precise vec3 s, float n)
{
    precise float r = 1.0 / nvx_fmax(s.z, uintBitsToFloat(0x2B8CBCCCU));
    precise vec2 c = s.xy * r;
    precise float w = s.z * n;
    uint64_t a = base + uint64_t(i * 6u);
    NvxU16(a).v = nvx_f2h(c.x);
    NvxU16(a + 2ul).v = nvx_f2h(c.y);
    NvxU16(a + 4ul).v = nvx_f2h(w);
}
vec3 nvx_down(vec3 v, uint d) { precise vec3 r = v + subgroupShuffleXor(v, d); return r; }

// the view depth over a texel's depth value
float nvx_view(float d)
{
    precise float e = 1.0 - d;
    precise float r = nvx_rcp(nvx_fmax(nvx_p8(156u) == 0u ? e : d, uintBitsToFloat(0x33D6BF95U)));
    precise float z = uintBitsToFloat(nvx_p32(148u)) * r;
    return z;
}
// the depth in a texel whose upper bits hold the offset of the pixel it was taken from
uint nvx_depth(uint t)
{
    uint m = (t & 0x60000000u) == 0u ? 0x80000000u : 0x20000000u;
    return (t & 0x1fffffffu) | ((m & t) == 0u ? 0u : 0x20000000u);
}
// the scattered vector's depth differs from depth z, or there is no vector
bool nvx_differs(uint64_t s, float z)
{
    float far = uintBitsToFloat(nvx_p32(152u)), a = uintBitsToFloat(unpackUint2x32(s).y & 0xfffffffeu);
    a = a <= 0.0 ? 0.0 : (far <= a ? far : a);
    z = z <= 0.0 ? 0.0 : (z >= far ? far : z);
    precise float d = a - z;
    return s == NVX_NONE || abs(d) > uintBitsToFloat(nvx_p32(144u));
}
uint64_t nvx_scattered(uvec2 p) { return NvxU64(nvx_p64(24u) + uint64_t((nvx_p32(136u) * p.y + p.x) * 8u)).v; }
uint nvx_lanes(bool b)
{
    uvec4 m = subgroupBallot(b);
    return gl_SubgroupInvocationID < 32u ? m.x : m.y;
}

void main() {
    uint lid = gl_LocalInvocationID.x, bit = lid & 31u;
    uvec2 org = gl_WorkGroupID.xy << 4u, sz = uvec2(nvx_p32(136u), nvx_p32(140u));
    precise vec2 fsz = vec2(sz), rsz = 1.0 / fsz;
    uvec2 l = uvec2((lid & 7u) | ((lid >> 4u) & 8u), (lid >> 3u) & 15u), px = org + l;
    bool inside = px.x < sz.x && px.y < sz.y, masked = false, none = false, hit = false;
    precise vec2 mv = vec2(0.0);
    if (inside) {
        precise vec2 c = vec2(px) + 0.5;
        c = c * rsz;
        c = vec2(nvx_sat(c.x), nvx_sat(c.y));
        uint64_t s = nvx_scattered(px);
        uint t = nvx_utex_fetch_i(nvx_p64(8u), int(px.x), int(px.y)).x;
        masked = nvx_tex2d_m(nvx_p64(16u), c.x, c.y, 1u).x != 0.0;
        precise float d = uintBitsToFloat(nvx_depth(t)), z = nvx_view(d);
        none = s == NVX_NONE;
        bool scattered = masked;
        if (!masked) {
            // the pixel the depth came from, reprojected
            bool same = (t & 0x60000000u) == 0u;
            uint side = (t & (same ? 0x80000000u : 0x20000000u)) == 0u ? 1u : 0x40000000u;
            precise vec2 o = vec2(uintBitsToFloat(nvx_p32(128u)), uintBitsToFloat(nvx_p32(132u)));
            o = vec2((side & t) == 0u ? -o.x : o.x, int(t) < 0 ? o.y : -o.y);
            if (same) o = vec2(0.0);
            precise vec2 q = c + o;
            precise float x = fma(q.x, 2.0, -1.0);
            precise float y = q.y + q.y;
            y = 1.0 - y;
            precise vec3 h = vec3(uintBitsToFloat(nvx_p32(160u)), uintBitsToFloat(nvx_p32(164u)), uintBitsToFloat(nvx_p32(172u))) * x;
            h = fma(vec3(y), vec3(uintBitsToFloat(nvx_p32(176u)), uintBitsToFloat(nvx_p32(180u)), uintBitsToFloat(nvx_p32(188u))), h);
            h = fma(vec3(uintBitsToFloat(nvx_p32(192u)), uintBitsToFloat(nvx_p32(196u)), uintBitsToFloat(nvx_p32(204u))), vec3(d), h);
            h = vec3(uintBitsToFloat(nvx_p32(208u)), uintBitsToFloat(nvx_p32(212u)), uintBitsToFloat(nvx_p32(220u))) + h;
            mv = vec2(10000.0);
            if (h.z > 0.0) {
                precise float r = 1.0 / h.z;
                precise vec2 e = h.xy * r;
                e = vec2(x, y) - e;
                precise vec2 k = vec2(fsz.x * -0.5, fsz.y * 0.5);
                mv = e * k;
            }
            z = z * h.z;
            if (!nvx_differs(s, z) && (unpackUint2x32(s).y & 1u) == 0u) {
                precise vec2 g = mv * rsz;
                g = c + g;
                precise vec2 n = nvx_tex2d_m(nvx_p64(0u), g.x, g.y, 3u).xy;
                n = fma(n, fsz, mv);
                precise float n2 = n.y * n.y;
                n2 = fma(n.x, n.x, n2);
                scattered = !(n2 < 0.25);
            }
        }
        if (scattered) {
            vec2 u = none ? vec2(0.0) : unpackFloat2x16(unpackUint2x32(s).x);
            mv = -u.yx;
        }
        hit = masked && nvx_differs(s, z);
    }
    uint w = nvx_lanes(hit) >> bit;
    if ((lid & 7u) == 0u)
        nvx_rowb[4u * (l.y + 2u) + (lid >> 7u)] = uint8_t(w);
    if (lid < 144u) {
        // the border: rows -2, -1, 16, 17 for lanes 0-63, columns -2, -1, 16, 17 of all 20 rows for the others
        uint i = lid - 64u, row = lid < 64u ? (lid >> 4u) + (lid & 32u) / 2u : i >> 2u;
        uint col = lid < 64u ? (lid & 15u) + 2u : (i & 1u) + (i & 2u) * 9u;
        uvec2 p = org + uvec2(col, row) - 2u;
        bool b = false;
        if (p.x < sz.x && p.y < sz.y) {
            precise vec2 c = vec2(p) + 0.5;
            c = c * rsz;
            if (nvx_tex2d_m(nvx_p64(16u), nvx_sat(c.x), nvx_sat(c.y), 1u).x != 0.0) {
                uint64_t s = nvx_scattered(p);
                b = nvx_differs(s, nvx_view(uintBitsToFloat(nvx_depth(nvx_utex_fetch_i(nvx_p64(8u), int(p.x), int(p.y)).x))));
            }
        }
        w = nvx_lanes(b) >> bit;
        if (lid < 64u) {
            if ((lid & 15u) == 0u) nvx_rowh[2u * row] = uint16_t(w);
        } else if ((lid & 3u) == 0u) {
            nvx_rowb[4u * row + 2u] = uint8_t(w & 15u);
        }
    }
    barrier();
    vec3 v = vec3(0.0);
    if (inside) {
        uint r[5];
        for (uint i = 0u; i < 5u; i++) {
            uint a = nvx_rows[l.y + i];
            r[i] = ((a & 0xffffu) << 2u) | ((a >> 16u) & 3u) | (a & 0xc0000u);
        }
        uint d0 = r[0] | r[1] | r[2], d1 = r[1] | r[2] | r[3], d2 = r[2] | r[3] | r[4];
        d0 = d0 | (d0 >> 1u) | (d0 >> 2u);
        d1 = d1 | (d1 >> 1u) | (d1 >> 2u);
        d2 = d2 | (d2 >> 1u) | (d2 >> 2u);
        bool closed = bitfieldExtract(d0 & d1 & d2, int(l.x), 3) == 7u, use = masked && !closed;
        v.z = use ? 1.0 : 0.0;
        precise vec2 m = mv * v.z;
        v.xy = m;
        nvx_sust_p(nvx_p64(32u), int(px.x), int(px.y), uvec4(floatBitsToUint(mv), 0u, 0x3f800000u));
        nvx_sust_p(nvx_p64(40u), int(px.x), int(px.y), uvec4(none ? 0x3f800000u : 0u, 0u, 0u, 0x3f800000u));
        NvxU8(nvx_p64(48u) + uint64_t(sz.x * px.y + px.x)).v = uint8_t((use ? 2u : 0u) | (closed ? 1u : 0u));
    }
    v = nvx_down(nvx_down(v, 1u), 8u);
    if ((lid & 9u) == 0u) {
        uvec2 c = px >> 1u, n = (sz + 1u) >> 1u;
        if (c.x < n.x && c.y < n.y)
            nvx_level(nvx_p64(56u), n.x * c.y + c.x, v, 0.25);
    }
    v = nvx_down(nvx_down(v, 2u), 16u);
    if ((lid & 27u) == 0u) {
        uvec2 c = px >> 2u, n = (sz + 3u) >> 2u;
        if (c.x < n.x && c.y < n.y)
            nvx_level(nvx_p64(64u), n.x * c.y + c.x, v, 0.0625);
        nvx_l4[(l.y & 12u) | (l.x >> 2u)] = vec4(v, 0.0);
    }
    barrier();
    if (lid < 4u) {
        uint i = (lid & 1u) * 2u + (lid & 2u) * 4u;
        precise vec3 s0 = nvx_l4[i].xyz + nvx_l4[i + 1u].xyz;
        precise vec3 s1 = nvx_l4[i + 4u].xyz + nvx_l4[i + 5u].xyz;
        precise vec3 s = s0 + s1;
        uvec2 c = (org >> 3u) + uvec2(lid & 1u, lid >> 1u), n = (sz + 7u) >> 3u;
        if (c.x < n.x && c.y < n.y)
            nvx_level(nvx_p64(72u), n.x * c.y + c.x, s, 0.015625);
        s = nvx_down(nvx_down(s, 1u), 2u);
        c = org >> 4u;
        n = (sz + 15u) >> 4u;
        if (lid == 0u && c.x < n.x && c.y < n.y)
            nvx_level(nvx_p64(80u), n.x * c.y + c.x, s, 0.00390625);
    }
}
'''

# The same without shared memory blocks, for glsl2hlsl.py (_conv.py IMAGES11, WIN12 on Windows): the bytes of a row word in arrays of
# their own
ARRAYS = 'shared uint nvx_row0[20], nvx_row1[20], nvx_row2[20];\nshared vec4 nvx_l4[16];\n'
AS_ARRAYS = [
    ('nvx_rowb[4u * (l.y + 2u) + (lid >> 7u)] = uint8_t(w);',
     '{ if (lid < 128u) nvx_row0[l.y + 2u] = w & 255u; else nvx_row1[l.y + 2u] = w & 255u; }'),
    ('nvx_rowh[2u * row] = uint16_t(w);', '{ nvx_row0[row] = w & 255u; nvx_row1[row] = (w >> 8u) & 255u; }'),
    ('nvx_rowb[4u * row + 2u] = uint8_t(w & 15u);', 'nvx_row2[row] = w & 15u;'),
    ('uint a = nvx_rows[l.y + i];', 'uint a = nvx_row0[l.y + i] | (nvx_row1[l.y + i] << 8u) | (nvx_row2[l.y + i] << 16u);'),
    ('bitfieldExtract(d0 & d1 & d2, int(l.x), 3) == 7u', '(((d0 & d1 & d2) >> l.x) & 7u) == 7u'),
]


def build(src):
    head, sep, _ = src.partition('\nvoid main() {')
    if not sep or 'shared uint smem[980];\n' not in head:     # (_conv.py)
        return None
    if _conv.WIN12 or _conv.IMAGES11 and not _conv.RADV11:
        body = BODY
        for a, b in AS_ARRAYS:
            assert body.count(a) == 1
            body = body.replace(a, b)
        return head.replace('shared uint smem[980];\n', ARRAYS, 1) + '\n' + body, ['t1_wave 64']
    return head.replace('shared uint smem[980];\n', SHARED, 1) + '\n' + BODY, ['t1_wave 64']
