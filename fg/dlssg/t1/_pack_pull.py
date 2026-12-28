# Kernel_OutputPull of DLSS-G 310.9.16 (warps both candidates to the output, writes the hole flags and four levels of the pull
# pyramid), hand-written; image layouts: pipe_packed.py. Same launch grid and 256-invocation blocks as the translation, same
# float operations; what changes is the integer work around them (half of T0's VALU instructions).
#  - Hole mask: a pixel is skipped when each of the nine 3x3 windows in its 5x5 neighbourhood holds a hole, i.e. where
#    the holes' 3x3 dilation, eroded by 3x3, is set. T0 collects 20x20 flags as bytes in shared memory (two atomics per
#    texel, a barrier) and reads 25 of them per pixel. Here a wave reads the 12x8 flags around its own 8x4 pixels (24
#    fetches of four flags) and does dilation and erosion on 32-bit masks (scalar unit, 32 pixels at once). A mask holds
#    one pixel of every 2x2 quad: bit 8 * qy + qx, quad (qx, qy) = pixels (2qx, 2qy) .. (2qx + 1, 2qy + 1).
#  - The reductions' shuffles are xor exchanges (_shfl.py) and only the lanes that are read keep a value.
#  - Levels 1 and 2 are read by OutputPushFine alone, and matter only where they end up in a hole: a level 1 texel in the
#    holes next to its 2x2 pixels, a level 2 texel through an empty level 1 texel (four holes) next to its 4x4 pixels.
#    The dilation is set all around a hole, so a wave whose own pixels have it nowhere need not store those texels.
#    That is most of a frame, and the two levels are 9 MB at 1440p.
HASH = '6d656fea6ca8e6ebe9f3d31098a1c829f71c65a39c8cd0ab9e56af1750958e14'
ENTRY = 'Kernel_OutputPull'

BODY = r'''
uint op_ballot(bool c) { return subgroupBallot(c).x; }
bool op_lane_bit(uint m) { return subgroupInverseBallot(uvec4(m, 0u, 0u, 0u)); }
// the mask of the pixels (x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1) in bits 0 .. 3, x and y even
uint nvx_tex_mask4(uint64_t h, int x, int y)
{
    float b = nvx_tex_fetch_i(h, (x >> 3) * 4 + ((y >> 1) & 1) + ((x >> 1) & 2), y >> 2).x;
    return (uint(b * 255.0 + 0.5) >> ((x & 2) * 2)) & 15u;
}

vec2 op_h2(uint w) { return vec2(unpackFloat2x16(w)); }

float op_sigmoid(float c)
{
    precise float a = c * uintBitsToFloat(0xBFB8AA3BU);
    precise float e = nvx_ex2(a);
    precise float d = e + 1.0;
    return nvx_rcp(d);
}

// T0's bilinear read: the four texels around p, clamped to the image, and their weights
struct op_taps { ivec2 x, y; vec4 w; };                     // w: (x0, y0) (x1, y0) (x0, y1) (x1, y1)
op_taps op_around(vec2 p, int W, int H)
{
    precise vec2 f = floor(p);
    int ix = int(f.x), iy = int(f.y);
    precise float ax = p.x - float(ix), ay = p.y - float(iy);
    precise float bx = 1.0 - ax, by = 1.0 - ay;
    precise vec4 w = vec4(bx * by, ax * by, ay * bx, ax * ay);
    op_taps t;
    t.x = ivec2(max(min(ix, W - 1), 0), max(min(ix + 1, W - 1), 0));
    t.y = ivec2(max(min(iy, H - 1), 0), max(min(iy + 1, H - 1), 0));
    t.w = w;
    return t;
}
vec3 op_mix(op_taps t, vec3 t00, vec3 t10, vec3 t01, vec3 t11)
{
    precise vec3 s = t.w.y * t10;
    s = fma(vec3(t.w.x), t00, s);
    s = fma(vec3(t.w.z), t01, s);
    s = fma(vec3(t.w.w), t11, s);
    return s;
}

// The two candidates: the first image holds (r, g, b) of candidate 0 and r of candidate 1 per pixel, the second one (g, b)
// of candidate 1 for two pixels per texel
vec3 nvx_tex_frame0(uint64_t h, op_taps t)
{
    return op_mix(t, nvx_tex_fetch_i(h, t.x.x, t.y.x).xyz, nvx_tex_fetch_i(h, t.x.y, t.y.x).xyz,
                  nvx_tex_fetch_i(h, t.x.x, t.y.y).xyz, nvx_tex_fetch_i(h, t.x.y, t.y.y).xyz);
}
vec4 nvx_tex_frame1_r(uint64_t h, op_taps t)
{
    return vec4(nvx_tex_fetch_i(h, t.x.x, t.y.x).w, nvx_tex_fetch_i(h, t.x.y, t.y.x).w,
                nvx_tex_fetch_i(h, t.x.x, t.y.y).w, nvx_tex_fetch_i(h, t.x.y, t.y.y).w);
}
vec2 nvx_tex_pair(uint64_t h, int x, int y)
{
    vec4 p = nvx_tex_fetch_i(h, x >> 1, y);
    return (x & 1) == 0 ? p.xy : p.zw;
}
vec3 nvx_tex_frame1(uint64_t h, op_taps t, vec4 r)
{
    return op_mix(t, vec3(r.x, nvx_tex_pair(h, t.x.x, t.y.x)), vec3(r.y, nvx_tex_pair(h, t.x.y, t.y.x)),
                  vec3(r.z, nvx_tex_pair(h, t.x.x, t.y.y)), vec3(r.w, nvx_tex_pair(h, t.x.y, t.y.y)));
}

// one texel of a pyramid level: the weighted mean colour and the mean weight (s.w / n)
void op_level(uint64_t base, uint sh, uint x, uint y, uint W, uint H, vec4 s, float rn)
{
    uint gw = (W + (1u << sh) - 1u) >> sh, gh = (H + (1u << sh) - 1u) >> sh, gx = x >> sh, gy = y >> sh;
    if (gx < gw && gy < gh) {
        precise float r = nvx_rcp(nvx_fmax(s.w, uintBitsToFloat(0x2B8CBCCCU)));
        precise vec3 c = s.xyz * r;
        precise float w = s.w * rn;
        uint64_t a = base + uint64_t((gw * gy + gx) * 8u);
        NvxU32x2(a).v = uvec2((uint(nvx_f2h(c.y)) << 16) | uint(nvx_f2h(c.x)), (uint(nvx_f2h(w)) << 16) | uint(nvx_f2h(c.z)));
    }
}

vec4 op_sum(vec4 s, uint d)
{
    precise vec4 r = s + subgroupShuffleXor(s, d);
    return r;
}

void main() {
    uint64_t r_out;
    uint64_t r_f0;
    uint64_t r_f1;
    uint64_t r_mask;
    uint64_t r_hole;
    uint64_t r_mv, r_l1, r_l2, r_l3, r_l4;
    r_out = nvx_p64(0u);
    r_f0 = nvx_p64(16u);
    r_f1 = nvx_p64(24u);
    r_mv = nvx_p64(64u);
    r_mask = nvx_p64(72u);
    r_l1 = nvx_p64(80u);
    r_l2 = nvx_p64(88u);
    r_l3 = nvx_p64(96u);
    r_l4 = nvx_p64(104u);
    r_hole = nvx_p64(112u);
    uint r_ox = nvx_p32(8u), r_oy = nvx_p32(12u);
    uint r_wg = nvx_p32(128u), r_hg = nvx_p32(132u), r_w = nvx_p32(136u), r_h = nvx_p32(140u), r_sc = nvx_p32(148u);
    int W = int(r_w), H = int(r_h), Wg = int(r_wg), Hg = int(r_hg);
    int X0 = int(gl_WorkGroupID.x) * 16, Y0 = (((H + 15) >> 4) - 1 - int(gl_WorkGroupID.y)) * 16;
    if (X0 >= W || Y0 < 0)
        return;
    uint lane = gl_SubgroupInvocationID;
    int bx = X0 + int(gl_SubgroupID >> 2) * 8, by = Y0 + int(gl_SubgroupID & 3u) * 4;   // the wave's 8x4 pixels
    int u = int(lane & 7u), v = int(lane >> 3);
    int x = bx + u, y = by + v;

    // motion (two vectors and a blend logit per node of the coarse grid), bilinear
    precise float sc = float(int(r_sc));
    precise float isc = nvx_rcp(sc);
    precise float xf = float(x), yf = float(y);
    precise float gy = nvx_fmin(isc * yf, float(Hg) - 1.0), gx = nvx_fmin(isc * xf, float(Wg) - 1.0);
    int iy = int(floor(gy)), ix = int(floor(gx));
    precise float ay = gy - float(iy), ax = gx - float(ix);
    int iy1 = min(iy + 1, Hg - 1), ix1 = min(ix + 1, Wg - 1);
    uvec3 n00 = NvxU32x4(r_mv + uint64_t(uint(iy * Wg + ix) * 16u)).v.xyz, n10 = NvxU32x4(r_mv + uint64_t(uint(iy * Wg + ix1) * 16u)).v.xyz;
    uvec3 n01 = NvxU32x4(r_mv + uint64_t(uint(iy1 * Wg + ix) * 16u)).v.xyz, n11 = NvxU32x4(r_mv + uint64_t(uint(iy1 * Wg + ix1) * 16u)).v.xyz;

    uint q = 0u;
    int tx = bx - 2 + 2 * u, ty = by - 2 + 2 * v;
    if (u < 6)
        q = nvx_tex_mask4(r_mask, tx, ty);
    // holes: ab = texel (column a, row b) of the quads
    uint m00 = op_ballot((q & 1u) != 0u), m10 = op_ballot((q & 2u) != 0u), m01 = op_ballot((q & 4u) != 0u), m11 = op_ballot((q & 8u) != 0u);
    if (bx < 2 || by < 2 || bx + 10 > W || by + 6 > H) {      // texels outside the image count as holes
        bool cx0 = tx < 0 || tx >= W, cx1 = tx + 1 < 0 || tx + 1 >= W, cy0 = ty < 0 || ty >= H, cy1 = ty + 1 < 0 || ty + 1 >= H;
        m00 |= op_ballot(cx0 || cy0);
        m10 |= op_ballot(cx1 || cy0);
        m01 |= op_ballot(cx0 || cy1);
        m11 |= op_ballot(cx1 || cy1);
    }
    // 3x3 dilation, rows then columns
    uint a00 = m00 | m10 | (m10 << 1), a10 = m00 | m10 | (m00 >> 1), a01 = m01 | m11 | (m11 << 1), a11 = m01 | m11 | (m01 >> 1);
    uint d00 = a00 | a01 | (a01 << 8), d01 = a00 | a01 | (a00 >> 8), d10 = a10 | a11 | (a11 << 8), d11 = a10 | a11 | (a10 >> 8);
    bool near = ((d00 | d10 | d01 | d11) & 0x1e1e00u) != 0u;  // the wave's pixels are quads (1, 1) .. (4, 2)
    // 3x3 erosion
    a00 = d00 & d10 & (d10 << 1), a10 = d00 & d10 & (d00 >> 1), a01 = d01 & d11 & (d11 << 1), a11 = d01 & d11 & (d01 >> 1);
    d00 = a00 & a01 & (a01 << 8), d01 = a00 & a01 & (a00 >> 8), d10 = a10 & a11 & (a11 << 8), d11 = a10 & a11 & (a10 >> 8);
    // the 8x4 pixels in lane order: quads (1, 1) .. (4, 2), even and odd columns interleaved
    uint e0 = ((d00 >> 9) & 0xfu) | ((d01 >> 1) & 0xf00u) | ((d00 >> 1) & 0xf0000u) | ((d01 << 7) & 0xf000000u);
    uint e1 = ((d10 >> 9) & 0xfu) | ((d11 >> 1) & 0xf00u) | ((d10 >> 1) & 0xf0000u) | ((d11 << 7) & 0xf000000u);
    e0 = (e0 | (e0 << 2)) & 0x33333333u, e1 = (e1 | (e1 << 2)) & 0x33333333u;
    e0 = (e0 | (e0 << 1)) & 0x55555555u, e1 = (e1 | (e1 << 1)) & 0x55555555u;
    uint holes = e0 | (e1 << 1);
    bool skip = op_lane_bit(holes);
    // one bit per pixel, a texel holds 8 pixels of a row
    if (lane == 0u && bx < W && by < H)
        for (int k = 0; k < 4; k++)
            nvx_sust_p(r_hole, bx / 2 + k, by / 4, uvec4(floatBitsToUint(float((holes >> (8 * k)) & 255u) / 255.0), 0u, 0u, 0x3f800000u));

    vec4 s = vec4(0.0);
    if (x < W && y < H) {
        if (!skip) {
            precise float cx = 1.0 - ax, cy = 1.0 - ay;
            precise vec4 m0 = ax * vec4(op_h2(n10.x), op_h2(n10.y)), m1 = ax * vec4(op_h2(n11.x), op_h2(n11.y));
            m0 = fma(vec4(cx), vec4(op_h2(n00.x), op_h2(n00.y)), m0);
            m1 = fma(vec4(cx), vec4(op_h2(n01.x), op_h2(n01.y)), m1);
            precise vec4 mv = ay * m1;
            mv = fma(vec4(cy), m0, mv);
            mv = mv * sc;
            precise float b0 = ax * op_sigmoid(op_h2(n10.z).x), b1 = ax * op_sigmoid(op_h2(n11.z).x);
            b0 = fma(cx, op_sigmoid(op_h2(n00.z).x), b0);
            b1 = fma(cx, op_sigmoid(op_h2(n01.z).x), b1);
            precise float b = ay * b1;
            b = fma(cy, b0, b);
            precise vec4 p = mv + vec4(xf, yf, xf, yf);
            op_taps t0 = op_around(p.xy, W, H), t1 = op_around(p.zw, W, H);
            vec4 r1 = nvx_tex_frame1_r(r_f0, t1);
            vec3 c0 = nvx_tex_frame0(r_f0, t0), c1 = nvx_tex_frame1(r_f1, t1, r1);
            precise float nb = 1.0 - b;
            precise vec3 c = nb * c1;
            c = fma(vec3(b), c0, c);
            s = vec4(nvx_sat(c.x), nvx_sat(c.y), nvx_sat(c.z), 1.0);     // never NaN: T0's NaN test after this always passes
        }
        nvx_sust_p(r_out, int(r_ox) + x, int(r_oy) + y, uvec4(floatBitsToUint(s.xyz), 0x3f800000u));
    }

    // pyramid: 2x2, 4x4 in the wave, 8x8 and 16x16 in the first wave
    s = op_sum(op_sum(s, 1u), 8u);
    if (near && (lane & 9u) == 0u)
        op_level(r_l1, 1u, uint(x), uint(y), uint(W), uint(H), s, 0.25);
    s = op_sum(op_sum(s, 2u), 16u);
    if ((lane & 27u) == 0u) {
        if (near)
            op_level(r_l2, 2u, uint(x), uint(y), uint(W), uint(H), s, 0.0625);
        uint c = (((uint(y) & 12u) | ((uint(x) >> 2) & 3u))) * 4u;
        smem[c] = floatBitsToUint(s.x);
        smem[c + 1u] = floatBitsToUint(s.y);
        smem[c + 2u] = floatBitsToUint(s.z);
        smem[c + 3u] = floatBitsToUint(s.w);
    }
    barrier();
    if (gl_LocalInvocationID.x > 15u)
        return;
    uint l = lane & 15u;
    s = uintBitsToFloat(uvec4(smem[l * 4u], smem[l * 4u + 1u], smem[l * 4u + 2u], smem[l * 4u + 3u]));
    x = X0 + int(l & 3u) * 4;
    y = Y0 + int(l >> 2) * 4;
    s = op_sum(op_sum(s, 1u), 4u);
    if ((l & 5u) == 0u)
        op_level(r_l3, 3u, uint(x), uint(y), uint(W), uint(H), s, 0.015625);
    s = op_sum(op_sum(s, 2u), 8u);
    if (l == 0u)
        op_level(r_l4, 4u, uint(x), uint(y), uint(W), uint(H), s, 0.00390625);
}
'''


def patch(src):
    i = src.find('void main() {')
    if i < 0 or 'shared uint smem[196];' not in src:
        return None
    return src[:i] + BODY.lstrip('\n')
