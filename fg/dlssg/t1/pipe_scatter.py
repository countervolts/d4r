# T1: Kernel_EstimateIntermMvecsScatter (forward-splats the motion of both real frames to the generated frame's time, with
# a 64-bit atomic minimum per target pixel: depth in the upper half, the motion as two halves below). Same float
# operations as the translation; what changes:
#  - Both frames' 18x18 windows (scaled motion and depth key) are filled in one step.
#  - A lane walks down a column of pixels, so the landing points' extremes of a window row serve three pixels, and a
#    16x16 tile is a single wave64: nothing waits at the barrier.
#  - A splat covers 2x2 to 5x5 targets, and T0 fetches and decodes the source texel for every target again. The texels
#    next to the pixel are in the window already, so the usual 2x2 needs no more fetches. Splats that look larger go
#    through sc_wide, with T0's clamps and depth test: those only reduce a splat to 2x2 or change one that lands far
#    outside the image.
# No subgroup operations: the kernel stays eligible for wave64 (wave64-gfx11.txt).
import _conv
HASH = '2b9970f95707a3a23e69d4dd92656d9bf33d449dbd6ad10c7916401130b7591e'
ENTRY = 'Kernel_EstimateIntermMvecsScatter'
APPLIES = _conv.IMAGES11
RL = 4                                     # pixels per lane

BODY = r'''
const uint ROW = 18u, TEXELS = ROW * ROW, LANES = 256u / %(RL)du;
// scaled motion, depth key, and for the first frame the key's integer part; the second half belongs to the second frame
shared vec4 window[2u * TEXELS];

float sc_key(uint v)
{
    // T0's depth texel is a float without its top two bits; the pattern 100 in the top three bits stands for 001
    float d = uintBitsToFloat((v & 0x3fffffffu) | ((v >> 29) == 4u ? 0x20000000u : 0u));
    vec2 flip = nvx_p8(136u) == uint8_t(0u) ? vec2(-1.0, 1.0) : vec2(1.0, 0.0);
    precise float e = fma(d, flip.x, flip.y);          // 1 - d or d
    precise float z = uintBitsToFloat(nvx_p32(128u)) * nvx_rcp(nvx_fmax(e, uintBitsToFloat(0x33D6BF95u)));
    return z;
}
vec2 sc_motion(bool second, int x, int y)
{
    float t = uintBitsToFloat(nvx_p32(32u));
    precise vec2 m;
    if (second)
        m = t * nvx_tex_fetch_i(nvx_p64(8u), x, y).xy;
    else {
        precise float u = 1.0 - t;
        m = nvx_tex_fetch_i(nvx_p64(0u), x, y).xy * vec2(float(nvx_p32(112u)), float(nvx_p32(116u)));
        m = u * m;
    }
    return m;
}
float sc_depth(bool second, int x, int y)
{
    if (second)
        return sc_key(nvx_utex_fetch_i(nvx_p64(24u), x, y).x);
    return sc_key(nvx_utex_fetch_i(nvx_p64(16u), x, y).x);
}
void sc_fill(uint i, ivec2 p)
{
    float za = sc_depth(false, p.x, p.y), zb = sc_depth(true, p.x, p.y);
    vec2 ma = sc_motion(false, p.x, p.y), mb = sc_motion(true, p.x, p.y);
    window[i] = vec4(ma, za, float(uint(za)));
    window[TEXELS + i].xyz = vec3(mb, zb);
}

// does the texel at a target's offset (motion, integer part of the depth key) move with the pixel's own one?
bool sc_with(bool second, vec3 n, vec3 own, float lim)
{
    precise vec2 d = n.xy - own.xy;
    precise float s = d.y * d.y;
    s = fma(d.x, d.x, s);
    if (second)
        return s < lim;
    precise float k = n.z - own.z;
    return abs(k) < 3.0 || s < lim;
}
float sc_limit(vec2 own)
{
    precise float s = own.y * own.y;
    s = fma(own.x, own.x, s);
    return nvx_fmax(nvx_div_approx(s, uintBitsToFloat(nvx_p32(120u))), 1.0);
}
int64_t sc_value(vec3 own, vec2 inv)
{
    precise vec2 back = -own.xy * inv;
    return int64_t(packUint2x32(uvec2(uint(nvx_f2h(back.x)) << 16 | uint(nvx_f2h(back.y)), floatBitsToUint(own.z))));
}
ivec2 sc_dir(vec2 own) { return ivec2(own.x > 0.0 ? 1 : -1, own.y > 0.0 ? 1 : -1); }

// landing points of three window texels next to each other: their extremes and the middle one
struct sc_line { vec2 hi, lo, mid; vec3 own; };
sc_line sc_row(uint at, float x, float y)
{
    sc_line r;
    r.own = window[at + 1u].xyz;
    precise float x0 = x - 1.0, x2 = x + 1.0;
    precise vec2 a = vec2(x0, y) + window[at].xy, b = vec2(x, y) + r.own.xy, e = vec2(x2, y) + window[at + 2u].xy;
    r.hi = vec2(nvx_fmax(nvx_fmax(a.x, b.x), e.x), nvx_fmax(nvx_fmax(a.y, b.y), e.y));
    r.lo = vec2(nvx_fmin(nvx_fmin(a.x, b.x), e.x), nvx_fmin(nvx_fmin(a.y, b.y), e.y));
    r.mid = b;
    return r;
}

// the 2x2 targets of the pixel in the middle of three rows; true if its splat may be larger
bool sc_near(bool second, sc_line a, sc_line b, sc_line e, uint at, ivec2 p, ivec2 size, uint64_t dst, vec2 inv)
{
    vec2 hi = vec2(nvx_fmax(nvx_fmax(a.hi.x, b.hi.x), e.hi.x), nvx_fmax(nvx_fmax(a.hi.y, b.hi.y), e.hi.y));
    vec2 lo = vec2(nvx_fmin(nvx_fmin(a.lo.x, b.lo.x), e.lo.x), nvx_fmin(nvx_fmin(a.lo.y, b.lo.y), e.lo.y));
    precise vec2 up = abs(hi - b.mid), dn = abs(lo - b.mid);
    vec3 own = b.own;
    float lim = sc_limit(own.xy);
    int64_t key = sc_value(own, inv);
    ivec2 t = p + ivec2(own.xy), dir = sc_dir(own.xy);
    int row = dir.y > 0 ? int(ROW) : -int(ROW), line = dir.y > 0 ? size.x : -size.x;
    // targets are counted from one image row above, so that a splat that enters from there has no negative row
    uint to = (uint(t.y + 1) & 0xffffffu) * (uint(size.x) & 0xffffffu) + uint(t.x);
    dst -= uint64_t(uint(size.x)) * 8ul;
    bvec2 in0 = lessThan(uvec2(t), uvec2(size)), in1 = lessThan(uvec2(t + dir), uvec2(size));
    if (p.y >= size.y) in0.y = in1.y = false;
    // the pixel's own texel differs by 0 from itself, or by NaN
    bool self = abs(own.x) < uintBitsToFloat(0x7f800000u) && abs(own.y) < uintBitsToFloat(0x7f800000u);
    if (!self && !second) { precise float q = float(uint(own.z)) - own.z; self = abs(q) < 3.0; }
    if (in0.x && in0.y && self)
        atomicMin(NvxI64A(dst + uint64_t(to * 8u)).v, key);
    if (in1.x && in0.y && sc_with(second, window[uint(int(at) + dir.x)].xyw, own, lim))
        atomicMin(NvxI64A(dst + uint64_t((to + uint(dir.x)) * 8u)).v, key);
    if (in0.x && in1.y && sc_with(second, window[uint(int(at) + row)].xyw, own, lim))
        atomicMin(NvxI64A(dst + uint64_t((to + uint(line)) * 8u)).v, key);
    if (in1.x && in1.y && sc_with(second, window[uint(int(at) + row + dir.x)].xyw, own, lim))
        atomicMin(NvxI64A(dst + uint64_t((to + uint(line + dir.x)) * 8u)).v, key);
    return nvx_fmax(nvx_fmax(nvx_fmax(up.x, dn.x), up.y), dn.y) > 1.5;
}

// the targets outside the 2x2 of a splat of up to 5x5
void sc_wide(bool second, uint at, ivec2 p, ivec2 size, uint64_t dst, vec2 inv)
{
    precise vec2 c = vec2(p) + 0.5, mid = c + window[at].xy;
    vec3 own = window[at].xyz, hi = vec3(-10000.0), lo = vec3(10000.0);
    for (int i = 0; i < 9; i++) {
        ivec2 d = ivec2(i %% 3, i / 3) - 1;
        vec3 n = window[uint(int(at) + d.y * int(ROW) + d.x)].xyz;
        precise vec2 q = c + vec2(d);
        q += n.xy;
        hi = vec3(nvx_fmax(hi.x, q.x), nvx_fmax(hi.y, q.y), nvx_fmax(hi.z, n.z));
        lo = vec3(nvx_fmin(lo.x, q.x), nvx_fmin(lo.y, q.y), nvx_fmin(lo.z, n.z));
    }
    precise vec3 up = abs(hi - vec3(mid, own.z)), dn = abs(lo - vec3(mid, own.z));
    float cut = uintBitsToFloat(nvx_p32(124u));
    if (up.z > cut || dn.z > cut)
        return;                                        // a depth edge: 2x2
    precise vec2 far = vec2(nvx_fmax(up.x, dn.x), nvx_fmax(up.y, dn.y)) + 0.5;
    ivec2 reach = max(min(ivec2(ceil(far)), 5), 2);
    float lim = sc_limit(own.xy);
    int64_t key = sc_value(own, inv);
    ivec2 t = p + ivec2(own.xy), dir = sc_dir(own.xy);
    for (int j = 0; j < reach.y; j++)
        for (int i = j < 2 ? 2 : 0; i < reach.x; i++) {
            ivec2 d = ivec2(i, j) * dir, q = t + d;
            if (all(lessThan(uvec2(q), uvec2(size)))) {
                float z = second ? 0.0 : float(uint(sc_depth(false, p.x + d.x, p.y + d.y)));
                if (sc_with(second, vec3(sc_motion(second, p.x + d.x, p.y + d.y), z), own, lim))
                    atomicMin(NvxI64A(dst + uint64_t(uint(q.y * size.x + q.x) * 8u)).v, key);
            }
        }
}

void sc_column(bool second, uint at, ivec2 p, ivec2 size)
{
    precise vec2 inv = vec2(1.0 / float(uint(size.x)), 1.0 / float(uint(size.y)));
    uint64_t dst = second ? nvx_p64(48u) : nvx_p64(40u);
    precise float x = float(p.x) + 0.5, y = float(p.y) + 0.5;
    // T0's clamps at 10000 could change a splat inside a wider image
    uint wide = max(size.x, size.y) > 8192 ? %(ALL)du : 0u;
    sc_line r0 = sc_row(at, x, y - 1.0), r1 = sc_row(at + ROW, x, y);
%(STEPS)s
    if (wide != 0u)
        for (int k = 0; k < %(RL)d; k++)
            if ((wide >> k & 1u) != 0u && p.y + k < size.y)
                sc_wide(second, at + (uint(k) + 1u) * ROW + 1u, p + ivec2(0, k), size, dst, inv);
}

void main() {
    ivec2 tile = ivec2(gl_WorkGroupID.xy) * 16, size = ivec2(nvx_p32(112u), nvx_p32(116u));
    uint lane = gl_LocalInvocationID.x;
    uvec2 l = uvec2(lane & 15u, lane >> 4);
    // the window starts one texel up and left of the tile: 16x16 texels, two columns, two rows, and their 2x2 corner
    uint at = l.y * ROW + l.x;
    ivec2 p = tile + ivec2(l) - 1;
    for (uint k = 0u; k < 16u; k += LANES / 16u)
        sc_fill(at + k * ROW, p + ivec2(0, k));
%(RING)s
    controlBarrier(gl_ScopeWorkgroup, gl_ScopeWorkgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
    p = tile + ivec2(l.x, l.y * %(RL)du);
    if (all(lessThan(p, size))) {
        at = l.y * %(RL)du * ROW + l.x;
        sc_column(false, at, p, size);
        sc_column(true, TEXELS + at, p, size);
    }
}
'''
# the texels of the window beyond the 16x16 tile
RING = '''    uvec2 s = lane < 32u ? uvec2(16u + (lane >> 4), lane & 15u) : uvec2(lane & 15u, 16u + (lane >> 4 & 1u));
    sc_fill(s.y * ROW + s.x, tile + ivec2(s) - 1);
    if (lane < 4u)
        sc_fill((16u + (lane >> 1)) * ROW + 16u + (lane & 1u), tile + ivec2(15 + (lane & 1u), 15 + (lane >> 1)));'''

def build(src):
    i = src.find('void main() {')
    if i < 0 or 'shared uint smem[1944];\n' not in src or src.count('atomicMin') < 50:
        return None
    steps = []
    for k in range(RL):
        a, b, c = (f'r{(k + n) % 3}' for n in range(3))
        steps.append(f'''    {'sc_line ' if k == 0 else ''}{c} = sc_row(at + {k + 2}u * ROW, x, y + {k + 1}.0);
    if (sc_near(second, {a}, {b}, {c}, at + {k + 1}u * ROW + 1u, p + ivec2(0, {k}), size, dst, inv)) wide |= {1 << k}u;''')
    return (src[:i].replace('shared uint smem[1944];\n', '') +
            (BODY % dict(RL=RL, ALL=(1 << RL) - 1, STEPS='\n'.join(steps), RING=RING)).lstrip('\n'),
            [f't1_block {256 // RL} 1 1', 't1_grid 1 1 1 1 1 1'])
