// Preset F on RDNA4: what NVIDIA's decoder 0 kernel 1 does behind its network block, written for the block's 64-lane wave,
// a pixel a lane (gen_rr2_enc0.py --dec0_1 --merged): the pixel's output channels to the reconstruction's inputs. The
// same formulas as the kernel's, in f32. rr2_w.comp RR2_TAIL64 leaves the block's result in shared memory: per token
// (raster order) twelve binary16 pairs, natural channels 2k and 2k + 1 at k; the kernel uses channels 0 to 17:
//  0-2, 3    the low-resolution guide's tint, how much of it replaces the pixel's own guide
//  4-6       S184        7-9   S200: two axes and their correlation
//  10-13     S192: weights (softmax)        14-17   S176 (tanh)
#define TP32(o) param.w[(o) >> 2]
#define TPF(o) uintBitsToFloat(param.w[(o) >> 2])
#define TC(k) vec2(unpackFloat2x16(SM[12u * l + (k)]))
vec3 t_sig(vec3 x) { return 1.0 / (exp2(x * uintBitsToFloat(0xBFB8AA3Bu)) + 1.0); }
vec2 t_sig(vec2 x) { return 1.0 / (exp2(x * uintBitsToFloat(0xBFB8AA3Bu)) + 1.0); }
vec4 t_tanh(vec4 x) { return 2.0 / (exp2(x * (2.0 * uintBitsToFloat(0xBFB8AA3Bu))) + 1.0) - 1.0; }
vec3 t_guide(uint at) { const uint a = arena.w[at], b = arena.w[at + 1u]; return vec3(unpackHalf2x16(a), unpackHalf2x16(b).x); }
void rr2_tail()
{
    const uint l = gl_SubgroupInvocationID;
    const ivec2 W = ivec2(TP32(0u), TP32(4u));
    const ivec2 p = ivec2(gl_WorkGroupID.xy * 8u) - ivec2(param.w[20] & 0xffffu, param.w[20] >> 16) + ivec2(l & 7u, l >> 3u);
    if (any(greaterThanEqual(uvec2(p), uvec2(W)))) return;
    const vec2 c0 = TC(0u), c1 = TC(1u), c2 = TC(2u), c3 = TC(3u), c4 = TC(4u), c5 = TC(5u), c6 = TC(6u), c7 = TC(7u), c8 = TC(8u);
    const vec3 s = t_sig(vec3(c2, c3.x));
    imageStore(S184, p, vec4(s, 0.0));
    const float mx = max(max(c5.x, c5.y), max(c6.x, c6.y));
    vec4 w = exp2((vec4(c5, c6) - mx) * uintBitsToFloat(0x3FB8AA3Bu));
    w *= 1.0 / ((w.x + w.y) + (w.z + w.w));
    imageStore(S192, p, w);
    imageStore(S176, p, t_tanh(vec4(c7, c8)));
    const vec2 ab = TPF(208u) * t_sig(clamp(vec2(c3.y, c4.x), vec2(-20.0), vec2(20.0)));
    const float t = 2.0 / (exp2(c4.y * (TPF(212u) * 2.0 * uintBitsToFloat(0xBFB8AA3Bu))) + 1.0) - 1.0;
    imageStore(S200, p, vec4(ab * ab, t * ab.x * ab.y, 0.0));

    // the guide: the pixel's own (encoder 0's), and the half-resolution one sampled bilinearly and tinted
    const vec2 tz = t_sig(vec2(c1));
    const vec3 tint = vec3(t_sig(c0), tz.x) * float(uint16BitsToFloat16(uint16_t(TP32(92u) & 0xffffu)));
    const ivec2 h = W >> 1, i0 = max(p - 1, 0) >> 1, i1 = min(i0 + 1, h - 1);
    const vec2 f = mix(mix(vec2(0.75), vec2(0.25), equal(p & 1, ivec2(1))), vec2(0.0), equal(p, ivec2(0)));
    const uint lo = TP32(48u) / 4u, r0 = lo + 2u * uint(i0.y * h.x), r1 = lo + 2u * uint(i1.y * h.x);
    const vec3 g = mix(mix(t_guide(r0 + 2u * uint(i0.x)), t_guide(r0 + 2u * uint(i1.x)), f.x), mix(t_guide(r1 + 2u * uint(i0.x)), t_guide(r1 + 2u * uint(i1.x)), f.x), f.y);
    const uint px = 2u * uint(W.x * p.y + p.x);
    const vec3 y = min(mix(t_guide(TP32(56u) / 4u + px), g * tint, tz.y), vec3(65504.0));
    arena.w[TP32(64u) / 4u + px] = packFloat2x16(f16vec2(y.xy)); arena.w[TP32(64u) / 4u + px + 1u] = packFloat2x16(f16vec2(y.z, 0.0));
}
