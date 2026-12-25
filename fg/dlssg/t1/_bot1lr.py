# custom_block{0,1}_conv_bot1_hf_kernel computed at the resolution of its input (fast accumulation only, not bit-exact).
#
# The layer upsamples its input 2x (bilinear, align_corners = false) and runs a 3x3 convolution on the result. Both are
# linear, so an output pixel is also a 3x3 convolution of the input itself, with one set of weights for each of the four
# output pixels an input pixel covers:  out[2y+ay][2x+ax][c] = bias_c + sum_{ly,lx,k} in[y+ly-1][x+lx-1][k] * F[ay,ax,c][ly,lx,k],
# F = the layer's weights times the interpolation coefficients. A slice keeps at most 4 of the 8 channels, so its 4 x 4
# results fill the 16 columns of one WMMA: a quarter of the matrix products of the direct form (which used 1, 3 or 4 of
# 16 columns) and no upsampled tile.
# The two only differ on the outermost output pixels: the interpolation clamps its coordinates to the input, the
# convolution reads zeros outside the upsampled image. The input tile is clamped, and the taps that lie outside are
# taken off again for those pixels.
import _conv
from _conv import CM, header


def bot1(CB, TH, variant, groups, RPW=1, CNT=(4, 1, 3)):
    """params as _conv.bot1. Workgroup: 16 x TH input pixels (32 x 2TH output), all 3 slices; warp = (slice z, RPW rows).
       `groups` persistent workgroups keep the folded weights in registers and loop over the tiles."""
    assert TH % RPW == 0
    S, CIN, CP = 9 * CB, 16 * CB, 8 * CB
    WPS = TH // RPW                     # warps per slice
    warps = 3 * WPS
    CS = CIN + _conv.PAD
    TINZ = 18 * (TH + 2) * CS           # clamped input tile of one slice, halves
    W0 = max(3 * TINZ, 3 * S * 256)     # the layer's weights [c 8][s][16]
    BOFF = W0 + 8 * S * 16              # bias rows [z][16][16]
    STG = BOFF + 3 * 256                # results [z][row][16 pixels][phase ay, ax][4 channels]
    TOT = STG + 3 * TH * 256
    NBR, BSTR = 256, 16                 # bias halves per slice, row distance of its load
    # the layer's weight of channel c, step t * CB + (kp >> 3), channel pair kp & 7, for the edge pixels
    EDGEW = 'smem[(%du >> 1) + (c * %du + t * %du + (kp >> 3)) * 8u + (kp & 7u)]' % (W0, S, CB)
    if TOT * 2 > _conv.LDS:
        # the tiles take the place of the weights: the edge pixels read theirs from memory; one bias row, loaded 16 times
        EDGEW = ('NvxU32(wp + uint64_t(((t * %du + (kp >> 3)) * 128u + ((kp >> 2) & 1u) * 64u + c * 8u + (kp & 3u) * 2u) * 2u)).v' % CB)
        W0, STG = 3 * S * 256, 3 * TINZ
        BOFF = max(W0 + 8 * S * 16, STG + 3 * TH * 256)
        NBR, BSTR = 16, 0
        TOT = BOFF + 3 * 16
    N = warps * 32
    NIN = 3 * 18 * (TH + 2) * (CIN // 8)
    g = dict(CB=CB, S=S, CIN=CIN, CP=CP, C8=CIN // 8, CS=CS, TH=TH, RPW=RPW, WPS=WPS, TINZ=TINZ, W0=W0, BOFF=BOFF,
             STG=STG, N=N, NIN=NIN, NPF=(NIN + N - 1) // N, NPX=18 * (TH + 2), CM=CM, NW=8 * S * 8,
             EDGEW=EDGEW, NBR=NBR, BSH=NBR.bit_length() - 1, BSTR=BSTR, CNT0=CNT[0], CNT1=CNT[1], CNT2=CNT[2], NRING=2 * 32 + 2 * 2 * TH, TH2=2 * TH)
    g['PUTI'] = _conv.put8('(q / %(NPX)du) * %(TINZ)du + (q %% %(NPX)du) * %(CS)du + c8 * 8u' % g, 'pf[i_]')
    if variant == 'b0':
        g['PARAMS'] = r'''
    uint Hi = nvx_p32(60u), Wi = nvx_p32(64u), cpi = nvx_p32(68u) >> 1;
    int Ho = int(nvx_p32(84u)), Wo = int(nvx_p32(88u));
    uint64_t ip[3] = uint64_t[3](nvx_p64(32u), nvx_p64(40u), nvx_p64(48u));
    uint64_t op[3] = uint64_t[3](nvx_p64(72u), nvx_p64(96u), nvx_p64(120u));'''
        # one invocation per pair of output pixels (2x, 2x+1): 16 + 4 + 12 bytes
        g['STORE'] = r'''
        for (uint e = lid; e < %(TH)du * 32u; e += %(N)du) {
            uint i = e & 15u, ay = (e >> 4) & 1u, r = e >> 5;
            int gx = 2 * (x0 + int(i)), gy = 2 * (y0 + int(r)) + int(ay);
            if (gx >= Wo || gy >= Ho)
                continue;
            uint px = uint(gy * Wo + gx), s0 = (%(STG)du >> 1) + (r * 16u + i) * 8u + ay * 4u;
            uint s1 = s0 + %(TH)du * 128u, s2 = s1 + %(TH)du * 128u;
            uvec4 a = uvec4(smem[s0], smem[s0 + 1u], smem[s0 + 2u], smem[s0 + 3u]);
            uint b = clamp6((smem[s1] & 0xffffu) | (smem[s1 + 2u] << 16));
            uint c0 = clamp6(smem[s2]), c1 = clamp6((smem[s2 + 1u] & 0xffffu) | (smem[s2 + 2u] << 16));
            uint c2 = clamp6((smem[s2 + 2u] >> 16) | (smem[s2 + 3u] << 16));
            if (gx + 1 < Wo) {
                NvxU32x4a4(op[0] + uint64_t(px) * 8ul).v = a;
                NvxU32(op[1] + uint64_t(px) * 2ul).v = b;
                NvxU32(op[2] + uint64_t(px) * 6ul).v = c0;
                NvxU32(op[2] + uint64_t(px) * 6ul + 4ul).v = c1;
                NvxU32(op[2] + uint64_t(px) * 6ul + 8ul).v = c2;
            } else {
                NvxU32(op[0] + uint64_t(px) * 8ul).v = a.x;
                NvxU32(op[0] + uint64_t(px) * 8ul + 4ul).v = a.y;
                NvxU16(op[1] + uint64_t(px) * 2ul).v = uint16_t(b & 0xffffu);
                NvxU32(op[2] + uint64_t(px) * 6ul).v = c0;
                NvxU16(op[2] + uint64_t(px) * 6ul + 4ul).v = uint16_t(c1 & 0xffffu);
            }
        }''' % g
    else:
        g['PARAMS'] = r'''
    uint Hi = nvx_p32(84u), Wi = nvx_p32(88u), cpi = nvx_p32(92u) >> 1;
    int Ho = int(nvx_p32(108u)), Wo = int(nvx_p32(112u));
    uint64_t ip[3] = uint64_t[3](nvx_p64(32u), nvx_p64(40u), nvx_p64(48u));
    uint64_t rp[3] = uint64_t[3](nvx_p64(56u), nvx_p64(64u), nvx_p64(72u));
    uint64_t op = nvx_p64(96u);'''
        # one invocation per output pixel: the 8 channels of the three slices in one 16-byte store
        g['STORE'] = r'''
        for (uint e = lid; e < %(TH)du * 64u; e += %(N)du) {
            uint ph = e & 3u, i = (e >> 2) & 15u, r = e >> 6;       // phase = ay * 2 + ax
            int gx = 2 * (x0 + int(i)) + int(ph & 1u), gy = 2 * (y0 + int(r)) + int(ph >> 1);
            if (gx >= Wo || gy >= Ho)
                continue;
            uint px = uint(gy * Wo + gx), s0 = (%(STG)du >> 1) + (r * 16u + i) * 8u + ph * 2u;
            uint s1 = s0 + %(TH)du * 128u, s2 = s1 + %(TH)du * 128u;
            uvec2 r0 = NvxU32x2a4(rp[0] + uint64_t(px) * 8ul).v;
            uint r1 = uint(NvxU16(rp[1] + uint64_t(px) * 2ul).v);
            uint r2 = uint(NvxU16(rp[2] + uint64_t(px) * 6ul).v), r3 = uint(NvxU16(rp[2] + uint64_t(px) * 6ul + 2ul).v);
            uint r4 = uint(NvxU16(rp[2] + uint64_t(px) * 6ul + 4ul).v);
            uint c0 = smem[s2];
            uvec4 o;
            o.x = packFloat2x16(unpackFloat2x16(smem[s0]) + unpackFloat2x16(r0.x) * float16_t(2.0));
            o.y = packFloat2x16(unpackFloat2x16(smem[s0 + 1u]) + unpackFloat2x16(r0.y) * float16_t(2.0));
            o.z = packFloat2x16(unpackFloat2x16(clamp6((smem[s1] & 0xffffu) | (c0 << 16))) + unpackFloat2x16(r1 | (r2 << 16)));
            o.w = packFloat2x16(unpackFloat2x16(clamp6((c0 >> 16) | (smem[s2 + 1u] << 16))) + unpackFloat2x16(r3 | (r4 << 16)));
            NvxU32x4a4(op + uint64_t(px) * 16ul).v = o;
        }''' % g
    body = r'''
layout(buffer_reference, buffer_reference_align = 4, scalar) buffer NvxU32x2a4 { uvec2 v; };
const uint CNT[3] = uint[3](%(CNT0)du, %(CNT1)du, %(CNT2)du);      // channels a slice keeps, and its first one
const uint BASE[3] = uint[3](0u, %(CNT0)du, %(CNT0)du + %(CNT1)du);
// coefficient of input pixel x + l - 1 in the upsampled pixel 2x + o - 1
const float UP[12] = float[12](0.75, 0.25, 0.0,  0.25, 0.75, 0.0,  0.0, 0.75, 0.25,  0.0, 0.25, 0.75);

uint clamp6(uint v) { return packFloat2x16(min(max(unpackFloat2x16(v), f16vec2(-6.0)), f16vec2(6.0))); }

// taps h of the upsampled image around output pixel 2x + a -> taps l of the input around x (the rows of UP)
void fold(bool a, vec2 h0, vec2 h1, vec2 h2, out vec2 l[3]) {
    l[0] = a ? 0.25 * h0 : 0.75 * h0 + 0.25 * h1;
    l[1] = a ? 0.75 * (h0 + h1) + 0.25 * h2 : 0.25 * h0 + 0.75 * (h1 + h2);
    l[2] = a ? 0.25 * h1 + 0.75 * h2 : 0.25 * h2;
}

void main() {
    uint64_t wp = nvx_p64(0u), bp = nvx_p64(8u);%(PARAMS)s
    uint w = gl_SubgroupID, lid = w * 32u + gl_SubgroupInvocationID, z = w / %(WPS)du;
    uint ntx = (Wi + 15u) / 16u, nty = (Hi + %(TH)du - 1u) / %(TH)du;
    uvec4 pf[%(NPF)d];
    uint tt = gl_WorkGroupID.x, nt = tt;
    if (nt < ntx * nty) {           // the first tile's input
        int nx0 = int(nt %% ntx) * 16, ny0 = int(nt / ntx) * %(TH)d;
        [[unroll]] for (uint i_ = 0u; i_ < %(NPF)du; i_++) {
            uint e = lid + %(N)du * i_, c8 = e %% %(C8)du, q = e / %(C8)du, p = q %% %(NPX)du;
            if (e < %(NIN)du) {
                uint gx = uint(clamp(nx0 - 1 + int(p %% 18u), 0, int(Wi) - 1)), gy = uint(clamp(ny0 - 1 + int(p / 18u), 0, int(Hi) - 1));
                pf[i_] = NvxU32x4a4(ip[q / %(NPX)du] + uint64_t(((gy * Wi + gx) * cpi + c8 * 4u) * 4u)).v;
            }
        }
    }
    // the layer's weights: halves s*128 + kh*64 + c*8 + (0..7) hold [k = 8kh + 0..7] of channel c, step s = tap * CB + cb
    for (uint e = lid; e < %(NW)du; e += %(N)du) {
        uint kp = e & 7u, s = (e >> 3) %% %(S)du, c = (e >> 3) / %(S)du;
        smem[(%(W0)du >> 1) + e] = NvxU32(wp + uint64_t((s * 128u + (kp >> 2) * 64u + c * 8u + (kp & 3u) * 2u) * 2u)).v;
    }
    for (uint e = lid; e < 3u * %(NBR)du; e += %(N)du) {
        uint cl = e & 3u, zz = e >> %(BSH)d;
        smh[%(BOFF)du + e] = cl < CNT[zz] ? uint16BitsToFloat16(NvxU16(bp + uint64_t((BASE[zz] + cl) * 2u)).v) : float16_t(0.0);
    }
    barrier();
    // folded weights: column n = ay * 8 + ax * 4 + channel of the slice. The coefficients are separable: one invocation
    // folds the 3x3 taps of a channel pair along x, then y, for one phase (columns of channels a slice drops stay unset)
    for (uint e = lid; e < %(CP)du * 32u; e += %(N)du) {
        uint kp = e & 7u, ph = (e >> 3) & 3u, c = (e >> 5) & 7u, cb = e >> 8;
        uint zz = c < BASE[1] ? 0u : (c < BASE[2] ? 1u : 2u);
        bool ax = (ph & 1u) != 0u, ay = (ph & 2u) != 0u;
        vec2 h[9], v[3];
        [[unroll]] for (uint t = 0u; t < 9u; t++)
            h[t] = vec2(unpackFloat2x16(smem[(%(W0)du >> 1) + (c * %(S)du + t * %(CB)du + cb) * 8u + kp]));
        [[unroll]] for (uint ky = 0u; ky < 3u; ky++) {
            fold(ax, h[ky * 3u], h[ky * 3u + 1u], h[ky * 3u + 2u], v);
            h[ky * 3u] = v[0]; h[ky * 3u + 1u] = v[1]; h[ky * 3u + 2u] = v[2];
        }
        [[unroll]] for (uint lx = 0u; lx < 3u; lx++) {
            fold(ay, h[lx], h[lx + 3u], h[lx + 6u], v);
            [[unroll]] for (uint ly = 0u; ly < 3u; ly++)
                smem[(zz * %(S)du + (ly * 3u + lx) * %(CB)du + cb) * 128u + (ph * 4u + c - BASE[zz]) * 8u + kp] = packFloat2x16(f16vec2(v[ly]));
        }
    }
    barrier();
    coopmat<float16_t, %(CM)s, gl_MatrixUseB> bw[%(S)d];
    [[unroll]] for (uint s = 0u; s < %(S)du; s++)
        coopMatLoad(bw[s], smh, (z * %(S)du + s) * 256u, 16u, gl_CooperativeMatrixLayoutColumnMajor);
    for (; tt < ntx * nty; tt = nt) {
        barrier();
        [[unroll]] for (uint i_ = 0u; i_ < %(NPF)du; i_++) {
            uint e = lid + %(N)du * i_, c8 = e %% %(C8)du, q = e / %(C8)du;
            if (e < %(NIN)du)
                %(PUTI)s
        }
        nt = tt + gl_NumWorkGroups.x;
        if (nt < ntx * nty) {           // the next tile's input, fetched while this one computes
            int nx0 = int(nt %% ntx) * 16, ny0 = int(nt / ntx) * %(TH)d;
            [[unroll]] for (uint i_ = 0u; i_ < %(NPF)du; i_++) {
                uint e = lid + %(N)du * i_, c8 = e %% %(C8)du, q = e / %(C8)du, p = q %% %(NPX)du;
                if (e < %(NIN)du) {
                    uint gx = uint(clamp(nx0 - 1 + int(p %% 18u), 0, int(Wi) - 1)), gy = uint(clamp(ny0 - 1 + int(p / 18u), 0, int(Hi) - 1));
                    pf[i_] = NvxU32x4a4(ip[q / %(NPX)du] + uint64_t(((gy * Wi + gx) * cpi + c8 * 4u) * 4u)).v;
                }
            }
        }
        int x0 = int(tt %% ntx) * 16, y0 = int(tt / ntx) * %(TH)d;
        barrier();
        [[unroll]] for (uint rr = 0u; rr < %(RPW)du; rr++) {
            uint r = (w %% %(WPS)du) * %(RPW)du + rr;
            coopmat<float16_t, %(CM)s, gl_MatrixUseAccumulator> c16;
            coopMatLoad(c16, smh, %(BOFF)du + z * %(NBR)du, %(BSTR)du, gl_CooperativeMatrixLayoutRowMajor);
            coopmat<float, %(CM)s, gl_MatrixUseAccumulator> acc = coopmat<float, %(CM)s, gl_MatrixUseAccumulator>(c16);
            [[unroll]] for (uint s = 0u; s < %(S)du; s++) {
                uint t = s / %(CB)du, cb = s %% %(CB)du;
                coopmat<float16_t, %(CM)s, gl_MatrixUseA> a;
                coopMatLoad(a, smh, z * %(TINZ)du + ((r + t / 3u) * 18u + t %% 3u) * %(CS)du + cb * 16u, %(CS)du, gl_CooperativeMatrixLayoutRowMajor);
                acc = coopMatMulAdd(a, bw[s], acc);
            }
            coopMatStore(coopmat<float16_t, %(CM)s, gl_MatrixUseAccumulator>(acc), smh, %(STG)du + (z * %(TH)du + r) * 256u, 16u,
                         gl_CooperativeMatrixLayoutRowMajor);
        }
        barrier();
        // outermost output pixels: take the taps outside the upsampled image off again
        bool top = y0 == 0, bot = 2 * y0 + %(TH2)d >= Ho, lef = x0 == 0, rig = 2 * x0 + 32 >= Wo;
        if (top || bot || lef || rig) {
            uint n0 = top ? 32u : 0u, n1 = n0 + (bot ? 32u : 0u), n2 = n1 + (lef ? %(TH2)du : 0u), n3 = n2 + (rig ? %(TH2)du : 0u);
            for (uint e = lid; e < n3 * %(CP)du; e += %(N)du) {
                uint kp = e %% %(CP)du, q = e / %(CP)du;
                int x, y;                               // output pixel inside the tile
                if (q < n1) {
                    x = int(q & 31u);
                    y = q < n0 ? 0 : Ho - 1 - 2 * y0;
                } else {
                    y = int(q - (q < n2 ? n1 : n2));
                    x = q < n2 ? 0 : Wo - 1 - 2 * x0;
                }
                int gx = 2 * x0 + x, gy = 2 * y0 + y;
                // a corner belongs to its row; pixels outside the image are not stored
                bool on = gx < Wo && gy < Ho && (q < n1 || (gy != 0 && gy != Ho - 1));
                vec4 s0 = vec4(0.0), s1 = vec4(0.0);
                if (on)
                    for (uint t = 0u; t < 9u; t++) {
                        int kx = int(t %% 3u) - 1, ky = int(t / 3u) - 1;
                        if (gx + kx >= 0 && gx + kx < Wo && gy + ky >= 0 && gy + ky < Ho)
                            continue;
                        // the clamped upsampled pixel (x + kx, y + ky) of the three slices
                        uint ox = uint((x & 1) + kx + 1), oy = uint((y & 1) + ky + 1);
                        vec2 u[3] = vec2[3](vec2(0.0), vec2(0.0), vec2(0.0));
                        for (uint l = 0u; l < 9u; l++) {
                            float f = UP[oy * 3u + l / 3u] * UP[ox * 3u + l %% 3u];
                            if (f == 0.0)
                                continue;
                            uint p = (uint(y >> 1) + l / 3u) * 18u + uint(x >> 1) + l %% 3u;
                            [[unroll]] for (uint zz = 0u; zz < 3u; zz++)
                                u[zz] += f * vec2(unpackFloat2x16(smem[((zz * %(TINZ)du + p * %(CS)du) >> 1) + kp]));
                        }
                        [[unroll]] for (uint c = 0u; c < 8u; c++) {
                            uint zz = c < BASE[1] ? 0u : (c < BASE[2] ? 1u : 2u);
                            float d = dot(u[zz], vec2(unpackFloat2x16(%(EDGEW)s)));
                            if (c < 4u) s0[c] += d; else s1[c - 4u] += d;
                        }
                    }
                s0 = subgroupClusteredAdd(s0, %(CP)d);
                s1 = subgroupClusteredAdd(s1, %(CP)d);
                if (on && kp == 0u) {
                    [[unroll]] for (uint c = 0u; c < 8u; c++) {
                        uint zz = c < BASE[1] ? 0u : (c < BASE[2] ? 1u : 2u);
                        uint o = %(STG)du + (zz * %(TH)du + uint(y >> 1)) * 256u + uint(x >> 1) * 16u + uint(y & 1) * 8u + uint(x & 1) * 4u + c - BASE[zz];
                        smh[o] = float16_t(float(smh[o]) - (c < 4u ? s0[c] : s1[c - 4u]));
                    }
                }
            }
            barrier();
        }%(STORE)s
    }
}
'''
    h = header(TOT)
    cut = h.index('\n') + 1                 # after #version
    h = h[:cut] + '#extension GL_KHR_shader_subgroup_clustered : require\n' + h[cut:]
    return h + body % g, ['t1_block 32 %d 1' % warps, 't1_fixed %d 1 1' % groups]
