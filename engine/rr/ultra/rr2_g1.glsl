// RR2_G11_1W (RDNA3, gfx11 exact arithmetic): a decoder's first kernel (KIND 2) with ONE wave per 8x8-token window,
// included by rr2_m.comp in place of its main. Every value is computed exactly as rr2_m.comp's four waves compute it
// (the same products in the same order, the same roundings); the one wave only does the four token slices' work in
// turn, so that what the four waves each did again is done once: the low tokens' operands, the head's projection
// weights, each token tile's operands (read once for both channel tiles) and the key tiles (widened once for the four
// query slices). Each FP8 operand read from shared memory is a widening (rr_gfx11.glsl g11_sc4p), which is where
// these stages spend their time. Shared memory stays at rr2_m.comp's arrays (8 KiB): this stage runs within a few
// percent of its time at four waves per SIMD (RX 7700 XT, 2026-12-14), so the fewer waves cost little.
#if KIND != 2 || RR2_PHASE != 0 || !defined(RR_GFX11) || !defined(G11_DIRECT) || defined(RR_G11_WIDE) || defined(RR_G11_WIDE_XT) || RR2_GROUP != 1
#error rr2_g1.glsl: a decoder's first kernel, gfx11 exact (G11_DIRECT), single shader, shared arrays in codes
#endif
// x of token slice wv's token (rr2_m.comp's xr), from the expansion in EX (kept to the end) and the skip input
void g1_x(uint wv, uint m, int x0, int y0, int ex, int ey, uint skOff, uint plane, float16_t s3, out float16_t xr[8])
{
    const uint lane = gl_SubgroupInvocationID, hl = lane >> 4u, col = lane & 15u;
    const int X0 = x0 >> 1, Y0 = y0 >> 1;
    const uint t = inter(16u * wv + col);
    const int kx = x0 + int(t & 7u), ky = y0 + int(t >> 3u);
    const uint tb = (skOff + uint(mirror(ky, ey) * ex + mirror(kx, ex)) * 32u) / 4u;
    const uint r = uint(((ky >> 1) - Y0) * 4 + ((kx >> 1) - X0)), s = uint(2 * (ky & 1) + (kx & 1));
    [[unroll]] for (uint h2 = 0u; h2 < 2u; ++h2) {
        const uint wd = 4u * m + 2u * hl + h2;
        const uint sk = TOK_IN(arena.w[tb + (wd >> 3u) * (plane >> 2u) + (wd & 7u)]);
        const uint ei = r * C + s * (C / 4u) + wd;
        [[unroll]] for (uint b = 0u; b < 4u; b += 2u) {
            MADD2(x, e4pair(sk, b >> 1u), s3, SHPAIR(EX, ei, b >> 1u))
            xr[4u * h2 + b] = x.x;
            xr[4u * h2 + b + 1u] = x.y;
        }
    }
}
// the attention sum held as binary16 pairs (its values are binary16 after every step): 4 registers a tile
#define ATV(wv, m, i) float(unpackFloat2x16(AT[wv][m][(i) >> 1])[(i) & 1])
#define ATK32(wv, m, a0, b0, a1, b1) { ACC p_; [[unroll]] for (int i_ = 0; i_ < 8; ++i_) p_[i_] = ATV(wv, m, i_) * 1.52587890625e-05; \
    p_ = coopMatMulAdd((a1), (b1), coopMatMulAdd((a0), (b0), p_)); [[unroll]] for (int i_ = 0; i_ < 8; i_ += 2) \
    AT[wv][m][i_ >> 1] = packFloat2x16(f16vec2(float16_t(p_[i_] * 65536.0), float16_t(p_[i_ + 1] * 65536.0))); }
void main()
{
    const uint lane = gl_SubgroupInvocationID;
    const uint hl = lane >> 4u, col = lane & 15u;
    RR_ZERO16 = uint16_t(gl_NumWorkGroups.z - 1u);
    const int ex = int(PRM(0)), ey = int(PRM(1)), hx = ex / 2, hy = ey / 2;
    const uint inOff = PRM(2), skOff = PRM(4), outOff = PRM(8), shift = PRM(20);
    const float16_t s1 = hb(PRM(23) >> 16u), s2 = hb(PRM(24) & 0xffffu), s3 = hb(PRM(24) >> 16u);
    const int x0 = 8 * int(RR2_WGX) - int(shift & 0xffffu), y0 = 8 * int(gl_WorkGroupID.y) - int(shift >> 16u);
    const uint plane = uint(ex * ey) * 32u, lplane = uint(hx * hy) * 32u;

    // ---------------------------------------------------------------- the block's input: expansion plus skip
    {
        const int X0 = x0 >> 1, Y0 = y0 >> 1;
        for (uint i = lane; i < 4u * CL; i += 32u) {
            const uint r = i / (CL / 4u), wd = i % (CL / 4u);
            const int X = mirror(X0 + int(r & 3u), hx), Y = mirror(Y0 + int(r >> 2u), hy);
            SHTOK(LOW, i, arena.w[(inOff + (wd >> 3u) * lplane + uint(Y * hx + X) * 32u) / 4u + (wd & 7u)])
        }
        barrier();
        B8 lb[CL / 16];
        [[unroll]] for (uint kt = 0u; kt < CL / 16; ++kt) SH8B(lb[kt], LOW, 4u * kt, CL / 4u);
        for (uint m = 0u; m < 4u * MT; ++m) {   // (rr2_m.comp: wave m / MT, its tile m % MT)
            RAC a;
            [[unroll]] for (int i = 0; i < 8; ++i) a[i] = BVP(BE, 16u * m + 8u * hl + uint(i));
            [[unroll]] for (uint kt = 0u; kt < CL / 16; kt += 2u) {
                A8 w0, w1;
                LDA(w0, W_WE, CL, m, kt); LDA(w1, W_WE, CL, m, kt + 1u);
                K32C(kt + 2u >= CL / 16, a, w0, lb[kt], w1, lb[kt + 1u])
            }
            SHQ8STB(a, EX, 4u * m, C)
        }
        barrier();
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
            [[unroll]] for (uint m = 0u; m < MT; ++m) {
                float16_t xr[8];
                g1_x(wv, m, x0, y0, ex, ey, skOff, plane, s3, xr);
                const uint xa = (16u * wv + col) * (C / 4u) + 4u * m + 2u * hl;
                SHPUT(XT, xa, g11_code2(f16vec2(xr[0], xr[1])) | (g11_code2(f16vec2(xr[2], xr[3])) << 16u))
                SHPUT(XT, xa + 1u, g11_code2(f16vec2(xr[4], xr[5])) | (g11_code2(f16vec2(xr[6], xr[7])) << 16u))
            }
        }
        barrier();
    }

    // ---------------------------------------------------------------- attention: the heads' out-projections sum up
    uvec4 AT[4][MT];
    [[unroll]] for (uint wv = 0u; wv < 4u; ++wv)
        [[unroll]] for (uint m = 0u; m < MT; ++m)
            [[unroll]] for (int i = 0; i < 8; i += 2)
                AT[wv][m][i >> 1] = packFloat2x16(f16vec2(float16_t(BV(BO, 16u * m + 8u * hl + uint(i))), float16_t(BV(BO, 16u * m + 8u * hl + uint(i + 1)))));
    [[dont_unroll]] for (uint hd = 0u; hd < NH; ++hd) {
        barrier();   // done with the previous head's QK / V
        {   // the 8 jobs (token tile n, channel tile c): the weights once, each token tile's operands once
            A8 wk[2][MT];
            B8 wvb[2][MT];
            [[unroll]] for (uint c = 0u; c < 2u; ++c)
                [[unroll]] for (uint kt = 0u; kt < MT; ++kt) {
                    LDA(wk[c][kt], W_WQK0 + HEAD * hd, C, c, kt);
                    LDB(wvb[c][kt], W_WV0 + HEAD * hd, 32u, kt, c);
                }
            [[dont_unroll]] for (uint n = 0u; n < 4u; ++n) {
                B8 xb[MT];
                A8 xa[MT];
                [[unroll]] for (uint kt = 0u; kt < MT; ++kt) {
                    SH8B(xb[kt], XT, n * 4u * C + 4u * kt, C / 4u);
                    SH8A(xa[kt], XT, n * 4u * C + 4u * kt, C / 4u);
                }
                [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                    RAC a = RAC(RV(float16_t(0.0))), v = RAC(RV(float16_t(0.0)));
                    [[unroll]] for (uint kt = 0u; kt < MT; kt += 2u) {
                        K32C(kt + 2u >= MT, a, wk[c][kt], xb[kt], wk[c][kt + 1u], xb[kt + 1u])   // (from zero)
                        K32C(kt + 2u >= MT, v, xa[kt], wvb[c][kt], xa[kt + 1u], wvb[c][kt + 1u])
                    }
                    SHQ8STA(a, KVS, KVA(n * (16u * KQS) + 4u * c), KQS)
                    SHQ8STA(v, KVS, KVA(KVB + c * (16u * KVR) + 4u * n), KVR)
                }
            }
        }
        barrier();
        // the key tiles, widened once for the four query slices
        A8 kk0[4], kk1[4];
        [[unroll]] for (uint kt = 0u; kt < 4u; ++kt) {
            SH8A(kk0[kt], KVS, KVA(kt * (16u * KQS)), KQS);
            SH8A(kk1[kt], KVS, KVA(kt * (16u * KQS) + 4u), KQS);
        }
        [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
            // scores^T (keys x query slice wv) = QK . QK^T + bias, the cubic softmax down each column
            B8 Qb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) SH8B(Qb[c], KVS, KVA(wv * (16u * KQS) + 4u * c), KQS);
            B8 Pb[4];
#ifdef G11_RELAX
            float rsc;   // 1 / the column's sum, times 2^-8 (the numerators enter the products unscaled)
#endif
            uvec4 PbW[4];
            {
                float16_t e[4][8];
                [[unroll]] for (uint kt = 0u; kt < 4u; ++kt) {
                    HAC c;
                    ACC b_;
                    const uint o_ = (W_BIAS0_F + HEAD * hd) / 4u + (kt * 4u + wv) * 256u +
                        16u * (gl_SubgroupInvocationID & 15u) + 8u * (gl_SubgroupInvocationID >> 4u);
#ifdef RR2_WPOS
                    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) b_[i_] = w32f.w[W_FSC / 4u + o_ + uint(i_)];   // (scaled copy)
#else
                    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) b_[i_] = w32f.w[o_ + uint(i_)] * 1.52587890625e-05;
#endif
                    ACC p_ = coopMatMulAdd(kk1[kt], Qb[1], coopMatMulAdd(kk0[kt], Qb[0], b_));
#ifndef G11_RELAX
                    [[unroll]] for (int i_ = 0; i_ < 8; ++i_) c[i_] = float16_t(p_[i_] * 65536.0);
#endif
#ifdef G11_RELAX
                    [[unroll]] for (uint q_ = 0u; q_ < 4u; ++q_) { const f16vec2 g_ = g11_cubic2(p_[2u * q_], p_[2u * q_ + 1u]); e[kt][2u * q_] = g_.x; e[kt][2u * q_ + 1u] = g_.y; }
#else
                    [[unroll]] for (int i = 0; i < 8; ++i) e[kt][i] = hb(uint(w16u.w[W_CUBIC / 2u + bh(c[i])]));
#endif
                }
                f16vec2 ep[4][4];
                [[unroll]] for (uint kt = 0u; kt < 4u; ++kt)
                    [[unroll]] for (uint q = 0u; q < 4u; ++q) ep[kt][q] = f16vec2(e[kt][2u * q], e[kt][2u * q + 1u]);
                precise f16vec2 st[2];
                [[unroll]] for (uint tq = 0u; tq < 2u; ++tq) {
                    const uint q0 = 2u * tq, q1 = q0 + 1u;
                    precise f16vec2 ev = (ep[0][q0] + ep[0][q1]) + (ep[2][q0] + ep[2][q1]);
                    precise f16vec2 od = (ep[1][q0] + ep[1][q1]) + (ep[3][q0] + ep[3][q1]);
                    st[tq] = ev + od;
                }
                precise f16vec2 loc = st[0] + st[1];
                const uint other = subgroupShuffleXor(packFloat2x16(loc), 16u);
                precise f16vec2 o = hl == 0u ? loc + unpackFloat2x16(other) : unpackFloat2x16(other) + loc;
                precise float16_t rs = o.x + o.y;
                const float16_t r = float16_t(1.0 / float(rs));
#ifdef G11_RELAX
                rsc = (1.0 / float(rs)) * 0.00390625;
#endif
                const f16vec2 r2 = f16vec2(r, r);
                [[unroll]] for (uint kt = 0u; kt < 4u; ++kt)
                    [[unroll]] for (uint q = 0u; q < 4u; ++q) {
                        precise f16vec2 pv = ep[kt][q] * r2;
#ifdef G11_RELAX
                        PbW[kt][q] = packFloat2x16(ep[kt][q]);
#else
                        PbW[kt][q] = g11_wid2p(pv);
#endif
                    }
            }
            [[unroll]] for (uint kt = 0u; kt < 4u; ++kt) G11_BW(Pb[kt], PbW[kt])
            // O^T = V^T P^T, then the out-projection
            B8 Ob[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                RAC o = RAC(RV(float16_t(0.0)));
                [[unroll]] for (uint ks = 0u; ks < 2u; ++ks) {
                    A8 v0, v1;
                    SH8A(v0, KVS, KVA(KVB + c * (16u * KVR) + 8u * ks), KVR);
                    SH8A(v1, KVS, KVA(KVB + c * (16u * KVR) + 8u * ks + 4u), KVR);
                    K32C(ks == 1u, o, v0, Pb[2u * ks], v1, Pb[2u * ks + 1u])   // (from zero)
                }
#ifdef G11_RELAX
                [[unroll]] for (int i_ = 0; i_ < 8; ++i_) o[i_] *= rsc;
#endif
                G11_BWA(Ob[c], o)
            }
            [[unroll]] for (uint m = 0u; m < MT; ++m) {
                A8 a0, a1;
                LDA(a0, W_WO0 + HEAD * hd, 32u, m, 0u); LDA(a1, W_WO0 + HEAD * hd, 32u, m, 1u);
                ATK32(wv, m, a0, Ob[0], a1, Ob[1])
            }
        }
    }

    // ---------------------------------------------------------------- per token slice: r = x + attention * s1, the
    // MLP, y = r + MLP * s2 (as rr2_m.comp's wave wv)
    [[unroll]] for (uint wv = 0u; wv < 4u; ++wv) {
        const uint t = inter(16u * wv + col);
        const int tx = x0 + int(t & 7u), ty = y0 + int(t >> 3u);
        const bool inside = tx >= 0 && ty >= 0 && tx < ex && ty < ey;
        RVT rv[MT][8];
        B8 Nb[MT];
        [[unroll]] for (uint m = 0u; m < MT; ++m) {
            uvec4 NbW;
            float16_t xr[8];
            g1_x(wv, m, x0, y0, ex, ey, skOff, plane, s3, xr);
            [[unroll]] for (int i = 0; i < 8; i += 2) {
                const float16_t xb0 = xr[i], xb1 = xr[i + 1];
                RESID(r0, ATV(wv, m, i), s1, xb0)
                RESID(r1, ATV(wv, m, i + 1), s1, xb1)
                rv[m][i] = r0;
                rv[m][i + 1] = r1;
                NbW[i >> 1] = g11_wid2(f16vec2(float16_t(r0), float16_t(r1)));
            }
            G11_BW(Nb[m], NbW)
        }
        RAC ML[MT];
        [[unroll]] for (uint m = 0u; m < MT; ++m)
            [[unroll]] for (int i = 0; i < 8; ++i) ML[m][i] = BVP(BU, 16u * m + 8u * hl + uint(i));   // (scaled, K32S)
        [[dont_unroll]] for (uint br = 0u; br < NB; ++br) {
            const uint w1 = W_WD0 + BRANCH * br, w2 = W_WU0 + BRANCH * br;
            B8 Hb[2];
            [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                RAC h;
                [[unroll]] for (int i = 0; i < 8; ++i) h[i] = BVSP(BD0, BRANCHB, br, 16u * c + 8u * hl + uint(i));
                [[unroll]] for (uint kt = 0u; kt < MT; kt += 2u) {
                    A8 a0, a1;
                    LDA(a0, w1, C, c, kt); LDA(a1, w1, C, c, kt + 1u);
                    K32C(kt + 2u >= MT, h, a0, Nb[kt], a1, Nb[kt + 1u])
                }
                ACT8(Hb[c], h)
            }
            [[unroll]] for (uint m = 0u; m < MT; ++m) {
                A8 a0, a1;
                LDA(a0, w2, 32u, m, 0u); LDA(a1, w2, 32u, m, 1u);
                K32S(ML[m], a0, Hb[0], a1, Hb[1])
            }
        }
        const uint o = (outOff + uint(ty * ex + tx) * 32u) >> 2u;
        [[unroll]] for (uint m = 0u; m < MT; ++m) {
            uvec2 TbC = uvec2(0u);
            [[unroll]] for (int i = 0; i < 8; i += 2) {
                RESID(y0, UNS(ML[m][i]), s2, rv[m][i])
                RESID(y1, UNS(ML[m][i + 1]), s2, rv[m][i + 1])
                Q8R2(TbC, i, y0, y1)
            }
            const uint at = 4u * (m & 1u) + 2u * hl;
            if (inside) { arena.w[o + (m >> 1u) * (plane >> 2u) + at] = TOK_OUT(TbC.x); arena.w[o + (m >> 1u) * (plane >> 2u) + at + 1u] = TOK_OUT(TbC.y); }
        }
    }
}
