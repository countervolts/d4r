// rr2_q8.comp OPT_HEAD: the attention of a single-shader stage with fewer operations around the same int8 products.
//  - one query/key scale and one value scale for the window (not per token / per channel): the scores need no scale per row,
//    the value sums none per channel (rr2_pack.py folds the value matrix's channel scales into the out-projection)
//  - the heads' out-projections accumulate in one int32 sum, rescaled in place between heads; the sums start from the bits
//    of 1.5 * 2^23, so they are floats without a conversion
//  - the cubic of the softmax as a smoothstep of a score mapped to [0, 1], whose clamp costs nothing
//  - rows 8 - 15 (the second half of a wave) keep their K words in the order 2 3 0 1, so that a lane's own half of an
//    exchanged operand comes first in every lane
#define OPT_WMAX(v) { v = max(v, uintBitsToFloat(subgroupShuffleXor(floatBitsToUint(v), 1u))); \
    v = max(v, uintBitsToFloat(subgroupShuffleXor(floatBitsToUint(v), 2u))); v = max(v, uintBitsToFloat(subgroupShuffleXor(floatBitsToUint(v), 4u))); \
    v = max(v, uintBitsToFloat(subgroupShuffleXor(floatBitsToUint(v), 8u))); v = max(v, uintBitsToFloat(subgroupShuffleXor(floatBitsToUint(v), 16u))); }
#define OPT_OWN_FIRST(dst, lo, hi) { (dst).q[0] = lo; (dst).q[1] = hi; (dst).q[2] = subgroupShuffleXor(lo, 16u); (dst).q[3] = subgroupShuffleXor(hi, 16u); }
#ifdef RR_G10_QK16
#define OPT_QKT 1u
#else
#define OPT_QKT 2u
#endif
    Q8I ATI[MT];
    [[unroll]] for (uint m = 0u; m < MT; ++m) [[unroll]] for (int i = 0; i < 8; ++i) ATI[m].s[i] = OPT_MAGIC_I;
    float asc = 0.0, vprev = 0.0;      // the sums' scale (per query), the previous head's value maximum
    [[dont_unroll]] for (uint hd = 0u; hd < NH; ++hd) {
        barrier();   // previous head's KVS done
        // ---------------------------------------------------------------- queries / keys: integer sums and their maximum
        const float qws = w32f.w[W_Q_WQK0 + QHEAD * hd];     // one weight scale per head
        float qmx = 0.0;
#if defined(RR_TOKL) || defined(RR_TOKLW_QK)
        const uint tl_hh = wv & 1u, tok_tl = (wv >> 1u) * 32u + lane;
        const float qsb = XTS[tok_tl];
        float qf[16];
#ifdef RR_G10_QK16
        if (tl_hh == 0u)
#endif
        {
            int acc[16];
            [[unroll]] for (int o = 0; o < 16; ++o) acc[o] = 0;
            const uint wq_base = W_Q_WQK0 + QHEAD * hd + tl_hh * Q8_BLK(C);
            [[unroll]] for (uint kt = 0u; kt < MT; ++kt) {
                uint a4[4];
                [[unroll]] for (uint i = 0u; i < 4u; ++i) a4[i] = XT8[tok_tl * Q8_XS + 4u * kt + i];
                [[unroll]] for (uint blk = 0u; blk < 4u; ++blk) {
                    const uint wb_ = wq_base + 16u + kt * 64u + blk * 16u;
                    [[unroll]] for (uint r = 0u; r < 4u; ++r) {
                        const uvec4 q_ = w128.w[(wb_ + r * 4u) >> 2u];
                        acc[blk * 4u + r] += dotPacked4x8EXT(int(q_.x), int(a4[0]));
                        acc[blk * 4u + r] += dotPacked4x8EXT(int(q_.y), int(a4[1]));
                        acc[blk * 4u + r] += dotPacked4x8EXT(int(q_.z), int(a4[2]));
                        acc[blk * 4u + r] += dotPacked4x8EXT(int(q_.w), int(a4[3]));
                    }
                }
            }
            [[unroll]] for (int i = 0; i < 16; ++i) qf[i] = float(acc[i]);
            [[unroll]] for (int i = 0; i < 16; i += 2) qmx = max(max(abs(qf[i]), abs(qf[i + 1])), qmx);
            qmx *= qsb;
            OPT_WMAX(qmx)
        }
#else
        const float qsb = XTS[16u * wv + col];
        float qF[2][8];
        [[unroll]] for (uint c = 0u; c < 2u; ++c) {
            Q8I sum; Q8_ZERO(sum)
            [[unroll]] for (uint kt = 0u; kt < MT; ++kt) {
                Q8M wq, xb;
                LDA8(wq, W_Q_WQK0 + QHEAD * hd, C, c, kt);
                LDQ_B(xb, XT8, (16u * wv) * Q8_XS + 4u * kt, Q8_XS);
                Q8_DOT16(sum, wq, xb)
            }
            [[unroll]] for (int i = 0; i < 8; ++i) qF[c][i] = float(sum.s[i]);
            [[unroll]] for (int i = 0; i < 8; i += 2) qmx = max(max(abs(qF[c][i]), abs(qF[c][i + 1])), qmx);
        }
        qmx *= qsb;
        OPT_WMAX(qmx)
#endif
        // ---------------------------------------------------------------- values (rows: this wave's 16 tokens)
        float vF[2][8], vmx = 0.0;
        {
            const float sa = XTS[16u * wv + g10_arow(lane)];
            Q8_ROW_SCALES(rs_, sa)
            [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                Q8I sum; Q8_ZERO(sum)
                [[unroll]] for (uint kt = 0u; kt < MT; ++kt) {
                    Q8M xa, wvq;
                    LDQ_A(xa, XT8, (16u * wv) * Q8_XS + 4u * kt, Q8_XS);
                    LDB8(wvq, W_Q_WV0 + QHEAD * hd, C, c, kt);
                    Q8_DOT16(sum, xa, wvq)
                }
                [[unroll]] for (int i = 0; i < 8; ++i) vF[c][i] = float(sum.s[i]) * rs_[i];
                [[unroll]] for (int i = 0; i < 8; i += 2) vmx = max(max(abs(vF[c][i]), abs(vF[c][i + 1])), vmx);
            }
            OPT_WMAX(vmx)
        }
        if (lane == 0u) { VBMAX[wv] = floatBitsToUint(qmx); VBMAX[4u + wv] = floatBitsToUint(vmx); }
        barrier();
        float qM = subgroupBroadcastFirst(max(max(uintBitsToFloat(VBMAX[0]), uintBitsToFloat(VBMAX[1])), max(uintBitsToFloat(VBMAX[2]), uintBitsToFloat(VBMAX[3]))));
        float vM = subgroupBroadcastFirst(max(max(uintBitsToFloat(VBMAX[4]), uintBitsToFloat(VBMAX[5])), max(uintBitsToFloat(VBMAX[6]), uintBitsToFloat(VBMAX[7]))));
        // the exact path's range (+-448), per value: rare
        const float qlim = Q8_MAX_VAL / qws;
        if (!(qM < qlim)) {
            qM = qlim;
#if defined(RR_TOKL) || defined(RR_TOKLW_QK)
            [[unroll]] for (int i = 0; i < 16; ++i) qf[i] = clamp(qf[i], -qlim / qsb, qlim / qsb);
#else
            [[unroll]] for (uint c = 0u; c < 2u; ++c) [[unroll]] for (int i = 0; i < 8; ++i) qF[c][i] = clamp(qF[c][i], -qlim / qsb, qlim / qsb);
#endif
        }
        if (!(vM * OPT_VSMAX < Q8_MAX_VAL)) {
            [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                const float vlim = Q8_MAX_VAL / max(w32f.w[W_VS_F / 4u + (C == 32 ? 0u : 32u * hd) + 16u * c + col], 1e-9);
                [[unroll]] for (int i = 0; i < 8; ++i) vF[c][i] = clamp(vF[c][i], -vlim, vlim);
            }
            vM = min(vM, OPT_VLIM);
            [[unroll]] for (uint c = 0u; c < 2u; ++c) [[unroll]] for (int i = 0; i < 8; ++i) vF[c][i] = clamp(vF[c][i], -vM, vM);
        }
        qM = max(qM, 1e-9);
        vM = max(max(vM, 0.5 * vprev), 1e-9);
        vprev = vM;
#if defined(RR_TOKL) || defined(RR_TOKLW_QK)
#ifdef RR_G10_QK16
        if (tl_hh == 0u)
#endif
        {
            const float inv = (127.0 / 256.0) / qM * qsb;
            [[unroll]] for (int w = 0; w < 4; ++w) {
                uint qw_;
                Q8_JOIN_F32(qw_, qf, 4 * w, inv)
                KV(tok_tl * Q8_QK_STRIDE + 4u * tl_hh + uint(w)) = qw_;
            }
        }
#else
        {
            const float inv = (127.0 / 256.0) / qM * qsb;
            const uint base = (16u * wv + col) * Q8_QK_STRIDE + 2u * hl;
            [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                uint lo, hi;
                Q8_JOIN_F32(lo, qF[c], 0, inv) Q8_JOIN_F32(hi, qF[c], 4, inv)
                KV(base + 4u * c) = lo; KV(base + 4u * c + 1u) = hi;
            }
        }
#endif
        {
            const float inv = (127.0 / 256.0) / vM;
            const uint base = Q8_VBASE + col * Q8_V_STRIDE + 4u * wv + 2u * (hl ^ (col >> 3u));
            [[unroll]] for (uint c = 0u; c < 2u; ++c) {
                uint lo, hi;
                Q8_JOIN_F32(lo, vF[c], 0, inv) Q8_JOIN_F32(hi, vF[c], 4, inv)
                KV(base + 16u * c * Q8_V_STRIDE) = lo; KV(base + 16u * c * Q8_V_STRIDE + 1u) = hi;
            }
        }
        barrier();
        // ---------------------------------------------------------------- scores and softmax numerators
        Q8M Qb[2];
        [[unroll]] for (uint cc = 0u; cc < OPT_QKT; ++cc)
            LDKV_B(Qb[cc], (16u * wv) * Q8_QK_STRIDE + 4u * cc, Q8_QK_STRIDE);
        f16vec2 ep[4][4];
        const float qs1 = qM * qws * (1.0 / 127.0), qsc = qs1 * qs1 * OPT_CUBIC_IN;
#define OPT_SC(i) float16_t(clamp(fma(float(sum.s[i]), qsc, w32f.w[boff + uint(i)]), 0.0, 1.0))
#define OPT_SCORES(kt) { \
            Q8I sum; Q8_ZERO(sum) \
            [[unroll]] for (uint cc = 0u; cc < OPT_QKT; ++cc) { \
                Q8M kq; \
                LDKV_A(kq, (16u * kt) * Q8_QK_STRIDE + 4u * cc, Q8_QK_STRIDE); \
                Q8_DOT16(sum, kq, Qb[cc]) \
            } \
            const uint boff = (W_BIAS0_F + HEAD * hd) / 4u + (kt * 4u + wv) * 256u + 16u * (lane & 15u) + 8u * (lane >> 4u); \
            [[unroll]] for (int q_ = 0; q_ < 4; ++q_) { \
                const f16vec2 m_ = f16vec2(OPT_SC(2 * q_), OPT_SC(2 * q_ + 1)); \
                const f16vec2 u_ = fma(m_ * m_, fma(m_, f16vec2(OPT_CUBIC_3), f16vec2(OPT_CUBIC_2)), f16vec2(OPT_CUBIC_0)); \
                ep[kt][q_] = uint16BitsToFloat16(float16BitsToUint16(u_) << 5us);     /* -exp: u's bit 10 lands on the sign */ \
            } }
#if C == 32 || defined(OPT_SYM)
        const uint scomp_ = wv == 0u ? 0x0Bu : wv == 1u ? 0x06u : wv == 2u ? 0x0Du : 0x0Au;    // the score matrix is symmetric
        [[unroll]] for (uint kt = 0u; kt < 4u; ++kt) {
            if (((scomp_ >> kt) & 1u) != 0u) {
                OPT_SCORES(kt)
                if (kt != wv) {
                    const uint a_ = min(wv, kt), b_ = max(wv, kt);
                    const uint pair_ = a_ == 0u ? b_ - 1u : (a_ == 1u ? b_ + 1u : 5u);
#ifdef OPT_SCH
                    [[unroll]] for (uint q_ = 0u; q_ < 8u; ++q_)     // [the other tile's token][this one's]: the reader's pairs lie side by side
                        SCH[pair_ * 288u + (8u * hl + q_) * 18u + col] = ep[kt][q_ >> 1u][q_ & 1u];
#else
                    const uint wb_ = pair_ * Q8_SCM_SLOT + col * Q8_SCM_STRIDE + 4u * hl;
                    [[unroll]] for (uint q_ = 0u; q_ < 4u; ++q_) OPT_SCW(wb_ + q_) = packFloat2x16(ep[kt][q_]);
#endif
                }
            }
        }
        barrier();
        [[unroll]] for (uint kt = 0u; kt < 4u; ++kt) {
            if (((scomp_ >> kt) & 1u) == 0u) {
                const uint a_ = min(wv, kt), b_ = max(wv, kt);
                const uint pair_ = a_ == 0u ? b_ - 1u : (a_ == 1u ? b_ + 1u : 5u), slot_ = pair_ * Q8_SCM_SLOT;
#ifdef OPT_SCH
                [[unroll]] for (uint q_ = 0u; q_ < 4u; ++q_)
                    ep[kt][q_] = f16vec2(SCH[pair_ * 288u + col * 18u + 8u * hl + 2u * q_], SCH[pair_ * 288u + col * 18u + 8u * hl + 2u * q_ + 1u]);
#else
                [[unroll]] for (uint q2_ = 0u; q2_ < 4u; ++q2_) {
                    const uint a0_ = 8u * hl + 2u * q2_;
                    const uint w0_ = OPT_SCW(slot_ + a0_ * Q8_SCM_STRIDE + (col >> 1u));
                    const uint w1_ = OPT_SCW(slot_ + (a0_ + 1u) * Q8_SCM_STRIDE + (col >> 1u));
                    const uint h0_ = (col & 1u) == 0u ? (w0_ & 0xffffu) : (w0_ >> 16u);
                    const uint h1_ = (col & 1u) == 0u ? (w1_ & 0xffffu) : (w1_ >> 16u);
                    ep[kt][q2_] = f16vec2(uint16BitsToFloat16(uint16_t(h0_)), uint16BitsToFloat16(uint16_t(h1_)));
                }
#endif
            }
        }
#else
        [[unroll]] for (uint kt = 0u; kt < 4u; ++kt) OPT_SCORES(kt)
#endif
        // P's codes are normalised by their own integer sum
        float16_t pmx1 = float16_t(0.0);
        [[unroll]] for (uint kt = 0u; kt < 4u; ++kt)
            [[unroll]] for (uint q = 0u; q < 4u; ++q) pmx1 = max(max(-ep[kt][q].x, -ep[kt][q].y), pmx1);
        const float pmxa_ = float(pmx1);
        const float pmxf = max(max(pmxa_, uintBitsToFloat(subgroupShuffleXor(floatBitsToUint(pmxa_), 16u))), 1e-5);
        const f16vec2 pinv = f16vec2(float16_t((-127.0 / 256.0) / pmxf));    // ep = -exp: the codes and their sum are positive
        Q8M PbQ[4];
        int psum = 0;
        [[unroll]] for (uint kt = 0u; kt < 4u; ++kt) {
            const uint lo = q8_pack4_16(packFloat2x16(ep[kt][0]), packFloat2x16(ep[kt][1]), pinv);
            const uint hi = q8_pack4_16(packFloat2x16(ep[kt][2]), packFloat2x16(ep[kt][3]), pinv);
            psum += dotPacked4x8EXT(int(lo), 0x01010101);
            psum += dotPacked4x8EXT(int(hi), 0x01010101);
            OPT_OWN_FIRST(PbQ[kt], lo, hi)
        }
        psum += int(subgroupShuffleXor(uint(psum), 16u));
        const float pv = vM * (1.0 / 127.0) / float(psum);   // the scale of P . V
#define OPT_RESCALE(s1) if (hd > 0u) { \
            const float ra = asc / (s1), ro = fma(ra, -OPT_MAGIC, OPT_MAGIC); \
            [[unroll]] for (uint m = 0u; m < MT; ++m) \
                [[unroll]] for (int i = 0; i < 8; ++i) ATI[m].s[i] = floatBitsToInt(fma(intBitsToFloat(ATI[m].s[i]), ra, ro)); \
        } \
        asc = s1;
#if C == 32 && defined(RR_G10_WO_FOLD)
        // (the ratio of two heads' scales is bounded: |sum| <= 127 psum, and vM halves at most from head to head)
        OPT_RESCALE(pv)
        [[unroll]] for (uint c = 0u; c < 2u; ++c) {
            const uint chrow = 16u * c + g10_arow(lane);
            [[unroll]] for (uint kt = 0u; kt < 4u; ++kt) {
                Q8M vq;
                const uint b_ = Q8_VBASE + chrow * Q8_V_STRIDE + 4u * kt;
                vq.q[0] = KV(b_); vq.q[1] = KV(b_ + 1u); vq.q[2] = KV(b_ + 2u); vq.q[3] = KV(b_ + 3u);
                Q8_DOT16(ATI[c], vq, PbQ[kt])
            }
        }
#else
        float oF[2][8], omx = 1.0;
        [[unroll]] for (uint c = 0u; c < 2u; ++c) {
            Q8I sum; Q8_ZERO(sum)
            const uint chrow = 16u * c + g10_arow(lane);
            [[unroll]] for (uint kt = 0u; kt < 4u; ++kt) {
                Q8M vq;
                const uint b_ = Q8_VBASE + chrow * Q8_V_STRIDE + 4u * kt;
                vq.q[0] = KV(b_); vq.q[1] = KV(b_ + 1u); vq.q[2] = KV(b_ + 2u); vq.q[3] = KV(b_ + 3u);
                Q8_DOT16(sum, vq, PbQ[kt])
            }
            [[unroll]] for (int i = 0; i < 8; ++i) oF[c][i] = float(sum.s[i]);
            [[unroll]] for (int i = 0; i < 8; i += 2) omx = max(max(abs(oF[c][i]), abs(oF[c][i + 1])), omx);
        }
        omx = max(omx, uintBitsToFloat(subgroupShuffleXor(floatBitsToUint(omx), 16u)));
        const float pv1 = pv * (1.0 / 127.0);
        const float osc = max(omx * pv1, asc);          // never below the earlier heads' scale
        const float oinv = (127.0 / 256.0 / 127.0) * pv / osc;
        OPT_RESCALE(osc)
        Q8M ObQ[2];
        [[unroll]] for (uint c = 0u; c < 2u; ++c) {
            uint lo, hi;
            Q8_JOIN_F32(lo, oF[c], 0, oinv) Q8_JOIN_F32(hi, oF[c], 4, oinv)
            OPT_OWN_FIRST(ObQ[c], lo, hi)
        }
        [[unroll]] for (uint m = 0u; m < MT; ++m) {
            Q8M w0_, w1_;
            LDA8(w0_, W_Q_WO0 + QHEAD * hd, 32u, m, 0u);
            LDA8(w1_, W_Q_WO0 + QHEAD * hd, 32u, m, 1u);
            Q8_DOT16(ATI[m], w0_, ObQ[0])
            Q8_DOT16(ATI[m], w1_, ObQ[1])
        }
#endif
    }
    const float aof = OPT_OPAQUE(-OPT_MAGIC * asc);
#define OPT_AT(m, i) fma(intBitsToFloat(ATI[m].s[i]), asc, aof)
