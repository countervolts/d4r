// rr2_q8.comp OPT_ENC: encoder 0's embedding. The gather left the features as int8 rows (12 words) in KV and their scale in XTS. Both
// branches share one hidden scale per token and one integer sum per output (as OPT_MLP); a lane holds 16 channels of its token, which is how
// the block's int8 input is stored, so nothing is transposed.
    {
        const uint tl_hh = wv & 1u, tok_tl = (wv >> 1u) * 32u + lane;
        f16vec2 hv2[16];
        {
            const float sb_r = XTS[tok_tl], isb = 1.0 / sb_r;
            uint a4[12];
            [[unroll]] for (uint i = 0u; i < 12u; ++i) a4[i] = i < 11u ? KV(tok_tl * Q8_FEAT_STRIDE + i) : 0u;
            [[unroll]] for (uint br = 0u; br < 2u; ++br) {
                const uint wd_base = W_Q_EWD0 + QEBRANCH * br + tl_hh * Q8_BLK(48u), dbias = (W_EBD0_F + EBRANCH * br) / 4u + 16u * tl_hh;
                int acc[16];
                [[unroll]] for (uint o = 0u; o < 16u; ++o) acc[o] = 0;
                [[unroll]] for (uint kt = 0u; kt < 3u; ++kt)
                    [[unroll]] for (uint r = 0u; r < 16u; ++r) {
                        const uvec4 q_ = w128.w[(wd_base + 16u + kt * 64u + r * 4u) >> 2u];
                        [[unroll]] for (uint i = 0u; i < 4u; ++i) if (4u * kt + i < 11u) acc[r] += dotPacked4x8EXT(int(q_[i]), int(a4[4u * kt + i]));
                    }
#define OPT_EH(i) float16_t(fma(float(acc[i]), w32f.w[wd_base + uint(i)] * sb_r, w32f.w[dbias + uint(i)]))
                [[unroll]] for (int k = 0; k < 8; ++k) hv2[8u * br + uint(k)] = q8_act2(f16vec2(OPT_EH(2 * k), OPT_EH(2 * k + 1)));
            }
        }
        float16_t lmx_ = float16_t(0.0);
        [[unroll]] for (uint k = 0u; k < 16u; ++k) lmx_ = q8_max3(hv2[k], lmx_);
        OPT_MXS(tl_hh * 64u + tok_tl) = floatBitsToUint(float(lmx_));
        barrier();
        float mf = max(max(float(lmx_), uintBitsToFloat(OPT_MXS((tl_hh ^ 1u) * 64u + tok_tl))), 1e-3);
        const bool sat_h = !(mf < Q8_HMAX);
        if (subgroupAny(sat_h)) {
            [[unroll]] for (uint k = 0u; k < 16u; ++k) hv2[k] = q8_sat2h(hv2[k]);
            mf = min(mf, Q8_HMAX);
        }
        const f16vec2 hinv = f16vec2(float16_t((127.0 / 256.0) / mf));
        uint hw[2][8];
        [[unroll]] for (uint br = 0u; br < 2u; ++br)
            [[unroll]] for (uint w = 0u; w < 4u; ++w) {
                hw[br][w] = q8_pack4_16(packFloat2x16(hv2[8u * br + 2u * w]), packFloat2x16(hv2[8u * br + 2u * w + 1u]), hinv);
                KV(br * OPT_HB + OPT_HA(4u * tl_hh + w)) = hw[br][w];
            }
        barrier();
        [[unroll]] for (uint br = 0u; br < 2u; ++br) [[unroll]] for (uint w = 0u; w < 4u; ++w) hw[br][4u + w] = KV(br * OPT_HB + OPT_HA(4u * (tl_hh ^ 1u) + w));
        int acc[16];
        [[unroll]] for (uint o = 0u; o < 16u; ++o) acc[o] = OPT_MAGIC_I;
        [[unroll]] for (uint br = 0u; br < 2u; ++br)
            [[unroll]] for (uint kt = 0u; kt < 2u; ++kt)
                [[unroll]] for (uint r = 0u; r < 16u; ++r) {
                    const uvec4 q_ = w128.w[(W_Q_EWU0 + QEBRANCH * br + tl_hh * Q8_BLK(C) + 16u + (kt ^ tl_hh) * 64u + r * 4u) >> 2u];
                    [[unroll]] for (uint i = 0u; i < 4u; ++i) acc[r] += dotPacked4x8EXT(int(q_[i]), int(hw[br][4u * kt + i]));
                }
        // x: this lane's 16 channels, then int8 with the token's scale
        const float hsc = mf * Q8_HSC, hof = OPT_OPAQUE(-OPT_MAGIC * hsc);
        f16vec2 xp[8];
        float16_t xmx = float16_t(0.0);
        [[unroll]] for (uint k = 0u; k < 8u; ++k) {
            const uint o = 16u * tl_hh + 2u * k;
            xp[k] = f16vec2(float16_t(fma(fma(intBitsToFloat(acc[2u * k]), hsc, hof), w32f.w[W_EWS_F / 4u + o], w32f.w[W_EBU_F / 4u + o])),
                            float16_t(fma(fma(intBitsToFloat(acc[2u * k + 1u]), hsc, hof), w32f.w[W_EWS_F / 4u + o + 1u], w32f.w[W_EBU_F / 4u + o + 1u])));
            xmx = q8_max3(xp[k], xmx);
        }
        OPT_MXS(tl_hh * 64u + tok_tl) = floatBitsToUint(float(xmx));
        barrier();
        float xM = max(max(float(xmx), uintBitsToFloat(OPT_MXS((tl_hh ^ 1u) * 64u + tok_tl))), 1e-3);
        const bool sat_x = !(xM < Q8_MAX_VAL);
        if (subgroupAny(sat_x)) {
            [[unroll]] for (uint k = 0u; k < 8u; ++k) xp[k] = q8_sat2(xp[k]);
            xM = min(xM, Q8_MAX_VAL);
        }
        const f16vec2 xinv = f16vec2(float16_t((127.0 / 256.0) / xM));
        [[unroll]] for (uint w = 0u; w < 4u; ++w)
            XT8[tok_tl * Q8_XS + 4u * tl_hh + w] = q8_pack4_16(packFloat2x16(xp[2u * w]), packFloat2x16(xp[2u * w + 1u]), xinv);
        if (tl_hh == 0u) XTS[tok_tl] = xM * (1.0 / 127.0);
    }
    barrier();
