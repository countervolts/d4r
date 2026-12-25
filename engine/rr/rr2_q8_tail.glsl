// rr2_q8.comp OPT_TAIL: dec0_1's output, on the MLP's own lanes (a lane is one pixel). The output pass reads 18 of the 32 channels, so the last
// matrix has only those columns: 0 - 9 on the waves with tl_hh = 0 (guide gates, mask, filter shape), 10 - 17 on the others (rr2_pack.py).
    {
        const uint t_ = inter(tok_tl);
        const int px = x0 + int(t_ & 7u), py = y0 + int(t_ >> 3u);
        const float hof = OPT_OPAQUE(-OPT_MAGIC * hsc);
        float y[10];
        [[unroll]] for (uint k = 0u; k < 5u; ++k) {
            if (k < 4u || tl_hh == 0u) {
                const vec2 r_ = vec2(unpackFloat2x16(RSH[(5u * tl_hh + k) * 66u + tok_tl]));
                [[unroll]] for (uint i = 0u; i < 2u; ++i) {
                    const uint o = 2u * k + i;
                    y[o] = fma(fma(intBitsToFloat(accu[o]), hsc, hof), w32f.w[W_TLS_F / 4u + 16u * tl_hh + o], r_[i] + w32f.w[W_TLB_F / 4u + 16u * tl_hh + o]);
                }
            }
        }
#define OPT_SIG(v) (1.0 / (exp2((v) * -1.4426950216293335) + 1.0))
#define OPT_TANH(v) (1.0 - 2.0 / (exp2((v) * 2.885390043258667) + 1.0))
        if (px >= 0 && py >= 0 && px < ex && py < ey) {
            const ivec2 p_ = ivec2(px, py);
            if (tl_hh == 0u) {
                imageStore(S184, p_, vec4(OPT_SIG(y[4]), OPT_SIG(y[5]), OPT_SIG(y[6]), 0.0));
                const float a_ = uintBitsToFloat(PRM(52)) * OPT_SIG(y[7]), b_ = uintBitsToFloat(PRM(52)) * OPT_SIG(y[8]);
                imageStore(S200, p_, vec4(a_ * a_, b_ * b_, a_ * b_ * OPT_TANH(y[9] * uintBitsToFloat(PRM(53))), 0.0));
                // the guide: the level below's, bilinear, blended with the encoder's
                const int bx = max(px - 1, 0) >> 1, by = max(py - 1, 0) >> 1, x1 = min(bx + 1, hx - 1), y1 = min(by + 1, hy - 1);
                const float wx = px == 0 ? 0.0 : ((px & 1) != 0 ? 0.25 : 0.75), wy = py == 0 ? 0.0 : ((py & 1) != 0 ? 0.25 : 0.75);
                const f16vec4 up = mix(mix(guideAt(gInOff, bx, by, hx), guideAt(gInOff, x1, by, hx), float16_t(wx)),
                                       mix(guideAt(gInOff, bx, y1, hx), guideAt(gInOff, x1, y1, hx), float16_t(wx)), float16_t(wy));
                const float16_t al = float16_t(OPT_SIG(y[3]));
                const f16vec3 pg = up.xyz * f16vec3(OPT_SIG(y[0]) * float(s0), OPT_SIG(y[1]) * float(s0), OPT_SIG(y[2]) * float(s0));
                const f16vec4 o4 = min(mix(guideAt(gEncOff, px, py, ex), f16vec4(pg, float16_t(0.0)), al), f16vec4(65504.0));
                const uint a = (gOutOff + uint(py * ex + px) * 8u) >> 2u;
                arena.w[a] = packFloat2x16(o4.xy);
                arena.w[a + 1u] = packFloat2x16(o4.zw);
            } else {
                const float mx = max(max(y[0], y[1]), max(y[2], y[3]));
                const vec4 e_ = exp2((vec4(y[0], y[1], y[2], y[3]) - mx) * 1.4426950216293335);
                imageStore(S192, p_, e_ * (1.0 / (e_.x + e_.y + e_.z + e_.w)));
                imageStore(S176, p_, vec4(OPT_TANH(y[4]), OPT_TANH(y[5]), OPT_TANH(y[6]), OPT_TANH(y[7])));
            }
        }
    }
    return;
