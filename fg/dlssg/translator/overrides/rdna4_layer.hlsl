// A layer of DLSS-G's network with its weights in registers (rdna4_layers.py defines the names in capitals).
// These layers are too small to fill the GPU: their time is that of a few waves, and staging the weights, the bias and the
// result in shared memory was most of it. Here a wave makes one tile of 16 output channels: it loads its weights once,
// straight into the B operands, and does R image rows with them, the rows side by side, so that a weight is done with after
// its step and a product never waits for the one before. The group's waves share the input tile in shared memory.
// Same products in the same order as the T1 kernels: the results are the same bits.
//
// ags_wmma.hlsli's operands, lane l of 32: A holds row l % 16, columns 8 (l / 16) + 0 .. 7; B and the accumulators column
// l % 16, rows 8 (l / 16) + 0 .. 7.
#define NTHR (NT * 32u)
#define TW 18u                        // the input tile, with the taps' border
#define TH (R + 2u)
#if DENSE
// CIN channels of a pixel side by side, so a row's three taps are one run of 3 CIN inputs: fewer products than 16 a tap
#define CPR (CIN / 2u)                // words from a pixel to the next
#define NIN (ROW / 4u * TH)
#else
#define CPR (CIN / 2u + 2u)           // (two more than its channels: a matrix's rows meet other banks)
#define NIN (TW * TH * (CIN / 8u))
#endif
#define NI ((NIN + NTHR - 1u) / NTHR)
static uint lane, col, hf, T;

// the lane's part of step s's B operand: 8 of the 16 inputs (hf) of output channel col
uint4 weight(uint base, uint s)
{
    const uint tap = TAP_Y(s) * KS + TAP_X(s), c = CHUNK(s);
#if !DENSE
    // blocks of 128 halves [oc / 8][ky][kx][c]
    return nvx_mem.Load4(base + (tap * (CIN / 16u) + c) * 256u);
#elif OIHW
    // [oc][ky][kx * CIN + c]
    const uint4 v = nvx_mem.Load4(base + (TAP_Y(s) * 3u * CPR + c * 8u) * 4u), i = c * 8u + hf * 4u + uint4(0u, 1u, 2u, 3u);
    return select(i < 3u * CPR, v, uint4(0u, 0u, 0u, 0u));
#else
    // blocks of 128 halves [g][ky][kx]: [c / 8][oc % 8][c % 8]
    uint4 v;
    [unroll] for (uint j = 0u; j < 4u; ++j) {
        const uint i = c * 8u + hf * 4u + j, kx = i / CPR, p = i % CPR;
        v[j] = i < 3u * CPR ? nvx_mem.Load(base + (TAP_Y(s) * 3u + kx) * 256u + (p >> 2) * 128u + (p & 3u) * 4u) : 0u;
    }
    return v;
#endif
}
Matrix16 operandB(uint4 v)
{
#if DL1
    // dl1's blocks have inputs 0, 1 | 8, 9 | 2, 3 | 10, 11 | ... of a channel side by side: a lane has inputs 0 - 3 and 8 - 11, or 4 - 7 and 12 - 15: it trades two words with the lane of the other half
    const uint2 o = WaveReadLaneAt(hf == 0u ? v.yw : v.xz, WaveGetLaneIndex() ^ 16u);
    v = hf == 0u ? uint4(v.x, v.z, o.x, o.y) : uint4(o.x, o.y, v.y, v.w);
#endif
    Matrix16 b;
    [unroll] for (uint i = 0u; i < 4u; ++i) { b.reg[i] = v[i]; b.reg[i + 4u] = 0u; }
    return b;
}
uint4 input(uint base, uint words) { return nvx_mem.Load4(min(base + words * 4u, nvx_ext.memLast)); }
// two pixels a word of channels 2 n (lo) and 2 n + 1 (hi) -> the channel pair of each pixel
uint2 pairs(uint lo, uint hi) { return uint2((lo & 0xffffu) | (hi << 16), (lo >> 16) | (hi & 0xffff0000u)); }

void nvx_main()
{
    const uint lid = gl_LocalInvocationIndex;
    lane = WaveGetLaneIndex(); col = lane & 15u; hf = lane >> 4; T = gl_WorkGroupID.z * NT + gl_SubgroupID;
    const int H = int(nvx_p32(P_H)), W = int(nvx_p32(P_W)), Ho = int(nvx_p32(P_HO)), Wo = int(nvx_p32(P_WO));
    const int x0 = int(gl_WorkGroupID.x) * 16, y0 = int(gl_WorkGroupID.y * R);
    if (y0 >= H) return;
    const uint cpi = P_CIN, cpo = P_COUT;                         // words of an input and of an output pixel
    const uint rowo = POOL ? uint(W / 2) : uint(Wo);
    const uint wp = nvx_off(nvx_p64(0u)), ibase = nvx_off(nvx_p64(P_IN));
#if DL1
    const uint g = T * 2u + (col >> 3), bat = wp + (BIAS + 128u * g + (col & 7u)) * 2u;
    const uint wbase = wp + (g * (S * 128u) + (col & 7u) * 16u + hf * 8u) * 2u;
#else
    const uint bat = nvx_off(nvx_p64(8u)) + (T * 16u + col) * 2u;
#if OIHW
    const uint wbase = wp + ((T * 16u + col) * 9u * CPR + hf * 4u) * 4u;
#else
    const uint wbase = wp + ((T * 2u + (col >> 3)) * (DENSE ? 9u : S) * 128u + (DENSE ? 0u : hf * 64u) + (col & 7u) * 8u) * 2u;
#endif
#endif

    // the loads: the input tile (outside the image 0), the first WIN weights, the bias
    uint i, r, s, j;
#if KS == 1
    // a pixel's inputs are read once: straight into the A operands
    uint4 A[R * S];
#else
    uint4 I[NI];
    [unroll] for (i = 0u; i < NI; ++i) {
        const uint e = lid + i * NTHR;
#if DENSE
        const uint4 q = e % (ROW / 4u) * 4u + uint4(0u, 1u, 2u, 3u);
        const int gy = y0 - 1 + int(e / (ROW / 4u));
        const int4 gx = x0 - 1 + int4(q / CPR);
        const bool4 in_ = and(and(gx >= 0, gx < W), gy >= 0 && gy < H && e < NIN);
        if (cpi == CPR) {
            const int at = (gy * W + x0 - 1) * int(CPR) + int(q.x), a = clamp(at, 0, W * H * int(CPR) - 4);
            const uint4 v = input(ibase, uint(a));                // (a load across the image's ends moves inside)
            [unroll] for (int k = 0; k < 4; ++k) I[i][k] = v[clamp(at + k - a, 0, 3)];
            I[i] = select(in_, I[i], uint4(0u, 0u, 0u, 0u));
        } else
            [unroll] for (uint k = 0u; k < 4u; ++k)
                I[i][k] = in_[k] && q[k] % CPR < cpi ? nvx_mem.Load(min(ibase + (uint(gy * W + gx[k]) * cpi + q[k] % CPR) * 4u, nvx_ext.memLast)) : 0u;
#else
        const uint c8 = e % (CIN / 8u), p = e / (CIN / 8u);
        const int gx = x0 - 1 + int(p % TW), gy = y0 - 1 + int(p / TW);
        const uint4 v = input(ibase, uint(gy * W + gx) * cpi + c8 * 4u), n = c8 * 4u + uint4(0u, 1u, 2u, 3u);
        I[i] = select(and(gx >= 0 && gy >= 0 && gx < W && gy < H, n < cpi), v, uint4(0u, 0u, 0u, 0u));
#endif
    }
#endif
    uint4 B[S];
    [unroll] for (s = 0u; s < WIN; ++s) B[s] = weight(wbase, s);
    const float bias = f16tof32(uint(nvx_mem.Load<uint16_t>(bat)));
    // a lane's outputs: channels 2 n, 2 n + 1 (n = col / 2) of pixels i0 .. i0 + 3, transposed to 4 channel pairs (uint4) of pixel i0 + k4
    const uint odd = lane & 1u, i0 = hf * 8u + odd * 4u, k4 = (col >> 1) & 3u, hc = col >> 3;
    const uint oat4 = ((uint(y0) * rowo + uint(x0) + i0 + k4) * cpo + T * 8u + hc * 4u) * 4u;
#if RESIDUAL
    const uint rbase = nvx_off(nvx_p64(P_RES)) + oat4;
    const bool residual = nvx_p32(P_RESON) == 1u;
    uint4 Q[R];
    [unroll] for (r = 0u; r < R; ++r)
        Q[r] = (residual && x0 + int(i0 + k4) < Wo && y0 + int(r) < Ho) ? nvx_mem.Load4(rbase + r * rowo * cpo * 4u) : uint4(0u, 0u, 0u, 0u);
#endif
#if KS == 1
    [unroll] for (r = 0u; r < R; ++r) [unroll] for (s = 0u; s < S; ++s)
        A[r * S + s] = input(ibase, uint((y0 + int(r)) * W + x0 + int(col)) * cpi + s * 8u + hf * 4u);
#else
    [unroll] for (i = 0u; i < NI; ++i) {
        const uint e = lid + i * NTHR, d = DENSE ? e * 4u : e / (CIN / 8u) * CPR + e % (CIN / 8u) * 4u;
        if (e < NIN) { smem[d] = I[i].x; smem[d + 1u] = I[i].y; smem[d + 2u] = I[i].z; smem[d + 3u] = I[i].w; }
    }
    GroupMemoryBarrierWithGroupSync();
#endif

    // the products, in fp32
    float4 Lo[R], Hi[R];
    [unroll] for (r = 0u; r < R; ++r) { Lo[r] = bias.xxxx; Hi[r] = bias.xxxx; }
    [unroll] for (s = 0u; s < S; ++s) {
        if (s + WIN < S) B[s + WIN] = weight(wbase, s + WIN);
        const Matrix16 b = operandB(B[s]);
        [unroll] for (r = 0u; r < R; ++r) {
            Matrix16 a, acc;
#if KS == 1
            [unroll] for (j = 0u; j < 4u; ++j) { a.reg[j] = A[r * S + s][j]; a.reg[j + 4u] = 0u; }
#else
            a = matrixSharedLoad(MatrixA16 | 0u, (r + TAP_Y(s)) * ROW + TAP_X(s) * CPR + CHUNK(s) * 8u, CPR);
#endif
            [unroll] for (j = 0u; j < 4u; ++j) { acc.reg[j] = asuint(Lo[r][j]); acc.reg[j + 4u] = asuint(Hi[r][j]); }
            acc = matrixMultiplyAdd(a, b, acc);
            Lo[r] = asfloat(uint4(acc.reg[0], acc.reg[1], acc.reg[2], acc.reg[3]));
            Hi[r] = asfloat(uint4(acc.reg[4], acc.reg[5], acc.reg[6], acc.reg[7]));
        }
    }

    // to fp16, leaky 0.01, clamp to [-6, 6]: eight pixels of channel col, two a word
    const float16_t k001 = uint16BitsToFloat16(nvx_f2h(uintBitsToFloat(0x3C23D70AU))), k6 = uint16BitsToFloat16(nvx_f2h(6.0f));
    uint m[R][4];
    [unroll] for (r = 0u; r < R; ++r) {
        Matrix16 acc;
        [unroll] for (j = 0u; j < 4u; ++j) { acc.reg[j] = asuint(Lo[r][j]); acc.reg[j + 4u] = asuint(Hi[r][j]); }
        const Matrix16 h = matrixConvert(MatrixAcc32, MatrixAcc16, acc);
        [unroll] for (j = 0u; j < 4u; ++j) {
            m[r][j] = h.reg[j];
            if (LEAKY) m[r][j] = packFloat2x16(max(unpackFloat2x16(packFloat2x16(unpackFloat2x16(m[r][j]) * k001)), unpackFloat2x16(m[r][j])));
            if (CLAMP) m[r][j] = packFloat2x16(min(max(unpackFloat2x16(m[r][j]), -k6), k6));
        }
    }
    // the stores: a lane trades half of its pixels for the same pixels of the pair's other channel (lane ^ 1),
    // then 4 lanes transpose 4 pixels x 4 channel pairs via ^2 / ^4 shuffles into one 128-bit Store4 per lane
    const uint out_ = nvx_offw(nvx_p64(P_OUT));
#if POOL
    const float16_t k025 = uint16BitsToFloat16(nvx_f2h(0.25f));
    const uint X = uint(x0) / 2u + hf * 4u + odd * 2u;
    [unroll] for (r = 0u; r < R; r += 2u) {
        uint q[4];
        [unroll] for (j = 0u; j < 4u; ++j) {
            const f16vec2 a = unpackFloat2x16(m[r][j]), b = unpackFloat2x16(m[r + 1u][j]);
            q[j] = packFloat2x16(f16vec2((((a.x + a.y) + b.x) + b.y) * k025, 0.0));
        }
        const uint x = (q[0] & 0xffffu) | (q[1] << 16), y = (q[2] & 0xffffu) | (q[3] << 16);
        const uint other = WaveReadLaneAt(odd != 0u ? x : y, lane ^ 1u);
        const uint2 o = odd != 0u ? pairs(other, y) : pairs(x, other);
        const uint r1 = WaveReadLaneAt((k4 & 1u) != 0u ? o.x : o.y, lane ^ 2u);
        const uint2 a2 = (k4 & 1u) != 0u ? uint2(r1, o.y) : uint2(o.x, r1);
        const uint2 r2 = WaveReadLaneAt(a2, lane ^ 4u);
        const uint Y = (uint(y0) + r) / 2u, Xp = X + (k4 & 1u);
        const uint at = out_ + ((Y * rowo + Xp) * cpo + T * 8u + hc * 4u) * 4u;
        if ((k4 & 2u) == 0u && int(Y) < Ho && int(Xp) < Wo) nvx_mem.Store4(at, uint4(a2.x, a2.y, r2.x, r2.y));
    }
#else
    [unroll] for (r = 0u; r < R; ++r) {
        const uint2 x = uint2(m[r][0], m[r][1]), y = uint2(m[r][2], m[r][3]);
        const uint2 other = WaveReadLaneAt(odd != 0u ? x : y, lane ^ 1u);
        const uint4 o = odd != 0u ? uint4(pairs(other.x, y.x), pairs(other.y, y.y)) : uint4(pairs(x.x, other.x), pairs(x.y, other.y));
        const uint2 r1 = WaveReadLaneAt((k4 & 1u) != 0u ? uint2(o.x, o.z) : uint2(o.y, o.w), lane ^ 2u);
        const uint4 a4 = (k4 & 1u) != 0u ? uint4(r1.x, o.y, r1.y, o.w) : uint4(o.x, r1.x, o.z, r1.y);
        const uint2 r2 = WaveReadLaneAt((k4 & 2u) != 0u ? a4.xy : a4.zw, lane ^ 4u);
        uint4 st = (k4 & 2u) != 0u ? uint4(r2.x, r2.y, a4.z, a4.w) : uint4(a4.x, a4.y, r2.x, r2.y);
#if RESIDUAL
        [unroll] for (j = 0u; j < 4u; ++j) st[j] = packFloat2x16(unpackFloat2x16(st[j]) + unpackFloat2x16(Q[r][j]));
#endif
        if (x0 + int(i0 + k4) < Wo && y0 + int(r) < Ho) nvx_mem.Store4(out_ + oat4 + r * rowo * cpo * 4u, st);
    }
#endif
}
