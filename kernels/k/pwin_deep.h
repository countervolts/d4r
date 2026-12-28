// RDNA3 layout of the deep preset K layers (gfx11 only; the arithmetic of the accuracy set, byte-identical results):
// 4 NG waves per window. Wave wv = 4 g + t has the 16 tokens of tile t and group g's share of the channels.
//
// A gfx11 wave32 v_wmma_f32_16x16x16_f16 is two independent half-wave products (pwin_half.h). Here both halves work on
// the same 16 tokens and each makes 8 of a tile's 16 output channels, so a lane holds the piece (token m = lane & 15,
// channels 8 hf .. 8 hf + 7 of a tile, hf = lane >> 4) of a row. A piece needs no permutation before the next product of
// its chain; the pieces meet in shared memory, where the other waves need the row anyway.
//
// Every k16 step is rounded to f16 (the accuracy set's order of roundings): 8 conversions down and 8 up per product. Chains
// run interleaved, W(p), widen the accumulator of p + 1, round the result of p, so that no operation waits for the one
// before it. Few windows run at a time, so latency counts: several waves per SIMD hide the loads, and the code is loops,
// because every processor fetches it anew in every frame.
//
// Group g has heads HG g .. + HG - 1, output tiles KG g .. + KG - 1 and MLP hidden pairs g, g + NG, ...
#pragma once
#ifndef PWIN_TOUCH_N
#define PWIN_TOUCH_N 2
#endif
#include "pwin_half.h"
#ifndef DEEP_DW
#define DEEP_DW 4 // weight operands in flight
#endif
#ifndef DEEP_BW
#define DEEP_BW 2 // operands requested together (a vector load waits until the wave's vector operations are done)
#endif

HFN f8v hup(const u4v& v)
{
    f8v d;
#pragma unroll
    for (int j = 0; j < 4; ++j) { const uint32_t vj = v[j]; const hv2 h = hpair(vj); d[2 * j] = (float)h[0]; d[2 * j + 1] = (float)h[1]; }
    return d;
}
HFN u4v hadd4(const u4v& a, const u4v& b)
{
    u4v r;
#pragma unroll
    for (int j = 0; j < 4; ++j) { const uint32_t aj = a[j], bj = b[j]; r[j] = hbits(hpair(aj) + hpair(bj)); }
    return r;
}
HFN u4v hmul4(const u4v& a, const u4v& b)
{
    u4v r;
#pragma unroll
    for (int j = 0; j < 4; ++j) { const uint32_t aj = a[j], bj = b[j]; r[j] = hbits(hpair(aj) * hpair(bj)); }
    return r;
}
HFN u4v hother4(const u4v& a)
{
    u4v r;
#pragma unroll
    for (int j = 0; j < 4; ++j) r[j] = other_half(a[j]);
    return r;
}

// ---------------------------------------------------------------- layer images
// Per group one stream of 512-byte operands (rows 0-7: K 0-7, K 8-15; rows 8-15 likewise) in the order of use, those of
// the expand and the merge once per token tile; then f32 accumulator-init vectors (16 channels = 64 bytes) and the f16
// vectors g1, g2, b2 and the output projection's bias.
template <class B_, bool DEC_, int NG_> struct DLayer : B_
{
    using L = B_;
    static constexpr bool DEC = DEC_;
    static constexpr int C = L::C, KT = L::KT, H = L::H, NG = NG_, KG = KT / NG, HG = H / NG, MR = L::NMLP / NG;
    static_assert(KG * NG == KT && HG * NG == H && MR * NG == L::NMLP, "groups take equal shares");
    static constexpr int kin() { if constexpr (DEC) return L::KL; else return 0; }
    static constexpr int KIN = kin(), MV = DEC ? 0 : (L::PMT + 4 * NG - 1) / (4 * NG); // merge tiles per wave
    // operands: expand [K][tile]; per head [K][Q, K, V][tile]; output projection [K][tile]; per MLP round fc1 [K][tile] and
    // fc2 [K][tile]; merge [K][tile]
    static constexpr int N_IN = KIN * KG, P_O = HG * KT * 6, P_M = P_O + 2 * H * KG, NCH = 4 * KT, NOP = P_M + NCH * MR, N_X = MV * 4 * KT;
    static constexpr int O_Q = 2048 * N_IN, O_X = O_Q + 512 * NOP, SZ = O_X + 2048 * N_X; // bytes of a group
    static constexpr int VF = NG * SZ, F_X = 2 * L::NMLP;                                 // fc1 biases, then the merge's or expand's
    static constexpr int nfx() { if constexpr (DEC) return L::EXPN; else return L::PMT; }
    static constexpr int NF = F_X + nfx(), VH = VF + 64 * NF, UNITS = (VH + 4 * 2 * C) / 16;
    static constexpr int TAB_UNITS = H * 4 * 2 * 128; // f32 score bias: [head][key tile][keys 0-3, 4-7 of a half][query lane]
};
template <class T> HFN void deep_src(const uint8_t* w0, int g, int n, int part, int t, const uint8_t*& w, int& src)
{
    using L = typename T::L;
    constexpr int KT = T::KT, KG = T::KG;
    w = w0 + L::CB;
    int tile;
    if (part == 0)
    {
        w = w0;
        if constexpr (T::DEC) src = 512 * (n / KG) + 32 * L::CL * (t * KT + g * KG + n % KG);
        return;
    }
    if (part == 2)
    {
        if constexpr (T::DEC) return;
        else tile = L::T_PM + n / T::MV * L::PMT + t + 4 * g + 4 * T::NG * (n % T::MV);
    }
    else if (n < T::P_O) { const int h = g * T::HG + n / (6 * KT); tile = L::T_QKV + ((h * 3 + (n % 6 >> 1)) * KT + n / 6 % KT) * 2 + (n % 6 & 1); }
    else if (n < T::P_M) { n -= T::P_O; tile = L::T_WO + n / KG * KT + g * KG + n % KG; }
    else
    {
        n -= T::P_M;
        const int r = n / T::NCH, i = n % T::NCH;
        if (i < 2 * KT) tile = L::T_W1 + 2 * KT * (r * T::NG + g) + i;
        else { const int j = (i - 2 * KT) / KG; tile = L::T_W2 + 2 * KT * (r * T::NG) + j * KT + g * KG + (i - 2 * KT) % KG; }
    }
    src = L::src_of(tile);
}
template <class T> __device__ void deep_prep(const PwinParams& p, uint8_t* img, uint8_t* tab)
{
    using L = typename T::L;
    const int idx = blockIdx.x * 128 + threadIdx.x, at = 16 * idx;
    if (at < T::VF)
    {
        const int g = at / T::SZ, a = at % T::SZ, part = a < T::O_Q ? 0 : a < T::O_X ? 1 : 2;
        const int b = a - (part == 0 ? 0 : part == 1 ? T::O_Q : T::O_X), S = part == 1 ? 512 : 2048, n = b / S, in = b % S;
        const int t = in >> 9, r = (in >> 8 & 1) * 8 + (in >> 4 & 7), kh = in >> 7 & 1;
        if (part == 2 && t + 4 * g + 4 * T::NG * (n % (T::MV ? T::MV : 1)) >= L::PMT) return;
        const uint8_t* w; int src;
        deep_src<T>(p.w, g, n, part, t, w, src);
        const u8v v = img_tile(w, src, r);
        ((u4v*)img)[idx] = (u4v){v[4 * kh], v[4 * kh + 1], v[4 * kh + 2], v[4 * kh + 3]};
        return;
    }
    if (at < T::VH)
    {
        const int u = (at - T::VF) / 16, g = u >> 2;
        const uint8_t* w = p.w + L::CB; int src;
        if (g < T::F_X) src = L::B1 + 32 * g;
        else
        {
            if constexpr (T::DEC) { w = p.w; src = L::EXPB + 32 * (g - T::F_X); }
            else src = L::PMB + 32 * (g - T::F_X);
        }
        float f[4];
        for (int i = 0; i < 4; ++i) f[i] = (float)wload(w, src + 8 * (u & 3) + 2 * i);
        ((u4v*)img)[idx] = (u4v){__builtin_bit_cast(uint32_t, f[0]), __builtin_bit_cast(uint32_t, f[1]), __builtin_bit_cast(uint32_t, f[2]), __builtin_bit_cast(uint32_t, f[3])};
        return;
    }
    if (idx < T::UNITS)
    {
        const int b = at - T::VH, k = b / (2 * L::C), src = (k == 0 ? L::G1 : k == 1 ? L::G2 : k == 2 ? L::B2 : L::BO) + b % (2 * L::C);
        u4v v;
        for (int j = 0; j < 4; ++j) v[j] = pack2(wload(p.w + L::CB, src + 4 * j), wload(p.w + L::CB, src + 4 * j + 2));
        ((u4v*)img)[idx] = v;
        return;
    }
    const int b = idx - T::UNITS;
    if (b >= T::TAB_UNITS) return;
    const int l = b & 31, q = 16 * (b >> 5 & 3) + (l & 15), kt = b >> 8 & 3, h = b >> 10, qt = q >> 4, r = q & 15;
    u4v v;
    for (int j = 0; j < 4; ++j)
    {
        const int c = 8 * (l >> 4) + 4 * (b >> 7 & 1) + j;
        v[j] = __builtin_bit_cast(uint32_t, (float)wload(p.w + L::CB, L::BIAS + 8192 * h + 512 * (4 * kt + qt) + 64 * (r & 7) + 16 * ((c & 7) >> 1) + 2 * (c & 1) + 4 * (r >> 3) + 8 * (c >> 3)));
    }
    ((u4v*)tab)[b] = v;
}

// ---------------------------------------------------------------- the block
// Shared memory: two areas of 4096 H bytes. First V^T (hvt) and the keys [head][8-key group][16 channels][K half][key];
// after the attention tiles of rows, 2048 bytes per 16 channels of the 64 tokens: [token tile][K half][token].
template <class T> struct DBlock
{
    using L = typename T::L;
    static constexpr bool DEC = T::DEC;
    static constexpr int C = T::C, KT = T::KT, H = T::H, NG = T::NG, KG = T::KG, HG = T::HG, D = DEEP_DW, B = DEEP_BW;
    static constexpr uint32_t A2 = 4096u * H; // the second area
    const PwinParams& p; const uint8_t* img; const uint8_t* tab; uint8_t* s;
    int wv, t, g;
    uint32_t l, hf, m, wa, wt, v16, v32, ma; // lane, half, lane in the half; byte offsets by lane: weight row (wt: of tile t), vector pieces, row of 8
    uint32_t row, piece;                     // this token's row and its piece in a tile of rows
    op_t q[D];
    u4v x0[KG], acc[KG];
    const f8v zero = splat8(0.0f);

    HFN DBlock(const PwinParams& p_, const uint8_t* img_, const uint8_t* tab_, uint8_t* s_) : p(p_), tab(tab_), s(s_)
    {
        wv = __builtin_amdgcn_readfirstlane(threadIdx.z); t = wv & 3; g = wv >> 2; img = img_ + T::SZ * g;
        l = lane_id(); hf = l >> 4; m = l & 15;
        wa = 256 * hf + 16 * (m >> 1); wt = wa + 512u * t; v16 = 16 * hf; v32 = 32 * hf; ma = 16 * (m >> 1); row = 16 * m + 512u * t; piece = row + 256 * hf;
        asm("" : "+v"(wa), "+v"(wt), "+v"(v16), "+v"(v32), "+v"(ma), "+v"(row), "+v"(piece));
    }
    static HFN uint32_t opaque(uint32_t v) { asm("" : "+v"(v)); return v; }
    // operand n of the main stream; of the expand (at 0) or the merge (at O_X)
    HFN void fill(int n, uint32_t c1) { q[n % D] = hload2(img, wa, c1, T::O_Q + 512 * n); }
    HFN void fillw(int at, int n, uint32_t c1) { q[n % D] = hload2(img, wt, c1, at + 2048 * n); }
    // f32 vector g (16 channels, this half's 8), f16 vector k's piece of tile nt; so: scalar byte offset
    HFN f8v vec(int v, uint32_t so) const
    {
        const uint32_t im = T::VF + 64 * v;
        return __builtin_bit_cast(f8v, hop(hload(img, v32, so - T::SZ * g, im), hload(img, v32, so - T::SZ * g, im + 16)));
    }
    HFN u4v h16v(int k, int nt, uint32_t so) const { return hload(img, v16, so - T::SZ * g, T::VH + 2 * C * k + 32 * nt); }
    HFN op_t full(const u4v& v) const // both halves' pieces as one row of 16 channels
    {
        op_t r;
#pragma unroll
        for (int j = 0; j < 4; ++j) { const uint32_t a = v[j], o = other_half(a); r[j] = hf ? o : a; r[j + 4] = hf ? a : o; }
        return r;
    }
    // N products of interleaved chains: a(i), b(i) the operands, c(i) the accumulator, r(i, d) takes the result, f(i) requests
    // what comes D products later. ONE: all products are one chain
    template <int N, bool ONE = false, class FA, class FB, class FC, class FR, class FF> HFN void run(const FA& a, const FB& b, const FC& c, const FR& r, const FF& f)
    {
        f8v e = c(0);
#pragma unroll
        for (int i = 0; i < N; ++i)
        {
            const op_t x = a(i), y = b(i);
            hfence();
            const f8v d = hmma(x, y, e);
            hfence();
            if (ONE) { r(i, d); hfence(); }
            if (i + 1 < N) e = c(i + 1);
            hfence();
            if (!ONE) { r(i, d); hfence(); }
            f(i);
        }
    }
    // the same with weights n0 .. of the main stream as A operands
    template <int N, class FB, class FC, class FR> HFN void runw(int n0, uint32_t c1, const FB& b, const FC& c, const FR& r)
    {
        run<N>([&](int i) { return q[(n0 + i) % D]; }, b, c, r, [&](int i) {
            const int n = n0 + i;
            if (n % B == B - 1)
            {
#pragma unroll
                for (int k = 0; k < B; ++k) fill(n - B + 1 + k + D, c1);
                hfence();
            } });
    }
    HFN op_t tile(uint32_t at, uint32_t im) const { return hlds2(s, at, im, im + 256); } // a tile of rows as the B operand

    // ---- x0 pieces of the wave's tokens: x all tiles, x0 the group's
    HFN void input(u4v (&x)[KT])
    {
        const int X0 = 8 * (int)blockIdx.x - p.sx, Y0 = 8 * (int)blockIdx.y - p.sy;
        const uint32_t own = 2048u * KG * g;
        if constexpr (DEC)
        {
            // patch expand: the 16 low-resolution tokens' sub-token t = (dy, dx)
#pragma unroll
            for (int i = 0; i < D; ++i) fillw(0, i, 0);
            const int W2 = p.W / 2, H2 = p.H / 2, tt = 8 * (2 * (int)(m >> 2) + (t >> 1)) + 2 * (int)(m & 3) + (t & 1);
            const half_t* xl = (const half_t*)p.in + (size_t)(mirror(Y0 / 2 + (int)(m >> 2), H2) * W2 + mirror(X0 / 2 + (int)(m & 3), W2)) * L::CL;
            const half_t* sk = (const half_t*)p.skip + (size_t)(mirror(Y0 + (tt >> 3), p.H) * p.W + mirror(X0 + (tt & 7), p.W)) * C + 8 * hf + 16 * KG * g;
            op_t lo[T::KIN];
#pragma unroll
            for (int ks = 0; ks < T::KIN; ++ks) lo[ks] = gload_row16(xl + 16 * ks);
            u4v k[KG], st[KG];
#pragma unroll
            for (int j = 0; j < KG; ++j) k[j] = *(const u4v*)(sk + 16 * j);
            f8v b[KG];
#pragma unroll
            for (int j = 0; j < KG; ++j) b[j] = vec(T::F_X + j, 64u * (KT * t + KG * g));
            run<T::N_IN>([&](int i) { return q[i % D]; }, [&](int i) { return lo[i / KG]; }, [&](int i) { return i < KG ? b[i] : hup(st[i % KG]); },
                         [&](int i, const f8v& d) { st[i % KG] = hpack(d); }, [&](int i) { if (i + D < T::N_IN) fillw(0, i + D, 0); });
#pragma unroll
            for (int i = 0; i < D; ++i) fill(i, 0);
            const uint32_t to = opaque(512u * (tt >> 4) + 16u * (tt & 15) + 256u * hf + own);
#pragma unroll
            for (int j = 0; j < KG; ++j) *(u4v*)(s + to + 2048u * j) = hadd4(st[j], k[j]);
            hsync();
            const uint32_t po = opaque(piece + own);
#pragma unroll
            for (int nt = 0; nt < KT; ++nt) x[nt] = *(const u4v*)(s + piece + 2048u * nt);
#pragma unroll
            for (int j = 0; j < KG; ++j) x0[j] = *(const u4v*)(s + po + 2048u * j);
            hsync(); // the keys and values take these bytes
        }
        else
        {
#pragma unroll
            for (int i = 0; i < D; ++i) fill(i, 0);
            const int k = 16 * t + (int)m, at = mirror(Y0 + (k >> 3), p.H) * p.W + mirror(X0 + (k & 7), p.W);
            const half_t* xi = (const half_t*)p.in + (size_t)at * C + 8 * hf;
#pragma unroll
            for (int nt = 0; nt < KT; ++nt) x[nt] = *(const u4v*)(xi + 16 * nt);
            const half_t* xo = xi + 16 * KG * g;
#pragma unroll
            for (int j = 0; j < KG; ++j) x0[j] = *(const u4v*)(xo + 16 * j);
        }
    }
    // ---- L2 norm (ptx_reduce's order: a half holds the words of one parity) -> whole rows as operands
    template <int B0, int N, class F> static HFN u4v tree(const F& w)
    {
        if constexpr (N == 1) return w(B0);
        else
        {
            constexpr int P = (N & (N - 1)) == 0 ? N / 2 : 1 << (31 - __builtin_clz(N));
            return hadd4(tree<B0, P>(w), tree<B0 + P, N - P>(w));
        }
    }
    template <int N, class F> static HFN half_t total(const F& w)
    {
        const u4v e = tree<0, N>(w), o = hadd4(e, hother4(e));
        const uint32_t o0 = o[0], o1 = o[1], o2 = o[2], o3 = o[3];
        const hv2 u = (hpair(o0) + hpair(o1)) + (hpair(o2) + hpair(o3));
        return u[0] + u[1];
    }
    HFN void norm(const u4v (&x)[KT], op_t (&R)[KT])
    {
        u4v g1[KT];
#pragma unroll
        for (int nt = 0; nt < KT; ++nt) g1[nt] = h16v(0, nt, 0);
        const u4v r = (u4v)hbits((hv2)half_rsqrt(total<KT>([&](int k) { return hmul4(x[k], x[k]); })));
#pragma unroll
        for (int nt = 0; nt < KT; ++nt) R[nt] = full(hmul4(x[nt], hmul4(r, g1[nt])));
    }
    // ---- queries (kept as pieces), keys and V^T of the group's heads
    HFN void qkv(u4v (&Q)[HG][2])
    {
        op_t R[KT];
        {
            u4v x[KT];
            input(x);
            norm(x, R);
        }
        uint32_t ka = opaque(A2 + 4096u * HG * g + 512u * (2 * t + (m >> 3)) + 16u * (m & 7) + 128u * hf); // key row of this token, K half hf
        uint32_t va = opaque(4096u * HG * g + 1024u * t + 256u * hf + 128u * (m >> 3) + 2u * (m & 7));  // column of this key in V^T
#pragma unroll 1
        for (int hh = 0; hh < HG; ++hh)
        {
            u4v st[6], qn[2];
            runw<6 * KT>(0, 512u * 6 * KT * hh, [&](int i) { return R[i / 6]; }, [&](int i) { return i < 6 ? zero : hup(st[i % 6]); }, [&](int i, const f8v& d) {
                const u4v v = hpack(d);
                const int c = i % 6;
                if (i < 6 * (KT - 1)) st[c] = v;
                else if (c < 2) qn[c] = v;
                else if (c < 4) *(u4v*)(s + ka + 256u * (c - 2)) = v;
                else
#pragma unroll
                    for (int k = 0; k < 8; ++k) { const uint32_t w = v[k >> 1]; *(half_t*)(s + va + 512u * (c - 4) + 16u * k) = hpair(w)[k & 1]; } });
#pragma unroll
            for (int i = 0; i + 1 < HG; ++i) Q[i][0] = Q[i + 1][0], Q[i][1] = Q[i + 1][1];
            Q[HG - 1][0] = qn[0]; Q[HG - 1][1] = qn[1];
            ka += 4096; va += 4096;
        }
    }
    // ---- attention -> O pieces
    HFN void attend(uint32_t so, uint32_t ka, uint32_t va, const u4v (&qp)[2], u4v (&O)[2])
    {
        f8v b[4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) b[kt] = __builtin_bit_cast(f8v, hop(hload(tab, 16 * l, so, 4096u * kt), hload(tab, 16 * l, so, 4096u * kt + 2048)));
        const auto keys = [&](int i) { const uint32_t im = 1024u * (i % 4) + 256u * (i / 4); return hlds2(s, ka, im, im + 128); };
        const auto vals = [&](int i) { const uint32_t im = 1024u * (i / 2) + 512u * (i & 1); return hlds2(s, va, im, im + 128); };
        op_t x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = keys(i);
        const op_t Q0 = full(qp[0]), Q1 = full(qp[1]);
        u4v e[4];
        run<8>([&](int i) { return x[i % 4]; }, [&](int i) { return i < 4 ? Q0 : Q1; }, [&](int i) { return i < 4 ? b[i] : hup(e[i % 4]); }, [&](int i, const f8v& d) { e[i % 4] = hpack(d); },
               [&](int i) { if (i == 1 || i == 3) { x[i - 1] = keys(i + 3); x[i] = keys(i + 4); hfence(); } });
        softmax(e);
        op_t P[4];
        const u4v rc = (u4v)hbits((hv2)half_reciprocal(total<4>([&](int k) { return e[k]; })));
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) P[kt] = full(hmul4(e[kt], rc));
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = vals(i);
        run<8>([&](int i) { return x[i % 4]; }, [&](int i) { return P[i / 2]; }, [&](int i) { return i < 2 ? zero : hup(O[i & 1]); }, [&](int i, const f8v& d) { O[i & 1] = hpack(d); },
               [&](int i) { if (i == 1 || i == 3) { x[i - 1] = vals(i + 3); x[i] = vals(i + 4); hfence(); } });
    }
    // softmax_e on 32 scores, one operation of all pairs after the other
    static HFN void softmax(u4v (&e)[4])
    {
        const hv2 a = (hv2)__builtin_bit_cast(half_t, (uint16_t)0x91D5), c = (hv2)__builtin_bit_cast(half_t, (uint16_t)0xC50D);
        uint32_t x[16], y[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = hmin2(e[j >> 2][j & 3], 0x4D69);
        hfence();
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = hmax2(x[j], 0xCD69);
        hfence();
#pragma unroll
        for (int j = 0; j < 16; ++j) y[j] = hbits(hpair(x[j]) * hpair(x[j]));
        hfence();
#pragma unroll
        for (int j = 0; j < 16; ++j) y[j] = hbits(__builtin_elementwise_fma(hpair(y[j]), a, (hv2)(half_t)1.0f));
        hfence();
#pragma unroll
        for (int j = 0; j < 16; ++j) y[j] = hbits(__builtin_elementwise_fma(hpair(x[j]), hpair(y[j]), c));
        hfence();
#pragma unroll
        for (int j = 0; j < 16; j += 4)
            asm("v_exp_f16 %0.l, %4.l\n v_exp_f16 %0.h, %4.h\n v_exp_f16 %1.l, %5.l\n v_exp_f16 %1.h, %5.h\n"
                "v_exp_f16 %2.l, %6.l\n v_exp_f16 %2.h, %6.h\n v_exp_f16 %3.l, %7.l\n v_exp_f16 %3.h, %7.h\n s_waitcnt_depctr 0x0fff"
                : "=&v"(x[j]), "=&v"(x[j + 1]), "=&v"(x[j + 2]), "=v"(x[j + 3]) : "v"(y[j]), "v"(y[j + 1]), "v"(y[j + 2]), "v"(y[j + 3]));
#pragma unroll
        for (int j = 0; j < 16; ++j) e[j >> 2][j & 3] = x[j];
    }
    HFN void attention()
    {
        u4v Q[HG][2], O[HG][2];
        qkv(Q);
        hsync(); // keys and values are there
        uint32_t ka = opaque(A2 + 4096u * HG * g + 512u * hf + ma), va = opaque(4096u * HG * g + 256u * hf + ma);
#pragma unroll 1
        for (int hh = 0; hh < HG; ++hh)
        {
            u4v o[2];
            attend(16384u * (g * HG + hh) + 512u * t, ka, va, Q[0], o);
#pragma unroll
            for (int i = 0; i + 1 < HG; ++i) Q[i][0] = Q[i + 1][0], Q[i][1] = Q[i + 1][1], O[i][0] = O[i + 1][0], O[i][1] = O[i + 1][1];
            O[HG - 1][0] = o[0]; O[HG - 1][1] = o[1];
            ka += 4096; va += 4096;
        }
        hsync(); // every wave has read them
        const uint32_t to = opaque(piece + 4096u * HG * g);
#pragma unroll
        for (int hh = 0; hh < HG; ++hh)
#pragma unroll
            for (int k = 0; k < 2; ++k) *(u4v*)(s + to + 2048u * (2 * hh + k)) = O[hh][k];
#pragma unroll
        for (int j = 0; j < KG; ++j) acc[j] = h16v(3, j, 32u * KG * g);
        hsync();
        // output projection
        constexpr int S = 4 * KG % D == 0 && 2 * KG % D != 0 ? 4 : 2; // tiles per turn: whole rounds of the operand ring
        uint32_t from = opaque(row);
#pragma unroll 1
        for (int it = 0; it < 2 * H / S; ++it)
        {
            op_t x[S];
#pragma unroll
            for (int k = 0; k < S; ++k) x[k] = tile(from, 2048u * k);
            runw<S * KG>(T::P_O, 512u * S * KG * it, [&](int i) { return x[i / KG]; }, [&](int i) { return hup(acc[i % KG]); }, [&](int i, const f8v& d) { acc[i % KG] = hpack(d); });
            from += 2048 * S;
        }
    }
    // ---- residuals and MLP
    HFN void mlp()
    {
        const uint32_t own = 2048u * KG * g;
        {
            const uint32_t to = opaque(A2 + piece + own);
            u4v g2[KG], b2[KG];
#pragma unroll
            for (int j = 0; j < KG; ++j) g2[j] = h16v(1, j, 32u * KG * g), b2[j] = h16v(2, j, 32u * KG * g);
#pragma unroll
            for (int j = 0; j < KG; ++j)
            {
                const u4v x1 = hadd4(acc[j], x0[j]);
                *(u4v*)(s + to + 2048u * j) = hmul4(x1, g2[j]);
                acc[j] = hadd4(x1, b2[j]);
            }
        }
        hsync();
        op_t M[KT];
#pragma unroll
        for (int nt = 0; nt < KT; ++nt) M[nt] = tile(row, A2 + 2048u * nt);
        // hidden rows of a round: [pair][tile], in turn in the first and the second area
        uint32_t to = opaque(piece + 4096u * g), from = opaque(row);
#pragma unroll 1
        for (int rr = 0; rr < T::MR; ++rr)
        {
            const uint32_t c1 = 512u * T::NCH * rr;
            f8v b[2], last[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) b[k] = vec(k, 128u * (NG * rr + g));
            u4v st[2];
            runw<2 * KT>(T::P_M, c1, [&](int i) { return M[i / 2]; }, [&](int i) { return i < 2 ? b[i] : hup(st[i & 1]); },
                         [&](int i, const f8v& d) { if (i / 2 == KT - 1) last[i & 1] = d; else st[i & 1] = hpack(d); });
            op_t e;
            hgelu16(last[0], last[1], e);
#pragma unroll
            for (int k = 0; k < 2; ++k) *(u4v*)(s + to + 2048u * k) = (u4v){e[4 * k], e[4 * k + 1], e[4 * k + 2], e[4 * k + 3]};
            hsync();
            op_t x[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) x[k] = tile(from, 2048u * k);
            runw<2 * KT>(T::P_M + 2 * KT, c1, [&](int i) { return x[i / KG & 1]; }, [&](int i) { return hup(acc[i % KG]); }, [&](int i, const f8v& d) {
                acc[i % KG] = hpack(d);
                const int k = i / KG + 2;
                if (i % KG == KG - 1 && k < 2 * NG) x[k & 1] = tile(from, 2048u * k); });
            to ^= A2; from ^= A2;
        }
    }
    // ---- output
    HFN void output()
    {
        const int X0 = 8 * (int)blockIdx.x - p.sx, Y0 = 8 * (int)blockIdx.y - p.sy, k = 16 * t + (int)m, x = X0 + (k & 7), y = Y0 + (k >> 3);
        const bool in = y >= 0 && y < p.H && x >= 0 && x < p.W;
        uint32_t mask = ~0u;
        if constexpr (C == 128) mask = (ptx_store_source_live(p, blockIdx.x, blockIdx.y, k, 0) ? 0x0000ffffu : 0u) | (ptx_store_source_live(p, blockIdx.x, blockIdx.y, k, 1) ? 0xffff0000u : 0u);
        if (in)
        {
            half_t* o = (half_t*)(DEC ? p.out24 : p.out32) + (size_t)(y * p.W + x) * C + 8 * hf + 16 * KG * g;
#pragma unroll
            for (int j = 0; j < KG; ++j) gstore16(o + 16 * j, C == 128 ? acc[j] & (u4v)mask : acc[j]);
        }
        if constexpr (!DEC) merge(X0, Y0);
    }
    // 2x2 patch merge: 16 merged tokens per wave. Rows: [sub-token][tile][K half][merged token]
    HFN void merge(int X0, int Y0)
    {
#pragma unroll
        for (int i = 0; i < D; ++i) fillw(T::O_X, i, 0);
        hsync();
        const int k = 16 * t + (int)m, ty = k >> 3, tx = k & 7;
        const uint32_t to = opaque(512u * KT * (2 * (ty & 1) + (tx & 1)) + 16u * (4 * (ty >> 1) + (tx >> 1)) + 256u * hf + 512u * KG * g);
#pragma unroll
        for (int j = 0; j < KG; ++j) *(u4v*)(s + to + 512u * j) = acc[j];
        hsync();
        if (wv + 4 * NG * (T::MV - 1) < L::PMT) merge_tiles<T::MV>(X0, Y0);
        else if (T::MV > 1 && wv < L::PMT) merge_tiles<1>(X0, Y0);
    }
    template <int V> HFN void merge_tiles(int X0, int Y0)
    {
        constexpr int MV = T::MV, S = MV % D == 0 ? 1 : 2 * MV % D == 0 ? 2 : 4; // K steps per turn: whole rounds of the operand ring
        static_assert(S * MV % D == 0, "operand ring");
        u4v st[V];
#pragma unroll
        for (int v = 0; v < V; ++v)
        {
            const f8v b = vec(T::F_X + 4 * NG * v, 64u * wv);
            st[v] = hpack(b);
        }
        uint32_t from = opaque(16 * m);
#pragma unroll 1
        for (int it = 0; it < 4 * KT / S; ++it)
        {
            const uint32_t c1 = 2048u * MV * S * it;
            op_t x[S];
#pragma unroll
            for (int i = 0; i < S; ++i) x[i] = tile(from, 512u * i);
            run<S * V, V == 1>([&](int i) { return q[(i / V * MV + i % V) % D]; }, [&](int i) { return x[i / V]; }, [&](int i) { return hup(st[i % V]); }, [&](int i, const f8v& d) { st[i % V] = hpack(d); },
                       [&](int i) { if (i % V == V - 1) {
#pragma unroll
                           for (int v = 0; v < V; ++v) fillw(T::O_X, i / V * MV + v + D, c1); } });
            from += 512 * S;
        }
        const int Ym = Y0 / 2 + (int)(m >> 2), Xm = X0 / 2 + (int)(m & 3);
        const bool in = Ym >= 0 && Ym < p.H / 2 && Xm >= 0 && Xm < p.W / 2;
        half_t* out = (half_t*)p.out24 + (size_t)(Ym * (p.W / 2) + Xm) * L::COUT;
#pragma unroll
        for (int v = 0; v < V; ++v)
        {
            const int vt = 4 * NG * v + wv, w = vt / (L::NPA / 16), u = vt % (L::NPA / 16);
            if (in && L::NPW - 16 * u > 8 * (int)hf) gstore16(out + L::NPW * w + 16 * u + 8 * hf, st[v]);
        }
    }
};

template <class T> __device__ __forceinline__ void deep_layer(const PwinParams& p, const uint8_t* __restrict__ img, const uint8_t* __restrict__ tab)
{
    static_assert(128 * T::C <= 8192 * T::H && 4096 * T::NG <= 4096 * T::H, "shared memory");
    __shared__ __attribute__((aligned(256))) uint8_t s[8192 * T::H];
    DBlock<T> b(p, img, tab, s);
    b.attention();
    b.mlp();
    b.output();
}

#define DEEP_LAYER(NAME, DEC, NG, ...)                                                                                 \
    using NAME##_L = __VA_ARGS__;                                                                                      \
    using NAME##_T = DLayer<NAME##_L, DEC, NG>;                                                                        \
    __device__ __attribute__((aligned(256))) uint8_t g_img[16 * NAME##_T::UNITS];                                      \
    __device__ __attribute__((aligned(256))) uint8_t g_tab[16 * NAME##_T::TAB_UNITS];                                  \
    extern "C" __device__ __attribute__((used)) uint32_t d4r_prep_blocks = (NAME##_T::UNITS + NAME##_T::TAB_UNITS + 127) / 128; \
    extern "C" __device__ __attribute__((used)) uint32_t d4r_block_z = 4 * (NG);                                       \
    extern "C" __device__ __attribute__((used)) uint32_t d4r_prep_key_offset = 64; /* prep reads only p.w */           \
    extern "C" __global__ void __launch_bounds__(128) NAME##_prep(PwinParams p) { deep_prep<NAME##_T>(p, g_img, g_tab); } \
    extern "C" __global__ void __launch_bounds__(128 * (NG)) PWIN_VGPR NAME(PwinParams p)                              \
    {                                                                                                                  \
        PWIN_TOUCH(4 * (NG), 16u * NAME##_T::UNITS)                                                                    \
        PWIN_FLOW_WAIT(p);                                                                                             \
        PWIN_TOUCHED                                                                                                   \
        deep_layer<NAME##_T>(p, g_img, g_tab);                                                                         \
        PWIN_FLOW_SIGNAL(p);                                                                                           \
    }
#define DEEP_ENCODER(NAME, H, C, COUT, NG) DEEP_LAYER(NAME, false, NG, PwinEmbLayout<H, C, COUT, false, 0>)
#define DEEP_DECODER(NAME, H, C, CL, NG) DEEP_LAYER(NAME, true, NG, PwinDecLayout<H, C, CL, false, 0, 0>)
