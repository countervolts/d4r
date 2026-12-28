// The Swin block of swin_block.h for RDNA3 with fewer vector operations: the same stages, shared memory and operands, byte-
// identical outputs. These layers are bound by the vector operations they issue; about 70% are the matrix products, and
// this file removes most of what the others spend on things that are not arithmetic:
//   - addresses: a lane has one base per stage and every element a constant offset (gfx11 result VGPR i holds row 2 i + half);
//     whatever depends only on the wave is computed in scalar registers;
//   - the scores are computed transposed (S = Q Q^T with the bias transposed: the same products in the same K order), so
//     that a lane holds the keys of one query: the softmax sum needs one exchange between lanes instead of four per pair;
//   - 1 / sqrt(x) and 1 / x are the hardware's f16 instructions: equal to the rounded f32 divisions for all halves > 0;
//   - e4m3 codes are rounded with one fma (see lean_round) and packed with one multiply-add per pair.
// gfx11, f32 accumulators and f16 activations (SWIN_F32ACC, SWIN_NO_Q8) only.
#pragma once
#if D4R_WMMA_LAYOUT != 11 || !defined(SWIN_F32ACC) || !defined(SWIN_NO_Q8) || defined(SWIN_A8)
#error "swin_lean.h: gfx11 fast numerics only"
#endif
#ifndef SWIN_MLP_R
#define SWIN_MLP_R(NW) ((NW) / 2)
#endif
#define LFN __device__ __forceinline__

// hides a value's origin from the compiler: constants added to it later stay in the instructions' offset fields
LFN uint32_t lean_base(uint32_t v) { asm("" : "+v"(v)); return v; }
template <class T> LFN T& lean_lds(void* base, uint32_t at) { return *(T*)((uint8_t*)base + at); }
template <class T> LFN T lean_global(const uint8_t* base, uint32_t at) { return *(const T*)(base + (size_t)at); }
LFN hv2 lean_pair(uint32_t v) { return __builtin_bit_cast(hv2, v); }
LFN uint32_t lean_bits(hv2 v) { return __builtin_bit_cast(uint32_t, v); }
template <int MASK> LFN hv2 lean_xor(hv2 v)
{
    static_assert(MASK == 1 || MASK == 2);
    return lean_pair((uint32_t)__builtin_amdgcn_mov_dpp((int)lean_bits(v), MASK == 1 ? 0xB1 : 0x4E, 0xf, 0xf, false));
}
LFN uint32_t lean_other_half(uint32_t v)
{
    uint32_t r;
    asm("v_permlanex16_b32 %0, %1, %2, %3" : "=&v"(r) : "v"(v), "s"(0x76543210u), "s"(0xfedcba98u));
    return r;
}
// a barrier for shared memory only: __syncthreads() also drops the vector L0 cache (WGP mode), with every weight in it
LFN void lean_sync()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
LFN half_t lean_rsqrt(half_t s) { return __builtin_amdgcn_rsqh(s + (half_t)(1.0f / 8192.0f)); }

// e4m3 rounding of a pair (nearest even, saturating at 448). With e the exponent bits of max(|v|, 2^-6), |v| + 128 e has an
// ulp of e / 8, the e4m3 spacing at v; its low mantissa bits then hold the code's. Equal to the encoder of swin_common.h for
// every f16 input but NaN.
struct lean_code { uint32_t e, t; };
LFN hv2 lean_min(hv2 v, float c)
{
    hv2 r; // asm: the builtins would first canonicalize v
    asm("v_pk_min_f16 %0, %1, %2 op_sel_hi:[1,0]" : "=v"(r) : "v"(v), "s"((uint32_t)__builtin_bit_cast(uint16_t, (half_t)c)));
    return r;
}
LFN hv2 lean_max(hv2 v, float c)
{
    hv2 r;
    asm("v_pk_max_f16 %0, %1, %2 op_sel_hi:[1,0]" : "=v"(r) : "v"(v), "s"((uint32_t)__builtin_bit_cast(uint16_t, (half_t)c)));
    return r;
}
template <bool SATURATE = true> LFN lean_code lean_round(hv2 v)
{
    hv2 m = lean_pair(lean_bits(v) & 0x7fff7fffu);
    if constexpr (SATURATE) m = lean_min(m, 448.0f);
    lean_code c;
    c.e = lean_bits(lean_max(m, 0.015625f)) & 0x7c007c00u;
    c.t = lean_bits(__builtin_elementwise_fma(lean_pair(c.e), (hv2){128.0f16, 128.0f16}, m));
    return c;
}
// the rounded value, with v's sign
LFN hv2 lean_value(lean_code c, hv2 v)
{
    const uint32_t m = lean_bits(__builtin_elementwise_fma(lean_pair(c.e), (hv2){-128.0f16, -128.0f16}, lean_pair(c.t)));
    return lean_pair((m & 0x7fff7fffu) | (lean_bits(v) & 0x80008000u));
}
// four codes in element order. t = (E + 7) 1024 + k for a code 8 (E - 9) + k: the code is t + (t >> 7) - 128 in its low
// byte, which the 16-bit product with 258 has in its high byte.
LFN uint32_t lean_pack(lean_code a, lean_code b, hv2 va, hv2 vb)
{
    const u16x2 k = {258, 258}, o = {0x8000, 0x8000};
    const uint32_t ca = __builtin_bit_cast(uint32_t, (u16x2)(__builtin_bit_cast(u16x2, a.t) * k + o));
    const uint32_t cb = __builtin_bit_cast(uint32_t, (u16x2)(__builtin_bit_cast(u16x2, b.t) * k + o));
    const uint32_t m = __builtin_amdgcn_perm(cb, ca, 0x07050301u), s = __builtin_amdgcn_perm(lean_bits(vb), lean_bits(va), 0x07050301u);
    return (m & 0x7f7f7f7fu) | (s & 0x80808080u);
}

// A chain of matrix products: acc[w][j] += sum over k of A(k, w) B(k, j), in the order of k, for NWIN windows and NJ tiles.
// Weight operands (B, video memory) are requested DB operands ahead of their products, activation operands (A, shared
// memory) DA steps ahead; the fences keep that distance. Left alone, the compiler requests a stage's operands all at once,
// which fills the registers and leaves no choice of register banks, or just before their use.
// start() requests the first weights: called before the barrier that opens the stage, their latency overlaps the wait.
LFN void lean_fence() { __builtin_amdgcn_sched_barrier(0); }
template <int NK, int NWIN, int NJ, int DB_ = 4, int DA_ = 2> struct lean_gemm
{
    static constexpr int N = NK * NJ, DB = DB_ < N ? DB_ : N, DA = DA_ < NK ? DA_ : NK;
    gop qb[DB];
    template <class FB> LFN void start(FB b)
    {
#pragma unroll
        for (int i = 0; i < DB; ++i) qb[i] = b(i / NJ, i % NJ);
    }
    template <class FA, class FB> LFN void run(T16 (&acc)[NWIN][NJ], FA a, FB b)
    {
        gop qa[DA][NWIN];
#pragma unroll
        for (int k = 0; k < DA; ++k)
#pragma unroll
            for (int w = 0; w < NWIN; ++w) qa[k][w] = a(k, w);
#pragma unroll
        for (int k = 0; k < NK; ++k)
#pragma unroll
            for (int j = 0; j < NJ; ++j)
            {
                const int n = k * NJ + j;
                lean_fence();
#pragma unroll
                for (int w = 0; w < NWIN; ++w) acc[w][j].f = wmma8(qa[k % DA][w], qb[n % DB], acc[w][j].f);
                lean_fence();
                if (n + DB < N) qb[n % DB] = b((n + DB) / NJ, (n + DB) % NJ);
                if (j == NJ - 1 && k + DA < NK)
#pragma unroll
                    for (int w = 0; w < NWIN; ++w) qa[k % DA][w] = a(k + DA, w);
            }
        lean_fence();
        // keeps the chains here: the compiler otherwise moves one whose result is first used in a later block there, and all
        // its operands stay in registers until then
#pragma unroll
        for (int w = 0; w < NWIN; ++w)
#pragma unroll
            for (int j = 0; j < NJ; ++j) asm volatile("" : "+v"(acc[w][j].f));
    }
};

template <int C, int NH, int NW, int NPM, bool TUBE, int CIN>
LFN void swin_block_lean(const CommonParams& p, const wslot* w16, const int bx, const int by)
{
    using L = SwinLayout<C, NH, NPM, CIN>;
    constexpr int NPL = L::NPL, NT = L::NT, INNER = L::INNER;
    constexpr int AST = (C > INNER ? C : INNER) + 8;
#ifdef SWIN_DENSE_G
    constexpr int GST = 32;
#else
    constexpr int GST = 40;
#endif
    constexpr int QST = 40, PST = 24;
    constexpr int R = SWIN_MLP_R(NW); // MLP chunks per round
    constexpr int MG = (NT % NW == 0) ? 1 : ((2 * NT) % NW == 0 ? 2 : 4), MT = 4 / MG, NTW = NT * MG / NW;
    constexpr int PAST = CIN + 8;
    constexpr int SCR = NW * 16 * QST * 2 > (CIN ? 16 * PAST * 2 : 0) ? NW * 16 * QST * 2 : 16 * PAST * 2;
    constexpr int USIZE = SCR > R * 64 * GST * 2 ? SCR : R * 64 * GST * 2;
    static_assert(NW == 4 || NW == 8, "waves");

    __shared__ __attribute__((aligned(16))) half_t A[64 * AST];
    __shared__ __attribute__((aligned(16))) uint8_t U[USIZE];
    __shared__ half_t R2[64];

    const int lane = threadIdx.x, wv = __builtin_amdgcn_readfirstlane((int)threadIdx.z);
    const uint32_t l16 = lane & 15, h = lane >> 4;
    const uint8_t* const W = p.w;
    // byte offsets (shared memory: halves): natural channel ginv(16 t + l16) and operand column apos(ginv(16 t + l16)) of
    // tile t are a lane part plus tile(t)
    const uint32_t nat = 2 * (4 * (l16 >> 1) + (l16 & 1)), col = 2 * (8 * ((l16 >> 1) & 3) + 4 * (l16 >> 3) + (l16 & 1));
    auto tile = [](int t) { return 2u * (uint32_t)(32 * (t >> 1) + 2 * (t & 1)); };
    constexpr uint32_t RA = 2 * AST; // bytes per row of A
    // this lane's token for stages with NW / 2 lanes per token
    constexpr int LT = NW / 2, PB = 32 / LT; // lanes per token, bytes of a 32-channel plane per lane
    const uint32_t tid = lane + 32 * wv, tok = tid / LT, part = tid % LT;

    // ---- the block's 64 input tokens (encoders: the input; decoders: the skip input), PB bytes of every plane per lane
    typedef uint32_t in_t __attribute__((ext_vector_type(PB / 4)));
    in_t in[NPL];
    {
        const int X = mirror(8 * bx - p.sx + tok_x(tok), p.tw), Y = mirror(8 * by - p.sy + tok_y(tok), p.th);
        const uint32_t at = ((uint32_t)Y * (uint32_t)p.tw + (uint32_t)X) * 32 + PB * part;
        const uint8_t* const src = CIN ? p.p32 : p.in;
#pragma unroll
        for (int pl = 0; pl < NPL; ++pl)
            in[pl] = lean_global<in_t>(src + (size_t)(pl * p.th) * p.tw * 32, at);
    }
    auto stage_input = [&]() {
        const uint32_t at = lean_base(tok * RA + 2 * PB * part);
#pragma unroll
        for (int pl = 0; pl < NPL; ++pl)
#pragma unroll
            for (int k = 0; k < PB / 4; k += 2)
            {
                const h4 a = decode4(in[pl][k]), b = decode4(in[pl][k + 1]);
                lean_lds<h8>(A, at + 64 * pl + 8 * k) = __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7);
            }
    };
    // ---- stage 0: x0 (f16) into A
    if constexpr (CIN > 0)
    {
        // the 16 half-resolution tokens: 2 NW lanes each, 8 bytes per lane (CIN = 96: the last lanes have none)
        constexpr int LE = 2 * NW;
        static_assert(CIN <= 8 * LE, "expand inputs");
        const int W2 = p.tw / 2, H2 = p.th / 2;
        const uint32_t u = tid % LE;
        if (CIN == 8 * LE || u < CIN / 8)
        {
            const uint32_t r = tid / LE;
            const int MX = mirror((8 * bx - p.sx) / 2 + (int)(r & 3), W2), MY = mirror((8 * by - p.sy) / 2 + (int)(r >> 2), H2);
            const u2v q = lean_global<u2v>(p.in, (((u >> 2) * (uint32_t)H2 + (uint32_t)MY) * (uint32_t)W2 + (uint32_t)MX) * 32 + 8 * (u & 3));
            // operand columns: words 2 (u & 3) and + 1 of the plane
            const uint32_t to = lean_base(2 * (r * PAST + 32 * (u >> 2) + 16 * (u & 1) + 4 * ((u >> 1) & 1)));
            lean_lds<h4>(U, to) = decode4(q[0]);
            lean_lds<h4>(U, to + 16) = decode4(q[1]);
        }
        stage_input();
        constexpr int NTEW = 4 * C / NW / 16;
        T16 e[1][NTEW];
        lean_gemm<CIN / 16, 1, NTEW> expand;
        auto we = [&](int k, int j) { const int t = NTEW * wv + j; return bload(w16, L::pe(t / L::NTE), L::NTE, k >> 1, k & 1, t % L::NTE, l16); };
        expand.start(we);
        lean_sync();
        const uint32_t pa = lean_base(l16 * 2 * PAST);
#pragma unroll
        for (int j = 0; j < NTEW; ++j)
            e[0][j] = t16_splat(lean_global<half_t>(W + 4 * C * CIN + 32 * (NTEW * wv), 2 * l16 + 32 * j));
        expand.run(e, [&](int k, int) { return lda(&lean_lds<half_t>(U, pa + 32 * k)); }, we);
#pragma unroll
        for (int j = 0; j < NTEW; ++j)
        {
            const int t = NTEW * wv + j, q = t / NT; // child q (2x2) of the merged tokens, its tile t % NT
            // row r = 2 i + h of the result is merged token r; its child q is token T0 + 8 ((i >> 1) & 1) + 16 (i & 1) + 32 (i >> 2)
            const uint32_t at = lean_base((2 * h) * RA + nat + (((q & 1) + 4 * (q >> 1)) * RA + tile(t % NT)));
#pragma unroll
            for (int i = 0; i < 8; i += 2)
            {
                const uint32_t o = (8 * ((i >> 1) & 1) + 32 * (i >> 2)) * RA;
                const hv2 v = e[0][j].pair(i / 2) + (hv2){lean_lds<half_t>(A, at + o), lean_lds<half_t>(A, at + o + 16 * RA)};
                lean_lds<half_t>(A, at + o) = v[0];
                lean_lds<half_t>(A, at + o + 16 * RA) = v[1];
            }
        }
    }
    else
        stage_input();
    lean_sync();

    // ---- residual f16(x0 + b_o): the wave owns result tiles ng NTW .. of the windows mg MT ..
    const int ng = wv % (NW / MG), mg = wv / (NW / MG);
    // formed again in every stage, so that they do not hold registers through the attention
    const uint32_t row = h * RA + (uint32_t)(16 * mg * MT) * RA;    // result rows: + 2 i rows
    const uint32_t arow = l16 * RA + (uint32_t)(16 * mg * MT) * RA; // operand rows
    hv2 res[MT][NTW][4];
    {
    const uint32_t v2 = lean_base(2 * l16);
#pragma unroll
    for (int j = 0; j < NTW; ++j)
    {
        const half_t bo = lean_global<half_t>(W + L::BO + 32 * ng * NTW, v2 + 32 * j);
        const uint32_t at = lean_base(row + nat + tile(ng * NTW + j));
#pragma unroll
        for (int mm = 0; mm < MT; ++mm)
#pragma unroll
            for (int k = 0; k < 4; ++k)
                res[mm][j][k] = (hv2){lean_lds<half_t>(A, at + (16 * mm + 4 * k) * RA), lean_lds<half_t>(A, at + (16 * mm + 4 * k + 2) * RA)} + (hv2){bo, bo};
    }
    }
    lean_sync(); // stage 1 overwrites x0 rows with h1

    // ---- stage 1: norm1, four lanes per token
    {
        const uint32_t t = lane & 3;
        const uint32_t at = lean_base(((uint32_t)(64 / NW * wv) + (lane >> 2)) * RA), from = lean_base(at + 8 * t), to = lean_base(at + 16 * t), g4 = lean_base(4 * t);
        hv2 g[NPL][2][2];
#pragma unroll
        for (int pl = 0; pl < NPL; ++pl)
#pragma unroll
            for (int ww = 0; ww < 2; ++ww)
#pragma unroll
                for (int b = 0; b < 2; ++b)
                    g[pl][ww][b] = lean_global<hv2>(W + L::G1, g4 + 64 * pl + 16 * ww + 32 * b);
#pragma unroll
        for (int r = 0; r < 8 / NW; ++r)
        {
            hv2 v[NPL][2][2];
#pragma unroll
            for (int pl = 0; pl < NPL; ++pl)
#pragma unroll
                for (int ww = 0; ww < 2; ++ww)
                {
                    const h4 q = lean_lds<h4>(A, from + 8 * r * RA + 64 * pl + 32 * ww);
                    v[pl][ww][0] = (hv2){q[0], q[1]};
                    v[pl][ww][1] = (hv2){q[2], q[3]};
                }
            wave_sync(); // the lanes of a token read the row before any of them writes h1 over it
            hv2 ws[2];
#pragma unroll
            for (int ww = 0; ww < 2; ++ww)
            {
                hv2 pp[NPL];
#pragma unroll
                for (int pl = 0; pl < NPL; ++pl) pp[pl] = (hv2)(v[pl][ww][0] * v[pl][ww][0]) + (hv2)(v[pl][ww][1] * v[pl][ww][1]);
                if constexpr (NPL == 4) ws[ww] = (pp[0] + pp[1]) + (pp[2] + pp[3]);
                else if constexpr (NPL == 3) ws[ww] = (pp[0] + pp[1]) + pp[2];
                else ws[ww] = pp[0] + pp[1];
            }
            hv2 a = ws[0] + ws[1];
            a = a + lean_xor<1>(a);
            a = a + lean_xor<2>(a);
            const half_t rn = lean_rsqrt(a[0] + a[1]);
            const hv2 rn2 = {rn, rn};
#pragma unroll
            for (int pl = 0; pl < NPL; ++pl)
            {
                hv2 q[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) q[k] = v[pl][k >> 1][k & 1] * (hv2)(rn2 * g[pl][k >> 1][k & 1]);
                lean_lds<u4v_t>(A, to + 8 * r * RA + 64 * pl) = (u4v_t){lean_bits(q[0]), lean_bits(q[1]), lean_bits(q[2]), lean_bits(q[3])};
            }
        }
    }

    // ---- stage 2: Q / V projections and attention (a wave: one head, MW windows)
    {
        constexpr int MW = 4 / (NW / NH);
        const int hd = NW == NH ? wv : wv % NH, m0 = NW == NH ? 0 : MW * (wv / NH);
        lean_gemm<C / 16, MW, 4> project; // tiles: Q, Q, V, V
        auto wqv = [&](int k, int j) { return bload(w16, L::qv(hd, j >> 1), 2, k >> 1, k & 1, j & 1, l16); };
        project.start(wqv);
        lean_sync();
        const uint32_t ar = lean_base(l16 * RA + (uint32_t)(16 * m0) * RA);
        hv2 qp[MW][2][4], vp[MW][2][4];
        {
            T16 acc[MW][4]; // [window][Q tiles, V tiles]
#pragma unroll
            for (int m = 0; m < MW; ++m)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[m][q].f = splat(0.0f);
            project.run(acc, [&](int k, int m) { return lda(&lean_lds<half_t>(A, ar + 16 * m * RA + 32 * k)); }, wqv);
#pragma unroll
            for (int m = 0; m < MW; ++m)
#pragma unroll
                for (int q = 0; q < 2; ++q)
#pragma unroll
                    for (int k = 0; k < 4; ++k) { qp[m][q][k] = acc[m][q].pair(k); vp[m][q][k] = acc[m][2 + q].pair(k); }
        }
        lean_sync(); // every wave is done reading h1; O may overwrite A

        // the score bias, transposed: query l16, keys 2 i + h
        T16 bias;
        {
            const uint32_t at = lean_base(64 * (l16 & 7) + 4 * (l16 >> 3) + 2 * h);
            const uint8_t* const tab = W + L::head(0) + 64 * C + L::HS * hd;
#pragma unroll
            for (int i = 0; i < 8; ++i) bias.set(i, lean_global<half_t>(tab, at + 16 * (i & 3) + 8 * (i >> 2)));
        }
        const uint32_t scr = (uint32_t)(wv * 16 * QST * 2);
        const uint32_t qs = lean_base(scr + h * 2 * QST + 2 * l16), ql = lean_base(scr + l16 * 2 * QST), ps = lean_base(scr + l16 * 2 * PST + 2 * h), pl = lean_base(scr + l16 * 2 * PST);
        const uint32_t oat = lean_base(h * RA + col + (uint32_t)(16 * m0) * RA + 64 * hd);
        const half_t cs = f16(0.0972222164273262f / 5.656854152679443f);
        const half_t p1 = f16(0.92730712890625f), p0 = (half_t)1.375f;
#pragma unroll
        for (int m = 0; m < MW; ++m)
        {
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int i = 0; i < 8; ++i) lean_lds<half_t>(U, qs + 2 * i * 2 * QST + 32 * q) = qp[m][q][i / 2][i & 1];
            wave_sync();
            const gop a0 = lda(&lean_lds<half_t>(U, ql)), a1 = lda(&lean_lds<half_t>(U, ql + 32));
            T16 S = bias;
            k32(S, a0, a0, a1, a1);
            // pair k: keys 4 k + h, 4 k + 2 + h. The exponential is the score polynomial's mantissa moved into the exponent:
            // for a value in [1, 2), as here, bits * 32 + 0x8000 in each half
            hv2 wg[4];
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const hv2 tv = lean_max(lean_min(S.pair(k) * (hv2){cs, cs}, 0.55615234375f), -0.55615234375f);
                const hv2 e1 = __builtin_elementwise_fma(tv, -tv, (hv2){p1, p1});
                const hv2 poly = __builtin_elementwise_fma(tv, e1, (hv2){p0, p0});
                wg[k] = __builtin_bit_cast(hv2, (u16x2)(__builtin_bit_cast(u16x2, poly) * (u16x2){32, 32} + (u16x2){0x8000, 0x8000}));
            }
            // the sum in the order of the keys' bits 3, 1, 2, 0
            const hv2 s8a = wg[0] + wg[2], s8b = wg[1] + wg[3];
            const half_t s2 = (half_t)(s8a[0] + s8a[1]) + (half_t)(s8b[0] + s8b[1]);
            const half_t sum = s2 + __builtin_bit_cast(half_t, (uint16_t)lean_other_half(__builtin_bit_cast(uint16_t, s2)));
            const half_t inv = __builtin_amdgcn_rcph(sum);
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const hv2 pw = wg[k] * (hv2){inv, inv};
                lean_lds<half_t>(U, ps + 8 * k) = pw[0];
                lean_lds<half_t>(U, ps + 8 * k + 4) = pw[1];
            }
            wave_sync();
            const sop pa = lda(&lean_lds<half_t>(U, pl));
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
            {
                // V as B operand: the lane's column over the 16 tokens
                uint32_t vw[8];
                const uint32_t s_lo = h ? 0x01000504u : 0x05040100u, s_hi = h ? 0x03020706u : 0x07060302u;
#pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    const uint32_t own = lean_bits(vp[m][nt][k]), other = lean_other_half(own);
                    vw[2 * k] = __builtin_amdgcn_perm(other, own, s_lo);     // rows 4 k, 4 k + 1
                    vw[2 * k + 1] = __builtin_amdgcn_perm(other, own, s_hi); // rows 4 k + 2, 4 k + 3
                }
                const f8v o = wmma(pa, __builtin_bit_cast(h16, vw), splat(0.0f));
#pragma unroll
                for (int i = 0; i < 8; ++i) lean_lds<half_t>(A, oat + (16 * m + 2 * i) * RA + 4 * nt) = (half_t)o[i];
            }
            wave_sync();
        }
    }

    // ---- stage 3: output projection + residual
    lean_gemm<2 * NH, MT, NTW> output;
    auto wo = [&](int k, int j) { return bload(w16, L::WO, NT, k >> 1, k & 1, ng * NTW + j, l16); };
    output.start(wo);
    lean_sync();
    T16 x[MT][NTW];
#pragma unroll
    for (int mm = 0; mm < MT; ++mm)
#pragma unroll
        for (int j = 0; j < NTW; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) x[mm][j].set_pair(k, res[mm][j][k]);
    const uint32_t oa = lean_base(arow);
    output.run(x, [&](int k, int mm) { return lda(&lean_lds<half_t>(A, oa + 16 * mm * RA + 32 * k)); }, wo);
    lean_sync(); // O is dead

    // ---- norm2: x1 staged in A (columns in tile order), four lanes per token
#pragma unroll
    for (int j = 0; j < NTW; ++j)
    {
        const uint32_t at = lean_base(row + 2 * l16 + 32 * (uint32_t)(ng * NTW + j));
#pragma unroll
        for (int mm = 0; mm < MT; ++mm)
#pragma unroll
            for (int i = 0; i < 8; ++i) lean_lds<half_t>(A, at + (16 * mm + 2 * i) * RA) = x[mm][j].get(i);
    }
    lean_sync();
    if (tid < 64)
    {
        const uint32_t at = lean_base(tid * RA);
        h8 rw[L::NT8];
#pragma unroll
        for (int j = 0; j < L::NT8; ++j) rw[j] = lean_lds<h8>(A, at + 16 * j);
        hv2 L8[4];
#pragma unroll
        for (int c = 0; c < 4; ++c)
        {
            hv2 sq[L::NT8];
#pragma unroll
            for (int j = 0; j < L::NT8; ++j) { const hv2 v = {rw[j][2 * c], rw[j][2 * c + 1]}; sq[j] = v * v; }
            hv2 even, odd;
            if constexpr (L::NT8 == 16)
            {
                even = ((sq[0] + sq[2]) + (sq[4] + sq[6])) + ((sq[8] + sq[10]) + (sq[12] + sq[14]));
                odd = ((sq[1] + sq[3]) + (sq[5] + sq[7])) + ((sq[9] + sq[11]) + (sq[13] + sq[15]));
            }
            else if constexpr (L::NT8 == 12)
            {
                even = ((sq[0] + sq[2]) + (sq[4] + sq[6])) + (sq[8] + sq[10]);
                odd = ((sq[1] + sq[3]) + (sq[5] + sq[7])) + (sq[9] + sq[11]);
            }
            else
            {
                even = (sq[0] + sq[2]) + (sq[4] + sq[6]);
                odd = (sq[1] + sq[3]) + (sq[5] + sq[7]);
            }
            L8[c] = even + odd;
        }
        const hv2 sum = (L8[0] + L8[1]) + (L8[2] + L8[3]);
        lean_lds<half_t>(R2, lean_base(2 * tid)) = lean_rsqrt(sum[0] + sum[1]);
    }
    lean_sync();
    {
        const uint32_t v2 = lean_base(2 * l16), rat = lean_base(2 * h + 32 * (uint32_t)(mg * MT));
        hv2 rn[MT][4];
#pragma unroll
        for (int mm = 0; mm < MT; ++mm)
#pragma unroll
            for (int k = 0; k < 4; ++k) rn[mm][k] = (hv2){lean_lds<half_t>(R2, rat + 32 * mm + 8 * k), lean_lds<half_t>(R2, rat + 32 * mm + 8 * k + 4)};
#pragma unroll
        for (int j = 0; j < NTW; ++j)
        {
            const half_t g2 = lean_global<half_t>(W + L::G2 + 32 * ng * NTW, v2 + 32 * j), b2 = lean_global<half_t>(W + L::B2 + 32 * ng * NTW, v2 + 32 * j);
            const uint32_t at = lean_base(row + col + tile(ng * NTW + j));
#pragma unroll
            for (int mm = 0; mm < MT; ++mm)
#pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    const hv2 v = x[mm][j].pair(k), hq = v * (hv2)(rn[mm][k] * (hv2){g2, g2});
                    lean_lds<half_t>(A, at + (16 * mm + 4 * k) * RA) = hq[0];
                    lean_lds<half_t>(A, at + (16 * mm + 4 * k + 2) * RA) = hq[1];
                    x[mm][j].set_pair(k, v + (hv2){b2, b2});
                }
        }
    }

    // ---- stage 4: MLP, R chunks per round
    {
        constexpr int WPC = NW / R, MPW = 4 / WPC; // waves per chunk, fc1 windows per wave
        const int cw = wv / WPC, mb = MPW * (wv % WPC);
        const uint32_t v2 = lean_base(2 * l16), ma = lean_base(l16 * RA + (uint32_t)(16 * mb) * RA);
        constexpr uint32_t GR = 2 * GST, GC = 64 * GR; // bytes per row, per chunk
        const uint32_t gs = lean_base((h + (uint32_t)(16 * mb)) * GR + (uint32_t)cw * GC);
        const uint32_t grow = l16 * GR + (uint32_t)(16 * mg * MT) * GR;
#ifdef SWIN_DENSE_G
        // dense rows, their four 8-column groups swapped by the row's bits 1 and 2 (ping_lda)
        uint32_t gto[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) gto[b] = lean_base(gs + (col ^ (16 * b)));
        uint32_t gfrom[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) gfrom[b] = lean_base(grow + (16 * (((l16 >> 1) & 3) ^ b)));
#else
        const uint32_t gt = lean_base(gs + col), gl0 = lean_base(grow);
#endif
#ifdef SWIN_UNROLL_MLP
        SWIN_PRAGMA(unroll SWIN_UNROLL_MLP)
#else
#pragma unroll 1
#endif
        for (int r = 0; r < L::NC / R; ++r)
        {
            const int c = R * r + cw, B1 = L::b1(c);
            lean_gemm<C / 16, MPW, 2> fc1;
            auto w1 = [&](int k, int j) { return bload(w16, L::w1(c), 2, k >> 1, k & 1, j, l16); };
            fc1.start(w1);
            lean_sync();
            T16 z[MPW][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
            {
                const half_t b1 = lean_global<half_t>(W + (B1 + 32 * C), v2 + 32 * nt);
#pragma unroll
                for (int mm = 0; mm < MPW; ++mm) z[mm][nt] = t16_splat(b1);
            }
            fc1.run(z, [&](int k, int mm) { return lda(&lean_lds<half_t>(A, ma + 16 * mm * RA + 32 * k)); }, w1);
#pragma unroll
            for (int mm = 0; mm < MPW; ++mm)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                    {
                        const hv2 gl = gelu2(z[mm][nt].pair(k));
#ifdef SWIN_DENSE_G
                        // rows 4 k + h, 4 k + 2 + h: (row >> 1) & 3 = 2 (k & 1), + 1
                        lean_lds<half_t>(U, gto[2 * (k & 1)] + (16 * mm + 4 * k) * GR + 4 * nt) = gl[0];
                        lean_lds<half_t>(U, gto[2 * (k & 1) + 1] + (16 * mm + 4 * k + 2) * GR + 4 * nt) = gl[1];
#else
                        lean_lds<half_t>(U, gt + (16 * mm + 4 * k) * GR + 4 * nt) = gl[0];
                        lean_lds<half_t>(U, gt + (16 * mm + 4 * k + 2) * GR + 4 * nt) = gl[1];
#endif
                    }
            lean_gemm<2 * R, MT, NTW> fc2;
            auto w2 = [&](int k, int j) { return bload(w16, L::w2(R * r + (k >> 1)), NT, 0, k & 1, ng * NTW + j, l16); };
            fc2.start(w2);
            lean_sync();
            fc2.run(x, [&](int k, int mm) {
                const uint32_t o = (k >> 1) * GC + 16 * mm * GR;
#ifdef SWIN_DENSE_G
                const h8 lo = lean_lds<h8>(U, gfrom[2 * (k & 1)] + o), hi = lean_lds<h8>(U, gfrom[2 * (k & 1) + 1] + o);
                return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#else
                return lda(&lean_lds<half_t>(U, gl0 + o + 32 * (k & 1)));
#endif
            }, w2);
        }
    }
    lean_sync();

    // ---- output: x staged as f16 (rows xo_row, channels in operand order: the patch merge reads them), then encoded
    static_assert(xo_row<C>(63) + C <= 64 * AST, "the staged output fits in A");
#pragma unroll
    for (int j = 0; j < NTW; ++j)
    {
        // xo_row(16 (MT mg + mm) + r) = xo_row(16 MT mg) + xo_row(16 mm) + (C + 4) r for r < 16
        const uint32_t at = lean_base(2 * (C + 4) * h + col + tile(ng * NTW + j) + 2 * (uint32_t)xo_row<C>(16 * mg * MT));
#pragma unroll
        for (int mm = 0; mm < MT; ++mm)
#pragma unroll
            for (int i = 0; i < 8; ++i) lean_lds<half_t>(A, at + 2 * (xo_row<C>(16 * mm) + (C + 4) * 2 * i)) = x[mm][j].get(i);
    }
    lean_sync();
    {
        // NW / 2 lanes per token: a whole 32-byte plane each, or with three planes 8 bytes of every plane.
        // Word w of a plane (channels 4 w .. 4 w + 3) is staged at the 8-byte piece 2 (w & 3) + (w >> 2).
        constexpr bool PLANE = NPL == LT;
        constexpr int NS = PLANE ? 1 : NPL, NQ = PLANE ? 8 : 2; // plane steps, words per step
        static_assert(PLANE || PB == 8, "lanes per token");
        const uint32_t from = lean_base(2 * ((C + 4) * tok + 4 * ((tok >> 4) & 1) + 16 * (tok >> 5)) + (PLANE ? 64 * part : 32 * (part & 1) + 8 * (part >> 1)));
        const int X = 8 * bx - p.sx + tok_x(tok), Y = 8 * by - p.sy + tok_y(tok);
        const bool inside = X >= 0 && X < p.tw && Y >= 0 && Y < p.th;
        const uint32_t to = PLANE ? ((part * (uint32_t)p.th + (uint32_t)Y) * (uint32_t)p.tw + (uint32_t)X) * 32 : ((uint32_t)Y * (uint32_t)p.tw + (uint32_t)X) * 32 + PB * part;
        uint32_t code[NS][NQ];
#pragma unroll
        for (int s = 0; s < NS; ++s)
#pragma unroll
            for (int q = 0; q < NQ; ++q)
            {
                const int w = PLANE ? (q >> 1) + 4 * (q & 1) : q; // in the order of the staged pieces
                u2v& at = lean_lds<u2v>(A, from + 64 * s + (PLANE ? 8 : 16) * q);
                const u2v pr = at;
                const uint32_t w0 = pr[0], w1 = pr[1];
                const hv2 v0 = lean_pair(w0), v1 = lean_pair(w1);
                const lean_code c0 = lean_round(v0), c1 = lean_round(v1);
                code[s][w] = lean_pack(c0, c1, v0, v1);
                // the patch merge takes the values the codes stand for
                if constexpr (NPM > 0) at = (u2v){lean_bits(lean_value(c0, v0)), lean_bits(lean_value(c1, v1))};
            }
        if (inside)
        {
#pragma unroll
            for (int s = 0; s < NS; ++s)
            {
                uint8_t* const o = p.out + (size_t)(s * p.th) * p.tw * 32 + (size_t)to;
                if constexpr (PLANE)
                {
                    ((u4v_t*)o)[0] = (u4v_t){code[s][0], code[s][1], code[s][2], code[s][3]};
                    ((u4v_t*)o)[1] = (u4v_t){code[s][4], code[s][5], code[s][6], code[s][7]};
                }
                else
                    *(u2v*)o = (u2v){code[s][0], code[s][1]};
            }
        }
    }
    if constexpr (NPM > 0)
    {
        // ---- patch merge: 2x2 tokens (4 C) -> NPM at half resolution, its tiles split over the waves that divide them
        constexpr int PT = NPM / 16;
        constexpr int PMW = PT % NW == 0 ? NW : (PT % 4 == 0 && NW >= 4 ? 4 : (PT % 3 == 0 && NW >= 3 ? 3 : (PT % 2 == 0 && NW >= 2 ? 2 : 1)));
        constexpr int NTP = PT / PMW;
        lean_gemm<C / 4, 1, NTP> merge;
        auto wm = [&](int k, int j) { const int t = wv * NTP + j; return bload(w16, L::pm(t >> 1), 2, k >> 1, k & 1, t & 1, l16); };
        if (wv < PMW) merge.start(wm);
        lean_sync();
        if (wv < PMW)
        {
            T16 y[1][NTP];
            const uint32_t v2 = lean_base(2 * l16);
#pragma unroll
            for (int j = 0; j < NTP; ++j) y[0][j] = t16_splat(lean_global<half_t>(W + L::PMB + 32 * (wv * NTP), v2 + 32 * j));
            // merged token l16's child 0 is token T0; child q is T0 + (q & 1) + 4 (q >> 1)
            const uint32_t mx = l16 & 3, my = l16 >> 2, T0 = 2 * (mx & 1) + 8 * (my & 1) + 16 * (mx >> 1) + 32 * (my >> 1);
            const uint32_t from = lean_base(2 * ((C + 4) * T0 + 4 * (mx >> 1) + 16 * (my >> 1)));
            merge.run(y, [&](int step, int) {
                const uint32_t o = 2 * ((C + 4) * (((16 * step / C) & 1) + 4 * (16 * step / C >> 1)) + 16 * step % C);
                const h4 v0 = lean_lds<h4>(A, from + o), v1 = lean_lds<h4>(A, from + o + 8), v2 = lean_lds<h4>(A, from + o + 16), v3 = lean_lds<h4>(A, from + o + 24);
                return __builtin_shufflevector(__builtin_shufflevector(v0, v1, 0, 1, 2, 3, 4, 5, 6, 7), __builtin_shufflevector(v2, v3, 0, 1, 2, 3, 4, 5, 6, 7),
                                               0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            }, wm);
            const int W2 = p.tw / 2, H2 = p.th / 2, X0 = (8 * bx - p.sx) / 2, Y0 = (8 * by - p.sy) / 2;
            const bool inside = X0 >= 0 && Y0 >= 0 && X0 + 4 <= W2 && Y0 + 4 <= H2; // scalar: most blocks need no checks
#pragma unroll
            for (int j = 0; j < NTP; ++j)
            {
                hv2 v[4];
                lean_code c[4];
#pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    v[k] = lean_max(lean_min(y[0][j].pair(k), 6.2831855f), -6.2831855f);
                    c[k] = lean_round<false>(v[k]);
                }
                const int t = wv * NTP + j, plane = t >> 1;
                const uint32_t word[2] = {lean_pack(c[0], c[1], v[0], v[1]), lean_pack(c[2], c[3], v[2], v[3])};
                // rows 2 i + h: x = 2 (i & 1) + h, y = i >> 1; natural channel within the plane
                uint8_t* const o = p.p48 + ((ptrdiff_t)(plane * H2 + Y0) * W2 + X0) * 32 + 2 * (t & 1) + (size_t)(32 * h + (nat >> 1));
                const int xh = X0 + (int)h;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const int dx = 2 * (i & 1), dy = i >> 1;
                    if (inside || (xh + dx >= 0 && xh + dx < W2 && Y0 + dy >= 0 && Y0 + dy < H2))
                        o[((ptrdiff_t)dy * W2 + dx) * 32] = (uint8_t)(word[i >> 2] >> (8 * (i & 3)));
                }
            }
        }
    }
}
#undef LFN
