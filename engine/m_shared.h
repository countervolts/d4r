// Shared M/L parameter ABI and weight lowering for Vulkan and native D3D12.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace d4r {
struct MFrameSettings {
    float jitter[2] = {0, 0};     // render-pixel offsets in [-0.5, 0.5], as NGX's reconstruction tiles require
    float motionScale[2] = {1, 1};  // (motion texel + offset) * scale = render pixels
    float motionOffset[2] = {0, 0}; // jittered motion vectors: jitter - previous jitter, in motion texel units
    // Motion vectors at output resolution (one texel per output pixel; motionScale then gives output pixels); needs
    // MModel::hasDisplayMotion
    bool displayMotion = false;
    bool reset = false;
    bool depthInverted = true;
    uint32_t renderWidth = 0, renderHeight = 0; // zero uses the constructor size; otherwise within its capacity
};
} // namespace d4r
namespace d4r::m_detail {
constexpr unsigned MLayers = 10;
constexpr const char* MShader[MLayers] = {"m_enc1", "m_enc2", "m_tube", "m_tube", "m_tube", "m_tube", "m_tube", "m_tube", "m_dec2", "m_dec1"};
constexpr int32_t MShift[MLayers] = {2, 2, 2, 0, 2, 0, 2, 0, 0, 0};
constexpr unsigned MScale[MLayers] = {1, 2, 4, 4, 4, 4, 4, 4, 2, 1};       // token grid divisor
constexpr unsigned MChannels[MLayers] = {64, 96, 128, 128, 128, 128, 128, 128, 96, 64};
constexpr unsigned MHeads[MLayers] = {2, 4, 4, 4, 4, 4, 4, 4, 4, 2};
constexpr unsigned MMerged[MLayers] = {96, 128, 0, 0, 0, 0, 0, 0, 0, 0};    // encoders: channels after the patch merge
constexpr unsigned MExpanded[MLayers] = {0, 0, 0, 0, 0, 0, 0, 0, 128, 96};  // decoders: channels before the patch expand
struct MEnc0Params {
    int32_t size[2], shift[2], tok[2];
    float jitter[2], prevJitter[2], mvScale[2], mvOffs[2], rnd2hi[2], hi2rnd[2], hiSize[2];
    float changeScale, changeGain;
    uint32_t depthFlag, reset, frame;
    float expo, expoPrev;
    float halfInv[2], renderInv[2]; // CUDA texture coordinates use host-rounded reciprocals
    uint32_t displayMv; int32_t mvMax[2]; float mvPix[2]; // display-resolution motion (enc0_m.comp, D4RM0005)
};
struct MDec0Params { int32_t size[2], tokW; uint32_t reset; float rndOffs[2], rnd2hi[2], hiSize[2], histOffs[2], sigma, rho, renderInv[2]; };
struct MPostParams {
    int32_t colOrigin[2], hiSize[2], rndSize[2]; float hi2rnd[2], rndOffs[2], invRnd[2], gain; uint32_t reset; float expo, expoPrev;
    int32_t mvSize[2]; float mvScale[2], mvOffs[2]; // display-resolution motion (post_m.comp, D4RM0005): zero size otherwise
    float sigma, unused;                            // post_m64.comp: the expansion stage's covariance scale
};
struct MDownParams { int32_t srcSize[2], outOrigin[2], colOrigin[2], colSize[2]; float out2rnd[2], rndOffs[2], expo; };
struct MLayerParams { int32_t w, h, sx, sy; uint32_t o[72]; };
// The grid NGX measures the exposure on (cuda_dldn_engine_luma_convert_kernel's launch, presets M and L alike,
// harness captures 2026-10-11): half the output, unless the output is more than twice the render size on that axis
// (Ultra Performance), then half the render size but at least 256 (640x360 -> 1920x1080: 320x256, 854x480 ->
// 2560x1440: 427x256, 1280x720 -> 3840x2160: 640x360).
inline uint32_t exposureGrid(uint32_t render, uint32_t output) { return output / 2 <= render ? output / 2 : std::max(render / 2, 256u); }
static_assert(sizeof(MEnc0Params) == 144 && offsetof(MEnc0Params, expo) == 100 && offsetof(MEnc0Params, halfInv) == 108 &&
              offsetof(MEnc0Params, mvMax) == 128, "enc0_m.comp and exposure_k.comp (words 25, 26)");
static_assert(sizeof(MDec0Params) == 64, "dec0_m.comp");
static_assert(sizeof(MPostParams) == 96 && offsetof(MPostParams, expo) == 56 && offsetof(MPostParams, mvSize) == 64,
              "post_m.comp and exposure_k.comp (words 14, 15)");
static_assert(sizeof(MDownParams) == 52 && offsetof(MDownParams, expo) == 48, "down_m.comp and exposure_k.comp (word 12)");
static_assert(sizeof(MLayerParams) == 304, "layer_m.comp");
// The v_dot2 stages' weights: every FP8 matrix W[K][N] at byte offset o of weights8.bin as binary16 pairs [K/2][N]
// (W[2k][n] low, W[2k + 1][n] high) at dword o / 2, in a buffer twice the size (the matrices do not overlap). The
// layers' matrices are blocked as test_m.pack8 ([K/16][N/16][16 n][16 k]); the input and expansion stages' are plain.
// The attention output projection, MLP and patch merge matrices (v_dot4_i32_i8) are int8 instead: [K/4][N] words of four (W[4k + i][n] in byte i), each column
// scaled by its largest magnitude / 127 (rounded to nearest even), followed by the N column scales as f32
// (test_m.widen does the same).
// qvInt8 (D4RM0006): the heads' q and v matrices are int8 as well (layer_m_dot2.comp gemmHeadI8) and the MLP's w2
// blocks share their column scales in pairs (MLP_PAIR_SCALE); older packages' shaders read q and v as binary16 pairs
// stageInt8 (D4RM0007): the expansion stage's matrix (dec0_m.comp INT8, plain [K/4][N] words) and the decoders'
// expansion matrices (layer_m_dot2.comp EXPAND_INT8) are int8 as well
// Preset L (lEnc0 / lDec0 set; its packages have no older dot2 form): the network as D4RM0007, the input stage's block
// (C 32) with its patch merge (merge_l_dot2.comp) and its embedding (W1 as binary16 pairs, W2 int8), the
// expansion stage's block with its patch expand, all int8 as the network's.
inline std::vector<char> widenM(const std::vector<char>& b8, const std::array<std::array<uint32_t, 74>, MLayers>& layers,
                         const uint32_t enc0[3], const uint32_t dec0[2], bool qvInt8, bool stageInt8,
                         const std::array<uint32_t, 74>* lEnc0 = nullptr, const std::array<uint32_t, 74>* lDec0 = nullptr,
                         bool dot2Layout = false) {
    const bool pairScale = qvInt8;
    uint16_t half[256];
    for (unsigned c = 0; c < 256; ++c) {
        // E4M3 -> binary16: the magnitude bits shifted into binary16's exponent and mantissa are the value times 2^-8;
        // adding 8 to the exponent field undoes that for normal codes, subnormal codes become normal binary16 values
        const unsigned mag = c & 0x7f, sign = (c & 0x80) << 8;
        unsigned bits;
        if (mag >= 8) bits = (mag << 7) + (8u << 10);
        else if (mag == 0) bits = 0;
        else { unsigned e = 1; while (!((mag << e) & 8)) ++e; bits = (((mag << e) & 7) << 7) | ((9 - e) << 10); }  // mag 2^-9
        half[c] = uint16_t(sign | bits);
    }
    std::vector<char> out(b8.size() * 2, 0);
    auto byte = [&](size_t at) { if (at >= b8.size()) throw std::runtime_error("M weights out of range"); return uint8_t(b8[at]); };
    auto put = [&](size_t dword, uint32_t v) { std::memcpy(out.data() + 4 * dword, &v, 4); };
    auto blocked = [&](size_t off, unsigned K, unsigned N) {
        for (unsigned k = 0; k < K; k += 2) for (unsigned n = 0; n < N; ++n) {
            auto at = [&](unsigned kk) { return off + 256 * ((kk / 16) * (N / 16) + n / 16) + (n % 16) * 16 + kk % 16; };
            put(off / 2 + (k / 2) * N + n, half[byte(at(k))] | (uint32_t(half[byte(at(k + 1))]) << 16));
        }
    };
    auto value = [&](uint8_t c) {
        const unsigned mag = c & 0x7f;
        const double v = mag >= 8 ? std::ldexp(1.0 + (mag & 7) / 8.0, int(mag >> 3) - 7) : std::ldexp(double(mag), -9);
        return c & 0x80 ? -v : v;
    };
    // int8 matrices: [K/4][N] words and N column scales at dword off / 2; with off2 the matrix at off2 shares the
    // column scales (the largest magnitude of both). w1Layout (the MLP w1 matrices [C][32] of the network layers):
    // the network layers' waves each own HW = 32/NW hidden columns, so store each wave's 16 (HW 4) or 32 (HW 8)
    // weights of a 4-word k step contiguously: [wave][k/16][4 word rows][HW columns]
    auto int8 = [&](size_t off, unsigned K, unsigned N, size_t off2 = SIZE_MAX, bool plainLayout = false, bool w1Layout = false, double extra = 1.0) {
        auto at = [&](size_t o, unsigned k, unsigned n) {
            return plainLayout ? o + size_t(k) * N + n : o + 256 * ((k / 16) * (N / 16) + n / 16) + (n % 16) * 16 + k % 16;
        };
        const unsigned HW = K == 64 ? 8u : 4u;
        auto dataIndex = [&](unsigned kw, unsigned n) -> size_t {
            if (!w1Layout) return size_t(kw) * N + n;
            return size_t(n / HW) * ((K / 4) * HW) + size_t(kw / 4) * (4 * HW) + size_t(kw % 4) * HW + (n % HW);
        };
        for (unsigned n = 0; n < N; ++n) {
            double largest = 0;
            for (unsigned k = 0; k < K; ++k) largest = std::max(largest, std::abs(value(byte(at(off, k, n)))));
            if (off2 != SIZE_MAX)
                for (unsigned k = 0; k < K; ++k) largest = std::max(largest, std::abs(value(byte(at(off2, k, n)))));
            const double scale = largest > 0 ? largest / 127.0 : 1.0;
            const float f = float(scale * extra);
            uint32_t bits; std::memcpy(&bits, &f, 4);
            for (size_t o : {off, off2}) {
                if (o == SIZE_MAX) continue;
                for (unsigned k = 0; k < K; k += 4) {
                    uint32_t word = 0;
                    for (unsigned i = 0; i < 4; ++i) {
                        const double q = std::clamp(std::nearbyint(value(byte(at(o, k + i, n))) / scale), -127.0, 127.0);
                        word |= uint32_t(uint8_t(int8_t(q))) << (8 * i);
                    }
                    put(o / 2 + dataIndex(k / 4, n), word);
                }
                put(o / 2 + (K / 4) * N + n, bits);
            }
        }
    };
    auto plain = [&](size_t off, unsigned K, unsigned N) {
        for (unsigned k = 0; k < K; k += 2) for (unsigned n = 0; n < N; ++n)
            put(off / 2 + (k / 2) * N + n, half[byte(off + k * N + n)] | (uint32_t(half[byte(off + (k + 1) * N + n)]) << 16));
    };
    auto block = [&](size_t base, const uint32_t* o, unsigned C, unsigned NH, unsigned merged, unsigned expanded, bool repackW1,
                     double qvMul = 1.0, double w1Mul = 1.0) {
        for (unsigned h = 0; h < NH; ++h) {
            if (qvInt8) { int8(base + o[4 + 4 * h], C, 32, SIZE_MAX, false, false, qvMul); int8(base + o[5 + 4 * h], C, 32, SIZE_MAX, false, false, qvMul); }
            else { blocked(base + o[4 + 4 * h], C, 32); blocked(base + o[5 + 4 * h], C, 32); }
            // the heads' output projections are one [NA][C] matrix (consecutive [32][C] blocks)
            if (o[7 + 4 * h] != o[7] + h * 32 * C)
                throw std::runtime_error("M weights: the output projections are not consecutive");
        }
        int8(base + o[7], 32 * NH, C);
        for (unsigned c = 0; c < C / 8; ++c) int8(base + o[20 + 3 * c], C, 32, SIZE_MAX, false, repackW1, w1Mul);
        // D4RM0006 (layer_m_dot2.comp MLP_PAIR_SCALE): a chunk pair's w2 blocks share their column scales
        for (unsigned c = 0; c < C / 8; c += pairScale ? 2 : 1) {
            if (pairScale) int8(base + o[22 + 3 * c], 32, C, base + o[22 + 3 * (c + 1)]);
            else int8(base + o[22 + 3 * c], 32, C);
        }
        if (merged) int8(base + o[68], 4 * C, merged);
        if (expanded && stageInt8) int8(base + o[68], expanded, 4 * C);
        else if (expanded) blocked(base + o[68], expanded, 4 * C);
    };
    // dot2Layout: the RDNA2 v_dot2 stages (layer_m_dot2/layer_l_dot2, with layer_l_dot2's ENC0_FAST and relaxed
    // post_m math) read the per-wave w1 layout and L's fixed activation scales; these dot2 stages are intentionally
    // relaxed and not bit-identical to the cooperative-matrix/wide stages. The RDNA 3 D3D12 stages
    // (runtime_m_rdna3.inc) keep the upstream sequential layout/scales through the default argument.
    for (unsigned i = 0; i < MLayers; ++i)
        block(layers[i][0], layers[i].data() + 2, MChannels[i], MHeads[i], MMerged[i], MExpanded[i], dot2Layout);
    if (lEnc0 && lDec0) {
        const uint32_t* o = lEnc0->data() + 2;
        // fixed normalized-activation scales (layer_l_dot2.comp FIX 2.52/5.06/5.09/7.74, KIND 3/4) folded into the
        // Q/V and MLP W1 column scales: the products token_scale * column_scale become one stored scale
        block((*lEnc0)[0], o, 32, 2, 64, 0, false, dot2Layout ? 2.52 / 127.0 : 1.0, dot2Layout ? 5.09 / 127.0 : 1.0);
        blocked((*lEnc0)[0] + o[60], 32, 32); int8((*lEnc0)[0] + o[62], 32, 32);
        block((*lDec0)[0], lDec0->data() + 2, 32, 2, 0, 64, false, dot2Layout ? 5.06 / 127.0 : 1.0, dot2Layout ? 7.74 / 127.0 : 1.0);
        return out;
    }
    plain(enc0[0], 128, 64);
    if (stageInt8) int8(dec0[0], 64, 80, SIZE_MAX, true); else plain(dec0[0], 64, 80);
    return out;
}
// finite binary16 values and back, rounded to nearest even (MSVC has no _Float16)
inline double halfValue(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e ? std::ldexp(double(1024 + m), e - 25) : std::ldexp(double(m), -24);
    return h & 0x8000 ? -v : v;
}
inline uint16_t halfBits(double v) {
    const uint16_t sign = std::signbit(v) ? 0x8000 : 0;
    v = std::abs(v);
    if (!(v < 65520.0)) throw std::runtime_error("a weight is outside binary16");
    if (v == 0) return sign;
    const int e = std::max(std::ilogb(v), -14);
    const int m = int(std::nearbyint(std::ldexp(v, 10 - e)));   // 1024 .. 2048, less for a subnormal; a carry moves the exponent
    return uint16_t(sign | (((e + 14) << 10) + m));
}
// The RDNA2 build's changes to the v_dot2 stages' weights (compile_m.py --rdna2; docs/rdna2-speedups.md), applied to what
// widenM(..., dot2Layout) made (wide) and to the f16 vectors (vectors); b8 are the FP8 matrices themselves.
//  - ranges (layer_m_rdna2.comp): three fixed int8 ranges a layer, of the normalised tokens before the attention, the
//    attention output and the normalised tokens before the MLP. The token scales they replace are folded into the
//    matrices' column scales, the gains hold g / (2 range), and o[64] of the layer's parameters 1 / (2 output range).
//  - foldedOuter (layer_l_rdna2.comp): the same for L's input and expansion stages, whose ranges were fixed already, and
//    there each head's value and output projections are one matrix, their product, in the value matrix's place.
//  - Both: an integer sum starts at the bits of 1.5 2^23 and is read as f32, which is 1.5 2^23 + sum, so the N constants
//    behind a matrix's N column scales hold bias - 1.5 2^23 scale. The hidden values are kept halved (x / 2). The MLP's
//    chunks form two groups; a group's w2 matrices share their column scales, stored behind the first of them.
inline void foldRdna2Weights(std::vector<char>& wide, std::vector<char>& vectors, const std::vector<char>& b8,
                             std::array<std::array<uint32_t, 74>, MLayers>& layers,
                             const std::array<std::array<double, 3>, MLayers>* ranges,
                             const std::array<uint32_t, 74>* lEnc0, const std::array<uint32_t, 74>* lDec0, bool foldedOuter) {
    constexpr double Start = 12582912.0;      // 1.5 2^23
    constexpr unsigned Groups = 2;
    const auto at32 = [&](size_t dword) { if (4 * dword + 4 > wide.size()) throw std::runtime_error("M weights out of range"); return wide.data() + 4 * dword; };
    const auto put = [&](size_t dword, uint32_t v) { std::memcpy(at32(dword), &v, 4); };
    const auto putF = [&](size_t dword, double v) { const float f = float(v); std::memcpy(at32(dword), &f, 4); };
    const auto getF = [&](size_t dword) { float f; std::memcpy(&f, at32(dword), 4); return double(f); };
    const auto half = [&](size_t byte) { if (byte + 2 > vectors.size()) throw std::runtime_error("M vectors out of range"); return vectors.data() + byte; };
    const auto getH = [&](size_t byte) { uint16_t h; std::memcpy(&h, half(byte), 2); return halfValue(h); };
    const auto scaleH = [&](size_t byte, unsigned n, double by) {
        for (unsigned i = 0; i < n; ++i) { const uint16_t h = halfBits(getH(byte + 2 * i) * by); std::memcpy(half(byte + 2 * i), &h, 2); }
    };
    // element [k][n] of the blocked FP8 matrix [K][N] at byte offset `off` (widenM's `value`)
    const auto fp8 = [&](size_t off, unsigned N, unsigned k, unsigned n) {
        const size_t i = off + 256 * ((k / 16) * (N / 16) + n / 16) + (n % 16) * 16 + k % 16;
        if (i >= b8.size()) throw std::runtime_error("M weights out of range");
        const uint8_t c = uint8_t(b8[i]);
        const unsigned mag = c & 0x7f;
        const double v = mag >= 8 ? std::ldexp(1.0 + (mag & 7) / 8.0, int(mag >> 3) - 7) : std::ldexp(double(mag), -9);
        return c & 0x80 ? -v : v;
    };
    // column n of a [K][N] matrix, `element(k)`, as int8 words at dword `to`
    const auto packColumn = [&](size_t to, unsigned K, unsigned N, unsigned n, double scale, auto element) {
        for (unsigned k = 0; k < K; k += 4) {
            uint32_t word = 0;
            for (unsigned i = 0; i < 4; ++i)
                word |= uint32_t(uint8_t(int8_t(std::clamp(std::nearbyint(element(k + i) / scale), -127.0, 127.0)))) << (8 * i);
            put(to + (k / 4) * N + n, word);
        }
    };
    // the column scales of the int8 matrix [K][N] at byte offset `off` times `by`, and behind them the sums' constants
    const auto foldScales = [&](size_t off, unsigned K, unsigned N, double by, auto bias) {
        const size_t scales = off / 2 + size_t(K / 4) * N;
        for (unsigned n = 0; n < N; ++n) {
            const float s = float(getF(scales + n) * by);
            putF(scales + n, s);
            putF(scales + N + n, bias(n) - Start * double(s));
        }
    };
    const auto noBias = [](unsigned) { return 0.0; };
    // the w2 matrices [32][C] of a block's C / 8 chunks, in Groups groups with joint column scales
    const auto groupW2 = [&](size_t base, const uint32_t* o, unsigned C, unsigned chunks) {
        const unsigned per = chunks / Groups;
        for (unsigned g = 0; g < Groups; ++g) for (unsigned n = 0; n < C; ++n) {
            double largest = 0;
            for (unsigned c = g * per; c < (g + 1) * per; ++c) for (unsigned k = 0; k < 32; ++k)
                largest = std::max(largest, std::abs(fp8(base + o[22 + 3 * c], C, k, n)));
            const double scale = largest > 0 ? largest / 127.0 : 1.0;
            for (unsigned c = g * per; c < (g + 1) * per; ++c)
                packColumn((base + o[22 + 3 * c]) / 2, 32, C, n, scale, [&](unsigned k) { return fp8(base + o[22 + 3 * c], C, k, n); });
            putF((base + o[22 + 3 * g * per]) / 2 + 8 * C + n, scale);
        }
    };
    if (ranges) for (unsigned i = 0; i < MLayers; ++i) {
        const size_t base = layers[i][0], base16 = layers[i][1];
        uint32_t* o = layers[i].data() + 2;
        const unsigned C = MChannels[i];
        const auto [norm1, output, norm2] = (*ranges)[i];
        const auto vector = [&](unsigned slot) { return [&, slot](unsigned n) { return getH(base16 + 2 * size_t(o[slot] + n)); }; };
        for (unsigned h = 0; h < MHeads[i]; ++h) for (unsigned j = 0; j < 2; ++j) foldScales(base + o[4 + 4 * h + j], C, 32, norm1 / 127.0, noBias);
        foldScales(base + o[7], 32 * MHeads[i], C, output / 127.0, vector(1));
        for (unsigned c = 0; c < C / 8; ++c)
            foldScales(base + o[20 + 3 * c], C, 32, 0.5 * norm2 / 127.0, [&](unsigned n) { return 0.5 * vector(21 + 3 * c)(n); });
        groupW2(base, o, C, C / 8);
        for (unsigned n = 0; n < C; ++n) putF((base + o[22]) / 2 + 9 * C + n, vector(3)(n));
        scaleH(base16 + 2 * size_t(o[0]), C, 0.5 / norm1);
        scaleH(base16 + 2 * size_t(o[2]), C, 0.5 / norm2);
        const float inverse = float(0.5 / output);
        std::memcpy(&o[64], &inverse, 4);
    }
    if (foldedOuter) for (const auto* stage : {lEnc0, lDec0}) {
        const size_t base = (*stage)[0], base16 = (*stage)[1];
        const uint32_t* o = stage->data() + 2;
        // the stages' fixed ranges (widenM has folded them into the q, v and w1 column scales)
        const double norm1 = stage == lEnc0 ? 2.52 : 5.06, norm2 = stage == lEnc0 ? 5.09 : 7.74;
        for (unsigned h = 0; h < 2; ++h) {
            const size_t v = base + o[5 + 4 * h], out = base + o[7] + h * 1024;
            std::vector<double> product(1024, 0.0);
            for (unsigned k = 0; k < 32; ++k) for (unsigned j = 0; j < 32; ++j) for (unsigned n = 0; n < 32; ++n)
                product[k * 32 + n] += fp8(v, 32, k, j) * fp8(out, 32, j, n);
            for (unsigned n = 0; n < 32; ++n) {
                double largest = 0;
                for (unsigned k = 0; k < 32; ++k) largest = std::max(largest, std::abs(product[k * 32 + n]));
                const double scale = largest > 0 ? largest / 127.0 : 1.0;
                packColumn(v / 2, 32, 32, n, scale, [&](unsigned k) { return product[k * 32 + n]; });
                putF(v / 2 + 256 + n, scale * (norm1 / 127.0));
            }
            foldScales(base + o[4 + 4 * h], 32, 32, 1.0, noBias);
            foldScales(v, 32, 32, 1.0, noBias);
        }
        for (unsigned c = 0; c < 4; ++c)
            foldScales(base + o[20 + 3 * c], 32, 32, 0.5, [&](unsigned n) { return 0.5 * getH(base16 + 2 * size_t(o[21 + 3 * c] + n)); });
        groupW2(base, o, 32, 4);
        scaleH(base16 + 2 * size_t(o[0]), 32, 0.5 / norm1);
        scaleH(base16 + 2 * size_t(o[2]), 32, 0.5 / norm2);
    }
}
} // namespace d4r::m_detail
