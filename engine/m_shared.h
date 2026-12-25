// Shared M/L parameter ABI and weight lowering for Vulkan and native D3D12.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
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
// Preset M's int8 stages (compile_m.py --rdna2, "tok8" in rdna2.txt; docs/rdna2-speedups.md), in place of foldRdna2Weights: writes the
// matrices of layer_m_tok8.comp, merge_m_tok8.comp, enc0_m_tok8.comp and dec0_m_tok8.comp from the packaged FP8 codes `b8` into
// what widenM made, and their f16 vectors. The tokens between the stages, the queries, values and attention output, the normalised
// tokens and the MLP's hidden values are int8 with fixed scales (a channel's or a unit's). Every such scale is folded into the rows of
// the matrix that reads the values and into the columns, gains or biases of what writes them. Norm 1 is one factor a token, so an
// encoder's or tube layer's stored tokens are the queries' and values' operand as they are.
// T: the range table (engine/m_tok8_ranges.txt), "key layer" -> a value a channel. Largest magnitudes: in 0 (the input stage's tokens),
// h1 (normalised for the attention), O (attention output), Ot and vt (the same and the values in headBasis' basis), h2 (normalised for the
// MLP), hid (its hidden values), out (a layer's tokens), merge. mean.KEY and rms.KEY: statistics for the rounding.
inline void foldTok8(std::vector<char>& wide, std::vector<char>& vectors, const std::vector<char>& b8,
                     std::array<std::array<uint32_t, 74>, MLayers>& layers, const uint32_t enc0[3], const uint32_t dec0[2],
                     const std::map<std::string, std::vector<double>>& T) {
    constexpr double Start = 12582912.0;
    const auto range = [&](const char* k, unsigned i, size_t n) -> const std::vector<double>& {
        const auto at = T.find(std::string(k) + " " + std::to_string(i));
        if (at == T.end() || at->second.size() != n) throw std::runtime_error(std::string("the range table lacks ") + k + " " + std::to_string(i));
        return at->second;
    };
    const auto put = [&](size_t dword, uint32_t v) { if (4 * dword + 4 > wide.size()) throw std::runtime_error("M weights out of range"); std::memcpy(wide.data() + 4 * dword, &v, 4); };
    const auto putF = [&](size_t dword, double v) { const float f = float(v); uint32_t b; std::memcpy(&b, &f, 4); put(dword, b); };
    const std::vector<char> v0 = vectors;
    const auto getH = [&](size_t byte) { uint16_t h; std::memcpy(&h, v0.data() + byte, 2); return halfValue(h); };
    const auto putH = [&](size_t byte, double v) { const uint16_t h = halfBits(v); std::memcpy(vectors.data() + byte, &h, 2); };
    const auto value = [&](size_t i) {
        const uint8_t c = uint8_t(b8.at(i)); const unsigned mag = c & 0x7f;
        const double v = mag >= 8 ? std::ldexp(1.0 + (mag & 7) / 8.0, int(mag >> 3) - 7) : std::ldexp(double(mag), -9);
        return c & 0x80 ? -v : v;
    };
    // the matrix [K][N] at byte `off` with its rows times row(k), int8 with a scale a column; behind the words N scales (times by(n)) and
    // N constants bias(n) - Start scale. hw: the w1 matrices' layout by waves (widenM), plain: an outer stage's row-major source
    // st: the inputs' mean and rms (in codes): the scale with the least error is taken, and the error's mean goes into the constant (st.mean = 0: does not)
    struct Stats { std::vector<double> mean, rms; };
    const auto bestScale = [&](unsigned K, auto el, const Stats* st) {
        double largest = 0;
        for (unsigned k = 0; k < K; ++k) largest = std::max(largest, std::abs(el(k)));
        const double scale = largest > 0 ? largest / 127.0 : 1.0;
        if (!st || largest <= 0) return scale;
        std::vector<double> v(K); for (unsigned k = 0; k < K; ++k) v[k] = el(k);
        double best = scale, least = 1e300;
        // never below largest / 127: clipping the large weights lowers this error, but it is one-sided and shifts the picture. The first eight put the largest
        // weight's own grid (four significant bits) on whole codes, exact for rows without a scale of their own
        int ex; std::frexp(largest, &ex); const double grid = std::ldexp(1.0, ex - 4), whole = std::floor(127.0 * grid / largest + 1e-9);
        for (unsigned f = 0; f < 40; ++f) {
            const double s = f < 8 ? grid / std::max(whole - f, 1.0) : scale * (1.0 + 0.01 * (f - 8)); double e = 0;
            for (unsigned k = 0; k < K; ++k) {
                const double d = (std::clamp(std::nearbyint(v[k] / s), -127.0, 127.0) * s - v[k]) * st->rms[k]; e += d * d;
            }
            if (e < least) { least = e; best = s; }
        }
        return best;
    };
    const auto meanError = [&](unsigned K, auto el, double scale, const Stats* st) {
        double e = 0;
        if (st && !st->mean.empty()) for (unsigned k = 0; k < K; ++k) e += (std::clamp(std::nearbyint(el(k) / scale), -127.0, 127.0) * scale - el(k)) * st->mean[k];
        return e;
    };
    // statistics of the values at a point, in codes of step(k); empty ones if the file has none
    const auto stats = [&](const char* k, unsigned i, size_t n, auto step, bool mean = true) {
        Stats st; const std::string at = " " + std::to_string(i);
        const auto m = T.find(std::string("mean.") + k + at), q = T.find(std::string("rms.") + k + at);
        if (m == T.end() || q == T.end() || m->second.size() != n || q->second.size() != n) throw std::runtime_error(std::string("the range table lacks the statistics of ") + k + at);
        st.rms.resize(n); if (mean) st.mean.resize(n);
        for (size_t j = 0; j < n; ++j) { const double d = step(unsigned(j)); st.rms[j] = std::sqrt(std::max(q->second[j] * q->second[j] - (mean ? m->second[j] * m->second[j] : 0.0), 1e-12) / (d * d) + 1.0 / 12); if (mean) st.mean[j] = m->second[j] / d; }
        return st;
    };
    const auto pack = [&](size_t off, unsigned K, unsigned N, auto element, auto by, auto bias, unsigned hw = 0, const Stats* st = nullptr) {
        for (unsigned n = 0; n < N; ++n) {
            const auto el = [&](unsigned k) { return element(k, n); };
            const double scale = bestScale(K, el, st), shift = meanError(K, el, scale, st) * by(n);
            for (unsigned k = 0; k < K; k += 4) {
                uint32_t word = 0;
                for (unsigned i = 0; i < 4; ++i) word |= uint32_t(uint8_t(int8_t(std::clamp(std::nearbyint(el(k + i) / scale), -127.0, 127.0)))) << (8 * i);
                const unsigned kw = k / 4;
                put(off / 2 + (hw ? size_t(n / hw) * ((K / 4) * hw) + size_t(kw / 4) * (4 * hw) + size_t(kw % 4) * hw + n % hw : size_t(kw) * N + n), word);
            }
            const float s = float(scale * by(n));
            putF(off / 2 + size_t(K / 4) * N + n, s);
            putF(off / 2 + size_t(K / 4) * N + N + n, bias(n) - shift - Start * double(s));
        }
    };
    const auto blocked = [&](size_t off, unsigned N, unsigned k, unsigned n) { return value(off + 256 * ((k / 16) * (N / 16) + n / 16) + (n % 16) * 16 + k % 16); };
    const auto matrix = [&](size_t off, unsigned K, unsigned N, auto row, auto by, auto bias, unsigned hw = 0, bool plain = false, const Stats* st = nullptr) {
        pack(off, K, N, [&](unsigned k, unsigned n) { return row(k) * (plain ? value(off + size_t(k) * N + n) : blocked(off, N, k, n)); }, by, bias, hw, st);
    };
    const auto one = [](unsigned) { return 1.0; };
    // a head's query and value matrices W [C][32] in another basis of the head, W R with R orthogonal, chosen so that their first 32 rows are lower
    // triangular: 28 of the head's C / 4 x 8 blocks of four inputs and four outputs are zero and are not multiplied. The scores Q Q^T are the
    // same in every basis; the output projection takes R^T. No weight is dropped. Returns R [32][32] (Gram-Schmidt on the first 32 rows).
    const auto headBasis = [&](size_t off) {
        std::vector<double> R(1024, 0.0);          // R[a * 32 + j]: column j is the j-th orthonormal vector
        for (unsigned j = 0; j < 32; ++j) {
            double q[32]; for (unsigned a = 0; a < 32; ++a) q[a] = blocked(off, 32, j, a);
            for (int pass = 0; pass < 3; ++pass) for (unsigned i = 0; i < j; ++i) {
                double d = 0; for (unsigned a = 0; a < 32; ++a) d += q[a] * R[a * 32 + i];
                for (unsigned a = 0; a < 32; ++a) q[a] -= d * R[a * 32 + i];
            }
            double l = 0; for (double x : q) l += x * x;
            if (!(l > 1e-12)) throw std::runtime_error("preset M: a head's first 32 rows are dependent");
            for (unsigned a = 0; a < 32; ++a) R[a * 32 + j] = q[a] / std::sqrt(l);
        }
        return R;
    };
    for (unsigned i = 0; i < MLayers; ++i) {
        const size_t base = layers[i][0], base16 = layers[i][1];
        uint32_t* o = layers[i].data() + 2;
        const unsigned C = MChannels[i], NH = MHeads[i], XM = MMerged[i], XE = MExpanded[i], NA = 32 * NH;
        const auto vec = [&](unsigned slot, unsigned n) { return getH(base16 + 2 * size_t(o[slot] + n)); };
        const auto set = [&](unsigned slot, unsigned n, double v) { putH(base16 + 2 * size_t(o[slot] + n), v); };
        std::vector<double> O = range("Ot", i, NA), V8 = O; double kappa[4] = {1, 1, 1, 1};
        {
            // the attention output is a mean of the values, so its integer sum is scaled by one factor a head if its range is kappa times
            // the values' range in every channel. kappa with the least rounding noise of both (a value's noise is averaged by the softmax)
            const auto& V = range("vt", i, NA); const std::vector<double> O0 = O;
            for (unsigned h = 0; h < NH; ++h) {
                double least = 1e300;
                for (unsigned f = 0; f < 60; ++f) {
                    const double k = 0.10 * std::pow(10.0, f / 59.0); double e = 0;
                    for (unsigned n = 32 * h; n < 32 * h + 32; ++n) { const double v = std::max(V[n], O0[n] / k); e += v * v * (0.2 + k * k); }
                    if (e < least) { least = e; kappa[h] = k; }
                }
                for (unsigned n = 32 * h; n < 32 * h + 32; ++n) { V8[n] = std::max(V[n], O0[n] / kappa[h]); O[n] = kappa[h] * V8[n]; }
            }
        }
        const auto &h2 = range("h2", i, C), &out = range("out", i, C);
        // the first layer too rounds its queries' and values' operand after norm 1, as the decoders do. A quiet token has only a few steps of the channels'
        // ranges, and what is lost there shifts the whole picture of a plain dim scene
        const bool first = i == 0, nf = XE || first;     // first: layer_m_tok8.comp FIRST
        const auto &in = nf ? range("h1", i, C) : i <= 2 ? range("merge", i - 1, C) : range("out", i - 1, C);
        std::vector<double> out2(size_t(NA) * C, 0.0);
        constexpr double Sn = 127.0 / 127.99609375;      // odd channels go through the snorm16 conversion (pack01n)
        double params[12] = {};
        for (unsigned h = 0; h < NH; ++h) {
            const auto row = [&](unsigned k) { return in[k] / 127.0 * vec(0, k); };
            // the normalised input in the units of the stored codes; the encoders' and tube layers' factor 1 / |x| comes after the constants, so no mean there
            const Stats sq = stats("h1", i, C, [&](unsigned k) { return in[k] / 127.0; }, nf);
            double step = 0;
            // the constants of the scores: the queries in steps no input can pass, 1536.5 + q (decoders, rounded down) or q / 128 (the others, before 1 / |x|)
            const auto queries = [&](size_t off, auto element) {
                std::vector<double> sc(32), col(32);
                for (unsigned n = 0; n < 32; ++n) {
                    const auto el = [&](unsigned k) { return element(k, n); };
                    sc[n] = bestScale(C, el, &sq); double l2 = 0, l1 = 0;
                    for (unsigned k = 0; k < C; ++k) { const double w = std::clamp(std::nearbyint(el(k) / sc[n]), -127.0, 127.0) * sc[n]; l2 += w * w * (127.0 / in[k]) * (127.0 / in[k]); l1 += std::abs(w); }
                    col[n] = 1.003 * std::sqrt(l2) + (nf ? 0.51 * l1 : 0.0);
                }
                step = *std::max_element(col.begin(), col.end()) / 126.0;
                pack(off, C, 32, element, [&](unsigned) { return nf ? 1.0 / step : 1.0 / (128.0 * step); }, [&](unsigned) { return nf ? 1536.5 : 0.0; }, 0, &sq);
                constexpr double Cs = 0.0972222164273262 / 5.656854152679443;
                for (unsigned k = 0; k < 256; ++k) put(off / 2 + 8 * C + 128 + k, uint32_t(0x4B400000 + int(std::nearbyint(vec(6 + 4 * h, k) / (step * step)))));
                params[h] = 1.0 / (254.0 * kappa[h]); params[4 + h] = float(step * step * Cs); params[8 + h] = -Start * params[4 + h];
            };
            const auto vby = [&](unsigned n) { return first ? 1.0 : XE && (n & 1) ? Sn / V8[32 * h + n] : 0.5 / V8[32 * h + n]; };
            const auto vbias = [&](unsigned n) { return XE ? (n & 1 ? 0.5 / 127.99609375 : 0.5) : 0.0; };
            // the first layer: the values in their own basis, not rounded to int8
            for (unsigned j = 0; j < (first ? 1u : 2u); ++j) {
                const size_t off = base + o[4 + 4 * h + j];
                const std::vector<double> R = headBasis(off);
                std::vector<double> W(size_t(C) * 32, 0.0);
                for (unsigned k = 0; k < C; ++k) for (unsigned n = 0; n < 32; ++n) {
                    if (k < 32 && k / 4 < n / 4) continue;          // zero by construction
                    double sum = 0; for (unsigned a = 0; a < 32; ++a) sum += blocked(off, 32, k, a) * R[a * 32 + n];
                    W[k * 32 + n] = row(k) * sum;
                }
                const auto element = [&](unsigned k, unsigned n) { return W[k * 32 + n]; };
                if (!j) queries(off, element);
                else pack(off, C, 32, element, vby, vbias, 0, &sq);
                if (j) for (unsigned a = 0; a < 32; ++a) for (unsigned n = 0; n < C; ++n) for (unsigned b = 0; b < 32; ++b)
                    out2[(32 * h + a) * C + n] += R[b * 32 + a] * blocked(base + o[7], C, 32 * h + b, n);
            }
            if (first) matrix(base + o[5 + 4 * h], C, 32, row, vby, vbias, 0, false, &sq);
        }
        const Stats so = stats("Ot", i, NA, [&](unsigned k) { return O[k] / 127.0; });
        if (first) {     // an output scale a token and head: the weights themselves, the bias without the sum's start
            Stats s0 = stats("O", i, NA, [](unsigned) { return 1.0; }); for (double& v : s0.rms) v = std::sqrt(std::max(v * v - 1.0 / 12, 1e-6));
            matrix(base + o[7], NA, C, one, one, [&](unsigned n) { return vec(1, n); }, 0, false, &s0);
            const size_t at = (base + o[7]) / 2 + size_t(NA / 4) * C;
            for (unsigned n = 0; n < C; ++n) {
                const auto el = [&](unsigned k) { return blocked(base + o[7], C, k, n); }; float a; std::memcpy(&a, wide.data() + 4 * (at + n), 4);
                putF(at + C + n, vec(1, n) - meanError(NA, el, bestScale(NA, el, &s0), &s0));
            }
        } else pack(base + o[7], NA, C, [&](unsigned k, unsigned n) { return O[k] / 127.0 * out2[k * C + n]; }, one, [&](unsigned n) { return vec(1, n); }, 0, &so);
        const Stats s2 = stats("h2", i, C, [&](unsigned k) { return h2[k] / 127.0; });
        double b2[128]; for (unsigned n = 0; n < C; ++n) b2[n] = vec(3, n);
        if (!first) {
            // the MLP's hidden values z as int8 with a fixed range a unit and a zero point: z = Lo + (q + 127) step, step = (range - Lo) / 254. The steps
            // are folded into w2's rows, the zero points into the constant with b2. The units are reordered by range (the
            // sum over them does not care), so the large ones share the column scales of the first group.
            constexpr double Lo = -0.1778;           // just below the GELU's least value
            const auto& hid = range("hid", i, 4 * C);
            std::vector<unsigned> perm(4 * C); for (unsigned j = 0; j < 4 * C; ++j) perm[j] = j;
            std::stable_sort(perm.begin(), perm.end(), [&](unsigned a, unsigned b) { return hid[a] > hid[b]; });
            const auto w1 = [&](unsigned j, unsigned k) { return value(base + o[20 + 3 * (j / 32)] + 256 * ((k / 16) * 2 + (j % 32) / 16) + (j % 16) * 16 + k % 16); };
            const auto w2 = [&](unsigned j, unsigned n) { return value(base + o[22 + 3 * (j / 32)] + 256 * (((j % 32) / 16) * (C / 16) + n / 16) + (n % 16) * 16 + j % 16); };
            const auto top = [&](unsigned j) { return std::max(hid[j], 0.2); };
            const unsigned hw = C == 64 ? 8 : 4;
            for (unsigned c = 0; c < C / 8; ++c) {
                const size_t to = (base + o[20 + 3 * c]) / 2;
                for (unsigned n = 0; n < 32; ++n) {
                    const unsigned j = perm[32 * c + n];
                    const auto el = [&](unsigned k) { return 0.5 * h2[k] / 127.0 * vec(2, k) * w1(j, k); };
                    const double scale = bestScale(C, el, &s2), shift = meanError(C, el, scale, &s2);
                    for (unsigned k = 0; k < C; k += 4) {
                        uint32_t word = 0; const unsigned kw = k / 4;
                        for (unsigned m = 0; m < 4; ++m) word |= uint32_t(uint8_t(int8_t(std::clamp(std::nearbyint(el(k + m) / scale), -127.0, 127.0)))) << (8 * m);
                        put(to + size_t(n / hw) * ((C / 4) * hw) + size_t(kw / 4) * (4 * hw) + size_t(kw % 4) * hw + n % hw, word);
                    }
                    const float f = float(scale); putF(to + 8 * C + n, f);
                    putF(to + 8 * C + 32 + n, 0.5 * vec(21 + 3 * (j / 32), j % 32) - shift - Start * double(f));
                }
                // u = z k + c in [0, 1] (geluHalf returns z itself): pairs k (0, 2), k (1, 3), c (0, 2), c (1, 3) of each four units
                for (unsigned n = 0; n < 32; n += 4) for (unsigned m = 0; m < 2; ++m) {
                    const double a = top(perm[32 * c + n + m]) - Lo, b = top(perm[32 * c + n + m + 2]) - Lo;
                    put(to + 8 * C + 64 + n + m, halfBits(1.0 / a) | (uint32_t(halfBits(1.0 / b)) << 16));
                    put(to + 8 * C + 64 + n + 2 + m, halfBits(-Lo / a) | (uint32_t(halfBits(-Lo / b)) << 16));
                }
            }
            const auto &mean = range("mean.hid", i, 4 * C), &rms = range("rms.hid", i, 4 * C);
            Stats sg[2];
            for (unsigned j = 0; j < 4 * C; ++j) {      // of q + 127
                const unsigned u = perm[j]; const double step = (top(u) - Lo) / 254.0;
                sg[j / (2 * C)].mean.push_back((mean[u] - Lo) / step); sg[j / (2 * C)].rms.push_back(std::sqrt(std::max(rms[u] * rms[u] - mean[u] * mean[u], 1e-9) / (step * step) + 1.0 / 12));
            }
            for (unsigned n = 0; n < C; ++n) {
                double constant = vec(3, n); float scales[2];
                for (unsigned j = 0; j < 4 * C; ++j) constant += Lo * w2(j, n);
                for (unsigned g = 0; g < 2; ++g) {
                    const auto el = [&](unsigned j) { const unsigned u = perm[g * 2 * C + j]; return (top(u) - Lo) / 254.0 * w2(u, n); };
                    const double best = bestScale(2 * C, el, &sg[g]); scales[g] = float(best); double sum = 0;
                    constant -= meanError(2 * C, el, best, &sg[g]);
                    for (unsigned j = 0; j < 2 * C; j += 4) {
                        uint32_t word = 0;
                        for (unsigned m = 0; m < 4; ++m) { const double q = std::clamp(std::nearbyint(el(j + m) / best), -127.0, 127.0); sum += q; word |= uint32_t(uint8_t(int8_t(q))) << (8 * m); }
                        put((base + o[22 + 3 * ((g * 2 * C + j) / 32)]) / 2 + ((j % 32) / 4) * C + n, word);
                    }
                    putF((base + o[22 + 3 * (g * C / 16)]) / 2 + 8 * C + n, scales[g]);
                    constant += (127.0 * sum - Start) * double(scales[g]);
                }
                const double k = (n & 1 ? Sn : 0.5) / out[n];        // the output's scales and constants, for pack01n
                putF((base + o[22]) / 2 + 9 * C + n, k); putF((base + o[22]) / 2 + 10 * C + n, (n & 1 ? 0.5 / 127.99609375 : 0.5) + k * constant);
            }
        } else {
        for (unsigned c = 0; c < C / 8; ++c)
            matrix(base + o[20 + 3 * c], C, 32, [&](unsigned k) { return 0.5 * h2[k] / 127.0 * vec(2, k); }, one, [&](unsigned n) { return 0.5 * vec(21 + 3 * c, n); }, C == 64 ? 8 : 4, false, &s2);
        const Stats sh = stats("hid", i, 4 * C, [](unsigned) { return 1.0; });     // a scale a token: the values themselves
        // the w2 matrices as foldRdna2Weights: two groups with joint column scales, b2 behind the first
        const unsigned per = C / 16;
        for (unsigned g = 0; g < 2; ++g) for (unsigned n = 0; n < C; ++n) {
            const auto el = [&](unsigned c, unsigned k) { return value(base + o[22 + 3 * c] + 256 * ((k / 16) * (C / 16) + n / 16) + (n % 16) * 16 + k % 16); };
            Stats sg; sg.mean.assign(sh.mean.begin() + g * 2 * C, sh.mean.begin() + (g + 1) * 2 * C); sg.rms.resize(2 * C);
            for (unsigned k = 0; k < 2 * C; ++k) sg.rms[k] = std::sqrt(std::max(sh.rms[g * 2 * C + k] * sh.rms[g * 2 * C + k] - 1.0 / 12, 1e-6));
            const auto eg = [&](unsigned k) { return el(g * per + k / 32, k % 32); };
            const double scale = bestScale(2 * C, eg, &sg);
            b2[n] -= meanError(2 * C, eg, scale, &sg);
            for (unsigned c = g * per; c < (g + 1) * per; ++c) for (unsigned k = 0; k < 32; k += 4) {
                uint32_t word = 0;
                for (unsigned j = 0; j < 4; ++j) word |= uint32_t(uint8_t(int8_t(std::clamp(std::nearbyint(el(c, k + j) / scale), -127.0, 127.0)))) << (8 * j);
                put((base + o[22 + 3 * c]) / 2 + (k / 4) * C + n, word);
            }
            putF((base + o[22 + 3 * g * per]) / 2 + 8 * C + n, scale);
        }
        for (unsigned n = 0; n < C; ++n) {        // the output's scales and constants with b2, for pack01n
            const double k = (n & 1 ? Sn : 0.5) / out[n];
            putF((base + o[22]) / 2 + 9 * C + n, k); putF((base + o[22]) / 2 + 10 * C + n, (n & 1 ? 0.5 / 127.99609375 : 0.5) + k * b2[n]);
        }
        }
        for (unsigned n = 0; n < C; ++n) {
            if (first) set(3, n, 0.5 / in[n]);
            set(0, n, XE ? 0.5 / in[n] : (i ? in[n] / 127.0 : range("in", 0, C)[n] / 0.007568359375));     // decoders: norm 1's gains; the others: x0's steps
            set(1, n, 0.5 / out[n]);
            set(2, n, 0.5 / h2[n]);
            if (XE) set(3, n, range("out", 9 - i, C)[n] / 127.0);     // the skip connection's steps
        }
        if (XM) {
            const auto& m = range("merge", i, XM);
            const Stats sm = stats("mi", i, 4 * C, [&](unsigned k) { return out[k % C] / 127.0; });
            const auto by = [&](unsigned n) { return (n & 1 ? Sn : 0.5) / m[n]; };
            matrix(base + o[68], 4 * C, XM, [&](unsigned k) { return out[k % C] / 127.0; }, by, [&](unsigned n) { return (n & 1 ? 0.5 / 127.99609375 : 0.5) + by(n) * vec(69, n); }, 0, false, &sm);
        }
        if (XE) {
            const auto& low = range("out", i - 1, XE);
            const Stats se = stats("ei", i, XE, [&](unsigned k) { return low[k] / 127.0; });
            matrix(base + o[68], XE, 4 * C, [&](unsigned k) { return low[k] / 127.0; }, one, [&](unsigned n) { return vec(69, n); }, 0, false, &se);
        }
        for (unsigned h = 0; h < 12; ++h) { const float f = float(params[h]); std::memcpy(&o[h], &f, 4); }        // the shaders have the offsets compiled in
    }
    const auto& last = range("out", MLayers - 1, 64);
    const Stats sl = stats("head", 9, 64, [&](unsigned k) { return last[k] / 127.0; });
    matrix(dec0[0], 64, 80, [&](unsigned k) { return last[k] / 127.0; }, one, [&](unsigned n) { return getH(dec0[1] + 2 * size_t(n)); }, 0, true, &sl);
    const auto& first = range("in", 0, 64);
    {
        // enc0_m_tok8.comp: the input stage's matrix as int8. Per token 16 words of colour values and motion change with a scale a token, then 4 words of recurrent
        // features (snorm8); behind them the scale and constant a column of both sums, in the tokens' ranges. The weights are rounded one after the other,
        // each error passed on to the ones still free (GPTQ), for assumed inputs: the same colour in all pixels and sources plus small differences.
        static const int slot[5][4] = {{0, 1, 4, 29}, {5, 8, 9, 12}, {13, 16, 17, 20}, {21, 24, 25, 28}, {2, 3, 6, 7}};
        static const int colour[5][3] = {{0, 1, 4}, {5, 8, 9}, {12, 13, 16}, {17, 20, 21}, {24, 25, 28}};
        const auto where = [&](unsigned k, int& source, int& channel) {
            for (int i = 0; i < 5; ++i) for (int c = 0; c < 3; ++c) if (colour[i][c] == int(k % 32)) { source = i; channel = c; return true; }
            return false;
        };
        const auto second = [&](unsigned a, unsigned b) {
            double h = a == b ? 1e-4 : 0; int i, c, j, d; const bool pixel = a / 32 == b / 32;
            if (where(a, i, c) && where(b, j, d)) h += .25 + .02 * (c == d) + .002 * pixel + .002 * (i == j) + .004 * (pixel && i == j) + .0005 * (pixel && i == j && c == d);
            const unsigned s = a % 32; if ((s == 2 || s == 3 || s == 6 || s == 7) && s == b % 32) h += .015 + .0025 * (a == b);
            if (s == 29 && a == b) h += .001;
            return h * (a % 32 == 29 ? .5 : 1) * (b % 32 == 29 ? .5 : 1);
        };
        std::vector<uint32_t> w(24 * 64, 0u);
        for (unsigned part = 0; part < 2; ++part) {
            const unsigned r0 = part ? 16 : 0, K = part ? 16 : 64;
            std::vector<unsigned> in(K); for (unsigned j = 0; j < K; ++j) in[j] = (part ? j / 4 : j / 16) * 32 + slot[part ? 4 : j / 4 % 4][j % 4];
            std::vector<double> H(K * K); double trace = 0;
            for (unsigned a = 0; a < K; ++a) for (unsigned b = 0; b < K; ++b) H[a * K + b] = second(in[a], in[b]);
            for (unsigned a = 0; a < K; ++a) trace += H[a * K + a];
            for (unsigned a = 0; a < K; ++a) H[a * K + a] += 1e-4 * trace / K;
            std::vector<unsigned> order(K); for (unsigned j = 0; j < K; ++j) order[j] = j;
            std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) { return H[a * K + a] > H[b * K + b]; });
            // for each step the shares that the free weights take over: H[free, free]^-1 H[free, now]
            std::vector<std::vector<double>> share(K);
            for (unsigned i = 0; i + 1 < K; ++i) {
                const unsigned n = K - i - 1; std::vector<double> A(n * n), x(n);
                for (unsigned a = 0; a < n; ++a) { x[a] = H[order[i + 1 + a] * K + order[i]]; for (unsigned b = 0; b < n; ++b) A[a * n + b] = H[order[i + 1 + a] * K + order[i + 1 + b]]; }
                for (unsigned c = 0; c < n; ++c) {          // Cholesky, in place
                    for (unsigned k = 0; k < c; ++k) for (unsigned r = c; r < n; ++r) A[r * n + c] -= A[r * n + k] * A[c * n + k];
                    const double d = std::sqrt(A[c * n + c]); for (unsigned r = c; r < n; ++r) A[r * n + c] /= d;
                }
                for (unsigned r = 0; r < n; ++r) { for (unsigned k = 0; k < r; ++k) x[r] -= A[r * n + k] * x[k]; x[r] /= A[r * n + r]; }
                for (unsigned r = n; r-- > 0;) { for (unsigned k = r + 1; k < n; ++k) x[r] -= A[k * n + r] * x[k]; x[r] /= A[r * n + r]; }
                share[i] = std::move(x);
            }
            for (unsigned n = 0; n < 64; ++n) {
                std::vector<double> v(K); double largest = 0;
                for (unsigned j = 0; j < K; ++j) { v[j] = value(enc0[0] + in[j] * 64 + n) * (in[j] % 32 == 29 ? 2.0 : 1.0); largest = std::max(largest, std::abs(v[j])); }
                const double scale = largest > 0 ? largest / 127.0 : 1.0;
                for (unsigned i = 0; i < K; ++i) {
                    const unsigned j = order[i]; const double q = std::clamp(std::nearbyint(v[j] / scale), -127.0, 127.0), e = v[j] - q * scale;
                    for (unsigned a = 0; i + 1 + a < K; ++a) v[order[i + 1 + a]] += share[i][a] * e;
                    w[(r0 + j / 4) * 64 + n] |= uint32_t(uint8_t(int8_t(q))) << (8 * (j % 4));
                }
                const double unit = 0.007568359375 / first[n];
                float s = float(scale * unit / (part ? 127.0 : 1.0)); uint32_t bits; std::memcpy(&bits, &s, 4); bits &= ~3u; std::memcpy(&s, &bits, 4);      // 1.5 2^23 times it is exact
                const float c = float((part ? unit * getH(enc0[1] + 2 * size_t(n)) : 0.0) - Start * double(s));
                std::memcpy(&w[(20 + 2 * part) * 64 + n], &s, 4); std::memcpy(&w[(21 + 2 * part) * 64 + n], &c, 4);
            }
        }
        for (size_t j = 0; j < w.size(); ++j) put(enc0[0] / 2 + j, w[j]);
    }
}
} // namespace d4r::m_detail
