#include "runtime_m_d3d12.h"
#include "parameter_writer.h"
#include "rtx_rcp.h"
#include "../exposure_grid.h"
#include "../m_sizes.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace d4r::dx {
namespace {
#include "runtime_helpers.h"
constexpr unsigned MLayers = 10;
constexpr const char* MShader[MLayers] = {"m_enc1", "m_enc2", "m_tube", "m_tube", "m_tube", "m_tube", "m_tube", "m_tube", "m_dec2", "m_dec1"};
constexpr int32_t MShift[MLayers] = {2, 2, 2, 0, 2, 0, 2, 0, 0, 0};
constexpr unsigned MScale[MLayers] = {1, 2, 4, 4, 4, 4, 4, 4, 2, 1};
// m_tube_w2 (optional, compile_m.py --d3d12-target vkd3d): the tube with two windows per wave, for dispatches of at
// least this many workgroups; fewer leave too few waves to hide its latency (RX 9070 XT on vkd3d-proton, a block:
// 112 groups (M 854x480) 25 -> 34 us, 144 (960x540) 52 -> 38, 252 (1280x720) 64 -> 52). D4R_ENGINE_M_TUBE_W2_GROUPS
// overrides it.
constexpr uint32_t MTubeW2Groups = 128;
// the stages' parameter blocks (runtime_m.inc)
struct MEnc0Params {
    int32_t size[2], shift[2], tok[2];
    float jitter[2], prevJitter[2], mvScale[2], mvOffs[2], rnd2hi[2], hi2rnd[2], hiSize[2];
    float changeScale, changeGain;
    uint32_t depthFlag, reset, frame;
    float expo, expoPrev;
    float halfInv[2], renderInv[2];
    uint32_t displayMv; int32_t mvMax[2]; float mvPix[2];
    int32_t colOrigin[2], mvOrigin[2], depOrigin[2];    // front_x64.hlsl and front_m64.hlsl only
    float rcpHi[2], rcpSize[2];                         // rtxRcp of hiSize and size: front_x64.hlsl only
};
struct MDec0Params { int32_t size[2], tokW; uint32_t reset; float rndOffs[2], rnd2hi[2], hiSize[2], histOffs[2], sigma, rho, renderInv[2],
    rcpHi[2], rcpSize[2]; };        // (these two: front_x64.hlsl only)
struct MPostParams {
    int32_t colOrigin[2], hiSize[2], rndSize[2]; float hi2rnd[2], rndOffs[2], invRnd[2], gain; uint32_t reset; float expo, expoPrev;
    int32_t mvSize[2]; float mvScale[2], mvOffs[2]; float sigma;
    float rcpHi[2]; int32_t mvOrigin[2]; uint32_t historyUp;            // post_x64.hlsl and post_m64.hlsl only
};
struct MDownParams { int32_t srcSize[2], outOrigin[2], colOrigin[2], colSize[2]; float out2rnd[2], rndOffs[2], expo; float last; };     // (last: down_m64.hlsl and down_x64.hlsl)
struct MLayerParams { int32_t w, h, sx, sy; uint32_t o[72]; };
struct MExposureParams { int32_t origin[2], size[2]; float invCount, scale, key; uint32_t flags, blocks, blocksX; int32_t sampleSize[2];
                         float gameScale = 1, invPre = 1; };
static_assert(sizeof(MEnc0Params) == 184 && sizeof(MDec0Params) == 80 && sizeof(MPostParams) == 112 && sizeof(MDownParams) == 56 &&
              sizeof(MLayerParams) == 304 && sizeof(MExposureParams) == 56, "the stages' parameter blocks");

// The stage sets for a 64-lane wave (compile_m.py FAST_SET, EXACT_SET). They read the weights in the order of Impl::layOut and widen,
// which the names stand for: with another order they need new ones. So neither a runtime nor a package from before gets a set that
// reads the weights otherwise; it takes the 32-lane one, which reads them as the package has them.
constexpr char MFastSet[] = "_w64v2", MExactSet[] = "_x64v2";

const std::vector<Binding> LayerB{R, R, R, R, R, UR, UR};
// the layers that wait for one another themselves (layer_m.hlsl M_CHAIN): tokens as coherent UAVs, and the flags
const std::vector<Binding> ChainB{R, R, R, UR, UR, UR, UR, UR};
const std::vector<Binding> Enc0B{R, T, T, T, TL, TL, TL, UT, UT, UT, R, R, R, UR};
const std::vector<Binding> Dec0B{R, T, TL, UT, UT, UT, UT, R, R, R};
const std::vector<Binding> Dec0LB{R, R, R, R, R, UR, UR, R, UT, UT, UT, UT};
// preset L's input stage in one dispatch (enc0_lx, vkd3d-proton packages): Enc0B's slots, then LayerB's
const std::vector<Binding> Enc0LXB{R, T, T, T, TL, TL, TL, UT, UT, UT, R, R, R, UR, R, R, R, R, R, UR, UR};
// preset M's input stage and its first layer in one (layer_m64.hlsl, layer_x64.hlsl FRONT): the same, and the flags
const std::vector<Binding> FrontB{R, T, T, T, TL, TL, TL, UT, UT, UT, R, R, R, UR, R, R, R, R, R, UR, UR, UR};
// its last layer and its expansion in one (layer_m64.hlsl BACK): ChainB's slots, then the expansion's, and what it makes of each of FP8's
// codes, which head_table_m64.hlsl fills
constexpr UINT HeadValue = 32;
const std::vector<Binding> BackB{R, R, R, UR, UR, UR, UR, UR, R, UT, TL, UT, UT, UT, R, R, {Kind::Struct, false, HeadValue}};
const std::vector<Binding> HeadTableB{US(HeadValue)};
const std::vector<Binding> PostB{R, T, T, T, T, TL, T, T, TL, UT, UT, UT, T};
const std::vector<Binding> Exp0B{US(sizeof(MExposureParams)), T, US(4)};
const std::vector<Binding> Exp1B{US(sizeof(MExposureParams)), US(4), US(8), US(4), US(4), US(4)};
const std::vector<Binding> Exp2B{R, T, UR, US(8), US(4), US(4), US(4)};
const std::vector<Binding> DownB{R, T, UT, T};
// the 64-lane sets' (post_m64.hlsl, post_x64.hlsl, down_m64.hlsl, down_x64.hlsl): the packed picture in a buffer
const std::vector<Binding> Post64B{R, T, T, T, T, TL, T, T, TL, UT, UT, UR, T};
const std::vector<Binding> Down64B{R, T, UT, R};
// the two in turns (rows64.hlsli): the packed picture and the rows' counters as coherent UAVs
const std::vector<Binding> PostTurnB{R, T, T, T, T, TL, T, T, TL, UT, UT, UR, T, UR};
const std::vector<Binding> DownTurnB{R, T, UT, UR, UR};
// the exact 64-lane set's expansion (front_x64.hlsl), which also prepares the reconstruction's render texels, in a buffer
const std::vector<Binding> Dec0XB{R, T, TL, UT, UR, {}, {}, R, R, R, T, R};
const std::vector<Binding> PostXB{R, T, R, {}, {}, TL, T, T, TL, UT, UT, UR, T};
// the three in turns (tail64.hlsli)
const std::vector<Binding> Dec0XTurnB{R, T, TL, UT, UR, UR, {}, R, R, R, T, R};
const std::vector<Binding> PostXTurnB{R, T, UR, {}, {}, TL, T, T, TL, UT, UT, UR, T, UR};
struct MTail { uint32_t blocks[3], row, texelRows, packedRows, expanded, rebuilt, filtered; };
constexpr UINT MTailWords = sizeof(MTail) / 4;
constexpr uint32_t MRingRows = 256;     // of either ring, at most
uint32_t powerOf2(uint32_t v) { uint32_t p = 1; while (p < v) p *= 2; return p; }
float halfValue(uint16_t h) {           // (exact; an infinity or NaN, which no weight is, becomes a number)
    const float v = h & 0x7C00 ? std::ldexp(float(1024 + (h & 1023)), int(h >> 10 & 31) - 25) : std::ldexp(float(h & 1023), -24);
    return h & 0x8000 ? -v : v;
}
bool set(const char* name) { const char* v = std::getenv(name); return v && *v && std::strcmp(v, "0"); }

} // namespace

// ---------------------------------------------------------------- model
struct MModel::Impl {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12Resource> w8, w16;
    std::vector<char> b8, b16;          // until uploaded
    UINT64 wide = 0;                    // w16: where the 64-lane sets' copy of the vectors begins (widen)
    uint32_t enc0Off[3]{}, dec0Off[2]{};
    UINT64 enc0W = 0, dec0W = 0;        // the rearranged matrices in w8
    std::array<std::array<uint32_t, 74>, MLayers> layers{};
    std::array<Pipeline, MLayers> network;
    std::array<Pipeline, MLayers> chain;    // the same layers without barriers between them, or empty
    Pipeline tubeHalf;                      // the tube's with blocks of four token rows (layer_x64.hlsl BLOCK_H), optional
    bool chained = false;
    // RDNA4's stages for a 64-lane wave in f32, without NVIDIA's binary16 roundings between the products (layer_m64.hlsl,
    // front_m64.hlsl, post_m64.hlsl, down_m64.hlsl; *_w64v2.dxil): on request, [DLSS] Speed = fast (D4R_ENGINE_M_FAST=1),
    // where the package has them and [Kernels] PreferAccuracy is off (../runtime_m.inc). Internal network only: the HIP layers stay out of it.
    // Preset L's set is M's network layers and downsample with its own input stage and expansion (layer_m64.hlsl, layer_x64.hlsl
    // KIND 3 and 4) and reconstruction (post_m64.hlsl, post_x64.hlsl PRESET_L).
    bool fast = false;
    // the same waves with NVIDIA's roundings (*_x64v2.dxil: layer_x64.hlsl, front_x64.hlsl, post_x64.hlsl, down_x64.hlsl), otherwise
    bool exact64 = false;
    bool texelBuffer() const { return exact64 && !presetL; }    // the render texels go to the reconstruction in a buffer (front_x64.hlsl), not in images
    bool halfF32 = false;       // its half-resolution history in rgba32f, as L's other stages have it; M's with D4R_ENGINE_M_HALF_F32=1, as the reference frames' (ZLUDA) backing is, to compare with them
    bool lanes64 = false;           // either
    bool older = false;             // neither, because the package's are for weights in another order (MFastSet)
    // the smallest render size: NGX takes much smaller ones than 64, and the exact set gives the same picture for them
    uint32_t leastRender() const { return texelBuffer() ? 1u : 64u; }
    Pipeline tubeW2;
    uint32_t tubeW2Groups = MTubeW2Groups;
    Pipeline enc0, dec0, post, postQ, postC, down, downRgb10, downE5, exp0, exp1, exp2;
    // the 64-lane sets' reconstruction and downsample take turns, without a barrier (rows64.hlsli)
    bool turns = false;
    uint32_t postRow = 16;          // pixels in a row of the reconstruction's groups
    bool pairs = false;             // its groups launch two rows at a time
    uint32_t postRows(uint32_t high) const { const uint32_t n = (high + postRow - 1) / postRow; return pairs ? (n + 1) / 2 * 2 : n; }
    // the input and expansion stages with the token buffers in NGX's plane layout, for an external (HIP) network; L's are
    // its input stage's block and its expansion (layer_m.hlsl PLANES, KIND 3 and 4), after the same feature slots
    Pipeline enc0Planes, dec0Planes;
    // preset L (offsets.bin D4RL0002): its input stage's and expansion stage's blocks, the dither table, its constants
    // (input motion-change scale and gain, covariance sigma and rho, first-gate gain; M's otherwise) and the input
    // stage's block (layer_m.hlsl KIND 3; enc0 is then its feature slots, enc0_m.comp L_FEATURES)
    std::array<uint32_t, 74> lEnc0{}, lDec0{};
    uint32_t dither16 = 0;
    float consts[5] = {9.045065879821777f, 0.22356846928596497f, 8.f, 0.07863261550664902f, 2.7530112f};
    Pipeline enc0L, enc0LX, front, back, headTable;
    ComPtr<ID3D12Resource> heads;       // the table: 256 codes
    bool presetL = false, ldr = false, displayMotion = false, uploaded = false;
    // The 64-lane sets read the vectors (gains, offsets, biases) in f32: such a wave takes two cycles to convert a binary16 value, wherever
    // it uses it. Those of a layer's norms, its first, stay binary16 at the start of its copy where the shader wants them so: the exact
    // set computes with them in binary16, and the fast set's tube has no registers for them in f32.
    void widen() {
        const size_t values = b16.size() / 2;
        wide = (b16.size() + 255) / 256 * 256;
        b16.resize(wide + 4 * values);
        for (size_t i = 0; i < values; ++i) {
            uint16_t h;
            std::memcpy(&h, b16.data() + 2 * i, 2);
            const float v = halfValue(h);
            std::memcpy(b16.data() + wide + 4 * i, &v, 4);
        }
        const auto keepNorms = [&](const std::array<uint32_t, 74>& layer) {
            const size_t at = layer[1], bytes = size_t(layer[2 + 6]) * 2;      // (up to the first head's position bias)
            if (at + bytes > 2 * values) throw std::runtime_error("invalid M model offsets");
            std::memcpy(b16.data() + wide + 2 * at, b16.data() + at, bytes);
        };
        for (unsigned l = 0; l < MLayers; ++l) if (exact64 || MScale[l] == 4) keepNorms(layers[l]);
        if (exact64 && presetL) { keepNorms(lEnc0); keepNorms(lDec0); }
    }
    // Their FP8 matrices: 256-byte tiles in the order of use, four side by side, so that one load brings a lane's words of four (w64.hlsli
    // RW4). Where word w of tile t is from there:
    static size_t woven(size_t t, size_t w) { return t / 4 * 1024 + w * 16 + t % 4 * 4; }
    void layOut(const std::array<uint32_t, 74>& layer, size_t C, size_t heads, size_t merge, size_t expand, bool features = false, bool head = false) {
        // (the tiles as test_m.py pack_layer has them: [k16][n16] a matrix, one after the other)
        const size_t N = C / 16, L = (merge + expand) / 16, HB = 32 * heads * C, MB = 3 * HB, EB = MB + 8 * C * C, FB = EB + 64 * C * L, base = layer[0];
        std::vector<size_t> tiles;
        const auto matrix = [&](size_t at, size_t K, size_t rows, size_t stride) { for (size_t n = 0; n < rows; ++n) for (size_t k = 0; k < K; ++k) tiles.push_back(at + 256 * (k * stride + n)); };
        if (expand) for (size_t part = 0; part < 4; ++part) matrix(EB + 256 * N * part, L, N, 4 * N);
        for (size_t h = 0; h < heads; ++h) { matrix(HB + 64 * C * h, N, 2, 2); matrix(HB + 64 * C * h + 32 * C, N, 2, 2); matrix(32 * C * h, 2, N, N); }
        for (size_t c = 0; c < C / 8; ++c) { matrix(MB + 64 * C * c, N, 2, 2); matrix(MB + 64 * C * c + 32 * C, 2, N, N); }
        if (merge) for (size_t part = 0; part < N; ++part) matrix(EB + 1024 * L * part, 4, L, L);
        if (features) { matrix(FB, 2, 2, 2); matrix(FB + 1024, 2, N, N); }
        if (base + 256 * tiles.size() > b8.size()) throw std::runtime_error("invalid M model offsets");
        std::vector<char> old(b8.begin() + base, b8.begin() + base + 256 * tiles.size());
        // (L's last layer: behind its MLP the head reads only the first two of four channels. The output matrices' first tiles of 16 rows get
        // those of the second ones in place of their own that nothing reads)
        if (head)
            for (size_t c = 0; c < C / 8; ++c) for (size_t k = 0; k < 2; ++k) for (size_t row = 0; row < 16; ++row) {
                char* tile = old.data() + MB + 64 * C * c + 32 * C + 256 * k * N;
                if (row & 2) std::memcpy(tile + 16 * row, tile + 256 + 16 * (row - 2), 16);
            }
        for (size_t t = 0; t < tiles.size(); ++t) for (size_t w = 0; w < 64; ++w) std::memcpy(b8.data() + base + woven(t, w), old.data() + tiles[t] + 4 * w, 4);
        // The position biases, [head][query][key] in f32: the four of a lane, two keys and the two 8 further, side by side as well
        char* bias = b16.data() + vectors(layer[1]) + 4 * 34 * C;
        const std::vector<char> keys(bias, bias + 1024 * heads);
        for (size_t i = 0; i < 256 * heads; ++i) std::memcpy(bias + 4 * i, keys.data() + 4 * (i / 16 * 16 + i % 16 / 4 * 2 + (i & 1) + (i & 2) * 4), 4);
    }
    UINT64 vectors(uint32_t at) const { return lanes64 ? wide + 2 * UINT64(at) : at; }      // a stage's, by their place in the package
    void fillHeads();
    std::mutex setup;
    void execute(const std::function<void(ID3D12GraphicsCommandList*)>& commands) {
        std::lock_guard<std::mutex> lock(setup);
        D3D12_COMMAND_QUEUE_DESC desc{D3D12_COMMAND_LIST_TYPE_DIRECT};
        ComPtr<ID3D12CommandQueue> queue;
        ComPtr<ID3D12CommandAllocator> allocator;
        ComPtr<ID3D12GraphicsCommandList> list;
        ComPtr<ID3D12Fence> fence;
        DXCHECK(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)));
        DXCHECK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)));
        DXCHECK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&list)));
        DXCHECK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
        commands(list.Get());
        DXCHECK(list->Close());
        ID3D12CommandList* lists[] = {list.Get()};
        queue->ExecuteCommandLists(1, lists);
        DXCHECK(queue->Signal(fence.Get(), 1));
        if (fence->GetCompletedValue() < 1) {
            HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            if (!event) throw std::runtime_error("CreateEvent failed");
            const HRESULT hr = fence->SetEventOnCompletion(1, event);
            if (SUCCEEDED(hr)) WaitForSingleObject(event, INFINITE);
            CloseHandle(event);
            DXCHECK(hr);
        }
        if (FAILED(device->GetDeviceRemovedReason())) throw std::runtime_error("the device was removed during setup");
    }
};

MModel::MModel(ID3D12Device* device, const std::string& directory) : impl(std::make_unique<Impl>()) {
    auto& m = *impl;
    m.device = device;
    D3D12_FEATURE_DATA_SHADER_MODEL model{D3D_SHADER_MODEL_6_6};
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 options4{};
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model))) || model.HighestShaderModel < D3D_SHADER_MODEL_6_6)
        throw std::runtime_error("the device does not support Shader Model 6.6");
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &options4, sizeof(options4))) || !options4.Native16BitShaderOpsSupported)
        throw std::runtime_error("the device has no native 16-bit shader operations");
    const auto head = slurp(directory + "/offsets.bin");
    m.presetL = head.size() == 40 + (MLayers + 2) * 74 * 4 && !std::memcmp(head.data(), "D4RL0002", 8);
    if (!m.presetL && (head.size() != 16 + 5 * 4 + MLayers * 74 * 4 || std::memcmp(head.data(), "D4RM000", 7)))
        throw std::runtime_error("not a preset M or L model (offsets.bin)");
    const char* in = m.presetL ? "enc0_lf" : "enc0_m";
    const char* ex = m.presetL ? "dec0_l" : "dec0_m";
    const std::string po = m.presetL ? "post_l" : "post_m";
    for (const std::string& f : {std::string("m_enc1"), std::string("m_enc2"), std::string("m_tube"), std::string("m_dec2"),
                                 std::string("m_dec1"), std::string(in), std::string(ex), po, po + "_q", po + "_c", std::string("down_m"),
                                 std::string("exposure_m0"), std::string("exposure_m1"), std::string(m.presetL ? "enc0_l" : in)})
        if (!std::filesystem::exists(directory + "/" + f + ".dxil"))
            throw std::runtime_error(directory + " has no " + f + ".dxil: build the model with compile_m.py --dxil yes on Windows");
    const std::string in64 = m.presetL ? "enc0_l" : "enc0_m";
    const auto has = [&](const std::string& suffix) {
        for (const std::string& f : {std::string("m_enc1"), std::string("m_enc2"), std::string("m_tube"), std::string("m_dec2"), std::string("m_dec1"),
                                     in64, std::string(ex), po, po + "_q", po + "_c", std::string("down_m"), std::string("down_m_rgb10"), std::string("down_m_e5")})
            if (!std::filesystem::exists(directory + "/" + f + suffix + ".dxil")) return false;
        return true;
    };
    const char* exactEnv = std::getenv("D4R_ENGINE_M_X64");         // 0: the 32-lane set
    const bool fast = set("D4R_ENGINE_M_FAST") && !set("D4R_PREFER_ACCURACY"), exact64 = !(exactEnv && !std::strcmp(exactEnv, "0"));
    m.fast = fast && has(MFastSet);
    m.exact64 = !m.fast && exact64 && has(MExactSet);
    m.halfF32 = m.exact64 && (m.presetL || set("D4R_ENGINE_M_HALF_F32"));
    m.lanes64 = m.fast || m.exact64;
    m.older = !m.lanes64 && ((fast && has("_w64")) || (exact64 && has("_x64")));
    if (m.exact64) m.postRow = 8;
    m.pairs = m.exact64;
    // display-resolution motion: M from D4RM0005; L when compile_m.py built its reconstruction with DISPLAY_MV
    // (l_display_mv.bin; its input stage always reads it, enc0_features.glsl), render-resolution only before that
    m.displayMotion = m.presetL ? std::filesystem::exists(directory + "/l_display_mv.bin") : head[7] >= '5';
    uint32_t n8, n16;
    std::memcpy(&n8, head.data() + 8, 4); std::memcpy(&n16, head.data() + 12, 4);
    if (m.presetL) {
        std::memcpy(&m.dither16, head.data() + 16, 4); std::memcpy(m.consts, head.data() + 20, sizeof(m.consts));
        std::memcpy(m.lEnc0.data(), head.data() + 40, sizeof(m.lEnc0));
        std::memcpy(m.layers.data(), head.data() + 40 + sizeof(m.lEnc0), sizeof(m.layers));
        std::memcpy(m.lDec0.data(), head.data() + 40 + sizeof(m.lEnc0) + sizeof(m.layers), sizeof(m.lDec0));
        for (float c : m.consts) if (!(c > 0.f && c < 100.f)) throw std::runtime_error("invalid L model constants");
    } else {
        std::memcpy(m.enc0Off, head.data() + 16, 12); std::memcpy(m.dec0Off, head.data() + 28, 8);
        std::memcpy(m.layers.data(), head.data() + 36, sizeof(m.layers));
    }
    m.b8 = slurp(directory + "/weights8.bin"); m.b16 = slurp(directory + "/weights16.bin");
    if (m.b8.size() != n8 || m.b16.size() != n16 || (!m.presetL && (m.enc0Off[0] + 128 * 64 > n8 || m.dec0Off[0] + 64 * 80 > n8)))
        throw std::runtime_error("invalid M model sizes");
    // The FP8 matrices of the input and expansion stages rearranged after the package's, column-major, so that a lane's
    // WMMA operand bytes are adjacent (the package's row-major layout takes a byte load per element: input stage 143 ->
    // 79 us at 854x480 -> 2560x1440). Input stage, [128][64]: the bytes of channel c are [2][4][8], half h, k32 step s,
    // k = 32 s + 16 j + 8 h + i at c * 128 + 64 h + 16 s + 8 j + i (a k32 step's A operands are one 16-byte load).
    // Expansion, [64][80]: the bytes of column c are [2][4][8], k = 16 t + 8 h + i at c * 64 + 32 h + 8 t + i.
    // (as replay_m_d3d12.cpp)
    m.enc0W = (m.b8.size() + 255) / 256 * 256; m.dec0W = m.enc0W + 128 * 64;
    auto& b8 = m.b8;
    if (!m.presetL) b8.resize(m.dec0W + 64 * 80);
    if (m.lanes64 && !m.presetL) {
        // front_m64.hlsl, front_x64.hlsl: 256-byte tiles [n16][k16], woven, tile (k, n) as the (n KT + k)th; the embedding's without the
        // rows of the slots that are always zero (../runtime_m.inc tileFront). The exact set rounds after every pixel's slots: 16 of
        // them in a tile of the pixel's own, the last four of all pixels in the fifth
        static const uint8_t slots[20] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29};
        const auto tile = [&](size_t to, size_t from, size_t kept, size_t N, const auto& row) {
            for (size_t k = 0; k < kept; ++k)
                for (size_t n = 0; n < N; ++n)
                    b8[to + Impl::woven(n / 16 * (kept / 16) + k / 16, n % 16 * 4 + k % 16 / 4) + k % 4] = b8[from + row(k) * N + n];
        };
        if (m.exact64) tile(m.enc0W, m.enc0Off[0], 80, 64, [](size_t k) { return k < 64 ? k / 16 * 32 + slots[k % 16] : (k - 64) / 4 * 32 + slots[16 + k % 4]; });
        else tile(m.enc0W, m.enc0Off[0], 80, 64, [](size_t k) { return k / 20 * 32 + slots[k % 20]; });
        tile(m.dec0W, m.dec0Off[0], 64, 80, [](size_t k) { return k; });
    }
    else if (!m.presetL) for (uint32_t k = 0; k < 128; ++k)
        for (uint32_t c = 0; c < 64; ++c)
            b8[m.enc0W + c * 128 + 64 * (k >> 3 & 1) + 16 * (k >> 5) + 8 * (k >> 4 & 1) + (k & 7)] = b8[m.enc0Off[0] + k * 64 + c];
    if (!m.presetL && !m.lanes64) for (uint32_t k = 0; k < 64; ++k)
        for (uint32_t c = 0; c < 80; ++c)
            b8[m.dec0W + c * 64 + 32 * (k >> 3 & 1) + 8 * (k >> 4) + (k & 7)] = b8[m.dec0Off[0] + k * 80 + c];
    if (m.lanes64) {
        m.widen();
        for (unsigned l = 0; l < MLayers; ++l)       // (the layers' shapes: m_model.py LAYERS)
            m.layOut(m.layers[l], MScale[l] == 1 ? 64 : MScale[l] == 2 ? 96 : 128, MScale[l] == 1 ? 2 : 4, l == 0 ? 96 : l == 1 ? 128 : 0, l == 8 ? 128 : l == 9 ? 96 : 0);
        if (m.presetL) { m.layOut(m.lEnc0, 32, 2, 64, 0, true); m.layOut(m.lDec0, 32, 2, 0, 64, false, true); }
    }
    m.ldr = std::filesystem::exists(directory + "/ldr");
    m.w8 = buffer(device, b8.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
    m.w16 = buffer(device, m.b16.size(), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
    auto path = [&](const std::string& name) { return directory + "/" + name + ".dxil"; };
    const std::string w = m.fast ? MFastSet : m.exact64 ? MExactSet : "";      // the stage set
    for (unsigned l = 0; l < MLayers; ++l) m.network[l].create(device, path(MShader[l] + w), LayerB);
    // no barrier between the layers (flow.hlsli), RDNA 4's schedule: D4R_ENGINE_M_CHAIN=0 brings them back
    const char* chainEnv = std::getenv("D4R_ENGINE_M_CHAIN");
    m.chained = !(chainEnv && !std::strcmp(chainEnv, "0"));
    for (unsigned l = 0; l < MLayers; ++l) m.chained = m.chained && std::filesystem::exists(path(MShader[l] + w + "_chain"));
    if (m.chained) for (unsigned l = 0; l < MLayers; ++l) m.chain[l].create(device, path(MShader[l] + w + "_chain"), ChainB);
    if (m.chained && std::filesystem::exists(path("m_tube" + w + "_half_chain"))) m.tubeHalf.create(device, path("m_tube" + w + "_half_chain"), ChainB);
    // M's input stage inside the first layer, so that the tokens do not go through the memory (an older package has them apart)
    if (m.chained && m.lanes64 && !m.presetL && std::filesystem::exists(path("enc0_m_enc1" + w + "_chain"))) m.front.create(device, path("enc0_m_enc1" + w + "_chain"), FrontB);
    // and the fast set's expansion inside the last one (the exact set's takes turns with the reconstruction instead)
    if (m.chained && m.fast && !m.presetL && std::filesystem::exists(path("dec1_dec0_m" + w + "_chain")) && std::filesystem::exists(path("head_table_m" + w))) {
        m.back.create(device, path("dec1_dec0_m" + w + "_chain"), BackB);
        m.headTable.create(device, path("head_table_m" + w), HeadTableB, 1);
        m.heads = buffer(device, 256 * HeadValue, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    if (!m.lanes64 && std::filesystem::exists(path("m_tube_w2"))) m.tubeW2.create(device, path("m_tube_w2"), LayerB);
    if (const char* g = std::getenv("D4R_ENGINE_M_TUBE_W2_GROUPS")) m.tubeW2Groups = uint32_t(std::strtoul(g, nullptr, 10));
    const char* turnsEnv = std::getenv("D4R_ENGINE_M_TURNS");       // 0: one after the other
    m.turns = m.lanes64 && !(turnsEnv && !std::strcmp(turnsEnv, "0"));
    for (const std::string& stage : {po, po + "_q", po + "_c", std::string("down_m"), std::string("down_m_rgb10"), std::string("down_m_e5")})
        m.turns = m.turns && std::filesystem::exists(path(stage + w + "_turns"));
    m.turns = m.turns && (!m.texelBuffer() || std::filesystem::exists(path(ex + w + "_turns")));
    if (m.presetL && m.lanes64) m.enc0LX.create(device, path(in64 + w), Enc0LXB);
    else m.enc0.create(device, path(in + w), Enc0B);
    if (m.texelBuffer() && m.turns) m.dec0.create(device, path(ex + w + "_turns"), Dec0XTurnB, MTailWords);
    else m.dec0.create(device, path(ex + w), m.presetL ? Dec0LB : m.exact64 ? Dec0XB : Dec0B);
    // the same stages for an external network (the native HIP layers): tokens/head in NGX's plane layout
    const std::string inPlanes = m.presetL ? "enc0_l_planes" : "enc0_m_planes", exPlanes = m.presetL ? "dec0_l_planes" : "dec0_m_planes";
    if (!m.lanes64 && std::filesystem::exists(path(inPlanes)) && std::filesystem::exists(path(exPlanes))) {
        m.enc0Planes.create(device, path(inPlanes), m.presetL ? LayerB : Enc0B);
        m.dec0Planes.create(device, path(exPlanes), m.presetL ? Dec0LB : Dec0B);
    }
    if (m.presetL && !m.lanes64) m.enc0L.create(device, path("enc0_l"), LayerB);
    if (m.presetL && !m.lanes64 && std::filesystem::exists(path("enc0_lx"))) m.enc0LX.create(device, path("enc0_lx"), Enc0LXB);
    const auto& postB = m.texelBuffer() ? m.turns ? PostXTurnB : PostXB : m.turns ? PostTurnB : m.lanes64 ? Post64B : PostB;
    const auto& downB = m.turns ? DownTurnB : m.lanes64 ? Down64B : DownB;
    const std::string wt = m.turns ? w + "_turns" : w;
    const UINT words = !m.turns ? 0 : m.exact64 ? MTailWords : 2;
    m.post.create(device, path(po + wt), postB, words); m.postQ.create(device, path(po + "_q" + wt), postB, words);
    m.postC.create(device, path(po + "_c" + wt), postB, words);
    m.down.create(device, path("down_m" + wt), downB, words);
    if (std::filesystem::exists(path("down_m_rgb10" + wt))) m.downRgb10.create(device, path("down_m_rgb10" + wt), downB, words);
    if (std::filesystem::exists(path("down_m_e5" + wt))) m.downE5.create(device, path("down_m_e5" + wt), downB, words);
    m.exp0.create(device, path("exposure_m0"), Exp0B); m.exp1.create(device, path("exposure_m1"), Exp1B);
    const char* exp2Env = std::getenv("D4R_EXPOSURE_M2");
    if ((!exp2Env || std::strcmp(exp2Env, "0") != 0) && std::filesystem::exists(path("exposure_m2")))
        m.exp2.create(device, path("exposure_m2"), Exp2B);
}
MModel::~MModel() = default;
bool MModel::isLdr() const { return impl->ldr; }
bool MModel::isPresetL() const { return impl->presetL; }
bool MModel::isFast() const { return impl->fast; }
bool MModel::has64Lanes() const { return impl->lanes64; }
bool MModel::isOlder() const { return impl->older; }
uint32_t MModel::leastRender() const { return impl->leastRender(); }
bool MModel::hasDisplayMotion() const { return impl->displayMotion; }
bool MModel::hasOrigins() const { return impl->lanes64; }
bool MModel::hasRgb10Output() const { return bool(impl->downRgb10); }
void MModel::Impl::fillHeads() {
    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    ComPtr<ID3D12DescriptorHeap> heap;
    DXCHECK(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)));
    D3D12_UNORDERED_ACCESS_VIEW_DESC v{}; v.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    v.Buffer = {0, 256, HeadValue, 0, D3D12_BUFFER_UAV_FLAG_NONE};
    device->CreateUnorderedAccessView(heads.Get(), nullptr, &v, heap->GetCPUDescriptorHandleForHeapStart());
    const auto ags = buffer(device.Get(), 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    execute([&](ID3D12GraphicsCommandList* list) {
        ID3D12DescriptorHeap* heaps[] = {heap.Get()};
        list->SetDescriptorHeaps(1, heaps);
        list->SetComputeRootSignature(headTable.root.Get());
        list->SetPipelineState(headTable.state.Get());
        list->SetComputeRootDescriptorTable(0, heap->GetGPUDescriptorHandleForHeapStart());
        list->SetComputeRootUnorderedAccessView(1, ags->GetGPUVirtualAddress());
        list->SetComputeRoot32BitConstants(2, 1, &consts[3], 0);
        list->Dispatch(4, 1, 1);
        const auto read = transition(heads.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        list->ResourceBarrier(1, &read);
    });
}
void MModel::upload() {
    auto& m = *impl;
    if (m.uploaded) return;
    const UINT64 at16 = (m.b8.size() + 255) / 256 * 256;
    auto up = buffer(m.device.Get(), at16 + m.b16.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mapped = nullptr; D3D12_RANGE none{0, 0};
    DXCHECK(up->Map(0, &none, &mapped));
    std::memcpy(mapped, m.b8.data(), m.b8.size());
    std::memcpy(static_cast<char*>(mapped) + at16, m.b16.data(), m.b16.size());
    up->Unmap(0, nullptr);
    m.execute([&](ID3D12GraphicsCommandList* list) {
        list->CopyBufferRegion(m.w8.Get(), 0, up.Get(), 0, m.b8.size());
        list->CopyBufferRegion(m.w16.Get(), 0, up.Get(), at16, m.b16.size());
        const D3D12_RESOURCE_BARRIER b[] = {transition(m.w8.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                                            transition(m.w16.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)};
        list->ResourceBarrier(2, b);
    });
    if (m.heads) m.fillHeads();
    m.uploaded = true;
    std::vector<char>().swap(m.b8); std::vector<char>().swap(m.b16);
}

// ---------------------------------------------------------------- engine
namespace {
// A slot of a descriptor table: an engine resource (its view and the state a dispatch needs) or a game texture.
struct Slot {
    ID3D12Resource* resource = nullptr;
    UINT64 offset = 0;              // Raw: byte offset of the view
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    bool game = false;              // a game texture: in the state the caller gave it, not transitioned
};
}
struct MEngine::Impl {
    MModel::Impl& model;
    ID3D12Device* device;
    uint32_t maxRw, maxRh, ow, oh, hw, hh, rw = 0, rh = 0, gridW = 0, gridH = 0, gw = 0, gh = 0;    // (grid: the size the network runs at; gw, gh: in whole windows)
    ParameterWriter values;
    ComPtr<ID3D12Resource> enc0P, dec0P, postP, downP, expP, layerP, expSums, expState, dummyIn, dummyOut, ags, packed, texels, rowsDone;
    ComPtr<ID3D12Resource> tokens, skip1, merged1, skip2, merged2, tubeA, tubeB, dec2Out, dec1Out;
    std::array<ComPtr<ID3D12Resource>, 4> tubeMore;    // chained: a buffer for every tube block, as nothing says when one is read
    ComPtr<ID3D12Resource> flags;
    std::array<uint32_t, MLayers> flagsAt{};
    uint32_t epoch = 0;
    ComPtr<ID3D12Resource> skipL, featsL, dummyOut2;   // preset L: the input stage's pixel output and feature slots
    std::array<ComPtr<ID3D12Resource>, 2> mvA, feat, hist, half;
    ComPtr<ID3D12Resource> mvB, mvC, gates, mix, cov;
    // R9G9B9E5 outputs: the final stage encodes into this R32_UINT image, copied raw into the output (same bit layout).
    // AMD's driver reports typed UAV stores for R9G9B9E5 but loses green in them (KLBF Lab's Xbox title, RX 9070 XT).
    ComPtr<ID3D12Resource> e5Out;
    uint32_t e5At[2] = {0, 0};      // the output's rectangle
    // resting states: textures NON_PIXEL_SHADER_RESOURCE, buffers UNORDERED_ACCESS
    std::unordered_map<ID3D12Resource*, D3D12_RESOURCE_STATES> rest, now;
    std::vector<D3D12_RESOURCE_BARRIER> barriers;
    ComPtr<ID3D12DescriptorHeap> heap;
    UINT increment = 0;
    // static tables: the layers (preset L's input stage block after them), the expansion (per parity) and exposure pass
    // 1; then one block per distinct set of game textures: input stage and reconstruction per parity, exposure pass 0
    // and the downsample
    static constexpr UINT LayerBase = 0, Enc0LBase = LayerBase + MLayers * 7, Dec0Base = Enc0LBase + 7, Dec0Slots = 12;
    static constexpr UINT Exp1Base = Dec0Base + 2 * Dec0Slots, BlockBase = Exp1Base + 6;
    static constexpr UINT Enc0Slot = 0, PostSlot = 28, PostSlots = 14, Exp0Slot = 56, DownSlot = 59, Enc0LXSlot = 64, FrontSlot = 64, Exp2Slot = 108, Dec0XSlot = 115, BlockSlots = 139, Blocks = 16;
    static constexpr UINT ChainBase = BlockBase + Blocks * BlockSlots;     // the chained layers' tables
    static constexpr UINT BackBase = ChainBase + 8 * MLayers;              // the last one's with the expansion inside it, per parity
    struct Bindings {
        FrameTextures textures{};
        FrameOutput output{};
        ComPtr<ID3D12Resource> retained[4];
        ComPtr<ID3D12Fence> fence;
        uint64_t value = 0, lastUse = 0;
        bool pending = false, inFlight = false;
        UINT block = 0;
    };
    std::vector<Bindings> bindings;
    size_t current = 0, recorded = SIZE_MAX;
    uint64_t uses = 0;
    MEnc0Params enc0{}; MDec0Params dec0{}; MPostParams post{}; MDownParams down{}; MExposureParams exposure{};
    float prevJitter[2] = {0, 0}, savedJitter[2] = {0, 0};
    unsigned parity = 0, frame = 0, firstFrame = 0;
    ComPtr<ID3D12Resource> exposureFrom;        // continueFrom: the other engine's, copied by the first frame
    bool frameSet = false, quality = false, compact = false, rgb10 = false, e5 = false;
    bool external = false, frontDone = false;
    ID3D12Resource* externalTokens = nullptr;   // the caller's (an external network's), in COMMON, never transitioned
    ID3D12Resource* externalHead = nullptr;
    bool front = false, back = false;   // the input stage runs inside the first layer, the expansion inside the last: no buffer of that end's tokens
    Slot tokenSlot() const { return external ? Slot{externalTokens, 0, DXGI_FORMAT_UNKNOWN, true} : Slot{front ? dummyOut.Get() : tokens.Get()}; }
    Slot headSlot() const { return external ? Slot{externalHead, 0, DXGI_FORMAT_UNKNOWN, true} : Slot{back ? dummyOut.Get() : dec1Out.Get()}; }
    static constexpr uint64_t UnfencedFrames = 16;

    Impl(MModel::Impl& m) : model(m), device(m.device.Get()) {}
    ComPtr<ID3D12Resource> buf(UINT64 bytes) {
        auto r = buffer(device, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        rest[r.Get()] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        return r;
    }
    ComPtr<ID3D12Resource> tex(UINT w, UINT h, DXGI_FORMAT f) {
        auto r = texture(device, w, h, f);
        rest[r.Get()] = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        return r;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE cpu(UINT i) const { auto h = heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += SIZE_T(i) * increment; return h; }
    D3D12_GPU_DESCRIPTOR_HANDLE gpu(UINT i) const { auto h = heap->GetGPUDescriptorHandleForHeapStart(); h.ptr += UINT64(i) * increment; return h; }
    void write(UINT first, const std::vector<Binding>& kinds, const std::vector<Slot>& slots) {
        for (UINT i = 0; i < slots.size(); ++i) {
            const Slot& s = slots[i]; const Binding& b = kinds[i];
            const auto h = cpu(first + i);
            if (b.kind == Kind::Tex) {
                D3D12_SHADER_RESOURCE_VIEW_DESC v{};
                v.Format = s.format != DXGI_FORMAT_UNKNOWN ? s.format : readFormat(s.resource->GetDesc().Format);
                v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; v.Texture2D.MipLevels = 1;
                device->CreateShaderResourceView(s.resource, &v, h);
            } else if (b.kind == Kind::Raw) {
                D3D12_SHADER_RESOURCE_VIEW_DESC v{}; v.Format = DXGI_FORMAT_R32_TYPELESS; v.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
                v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                v.Buffer = {s.offset / 4, UINT((s.resource->GetDesc().Width - s.offset) / 4), 0, D3D12_BUFFER_SRV_FLAG_RAW};
                device->CreateShaderResourceView(s.resource, &v, h);
            } else if (b.kind == Kind::Struct) {
                D3D12_SHADER_RESOURCE_VIEW_DESC v{}; v.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
                v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                v.Buffer = {0, UINT(s.resource->GetDesc().Width / b.stride), b.stride, D3D12_BUFFER_SRV_FLAG_NONE};
                device->CreateShaderResourceView(s.resource, &v, h);
            } else if (b.kind == Kind::RwTex) {
                D3D12_UNORDERED_ACCESS_VIEW_DESC v{};
                v.Format = s.format != DXGI_FORMAT_UNKNOWN ? s.format : readFormat(s.resource->GetDesc().Format);
                v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
                device->CreateUnorderedAccessView(s.resource, nullptr, &v, h);
            } else if (b.kind == Kind::RwStruct) {
                D3D12_UNORDERED_ACCESS_VIEW_DESC v{}; v.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
                v.Buffer = {0, UINT(s.resource->GetDesc().Width / b.stride), b.stride, 0, D3D12_BUFFER_UAV_FLAG_NONE};
                device->CreateUnorderedAccessView(s.resource, nullptr, &v, h);
            } else if (b.kind == Kind::RwRaw) {
                D3D12_UNORDERED_ACCESS_VIEW_DESC v{}; v.Format = DXGI_FORMAT_R32_TYPELESS; v.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
                v.Buffer = {s.offset / 4, UINT((s.resource->GetDesc().Width - s.offset) / 4), 0, 0, D3D12_BUFFER_UAV_FLAG_RAW};
                device->CreateUnorderedAccessView(s.resource, nullptr, &v, h);
            }
        }
    }
    // the slots of every table, for the state transitions of their dispatches
    std::vector<std::vector<Slot>> tables;
    std::unordered_map<UINT, size_t> tableAt;
    void table(UINT first, const std::vector<Binding>& kinds, std::vector<Slot> slots) {
        write(first, kinds, slots);
        tableAt[first] = tables.size();
        tables.push_back(std::move(slots));
    }
    void use(ID3D12Resource* r, D3D12_RESOURCE_STATES state) {
        auto& s = now[r];
        if (s == state) return;
        barriers.push_back(transition(r, s, state));
        s = state;
    }
    void flush(ID3D12GraphicsCommandList* list) {
        if (!barriers.empty()) list->ResourceBarrier(UINT(barriers.size()), barriers.data());
        barriers.clear();
    }
    void takeExposure(ID3D12GraphicsCommandList* list) {
        if (!exposureFrom || frame != firstFrame) return;
        use(exposureFrom.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE);
        use(expState.Get(), D3D12_RESOURCE_STATE_COPY_DEST);
        flush(list);
        list->CopyBufferRegion(expState.Get(), 0, exposureFrom.Get(), 0, 8);
    }
    void dispatch(ID3D12GraphicsCommandList* list, const Pipeline& p, UINT first, UINT x, UINT y) {
        const auto& slots = tables[tableAt.at(first)];
        const auto& kinds = *p.bindings;
        for (UINT i = 0; i < slots.size(); ++i) {
            if (slots[i].game || !slots[i].resource) continue;
            const Kind k = kinds[i].kind;
            use(slots[i].resource, reads(k) ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        flush(list);
        list->SetComputeRootSignature(p.root.Get());
        list->SetPipelineState(p.state.Get());
        list->SetComputeRootDescriptorTable(0, gpu(first));
        list->SetComputeRootUnorderedAccessView(1, ags->GetGPUVirtualAddress());
        list->Dispatch(x, y, 1);
        for (UINT i = 0; i < slots.size(); ++i) {
            if (!slots[i].resource) continue;
            const Kind k = kinds[i].kind;
            if (reads(k)) continue;
            bool seen = false;
            for (UINT j = 0; j < i; ++j)
                if (slots[j].resource == slots[i].resource && !reads(kinds[j].kind)) {
                    seen = true;
                    break;
                }
            if (!seen) {
                D3D12_RESOURCE_BARRIER uav{}; uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                uav.UAV.pResource = slots[i].resource;
                barriers.push_back(uav);
            }
        }
    }
    // Rows of tokens in a layer's block. The tube's are half as high where the package has it: its grid is a sixteenth of the
    // first layer's, too few of the long waves to keep the GPU busy to a block's end (layer_x64.hlsl BLOCK_H)
    uint32_t blockRows(unsigned l) const { return MScale[l] == 4 && model.tubeHalf.state ? 4 : 8; }
    uint32_t rowsOf(unsigned l) const { return (gh / 2 / MScale[l] + MShift[l] + blockRows(l) - 1) / blockRows(l); }
    // The columns and rows of a layer's blocks that the picture depends on. Nothing reads the last two layers' blocks that lie wholly in the
    // grid's padding behind it; each of the others has a token of the picture, or one that such a block reads. (The 32-lane sets' expansion
    // takes the whole grid)
    std::array<uint32_t, 2> blocksOf(unsigned l) const {
        const auto along = [&](uint32_t size, uint32_t render, uint32_t phase, uint32_t high) {
            const auto shift = [&](unsigned k) { return uint32_t(MShift[k]) ^ phase; };
            const auto blocks = [&](unsigned k, uint32_t tokens) { return (std::min(tokens, size / MScale[k]) + shift(k) + high - 1) / high; };
            if (!model.lanes64 || l + 2 < MLayers) return blocks(l, size);
            // (2 x 2 pixels a token; L's last stage reads them for its own blocks of 8 x 8 pixels)
            const uint32_t last = blocks(MLayers - 1, model.presetL ? (tokensRead((render + phase + 7) / 8, phase) + 1) / 2 : (render + 1) / 2);
            return l + 1 == MLayers ? last : blocks(l, (tokensRead(last, shift(MLayers - 1)) + 1) / 2);
        };
        return {along(gw / 2, gridW, (frame & 1u) * 2u, 8), along(gh / 2, gridH, 0, flags ? blockRows(l) : 8)};
    }
    // the network without barriers between its layers: all of its buffers in one state, one barrier before and one after
    // (frontTable: the first layer's with the input stage inside it, backTable: the last one's with the expansion)
    void dispatchChain(ID3D12GraphicsCommandList* list, unsigned l, UINT x, UINT y, UINT frontTable, UINT backTable) {
        const auto tableOf = [&](unsigned k) { return k == 0 && front ? frontTable : k + 1 == MLayers && back ? backTable : ChainBase + UINT(ChainB.size()) * k; };
        const auto stageOf = [&](unsigned k) -> const Pipeline& { return k == 0 && front ? model.front : k + 1 == MLayers && back ? model.back : blockRows(k) == 4 ? model.tubeHalf : model.chain[k]; };
        const UINT first = tableOf(l);
        if (l == 0) {
            for (unsigned k = 0; k < MLayers; ++k) {
                const auto& slots = tables[tableAt.at(tableOf(k))];
                for (UINT i = 0; i < slots.size(); ++i) {
                    const Kind kind = (*stageOf(k).bindings)[i].kind;
                    if (!slots[i].game) use(slots[i].resource, reads(kind) ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                }
            }
            flush(list);
        }
        const Pipeline& p = stageOf(l);
        list->SetComputeRootSignature(p.root.Get());
        list->SetPipelineState(p.state.Get());
        list->SetComputeRootDescriptorTable(0, gpu(first));
        list->SetComputeRootUnorderedAccessView(1, ags->GetGPUVirtualAddress());
        list->Dispatch(x, y, 1);
        if (l + 1 == MLayers) {
            D3D12_RESOURCE_BARRIER uav{}; uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            barriers.push_back(uav);
        }
    }
    void retire() {
        for (auto& b : bindings)
            if (b.inFlight && (b.fence ? b.fence->GetCompletedValue() >= b.value : uses >= b.value + UnfencedFrames)) {
                b.inFlight = false; b.fence.Reset();
            }
    }
    void writeBindings(Bindings& b);
    bool e5Output(const FrameOutput& o) const {
        return model.downE5 && viewFormat(FrameTexture{o.resource, o.format}) == DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
    }
    // the reconstruction's variant: its tile of render texels has to cover what a block reaches (../post_m.comp, post_x64.hlsl)
    const Pipeline& reconstruction() const {
        const auto& m = model;
        const auto centred = [](float v) { return v >= -0.5f && v <= 0.5f; };
        const bool inside = centred(post.rndOffs[0]) && centred(post.rndOffs[1]);
        if (!m.exact64) return compact && inside ? m.postC : quality ? m.postQ : m.post;
        // 9 x 7 texels: three pixels a texel, or 3.1 and more (between the two a block can reach one column more)
        const auto fits = [](uint32_t high, uint32_t render) { return high == 3 * render || 10ull * high >= 31ull * render; };
        if (inside && fits(hw, rw) && fits(hh, rh)) return m.post;
        return inside && 20ull * rw <= 9ull * hw && 20ull * rh <= 9ull * hh ? m.postC : m.postQ;
    }
    // The two last stages in turns. A band is 6 rows of 16 reconstruction pixels, then the 8 rows of 8 output pixels of the band
    // before: with less between them the downsample's groups wait for rows still being written (../runtime_m.inc)
    void takeTurns(ID3D12GraphicsCommandList* list, const Pipeline& post, UINT postTable, const Pipeline& down, UINT downTable) {
        for (const auto& [p, first] : {std::pair{&post, postTable}, std::pair{&down, downTable}}) {
            const auto& slots = tables[tableAt.at(first)];
            for (UINT i = 0; i < slots.size(); ++i) {
                const Kind k = (*p->bindings)[i].kind;
                if (!slots[i].game && slots[i].resource)
                    use(slots[i].resource, reads(k) ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
        }
        flush(list);
        const auto rows = [&](const Pipeline& p, UINT table, UINT x, UINT from, UINT count, UINT total) {
            if (from >= total) return;
            list->SetComputeRootSignature(p.root.Get());
            list->SetPipelineState(p.state.Get());
            list->SetComputeRootDescriptorTable(0, gpu(table));
            list->SetComputeRootUnorderedAccessView(1, ags->GetGPUVirtualAddress());
            const UINT turn[] = {from, 0};
            list->SetComputeRoot32BitConstants(2, 2, turn, 0);
            list->Dispatch(x, std::min(count, total - from), 1);
        };
        const UINT postRows = model.postRows(hh), downRows = (oh + 7) / 8, bandRows = 96 / model.postRow;
        for (UINT band = 0; bandRows * band < postRows + bandRows; ++band) {
            rows(post, postTable, (hw + 15) / 16, bandRows * band, bandRows, postRows);
            if (band) rows(down, downTable, (ow + 63) / 64, 8 * (band - 1), 8, downRows);
        }
        D3D12_RESOURCE_BARRIER uav{}; uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barriers.push_back(uav);
    }
    // The exact set's three last stages in turns (tail64.hlsli). A band is 12 rows of 8 reconstruction pixels; before it the
    // expansion of the band after, behind it the 8 rows of 8 output pixels of the band before. (L's expansion is not among them.)
    static constexpr uint32_t BandRows = 12;
    uint32_t tailRing[2]{};                 // the rows of the two rings: render texels, the packed picture
    // the expansion's rows that the reconstruction's first `rows` read
    uint32_t texelRowsFor(uint32_t rows) const {
        const int y = int(post.hi2rnd[1] * float(8 * (rows - 1))) - 2 + 8;     // (tiles of up to 9 rows, post_x64.hlsl `origin`)
        return uint32_t(std::clamp(y, 0, int(rh) - 1)) / 8 + 1;
    }
    void chooseRings() {
        const uint32_t postRows = model.postRows(hh);
        uint32_t need = 8;
        for (uint32_t k = 0; BandRows * k < postRows; ++k) {
            const int first = std::max(int(post.hi2rnd[1] * float(8 * BandRows * k)) - 2, 0);
            // (one more than they are, or the expansion could wait for a row of the next band: front_x64.hlsl)
            need = std::max(need, 8 * texelRowsFor(std::min(BandRows * (k + 2), postRows)) + 1 - uint32_t(first));
        }
        tailRing[0] = powerOf2(std::min(need, powerOf2(rh)));
        tailRing[1] = powerOf2(std::min(16 * BandRows + 2, powerOf2(hh)));
    }
    void takeTurns(ID3D12GraphicsCommandList* list, UINT expandTable, const Pipeline& post, UINT postTable, const Pipeline& down, UINT downTable) {
        const bool expand = model.texelBuffer();
        for (const auto& [p, first] : {std::pair<const Pipeline*, UINT>{&model.dec0, expandTable}, {&post, postTable}, {&down, downTable}}) {
            if (p == &model.dec0 && !expand) continue;
            const auto& slots = tables[tableAt.at(first)];
            for (UINT i = 0; i < slots.size(); ++i) {
                const Kind k = (*p->bindings)[i].kind;
                if (!slots[i].game && slots[i].resource)
                    use(slots[i].resource, reads(k) ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
        }
        flush(list);
        const UINT expandRows = (gridH + 7) / 8, postRows = model.postRows(hh), downRows = (oh + 7) / 8;
        MTail turn{{(gridW + 7) / 8, (hw + 15) / 16, (ow + 63) / 64}, 0, tailRing[0] - 1, tailRing[1] - 1, 4 * postRows, 0, 4 * (postRows + expandRows)};
        const auto rows = [&](const Pipeline& p, UINT table, UINT x, UINT from, UINT to) {
            if (from >= to) return;
            list->SetComputeRootSignature(p.root.Get());
            list->SetPipelineState(p.state.Get());
            list->SetComputeRootDescriptorTable(0, gpu(table));
            list->SetComputeRootUnorderedAccessView(1, ags->GetGPUVirtualAddress());
            turn.row = from;
            list->SetComputeRoot32BitConstants(2, MTailWords, &turn, 0);
            list->Dispatch(x, to - from, 1);
        };
        uint32_t expanded = 0;
        for (UINT k = 0; BandRows * k < postRows + BandRows; ++k) {
            const uint32_t next = BandRows * k < postRows ? texelRowsFor(std::min(BandRows * (k + 2), postRows)) : expanded;
            if (expand) rows(model.dec0, expandTable, turn.blocks[0], expanded, next);
            expanded = std::max(expanded, next);
            rows(post, postTable, turn.blocks[1], BandRows * k, std::min(BandRows * (k + 1), postRows));
            if (k) rows(down, downTable, turn.blocks[2], BandRows * 2 / 3 * (k - 1), std::min(BandRows * 2 / 3 * k, downRows));
        }
        if (expand) rows(model.dec0, expandTable, turn.blocks[0], expanded, expandRows);        // (the recurrent feature past the picture)
        D3D12_RESOURCE_BARRIER uav{}; uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barriers.push_back(uav);
    }
    uint32_t counters() const { return model.exact64 ? model.postRows(hh) + (maxRh + 7) / 8 + (oh + 7) / 8 : model.postRows(hh); }     // of rows (rowsDone)
    // the final stage; an R9G9B9E5 output (in UNORDERED_ACCESS, left so) gets the encoded image's bits by a raw copy
    void storeDown(ID3D12GraphicsCommandList* list, UINT base, ID3D12Resource* output, const Pipeline& post, UINT postTable) {
        auto& m = model;
        const Pipeline& stage = e5 ? m.downE5 : rgb10 ? m.downRgb10 : m.down;
        if (m.turns && m.exact64) takeTurns(list, base + Dec0XSlot + Dec0Slots * parity, post, postTable, stage, base + DownSlot);
        else if (m.turns) takeTurns(list, post, postTable, stage, base + DownSlot);
        else dispatch(list, stage, base + DownSlot, m.lanes64 ? (ow + 63) / 64 : (ow + 7) / 8,
                 m.lanes64 ? (oh + 7) / 8 : (oh + 63) / 64);
        if (!e5) return;
        use(e5Out.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE);
        barriers.push_back(transition(output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST));
        flush(list);
        D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
        dst.pResource = output; dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.pResource = e5Out.Get(); src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        const D3D12_BOX box{0, 0, 0, ow, oh, 1};
        list->CopyTextureRegion(&dst, e5At[0], e5At[1], 0, &src, &box);
        barriers.push_back(transition(output, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
    }
};

void MEngine::Impl::writeBindings(Bindings& b) {
    auto& m = model;
    const UINT base = BlockBase + b.block * BlockSlots;
    const auto& t = b.textures;
    const Slot color{t.color.resource, 0, viewFormat(t.color), true}, motion{t.motion.resource, 0, viewFormat(t.motion), true};
    const Slot depth{t.depth.resource, 0, viewFormat(t.depth), true};
    const Slot out = e5Output(b.output) ? Slot{e5Out.Get(), 0, DXGI_FORMAT_R32_UINT}
                                        : Slot{b.output.resource, 0, viewFormat(FrameTexture{b.output.resource, b.output.format}), true};
    auto s = [](const ComPtr<ID3D12Resource>& r, UINT64 offset = 0) { return Slot{r.Get(), offset}; };
    // the tables of a block that a later frame reuses replace the old entries (tableAt keeps the first index)
    auto put = [&](UINT first, const std::vector<Binding>& kinds, std::vector<Slot> slots) {
        write(first, kinds, slots);
        if (auto it = tableAt.find(first); it != tableAt.end()) tables[it->second] = std::move(slots);
        else { tableAt[first] = tables.size(); tables.push_back(std::move(slots)); }
    };
    for (unsigned i = 0; i < 2; ++i) {      // i: the index of this frame's history outputs
        const unsigned prev = 1 - i;
        if (m.presetL)      // L: the feature slots (its weights unused), L's dither table
            put(base + Enc0Slot + 14 * i, Enc0B, {s(enc0P), color, motion, depth, s(mvA[prev]), s(half[prev]), s(feat[prev]), s(mvA[i]),
                                                 s(mvB), s(mvC), s(m.w8), s(m.w16), s(m.w16, m.dither16), s(featsL)});
        else
            put(base + Enc0Slot + 14 * i, Enc0B, {s(enc0P), color, motion, depth, s(mvA[prev]), s(half[prev]), s(feat[prev]), s(mvA[i]),
                                                 s(mvB), s(mvC), s(m.w8, m.enc0W), s(m.w16, m.vectors(m.enc0Off[1])), s(m.w16, m.enc0Off[2]), tokenSlot()});
        if (front)          // M's with the first layer: the input stage's slots, then that layer's
            put(base + FrontSlot + UINT(FrontB.size()) * i, FrontB, {s(enc0P), color, motion, depth, s(mvA[prev]), s(half[prev]), s(feat[prev]),
                                                                    s(mvA[i]), s(mvB), s(mvC), s(m.w8, m.enc0W), s(m.w16, m.vectors(m.enc0Off[1])), s(m.w16, m.enc0Off[2]), s(dummyOut),
                                                                    s(layerP), s(m.w8, m.layers[0][0]), s(m.w16, m.vectors(m.layers[0][1])), s(dummyIn), s(dummyIn), s(skip1), s(merged1), s(flags)});
        if (m.enc0LX)       // L in one dispatch: the input stage's slots, then its layer block's (as Enc0LBase's)
            put(base + Enc0LXSlot + 21 * i, Enc0LXB, {s(enc0P), color, motion, depth, s(mvA[prev]), s(half[prev]), s(feat[prev]),
                                                     s(mvA[i]), s(mvB), s(mvC), s(m.w8), s(m.w16), s(m.w16, m.dither16), s(featsL),
                                                     s(layerP, 512 * MLayers), s(m.w8, m.lEnc0[0]), s(m.w16, m.vectors(m.lEnc0[1])), s(featsL),
                                                     s(dummyIn), s(skipL), tokenSlot()});
        std::vector<Slot> reconstruction{s(postP), color, s(mix), s(gates), s(cov), s(hist[prev]), s(mvA[i]), s(mvB), s(mvC), s(hist[i]), s(half[i]), s(packed), motion};
        if (m.texelBuffer()) { reconstruction[2] = s(texels); reconstruction[3] = reconstruction[4] = {}; }
        if (m.turns) reconstruction.push_back(s(rowsDone));
        put(base + PostSlot + PostSlots * i, *m.post.bindings, std::move(reconstruction));
        if (m.texelBuffer())
            put(base + Dec0XSlot + Dec0Slots * i, *m.dec0.bindings, {s(dec0P), s(mvA[i]), s(feat[prev]), s(feat[i]), s(texels), m.turns ? s(rowsDone) : Slot{}, {},
                                                                     s(dec1Out), s(m.w8, m.dec0W), s(m.w16, m.vectors(m.dec0Off[1])), color, s(postP)});
    }
    put(base + Exp0Slot, Exp0B, {s(expP), color, s(expSums)});
    if (m.exp2)
        put(base + Exp2Slot, Exp2B, {s(expP), color, s(expSums), s(expState), s(enc0P), s(postP), s(downP)});
    std::vector<Slot> downsample{s(downP), color, out, s(packed)};
    if (m.turns) downsample.push_back(s(rowsDone));
    put(base + DownSlot, *m.down.bindings, std::move(downsample));
}

uint64_t MEngine::networkBufferBytes(uint32_t renderWidth, uint32_t renderHeight) {
    return uint64_t((renderWidth + 31) / 32 * 16) * ((renderHeight + 31) / 32 * 16) * 64 + 64;
}

MEngine::MEngine(MModel& model, uint32_t renderWidth, uint32_t renderHeight, uint32_t outputWidth, uint32_t outputHeight)
    : MEngine(model, renderWidth, renderHeight, outputWidth, outputHeight, nullptr) {}

MEngine::MEngine(MModel& model, uint32_t renderWidth, uint32_t renderHeight, uint32_t outputWidth, uint32_t outputHeight,
                 const ExternalNetworkDx* external)
    : impl(std::make_unique<Impl>(*model.impl)) {
    auto& e = *impl; auto& m = e.model;
    // (only the stages for a 64-lane wave know NVIDIA's sizes for an odd output, ../m_sizes.h)
    if (renderWidth < m.leastRender() || renderHeight < m.leastRender() || outputWidth > 16384 || outputHeight > 16384 ||
        renderWidth > outputWidth || renderHeight > outputHeight || (!m.lanes64 && (outputWidth % 2 || outputHeight % 2)))
        throw std::runtime_error("unsupported preset M dimensions");
    if (external) {
        if (!external->tokens || !external->head) throw std::runtime_error("an external network needs its tokens and head resources");
        if (!m.enc0Planes || !m.dec0Planes)
            throw std::runtime_error("the model has no plane-layout stages for an external network (compile_m.py --dxil yes)");
        e.external = true; e.externalTokens = external->tokens; e.externalHead = external->head;
    }
    model.upload();
    e.maxRw = renderWidth; e.maxRh = renderHeight; e.ow = outputWidth; e.oh = outputHeight;
    const MSizes sizes(outputWidth, outputHeight);
    e.hw = sizes.hiW; e.hh = sizes.hiH;
    const uint32_t gw = (renderWidth + 31) / 32 * 32, gh = (renderHeight + 31) / 32 * 32, tw = gw / 2, th = gh / 2;
    e.enc0P = e.buf(sizeof(MEnc0Params)); e.dec0P = e.buf(sizeof(MDec0Params)); e.postP = e.buf(sizeof(MPostParams));
    e.downP = e.buf(sizeof(MDownParams)); e.expP = e.buf(sizeof(MExposureParams)); e.layerP = e.buf(512 * (MLayers + 2));
    e.expSums = e.buf((2 * exposureBlocks(outputWidth, outputHeight) + 4) * 4);
    e.expState = e.buf(8); e.dummyIn = e.buf(256); e.dummyOut = e.buf(256); e.ags = e.buf(256);
    if (m.turns) e.rowsDone = e.buf(e.counters() * 4);
    const bool rings = m.turns && m.exact64;
    e.packed = m.lanes64 ? e.buf(UINT64(e.hw) * (rings ? std::min(e.hh, MRingRows) : powerOf2(e.hh)) * 4) : e.tex(e.hw, e.hh, DXGI_FORMAT_R32_UINT);
    if (m.texelBuffer()) e.texels = e.buf(UINT64(renderWidth) * (rings ? std::min(powerOf2(renderHeight), MRingRows) : powerOf2(renderHeight)) * 24);
    auto tok = [&](unsigned scale, unsigned channels) { return e.buf(UINT64(tw / scale) * (th / scale) * channels + 64); };
    const bool chained = m.chained && !e.external;
    e.front = chained && m.front; e.back = chained && m.back;
    if (!e.external) {
        if (!e.front) e.tokens = tok(1, 64);
        e.skip1 = tok(1, 64); e.merged1 = tok(2, 96); e.skip2 = tok(2, 96); e.merged2 = tok(4, 128);
        e.tubeA = tok(4, 128); e.tubeB = tok(4, 128); e.dec2Out = tok(2, 96);
        if (!e.back) e.dec1Out = tok(1, 64);
    }
    if (chained) {
        for (auto& b : e.tubeMore) b = tok(4, 128);
        uint32_t words = 1;     // (0: no flag)
        for (unsigned l = 0; l < MLayers; ++l) { e.flagsAt[l] = words; words += (tw / MScale[l] + 9) / 8 * ((th / MScale[l] + 9) / (MScale[l] == 4 ? 4 : 8)); }
        e.flags = e.buf(UINT64(words) * 4);     // (D3D12 clears it)
    }
    // L: the pixel-resolution block output [gh][gw][32] and the feature slots of every 8x8 block of the input stage's
    // grid ((gw + 9) / 8 x (gh + 9) / 8 blocks: shifts of up to two pixels), 32 bytes a pixel
    e.skipL = e.buf(m.presetL ? UINT64(gw) * gh * 32 + 64 : 256);
    e.featsL = e.buf(m.presetL && !m.lanes64 ? UINT64((gw + 9) / 8) * ((gh + 9) / 8) * 64 * 32 : 256);
    e.dummyOut2 = e.buf(256);
    for (unsigned i = 0; i < 2; ++i) {
        e.mvA[i] = e.tex(renderWidth, renderHeight, DXGI_FORMAT_R16G16_FLOAT);
        e.feat[i] = e.tex(renderWidth, renderHeight, DXGI_FORMAT_R8G8B8A8_SNORM);
        e.hist[i] = e.tex(e.hw, e.hh, DXGI_FORMAT_R16G16B16A16_FLOAT);
        // (the fast input stage samples it four times a pixel: at full rate from RGB10A2, NVIDIA's own format for it)
        e.half[i] = e.tex(sizes.halfW, sizes.halfH, m.fast || (m.exact64 && !m.halfF32) ? DXGI_FORMAT_R10G10B10A2_UNORM : DXGI_FORMAT_R32G32B32A32_FLOAT);
    }
    e.mvB = e.tex(renderWidth, renderHeight, DXGI_FORMAT_R16G16_FLOAT); e.mvC = e.tex(renderWidth, renderHeight, DXGI_FORMAT_R16G16_FLOAT);
    // (M's exact 64-lane set has them in `texels`; the fast set keeps the covariance in the mix image, head_m64.hlsli)
    const UINT gw8 = m.texelBuffer() ? 8 : renderWidth, gh8 = m.texelBuffer() ? 8 : renderHeight;
    e.gates = e.tex(gw8, gh8, DXGI_FORMAT_R8G8B8A8_UNORM); e.mix = e.tex(gw8, gh8, DXGI_FORMAT_R8G8B8A8_UNORM);
    e.cov = e.tex(m.fast ? 8 : gw8, m.fast ? 8 : gh8, DXGI_FORMAT_R16G16B16A16_FLOAT);
    e.rest[m.w8.Get()] = e.rest[m.w16.Get()] = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    if (m.heads) e.rest[m.heads.Get()] = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, Impl::BackBase + 2 * UINT(BackB.size()),
                                  D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    DXCHECK(e.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&e.heap)));
    e.increment = e.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    auto s = [](const ComPtr<ID3D12Resource>& r, UINT64 offset = 0) { return Slot{r.Get(), offset}; };
    // the network: tokens -> enc1 -> enc2 -> six tube blocks (ping-pong) -> dec2 -> dec1 (an external network's own
    // buffers stand in for the tokens and the head, and its layers are not dispatched here)
    if (!e.external) {
        ID3D12Resource* in[MLayers] = {e.tokenSlot().resource, e.merged1.Get(), e.merged2.Get(), e.tubeA.Get(), e.tubeB.Get(), e.tubeA.Get(), e.tubeB.Get(),
                                       e.tubeA.Get(), e.tubeB.Get(), e.dec2Out.Get()};
        ID3D12Resource* skip[MLayers] = {e.dummyIn.Get(), e.dummyIn.Get(), e.dummyIn.Get(), e.dummyIn.Get(), e.dummyIn.Get(), e.dummyIn.Get(),
                                         e.dummyIn.Get(), e.dummyIn.Get(), e.skip2.Get(), e.skip1.Get()};
        ID3D12Resource* out[MLayers] = {e.skip1.Get(), e.skip2.Get(), e.tubeA.Get(), e.tubeB.Get(), e.tubeA.Get(), e.tubeB.Get(), e.tubeA.Get(),
                                        e.tubeB.Get(), e.dec2Out.Get(), e.headSlot().resource};
        ID3D12Resource* merged[MLayers] = {e.merged1.Get(), e.merged2.Get(), e.dummyOut.Get(), e.dummyOut.Get(), e.dummyOut.Get(),
                                           e.dummyOut.Get(), e.dummyOut.Get(), e.dummyOut.Get(), e.dummyOut.Get(), e.dummyOut.Get()};
        for (unsigned l = 0; l < MLayers; ++l)
            e.table(Impl::LayerBase + 7 * l, LayerB, {s(e.layerP, 512 * l), s(m.w8, m.layers[l][0]), s(m.w16, m.vectors(m.layers[l][1])), Slot{in[l]},
                                                      Slot{skip[l]}, Slot{out[l]}, Slot{merged[l]}});
        if (chained) {
            ID3D12Resource* tube[6] = {e.tubeA.Get(), e.tubeB.Get(), e.tubeMore[0].Get(), e.tubeMore[1].Get(), e.tubeMore[2].Get(), e.tubeMore[3].Get()};
            for (unsigned t = 0; t < 6; ++t) { out[2 + t] = tube[t]; in[3 + t] = tube[t]; }
            for (unsigned l = 0; l < MLayers; ++l)
                e.table(Impl::ChainBase + UINT(ChainB.size()) * l, *m.chain[l].bindings, {s(e.layerP, 512 * l), s(m.w8, m.layers[l][0]), s(m.w16, m.vectors(m.layers[l][1])),
                        Slot{in[l]}, Slot{skip[l] == e.dummyIn.Get() ? e.dummyOut.Get() : skip[l]}, Slot{out[l]}, Slot{merged[l]}, s(e.flags)});
            constexpr unsigned l = MLayers - 1;
            if (e.back) for (unsigned i = 0; i < 2; ++i)
                e.table(Impl::BackBase + UINT(BackB.size()) * i, BackB, {s(e.layerP, 512 * l), s(m.w8, m.layers[l][0]), s(m.w16, m.vectors(m.layers[l][1])), Slot{in[l]}, Slot{skip[l]},
                        s(e.dummyOut), s(e.dummyOut), s(e.flags), s(e.dec0P), s(e.mvA[i]), s(e.feat[1 - i]), s(e.feat[i]), s(e.gates), s(e.mix),
                        s(m.w8, m.dec0W), s(m.w16, m.vectors(m.dec0Off[1])), s(m.heads)});
        }
    }
    // (with an external network, the tokens and the head are its buffers: L's plane-layout block and expansion take these)
    if (m.presetL)
        e.table(Impl::Enc0LBase, LayerB, {s(e.layerP, 512 * MLayers), s(m.w8, m.lEnc0[0]), s(m.w16, m.vectors(m.lEnc0[1])), s(e.featsL), s(e.dummyIn),
                                          s(e.skipL), e.tokenSlot()});
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned prev = 1 - i;
        if (m.presetL)
            e.table(Impl::Dec0Base + Impl::Dec0Slots * i, Dec0LB, {s(e.layerP, 512 * (MLayers + 1)), s(m.w8, m.lDec0[0]), s(m.w16, m.vectors(m.lDec0[1])),
                                                                   e.headSlot(), s(e.skipL), s(e.dummyOut), s(e.dummyOut2), s(e.dec0P),
                                                                   s(e.feat[i]), s(e.gates), s(e.mix), s(e.cov)});
        else
            e.table(Impl::Dec0Base + Impl::Dec0Slots * i, Dec0B, {s(e.dec0P), s(e.mvA[i]), s(e.feat[prev]), s(e.feat[i]), s(e.gates), s(e.mix),
                                                                  s(e.cov), e.headSlot(), s(m.w8, m.dec0W), s(m.w16, m.vectors(m.dec0Off[1]))});
    }
    e.table(Impl::Exp1Base, Exp1B, {s(e.expP), s(e.expSums), s(e.expState), s(e.enc0P), s(e.postP), s(e.downP)});

    // the layers' tensor offsets, once (each frame writes the grid and window shift before them)
    std::vector<char> blocks(512 * (MLayers + 2));
    for (unsigned l = 0; l < MLayers + 2; ++l) {
        const auto& o = l < MLayers ? m.layers[l] : l == MLayers ? m.lEnc0 : m.lDec0;
        MLayerParams lp{l < MLayers ? int32_t(tw / MScale[l]) : int32_t(gw), l < MLayers ? int32_t(th / MScale[l]) : int32_t(gh),
                        l < MLayers ? MShift[l] : 0, l < MLayers ? MShift[l] : 0, {}};
        std::memcpy(lp.o, o.data() + 2, sizeof(lp.o));
        std::memcpy(blocks.data() + 512 * l, &lp, sizeof(lp));
    }
    auto up = buffer(e.device, blocks.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mapped = nullptr; D3D12_RANGE none{0, 0};
    DXCHECK(up->Map(0, &none, &mapped)); std::memcpy(mapped, blocks.data(), blocks.size()); up->Unmap(0, nullptr);
    m.execute([&](ID3D12GraphicsCommandList* list) {
        auto b = transition(e.layerP.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        list->ResourceBarrier(1, &b);
        list->CopyBufferRegion(e.layerP.Get(), 0, up.Get(), 0, blocks.size());
        e.values.known(e.layerP.Get(), 0, blocks.data(), blocks.size());
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        list->ResourceBarrier(1, &b);
    });
}
MEngine::~MEngine() = default;

void MEngine::continueFrom(const MEngine& previous) {
    auto& e = *impl; const auto& p = *previous.impl;
    if (e.uses || &e.model != &p.model) throw std::runtime_error("an engine takes over before its first frame, from one of the same model");
    e.frame = e.firstFrame = p.frame;
    e.prevJitter[0] = p.prevJitter[0]; e.prevJitter[1] = p.prevJitter[1];
    e.exposureFrom = p.expState;
    e.rest[p.expState.Get()] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
}

void MEngine::setFrame(const FrameTextures& textures, const MFrameSettings& s, FrameOutput output) {
    auto& e = *impl; auto& m = e.model;
    if (e.recorded != SIZE_MAX) throw std::runtime_error("the previous recording was neither submitted nor discarded");
    if (!textures.color.resource || !textures.motion.resource || !textures.depth.resource || !output.resource)
        throw std::runtime_error("frame has a null texture");
    const uint32_t rw = s.renderWidth ? s.renderWidth : e.maxRw, rh = s.renderHeight ? s.renderHeight : e.maxRh;
    if (rw < m.leastRender() || rh < m.leastRender() || rw > e.maxRw || rh > e.maxRh)
        throw std::runtime_error("render size exceeds the engine's capacity or is too small");
    if (s.displayMotion && !m.displayMotion) throw std::runtime_error(m.presetL ? "display-resolution motion needs an L model rebuilt by the current compile_m.py"
                                                                                   : "display-resolution motion needs an M model rebuilt by the current compile_m.py");
    if (!m.lanes64)
        for (const auto* at : {s.colorOrigin, s.motionOrigin, s.depthOrigin, s.outputOrigin})
            if (at[0] || at[1]) throw std::runtime_error("this set of stages reads the game's textures from their corner");
    const bool reset = s.reset || e.frame == e.firstFrame;
    e.rw = rw; e.rh = rh;
    // NVIDIA's network runs over the tokens of the creation size whatever the frame's, those past the picture being its mirror
    // image, and so does its exact set; the others leave them out
    e.gridW = m.texelBuffer() ? e.maxRw : rw; e.gridH = m.texelBuffer() ? e.maxRh : rh;
    e.gw = (e.gridW + 31) / 32 * 32; e.gh = (e.gridH + 31) / 32 * 32;
    e.quality = uint64_t(e.hw) < 3ull * rw || uint64_t(e.hh) < 3ull * rh;
    e.compact = e.quality && 20ull * rw <= 9ull * e.hw && 20ull * rh <= 9ull * e.hh;
    // (runtime_m.inc setFrame) Each ratio as NVIDIA's parameters have it, to the last bit: none is the reciprocal of another,
    // and the motion's scale is a quotient
    const float fx = float(e.hw) / float(rw), fy = float(e.hh) / float(rh), sx = float(rw) / float(e.hw), sy = float(rh) / float(e.hh);
    // (what the kernels work out themselves, with the RTX cards' reciprocal)
    const float rcpHi[2] = {rtxRcp(float(e.hw)), rtxRcp(float(e.hh))}, rcpSize[2] = {rtxRcp(float(rw)), rtxRcp(float(rh))};
    const MSizes sizes(e.ow, e.oh);
    const float mx = s.displayMotion ? float(e.ow) / float(e.hw) : sx, my = s.displayMotion ? float(e.oh) / float(e.hh) : sy;
    e.enc0 = {{int32_t(rw), int32_t(rh)}, {2, 2}, {int32_t(e.gw / 2), int32_t(e.gh / 2)}, {s.jitter[0], s.jitter[1]}, {e.prevJitter[0], e.prevJitter[1]},
              {s.motionScale[0] / mx, s.motionScale[1] / my}, {s.motionOffset[0], s.motionOffset[1]}, {fx, fy}, {sx, sy},
              {float(e.hw), float(e.hh)}, m.consts[0], m.consts[1], s.depthInverted ? 1u : 0u, reset ? 1u : 0u, e.frame & 7u,
              1.f, 0.f, {1.f / float(2 * sizes.halfW), 1.f / float(2 * sizes.halfH)}, {1.f / float(e.maxRw), 1.f / float(e.maxRh)},
              s.displayMotion ? 1u : 0u, {int32_t(e.ow) - 1, int32_t(e.oh) - 1}, {float(e.ow) / float(rw), float(e.oh) / float(rh)},
              {s.colorOrigin[0], s.colorOrigin[1]}, {s.motionOrigin[0], s.motionOrigin[1]}, {s.depthOrigin[0], s.depthOrigin[1]},
              {rcpHi[0], rcpHi[1]}, {rcpSize[0], rcpSize[1]}};
    e.dec0 = {{int32_t(rw), int32_t(rh)}, int32_t(e.gw / 2), reset ? 1u : 0u, {s.jitter[0], s.jitter[1]}, {fx, fy}, {float(e.hw), float(e.hh)},
              {e.prevJitter[0], e.prevJitter[1]}, m.consts[2], m.consts[3], {1.f / float(e.maxRw), 1.f / float(e.maxRh)},
              {rcpHi[0], rcpHi[1]}, {rcpSize[0], rcpSize[1]}};
    // L's input stage alternates its horizontal window shift every frame, (2, 2) / (0, 2); its feature slots follow it
    if (m.presetL) e.enc0.shift[0] = 2 ^ int32_t((e.frame & 1u) * 2u);
    // (render-resolution motion has its scale from the input stage; post_x64.hlsl applies this one to both)
    const bool display = s.displayMotion;
    e.post = {{s.colorOrigin[0], s.colorOrigin[1]}, {int32_t(e.hw), int32_t(e.hh)}, {int32_t(rw), int32_t(rh)}, {sx, sy}, {s.jitter[0], s.jitter[1]},
              {1.f / float(e.maxRw), 1.f / float(e.maxRh)}, m.consts[4], (reset ? 1u : 0u) | (m.exact64 && m.halfF32 ? 2u : 0u), 1.f, 0.f,
              {display ? int32_t(e.ow) : 0, display ? int32_t(e.oh) : 0}, {display ? e.enc0.mvScale[0] : 1.f, display ? e.enc0.mvScale[1] : 1.f},
              {display ? s.motionOffset[0] : 0.f, display ? s.motionOffset[1] : 0.f}, m.consts[2], {rcpHi[0], rcpHi[1]},
              {s.motionOrigin[0], s.motionOrigin[1]},
              s.roundHistory ? 0x1000u : 0u};
    e.down = {{int32_t(e.hw), int32_t(e.hh)}, {s.outputOrigin[0], s.outputOrigin[1]}, {s.colorOrigin[0], s.colorOrigin[1]}, {int32_t(rw), int32_t(rh)}, {float(rw) / float(sizes.evenW), float(rh) / float(sizes.evenH)},
              {s.jitter[0], s.jitter[1]}, 1.f};
    if (m.exact64) e.chooseRings();
    const auto [sw, sh] = exposureGrid(rw, rh, e.ow, e.oh, s.quality);
    const uint32_t bx = (sw + 31) / 32, by = (sh + 31) / 32;
    e.exposure = {{s.colorOrigin[0], s.colorOrigin[1]}, {int32_t(rw), int32_t(rh)}, 1.f / (float(sw) * float(sh)), 1.f, 0.23547087609767914f, 1u | (reset ? 2u : 0u),
                  bx * by, bx, {int32_t(sw), int32_t(sh)}};
    e.savedJitter[0] = e.prevJitter[0]; e.savedJitter[1] = e.prevJitter[1];
    e.prevJitter[0] = s.jitter[0]; e.prevJitter[1] = s.jitter[1];
    const DXGI_FORMAT outFormat = viewFormat(FrameTexture{output.resource, output.format});
    e.rgb10 = outFormat == DXGI_FORMAT_R10G10B10A2_UNORM && m.downRgb10;
    e.down.last = lastOutputCode(FrameTexture{output.resource, output.format});
    e.e5 = e.e5Output(output);
    if (e.e5) for (int a = 0; a < 2; ++a) { e.e5At[a] = uint32_t(s.outputOrigin[a]); e.down.outOrigin[a] = 0; }
    if (e.e5 && !e.e5Out) e.e5Out = e.tex(e.ow, e.oh, DXGI_FORMAT_R32_UINT);

    auto same = [](const FrameTexture& a, const FrameTexture& b) { return a.resource == b.resource && a.format == b.format; };
    auto found = std::find_if(e.bindings.begin(), e.bindings.end(), [&](const Impl::Bindings& b) {
        return same(b.textures.color, textures.color) && same(b.textures.motion, textures.motion) && same(b.textures.depth, textures.depth) &&
               b.output.resource == output.resource && b.output.format == output.format;
    });
    if (found == e.bindings.end()) {
        e.retire();
        UINT block = UINT(e.bindings.size());
        if (e.bindings.size() >= Impl::Blocks) {
            // reuse the least recently used block whose frames have all retired
            auto victim = e.bindings.end();
            for (auto it = e.bindings.begin(); it != e.bindings.end(); ++it)
                if (!it->inFlight && !it->pending && (victim == e.bindings.end() || it->lastUse < victim->lastUse)) victim = it;
            if (victim == e.bindings.end()) throw std::runtime_error("too many distinct frame resources in flight");
            block = victim->block;
            e.bindings.erase(victim);
        }
        Impl::Bindings b;
        b.textures = textures; b.output = output; b.block = block;
        ID3D12Resource* keep[] = {textures.color.resource, textures.motion.resource, textures.depth.resource, output.resource};
        for (unsigned i = 0; i < 4; ++i) b.retained[i] = keep[i];
        e.writeBindings(b);
        e.bindings.push_back(std::move(b));
        found = e.bindings.end() - 1;
    }
    e.current = size_t(found - e.bindings.begin());
    e.frameSet = true;
}

void MEngine::recordFrame(ID3D12GraphicsCommandList* list, const FrameProfiler& profiler) {
    auto& e = *impl; auto& m = e.model;
    if (e.external) throw std::runtime_error("this engine's network is external: record the front and the back");
    if (!e.frameSet) throw std::runtime_error("setFrame before recording");
    if (e.recorded != SIZE_MAX) throw std::runtime_error("the previous recording was neither submitted nor discarded");
    auto& b = e.bindings[e.current];
    const UINT base = Impl::BlockBase + b.block * Impl::BlockSlots;
    const unsigned i = e.parity;
    // a timestamp after the pending barriers, so each stage's waits count towards the stage before
    auto mark = [&](uint32_t boundary) { if (profiler.mark) { e.flush(list); profiler.mark(list, boundary, profiler.user); } };
    mark(0);
    e.now = e.rest;
    ID3D12DescriptorHeap* heaps[] = {e.heap.Get()};
    list->SetDescriptorHeaps(1, heaps);
    e.takeExposure(list);
    // the frame's parameters, in the command list (frames may be recorded while earlier ones are queued)
    auto put = [&](ID3D12Resource* r, UINT64 offset, const void* data, size_t bytes) {
        e.use(r, D3D12_RESOURCE_STATE_COPY_DEST);
        e.values.put(r, offset, data, bytes);
    };
    put(e.enc0P.Get(), 0, &e.enc0, sizeof(e.enc0)); put(e.dec0P.Get(), 0, &e.dec0, sizeof(e.dec0));
    put(e.postP.Get(), 0, &e.post, sizeof(e.post)); put(e.downP.Get(), 0, &e.down, sizeof(e.down));
    put(e.expP.Get(), 0, &e.exposure, sizeof(e.exposure));
    if (m.turns) {
        const std::vector<UINT32> none(e.counters());
        put(e.rowsDone.Get(), 0, none.data(), none.size() * 4);
    }
    for (unsigned l = 0; l < MLayers; ++l) {
        const int32_t grid[4] = {int32_t(e.gw / 2 / MScale[l]), int32_t(e.gh / 2 / MScale[l]), MShift[l] ^ int32_t((e.frame & 1u) * 2u), MShift[l]};
        put(e.layerP.Get(), 512 * l, grid, sizeof(grid));
        if (e.flags) {      // flow.hlsli's words, past the tensor offsets
            if (l == 0 && ++e.epoch == 0) e.epoch = 1;
            uint32_t flow[8] = {0, l + 1 < MLayers ? e.flagsAt[l] : 0u, 0, 0, 0, 0, uint32_t(grid[0] + grid[2] + 7) / 8, e.epoch};
            if (l > 0) {
                const unsigned from = l - 1;
                const uint32_t sx = uint32_t(MShift[from]) ^ ((e.frame & 1u) * 2u), sy = uint32_t(MShift[from]);
                flow[0] = e.flagsAt[from];
                flow[2] = (e.gw / 2 / MScale[from] + sx + 7) / 8; flow[3] = e.rowsOf(from);
                flow[4] = sx | sy << 16;
                flow[5] = (MScale[from] < MScale[l] ? 1u : MScale[from] > MScale[l] ? 2u : 0u) | (e.blockRows(from) == 4 ? 256u : 0u);
            }
            put(e.layerP.Get(), 512 * l + sizeof(MLayerParams), flow, sizeof(flow));
        }
    }
    if (m.presetL) {
        // L: the input stage (2, 2) / (0, 2), the expansion (0, 0) / (2, 0), on the 32-aligned pixel grid
        const int32_t lin[4] = {int32_t(e.gw), int32_t(e.gh), 2 ^ int32_t((e.frame & 1u) * 2u), 2};
        const int32_t lex[4] = {int32_t(e.gw), int32_t(e.gh), int32_t((e.frame & 1u) * 2u), 0};
        put(e.layerP.Get(), 512 * MLayers, lin, sizeof(lin)); put(e.layerP.Get(), 512 * (MLayers + 1), lex, sizeof(lex));
    }
    e.flush(list);
    e.values.record(list);
    // earlier work on the game's textures and the engine's resources (a previous frame) completes first
    D3D12_RESOURCE_BARRIER uav{}; uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    e.barriers.push_back(uav);
    mark(1);
    if (!m.ldr) {
        if (m.exp2)
            e.dispatch(list, m.exp2, base + Impl::Exp2Slot, e.exposure.blocksX, e.exposure.blocks / e.exposure.blocksX);
        else {
            e.dispatch(list, m.exp0, base + Impl::Exp0Slot, e.exposure.blocksX, e.exposure.blocks / e.exposure.blocksX);
            e.dispatch(list, m.exp1, Impl::Exp1Base, 1, 1);
        }
    }
    mark(2);
    if (m.enc0LX) e.dispatch(list, m.enc0LX, base + Impl::Enc0LXSlot + 21 * i, (e.gw + e.enc0.shift[0] + 7) / 8, (e.gh + e.enc0.shift[1] + 7) / 8);
    else if (e.front) {}      // (the first layer's)
    else if (m.lanes64) e.dispatch(list, m.enc0, base + Impl::Enc0Slot + 14 * i, (e.gw + 9) / 8, (e.gh + 9) / 8);
    else {
        e.dispatch(list, m.enc0, base + Impl::Enc0Slot + 14 * i,
                   m.presetL ? ((e.gw + 2 + 7) / 8) : (((e.gw + 2 + 7) / 8 + 1) / 2),
                   m.presetL ? ((e.gh + 2 + 7) / 8) : (((e.gh + 2 + 7) / 8 + 1) / 2));
        if (m.presetL) e.dispatch(list, m.enc0L, Impl::Enc0LBase, (e.gw + 9) / 8, (e.gh + 9) / 8);
    }
    mark(3);
    for (unsigned l = 0; l < MLayers; ++l) {
        const auto [gx, gy] = e.blocksOf(l);
        if (e.flags) { e.dispatchChain(list, l, gx, gy, base + Impl::FrontSlot + UINT(FrontB.size()) * i, Impl::BackBase + UINT(BackB.size()) * i); continue; }
        const bool w2 = m.tubeW2.state && MScale[l] == 4 && gx * gy >= m.tubeW2Groups;
        e.dispatch(list, w2 ? m.tubeW2 : m.network[l], Impl::LayerBase + 7 * l, gx, gy);
    }
    mark(4);
    // L: the blocks with a pixel of the render size, one more in x on frames whose expansion shift is 2
    if (m.presetL) e.dispatch(list, m.dec0, Impl::Dec0Base + Impl::Dec0Slots * i, (e.rw + (e.frame & 1u) * 2u + 7) / 8, (e.rh + 7) / 8);
    else if (e.back) {}       // (the last layer's)
    else if (m.lanes64) { if (!(m.exact64 && m.turns)) e.dispatch(list, m.dec0, (m.exact64 ? base + Impl::Dec0XSlot : Impl::Dec0Base) + Impl::Dec0Slots * i, (e.gridW + 7) / 8, (e.gridH + 7) / 8); }
    else e.dispatch(list, m.dec0, Impl::Dec0Base + Impl::Dec0Slots * i, e.gw / 8, e.gh / 8);
    mark(5);
    const Pipeline& post = e.reconstruction();
    const UINT postTable = base + Impl::PostSlot + Impl::PostSlots * i;
    if (!m.turns) e.dispatch(list, post, postTable, (e.hw + 15) / 16, m.postRows(e.hh));
    mark(6);
    e.storeDown(list, base, b.output.resource, post, postTable);
    // every engine resource back to its resting state
    for (auto& [r, state] : e.now)
        if (state != e.rest.at(r)) e.barriers.push_back(transition(r, state, e.rest.at(r)));
    e.flush(list);
    mark(7);
    b.pending = true; b.lastUse = ++e.uses;
    e.recorded = e.current;
    e.parity = 1 - e.parity; ++e.frame;
}

// The front of an external network's frame (../runtime_m.inc recordFront): the parameters, the history's reset and the
// exposure and input stages, which write the caller's tokens. The engine's own resources are back in their resting
// states when this returns; the tokens are in COMMON and are not transitioned (hip_net_d3d12.h).
void MEngine::recordFront(ID3D12GraphicsCommandList* list, const FrameProfiler& profiler) {
    auto& e = *impl; auto& m = e.model;
    if (!e.external) throw std::runtime_error("recordFront needs an engine with an external network");
    if (!e.frameSet) throw std::runtime_error("setFrame before recording");
    if (e.recorded != SIZE_MAX) throw std::runtime_error("the previous recording was neither submitted nor discarded");
    if (e.frontDone) throw std::runtime_error("recordFront before recordBack");
    auto& b = e.bindings[e.current];
    const UINT base = Impl::BlockBase + b.block * Impl::BlockSlots;
    const unsigned i = e.parity;
    // a timestamp after the pending barriers, so each stage's waits count towards the stage before
    auto mark = [&](uint32_t boundary) { if (profiler.mark) { e.flush(list); profiler.mark(list, boundary, profiler.user); } };
    mark(0);
    e.now = e.rest;
    ID3D12DescriptorHeap* heaps[] = {e.heap.Get()};
    list->SetDescriptorHeaps(1, heaps);
    e.takeExposure(list);
    auto put = [&](ID3D12Resource* r, UINT64 offset, const void* data, size_t bytes) {
        e.use(r, D3D12_RESOURCE_STATE_COPY_DEST);
        e.values.put(r, offset, data, bytes);
    };
    put(e.enc0P.Get(), 0, &e.enc0, sizeof(e.enc0)); put(e.dec0P.Get(), 0, &e.dec0, sizeof(e.dec0));
    put(e.postP.Get(), 0, &e.post, sizeof(e.post)); put(e.downP.Get(), 0, &e.down, sizeof(e.down));
    put(e.expP.Get(), 0, &e.exposure, sizeof(e.exposure));
    if (m.turns) {
        const std::vector<UINT32> none(e.counters());
        put(e.rowsDone.Get(), 0, none.data(), none.size() * 4);
    }
    if (m.presetL) {
        // L's input stage block and expansion grids (as recordFrame); the network's own layers are external
        const int32_t lin[4] = {int32_t(e.gw), int32_t(e.gh), 2 ^ int32_t((e.frame & 1u) * 2u), 2};
        const int32_t lex[4] = {int32_t(e.gw), int32_t(e.gh), int32_t((e.frame & 1u) * 2u), 0};
        put(e.layerP.Get(), 512 * MLayers, lin, sizeof(lin)); put(e.layerP.Get(), 512 * (MLayers + 1), lex, sizeof(lex));
    }
    e.flush(list);
    e.values.record(list);
    D3D12_RESOURCE_BARRIER uav{}; uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    e.barriers.push_back(uav);
    mark(1);
    if (!m.ldr) {
        if (m.exp2)
            e.dispatch(list, m.exp2, base + Impl::Exp2Slot, e.exposure.blocksX, e.exposure.blocks / e.exposure.blocksX);
        else {
            e.dispatch(list, m.exp0, base + Impl::Exp0Slot, e.exposure.blocksX, e.exposure.blocks / e.exposure.blocksX);
            e.dispatch(list, m.exp1, Impl::Exp1Base, 1, 1);
        }
    }
    mark(2);
    if (m.presetL) {
        // L: the feature slots, then the block and merge in the plane layout, which write the network's tokens
        e.dispatch(list, m.enc0, base + Impl::Enc0Slot + 14 * i, (e.gw + 2 + 7) / 8, (e.gh + 2 + 7) / 8);
        e.dispatch(list, m.enc0Planes, Impl::Enc0LBase, (e.gw + 9) / 8, (e.gh + 9) / 8);
    } else
        e.dispatch(list, m.enc0Planes, base + Impl::Enc0Slot + 14 * i, ((e.gw + 2 + 7) / 8 + 1) / 2, ((e.gh + 2 + 7) / 8 + 1) / 2);
    for (auto& [r, state] : e.now)
        if (state != e.rest.at(r)) e.barriers.push_back(transition(r, state, e.rest.at(r)));
    e.flush(list);
    mark(3);
    e.frontDone = true;
}

// The back (../runtime_m.inc recordBack): the expansion (which reads the caller's head), the reconstruction and the
// downsample. Record and submit it only after the external network has finished; the head is in COMMON.
void MEngine::recordBack(ID3D12GraphicsCommandList* list, const FrameProfiler& profiler) {
    auto& e = *impl; auto& m = e.model;
    if (!e.external) throw std::runtime_error("recordBack needs an engine with an external network");
    if (!e.frontDone) throw std::runtime_error("recordFront before recordBack");
    auto& b = e.bindings[e.current];
    const UINT base = Impl::BlockBase + b.block * Impl::BlockSlots;
    const unsigned i = e.parity;
    // a timestamp after the pending barriers, so each stage's waits count towards the stage before
    auto mark = [&](uint32_t boundary) { if (profiler.mark) { e.flush(list); profiler.mark(list, boundary, profiler.user); } };
    mark(0);
    e.now = e.rest;
    ID3D12DescriptorHeap* heaps[] = {e.heap.Get()};
    list->SetDescriptorHeaps(1, heaps);
    // the external network wrote the head after the front retired on the CPU: this UAV barrier invalidates the caches
    // the expansion reads it through
    D3D12_RESOURCE_BARRIER uav{}; uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    list->ResourceBarrier(1, &uav);
    if (m.presetL) e.dispatch(list, m.dec0Planes, Impl::Dec0Base + Impl::Dec0Slots * i, (e.rw + (e.frame & 1u) * 2u + 7) / 8, (e.rh + 7) / 8);
    else e.dispatch(list, m.dec0Planes, Impl::Dec0Base + Impl::Dec0Slots * i, e.gw / 8, e.gh / 8);
    mark(1);
    const Pipeline& post = e.reconstruction();
    const UINT postTable = base + Impl::PostSlot + Impl::PostSlots * i;
    if (!m.turns) e.dispatch(list, post, postTable, (e.hw + 15) / 16, m.postRows(e.hh));
    mark(2);
    e.storeDown(list, base, b.output.resource, post, postTable);
    for (auto& [r, state] : e.now)
        if (state != e.rest.at(r)) e.barriers.push_back(transition(r, state, e.rest.at(r)));
    e.flush(list);
    mark(3);
    b.pending = true; b.lastUse = ++e.uses;
    e.recorded = e.current;
    e.parity = 1 - e.parity; ++e.frame;
    e.frontDone = false;
}

void MEngine::submitted(ID3D12Fence* fence, uint64_t value) {
    auto& e = *impl;
    if (e.recorded == SIZE_MAX) throw std::runtime_error("no recording to report");
    auto& b = e.bindings[e.recorded];
    b.pending = false; b.inFlight = true; b.fence = fence; b.value = fence ? value : e.uses;
    e.recorded = SIZE_MAX; e.frameSet = false;
}
void MEngine::discarded() {
    auto& e = *impl;
    if (e.recorded == SIZE_MAX) throw std::runtime_error("no recording to report");
    e.bindings[e.recorded].pending = false;
    e.recorded = SIZE_MAX; e.frameSet = false;
    // the history stays at the last submitted frame
    e.parity = 1 - e.parity; --e.frame;
    e.frontDone = false;
    e.prevJitter[0] = e.savedJitter[0]; e.prevJitter[1] = e.savedJitter[1];
}
bool MEngine::idle() const {
    auto& e = *impl;
    if (e.recorded != SIZE_MAX) return false;
    e.retire();
    return std::none_of(e.bindings.begin(), e.bindings.end(), [](const Impl::Bindings& b) { return b.inFlight; });
}
} // namespace d4r::dx
