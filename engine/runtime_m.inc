// Preset M runtime; included by runtime.cpp inside namespace d4r (it shares that file's Vulkan helpers).
// GCC treats an included file as a header and warns that these types use the including file's anonymous namespace.
#pragma GCC diagnostic ignored "-Wsubobject-linkage"
namespace {
using namespace m_detail;
// the reconstruction pixels per axis a workgroup of the fused reconstruction + downsample owns (postdown_m.comp OWN)
constexpr uint32_t MFusedOwn = 48;
struct Tex {
    const Device* device = nullptr;
    VkImage handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    ~Tex() {
        if (!device) return;
        if (view) vkDestroyImageView(device->handle, view, nullptr);
        if (handle) vkDestroyImage(device->handle, handle, nullptr);
        if (memory) vkFreeMemory(device->handle, memory, nullptr);
    }
    void create(const Device& d, uint32_t w, uint32_t h, VkFormat format) {
        device = &d;
        if (!w || !h || w > d.properties.limits.maxImageDimension2D || h > d.properties.limits.maxImageDimension2D)
            throw std::runtime_error("image dimensions exceed device limits");
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.imageType = VK_IMAGE_TYPE_2D; info.format = format; info.extent = {w, h, 1}; info.mipLevels = info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VKCHECK(vkCreateImage(d.handle, &info, nullptr, &handle));
        VkMemoryRequirements requirements; vkGetImageMemoryRequirements(d.handle, handle, &requirements);
        memory = d.allocate(requirements, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VKCHECK(vkBindImageMemory(d.handle, handle, memory, 0));
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = handle; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = format; vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VKCHECK(vkCreateImageView(d.handle, &vi, nullptr, &view));
    }
};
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
void bindRange(VkDevice device, VkDescriptorSet set, uint32_t binding, const Buffer& buffer, VkDeviceSize offset) {
    VkDescriptorBufferInfo info{buffer.handle, offset, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set; write.dstBinding = binding; write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; write.pBufferInfo = &info;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
}
} // namespace

// D4R_TRACE_STAGES=1 prints each stage before the driver compiles it; AMD's Windows driver (LLPC) crashes outright
// on some SPIR-V, so the last printed name is the one the compiler died on.
void traceStage(const std::string& file) {
    if (std::getenv("D4R_TRACE_STAGES") != nullptr) {
        std::fprintf(stderr, "d4r: stage %s\n", file.c_str());
        std::fflush(stderr);
    }
}
struct MModel::Impl {
    Device device;
    Rdna2Tuning rdna2;
    Buffer w8, w16;
    std::vector<char> bytes8, bytes16;   // until recordUpload
    bool dot2 = false;                   // the v_dot2 stages: the FP8 matrices widened (widenM) instead of w8
    bool llpc = false;                   // AMD's Windows driver: the v_dot2 stages' *_dot2_llpc.spv variants
    // a v_dot2 stage file: its LLPC variant on that driver when the model has one (MModel::llpcDot2)
    std::string dot2File(const std::string& dir, const std::string& stem) const {
        const std::string soft = dir + "/" + stem + "_llpc.spv";
        return llpc && exists(soft) ? soft : dir + "/" + stem + ".spv";
    }
    // the suffix of the v_dot2 stages' files: "_tok8" for preset M's int8 stages (Rdna2Tuning::tok8; never on LLPC, which
    // does not load that file and keeps the plain stages of the same model)
    std::string dot2Suffix() const { return !dot2 ? "" : rdna2.tok8 ? "_tok8" : "_dot2"; }
    // a cooperative-matrix stage file: on AMD's Windows driver the model's <stem>_llpc.spv (the module through
    // SPIRV-Tools' -O, compile_m.py), which that driver compiles where it crashes on glslang's module
    std::string matrixFile(const std::string& dir, const std::string& stem) const {
        return llpc && matrixLlpc ? dir + "/" + stem + "_llpc.spv" : dir + "/" + stem + ".spv";
    }
    // the exact FP8 build's layers for a 64-lane wave (layer_m64.comp, <stem>_w64.spv): the same values, faster on RDNA4.
    // They read the activation's table, the last 64 KiB of the FP8 weights, through a binding of their own.
    static constexpr VkDeviceSize GeluTable = 65536;
    bool wave64 = false;
    // the same shaders in f32, without NVIDIA's binary16 roundings between the products (M_FAST, <stem>_w64f.spv), and M's
    // input and expansion stages written for that wave (front_m64.comp): only on request, [DLSS] Speed = fast
    // (D4R_ENGINE_M_FAST=1), where the model has them and [Kernels] PreferAccuracy is off. The default is exact.
    bool fast = false;
    std::string layerFile(const std::string& dir, const std::string& stem) const {
        return wave64 ? dir + "/" + stem + (fast ? "_w64f.spv" : "_w64.spv") : matrixFile(dir, stem);
    }
    bool matrixLlpc = false;             // AMD's Windows driver and the model has every matrix stage's _llpc.spv
    bool wide = false;                   // f16 matrices, no FP8 (RDNA3): plain f16 weights, and only the stages around a vkhip network
    // the matrices' buffer and the byte offset of the FP8 matrix at o in it
    const Buffer& weights() const { return dot2 || wide ? w16x : w8; }
    VkDeviceSize weightsAt(uint32_t o) const { return dot2 || wide ? VkDeviceSize(o) * 2 : o; }
    Buffer w16x;                         // dot2: the widened matrices
    uint32_t enc0[3]{}, dec0[2]{};
    std::array<std::array<uint32_t, 74>, MLayers> layers{};
    std::array<Pipeline, MLayers> network;      // one per layer (five distinct shaders); createNetwork
    // the fast layers' shaders wait for the layer before themselves, window by window (flow64.glsl): no barrier between them
    bool chained = false;
    // the fast set's reconstruction and downsample take turns, without a barrier (rows64.glsl)
    bool turns = false;
    std::string directory;
    VkPipelineCache cache = VK_NULL_HANDLE;
    std::once_flag networkOnce;
    Pipeline input, expand, post, postQuality, postCompact, down, downRgb10, downR11;
    Pipeline inputFeatures;                    // optional RDNA4 L split feature/embedding boundary
    Pipeline inputPlanes, expandPlanes;         // token buffers in NGX's plane layout, for an external (HIP) network
    Pipeline downRgba8, downRgba32, downBgra8, downE5;   // wide: f32 stores; downRgb10 and downR11 are the same there
    // the final store for a borrowed output of this format; null when none is packaged
    const Pipeline* downFor(VkFormat format) const {
        const Pipeline* p = format == VK_FORMAT_R16G16B16A16_SFLOAT ? &down : format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ? &downRgb10 :
            format == VK_FORMAT_R8G8B8A8_UNORM ? &downRgba8 : format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ? &downR11 :
            format == VK_FORMAT_R32G32B32A32_SFLOAT ? &downRgba32 : nullptr;
        return p && p->handle ? p : nullptr;
    }
    // wide's copy path: the store and the layout whose bits a raw copy puts into a destination of this format (a blit
    // narrows to half; K's Model::Impl::ownStoreFor). Other stage sets: none, the half image and a blit.
    struct OwnStore { const Pipeline* store; VkFormat image; };
    OwnStore ownStoreFor(VkFormat format) const {
        if (!wide) return {nullptr, VK_FORMAT_UNDEFINED};
        if (format == VK_FORMAT_B8G8R8A8_UNORM) return {&downBgra8, VK_FORMAT_R8G8B8A8_UNORM};
        if (format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) return {&downE5, VK_FORMAT_R32_UINT};
        const Pipeline* const p = downFor(format);
        return {p, p ? format : VK_FORMAT_UNDEFINED};
    }
    // wide: the reconstruction and the downsample as one stage (postdown_m.comp), one per final store (the same store
    // as `store`) and tier: [0] the base tier, [1] the quality tiers up to the compact one's ratio (render / reconstruction
    // <= 9/20); null when the model has none (the two stages then run) or D4R_ENGINE_M_FUSED=0
    enum FusedStore { FusedHalf, FusedRgb10, FusedRgba8, FusedR11, FusedRgba32, FusedBgra8, FusedE5, FusedStores };
    std::array<std::array<Pipeline, FusedStores>, 2> fused;
    const Pipeline* fusedFor(const Pipeline* store, unsigned tier) const {
        const int k = store == &down ? FusedHalf : store == &downRgb10 ? FusedRgb10 : store == &downRgba8 ? FusedRgba8 :
            store == &downR11 ? FusedR11 : store == &downRgba32 ? FusedRgba32 : store == &downBgra8 ? FusedBgra8 :
            store == &downE5 ? FusedE5 : -1;
        return k >= 0 && fused[tier][k].handle ? &fused[tier][k] : nullptr;
    }
    std::array<Pipeline, 2> mergeDot2;          // dot2: the encoders' patch merges (merge_m_dot2.comp), after enc1, enc2
    Pipeline mergeL;                            // dot2, preset L: the input stage's patch merge, after the stage
    bool planes = false;
    std::array<Pipeline, 2> exposure;
    bool uploaded = false, ldr = false;
    // preset L (offsets.bin D4RL0002, L_NOTES.md): the input and expansion stages are layer_m.comp's KIND 3 and 4
    // (dot2: layer_l_dot2.comp's),
    // with their own layer offset blocks; constants: change scale and gain, sigma, rho, the first gate's gain
    bool presetL = false, dynamicResolution = false;
    bool displayMotion = false;     // D4RM0005, L's dot2: the input stage and post_m read display-resolution motion (binding 12)
    bool qvInt8 = false;            // D4RM0006: layer_m_dot2's q and v matrices are int8 (widenM)
    bool stageInt8 = false;         // D4RM0007: the expansion stage's and the decoders' expansion matrices are int8
    bool halfRgb10 = false;         // the half-resolution history is RGB10A2 (post_m_dot2.spv), else RGBA32F
    std::array<uint32_t, 74> lEnc0{}, lDec0{};
    uint32_t dither16 = 0;
    float lConst[5]{};
    Impl(VkPhysicalDevice physical, VkDevice dev) : device(physical, dev) {}
    // The network layers (and dot2's merges), on first use by an engine that runs them: one with an external network
    // (HIP, vkhip) never does, and AMD's Windows driver crashes compiling the FP8 cooperative-matrix layers.
    void createNetwork() {
        std::call_once(networkOnce, [this] {
            const auto b = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            const std::string variant = dot2Suffix();
            const VkDevice dev = device.handle;
            for (unsigned i = 0; i < MLayers; ++i) {
                const std::string file = dot2 ? dot2File(directory, MShader[i] + variant) :
                    chained ? directory + "/" + MShader[i] + "_w64c.spv" : layerFile(directory, MShader[i]);
                traceStage(file);
                std::vector<VkDescriptorType> types(wave64 ? 8 : 7, b);
                network[i].create(dev, file, types, wave64 ? 64 : 32, cache, rdna2.pipelineFlags());
            }
            if (dot2)
                for (unsigned i = 0; i < 2; ++i)
                    mergeDot2[i].create(dev, directory + "/m_merge" + std::to_string(i + 1) + variant + ".spv", {b,b,b,b,b}, 32, cache, rdna2.pipelineFlags());
        });
    }
    // The front and expansion stages of the internal (Vulkan) network. An engine with an external network never
    // dispatches them (the plane-layout stages take their place), and AMD's Windows driver crashes compiling the
    // FP8 cooperative-matrix variants, so they are built only on first use by an engine that runs them. The
    // constructor records the files and descriptor types here; MEngine calls this before its first frame.
    struct FrontStages {
        std::string merge, mergePlanes, features, input, expand;
        bool llpcMissing = false; // AMD's Windows driver without the model's *_dot2_llpc.spv (MModel::llpcDot2)
        std::vector<VkDescriptorType> inTypes, exTypes;
    } front;
    std::once_flag frontOnce;
    void createFrontStages() {
        if (front.llpcMissing)
            throw std::runtime_error("AMD's Windows driver needs the model's LLPC v_dot2 stages (*_dot2_llpc.spv; it "
                                     "crashes on the FP8 cooperative-matrix network): rebuild it with the current compile_m.py");
        std::call_once(frontOnce, [this] {
            const auto b = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            const VkDevice dev = device.handle;
            if (!front.merge.empty()) { traceStage(front.merge); mergeL.create(dev, front.merge, {b,b,b,b,b}, 32, cache, rdna2.pipelineFlags()); }
            if (!front.features.empty()) { traceStage(front.features); inputFeatures.create(dev, front.features, front.inTypes, 32, cache); }
            const uint32_t wave = (presetL && wave64) || fast ? 64 : 32;
            traceStage(front.input); input.create(dev, front.input, front.inTypes, wave, cache, rdna2.pipelineFlags());
            traceStage(front.expand); expand.create(dev, front.expand, front.exTypes, wave, cache, rdna2.pipelineFlags());
        });
    }
    // the patch merge that writes the external network's token buffer in NGX's plane layout (preset L's dot2
    // stages: the input stage leaves the tokens to the merge, so an external dot2 engine needs this instead of
    // mergeL, which writes them token-major for the internal dot2 network)
    Pipeline mergePlanes;
    std::once_flag mergePlanesOnce;
    void createMergePlanes() {
        std::call_once(mergePlanesOnce, [this] {
            if (front.mergePlanes.empty()) return;
            const auto b = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            traceStage(front.mergePlanes); mergePlanes.create(device.handle, front.mergePlanes, {b,b,b,b,b}, 32, cache);
        });
    }
};
// FP8 codes as binary16, all of them exact (fp8_soft.glsl's e4m3Value)
static std::vector<char> widenFp8(const std::vector<char>& b8) {
    std::vector<char> out(b8.size() * 2);
    for (size_t i = 0; i < b8.size(); ++i) {
        const uint8_t c = uint8_t(b8[i]);
        const uint32_t magnitude = c & 0x7fu;
        const bool nan = magnitude == 0x7fu;
        // the magnitude bits shifted into binary16's give the value times 2^-8: exponent and mantissa each add 8
        uint32_t half;
        if (nan) half = 0x7e00u;
        else if (!magnitude) half = 0u;
        else {
            const uint32_t e = magnitude >> 3, frac = magnitude & 7u;
            double v = e ? (8 + frac) * std::ldexp(1.0, int(e) - 10) : frac * std::ldexp(1.0, -9);
            int ex = 0; const double f = std::frexp(v, &ex);   // v = f * 2^ex, f in [0.5, 1)
            half = uint32_t(ex - 1 + 15) << 10 | (uint32_t(f * 2048.0) & 0x3ffu);
        }
        const uint16_t bits = uint16_t(half | ((c & 0x80u) << 8));
        std::memcpy(out.data() + i * 2, &bits, 2);
    }
    return out;
}
// front_m64.comp's matrices, in place: 256-byte tiles [n16][k16], tile (k, n) at k NT + n, from the row-major [K][N]
// ones. The embedding's (K 128, four pixels of 32 slots) keeps the 20 slots a pixel that are not always zero
// (enc0_features.glsl): the features' order in gather64.glsl.
static void tileFront(std::vector<char>& b8, size_t embed, size_t expand) {
    static const uint8_t slots[20] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29};
    const auto tile = [&](size_t at, size_t K, size_t N, size_t kept, const auto& row) {
        if (at + K * N > b8.size()) throw std::runtime_error("M weights out of range");
        std::vector<char> t(kept * N);
        for (size_t k = 0; k < kept; ++k)
            for (size_t n = 0; n < N; ++n)
                t[(k / 16 * (N / 16) + n / 16) * 256 + n % 16 * 16 + k % 16] = b8[at + row(k) * N + n];
        std::memcpy(b8.data() + at, t.data(), t.size());
    };
    tile(embed, 128, 64, 80, [](size_t k) { return k / 20 * 32 + slots[k % 20]; });
    tile(expand, 64, 80, 64, [](size_t k) { return k; });
}
// m_tok8_ranges.txt: lines "key layer count values..." (m_shared.h foldTok8)
static std::map<std::string, std::vector<double>> readRanges(const std::string& file) {
    const auto text = read(file);
    std::istringstream in(std::string(text.begin(), text.end()));
    std::map<std::string, std::vector<double>> table;
    std::string key;
    unsigned layer = 0;
    size_t count = 0;
    while (in >> key) {
        if (!(in >> layer >> count) || !count || count > 1024) throw std::runtime_error("invalid " + file);
        auto& values = table[key + " " + std::to_string(layer)];
        values.resize(count);
        for (double& v : values)     // the ranges are divided by; the statistics ("mean.", "rms.") may be 0
            if (!(in >> v) || !(v > 0 || key.find('.') != std::string::npos)) throw std::runtime_error("invalid " + file);
    }
    return table;
}
MModel::MModel(VkPhysicalDevice physical, VkDevice device, const std::string& directory, VkPipelineCache cache, bool dot2, bool wide)
    : impl(std::make_unique<Impl>(physical, device)) {
    auto& m = *impl;
    m.wide = wide;
    if (const char* force = std::getenv("D4R_ENGINE_M_NETWORK")) {
        if (!std::strcmp(force, "dot2")) dot2 = true;
        else if (!std::strcmp(force, "matrix")) dot2 = false;
    }
    if (wide && dot2) throw std::runtime_error("the v_dot2 and f16 stage sets are exclusive");
    m.dot2 = dot2;
    m.llpc = driverId(physical) == VK_DRIVER_ID_AMD_PROPRIETARY;
    if (m.dot2 && !m.llpc) m.rdna2 = Rdna2Tuning::load(physical, directory);   // (LLPC's *_dot2_llpc.spv are the plain dot2 stages)
    m.ldr = exists(directory + "/ldr");     // the stages were compiled for a game without the HDR flag: no exposure
    auto head = read(directory + "/offsets.bin");
    m.presetL = head.size() >= 8 && (!std::memcmp(head.data(), "D4RL0002", 8) || !std::memcmp(head.data(), "D4RL0001", 8));
    // D4RM0006: D4RM0005 plus the dot2 layers' int8 Q and V
    // D4RM0007: D4RM0006 plus the int8 expansion stage and decoder expansions
    m.stageInt8 = head.size() >= 8 && !std::memcmp(head.data(), "D4RM0007", 8);
    m.qvInt8 = m.stageInt8 || (head.size() >= 8 && !std::memcmp(head.data(), "D4RM0006", 8));
    m.displayMotion = m.qvInt8 || (head.size() >= 8 && !std::memcmp(head.data(), "D4RM0005", 8));
    m.dynamicResolution = head.size() >= 8 && (m.displayMotion || !std::memcmp(head.data(), "D4RM0004", 8) ||
                                               !std::memcmp(head.data(), "D4RL0002", 8));
    const size_t expect = m.presetL ? 40 + (MLayers + 2) * 74 * 4 : 16 + 5 * 4 + MLayers * 74 * 4;
    if (head.size() != expect || (!m.presetL && !m.dynamicResolution && std::memcmp(head.data(), "D4RM0003", 8))) throw std::runtime_error("incompatible M/L model metadata");
    uint32_t n8 = 0, n16 = 0;
    std::memcpy(&n8, head.data() + 8, 4); std::memcpy(&n16, head.data() + 12, 4);
    auto b8 = read(directory + "/weights8.bin"), b16 = read(directory + "/weights16.bin");
    if (b8.size() != n8 || b16.size() != n16 || n16 % 64) throw std::runtime_error("invalid M model sizes");
    auto inside = [&](uint32_t off8, uint32_t off16) { if (off8 >= n8 || off16 >= n16 || off8 % 64 || off16 % 64) throw std::runtime_error("invalid M model offsets"); };
    if (m.presetL) {
        // the input stage's block, the ten layers, the expansion stage's block
        std::memcpy(&m.dither16, head.data() + 16, 4); std::memcpy(m.lConst, head.data() + 20, sizeof(m.lConst));
        std::memcpy(m.lEnc0.data(), head.data() + 40, sizeof(m.lEnc0));
        std::memcpy(m.layers.data(), head.data() + 40 + sizeof(m.lEnc0), sizeof(m.layers));
        std::memcpy(m.lDec0.data(), head.data() + 40 + sizeof(m.lEnc0) + sizeof(m.layers), sizeof(m.lDec0));
        inside(m.lEnc0[0], m.lEnc0[1]); inside(m.lDec0[0], m.lDec0[1]); inside(0, m.dither16);
        for (float c : m.lConst) if (!(c > 0.f && c < 100.f)) throw std::runtime_error("invalid L model constants");
    } else {
        std::memcpy(m.enc0, head.data() + 16, 12); std::memcpy(m.dec0, head.data() + 28, 8);
        std::memcpy(m.layers.data(), head.data() + 36, sizeof(m.layers));
        inside(m.enc0[0], m.enc0[1]); inside(m.dec0[0], m.dec0[1]); inside(0, m.enc0[2]);
    }
    for (auto& l : m.layers) inside(l[0], l[1]);
    // AMD's Windows driver (LLPC) crashes compiling the FP8 cooperative-matrix preset-L stages as glslang writes
    // them - including the plane-layout ones an external (vkhip/HIP) network needs. A model with every matrix
    // stage's <stem>_llpc.spv (SPIRV-Tools' -O, which that driver compiles) keeps the matrix stages there; an older
    // one takes the model's dot2 stages (no cooperative matrices, f16 pair products emulated) whenever the package
    // has the dot2 plane stages. Every other driver, RADV included, keeps the matrix stages, byte-identical.
    if (!m.dot2 && m.presetL && m.llpc) {
        m.matrixLlpc = true;
        for (const char* stem : {"enc0_l", "dec0_l", "enc0_l_planes", "dec0_l_planes"})
            m.matrixLlpc = m.matrixLlpc && exists(directory + "/" + stem + "_llpc.spv");
        for (unsigned i = 0; i < MLayers; ++i)
            m.matrixLlpc = m.matrixLlpc && exists(directory + "/" + MShader[i] + "_llpc.spv");
        if (m.matrixLlpc)
            std::fprintf(stderr, "d4r: preset L on AMD's Windows driver: the matrix stages' LLPC builds\n");
    }
    if (!m.dot2 && m.presetL && !m.matrixLlpc) {
        if (driverId(physical) == VK_DRIVER_ID_AMD_PROPRIETARY && exists(directory + "/enc0_l_planes_dot2.spv") &&
            exists(directory + "/dec0_l_planes_dot2.spv") && exists(directory + "/merge_l_dot2_planes.spv")) {
            dot2 = m.dot2 = true;
            std::fprintf(stderr, "d4r: preset L on AMD's Windows driver: the dot2 stages (LLPC crashes compiling the FP8 cooperative-matrix stages)\n");
        }
    }
    const std::string dot2Probe = m.presetL ? "/enc0_l_dot2.spv" : "/m_enc1_dot2.spv";
    if (m.dot2 && !exists(directory + dot2Probe))
        throw std::runtime_error("the model has no stages for GPUs without cooperative matrices (" + directory +
                                 dot2Probe + "): rebuild it with the current compile_m.py");
    // preset L's dot2 stages read display-resolution motion as M's do (post_l_dot2 binding 12); its matrix stages do not
    if (m.dot2 && m.presetL) m.displayMotion = true;
    // (post_*_wide: packages older than that have stages for untransposed weights)
    if (m.wide && (!exists(directory + (m.presetL ? "/enc0_l_gather.spv" : "/enc0_m_planes_wide.spv")) || !exists(directory + "/hipnet.bin") ||
                   !exists(directory + (m.presetL ? "/post_l_wide.spv" : "/post_m_wide.spv")) ||
                   (m.presetL && !exists(directory + "/enc0l_weights.bin"))))
        throw std::runtime_error("the model has no f16 stages and HIP network: rebuild it with compile_m.py --hip");
    // wide L's stages have M's bindings: their matrices run in the native kernels, the noise is L's dither table
    if (m.wide && m.presetL) m.enc0[2] = m.dither16;
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    m.w16.create(m.device, b16.size(), usage);
    m.bytes16 = b16;
    if (m.wide) {
        m.bytes8 = widenFp8(b8);
        // the input and expansion stages' matrices transposed: a B operand's 16 K values contiguous (enc0_m.comp, dec0_m.comp WIDE)
        if (!m.presetL) {
            const auto transpose = [&](size_t at, size_t K, size_t N) {
                if (at + K * N * 2 > m.bytes8.size()) throw std::runtime_error("M weights out of range");
                std::vector<char> t(K * N * 2);
                for (size_t k = 0; k < K; ++k) for (size_t n = 0; n < N; ++n) std::memcpy(t.data() + (n * K + k) * 2, m.bytes8.data() + at + (k * N + n) * 2, 2);
                std::memcpy(m.bytes8.data() + at, t.data(), t.size());
            };
            transpose(size_t(m.enc0[0]) * 2, 128, 64);
            transpose(size_t(m.dec0[0]) * 2, 64, 80);
        }
        m.w16x.create(m.device, m.bytes8.size(), usage);
    }
    else if (m.dot2) {
        m.bytes8 = m.presetL ? widenM(b8, m.layers, m.enc0, m.dec0, true, true, &m.lEnc0, &m.lDec0, true)
                             : widenM(b8, m.layers, m.enc0, m.dec0, m.qvInt8, m.stageInt8, nullptr, nullptr, true);
        if (m.rdna2.tok8) {
            if (m.presetL || !m.stageInt8) throw std::runtime_error("tok8 stages need a D4RM0007 model: build the models again");
            foldTok8(m.bytes8, m.bytes16, b8, m.layers, m.enc0, m.dec0, readRanges(directory + "/m_tok8_ranges.txt"));
        }
        else foldRdna2Weights(m.bytes8, m.bytes16, b8, m.layers, m.rdna2.fixedRanges ? &m.rdna2.ranges : nullptr, &m.lEnc0, &m.lDec0,
                         m.presetL && m.rdna2.foldedOuter);
        m.w16x.create(m.device, m.bytes8.size(), usage);
    }
    else { m.w8.create(m.device, b8.size(), usage); m.bytes8 = b8; }
    const auto b = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, t = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, s = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const std::string variant = m.dot2Suffix();
    m.directory = directory; m.cache = cache;
    // preset L's input stage merges its pixel-resolution output into the network's tokens as a stage of its own
    // layer_m.comp's L stages: bindings 0-6 of a layer, then the stage's own (layer_m.comp KIND 3 and 4)
    std::vector<VkDescriptorType> lIn{b,b,b,b,b,b,b,b,t,t,t,t,t,t,s,s,s,b}, lEx{b,b,b,b,b,b,b,b,s,s,s,s};
    if (!m.dot2 && !m.wide && !m.llpc && n8 > Impl::GeluTable && wave64Matrices(physical)) {
        // D4R_ENGINE_M_LAYER_WAVE=32: the 32-lane layers all the same
        const char* wave = std::getenv("D4R_ENGINE_M_LAYER_WAVE");
        m.wave64 = !wave || std::strcmp(wave, "32");
        for (unsigned i = 0; i < MLayers; ++i) m.wave64 = m.wave64 && exists(directory + "/" + MShader[i] + "_w64.spv");
        if (m.presetL)
            for (const char* stem : {"enc0_l", "dec0_l", "enc0_l_planes", "dec0_l_planes"})
                m.wave64 = m.wave64 && exists(directory + "/" + stem + "_w64.spv");
        if (m.wave64) { lIn.push_back(b); lEx.push_back(b); }   // the activation's table
        const auto set = [](const char* name) { const char* v = std::getenv(name); return v && *v && std::strcmp(v, "0"); };
        m.fast = m.wave64 && set("D4R_ENGINE_M_FAST") && !set("D4R_PREFER_ACCURACY");
        for (unsigned i = 0; i < MLayers; ++i) m.fast = m.fast && exists(directory + "/" + MShader[i] + "_w64f.spv");
        const std::string l = m.presetL ? "l" : "m";
        for (const std::string& stem : {"enc0_" + l, "dec0_" + l, "enc0_" + l + "_planes", "dec0_" + l + "_planes", "post_" + l,
                                        "post_" + l + "_q", "post_" + l + "_c", std::string("down_m"), std::string("down_m_rgb10"), std::string("down_m_r11g11b10")})
            m.fast = m.fast && exists(directory + "/" + stem + "_w64f.spv");
        // D4R_ENGINE_M_CHAIN=0: the barriers all the same
        const char* chain = std::getenv("D4R_ENGINE_M_CHAIN");
        m.chained = m.fast && !(chain && !std::strcmp(chain, "0"));
        for (unsigned i = 0; i < MLayers; ++i) m.chained = m.chained && exists(directory + "/" + MShader[i] + "_w64c.spv");
        m.turns = m.chained && hasDispatchBase();
        for (const std::string& stem : {"post_" + l, "post_" + l + "_q", "post_" + l + "_c", std::string("down_m"), std::string("down_m_rgb10"), std::string("down_m_r11g11b10")})
            m.turns = m.turns && exists(directory + "/" + stem + "_w64c.spv");
        if (m.fast && !m.presetL) tileFront(m.bytes8, m.enc0[0], m.dec0[0]);
    }
    const std::string in = m.presetL ? "enc0_l" : "enc0_m", ex = m.presetL ? "dec0_l" : "dec0_m", po = m.presetL ? "post_l" : "post_m";
    auto inTypes = m.presetL ? lIn : std::vector<VkDescriptorType>{b,t,t,t,t,t,t,s,s,s,b,b,b,b};
    const bool splitFeatures = m.presetL && !m.dot2 && exists(directory + "/enc_features_l.spv");
    if (splitFeatures) inTypes.push_back(b);
    const auto exTypes = m.presetL ? lEx : std::vector<VkDescriptorType>{b,t,t,s,s,s,s,b,b,b};
    m.front.merge = m.dot2 && m.presetL ? directory + "/merge_l_dot2.spv" : "";
    m.front.features = splitFeatures ? directory + "/enc_features_l.spv" : "";
    // preset L's input and expansion stages are layers as well; M's are stages of their own
    const auto stageFile = [&](const std::string& stem) { return m.presetL || m.fast ? m.layerFile(directory, stem) : m.matrixFile(directory, stem); };
    const uint32_t stageWave = (m.presetL && m.wave64) || m.fast ? 64 : 32;
    m.front.input = m.dot2 ? m.dot2File(directory, in + variant) : stageFile(in);
    m.front.expand = m.dot2 ? m.dot2File(directory, ex + variant) : stageFile(ex);
    // LLPC rejects the v_dot2 stages' capability at module creation and crashes on the matrix ones: refuse here,
    // naming the files, rather than in the driver
    if (m.llpc && m.dot2 && !llpcDot2(physical, directory))
        m.front.llpcMissing = true;
    m.front.inTypes = inTypes; m.front.exTypes = exTypes;
    if (m.wide && m.presetL) {
        // wide preset L: its native input and expansion stages run in vkhip; these gather their features and turn the
        // expansion's blocks into the reconstruction's inputs (enc0_l_gather.comp, dec0_l_head_wide.comp)
        m.planes = true;
        traceStage(directory + "/enc0_l_gather.spv");
        m.inputPlanes.create(device, directory + "/enc0_l_gather.spv", {b,t,t,t,t,t,t,s,s,s,b,b,b,b}, 32, cache);
        traceStage(directory + "/dec0_l_head.spv");
        m.expandPlanes.create(device, directory + "/dec0_l_head.spv", {b,t,t,s,s,s,s,b,b,b}, 32, cache);
    } else if (m.wide) {
        if ((m.planes = exists(directory + "/" + in + "_planes_wide.spv") && exists(directory + "/" + ex + "_planes_wide.spv"))) {
            traceStage(directory + "/" + in + "_planes_wide.spv");
            m.inputPlanes.create(device, directory + "/" + in + "_planes_wide.spv", inTypes, 32, cache);
            traceStage(directory + "/" + ex + "_planes_wide.spv");
            m.expandPlanes.create(device, directory + "/" + ex + "_planes_wide.spv", exTypes, 32, cache);
        }
    } else if ((m.planes = !m.rdna2.foldedOuter && exists(directory + "/" + in + "_planes" + variant + ".spv") && exists(directory + "/" + ex + "_planes" + variant + ".spv"))) {
        const std::string inPlanes = m.dot2 ? directory + "/" + in + "_planes" + variant + ".spv" : stageFile(in + "_planes");
        const std::string exPlanes = m.dot2 ? directory + "/" + ex + "_planes" + variant + ".spv" : stageFile(ex + "_planes");
        traceStage(inPlanes);
        m.inputPlanes.create(device, inPlanes, inTypes, stageWave, cache);
        traceStage(exPlanes);
        m.expandPlanes.create(device, exPlanes, exTypes, stageWave, cache);
        if (m.dot2 && m.presetL && exists(directory + "/merge_l_dot2_planes.spv"))
            m.front.mergePlanes = directory + "/merge_l_dot2_planes.spv";
    }
    // the reconstruction, downsample and exposure stages: the reconstruction as wave32 with the dot2 stages (RDNA2, Steam
    // Deck: 1362 -> 1252 us at 720p; the downsample was slower as wave32) and the wide stages, where the downsample is
    // wave32 too (RDNA3, the reconstruction 0.09 ms at 1080p, 0.21 ms at 1440p), the rest wave64. D4R_ENGINE_M_STAGE_WAVE=32|64
    // forces one size for all of them; they use no subgroup operations, so the outputs are identical.
    const char* waveEnv = std::getenv("D4R_ENGINE_M_STAGE_WAVE");
    const uint32_t forced = waveEnv && !std::strcmp(waveEnv, "32") ? 32 : waveEnv && !std::strcmp(waveEnv, "64") ? 64 : 0;
    const uint32_t wave = forced ? forced : 64, postWave = forced ? forced : m.dot2 || m.wide ? 32 : 64;
    const uint32_t downWave = forced ? forced : m.wide ? 32 : 64;
    auto postTypes = std::vector<VkDescriptorType>{b,t,t,t,t,t,t,t,t,s,s,b};
    if (m.displayMotion) postTypes.push_back(t);    // the game's motion texture
    // the dot2 models' reconstruction writes its half-resolution mean as RGB10A2 (post_m.comp HALF_RGB10)
    // and the wide models', the format of NGX's surface (CUDA format 80), where the CUDA backend's kernels only have an
    // RGBA32F array to hold its codes: at 1080p 0.09 ms (M) and 0.11 ms (L) faster to write and filter
    // (RDNA4's fast set, 1080p -> 4K: the input stage 316 -> 217 us, which samples it four times a pixel)
    const std::string pv = m.dot2 ? variant : m.wide ? "_wide" : m.fast ? "_w64f" : "";
    m.halfRgb10 = !pv.empty() && exists(directory + "/" + po + pv + ".spv");
    const std::string postSuffix = m.halfRgb10 ? pv : "";
    const std::string postFile = m.turns ? "_w64c" : postSuffix;
    const VkPipelineCreateFlags turnFlags = m.turns ? VK_PIPELINE_CREATE_DISPATCH_BASE_BIT : 0;
    traceStage(directory + "/" + po + postFile + ".spv");
    m.post.create(device, directory + "/" + po + postFile + ".spv", postTypes, postWave, cache, turnFlags);
    traceStage(directory + "/" + po + "_q" + postFile + ".spv");
    m.postQuality.create(device, directory + "/" + po + "_q" + postFile + ".spv", postTypes, postWave, cache, turnFlags);
    if (exists(directory + "/" + po + "_c" + postFile + ".spv")) {
        traceStage(directory + "/" + po + "_c" + postFile + ".spv");
        m.postCompact.create(device, directory + "/" + po + "_c" + postFile + ".spv", postTypes, postWave, cache, turnFlags);
    }
    // the dot2 models' downsample builds split its horizontal pass finer (down_m.comp SEG)
    const std::string down = m.dot2 && exists(directory + "/down_m_dot2.spv") ? "_dot2" : m.turns ? "_w64c" : m.fast ? "_w64f" : "";
    traceStage(directory + "/down_m" + down + ".spv");
    m.down.create(device, directory + "/down_m" + down + ".spv", {b,t,s,b}, downWave, cache, turnFlags);
    if (m.wide) {
        // the wide models' final stores, one per borrowed output format (downFor, ownStoreFor)
        const std::pair<Pipeline*, const char*> stores[] = {{&m.downRgb10, "rgb10"}, {&m.downRgba8, "rgba8"}, {&m.downR11, "r11g11b10"},
            {&m.downRgba32, "rgba32f"}, {&m.downBgra8, "bgra8"}, {&m.downE5, "e5b9g9r9"}};
        for (const auto& [pipeline, name] : stores) {
            traceStage(directory + "/down_m_wide_" + name + ".spv");
            pipeline->create(device, directory + "/down_m_wide_" + name + ".spv", {b,t,s,b}, downWave, cache);
        }
    } else {
        if (exists(directory + "/down_m_rgb10" + down + ".spv")) {
            traceStage(directory + "/down_m_rgb10" + down + ".spv");
            m.downRgb10.create(device, directory + "/down_m_rgb10" + down + ".spv", {b,t,s,b}, wave, cache, turnFlags);
        }
        if (exists(directory + "/down_m_r11g11b10" + down + ".spv")) {
            traceStage(directory + "/down_m_r11g11b10" + down + ".spv");
            m.downR11.create(device, directory + "/down_m_r11g11b10" + down + ".spv", {b,t,s,b}, wave, cache, turnFlags);
        }
    }
    if (m.wide || m.dot2) {
        // the base tier's reconstruction and downsample in one dispatch: the post stage's bindings (12, the game's motion
        // texture, always bound), 13 the downsample's parameters, 14 the output (wide: f16; dot2: HALF_RGB10/rgba16f halves)
        const char* fusedEnv = std::getenv("D4R_ENGINE_M_FUSED");
        const std::vector<VkDescriptorType> fusedTypes{b,t,t,t,t,t,t,t,t,s,s,b,t,b,s};
        static const char* const fusedNames[MModel::Impl::FusedStores] = {"", "_rgb10", "_rgba8", "_r11g11b10", "_rgba32f", "_bgra8", "_e5b9g9r9"};
        for (unsigned tier = 0; tier < 2 && !(fusedEnv && !std::strcmp(fusedEnv, "0")); ++tier) {
            const std::string stem = directory + "/postdown_" + (m.presetL ? "l" : "m") + (tier ? "_q" : "") + (m.wide ? "_wide" : variant);
            if (!exists(stem + ".spv")) continue;
            for (unsigned k = 0; k < MModel::Impl::FusedStores; ++k) {
                if (!exists(stem + fusedNames[k] + ".spv")) continue;
                traceStage(stem + fusedNames[k] + ".spv");
                m.fused[tier][k].create(device, stem + fusedNames[k] + ".spv", fusedTypes, postWave, cache);
            }
        }
    }
    traceStage(directory + "/exposure_m0.spv");
    m.exposure[0].create(device, directory + "/exposure_m0.spv", {b,t,b}, wave, cache);
    traceStage(directory + "/exposure_m1.spv");
    m.exposure[1].create(device, directory + "/exposure_m1.spv", {b,b,b,b,b,b}, wave, cache);
}
MModel::~MModel() = default;
bool MModel::llpcDriver(VkPhysicalDevice physical) { return driverId(physical) == VK_DRIVER_ID_AMD_PROPRIETARY; }
bool MModel::llpcDot2(VkPhysicalDevice physical, const std::string& directory) {
    if (!llpcDriver(physical)) return false;
    const auto head = read(directory + "/offsets.bin");
    const bool presetL = head.size() >= 4 && !std::memcmp(head.data(), "D4RL", 4);
    const char* front[2] = {presetL ? "enc0_l_dot2_llpc.spv" : "enc0_m_dot2_llpc.spv",
                            presetL ? "dec0_l_dot2_llpc.spv" : "dec0_m_dot2_llpc.spv"};
    for (const char* f : front)
        if (!exists(directory + "/" + f)) return false;
    for (unsigned i = 0; i < MLayers; ++i)
        if (!exists(directory + "/" + MShader[i] + "_dot2_llpc.spv")) return false;
    return true;
}
bool MModel::uploadRecorded() const { return impl->uploaded; }
bool MModel::hasExternalNetworkStages() const { return impl->planes; }
bool MModel::hasRgb10Output() const { return impl->downRgb10.handle != VK_NULL_HANDLE; }
bool MModel::hasR11G11B10Output() const { return impl->downR11.handle != VK_NULL_HANDLE; }
bool MModel::hasDirectOutput(VkFormat format) const { return impl->downFor(format) != nullptr; }
bool MModel::hasWideStages() const { return impl->wide; }
VkDeviceSize MEngine::lStageBufferBytes(uint32_t renderWidth, uint32_t renderHeight, bool head) {
    const VkDeviceSize gw = (renderWidth + 31) / 32 * 32, gh = (renderHeight + 31) / 32 * 32;
    return ((gw + 9) / 8) * ((gh + 9) / 8) * (head ? 4096 : 2048);
}
bool MModel::hasDynamicResolution() const { return impl->dynamicResolution; }
bool MModel::hasDisplayMotion() const { return impl->displayMotion; }
bool MModel::isPresetL() const { return impl->presetL; }
bool MModel::isFast() const { return impl->fast; }
bool MModel::dot2Network() const { return impl->dot2; }
void MModel::recordUpload(VkCommandBuffer cb) {
    auto& m = *impl;
    if (m.uploaded) throw std::runtime_error("model upload already recorded");
    recordContents(cb, m.weights(), m.bytes8); recordContents(cb, m.w16, m.bytes16);
    memoryBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    m.uploaded = true;
}

struct MEngine::Impl {
    MModel::Impl& model;
    uint32_t rw, rh, maxRw, maxRh, ow, oh, hw, hh, gw, gh;       // render, output, reconstruction, token pixel grid
    Buffer enc0P, dec0P, postP, downP, expP, expSums, expState, dummy, packed;
    std::array<Buffer, MLayers> layerP;
    Buffer tokens, skip1, merged1, skip2, merged2, tubeA, tubeB, dec2Out, dec1Out;
    // Rdna2Tuning::overlap: two layers in flight, so every tube block has an output buffer of its own
    bool overlap = false;
    Overlap bands;
    std::array<Buffer, 4> tubeMore;
    // MModel::Impl::chained: a flag per window and layer, and a buffer for every tube block as well
    Buffer flags;
    std::array<uint32_t, MLayers> flagsAt{};
    const Buffer& tube(unsigned block) const { return (overlap || model.chained) && block > 1 ? tubeMore[block - 2] : block % 2 ? tubeB : tubeA; }
    // one stage of the front, the network or the back: a dispatch, or with `overlap` two bands that wait for what they
    // read themselves (then stageBarrier does nothing); packedX as Overlap::stage
    void stage(VkCommandBuffer cb, const Pipeline& p, VkDescriptorSet set, uint32_t x, uint32_t y, Overlap::Rows rows, uint32_t packedX = 0);
    void stageBarrier(VkCommandBuffer cb) const;
    Buffer skipL, enc0LP, dec0LP;               // preset L: the input stage's pixel output and the two stages' layer blocks
    Buffer preparedFeatures;                  // optional per-block FP8 features across split input dispatches
    std::array<Tex, 2> mvA, feat, hist, half;
    Tex mvB, mvC, gates, mix, cov;
    Tex output;   // the engine's own output: only for frames that do not write the caller's image (created on first use)
    std::map<VkFormat, Tex> outputRaw;   // the same in a destination's bit layout, for a raw copy (Model::Impl::ownStoreFor)
    Tex* outputCopy = nullptr;
    bool outputCopyRaw = false;
    const Pipeline* downStore = nullptr; // setFrame: the final-store pipeline for the frame's output
    bool outputNew = false;
    // postdown_m.comp EXCHANGE: past `packed`'s hw x hh words, the frame's epoch and one flag per workgroup (zeroed
    // once, when `packed` is created: exchangeNew)
    bool exchangeNew = false;
    VkDeviceSize exchangeAt = 0, exchangeFlags = 0;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, MLayers> layerSets{};
    std::array<VkDescriptorSet, 2> mergeSets{};     // dot2: the encoders' patch merges
    VkDescriptorSet mergeLSet = VK_NULL_HANDLE;     // dot2, preset L: the input stage's patch merge
    std::array<VkDescriptorSet, 2> enc0Sets{}, dec0Sets{}, postSets{}, expSets{}, fusedSets{};
    VkDescriptorSet downSet = VK_NULL_HANDLE;
    VkSampler nearest = VK_NULL_HANDLE, linear = VK_NULL_HANDLE;
    MEnc0Params enc0{}; MDec0Params dec0{}; MPostParams post{}; MDownParams down{}; ExposureParams exposure{};
    struct Bindings {
        FrameImages images{};
        FrameOutput finalOutput{};
        VkDescriptorPool pool = VK_NULL_HANDLE;
        std::array<VkDescriptorSet, 2> input{}, post{}, fused{};
        VkDescriptorSet exposure = VK_NULL_HANDLE, down = VK_NULL_HANDLE;
    };
    std::vector<Bindings> bindings;
    std::vector<Bindings> spare; // releaseView: idle descriptor sets, rewritten for the next new combination
    float prevJitter[2] = {0, 0};
    unsigned current = 0, frame = 0;
    bool initialized = false, frameSet = false, external = false, frontDone = false, quality = false, compact = false;
    Impl(MModel::Impl& m) : model(m) {}
    ~Impl() {
        auto dev = model.device.handle;
        for (auto* list : {&bindings, &spare})
            for (auto& binding : *list) if (binding.pool) vkDestroyDescriptorPool(dev, binding.pool, nullptr);
        if (pool) vkDestroyDescriptorPool(dev, pool, nullptr);
        if (nearest) vkDestroySampler(dev, nearest, nullptr);
        if (linear) vkDestroySampler(dev, linear, nullptr);
    }
};
VkDeviceSize MEngine::networkBufferBytes(uint32_t renderWidth, uint32_t renderHeight) {
    return VkDeviceSize((renderWidth + 31) / 32 * 16) * ((renderHeight + 31) / 32 * 16) * 64 + 64;
}
MEngine::MEngine(MModel& model, uint32_t renderWidth, uint32_t renderHeight, uint32_t outputWidth, uint32_t outputHeight, const ExternalNetwork* external)
    : impl(std::make_unique<Impl>(*model.impl)) {
    auto& e = *impl; const auto& d = e.model.device; auto dev = d.handle;
    if (external && (!external->tokens || !external->head)) throw std::runtime_error("external network without its buffers");
    if (external && !e.model.planes) throw std::runtime_error("the M model has no stages for an external network");
    // the wide (f16, RDNA3) stage set has no internal network: building it would compile the FP8 layers, which crash
    // RADV on a GPU without FP8
    if (!external && e.model.wide) throw std::runtime_error("the M model's f16 stage set runs only around a vkhip network");
    e.external = external != nullptr;
    e.overlap = e.model.rdna2.overlap && !e.external;
    if (!external) { e.model.createFrontStages(); e.model.createNetwork(); }   // the front first: it names missing LLPC stages
    else if (e.model.dot2 && e.model.presetL) {
        if (e.model.front.mergePlanes.empty())
            throw std::runtime_error("the dot2 preset L model has no merge_l_dot2_planes.spv for an external network (rebuild it with the current compile_m.py)");
        e.model.createMergePlanes();
    }
    if (renderWidth < 64 || renderHeight < 64 || outputWidth % 2 || outputHeight % 2 || outputWidth > 16384 || outputHeight > 16384)
        throw std::runtime_error("unsupported preset M dimensions");
    e.rw = e.maxRw = renderWidth; e.rh = e.maxRh = renderHeight; e.ow = outputWidth; e.oh = outputHeight;
    e.hw = outputWidth / 2 * 3; e.hh = outputHeight / 2 * 3;
    if (renderWidth > outputWidth || renderHeight > outputHeight)
        throw std::runtime_error("preset M render dimensions must not exceed the output");
    e.quality = uint64_t(e.hw) < 3ull * renderWidth || uint64_t(e.hh) < 3ull * renderHeight;
    // An 11x11 render tile covers a 16x16 reconstruction block when h <= 0.45; keep margin below 7/15.5.
    e.compact = e.quality && e.model.postCompact.handle &&
        20ull * renderWidth <= 9ull * e.hw && 20ull * renderHeight <= 9ull * e.hh;
    e.gw = (renderWidth + 31) / 32 * 32; e.gh = (renderHeight + 31) / 32 * 32;
    const uint32_t tw = e.gw / 2, th = e.gh / 2;
    const VkBufferUsageFlags sb = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, sbt = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    e.enc0P.create(d, sizeof(MEnc0Params), sbt); e.dec0P.create(d, sizeof(MDec0Params), sbt); e.postP.create(d, sizeof(MPostParams), sbt);
    e.downP.create(d, sizeof(MDownParams), sbt); e.expP.create(d, sizeof(ExposureParams), sbt);
    e.expSums.create(d, VkDeviceSize((std::max(outputWidth / 2, 256u) + 31) / 32) * ((std::max(outputHeight / 2, 256u) + 31) / 32) * 4, sb);
    e.expState.create(d, 8, sbt); e.dummy.create(d, 256, sb);
    // the fused stage's workgroups own MFusedOwn x MFusedOwn reconstruction pixels (postdown_m.comp OWN)
    e.exchangeAt = VkDeviceSize(e.hw) * e.hh * 4;
    e.exchangeFlags = e.model.turns ? VkDeviceSize((e.hh + 15) / 16) * 4 :   // (rows64.glsl: a counter per row of blocks)
        VkDeviceSize((e.hw + MFusedOwn - 1) / MFusedOwn) * ((e.hh + MFusedOwn - 1) / MFusedOwn) * 4;
    e.packed.create(d, e.exchangeAt + 4 + e.exchangeFlags, sbt);
    e.exchangeNew = true;
    auto tok = [&](Buffer& b, unsigned scale, unsigned channels) { b.create(d, VkDeviceSize(tw / scale) * (th / scale) * channels + 64, sb); };
    if (external) {
        // the caller's buffers (shared with its network): not owned, the layers' buffers are not needed
        e.tokens.handle = external->tokens; e.dec1Out.handle = external->head; e.tokens.size = e.dec1Out.size = networkBufferBytes(renderWidth, renderHeight);
        if (e.model.presetL && e.model.wide) { e.tokens.size = lStageBufferBytes(renderWidth, renderHeight, false); e.dec1Out.size = lStageBufferBytes(renderWidth, renderHeight, true); }
    } else {
        tok(e.tokens, 1, 64); tok(e.skip1, 1, 64); tok(e.merged1, 2, 96); tok(e.skip2, 2, 96); tok(e.merged2, 4, 128);
        tok(e.tubeA, 4, 128); tok(e.tubeB, 4, 128); tok(e.dec2Out, 2, 96); tok(e.dec1Out, 1, 64);
        if (e.overlap || e.model.chained) for (auto& b : e.tubeMore) tok(b, 4, 128);
        if (e.model.chained) {
            uint32_t words = 1;   // (0: no flag)
            for (unsigned l = 0; l < MLayers; ++l) { e.flagsAt[l] = words; words += (tw / MScale[l] + 9) / 8 * ((th / MScale[l] + 9) / 8); }
            e.flags.create(d, VkDeviceSize(words) * 4, sbt);
        }
    }
    for (auto& t : e.mvA) t.create(d, renderWidth, renderHeight, VK_FORMAT_R16G16_SFLOAT);
    e.mvB.create(d, renderWidth, renderHeight, VK_FORMAT_R16G16_SFLOAT); e.mvC.create(d, renderWidth, renderHeight, VK_FORMAT_R16G16_SFLOAT);
    for (auto& t : e.feat) t.create(d, renderWidth, renderHeight, VK_FORMAT_R8G8B8A8_SNORM);
    // tok8: gates, shares and covariance in this one image (dec0_m_tok8.comp); mix and cov stay bound and unused
    e.gates.create(d, renderWidth, renderHeight, e.model.rdna2.tok8 ? VK_FORMAT_R32G32_UINT : VK_FORMAT_R8G8B8A8_UNORM); e.mix.create(d, renderWidth, renderHeight, VK_FORMAT_R8G8B8A8_UNORM);
    e.cov.create(d, renderWidth, renderHeight, VK_FORMAT_R16G16B16A16_SFLOAT);
    for (auto& t : e.hist) t.create(d, e.hw, e.hh, VK_FORMAT_R16G16B16A16_SFLOAT);
    // The native formatted RGB10 history has RGBA32F backing. UNORM filtering differs by up to three ulps.
    for (auto& t : e.half) t.create(d, e.hw / 2, e.hh / 2, model.impl->halfRgb10 ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R32G32B32A32_SFLOAT);
    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 192}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 72}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 48}};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 28; pi.poolSizeCount = 3; pi.pPoolSizes = sizes;
    VKCHECK(vkCreateDescriptorPool(dev, &pi, nullptr, &e.pool));
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VKCHECK(vkCreateSampler(dev, &si, nullptr, &e.nearest));
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    VKCHECK(vkCreateSampler(dev, &si, nullptr, &e.linear));
    auto& m = e.model;
    // the network: tokens -> enc1 -> enc2 -> six tube blocks (ping-pong) -> dec2 -> dec1
    const Buffer* in[MLayers] = {&e.tokens, &e.merged1, &e.merged2, &e.tube(0), &e.tube(1), &e.tube(2), &e.tube(3), &e.tube(4), &e.tube(5), &e.dec2Out};
    const Buffer* skip[MLayers] = {&e.dummy, &e.dummy, &e.dummy, &e.dummy, &e.dummy, &e.dummy, &e.dummy, &e.dummy, &e.skip2, &e.skip1};
    const Buffer* out[MLayers] = {&e.skip1, &e.skip2, &e.tube(0), &e.tube(1), &e.tube(2), &e.tube(3), &e.tube(4), &e.tube(5), &e.dec2Out, &e.dec1Out};
    const Buffer* merged[MLayers] = {&e.merged1, &e.merged2, &e.dummy, &e.dummy, &e.dummy, &e.dummy, &e.dummy, &e.dummy, &e.dummy, &e.dummy};
    for (unsigned i = 0; i < MLayers && !external; ++i) {
        e.layerP[i].create(d, sizeof(MLayerParams), sbt, true);
        MLayerParams lp{int32_t(tw / MScale[i]), int32_t(th / MScale[i]), MShift[i], MShift[i], {}};
        std::memcpy(lp.o, m.layers[i].data() + 2, sizeof(lp.o));
        std::memcpy(e.layerP[i].mapped, &lp, sizeof(lp));
        auto set = e.layerSets[i] = descriptorSet(dev, e.pool, m.network[i].descriptors);
        bindBuffer(dev, set, 0, e.layerP[i]); bindRange(dev, set, 1, m.weights(), m.weightsAt(m.layers[i][0])); bindRange(dev, set, 2, m.w16, m.layers[i][1]);
        bindBuffer(dev, set, 3, *in[i]); bindBuffer(dev, set, 4, *skip[i]); bindBuffer(dev, set, 5, *out[i]); bindBuffer(dev, set, 6, *merged[i]);
        if (m.chained) bindBuffer(dev, set, 7, e.flags);   // (the fast layers do not read the table)
        else if (m.wave64) bindRange(dev, set, 7, m.w8, m.w8.size - MModel::Impl::GeluTable);
        if (m.dot2 && i < 2) {
            // the merge reads the layer's parameter block, weights and block output
            auto ms = e.mergeSets[i] = descriptorSet(dev, e.pool, m.mergeDot2[i].descriptors);
            bindBuffer(dev, ms, 0, e.layerP[i]); bindRange(dev, ms, 1, m.weights(), m.weightsAt(m.layers[i][0])); bindRange(dev, ms, 2, m.w16, m.layers[i][1]);
            bindBuffer(dev, ms, 3, *out[i]); bindBuffer(dev, ms, 4, *merged[i]);
        }
    }
    if (m.presetL && !m.wide) {
        // the input stage's pixel-resolution block output (the expansion's skip input) and the two stages' layer
        // parameter blocks (token pixel grid, window shift, offsets; the shift alternates per frame like the layers')
        e.skipL.create(d, VkDeviceSize(e.gw) * e.gh * 32 + 64, sb);
        if (m.inputFeatures.handle)
            e.preparedFeatures.create(d, VkDeviceSize((e.gw + 9) / 8) * ((e.gh + 9) / 8) * 64 * 32, sb);
        e.enc0LP.create(d, sizeof(MLayerParams), sbt, true); e.dec0LP.create(d, sizeof(MLayerParams), sbt, true);
        MLayerParams lp{int32_t(e.gw), int32_t(e.gh), 2, 2, {}};
        std::memcpy(lp.o, m.lEnc0.data() + 2, sizeof(lp.o)); std::memcpy(e.enc0LP.mapped, &lp, sizeof(lp));
        lp.sx = lp.sy = 0; std::memcpy(lp.o, m.lDec0.data() + 2, sizeof(lp.o)); std::memcpy(e.dec0LP.mapped, &lp, sizeof(lp));
        if (m.dot2) {
            // an external dot2 engine dispatches the plane-layout merge (mergeL is the internal network's)
            const Pipeline& merge = external ? m.mergePlanes : m.mergeL;
            auto ms = e.mergeLSet = descriptorSet(dev, e.pool, merge.descriptors);
            bindBuffer(dev, ms, 0, e.enc0LP); bindRange(dev, ms, 1, m.weights(), m.weightsAt(m.lEnc0[0])); bindRange(dev, ms, 2, m.w16, m.lEnc0[1]);
            bindBuffer(dev, ms, 3, e.skipL); bindBuffer(dev, ms, 4, e.tokens);
        }
    }
    for (unsigned i = 0; i < 2; ++i) {      // i: the index of this frame's history outputs
        const unsigned prev = 1 - i;
        if (m.presetL && !m.wide) {
            auto s0 = e.enc0Sets[i] = descriptorSet(dev, e.pool, (external ? m.inputPlanes : m.input).descriptors);
            bindBuffer(dev, s0, 0, e.enc0LP); bindRange(dev, s0, 1, m.weights(), m.weightsAt(m.lEnc0[0])); bindRange(dev, s0, 2, m.w16, m.lEnc0[1]);
            bindBuffer(dev, s0, 3, e.dummy); bindBuffer(dev, s0, 4, e.dummy); bindBuffer(dev, s0, 5, e.skipL); bindBuffer(dev, s0, 6, e.tokens);
            bindBuffer(dev, s0, 7, e.enc0P);
            bindImage(dev, s0, 11, e.mvA[prev].view, e.linear); bindImage(dev, s0, 12, e.half[prev].view, e.linear); bindImage(dev, s0, 13, e.feat[prev].view, e.linear);
            bindImage(dev, s0, 14, e.mvA[i].view); bindImage(dev, s0, 15, e.mvB.view); bindImage(dev, s0, 16, e.mvC.view);
            bindRange(dev, s0, 17, m.w16, m.dither16);
            if (m.inputFeatures.handle) bindBuffer(dev, s0, 18, e.preparedFeatures);
            else if (m.wave64) bindRange(dev, s0, 18, m.w8, m.w8.size - MModel::Impl::GeluTable);
            auto s1 = e.dec0Sets[i] = descriptorSet(dev, e.pool, (external ? m.expandPlanes : m.expand).descriptors);
            bindBuffer(dev, s1, 0, e.dec0LP); bindRange(dev, s1, 1, m.weights(), m.weightsAt(m.lDec0[0])); bindRange(dev, s1, 2, m.w16, m.lDec0[1]);
            bindBuffer(dev, s1, 3, e.dec1Out); bindBuffer(dev, s1, 4, e.skipL); bindBuffer(dev, s1, 5, e.dummy); bindBuffer(dev, s1, 6, e.dummy);
            bindBuffer(dev, s1, 7, e.dec0P);
            bindImage(dev, s1, 8, e.feat[i].view); bindImage(dev, s1, 9, e.gates.view); bindImage(dev, s1, 10, e.mix.view); bindImage(dev, s1, 11, e.cov.view);
            if (m.wave64) bindRange(dev, s1, 12, m.w8, m.w8.size - MModel::Impl::GeluTable);
        } else {
        auto s0 = e.enc0Sets[i] = descriptorSet(dev, e.pool, (external ? m.inputPlanes : m.input).descriptors);
        bindBuffer(dev, s0, 0, e.enc0P);
        bindImage(dev, s0, 4, e.mvA[prev].view, e.linear); bindImage(dev, s0, 5, e.half[prev].view, e.linear); bindImage(dev, s0, 6, e.feat[prev].view, e.linear);
        bindImage(dev, s0, 7, e.mvA[i].view); bindImage(dev, s0, 8, e.mvB.view); bindImage(dev, s0, 9, e.mvC.view);
        bindRange(dev, s0, 10, m.weights(), m.weightsAt(m.enc0[0])); bindRange(dev, s0, 11, m.w16, m.enc0[1]); bindRange(dev, s0, 12, m.w16, m.enc0[2]); bindBuffer(dev, s0, 13, e.tokens);
        auto s1 = e.dec0Sets[i] = descriptorSet(dev, e.pool, (external ? m.expandPlanes : m.expand).descriptors);
        bindBuffer(dev, s1, 0, e.dec0P); bindImage(dev, s1, 1, e.mvA[i].view, e.nearest); bindImage(dev, s1, 2, e.feat[prev].view, e.linear);
        bindImage(dev, s1, 3, e.feat[i].view); bindImage(dev, s1, 4, e.gates.view); bindImage(dev, s1, 5, e.mix.view); bindImage(dev, s1, 6, e.cov.view);
        bindBuffer(dev, s1, 7, e.dec1Out); bindRange(dev, s1, 8, m.weights(), m.weightsAt(m.dec0[0])); bindRange(dev, s1, 9, m.w16, m.dec0[1]);
        }
        auto s2 = e.postSets[i] = descriptorSet(dev, e.pool, m.post.descriptors);
        bindBuffer(dev, s2, 0, e.postP);
        bindImage(dev, s2, 2, e.mix.view, e.nearest); bindImage(dev, s2, 3, e.gates.view, e.nearest); bindImage(dev, s2, 4, e.cov.view, e.nearest);
        bindImage(dev, s2, 5, e.hist[prev].view, e.linear); bindImage(dev, s2, 6, e.mvA[i].view, e.nearest); bindImage(dev, s2, 7, e.mvB.view, e.nearest);
        bindImage(dev, s2, 8, e.mvC.view, e.linear); bindImage(dev, s2, 9, e.hist[i].view); bindImage(dev, s2, 10, e.half[i].view); bindBuffer(dev, s2, 11, e.packed);
        e.expSets[i] = descriptorSet(dev, e.pool, m.exposure[i].descriptors);
        bindBuffer(dev, e.expSets[i], 0, e.expP);
    }
    bindBuffer(dev, e.expSets[0], 2, e.expSums);
    bindBuffer(dev, e.expSets[1], 1, e.expSums); bindBuffer(dev, e.expSets[1], 2, e.expState);
    bindBuffer(dev, e.expSets[1], 3, e.enc0P); bindBuffer(dev, e.expSets[1], 4, e.postP); bindBuffer(dev, e.expSets[1], 5, e.downP);
    e.downSet = descriptorSet(dev, e.pool, m.down.descriptors);
    bindBuffer(dev, e.downSet, 0, e.downP); bindBuffer(dev, e.downSet, 3, e.packed);   // binding 2, the output: setFrame
}
MEngine::~MEngine() = default;
void MEngine::recordInitialize(VkCommandBuffer cb) {
    auto& e = *impl;
    if (e.initialized) throw std::runtime_error("engine initialization already recorded");
    VkClearColorValue zero{}; VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    for (Tex* t : {&e.mvA[0], &e.mvA[1], &e.mvB, &e.mvC, &e.feat[0], &e.feat[1], &e.gates, &e.mix, &e.cov, &e.hist[0], &e.hist[1], &e.half[0], &e.half[1]}) {
        imageBarrier(cb, t->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdClearColorImage(cb, t->handle, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    }
    const float none[2] = {0, 0};
    vkCmdUpdateBuffer(cb, e.expState.handle, 0, sizeof(none), none);
    if (e.flags.handle) vkCmdFillBuffer(cb, e.flags.handle, 0, VK_WHOLE_SIZE, 0);
    memoryBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    e.initialized = true;
}
void MEngine::releaseView(VkImageView view) {
    recycleBindings(impl->bindings, impl->spare, view);
}
void MEngine::setFrame(const FrameImages& images, const MFrameSettings& s, FrameOutput finalOutput) {
    auto& e = *impl;
    if (!images.color || !images.motion || !images.depth) throw std::runtime_error("frame has a null image view");
    if (finalOutput.view && !e.model.downFor(finalOutput.format))
        throw std::runtime_error("unsupported borrowed output format or missing final-store shader for it");
    const uint32_t rw = s.renderWidth ? s.renderWidth : e.maxRw;
    const uint32_t rh = s.renderHeight ? s.renderHeight : e.maxRh;
    if (rw < 64 || rh < 64 || rw > e.maxRw || rh > e.maxRh)
        throw std::runtime_error("render size exceeds the engine's capacity or is below 64");
    if (!e.model.dynamicResolution && (rw != e.maxRw || rh != e.maxRh))
        throw std::runtime_error("recompile the M/L model for dynamic render sizes");
    if (s.displayMotion && !e.model.displayMotion)
        throw std::runtime_error("display-resolution motion needs an M model rebuilt by the current compile_m.py (D4RM0005)");
    if (e.external && (rw != e.maxRw || rh != e.maxRh))
        throw std::runtime_error("external M/L network requires its constructor render size");
    const bool reset = s.reset || e.frame == 0 || rw != e.rw || rh != e.rh;
    e.rw = rw; e.rh = rh;
    e.gw = (rw + 31) / 32 * 32; e.gh = (rh + 31) / 32 * 32;
    e.quality = uint64_t(e.hw) < 3ull * rw || uint64_t(e.hh) < 3ull * rh;
    e.compact = e.quality && e.model.postCompact.handle &&
        20ull * rw <= 9ull * e.hw && 20ull * rh <= 9ull * e.hh;
    const bool L = e.model.presetL;
    const float fx = float(e.hw) / float(e.rw), fy = float(e.hh) / float(e.rh);
    // motion units -> reconstruction pixels: render-resolution vectors scale by reconstruction / render, display-resolution
    // ones (in output pixels) by reconstruction / output
    const float mx = s.displayMotion ? float(e.hw) / float(e.ow) : fx, my = s.displayMotion ? float(e.hh) / float(e.oh) : fy;
    e.enc0 = {{int32_t(e.rw), int32_t(e.rh)}, {2, 2}, {int32_t(e.gw / 2), int32_t(e.gh / 2)}, {s.jitter[0], s.jitter[1]}, {e.prevJitter[0], e.prevJitter[1]},
              {s.motionScale[0] * mx, s.motionScale[1] * my}, {s.motionOffset[0], s.motionOffset[1]}, {fx, fy}, {1.f / fx, 1.f / fy}, {float(e.hw), float(e.hh)},
              L ? e.model.lConst[0] : 9.045065879821777f, L ? e.model.lConst[1] : 0.22356846928596497f,
              s.depthInverted ? 1u : 0u, reset ? 1u : 0u, e.frame & 7u, 1.f, 0.f, {1.f / float(e.hw), 1.f / float(e.hh)}, {1.f / float(e.maxRw), 1.f / float(e.maxRh)},
              s.displayMotion ? 1u : 0u, {int32_t(e.ow) - 1, int32_t(e.oh) - 1}, {float(e.ow) / float(e.rw), float(e.oh) / float(e.rh)}};
    e.dec0 = {{int32_t(e.rw), int32_t(e.rh)}, int32_t(e.gw / 2), reset ? 1u : 0u, {s.jitter[0], s.jitter[1]}, {fx, fy}, {float(e.hw), float(e.hh)},
              {e.prevJitter[0], e.prevJitter[1]}, L ? e.model.lConst[2] : 8.f, L ? e.model.lConst[3] : 0.07863261550664902f, {1.f / float(e.maxRw), 1.f / float(e.maxRh)}};
    e.post = {{0, 0}, {int32_t(e.hw), int32_t(e.hh)}, {int32_t(e.rw), int32_t(e.rh)}, {1.f / fx, 1.f / fy}, {s.jitter[0], s.jitter[1]},
              {1.f / float(e.maxRw), 1.f / float(e.maxRh)}, L ? e.model.lConst[4] : 2.7530112f, reset ? 1u : 0u, 1.f, 0.f,
              {s.displayMotion ? int32_t(e.ow) : 0, s.displayMotion ? int32_t(e.oh) : 0}, {e.enc0.mvScale[0], e.enc0.mvScale[1]},
              {s.motionOffset[0], s.motionOffset[1]}, e.dec0.sigma, 0.f};
    e.down = {{int32_t(e.hw), int32_t(e.hh)}, {0, 0}, {0, 0}, {int32_t(e.rw), int32_t(e.rh)}, {float(e.rw) / float(e.ow), float(e.rh) / float(e.oh)}, {s.jitter[0], s.jitter[1]}, 1.f};
    const uint32_t sw = exposureGrid(e.rw, e.ow), sh = exposureGrid(e.rh, e.oh);
    const uint32_t bx = (sw + 31) / 32, by = (sh + 31) / 32;
    e.exposure = {{0, 0}, {int32_t(e.rw), int32_t(e.rh)}, 1.f / (float(sw) * float(sh)), 1.f, 0.23547087609767914f, 1u | (reset ? 2u : 0u), bx * by, bx, {int32_t(sw), int32_t(sh)}};
    e.prevJitter[0] = s.jitter[0]; e.prevJitter[1] = s.jitter[1];
    auto dev = e.model.device.handle;
    auto& m = e.model;
    const auto ownStore = finalOutput.view ? MModel::Impl::OwnStore{nullptr, VK_FORMAT_UNDEFINED} : e.model.ownStoreFor(finalOutput.format);
    if (!finalOutput.view) {
        Tex& own = ownStore.store ? e.outputRaw[ownStore.image] : e.output;
        if (!own.handle) {
            own.create(e.model.device, e.ow, e.oh, ownStore.store ? ownStore.image : VK_FORMAT_R16G16B16A16_SFLOAT);
            e.outputNew = true;
        }
        e.outputCopy = &own;
    }
    e.outputCopyRaw = !finalOutput.view && ownStore.store;
    auto found = std::find_if(e.bindings.begin(), e.bindings.end(), [&](const auto& b) {
        return b.images.color == images.color && b.images.motion == images.motion && b.images.depth == images.depth &&
            b.images.colorLayout == images.colorLayout && b.images.motionLayout == images.motionLayout &&
            b.images.depthLayout == images.depthLayout && b.finalOutput.view == finalOutput.view &&
            b.finalOutput.format == finalOutput.format;
    });
    if (found == e.bindings.end()) {
        Impl::Bindings b;
        const bool recycled = !e.spare.empty();
        if (recycled) { b = e.spare.back(); e.spare.pop_back(); }
        b.images = images; b.finalOutput = finalOutput;
        if (recycled) {
            // its sets are allocated and no pending command buffer uses them: they are only rewritten
        } else if (e.bindings.empty()) {
            b.input = e.enc0Sets; b.post = e.postSets; b.exposure = e.expSets[0]; b.down = e.downSet;
        } else {
            VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 40},
                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 56}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 24}};
            VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            info.maxSets = 8; info.poolSizeCount = 3; info.pPoolSizes = sizes;
            VKCHECK(vkCreateDescriptorPool(dev, &info, nullptr, &b.pool));
        }
        const bool allocate = b.pool && !recycled;
        try {
            if (allocate) {
                b.exposure = descriptorSet(dev, b.pool, m.exposure[0].descriptors);
                b.down = descriptorSet(dev, b.pool, m.down.descriptors);
            }
            bindBuffer(dev, b.exposure, 0, e.expP); bindImage(dev, b.exposure, 1, images.color, e.nearest, images.colorLayout);
            bindBuffer(dev, b.exposure, 2, e.expSums);
            bindBuffer(dev, b.down, 0, e.downP); bindImage(dev, b.down, 1, images.color, e.nearest, images.colorLayout);
            bindImage(dev, b.down, 2, finalOutput.view ? finalOutput.view : e.outputCopy->view); bindBuffer(dev, b.down, 3, e.packed);
            for (unsigned i = 0; i < 2; ++i) {
                if (allocate) {
                    b.input[i] = descriptorSet(dev, b.pool, (e.external ? m.inputPlanes : m.input).descriptors);
                    b.post[i] = descriptorSet(dev, b.pool, m.post.descriptors);
                }
                auto in = b.input[i], post = b.post[i];
                if (L && !m.wide) {
                    bindBuffer(dev, in, 0, e.enc0LP); bindRange(dev, in, 1, m.weights(), m.weightsAt(m.lEnc0[0])); bindRange(dev, in, 2, m.w16, m.lEnc0[1]);
                    bindBuffer(dev, in, 3, e.dummy); bindBuffer(dev, in, 4, e.dummy); bindBuffer(dev, in, 5, e.skipL); bindBuffer(dev, in, 6, e.tokens);
                    bindBuffer(dev, in, 7, e.enc0P);
                    bindImage(dev, in, 8, images.color, e.nearest, images.colorLayout);
                    bindImage(dev, in, 9, images.motion, e.nearest, images.motionLayout);
                    bindImage(dev, in, 10, images.depth, e.nearest, images.depthLayout);
                    bindImage(dev, in, 11, e.mvA[1 - i].view, e.linear); bindImage(dev, in, 12, e.half[1 - i].view, e.linear);
                    bindImage(dev, in, 13, e.feat[1 - i].view, e.linear);
                    bindImage(dev, in, 14, e.mvA[i].view); bindImage(dev, in, 15, e.mvB.view); bindImage(dev, in, 16, e.mvC.view);
                    bindRange(dev, in, 17, m.w16, m.dither16);
                    if (m.inputFeatures.handle) bindBuffer(dev, in, 18, e.preparedFeatures);
                } else {
                bindBuffer(dev, in, 0, e.enc0P);
                bindImage(dev, in, 1, images.color, e.nearest, images.colorLayout);
                bindImage(dev, in, 2, images.motion, e.nearest, images.motionLayout);
                bindImage(dev, in, 3, images.depth, e.nearest, images.depthLayout);
                bindImage(dev, in, 4, e.mvA[1 - i].view, e.linear); bindImage(dev, in, 5, e.half[1 - i].view, e.linear);
                bindImage(dev, in, 6, e.feat[1 - i].view, e.linear);
                bindImage(dev, in, 7, e.mvA[i].view); bindImage(dev, in, 8, e.mvB.view); bindImage(dev, in, 9, e.mvC.view);
                bindRange(dev, in, 10, m.weights(), m.weightsAt(m.enc0[0])); bindRange(dev, in, 11, m.w16, m.enc0[1]);
                bindRange(dev, in, 12, m.w16, m.enc0[2]); bindBuffer(dev, in, 13, e.tokens);
                }
                bindBuffer(dev, post, 0, e.postP); bindImage(dev, post, 1, images.color, e.nearest, images.colorLayout);
                bindImage(dev, post, 2, e.mix.view, e.nearest); bindImage(dev, post, 3, e.gates.view, e.nearest);
                bindImage(dev, post, 4, e.cov.view, e.nearest); bindImage(dev, post, 5, e.hist[1 - i].view, e.linear);
                bindImage(dev, post, 6, e.mvA[i].view, e.nearest); bindImage(dev, post, 7, e.mvB.view, e.nearest);
                bindImage(dev, post, 8, e.mvC.view, e.linear); bindImage(dev, post, 9, e.hist[i].view);
                bindImage(dev, post, 10, e.half[i].view); bindBuffer(dev, post, 11, e.packed);
                if (m.displayMotion) bindImage(dev, post, 12, images.motion, e.nearest, images.motionLayout);
                if (m.fused[0][MModel::Impl::FusedHalf].handle || m.fused[1][MModel::Impl::FusedHalf].handle) {
                    // the post stage's bindings, the downsample's parameters and the output (postdown_m.comp)
                    const Pipeline& layout = m.fused[0][MModel::Impl::FusedHalf].handle ? m.fused[0][MModel::Impl::FusedHalf] : m.fused[1][MModel::Impl::FusedHalf];
                    if (!b.fused[i]) b.fused[i] = descriptorSet(dev, b.pool ? b.pool : e.pool, layout.descriptors);
                    const VkDescriptorSet f = b.fused[i];
                    bindBuffer(dev, f, 0, e.postP); bindImage(dev, f, 1, images.color, e.nearest, images.colorLayout);
                    bindImage(dev, f, 2, e.mix.view, e.nearest); bindImage(dev, f, 3, e.gates.view, e.nearest);
                    bindImage(dev, f, 4, e.cov.view, e.nearest); bindImage(dev, f, 5, e.hist[1 - i].view, e.linear);
                    bindImage(dev, f, 6, e.mvA[i].view, e.nearest); bindImage(dev, f, 7, e.mvB.view, e.nearest);
                    bindImage(dev, f, 8, e.mvC.view, e.linear); bindImage(dev, f, 9, e.hist[i].view);
                    bindImage(dev, f, 10, e.half[i].view); bindBuffer(dev, f, 11, e.packed);
                    bindImage(dev, f, 12, images.motion, e.nearest, images.motionLayout);
                    bindBuffer(dev, f, 13, e.downP); bindImage(dev, f, 14, finalOutput.view ? finalOutput.view : e.outputCopy->view);
                }
            }
            e.bindings.push_back(b);
        } catch (...) {
            if (recycled) e.spare.push_back(b);
            else if (b.pool) vkDestroyDescriptorPool(dev, b.pool, nullptr);
            throw;
        }
        found = e.bindings.end() - 1;
    }
    e.enc0Sets = found->input; e.postSets = found->post; e.fusedSets = found->fused;
    e.expSets[0] = found->exposure; e.downSet = found->down;
    e.downStore = finalOutput.view ? e.model.downFor(finalOutput.format) : ownStore.store ? ownStore.store : &e.model.down;
    e.frameSet = true;
}
namespace {
const auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
void emptyStage(VkCommandBuffer cb) { vkCmdPipelineBarrier(cb, compute, compute, 0, 0, nullptr, 0, nullptr, 0, nullptr); }
void nextStage(VkCommandBuffer cb) { memoryBarrier(cb, compute, compute, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT); }
void openStages(VkCommandBuffer cb) {
    memoryBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, compute | VK_PIPELINE_STAGE_TRANSFER_BIT,
                  VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
}
void closeStages(VkCommandBuffer cb) { memoryBarrier(cb, compute, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT); }
}
void MEngine::Impl::stage(VkCommandBuffer cb, const Pipeline& p, VkDescriptorSet set, uint32_t x, uint32_t y, Overlap::Rows rows, uint32_t packedX) {
    if (overlap) bands.stage(cb, p.handle, p.layout, set, x, y, 1, rows, packedX);
    else if (packedX) dispatch(cb, p, set, (packedX * y + 3) / 4, 1);
    else dispatch(cb, p, set, x, y);
}
void MEngine::Impl::stageBarrier(VkCommandBuffer cb) const { if (!overlap) nextStage(cb); }
// exposure and the input stage; writes three stamps
void MEngine::recordFront(VkCommandBuffer cb, VkQueryPool stamps, uint32_t first) {
    auto& e = *impl; auto& m = e.model;
    const LightBarriers light(m.rdna2.lightBarriers);
    if (!e.initialized || !m.uploaded || !e.frameSet || e.frontDone) throw std::runtime_error("initialize/upload/setFrame before recording inference");
    if (e.outputNew) { clearNewImage(cb, e.outputCopy->handle); e.outputNew = false; }
    openStages(cb);
    vkCmdUpdateBuffer(cb, e.enc0P.handle, 0, sizeof(e.enc0), &e.enc0); vkCmdUpdateBuffer(cb, e.dec0P.handle, 0, sizeof(e.dec0), &e.dec0);
    vkCmdUpdateBuffer(cb, e.postP.handle, 0, sizeof(e.post), &e.post); vkCmdUpdateBuffer(cb, e.downP.handle, 0, sizeof(e.down), &e.down);
    vkCmdUpdateBuffer(cb, e.expP.handle, 0, sizeof(e.exposure), &e.exposure);
    if (m.turns) vkCmdFillBuffer(cb, e.packed.handle, e.exchangeAt + 4, e.exchangeFlags, 0);
    if (m.fused[0][MModel::Impl::FusedHalf].handle || m.fused[1][MModel::Impl::FusedHalf].handle) {
        // the fused stage's epoch: its workgroups' flags carry it once their strips are written (never 0, the flags'
        // initial value)
        if (e.exchangeNew) { vkCmdFillBuffer(cb, e.packed.handle, e.exchangeAt + 4, e.exchangeFlags, 0); e.exchangeNew = false; }
        const uint32_t epoch = e.frame % 0xFFFFFFFFu + 1u;
        vkCmdUpdateBuffer(cb, e.packed.handle, e.exchangeAt, 4, &epoch);
    }
    if (!e.external) for (unsigned l = 0; l < MLayers; ++l) {
        const int32_t grid[4] = {int32_t(e.gw / 2 / MScale[l]), int32_t(e.gh / 2 / MScale[l]),
                                MShift[l] ^ int32_t((e.frame & 1u) * 2u), MShift[l]};
        vkCmdUpdateBuffer(cb, e.layerP[l].handle, 0, sizeof(grid), grid);
        if (m.chained) {   // flow64.glsl's words
            uint32_t flow[8] = {0, l + 1 < MLayers ? e.flagsAt[l] : 0u, 0, 0, 0, 0, uint32_t(grid[0] + grid[2] + 7) / 8, e.frame % 0xFFFFFFFFu + 1u};
            if (l > 0) {
                const unsigned from = l - 1;
                const uint32_t sx = uint32_t(MShift[from]) ^ ((e.frame & 1u) * 2u), sy = uint32_t(MShift[from]);
                flow[0] = e.flagsAt[from];
                flow[2] = (e.gw / 2 / MScale[from] + sx + 7) / 8; flow[3] = (e.gh / 2 / MScale[from] + sy + 7) / 8;
                flow[4] = sx | sy << 16;
                flow[5] = MScale[from] < MScale[l] ? 1u : MScale[from] > MScale[l] ? 2u : 0u;
            }
            vkCmdUpdateBuffer(cb, e.layerP[l].handle, sizeof(grid), sizeof(flow), flow);
        }
    }
    if (m.presetL && m.wide) {
        // the native stages' block grids follow NGX's alternating shift (below); these stages use the same blocks
        e.enc0.shift[0] = 2 ^ int32_t((e.frame & 1u) * 2u);
        e.dec0.tokW = int32_t((e.frame & 1u) * 2u);
        vkCmdUpdateBuffer(cb, e.enc0P.handle, 0, sizeof(e.enc0), &e.enc0); vkCmdUpdateBuffer(cb, e.dec0P.handle, 0, sizeof(e.dec0), &e.dec0);
    } else if (m.presetL) {
        // NGX alternates the horizontal window shift every frame: input stage (2, 2) / (0, 2), expansion (0, 0) / (2, 0)
        const int32_t in[4] = {int32_t(e.gw), int32_t(e.gh), 2 ^ int32_t((e.frame & 1u) * 2u), 2};
        const int32_t ex[4] = {int32_t(e.gw), int32_t(e.gh), int32_t((e.frame & 1u) * 2u), 0};
        vkCmdUpdateBuffer(cb, e.enc0LP.handle, 0, sizeof(in), in);
        vkCmdUpdateBuffer(cb, e.dec0LP.handle, 0, sizeof(ex), ex);
    }
    memoryBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, compute, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    uint32_t query = first;
    auto stamp = [&] { if (stamps) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, stamps, query++); };
    stamp();
    if (!m.ldr) {
        dispatch(cb, m.exposure[0], e.expSets[0], e.exposure.blocksX, e.exposure.blocks / e.exposure.blocksX); nextStage(cb);
        dispatch(cb, m.exposure[1], e.expSets[1], 1, 1); nextStage(cb);
    }
    stamp();
    // (preset L's input stage covers the same blocks: its shift is at most 2 in x and 2 in y)
    // the dot2 input and expansion stages' workgroups are 2x2 of the 8x8-pixel blocks (preset M; L's are one block)
    const uint32_t blocks = m.dot2 && !m.presetL ? 2 : 1;
    if (m.inputFeatures.handle) {
        dispatch(cb, m.inputFeatures, e.enc0Sets[e.current], (e.gw + 9) / 8, (e.gh + 9) / 8);
        nextStage(cb);
    }
    // preset L's input block grid uses the frame's horizontal shift (2 / 0): with shift 0 the last 8-pixel block
    // column lies wholly outside the rounded grid and is skipped (its pixels write nothing)
    const uint32_t sxDispatch = (m.dot2 && m.presetL) ? (2u ^ ((e.frame & 1u) * 2u)) : 2u;
    if (e.overlap) {
        if (!m.presetL && m.rdna2.packedWindows()) {
            // below half of 960x540 one layer does not fill the GPU: four bands in diagonal order
            e.bands.firstShare = 0.8;
            e.bands.bands = uint64_t(e.gw) * e.gh < 260000 ? 4 : 2;
        }
        e.bands.begin(cb, m.device.handle);
    }
    e.stage(cb, e.external ? m.inputPlanes : m.input, e.enc0Sets[e.current], ((e.gw + sxDispatch + 7) / 8 + blocks - 1) / blocks, ((e.gh + 2 + 7) / 8 + blocks - 1) / blocks, {8.0 * blocks, 2});
    if (m.dot2 && m.presetL) { e.stageBarrier(cb); e.stage(cb, e.external ? m.mergePlanes : m.mergeL, e.mergeLSet, (e.gw / 2 + 7) / 8, (e.gh / 2 + 7) / 8, {16}); }
    stamp();
    if (e.external) closeStages(cb); else e.stageBarrier(cb);
    e.frontDone = true;
}
// expansion, reconstruction and downsample; writes four stamps (the first before the expansion)
void MEngine::recordBack(VkCommandBuffer cb, VkQueryPool stamps, uint32_t first) {
    auto& e = *impl; auto& m = e.model;
    const LightBarriers light(m.rdna2.lightBarriers);
    if (!e.frontDone) throw std::runtime_error("recordFront before recordBack");
    if (e.external) openStages(cb);
    const unsigned i = e.current;
    uint32_t query = first;
    auto stamp = [&] { if (stamps) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, stamps, query++); };
    stamp();
    if (m.presetL) {
        // the blocks with a pixel of the render size (the stage writes no other; a block's windows are its own): one
        // more in x on frames whose expansion shift is 2; dot2: workgroups of two blocks in x
        const uint32_t bx = (e.rw + (e.frame & 1u) * 2u + 7) / 8, by = (e.rh + 7) / 8;
        e.stage(cb, e.external ? m.expandPlanes : m.expand, e.dec0Sets[i], m.dot2 ? (bx + 1) / 2 : bx, by, {8, 0, 8});
    }
    else if (m.dot2)    // workgroups of 2x2 blocks
        e.stage(cb, m.expand, e.dec0Sets[i], (e.gw / 8 + 1) / 2, (e.gh / 8 + 1) / 2, {16, 0, 8});
    else if (m.wide)    // the blocks with a pixel of the render size (the stage writes no other pixels)
        dispatch(cb, m.expandPlanes, e.dec0Sets[i], (e.rw + 7) / 8, (e.rh + 7) / 8);
    else
        dispatch(cb, e.external ? m.expandPlanes : m.expand, e.dec0Sets[i], e.gw / 8, e.gh / 8);
    if (e.overlap) e.bands.finish(cb); else nextStage(cb);
    stamp();
    // the tight tiles (the compact tier's, the fused quality build's) cover render offsets within [-0.5, 0.5]
    const bool offsets = e.post.rndOffs[0] >= -0.5f && e.post.rndOffs[0] <= 0.5f &&
        e.post.rndOffs[1] >= -0.5f && e.post.rndOffs[1] <= 0.5f;
    const bool compact = e.compact && offsets;
    // the fused stage: the base tier's build, or the quality build within the compact tier's ratio
    const Pipeline* fused = !e.fusedSets[i] ? nullptr : !e.quality ? m.fusedFor(e.downStore, 0) :
        offsets && 20ull * e.rw <= 9ull * e.hw && 20ull * e.rh <= 9ull * e.hh ? m.fusedFor(e.downStore, 1) : nullptr;
    if (fused) {
        // postdown_m.comp: a workgroup reconstructs MFusedOwn x MFusedOwn pixels and writes the output pixels they
        // downsample to (shifted by two: their taps reach the strips the earlier workgroups left of and above it wrote)
        dispatch(cb, *fused, e.fusedSets[i], (e.hw + MFusedOwn - 1) / MFusedOwn, (e.hh + MFusedOwn - 1) / MFusedOwn);
        stamp();
    } else if (m.turns) {
        // rows64.glsl. A band is 6 rows of 16 reconstruction pixels, then the 8 rows of 8 output pixels of the band before:
        // with less between them the downsample's workgroups wait for rows still being written
        const auto rows = [&](const Pipeline& p, VkDescriptorSet set, uint32_t x, uint32_t from, uint32_t count, uint32_t total) {
            if (from >= total) return;
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
            vkCmdDispatchBase(cb, 0, from, 0, x, std::min(count, total - from), 1);
        };
        const uint32_t postRows = (e.hh + 15) / 16, downRows = (e.oh + 7) / 8;
        for (uint32_t band = 0; 6 * band < postRows + 6; ++band) {
            rows(compact ? m.postCompact : e.quality ? m.postQuality : m.post, e.postSets[i], (e.hw + 15) / 16, 6 * band, 6, postRows);
            if (band) rows(*e.downStore, e.downSet, (e.ow + 63) / 64, 8 * (band - 1), 8, downRows);
        }
        stamp();
    } else {
    dispatch(cb, compact ? m.postCompact : (e.quality ? m.postQuality : m.post),
             e.postSets[i], (e.hw + 15) / 16, (e.hh + 15) / 16); nextStage(cb);
    stamp();
    // D4RM0004's downsample workgroup covers 8x64 output pixels, the fast set's (down_m64.comp) 64x8.
    if (m.fast) dispatch(cb, *e.downStore, e.downSet, (e.ow + 63) / 64, (e.oh + 7) / 8);
    else dispatch(cb, *e.downStore, e.downSet, (e.ow + 7) / 8, (e.oh + 63) / 64);
    }
    stamp();
    closeStages(cb);
    e.current = 1 - e.current; ++e.frame; e.frameSet = false; e.frontDone = false;
}
void MEngine::recordFrame(VkCommandBuffer cb, VkQueryPool stamps, uint32_t first) {
    auto& e = *impl; auto& m = e.model;
    const LightBarriers light(m.rdna2.lightBarriers);
    if (e.external) throw std::runtime_error("this engine's network is external: record the front and the back");
    recordFront(cb, stamps, first);
    // timing only: D4R_ENGINE_M_LAYER_STAMPS=1 also stamps after every network layer, from query first + 7 on
    static const bool layerStamps = std::getenv("D4R_ENGINE_M_LAYER_STAMPS") != nullptr;
    // the dot2 network's layers read their inputs through the vector caches, which an execution-only dependency
    // (emptyStage) leaves stale: a ping-pong buffer read two layers earlier then serves old lines (one window in
    // about every second 720p frame, run to run)
    auto layerBarrier = [&] { if (m.dot2) e.stageBarrier(cb); else emptyStage(cb); };
    for (unsigned l = 0; l < MLayers; ++l) {
        const uint32_t w = e.gw / 2 / MScale[l], h = e.gh / 2 / MScale[l];
        const uint32_t sx = MShift[l] ^ ((e.frame & 1u) * 2u), sy = MShift[l];
        const double token = 2.0 * MScale[l];   // image rows per token
        if (m.rdna2.packedWindows()) e.stage(cb, m.network[l], e.layerSets[l], 1, (h + sy + 3) / 4, {4 * token, sy * token}, (w + sx + 3) / 4);
        else e.stage(cb, m.network[l], e.layerSets[l], (w + sx + 7) / 8, (h + sy + 7) / 8, {8 * token, sy * token});
        if (!m.chained || l + 1 == MLayers) layerBarrier();
        if (m.dot2 && l < 2) { e.stage(cb, m.mergeDot2[l], e.mergeSets[l], (w / 2 + 7) / 8, (h / 2 + 7) / 8, {16 * token}); layerBarrier(); }
        if (stamps && layerStamps) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, stamps, first + 7 + l);
    }
    recordBack(cb, stamps, stamps ? first + 3 : 0);
}
VkImage MEngine::outputImage() const { return impl->outputCopy ? impl->outputCopy->handle : VK_NULL_HANDLE; }
bool MEngine::outputCopyIsRaw() const { return impl->outputCopyRaw; }
std::vector<MEngine::DebugResource> MEngine::debugResources() const {
    auto& e = *impl;
    const uint32_t w = e.rw, h = e.rh;
    std::vector<DebugResource> r{{"enc0-params", e.enc0P.handle, VK_NULL_HANDLE, e.enc0P.size, 0, 0},
                                 {"tokens", e.tokens.handle, VK_NULL_HANDLE, e.tokens.size, 0, 0},
                                 {"head", e.dec1Out.handle, VK_NULL_HANDLE, e.dec1Out.size, 0, 0},
                                 // the network's own activations, layer by layer
                                 {"skip1", e.skip1.handle, VK_NULL_HANDLE, e.skip1.size, 0, 0},
                                 {"merged1", e.merged1.handle, VK_NULL_HANDLE, e.merged1.size, 0, 0},
                                 {"skip2", e.skip2.handle, VK_NULL_HANDLE, e.skip2.size, 0, 0},
                                 {"merged2", e.merged2.handle, VK_NULL_HANDLE, e.merged2.size, 0, 0},
                                 {"tubeA", e.tubeA.handle, VK_NULL_HANDLE, e.tubeA.size, 0, 0},
                                 {"tubeB", e.tubeB.handle, VK_NULL_HANDLE, e.tubeB.size, 0, 0},
                                 {"dec2", e.dec2Out.handle, VK_NULL_HANDLE, e.dec2Out.size, 0, 0},
                                 {"gates", VK_NULL_HANDLE, e.gates.handle, VkDeviceSize(w) * h * (e.model.rdna2.tok8 ? 8 : 4), w, h},
                                 {"mix", VK_NULL_HANDLE, e.mix.handle, VkDeviceSize(w) * h * 4, w, h},
                                 {"cov", VK_NULL_HANDLE, e.cov.handle, VkDeviceSize(w) * h * 8, w, h},
                                 {"mvA", VK_NULL_HANDLE, e.mvA[1 - e.current].handle, VkDeviceSize(w) * h * 4, w, h},
                                 {"feat", VK_NULL_HANDLE, e.feat[1 - e.current].handle, VkDeviceSize(w) * h * 4, w, h},
                                 // the reconstruction's outputs: the history, its half-resolution mean and the packed
                                 // image the downsample reads
                                 {"hist", VK_NULL_HANDLE, e.hist[1 - e.current].handle, VkDeviceSize(e.hw) * e.hh * 8, e.hw, e.hh},
                                 {"half", VK_NULL_HANDLE, e.half[1 - e.current].handle, VkDeviceSize(e.hw / 2) * (e.hh / 2) * 16, e.hw / 2, e.hh / 2},
                                 {"packed", e.packed.handle, VK_NULL_HANDLE, e.packed.size, 0, 0}};
    if (e.model.presetL) r.push_back({"skip", e.skipL.handle, VK_NULL_HANDLE, e.skipL.size, 0, 0});
    return r;
}
