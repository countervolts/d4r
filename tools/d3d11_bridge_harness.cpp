// Synthetic D3D11 test for tools/d4r_d3d11_bridge: textures made by a D3D11 app on DXVK are read and written by
// Vulkan work recorded through the bridge.
//   sync   SHIM_DLL sync FRAMES [W H]   : no engine. Per frame D3D11 uploads a frame-unique pattern into IN; Vulkan copies
//                                         IN to a host buffer and writes a different frame-unique pattern into OUT; D3D11
//                                         reads OUT back. Every pixel of every frame is compared (stale/torn detection).
//   engine SHIM_DLL engine FRAMES [W H OW OH] [serial] : d4r's Vulkan NGX frontend (preset from D4R_DLSS_PRESET) upscales
//                                         D3D11 textures; the output is read back through D3D11 and one hash per frame is
//                                         written to D4R_HARNESS_HASH_FILE. "serial" waits for the GPU after every frame.
#define VK_NO_PROTOTYPES
#include "d4r_d3d11_bridge.h"
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "d4r_vulkan_ngx.h"

extern "C" {
void d4r_ngx_set_uint(void*, const char*, unsigned int);
void d4r_ngx_set_int(void*, const char*, int);
void d4r_ngx_set_float(void*, const char*, float);
void d4r_ngx_set_void(void*, const char*, void*);
}
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
static D4rVkHandles H;
#define VKF(name) static PFN_vk##name vk##name;
VKF(CreateBuffer) VKF(DestroyBuffer) VKF(GetBufferMemoryRequirements) VKF(AllocateMemory) VKF(BindBufferMemory)
VKF(MapMemory) VKF(CmdCopyImageToBuffer) VKF(CmdCopyBufferToImage) VKF(CmdPipelineBarrier) VKF(GetPhysicalDeviceMemoryProperties)
#undef VKF
static VkPhysicalDeviceMemoryProperties g_memory;

static VkBuffer hostBuffer(VkDeviceSize bytes, VkBufferUsageFlags usage, void** map)
{
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = bytes; bi.usage = usage;
    VkBuffer b; REQUIRE(vkCreateBuffer(H.device, &bi, nullptr, &b) == VK_SUCCESS);
    VkMemoryRequirements r; vkGetBufferMemoryRequirements(H.device, b, &r);
    uint32_t type = UINT32_MAX;
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < g_memory.memoryTypeCount; ++i)
        if ((r.memoryTypeBits >> i & 1) && (g_memory.memoryTypes[i].propertyFlags & want) == want) { type = i; break; }
    REQUIRE(type != UINT32_MAX);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = r.size; ai.memoryTypeIndex = type;
    VkDeviceMemory m; REQUIRE(vkAllocateMemory(H.device, &ai, nullptr, &m) == VK_SUCCESS);
    REQUIRE(vkBindBufferMemory(H.device, b, m, 0) == VK_SUCCESS);
    REQUIRE(vkMapMemory(H.device, m, 0, VK_WHOLE_SIZE, 0, map) == VK_SUCCESS);
    return b;
}
static ID3D11Texture2D* tex(ID3D11Device* d, UINT w, UINT h, DXGI_FORMAT f, UINT bind, D3D11_USAGE usage = D3D11_USAGE_DEFAULT, UINT cpu = 0)
{
    D3D11_TEXTURE2D_DESC desc = {}; desc.Width = w; desc.Height = h; desc.MipLevels = desc.ArraySize = 1; desc.Format = f;
    desc.SampleDesc.Count = 1; desc.Usage = usage; desc.BindFlags = bind; desc.CPUAccessFlags = cpu;
    ID3D11Texture2D* t = nullptr; REQUIRE(SUCCEEDED(d->CreateTexture2D(&desc, nullptr, &t))); return t;
}
static uint32_t pat(uint32_t salt, uint32_t f, uint32_t x, uint32_t y)
{
    uint32_t v = x * 73856093u ^ y * 19349663u ^ (f + 1) * 83492791u ^ salt; v ^= v >> 15; v *= 0x2c1b3c6du; v ^= v >> 12; return v;
}
static uint64_t fnv(const void* p, size_t n)
{
    uint64_t h = 1469598103934665603ull; const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; } return h;
}

static int runSync(ID3D11Device* dev, ID3D11DeviceContext* ctx, unsigned frames, UINT W, UINT Ht)
{
    ID3D11Texture2D* in = tex(dev, W, Ht, DXGI_FORMAT_R32_UINT, D3D11_BIND_SHADER_RESOURCE);
    ID3D11Texture2D* out = tex(dev, W, Ht, DXGI_FORMAT_R32_UINT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);
    ID3D11UnorderedAccessView* uav = nullptr; REQUIRE(SUCCEEDED(dev->CreateUnorderedAccessView(out, nullptr, &uav)));
    // extra D3D11 traffic to keep the CS and submission threads busy around the evaluation
    ID3D11Texture2D* big[2] = {tex(dev, 2048, 2048, DXGI_FORMAT_R32_UINT, 0), tex(dev, 2048, 2048, DXGI_FORMAT_R32_UINT, 0)};
    ID3D11Texture2D* stage[4];
    for (auto& s : stage) s = tex(dev, W, Ht, DXGI_FORMAT_R32_UINT, 0, D3D11_USAGE_STAGING, D3D11_CPU_ACCESS_READ);
    const VkDeviceSize bytes = VkDeviceSize(W) * Ht * 4;
    VkBuffer up[2], down[4]; void* upMap[2]; void* downMap[4];
    for (int i = 0; i < 2; ++i) up[i] = hostBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &upMap[i]);
    for (int i = 0; i < 4; ++i) down[i] = hostBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &downMap[i]);
    std::vector<uint32_t> p(size_t(W) * Ht);
    unsigned badIn = 0, badOut = 0, checkedIn = 0, checkedOut = 0; double msSum = 0, msMax = 0;
    auto expectOut = [&](unsigned f, unsigned x, unsigned y) { return pat(0xA5A5A5A5u, f, x, y); };
    auto checkOut = [&](unsigned f) {
        D3D11_MAPPED_SUBRESOURCE m; REQUIRE(SUCCEEDED(ctx->Map(stage[f % 4], 0, D3D11_MAP_READ, 0, &m)));
        unsigned bad = 0, first = 0;
        for (UINT y = 0; y < Ht; ++y) {
            const auto* row = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(m.pData) + size_t(y) * m.RowPitch);
            for (UINT x = 0; x < W; ++x) if (row[x] != expectOut(f, x, y)) { if (!bad) first = y * W + x; ++bad; }
        }
        ctx->Unmap(stage[f % 4], 0); ++checkedOut;
        if (bad) { ++badOut; std::printf("OUT frame %u: %u bad pixels, first at %u\n", f, bad, first); }
    };
    auto checkIn = [&](unsigned f) {
        const auto* got = static_cast<const uint32_t*>(downMap[f % 4]); unsigned bad = 0;
        for (UINT y = 0; y < Ht; ++y) for (UINT x = 0; x < W; ++x) if (got[size_t(y) * W + x] != pat(0x1234567u, f, x, y)) ++bad;
        ++checkedIn; if (bad) { ++badIn; std::printf("IN frame %u: %u bad pixels\n", f, bad); }
    };
    for (unsigned f = 0; f < frames; ++f)
    {
        // D3D11 side of frame f: new input, a clear of the output, and unrelated heavy copies
        for (UINT y = 0; y < Ht; ++y) for (UINT x = 0; x < W; ++x) p[size_t(y) * W + x] = pat(0x1234567u, f, x, y);
        ctx->UpdateSubresource(in, 0, nullptr, p.data(), W * 4, 0);
        const UINT dead[4] = {0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};
        ctx->ClearUnorderedAccessViewUint(uav, dead);
        ctx->CopyResource(big[f & 1], big[~f & 1]);
        // our own upload buffer for this frame (its previous user, f-2, finished before begin_eval(f-1) returned)
        auto* u = static_cast<uint32_t*>(upMap[f & 1]);
        for (UINT y = 0; y < Ht; ++y) for (UINT x = 0; x < W; ++x) u[size_t(y) * W + x] = expectOut(f, x, y);
        D4rVkImage vin = {}, vout = {}; vout.write = true;
        REQUIRE(d4r_d11_import_texture(in, &vin) && d4r_d11_import_texture(out, &vout));
        REQUIRE((vout.usage & VK_IMAGE_USAGE_STORAGE_BIT) && (vin.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT));
        REQUIRE(d4r_d11_begin_eval(ctx));
        if (f) checkIn(f - 1); // begin_eval waited for frame f-1's submission
        VkCommandBuffer cmd = d4r_d11_eval_cmd(); REQUIRE(cmd);
        VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; b.image = vin.image; b.subresourceRange = vin.range;
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT; b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.oldLayout = vin.layout; b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        VkBufferImageCopy c = {}; c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; c.imageExtent = {W, Ht, 1};
        vkCmdCopyImageToBuffer(cmd, vin.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, down[f % 4], 1, &c);
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; b.newLayout = vin.layout;
        b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT; b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        vkCmdCopyBufferToImage(cmd, up[f & 1], vout.image, vout.layout, 1, &c);
        REQUIRE(d4r_d11_end_eval(ctx));
        const double ms = d4r_d11_last_submit_ms(); msSum += ms; msMax = std::max(msMax, ms);
        // D3D11 reads OUT right after: ordered after our submission by the shared queue
        ctx->CopyResource(stage[f % 4], out);
        if (f >= 2) checkOut(f - 2); // pipelined: the readback of f-2 is mapped while f-1, f are in flight
    }
    REQUIRE(d4r_d11_begin_eval(ctx)); // waits for the last submission
    VkCommandBuffer cmd = d4r_d11_eval_cmd(); (void)cmd;
    REQUIRE(d4r_d11_end_eval(ctx));
    checkIn(frames - 1);
    for (unsigned f = frames > 2 ? frames - 2 : 0; f < frames; ++f) checkOut(f);
    std::printf("sync %ux%u: %u frames; D3D11->Vulkan %u/%u frames bad; Vulkan->D3D11 %u/%u frames bad; bridge begin..submit "
                "CPU %.3f ms mean, %.3f ms max\n", W, Ht, frames, badIn, checkedIn, badOut, checkedOut, msSum / frames, msMax);
    std::puts(badIn || badOut ? "RESULT FAIL" : "RESULT PASS");
    return badIn || badOut ? 1 : 0;
}

using Result = unsigned int;
struct Handle { unsigned int id; };
static uint16_t half(float v) { _Float16 h = static_cast<_Float16>(v); uint16_t b; std::memcpy(&b, &h, 2); return b; }

static int runEngine(ID3D11Device* dev, ID3D11DeviceContext* ctx, HMODULE shim, unsigned frames, UINT W, UINT Ht, UINT OW, UINT OH, bool serial)
{
#define NGX(name, type) auto name = reinterpret_cast<type>(reinterpret_cast<void*>(GetProcAddress(shim, "NVSDK_NGX_VULKAN_" #name))); REQUIRE(name);
    NGX(Init, Result (*)(unsigned long long, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice, PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, const void*, unsigned int))
    NGX(GetCapabilityParameters, Result (*)(void**)) NGX(CreateFeature, Result (*)(VkCommandBuffer, unsigned int, void*, Handle**))
    NGX(EvaluateFeature, Result (*)(VkCommandBuffer, const Handle*, void*, void*)) NGX(ReleaseFeature, Result (*)(Handle*))
    NGX(Shutdown, Result (*)())
#undef NGX
    wchar_t dataPath[MAX_PATH] = L"."; GetTempPathW(MAX_PATH, dataPath);
    REQUIRE(Init(100899111ULL, dataPath, H.instance, H.physical, H.device, H.getInstanceProcAddr, H.getDeviceProcAddr, nullptr, 0x14) == 1);
    void* params = nullptr; REQUIRE(GetCapabilityParameters(&params) == 1);
    d4r_ngx_set_uint(params, "Width", W); d4r_ngx_set_uint(params, "Height", Ht);
    d4r_ngx_set_uint(params, "OutWidth", OW); d4r_ngx_set_uint(params, "OutHeight", OH);
    d4r_ngx_set_int(params, "PerfQualityValue", 2);
    const char* flags = std::getenv("D4R_HARNESS_CREATE_FLAGS");
    d4r_ngx_set_int(params, "DLSS.Feature.Create.Flags", flags ? int(std::strtol(flags, nullptr, 0)) : 0x6b);
    Handle* handle = nullptr;
    ID3D11Texture2D* color = tex(dev, W, Ht, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D11_BIND_SHADER_RESOURCE);
    ID3D11Texture2D* depth = tex(dev, W, Ht, DXGI_FORMAT_R32_FLOAT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET);
    ID3D11Texture2D* motion = tex(dev, W, Ht, DXGI_FORMAT_R16G16_FLOAT, D3D11_BIND_SHADER_RESOURCE);
    ID3D11Texture2D* out = tex(dev, OW, OH, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);
    ID3D11RenderTargetView* depthRtv = nullptr; REQUIRE(SUCCEEDED(dev->CreateRenderTargetView(depth, nullptr, &depthRtv)));
    ID3D11Texture2D* stage[4];
    for (auto& s : stage) s = tex(dev, OW, OH, DXGI_FORMAT_R16G16B16A16_FLOAT, 0, D3D11_USAGE_STAGING, D3D11_CPU_ACCESS_READ);
    const char* hashFile = std::getenv("D4R_HARNESS_HASH_FILE");
    FILE* hf = hashFile ? std::fopen(hashFile, "w") : nullptr;
    std::vector<uint16_t> colorData(size_t(W) * Ht * 4), motionData(size_t(W) * Ht * 2);
    const float pan = 3.0f; // output pixels per frame
    auto pattern = [](float x, float y, int c) {
        const float checker = (int(std::floor(x / 24)) + int(std::floor(y / 24))) & 1 ? 0.8f : 0.2f;
        const float waves = 0.5f + 0.5f * std::sin(x * 0.045f + c * 1.7f) * std::cos(y * 0.031f - c);
        return 0.55f * checker + 0.45f * waves; };
    unsigned nonzero = 0, bad = 0; double msSum = 0, msMax = 0; unsigned checked = 0;
    auto readFrame = [&](unsigned f) {
        D3D11_MAPPED_SUBRESOURCE m; REQUIRE(SUCCEEDED(ctx->Map(stage[f % 4], 0, D3D11_MAP_READ, 0, &m)));
        uint64_t h = 1469598103934665603ull; unsigned nz = 0, nf = 0;
        for (UINT y = 0; y < OH; ++y) {
            const auto* row = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(m.pData) + size_t(y) * m.RowPitch);
            h ^= fnv(row, size_t(OW) * 8); h *= 1099511628211ull;
            for (UINT i = 0; i < OW * 4; ++i) { nz += (row[i] & 0x7fff) != 0; nf += (row[i] & 0x7c00) == 0x7c00; }
        }
        ctx->Unmap(stage[f % 4], 0);
        if (hf) std::fprintf(hf, "%u %016llx\n", f, static_cast<unsigned long long>(h));
        nonzero += nz != 0; bad += nf != 0; ++checked;
    };
    for (unsigned f = 0; f < frames; ++f)
    {
        const float shift = float(f) * pan;
        for (UINT y = 0; y < Ht; ++y) for (UINT x = 0; x < W; ++x) for (int c = 0; c < 4; ++c)
            colorData[(size_t(y) * W + x) * 4 + c] = half(c == 3 ? 1.0f : pattern((x + 0.5f) * OW / W - shift, (y + 0.5f) * OH / Ht, c));
        for (size_t j = 0; j < size_t(W) * Ht; ++j) { motionData[j * 2] = half(f ? -pan * W / OW : 0.0f); motionData[j * 2 + 1] = 0; }
        ctx->UpdateSubresource(color, 0, nullptr, colorData.data(), W * 8, 0);
        ctx->UpdateSubresource(motion, 0, nullptr, motionData.data(), W * 4, 0);
        const float d[4] = {0.5f, 0, 0, 0}; ctx->ClearRenderTargetView(depthRtv, d);
        D4rVkImage vc = {}, vd = {}, vm = {}, vo = {}; vo.write = true;
        REQUIRE(d4r_d11_import_texture(color, &vc) && d4r_d11_import_texture(depth, &vd) && d4r_d11_import_texture(motion, &vm) &&
                d4r_d11_import_texture(out, &vo));
        REQUIRE(d4r_d11_begin_eval(ctx));
        VkCommandBuffer cmd = d4r_d11_eval_cmd();
        if (f == 0) {
            REQUIRE(CreateFeature(cmd, 1, params, &handle) == 1);
        }
        NgxVkResource res[4]; D4rVkImage* src[4] = {&vc, &vd, &vm, &vo}; const char* names[4] = {"Color", "Depth", "MotionVectors", "Output"};
        for (int i = 0; i < 4; ++i) {
            res[i] = {}; auto& im = res[i].resource.image;
            im.view = src[i]->view; im.image = src[i]->image; im.range = src[i]->range; im.format = src[i]->format;
            im.width = src[i]->width; im.height = src[i]->height; res[i].type = 0; res[i].readWrite = i == 3;
            d4r_ngx_set_void(params, names[i], &res[i]);
        }
        d4r_ngx_set_int(params, "Reset", f == 0);
        REQUIRE(EvaluateFeature(cmd, handle, params, nullptr) == 1);
        REQUIRE(d4r_d11_end_eval(ctx));
        const double ms = d4r_d11_last_submit_ms(); msSum += ms; msMax = std::max(msMax, ms);
        ctx->CopyResource(stage[f % 4], out);
        if (serial) readFrame(f); else if (f >= 2) readFrame(f - 2);
    }
    if (!serial) for (unsigned f = frames > 2 ? frames - 2 : 0; f < frames; ++f) readFrame(f);
    if (hf) std::fclose(hf);
    std::printf("engine %ux%u -> %ux%u, %u frames (%s): %u/%u frames non-black, %u frames with non-finite; bridge CPU %.3f ms mean, %.3f max\n",
                W, Ht, OW, OH, frames, serial ? "serial" : "pipelined", nonzero, checked, bad, msSum / frames, msMax);
    ReleaseFeature(handle);
    std::puts(bad || !nonzero ? "RESULT FAIL" : "RESULT PASS");
    return bad || !nonzero ? 1 : 0;
}

int main(int argc, char** argv)
{
    if (argc < 4) { std::fputs("usage: d3d11_bridge_harness SHIM_DLL sync|engine FRAMES [W H [OW OH]] [serial]\n", stderr); return 2; }
    // Wine/Proton does not forward the console reliably: D4R_HARNESS_LOG=<file> sends stdout and stderr there
    if (const char* log = std::getenv("D4R_HARNESS_LOG")) { std::freopen(log, "w", stdout); std::freopen(log, "a", stderr); }
    const bool engine = !std::strcmp(argv[2], "engine"); const unsigned frames = unsigned(std::atoi(argv[3]));
    UINT W = 960, Ht = 540, OW = 1920, OH = 1080; bool serial = false;
    int a = 4; UINT* dims[4] = {&W, &Ht, &OW, &OH}; int d = 0;
    for (; a < argc; ++a) { if (!std::strcmp(argv[a], "serial")) serial = true; else if (d < 4) *dims[d++] = UINT(std::atoi(argv[a])); }
    if (engine && d < 4) { OW = W * 2; OH = Ht * 2; }
    HMODULE shim = engine ? LoadLibraryA(argv[1]) : nullptr;
    if (engine && !shim) { std::fprintf(stderr, "DLL load %lu\n", GetLastError()); return 1; }
    ID3D11Device* dev = nullptr; ID3D11DeviceContext* ctx = nullptr; D3D_FEATURE_LEVEL level;
    const D3D_FEATURE_LEVEL want = D3D_FEATURE_LEVEL_11_0;
    REQUIRE(SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, &want, 1, D3D11_SDK_VERSION, &dev, &level, &ctx)));
    REQUIRE(d4r_d11_bridge_init(dev));
    REQUIRE(d4r_d11_vk_handles(&H));
    auto dp = H.getDeviceProcAddr; auto ip = H.getInstanceProcAddr;
#define L(name) vk##name = reinterpret_cast<PFN_vk##name>(dp(H.device, "vk" #name)); REQUIRE(vk##name);
    L(CreateBuffer) L(DestroyBuffer) L(GetBufferMemoryRequirements) L(AllocateMemory) L(BindBufferMemory) L(MapMemory)
    L(CmdCopyImageToBuffer) L(CmdCopyBufferToImage) L(CmdPipelineBarrier)
#undef L
    vkGetPhysicalDeviceMemoryProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(ip(H.instance, "vkGetPhysicalDeviceMemoryProperties"));
    vkGetPhysicalDeviceMemoryProperties(H.physical, &g_memory);
    VkPhysicalDeviceProperties props; reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(ip(H.instance, "vkGetPhysicalDeviceProperties"))(H.physical, &props);
    std::printf("device: %s, queue family %u\n", props.deviceName, H.queueFamily);
    const int rc = engine ? runEngine(dev, ctx, shim, frames, W, Ht, OW, OH, serial) : runSync(dev, ctx, frames, W, Ht);
    std::fflush(stdout);
    return rc;
}
