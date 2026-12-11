// See d4r_d3d11_bridge.h. DXVK's stock IDXGIVkInterop* interfaces only; no DXVK-private calls.
#include "d4r_d3d11_bridge.h"
#include <windows.h>
#include <dxgi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <mutex>
#include <vector>

// DXVK's interop interfaces (dxvk/src/dxgi/dxgi_interfaces.h, zlib licence), declared here to avoid its headers.
struct IDXGIVkInteropDevice : public IUnknown
{
    virtual void STDMETHODCALLTYPE GetVulkanHandles(VkInstance*, VkPhysicalDevice*, VkDevice*) = 0;
    virtual void STDMETHODCALLTYPE GetSubmissionQueue(VkQueue*, uint32_t*) = 0;
    virtual void STDMETHODCALLTYPE TransitionSurfaceLayout(void*, const VkImageSubresourceRange*, VkImageLayout, VkImageLayout) = 0;
    virtual void STDMETHODCALLTYPE FlushRenderingCommands() = 0;
    virtual void STDMETHODCALLTYPE LockSubmissionQueue() = 0;
    virtual void STDMETHODCALLTYPE ReleaseSubmissionQueue() = 0;
};
struct IDXGIVkInteropSurface : public IUnknown
{
    virtual HRESULT STDMETHODCALLTYPE GetDevice(IDXGIVkInteropDevice**) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetVulkanImageInfo(VkImage*, VkImageLayout*, VkImageCreateInfo*) = 0;
};

static const GUID kInteropDevice = {0xe2ef5fa5, 0xdc21, 0x4af7, {0x90, 0xc4, 0xf6, 0x7e, 0xf6, 0xa0, 0x93, 0x23}};
static const GUID kInteropSurface = {0x5546cf8c, 0x77e7, 0x4341, {0xb0, 0x5d, 0x8d, 0x4d, 0x50, 0x00, 0xe7, 0x7d}};
namespace {
struct Entry
{
    ID3D11Texture2D* texture = nullptr; // a reference: keeps the VkImage alive while we use it
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageLayout rest = VK_IMAGE_LAYOUT_UNDEFINED, eval = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    bool active = false;
    uint64_t lastUse = 0;
};
struct Bridge
{
    std::mutex mutex;
    IDXGIVkInteropDevice* interop = nullptr;
    D4rVkHandles h = {};
    HMODULE vulkan = nullptr;
    PFN_vkCreateImageView createView; PFN_vkDestroyImageView destroyView;
    PFN_vkCreateCommandPool createPool; PFN_vkDestroyCommandPool destroyPool;
    PFN_vkAllocateCommandBuffers allocate; PFN_vkResetCommandBuffer reset;
    PFN_vkBeginCommandBuffer begin; PFN_vkEndCommandBuffer end;
    PFN_vkCmdPipelineBarrier barrier; PFN_vkQueueSubmit submit;
    PFN_vkCreateFence createFence; PFN_vkDestroyFence destroyFence;
    PFN_vkWaitForFences waitFences; PFN_vkResetFences resetFences;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool fenceBusy = false, recording = false, ready = false;
    std::vector<Entry> entries;
    uint64_t tick = 0;
    double submitMs = 0;
} g;

bool depthFormat(VkFormat f)
{
    return f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D32_SFLOAT_S8_UINT ||
           f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_X8_D24_UNORM_PACK32 || f == VK_FORMAT_D16_UNORM_S8_UINT;
}
// D4R_D11_BRIDGE_NO_SYNC=1: test only, skips the flush and the queue lock; the harness must then report stale data
bool noSync() { static const bool v = std::getenv("D4R_D11_BRIDGE_NO_SYNC") != nullptr; return v; }
void logf(const char* what) { std::fprintf(stderr, "d4r d3d11 bridge: %s\n", what); }
void waitIdleFence()
{
    if (g.fenceBusy) { g.waitFences(g.h.device, 1, &g.fence, VK_TRUE, UINT64_MAX); g.fenceBusy = false; }
}
void dropEntry(Entry& e)
{
    if (e.view) g.destroyView(g.h.device, e.view, nullptr);
    if (e.texture) e.texture->Release();
    e = Entry{};
}
void barrierAll(VkCommandBuffer cmd, bool toEval)
{
    std::vector<VkImageMemoryBarrier> b;
    for (const Entry& e : g.entries)
    {
        if (!e.active) continue;
        VkImageMemoryBarrier m = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        // everything D3D11 did before is made available, and everything we did is made visible after
        m.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        m.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        m.oldLayout = toEval ? e.rest : e.eval; m.newLayout = toEval ? e.eval : e.rest;
        m.srcQueueFamilyIndex = m.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        m.image = e.image; m.subresourceRange = {e.aspect, 0, 1, 0, 1};
        b.push_back(m);
    }
    VkMemoryBarrier mem = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mem.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT; mem.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    g.barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mem, 0, nullptr,
              static_cast<uint32_t>(b.size()), b.data());
}
} // namespace

extern "C" bool d4r_d11_bridge_init(ID3D11Device* device)
{
    std::lock_guard<std::mutex> lock(g.mutex);
    if (g.ready) return true;
    if (!device) return false;
    IDXGIVkInteropDevice* interop = nullptr;
    if (FAILED(device->QueryInterface(kInteropDevice, reinterpret_cast<void**>(&interop))) || !interop)
    { logf("the device has no IDXGIVkInteropDevice (not DXVK)"); return false; }
    g.vulkan = LoadLibraryA("vulkan-1.dll");
    auto gipa = g.vulkan ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        reinterpret_cast<void*>(GetProcAddress(g.vulkan, "vkGetInstanceProcAddr"))) : nullptr;
    if (!gipa) { interop->Release(); logf("no vulkan-1.dll"); return false; }
    interop->GetVulkanHandles(&g.h.instance, &g.h.physical, &g.h.device);
    interop->GetSubmissionQueue(&g.h.queue, &g.h.queueFamily);
    g.h.getInstanceProcAddr = gipa;
    g.h.getDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(g.h.instance, "vkGetDeviceProcAddr"));
#define DP(field, name) g.field = reinterpret_cast<PFN_vk##name>(g.h.getDeviceProcAddr(g.h.device, "vk" #name)); if (!g.field) return false;
    DP(createView, CreateImageView) DP(destroyView, DestroyImageView) DP(createPool, CreateCommandPool)
    DP(destroyPool, DestroyCommandPool) DP(allocate, AllocateCommandBuffers) DP(reset, ResetCommandBuffer)
    DP(begin, BeginCommandBuffer) DP(end, EndCommandBuffer) DP(barrier, CmdPipelineBarrier) DP(submit, QueueSubmit)
    DP(createFence, CreateFence) DP(destroyFence, DestroyFence) DP(waitFences, WaitForFences) DP(resetFences, ResetFences)
#undef DP
    VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; pi.queueFamilyIndex = g.h.queueFamily;
    VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
    VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (g.createPool(g.h.device, &pi, nullptr, &g.pool) != VK_SUCCESS) return false;
    ai.commandPool = g.pool;
    if (g.allocate(g.h.device, &ai, &g.cmd) != VK_SUCCESS || g.createFence(g.h.device, &fi, nullptr, &g.fence) != VK_SUCCESS)
        return false;
    g.interop = interop;
    g.ready = true;
    return true;
}

extern "C" bool d4r_d11_vk_handles(D4rVkHandles* out)
{
    if (!g.ready || !out) return false;
    *out = g.h;
    return true;
}

extern "C" bool d4r_d11_import_texture(ID3D11Texture2D* texture, D4rVkImage* out)
{
    std::lock_guard<std::mutex> lock(g.mutex);
    if (!g.ready || !texture || !out) return false;
    if (g.recording) { logf("import_texture between begin_eval and end_eval"); return false; }
    IDXGIVkInteropSurface* surface = nullptr;
    if (FAILED(texture->QueryInterface(kInteropSurface, reinterpret_cast<void**>(&surface))) || !surface)
        return false;
    VkImage image = VK_NULL_HANDLE; VkImageLayout rest = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageCreateInfo info = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    const HRESULT hr = surface->GetVulkanImageInfo(&image, &rest, &info); // also pins the image (no relocation)
    surface->Release();
    if (FAILED(hr) || !image || info.imageType != VK_IMAGE_TYPE_2D || info.mipLevels != 1 || info.arrayLayers != 1 ||
        info.samples != VK_SAMPLE_COUNT_1_BIT)
        return false;
    const bool write = out->write;
    // A typeless DXGI texture is created by DXVK as one format (R16G16_TYPELESS -> UNORM) with views of the others
    // allowed; the caller asks for the one the game means (MotionVectors: float) when the image can be viewed so.
    // DXVK's interop reports flags = 0 whatever the image was created with, so the caller (which knows the DXGI
    // format is typeless) is trusted: DXVK creates every typeless resource with the whole format family viewable.
    VkFormat viewFormat = out->format != VK_FORMAT_UNDEFINED ? out->format : info.format;
    // the game's lifetime for its textures is not ours: drop views of images that may be gone, once the GPU is idle
    Entry* entry = nullptr;
    for (Entry& e : g.entries) if (e.texture == texture && e.image == image && e.format == viewFormat) { entry = &e; break; }
    if (!entry)
    {
        if (g.entries.size() >= 64)
        {
            waitIdleFence();
            for (Entry& e : g.entries) if (!e.active && e.lastUse + 64 < g.tick) dropEntry(e);
            g.entries.erase(std::remove_if(g.entries.begin(), g.entries.end(), [](const Entry& e) { return !e.texture; }),
                            g.entries.end());
        }
        Entry e;
        e.texture = texture; texture->AddRef();
        e.image = image; e.format = viewFormat;
        e.aspect = depthFormat(viewFormat) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = image; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = viewFormat;
        vi.subresourceRange = {e.aspect, 0, 1, 0, 1};
        if (g.createView(g.h.device, &vi, nullptr, &e.view) != VK_SUCCESS) { texture->Release(); return false; }
        g.entries.push_back(e);
        entry = &g.entries.back();
    }
    entry->rest = rest;
    entry->eval = write ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    entry->active = true; entry->lastUse = g.tick;
    std::memset(out, 0, sizeof(*out));
    out->write = write; out->image = image; out->view = entry->view; out->format = viewFormat;
    out->width = info.extent.width; out->height = info.extent.height; out->usage = info.usage;
    out->layout = entry->eval; out->range = {entry->aspect, 0, 1, 0, 1};
    return true;
}

extern "C" bool d4r_d11_begin_eval(ID3D11DeviceContext*)
{
    std::lock_guard<std::mutex> lock(g.mutex);
    if (!g.ready || g.recording) return false;
    waitIdleFence(); // the single command buffer is reusable again
    // submits the game's pending commands to DXVK's queue and waits for its CS thread
    if (!noSync()) g.interop->FlushRenderingCommands();
    g.reset(g.cmd, 0);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (g.begin(g.cmd, &bi) != VK_SUCCESS) return false;
    barrierAll(g.cmd, true);
    g.recording = true;
    return true;
}

extern "C" VkCommandBuffer d4r_d11_eval_cmd(void) { return g.recording ? g.cmd : VK_NULL_HANDLE; }

extern "C" bool d4r_d11_end_eval(ID3D11DeviceContext*)
{
    std::lock_guard<std::mutex> lock(g.mutex);
    if (!g.ready || !g.recording) return false;
    LARGE_INTEGER t0, t1, f; QueryPerformanceCounter(&t0);
    barrierAll(g.cmd, false);
    const bool ok = g.end(g.cmd) == VK_SUCCESS;
    g.recording = false;
    if (ok)
    {
        // anything the game issued meanwhile goes to the queue before ours is locked in; then ours, then the game's next work
        if (!noSync()) g.interop->FlushRenderingCommands();
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &g.cmd;
        g.resetFences(g.h.device, 1, &g.fence);
        if (!noSync()) g.interop->LockSubmissionQueue();
        const VkResult r = g.submit(g.h.queue, 1, &si, g.fence);
        if (!noSync()) g.interop->ReleaseSubmissionQueue();
        g.fenceBusy = r == VK_SUCCESS;
        if (r != VK_SUCCESS) logf("vkQueueSubmit failed");
    }
    ++g.tick;
    for (Entry& e : g.entries) e.active = false;
    QueryPerformanceCounter(&t1); QueryPerformanceFrequency(&f);
    g.submitMs = 1000.0 * double(t1.QuadPart - t0.QuadPart) / double(f.QuadPart);
    return ok && g.fenceBusy;
}

extern "C" double d4r_d11_last_submit_ms(void) { return g.submitMs; }

extern "C" void d4r_d11_bridge_shutdown(void)
{
    std::lock_guard<std::mutex> lock(g.mutex);
    if (!g.ready) return;
    waitIdleFence();
    for (Entry& e : g.entries) dropEntry(e);
    g.entries.clear();
    g.destroyFence(g.h.device, g.fence, nullptr);
    g.destroyPool(g.h.device, g.pool, nullptr);
    g.interop->Release();
    g.interop = nullptr; g.ready = false;
}
