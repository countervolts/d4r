#pragma once
// DXVK resource bridge for DLSS in D3D11 games (Wine/Proton). Gives d4r's Vulkan frontend/engine the game's D3D11
// textures as VkImages on DXVK's own VkDevice/queue, and keeps D3D11 and Vulkan work correctly ordered.
// Requires a DXVK whose device enables the engine's features (patches/dxvk/0001, run with D4R_DXVK_ENGINE=1).
// Not thread-safe against itself: one evaluation at a time (begin_eval .. end_eval on one thread).
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>
#include <d3d11.h>

struct D4rVkImage
{
    // in, optional: set true before import for a texture the engine writes (the output); inputs leave it false
    bool write;
    // out
    VkImage image;
    VkImageView view;            // whole-image 2D view in `format`, owned by the bridge
    VkFormat format;
    uint32_t width, height;
    VkImageUsageFlags usage;     // as DXVK created the image (SAMPLED / STORAGE depend on the D3D11 bind flags)
    VkImageLayout layout;        // layout the image is in between begin_eval and end_eval:
                                 // GENERAL for write, SHADER_READ_ONLY_OPTIMAL otherwise
    VkImageSubresourceRange range;
};

struct D4rVkHandles
{
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t queueFamily;
    PFN_vkGetInstanceProcAddr getInstanceProcAddr;
    PFN_vkGetDeviceProcAddr getDeviceProcAddr;
};

#ifdef __cplusplus
extern "C" {
#endif
// Binds to the device's DXVK interop and creates the bridge's command pool. False when the device is not DXVK.
bool d4r_d11_bridge_init(ID3D11Device*);
// Vulkan handles of DXVK's device, for NVSDK_NGX_VULKAN_Init. Valid after a successful init.
bool d4r_d11_vk_handles(D4rVkHandles* out);
// A VkImage view of the texture. Call it every evaluation for every texture used (cheap, cached): the textures
// registered since the last end_eval are the ones moved to their evaluation layout. false: not a DXVK texture, or
// not 2D / single mip / single layer / multisampled.
bool d4r_d11_import_texture(ID3D11Texture2D*, D4rVkImage* out);
// Flushes the game's D3D11 work, starts the command buffer and moves the registered textures to their layouts.
bool d4r_d11_begin_eval(ID3D11DeviceContext*);
// The command buffer to record the evaluation into; non-null between begin_eval and end_eval.
VkCommandBuffer d4r_d11_eval_cmd(void);
// Moves the textures back, submits on DXVK's queue (locked), so D3D11 work issued afterwards runs after ours and
// sees our writes. wait=true also waits on the CPU for the GPU (used by the harness to read back).
bool d4r_d11_end_eval(ID3D11DeviceContext*);
// Milliseconds of the last end_eval's CPU time (flush + submit); 0 before the first.
double d4r_d11_last_submit_ms(void);
void d4r_d11_bridge_shutdown(void);
#ifdef __cplusplus
}
#endif
