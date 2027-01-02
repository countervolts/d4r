#include "runtime.h"
#include "rr_binding_cache.h"
#include "m_shared.h"
#include "vk_dispatch.h"
#include "view_bindings.h"
#include "rr_camera.h"
#include "vkhip/vkhip.h"
#include <atomic>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
extern "C" __declspec(dllimport) unsigned long __stdcall GetEnvironmentVariableA(const char*, char*, unsigned long);
#endif
// A setting the shim exports from d4r.ini (SetEnvironmentVariable, which the C runtime's getenv may not see).
static unsigned engine_env_uint(const char* name)
{
#ifdef _WIN32
    char value[32] = {};
    const unsigned long n = GetEnvironmentVariableA(name, value, sizeof(value));
    if (n == 0 || n >= sizeof(value)) return 0;
    return unsigned(std::strtoul(value, nullptr, 10));
#else
    const char* v = std::getenv(name);
    return v ? unsigned(std::strtoul(v, nullptr, 10)) : 0;
#endif
}

namespace d4r {
namespace {
bool noBufferRobustness = false;
void check(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) throw std::runtime_error(std::string(operation) + ": VkResult " + std::to_string(result));
}
#define VKCHECK(call) check((call), #call)
std::vector<char> read(const std::string& file) { return readFile(file); }
bool exists(const std::string& file) { return fileExists(file); }
// The driver, from VkPhysicalDeviceVulkan12Properties on a Vulkan 1.2 device: OptiScaler's Vulkan spoofing rewrites
// VkPhysicalDeviceDriverProperties to NVIDIA's for every caller in the game's process, the 1.2 core struct it leaves.
VkDriverId driverId(VkPhysicalDevice physical) {
    VkPhysicalDeviceProperties base{};
    vkGetPhysicalDeviceProperties(physical, &base);
    VkPhysicalDeviceVulkan12Properties v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    const bool core = base.apiVersion >= VK_API_VERSION_1_2;
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties.pNext = core ? static_cast<void*>(&v12) : static_cast<void*>(&driver);
    vkGetPhysicalDeviceProperties2(physical, &properties);
    return core ? v12.driverID : driver.driverID;
}
// rdna2.txt in a model folder (compile_k.py / compile_m.py --rdna2, compile_rr2.py D4R_RR_G10_LEAN=1): what the RDNA2 build
// of the model needs from, or allows, the runtime (docs/rdna2-speedups.md). Words after the header line "D4RRDNA2":
//   overlap          the layers of the v_dot2 network run in two overlapping bands (Overlap below)
//   light-barriers   no L2 write-back between compute stages (LightBarriers below)
//   fixed-ranges N   M / L: layer_m_rdna2.comp's int8 ranges, three numbers a layer (m_shared.h foldRdna2Weights)
//   folded-outer     L: layer_l_rdna2.comp's folded matrices
//   tok8 1           M: the *_tok8.spv stages, with m_tok8_ranges.txt beside them (m_shared.h foldTok8). The number is that of the formats
//                    the shaders and foldTok8 share: raise it here and in compile_m.py when one of them changes
// The first two depend on how RADV implements events and barriers, so another driver ignores them. The overlap waits on
// its events with a stage mask Vulkan does not allow (Overlap::wait) and is limited to the Mesa release it was checked
// with; D4R_ENGINE_OVERLAP=0 turns it off, 1 allows it on any RADV.
struct Rdna2Tuning {
    bool overlap = false, lightBarriers = false, foldedOuter = false, fixedRanges = false, tok8 = false;
    bool tokenScales = false, shortTiles = false, skipPadding = false;   // runtime_rr2.inc
    std::array<std::array<double, 3>, m_detail::MLayers> ranges{};
    static Rdna2Tuning load(VkPhysicalDevice physical, const std::string& directory) {
        Rdna2Tuning t;
        const std::string file = directory + "/rdna2.txt";
        if (!exists(file)) return t;
        const auto bytes = read(file);
        std::istringstream in(std::string(bytes.begin(), bytes.end()));
        std::string word;
        if (!(in >> word) || word != "D4RRDNA2") throw std::runtime_error("unsupported " + file);
        while (in >> word) {
            if (word == "overlap") t.overlap = true;
            else if (word == "light-barriers") t.lightBarriers = true;
            else if (word == "folded-outer") t.foldedOuter = true;
            else if (word == "tok8") {
                unsigned formats = 0;
                if (!(in >> formats) || formats != 1) throw std::runtime_error("unsupported tok8 formats in " + file + ": build the models again");
                t.tok8 = true;
            }
            else if (word == "token-scales") t.tokenScales = true;
            else if (word == "short-tiles") t.shortTiles = true;
            else if (word == "skip-padding") t.skipPadding = true;
            else if (word == "fixed-ranges") {
                t.fixedRanges = true;
                for (auto& layer : t.ranges) for (double& r : layer)
                    if (!(in >> r) || !(r > 0)) throw std::runtime_error("invalid fixed-ranges in " + file);
            }
            else throw std::runtime_error("unknown setting " + word + " in " + file);
        }
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(physical, &p);
        const bool radv = driverId(physical) == VK_DRIVER_ID_MESA_RADV;
        const char* env = std::getenv("D4R_ENGINE_OVERLAP");
        const bool checked = VK_API_VERSION_MAJOR(p.driverVersion) == 26 && VK_API_VERSION_MINOR(p.driverVersion) == 3;
        t.lightBarriers = t.lightBarriers && radv;
        t.overlap = t.overlap && radv && hasDispatchBase() && (env ? std::strcmp(env, "0") != 0 : checked);
        return t;
    }
    // M's and L's layers take four consecutive windows of the frame's list a workgroup (layer_m_rdna2.comp, layer_m_tok8.comp)
    bool packedWindows() const { return fixedRanges || tok8; }
    // the bands are dispatched with a base workgroup
    VkPipelineCreateFlags pipelineFlags() const { return overlap ? VK_PIPELINE_CREATE_DISPATCH_BASE_BIT : 0; }
};
// While one is alive with `on`, memoryBarrier leaves out the source access between compute stages: RADV then skips the L2
// write-back those barriers do not need (every stage reads through L2) and still waits and invalidates the L0 / L1 caches.
thread_local bool lightBarriers = false;
struct LightBarriers {
    const bool before = lightBarriers;
    explicit LightBarriers(bool on) { lightBarriers = on; }
    ~LightBarriers() { lightBarriers = before; }
    LightBarriers(const LightBarriers&) = delete;
};
// a compute pipeline can require this subgroup size
bool subgroupSizeSupported(VkPhysicalDevice physical, uint32_t size) {
    VkPhysicalDeviceSubgroupSizeControlProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &subgroup};
    vkGetPhysicalDeviceProperties2(physical, &props);
    return subgroup.minSubgroupSize <= size && size <= subgroup.maxSubgroupSize &&
           (subgroup.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
}
// The shaders for a 64-lane wave (layer_m64.comp, layer_k64.comp, rr/rr2_x.comp, rr/swin_x.comp) address a matrix's
// elements by hand, in RADV's lane order for RDNA4. The caller knows the GPU to be one: it runs FP8 matrices.
bool wave64Matrices(VkPhysicalDevice physical) {
    return driverId(physical) == VK_DRIVER_ID_MESA_RADV && subgroupSizeSupported(physical, 64);
}
// k_flow.glsl's KFlow: how a layer's windows wait for the previous layer's where no barrier separates the two (zero: they do
// not). inAt / outAt: the first flag word of the previous layer and of this one; gx, gy, sx, sy: the previous layer's
// window grid and shift; mode: its tokens are twice as fine (1, a patch merge) or half (2, a patch expand)
struct KLayerFlow { uint32_t inAt, outAt, gx, gy; int32_t sx, sy, mode, pad; };
constexpr uint32_t KFlagStride = 8;     // words per flag
struct LayerParams { KLayerParams layer; KLayerFlow flow; };   // the shaders without the wait read `layer` only
static_assert(offsetof(LayerParams, flow) == 448 && sizeof(LayerParams) == 480);
constexpr const auto& Names = KLayerNames;
constexpr const auto& Channels = KChannels;
struct Device {
    VkPhysicalDevice physical;
    VkDevice handle;
    VkPhysicalDeviceMemoryProperties memory;
    VkPhysicalDeviceProperties properties;
    bool coopmat = false, float8 = false;
    Device(VkPhysicalDevice physical, VkDevice device) : physical(physical), handle(device) {
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);
        vkGetPhysicalDeviceProperties(physical, &properties);
#ifndef D4R_ENGINE_VK_TABLE
        uint32_t count = 0;
        VKCHECK(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr));
        std::vector<VkExtensionProperties> extensions(count);
        VKCHECK(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()));
        coopmat = std::any_of(extensions.begin(), extensions.end(), [](const auto& extension) {
            return std::strcmp(extension.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0;
        });
        float8 = std::any_of(extensions.begin(), extensions.end(), [](const auto& extension) {
            return std::strcmp(extension.extensionName, "VK_EXT_shader_float8") == 0;
        });
        if (const char* force = std::getenv("D4R_RR_TEST_NO_COOPMAT"))
            if (std::strcmp(force, "1") == 0) coopmat = false;
#endif
        // The shim borrows a device whose enabled feature chain is unavailable here.
        // CNN stages use the extension-free flavor instead of assuming physical support
        // means VK_KHR_cooperative_matrix was enabled by the application.
    }
    // address: the memory can back buffers with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT (vkhip stages)
    VkDeviceMemory allocate(VkMemoryRequirements requirements, VkMemoryPropertyFlags flags, bool address = false) const {
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
            if ((requirements.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & flags) == flags) {
                VkMemoryAllocateFlagsInfo addressInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
                addressInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, address ? &addressInfo : nullptr};
                info.allocationSize = requirements.size; info.memoryTypeIndex = i;
                VkDeviceMemory result;
                VKCHECK(vkAllocateMemory(handle, &info, nullptr, &result));
                return result;
            }
        }
        throw std::runtime_error("no compatible Vulkan memory type");
    }
};
struct Buffer {
    const Device* device = nullptr;
    VkBuffer handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        if (!device) return;
        if (mapped) vkUnmapMemory(device->handle, memory);
        if (handle) vkDestroyBuffer(device->handle, handle, nullptr);
        if (memory) vkFreeMemory(device->handle, memory, nullptr);
    }
    // address: the buffer has a device address (address()), for the vkhip stages' kernel arguments
    void create(const Device& d, VkDeviceSize bytes, VkBufferUsageFlags usage, bool host = false, bool address = false) {
        device = &d; size = std::max<VkDeviceSize>(16, (bytes + 3) & ~VkDeviceSize(3));
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = size; info.usage = usage | (address ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0);
        VKCHECK(vkCreateBuffer(d.handle, &info, nullptr, &handle));
        VkMemoryRequirements requirements; vkGetBufferMemoryRequirements(d.handle, handle, &requirements);
        memory = d.allocate(requirements, host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                             : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, address);
        VKCHECK(vkBindBufferMemory(d.handle, handle, memory, 0));
        if (host) VKCHECK(vkMapMemory(d.handle, memory, 0, VK_WHOLE_SIZE, 0, &mapped));
    }
    VkDeviceAddress address() const {
        VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        info.buffer = handle;
        return vkGetBufferDeviceAddress(device->handle, &info);
    }
};
// A buffer's contents written into the command buffer itself (vkCmdUpdateBuffer, at most 65536 bytes a call), so no
// host-visible staging copy stays allocated; the host copy (padded to the buffer's size) is dropped once recorded
void recordContents(VkCommandBuffer cb, const Buffer& buffer, std::vector<char>& bytes) {
    bytes.resize(buffer.size);
    for (VkDeviceSize at = 0; at < bytes.size(); at += 65536)
        vkCmdUpdateBuffer(cb, buffer.handle, at, std::min<VkDeviceSize>(65536, bytes.size() - at), bytes.data() + at);
    std::vector<char>().swap(bytes);
}
struct Image {
    const Device* device = nullptr;
    VkImage handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView sample = VK_NULL_HANDLE, storage = VK_NULL_HANDLE;
    VkDeviceSize alignment = 1;     // createLinear
    uint32_t w = 0, h = 0;
    ~Image() {
        if (!device) return;
        if (storage && storage != sample) vkDestroyImageView(device->handle, storage, nullptr);
        if (sample) vkDestroyImageView(device->handle, sample, nullptr);
        if (handle) vkDestroyImage(device->handle, handle, nullptr);
        if (memory) vkFreeMemory(device->handle, memory, nullptr);
    }
    // A linear RGBA16F image for memory that something else owns and fills with rows of texels without padding. False where
    // the driver lays it out in any other way. bindTo() then puts it at the memory.
    bool createLinear(const Device& d, uint32_t width, uint32_t height) {
        constexpr VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT;
        constexpr VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        constexpr VkFormatFeatureFlags needed = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
        VkFormatProperties properties; vkGetPhysicalDeviceFormatProperties(d.physical, format, &properties);
        VkImageFormatProperties limits;
        if ((properties.linearTilingFeatures & needed) != needed ||
            vkGetPhysicalDeviceImageFormatProperties(d.physical, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR, usage, 0, &limits) != VK_SUCCESS ||
            width > limits.maxExtent.width || height > limits.maxExtent.height) return false;
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.imageType = VK_IMAGE_TYPE_2D; info.format = format; info.tiling = VK_IMAGE_TILING_LINEAR;
        info.extent = {width, height, 1}; info.mipLevels = info.arrayLayers = 1; info.samples = VK_SAMPLE_COUNT_1_BIT; info.usage = usage;
        VKCHECK(vkCreateImage(d.handle, &info, nullptr, &handle));
        device = &d; w = width; h = height;
        const VkImageSubresource part{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
        VkSubresourceLayout layout; vkGetImageSubresourceLayout(d.handle, handle, &part, &layout);
        VkMemoryRequirements requirements; vkGetImageMemoryRequirements(d.handle, handle, &requirements);
        // the first device-local memory type is the one vkhip's network lives in
        uint32_t type = 0;
        while (type < d.memory.memoryTypeCount && !(d.memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) ++type;
        alignment = requirements.alignment;
        return !layout.offset && layout.rowPitch == VkDeviceSize(width) * 8 && requirements.size <= layout.rowPitch * height &&
               type < d.memory.memoryTypeCount && (requirements.memoryTypeBits >> type & 1u);
    }
    void bindTo(VkDeviceMemory from, VkDeviceSize at) {
        if (at % alignment) throw std::runtime_error("memory offset does not suit a linear image");
        VKCHECK(vkBindImageMemory(device->handle, handle, from, at));
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = handle; view.viewType = VK_IMAGE_VIEW_TYPE_2D; view.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VKCHECK(vkCreateImageView(device->handle, &view, nullptr, &sample));
        storage = sample;
    }
    void create(const Device& d, uint32_t width, uint32_t height, bool luma = false, VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT) {
        device = &d; w = width; h = height;
        if (!w || !h || w > d.properties.limits.maxImageDimension2D || h > d.properties.limits.maxImageDimension2D)
            throw std::runtime_error("image dimensions exceed device limits");
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.flags = luma ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
        info.imageType = VK_IMAGE_TYPE_2D; info.format = luma ? VK_FORMAT_R16_SFLOAT : format;
        info.extent = {w, h, 1}; info.mipLevels = info.arrayLayers = 1; info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        VKCHECK(vkCreateImage(d.handle, &info, nullptr, &handle));
        VkMemoryRequirements requirements; vkGetImageMemoryRequirements(d.handle, handle, &requirements);
        memory = d.allocate(requirements, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VKCHECK(vkBindImageMemory(d.handle, handle, memory, 0));
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = handle; view.viewType = VK_IMAGE_VIEW_TYPE_2D; view.format = info.format;
        view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VKCHECK(vkCreateImageView(d.handle, &view, nullptr, &sample));
        storage = sample;
        if (luma) {
            view.format = VK_FORMAT_R16_UINT;
            VKCHECK(vkCreateImageView(d.handle, &view, nullptr, &storage));
        }
    }
};
void imageBarrier(VkCommandBuffer cb, VkImage image, VkImageLayout before, VkImageLayout after,
                  VkPipelineStageFlags source, VkPipelineStageFlags destination, VkAccessFlags src, VkAccessFlags dst) {
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.image = image; barrier.oldLayout = before; barrier.newLayout = after;
    barrier.srcAccessMask = src; barrier.dstAccessMask = dst;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cb, source, destination, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}
// An image created after recordInitialize (an output only some frames need): GENERAL and zero, as recordInitialize
// leaves its images; the caller's next barrier covers the clear
void clearNewImage(VkCommandBuffer cb, VkImage image) {
    VkClearColorValue zero{};
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    imageBarrier(cb, image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdClearColorImage(cb, image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
}
void memoryBarrier(VkCommandBuffer cb, VkPipelineStageFlags source, VkPipelineStageFlags destination,
                   VkAccessFlags src, VkAccessFlags dst) {
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    const bool light = lightBarriers && source == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT && destination == source;
    barrier.srcAccessMask = light ? 0 : src; barrier.dstAccessMask = dst;
    vkCmdPipelineBarrier(cb, source, destination, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}
struct Pipeline {
    VkDevice device = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptors = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline handle = VK_NULL_HANDLE;
    // K's input, output and exposure stages: the same shader with CANONICAL_INPUT (specialization constant 7)
    // false, for frames that do not take the conversion (no conversion code at all): see FrameFlagCanonicalColor
    VkPipeline f16Inputs = VK_NULL_HANDLE;
    // K's output stages: both again for a network that writes the compact head (HEAD32, specialization constant 8) or the
    // packed one (the *_packed.spv files): the one of the two that the model takes (Model::Impl::headValues)
    VkPipeline smallHead = VK_NULL_HANDLE, smallHeadF16 = VK_NULL_HANDLE;
    // output_k64.comp's: `handle` reads the 64-lane network's head, smallHead the compact one and this the whole one
    VkPipeline head40 = VK_NULL_HANDLE;
    ~Pipeline() {
        if (head40) vkDestroyPipeline(device, head40, nullptr);
        if (smallHead) vkDestroyPipeline(device, smallHead, nullptr);
        if (smallHeadF16) vkDestroyPipeline(device, smallHeadF16, nullptr);
        if (f16Inputs) vkDestroyPipeline(device, f16Inputs, nullptr);
        if (handle) vkDestroyPipeline(device, handle, nullptr);
        if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
        if (descriptors) vkDestroyDescriptorSetLayout(device, descriptors, nullptr);
    }
    static VkShaderModule load(VkDevice dev, const std::string& file) {
        auto bytes = read(file);
        if (bytes.size() % 4 || bytes.size() < 20) throw std::runtime_error("invalid SPIR-V: " + file);
        std::vector<uint32_t> code(bytes.size() / 4); std::memcpy(code.data(), bytes.data(), bytes.size());
        if (code[0] != 0x07230203) throw std::runtime_error("invalid SPIR-V magic: " + file);
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        si.codeSize = bytes.size(); si.pCode = code.data();
        VkShaderModule shader;
        VKCHECK(vkCreateShaderModule(dev, &si, nullptr, &shader));
        return shader;
    }
    // packedFile: the output stage for the packed head, whose pipelines become smallHead and smallHeadF16
    void create(VkDevice dev, const std::string& file, const std::vector<VkDescriptorType>& types,
                uint32_t subgroup, VkPipelineCache cache, VkPipelineCreateFlags flags = 0,
                const VkSpecializationInfo* specialization = nullptr, bool f16InputVariant = false, bool head32Variant = false,
                bool head16Default = false, const std::string& packedFile = {}) {
        device = dev;
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (uint32_t i = 0; i < types.size(); ++i)
            bindings.push_back({i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        VkDescriptorSetLayoutCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        di.bindingCount = static_cast<uint32_t>(bindings.size()); di.pBindings = bindings.data();
        VKCHECK(vkCreateDescriptorSetLayout(dev, &di, nullptr, &descriptors));
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount = 1; li.pSetLayouts = &descriptors;
        VKCHECK(vkCreatePipelineLayout(dev, &li, nullptr, &layout));
        VkShaderModule shader = load(dev, file);
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        required.requiredSubgroupSize = subgroup;
        VkPipelineRobustnessCreateInfoEXT robustness{VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT};
        robustness.storageBuffers = robustness.uniformBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, noBufferRobustness ? &robustness : nullptr};
        ci.layout = layout; ci.flags = flags;
        ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &required,
                    VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT, VK_SHADER_STAGE_COMPUTE_BIT, shader, "main", specialization};
        VkResult result = vkCreateComputePipelines(dev, cache, 1, &ci, nullptr, &handle);
        if (result == VK_SUCCESS && f16InputVariant) {
            const VkBool32 canonical = VK_FALSE;
            const VkSpecializationMapEntry entry{7, 0, sizeof(canonical)};
            const VkSpecializationInfo variant{1, &entry, sizeof(canonical), &canonical};
            ci.stage.pSpecializationInfo = &variant;
            result = vkCreateComputePipelines(dev, cache, 1, &ci, nullptr, &f16Inputs);
        }
        if (result == VK_SUCCESS && head32Variant) {
            const VkBool32 values[2] = {VK_FALSE, VK_TRUE};   // canonical input off, compact head on
            const VkSpecializationMapEntry entries[2] = {{8, sizeof(VkBool32), sizeof(VkBool32)}, {7, 0, sizeof(VkBool32)}};
            VkSpecializationInfo variant{1, entries, sizeof(values), values};
            ci.stage.pSpecializationInfo = &variant;
            result = vkCreateComputePipelines(dev, cache, 1, &ci, nullptr, &smallHead);
            if (result == VK_SUCCESS && f16InputVariant) {
                variant.mapEntryCount = 2;
                result = vkCreateComputePipelines(dev, cache, 1, &ci, nullptr, &smallHeadF16);
            }
        }
        if (head16Default) {
            const VkSpecializationMapEntry entry{8, 0, sizeof(uint32_t)};
            for (uint32_t head = 1; head <= 2 && result == VK_SUCCESS; ++head) {   // output_k64.comp HEAD
                const VkSpecializationInfo variant{1, &entry, sizeof(head), &head};
                ci.stage.pSpecializationInfo = &variant;
                result = vkCreateComputePipelines(dev, cache, 1, &ci, nullptr, head == 1 ? &smallHead : &head40);
            }
        }
        vkDestroyShaderModule(dev, shader, nullptr);
        if (result == VK_SUCCESS && !packedFile.empty()) {
            ci.stage.module = shader = load(dev, packedFile);
            const VkBool32 canonical = VK_FALSE;
            const VkSpecializationMapEntry entry{7, 0, sizeof(canonical)};
            const VkSpecializationInfo variant{1, &entry, sizeof(canonical), &canonical};
            ci.stage.pSpecializationInfo = specialization;
            result = vkCreateComputePipelines(dev, cache, 1, &ci, nullptr, &smallHead);
            ci.stage.pSpecializationInfo = &variant;
            if (result == VK_SUCCESS && f16InputVariant) result = vkCreateComputePipelines(dev, cache, 1, &ci, nullptr, &smallHeadF16);
            vkDestroyShaderModule(dev, shader, nullptr);
        }
        check(result, "vkCreateComputePipelines");
        if (const char* isaDir = std::getenv("D4R_TMP_ISA_DIR")) {   // TEMP diagnostic
            auto info = reinterpret_cast<PFN_vkGetShaderInfoAMD>(vkGetDeviceProcAddr(dev, "vkGetShaderInfoAMD"));
            size_t size = 0;
            if (info && info(dev, handle, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD, &size, nullptr) == VK_SUCCESS) {
                std::vector<char> text(size);
                info(dev, handle, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD, &size, text.data());
                std::string name = file.substr(file.find_last_of("/\\") + 1);
                std::ofstream(std::string(isaDir) + "/" + name + ".isa", std::ios::binary).write(text.data(), size);
            }
            VkShaderStatisticsInfoAMD st{};
            size = sizeof(st);
            if (info && info(dev, handle, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_STATISTICS_AMD, &size, &st) == VK_SUCCESS)
                std::fprintf(stderr, "ISA %s vgpr %u sgpr %u lds %u isa %zu\n", file.c_str(), st.resourceUsage.numUsedVgprs,
                             st.resourceUsage.numUsedSgprs, st.resourceUsage.ldsUsageSizeInBytes, st.resourceUsage.scratchMemUsageInBytes);
        }
    }
};
VkDescriptorSet descriptorSet(VkDevice device, VkDescriptorPool pool, VkDescriptorSetLayout layout) {
    VkDescriptorSetAllocateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    info.descriptorPool = pool; info.descriptorSetCount = 1; info.pSetLayouts = &layout;
    VkDescriptorSet result;
    VKCHECK(vkAllocateDescriptorSets(device, &info, &result));
    return result;
}
void bindBuffer(VkDevice device, VkDescriptorSet set, uint32_t binding, const Buffer& buffer, VkDeviceSize size = VK_WHOLE_SIZE) {
    VkDescriptorBufferInfo info{buffer.handle, 0, size};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set; write.dstBinding = binding; write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; write.pBufferInfo = &info;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
}
void bindImage(VkDevice device, VkDescriptorSet set, uint32_t binding, VkImageView view, VkSampler sampler = VK_NULL_HANDLE,
               VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL) {
    VkDescriptorImageInfo info{sampler, view, layout};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set; write.dstBinding = binding; write.descriptorCount = 1;
    write.descriptorType = sampler ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &info;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
}
void dispatch(VkCommandBuffer cb, const Pipeline& pipeline, VkDescriptorSet set, uint32_t x, uint32_t y, bool f16Inputs = false,
              uint32_t z = 1, unsigned head = 40) {   // head: the values per token of the head an output stage reads
    const VkPipeline handle = pipeline.head40 ? (head == 16 ? pipeline.handle : head == 32 ? pipeline.smallHead : pipeline.head40)
                              : head == 32 || head == PackedHead ? (f16Inputs && pipeline.smallHeadF16 ? pipeline.smallHeadF16 : pipeline.smallHead)
                                           : f16Inputs && pipeline.f16Inputs ? pipeline.f16Inputs : pipeline.handle;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, handle);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, 1, &set, 0, nullptr);
    vkCmdDispatch(cb, x, y, z);
}

// The layers in two bands of window rows, about 70 % and 30 %: the next layer's first band, which reads only rows the
// first band wrote, runs beside this layer's second band. A barrier between whole layers leaves the GPU half empty at
// every layer change. The work and the values are the same; only the waits differ. The network's buffers must not be
// reused within the two layers that can be in flight (Engine and MEngine then allocate more of them).
struct Overlap {
    struct Band { double end; VkEvent written; };        // every image row above `end` is written once the event is set
    static constexpr double LeastShare = 0.2;
    double firstShare = 0.7;         // (preset M: 0.8)
    static constexpr double All = 1e30;
    // a stage's workgroup rows: `px` image rows each, the first one starting `off` above the image; `pad` is how many
    // image rows a workgroup reads below its own
    struct Rows { double px, off = 0, pad = 0; };
    VkDevice device = VK_NULL_HANDLE;
    std::vector<VkEvent> events;
    size_t used = 0;
    std::vector<Band> previous;

    ~Overlap() { for (VkEvent e : events) vkDestroyEvent(device, e, nullptr); }
    // All GPU work before this must be complete (a full barrier precedes). The previous frame's events are reset at
    // DRAW_INDIRECT, which RADV writes from the micro engine, in order after that frame's waits; for TOP_OF_PIPE it
    // writes them from the prefetch parser, which can run ahead of those waits.
    void begin(VkCommandBuffer cb, VkDevice dev) {
        device = dev;
        waiting.clear();
        previous.clear();
        for (size_t i = 0; i < used; ++i) vkCmdResetEvent(cb, events[i], VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
        used = 0;
    }
    VkEvent signal(VkCommandBuffer cb) {
        if (used == events.size()) {
            VkEventCreateInfo ci{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
            VkEvent e;
            VKCHECK(vkCreateEvent(device, &ci, nullptr, &e));
            events.push_back(e);
        }
        vkCmdSetEvent(cb, events[used], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        return events[used++];
    }
    // The source stage should be the one the event was set with, COMPUTE_SHADER. RADV then also waits for every compute
    // dispatch before this point, the second band included, and nothing overlaps. With TOP_OF_PIPE it waits for the
    // event alone (radv_CmdWaitEvents2, Mesa 26.3), which is why Rdna2Tuning::load limits this to checked releases.
    static void wait(VkCommandBuffer cb, VkEvent e) {
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdWaitEvents(cb, 1, &e, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 1, &b, 0, nullptr, 0, nullptr);
    }
    // Diagonal order (bands > 2, small pictures, where one layer does not fill the GPU): the stages are collected, cut into up to
    // `bands` bands of rows each and sent in the order stage * Delta + band, so that parts of three or more stages are in flight.
    // Every band waits for the band of the stage before that completes the rows it reads. The same workgroups as in stage(),
    // in another order.
    struct Stage { VkPipeline pipeline; VkPipelineLayout layout; VkDescriptorSet set; uint32_t x, rows, z; Rows at; uint32_t packedX; };
    struct Piece { uint32_t first, last; int needs; double end; VkEvent written; bool sent; };
    std::vector<Stage> waiting;
    int bands = 2;                   // set by preset M for small pictures
    static constexpr int Delta = 3;
    static constexpr double Least = 0.1;
    static void dispatchRows(VkCommandBuffer cb, const Stage& s, uint32_t y0, uint32_t n) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 0, 1, &s.set, 0, nullptr);
        if (s.packedX) {
            const uint32_t a = y0 * s.packedX / 4, b = y0 + n == s.rows ? (s.rows * s.packedX + 3) / 4 : (y0 + n) * s.packedX / 4;
            if (b > a) vkCmdDispatchBase(cb, a, 0, 0, b - a, 1, 1);
        }
        else if (y0) vkCmdDispatchBase(cb, 0, y0, 0, s.x, n, s.z);
        else vkCmdDispatch(cb, s.x, n, s.z);
    }
    void sendAll(VkCommandBuffer cb) {
        std::vector<std::vector<Piece>> all;
        for (const Stage& s : waiting) {
            const auto end = [&](uint32_t r) { return r == s.rows ? All : double(s.packedX ? (r * s.packedX / 4 * 4) / s.packedX : r) * s.at.px - s.at.off; };
            const uint32_t least = std::max<uint32_t>(1, uint32_t(std::lround(Least * s.rows)));
            std::vector<Piece> now; uint32_t from = 0;
            if (all.empty()) now.push_back({0, s.rows, -1, All, VK_NULL_HANDLE, false});
            else for (size_t k = 0; k < all.back().size(); ++k) {
                const double have = all.back()[k].end;
                const uint32_t to = have >= All ? s.rows : uint32_t(std::clamp(std::floor((have + s.at.off - s.at.pad) / s.at.px), 0.0, double(s.rows)));
                // the mirrored rows at the top edge come from the same band
                if (to < s.rows && (to < from + least || s.rows - to < least || have < 2 * s.at.off + s.at.px / 8)) continue;
                if (to > from) { now.push_back({from, to, int(k), end(to), VK_NULL_HANDLE, false}); from = to; }
            }
            while (int(now.size()) < bands) {
                size_t big = 0;
                for (size_t k = 1; k < now.size(); ++k) if (now[k].last - now[k].first > now[big].last - now[big].first) big = k;
                Piece a = now[big], b = a;
                if (a.last - a.first < 2 * least) break;
                a.last = b.first = (a.first + a.last + 1) / 2; a.end = end(a.last);
                now[big] = a; now.insert(now.begin() + big + 1, b);
            }
            all.push_back(std::move(now));
        }
        const auto send = [&](auto&& self, size_t i, size_t j) -> void {
            Piece& b = all[i][j];
            if (b.sent) return;
            b.sent = true;
            if (b.needs >= 0) { self(self, i - 1, size_t(b.needs)); wait(cb, all[i - 1][size_t(b.needs)].written); }
            dispatchRows(cb, waiting[i], b.first, b.last - b.first);
            b.written = signal(cb);
        };
        for (int d = 0; d < int(all.size()) * Delta + bands + 8; ++d)
            for (size_t i = 0; i < all.size(); ++i) {
                const int j = d - int(i) * Delta;
                if (j >= 0 && j < int(all[i].size())) send(send, i, size_t(j));
            }
        previous.clear();
        if (!all.empty()) for (const Piece& b : all.back()) previous.push_back({b.end, b.written});
        waiting.clear();
    }
    // One stage of x * rows * z workgroups. packedX: a row holds this many windows and a workgroup takes four
    // consecutive ones of the frame's row-by-row list (layer_m_rdna2.comp); x and z are then unused.
    void stage(VkCommandBuffer cb, VkPipeline pipeline, VkPipelineLayout layout, VkDescriptorSet set,
               uint32_t x, uint32_t rows, uint32_t z, Rows at, uint32_t packedX = 0) {
        if (bands > 2) { waiting.push_back({pipeline, layout, set, x, rows, z, at, packedX}); return; }
        const auto run = [&](uint32_t y0, uint32_t n) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
            if (packedX) {
                const uint32_t a = y0 * packedX / 4, b = y0 + n == rows ? (rows * packedX + 3) / 4 : (y0 + n) * packedX / 4;
                if (b > a) vkCmdDispatchBase(cb, a, 0, 0, b - a, 1, 1);
            }
            else if (y0) vkCmdDispatchBase(cb, 0, y0, 0, x, n, z);
            else vkCmdDispatch(cb, x, n, z);
        };
        // the image row down to which the first r rows' workgroups have written everything (packed: whole rows only)
        const auto end = [&](uint32_t r) { return double(packedX ? (r * packedX / 4 * 4) / packedX : r) * at.px - at.off; };
        std::vector<Band> now;
        uint32_t first = 0;
        bool beside = false;
        if (previous.size() > 1) {
            first = uint32_t(std::clamp(std::floor((previous[0].end + at.off - at.pad) / at.px), 0.0, double(rows)));
            // the mirrored rows at the top edge come from the first band as well
            beside = first >= std::max(1.0, LeastShare * rows) && previous[0].end >= 2 * at.off + at.px / 8;
        }
        if (beside) {
            wait(cb, previous[0].written);
            run(0, first);
            now.push_back({end(first), signal(cb)});
            wait(cb, previous.back().written);
            if (first < rows) run(first, rows - first);
        } else {
            if (!previous.empty()) wait(cb, previous.back().written);
            first = rows < 2 ? rows : std::clamp<uint32_t>(uint32_t(std::lround(firstShare * rows)), 1, rows - 1);
            run(0, first);
            if (first < rows) {
                now.push_back({end(first), signal(cb)});
                run(first, rows - first);
            }
        }
        now.push_back({All, signal(cb)});
        previous = std::move(now);
    }
    void finish(VkCommandBuffer cb) {
        if (!waiting.empty()) { sendAll(cb); for (const Band& b : previous) wait(cb, b.written); }
        else if (!previous.empty()) wait(cb, previous.back().written);
        previous.clear();
    }
};
} // namespace
void setBufferRobustnessDisabled(bool disabled) { noBufferRobustness = disabled; }


struct Model::Impl {
    Device device;
    Rdna2Tuning rdna2;
    Buffer weights, lut;
    std::vector<char> weightBytes, lutBytes;   // until recordUpload
    std::array<std::array<uint32_t, 108>, KLayers> offsets{};
    std::array<Pipeline, KLayers> network;
    bool adaptiveSplit = false;      // marker dot2_split_adaptive.bin: enc3/dec3 split phases are retuned (model marker)
    bool pairMergeSplit = false;     // marker dot2_split_pairmerge.bin: split phase 7 merges two windows per workgroup
    // layer_dot2_split.comp: a layer as up to seven dispatches (<layer>_dot2_s1..s7.spv; <layer>_dot2_split.bin holds
    // each phase's z group count, 0 for none), used when the model folder has it (D4R_ENGINE_K_SPLIT=0 ignores it):
    // the same results over many more workgroups, for the deep layers' few windows
    std::array<std::array<Pipeline, 7>, KLayers> phases;
    std::array<std::array<uint32_t, 7>, KLayers> phaseZ{};
    std::array<bool, KLayers> split{};
    Pipeline input, output, outputRgb10, outputRgba8, outputR11, outputRgba32, outputBgra8, outputE5;
    // the final-store pipeline for a borrowed output texture of this format; null when none is packaged
    const Pipeline* outputFor(VkFormat format) const {
        const Pipeline* p = format == VK_FORMAT_R16G16B16A16_SFLOAT ? &output :
            format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ? &outputRgb10 : format == VK_FORMAT_R8G8B8A8_UNORM ? &outputRgba8 :
            format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ? &outputR11 : format == VK_FORMAT_R32G32B32A32_SFLOAT ? &outputRgba32 : nullptr;
        return p && p->handle ? p : nullptr;
    }
    // K's copy path: the store and the image layout whose bits a raw copy puts into a destination of this format, for
    // every output format the shim accepts. A blit narrows to half: formats or packages with no store fall back to it.
    struct OwnStore { const Pipeline* store; VkFormat image; };
    OwnStore ownStoreFor(VkFormat format) const {
        if (accuracyStages) return {nullptr, VK_FORMAT_UNDEFINED}; // the CUDA backend's half store and blit
        if (format == VK_FORMAT_B8G8R8A8_UNORM && outputBgra8.handle) return {&outputBgra8, VK_FORMAT_R8G8B8A8_UNORM};
        if (format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 && outputE5.handle) return {&outputE5, VK_FORMAT_R32_UINT};
        const Pipeline* const p = outputFor(format);
        return {p, p ? format : VK_FORMAT_UNDEFINED};
    }
    std::array<Pipeline, 2> exposure;
    bool uploaded = false, hasExposure = false, hasDirectOrigins = false, hasRegularDepth = false, hasDisplayMotion = false,
         hasGameExposure = false, hasRatioTables = false, accuracyStages = false, dot2 = false, planarHistory = false,
         wave64 = false,   // the network runs the layers for a 64-lane wave (<layer>_w64.spv)
         stages64 = false; // and the stages around it are the 64-lane ones (input_k64.comp, output_k64.comp); its head is
                           // then 16 values a token, in packages without them the compact one
    unsigned headValues = 40;   // the smallest head the fast output stages read (Model::headValues; Pipeline::smallHead)
    // input_k64.comp for a group's footprint of up to 20 (with the colour tiled) and 24 texels along an axis; `input` is
    // then the one for all of them (36)
    std::array<Pipeline, 2> input64;
    // the input stage for a frame of `scale` render texels per output pixel (at most 1, along the longer axis)
    const Pipeline& inputFor(float scale) const {
        if (!stages64) return input;
        const int texels = int(std::ceil(31.0f * scale + 0.01f)) + 3;   // of 32 pixels, the border and the rounding
        return texels <= 20 ? input64[0] : texels <= 24 ? input64[1] : input;
    }
    unsigned linearLighting = 0;   // percent of the K reconstruction's blend done in linear light (output_k.comp LIN_BLEND)
    Impl(VkPhysicalDevice physical, VkDevice dev) : device(physical, dev) {}
};
Model::Model(VkPhysicalDevice physical, VkDevice device, const std::string& directory, VkPipelineCache cache, KNetwork network,
             bool accuracy)
    : impl(std::make_unique<Impl>(physical, device)) {
    auto& m = *impl;
    if (const char* force = std::getenv("D4R_ENGINE_K_NETWORK")) {
        if (!std::strcmp(force, "dot2")) network = KNetwork::Dot2;
        else if (!std::strcmp(force, "matrix")) network = KNetwork::Matrix;
    }
#ifdef D4R_ENGINE_VK_TABLE
    if (network == KNetwork::Auto) network = KNetwork::Matrix;
#else
    if (network == KNetwork::Auto)
        network = !m.device.coopmat ? KNetwork::Dot2 : m.device.float8 ? KNetwork::MatrixRdna4 : KNetwork::Matrix;
#endif
    m.dot2 = network == KNetwork::Dot2;
    // An int8 QKV/output-projection K package is only supported by the Vulkan dot2 (no cooperative matrices) network.
    const bool i8Package = exists(directory + "/int8_qkvwo.bin");
    if (i8Package && !m.dot2) throw std::runtime_error("this int8 QKV/WO K model needs the dot2 network (no cooperative matrices)");
    if (m.dot2) m.rdna2 = Rdna2Tuning::load(physical, directory);
    else if (exists(directory + "/rdna2.txt"))   // its weights are folded for the v_dot2 stages
        throw std::runtime_error("this preset K model was built for RDNA2 (compile_k.py --rdna2): build the models again on this GPU");
    const VkPipelineCreateFlags layerFlags = m.rdna2.pipelineFlags();
    auto data = loadKModel(directory, m.dot2);
    m.hasDirectOrigins = data.hasDirectOrigins; m.hasRegularDepth = data.hasRegularDepth;
    m.hasDisplayMotion = data.hasDisplayMotion; m.hasGameExposure = data.hasGameExposure;
    m.hasRatioTables = data.hasRatioTables; m.offsets = data.offsets;
    auto& weights = data.weights; auto& lut = data.lut;
    // AMD's Windows driver (LLPC) loads a row-major cooperative-matrix B operand one 16-bit element at a time (1168
    // buffer_load_u16 in dec5): there the network takes the model's <layer>_llpc.spv, which read weights_llpc.bin
    // (every 16x16 B tile transposed, compile_k.py d3d12_weight_tiles) with column-major loads - the same logical
    // operands, so the same output. Every other driver keeps weights.bin.
    bool llpcTiles = !m.dot2 && driverId(physical) == VK_DRIVER_ID_AMD_PROPRIETARY &&
                     !std::getenv("D4R_ENGINE_K_ROW_MAJOR_WEIGHTS");
    for (unsigned i = 0; i < KLayers && llpcTiles; ++i) llpcTiles = exists(directory + "/" + Names[i] + "_llpc.spv");
    // RDNA4 on RADV: the network for 64-lane waves where the model has it (layer_k64.comp, <layer>_w64.spv; the deepest
    // layers as layer_k64_split.comp's phases, <layer>_w64_split.bin), on weights_w64.bin (compile_k.py wave64_weights).
    // D4R_ENGINE_K_LAYER_WAVE=32: the 32-lane layers and stages; the accuracy setting takes those too.
    const char* layerWave = std::getenv("D4R_ENGINE_K_LAYER_WAVE");
    m.wave64 = network == KNetwork::MatrixRdna4 && !accuracy && wave64Matrices(physical) &&
               !(layerWave && !std::strcmp(layerWave, "32")) && exists(directory + "/weights_w64.bin");
    const auto whole = [&](unsigned i) { return exists(directory + "/" + Names[i] + "_w64.spv"); };
    for (unsigned i = 0; i < KLayers && m.wave64; ++i)
        m.wave64 = whole(i) || exists(directory + "/" + Names[i] + "_w64_split.bin");
    const std::string tileFile = directory + (m.wave64 ? "/weights_w64.bin" : "/weights_llpc.bin");
    llpcTiles = llpcTiles || m.wave64;
    if (llpcTiles && exists(tileFile)) {
        auto tiles = read(tileFile);
        // weights_w64.bin revision 1: dec0 with the compact head; 2: with the 16-value one, for the 64-lane output stage
        m.stages64 = m.wave64 && tiles.size() >= 8 && !std::memcmp(tiles.data(), "D4RW6402", 8);
        llpcTiles = tiles.size() == weights.size() + 8 && (m.stages64 || !std::memcmp(tiles.data(), m.wave64 ? "D4RW6401" : "D4RWTL01", 8));
        if (llpcTiles) std::memcpy(weights.data(), tiles.data() + 8, weights.size());
    } else llpcTiles = false;
    m.wave64 = m.wave64 && llpcTiles; m.stages64 = m.stages64 && llpcTiles;
    if (weights.size() > m.device.properties.limits.maxStorageBufferRange)
        throw std::runtime_error("model weights exceed the device's storage buffer range");
    m.weights.create(m.device, weights.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    m.lut.create(m.device, lut.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    m.weightBytes = std::move(weights); m.lutBytes = std::move(lut);
    if (m.dot2 && exists(directory + "/dot2_split_adaptive.bin")) {
        const auto marker = read(directory + "/dot2_split_adaptive.bin");
        m.adaptiveSplit = marker.size() == 8 && !std::memcmp(marker.data(), "D4RSPL01", 8);
    }
    if (m.dot2 && exists(directory + "/dot2_split_pairmerge.bin")) {
        const auto marker = read(directory + "/dot2_split_pairmerge.bin");
        m.pairMergeSplit = marker.size() == 8 && !std::memcmp(marker.data(), "D4RSP02", 8);
    }
    const auto b = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, t = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, s = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    for (unsigned i = 0; i < KLayers; ++i) {
        // a layer in phases: <set>plit.bin has their z group counts, <set>1.spv ... <set>7.spv their shaders
        const auto loadPhases = [&](const std::string& set, uint32_t subgroup) {
            const auto zb = read(set + "plit.bin");
            bool all = zb.size() == sizeof(m.phaseZ[i]);
            if (all) std::memcpy(m.phaseZ[i].data(), zb.data(), zb.size());
            // all seven zero: the layer runs whole (a folder can turn an earlier split off this way)
            all = all && std::any_of(m.phaseZ[i].begin(), m.phaseZ[i].end(), [](uint32_t z) { return z != 0; });
            for (unsigned ph = 0; all && ph < 7; ++ph)
                all = !m.phaseZ[i][ph] || exists(set + std::to_string(ph + 1) + ".spv");
            for (unsigned ph = 0; all && ph < 7; ++ph)
                if (m.phaseZ[i][ph]) m.phases[i][ph].create(device, set + std::to_string(ph + 1) + ".spv", {b,b,b,b,b,b,b}, subgroup, cache, layerFlags);
            m.split[i] = all;
            return all;
        };
        if (m.wave64) {
            if (whole(i)) m.network[i].create(device, directory + "/" + Names[i] + "_w64.spv", {b,b,b,b,b,b,b}, 64, cache);
            else if (!loadPhases(directory + "/" + Names[i] + "_w64_s", 64))
                throw std::runtime_error("incomplete wave64 network: " + directory + "/" + Names[i]);
            continue;
        }
        std::string spv = directory + "/" + Names[i] + (m.dot2 ? "_dot2.spv" : llpcTiles ? "_llpc.spv" : ".spv");
        // AMD's Windows driver (LLPC) rejects the v_dot2 layers' capability 6912: their _dot2_llpc.spv there
        const std::string llpc = directory + "/" + Names[i] + "_dot2_llpc.spv";
        if (m.dot2 && driverId(physical) == VK_DRIVER_ID_AMD_PROPRIETARY && exists(llpc)) spv = llpc;
        if (m.dot2 && !exists(spv))
            throw std::runtime_error("the model has no network shaders for GPUs without cooperative matrices (" + spv +
                                     "): rebuild it with the current compile_k.py");
        m.network[i].create(device, spv, {b,b,b,b,b,b}, 32, cache, layerFlags);
        const char* splitEnv = std::getenv("D4R_ENGINE_K_SPLIT");
        const std::string set = directory + "/" + Names[i] + "_dot2_s";
        // enc3 and dec3 have enough windows on RDNA2 (20-30 at 720p, 40-54 at 1080p) that the whole layer beats
        // the split phases' global scratch traffic; run them whole unless D4R_ENGINE_K_SPLIT=1 forces split.
        const bool forceSplit = splitEnv && !std::strcmp(splitEnv, "1");
        // not on AMD's Windows driver: the split phases use the same v_dot2 products its LLPC rejects (no _llpc build
        // of them), so the layer runs whole there, as its _dot2_llpc.spv
        if (m.dot2 && !(splitEnv && !std::strcmp(splitEnv, "0")) && (forceSplit || (i != 3 && i != 7) || m.adaptiveSplit) &&
            exists(set + "plit.bin") && driverId(physical) != VK_DRIVER_ID_AMD_PROPRIETARY)
            loadPhases(set, 32);
    }
    // The stages around the network run as wave64 (D4R_ENGINE_K_STAGE_WAVE=32|64 forces one size; the outputs are
    // identical). Without cooperative matrices (RDNA2, which issues wave64 in two passes) the input stage and the
    // reconstruction run as wave32: Steam Deck, 640x360 -> 1280x720, input 615 -> 494 us, reconstruction
    // 1805 -> 1729 us (with the single-pass fallback of output_k.comp; before it wave64 was faster, 1898 vs 2021 us).
    const char* waveEnv = std::getenv("D4R_ENGINE_K_STAGE_WAVE");
    const uint32_t wave = waveEnv && !std::strcmp(waveEnv, "32") ? 32 : 64;
    const uint32_t stageWave = waveEnv ? wave : m.dot2 ? 32 : 64;
    // A package with this marker has its input and output stages built with HIST_PLANAR: the colour history is three
    // images (Y and Co; Cg; alpha) instead of one RGBA16F image, with the two extra ones on bindings past the usual
    // ones. The input stage takes no alpha and is bound by how much memory it reads: at 2560x1440 that is 22 MB of
    // history instead of 29.5 MB (RX 7700 XT: input stage 126 -> 100 us, output stage +12 us; the same frames).
    if (exists(directory + "/history_planes.bin")) {
        const auto marker = read(directory + "/history_planes.bin");
        if (marker.size() != 8 || std::memcmp(marker.data(), "D4RH0001", 8))
            throw std::runtime_error("unsupported history layout: " + directory + "/history_planes.bin");
        m.planarHistory = true;
    }
    const std::vector<VkDescriptorType> inTypes = m.planarHistory ? std::vector<VkDescriptorType>{b,t,t,t,t,t,b,t}
                                                                  : std::vector<VkDescriptorType>{b,t,t,t,t,t,b};
    const std::vector<VkDescriptorType> outTypes = m.planarHistory ? std::vector<VkDescriptorType>{b,t,t,t,t,t,s,s,s,s,b,b,t,t,s,s}
                                                                   : std::vector<VkDescriptorType>{b,t,t,t,t,t,s,s,s,s,b,b};
    // Older packages retain their existing stage. New accuracy packages provide a separate shader for each
    // final-store format; the fast paths continue to load exactly their original files.
    m.accuracyStages = accuracy && exists(directory + "/output_k_accuracy.spv");
    // The RDNA2 dot2 package also carries *_dot2 stages with its history/head/input-tile optimisations; the
    // cooperative-matrix route loads the architecture-independent stages (upstream code).
    const std::string inputSpv = m.dot2 && !m.accuracyStages && exists(directory + "/input_k_dot2.spv")
                                     ? directory + "/input_k_dot2.spv" : directory + "/input_k.spv";
    if (m.stages64) {
        const auto create = [&](Pipeline& pipeline, const char* file, int32_t footprint) {
            const VkSpecializationMapEntry entry{9, 0, sizeof(footprint)};
            const VkSpecializationInfo texels{1, &entry, sizeof(footprint), &footprint};
            pipeline.create(device, directory + file, inTypes, 64, cache, 0, &texels);
        };
        create(m.input64[0], "/input_k_w64t.spv", 20); create(m.input64[1], "/input_k_w64.spv", 24); create(m.input, "/input_k_w64.spv", 36);
    } else
        m.input.create(device, inputSpv, inTypes, stageWave, cache, layerFlags, nullptr, true);
    // [DLSS] LinearLighting (D4R_ENGINE_K_LINEAR_LIGHTING = 50 or 100): the fast HDR stages built with LIN_BLEND
    // (output_k*_lin50.spv, _lin100.spv) blend and resolve that share of the luma in linear light. A model folder
    // without them (LDR, older packages) keeps its own stages.
    const unsigned linear = engine_env_uint("D4R_ENGINE_K_LINEAR_LIGHTING");
    auto isLdrDir = [](const std::string& dir) {
        size_t end = dir.size();
        while (end > 0 && (dir[end - 1] == '/' || dir[end - 1] == '\\')) --end;
        if (end < 4) return false;
        std::string tail = dir.substr(end - 4, 4);
        for (char& c : tail) if (c >= 'A' && c <= 'Z') c = char(c + 32);
        return tail == "-ldr" || tail == "_ldr";
    };
    const std::string linSuffix = !isLdrDir(directory) ? (linear >= 75 ? "_lin100" : linear >= 25 ? "_lin50" : "") : "";
    m.linearLighting = !m.accuracyStages && !linSuffix.empty() && exists(directory + "/output_k" + linSuffix + ".spv")
                           ? (linear >= 75 ? 100 : 50) : 0;
    const auto outputFile = [&](const char* name) {
        std::string file;
        if (m.linearLighting && exists(directory + "/" + name + linSuffix + ".spv"))
            file = directory + "/" + name + linSuffix + ".spv";
        else
            file = directory + "/" + name + (m.accuracyStages ? "_accuracy.spv" : ".spv");
        if (m.stages64) return file.substr(0, file.size() - 4) + "_w64.spv";
        if (m.dot2 && !m.accuracyStages) {
            const std::string dot2 = file.substr(0, file.size() - 4) + "_dot2.spv";
            if (exists(dot2)) return dot2;
        }
        return file;
    };
    const auto packedFile = [&](const char* name) { const std::string file = outputFile(name); return file.substr(0, file.size() - 4) + "_packed.spv"; };
    const std::pair<Pipeline*, const char*> stores[] = {{&m.outputRgb10, "output_k_rgb10"}, {&m.outputRgba8, "output_k_store_rgba8"},
        {&m.outputR11, "output_k_store_r11g11b10"}, {&m.outputRgba32, "output_k_store_rgba32f"},
        {&m.outputBgra8, "output_k_store_bgra8"}, {&m.outputE5, "output_k_store_e5b9g9r9"}};
    // A package whose dec0 writes a smaller head (native layers, the 64-lane ones) gets the output stages for it as well: for
    // the packed one where it has that layer, those stages, and the token feature can be sampled in place (the token grid is a
    // multiple of 32 wide), else for the compact one.
    if (!m.accuracyStages && (m.wave64 || exists(directory + "/hip/dltss_pwin_dec0_layer_h32.hsaco"))) m.headValues = 32;
    if (!m.accuracyStages && !m.wave64 && exists(directory + "/hip/dltss_pwin_dec0_layer_packed.hsaco") && exists(packedFile("output_k"))) {
        const char* setting = std::getenv("D4R_ENGINE_K_PACKED_HEAD");
        bool packed = !(setting && !std::strcmp(setting, "0"));
        for (const auto& [pipeline, name] : stores) packed = packed && (!exists(outputFile(name)) || exists(packedFile(name)));
        Image probe;
        // the head before it is 16 bytes for each of a multiple of 32 x 32 tokens
        if (packed && probe.createLinear(m.device, 32, 32) && 32 * 32 * 16 % probe.alignment == 0) m.headValues = PackedHead;
    }
    const auto createOutput = [&](Pipeline& pipeline, const char* name) {
        pipeline.create(device, outputFile(name), outTypes, m.stages64 ? 64 : stageWave, cache, layerFlags, nullptr, !m.stages64,
                        m.headValues == 32 && !m.stages64, m.stages64, m.headValues == PackedHead ? packedFile(name) : std::string());
    };
    createOutput(m.output, "output_k");
    for (const auto& [pipeline, name] : stores)
        if (exists(outputFile(name))) createOutput(*pipeline, name);
    if (exists(directory + "/exposure_k0.spv") && exists(directory + "/exposure_k1.spv")) {
        m.exposure[0].create(device, directory + "/exposure_k0.spv", {b,t,b}, wave, cache, 0, nullptr, true);
        const std::string update = directory + (m.accuracyStages && exists(directory + "/exposure_k1_accuracy.spv")
                                                    ? "/exposure_k1_accuracy.spv" : "/exposure_k1.spv");
        m.exposure[1].create(device, update, {b,b,b,b,b,t}, wave, cache);
        m.hasExposure = true;
    }
}
bool Model::hasAutoExposure() const { return impl->hasExposure; }
bool Model::hasDirectOrigins() const { return impl->hasDirectOrigins; }
bool Model::hasRegularDepth() const { return impl->hasRegularDepth; }
bool Model::hasDisplayMotion() const { return impl->hasDisplayMotion; }
bool Model::hasGameExposure() const { return impl->hasGameExposure; }
bool Model::hasRatioTables() const { return impl->hasRatioTables; }
bool Model::hasAccuracyStages() const { return impl->accuracyStages; }
bool Model::hasPlanarHistory() const { return impl->planarHistory; }
unsigned Model::headValues() const { return impl->headValues; }
bool Model::wave64Network() const { return impl->wave64; }
unsigned Model::linearLighting() const { return impl->linearLighting; }
bool Model::hasRgb10Output() const { return impl->outputRgb10.handle != VK_NULL_HANDLE; }
bool Model::hasDirectOutput(VkFormat format) const { return impl->outputFor(format) != nullptr; }
bool Model::dot2Network() const { return impl->dot2; }
Model::~Model() = default;
bool Model::uploadRecorded() const { return impl->uploaded; }
void Model::recordUpload(VkCommandBuffer cb) {
    auto& m = *impl;
    if (m.uploaded) throw std::runtime_error("model upload already recorded");
    recordContents(cb, m.weights, m.weightBytes); recordContents(cb, m.lut, m.lutBytes);
    memoryBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    m.uploaded = true;
}

struct Engine::Impl {
    Model::Impl& model;
    Shape shape;
    Buffer inParams, outParams, dummy;
    Buffer exposureParams, exposureSums, exposureState;
    std::array<VkDescriptorSet, 2> exposureSets{};
    ExposureParams exposure{};
    bool exposureOn = false;
    std::array<Buffer, KLayers> layerParams;
    std::array<Buffer, 2> main;
    std::array<Buffer, 5> skip;
    struct History {
        Image color, luma, feature;
        Image cg, alpha;    // Model::Impl::planarHistory: color is then Y and Co (RG16F), these Cg and alpha (R16F)
        std::vector<Image*> images() {
            std::vector<Image*> all{&color, &luma};
            if (feature.handle) all.push_back(&feature);
            if (cg.handle) { all.push_back(&cg); all.push_back(&alpha); }
            return all;
        }
        // the planes on the input set's binding 7 and the output set's 12 to 15 (dest: the history being written)
        void bindPlanes(VkDevice dev, VkDescriptorSet in, VkDescriptorSet out, History& dest, VkSampler linear) {
            if (!cg.handle) return;
            bindImage(dev, in, 7, cg.sample, linear);
            bindImage(dev, out, 12, cg.sample, linear); bindImage(dev, out, 13, alpha.sample, linear);
            bindImage(dev, out, 14, dest.cg.storage); bindImage(dev, out, 15, dest.alpha.storage);
        }
    };
    std::array<History, 2> history;
    // the token feature an external network writes itself (PackedHead), in its memory: one for both frames, since the input
    // stage has read the previous frame's before the last layer writes the next
    Image networkFeature;
    const Image& featureOf(const History& h) const { return networkFeature.handle ? networkFeature : h.feature; }
    std::vector<Image*> historyImages() {
        std::vector<Image*> all;
        for (auto& h : history) for (auto* image : h.images()) all.push_back(image);
        if (networkFeature.handle) all.push_back(&networkFeature);
        return all;
    }
    // The engine's own output, only for frames that do not write the caller's image (each created on first use): the
    // half image for a blit, or one per layout a raw copy takes (Model::Impl::ownStoreFor).
    Image final;
    std::map<VkFormat, Image> finalRaw;
    Image* finalCopy = nullptr;
    bool finalNew = false, finalCopyRaw = false;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, KLayers> layerSets{};
    std::array<VkDescriptorSet, KLayers> phaseSets{};   // split layers: the six bindings + the scratch buffer
    std::array<bool, KLayers> runSplit{};               // this engine's selected split schedule (geometry-adaptive)
    Buffer scratch;
    // Rdna2Tuning::overlap: two layers in flight, so three activation buffers in turn and a second split scratch
    bool overlap = false;
    Overlap bands;
    Buffer main2, scratch2;
    Buffer& activation(unsigned layer) {   // layer i's input (its output is layer i + 1's)
        if (chain) return layer == 0 ? main[0] : layer == KLayers ? main[1] : between[layer - 1];
        if (!overlap) return main[layer % 2];
        return layer % 3 == 2 ? main2 : main[layer % 3];
    }
    // the wave64 network's schedule (k_flow.glsl): a buffer per layer boundary instead of the two of `main`, which keep the
    // tokens and the head, and the windows' completion flags (word 0: the epoch they carry, new every frame)
    std::array<Buffer, KLayers - 1> between;
    Buffer flags;
    std::array<VkDeviceSize, KLayers> flagsAt{};        // each layer's first word in `flags`
    bool chain = false, flagsNew = false;               // chain: no barriers between the layers
    uint32_t epoch = 0;
    // layer i starts on the previous layer's flags, without a barrier (a split layer's phases have barriers)
    bool chained(unsigned i) const { return chain && i > 0 && !runSplit[i - 1] && !runSplit[i]; }
    KLayerFlow layerFlow(unsigned i) const;
    std::array<VkDescriptorSet, 2> inputSets{}, outputSets{};
    VkSampler nearest = VK_NULL_HANDLE, linear = VK_NULL_HANDLE;
    unsigned previous = 0;
    bool initialized = false, frameSet = false, reset = false, windowsChanged = false;
    const Pipeline* finalStore = nullptr; // setFrame: the final-store pipeline for the frame's output
    bool f16Inputs = false;  // the frame's colour and motion are exact in binary16: the stages without the conversion
    bool external = false;   // the caller owns the token and head buffers; the layers run outside
    unsigned head = 40;       // the values per token of the network's head: ExternalNetwork::headValues; the 64-lane
                              // layers' 16 (Model::Impl::stages64) or 32
    bool trim = true;        // only the windows the results depend on (kLayerGroups)
    bool frontDone = false;  // recordFront has run and recordBack is due
    // Recorded into each frame's command buffer, so a frame still queued on the GPU keeps its own values.
    InputParams input{}; OutputParams output{};
    const Pipeline& inputStage() const { return model.inputFor(std::max(input.out2rnd[0], input.out2rnd[1])); }
    struct Bindings {
        FrameImages images{};
        FrameOutput finalOutput{};
        VkDescriptorPool pool = VK_NULL_HANDLE; // the initial binding uses Impl::pool
        std::array<VkDescriptorSet, 2> input{}, output{};
        VkDescriptorSet exposure = VK_NULL_HANDLE;
        VkDescriptorSet exposureUpdate = VK_NULL_HANDLE; // the exposure state update (pass 1), per binding
    };
    std::vector<Bindings> bindings;
    std::vector<Bindings> spare; // releaseView: idle descriptor sets, rewritten for the next new combination
    VkDeviceSize activations = 0;
    Impl(Model::Impl& m, const Shape& s) : model(m), shape(s) {}
    ~Impl() {
        auto dev = model.device.handle;
        for (auto* list : {&bindings, &spare})
            for (auto& binding : *list) if (binding.pool) vkDestroyDescriptorPool(dev, binding.pool, nullptr);
        if (pool) vkDestroyDescriptorPool(dev, pool, nullptr);
        if (nearest) vkDestroySampler(dev, nearest, nullptr);
        if (linear) vkDestroySampler(dev, linear, nullptr);
    }
};
// how layer i's windows wait for the previous layer's and signal their own, with the frame's window shifts
KLayerFlow Engine::Impl::layerFlow(unsigned i) const {
    KLayerFlow flow{};
    if (i + 1 < KLayers && chained(i + 1)) flow.outAt = uint32_t(flagsAt[i]);
    if (chained(i)) {
        const auto& from = shape.layers[i - 1];
        flow.inAt = uint32_t(flagsAt[i - 1]);
        flow.gx = uint32_t(from.w + from.sx + 7) / 8; flow.gy = uint32_t(from.h + from.sy + 7) / 8;
        flow.sx = from.sx; flow.sy = from.sy;
        flow.mode = i <= 5 ? 1 : 2;     // the encoders' merged output, the decoders' half-size input
    }
    return flow;
}
Engine::Engine(Model& model, const Shape& shape, const ExternalNetwork* external) : impl(std::make_unique<Impl>(*model.impl, shape)) {
    auto& e = *impl; const auto& d = e.model.device;
    auto dev = d.handle;
    if (!shape.outputWidth || !shape.outputHeight || shape.outputWidth > d.properties.limits.maxImageDimension2D / 2 ||
        shape.outputHeight > d.properties.limits.maxImageDimension2D / 2) throw std::runtime_error("unsupported output dimensions");
    auto base = shape.layers[0];
    validateKShape(shape);
    {
        const char* splitEnv = std::getenv("D4R_ENGINE_K_SPLIT");
        const bool noSplit = splitEnv && !std::strcmp(splitEnv, "0");
        const bool forceSplit = splitEnv && !std::strcmp(splitEnv, "1");
        for (unsigned i = 0; i < KLayers; ++i) {
            bool on = e.model.split[i] && (e.model.wave64 || !noSplit);   // (the wave64 network has no whole shader for them)
            if (on && (i == 3 || i == 7)) {
                if (forceSplit) on = true;
                else if (!e.model.adaptiveSplit) on = false;
                else {
                    // Tuned enc3/dec3 split phases win only when the geometry has enough windows to amortise their
                    // scratch traffic: worst-case windows over every legal shift (smax = 6 for i != 5), e.g. 30 at
                    // 720p (whole), 54 at 1080p (split), 160 at 4K (split).
                    const auto& ls = shape.layers[i];
                    const VkDeviceSize windows = VkDeviceSize((ls.w + 6 + 7) / 8) * ((ls.h + 6 + 7) / 8);
                    on = windows >= 36;
                }
            }
            e.runSplit[i] = on;
        }
    }
    e.external = external != nullptr;
    e.overlap = e.model.rdna2.overlap && !e.external;
    e.head = external ? external->headValues : e.model.stages64 ? 16 : e.model.wave64 ? 32 : 40;
    if (e.head != 40 && e.head != 16 && e.head != e.model.headValues) throw std::runtime_error("the model has no output stage for the head the network writes");
    if (const char* trim = std::getenv("D4R_ENGINE_K_TRIM")) e.trim = std::strcmp(trim, "0") != 0;
    if (e.external && (!external->tokens || !external->head)) throw std::runtime_error("external network without its buffers");
    for (unsigned i = 0; i < KLayers; ++i) {
        auto layer = shape.layers[i];
        if (e.external) continue; // the layers run outside; their buffer geometry is not this engine's concern
        uint32_t gx = (layer.w + layer.sx + 7) / 8, gy = (layer.h + layer.sy + 7) / 8;
        if (gx > d.properties.limits.maxComputeWorkGroupCount[0] || gy > d.properties.limits.maxComputeWorkGroupCount[1])
            throw std::runtime_error("dispatch exceeds device limits");
    }
    e.inParams.create(d, sizeof(InputParams), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    e.outParams.create(d, sizeof(OutputParams), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    if (!e.external) e.dummy.create(d, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    auto capacity = kActivationBytes(shape);
    if (e.model.wave64 && !e.external) {
        const char* chainEnv = std::getenv("D4R_ENGINE_K_CHAIN");   // 0: a barrier after every layer
        e.chain = !chainEnv || std::strcmp(chainEnv, "0") != 0;
        VkDeviceSize words = KFlagStride;
        for (unsigned i = 0; i + 1 < KLayers; ++i) {   // every shift a frame may use
            const auto& ls = shape.layers[i];
            e.flagsAt[i] = words;
            words += VkDeviceSize((ls.w + 7 + 7) / 8) * ((ls.h + 7 + 7) / 8) * KFlagStride;
        }
        e.flags.create(d, words * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        e.flagsNew = true;
        if (e.chain) {
            capacity = {kLayerInputBytes(shape, 0), kLayerInputBytes(shape, KLayers)};
            for (unsigned i = 0; i + 1 < KLayers; ++i) {
                const VkDeviceSize bytes = kLayerInputBytes(shape, i + 1);
                if (bytes > d.properties.limits.maxStorageBufferRange) throw std::runtime_error("activation buffer exceeds device range");
                e.between[i].create(d, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                e.activations += e.between[i].size;
            }
        }
    }
    for (unsigned i = 0; i < 2; ++i) {
        if (e.external) { // the caller's buffers: main[0] holds the tokens, main[1] the head the final store reads
            e.main[i].handle = i ? external->head : external->tokens;
            e.main[i].size = !i ? networkTokenBytes(shape.outputWidth, shape.outputHeight) :
                             e.head == PackedHead ? VkDeviceSize(base.w) * base.h * 24 : networkHeadBytes(shape.outputWidth, shape.outputHeight);
            continue;
        }
        if (capacity[i] > d.properties.limits.maxStorageBufferRange) throw std::runtime_error("activation buffer exceeds device range");
        e.main[i].create(d, e.overlap ? std::max(capacity[0], capacity[1]) : capacity[i], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        e.activations += e.main[i].size;
    }
    if (e.overlap) {
        e.main2.create(d, std::max(capacity[0], capacity[1]), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        e.activations += e.main2.size;
    }
    for (unsigned i = 0; i < 5 && !e.external; ++i) {
        VkDeviceSize bytes = kSkipBytes(shape, i);
        if (bytes > d.properties.limits.maxStorageBufferRange) throw std::runtime_error("skip buffer exceeds device range");
        e.skip[i].create(d, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        e.activations += e.skip[i].size;
    }
    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, e.external ? 16u : 96u + 7u * KLayers}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 30}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 12}};   // with the history planes
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = e.external ? 6u : 17u + KLayers; pi.poolSizeCount = 3; pi.pPoolSizes = sizes;
    VKCHECK(vkCreateDescriptorPool(dev, &pi, nullptr, &e.pool));
    for (unsigned i = 0; i < KLayers && !e.external; ++i) {
        e.layerParams[i].create(d, sizeof(LayerParams), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
        LayerParams params{{shape.layers[i], e.model.offsets[i]}, e.layerFlow(i)};
        std::memcpy(e.layerParams[i].mapped, &params, sizeof(params));
        if (!e.model.network[i].handle) continue;    // a layer in phases only (below)
        auto set = e.layerSets[i] = descriptorSet(dev, e.pool, e.model.network[i].descriptors);
        bindBuffer(dev, set, 0, e.layerParams[i]); bindBuffer(dev, set, 1, e.model.weights);
        bindBuffer(dev, set, 2, e.activation(i));
        bindBuffer(dev, set, 3, i >= 6 ? e.skip[10 - i] : e.dummy);
        bindBuffer(dev, set, 4, e.activation(i + 1));
        bindBuffer(dev, set, 5, i < 5 ? e.skip[i] : e.dummy);
        if (e.model.wave64) bindBuffer(dev, set, 6, e.flags);   // k_flow.glsl
    }
    // the split layers' scratch (layer_dot2_split.comp), binary16, every window of the shifted grid: y, hidden, x0
    // (C, 4C, C per token), Q K V (3 x 32 per head and token), attention outputs (32 per head)
    VkDeviceSize scratchBytes = 0;
    for (unsigned i = 0; i < KLayers && !e.external; ++i)
        if (e.runSplit[i]) {
            const auto& ls = shape.layers[i];
            // Worst case over every window shift a frame may use (validateKFrame: 0..7 for dec5, even for the rest):
            // the phases index scratch by the frame's own nWin, which can exceed the construction-time shape shifts
            // (e.g. 1280x720 enc4/dec4 at shift (6,4) has 12 windows against 9 for the shape's (4,4)).
            const int smax = i == 5 ? 7 : 6;
            const VkDeviceSize windows = VkDeviceSize((ls.w + smax + 7) / 8) * ((ls.h + smax + 7) / 8);
            scratchBytes = std::max(scratchBytes, windows * 64 * (Channels[i] * 7 + KHeads[i] * 128) * 2);
        }
    if (scratchBytes) {
        if (scratchBytes > d.properties.limits.maxStorageBufferRange) throw std::runtime_error("split scratch exceeds device range");
        e.scratch.create(d, scratchBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        e.activations += e.scratch.size;
        if (e.overlap) {
            e.scratch2.create(d, scratchBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            e.activations += e.scratch2.size;
        }
        for (unsigned i = 0; i < KLayers; ++i) {
            if (!e.runSplit[i]) continue;
            unsigned first = 0;
            while (!e.model.phaseZ[i][first]) ++first;
            auto set = e.phaseSets[i] = descriptorSet(dev, e.pool, e.model.phases[i][first].descriptors);
            bindBuffer(dev, set, 0, e.layerParams[i]); bindBuffer(dev, set, 1, e.model.weights);
            bindBuffer(dev, set, 2, e.activation(i));
            bindBuffer(dev, set, 3, i >= 6 ? e.skip[10 - i] : e.dummy);
            bindBuffer(dev, set, 4, e.activation(i + 1));
            bindBuffer(dev, set, 5, i < 5 ? e.skip[i] : e.dummy);
            bindBuffer(dev, set, 6, e.overlap && i % 2 ? e.scratch2 : e.scratch);
        }
    }
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VKCHECK(vkCreateSampler(dev, &si, nullptr, &e.nearest));
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    VKCHECK(vkCreateSampler(dev, &si, nullptr, &e.linear));
    if (e.external && e.head == PackedHead) {
        if (!external->featureMemory || !e.networkFeature.createLinear(d, base.w, base.h)) throw std::runtime_error("the network's token feature cannot be sampled in place");
        e.networkFeature.bindTo(external->featureMemory, external->featureAt);
    }
    for (unsigned i = 0; i < 2; ++i) {
        auto& h = e.history[i];
        // NGX's histories cover the output padded to 16 pixels (its output kernel's 16x16 blocks write the padding,
        // and the bilinear history fetches near the last row and column read it)
        const uint32_t hw = (shape.outputWidth + 15) / 16 * 16, hh = (shape.outputHeight + 15) / 16 * 16;
        if (e.model.planarHistory) {
            h.color.create(d, hw, hh, false, VK_FORMAT_R16G16_SFLOAT);
            h.cg.create(d, hw, hh, false, VK_FORMAT_R16_SFLOAT);
            h.alpha.create(d, hw, hh, false, VK_FORMAT_R16_SFLOAT);
        } else
            h.color.create(d, hw, hh);
        h.luma.create(d, hw * 2, hh * 2, true);
        if (!e.networkFeature.handle) h.feature.create(d, base.w, base.h);
    }
    if (e.model.hasExposure) {
        // One partial sum per 32x32 block of the native output/2 exposure sample grid.
        VkDeviceSize blocks = VkDeviceSize((shape.outputWidth / 2 + 31) / 32) * ((shape.outputHeight / 2 + 31) / 32);
        e.exposureParams.create(d, sizeof(ExposureParams), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        e.exposureSums.create(d, blocks * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        e.exposureState.create(d, 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        for (unsigned i = 0; i < 2; ++i) {
            e.exposureSets[i] = descriptorSet(dev, e.pool, e.model.exposure[i].descriptors);
            bindBuffer(dev, e.exposureSets[i], 0, e.exposureParams);
        }
        bindBuffer(dev, e.exposureSets[0], 2, e.exposureSums);
    }
    for (unsigned i = 0; i < 2; ++i) {
        auto& h = e.history[i];
        e.inputSets[i] = descriptorSet(dev, e.pool, e.model.input.descriptors);
        e.outputSets[i] = descriptorSet(dev, e.pool, e.model.output.descriptors);
        bindBuffer(dev, e.inputSets[i], 0, e.inParams); bindBuffer(dev, e.inputSets[i], 6, e.main[0]);
        // NGX creates both of these texture objects with linear filtering.
        bindImage(dev, e.inputSets[i], 2, h.color.sample, e.linear);
        bindImage(dev, e.inputSets[i], 5, e.featureOf(h).sample, e.linear);
        auto out = e.outputSets[i]; auto& dest = e.history[1 - i];
        bindBuffer(dev, out, 0, e.outParams); bindBuffer(dev, out, 10, e.external ? e.main[1] : e.activation(KLayers)); bindBuffer(dev, out, 11, e.model.lut);
        bindImage(dev, out, 2, h.color.sample, e.linear); bindImage(dev, out, 3, h.luma.sample, e.linear);
        bindImage(dev, out, 6, dest.color.storage); bindImage(dev, out, 7, dest.luma.storage);
        bindImage(dev, out, 8, e.featureOf(dest).storage);   // binding 9, the output: setFrame
        h.bindPlanes(dev, e.inputSets[i], out, dest, e.linear);
    }
}
Engine::~Engine() = default;
void Engine::recordInitialize(VkCommandBuffer cb) {
    auto& e = *impl;
    if (e.initialized) throw std::runtime_error("engine initialization already recorded");
    VkClearColorValue zero{};
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    auto init = [&](Image& image) {
        imageBarrier(cb, image.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdClearColorImage(cb, image.handle, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    };
    for (auto* image : e.historyImages()) init(*image);
    if (e.model.hasExposure) {
        const float one[2] = {1, 1};
        vkCmdUpdateBuffer(cb, e.exposureState.handle, 0, sizeof(one), one);
    }
    memoryBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    e.initialized = true;
}
void Engine::setFrame(const FrameImages& images, const InputParams& input, const OutputParams& output,
                      const std::array<LayerShape, KLayers>* windows, const ExposureControl* exposure,
                      FrameOutput finalOutput) {
    auto& e = *impl;
    if (finalOutput.view && !e.model.outputFor(finalOutput.format))
        throw std::runtime_error("unsupported borrowed output format or missing final-store shader for it");
    ExposureParams exposureParams{};
    if (exposure) {
        if (!e.model.hasExposure) throw std::runtime_error("the model has no exposure shaders (recompile it with compile_k.py)");
        if (exposure->game && (!e.model.hasGameExposure || !images.exposure)) throw std::runtime_error("game exposure needs recompiled K shaders and an exposure view");
        exposureParams = makeKExposureParams(e.shape, *exposure);
    }
    if (!images.color || !images.motion || !images.depth) throw std::runtime_error("frame has a null image view");
    KModelData capabilities;
    capabilities.hasRegularDepth = e.model.hasRegularDepth; capabilities.hasDisplayMotion = e.model.hasDisplayMotion;
    validateKFrame(e.shape, capabilities, input, output, windows, finalOutput.view != VK_NULL_HANDLE);
    if (windows) {
        e.shape.layers = *windows; e.windowsChanged = true;
    }
    e.input = input; e.output = output;
    // A single-table package has only table 0, and its shaders may predate the table bits.
    if (!e.model.hasRatioTables) e.output.flags &= ~FrameFlagTableMask;
    e.exposureOn = exposure != nullptr;
    if (exposure) e.exposure = exposureParams;
    auto dev = e.model.device.handle;
    auto sameImages = [&](const FrameImages& b) {
        return images.color == b.color && images.motion == b.motion && images.depth == b.depth &&
               images.colorLayout == b.colorLayout && images.motionLayout == b.motionLayout && images.depthLayout == b.depthLayout &&
               images.exposure == b.exposure && images.exposureLayout == b.exposureLayout;
    };
    const auto ownStore = finalOutput.view ? Model::Impl::OwnStore{nullptr, VK_FORMAT_UNDEFINED} : e.model.ownStoreFor(finalOutput.format);
    if (!finalOutput.view) {
        Image& own = ownStore.store ? e.finalRaw[ownStore.image] : e.final;
        if (!own.handle) {
            own.create(e.model.device, e.shape.outputWidth, e.shape.outputHeight, false,
                       ownStore.store ? ownStore.image : VK_FORMAT_R16G16B16A16_SFLOAT);
            e.finalNew = true;
        }
        e.finalCopy = &own;
    }
    e.finalCopyRaw = !finalOutput.view && ownStore.store;
    auto found = std::find_if(e.bindings.begin(), e.bindings.end(), [&](const auto& b) {
        return sameImages(b.images) && finalOutput.view == b.finalOutput.view && finalOutput.format == b.finalOutput.format;
    });
    if (found == e.bindings.end()) {
        Impl::Bindings binding;
        const bool recycled = !e.spare.empty();
        if (recycled) { binding = e.spare.back(); e.spare.pop_back(); }
        binding.images = images; binding.finalOutput = finalOutput;
        if (recycled) {
            // its sets are allocated and no pending command buffer uses them: they are only rewritten
        } else if (e.bindings.empty()) {
            binding.input = e.inputSets; binding.output = e.outputSets; binding.exposure = e.exposureSets[0];
            binding.exposureUpdate = e.exposureSets[1];
        } else {
            VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 24},
                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 30}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 12}};
            VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            info.maxSets = 6; info.poolSizeCount = 3; info.pPoolSizes = sizes;
            VKCHECK(vkCreateDescriptorPool(dev, &info, nullptr, &binding.pool));
        }
        const bool allocate = binding.pool && !recycled;
        // Only new or idle descriptor sets are written. Existing command buffers retain their original textures.
        try {
            if (e.model.hasExposure) {
                if (allocate) {
                    binding.exposure = descriptorSet(dev, binding.pool, e.model.exposure[0].descriptors);
                    binding.exposureUpdate = descriptorSet(dev, binding.pool, e.model.exposure[1].descriptors);
                }
                bindBuffer(dev, binding.exposure, 0, e.exposureParams);
                bindImage(dev, binding.exposure, 1, images.color, e.nearest, images.colorLayout);
                bindBuffer(dev, binding.exposure, 2, e.exposureSums);
                // The sampled exposure view is read only in game mode; the colour image stands in otherwise.
                const bool game = images.exposure != VK_NULL_HANDLE;
                bindBuffer(dev, binding.exposureUpdate, 0, e.exposureParams);
                bindBuffer(dev, binding.exposureUpdate, 1, e.exposureSums);
                bindBuffer(dev, binding.exposureUpdate, 2, e.exposureState);
                bindBuffer(dev, binding.exposureUpdate, 3, e.inParams);
                bindBuffer(dev, binding.exposureUpdate, 4, e.outParams);
                bindImage(dev, binding.exposureUpdate, 5, game ? images.exposure : images.color, e.nearest, game ? images.exposureLayout : images.colorLayout);
            }
            for (unsigned i = 0; i < 2; ++i) {
                if (allocate) {
                    binding.input[i] = descriptorSet(dev, binding.pool, e.model.input.descriptors);
                    binding.output[i] = descriptorSet(dev, binding.pool, e.model.output.descriptors);
                }
                auto in = binding.input[i], out = binding.output[i];
                auto& h = e.history[i]; auto& dest = e.history[1 - i];
                bindBuffer(dev, in, 0, e.inParams); bindBuffer(dev, in, 6, e.main[0]);
                bindImage(dev, in, 1, images.color, e.nearest, images.colorLayout);
                bindImage(dev, in, 2, h.color.sample, e.linear);
                bindImage(dev, in, 3, images.motion, e.nearest, images.motionLayout);
                bindImage(dev, in, 4, images.depth, e.nearest, images.depthLayout);
                bindImage(dev, in, 5, e.featureOf(h).sample, e.linear);
                bindBuffer(dev, out, 0, e.outParams); bindBuffer(dev, out, 10, e.external ? e.main[1] : e.activation(KLayers)); bindBuffer(dev, out, 11, e.model.lut);
                bindImage(dev, out, 1, images.color, e.nearest, images.colorLayout);
                bindImage(dev, out, 2, h.color.sample, e.linear); bindImage(dev, out, 3, h.luma.sample, e.linear);
                bindImage(dev, out, 4, images.motion, e.nearest, images.motionLayout);
                bindImage(dev, out, 5, images.depth, e.nearest, images.depthLayout);
                bindImage(dev, out, 6, dest.color.storage); bindImage(dev, out, 7, dest.luma.storage);
                bindImage(dev, out, 8, e.featureOf(dest).storage);
                bindImage(dev, out, 9, finalOutput.view ? finalOutput.view : e.finalCopy->storage);
                h.bindPlanes(dev, in, out, dest, e.linear);
            }
            e.bindings.push_back(binding);
        } catch (...) {
            if (recycled) e.spare.push_back(binding);
            else if (binding.pool) vkDestroyDescriptorPool(dev, binding.pool, nullptr);
            throw;
        }
        found = e.bindings.end() - 1;
    }
    e.inputSets = found->input; e.outputSets = found->output;
    e.exposureSets[0] = found->exposure;
    e.exposureSets[1] = found->exposureUpdate;
    e.finalStore = finalOutput.view ? e.model.outputFor(finalOutput.format) : ownStore.store ? ownStore.store : &e.model.output;
    e.reset = (input.flags & FrameFlagReset) != 0; e.frameSet = true;
    e.f16Inputs = (input.flags & (FrameFlagCanonicalColor | FrameFlagCanonicalMotion)) == 0;
}
void Engine::releaseView(VkImageView view) {
    recycleBindings(impl->bindings, impl->spare, view);
}
void Engine::recordFrame(VkCommandBuffer cb) {
    recordFrame(cb, {});
}
void Engine::recordFrame(VkCommandBuffer cb, const FrameProfiler& profiler) {
    auto& e = *impl;
    const LightBarriers light(e.model.rdna2.lightBarriers);
    if (e.external) throw std::runtime_error("this engine's network is external: record the front and the back");
    if (!e.initialized || !e.model.uploaded || !e.frameSet) throw std::runtime_error("initialize/upload/setFrame before recording inference");
    auto mark = [&](uint32_t boundary) { if (profiler.mark) profiler.mark(cb, boundary, profiler.user); };
    mark(0);
    if (e.finalNew) { clearNewImage(cb, e.finalCopy->handle); e.finalNew = false; }
    // Includes reads-to-writes when reusing scratch and histories, and copies made by the caller after the last frame.
    memoryBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                  VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdUpdateBuffer(cb, e.inParams.handle, 0, sizeof(InputParams), &e.input);
    vkCmdUpdateBuffer(cb, e.outParams.handle, 0, sizeof(OutputParams), &e.output);
    if (e.exposureOn) vkCmdUpdateBuffer(cb, e.exposureParams.handle, 0, sizeof(ExposureParams), &e.exposure);
    if (e.windowsChanged) {
        for (unsigned i = 0; i < KLayers; ++i) {
            vkCmdUpdateBuffer(cb, e.layerParams[i].handle, 0, sizeof(LayerShape), &e.shape.layers[i]);
            if (e.chain) {
                const KLayerFlow flow = e.layerFlow(i);
                vkCmdUpdateBuffer(cb, e.layerParams[i].handle, offsetof(LayerParams, flow), sizeof(flow), &flow);
            }
        }
        e.windowsChanged = false;
    }
    if (e.chain) {
        // the flags the windows set this frame carry its epoch (never 0, their initial value)
        if (e.flagsNew) { vkCmdFillBuffer(cb, e.flags.handle, 4, VK_WHOLE_SIZE, 0); e.flagsNew = false; }
        e.epoch = e.epoch == 0xFFFFFFFFu ? 1u : e.epoch + 1u;
        vkCmdUpdateBuffer(cb, e.flags.handle, 0, 4, &e.epoch);
    }
    if (e.reset) {
        VkClearColorValue zero{}; VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (auto* im : e.historyImages())
            vkCmdClearColorImage(cb, im->handle, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    }
    memoryBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    mark(1);
    if (e.exposureOn) {
        const auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        if (e.exposure.flags & 1u) {
            dispatch(cb, e.model.exposure[0], e.exposureSets[0], e.exposure.blocksX, e.exposure.blocks / e.exposure.blocksX, e.f16Inputs);
            memoryBarrier(cb, compute, compute, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        }
        dispatch(cb, e.model.exposure[1], e.exposureSets[1], 1, 1);
        memoryBarrier(cb, compute, compute, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
    mark(2);
    auto base = e.shape.layers[0];
    // one stage: a dispatch, or with Rdna2Tuning::overlap two bands that wait for what they read themselves
    const auto stage = [&](const Pipeline& p, VkDescriptorSet set, uint32_t x, uint32_t y, uint32_t z, Overlap::Rows rows, bool f16 = false,
                           unsigned head = 40) {   // (a smaller head: the native and 64-lane layers, which never overlap)
        if (e.overlap) e.bands.stage(cb, f16 && p.f16Inputs ? p.f16Inputs : p.handle, p.layout, set, x, y, z, rows);
        else dispatch(cb, p, set, x, y, f16, z, head);
    };
    const auto layerBarrier = [&](VkAccessFlags src, VkAccessFlags dst) {
        if (!e.overlap) memoryBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, src, dst);
    };
    constexpr VkAccessFlags readWrite = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    if (e.overlap) e.bands.begin(cb, e.model.device.handle);
    stage(e.inputStage(), e.inputSets[e.previous], uint32_t(base.w) / 8, uint32_t(base.h) / 8, 1, {8}, e.f16Inputs);
    mark(3);
    const auto groups = kLayerGroups(e.shape, e.trim);
    const unsigned layers = kRecordedLayers();
    for (unsigned i = 0; i < layers; ++i) {
        // chained layers overlap on their windows' flags: only timing each by itself needs the barriers
        if (!e.chained(i) || (profiler.mark && !profiler.overlap)) layerBarrier(readWrite, readWrite);
        const double token = 1u << (i <= 5 ? i : 10 - i);   // image rows per token
        const Overlap::Rows rows{8 * token, e.shape.layers[i].sy * token};
        if (e.runSplit[i] && e.scratch.handle) {
            const auto& ph = e.model.phases[i];
            bool first = true;
            for (unsigned k = 0; k < 7; ++k) {
                if (!e.model.phaseZ[i][k]) continue;
                if (!first) layerBarrier(readWrite, readWrite);
                const uint32_t gx = k == 6 && e.model.pairMergeSplit ? (groups[i][0] + 1u) / 2u : groups[i][0];
                // (the first phase, which reads the layer before, with a window row of margin)
                stage(ph[k], e.phaseSets[i], gx, groups[i][1], e.model.phaseZ[i][k], {rows.px, rows.off, first ? rows.px : 0});
                first = false;
            }
        } else
            stage(e.model.network[i], e.layerSets[i], groups[i][0], groups[i][1], 1, rows);
        mark(4 + i);
    }
    layerBarrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    // (the network's grid is a quarter of the output: 16 output rows are four of its rows, and the stage filters past them)
    stage(*e.finalStore, e.outputSets[e.previous], (e.shape.outputWidth + 15) / 16, (e.shape.outputHeight + 15) / 16, 1, {4, 0, 4}, e.f16Inputs, e.head);
    if (e.overlap) e.bands.finish(cb);
    mark(4 + KLayers);
    memoryBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                  VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    mark(KTimingStages);
    e.previous = 1 - e.previous;
}
// The front: setup, exposure and the input stage, which writes the tokens the external network reads.
void Engine::recordFront(VkCommandBuffer cb, VkQueryPool stamps, uint32_t first) {
    auto& e = *impl;
    if (!e.external) throw std::runtime_error("this engine's network is internal: record the whole frame");
    if (!e.initialized || !e.model.uploaded || !e.frameSet || e.frontDone) throw std::runtime_error("initialize/upload/setFrame before recording inference");
    const auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (e.finalNew) { clearNewImage(cb, e.finalCopy->handle); e.finalNew = false; }
    memoryBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, compute | VK_PIPELINE_STAGE_TRANSFER_BIT,
                  VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdUpdateBuffer(cb, e.inParams.handle, 0, sizeof(InputParams), &e.input);
    vkCmdUpdateBuffer(cb, e.outParams.handle, 0, sizeof(OutputParams), &e.output);
    if (e.exposureOn) vkCmdUpdateBuffer(cb, e.exposureParams.handle, 0, sizeof(ExposureParams), &e.exposure);
    if (e.reset) {
        VkClearColorValue zero{}; VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (auto* im : e.historyImages())
            vkCmdClearColorImage(cb, im->handle, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    }
    memoryBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, compute, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    uint32_t query = first;
    auto stamp = [&] { if (stamps) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, stamps, query++); };
    stamp(); // setup
    if (e.exposureOn) {
        if (e.exposure.flags & 1u) {
            dispatch(cb, e.model.exposure[0], e.exposureSets[0], e.exposure.blocksX, e.exposure.blocks / e.exposure.blocksX, e.f16Inputs);
            memoryBarrier(cb, compute, compute, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        }
        dispatch(cb, e.model.exposure[1], e.exposureSets[1], 1, 1);
        memoryBarrier(cb, compute, compute, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
    stamp(); // exposure
    auto base = e.shape.layers[0];
    dispatch(cb, e.inputStage(), e.inputSets[e.previous], uint32_t(base.w) / 8, uint32_t(base.h) / 8, e.f16Inputs);
    stamp(); // input
    memoryBarrier(cb, compute, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    e.frontDone = true;
}
// The back: the final store, which reads the head the external network wrote.
void Engine::recordBack(VkCommandBuffer cb, VkQueryPool stamps, uint32_t first) {
    auto& e = *impl;
    if (!e.frontDone) throw std::runtime_error("recordFront before recordBack");
    const auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    memoryBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, compute, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    uint32_t query = first;
    auto stamp = [&] { if (stamps) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, stamps, query++); };
    stamp(); // before the final store
    dispatch(cb, *e.finalStore, e.outputSets[e.previous],
             (e.shape.outputWidth + 15) / 16, (e.shape.outputHeight + 15) / 16, e.f16Inputs, 1, e.head);
    memoryBarrier(cb, compute, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    stamp(); // after the final store
    e.previous = 1 - e.previous; e.frameSet = false; e.frontDone = false;
}
VkImage Engine::outputImage() const { return impl->finalCopy ? impl->finalCopy->handle : VK_NULL_HANDLE; }
bool Engine::outputCopyIsRaw() const { return impl->finalCopyRaw; }
HistoryImages Engine::historyImages() const {
    auto& h = impl->history[impl->previous]; return {h.color.handle, h.luma.handle, impl->featureOf(h).handle};
}
HistoryImages Engine::initialHistoryImages() const {
    auto& h = impl->history[0]; return {h.color.handle, h.luma.handle, impl->featureOf(h).handle};
}
VkBuffer Engine::headBuffer() const { return (impl->external ? impl->main[1] : impl->activation(KLayers)).handle; }
VkBuffer Engine::tokenBuffer() const { return impl->main[0].handle; }
VkDeviceSize Engine::headBytes() const { auto s = impl->shape.layers[0]; return VkDeviceSize(s.w) * s.h * 40 * 2; }
// The external network's buffers: the input stage's 16 f16 per token, the head's 40 f16 per token, both at the
// token grid makeKShape derives from the output.
VkDeviceSize Engine::networkTokenBytes(uint32_t outputWidth, uint32_t outputHeight) {
    auto base = makeKShape(outputWidth, outputHeight).layers[0];
    return VkDeviceSize(base.w) * base.h * 16 * 2;
}
VkDeviceSize Engine::networkHeadBytes(uint32_t outputWidth, uint32_t outputHeight) {
    auto base = makeKShape(outputWidth, outputHeight).layers[0];
    return VkDeviceSize(base.w) * base.h * 40 * 2;
}
VkDeviceSize Engine::activationBytes() const { return impl->activations; }
#include "runtime_m.inc"
#include "runtime_rr.inc"
#include "runtime_e.inc"
} // namespace d4r
