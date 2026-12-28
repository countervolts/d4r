// Vulkan entry points for the engine. A native build links the loader. A build without a Vulkan import
// library (the MinGW NGX shim) defines D4R_ENGINE_VK_TABLE and fills this table once with loadVulkan().
#pragma once
#include <vulkan/vulkan.h>
#ifdef D4R_ENGINE_VK_TABLE
namespace d4r {
struct VkTable {
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkCmdSetEvent CmdSetEvent = nullptr;
    PFN_vkCmdResetEvent CmdResetEvent = nullptr;
    PFN_vkCmdWaitEvents CmdWaitEvents = nullptr;
    PFN_vkResetEvent ResetEvent = nullptr;
    PFN_vkGetEventStatus GetEventStatus = nullptr;
    PFN_vkDestroyEvent DestroyEvent = nullptr;
    PFN_vkCreateEvent CreateEvent = nullptr;
    PFN_vkGetDeviceProcAddr GetDeviceProcAddr = nullptr;
    PFN_vkGetPhysicalDeviceFormatProperties GetPhysicalDeviceFormatProperties = nullptr;
    PFN_vkGetPhysicalDeviceImageFormatProperties GetPhysicalDeviceImageFormatProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2 = nullptr;
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkBindBufferMemory BindBufferMemory = nullptr;
    PFN_vkBindImageMemory BindImageMemory = nullptr;
    PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
    PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
    PFN_vkCmdBlitImage CmdBlitImage = nullptr;
    PFN_vkCmdCopyImage CmdCopyImage = nullptr;
    PFN_vkCmdClearColorImage CmdClearColorImage = nullptr;
    PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
    PFN_vkCmdCopyBufferToImage CmdCopyBufferToImage = nullptr;
    PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer = nullptr;
    PFN_vkCmdDispatch CmdDispatch = nullptr;
    PFN_vkCmdDispatchBase CmdDispatchBase = nullptr;
    PFN_vkCmdFillBuffer CmdFillBuffer = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkCmdUpdateBuffer CmdUpdateBuffer = nullptr;
    PFN_vkCmdWriteTimestamp CmdWriteTimestamp = nullptr;
    PFN_vkCmdResetQueryPool CmdResetQueryPool = nullptr;
    PFN_vkCreateQueryPool CreateQueryPool = nullptr;
    PFN_vkDestroyQueryPool DestroyQueryPool = nullptr;
    PFN_vkGetQueryPoolResults GetQueryPoolResults = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
    PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
    PFN_vkCreateImage CreateImage = nullptr;
    PFN_vkCreateImageView CreateImageView = nullptr;
    PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
    PFN_vkCreateSampler CreateSampler = nullptr;
    PFN_vkCreateShaderModule CreateShaderModule = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout = nullptr;
    PFN_vkDestroyImage DestroyImage = nullptr;
    PFN_vkDestroyImageView DestroyImageView = nullptr;
    PFN_vkDestroyPipeline DestroyPipeline = nullptr;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
    PFN_vkDestroySampler DestroySampler = nullptr;
    PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkGetBufferDeviceAddress GetBufferDeviceAddress = nullptr;
    PFN_vkCmdPushConstants CmdPushConstants = nullptr;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements = nullptr;
    PFN_vkGetImageSubresourceLayout GetImageSubresourceLayout = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
    PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;
};
extern VkTable vkTable;
// False when an entry point is missing. Call before constructing a Model.
bool loadVulkan(PFN_vkGetInstanceProcAddr instanceProc, VkInstance instance, VkDevice device);
// False on a game's device older than Vulkan 1.1 without VK_KHR_device_group: no stage may be dispatched in bands there.
inline bool hasDispatchBase() { return vkTable.CmdDispatchBase != nullptr; }
} // namespace d4r
#define vkGetDeviceProcAddr ::d4r::vkTable.GetDeviceProcAddr
#define vkGetPhysicalDeviceFormatProperties ::d4r::vkTable.GetPhysicalDeviceFormatProperties
#define vkGetPhysicalDeviceImageFormatProperties ::d4r::vkTable.GetPhysicalDeviceImageFormatProperties
#define vkGetPhysicalDeviceMemoryProperties ::d4r::vkTable.GetPhysicalDeviceMemoryProperties
#define vkGetPhysicalDeviceProperties ::d4r::vkTable.GetPhysicalDeviceProperties
#define vkGetPhysicalDeviceProperties2 ::d4r::vkTable.GetPhysicalDeviceProperties2
#define vkAllocateDescriptorSets ::d4r::vkTable.AllocateDescriptorSets
#define vkAllocateMemory ::d4r::vkTable.AllocateMemory
#define vkBindBufferMemory ::d4r::vkTable.BindBufferMemory
#define vkBindImageMemory ::d4r::vkTable.BindImageMemory
#define vkCmdBindDescriptorSets ::d4r::vkTable.CmdBindDescriptorSets
#define vkCmdBindPipeline ::d4r::vkTable.CmdBindPipeline
#define vkCmdBlitImage ::d4r::vkTable.CmdBlitImage
#define vkCmdCopyImage ::d4r::vkTable.CmdCopyImage
#define vkCmdClearColorImage ::d4r::vkTable.CmdClearColorImage
#define vkCmdCopyBuffer ::d4r::vkTable.CmdCopyBuffer
#define vkCmdCopyBufferToImage ::d4r::vkTable.CmdCopyBufferToImage
#define vkCmdCopyImageToBuffer ::d4r::vkTable.CmdCopyImageToBuffer
#define vkCmdDispatch ::d4r::vkTable.CmdDispatch
#define vkCmdDispatchBase ::d4r::vkTable.CmdDispatchBase
#define vkCmdFillBuffer ::d4r::vkTable.CmdFillBuffer
#define vkCmdPipelineBarrier ::d4r::vkTable.CmdPipelineBarrier
#define vkCmdUpdateBuffer ::d4r::vkTable.CmdUpdateBuffer
#define vkCmdWriteTimestamp ::d4r::vkTable.CmdWriteTimestamp
#define vkCmdResetQueryPool ::d4r::vkTable.CmdResetQueryPool
#define vkCreateQueryPool ::d4r::vkTable.CreateQueryPool
#define vkDestroyQueryPool ::d4r::vkTable.DestroyQueryPool
#define vkGetQueryPoolResults ::d4r::vkTable.GetQueryPoolResults
#define vkCreateBuffer ::d4r::vkTable.CreateBuffer
#define vkCreateComputePipelines ::d4r::vkTable.CreateComputePipelines
#define vkCreateDescriptorPool ::d4r::vkTable.CreateDescriptorPool
#define vkCreateDescriptorSetLayout ::d4r::vkTable.CreateDescriptorSetLayout
#define vkCreateImage ::d4r::vkTable.CreateImage
#define vkCreateImageView ::d4r::vkTable.CreateImageView
#define vkCreatePipelineLayout ::d4r::vkTable.CreatePipelineLayout
#define vkCreateSampler ::d4r::vkTable.CreateSampler
#define vkCreateShaderModule ::d4r::vkTable.CreateShaderModule
#define vkDestroyBuffer ::d4r::vkTable.DestroyBuffer
#define vkDestroyDescriptorPool ::d4r::vkTable.DestroyDescriptorPool
#define vkDestroyDescriptorSetLayout ::d4r::vkTable.DestroyDescriptorSetLayout
#define vkDestroyImage ::d4r::vkTable.DestroyImage
#define vkDestroyImageView ::d4r::vkTable.DestroyImageView
#define vkDestroyPipeline ::d4r::vkTable.DestroyPipeline
#define vkDestroyPipelineLayout ::d4r::vkTable.DestroyPipelineLayout
#define vkDestroySampler ::d4r::vkTable.DestroySampler
#define vkDestroyShaderModule ::d4r::vkTable.DestroyShaderModule
#define vkFreeMemory ::d4r::vkTable.FreeMemory
#define vkGetBufferMemoryRequirements ::d4r::vkTable.GetBufferMemoryRequirements
#define vkGetBufferDeviceAddress ::d4r::vkTable.GetBufferDeviceAddress
#define vkCmdPushConstants ::d4r::vkTable.CmdPushConstants
#define vkGetImageMemoryRequirements ::d4r::vkTable.GetImageMemoryRequirements
#define vkGetImageSubresourceLayout ::d4r::vkTable.GetImageSubresourceLayout
#define vkMapMemory ::d4r::vkTable.MapMemory
#define vkUnmapMemory ::d4r::vkTable.UnmapMemory
#define vkUpdateDescriptorSets ::d4r::vkTable.UpdateDescriptorSets
#define vkCreateEvent ::d4r::vkTable.CreateEvent
#define vkDestroyEvent ::d4r::vkTable.DestroyEvent
#define vkGetEventStatus ::d4r::vkTable.GetEventStatus
#define vkResetEvent ::d4r::vkTable.ResetEvent
#define vkCmdSetEvent ::d4r::vkTable.CmdSetEvent
#define vkCmdResetEvent ::d4r::vkTable.CmdResetEvent
#define vkCmdWaitEvents ::d4r::vkTable.CmdWaitEvents
#define vkGetPhysicalDeviceQueueFamilyProperties ::d4r::vkTable.GetPhysicalDeviceQueueFamilyProperties
#else
namespace d4r { inline bool hasDispatchBase() { return true; } }   // the loader exports it
#endif
