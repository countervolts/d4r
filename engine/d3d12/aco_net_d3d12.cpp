// d3daco: see aco_net_d3d12.h.
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "aco_net_d3d12.h"
#include "pal_elf.h"
#include "pal_template.h"
#include "../k_trim.h"
#include "../vkhip/vkhip.h"
#include <windows.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace d4r::dx {
using Microsoft::WRL::ComPtr;
namespace {

void check(HRESULT r, const char* what) {
    if (FAILED(r)) {
        char t[48]; std::snprintf(t, sizeof t, ": HRESULT 0x%08lx", static_cast<unsigned long>(r));
        throw std::runtime_error(std::string("d3daco ") + what + t);
    }
}
#define ACO_CHECK(call) check((call), #call)

std::vector<uint8_t> slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("d3daco: cannot read " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}

// ---- AMD's D3D12 driver extension (amdxc64.dll): the factory and the device interface with CreateComputePipelineFromElf
const GUID kIidFactory = {0x014937EC, 0x9288, 0x446F, {0xA9, 0xAC, 0xD7, 0x5A, 0x8E, 0x3A, 0x98, 0x4F}};
const GUID kIidDevice5 = {0xBDC14598, 0xB7D2, 0x4A8D, {0x9C, 0xA5, 0x67, 0x84, 0x8E, 0x2A, 0xF7, 0x45}};
} // namespace
// Not in the unnamed namespace: the driver implements these. There the compiler sees that no class here does and turns
// every call into a call of the pure virtual (g++ -O2, a jump to an address outside the DLL).
struct IAmdExtFactory : IUnknown { virtual HRESULT STDMETHODCALLTYPE CreateInterface(IUnknown* outer, REFIID riid, void** object) = 0; };
struct AmdExtElfInfo { uint32_t type = 2; void* next = nullptr; const void* elf = nullptr; size_t size = 0; uint32_t threads[3] = {1, 1, 1}; };
struct IAmdExtDevice5 : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE CreateGraphicsPipelineState(const void*, const void*, REFIID, void**) = 0;
    virtual void STDMETHODCALLTYPE PushMarker(ID3D12GraphicsCommandList*, const char*) = 0;
    virtual void STDMETHODCALLTYPE PopMarker(ID3D12GraphicsCommandList*) = 0;
    virtual void STDMETHODCALLTYPE SetMarker(ID3D12GraphicsCommandList*, const char*) = 0;
    virtual HRESULT STDMETHODCALLTYPE CheckExtFeatureSupport(uint32_t, void*, size_t) const = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateComputePipelineState(const void*, const void*, REFIID, void**) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreatePipelineState(const void*, const void*, REFIID, void**) = 0;
    virtual void STDMETHODCALLTYPE SetPrimitiveTopology(ID3D12GraphicsCommandList*, uint32_t) = 0;
    virtual HRESULT STDMETHODCALLTYPE CreateComputePipelineFromElf(AmdExtElfInfo* info, REFIID riid, void** pipeline) = 0;
};
namespace {

ComPtr<IAmdExtDevice5> extension(ID3D12Device* device) {
    HMODULE amdxc = GetModuleHandleW(L"amdxc64.dll");
    auto create = amdxc ? reinterpret_cast<HRESULT(__cdecl*)(IUnknown*, REFIID, void**)>(GetProcAddress(amdxc, "AmdExtD3DCreateInterface")) : nullptr;
    ComPtr<IAmdExtFactory> factory; ComPtr<IAmdExtDevice5> device5;
    if (!create || FAILED(create(device, kIidFactory, reinterpret_cast<void**>(factory.GetAddressOf()))) ||
        FAILED(factory->CreateInterface(device, kIidDevice5, reinterpret_cast<void**>(device5.GetAddressOf()))))
        return nullptr;
    return device5;
}

// ---- the PAL container: the template compiled by AMD's Vulkan driver for this adapter, its pipeline ELF
std::vector<uint8_t> templateElf(LUID luid, uint32_t waveSize, std::string& why) {
    HMODULE lib = LoadLibraryW(L"vulkan-1.dll");
    if (!lib) { why = "no Vulkan loader for the PAL container"; return {}; }
    std::vector<uint8_t> elf;
    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(lib, "vkGetInstanceProcAddr"));
    auto vkCreateInstance = gipa ? reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance")) : nullptr;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.pApplicationName = "d4r d3daco"; app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (!vkCreateInstance || vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) { why = "creating a Vulkan instance for the PAL container failed"; return {}; }
#define ACO_VKI(name) auto name = reinterpret_cast<PFN_##name>(gipa(instance, #name))
    ACO_VKI(vkDestroyInstance); ACO_VKI(vkEnumeratePhysicalDevices); ACO_VKI(vkGetPhysicalDeviceProperties2); ACO_VKI(vkCreateDevice); ACO_VKI(vkGetDeviceProcAddr);
#undef ACO_VKI
    VkPhysicalDevice physical = VK_NULL_HANDLE; uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(instance, &count, nullptr) == VK_SUCCESS && count) {
        std::vector<VkPhysicalDevice> all(count); vkEnumeratePhysicalDevices(instance, &count, all.data());
        for (VkPhysicalDevice d : all) {
            VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
            VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
            vkGetPhysicalDeviceProperties2(d, &props);
            if (id.deviceLUIDValid && !std::memcmp(id.deviceLUID, &luid, sizeof luid) && props.properties.vendorID == 0x1002) physical = d;  // AMD's own driver: PAL ELFs
        }
    }
    VkDevice device = VK_NULL_HANDLE;
    if (physical) {
        const float priority = 1;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueCount = 1; qci.pQueuePriorities = &priority;
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executable{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR}; executable.pipelineExecutableInfo = VK_TRUE;
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &executable}; f13.subgroupSizeControl = VK_TRUE;
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13}; f12.bufferDeviceAddress = VK_TRUE;
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
        const char* extensions[] = {VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME};
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = extensions;
        if (vkCreateDevice(physical, &dci, nullptr, &device) != VK_SUCCESS) device = VK_NULL_HANDLE;
    }
    if (device) {
#define ACO_VKD(name) auto name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(device, #name))
        ACO_VKD(vkDestroyDevice); ACO_VKD(vkCreateShaderModule); ACO_VKD(vkDestroyShaderModule); ACO_VKD(vkCreatePipelineLayout); ACO_VKD(vkDestroyPipelineLayout);
        ACO_VKD(vkCreateComputePipelines); ACO_VKD(vkDestroyPipeline); ACO_VKD(vkGetPipelineExecutableInternalRepresentationsKHR);
#undef ACO_VKD
        VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; sci.codeSize = sizeof(pal::TemplateSpirv); sci.pCode = pal::TemplateSpirv;
        VkShaderModule module = VK_NULL_HANDLE;
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 256};
        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; lci.pushConstantRangeCount = 1; lci.pPushConstantRanges = &range;
        VkPipelineLayout layout = VK_NULL_HANDLE; VkPipeline pipeline = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device, &sci, nullptr, &module) == VK_SUCCESS && vkCreatePipelineLayout(device, &lci, nullptr, &layout) == VK_SUCCESS) {
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO}; subgroup.requiredSubgroupSize = waveSize;
            VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; cpi.flags = VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
            cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &subgroup}; cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = module; cpi.stage.pName = "main"; cpi.layout = layout;
            if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipeline) != VK_SUCCESS) pipeline = VK_NULL_HANDLE;
        }
        if (pipeline && vkGetPipelineExecutableInternalRepresentationsKHR) {
            VkPipelineExecutableInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR}; info.pipeline = pipeline; uint32_t n = 0;
            if (vkGetPipelineExecutableInternalRepresentationsKHR(device, &info, &n, nullptr) == VK_SUCCESS && n) {
                std::vector<VkPipelineExecutableInternalRepresentationKHR> reps(n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
                vkGetPipelineExecutableInternalRepresentationsKHR(device, &info, &n, reps.data());
                std::vector<std::vector<uint8_t>> data(n);
                for (uint32_t i = 0; i < n; i++) data[i].resize(reps[i].dataSize), reps[i].pData = data[i].data();
                vkGetPipelineExecutableInternalRepresentationsKHR(device, &info, &n, reps.data());
                static constexpr uint8_t magic[] = {0x7F, 'E', 'L', 'F'};
                for (uint32_t i = 0; i < n && elf.empty(); i++) {
                    auto at = std::search(data[i].begin(), data[i].end(), magic, magic + 4);
                    if (!std::strncmp(reps[i].name, "ELF", 3) && at != data[i].end()) elf.assign(at, data[i].end());
                }
            }
        }
        if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
        if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
        if (module) vkDestroyShaderModule(device, module, nullptr);
        vkDestroyDevice(device, nullptr);
    }
    vkDestroyInstance(instance, nullptr);   // the loader stays: drivers and layers it loaded may keep threads of their own
    if (elf.empty()) why = "AMD's Vulkan driver gave no pipeline ELF for the PAL container";
    return elf;
}

// One HIP kernel as pal_elf.h's input: the module's .text with its globals redirected into the D3D12 buffer at dataVa;
// the kernel argument pointer comes from user-data entries 4 and 5 (root parameter 0, a root descriptor).
pal::Kernel palKernel(const vkhip::Module& m, const vkhip::Kernel& k, uint64_t dataVa, uint32_t bx, uint32_t by, uint32_t bz) {
    pal::Kernel p;
    p.text = m.patchedText(dataVa);
    p.entry = uint32_t(k.entry - m.textVa);
    p.rsrc1 = k.rsrc1; p.rsrc2 = k.rsrc2; p.rsrc3 = k.rsrc3; p.props = k.props;
    p.lds = k.lds; p.scratch = k.scratch;
    p.block[0] = bx; p.block[1] = by; p.block[2] = bz;
    p.argEntry = 4;
    p.name = k.name;
    if (k.kernargSgpr != 0 || k.table) throw std::runtime_error("d3daco: " + k.name + ": unexpected kernel entry state");
    return p;
}

// preset K's network, as engine/hip_net.cpp builds it
struct LayerParamsK { int32_t W, H; uint64_t in, skip, out24, out32; uint64_t pad40, pad48; int32_t sx, sy; uint64_t w; uint8_t rest[104]; };
static_assert(sizeof(LayerParamsK) == 176 && offsetof(LayerParamsK, in) == 8 && offsetof(LayerParamsK, w) == 64, "K param block");
struct KLayer { const char* name; uint32_t divisor, cin, c, out24ch; int role; };
constexpr KLayer KPlan[11] = {
    {"enc0", 1, 16, 32, 64, -1}, {"enc1", 2, 64, 64, 64, -1}, {"enc2", 4, 64, 64, 96, -1}, {"enc3", 8, 96, 96, 128, 2},
    {"enc4", 16, 128, 128, 160, 1}, {"dec5", 32, 160, 160, 160, 0}, {"dec4", 16, 160, 128, 128, 1}, {"dec3", 8, 128, 96, 96, 2},
    {"dec2", 4, 96, 64, 64, -1}, {"dec1", 2, 64, 64, 64, -1}, {"dec0", 1, 64, 32, 40, -1}};
constexpr uint32_t KLayers = 11, Phases = 8;
constexpr int32_t KCycle[8][2] = {{0, 2}, {5, 6}, {4, 0}, {1, 4}, {7, 5}, {2, 1}, {3, 7}, {6, 3}};
void kShift(int role, uint32_t frame, int32_t& sx, int32_t& sy) {
    if (role < 0) { sx = sy = 4; return; }
    int32_t x = KCycle[frame % 8][0], y = KCycle[frame % 8][1];
    for (int d = 0; d < role; ++d) { x = (2 * x + 4) & 7; y = (2 * y + 4) & 7; }
    sx = x; sy = y;
}
uint64_t alignUp(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

struct Module { std::string name; std::vector<uint8_t> hsaco; vkhip::Module m; ComPtr<ID3D12Resource> data; uint64_t dataVa = 0; };
struct Node { int mod = 0; std::string kernel; uint32_t gx = 1, gy = 1, bx = 32, by = 1, bz = 1; LayerParamsK p{}; ID3D12PipelineState* pso = nullptr; uint64_t kernarg = 0; ID3D12Resource* barrierRes[2] = {nullptr, nullptr}; bool globalBarrier = false; };

uint32_t global32(const Module& m, const char* name, uint32_t fallback) {
    auto it = m.m.globals.find(name);
    if (it == m.m.globals.end() || it->second.size != 4 || it->second.va < m.m.dataLo || it->second.va + 4 > m.m.dataHi) return fallback;
    uint32_t v; std::memcpy(&v, &m.m.dataInit[it->second.va - m.m.dataLo], 4);
    return v ? v : fallback;
}

} // namespace

struct AcoNetworkDx::Impl {
    ComPtr<ID3D12Device> device;
    void (*log)(const char*) = nullptr;
    ComPtr<ID3D12RootSignature> rootSignature;
    ComPtr<ID3D12Resource> tokens, head;
    std::vector<ComPtr<ID3D12Resource>> buffers;          // every other buffer the kernels reach by address
    ComPtr<ID3D12Resource> kernargs;
    std::vector<Module> modules;
    std::vector<ComPtr<ID3D12PipelineState>> pipelines;
    std::map<std::string, ID3D12PipelineState*> byKey;
    std::vector<Node> preps, phase[Phases];
    uint32_t frame = 0;
    // one-off work on a queue of our own
    ComPtr<ID3D12CommandQueue> queue; ComPtr<ID3D12CommandAllocator> allocator; ComPtr<ID3D12GraphicsCommandList> list; ComPtr<ID3D12Fence> fence; uint64_t fenceValue = 0; HANDLE event = nullptr;
    std::vector<ComPtr<ID3D12Resource>> uploads;

    void say(const char* fmt, ...) const {
        if (!log) return;
        char text[256]; va_list args; va_start(args, fmt); std::vsnprintf(text, sizeof text, fmt, args); va_end(args); log(text);
    }
    ~Impl() { if (event) CloseHandle(event); }

    ComPtr<ID3D12Resource> makeBuffer(uint64_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state) {
        D3D12_HEAP_PROPERTIES hp{heap};
        D3D12_RESOURCE_DESC rd{}; rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width = alignUp(std::max<uint64_t>(bytes, 256), 65536); rd.Height = rd.DepthOrArraySize = rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = heap == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
        ComPtr<ID3D12Resource> r;
        ACO_CHECK(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&r)));
        return r;
    }
    // a device-local buffer the kernels use by address (committed resources start zeroed)
    ComPtr<ID3D12Resource> deviceBuffer(uint64_t bytes) {
        auto r = makeBuffer(bytes + 4096, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        return r;
    }
    void upload(ID3D12Resource* destination, uint64_t offset, const void* data, uint64_t bytes) {
        auto up = makeBuffer(bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* p = nullptr; D3D12_RANGE none{0, 0}; ACO_CHECK(up->Map(0, &none, &p)); std::memcpy(p, data, bytes); up->Unmap(0, nullptr);
        list->CopyBufferRegion(destination, offset, up.Get(), 0, bytes);
        uploads.push_back(up);
    }
    void begin() { ACO_CHECK(allocator->Reset()); ACO_CHECK(list->Reset(allocator.Get(), nullptr)); }
    void submitAndWait() {
        ACO_CHECK(list->Close()); ID3D12CommandList* l[] = {list.Get()}; queue->ExecuteCommandLists(1, l);
        ACO_CHECK(queue->Signal(fence.Get(), ++fenceValue)); ACO_CHECK(fence->SetEventOnCompletion(fenceValue, event));
        if (WaitForSingleObject(event, 10000) != WAIT_OBJECT_0) throw std::runtime_error("d3daco: the GPU did not finish the set-up work");
        uploads.clear();
    }
    ID3D12PipelineState* pipelineFor(const Node& n, const std::vector<uint8_t>* container, const ComPtr<IAmdExtDevice5>& ext) {
        char key[256]; std::snprintf(key, sizeof key, "%d/%s/%u.%u.%u", n.mod, n.kernel.c_str(), n.bx, n.by, n.bz);
        auto it = byKey.find(key); if (it != byKey.end()) return it->second;
        Module& md = modules[n.mod];
        auto kernel = md.m.kernels.find(n.kernel);
        if (kernel == md.m.kernels.end()) throw std::runtime_error("d3daco: " + md.name + " has no kernel " + n.kernel);
        const char* scratchEnv = std::getenv("D4R_VKHIP_SCRATCH");
        const bool scratchOk = pal::isGfx12(md.m.mach) && !(scratchEnv && scratchEnv[0] == '0');
        if (kernel->second.scratch && !scratchOk) throw std::runtime_error("d3daco: " + n.kernel + " uses scratch (spills); not supported");
        const pal::Bytes elf = pal::build(*container, palKernel(md.m, kernel->second, md.dataVa, n.bx, n.by, n.bz));
        AmdExtElfInfo info; info.elf = elf.data(); info.size = elf.size();
        info.threads[0] = n.bx; info.threads[1] = n.by; info.threads[2] = n.bz;
        ComPtr<ID3D12PipelineState> pso;
        const HRESULT hr = ext->CreateComputePipelineFromElf(&info, __uuidof(ID3D12PipelineState), reinterpret_cast<void**>(pso.GetAddressOf()));
        if (FAILED(hr) || !pso) check(FAILED(hr) ? hr : E_FAIL, ("CreateComputePipelineFromElf " + n.kernel).c_str());
        pipelines.push_back(pso); byKey[key] = pso.Get();
        return pso.Get();
    }
};

AcoNetworkDx::AcoNetworkDx(ID3D12Device* device, const std::string& directory, uint32_t width, uint32_t height, uint64_t tokensBytes,
                           uint64_t headBytes, void (*log)(const char*))
    : impl(std::make_unique<Impl>()) {
    auto& n = *impl; n.device = device; n.log = log;
    const auto started = std::chrono::steady_clock::now();
    auto ext = extension(device);
    if (!ext) throw std::runtime_error("d3daco: AMD's D3D12 driver extension is not available");
    if (width < 256 || height < 256 || width > 8192 || height > 8192) throw std::runtime_error("d3daco: K output dimensions must be 256..8192");
    const auto file = slurp(directory + "/hipnet.bin");
    if (file.size() < 16 || std::memcmp(file.data(), "D4RKHIP1", 8)) throw std::runtime_error("d3daco: " + directory + " has no preset K hipnet.bin");
    uint32_t count = 0; std::memcpy(&count, file.data() + 8, 4);
    if (count != KLayers || file.size() < 16 + 64ull * count) throw std::runtime_error("d3daco: invalid hipnet.bin");

    // queue for the one-off work
    D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
    ACO_CHECK(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&n.queue)));
    ACO_CHECK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&n.allocator)));
    ACO_CHECK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, n.allocator.Get(), nullptr, IID_PPV_ARGS(&n.list)));
    ACO_CHECK(n.list->Close());
    ACO_CHECK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&n.fence)));
    n.event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    // root signature: one root UAV, the kernarg block of the dispatch (user data entries 4 and 5)
    {
        D3D12_ROOT_PARAMETER rp{}; rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; rp.Descriptor = {0, 0}; rp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC rsd{}; rsd.NumParameters = 1; rsd.pParameters = &rp;
        ComPtr<ID3DBlob> blob, error;
        ACO_CHECK(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, &error));
        ACO_CHECK(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&n.rootSignature)));
    }

    // the token grid (makeKShape: max 256, align 32 of the output's quarter resolution)
    const uint32_t tw = std::max(256u, ((width + 3) / 4 + 31) / 32 * 32), th = std::max(256u, ((height + 3) / 4 + 31) / 32 * 32);
    if (tokensBytes < uint64_t(tw) * th * 16 * 2 || headBytes < uint64_t(tw) * th * 40 * 2) throw std::runtime_error("d3daco: the token/head buffers are too small");
    n.tokens = n.makeBuffer(tokensBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
    n.head = n.makeBuffer(headBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);

    n.begin();
    // code objects, weights and the modules' data images
    const char* accEnv = std::getenv("D4R_PREFER_ACCURACY");
    const bool useAccDir = accEnv && accEnv[0] != '\0' && std::strcmp(accEnv, "0") != 0 &&
                           GetFileAttributesA((directory + "/hip-accuracy/dltss_pwin_enc0_layer.hsaco").c_str()) != INVALID_FILE_ATTRIBUTES;
    const std::string hipSubdir = useAccDir ? "/hip-accuracy/" : "/hip/";
    n.modules.resize(KLayers);
    std::vector<uint64_t> weightsVa(KLayers);
    std::vector<ComPtr<ID3D12Resource>> weights(KLayers);
    for (uint32_t i = 0; i < count; ++i) {
        const char* e = reinterpret_cast<const char*>(file.data()) + 16 + 64 * i;
        char name[33]{}; std::memcpy(name, e, 32);
        uint64_t at, bytes; std::memcpy(&at, e + 48, 8); std::memcpy(&bytes, e + 56, 8);
        if (at > file.size() || bytes > file.size() - at) throw std::runtime_error("d3daco: invalid hipnet.bin layer");
        if (std::strcmp(name, (std::string("dltss_pwin_") + KPlan[i].name + "_layer").c_str())) throw std::runtime_error(std::string("d3daco: unexpected K layer order: ") + name);
        Module& md = n.modules[i]; md.name = name;
        md.hsaco = slurp(directory + hipSubdir + name + ".hsaco");
        if (!md.m.parse(md.hsaco)) throw std::runtime_error("d3daco: " + md.name + ": " + md.m.error);
        if (!pal::isGfx11Or12(md.m.mach)) throw std::runtime_error("d3daco: " + md.name + " is not built for RDNA3/RDNA4 (gfx11/gfx12)");
        const uint64_t dataBytes = std::max<uint64_t>(md.m.dataHi - md.m.dataLo, 256);
        md.data = n.deviceBuffer(dataBytes); md.dataVa = md.data->GetGPUVirtualAddress();
        if (!md.m.dataInit.empty()) n.upload(md.data.Get(), 0, md.m.dataInit.data(), md.m.dataInit.size());
        weights[i] = n.deviceBuffer(bytes); weightsVa[i] = weights[i]->GetGPUVirtualAddress();
        n.upload(weights[i].Get(), 0, file.data() + at, bytes);
    }
    // activations: as engine/hip_net.cpp (encoders keep their out24 merged and a full-size copy; dec0 writes the head)
    std::vector<uint64_t> act(KLayers, 0), full(5, 0);
    std::vector<ID3D12Resource*> actRes(KLayers, nullptr), fullRes(5, nullptr);
    auto allocate = [&](uint64_t bytes, ID3D12Resource** outRes) { auto b = n.deviceBuffer(bytes); *outRes = b.Get(); n.buffers.push_back(b); return b->GetGPUVirtualAddress(); };
    for (uint32_t i = 0; i < KLayers; ++i) {
        const auto& p = KPlan[i]; const uint32_t w = tw / p.divisor, h = th / p.divisor;
        const uint32_t ow = i < 5 ? tw / (2 * p.divisor) : w, oh = i < 5 ? th / (2 * p.divisor) : h;
        if (i + 1 != KLayers) act[i] = allocate(uint64_t(ow) * oh * p.out24ch * 2, &actRes[i]);
        if (i < 5) full[i] = allocate(uint64_t(w) * h * p.c * 2, &fullRes[i]);
    }
    const uint64_t tokensVa = n.tokens->GetGPUVirtualAddress(), headVa = n.head->GetGPUVirtualAddress();
    std::vector<LayerParamsK> base(KLayers);
    for (uint32_t i = 0; i < KLayers; ++i) {
        const auto& p = KPlan[i]; auto& q = base[i]; std::memset(&q, 0, sizeof q);
        q.W = int32_t(tw / p.divisor); q.H = int32_t(th / p.divisor);
        q.in = i == 0 ? tokensVa : act[i - 1]; q.skip = i >= 6 ? full[10 - i] : 0; q.out24 = i + 1 == KLayers ? headVa : act[i]; q.out32 = i < 5 ? full[i] : 0;
        kShift(p.role, 0, q.sx, q.sy); q.w = weightsVa[i];
    }
    for (auto& w : weights) n.buffers.push_back(w);
    for (auto& m : n.modules) n.buffers.push_back(m.data);

    // the nodes: preps once, eight window phases (preset K's eight-frame cycle)
    const char* trimEnv = std::getenv("D4R_ENGINE_K_TRIM");
    const bool trim = !trimEnv || std::strcmp(trimEnv, "0") != 0;
    for (uint32_t phase = 0; phase < Phases; ++phase) {
        uint32_t trimmed[2][11]{};
        if (trim) {
            int32_t size[2][11], shift[2][11];
            for (uint32_t i = 0; i < 11; ++i) { size[0][i] = base[i].W; size[1][i] = base[i].H; kShift(KPlan[i].role, phase, shift[0][i], shift[1][i]); }
            trimmedGroups(size, shift, {width, height}, trimmed);
        }
        for (uint32_t i = 0; i < KLayers; ++i) {
            Module& md = n.modules[i]; LayerParamsK params = base[i]; kShift(KPlan[i].role, phase, params.sx, params.sy);
            const uint32_t blockZ = global32(md, "d4r_block_z", 4), gridX = global32(md, "d4r_grid_x", 0), gridY = global32(md, "d4r_grid_y", 0);
            std::vector<std::string> posts;
            for (int j = 1; j <= 8; ++j) { const std::string t = md.name + "_post" + std::to_string(j); if (!md.m.kernels.count(t)) break; posts.push_back(t); }
            if (!posts.empty()) {
                Node nd; nd.mod = int(i); nd.kernel = md.name; nd.p = params; nd.gx = gridX; nd.gy = gridY ? gridY : 1; nd.bz = blockZ; nd.globalBarrier = true; n.phase[phase].push_back(nd);
                for (size_t j = 0; j < posts.size(); ++j) {
                    const std::string suffix = "_post" + std::to_string(j + 1);
                    Node ps; ps.mod = int(i); ps.kernel = posts[j]; ps.p = params;
                    ps.gx = global32(md, ("d4r" + suffix + "_grid_x").c_str(), 0); ps.gy = global32(md, ("d4r" + suffix + "_grid_y").c_str(), 0);
                    if (!ps.gx) ps.gx = gridX; if (!ps.gy) ps.gy = 1;
                    ps.bx = global32(md, ("d4r" + suffix + "_block_x").c_str(), 32); ps.by = global32(md, ("d4r" + suffix + "_block_y").c_str(), 1); ps.bz = global32(md, ("d4r" + suffix + "_block_z").c_str(), 1);
                    ps.globalBarrier = true;
                    n.phase[phase].push_back(ps);
                }
            } else {
                Node nd; nd.mod = int(i); nd.kernel = md.name; nd.p = params;
                nd.gx = trim ? trimmed[0][i] : uint32_t(params.W + params.sx + 7) / 8; nd.gy = trim ? trimmed[1][i] : uint32_t(params.H + params.sy + 7) / 8; nd.bz = blockZ;
                nd.barrierRes[0] = (i + 1 == KLayers) ? n.head.Get() : actRes[i];
                nd.barrierRes[1] = (i < 5) ? fullRes[i] : nullptr;
                n.phase[phase].push_back(nd);
            }
        }
    }
    for (uint32_t i = 0; i < KLayers; ++i) {
        Module& md = n.modules[i];
        if (!md.m.kernels.count(md.name + "_prep")) continue;
        Node pr; pr.mod = int(i); pr.kernel = md.name + "_prep"; pr.p = base[i]; pr.gx = global32(md, "d4r_prep_blocks", 0); pr.bx = 128;
        if (!pr.gx) throw std::runtime_error("d3daco: " + md.name + ": prep kernel without d4r_prep_blocks");
        n.preps.push_back(pr);
    }

    // pipelines, and the kernarg blocks (one 256-byte slot per node)
    std::string why;
    const LUID luid = device->GetAdapterLuid();
    const auto container = templateElf(luid, 32, why);
    if (container.empty()) throw std::runtime_error("d3daco: " + why);
    const uint32_t gpuMach = pal::machOf(container);
    if (!pal::isGfx11Or12(gpuMach)) throw std::runtime_error("d3daco: the GPU is not RDNA3/RDNA4 (gfx11/gfx12)");
    for (const auto& md : n.modules)
        if (pal::isGfx11(md.m.mach) != pal::isGfx11(gpuMach) || pal::isGfx12(md.m.mach) != pal::isGfx12(gpuMach))
            throw std::runtime_error("d3daco: " + md.name + " target architecture does not match the GPU");
    const auto templateDone = std::chrono::steady_clock::now();
    for (auto& nd : n.preps) nd.pso = n.pipelineFor(nd, &container, ext);
    for (auto& ph : n.phase) for (auto& nd : ph) nd.pso = n.pipelineFor(nd, &container, ext);
    size_t slots = n.preps.size(); for (auto& ph : n.phase) slots += ph.size();
    n.kernargs = n.deviceBuffer(slots * 256);
    std::vector<uint8_t> block(slots * 256, 0);
    size_t at = 0;
    auto place = [&](Node& nd) { std::memcpy(&block[at * 256], &nd.p, sizeof nd.p); nd.kernarg = n.kernargs->GetGPUVirtualAddress() + at * 256; ++at; };
    for (auto& nd : n.preps) place(nd);
    for (auto& ph : n.phase) for (auto& nd : ph) place(nd);
    n.upload(n.kernargs.Get(), 0, block.data(), block.size());
    n.submitAndWait();

    // weight images: every layer's prep kernel, once (HIP does the same at creation)
    n.begin();
    n.list->SetComputeRootSignature(n.rootSignature.Get());
    for (auto& nd : n.preps) {
        n.list->SetPipelineState(nd.pso); n.list->SetComputeRootUnorderedAccessView(0, nd.kernarg); n.list->Dispatch(nd.gx, nd.gy, 1);
        D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; n.list->ResourceBarrier(1, &b);
    }
    n.submitAndWait();

    const double templateMs = std::chrono::duration<double, std::milli>(templateDone - started).count();
    const double totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    n.say("d3daco: preset K network on the model's HIP layers as D3D12 pipelines (%zu pipelines, %zu dispatches per frame; PAL container %.0f ms, total %.0f ms)",
          n.pipelines.size(), n.phase[0].size(), templateMs, totalMs);
}

AcoNetworkDx::~AcoNetworkDx() = default;
ID3D12Resource* AcoNetworkDx::tokens() const { return impl->tokens.Get(); }
ID3D12Resource* AcoNetworkDx::head() const { return impl->head.Get(); }
uint32_t AcoNetworkDx::recorded() const { return impl->frame; }
uint32_t AcoNetworkDx::nodes() const { return uint32_t(impl->phase[0].size()); }

void AcoNetworkDx::record(ID3D12GraphicsCommandList* list) {
    auto& n = *impl;
    const auto& nodes = n.phase[n.frame % Phases];
    ++n.frame;
    list->SetComputeRootSignature(n.rootSignature.Get());
    D3D12_RESOURCE_BARRIER entry{}; entry.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; entry.UAV.pResource = n.tokens.Get();
    list->ResourceBarrier(1, &entry);                     // the front's token writes
    ID3D12PipelineState* last = nullptr;
    for (const auto& nd : nodes) {
        if (nd.pso != last) { list->SetPipelineState(nd.pso); last = nd.pso; }
        list->SetComputeRootUnorderedAccessView(0, nd.kernarg);
        list->Dispatch(nd.gx, nd.gy, 1);
        if (nd.globalBarrier) {
            D3D12_RESOURCE_BARRIER all{}; all.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            list->ResourceBarrier(1, &all);
        } else {
            D3D12_RESOURCE_BARRIER ub[2]{};
            UINT nb = 0;
            if (nd.barrierRes[0]) { ub[nb].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ub[nb++].UAV.pResource = nd.barrierRes[0]; }
            if (nd.barrierRes[1]) { ub[nb].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ub[nb++].UAV.pResource = nd.barrierRes[1]; }
            if (nb) list->ResourceBarrier(nb, ub);
        }
    }
}
} // namespace d4r::dx
