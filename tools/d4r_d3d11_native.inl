// Native D3D11 NGX route (Wine/Proton, the game's D3D11 runs on DXVK). Included at the end of d4r_nvngx_shim.cpp.
//
// A D3D11 game (or OptiScaler's Dx11Upscaler = dlss) creates and evaluates DLSS on a D3D11 device. d4r does not run an
// engine on D3D11: it takes DXVK's own Vulkan device (tools/d4r_d3d11_bridge.cpp, DXVK's IDXGIVkInterop* interfaces),
// initialises the native Vulkan frontend on it (d4r_vulkan_frontend.inl) and, for each evaluation, hands the frontend
// VkImages of the game's textures in place of the D3D11 resources, recorded into the bridge's command buffer, which
// is submitted on DXVK's queue between the game's D3D11 work. Zero copies.
//
// The engine needs device features DXVK does not enable itself (patches/dxvk/0001, run with D4R_DXVK_ENGINE=1); on a
// stock DXVK the frontend's CUDA staging route takes the frames instead. When the device is not DXVK at all, CreateFeature
// is refused and the caller keeps its other upscalers (OptiScaler's dlss_12 route never reaches CreateFeature here).
#include "d4r_d3d11_bridge.h" // the bridge itself is its own unit (tools/d4r_d3d11_bridge.cpp): it shares names with the shim

namespace {
struct D11State
{
    std::mutex mutex;
    ID3D11Device* device = nullptr;
    unsigned long long appId = 0;
    std::wstring dataPath = L".";
    unsigned int sdkVersion = 0;
    bool haveProject = false;
    ProjectIdentity project;
    bool ready = false;
    bool failed = false;
    unsigned evaluated = 0;
};
D11State g_d11;
}

static void d11_record_init(unsigned long long id, const wchar_t* dataPath, void* device, unsigned int sdkVersion,
                            const NgxFeatureCommonInfo*, const ProjectIdentity* project)
{
    std::lock_guard<std::mutex> lock(g_d11.mutex);
    if (g_d11.device == nullptr && device != nullptr)
    {
        g_d11.device = static_cast<ID3D11Device*>(device);
        g_d11.device->AddRef();
    }
    g_d11.appId = id;
    g_d11.dataPath = dataPath != nullptr ? dataPath : L".";
    g_d11.sdkVersion = sdkVersion;
    g_d11.haveProject = project != nullptr;
    if (project != nullptr)
        g_d11.project = *project;
}

// Starts the bridge and the Vulkan frontend on the first CreateFeature, never at Init: a caller that only probes
// (or that uses the D3D12 route) must not touch DXVK or CUDA.
static bool d11_ready()
{
    std::lock_guard<std::mutex> lock(g_d11.mutex);
    if (g_d11.ready)
        return true;
    if (g_d11.failed || g_d11.device == nullptr)
        return false;
    g_d11.failed = true;
    if (!d4r_d11_bridge_init(g_d11.device))
    {
        logf("D3D11 native route: the device is not DXVK's (no IDXGIVkInteropDevice); DLSS stays on OptiScaler's D3D12 route");
        return false;
    }
    D4rVkHandles handles = {};
    if (!d4r_d11_vk_handles(&handles))
    {
        logf("D3D11 native route: no Vulkan handles from DXVK");
        return false;
    }
    const NgxResult result = native_vk_init(g_d11.appId, g_d11.dataPath.c_str(), handles.instance, handles.physical,
                                            handles.device, handles.getInstanceProcAddr, handles.getDeviceProcAddr,
                                            nullptr, g_d11.sdkVersion, g_d11.haveProject ? &g_d11.project : nullptr);
    logf("D3D11 native route: DXVK's Vulkan device %p (queue family %u), native Vulkan NGX init -> 0x%08x",
         static_cast<void*>(handles.device), handles.queueFamily, result);
    if (result != NGX_SUCCESS)
        return false;
    g_d11.failed = false;
    g_d11.ready = true;
    return true;
}

static NgxResult d11_create_feature(void*, unsigned int featureId, void* parameters, NgxHandle** handle)
{
    if (!d11_ready())
    {
        logf("NVSDK_NGX_D3D11_CreateFeature(feature=%u) refused: no DXVK Vulkan device for the native route", featureId);
        return NGX_FAIL_FEATURE_NOT_SUPPORTED;
    }
    const NgxResult result = NVSDK_NGX_VULKAN_CreateFeature(VK_NULL_HANDLE, featureId, parameters, handle);
    logf("NVSDK_NGX_D3D11_CreateFeature(feature=%u) -> 0x%08x", featureId, result);
    return result;
}

static NgxResult d11_evaluate_feature(void* context, const NgxHandle* handle, void* parameters, void*)
{
    if (!g_d11.ready || context == nullptr || parameters == nullptr)
        return NGX_FAIL_NOT_INITIALIZED;
    auto* deviceContext = static_cast<ID3D11DeviceContext*>(context);
    static const char* const names[] = {"Color", "Depth", "MotionVectors", "ExposureTexture", "Output"};
    void* original[5] = {};
    NgxVkResource resources[5] = {};
    bool replaced[5] = {};
    NgxResult result = NGX_SUCCESS;
    for (int i = 0; i < 5 && result == NGX_SUCCESS; ++i)
    {
        d4r_ngx_get_void(parameters, names[i], &original[i]);
        if (original[i] == nullptr)
            continue;
        ID3D11Texture2D* texture = nullptr;
        static_cast<IUnknown*>(original[i])->QueryInterface(__uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&texture));
        D4rVkImage image = {};
        image.write = i == 4;
        if (texture != nullptr)
        {
            D3D11_TEXTURE2D_DESC desc = {};
            texture->GetDesc(&desc);
            // DXVK makes a typeless R16G16 resource UNORM; motion vectors are signed floats
            if (i == 2 && (desc.Format == DXGI_FORMAT_R16G16_TYPELESS || desc.Format == DXGI_FORMAT_R16G16_FLOAT))
                image.format = VK_FORMAT_R16G16_SFLOAT;
            static unsigned logged[5];
            if (logged[i]++ < 2)
                logf("D3D11 evaluate: %s dxgi format %u, %ux%u", names[i], unsigned(desc.Format), desc.Width, desc.Height);
        }
        const bool imported = texture != nullptr && d4r_d11_import_texture(texture, &image);
        if (texture != nullptr)
            texture->Release();
        if (!imported)
        {
            logf("D3D11 evaluate: %s is not a 2D DXVK texture the bridge can import", names[i]);
            result = NGX_FAIL_INVALID_PARAMETER;
            break;
        }
        NgxVkImage& out = resources[i].resource.image;
        out.view = image.view;
        out.image = image.image;
        out.range = image.range;
        out.format = image.format;
        out.width = image.width;
        out.height = image.height;
        resources[i].type = 0;
        resources[i].readWrite = i == 4;
    }
    if (result == NGX_SUCCESS && !d4r_d11_begin_eval(deviceContext))
        result = NGX_FAIL_PLATFORM_ERROR;
    if (result == NGX_SUCCESS)
    {
        for (int i = 0; i < 5; ++i)
            if (original[i] != nullptr)
            {
                d4r_ngx_set_void(parameters, names[i], &resources[i]);
                replaced[i] = true;
            }
        // optional hint textures are D3D11 objects here, not NgxVkResources: leave them out of the call
        static const char* const hints[] = {"DLSS.Input.Bias.Current.Color.Mask", "TransparencyMask"};
        void* hintOriginal[2] = {};
        for (int h = 0; h < 2; ++h)
        {
            d4r_ngx_get_void(parameters, hints[h], &hintOriginal[h]);
            if (hintOriginal[h] != nullptr)
            {
                static bool logged[2];
                if (!logged[h]) { logged[h] = true; logf("D3D11 evaluate: %s given, ignored", hints[h]); }
                d4r_ngx_set_void(parameters, hints[h], nullptr);
            }
        }
        result = NVSDK_NGX_VULKAN_EvaluateFeature(d4r_d11_eval_cmd(), handle, parameters, nullptr);
        for (int h = 0; h < 2; ++h)
            if (hintOriginal[h] != nullptr)
                d4r_ngx_set_void(parameters, hints[h], hintOriginal[h]);
        for (int i = 0; i < 5; ++i)
            if (replaced[i])
                d4r_ngx_set_void(parameters, names[i], original[i]);
        if (!d4r_d11_end_eval(deviceContext) && result == NGX_SUCCESS)
            result = NGX_FAIL_PLATFORM_ERROR;
    }
    if (g_d11.evaluated++ == 0 || result != NGX_SUCCESS)
        logf("NVSDK_NGX_D3D11_EvaluateFeature #%u -> 0x%08x (bridge submit %.3f ms)", g_d11.evaluated, result,
             d4r_d11_last_submit_ms());
    return result;
}

static NgxResult d11_release_feature(NgxHandle* handle)
{
    if (!g_d11.ready)
        return NGX_SUCCESS;
    return NVSDK_NGX_VULKAN_ReleaseFeature(handle);
}

static void d11_shutdown()
{
    if (!g_d11.ready)
        return;
    NVSDK_NGX_VULKAN_Shutdown();
    d4r_d11_bridge_shutdown();
    g_d11.ready = false;
}
