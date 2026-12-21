#pragma once
#include <vulkan/vulkan_core.h>
#include <sstream>
#include <string>

// Inspect metadata before constructing any pipeline. Old default D/E and F models require FP8;
// only the explicitly marked gfx11 D/E/F models and the A - C CNN use f16 cooperative matrices.
inline bool d4r_rr_model_compatible(const std::string& metadata, bool f16Matrices, bool fp8Matrices)
{
    std::istringstream lines(metadata);
    std::string line;
    if (!std::getline(lines, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line == "D4RR0003") return f16Matrices; // presets A - C, the CNN: binary16 matrices only
    // D4RR0001 (D, E) and D4RR0002 (F): FP8 matrices unless the model says "arithmetic gfx11" (RDNA3: FP8
    // products on binary16 cooperative matrices) or "arithmetic gfx10" (RDNA2/RADV: the same arithmetic emulated
    // with v_dot2_f32_f16, requiring neither cooperative matrices nor float8)
    if (line != "D4RR0001" && line != "D4RR0002") return false;
    bool widened = false, software = false;
    while (std::getline(lines, line))
    {
        std::istringstream fields(line);
        std::string key, value; fields >> key >> value;
        if (key == "arithmetic")
        {
            if (value == "gfx11") widened = true;
            else if (value == "gfx10") software = true;
            else return false;
        }
    }
    if (software) return true;   // v_dot2_f32_f16 (VALVE mixed float dot product) works on RDNA2/3/4
    return widened ? f16Matrices : fp8Matrices;
}

// The engine subfolder of Ray Reconstruction slot `slot` (0 D, 1 E, 2 F, 3 A, 4 B, 5 C, 6 F at
// [RayReconstruction] Speed = fast) for a GPU with (or without) f16/FP8 cooperative-matrix tuples. Exact models
// get their -gfx11/-gfx10 suffix in rr_model_directory; the fast slot follows the same GPU arithmetic split on
// the Vulkan engine route: rr-f-fast with FP8 matrices (RDNA4), rr-f-gfx11-fast with f16 ones (RDNA3), else
// rr-f-gfx10-fast (RDNA2). The native Windows D3D12 route only knows rr-f-gfx11-fast.
inline const wchar_t* d4r_rr_model_folder(int slot, bool f16Matrices, bool fp8Matrices)
{
    static const wchar_t* const folders[7] = {L"\\engine\\rr-d", L"\\engine\\rr-e", L"\\engine\\rr-f",
                                              L"\\engine\\rr-a", L"\\engine\\rr-b", L"\\engine\\rr-c",
                                              L"\\engine\\rr-f-fast"};
    if (slot < 0 || slot > 6) return folders[0];
    if (slot == 6 && !fp8Matrices)
        return f16Matrices ? L"\\engine\\rr-f-gfx11-fast" : L"\\engine\\rr-f-gfx10-fast";
    return folders[slot];
}

// NGX runs rr2_post_kernel_3_2 below 4/3 scaling (output/render < 4/3: DLAA and near-native); the ordinary
// rr2_post_kernel handles output/render >= 4/3. Kept inline here so the engine guards and their tests agree.
inline bool d4r_rr_needs_post_3_2(unsigned int outWidth, unsigned int outHeight, unsigned int renderWidth,
                                  unsigned int renderHeight)
{
    return 3ull * outWidth < 4ull * renderWidth || 3ull * outHeight < 4ull * renderHeight;
}

inline bool d4r_matrix_tuple(const VkCooperativeMatrixPropertiesKHR& p, VkComponentTypeKHR operand)
{
    return p.MSize == 16 && p.NSize == 16 && p.KSize == 16 && p.scope == VK_SCOPE_SUBGROUP_KHR &&
        p.AType == operand && p.BType == operand && p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
        p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && !p.saturatingAccumulation;
}
