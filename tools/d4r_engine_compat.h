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

inline bool d4r_matrix_tuple(const VkCooperativeMatrixPropertiesKHR& p, VkComponentTypeKHR operand)
{
    return p.MSize == 16 && p.NSize == 16 && p.KSize == 16 && p.scope == VK_SCOPE_SUBGROUP_KHR &&
        p.AType == operand && p.BType == operand && p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
        p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && !p.saturatingAccumulation;
}
