// The camera matrices DLSS-G reprojects with, for callers that leave them empty. OptiScaler builds them only for a finite
// far plane, so a game whose FSR frame generation has infinite depth gets zeros; and its aspect ratio is 0 / 0 when the
// game's generationRect is empty (the whole swapchain, e.g. Ghost of Tsushima). No Windows types: tests/test_dlssg_camera.py.
#pragma once
#include <algorithm>
#include <cmath>

namespace camfix {
inline bool usable(const float* matrix)   // finite, and not all zeros
{
    bool any = false;
    for (int i = 0; i < 16; ++i) {
        if (!std::isfinite(matrix[i])) return false;
        any |= matrix[i] != 0.0f;
    }
    return any;
}

// Right-handed perspective for row vectors, as OptiScaler's XMMatrixPerspectiveFovRH, and its inverse. inverted: near maps
// to 1 and far to 0. An infinite (or not given) far plane takes the limit. False: near, fov or aspect name no camera.
inline bool projection(float nearPlane, float farPlane, float fov, float aspect, bool inverted, float* viewToClip,
                       float* clipToView)
{
    const bool infinite = !std::isfinite(farPlane) || farPlane <= 0.0f;
    if (!infinite && nearPlane > farPlane) std::swap(nearPlane, farPlane);
    if (!std::isfinite(nearPlane) || nearPlane <= 0.0f || !(fov > 1e-5f && fov < 3.14159f) || !std::isfinite(aspect) ||
        aspect <= 1e-5f || nearPlane == farPlane) return false;
    const double n = nearPlane, f = farPlane, y = 1.0 / std::tan(double(fov) * 0.5), x = y / aspect;
    const double z = infinite ? (inverted ? 0.0 : -1.0) : inverted ? n / (f - n) : f / (n - f);
    const double w = infinite ? (inverted ? n : -n) : inverted ? n * f / (f - n) : n * f / (n - f);
    std::fill(viewToClip, viewToClip + 16, 0.0f);
    std::fill(clipToView, clipToView + 16, 0.0f);
    viewToClip[0] = float(x);
    viewToClip[5] = float(y);
    viewToClip[10] = float(z);
    viewToClip[11] = -1.0f;
    viewToClip[14] = float(w);
    clipToView[0] = float(1.0 / x);
    clipToView[5] = float(1.0 / y);
    clipToView[11] = float(1.0 / w);
    clipToView[14] = -1.0f;
    clipToView[15] = float(z / w);
    return true;
}
} // namespace camfix
