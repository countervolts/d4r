// The camera matrices DLSS-G reprojects with, for callers that leave them empty. OptiScaler builds them only for a finite
// far plane, so a game whose FSR frame generation has infinite depth gets zeros; and its aspect ratio is 0 / 0 when the
// game's generationRect is empty (the whole swapchain, e.g. Ghost of Tsushima). It never passes on how the camera moved,
// only where it is: see reprojection(). No Windows types: tests/test_dlssg_camera.py.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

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

// A camera as Streamline's constants describe it: its place and its axes in the world (right and up on the screen, forward
// into it), and its projection
struct Camera {
    float pos[3], right[3], up[3], forward[3];
    float nearPlane, farPlane, fov, aspect;
    bool inverted;
};
inline double dot(const float* a, const float* b) { return double(a[0]) * b[0] + double(a[1]) * b[1] + double(a[2]) * b[2]; }

// False for callers without a camera (OptiScaler: the origin and made-up axes) and for axes that are none
inline bool usable(const Camera& c)
{
    const float* axes[3] = {c.right, c.up, c.forward};
    for (int i = 0; i < 3; ++i)
        for (int k = i; k < 3; ++k)
            if (!(std::fabs(dot(axes[i], axes[k]) - (i == k)) < 1e-2)) return false;
    return std::isfinite(dot(c.pos, c.pos)) && dot(c.pos, c.pos) > 0.0;
}

// Clip space of one camera to that of another, for row vectors and without the jitter, as Streamline's clipToPrevClip (this
// frame's camera to the one before) and prevClipToClip. Every coordinate is measured along the cameras' own axes, so
// neither the world's nor the view space's handedness matters. False: a projection that is none.
inline bool reprojection(const Camera& from, const Camera& to, float* matrix)
{
    struct Lens { double x, y, a, b; };   // clip = (x * right, y * up, a * distance + b, distance)
    auto lens = [](const Camera& c, Lens& l) {
        float clip[16], inverse[16];
        if (!projection(c.nearPlane, c.farPlane, c.fov, c.aspect, c.inverted, clip, inverse)) return false;
        l = {clip[0], clip[5], -double(clip[10]), clip[14]};
        return true;
    };
    Lens f, t;
    if (!lens(from, f) || !lens(to, t)) return false;
    const float move[3] = {from.pos[0] - to.pos[0], from.pos[1] - to.pos[1], from.pos[2] - to.pos[2]};
    const float *source[4] = {from.right, from.up, from.forward, move}, *target[3] = {to.right, to.up, to.forward};
    double view[4][4] = {};   // the view space of FROM to that of TO
    view[3][3] = 1.0;
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 3; ++k) view[i][k] = dot(source[i], target[k]);
    for (int i = 0; i < 4; ++i) {
        double v[4];   // clip axis I of FROM: x, y, depth and w (the distance) unprojected, then moved
        for (int k = 0; k < 4; ++k)
            v[k] = i == 0 ? view[0][k] / f.x : i == 1 ? view[1][k] / f.y : i == 2 ? view[3][k] / f.b
                                                                                  : view[2][k] - view[3][k] * f.a / f.b;
        const double clip[4] = {v[0] * t.x, v[1] * t.y, v[2] * t.a + v[3] * t.b, v[2]};
        for (int k = 0; k < 4; ++k) {
            matrix[4 * i + k] = float(clip[k]);
            if (!std::isfinite(matrix[4 * i + k])) return false;
        }
    }
    return true;
}

// How far a pixel moves, in texture coordinates, when only the camera did
inline void move(const float* clipToPrevClip, float u, float v, float depth, float* du, float* dv)
{
    const float clip[4] = {u * 2 - 1, 1 - v * 2, depth, 1};
    float to[4] = {};
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 4; ++k) to[k] += clip[i] * clipToPrevClip[4 * i + k];
    *du = to[0] / to[3] * 0.5f + 0.5f - u;
    *dv = 0.5f - to[1] / to[3] * 0.5f - v;
}

// The same way, clipToPrevClip, for cameras that are wrong as games may have them: mirrored, upside down, and always in the
// same place. NOW and BEFORE: this frame's camera and the one before.
inline constexpr int kDoubts = 3;
inline bool doubts(const Camera& now, const Camera& before, float (*matrices)[16])
{
    for (int i = 0; i < kDoubts; ++i) {
        Camera from = now, to = before;
        for (int k = 0; k < 3; ++k) {
            if (i == 0) from.right[k] = -from.right[k], to.right[k] = -to.right[k];
            if (i == 1) from.up[k] = -from.up[k], to.up[k] = -to.up[k];
            if (i == 2) to.pos[k] = from.pos[k];
        }
        if (!reprojection(from, to, matrices[i])) return false;
    }
    return true;
}

// What a picture's motion vectors say about a rebuilt motion, in pixels of theirs and as medians over a grid of places: the
// motion's length, and what is left of it without the camera's part, for the rebuilt motion (matrices[0]) and for the doubts
// (the others). pixel(column, row, &depth, &x, &y): depth and motion at a place, false where there is none (the sky, whose
// vectors games leave empty). points: how many had one.
inline constexpr int kColumns = 48, kRows = 27;
inline float place(int i, int count) { return (i + 0.5f) / count; }   // in texture coordinates
struct Motion {
    float seen = 0, left[1 + kDoubts] = {};
    unsigned points = 0;
};
template <typename Pixel> Motion compare(const float (*matrices)[16], float width, float height, Pixel pixel)
{
    std::vector<float> seen, left[1 + kDoubts];
    for (int row = 0; row < kRows; ++row)
        for (int column = 0; column < kColumns; ++column) {
            float depth = 0, x = 0, y = 0;
            if (!pixel(column, row, &depth, &x, &y) || !(std::fabs(x) < width && std::fabs(y) < height)) continue;
            seen.push_back(std::hypot(x, y));
            for (int i = 0; i <= kDoubts; ++i) {
                float du = 0, dv = 0;
                move(matrices[i], place(column, kColumns), place(row, kRows), depth, &du, &dv);
                const float rest = std::hypot(x - du * width, y - dv * height);
                left[i].push_back(std::isfinite(rest) ? rest : width);   // behind the camera
            }
        }
    Motion m;
    m.points = unsigned(seen.size());
    if (seen.empty()) return m;
    const auto median = [](std::vector<float>& values) {
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        return values[values.size() / 2];
    };
    m.seen = median(seen);
    for (int i = 0; i <= kDoubts; ++i) m.left[i] = median(left[i]);
    return m;
}

// Whether the rebuilt motion can be relied on: nothing of NVIDIA's reads the fields it is built from, so games may put
// anything there. Little motion says nothing. Of more, the camera has to account for nearly all (it leaves 0.01 to 0.08 of 4
// to 22 pixels in Cyberpunk 2077), and in pictures that rule every doubt out: an upside-down camera, say, explains a turn to
// the side or a walk ahead just as well. Something in between (a crowd, the inside of a car) changes nothing.
struct Trust {
    unsigned ruledOut = 0;   // a bit for each doubt
    unsigned answers = 0;    // pictures that said something
    unsigned against = 0;    // the last ones in a row for which the rebuilt motion was worse than none at all
    bool given() const { return ruledOut == (1u << kDoubts) - 1; }
    bool settled() const { return given() || against >= 8; }
    bool judge(const Motion& m)   // false: this picture says nothing
    {
        if (m.points < 100 || m.seen < 4.0f) return false;
        ++answers;
        if (m.left[0] < 0.05f * m.seen) {
            against = 0;
            for (int i = 0; i < kDoubts; ++i)
                if (m.left[1 + i] > 0.2f * m.seen) ruledOut |= 1u << i;
        } else if (m.left[0] > m.seen && ++against >= 3) {
            ruledOut = 0;
        }
        return true;
    }
};
} // namespace camfix
