// D4R Ray Reconstruction Benchmark Scene (Preset F / D / E):
// Purpose-built path-traced test scene for simultaneous spatial upscaling + ray-traced denoising.
// Scene: nighttime wet-asphalt neon courtyard with:
//   - Organic wet mirror puddles + rough damp asphalt (spatially varying roughness 0.035..0.58)
//   - Thin sub-pixel overhead cables, metallic louver fence, and high-frequency inverse/direct facade tiles (upscaling)
//   - HDR neon sign strips (10..22 RGB) reflected in puddles and brushed chrome pillars (specular hit distance + HDR)
//   - Deep shadowed concrete alcove under overhang (0.004..0.04 clean luma -> underflow/blotch immunity)
//   - Moving brushed-chrome drone with exact per-object motion vectors (disocclusion, moving shadows & reflections)
//   - Stochastic 1-spp soft-shadow penumbras + heavy-tailed glossy fireflies + 2x2 supersampled clean Ground Truth
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

namespace d4r_rr_scene
{

struct V3 { float x, y, z; };
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline V3 mul(V3 a, V3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V3 normalize(V3 a)
{
    const float l = std::sqrt(std::max(dot(a, a), 1e-12f));
    return a * (1.0f / l);
}
inline float saturate(float v) { return std::min(1.0f, std::max(0.0f, v)); }
inline V3 reflect_dir(V3 d, V3 n) { return d - n * (2.0f * dot(d, n)); }

inline uint16_t to_half(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int exponent = static_cast<int>((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mantissa = bits & 0x7fffffu;
    if (((bits >> 23) & 0xff) == 0xff)
        return static_cast<uint16_t>(sign | 0x7c00u | (mantissa ? 0x200u : 0u));
    if (exponent >= 31)
        return static_cast<uint16_t>(sign | 0x7bffu);
    if (exponent <= 0)
    {
        if (exponent < -10) return static_cast<uint16_t>(sign);
        mantissa |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exponent);
        uint32_t half = mantissa >> shift;
        if ((mantissa >> (shift - 1)) & 1u) ++half;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
    if (mantissa & 0x1000u) ++half;
    return static_cast<uint16_t>(half);
}

inline float from_half(uint16_t half)
{
    const uint32_t sign = (half & 0x8000u) << 16;
    uint32_t exponent = (half >> 10) & 0x1fu;
    uint32_t mantissa = half & 0x3ffu;
    uint32_t bits;
    if (exponent == 0)
    {
        if (mantissa == 0) bits = sign;
        else
        {
            exponent = 127 - 15 + 1;
            while ((mantissa & 0x400u) == 0) { mantissa <<= 1; --exponent; }
            bits = sign | (exponent << 23) | ((mantissa & 0x3ffu) << 13);
        }
    }
    else if (exponent == 31) bits = sign | 0x7f800000u | (mantissa << 13);
    else bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

inline uint32_t pack_unorm8(V3 v)
{
    auto q = [](float f) { return static_cast<uint32_t>(std::lround(saturate(f) * 255.0f)); };
    return q(v.x) | (q(v.y) << 8) | (q(v.z) << 16) | (255u << 24);
}

inline uint32_t hash32(uint32_t x)
{
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline float uniform(uint32_t pixel, uint32_t frame, uint32_t stream)
{
    return (hash32(pixel * 0x9e3779b9u ^ hash32(frame * 17u + stream + 0x243f6a88u)) >> 8) * (1.0f / 16777216.0f);
}

struct M4 { float m[4][4]; };

inline M4 view_matrix(V3 eye, V3 target)
{
    const V3 forward = normalize(target - eye);
    const V3 right = normalize(cross({0, 1, 0}, forward));
    const V3 up = cross(forward, right);
    M4 v = {};
    v.m[0][0] = right.x; v.m[0][1] = up.x; v.m[0][2] = forward.x;
    v.m[1][0] = right.y; v.m[1][1] = up.y; v.m[1][2] = forward.y;
    v.m[2][0] = right.z; v.m[2][1] = up.z; v.m[2][2] = forward.z;
    v.m[3][0] = -dot(eye, right); v.m[3][1] = -dot(eye, up); v.m[3][2] = -dot(eye, forward); v.m[3][3] = 1.0f;
    return v;
}

inline M4 projection_matrix(float fovY, float aspect, float zNear, float zFar)
{
    const float ys = 1.0f / std::tan(fovY * 0.5f);
    M4 p = {};
    p.m[0][0] = ys / aspect;
    p.m[1][1] = ys;
    p.m[2][2] = zFar / (zFar - zNear);
    p.m[2][3] = 1.0f;
    p.m[3][2] = -zNear * zFar / (zFar - zNear);
    return p;
}

inline void transform(const M4& m, V3 v, float out[4])
{
    for (int c = 0; c < 4; ++c)
        out[c] = v.x * m.m[0][c] + v.y * m.m[1][c] + v.z * m.m[2][c] + m.m[3][c];
}

struct Camera { V3 eye, target; };

enum RegionMask : uint8_t
{
    kRegNone   = 0,
    kRegRefl   = 1 << 0, // wet asphalt mirror puddles & brushed chrome pillars
    kRegDetail = 1 << 1, // thin sub-pixel cables, metal louvers, high-freq facade panels (upscaling)
    kRegDark   = 1 << 2, // deep shadowed concrete alcove (0.004..0.04 -> underflow/blotch immunity)
    kRegHdr    = 1 << 3, // HDR neon signs (10..22 RGB) & bright specular reflections
    kRegMoving = 1 << 4, // moving brushed-chrome drone + newly disoccluded trail
};

struct MovingDrone
{
    V3 bmin, bmax, center;
};

inline MovingDrone drone_at(uint32_t frameIndex)
{
    const float t = static_cast<float>(frameIndex % 28u);
    const float cx = -2.2f + 0.17f * t;
    const float cy = 0.05f + 0.22f * std::sin(t * 0.42f);
    const float cz = 4.6f;
    const V3 half = {0.46f, 0.30f, 0.34f};
    return {{cx - half.x, cy - half.y, cz - half.z}, {cx + half.x, cy + half.y, cz + half.z}, {cx, cy, cz}};
}

inline const V3 kKeyLight = normalize({0.38f, 0.88f, -0.28f});
inline const V3 kFillLight = normalize({-0.65f, 0.55f, -0.52f});
inline constexpr float kStreetY = -1.1f;
inline constexpr float kBackWallZ = 15.0f;

struct Hit
{
    float t = 1e30f;
    V3 pos{}, normal{}, base{}, emissive{};
    float roughness = 0.8f, metal = 0.0f;
    bool valid = false, puddle = false, moving = false;
    uint8_t region = kRegNone;
};

inline bool hit_aabb(V3 o, V3 d, V3 bmin, V3 bmax, float& tOut, V3& nOut)
{
    float tmin = 1e-3f, tmax = 1e30f;
    int axis = -1;
    float sgn = 0.0f;
    const float oo[3] = {o.x, o.y, o.z}, dd[3] = {d.x, d.y, d.z};
    const float mn[3] = {bmin.x, bmin.y, bmin.z}, mx[3] = {bmax.x, bmax.y, bmax.z};
    for (int a = 0; a < 3; ++a)
    {
        if (std::fabs(dd[a]) < 1e-7f)
        {
            if (oo[a] < mn[a] || oo[a] > mx[a]) return false;
            continue;
        }
        const float inv = 1.0f / dd[a];
        float t0 = (mn[a] - oo[a]) * inv, t1 = (mx[a] - oo[a]) * inv, s = -1.0f;
        if (t0 > t1) { std::swap(t0, t1); s = 1.0f; }
        if (t0 > tmin) { tmin = t0; axis = a; sgn = s; }
        if (t1 < tmax) tmax = t1;
        if (tmin > tmax) return false;
    }
    if (axis < 0) return false;
    tOut = tmin;
    nOut = {axis == 0 ? sgn : 0.0f, axis == 1 ? sgn : 0.0f, axis == 2 ? sgn : 0.0f};
    return true;
}

inline bool hit_cylinder_y(V3 o, V3 d, float cx, float cz, float r, float y0, float y1, float& tOut, V3& nOut)
{
    const float ox = o.x - cx, oz = o.z - cz;
    const float a = d.x * d.x + d.z * d.z;
    if (a < 1e-8f) return false;
    const float b = ox * d.x + oz * d.z;
    const float c = ox * ox + oz * oz - r * r;
    const float h = b * b - a * c;
    if (h < 0.0f) return false;
    const float t = (-b - std::sqrt(h)) / a;
    if (t <= 1e-3f) return false;
    const float y = o.y + d.y * t;
    if (y < y0 || y > y1) return false;
    tOut = t;
    nOut = normalize({o.x + d.x * t - cx, 0.0f, o.z + d.z * t - cz});
    return true;
}

inline V3 night_sky(V3 dir)
{
    const float up = saturate(dir.y * 0.6f + 0.4f);
    // Twilight cyberpunk haze: deep indigo zenith with warm city glow near horizon
    const V3 horizon = {0.22f, 0.16f, 0.28f};
    const V3 zenith  = {0.04f, 0.07f, 0.16f};
    return horizon * (1.0f - up) + zenith * up;
}

inline Hit trace(V3 o, V3 d, uint32_t frameIndex)
{
    Hit hit;
    float t;
    V3 n;

    // 1. Moving brushed-chrome foreground drone with emissive LED strip
    const MovingDrone drone = drone_at(frameIndex);
    if (hit_aabb(o, d, drone.bmin, drone.bmax, t, n) && t < hit.t)
    {
        hit.t = t; hit.pos = o + d * t; hit.normal = n;
        const float ly = hit.pos.y - drone.center.y;
        const bool led = std::fabs(ly) < 0.045f;
        hit.base = {0.86f, 0.88f, 0.92f};
        hit.emissive = led ? V3{1.5f, 12.0f, 14.0f} : V3{0.0f, 0.0f, 0.0f};
        hit.roughness = led ? 0.25f : 0.11f;
        hit.metal = led ? 0.0f : 0.95f;
        hit.valid = true; hit.puddle = false; hit.moving = true;
        hit.region = static_cast<uint8_t>(kRegMoving | kRegRefl | (led ? kRegHdr : 0));
    }

    // 2. Two brushed-chrome architectural street pillars (glossy curved reflections)
    struct Pillar { float cx, cz, r, rough; V3 col; };
    static const Pillar kPillars[2] = {
        { 2.55f, 6.8f, 0.48f, 0.09f, {0.92f, 0.86f, 0.78f}},
        {-1.85f, 8.2f, 0.42f, 0.18f, {0.72f, 0.82f, 0.95f}},
    };
    for (const Pillar& pil : kPillars)
    {
        if (hit_cylinder_y(o, d, pil.cx, pil.cz, pil.r, kStreetY, 3.8f, t, n) && t < hit.t)
        {
            hit.t = t; hit.pos = o + d * t; hit.normal = n;
            hit.base = pil.col; hit.emissive = {};
            hit.roughness = pil.rough; hit.metal = 1.0f;
            hit.valid = true; hit.puddle = false; hit.moving = false;
            hit.region = kRegRefl;
        }
    }

    // 3. Sub-pixel thin metallic louver fence (z = 6.2) + overhead power cables (z = 5.4, 7.6)
    if (std::fabs(d.z) > 1e-5f)
    {
        const float tz = (6.2f - o.z) / d.z;
        if (tz > 1e-3f && tz < hit.t)
        {
            const V3 p = o + d * tz;
            if (p.x > -2.8f && p.x < 3.8f && p.y > kStreetY && p.y < 0.95f)
            {
                const float fx = p.x - std::floor(p.x / 0.22f) * 0.22f;
                const float fy = p.y - std::floor(p.y / 0.28f) * 0.28f;
                if (fx < 0.028f || fy < 0.024f)
                {
                    hit.t = tz; hit.pos = p; hit.normal = {0.0f, 0.0f, d.z > 0.0f ? -1.0f : 1.0f};
                    hit.base = {0.80f, 0.84f, 0.88f}; hit.emissive = {};
                    hit.roughness = 0.16f; hit.metal = 1.0f;
                    hit.valid = true; hit.puddle = false; hit.moving = false;
                    hit.region = kRegDetail;
                }
            }
        }
        // Overhead thin power cables (sub-pixel silhouette against bright/neon backdrop)
        for (float cz : {5.4f, 7.6f})
        {
            const float tc = (cz - o.z) / d.z;
            if (tc > 1e-3f && tc < hit.t)
            {
                const V3 p = o + d * tc;
                const float sag1 = 1.85f - 0.022f * p.x * p.x;
                const float sag2 = 2.25f - 0.018f * (p.x - 0.5f) * (p.x - 0.5f);
                if (p.x > -5.0f && p.x < 5.5f && (std::fabs(p.y - sag1) < 0.018f || std::fabs(p.y - sag2) < 0.018f))
                {
                    hit.t = tc; hit.pos = p; hit.normal = {0.0f, -1.0f, 0.0f};
                    hit.base = {0.06f, 0.06f, 0.07f}; hit.emissive = {};
                    hit.roughness = 0.45f; hit.metal = 0.2f;
                    hit.valid = true; hit.puddle = false; hit.moving = false;
                    hit.region = kRegDetail;
                }
            }
        }
    }

    // 4. Concrete alley overhang on left -> creates deep shadowed dark alcove (0.004..0.04)
    if (hit_aabb(o, d, {-6.5f, 1.05f, 2.5f}, {-1.65f, 1.45f, 14.9f}, t, n) && t < hit.t)
    {
        hit.t = t; hit.pos = o + d * t; hit.normal = n;
        hit.base = {0.14f, 0.15f, 0.17f}; hit.emissive = {};
        hit.roughness = 0.82f; hit.metal = 0.0f;
        hit.valid = true; hit.puddle = false; hit.moving = false;
        hit.region = kRegDark;
    }

    // 5. Left concrete side wall (inside the dark alcove, with fine dark bricks + dim amber strip)
    if (d.x < -1e-4f)
    {
        t = (-4.8f - o.x) / d.x;
        if (t > 1e-3f && t < hit.t)
        {
            const V3 p = o + d * t;
            if (p.y >= kStreetY && p.z > 0.0f && p.z <= kBackWallZ)
            {
                hit.t = t; hit.pos = p; hit.normal = {1.0f, 0.0f, 0.0f};
                const bool seam = (std::fmod(std::fabs(p.y * 5.0f), 1.0f) < 0.08f) || (std::fmod(std::fabs(p.z * 2.5f), 1.0f) < 0.06f);
                hit.base = seam ? V3{0.03f, 0.035f, 0.04f} : V3{0.11f, 0.12f, 0.14f};
                hit.emissive = {};
                hit.roughness = 0.85f; hit.metal = 0.0f;
                hit.valid = true; hit.puddle = false; hit.moving = false;
                hit.region = kRegDark;
            }
        }
    }

    // 6. Wet rain-rippled asphalt street with organic mirror puddles + damp rough patches
    if (d.y < -1e-4f)
    {
        t = (kStreetY - o.y) / d.y;
        if (t > 1e-3f && t < hit.t)
        {
            const V3 q = o + d * t;
            if (q.z > 0.2f && q.z < 35.0f)
            {
                hit.t = t; hit.pos = q; hit.emissive = {}; hit.valid = true; hit.moving = false;
                // Organic puddle mask from smooth multi-octave trig field
                const float puddleField = std::sin(q.x * 0.72f + 0.3f * q.z) * std::cos(q.z * 0.55f - 0.25f * q.x)
                                        + 0.45f * std::sin(q.x * 1.4f - q.z * 1.1f);
                const bool isPuddle = (puddleField > 0.05f) && q.x > -3.5f && q.x < 4.8f && q.z > 1.2f && q.z < 13.5f;
                const bool inDarkAlcove = q.x < -1.75f && q.z > 3.0f && !isPuddle;
                const float grain = 0.5f + 0.5f * std::sin(q.x * 9.0f) * std::cos(q.z * 9.0f);
                if (isPuddle)
                {
                    hit.normal = normalize({0.028f * std::sin(6.3f * q.x + 1.9f * q.z) + 0.015f * std::sin(14.1f * q.z),
                                            1.0f,
                                            0.028f * std::cos(5.7f * q.z - 1.1f * q.x) + 0.015f * std::cos(15.3f * q.x)});
                    hit.base = {0.18f, 0.19f, 0.21f};
                    hit.roughness = 0.038f;
                    hit.metal = 0.0f;
                    hit.puddle = true;
                    hit.region = kRegRefl;
                }
                else
                {
                    hit.normal = {0.0f, 1.0f, 0.0f};
                    const bool roadStripe = std::fabs(q.x - 0.2f) < 0.08f && std::fmod(std::fabs(q.z), 1.6f) < 0.9f;
                    hit.base = roadStripe ? V3{0.78f, 0.64f, 0.22f}
                                          : (inDarkAlcove ? V3{0.05f, 0.055f, 0.06f} : V3{0.14f + 0.06f * grain, 0.145f + 0.06f * grain, 0.16f + 0.06f * grain});
                    hit.roughness = 0.42f + 0.18f * grain;
                    hit.metal = 0.0f;
                    hit.puddle = false;
                    hit.region = inDarkAlcove ? kRegDark : kRegNone;
                }
            }
        }
    }

    // 7. Rear architectural facade (z = kBackWallZ): high-freq inverse/direct louvers, dark zone, HDR neon signs
    if (d.z > 1e-4f)
    {
        t = (kBackWallZ - o.z) / d.z;
        if (t > 1e-3f && t < hit.t)
        {
            const V3 p = o + d * t;
            hit.t = t; hit.pos = p; hit.normal = {0.0f, 0.0f, -1.0f};
            hit.emissive = {}; hit.metal = 0.0f; hit.valid = true; hit.puddle = false; hit.moving = false;
            hit.base = {0.24f, 0.25f, 0.28f}; hit.roughness = 0.72f; hit.region = kRegNone;

            // High-frequency bright panel with thin dark grid (inverse detail for upscaling!)
            if (p.x > 0.35f && p.x < 5.6f && p.y > -0.7f && p.y < 3.2f)
            {
                const float sx = p.x - std::floor(p.x / 0.19f) * 0.19f;
                const float sy = p.y - std::floor(p.y / 0.15f) * 0.15f;
                const bool line = (sx < 0.036f) || (sy < 0.036f);
                hit.base = line ? V3{0.06f, 0.07f, 0.08f} : V3{0.84f, 0.82f, 0.78f};
                hit.roughness = line ? 0.32f : 0.65f;
                hit.region = kRegDetail;
            }
            // Dark recessed concrete bay on the left
            else if (p.x < -1.65f && p.y < 1.25f)
            {
                const float sy = p.y - std::floor(p.y / 0.22f) * 0.22f;
                hit.base = (sy < 0.04f) ? V3{0.02f, 0.02f, 0.025f} : V3{0.07f, 0.075f, 0.09f};
                hit.roughness = 0.88f;
                hit.region = kRegDark;
            }
            // HDR Neon Signboards (intensities 12..22 RGB -> strong puddle reflections + HDR retention test)
            const bool cyanBar   = (p.x > -1.3f && p.x < 3.4f && std::fabs(p.y - 2.65f) < 0.11f);
            const bool pinkCol   = (std::fabs(p.x - 1.35f) < 0.10f && p.y > 0.15f && p.y < 2.40f);
            const bool amberSign = (p.x > -4.0f && p.x < -2.1f && std::fabs(p.y - 0.30f) < 0.07f);
            const bool whiteGlint = (std::fabs(p.x - 3.6f) < 0.07f && std::fabs(p.y - 1.55f) < 0.07f);
            if (cyanBar)         { hit.emissive = {1.5f, 14.0f, 20.0f}; hit.region = kRegHdr; }
            else if (pinkCol)    { hit.emissive = {18.0f, 1.8f, 11.0f}; hit.region = kRegHdr; }
            else if (amberSign)  { hit.emissive = {12.0f, 6.2f, 1.2f};  hit.region = kRegHdr; }
            else if (whiteGlint) { hit.emissive = {22.0f, 22.0f, 22.0f}; hit.region = kRegHdr; }
        }
    }
    return hit;
}

inline bool shadowed_dir(V3 pos, V3 normal, V3 ldir, uint32_t frameIndex)
{
    const V3 o = pos + normal * 2.5e-3f;
    float t; V3 n;
    const MovingDrone drone = drone_at(frameIndex);
    if (hit_aabb(o, ldir, drone.bmin, drone.bmax, t, n)) return true;
    if (hit_aabb(o, ldir, {-6.5f, 1.05f, 2.5f}, {-1.65f, 1.45f, 14.9f}, t, n)) return true;
    if (hit_cylinder_y(o, ldir, 2.55f, 6.8f, 0.48f, kStreetY, 3.8f, t, n)) return true;
    if (hit_cylinder_y(o, ldir, -1.85f, 8.2f, 0.42f, kStreetY, 3.8f, t, n)) return true;
    if (std::fabs(ldir.z) > 1e-5f)
    {
        const float tz = (6.2f - o.z) / ldir.z;
        if (tz > 1e-3f)
        {
            const V3 p = o + ldir * tz;
            if (p.x > -2.8f && p.x < 3.8f && p.y > kStreetY && p.y < 0.95f)
            {
                const float fx = p.x - std::floor(p.x / 0.22f) * 0.22f;
                const float fy = p.y - std::floor(p.y / 0.28f) * 0.28f;
                if (fx < 0.028f || fy < 0.024f) return true;
            }
        }
    }
    return false;
}

inline V3 approximate_brdf(V3 f0, float alpha, float nov)
{
    nov = std::fabs(nov);
    const float fres = std::pow(1.0f - saturate(nov), 5.0f);
    const float specScale = (1.0f - 0.55f * saturate(alpha));
    return {
        saturate((f0.x + (1.0f - f0.x) * fres) * specScale),
        saturate((f0.y + (1.0f - f0.y) * fres) * specScale),
        saturate((f0.z + (1.0f - f0.z) * fres) * specScale),
    };
}

struct Frame
{
    std::vector<uint16_t> color;            // RGBA16F noisy combined input
    std::vector<V3> colorClean;             // noise-free RGB ground truth
    std::vector<float> linearDepth;         // R32F linear view-space z
    std::vector<float> hardwareDepth;       // R32F NDC hardware depth
    std::vector<uint16_t> motionPixels;     // RG16F (prev - cur) in render pixels (camera + moving drone!)
    std::vector<uint16_t> normalsRoughness; // RGBA16F world normal + packed linear roughness in w
    std::vector<uint32_t> diffuseAlbedo;    // RGBA8 UNORM linear diffuse albedo
    std::vector<uint32_t> specularAlbedo;   // RGBA8 UNORM linear specular albedo
    std::vector<uint16_t> specularHitDist;  // R16F traced specular reflection hit distance
    std::vector<uint8_t> regionMask;        // RegionMask bits for 6-region GT breakdown
};

inline void render(Frame& frame, uint32_t width, uint32_t height, const Camera& camera, const Camera& previous,
                   const M4& projection, uint32_t frameIndex, float jitterX = 0.0f, float jitterY = 0.0f,
                   bool cleanSupersample = false, bool resetMotion = false)
{
    const size_t count = static_cast<size_t>(width) * height;
    frame.color.assign(count * 4, 0);
    frame.colorClean.assign(count, V3{});
    frame.linearDepth.assign(count, 5000.0f);
    frame.hardwareDepth.assign(count, 1.0f);
    frame.motionPixels.assign(count * 2, 0);
    frame.normalsRoughness.assign(count * 4, 0);
    frame.diffuseAlbedo.assign(count, 0);
    frame.specularAlbedo.assign(count, 0);
    frame.specularHitDist.assign(count, to_half(100.0f));
    frame.regionMask.assign(count, kRegNone);

    const M4 view = view_matrix(camera.eye, camera.target);
    const M4 prevView = view_matrix(previous.eye, previous.target);
    const V3 forward = normalize(camera.target - camera.eye);
    const V3 right = normalize(cross({0, 1, 0}, forward));
    const V3 up = cross(forward, right);
    const float tanX = 1.0f / projection.m[0][0], tanY = 1.0f / projection.m[1][1];
    const MovingDrone curDrone = drone_at(frameIndex);
    const MovingDrone prevDrone = (frameIndex > 0 && !resetMotion) ? drone_at(frameIndex - 1) : curDrone;
    const V3 droneDelta = prevDrone.center - curDrone.center;
    const V3 lRight = normalize(cross({0, 1, 0}, kKeyLight));
    const V3 lUp = cross(kKeyLight, lRight);

    auto shade_bounce = [&](V3 pos, V3 rdir) -> std::pair<V3, float> {
        const Hit b = trace(pos, rdir, frameIndex);
        if (!b.valid || b.puddle) return {night_sky(rdir), 100.0f};
        const float bVis = shadowed_dir(b.pos, b.normal, kKeyLight, frameIndex) ? 0.0f : 1.0f;
        const float bNdl = std::max(dot(b.normal, kKeyLight), 0.0f);
        const float bDark = (b.region & kRegDark) ? 0.16f : 1.0f;
        const V3 bLight = V3{1.0f, 0.94f, 0.86f} * (2.2f * bNdl * bVis) + night_sky(b.normal) * (0.65f * bDark);
        const V3 col = b.emissive + mul(b.base * (1.0f - b.metal), bLight) +
                       night_sky(reflect_dir(rdir, b.normal)) * (0.06f + 0.85f * b.metal);
        return {col, std::min(b.t, 100.0f)};
    };

    auto eval_clean = [&](float u, float v, uint8_t* regOut) -> V3 {
        const float ndcX = u * 2.0f - 1.0f, ndcY = 1.0f - v * 2.0f;
        const V3 dir = normalize(forward + right * (ndcX * tanX) + up * (ndcY * tanY));
        const Hit h = trace(camera.eye, dir, frameIndex);
        if (!h.valid) return night_sky(dir);
        if (regOut) *regOut |= h.region;
        // 4-tap area-light soft shadow penumbra for clean GT
        static const float ox[4] = {-0.05f, 0.05f, -0.05f, 0.05f};
        static const float oy[4] = {-0.05f, -0.05f, 0.05f, 0.05f};
        float vis = 0.0f;
        for (int k = 0; k < 4; ++k)
            vis += shadowed_dir(h.pos, h.normal, normalize(kKeyLight + lRight * ox[k] + lUp * oy[k]), frameIndex) ? 0.0f : 0.25f;
        const V3 diff = h.base * (1.0f - h.metal);
        const V3 f0 = V3{0.04f, 0.04f, 0.04f} * (1.0f - h.metal) + h.base * h.metal;
        const float nov = std::max(dot(h.normal, normalize(camera.eye - h.pos)), 1e-3f);
        const V3 spec = h.puddle ? V3{0.94f, 0.95f, 0.97f} : approximate_brdf(f0, h.roughness * h.roughness, nov);
        const float ndl = std::max(dot(h.normal, kKeyLight), 0.0f);
        const float ndlFill = std::max(dot(h.normal, kFillLight), 0.0f);
        const V3 refl = reflect_dir(dir, h.normal);
        const float rdl = std::max(dot(refl, kKeyLight), 0.0f);
        const float gExp = 2.0f / (h.roughness * h.roughness * h.roughness * h.roughness + 0.02f);
        const float darkScale = (h.region & kRegDark) ? 0.14f : 1.0f;
        V3 dDiff = V3{1.0f, 0.94f, 0.84f} * (2.4f * ndl * vis) + V3{0.30f, 0.55f, 0.90f} * (0.45f * ndlFill * darkScale);
        V3 dSpec = V3{1.0f, 0.94f, 0.84f} * std::min(9.0f, 3.2f * std::pow(rdl, gExp) * vis * (ndl > 0.0f));
        V3 iDiff = night_sky(h.normal) * ((0.65f + 0.10f * std::sin(1.6f * h.pos.x) * std::cos(1.3f * h.pos.z)) * darkScale);
        V3 iSpec = night_sky(refl) * ((0.85f + 0.2f * (1.0f - h.roughness)) * darkScale);
        if (h.puddle || h.metal > 0.5f || h.roughness < 0.22f)
        {
            if (h.puddle) { dDiff = dDiff * 0.04f; iDiff = iDiff * 0.04f; }
            auto [bCol, bDist] = shade_bounce(h.pos + h.normal * 2.5e-3f, refl);
            (void)bDist;
            iSpec = bCol;
        }
        return h.emissive + mul(dDiff + iDiff, diff) + mul(dSpec + iSpec, spec);
    };

    const unsigned threadCount = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
    std::atomic<uint32_t> nextRow{0};
    auto worker = [&]() {
        for (uint32_t py = nextRow++; py < height; py = nextRow++)
        for (uint32_t px = 0; px < width; ++px)
        {
            const size_t i = static_cast<size_t>(py) * width + px;
            const float u = (px + 0.5f + jitterX) / width, v = (py + 0.5f + jitterY) / height;
            const float ndcX = u * 2.0f - 1.0f, ndcY = 1.0f - v * 2.0f;
            const V3 dir = normalize(forward + right * (ndcX * tanX) + up * (ndcY * tanY));
            const Hit h = trace(camera.eye, dir, frameIndex);
            frame.color[i * 4 + 3] = to_half(1.0f);
            frame.normalsRoughness[i * 4 + 2] = to_half(-1.0f);
            frame.normalsRoughness[i * 4 + 3] = to_half(1.0f);
            frame.regionMask[i] = h.region;

            if (cleanSupersample)
            {
                V3 acc{};
                uint8_t reg = h.region;
                for (int sy = 0; sy < 2; ++sy)
                    for (int sx = 0; sx < 2; ++sx)
                        acc = acc + eval_clean((px + 0.25f + 0.5f * sx) / width, (py + 0.25f + 0.5f * sy) / height, &reg);
                frame.colorClean[i] = acc * 0.25f;
                frame.regionMask[i] = reg;
                if (h.valid)
                {
                    frame.normalsRoughness[i * 4 + 3] = to_half(h.roughness);
                    // Tag newly disoccluded background pixels immediately behind the moving drone
                    if (!h.moving && frameIndex > 0 && !resetMotion)
                    {
                        float tPrev; V3 nPrev;
                        if (hit_aabb(camera.eye, dir, prevDrone.bmin, prevDrone.bmax, tPrev, nPrev) && tPrev < h.t)
                            frame.regionMask[i] = static_cast<uint8_t>(frame.regionMask[i] | kRegMoving);
                    }
                }
                continue;
            }

            if (!h.valid)
            {
                const V3 sky = night_sky(dir);
                frame.colorClean[i] = sky;
                frame.color[i * 4 + 0] = to_half(sky.x);
                frame.color[i * 4 + 1] = to_half(sky.y);
                frame.color[i * 4 + 2] = to_half(sky.z);
                continue;
            }

            float clip[4], proj[4];
            transform(view, h.pos, clip);
            frame.linearDepth[i] = clip[2];
            transform(projection, {clip[0], clip[1], clip[2]}, proj);
            frame.hardwareDepth[i] = proj[2] / proj[3];

            const V3 prevPos = h.moving ? (h.pos + droneDelta) : h.pos;
            float pView[4], pClip[4];
            transform(prevView, prevPos, pView);
            transform(projection, {pView[0], pView[1], pView[2]}, pClip);
            const float prevU = (pClip[0] / pClip[3]) * 0.5f + 0.5f;
            const float prevV = 0.5f - (pClip[1] / pClip[3]) * 0.5f;
            frame.motionPixels[i * 2 + 0] = to_half((prevU - u) * width);
            frame.motionPixels[i * 2 + 1] = to_half((prevV - v) * height);

            const V3 diff = h.base * (1.0f - h.metal);
            const V3 f0 = V3{0.04f, 0.04f, 0.04f} * (1.0f - h.metal) + h.base * h.metal;
            const float nov = std::max(dot(h.normal, normalize(camera.eye - h.pos)), 1e-3f);
            const V3 spec = h.puddle ? V3{0.94f, 0.95f, 0.97f} : approximate_brdf(f0, h.roughness * h.roughness, nov);
            frame.diffuseAlbedo[i] = pack_unorm8(diff);
            frame.specularAlbedo[i] = pack_unorm8(spec);
            frame.normalsRoughness[i * 4 + 0] = to_half(h.normal.x);
            frame.normalsRoughness[i * 4 + 1] = to_half(h.normal.y);
            frame.normalsRoughness[i * 4 + 2] = to_half(h.normal.z);
            frame.normalsRoughness[i * 4 + 3] = to_half(h.roughness);

            const uint32_t pid = static_cast<uint32_t>(i);
            const float jxL = (uniform(pid, frameIndex, 10) - 0.5f) * 0.11f;
            const float jyL = (uniform(pid, frameIndex, 11) - 0.5f) * 0.11f;
            const float visNoisy = shadowed_dir(h.pos, h.normal, normalize(kKeyLight + lRight * jxL + lUp * jyL), frameIndex) ? 0.0f : 1.0f;
            const float ndl = std::max(dot(h.normal, kKeyLight), 0.0f);
            const float ndlFill = std::max(dot(h.normal, kFillLight), 0.0f);
            const V3 refl = reflect_dir(dir, h.normal);
            const float rdl = std::max(dot(refl, kKeyLight), 0.0f);
            const float gExp = 2.0f / (h.roughness * h.roughness * h.roughness * h.roughness + 0.02f);
            const float darkScale = (h.region & kRegDark) ? 0.14f : 1.0f;

            V3 dDiff = V3{1.0f, 0.94f, 0.84f} * (2.4f * ndl * visNoisy) + V3{0.30f, 0.55f, 0.90f} * (0.45f * ndlFill * darkScale);
            V3 dSpec = V3{1.0f, 0.94f, 0.84f} * std::min(9.0f, 3.2f * std::pow(rdl, gExp) * visNoisy * (ndl > 0.0f));
            V3 iDiff = night_sky(h.normal) * ((0.65f + 0.10f * std::sin(1.6f * h.pos.x) * std::cos(1.3f * h.pos.z)) * darkScale);
            V3 iSpec = night_sky(refl) * ((0.85f + 0.2f * (1.0f - h.roughness)) * darkScale);
            float specDist = 100.0f;
            if (h.puddle || h.metal > 0.5f || h.roughness < 0.22f)
            {
                if (h.puddle) { dDiff = dDiff * 0.04f; iDiff = iDiff * 0.04f; }
                auto [bCol, bDist] = shade_bounce(h.pos + h.normal * 2.5e-3f, refl);
                iSpec = bCol; specDist = bDist;
            }
            else
            {
                const Hit b = trace(h.pos + h.normal * 2.5e-3f, refl, frameIndex);
                specDist = b.valid ? std::min(b.t, 100.0f) : 100.0f;
            }
            frame.specularHitDist[i] = to_half(specDist);

            // 1-SPP path-tracing throughput weights + rare glossy fireflies (unbiased mean = 1.0)
            float w0 = -std::log(std::max(1e-6f, 1.0f - uniform(pid, frameIndex, 0)));
            float w1 = -std::log(std::max(1e-6f, 1.0f - uniform(pid, frameIndex, 1)));
            float w2 = -std::log(std::max(1e-6f, 1.0f - uniform(pid, frameIndex, 2)));
            float w3 = -std::log(std::max(1e-6f, 1.0f - uniform(pid, frameIndex, 3)));
            if (h.puddle) w3 = 1.0f + 0.35f * (w3 - 1.0f);
            else if (h.roughness > 0.18f)
            {
                const float ff = uniform(pid, frameIndex, 25);
                w3 = ff < 0.02f ? (w3 * 5.5f) : (w3 * 0.908f);
            }
            const V3 noisy = h.emissive + mul(dDiff * w0 + iDiff * w2, diff) + mul(dSpec * w1 + iSpec * w3, spec);
            frame.color[i * 4 + 0] = to_half(noisy.x);
            frame.color[i * 4 + 1] = to_half(noisy.y);
            frame.color[i * 4 + 2] = to_half(noisy.z);
        }
    };
    std::vector<std::thread> threads;
    for (unsigned t = 1; t < threadCount; ++t) threads.emplace_back(worker);
    worker();
    for (std::thread& th : threads) th.join();
}

} // namespace d4r_rr_scene
