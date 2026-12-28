#pragma once

#include <cstdlib>

// Platform-specific environment reads stay in the caller. SR and RR deliberately
// use separate settings, even when both are configured for the same feature call.
inline constexpr const char* d4r_render_preset_variable(bool rayReconstruction)
{
    return rayReconstruction ? "D4R_RR_PRESET" : "D4R_DLSS_PRESET";
}

// An absent/empty override leaves every game-selected quality preset unchanged.
// An explicit zero is an override too: it requests NGX's default preset.
struct D4rRenderPresetOverride
{
    bool enabled;
    unsigned int value;

    void apply(unsigned int (&presets)[6]) const
    {
        if (enabled)
            for (unsigned int& preset : presets)
                preset = value;
    }
};

inline D4rRenderPresetOverride d4r_parse_render_preset_override(const char* overrideValue)
{
    if (overrideValue == nullptr || *overrideValue == '\0')
        return {false, 0};
    return {true, static_cast<unsigned int>(std::strtoul(overrideValue, nullptr, 0))};
}

// OptiScaler's own preset override (its menu's "Render Presets Override" and "Apply Changes", or
// RenderPresetOverride=true in OptiScaler.ini) recreates the feature with the presets the player picked. The
// first creation with given creation flags carries the game's presets; a later one with the same flags that carries
// different presets was changed in OptiScaler, and those win over [DLSS] Model / [RayReconstruction] Model until they
// change back to the game's. Baselines are kept per flags because a game's own presets can differ between callers:
// SILENT HILL Townfall's first feature (flags 0xb) has none, its gameplay features (0x49) ask for F, which a single
// baseline took for the player's choice. A choice that was followed is followed for new flags too (OptiScaler applies
// its override to every creation while it is ticked). Super Sampling and Ray Reconstruction keep a follower each.
inline constexpr unsigned int kD4rPresetLatest = 0x00FFFFFF; // OptiScaler's "Latest": the DLL's choice

struct D4rPresetFollower
{
    struct Baseline { int flags; unsigned int presets[6]; };
    Baseline baselines[16] = {};
    unsigned int count = 0;
    bool haveFollowed = false;
    unsigned int followed[6] = {};

    static bool same(const unsigned int (&a)[6], const unsigned int (&b)[6])
    {
        for (int index = 0; index < 6; ++index)
            if (a[index] != b[index])
                return false;
        return true;
    }

    // true when `presets` were chosen in OptiScaler. `iniOverride`: OptiScaler.ini enables the override, so
    // even the first creation carries the player's choice. `flags`: the creation's DLSS.Feature.Create.Flags.
    bool follow(const unsigned int (&presets)[6], bool iniOverride, int flags = 0)
    {
        Baseline* baseline = nullptr;
        for (unsigned int index = 0; index < count; ++index)
            if (baselines[index].flags == flags)
                baseline = &baselines[index];
        bool chosen;
        if (baseline == nullptr)
        {
            // new flags: the game's own presets, unless they are the choice already followed
            chosen = iniOverride || (haveFollowed && same(presets, followed));
            if (!chosen && count < 16)
            {
                baselines[count].flags = flags;
                for (int index = 0; index < 6; ++index)
                    baselines[count].presets[index] = presets[index];
                ++count;
            }
        }
        else
            chosen = iniOverride || !same(presets, baseline->presets);
        haveFollowed = chosen;
        if (chosen)
            for (int index = 0; index < 6; ++index)
                followed[index] = presets[index];
        return chosen;
    }
};

// A slot the follower may honour: Super Sampling E, F (CNN), J, K (DLSS 4), L, M (DLSS 4.5); Ray Reconstruction
// D, E (DLSS 4), F (DLSS 4.5); or Default/Latest. Everything else reads as Default (0): flagged values such as
// Alan Wake 2's 0x80000005/0x80000006 (Streamline's "default", E and F with the high bit set), and presets DLSS 310
// no longer ships (A-D, G-I) or that do not exist.
inline unsigned int d4r_followable_preset(unsigned int preset, bool rayReconstruction)
{
    if (preset == kD4rPresetLatest)
        return preset;
    if (rayReconstruction)
        return preset >= 4 && preset <= 6 ? preset : 0;
    switch (preset)
    {
    case 5: case 6: case 10: case 11: case 12: case 13:
        return preset;
    default:
        return 0;
    }
}

inline void d4r_sanitize_presets(unsigned int (&presets)[6], bool rayReconstruction)
{
    for (unsigned int& preset : presets)
        preset = d4r_followable_preset(preset, rayReconstruction);
}

// Followed presets keep every quality mode that names a model; Default (0) and "Latest" take d4r's override.
inline void d4r_apply_followed_presets(unsigned int (&presets)[6], const D4rRenderPresetOverride& overrideValue)
{
    if (!overrideValue.enabled)
        return;
    for (unsigned int& preset : presets)
        if (preset == 0 || preset == kD4rPresetLatest)
            preset = overrideValue.value;
}

// The preset slot ([DLAA, Quality, Balanced, Performance, UltraPerformance, UltraQuality]) NGX uses for
// NVSDK_NGX_PerfQuality_Value `quality` (MaxPerf 0, Balanced 1, MaxQuality 2, UltraPerformance 3,
// UltraQuality 4, DLAA 5).
inline int d4r_preset_slot(int quality)
{
    static const int slots[6] = {3, 2, 1, 4, 5, 0};
    return quality >= 0 && quality < 6 ? slots[quality] : 1;
}

// NGX takes the slot from the sizes of the feature and not from its quality mode: a game that creates "Quality" at half the
// output width gets the Performance slot. Here: the mode whose documented render scale is the nearest, DLAA only without
// scaling. Ultra Quality and unknown modes get the DLAA slot at every size. The mode decides where a size is missing.
inline int d4r_preset_slot(int quality, unsigned int renderWidth, unsigned int outputWidth)
{
    if (quality < 0 || quality == 4 || quality > 5)
        return 0;
    if (renderWidth == 0 || outputWidth == 0)
        return d4r_preset_slot(quality);
    const double scale = double(renderWidth) / double(outputWidth);
    if (scale > 0.99)
        return 0;
    static const struct { double scale; int slot; } modes[] = {
        {1.0 / 3.0, 4}, {0.5, 3}, {0.58, 2}, {2.0 / 3.0, 1}, {0.77, 5}};
    int best = 0;
    for (int index = 1; index < 5; ++index)
        if (scale - modes[index - 1].scale > modes[index].scale - scale)
            best = index;
    return modes[best].slot;
}

// The Super Resolution model of a slot without a hint, as NVIDIA's SDK documents it for DLSS 4.5: M for Performance, L for
// Ultra Performance, K for the others.
inline unsigned int d4r_default_super_resolution_preset(int slot)
{
    return slot == 3 ? 13u : slot == 4 ? 12u : 11u;
}

// A Super Resolution hint that names no model: none, "Latest", or a value with the top bit set (Subliminal's 0x8000000B).
// DLSS 310.9.16 runs the slot's default for each, byte for byte (K at 1706x960 -> 1440p, M at 1280x720 -> 1440p). J is a
// model of its own there, and stays.
inline unsigned int d4r_resolve_super_resolution_preset(unsigned int preset, int slot)
{
    return preset == 0 || preset == kD4rPresetLatest || (preset & 0x80000000u) != 0
        ? d4r_default_super_resolution_preset(slot) : preset;
}
