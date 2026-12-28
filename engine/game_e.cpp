#include "game_e.h"
#include "game_internal.h"
#include "game_profile.h"

#include <algorithm>
#include <array>
#include <vector>

namespace d4r {

struct GameUpscalerE::Impl {
    EModel& model;
    EEngine engine;
    uint32_t width, height, outputWidth, outputHeight, motionWidth, motionHeight;
    game_detail::StageProfile profile;
    game_detail::CanonicalInputs fallback;
    bool started = false;
    // The engine keeps one descriptor set per distinct combination of input and output views (runtime_e.inc, at most
    // 16) and gives up on the feature beyond that. Games that rotate or keep reallocating these textures (Unreal's
    // transient textures: Townfall reached the limit after ~6800 frames) would then fall back to the CUDA backend for
    // the rest of the feature. As in game_rr.cpp: an input (colour, motion, depth, output, exposure) that shows more than
    // kRotating distinct views goes through the adapter's own plane from then on, and once kCombinations
    // combinations exist, all five do, which leaves one stable combination with an exposure and one without.
    // The engine tells the inputs' layouts apart as well, so they are part of a combination.
    static constexpr size_t kRotating = 4, kCombinations = 12;
    struct Combination {
        std::array<VkImageView, 5> views{};      // colour, motion, depth, output, exposure as bound; null: copied or absent
        std::array<VkImageLayout, 5> layouts{};  // of the bound inputs
        bool exposure = false;                   // the frame has one, bound or copied
        bool operator==(const Combination&) const = default;
    };
    std::array<std::vector<VkImageView>, 5> seenViews;
    std::array<bool, 5> needsCopy = {};
    std::vector<Combination> combinations;
    game_detail::Plane exposure;                 // the game's 1x1 exposure, once it is copied
    Impl(EModel& m, VkPhysicalDevice p, VkDevice d, uint32_t ow, uint32_t oh, uint32_t rw, uint32_t rh, bool hdr, bool lowRes,
         bool autoExposure)
        : model(m), engine(m, rw, rh, ow, oh, hdr, lowRes, autoExposure), width(rw), height(rh), outputWidth(ow), outputHeight(oh),
          motionWidth(lowRes ? rw : ow), motionHeight(lowRes ? rh : oh), profile(p, d), fallback(p, d, rw, rh, motionWidth, motionHeight) {}
};
GameUpscalerE::GameUpscalerE(EModel& model, VkPhysicalDevice physical, VkDevice device, uint32_t outputWidth, uint32_t outputHeight,
                             uint32_t renderWidth, uint32_t renderHeight, bool hdr, bool lowResMotion, bool autoExposure)
    : impl(std::make_unique<Impl>(model, physical, device, outputWidth, outputHeight, renderWidth, renderHeight, hdr, lowResMotion,
                                  autoExposure)) {}
GameUpscalerE::~GameUpscalerE() = default;

void GameUpscalerE::record(VkCommandBuffer cb, const GameFrameE& frame) {
    auto& g = *impl;
    g.profile.begin(cb, frame.profile, g.width, g.height, g.outputWidth, g.outputHeight,
                    {"prepare", "input_exposure", "network", "reconstruction", "output"});
    if (!gameColorFormat(frame.color.format) || !gameMotionFormat(frame.motion.format) ||
        !gameDepthFormat(frame.depth.format, frame.depth.aspect) || !gameOutputFormat(frame.output.format))
        throw std::runtime_error("unsupported game texture format");
    const GameImage* const tracked[5] = {&frame.color, &frame.motion, &frame.depth, &frame.output, &frame.exposure};
    for (size_t i = 0; i < 5; ++i) {
        const VkImageView view = tracked[i]->view;
        auto& seen = g.seenViews[i];
        if (view != VK_NULL_HANDLE && std::find(seen.begin(), seen.end(), view) == seen.end()) {
            seen.push_back(view);
            if (seen.size() > Impl::kRotating) g.needsCopy[i] = true;
        }
    }
    const bool hasExposure = frame.exposure.view != VK_NULL_HANDLE;
    bool directColor, directMotion, directDepth, directOutput, directExposure;
    auto decide = [&] {
        directColor = !g.needsCopy[0] && frame.color.view != VK_NULL_HANDLE && !frame.color.x && !frame.color.y;
        directMotion = !g.needsCopy[1] && frame.motion.view != VK_NULL_HANDLE && !frame.motion.x && !frame.motion.y;
        directDepth = !g.needsCopy[2] && frame.depth.view != VK_NULL_HANDLE && !frame.depth.x && !frame.depth.y;
        directOutput = !g.needsCopy[3] && game_detail::directOutput(frame.output, frame.color, frame.motion, frame.depth, false) &&
            !frame.output.x && !frame.output.y;
        // the adapter's planes stand for every copied input; the engine's own image (null here) for a copied output
        directExposure = hasExposure && (!g.needsCopy[4] || frame.exposure.image == VK_NULL_HANDLE);
        const bool direct[5] = {directColor, directMotion, directDepth, directOutput, directExposure};
        Impl::Combination c;
        c.exposure = hasExposure;
        for (size_t i = 0; i < 5; ++i)
            if (direct[i]) {
                c.views[i] = tracked[i]->view;
                if (i != 3) c.layouts[i] = tracked[i]->layout;
            }
        return c;
    };
    auto combination = decide();
    if (std::find(g.combinations.begin(), g.combinations.end(), combination) == g.combinations.end()) {
        if (g.combinations.size() >= Impl::kCombinations) {
            g.needsCopy = {true, true, true, true, true};
            combination = decide();
        }
        if (std::find(g.combinations.begin(), g.combinations.end(), combination) == g.combinations.end())
            g.combinations.push_back(combination);
    }
    if (!g.started) {
        if (!g.model.uploadRecorded()) g.model.recordUpload(cb);
        g.engine.recordInitialize(cb);
        g.started = true;
    }
    g.fallback.record(cb, frame.color, frame.motion, frame.depth, g.width, g.height, g.motionWidth, g.motionHeight,
                      directColor, directMotion, directDepth);
    if (hasExposure && !directExposure) {
        g.fallback.ensure(cb, g.exposure, VK_FORMAT_R32_SFLOAT, 1, 1);
        game_detail::barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        game_detail::copyInput(cb, frame.exposure, g.exposure.image, 1, 1);
        game_detail::barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
    EFrameSettings s;
    s.jitter[0] = frame.jitter[0]; s.jitter[1] = frame.jitter[1];
    s.motionScale[0] = frame.motionScale[0]; s.motionScale[1] = frame.motionScale[1];
    s.reset = frame.reset;
    s.preExposure = frame.preExposure; s.exposureScale = frame.exposureScale;
    FrameImages images{};
    images.color = directColor ? frame.color.view : g.fallback.color.view;
    images.motion = directMotion ? frame.motion.view : g.fallback.motion.view;
    images.depth = directDepth ? frame.depth.view : g.fallback.depth.view;
    images.colorLayout = directColor ? frame.color.layout : VK_IMAGE_LAYOUT_GENERAL;
    images.motionLayout = directMotion ? frame.motion.layout : VK_IMAGE_LAYOUT_GENERAL;
    images.depthLayout = directDepth ? frame.depth.layout : VK_IMAGE_LAYOUT_GENERAL;
    images.exposure = hasExposure && !directExposure ? g.exposure.view : frame.exposure.view;
    images.exposureLayout = hasExposure && !directExposure ? VK_IMAGE_LAYOUT_GENERAL : frame.exposure.layout;
    g.engine.setFrame(images, s, directOutput ? FrameOutput{frame.output.view, frame.output.format} : FrameOutput{});
    g.engine.recordFrame(cb, g.profile.pool(), g.profile.first());
    if (!directOutput) game_detail::copyOutput(cb, g.engine.outputImage(), frame.output, g.outputWidth, g.outputHeight);
    g.profile.end(cb);
}
} // namespace d4r
