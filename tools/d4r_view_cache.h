#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

// The views of the game's textures one feature keeps. Games replace their textures all the time (Unreal's pool and its
// transient allocator), so a view leaves once the game has not passed it for a while, or earlier to make room. Only a
// view that no command list holds may leave (View::idle), and drop() must let go of everything that names it first.
// View: bytes, lastFrame, idle(). Everything here runs on the thread that records the feature's frames.
template<class View, class Deleter = std::default_delete<View>>
class D4rViewCache
{
public:
    using Pointer = std::unique_ptr<View, Deleter>;
    static constexpr uint64_t kBytes = 512ull * 1024 * 1024;
    static constexpr size_t kViews = 64;
    // Exposure has no copy path, so a game that cycles its render targets must not cost it a view: tiny images sit
    // outside the budget, which then only limits the textures that can fall back to copies.
    static constexpr uint64_t kTinyBytes = 64 * 1024;
    static constexpr size_t kTinyViews = 1024;
    static constexpr uint32_t kIdleFrames = 120;

    template<class Match> View* find(Match&& match)
    {
        for (Pointer& view : views_)
            if (match(*view)) return view.get();
        return nullptr;
    }
    // Views the game has not passed for kIdleFrames.
    template<class Drop> size_t trim(uint32_t frame, Drop&& drop)
    {
        size_t dropped = 0;
        for (size_t i = 0; i < views_.size();)
            if (frame - views_[i]->lastFrame > kIdleFrames && views_[i]->idle()) { take(i, drop); ++dropped; }
            else ++i;
        return dropped;
    }
    // Whether a view of this size fits; with `evict`, after dropping the longest unused ones.
    template<class Drop> bool reserve(uint64_t bytes, uint32_t frame, bool evict, Drop&& drop)
    {
        const bool tiny = bytes <= kTinyBytes;
        if (!tiny && bytes > kBytes) return false;
        while (tiny ? tiny_ >= kTinyViews : views_.size() - tiny_ >= kViews || bytes > kBytes - bytes_)
        {
            size_t oldest = views_.size();
            for (size_t i = 0; evict && i < views_.size(); ++i)
                if ((views_[i]->bytes <= kTinyBytes) == tiny && views_[i]->lastFrame != frame && views_[i]->idle() &&
                    (oldest == views_.size() || frame - views_[i]->lastFrame > frame - views_[oldest]->lastFrame))
                    oldest = i;
            if (oldest == views_.size()) return false;
            take(oldest, drop);
        }
        return true;
    }
    View* add(Pointer view)
    {
        views_.push_back(std::move(view));
        View& added = *views_.back();
        if (added.bytes <= kTinyBytes) ++tiny_;
        else bytes_ += added.bytes;
        return &added;
    }
    size_t size() const { return views_.size(); }
    uint64_t bytes() const { return bytes_; }

private:
    template<class Drop> void take(size_t index, Drop&& drop)
    {
        Pointer view = std::move(views_[index]);
        views_.erase(views_.begin() + static_cast<std::ptrdiff_t>(index));
        if (view->bytes <= kTinyBytes) --tiny_;
        else bytes_ -= view->bytes;
        drop(std::move(view));
    }
    std::vector<Pointer> views_;
    uint64_t bytes_ = 0;
    size_t tiny_ = 0;
};
