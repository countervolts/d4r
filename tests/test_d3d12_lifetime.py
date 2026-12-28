"""The D3D12 shim's bookkeeping, compiled from its own source against host stand-ins."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class D3D12LifetimeTests(unittest.TestCase):
    def run_host(self, code):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'shim.cpp'
            source.write_text(code)
            exe = Path(tmp) / 'shim.exe'
            subprocess.run(['c++', '-std=c++17', source, '-o', exe], check=True)
            subprocess.run([exe], cwd=tmp, check=True)

    def test_rr_pending_release_and_completion(self):
        src = (ROOT / 'tools/d4r_nvngx_shim_native_d3d12.cpp').read_text()
        callbacks = src[src.index('static void engine_dx_submitted('):src.index('// A game texture smaller')]
        release = src[src.index('void release_engine_dx('):src.index('// D4R_PROFILE stage names')]
        self.run_host(r'''
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>
struct ID3D12Fence { uint64_t done = 0; };
struct EngineDxFeature {
    std::mutex mutex;
    bool denoiser = true, pending = true;
    std::chrono::steady_clock::time_point released;
    struct Timing { ID3D12Fence* fence; uint64_t value, frequency; bool busy; } timings[1]{};
    int pendingTiming = 0;
    void submitted(ID3D12Fence* f, uint64_t) { assert(f); }
    void discarded() {}
    bool idle() { return !timings[0].fence || timings[0].fence->done >= timings[0].value; }
};
struct Feature { std::unique_ptr<EngineDxFeature> engineDx = std::make_unique<EngineDxFeature>(); };
struct {
    std::mutex retiredMutex;
    bool hooks = true;
    std::vector<std::unique_ptr<EngineDxFeature>> retired;
} g_engineDx;
namespace d4r_split { bool uses(void*) { return false; } }
namespace d4r_submit { int forget(void*) { assert(false); return 1; } }
void logf(const char*) {}
''' + callbacks + release + r'''
int main() {
    Feature a, b, failed;
    auto& retired = g_engineDx.retired;
    release_engine_dx(a);
    release_engine_dx(b);
    assert(retired.size() == 2);
    engine_dx_discarded(retired[1].get());
    reap_engine_dx();
    assert(retired.size() == 1);
    ID3D12Fence fence;
    engine_dx_submitted(retired[0].get(), &fence, 7, 1000);
    retired[0]->released -= std::chrono::seconds(60);
    reap_engine_dx();
    assert(retired.size() == 1);
    fence.done = 7;
    reap_engine_dx();
    assert(retired.empty());
    release_engine_dx(failed);
    engine_dx_submitted(retired[0].get(), nullptr, 0, 0);
    reap_engine_dx();
    assert(retired.size() == 1 && retired[0]->pending);
}
''')

    def test_rr_recording_cut_short_lives_until_its_list_has_run(self):
        src = (ROOT / 'tools/d4r_nvngx_shim_internal.h').read_text()
        methods = src[src.index('bool pending = false; // a recording awaits submitted/discarded'):]
        methods = methods[:methods.index('// D4R_PROFILE: GPU timestamps')]
        self.run_host(r'''
#include <cassert>
#include <cstdint>
#include <memory>
struct ID3D12Fence { uint64_t done = 0; uint64_t GetCompletedValue() { return done; } };
namespace d4r::dx { template<class T> using ComPtr = T*; }
struct Engine {   // knows of no recording: a report throws in the real one
    void submitted(ID3D12Fence*, uint64_t) { assert(false); }
    void discarded() { assert(false); }
    bool idle() const { return true; }
};
struct EngineDxFeature {
    std::unique_ptr<Engine> upscaler, denoiser = std::make_unique<Engine>(), upscalerM, upscalerRdna3;
    float committedJitter[2]{}, pendingJitter[2]{};
''' + methods + r'''
};
int main() {
    EngineDxFeature executed, dropped;
    executed.cutShort = dropped.cutShort = true;
    ID3D12Fence fence;
    executed.submitted(&fence, 7);
    assert(!executed.idle());
    fence.done = 7;
    assert(executed.idle());
    dropped.discarded();
    assert(dropped.idle());
}
''')

    def test_rr_skips_a_bad_frame_and_gives_up_only_after_many(self):
        src = (ROOT / 'tools/d4r_nvngx_shim_native_d3d12.cpp').read_text()
        rule = src[src.index('static bool engine_dx_rr_skip('):src.index('static bool engine_evaluate_d3d12_rr(')]
        self.run_host(r'''
#include <cassert>
#include <cstdint>
struct Feature {
    struct { unsigned Id = 1; } handle;
    bool engineHistoryLost = false, engineFrameSkipped = false;
    uint32_t engineFrames = 1, engineSkips = 0, engineSkipRuns = 0, engineFailures = 0, engineRetryAt = 0;
};
int lines;
template<class... A> void logf(const char*, A...) { ++lines; }
''' + rule + r'''
int main() {
    Feature one;                                   // a frame without its guides
    assert(!engine_dx_rr_skip(one, 5, "guides", false));
    assert(one.engineHistoryLost && one.engineFrameSkipped && one.engineRetryAt == 0 && lines == 1);
    Feature young;                                 // nothing on the screen yet: the game is told
    young.engineFrames = 0;
    assert(!engine_dx_rr_skip(young, 1, "guides", false) && !young.engineFrameSkipped);

    Feature never;                                 // no memory, for ever: few attempts, one line, then the end
    lines = 0;
    unsigned attempts = 0;
    uint32_t frame = 1;
    for (bool gone = false; !gone; ++frame) {
        const bool pause = frame < never.engineRetryAt;
        attempts += !pause;
        gone = pause ? engine_dx_rr_skip(never, frame, nullptr, false) : engine_dx_rr_skip(never, frame, "memory", true);
        assert(frame < 1000 && !(gone && pause));
    }
    assert(attempts == 9 && frame == 242 && lines == 1);

    Feature often;                                 // an engine lost again and again, with good frames in between
    lines = 0;
    unsigned lost = 1;
    for (frame = 1; !engine_dx_rr_skip(often, frame, "memory", true); frame += 31, ++lost)
        often.engineSkips = 0;
    assert(lost == 64 && lines == 8);
}
''')

    def test_rr_refuses_for_good_only_what_a_frame_cannot_change(self):
        src = (ROOT / 'tools/d4r_nvngx_shim_native_d3d12.cpp').read_text()
        rr = src[src.index('static bool engine_evaluate_d3d12_rr('):src.index('static bool engine_evaluate_d3d12(')]
        frame = rr[rr.index('if (model->preset() == 6 && d4r_rr_needs_post_3_2('):]
        self.assertEqual(frame.count('refuse('), 2)      # no submission hooks, a removed device
        self.assertIn('GetDeviceRemovedReason() != S_OK ? refuse(e.what()) : skip(e.what(), true)', frame)
        # a new engine waits for the pause, and the old one's memory is freed before that
        self.assertLess(frame.index('reap_engine_dx();'), frame.index('if (frame < feature.engineRetryAt)'))
        self.assertLess(frame.index('if (frame < feature.engineRetryAt)'), frame.index('std::make_unique<EngineDxFeature>'))

    def test_ml_fast_network_respects_accuracy(self):
        src = (ROOT / 'tools/d4r_nvngx_shim_native_d3d12.cpp').read_text()
        policy = src[src.index('static bool engine_m_hip_allowed()'):].split('#endif', 1)[0]
        package = src[src.index('static bool engine_m_d3dhip_package('):src.index('// The split hooks patch')]
        self.run_host(r'''
#include <cassert>
#include <string>
namespace d4r::dx { struct MModel { bool lanes64; bool isPresetL() const { return false; } bool has64Lanes() const { return lanes64; } }; }
int GetFileAttributesA(const char*) { return 0; }
constexpr int INVALID_FILE_ATTRIBUTES = -1;
bool accuracy, rdna4;
unsigned hip = 2;
std::string net;
bool rdna4_installed() { return rdna4; }
unsigned env_uint(std::string name, unsigned fallback) { return name == "D4R_PREFER_ACCURACY" ? accuracy : name == "D4R_D3DHIP_M" ? hip : fallback; }
std::string env_string(std::string name) { assert(name == "D4R_DX_NET"); return net; }
''' + policy + package + r'''
int main() {
    assert(engine_m_d3dhip_package(".", {}));
    assert(!engine_m_d3dhip_package(".", {true}));     // the sets for a 64-lane wave (RDNA 4) instead
    accuracy = true;
    assert(!engine_m_d3dhip_package(".", {}));
    accuracy = false;
    net = "dxil";
    assert(!engine_m_d3dhip_package(".", {}));
    net = "";
    rdna4 = true;           // auto: the HIP layers on RDNA 3 only
    assert(!engine_m_d3dhip_package(".", {}));
    hip = 1;
    assert(engine_m_d3dhip_package(".", {}));
    rdna4 = false;
    hip = 0;
    assert(!engine_m_d3dhip_package(".", {}));
}
''')

    def test_rr_hip_queue_starts_over_with_a_new_frame(self):
        # A discarded frame, or one whose split was missed, leaves its stages queued.
        src = (ROOT / 'engine/d3d12/hip_net_rr.cpp').read_text()
        rule = next(line for line in src.splitlines() if 'n.queued.clear()' in line and line.lstrip().startswith('if'))
        self.run_host(r"""
#include <cassert>
#include <vector>
struct Queued { unsigned index, frame; };
int main() {
    struct { std::vector<Queued> queued; } n;
    for (unsigned frame = 1; frame <= 2; ++frame)
        for (unsigned index = 0; index < 14; ++index) {
""" + rule + r"""
            n.queued.push_back({index, frame});
        }
    assert(n.queued.size() == 14 && n.queued.front().frame == 2);
}
""")


if __name__ == '__main__':
    unittest.main()
