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
bool accuracy;
std::string net;
unsigned env_uint(std::string name, unsigned fallback) { return name == "D4R_PREFER_ACCURACY" ? accuracy : fallback; }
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
