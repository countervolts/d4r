// d4r_d3d12_submit.h: tells the native D3D12 engine whether, and when, the game executes a command list it recorded
// into (engine/d3d12/runtime_d3d12.h: every recording is reported once, submitted with a fence value or discarded).
// NGX hands the shim an open command list and never says what becomes of it, so ID3D12CommandQueue's
// ExecuteCommandLists and ID3D12GraphicsCommandList's Reset are hooked in their vtables (shared by every queue and
// list the game's device creates): after a batch that holds a tracked list the hook signals d4r's own fence on that
// queue, and a tracked list reset or destroyed before it was executed was discarded. Lists do not all share one
// vtable: compute lists have their own, and with D3D12 1.618 and AMD's driver every list gets a private one at its
// first Reset. A tracked list's own vtable is therefore hooked as well (watch_reset). SR can retire unfenced
// recordings by frame count. RR requires the hooks and keeps each recording until one of the three happens.
#pragma once
#include <d3d12.h>
#include <wrl/client.h>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace d4r_submit {
struct Pending {
    void* owner = nullptr;
    void (*submitted)(void* owner, ID3D12Fence* fence, uint64_t value, uint64_t timestampFrequency) = nullptr;
    void (*discarded)(void* owner) = nullptr;
};

namespace detail {
using Execute = void(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);
using Reset = HRESULT(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12CommandAllocator*, ID3D12PipelineState*);
// vtable slots: IUnknown (3), ID3D12Object (4), ID3D12DeviceChild (1), then ID3D12CommandQueue's
// UpdateTileMappings, CopyTileMappings, ExecuteCommandLists; ID3D12CommandList's GetType, then
// ID3D12GraphicsCommandList's Close, Reset
constexpr size_t ExecuteSlot = 10, ResetSlot = 10;
struct State {
    std::mutex mutex;
    std::unordered_map<ID3D12CommandList*, std::vector<Pending>> pending;
    uint64_t value = 0;
    std::atomic<Execute> execute{nullptr};   // the original methods, set before a slot leads to a hook
    std::atomic<Reset> reset{nullptr};
    std::atomic<bool> installed{false};
    // d4r_d3d12_split.h: executes a batch holding a split list itself (true), and sees every Reset
    std::atomic<bool (*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*, Execute)> splitExecute{nullptr};
    std::atomic<void (*)(ID3D12GraphicsCommandList*)> splitReset{nullptr};
};
inline State& state() { static State s; return s; }

// Puts `hook` into a vtable that other threads may be calling through. `original`, if given, receives the slot's method
// first: the hook can run before this returns.
template <typename Method>
inline bool patch(void** vtable, size_t slot, Method hook, std::atomic<Method>* original = nullptr) {
    DWORD protection = 0;
    if (!VirtualProtect(&vtable[slot], sizeof(void*), PAGE_EXECUTE_READWRITE, &protection)) return false;
    if (original) original->store(reinterpret_cast<Method>(vtable[slot]), std::memory_order_release);
    __atomic_store_n(&vtable[slot], reinterpret_cast<void*>(hook), __ATOMIC_RELEASE);
    VirtualProtect(&vtable[slot], sizeof(void*), protection, &protection);
    FlushInstructionCache(GetCurrentProcess(), &vtable[slot], sizeof(void*));
    return true;
}

inline void** vtable_of(IUnknown* object) { return *reinterpret_cast<void***>(object); }

// A signal on one queue says nothing about another queue's progress. Store each fence on its queue so
// queue destruction and address reuse cannot alias timelines. Called under State::mutex.
inline Microsoft::WRL::ComPtr<ID3D12Fence> queue_fence(ID3D12CommandQueue* queue) {
    static constexpr GUID key = {0x151dab40, 0x37b8, 0x47fb, {0xb0,0x33,0x57,0xa0,0x75,0x38,0x8e,0x46}};
    Microsoft::WRL::ComPtr<ID3D12Fence> fence;
    UINT bytes = sizeof(ID3D12Fence*);
    if (SUCCEEDED(queue->GetPrivateData(key, &bytes, fence.GetAddressOf()))) return fence;
    Microsoft::WRL::ComPtr<ID3D12Device> device;
    if (FAILED(queue->GetDevice(IID_PPV_ARGS(&device))) ||
        FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) return {};
    // If caching fails, this batch can still use the new fence. Callbacks retain their own references.
    queue->SetPrivateDataInterface(key, fence.Get());
    return fence;
}

inline void STDMETHODCALLTYPE execute(ID3D12CommandQueue* queue, UINT count, ID3D12CommandList* const* lists) {
    State& s = state();
    const Execute original = s.execute.load(std::memory_order_acquire);
    const auto split = s.splitExecute.load();
    if (split == nullptr || !split(queue, count, lists, original))
        original(queue, count, lists);
    std::vector<Pending> done;
    Microsoft::WRL::ComPtr<ID3D12Fence> fence;
    uint64_t value = 0, frequency = 0;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        if (s.pending.empty()) return;
        for (UINT i = 0; i < count; ++i) {
            auto it = s.pending.find(lists[i]);
            if (it == s.pending.end()) continue;
            done.insert(done.end(), it->second.begin(), it->second.end());
            s.pending.erase(it);
        }
        if (done.empty()) return;
        queue->GetTimestampFrequency(&frequency);
        value = ++s.value;
        // after the batch on the same queue: reached once every list of it has executed
        fence = queue_fence(queue);
        if (!fence || FAILED(queue->Signal(fence.Get(), value))) value = 0;
    }
    for (const Pending& p : done) p.submitted(p.owner, value ? fence.Get() : nullptr, value, frequency);
}

// Reports the recordings of a list that will never execute.
inline void drop(ID3D12CommandList* list) {
    State& s = state();
    std::vector<Pending> dropped;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        auto it = s.pending.find(list);
        if (it != s.pending.end()) { dropped = std::move(it->second); s.pending.erase(it); }
    }
    for (const Pending& p : dropped) p.discarded(p.owner);
}

// Private data of every tracked list. D3D12 releases it with the list, which is the only sign that a game destroyed a
// list it neither executed nor reset. It holds no reference to the list.
class Sentinel final : public IUnknown {
public:
    explicit Sentinel(ID3D12CommandList* list) : list_(list) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID id, void** out) override {
        if (!out) return E_POINTER;
        *out = id == __uuidof(IUnknown) ? static_cast<IUnknown*>(this) : nullptr;
        if (!*out) return E_NOINTERFACE;
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++references_; }
    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG left = --references_;
        if (left == 0) {
            if (attached) drop(list_);
            delete this;
        }
        return left;
    }
    bool attached = false;
private:
    ~Sentinel() = default;
    ID3D12CommandList* list_;
    std::atomic<ULONG> references_{1};
};
inline void watch(ID3D12GraphicsCommandList* list) {
    static constexpr GUID key = {0x4d3b8f1e, 0x9c52, 0x4a07, {0x8e,0x6d,0x21,0xf4,0x5b,0x90,0xc7,0x3a}};
    UINT bytes = 0;
    if (SUCCEEDED(list->GetPrivateData(key, &bytes, nullptr)) && bytes) return;
    auto* sentinel = new Sentinel(list);
    sentinel->attached = SUCCEEDED(list->SetPrivateDataInterface(key, sentinel));
    sentinel->Release();   // the list keeps the other reference
}

inline HRESULT STDMETHODCALLTYPE reset(ID3D12GraphicsCommandList* list, ID3D12CommandAllocator* allocator,
                                       ID3D12PipelineState* pipeline) {
    State& s = state();
    drop(list);
    if (const auto split = s.splitReset.load()) split(list);
    return s.reset.load(std::memory_order_acquire)(list, allocator, pipeline);
}

// Reset is hooked in the vtable of the probe list; a list with another vtable gets the hook in its own. Every list of
// D3D12's runtime leads to the same Reset, so one original serves all; a table that leads elsewhere is left alone.
inline void watch_reset(ID3D12GraphicsCommandList* list) {
    State& s = state();
    void** const vtable = vtable_of(list);
    const Reset original = s.reset.load(std::memory_order_acquire);
    if (original == nullptr || vtable[ResetSlot] != reinterpret_cast<void*>(original)) return;
    MEMORY_BASIC_INFORMATION memory{};
    if (VirtualQuery(vtable, &memory, sizeof(memory)) && memory.Protect == PAGE_READWRITE)
        vtable[ResetSlot] = reinterpret_cast<void*>(&detail::reset);   // a private table on the heap
    else
        patch(vtable, ResetSlot, &detail::reset);
}
} // namespace detail

// Hooks the vtables of the queues and lists `device` creates (once per process). False: recordings cannot be
// tracked (see the header comment).
inline bool install(ID3D12Device* device, const char** failure = nullptr) {
    using namespace detail;
    State& s = state();
    static std::mutex installMutex;
    std::lock_guard<std::mutex> lock(installMutex);
    if (s.installed.load()) return true;
    ID3D12CommandQueue* queue = nullptr;
    ID3D12CommandAllocator* allocator = nullptr;
    ID3D12GraphicsCommandList* list = nullptr;
    D3D12_COMMAND_QUEUE_DESC desc{D3D12_COMMAND_LIST_TYPE_DIRECT};
    bool ok = SUCCEEDED(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue))) &&
              queue_fence(queue) &&
              SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))) &&
              SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, nullptr, IID_PPV_ARGS(&list)));
    if (!ok && failure) *failure = "the probe queue or list could not be created";
    if (ok) {
        // An original that is known was hooked by an earlier attempt, whose other patch failed. That slot stays as it is:
        // another program's hook may lie over ours by now, and as our original it would call us for ever.
        ok = (s.execute.load() || patch(vtable_of(queue), ExecuteSlot, &detail::execute, &s.execute)) &&
             (s.reset.load() || patch(vtable_of(list), ResetSlot, &detail::reset, &s.reset));
        if (!ok && failure) *failure = "the vtables could not be patched";
    }
    if (list) { list->Close(); list->Release(); }
    if (allocator) allocator->Release();
    if (queue) queue->Release();
    s.installed = ok;
    return ok;
}
inline bool installed() { return detail::state().installed.load(); }

// The recording just made into `list`: reported through `p` when the list is executed, reset or destroyed.
inline void track(ID3D12GraphicsCommandList* list, const Pending& p) {
    detail::watch(list);
    detail::watch_reset(list);
    detail::State& s = detail::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.pending[list].push_back(p);
}
// Takes back an owner's unreported recordings (a feature being released); returns how many there were.
inline size_t forget(void* owner) {
    detail::State& s = detail::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    size_t count = 0;
    for (auto it = s.pending.begin(); it != s.pending.end();) {
        auto& v = it->second;
        for (auto p = v.begin(); p != v.end();) {
            if (p->owner == owner) { p = v.erase(p); ++count; } else ++p;
        }
        it = v.empty() ? s.pending.erase(it) : std::next(it);
    }
    return count;
}
// Whether `owner` has a recording no hook has reported yet.
inline bool pending(void* owner) {
    detail::State& s = detail::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    for (auto& entry : s.pending)
        for (auto& p : entry.second)
            if (p.owner == owner) return true;
    return false;
}
} // namespace d4r_submit
