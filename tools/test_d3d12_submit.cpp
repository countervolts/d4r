// Exercise the actual game submission hooks, including delayed execution,
// discarded lists, multiple lists in a batch and per-submission timestamp rate.
#include "d4r_d3d12_submit.h"
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>

using Microsoft::WRL::ComPtr;
static void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
struct Owner {
    unsigned submitted = 0, discarded = 0;
    ComPtr<ID3D12Fence> fence;
    uint64_t value = 0, frequency = 0;
};
static d4r_submit::Pending pending(Owner& owner) {
    return {&owner, [](void* raw, ID3D12Fence* fence, uint64_t value, uint64_t frequency) {
        auto& o = *static_cast<Owner*>(raw); ++o.submitted;
        o.fence = fence; o.value = value; o.frequency = frequency;
    }, [](void* raw) { ++static_cast<Owner*>(raw)->discarded; }};
}
static void wait(Owner& owner) {
    check(owner.fence && owner.value && owner.frequency, "submission fence/timestamp frequency missing");
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    check(event != nullptr, "event");
    check(SUCCEEDED(owner.fence->SetEventOnCompletion(owner.value, event)), "fence wait");
    const auto result = WaitForSingleObject(event, 10000); CloseHandle(event);
    check(result == WAIT_OBJECT_0, "GPU timeout");
}
static int run(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type) {
    const char* name = type == D3D12_COMMAND_LIST_TYPE_DIRECT ? "direct" : "compute";
    try {
        ComPtr<ID3D12CommandQueue> queue;
        D3D12_COMMAND_QUEUE_DESC desc{type};
        check(SUCCEEDED(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue))), "queue");
        ComPtr<ID3D12CommandAllocator> alloc[2];
        ComPtr<ID3D12GraphicsCommandList> lists[2];
        for (int i = 0; i < 2; ++i) {
            check(SUCCEEDED(device->CreateCommandAllocator(type, IID_PPV_ARGS(&alloc[i]))), "allocator");
            check(SUCCEEDED(device->CreateCommandList(0, type, alloc[i].Get(), nullptr,
                                                    IID_PPV_ARGS(&lists[i]))), "list");
        }
        check(d4r_submit::install(device), "install submission hooks");
        for (int i = 0; i < 2; ++i)  // D3D12 1.618 with AMD's driver: a list gets its private vtable here
            check(SUCCEEDED(lists[i]->Close()) && SUCCEEDED(lists[i]->Reset(alloc[i].Get(), nullptr)), "first reset");
        Owner a, b;
        d4r_submit::track(lists[0].Get(), pending(a));
        check(a.submitted == 0 && d4r_submit::pending(&a), "unsubmitted list completed early");
        check(SUCCEEDED(lists[0]->Close()), "close");
        ID3D12CommandList* batch[] = {lists[0].Get(), lists[1].Get()};
        queue->ExecuteCommandLists(1, batch); wait(a);
        check(a.submitted == 1 && !d4r_submit::pending(&a), "submission callback");
        check(SUCCEEDED(alloc[0]->Reset()) && SUCCEEDED(lists[0]->Reset(alloc[0].Get(), nullptr)), "reset executed list");
        d4r_submit::track(lists[0].Get(), pending(a));
        check(SUCCEEDED(lists[0]->Close()) && SUCCEEDED(lists[0]->Reset(alloc[0].Get(), nullptr)), "discard list");
        check(a.discarded == 1 && a.submitted == 1 && !d4r_submit::pending(&a), "discard callback");
        d4r_submit::track(lists[0].Get(), pending(a));
        d4r_submit::track(lists[1].Get(), pending(b));
        check(SUCCEEDED(lists[0]->Close()) && SUCCEEDED(lists[1]->Close()), "close batch");
        queue->ExecuteCommandLists(2, batch); wait(a); wait(b);
        check(a.submitted == 2 && b.submitted == 1 && a.fence.Get() == b.fence.Get() &&
              a.value == b.value && a.frequency == b.frequency, "batch callbacks");
        uint64_t expected = 0; queue->GetTimestampFrequency(&expected);
        check(a.frequency == expected, "timestamp frequency was not from the submitting queue");
        // A later submission on another queue may finish first. Its fence must never retire queue one's work.
        ComPtr<ID3D12CommandQueue> other;
        check(SUCCEEDED(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&other))), "second queue");
        check(SUCCEEDED(alloc[1]->Reset()) && SUCCEEDED(lists[1]->Reset(alloc[1].Get(), nullptr)), "reset second list");
        d4r_submit::track(lists[1].Get(), pending(b));
        check(SUCCEEDED(lists[1]->Close()), "close second list");
        other->ExecuteCommandLists(1, batch + 1);
        wait(b);
        check(b.submitted == 2 && b.fence.Get() != a.fence.Get(), "queues shared a completion fence");
        check(SUCCEEDED(alloc[0]->Reset()) && SUCCEEDED(lists[0]->Reset(alloc[0].Get(), nullptr)), "reset batch");
        d4r_submit::track(lists[0].Get(), pending(a));
        check(d4r_submit::forget(&a) == 1 && !d4r_submit::pending(&a), "forget pending owner");
        // Lists destroyed without execution or reset report a discard; executed ones report nothing more.
        ComPtr<ID3D12CommandAllocator> temporaryAlloc;
        check(SUCCEEDED(device->CreateCommandAllocator(type, IID_PPV_ARGS(&temporaryAlloc))), "allocator");
        for (const bool run : {false, true}) {
            Owner c;
            ComPtr<ID3D12GraphicsCommandList> temporary;
            check(SUCCEEDED(device->CreateCommandList(0, type, temporaryAlloc.Get(), nullptr,
                                                      IID_PPV_ARGS(&temporary))), "temporary list");
            d4r_submit::track(temporary.Get(), pending(c));
            d4r_submit::track(temporary.Get(), pending(c));
            check(SUCCEEDED(temporary->Close()) && c.discarded == 0, "close temporary list");
            if (run) {
                ID3D12CommandList* one[] = {temporary.Get()};
                queue->ExecuteCommandLists(1, one); wait(c);
            }
            temporary.Reset();
            check(c.discarded == (run ? 0u : 2u) && c.submitted == (run ? 2u : 0u) && !d4r_submit::pending(&c),
                  "destroyed list");
        }
        lists[0]->Close();
        check(SUCCEEDED(device->GetDeviceRemovedReason()), "device removed");
        std::printf("%s lists: delayed submission, discard, batched lists, timestamp frequency and owner retirement passed\n", name);
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s lists: %s\n", name, e.what()); return 1; }
}

int main(int argc, char** argv) {
    // --warp: Microsoft's CPU renderer, no GPU needed
    ComPtr<IDXGIAdapter> adapter;
    if (argc > 1 && !std::strcmp(argv[1], "--warp")) {
        ComPtr<IDXGIFactory4> factory;
        if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter))))
            return std::fputs("no WARP adapter\n", stderr), 1;
    }
    ComPtr<ID3D12Device> device;
    if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))))
        return std::fputs("no device\n", stderr), 1;
    return run(device.Get(), D3D12_COMMAND_LIST_TYPE_DIRECT) | run(device.Get(), D3D12_COMMAND_LIST_TYPE_COMPUTE);
}
