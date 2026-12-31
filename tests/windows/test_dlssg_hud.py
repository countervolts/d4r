"""The pass that works out the HUD's coverage for DLSS-G (fg/dlssg/host/hud_coverage.h), run on Windows' software D3D12 device."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CXX = os.environ.get("CXX") or shutil.which("x86_64-w64-mingw32-g++") or shutil.which("g++")

# argv: input, output, number of frames at the start whose coverage is held back. Input: 7 uint32 (format, texture width and height,
# picture x, y, width and height), then per real frame the textures with the HUD and without it, 4 bytes per pixel. Output: the
# coverage after each. The standard output gets what is known before each frame's DLSS-G: share of the screen, share that stayed as
# it was, whether it is taken for a HUD.
PROBE = r"""
#include "hud_coverage.h"
#include <dxgi1_4.h>
#include <cstdio>
#include <cstdlib>
#include <utility>
using Get12 = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
using GetFactory = HRESULT(WINAPI*)(REFIID, void**);
static ID3D12Device* device;
static void must(bool ok, const char* what) { if (!ok) { fprintf(stderr, "%s\n", what); exit(1); } }
static ID3D12Resource* make(D3D12_HEAP_TYPE heap, UINT64 width, UINT height, DXGI_FORMAT format, D3D12_RESOURCE_STATES state)
{
    D3D12_RESOURCE_DESC d{};
    d.Dimension = height ? D3D12_RESOURCE_DIMENSION_TEXTURE2D : D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = width, d.Height = height ? height : 1, d.DepthOrArraySize = d.MipLevels = 1, d.Format = format;
    d.SampleDesc.Count = 1, d.Layout = height ? D3D12_TEXTURE_LAYOUT_UNKNOWN : D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    const D3D12_HEAP_PROPERTIES h{heap};
    ID3D12Resource* r = nullptr;
    must(SUCCEEDED(device->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, __uuidof(ID3D12Resource),
                                                   (void**)&r)), "resource");
    return r;
}
int main(int, char** argv)
{
    const UINT64 hidden = std::strtoull(argv[3], nullptr, 10);
    IDXGIFactory4* factory = nullptr;
    IDXGIAdapter* software = nullptr;
    const HMODULE runtime = LoadLibraryW(L"d3d12.dll");
    const auto dxgi = (GetFactory)(void*)GetProcAddress(LoadLibraryW(L"dxgi.dll"), "CreateDXGIFactory1");
    const auto d3d12 = (Get12)(void*)GetProcAddress(runtime, "D3D12CreateDevice");
    must(dxgi && d3d12 && SUCCEEDED(dxgi(__uuidof(IDXGIFactory4), (void**)&factory)), "dxgi");
    must(SUCCEEDED(factory->EnumWarpAdapter(__uuidof(IDXGIAdapter), (void**)&software)), "software device");
    must(SUCCEEDED(d3d12(software, D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), (void**)&device)), "device");
    ID3D12CommandQueue* queue = nullptr;
    ID3D12CommandAllocator* memory = nullptr;
    ID3D12GraphicsCommandList* list = nullptr;
    ID3D12Fence* fence = nullptr;
    const D3D12_COMMAND_QUEUE_DESC q{D3D12_COMMAND_LIST_TYPE_COMPUTE, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0};
    must(SUCCEEDED(device->CreateCommandQueue(&q, __uuidof(ID3D12CommandQueue), (void**)&queue)) &&
         SUCCEEDED(device->CreateCommandAllocator(q.Type, __uuidof(ID3D12CommandAllocator), (void**)&memory)) &&
         SUCCEEDED(device->CreateCommandList(0, q.Type, memory, nullptr, __uuidof(ID3D12GraphicsCommandList), (void**)&list)) &&
         SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), (void**)&fence)), "queue");
    const HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
    UINT head[7];
    must(in && out && fread(head, 4, 7, in) == 7, "files");
    const auto format = DXGI_FORMAT(head[0]);
    const UINT pitch = (head[1] * 4 + 255) & ~255u;
    const auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    ID3D12Resource *textures[2], *up[2];
    for (int i = 0; i < 2; ++i) {
        textures[i] = make(D3D12_HEAP_TYPE_DEFAULT, head[1], head[2], format, kRead);
        up[i] = make(D3D12_HEAP_TYPE_UPLOAD, UINT64(pitch) * head[2], 0, DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_STATE_GENERIC_READ);
    }
    ID3D12Resource* down = make(D3D12_HEAP_TYPE_READBACK, UINT64(pitch) * head[2], 0, DXGI_FORMAT_UNKNOWN,
                                D3D12_RESOURCE_STATE_COPY_DEST);
    const auto copy = [&](ID3D12Resource* texture, DXGI_FORMAT f, UINT width, UINT height, ID3D12Resource* buffer, bool in) {
        D3D12_RESOURCE_BARRIER b{};
        b.Transition = {texture, 0, kRead, in ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COPY_SOURCE};
        list->ResourceBarrier(1, &b);
        D3D12_TEXTURE_COPY_LOCATION t{texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        D3D12_TEXTURE_COPY_LOCATION p{buffer, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        t.SubresourceIndex = 0, p.PlacedFootprint = {0, {f, width, height, 1, pitch}};
        list->CopyTextureRegion(in ? &t : &p, 0, 0, 0, in ? &p : &t, nullptr);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        list->ResourceBarrier(1, &b);
    };
    {
        hud::Pass pass;
        const DXGI_FORMAT view = hud::viewFormat(format);
        must(view != DXGI_FORMAT_UNKNOWN, "format");
        for (UINT64 frame = 1;; ++frame) {
            uint8_t* data = nullptr;
            UINT rows = 0;
            for (int i = 0; i < 2; ++i) {
                up[i]->Map(0, nullptr, (void**)&data);
                for (UINT y = 0; y < head[2]; ++y) rows += fread(data + size_t(y) * pitch, 4, head[1], in) == head[1];
                up[i]->Unmap(0, nullptr);
                copy(textures[i], format, head[1], head[2], up[i], true);
            }
            if (rows != 2 * head[2]) break;
            if (!pass.prepare(device, head[5], head[6])) { fprintf(stderr, "%s\n", pass.problem); return 1; }
            pass.judge();
            pass.record(device, list, {textures[0], view, head[3], head[4]}, {textures[1], view, head[3], head[4]},
                        frame <= hidden);
            printf("%.6f %.6f %d\n", pass.trust.covered, pass.trust.stayed, pass.trust.hud());
            copy(pass.coverage(), DXGI_FORMAT_R8_UNORM, head[5], head[6], down, false);
            must(SUCCEEDED(list->Close()), "command list");
            ID3D12CommandList* lists[] = {list};
            queue->ExecuteCommandLists(1, lists);
            queue->Signal(fence, frame);
            fence->SetEventOnCompletion(frame, done);
            must(WaitForSingleObject(done, 20000) == WAIT_OBJECT_0, "the device does not answer");
            must(device->GetDeviceRemovedReason() == S_OK, "the device stopped");
            memory->Reset();
            list->Reset(memory, nullptr);
            down->Map(0, nullptr, (void**)&data);
            for (UINT y = 0; y < head[6]; ++y) fwrite(data + size_t(y) * pitch, 1, head[5], out);
            down->Unmap(0, nullptr);
        }
    }
    fclose(out);
}
"""

RGBA8, RGB10A2, BGRA8 = 28, 24, 87


def pack(picture, fmt):
    """(height, width, 3) from 0 to 1 as a texture's bytes, alpha 1"""
    if fmt == RGB10A2:
        v = (np.clip(picture, 0, 1) * 1023 + 0.5).astype(np.uint32)
        return (v[..., 0] | v[..., 1] << 10 | v[..., 2] << 20 | 3 << 30).astype(np.uint32).tobytes()
    v = (np.clip(picture, 0, 1) * 255 + 0.5).astype(np.uint8)
    return np.dstack([v if fmt == RGBA8 else v[..., ::-1], np.full(picture.shape[:2], 255, np.uint8)]).tobytes()


@unittest.skipUnless(os.name == "nt", "Windows only")
@unittest.skipUnless(CXX, "no C++ compiler")
class HudCoverage(unittest.TestCase):
    SHAPE = (176, 304)          # of the textures; the picture lies inside
    X, Y, WIDTH, HEIGHT = 16, 8, 270, 157
    SOLID, GLASS, GLOW = (slice(24, 40), slice(30, 70)), (slice(60, 80), slice(24, 100)), (slice(100, 120), slice(120, 160))

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        source, cls.probe = Path(cls.dir.name) / "probe.cpp", Path(cls.dir.name) / "probe.exe"
        source.write_text(PROBE)
        warnings = ["-Wall", "-Wextra", "-Werror", "-Wno-missing-field-initializers", "-Wno-cast-function-type"]
        subprocess.run([CXX, "-std=c++17", *warnings, "-static", "-I", str(ROOT / "fg/dlssg/host"), str(source),
                        "-o", str(cls.probe), "-ldxguid", "-luuid"], check=True)

    def run_pass(self, frames, fmt=RGBA8, hidden=0):
        """frames: (finished, bare) per real one. Returns the coverage in the textures' coordinates (0 around the picture) and what
        was known before each: share of the screen, how much of that stayed as it was, whether it is a HUD"""
        data = [np.array([fmt, self.SHAPE[1], self.SHAPE[0], self.X, self.Y, self.WIDTH, self.HEIGHT], np.uint32).tobytes()]
        data += [pack(p, fmt) for frame in frames for p in frame]
        given, made = Path(self.dir.name) / "in.bin", Path(self.dir.name) / "out.bin"
        given.write_bytes(b"".join(data))
        out = subprocess.run([str(self.probe), str(given), str(made), str(hidden)], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        coverage = np.fromfile(made, np.uint8).reshape(len(frames), self.HEIGHT, self.WIDTH) / 255
        around = (0, 0), (self.Y, self.SHAPE[0] - self.Y - self.HEIGHT), (self.X, self.SHAPE[1] - self.X - self.WIDTH)
        return np.pad(coverage, around), [tuple(map(float, line.split())) for line in out.stdout.splitlines()]

    def scene(self, time):
        """Something that moves: waves over the whole texture"""
        y, x = np.mgrid[0:self.SHAPE[0], 0:self.SHAPE[1]].astype(np.float32)
        waves = [np.sin(x / 7 + time * 0.9 + c) * np.cos(y / 5 - time * 0.7 + 2 * c) for c in range(3)]
        return (0.45 + 0.3 * np.dstack(waves)).astype(np.float32)

    def shown(self, bare):
        """A HUD on it: a solid grey box, a see-through one (30 % of the scene shows) and a faint glow"""
        picture = bare.copy()
        picture[self.SOLID] = 0.4
        picture[self.GLASS] = picture[self.GLASS] * 0.3 + np.array([0.1, 0.35, 0.4], np.float32)
        picture[self.GLOW] += 0.03
        return picture

    def test_coverage(self):
        """From the second frame on it is right, and so is a frame between with the HUD laid over it as DLSS-G does"""
        hud = np.zeros(self.SHAPE, bool)
        hud[self.SOLID] = hud[self.GLASS] = hud[self.GLOW] = True
        for fmt, near in ((RGBA8, 0.02), (BGRA8, 0.02), (RGB10A2, 0.01)):
            with self.subTest(format=fmt):
                frames = [(self.shown(self.scene(t)), self.scene(t)) for t in range(14)]
                got, known = self.run_pass(frames, fmt)
                for t, ((finished, bare), coverage) in enumerate(zip(frames, got)):
                    self.assertEqual(coverage[~hud].max(), 0)
                    if not t:   # new: solid where it shows, the glow is faint
                        clear = np.abs(finished - bare).max(-1) > 0.045
                        self.assertEqual(coverage[clear].min(), 1)
                        self.assertLess(coverage[self.GLOW].max(), 0.2)
                        continue
                    # (where the scene has the HUD's colour the pictures agree, and there is nothing to cover)
                    self.assertGreater(np.mean(coverage[self.SOLID] > 0.98), 0.95)
                    self.assertGreater(np.mean(np.abs(coverage[self.GLASS] - 0.7) < 0.1), 0.8)
                    self.assertLess(coverage[self.GLOW].mean(), 0.2)
                    between = self.scene(t - 0.5)
                    a = coverage[..., None]
                    laid = finished - (1 - a) * bare + (1 - a) * between
                    self.assertLess(np.sqrt(np.mean((laid - self.shown(between))[hud] ** 2)), near)
                self.assertEqual(known[0], (0, 0, 0))
                share = (16 * 40 + 20 * 76 + 20 * 40) / (self.WIDTH * self.HEIGHT)
                self.assertAlmostEqual(known[-1][0], share, delta=0.015)   # one of 64 pixels looked at
                self.assertGreater(known[-1][1], 0.9 * known[-1][0])
                self.assertEqual([int(hud) for _, _, hud in known], [0] * 12 + [1] * 2)

    def test_held_back(self):
        """No coverage then, but as much is known of the HUD, and the first coverage after it is the same"""
        frames = [(self.shown(self.scene(t)), self.scene(t)) for t in range(14)]
        (coverage, known), (held, knownThen) = self.run_pass(frames), self.run_pass(frames, hidden=13)
        self.assertEqual(held[:13].max(), 0)
        self.assertTrue(np.array_equal(held[13], coverage[13]))
        self.assertEqual(knownThen, known)

    def test_a_hud_that_changes_counts_as_solid(self):
        """A box that moves and one that takes another colour, both over a scene that stands still"""
        bare, frames = self.scene(0), []
        for t in range(4):
            picture = bare.copy()
            picture[100:112, 100 + 9 * t:120 + 9 * t] = 0.9
            picture[60:80, 24:100] = (0.1, 0.9)[t & 1]
            frames.append((picture, bare))
        for t, coverage in enumerate(self.run_pass(frames)[0]):
            self.assertGreater(coverage[100:112, 100 + 9 * t:120 + 9 * t].min(), 0.95)
            self.assertEqual(coverage[60:80, 24:100].min(), 1)
            self.assertEqual(np.count_nonzero(coverage), 12 * 20 + 20 * 76)

    def test_other_pictures_are_no_hud(self):
        """A picture without the HUD that is a frame old, one with a little less grain, and a menu over the whole screen"""
        rng = np.random.default_rng(1)
        grain = lambda: rng.normal(0, 1.4 / 255, (*self.SHAPE, 3)).astype(np.float32)
        for name, frames in (("a frame old", [(self.shown(self.scene(t)), self.scene(t - 1)) for t in range(16)]),
                             ("grain", [(self.scene(t) + grain(), self.scene(t)) for t in range(16)]),
                             ("menu", [(np.full((*self.SHAPE, 3), 0.1, np.float32), self.scene(t)) for t in range(16)])):
            with self.subTest(name):
                known = self.run_pass(frames)[1]
                self.assertFalse(any(hud for _, _, hud in known), known[-1])

    def test_a_small_part_may_change(self):
        """What is taken for a HUD stays one while a small part of the screen changes in every frame, but does not become one"""
        def box(picture, t):
            picture[48:64, 96:112] = (0.1, 0.9)[t & 1]
            return picture
        for start, taken in ((14, [0] * 12 + [1] * 12), (0, [0] * 24)):
            with self.subTest(start=start):
                frames = [(box(self.scene(t), t) if t >= start else self.scene(t), self.scene(t)) for t in range(24)]
                known = self.run_pass(frames)[1]
                self.assertAlmostEqual(known[-1][0], 16 * 16 / (self.WIDTH * self.HEIGHT), delta=0.002)
                self.assertLess(known[-1][1], 0.1 * known[-1][0])
                self.assertEqual([int(hud) for _, _, hud in known], taken)

    def test_no_hud_at_all(self):
        """Neither is nothing a reason to change what DLSS-G gets, nor a few pixels that differ"""
        frames = [(self.scene(t), self.scene(t)) for t in range(16)]
        frames[14][0][50:58, 50:58] = 1
        got, known = self.run_pass(frames)
        self.assertEqual(np.count_nonzero(got[13]), 0)
        self.assertEqual([int(hud) for _, _, hud in known], [0] * 12 + [1] * 4)


if __name__ == "__main__":
    unittest.main()
