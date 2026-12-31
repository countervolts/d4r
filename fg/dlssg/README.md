# DLSS Frame Generation (fg/dlssg)

NVIDIA DLSS Frame Generation (`nvngx_dlssg.dll`, 2x/3x/4x) on RDNA3 and RDNA4 Radeon GPUs under Proton, alongside
d4r's DLSS SR/RR. The game's own DLSS-G DLL runs unmodified. Its CUDA kernels are translated to SPIR-V on your
machine and run through a Vulkan layer that provides `VK_NVX_binary_import` on RADV.

Ported from [itchyfeetleech/dlssg-amd](https://github.com/itchyfeetleech/dlssg-amd) (commit 784abb8,
[d4r issue #56](https://github.com/countervolts/d4r/issues/56)). GPL-3.0-only like the rest of d4r; LICENSE and
NOTICE here are the upstream project's.

```
game - Streamline - OptiScaler (NvngxPath) - NGX host (nvngx.dll_dlssg_host.dll) - feature 11: nvngx_dlssg.dll
                                                                                  - other features: d4r's shim
nvngx_dlssg.dll - vkd3d-proton (cubin launches, d4r patch 0006) - nvxrt layer - RADV
```

- `host/`: NGX core for feature 11. Tells DLSS-G it runs on Blackwell, so multi-frame generation and the PTX kernels
  are used: through `Context.GPU.ArchID` and, for DLSS-G 310.7, which asks NVAPI instead, by wrapping
  `NvAPI_GPU_GetArchInfo` for that DLL alone (the rest of the process keeps Ada for DLSS SR's weights). Everything
  else goes to d4r's shim (`d4r\d4r_dlssg_next.dll`).
- `nvxrt/`: Vulkan layer implementing `VK_NVX_binary_import` / `VK_NVX_image_view_handle`. It stays inert unless the
  GPU is an RDNA3/RDNA4 RADV device and the kernel cache was built for that generation.
- `translator/`: PTX to SPIR-V. `PTXC_LAYOUT=gfx11` builds the WMMA operands in RDNA3's layout (A/B: 16 K elements
  per lane, lanes 16-31 repeating 0-15; verified against RADV and bit-identical between the shuffle and LDS paths).
  Doubles are kept as bits (loads and `cvt.f32.f64`, no Float64 needed); generic loads/stores are translated as global
  only when the pointer provably comes from kernel parameters (also through a local array).
- `t1/`: hand-written kernels for the network layers (DLSS-G 310.7.0 builds), bit-identical to the translation, on
  RDNA4 and RDNA3 (`_chain.py`'s streamed B operands in gfx11's layout; a shorter prefetch keeps the chained conv2
  groups co-resident on RDNA3). Persistent grids were sized for 56 CUs; `NVXRT_CUS` (read from KFD) rescales them.
  `pipe_bcf_3107.py` gives 310.7's BlendCandidatesFused the xor shuffles of `pipe_bcf.py`.
  On RDNA4 with 310.9.16 also the image kernels Prev2CurrUnpackPull, OutputPull, OutputPushFine and
  DownsampleRGBAndEstimateUIFused (on Windows the first three; `NVX_T1_WIN_IMAGES=0` when the kernel cache is built brings
  back their plain translations). `wave64-gfx12.txt`: kernels that run as wave64. A kernel with a `.fa.meta` has another
  dispatch shape with fast accumulation: this cache needs the layer of the same version.
- The vkd3d-proton fix (cubin launches end the render pass and re-emit state) is d4r's
  `patches/vkd3d-proton/0006-cubin-launch-state.patch`, so d4r's one `d3d12.dll` serves both.

No NVIDIA code or data is in this folder. The kernel cache is derived from your DLL and must not be redistributed.

## Use (d4r release)

`install.sh` does this when the game ships `nvngx_dlssg.dll` (and again on every run, a no-op unless the DLL changed). By
hand, with the game closed, from the folder with the game's exe:

```sh
python3 d4r/d4r-features.py . --fg dlssg            # --exact, --lite, --dll PATH; --fg off undoes it
```

It translates the kernels of the game's `nvngx_dlssg.dll` (needs `python3` and `glslangValidator`; the installer
release bundles the latter) into `~/.cache/nvxrt` (RDNA4) or `~/.cache/nvxrt-gfx11` (RDNA3), routes OptiScaler's
NGX path through the host, sets OptiScaler's `Dxgi` and `SpoofHAGS`, `HwSchMode=2` in the game's Proton prefix, and
`d4r.ini [FrameGeneration] Backend = dlssg`. At launch `d4r_boot.dll` enables the layer, so no Steam launch options
are needed. Then enable DLSS Frame Generation in the game. `d4r.ini [FrameGeneration] Model = lite | full` picks
NVIDIA's FG Lite or the full model at the next launch (it overrides `dlssg_host.ini` Lite). Logs: `d4r/d4r_boot.log`,
`d4r/fg/dlssg/dlssg_host.log`, `d4r/fg/dlssg/nvxrt.log`. Run it again after a game update replaces the DLL.

- Tested: DLSS-G 310.9.16 (Streamline 2.14.16, October 2026; both installers use it, FG Lite needs it) and 310.7.0
  (two builds). All DLSS-G 310.x DLLs on hand translate. DLSS-G 3.x keeps most of its PTX encrypted and is
  refused; `d4r-features.py` stops without changing anything if a kernel cannot be translated.
- Mesa 26.2.5 or newer (26.2.2 miscompiles the convolution kernels on RDNA4).
- Deploying the host yourself in OptiScaler's own plugin folder (`Nvngx_Custom`, e.g. `custom\d4r\dlssg\`, #76): name
  it `_nvngx.dll_dlssg_host.dll`. `nvngx_dlssg.dll` only accepts callers whose path contains `nvngx.dll` (else
  `0xBAD00002`), and OptiScaler's load hook takes over any path containing `nvngx.dll` unless it contains `_nvngx.dll`.
  The host looks for `d4r.ini` and resolves relative `FG`/`Next` paths next to itself first, then in the game's
  folder, so the folder can be copied between games unchanged. Without `FG` it takes DLSS-G from `fg\dlssg` beside that
  `d4r.ini`, before the game's own, and the compiler from `tools\models\bin`. On Windows `install.cmd -FramePacing driver`
  sets the folder up for the full release, with `Next=none`, since OptiScaler hands DLSS SR and RR to the shim
  ([docs/frame-generation.md](../../docs/frame-generation.md)). With OptiScaler's `FlipMeterFG_Dx12`, which calls NGX
  directly with `DLSSG.IsRecording = 1`, the host adapts its inputs (see `EvalFixup` in `host/dlssg_host.cpp`);
  `FlipMeterBridge=0` in `dlssg_host.ini` turns that off.
- That output tells DLSS-G where the camera is, but not how it moved (`ClipToPrevClip` is always an identity). The host builds
  the motion from the camera's place and axes in two frames in a row. Games may put anything into those fields, so the host first
  checks them against the motion vectors, and uses them once they have explained a turn to the side, one up or down and a change
  of place; `dlssg_host.log` says so. Generated frames of recorded Cyberpunk 2077 scenes came 0.1 to 0.8 dB closer to the real
  ones, as close as with the game's own matrices. `CameraMotion=0` in `dlssg_host.ini` turns it off, `CameraMotion=2` skips the
  check. The full Windows release's OptiScaler hands over the game's own matrices where it has them (patch 0010).
- The HUD (Windows): the host creates DLSS-G's full model with its HUD model on
  (`DLSSG.UserInterfaceRecompositionEnabled`) and gives it the HUD's coverage (`DLSSG.UIAlpha`), which a compute pass
  works out from the game's pictures with and without the HUD, once per real frame (`host/hud_coverage.h`). It does so
  after eight real frames in a row in which the pictures differed by a HUD: on less than half of the screen, and mostly as
  in the frame before. After that more of it may change, and 1 % of the screen always. Until then, and again from the
  first frame that fails the check, the coverage is 0 and the finished picture stands in for the one without the HUD:
  DLSS-G starts anew, and shows a real frame instead of a generated one, whenever one of the two comes or goes. A game
  that shows no such HUD for 300 real frames gets the model's frames without it. Not with Lite, `Exact`, FP16 pictures, or
  where the game chose the HUD model itself. `KeepHud=0` in `dlssg_host.ini` turns it off, `KeepHud=2` skips the check.
- A frame that cannot be generated is not shown as one: when DLSS-G refuses an evaluate, or one of its kernels did not run,
  the host writes 1 into the caller's `DLSSG.OutputDisableInterpolation` buffer and the real frame into the output. The
  next real frame starts DLSS-G's history anew, so it is shown without generated frames as well. Kernels that did not run
  are noticed on Windows only; under Proton the nvxrt layer runs them.
- Windows: the kernels are compiled to D3D12 shaders during the setup (`D4R_DLSSG_CompileKernels` of the host, called by
  `packaging/windows/fg_install.py`). What is missing in a game (`Exact` changed, a compile that failed) is compiled in the
  background, and frames are generated once it is there.
- Don't use it in online games with anti-cheat.

## Measured

Upstream, The Witcher 3, RX 9070, 2560x1440, RT on: off 108.8 fps; 2x 84.5 real / 169 shown (2.16 ms per real frame);
4x 70.8 / 283 (4.69 ms); 4x Lite 84.7 / 339.

d4r on RX 7700 XT (gfx1101), harness at 2560x1440, DLSS-G 310.7.0, fast mode, GPU ms per real frame:
2x 5.4, 4x 11.7, 6x 18.0 (translated kernels only: 9.5 / 22.2 / -). In Ghost of Tsushima at 4x: 10.1 ms
(4.75 + 2.68 + 2.65), 59-66 real fps.

FG Lite (`--lite`, DLSS-G 310.9.16 from Streamline 2.14.16), same setup: 2x 2.86, 4x 3.83, 6x 4.81 ms per real
frame (each further generated frame ~0.49 ms); Ghost of Tsushima 4x: 4.2-4.5 ms, 76-82 real fps. Details of each step: private/notes/dlssg-rdna3-opt.md (not published).

On Windows (RX 9070 XT, the DXIL route, harness, DLSS-G 310.9.16 Full, normal mode, two frames in flight, medians, GPU ms per
real frame), RDNA4's own Prev2CurrUnpackPull, OutputPull and OutputPushFine instead of their plain translations:

| before -> after | 2x | 4x | 6x |
|---|---|---|---|
| 1706x960 -> 2560x1440 | 1.42 -> 1.34 (-5.5%) | 2.91 -> 2.74 (-6.1%) | 4.41 -> 4.11 (-6.8%) |
| 1920x1080 -> 3840x2160 | 2.02 -> 1.89 (-6.1%) | 4.46 -> 4.13 (-7.5%) | - |

Most of it is OutputPushFine (64 -> 12 us per generated frame): a tile without holes is done after one load. 2x is the first
evaluate of a 4x run, because the GPU lowers its clock between the frames of a 2x run. The frames are the same bit for bit. Lite
runs only Prev2CurrUnpackPull of the three (27 -> 19 us), too little to see in its frame time.

On Windows (RX 7700 XT, AMD's driver 32.0.32031, the DXIL route, harness at 2560x1440 from 1280x720, DLSS-G 310.7.0 and Lite 310.9.16, fast
mode; 3 interleaved rounds of 200 frames, two in flight, medians, GPU ms per real frame):

| before -> after | 2x | 3x | 4x |
|---|---|---|---|
| FG Full | 6.64 -> 4.18 (-37.0%) | 10.94 -> 6.67 (-39.0%) | 15.24 -> 9.15 (-39.9%) |
| FG Lite | 2.90 -> 2.25 (-22.5%) | 3.40 -> 2.73 (-19.8%) | 3.88 -> 3.22 (-17.1%) |

What changed: DL1Net's convolutions load their operands before they need them, and five of them have other tile shapes on Windows (`WIN11` in
t1/_conv.py; Linux keeps its own). Full's convolutions and the k_upscale kernels run on the DXIL route (translator/rdna3_opt.py), and the host starts no launch
groups on RDNA 3 (`GroupsFirst=0`), because every hand-off from D3D12 to the Vulkan route and back leaves the GPU idle for 0.24 to 0.32 ms.
The frames are the same bit for bit. Only BlendCandidatesFused of 310.7.0 still runs on Vulkan (AMD's D3D12 compiler has no fused
multiply-add, and it needs one). When the GPU is idle between frames it lowers its clock
(one frame in flight, 2 rounds): Full gains the same, Lite 4x goes from 4.02 to 3.87 ms, but Lite 2x from 3.02 to 3.19 ms.

On Windows, RX 9070 XT (undervolted, memory overclocked), DLSS-G 310.9.16, same sizes, recorded game frames: Full 2x 1.41 ms, 4x 2.81 ms;
Lite 2x 0.91 ms, 4x 1.20 ms per real frame.

## Build and test

`scripts/build_dlssg.sh` builds the host and the layer; `scripts/package_release.sh` stages them into
`d4r/fg/dlssg`. `harness/run.sh` runs a DLSS-G DLL on a synthetic scene without a game
(`NVXRT_ARCH=gfx11 VKD3D_DIR=<d4r vkd3d build> harness/run.sh nvngx_dlssg.dll outdir --mfc 3`).
`--check` prints every generated frame's hash and the longest evaluate's CPU time, `--fail-at N` makes DLSS-G refuse frame N.
More detail: [docs/architecture.md](docs/architecture.md).
