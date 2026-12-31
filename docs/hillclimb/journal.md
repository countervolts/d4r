# Hill-climb journal (performance, native Windows, RX 9070 XT gfx1201)

Goal: docs/hillclimb/goal.md; method: docs/hillclimb/performance.md. Branch `hillclimb/perf` (from `windows`
fe53aa0). Never pushed.

## Environment (2026-11-04)

- RX 9070 XT (gfx1201), AMD Software driver 32.0.32015.7029 (26.10.1, dated 2026-10-18), Windows 11 Pro 26300.
- HAGS: `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\HwSchMode` is absent (driver/OS default). Not changed.
- **C: has only ~4 GB free.** Every build, runtime and run goes to `D:\d4r-hc` (103 GB free):
  - `D:\d4r-hc\build\tools`, `D:\d4r-hc\build\engine-win` (`scripts/build_windows_tools.ps1 -Out D:/d4r-hc/build`, 54 s)
  - the shim still builds into the repo's `build/` (`scripts/build_d4r_nvngx_shim.sh`, 52 s, ~15 MB)
  - `D:\d4r-hc\rt`: a portable d4r folder for the harnesses: `nvngx.dll` (= build/d4r_nvngx.dll), `d4r_hip_net.dll`,
    `packaging/d4r.ini` unchanged, NVIDIA's `nvngx_dlss.dll` (310.7) / `nvngx_dlssd.dll` (310.9.1) /
    `ngx/_nvngx.dll` from `%LOCALAPPDATA%\d4r\nvidia`, `nvcuda.dll` + `zluda\` + `nvapi\` copied from Cyberpunk's
    d4r folder (the Vulkan frontend's NGX init needs them), `engine\` a junction to the installed models
    `%LOCALAPPDATA%\d4r\engine-models\f94e8367186cb04b` (the same key Cyberpunk's install uses).
- Cyberpunk 2077 and Ghost of Tsushima already carry a release install of d4r (install.ps1, not windows-game.ps1;
  no `.d4r-backup\manifest.json`). Left untouched so far. Portal RTX has no d4r/OptiScaler.

## Benchmark (Phase 0)

Harness changes (tools only, no effect on the shim):
- `d3d12_dlss_harness`: `D4R_HARNESS_GPU_TIMING=<file>` writes "frame gpu_us" from two queue timestamps in the game's
  list around EvaluateFeature (the second lands in the split's second part when the shim splits the list, so it
  includes cross-queue waits). `D4R_HARNESS_GPU_SCENE=1` draws the motion scene with GPU copies in the evaluation's
  own list instead of six CPU uploads + waits per frame. Output byte-identical to the CPU scene (K 720p->1440p, 200
  frames, final frame sha 739591b7...).
- `vulkan_dlss_harness`: `D4R_HARNESS_SIZE="W H OW OH"` (was compile-time), `D4R_HARNESS_GPU_TIMING` (bottom-of-pipe
  timestamps around EvaluateFeature), `D4R_HARNESS_CHECK_EVERY=N` (read back/check every Nth + last frame),
  `D4R_HARNESS_PAN_CANVAS=1` (the pan scene as one canvas uploaded once and a GPU copy per frame).

Trap found: **the CPU-uploaded motion scene leaves ~7 ms between frames, and after ~70 frames the clock drops**: every
stage of K got 1.57x slower at once (gpu_eval 1.55 -> 2.43 ms at frame 70). With the GPU scene the frame interval is the
evaluation itself and K stays at ~1.5 ms over 200 frames.

Create flags 0x6b (HDR | MVLowRes | DepthInverted | 0x20 | AutoExposure) in both harnesses: the D3D12 harness default
(0) asks for display-resolution motion and the shim refuses render-size motion textures ("a texture does not cover
its rectangle"). The preset is forced with `D4R_DLSS_PRESET` (d4r.ini's `[DLSS] Model = K` otherwise overrides the
harness's hint and every SR case runs K). RR F: `D4R_HARNESS_FEATURE_ID=13 D4R_RR_PRESET=6`.

## First numbers with the shipped models (fe53aa0, 200 frames, median of frames 41-200, single run)

| Case | D3D12 (ms) | Vulkan (ms) | Target |
|---|---:|---:|---:|
| K 720p->1440p | 1.511 (DXIL network) | 3.668 (Vulkan engine network, no vkhip: package has no HIP layers) | 0.649 |
| M 720p->1440p | 1.641 (DXIL) | 29.6 (**CUDA staging fallback**: "missing hipnet.bin") | 1.081 |
| L 720p->1440p | 2.400 (DXIL) | **segfault** (LLPC) | 1.413 |
| RR F 720p->1440p | 4.066 (DXIL) | **segfault** | 2.100 |
| K 1080p->4K | 2.727 | | 1.532 |
| M 1080p->4K | 3.449 | | 2.553 |
| L 1080p->4K | 5.296 | | 3.161 |
| RR F 1080p->4K | 9.042 | | 4.658 |

K stage split at 720p->1440p (D4R_PROFILE, high clock): setup 0.008, exposure 0.002, input 0.107, network 0.86
(enc0 0.140, enc1 0.096, enc2 0.049, enc3 0.045, enc4 0.059, dec5 0.083, dec4 0.056, dec3 0.044, dec2 0.044, dec1 0.118,
dec0 0.150), output 0.550.

**The installer's models have no HIP layers on RDNA4**: `packaging/build_engine_models.py` adds `--hip` only for K and
only for gfx110x/gfx103x release kernels; M/L never. So on this machine a Vulkan game gets K on the slow Vulkan
network, M on CUDA staging, and L / RR F crash. The vkhip numbers in docs/experimental-vkhip.md were taken with
hand-built packages (`compile_m.py --hip KDIR`).

## Tried and rejected (seeded from earlier docs; do not retry without a new reason)

From docs/windows-k-d3dhip.md (gfx1101): memory-word handoff (hipStreamWaitValue32 on imported D3D12 memory never sees
D3D12 writes on Windows); splitting K's reconstruction around the HIP network (no gain); reconstruction as wave32
(slower, not identical); K input stage wave64 (slightly slower); DXIL prefetch depth 4 (-0.056 ms on 26.10.1, not
taken over).
From docs/performance.md (gfx1101 unless noted): f16 accumulation on WMMA (20x error); occupancy tweaks (VGPR caps,
waves-per-EU), persistent work-groups; non-temporal hints; splitting position-only layers by channel; HIP arrays over
Vulkan buffers (ROCm lacks the export); signalling Vulkan timeline semaphores from HIP.
From docs/experimental-vkhip.md (gfx1201): chaining the M plane-layout input stage into the first layer (RADV did not
overlap, no gain); RR F native blocks vs translated (now all translated, +0.5% vs Vulkan); rr2_m phases as vkhip kernels,
WGP mode for translated stages, partial unrolling, max-ilp/memory-clause scheduling for level 0-2 stages, source-order
schedule (all slower).

## Log

### 2026-11-04: Phase 0 setup

- Kernel sets for gfx1201 (D:\d4r-hc\kernels): `kernels/build.sh k` (K layers) and `D4R_NATIVE_FP8=1
  D4R_VKHIP_LAYERS=1 kernels/build.sh m` (M/L chained vkhip layers). ROCm 7.14, a few minutes each.
- Captures: the release builder (Cyberpunk's d4r\tools copy) with `--keep --models k,l,m` against D:\d4r-hc\rt-build
  (its own engine\ so the installed models are untouched): 1m55s; the rebuilt k/l/m are byte-identical to the
  installed ones.
- HIP packages in D:\d4r-hc\models: `compile_k.py ... --hip kernels/k-gfx1201 --capture`, `compile_m.py ... --hip
  kernels/m-vkhip-gfx1201` for m and l (adds hipnet.bin, hip/, *_planes.dxil). k-ldr/m-ldr/l-ldr/rr-d/rr-e are
  junctions to the installed packages.
- RR F from the repo (`extract_dlss_ptx.py`, `compile_rr2.py`, `compile_rr_dxil.py`, 2m06s) keeps native-work and
  has `enc0_llpc.spv` / `dec0_1_llpc.spv`; the installed rr-f has neither (it was built by the 2026-10-27 release kit),
  which is why the Vulkan harness segfaulted on F with the installed models. Its shaders differ from the installed
  ones (newer compile_rr2.py). `kernels/rr/build_vkhip_f.sh` wants `<stage>_m.preprocessed.comp` and
  `dec0_0_m.build.json`, which a fresh compile_rr2.py model does not have: generated them with
  `compile_rr_dxil.preprocess_f` (same defines), then the script built the 14 rr2 objects in 16 s, none with scratch.
- Vulkan with the HIP packages, 720p->1440p, single runs: K 3.73 (still the Vulkan network: the native Vulkan frontend
  never wired K's vkhip, only the vkd3d-proton adapter has it), M 1.430 (vkhip), L 5.110 (vkhip, soft-dot2 front),
  RR F 4.727 on its Vulkan route and **3.900 on vkhip (D4R_ENGINE_RR_VKHIP=1), byte-identical**.
- D3D12 M/L with HIP packages take d3dhip (GPU-fence handoff) by default; against `D4R_DX_NET=dxil` it is a wash:
  M 1.751 vs 1.624 (720p->1440p), 3.542 vs 3.527 (4K); L 2.520 vs 2.471, 5.430 vs 5.542; d3dhip p99 is worse.
  The matrix pins D3D12 SR on DXIL (the installed packages' route).
- `D4R_PREFER_ACCURACY=1` does not change D3D12 M at all (byte-identical to the fast set, same time): the D3D12 M
  engine has one set. The -acc cases stay in the matrix as the exact-set guard for any lane B change.

### 2026-11-04: Vulkan candidates (benchmarks interleaved after the GPU was free)

- **Contamination**: from 21:14 three `whisper-cli.exe` jobs (someone else's `worker3.sh slice_[pqr].tsv`, ~60% GPU
  each) ran until ~21:30. The Vulkan self-noise run made in that window is discarded. bench.py now samples the GPU
  engine counters before each case, waits while other processes use more than `max_other_gpu` (10%), and marks a case
  `busy` if they appear during it. Never kill other users' jobs.
- **RR F on vkhip by default with AMD's driver** (shim: `engine_rr_vkhip_capable`, F stays opt-in under RADV). Also
  fixed: `ExperimentalRrVkHip = auto` (d4r.ini.default's own value) was parsed as `true` with a "must be true or
  false" note; auto now keeps the default.
- **K's vkhip network in the native Vulkan frontend** (`create_engine_vkhip_k`, `NativeVkEngineState::kVkHip`): the
  vkd3d-proton adapter had it, the native Vulkan frontend never wired it.
- **Preset L's matrix stages on LLPC through `spirv-opt -O`**: the LLPC crash on L's FP8 cooperative-matrix modules
  (`enc0_l*.spv`, `dec0_l*.spv`, and the network layers `m_*.spv`) goes away after SPIRV-Tools' `-O`, exactly as it
  did for RR F's `enc0_llpc.spv`. The unoptimised module still segfaults (checked, `d4r-m` on a package without the
  dot2 plane files). `d4r-m` replay, 1280x720 -> 2560x1440 (GPU shared with the whisper jobs, so absolute numbers
  are high): input 613 / expansion 473 us (matrix, vkhip) against 2158 / 1832 (soft dot2); vkhip == hip
  byte-identical; PSNR against the D3D12 engine 51.75 / 51.83 dB (frames 0 / 3) against the soft-dot2 route's
  51.22 / 48.67 dB. The internal Vulkan matrix network (no vkhip) also compiles and runs then (51.6-53.0 dB against
  D3D12), which also removes the "Vulkan network fallback crashes on LLPC" known failure for L packages that have
  the `_llpc` files. Harness (pan scene, 200 frames, single run): L 1440p 5.153 -> 2.275 ms. Lane B for the Vulkan
  L route on AMD's driver (it changes that route's arithmetic from soft dot2 back to the matrix stages RADV runs);
  output against the pan scene's analytic truth (4x4 supersampled, `D:\d4r-hc\tools\pan_truth.py`): 27.85 dB
  against 27.83 dB for soft dot2, finite, same mean/std. The D3D12 path and RADV are untouched.
- LDR HIP packages built (`compile_m.py --ldr --hip`, `compile_k.py --ldr --hip`) into D:\d4r-hc\models\{k,m,l}-ldr
  (were junctions to the installed packages without HIP layers).

### 2026-11-05: workspace moved to C:\d4r-hc

- D: went away overnight (the queued Vulkan benchmarks died with it and were contaminated by other GPU work before
  that). C: now has ~199 GB free, so the whole workspace lives in `C:\d4r-hc` (copied from D:, junctions re-pointed,
  bench scripts and `runs/*.sh` repointed). Kernels and tools were rebuilt there too.
- bench.py now samples other processes' GPU use throughout each case (`GpuWatch`, a background thread), not only
  before and after; a case with another user above 10% at any sample is marked `busy`.
- The working tree also carries someone else's uncommitted D3D12 K input-copy work (`engine/d3d12/game_d3d12.cpp`,
  `prepare_live_k.py`, `replay_d3d12.cpp`, "black speckles"); it is not part of this climb's commits.

### 2026-11-05: Vulkan K on LLPC

- K's vkhip network in the native Vulkan frontend (wired up, uncommitted) never loads here: the gfx1201 K kernels
  spill (`enc0` 32 VGPRs spilled / 132 B scratch, `dec0` 25 / 104 B, `dec1` 9, `dec2` 10; all at 256 VGPRs) and the
  pipeline-binary injection refuses scratch. Fixing that means gfx12 flag lines in `kernels/k/*.hip`, which Linux
  shares: parked. bench: no change (same route).
- **Profile of the Vulkan K network on LLPC** (`D4R_PROFILE=1` through the shim, 720p -> 1440p): the deep layers are
  6-9x the D3D12 ones (enc3 0.28, enc4 0.38, dec5 0.77, dec4 0.38, dec3 0.27 ms against 0.045-0.083). Tools: a
  small `vkstats` (C:\d4r-hc\tools\vkstats.cpp: builds a compute pipeline with VK_KHR_pipeline_executable_properties
  and prints LLPC's statistics and ISA). dec5: 162 VGPRs (243 as wave32), no scratch, 136 WMMAs and **1168
  `buffer_load_u16`**: LLPC loads a row-major cooperative-matrix B operand one 16-bit element at a time (a lane of
  the WMMA B operand holds a column). `spirv-opt -O`: no change. Deeper prefetch (`PREFETCH_K/N=4`): no change.
- **Fix**: the D3D12 package's `weights_d3d12.bin` already transposes each 16x16 B tile (`D4R_WEIGHT_TILES_COLMAJOR`,
  HLSL only); the Vulkan layers with that define and the same file: 3.611 -> 1.794 ms (1440p), 5.473 -> 3.124 ms
  (4K), byte-identical (lane A). Remaining u16 loads come from the merge/expand/embed/head B operands and the bias
  tiles (accumulator layout, 16 equal rows): `D4R_LLPC_LOADS` transposes those too (`weights_llpc.bin`) and reads bias
  tiles with stride 0: dec5 208 -> 54 u16 loads, enc3 544 -> 48.

### 2026-11-05: profiles, D3D12 K output, d3dhip K

- **Tool install**: Radeon GPU Analyzer 2.15 (GPUOpen-Tools' GitHub release `rga-windows-x64-2.15.zip`, unpacked
  user-level into `C:\d4r-hc\.tools\rga`, profiling only). `rga -s dx12 -c gfx1201 --cs-blob X.dxil --isa ... -a ...`
  gives the ISA and register/scratch statistics of a DXIL shader as AMD's D3D12 compiler builds it (AGS WMMA works).
- Profiles at 720p -> 1440p (shim `D4R_PROFILE=1`, rt-cand5): D3D12 K 1.362 (input 0.089, network layers 0.789:
  enc0 0.130, dec0 0.127, dec1 0.100, enc1 0.085; **output 0.472**), D3D12 M 1.665 (network 1.041, recon 0.300),
  D3D12 L 2.449 (input 0.495, net 1.027, expansion 0.364, recon 0.379), D3D12 RR F 4.118 (enc0 0.840, dec0 0.948,
  dec1 0.466, output 0.683). Vulkan: L 2.249, RR F 3.765 (net 3.177), M 1.423 (net 0.798), K 1.65 (recon 0.371).
- D3D12 M per layer against its vkhip twin (us): enc1 204/205, enc2 135/98, tube 48-70/35, dec2 132/90, dec1 200/180.
  RGA: no scratch in any M DXIL layer. M DXIL `WPW=2` (two windows per wave): not identical and slower (network
  1015 -> 1073 us): rejected.
- RGA on D3D12 output_k: 118 VGPRs, 3042 instructions, no packed f16 (AMD's DXIL compiler scalarises SM 6.6 half
  vectors; the Vulkan build of the same stage has 69 VGPRs and packed f16). SM 6.9 is not an option for games.
  K network DXIL layers: no scratch except dec5 (48 B).
- **output_k as wave32** (D3D12): 1.424 against 1.377 ms and not byte-identical: rejected.
- **output_k ablation** (timing only, wrong output): the 12-tap filter cut to 3 taps saves 0.14 ms (so the filter
  costs ~0.19 ms), the luma-history Catmull-Rom removed saves 0.10 ms; tile load, motion, blend and stores ~0.18 ms.
- **K HIP kernels on gfx1201 spill under every flag set tried** (enc0 84-144 B, dec0 48-104 B, dec1 40-48 B, dec2
  32-44 B; enc2 also spills with `PWIN_NORM_OWNER`), so the vkhip pipeline-binary route (which refuses scratch) stays
  closed for Vulkan K.
- **d3dhip K on RDNA4**: `D4R_D3DHIP_K=1` (opt-in, written for RDNA3 26.10.1) on the RX 9070 XT: 1.300 against
  1.377 ms at 720p -> 1440p, 2.700 against 2.773 at 1080p -> 4K (interleaved, 2x2 runs). Not byte-identical to the
  DXIL network (different implementation: HIP accumulates in f32 where the DXIL layers accumulate in f16), so lane B.
  Harness quality scene (static and panning 3,1 px/frame, 60 frames): psnr 22.12 / 10.34 dB, blinds 24.36 / 7.12,
  flicker 0.00500 / 0.30493 against DXIL's 22.13 / 10.34, 24.36 / 7.12, 0.00501 / 0.30493: the same.
- gfx1201 HIP K flag sweep (24 one-flag variants from the gfx11 Windows set, each swapped into the package, C X X C):
  all byte-identical, all within the d3dhip route's run-to-run spread (+-0.02 ms); nothing clearly faster.
- **Kept (lane B): d3dhip K by default on RDNA4** in the fast set (`D4R_D3DHIP_K` default 2; `0` keeps DXIL;
  PreferAccuracy keeps DXIL, byte-identical to before). bench.py (3 rounds C X X C): dx-K-1440 1.371 -> 1.297
  (-5.40%), dx-K-4k 2.799 -> 2.744 (-1.95%), dx-K-q1440 1.406 -> 1.331 (-5.32%), dx-K-1440-rgb10 1.374 -> 1.304
  (-5.11%); candidate spreads up to 2.4% (the cross-queue handoff is noisier, p99 a little higher). LDR K 1.318 ->
  1.238, 55.5 dB against DXIL; HDR 57.2 dB, finite, same mean/std. The Cyberpunk check is blocked (BLOCKERS:
  release installs that windows-game.ps1 refuses). The HIP kernels are built by our LLVM, so AMD's Cyberpunk D3D12
  application profile (the half-accumulation hazard) cannot reach them, but the in-game check is still owed.
- **Kept (lane B): K on vkhip in the native Vulkan frontend, with scratch on gfx12.** The pipeline-binary injection
  now sets the PAL stage metadata's `.scratch_en` / `.scratch_memory_size` from the kernel descriptor on gfx12
  (architected flat scratch; `D4R_VKHIP_SCRATCH=0` refuses as before; gfx11 still refused) instead of refusing the
  four spilling K layers, and the native frontend records K's front, vkhip network and back (the uncommitted wiring
  from earlier). bench.py (3 rounds): vk-K-1440 1.652 -> 1.107 (-32.97%), vk-K-4k 2.938 -> 2.392 (-18.57%),
  dx-K-1440 identical. Output against the Vulkan network: pan scene 65.7 dB (truth PSNR 29.84 dB both), static
  107 dB, LDR 61.5 dB; finite, same mean/std. vk M, L and RR F byte-identical.
- **vkhip K at 4K was nondeterministic** (found by bench.py's hash check: two control hashes on vk-K-4k). 600-frame
  runs at 1920x1080 -> 3840x2160: 15-25% diverge (67 dB from the usual output, all over the frame: one early glitch
  spread by the history); 1440p 16/16 stable; the Vulkan network route 12/12 and d3dhip with the same kernels 12/12
  stable. Not scratch: LLPC's own metadata uses bytes per lane too (`vk_pipeline_stats` `VKSTATS_ELF` + a msgpack
  reader, `C:\d4r-hc\tools\palmeta.py`), and 2x / 4x / 32x the scratch size still diverged (4/12 at 2x). Not the
  barriers (MEMORY_READ/WRITE after every dispatch: 2/12), not `-mcumode` (enc0/dec0 without it: 3/16). **The
  trimmed grids**: `D4R_ENGINE_K_TRIM=0` was stable 16/16 with the usual output's hash. d3dhip never trims. Fix:
  vkhip K launches the full grids on AMD's driver (RADV keeps trimming): 32/32 stable; bench vk-K-1440 +0.62%,
  vk-K-4k -0.29% (noise), identical. Why trimming races is not understood: the trimmed windows' tokens are not read by
  the rule the trimming uses, so some HIP layer may read them after all (a padded window's halo) and pick up whatever
  another dispatch left there.
- **The vkhip K race is not the trimming.** The Windows-flag K kernels (below) diverged again at 4K with the full
  grids (enc0, enc2 and dec0 variants each alone: 1-2 of 12 runs); the unchanged kernels had just been lucky (0/32).
  vkhip M at 4K (no scratch): 12/12 stable; d3dhip K with the same kernels: 12/12 stable (both flag sets). So the race
  goes with the spilling layers on the pipeline-binary path. **Reverted to opt-in**: gfx12 scratch through pipeline
  binaries only with `D4R_VKHIP_SCRATCH=1` (K's Vulkan route is back on the Vulkan network, byte-identical to before
  cdc0787, vk-K-4k 2.922 against 2.916), and the trim change of 2291ccc is reverted (it only lowered the rate). The
  opt-in route keeps its speed (1.105 ms at 1440p). Spill-free gfx12 K layers are what would make it safe: a kernel
  change (register pressure in pwin_layer.h / pwin_pos.h) for a later iteration.
- **Found the K race: a missing barrier in `pos_core`** (kernels/k/pwin_pos.h, enc0 and dec0). In the default path
  (no `POS_VSHARE`), every wave computes V for each head from the `hb` rows of all 64 tokens; after the head loop it
  rewrites its own `hb` rows (residual -> MLP input) with no barrier between, so a wave that finishes its heads first
  overwrites rows another wave is still reading. `pwin_pos_recompute.h` has exactly this barrier ("All attention
  readers finish before the shared input rows are reused"); `pwin_layer.h` reads only its own rows or syncs per head.
  How it showed: the Windows-flag kernels diverged through d3dhip too (dx-K-q1440: 2 of 6 bench runs, then 1 of 40
  interleaved runs; control 0 of 68), and later the *control* (the sources' gfx12 flags, the committed d3dhip default)
  diverged once in 6 bench runs. Through vkhip at 4K (600 frames, `D4R_VKHIP_SCRATCH=1`) the unfixed kernels diverged
  in 2 of 24; with the barrier, **64 of 64 identical**, the same hash as the race-free runs. The scratch through
  pipeline binaries was innocent; the spills just skew the waves.
- Fix: `POS_HB_SYNC` (barrier plus a `d4r_pos_hb_sync` marker global), set for gfx1201 and gfx12 enc0/dec0 in
  kernels/windows-flags.txt (the shared flag lines, Linux and gfx11 compile unchanged; with the macro unset the
  preprocessor output is identical). Code of the nine other layers unchanged (objdump). enc0 scratch 132 -> 108 B.
  vkhip: gfx12 scratch back on by default (`D4R_VKHIP_SCRATCH=0` refuses); vkhip_net refuses gfx12 enc0/dec0 without
  the marker ("predates the gfx12 cross-wave barrier"), so old packages stay on the Vulkan network (checked: 1.654 ms,
  network on Vulkan) and new ones take vkhip (1.084 ms at 720p -> 1440p).
- d3dhip with the Windows-flag + barrier kernels (bench, 3 rounds): dx-K-1440 1.304 -> 1.285 (-1.48%), dx-K-4k 2.743
  -> 2.693 (-1.81%), dx-K-q1440 1.335 -> 1.306 (-2.17%), rgb10 -1.21%; candidate single-hashed everywhere.
- **Kept: the barrier, the Windows flag file, vkhip K by default again on gfx12.** Full matrix (3 rounds) against
  7c029f0: vk-K-1440 1.653 -> 1.085 (-34.36%), vk-K-4k 2.955 -> 2.378 (-19.53%) (lane B, the route of cdc0787 whose
  output checks stand: the fixed kernels give the race-free hash), dx-K-1440 -1.38%, dx-K-4k -1.46%, dx-K-q1440 -1.51%,
  dx-K-1440-rgb10 -1.96% (identical); all other cases within noise and identical; every candidate side single-hashed.
  Score 2.654 -> 2.557 (d3d12 2.499 -> 2.489, vulkan 2.819 -> 2.628). Local packages models\k and k-ldr now hold the
  kernels/build.sh k set built on Windows (k-gfx1201-sync2).
- Disk: bench.py kept every run's raw output (30-130 MB) in its work folder; 75 GB filled C: and broke a matrix run.
  It now deletes them after hashing (`BENCH_KEEP_OUTPUT=1` keeps them); the old work folders were removed.
- **D3D12 M on d3dhip, re-measured** (rt-cand13): 1.70 against DXIL 1.65 at 720p -> 1440p, 3.44 against 3.49 at 4K.
  Per-node HIP timing (a local bridge hack, `debugPhaseMicros`): K's isolated graph is 593 us, the same as vkhip's
  network, so d3dhip K loses only its ~0.12 ms handoff; M's is 956 us against vkhip's ~0.80 ms for the same code
  objects. The difference: vkhip chains M's ten layers through per-block flags (`d4r_dataflow`), while HIP put a full
  barrier between them. (Note: one.sh needs numeric presets for M/L too, 13/12; a letter silently runs K.)
- **Kept (lane A): the M chain in hip_net.cpp on Windows.** It copies vkhip's flag layout and `r69`-`r72` wiring. The
  consumers launch with `hipExtModuleLaunchKernel(..., hipExtAnyOrderLaunch)`, the flags are cleared each
  evaluation, and the chained nodes launch directly instead of as a graph (`D4R_HIP_M_CHAIN=0` keeps the barriers).
  The isolated graph goes from 956 to 787 us. Side matrix (`matrix-hip.json`: the dx-M/L cases without `D4R_DX_NET=dxil`, 3 rounds),
  all identical: dx-M-1440 -9.19%, dx-M-4k -1.75%, dx-M-720to4k -5.12%, dx-M-q1440 -2.48%, rgb10 -9.62%, dx-L-1440
  -4.74%, dx-L-4k -1.07%, dx-L-rgb10 -4.98%. Deterministic: 24 of 24 600-frame runs at 4K and at 1440p. The main
  matrix pins D3D12 M/L on DXIL (installed packages have no HIP layers), so its score does not move: dx-K and dx-M
  (DXIL) unchanged and identical. d3dhip M at 1440p is now ahead of DXIL (1.534 against 1.65).
- **Tried, rejected: a barrier-free K chain with per-dispatch completion counters.** Bound first (throwaway bridge,
  `hipExtAnyOrderLaunch` on chosen K nodes, wrong output): no barriers at all 602 -> 531 us isolated at 720p ->
  1440p (1196 -> 1079 at 4K), end-to-end 1.294 -> 1.231; only the deep part (nodes 3-11: enc3, enc4, dec5's phases,
  dec4, dec3, dec2) 550 us; only the enc0-2 / dec2-0 joins 590; only dec5's internal phases 594. Then the real thing:
  `PWIN_CHAIN` (a guard object at every K entry: wait until the previous dispatch's counter reaches its block count,
  count this block at exit; pointers in PwinParams' unused tail; `+FLAGS` glob lines in windows-flags.txt). Output
  byte-identical, but 643 us against 638 unchained. Worse, the guard code alone made the kernels slower with the
  chain off (595 -> 638 us). So the saving in the bound came from consecutive layers actually overlapping, not from
  relaunch latency; only per-block dataflow (as M's `SWIN_DATAFLOW`) can get it, and the deep layers' phase kernels
  with compile-time grids make that a large kernel project. Reverted.
- **d3dhip handoff (~0.12 ms on K, also on M/L)**: K's isolated HIP network matches vkhip's, so the handoff is the
  whole d3dhip overhead. It is two cross-API fence waits (D3D12 front -> HIP, HIP -> game queue). dxdiag reports
  "Hardware Scheduling: Enabled:True" with "Block List: DISABLE_HWSCH". If the OS resolves these waits on the CPU,
  2 x ~50-60 us fits. Scheduling settings are off limits, so not pursued; no code-side lever found.
- **RR F enc0 / dec0_1 as HIP**: the vkhip F route runs 14 stages as HIP but enc0 and dec0_1 (the two largest on
  D3D12, 0.84 / 0.95 ms) stay SPIR-V: they are translated-PTX shaders (`*.generated.comp`, 19.6k / 12.2k lines)
  with no `_m` source, and glsl2hip stops at enc0's `sampler2D` (texture sampling, which the pipeline-binary HIP
  path has no binding for). Not a quick candidate. D3D12 RR F on d3dhip exists only in the replay tool (not the
  shim), and would save at most ~0.1-0.2 ms of network minus the handoff: not pursued.
- **Tried, rejected: gfx1201 flag sweep of M's HIP layers** (vkhip M 720p -> 1440p, C X X C, 160 frames). The base
  flags reproduce the package's code exactly. Of 60 variants (the gfx1101 macros one at a time, cumode, wave priority,
  the memory-clause scheduler, each layer's gfx1101 line), 38 compile to the base's code (the SWIN_DATAFLOW /
  DIRECT_E4M3 path ignores those macros). The other 22: all identical, all within +-0.35%. The four best singles
  together (enc1 memory-clause, enc2 half-bpermute, tube both, dec1 cumode): 1.4152 -> 1.4068 (-0.59%), below the 1%
  bar.
- **Tried, rejected: steering LLPC on L's front stages.** Vulkan L spends ~1.09 ms in `enc0_l_planes_llpc.spv` /
  `dec0_l_planes_llpc.spv` (D3D12: 0.86). As the engine creates them (32-wide subgroups, required) LLPC uses 116 /
  109 VGPRs. Without the requirement it builds wave64 at 31 / 21 VGPRs, but `layer_m.comp` assumes 32-lane waves
  (`id & 31`, `id >> 5`, shuffles by 16), so that is not an option. spirv-opt variants (`-O --loop-unroll`, `-O -O`,
  `--loop-unroll-partial=2`, `--scalar-replacement=0`) give the same module as `-O`; `-Os` the same registers and LDS.
- Stage wave sizes on gfx1201 (outputs identical): K's stages as wave32 1.08 -> 1.16 ms (720p -> 1440p), 2.34 ->
  2.49 (4K); M's 1.42 -> 1.48, L's 2.23 -> 2.30. Wave64, the default, stays. d3dhip CPU handoff
  (`D4R_D3DHIP_SYNC=cpu`) against the GPU fence: K 1.35 against 1.28, M 1.60 against 1.53.
- **Stopped at the plateau condition** (10 iterations since ed503cc without a kept change, across >= 3
  opportunities); summary at the top of scoreboard.md. Game checks still owed (BLOCKERS).

### 2026-11-05: after the plateau stop (the stop was rejected: >5% items left untried)

- **K's output stage on Vulkan, ablations** (timing only, wrong output; vk-K-1440, 1.085 ms): the 12-tap filter
  removed 0.175 ms, the Catmull-Rom history 0.083, both 0.257. Inside the filter: the exps cost nothing measurable, the
  LDS reads nothing, the max-tap tracking 0.028 ms (2.6%). The filter is ~534 of the stage's 1546 VALU instructions
  (69 VGPRs either way), already packed f16. No byte-identical lever above ~0.03 ms: not pursued. The centre-only
  estimate (`D4R_GAUSSIAN_CENTER`) was dropped earlier for quality (compile_k.py), so it is not an option.
- **RR F's enc0 / dec0_1 on LLPC** (vk-RRF-1440, 3.77 ms): an empty enc0 saves 0.83 ms, an empty dec0_1 0.53 (36% of
  the case between them). enc0_llpc: 202 VGPRs, 10.7k instructions, no scratch; dec0_1_llpc: 189 VGPRs, 9.1k. Of
  enc0's instructions ~4.4k are the FP8 conversions' guards: `rr_exact.glsl`'s `FINITE` (infinity -> NaN before
  `saturatedConvertEXT`) is RADV's pattern for one conversion; LLPC keeps a compare and a select per element, each
  select waiting on its compare's VCC (`s_wait_alu depctr_va_vcc`), and writes MODE.FP16_OVFL before every
  conversion. LLPC test shaders: `saturatedConvertEXT` without FINITE is worse (clamp, class test, select per
  element); a plain conversion is the mode write and the conversion only; `clamp(v, +-448)` + plain conversion is one
  `v_med3` per element more. No LLPC form keeps a NaN's code more cheaply than FINITE.
  - Plain conversions everywhere (ablation): 3.77 -> 3.43 ms, output different (overflow becomes NaN).
  - `clamp` + plain conversion at every site: 3.53 ms, output different. Bisected: only `Q8(Nb, rv)` (the residual
    r = x + attention in dec0_1, KIND 5) changes the images, so r is not always finite there. ACT8, Q8 of the
    attention's f32 sums (q, k, v, o) and enc0's input are identical.
  - Kept: `RR_LLPC_SAT` (rr_exact.glsl `SAT8V`), clamp + plain conversion for the f32 sums of FP8 products; the
    residual and the tail (r + MLP) keep the guarded form (`Q8G`). compile_rr2.py compiles `<stage>_llpc.spv` with it
    on Windows hosts (`D4R_RR_LLPC_SAT`, default 1 on Windows, 0 elsewhere). With the define off the rebuilt model is
    byte-identical to HEAD's in all 99 files compile_rr2.py writes; on, only enc0_llpc.spv and dec0_1_llpc.spv change.
    The preprocessed sources the D3D12 and HIP builds use differ only in whitespace (dec0_0's glsl2hip output too).
    For finite values the conversion is the same (nearest even, everything above 448 saturates to 448). A NaN
    accumulator now gives +-448 instead of the NaN code: the harness shows none at these sites, but a NaN from a game
    input would reach them; NVIDIA's network propagates NaN there.
  - Bench (bench.py, full matrix, 3 rounds C X X C, rt-cand14 against the same runtime with the two rebuilt files):
    vk-RRF-1440 3.781 -> 3.561 (-5.82%, spread 0.82%), vk-RRF-4k 8.269 -> 7.755 (-6.21%, spread 0.46%); every
    case identical, nothing else outside its spread (worst vk-L-4k +0.18%). Scores D3D12 2.484 / 2.485, Vulkan
    2.620 -> 2.584. Lane A on the harness; the NaN case above is the only numerical difference.
- **Preset L's front stages on LLPC, the same conversions** (`layer_m.comp` `SAT2_` / `SATF2_`, enc0_l_planes_llpc /
  dec0_l_planes_llpc, vk-L-1440 2.245 ms). `M_LLPC_SAT`: enc0 4920 -> 4189 instructions, dec0 3899 -> 3386.
  - Every conversion clamped: 2.245 -> 2.155 ms (-4.0%), but the images change widely (8 of 29 MB of the output
    frame), deterministically. Each site group alone (`SAT2_`; attention sums `MK8_F8F`; GELU; ReLU; softmax
    probabilities; normalised tokens `H1N`) is identical. Cause: LLPC writes MODE.FP16_OVFL before every FP8
    conversion (1 for a saturating one, 0 for a plain one) and never restores it, so the binary16 arithmetic that
    follows saturates or overflows depending on the last conversion before it. The base dec0 runs all of it with
    FP16_OVFL set; with every conversion plain it never is. `saturatedConvertEXT(clamp(v))` does not help (LLPC keeps
    its clamp, class test and select).
  - Keeping one group guarded: the attention sums or the normalised tokens give identical images (2.220 -> 2.169 /
    2.240 -> 2.171 in single runs); GELU, ReLU or the softmax group do not. Kept: the normalised tokens always guarded
    (`SATN2_`, which are also NaN by design where a channel is infinite), everything else clamped under
    `M_LLPC_SAT`; compile_m.py builds the two `_planes_llpc.spv` with it on Windows hosts (`D4R_M_LLPC_SAT`). The
    non-planes `_llpc` modules keep the old form: on this driver the runtime never reaches them (without the planes
    matrix modules it takes the dot2 planes stages, 5.16 ms), so they cannot be tested here. Full compile_m.py
    rebuilds of M and L: M's files all identical, L's only the two modules (and model.json's hashes of them; its
    hsaco hashes differ because kernels/m-vkhip-gfx1201 was rebuilt at 02:42, after the installed models).
  - Caveat for this and for RR F's change above: identity holds where no binary16 operation overflows under a
    different FP16_OVFL state than before. The mode sequence moved in both (base dec0_l: 128 writes of 1; now
    16 x 0, 16 x 1, 64 x 0, 16 x 1, 16 x 0); the base's own sequence is a compiler artefact, not a design choice,
    and every bench case is identical. Content with binary16 overflow in those stages could differ.
  - Bench (Vulkan cases, 3 rounds C X X C; control = the RR F commit's runtime, candidate = the two rebuilt L
    modules): vk-L-1440 2.225 -> 2.181 (-1.97%, spread 1.33%), vk-L-4k 5.028 -> 4.886 (-2.82%, spread 0.72%), every
    case identical, the others within their spreads. Vulkan score 2.574 -> 2.561. D3D12 never loads these modules.
- **Tried, rejected: RR F's gather pass (enc0g) on LLPC**: an empty enc0g saves 0.40 ms of vk-RRF-1440's 3.53 (11%). 8.6k
  instructions, 293 branches, 139 mode writes: ptx2rr.py's `h2e4m3_hw` (`isnan(h) ? 0x7f : convert(clamp(h))`) is an
  exec-mask branch per element on LLPC (86 `v_cmpx_o_f16` + `s_cbranch_execz`), one conversion per element. Under
  `RR_LLPC_SAT` `f16x2_to_e4m3x2` converts both halves in one instruction and selects 0x7f for a NaN half afterwards:
  the same codes for every input, NaN included. 7.7k instructions, 207 branches, 45 conversions. compile_rr2.py
  writes `enc0g_llpc.spv` with it on Windows hosts (the runtime loads any stage's `_llpc.spv` on that driver). With the
  define off every .spv is identical to the previous build; the `*.generated.comp` texts carry the new helper, and
  their preprocessed text (what the D3D12 build reads) is unchanged apart from whitespace. enc0_llpc / dec0_1_llpc do
  not change (their few conversions of this kind are dead code there). Single runs: 3.539 -> 3.502 ms (-1.0%),
  identical.
  Bench (Vulkan cases, 3 rounds): vk-RRF-1440 3.547 -> 3.513 (-0.96%, spread 1.36%), vk-RRF-4k 7.747 -> 7.700
  (-0.60%), identical: under the 1% bar. Reverted.
- **Kept: RR F's gather pass (enc0g) on D3D12, hardware FP8 encode** (dx-RRF-1440, 4.09 ms). An empty enc0g saves
  0.47 ms; a trivial encoder (wrong output) 0.12 ms. Making the software codec branch-free (86 exec-mask branches
  gone, 8271 -> 7643 instructions) gave nothing (4.09 -> 4.11, identical). `rr2_pixel_opt._packed_encode` now emits
  `rrE4x2W` where the wave runs uniformly (main's body or the wave-uniform `if (rr2_valid)`): both halves clamped to
  +-448 and one AGS conversion (lane-local `v_cvt_pk_fp8_f32`), NaN halves selected back to 0x7f, so every input
  keeps its code. 53 of enc0g's 54 sites; 6493 instructions. vkd3d keeps its text (`#define rrE4x2W rrE4x2`; the
  preprocessed enc0g is identical). Full compile_rr_dxil.py rebuild: only enc0g.dxil changes (other .hlsl differ in
  blank lines only, their DXIL identical). Interleaved single runs (C X, 160 frames): 1440p 4.090/4.018,
  4.092/4.022, 4.096/4.033 (-1.6%); 4K 9.040 -> 8.888 (-1.7%); identical every time. Bench (dx cases, 3 rounds):
  dx-RRF-1440 4.122 -> 4.061 (-1.50%, spread 0.15%), dx-RRF-4k 9.083 -> 8.942 (-1.55%, spread 0.36%), all identical,
  the others within their spreads; D3D12 score 2.485 -> 2.480.
- **D3D12 RR F, where the rest goes** (empty-shader ablations on 0f61b35's base, dx-RRF-1440 4.034 ms, single runs):
  enc0 -0.66, post -0.56, dec0_0 -0.48, dec0_1 -0.47 ms (gather -0.40 before the change above). enc0's FP8
  conversions are already `v_maxmin` + `v_cvt_pk_fp8_f32` (640 / 320 of 4843 instructions, 215 VGPRs, 7 waves); dec0_1's
  selects (~190) are lane-shuffle selects around `v_permlane16_var`, not conversion guards. Per stage D3D12 is now close
  to the Vulkan route (enc0 ~0.6, dec0_1 ~0.45 on LLPC); the Vulkan network's remaining ~0.5 ms lead is its HIP stages,
  which the journal's d3dhip estimate (<= 0.1-0.2 ms after the handoff) already covers. No further cheap lever found.
- **Tried, rejected: RR F's network on d3dhip with the GPU-fence handoff.** Per-stage stamps (synthetic 720p -> 1440p
  case, `C:\d4r-hc\inputs\rr-syn`): F's 14 HIP stages take 1.61 ms on vkhip (Vulkan replay, `D4R_ENGINE_VKHIP=1
  D4R_ENGINE_RR_STAGE_STAMPS=1`) against 2.05 ms for the same stages as DXIL on D3D12, spread over every stage (enc4 39
  against 74 us, dec1 385 against 455, dec0_0 349 against ~460). Through the HIP runtime on D3D12 `HipNetworkRr`
  measured 2.08-2.21 ms, but its timed region held 14 synchronous parameter uploads: without them 1.63-1.66 ms.
  Prototype (reverted): `HipNetworkRr::useFence` / `launchAfter` (one asynchronous upload of all parameter blocks from a
  pinned ring, then the 14 launches between a wait on and a signal of a shared D3D12 fence) and a replay mode that
  records front and back up front and orders them with the fence. End to end 4.13-4.14 ms against DXIL's 3.87 (two
  runs each, 120 frames): the network's 0.4 ms gain is eaten by about 0.6 ms of cross-API handoff (the two fence
  waits; HAGS is block-listed here, so they may resolve on the CPU, and scheduling settings are off limits). Also not
  byte-identical to the DXIL network. The remaining DXIL-vs-HIP gap is per-stage code generation.
- **D3D12 RR F's phase split** (`D4R_RR2_SPLIT_WINDOWS`, default 48: levels with that many windows or fewer run as
  four phase dispatches): 0 / 16 / 24 / 48 / 100 give 4.060 / 4.052 / 4.035 / 4.032 / 4.027 ms (single runs, all
  identical): flat, no lever.
- **Why F's DXIL stages trail their HIP builds** (enc4: 74 against 39 us): RGA / llvm-objdump of enc4_m.dxil against
  rr2_enc4.hsaco: 256 VGPRs against 237, 3436 against 2223 static instructions. The HIP kernel sets the saturating FP8
  mode once and converts with `v_cvt_pk_fp8_f32` alone; the DXIL needs a `v_maxmin` clamp per element (264), because
  HLSL cannot set MODE and the driver's saturating AGS conversion is slower still (compare + select per element).
  The rest is address arithmetic (383 `v_add_nc_u32`) and 2x the unrolled WMMA count. That is AMD's D3D12 compiler,
  not a source-level lever.
- **RR F's enc0 / dec0_1 as vkhip HIP kernels, scoped (not built).** The Vulkan modules come from the hybrid
  `native-work/<stage>/<stage>_m.comp`, not the 19.6k-line translation. enc0's hybrid touches no texture, image or extra
  buffer in its body (declarations and an unused `fetch0` only): stripped of those, with `rr2_xf` passed to
  `rr2_block` and `gl_NumWorkGroups` taken from the parameter block (words 0 / 1 / 20, as the shader's `rr2_gx`),
  glsl2hip translates it, but its translated-PTX parts need GLSL that `kernels/rr/glsl_hip.h` lacks (`hf` literals,
  `subgroupBarrier` / `subgroupBallot`, `unpackHalf2x16` / `packHalf2x16`, `mix`, `roundEven`, `findMSB`, `frexp`,
  `u16vec2`, `ivec4`, float16 accumulator casts, ~30 kinds), and vkhip's F loader takes stages 1-14 only. Estimated
  gain: LLPC ran the other 14 stages ~33% slower than their HIP builds; enc0 ~0.45 ms -> ~0.30, about 4% of vk-RRF-1440,
  under the 5% bar. dec0_1's hybrid stores images (`sust_p4` / `sust_b4`) in its body, so it needs image descriptors in
  vkhip's F kernel ABI (D/E have them through VK_EXT_descriptor_buffer; F's ABI is {param, weights, arena}): with
  enc0g, post, down and pooled that is the multi-day project the summary lists.
- **Kept: RR F's enc0 on vkhip (Windows).** Built after all; most of the ~30 "missing" GLSL kinds sat in functions
  main never reaches. `kernels/rr/enc0_hip_prep.py`:
  - strips the bindings and accessors;
  - passes `rr2_xf` as a parameter;
  - takes the grid from the parameter block (`gl_NumWorkGroups.z` = 1);
  - prunes unreachable functions (79 -> 23);
  - rewrites `hf` literals, the `spirv_instruction` NMin, the `Q1023` table, `vec4(...)`, accumulator casts and one
    division.
  `kernels/rr/glsl_hip_enc0.h` (`glsl2hip.py --include=`) supplies the rest. One trap: `float(qx[wv][m][i])` on a
  non-const FP8 operand went through `Ref::operator float`, whose `floate4m3_t(*this)` picks the float constructor
  again. That is an out-of-line recursive call: 16 bytes of scratch and 58 SGPRs. Reading it through the const
  accessor (`glslF8f`) gives 0 scratch, 226 VGPRs, 20 SGPRs. The F loader, the replay and the shim now take stage 0.
  `build_vkhip_f.sh` builds it only on MSYS (Linux/RADV unchanged). Rebuilding all 15 code objects from scratch
  matches the tested ones in disassembly and notes. Bench (`rt-vc` vs `rt-ve`, same new shim; the candidate adds
  `hip/rr2_enc0.hsaco`), 3 rounds:
  - vk-RRF-1440 3.521 -> 3.412 (-3.09%, spread 0.73%);
  - vk-RRF-4k 7.731 -> 7.520 (-2.74%, spread 0.41%);
  - output byte-identical; Vulkan score 5.218 -> 5.066 over the RRF cases.
- enc0's `RR2_WAVES` 6 against 5: 3.425 against 3.429 ms (three ABAB pairs, identical output): flat, so 5 stays. 0 / 4 / 8
  spill (32 bytes of scratch).
- **Owner, 2026-11-05: byte-identical output is not a requirement.** From now on, numerics-changing levers are taken
  when they are faster and their quality holds (PSNR / max-diff against the current output, recorded here), not only
  lane A ones. Levers dropped partly for not being identical get a second look.
- **Tried, rejected (lane B): K's D3D12 output stage in f32.** AMD's DXIL compiler scalarises its half vectors anyway,
  so the scratch variant turned `float16_t` / `f16vec*` into f32 (bit casts through `f16tof32` / `f32tof16`):
  - RGA: 2112 against 2155 VALU, 107 against 10 conversions, 118 against 107 VGPRs, LDS 7.9 against 12.5 KB.
  - dx-K-1440: 1.327 -> 1.304 ms (-1.7%, three ABAB pairs).
  - The output moves 28.2 dB from the base: 30% of values change by more than 1e-3, max 0.97, finite.
  As output_k.comp's comments say, the reference filters in half precision: its sample positions sit on half
  rounding ties, and the recurrent history spreads any change over the frame. An f32 filter is another algorithm,
  not a rounding nuance. Not worth 1.7%.
- **RR F's dec0_1 as a vkhip HIP kernel: built and measured, parked.** Patch kept outside the repo
  (`C:\d4r-hc\tmp\d1hip\dec0_1-vkhip.patch`). What it took:
  - The hybrid prep (generalised to `rr2_hybrid_prep.py`) turns the four storage images (176 rgba8_snorm, 184 / 192
    rgba8, 200 rgba16f) into a binding-3 descriptor table.
  - glsl2hip gets `GLSL_IMAGES`: a fourth kernel argument and stores through `llvm.amdgcn.image.store.2d`, with the
    hardware's bounds check standing in for the shader's. Module-scope private arrays (`rr2_r16` / `rr2_m16`) become
    kernel locals, and their users lambdas.
  - The F loader writes the four descriptors (vkGetDescriptorEXT, `RStageResources::surfaceF`) after the arguments.
  Results:
  - Spill-free at `RR2_WAVES=6` (211 VGPRs). Replay stage stamps (720p -> 1440p synthetic): 421 us on LLPC against
    366-370 (WAVES 5: 390; 7 spills 8 B; rolled none 399; WGP mode 406). About -52 us, ~1.5% of vk-RRF-1440.
  - Lane B: the 8-bit surfaces differ by one LSB in <= 1% of values and kc by <= 0.016; the output settles at
    52.5 dB against the LLPC route over 8 frames, finite, same mean.
  Parked because the descriptors need VK_EXT_descriptor_buffer. The Vulkan frontend asks games only for cooperative
  matrix, float8, pipeline binary and maintenance5, so neither vulkan_dlss_harness nor a game has it. Asking every
  AMD Vulkan game for another device extension (and its feature bit, which Streamline-style games do not pass) is
  not worth 1.5% without a game check. An arena output plus a Vulkan store pass would cost about what it saves
  (~18 MB written and read). It becomes worth taking if the frontend ever gets descriptor_buffer for another reason.
- RR F's output passes on Vulkan (replay, 720p -> 1440p): post ~0.46 ms in three tile groups, down ~0.10, pooled
  0.045 (`D4R_ENGINE_RR_SKIP` ablations).
  - post on LLPC: 82 VGPRs, wave64, about 2700 instructions per thread (206 v_mul_f32, 158 v_add_f32, 154 v_fmac_f32,
    122 v_pk_fma_f16, 44 image_sample_lz, 52 branches). Over the ~2M threads that is VALU throughput for 0.46 ms.
  - `spirv-opt -O` variants (`<stage>_llpc.spv`) of post / down / pooled / downp: 542 -> 528 us (-0.4% of the case).
    Not kept.
  - post as wave32 (its shared scratch is sized for 32-wide subgroups): identical output but +20 us per group.
    Rejected.
- **RR F's dec0_1 on vkhip without descriptor_buffer: kept.** The parked patch above, with the descriptors coming
  from an ordinary descriptor set instead of vkGetDescriptorEXT. LLPC addresses a set's table as a user SGPR holding
  the low dword, with the high dword taken from `s_getpc_b64` sign-extended from 16 bits (seen in post's ISA). So:
  - A second donor, `donor_images.comp`, declares set 0 as four rgba8 storage images. AMD's driver puts that set's
    table in one more API user-data entry next to the push constant.
  - The HIP kernel enables the dispatch-id SGPRs (`llvm.amdgcn.dispatch.id`), and `palBinary` maps the table entry to
    s2 (`Kernel::table`: gfx12, kernarg + dispatch id, 4 user SGPRs). `glsl_hip.h` `glslImageTable` rebuilds the
    address as LLPC does. The kernarg goes back to 24 bytes.
  - The code-object parser accepts a bare gfx12 `s_getpc_b64; s_sext_i32_i16` with no add pair. LLVM bundles every
    PC-relative address, so a bare one cannot be a global's.
  - The F loader makes one set of `surfaceF` (GENERAL) and a layout of the set plus the 8-byte push, and binds it in
    recordStage. The engine rebinds its own set on every dispatch.
  Checks:
  - The replay output is byte-identical to the descriptor_buffer build, all 8 frames and every surface, so the
    driver's table puts binding k at 32 k bytes.
  - Against LLPC, the replay output is 64 dB on frame 0 and 53-56 dB after. Correction to the entry above: the
    recurrent 8-bit surfaces (rec / ka / kb) do diverge after frame 0, with 35-80% of values off by more than one
    LSB. The output does not drift.
  - Harness, candidate against control after 160 pan frames: 49 dB, finite, same means. After 120 still frames:
    59.4 dB. Candidate runs are deterministic (one hash over 6 runs).
  Timing, interleaved (bench `C:\d4r-hc\bench\d1set.json`, 3 rounds; rt-ve control, rt-vd candidate, same shim):
  - vk-RRF-1440: 3.418 -> 3.359 ms (-1.73%, spread 0.8%).
  - vk-RRF-4k: 7.516 -> 7.378 ms (-1.83%, spread 0.81%).
  - Replay: 3.39 -> 3.33 ms per frame.
  Housekeeping: C: ran out of space mid-replay (14 MB free; the climb's folder is 30 GB of 954 GB). A reference run
  wrote empty files. I deleted my own partial outputs and the rejected post-wave32 outputs (`tmp/rro_t`,
  `tmp/rro_l`, `tmp/rrout_rrp`) and reran.
- Vulkan RR F per stage after ffde45b (replay stamps, 720p -> 1440p synthetic, us). A temporary stamp after the
  gather (not committed) split the first column:
  - exposure + gather 255, enc0 (HIP) 430, enc1 234, enc2 115, enc3 59, enc4 39, enc5 29.
  - dec4 44 + 35, dec3 54 + 48, dec2 113 + 102, dec1 200 + 181, dec0_0 353, dec0_1 (HIP) 367.
  - post in three groups 153 / 195 / 195, pooled 45.
  post is per-pixel f32 filtering (5-tap history and the like), and its MMA helpers are not called from main, so
  `D4R_MMA_PACKED` does not apply. The RR F numerics are already at the most relaxed level (D4R_RR_RELAXED=3).
- **Tried again, rejected (lane B): the gather pass (enc0g) on LLPC with one FP8 conversion per pair and no NaN
  branch.** Under `RR_LLPC_SAT`, ptx2rr.py's `f16x2_to_e4m3x2` clamps the pair to +-448 and converts it once (a NaN
  half gives +-448, or 0 with relu, instead of 0x7f). compile_rr2.py writes `enc0g_llpc.spv` with it:
  - Every other file the build writes is byte-identical. The preprocessed texts the D3D12 build and the HIP hybrids
    read are unchanged.
  - LLPC: 8996 -> 7682 instructions, 139 -> 47 mode writes, 322 -> 232 branches, 86 -> 95 VGPRs.
  - The remaining mode writes are FP16_OVFL=0 before every plain conversion. LLPC never sets the bit here, and GLSL
    cannot hoist them.
  - Replay: 3.34 -> 3.28 ms, byte-identical.
  - Bench (rt-vd against rt-vg2, 3 rounds): vk-RRF-1440 3.353 -> 3.310 (-1.27%, spread 0.81%), vk-RRF-4k
    7.375 -> 7.300 (-1.02%, spread 0.76%), identical. Every candidate run was below every control run, but under
    2x the spread on both cases. Reverted.
  Housekeeping: `models-rrg` / `models-fullg` already existed from the first try, so this one used `models-rrg2`,
  `models-fullg2` and `rt-vg2`. A failed `ln` left two links inside `models-rrg/rr-f` (`hip/hip`,
  `native-work/native-work`); I removed them.
- **Bound: RR F's HIP stages without barriers between them** (timing only, wrong output; local hack, not committed).
  With the 15 `step()` barriers between the 16 vkhip stages gone (the gather's and post's kept), the replay goes
  3.33 -> 2.98 ms (network 2.72 -> 2.34). That is the largest lever left on vk-RRF, but only an upper bound:
  dependent stages overlap there. K's per-dispatch counters got nothing from a similar bound (above), so the real
  thing has to be per-block dataflow like M's `SWIN_DATAFLOW`. Unlike M, RR F needs:
  - Write-after-read waits. The arena regions are reused within a frame (rr.txt pointers: region 1024 is written by
    enc2, dec1_0 and dec0_0 and read in between). A conservative rule: stage N waits until stage N-2 has fully
    completed (a counter), which by induction completes every earlier stage. It also waits for its stage N-1
    producer blocks (flags), and for all of stage N-1 wherever N writes a region N-1 reads.
  - Mirror-aware producer ranges. Edge windows read tokens mirrored up to 6 inward, outside M's [t0, t1] range. With
    M's formula, a block at x0 = -6 would not wait for the producer of token 6.
  - The level mapping per stage: merge for enc1-enc5 (KIND 1), expand plus a skip for dec*_0 (KIND 2), the same grid
    for dec*_1. The skip comes from stage <= N-2, so it is already complete.
  - Waits and signals in both kernel families, rr2_native_body.h and the glsl2hip hybrids (enc0, dec0_1).
  - Flags cleared every evaluation, as vkhip_net's M chain does.
  Not started: race-prone work that needs its own validation (repeated runs, byte-identical against the barrier
  build).

### 2026-11-05 (afternoon): d3dhip only (owner: focus on d3dhip K, M, L, RR F; numerics may change)

- Current d3dhip profiles, harness 1280x720 -> 2560x1440 (`D4R_PROFILE=1`, rt-cand14): K 1.36 ms (input 0.09,
  network + handoff 0.76, output 0.47-0.53); M 1.61 (input 0.11, network 0.97-1.01, expansion 0.08, reconstruction
  0.30-0.36, downsample 0.10); L 2.27-2.47 (input 0.49-0.54, network 0.93-0.96, expansion 0.35-0.42, reconstruction
  0.37-0.44, downsample 0.10); RR F on DXIL 4.0 (gather + enc0 0.82, network ~2.1, dec0 0.93, output 0.63).
- **Why the first d3dhip RR F prototype lost**: REngine's external-network front (runtime_rr2_d3d12.inc
  `recordFront`) dispatched every network stage in DXIL as well (`dispatchStages(0, R2Network)`), so the frame ran
  the network twice. Up to `R2Dec0B` instead: replay front 1.25 -> 0.78-0.82 ms, frame 3.72-3.80 against DXIL
  3.86-4.01 (74ae648, which also adds the per-parity HIP graphs and the shared-fence path). A shared arena alone
  (`D3D12_HEAP_FLAG_SHARED`) did not slow the DXIL stages.
- **Kept (lane B): RR F on d3dhip in the shim** (947afda): dx-RRF-1440 -6.11%, dx-RRF-4k -7.17% (numbers in the commit).
  Split per part (D4R_PROFILE): front ~0.95, external_network_wait ~2.0, back ~1.2 ms at 1440p (the profiler's own
  marks add a little). The harness has no D3D12 debug-layer switch; the smoke ran without it.
- GPU sharing between parallel work: `C:\d4r-hc\tools\gpulock.sh` (a directory lock) wraps every timed run;
  `C:\d4r-hc\tools\ab.sh` runs C X X C rounds of one.sh cases under it. In progress, each in its
  own worktree: RR F's enc0 inside the HIP section, L's two plane
  stages' DXIL, and K's output / M's reconstruction DXIL.
- The working tree still has another session's K input copies in game_d3d12.cpp (on by default, D4R_K_DIRECT_INPUTS=1
  turns them off). Shims built from this tree carry them, so K timings from such a shim are not comparable with
  committed builds.
- **Tried, rejected: a GPU-side d3dhip handoff (memory words instead of the shared fence)**, RR replay prototype
  (reverted; kernels and shader in `C:\d4r-hc\tmp\spin`). An empty HIP section (wait + signal, no network) costs
  ~140-157 us between the D3D12 front's end and the back's start; that is the handoff every d3dhip preset pays.
  - D3D12 -> HIP: the front ends with `WriteBufferImmediate` (MARKER_OUT) of a frame number into a shared buffer; a
    one-wave HIP kernel polls it with system-scope acquire loads. Works (HIP sees CP writes; output byte-identical),
    empty gap 140 -> 106 us, but with the real network no end-to-end gain (3 rounds: 3.716 against 3.714 ms).
  - HIP -> D3D12: a HIP kernel stores the frame number with a system-scope release; the back's first dispatch (one
    thread, `globallycoherent` atomic polls, a bounded loop) waits for it. It never sees the word before its ~100 ms
    limit, with the word in the shared device buffer and also with it in host memory (`hipHostRegister` +
    `OpenExistingHeapFromAddress`); the HIP work then runs once the D3D12 dispatch has ended. So HIP's queue does not
    run while the D3D12 queue executes that dispatch: the contexts are not scheduled concurrently here (HAGS is
    block-listed on this machine), and part of the handoff is that context switch. With scheduling settings off
    limits there is no lever left in the handoff mechanism; only fewer handoffs (none possible below two) or less
    work across them.
- **Bound: RR F's d3dhip network without barriers** (timing only, wrong output; local hack, reverted): the fourteen
  stages launched directly with `hipExtAnyOrderLaunch` instead of the graph, replay 720p -> 1440p, two rounds: network
  gap 1.80 -> 1.57 ms, frame 3.72 -> 3.49 (-6%). As on vkhip, only per-block dataflow (M's `SWIN_DATAFLOW` style, with
  the write-after-read and mirror-range rules listed above) could take part of it.
- d3dhip profiles at 1920x1080 -> 3840x2160 (rt-rrh, `D4R_K_DIRECT_INPUTS=1`): K 2.69 ms (input 0.20, network 1.33,
  output 1.11); M 3.39 (input 0.26, network 1.86, expansion 0.19, reconstruction 0.76, downsample 0.23); L 5.27 (input
  1.22, network 1.92, expansion 0.89, reconstruction 0.95, downsample 0.23); RR F 8.39 (front 2.05, network 3.66, back
  2.63). Against NVIDIA's M stages at that size (post 0.836, downsample 0.254, Swin 1.078) M's whole gap is the
  network (~1.72 ms without the handoff). Two more in progress: M's Swin HIP layers, RR F's D3D12 back stages.
- **Kept: RR F's encoder 0 in the d3dhip HIP section**: byte-identical, dx-RRF-1440
  -1.29%, dx-RRF-4k -1.82% in the harness (the replay showed -2.7%). Only packages with `hip/rr2_enc0.hsaco` take it
  (models-rre/rr-f here; models/rr-f lacks it). The replay's `hip N` figure for preset F is not meaningful (HIP events
  around the graph launch); use the D3D12 front / network / back split.
- **Kept: L's two d3dhip plane stages with two windows per wave** (a953312): `-DWPW=2` on
  `enc0_l_planes.dxil` / `dec0_l_planes.dxil` only; dx-L-1440 2.354 -> 2.317 ms, dx-L-4k 5.237 -> 5.154 (-1.59%
  each, tools/ab.sh 3 rounds), byte-identical. Per stage (D4R_PROFILE): input 490 -> 469 us, expansion 374 -> 348 at
  720p. Both stages are issue-bound (RGA: 1947 / 2555 instructions a wave, no spills; the FP8 packs need f32
  sources on gfx12, ~400 conversion instructions a wave). Rejected, all slower or equal: -O1, M_ACC32,
  PF/PFN prefetch, f32 embedding, binary16 MLP residual, MLP weight tiles staged in LDS (slower), removing the four
  group barriers (free already). A constant-address probe was 35% faster only because the compiler deleted half the
  program. Runtime with this package: `C:\d4r-hc\rt-lx` (rt-rrh plus the two files); rt-rrh stays the older control.
- **Tried, nothing kept: RR F's D3D12 back on d3dhip**.
  Per-pass timestamps of the back (720p / 1080p input): dec0_1 425 / 942 us, post 497 / 1157, down (12 / 16 tile
  passes) 135 / 323, pooled 11 / 22; back 1067 / 2445 us. RGA against LLPC: post 114 vs 82 VGPRs, 211 scalar
  `v_fma_f16` where LLPC has 122 `v_pk_fma_f16`, ~40% more ALU delay padding; dec0_1 192 VGPRs, 5426 instructions,
  twice its HIP sibling. Measured and rejected: post and dec0_1 at -O3 (neutral), post wave32 (497 -> 516 us,
  slower, as on Vulkan), dec0_1 wave64 (output 6.7 dB, wrong), other tile geometries, dispatch fixed cost (~0.9 us each, 22
  us in all), inter-group UAV barriers (~10 us). Post is ~84% issue-bound; removing its loads made it slower. The
  lever left is dec0_1 in HIP (it is one on vkhip, ffde45b).
- **Kept: K's D3D12 output stage with fewer instructions** (1f8d128).
  dx-K-1440 1.3615 -> 1.2615 ms (-7.34%), dx-K-4k 2.759 -> 2.537 (-8.05%);
  lane B (motion scene 43 dB after 200 frames, quality-scene truth metrics equal, game captures 65-68 dB). The stage
  is VALU-issue-bound: 57600 waves x ~3200 instructions / 256 SIMDs matches the measured 0.49 ms. Ablations (wrong
  output): 12 -> 4 filter taps -27.5%, history Catmull-Rom -> bilinear -23%, re-exposure -2.6%; LDS banking and the
  transcendentals are not the limit. AMD's D3D12 compiler emits no packed f16 or VOPD at SM 6.6-6.9 (probe shaders):
  that is the whole Vulkan 0.37 against D3D12 0.49 ms gap. Rejected: wave32 (+8.7%), a separate luma LDS plane (+10%),
  512-thread groups. What I changed in review:
  - **Build flags**: compile_k.py builds output_k with `-DD4R_NATIVE_HALF=1` too (the `rounding` list in
    `ldr_define`). My first rebuilds lacked it, and every comparison of them with the first patch's build came out ~3% slower
    than they were; three guard variants were wrongly rejected that way before I found it. Rebuild with all of
    compile_k's flags (`hlsl_build.py output_k.comp OUT -DD4R_NATIVE_HALF=1 -DD4R_FILTER_ACCUM_F32=1
    -DD4R_FILTER_F32=1 --wave 64`, D4R_DXC = the runtime's dxcoob 1.9.2609.5).
  - **The f32 filter can still underflow**: the first patch dropped the running maximum because "f32 sums don't
    underflow", but exp2 below ~-126 is 0 and 0/0 zeroes the pixel through the finiteness check (the black-speckle
    mechanism). The guard sits in that check's cold branch (the sub-pixel takes the current bilinear luma).
  - **The "bright" quad exchange stays in shared memory**: the first patch's shuffles were byte-identical only because
    neither the harness scenes nor five game captures (kcap 12739, 13181, 15078, 15518, 15955) have a quad of mixed
    brightness. Removing the exchange entirely is byte-identical on all of them too. `diff -rq` over the replay's
    output folders shows a difference in every case, from timings.csv; compare the .bin files only.
  M's reconstruction (post_m, 10x10, 1889 instructions, 88 VGPRs, 0.309 ms) is also issue-bound. Only algorithm
  changes (bilinear history, fewer taps) moved it; nothing kept (`M_AMD_POST_MATH` -1.3%, under the bar).
  The K target (0.649 ms) cannot come from this stage: input 0.09 + network ~0.73 is already 0.82 ms.
- **Kept: M/L's HIP Swin layers with paired weight loads**
  (`SWIN_TOK_WPAIR` + `-mcumode` in kernels/windows-flags.txt). dx-M
  -2.01% / -1.77%, dx-L -1.55% / -1.09% (1440p / 4K), byte-identical. Per layer at 1080p input (us): enc1 425, enc2
  250, tube x6 604, dec2 228, dec1 431; sum 1937 at 129 TFLOPS (33% of the 390 TFLOPS FP8 peak). Roofline on this
  card (microbenchmarks `peakfp8.hip`, `wload.hip`): WMMA alone 283-310 TFLOPS; with one 8-byte global load
  per WMMA 153; one 16-byte load per two WMMAs 200; LDS-staged 182. So the layers sit on the load-instruction
  ceiling: VGPR caps +16% / +73% (scratch), dropping the FP8 clamps nothing, GELU removed -5%, all operands from one
  address -20% (the load instruction, not the cache, costs). `SWIN_TOK_BUFFER_WEIGHTS` no gain.
  `SWIN_TOK_NO_LOAD_SYNC` is a trap: -20% end to end but 21 dB wrong after 100 frames, while a single frame's head
  can still look identical (the asm batch barrier keeps WMMAs below their loads). NVIDIA's ten layers run at ~226
  TFLOPS (1.078 ms). The next step is two windows per wave (N = 32 per weight operand): halves the loads again,
  +~64 VGPRs, occupancy 9 -> 6, a rewrite of swin_tok_core's token ownership. In review I reverted the patch's change
  to the `SWIN_TOK_WIDE_WEIGHTS` (gfx11 token) branch, which read operands that path never loads; L uses the same
  code objects and was measured here too. Package hip/ kernels = `kernels/build.sh m` with
  `D4R_GPU_ARCH=gfx1201 D4R_VKHIP_LAYERS=1 D4R_NATIVE_FP8=1` (ISA-identical to the shipped ones); hsaco files embed
  their source path, so compare `llvm-objdump -d` output, not bytes.
- **Tried, rejected: RR F's d3dhip network as a per-block dataflow chain**.
  Chained stages launched with `hipExtAnyOrderLaunch`; each block waits for the
  producer blocks of its own input rectangle (one 32-byte flag per block, a frame-generation word, so no clears),
  with the plan derived per frame from the stages' arena pointer words and geometry. A stage joins the chain only
  if it writes nothing its predecessor (or the chain's first stage) reads or writes, since regions are reused
  within a frame (region 1024: enc2, dec1_0, dec0_0). Mirror-aware producer ranges; at most three stages a chain.
  20 of 20 runs (8 frames x 15 repeats) byte-identical to the graph build. But: replay network 2211 -> 2191 us
  (-0.9%), harness -0.08%. The no-wait bound (wrong output) is -11.5% of the network, yet the isolated stages
  already sum to 2090 of ~2230 us: all fourteen barriers cost only ~110-180 us, and most of the bound came from
  overlapping stages that really depend on each other. Encoder chains: no gain, and about 1 run in 20 stalled
  9.5 ms (a 3807-block producer still has blocks unscheduled while consumer blocks spin in their slots; M's grids
  fit one dispatch, so M never hits this). A single fifteen-stage chain with an N-2 rule: no gain either.
  An earlier note had the graph build's output changing with HIP's allocation layout ("a stage reads past a
  buffer end"). On the committed code that does not reproduce: 1 MB blocks of 0xFF before every F weight buffer
  and after the parameter area leave all 8 replay frames byte-identical. That note most likely compared different
  code objects (an RR2_FLOW build against one without it).
- **Tried, rejected: L's input stage block as HIP on d3dhip.** L's D3D12 `enc0_l_planes` reads only buffers
  (the feature slots `featsL`, per 8x8 block 64 pixels x 32 FP8 bytes; weights) and writes the skip (channel-linear,
  token * 32 + channel) and the network's tokens in NGX's planes, so HIP can take it; the expansion
  (`dec0_l_planes`) writes four textures (feat, gates, mix, cov), which HIP cannot. ZLUDA's native tail
  (kernels/tex/enc0l_tail.hip: embedding, the C32 Swin block, skip, patch merge) has exactly those outputs and
  layouts. Standalone (C:\d4r-hc\tmp\lhip: a loader from the featsL layout into the tail's shared-memory layout, then
  `d4r_enc0l_tail`; random weights) on the RX 9070 XT: 416 us at the 1280x736 token grid, 921 us at 1920x1088 (188
  VGPRs, occupancy 8, no scratch; four waves 433 / 960, -mcumode 412 / 912). I first set that against the profile's
  whole input stage (469 / 1160 us) and expected -2.4% / -4.8%. That was the wrong comparison: the gather pass
  (enc0_m.comp L_FEATURES) stays on D3D12 either way, and the block alone is ~0.35 ms at 720p.
  Built anyway, to measure it: the kernel packaged with NGX's enc0 weights, HipNetworkDx owning a shared featsL / skipL
  and launching it ahead of the graph, MEngine skipping its dispatch (`D4R_HIP_L_ENC0`; patch and sources in
  `C:\d4r-hc\tmp\lhip\route`). In the harness (L 720p -> 1440p, D4R_PROFILE), the input stage went from ~0.50 to
  0.14 ms, but the network wait grew from ~0.87 to ~1.37 ms, and the frame was 2.373 against 2.273 ms. The output is
  finite but 31.5 dB from the D3D12 stage after 200 frames, unexplained. Reverted. D3D12's plane stage (WPW=2, RGA 1947
  instructions a wave) beats ZLUDA's NVIDIA-order tail here.
- **Tried, below the bar: RR F's d3dhip HIP stages with paired weight loads**.
  Isolated stage times at 720p input (us): enc0 460, dec0_0 372,
  enc1 240, dec1_0 213, dec1_1 187, enc2 121, dec2_0 115, dec2_1 104, enc3 61, dec3_0 55, dec3_1 49, dec4_0 48,
  enc4 42, dec4_1 37, enc5 29 (2123 in all; network 2280-2330). Unlike M's Swin layers these are not at the
  load-instruction ceiling: with the weight loads removed the stages gain only 12% (M: 20%), and doubling the WMMA
  count costs 30%, so the matrix pipe is about a third loaded. Each window's serial K32 accumulator chain sets the
  time, with little independent work next to it (dec0_0: one wave per window, ~4500 instructions for 272 WMMAs; the
  small stages have 20-70 windows for 64 CUs). More waves or more accumulators would be the lever, but the kernels
  are at 158-256 VGPRs (dec4_0 at 256 with 24 KiB of LDS). Built `RR2_WPAIR` (M's paired layout: in enc2,
  `global_load_b64` 105 -> 9), byte-identical: dx-RRF-1440 3.789 -> 3.767 ms (-0.59%), dx-RRF-4k 8.247 -> 8.215
  (-0.38%), network -1.2%. `-mno-cumode` on enc4 / enc5 / dec4_0 / dec4_1 is -5 to -14% a stage, ~-0.3% of the frame.
  Both are under the 1% bar, alone and together; not kept. The 14 translated stages build from preprocessed handoffs
  (`<stage>_m.preprocessed.comp`), so edits to rr2_m.comp only reach them after re-preprocessing; dec0_0 is
  rr2_w.comp. The packaged rr-f has no rr2_dec0_1.hsaco.
- **Decided against: two windows per wave in M/L's HIP Swin core.** The ceiling probe
  (`pair.hip`, rerun here): one 16-byte weight load per 2 FP8 WMMAs 204-213 TFLOPS,
  per 4 WMMAs (two windows) 258-266, no loads 339-355. The layers run at 120-146 TFLOPS, ~35% below even the current
  ceiling because of token-side VALU (norms, FP8 packs, softmax, GELU), and that work doubles with the WMMAs. A
  window's activations cost +~64 VGPRs: the C 96 / 128 layers (enc2 174, tube 163, dec2 235 VGPRs) cannot take that
  without scratch, and the C 64 layers (enc1 145, dec1 133) gained only 11-13% with no weight loads at all. Expected:
  about -40 us of M at 4K (~1%) for a rewrite of the core's token ownership and its patch merge / expand. Not done.
- **Housekeeping: a stray K enc0 code object in five runtimes.** An experiment wrote a trial
  `dltss_pwin_enc0_layer.hsaco` through a hardlink into rt-lx from 16:35 to 17:20 on 2026-11-05. rt-lx itself was
  restored, but rt-kc, rt-ke, rt-km, rt-l0 and rt-rrswin had been copied in that window and kept the experimental file
  (disassembly 387565c6 against the original 69674d49). Restored from rt-lx (md5 892b4f8a). The M, L and RR F
  numbers do not involve that kernel. K's output-stage A/B (1f8d128) ran with the same file on both sides, so its
  delta holds, but its absolute K times came from that build.
- **Not committed: `-DPOS_VSHARE1` for gfx1201 K enc0 / dec0**
  (kernels/windows-flags.txt only). Byte-identical (every wave computed V^T for all four key tiles; now each wave
  computes its own into LDS), spills down (enc0 108 -> 44 B). Network -1.6%; dx-K-1440 -0.89 / -1.01 / -1.66%,
  dx-K-4k -1.35 / -0.83 / -0.35% over three sessions. Borderline against the 1% bar and not yet re-measured here.
  The climb stopped at this point, on the user's call.
- **Audit of the parallel work's side effects (end of the climb).** Nothing was committed outside
  hillclimb/perf; the edits stayed in their worktrees; no stray processes or stale GPU lock. Shared inputs
  untouched (model folders, `C:\d4r-hc\kernels\m-vkhip-gfx1201`, kcap). rt-lx was still hardlinked to other package
  trees (1112 files), so I replaced it with a real copy (content unchanged: rt-rrh plus the two L plane stages,
  original K enc0). Linux / gfx11 builds re-checked against the parents of the commits from that work: M/L kernels for
  gfx1101 (fast and accuracy sets) are ISA-identical across 0feb1a0, and output_k.comp's SPIR-V (three flag sets)
  is byte-identical across 1f8d128.

## RDNA3 parity pass (RX 7700 XT gfx1101, 26.10.1, 2026-11-10; uncommitted worktree off origin/windows fcafd9a)

Environment: Ryzen 9 5900XT, Windows 11 Pro 26300, HAGS off (HwSchMode 1). Bench runtimes in `C:\d4r-rdna3-hc`
(rt-control = origin/windows shim + the release packages installed in Ghost of Tsushima; rt-final = all patches with
packages rebuilt from the worktree). Kernels with TheRock clang 24 (`.tools/therock-10.2.0a20260929`, the compiler of
the installed hsaco), shaders with the Vulkan SDK 1.4.363 dxc.

- **Kept: RR D/E on D3D12 for RDNA3** (patch 01). AGS layout probe first (agsprobe: A/B lane = row/column l & 15, element
  i = k i; accumulator element i = row 2i + (l >> 4); 255-256/256 exact with a seeded C). rr_hlsl.translate gfx11
  mode, compile_rr_dxil.py gfx11 build, runtime accepts `arithmetic gfx11` with the sidecar's line, shim loads
  engine\rr-d-gfx11 / rr-e-gfx11 on RDNA3. Exact build: replay 32.1-33.4 ms at 1024x576 -> 2048x1152 (Vulkan 30.7-32.0);
  relaxed (relaxed_math as gfx12): 27.2-27.5 ms, kept (61-67 dB against Vulkan either way). Harness 720p -> 1440p:
  39.6 / 39.4 ms (D / E). First launch compiles for ~47 s at NGX init, 0.6 s from the driver cache after.
- **Kept: RR output formats** (patch 02, issue 65). Reproduced: RGB9E5 output -> "refused: RR output must be RGBA16F" on
  the pre-patch shim; after, D and E run into RGB9E5 / RGB10A2 / R11G11B10 outputs (AMD reports typed UAV stores for
  all of them on RDNA3).
- **Kept: gfx1101 K layers without scratch** (patch 03). The released gfx1101 enc2 spills, a fresh clang 24 build's dec1
  spills 96 B; vkhip refuses spilling gfx11 kernels, so native Vulkan games on RDNA3 ran K's Vulkan network (9.7 ms with
  the released package). dec1 on its generic line has no scratch.
- **Kept with a caveat: d3dhip K default on RDNA3 from 26.10.1** (patch 04). Ghost's Quality size (1706x960) showed
  per-process bimodal d3dhip times in one session (2.40-2.52 or 2.88-3.09 ms, both shims alike, outputs identical);
  an earlier session had 2.39-2.41 steady. 1440p and 4K stable.
- **Found, not fixed: preset L on RDNA3 (DXIL) is nondeterministic.** Same shim, package and inputs: frames 1-12
  byte-identical across runs, from 25 frames on different (60 frames: 36.6-38.7 dB between runs, 2.9 M of 3.7 M pixels),
  with or without 200 ms gaps between frames: an intra-frame race that the history spreads. M (shared Swin layers) is
  identical over 160 frames, so the candidates are L's own RDNA3 stages (enc0_l / l_patch_dec0 / dec0_l / merge_l).
- **Measured, not changed: RDNA3 already gets K's faster D3D12 output stage and the f32 reconstruction** with a rebuilt
  package; together they are time-neutral on RDNA3 (dx-K-q1440 DXIL 2.594 -> 2.611).
- **Rejected:** the full gfx1101 flag sweep of windows-k-d3dhip.md as is (spills with clang 24; d3dhip within +-1.3%);
  ROCm 7.2 clang for the K layers (inline asm "operands are not valid for this GPU").

### RDNA3 pass, second session (2026-11-10)

- **Kept: preset L's RDNA3 reconstruction with a 12x12 tile** (`m_d3d12_build.py`, patch 06). The L nondeterminism was
  localized with per-stage captures (D4R_M_CAPTURE_DIR, every frame): input, network, head, gates, mix and covariance
  identical across runs; the first difference is `packed` (post_l), a few pixels of one 16x16 block on odd rows of one
  wave. post_l at 11x11: diverges within 25-160 frames (also built from current source); 12x12, wave64 and unpacked
  tiles: 3 x 160 frames identical. 11x11 is a texel short for L's -1..+2 taps now and then, and the read runs into shared
  memory another wave writes later. Time: dx-L-1440 +0.18%, dx-L-4k -0.25% (noise). The RDNA4 (FP8) build's post_l is
  11x11 too but wave64, which did not reproduce here; check it there.
- **Kept: the release builder makes rr-d-gfx11 / rr-e-gfx11 on RDNA3** (packaging, patch 07, approved by the user).
  Checked end to end with the kit's build-engine-models.py on this machine: rr-d, rr-d-gfx11, rr-e, rr-e-gfx11 in 3.5
  minutes; the D3D12 harness loads the installer-built rr-d-gfx11 and renders.
- **Game check, Ghost of Tsushima Quality (1712x960 -> 2560x1440, LDR), main menu, D4R_PROFILE gpu_eval, A B B A, 60 s
  each:** DXIL 3.241 / 3.238 ms, d3dhip (the new default) 2.529 / 2.527 ms: -22%. The shim in this install is
  d4r\d4r_dlssg_next.dll (the DLSS-G host's next core), not d4r\nvngx.dll; both were swapped and restored (hashes).
  The game's two start-up dialogs (no GPU / old driver: OptiScaler's spoofed adapter) were answered by posting the
  dialog's OK button (WM_COMMAND), without focus.
- **Not viable here: vkhip M / L on RDNA3 (AMD's Windows driver).** The gfx1101 dataflow Swin layers spill (enc1 152 B,
  enc2 24 B, dec2 188 B at the default bound; with SWIN_WAVES_PER_EU=1 only enc2 still spills, 8-68 B in every flag
  variant tried), and vkhip refuses spilling gfx11 kernels.
- **d3dhip M / L on RDNA3: blocked on non-FP8 plane stages.** The windows branch's enc0_m / dec0_m refuse DOT2 with
  PLANES (#error); the Linux branch has WIDE plane stages (FP8 values in f16 cooperative matrices) that the windows
  sources (~750-800 lines apart) lack. Needs: the WIDE port, their DXIL through hlsl_build's AGS path, an external-
  network mode in runtime_m_rdna3.inc, the shim branch. The gfx1101 layers (`D4R_VKHIP_LAYERS=1 kernels/build.sh m`)
  and an M package with hipnet.bin (`compile_m.py --hip`) build.
- **d3dhip M on RDNA3, how far it got.** Linux's WIDE plane stages (ef0075f) three-way-merge into the windows enc0_m /
  dec0_m (two small conflicts), but the merge also changes the existing FP8 variants' SPIR-V (enc0_m, dec0_m, both
  plane layouts), so it would alter RDNA4 output: kept out of the tree (a copy in the test machine's scratch). In a
  separate directory the WIDE stages build to DXIL, but under D4R_HLSL both shaders take the hand-written AGS branch
  (d3d12/enc0_m_wmma.hlsli and dec0's equivalent), which is FP8 only: the preprocessed main still calls mma8 / fp8Of.
  WIDE exists only in the GLSL cooperative-matrix branch, which the D3D12 build bypasses; making it compile through
  coopmat_ags.hlsli (as layer.comp does) means rewriting its buffer / shared-memory accesses to that header's
  wrappers. Remaining: that rewrite (or WIDE versions of the AGS branches), an external-network mode in
  runtime_m_rdna3.inc, the shim branch, validation. Over a day; stopped here.
- **Kept: d3dhip M and L on RDNA3 (patch 08), by default.** The RDNA 3 engine keeps its own input / expansion stages
  and converts its token-major `tokens` / `dec1` to and from the HIP network's plane layout (m_planes.hlsl, a byte
  permutation), so no FP8 shader is touched; the shim reuses the RDNA4 d3dhip split and GPU-fence handoff. Harness,
  3 rounds, same package: dx-M-1440 8.327 -> 5.527 (-33.6%), dx-M-4k 16.861 -> 12.596 (-25.3%), dx-L-1440 11.356 ->
  8.914 (-21.5%), dx-L-4k 23.494 -> 20.004 (-14.9%); quality-scene truth metrics equal (lane B). Ghost of Tsushima,
  1712x960 -> 1440p LDR, gpu_eval, A B B A: M 13.16 / 13.32 -> 8.76 / 8.75 ms, L 19.28 -> 15.09 ms (one pair); the
  game's files restored by hash afterwards. Release: package_release_windows.sh builds kernels/<gfx110x>-swin-hip and
  build-engine-models.py passes it to compile_m.py --hip (checked end to end with the kit builder). Vulkan M on RDNA3
  unchanged (staging; the layers spill for vkhip).
- **Measured, not kept: the Swin HIP layers with SWIN_WAVES_PER_EU=1** (fewer spills): byte-identical, dx-M-1440
  -3.25%, dx-M-4k -0.82% (under the bar); it would also change the Windows CUDA route's kernel builds.
- **Rejected: faster RR D on RDNA3 by relaxing the gfx11 DXIL further** (replay, 1024x576 -> 2048x1152, 5 repeats,
  relaxed build 25.2-27.9 ms): no binary16 rounding after each k32 step 27.1-27.8 ms (no gain; 60.7-64.9 dB against
  the exact Vulkan route, so harmless but useless); attention-head loops unrolled 26.1-30.4 ms (slower; enc1 2.4 ->
  3.6 ms). The cost is the exact gfx11 FP8 emulation itself: every 16x16 operand is widened from FP8 codes per load
  (four g11_sc4 per lane) and each k32 step is two f16 WMMAs with scaling. The next lever is keeping the activations
  widened (binary16) in LDS instead of FP8 codes, a rewrite of the RR_GFX11 operand path (rr_gfx11.glsl and the stage
  bodies): new kernel work, not started.
- **Kept: cheaper FP8 operand widening in the RDNA3 RR stages (patch 09, rr_gfx11.glsl g11_sc4), byte-identical.**
  Bound first (replay, 1024x576 -> 2048x1152, wrong output, timing only): widening and FP8 encode both free 26.5 ->
  14.3 ms (-46%); the encode alone free: no change; the widening alone free: ~17.7 ms (-33%). The widening now handles
  two codes per operation (bytes spread, then both halves widened at once), equal to the old form for every pair of
  codes (exhaustive check). bench.py, 3 rounds: dx-RRD-1440 40.149 -> 35.663 (-11.2%), dx-RRE-1440 40.018 -> 35.681
  (-10.8%), vk-RRD-1440 28.038 -> 27.316 (-2.6%), vk-RRE-1440 27.348 -> 26.770 (-2.1%), every output identical.
  Remaining (about another 20% by the bound): keep activations widened in LDS so each is widened once, not at every
  reuse; a rewrite of the RR_GFX11 staging in swin_m / dec0_m / enc0_m_tail / rr_attn. Not started.

## 2026-11-10: approximations on RDNA3 D3D12 (against the linux branch's docs/approximations.md)

Goal: the fast default kernels without approximations (the linux page's definition: a narrower format than NVIDIA's
at a step, or a different function), keeping the time saved. Full write-up: docs/approximations-windows-rdna3.md.

- **Found: M's RDNA3 expansion stage was int8** (m_d3d12_build.py built dec0_m.comp DOT2 INT8; runtime widenM
  stageInt8): tokens and matrix re-quantized to int8 with scales, a real approximation. Fixed in 10: dec0_m.comp
  D4R_M_EXPAND_F16, the product on v_wmma_f32_16x16x16_f16 with FP8 widened exactly and NVIDIA's binary16 rounding per
  32 products; weights column-major binary16 (runtime, D4RML007 only). Expansion 0.329 -> 0.271 ms at 1440p.
  Rejected first: DOT2 without INT8 (+21% dx-M-1440).
- **Found: AMD's D3D12 compiler converts f32 -> binary16 toward zero.** Probe (cvtprobe, RX 7700 XT, 26.10.1): f32tof16,
  (float16_t) casts and vector casts equal round-toward-zero on 2^20 of 2^20 inputs; binary16 add / mul / mad round to
  nearest (mad is one rounding: 100% equal to the correctly rounded fma). The RDNA3 M/L stages, K's D3D12 stages and
  RDNA4's M reconstruction use the native conversion (D4R_NATIVE_HALF).
- **Found: dialect_hlsl.h's emulated rounding is wrong for binary16 subnormals** on AMD's D3D12 compiler, which folds
  `precise float subnormal = (v + 0.75) - 0.75` (half of the inputs under 2^-14 truncated). D4R_RNE16_EXACT (round()
  for subnormals, overflow to infinity): 100% on the 2^20 inputs. Emulated in every RDNA3 stage it cost +7% (M) / +5%
  (L), rejected; and in L's enc0_l_network / dec0_l it gave 26 dB against NVIDIA (bisected per shader), not understood.
- **Kept: AGS's f32 -> f16 matrix conversion rounds to nearest even** (2^20 of 2^20, uniform, divergent branch and
  divergent loop alike); gfx11's f16 accumulator holds element r in the low half of register r (probe). rne16_ags.hlsli
  gives every RDNA3 M/L shader that rounding (pipelines bind the AGS UAV in D4RML007 packages). Check: a debug
  reconstruction computing both AGS's and the exact emulation's result on every conversion found no disagreement and
  gave the AGS build's frames byte for byte; enc0 / dec0 / down / exposure built either way are byte-identical. The
  emulated reconstruction alone differs (41 dB from AGS's), cause not found.
- **Kept: f32 output stores (down_m.comp WIDE_STORE, from the linux branch) and RGBA8 / BGRA8 output** (refused before:
  the LDR scene's RGBA8 output could not run).
- **Fixed, latent: rr_wmma.hlsli's AGS pair rounding** read gfx12's layout; on gfx11 the second value came back 0
  (probe). No RR package's DXIL changes (the calls were dead code).
- **RR D/E**: relaxed_math on gfx11 reduces to fma16 -> mad (exact on this driver, above) and hkpn without precise
  (rounding change). Exact and relaxed D3D12 builds are both 61.68 dB from the exact Vulkan build (RR D replay);
  stage dumps put the first difference at encoder 0's gate sig() (1/x and exp2 lowered differently by the two
  compilers; NVIDIA uses rcp.approx / ex2.approx there). Not an approximation; left.
- **Open: K's D3D12 stages** (compile_k.py, shared with RDNA4) still convert toward zero; needs an RDNA4 run.
- RDNA4: the shared files changed (dialect_hlsl.h, ags_wmma.hlsli, output_store.glsl, down_m.comp, dec0_m.comp) only
  under new defines; RDNA4's dec0_m, dec0_m_planes, down_m, down_m_rgb10, enc0_m, post_m and layer_m DXIL built from
  origin/windows and from the worktree are byte-identical.

## FG

Goal: DLSS Frame Generation (fg/dlssg) on native Windows as fast as on Linux, RX 7700 XT (gfx1101), AMD Software
26.10.1. Branch `hillclimb/fg` from `windows` f356317 (the owner's uncommitted FG installer work carried, not
committed). Workspace `D:\d4r-fg`: `rt\` is a portable d4r folder (d4r.ini and fg\dlssg copied from Ghost of Tsushima's
install), `bin\` the harness + nvapi64.dll, `scripts\run.sh` (one run), `bench.sh` (A B B A, medians), `guard.sh` (sha256
of the generated images, 60 frames, Lite/full x Exact 0/1 x 2x/4x/6x). The harness's `--lite` alone does not pick the
Lite DLL; the host's d4r.ini Model does (run.sh sets D4R_FG_MODEL). The guard baseline is deterministic (two runs equal).

Harness: 2560x1440 output, 1280x720 render, 400 frames, `--bench --pipe`, GPU ms per real frame.

### 2026-11-11: hand-offs (lead 1, 2)

- **Measured** with a new `[Host] SplitLog=1` (nvxrt.log: the kernels and D3D12 calls of a few lists, batch ends marked).
  At 2x one list per real frame is cut into 5 kernel batches; at 4x 7 (all three evaluates in one list). Barriers were
  already harmless. What ended batches: the first D3D12 work (unavoidable), `ClearUnorderedAccessViewUint/Float` (4 per
  evaluate: a raw R32 buffer cleared to 0x7fffffff, an R8_UNORM 1280x720 surface cleared to 0.0f), and between the
  evaluates of one list `EndEvent/EndQuery/ResolveQueryData/BeginEvent` (the host's GPU timer and the harness's
  timestamps).
- **Cost of a hand-off**: `SplitBarriers=1` (45 batches instead of 5) +6.0 ms at 2x: ~0.15 ms each. A measurement-only
  hack that let the clears not split (wrong order): 3.75 -> 3.43 ms at 2x. Hypothesis confirmed.
- **Kept: clears on the kernels' queue, timestamps and markers do not split** (`VkClears=1`, `SplitQueries=0` defaults).
  A clear with a batch open runs as a dispatch in the batch (host/clear_uav.comp): 2D surfaces through the same raw
  D3D12 UAV descriptor the kernels use (format-less store), raw / 32-bit buffers through the GPU VA; anything else
  stays on D3D12. EndQuery, PIX markers and resolves into readback memory go to the next D3D12 part. Every list is now
  1 batch (2 parts) at 2x-6x. Side effect: the host's per-MultiFrameIndex GPU times now put the whole list on index 1;
  their sum (per real frame) is unchanged. Guard: byte-identical, all 12 modes.

| FG (Lite) | before | after | delta |
|---|---:|---:|---:|
| 2x | 3.749 | 3.350 | -0.399 |
| 3x | 4.418 | 3.917 | -0.501 |
| 4x | 5.361 | 4.429 | -0.931 |
| 5x | 6.308 | 4.998 | -1.309 |
| 6x | 7.021 | 5.619 | -1.402 |

  Full model: 2x 5.819 -> 4.947, 4x 11.443 -> 10.439, 6x 16.985 -> 15.692. (3 rounds A B B A for Lite, 2 for full;
  every range within +-0.05 except Lite 6x after, 5.52-5.91.)

### 2026-11-11: noise, the knobs, where the rest goes (lead 3, 4)

- **The machine's state moves the numbers more than most changes do.** At 03:39 Firefox and Discord started; from then on
  the same builds measured much lower and moved minute to minute (the committed build at 6x: 5.62 before, then 4.52,
  4.80; 2x: 2.47 and 2.72 in two benches ten minutes apart). Likely clocks: other GPU work keeps the GPU up through
  the idle hand-off gaps. Only A B B A comparisons in one sitting are trusted below; absolute levels need the game.
- Baseline vs one-batch build again in the busy state (3 rounds, A B B A): 2x 3.282 -> 2.716, 3x 3.970 -> 3.252,
  4x 4.630 -> 3.769, 5x 5.290 -> 4.285, 6x 5.990 -> 4.801. The gain holds (-0.57 to -1.19 ms).
- **New: `[Host] KernelTiming=1`** (Vulkan timestamps after each dispatch, summed per kernel, logged every 1000
  batches). 2x Lite, quiet state: 2.77 ms on the kernels' queue of 3.35 ms per real frame, so ~0.58 ms is the remaining
  D3D12 -> Vulkan -> D3D12 round trip plus the D3D12 parts. Kernels per real frame: k_conv_fp16_nhwc 0.904 (16.8
  launches), DownsampleRGBAndEstimateUIFused 0.390, BlendCandidatesFGLite 0.288, EstimateIntermMvecsScatter 0.272,
  DL1Net_Input 0.142, k_element_wise 0.130 (4.9), EstimatePrev2CurrScatter 0.100, Prev2CurrUnpackPull 0.085, k_pooling
  0.085 (4.9), k_upscale 0.082 (4.9), InputMvecProcessing 0.079, the 4 clears 0.077, rest < 0.05 each.
- **Rejected: kernels on a compute-only queue family** (`[Host] ComputeQueue=1`, family 1, flags 0xe; kept as a knob,
  default off). The first single run said 2.74 vs 3.35 ms at 2x, a bench minutes later in the changed state said
  -0.44 / -0.68 / -0.09 ms, a block test and a 4-round A B B A then said +0.16 / +0.19 / +0.25 ms (2x / 4x / 6x).
  Guard byte-identical. The first numbers were the state change.
- **Ruled out: the deferred shader-only barriers.** Dropping them (measurement-only hack) saves 0.061 ms at 2x and
  0.079 ms at 6x per list. Not worth touching D3D12's state tracking.
- GpuSync=0 (CPU hand-offs) not timed: every hand-off would add a CPU round trip on top of the GPU one.
- **Rejected: VK_KHR_global_priority on the kernels' queue** (high, realtime; device creation accepted both).
  A B B A x3: 2x -0.012 / +0.002, 6x +0.008 / +0.002 ms. Reverted.
- **Rejected: compute -> compute barriers between dispatches** (serialize() with SHADER_WRITE -> SHADER_READ|WRITE|
  UNIFORM_READ instead of ALL_COMMANDS with TRANSFER/MEMORY_WRITE): 2x -0.026, 6x -0.004 ms. The barriers are not
  where the time goes. Reverted.
- **Where the rest is** (state at 04:08, control 3.26 / 5.54 ms): kernels' queue 2.570 ms at 2x and 4.914 ms at 6x
  per list, so a constant ~0.65 ms per list is the one remaining D3D12 -> Vulkan -> D3D12 round trip plus ~0.07 ms of
  D3D12 parts. Per further generated frame the kernels take 0.585 ms (EstimateIntermMvecsScatter 0.26,
  BlendCandidatesFGLite 0.26, WarpBlendingWeights 0.033, two buffer clears 0.031) against Linux's 0.49 for the whole
  frame. Same SPIR-V as Linux: the difference is AMD's Windows compiler / driver, or the translator's output on it;
  changing the translator changes what Linux builds, so not touched.

### Bigger option, written up before starting (not started)

GPU-side hand-off: kernels on a compute-only (ACE) queue, which runs beside the game's graphics queue. D3D12 -> Vulkan:
the leading part ends with WriteBufferImmediate of a sequence number, the batch starts with a one-wave dispatch that
polls it (atomic loads). Vulkan -> D3D12: the batch ends with a barrier and a store of a sequence number; the D3D12 queue
runs a one-wave DXIL compute shader that polls it, in its own small list before the next part (that list's start
invalidates the caches). No OS scheduler in either direction.
- Expected gain: most of the ~0.6 ms round trip per list, quiet state: 2x 3.26 -> ~2.7, 4x ~4.4 -> ~3.8, 6x 5.46 ->
  ~4.95. 6x would still be ~0.05 over target (the per-frame kernel cost above).
- Cost: a DXIL spin shader + root signature + PSO (dxc is in .tools), sequence buffers, ~300 lines in
  cubin_d3d12.cpp. The compute queue alone measured +0.16-0.25 ms slower, which the spin must win back first.
- Risk: a spin that never sees its value hangs the queue it runs on. The polls need an iteration cap, and on expiry
  the frame would use unfinished data. The Vulkan spin can start early and poll through all the game's work queued
  before the evaluate (in game that can be a whole frame). This needs the owner's go-ahead.

### 2026-11-11: GPU-side hand-off tried (owner's go-ahead), rejected

Built as written up, made safer: the OS waits kept but signaled early (D3D12 at the start of the lists ahead of the
kernels, Vulkan once it reaches the batch), one-thread polls on a D3D12 buffer for the exact moment (handoff_spin.hlsl
on the D3D12 queue, handoff_spin.comp on the kernels' compute-only queue), capped and counted.
- The Vulkan-side poll (D3D12 -> kernels) never timed out. The D3D12-side poll (kernels -> D3D12) timed out on every
  hand-off after the first ~14.
- Frame time follows the cap: SpinCap 20000 -> 4.88 ms, 50000 -> 8.89 ms, 200000 -> 28.3 ms per real frame at 2x,
  i.e. ~0.13 us per poll plus ~2.2 ms. The poll time and the kernel time add, they do not overlap: while the D3D12
  queue runs the poll, the kernels on the Vulkan device make no progress. With the legacy scheduler (HAGS off, not
  changed) Windows time-slices the Vulkan device's compute queue with the game's D3D12 queue instead of running them
  side by side. The first ~14 hand-offs worked only because the kernels finished before the poll started.
- Consequence: a GPU-side hand-off cannot work between two devices here, and the remaining ~0.6 ms per list is the
  OS context switch between them, twice. Only running the kernels inside the game's own D3D12 device removes it
  (DXIL compute on the game's queue: every translated kernel through a DXIL backend; the d3dhip route is a separate
  device again, measured ~0.2 ms per hand-off). Code reverted; not committed.

### 2026-11-11: would d3dhip's hand-off be faster? (owner's question) No

`fg/dlssg/harness/handoff_bench.cpp`: one D3D12 device; a Vulkan device and a HIP device picked by the adapter LUID, the
shared D3D12 fence imported into both; per iteration D3D12 timestamp, Signal(a), the other device waits a, fills a
buffer, signals b, D3D12 Wait(b), timestamp; 3 iterations in flight; "none" = the two timestamps alone. Medians of
3 rounds x 600 iterations (RX 7700 XT, Vulkan graphics queue as the executor uses, driver's amdhip64_7.dll):

| Case | none | Vulkan | HIP |
|---|---:|---:|---:|
| idle GPU, 4 KB fill | 10-28 us | 113 us (p90 150) | 109 us (p90 130) |
| 64 MB D3D12 copy before each, 4 KB fill | 15 us | 129 us (p90 410) | 117 us (p90 190) |
| idle GPU, 64 MB fill | 10-50 us | 309 us (p90 520) | 309 us (p90 335) |

- HIP saves ~5-12 us per round trip at the median (a better tail under load). Moving FG to HIP would need a
  PTX -> AMDGPU backend or ZLUDA for every DLSS-G kernel for that: not worth it. Rejected without porting.
- **Found: a bare round trip is ~0.1 ms, but FG loses ~0.6 ms per list outside its kernels** (kernels' queue 2.57 of
  3.26 ms at 2x, entry barrier to last dispatch). Most of that is not the hand-off mechanism. Candidates, unmeasured:
  the batch's entry barrier (ALL_COMMANDS, MEMORY_WRITE -> MEMORY_READ|WRITE) and the tail after the last dispatch
  (the semaphore signal's cache flushes over the frame's working set), the leading / trailing D3D12 parts beyond the
  barriers (~0.07 ms measured), and clocks dropping in the gaps (the busy-machine numbers point that way). Next lead.

### 2026-11-11: in game (Ghost of Tsushima, owner), and OutputReal's copy

- **Game, one-batch build (f394e94), owner's fps over a 92 fps base** (10.87 ms): 2x 144/72 (+3.0 ms per real frame),
  3x 194/65 (+4.5), 4x 233/58 (+6.4), 5x 255/50 (+9.1), 6x 280/48 (+10.0). Before (original DLL, 90 fps base):
  2x +4.3, 3x +5.6, 4x +8.9. 1.1-2.5 ms better.
- **What the game does differently** (SplitLog): every generated frame is its own list and ExecuteCommandLists
  (Streamline evaluates and presents them one at a time), so each pays a round trip; the host timer's index 2+
  evaluates take ~0.7-1.2 ms there against ~0.57 in the harness. Not mergeable. And at MultiFrameIndex 1 DLSS-G records
  a CopyResource (an internal texture into OutputReal, with COPY_SOURCE / COPY_DEST transitions around it) between
  WarpBlendingWeights and BlendCandidatesFGLite: one more batch, one more round trip per real frame. The harness never
  set OutputReal. Game inputs that differ from the harness: no HUDLess, OutputReal set, depth D32S8 typeless and
  motion vectors at 2560x1440, backbuffer R10G10B10A2 HDR.
- **Bug, test tool only:** the host's capture (DumpReal) froze the game's FG path after the first parameter file
  (Dumper::resources transitions every input from ALL_SHADER_RESOURCE, wrong for the game's D32S8 depth / backbuffer).
  The harness capture works. Not fixed; the game's parameter file was enough.
- Harness: `--outreal` sets OutputReal at index 1 as Streamline does, and the synthetic mode writes it
  (f<N>_outreal.ppm, hashed by the guard). Reproduces the game's extra batch; OutputReal costs ~+0.35 ms at 4x.
- **Kept: CopyResource on the kernels' queue** (`VkCopies=1`, host/copy_res.comp). With a batch open, a buffer copy
  (32-bit words through the GPU VAs) or a 2D texture copy in a format whose texel round trip is exact (UNORM, UINT,
  SINT; SRV read, UAV write, both made in the scratch heap) runs in the batch; transitions between shader states and
  COPY_SOURCE / COPY_DEST go to the next D3D12 part. Anything else stays on D3D12 and ends the batch as before.
  Back to 1 batch per list with OutputReal. Guards: byte-identical without --outreal (12 modes) and with it (12 modes,
  OutputReal image included; it holds the real frame, same bytes as the D3D12 copy).

| --outreal, Lite | D3D12 copy | Vulkan copy | delta |
|---|---:|---:|---:|
| 2x | 3.050 | 2.956 | -0.094 |
| 4x | 4.142 | 3.909 | -0.233 |
| 6x | 5.229 | 4.947 | -0.282 |

  Full model with --outreal: 2x 4.588 -> 4.361, 6x 13.381 -> 13.038. (3 / 2 rounds A B B A.)

### 2026-11-11: where the ~0.5 ms per list goes (measured)

New in `[Host] KernelTiming=1`: timestamps at the batch's very start and after an explicit exit barrier, D3D12
timestamps on the game's queue right after the work before the kernels and right where it resumes, and both clocks
mapped onto the CPU's QueryPerformanceCounter (VK_EXT_calibrated_timestamps, GetClockCalibration).
- The batch's entry and exit barriers (full memory barriers) cost ~2 us each: the cache flushes are not it.
- With OutputReal (the game's case), 2x: the game's queue idles 2.86 ms per list, of which the batch runs 2.36 ms:
  **0.50 ms per round trip** (0.19 D3D12 done -> kernels start, 0.31 kernels done -> D3D12 resumes); 6x 0.58
  (0.30 + 0.28); 4x 0.26 + 0.28. The D3D12 parts around it are ~0.12 ms.
- handoff_bench, the same round trip in a clean process: 0.10 ms; unchanged with 150 Vulkan commands (+5 us), with
  Vulkan busy for 0.7-2.2 ms (~0.09 ms beyond the fill), with 64 MB written (+~0.04). 150 D3D12 UAV barriers cost
  ~120 us on their own, hand-off or not.
- An empty round trip inside the FG process (probe before each batch): **0.21 ms**. So about half of the gap is the
  process / device state (the FG Vulkan device, DLSS-G's D3D12 work), the other half comes with the real batch,
  mostly on the way back.
- **Rejected: signaling the fence from a separate empty submission after the batch** (0.52 vs 0.53 ms).
- Not found yet: what in the FG process doubles the bare round trip, and what the real batch adds on the way back.
  Next steps if worth it: grow handoff_bench toward FG (descriptor buffers, host-visible memory, the executor's
  device features) until its round trip doubles; or an ETW trace of the GPU scheduler (wpr / tracerpt are on the
  machine) to see which context waits on what.

### 2026-11-11: in game, the stutter is the GPU scheduler; FG on the compute engine (owner's runs)

Owner: "Upscaler GPU time" (OptiScaler overlay, DLSS K DLAA 1440p) is 2.47-2.91 ms without FG and swings 2.51-6.23
ms with 4x FG: visible stutter. In game Streamline submits FG's lists on a D3D12 **compute** queue (type 2, its async
queue). The kernels went to the executor's Vulkan device on the graphics queue family, which Windows schedules on the
same "3D" engine as the game's graphics queue: time-sliced with the game's rendering instead of beside it. Windows'
GPU engine counters (harness): graphics family -> "3d" only; compute family -> "compute 0" (a separate engine).

| Run (4x, Ghost of Tsushima) | FG queue | Upscaler | Upscaler GPU time | FG [1] median / p90 | FG per real frame |
|---|---|---|---|---:|---:|
| first | graphics, realtime priority | d3dhip | 2.51-6.23, avg 3.89 | | |
| A | graphics, low priority | d3dhip | 2.51-5.91, avg 3.51 | 4.90 / 6.65 | 7.38 |
| B | graphics, default | d3dhip (`D4R_DX_NET` does not apply to K) | 2.47-6.99, avg 3.88 | 4.48 / 6.46 | 6.91 |
| B2 | graphics, default | DXIL (`D4R_D3DHIP_K=0`) | 2.61-5.03, avg 3.47 | 4.59 / 13.04 | 6.76 |
| C | **compute** | DXIL | **2.67-3.89, avg 3.06** | **3.08 / 3.38** | **4.53** |

- **Kept: `[Host] ComputeQueue=1` is the default now.** The harness measured it slower (+0.16-0.25 ms) because
  there is nothing to overlap with there; in game FG's cost per real frame drops 2.2 ms and its p90 4x. Guards
  byte-identical (with and without --outreal).
- `[Host] QueuePriority` (1 low, 2 medium, 3 high, 4 realtime; default: the driver's) kept as a knob. Low vs default
  on the graphics family: within run-to-run noise in game.
- Removing the HIP context (DXIL upscaler) alone did not fix the swing (B2); moving FG off the 3D engine did (C).
- Owner: still not as smooth as Linux, where FG and the game share one Vulkan device (no cross-device hand-offs at
  all). What is left on Windows: a ~0.5 ms cross-device round trip per generated frame on the game's compute queue.
  Next: the kernels as D3D12 compute in the game's own queue (DXIL route).

### 2026-11-11: DXIL route, spike (owner's go-ahead; validation by image quality accepted for this route)

Goal: the kernels as D3D12 compute in DLSS-G's own command list (the game's queue): no second device, no hand-offs,
no Windows scheduling between devices. Off unless enabled; the default route is unchanged (guards byte-identical).
- **Pointers.** DLSS-G creates only committed resources (no heaps, no placed resources: 204 creations logged), and
  every pointer its kernels receive lies in one of 36 default-heap buffers (108 MB). Its default-heap buffers created
  inside its calls (FgScope) now go into 256 MB heaps of ours as placed resources (`CUX_PTRHEAP=1`); a raw buffer
  spans each heap, and every placed buffer sits at span VA + offset (checked per buffer). A CUDA pointer p is byte
  p - span VA of one RWByteAddressBuffer. Vulkan route output byte-identical with the redirection on.
- **Kernels.** `translator/glsl2hlsl.py` converts ptxc's GLSL (rt.glsl inlined verbatim in 156 of 157 files) to HLSL:
  rt.glsl -> `translator/rt.hlsl` (same helpers on D3D12, SM 6.6 descriptor heaps, exact f32 -> f16 RNE because AMD's
  D3D12 compiler truncates, the NVX_SW_CLAMP fetch path because D3D12 samplers have no unnormalized coordinates),
  NvxT(a).v accessors -> functions over the raw buffer, aliased shared-memory blocks -> one groupshared array plus
  views (`rt_smem.hlsli`), barriers, wave32. dxc 6.6: 75 of 126 kernel files compile (all but the network
  convolutions: cooperative matrices / T1 kernels).
- **Executor spike** (`CUX_DXIL=<folder of .dxil>`, `CUX_DXIL_KERNELS=<names>|*`): our shader-visible heaps mirror
  the descriptors (raw bytes), one constant-buffer ring slot per launch (pointer-heap base, group counts, parameters),
  the dispatch is recorded into DLSS-G's list with UAV barriers around it and DLSS-G's bound state replayed after.
  Mixed with the Vulkan route (a DXIL kernel is D3D12 work between two batches).
- **Results (harness, 4x Lite, --outreal):** all 15 non-network kernels Lite uses on DXIL, the network on Vulkan:
  Exact=0 (default): generated frames and OutputReal **byte-identical** to the Vulkan route; 3.66 ms per real frame
  even with the extra hand-offs of the mix. Exact=1: frames 2 and 3 identical, frame 1 differs; bisected to
  Kernel_DL1Net_Input and Kernel_DownsampleRGBAndEstimateUIFused (suspect: GLSL fma is fused, rt.hlsl maps it to mad).
- Next: the network. Lite's convolutions run as T1 kernels (fg/dlssg/t1 templates, GLSL cooperative matrices);
  they need an HLSL form on AMD's WMMA intrinsics, which the engine already reaches on the game's own device through
  the reserved register space (engine/d3d12/ags_wmma.hlsli, coopmat_ags.hlsli). k_pooling / k_upscale /
  k_element_wise convert already. Then: run-time compilation and caching (dxcompiler), the whole list on DXIL with
  no Vulkan batch, the timing in game.

### 2026-11-11: DXIL route complete for FG Lite (default mode)

- **The network.** Lite's convolutions (T1 kernels, GLSL cooperative matrices on shared memory) convert to AMD's WMMA
  intrinsics through the engine's wrappers (engine/d3d12/ags_wmma.hlsli: matrixSharedLoad / Store, matrixConvert,
  matrixMultiplyAdd; the reserved register space works on the game's own device, no AGS device creation): the kernel's
  shared memory is AGS's matrixShared, f16 offsets / strides become words, matrix variables keep their type and use.
  Pointer accessors are parsed with balanced parentheses (addresses nest). A standalone test (wmma_test, plain D3D12
  device, the route's root signature) checks the product against the CPU; a plain-HLSL emulation (wmma_emul.hlsli,
  -DNVX_WMMA_EMULATE) passes the same test and serves to tell conversion bugs from AGS ones.
- **Found: AMD's D3D12 driver packs 2D thread groups into waves in tiles.** Probe (32x8 group, WaveSize 32): the wave
  holding thread 31 starts at thread 16 (16x2 tiles). Vulkan's subgroups are consecutive invocation indices, which the
  kernels rely on (subgroup ids, shuffles, matrix operations): the converted convolution came out 5.8 dB, every odd
  wave wrong (convcmp: one module on Vulkan and on D3D12 with the same random data). A 1D group's waves are
  consecutive (probe), so every kernel now runs as numthreads(BX*BY*BZ, 1, 1) with the local id rebuilt from the flat
  index: the convolution module is then **byte-identical** to the Vulkan route's (0 of 32768 outputs differ).
- **Whole frame on DXIL** (`[Host] Route=dxil`): DLSS-G's buffers in the pointer heap, every kernel a D3D12 dispatch
  in DLSS-G's own list, clears and the OutputReal copy plain D3D12 commands: **no Vulkan batch, no hand-off**.
  `translator/build_hlsl.py CACHE` writes every kernel's HLSL into CACHE/hlsl (105 of 128 files; not yet: the full
  model's T1 kernels with accumulator arrays and the exact-mode convolutions with element access, which keep the
  Vulkan route); the host compiles each kernel / variant / block shape on first use with `[Host] Dxc` (dxc.exe; 47-687
  ms each, 40 kernels 5.8 s once) into CACHE/dxil.
- Output, harness 4x Lite, default mode: generated frames 1-2 and OutputReal byte-identical to the Vulkan route, frame
  3 118.6 dB (a few bytes off by one). Exact mode: a hybrid for now (convolutions on Vulkan), >= 115 dB.
- **Speed, harness, --outreal (game-like), A B B A x3, GPU ms per real frame:**

| FG Lite | Vulkan route (default) | DXIL route | target | Linux |
|---|---:|---:|---:|---:|
| 2x | 2.880 | 2.522 | <= 2.9 | 2.86 |
| 4x | 3.824 | 3.494 | <= 3.9 | 3.83 |
| 6x | 4.931 | 4.473 | <= 4.9 | 4.81 |

  Default route unchanged (guards byte-identical). Next: the game.

### 2026-11-11: in game on the DXIL route; pacing; the GPU hangs

- **Game (owner), 4x, FG on DXIL, upscaler DXIL, HAGS off:** FG's GPU cost per real frame 4.23-4.50 ms, first evaluate
  p90 3.3-3.4 ms (the Vulkan graphics-family route: 13.0); d4r's Linux figure for this game at 4x is 4.2-4.5 ms. 64 real
  fps over a 92 fps base: +4.7 ms per real frame, FG's own cost. Owner: still uneven ("frames not evenly paced").
- **Pacing, PresentMon** (AMD Software's PresentMon-x64.exe, unelevated works for the game): presents are even (4x:
  3.39 ms +- 0.56) but on-screen times are not (+- 1.38 ms, 1% of frames shown <= 0.18 ms, 1% >= 8 ms). The game runs
  independent flip, sync interval 0, tearing, no VRR, on a 240 Hz display; 4x presented ~295 fps. At 3x (~196 fps):
  presents +- 0.53, on screen +- 1.35. The whole difference is the present-to-flip latency, which follows GPU completion:
  the GPU is busy ~93% of each frame and its work per frame varies (a real frame carries the game, the upscaler and FG's
  3 ms first evaluate). Not FG overhead: a GPU-bound, uncapped, no-VRR presentation.
- HAGS on (owner turned it on): presents in bursts (3x: +- 3.07 ms, 18.6% of intervals over twice the median, the
  zigzag in OptiScaler's frame-time graph). With an AMD Software 180 fps cap: +- 1.49 presents, +- 1.76 on screen,
  no frame shown under 3.38 ms. Recommended: HAGS off.
- **GPU hangs (two crashes, DXGI_ERROR_DEVICE_HUNG, LiveKernelEvent 141), both within the first FG frames.** Cause:
  in game (never in the harness) Kernel_ZeroBuffer and Kernel_InputMvecProcessing get pointers to buffers outside the
  pointer heap (0x27f71a000, 0x144160000), and a root UAV has no bounds: the access went to arbitrary GPU memory.
  Fixed: a launch whose pointer lies outside the heap keeps the Vulkan route (pointers: low half >= 1 MB, below 2^40;
  packed integer pairs such as 0x50_00000002 are not); every offset is clamped into the heap in rt.hlsl (nvx_off), so
  a stray address cannot leave it; buffers created through CreateCommittedResource1/2/3 inside DLSS-G's calls go to
  the heap too. A bounded view (descriptor heap or table) was tried instead of the clamp: ~0.6 ms per real frame
  slower at 4x (AMD's compiler uses faster loads and stores for an unbounded root buffer); rejected.
- Harness timings of the DXIL route are bimodal in this machine state (4x: median 3.58 in one set of runs, 4.18 with
  min 3.51 in another, same build; VRAM use 1.2 of 12 GB): not explained yet, the Vulkan route stays ~3.87.

## 2026-12-27: preset K's network on Linux (vkhip, RX 7700 XT gfx1101)

Goal: K's network cheaper with byte-identical output, by any technique. On Linux K runs d4r's native layers inside the
game's Vulkan list (vkhip), so the D3D12 goal's rules were applied to that route. Uncommitted working tree on main
185a6a9.

Environment: Linux 6.18.71-lts, Mesa 26.3.3 (RADV), ROCm 7.2.4 clang, GE-Proton11-3. Driver, clocks and power limits
untouched; no game used. Control: the release's mix of layers (enc3, enc4, dec5, dec4, dec3 from the accuracy set),
built from the same commit.

Method:
- Network bench: a Vulkan program around vkhip_net.cpp replays eight captured token frames per size, compares every
  byte of the head with the control's, then times A B B A rounds with GPU timestamps.
- Engine test: the D3D12 harness through Proton, moving scene, 160 frames, control / new / new / control, three
  rounds; external_network_wait and gpu_eval from D4R_PROFILE.
- Exactness: hashes of all 130 output frames per case. The history feeds the next frame, so it is covered too.

**Result, engine test** (us, median of the runs, p99 in brackets):

| Size | Network before | Network after | | Evaluation before | Evaluation after | |
|---|---:|---:|---:|---:|---:|---:|
| 1706x960 -> 2560x1440 | 1071.5 (1130) | 830.0 (908) | -22.5% | 1760 (1826) | 1518.5 (1599.5) | -13.7% |
| 1280x720 -> 2560x1440 | 1075.0 (1139.5) | 831.5 (906) | -22.7% | 1703 (1771) | 1460.5 (1535.5) | -14.2% |
| 1920x1080 -> 3840x2160 | 2121 (2260) | 1670 (1777.5) | -21.3% | 3758.5 (3893) | 3292.5 (3414) | -12.4% |
| 2560x1440 DLAA | 1074.5 (1129) | 863.5 (899.5) | -19.6% | 2043 (2114) | 1809.5 (1889) | -11.4% |
| 1138x640 -> 1707x961 | 585.5 (612.5) | 455.5 (481) | -22.2% | 871 (903.5) | 741 (774) | -14.9% |

The DLAA runs with the new layers spread over 806-892 us, the others within 4%. Network bench: 1137.4 -> 863.3 us at
1440p (-24.1%), 2296.6 -> 1734.9 at 4K (-24.5%), 607.6 -> 477.1 at 1707x961 (-21.5%), all bytes equal.

Identical in all 130 frames, control against new: HDR at the five sizes; LDR at 4K and DLAA; LDR into RGBA8, a reset
every frame, a render size that shrinks at frame 50 and the jitter scene at 1706x960 -> 1440p and 1138x640 -> 1707x961;
the all-accuracy set at the same two sizes. Video memory (module data and flags): +0.25 MB at 1440p output, +0.44 MB at
4K, +0.19 MB at 1707x961. Code objects of every other target (gfx1030, gfx1100, gfx1201), of the ZLUDA set and of
`D4R_K_HALF=0` are unchanged.

Per layer with barriers (us, 1440p): enc0 242.6 -> 185.3, enc1 144.2 -> 120.2, enc2 73.4 -> 52.9, enc3 50.5 -> 42.8,
enc4 29.0 -> 28.2, dec5 24.0 unchanged, dec4 28.6 -> 27.2, dec3 49.2 -> 42.8, dec2 71.2 -> 51.3, dec1 199.5 -> 153.8,
dec0 234.4 -> 178.2.

- **Kept: one token per lane in the outer six layers** (kernels/k/pwin_half.h). A wave32 v_wmma_f32_16x16x16_f16 on
  gfx11 is two independent half-wave products: a result lane reads 8 of the 16 rows from its own half, and the other
  rows are never read (1M results compared). The older layout gives both halves the same operands, so every result
  needs an exchange between the halves and a byte permutation before it can feed the next product. With one token
  per lane the f32 -> f16 conversions alone make the next operand. Same operands, K order and roundings. 1135.6 ->
  968.8 us (-14.7%).
- **Kept: register banks and delay hints after the compiler** (kernels/tools/wmma_banks.py). A product whose operands
  fall into the wrong register banks takes 34-35 clocks instead of 32. The tool renames registers in the compiler's
  assembly, writes new s_delay_alu hints and proves that every operand still reads the same value. Banks -1.3%, hints
  another -4.5% (971.9 -> 916.6 us together).
- **Kept: more operands requested ahead of the products** (eight weight operands instead of four, four shared-memory
  rows instead of two), -2.2% (912.7 -> 892.4 us).
- **Kept: the same idea for enc3, enc4, dec4 and dec3** (kernels/k/pwin_deep.h: the halves share 16 tokens and split a
  tile's 16 channels; compact loops), -2.2% (889.6 -> 870.5 us), -2.5% with the register tool.
- **Kept although each is within the noise alone:** GELU in level order (-0.7%), chained windows reading their layer's
  weights once while they wait (-0.3%), enc0 chained into enc1 (-0.6%). The last two together, A/B against the build
  without them: 865.9 -> 861.5 us (-0.5%, round medians spread by about as much).
- **Rejected, exact but not faster:** skipping encoder waves that lie outside the frame (0 to +3 us, three variants);
  fewer windows per processor through the shared-memory size (0 to +0.23%); the register tool on the unchanged dec5
  (-0.01%) and on the old deep layers (-0.19%); constant offsets folded into the loads alone (+1.2%); unrolled deep
  layers (+5 to +67 us); other group counts in the deep layers (+0.9% to +4.2%).
- **Rejected, not exact:** v_wmma_f16 accumulators (25% of the results differ); shorter or fused GELU and dot2 sums
  (other roundings). f32 accumulators in the deep layers round differently from the accuracy set.
- **Ruled out without a build:** wave64. A 64-lane WMMA does the same 4096 multiply-adds in 34 clocks, and conversions,
  packed f16 and fma do not issue two per clock. Instruction prefetch is already at the hardware's maximum.
- **GPU hang (05:41), then no further GPU run.** Next try: enc4, dec5 and dec4 split into one-wave tasks that use all 27
  processors and chain through flags without barriers (by arithmetic up to about 35 of 861 us). The first run faulted
  on pages near address zero, the graphics ring timed out after 10 s, and the driver reset the ring and recovered.
  Cause: the bench program was linked with an engine object from before the change, which passed the kernels no
  scratch memory and no window count, so they wrote through null pointers. It says nothing about the layout, which
  stays unmeasured and is not in the tree. Before another try: the kernels must return when their scratch pointer is
  null, and the bench must rebuild its engine object whenever the engine source changes.
- Timed-out waits were not counted by a debug build. Every wait is bounded, a timed-out one lasts over 0.1 s, and the
  longest network time in the 4770 profiled frames with the new layers is 2.0 ms.
- The no-barrier ceiling was not measured again; the earlier figure for the old layers is about 77 of 1101 us.

What is left (estimates): the task layout above (-10 to -12 us each for enc4, dec5 and dec4); weights of dec5 and dec4
read ahead by the layers before them (about 5 us, at most 8); dec1's attention heads one after the other to need less
shared memory (unknown). The products alone take about 572 us of the outer layers' 742 at 32 clocks each, the hardware's
peak rate, so exact work on the outer layers is nearly used up. Each remaining item is under 5% of the network.

To use it: `D4R_VKHIP_LAYERS=1 kernels/build.sh k DIR` (and the accuracy twin) builds the new layers for gfx1101 on Linux
by default; an installed K package keeps its old layers until it is built again.

## 2026-12-27: preset K's whole pass on Linux, the head's hand-over (vkhip, RX 7700 XT gfx1101)

Goal: the rest of the K pass cheaper with byte-identical output, 1440p output first. Same machine, rules and working tree
as the section above; its layers are the control here, so these gains come on top. No game used, no GPU hang or driver
message in this session.

Method:
- Pass bench: a Vulkan program around engine/game.cpp and vkhip_net.cpp runs whole K frames of a moving synthetic scene.
  It compares the output, all history images, the token feature and the tokens with the control's, frame by frame, and
  times the candidates in rotated order over several processes, with one timestamp per stage.
- Engine test: the D3D12 harness through Proton, control / new / new / control, three rounds at 1440p output, two for the
  other sizes, GPU time of the whole evaluation.

**Result, engine test** (us, median of the runs, p99 in brackets):

| Size | Before | After | |
|---|---:|---:|---:|
| 1706x960 -> 2560x1440 | 1502.8 (1583.0) | 1460.7 (1545.6) | -2.8% |
| 1280x720 -> 2560x1440 | 1448.0 (1528.0) | 1408.2 (1490.2) | -2.7% |
| 1920x1080 -> 3840x2160 | 3326.6 (3491.6) | 3214.4 (3391.9) | -3.4% |
| 2560x1440 DLAA | 1793.2 (1867.6) | 1744.6 (1821.5) | -2.7% |
| 1138x640 -> 1707x961 | 749.6 (775.9) | 739.3 (758.8) | -1.4% |

Repeated with the final build at 1440p output: -42.8 and -45.2 us. Video memory of the harness process: 492.4 -> 477.5 MB
at 1706x960 -> 1440p, 470.0 -> 453.2 MB at 1280x720 -> 1440p.

Identical: 130 of 130 output frames, HDR and LDR, at the five sizes through Proton; in the pass bench all frames and
history at nine sizes, HDR and LDR (24 frames each), and at three sizes with broken input values, resets, a shrinking
render size, display-resolution motion, the R11G11B10, RGB10A2 and RGBA8 stores, sharpness and pre-exposure (57 of 57
comparisons). A separate test of dec0's index and feature conversions found no difference in 52,428,800 values. The
SPIR-V of 140 other builds of the output stage, the preprocessed source of 168 (84 of them HLSL) and the machine code of
117 kernels for gfx1030, gfx1100, gfx1102, gfx1200, gfx1201 and the ZLUDA sets are unchanged.

- **Kept: the packed head** (kernels/k/pwin_half.h packed_head, output_k.comp K_PACKED_HEAD). dec0 already has the values
  from which the output stage makes a sigmoid argument and a table index per sub-block, so it writes those: 16 bytes per
  token instead of 64. It also writes the token feature, and the next input stage samples it through a linear image on
  the network's memory, so the output stage has one image store less. Pass bench: -31.7 us at 1706x960 -> 1440p and
  -36.0 at 1280x720 -> 1440p (24 processes); without the feature in place -22.0 and -23.5. A first version chose the head
  with a specialization constant; that changed the machine code of all 72 other pipelines compared, so the packed head
  is a build of its own.
- **Where the time is** (pass bench, 1706x960 -> 1440p, us): exposure 25, input 205, network 808, output 495. The output
  stage moves about 177 MB per frame (calculated), near what this memory delivers. The input stage takes 84 us with its memory
  traffic taken away and about 205 with it; a pass that only touches each cache line of its images takes 132.
- **Rejected, exact but not faster** (change of the pass at 1706x960 -> 1440p unless noted):
  - reading the output stage's images ahead: after dec0 -2 to -7 us; over dec0's window rows -5 to +4 (30% of the images
    cost dec0 38 us and save the output stage 37); during dec1 +5 to +7; during enc4, dec5 or dec4 +2 to +46, because the
    lines are gone again when the output stage starts;
  - reading the input stage's images ahead: before it +32, beside it +29, the two history planes alone -1 and +3;
  - the input stage's depth tile at the size the frame needs (24 or 20 texels, not 36): 0.0, and -2.2 at 1280x720. It
    does not wait for more waves: 9, 8 or 6 groups per WGP instead of 12 take the same time, 3 groups +94 us;
  - lossless compression (DCC) of the luma history: -13 to -20 alone but -4 to +2 on top of the packed head; of the
    colour planes: +8 to +18;
  - the chain's flags cleared with the frame's setup, and lighter barriers between the stages: -1.1 and -1.4;
  - other image offsets in memory, fewer groups in flight, the network's dead buffers used again (22 MB less memory): no
    change in time.
- **Not built, the bound is too small:**
  - the reconstruction filter's largest-tap fallback only where it is needed: without it at all (not exact) -2.4 and +1.2
    us, although it is a tenth of the stage's arithmetic;
  - a short path for the input stage's padded rows: leaving out 3 of the 48 group rows (not exact) saves 6.3 us, 4.9 of
    them in the stage;
  - weights and code of the next layers read ahead: every layer run twice in a row is 19.6 us faster the second time over
    all 14 dispatches, 11.3 of them in enc4, dec5 and dec4;
  - the input stage beside enc0, or the output stage beside dec0: streaming the input stage's 48 MB beside enc0 costs 92
    us of the 132 it takes alone (42 of 105 at 1280x720), beside dec0 87. With the stages' own arithmetic on top this
    leaves an estimated 30 us at 1706x960 and 60 at 1280x720 at best. No stages were overlapped in this session.
- **Measured wrongly once:** two builds of a read-ahead shader were compared that turned out to be the same file, since
  the build script did not pass the define on. The numbers above are from the repeat with a check that the files differ.

What is left (estimates): enc4, dec5 and dec4 as one-wave tasks (up to about 35 us; see the GPU hang above before another
try); overlapping the stages as bounded above; the read-ahead of weights (about 5 us); the padded rows (at most 5 us); the
exposure's serial sum (1 to 3 us). Each is under 5% of the pass.

To use it: build the K layers for gfx1101 on Linux as above and package them with `compile_k.py --hip`; the DLL has to be
built from this tree as well. An older DLL ignores the new files, and an older package keeps the 32-value head.

## 2026-12-27: presets M and L, frame generation and RR F on Linux (RX 7700 XT gfx1101)

Goal: the techniques that made K faster, tried on M, L, FG Full and Lite, and RR F exact and fast; byte-identical output
of each variant, 1440p output first. Same machine and rules as the sections above, uncommitted working tree on main
185a6a9. No game used, no GPU hang or driver message.

### Presets M and L (vkhip)

Method: the D3D12 harness through Proton, control (HEAD's layers) / new / new / control, a dropped warm-up run first, 160
frames per run, three rounds at 1440p output and two at the other sizes; hashes of 130 output frames for exactness.

**Result** (us, median of the runs, p99 in brackets):

| Preset, size | Network before | Network after | | Evaluation before | Evaluation after | |
|---|---:|---:|---:|---:|---:|---:|
| M 1706x960 -> 2560x1440 | 4430 (4980) | 3939 (4400) | -11.1% | 5783 (6375) | 5280 (5812) | -8.7% |
| M 1280x720 -> 2560x1440 | 2542 (2804) | 2172 (2455) | -14.6% | 3525 (3841) | 3159 (3475) | -10.4% |
| M 2560x1440 DLAA | 10184 (10808) | 8448 (8854) | -17.0% | 13111 (13733) | 11514 (11965) | -12.2% |
| M 1920x1080 -> 3840x2160 | 5615 (6065) | 4763 (5127) | -15.2% | 7983 (8457) | 7137 (7562) | -10.6% |
| M 1137x641 -> 1706x962 | 2086 (2316) | 1798 (1948) | -13.8% | 2668 (2932) | 2384 (2542) | -10.7% |
| L 1706x960 -> 2560x1440 | 7239 (8119) | 6388 (6959) | -11.8% | 8861 (9759) | 8024 (8611) | -9.5% |
| L 1280x720 -> 2560x1440 | 4206 (4917) | 3809 (4404) | -9.5% | 5300 (6014) | 4904 (5543) | -7.5% |
| L 2560x1440 DLAA | 16121 (16700) | 14497 (15103) | -10.1% | 19488 (20064) | 17857 (18424) | -8.4% |
| L 1920x1080 -> 3840x2160 | 9160 (9706) | 8174 (8793) | -10.8% | 11969 (12513) | 10999 (11598) | -8.1% |
| L 1137x641 -> 1706x962 | 3388 (3694) | 3014 (3310) | -11.1% | 3976 (4285) | 3594 (3899) | -9.6% |

The new M layers spread by 4.5% between runs at 1706x960 -> 1440p, the others by 0.1 to 3.3%.

Identical, 130 of 130 frames, for M and L: HDR and LDR at 1706x960 -> 1440p, 1280x720 -> 1440p, 1080p -> 4K, DLAA, 1137x641
-> 1706x962 and 1001x563 -> 1502x844; a reset every frame at 1706x960 -> 1440p. Unchanged from HEAD's builds: gfx1100, gfx1151 and
gfx1200 sets, gfx1102's L stages, the accuracy sets, the sets without `D4R_VKHIP_LAYERS` and `D4R_SWIN_LEAN=0`. Video memory of
the harness process at 1706x960 -> 1440p: M 502.6 -> 496.3 MB, L 709.9 -> 703.5 MB.

- **Kept: barriers that leave the cache alone** (kernels/m/swin_lean.h lean_sync). `__syncthreads()` fences all memory, which
  on gfx11 in WGP mode drops the vector L0 cache, 26 to 29 times per block, with the weights in it. The blocks only pass
  shared memory between their waves, so the fence covers only that.
- **Kept: operands requested ahead of the products** (lean_gemm): weight tiles four ahead, activations two ahead, the first ones
  before the barrier. Two to six weight tiles and two or three activations measured the same within the noise.
- **Kept: fewer operations around the products**: constant offsets from one base per stage, transposed scores (one exchange
  between lanes for the softmax sum, not four per pair), the hardware's f16 reciprocal and reciprocal square root (equal to
  the rounded f32 divisions for all positive halves), e4m3 codes with one fma, a GELU of seven operations.
- **Kept: register banks and delay hints** (kernels/tools/wmma_banks.py, as for K), which now also drops packs that put a
  register's halves back where they are. K's machine code is unchanged by that.
- **Rejected, no difference beyond the noise:** a four-lane second norm; other read-ahead depths; a longer search for the
  register assignment.
- **Not built, the bound is too small:** L's outer encoder and decoder in K's half-wave layout. They have one barrier, no bank
  conflicts and no spills already; an estimated 2 to 3% of L. They only take the shorter packing and GELU.
- **Measured wrongly, corrected:**
  - the first run on a cold card is faster, which favoured whichever build ran first; the bench now drops a warm-up run;
  - an odd-size check at 1138x640 -> 1707x961 did not test these layers: M and L refuse odd output sizes, and the frames came
    from the CUDA fallback. The bench now fails when the fallback runs, and the odd sizes above are ones the engine takes.
- **Found on the way, not changed:** on that CUDA fallback, 4 of about 120 runs with the CPU overloaded showed one frame that
  equals the output four frames earlier; the next frame is right again. The path keeps four output slots, and the game's queue
  waits for the frame's completion word with a bounded poll. The one such frame that was timed took 119 ms instead of 4, so
  the likely cause is that the poll gave up and the slot's old picture was shown. Not proven.
- A render size that changes while the game runs still moves M and L to the CUDA fallback, as before.

Outside the network (us at 1706x960 -> 1440p): M input 374, expansion 257, reconstruction 687; L 480, 375, 745. Not worked on.

### Frame generation (DLSS-G 310.9.16 through nvxrt, RADV)

Whole frame, GPU ms per real frame at 2560x1440, median, three rounds, each side's runs within 1%:

| Model, mode | Before | After | |
|---|---:|---:|---:|
| Full fast 2x | 2.769 | 2.236 | -19.2% |
| Full fast 4x | 5.893 | 4.385 | -25.6% |
| Full exact 4x | 6.634 | 5.462 | -17.7% |
| Lite fast 2x | 1.511 | 1.465 | -3.0% |
| Lite fast 4x | 2.114 | 2.062 | -2.5% |
| Lite exact 4x | 2.642 | 2.589 | -2.0% |

Every generated frame identical, fast and exact, at 2x, 4x and 6x (Full), 1080p, 2554x1438 and 4K, and with a captured game's
inputs. `NVX_T1_SWEEP=0` builds the earlier kernels, file for file.

- **Kept: the convolutions as row sweeps** (fg/dlssg/t1/_sweep.py, _dl1_sweep.py). A wave keeps its weights in registers and
  walks down the rows; one input tile serves three products and goes from memory straight into the matrix registers.
- **Kept: DL2Net's eight chained convolutions as one ordered task list** (_tasks.py) without grid barriers; every wait is bounded
  and only for earlier tasks.
- **Kept: the merge and the first convolution in one launch** (_merge.py); **packed images** between the blend, pull and push
  passes (pipe_packed.py); the motion splat with one wave per tile (pipe_scatter.py); the RDNA4 forms of the unpack-pull and
  downsample passes on RDNA3.
- Lite uses few of these passes. Its largest, BlendCandidatesFGLite (3 x 152 us at 4x), waits for texture reads.

### RR F, exact and fast

- **Rejected: the stages as compiled HIP kernels with the register tool.** 11 of the 15 stages build without scratch memory, and
  the tool removes nearly all their bank conflicts (dec3_0: 424 -> 0). GPU ms per frame, replay, two rounds:

  | Model, size | Vulkan stages | HIP | HIP with banks |
  |---|---:|---:|---:|
  | fast 1706x960 -> 1440p | 12.87 | 14.49 | 14.29 (+11.1%) |
  | fast 1280x720 -> 1440p | 7.53 | 8.35 | 8.23 (+9.4%) |
  | exact 1706x960 -> 1440p | 15.90 | 18.07 | 17.78 (+11.8%) |
  | exact 1280x720 -> 1440p | 9.09 | 10.31 | 10.11 (+11.2%) |

  No large stage is faster than RADV's code in either model. The tool itself brings 1 to 2%.
- **Ruled out by counting RADV's code:** 95 to 100% of its products do have the bank conflict, but the register assignment is
  the driver's, and the gain would be about the tool's 1 to 2%. No barrier drops the cache there. The stages that take
  most of the time run at 70 to 100% of what the vector units can issue, so M's read-ahead has little to win.
- Exchanges between the wave's halves, which cost K so much, are about 1% of these stages' cycles.

What is left (estimates): a table lookup's address in RR F's MLP takes two operations that could be one (about 1%, not
reachable from GLSL); L's outer layers (2 to 3%); M's and L's stages around the network, untried.

To use the M and L layers: `D4R_VKHIP_LAYERS=1 kernels/build.sh m DIR` for gfx1101 on Linux, then `compile_m.py --hip DIR`.

## 2026-12-28: the Linux work of 2026-12-27 on native Windows (RX 7700 XT gfx1101)

Goal: M, L, K and frame generation on native Windows with what made them faster on Linux, output byte-identical to what the same
route gives today. On main 8a5b1e9.

Environment: Windows 11 Pro 26300, AMD driver 32.0.32031.5009 (2026-12-12), HAGS off (HwSchMode 1), clocks and power limits
untouched. Kernels: ROCm 7.14's clang 23.0.0git, the compiler of the installed packages. Shaders: the release's dxc.

Method:
- Two runtime folders outside the repo: control (8a5b1e9 without the Linux work) and new. They share the D3D12 stages, built
  from the installed models' weights; the HIP layers and the DLLs differ. The control's M layers are, code byte for code byte,
  the ones the installed package has.
- Exactness: a SHA-256 of every output frame, 128 moving frames with a history reset every 50, control against new.
- Time: d3d12_dlss_harness, GPU time around EvaluateFeature, 160 frames without the first 40, control / new / new / control,
  three rounds, the order flipped every round. Medians of the runs, p99 in brackets.
- A new kernel's first run is 3 frames, alone, first with D4R_HIP_M_CHAIN=0 (barriers, no waits between layers), then with the
  chain. After every run the event log is read for driver events, by record number: the PC's clock was set back by 5 hours
  during a run (time sync), and a check by time then failed and stopped the session although nothing was wrong.

`v_permlanex16` returned right values in all 256 lanes: as the compiler's builtin, as the lean layers' asm and through every helper
the M and K layers use. The Windows trap that kernels/common/wave32_exchange.h works around does not show with this driver.

### Preset M (d3dhip, D4R_SWIN_LEAN=1)

GPU ms per evaluation:

| Size | Before | After | |
|---|---:|---:|---:|
| 1706x960 -> 2560x1440 | 7.161 (7.285) | 6.236 (6.398) | -12.9% |
| 1280x720 -> 2560x1440 | 4.397 (4.583) | 3.856 (4.001) | -12.3% |
| 1920x1080 -> 3840x2160 | 9.926 (10.081) | 8.648 (8.862) | -12.9% |
| 2560x1440 DLAA | 14.821 (15.113) | 12.817 (13.127) | -13.5% |
| 1477x831 -> 2216x1246 | 5.361 (5.516) | 4.623 (4.747) | -13.8% |

Runs of one side lie within 1.3% of each other; the control against itself: +0.1%. All frames identical at the five sizes, HDR
and LDR. Video memory -5.2 MB.

- **Kept: the lean Swin layers** (kernels/m/swin_lean.h with kernels/tools/wmma_banks.py). No layer uses scratch memory; dec2, enc1
  and enc2 did before (168, 128 and 8 bytes). VGPRs, before -> after the register tool: dec1 136 -> 119, dec2 192 -> 172, enc1 192 ->
  185, enc2 192 -> 175, tube 155 -> 184. The tool leaves 2 to 4 slow products per layer (98 to 246 before).
- An output with an odd width or height has no preset M on this route (K runs it), so the odd size is an odd render size.

### Preset L (d3dhip, D4R_SWIN_LEAN=1)

GPU ms per evaluation:

| Size | Before | After | |
|---|---:|---:|---:|
| 1706x960 -> 2560x1440 | 10.955 (11.126) | 9.988 (10.125) | -8.8% |
| 1280x720 -> 2560x1440 | 6.618 (6.801) | 6.081 (6.228) | -8.1% |
| 854x480 -> 2560x1440 | 3.468 (3.550) | 3.152 (3.249) | -9.1% |
| 1920x1080 -> 3840x2160 | 14.694 (15.006) | 13.532 (13.744) | -7.9% |
| 2560x1440 DLAA | 23.375 (24.105) | 21.389 (21.840) | -8.5% |
| 1477x831 -> 2216x1246 | 8.277 (8.432) | 7.585 (7.718) | -8.4% |

Runs of one side lie within 0.9% of each other. All frames identical, HDR and LDR; 854x480 was compared in HDR only. Video
memory -5.3 MB.

- **Kept: the lean Swin layers**, the same change as for M.

### M and L: the lean layers are the Windows default

After the checks above `D4R_SWIN_LEAN=auto` also covers Windows hosts, for gfx1101's fast Swin layers with `D4R_VKHIP_LAYERS=1`: what
package_release_windows.sh builds. The default build has, in code and kernel descriptors, the layers that were measured; those for
gfx1100 and gfx1201 equal the last commit's. `D4R_SWIN_LEAN=0` brings the earlier layers back. Preset L's two vkhip stages keep
their earlier code on Windows: not measured there. `D4R_K_HALF` stays off on Windows (preset K's default there is the DXIL network).

### Preset K (d3dhip, D4R_D3DHIP_K=1, D4R_K_HALF=1)

GPU ms per evaluation. This route is off by default:

| Size | Before | After | |
|---|---:|---:|---:|
| 1706x960 -> 2560x1440 | 2.206 (2.317) | 1.919 (1.993) | -13.0% |
| 1280x720 -> 2560x1440 | 2.138 (2.242) | 1.852 (1.955) | -13.4% |
| 1920x1080 -> 3840x2160 | 4.406 (4.545) | 3.836 (3.989) | -12.9% |

Runs of one side lie within 1.4% of each other. All frames identical in HDR and LDR at these sizes and at 1477x831 -> 2215x1247,
and in HDR at 2560x1440 DLAA. Not run: DLAA in LDR, times at DLAA and at the odd size. Video memory unchanged.

The default DXIL network against the new HIP layers, both on the new runtime:

| Size | DXIL (default) | d3dhip, new layers | |
|---|---:|---:|---:|
| 1706x960 -> 2560x1440 | 1.713 (1.772) | 1.919 (2.008) | +12.1% |
| 1280x720 -> 2560x1440 | 1.650 (1.699) | 1.851 (1.964) | +12.2% |

- **Exact and faster on its route, but no reason to change the default**: DXIL stays faster at both 1440p sizes, uses about
  206 MB less video memory, and its picture is not byte-identical to the HIP layers'.
- With the new layers at 1706x960 -> 2560x1440 the stage profile gives 1.17 to 1.22 ms from the hand-off to the network and back,
  0.53 ms for the output filter and 0.15 to 0.18 ms for the input.
- Not tested: vkhip (Vulkan games).

### Preset K inside the game's command list (d3daco, D4R_D3DACO_K=1): works after a build fix

GPU ms per evaluation, the same DLL on both sides, the new layers (D4R_K_HALF=1) in d3daco:

| Size | DXIL (default) | d3daco | |
|---|---:|---:|---:|
| 1706x960 -> 2560x1440 | 1.712 (1.760) | 1.682 (1.727) | -1.7% |
| 1280x720 -> 2560x1440 | 1.649 (1.711) | 1.614 (1.665) | -2.2% |

- Runs of one side lie within 0.4% of each other. At 1440p Quality it is 0.24 ms faster than d3dhip with the same layers (1.919).
- Byte-identical to d3dhip: 128 frames each in HDR and LDR at both sizes; 3 frames at 640x360 -> 1280x720 with the old and with the
  new layers. Not identical to DXIL, as d3dhip is not.
- Video memory +31 MB over DXIL (d3dhip: +206 MB). Creation takes 0.13 to 0.24 s, most of it for the Vulkan driver's container.
- No driver events. Not run: 4K, DLAA, odd sizes, times in LDR, any game.
- The gain over DXIL is small and the picture changes with it: the default stays DXIL unless the maintainer decides otherwise.

Before the fix:

- Two runs of 3 frames, 640x360 -> 1280x720, the old K layers. Both died on the CPU in the first EvaluateFeature: access violation,
  execute address 0x7ffc835e0000, in no loaded module. The device was not removed, every submitted fence had completed, no driver
  events. The network's setup had not begun.
- **Cause, by the second run's call stack: the build.** AMD's two driver interfaces (IAmdExtFactory, IAmdExtDevice5) were declared in
  an unnamed namespace. g++ -O2 (16.2.0) sees that no class in the file implements them, turns each call into __cxa_pure_virtual
  and drops the code behind it; the symbol is weak and missing in the DLL, so the call leaves the image. A DLL built this way
  cannot run the route on any card. With -fno-devirtualize the call is right.
- **Fixed** in engine/d3d12/aco_net_d3d12.cpp: the interfaces are out of the unnamed namespace. Calls that leave the image, by
  disassembly: 2 before, both in this route, 0 after; d4r_hip_net.dll has none.
- Checked without the GPU: the loader patches every data address of the old and new layers (0 wrong); none uses scratch memory or
  other user SGPRs.

### Frame generation (DLSS-G 310.9.16, D3D12 route, normal mode): sweeps and image passes ported

Two switches, on for RDNA 3 on Windows once the checks below had passed: `NVX_HLSL_RDNA3_SWEEP=0` (build_hlsl.py) and
`NVX_T1_WIN_IMAGES=0` (t1_apply.py), when the kernel cache is built, bring back every generated source as it was.

GPU ms per real frame, p99 in brackets, medians of three rounds (control / new / new / control, 250 frames each):

| Model, mode | Size | Before | After | |
|---|---|---:|---:|---:|
| Full 2x | 1280x720 -> 2560x1440 | 3.725 (4.130) | 3.116 (3.516) | -16.3% |
| Full 4x | 1280x720 -> 2560x1440 | 7.905 (8.386) | 6.179 (6.635) | -21.8% |
| Full 6x | 1280x720 -> 2560x1440 | 12.162 (12.749) | 9.281 (9.793) | -23.7% |
| Full 2x | 1706x960 -> 2560x1440 | 3.760 (4.162) | 3.144 (3.541) | -16.4% |
| Full 4x | 1706x960 -> 2560x1440 | 7.972 (8.438) | 6.221 (6.663) | -22.0% |
| Full 2x | 2560x1440 DLAA | 3.803 (4.206) | 3.205 (3.596) | -15.7% |
| Full 2x | 1277x719 -> 2554x1438 | 3.739 (4.150) | 3.131 (3.524) | -16.3% |
| Full 2x | 960x540 -> 1920x1080 | 2.226 (2.629) | 1.918 (2.309) | -13.8% |
| Full 2x | 1920x1080 -> 3840x2160 | 5.010 (5.444) | 4.235 (4.648) | -15.5% |
| Lite 2x | 1280x720 -> 2560x1440 | 2.181 (2.571) | 2.096 (2.486) | -3.9% |
| Lite 4x | 1280x720 -> 2560x1440 | 3.146 (3.533) | 2.950 (3.347) | -6.2% |

Runs of one side lie within 0.3 to 1.5% of each other. Video memory: Full +7.2 MB (571.7 -> 578.9 at 1440p 2x), Lite unchanged.

How the steps added up at 1280x720 to 2560x1440, each against the one before (Full, ms per real frame):

| Step | 2x | 4x |
|---|---:|---:|
| five pooling convolutions as row sweeps | 3.731 -> 3.509 (-6.0%) | 7.949 -> 7.293 (-8.3%) |
| packed images between blend, pull and push | 3.513 -> 3.327 (-5.3%) | 7.297 -> 6.755 (-7.4%) |
| motion splat, unpack-pull (and downsample, dropped later) | 3.324 -> 3.241 (-2.5%) | 6.746 -> 6.543 (-3.0%) |
| three upsampling convolutions (with a fourth, dropped later) | 3.248 -> 3.162 (-2.6%) | not measured alone |

- **Kept: eight of DL2Net's convolutions as row sweeps** (fg/dlssg/translator/rdna3_sweep.py), after t1/_sweep.py's idea but
  written for gfx11's register layout and 32 KB of shared memory. Per kernel at 2x, us: block 1 conv0 173 -> 48, convPre
  115 -> 48, block 0 conv0_c8 46 -> 29, block 1 conv1 27 -> 16, block 0 conv1 23 -> 23; the upsampling ones block 1 bot1 138 -> 82,
  block 1 bot0 94 -> 45, block 0 bot1 62 -> 48.
- **Kept: packed images** (t1/pipe_packed.py) between OutputPull (391 -> 345), BlendCandidatesFused (339 -> 316) and
  OutputPushFine (134 -> 41). All three convert or none: build_hlsl.py leaves the set to the Vulkan route when one fails.
- **Kept: the motion splat with one wave per tile** (t1/pipe_scatter.py, 210 -> 153) **and the unpack-pull pass** (108 -> 73).
- **Compiled at install.** The sweeps take dxc 0.3 to 4 s each, 42 s for the first five as straight code and about 10 s once
  their rows were a loop; today's five take 1 s. A game would stand still for that on the first use. build_hlsl.py now
  compiles them itself when dxc is on PATH (the installer's), four at a time: files byte-identical to the host's own.
- **Not kept: block 0 bot0** (64 input channels). Its weights do not fit in a wave's registers; read again for every tile it got
  slower: 63 us today, 97 with 4 rows a tile, 171 with 8, 161 with 10.
- **Not kept: downsample** (202 -> 201). **Not kept: one code path for the inside and the edge** of the image: compiles in 4 s
  instead of 10, but the frame is 2.8% (2x) and 3.8% (4x) slower.
- Not ported: the four DL1Net kernels of t1/_dl1_sweep.py take 92 us together here, 3% of the frame. The DL2Net task list and the
  merged first convolution are launch groups, which the D3D12 route does not start.

Checks. On the CPU (WARP with a 32-lane emulation of the matrix layout): old and new kernel on the same random memory, the whole
memory compared, at five sizes with subnormal and large values, infinities, NaNs and large terms that cancel. Identical, nothing
written outside the output. Those last terms were added because the first inputs did not notice two swapped products.
On the GPU, a SHA-256 of every generated frame, 128 moving frames with a history reset every 50, today's kernels against the
new ones: identical at every row of the table, and for Full 2x with HDR10 input and in exact mode. 2944 generated frames, the
intended kernels ran as D3D12, no driver events.

- **The Vulkan route** ([Host] Route=vulkan, Vulkan games, and any kernel that fails as D3D12) gets the image passes, not the
  sweeps: Full 2x 6.605 -> 6.330 ms (-4.2%), 4x 15.376 -> 14.616 (-4.9%), identical for Full 2x and 4x, Lite 2x and exact mode.
- The second generated frame after a start differs from run to run on the Vulkan route with the unchanged kernels too (five runs,
  five pictures); every other frame is stable. Not new, not looked into.
- **Caught before it shipped:** the all-or-none rule for the packed images went by kernel name and took three D3D12 kernels away
  from RDNA 4, whose own T1 kernels of the same names rely on the plain fallback. It now looks for the blend's T1 file, which
  only the packed set has. Caches built for RDNA 4 and, with both switches off, for RDNA 3 equal the last commit's file for
  file, rt.hlsl (three unused functions more) apart; the 101 RDNA 4 kernels that compile at a fixed test shape give the same DXIL.
- The first 128-frame comparison was worthless: the test program copied only the last frame back, so 128 equal hashes were
  two pictures. Every result here counts distinct frames.
- The first runs of Full used 310.7.0 from an old folder; the release installs 310.9.16. The table is 310.9.16.
- Exact mode: its convolutions run on the Vulkan route, so only the image passes change there, and its second frame varies.
- HDR was tested as RGB10A2 with `DLSSG.ColorBuffersHDR` = 1, not as FP16. Not tested: a real game, other RDNA 3 chips.

## 2026-12-28: frame generation on RDNA 4 under Windows (RX 9070 XT gfx1201)

Environment: AMD driver 32.0.32031.5009, HAGS on, DLSS-G 310.9.16, D3D12 route, normal mode. The card is undervolted and its
memory overclocked, so compare within the tables only. Harness, 1280x720 to 2560x1440, 12 recorded game frames in a loop,
two in flight, GPU ms per real frame, medians of 1200 to 2200 frames in the order before / after / after / before.

### One wait per launch

DLSS-G records barriers of its own between its launches: one call with the UAVs the last kernel wrote, then one call per state
change. The host adds its UAV barrier to those, and the GPU goes idle at each call. The host now holds DLSS-G's back and records
them in one call with its own, before the next launch.

| | before | after | |
|---|---:|---:|---:|
| Full 2x | 1.454, 1.456 | 1.409, 1.409 | -3.2% |
| Full 4x | 2.898, 2.899 | 2.814, 2.815 | -2.9% |
| Lite 2x | 0.932, 0.931 | 0.905, 0.905 | -2.9% |
| Lite 4x | 1.228, 1.227 | 1.197, 1.197 | -2.5% |

- **Kept.** Every generated frame is byte-identical: Full 2x, 3x, 4x and 6x, Lite 2x and 4x, at 1080p, 1440p, 3440x1440 and 4K,
  with 310.9.16 and (Full 2x) 310.9.1, on the harness's scene and on recorded frames.
- Little more to gain there: without any barrier (wrong frames) Full takes 8% less at 2x and 11% less at 4x than before.
- Not measured on RDNA 3, which takes the same code. D3D12's debug layer was not installed, so it has not seen the new calls.

### The camera's motion behind OptiScaler's flip meter output

The flip meter output passes an identity as ClipToPrevClip and PrevClipToClip, so DLSS-G takes a turning camera for a still one.
It does pass the camera's place, axes, near and far plane and field of view, and two frames of those give both matrices
(`camera_fix.h`). Measured against real frames: every other frame of five recorded Cyberpunk 2077 scenes was left out and
generated, nine a scene (1706x960 to 2560x1440). dB to the frame that was left out:

| | clip01 | clip02 | clip03 | clip04 | clip05 | mean |
|---|---:|---:|---:|---:|---:|---:|
| Full, the game's matrices | 31.80 | 32.81 | 41.77 | 38.10 | 30.74 | 35.04 |
| Full, identity (before) | 30.97 | 32.49 | 41.48 | 37.88 | 30.60 | 34.68 |
| Full, rebuilt (after) | 31.80 | 32.80 | 41.76 | 38.10 | 30.73 | 35.04 |
| Lite, the game's matrices | 31.37 | 32.51 | 40.03 | 37.65 | 30.56 | 34.42 |
| Lite, identity (before) | 30.43 | 32.42 | 39.78 | 37.45 | 30.34 | 34.08 |
| Lite, rebuilt (after) | 31.37 | 32.50 | 40.02 | 37.65 | 30.56 | 34.42 |

In the twentieth of the picture that differs most the loss is larger: 21.30 to 19.97 dB for Full in clip01.

- **Kept, behind a check.** Games may put anything into those fields: DLSS-G computes the same frames whatever they hold. So
  the host copies 27 rows of depth and motion vectors now and then and looks 128 evaluates later what the rebuilt motion leaves
  of the picture's. In these scenes that is 0.01 to 0.08 of 4 to 22 pixels. The same camera mirrored, upside down or always in
  one place has to leave more than a fifth in at least one of the pictures, or nothing is used.
- What the check refused with recorded frames: right, up or forward axis the other way round, a near plane ten times too far, a
  place that never changes. The first version asked for vertical motion instead of ruling out the upside-down camera; a walk
  over a floor has that too, and the camera passed (`test_dlssg_camera.py`).
- Callers with matrices of their own get the same frames as before, bit for bit.
- Not covered: OptiScaler's DLSSG output (the textures' states are not known there), and callers without a camera.

### The game's own camera motion (OptiScaler patch 0010)

Phantom Blade Zero hands its camera's motion to Streamline, and OptiScaler's flip meter output dropped it. With 0010 DLSS-G gets
it. 24 recorded scenes of 16 real frames in a row (2560x1440 HDR10 from 1280x720), every other frame left out and generated:
30.94 to 30.99 dB on average against the frames left out, 0.46 and 0.27 dB more in two quick turns, 0.03 dB less at worst. It
ran in the game for five minutes.
### Frame pacing by AMD's driver

In a game the presents are even, but a frame appears when the GPU is done with it (Ghost of Tsushima, 2026-11-11). AMD's driver
can hold it back until its time has come: OptiScaler's flip meter output asks for that. `install.cmd -FramePacing driver` sets
it up for a game with its own DLSS-G, `normal` goes back (`packaging/windows/fg_install.py`, `packaging/plugin.settings`).

**In a test program:** Streamline 2.14.16 with Reflex, full screen (borderless) at 2560x1440, V-Sync off, 144 Hz
without VRR, limited by the GPU at 60 real / 120 shown fps, runs of 3 s. Time between two shown frames (PresentMon) against the
steps around it, and the way from the start of the game's frame to the screen, by a mark in the picture:

| | off by, mean | p95 | to the screen, real / generated |
|---|---:|---:|---:|
| normal (Streamline, LatencyFlex) | 1.01 to 4.3 ms | 3.6 ms and up | 46.3 / 50.8 ms |
| driver, LatencyFlex | 0.03 to 0.08 ms | 0.12 ms and up | 63.7 ms |
| driver, LatencyFlex 2 | same | | 33.5 ms |
| **driver, Anti-Lag 2 (what the installer sets)** | same | | **31.9 ms** |
| driver, XeLL | same | | 64 ms |
| frame generation off | | | 45.5 ms |

With d4r's own installers and a chat program that redraws its window on a second screen about 40 times a second:

| | normal | driver |
|---|---:|---:|
| full release, off by | 1.88, 1.53 ms | 0.45, 0.57, 0.51, 0.59 ms |
| full release, to the screen | 50.1 ms | 32.9 to 34.6 ms |
| plugin, off by | 2.18, 1.44 ms | 0.47, 0.61, 0.61, 0.19, 0.56, 0.46 ms (one more run with a stall: 0.94) |
| plugin, to the screen | 50.0 ms | 31.9 to 34.6 ms |

- The frame rate is the same on both routes, and so is the game's part of the GPU's time.
- The generated frames sit in the middle of the interval on both. None is shown out of order, and none twice, except where the
  test's mark jumps back to its start.
- **Opt-in.** It makes one generated frame per real one (a game that asks for 4x gets a clean 2x), and it stops with anything
  over the game. The driver allows more frames only with `Gmx_DriverFramePacingMaxGenFrames` in the
  registry, which was not tried.
- V-Sync on: uneven (26 %) on a fixed 144 Hz, which 120 fps do not fit into.
- Why the second screen costs evenness is not clear. The driver's times are 0.3 to 0.6 ms off while the desktop's compositor
  works, and 0.03 to 0.08 ms when nothing else draws. Older builds of the host and the test program behave the same, and frames
  next to a repaint are only a little worse than the others (0.39 against 0.31 ms).
- With Anti-Lag 2 the first quarter of a second after frame generation starts is slower.
- OptiScaler's fixed output rate (`[FlipMeter] TargetFps`) does not work with DLSS-G: it needs a generator that can place a frame
  at any time between two real ones.

**In two games**, RX 9070 XT, 2560x1440, DLSS-G 310.9.16 at 2x. Cyberpunk 2077's benchmark with path tracing and Ray
Reconstruction F at Quality, 64 s a run, one to four runs each; steps against the average of those around them:

| | real / shown fps | steps off by | real frame to the screen |
|---|---:|---:|---:|
| no frame generation, Anti-Lag 2 | 51.5 | 0.7 % | 37 to 38 ms |
| normal, Anti-Lag 2 | 47.1 / 94.2 | 13 to 15 % | 61 ms |
| normal, LatencyFlex 2 | 47.1 / 94.2 | 13 % | 52 ms |
| **driver, Anti-Lag 2** | 47.1 / 94.2 | 2 % | 53 ms |
| driver, LatencyFlex 2 | 47.2 / 94.4 | 2 % | 52 ms |

- What the installer sets for the normal pacing (LatencyFlex, `LowLatencyOutput=2`) makes this game wait 50 ms a frame: 20 real
  fps. LatencyFlex 2 (`8`) does not.
- With the driver's pacing PresentMon shows part of the frames one real frame too early; the table has the delay from
  OptiScaler's log.
- Phantom Blade Zero, 20 s of play each, Anti-Lag 2: 123 fps and 13.1 % off without frame generation; with it and the driver's
  pacing 211 shown fps and 10.1 %, or a steady 180 and 7.6 % with OptiScaler's `FramerateLimit=180`. The normal pacing was not
  tried there.

### The HUD

DLSS-G's full model has a second way to work, for pictures with a HUD ("UI recomposition", chosen when the feature is made). It
wants to know how much of the scene the HUD covers. Phantom Blade Zero and Cyberpunk 2077 do not say, but hand over their
picture without the HUD. `hud_coverage.h` works the coverage out from that: where the HUD stays as it is, the finished picture
changes by "through" times what the picture without the HUD does. The scenes above, the last four of the eight frames, dB to the
frame left out and pixels more than 16 of 255 off:

| Phantom Blade Zero, 12 fights and runs | the HUD (2.3 % of the screen) | 20 px around it | the rest | all |
|---|---:|---:|---:|---:|
| before | 30.31, 6.76 % | 26.46, 18.90 % | 27.98, 12.02 % | 27.96 |
| **coverage from two frames (after)** | 32.41, 4.23 % | 27.68, 14.85 % | 27.99, 12.00 % | 28.03 |
| the least coverage the colours of one frame allow | 27.87, 12.54 % | 27.69, 14.83 % | 27.99 | 27.96 |
| the HUD taken out before DLSS-G and laid over its frames | 31.81, 4.86 % | 27.55, 15.27 % | 27.99 | 28.02 |

| Cyberpunk 2077 with a made-up HUD, 11 frames | letters | grey box | see-through map | 20 px around | all |
|---|---:|---:|---:|---:|---:|
| before | 38.77 | 52.10 | 42.58 | 27.14, 6.55 % | 37.35 |
| **after** | 55.46 | 70.47 | 50.90 | 29.25, 0.78 % | 38.17 |

| 3x and 4x, six of the scenes, the HUD | 3x, frames 1, 2 | 4x, frames 1, 2, 3 |
|---|---:|---:|
| before | 27.41, 27.73 | 27.15, 26.97, 27.16 |
| **after** | 28.37, 28.66 | 27.95, 27.49, 28.11 |

- **Kept, on by default, behind a check.** All twelve scenes gain. The other twelve gain 0.8 dB in the HUD and 0.7 dB around it on
  average once the check has passed; a menu over the whole screen (66 dB before, 65 after) and one that closes (53 dB or more) look
  as before.
- GPU time per real frame at 2x: 1.472 ms before, 1.493 after (medians of 2500 frames with two under way, four rounds in turns).
  The pass takes 0.05 ms where nothing else runs.
- The check: with the right picture without the HUD, 22 of the 24 scenes passed in every frame. With one that is a frame old, no
  scene passed twice in a row; it asks for eight. The notes of the last HUD must be from the frame before for that: with older ones
  the wrong pictures passed up to seven in a row. Once it has passed, 40 % of the HUD and 1 % of the screen may change from frame
  to frame (before: a quarter, and 0.2 %): numbers count, icons light up. Wrong pictures from then on still passed once at most.
- DLSS-G takes the HUD's colour from the two pictures: with its colour, its coverage or both the frames are the same bit for bit.
  Without a HUD, or without the picture without it, they are those of the other model. The host uses that for games whose pictures
  show no HUD for 300 real frames.
- **It must not come and go.** DLSS-G starts anew when the coverage or the picture without the HUD appears or goes away, and shows
  the real frame in place of the generated one: the scene fell from 27.78 to 23.10 dB in the frame in which the check passed. So
  both are there from the first frame, as a coverage of 0 and the finished picture twice, which gives the frames without any HUD
  inputs bit for bit. Now that frame has 27.78 dB, in both directions. When the check fails, the coverage stays for one more
  frame, or DLSS-G draws the HUD half transparent in it (19.58 instead of 30.00 dB there): it still has the picture without the
  HUD of the frame before.
- **Rejected: taking the HUD out and laying it over the generated frames.** What stands still is exact, but names and marks that
  follow the scene stay behind. Leaving those to DLSS-G does not work either: it spreads what it still has of the HUD about 20
  pixels into the area without one, and see-through parts get dark patches.
- Not covered: Lite, which has no such model, FP16 pictures, and games without a picture without the HUD. Proton has not been
  tried. D3D12's debug layer was not installed, so it has not seen the pass; `tests/windows/test_dlssg_hud.py` runs it on Windows'
  software device.

### Tried without a gain, and what is left

- **Rejected: OptiScaler's `[FrameGen] Overlap`** (`aftercapture`: the game's next frame starts while the generated one is still
  being made). At 2x the test program lost 0.5 to 1.1 % of its real frames with each of four loads: compute 142.1 to 141.4 fps,
  mixed 153.9 to 152.7, memory from compute shaders 99.7 to 99.0 and from pixel shaders 98.4 to 97.3 (one run of 3.5 s each).
- **Left, not done:** hole flags packed as on RDNA 3 make Full 2x another 1.7% quicker with the same frames. `CopyFmt=1`
  (smaller colour copies) saves 3.5% at 2x and 2.8% at 4x, but on recorded frames it is 64.5 dB away from today's, with single
  pixels up to 95 of 1023 steps off, not the one step its comment promises.
