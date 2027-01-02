# Native Windows RR D/E/F

RR presets D, E and F run directly on the game's D3D12 command list on gfx12 AMD
hardware. No Vulkan interop, CUDA worker or NGX runtime is needed for this path.
`runtime_rr_d3d12` implements D/E; `runtime_rr2_d3d12.inc` implements F's exposure,
six encoders, ten decoder passes, tiled reconstruction and temporal histories.
`game_rr_d3d12` adapts game resource states. Geometry and camera conventions
follow the corresponding Vulkan runtimes.

Build from a Visual Studio developer shell with CMake and the Vulkan SDK:

```powershell
cmake -S engine -B build/engine-win
cmake --build build/engine-win --config Release --target d4r-rr-d3d12 d4r-rr-zluda
python engine/compile_rr_dxil.py MODEL_RR_D --output build/rr-d --dxc "$env:VULKAN_SDK/Bin/dxc.exe"
python engine/compile_rr_dxil.py MODEL_RR_E --output build/rr-e --dxc "$env:VULKAN_SDK/Bin/dxc.exe"
python engine/compile_rr_dxil.py MODEL_RR_F --output build/rr-f --dxc "$env:VULKAN_SDK/Bin/dxc.exe"
```

D/E input models come from `engine/rr/build_native_model.sh`, using native gfx12
relaxed arithmetic and presets 4 (D) or 5 (E). F uses a `D4RR0002` model from
`engine/compile_rr2.py` (preset 6). A Linux handoff containing
`*.preprocessed.comp` works directly. Otherwise preprocessing needs
`glslangValidator` and the model's generated `native-work` headers and sources.
DXC uses SM 6.6, native 16-bit types and wave32 for network stages. The builder
adds DXIL, a `rr-d3d12.txt` sidecar and transposed weight tiles; Vulkan models
remain untouched when `--output` names another directory. Generated model files
contain private data; keep them outside source control.

Build the frontend using `scripts/build_d4r_nvngx_shim.sh`. Set `D4R_ENGINE=1`,
`D4R_RR_ENABLE=1`, `D4R_RR_BACKEND=dlss`, and select D/E/F through the game's NGX
preset hints or `D4R_RR_PRESET=4` / `5` / `6`. Model lookup uses `engine/rr-d`,
`engine/rr-e` and `engine/rr-f` beside the shim, overridden by
`D4R_ENGINE_MODEL_RR_D_DIR`, `D4R_ENGINE_MODEL_RR_E_DIR` and
`D4R_ENGINE_MODEL_RR_F_DIR`. Explicit D/E hints require their matching packages.
When F is installed, other hints (including Default and vendor-flagged defaults)
select F, matching DLSSD 310.9. RR-only installations can initialize without SR
packages or NVIDIA runtime DLLs.

The public adapter supports zero origins, exact render-size input textures,
RGBA16F UAV output, HDR and unjittered render-resolution motion. Pass both
camera matrices and the four required material guides. Hit distance,
disocclusion, subsurface and particles are optional. Resize recreates the engine
and resets its history. Separate output alpha is explicitly refused. Shader
model 6.6/native-half support is checked when loading; gfx11 is unsupported.
Every recording must be followed by `submitted(fence,value)` or `discarded()`;
submission tracking in the shim retains resources until their fence retires.

F runs the split input gather when present and the four-phase native kernels
for small window grids, like Vulkan. Packed FP8 arena matrices stay packed;
the gather's reversed workgroup order and the phases' expanded grids use their
actual dispatch dimensions. Phase records occupy parameter byte 104; the
rolled-loop zero word follows at byte 108. Per-frame parameter blocks are copied
in one upload, whose storage is retained until submission retires or recording
is discarded. Adjacent reconstruction tile groups overlap their post and down
passes on alternating arena slots.

F follows packed-roughness mode even when a separate roughness texture is bound;
the direct engine also accepts an unbound roughness texture in that mode. The
frontend preserves creation-time roughness/depth modes when evaluation uses a
fresh parameter object, and exposes the native RR optimal-settings callback.
Network timings retain the D/E replay format: decoder intervals combine both
kernels; `hkpn` means F's complete post/down/pooled reconstruction interval.

## Preset F against NVIDIA's kernels (RDNA 4, 2026-12-26)

F's feedback makes any difference grow: NVIDIA's own kernels on two machines (an RTX card, ZLUDA) are 40 to 60 dB apart after a
few frames. That is as close as a picture can come, and F comes that close on RDNA 4 with every input now. Median of the sequences'
PSNR against NVIDIA's kernels through ZLUDA (tone-mapped), and the lowest one:

| | before | now |
|---|---:|---:|
| 6 sequences recorded in games and samples | 46.6 (44.3) | 47.6 (45.6) |
| 40 random sequences, with every guide that F reads | 29.3 (17.5) | 48.7 (41.2) |

RX 9070 XT at default clocks, Performance mode, `EvaluateFeature` in a game's list (measured as in `windows-k-tuning.md`): 1.28,
2.18 and 5.07 ms at 1080p, 1440p and 4K output, before 1.34, 2.28 and 5.12. NVIDIA gives 1.59, 2.72 and 5.84 for an RTX 5070.

What was different, all of it for RDNA 4 only (`!RModel::gfx11()`); a model for RDNA 3 keeps the numbers it was checked with:
- **Odd outputs.** Every size of the output passes follows from the output rounded up to even: the reconstruction is 1.5 times that,
  its half and quarter resolution are rounded up again. Render sizes under 64 are no longer refused.
- **Guides that were not read:** `GBuffer.SpecularMvec` (it wins over the hit distance), `DLSSD.ColorBeforeFog` (it wins over the
  subsurface guide, whose place it shares), `DLSSD.DepthOfFieldGuide`, `DLSSD.ColorBeforeTransparency` and `DLSSD.ResponsivityMask`.
  One that cannot be read, or is smaller than the render size, is left out and logged. F reads no other optional input.
- **The camera** in NGX's single-precision order (`../rr_camera.h`), to the last bit: what is left of its products where nothing
  moves reaches the reflections' history. A reset keeps the previous frame's jitter.
- **The particle layer** and its opacity (the downsampler's textures 208 and 224) are read between texels with a linear filter,
  as NGX's D3D12 path does. They were read at the nearest texel, and so were they in the CUDA reference, where the caller makes
  the texture objects. It left jagged outlines around sparks, smoke and fences, most of all in the frames after a cut. Against an
  RTX 5070 Ti (Cyberpunk 2077, 1706x960 to 2560x1440, 6 sequences of 48 frames, mean PSNR, tone-mapped): 51.7 dB before, 53.3
  now, and 41.2 before, 51.8 now in the frame where it showed most. Of a picture larger than the render size only the first
  texels are read (`compile_rr_dxil.py within_render_size`; RDNA 3's program still takes the whole of it for the frame).
- **The output filter's merged tap** was up to 0.0012 texel beside its place. The sampler has steps of 0.0039, so some motions took
  the next one, in every frame again: a scene almost at rest drifted and got softer. A closer formula, within 0.00005, cured
  it; the table of "RTX arithmetic matching" below has replaced that since. Measured with the formula: thirty frames of Cyberpunk
  2077 with the camera at rest, against an RTX 5070 Ti: the sharpness fell in a straight line to -0.49%, then it was at -0.09%, and the
  shift 0.4 thousandths of a pixel instead of 8.5. Moving sequences keep their PSNR (53.6 dB), and the time stays (3.76 ms).
  (The Vulkan shader is as before.)
- **Values out of range.** NVIDIA's conversions to FP8 saturate. The network's do not here (that costs 5 to 24 %), and one infinite
  texel blackened the picture. The input stage limits what it reads to where NVIDIA's result no longer changes instead.

Not copied, because NVIDIA's own picture breaks there: an infinite colour or colour before transparency, a disocclusion mask of NaN,
infinity or -1, infinite guides. Nor the motion of a texel just outside the picture, where a jitter of more than 2/9 texel (at 3/2
scaling) puts the output filter's outermost pixels: NGX's D3D12 path reads zero there, not the nearest texel, and the outermost line
of the picture takes its history from the wrong place in those frames. (That line alone is mostly 28 to 46 dB from an RTX 5070 Ti; with zero
here too, 40 to 57.) Nor the output filter's cache below 31/21 = 1.476 scaling: its 12 columns are one too few for a group that begins
between two texels, and NVIDIA's kernel then takes the next row's first texel, which leaves thin vertical lines. Here the last row's
read went past the cache's end as well and gave random pixels, which the history spread (1706x960 to 2275x1281: no two runs alike). The
filter with 16 columns (`post_1x.dxil`) runs there now. A changed render size resets the history at once here, one frame later there.

With a particle layer (`DLSSD.ColorBeforeParticles`) the downsampler is a program for 64-lane waves too (`rr2_down64.hlsl -DLAYER=1`) and
runs in turns with the output filter. It reads each texel of the layer once for a group's 16 x 16 pixels (NVIDIA's kernel reads nine for a
pixel) and none where a group has no particles. Against the translated program the largest difference is 0.4 of 255. Cyberpunk 2077,
1706x960 to 2560x1440: the whole frame 3.55 ms before, 3.49 now. A game that gives the layer's own opacity or motion keeps the
translated one (`downp_layer.dxil`).

## Preset F: RTX arithmetic matching (RDNA 4, 2026-12-31)

What still came from a fit or from this card, measured against an RTX 5070 Ti's pictures:
- **The history's filter** uses a 513-row table: for each 1 / 512 of a texel three weights and the merged
  tap's place (`PHASES` in `rr2_post64.hlsl`). Its places are whole 1 / 256 of a texel, which is what the sampler
  can do, with weights to match; the formula before had places up to 0.003 texel beside them.
- **Softmax, sigmoid, tanh** and the 8-bit and 10-bit images they are kept in: binary16 with the card's rounding (`rtx_texture.hlsli`).
  A game's output of 8 or 10 bits is written the same way: one code less than before in 2 to 4% of the values, 18% with a particle layer.
- **The network's activation** is applied directly instead of scaling by two and dividing behind the matrix: below 2^-6 FP8 has a fixed step,
  and half of a rounded double is another value there. The **softmax's exponential** has five bits of mantissa. 0.24% less time.
- **Filtered reads of 16-bit float images** (history, motion, particle layer) give binary16 on an RTX card. A `Texture2D<float16_t4>` does the
  same here and costs nothing.
- **The reconstruction's Gaussian and its sums** are binary16, every operation rounded (0.11% of the time), and so is **the guide**,
  the small picture that goes through the network (0.07%). The compiler regroups products, `a * (b * c)` to `(a * b) * c`, and in binary16 that
  is another value: the guide came out up to a last place too bright in 4 of 10 pixels. `times` and `mean4` (`rr64.hlsli`) hold the
  order at no cost.
- **The features' noise**, the coordinates of filtered reads, the downsample in binary16: as for M (`windows-m-tuning.md`).
- **The exposure's constant** is 0.23547089, and the motion's scale a quotient of its own.

RX 9070 XT against the RTX 5070 Ti, Cyberpunk 2077, 1706x960 -> 2560x1440, 6 sequences of 48 frames:

| | before | now |
|---|---:|---:|
| first frame, mean from the ninth on (tone-mapped PSNR, dB) | 50.79, 53.62 | 50.88, 53.62 |
| sharpness against the card's | -0.088% | -0.007% |
| the same after 29 frames at rest | -0.49% | -0.03% |
| place of that picture, 1/1000 pixel right, down | -8.5, -5.8 | +0.2, -0.2 |
| GPU ms | 3.712 | 3.727 |

What is gone is a drift that added up at rest. What is left is the arithmetic inside the network and the difference in matrix instructions:
one FP8 value that falls the other way changes all that follow.

A trap: a `static const` table with a variable index makes AMD's driver work an address out in the middle of the code, over the scalar condition
bit that the test for "no history" had set. The first picture was then mixed with nothing (36.6 dB instead of 50.8). In a buffer it is not.

Traps in the reconstruction's binary16 (AMD's driver): it regroups `(dx * dy) * xy.xx` around the repeated value (keep the number twice), turns
`float(mad(...))` of halves into a mixed multiply-add without the rounding, adds constants up across a cast, and `precise` reaches back to
the positions, whose multiply-adds it splits. An XOR with a zero that the driver does not know (`HIDE`) keeps each of the roundings.

## Preset F: the same pictures in less time (RDNA 4, 2026-12-31)

Byte for byte the pictures of the build before (33 cases: six recorded Cyberpunk 2077 sequences, ratios from 1 to 3, odd sizes, 4K, with and without
the particle layer and the other guides, resets, broken texels, without the chain). So are more than a
thousand random sequences: broken values, other formats, exposures, jitters and motion at their limits.

**All steps together** (2027-01-02) against the build from before the first one (2026-12-31): GPU ms of a frame, RX 9070 XT at AMD's default settings, driver
32.0.32031, recorded Cyberpunk 2077 frames in compressed textures, each build in a process of its own, by turns. Behind a copy of 192 MB the caches are empty,
as other passes of a game leave them.

| | warm caches | behind the copy |
|---|---:|---:|
| 960x540 -> 1920x1080 | 1.389 -> 1.330 (-4.3%) | 1.355 -> 1.302 (-3.8%) |
| 1280x720 -> 2560x1440 | 2.381 -> 2.256 (-5.2%) | 2.279 -> 2.148 (-5.7%) |
| 1706x960 -> 2560x1440 | 3.744 -> 3.563 (-4.8%) | 3.618 -> 3.442 (-4.8%) |
| 1920x1080 -> 3840x2160 | 5.194 -> 4.928 (-5.1%) | 5.066 -> 4.793 (-5.3%) |

The first two steps, GPU ms, undervolted (compare within a pair only), both builds by turns in one process, and the mean of the differences
between neighbouring blocks:

| | before | now | |
|---|---:|---:|---:|
| 1280x720 -> 2560x1440 | 2.155 | 2.143 | -1.4% (sum of the passes -0.5%) |
| 1706x960 -> 2560x1440 | 3.407 | 3.338 | -2.2% |
| 1920x1080 -> 3840x2160 | 4.833 | 4.739 | -1.9% |

- **Four weight tiles a load** in the 64-lane stages with 32, 64 and 96 channels (`rr2_x.hlsl`, `rr2_w.hlsl`): `compile_rr_dxil.py` weaves the tiles
  (`woven`), as M's runtime does ([windows-m-tuning.md](windows-m-tuning.md)).
- **Short loops in fewer turns:** both heads of the 32-channel stages without a loop, two heads and two branches a turn in the decoders.
- **Windows that nobody reads** (`windowsOf` in `runtime_rr2_d3d12.inc`): the grid is padded to a multiple of 32 render pixels, and the decoders'
  windows that lie wholly in the padding are not launched any more, as for M. Every window of the encoders has a token that one of the picture's
  windows reads. `tests/test_rr_windows.py` tries for every kind of size that what runs waits for and reads only what runs. 1485x835 ->
  2560x1440: 2.913 -> 2.884 ms (-1.4%); counted in windows, 0.3% of the time at 1706x960, 0.6% at 1280x720, 0.1% at 1920x1080 and nothing where
  both sides are a multiple of 32.
- **Cheaper windows at the picture's edge** (`pinned` in `w64.hlsli`; what it is for: [windows-k-tuning.md](windows-k-tuning.md)). At AMD's default
  settings, 1485x835 -> 2560x1440, 1706x960 -> 2560x1440 and 1920x1080 -> 3840x2160: 2.807 -> 2.815, 3.497 -> 3.497 and 4.918 -> 4.904 ms, and behind a
  copy of 192 MB, which comes closer to a game, 2.767 -> 2.755, 3.439 -> 3.429 and 4.801 -> 4.788 ms.
- **The output filter** (`rr2_post64.hlsl`) spent much of its time beside its arithmetic: indices in integers, a divided rounding of every 16-bit sum,
  vectors moved in two numbers where one word holds them, tests for every pixel that only matter at the picture's edge, values kept in registers over
  the 16 taps that are cheaper to work out again. 1679 cycles for 16 x 8 pixels instead of 2091, and 12 waves a SIMD instead of 10. With the downsample
  that takes turns with it 0.480 -> 0.443, 0.499 -> 0.463 and 1.128 -> 1.030 ms (1280x720 and 1706x960 -> 2560x1440, 1920x1080 -> 3840x2160). The last
  sum of a chain has to be the language's own: the driver takes AGS's 16-bit product and sum apart where the result leaves the block.
- **The features before the first layer** (`rr2_gather64.hlsli`). A window that lies in the picture, and nearly all do, skips what only matters at the
  sides: mirrored places, what stands in for a missing history, limits of values that are bounded already. The 3 x 3 depth search has a copy of its code
  for each form of the keys and carries a step as one number, and one test a wave finds the values that are not finite. 6669 cycles a window of the
  layer instead of 7124: 0.674 -> 0.641 and 0.858 -> 0.813 ms (1706x960 -> 2560x1440, 1920x1080 -> 3840x2160).
- **The tail behind the last layer** (`rr2_tail64.hlsli`): inside the picture the half-size guide's four texels are two pairs side by side, so two
  loads, and their weights one of two words instead of a computed pair. 5051 cycles a window instead of 5156: 0.475 -> 0.469 and 0.605 -> 0.594 ms.
- **Cheaper addresses** in the network (`rr2_x.hlsl`, `rr2_d.hlsl`): 24-bit products, a lane's own part of an address worked out once and the slice's,
  which all lanes share, added to it, and the mirrored margin on its own side of a branch. 3.656 -> 3.641 and 5.053 -> 5.035 ms for the frame, its
  stages one after the other.
- **The downsample in one wave a block** (`rr2_down64.hlsl`) of 16 x 16 pixels instead of two. Neighbouring outputs share most of their texels: a lane
  now makes eight of sixteen texels of a source row, where it made four of ten, and four of ten rows of a column instead of two of seven. With a
  particle layer (`DLSSD.ColorBeforeParticles`) the block decides from the layer's texels as they are read whether anything lies over its pixels, before
  they go to shared memory, and where something does, a lane asks for the samples and the motion of its four pixels at once, then for their four of the
  frame before. 1396 cycles a block under particles instead of 2184, 805 instead of 1664 where there are none. At AMD's default settings 1280x720 ->
  2560x1440 2.249 -> 2.231, 1706x960 -> 2560x1440 3.573 -> 3.556, 1920x1080 -> 3840x2160 4.948 -> 4.905 ms, and without a particle layer 2.230 -> 2.218
  ms (1280x720 -> 2560x1440); behind a copy of 192 MB, which comes closer to a game, 2.153 -> 2.136, 3.452 -> 3.434, 4.826 -> 4.786 and 2.116 -> 2.110
  ms. Another 13% of its instructions away brought nothing more: what is left of its time goes to memory.

Tried without gain (% of the pass): the same in encoder 1 (+0.9) and encoder 2 (+0.2 to +2.1); encoder 0's branches without a loop (+1.6); fewer
registers for more waves (encoder 0 with six +3.4, decoder 0 with seven +2.0); decoder 0's output matrix asked for earlier (+0.4 to +1.2);
the downsample's four samples one pixel after the other (+0.6 to +1.0% of the frame with barriers); waiting for a window by loads instead of atomics
(0.0%); the weights or the shader code of the deep layers fetched ahead beside the layers before them (0 to +0.2%). Without its four deepest stages
altogether the frame would be 1.6 to 3.4% shorter, and most of that is their arithmetic: dividing their few windows over more of the GPU, as K's layers
are, cannot bring more than about half a percent.

What is left to try: [windows-ideas.md](windows-ideas.md).

## Preset F: memory of the network's layers

The layers run without barriers between them (`flow.hlsli`), and layers that may run at the same time cannot share memory. One
barrier is kept, before `dec2_1`: what only the layers before it use is free again after it. `D4R_ENGINE_RR_CHAIN` is the mask of
the stages without a barrier before them; `13ffe` leaves this one out too, `0` keeps every barrier (and the output passes' turns off).
RX 9070 XT, the arena in MiB and the time of a frame (1440p: Cyberpunk 2077, 4K: the harness' scene):

| | 1706x960 to 2560x1440 | 2560x1440 to 3840x2160 |
|---|---:|---:|
| no barrier (`13ffe`) | 232.5, 3.52 ms | 516.7, 7.51 ms |
| one before `dec2_1` (`137fe`, the default) | 168.4, 3.53 ms | 374.3, 7.52 ms |

Two barriers, before `enc1` and `dec1_0` (`12ffc`), would save another 28 MiB at 4K and cost 0.4 to 0.8 % instead of 0 to 0.3 %.
The pictures are the same bit by bit.

## Preset F: throughput-first results

F batches FP8 encodes and binary16 RNE conversions, removes redundant codec
round trips, and combines adjacent halfword accesses without increasing their
alignment requirement. Pixel gathers retain software FP8 encoding: AGS
conversions in divergent flow are unsafe on this driver. The hybrid decoder
uses native float `tanh` instead of the FP64 OCML polynomial. Integer fetches
clamp to the image (`fetch0`); the times below are from before that, when they
returned zero there without a dimension query.

RX 9070 XT, driver 32.0.32015.7029, three interleaved trials; 120 repeats per
input, retaining the final 60. Times are GPU medians, including F's exposure,
network and reconstruction, not CPU submission or input/readback transfers.
The first functional F shaders and final shaders use the same final runtime:

| F case | First functional D3D12 | Optimized D3D12 | Linux RADV handoff |
|---|---:|---:|---:|
| 720p -> 1440p | 5.779 ms | 4.377 ms | 3.131 ms |
| 1080p -> 4K | 12.267 ms | 9.152 ms | 6.660 ms |

Linux latency parity is **not reached**. These are measured Windows throughput
improvements, not a parity claim. ADL's active-load median across the final 4K
comparison was 2713 MHz (memory 2505 MHz); the Linux handoff reported about
3150 MHz. Clocks and desktop workloads were not controlled across OSes.

Occupancy pass (`inf_select`, `residual_pack`, `branch_pin`; method under
Diagnostics): 4K went from 9.22 to 8.80 ms (three interleaved trials against
the build above, `build/rr-f-work/bench-opt4-4k`). Per-stage changes in us:
dec0 2201 -> 2028, dec1 1094 -> 998, dec2 651 -> 610, enc1 607 -> 567; the
other stages are unchanged. At 1440p the stage changes (-10 to -33 us each)
are within that run's trial-to-trial noise, and the totals were 4.7-4.9 ms for
both builds. The 4K replay output is byte-identical to the build above.

Actual-GPU sweeps rejected head/MLP-branch unrolling, four-wave hot kernels,
wave32 reconstruction, native-half rounding and packed-half activation
variants. FP8 range clamps remain enabled: the faster unclamped experiment
can turn out-of-range values into NaNs.

Secondary quality measurements use the same CUDA reference and metric below;
F's build selection prioritizes throughput rather than a PSNR-loss gate:

| F case | Linux PSNR | D3D12 PSNR |
|---|---:|---:|
| temporal, 32 frames | 42.4506 dB | 41.8127 dB |
| 1440p, 4 frames | 48.6634 dB | 48.2791 dB |
| 4K, 4 frames | 48.6705 dB | 48.4182 dB |

Verification: all 43 DXIL shaders built from generated model sources without
handoff preprocessed files; D3D12-debug temporal/high-resolution replays;
127x93 -> 255x187 with resets, varying pre-exposure, packed roughness, hardware
and inverted depth, hit distance, disocclusion, subsurface and particles;
unbound roughness in packed mode; discard/re-record with all 32 outputs
unchanged. The rebuilt NGX frontend passed 12 moving-scene/camera-cut frames
with separate evaluation parameters and missing CUDA/NGX DLLs. D/E debug
replays and the shared attention-bias bit-layout regressions also passed.
These remain synthetic replay/harness checks, not real-game validation.

Private evidence: `build/rr-f-work/bench-final-{4k,1440p}/result.json`,
`quality-final-*.json`, `frontend-final-model.log`, `final-clocks.json` and the
RGP captures under `build/rr-f-work/`. The generated runtime model is
`build/rr-f-d3d12-final`; none of the private model data belongs in a release.

## Reference and quality

The independent `d4r-rr-zluda` executable runs original NVIDIA CUDA kernels
synchronously through Windows ZLUDA. It uploads each frame's raw inputs,
evaluates, synchronizes and downloads that exact output. It has no presentation
ring or native-kernel replacements. Supply your own licensed core/feature DLLs.
Build the CUDA bridge and NVAPI shim with
`scripts/build_windows_nvcuda_bridge.sh` and `scripts/build_windows_nvapi.sh`
(MSYS2 MinGW); ZLUDA must support gfx12 FP8 WMMA.

```powershell
python scripts/rr_reference_windows.py --case CASE --output build/reference-d `
  --preset 4 --core PATH/_nvngx.dll --dll PATH/nvngx_dlssd.dll `
  --sr-dll PATH/nvngx_dlss.dll --zluda PATH/ZLUDA `
  --runner build/engine-win/Release/d4r-rr-zluda.exe
build/engine-win/Release/d4r-rr-d3d12.exe build/rr-d CASE build/dx-d
python engine/d3d12/compare_rr.py --case CASE --reference build/reference-d/reference `
  --linux LINUX_OUTPUTS --d3d12 build/dx-d --output build/quality-d.json --max-extra-loss 0.25
```

Repeat with preset 5/E or preset 6/F. The launcher creates a private app folder,
checks frame sizes and records DLL hashes. ZLUDA uses its normal Windows cache
under `%LOCALAPPDATA%/zluda`; a cold reference can take minutes to compile.
`engine/rr/shim_case.py` converts Linux raw cases to harness replays and imports
compatible captured game planes without guessing camera matrices or guides.

Reference: DLSSD 310.9.1, DLSS 310.7.0. This measures each backend against the
same NVIDIA reference, rather than requiring the backends to match each other.
The metric pools MSE over all frames before converting to dB, uses fixed peak 1
and unclipped linear RGB, and excludes alpha. Nonfinite RGB and missing or wrong
size frames fail. These are synthetic replay results, not real-game validation.

RX 9070 XT (driver 32.0.32015.7029), pooled PSNR against ZLUDA; `temporal` is the
32-frame 128x96 -> 384x288 handoff, `1440p` its four 1280x720 -> 2560x1440 frames:

| Preset | Case | Linux | Previous D3D12 build | Current D3D12 build |
|---|---|---:|---:|---:|
| D | temporal | 36.2311 dB | 20.6648 dB | 36.0553 dB |
| D | 1440p | 47.1007 dB | 33.0089 dB | 46.3025 dB |
| E | temporal | 33.4768 dB | 20.8988 dB | 33.7249 dB |
| E | 1440p | 36.2753 dB | 27.5317 dB | 36.3057 dB |

The previous build is the 2026-10-24 "speed" translation, whose PSNR gate had
been deferred; its integer FP8 profile broke the image (below).

## Timing

The replay idles while it loads each input, and the GPU takes about half a
second of load to reach its boost clock (ADL PMLog: 1.5 -> 2.4 -> 2.8 GHz).
Ten repeats per input therefore time ramping clocks: the earlier tables in this
file (13-27 ms at 4K) overstated D3D12 latency about 1.7x, and the Windows
Vulkan engine reads equally slow that way. `bench_rr.py` now defaults to 120
repeats per input and keeps the second half of each.

RX 9070 XT, normal clocks, three interleaved trials, medians (ms):

| Preset | Case | Previous D3D12 build | Current D3D12 build | Linux RADV (handoff) |
|---|---|---:|---:|---:|
| D | 1080p -> 4K | 10.633 | 8.709 | 7.333 |
| D | 720p -> 1440p | 4.969 | 4.109 | 3.373 |
| E | 1080p -> 4K | 10.634 | 8.790 | 7.309 |
| E | 720p -> 1440p | 4.967 | 4.280 | 3.358 |

E at 1440p varied between trials (4.15-4.65 ms). The last build with reference
quality before this work (`translate(speed=False)`) took 14.07 ms for D at 4K.
D at 4K, current build, per stage (us): exposure 124, enc0 2322, enc1 689,
enc2 374, enc3 179, enc4 133, enc5 75, dec4 136, dec3 315, dec2 538, dec1 906,
dec0 2163, hkpn 728.

Remaining difference to Linux:

- Clocks: under this replay the Windows driver holds about 2.8 GHz, the Linux
  handoff ran at a 3.15 GHz median. Scaled by clock alone [inference], D at 4K
  would be about 7.8 ms against Linux's 7.33.
- The Windows Vulkan driver on Linux's own SPIR-V is no faster: 8.62 ms for the
  network (best of 120 repeats) against D3D12's 7.83 ms (median). The rest of
  the gap to RADV is the Windows compiler's code, shared by both APIs.
- The parameter blocks are written with one `WriteBufferImmediate` entry per
  dword (about 750 per frame): 41 us of the 124 us exposure interval at 4K.
  The exposure dispatches themselves take 83 us (Linux 77).

## Implementation

Packed FP8 operands use two registers and AGS matrix operations, with direct raw
loads, appended transposed weight copies for B operands and the attention-bias
tiles (each lane's eight halves contiguous). Short static matrix loops are
unrolled; the head (`hd`) and MLP-branch (`br`) loops stay rolled behind a
runtime zero (`loopzero` manifest entries), which unrolled cost 0.2 ms at 4K in
instruction-cache misses. Two deep decoders exceed D3D12's 32 KiB shared-memory
limit, so their pool uses a separate UAV slice per window with device-memory
synchronization.

Arithmetic (`rr_hlsl.relaxed_math`, `rr_wmma.hlsli`):

- FP8 decoding is the AGS conversion of the code's register (exact, one
  instruction per pair). The bit-arithmetic decoder was about ten instructions
  per code: 1.0 ms at 4K.
- FP8 encoding of single values is branch-free. The early-return form compiled
  to divergent exec masks with a hazard wait per test (0.45 ms, mostly in
  encoder 0's translated gather).
- Activation tiles are quantized with an f32 clamp to +-448 and the plain
  conversion. Values beyond 448 saturate as RADV's conversion does; a NaN
  becomes -448.
- Conversions to binary16 round to nearest even through the AGS matrix
  conversion. AMD's D3D12 compiler converts casts and `f32tof16` toward zero
  (a GPU probe: half of all random values differ from RNE), which cost E 1.7 dB;
  the bit-arithmetic RNE emulation costs 1.1 ms at 4K, the AGS conversion
  nothing. It flushes a few binary16 subnormal results to zero (29 of 65536
  random tiny values); keeping them exact costs 0.8 ms.
- `precise` stays in the network stages (free in time, 1.2 dB for E) and is
  dropped in the output stage (hkpn), where it costs 0.2 ms and no quality.
- The attention numerator reads the cubic table: computing it was 0.33 ms
  slower.

The removed integer FP8 profile kept scalar FP8 values as codes and cleared NaN
codes after every conversion (13% of the network time); it lost 12-15 dB.

A driver hazard: an AGS conversion whose result is used only inside a divergent
branch is moved into that branch, and its lowering then reads inactive lanes.
The stages store re-packed token words under bounds conditions; with plain
words there, encoder 2 onwards turned NaN. The decode/encode round trip that
used to stand there hid this. `rrPin` now keeps those conversions in uniform
flow with an unconditional shared-memory store.

Tried, no gain: unrolled head/MLP loops (above); `[flatten]` on the translated
gather's conditions (no change); the AGS conversion for single-value FP8
encoding (2% of encoder 0, but it would run in divergent code).

## Diagnostics

The runner prints GPU timestamps for exposure and every stage. Repeat counts
exercise temporal history, matching the Vulkan replay runner; use one repeat for
quality comparison. `D4R_RR_DUMP=1` saves intermediate surfaces and histories.
`D4R_RR_TEST_DISCARD=1` discards and re-records every frame to exercise history
rollback. `D4R_D3D12_DEBUG=1` enables the debug layer and fails on stored errors.
The current D and E builds pass the 32-frame debug-layer replay, and their
discard replays match the normal replay byte for byte.

`profile_rr.py` captures one stage with RDP CLI, using separate stage
submissions and a file gate before the selected stage on the third replay:

```powershell
python engine/d3d12/profile_rr.py --panel PATH/RadeonDeveloperPanelCLI.exe `
  --runner build/rr-win/d4r-rr-d3d12.exe --model build/rr-d --case CASE `
  --stage enc0 --output build/rr-d-enc0.rgp
```

The underlying replay controls are `D4R_RR_PROFILE_SPLIT=1`,
`D4R_RR_PROFILE_GATE=PATH`, and `D4R_RR_PROFILE_BOUNDARY=1..12` (the boundary
before enc0 through hkpn). Split timestamps contain CPU waits and must not be
used as throughput measurements. The capture's code objects hold the driver's
ISA for every pipeline (`llvm-objdump --mcpu=gfx1201` from the RDTS `utils/lc`
toolchain decodes all gfx12 instructions; LLVM 19's does not).

### Finding a stage's bottleneck with RGP and RGA

Neither tool needs the GUI; both ship in the Radeon Developer Tool Suite
(`RadeonDeveloperPanelCLI.exe`, `rga.exe`).

1. Capture the stage with `profile_rr.py` (above). It enables instruction
   tracing and counter collection, so the `.rgp` holds the streaming (SPM)
   counters RGP's Counters view shows.
2. Read the counters: `python engine/d3d12/rgp_counters.py CAPTURE.rgp` prints
   a timeline. Each dispatch is a plateau, and the dip between two plateaus is
   the barrier. `--window START END` totals one plateau, and `--csv` dumps every
   sample. Use it to classify the stage:
   - Memory unit busy near 100% with a high L0 hit rate and little fetch
     traffic means vector memory latency. More waves help; fewer ALU
     instructions do not.
   - High LDS bank conflict, instruction cache misses or fetch size point
     elsewhere.
3. Check occupancy with RGA. It compiles the built DXIL with the installed
   driver, the same compiler as the runtime:

   ```powershell
   rga -s dx12 -c gfx1201 --cs-blob build/rr-f/dec0_0_m.dxil `
     --isa OUT/x.isa --livereg OUT/x.lr -a OUT/x.csv
   ```

   `--isa` is required; without it RGA writes nothing. The end of
   `gfx1201_x_comp.lr` reports `Maximum # VGPR used N, VGPRs allocated by HW: M`.
   gfx1201 has 1536 wave32 VGPRs per SIMD with a 24-register granule, so the
   waves per SIMD are 1536 // M:

   | allocated | 120 | 168 | 192 | 216 | 240 | 264 |
   |---|---|---|---|---|---|---|
   | waves/SIMD | 12 | 9 | 8 | 7 | 6 | 5 |

   LDS can limit occupancy further: a one-wave workgroup gets 64 KiB / LDS
   per CU. Per line, the `.lr` file shows the live count `Rn` and which
   registers are live. A register defined before a loop, unused inside it and
   read after it is the usual waste.
4. Compare with RADV. Dump RADV's ISA (`RADV_DEBUG=asm,shaderstats` with the
   noop DRM shim) and count its registers the same way.
5. Rebuild the one stage, check the allocation with RGA, and time it before
   doing a full build.

Example: dec0_0 showed 100% memory-unit busy. RGA reported 255 requested and
264 allocated (5 waves) against RADV's 216 (7 waves); the cause was the
residual sunk past the head loop (`residual_pack`). The fix gave 216 VGPRs and
took the stage from 1218 to 1053 us.

The `SqttData` chunks hold the instruction trace that RGP's Instruction Timing
view uses. rocprof-trace-decoder parses the gfx12 token stream, but the
timings it produced from RGP captures were not usable; use the RGP GUI for
per-instruction timing.

Benchmark:

```powershell
python engine/compile_rr_dxil.py MODEL_RR_D --output build/rr-d
python engine/d3d12/bench_rr.py --runner build/rr-win/d4r-rr-d3d12.exe `
  --baseline BASELINE_MODEL --candidate build/rr-d --case CASE `
  --output build/rr-timing --trials 3
```

The benchmark rotates run order and rejects missing, duplicate or malformed
timestamp samples. Performance repeats advance history, so these outputs are
separate from single-repeat quality replays. It does not change GPU clocks.
Scratch scripts, logs, ISA and measurements of this pass are under
`build/rr-cmp/` and `build/rr-exp/`.
