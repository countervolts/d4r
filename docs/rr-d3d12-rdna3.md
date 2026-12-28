# Ray Reconstruction on native D3D12 with RDNA3 (2026-11-10)

Before this, D3D12 games on RDNA3 had no Ray Reconstruction: every D3D12 RR package is built from the gfx12 (FP8 WMMA)
stages, whose pipelines remove an RDNA3 device, so the shim refused them ("needs an RDNA 4 GPU"). Presets D and E now
run on RDNA3 from the RDNA3 packages the Vulkan route already uses, `engine\rr-d-gfx11` and `engine\rr-e-gfx11`
(`D4R_RR_GFX11=1 engine/rr/build_native_model.sh --dll nvngx_dlssd.dll D|E DIR`), with D3D12 shaders added by
`compile_rr_dxil.py`. Preset F has no RDNA3 arithmetic on any route (Linux included) and stays RDNA4-only.

## How

- `rr_hlsl.translate(gfx11=True)` lowers the RR_GFX11 stages (`engine/rr/rr_gfx11.glsl`): f16 A/B operands are 16
  elements per lane (`RRHalf16`), accumulators 8, in gfx11's register layouts: A/B lane l holds row/column l & 15 with
  element i = k i; an accumulator lane holds column l & 15 with element i = row 2i + (l >> 4). The matrix product is
  AGS's `f32_16x16x16_f16` on all eight registers (`rr_wmma.hlsli`). The translator's FP8 passes are skipped; no FP8
  matrix or conversion reaches the shaders.
- AMD's D3D12 driver gives AGS matrices gfx11's hardware layout: a probe (one wave, A/B from known 16x16 matrices
  under that layout, C seeded with 1000 row + column) reads back 255-256 of 256 accumulators exactly; unseeded, the
  products differ from an f64 reference by at most one f32 ulp, the instruction's own non-associative sum
  (rr_gfx11.glsl measured the same on RADV).
- `compile_rr_dxil.py` accepts a gfx11 D/E model (`arithmetic gfx11` in rr.txt): it preprocesses the stages with
  build_native_model.sh's RDNA3 defines (W_WIDE from each weight file), uses the widened f16 weights as they are (no
  transposed FP8 tiles) and writes `arithmetic gfx11` into rr-d3d12.txt. The D3D12 runtime accepts the model's
  `arithmetic gfx11` only with that line and then runs the gfx11 camera arithmetic (`rr_frame_parameters.h`).
- The shim loads `engine\rr-d-gfx11` / `rr-e-gfx11` on an RDNA3 render GPU (`D4R_ENGINE_MODEL_RR_D_GFX11_DIR` /
  `_E_GFX11_DIR` override, `D4R_D3D12_RR_GFX11=0` turns it off), refuses an FP8 package there and a gfx11 package on
  RDNA4.
- Arithmetic: the gfx12 DXIL build's relaxations (`rr_hlsl.relaxed_math`) apply too; `D4R_RR_GFX11_EXACT=1` at build
  time keeps the exact stages.

## Measured (RX 7700 XT, AMD 26.10.1, HAGS off)

| | ms |
|---|---:|
| D3D12 harness, RR D, 1280x720 -> 2560x1440 (relaxed) | 39.7 |
| D3D12 harness, RR E, same | 39.7 |
| Vulkan harness, RR D / E (gfx11 SPIR-V, LLPC) | 27.7 / 23.5 |
| Replay 1024x576 -> 2048x1152, D, D3D12 exact / relaxed | 32.1-33.4 / 27.2-27.5 |
| Replay, same, D, Vulkan (d4r-rr) | 30.7-32.0 |

The two harnesses draw different scenes and time different spans; the replay pair (`d4r-rr` against `d4r-rr-d3d12`,
identical synthetic inputs, `scripts/windows/rr-synthetic-inputs.py`) is the like-for-like comparison: the D3D12 port
is within ~5% of the Vulkan route exact, ~12% faster relaxed. Quality against the Vulkan gfx11 route on 8 synthetic
frames: 61.0-67.0 dB PSNR (exact and relaxed alike, max abs error 0.0088, every value finite).

D3D12 stage split (replay, exact, us): enc0 4800, enc1 2980, enc2 1930, enc3 1900, enc4 1090, enc5 830, dec4 2310, dec3
1790, dec2 2600-3260, dec1 4450, dec0 6100, output 540. The cost is the exact RDNA3 arithmetic itself (ZLUDA's gfx11
FP8 lowering: every FP8 operand widened, two chained f16 WMMAs per k32 step with scaling); Linux/RADV runs the same
SPIR-V about twice as fast (11.4 ms at 853x480 -> 1440p, docs/native-kernels.md), so AMD's Windows compilers, both
LLPC and the D3D12 one, are the gap.

First launch: the driver compiles the D3D12 RR pipelines in about 47 s at NGX init; from its cache the next launch
loads them in 0.6 s.

## Not done

- No in-game check: no RR game is installed on the test machine.
- gfx1100 / gfx1102 / gfx1103: built from the same sources, untested.
- The release packages do not build rr-d-gfx11 / rr-e-gfx11 (packaging change left for review).

## The network on HIP (d3dhip), 2026-12-16

On RDNA3 the D3D12 engine hands Ray Reconstruction's network to HIP (engine/d3d12/hip_net_rr.cpp) when the package has
the code objects, as presets K, M and L do. The kernels are the Linux vkhip route's: for D and E engine/rr/hip
(`engine/rr/hip/build.sh MODEL MODEL/hip`, stages enc1 - dec0, and encoder 0 after the engine's gather pass,
enc0g.dxil, which compile_rr_dxil.py builds); for F the model's own stages translated to HIP
(`D4R_RRVK_GFX11_D3DHIP=1 kernels/rr/build_vkhip_f.sh MODEL`: every stage including decoder 0's second block, the deep
stages' phases, per-stage compiler flags). AMD's D3D12 compiler is the gap the docs above describe; LLVM closes part of
it. `D4R_RR_DX_NET=dxil` keeps the DXIL network, `D4R_HIP_RR_ENC0=0` / `D4R_HIP_RR_DEC0B=0` keep those stages on the
engine, `D4R_HIP_RR_STAGE_TIMES=FILE` (with `D4R_D3DHIP_SYNC=cpu`) writes per-stage times. The release builder cannot
make hip/ yet (no HIP compiler in the kit).

RX 7700 XT, AMD 26.10.1, harness, ROCm 7.2's clang, 2560x1440 output unless noted (ms):

| | DXIL | HIP network |
|---|---:|---:|
| D, 1280x720 | 30.8 | 16.7 |
| D, 1920x1080 -> 3840x2160 | 66.9 | 35.9 |
| E, 1280x720 | 30.7 | 16.6 |
| F, 1485x835 (Balanced) | 26.5 | 20.6 |
| F, 1280x720 (Performance) | 19.8 | 15.6 |
| F, 853x480 (Ultra Performance) | 10.0 | 8.3 |
| F, 1920x1080 -> 3840x2160 | 43.5 | 33.5 |

The same quality-scene figures as the DXIL network (D 20.4 / 24.2 dB, E 13.1 / 9.0, F 23.3 / 22.6), 38 - 48 dB between the
two. Linux (RADV) runs F at about 14 / 10 / 5 ms in the same three modes: what is left is the translated stages' code
under LLVM against ACO (F Performance: the network 13.6 ms of 15.6; the deep stages' phase 1 spills under LLVM at every
loop rolling, so phases pay only on level 5), and the output passes on AMD's D3D12 compiler (about 1.4 ms).

## Frames the engine cannot run (2026-12-28)

This holds for RDNA 4 too. A frame whose inputs the engine cannot take (a guide is missing, a texture has the wrong size,
format or origin) is skipped: the output stays as it is, and the next frame that runs restarts the history. After an
exception, a failed allocation for one, the engine is released and a new one is tried 30 frames later. The engine is given
up, until the game makes a new feature, after 240 skipped frames in a row or 64 lost engines in all; at once for a removed
device or for what the feature was created with (no model, no HDR flag). `d4r_nvngx.log` has a line for the first skipped
frame (`skips frame`), the recovery (`records again`) and the end (`given up`). Missing camera matrices are not such a case:
they count as identity.

## Speed = fast on D3D12 (2026-12-17)

The shim's D3D12 route reads `[RayReconstruction] Speed` (`D4R_RR_SPEED`; `ultra` and `fastest` are `fast`) at every
feature creation: on an RDNA3 GPU, preset F with Speed = fast loads `engine\rr-f-gfx11-fast`
(`D4R_ENGINE_MODEL_RR_F_FAST_GFX11_DIR`) into a model slot of its own. Without that folder it logs once and runs the
exact `rr-f-gfx11`. A feature whose model changes while it lives (the Speed switch without OptiScaler's reinit) has
its engine rebuilt and its history restarted. The d3dhip network takes code objects from the fast folder only, never
the exact one's.

`D4R_RR_GFX11=1 D4R_RR_ULTRA=1 compile_rr2.py` and `compile_rr_dxil.py` convert every stage with no shader changes,
but AMD's D3D12 compiler (amdxc64.dll, driver 32.0.32029.2010, RX 7700
XT) crashes with an access violation while creating the pipelines of the decoders' first kernels (dec4_0 - dec0_0,
`_m` and phases). Encoders, second kernels, decoder 0's second kernel and the output passes load. The crash does not
depend on DXC's optimisation level (-Od to -O3). In dec4_0 it needs the skip-merge loop (x = EX + skip * s3, then
XT's codes) to run two or more iterations in the fast build: one iteration, or the kernel cut off before that loop,
loads, and so does the exact build's same loop. Removing single features of the fast profile is not
possible: XA_SHUFFLE needs WIDE_KVS, RR2_WU needs WIDE_KVS, RR2_VO needs RR2_WU. Rewriting the helpers on that path
(the packed int16 widening g11_sc4 / g11_sc4p, the packed f16 g11_wid2, g11_code's rounding, the exact build's
e4pair decode) and DXC's -Gis, -Gfp and shader models 6.7 / 6.8 all still crash.

So the D3D12 fast model takes those five stages from the exact model: `packaging/build_engine_models.py` builds
rr-f-gfx11 first, then rr-f-gfx11-fast, and copies rr-f-gfx11's `dec?_0_*.dxil` and `weights-dec?_0m-dx.bin` over the
fast ones (`Builder.exact_decoders`; it checks that the stages' rr-d3d12.txt lines are equal, and skips the fast
model when there is no exact one). Their arena layouts and arguments are the same in both models. Only D3D12 files
are swapped: the SPIR-V and Vulkan weights stay fast.

Measured (RX 7700 XT, driver 32.0.32029.2010, D3D12 harness through the shim, motion scene, DXIL network; 4 interleaved
runs each of 140 frames, 40 untimed, 2 ms apart, the median of the per-run medians; whole evaluate, ms):

| | exact | fast | GPU time |
|---|---:|---:|---:|
| 1706x960 -> 2560x1440 | 42.10 | 30.34 | -27.9% |
| 1280x720 -> 2560x1440 | 28.67 | 21.84 | -23.8% |
| 2560x1440 -> 3840x2160 | 84.69 | 63.60 | -24.9% |

Quality against exact, the same 12 frames at 1706x960 -> 2560x1440: PSNR 35.8 - 38.2 dB (median 37.0), luminance
Sobel-edge PSNR median 37.5 dB, edge correlation 0.982 - 0.998, no nonfinite values (Linux fast: 33 - 38 dB). With
the fast folder missing Speed = fast runs exact (logged); exact's package and output are unchanged.

Not checked: a game (none with RR installed here), OptiScaler's live Speed switch, other RDNA3 GPUs and drivers, and
d3dhip (the release cannot build hip/; the fast folder has none, so it runs the DXIL network).

### Speed = fast on HIP (d3dhip)

The fast model's stages translate to HIP as the exact model's do: `D4R_RRVK_GFX11_D3DHIP=1 D4R_RR_ULTRA=1
kernels/rr/build_vkhip_f.sh MODEL` takes each stage's defines, include path and source from
`native-work/<stage>/defs.json` (compile_rr2.py writes it; engine/rr/ultra first), and glsl_hip.h has the binary16
pair stores the fast stages use. On HIP the decoders' first kernels are the fast ones: AMD's D3D12 compiler never sees
them. The HIP network reads the plain `weights-*m.bin` (fast), the DXIL network the `-dx.bin` copies, so the builder's
package (exact DXIL decoders and `-dx` weights) plus the fast hip/ runs fully fast on d3dhip and falls back to the
mixed DXIL network (`D4R_RR_DX_NET=dxil` gives exactly that package's DXIL images). Taking the exact model's decoder
code objects instead breaks the image (8 dB): they would read the fast weights.

Same harness and method as above, four packages interleaved, 2560x1440 output (ms):

| render | exact DXIL | exact HIP | fast DXIL | fast HIP | Linux fast |
|---|---:|---:|---:|---:|---:|
| 1706x960 (Quality) | 42.14 | 27.36 | 31.06 | 18.38 | 14.7 |
| 1485x835 (Balanced) | 34.54 | 20.97 | 27.83 | 14.14 | 11.6 |
| 1280x720 (Performance) | 28.48 | 15.80 | 21.84 | 10.73 | 8.7 |
| 853x480 (Ultra Performance) | 15.24 | 8.25 | 11.32 | 5.94 | 4.3 |

Fast HIP against exact DXIL: median PSNR 37.05 dB (min 35.75), edge PSNR 37.47 dB; against fast DXIL 38.7 dB. The
exact model's code objects are unchanged by the glsl_hip.h additions (same .text and .rodata in all 46; HIP builds
differ only in metadata from build to build). The script finds clang in bin/ too (the Windows HIP SDK's layout;
D4R_ROCM_DIR as a short path, `cygpath -m -s`).

The fast model's own compiler flags (build_vkhip_f.sh, D4R_RR_ULTRA=1; a sweep of CU mode, wave priority, the max-ILP
and memory-clause schedulers and loop rolling, the stages timed one by one with D4R_HIP_RR_STAGE_TIMES): enc4 and dec4_1
without CU mode (0.62 -> 0.37, 0.58 -> 0.35 ms), enc3 max-ILP, dec4_0 memory-clause. The images are bit-identical;
Quality 18.32 -> 17.88 ms, Performance 10.71 -> 10.66 (interleaved, as above). Occupancy targets (RR2_WAVES 2 - 6) and
the other flags change nothing measurable in the large stages.

Where Quality's 17.9 ms go (D4R_PROFILE=1, GPU): the engine's front (exposure, input, encoder 0's gather) 1.03 ms, the
HIP network with its hand-off 15.5 ms (the stages sum to 15.3: enc0 2.34, dec0_0 2.04, dec0_1 2.04, enc1 1.47,
dec1_0 1.32, dec1_1 1.10, the rest 5.0), the output passes 1.40 ms. Performance: the network 8.9 of 10.7 ms. So
moving the network into the game's command list (d3daco) would save at most the hand-off, about 0.2 ms; the gap to
Linux (Quality 14.7 ms for everything) is LLVM's code for the level 0 and 1 stages against RADV's ACO, and the DXIL
front and back passes.

### The Windows builder makes hip/

`packaging/build_engine_models.py` builds rr-f-gfx11's and rr-f-gfx11-fast's hip/ on an RDNA3 GPU with
`build_rr_hip.py` (the kit's Python port of build_vkhip_f.sh's d3dhip route: the same commands, the same code objects,
the 46 of each model compared by .text and .rodata; its stages compile in parallel, about 7 s a model). The compiler:
the release's own (`tools/models/hip`, staged by `scripts/stage_engine_kit.sh` from `D4R_HIP_COMPILER`, a ROCm folder,
with `D4R_HIP_COMPILER_LICENSES`; 178 MB, 62 MB compressed), else `D4R_ROCM_DIR`, `HIP_PATH` or the newest
`Program Files\AMD\ROCm\<version>`. Without one, or when the build fails, the model keeps the DXIL network.

On Windows rr-f-gfx11's hip/ comes from the same model in RDNA 3's operand layouts (`compile_rr2.py` with
`D4R_RR_G11_LAYOUT=1`, `Builder.hip_layout`): the code objects, their weights and encoder 0's gather. The DXIL network and the
SPIR-V keep the plain layout, because AMD's D3D12 compiler crashes on the other one's decoders. When a step fails, the
plain hip/ is built as before. On top of the layouts, for the HIP build only (`-DRR2_HIP`, same output bits):

- the conversions, the FP8 activation and the cubic table in fewer vector instructions (glsl_hip.h, `RR2_HX` in
  engine/rr/ultra/rr2_m.comp); the bias tiles through scalar loads; the token's own operands kept in registers instead of
  written to and read from shared memory (`RR2_OWN`);
- compiler settings per stage for the exact model (`EXACT_FLAGS` in build_rr_hip.py).

Measured on Windows 11 (RX 7700 XT, AMD's driver 32.0.32031, 2560x1440 output, GPU ms per frame, before -> after, medians of 3
interleaved rounds, nothing else running); the frames are the same bit for bit:

| RR F | Quality | Balanced | Performance | Ultra Performance |
|---|---|---|---|---|
| exact | 26.59 -> 18.58 (-30.1%) | 20.92 -> 14.89 (-28.8%) | 15.89 -> 11.29 (-28.9%) | 8.41 -> 6.09 (-27.6%) |
| fast | 17.53 -> 16.43 (-6.3%) | 13.94 -> 13.18 (-5.4%) | 10.75 -> 10.08 (-6.2%) | 5.88 -> 5.52 (-6.0%) |

The compile needs no Visual Studio: `-D__HIPCC_RTC__ -nostdlibinc -nostdinc++ -include hip_freestanding.h`
(kernels/rr/hip_freestanding.h adds the warp functions hipRTC's header mode leaves out) gives the same code objects as
the full headers, with the HIP SDK's clang and with the trimmed copy. The trimmed copy needs `bin/.hipVersion`: without
it clang takes the folder for HIP 3.5 and leaves out its HIP wrapper headers.

ROCm 10.1's clang (TheRock's rocm-sdk-core wheel) compiles the same stages to different code with the same images,
about 1% slower (Quality 17.91 -> 18.15 ms, Performance 10.65 -> 10.76; the flags above were measured with 7.2's).

Licensing of a bundled compiler is the release's to settle: the HIP SDK for Windows carries no license files for clang,
the HIP headers or the device libraries; the wheel ships some (amd_comgr, hipcc).
