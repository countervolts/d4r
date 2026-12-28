# Preset K on native Windows through d3dhip (RDNA3, 2026-11-02)

RX 7700 XT (gfx1101), AMD Software 26.10.1 (driver 32.0.32015.7029), Ghost of Tsushima's Quality case
(1712x960 -> 2560x1440). Replay: `d4r-k-d3d12 MODEL case.txt - 100 hip` (`build/engine-hip`, built with the HIP SDK);
game: OptiScaler's upscaler GPU time.

## Why d3dhip for K

26.10.1's shader compiler schedules the AGS WMMA network of the DXIL route about 9% worse than 26.8.1 (more
`s_waitcnt` and `s_delay_alu` in 10 of the 11 layers; same WMMA count, same registers and spills; RGP captures and
the extracted ISA of both drivers in `nightly-work/rgp`). The native HIP kernels are compiled by our own LLVM and do
not change with the driver. d3dhip runs them between the D3D12 engine's front and back.

d3dhip's handoff is now GPU-side: the split's front fence is created shared, imported into HIP as an external
semaphore (`HipNetworkDx::useFence`), and `launchAfter(wait, signal)` queues the semaphore wait, the network and the
signal on HIP's stream; the game's queue waits for the signal before the back. No CPU wait between the parts. Output is
byte-identical to the CPU-serialized handoff (48 of 48 replay files). `D4R_D3DHIP_SYNC=cpu` restores the old handoff.
Preset K's d3dhip was opt-in on RDNA3, `D4R_D3DHIP_K=1` (DXIL remains faster on 26.8.1), then the default there from
driver 26.10.1 on; since 2026-12-22 K runs the DXIL network on RDNA3 again (section below). On RDNA4 it is the default
in the fast set when the package has HIP layers (`compile_k.py --hip` with a gfx1201 kernel folder; the release
packages have none yet); `D4R_D3DHIP_K=0` keeps the DXIL network, and `[Kernels] PreferAccuracy = true` keeps it too.
RX 9070 XT, 26.10.1, harness, interleaved: 1.371 -> 1.297 ms at 1280x720 -> 2560x1440, 2.799 -> 2.744 at 1080p ->
4K, 1.406 -> 1.331 at 1706x960 -> 2560x1440. The HIP network's arithmetic differs from the DXIL network's (f32
against f16 accumulation): the output is not byte-identical (57 dB against the DXIL route on the motion scene, the same
quality-scene PSNR, blinds and flicker).

## K's default on RDNA3: the DXIL network again (2026-12-22)

With that day's shaders the DXIL network is the faster one on driver 32.0.32031: 1.67 against 2.14 ms in SDR and 1.77
against 2.22 in HDR at 1706x960 -> 2560x1440 (below). So `D4R_D3DHIP_K` unset now means the DXIL network on RDNA3, on
every driver, and `D4R_D3DHIP_K=1` picks d3dhip. Both take the same game inputs (`engine_k_refusal` and the input stage
are shared). A K package from before that day has no `d3d12_k_relu.bin`, and its DXIL network gives a wrong picture on
RDNA3: there the shim keeps d3dhip when the package has HIP layers, and logs that the models should be rebuilt.

HDR, harness, three interleaved rounds of 100 frames, medians (ms):

| Size | DXIL | d3dhip |
|---|---:|---:|
| 1280x720 -> 1920x1080 | 1.02 | 1.40 |
| 854x480 -> 2560x1440 | 1.63 | 2.08 |
| 2560x1440 -> 2560x1440 (DLAA) | 1.95 | 2.47 |
| 1920x1080 -> 3840x2160 | 3.60 | 4.30 |

Inputs checked, DXIL against d3dhip after 24 moving frames (37 cases, 46.6 to 71.7 dB; the shaders of release 0.2.0 give
24.6 and 29.3 dB in two of them): motion vectors at render and at display size, jittered, scaled and negated, RG16F, RG32F
and RGBA16 typeless, with a panning scene and a moving object; inverted and regular depth; automatic exposure, the game's
exposure texture (R32F, RGBA32F), exposure scale and pre-exposure; RGBA16F, RGBA32F, RGB10A2, BGRA8 and RGBA8 colour;
RGBA16F, RGBA32F, RGB10A2, R11G11B10F, RGB9E5 and RGBA8 output; dynamic resolution, textures wider than the frame, a reset
every frame, linear lighting; DLAA to Ultra Performance, 21:9 and 4K. Not checked: textures with a nonzero origin. In the
quality scene both routes score the same against the true picture (within 0.06 dB). That score needs
`D4R_HARNESS_QUALITY_AGE=0` with the native engine: the harness's default compares with the previous frame's picture.

## d3dhip K by default on RDNA3 from driver 26.10.1 (2026-11-10, replaced by the section above)

The default (`D4R_D3DHIP_K` unset) then took d3dhip on RDNA3 when the render GPU's driver is 32.0.32015 (AMD Software
26.10.1) or newer and the package has HIP layers; older drivers keep the DXIL network, the faster one on 26.8.1 (above).
The driver version comes from the render GPU's PnP driver key (`DriverVersion`), not from DXGI, so OptiScaler's
spoofing cannot change it; the shim logs it next to the render GPU. RX 7700 XT, 26.10.1, harness,
`scripts/hillclimb/perf/matrix-rdna3.json`, K packages rebuilt with the current compile_k.py:

| Case | DXIL | d3dhip |
|---|---:|---:|
| 1280x720 -> 2560x1440 | 2.48 (another session 2.94) | 2.26 |
| 1706x960 -> 2560x1440 (Ghost's Quality) | 2.61 | 2.39 |
| 1920x1080 -> 3840x2160 | 4.87 | 4.76 |

The DXIL network's time moved between sessions (2.48-2.94 ms at 1440p); d3dhip's did not (2.25-2.27).
Not measured: 26.8.1 (not installed), gfx1100/1102/1103, the game.

The gfx1101 HIP layers are now built without scratch (`kernels/windows-flags.txt`), which also lets vkhip run K in
native Vulkan games on RDNA3 (docs/experimental-vkhip.md). For d3dhip that flag set is byte-identical and
time-neutral (dx-K-*-hip within +-1.3%).

## Presets M and L through d3dhip on RDNA3 (2026-11-10)

D3D12 M and L on RDNA3 run the RDNA 3 package (FP16 WMMA, software FP8 storage); its DXIL network was the slow part
(M 8.3 ms, L 11.4 ms at 720p -> 1440p on an RX 7700 XT). The package's native HIP layers now replace it there, as on
RDNA4, by default when the package has them (`hipnet.bin`, `hip/`, `rdna3/m_planes.dxil`). The FP8 package's plane
stages cannot run on RDNA3 (FP8 WMMA), and the windows branch's input / expansion stages have no non-FP8 plane
variant, so the RDNA 3 engine keeps its own stages and converts between its token-major buffers and the network's
plane layout: `tokens` ([tok][64] FP8) into the network's input, its head into `dec1`, a byte permutation
(`engine/d3d12/m_planes.hlsl`, two dispatches). Everything else is the RDNA4 d3dhip machinery: the split list, the
GPU-fence handoff, one network per render size. `D4R_D3DHIP_M=0` or `D4R_DX_NET=dxil` keeps the DXIL network.
Since 2026-12-28 the default is `D4R_D3DHIP_M=2`: the HIP layers on RDNA 3 only, because preset L stopped after its first
frame with them in a game on RDNA 4 (OptiScaler, Streamline frame generation). `1` uses them on every GPU.

Since 2026-12-22 packages also hold stages that use the network's plane layout themselves (`rdna3/enc0_m_planes.dxil` and
`dec0_m_planes.dxil`, L's `enc0_l_planes.dxil` and `dec0_l_planes.dxil`). The runtime then skips both permutations; L's
two stages replace six (`engine/d3d12/endpoint_l.hlsl`), and M's expansion is `engine/d3d12/expand_m_planes.hlsl`. A
package without them runs as described above. With the wave64 reconstruction whose row loop is written out
(`post_m.comp` `D4R_REPEAT`): RX 7700 XT, 32.0.32031, output 2560x1440, harness, three interleaved rounds, six runs a
build, medians (GPU ms). Every image of K and L is equal; M's differs only by the corrected FP8 conversion, see below. K is the DXIL network, the default on RDNA3 since that day (above). K's images were equal but wrong, see "K's DXIL network on RDNA3" below; its times are from before that fix:

| Render size | K before | K after | M before | M after | L before | L after |
|---|---:|---:|---:|---:|---:|---:|
| 1706x960 | 1.98 | 1.72 (-12.8%) | 7.77 | 7.11 (-8.4%) | 13.13 | 10.92 (-16.8%) |
| 1484x835 | 1.94 | 1.69 (-13.1%) | 6.26 | 5.72 (-8.6%) | 10.39 | 8.72 (-16.1%) |
| 1280x720 | 1.91 | 1.66 (-13.2%) | 4.76 | 4.47 (-6.2%) | 7.85 | 6.60 (-15.9%) |
| 854x480 | 1.88 | 1.63 (-13.5%) | 2.71 | 2.52 (-7.2%) | 3.91 | 3.46 (-11.7%) |

### K's DXIL network on RDNA3 (wrong from 60f3210 to 2026-12-22)

`d4rReluAcc` (`engine/d3d12/coopmat_ags.hlsli`, only used by the portable `enc0`) read the f16 accumulator in RDNA4's
register layout and cleared registers 4 to 7. RDNA3 keeps one element in each of eight registers, so half of the first
layer's embedding became 0: a dot grid and stripes in Ghost of Tsushima, a smear behind moving objects in the harness.
Every check of that time compared a new build with an older one, so none showed it. The helper now treats all eight
registers alike; only `enc0.dxil` changes, and an RDNA4 package stays identical. PSNR of the DXIL network against
d3dhip, 40 frames, motion scene, before -> after (HDR frames tone-mapped with x / (1 + x)):

| Size | SDR (RGBA8) | HDR |
|---|---:|---:|
| 1706x960 -> 2560x1440 | 28.8 -> 53.2 dB | 36.1 -> 59.6 dB |
| 1280x720 -> 2560x1440 | 26.2 -> 46.9 dB | 33.1 -> 55.4 dB |
| 854x480 -> 2560x1440 | 24.1 -> 42.9 dB | 30.8 -> 51.5 dB |
| 640x360 -> 1280x720 | 23.8 -> 46.6 dB | 30.3 -> 56.0 dB |

Time at 1706x960 -> 2560x1440, three interleaved rounds of 150 frames, medians, before / after / d3dhip: SDR 1.684 /
1.667 / 2.142 ms, HDR 1.724 / 1.768 / 2.220 ms. Release 0.2.0 also has a fault on the d3dhip side: its `output_k_h40`
stages were built with `D4R_NO_TOKOUT`, so K's token feature was never written (fixed in c55fb50).

### M's FP8 conversion

M's expansion multiplied raw FP8 codes on RDNA3 from 60f3210 to 2026-12-22. The corrected conversion costs at most
0.03 ms and changes M's image: see "What changed" in
[approximations-windows-rdna3.md](approximations-windows-rdna3.md#what-changed). The new image is byte-identical to the
old build's with nothing but the conversion corrected (16 cases of up to 96 frames).

L's LDR reconstruction (`post_l*` in `l-ldr`) is now built as wave64. As wave32 it gave a few different pixels from
identical inputs in rare frames, and the history spread them: six runs of the same 96 frames gave six results at 854x480.
As wave64 all 24 runs were the same, equal to the wave32 image of the frames without the fault. The cause is not known.

Layers: `D4R_VKHIP_LAYERS=1 kernels/build.sh m DIR` for the gfx110x target (the dataflow set; the release ships it as
`kernels/<target>-swin-hip`), packaged with `compile_m.py --hip DIR`; `build-engine-models.py` does that on a gfx110x GPU.

RX 7700 XT, 26.10.1, HAGS off, harness, interleaved (bench.py, 3 rounds), same package both ways:

| Case | DXIL | d3dhip |
|---|---:|---:|
| M 1280x720 -> 2560x1440 | 8.33 | 5.53 (-33.6%) |
| M 1920x1080 -> 3840x2160 | 16.86 | 12.60 (-25.3%) |
| L 1280x720 -> 2560x1440 | 11.36 | 8.91 (-21.5%) |
| L 1920x1080 -> 3840x2160 | 23.49 | 20.00 (-14.9%) |
| Ghost of Tsushima, M, 1712x960 -> 2560x1440 LDR (game, gpu_eval) | 13.16 / 13.32 | 8.76 / 8.75 (-34%) |
| Ghost of Tsushima, L, same (game) | 19.28 | 15.09 (-22%) |

Lane B (the HIP layers' arithmetic): quality-scene truth metrics equal (M psnr 18.59 / 18.58, blinds 21.10 / 21.07,
flicker 0.01532 / 0.01531; L 18.58 / 18.58, 21.48 / 21.49, 0.01300 / 0.01297); 43.7 dB between the two after 100
motion frames, the same picture. Vulkan games on RDNA3 are unchanged (their M / L still take the staging path: these
layers spill and vkhip refuses spilling gfx11 kernels). Not measured: gfx1100 / 1102 / 1103, RDNA4 (untouched: its
FP8 package path is separate).

## Presets M and L through d3dhip: the layer chain (RDNA4, 2026-11-05)

D3D12 M and L take d3dhip by default when the package has HIP layers (since then: and no 64-lane stages,
`engine/d3d12/windows-m-tuning.md`; those are faster). The HIP network used to launch M's ten Swin
layers (L reuses them) as a graph of ordinary kernels, with a full barrier between consecutive layers. Isolated, that
graph took 956 us against vkhip's 0.80 ms for the same code objects, so d3dhip M was 3% slower than DXIL at 720p ->
1440p. vkhip chains the layers instead (`D4R_VKHIP_M_CHAIN`): a block sets a flag once its outputs are written, and a
block of the next layer waits only for the producer blocks it reads. On Windows, `engine/hip_net.cpp` now does the
same. It uses the same flag layout, launches each consumer layer with `hipExtModuleLaunchKernel(...,
hipExtAnyOrderLaunch)` (no AQL barrier), and clears the flags before each evaluation; the chained nodes launch
directly, not through a graph. It applies only to layers built with `SWIN_DATAFLOW` (`d4r_dataflow`);
`D4R_HIP_M_CHAIN=0` restores the barriers. The isolated graph drops from 956 to 787 us. The output is byte-identical.
RX 9070 XT, 26.10.1, harness, interleaved: M 1.689 -> 1.534 ms at 720p -> 1440p (DXIL 1.65), 3.431 -> 3.371 at
1080p -> 4K, 2.208 -> 2.095 at 720p -> 4K; L 2.450 -> 2.334 at 720p -> 1440p, 5.308 -> 5.251 at 1080p -> 4K.
Preset K's layers are not built with the flags and keep their graph.

## Results

| | Replay (ms) | Game, average (ms) | Game, range (ms) |
|---|---:|---:|---:|
| DXIL network | 2.71 | 2.55 | 2.51-2.89 |
| d3dhip, GPU fence, HAGS on | 2.50 | 2.40 | 2.32-2.70 |
| d3dhip, GPU fence, HAGS off | 2.50 | 2.44 | 2.40-2.51 |
| d3dhip, tuned kernels (below) | 2.446 | not measured yet | |

Hardware-accelerated GPU scheduling (HAGS) causes regular spikes at the two cross-queue waits; with it off the range
is a third as wide. Recommend HAGS off with d3dhip.

Frame budget (replay, tuned): front (setup, exposure, input) ~0.21, HIP network ~1.32, back (reconstruction) ~0.73,
cross-queue handoff ~0.2. The HIP network costs the same in all eight window phases (1.345-1.359 ms per graph).

## Kernel flags tuned for Windows HIP on gfx1101

Swept one flag at a time per layer from the shipped flags, two rounds, every variant checked for byte-identical
output; the set below is 55 us faster than the shipped one (2.501 -> 2.446 ms) and byte-identical. The biggest gains:
enc2 102 -> 80 us and dec2 94 -> 78 us without `PWIN_NO_BUFFER_IMG` (buffer images win on Windows' HIP runtime).
Measured on Windows only: the source flag lines also drive the Linux builds, where these choices were tuned the other
way, so they are not in `kernels/k/*.hip` yet.

| Layer | Flags |
|---|---|
| enc0 | `-mcumode -DWM_HALF_BPERMUTE -DPWIN_VEC_SCALAR -DWM_CVT_ASM -DPWIN_PK_ELEM -DPWIN_PACKED_RESIDUAL -DPOS_NORM_LANE -mllvm -amdgpu-set-wave-priority` |
| enc1 | `-DPOS_VSHARE1 -DPWIN_VEC_SCALAR -DPWIN_PK_ELEM -DPOS_DIRECT_NORM -DWM_HALF_BPERMUTE` |
| enc2 | `-DPWIN_VEC_FROM_WEIGHTS -DPWIN_NORM_OWNER -mllvm -amdgpu-set-wave-priority` |
| enc3 | `-mllvm -amdgpu-set-wave-priority -DWM_HALF_BPERMUTE` |
| enc4 | `-DWM_HALF_BPERMUTE` |
| dec5 | `-DPOS_NORM_LANE -DPWIN_PACKED_RESIDUAL` |
| dec4 | `-DPOS_NORM_LANE` |
| dec3 | `-DWM_HALF_BPERMUTE -mllvm -amdgpu-set-wave-priority -DPWIN_PK_ELEM` |
| dec2 | `-DPWIN_VEC_FROM_WEIGHTS -DPWIN_NORM_OWNER -mllvm -amdgpu-set-wave-priority` |
| dec1 | `-DPWIN_VEC_FROM_WEIGHTS -DPWIN_QKV_SPLIT -DPWIN_NORM_OWNER -mllvm -amdgpu-set-wave-priority -DWM_HALF_BPERMUTE` |
| dec0 | `-mcumode -DWM_HALF_BPERMUTE -DWM_CVT_ASM -DPWIN_PK_ELEM -DPWIN_PACKED_RESIDUAL -DPOS_NORM_LANE -mllvm -amdgpu-set-wave-priority -DPOS_VSHARE1` |

## Tried and rejected

- Memory-word handoff (`hipStreamWaitValue32` / `hipStreamWriteValue32` against a D3D12 spin shader, as the Linux
  path does): HIP's stream memory operations on imported D3D12 memory never meet D3D12's writes or reads on Windows,
  in either direction (the wait hangs; the written word stays 0).
- Splitting the reconstruction so its head-independent part runs during the HIP network: that part is 0.38 of
  0.73 ms, but the only expensive piece, the 5x5 Catmull-Rom history resample (0.124 ms), would hand 16 bytes per
  pixel to the second pass (~0.14-0.17 ms to read back at 1440p): no gain. The other head-independent parts are cheap
  but hand over much more (the staged tile alone ~99 MB per frame).
- Reconstruction as wave32: slower (2.541 vs 2.453 ms) and 7 of 48 outputs differ (the highlight quad exchange).
- Input stage as wave64: byte-identical, slightly slower (2.463 vs 2.457 ms).
- DXIL network prefetch depth 4 instead of all tiles: byte-identical, -0.056 ms on 26.10.1 (not taken over: the
  d3dhip route does not run the DXIL network).

## What is left

Within byte-identical output the remaining pieces are the cross-queue handoff (~0.2 ms, Windows' cost of two queues),
the exact reconstruction (0.73 ms) and the large HIP layers (enc0, enc1, dec1, dec0: ~0.92 ms of the network, already
tuned). Native-half Gaussian sums in the reconstruction (the reference's own arithmetic, -0.06 ms) differ from the
current Windows build's f32 sums, which were chosen because AMD's Cyberpunk application profile breaks native half
accumulation.

## d3dhip with D3D12 1.618: every list has its own vtable (2026-12-22)

Subliminal (Unreal Engine 5.8, ships D3D12Core 1.618) ran RR F fast at 14 ms instead of 10 on an RX 7700 XT: d3dhip never ran.
With that runtime and AMD's driver a command list gets a private vtable at its first Reset, whose drawing and binding methods
lead straight into amdxc64.dll. Compute lists have a vtable of their own in every runtime. d4r_d3d12_split.h hooked the shared
vtable of direct lists only, so it never saw such a list close: each frame waited 2 s for its split, 16 times, then the DXIL
network took over. WARP shows none of this, a GPU device does.

The split now swaps the vtable pointer of the one list it splits, from begin() to Close, and calls the second list's own methods.
d4r_d3d12_submit.h hooks Reset in the vtable the tracked list really has. A split that never saw its Close ends d3dhip at once.

Checked on the GPU with Windows' D3D12 and 1.618, on direct and compute lists (`D4R_HARNESS_QUEUE=compute`), 1280x720 -> 2560x1440,
40 frames: RR F exact and fast, K, M and L give the last frame of the build before, bit for bit, at the same speed (one run each).
F fast with 1.618: 14.4 ms before, 10.0 after. `tools/test_d3d12_split.cpp` and `test_d3d12_submit.cpp` pass on both list types.
Not tested: Linux (vkd3d-proton).
