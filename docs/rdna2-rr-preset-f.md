# DLSS Ray Reconstruction preset F on RDNA2 (`gfx10` / `gfx1032`)

*Status: working exact prototype and no-prune int8 DP4A fast model (Speed = fast) on RX 6600 XT (gfx1032),
RADV Mesa 26.3.2, Vulkan 1.4.363. Synthetic replay validated bit-exactly against the independent CPU reference for
all 16 exact network stages; not yet run in a game capture.*

Preset F is DLSS 4.5's Ray Reconstruction model (`D4RR0002`, the `rr2_*` kernels of `nvngx_dlssd.dll` 310.9.1).
Before this change it could only run on gfx11/gfx12: the native stages were compiled as `rr2_m.comp` /
`rr2_w.comp` with `GL_KHR_cooperative_matrix` and either native FP8 matrices or RDNA3's f16 cooperative-matrix
emulation (`engine/rr/rr_gfx11.glsl`). RDNA2 has neither, so both cached preset F models failed during pipeline
creation on an RX 6600 XT:

- `rr-f` (`arithmetic` absent / FP8): requires `CooperativeMatrixKHR`, `Float8EXT` and
  `Float8CooperativeMatrixEXT`; RADV gfx1032 has no such extension/feature and ACO cannot assemble gfx10 FP8
  instructions.
- `rr-f-gfx11` (`arithmetic gfx11`): still requires `GL_KHR_cooperative_matrix`; RADV gfx1032 has no
  `VK_KHR_cooperative_matrix`, and its SPIR-V lowering reached `v_wmma_f32_16x16x16_f16`, which gfx1032 cannot
  assemble.

This adds `arithmetic gfx10` (`D4R_RR_GFX10=1`): the same exact RR2 arithmetic as the RDNA3 model, with every
16×16×16 f16 cooperative-matrix operation replaced by a software product on RDNA2's
`v_dot2c_f32_f16` (`SPV_VALVE_mixed_float_dot_product`, capability 6912 / instruction 6916).

## What the hardware actually gives us

Measured/queried on the RX 6600 XT (Navi 23, gfx1032):

| Capability | Result |
|---|---|
| `VK_KHR_cooperative_matrix` | **absent** (RADV gfx1032) |
| `VK_EXT_shader_float8` | **absent** |
| `shaderFloat8` raw feature bit | reported `1` by RADV, but the extension is absent and ACO rejects FP8 conversions/dot |
| `VK_VALVE_shader_mixed_float_dot_product` | present, rev 1 |
| `shaderMixedFloatDotProductFloat16AccFloat32` (6912 / `OpFDot2MixAcc32VALVE` 6916) | **supported** |
| `shaderMixedFloatDotProductFloat16AccFloat16` (6913 / 6917) | unsupported; ACO aborts on `v_dot2_f16_f16` |
| `shaderMixedFloatDotProductFloat8AccFloat32` (6915 / 6918) | unsupported; ACO aborts on `v_dot4_f32_fp8_fp8` |
| `VK_KHR_shader_integer_dot_product` (dp4a / `v_dot4_i32_i8`) | present |

Microbenchmarks on the same card (GPU timestamps, 1024 waves):

| instruction | MACs / lane-instruction | measured |
|---|---:|---:|
| `v_fma_f32` | 1 | ~10.75 TFLOPS |
| `v_dot2c_f32_f16` / `v_dot2_f32_f16` | 2 (f32 accumulation) | ~21.5 TFLOPS |
| `v_pk_fma_f16` | 2 (f16 accumulation) | ~20.5 TFLOPS raw, not exact |
| `v_dot4_i32_i8` / `v_dot4c_i32_i8` | 4 (int8) | ~21.7 T-MAC/s |

`v_dot2_f32_f16` is therefore the correct primitive: same 2-MAC pitch as packed f16 FMA but with f32 accumulation,
and it matches the gfx11 software-WMMA path in `kernels/common/wmma_layout.h` that was already validated
bit-identical to gfx11 WMMA on random and whole-network data.

Int8 DP4A was evaluated and rejected for the exact path: an e4m3 value is
`sign × 4-bit significand × 2^exponent`; four arbitrary e4m3 products in one `dot4` do not share a power-of-two
scale, so direct int8 quantization is approximate (simulated ~36–45 dB quantisation SNR depending on distribution;
this is a quantisation simulation, not an image PSNR or the fixed-peak-1 linear-RGB PSNR used below) and would need
per-block scale reductions and requantization traffic. It could be tested later as an explicitly relaxed build, not
as a replacement for the reference arithmetic.

## Design

### Reuse of the RDNA3 arithmetic

The gfx10 model is compiled with the same defines as the gfx11 model plus the software-CM switch:

```
-DRR_GFX11 -DRR_G11_FAST -DRR_GFX10
```

Everything that is not cooperative-matrix-specific is therefore shared verbatim:

- FP8 codes in the arena/shared memory and the ZLUDA gfx11 K order (`rr_gfx11.glsl`);
- branchless widening/encoding helpers (`g11_wid2`, `g11_sc4`, `g11_code*`);
- P-order shared-memory words and the widened weight-file copy (`widen_weights.py`, `W_WIDE`);
- `rr2_m.comp`'s block structure, `rr_gfx11_k32.glsl` weight addressing, hybrid `enc0`/`dec0_1` generation
  (`gen_rr2_enc0.py`, `RR2_RECW`), and the translated output stages (`ptx2rr.py`);
- wave32 network stages and wave64 output stages.

### Software cooperative matrix (`engine/rr/rr_gfx10.glsl`)

Representations:

```glsl
struct G10M { uint d[8]; };    // A8 / B8: eight packed f16x2 words in ZLUDA operand position order
struct G10F8 { float e[8]; };  // ACC: eight f32 values per lane in the gfx12 accumulator layout
struct G10H8 { float16_t e[8]; }; // HAC: eight binary16 values per lane
```

No `coopmat` type or cooperative-matrix capability is emitted. `ACC`/`HAC` elements use a single accessor macro
(`RR_E`) so the same source compiles under both the gfx11 and gfx10 builds.

**Output layout** (unchanged from the existing stages' elementwise code): lane `l` holds column `l & 15`; element
`i` (`0..7`) is logical row `i + 8·(l >> 4)`.

**Operand layout** optimized for RDNA2's fused DPP8 form:

- A: lane `l` holds row `g10_arow(l) = (l & 7) | ((l & 16) >> 1)` — rows 0..7 duplicated in both 8-lane groups of
  half 0, rows 8..15 duplicated in both groups of half 1. Loading uses the same `g10_arow` in weight `LDA` and
  shared-memory `LD8A`/`LD8AP`.
- B: lane `l` holds column `l & 15`, duplicated in both halves (unchanged from gfx11).

**Product:**

```glsl
#define G10_ROW(I, BD) { \
    const uint av_ = swizzleInvocationsMaskedAMD(a.d[d], uvec3(0x18u, (I), 0u)); \
    o.e[I] = g10_dot2(unpackFloat2x16(av_), unpackFloat2x16(BD), o.e[I]); }
// for d = 0..7: G10_ROW(0..7, b.d[d])
```

The mask `uvec3(0x18, I, 0)` is the DPP8 broadcast from lane `I` within each 8-lane group. RADV/ACO fuses this
into one `v_dot2c_f32_f16_dpp` per dot2 (no separate move once the accumulator is nonzero). The first implementation
used the row-share-style mask `uvec3(0x10, 2I, 0)`, which RADV lowers to a separate `v_permlane16_b32` on gfx10
(ACO's masked-swizzle lowering only uses DPP row-share on gfx11+) — two instructions per MAC step. Switching layout
and mask halved the product instruction count and gave a measured 1.86× speedup on the 320×180 replay.

### Exact arithmetic with scaled-up weights (RDNA2)

The exact reference arithmetic is ZLUDA's gfx11 lowering: e4m3 operands are widened to binary16 of
`value * 2^-8`, products and the accumulator are scaled by `2^-16`, the sum is scaled back by `2^16` and rounded to
binary16 once per 32-deep K step. The original gfx10 port did those `2^-16`/`2^16` f32 multiplies on every K32
step. The optimization keeps the arithmetic bit-identical while pairing scales that cancel in the product:

- `widen_weights.py --gfx10-header` reads the stage header (`rr2_stage.h`, written by `rr2_pack.py`) and stores the
  A/B weight matrices (all except the guide head `W_WH`) scaled up by `2^8` (the binary16 of `value * 256`); the
  code checks that no code in those ranges is ≥256 (which would overflow f16). `W_WH` has a 448 code and stays
  scaled like the gfx11 copy. Tables and all other bytes keep the gfx11 widening and bit-14 mask (`ACTW`).
- Shared-memory and accumulator operands keep the gfx11 `value * 2^-8` widening. A weight product therefore already
  carries the true value: `K32` accumulates in f32 directly and needs no scale multiplies, and `K32F`/`K32BF` round
  straight into `HAC` (binary16) on the final step of a chain instead of the `f32→f16→f32` round trip.
- Products whose operands both come from shared memory/accumulators (attention `P V`, the guide head) use `K32B`,
  the original both-scaled form. The attention score product keeps the explicit scaled bias path; `rr2_pack.py`
  stores the `bias_f` table pre-scaled by `2^-16` when `D4R_RR_GFX10=1`, removing the per-element multiply.
- A first experiment that made *all* widened operands unscaled required a runtime f16 multiply per shared-memory
  widening call and broke ACO's multiply/conversion fusion; it was neutral/slower and was replaced by the mixed-scale
  scheme above.
- The B weight tensors (`WV`) are reordered in the widened copy by `widen_weights.py` so each lane's 16 f16 values
  (8 ZLUDA k-pair dwords) are contiguous; `LDB` is two 16-byte loads instead of 16 strided 16-bit loads, with no
  change in weight file size.

### Selective pre-widened shared operands (gfx10 layout)

`RDNA2` also pre-widens selected shared arrays once on store instead of widening on every load. A gfx10 shared
layout groups the four P-order code words (16 codes) of an operand tile into its eight G10M dwords
(`[d0..d7]`), so an operand load is eight contiguous shared words and `SHPUT`/`G10_STWORDS` widen once:

- `D4R_RR_G10_WIDE_XT` (default `dec0_0 enc2 dec2_1`): `XT` holds widened binary16.
- `D4R_RR_G10_WIDE_KVS` (default `enc0 dec0_0 dec4_0 dec4_1 dec3_0 dec3_1`): `KVS` holds widened binary16.
- Both are overridable (space-separated stage lists) and empty disables them. Measurements showed larger-channel
  stages lose more from the extra LDS traffic/space than the removed widening saves (`dec1_0`, `dec1_1`, `enc2`
  KVS) — the RX 6600 XT profile chose the default sets. `KIND 1` and `KIND 5` (`enc1`, `dec0_1`) keep codes.

### Exact codegen/occupancy optimizations (`engine/rr/rr2_m.comp`)

`engine/compile_rr2.py` enables the arithmetic-neutral codegen wins (`P1LOOP`, `P1PVLOOP`, `WSTORE`, `MERGE_LOOP`)
for all gfx10 builds (exact and opt-in relaxed, never gfx11), and `RR_G10_PACK` on the per-mode stage lists below;
every experiment was checked to produce zero differing bytes across both phased and single-window arena snapshots
on the exact build:

- `RR_G10_P1LOOP` (all native stages and both hybrid stages): the attention QK/V `kt` loop is `[[dont_unroll]]`.
  Phased `p1` VGPR drops 256 -> 128 (4 -> 8 waves/SIMD) where LDS allows on `enc3/4/5` and `dec3_0/1`, and
  256 -> 160 (4 -> 6) on `dec4_0/1`; non-phased `dec1_1` and `enc1` drop 256 -> 160. `_m` spills fall from
  `dec3_0` 31 -> 0, `enc3` 5 -> 0, `dec4_0` 105 -> 21, `dec4_1` 68 -> 22, `enc4` 74 -> 28 and `enc5` 69 -> 22.
  Alone this cut 640x360 -> 1920x1080 from 8.014 to 7.757 ms total and 960x540 -> 1920x1080 from 15.234 to
  14.741 ms.
- `RR_G10_P1PVLOOP`: the non-unrolled PV `c` loop of phase 1 (smaller code; `dec4_1` p1 28 -> 26 us at 360,
  53 -> 49.5 us at 540).
- `RR_G10_WSTORE`: store the widened accumulator directly into the `WIDE_KVS`/`WIDE_XT` shared layout via
  `g11_wid2`, skipping the `g11_wid2 -> codes -> g11_sc4` round-trip (`dec0_0` 932 -> 908 us at 360,
  1962 -> 1919 us at 540; smaller gains elsewhere and smaller code).
- `RR_G10_MERGE_LOOP`: non-unrolled merge `ks` loop on the CM stages `enc1..enc4` (`enc4_p4` 104624 -> 32232 bytes,
  `enc3_p4` 84616 -> 27420, `enc2_m` 95636 -> 68920, `enc1_m` 95632 -> 77340; `enc1` 782 -> 754 us at 360 and
  1608 -> 1544 us at 540).
- `RR_G10_PACK`: pack the persistent AT/ML/rv state into binary16 pairs between `K32` steps (exact same
  arithmetic/rounding; eliminates spills and raises occupancy only on `enc2`, `dec1_0`, `dec2_1`: 256 -> 160 VGPR,
  4 -> 6 waves/SIMD). It is not enabled globally because it regresses phased/low-workgroup stages and ML packing adds
  pack/unpack overhead on `enc4`. Exact default stage list `enc2 dec1_0 dec2_1`; the relaxed build also packs `enc1`
  (its longer f32 live ranges otherwise jump from 160 to 256 VGPR), so its default list is
  `enc1 enc2 dec1_0 dec2_1`. Overridable on either build with `D4R_RR_G10_PACK="stage ..."` / `"all"` (empty
  disables); ignored on gfx11 builds.

Combined fresh build from the pinned DLL (byte-identical `.spv` to the combined experiment):
replay timings, 2 interleaved runs vs baseline, frame 0, 20 repeats:

| input -> output | baseline network / total | exact + codegen network / total | total reduction |
|---|---:|---:|---:|
| 640x360 -> 1920x1080 | 7.150 / 8.005 ms | 6.761 / 7.619 ms | ~4.8% |
| 960x540 -> 1920x1080 | 14.382 / 15.261 ms | 13.57-13.70 / 14.44-14.60 ms | ~4.3-5.3% |

An earlier 3-pair interleaved run of the same combined model measured 8.043 -> 7.687 ms total at 360 and
15.629 -> 14.716 ms at 540 (~0.38 ms and ~0.91 ms total reductions, respectively; GPU clock variation moves stage
times slightly, so the table reports ranges).

### Optional relaxed gfx10 build (explicitly opt-in)

`D4R_RR_GFX10_RELAXED=1` builds an approximate gfx10 model (never the default; exact stays `D4R_RR_GFX10=1` alone).
It drops the intermediate binary16 rounding between the 32-deep steps of a product chain (`K32` keeps f32 through
the chain; final stores/residuals still round once), analogous to the RDNA3/RDNA4 relaxed builds, and inherits the
gfx10 codegen wins and PACK occupancy settings above. `D4R_RR_GFX10_RELAXED=2` additionally defines
`RR_RELAXED=2` and lets the driver fold the remaining conversion guards and midpoint refinements (and skips
`spv_exact_convert.py` on the gfx10 modules), like the RDNA3/RDNA4 relaxed level 2. Measured on the RX 6600 XT,
interleaved frame 0, 20 repeats, 640×360 → 1920×1080 and 960×540 → 1920×1080:

| build | 360→1080 network / total | 540→1080 network / total |
|---|---:|---:|
| exact | 6.756 / 7.613 ms | 13.536 / 14.411 ms |
| `D4R_RR_GFX10_RELAXED=1` | 6.593 / 7.450 ms (~2.1%) | 13.206 / 14.081 ms (~2.3%) |
| `D4R_RR_GFX10_RELAXED=2` | 6.580 / 7.437 ms (~2.3%) | 13.184 / 14.060 ms (~2.4%) |

All outputs are finite. Level 2 on 640×360 → 1920×1080 against exact on the three synthetic temporal frames
(linear RGB, fixed peak 1, unclipped, alpha excluded; frames 0/1/2 separately, not tonemapped or pooled):
SNR **42.49 / 43.88 / 43.41 dB**, PSNR 46.17 / 47.50 / 47.01 dB, max abs difference 0.0378–0.0603. (PSNR is
`-10 log10(mean squared error)` on the linear RGB values with fixed peak 1; SNR is the signal-to-noise ratio on
the same linear RGB data.) This is a quality trade-off (~40 dB class like the other relaxed builds), not bit-exact. The gain is much smaller than the
RDNA3 relaxed builds because gfx10 already has pre-scaled widened weights and the `v_dot2` product dominates; the
conversion/rounding instructions dropped here are only a few percent of frame time, not the ~20–30% they are on
RDNA3 where FP8 conversions dominate the instruction mix.

### Speed = fast on RDNA2 (`rr-f-gfx10-fast`)

*The installer now also sets `D4R_RR_G10_LEAN=1`, about 12% faster than the build measured below:
[rdna2-speedups.md](rdna2-speedups.md).*

`[RayReconstruction] Speed = fast` (`D4R_RR_SPEED=fast`; `ultra` and `fastest` are old names normalized to `fast`)
on RDNA2's **Vulkan engine route** (the model selection in `tools/d4r_nvngx_shim_native.cpp` via
`d4r_rr_model_folder`) loads `engine/rr-f-gfx10-fast`, the reproducible no-prune int8 DP4A fast model: compiled with
`D4R_RR_GFX10=1 D4R_RR_GFX10_INT8=1` and the reference stage lists
`D4R_RR_G10_QK16="enc0 dec0_0 dec0_1"` and
`D4R_RR_G10_ACC16="enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1"`. No calibration or prune data is required.
Everything is derived from the user's pinned `nvngx_dlssd.dll`; the build is not bit-exact.

`packaging/build_engine_models.sh` runs every model compiler through a cleared environment (`RR_ENV_CLEAR` removes
all inherited `D4R_RR_*`, `D4R_RR2_*` and `D4R_PTX2RR_*` variables) and applies only each recipe's explicit
switches, so a developer shell cannot change a model. It does **not** post-process the fast model with host
`spirv-opt`: `enc0.spv` and `enc0g.spv` are the compiler's unoptimised outputs, which makes the recipe independent
of whether a host has SPIRV-Tools installed. Earlier reference timings applied `spirv-opt -O` to those two stages;
the measurements in this document and the `Speed = fast` quality numbers below use the unoptimised outputs.
Measured on the RX 6600 XT at 960×540 → 1920×1080 with the same replay method as the table below (three
interleaved rounds, frame 0 best of 20): unoptimised fast **8.884 ms total / 8.097 ms network**; with `spirv-opt -O`
on `enc0.spv` and `enc0g.spv` **8.911 ms total / 8.131 ms network** (slightly slower here, within the round-to-round
spread). At 640×360 → 1920×1080: unoptimised **4.888 ms total / 4.126 ms network** vs optimised
**4.890 ms total / 4.130 ms network**. The optimised and unoptimised SPIR-V bytes differ, while the replayed outputs
were byte-identical on all three synthetic frames; because the speed gain was negligible and host `spirv-opt` made
the build machine-dependent, the step was dropped.

The Vulkan route addresses the fast model with the same GPU-arithmetic split as the exact one:
`engine/rr-f-gfx11-fast` on RDNA3, `engine/rr-f-gfx10-fast` on RDNA2. The native Windows D3D12 engine route
(`tools/d4r_nvngx_shim_native_d3d12.cpp`) only knows RDNA3's `engine/rr-f-gfx11-fast`, so Speed = fast there
applies to RDNA3 and RDNA2 runs exact (there is no gfx10 D3D12 fast package). Exact stays the default; when the
fast folder is missing the shim logs once and runs exact. The omitted prune-calibrated `fastest` preset requires
private calibration/prune data (its `engine/rr/s9` tooling/`D4R_RR_G10_PRUNE` support are not part of this tree), so
it is not source-reproducible; `Speed = fastest` is normalized to `fast`. The separate relaxed gfx10 builds
(`D4R_RR_GFX10_RELAXED=1|2`) and the experimental `D4R_RR_GFX10_DP4A` build remain explicit opt-ins and are not
selected by Speed = fast.

**Speed vs exact on RX 6600 XT.** Measured on RX 6600 XT (gfx1032, RADV), `d4r-rr` built from this tree, three-frame public synthetic inputs from
`scripts/windows/rr-synthetic-inputs.py` at 640×360 or 960×540 → 1920×1080, with
`D4R_RR_TIME_REPEAT=20 D4R_RR_NO_UPLOAD=1 D4R_RR_NO_WRITE=1`. Three interleaved rounds rotated the model order;
the table gives the frame-0 best-of-20 median [min..max] over the three rounds. The published `fast` model is the
unoptimised compiler output.

| input → 1080p | exact network / total (ms) | fast network / total (ms) | total speedup | fast + `spirv-opt` (dropped) network / total (ms) |
|---|---:|---:|---:|---:|
| 640×360 | 6.646 / 7.500 [7.500..7.512] | **4.126 / 4.888 [4.881..4.897]** | 1.53× | 4.130 / 4.890 |
| 960×540 | 13.302 / 14.173 [14.170..14.192] | **8.097 / 8.884 [8.882..8.891]** | 1.59× | 8.131 / 8.911 |

The user's earlier in-game Alan Wake 2 testing reported roughly 15 ms → 8 ms at 540→1080; these synthetic replay
numbers are not game FPS. The exact model stayed `rr-f-gfx10` (`rr.txt` SHA-256 `ad1f2606…`, 54 `.spv`); the fast
model is `rr-f-gfx10-fast` (`rr.txt` SHA-256 `51b9019d…`, 54 `.spv`).

**Quality vs exact.** The fast model is lossy, not a bit-exact variant. On a local Alan Wake 2 clip evaluated in an
earlier run against the exact model (private capture inputs, not part of this repository and not re-run for this
change), the reported quality was **49.05 dB mean / 43.48 dB minimum tonemapped PSNR** (tonemapped domain, not linear
RGB; earlier private-clip run, not re-run here), with 1.78 temporal error and 0.34 max error. On the public synthetic
replay inputs from `scripts/windows/rr-synthetic-inputs.py` used for the retained timings above (linear RGB, fixed
peak 1, unclipped, alpha excluded; frames 0/1/2 evaluated separately, not pooled, not tonemapped), fast vs exact
measures **50.930 / 53.429 / 54.019 dB** at 640×360→1920×1080 (max abs 0.02246 / 0.02051 / 0.01758) and
**50.691 / 53.345 / 53.935 dB** at 960×540→1920×1080 (max abs 0.02637 / 0.01855 / 0.01758); all outputs are finite.
Here PSNR is `-10 log10(mean squared error)` computed directly on the linear RGB output values with fixed peak 1
(the values are not clipped; values above 1 are kept), alpha is excluded, and each named frame is scored on its own.
These are synthetic-replay numbers, not game-capture quality. An earlier draft/report quoted fast-vs-exact linear
PSNR of 29–34 dB; that figure used a different metric (16-bit-scale data/normalization) and is not comparable to
these 50–54 dB linear RGB fixed-peak-1 numbers.

Visually the model is approximate: int8 weight/activation quantisation, rank-16 `Wqk` on `enc0`/`dec0_0`/`dec0_1`
and binary16 accumulators on the deep stages can soften fine detail and edges and can introduce slight temporal
shimmer on moving high-frequency features. The earlier local AW2 clip review of the more aggressively pruned
variants (**not** part of this build) noted visible softness, faded fine texture such as wood grain and curtain folds,
and temporal error concentrated on moving hair/coat outlines (faint shimmer); the unpruned fast model's reported
temporal error is lower (1.78). Use `Speed = exact` for NVIDIA's arithmetic bit-for-bit.

### Opt-in int8 DP4A path (`D4R_RR_GFX10_INT8=1`, default-off)

`D4R_RR_GFX10_INT8=1` builds an explicitly approximate RDNA2 model whose native stages use pre-quantised int8
`v_dot4c_i32_i8_dpp` products (`engine/rr/rr2_q8.comp`, `engine/rr/rr_gfx10_int8.glsl`,
`engine/rr/rr2_pack.py q8_tiles`). The exact default is unchanged: without the flag `compile_rr2.py` emits the same
shaders and weights as `D4R_RR_GFX10=1` alone, and `D4R_RR_GFX10=1` still selects `rr2_m.comp` and the exact
arithmetic. `D4R_RR_GFX10_INT8_STAGES="..."` limits the int8 network stages (default `all`, meaning every network
stage including its phased shaders; hybrid `enc0`/`dec0_1` blocks included). Guide heads use a specialized exact
two-feature product (only the 3 encoder gate or 4 decoder feature rows that are read are computed, with the same
binary16 rounding) and the translated hybrid tails remain exact. With `D4R_RR_GFX10_INT8=1` the output passes also
use the opt-in relaxed forms: `post` is generated with `ptx2rr.py --unguarded` without `spv_exact_convert.py`, and
`down.spv` is compiled from the native GLSL equivalent `engine/rr/rr2_down_opt.comp` (its `.json`/argument metadata
still comes from the generated downsampler, so the manifest format is unchanged).

Design:

- Weights are quantised offline per output column over full K (symmetric signed int8, float32 scale, round-to-nearest)
  and packed as `[output tile][16 float32 scales][K tile][16 rows x 4 packed K words]`. `widen_weights.py` ignores
  the `Q` entries; original entries and `W_WIDE` are preserved for the exact guide heads.
- Shared activations are quantised in the producer to signed int8 per token (one scale per channel over all 64
  tokens for V), using packed f16 maxima and round-to-nearest packing via the f32 magic constant `1.5 * 2^23`
  (`12582912.0`) with low-byte extraction through `floatBitsToUint` bit operations; this is round-to-nearest-even for
  `|q| <= 127`. The internal activation quantization is direct from the binary16 product/residual values (no
  intermediate e4m3 round-trip). Input arena FP8 codes are decoded directly (`g11_sc4`/`g11_sc4p`) and output arena
  tokens still use the exact FP8 code conversion (`Q8R2`/`G11_CODES`).
- A product accumulates int32 over its full K, then dequantises once per output tile. In attention, V uses one
  per-channel scale over all 64 keys so PV accumulates all four 16-key blocks in int32 and dequantises once per
  channel tile. Persistent residual r is packed as f16x2 pairs.
- For `C == 32` the symmetric 64×64 score matrix computes only its 10 unique 16×16 blocks (four diagonal plus six
  off-diagonal pairs) across the four waves, exchanging the six off-diagonal blocks transposed through a padded
  shared-memory array (9-word row stride; six 16-row slots of 16×9 words) with one barrier. The cubic softmax
  numerator is evaluated as a packed f16x2 formula instead of `W_CUBIC` table lookups, and its final mask conversion
  keeps both f16 halves' low 10 bits (bits 5..14) in one packed operation, bit-exact to the scalar half path. The
  MLP hidden activation is also computed in a packed f16x2 formula and quantised directly to int8 (both the KIND 4
  embedding branch and the general KIND 0/2/3 path) with `precise` f16 temporaries so phased and single-window shaders
  stay bit-identical; P quantisation cancels the per-query softmax normalisation `r` (quantising `ep` directly and
  carrying `r` in `p_eff`).
- QK/V, attention scores, P, PV, O, Nb, MLP down/up, embedding/expand and the CM merge are all int8 products for
  KIND 0/1/2/3/4/5. The CM merge computes only tiles with `m = wv + 4*j < CM/16` (no duplicate recomputation of the
  last tile when `CM/16` is not a multiple of 4). The final guide head uses the exact two-feature `Q8G2` product in
  `engine/rr/rr_gfx10_int8.glsl`: lane half `hl` computes features `2*hl` and `2*hl+1` from weight rows 0,1 (hl0) or
  2,3 (hl1) with the original `K32B`/`K32BF` dot2 order, scaling and binary16 rounding, then
  `subgroupShuffleXor(packFloat2x16(hvH2), 16)` brings hl1's features to hl0 for the gate/alpha/HD stores. KIND 5
  aliases the XT8/KVS and r/MS handoff buffers into one 8.5 KiB shared allocation with padded 17-word rows for the
  two 64-row handoff buffers.
- Phased shaders (`RR2_PHASE` 1-4/5) in `rr2_q8.comp` exchange int8 records (`SC_OB/SC_OSC/SC_NB/SC_NS/SC_RV/SC_HB/
  SC_HS`, plus KIND 2 `SC_XT/SC_XS/SC_XR`) using padded token-row strides (`64*(C/4+1)` for `SC_NB` and `SC_XT`),
  and `compile_rr2.py phase_record_words()` emits the matching `phases` words. Phased int8 outputs are byte-identical
  to the single-window int8 shader (`D4R_RR2_SPLIT_WINDOWS=0`), so any stage can run either routing without changing
  results.
- The opt-in output passes: `post` built unguarded (no exact-convert pass, no opaque-zero guards in the translated
  module) and `down` native (`engine/rr/rr2_down_opt.comp`, equivalent separable 5-tap 3->2 binary16 filter with the
  same 16x16 workgroups and the same arena/value buffers as the translated kernel). The exact default still builds
  the guarded translated `post`/`down` through `spv_exact_convert.py`.
- Explicit quality/speed switches: `D4R_RR_G10_INT8_WOFOLD` (default `enc0 dec0_0 dec0_1`: fold Wv·Wo offline for
  the C==32 stages), `D4R_RR_G10_INT8_GRP8` (default off: one weight scale per 8 output columns),
  `D4R_RR_G10_MLP_PAIR` (default off: paired-branch MLP), `D4R_RR_G10_QK16` (default empty: rank-16 `Wqk` in the
  named stages), `D4R_RR_G10_ACC16` (default empty: binary16 attention/MLP accumulator elements in the named stages)
  and `D4R_RR_G10_MLPSPLIT` (default empty: branch-split C==32 MLP, not part of the fast recipe). The other stage
  lists are documented in `compile_rr2.py`. No calibration or prune data is used by any build.
- Development history for these changes, including rejected experiments and per-session bit-identity checks, is in
  [rdna2-rr-int8-history.md](rdna2-rr-int8-history.md).

### Shader build and runtime selection

- `engine/compile_rr2.py`: `D4R_RR_GFX10=1` sets the defines, defaults to exact arithmetic (`RELAXED=0`), disables the
  one-wave `RR2_G11_1W` variant, appends widened weights (with the gfx10 layout and scale), and writes
  `arithmetic gfx10` to `rr.txt`. Gfx10 also builds the four-phase kernels for the deep stages (KIND 0, 2, 3:
  `enc3..enc5`, `dec4_0..dec3_1`) and the runtime uses the 160-window split threshold (previously gfx10 built no
  phases and split only at 48 windows). `D4R_RR_GFX10_RELAXED=1|2` adds `-DRR_G10_RELAXED` (and `-DRR_RELAXED=2`
  at level 2) without changing the manifest; `D4R_RR_GFX10_DP4A=1` adds the experimental `-DRR_G10_DP4A` path.
  `D4R_RR_GFX10_INT8=1` builds the int8 DP4A path (`rr2_q8.comp`, all stages or
  `D4R_RR_GFX10_INT8_STAGES`, unguarded `post`, native `down`), with optional `D4R_RR_G10_QK16`,
  `D4R_RR_G10_ACC16` and `D4R_RR_G10_MLPSPLIT` stage lists; the reference fast recipe sets the QK16/ACC16 lists
  and leaves `D4R_RR_G10_MLPSPLIT` empty.
- `engine/rr/ptx2rr.py`: `GL_KHR_cooperative_matrix` and cooperative-matrix MMA helper definitions are omitted
  under `RR_GFX10` (the translated output stages and the hybrid pre/post tails contain no surviving `mma` calls),
  while the shared `mms` scratch declaration used by `movm_trans` remains.
- `engine/rr/rr2_m.comp` / `rr2_w.comp`: cooperative extension and type definitions are conditional; accumulator
  indexing goes through `RR_E`; zero accumulators use `RAC_ZERO()`.
- `engine/runtime_rr2.inc`: recognizes `arithmetic gfx10` (no cooperative matrix or float8 needed).
- `tools/d4r_engine_compat.h`: accepts `arithmetic gfx10` on devices without f16/FP8 cooperative-matrix tuples.
- `tools/d4r_nvngx_shim_native.cpp` (the Vulkan engine route): on non-FP8 devices selects `engine/rr-*-gfx11` when
  the f16 cooperative matrix tuple exists, otherwise `engine/rr-*-gfx10`; the Speed = fast slot likewise selects
  `engine/rr-f-gfx11-fast` on RDNA3 or `engine/rr-f-gfx10-fast` on RDNA2 (`tools/d4r_engine_compat.h`
  `d4r_rr_model_folder`). The native Windows D3D12 engine route
  (`tools/d4r_nvngx_shim_native_d3d12.cpp`) only knows `engine/rr-f-gfx11-fast`, so RDNA2 runs exact there.
- `tools/d4r_vulkan_frontend.inl`: no longer disables the native Vulkan engine solely because
  `VK_KHR_cooperative_matrix` is absent (dot2/gfx10 paths do not need it).
- `engine/replay_rr.cpp`: enables `VK_VALVE_shader_mixed_float_dot_product` and its
  `shaderMixedFloatDotProductFloat16AccFloat32` feature when present (spec-correct for the harness; the game/engine
  path uses the game's device, where RADV already accepts the capability as the existing K/M dot2 stages rely on).
- Packaging/config lists include `rr-f-gfx10` and `rr-f-gfx10-fast`; `packaging/build_engine_models.sh` builds both
  from the pinned `nvngx_dlssd.dll` 310.9.1 through the normal installer path. `rr-f-gfx10-fast` is the no-prune
  int8 DP4A fast model (`D4R_RR_GFX10=1 D4R_RR_GFX10_INT8=1`, the reference QK16/ACC16 stage lists, no host
  `spirv-opt` post-processing, and no prune/calibration data requirement or missing-data error).

Model size on disk for `rr-f-gfx10` is ~32 MB (same family as `rr-f-gfx11`), with no extra runtime buffers; the
engine's memory footprint and launch shape are unchanged. The software product uses only registers (no LDS scratch,
no extra barriers); the widened shared layout increases LDS only on the selected stages.

## Validation

On the local RX 6600 XT, using the pinned DLL 310.9.1 and the extracted PTX corpus:

1. **Exact CPU reference, all 16 stages:** a separate validator recomputed every 8×8 window from the independent
   NumPy reference (`engine/rr/rr2_ref.py`, `enc1_ref.py`, `dll_weights`) for frames 0, 1 and 2 (reset + temporal)
   on 64×64 → 128×128 synthetic inputs: **972 windows / 49,116 inside-token comparisons / zero differing bytes or
   values** across `enc0..enc5`, `dec4_0..dec0_1` (tokens, merged tokens, guide values and half-res guide). `enc0`
   tokens were checked from the `enc0g` gather record (its guide/output tail uses game textures and was not checked);
   `dec0_1` uses the first four channels of its `y` tokens for the guide gate because the DLL's `dec0_1` guide head
   bytes are not a valid head (the kernel's own blob uses the token gate; both CPU path and GPU snapshot agree).
2. **Snapshot regression of the optimizations:** the final exact fresh build's arena snapshots after all 16 stages
   for all 3 frames (48 files) are byte-identical to the original DPP8 prototype's snapshots in both default phased
   mode and `D4R_RR2_SPLIT_WINDOWS=0` single-window mode (`0` differing files in both 48-file sets). The final
   snapshots also pass the full CPU validator above (`ALL OK` for frames 0, 1, 2).
3. **SPIR-V / ACO:** every model `.spv` has no `CooperativeMatrixKHR`, `Float8EXT` or `FloatE4M3` capability
   (capabilities are `DotProductFloat16AccFloat32VALVE`, `Float16`, `Int16`, `Int64`, `StorageBuffer8/16BitAccess`,
   group-uniform subgroup operations, etc.). Disassembly across the compiled pipelines shows ~98k
   `v_dot2c_f32_f16_dpp`, ~580 `v_mov_b32_dpp`, and **zero** `v_permlane16_b32`.
4. **Replay:** `d4r-rr` exits 0, all 45 debug output images are finite, and images are deterministic for a given
   frame/input sequence.
5. **Timing (synthetic replay, no input upload/write, best of 20 repeats, RX 6600 XT):**

   Gfx10 phase splitting (with the phase-1 `oH` store fix above) was then validated against the CPU reference
   (`ALL OK`) and measured (network / total):

   | input → output | original DPP8 baseline | exact pre-phases | exact + phases |
   |---|---:|---:|---:|
   | 640×360 → 1280×720 | 8.298 / 8.688 ms | 7.730 / 8.120 ms | ~7.15 / ~7.53 ms |
   | 640×360 → 1920×1080 | 8.294 / 9.148 ms | 7.739 / 8.595 ms | **7.149 / 8.005 ms** |
   | 960×540 → 1920×1080 | — | 14.796 / 15.669 ms | **14.338 / 15.212 ms** |

   (The 720p phase total is derived from the 1080p phase network 7.149 ms plus the 720p output 0.379 ms; the 1080p
   output is 0.844 ms. Game measurement in Alan Wake 2 by the user: 8 ms at 360→1080, 16 ms at 540→1080 with the
   exact pre-phases build.)

   Later temporal frames of the same 3-frame synthetic sequence are ~3–5% slower in both builds. These are replay
   measurements of a tiny synthetic scene, not game FPS and not a comparison against NVIDIA hardware.

   **Exact arithmetic ceiling:** at 960×540 the frame's matrix work is ~87.0 GMAC; at the measured
   `v_dot2c_f32_f16` peak (~10.4 TMAC/s) the zero-overhead dot2 time alone is ~8.37 ms, plus ~0.85 ms for the
   output passes. Halving the 16 ms game time is therefore not reachable with exact dot2 arithmetic; the current
   exact network is at ~55–58% of that peak. The remaining exact gap is instruction overhead around the dot2s
   (shared widening/conversions/loads); a token-lane scalar-weight rewrite could in principle push dense stages
   from ~58% to ~85% of peak (~1.4–1.5× network), not 2×. Going beyond that needs higher-throughput approximate
   arithmetic (e.g. int8 DP4A block-scaled, ~2× peak with quality loss).
6. **Per-stage profile (640×360 → 1920×1080, with phases, frame 0, µs):** before optimizations:
   `enc0 1275, enc1 782, enc2 407, enc3 207, enc4 160, enc5 73, dec4_0 120, dec4_1 111, dec3_0 179, dec3_1 159,
   dec2_0 345, dec2_1 314, dec1_0 588, dec1_1 538, dec0_0 932, dec0_1 889, post 589, down 230`; final exact build:
   `enc0 1273, enc1 655, enc2 363, enc3 194, enc4 130, enc5 72, dec4_0 115, dec4_1 106, dec3_0 175, dec3_1 153,
   dec2_0 343, dec2_1 295, dec1_0 535, dec1_1 468, dec0_0 908, dec0_1 895, post 589, down 230` (the 1280×720
   output profile has post ~269, down ~102).
7. **Relaxed build:** outputs finite and deterministic, exact build unaffected; see the relaxed section for the
   speed/SNR numbers.
8. **Cheap repo checks:** `python3 -m py_compile` on the touched Python files, `bash -n install.sh
   packaging/build_engine_models.sh`, `tests/test_gpu_compatibility.py` (37 assertions), `tests/test_shim_config.py`
   (19 tests), `tests/test_rdna2_native_output.py` (10 tests, 4 skipped), `tests/test_vulkan_config.py` (1 test) and
   `tests/test_model_builder.py` pass; `tools/d4r_engine_compat.h` header smoke test passed earlier.

## Known limits / next steps

- **Exact arithmetic only by default.** The relaxed gfx10 build is opt-in and approximate; exact stays the default.
- **Game capture validation in this tree not done:** the retained fast-model measurements are synthetic replay
  runs. The AW2 clip figure above comes from an earlier private local run and was not re-run for this tree; a full
  comparison against a capture or an RDNA3/RDNA4 reference remains to be done here, and no model is copied into a
  game install directory.
- **RDNA2 vkhip/HIP:** `kernels/common/wmma_layout.h`'s `wm_mma` proves the DPP row-share HIP path is ~72
  instructions/product vs 64 DPP8 dot2 instructions here, and RADV refuses gfx10 code objects, so the Vulkan engine
  path is the portable route. A HIP path remains possible on AMD's Windows driver only and is not integrated here.
- **Remaining exact opportunities measured/considered:**
  - token-lane scalar-weight dot2 layout (wave owns 32/64 tokens, wave-uniform SGPR weight operand): microbench
    measured 84–96% of dot2 peak vs 62–75% for the DPP8 load-heavy pattern, but it requires rewriting accumulator
    layouts/elementwise code and channel-tile chunking; the existing `rr2_tok10.comp` prototype is KIND 3-only and
    was slower, so a full rewrite is a large project with a projected ~1.4–1.5× dense-stage ceiling, not a quick win.
  - int8 DP4A is the opt-in approximate full-network path (all native/phased/hybrid stages and output passes).
    The no-prune int8 DP4A fast model (`D4R_RR_GFX10=1 D4R_RR_GFX10_INT8=1` with the QK16/ACC16 stage lists) is
    the Speed = fast model; it is not bit-exact. The calibrated prune/HSTAT presets are intentionally omitted
    because they require private calibration/prune data and are not source-reproducible.
  - the gfx10 DPP8 layout inherently duplicates 16×16 operands across lane halves (`G10M` = 8 VGPRs), so some
    C=128/160 stages still hit high VGPR counts; the implemented loop/packing changes cut the largest spills and
    raised occupancy on the attention/MLP stages, but a token-lane scalar-weight layout or sharing widened operands
    across output tiles remains the next larger exact direction.
  - pre-widening more shared arrays is limited by LDS traffic/occupancy: the measured defaults are in
    `compile_rr2.py`; larger-channel stages were slower.
  - C=32 attention and MLP dominate `enc0`, `dec0_0` and `dec0_1` (~1.0-1.1 ms attention and ~0.5 ms MLP per stage
    at 960x540 -> 1920x1080); a specialized small-C/token-lane path was not implemented.
- **Windows native D3D12:** the D3D12 RR runtime still requires `gfx12 arithmetic` and has no gfx10 DXIL build;
  this change targets the Vulkan engine / Linux Proton route. Its Speed = fast selection only knows RDNA3's
  `rr-f-gfx11-fast`, so RDNA2 there runs exact. The installer's model builder now produces `rr-f-gfx10` and
  `rr-f-gfx10-fast` for the Vulkan runtime, and the config/packaging lists include them.
- The model generated during development lives outside the repo (private NVIDIA-derived data). Build it locally with
  `D4R_RR_GFX10=1 python3 engine/compile_rr2.py --dll nvngx_dlssd.dll OUT --ptx-dir PTX_DIR` or let `install.sh`
  build `rr-f-gfx10` automatically.

## Reproduction commands

```sh
# 1. extract preset F PTX once from the pinned nvngx_dlssd.dll 310.9.1 (private data, keep outside the repo)
python3 kernels/tools/extract_dlss_ptx.py nvngx_dlssd.dll PTX_DIR

# 2. build the exact RDNA2 model
D4R_RR_GFX10=1 python3 engine/compile_rr2.py --dll nvngx_dlssd.dll OUT/rr-f-gfx10 --ptx-dir PTX_DIR
# 2b. build the no-prune int8 DP4A fast model (Speed = fast)
D4R_RR_GFX10=1 D4R_RR_GFX10_INT8=1 D4R_RR_G10_QK16="enc0 dec0_0 dec0_1" \
  D4R_RR_G10_ACC16="enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1" \
  python3 engine/compile_rr2.py --dll nvngx_dlssd.dll OUT/rr-f-gfx10-fast --ptx-dir PTX_DIR
# install.sh / packaging/build_engine_models.sh clears all inherited D4R_RR* variables and builds both recipes itself.

# 3. replay against synthetic inputs (D4R_ENGINE_RR_ARENA_SNAP=1 dumps per-stage arena snapshots for validation)
engine/build.sh /tmp/d4r-engine
D4R_RR_TIME_REPEAT=20 D4R_RR_NO_UPLOAD=1 D4R_RR_NO_WRITE=1 D4R_ENGINE_RR_STAGE_STAMPS=1 \
  /tmp/d4r-engine/d4r-rr OUT/rr-f-gfx10 INPUTS OUT-IMAGES
```

For the Vulkan engine route's game runtime (Proton/RADV) the exact model is placed in `d4r/engine/rr-f-gfx10` and
the Speed = fast model (the no-prune int8 DP4A fast model) in `d4r/engine/rr-f-gfx10-fast` (the Vulkan route shim
selects them automatically on an RDNA2 GPU; the native Windows D3D12 route does not select `rr-f-gfx10-fast`). The
prune-calibrated `fastest` preset is intentionally omitted and not source-reproducible; `Speed = fastest` is
normalized to `fast`.
