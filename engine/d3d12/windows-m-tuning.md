# Preset M on the native Windows D3D12 backend: tuning notes

## NVIDIA's own arithmetic for a 64-lane wave (RDNA 4, 2026-12-25)

On RDNA 4 with AMD's driver, `Speed = exact` (the default) now gives NVIDIA's picture, in less time than the HIP layers it
replaces. The stages are `front_x64.hlsl` (input and expansion), `layer_x64.hlsl` (network), `post_x64.hlsl` and
`down_x64.hlsl`, built as `*_x64v2.dxil` (`compile_m.py exact_dxil_stages`). `Speed = fast` still takes `*_w64v2.dxil`, without the
binary16 roundings. vkd3d-proton and packages without the new files run the 32-lane stages as before. Preset L has both sets too,
since 2026-12-28: [below](#preset-l-for-a-64-lane-wave-2026-12-28).

RX 9070 XT at AMD's default clocks, driver 32.0.32031, Performance mode, GPU milliseconds of `EvaluateFeature` in a game's
command list, behind other work (`d3d12_dlss_harness.exe` with `D4R_HARNESS_GPU_TIMING`, `D4R_HARNESS_THRASH_MB=1024` and
`D4R_HARNESS_THRASH_REPEAT=16`; without so much of it the card stays in a state 1.5 times slower). NVIDIA's are from its DLSS
programming guide:

| | 1080p | 1440p | 4K |
|---|---:|---:|---:|
| 32-lane exact stages, before | 1.18 | 1.96 | 4.36 |
| HIP layers, before (without the roundings) | 1.01 | 1.66 | 3.47 |
| **exact** | **0.75** | **1.30** | **2.85** |
| `Speed = fast` | 0.63 | 1.05 | 2.32 |
| RTX 5070 | 0.75 | 1.33 | 2.98 |
| RTX 5080 | 0.49 | 0.80 | 1.74 |

**Picture.** 140 random sequences that nothing had been checked with before (outputs of 139x149 to 2560x1920, half of them odd, ratios
of 1 to 3, HDR and LDR, render- and display-resolution motion, jittered vectors, rectangles, resets, changing render sizes, NaN and
infinities) are NVIDIA's (its kernels through ZLUDA) pixel for pixel. For this comparison the half-resolution history has to
be stored as ZLUDA stores it, `D4R_ENGINE_M_HALF_F32=1` (rgba32f). The default is RGB10A2, NVIDIA's own format; AMD's sampler
returns its codes up to three f32 ulps from the others, and the network's feedback turns that into 54 dB (45 at worst, 40 other
sequences), as it does any difference. `Speed = fast` is 48 dB from NVIDIA's there (43 at worst), the stages from before 49 (35 at
worst; they refused 22 of the 40).

**Merged steps (2026-12-27).** The network's activation now takes the product of each of its two sums unrounded, as an RTX card does:
NVIDIA's compiler merges them (`fma.rn.f16`), ZLUDA does not. So the network is no longer ZLUDA's to the last bit; the comparison
above is from before. Against an RTX 5070 Ti (Cyberpunk 2077, 1706x960 -> 2560x1440, 4 sequences of 48 frames, mean PSNR,
tone-mapped) 56.3 dB before, 56.5 now, not visible, and 1.5 % less time (2.02 -> 1.99 ms).

**What NVIDIA's parameters are**
- The reconstruction is 1.5 times the output, rounded up, its half-resolution image rounded up again, and the downsample takes
  an odd output as the next even one (`../m_sizes.h`).
- The network runs over the tokens of the largest render size, whatever the frame's; those past the picture are its mirror image.
- A changed render size keeps the history. Only a frame larger than the buffers starts anew, with larger ones: they
  grow at most four times (`grownCapacity`), and the frame counter, the previous jitter and the exposure go on.
- The exposure's grid depends on the quality mode (`../exposure_grid.h`), and the order of its additions decides the last bit.
- The ratios of the sizes are quotients of their own; none is another one's reciprocal.

**What the arithmetic takes**
- Two 16-deep products on an f32 sum, then one rounding to binary16. `r16` (`w64.hlsli`) rounds in two f32 fused multiply-adds,
  which a 64-lane wave issues on both vector units; a conversion there and back takes three cycles, and `f16tof32(f32tof16(x))`
  truncates in this driver.
- Binary16 sums and products that have to be binary16: AGS's element-wise operations, the only ones that the driver packs in pairs.
- The driver fuses, reorders and shares float operations, `precise` or not. `ADD` and `MUL` (`exact_m.hlsli`) pass a one or a zero
  that it does not know. It also merges an f32 sum with the conversion behind it, which rounds once where NVIDIA rounds twice.
- The order of every sum: the attention's normalisation, the softmax's denominator, the filters' taps.
- A constant such as `cond ? 0.5 : 1.0` is a double in HLSL, and so is what it is multiplied with.

**Where the time went**
- No barriers: the layers wait for the blocks they read (`flow.hlsli`), and expansion, reconstruction and downsample run in turns
  of a few rows through two rings of at most 256 rows (`tail64.hlsli`). As whole images those are 125 MB at 4K, which leave the
  caches. `D4R_ENGINE_M_CHAIN=0` and `D4R_ENGINE_M_TURNS=0` put the barriers back, `D4R_ENGINE_M_X64=0` takes the old stages.
  `tests/test_m_exact_set.py` checks every wait for every size: one for a row that comes later costs 26 ms.
- The tube's blocks are four token rows high instead of eight: its grid has too few of the long waves to fill the GPU to a block's end.
- Loads are asked for early and kept there by a branch that is never taken; so are the registers of a loop.

Tried without gain: the exact stages shared with `Speed = fast` (5% slower there), 16 x 16 pixels a wave in the reconstruction,
packed 16-bit sums in the layers, f32 sums for the reconstruction, other ring and turn sizes, a rounding in one instruction,
an input stage whose lanes outside the picture store out of bounds instead of in a branch (exact 0.0 to 0.1% faster, `Speed = fast`
0.3 to 0.5% slower), the chained layers' rows of blocks dispatched in z instead of y (the same picture; 0.2 to 0.4% faster in exact, 0.3%
in `Speed = fast`: too little for a second form of the dispatch). An odd number of blocks in a row costs nothing by itself: without
the chain, `m_enc1` and `m_dec1` take 3% longer with 109 than with 108, but under 0.5% longer with 111 than with 110.

Differences of `Speed = fast` that are not roundings: its network leaves out the tokens past the picture, and it refuses render sizes
under 64.

## The place in the previous picture (2026-12-31)

The reconstruction reads the previous picture between its pixels, and what it reads becomes the next frame's previous picture. An
error to one side adds up that way, most of all in a slow move. Three were left, each far below one of the sampler's 256 steps:
- NVIDIA's texture unit cuts a coordinate down to 21 binary places first: up to 0.0018 texel in the 3840 that 1440p output has here.
  `place21` cuts it as well. The sampler then takes the step of NVIDIA's for 98 to 100% of the places, instead of 68 to 92%.
- `1.0 / size` in a shader is a last place short on this card for some sizes (3840, not 2160). The runtime works it out now
  (`rtx_rcp.h`).
- `Speed = fast` had the middle tap's place within 0.0011 texel, always to one side; now it divides, as the exact set does.

Measured with these three alone, before the arithmetic below ("RTX arithmetic matching"): with one Newton step for the size,
exact, and a polynomial within 0.00006 texel for the middle tap. Shift against the pictures of an RTX 5070 Ti (four Cyberpunk
2077 sequences, 1706x960 -> 2560x1440, every fourth frame from the eighth), across and down, in thousandths of a pixel:

| | M | L |
|---|---:|---:|
| `Speed = fast`, before | -2.2, -2.3 | -3.0, -2.8 |
| **now** | **0.3, 0.0** | **0.2, 0.1** |
| exact, before | -1.1, -1.3 | -1.5, -1.4 |
| **now** | **0.3, 0.0** | **0.4, 0.1** |

M against NVIDIA's kernels after 23 frames of a picture that moves by 0.14, 0.09 pixels a frame: -10.4, -1.2 before, 0.4, -0.8 now.
None of it can be seen. The PSNR stays (M 56.2 dB, L 57.0; two builds of NVIDIA's own kernels are as far from each other, because the
history feeds every rounding back), and so does the time (M 1.610 and 1.614 ms, L 2.497 and 2.508). The Vulkan shaders are as before.

## Preset L for a 64-lane wave (2026-12-28)

L has both sets as well. Network and downsample are M's shaders with L's weights; its own are the input stage and the expansion
(`layer_x64.hlsl` and `layer_m64.hlsl` KIND 3 and 4, blocks of 8x8 pixels) and the reconstruction (`post_x64.hlsl`, `post_m64.hlsl`
`PRESET_L`). The DXIL network is the default where a package has them, as for M; without them L runs on the HIP layers as before.

GPU milliseconds, RX 9070 XT, measured as M's above (behind other work), Performance mode:

| | 1080p | 1440p | 4K |
|---|---:|---:|---:|
| HIP layers, before | 1.62 | 2.69 | 5.72 |
| **exact** | **1.11** | **1.90** | **4.12** |
| `Speed = fast` | 0.89 | 1.52 | 3.29 |

Without the other work:

| | 960x540 -> 1080p | 1280x720 -> 1440p | 1706x960 -> 1440p | 1920x1080 -> 4K |
|---|---:|---:|---:|---:|
| 32-lane exact stages (`D4R_DX_NET=dxil`), before | 1.76 | 3.06 | 4.82 | 6.64 |
| HIP layers, before | 1.50 | 2.61 | 4.13 | 5.83 |
| **exact** | **1.04** | **1.80** | **2.87** | **4.03** |
| `Speed = fast` | 0.92 | 1.41 | 2.24 | 3.14 |

**Picture.** Against the 32-lane exact stages, sequences of 48 frames, 1440p output: 60 to 62 dB (`Speed = fast`: 60 to 62). In the
harness's scene 46 dB (LDR 44), as far as the HIP layers are from them. What differs:
- the network's merged steps (see above). Built with the earlier activation, the network's layers return the same bytes;
- the 32-lane shaders write a fused multiply-add in the reconstruction's pixel position and in the position of the recurrent
  feature, and the driver rounds its product first. Here it stays fused, as in the GLSL source;
- the motion images are rounded to binary16; the 32-lane stage's store truncates;
- the previous colour's conversion differs in its last bit on a few pixels, which flips a dithered FP8 feature now and then (first in
  the tenth frame; 61 dB when it is the only previous frame's feature). Which operation it is was not found.

With the earlier activation and all the rest as it is, the pictures are 61 to 63 dB from the 32-lane stages' (the harness's scene:
67 to 77).

Against the pictures of an RTX 5070 Ti (DLSS 310.9.16) for two recorded Cyberpunk 2077 sequences, 48 frames each,
1706x960 -> 2560x1440, mean PSNR of the tone-mapped pictures in dB:

| | first | second |
|---|---:|---:|
| HIP layers, before | 61.98 | 60.21 |
| 32-lane exact stages, before | 61.99 | 60.20 |
| **exact** | **62.10** | **60.43** |
| `Speed = fast` | 61.79 | 60.05 |

## Rounding the stored history (2026-12-30)

M and L keep their picture as binary16 for the next frame, and the store cuts it toward zero: AMD's driver does so, and an NVIDIA
card too. Each frame loses a little that way and the next one builds on it, so a picture at rest gets darker.
`[DLSS] RoundHistory = true` (`D4R_ENGINE_ROUND_HISTORY=1`, off by default) rounds instead: `PostParams.historyUp` adds half a step
(0x1000) to the f32 before the store cuts it, in both sets for a 64-lane wave. It is read every frame, so the menu can switch it
in the game. (K has no such loss; what the setting does there is in [windows-k-tuning.md](windows-k-tuning.md).)

Brightness in Spider-Man 2 (DLSS 310.7.0, recorded, 1280x720 -> 2560x1440) against the game's own frames of the same moment, median of
32x32 blocks in linear light: the end of a clip whose camera has stood still for two seconds, and frame 64 of a still scene.

| | M, clip | L, clip | M, still | L, still |
|---|---:|---:|---:|---:|
| RTX 4060 Ti | -1.46% | -3.82% | -0.45% | -0.81% |
| `Speed = fast` | -1.48% | -3.94% | -0.45% | -0.87% |
| **with `RoundHistory`** | **-0.23%** | **-0.12%** | **-0.19%** | **-0.14%** |

The harness's scene against the true picture (mean of the last 17 of 300 frames, `Speed = fast`; `exact` gains the same):

| dB, off -> on | M | L |
|---|---:|---:|
| 1706x960 -> 2560x1440, still | 23.79 -> 24.26 | 24.38 -> 26.28 |
| panning by 1,0 | 24.90 -> 25.26 | 22.42 -> 23.56 |
| panning by 3,2 | 21.63 -> 21.75 | 19.68 -> 19.75 |
| panning by 5,3 | 30.77 -> 31.20 | 29.93 -> 31.38 |
| inverse, panning by 2,1 | 19.62 -> 19.73 | 18.72 -> 19.00 |
| 1920x1080 -> 3840x2160, still | 21.53 -> 21.65 | 20.35 -> 20.46 |
| 1280x720 -> 1920x1080, no automatic exposure, panning by 2,1 | 23.42 -> 23.57 | 23.01 -> 22.98 |
| 1280x720 -> 2560x1440, LDR, panning by 2,1 | 20.55 -> 20.54 | 20.82 -> 20.82 |

It leaves NVIDIA's picture for that: 240 frames of that clip are 53.5 -> 50.7 dB (M) and 54.6 -> 49.0 dB (L) from the RTX 4060 Ti's.
GPU time stays (RX 9070 XT, `fast`, 1706x960 -> 2560x1440): M 1.609 -> 1.613 ms, L 2.514 -> 2.519 ms. Off, the output is
byte-identical to the build before.

## RTX arithmetic matching in M and L (2026-12-31)

What still came from a fit or from this card, measured against an RTX 5070 Ti's pictures (both sets unless it says `fast`):
- **Output-resolution motion** took the neighbour's vector in up to a third of the reconstruction's rows and columns. Its pixel x reads
  texel int((x + 0.5) * (1 / width) * motion width), and at 3 : 2 that is a whole number for every third x: a last place less is the texel
  before. The runtime works the sizes' reciprocals out as an RTX card does (`rtx_rcp.h`; this card's own 1 / 3840 is a last place short).
- **The features' noise** (`fast`): the value in binary16, plus the noise, cut to FP8, then converted. The 1e-20 that kept
  zeros away from the conversion is gone.
- **Softmax** (`fast`): constants (0x3873, 0x3B6B, 0x2466 in binary16) instead of a fit of the same curve, and five bits of
  mantissa in its exponential.
- **The activation** (`fast`) itself, where it was twice of it with half of that behind the matrix: below 2^-6 FP8 has a fixed step, and half of a
  rounded double is another value there. With the softmax 0.5% (M) and 0.3% (L) less time, and steadier long runs.
- **Filtered reads of 16-bit float images** (history, motion) give binary16 on an RTX card. A `Texture2D<float16_t4>` does the same here for free.
- **Merged multiply-adds** (exact): the reconstruction's Gaussian and the features' blend take one product of each sum unrounded.
- **tanh** in binary16 (`w64.hlsli tanhCut`): the argument itself below 1 / 256, 1 from 8 on, cut and not rounded. Right for all FP8 values and
  their halves, which are all that comes there: a table would give the same.
- **Writes into 8-bit and 10-bit images** and **filtered reads** have the card's rounding (`rtx_texture.hlsli`), and so has the game's
  output if it is of 8 or 10 bits: one code less than before in 1.5% of the values.
- **The downsample** (`fast`) adds in binary16 from the first texel on, as the exact set does.
- **The merged tokens' limit** is 6.28125, 2 pi in binary16.

RX 9070 XT, 1706x960 -> 2560x1440, tone-mapped PSNR of the first frame with a history and the mean from the fourth on, against an RTX 5070 Ti:

| before -> now | M `fast` | M exact | L `fast` | L exact |
|---|---:|---:|---:|---:|
| render-resolution motion | 57.0, 58.2 -> 56.8, 58.2 | 58.7, 58.4 -> 58.9, 58.5 | 58.4, 59.3 -> 58.4, 59.3 | 60.4, 59.6 -> 60.4, 59.7 |
| **output-resolution motion** | 56.3, 55.5 -> **56.9, 57.7** | 57.8, 55.8 -> **58.9, 58.0** | 57.3, 56.4 -> **58.5, 59.4** | 58.5, 56.7 -> **60.4, 59.5** |
| LDR | 65.7, 66.9 -> 65.8, 67.0 | 67.6, 67.3 -> 67.7, 67.2 | 67.4, 68.1 -> 67.7, 68.5 | 69.6, 68.8 -> 69.6, 68.8 |

What else changes in `fast` does not show in PSNR (which moves by 0.3 dB with any change at all): a drift of the picture by 2 to 3 thousandths of
a pixel up and left is gone, and so is its loss of sharpness (M -0.09 -> +0.01%, L -0.06 -> -0.01%) and LDR's brightness (-0.022% -> 0).

GPU ms in a game's command list, before -> now: M `fast` 1.617 -> 1.628, exact 2.098 -> 2.101; L `fast` 2.489 -> 2.498, exact 3.212 -> 3.205.

A trap: AMD's compiler folds `float16_t(asfloat(asuint(x) + 0x1000u))` into a mixed-precision multiply-add that takes x as it was. `h4` (AGS) or a
mask of the low 13 bits holds. Tried without gain in `fast`: exponentials cut to binary16, the softmax's three roundings in between (0.4% of M's
time, 0.5% of L's), the reconstruction's exponent in binary16 (1.0%, 0.5%).

## The same pictures in less time (2026-12-31)

Every picture is byte for byte the one of the build before: 38 cases each for M and L in both sets (four recorded Cyberpunk 2077 sequences,
ratios from 1 to 3, odd sizes, 4K, LDR, outputs of 8, 10 and 11 bits, output-resolution motion, resets, changing render sizes, broken
texels, `RoundHistory`, without the chain and without the turns). So are more than a
thousand random sequences: broken values, other formats, exposures, jitters and motion at their limits. (At a jitter of 0.6 pixels, which is more than the
half a pixel that NVIDIA allows, L `fast` now and then does not repeat its own picture, in the build before as well.)

**All steps together** (2027-01-02) against the build from before the first one (2026-12-31): GPU ms of a frame, RX 9070 XT at AMD's default settings, driver
32.0.32031, recorded Cyberpunk 2077 frames in compressed textures, each build in a process of its own, by turns. Behind a copy of 192 MB the caches are empty,
as other passes of a game leave them.

| | `fast` | behind the copy | exact | behind the copy |
|---|---:|---:|---:|---:|
| M, 960x540 -> 1920x1080 | 0.654 -> 0.582 (-11.1%) | 0.668 -> 0.595 (-11.0%) | 0.792 -> 0.736 (-7.2%) | 0.803 -> 0.749 (-6.6%) |
| M, 1280x720 -> 2560x1440 | 1.101 -> 0.964 (-12.4%) | 1.092 -> 0.964 (-11.7%) | 1.368 -> 1.274 (-6.8%) | 1.309 -> 1.218 (-7.0%) |
| M, 1706x960 -> 2560x1440 | 1.616 -> 1.437 (-11.0%) | 1.566 -> 1.374 (-12.2%) | 2.107 -> 1.960 (-7.0%) | 2.007 -> 1.847 (-8.0%) |
| M, 1920x1080 -> 3840x2160 | 2.436 -> 2.122 (-12.9%) | 2.375 -> 2.020 (-14.9%) | 3.018 -> 2.823 (-6.5%) | 2.936 -> 2.703 (-7.9%) |
| L, 960x540 -> 1920x1080 | 0.956 -> 0.858 (-10.3%) | 0.930 -> 0.854 (-8.1%) | 1.178 -> 1.086 (-7.9%) | 1.121 -> 1.038 (-7.3%) |
| L, 1280x720 -> 2560x1440 | 1.635 -> 1.455 (-11.0%) | 1.545 -> 1.379 (-10.8%) | 2.046 -> 1.885 (-7.9%) | 1.933 -> 1.779 (-8.0%) |
| L, 1706x960 -> 2560x1440 | 2.510 -> 2.269 (-9.6%) | 2.382 -> 2.153 (-9.6%) | 3.213 -> 2.956 (-8.0%) | 3.074 -> 2.830 (-8.0%) |
| L, 1920x1080 -> 3840x2160 | 3.609 -> 3.220 (-10.8%) | 3.475 -> 3.084 (-11.3%) | 4.514 -> 4.197 (-7.0%) | 4.391 -> 4.047 (-7.8%) |

The first steps one by one, GPU ms, undervolted (compare within a pair only), both builds by turns in one process:

| | 1280x720 -> 1440p | 1706x960 -> 1440p | 1920x1080 -> 4K |
|---|---:|---:|---:|
| network, M `fast` | 1.037 -> 1.012 | 1.551 -> 1.503 | 2.309 -> 2.247 |
| M exact | 1.278 -> 1.250 | 1.962 -> 1.909 | 2.854 -> 2.792 |
| L `fast` | 1.539 -> 1.490 | 2.351 -> 2.262 | 3.370 -> 3.262 |
| L exact | 1.909 -> 1.863 | 2.997 -> 2.902 | 4.226 -> 4.113 |
| reconstruction, M `fast` | 1.004 -> 0.983 | 1.472 -> 1.447 | 2.234 -> 2.186 |
| L `fast` | 1.480 -> 1.446 | 2.249 -> 2.223 | 3.257 -> 3.184 |
| downsample, M `fast` | 0.992 -> 0.985 | 1.479 -> 1.469 | 2.209 -> 2.186 |
| M exact | 1.244 -> 1.238 | 1.901 -> 1.896 | 2.774 -> 2.752 |
| L `fast` | 1.460 -> 1.444 | 2.238 -> 2.231 | 3.195 -> 3.176 |
| L exact | 1.864 -> 1.851 | 2.905 -> 2.896 | 4.113 -> 4.086 |

What changed:
- **Vectors in f32** (gains, offsets, biases): the runtime widens them once (`widen`), where every wave converted them at each use. Only the
  norms of the exact set and of the `fast` tube stay binary16 (in f32 the tube takes 255 registers, two waves a SIMD, 8.5% of its time).
- **Four weight tiles a load** (`layOut`, `RW4`): the tiles lie in the order of use, four side by side. A SIMD spends about as long on a
  load of 4 bytes as on one of 16. The `v2` in the files' names stands for this order: a DLL or a package from before it does not find
  its 64-lane set in the other and takes the 32-lane one, which reads the weights as the package has them.
- **Short loops in fewer turns** (`MLP_STEPS`, `HEAD_STEPS`): at a rolled loop's back edge the driver copies the running sums. Chosen by
  timing for each layer: past about 48 KB of machine code the instruction cache costs more (50 KB 3 to 6%, 67 KB 17 to 22% of the pass).
- **The `fast` reconstruction** in 1071 instead of 1468 cycles a wave (L 1327 instead of 1702), **the downsample** with twice as many
  pixels a thread (847 instead of 1196 cycles for 64 x 8 pixels, exact 910 instead of 1258).
- **The layers' addresses, norms and limits** (1 to 5% fewer cycles a wave): an address is the lane's own part, worked out once with 24-bit
  factors, plus one that the wave shares. The expansion stores its tokens without FP8's limit of 448: what lies beyond it becomes a NaN, which the
  next norm shows, and only such a wave takes them again with the limit (checked on the card for every f32 number). The block's output is
  limited only where the sum of its squares shows a value beyond 448, which L's weights do reach. The exact softmax limits the score itself, in
  front of both roundings (the same result for all 65,536 scores). GPU ms at AMD's default settings, in the sizes of the table: M `fast`
  1.036 -> 1.028, 1.533 -> 1.521, 2.283 -> 2.266; M exact 1.309 -> 1.300, 2.008 -> 1.980, 2.902 -> 2.871; L `fast` 1.544 -> 1.527, 2.377 -> 2.344,
  3.388 -> 3.354; L exact 1.957 -> 1.919, 3.075 -> 3.015, 4.322 -> 4.245.
- **The exposure** as K's (`windows-k-tuning.md`): 4 us less, 0.1 to 0.2% of the frame at 1440p.
- **The `fast` input stage** (`gather_m64.hlsli`) in about 15% fewer cycles a wave, L's first layer with it: the place of the nearest and of the
  farthest of 3 x 3 pixels is one number through the eight comparisons, and the features are mirrored, replaced and limited pixel by pixel only
  where one test of the wave finds a block at the picture's edge, a position outside of the previous picture or a value beyond FP8's range. GPU ms
  as above: M `fast` 1.018 -> 1.010, 1.503 -> 1.495, 2.252 -> 2.242; L `fast` 1.508 -> 1.507, 2.335 -> 2.328, 3.328 -> 3.318.
- **The `fast` expansion** in a quarter fewer cycles: addresses, limits and the picture's edge as in the layers, and a pixel's words in shared memory
  at a multiple of its lane. Its tanh (`tanhCut`) has no comparisons: one formula with two limits gives the same bits for every FP8 value and for
  half of it, which are all that reach it. M `fast` 1.015 -> 1.011, 1.504 -> 1.498, 2.258 -> 2.255.
- **The exact input stage** in a fifth fewer cycles, in the same way (1100 instead of 1381 for M; L's first layer has it too). NVIDIA's dither adds
  the noise to a value's binary16 form and cuts that to FP8's three bits: one sum in f32 gives the same bits for every value and every noise,
  where the conversions there and back took six instructions' time a pair. M exact 1.281 -> 1.266, 1.972 -> 1.952, 2.853 -> 2.840; L exact 1.909
  -> 1.905, 3.005 -> 2.999, 4.223 -> 4.211.
- **The exact expansion** in a fifth fewer cycles (751 instead of 923) in the same way; its tanh is `tanhCut` too. Little of that is left in
  the frame, for the stage waits for memory: it stores 24 bytes a pixel in a buffer that the card does not compress. M exact 1.2586 -> 1.2575,
  1.9405 -> 1.9389, 2.8164 -> 2.8122.
- **Behind L's last layer** (`dec0_l`): only the 16 channels that the reconstruction's inputs are made of are converted and stored, and the picture's edge
  is one question a wave. 2% fewer cycles of the layer. L `fast` 1.503 -> 1.497, 2.316 -> 2.313, 3.324 -> 3.316; L exact 1.905 -> 1.898, 2.993 ->
  2.991, 4.208 -> 4.199.
- **A shorter rounding in the exact sets** (`r16`, `w64.hlsli`): a number written into an instruction makes it four bytes longer, and every rounding to
  binary16 had two of them. 8191 from a register takes a twelfth off the layers' code. A wave of the longest ones runs about 32 KB, which is what the
  instruction cache holds. M exact 1.2631 -> 1.2626, 1.9487 -> 1.9465, 2.8211 -> 2.8190; L exact 1.898 -> 1.896, 2.990 -> 2.983, 4.202 -> 4.197.
- **M's input stage inside its first layer** (`FRONT` in `layer_m64.hlsl` and `layer_x64.hlsl`), as L has it. By itself the stage mostly waited for the
  memory: it reads seven images and wrote 64 bytes a token that the next pass read again. Now the waves that compute fill its waits, and the buffer
  between the two is gone (26 MB at 1706x960). A wave takes its four windows one after the other through one loop, and asks for all of a window's
  texels before it computes with any. All four side by side took longer in the exact set (+1.0% of the frame): a wave then runs 49 instead of 30 KB of
  code. `D4R_ENGINE_M_CHAIN=0`, an external network and a package from before keep the stage by itself.

  A benchmark's frames follow each other, so the card's 64 MB cache still holds the pictures that the stage reads; in a game the game's own passes
  have replaced them. So both ways were timed: as above, and with 192 MB copied in front of each frame:

  | | 1280x720 -> 1440p | 1706x960 -> 1440p | 1920x1080 -> 4K |
  |---|---:|---:|---:|
  | M `fast` | 1.013 -> 1.003 | 1.493 -> 1.473 | 2.246 -> 2.206 |
  | after the copy | 1.004 -> 0.948 | 1.472 -> 1.389 | 2.211 -> 2.092 |
  | M exact | 1.280 -> 1.277 | 1.962 -> 1.952 | 2.849 -> 2.820 |
  | after the copy | 1.244 -> 1.206 | 1.911 -> 1.851 | 2.779 -> 2.690 |

- **The `fast` reconstruction in 48 registers** (`post_m64.hlsl`; M had 60, L 64 to 66), so that 16 waves share a SIMD instead of 12 (L 10). A wave waits
  for the previous result of one pixel after the other, and only another wave's work can fill that. The arithmetic stayed the same (1078 cycles a wave, L
  1416). The sixteen sums over the texels are words of two binary16 halves, through AGS's packed operations, which the driver leaves packed; of all places
  only the even row's centre is kept, and the others are worked out of it again; both rows' motion and their choice of candidates come before the first
  history; and the colour that stands in for a history from outside the picture is read behind the history, by the few waves that need it. One trap:
  where a binary16 sum is only widened for an f32 sum or comparison, the driver takes its last multiply-add without the rounding. The packed sums keep
  it, so `wide` adds the last texel's share once more in f32, and the bits stay as they were.

  | | 1280x720 -> 1440p | 1706x960 -> 1440p | 1920x1080 -> 4K |
  |---|---:|---:|---:|
  | M `fast` | 0.982 -> 0.962 | 1.453 -> 1.437 | 2.263 -> 2.217 |
  | after the copy | 0.993 -> 0.980 | 1.418 -> 1.414 | 2.099 -> 2.070 |
  | L `fast` | 1.500 -> 1.462 | 2.343 -> 2.324 | 3.380 -> 3.289 |
  | after the copy | 1.428 -> 1.406 | 2.215 -> 2.183 | 3.247 -> 3.171 |

- **M's `fast` expansion inside its last layer** (`BACK` in `layer_m64.hlsl`), **with a table in place of its exponentials** (`expand_m64.hlsli`,
  `head_table_m64.hlsl`). By itself the stage read again what the last layer had just stored, 26 MB each way at 1706x960. Now the tokens stay in
  the wave's registers, and that buffer is gone. And 14 of a render pixel's 17 values each follow from a single FP8 code (a sigmoid, a tanh or the
  reciprocal root of an exponential), so there are only 256 results of each kind. The card itself works them out once, when the model is loaded, because
  the last places of its exponential are its own, and a wave looks them up: 11,456 instead of 12,200 cycles for the layer and its four expansion waves.
  The motion that the expansion needs is what the first layer wrote for the very tokens that this one reads, so the layers' flags cover it.
  `D4R_ENGINE_M_CHAIN=0`, an external network and a package from before keep the stage by itself, and so does the exact set: there it takes turns with
  the reconstruction. One trap: a formula that moves into another shader can change its bits. The driver orders the factors of `value * (a * b)` by where
  they come from, and in the table's shader 34 of the 256 arguments of the covariance's exponential came out one place apart (none of its results in the
  image). That product is closed there.

  | | 1280x720 -> 1440p | 1706x960 -> 1440p | 1920x1080 -> 4K |
  |---|---:|---:|---:|
  | M `fast` | 0.963 -> 0.953 | 1.442 -> 1.422 | 2.238 -> 2.188 |
  | after the copy | 0.969 -> 0.954 | 1.416 -> 1.381 | 2.075 -> 2.026 |

- **Blocks that nobody reads** (`blocksOf` in `runtime_m_d3d12.cpp`). The grid of tokens is padded to a multiple of 32 render pixels, and every layer
  ran over all of it. Nothing reads the last two layers' blocks that lie wholly in the padding, so they are not launched any more, as in the Vulkan path
  (`../vkhip/vkhip_net.cpp` `trimmedGroupsM`); each block of the layers before them has a token that one of the picture's blocks reads. A block
  must not wait for one that never runs: `tests/test_m_exact_set.py` tries that, with the runtime's own text, for every kind of size. L's first
  layer also left out the column that it ran in vain in every second frame. What it saves depends on the size: 0.3 to 0.4% of M's frame and 0.1 to
  0.5% of L's at 1280x720, 1485x835 and 1706x960, nothing at 1920x1080, whose last row of blocks is needed.
- **A loop of one turn** is straight code now (`HEADS`, `CHUNKS`). The two heads of the layers with 64 and 32 channels, and the MLP of L's own ones, went
  through in a single turn already, but the driver did not know it: it copied the running sums at the loop's entry and asked for the weights of a turn
  that never came. L's first layer has 50 copies between registers instead of 117. GPU ms in the sizes of the table: L `fast` 1.469 -> 1.464, 2.289 ->
  2.282, 3.253 -> 3.243; L exact 1.899 -> 1.895, 2.993 -> 2.986, 4.227 -> 4.225; M `fast` 0 to 0.1% less.
- **L's last layer** computes behind its MLP only what its head reads. That is never more than the first two of four channels, so the rows that
  count fit one tile of sixteen where the 32 channels take two (`layOut`, `head`), and half of the MLP's output products are left out. L `fast`
  1.466 -> 1.453, 2.290 -> 2.266, 3.248 -> 3.219; L exact 1.895 -> 1.878, 2.988 -> 2.955, 4.225 -> 4.188.
- **Cheaper blocks at the picture's edge** (`pinned` in `w64.hlsli`; what it is for: [windows-k-tuning.md](windows-k-tuning.md)): one lane's value
  instead of a reduction over the wave. Three of the exact layers keep the reduction (`PINNED_BY_ALL` in `layer_x64.hlsl`: `enc2`, `dec2`, `dec1`):
  without it the driver gives them a fifth fewer registers and copies more between them, in the larger two 740 to 770 times instead of 416 to 482,
  and the exact sets take 0.1 to 0.3% longer. GPU ms, and after a copy of 192 MB:

  | | 1280x720 -> 1440p | 1706x960 -> 1440p | 1920x1080 -> 4K |
  |---|---:|---:|---:|
  | M, `fast` | 0.949 -> 0.945 | 1.416 -> 1.410 | 2.096 -> 2.092 |
  | after the copy | 0.942 -> 0.938 | 1.352 -> 1.346 | 1.993 -> 1.988 |
  | L, `fast` | 1.447 -> 1.443 | 2.261 -> 2.254 | 3.188 -> 3.183 |
  | after the copy | 1.368 -> 1.364 | 2.137 -> 2.131 | 3.067 -> 3.063 |
  | M, exact | 1.257 -> 1.255 | 1.936 -> 1.935 | 2.808 -> 2.807 |
  | after the copy | 1.198 -> 1.194 | 1.840 -> 1.840 | 2.688 -> 2.684 |
  | L, exact | 1.872 -> 1.870 | 2.949 -> 2.946 | 4.148 -> 4.148 |
  | after the copy | 1.773 -> 1.771 | 2.814 -> 2.813 | 4.026 -> 4.025 |

What an instruction costs a 64-lane wave on RDNA 4 (measured with micro-tests, in cycles of the vector unit): 1 for f32 sums, products,
fused ones, minimum and maximum, for single binary16 ones and for a 32-bit move; 2 for integer sums, shifts, logic, comparisons,
conversions between binary16 and f32, `floor`, packed 16-bit pairs and 24-bit products; 8 for a 32-bit product (an address `y * width + x`,
a `/` or `%` by a constant), for `rcp`, `exp2`, `log2` and `rsqrt` (on a unit of their own) and for a product of FP8 matrices, 16 of binary16
ones; **61 for anything in f64**, which is what a bare `(c ? 2.0 : 1.0) * x` compiles to: write `2.0f`. Two casts to 16 bits in the same
expression as their product and its sum (`uint(uint16_t(a)) * uint(uint16_t(b)) + c`) make one instruction of 2.

A wave of 32 lanes pays as much for a matrix product as one of 64 (FP8 8 cycles, binary16 16), so smaller waves save nothing.

Tried without gain in the layers (% of the frame): the attention's scores before its values (M `fast` +1.7), the expansion's second pass as a loop
instead of a copy of the code (M +0.1, L `fast` +0.4); the last layer (and M's expansion) by turns with the reconstruction (M +3 to +6, L +1 to +3: a
group that finds no room holds up all behind it); in M's first layer two windows a turn (+0.3 to +0.4), or the next window's depths asked for early (0).
In cycles of the layer: eleven other orders of the running sums in M's middle blocks (-0.05 to +0.7%: 569 to 801 copies between registers instead of
587), and the block's output limited as FP8 codes instead of f32 values in the layers that store it (`dec2` +26, the tube +53; the merged last layer
does it). There is nothing to skip in the weights: no 16 x 16 tile of M or L is all zero, and no hidden channel of theirs is dead.

Tried without gain in the reconstruction (% of the frame): the exact sets' in 48 registers too (M +0.5, L -0.1 to +0.7, a draw after the copy); 10, 8
or 6 of its groups in a compute unit (+0.1 to +7.6); turns of 3 or 6 rows of blocks with the downsample two to four behind, in place of 6 and one (+0.1 to
-0.7, mostly within 0.3, for 3 to 6 us more of the CPU's time); the packed picture in a ring of 256 to 1024 rows (0); a wave that does not go first
until it has asked for its texels (0 to +0.4).

Tried without gain (% of the pass): the layers' loops in still fewer turns (exact `enc2` and `dec2` with four chunks a turn +17 to +22, one or four
MLP chunks a turn in the `fast` tube +1.5); L's own stages with the single tile group asked for later (+0.09 of the frame) or without holding the
norms (+0.06); in the reconstruction the exponent's factors as f32, one branch for both rows' motion (10 waves a SIMD instead of 12); in the
downsample shared memory in halves (14 cycles less, no time). What limits the reconstruction is its vector work: without any history reads,
history stores and packed store it would still take 92% of its time (1706x960), as a mere copy 35%.

What is left to try: [windows-ideas.md](windows-ideas.md).

## First version (2026-10-23)

2026-10-23, RX 9070 XT, AMD D3D12 driver 32.0.32015. Replay runner `d4r-m-d3d12` on the Linux handoff's
`m-1440p` / `m-4k` cases (`build/linux-all-presets-handoff-20261022/cases`), 160 timed frames, stage timestamps
(`D4R_ENGINE_M_LAYER_STAMPS=1`). Quality: final RGB PSNR, fixed peak 1, against NGX's output through ZLUDA on a
12-frame 640x360 -> 1280x720 harness capture (the relaxed arithmetic on both Linux and D3D12 differs from NVIDIA's
by FP8 rounding flips; the target is the same loss as Linux, not equality with Vulkan).

| 854x480 -> 2560x1440, us | session start | now | Linux Vulkan (handoff, 250 W cap) |
|---|---:|---:|---:|
| total (GPU median) | 1118.8 | 984.7 | 982.5 |
| input | 78.6 | 67.0 | 88.5 |
| network | 515.3 | 491.5 | 444.5 |
| expansion | 46.3 | 38.0 | 34.3 |
| reconstruction | 364.4 | 302.8 | 265.4 |
| downsample | 107.6 | 77.2 | 148.7 |

4K (1280x720 -> 3840x2160): 2356 -> 2115 us (Linux 1748). PSNR against ZLUDA, last three frames: 34.26 dB at
the start, 34.29 dB now (per frame within 0.1 dB). The Vulkan SPIR-V of the package is byte-identical.

LDR (`compile_m.py --ldr`, NGX's `*_ldr_*` kernels; the runtimes skip the exposure passes for an `ldr` model):
the same harness scene captured with create flags 0x4a instead of 0x4b, the package built from that capture.
Last three frames against ZLUDA: 36.39 dB relaxed, 38.60 dB `M_EXACT=1` (HDR: 34.29 / 37.94). 1440p: 943.6 us
(no exposure, reconstruction 267 us without the range compression).

What changed (the shaders carry the details and measurements):
- Parameter blocks of enc0/dec0/post/down are read-only raw views (`ByteAddressBuffer`, scalar loads); from a UAV
  every lane loaded its own copy into vector registers. Runtime and runner bind them as `R` / `raw()`.
- post_m: tile as packed words (the driver read a shared `f16vec4` with 16-bit loads), accumulators as packed
  words, the row's sums selected rather than indexed (88 instead of 120 VGPRs in wave64).
- post and down convert to binary16 natively (`D4R_NATIVE_HALF`); enc0/dec0 keep the emulated rounding (each lost
  0.1 dB for 2-4 us).
- layer_m.hlsl `M_ACC32`: f32 accumulators across the 32-deep steps (what RADV effectively compiles from the relaxed
  GLSL), on for the 64-channel layers and the decoders only; enc2 and the tube are slower with it.
- dec0 and enc0: FP8 rounding on the hardware conversion (`fp8Of`), eight values a call, instead of per-value
  software rounding; byte-identical output.

Tried and dropped: wave32 post (slower, 390 us), two windows per wave in the layers (slower everywhere), PF/PFN
other than 4/8, split f32 accumulator chains, one window per workgroup for the tube (no gain).

Tube timing: at 1280x720 render (M at 4K, L at 1440p) the last three tube blocks take ~67 us against ~48 for the
first three once the GPU is warm, and ~50 for all six on the first run after a minute idle, with byte-identical
DXIL; not the weights (swapped in from blocks 2-4: unchanged). Clock/power management in long frames, not code;
Linux (250 W cap) 41 each. Compare timings at a matched thermal state. The Vulkan M runner (`d4r-m`) crashes on
the Windows driver even with the Linux package, so no same-machine Vulkan comparison exists. `M_EXACT=1` D3D12 is
37.9 dB from ZLUDA on the capture, not byte-identical (not investigated here).

## Preset L, first version (2026-10-23)

The same backend runs L's packages (`compile_m.py` on an L capture builds the DXIL too; offsets.bin `D4RL0002`):
- input stage in two dispatches: `enc0_lf` (enc0_m.comp `L_FEATURES`: the 32 FP8 feature slots of every 8x8 block
  of L's grid to a buffer, the motion surfaces as M's) and `enc0_l` (layer_m.hlsl KIND 3: embedding straight into
  the block's registers, the C 32 block, the pixel-resolution skip, the patch merge to the network's tokens);
- `dec0_l` (KIND 4: patch expand + skip, the block, the per-pixel head) and `post_l` / `_q` / `_c` (post_m.comp
  `PRESET_L`, tiles 11 / 16 / 12); network, exposure and downsample as M's.
- runtime_m_d3d12.cpp (`MModel::isPresetL`), the runner and the shim (preset 12 from `engine\l` / `engine\l-ldr`
  or `D4R_ENGINE_L_MODEL_DIR` / `_LDR_DIR`; render-resolution motion only). Native D3D12 initialisation now also
  succeeds with only M or L packages.

Quality, the harness scene at 640x360 -> 1920x1080 captured through NVIDIA's L kernels on ZLUDA, last three frames:
relaxed 37.34 dB, `M_EXACT=1` 48.64 dB (its first compared frames 101 / 100 dB: the stages reproduce NVIDIA's).
f32 accumulation off changes nothing (37.2 dB). The shim's path through the harness replay (`D4R_HARNESS_REPLAY_DIR`
with the capture's inputs) is byte-identical to the runner on all 12 frames, M likewise.

| L, us | 1280x720 -> 2560x1440 | Linux | 1920x1080 -> 3840x2160 | Linux |
|---|---:|---:|---:|---:|
| total | 2329 | 1961 | 5085 | 4677 |
| input | 479 | 401 | 1084 | 963 |
| network | 1016 | 837 | 1990 | 1830 |
| expansion | 355 | 336 | 826 | 838 |
| reconstruction | 378 | 302 | 892 | 752 |
