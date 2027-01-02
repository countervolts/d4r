# Native Windows preset K backend

## NVIDIA's own arithmetic for a 64-lane wave (RDNA 4, 2026-12-26)

On RDNA 4 with AMD's driver, `Speed = exact` (the default) gives NVIDIA's picture to the last bit. The stages are
`input_k64.hlsl`, `layer_k_x64.hlsl` (with `layer_k_x64_tail.hlsl` for the five in the middle), `output_k64.hlsl` and
`exposure_k_exact.hlsl`, built by `compile_k.py --exact` as `input_k*.dxil`, `*_x64*.dxil`, `output_k*.dxil` and
`exposure_k2.dxil`. `Speed = fast` (`D4R_ENGINE_K_FAST=1`) has the same stages around the binary16 network from before. RDNA 3,
vkd3d-proton, an external (HIP) network and packages without `input_k_r*.dxil` keep their shaders and the numbers these were
checked with (`Model::strict()`).

RX 9070 XT at AMD's default clocks, driver 32.0.32031, Performance mode, GPU milliseconds of `EvaluateFeature` in a game's
command list, behind other work (`d3d12_dlss_harness.exe` with `D4R_HARNESS_GPU_TIMING`, `D4R_HARNESS_THRASH_MB=1024` and
`D4R_HARNESS_THRASH_REPEAT=16`; without so much of it the card stays in a state 1.5 times slower). NVIDIA's are from its DLSS
programming guide:

| | 1080p | 1440p | 4K |
|---|---:|---:|---:|
| before | 0.65 | 0.98 | 1.92 |
| **exact** | **0.59** | **0.92** | **1.92** |
| `Speed = fast` | 0.49 | 0.78 | 1.61 |
| RTX 5070 | 0.64 | 1.02 | 2.11 |
| RTX 5080 | 0.46 | 0.68 | 1.31 |

**Picture.** 140 random sequences that nothing had been checked with before (outputs of 139x149 to 2560x1920, half of them odd, ratios
of 1 to 3, HDR and LDR, all three sources of the exposure, render- and display-resolution motion, jittered vectors, rectangles,
resets, changing render sizes, NaN and infinities): 139 are NVIDIA's (its kernels through ZLUDA) pixel for pixel, and the last one
has minus infinity in an inverted depth buffer, which no depth buffer holds. On 40 others the network from before was 54 dB from NVIDIA's (35 at worst)
and refused 19; `Speed = fast` is 66 dB from it and refuses none.

**What NGX's numbers are**
- The ratios are products with a rounded reciprocal: render * (1 / output), the input stage's history scale
  (1 / output) * (output / padded), and with display-resolution vectors output * (1 / output), which is 0.99999994 at 933. The
  motion's scale is `MV.Scale` over them.
- Jittered vectors: the change of the jitter is cut to binary16, divided by `MV.Scale` and cut again.
- The exposure is measured on every second evaluation, whether one resets the history or not, on a grid that depends on the quality
  mode (`../exposure_grid.h`), and the order of its additions decides the last bit (`exposure_sum.hlsli`). A frame with neither
  `AutoExposure` nor a texture has an exposure of 1.
- The windows' eight-frame cycle starts again with a reset.
- The histories have whole blocks of 16 pixels, and are read up to their edge.
- Not copied: NVIDIA's kernels add the corner of the motion vectors' rectangle twice, which reads the wrong vectors.

**What the arithmetic takes** (the driver's side is in `windows-m-tuning.md`)
- A sum of sixteen products depends on its order. The channels and tokens of a tile lie in the order in which NVIDIA's code adds them,
  in the weights and in the buffers between the layers.
- The reconstruction filters in binary16 as NVIDIA's does. Its conversions go through AGS, which rounds; D3D12's own truncate.
- `clamp`, `min` and `max` drop a NaN, `floor` and a comparison do not: the order of the two decides what a broken texel does.

**Where the time went**
- Weights in the order of their use, in one buffer, asked for a few tiles ahead (`layer_k_stream.hlsl` has the idea).
- The layers wait for the blocks they read instead of for each other (`flow.hlsli`). The five in the middle, in the `fast` set the three deepest,
  have too few windows to fill the GPU: they are two or three dispatches of several groups a window, which wait for each other in the same way.
- The input stage reads the texels under a group once, into rows only as long as the frame's ratio needs: 52 us with 20 texels a
  row, 75 with 36 (1280x720 -> 2560x1440).
- The reconstruction adds every tap of a row it runs. Asking the wave whether any of a tap's four weights is above zero cost more
  than the taps it left out: 0.7 to 1.0 % of the frame, exact and fast (Cyberpunk 2077, 1706x960 -> 2560x1440), same picture.

Tried without gain: FP8 weights, a rounding in one instruction, shorter activation functions, 64-lane groups for the
reconstruction, packed bilinear colour.

## Settled pixels and `[DLSS] RoundHistory` (2026-12-30)

NVIDIA's reconstruction has filter tables of their own for a settled pixel, one whose weight in the history is below `alphaThr`. The
smallest weight, `minAlpha`, is 0.02, and `alphaThr` is 0.02 in binary16: a pixel only settles because the store cuts its weight
to the step below. After about 50 frames at rest, these tables draw thin lines and fine patterns as rows of dots, on an RTX 4060 Ti as
well. `[DLSS] RoundHistory = true` (`D4R_ENGINE_ROUND_HISTORY=1`, off by default) leaves them out, as a rounded weight would
(`FrameFlagRoundHistory`, `output_k64.hlsl`). The store itself stays NVIDIA's: rounding K's colours changes nothing that can be
measured, and a rounded weight comes a frame late to the switch at 0.25 after a reset.

The harness's scene against the true picture (mean of the last 17 of 300 frames, `Speed = fast`; `exact` gains the same):

| dB, off -> on | whole picture | thin horizontal lines |
|---|---:|---:|
| 1706x960 -> 2560x1440, still | 28.69 -> 31.86 | 27.19 -> 34.11 |
| panning by 1,0 | 29.70 -> 33.36 | 27.30 -> 34.46 |
| panning by 3,2 | 21.35 -> 21.41 | 14.34 -> 14.40 |
| panning by 5,3 | 37.48 -> 45.97 | 27.91 -> 36.52 |
| inverse, panning by 2,1 | 30.60 -> 32.50 | 26.36 -> 28.33 |
| 1280x720 -> 2560x1440, LDR, still | 24.00 -> 24.35 | 30.74 -> 37.86 |
| 1280x720 -> 1920x1080, no automatic exposure, panning by 2,1 | 31.90 -> 33.70 | 28.71 -> 33.04 |
| 1920x1080 -> 1920x1080, still | 25.98 -> 26.44 | 27.95 -> 27.26 |

In Spider-Man 2 (recorded, 1280x720 -> 2560x1440) railings, slats and blinds lose their dots, and with them the picture 2 to 3% of its
edge contrast. It moves away from an RTX 4060 Ti's: 66.4 -> 59.3 dB over 240 frames, 50.6 at the end, where the camera stands
still. Nothing changes where the picture moves, and GPU time stays (RX 9070 XT, `fast`, 1706x960 -> 2560x1440: 0.812 ->
0.813 ms). Off, the output is byte-identical to the build before.

## RTX arithmetic matching (2026-12-31)

What still came from a fit or from this card, measured against an RTX 5070 Ti's pictures (both sets unless it says `fast`):
- **Query and key matrices** (`fast`): the middle layers had them in 16 of their 32 columns, a fit that gives nearly the same scores
  (`compile_k.py qk16`). They are the full matrices now; `K_QK16=1` builds the others.
- **GELU's polynomial** (`fast`): 0.41216215 and 0.081081077 instead of the earlier fit 0.41216981 and 0.08108133.
- **Exponentials** in binary16 (the attention's, the reconstruction's weights) cut the rest off on an RTX card, they do not round.
- **Filtered reads** cut the coordinate down to 21 binary places first (`rtx_texture.hlsli place21`), and give binary16 of a 16-bit float image:
  the history's and the features' are `Texture2D<float16_t4>` (0.4% of the time).
- **Outputs of 8 or 10 bits** get the code that an RTX card's write makes of a value: cut to 12 or 14 binary places, the nearest code of
  that, of a tie the lower one (`outputCode`). This card's own write takes the nearest: one code more in 2.5% of the values. The rule is
  measured on the card's 8-bit and 10-bit images inside M, L and F; there is no picture of a card with such an output.

RX 9070 XT against the RTX 5070 Ti, Cyberpunk 2077, 1706x960 -> 2560x1440, 4 sequences of 48 frames, tone-mapped PSNR of the first frame and
the mean from the ninth on:

| | before | now | GPU ms |
|---|---:|---:|---:|
| `Speed = fast` | 64.53, 71.78 | 64.64, 72.17 | 0.821 -> 0.836 |
| exact | 67.08, 72.40 | 67.20, 72.98 | 0.995 -> 1.006 |

Additional modes (`fast`, 8 to 10 frames): LDR 83, DLAA 74, 1280x720 72, 853x480 70, output-resolution motion and jittered vectors 73, the
game's own exposure and a part of the render size 72 dB, a render size that changes every frame 66, a cut to another scene without a
reset 66 in its first frame and 70 three frames later.
Tried without gain: the two factors of the `fast` network (1 / sqrt of a token's squares, 1 / the softmax's sum) rounded to the nearest
binary16 (-0.06 dB).

## The same pictures in less time (2026-12-31)

Every picture is byte for byte the one of the build before (39 cases in both sets: four recorded Cyberpunk 2077 sequences, ratios from 1 to 3,
odd sizes, 4K, LDR, outputs of 8, 10 and 11 bits, output-resolution motion, resets, changing render sizes, broken texels, `RoundHistory`). So are more than a
thousand random sequences: broken values, other formats, exposures, jitters and motion at their limits.

**All steps together** (2027-01-02) against the build from before the first one (2026-12-31): GPU ms of a frame, RX 9070 XT at AMD's default settings, driver
32.0.32031, recorded Cyberpunk 2077 frames in compressed textures, each build in a process of its own, by turns. Behind a copy of 192 MB the caches are empty,
as other passes of a game leave them.

| | `fast` | behind the copy | exact | behind the copy |
|---|---:|---:|---:|---:|
| 960x540 -> 1920x1080 | 0.490 -> 0.401 (-18.1%) | 0.498 -> 0.415 (-16.7%) | 0.596 -> 0.525 (-11.9%) | 0.600 -> 0.522 (-12.8%) |
| 1280x720 -> 2560x1440 | 0.812 -> 0.655 (-19.4%) | 0.809 -> 0.650 (-19.6%) | 0.975 -> 0.867 (-11.1%) | 0.961 -> 0.834 (-13.1%) |
| 1706x960 -> 2560x1440 | 0.840 -> 0.665 (-20.8%) | 0.843 -> 0.675 (-19.9%) | 1.003 -> 0.878 (-12.4%) | 0.999 -> 0.849 (-14.9%) |
| 1920x1080 -> 3840x2160 | 1.691 -> 1.366 (-19.2%) | 1.687 -> 1.324 (-21.4%) | 2.057 -> 1.831 (-11.0%) | 2.010 -> 1.730 (-13.9%) |

With warm caches, `fast` and exact: 2560x1440 -> 2560x1440 0.930 -> 0.732 and 1.091 -> 0.929, 2293x960 -> 3440x1440 1.104 -> 0.878 and 1.324 -> 1.161. The
build before against its own copy differs by 0.05% at most.

The first steps one by one, GPU ms, undervolted (compare within a pair only), both builds by turns in one process:

| | 1280x720 -> 1440p | 1706x960 -> 1440p | 1920x1080 -> 4K |
|---|---:|---:|---:|
| two taps a row, `fast` | 0.773 -> 0.759 | 0.810 -> 0.797 | 1.610 -> 1.574 |
| exact | 0.924 -> 0.909 | 0.960 -> 0.947 | 1.943 -> 1.908 |
| motion chosen once, `fast` | 0.758 -> 0.754 | 0.797 -> 0.788 | 1.582 -> 1.567 |
| exact | 0.909 -> 0.905 | 0.948 -> 0.939 | 1.912 -> 1.897 |
| cheaper instructions, `fast` | 0.753 -> 0.751 | 0.788 -> 0.785 | 1.561 -> 1.557 |
| exact | 0.905 -> 0.903 | 0.939 -> 0.937 | 1.896 -> 1.889 |

- **Two taps a row:** the filter of the current picture has rows of three. Where in a whole wave no kernel gives a row's farthest tap a weight
  above zero (binary16, cut), a path of its own takes only the two on either side of the row's peak. Since then the runtime works out beforehand for
  which kernels that holds (`kPreparedTables`, see below).
- **A pixel's motion chosen once:** both stages looked for the nearest diagonal depth neighbour of every pixel. The input stage now leaves its choice for
  the output stage, which reads no depth any more: a bit for every 2 x 2 pixels, and 2 bytes where one of them takes a neighbour's motion
  (`nearest_k.hlsli`). Where the two stages' roundings could lead to another texel, the input stage chooses again from the output stage's. This rare
  path stands at the shader's end: in the middle its mere code (2 KB) cost 3 to 6 us, although it hardly ever runs. The package's marker is D4RCBV12: an
  older DLL refuses such a package, this one still runs the older ones. More gain at small ratios (2560x1440 -> 2560x1440 0.922 -> 0.904, -> 4K 1.683 -> 1.662).
- **The output stage moves much memory:** 182 MB a frame at 1706x960 -> 2560x1440 before the card's own compression, 262 us at the bus's theoretical 696
  GB/s, 272 measured.

The steps since then, GPU ms in the sizes of the table, at AMD's default settings and with the game's images compressed as a game's are:
- **The `fast` set's outer layers** in 5 to 10% fewer cycles a wave. An address is the lane's own part, one product of 24-bit factors, plus one that the
  wave shares; a window inside the picture takes a path without the tests for its edge; sums and products of binary16 pairs go through AGS (the
  driver takes half of the language's own apart); the middle layers' loops take two heads and four branches of the MLP a turn.
  0.772 -> 0.760, 0.796 -> 0.783, 1.617 -> 1.592.
- **The `fast` set's deep layers** (`layer_k_deep.hlsl`) in two or three dispatches instead of five or six: the attention with a group for each head, its
  projection with the residual stream and the MLP with a group for every 16 tokens, whose waves share the channels out, and the expansion or the
  merge. A wave finds its weights in the order of use and asks for them some tiles ahead. Without barriers: a group sets a flag, and those that read
  its result wait for it; a window's groups are dispatched one after the other, so the next dispatch soon has work.
  0.764 -> 0.730, 0.789 -> 0.755, 1.585 -> 1.534 (the barriers alone are 1% of the frame, the groups' order 0.1 to 0.3%).
- **The exact set's five middle layers** the same way: `enc3` and `dec3` in several dispatches too, the patch expansion in one of its own, and 4 to 10 waves
  instead of two for the projection and the MLP of 16 tokens. 0.940 -> 0.921, 0.964 -> 0.946, 1.972 -> 1.957.
- **The exposure** (`exposure_sum.hlsli`, M's and L's too) asks for a lane's sixteen texels at once: each stood in a branch of its own and waited for the one
  before. And 8 KB of shared memory that only the last workgroup used kept half of the others waiting; that one now reads the sums into
  registers. The stage takes 12 instead of 16 us, 17 instead of 22 and 24 instead of 29: 0.1 to 0.3% of the frame.
- **The output stage** waits for memory longer than it computes. What no earlier read decides (the group's texels, the network's outputs, a pixel's own motion)
  is asked for first, the histories before the tile's barrier, and the work that needs none of them is done meanwhile. A texel that plays another part on
  each side of a branch is copied where the sides join, and the wave waits for it there: the parts are told apart behind the wait. The ways that few waves
  take (the picture's edge, a very bright history) read and compute their inputs again, instead of every wave keeping them: 57 registers instead of 84. And a
  wave whose pixels all begin at a texel's first stored value, or all at its second one, moves no columns. 1214 cycles a wave instead of 1436.
  The registers would allow six groups a compute unit, where there were four, but six wait for the memory and for each other: 2 KB of shared memory
  that nobody uses keep them at five (the stage at 1440p and 4K with a cold cache: 241 and 520 us with six, 236 and 510 with five, 239 and 536 with four,
  264 and 599 with three).
  The stage takes 248 instead of 285 us, 252 instead of 294 and 556 instead of 637. `fast` 0.730 -> 0.696, 0.753 -> 0.716, 1.546 -> 1.469;
  exact 0.922 -> 0.892, 0.946 -> 0.912, 1.957 -> 1.891.
- **The input stage inside the first layer** (`front_k64.hlsli`, for both sets). By itself that stage waits for the memory most of its time, and writes tokens
  that the next pass reads again. Now a wave of the first layer makes its window's tokens itself, four strips of 32 x 8 pixels one after the other; while it
  computes one, the texels of the next are on their way to shared memory (4.6 KB a group in the `fast` set, 6 in the exact one). A strip where no pixel
  lies behind the edge of something nearer, 40 to 50% of them, takes a way without the choice of a neighbour's motion.
  What decides is the **priority among waves**. The driver raises it at a shader's start and lowers it behind the first load from memory that stands outside
  of every loop and has about a hundred vector instructions in one piece behind it; where there is no such load it never raises it. So this part's
  requests all stand inside of a loop, and the layer's weights are asked for behind it: a new wave gets its requests out while others compute. With the
  priority falling in the middle of them the `fast` set's frame takes 0.3 to 1.6% longer, and the merge brings nothing at 1440p.
  The stage by itself stays for an external network, for `D4R_ENGINE_K_CHAIN=0`, and for frames of a render size as large as the output's whose
  vertical jitter is half a pixel: the rounding can then ask for one row of texels more than a strip has room for.

  A benchmark's frames follow each other, so the card's 64 MB cache still holds the pictures that this part reads; in a game the game's own passes
  have replaced them. So both ways, the second with 192 MB copied in front of each frame (GPU ms):

  | | 1280x720 -> 1440p | 1706x960 -> 1440p | 1920x1080 -> 4K | 2560x1440 -> 1440p |
  |---|---:|---:|---:|---:|
  | `fast` | 0.700 -> 0.694 | 0.722 -> 0.710 | 1.483 -> 1.453 | 0.820 -> 0.789 |
  | after the copy | 0.709 -> 0.696 | 0.744 -> 0.736 | 1.477 -> 1.428 | 0.844 -> 0.829 |
  | exact | 0.897 -> 0.887 | 0.918 -> 0.900 | 1.897 -> 1.867 | 1.016 -> 0.965 |
  | after the copy | 0.878 -> 0.846 | 0.917 -> 0.875 | 1.865 -> 1.766 | 1.020 -> 0.975 |
- **The output stage goes first** until it has asked for everything. It never got that priority: a wave's further texels stood in a loop, which hides
  all loads before it from the rule above, and behind the kernels' table, its last load, a `HOLD` cut the arithmetic into pieces that are too short. The
  loop is a branch now, because at most 23 x 23 texels lie under a group's 256 lanes, so that a lane has three at most; and the `HOLD` stands behind
  the first two rows of taps. 1210 cycles, 57 registers. Both ways:

  | | 1280x720 -> 1440p | 1706x960 -> 1440p | 1920x1080 -> 4K | 2560x1440 -> 1440p |
  |---|---:|---:|---:|---:|
  | `fast` | 0.693 -> 0.687 | 0.706 -> 0.702 | 1.440 -> 1.428 | 0.786 -> 0.780 |
  | after the copy | 0.697 -> 0.697 | 0.733 -> 0.732 | 1.429 -> 1.415 | 0.831 -> 0.827 |
  | exact | 0.882 -> 0.877 | 0.897 -> 0.891 | 1.871 -> 1.862 | 0.962 -> 0.956 |
  | after the copy | 0.856 -> 0.854 | 0.893 -> 0.890 | 1.768 -> 1.756 | 0.984 -> 0.980 |
- **The `fast` set's outer layers in one 64-lane wave a window** (`layer_k_w64.hlsl`: `enc1`, `dec1`; `layer_k_back.hlsl`: `dec0`) instead of four of 32
  lanes, as the first layer already is. A matrix product takes as long in both, so a window's products are the same work; but each tile of weights
  is asked for once instead of four times, and nothing has to go from wave to wave. Keys, queries, values and scores stay in registers: a matrix
  that a sum leaves with tokens as its columns is, read as a left operand, the one with tokens as its rows. Shared memory only sorts the tokens for
  the merge and behind the expansion, and in `dec0`, whose expansion hands its tokens on in an order of its own, for the attention alone.
  13808 cycles a window instead of 14336 in `enc1`, 18508 instead of 18912 in `dec1`, 4710 instead of 4840 in `dec0`, and waits for two loads where
  there were 169. Three forms that the driver compiles to another rounding than in the 32-lane layers, each seen as some thousand wrong pixels a
  frame: a binary16 product with a factor that was just cut to binary16 (it takes the uncut one: cut a whole word and hide it behind an unknown 0),
  the reciprocal of a binary16 number (its own 16-bit instruction: cut the f32 one as a word), and two squares added one after the other (one
  instruction for both: turn the second one's sign round twice). DXC's `-O3` takes up to half a minute for such a layer where `-O2` takes a second,
  and the driver makes the same code of both.

  | | 1280x720 -> 1440p | 1706x960 -> 1440p | 1920x1080 -> 4K | 2560x1440 -> 1440p |
  |---|---:|---:|---:|---:|
  | `fast` | 0.682 -> 0.662 | 0.698 -> 0.679 | 1.416 -> 1.377 | 0.776 -> 0.758 |
  | after the copy | 0.666 -> 0.645 | 0.707 -> 0.687 | 1.378 -> 1.334 | 0.803 -> 0.787 |
- **Cheaper windows at the picture's edge** (`pinned` in `w64.hlsli`, for M, L and F too). Where a window lies partly outside of the picture some lanes
  store nothing, and the driver would move the conversions that only the others need into their branch, where AGS's conversions read lanes that are
  not running. A reduction over the wave in front of the branch kept them out, at some 20 instructions for each word, one waiting for the other. One
  lane's value, read there, does the same in two. It needs fewer registers as well: 143 instead of 161 in the `fast` set's `enc1`, 192 instead of
  215 in the exact `dec1`, which has four waves a SIMD now and not three.

  | | 1280x720 -> 1440p | 1706x960 -> 1440p | 1920x1080 -> 4K |
  |---|---:|---:|---:|
  | `fast` | 0.661 -> 0.658 | 0.677 -> 0.674 | 1.371 -> 1.370 |
  | after the copy | 0.646 -> 0.644 | 0.686 -> 0.685 | 1.332 -> 1.331 |
  | exact | 0.870 -> 0.869 | 0.885 -> 0.883 | 1.828 -> 1.832 |
  | after the copy | 0.830 -> 0.827 | 0.852 -> 0.849 | 1.733 -> 1.734 |
- **No barrier behind the network** (`output_k*_chain.dxil`, `K_CHAIN` in `output_k64.hlsl`). A group of the output stage reads the tokens of one window
  of the last layer, and waits for that window's flag as the layers wait for theirs. Nearly every group finds it set, but asking costs: an atomic in
  front of the group's reads made the frame 0.2 to 0.9% longer than the barrier does, since a wave lives for 12500 cycles, 1210 of them its own, and
  each trip to the memory more in front of its reads lengthens that. So the first look goes over the scalar unit, beside the stage's parameters,
  which costs the wave nothing. AMD's driver does so for a load at a uniform address, but only through an SRV (that the buffer is in the state for
  unordered access is nothing to the hardware, a buffer has no layout). What the scalar unit's cache holds may be older than the flag; then the group
  asks with the atomic. The input stage's table, which the same unit reads, leaves no such way out, and needs none: when a window of the last layer
  has ended, all of the first layer's windows within 62 blocks to either side have, and a line of the cache has eight blocks (`test_k_exact_set.py`
  works that out from the runtime's own text, for every size and shift). GPU ms:

  | | 1280x720 -> 1440p | 1706x960 -> 1440p | 1920x1080 -> 4K | 2560x1440 -> 1440p |
  |---|---:|---:|---:|---:|
  | `fast` | 0.661 -> 0.658 | 0.678 -> 0.674 | 1.378 -> 1.376 | 0.759 -> 0.753 |
  | after the copy | 0.653 -> 0.650 | 0.697 -> 0.688 | 1.337 -> 1.333 | 0.792 -> 0.781 |
  | exact | 0.874 -> 0.871 | 0.888 -> 0.884 | 1.837 -> 1.836 | 0.951 -> 0.946 |
  | after the copy | 0.841 -> 0.832 | 0.860 -> 0.848 | 1.743 -> 1.741 | 0.955 -> 0.941 |
- **The picture in two parts** (`kTwoParts` in `k_frame.cpp`, for the `fast` set at outputs of about 1440p). The middle layers, `enc2` to `dec2`, have few
  windows. With the whole picture at once they run one after the other on a card that is mostly idle, for some 65 us of each frame. Now one side of
  the picture goes through the network ahead of the other: the columns of `dec5`'s windows that come nearest to two fifths of it, with all that they
  depend on. While the middle layers of one part run, the outer layers of the other fill the card. A dispatch gets its first window in two root
  constants (`FLOW_PIECES` in `flow.hlsli`), and the windows wait for one another as before. So an order of the dispatches is right when each comes
  behind all that its windows wait for (`test_k_two_parts.py` tries every size that is divided, and every shift), and which of the right orders is the
  best is only a matter of time. It was searched for on the card itself, by playing frames with changed orders, 1400 a second, at two render sizes, with
  warm caches and behind a copy: 47 dispatches, in which a middle layer starts just before the card would run out of work. Too early, its waiting
  groups hold the registers and the shared memory that the outer layers need: with each part's middle right behind its first layers the frame is 2.6 to
  7.9% longer. Orders of 36 to 44 dispatches made by hand with the same idea reach half to three quarters of the gain. Whether it pays depends on the
  output alone: a smaller one has too few columns to divide and too little work to fill the card twice (1920x1080 +5.7%, 2048x1152 +3.9%, 2240x1260
  +0.5%), a larger one hardly any idle time (3840x1600 +0.2%, 3840x2160 +0.1 to +0.5%), and in 5120x1440 two fifths are too much at once (+1.5%).
  `kTwoPartsPay` has the sizes, and the lanes of the one card on which this was measured. `D4R_ENGINE_K_PARTS=0` launches the whole picture at once.
  GPU ms:

  | `fast` | warm caches | after the copy |
  |---|---:|---:|
  | 1280x720 -> 2560x1440 | 0.663 -> 0.658 | 0.665 -> 0.657 |
  | 1706x960 -> 2560x1440 | 0.676 -> 0.667 | 0.696 -> 0.678 |
  | 2560x1440 -> 2560x1440 | 0.754 -> 0.737 | 0.785 -> 0.767 |
  | 1706x1067 -> 2560x1600 | 0.740 -> 0.732 | 0.762 -> 0.743 |
  | 1706x720 -> 2560x1080 | 0.534 -> 0.531 | 0.554 -> 0.545 |
  | 2293x960 -> 3440x1440 | 0.894 -> 0.890 | 0.912 -> 0.892 |
  | 2560x720 -> 3840x1080 | 0.767 -> 0.756 | 0.787 -> 0.760 |
- **The exact set's windows wait with loads** (`FLOW_LOADS` in `flow.hlsli`, `layer_k_x64.hlsli`). A window that waits for the ones before it looked at
  their flags with an atomic that changes nothing. A load behind a barrier sees a flag sooner, since it is back sooner, but it also asks more often, and
  that takes time from the groups that are waited for. Which of both counts for more was measured for each group of layers: in the exact set's layers,
  whose middle ones leave most of the card waiting, loads save 0.5% of the frame at 1440p and 0.1% at 4K; in the `fast` set, which is divided so that
  the card has work meanwhile, they cost 0.2 to 0.4%, in its output stage 0.2 to 0.3%, in M's and L's layers 0.3 to 1.5%, and in F's nothing changes.
  GPU ms:

  | `exact` | warm caches | after the copy |
  |---|---:|---:|
  | 1280x720 -> 2560x1440 | 0.872 -> 0.868 | 0.831 -> 0.826 |
  | 1706x960 -> 2560x1440 | 0.887 -> 0.883 | 0.856 -> 0.851 |
  | 1920x1080 -> 3840x2160 | 1.847 -> 1.845 | 1.748 -> 1.745 |
  | 2560x1440 -> 2560x1440 | 0.943 -> 0.938 | 0.941 -> 0.938 |
- **A ninth fewer instructions in the output stage.** Most of its waves now need 927 cycles instead of 1047, in 54 registers. The runtime prepares the
  reconstruction tables (`kPreparedTables` in `k_frame.cpp`), and what every pixel worked out of its entry comes with it: how far a row's peak moves from
  the row before, by how many bits the words turn, and, as a sign, whether a row needs its third tap at any of the ratios that the table is for. That bit
  takes two taps from no more than 0.8% of the waves which had them (`test_k_tables.py` tries kernels of every shape at the worst places). A place in the
  tile is worked out in the last places of 2^23, where the sum is an address in bytes without a conversion. Texels are held to the picture only in
  groups at its edge. And the end of the stage stands there twice, for the usual wave and for the others, so that no value is copied where ways join.
  The other ways (a bright history, the picture's edge, a texel beyond binary16) follow NVIDIA's steps one by one. This corrects two of the steps above,
  the two taps a row and the earlier requests. Since those a 32-bit float colour texture with more in it than binary16 holds (in LDR a luma of 65520 or
  more, in HDR one of about 4e37) gave another picture than before. GPU ms:

  | | 1280x720 -> 1440p | 1706x960 -> 1440p | 1920x1080 -> 4K | 2560x1440 -> 1440p |
  |---|---:|---:|---:|---:|
  | `fast` | 0.653 -> 0.642 | 0.666 -> 0.656 | 1.381 -> 1.353 | 0.737 -> 0.728 |
  | after the copy | 0.650 -> 0.644 | 0.681 -> 0.673 | 1.336 -> 1.324 | 0.766 -> 0.762 |
  | exact | 0.870 -> 0.859 | 0.883 -> 0.871 | 1.845 -> 1.819 | 0.937 -> 0.927 |
  | after the copy | 0.827 -> 0.826 | 0.848 -> 0.847 | 1.746 -> 1.727 | 0.937 -> 0.936 |

Tried without gain: reading the histories into the card's large cache beforehand (beside the network +2.7 to +4.0% of the frame, right before the output
stage +0.6 to +7.1%); other layouts of the luma history (one value a texel, four, pairs of a column, differences, high and low bytes apart: 76.6 to 88.0 us for
a copy that takes 80.5 as it is); a branch around the third tap in every row; the taps chosen in binary16; the hand-over with four bits for every
pixel (+3.7 us in the input stage, +11.1 at 4K); skipping the strongest tap's bookkeeping by the wave (99% of the waves need it); more heads or
branches a turn of the middle layers' loops, or all of them (within 0.1% of the frame); `enc3` and `dec3` of the `fast` set in several dispatches too
(-0.2 to +0.4% at 1440p, +0.6 to +1.1% at 4K); `enc2` and `dec2` of the exact one (+1.1 to +1.6%); in the output stage the luma history stored in whole
blocks of 8 x 8 texels, which the card compresses by (+0.1 to +0.3%), a way of its own for waves whose kernels take one texel alone (nothing), another for
waves whose history lies right on its texels (ten recorded clips have no such wave), and the two taps next to a row's own centre instead of its peak (they
would do in 26 to 54% of the waves, those next to the peak in 64 to 98%); the last
layer and the output stage by turns, band by band (0 to +3%); the input stage and the first layer by turns (-0.5 to -1.0% at best, less than the merge);
the output stage's priority given up earlier, behind the first requests or behind the histories' (0 to +0.4%), and six groups a compute unit with it (-0.4 to
+0.7%); the same priority in the `fast` set's middle layers, held to four different places (0 to +0.5%); their queues of weights twice as deep (+0.1 to
+0.4%) or half as deep (0, -0.2% after the copy); the `fast` set's inner layers in 64-lane waves too: `enc2` and `dec2` in one a window (+1.1 to +1.5% at
1440p, -0.3 to -0.7% at 4K) or in two (0 to +0.4%), `enc3` and `dec3` in two (+0.2 to +1.7%), because a compute unit has only one or two of their windows;
the last layer and the output stage in two to four parts with D3D12's split barriers, which this driver treats as whole ones (+0.4 to +1.7%); no barrier
between the exposure and the first layer (0 to -0.3%, with the wrong exposure); the middle layers' shader code fetched ahead by groups that run through
it without work (-0.5 to -0.8% at 1440p, 0 at 4K); a raised priority for the whole life of the middle layers' waves (-0.2 to +0.8%);
the exact set's picture in two parts (+1.0 to +1.5% in the `fast` set's order, +0.1 to +0.2% after a short search for one of its own).

What is left to try: [windows-ideas.md](windows-ideas.md).

## Two faults of the compilers (2027-01-02)

Both change values without a word, and the first one only now and then: a few recorded frames do not show it.

- **AMD's compiler can leave out the wait for a comparison** (driver 32.0.32031). On RDNA 4 a vector instruction that reads a scalar register needs a
  wait behind the one that wrote it, if the register was read before that: `s_wait_alu depctr_va_vcc(0)` for VCC, `depctr_va_sdst(0)` for the others. Of
  two comparisons side by side, one into VCC and one into another register, the driver sometimes waits for the second kind alone. An instruction that
  then names VCC as an operand (the long form, `v_cndmask_b32_e64 v1, 1, -1, vcc_lo`) now and then gets the mask of the comparison before. In a trial
  version of the `fast` set's merged first layer that happened 95 times in 12000 frames (LDR, 1706x960 -> 1440p, six programs at once): two pixels of a
  wave had taken each other's neighbour. Of 25 variants of that shader the nine with such an instruction failed, and no other, those with the short form
  included (`v_cndmask_b32_e32`, which takes VCC by itself: 216000 frames). The long form comes from a choice between two constants. With the value for
  "true" in a vector register it is the short one, so `choose()` and `neighbour()` (`front_k64.hlsli`, `input_k64.hlsl`) take their -1 from there. Short
  forms behind the wrong wait have always been in some of the files. Another driver may order its instructions in another way; to check one, look in its
  listing for an `_e64` instruction that reads `vcc_lo` with nothing but `s_wait_alu depctr_va_sdst(0)` between it and the comparison, and compare many
  thousand frames, in LDR as well.
- **DXC can take a condition out of a wave operation.** `WaveActiveAnyTrue(a && b)`, the same with `||` or `?:`, may become two calls, one on either
  side of a branch on `a`, and each then asks only the lanes on its side. Where the answer changes a value, write `and(a, b)`, `or(a, b)` or `select()`.

## First version (2026-10-22)

2026-10-22, RX 9070 XT. D3D12 is a native alternative to K's Vulkan kernels.
There is one packaged D3D12 implementation; no numerical profile selection is
required. Its kernels use:

- Native half conversion and f16 WMMA accumulators.
- Root constant buffers for layer parameters, immutable offset uploads, and
  prefetched column-major 16x16 B-operand weight tiles.
- Wave32 network dispatches, one token tile per wave on Windows, and wave32 input.
- Wave64 reconstruction that filters every subpixel, as Vulkan does. The
  "bright" flag of each 2x2 pixel quad goes through shared memory: AMD's D3D12
  compiler does not give the dialect's subgroupShuffleXor (WaveReadLaneAt with
  a per-lane index) the quad's lanes, which left HDR highlights on the
  non-bright reconstruction table. The twelve-tap centre Gaussian estimate the
  Windows target used before (`D4R_GAUSSIAN_CENTER`) is no longer built: with
  both fixed, an HDR-highlight harness capture went from 46-47 dB to 51-52 dB
  against the CUDA reference, as Vulkan (RX 9070 XT, 2026-10-23).

The arithmetic differs from Vulkan. Vulkan's
SPIR-V, canonical weights and numerical behavior are unchanged. The isolated
matrix/layer test utilities retain their diagnostic implementations; they are
not selectable packaged D3D12 profiles.

## Measurements

Current measurements use fixed-peak-1, unclipped linear RGB PSNR. The
historical measurements are labeled separately and use reference-peak PSNR.

### Cyberpunk application-profile correction (2026-10-23)

On RX 9070 XT, the identical standalone replay executable renamed
`Cyberpunk2077.exe` reproduces the live game's corruption byte for byte.
The model, captured parameters, reconstruction LUT, full network head,
sampled luma history and blend controls agree; the Gaussian accumulation
differs. A captured 4K scene had 454,956 all-zero RGB pixels in that replay
versus none under the normal executable name. This is executable-specific
driver behavior, not a difference in the network weights or shim bindings.

The first correction defined `D4R_PROFILE_SAFE_HALF`: Gaussian sums remained
in float32 registers and each tap was explicitly rounded to binary16 with
integer mantissa rounding and a subnormal-preserving bias. Leaving the
accumulation fully float32, or relying on native conversion rounding, changes
the filter more. The correction is 85.7 dB from the preceding normal-name
output on this frame (fixed peak 1, unclipped linear RGB), with zero black
pixels. The normal-name and Cyberpunk-name corrected outputs are byte-identical.
All 36 saved buffers of a separate six-frame Cyberpunk sequence also match
across those names and are finite. This verifies profile independence on
these captures; it does not establish byte parity with CUDA or Vulkan.

Vulkan SPIR-V is byte-identical before/after this change. The vkd3d target
keeps its original Gaussian accumulation; the workaround belongs to the
Windows package. No new model weights or runtime ABI are required.

Run the application-profile regression with real captured scenes, including
dark detail; flat synthetic fixtures can miss this:

```powershell
python engine/d3d12/test_profile_k.py path/to/model path/to/case.txt build/profile-check --runner build/native-engine-win/Release/d4r-k-d3d12.exe
```

`compare_k.py` and `../test_frame.py` now report fixed-peak-1, unclipped linear
HDR **RGB** PSNR for final output, matching the Linux handoff. Auxiliary
buffers keep their reference-peak metric. Previous Windows final-output
numbers used the frame's brightest value and included alpha: one captured
frame was 79.8 dB that way versus 39.6 dB with the shared metric. Those values
must not be compared across definitions. Nonfinite auxiliary samples now fail
the D3D12 comparison even when both results have NaNs at the same locations.

Three interleaved trials on the captured 2560x1440 → 3840x2160 case,
16-repeat GPU batches under the Cyberpunk executable name, measured median
3505.5 µs before and 3829.1 µs after (about 0.32 ms / 9.2% extra). Clocks were
not pinned; this measures the fix's cost on one replay, not game FPS.
Raw local results: `build/d3d12/profile-fix-timing.json`.

### Speed recovery with a small numerical change (2026-10-23)

The Windows package now defines `D4R_FILTER_ACCUM_F32`: Gaussian sums stay
in float32 without software half rounding after every tap. The final filtered
luma is rounded to half; geometry, exponents, weights and confidence retain
their half precision. Windows enc0 and dec0 also use one token tile per wave.
Vulkan and vkd3d scheduling and accumulation remain unchanged. The manifest
records `d3d12_gaussian_accumulation: f32-sums-f16-result`.

Five rotated trials, 25-repeat GPU batches, profiling/readback disabled,
under the Cyberpunk executable name on the Linux handoff fixtures:

| Output | Corrected per-tap RNE | Current Windows | Saved Linux Vulkan |
|---|---:|---:|---:|
| 3840x2160 | 3188.2 us | 2875.8 us | 2845.4 us |
| 2560x1440 | 1694.2 us | 1580.1 us | 1513.6 us |

This recovers 9.8% at 4K and 6.7% at 1440p. A three-trial verification after
rebuilding the final source measured 2906.6 and 1594.1 us. Clocks were not
pinned; Linux's saved results used a 250 W cap and Windows power was not
matched. These are replay timings, not measured live-game upscaler times.

Against the saved Linux outputs, current fixed-peak-1 RGB PSNR is
56.31–57.01 dB at 4K and 49.39–49.62 dB at 1440p. Compared with the per-tap
RNE correction this loses at most 0.67 dB and 0.09 dB respectively. The final
network scheduling produces the same output as the screened float32-sum
variant on all eight fixture frames. On six real captured game frames,
PSNR against the CUDA references improves by up to 1.94 dB; the largest loss
is 0.10 dB. All six frames have zero all-black RGB pixels. The dark scene
also has zero black pixels, and all 42 saved buffers across these seven
frames are finite and byte-identical between normal and Cyberpunk names.

Raw local results: `build/d3d12/speed-recovery/final-trials.json`,
`final-summary.json`, `final-source-timing.json`, `final-quality.json`, and
the `final-profile-dark` / `final-profile-six` regression directories.
The package uses the same weights and runtime ABI.

### Historical synthetic measurements

Five interleaved trials per package, profiling disabled, on the same synthetic
four-frame fixtures used by the Linux handoff:

| Output resolution | D3D12, us | Linux Vulkan, us | Output PSNR vs Linux |
|---|---:|---:|---:|
| 3840x2160 | 2623.4 | 2845.4 | 62.59–63.29 dB |
| 2560x1440 | 1394.9 | 1513.6 | 58.60–59.02 dB |

D3D12 trial ranges were 2620.8–2624.6 us and 1389.2–1396.5 us. Linux used a
250 W cap; Windows power/clocks were not matched. These synthetic measurements
do not establish game quality or power efficiency. All 48 compared recurrent
buffers were finite and correctly sized. PSNR uses the maximum absolute value
of each Linux reference buffer as its peak; the reference is not NVIDIA.

The accepted implementation was previously measured under the experimental
name `fast`. Raw historical measurements and comparisons remain in local
`build/d3d12/tiles-report.json` and the historical Linux follow-up report.
The normal package is now `build/d3d12/k-d3d12`.

## Build and replay

Use the existing extracted model prefix, reconstruction tables and frame case:

```powershell
cmake --build build/native-engine-win --config Release --target d4r-k-d3d12
python engine/compile_k.py MODEL_PREFIX LUT.bin MODEL_DIR --dxil yes
build/native-engine-win/Release/d4r-k-d3d12.exe MODEL_DIR CASE.txt OUTPUT_DIR 1
build/native-engine-win/Release/d4r-k-d3d12.exe MODEL_DIR CASE.txt - 25
```

On Windows, `--dxil auto` (the default) adds D3D12 kernels when DXC is found.
`--dxil no` packages Vulkan without compiling D3D12. `--ldr` selects the
existing display-referred reconstruction variant for both backends.

## Package contract

`weights.bin` remains canonical for Vulkan/dot2. `weights_d3d12.bin` contains
eight bytes `D4RWTB01`, followed by the D3D12 weight payload. Each 16x16 tile of
qkv, attention-output and MLP matrices is transposed and loaded column-major,
preserving its logical matrix. Biases, gains, attention tables, embedding,
patch merge/expand and head matrices retain their layout. Tensor offsets and
payload size are unchanged.

`d3d12_layer_cbv.bin` contains `D4RCBV` and the revision of the shaders'
bindings: 02 selects root CBVs and the tiled weight file, and 12 is RDNA 4's,
whose input stage tells the output stage the texels of the motion
(`nearest_k.hlsli`), whose fast layers can begin a dispatch at any window
(`flow.hlsli`), and whose output stage reads the reconstruction tables in the
form that the runtime gives them (`kPreparedTables` in `k_frame.h`; `lut.bin`
stays canonical). The runtime validates the weight header and exact size. Old
runtimes reject a newer revision rather than combining the new shaders with
canonical weights or other bindings. The current runtime still reads legacy
`D4RCBV01` packages (CBVs/canonical weights) and packages without a marker
(structured parameters). Those compatibility contracts do not expose compiler
profiles.

The manifest records `d3d12_reconstruction` and `d3d12_weight_layout`, with
hashes for every packaged shader and weight file.

## Diagnostics

For a live snapshot, set `D4R_D3D12_CAPTURE_DIR` to a writable directory before
starting the game. Create an empty `capture-now` file there while the failing
scene is visible. The runtime records input planes, the actual GPU parameters
after exposure, window geometry, previous/next history, LUT, head and output.
It retains readbacks until the submission fence completes, then saves a
`frame-N` subdirectory and a `complete` marker. Normal recording does no
readback. Discarded command lists discard their pending snapshots.

`python engine/d3d12/prepare_live_k.py path/to/frame-N` prepares `case.txt` for
both replay backends. The helper currently accepts float input formats; it
rejects UNORM depth rather than treating its integer encoding as half floats.

Use `D4R_ENGINE_PROFILE=1` for a separate stage breakdown; omit it from final
timing runs. `D4R_D3D12_DUMP_DIR` saves the exact pipeline `.dxil`, serialized
`.rootsig`, and an opaque `.cached-pso` when available. Capture happens during
model loading; unset the variable afterward. Files are overwritten by later
loads. ISA/resource captures are under local `build/d3d12/windows-isa`.
