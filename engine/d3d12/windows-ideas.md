# Ideas for more speed on RDNA 4 with the same pictures

What is left to try for presets K, M, L and F on Windows after the work of 2026-12-31 to 2027-01-02 (`windows-k-tuning.md`, `windows-m-tuning.md`,
`windows-rr-tuning.md`). Nothing on this page is built. Every idea in the table would keep the pictures the same bit for bit; those that would not
stand at the end, apart. Whoever wants to can take one.

The gains are shares of a frame's GPU time at 2560x1440 output on an RX 9070 XT (driver 32.0.32031, AMD's default settings). Where they come from:
- **measured:** a prototype ran, but it is not finished
- **counted:** the cycles that would go, from the shader's machine code. Right for stages that compute all the time, too high for those that wait for memory
- **guess:** nothing but experience with the stage

Together they may be worth 1 to 3% for each preset. The tuning documents have more: "Tried without gain" lists there what did not work, with numbers.

## The ideas, the most promising first

| | Preset | Idea | Gain | From |
|---|---|---|---:|---|
| 1 | F | the first eleven layers in two parts of the picture | 0.3 to 1% | measured |
| 2 | M, L | the reconstruction with what K's output stage has learnt | 0.5 to 1% | guess |
| 3 | K exact | cheaper addresses and small savings in `enc0` and `dec0` | 0.2 to 0.6% | counted |
| 4 | M, L | no barrier between the network and the reconstruction | 0.2 to 0.4% | guess |
| 5 | F | the output filter's sums for two pixels at once | up to 1% | guess |
| 6 | K | the middle layers once more | 0 to 0.5% | measured once |
| 7 | M, L, F | 24-bit products for addresses in the remaining stages | 0.1 to 0.3% | counted |
| 8 | K | small savings in the first layer and the output stage | 0.1 to 0.3% | counted |
| 9 | F | four weight tiles a load in the deep layers | 0.2% | counted |

### 1. F: the first eleven layers in two parts of the picture

K's `fast` set does this already (`kTwoParts` in `../k_frame.cpp`, "The picture in two parts" in `windows-k-tuning.md`). F's deepest layers, `enc4` to
`dec4_1`, have few windows (18 in `enc5` at 1440p, for 64 compute units), so much of the card is idle while they run. If one side of the picture goes
ahead, its deep layers run beside the outer layers of the other side. A prototype with changed orders of the dispatches, played on the card, took 0.5% off
a frame with warm caches and 0.7 to 1.0% behind a copy of 192 MB. The same way of measuring had shown about twice the gain that K's finished version has.

The best order found has 29 dispatches for the layers from `enc0` to `dec2_0`. The picture is divided where the window columns of `enc5` come nearest to
45% of its width; part A is the side that goes first, each part with all that its windows depend on, and [1/3, 2/3] is a share of a part's rows:

`enc0` A [2/3, 1], `enc0` A [0, 2/3], `enc1` A, `enc2` A, `enc0` B [0, 1/2], `enc3` A, `enc0` B [1/2, 1], `enc4` A, `enc1` B [0, 1/3], `enc5` A,
`enc1` B [1/3, 2/3], `dec4_0` A, `enc1` B [2/3, 1], `dec4_1` A, `enc2` B, `dec3_0` A, `enc3` B, `dec3_1` A [0, 1/2], `enc4` B, `dec3_1` A [1/2, 1],
`dec2_0` A [0, 1/3], `enc5` B, `dec2_0` A [1/3, 5/8], `dec4_0` B, `dec2_0` A [5/8, 1], `dec4_1` B, `dec3_0` B, `dec3_1` B, `dec2_0` B

What it takes:
- two root constants with a dispatch's first window, added to the group's number in `rr2_x.hlsl`, `rr2_d.hlsl` and `rr2_w.hlsl`, as `FLOW_PIECES` in
  `flow.hlsli` does it for K's layers
- the list of pieces for every size, and the dispatch loop of `runtime_rr2_d3d12.inc` going through it. Every piece has to come behind all those that its
  windows wait for, or the groups wait until `FLOW_SPINS` ends. A test like `test_k_two_parts.py` should try all sizes and window shifts
- a manifest of its own in the package (not `rr-d3d12-chain.txt`): an older DLL would run such shaders with the wrong windows
- sizes: try 1920x1080 and 3840x2160 too. K's order pays only for outputs of about 1440p

### 2. M and L: the reconstruction with what K's output stage has learnt

`post_m64.hlsl` needs 1078 cycles for most of its waves (L: 1416), `post_x64.hlsl` 1331 for M. One percent less of that is about 0.16% of the frame.
K's output stage (`output_k64.hlsl`) came down from 1436 to 927 cycles in several steps, with these means, which look as if they would fit here too:
- a place in shared memory worked out in the last places of 2^23, where an f32 sum is an address in bytes
- texels held to the picture only in groups at its edge, decided once for the group
- history coordinates and their fraction from one `floor`, without a limit for a fraction that cannot leave 0 to 1
- tests for a whole wave instead of for each pixel, one bound in place of several exact ones
- the end of the stage twice, for the usual wave and for the others, so that no value is copied where the two ways join
- one rare way that follows the reference's steps to the letter, so that the usual one needs no special cases

### 3. K exact: cheaper addresses and small savings in `enc0` and `dec0`

`layer_k_x64.hlsl` with its FRONT and ROW forms, `layer_k_x64_tail.hlsl`:
- 32-bit products (8 cycles each) in addresses as 24-bit ones (2 cycles): about 72 of 10000 cycles in each of both layers, 0.2% of the frame.
  `MAD24` in `layer_k_stream.hlsl` has the form that the driver takes
- the norm's pairs of halves through AGS instead of one by one (`both16()`), `1 / x` in binary16 through `low()`
- `mirror()` only in windows at the picture's edge, as the other layers have it; signed divisions by 2 as shifts

### 4. M and L: no barrier between the network and the reconstruction

K's output stage waits for the one window of the last layer that it needs instead of for the whole network ("No barrier behind the network" in
`windows-k-tuning.md`), which took 0.2 to 1.4% off its frame. M's and L's reconstruction could do the same with the windows of their last layer. It
reads that layer's results from textures, which would have to be read as coherent UAVs, and it filters some of them, which a UAV cannot do. F's two
last layers, `dec0_0` and `dec0_1`, still have a barrier between them as well (0.1 to 0.2%).

### 5. F: the output filter's sums for two pixels at once

`rr2_post64.hlsl` computes for 349 of its 386 us. A lane does two pixels, whose sums in binary16 could go through AGS's packed instructions as in
`post_m64.hlsl`; the motion could be asked for before the first wait; and some texels are read by several lanes of a wave.

### 6. K: the middle layers once more

- `enc3` and `dec3` of the `fast` set with one window a compute unit at a time (24 KB of shared memory): -0.3 to -0.4% at 1440p, +0.1% at 4K in one
  early round, before the picture went through in two parts
- their shader code fetched ahead by groups that run through it without work: -0.5 to -0.8% at 1440p and 0 at 4K, also before the two parts
- fewer or shorter phases in `enc4`, `dec5` and `dec4` (`layer_k_deep.hlsl`): not tried

### 7. M, L, F: 24-bit products for addresses in the remaining stages

Counted from 32-bit products that are still in the machine code: the exact sets' reconstruction (M up to 0.3%, L 0.2%) and F's layers (0.15%).

### 8. K: small savings in the first layer and the output stage

- the first layer's wait for a strip's motion texels also waits for the next strip's texels, which were asked for before them (not measured)
- its clamped columns x - 1, x and x + 1 worked out once a wave: 32 of 7838 cycles, 0.1%
- the output stage's codes for a neighbour's motion read over the scalar unit, as their bits are: 0.1 to 0.2%, a guess
- whether the history near a pixel holds a value of 0.99 or more, which the output stage finds out from 25 values a pixel (up to 20 cycles of 927), could
  come from a mark that the frame before left: in the sign of the stored luma (a game's exposure may be negative, though, and then the reference stores
  negative values itself), or in a small texture of its own

### 9. F: four weight tiles a load in the deep layers

`rr2_d.hlsl` (`enc3` to `dec3_1`) still asks for its weights one tile of 4 bytes a lane after the other. A SIMD spends about as long on a load of 4 bytes as
on one of 16: the outer layers have their tiles woven already (`woven` in `compile_rr_dxil.py`, `RW4` in the shaders).

## How to tell that a picture is the same

Compare with a build of the commit before, both speeds, each with itself. Recorded frames alone are not enough: many of the differences found on the way
here appeared only with random input. What has found one at least once, or nearly:
- values that are not finite in the colour, its alpha, the motion, the depth and the history that they leave behind
- a 32-bit float colour texture with values beyond binary16; 10-bit and 8-bit outputs (they have shaders of their own, as have HDR and LDR)
- motion at the output's size; tied depths; motion that does not change at all, so that every sum of two equal numbers shows
- a jitter of exactly 0, 0.5 and -0.5 (at 0.6 L `fast` does not always repeat its own picture, and from about 0.75 on M, L and F read beside their windows);
  the ratios 1, 1.3, 1.5, 2 and 3; odd sizes; resets, and the first frames behind one
- a game's own exposure texture, with 0 and negative values in it; extreme pre-exposures
- thousands of frames with several programs at once, in LDR as well: a fault of the compiler showed in 95 of 12000 frames and nowhere else
- the program's name: AMD's driver has settings of its own for some games (`Cyberpunk2077.exe`)

And what makes a picture differ although the code looks the same (the two tuning documents of K and M have more):

| What changes a value | What keeps it |
|---|---|
| a product and the sum behind it become one instruction with one rounding | `mad(a, b, z)`, z a zero that the driver does not know (`opaqueZero`; -0 in sums) |
| a binary16 result that is only widened is computed in f32, without its rounding | `mad(float(h), opaqueOne, 0.0)` |
| `f32tof16(a * b)` rounds once, cut toward zero | AGS's conversions (`h4`), or the bits hidden behind an XOR with an unknown zero |
| `x * (r * g)` becomes `(x * g) * r`, and a sum of four changes its order | the order that the old build's machine code has, written out with `mad` |
| `max()` and `min()` drop a NaN | separate comparisons where a NaN has to count |
| a tap or a row whose weight is 0 is left out | right only while the value is finite: 0 times infinity is not 0 |
| a wave operation behind `&&`, `\|\|` or `?:` runs in some of the lanes | `and()`, `or()`, `select()` |
| a branch on the unknown zero with real work in it: inside the driver knows the zero | such a branch only around work that never runs |

For the time: each build alone in a process of its own, by turns, over whole cycles of recorded frames; the card's clock drifts by 1 to 2% within an hour,
so only numbers of the same run compare, and a build against its own copy shows the noise (0.02 to 0.1%). The game's images need a texture with a
write flag, as a game's have, or the card does not compress them. And once more behind a copy of 192 MB, because in a game other passes
have used the caches. Never lower `FLOW_SPINS`: groups that give up too early show wrong pictures, and a shader that waits for a window that never
comes hangs the card.

## Ideas that would change the pictures

None of these is built, and none was tried:
- **Rounding in the exact sets:** the matrix instruction can add up in binary16 by itself, which saves the exact sets a quarter of their cycles, but then a
  third of the values differ in the last place. This is what `Speed = fast` is.
- **Taps that weigh little:** K's output stage leaves out taps whose weight is 0. With a limit of, say, 1/4096 nearly all waves would take the shortest way
  (927 cycles instead of up to 1279, which matters most at small ratios: where the render size is the output's, a third of the waves take the longest).
- **The deepest layers every other frame,** or with their tokens of the frame before, moved by the motion: at 1440p `enc3` to `dec3` are about a tenth
  of K's frame.
- **The histories in smaller formats,** or a filter of the luma history with fewer of its 25 values a pixel.
