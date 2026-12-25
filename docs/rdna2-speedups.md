# RDNA2: faster presets K, L, M and Ray Reconstruction F fast

The installer's RDNA2 build (`gfx103x`) of four models. On an RX 6600 XT, RADV Mesa 26.3.2, 960x540 -> 1920x1080, GPU
time of one frame in the replay tools (not game FPS):

| Model | Standard | This build | Saving | Without the overlap |
|---|---:|---:|---:|---:|
| K | 2.62 ms | 2.08 ms | -20.6% | 2.10 ms |
| M | 3.65 ms | 2.52 ms | -31.1% | 2.71 ms |
| L | 5.14 ms | 4.26 ms | -17.0% | 4.50 ms |
| RR F, `Speed = fast` | 9.25 ms | 7.12 ms | -23% | 7.26 ms |

RR was timed with the driver's bounds checks on, as in games: 5.14 -> 3.90 ms from 640x360, 15.47 -> 12.0 ms from 1280x720.

M's other sizes to 1920x1080: 2.21 -> 1.50 ms from 640x360, 5.85 -> 4.15 ms from 1280x720.

The output is not byte-identical to the standard build's. Every frame does the same work: nothing is pruned, skipped
or spread over frames.

## Turning it on and off

`packaging/build_engine_models.sh` passes `--rdna2` to `compile_k.py` and `compile_m.py`, and sets `D4R_RR_G10_LEAN=1` for
`rr-f-gfx10-fast`. Other GPUs' builds, RR exact and the Windows builder do not use any of it. `--exact` keeps the standard
K, L and M. Models have to be rebuilt; the installer's model cache notices the changed builder.

| Setting | Effect |
|---|---|
| `D4R_ENGINE_OVERLAP=0` | no layer overlap (`1`: also on Mesa releases it was not checked with) |
| `K_RDNA2_INT8=0` (when building K) | K without int8: 2.34 ms, closer to the standard build |

`rdna2.txt` in a model folder tells the runtime what the model needs (`runtime.cpp` `Rdna2Tuning`). A K model built
with `--rdna2` runs on the v_dot2 network only; the runtime refuses it on other GPUs.

## What changed

**All four: lighter barriers.** Between compute stages RADV no longer writes back the L2 cache, which every stage reads
through anyway (`LightBarriers`; RADV only).

**All four: layer overlap** (`runtime.cpp` `Overlap`). A layer is dispatched as a top band of about 70% of its rows and a
bottom band. The next layer's top starts as soon as the rows it reads are done, while the previous bottom still runs,
so the GPU does not run empty at every change of layer. The output is byte-identical with it on or off.

*It relies on RADV.* The bands wait for a `VkEvent` with the source stage `TOP_OF_PIPE`, which Vulkan does not allow for an
event set by a compute stage: the stage it asks for makes RADV wait for all compute work and removes the gain. RADV
waits for the event itself whatever the stage. The overlap is therefore on only on RADV of Mesa 26.3, the release it was
checked with; other drivers and releases run the layers one after the other.

**K** (`compile_k.py --rdna2`)
- enc0 and dec0: a head's value and output projections are multiplied into one matrix; dec0's head matrix is
  multiplied into its MLP and residual, and only the 16 values per token that `output_k.comp` reads are computed.
- The other layers use int8 products with cheaper packing. enc0 and dec0 keep binary16.
- Weight offsets are compiled in; the output stage runs the same filters with fewer operations and registers.

**L** (`compile_m.py --rdna2`; `layer_m_rdna2.comp`, `merge_m_rdna2.comp`, `layer_l_rdna2.comp`)
- Activations use fixed int8 ranges per layer (`RDNA2_RANGES`) instead of a scale per token, and scales and biases are
  folded into the weights at load (`m_shared.h` `foldRdna2Weights`; `weights8.bin` and `weights16.bin` are unchanged).
- The input and expansion stages: value and output projection as one matrix.

**M** (`compile_m.py --rdna2`; the `*_m_tok8.comp` stages, `tok8.glsl`) is int8 from the input stage to the expansion.
`m_shared.h` `foldTok8` folds every scale into the weights when the model loads; the weight files are unchanged.

| What | Where |
|---|---|
| Tokens between the layers are int8 with a fixed scale a channel, not FP8 with a conversion on both sides. The input stage's tokens, which matter most, are 8-bit floats with 3 exponent bits | `tok8.glsl`, all stages |
| Queries, values and softmax weights are int8 too, so scores and attention output are integer products | `layer_m_tok8.comp` |
| A head's query and value matrices are rotated into a basis where 28 of their C / 4 x 8 blocks are zero, and those are left out. The scores do not depend on the basis and the output projection is rotated back: no weight is dropped | `foldTok8` `headBasis` |
| Hidden values with a fixed range a unit | `layer_m_tok8.comp` |
| The first layer, which causes most of the rounding error, keeps binary16 values and finer scales | `layer_m_tok8.comp` `FIRST` |
| Int8 input stage; its weights are rounded one after the other so that the errors cancel (GPTQ) for an assumed colour statistic | `enc0_m_tok8.comp`, `foldTok8` |
| Leaner expansion and final stages; what they exchange fits one 8-byte image instead of three | `dec0_m_tok8.comp`, `postdown_m_tok8.comp` |
| The stored picture is rounded to nearest. The image unit cuts the last bits off, which darkened it a little every frame | `postdown_m_tok8.comp`, `post_m.comp` |
| Below 260,000 pixels (after rounding up to 32), where a layer does not fill the GPU, the overlap uses four bands in diagonal order | `runtime.cpp` `Overlap::sendAll` |

*The range table.* `engine/m_tok8_ranges.txt` holds the largest magnitudes, means and mean squares of M's activations, channel by channel,
measured by running NVIDIA's network on d4r's own synthetic scenes. It holds no weights and no game content. Its first line
is a checksum of the weights it belongs to; with other weights `compile_m.py` prints a note and builds M as L is built above.

*Two sets of stages.* The model also holds the standard `*_dot2` stages, because AMD's own driver (LLPC) runs those. `tok8 1`
in `rdna2.txt` selects the new ones on RADV. A DLL without this change does not know that word, refuses the model and
falls back to NVIDIA's path. Whoever changes a format in `tok8.glsl` or `foldTok8` raises the number in `compile_m.py` and `runtime.cpp`.

**RR F fast** (`D4R_RR_G10_LEAN=1`)
- Less work around the same int8 products: packed conversions, scales shared between heads and MLP branches.
- Encoder 0's feature gather runs in the block's own shader (`rr/rr2_gather10.glsl`), without 36 MB a frame through memory.
- The output pass runs as wave32.

**RR F fast, second round** (`D4R_RR_G10_OPT`, `D4R_RR_G10_MLP_GROUP`; needs `D4R_RR_G10_LEAN=1`). Names marked @ run only in the
stages the recipe lists; elsewhere they need more registers than they save time.

| Name | What it does | Where |
|---|---|---|
| `io` | tokens stay int8 between stages, with one float scale a token after the arena's regions, instead of 8-bit floats decoded and encoded again | `rr2_q8.comp`, `runtime_rr2.inc` |
| `mlp` | MLP branches share one scale and one integer sum, whose start value holds the bias and makes its bits a float | `rr2_q8.comp` |
| `res` | the residuals' factors are folded into scales and biases | `rr2_q8.comp`, `rr2_pack.py` |
| `head` | one query/key and one value scale a window, integer sums over the heads; not in the stages that run in phases | `rr2_q8_head.glsl` |
| `tail` | encoder 0's guide and decoder 0's outputs in native code; the last matrix computes only the 18 channels that are read | `rr2_q8_tail.glsl`, `rr2_q8.comp` |
| `enc` | encoder 0's features go to int8 once, inside the gather | `rr2_q8_embed.glsl`, `rr2_gather10.glsl` |
| `k2q8` @ | a decoder reads its input back from int8 instead of holding it in registers | `rr2_q8.comp` |
| `sym`, `sch` @ | symmetric scores; their exchange as binary16 in shared memory | `rr2_q8.comp` |
| `post` | native output pass | `rr2_post_opt.comp` |

**RR F fast, third round** (more names for `D4R_RR_G10_OPT`)

| Name | What it does | Where |
|---|---|---|
| `overlap` | the layer overlap. NVIDIA's arena reuses a region in the very next stage, so the regions get new places (`arena UNITS` in `rr.txt`) and the stages that run in phases have two record buffers in turn. About 28 MB more memory at 540p (calculated) | `rr2_arena.py`, `runtime_rr2.inc` |
| `off` @ | hides the start value of the integer sums from the shader compiler, which otherwise splits a multiply-add in two. Where: the stages in which it saves time | `rr2_q8.comp` |
| `fsc` | encoder 0's features get fixed power-of-two factors, and the weights their inverses. The normals used to set the int8 scale of nearly every pixel and left the histories and the recurrent features a fraction of its range | `rr2_gather10.glsl`, `rr2_pack.py` |
| `fp2` | the features' scale is a power of two, so nearly every 8-bit float lands exactly on an int8 code | `rr2_gather10.glsl` |
| `cal` | encoder 0's weights are rounded one input at a time so that the errors cancel for typical features (GPTQ), with the mean's share in the biases | `rr2_pack.py` |

`overlap` and `off` are for speed, `fsc`, `fp2` and `cal` for the image; those three cost no time. `cal` reads `rr/rr2_calib.npz`: 450 windows of
features from synthetic scenes, with smoothed colour and noise in place of what the network itself produces. It holds nothing of NVIDIA's.

`rdna2.txt` asks the runtime for three more things: `token-scales` (an eighth more arena, 6 MB at 540p), `short-tiles` (the output
pass works in tiles of 270 rows whose memory is used again while it is still in the cache) and `skip-padding` (decoder windows
that hold only padding are left out). The last two do not change a byte of the output. A colour of minus infinity now
counts as 0, as a NaN did; it used to spread through the guides.

## Image quality

Tone-mapped PSNR against the standard build's output (RR: against RR exact), on synthetic moving scenes at 540p unless noted. Flipping the last
bit of half the input colours alone moves M's and L's output to 50-61 dB, so L cannot score much higher than it does.

| Model | Result | Weakest spot |
|---|---|---|
| K | 50.0 dB or better in every frame | 720p input: 48.9 dB on thin lines, first frame after a cut only |
| M | scene averages 50.5-57.5 dB | lowest frame 48.6 dB, dark scene; 640x360 input: 48.1 dB |
| L | scene averages 49.7-59.6 dB | lowest frame 45.2 dB (45.3 dB from the input noise alone) |
| RR F fast | against RR exact 0.27 dB closer on average than the second round's build, at worst 0.11 dB further (calm flashlight scene, which also loses 0.5% of its fine detail) | edges of very bright lamps move by a fraction of a pixel; on pixel-sized patterns up to 1.2 dB further from exact, but as close to the noise-free image |

M was also compared with the true image (supersampled renders of the same scenes), which matters more than the distance to the standard
build: against the previous RDNA2 build it is 0.03 dB closer on average over 12 regular scenes (worst scene -0.014 dB) and
0.7 to 9.9 dB closer in 19 flashlight scenes, where a light moving over a dim wall no longer leaves a trail. Known weak spots:
- A light switched on after a long dark stretch fills in later: for 5 to 10 frames up to 6 dB less accurate than the previous build.
- One regular scene (calm, 640x360) is slightly softer, by 0.4-0.7% in two bands of fine detail.

Not covered: game captures (all scenes were synthetic, M's and L's ranges included), other RDNA2 GPUs, and RR inputs no
scene had (reflection motion, per-pixel jitter). Hit distance, disocclusion mask, subsurface guide and colour before particles had
made-up data.

Do not build K with `K_DOT2_RELAXED=1`: with sub-pixel motion its history filter blurs the image a little more every frame.
`--rdna2` refuses it.
