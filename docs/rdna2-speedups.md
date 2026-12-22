# RDNA2: faster presets K, L, M and Ray Reconstruction F fast

The installer's RDNA2 build (`gfx103x`) of four models. On an RX 6600 XT, RADV Mesa 26.3.2, 960x540 -> 1920x1080, GPU
time of one frame in the replay tools (not game FPS):

| Model | Standard | This build | Saving | Without the overlap |
|---|---:|---:|---:|---:|
| K | 2.62 ms | 2.08 ms | -20.6% | 2.10 ms |
| M | 3.65 ms | 3.05 ms | -16.4% | 3.26 ms |
| L | 5.14 ms | 4.26 ms | -17.0% | 4.50 ms |
| RR F, `Speed = fast` | 9.32 ms | 8.18 ms | -12.2% | (has none) |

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

**K, L, M: layer overlap** (`runtime.cpp` `Overlap`). A layer is dispatched as a top band of about 70% of its rows and a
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

**M and L** (`compile_m.py --rdna2`; `layer_m_rdna2.comp`, `merge_m_rdna2.comp`, `layer_l_rdna2.comp`)
- Activations use fixed int8 ranges per layer (`RDNA2_RANGES`) instead of a scale per token, and scales and biases are
  folded into the weights at load (`m_shared.h` `foldRdna2Weights`; `weights8.bin` and `weights16.bin` are unchanged).
- L's input and expansion stages: value and output projection as one matrix.

**RR F fast** (`D4R_RR_G10_LEAN=1`)
- Less work around the same int8 products: packed conversions, scales shared between heads and MLP branches.
- Encoder 0's feature gather runs in the block's own shader (`rr/rr2_gather10.glsl`), without 36 MB a frame through memory.
- The output pass runs as wave32 with shorter clamps and weights (`rr/rr_lean_post.py`).

## Image quality

Tone-mapped PSNR against the standard build's output, on synthetic moving scenes at 540p unless noted. Flipping the last
bit of half the input colours alone moves M's and L's output to 50-61 dB, so L cannot score much higher than it does.

| Model | Result | Weakest spot |
|---|---|---|
| K | 50.0 dB or better in every frame | 720p input: 48.9 dB on thin lines, first frame after a cut only |
| M | scene averages 50.9-59.7 dB | lowest frame 48.9 dB, dark scene |
| L | scene averages 49.7-59.6 dB | lowest frame 45.2 dB (45.3 dB from the input noise alone) |
| RR F fast | about 54 and 62 dB on two scenes | edges of very bright lamps move by a fraction of a pixel |

Not covered: game captures (all scenes were synthetic, M's and L's ranges included), other RDNA2 GPUs, and RR inputs no
scene had (reflection hit distance and motion, disocclusion masks, colour before particles, per-pixel jitter).

Do not build K with `K_DOT2_RELAXED=1`: with sub-pixel motion its history filter blurs the image a little more every frame.
`--rdna2` refuses it.
