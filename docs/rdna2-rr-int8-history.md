# RDNA2 preset-F int8 DP4A development history

This file records the development sessions for the opt-in RDNA2 int8 DP4A path and the intermediate experiments that
led to the `Speed = fast` model. It is historical engineering notes, not current user documentation; the current
design, build recipe, measurements and limitations are in
[rdna2-rr-preset-f.md](rdna2-rr-preset-f.md).

Some historical Session 8 and Session 9 measurements below used a manual `spirv-opt -O` post-step on `enc0.spv` and
`enc0g.spv`. The current `packaging/build_engine_models.sh` does not run that optional step; current timings in
`rdna2-rr-preset-f.md` use the compiler's unoptimised outputs.

Metric note: unless explicitly labelled AW2/tonemapped, the quality dB figures below are historical session-harness
comparisons against the exact model on synthetic replay float16 outputs (RGB/RGBA aggregate per frame, retained
verbatim from the session notes); they are not on the current fixed-peak-1, unclipped, alpha-excluded linear-RGB
per-frame metric used for the 50–54 dB numbers in `rdna2-rr-preset-f.md` and should not be compared with them. The
SNR figures are signal-to-noise ratios on synthetic linear data, not PSNR; the AW2 tonemapped PSNR is from an
earlier private clip run and was not re-run. An earlier summary's fast-vs-exact PSNR of 29–34 dB used a different
metric (16-bit-scale data/normalization) and is not comparable to the 50–54 dB linear RGB fixed-peak-1 numbers.

Measured on the RX 6600 XT (gfx1032), RADV Mesa 26.3.2, synthetic replay frame 0, stable clock best of 20 repeats,
default phased routing, exact vs session-2 and session-3 all-stage int8 (native downsampler and unguarded output
passes; the models were run interleaved):

| input -> output | exact network / total | int8 session-2 network / total | int8 session-3 network / total | s3 network / total speedup |
|---|---:|---:|---:|---:|
| 640x360 -> 1920x1080 | 6.752 / 7.608 ms | 4.674 / 5.437 ms | **4.623 / 5.385 ms** | 1.46x / 1.41x |
| 960x540 -> 1920x1080 | 13.529 / 14.404 ms | 9.216 / 9.999 ms | **9.121 / 9.907 ms** | 1.48x / 1.45x |

Session 3 saves ~51 us network (~52 us total, ~1.0%) at 360 and ~95 us network (~92 us total, ~0.9%) at 540
relative to the session-2 model. Per-stage timing at 640x360 (session-3 int8, us): `enc0 936, enc1 423, enc2 251,
enc3 142, enc4 87, enc5 76, dec4_0 107, dec4_1 95, dec3_0 127, dec3_1 111, dec2_0 196, dec2_1 185, dec1_0 332,
dec1_1 305, dec0_0 614, dec0_1 596, post 541, down 183`. At 960x540 the int8 stages total 9.121 ms (enc0 1969,
enc1 868, enc2 494, enc3 232, enc4 129, enc5 83, dec4_0 132, dec4_1 124, dec3_0 208, dec3_1 189, dec2_0 404,
dec2_1 370, dec1_0 688, dec1_1 632, dec0_0 1293, dec0_1 1262, post 553, down 184 us). The session-3 guide/merge
savings are spread over the stages that compute guide heads/merges (largest on dec0_0/dec0_1, dec1_0/dec1_1, enc0,
enc1); dec4_0, enc5, dec2_1 and other small stages are flat/noise. Static ACO op counts move modestly from
scheduling/register allocation (e.g. enc1 8399 -> 8487 ops but VGPR 167 -> 127; dec0_0 4318 -> 4258 ops; decoder
ops lower by 13-183; LDS unchanged), and every full-stage replay timing improved or stayed flat.

Quality is unchanged from the session-2 model (outputs are byte-identical): vs exact frame 0, float16 output,
640x360 **38.758 dB RGB / 42.556 dB RGBA** (max abs 0.0425), 960x540 **38.686 dB RGB / 42.479 dB RGBA** (max abs
0.0381). The 64x64 3-frame sequence is frames 0/1/2 RGB 47.465/48.986/47.367 dB (RGBA 50.227/51.737/50.117 dB;
max abs 0.0166/0.0137/0.0137), all finite. Two full snapshot runs are byte-identical across all 93 files, all 93
snapshot/arena files are also identical to the session-2 model's, and phased vs single-window outputs are
byte-identical at both 360 and 540. The higher quality than the first int8 model comes from direct int8 activation
quantization, the packed round-to-nearest-even packing and the formula-based activation/softmax paths; the native
downsample is byte-identical to the guarded/translated downsampler at 360/540 and on the 64x64 frames, while the
unguarded post pass changes only last-bit rounding (64x64 temporal frames 47.465/48.986/47.367 dB RGB against exact,
vs 47.464/48.449/48.607 with a guarded post).

Quality/speed recipes (frame 0 on the session-3 model, default phased routing, best of 20; `D4R_RR_GFX10_INT8_STAGES`):
full `all` is **38.76 dB RGB at 4.62/5.38 ms** (360) and 38.69 dB at 9.12/9.91 ms (540). Keeping `enc0` exact
(`enc1 enc2 enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1 dec2_0 dec2_1 dec1_0 dec1_1 dec0_0 dec0_1`) gives 39.946 dB
RGB / 43.744 dB RGBA at 360, network 4.963 / total 5.725 ms, and 40.021 / 43.814 dB at 540, network 9.848 / total
10.633 ms. The conservative `dec1_1 dec2_1` recipe gives 41.750 dB RGB / 45.548 dB RGBA at 360, network 6.455 / total
7.217 ms, and 41.865 / 45.658 dB at 540, network 12.954 / total 13.740 ms.

Measured and rejected during session 3: dropping the KIND 2 `xrP` exact `x` retention to int8 dequant in the
residual lowered dec1_0 VGPR (167 -> 127) but was timing-neutral and slightly slower on dec0_0 while changing
quality (reverted); building the `enc0g` gather pass unguarded changed output with flat/slightly slower enc0
(~974-976 -> 977 us, not adopted); a native downsampler fast path for 4-byte RG loads selected by a runtime
`(p0 & 3) == 0` branch was bit-identical but increased static ops 484 -> 516 and slowed down 183 -> 205 us (reverted;
a clamp-skip variant saved only ~1 us and cost 0.007 dB); `spirv-opt -O` on `post.spv` kept output identical but
saved only ~5 us at noise level (not integrated); a literal-zero `Q8_ZERO` variant compiled worse (static ops
4318 -> 4324) and a packed-f16 magic packing idea was not fewer ACO ops in microbenchmarks. A direct packed exact
e4m3-code conversion remains promising but needs a provably bit-identical subnormal/rounding formula. Post/down
fusion or native post rewriting cannot be expressed through the model patch because the runtime fixes the pass
bindings/surfaces.

Limitations: phased shaders add dispatch overhead on the tiny enc5 window counts (enc5 int8 ~76 vs 72 us exact at
360), guide heads use a specialized exact 2-feature product with translated hybrid tails remaining exact, large-C
(>=96) non-phased stages and phase 4 still reach 256 VGPR, symmetric score reuse is only enabled for `C == 32`
(non-C32 stages regressed from raised VGPR pressure, e.g. enc1 127->159, dec2_0 159->255, dec1_0 127->159), and the
approximate path has only been validated on the synthetic replay harness (not a game capture/RDNA3 reference). The
exact default is untouched.


### Session 4: bank-conflict padding, C==32 WO_FOLD default and KIND 4 compaction

All session-4 codegen changes keep the ordered-reduction arithmetic unchanged unless stated; the shared-memory
padding, KIND 4 feature compaction, packed expansion decode and Q5 pad are bit-identical to session 3 at every
tested size and routing, and are enabled unconditionally in the opt-in int8 path. WO_FOLD is the one default
approximation change in the int8 path; GRP8 remains opt-in.

Design and codegen:

- **Shared-memory bank-conflict padding** (`rr2_q8.comp`): the 16-row shared tiles had strides that were multiples
  of 8/16/32 words, aliasing rows onto 2-4 start banks on the 32-bank LDS. All are now odd word strides:
  `Q8_XS = C/4+1` for the token-major int8 `XT8` (also used for the phased `SC_NB/SC_XT` records and their
  phase 1/2/3/5 copies), `Q8_EXS = C+1` for KIND 2 expansion/merge rows, `Q8_XGXS = C/2+1` for the KIND 1 2x2 input
  group, `Q8_QK_STRIDE=9` (Q/K rows), `Q8_V_STRIDE=17` (V^T channel rows, V base 576), `Q8_FEAT_STRIDE=13` (KIND 4
  features), `Q8_SCM_STRIDE=9` (C==32 symmetric-score slots, 16*9 words each), and 17-word rows for the KIND 5
  `Q5R/Q5M` r/MLP handoff (shared `SMK[2176]`, `Q5M` at 1088). KIND 2 expansion conversion (`e4pair` for skip and
  expansion codes) now uses one packed `g11_sc4` per word and multiplies both f16x2 pairs by 256 (bit-identical).
  `compile_rr2.py phase_record_words()` adds one word per 4-code token row: phase records grow by 64 words per
  record token array (`+64` per phased stage, `+128` for KIND 2's two arrays).
- **KIND 4 (enc0) embedding compaction**: only 43 of the 64 gather feature slots feed nonzero embedding weights
  (slots 0..33, 36/37, 40/41, 44/45, 48/49, 52). `rr2_pack.py` compacts each `ewd` matrix from 64 to 48 K rows
  (3 K tiles, rows 43..47 zero; it rejects nonzero rows outside the layout), and the shader packs the live features
  into 12 words per token from 7 loads/thread, combining the two-word tails through one shuffle. Embedding
  down-projection drops from 4 to 3 K tiles and 8 to 7 packed words per thread; slots 56..63 are neither loaded nor
  in the feature max. Outputs are byte-identical to the session-3 model.
- **C==32 WO_FOLD on by default for int8**: session 4's algebraic fold (`Wv_h * Wo_h` folded offline into the
  square 32x32 V map for `enc0`, `dec0_0`, `dec0_1`, computed directly by the PV-shaped int8 product into `AT`)
  is the default policy (`G10_INT8_WOFOLD` defaults to `enc0 dec0_0 dec0_1` in both `compile_rr2.py` and
  `rr2_pack.py`; `D4R_RR_G10_INT8_WOFOLD=""` restores the unfolded path). It removes O quantisation, the Wo
  projection and their packing overhead (~3.7% network) with a small quality delta (below).
- **GRP8 opt-in**: `q8_tiles(a, group=8)` stores one scale per 8 output columns and `RR_G10_GRP8` replaces eight
  DPP scale broadcasts with one multiply per lane. It is off by default (`D4R_RR_G10_INT8_GRP8=""`), because it is
  lossy; recipes are listed below. `Q8_TO_H16_R` and `Q8_DEQ_INIT/TERM` keep per-row dequant where needed (V uses
  per-channel scales).
- Exact extras are still bit-identical to `int8-s3` (360/540/636/720 frame 0, 64x64 frames 0/1/2, default and
  `D4R_RR2_SPLIT_WINDOWS=0`): the shared padding + Q5 pad + KIND 4 compaction + packed expansion decode model
  (`int8-s4d`) matched every reference output byte-for-byte. The default folding model (`int8-s4`) matches the
  earlier folded session-4 model output byte-for-byte and differs from exact only through WO_FOLD.

Measured on the RX 6600 XT (gfx1032), RADV Mesa 26.3.2, synthetic frame 0, fresh output directories, best of 20,
default phased routing, `D4R_RR_NO_UPLOAD=1 D4R_RR_NO_WRITE=1 D4R_ENGINE_RR_STAGE_STAMPS=1`, interleaved:

| input -> output | exact network/total | s3 int8 network/total | **s4 default network/total** | s4 default vs s3 | s4 S2-GRP8 | s4 ALL-GRP8 |
|---|---:|---:|---:|---:|---:|---:|
| 640x360 -> 1920x1080 | 6.752 / 7.608 ms | 4.629 / 5.392 ms | **4.341 / 5.102 ms** | -6.2% / -5.4% | 4.295 / 5.058 ms | 4.253 / 5.015 ms |
| 960x540 -> 1920x1080 | 13.529 / 14.404 ms | 9.133 / 9.917 ms | **8.529 / 9.316 ms** | -6.6% / -6.1% | 8.435 / 9.220 ms | 8.343 / 9.127 ms |
| 1128x636 -> 1080p | — | 12.573 / 13.372 ms | **11.787 / 12.585 ms** | -6.3% / -5.9% | 11.644 / 12.442 ms | 11.530 / 12.328 ms |
| 1280x720 -> 1080p | — | 15.898 / 16.715 ms | **14.906 / 15.728 ms** | -6.2% / -5.9% | 14.750 / 15.584 ms | 14.569 / 15.391 ms |

Per-stage at 1280x720 (us, s3 -> s4 default): `enc0 3540->3248, enc1 1535->1415, enc2 852->833, enc3 347->326,
enc4 192->193, enc5 96->96, dec4_0 182->186, dec4_1 170->170, dec3_0 326->312, dec3_1 295->284, dec2_0 703->684,
dec2_1 646->645, dec1_0 1234->1214, dec1_1 1137->1127, dec0_0 2325->2082, dec0_1 2265->2031, post 568, down 189`.
At 636p the default stages total 11.787 ms (`enc0 2538, enc1 1115, enc2 662, enc3 290, enc4 153, enc5 88, dec4_0 150,
dec4_1 137, dec3_0 239, dec3_1 217, dec2_0 550, dec2_1 518, dec1_0 956, dec1_1 888, dec0_0 1631, dec0_1 1594,
post 555, down 186`). Padding gains are largest on enc1 (-120 us, odd stride for KIND 1) and the KIND 2 stages;
WO_FOLD saves ~590 us across enc0/dec0_0/dec0_1; KIND 4 compaction saves ~140 us at enc0; Q5 pad ~32 us at dec0_1;
packed expansion decode ~25 us at dec0_0 and smaller gains at the other KIND 2 stages. Exact-default build remains unchanged.

Quality vs exact (frame 0; RGB / RGBA dB, max abs): default `int8-s4` (WO_FOLD, no GRP8) gives 640x360
**38.665 / 42.462** (max 0.0452), 960x540 **38.608 / 42.401** (max 0.0400), 1128x636 **46.539 / 49.312**
(max 0.0254), 1280x720 **46.537 / 49.310** (max 0.0264). This is -0.093 dB at 360, -0.078 at 540, -0.142 at
636 and -0.141 at 720 vs `int8-s3` (which is 38.758/42.556 at 360, 38.686/42.479 at 540, 46.681/49.454 at 636,
46.678/49.452 at 720). The 64x64 3-frame temporal sequence for default is RGB 46.181/49.415/48.593 (RGBA
48.943/52.166/51.342; max abs 0.0303/0.0151/0.0137), vs s3 46.022/48.978/48.066 RGB (48.784/51.729/50.816 RGBA);
all finite and temporal quality slightly improves. GRP8 recipes (default phased, frame 0, best of 20; recipe lists passed
via `D4R_RR_G10_INT8_GRP8` at build time):
- `enc2 enc3 enc4 dec4_0 dec4_1 dec3_0 dec3_1 dec2_0 dec2_1 dec0_0` (**S2**, near-neutral, ~1.1% faster than default):
  360 38.633/42.430 (-0.032 dB vs default), 540 38.646/42.439 (+0.038), 636 46.586/49.359 (+0.047), 720
  46.561/49.334 (+0.024); 64 temporal 46.673/49.073/48.234 RGB (f0/f1/f2), all finite.
- all non-enc0 stages `enc1 enc2 enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1 dec2_0 dec2_1 dec1_0 dec1_1 dec0_0
  dec0_1` (**ALL**, ~2.3% faster than default): 360 38.178/41.975 (-0.487 dB), 540 38.255/42.048 (-0.353), 636
  46.382/49.155 (-0.157), 720 46.329/49.102 (-0.208); 64 temporal 45.863/49.139/48.379 RGB.
- `enc0` must not be grouped (-1.145 dB alone at 360); dec1_0/dec1_1/dec0_1/enc1 are the next most sensitive and
  are excluded from S2. The default policy keeps GRP8 off so the only default quality change is the near-neutral
  WO_FOLD.

Session-4 measured negatives / not adopted: running the C==32 symmetric score path for all stages was bit-identical
but slower (raise VGPR/transpose overhead; enc1 +27 us, dec2_0 +80 us); `[[unroll]]` on the head/branch loops
exploded static ops and was flat/slower (dec0_0 2326->2359/2356 us, dec1_1 1138/1150 us); MLP hidden/branch pruning
(H16 / half branches) was catastrophic (38.76->28.40 dB dec0_0 H16; ~5 dB all-stage H16); split-window threshold
tuning at 636/720 was a wash (160 near-best; default kept); GROUP=2 hybrid compile failed; hardware v_dot8_i32_i4
exists in gfx1032/ACO but had no SPIR-V path and patching the format word crashed RADV; v_cvt_pk_u8_f32 patterns
did not emit; v_dot4_i32_i8 with SGPR broadcast only helps a full token-lane rewrite; storing KIND 2 expansion as
binary16 in shared was bit-identical but only ~11 us at dec0_0/dec1_0 and 5 us at dec2_0 while doubling expansion
shared memory (C32 +1.8 KB, C160 +9.5 KB) so it was reverted; `v_pk_fma_f16` magic packing microbenchmarked at the
same ACO op count (20 vs 21) and loses inv precision; enc0g unguarded/skip variants were flat or slower; post/down
rewrites remain constrained by fixed bindings. Exact-default artifacts and old session 2/3 trees/models are
unchanged; the cumulative patch contains no binary/NVIDIA-derived data.

### Session 5: profiling, enc0 record compaction and opt-in paired-branch MLP

The Session-5 work targeted the remaining multi-millisecond costs of the opt-in int8 path (enc0 ~21.9%, dec0_0 ~14.0%,
dec0_1 ~13.7%, enc1/dec1_0/dec1_1 ~25% of network at 720p). The default int8 policy is unchanged from Session 4
(WO_FOLD on for `enc0 dec0_0 dec0_1`, GRP8 off, same outputs where the change is bit-identical). The exact default build remains unchanged.

Profiling (RADV `shaderstats`, stage stamps, skip-block variants): the opt-in path is instruction-issue bound, not
occupancy/latency bound. At 720p the network performs ~143 GMAC in ~14.9 ms (~9.6 TMAC/s, 44% of the measured 21.7
TMAC/s DP4A peak), while the exact f16 dot2 path runs at ~55-62% of its dot2 peak. The C==32 stages reach only
~40-43% DP4A efficiency (small K=32 products make the 3-op/value dequant and activation quantization dominate) and
the dense C>=64 stages ~53-60%. Measured internal shares: dec0_0 attention ~51% / MLP ~30% / remainder ~19% (KIND 2
expansion ~6.5%); dec0_1 attention ~51% / MLP ~36% / tail+guide ~14%; enc0 = gather ~780 us + block ~2474 us at
720p (block attention ~1019 us, MLP ~774 us, KIND 4 embedding ~457 us, feature quant ~83 us, remaining tail ~145 us).
`shaderstats`: enc0 120 VGPR/10 KB LDS/8 subgroups per SIMD, enc1 128/14/8, enc2 168/12/6, enc3 256/14/4,
dec0_0 128/11/8, dec0_1 120/11/8, dec1_0 128/10/8, dec1_1 128/10/8, dec2_0 168/11/6, dec2_1 168/12/6;
no spills. Raising occupancy on dec0_0 (96 VGPR/10 subgroups via smaller persistent state) did not reduce time,
confirming that reducing dynamic instructions (or dot4 count per instruction) is the lever.

Adopted changes:

- **enc0 gather record compaction (bit-identical, integral):** the gather wrote 16 raw feature words per token
  (1024 words/window) plus 192 saved tail values (record `r1216`), but the KIND 4 block only reads raw words 0..13
  (slots 56..63 = raw words 14/15 are unused and weighted zero). For int8 enc0 (`--block rr2_q8.comp`) the gather
  now writes rows of 14 words (skipping words 14/15) and `rr2_q8.comp` reads `slot * 14 + wi` under `#define
  RR2_XF14`; the record shrinks to 1088 words (12.5% fewer XF words, 10.5% smaller record, ~15 MB/frame less
  write+read traffic at 720p). Exact/default hybrid generation keeps stride 16 and is byte-identical. Outputs are
  byte-identical to the Session-4 default at 360/540/636/720, 64x64 frames 0/1/2, phased and single-window.
  Timing is neutral within noise (enc0 3231-3244 us vs 3244-3250 us at 720p; network totals equal).
- **Opt-in paired-branch MLP (`D4R_RR_G10_MLP_PAIR`, default off):** for stages listed in the env (e.g.
  `D4R_RR_G10_MLP_PAIR="dec0_0 dec0_1 dec1_0 dec1_1"`, or `all`), adjacent MLP branch pairs share one hidden
  activation scale and `rr2_pack.py` emits concatenated up-projection weights (`q_wup<k>`, K=64) with one
  per-output-column scale; the shader accumulates both branches' up products in int32 and dequantises once per
  output tile instead of twice (and does half the hidden-max/scale reductions). Only single-shader stages are
  supported: `compile_rr2.py` rejects stages in `PHASED` (`enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1`). The
  default build (env empty) emits identical weights/shaders to Session 4.

Pair recipe measurements (`dec0_0 dec0_1 dec1_0 dec1_1`, interleaved, frame 0, best of 20, default phased routing):
network/total — 360: 4.334->4.307 / 5.10->5.07 ms (-0.8%/-0.6%); 540: 8.527->8.459 / 9.31->9.24 (-0.8%);
636: 11.789->11.696 / 12.59->12.48 (-0.8%); 720: 14.890->14.753 / 15.73->15.57 (-0.9% to -1.1%). Per-stage at
720p: dec0_0 2081->2052 (-29 us), dec0_1 2032->1986 (-46), dec1_0 1214->1183 (-31), dec1_1 1128->1101 (-27); the
other stages are unchanged. Quality vs exact (RGB / RGBA dB, max abs; default s4 in parentheses): 360 38.627 /
42.425 (0.0439) vs 38.665 / 42.462 (0.0452) = -0.038 dB; 540 38.597 / 42.390 vs 38.608 / 42.401 = -0.011 dB;
636 46.410 / 49.183 vs 46.539 / 49.312 = -0.129 dB; 720 46.410 / 49.184 vs 46.537 / 49.310 = -0.127 dB;
64x64 temporal f0/f1/f2 RGB 46.231 / 49.277 / 48.277 (RGBA 48.992 / 52.028 / 51.026, max abs 0.0303 / 0.0137 / 0.0148) vs default RGB 46.181 / 49.415 / 48.593 (RGBA 48.943 / 52.166 / 51.342), all finite. Because the
quality tradeoff is visible (-0.13 dB at 636/720) the feature is opt-in only. Applying it to `enc0` or to enc1/enc2/
dec2 raised VGPR (enc1/dec1 128->168, enc2/dec2 168->256) and regressed those stages; those stage choices are not
recommended.

Session-5 measured negatives / rejected experiments:
- Extending WO_FOLD to C==64 (`enc1 dec1_0 dec1_1`): V+PV MACs grow 33% and VGPR rises 128->256 (4 subgroups/SIMD);
  enc1 1414->1825 us, dec1_0 1214->1408, dec1_1 1128->1298 (+775 us network) — rejected and generalized fold not kept.
- Symmetric 64x64 score blocks for C>32 (10 of 16 blocks via `SCM`): saves 8 us on dec1_1, 8 us dec2_1, 4 us dec3_0
  but raises VGPR 128->168 on enc1/dec1_0 and regresses dec2_0 +90 us, enc2 +3 us, enc3/dec3_1 +3 us — not adopted.
- Explicit packed binary16 AT/ML accumulators (`Q8P8`, 4 packed words per tile): dec0_0 VGPR 128->96 (10
  subgroups/SIMD) but stage 2081->2100 us due to pack/unpack and f16 rounding overhead; other stages unchanged —
  rejected. Plain HAC fields did not pack and did not lower VGPR.
- `[[dont_unroll]]` on QK/V/down/score kt loops did not lower VGPR and increased estimated latency; barrier merging
  in the C==32 attention score path (moving V quant after score ownership so the SCM barrier also publishes V) was
  bit-identical but 2082->2078 us (noise) — not adopted.
- Shared-stride alignment to multiples of 4 words (12/20/12) for 128-bit loads: bit-identical after resizing XT8,
  only -4 static instructions, +1 KiB LDS, 2082->2076 us (noise) — rejected.
- Dropping KIND 2 exact `xrP` retention in the residual (`RR_G10_K2Q8X`): dec0_0 VGPR 128->96 (10 subgroups) but
  2081->2093 us, dec2_0 684->690 us; quality 360 dec0_0 -0.009 dB, dec2_0 +0.002 dB — rejected (confirms Session 3).
- Attempted first-word fusion via `Q8_DOT_INIT`: resetting the sum at each `Q8_DOT16` call breaks multi-kt K
  accumulation (found via 0.32 max-abs output diff); per-product first-word `8 v_mov_b32_dpp + 8 v_dot4_i32_i8` is
  inherent because the non-DPP dot takes the accumulator as a source while only `v_dot4c_i32_i8_dpp` supports DPP
  and requires dst as accumulator (zeroing 8 dst registers would cost the same 8 ops). A correct first-kt-only
  variant would only remove shared-zero loads.
- Address base hoisting in shader (`hbase_`, `bbase_`, relative tensor offsets): dec0_0 -10 static instructions,
  no timing change (2082 us); other stages unchanged — not adopted.
- Trim-only enc0g store skip (words 14/15 without stride change) was output-identical but timing neutral; the
  compaction above additionally shrinks the record.
- Paired-branch MLP applied beyond the recommended four stages regressed enc1 (+29 us), enc2 (+5), dec2_0 (+89),
  dec2_1 (+44) from VGPR/occupancy loss; `all` is not recommended.
- No breakthrough found in post (568 us at 1080p) or down (189 us, bandwidth-bound with 28x28/16x16 patch ratio
  3.06); output passes left unchanged. Token-lane scalar-SGPR-weight int8 rewrites, int4 `v_dot8_i32_i4` paths
  (no SPIR-V support) and per-tensor GRP8 hybrid recipes remain the main next directions.

### Session 6: artifact root cause/fix, DLAA crash handling and token-lane DP4A rewrite

Session 6 closed the single-frame corrupted-patch artifact, handled the native-resolution/DLAA Preset-F crash,
and replaced the MLP/QK/embedding products of the C==32 stages with a real token-lane / scalar-SGPR-weight DP4A
core. The exact default build (`D4R_RR_GFX10=1`) remains unchanged; the default int8
quality policy (WO_FOLD on `enc0 dec0_0 dec0_1`, GRP8 off, MLP_PAIR off) is unchanged, and normal finite int8
outputs are byte-identical to the Session-5 default int8 model at 360/540/636/720 frame 0 and 64x64 frames 0/1/2.

**Single-frame artifact root cause and fix.** The reproduced corruption (one +Inf or extreme-HDR color input
pixel producing a dec3-window-shaped coherent patch) is not NaN/Inf poisoning of int8 records: no NaN/Inf scale or
code enters them (a non-finite-only sanitizer gave byte-identical output to the pre-fix model). The exact path
saturates every FP8 matmul operand to ±448 (`satfinite e4m3`), while `rr2_q8.comp` quantised full f16/f32
activations per token with the raw maximum; one outlier token therefore carried activations of thousands into the
decoder feedback loops where exact clips them. The fix (`engine/rr/rr_gfx10_int8.glsl`, `engine/rr/rr2_q8.comp`)
keeps the normal in-range path unchanged and takes a rare subgroup-uniform saturation path (`subgroupAny` with
`clamp(v, ±448)` and capped scale maximum) at the ten required activation quantisation sites; P and O are
mathematically bounded (cubic-softmax bitmask value and convex combination of saturated V) and need no extra guard.
The +Inf 540p output max drops 14.32 → 1.775 (exact 1.609), SNR vs exact 1.39 → 25.77 dB, pixels >0.2 diff
175,566 → 7,857; 64x64 max 15.48 → 1.186 (exact 3.096), SNR 6.24 → 19.33 dB. The GRP8 `s4all`, `all` and
`D4R_RR_G10_MLP_PAIR` recipes are fixed identically. Remaining saturation overhead is ~+0.4–0.5% network.

**Native-resolution / DLAA crash.** On the RDNA2 D3D12 shim the Preset-F DLAA frame (output/render < 4/3) hit the
engine refusal for the missing `rr2_post_kernel_3_2`, then fell through to deferred `NVSDK_NGX_CUDA_CreateFeature`,
which crashes on RDNA2/ZLUDA. `engine_evaluate_rr` now marks such a frame unsupported without latching
`engineRefused`, and `evaluate_unlocked` returns `NGX_FAIL_FEATURE_NOT_SUPPORTED` before creating the CUDA fallback
(one-time warning, rate-limited message); the native D3D12 RR path gets the same ratio guard, and the Vulkan
frontend allows the frame only when the model carries `post32`. `D4R_RR_POST_3_2=1` optionally builds
`rr2_post_kernel_3_2` from the pinned PTX as the `post32` stage (same bindings/arguments/weights as `post`, 15x27
shared render cache instead of 12x21); it is selected only when `3*out < 4*render`, and a normal-scaling model is
byte-identical with or without it. Default builds do not include `post32`, so models without it refuse DLAA frames
safely instead of crashing; rebuilding with `D4R_RR_POST_3_2=1` enables DLAA rendering.

**Token-lane / scalar-SGPR-weight DP4A rewrite (default on for C==32).** Microbenchmarks confirmed RADV/ACO accepts
`dotPacked4x8EXT` with a wave-uniform operand as `v_dot4_i32_i8` / `v_dot4c_i32_i8` with an SGPR source (raw DPP8
21.66 TMAC/s, scalar-SGPR 21.39, vector-vector 20.31; realistic product+dequant core 14.46 vs 11.97 TMAC/s,
+20.8%). In `rr2_q8.comp` for the C==32 single-phase stages `enc0`, `dec0_0`, `dec0_1`:
- **MLP branches** use lane = token (two waves per 32-token group), scalar x16/x8 weight and scale loads from the
  existing q8 tile layout, hidden int8 exchange through dead shared memory, and ML transposed back into the
  existing `ML[MT]` layout through recycled shared arrays (no LDS growth on `dec0_0`/`dec0_1`; `enc0` 10240 → 11264 B,
  occupancy unchanged at 8 subgroups/SIMD, no spills). `v_dot4` weights are broadcast from SGPRs, removing DPP
  broadcasts/moves and most `s_waitcnt`.
- **QK projection** for every attention head uses the same token-lane mapping into the existing KV QK/QKS layout
  (f16 max exchange through SCM, same saturation path).
- **KIND4 embedding branches** in `enc0` compute both branches token-lane and transpose X into the existing
  `G10F8 X[MT]` layout before the unchanged x quantisation.
Scores and PV remain on the DPP core (both operands are dynamic shared int8 tiles, so scalar-SGPR weight broadcast
does not apply), and WO_FOLD keeps the C==32 output projection folded. `D4R_RR_G10_TOKL` defaults to
`"enc0 dec0_0 dec0_1"`; set it empty to build the DPP-only path, or pass a stage list / `all` / `1`. Stages using
`D4R_RR_G10_MLP_PAIR` keep their paired DPP path.

**enc0 tail-wave split.** `enc0`'s translated guide tail now runs on two of the four block waves, splitting its
eight top-level stores 4/4 (`D4R_RR2_ENC0_TAIL_WAVES`, default `2` for the int8 path only; `1` reproduces Session 5),
saving ~1.3–1.5% of `enc0` (~49 µs at 720p) with byte-identical output.

Timing (fresh full builds, fresh output dirs, 20 repeats, frame 0, `D4R_RR_NO_UPLOAD=1 D4R_RR_NO_WRITE=1
D4R_ENGINE_RR_STAGE_STAMPS=1`, interleaved; medians [min..max]):

| input -> 1080p | s5 int8 net / total | **s6 int8 net / total** | change |
|---|---:|---:|---:|
| 640×360 | 4.346 / 5.109 [4.345..4.349 / 5.106..5.111] ms | **4.306 / 5.068 [4.305..4.307 / 5.066..5.069] ms** | −0.9% / −0.8% |
| 960×540 | 8.529 / 9.311 [8.481..8.538 / 9.270..9.324] ms | **8.439 / 9.224 [8.430..8.446 / 9.215..9.229] ms** | −1.1% / −0.9% |
| 1128×636 | 11.785 / 12.586 [11.776..11.802 / 12.574..12.600] ms | **11.639 / 12.443 [11.636..11.646 / 12.435..12.449] ms** | −1.2% / −1.1% |
| 1280×720 | 14.888 / 15.707 [14.886..14.895 / 15.704..15.715] ms | **14.704 / 15.522 [14.694..14.727 / 15.513..15.548] ms** | −1.2% / −1.2% |

Per-stage at 720p (µs, s5 → s6): `enc0 3235→3173, dec0_0 2079→2020, dec0_1 2031→1953`; other stages unchanged
within clock noise. At 636p: `enc0 2535→2487, dec0_0 1630→1584, dec0_1 1593→1532`. The fixed DPP-only build
(`D4R_RR_G10_TOKL=""`) measures 15.76 ms total (+0.3% vs s5); the token-lane rewrite more than pays for the
saturation guard.

Quality vs exact is byte-identical to Session 5's default (same finite outputs): 640×360 38.665/42.462 dB,
960×540 38.608/42.401, 1128×636 46.539/49.312, 1280×720 46.537/49.310; 64×64 temporal frames RGB
46.181/49.415/48.593 (RGBA 48.943/52.166/51.342, max abs 0.0303/0.0151/0.0137); all finite. Phased vs single-window
outputs are byte-identical at 360 and 64×64 f0–f2, and two `D4R_ENGINE_RR_ARENA_SNAP=1 D4R_RR_TIME_REPEAT=3`
snapshot runs are identical (93 files, 0 diffs).

Session-6 measured negatives: a 2-wave (64-thread) C==32 kernel was bit-identical but +6.7–7.1% slower on `dec0_0`
(ACO raises VGPR 128→232 with 14 KiB LDS at local_size 64; forcing 128 VGPR was still neutral), so it was not
adopted; token-lane V/XM projection was bit-exact but +5–8 µs on `dec0_0` due to an extra shared transpose and
barrier; multi-window `enc0g` gather workgroups were bit-identical and neutral (~−8 µs at 720p); `v_perm_b32`
byte packing is not reachable from standard GLSL/SPIR-V on this RADV/ACO stack (would need a driver/Mesa change);
P/O saturation guards were measured redundant and removed; the earlier unconditional clamp in `q8_pack4_f16` cost
~10% and was rejected.

### Session 7: occupancy cliffs and C 64 / 96 token-lane cores (all bit-identical)

Profiling with `RADV_DEBUG=shaderstats` (and `ACO_DEBUG=nosched` IR dumps for liveness) showed that ACO drops a
4-wave workgroup from 6 straight to 4 waves per SIMD (and then allocates 256 registers) once a shader's
pre-scheduling VGPR demand passes 160: `enc2` sat at demand 166 → 256 VGPR / 4 waves, `dec3_1` at 200, `dec2_*` at
159/160. Three bit-identical changes, all in `engine/rr/rr2_q8.comp` and gated per stage in `engine/compile_rr2.py`:

- **Opaque packed residual (`D4R_RR_G10_RV_OPAQUE`, `RR_G10_RV_OPAQUE`):** NIR folded every later
  `unpackFloat2x16` of the residual `r` (and of KIND 2's exact `x`) into the pack, so each binary16 half lived in a
  register of its own through the MLP (48 instead of 24 registers on C 96). XOR-ing the packed words with an opaque
  zero (`RR_ZERO16`) keeps them packed: `enc2` 256 → 160 VGPR (4 → 6 waves), 829 → 716 µs at 1280×720 → 1080p.
  Default stages `enc1 enc2 enc3 dec3_0 dec3_1 dec2_1 dec1_0 dec1_1` (it measured slower on enc4/enc5/dec4_*/dec2_0/
  dec0_*).
- **Down-projection fence (`D4R_RR_G10_DFENCE`, `RR_G10_DFENCE`):** a `subgroupBarrier()` between the DPP MLP down
  projection's two hidden tiles stops all their operand loads being in flight together: `dec3_1` 256 → 160 VGPR
  (281 → 264 µs), `dec2_1` 160 → 128 (647 → 635 µs); the MLP phase shaders 69 → 32 pre-scheduling. Default: every
  native stage but `dec4_1`.
- **C 64 / 96 token-lane cores (`D4R_RR_G10_TOKLW`, `RR_TOKLW_QK` / `RR_TOKLW_MLP`):** the Session-6 token-lane
  QK projection and MLP generalised to the single-shader C 64 / 96 stages: down projection K = C, up projection in
  16-output chunks with C/2 f32 accumulators per lane, the result transposed into the `ML[MT]` DPP layout in
  32-channel passes through dead KVS / XT8 (QK half-max exchange through a new 512-byte `TLX`). Entries are `stage`
  (QK and MLP) or `stage:mlp` / `stage:qk`; default `enc1 dec1_0 dec1_1 enc2:mlp dec2_0:mlp dec2_1:mlp`
  (`enc1 1417 → 1351`, `dec1_0 1212 → 1158`, `dec1_1 1137 → 1083` µs at 720p; on C 96 the QK part was slower and the
  MLP part gains 7–11 µs). Stages in `D4R_RR_G10_MLP_PAIR` keep their paired path; GRP8 recipes stay identical.

Timing (RX 6600 XT, fresh dirs, 20 repeats, stage stamps, interleaved medians; 5 rounds at 636/720, 3 at 360/540):

| input → 1080p | s6 net / total (ms) | **s7 net / total (ms)** | change |
|---|---:|---:|---:|
| 640×360 | 4.300 / 5.066 | **4.267 / 5.028** | −0.8% / −0.8% |
| 960×540 | 8.456 / 9.238 | **8.294 / 9.078** | −1.9% / −1.7% |
| 1128×636 | 11.662 / 12.462 | **11.446 / 12.248** | −1.9% / −1.7% |
| 1280×720 | 14.716 / 15.543 | **14.377 / 15.198** | −2.3% / −2.2% |

Outputs are byte-identical to Session 6 at 360/540/636/720 frame 0 and 64×64 frames 0–2, phased vs single-window,
determinism snapshots (93 files) and on the +Inf repros (max 1.775 at 540, 1.186 at 64×64); the DPP-only
(`D4R_RR_G10_TOKL="" D4R_RR_G10_TOKLW=""`), GRP8 `s4all` and `pair4` recipes reproduce their Session-6 outputs.
Quality vs exact is therefore unchanged (see Session 6).

Session-7 measured negatives: non-unrolled MLP down-projection K loops (fixes pressure — `dec3_1` → 160 VGPR,
`dec2_1` → 128 — but every stage got slower, e.g. `dec3_0` 306 → 372 µs); token-lane QK on the C 96 stages (+5–9 µs);
a dependency chain on the up-projection weight loads (no pressure change); building the guide head's B operands
lazily (no change: the peak is in the MLP). The translated `enc0g` gather is ~810 µs at 720p in the harness and
~716 µs with `robustImageAccess2` (as vkd3d-proton enables it: `D4R_RR_TEST_ROBUST2=1`); it is VALU-bound on bounds
selects and translated FP8 code (653 `v_cndmask`, 221 spilled SGPRs) and is left for a native rewrite.
### Session 8: int8 quality/speed switches and the Speed = fast reference

Session 8 kept the Session 7 default int8 policy and added three explicit switches (`compile_rr2.py`):

- **Rank-16 Wqk (`D4R_RR_G10_QK16`, opt-in lossy):** for the named stages, `rr2_pack.py qk_low_rank` replaces each
  head's `Wqk` (binary16 in the DLL image) by its rank-16 SVD part, placed at the natural outputs that land in
  k-order slots 0..15 (`inter(32)[:16]`), with the other rows zero. `rr2_q8.comp RR_G10_QK16` skips the second
  query/key channel tile and the second half of the score product. On the AW2 clip the C 32 stages
  `enc0 dec0_0 dec0_1` cost 0.13 dB; C 64 / 96 stages lose 0.5–2.8 dB and are not used.
- **Packed binary16 attention / MLP sums (`D4R_RR_G10_ACC16`, opt-in lossy):** the named stages hold the
  attention output and MLP accumulators `AT`/`ML` as `G10P8` (four packed `f16vec2` registers instead of eight f32
  elements); each accumulation is one f32 fma rounded to binary16 through `q8_acc_fma` (`rr_gfx10_int8.glsl`). It
  halves those accumulators' registers for the deep stages and is incompatible with `RR_G10_GRP8`. On the deep
  stages `enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1` it saves about 50 us with ~0 dB loss and is part of the
  Speed = fast reference.
- **Branch-split C 32 MLP (`D4R_RR_G10_MLPSPLIT`, opt-in):** under `RR_TOKL`, the two waves of a token group take
  alternate MLP branches, each lane computing all 32 hidden and all 32 output channels of its token; the per-branch
  hidden-max/int8 exchanges disappear and the two waves' partial f32 sums meet once. The same int8 values and int32
  sums are used; only the f32 order of the branch sums changes. It is not part of the reference recipe.

**Session 8 reference (`rr-f-gfx10-fast`):** built from the pinned DLL with

```sh
D4R_RR_GFX10=1 D4R_RR_GFX10_INT8=1 \
D4R_RR_G10_QK16="enc0 dec0_0 dec0_1" \
D4R_RR_G10_ACC16="enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1" \
python3 engine/compile_rr2.py --dll nvngx_dlssd.dll OUT/rr-f-gfx10-fast --ptx-dir PTX_DIR
# Historical Session-8 timing builds also ran spirv-opt -O on enc0.spv and enc0g.spv; that optional
# host-dependent post-step is no longer part of packaging/build_engine_models.sh.
```

No prune or calibration data is required, and the exact `D4R_RR_GFX10=1` build stays unchanged (the int8 source path is reproducible without any external snapshot). On the RX 6600 XT, on the earlier local Alan Wake 2 clip inputs at 1080p output (private capture, not part of this tree), the reference int8 DP4A recipe measured 14.12 ms network at 1280×720 (11.14 ms at 1128×636) and 0.74 ms post+down; against the exact reference on the AW2 clip it measures 49.05 dB mean / 43.48
dB minimum tonemapped PSNR (tonemapped domain, earlier private AW2 clip run, not re-run; not the linear RGB
fixed-peak-1 metric), 1.78 temporal error, 0.34 max error. Session 9's calibrated prune/HSTAT presets
(`fast`, `mid`, `fastest`) were not integrated: they depend on private calibration/prune files; `fastest` is
intentionally omitted and not source-reproducible.
