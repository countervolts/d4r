#!/usr/bin/env python3
"""Build the engine's Ray Reconstruction model directory for preset F (DLSS 4.5, the rr2_* kernels of
nvngx_dlssd.dll 310.9) from a capture of the denoiser.

usage: compile_rr2.py CAPTURE_DIR OUT_DIR [--ptx-dir DIR] [--frame N] [--native NVNGX_DLSSD_DLL]
       compile_rr2.py --dll NVNGX_DLSSD_DLL OUT_DIR --ptx-dir DIR

CAPTURE_DIR is a bridge capture of a few preset F frames (engine/rr/rr_capture.py, taken with
D4R_CUDA_REPLAY_DUMP_FILTER=rr2 D4R_CUDA_LAUNCH_STATS_FILTER=rr2 and preset hint 6). Writes:
  <stage>.spv          one shader per kernel, generated from its PTX by engine/rr/ptx2rr.py
  weights-<stage>.bin  the stage's weight image as NGX uploads it (argument 24); the output filter's is the constant
                       table of its PTX module; enc0-aux.bin is encoder 0's second table (argument 104)
  <stage>.args         the argument block of the capture's frame, pointers and handles cleared: the runtime keeps its
                       constants and fills what depends on the frame or the geometry (engine/runtime_rr2.inc)
  enc0_llpc.spv, dec0_1_llpc.spv   enc0.spv and dec0_1.spv through spirv-opt -O: AMD's Windows driver (LLPC)
                       crashes compiling the originals, so runtime_rr2.inc loads these there and only there
  exposure_f0.spv, exposure_f1.spv   engine/rr/exposure_f.comp (exposure_f2.spv: both in one, 64-bit atomics)
  rr.txt               the manifest RModel reads ("D4RR0002")
With --native, the stages engine/rr/rr2_m.comp implements (enc1 ... enc5, dec4 ... dec1, dec0's first kernel) are that
shader with weights read from the DLL itself (engine/rr/rr2_pack.py) instead of the translation: bit-identical to
NVIDIA's kernels on the reference captures and about three times faster. D4R_RR_MIX=1 builds the one-rounding variant.
--dll builds the same model without a capture: the native stages from the DLL's weights (as --native), the argument
templates, encoder 0's second table and the arena regions from engine/rr/rr2_templates.py, and the particle variant of
the downsample (downp) always. This is what install.sh runs.
Everything but the exposure shader is derived from NVIDIA's DLL: it stays on the user's machine and is never packaged.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'rr'))
from rr_capture import Capture  # noqa: E402
from test_layer import stage_params  # noqa: E402

# D4R_RR_FUSE=1: the fused multiply-adds of an NVIDIA card (rr2_m.comp RR_FUSE, enc1_ref.FUSE); give --ptx-dir the
# modules rewritten the same way (build/rr/f/nv/mkptx.sh) so the translated parts match
FUSE_DEFS = ['-DRR_FUSE'] if os.environ.get('D4R_RR_FUSE') == '1' else []
# D4R_RR_RELAXED=1|2|3: this GPU's own arithmetic in the native stages instead of the reference's roundings
# (engine/rr/rr_exact.glsl; 3 = also the residual steps in f32, rr2_m.comp RR_NATIVE): faster, ~40 dB from the
# reference, which is also how far two NVIDIA cards are from each other (engine/rr/README.md)
# level 3 (this GPU's own arithmetic, one wave per window where the shader has it) is the default: the fastest build,
# as far from an NVIDIA card as two NVIDIA setups are from each other. D4R_RR_RELAXED=0 builds NVIDIA's roundings
# exactly (bit-identical to the CUDA path through ZLUDA)
# D4R_RR_GFX11=1: the model for RDNA3 (gfx11), which has no FP8 matrix instruction and RADV no VK_EXT_shader_float8: the
# stages reproduce ZLUDA's gfx11 lowering of the FP8 products on f16 cooperative matrices (engine/rr/rr_gfx11.glsl,
# as for the presets D and E), each weight file carries a widened copy (engine/rr/widen_weights.py) and rr.txt says
# "arithmetic gfx11". Exact arithmetic by default; D4R_RR_ULTRA=1 (below) builds the relaxed one. RR_G11_FAST: the conversions without
# branches and without NaN codes (engine/rr/rr_gfx11.glsl), the same codes for every finite value.
# D4R_RR_GFX10=1: RDNA2 (gfx10): no f16 cooperative matrices at all; engine/rr/rr_gfx10.glsl emulates them with
# v_dot2c_f32_f16. It reuses the gfx11 FP8 widening/conversion arithmetic and widened weight files.
GFX10 = os.environ.get('D4R_RR_GFX10') == '1'
# [RayReconstruction] Speed = fast on RDNA2 (engine/rr-f-gfx10-fast): the reproducible no-prune int8 DP4A fast model,
# compile_rr2.py D4R_RR_GFX10=1 D4R_RR_GFX10_INT8=1 with the reference QK16/ACC16 stage lists below
# (packaging/build_engine_models.sh, docs/rdna2-rr-preset-f.md). The relaxed gfx10 builds remain explicit opt-ins:
# D4R_RR_GFX10_RELAXED=1|2. D4R_RR_ULTRA=1 is accepted on gfx10 as shorthand for relaxed level 2; clear it before
# the child compilers run, since rr2_pack.py/gen_rr2_enc0.py read it for the RDNA3 ultra layouts (which gfx10 does
# not use). An explicit D4R_RR_GFX10_RELAXED=1 wins over the shorthand and is logged.
if GFX10 and os.environ.get('D4R_RR_ULTRA') == '1':
    relaxed = os.environ.get('D4R_RR_GFX10_RELAXED')
    if relaxed not in ('1', '2'):
        os.environ['D4R_RR_GFX10_RELAXED'] = '2'
    elif relaxed == '1':
        print('compile_rr2.py: keeping explicit D4R_RR_GFX10_RELAXED=1 over D4R_RR_ULTRA=1; '
              'use D4R_RR_GFX10_RELAXED=2 for the relaxed level-2 build', file=sys.stderr)
    os.environ.pop('D4R_RR_ULTRA', None)
# D4R_RR_GFX10_RELAXED=1: opt-in approximate gfx10 build for speed (never the default): drops
# the binary16 rounding between the 32-deep steps of a product chain (f32 accumulators through the chain; outputs
# still rounded once), about the same quality trade-off as the RDNA3/RDNA4 relaxed builds. =2 additionally leaves the
# remaining conversion guards and midpoint refinements to the driver (RR_RELAXED=2, as the RDNA3/RDNA4 relaxed
# builds). Exact arithmetic stays the default.
G10_RELAX_LEVEL = (int(os.environ.get('D4R_RR_GFX10_RELAXED', '0') or '0')
                   if GFX10 and os.environ.get('D4R_RR_GFX10_RELAXED', '0') in ('1', '2') else 0)
G10_RELAXED = G10_RELAX_LEVEL >= 1
# Experimental opt-in approximate gfx10 DP4A product (rr_gfx10.glsl RR_G10_DP4A); never a default.
G10_DP4A = GFX10 and os.environ.get('D4R_RR_GFX10_DP4A') == '1'
# Opt-in RDNA2 int8 DP4A path (rr2_q8.comp, rr2_pack.py q8_tiles); never the exact default.
G10_INT8 = GFX10 and os.environ.get('D4R_RR_GFX10_INT8') == '1'
G10_INT8_STAGES = (set(os.environ.get('D4R_RR_GFX10_INT8_STAGES', 'all').split()) if G10_INT8 else set())
# the opt-in RDNA2 int8 model also builds the output passes unguarded (ptx2rr.py --unguarded, no
# spv_exact_convert.py) and replaces the translated downsampler with the native GLSL equivalent (rr2_down_opt.comp);
# the exact default keeps its guarded translated passes and its manifest/json metadata stay generated by ptx2rr.py
G10_INT8_OUTPUTS = {'post', 'down'} if G10_INT8 else set()
GFX11 = os.environ.get('D4R_RR_GFX11') == '1' or GFX10
# D4R_RR_ULTRA=1 (with D4R_RR_GFX11=1): the ultra-fast RDNA3 model ([RayReconstruction] Speed = fast, engine\rr-f-gfx11-fast):
# this GPU's own arithmetic (D4R_RR_RELAXED=2 with the relaxed FP8 helpers of rr_gfx11.glsl, G11_RELAX), the translated
# parts without their guards, and the operand layouts below (weight position copy, wide K/V, hoisted and shuffled
# operands). Not bit-exact: engine/rr/README.md "Ultra". Each default below is the profile's; the env still overrides.
ULTRA = GFX11 and not GFX10 and os.environ.get('D4R_RR_ULTRA') == '1'
# D4R_RR_ULTRA=1 without D4R_RR_GFX11: the RDNA4 fast profile ([RayReconstruction] Speed = fast, engine/rr-f-fast):
# rank-16 QK + folded Wv*Wo on the C = 32 outer stages (enc0, dec0_0, dec0_1), 12-word gather records + 4-band
# gather/enc0 overlap, and ALU cubic softmax across all stages. Not bit-exact; each lever can still be overridden.
FAST_RDNA4 = (not GFX11) and os.environ.get('D4R_RR_ULTRA') == '1'
FAST_ANY = ULTRA or FAST_RDNA4
# D4R_RR2_FOLD: the rank-16 QK and the folded Wv*Wo below also in the default RDNA4 build for Linux (its 64-lane shaders'
# arithmetic is not the exact one either, LEAN_DEFS); D4R_RR2_LEAN=0 or D4R_RR2_FOLD=0 leaves them out. rr2_pack.py reads it.
_plain = (not GFX11 and int(os.environ.get('D4R_RR_RELAXED', '3') or 0) >= 3 and sys.platform != 'win32' and
          os.environ.get('D4R_RR2_LEAN', '1') != '0' and os.environ.get('D4R_RR2_WAVE64', '1') == '1' and
          os.environ.get('D4R_RR_FUSE') != '1' and os.environ.get('D4R_RR_MIX') != '1')
FOLD = FAST_ANY or (_plain and os.environ.get('D4R_RR2_FOLD', '1') != '0')
os.environ['D4R_RR2_FOLD'] = '1' if FOLD else '0'
_U_KVS = 'enc0 enc1 enc2 enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1 dec2_0 dec2_1 dec1_0 dec1_1 dec0_0 dec0_1'
_U_XS = 'enc1 enc2 enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1 dec2_0 dec2_1 dec1_0 dec1_1 dec0_0'
# engine/rr/ultra holds the RDNA3 forms of rr2_m.comp and rr2_g1.glsl: the operand layouts of 2026-12-14, and the relaxed
# attention behind switches only ULTRA sets. The exact RDNA3 model takes the layouts alone (LAYOUT): each only moves where
# an operand's values are kept, so every image and arena region is byte-identical to engine/rr/rr2_m.comp's. RDNA4 and
# RDNA2 build engine/rr/rr2_m.comp. Windows keeps it for the exact model too: compile_rr_dxil.py translates its text.
# D4R_RR_G11_LAYOUT=0 / 1 forces either.
LAYOUT = ULTRA or (GFX11 and not GFX10 and
                   os.environ.get('D4R_RR_G11_LAYOUT', '0' if sys.platform == 'win32' else '1') != '0')
RRSRC = HERE / 'rr' / 'ultra' if LAYOUT else HERE / 'rr'
RRINC = ([f'-I{HERE / "rr" / "ultra"}'] if LAYOUT else []) + [f'-I{HERE / "rr"}']
os.environ['D4R_RR2_LAYOUT'] = '1' if LAYOUT else '0'   # (engine/rr/gen_rr2_enc0.py and rr2_pack.py: encoder 0's record)
if LAYOUT:
    os.environ['D4R_RR2_BLOCK_DIR'] = str(RRSRC)   # (engine/rr/gen_rr2_enc0.py's block for the hybrid stages)
# FOLD: rank-16 queries / keys in these stages (their Wqk have 98.5-99.6% of their energy in 16
# dimensions; rr2_pack.py rotates the weights, rr2_w.comp / rr2_m.comp RR2_QK16 skips the other half). An approximation:
# RDNA3's fast model does without it.
if FOLD:
    os.environ.setdefault('D4R_RR2_QK16', '' if ULTRA else 'enc0 dec0_0 dec0_1')
QK16 = set(os.environ.get('D4R_RR2_QK16', '').split()) if FOLD else set()
# ultra: these stages' Wqk rotated so that one 16 x 16 tile per head is zero (rr2_pack.py qk_triangular: the same scores,
# nothing dropped); ultra/rr2_m.comp RR2_QKTRI skips its product. The variable is rr2_pack.py's too: it names only stages
# whose shader expects it.
QKTRI = set(os.environ.get('D4R_RR2_QKTRI', _U_KVS).split()) - QK16 if ULTRA else set()
os.environ['D4R_RR2_QKTRI'] = ' '.join(sorted(QKTRI))
# ultra / RDNA4 fast: encoder 0's gather and block dispatched in bands of window rows ("bN" stage option,
# runtime_rr2.inc; gen_rr2_enc0.py reads D4R_RR2_BANDS=1 too: the block's grid from its parameters)
# Both D4R_RR2_BANDS and the 12-word gather records (D4R_RR2_XF12) leave the values as they are: the exact RDNA3 build
# (LAYOUT) and the default RDNA4 one for Vulkan (D4R_RR_RELAXED=3) have them too. Set below, once RELAXED is known.
BANDS = 0
# FOLD: the C = 32 stages' value and out-projections folded into one matrix per head (rr2_pack.py
# D4R_RR2_VO: Wv Wo; rr2_w.comp / rr2_m.comp RR2_VO adds P V' straight into the attention sum)
if FOLD:
    os.environ.setdefault('D4R_RR2_VO', 'enc0 dec0_0 dec0_1')
VO = set(os.environ.get('D4R_RR2_VO', '').split()) if FOLD else set()
# RDNA4 fast: ALU cubic softmax polynomial in f16vec2 instead of global LUT gathers (rr_exact.glsl cubic2_alu;
# skipped on dec1_0 where it raises VGPR pressure), and deferred softmax reciprocal (RR2_NO_SOFTMAX_DIV: keeps
# unnormalized softmax numerators in FP8's normal range and saves per-element divides).
CUBIC_ALU = (not GFX11) and os.environ.get('D4R_RR2_CUBIC_ALU', '1' if FAST_RDNA4 else '0') == '1'
NO_SOFTMAX_DIV = (not GFX11) and os.environ.get('D4R_RR2_NO_SOFTMAX_DIV', '1' if FAST_RDNA4 else '0') == '1'
# ultra: keys merged in vertical pairs in these C = 32 stages (ultra/rr2_m.comp RR2_KMERGE)
KMERGE = set(os.environ.get('D4R_RR2_KMERGE', '').split()) if ULTRA else set()
GFX11_DEFS = (['-DRR_GFX11', '-DRR_G11_FAST'] +
              (['-DRR2_G11_CODE2'] if os.environ.get('D4R_RR2_G11_CODE2', '0') == '1' else []) +
              (['-DRR_GFX10'] if GFX10 else []) +
              (['-DRR_G10_RELAXED'] if G10_RELAXED else [])) if GFX11 else []
ARITH = 'gfx10' if GFX10 else ('gfx11' if GFX11 else None)
# the stages whose shared operand arrays hold widened binary16 instead of FP8 codes (rr2_m.comp RR_G11_WIDE: the same
# values; faster where the stage's occupancy does not drop). None by default: on an RX 7700 XT at 2560x1440 output
# (2026-12-13) dropping it from enc0, enc4, dec4_0 and dec4_1 (the earlier list, from an RX 7900 XTX at 1280x720 ->
# 3840x2160, 2026-11-15) is byte-identical and faster in every mode: enc0 4.97 vs 5.33 ms and dec4_0 0.45 vs 0.57 ms at
# Quality (dec4_0's shared arrays halve); with the runtime's RDNA3 split at 160 windows the frame went Quality 25.63 ->
# 24.82 ms, Balanced 20.15 -> 19.65, Performance 14.99 -> 14.61, Ultra Performance 7.32 -> 7.18. Without it RADV's
# enc0 also beats the HIP one (kernels/rr/build_vkhip_f.sh, 5.30 ms). D4R_RR_G11_WIDE overrides (space-separated)
GFX11_WIDE = set() if GFX10 else set(os.environ.get('D4R_RR_G11_WIDE', '').split())


# the stages that build their B operands through the FP8 codes (RR_G11_CODES) instead of straight from the binary16
# values (rr_gfx11.glsl G11_DIRECT); D4R_RR_G11_CODES overrides the list (space-separated)
GFX11_CODES = set() if GFX10 else set(os.environ.get('D4R_RR_G11_CODES', '').split())
# the stages that convert into FP8 one value at a time (RR_G11_CODE1) instead of two (g11_code2): faster there
GFX11_CODE1 = set() if GFX10 else set(os.environ.get('D4R_RR_G11_CODE1', 'dec4_0').split())
# the stages whose XT alone holds widened binary16 (rr2_m.comp RR_G11_WIDE_XT): only dec0_0 gains (RX 7700 XT, 2026-12-13,
# 1706x960 -> 2560x1440: 3.77 -> 3.59 ms; Balanced -0.11, Performance and Ultra Performance flat); every other stage
# with its own XT was slower (its occupancy drops). Since the shared arrays hold their codes in the P order
# (rr_gfx11.glsl g11_toP, 2026-12-14), widening from them is cheap enough that dec0_0 gains nothing either: none by
# default (RX 7700 XT, 1440p output, 3 interleaved runs: Balanced 17.24 -> 17.16 ms, Performance 12.68 -> 12.62,
# Ultra Performance 6.20 -> 6.17; the same images). D4R_RR_G11_WIDE_XT overrides (space-separated)
# RDNA2 defaults from the RX 6600 XT profile (640x360 -> 1280x720, 2026-12-16): XT pre-widened on enc2, dec2_1 and
# dec0_0; KVS pre-widened on the attention-heavy stages (enc0, dec0_0, dec4_0/1, dec3_0/1). Bigger C stages lose more
# from the extra LDS traffic/space than the removed widening saves (dec1_0/1 and enc2 KVS were slower).
GFX11_WIDE_XT = (set(os.environ.get('D4R_RR_G10_WIDE_XT', 'dec0_0 enc2 dec2_1').split()) if GFX10 else
                 set(os.environ.get('D4R_RR_G11_WIDE_XT', '').split()))
# stages whose KVS alone holds widened binary16 (rr2_m.comp RR_G11_WIDE_KVS; KIND 1 and 5 unused there)
GFX11_WIDE_KVS = (set(os.environ.get('D4R_RR_G10_WIDE_KVS', 'enc0 dec0_0 dec4_0 dec4_1 dec3_0 dec3_1').split()) if GFX10 else
                  set(os.environ.get('D4R_RR_G11_WIDE_KVS', _U_KVS if LAYOUT else '').split()))
GFX11_XT_HOIST = set(os.environ.get('D4R_RR_G11_XT_HOIST', 'enc0 dec0_1' if LAYOUT else '').split())
GFX11_XA_SHUFFLE = set(os.environ.get('D4R_RR_G11_XA_SHUFFLE', _U_XS if LAYOUT else '').split())
# the decoders' first kernels on one wave per window (rr2_m.comp RR2_G11_1W, engine/rr/rr2_g1.glsl: the same values,
# each FP8 operand widened once instead of on each of four waves): dec0_0 (C = 32) fits in 256 registers without
# spilling; RX 7700 XT, 1440p output, 3 interleaved runs: Balanced 17.19 -> 17.08 ms, Performance 12.58 -> 12.56,
# Ultra Performance 6.19 -> 6.15. D4R_RR_G11_1W overrides (space-separated)
GFX11_1W = set() if GFX10 else set(os.environ.get('D4R_RR_G11_1W', '' if LAYOUT else 'dec0_0').split())
# RDNA2 exact-build improvements (RX 6600 XT, 2026-12-16), all bit-identical to the reference on both phased and
# single-window runs (zero spills and higher occupancy on the attention/MLP-heavy stages):
#   RR_G10_P1LOOP: the non-unrolled kt loop of phase 1's attention (and the non-phased stages' attention loop);
#     phased enc3/4/5 and dec3_0/1 256 -> 128 VGPR (4 -> 8 waves/SIMD), dec4_0/1 256 -> 160 (4 -> 6), dec1_1 256 -> 160;
#     _m spills dec3_0 31 -> 0, enc3 5 -> 0, dec4_0 105 -> 21, dec4_1 68 -> 22, enc4 74 -> 28, enc5 69 -> 22.
#     Alone: 360->1080 total 8.014 -> 7.757 ms, 540->1080 15.234 -> 14.741 ms.
#   RR_G10_P1PVLOOP: the non-unrolled PV c loop of phase 1 (smaller code; dec4_1 p1 28 -> 26 us at 360, 53 -> 49.5 at 540).
#   RR_G10_WSTORE: store the widened accumulator straight into the WIDE_KVS/XT shared layout (no codes round-trip;
#     dec0_0 932 -> 908 us at 360, 1962 -> 1919 at 540; smaller gains elsewhere).
#   RR_G10_MERGE_LOOP: non-unrolled merge ks loop on the CM stages enc1..enc4 (enc4_p4 104624 -> 32232 bytes, etc.;
#     enc1 782 -> 754 us at 360, 1608 -> 1544 at 540).
#   RR_G10_PACK: pack the persistent AT/ML/rv state into binary16 pairs between K steps (exact same arithmetic/rounding;
#     helps only where it raises occupancy: enc2 256 -> 160 VGPR, dec1_0 256 -> 160, dec2_1 256 -> 160). D4R_RR_G10_PACK
#     overrides the stage list (space-separated names or "all"; empty disables). The relaxed build also packs enc1
#     (its longer f32 live ranges otherwise jump 160 -> 256 VGPR).
G10_MERGE_LOOP = {'enc1', 'enc2', 'enc3', 'enc4'}
G10_PACK = (set(os.environ.get('D4R_RR_G10_PACK',
                              'enc1 enc2 dec1_0 dec2_1' if G10_RELAXED else 'enc2 dec1_0 dec2_1').split())
            if GFX10 else set())


def phase_record_words(c, nh, nb, kind2, int8_on, wide=False):
    """Words per window record of the phased shaders: rr2_q8.comp SC_WIN (int8) or rr2_m.comp SC_WIN (exact)."""
    mt = c // 16
    if int8_on:
        words = nh * 512 + nh * 64 + 64 * (c // 4 + 1) + 64 + mt * 512 + nb * 512 + nb * 64
        if kind2:
            words += 64 * (c // 4 + 1) + 64 + mt * 512
        return words
    words = nh * 512 + mt * 256 + mt * 1024 + nb * 512
    if kind2:
        words += 16 * c * (2 if wide else 1)
    return words


# Arithmetic-neutral gfx10 codegen wins (P1LOOP/P1PVLOOP/WSTORE/MERGE_LOOP) are safe for exact and relaxed builds;
# PACK is enabled for both with the per-mode stage list above.
G10_INT8_GRP8 = set(os.environ.get('D4R_RR_G10_INT8_GRP8', '').split())
# Opt-in paired-branch MLP (rr2_q8.comp RR_G10_MLP_PAIR): pairs of MLP branches share one activation scale and
# concatenated up-projection weights (K=64) dequantise once per output tile; single-shader stages only (not phased).
G10_MLP_PAIR = set(os.environ.get('D4R_RR_G10_MLP_PAIR', '').split())
# Token-lane / scalar-SGPR-weight DP4A cores (rr2_q8.comp RR_G10_TOKL) for the C == 32 stages enc0 /
# dec0_0 / dec0_1: MLP branches, attention QK projection and (enc0) embedding branches. Bit-identical to the DPP8
# path for finite inputs and on the +Inf saturation path; on by default for the three stages, D4R_RR_G10_TOKL=""
# disables it (or name the stages / "all" / "1"). Stages using D4R_RR_G10_MLP_PAIR keep the pair DPP path.
G10_TOKL = set(os.environ.get('D4R_RR_G10_TOKL', 'enc0 dec0_0 dec0_1').split())
# The same token-lane QK projection and MLP cores for the C == 64 / 96 single-shader stages
# (D4R_RR_G10_TOKLW: stage names or "all"; empty disables; D4R_RR_G10_TOKLW_PARTS: "qk mlp" by default).
G10_TOKLW_STAGES = {'enc1', 'enc2', 'dec1_0', 'dec1_1', 'dec2_0', 'dec2_1'}
# Entries are "stage" (both parts) or "stage:part[+part]" (parts qk, mlp): on the C == 96 stages only the MLP pays
# (RX 6600 XT, 1280x720 -> 1080p: enc2 -10 us, dec2_0 -11, dec2_1 -7; their QK projection was slower), on C == 64
# both (enc1 -68 us, dec1_0 -56, dec1_1 -53).
G10_TOKLW = {}
for _e in os.environ.get('D4R_RR_G10_TOKLW', 'enc1 dec1_0 dec1_1 enc2:mlp dec2_0:mlp dec2_1:mlp').split():
    _st, _, _parts = _e.partition(':')
    G10_TOKLW[_st] = set(_parts.split('+')) if _parts else set(os.environ.get('D4R_RR_G10_TOKLW_PARTS', 'qk mlp').split())
# Register-pressure fixes (bit-identical; ACO drops a 4-wave workgroup straight from 6 to 4 waves per SIMD,
# and so to 256 registers, once the pre-scheduling demand passes 160):
#   RR_G10_RV_OPAQUE: r (and KIND 2's x) kept as packed binary16 pairs through the MLP / attention (an opaque-zero XOR
#     stops NIR folding the later unpacks into the packs, which carried each half in a register of its own): enc2
#     256 -> 160 registers (829 -> 726 us at 1280x720 -> 1080p), dec2_1 160 -> 136 pre-scheduling, dec3_1 200 -> 168.
#   RR_G10_DFENCE: a subgroup barrier between the DPP MLP down projection's two hidden tiles (their operand loads no
#     longer all in flight): dec3_1 256 -> 160 registers, dec2_1 160 -> 128 (-12 / -9 us); the MLP phase shaders
#     69 -> 32 pre-scheduling.
# D4R_RR_G10_RV_OPAQUE / D4R_RR_G10_DFENCE: stage lists (names or "all"; empty disables). The defaults leave out the
# stages where either measured slower (RX 6600 XT, 3 interleaved runs at 640x360 and 1280x720 -> 1080p: opaque r on
# enc4 / enc5 / dec4_0 / dec4_1 / dec2_0 / dec0_*, the fence on dec4_1).
G10_RV_OPAQUE = set(os.environ.get('D4R_RR_G10_RV_OPAQUE', 'enc1 enc2 enc3 dec3_0 dec3_1 dec2_1 dec1_0 dec1_1').split())
G10_DFENCE = set(os.environ.get('D4R_RR_G10_DFENCE', 'enc1 enc2 enc3 enc4 enc5 dec4_0 dec3_0 dec3_1 dec2_0 dec2_1 dec1_0 '
                                                 'dec1_1 dec0_0 dec0_1').split())
# enc0's translated guide tail on N of the four-wave block's waves (int8 path only; bit-identical; 2 is faster).
G10_ENC0_TAIL_WAVES = os.environ.get('D4R_RR2_ENC0_TAIL_WAVES', '2')
# C == 32 WO_FOLD is on by default for the opt-in int8 path (fold Wv*Wo offline; near-neutral quality and
# ~3.7% network); D4R_RR_G10_INT8_WOFOLD overrides the list (empty disables). GRP8 (grouped-8 A scales) stays opt-in
# via D4R_RR_G10_INT8_GRP8 so its quality tradeoff is never silent (recipes in docs/rdna2-rr-preset-f.md).
# opt-in lossy: the stages whose attention keeps 16 of each head's 32 query/key directions (the rank-16
# part of Wqk, engine/rr/rr2_pack.py qk_low_rank; rr2_q8.comp RR_G10_QK16). On the AW2 clip enc0 dec0_0 dec0_1 cost
# 0.13 dB; the C 64 / 96 stages lose 0.5-2.8 dB and are not worth it.
# Opt-in: the C 32 token-lane MLP with whole branches per wave (rr2_q8.comp RR_G10_MLPSPLIT): no per-branch
# exchanges; only the f32 order of the branch sums changes
G10_MLPSPLIT = set(os.environ.get('D4R_RR_G10_MLPSPLIT', '').split()) if G10_INT8 else set()
# Opt-in lossy: binary16 attention / MLP sums (rr2_q8.comp RR_G10_ACC16), for register pressure
G10_ACC16 = set(os.environ.get('D4R_RR_G10_ACC16', '').split()) if G10_INT8 else set()
G10_QK16 = set(os.environ.get('D4R_RR_G10_QK16', '').split()) if G10_INT8 else set()
# Opt-in lossy: the lean form of the int8 model (docs/rdna2-speedups.md; the installer's F fast build on RDNA2): fewer
# operations around the same products (rr2_q8.comp RR_G10_LEAN), encoder 0's gather in the block's own shader
# (rr2_gather10.glsl) and a shorter output pass (rr_lean_post.py)
G10_LEAN = G10_INT8 and os.environ.get('D4R_RR_G10_LEAN') == '1'
if G10_LEAN and (G10_INT8_GRP8 or G10_MLP_PAIR):
    raise SystemExit('D4R_RR_G10_LEAN does not combine with D4R_RR_G10_INT8_GRP8 or D4R_RR_G10_MLP_PAIR')
# zero registers of their own for every product (rr_gfx10_int8.glsl RR_G10_VZERO): not where registers are short
G10_VZERO_OFF = {'enc0', 'enc5'}
G10_INT8_WOFOLD = set(os.environ.get('D4R_RR_G10_INT8_WOFOLD', 'enc0 dec0_0 dec0_1').split())
def C32_FOLD(stage): return stage in {'enc0', 'dec0_0', 'dec0_1'}
from rr2_arena import ARENA16, relayout  # noqa: E402  ("overlap": two stages in flight, engine/rr/rr2_arena.py)
def gfx11_defs(stage, allow_int8=True):
    int8_on = allow_int8 and G10_INT8 and ('all' in G10_INT8_STAGES or stage in G10_INT8_STAGES)
    pair_on = int8_on and ('all' in G10_MLP_PAIR or stage in G10_MLP_PAIR)
    if pair_on and stage in PHASED:
        raise SystemExit(f'{stage}: D4R_RR_G10_MLP_PAIR is only for stages without phased shaders')
    tokl_on = (int8_on and not pair_on and stage in {'enc0', 'dec0_0', 'dec0_1'} and
               ('all' in G10_TOKL or '1' in G10_TOKL or stage in G10_TOKL))
    # The C 64 / 96 single-shader stages (rr2_q8.comp RR_TOKLW_QK / RR_TOKLW_MLP)
    toklw_parts = G10_TOKLW.get(stage, G10_TOKLW.get('all', set()))
    toklw_on = int8_on and not pair_on and stage in G10_TOKLW_STAGES and bool(toklw_parts)
    return GFX11_DEFS + (['-DRR_G11_WIDE'] if GFX11 and stage in GFX11_WIDE else []) + \
        (['-DRR2_G11_1W'] if GFX11 and stage in GFX11_1W else []) + \
        (['-DRR_G11_CODES'] if GFX11 and stage in GFX11_CODES else []) + \
        (['-DRR_G11_CODE1'] if GFX11 and stage in GFX11_CODE1 else []) + \
        (['-DRR_G11_WIDE_XT'] if GFX11 and stage in GFX11_WIDE_XT and not int8_on else []) + \
        (['-DRR_G11_WIDE_KVS'] if GFX11 and stage in GFX11_WIDE_KVS and not int8_on else []) + \
        (['-DRR_G11_XT_HOIST'] if GFX11 and stage in GFX11_XT_HOIST else []) + \
        (['-DRR_G11_XA_SHUFFLE'] if GFX11 and stage in GFX11_XA_SHUFFLE else []) + \
        (['-DRR_G11_QKV_ROLLED'] if GFX11 and os.environ.get('D4R_RR_G11_QKV_ROLLED') == '1' else []) + \
        ([f'-DRR_G11_KPAD={os.environ["D4R_RR_G11_KPAD"]}'] if GFX11 and os.environ.get('D4R_RR_G11_KPAD') else []) + \
        ([f'-DRR_G11_VPAD={os.environ["D4R_RR_G11_VPAD"]}'] if GFX11 and os.environ.get('D4R_RR_G11_VPAD') else []) + \
        (['-DRR2_QK16'] if stage in QK16 else []) + \
        (['-DRR2_QKTRI'] if stage in QKTRI else []) + \
        (['-DRR2_VO'] if stage in VO else []) + \
        (['-DRR2_CUBIC_ALU'] if CUBIC_ALU and stage != 'dec1_0' else []) + \
        (['-DRR2_NO_SOFTMAX_DIV'] if NO_SOFTMAX_DIV else []) + \
        (['-DRR2_KMERGE'] if ULTRA and stage in KMERGE else []) + \
        (['-DRR_G10_P1LOOP', '-DRR_G10_P1PVLOOP', '-DRR_G10_WSTORE'] if GFX10 else []) + \
        (['-DRR_G10_MERGE_LOOP'] if GFX10 and stage in G10_MERGE_LOOP else []) + \
        (['-DRR_RELAXED=2'] if G10_RELAX_LEVEL >= 2 else []) + \
        (['-DRR_G10_DP4A'] if G10_DP4A else []) + \
        (['-DRR_G10_INT8'] if int8_on else []) + \
        (['-DRR_G10_MLP_PAIR'] if pair_on else []) + \
        (['-DRR_G10_TOKL'] if tokl_on or toklw_on else []) + \
        ([f'-DRR_G10_TOKLW_NO{p.upper()}' for p in ('qk', 'mlp') if p not in toklw_parts] if toklw_on else []) + \
        (['-DRR_G10_RV_OPAQUE'] if int8_on and ('all' in G10_RV_OPAQUE or stage in G10_RV_OPAQUE) else []) + \
        (['-DRR_G10_DFENCE'] if int8_on and ('all' in G10_DFENCE or stage in G10_DFENCE) else []) + \
        (['-DRR_G10_LEAN'] if G10_LEAN and int8_on else []) + \
        ([f'-DOPT_{name.upper()}' for name, stages in G10_OPT.items()
          if (not stages or stage in stages) and (name != 'head' or stage not in PHASED)] if G10_LEAN and int8_on else []) + \
        ([f'-DOPT_ARENA16={ARENA16}'] if 'overlap' in G10_OPT and G10_LEAN and int8_on else []) + \
        ([f'-DXG={G10_MLP_GROUP[stage]}'] if G10_LEAN and int8_on and stage in G10_MLP_GROUP else []) + \
        (['-DRR_G10_VZERO'] if G10_LEAN and int8_on and stage not in G10_VZERO_OFF else []) + \
        (['-DRR_G10_GRP8'] if int8_on and ('all' in G10_INT8_GRP8 or stage in G10_INT8_GRP8) else []) + \
        (['-DRR_G10_QK16'] if int8_on and stage in G10_QK16 else []) + \
        (['-DRR_G10_ACC16'] if int8_on and stage in G10_ACC16 else []) + \
        (['-DRR_G10_MLPSPLIT'] if int8_on and stage in G10_MLPSPLIT else []) + \
        (['-DRR_G10_WO_FOLD'] if int8_on and C32_FOLD(stage) and ('all' in G10_INT8_WOFOLD or stage in G10_INT8_WOFOLD) else []) + \
        (['-DRR_G10_PACK'] if GFX10 and not int8_on and ('all' in G10_PACK or stage in G10_PACK) else [])
RELAXED = int(os.environ.get('D4R_RR_RELAXED', ('2' if ULTRA else '0') if GFX11 else '3') or 0)
_pack = FAST_ANY or LAYOUT or (RELAXED >= 3 and not GFX11 and sys.platform != 'win32')
for _name in ('D4R_RR2_XF12', 'D4R_RR2_BANDS'):   # for gen_rr2_enc0.py and rr2_pack.py: 1, or not set
    if _pack and os.environ.get(_name, '1') != '0':
        os.environ[_name] = '1'
    else:
        os.environ.pop(_name, None)
if 'D4R_RR2_BANDS' in os.environ:
    BANDS = int(os.environ.get('D4R_RR2_BANDS_N', '4'))
# the stages that have a one-wave shader for level 3 (engine/rr/rr2_w.comp: byte-identical to rr2_m.comp there, faster)
ONE_WAVE = {'dec0_0'} if (sys.platform == 'win32' and os.environ.get('D4R_RR2_ONE_WAVE_ENC0') != '1') else {'dec0_0', 'enc0'}
RELAX_DEFS = ([f'-DRR_RELAXED={min(RELAXED, 2)}'] if RELAXED else []) + (['-DRR_NATIVE'] if RELAXED >= 3 else [])
# ... and the normals' filtered fetch of encoder 0 (argument 528) rounded to 16-bit steps, as an NVIDIA card returns it
SNORM16 = {'enc0': [528]} if FUSE_DEFS else {}
NETWORK = ['enc0', 'enc1', 'enc2', 'enc3', 'enc4', 'enc5'] + [f'dec{n}_{k}' for n in (4, 3, 2, 1, 0) for k in (0, 1)]
STAGES = NETWORK + ['post', 'down', 'pooled']
KERNEL = {s: f'rr2_{s}_kernel' for s in NETWORK[:6]}
KERNEL.update({f'dec{n}_{k}': f'rr2_dec{n}_kernel_{k}' for n in range(5) for k in (0, 1)})
KERNEL.update(post='rr2_post_kernel', down='rr2_downsample_kernel_static_hdr_no_transparency',
              pooled='rr2_pooled_history2_kernel')
BLOCK = {'enc0': '32,1,1', 'enc1': '32,1,1', 'enc2': '32,1,4', 'enc3': '32,1,4', 'enc4': '32,1,8', 'enc5': '32,1,8',
         'post': '16,16,1', 'down': '16,16,1', 'pooled': '16,16,1'}
for n, b in ((4, '32,1,8'), (3, '32,1,4'), (2, '32,1,4'), (1, '32,1,2'), (0, '32,1,1')):
    BLOCK[f'dec{n}_0'] = BLOCK[f'dec{n}_1'] = b
# pointer arguments that are neither the weights (24) nor the plane arena: the exposure values (16 bytes), encoder
# 0's second table, and the output passes' progress counters (the runtime leaves those pointers null)
BUFFERS = {'enc0': [104, 256], 'post': [16, 256, 264], 'down': [72, 168, 176]}
# surfaces whose image format is not the store's own guess. The two pooled histories are UNORM 10:10:10:2 arrays for
# NVIDIA; the reference this engine is checked against (ZLUDA) backs them with RGBA32F, and so does the engine.
NATIVE = ['enc1', 'enc2', 'enc3', 'enc4', 'enc5', 'dec4_0', 'dec4_1', 'dec3_0', 'dec3_1', 'dec2_0', 'dec2_1', 'dec1_0',
          'dec1_1', 'dec0_0']
# The stages with a shader for a 64-lane wave (RDNA4, D4R_RR_RELAXED=3), its source and defines: <stage>_w64.spv next to
# the 32-lane one, with a "wave64" line in rr.txt. runtime_rr2.inc runs it on RADV, whose lane order it is written for
# (byte-identical images; RX 9070 XT, 1920x1080 -> 3840x2160: network 5.23 -> 4.76 ms). The other stages are as fast or
# faster with the 32-lane shader. The builds for Windows have no use for them; D4R_RR2_WAVE64=1 / 0 forces either.
WAVE64 = ({s: ('rr2_x.comp', []) for s in os.environ.get('D4R_RR2_WAVE64_NATIVE', 'enc1 enc2 enc3 dec3_0 dec3_1 dec2_0 dec2_1 dec1_0 dec1_1').split()} |
          {'dec0_0': ('rr2_w.comp', ['-DRR2_WAVE64', '-DRR2_TILE'])} |
          {s: ('rr2_w.comp', None) for s in os.environ.get('D4R_RR2_WAVE64_HYBRID', 'enc0 dec0_1').split()})   # (gen_rr2_enc0.py --wave64)
if RELAXED < 3 or GFX11 or FUSE_DEFS or os.environ.get('D4R_RR_MIX') == '1' or \
        os.environ.get('D4R_RR2_WAVE64', '0' if sys.platform == 'win32' else '1') != '1':
    WAVE64 = {}
# ... with the activation and the softmax in f32 and the symmetric score tiles computed once (w64_math.glsl, rr2_x.comp and
# rr2_w.comp RR2_LEAN); D4R_RR2_LEAN=0: the arithmetic of the 32-lane shaders, byte-identical to them
LEAN_DEFS = ['-DRR2_LEAN'] if os.environ.get('D4R_RR2_LEAN', '1') != '0' else []
# and a shader per network stage that waits for the previous stage's windows itself instead of behind a barrier
# (rr2_flow.glsl), "chain STAGE SHADER.spv SUBGROUP WORD" in rr.txt, and the output filter and downsampler in turns;
# D4R_RR2_CHAIN=0: none
CHAIN = os.environ.get('D4R_RR2_CHAIN', '1') == '1' and bool(WAVE64) and bool(LEAN_DEFS)
# The Windows build's D3D12 shaders for a 64-lane wave (d3d12/rr2_w.hlsl, rr2_x.hlsl and rr2_d.hlsl, which compile_rr_dxil.py
# compiles): their stages' weights and headers as the Linux default's, but with no folded projection, in
# native-work/<stage>/w64 next to the ones that the other shaders and the exact D3D12 build read.
# D4R_RR2_D3D12_WAVE64=0: none, all stages translated
D3D12_WAVE64 = ('enc0 enc1 enc2 enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1 dec2_0 dec2_1 dec1_0 dec1_1 dec0_0 dec0_1').split() if (
    sys.platform == 'win32' and RELAXED >= 3 and not GFX11 and not FAST_ANY and not FUSE_DEFS and not WAVE64 and
    os.environ.get('D4R_RR_MIX') != '1' and os.environ.get('D4R_RR2_D3D12_WAVE64', '1') != '0') else []


# D4R_RR2_FOLDFIT: rr/rr2_fold_fit.py's output, the 32-channel stages' queries and keys in 16 directions, for these shaders only
D3D12_FOLDFIT = os.environ.pop('D4R_RR2_FOLDFIT', '')


def pack_d3d12_wave64(stage, dll, work):
    if stage not in D3D12_WAVE64:
        return
    (work / 'w64').mkdir(exist_ok=True)
    subprocess.run([sys.executable, str(HERE / 'rr' / 'rr2_pack.py'), stage, dll, str(work / 'w64' / 'weights.bin'),
                    str(work / 'w64' / 'rr2_stage.h')], check=True, stdout=subprocess.DEVNULL,
                   env={**os.environ, 'D4R_RR_WAVE64': '1', 'D4R_RR2_FOLD': '0',
                        'D4R_RR2_XF12': '1', 'D4R_RR2_BANDS': '1', 'D4R_RR2_FOLDFIT': D3D12_FOLDFIT})
# the native downsampler (rr2_down_opt.comp) instead of the translated one
NATIVE_DOWN = RELAXED >= 3 and not GFX11 and sys.platform != 'win32' and os.environ.get('D4R_RR2_NATIVE_DOWN', '1') != '0'
# ... and, with the lean arithmetic, the native output filter and downsampler for a 64-lane wave (rr2_post64.comp,
# rr2_down64.comp)
NATIVE_POST = NATIVE_DOWN and bool(WAVE64) and bool(LEAN_DEFS) and os.environ.get('D4R_RR2_NATIVE_POST', '1') != '0'
# the bindings it was written for (with others, e.g. D4R_RR2_POOLED=rgba32f, the translated filter stays)
POST_BINDINGS = ('binding = 3) uniform sampler2D T24;', 'binding = 4) uniform sampler2D T32;', 'binding = 5) uniform sampler2D T40;',
                 'binding = 6) uniform sampler2D T48;', 'binding = 7) uniform sampler2D T56;', 'binding = 8) uniform sampler2D T64;',
                 'binding = 9) uniform sampler2D T72;', 'binding = 10, rgba16f) uniform writeonly image2D S96;',
                 'binding = 11, rgb10_a2) uniform writeonly image2D S120;', 'binding = 12, std430) buffer XBuf16 ')
# The deep stages that can also run split over several workgroups per window (rr2_m.comp RR2_PHASE 1 - 4, KIND 0 and 3):
# <stage>_p1.spv ... _p4.spv and a "phases" line in rr.txt; the runtime uses them for a stage with fewer windows than
# the GPU has compute units (enc5 at 1280x720) and the single shader otherwise. D4R_RR2_PHASES=0 builds none.
PHASED = [] if os.environ.get('D4R_RR2_PHASES') == '0' else os.environ.get('D4R_RR2_PHASED', 'enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1').split()
# --particles: the downsample kernel with the particle layer
KERNEL['downp'] = 'rr2_downsample_kernel_static_hdr'
BLOCK['downp'] = '16,16,1'
BUFFERS['downp'] = [72, 168, 176]
# with --native: the translation of the per-pixel code around the native block (engine/rr/gen_rr2_enc0.py);
# D4R_RR2_TAIL_WAVES: dec0_1's tail on that many of the four-wave block's waves (the one-wave block ignores it)
HYBRID = {'enc0': [], 'dec0_1': ['--dec0_1', '--tail-waves', os.environ.get('D4R_RR2_TAIL_WAVES', '2')]}
# windows per workgroup of the hybrid stages (gen_rr2_enc0.py --group; D4R_RR2_GROUP to experiment)
GROUP = int(os.environ.get('D4R_RR2_GROUP', '1'))
# The pooled histories as real UNORM 10:10:10:2 images (4 bytes a pixel; 0.1 ms faster at 4K, 70 MB less). The hardware's
# bilinear filter then rounds differently from the RGBA32F form ZLUDA backs them with (16 bytes a pixel):
# identical at 3x and 2x scaling, 44 - 51 dB on temporal frames at 1.5x (capFQ, 2026-10-13); on random-motion noise
# also at 2x (29 dB on the history frames, engine/rr/README.md). D4R_RR2_POOLED=rgba32f builds that reference form.
POOLED = os.environ.get('D4R_RR2_POOLED', 'rgb10_a2')
# With G10_LEAN: D4R_RR_G10_OPT="name name@stage,stage ..." (docs/rdna2-speedups.md): mlp, res, head, io, k2q8, sym, sch, tail, enc
# (rr2_q8.comp OPT_*) and post (rr2_post_opt.comp); io needs mlp, res, tail and enc need io. D4R_RR_G10_MLP_GROUP="stage:N ...": the MLP
# branches that share one hidden scale and its barriers (2 by default)
G10_OPT = {x.partition('@')[0]: [s for s in x.partition('@')[2].split(',') if s] for x in os.environ.get('D4R_RR_G10_OPT', '').split()}
G10_MLP_GROUP = dict(x.split(':') for x in os.environ.get('D4R_RR_G10_MLP_GROUP', '').split())
if unknown := set(G10_OPT) - {'mlp', 'res', 'head', 'io', 'k2q8', 'sym', 'sch', 'tail', 'enc', 'post', 'overlap', 'off', 'fsc', 'fp2', 'cal'}:
    raise SystemExit(f'D4R_RR_G10_OPT: unknown {sorted(unknown)}')
# D4R_RR_POST_3_2=1 (opt-in) also builds post32.spv from NVIDIA's rr2_post_kernel_3_2: the output filter NGX runs
# below 4/3 scaling (output/render < 4/3, DLAA and near-native). Default builds are unchanged (no post32 stage).
POST32 = os.environ.get('D4R_RR_POST_3_2') == '1'
SURFACES = {'dec0_1': {176: 'rgba8_snorm', 184: 'rgba8', 192: 'rgba8'}, 'post': {120: POOLED}, 'pooled': {8: POOLED}}
# D4R_RR2_UNGUARDED (on by default, D4R_RR_RELAXED=3 only; D4R_RR2_UNGUARDED=0 keeps the guards): the translated code
# (encoder 0's and decoder 0's per-pixel parts, the output passes) without its exactness guards: no `precise` registers, no
# opaque zero OR-ed into binary16 stores and conversions (ptx2rr.py --unguarded) and no NoContraction pass
# (spv_exact_convert.py) on those modules, so the driver may contract, fold and fuse there as it does in the relaxed
# native stages (engine/rr/README.md)
UNGUARDED = os.environ.get('D4R_RR2_UNGUARDED', '1' if RELAXED >= 3 or ULTRA else '0') == '1'
if UNGUARDED and RELAXED < (2 if GFX11 else 3):
    raise SystemExit('D4R_RR2_UNGUARDED=1 is for D4R_RR_RELAXED=3 (2 on gfx11)')
# decoder 0's second kernel on one wave (rr2_w.comp KIND 5, the translated tail on the same wave), which the
# D4R_RR2_UNGUARDED=1 build uses on Linux RADV: dec0_1 393 -> 374 us at 1280x720 -> 1440p, the same images. On
# Windows D3D12 (gfx1200), 1-wave dec0_1 compiles to V=192 / 40.6 KB (> 32 KB L0 I$, 76.5% I$ hit), while 4-wave
# rr2_m.comp (--tail-waves 2) compiles to V=76 (16w/SIMD) / 18.3 KB and is -95 us faster at 1440q (bit-exact inf dB).
# D4R_RR2_ONE_WAVE_DEC0_1=1 / 0 forces either.
_dec0_1_1w_default = '0' if sys.platform == 'win32' else ('1' if UNGUARDED else '0')
if os.environ.get('D4R_RR2_ONE_WAVE_DEC0_1', _dec0_1_1w_default) != '0' and RELAXED >= 3:
    ONE_WAVE.add('dec0_1')
# encoder 0's gather as a pass of its own, which pays with the four-wave block (one shader would run the gather on one
# wave of the four). With the one-wave block (level 3) the gather runs in the block's own shader and hands its
# features over in shared memory instead (rr2_w.comp RR2_XF_SHARED): no record in the arena, one dispatch less. Without
# the guards (D4R_RR2_UNGUARDED=1) the gather pass is faster again: encoder 0 650 -> 623 us at 1280x720 -> 1440p
# (2026-10-20; the guarded build is the same either way), so that build splits.
# D4R_RR2_SPLIT=1 / 0 forces the gather pass / the single shader.
SPLIT = os.environ.get('D4R_RR2_SPLIT', '0' if RELAXED >= 3 and 'enc0' in ONE_WAVE and not UNGUARDED else '1') != '0'
# D4R_RR_LLPC_SAT (on by default on Windows hosts, off elsewhere): the hybrid stages' <stage>_llpc.spv compiled with
# RR_LLPC_SAT, the FP8 conversions of f32 accumulators as a clamp and the plain conversion (engine/rr/rr_exact.glsl
# SAT8V), which LLPC compiles without a compare and a select per element: the same images, preset F 3.77 -> 3.53 ms
# at 720p -> 1440p on Vulkan (RX 9070 XT, 2026-11-05). A NaN accumulator gives +-448 instead of the NaN code.
LLPC_SAT = os.environ.get('D4R_RR_LLPC_SAT', '1' if os.name == 'nt' else '0') == '1'


def glsl(capped, args, spv):
    """glslangValidator -V ARGS -o SPV; an RDNA 3 model also keeps the preprocessed source beside it
    (SPV's stem + .preprocessed.comp), which compile_rr_dxil.py translates into the stage's D3D12 shader"""
    subprocess.run(capped + ['glslangValidator', '-V', '--target-env', 'vulkan1.3', *args, '-o', str(spv)],
                   check=True, stdout=subprocess.DEVNULL)
    if GFX11:
        # without the decoders' one-wave form (RR2_G11_1W: the same values and weights): AMD's D3D12 compiler crashes
        # on dec0_0's (26.10.1, RX 7700 XT); and without RADV_DEFS
        pre = subprocess.run(['glslangValidator', '-E', *[x for x in args if x not in ('-DRR2_G11_1W', '-DRR2_RADV', '-DRR2_TOKP')]], check=True,
                             capture_output=True, text=True).stdout
        Path(spv).with_name(Path(spv).stem + '.preprocessed.comp').write_text(pre, newline='\n')


# RDNA3: the weight files also carry the position copy of their A and B tiles (engine/rr/widen_weights.py --pos), which
# rr2_m.comp loads its weight operands from (RR2_WPOS: two 16-byte loads per operand, no register moves and no strided
# B loads; the same values). D4R_RR2_WPOS=0 builds without it
WPOS = GFX11 and os.environ.get('D4R_RR2_WPOS', '1' if LAYOUT else '0') != '0'
# ultra: the position copy holds the weights times 2^8 instead of 2^-8 (widen_weights.py --unscaled), so a weight
# product carries no scale and its accumulators need no 2^-16 / 2^16 multiplies (rr2_m.comp RR2_WU). D4R_RR2_WU=0: off
WU = ULTRA and WPOS and os.environ.get('D4R_RR2_WU', '1') != '0'
# RR2_RADV: rr2_m.comp's forms for RADV's compiler (stepped weight loads, operands put together in shared memory, weight
# addresses), the same values; RR2_TOKP: the arena's token words in the operands' byte order. Not on Windows hosts, and
# the D3D12 text (glsl() below) and d3dhip's stages (packaging/build_rr_hip.py, kernels/rr/build_vkhip_f.sh) go without
# both: exact and fast kernels meet there. D4R_RR2_RADV=0 / 1 forces either
RADV_DEFS = ['-DRR2_RADV', '-DRR2_TOKP'] if WPOS and os.environ.get('D4R_RR2_RADV', '0' if sys.platform == 'win32' else '1') != '0' else []


def widen(weights, header):
    """-DW_WIDE=<f16 element of the widened copy> after appending that copy to a native stage's weight file (RDNA3/RDNA2);
    with WPOS also the position copy (-DW_WPOS, -DRR2_WPOS)"""
    if not GFX11:
        return []
    if GFX10:
        offset = subprocess.run([sys.executable, str(HERE / 'rr' / 'widen_weights.py'), '--gfx10-header', str(header),
                                 str(weights)], check=True, stdout=subprocess.PIPE, text=True).stdout.strip()
        return [f'-DW_WIDE={offset}u']
    offsets = subprocess.run([sys.executable, str(HERE / 'rr' / 'widen_weights.py')] + (['--pos', str(header)] if WPOS else []) + (['--unscaled'] if WU else []) +
                             [str(weights)], check=True, stdout=subprocess.PIPE, text=True).stdout.split()
    return [f'-DW_WIDE={offsets[0]}u'] + ([f'-DW_WPOS={offsets[1]}u', f'-DW_FSC={offsets[2]}u', '-DRR2_WPOS', '-DRR2_ACT14'] if WPOS else []) + \
        (['-DRR2_WU'] if WU else []) + RADV_DEFS


def find_module(ptx_dir, kernel):
    for path in sorted(Path(ptx_dir).glob('*.ptx')):
        if f'.entry {kernel}(' in path.read_text(errors='replace'):
            return path
    raise FileNotFoundError(f'no PTX module with the entry {kernel} in {ptx_dir}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('capture', nargs='?')
    ap.add_argument('output', type=Path)
    ap.add_argument('--dll', help="build without a capture, from the user's nvngx_dlssd.dll 310.9")
    ap.add_argument('--ptx-dir', default=os.path.expanduser('~/.cache/d4r-rr-corpus-f'))
    ap.add_argument('--frame', type=int, default=2, help='which captured frame supplies the templates (1-based)')
    ap.add_argument('--particles', metavar='CAPTURE_DIR',
                    help='a capture taken with DLSSD.ColorBeforeParticles: adds the downsample kernel NGX runs then (downp)')
    ap.add_argument('--native', metavar='DLL', help='nvngx_dlssd.dll 310.9: build the native stages from its weights')
    a = ap.parse_args()
    if a.dll:
        if a.capture or a.particles:
            ap.error('--dll takes no capture')
        from rr2_templates import ARENA, aux_table, templates
        dll = Path(a.dll).read_bytes()
        blocks, aux = templates(dll), aux_table(dll)
        a.native = a.native or a.dll
        cap = None
    elif not a.capture:
        ap.error('a capture directory, or --dll')
    else:
        cap = Capture(a.capture)
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    capped = ['systemd-run', '--user', '--scope', '-q', '-p', 'MemoryMax=24G', '-p', 'MemorySwapMax=0']
    # each compiler job in a memory-capped scope where systemd provides one (D4R_NO_SCOPE=1: none)
    if os.environ.get('D4R_NO_SCOPE') == '1' or not shutil.which(capped[0]) or             subprocess.run(capped[:4] + ['true'], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL).returncode:
        capped = []
    lines = ['D4RR0002', 'preset 6'] + ([f'arithmetic {ARITH}'] if ARITH else [])
    pcap = Capture(a.particles) if a.particles else None
    for stage in STAGES + (['downp'] if pcap or a.dll else []):
        kernel = KERNEL[stage]
        network = stage in NETWORK
        if a.dll:
            launch = None
            if network and stage not in NATIVE and stage not in HYBRID:
                raise SystemExit(f'{stage}: no native stage, and its weights come from a capture')
        else:
            if stage == 'downp':
                cap = pcap
            launches = [l for l in cap.launches if l.kernel == kernel]
            per_frame = len(launches) // len([l for l in cap.launches if l.kernel == KERNEL['enc0']])
            launch = launches[(a.frame - 1) * per_frame]
        if a.native and stage in NATIVE:
            work = out / 'native-work' / stage
            work.mkdir(parents=True, exist_ok=True)
            weights = f'weights-{stage}m.bin'
            subprocess.run([sys.executable, str(HERE / 'rr' / 'rr2_pack.py'), stage, a.native, str(out / weights),
                            str(work / 'rr2_stage.h')], check=True, stdout=subprocess.DEVNULL,
                           env={**os.environ, 'D4R_RR_WAVE64': '1' if stage in WAVE64 else '0'})
            pack_d3d12_wave64(stage, a.native, work)
            wdef = widen(out / weights, work / 'rr2_stage.h')
            base_defs = ([] if G10_RELAX_LEVEL >= 2 else ['-DRR_EXACT_CONVERT']) + (['-DRR_MIX'] if os.environ.get('D4R_RR_MIX') == '1' else []) + FUSE_DEFS + RELAX_DEFS
            int8_on = G10_INT8 and ('all' in G10_INT8_STAGES or stage in G10_INT8_STAGES)
            defs = base_defs + gfx11_defs(stage) + wdef
            defs_exact = base_defs + gfx11_defs(stage, False) + wdef
            # the stage's compile, for kernels/rr/build_vkhip_f.sh (its HIP translation of this model's stages)
            phased = stage in PHASED and not (RELAXED >= 3 and stage in ONE_WAVE)
            kind2 = '#define KIND 2' in (work / 'rr2_stage.h').read_text()   # a decoder's first kernel: also phase 5, its input
            for phase in [0] + ([1, 2, 3, 4] + ([5] if kind2 else []) if phased else []):
                spv = out / (f'{stage}_m.spv' if phase == 0 else f'{stage}_p{phase}.spv')
                int8_on = G10_INT8 and ('all' in G10_INT8_STAGES or stage in G10_INT8_STAGES)
                use_int8 = int8_on
                src = 'rr2_q8.comp' if use_int8 else ('rr2_w.comp' if RELAXED >= 3 and stage in ONE_WAVE else 'rr2_m.comp')
                # RDNA2 int8 is opt-in; its phased shaders use the int8 record layout (rr2_q8.comp SC_*) and the same
                # weight image (q entries + original entries and W_WIDE unchanged for the exact guide heads).
                pdefs = defs if int8_on else defs_exact
                src_path = (RRSRC / src) if src == 'rr2_m.comp' else (HERE / 'rr' / src)
                glsl(capped, [*pdefs] + ([f'-DRR2_PHASE={phase}'] if phase else []) + [f'-I{work}', *RRINC, str(src_path)], spv)
                (work / 'defs.json').write_text(json.dumps({'defs': pdefs, 'include': RRINC, 'source': str(src_path)}))
                if RELAXED < 2 and G10_RELAX_LEVEL < 2:   # (the relaxed stages leave their conversions to the driver)
                    subprocess.run([sys.executable, str(HERE / 'rr' / 'spv_exact_convert.py'), str(spv)],
                                   check=True, stdout=subprocess.DEVNULL)
            if stage in WAVE64:   # before the stage's own line, for the runtime to know it when it creates the pipeline
                src, extra = WAVE64[stage]
                glsl(capped, [*defs, *extra, *LEAN_DEFS, f'-I{work}', *RRINC, str(HERE / 'rr' / src)], out / f'{stage}_w64.spv')
                lines.append(f'wave64 {stage} {stage}_w64.spv')
            if CHAIN:
                src, extra = WAVE64.get(stage, ('rr2_m.comp', None))
                glsl(capped, [*defs, *([*extra, *LEAN_DEFS] if extra is not None else []), '-DRR2_FLOW', '-DFLOW_ARG=28', f'-I{work}', *RRINC, str(HERE / 'rr' / src)], out / f'{stage}_c64.spv')
                lines.append(f'chain {stage} {stage}_c64.spv {64 if stage in WAVE64 else 32} 28')
            if launch is None:
                (out / f'{stage}.args').write_bytes(blocks[stage])
                ptrs = [ARENA[stage]]
            else:
                (out / f'{stage}.args').write_bytes(stage_params(launch, 24)[:len(launch.args)])
                arena = launch.arena_alloc
                unit = launch.allocs[arena][1] / 3152
                ptrs = [f'{p.offset}:{p.delta / unit:g}' for p in launch.pointers if p.alloc == arena and p.offset != 24]
            lines.append(f'stage {stage} {stage}_m.spv 32 {weights} {stage}.args - - - {",".join(ptrs)}')
            if phased:   # "phases STAGE P1 P2 P3 P4 HEADS BRANCHES WORDS": the shaders, the grid's parts and a window's record
                shape = dict(l.split()[1:3] for l in (work / 'rr2_stage.h').read_text().splitlines() if l.startswith('#define ') and len(l.split()) >= 3)
                c, nh, nb = (int(shape[k].rstrip('u')) for k in ('C', 'NH', 'NB'))
                words = phase_record_words(c, nh, nb, kind2, int8_on, '-DRR_G11_WIDE' in defs)
                lines.append(f'phases{"x" if kind2 else ""} {stage} ' + ' '.join(f'{stage}_p{k}.spv' for k in (1, 2, 3, 4)) +
                             f' {nh} {nb} {words}' + (f' {stage}_p5.spv' if kind2 else ''))
            print(f'{stage}: native (engine/rr/rr2_m.comp)' + (', also in four phases' if phased else '') +
                  (', also on a 64-lane wave' if stage in WAVE64 else ''))
            continue
        generated = out / f'{stage}.generated.comp'
        cmd = [sys.executable, str(HERE / 'rr' / 'ptx2rr.py'), str(find_module(a.ptx_dir, kernel)), kernel, str(generated),
               '--block', BLOCK[stage], '--weights-arg', '24' if network else '9999']
        cmd += [f'--buffer={off}' for off in BUFFERS.get(stage, [])]
        cmd += [f'--snorm16={off}' for off in SNORM16.get(stage, [])]
        cmd += [f'--surface={off}={fmt}' for off, fmt in SURFACES.get(stage, {}).items()]
        # the hybrid stages' and the output passes' modules go through spv_exact_convert.py, so their conversions need
        # only the lighter guard (ptx2rr.py --exact-convert), except in the opt-in RDNA2 int8 model whose output
        # passes are built unguarded (D4R_RR_GFX10_INT8=1)
        int8_out = stage in G10_INT8_OUTPUTS
        exact = ((bool(a.native) and stage in HYBRID) or not network) and not UNGUARDED and not int8_out
        cmd += ['--exact-convert'] if exact else ['--unguarded'] if (UNGUARDED or int8_out) else []
        subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
        info = json.loads(generated.with_suffix('.json').read_text())
        weights = '-'
        hybrid = a.native and stage in HYBRID
        if hybrid:
            work = out / 'native-work' / stage
            work.mkdir(parents=True, exist_ok=True)
            weights = f'weights-{stage}m.bin'
            subprocess.run([sys.executable, str(HERE / 'rr' / 'rr2_pack.py'), stage, a.native, str(out / weights),
                            str(work / 'rr2_stage.h')], check=True, stdout=subprocess.DEVNULL,
                           env={**os.environ, 'D4R_RR_WAVE64': '1' if stage in WAVE64 else '0'})
            pack_d3d12_wave64(stage, a.native, work)
            defs = ([] if G10_RELAX_LEVEL >= 2 else ['-DRR_EXACT_CONVERT']) + (['-DRR_MIX'] if os.environ.get('D4R_RR_MIX') == '1' else []) + FUSE_DEFS + RELAX_DEFS + gfx11_defs(stage) + widen(out / weights, work / 'rr2_stage.h')
            int8_on = G10_INT8 and ('all' in G10_INT8_STAGES or stage in G10_INT8_STAGES)
            block_arg = ['--block', 'rr2_q8.comp'] if int8_on else []
            (work / 'defs.json').write_text(json.dumps({'defs': defs, 'include': RRINC,
                                                        'source': str(work / f'{stage}_m.comp')}))
            # encoder 0 in two passes (gen_rr2_enc0.py --split): its gather as the stage enc0g, whose records' place
            # (three ranges) is six words appended to the argument block
            split = stage == 'enc0' and SPLIT and GROUP == 1
            n_args = len(blocks[stage]) if launch is None else len(launch.args)
            how = ['--split', 'block', '--xf-word', str((n_args + 7) // 8 * 2)] if split else ['--group', str(GROUP)]
            gather = split and G10_LEAN and int8_on     # the gather in the block's own shader: no first pass
            if split and not gather:
                subprocess.run([sys.executable, str(HERE / 'rr' / 'gen_rr2_enc0.py'), str(find_module(a.ptx_dir, kernel)),
                                str(generated), str(work / 'enc0_g.comp'), '--split', 'gather', *how[2:], *block_arg],
                               check=True, stdout=subprocess.DEVNULL)
                glsl(capped, [*defs, f'-I{work}', *RRINC, str(work / 'enc0_g.comp')], out / 'enc0g.spv')
                if not UNGUARDED and G10_RELAX_LEVEL < 2:
                    subprocess.run([sys.executable, str(HERE / 'rr' / 'spv_exact_convert.py'), str(out / 'enc0g.spv')],
                                   check=True, stdout=subprocess.DEVNULL)
                record = int((work / 'enc0_g.record').read_text())
            hybrid_args = HYBRID[stage]
            if stage == 'enc0' and int8_on and G10_ENC0_TAIL_WAVES != '1':
                hybrid_args = ['--tail-waves', G10_ENC0_TAIL_WAVES] + (['--gather', 'rr2_gather10.glsl'] if gather else [])
            if RELAXED >= 3 and stage in ONE_WAVE and (split or GROUP == 1):
                how = how + ['--one-wave']
                if stage == 'dec0_1':   # the tail runs on the block's one wave
                    hybrid_args = ['--dec0_1', '--tail-waves', '1']
            subprocess.run([sys.executable, str(HERE / 'rr' / 'gen_rr2_enc0.py'), str(find_module(a.ptx_dir, kernel)),
                            str(generated), str(work / f'{stage}_m.comp'), *hybrid_args, *how, *block_arg],
                           check=True, stdout=subprocess.DEVNULL)
            glsl(capped, [*defs, f'-I{work}', *RRINC, str(work / f'{stage}_m.comp')], out / f'{stage}.spv')
            if stage in WAVE64 and '--one-wave' in how:
                subprocess.run([sys.executable, str(HERE / 'rr' / 'gen_rr2_enc0.py'), str(find_module(a.ptx_dir, kernel)),
                                str(generated), str(work / f'{stage}_x.comp'), *hybrid_args, *how, '--wave64'],
                               check=True, stdout=subprocess.DEVNULL)
                glsl(capped, [*defs, *LEAN_DEFS, f'-I{work}', *RRINC, str(work / f'{stage}_x.comp')], out / f'{stage}_w64.spv')
                # and with the code around the block written for the same wave (rr2_gather64.glsl, rr2_tail64.glsl): encoder 0
                # then needs no gather pass
                merged = (split or stage == 'dec0_1') and LEAN_DEFS and os.environ.get('D4R_RR2_MERGED', '1') != '0'
                if merged:
                    subprocess.run([sys.executable, str(HERE / 'rr' / 'gen_rr2_enc0.py'), str(find_module(a.ptx_dir, kernel)),
                                    str(generated), str(work / f'{stage}_a.comp'), '--one-wave', '--merged',
                                    *(['--dec0_1'] if stage == 'dec0_1' else [])], check=True, stdout=subprocess.DEVNULL)
                    glsl(capped, [*defs, *LEAN_DEFS, f'-I{work}', *RRINC, str(work / f'{stage}_a.comp')], out / f'{stage}_a64.spv')
                    if CHAIN:   # (the words after the arguments and, in encoder 0's block, the six of its gather pass)
                        flow_arg = (n_args + 7) // 8 * 2 + 6
                        glsl(capped, [*defs, *LEAN_DEFS, '-DRR2_FLOW', f'-DFLOW_ARG={flow_arg}', f'-I{work}', *RRINC, str(work / f'{stage}_a.comp')], out / f'{stage}_c64.spv')
                        lines.append(f'chain {stage} {stage}_c64.spv 64 {flow_arg}')
                lines.append(f'wave64 {stage} {stage}_w64.spv' + (f' {stage}_a64.spv' if merged else ''))
            if not UNGUARDED and G10_RELAX_LEVEL < 2 and not gather:   # (rr2_gather10.glsl does not rely on exact conversions)
                subprocess.run([sys.executable, str(HERE / 'rr' / 'spv_exact_convert.py'), str(out / f'{stage}.spv')],
                               check=True, stdout=subprocess.DEVNULL)
        else:
            # the RDNA2 int8 model's and the default RDNA4 one's downsampler is the native GLSL equivalent (the same
            # images; RX 9070 XT, 1920x1080 -> 3840x2160: the output passes 1.28 -> 1.14 ms); the generated json above
            # still supplies the argument/surface/buffer metadata and the manifest line stays the ptx2rr.py one
            src = generated
            if stage == 'down' and (G10_INT8 or NATIVE_DOWN):
                src = HERE / 'rr' / ('rr2_down64.comp' if NATIVE_POST else 'rr2_down_opt.comp')
            if stage == 'post' and NATIVE_POST:
                text = generated.read_text()
                if 'S120, int' in text and all(b in text for b in POST_BINDINGS):
                    src = HERE / 'rr' / 'rr2_post64.comp'
                else:
                    print('compile_rr2.py: the output filter has other bindings than rr2_post64.comp; keeping the translated one',
                          file=sys.stderr)
            if stage == 'post' and G10_LEAN:
                from rr_lean_post import lean_post
                src = out / 'post.lean.comp'
                src.write_text(lean_post(generated.read_text()))
                if 'post' in G10_OPT:
                    src = HERE / 'rr' / 'rr2_post_opt.comp'
            glsl(capped, [*GFX11_DEFS, str(src)], out / f'{stage}.spv')
            if exact:
                subprocess.run([sys.executable, str(HERE / 'rr' / 'spv_exact_convert.py'), str(out / f'{stage}.spv')],
                               check=True, stdout=subprocess.DEVNULL)
        if hybrid:
            # AMD's own Windows driver (LLPC) crashes compiling these two shaders (the translated code around the
            # native block: a null read in the driver's compiler, engine/rr/README.md). SPIRV-Tools' -O on the same
            # module compiles there and reproduces the images (54.9 dB against the DXIL reference), so the model
            # carries <stage>_llpc.spv as well; runtime_rr2.inc loads it only on that driver.
            opt = os.environ.get('D4R_SPIRV_OPT') or shutil.which('spirv-opt') or shutil.which('spirv-opt.exe')
            if GFX11:
                pass   # AMD's Windows driver has no RDNA3 route here
            elif opt:
                src = out / f'{stage}.spv'
                if LLPC_SAT:   # the same shader with LLPC's form of the FP8 conversions (LLPC_SAT above)
                    src = work / f'{stage}_llpc_sat.spv'
                    subprocess.run(capped + ['glslangValidator', '-V', '--target-env', 'vulkan1.3', *defs, '-DRR_LLPC_SAT',
                                             f'-I{work}', *RRINC, str(work / f'{stage}_m.comp'), '-o', str(src)],
                                   check=True, stdout=subprocess.DEVNULL)
                    if not UNGUARDED and G10_RELAX_LEVEL < 2:
                        subprocess.run([sys.executable, str(HERE / 'rr' / 'spv_exact_convert.py'), str(src)],
                                       check=True, stdout=subprocess.DEVNULL)
                subprocess.run([opt, '-O', str(src), '-o', str(out / f'{stage}_llpc.spv')],
                               check=True, stdout=subprocess.DEVNULL)
                print(f'{stage}: {stage}_llpc.spv (for AMD\'s Windows driver)')
            else:
                print(f'{stage}: no spirv-opt: AMD\'s Windows driver cannot compile this stage (D4R_SPIRV_OPT)')
        elif network:
            weights = f'weights-{stage}.bin'
            (out / weights).write_bytes(launch.weights_at(24))
        elif generated.with_suffix('.globals.bin').exists():
            weights = f'weights-{stage}.bin'
            (out / weights).write_bytes(generated.with_suffix('.globals.bin').read_bytes())
        if stage == 'enc0':
            (out / 'enc0-aux.bin').write_bytes(aux if launch is None else launch.pre(launch.pointer(104).alloc))
        args = blocks[stage] if launch is None else stage_params(launch, 24 if network else 9999)[:len(launch.args)]
        if hybrid and split:
            args = args + bytes(-len(args) % 8) + bytes(24)   # the gather records' three ranges (the runtime's)
        (out / f'{stage}.args').write_bytes(args)
        if CHAIN and stage in ('post', 'down') and not network and src.name in ('rr2_post64.comp', 'rr2_down64.comp'):
            # the two in turns, without a barrier (../rows64.glsl); the word after the arguments: the rows' counters
            glsl(capped, [f'-DROWS_ARG={(len(args) + 3) // 4}', str(src)], out / f'{stage}_c64.spv')
            lines.append(f'chain {stage} {stage}_c64.spv 64 {(len(args) + 3) // 4}')
        # the stage's arena regions, in units of 1/3152 of NGX's arena (W0 * H0 / 32 bytes: the regions scale with it)
        if launch is None:
            ptrs = [ARENA[stage]] if network else []
        else:
            arena = launch.arena_alloc
            unit = launch.allocs[arena][1] / 3152 if arena is not None else 1
            ptrs = [f'{p.offset}:{p.delta / unit:g}' for p in launch.pointers
                    if p.alloc == arena and p.offset not in BUFFERS.get(stage, []) and not (network and p.offset == 24)]
        if not network:
            ptrs = []   # the output passes' regions are the runtime's own
        tex = ','.join(map(str, info['textures'])) or '-'
        surf = ','.join(f'{off}:{fmt}' for off, fmt in info['surfaces']) or '-'
        buf = ','.join(map(str, info['buffers'])) or '-'
        # the output passes have no 32-lane matrix products: 64-wide waves (their warp-level shuffles address the
        # lane's own half, engine/rr/ptx2rr.py)
        wave = 32 if network or (stage == 'post' and G10_LEAN) else 64
        lines.append(f'stage {stage} {stage}.spv {wave} {weights} {stage}.args {tex} {surf} {buf} {",".join(ptrs) or "-"}' +
                     (f' x{GROUP}' if hybrid and GROUP > 1 else '') +   # windows per workgroup (engine/rr/gen_rr2_enc0.py)
                     (f' b{BANDS}' if hybrid and split and BANDS else ''))
        if hybrid and split and not gather:   # the same block, bindings and regions; "rN": N words per window record, "s3": in three ranges
            lines.append(f'stage enc0g enc0g.spv 32 - {stage}.args {tex} {surf} {buf} {",".join(ptrs) or "-"} r{record} s3' +
                         (f' b{BANDS}' if BANDS else ''))
        print(f'{stage}: {kernel}, {len(args)} argument bytes' + (' (native block)' if hybrid else ''))
    if POST32:
        # Optional rr2_post_kernel_3_2 stage (post32): same argument block, textures, surfaces and weight table as
        # post; its 15x27 shared cache covers output/render < 4/3 (render/internal up to 0.75: DLAA and near-native).
        kernel = 'rr2_post_kernel_3_2'
        generated = out / 'post32.generated.comp'
        int8_out = 'post' in G10_INT8_OUTPUTS
        exact = not UNGUARDED and not int8_out
        cmd = [sys.executable, str(HERE / 'rr' / 'ptx2rr.py'), str(find_module(a.ptx_dir, kernel)), kernel,
               str(generated), '--block', '16,16,1', '--weights-arg', '9999',
               '--buffer=16', '--buffer=256', '--buffer=264',
               '--surface=96=rgba16f', f'--surface=120={POOLED}']
        cmd += ['--exact-convert'] if exact else ['--unguarded'] if (UNGUARDED or int8_out) else []
        subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
        info = json.loads(generated.with_suffix('.json').read_text())
        subprocess.run(capped + ['glslangValidator', '-V', '--target-env', 'vulkan1.3', *GFX11_DEFS, str(generated),
                                 '-o', str(out / 'post32.spv')], check=True, stdout=subprocess.DEVNULL)
        if exact:
            subprocess.run([sys.executable, str(HERE / 'rr' / 'spv_exact_convert.py'), str(out / 'post32.spv')],
                           check=True, stdout=subprocess.DEVNULL)
        shutil.copyfile(out / 'post.args', out / 'post32.args')
        shutil.copyfile(out / 'weights-post.bin', out / 'weights-post32.bin')
        tex = ','.join(map(str, info['textures'])) or '-'
        surf = ','.join(f'{off}:{fmt}' for off, fmt in info['surfaces']) or '-'
        buf = ','.join(map(str, info['buffers'])) or '-'
        lines.append(f'stage post32 post32.spv 64 weights-post32.bin post32.args {tex} {surf} {buf} -')
        print(f'post32: {kernel}, {(out / "post32.args").stat().st_size} argument bytes')
    for p in (0, 1, 2):
        subprocess.run(['glslangValidator', '-V', '--target-env', 'vulkan1.3', f'-DPASS={p}',
                        str(HERE / 'rr' / 'exposure_f.comp'), '-o', str(out / f'exposure_f{p}.spv')],
                       check=True, stdout=subprocess.DEVNULL)
        # the driver folds float(float16_t(x)) away unless the conversions are marked (engine/rr/spv_exact_convert.py):
        # the kernel truncates the exposure to binary16
        subprocess.run([sys.executable, str(HERE / 'rr' / 'spv_exact_convert.py'), str(out / f'exposure_f{p}.spv')],
                       check=True, stdout=subprocess.DEVNULL)
    if G10_LEAN:   # for the runtime (runtime.cpp Rdna2Tuning)
        words = ['light-barriers', 'short-tiles', 'skip-padding'] + (['token-scales'] if 'io' in G10_OPT else []) + (['overlap'] if 'overlap' in G10_OPT else [])
        if 'overlap' in G10_OPT:
            lines = relayout(lines)
        (out / 'rdna2.txt').write_text('\n'.join(['D4RRDNA2', *words]) + '\n', newline='\n')
    else:
        (out / 'rdna2.txt').unlink(missing_ok=True)
    (out / 'rr.txt').write_text('\n'.join(lines) + '\n', newline='\n')   # the runtimes read LF (Windows too)
    print(f'Ray Reconstruction preset F model in {out}')


if __name__ == '__main__':
    main()
