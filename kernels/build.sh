#!/usr/bin/env bash
# Builds the native replacements for DLSS kernels into one directory that ZLUDA serves them from
# (D4R_ZLUDA_NATIVE_DIR, or NativeKernelDirFast in d4r.ini). See docs/native-kernels.md.
#
# usage: kernels/build.sh [all|k|l|m|tex|rr|rrswin] [OUT_DIR] (default: all, kernels/out/native)
#
#   D4R_ROCM_DIR    ROCm installation with clang and the HIP device libraries (default /opt/rocm)
#   D4R_GPU_ARCH    target GPU (default gfx1101): an RDNA3 (gfx110x) or RDNA4 (gfx120x) target, where
#                   kernels/common/wmma_layout.h picks the WMMA register layout per target, or an RDNA2 (gfx103x)
#                   target: there only K's layers (software matrix products) and the texture kernels that
#                   need no WMMA (tex: K's natively translated hiluma output and input kernels) are built
#   D4R_NATIVE_FP8  1 (RDNA4 only): the variant for ZLUDA's native FP8 WMMA (d4r.ini [Kernels] NativeFp8):
#                   M's layers on FP8 WMMA with NVIDIA's e4m3 activations, texture tails matching ZLUDA's
#                   D4R_ZLUDA_WMMA_FP8_NATIVE lowering. K is the same in both variants.
#   D4R_L_GFX11    auto (default): native four-wave L enc0/dec0 on gfx1101 fast sets;
#                   0 keeps the original texture neural bodies; 1 opts in on other gfx11 targets.
#                   Uses scaled FP16 WMMA, never requires native FP8. Accuracy sets stay unchanged.
#   D4R_K_HALF     auto (default): preset K's layers of the vkhip sets (D4R_VKHIP_LAYERS) in the half-wave product
#                   layouts (k/pwin_half.h, k/pwin_deep.h), then tools/wmma_banks.py, on gfx1101 and Linux; the same
#                   output bytes. 0 keeps the earlier layer code; 1 opts in on other gfx11 targets and on Windows hosts.
#   D4R_SWIN_LEAN  auto (default): the M/L Swin layers of the vkhip sets (D4R_VKHIP_LAYERS) and preset L's two vkhip
#                   stages with fewer vector operations and streamed operands (m/swin_lean.h), then
#                   tools/wmma_banks.py, on gfx1101; the same output bytes. On Windows hosts only the Swin layers
#                   ("build.sh m" with D4R_VKHIP_LAYERS=1). 0 keeps the earlier code; 1 opts in elsewhere on gfx11. Fast
#                   sets only.
#   D4R_SWIN_TOKEN_GFX11  1: experimental RDNA3 token-major M/L Swin with exact quantization,
#                   f16 WMMA and register-only layout exchange; no native FP8 required.
#   D4R_ENC3_CONTENT_CACHE  1: validate every enc3 weight tile by its complete source bytes,
#                   skipping expansion/stores for unchanged content (still launches prep).
#   D4R_SWIN_CFLAGS  extra experimental Swin compiler flags, appended after per-target flags.
#   D4R_PWIN_CFLAGS  extra experimental preset K layer compiler flags, appended after per-target flags.
#   D4R_VKHIP_LAYERS  1: the network layers for an engine model's vkhip network only (compile_m.py / compile_k.py
#                   --hip): M/L Swin layers take TubeParams and chain to the next through completion flags
#                   (SWIN_DATAFLOW), plus f32 e4m3 encoding (SWIN_DIRECT_E4M3) and, on gfx12, op_sel f16 widening
#                   (SWIN_HI_OPSEL); preset K's layers chain likewise (PWIN_DATAFLOW; dec5 stays unchained, and enc0
#                   without D4R_K_HALF).
#                   Never for ZLUDA's native kernel set: NVIDIA's parameter blocks have no flag pointers.
#   D4R_WMMA_SOFT   1: RDNA2's software matrix products (kernels/common/wmma_layout.h) on an RDNA3 target, to
#                   validate and time the RDNA2 kernels on RDNA3 hardware (gfx103x targets always use them)
#   D4R_PREFER_ACCURACY  1: preserve FP8 quantization, per-MMA f16 rounding and denormal handling;
#                   build a separate set (default output: kernels/out/native/accuracy).
# Texture kernels (tex) are NVIDIA's PTX with parts replaced, so they additionally need:
#   D4R_DLSS_DLL    nvngx_dlss.dll 310.9.16 (its PTX is extracted into kernels/extracted/, never committed)
#   D4R_ZLUDA_EMIT  ZLUDA's d4r_emit (patches/zluda applied; `cargo build --release -p ptx --example d4r_emit`),
#                   which compiles PTX offline for D4R_GPU_ARCH (no GPU of that kind needed)
#   D4R_DLSS_PTX_DIR optional pre-extracted PTX directory for parallel per-target builds
#   D4R_KERNEL_JOBS kernels compiled at once (default: the CPU count, at most 8; each takes up to ~1.2 GB)
#   D4R_KERNEL_CACHE optional directory caching in_lds2reg.py's results (a pure function of its input, the same
#                   for every target), shared by concurrent builds; nothing is cached without it
# Ray Reconstruction (rr) additionally needs D4R_DLSSD_DLL (CUDA-capable
# nvngx_dlssd.dll); D4R_DLSSD_PTX_DIR may provide its pre-extracted modules.
set -euo pipefail
shopt -s extglob

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WHAT="${1:-all}"
ACCURACY="${D4R_PREFER_ACCURACY:-0}"
[[ "$ACCURACY" == 0 || "$ACCURACY" == 1 ]] || { echo "D4R_PREFER_ACCURACY must be 0 or 1" >&2; exit 2; }
DEFAULT_OUT="$HERE/out/native"
[[ "$ACCURACY" == 1 ]] && DEFAULT_OUT+="/accuracy"
OUT="$(realpath -m "${2:-$DEFAULT_OUT}")"
ROCM="${D4R_ROCM_DIR:-/opt/rocm}"
source "$HERE/../scripts/hip_windows_env.sh"
ARCH="${D4R_GPU_ARCH:-gfx1101}"
FP8="${D4R_NATIVE_FP8:-0}"
L11="${D4R_L_GFX11:-auto}"
case "$L11" in
    auto) L11=0; [[ "$ARCH" == gfx1101 && "$ACCURACY" == 0 ]] && L11=1 ;;
    0) ;;
    1) [[ "$ARCH" == gfx11* && "$ACCURACY" == 0 ]] || { echo 'D4R_L_GFX11=1 requires a gfx11 fast set' >&2; exit 2; } ;;
    *) echo 'D4R_L_GFX11 must be auto, 0 or 1' >&2; exit 2 ;;
esac
K_HALF="${D4R_K_HALF:-auto}"
case "$K_HALF" in
    auto|0) ;;
    1) [[ "$ARCH" == gfx11* && "${D4R_VKHIP_LAYERS:-0}" == 1 ]] ||
           { echo 'D4R_K_HALF=1 requires a gfx11 target and D4R_VKHIP_LAYERS=1' >&2; exit 2; } ;;
    *) echo 'D4R_K_HALF must be auto, 0 or 1' >&2; exit 2 ;;
esac
LEAN="${D4R_SWIN_LEAN:-auto}"
case "$LEAN" in
    auto|0) ;;
    1) [[ "$ARCH" == gfx11* && "$ACCURACY" == 0 ]] || { echo 'D4R_SWIN_LEAN=1 requires a gfx11 fast set' >&2; exit 2; } ;;
    *) echo 'D4R_SWIN_LEAN must be auto, 0 or 1' >&2; exit 2 ;;
esac
TOKEN11="${D4R_SWIN_TOKEN_GFX11:-0}"
[[ "$TOKEN11" == 0 || "$TOKEN11" == 1 ]] || { echo "D4R_SWIN_TOKEN_GFX11 must be 0 or 1" >&2; exit 2; }
if [[ "$TOKEN11" == 1 && "$ARCH" != gfx11* ]]; then
    echo "D4R_SWIN_TOKEN_GFX11 requires an RDNA3 target" >&2; exit 2
fi
if [[ "$TOKEN11" == 1 && "$ACCURACY" != 1 ]]; then
    echo "D4R_SWIN_TOKEN_GFX11 requires D4R_PREFER_ACCURACY=1 (exact intermediate quantization)" >&2; exit 2
fi
case "$ARCH" in
    gfx11[0-9][0-9]) [[ "$FP8" == 1 ]] && { echo "D4R_NATIVE_FP8 needs an RDNA4 (gfx12) target" >&2; exit 2; } ;;
    gfx12[0-9][0-9]) ;;
    # RDNA2: no WMMA; kernels/common/wmma_layout.h multiplies in software (D4R_WMMA_SOFT)
    gfx103[0-9]) [[ "$FP8" == 1 ]] && { echo "D4R_NATIVE_FP8 needs an RDNA4 (gfx12) target" >&2; exit 2; } ;;
    *) echo "unsupported D4R_GPU_ARCH $ARCH (RDNA2 gfx103x, RDNA3 gfx110x or RDNA4 gfx120x)" >&2; exit 2 ;;
esac
CLANG="$ROCM/lib/llvm/bin/clang++"
[[ -x "$CLANG" ]] || { echo "clang++ not found in $ROCM/lib/llvm/bin (set D4R_ROCM_DIR)" >&2; exit 2; }
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) WINDOWS_HOST=1 ;; *) WINDOWS_HOST=0 ;; esac
if [[ "$K_HALF" == auto ]]; then
    K_HALF=0
    [[ "$ARCH" == gfx1101 && "$WINDOWS_HOST" == 0 && "${D4R_VKHIP_LAYERS:-0}" == 1 && "${D4R_WMMA_SOFT:-0}" != 1 ]] && K_HALF=1
fi
if [[ "$LEAN" == auto ]]; then
    LEAN=0
    # Windows: the d3dhip layers of M and L (package_release_windows.sh), measured there; preset L's vkhip stages were not
    [[ "$ARCH" == gfx1101 && "$ACCURACY" == 0 && "${D4R_WMMA_SOFT:-0}" != 1 ]] &&
        [[ "$WINDOWS_HOST" == 0 || ( "$WHAT" == m && "${D4R_VKHIP_LAYERS:-0}" == 1 ) ]] && LEAN=1
fi
# ROCm keeps the device libraries in amdgcn/bitcode, AMD's Windows HIP SDK in lib/llvm/amdgcn/bitcode
DEVICE_LIBS="$ROCM/amdgcn/bitcode"
[[ -d "$DEVICE_LIBS" ]] || DEVICE_LIBS="$ROCM/lib/llvm/amdgcn/bitcode"
mkdir -p "$OUT"
case "$WHAT" in all|k|l|m|tex|rr|rrswin) ;; *) echo "unknown kernel family: $WHAT" >&2; exit 2 ;; esac
# RDNA2 has no WMMA instruction: M/L's Swin layers, their texture tails and Ray Reconstruction call it directly
RDNA2=0
if [[ "$ARCH" == gfx103* ]]; then
    RDNA2=1
    case "$WHAT" in m|l|rr|rrswin) echo "$WHAT kernels need WMMA, which RDNA2 ($ARCH) does not have" >&2; exit 2 ;; esac
fi
# Never certify a directory containing older fast binaries as an accuracy set.
if [[ "$ACCURACY" == 1 ]] && compgen -G "$OUT/*.hsaco" >/dev/null &&
    { [[ ! -f "$OUT/d4r-accuracy.txt" ]] || [[ "$(cat "$OUT/d4r-accuracy.txt")" != 1 ]]; }; then
    echo "accuracy kernels need an empty output directory or an existing accuracy set: $OUT" >&2
    exit 2
fi
rm -f "$OUT/d4r-accuracy.txt"

# register banks of the matrix products and delay hints (same instructions, proven register renaming) for the kernel
# "$OUT/$1.hsaco" from the assembly in directory $2; the compiler's own code object stays where the tool cannot run
renumber() {
    if python3 "$HERE/tools/wmma_banks.py" "$2"/*.s "$2/banks.S" >"$2/banks.log" 2>&1 &&
        "$CLANG" -x assembler -target amdgcn-amd-amdhsa -mcpu="$ARCH" -o "$2/banks.hsaco" "$2/banks.S"; then
        mv "$2/banks.hsaco" "$OUT/$1.hsaco"
    else
        echo "$1: tools/wmma_banks.py did not run, the compiler's registers stay (slower, same output)" >&2
        cat "$2/banks.log" >&2
        return 1
    fi
}

# HIP source -> raw code object (the kernel name inside matches the DLSS kernel it replaces)
build_hip() {
    local src="$1" extra="${2:-}" name
    name="$(basename "$src" .hip)${3:-}"   # $3: suffix of the output file (a variant of the same kernel)
    local tmp flags
    tmp="$(mktemp -d)"
    # per-kernel compiler flags from a "// d4r-build-flags: ..." line in the source. A line for the target
    # ("// d4r-build-flags-gfx1101:", or "// d4r-build-flags-gfx12:" for any gfx12 target) replaces it.
    flags="$(sed -n 's|^// d4r-build-flags: *||p' "$src")"
    for tag in "$ARCH" "${ARCH%??}"; do
        if grep -q "^// d4r-build-flags-$tag:" "$src"; then
            flags="$(sed -n "s|^// d4r-build-flags-$tag: *||p" "$src")"
            break
        fi
    done
    # Windows hosts (Git Bash / MSYS2) only, fast set only: kernels/windows-flags.txt can replace a kernel's flags for
    # a target, tuned for AMD's Windows HIP runtime and Vulkan driver. Linux builds never read it.
    case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
        if [[ "$ACCURACY" == 0 && -f "$HERE/windows-flags.txt" ]]; then
            local line
            for tag in "$ARCH" "${ARCH%??}"; do
                # by the kernel's name, so that a variant (dec0's _h32) takes its kernel's line
                line="$(awk -v t="$tag" -v n="$(basename "$src" .hip)" '$1 == t && $2 == n { sub(/^[^ ]+ +[^ ]+ */, ""); print; exit }' \
                    "$HERE/windows-flags.txt" | tr -d '\r')"
                if [[ -n "$line" ]]; then flags="$line"; break; fi
            done
        fi
        ;;
    esac
    [[ "$ACCURACY" == 1 ]] && extra+=" -DD4R_ACCURACY"
    [[ "${D4R_WMMA_SOFT:-0}" == 1 ]] && extra+=" -DD4R_WMMA_SOFT"
    # D4R_K_HALF: a "d4r-build-flags-half:" line (fast sets) or a "d4r-build-flags-half-accuracy:" line opts a kernel in
    local half="half"
    [[ "$ACCURACY" == 1 ]] && half="half-accuracy"
    if [[ "$K_HALF" == 1 ]] && grep -q "^// d4r-build-flags-$half:" "$src"; then
        flags="$(sed -n "s|^// d4r-build-flags-$half: *||p" "$src") -DPWIN_HALF"
    else
        half=""
    fi
    # shellcheck disable=SC2086
    (cd "$tmp" && "$CLANG" -x hip --offload-arch="$ARCH" --offload-device-only -O3 $flags $extra -I"$ROCM/include" \
        --rocm-path="$ROCM" --rocm-device-lib-path="$DEVICE_LIBS" -I"$(dirname "$src")" \
        -o "$OUT/$name.hsaco" "$src" -save-temps=cwd --no-gpu-bundle-output)
    if [[ -n "$half" || " $extra " == *" -DSWIN_LEAN "* ]] && renumber "$name" "$tmp"; then name+=" (banks)"; fi
    printf '%-52s %s\n' "$name" "$(grep -hE '^; (NumVgprs|ScratchSize|Occupancy)' "$tmp"/*.s | tail -3 | paste -sd' ')"
    rm -rf "$tmp"
}

# every kernel builds independently (own temporary directory, own output file): run up to JOBS at once
JOBS="${D4R_KERNEL_JOBS:-$(( $(nproc) < 8 ? $(nproc) : 8 ))}"
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "D4R_KERNEL_JOBS must be positive" >&2; exit 2; }
job_pids=() job_failed=0
job() {
    "$@" &
    job_pids+=("$!")
    if (( ${#job_pids[@]} >= JOBS )); then
        wait "${job_pids[0]}" || job_failed=1
        job_pids=("${job_pids[@]:1}")
    fi
}
drain() {
    local pid
    for pid in "${job_pids[@]+"${job_pids[@]}"}"; do wait "$pid" || job_failed=1; done
    job_pids=()
    [[ "$job_failed" == 0 ]] || { echo "kernel build failed" >&2; exit 1; }
}

if [[ "$WHAT" == all || "$WHAT" == k ]]; then
    echo "== DLSS 4 (preset K) transformer layers"
    pwin_flags=""
    [[ "${D4R_VKHIP_LAYERS:-0}" == 1 ]] && pwin_flags+=" -DPWIN_DATAFLOW"
    pwin_flags+=" ${D4R_PWIN_CFLAGS:-}"
    for src in "$HERE"/k/dltss_pwin_*.hip; do job build_hip "$src" "$pwin_flags"; done
    # RDNA3, RDNA 3.5 and (Linux) RDNA4 fast sets: dec0 once more with the compact head (32 values per token), for vkhip
    # (engine/vkhip/head32.h; the engine's model packages it and its output stages take the matching variant)
    [[ ( "$ARCH" == gfx11* || ( "$ARCH" == gfx12* && "$WINDOWS_HOST" == 0 ) ) && "$ACCURACY" != 1 ]] && job build_hip "$HERE/k/dltss_pwin_dec0_layer.hip" "$pwin_flags -DPWIN_HEAD32" _h32
    # the half-wave layout's dec0 also finishes the head for the output stage (pwin_half.h packed_head)
    [[ "$K_HALF" == 1 && "$ACCURACY" != 1 ]] && job build_hip "$HERE/k/dltss_pwin_dec0_layer.hip" "$pwin_flags -DPWIN_HEAD32 -DPWIN_HEAD_PACKED" _packed
    drain
fi
if [[ "$RDNA2" == 0 && ( "$WHAT" == all || "$WHAT" == m || "$WHAT" == l ) ]]; then
    echo "== DLSS 4.5 (presets L/M) shared Swin layers"
    swin_flags=""
    [[ "$FP8" == 1 ]] && swin_flags+=" -DD4R_FP8_WMMA"
    [[ "$TOKEN11" == 1 ]] && swin_flags+=" -DSWIN_GFX11_TOKEN -DWM_HALF_BPERMUTE -DSWIN_HALF_BPERMUTE"
    [[ "${D4R_ENC3_CONTENT_CACHE:-0}" == 1 ]] && swin_flags+=" -DD4R_ENC3_CONTENT_CACHE"
    # Experimental scheduling/register tuning; appended after per-target flags.
    [[ "${D4R_VKHIP_LAYERS:-0}" == 1 ]] && swin_flags+=" -DSWIN_DATAFLOW -DSWIN_DIRECT_E4M3"
    # RDNA4: op_sel widening (on RDNA3 it makes enc1 and dec2 spill: RX 7700 XT, vkhip, 120 - 150 us more per M / L
    # frame at 1440p, same bytes). The Linux fast FP8 set also loads its weights in 16-byte pairs (-mcumode) and lets
    # the hardware saturate f16 -> e4m3 (SWIN_AMD_SAT8): M's 4K network 1.78 -> 1.65 ms, the same bytes. On Windows
    # the flags come from windows-flags.txt.
    if [[ "${D4R_VKHIP_LAYERS:-0}" == 1 && "$ARCH" == gfx12* ]]; then
        swin_flags+=" -DSWIN_HI_OPSEL"
        [[ "$FP8" == 1 && "$ACCURACY" != 1 && "$WINDOWS_HOST" == 0 ]] && swin_flags+=" -DSWIN_TOK_WPAIR -mcumode -DSWIN_AMD_SAT8"
    fi
    [[ "$LEAN" == 1 && "${D4R_VKHIP_LAYERS:-0}" == 1 && "$TOKEN11" == 0 ]] && swin_flags+=" -DSWIN_LEAN"
    swin_flags+=" ${D4R_SWIN_CFLAGS:-}"
    for src in "$HERE"/m/rrlite_*.hip; do job build_hip "$src" "$swin_flags"; done
    drain
fi
if [[ "$WHAT" == all || "$WHAT" == tex || "$WHAT" == l ]]; then
    echo "== texture kernels (NVIDIA PTX with native parts)"
    : "${D4R_DLSS_DLL:?set D4R_DLSS_DLL to nvngx_dlss.dll (310.9.16)}"
    # RDNA2 builds only the PTX-to-HIP translations below, which ZLUDA does not compile
    [[ "$RDNA2" == 1 ]] || : "${D4R_ZLUDA_EMIT:?set D4R_ZLUDA_EMIT to d4r_emit from a ZLUDA build with patches/zluda}"
    if [[ "$ARCH" == gfx11[05][0-3] && "$ACCURACY" == 0 ]]; then
        # preset L's native stages as kernels of their own, for vkhip on every RDNA3 and RDNA 3.5 target, whichever enc0 and dec0 the
        # CUDA backend gets (engine/vkhip; compile_m.py packages them). WM_ZLUDA_SWIZZLE: the matrix operands' half-wave
        # gather through ds_swizzle instead of an exchange and two selects per dword (RX 7700 XT, L 1080p Quality: enc0l
        # 1.052 -> 0.976 ms, dec0l 0.949 -> 0.886 ms, same bytes). Then, all with the same output bytes: SWIN_TOK_T16F (the
        # accumulator tiles start from an f32 copy of the constants, widened once by the prep kernel), SWIN_GELU_NUM (the
        # GELU clamp with min / max: its input is never NaN), SWIN_CODES_PK and SWIN_DECODE_ADDSHIFT (the FP8 encoder and
        # decoder in fewer packed ops, checked for every input): enc0l 0.976 -> 0.893 ms, dec0l 0.886 -> 0.808 ms
        # D4R_SWIN_LEAN: the GELU and the FP8 packing in fewer operations, then register banks.
        build_l_net() {
            local tmp lean=""
            [[ "$LEAN" == 1 ]] && lean="-DSWIN_LEAN -save-temps=cwd"
            tmp="$(mktemp -d)"
            (cd "$tmp" && "$CLANG" -x hip -std=c++20 -nogpuinc -nogpulib -O3 -mno-wavefrontsize64 --offload-device-only \
                --offload-arch="$ARCH" --no-gpu-bundle-output -DD4R_TEX_GFX11 -DD4R_TEX_GFX11_SCALED -DWM_HALF_BPERMUTE -DSWIN_HALF_BPERMUTE \
                -DWM_ZLUDA_SWIZZLE -DSWIN_TOK_T16F -DSWIN_GELU_NUM -DSWIN_CODES_PK -DSWIN_DECODE_ADDSHIFT \
                -DSWIN_L_BUFFER_WEIGHTS -DD4R_TEX_PARALLEL_WINDOWS -DD4R_L_WIDENED $lean -I"$HERE/tex" -o "$OUT/$1.hsaco" "$HERE/tex/$2.hip")
            [[ -z "$lean" ]] || renumber "$1" "$tmp" || true
            rm -rf "${tmp:?}"
        }
        job build_l_net rrlite_enc0l_net enc0l_net
        job build_l_net rrlite_dec0l_net dec0l_net
        drain
    fi
    PTX_DIR="${D4R_DLSS_PTX_DIR:-$HERE/extracted/ptx}"
    if [[ -z "${D4R_DLSS_PTX_DIR:-}" ]]; then
        python3 "$HERE/tools/extract_dlss_ptx.py" "$D4R_DLSS_DLL" "$PTX_DIR"
    elif [[ ! -d "$PTX_DIR" ]]; then
        echo "missing extracted PTX directory: $PTX_DIR" >&2; exit 2
    fi
    # kernel : source of its native part [: w64 = compiled as wave64 (two CUDA warps per wave; RDNA3 issues
    # FP32 work for all 64 lanes at once). Only for kernels without MMAs; measured faster, bit-identical:
    # post 0.89 -> 0.77 ms, hiluma output 0.905 -> 0.887 ms (downsample was slower as wave64).]
    # Every flag combination DLSS selects (motion vectors hi/lo, HDR/LDR, depth inverted/regular, ...) gets
    # the same treatment, so games other than the one measured run the native versions too.
    specs=()
    if [[ "$WHAT" != l ]]; then
        specs+=(rrlite_dec0_4x4_folded:dec0_head)
        for mv in mvhi mvlo; do
            for range in hdr ldr; do
                specs+=("rrlite_enc0_4x4_${mv}_${range}_folded:enc0_tail")
                for v in 3_1 3_2; do specs+=("rrlite_post_${v}_${mv}_${range}_folded:sust_only:w64"); done
                for depth in depthinv depthreg; do
                    for kind in "" _max; do
                        [[ -z "$kind" ]] && specs+=("hiluma_engine_output_${depth}_${mv}_${range}_v1_rel:sust_only:w64")
                        specs+=("hiluma_engine_output_${depth}_${mv}_${range}${kind}_v2_rel:sust_only:w64")
                    done
                done
            done
        done
    fi
    # L uses unfolded enc0/dec0; folded M GEMM heads/tails are incompatible.
    # The fallback substitutes surface stores only. gfx1101 fast sets instead
    # use the four-wave scaled-half neural bodies (D4R_L_GFX11=0 restores fallback).
    # RDNA4 native FP8: enc0 after its feature staging (embedding, Swin block, patch merge: enc0l_tail.hip) and
    # dec0 before its output code (patch expand, Swin block: dec0l_block.hip) are native token-lane code in the
    # order of ZLUDA's lowering. Harness frames are byte-identical to the sust_only builds (RX 9070 XT,
    # 1280x720 render: enc0 1.71 -> 0.63 ms, dec0 1.26 -> 0.54 ms).
    enc0l=sust_only dec0l=sust_only
    [[ "$ARCH" == gfx12* && "$FP8" == 1 || "$L11" == 1 ]] && enc0l=enc0l_tail dec0l=dec0l_block
    specs+=("rrlite_dec0_4x4:$dec0l")
    for mv in mvhi mvlo; do
        for range in hdr ldr; do
            specs+=("rrlite_enc0_4x4_${mv}_${range}:$enc0l")
            for v in 3_1 3_2; do specs+=("rrlite_post_${v}_${mv}_${range}:sust_only:w64"); done
        done
    done
    # downsample: wave64 is slower on RDNA3 and faster on RDNA4 (RX 9070 XT: 0.37 -> 0.34 ms at 4K, same output)
    downsample_mode=""
    [[ "$ARCH" == gfx12* ]] && downsample_mode=":w64"
    for mode in static dynamic; do
        for range in hdr ldr; do specs+=("rrlite_downsample_kernel_${mode}_${range}:sust_only${downsample_mode}"); done
    done
    # The fast set serves K's hiluma input/output kernels from native code translated from the PTX
    # (kernels/native): these builds replace the sust_only build of the same name. Every flag variant whose
    # code the translators prove compatible is covered (they refuse anything else): input = all 8
    # depth x motion x range variants; output = the 4 HDR "max" variants (the LDR max kernels are a different
    # kernel structure: on RDNA3 they get their own translation below). D4R_K_NO_DEPTH_TILE (skip the depth tile fill) is proven
    # for mvhi only: mvlo kernels read the depth tile, so they keep the fill (measured: byte-exact only then).
    # The accuracy set keeps ZLUDA's compile (denormals preserved).
    native_outs=() native_ins=() native_ldr_outs=()
    for depth in depthinv depthreg; do
        for mv in mvhi mvlo; do
            native_outs+=("hiluma_engine_output_${depth}_${mv}_hdr_max_v2_rel")
            for range in hdr ldr; do native_ins+=("hiluma_engine_input_${depth}_${mv}_${range}_v2_rel"); done
        done
    done
    # RDNA3: K's 4 LDR "max" outputs (SDR games, e.g. Ghost of Tsushima), translated as in
    # scripts/build_k_ldr_output.sh with 96 VGPRs instead of ZLUDA's wave64 compile (141 VGPRs, 5 waves per SIMD):
    # 0.986 -> 0.759 ms at 1712x960 -> 2560x1440 on an RX 7700 XT. Every harness frame byte-identical to ZLUDA's
    # compile for all 4 variants (Quality, Performance and DLAA for depthinv/mvlo). Also writes the d4r-rgba8.txt
    # sidecar that lets D4R_SHIM_OUTPUT_RGBA8 store RGBA8 texels directly. RDNA4 is not validated.
    if [[ "$ARCH" == gfx11* ]]; then
        for depth in depthinv depthreg; do
            for mv in mvhi mvlo; do native_ldr_outs+=("hiluma_engine_output_${depth}_${mv}_ldr_max_v2_rel"); done
        done
    fi
    # RDNA2: none of the ZLUDA-compiled texture builds above (their tails call WMMA, and the sust_only builds
    # are not validated there); only the natively translated hiluma kernels below
    [[ "$RDNA2" == 1 ]] && specs=()
    for spec in "${specs[@]+"${specs[@]}"}"; do
        IFS=: read -r kernel src mode <<< "$spec"
        [[ "$ACCURACY" == 0 && " ${native_outs[*]} ${native_ldr_outs[*]+"${native_ldr_outs[*]}"} " == *" $kernel "* ]] &&
            continue
        # accuracy sets are wave32, except M's post and downsample kernels on RDNA4: their wave64 builds keep the
        # denormal handling and gave the same image on an RX 9070 XT (post 0.79 -> 0.67 ms, downsample 0.43 -> 0.39 ms)
        w64=0
        if [[ "$mode" == w64 ]]; then
            [[ "$ACCURACY" == 0 ]] && w64=1
            [[ "$ARCH" == gfx12* && "$kernel" == rrlite_@(post|downsample)_* ]] && w64=1
        fi
        texture_flags="${D4R_TEX_CFLAGS:-}" texture_waves=1
        if [[ "$L11" == 1 && ( "$src" == enc0l_tail || "$src" == dec0l_block ) ]]; then
            texture_flags+=" -DD4R_TEX_GFX11 -DD4R_TEX_GFX11_SCALED -DWM_HALF_BPERMUTE -DSWIN_HALF_BPERMUTE"
            texture_flags+=" -DSWIN_L_BUFFER_WEIGHTS"
            texture_waves=4
        fi
        job env D4R_PREFER_ACCURACY="$ACCURACY" D4R_TEX_ACCURACY_WAVE64="$w64" \
            D4R_ZLUDA_WAVE64="$w64" D4R_ROCM_DIR="$ROCM" D4R_GPU_ARCH="$ARCH" \
            D4R_TEX_CFLAGS="$texture_flags" D4R_TEX_WAVES="$texture_waves" \
            D4R_TEX_FP8="$FP8" D4R_DLSS_PTX_DIR="$PTX_DIR" "$HERE/tex/build_tex.sh" "$kernel" "$src" "$OUT"
    done
    drain
    if [[ "$WHAT" != l && "$ACCURACY" == 0 ]]; then
        # NVIDIA's PTX translated to HIP (native/ptx2hip.py) and rebuilt natively; the generated sources stay in a
        # temporary directory. They run through the same texture/surface helpers as the other texture kernels
        # and are byte-identical to ZLUDA's compile of the PTX (validated per variant in the harness).
        ptx_of() { grep -l -E "\.entry[[:space:]]+$1[[:space:]]*\(" "$PTX_DIR"/*.ptx | head -1; }
        NAT="$HERE/native"
        NT="$(mktemp -d)"
        trap 'rm -rf "$NT"' EXIT
        # each translation below is one job; its intermediate files carry the kernel's name
        native_output() {
            local native_out="$1" ptx depth_tile wave
            ptx="$(ptx_of "$native_out")"; [[ -n "$ptx" ]] || { echo "no PTX defines $native_out" >&2; exit 2; }
            # hiluma output (path B for Quality..UltraPerf), LDS tile as a function, global-memory redirect stores
            python3 "$NAT/ptx2hip.py" --ctile --as1 "$ptx" "$native_out" > "$NT/$native_out.translated.hip"
            python3 "$NAT/rewrite_output.py" "$NT/$native_out.translated.hip" > "$NT/$native_out.hip"
            depth_tile=(); [[ "$native_out" == *_mvhi_* ]] && depth_tile=(-DD4R_K_NO_DEPTH_TILE)
            # RDNA3/4: wave64 (FP32 dual issue; 0.49 -> 0.44 ms on an RX 7700 XT, same bytes). RDNA2 issues wave64
            # in two passes, so it gets wave32 (no stack frame, 96 VGPRs), and WGP mode: a 256-thread workgroup
            # then takes 2 of each SIMD's 10 wave slots instead of 4, so 10 waves fit per SIMD instead of 8
            # (measured with RDNA2's occupancy on the RX 7700 XT: 0.596 -> 0.568 ms, same bytes).
            wave=(); [[ "$RDNA2" == 1 ]] && wave=(WAVE=32 CUMODE=0)
            env "${wave[@]}" D4R_ROCM_DIR="$ROCM" D4R_GPU_ARCH="$ARCH" "$NAT/build_native.sh" "$NT/$native_out.hip" \
                "$OUT/$native_out.hsaco" -DD4R_NATIVE_F2I "${depth_tile[@]}" -DD4R_AS1_STORES
        }
        native_ldr_output() {
            local native_out="$1" ptx
            [[ "$native_out" =~ ^hiluma_engine_output_depth(inv|reg)_mv(hi|lo)_ldr_max_v2_rel$ ]] ||
                { echo "not an LDR max output kernel: $native_out" >&2; exit 2; }
            ptx="$(ptx_of "$native_out")"; [[ -n "$ptx" ]] || { echo "no PTX defines $native_out" >&2; exit 2; }
            # LDR has another CFG and its own conversion, so its own tile rewrite (output_tile_fill_ldr). The 96-VGPR
            # cap keeps the DLAA path's spills in its own blocks and runs Quality..UltraPerf at 8 waves per SIMD (0.825 -> 0.776 ms).
            # Plain f16 conversions, not f2h_rn: ZLUDA's compile of these LDR kernels folds the f32 product into the
            # f16 rounding too, so only the folded form reproduces it (f2h_rn: 33 of 60 harness frames differ).
            # Path B's tile fill traverses x/y directly (rewrite_output_ldr.py; no per-texel division): output
            # 0.770 -> 0.763 ms at 1712x960 -> 2560x1440, every harness frame and internal buffer byte-identical.
            python3 "$NAT/ptx2hip.py" --as1 "$ptx" "$native_out" | sed 's/f2h_rn(/(h1)(/g' > "$NT/$native_out.translated.hip"
            python3 "$NAT/rewrite_output_ldr.py" "$NT/$native_out.translated.hip" > "$NT/$native_out.hip"
            sed -i "s/__attribute__((amdgpu_flat_work_group_size(1, 256))) void $native_out(/__attribute__((amdgpu_flat_work_group_size(1, 256), amdgpu_num_vgpr(96))) void $native_out(/" "$NT/$native_out.hip"
            grep -q "amdgpu_num_vgpr(96)" "$NT/$native_out.hip" || { echo "VGPR cap not applied: $native_out" >&2; exit 2; }
            D4R_ROCM_DIR="$ROCM" D4R_GPU_ARCH="$ARCH" "$NAT/build_native.sh" "$NT/$native_out.hip" \
                "$OUT/$native_out.hsaco" -DD4R_NATIVE_F2I -DD4R_AS1_STORES
        }
        native_input() {
            local native_in="$1" ptx key
            ptx="$(ptx_of "$native_in")"; [[ -n "$ptx" ]] || { echo "no PTX defines $native_in" >&2; exit 2; }
            # hiluma input: per-thread LDS scratch and local array in registers (in_lds2reg.py), wave32
            python3 "$NAT/ptx2hip.py" --ifconv --sink "$ptx" "$native_in" > "$NT/$native_in.ifs.hip"
            if [[ -n "${D4R_KERNEL_CACHE:-}" ]]; then
                # its proof takes ~20 s and its result depends only on the input and the script: one run per input,
                # concurrent builds wait for it under the lock
                mkdir -p "$D4R_KERNEL_CACHE"
                key="$(cat "$NT/$native_in.ifs.hip" "$NAT/in_lds2reg.py" | sha256sum | cut -c1-32)"
                # no flock in Git Bash (Windows): each writer renames its own temporary file into place; the result is a
                # pure function of the input, so concurrent writers leave the same file
                if [[ ! -s "$D4R_KERNEL_CACHE/$key.hip" ]]; then
                    tmp_="$D4R_KERNEL_CACHE/$key.hip.$$.$RANDOM"
                    python3 "$NAT/in_lds2reg.py" "$NT/$native_in.ifs.hip" > "$tmp_" && mv -f "$tmp_" "$D4R_KERNEL_CACHE/$key.hip"
                    rm -f "$tmp_"
                fi
                cp "$D4R_KERNEL_CACHE/$key.hip" "$NT/$native_in.hip"
            else
                python3 "$NAT/in_lds2reg.py" "$NT/$native_in.ifs.hip" > "$NT/$native_in.hip"
            fi
            D4R_ROCM_DIR="$ROCM" D4R_GPU_ARCH="$ARCH" WAVE=32 "$NAT/build_native.sh" "$NT/$native_in.hip" "$OUT/$native_in.hsaco"
        }
        for native_out in "${native_outs[@]}"; do job native_output "$native_out"; done
        for native_out in "${native_ldr_outs[@]+"${native_ldr_outs[@]}"}"; do job native_ldr_output "$native_out"; done
        for native_in in "${native_ins[@]}"; do job native_input "$native_in"; done
        drain
        # the RGBA8 sidecar, in kernel order once every LDR output is built
        for native_out in "${native_ldr_outs[@]+"${native_ldr_outs[@]}"}"; do
            python3 - "$OUT" "$native_out" <<'PY'
from pathlib import Path
import sys
out, name = Path(sys.argv[1]), sys.argv[2]
value = 14695981039346656037
for byte in (out / (name + '.hsaco')).read_bytes():
    value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
path = out / 'd4r-rgba8.txt'
rows = path.read_text().splitlines() if path.exists() else ['# RGBA8 store capability: NAME FNV1a64 of code object']
rows = [row for row in rows if not row.startswith(name + ' ')]
path.write_text('\n'.join(rows + [f'{name} {value:016x}']) + '\n')
PY
        done
    fi
fi
if [[ "$WHAT" == rr || ( "$WHAT" == all && "$RDNA2" == 0 && -n "${D4R_DLSSD_DLL:-}" ) ]]; then
    echo "== Ray Reconstruction texture kernels"
    : "${D4R_DLSSD_DLL:?set D4R_DLSSD_DLL to the CUDA-capable nvngx_dlssd.dll}"
    : "${D4R_ZLUDA_EMIT:?set D4R_ZLUDA_EMIT to d4r_emit from a patched ZLUDA build}"
    RR_PTX_DIR="${D4R_DLSSD_PTX_DIR:-$HERE/extracted/rr}"
    if [[ -z "${D4R_DLSSD_PTX_DIR:-}" ]]; then
        python3 "$HERE/tools/extract_dlss_ptx.py" "$D4R_DLSSD_DLL" "$RR_PTX_DIR"
    elif [[ ! -d "$RR_PTX_DIR" ]]; then
        echo "missing extracted RR PTX directory: $RR_PTX_DIR" >&2; exit 2
    fi
    for kernel in cuda_dldn_engine_hkpn_output_kernel_transformer \
                  cuda_dldn_engine_hkpn_output_kernel_transformer_diamond_wallaby; do
        D4R_PREFER_ACCURACY="$ACCURACY" D4R_ROCM_DIR="$ROCM" D4R_GPU_ARCH="$ARCH" \
            D4R_ZLUDA_WAVE64="$((1 - ACCURACY))" D4R_TEX_FP8="$FP8" \
            D4R_DLSS_PTX_DIR="$RR_PTX_DIR" "$HERE/tex/build_tex.sh" "$kernel" sust_only "$OUT"
    done
fi
if [[ "$WHAT" == rrswin ]]; then
    echo "== Ray Reconstruction Swin layers"
    : "${D4R_DLSSD_DLL:?set D4R_DLSSD_DLL to the CUDA-capable nvngx_dlssd.dll}"
    : "${D4R_ZLUDA_EMIT:?set D4R_ZLUDA_EMIT to d4r_emit from a patched ZLUDA build}"
    RR_PTX_DIR="${D4R_DLSSD_PTX_DIR:-$HERE/extracted/rr}"
    if [[ -z "${D4R_DLSSD_PTX_DIR:-}" ]]; then
        python3 "$HERE/tools/extract_dlss_ptx.py" "$D4R_DLSSD_DLL" "$RR_PTX_DIR"
    elif [[ ! -d "$RR_PTX_DIR" ]]; then
        echo "missing extracted RR PTX directory: $RR_PTX_DIR" >&2; exit 2
    fi
    # one entry per denoiser layer; a layer whose body is not written yet is skipped so the family
    # can be built while the ten bodies land independently
    for layer in ${D4R_RRSWIN_ONLY:-enc0 enc1 enc2 enc3 enc4 enc5 dec0 dec1 dec2 dec3 dec4}; do
        [[ -f "$HERE/rr/rrswin_$layer.hip" ]] || { echo "skipping $layer (kernels/rr/rrswin_$layer.hip is absent)"; continue; }
        D4R_PREFER_ACCURACY="$ACCURACY" D4R_ROCM_DIR="$ROCM" D4R_GPU_ARCH="$ARCH" \
            D4R_ZLUDA_WAVE64=0 D4R_TEX_FP8="$FP8" \
            D4R_DLSS_PTX_DIR="$RR_PTX_DIR" "$HERE/tex/build_tex.sh" \
            "cuda_dldn_engine_swin_${layer}_kernel" "../rr/rrswin_$layer" "$OUT"
    done
fi
[[ "$ACCURACY" == 1 ]] && printf '1\n' > "$OUT/d4r-accuracy.txt"
echo "native kernels in $OUT"
