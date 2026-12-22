#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="$(realpath "${1:?usage: build_vkhip_f.sh MODEL_DIR}")"
ROCM="${D4R_ROCM_DIR:-/opt/rocm}"
ARCH="${D4R_GPU_ARCH:-gfx1201}"
[[ "$(head -1 "$MODEL/rr.txt")" == D4RR0002 ]] || { echo 'preset F model required' >&2; exit 2; }
[[ -f "$MODEL/native-work/dec0_0/rr2_stage.h" ]] || { echo 'rebuild the F model with compile_rr2.py to retain native-work' >&2; exit 2; }
# the compiler: lib/llvm/bin on Linux (and in the rocm-sdk wheels), bin/ in the Windows HIP SDK
LLVMBIN="$ROCM/lib/llvm/bin"; [[ -e "$LLVMBIN/clang++" || -e "$LLVMBIN/clang++.exe" ]] || LLVMBIN="$ROCM/bin"
LIB=(); [[ -d "$ROCM/lib/llvm/amdgcn/bitcode" ]] && LIB+=(--rocm-device-lib-path="$ROCM/lib/llvm/amdgcn/bitcode")
case "$(uname -s)" in MSYS*|MINGW*|CYGWIN*) LIB+=(-Xclang -fno-cuda-host-device-constexpr) ;; esac
# RDNA3 (the model D4R_RR_GFX11=1 builds, rr-f-gfx11: f16 matrices, rr_gfx11.glsl): the model's own stage shaders
# translated with glsl_hip.h's gfx11 matrices (GLSL_GFX11), byte-identical to RADV's. Only encoder 0 after the gather
# (the hybrid stage, rr2_hybrid_prep.py) beats RADV there: at 1707x960 -> 2560x1440 (RX 7700 XT, 2026-12-12) 5.17 ->
# 4.60 ms (RADV's was 5.49 before rr_gfx11.glsl G11_DIRECT; since compile_rr2.py dropped RR_G11_WIDE, 2026-12-13, RADV's
# enc0 is the faster one: 4.97 vs 5.30 ms at 1706x960 -> 2560x1440, so the RDNA3 models ship without hip/); the translated Swin stages measured 4-60% slower than RADV's (LLVM needs more registers than ACO for them,
# and any lower register target spills), so D4R_RRVK_GFX11_STAGES adds them only as an experiment (they need no
# scratch: vkhip refuses scratch on gfx11). -amdgpu-use-amdgpu-trackers: enc0 and enc1 without spills.
if [[ "$ARCH" == gfx110[0-3] ]]; then
    grep -q '^arithmetic gfx11$' "$MODEL/rr.txt" || { echo 'RDNA3 needs the gfx11 F model (D4R_RR_GFX11=1)' >&2; exit 2; }
    grep -q '^stage enc0g ' "$MODEL/rr.txt" || { echo 'the F model has no gather pass (enc0g)' >&2; exit 2; }
    GLSLANG="$(command -v glslangValidator || echo "${VULKAN_SDK:-C:/VulkanSDK/1.4.341.1}/Bin/glslangValidator.exe")"
    TMP="$(mktemp -d)"
    trap 'rm -rf "$TMP"' EXIT
    mkdir -p "$MODEL/hip"
    # the f16 element where the weight file's widened copy starts (engine/rr/widen_weights.py appended it): as
    # compile_rr2.py recorded it (the file may carry more copies after that one), else from the file's size
    wide() { python3 -c "import json,os,sys
d = os.path.join(os.path.dirname(sys.argv[1]), 'native-work', os.path.basename(sys.argv[1])[8:-5], 'defs.json')
w = [x[9:].rstrip('u') for x in json.load(open(d))['defs'] if x.startswith('-DW_WIDE=')] if os.path.exists(d) else []
t = os.path.getsize(sys.argv[1])
print(w[0] if w else next((n + 511) // 512 * 256 for n in range(t // 3 - 600, t // 3 + 600) if (n + 511) // 512 * 512 + 2 * n == t))" "$1"; }
    G11=(-mllvm -amdgpu-use-amdgpu-trackers=1)
    # D4R_RRVK_GFX11_D3DHIP=1: every network stage for d3dhip on native Windows D3D12 (engine/d3d12/hip_net_rr.cpp), where
    # they beat AMD's D3D12 compiler on the same stages' DXIL (RX 7700 XT, 26.10.1, harness, 2026-12-16: 19.70 -> 16.90 ms
    # at 1280x720 -> 2560x1440, 43.45 -> 35.96 at 1080p -> 4K; the same quality-scene figures). The HIP runtime takes
    # the deep stages' scratch, which vkhip refuses, so this set is for d3dhip only.
    D3DHIP="${D4R_RRVK_GFX11_D3DHIP:-0}"
    # d3dhip also takes the deep stages' phases (rr2_m.comp RR2_PHASE 1 - 4, and 5 for a decoder's first kernel:
    # rr2_<stage>_p<k>.hsaco, the windows across from the parameters, RR2_GXW_PARAM), which hip_net_rr.cpp runs where a
    # level has few windows, and per stage the flags that measured fastest there (RX 7700 XT, 26.10.1, ROCm 7.2's clang,
    # harness, 1280x720 -> 2560x1440, 2026-12-16): without CU mode and with wave priority the stages that spill
    # (dec3_0 0.56 -> 0.43 ms, dec3_1 0.53 -> 0.41, dec2_0 0.69 -> 0.64, enc2 0.70 -> 0.64), the max-ILP scheduler for
    # dec4_0 (0.42 -> 0.40) and decoder 0's first kernel widened (RR_G11_WIDE, 1.86 -> 1.80); the network 12.37 -> 11.8 ms
    if [[ "$D3DHIP" == 1 ]]; then
        D4R_RRVK_GFX11_STAGES="enc1 enc2 enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1 dec2_0 dec2_1 dec1_0 dec1_1 dec0_0 dec0_1"
        D4R_RR_G11_WIDE="${D4R_RR_G11_WIDE-dec0_0}"
        while read -r key name _ _ _ _ _ _ _ _; do
            [[ "$key" == phases ]] && D4R_RRVK_GFX11_STAGES+=" ${name}_p1 ${name}_p2 ${name}_p3 ${name}_p4"
            [[ "$key" == phasesx ]] && D4R_RRVK_GFX11_STAGES+=" ${name}_p1 ${name}_p2 ${name}_p3 ${name}_p4 ${name}_p5"
        done < "$MODEL/rr.txt"
    fi
    d3dhipFlags() {
        [[ "$D3DHIP" == 1 ]] || return 0
        # D4R_RRVK_STAGE_FLAGS: the flags for every stage instead of these (flag sweeps)
        [[ -n "${D4R_RRVK_STAGE_FLAGS+x}" ]] && { echo "$D4R_RRVK_STAGE_FLAGS"; return 0; }
        # the fast model's own (its stages' whole kernels; RX 7700 XT, ROCm 7.2's clang, harness 1706x960 -> 2560x1440,
        # 2026-12-17, ms): enc4 0.62 -> 0.37 and dec4_1 0.58 -> 0.35 without CU mode, enc3 0.51 -> 0.46 with the max-ILP
        # scheduler, dec4_0 0.62 -> 0.59 with the memory-clause one; the other stages measured no better than below
        if [[ "${D4R_RR_ULTRA:-0}" == 1 ]]; then
            case "$1" in
                enc4|dec4_1) echo "-mno-cumode"; return 0 ;;
                enc3) echo "-mllvm -amdgpu-sched-strategy=max-ilp"; return 0 ;;
                dec4_0) echo "-mllvm -amdgpu-sched-strategy=max-memory-clause"; return 0 ;;
            esac
        fi
        case "${1%_p?}" in
            enc2|enc3|enc5|dec3_0|dec3_1|dec2_0|dec2_1) echo "-mno-cumode -mllvm -amdgpu-set-wave-priority" ;;
            dec4_0) echo "-mllvm -amdgpu-sched-strategy=max-ilp" ;;
            dec0_1) echo "-DGLSL_IMAGE_TABLE_AT=2048" ;;
        esac
    }
    for STAGE in enc0 ${D4R_RRVK_GFX11_STAGES:-}; do
        # D4R_RRVK_ONLY: just these stages (space-separated; flag sweeps)
        [[ -n "${D4R_RRVK_ONLY:-}" && " $D4R_RRVK_ONLY " != *" $STAGE "* ]] && continue
        BASE="$STAGE"; PHASE=()
        if [[ "$STAGE" == *_p[1-5] ]]; then BASE="${STAGE%_p?}"; PHASE=(-DRR2_GXW_PARAM -DRR2_PHASE="${STAGE##*_p}"); fi
        WIDE=(); [[ -z "${PHASE[*]}" ]] && case " ${D4R_RR_G11_WIDE-} " in *" $STAGE "*) WIDE=(-DRR_G11_WIDE) ;; esac
        INC=(-I"$HERE/../../engine/rr"); SRC="$HERE/../../engine/rr/rr2_m.comp"
        if [[ "${D4R_RR_ULTRA:-0}" != 1 ]] && ! grep -qs -e '"-DRR2_WPOS"' "$MODEL/native-work/$BASE/defs.json"; then
            DEFS=(-DRR_EXACT_CONVERT -DRR_GFX11 -DRR_G11_FAST "${WIDE[@]}" "${PHASE[@]}" -DW_WIDE="$(wide "$MODEL/weights-${BASE}m.bin")u")
        else
            # the fast model (compile_rr2.py D4R_RR_ULTRA=1) and an exact one with its layouts (LAYOUT there): the stage's
            # own compile as compile_rr2.py recorded it (native-work/<stage>/defs.json: its defines, engine/rr/ultra first
            # on the include path, its source), without the forms for RADV's compiler. The token words' order
            # (RR2_TOKP) is that of the stages around it: the model's SPIR-V for vkhip, the D3D12 text for d3dhip
            mapfile -t J < <(python3 -c "import json,sys
d = json.load(open(sys.argv[1])); out = ['-DRR2_RADV'] + ['-DRR2_TOKP'] * (sys.argv[2] == '1')
print(' '.join(x for x in d['defs'] if x not in out)); print(' '.join(d['include'])); print(d['source'])" "$MODEL/native-work/$BASE/defs.json" "$D3DHIP" | tr -d '\r')
            read -r -a DEFS <<< "${J[0]}"; DEFS+=("${PHASE[@]}"); read -r -a INC <<< "${J[1]}"; SRC="${J[2]}"
        fi
        if [[ "$STAGE" == enc0 || "$STAGE" == dec0_1 ]]; then   # the hybrid stages (dec0_1: d3dhip only, its image table in
            # its parameters at byte 2048, engine/d3d12/hip_net_rr.cpp F_TABLE_AT)
            "$GLSLANG" -E "${DEFS[@]}" -I"$MODEL/native-work/$STAGE" "${INC[@]}" "$MODEL/native-work/$STAGE/${STAGE}_m.comp" \
                > "$TMP/${STAGE}_m.preprocessed.comp"
            python3 "$HERE/rr2_hybrid_prep.py" "$TMP/${STAGE}_m.preprocessed.comp" "$TMP/$STAGE.comp"
            python3 "$HERE/glsl2hip.py" --rolled=hd,br --include=glsl_hip_hybrid.h "$TMP/$STAGE.comp" "rr2_$STAGE" "$TMP/rr2_$STAGE.hip"
        else
            "$GLSLANG" -E "${DEFS[@]}" -I"$MODEL/native-work/$BASE" "${INC[@]}" "$SRC" > "$TMP/$STAGE.comp"
            python3 "$HERE/glsl2hip.py" "--rolled=${D4R_RRVK_ROLLED:-hd,br,ks>2}" "$TMP/$STAGE.comp" "rr2_$STAGE" "$TMP/rr2_$STAGE.hip"
        fi
        # shellcheck disable=SC2046
        "$LLVMBIN/clang++" -x hip --offload-arch="$ARCH" --offload-device-only -O3 -mcumode -DGLSL_GFX11 \
            -fno-hip-fp32-correctly-rounded-divide-sqrt ${D4R_RRVK_FLAGS:-} $(d3dhipFlags "$STAGE") --rocm-path="$ROCM" \
            ${LIB[@]+"${LIB[@]}"} -I"$HERE" "${G11[@]}" --no-gpu-bundle-output -o "$TMP/rr2_$STAGE.hsaco" "$TMP/rr2_$STAGE.hip"
        [[ "$D3DHIP" == 1 ]] || "$LLVMBIN/llvm-readelf" --notes "$TMP/rr2_$STAGE.hsaco" | grep -q '\.private_segment_fixed_size: *0$' ||
            { echo "rr2_$STAGE spills to scratch" >&2; exit 1; }
        cp "$TMP/rr2_$STAGE.hsaco" "$MODEL/hip/rr2_$STAGE.hsaco"
    done
    exit 0
fi
[[ "$ARCH" == gfx1200 || "$ARCH" == gfx1201 ]] || { echo 'preset F vkhip requires RDNA3 or RDNA4' >&2; exit 2; }
python3 - "$MODEL/dec0_0_m.build.json" <<'PYCODE'
import json, sys
args = json.load(open(sys.argv[1]))['argv']
if '-DRR_NATIVE' not in args or '-DRR_RELAXED=2' not in args:
    raise SystemExit('preset F vkhip currently requires the default relaxed=3 model')
PYCODE
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$MODEL/hip"
# Windows' ROCm keeps the device library under lib/llvm, where clang does not look with --rocm-path alone, and the
# MSVC <cmath> overloads it then compiles (isgreater & co., implicitly __host__ __device__ as constexpr) clash with
# clang's own __device__ declarations, which -fno-cuda-host-device-constexpr avoids
# Stages built from the engine's own stage shader (the model's <stage>_m.preprocessed.comp, translated by glsl2hip.py)
# instead of the native block: faster on gfx1201; same output as the native blocks. D4R_RRVK_TRANSLATED overrides the
# list (space-separated, empty for none; the rest are native blocks). Per stage, from sweeps
# (RX 9070 XT, 1280x720 render): the loops left rolled, the waves per SIMD LLVM aims for (0: its own choice), the arrays
# kept in the window's record instead of registers and the scheduler. Levels 3 - 5 have about as many windows as the
# GPU has compute units, so a window's latency is the stage's time; with r's 80 registers free (--record=rv) LLVM issues
# the weight loads ahead of their WMMAs (dec3_0 gets there with the memory-clause scheduler instead).
TRANSLATED="${D4R_RRVK_TRANSLATED-enc1 enc2 enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1 dec2_0 dec2_1 dec1_0 dec1_1 dec0_0}"
for STAGE in enc1 enc2 enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1 dec2_0 dec2_1 dec1_0 dec1_1 dec0_0; do
    if [[ " $TRANSLATED " == *" $STAGE "* ]]; then
        ROLLED=hd,br WAVES=5 RECORD='' SCHED=''
        case "$STAGE" in
            enc2) ROLLED=br WAVES=6 ;;
            dec2_0) ROLLED=none ;;
            enc3|enc4|enc5|dec4_1) ROLLED='hd,br,ks>2' WAVES=0 RECORD=rv ;;   # the merge's k loop rolled: unrolled, it spills
            dec4_0) ROLLED='hd,br,ks>2' WAVES=0 RECORD=rv,xr ;;              # and the skip input
            dec3_0) WAVES=0 SCHED=max-memory-clause ;;
            dec0_0) ROLLED=br WAVES=6 ;;                 # rr2_w.comp, one wave per window
        esac
        FLAGS=(); [[ "$WAVES" != 0 ]] && FLAGS+=(-DRR2_WAVES="$WAVES"); [[ -n "$SCHED" ]] && FLAGS+=(-mllvm -amdgpu-sched-strategy="$SCHED")
        python3 "$HERE/glsl2hip.py" --sat --rolled="$ROLLED" ${RECORD:+--record=$RECORD} --v-layout="$MODEL/native-work/$STAGE/rr2_stage.h" \
            "$MODEL/${STAGE}_m.preprocessed.comp" "rr2_$STAGE" "$TMP/rr2_$STAGE.hip"
        "$LLVMBIN/clang++" -x hip --offload-arch="$ARCH" --offload-device-only -O3 -mcumode \
            -fno-hip-fp32-correctly-rounded-divide-sqrt ${D4R_RRVK_FLAGS:-} --rocm-path="$ROCM" ${LIB[@]+"${LIB[@]}"} -I"$HERE" "${FLAGS[@]}" \
            --no-gpu-bundle-output -o "$TMP/rr2_$STAGE.hsaco" "$TMP/rr2_$STAGE.hip"
        # no scratch: the Windows pipeline-binary path refuses kernels with private memory
        "$LLVMBIN/llvm-readelf" --notes "$TMP/rr2_$STAGE.hsaco" | grep -q '\.private_segment_fixed_size: *0$' ||
            { echo "rr2_$STAGE spills to scratch" >&2; exit 1; }
        cp "$TMP/rr2_$STAGE.hsaco" "$MODEL/hip/rr2_$STAGE.hsaco"
        continue
    fi
    # the native blocks read the plain projections (the translated stages follow the model's own shader)
    ! grep -qs -e '"-DRR2_VO"' "$MODEL/native-work/$STAGE/defs.json" ||
        { echo "$STAGE has folded projections: build the F model with D4R_RR2_FOLD=0 for its native block" >&2; exit 2; }
    HS=2
    case "$STAGE" in enc3|enc5|dec4_0|dec3_0|dec3_1) HS=4 ;; dec0_0) HS=1 ;; esac
    HS="${D4R_RRVK_HS:-$HS}"
    # WGP mode (a workgroup's waves over both compute units' SIMDs) for the native level 4 and 5 blocks: latency-bound windows
    MODE=-mcumode; [[ "$STAGE" == enc4 || "$STAGE" == enc5 || "$STAGE" == dec4_* ]] && MODE=-mno-cumode
    "$LLVMBIN/clang++" -x hip --offload-arch="$ARCH" --offload-device-only -O3 $MODE ${D4R_RRVK_FLAGS:-} --rocm-path="$ROCM" ${LIB[@]+"${LIB[@]}"} \
        -I"$MODEL/native-work/$STAGE" -DRRVK_NATIVE -DRRVK_HS="$HS" -DRRVK_SAT_MODE -DRRVK_NAME="rr2_$STAGE" \
        --no-gpu-bundle-output -o "$TMP/rr2_$STAGE.hsaco" "$HERE/rr2_vkhip.hip"
    cp "$TMP/rr2_$STAGE.hsaco" "$MODEL/hip/rr2_$STAGE.hsaco"
done
# Windows (AMD's driver): encoder 0 and decoder 0's second block too, from the hybrid stages the model runs after its
# gather pass (enc0g), with enc0's texture bindings dropped and dec0_1's storage images read through descriptor set 0
# (rr2_hybrid_prep.py; vkhip Kernel::table). At 1280x720 -> 2560x1440 (RX 9070 XT, 2026-11-05) LLPC's enc0 took 0.11 ms
# more, its dec0_1 0.05 ms; Linux (RADV) keeps the model's stages.
case "$(uname -s)" in MSYS*|MINGW*|CYGWIN*)
    if grep -q '^stage enc0g ' "$MODEL/rr.txt"; then
        GLSLANG="$(command -v glslangValidator || echo "${VULKAN_SDK:-C:/VulkanSDK/1.4.341.1}/Bin/glslangValidator.exe")"
        # the stage and its waves per SIMD (the most without scratch)
        for HYBRID in enc0:5 dec0_1:6; do
            STAGE="${HYBRID%%:*}"; WAVES="${HYBRID##*:}"
            [[ -f "$MODEL/native-work/$STAGE/${STAGE}_m.comp" ]] || continue
            "$GLSLANG" -E -DRR_EXACT_CONVERT -DRR_RELAXED=2 -DRR_NATIVE -I"$MODEL/native-work/$STAGE" -I"$HERE/../../engine/rr" \
                "$MODEL/native-work/$STAGE/${STAGE}_m.comp" > "$TMP/${STAGE}_m.preprocessed.comp"
            python3 "$HERE/rr2_hybrid_prep.py" "$TMP/${STAGE}_m.preprocessed.comp" "$TMP/$STAGE.comp"
            python3 "$HERE/glsl2hip.py" --sat --rolled=hd,br --include=glsl_hip_hybrid.h \
                --v-layout="$MODEL/native-work/$STAGE/rr2_stage.h" "$TMP/$STAGE.comp" "rr2_$STAGE" "$TMP/rr2_$STAGE.hip"
            "$LLVMBIN/clang++" -x hip --offload-arch="$ARCH" --offload-device-only -O3 -mcumode \
                -fno-hip-fp32-correctly-rounded-divide-sqrt ${D4R_RRVK_FLAGS:-} --rocm-path="$ROCM" ${LIB[@]+"${LIB[@]}"} -I"$HERE" \
                -DRR2_WAVES="$WAVES" --no-gpu-bundle-output -o "$TMP/rr2_$STAGE.hsaco" "$TMP/rr2_$STAGE.hip"
            "$LLVMBIN/llvm-readelf" --notes "$TMP/rr2_$STAGE.hsaco" | grep -q '\.private_segment_fixed_size: *0$' ||
                { echo "rr2_$STAGE spills to scratch" >&2; exit 1; }
            cp "$TMP/rr2_$STAGE.hsaco" "$MODEL/hip/rr2_$STAGE.hsaco"
        done
    fi ;;
esac
