#!/usr/bin/env bash
# Builds the native engine's models ([Engine] in d4r.ini) on this machine, from the NVIDIA DLLs install.sh put in
# the d4r folder. Shipped as d4r/tools/build-engine-models.sh; install.sh runs it.
#
# usage: bash d4r/tools/build-engine-models.sh [--rr-only | --sr-only] [--exact] [D4R_FOLDER]
#        bash d4r/tools/build-engine-models.sh --find-proton      prints the Proton it would use (or nothing)
#        bash d4r/tools/build-engine-models.sh --list-sr-models   prints the Super Resolution models it builds here
#        bash d4r/tools/build-engine-models.sh --list-rr-models   prints the Ray Reconstruction models it builds here
#        bash d4r/tools/build-engine-models.sh --gpu-arch         prints the GPU target (gfx1201; for install.sh's cache)
#   Ray Reconstruction  engine/rr-d, rr-e, rr-f and their variants, those this GPU can load (rr_models), from
#                       d4r/nvngx_dlssd.dll 310.9.16 alone (half a minute each, as many at once as the memory holds;
#                       D4R_MODEL_JOBS sets the number)
#   Super Resolution    engine/e, f, k, k-ldr, l, l-ldr, m, m-ldr
#                       NVIDIA's DLSS keeps these weights packed in nvngx_dlss.dll; they are read where NGX unpacks
#                       them: the bundled D3D12 test app renders one frame per model through this d4r folder under
#                       Proton, and the uploads are saved (the frames after the first render at the same time;
#                       the first run also compiles DLSS's kernels and creates a temporary Proton prefix)
# Python with numpy is d4r's own (d4r/d4r-python.sh). Super Resolution needs a Proton (D4R_PROTON=/path/to/proton-folder
# to choose one), whose script runs on that Python too.
# The models are the fastest builds (this GPU's own arithmetic; engine/README.md). --exact builds NVIDIA's roundings
# instead: bit-identical to the CUDA path, about 20% slower (K is the same either way, but on RDNA2, where the fastest
# build of K, L and M is docs/rdna2-speedups.md's and --exact keeps the standard one).
# Everything written is derived from NVIDIA's DLLs: it stays in this folder and must not be redistributed.
set -euo pipefail

fail() { printf 'build-engine-models: %s\n' "$*" >&2; exit 1; }

# BEGIN RR build environment
# Every Ray Reconstruction compiler variable read by compile_rr2.py, rr2_pack.py, gen_rr2_enc0.py,
# widen_weights.py, ptx2rr.py and build_native_model.py/.sh. Every build command prepends RR_ENV_CLEAR,
# which removes all of them from the inherited environment (and any other D4R_RR_*, D4R_RR2_* or
# D4R_PTX2RR_* variable) before applying only that recipe's explicit values, so a developer shell or
# unrelated environment cannot change a model.
RR_COMPILER_VARS=(
  D4R_RR_ANY_KERNELS D4R_RR_DLL D4R_RR_MODEL_FRAME D4R_RR_FUSE D4R_RR_MIX
  D4R_RR_GFX11 D4R_RR_GFX10 D4R_RR_ULTRA D4R_RR_RELAXED D4R_RR_LLPC_SAT
  D4R_RR_GFX10_RELAXED D4R_RR_GFX10_DP4A D4R_RR_GFX10_INT8 D4R_RR_GFX10_INT8_STAGES
  D4R_RR_POST_3_2 D4R_RR_G10_WIDE_XT D4R_RR_G10_WIDE_KVS D4R_RR_G10_PACK
  D4R_RR_G10_INT8_GRP8 D4R_RR_G10_MLP_PAIR D4R_RR_G10_TOKL D4R_RR_G10_TOKLW
  D4R_RR_G10_TOKLW_PARTS D4R_RR_G10_RV_OPAQUE D4R_RR_G10_DFENCE
  D4R_RR_G10_OPT D4R_RR_G10_MLP_GROUP
  D4R_RR_G10_LEAN D4R_RR_G10_MLPSPLIT D4R_RR_G10_ACC16 D4R_RR_G10_QK16 D4R_RR_G10_INT8_WOFOLD
  D4R_RR_G11_WIDE D4R_RR_G11_XT_HOIST D4R_RR_G11_WIDE_XT D4R_RR_G11_WIDE_KVS
  D4R_RR_G11_CODES D4R_RR_G11_CODE1 D4R_RR_G11_XA_SHUFFLE D4R_RR_G11_1W
  D4R_RR_G11_QKV_ROLLED D4R_RR_G11_KPAD D4R_RR_G11_VPAD D4R_RR_G11_LAYOUT
  D4R_RR2_QK16 D4R_RR2_QKTRI D4R_RR2_VO D4R_RR2_KMERGE D4R_RR2_BANDS D4R_RR2_BANDS_N
  D4R_RR2_G11_CODE2 D4R_RR2_MLPK D4R_RR2_MLPCAL D4R_RR2_HEADS D4R_RR2_HEADCAL
  D4R_RR2_XF12 D4R_RR2_ONE_WAVE_ENC0 D4R_RR2_ONE_WAVE_DEC0_1 D4R_RR2_PHASES
  D4R_RR2_PHASED D4R_RR2_TAIL_WAVES D4R_RR2_ENC0_TAIL_WAVES D4R_RR2_GROUP
  D4R_RR2_POOLED D4R_RR2_WAVE64 D4R_RR2_WAVE64_HYBRID D4R_RR2_NATIVE_DOWN D4R_RR_WAVE64 D4R_RR2_UNGUARDED
  D4R_RR2_LEAN D4R_RR2_FOLD D4R_RR2_MERGED D4R_RR2_NATIVE_POST
  D4R_RR2_SPLIT D4R_RR2_WPOS D4R_RR2_WU
  D4R_RR2_BLOCK_DIR D4R_RR2_LAYOUT D4R_RR2_RADV D4R_PTX2RR_NO_PAIR D4R_SPIRV_OPT
)
RR_ENV_CLEAR=()
for _rr_name in "${RR_COMPILER_VARS[@]}"; do RR_ENV_CLEAR+=(-u "$_rr_name"); done
for _rr_name in $(compgen -e); do
  case "$_rr_name" in
    D4R_RR_*|D4R_RR2_*|D4R_PTX2RR_*) RR_ENV_CLEAR+=(-u "$_rr_name") ;;
  esac
done
unset _rr_name
# Parse the builder options before building the recipes: --exact selects NVIDIA's roundings for every model that has
# an exact variant, independent of the caller's environment (RR_ENV_CLEAR removes inherited RR compiler variables
# from every Ray Reconstruction compiler invocation below).
DO_RR=1 DO_SR=1 FIND_PROTON=0 LIST_SR=0 LIST_RR=0 LIST_ARCH=0 RR_EXACT=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --rr-only) DO_SR=0; shift ;;
    --sr-only) DO_RR=0; shift ;;
    --exact) RR_EXACT=1; export M_EXACT=1; shift ;;
    --find-proton) FIND_PROTON=1; shift ;;
    --list-sr-models) LIST_SR=1; shift ;;
    --list-rr-models) LIST_RR=1; shift ;;
    --gpu-arch) LIST_ARCH=1; shift ;;
    -h|--help) sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) break ;;
  esac
done
# Ray Reconstruction arithmetic selected by --exact (never by an exported D4R_RR_* variable): D/E and F's fp8 model
# use upstream's exact settings (D4R_RR_RELAXED=0, D4R_RR2_POOLED=rgba32f) instead of the default D4R_RR_RELAXED=3.
if (( RR_EXACT )); then
  RR_DE_ARITH=(D4R_RR_RELAXED=0 D4R_RR2_POOLED=rgba32f)
  RR_F_FP8_ARITH=(D4R_RR_RELAXED=0 D4R_RR2_POOLED=rgba32f)
else
  RR_DE_ARITH=(D4R_RR_RELAXED=3)
  RR_F_FP8_ARITH=(D4R_RR_RELAXED=3)
fi
# F's fp8 model: the upstream default arithmetic (D4R_RR_RELAXED=3), or both exact switches with --exact; no
# RDNA3/RDNA2 switches.
RR_F_FP8_FLAGS=(
  D4R_RR_GFX11=0 D4R_RR_GFX10=0 D4R_RR_ULTRA=0 "${RR_F_FP8_ARITH[@]}"
  D4R_RR_GFX10_RELAXED=0 D4R_RR_GFX10_DP4A=0 D4R_RR_GFX10_INT8=0
  D4R_RR_G10_QK16= D4R_RR_G10_ACC16= D4R_RR_G10_MLPSPLIT=
  D4R_RR_FUSE=0 D4R_RR_MIX=0 D4R_RR_POST_3_2=1
)
# F's exact RDNA3 model (always exact, unchanged by --exact).
RR_F_GFX11_FLAGS=(
  D4R_RR_GFX11=1 D4R_RR_GFX10=0 D4R_RR_ULTRA=0 D4R_RR_RELAXED=0
  D4R_RR_GFX10_RELAXED=0 D4R_RR_GFX10_DP4A=0 D4R_RR_GFX10_INT8=0
  D4R_RR_G10_QK16= D4R_RR_G10_ACC16= D4R_RR_G10_MLPSPLIT=
  D4R_RR_FUSE=0 D4R_RR_MIX=0 D4R_RR_POST_3_2=1
)
# F's exact RDNA2 model (always exact, unchanged by --exact): every int8 / approximate knob explicitly off or empty.
# Exact stage defaults (PACK, WIDE_XT/KVS, ...) come from compile_rr2.py after rr_env has cleared the caller's values.
RR_F_GFX10_FLAGS=(
  D4R_RR_GFX10=1 D4R_RR_GFX11=0 D4R_RR_ULTRA=0 D4R_RR_RELAXED=0
  D4R_RR_GFX10_RELAXED=0 D4R_RR_GFX10_DP4A=0 D4R_RR_GFX10_INT8=0
  D4R_RR_G10_QK16= D4R_RR_G10_ACC16= D4R_RR_G10_MLPSPLIT=
  D4R_RR_FUSE=0 D4R_RR_MIX=0 D4R_RR_POST_3_2=1
)
# Faster RDNA4 model (Speed = fast): the fp8 model with D4R_RR_ULTRA=1's RDNA4 profile (engine/rr/README.md "RDNA4
# fast"). Fast by definition, so --exact leaves this recipe unchanged.
RR_F_FAST_FLAGS=(
  D4R_RR_GFX11=0 D4R_RR_GFX10=0 D4R_RR_ULTRA=1 D4R_RR_RELAXED=3
  D4R_RR_GFX10_RELAXED=0 D4R_RR_GFX10_DP4A=0 D4R_RR_GFX10_INT8=0
  D4R_RR_G10_QK16= D4R_RR_G10_ACC16= D4R_RR_G10_MLPSPLIT=
  D4R_RR_FUSE=0 D4R_RR_MIX=0 D4R_RR_POST_3_2=1
)
# Faster RDNA3 model ([RayReconstruction] Speed = fast): this GPU's own arithmetic (D4R_RR_ULTRA=1). Fast by
# definition, so --exact leaves this recipe unchanged.
RR_F_GFX11_FAST_FLAGS=(
  D4R_RR_GFX11=1 D4R_RR_GFX10=0 D4R_RR_ULTRA=1 D4R_RR_RELAXED=2
  D4R_RR_GFX10_RELAXED=0 D4R_RR_GFX10_DP4A=0 D4R_RR_GFX10_INT8=0
  D4R_RR_G10_QK16= D4R_RR_G10_ACC16= D4R_RR_G10_MLPSPLIT=
  D4R_RR_FUSE=0 D4R_RR_MIX=0 D4R_RR_POST_3_2=1
)
# Speed = fast on RDNA2's Vulkan engine route: the no-prune int8 DP4A fast model. Its arithmetic is the
# D4R_RR_GFX10=1 + D4R_RR_GFX10_INT8=1 build with the reference QK16/ACC16 stage lists and the default
# stage lists spelled out below; knobs not part of this recipe stay cleared by RR_ENV_CLEAR. Fast by definition,
# so --exact keeps this reference recipe unchanged. D4R_RR_G10_LEAN: docs/rdna2-speedups.md.
RR_F_GFX10_FAST_FLAGS=(
  D4R_RR_GFX10=1 D4R_RR_GFX11=0 D4R_RR_ULTRA=0 D4R_RR_RELAXED=0
  D4R_RR_GFX10_RELAXED=0 D4R_RR_GFX10_DP4A=0 D4R_RR_GFX10_INT8=1
  D4R_RR_GFX10_INT8_STAGES=all D4R_RR_G10_LEAN=1 D4R_RR_FUSE=0 D4R_RR_MIX=0 D4R_RR_POST_3_2=1
  D4R_RR_G10_QK16="enc0 dec0_0 dec0_1"
  D4R_RR_G10_ACC16="enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1"
  D4R_RR_G10_MLPSPLIT= D4R_RR_G10_PACK= D4R_RR_G10_INT8_GRP8= D4R_RR_G10_MLP_PAIR=
  D4R_RR_G10_INT8_WOFOLD="enc0 dec0_0 dec0_1"
  D4R_RR_G10_WIDE_XT="dec0_0 enc2 dec2_1"
  D4R_RR_G10_WIDE_KVS="enc0 dec0_0 dec4_0 dec4_1 dec3_0 dec3_1"
  D4R_RR_G10_TOKL="enc0 dec0_0 dec0_1"
  D4R_RR_G10_TOKLW="enc1 dec1_0 dec1_1 enc2:mlp dec2_0:mlp dec2_1:mlp"
  D4R_RR_G10_TOKLW_PARTS="qk mlp"
  D4R_RR_G10_RV_OPAQUE=
  D4R_RR_G10_OPT="mlp res head io tail enc post k2q8@dec1_0,dec2_0 sym@dec1_1 sch@dec0_0,dec0_1,dec1_1 overlap off@enc0,dec1_0,dec0_0,dec0_1 fsc fp2 cal"
  D4R_RR_G10_MLP_GROUP="enc2:1 dec2_0:1 enc0:4 dec0_0:4 dec0_1:2"
  D4R_RR_G10_DFENCE="enc1 enc2 enc3 enc4 enc5 dec4_0 dec3_0 dec3_1 dec2_0 dec2_1 dec1_0 dec1_1 dec0_0 dec0_1"
  D4R_RR2_ENC0_TAIL_WAVES=2 D4R_RR2_TAIL_WAVES=2 D4R_RR2_POOLED=rgb10_a2
  D4R_RR2_UNGUARDED=0 D4R_RR2_SPLIT=1 D4R_RR2_GROUP=1 D4R_RR2_WPOS=0 D4R_RR2_WU=0
)
# END RR build environment
find_proton() {
  # a Proton for the test frames: D4R_PROTON, else GE-Proton11-3 (the tested one), else the newest GE-Proton, else
  # the newest other Proton in Steam's compatibility tools or libraries (most Proton versions run d4r fine)
  PROTON="${D4R_PROTON:-}" PROTON_STEAM=''
  [[ -z "$PROTON" ]] || return 0
  local d p lib ge=() other=()
  declare -A root=()
  for d in "$HOME/.local/share/Steam" "$HOME/.steam/root" "$HOME/.steam/steam" \
           "$HOME/.var/app/com.valvesoftware.Steam/data/Steam"; do
    [[ -d "$d" ]] || continue
    for p in "$d"/compatibilitytools.d/*; do
      [[ -x "$p/proton" ]] || continue
      root[$p]=$d
      if [[ "${p##*/}" == GE-Proton* ]]; then ge+=("$p"); else other+=("$p"); fi
    done
    # Valve's Proton, in every Steam library
    for lib in "$d" $(sed -n 's/^[[:space:]]*"path"[[:space:]]*"\(.*\)"[[:space:]]*$/\1/p' \
                      "$d/steamapps/libraryfolders.vdf" 2>/dev/null | tr ' ' '\001'); do
      lib=$(tr '\001' ' ' <<< "$lib")
      for p in "$lib"/steamapps/common/Proton*; do
        [[ -x "$p/proton" ]] || continue
        root[$p]=$d; other+=("$p")
      done
    done
  done
  for p in "${ge[@]}"; do [[ "${p##*/}" != GE-Proton11-3 ]] || { PROTON=$p; PROTON_STEAM=${root[$p]}; return 0; }; done
  for list in ge other; do
    local -n candidates=$list
    (( ${#candidates[@]} )) || continue
    PROTON=$(for p in "${candidates[@]}"; do printf '%s\t%s\n' "${p##*/}" "$p"; done | sort -V | tail -n 1 | cut -f2)
    PROTON_STEAM=${root[$PROTON]}
    return 0
  done
  return 0
}
gpu_arch() {   # the GPU the native kernels are chosen for: D4R_GPU_ARCH, else the KFD node with the most SIMDs
  if [[ -n "${D4R_GPU_ARCH:-}" ]]; then printf '%s\n' "$D4R_GPU_ARCH"; return; fi
  local f simds version best=0 found=''
  for f in /sys/class/kfd/kfd/topology/nodes/*/properties; do
    [[ -r "$f" ]] || continue
    simds=$(awk '$1 == "simd_count" { print $2 }' "$f")
    version=$(awk '$1 == "gfx_target_version" { print $2 }' "$f")   # gfx1033 = 100303
    if (( ${simds:-0} > best )); then best=$simds; found=$version; fi
  done
  [[ -z "$found" ]] || printf 'gfx%d%d%x\n' $((found / 10000)) $((found / 100 % 100)) $((found % 100))
}
sr_models() {
  # every GPU: on RDNA2 M and L run on the engine's v_dot2 stages (their network kernels stubbed, stub_network)
  echo e f k k-ldr l l-ldr m m-ldr
}
rr_models() {
  # The Ray Reconstruction models this GPU's driver can choose (d4r_nvngx_shim_native.cpp, rr_model_directory): RDNA2
  # has no cooperative matrices, RDNA3 no FP8 ones, and RDNA4 has those only with a Mesa that has VK_EXT_shader_float8
  # (without it, it takes RDNA3's models). Every one when the GPU is not known.
  local fp8='rr-f rr-f-fast rr-d rr-e' gfx11='rr-f-gfx11 rr-f-gfx11-fast rr-d-gfx11 rr-e-gfx11' gfx10='rr-f-gfx10 rr-f-gfx10-fast'
  case "$(gpu_arch)" in
    gfx103*) echo $gfx10 ;;
    gfx11*) echo $gfx11 ;;
    gfx12*) echo $fp8 $gfx11 ;;
    *) echo $fp8 $gfx11 $gfx10 ;;
  esac
}
rr_jobs() {   # rr_jobs COUNT [AVAILABLE_MB TOTAL_MB CPUS]: how many of COUNT models to build at once
  local count=$1 available=${2:-} total=${3:-} cpus=${4:-$(nproc 2> /dev/null || echo 2)} jobs spare
  if [[ "${D4R_MODEL_JOBS:-}" =~ ^[1-9][0-9]*$ ]]; then jobs=$D4R_MODEL_JOBS
  else
    [[ -n "$available" ]] || available=$(awk '$1 == "MemAvailable:" { print int($2 / 1024) }' /proc/meminfo 2> /dev/null)
    [[ -n "$total" ]] || total=$(awk '$1 == "MemTotal:" { print int($2 / 1024) }' /proc/meminfo 2> /dev/null)
    # a tenth of the memory (at least 1.5 GB) stays free for the desktop
    spare=$(( ${total:-0} / 10 )); (( spare > 1500 )) || spare=1500
    jobs=$(( (${available:-0} - spare) / RR_JOB_MB ))
    (( jobs <= cpus / 2 )) || jobs=$(( cpus / 2 ))
  fi
  (( jobs <= count )) || jobs=$count
  (( jobs >= 1 )) || jobs=1
  echo "$jobs"
}
RR_JOB_MB=600   # one model's compilers at their peak (four at once took 1.3 GB)
stub_network() {
  # The L/M test frames only provide their network layers' launches (arguments and weight uploads): on RDNA2 those
  # layers run as empty kernels (model_tools.py stub-ptx), so ZLUDA does not compile them with emulated matrix
  # products for minutes each. D4R_ENGINE_STUB_NETWORK=0 / 1 forces either.
  case "${D4R_ENGINE_STUB_NETWORK:-auto}" in
    0) return 1 ;;
    1) return 0 ;;
    *) [[ "$(gpu_arch)" == gfx103* ]] ;;
  esac
}
if (( LIST_SR )); then sr_models; exit 0; fi
if (( LIST_RR )); then rr_models; exit 0; fi
if (( LIST_ARCH )); then gpu_arch; exit 0; fi
if (( FIND_PROTON )); then find_proton; [[ -z "$PROTON" ]] || printf '%s\n' "$PROTON"; exit 0; fi
TOOLS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
KIT="$TOOLS/models"
RUNTIME="$(cd -- "${1:-$TOOLS/..}" && pwd)"
[[ -f "$RUNTIME/d4r.ini" && -d "$KIT/engine" ]] || fail "no d4r folder with the model tools at $RUNTIME"
GAME="$(dirname -- "$RUNTIME")"
DLSSD_SHA256=b49435ae346f227feafe7bbe937d88277ea0ee7323975ec06488f377fdb46cee   # nvngx_dlssd.dll 310.9.16
DLSS_SHA256=d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e    # nvngx_dlss.dll 310.9.16

[[ -f "$TOOLS/../d4r-python.sh" ]] || fail "$(dirname -- "$TOOLS")/d4r-python.sh is missing: extract the whole release again"
. "$TOOLS/../d4r-python.sh"
d4r_python || fail "d4r's own Python could not be set up (see above)"   # first in PATH: python3 is this one from here on
export PATH="$KIT/bin:$PATH"   # the bundled glslangValidator
glslangValidator --version > /dev/null 2>&1 || fail "glslangValidator ($KIT/bin) does not run on this system"
sha() { sha256sum -- "$1" | cut -d' ' -f1; }

LOG_ROOT="${D4R_MODEL_LOG_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/d4r/model-builds}"
mkdir -p -- "$LOG_ROOT"
BUILD_LOGS="$(mktemp -d "$LOG_ROOT/build.XXXXXX")"
WORK="$BUILD_LOGS/work"; mkdir -p "$WORK"
MODEL_TOOLS="$KIT/model_tools.py"
[[ -f "$MODEL_TOOLS" ]] || fail "missing $MODEL_TOOLS; update the model builder tools"
cleanup() {
  local status=$? job
  for job in $(jobs -p); do pkill -TERM -P "$job" 2> /dev/null || true; kill "$job" 2> /dev/null || true; done
  wait 2> /dev/null || true   # model_tools.py ends the compilers it started
  if (( status == 0 )); then
    while IFS= read -r -d '' log; do
      relative="${log#"$WORK/"}"
      mkdir -p -- "$BUILD_LOGS/$(dirname -- "$relative")"
      cp -- "$log" "$BUILD_LOGS/$relative"
    done < <(find "$WORK" -name '*.log' -type f -print0)
    rm -rf -- "$WORK"
  else
    printf 'build-engine-models: failed build and captures preserved at %s\n' "$WORK" >&2
  fi
  printf 'Model build diagnostics: %s\n' "$BUILD_LOGS"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# replace RUNTIME/engine/NAME with the files of a built model that the runtime reads (a rename: safe while a game runs)
place() {   # place NAME DIR FILE...
  local name=$1 src=$2 dst="$RUNTIME/engine/$1" f
  shift 2
  mkdir -p "$RUNTIME/engine" "$WORK/place/$name"
  for f in "$@"; do cp -r -- "$src/$f" "$WORK/place/$name/"; done
  python3 "$MODEL_TOOLS" manifest "$WORK/place/$name"
  rm -rf -- "$dst.new"; mv -- "$WORK/place/$name" "$dst.new"
  rm -rf -- "$dst.old"; [[ ! -e "$dst" ]] || mv -- "$dst" "$dst.old"
  mv -- "$dst.new" "$dst"; rm -rf -- "$dst.old"
  printf '  engine/%s (%s files)\n' "$name" "$(ls "$dst" | wc -l)"
}
model_files() {   # rr.txt and the files it names, for model directory $1
  echo rr.txt
  awk '$1 == "stage" { print $3; if ($5 != "-") print $5; if ($6 ~ /\.args$/) print $6 } $1 == "template" { print $3 } $1 == "wave64" { print $3; if (NF > 3) print $4 }
       $1 == "phases" || $1 == "phasesx" { print $3; print $4; print $5; print $6 } $1 == "phasesx" { print $10 }' "$1/rr.txt" | sort -u
}
run() {   # run LOG COMMAND...: the command's output in WORK/LOG, shown when it fails
  local log="$WORK/$1"; shift
  python3 "$MODEL_TOOLS" run --log "$log" --timeout "${D4R_MODEL_TIMEOUT:-900}" -- "$@" ||
    fail "failed: $1 (see $log)"
}

if (( DO_RR )); then
  DLL="$RUNTIME/nvngx_dlssd.dll"
  [[ -f "$DLL" && "$(sha "$DLL")" == "$DLSSD_SHA256" ]] || fail "Ray Reconstruction models need nvngx_dlssd.dll 310.9.16 in $RUNTIME (run install.sh)"
  read -ra rr_list <<< "$(rr_models)"
  jobs=$(rr_jobs "${#rr_list[@]}")
  echo "Building the Ray Reconstruction models (${rr_list[*]}) from nvngx_dlssd.dll, $jobs at a time..."
  F_FILES='enc0-aux.bin exposure_f0.spv exposure_f1.spv exposure_f2.spv'
  build_rr_de() {   # build_rr_de NAME D|E GFX11: presets D and E in one arithmetic
    local name=$1 extra=() hip_set
    run "$name.log" env "${RR_ENV_CLEAR[@]}" "${RR_DE_ARITH[@]}" D4R_RR_GFX11="$3" D4R_RR_GFX10=0 D4R_RR_ULTRA=0 \
      bash "$KIT/engine/rr/build_native_model.sh" --dll "$DLL" "$2" "$WORK/$name"
    # RDNA 3: the prebuilt HIP network stages (d4r/kernels/rr-hip, run through vkhip), when built for this layout
    hip_set="$RUNTIME/kernels/rr-hip/$(gpu_arch)/$name"
    if (( $3 )) && [[ -f "$hip_set/rr-hip.txt" ]]; then
      if cmp -s "$hip_set/rr-hip.txt" <(python3 "$MODEL_TOOLS" rr-hip-signature "$WORK/$name"); then
        mkdir -p "$WORK/$name/hip"; cp -- "$hip_set"/*.hsaco "$WORK/$name/hip/"; extra=(hip)
        [[ ! -f "$WORK/$name/enc0_gather.spv" ]] || extra+=(enc0_gather.spv)
      else
        echo "  $name: this model's layout differs from the prebuilt HIP stages; it keeps the Vulkan stages"
      fi
    fi
    place "$name" "$WORK/$name" $(model_files "$WORK/$name") exposure_rr0.spv exposure_rr1.spv "${extra[@]}"
  }
  build_rr() {   # build_rr NAME: one model, whatever the build host's GPU or an inherited developer switch says
    case "$1" in
      rr-d) build_rr_de rr-d D 0 ;;
      rr-e) build_rr_de rr-e E 0 ;;
      rr-d-gfx11) build_rr_de rr-d-gfx11 D 1 ;;
      rr-e-gfx11) build_rr_de rr-e-gfx11 E 1 ;;
      rr-f)
        run rr-f.log env "${RR_ENV_CLEAR[@]}" "${RR_F_FP8_FLAGS[@]}" python3 "$KIT/engine/compile_rr2.py" --dll "$DLL" "$WORK/rr-f" --ptx-dir "$WORK/ptx-f"
        place rr-f "$WORK/rr-f" $(model_files "$WORK/rr-f") $F_FILES ;;
      rr-f-gfx11)
        run rr-f-gfx11.log env "${RR_ENV_CLEAR[@]}" "${RR_F_GFX11_FLAGS[@]}" python3 "$KIT/engine/compile_rr2.py" --dll "$DLL" "$WORK/rr-f-gfx11" --ptx-dir "$WORK/ptx-f"
        place rr-f-gfx11 "$WORK/rr-f-gfx11" $(model_files "$WORK/rr-f-gfx11") $F_FILES ;;
      rr-f-gfx10)   # v_dot2 software cooperative matrices
        run rr-f-gfx10.log env "${RR_ENV_CLEAR[@]}" "${RR_F_GFX10_FLAGS[@]}" python3 "$KIT/engine/compile_rr2.py" --dll "$DLL" "$WORK/rr-f-gfx10" --ptx-dir "$WORK/ptx-f"
        place rr-f-gfx10 "$WORK/rr-f-gfx10" $(model_files "$WORK/rr-f-gfx10") $F_FILES ;;
      # [RayReconstruction] Speed = fast (not bit-exact): the RDNA4 fast profile of F's fp8 model
      rr-f-fast)
        run rr-f-fast.log env "${RR_ENV_CLEAR[@]}" "${RR_F_FAST_FLAGS[@]}" python3 "$KIT/engine/compile_rr2.py" --dll "$DLL" "$WORK/rr-f-fast" --ptx-dir "$WORK/ptx-f"
        place rr-f-fast "$WORK/rr-f-fast" $(model_files "$WORK/rr-f-fast") $F_FILES ;;
      # F's RDNA3 model in this GPU's own arithmetic (compile_rr2.py D4R_RR_ULTRA=1)
      rr-f-gfx11-fast)
        run rr-f-gfx11-fast.log env "${RR_ENV_CLEAR[@]}" "${RR_F_GFX11_FAST_FLAGS[@]}" python3 "$KIT/engine/compile_rr2.py" --dll "$DLL" "$WORK/rr-f-gfx11-fast" --ptx-dir "$WORK/ptx-f"
        place rr-f-gfx11-fast "$WORK/rr-f-gfx11-fast" $(model_files "$WORK/rr-f-gfx11-fast") $F_FILES ;;
      # RDNA2's Vulkan engine route: the no-prune int8 DP4A fast model (compile_rr2.py D4R_RR_GFX10=1
      # D4R_RR_GFX10_INT8=1 with the reference QK16/ACC16 stage lists; native D3D12 only knows rr-f-gfx11-fast). No
      # calibration or prune data is needed; the omitted prune-based fastest preset is not source-reproducible. No
      # host-dependent post-processing (e.g. spirv-opt) is run on it.
      rr-f-gfx10-fast)
        run rr-f-gfx10-fast.log env "${RR_ENV_CLEAR[@]}" "${RR_F_GFX10_FAST_FLAGS[@]}" python3 "$KIT/engine/compile_rr2.py" --dll "$DLL" "$WORK/rr-f-gfx10-fast" --ptx-dir "$WORK/ptx-f"
        place rr-f-gfx10-fast "$WORK/rr-f-gfx10-fast" $(model_files "$WORK/rr-f-gfx10-fast") rdna2.txt $F_FILES ;;
      *) fail "unknown Ray Reconstruction model $1" ;;
    esac
  }
  run ptx-f.log python3 "$KIT/kernels/tools/extract_dlss_ptx.py" "$DLL" "$WORK/ptx-f"
  running=()
  for name in "${rr_list[@]}"; do
    if (( ${#running[@]} >= jobs )); then
      wait "${running[0]}" || exit 1   # run has said why; cleanup ends the others
      running=("${running[@]:1}")
    fi
    build_rr "$name" & running+=($!)
  done
  for job in "${running[@]}"; do wait "$job" || exit 1; done
  rm -rf -- "$RUNTIME/engine/rr-f-gfx10-fastest" "$RUNTIME/engine/rr-f-gfx11-fastest"   # the trimmed model of 2026-12-16 was dropped: Speed = fastest is fast
fi

if (( DO_SR )); then
  DLL="$RUNTIME/nvngx_dlss.dll"
  [[ -f "$DLL" && "$(sha "$DLL")" == "$DLSS_SHA256" ]] || fail "Super Resolution models need nvngx_dlss.dll 310.9.16 in $RUNTIME (run install.sh)"
  [[ -f "$RUNTIME/ngx/_nvngx.dll" ]] || fail "missing $RUNTIME/ngx/_nvngx.dll (run install.sh)"
  find_proton
  [[ -n "$PROTON" && -x "$PROTON/proton" ]] ||
    fail 'no Proton found: set D4R_PROTON=/path/to/proton-folder (the folder holding the proton script)'
  STEAM_ROOT="${PROTON_STEAM:-$(dirname -- "$(dirname -- "$PROTON")")}"
  [[ -d "$STEAM_ROOT/steamapps" || ! -d "$HOME/.local/share/Steam" ]] || STEAM_ROOT="$HOME/.local/share/Steam"
  # the test app beside the D3D12 pair the game uses (proxy release: the game folder; ASI release: the d4r folder)
  APP="$WORK/app"; mkdir -p "$APP"
  cp -- "$KIT/bin/d3d12_dlss_harness.exe" "$APP/"
  if [[ -f "$RUNTIME/d3d12core.dll" ]]; then
    cp -- "$RUNTIME/d3d12.dll" "$RUNTIME/d3d12core.dll" "$APP/"
  elif [[ -f "$GAME/d3d12core.dll" ]]; then
    cp -- "$GAME/d3d12.dll" "$GAME/d3d12core.dll" "$APP/"
  else
    fail "d4r's d3d12.dll / d3d12core.dll not found next to $RUNTIME"
  fi
  PTX="$WORK/ptx"
  winpath() { printf 'Z:%s' "$(printf '%s' "$1" | tr '/' '\\')"; }
  STUBS="$WORK/stubs"
  dump() {   # dump NAME PRESET PATTERN [FLAGS]: the uploads of one frame of preset PRESET in WORK/NAME/replay
    local w="$WORK/$1" stub=()
    mkdir -p "$w/replay"
    # L and M with empty network kernels (stub_network): their frame's pixels are not checked
    [[ ! -d "${STUBS:-}" || ( "$1" != l && "$1" != m ) ]] || stub=(D4R_CUDA_REPLACE_DIR="$STUBS")
    # CPU input polling: the replay dump synchronizes and reads device memory at every launch, which the GPU-side
    # input wait does not allow (NGX's output came out empty)
    printf '  rendering one frame with model %s through d4r (%s)...\n' "$1" "$(basename "$PROTON")"
    (cd "$APP" && python3 "$MODEL_TOOLS" run --log "$w/run.log" --timeout "${D4R_MODEL_TIMEOUT:-900}" -- \
      env STEAM_COMPAT_CLIENT_INSTALL_PATH="$STEAM_ROOT" STEAM_COMPAT_DATA_PATH="$WORK/prefix" \
      PROTON_FORCE_NVAPI=1 DXVK_NVAPI_GPU_ARCH=AD100 WINEDLLOVERRIDES='d3d12=n,b;d3d12core=n,b' \
      D4R_ENGINE=0 D4R_SHIM_GPU_INPUT_WAIT=0 "${stub[@]}" D4R_DLSS_PRESET="$2" D4R_HARNESS_CREATE_FLAGS="${4:-0x4B}" D4R_SHIM_LOG="$(winpath "$w/shim.log")" \
      D4R_CUDA_TRACE="$(winpath "$w/cuda.log")" D4R_CUDA_VERBOSE=1 \
      D4R_CUDA_REPLAY_DUMP_DIR="$w/replay" D4R_CUDA_REPLAY_DUMP_LIMIT=60 \
      "$PROTON/proton" run "$APP/d3d12_dlss_harness.exe" "$(winpath "$RUNTIME/nvngx.dll")" "$(winpath "$w/out.raw")" \
      1 640 360 1280 720) || fail "model $1: capture process failed; diagnostics in $w"
    if ! python3 "$MODEL_TOOLS" capture "$w" "$1" ${stub[@]:+--stubbed}; then
      [[ ! -f "$w/shim.log" ]] || tail -n 15 "$w/shim.log" >&2
      fail "model $1: incomplete or invalid test frame (diagnostics in $w)"
    fi
  }
  mkdir -p "$WORK/prefix"
  models=" $(sr_models) "
  echo "Building the Super Resolution models ($(sr_models)) from what NGX uploads..."
  run ptx.log python3 "$KIT/kernels/tools/extract_dlss_ptx.py" "$DLL" "$PTX"
  if [[ "$models" == *" m "* || "$models" == *" l "* ]] && stub_network; then
    run stubs.log python3 "$MODEL_TOOLS" stub-ptx "$DLL" "$STUBS"
  fi
  # Each test frame compiles its DLSS kernels in one thread, so the frames render at the same time; the first
  # renders alone because it creates the Proton prefix. A model is built as soon as its frame is done.
  declare -A JOBS
  start() { dump "$@" & JOBS[$1]=$!; }
  finish() { wait "${JOBS[$1]}" || exit 1; }   # dump has said why
  # presets E and F (DLSS 3's CNN): LDR with render-size motion (the model serves every flag set)
  dump e 5 cuda_engine_input_kernel_rel 0xa
  start f 6 cuda_engine_input_kernel_rel 0xa
  start k 11 dltss_pwin_dec0_layer
  [[ "$models" != *" l "* ]] || start l 12 'rrlite_enc0_4x4_mvlo_hdr$'
  [[ "$models" != *" m "* ]] || start m 13 rrlite_enc0_4x4_mvlo_hdr_folded
  for c in "e E" "f F"; do
    set -- $c
    [[ $1 == e ]] || finish "$1"
    run "$1.log" python3 "$KIT/engine/compile_sr_e.py" "$WORK/$1/replay" "$DLL" "$WORK/$1-out" --preset "$2" --ptx-dir "$PTX"
    place "$1" "$WORK/$1-out" $(ls "$WORK/$1-out")
    rm -rf -- "${WORK:?}/$1"
  done
  finish k
  run k-extract.log python3 "$KIT/engine/extract_k.py" "$WORK/k/replay" "$WORK/k/model"
  run k-lut.log python3 "$KIT/engine/prepare_k.py" "$WORK/k" "$WORK/k/case" --lut-only
  # RDNA3 and RDNA4 vkhip use these same captured weights and the shipped native kernels: the fast set by default and,
  # when the release has it, the accuracy set too ([Kernels] PreferAccuracy; byte-identical to the CUDA backend).
  hip_args=()
  arch=$(gpu_arch)
  if [[ ( "$arch" == gfx11[05][0-3] || "$arch" == gfx120[01] ) &&
        -f "$RUNTIME/kernels/$arch/dltss_pwin_enc0_layer.hsaco" ]]; then
    # the release's dataflow sets when it has both (kernels/<target>-pwin-hip: the same layers, which vkhip chains
    # without barriers; compile_k.py takes some layers of hip/ from the accuracy set, so the two go together)
    k_set="$RUNTIME/kernels/$arch" k_accuracy="$RUNTIME/kernels/accuracy/$arch"
    if [[ -f "$RUNTIME/kernels/$arch-pwin-hip/dltss_pwin_enc0_layer.hsaco" &&
          -f "$RUNTIME/kernels/accuracy/$arch-pwin-hip/dltss_pwin_enc0_layer.hsaco" ]]; then
      k_set+="-pwin-hip" k_accuracy+="-pwin-hip"
    fi
    hip_args=(--hip "$k_set" --capture "$WORK/k")
    if [[ -f "$k_accuracy/dltss_pwin_enc0_layer.hsaco" ]]; then
      hip_args+=(--hip-accuracy "$k_accuracy")
    fi
  fi
  # RDNA2: K, L and M with the v_dot2 network made for it (docs/rdna2-speedups.md); --exact keeps the standard builds
  rdna2=()
  [[ "$arch" != gfx103* ]] || (( RR_EXACT )) || rdna2=(--rdna2)
  for v in k k-ldr; do
    run "$v.log" python3 "$KIT/engine/compile_k.py" "$WORK/k/model" "$WORK/k/case/lut.bin" "$WORK/$v-out" \
      "${hip_args[@]}" "${rdna2[@]}" $([[ $v == k-ldr ]] && echo --ldr)
    place "$v" "$WORK/$v-out" $(ls "$WORK/$v-out")
  done
  rm -rf -- "$WORK/k"
  for m in l m; do
    [[ "$models" == *" $m "* ]] || continue
    finish "$m"
    for v in "$m" "$m-ldr"; do
      # RDNA3: M's and L's native layers for vkhip, from the same uploads (docs/experimental-vkhip.md). Not on RDNA4:
      # the Vulkan stages are closer to NVIDIA's pixels there (exact, or 50-60 dB with [DLSS] Speed = fast; the
      # native layers about 45).
      # (the release's dataflow set when it has one: kernels/<target>-swin-hip, the same layers, which vkhip chains
      # without barriers)
      m_set="$RUNTIME/kernels/$arch"
      [[ -f "$RUNTIME/kernels/$arch-swin-hip/rrlite_enc1_4x4.hsaco" ]] && m_set="$RUNTIME/kernels/$arch-swin-hip"
      m_hip=()
      [[ "$arch" == gfx11[05][0-3] && -f "$m_set/rrlite_enc1_4x4.hsaco" &&
         ( $m == m || -f "$m_set/rrlite_enc0l_net.hsaco" ) ]] && m_hip=(--hip "$m_set")
      run "$v.log" python3 "$KIT/engine/compile_m.py" "$WORK/$m" "$WORK/$v-out" "${m_hip[@]}" "${rdna2[@]}" $([[ $v == *-ldr ]] && echo --ldr)
      place "$v" "$WORK/$v-out" $(ls "$WORK/$v-out")
    done
    rm -rf -- "${WORK:?}/$m"
  done
fi
printf 'Engine models are in %s/engine.\n' "$RUNTIME"
