#!/usr/bin/env bash
# Puts the engine-model builder into a release's d4r folder: d4r/tools/build-engine-models.sh (install.sh runs it)
# and d4r/tools/models/ with d4r's model compilers and shader sources, the D3D12 test app and glslangValidator.
# Only d4r's own code and Khronos' glslang go in; the models are built on the user's machine from their DLLs.
#
# usage: scripts/stage_engine_kit.sh D4R_FOLDER
#   D4R_GLSLANG      glslang release archive or extracted folder (bin/glslangValidator; Khronos 16.6.0 tested)
#   D4R_GLSLANG_LICENSE  its LICENSE.txt (the release archives have none; the tag's LICENSE.txt in KhronosGroup/glslang)
#   D4R_HARNESS_EXE  the D3D12 test app (default build/d3d12_dlss_harness.exe, scripts/build_d3d12_dlss_harness.sh)
#   D4R_KIT_PLATFORM linux (default), or windows: the native Windows builder instead (d4r/tools/build-engine-models.py,
#                    which install.ps1 runs), the Vulkan test app (default build/vulkan_dlss_harness.exe),
#                    glslangValidator.exe, and dxc for the D3D12 shaders every Windows model gets:
#   D4R_DXC          (windows) DirectX Shader Compiler release archive or extracted folder (bin/x64/dxc.exe,
#                    dxcompiler.dll, dxil.dll and its LICENSE-*.txt; 1.9.2609 tested)
#   D4R_VCRUNTIME_DIR  (windows) Visual Studio's x64 Microsoft.VC14*.CRT redistributable folder: glslangValidator.exe
#                    needs its C++ runtime, put beside it (app-local, as Visual Studio's redistribution terms allow)
#                    default: the newest one in a Visual Studio installation
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
D4R="$(realpath "${1:?usage: stage_engine_kit.sh D4R_FOLDER}")"
PLATFORM="${D4R_KIT_PLATFORM:-linux}"
case "$PLATFORM" in
  linux) HARNESS="${D4R_HARNESS_EXE:-$ROOT/build/d3d12_dlss_harness.exe}" ;;
  windows) HARNESS="${D4R_HARNESS_EXE:-$ROOT/build/vulkan_dlss_harness.exe}"
           : "${D4R_DXC:?set D4R_DXC to a DirectX Shader Compiler release (dxc_2026_09_29.zip)}" ;;
  *) echo "D4R_KIT_PLATFORM must be linux or windows" >&2; exit 2 ;;
esac
: "${D4R_GLSLANG:?set D4R_GLSLANG to a glslang release (glslang-16.6.0-linux-x86_64-release.tar.gz)}"
: "${D4R_GLSLANG_LICENSE:?set D4R_GLSLANG_LICENSE to the LICENSE.txt of glslang}"
[[ -f "$HARNESS" ]] || { echo "missing $HARNESS (scripts/build_d3d12_dlss_harness.sh, build_vulkan_dlss_harness.sh)" >&2; exit 2; }
KIT="$D4R/tools/models"
rm -rf "$KIT"
mkdir -p "$KIT/bin" "$KIT/engine/rr" "$KIT/engine/rr/ultra" "$KIT/engine/sr" "$KIT/engine/cnn_sr" "$KIT/kernels/tools" "$KIT/kernels/rr" "$KIT/vulkan" "$D4R/licenses"
copy() {   # copy SRC_DIR DST_DIR PATTERN...: never tests
  local src=$1 dst=$2 pat f
  shift 2
  for pat in "$@"; do
    for f in "$ROOT/$src"/$pat; do
      [[ -f "$f" ]] || continue
      case "$(basename "$f")" in test_*) continue ;; esac
      cp "$f" "$dst/"
    done
  done
}
copy engine "$KIT/engine" '*.py' '*.comp' '*.glsl' 'm_tok8_ranges.txt'
copy engine/rr "$KIT/engine/rr" '*.py' '*.comp' '*.glsl' '*.txt' '*.npy' '*.npz' '*.sh'
copy engine/rr/ultra "$KIT/engine/rr/ultra" '*.comp' '*.glsl'   # [RayReconstruction] Speed = fast, and the exact RDNA3 model on Linux
copy engine/cnn_sr "$KIT/engine/cnn_sr" '*.glsl'
copy engine/sr "$KIT/engine/sr" '*.comp' '*.glsl'
copy kernels/tools "$KIT/kernels/tools" '*.py'
copy kernels/rr "$KIT/kernels/rr" '*.py'
copy vulkan "$KIT/vulkan" '*.py'   # ptx2glsl.py: engine/rr/ptx2rr.py builds on it
# the model compilers import these test modules' packing helpers
cp "$ROOT/engine/test_k.py" "$ROOT/engine/test_m.py" "$KIT/engine/"
cp "$ROOT/engine/rr/test_layer.py" "$KIT/engine/rr/"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
GL="$D4R_GLSLANG"
if [[ -f "$GL" ]]; then
  mkdir -p "$TMP/glslang"
  case "$GL" in *.zip) unzip -q "$GL" -d "$TMP/glslang" ;; *) tar xf "$GL" -C "$TMP/glslang" ;; esac
  GL="$TMP/glslang"
fi
cp "$D4R_GLSLANG_LICENSE" "$D4R/licenses/glslang-LICENSE.txt"
cp "$ROOT/packaging/model_tools.py" "$KIT/model_tools.py"
if [[ "$PLATFORM" == windows ]]; then
  # the D3D12 shaders' sources: d4r's HLSL, its headers and the HLSL builders (hlsl_build.py includes engine/
  # and engine/d3d12)
  mkdir -p "$KIT/engine/d3d12"
  copy engine "$KIT/engine" '*.h'
  copy engine/d3d12 "$KIT/engine/d3d12" '*.py' '*.hlsl' '*.hlsli' '*.h' '*.comp'
  # RDNA3's Ray Reconstruction F networks as HIP code objects (packaging/build_rr_hip.py, which the builder runs when a
  # HIP compiler is at hand: the AMD HIP SDK, or the one below)
  cp "$ROOT/packaging/build_rr_hip.py" "$KIT/build_rr_hip.py"
  cp "$ROOT/kernels/rr/glsl_hip.h" "$ROOT/kernels/rr/glsl_hip_hybrid.h" "$ROOT/kernels/rr/hip_freestanding.h" "$KIT/kernels/rr/"
  # D4R_HIP_COMPILER (optional): a ROCm folder (the AMD HIP SDK, or TheRock's rocm-sdk-core) whose compiler the release
  # carries in tools/models/hip: only what a device-only compile without a C++ library needs (clang++, lld, clang's
  # headers, HIP's headers, the device libraries; about 180 MB). D4R_HIP_COMPILER_LICENSES: a folder of its license
  # texts, copied to licenses/hip-*
  if [[ -n "${D4R_HIP_COMPILER:-}" ]]; then
    [[ -d "${D4R_HIP_COMPILER_LICENSES:-}" ]] || { echo "D4R_HIP_COMPILER needs D4R_HIP_COMPILER_LICENSES (its license texts)" >&2; exit 2; }
    HC="$D4R_HIP_COMPILER"; LB="$HC/lib/llvm/bin"; [[ -f "$LB/clang++.exe" ]] || LB="$HC/bin"
    RES="$(ls -d "$LB"/../lib/clang/*/include | tail -1)"; BC="$HC/lib/llvm/amdgcn/bitcode"; [[ -d "$BC" ]] || BC="$HC/amdgcn/bitcode"
    [[ -f "$LB/clang++.exe" && -f "$LB/lld.exe" && -d "$RES" && -d "$HC/include/hip" && -d "$BC" && -f "$HC/bin/.hipVersion" ]] ||
      { echo "D4R_HIP_COMPILER: $HC is not a ROCm folder with clang++, lld, headers and device libraries" >&2; exit 2; }
    H="$KIT/hip"; V="$(basename "$(dirname "$RES")")"
    mkdir -p "$H/bin" "$H/lib/clang/$V" "$H/include" "$H/amdgcn"
    cp "$LB/clang++.exe" "$LB/lld.exe" "$HC/bin/.hipVersion" "$H/bin/"   # (.hipVersion: clang's HIP version check)
    cp -r "$RES" "$H/lib/clang/$V/"
    cp -r "$HC/include/hip" "$H/include/"
    cp -r "$BC" "$H/amdgcn/"
    for f in "$D4R_HIP_COMPILER_LICENSES"/*; do cp "$f" "$D4R/licenses/hip-$(basename "$f")"; done
  fi
  cp "$HARNESS" "$KIT/bin/vulkan_dlss_harness.exe"
  cp "$GL/bin/glslangValidator.exe" "$KIT/bin/glslangValidator.exe"
  # the newest runtime (by its MSVC version): newer runtimes serve programs built with older toolsets
  CRT="${D4R_VCRUNTIME_DIR:-$(ls -d "/c/Program Files/Microsoft Visual Studio"/*/*/VC/Redist/MSVC/*/x64/Microsoft.VC14*.CRT 2>/dev/null |
    awk -F/ '{ print $(NF-2) "\t" $0 }' | sort -V | tail -1 | cut -f2)}"
  [[ -f "$CRT/vcruntime140.dll" ]] || { echo "no Visual C++ runtime folder (set D4R_VCRUNTIME_DIR)" >&2; exit 2; }
  for f in msvcp140.dll vcruntime140.dll vcruntime140_1.dll; do cp "$CRT/$f" "$KIT/bin/$f"; done
  DXC="$D4R_DXC"
  if [[ -f "$DXC" ]]; then
    # Microsoft's archive names its entries with backslashes, which unzip only warns about (exit status 1)
    "$(command -v python3 || command -v python)" -c '
import sys, zipfile
from pathlib import Path
with zipfile.ZipFile(sys.argv[1]) as z:
    for i in z.infolist():
        if not i.is_dir():
            p = Path(sys.argv[2], *i.filename.replace("\\", "/").split("/"))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(z.read(i))' "$DXC" "$TMP/dxc"
    DXC="$TMP/dxc"
  fi
  for f in dxc.exe dxcompiler.dll dxil.dll; do cp "$DXC/bin/x64/$f" "$KIT/bin/$f"; done
  for f in LICENSE-LLVM.txt LICENSE-MS.txt LICENCE-MIT.txt; do cp "$DXC/$f" "$D4R/licenses/dxc-$f"; done
  cp "$ROOT/packaging/build_engine_models.py" "$D4R/tools/build-engine-models.py"
else
  cp "$HARNESS" "$KIT/bin/d3d12_dlss_harness.exe"
  cp "$GL/bin/glslangValidator" "$KIT/bin/glslangValidator"
  chmod +x "$KIT/bin/glslangValidator"
  cp "$ROOT/packaging/build_engine_models.sh" "$D4R/tools/build-engine-models.sh"
  chmod +x "$D4R/tools/build-engine-models.sh"
fi
printf 'Staged the engine-model builder in %s (%s)\n' "$D4R/tools" "$(du -sh "$D4R/tools" | cut -f1)"
