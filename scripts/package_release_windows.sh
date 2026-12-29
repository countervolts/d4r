#!/usr/bin/env bash
# Builds the native Windows release: a zip whose contents are extracted into the folder that holds a game's main
# .exe, like an OptiScaler release (packaging/WINDOWS_README.txt describes the result). The Windows counterpart of
# scripts/package_release.sh's installer variant: NVIDIA's DLLs are not included, the native kernels (with the
# texture kernels built from NVIDIA's PTX) are. install.cmd (install.ps1) downloads NVIDIA's pinned DLLs and builds
# the native D3D12 engine's models from them on the user's machine (packaging/build_engine_models.py): Ray
# Reconstruction D/E/F and Super Resolution K, M and L. Runs in Git Bash (or MSYS2) on Windows.
#
# usage: scripts/package_release_windows.sh [OUT_DIR]          (default: dist/)
#
# D4R_INSTALL_MODE=asi builds d4r-<version>-windows-asi.zip instead: d4r as a plugin (d4r.asi) for a stock OptiScaler
# nightly the user already has. It holds d4r.asi, d4r/, install/uninstall.cmd/.ps1 and D4R_README.txt, nothing of
# OptiScaler, and needs none of the D4R_OPTISCALER* inputs.
#
# Inputs (environment):
#   D4R_INSTALL_MODE proxy (default), or asi
#   D4R_OPTISCALER   OptiScaler v10 archive (.7z/.zip) or extracted folder;
#                    default: checksum-pinned packaging/optiscaler-release.json
#   D4R_OPTISCALER_LICENSE  OptiScaler's LICENSE (GPL-3.0) text                     (required)
#   D4R_OPTISCALER_BUILD  its OptiScaler.dll and INI rebuilt with patches/optiscaler-windows (Visual Studio 2022)
#                    default: scripts/build_optiscaler_windows.sh's output, built when missing
#   D4R_ZLUDA_DIR    Windows ZLUDA build with patches/zluda applied (nvcuda.dll)     (required)
#   D4R_ZLUDA_SRC    ZLUDA source checkout, for its license files      default: D4R_ZLUDA_DIR/../..
#   D4R_GLSLANG      glslang Windows release archive or folder (bin/glslangValidator.exe), and
#   D4R_GLSLANG_LICENSE  its LICENSE.txt                                             (scripts/stage_engine_kit.sh)
#   D4R_DXC          DirectX Shader Compiler release archive or folder              (scripts/stage_engine_kit.sh)
#   D4R_VCRUNTIME_DIR  Visual C++ runtime for glslangValidator.exe                  (scripts/stage_engine_kit.sh)
#   D4R_AGS          AMD's AGS SDK 6.3.1: a folder with amd_ags_x64.dll and LICENSE.txt (MIT), from
#                    https://github.com/GPUOpen-LibrariesAndSDKs/AGS_SDK            (required; not for asi)
#   D4R_PYTHON_DIR   the installer's Python: python.org's embeddable zip and numpy's wheel, which install.ps1 pins;
#                    those it lacks are downloaded into it              default: ~/.cache/d4r-python
# DLSS Frame Generation (d4r\fg\dlssg; install.ps1 downloads NVIDIA's DLLs and translates their kernels):
#   D4R_SPIRV_VAL    SPIRV-Tools' spirv-val.exe for the kernel translator     default: $VULKAN_SDK/Bin/spirv-val.exe
#   D4R_SPIRV_OPT    SPIRV-Tools' spirv-opt.exe for the engine model builder     default: spirv-val.exe's folder
#   D4R_SPIRV_TOOLS_LICENSE  its LICENSE (Apache-2.0)                                                       (required)
# The native kernels (scripts/stage_native_kernels.sh):
#   D4R_ROCM_DIR     AMD HIP SDK with clang                             default: the newest C:/ROCm/<version>
#   D4R_GPU_ARCHS    GPU targets                     default gfx1030-gfx1036, gfx1100-gfx1103, gfx1200, gfx1201
#   D4R_BUNDLE_DLSS  nvngx_dlss.dll 310.9.16 (install.ps1's pin) for the texture kernels and the kernel manifest;
#   D4R_BUNDLE_DLSSD nvngx_dlssd.dll 310.9.16 (install.ps1's pin) for the Ray Reconstruction texture kernels;
#                    default: install.ps1's verified copies in %LOCALAPPDATA%\d4r\nvidia. Never packaged.
#   D4R_BUNDLE_TEX   texture kernels, <target folder>/ and accuracy/<target folder>/: those it lacks are built into it
#                    (default: a temporary folder; keep one to reuse the slow part between releases)
#   D4R_ZLUDA_EMIT   ZLUDA's d4r_emit.exe (`cargo build --release -p ptx --example d4r_emit` in the patched ZLUDA)
#                    default: D4R_ZLUDA_DIR/examples/d4r_emit.exe
#   D4R_LLVM_AS      the llvm-as of ZLUDA's LLVM (the HIP SDK's clang is newer; kernels/tex/build_tex.sh)
#                    default: the newest one in D4R_ZLUDA_SRC/target/release/build/llvm_zluda-*/out/build/bin
#   D4R_PACKAGE_KERNEL_JOBS  independent target builds at once (default 1)
# Other:
#   D4R_SKIP_BUILD=1 packages the shim, CUDA bridge, NVAPI and Vulkan test app already in build/
#   D4R_STRIP        strip (binutils), for the shim, bridge and NVAPI's debug information   default: MSYS2's
#   D4R_BUILD_INFO   build-toolchain/provenance text for d4r/source/BUILD_INFO.txt   default: the tools found here
#   SOURCE_DATE_EPOCH  timestamp given to every packaged file                default: the last commit's
#   D4R_VERSION      the name's version (a nightly: nightly-YYYYMMDD)       default: packaging/VERSION
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$(realpath -m "${1:-$ROOT/dist}")"
VERSION="${D4R_VERSION:-$(cat "$ROOT/packaging/VERSION")}"
NAME="d4r-$VERSION-windows"
INSTALL_MODE="${D4R_INSTALL_MODE:-proxy}"
case "$INSTALL_MODE" in
  proxy) ;;
  asi) NAME="$NAME-asi" ;;
  *) echo "D4R_INSTALL_MODE must be proxy or asi" >&2; exit 2 ;;
esac
STAGE="$OUT/$NAME"
: "${D4R_ZLUDA_DIR:?set D4R_ZLUDA_DIR to the Windows ZLUDA build (target/release with nvcuda.dll)}"
[[ "$INSTALL_MODE" == asi ]] || : "${D4R_OPTISCALER_LICENSE:?set D4R_OPTISCALER_LICENSE to OptiScaler\'s GPL-3.0 license text}"
if [[ "$INSTALL_MODE" == proxy ]]; then
  : "${D4R_AGS:?set D4R_AGS to the folder with AGS 6.3.1\'s amd_ags_x64.dll and LICENSE.txt}"
  AGS_SHA256=482b241ea855fdd59aaa7687c385ce4165b5340857e6a0e6d15ba27ecb65ee70
  [[ -f "$D4R_AGS/LICENSE.txt" && "$(sha256sum < "$D4R_AGS/amd_ags_x64.dll" | cut -d' ' -f1)" == "$AGS_SHA256" ]] ||
    { echo "D4R_AGS must hold AGS 6.3.1's amd_ags_x64.dll and its LICENSE.txt" >&2; exit 2; }
fi
ZLUDA_SRC="${D4R_ZLUDA_SRC:-$D4R_ZLUDA_DIR/../..}"
PYTHON="$(command -v python3 || command -v python)"
export PYTHON
[[ "$INSTALL_MODE" == asi ]] || D4R_OPTISCALER="${D4R_OPTISCALER:-$("$PYTHON" "$ROOT/scripts/fetch_optiscaler.py")}"
newest() { ls -d $1 2>/dev/null | sort -V | tail -1; }   # newest PATTERN: the last match by version order
# MSYS2's MinGW toolchain, which the build scripts and BUILD_INFO use, when this shell does not have it
command -v "${MINGW_CXX:-x86_64-w64-mingw32-g++}" >/dev/null || PATH="/c/msys64/mingw64/bin:$PATH"
ROCM="${D4R_ROCM_DIR:-$(newest '/c/ROCm/*')}"
STRIP="${D4R_STRIP:-$(command -v strip || newest '/c/msys64/mingw64/bin/strip.exe')}"
export D4R_ZLUDA_EMIT="${D4R_ZLUDA_EMIT:-$D4R_ZLUDA_DIR/examples/d4r_emit.exe}"
export D4R_LLVM_AS="${D4R_LLVM_AS:-$(newest "$ZLUDA_SRC/target/release/build/llvm_zluda-*/out/build/bin/llvm-as.exe")}"
NVIDIA_CACHE="$(cygpath -u "${LOCALAPPDATA:-$HOME/AppData/Local}")/d4r/nvidia"
export D4R_BUNDLE_DLSS="${D4R_BUNDLE_DLSS:-$NVIDIA_CACHE/nvngx_dlss.dll}"
export D4R_BUNDLE_DLSSD="${D4R_BUNDLE_DLSSD:-$NVIDIA_CACHE/nvngx_dlssd.dll}"
export D4R_DLSS_DLLS="$(cygpath -u "$D4R_BUNDLE_DLSS")"   # a colon-separated list: no drive letter

if [[ "${D4R_SKIP_BUILD:-0}" != 1 ]]; then
  D4R_VERSION="$VERSION" "$ROOT/scripts/build_d4r_nvngx_shim.sh" >/dev/null
  "$ROOT/scripts/build_windows_nvcuda_bridge.sh" >/dev/null
  "$ROOT/scripts/build_windows_nvapi.sh" >/dev/null
  "$ROOT/scripts/build_vulkan_dlss_harness.sh" >/dev/null
  "$ROOT/fg/dlssg/host/build.sh" >/dev/null
fi
for f in "$ROOT/build/d4r_nvngx.dll" "$ROOT/build/windows-nvcuda/nvcuda.dll" "$ROOT/build/windows-nvapi/nvapi64.dll" \
         "$ROOT/build/vulkan_dlss_harness.exe" "$D4R_ZLUDA_DIR/nvcuda.dll" "$D4R_ZLUDA_EMIT" \
         "$D4R_LLVM_AS" "$ROCM/lib/llvm/bin/clang++.exe" "$STRIP" "$D4R_BUNDLE_DLSS" "$D4R_BUNDLE_DLSSD"; do
  [[ -f "$f" ]] || { echo "missing $f" >&2; exit 2; }
done
[[ "$INSTALL_MODE" == asi || -f "$D4R_OPTISCALER_LICENSE" ]] || { echo "missing $D4R_OPTISCALER_LICENSE" >&2; exit 2; }
# The kernels are built from, and their manifest accepts, the DLLs install.ps1 downloads: refuse others.
pinned() { sed -n "s/^\$$1 = '\([0-9a-f]*\)'.*/\1/p" "$ROOT/install.ps1"; }
# hashed from stdin: sha256sum escapes a file name with a backslash (a Windows path) by prefixing the hash with "\"
[[ "$(sha256sum < "$D4R_BUNDLE_DLSS" | cut -d' ' -f1)" == "$(pinned DlssSha256)" ]] ||
  { echo "D4R_BUNDLE_DLSS must be the DLSS DLL pinned in install.ps1" >&2; exit 2; }
[[ "$(sha256sum < "$D4R_BUNDLE_DLSSD" | cut -d' ' -f1)" == "$(pinned DlssdSha256)" ]] ||
  { echo "D4R_BUNDLE_DLSSD must be the DLSS Ray Reconstruction DLL pinned in install.ps1" >&2; exit 2; }

# The installer's Python, unmodified, by install.ps1's pins (its URLs name the files)
PYTHON_DIR="${D4R_PYTHON_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/d4r-python}"
PYTHON_VERSION="$(sed -n "s/^\$PythonVersion = '\([0-9.]*\)'.*/\1/p" "$ROOT/install.ps1")"
python_file() {   # python_file PIN: the path of PIN's archive (Python, Numpy), downloaded when missing, verified
  local url file
  url="$(sed -n "s/^\$$1Url = [\"']\(.*\)[\"'].*/\1/p" "$ROOT/install.ps1" | tr -d '\r')"
  url="${url//\$PythonVersion/$PYTHON_VERSION}"
  file="$PYTHON_DIR/${url##*/}"
  if [[ ! -f "$file" ]]; then
    mkdir -p "$PYTHON_DIR"
    curl -fsSL --retry 3 -o "$file.part" "$url" && mv "$file.part" "$file" || { echo "could not download $url" >&2; return 1; }
  fi
  [[ "$(sha256sum < "$file" | cut -d' ' -f1)" == "$(pinned "$1Sha256")" ]] ||
    { echo "$file is not the file pinned in install.ps1" >&2; return 1; }
  printf '%s\n' "$file"
}
PYTHON_ZIP="$(python_file Python)" || exit 2
NUMPY_WHEEL="$(python_file Numpy)" || exit 2

rm -rf "$STAGE"
mkdir -p "$STAGE/d4r/zluda" "$STAGE/d4r/nvapi" "$STAGE/d4r/ngx" "$STAGE/d4r/licenses" "$STAGE/d4r/source"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# OptiScaler, as dxgi.dll with its INI preconfigured for d4r
if [[ "$INSTALL_MODE" == proxy ]]; then
if [[ -d "$D4R_OPTISCALER" ]]; then
  OPTI="$D4R_OPTISCALER"
else
  OPTI="$TMP/optiscaler"
  mkdir -p "$OPTI"
  case "$D4R_OPTISCALER" in
    *.7z) if command -v 7z >/dev/null; then 7z x -y -o"$OPTI" "$D4R_OPTISCALER" >/dev/null
          else "$SYSTEMROOT/System32/tar.exe" -x -f "$(cygpath -w "$D4R_OPTISCALER")" -C "$(cygpath -w "$OPTI")"; fi ;;
    *.zip) unzip -q -o "$D4R_OPTISCALER" -d "$OPTI" ;;
    *) echo "D4R_OPTISCALER must be a .7z, a .zip or a folder" >&2; exit 2 ;;
  esac
fi
# Upstream v10 turns DLSS off on every non-NVIDIA GPU under native Windows: dxgi.dll and the INI come from the
# release's source commit with patches/optiscaler-windows (Spoofing.ForceNvidia), the rest from the release.
OPTI_BUILD="${D4R_OPTISCALER_BUILD:-$("$ROOT/scripts/build_optiscaler_windows.sh")}"
# OptiScaler.ini stays the release's own; install.ps1 writes d4r's values (d4r\optiscaler.settings) into it
"$PYTHON" "$ROOT/scripts/stage_optiscaler.py" --patched "$OPTI_BUILD" --stock-ini "$OPTI" "$STAGE" \
  "$ROOT/packaging/optiscaler-windows.settings"
fi

# d4r itself: the shim, which runs the native D3D12 engine in the game; the CUDA bridge, ZLUDA and NVAPI, which
# run NGX's CUDA backend for what the engine does not cover and for the model builder's test frames. Their debug
# information stays out of the release (the shim's is most of its size).
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(git -C "$ROOT" log -1 --format=%ct)}"   # strip stamps PE files with it
"$STRIP" -o "$STAGE/d4r/nvngx.dll" "$ROOT/build/d4r_nvngx.dll"
if [[ "$INSTALL_MODE" == asi ]]; then
  cp "$STAGE/d4r/nvngx.dll" "$STAGE/d4r.asi"   # the same DLL: OptiScaler loads the .asi, NGX and the model builder nvngx.dll
  cp "$ROOT/packaging/windows/optiscaler_plugin.ps1" "$ROOT/packaging/plugin.settings" "$STAGE/d4r/"
fi
# d3dhip's network (built with the shim when a HIP SDK is present); the shim loads it on first use
if [[ -f "$ROOT/build/d4r_hip_net.dll" ]]; then
  "$STRIP" -o "$STAGE/d4r/d4r_hip_net.dll" "$ROOT/build/d4r_hip_net.dll"
fi
"$STRIP" -o "$STAGE/d4r/nvcuda.dll" "$ROOT/build/windows-nvcuda/nvcuda.dll"
"$STRIP" -o "$STAGE/d4r/nvapi/nvapi64.dll" "$ROOT/build/windows-nvapi/nvapi64.dll"
cp "$D4R_ZLUDA_DIR/nvcuda.dll" "$STAGE/d4r/zluda/nvcuda.dll"
# a ZLUDA built with llvm-mingw (scripts/windows/build-zluda-windows.ps1) imports its C++ runtime from beside it
for runtime in libc++.dll libunwind.dll; do
  [[ -f "$D4R_ZLUDA_DIR/$runtime" ]] && cp "$D4R_ZLUDA_DIR/$runtime" "$STAGE/d4r/zluda/$runtime"
done
# AMD's AGS, for the driver's game profiles (tools/windows/driver_profile.h, d4r.ini [Driver]): full release only
if [[ "$INSTALL_MODE" == proxy ]]; then
  mkdir -p "$STAGE/d4r/ags" "$STAGE/d4r/licenses"
  cp "$D4R_AGS/amd_ags_x64.dll" "$STAGE/d4r/ags/amd_ags_x64.dll"
  cp "$D4R_AGS/LICENSE.txt" "$STAGE/d4r/licenses/AGS-LICENSE.txt"
fi
cp "$ROOT/packaging/d4r.ini" "$STAGE/d4r/d4r.ini"
# d4r-check looks for the full release's dxgi.dll and NvngxPath; the plugin's installer checks its OptiScaler itself
[[ "$INSTALL_MODE" == asi ]] || cp "$ROOT/packaging/d4r-check.ps1" "$ROOT/packaging/d4r-check.cmd" "$STAGE/d4r/"
printf 'install.cmd puts NVIDIA'"'"'s NGX runtime, _nvngx.dll, in this folder.\r\n' > "$STAGE/d4r/ngx/README.txt"
cp "$ROOT/install.ps1" "$ROOT/install.cmd" "$ROOT/uninstall.ps1" "$ROOT/uninstall.cmd" "$STAGE/"
D4R_KIT_PLATFORM=windows "$ROOT/scripts/stage_engine_kit.sh" "$STAGE/d4r"
# the installer's Python (install.ps1 unpacks it into its cache); not in d4r/tools, whose files key the built models
mkdir -p "$STAGE/d4r/python"
cp "$PYTHON_ZIP" "$NUMPY_WHEEL" "$STAGE/d4r/python/"

# DLSS Frame Generation on RDNA3 / RDNA4: the DLSS-G host with its native D3D12 cubin executor, the PTX scanner, the
# kernel translator with its T1 kernels and spirv-val; install.ps1 (d4r\tools\fg_install.py) downloads NVIDIA's DLSS-G
# DLLs and Streamline and translates their kernels on the user's machine. No NVIDIA file is packaged.
SPIRV_VAL="${D4R_SPIRV_VAL:-${VULKAN_SDK:+$VULKAN_SDK/Bin/spirv-val.exe}}"
# the engine model builder's spirv-opt (RR F's and preset L's <stage>_llpc.spv for AMD's Windows driver), same
# SPIRV-Tools release and license as spirv-val
SPIRV_OPT="${D4R_SPIRV_OPT:-${SPIRV_VAL:+$(dirname "$SPIRV_VAL")/spirv-opt.exe}}"
[[ -f "$SPIRV_OPT" ]] || { echo "missing spirv-opt.exe (set D4R_SPIRV_OPT or VULKAN_SDK)" >&2; exit 2; }
cp "$SPIRV_OPT" "$STAGE/d4r/tools/models/bin/spirv-opt.exe"
: "${D4R_SPIRV_TOOLS_LICENSE:?set D4R_SPIRV_TOOLS_LICENSE to SPIRV-Tools\' LICENSE (Apache-2.0)}"
FG="$STAGE/d4r/fg/dlssg"
for f in "$ROOT/fg/dlssg/host/build/nvngx.dll_dlssg_host.dll" "$ROOT/fg/dlssg/host/build/nvxrt-scan.exe" "$SPIRV_VAL"; do
  [[ -f "$f" ]] || { echo "missing $f (fg/dlssg/host/build.sh; D4R_SPIRV_VAL)" >&2; exit 2; }
done
mkdir -p "$FG/bin" "$FG/tools" "$FG/translator" "$FG/t1"
cp "$ROOT/fg/dlssg/host/build/nvngx.dll_dlssg_host.dll" "$ROOT/fg/dlssg/host/build/nvxrt-scan.exe" "$FG/"
cp "$SPIRV_VAL" "$FG/bin/spirv-val.exe"
cp "$ROOT/fg/dlssg/tools/dlssg_setup.py" "$FG/tools/"
cp "$ROOT"/fg/dlssg/translator/*.py "$ROOT/fg/dlssg/translator/rt.glsl" "$FG/translator/"
# the DXIL route (the host's default): build_hlsl.py's runtime, which fg_install.py converts the kernels against
cp "$ROOT"/fg/dlssg/translator/*.hlsl "$ROOT"/fg/dlssg/translator/*.hlsli "$ROOT/engine/d3d12/ags_wmma.hlsli" "$FG/translator/"
# rdna4_opt.py's hand-written kernel replacements (NVX_HLSL_FAST=1 on RDNA 4, #88)
mkdir -p "$FG/translator/overrides"
cp "$ROOT"/fg/dlssg/translator/overrides/*.hlsl "$FG/translator/overrides/"
cp "$ROOT"/fg/dlssg/t1/*.py "$ROOT"/fg/dlssg/t1/wave64-*.txt "$FG/t1/"
cp "$ROOT/fg/dlssg/LICENSE" "$STAGE/d4r/licenses/dlssg-LICENSE.txt"
cp "$D4R_SPIRV_TOOLS_LICENSE" "$STAGE/d4r/licenses/SPIRV-Tools-LICENSE.txt"
cp "$ROOT/packaging/windows/fg_install.py" "$STAGE/d4r/tools/fg_install.py"

# The native kernels for the CUDA path, as in the Linux release. kernels/build.sh extracts the DLLs' PTX into the
# repository for each target unless given it: once here, which also lets targets build in parallel.
export D4R_DLSS_PTX_DIR="$TMP/ptx" D4R_DLSSD_PTX_DIR="$TMP/ptx-rr"
"$PYTHON" "$ROOT/kernels/tools/extract_dlss_ptx.py" "$D4R_BUNDLE_DLSS" "$D4R_DLSS_PTX_DIR" >/dev/null
"$PYTHON" "$ROOT/kernels/tools/extract_dlss_ptx.py" "$D4R_BUNDLE_DLSSD" "$D4R_DLSSD_PTX_DIR" >/dev/null
ARCHS="${D4R_GPU_ARCHS:-gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036 gfx1100 gfx1101 gfx1102 gfx1103 gfx1200 gfx1201}"
JOBS="${D4R_PACKAGE_KERNEL_JOBS:-1}"
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "D4R_PACKAGE_KERNEL_JOBS must be positive" >&2; exit 2; }
# The texture kernels of every set (the Linux release takes them prebuilt): each target folder D4R_BUNDLE_TEX lacks
# is built there, so a kept D4R_BUNDLE_TEX makes the next release quick. RDNA2's are built with its layers.
export D4R_BUNDLE_TEX="${D4R_BUNDLE_TEX:-$TMP/tex}"
pending=() failed=0
for arch in $ARCHS; do
  [[ "$arch" == gfx103* ]] && continue
  folders=("$arch"); [[ "$arch" == gfx12* ]] && folders+=("$arch-fp8")
  for folder in "${folders[@]}"; do
    for accuracy in 0 1; do
      dir="$D4R_BUNDLE_TEX/$folder"; [[ "$accuracy" == 1 ]] && dir="$D4R_BUNDLE_TEX/accuracy/$folder"
      [[ -f "$dir/.complete" ]] && continue
      fp8=0; [[ "$folder" == *-fp8 ]] && fp8=1
      log="$TMP/tex-$folder-$accuracy.log"
      ( rm -rf "$dir" && mkdir -p "$dir" &&
        D4R_PREFER_ACCURACY="$accuracy" D4R_ROCM_DIR="$ROCM" D4R_GPU_ARCH="$arch" D4R_NATIVE_FP8="$fp8" \
          D4R_DLSS_DLL="$D4R_BUNDLE_DLSS" "$ROOT/kernels/build.sh" tex "$dir" > "$log" 2>&1 && touch "$dir/.complete" ) ||
        { echo "texture kernels for $dir failed:" >&2; tail -20 "$log" >&2; exit 1; } &
      pending+=("$!")
      if (( ${#pending[@]} >= JOBS )); then wait "${pending[0]}" || failed=1; pending=("${pending[@]:1}"); fi
    done
  done
done
for pid in "${pending[@]}"; do wait "$pid" || failed=1; done
[[ "$failed" == 0 ]] || { echo "texture kernel build failed; no release ZIP created" >&2; exit 1; }
D4R_ROCM_DIR="$ROCM" D4R_GPU_ARCHS="$ARCHS" D4R_PACKAGE_KERNEL_JOBS="$JOBS" \
  "$ROOT/scripts/stage_native_kernels.sh" "$STAGE/d4r" installer
# RDNA 3 and RDNA 4 d3dhip / vkhip for presets M and L: the ten Swin layers as the native HIP network's dataflow set
# (flag pointers in their parameter blocks, so never ZLUDA's native set), in kernels/<target>-swin-hip;
# build-engine-models.py packages them into the M and L models (compile_m.py --hip) on a GPU of that target. RDNA 4
# takes the native FP8 build (the set the 9070 XT climb measured: docs/hillclimb/journal.md).
for arch in $ARCHS; do
  case "$arch" in gfx110*) fp8=0 ;; gfx120*) fp8=1 ;; *) continue ;; esac
  log="$TMP/swin-hip-$arch.log"
  D4R_ROCM_DIR="$ROCM" D4R_GPU_ARCH="$arch" D4R_VKHIP_LAYERS=1 D4R_NATIVE_FP8="$fp8" \
    "$ROOT/kernels/build.sh" m "$STAGE/d4r/kernels/$arch-swin-hip" \
    > "$log" 2>&1 || { echo "Swin HIP layers for $arch failed:" >&2; tail -20 "$log" >&2; exit 1; }
  [[ -f "$STAGE/d4r/kernels/$arch-swin-hip/rrlite_enc1_4x4.hsaco" ]] ||
    { echo "Swin HIP layers for $arch: no rrlite_enc1_4x4.hsaco" >&2; exit 1; }
  rm -f "$STAGE/d4r/kernels/$arch-swin-hip"/*.resolution.txt
done

# licenses and sources
L="$STAGE/d4r/licenses"
cp "$ROOT/LICENSE" "$L/d4r-LICENSE.txt"
cp "$ROOT/NOTICE" "$L/d4r-NOTICE.txt"
unzip -p "$PYTHON_ZIP" LICENSE.txt > "$L/Python-LICENSE.txt"
unzip -p "$NUMPY_WHEEL" 'numpy-*.dist-info/licenses/LICENSE.txt' > "$L/numpy-LICENSE.txt"
cp "$ZLUDA_SRC/LICENSE-APACHE" "$L/ZLUDA-LICENSE-APACHE.txt"
cp "$ZLUDA_SRC/LICENSE-MIT" "$L/ZLUDA-LICENSE-MIT.txt"
cp "$ZLUDA_SRC/ext/llvm-project/llvm/LICENSE.TXT" "$L/LLVM-LICENSE.txt"
mkdir -p "$STAGE/d4r/source/patches"
cp -r "$ROOT/patches/zluda" "$ROOT/patches/zluda-windows" "$STAGE/d4r/source/patches/"
if [[ "$INSTALL_MODE" == proxy ]]; then
  cp "$D4R_OPTISCALER_LICENSE" "$L/OptiScaler-LICENSE-GPL-3.0.txt"
  cp -r "$ROOT/patches/optiscaler-windows" "$STAGE/d4r/source/patches/"
fi
ZLUDA_COMMIT="$(git -C "$ZLUDA_SRC" rev-parse HEAD 2>/dev/null || echo unknown)"
patches=("$ROOT"/patches/zluda/*.patch)
first="$(basename "${patches[0]}")" last="$(basename "${patches[-1]}")"
version_of() { command -v "$1" >/dev/null || return 0; "$@" 2>&1 | head -1 | tr -d '\r'; }
optiscaler() { "$PYTHON" -c "import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$ROOT/packaging/optiscaler-release.json" "$1"; }
# plugin: without the entries (a name at column 3 and the lines below it) of files that are only in the full release
plugin_sources() {
  if [[ "$INSTALL_MODE" == proxy ]]; then cat; return; fi
  awk '/^  [^ ]/ { skip = ($1 ~ /^(OptiScaler\/|dxgi\.dll|OptiScaler\.ini|d4r\/ags\/amd_ags_x64\.dll)$/) } /^[^ ]/ || /^$/ { skip = 0 } !skip' |
    sed -e 's|d4r/d4r-check\.cmd, d4r/d4r-check\.ps1, D4R_README\.txt|d4r/plugin.settings, d4r/optiscaler_plugin.ps1, D4R_README.txt|'
  printf '%s\n' '' 'This is the plugin package. d4r.asi is d4r/nvngx.dll under another name, built against the plugin API header of' \
    'OptiScaler (plugin_sdk/optiscaler_plugin.h, MIT). It holds no file of OptiScaler: the user brings a stock nightly.'
}
CRT_VERSION="$(basename "$(dirname "$(dirname "$(newest "/c/Program Files/Microsoft Visual Studio/*/*/VC/Redist/MSVC/*/x64/Microsoft.VC14*.CRT")")")")"
sed -e "s/@VERSION@/$VERSION/g" -e "s/@D4R_COMMIT@/$(git -C "$ROOT" rev-parse HEAD)$(git -C "$ROOT" diff --quiet HEAD -- || echo ' with uncommitted changes')/g" \
  -e "s/@ZLUDA_COMMIT@/$ZLUDA_COMMIT/g" -e "s/@ZLUDA_PATCHES@/${first%%-*} to ${last%%-*}/g" \
  -e "s|@ROCM_VERSION@|$(basename "$ROCM")|g" \
  -e "s|@ROCM_CLANG@|$(version_of "$ROCM/lib/llvm/bin/clang++.exe" --version | sed 's/.*clang version \([^ ]*\).*/\1/')|g" \
  -e "s|@GLSLANG_VERSION@|$(version_of "$STAGE/d4r/tools/models/bin/glslangValidator.exe" --version | sed 's/.*:\([0-9.]*\)$/\1/')|g" \
  -e "s|@DXC_VERSION@|$(version_of "$STAGE/d4r/tools/models/bin/dxc.exe" --version | sed 's/.*- \([0-9.]*\) .*/\1/')|g" \
  -e "s|@PYTHON_VERSION@|$PYTHON_VERSION|g" -e "s|@NUMPY_VERSION@|$(basename "$NUMPY_WHEEL" | cut -d- -f2)|g" \
  -e "s|@VCRUNTIME_VERSION@|${D4R_VCRUNTIME_DIR:+from $D4R_VCRUNTIME_DIR}${D4R_VCRUNTIME_DIR:-$CRT_VERSION}|g" \
  -e "s|@OPTISCALER_VERSION@|$(optiscaler version)|g" -e "s|@OPTISCALER_TAG@|$(optiscaler tag)|g"   -e "s|@OPTISCALER_COMMIT@|$(optiscaler source_commit)|g" \
  -e "s|@OPTISCALER_RELEASE@|https://github.com/optiscaler/OptiScaler-nightly/releases/tag/$(optiscaler tag)|g" \
  "$ROOT/packaging/WINDOWS_SOURCES.txt" | plugin_sources | sed 's/$/\r/' > "$STAGE/d4r/source/SOURCES.txt"
if [[ -n "${D4R_BUILD_INFO:-}" ]]; then
  cp "$D4R_BUILD_INFO" "$STAGE/d4r/source/BUILD_INFO.txt"
else
  # what this machine builds with (D4R_SKIP_BUILD=1 packages whatever build/ holds: pass D4R_BUILD_INFO for that)
  {
    version_of "${MINGW_CXX:-x86_64-w64-mingw32-g++}" --version
    version_of "${CLANG_CL:-clang-cl}" --version
    version_of rustc --version
    version_of cargo --version
    version_of "$ROCM/lib/llvm/bin/clang++.exe" --version
    version_of "$PYTHON" --version
    [[ "$INSTALL_MODE" == asi ]] || for msvc in "/c/Program Files/Microsoft Visual Studio/2022/"*/VC/Tools/MSVC/*; do
      [[ -d "$msvc" ]] && echo "MSVC $(basename "$msvc") (Visual Studio 2022, OptiScaler)"
    done | sort -V | tail -1
  } | sed 's/$/\r/' > "$STAGE/d4r/source/BUILD_INFO.txt"
fi
README="$ROOT/packaging/WINDOWS_README.txt"
[[ "$INSTALL_MODE" == proxy ]] || README="$ROOT/packaging/ASI_README.txt"
sed -e "s/@VERSION@/$VERSION/g" -e 's/$/\r/' "$README" > "$STAGE/D4R_README.txt"
[[ "$INSTALL_MODE" == proxy ]] || cp "$STAGE/D4R_README.txt" "$STAGE/d4r/README.txt"   # stays with the installed plugin

# Last line of defence for the published zip: what the installer variant may contain, never values read from DLSS.
# Every packaged file's SHA-256, paths relative to the zip's root: uninstall.sh / uninstall.ps1 remove a file outside
# d4r/ only while it still has the content it was shipped with (install.sh / install.ps1 log what they add beside it)
(cd "$STAGE" && find . -type f ! -path ./d4r/package-files.sha256 | LC_ALL=C sort | sed 's|^\./||' | tr '\n' '\0' |
  xargs -0 sha256sum) > "$STAGE/d4r/package-files.sha256"
# Git Bash's sha256sum marks files as binary ("HASH *name"); the installers read "HASH  name"
[[ "$INSTALL_MODE" == proxy ]] || sed -i 's/^\([0-9a-f]\{64\}\) \*/\1  /' "$STAGE/d4r/package-files.sha256"
"$PYTHON" "$ROOT/scripts/check_redistributable.py" release installer "$STAGE" ||
  { echo "refusing to build $NAME.zip" >&2; exit 2; }

# One timestamp for every file (SOURCE_DATE_EPOCH, default the last commit); the zip holds the folder's contents, so
# it can be extracted straight into the game folder.
EPOCH="${SOURCE_DATE_EPOCH:-$(git -C "$ROOT" log -1 --format=%ct)}"
rm -f "$OUT/$NAME.zip"
"$PYTHON" - "$STAGE" "$OUT/$NAME.zip" "$EPOCH" <<'PY'
import sys, time, zipfile
from pathlib import Path
stage, out, epoch = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
stamp = time.gmtime(max(epoch, 315532800))[:6]
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for f in sorted(p for p in stage.rglob('*') if p.is_file()):
        info = zipfile.ZipInfo(f.relative_to(stage).as_posix(), stamp)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        z.writestr(info, f.read_bytes())
PY
(cd "$OUT" && sha256sum "$NAME.zip" > "$NAME.zip.sha256")
printf 'Built %s (%s)\n' "$OUT/$NAME.zip" "$(du -h "$OUT/$NAME.zip" | cut -f1)"
