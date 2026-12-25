#!/usr/bin/env bash
# Modified in this fork for CUDA Ray Reconstruction support and validation (2026).
# Builds the drag-in release: a zip whose contents are extracted into the folder that holds a game's
# main .exe, like an OptiScaler release. packaging/D4R_README.txt describes the result.
#
# usage: scripts/package_release.sh [OUT_DIR]          (default: dist/)
#
# Inputs (environment):
#   D4R_OPTISCALER   OptiScaler v10 archive (.7z/.zip) or extracted folder;
#                    default: checksum-pinned packaging/optiscaler-release.json
#   D4R_INSTALL_MODE proxy (default), or asi: d4r as a plugin (d4r.asi) for the OptiScaler nightly the user has;
#                    packaging/ASI_README.txt describes it
#   D4R_DLSS_DLLS    colon-separated nvngx_dlss.dll files whose kernel code the native kernels accept
#                    (required; only hashes of their PTX go into the release)
#   D4R_ZLUDA_DIR    ZLUDA build with patches/zluda applied (libnvcuda.so)   default ~/.cache/d4r-zluda-current
#   D4R_VKD3D_DIR    d4r-patched vkd3d-proton (d3d12.dll, d3d12core.dll)    default ~/.cache/d4r-vkd3d-d4r
#   D4R_ROCM_DIR     ROCm with clang, for the kernels                       default /opt/rocm
#   D4R_ROCM_RUNTIME ROCm runtime bundled as d4r/rocm (scripts/fetch_rocm_runtime.sh)
#                                                                           default ~/.cache/d4r-rocm-runtime
#   D4R_MAX_GLIBC     highest GLIBC ABI the Linux libraries may require     default 2.41
#   D4R_GPU_ARCHS    GPU targets to build kernels for          default gfx1030-gfx1036 (K and its hiluma kernels only),
#                    gfx1100-gfx1103, gfx1200, gfx1201
#                    (RDNA4 targets also get a <target>-fp8 folder: the kernels for d4r.ini NativeFp8 = on)
#   D4R_OPTISCALER_LICENSE  OptiScaler's LICENSE (GPL-3.0) text; default: system SPDX or common-licenses copy
#   D4R_OPTISCALER_BUILD  scripts/build_optiscaler_linux.sh output to stage (default: run it; needs clang-cl + xwin)
#   D4R_VKD3D_SRC    vkd3d-proton source checkout, for its license files     default ~/.cache/d4r-vkd3d-proton
#   D4R_ZLUDA_SRC    ZLUDA source checkout, for its license files            default: D4R_ZLUDA_DIR's ../d4r-zluda-upstream
#   SOURCE_DATE_EPOCH  timestamp given to every packaged file                default: the last commit's
#   D4R_PYTHON_DIR   the release's own Python: python-build-standalone's CPython and numpy's wheel, which
#                    packaging/d4r-python.sh pins; those it lacks are downloaded into it    default ~/.cache/d4r-python
#   D4R_BUILD_INFO    optional build-toolchain/provenance text to include in d4r/source/
#   D4R_VERSION       optional nightly artifact version; stable packaging/VERSION is unchanged
#   D4R_PACKAGE_KERNEL_JOBS  independent target builds at once (default 1)
# The zip contains texture kernels built from NVIDIA's PTX; redistributing
# those is up to whoever publishes it (they are not covered by d4r's license):
#   D4R_BUNDLE_DLSS  local nvngx_dlss.dll for texture builds (pinned by install.sh in installer mode)
#   D4R_BUNDLE_NGX   local _nvngx.dll (only required for D4R_BUNDLE_NVIDIA=1)
#   D4R_BUNDLE_RR_HIP  optional scripts/build_rr_hip_release.sh output: RR's HIP stages for RDNA 3 (d4r/kernels/rr-hip)
#   D4R_BUNDLE_FSR_RR_DLL  optional AMD amd_fidelityfx_denoiser_dx12.dll (AMD's binary license) for FSR RR
#                    (installers download it otherwise)
#   D4R_BUNDLE_DLSSD optional nvngx_dlssd.dll to include for Ray Reconstruction (full variant only)
#   D4R_BUNDLE_TEX   directory with texture-kernel code objects (kernels/build.sh tex), one subdirectory
#                    per target folder (gfx1101, gfx1201, gfx1201-fp8, ...), or a flat gfx1101 directory for
#                    older builds
#                    Accuracy texture sets go in accuracy/<target>/, built with D4R_PREFER_ACCURACY=1.
#   D4R_ZLUDA_EMIT  d4r_emit from the patched ZLUDA build; required in full builds when an accuracy
#                    texture set or L's unfolded texture variants are not supplied in D4R_BUNDLE_TEX.
#   D4R_BUNDLE_ENGINE  optional: the native engine's preset K model (the folder engine/compile_k.py wrote),
#                    packaged as d4r/engine/k for d4r.ini [Engine]. Only d4r's shaders are taken from it: the
#                    weights and reconstruction table are values read from NVIDIA's DLSS and are never packaged,
#                    in any variant. Users produce them from their own nvngx_dlss.dll (engine/README.md).
# D4R_BUNDLE_NVIDIA=installer (default) ships install.sh instead of NVIDIA DLLs, retaining texture kernels.
# D4R_BUNDLE_NVIDIA=1 bundles both DLLs; =0 omits DLLs and texture kernels (nonvidia ZIP).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$(realpath -m "${1:-$ROOT/dist}")"
VERSION="${D4R_VERSION:-$(cat "$ROOT/packaging/VERSION")}"
[[ "$VERSION" =~ ^[A-Za-z0-9._+-]+$ ]] || { echo 'invalid D4R_VERSION' >&2; exit 2; }
case "${D4R_BUNDLE_NVIDIA:-installer}" in
  installer) VARIANT=installer ;;
  1) VARIANT=full ;;
  0) VARIANT=clean ;;
  *) echo "D4R_BUNDLE_NVIDIA must be installer, 1 or 0" >&2; exit 2 ;;
esac
NAME="d4r-$VERSION"
[[ "$VARIANT" == clean ]] && NAME="$NAME-nonvidia"
INSTALL_MODE="${D4R_INSTALL_MODE:-proxy}"
case "$INSTALL_MODE" in
  proxy) ;;
  asi) NAME="$NAME-asi" ;;
  *) echo "D4R_INSTALL_MODE must be proxy or asi" >&2; exit 2 ;;
esac
STAGE="$OUT/$NAME"
ZLUDA="${D4R_ZLUDA_DIR:-$HOME/.cache/d4r-zluda-current}"
VKD3D="${D4R_VKD3D_DIR:-$HOME/.cache/d4r-vkd3d-d4r}"
ROCM="${D4R_ROCM_DIR:-/opt/rocm}"
ROCM_RUNTIME="${D4R_ROCM_RUNTIME:-$HOME/.cache/d4r-rocm-runtime}"
ARCHS="${D4R_GPU_ARCHS:-gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036 gfx1100 gfx1101 gfx1102 gfx1103 gfx1200 gfx1201}"
if [[ "$INSTALL_MODE" == proxy ]]; then
  D4R_OPTISCALER="${D4R_OPTISCALER:-$(python3 "$ROOT/scripts/fetch_optiscaler.py")}"
fi
: "${D4R_DLSS_DLLS:?set D4R_DLSS_DLLS to the nvngx_dlss.dll files the kernel manifest accepts}"
for f in "$ZLUDA/libnvcuda.so" "$VKD3D/d3d12.dll" "$VKD3D/d3d12core.dll" "$ROCM_RUNTIME/lib/libamdhip64.so.7"; do
  [[ -f "$f" ]] || { echo "missing $f (the ROCm runtime comes from scripts/fetch_rocm_runtime.sh)" >&2; exit 2; }
done
OPTISCALER_LICENSE="${D4R_OPTISCALER_LICENSE:-/usr/share/licenses/spdx/GPL-3.0-only.txt}"
[[ -n "${D4R_OPTISCALER_LICENSE:-}" || -f "$OPTISCALER_LICENSE" ]] || OPTISCALER_LICENSE=/usr/share/common-licenses/GPL-3
[[ -f "$OPTISCALER_LICENSE" ]] || { echo "missing OptiScaler GPL-3.0 license; set D4R_OPTISCALER_LICENSE to an existing file" >&2; exit 2; }

# The release's own Python, unmodified, by the pins of packaging/d4r-python.sh (downloaded when missing, verified)
. "$ROOT/packaging/d4r-python.sh"
D4R_PYTHON_ARCHIVES="${D4R_PYTHON_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/d4r-python}"
mkdir -p "$D4R_PYTHON_ARCHIVES"
PYTHON_TAR="$(d4r_python_archive "$D4R_PYTHON_URL" "$D4R_PYTHON_SHA256" "$D4R_PYTHON_ARCHIVES")" || exit 2
NUMPY_WHEEL="$(d4r_python_archive "$D4R_NUMPY_URL" "$D4R_NUMPY_SHA256" "$D4R_PYTHON_ARCHIVES")" || exit 2

# D4R_SKIP_BUILD=1 packages the shim and bridge already in build/ (e.g. the binaries that were tested)
if [[ "${D4R_SKIP_BUILD:-0}" != 1 ]]; then
  "$ROOT/scripts/build_d4r_nvngx_shim.sh" >/dev/null
  "$ROOT/scripts/build_wine_nvcuda_bridge.sh" >/dev/null
  "$ROOT/scripts/build_d4r_boot.sh" >/dev/null
  [[ ! -d "$ROOT/fg/dlssg" ]] || "$ROOT/scripts/build_dlssg.sh" >/dev/null
fi

rm -rf "$STAGE"
mkdir -p "$STAGE/d4r/zluda" "$STAGE/d4r/rocm" "$STAGE/d4r/ngx" "$STAGE/d4r/kernels" "$STAGE/d4r/licenses" "$STAGE/d4r/source"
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
    *.7z) 7z x -y -o"$OPTI" "$D4R_OPTISCALER" >/dev/null ;;
    *.zip) unzip -q -o "$D4R_OPTISCALER" -d "$OPTI" ;;
    *) echo "D4R_OPTISCALER must be a .7z, a .zip or a folder" >&2; exit 2 ;;
  esac
fi
# dxgi.dll imports d4r_boot.dll, the in-process NVIDIA identity that replaces the Steam launch options. dxgi.dll is
# the release's source commit built with d4r's patches (scripts/build_optiscaler_linux.sh: the Ray Reconstruction
# denoiser switch in OptiScaler's menu); the release supplies everything else.
OPTI_BUILD="${D4R_OPTISCALER_BUILD:-$("$ROOT/scripts/build_optiscaler_linux.sh")}"
python3 "$ROOT/scripts/stage_optiscaler.py" --patched "$OPTI_BUILD" --boot "$ROOT/build/d4r_boot.dll" "$OPTI" "$STAGE"
else
  cp "$ROOT/packaging/d4r_asi_install.py" "$ROOT/packaging/plugin.settings" "$STAGE/d4r/"
  # The in-process NVIDIA identity: nothing imports it here, d4r.asi loads it when OptiScaler loads its plugins
  cp "$ROOT/build/d4r_boot.dll" "$STAGE/d4r/d4r_boot.dll"
  # Same NGX exports and implementation, delivered through the ASI loader.
  # A custom plugin path requires placing this file in that existing folder.
  cp "$ROOT/build/d4r_nvngx.dll" "$STAGE/d4r.asi"
fi

# d4r-patched vkd3d-proton: same-frame DLSS results
if [[ "$INSTALL_MODE" == asi ]]; then
  python3 "$ROOT/scripts/private_d3d12_core.py" "$VKD3D/d3d12.dll" "$STAGE/d4r/d3d12.dll"
  cp "$VKD3D/d3d12core.dll" "$STAGE/d4r/d4r12core.dll"
else
  cp "$VKD3D/d3d12.dll" "$VKD3D/d3d12core.dll" "$STAGE/"
fi

# d4r itself
cp "$ROOT/build/d4r_nvngx.dll" "$STAGE/d4r/nvngx.dll"
# an ELF module: Wine 11 loads those by path only when the name ends in .so (it registers as nvcuda.dll either way)
cp "$ROOT/build/wine-nvcuda/x86_64-unix/nvcuda.dll.so" "$STAGE/d4r/nvcuda.dll.so"
cp "$ZLUDA/libnvcuda.so" "$STAGE/d4r/zluda/libcuda.so"
cp -r "$ROCM_RUNTIME/lib" "$STAGE/d4r/rocm/lib"
"$ROOT/scripts/check_glibc_compat.sh" "${D4R_MAX_GLIBC:-2.41}" \
  "$STAGE/d4r/nvcuda.dll.so" "$STAGE/d4r/zluda/libcuda.so" "$STAGE/d4r/rocm/lib/"*
# DLSS frame generation (fg/dlssg, GPL-3.0-only; set up per game by install.sh with d4r-features.py --fg dlssg): the NGX host,
# the nvxrt Vulkan layer and the kernel translator with its RDNA4 kernels. Its sources go along, as the GPL asks.
if [[ -d "$ROOT/fg/dlssg" ]]; then
  SRCFG="$ROOT/fg/dlssg"
  FG="$STAGE/d4r/fg/dlssg"
  mkdir -p "$FG/layer" "$FG/tools" "$FG/source/host" "$FG/source/nvxrt"
  cp "$SRCFG/host/build/nvngx.dll_dlssg_host.dll" "$FG/"
  cp "$SRCFG/nvxrt/build/libVkLayer_nvxrt.so" "$SRCFG/nvxrt/build/nvxrt_layer.json" "$FG/layer/"
  cp "$SRCFG/nvxrt/build/nvxrt-scan" "$SRCFG/tools/dlssg-setup" "$FG/tools/"
  cp -r "$SRCFG/translator" "$SRCFG/t1" "$FG/"
  find "$FG" -name __pycache__ -prune -exec rm -rf {} +
  cp "$SRCFG/LICENSE" "$SRCFG/NOTICE" "$SRCFG/README.md" "$FG/"
  cp "$SRCFG/host/dlssg_host.cpp" "$SRCFG/host/build.sh" "$FG/source/host/"
  cp "$SRCFG/nvxrt/"*.cpp "$SRCFG/nvxrt/"*.h "$SRCFG/nvxrt/Makefile" "$SRCFG/nvxrt/nvxrt_layer.json" "$FG/source/nvxrt/"
  "$ROOT/scripts/check_glibc_compat.sh" "${D4R_MAX_GLIBC:-2.41}" "$FG/layer/libVkLayer_nvxrt.so"
fi
cp "$ROOT/packaging/d4r.ini" "$STAGE/d4r/d4r.ini"
cp "$ROOT/packaging/d4r-check.sh" "$STAGE/d4r/d4r-check.sh"
cp "$ROOT/packaging/d4r-features.py" "$STAGE/d4r/d4r-features.py"
# the Python for all of the package's scripts (d4r-python.sh unpacks it into its cache); not in d4r/tools, whose files
# key the built models
cp "$ROOT/packaging/d4r-python.sh" "$STAGE/d4r/d4r-python.sh"
mkdir -p "$STAGE/d4r/python"
cp "$PYTHON_TAR" "$NUMPY_WHEEL" "$STAGE/d4r/python/"
# Legacy ASI installs may still use OptiScaler 0.9's external latency router.
if [[ "$INSTALL_MODE" == asi ]]; then
  cp "$ROOT/build/d4r_nvapi64.dll" "$STAGE/d4r/d4r_nvapi64.dll"
fi
# DLSS Ray Reconstruction's HIP network stages for RDNA 3 (scripts/build_rr_hip_release.sh: d4r's own kernels,
# OUT/<arch>/rr-d-gfx11 and rr-e-gfx11); the model builder installs a set into a model with the same layout
if [[ -n "${D4R_BUNDLE_RR_HIP:-}" ]]; then
  for f in "$D4R_BUNDLE_RR_HIP"/gfx11[05][0-3]/rr-[de]-gfx11/rr-hip.txt; do
    [[ -f "$f" ]] || { echo "D4R_BUNDLE_RR_HIP=$D4R_BUNDLE_RR_HIP has no <arch>/rr-[de]-gfx11 sets" >&2; exit 1; }
    set_dir="$(dirname "$f")"; rel="${set_dir#"$D4R_BUNDLE_RR_HIP"/}"
    mkdir -p "$STAGE/d4r/kernels/rr-hip/$rel"
    cp "$set_dir"/*.hsaco "$f" "$STAGE/d4r/kernels/rr-hip/$rel/"
  done
fi
# AMD FSR Ray Regeneration 1.2 for [RayReconstruction] Backend = fsr: AMD's unmodified denoiser DLL (MIT)
if [[ -n "${D4R_BUNDLE_FSR_RR_DLL:-}" ]]; then
  cp "$D4R_BUNDLE_FSR_RR_DLL" "$STAGE/d4r/amd_fidelityfx_denoiser_dx12.dll"
  cp "$ROOT/third_party/fidelityfx/LICENSE.txt" "$STAGE/d4r/licenses/FidelityFX-LICENSE.txt"
fi
if [[ "$VARIANT" != clean ]]; then
  : "${D4R_BUNDLE_DLSS:?set D4R_BUNDLE_DLSS}" "${D4R_BUNDLE_TEX:?set D4R_BUNDLE_TEX}"
  if [[ "$VARIANT" == full ]]; then
    cp "$D4R_BUNDLE_DLSS" "$STAGE/d4r/nvngx_dlss.dll"
    : "${D4R_BUNDLE_NGX:?set D4R_BUNDLE_NGX}"
    cp "$D4R_BUNDLE_NGX" "$STAGE/d4r/ngx/_nvngx.dll"
    [[ -z "${D4R_BUNDLE_DLSSD:-}" ]] || cp "$D4R_BUNDLE_DLSSD" "$STAGE/d4r/nvngx_dlssd.dll"
  else
    cp "$ROOT/install.sh" "$STAGE/install.sh"
    chmod +x "$STAGE/install.sh"
    # install.sh builds the engine's models from the downloaded DLLs (D4R_GLSLANG, D4R_GLSLANG_LICENSE)
    "$ROOT/scripts/stage_engine_kit.sh" "$STAGE/d4r"
    # The downloader is pinned to DLSS 310.7.0: refuse mismatched release inputs.
    expected=$(sed -n "s/^DLSS_SHA256=//p" "$ROOT/install.sh")
    # hashed from stdin: sha256sum escapes a file name with a backslash (a Windows path) by prefixing the hash with "\"
    [[ "$(sha256sum < "$D4R_BUNDLE_DLSS" | cut -d' ' -f1)" == "$expected" ]] || {
      echo "installer package requires the DLSS DLL pinned in install.sh" >&2; exit 2;
    }
  fi
else
  printf 'Put NVIDIA'"'"'s NGX runtime, _nvngx.dll, in this folder (see D4R_README.txt).\r\n' > "$STAGE/d4r/ngx/README.txt"
fi
# ASI add-on, every variant: the installer sits beside d4r.asi (it connects the ASI to OptiScaler)
if [[ "$INSTALL_MODE" == asi ]]; then
  cp "$ROOT/install.sh" "$STAGE/install.sh"
  chmod +x "$STAGE/install.sh"
fi
# every variant: uninstall.sh where install.sh goes (the game folder; ASI: beside d4r.asi)
uninstaller_dir="$STAGE"
cp "$ROOT/uninstall.sh" "$uninstaller_dir/uninstall.sh"
chmod +x "$uninstaller_dir/uninstall.sh"
if [[ -n "${D4R_BUNDLE_ENGINE:-}" ]]; then
  for f in input_k.spv output_k.spv exposure_k0.spv exposure_k1.spv; do
    [[ -f "$D4R_BUNDLE_ENGINE/$f" ]] || { echo "D4R_BUNDLE_ENGINE lacks $f (run engine/compile_k.py)" >&2; exit 2; }
  done
  mkdir -p "$STAGE/d4r/engine/k"
  cp "$D4R_BUNDLE_ENGINE"/*.spv "$STAGE/d4r/engine/k/"
  # d4r's own shader-revision marker; every other .bin in the model holds values read from NVIDIA's DLSS
  [[ ! -f "$D4R_BUNDLE_ENGINE/direct_origins.bin" ]] || cp "$D4R_BUNDLE_ENGINE/direct_origins.bin" "$STAGE/d4r/engine/k/"
  # and the marker of the stages' history layout (the stages in the folder are built for it)
  [[ ! -f "$D4R_BUNDLE_ENGINE/history_planes.bin" ]] || cp "$D4R_BUNDLE_ENGINE/history_planes.bin" "$STAGE/d4r/engine/k/"
  printf 'The native engine needs weights.bin, offsets.bin and lut.bin here (see D4R_README.txt).\r\n' > "$STAGE/d4r/engine/k/README.txt"
fi
D4R_ROCM_DIR="$ROCM" D4R_GPU_ARCHS="$ARCHS" "$ROOT/scripts/stage_native_kernels.sh" "$STAGE/d4r" "$VARIANT"
# RDNA 3 and RDNA 4 vkhip: the network layers as the engine models' dataflow sets, which chain the layers without barriers (flag
# pointers in their parameter blocks, so never ZLUDA's native set): M and L in kernels/<target>-swin-hip (with preset
# L's enc0l / dec0l kernels, one build for every set), K in kernels/<target>-pwin-hip and its accuracy twin.
# build-engine-models.sh packages them (compile_m.py / compile_k.py --hip) on a GPU of that target: the same pixels as
# the native set's layers. RDNA 4 gets K only: its Vulkan network renders M and L exactly as NVIDIA does.
for arch in $ARCHS; do
  [[ "$arch" == gfx110[0-3] || "$arch" == gfx120[01] ]] || continue
  [[ -f "$STAGE/d4r/kernels/$arch/dltss_pwin_enc0_layer.hsaco" ]] || continue
  if [[ "$arch" == gfx110* ]]; then
    swin="$STAGE/d4r/kernels/$arch-swin-hip"
    D4R_PREFER_ACCURACY=0 D4R_VKHIP_LAYERS=1 D4R_ROCM_DIR="$ROCM" D4R_GPU_ARCH="$arch" "$ROOT/kernels/build.sh" m "$swin" >/dev/null
    for f in "$STAGE/d4r/kernels/$arch"/rrlite_*l_net.hsaco; do [[ -f "$f" ]] && cp "$f" "$swin/"; done
    rm -f "$swin"/*.resolution.txt
  fi
  D4R_PREFER_ACCURACY=0 D4R_VKHIP_LAYERS=1 D4R_ROCM_DIR="$ROCM" D4R_GPU_ARCH="$arch" "$ROOT/kernels/build.sh" k "$STAGE/d4r/kernels/$arch-pwin-hip" >/dev/null
  D4R_PREFER_ACCURACY=1 D4R_VKHIP_LAYERS=1 D4R_ROCM_DIR="$ROCM" D4R_GPU_ARCH="$arch" "$ROOT/kernels/build.sh" k "$STAGE/d4r/kernels/accuracy/$arch-pwin-hip" >/dev/null
  rm -f "$STAGE/d4r/kernels/$arch-pwin-hip"/*.resolution.txt "$STAGE/d4r/kernels/accuracy/$arch-pwin-hip"/*.resolution.txt
done

# licenses and sources
ZLUDA_SRC="${D4R_ZLUDA_SRC:-$(dirname "$ZLUDA")/d4r-zluda-upstream}"
VKD3D_SRC="${D4R_VKD3D_SRC:-$HOME/.cache/d4r-vkd3d-proton}"
L="$STAGE/d4r/licenses"
cp "$ROOT/LICENSE" "$L/d4r-LICENSE.txt"
cp "$ROOT/NOTICE" "$L/d4r-NOTICE.txt"
tar -xzOf "$PYTHON_TAR" "python/lib/python${D4R_PYTHON_VERSION%.*}/LICENSE.txt" > "$L/Python-LICENSE.txt"
cp "$ROOT/third_party/python-build-standalone/LIBRARY-LICENSES.txt" "$L/Python-LIBRARY-LICENSES.txt"
python3 - "$NUMPY_WHEEL" > "$L/numpy-LICENSE.txt" <<'PY'
import sys, zipfile
wheel = zipfile.ZipFile(sys.argv[1])
names = sorted(n for n in wheel.namelist() if '.dist-info/licenses/' in n and not n.endswith('/'))
top = [n for n in names if n.endswith('.dist-info/licenses/LICENSE.txt')]   # numpy's and its bundled libraries'
assert len(top) == 1, names
for name in top + [n for n in names if n not in top]:
    sys.stdout.write(f"{'=' * 80}\n{name.split('/licenses/', 1)[1]}\n{'=' * 80}\n\n{wheel.read(name).decode()}\n\n")
PY
cp "$ZLUDA_SRC/LICENSE-APACHE" "$L/ZLUDA-LICENSE-APACHE.txt"
cp "$ZLUDA_SRC/LICENSE-MIT" "$L/ZLUDA-LICENSE-MIT.txt"
cp "$ZLUDA_SRC/ext/llvm-project/llvm/LICENSE.TXT" "$L/LLVM-LICENSE.txt"
cp "$VKD3D_SRC/LICENSE" "$L/vkd3d-proton-LICENSE.txt"
cp "$VKD3D_SRC/COPYING" "$L/vkd3d-proton-COPYING.txt"
cp "$OPTISCALER_LICENSE" "$L/OptiScaler-LICENSE-GPL-3.0.txt"
for f in "$ROCM_RUNTIME"/licenses/*; do cp "$f" "$L/ROCm-$(basename "$f")"; done
mkdir -p "$STAGE/d4r/source/patches"
cp -r "$ROOT/patches/zluda" "$ROOT/patches/vkd3d-proton" "$STAGE/d4r/source/patches/"
ZLUDA_COMMIT="$(git -C "$ZLUDA_SRC" rev-parse HEAD 2>/dev/null || echo unknown)"
VKD3D_COMMIT="$(git -C "$VKD3D_SRC" rev-parse HEAD 2>/dev/null || echo unknown)"
# "@clean " / "@full " / "@installer " lines belong to one variant only
variant() { sed -n -e "s/^@$VARIANT //" -e '/^@[a-z]* /d' -e p; }
file_version() { [[ -f "$1" ]] && strings -el "$1" | grep -A1 '^FileVersion$' | sed -n 2p | tr ',' '.' | tr -d ' '; }
sed -e "s/@VERSION@/$VERSION/g" -e "s/@ZLUDA_COMMIT@/$ZLUDA_COMMIT/g" -e "s/@VKD3D_COMMIT@/$VKD3D_COMMIT/g" \
  -e "s/@PYTHON_VERSION@/$D4R_PYTHON_VERSION/g" -e "s/@NUMPY_VERSION@/$D4R_NUMPY_VERSION/g" \
  -e "s/@DLSS_VERSION@/$(file_version "$STAGE/d4r/nvngx_dlss.dll")/g" -e "s/@NGX_VERSION@/$(file_version "$STAGE/d4r/ngx/_nvngx.dll")/g" \
  "$ROOT/packaging/SOURCES.txt" | variant > "$STAGE/d4r/source/SOURCES.txt"
if [[ -n "${D4R_BUILD_INFO:-}" ]]; then
  cp "$D4R_BUILD_INFO" "$STAGE/d4r/source/BUILD_INFO.txt"
fi
sed -e "s/@VERSION@/$VERSION/g" "$ROOT/packaging/D4R_README.txt" | variant | sed 's/$/\r/' > "$STAGE/D4R_README.txt"
if [[ "$INSTALL_MODE" == asi ]]; then
  rm "$STAGE/D4R_README.txt"
  cp "$ROOT/packaging/ASI_README.txt" "$STAGE/d4r/README.txt"
  printf '\nASI delivery: extract this package anywhere and run install.sh, which copies d4r.asi and d4r/ into the plugin folder of the OptiScaler you pick.\nd4r.asi is d4r/nvngx.dll renamed; install.sh (with d4r/d4r_asi_install.py) also installs the D3D12 pair beside the game and sets the keys of d4r/plugin.settings in OptiScaler.ini.\nThe dxgi.dll / OptiScaler.ini entries above apply only to proxy packages. d4r_boot.dll is d4r/d4r_boot.dll here, and d4r.asi loads it.\nd3d12.dll and the private d4r12core.dll are inside d4r/. The forwarder loader strings are retargeted by scripts/private_d3d12_core.py without changing code addresses.\n' >> "$STAGE/d4r/source/SOURCES.txt"
fi

# Last line of defence for the published zip: only what this variant contains, never values read from DLSS.
# Every packaged file's SHA-256, paths relative to the zip's root: uninstall.sh / uninstall.ps1 remove a file outside
# d4r/ only while it still has the content it was shipped with (install.sh / install.ps1 log what they add beside it)
(cd "$STAGE" && find . -type f ! -path ./d4r/package-files.sha256 | LC_ALL=C sort | sed 's|^\./||' | tr '\n' '\0' |
  xargs -0 sha256sum) > "$STAGE/d4r/package-files.sha256"
python3 "$ROOT/scripts/check_redistributable.py" release "$VARIANT" "$STAGE" ||
  { echo "refusing to build $NAME.zip" >&2; exit 2; }

# One timestamp for every file (SOURCE_DATE_EPOCH, default the last commit): ZLUDA's kernel cache is keyed on
# its library's size and mtime, so every extraction of the zip shares one cache.
EPOCH="${SOURCE_DATE_EPOCH:-$(git -C "$ROOT" log -1 --format=%ct)}"
find "$STAGE" -exec touch -h -d "@$EPOCH" {} +
# The zip holds the folder's contents, so it can be extracted straight into the game folder.
rm -f "$OUT/$NAME.zip"
(cd "$STAGE" && find . -type f | LC_ALL=C sort | sed 's|^\./||' | zip -q -X -9 "$OUT/$NAME.zip" -@)
(cd "$OUT" && sha256sum "$NAME.zip" > "$NAME.zip.sha256")
printf 'Built %s (%s)\n' "$OUT/$NAME.zip" "$(du -h "$OUT/$NAME.zip" | cut -f1)"
if [[ "$VARIANT" == full ]]; then
  echo "This zip contains NVIDIA's DLLs and kernels built from NVIDIA's code. Do not publish or share it." >&2
fi
