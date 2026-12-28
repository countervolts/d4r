#!/usr/bin/env bash
# NVIDIA installer: beside the proxy release's d4r/, or beside the ASI package's d4r.asi (and, once that is installed, in
# the plugin's d4r/). For the ASI it first puts d4r into the OptiScaler of the game you pick (d4r_asi_install.py).
# Installs NVIDIA's DLLs and then builds the native engine's models from them on this machine. Both are kept in
# ~/.cache/d4r, so the next game's install copies them instead of downloading or building again.
set -euo pipefail
DLSS_URL=https://raw.githubusercontent.com/NVIDIA/DLSS/9981c6350dc58c0ce21f024fd65e31e851c31689/lib/Windows_x86_64/rel/nvngx_dlss.dll
DLSS_SHA256=d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e
DLSSD_URL=https://raw.githubusercontent.com/NVIDIA/DLSS/9981c6350dc58c0ce21f024fd65e31e851c31689/lib/Windows_x86_64/rel/nvngx_dlssd.dll
DLSSD_SHA256=b49435ae346f227feafe7bbe937d88277ea0ee7323975ec06488f377fdb46cee
DRIVER_URL=https://us.download.nvidia.com/Windows/621.47/621.47-desktop-win10-win11-64bit-international-dch-whql.exe
DRIVER_SHA256=8b85d8d1b3012b98b153fa7709e807656c44fdccf7ea470f68b02399cd8d7cd5
NGX_SHA256=2c951332a889fb33d73f7a1e5c0ce6096f3a2ba0a51acd1b9f3f396d6091b727
# The NGX cores of the drivers pinned before (596.36, 617.14). DLSS runs the same with them: a copy that is already here saves
# the 1 GB driver download.
NGX_EARLIER_SHA256=(0e3423b3b7afa1019c7ecac053a8408df8e5d9d9d904434705c6aaeacec02fef 66767018c36b3bab46398dade3adf173daa3730fda75965689ea848c9bc4e79b)
# DLSS Frame Generation 310.9.16 (FG Lite capable; d4r's tuned RDNA3/RDNA4 kernels match it) and the Streamline 2.14.16
# DLLs that OptiScaler uses for games without DLSS-G of their own: NVIDIA's Streamline SDK release
# AMD's FSR Ray Regeneration denoiser (FidelityFX SDK 2.3.0, AMD's signed binary, the one d4r is tested with): the FSR RR
# choice for Ray Reconstruction ([RayReconstruction] Backend, or the patched OptiScaler's menu while the game runs)
FSR_RR_URL=https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/60f4ea81909200d8542eca14dccb2628b763a9a3/Kits/FidelityFX/signedbin/amd_fidelityfx_denoiser_dx12.dll
FSR_RR_SHA256=48f1e5888ba6a0a3d59a98b9751e37c392b0f7b8c223d0082d5c1f40642879d3
FSR_RR_LICENSE=https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/v2.3.0/Kits/FidelityFX/docs/license.md
# OptiPatcher (MIT, github.com/optiscaler/OptiPatcher): an OptiScaler ASI plugin that makes supported games hand
# OptiScaler their DLSS inputs on AMD without spoofing. Spider-Man 2 on its FFX inputs smears trails (#73); with it the
# game sends DLSS's own inputs. In games it does not support it does nothing. Same file as install.ps1.
OPTIPATCHER_VERSION=0.42
OPTIPATCHER_URL=https://github.com/optiscaler/OptiPatcher/releases/download/v$OPTIPATCHER_VERSION/OptiPatcher_v$OPTIPATCHER_VERSION.asi
OPTIPATCHER_SHA256=2a6e033aeda72d63281889480b2380da830530cf6e1e448e2056d451ade75f1b
SL_URL=https://github.com/NVIDIA-RTX/Streamline/releases/download/v2.14.16/streamline-sdk-v2.14.16.zip
SL_SHA256=32041e51db0cab709a271b72a352281b690c2abbd669a827809401a5dd23956b
SL_FILES=(
  "nvngx_dlssg.dll 8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7"
  "sl.interposer.dll b1d7395aebd7b9722841d64dcf7433680020b6a8e421f851c16d5ba0c2182edf"
  "sl.common.dll 38eea3b4209afc455636ea372b5933d65fcc13becec6c84d101dcfc4d8648f75"
  "sl.dlss_g.dll 3ed9538df724993bea8a050195a6a78b9c8c8a566d5b05ade477aab3c390e90f"
  "sl.reflex.dll 443577e869352436ff7ec8f4d9c90418d3e95368436ce219261e0f4f07a38122"
  "sl.pcl.dll 5698c38e722318681f215c9fe68e45b9bedd51378acc699d8eee26e961e57770"
)

fail() { printf 'install.sh: %s\n' "$*" >&2; exit 1; }
usage() {
  printf '%s\n' 'Usage: bash install.sh [options] [extracted-release-directory]' \
    'Default directory: the one containing this script, regardless of your working directory.' \
    'The ASI package (d4r.asi) can be anywhere: it finds the games that have OptiScaler and asks which one.' \
    'Run it from a terminal and it asks what to do. The options answer those questions in advance:' \
    '  --game DIR        ASI package: the game'"'"'s folder (the one with OptiScaler.ini, or one above it)' \
    '  --with-optiscaler ASI package, with --game: download OptiScaler (~55 MB) for a game that does not have it' \
    '  --yes             accept every default (also the behaviour without a terminal)' \
    '  --no-engine       only the NVIDIA DLLs, no engine models (they are built by default)' \
    '  --engine-only     only the engine models (the DLLs are already installed)' \
    '  --exact           engine models with NVIDIA'"'"'s exact roundings (slower) instead of the fastest builds' \
    '  --rebuild-engine  build the models again even when a cached build fits' \
    '  --no-fg           do not set up DLSS Frame Generation' \
    '  --no-fsr-rr       do not download AMD'"'"'s FSR Ray Regeneration denoiser (the FSR RR choice for Ray Reconstruction)' \
    '  --no-optipatcher  do not add OptiPatcher (OptiScaler'"'"'s ASI plugin for DLSS inputs in supported games)' \
    '1. Downloads official NVIDIA DLSS 310.9.16 (Super Resolution and Ray Reconstruction) and NGX from' \
    '   driver 621.47 (~1.1 GiB, once: verified copies are kept in ~/.cache/d4r/nvidia).' \
    '2. Builds the native engine'"'"'s models from those DLLs into d4r/engine (once per DLL set and builder version:' \
    '   ~/.cache/d4r/engine-models), on every GPU: d4r.ini [Engine] Enabled = auto uses a model where it is the faster' \
    '   path and the normal path elsewhere. A model that fails to build is skipped (the rest of the install goes on).' \
    '3. Games that ship NVIDIA'"'"'s nvngx_dlssg.dll get DLSS Frame Generation on RDNA3/RDNA4: its kernels are translated' \
    '   on this machine (~1-2 minutes, once per DLL). Run install.sh again after a game update replaces that DLL.' \
    'Requires Bash, curl, sha256sum, tar, 7zz/7z/7za, and a Proton in Steam (or D4R_PROTON=/path/to/proton-folder).' \
    'No Python needed: d4r brings its own (unpacked once into ~/.cache/d4r).' \
    'No sudo needed. NVIDIA license terms apply. D4R_CACHE_DIR moves the cache.'
}
# d4r's own Python (d4r/d4r-python.sh), first in PATH from here on: every python3 below, the builder's, the frame
# generation setup's and Proton's own is that one, never the system's. Unpacked when a step first needs it.
PYTHON_STATE=''
need_python() {
  if [[ -z "$PYTHON_STATE" ]]; then
    PYTHON_STATE=failed
    if [[ ! -f "$RUNTIME/d4r-python.sh" ]]; then
      echo "install.sh: $RUNTIME/d4r-python.sh is missing. Extract the whole release ZIP again." >&2
    else
      . "$RUNTIME/d4r-python.sh"
      ! d4r_python || PYTHON_STATE=ready
    fi
  fi
  [[ "$PYTHON_STATE" == ready ]]
}
NO_PYTHON="d4r's own Python could not be set up"
DO_DLLS=1 DO_ENGINE=1 EXACT=ask REBUILD=0 YES=0 DO_FG=1 DO_FSR_RR=1 DO_OPTIPATCHER=1 GAME_ARG='' WITH_OPTI=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    -y|--yes) YES=1; shift ;;
    --game) [[ -n "${2:-}" ]] || { usage >&2; exit 2; }; GAME_ARG=$2; shift 2 ;;
    --game=*) GAME_ARG=${1#*=}; shift ;;
    --with-optiscaler) WITH_OPTI=1; shift ;;
    --no-engine) DO_ENGINE=0; shift ;;
    --engine-only) DO_DLLS=0; DO_ENGINE=1; shift ;;
    --exact) EXACT=1; shift ;;
    --rebuild-engine) REBUILD=1; shift ;;
    --no-fg) DO_FG=0; shift ;;
    --no-fsr-rr) DO_FSR_RR=0; shift ;;
    --no-optipatcher) DO_OPTIPATCHER=0; shift ;;
    -*) usage >&2; exit 2 ;;
    *) break ;;
  esac
done
[[ $# -le 1 ]] || { usage >&2; exit 2; }
ROOT=$(cd -- "${1:-$(dirname -- "${BASH_SOURCE[0]}")}" && pwd)
RUNTIME="$ROOT/d4r"
[[ ! -f "$ROOT/d4r.ini" ]] || RUNTIME="$ROOT"
[[ -f "$RUNTIME/nvngx.dll" && -f "$RUNTIME/d4r.ini" ]] || fail "Extract the release ZIP first; no d4r runtime found in $ROOT"
GAME=$(dirname -- "$RUNTIME")
[[ "$RUNTIME" != "$ROOT" || ! -f "$GAME/d4r.asi" ]] || ROOT=$GAME   # run from the installed plugin's d4r/
# ASI package: from here on ROOT is OptiScaler's plugin folder, RUNTIME the plugin's d4r/ in it, GAME the folder with
# OptiScaler.ini and OPTI the one with OptiScaler's DLLs. With D4R_OPTISCALER_INI (an INI that is not above the plugin
# folder) d4r.asi already is where it belongs.
PLUGIN=0 OPTI=''
if [[ -f "$ROOT/d4r.asi" && -z "${D4R_OPTISCALER_INI:-}" ]]; then
  need_python || fail "$NO_PYTHON (see above). Nothing was changed."
  PLACED=$(mktemp)
  python3 "$RUNTIME/d4r_asi_install.py" --place "$ROOT" --result "$PLACED" ${GAME_ARG:+--game "$GAME_ARG"} \
    $( (( YES == 0 )) || echo --yes) $( (( WITH_OPTI == 0 )) || echo --with-optiscaler) || { rm -f -- "$PLACED"; exit 1; }
  { IFS= read -r GAME; IFS= read -r ROOT; IFS= read -r OPTI; } < "$PLACED"
  rm -f -- "$PLACED"
  RUNTIME="$ROOT/d4r" PLUGIN=1
elif [[ -n "$GAME_ARG" && -f "$ROOT/d4r.asi" ]]; then
  fail "--game and D4R_OPTISCALER_INI ($D4R_OPTISCALER_INI) both say where OptiScaler is. Use one: unset D4R_OPTISCALER_INI, or leave out --game."
elif (( WITH_OPTI )) && [[ ! -f "$ROOT/d4r.asi" ]]; then
  fail '--with-optiscaler is for the ASI package (d4r.asi): this release brings its own OptiScaler.'
elif [[ -n "$GAME_ARG" ]]; then
  fail '--game is for the ASI package (d4r.asi). Extract this release into the game folder and run install.sh there.'
elif [[ -f "$ROOT/d4r.asi" ]]; then
  GAME=$ROOT
  while [[ "$GAME" != / && ! -f "$GAME/OptiScaler.ini" ]]; do GAME=$(dirname -- "$GAME"); done
  [[ -f "$GAME/OptiScaler.ini" ]] || GAME=$ROOT
fi
# OptiScaler 0.9 has no Plugin API (nor RRUpscaler in its INI): d4r.asi runs through NvngxPath there
ASI_LEGACY=0
if [[ -f "$ROOT/d4r.asi" ]] && ! grep -qi '^[[:space:]]*RRUpscaler[[:space:]]*=' "${D4R_OPTISCALER_INI:-$GAME/OptiScaler.ini}" 2>/dev/null; then ASI_LEGACY=1; fi
command -v sha256sum >/dev/null || fail 'Missing sha256sum (install coreutils).'
valid() { [[ -f "$1" ]] && [[ $(sha256sum -- "$1" | cut -d' ' -f1) == "$2" ]]; }
CACHE="${D4R_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/d4r}"

# Questions only on a terminal; otherwise (or with --yes) every default applies.
interactive() { (( YES == 0 )) && [[ -t 0 && -t 1 ]]; }
ask() {   # ask "QUESTION" DEFAULT(y|n): 0 for yes. Enter takes the default; any answer starting with y or n counts.
  local answer
  if ! interactive; then [[ $2 == y ]]; return; fi
  while true; do
    read -r -p "$1 [$([[ $2 == y ]] && echo Y/n || echo y/N)] " answer || { echo; answer=''; }
    answer="${answer//[[:space:]]/}"
    case "${answer,,}" in
      '') [[ $2 == y ]]; return ;;
      y*) return 0 ;;
      n*) return 1 ;;
      *) echo '  Please answer y or n (or press Enter for the default).' ;;
    esac
  done
}

TMP=$(mktemp -d)
STAGED=''
# Files this run adds beside the game (outside d4r/: OptiPatcher, the Streamline DLLs for OptiScaler's DLSS-G output,
# the ASI's D3D12 pair, INI backups) are logged with their SHA-256 in d4r/installed-files.sha256, as the release's own
# files are in d4r/package-files.sha256. uninstall.sh removes a logged file only while it still has that content.
INSTALLED_LOG="$RUNTIME/installed-files.sha256"
list_game_files() {   # and the plugin folder, when [Plugins] Path has it outside the game
  { find "$GAME" -xdev -path "$RUNTIME" -prune -o \( -type f -o -type l \) -print 2>/dev/null
    [[ "$PLUGIN" == 0 || "$ROOT/" == "$GAME"/* ]] || find "$ROOT" -maxdepth 1 -type f 2>/dev/null; } | LC_ALL=C sort
}
record() {   # record FILE...: its SHA-256 and its path (relative to the release folder, the one holding d4r/, when inside it)
  local f base
  base=$(dirname -- "$RUNTIME")
  for f in "$@"; do
    [[ -f "$f" ]] || continue
    printf '%s  %s\n' "$(sha256sum -- "$f" | cut -d' ' -f1)" "$([[ "$f" == "$base"/* ]] && echo "${f#"$base"/}" || echo "$f")" \
      >> "$INSTALLED_LOG"
  done
}
list_game_files > "$TMP/files-before"
# An update replaces files an earlier run logged (Streamline, the D3D12 pair): those are logged again with their new content
declare -A LOGGED_BEFORE=()
if [[ -f "$INSTALLED_LOG" ]]; then
  while IFS= read -r line; do
    f=${line#*  }; [[ "$f" == /* ]] || f="$(dirname -- "$RUNTIME")/$f"
    [[ ! -f "$f" ]] || LOGGED_BEFORE[$f]=$(sha256sum < "$f")
  done < "$INSTALLED_LOG"
fi
record_new_files() {
  local f
  for f in "${!LOGGED_BEFORE[@]}"; do
    [[ ! -f "$f" || "$(sha256sum < "$f")" == "${LOGGED_BEFORE[$f]}" ]] || record "$f"
  done
  while IFS= read -r f; do record "$f"; done < <(list_game_files | LC_ALL=C comm -13 "$TMP/files-before" -)
}
trap 'record_new_files || true; [[ -z "$STAGED" ]] || rm -f -- "$STAGED"; rm -rf -- "$TMP"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
download() {
  curl --fail --location --show-error --retry 3 --connect-timeout 30 --progress-bar \
    --proto '=https' --proto-redir '=https' --output "$2" "$1" || fail "Download failed: $1. Run the installer again to retry."
}
verify() { valid "$1" "$2" || fail "SHA-256 mismatch for $1; no DLLs installed."; }
# Stage on the destination filesystem for atomic replacement and retain a unique backup of a differing file.
place() {
  local src=$1 dst=$2 backup
  mkdir -p -- "$(dirname -- "$dst")"
  [[ ! -d "$dst" ]] || fail "Destination is a directory: $dst"
  STAGED=$(mktemp "${dst}.install.XXXXXX")
  cp -- "$src" "$STAGED"
  chmod 644 "$STAGED"
  if [[ -e "$dst" || -L "$dst" ]]; then
    backup=$(mktemp "${dst}.backup.XXXXXX")
    cp -p -- "$dst" "$backup"
    printf 'Saved previous DLL: %s\n' "$backup"
  fi
  mv -f -- "$STAGED" "$dst"
  STAGED=''
  printf 'Installed: %s\n' "$dst"
}
# A verified copy in the cache, or none. Cached files are checked again before use.
cached() { local f="$CACHE/nvidia/$1"; valid "$f" "$2" && printf '%s\n' "$f"; }
keep() { mkdir -p -- "$CACHE/nvidia" && cp -- "$1" "$CACHE/nvidia/$2.tmp" && mv -f -- "$CACHE/nvidia/$2.tmp" "$CACHE/nvidia/$2"; }
valid_ngx() { local sum; for sum in "$NGX_SHA256" "${NGX_EARLIER_SHA256[@]}"; do ! valid "$1" "$sum" || return 0; done; return 1; }

install_dlls() {
  local need_dlss=1 need_dlssd=1 need_ngx=1 tool src
  valid "$RUNTIME/nvngx_dlss.dll" "$DLSS_SHA256" && need_dlss=0
  valid "$RUNTIME/nvngx_dlssd.dll" "$DLSSD_SHA256" && need_dlssd=0
  valid_ngx "$RUNTIME/ngx/_nvngx.dll" && need_ngx=0
  if (( need_dlss == 0 && need_dlssd == 0 && need_ngx == 0 )); then
    echo 'NVIDIA DLLs are already installed and verified.'
    return
  fi
  # earlier installs' verified copies first
  if (( need_dlss )) && src=$(cached nvngx_dlss.dll "$DLSS_SHA256"); then cp -- "$src" "$TMP/nvngx_dlss.dll"; need_dlss=2; fi
  if (( need_dlssd )) && src=$(cached nvngx_dlssd.dll "$DLSSD_SHA256"); then cp -- "$src" "$TMP/nvngx_dlssd.dll"; need_dlssd=2; fi
  if (( need_ngx )) && src="$CACHE/nvidia/_nvngx.dll" && valid_ngx "$src"; then mkdir -p "$TMP/ngx"; cp -- "$src" "$TMP/ngx/_nvngx.dll"; need_ngx=2; fi
  if (( need_dlss == 1 || need_dlssd == 1 || need_ngx == 1 )); then
    local size=0
    (( need_dlss != 1 )) || size=$((size + 57))
    (( need_dlssd != 1 )) || size=$((size + 47))
    (( need_ngx != 1 )) || size=$((size + 988))
    echo "d4r needs NVIDIA's DLSS files, downloaded from NVIDIA under NVIDIA's license terms:"
    echo '  DLSS: https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt'
    echo '  Driver: https://www.nvidia.com/en-us/drivers/nvidia-license/'
    ask "Download them now (~$size MiB, once: later installs use $CACHE/nvidia)?" y ||
      fail 'Not downloaded. d4r needs these files; run install.sh again when you want to install them.'
    command -v curl >/dev/null || fail 'Missing curl. Install it and run this script again.'
    SEVENZIP=''
    if (( need_ngx == 1 )); then
      for tool in 7zz 7z 7za; do
        if command -v "$tool" >/dev/null; then SEVENZIP=$tool; break; fi
      done
      [[ -n "$SEVENZIP" ]] || fail 'Missing 7-Zip. Install 7zip (or p7zip) and run this script again.'
    fi
  fi
  if (( need_dlss == 1 )); then
    echo 'Downloading DLSS 310.9.16...'
    download "$DLSS_URL" "$TMP/nvngx_dlss.dll"
    verify "$TMP/nvngx_dlss.dll" "$DLSS_SHA256"
    keep "$TMP/nvngx_dlss.dll" nvngx_dlss.dll
  fi
  if (( need_dlssd == 1 )); then
    echo 'Downloading DLSS Ray Reconstruction 310.9.16...'
    download "$DLSSD_URL" "$TMP/nvngx_dlssd.dll"
    verify "$TMP/nvngx_dlssd.dll" "$DLSSD_SHA256"
    keep "$TMP/nvngx_dlssd.dll" nvngx_dlssd.dll
  fi
  if (( need_ngx == 1 )); then
    echo 'Downloading NVIDIA driver 621.47 (~988 MiB); extracting NGX without running the installer...'
    download "$DRIVER_URL" "$TMP/driver.exe"
    verify "$TMP/driver.exe" "$DRIVER_SHA256"
    "$SEVENZIP" e -y -bso0 -bsp0 "-o$TMP/ngx" "$TMP/driver.exe" 'Display.Driver/_nvngx.dll' || fail 'Could not extract NGX; no DLLs installed.'
    rm -f -- "$TMP/driver.exe"
    verify "$TMP/ngx/_nvngx.dll" "$NGX_SHA256"
    keep "$TMP/ngx/_nvngx.dll" _nvngx.dll
  fi
  # Everything is verified before any destination changes.
  (( need_dlss == 0 )) || place "$TMP/nvngx_dlss.dll" "$RUNTIME/nvngx_dlss.dll"
  (( need_dlssd == 0 )) || place "$TMP/nvngx_dlssd.dll" "$RUNTIME/nvngx_dlssd.dll"
  (( need_ngx == 0 )) || place "$TMP/ngx/_nvngx.dll" "$RUNTIME/ngx/_nvngx.dll"
  echo 'NVIDIA DLLs installed and verified.'
}

(( DO_DLLS == 0 )) || install_dlls

# --- the engine's models ---------------------------------------------------------------------------------------
BUILDER="$RUNTIME/tools/build-engine-models.sh"
# --- DLSS Frame Generation (fg/dlssg) -------------------------------------------------------------------------------
# A game that ships NVIDIA's nvngx_dlssg.dll gets it here on RDNA3/RDNA4: d4r-features.py translates the DLL's kernels
# on this machine (NVIDIA's code: they cannot ship) and routes OptiScaler through the DLSS-G host. After that,
# d4r.ini [FrameGeneration] Backend (dlssg/off), Model (full/lite) and Exact switch it at the next launch; a Backend =
# off chosen there survives this step. Fast no-op when the DLL was translated before.
fg_was_off() {   # set up before (KernelCache written) and switched off by the user since
  python3 -c 'import configparser, sys
c = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(";",))
c.read(sys.argv[1], encoding="utf-8-sig")
g = lambda k: c.get("FrameGeneration", k, fallback="").strip().lower()
sys.exit(0 if g("KernelCache") and g("Backend") == "off" else 1)' "$RUNTIME/d4r.ini"
}
fg_gpu() {   # RDNA3 or RDNA4 (the GPUs DLSS-G runs on), as d4r-features.py sees it
  python3 -c 'import importlib.util, sys
s = importlib.util.spec_from_file_location("f", sys.argv[1]); f = importlib.util.module_from_spec(s); s.loader.exec_module(f)
sys.exit(0 if (f.gpu_target() or "").startswith(("gfx11", "gfx12")) else 1)' "$1"
}
# NVIDIA's DLSS-G 310.9.16 and Streamline DLLs, verified, in $CACHE/nvidia/dlssg (downloaded once); prints that folder
fetch_dlssg() {
  local dir="$CACHE/nvidia/dlssg" f name sum missing=0
  for f in "${SL_FILES[@]}"; do read -r name sum <<<"$f"; valid "$dir/$name" "$sum" || missing=1; done
  if (( missing )); then
    echo "DLSS Frame Generation uses NVIDIA's DLSS-G 310.9.16 from the Streamline SDK, under NVIDIA's license terms:" >&2
    echo '  https://github.com/NVIDIA-RTX/Streamline/blob/main/license.txt' >&2
    ask "Download it now (~263 MiB, once: later installs use $dir)?" y >&2 || return 1
    command -v curl >/dev/null || { echo 'install.sh: missing curl' >&2; return 1; }
    echo 'Downloading NVIDIA Streamline SDK 2.14.16...' >&2
    curl --fail --location --show-error --retry 3 --connect-timeout 30 --progress-bar \
      --proto '=https' --proto-redir '=https' --output "$TMP/sl.zip" "$SL_URL" >&2 || return 1
    valid "$TMP/sl.zip" "$SL_SHA256" || { echo "install.sh: SHA-256 mismatch for $SL_URL" >&2; return 1; }
    mkdir -p -- "$TMP/sl"
    python3 -c 'import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
for n in sys.argv[3:]:
    open(sys.argv[2] + "/" + n, "wb").write(z.read("bin/x64/" + n))' "$TMP/sl.zip" "$TMP/sl" \
      $(for f in "${SL_FILES[@]}"; do printf '%s ' "${f%% *}"; done) || return 1
    rm -f -- "$TMP/sl.zip"
    for f in "${SL_FILES[@]}"; do
      read -r name sum <<<"$f"
      valid "$TMP/sl/$name" "$sum" || { echo "install.sh: SHA-256 mismatch for $name" >&2; return 1; }
    done
    mkdir -p -- "$dir"
    for f in "${SL_FILES[@]}"; do name=${f%% *}; cp -- "$TMP/sl/$name" "$dir/$name.tmp" && mv -f -- "$dir/$name.tmp" "$dir/$name"; done
  fi
  printf '%s\n' "$dir"
}
setup_fg() {
  (( DO_FG )) || return 0
  local game feat="$RUNTIME/d4r-features.py" out was_off=0 sl='' extra=()
  game=$GAME
  if (( ASI_LEGACY )); then
    echo 'DLSS Frame Generation: not set up. d4r.asi can only provide it to an OptiScaler with the Plugin API (the current'
    echo '  nightlies); this one is OptiScaler 0.9.'
    return 0
  fi
  if [[ -f "$ROOT/d4r.asi" ]] && (( PLUGIN == 0 )); then
    echo 'DLSS Frame Generation: not set up, because D4R_OPTISCALER_INI is set. Run install.sh without it (--game DIR) for that.'
    return 0
  fi
  [[ -f "$feat" && -f "$RUNTIME/fg/dlssg/nvngx.dll_dlssg_host.dll" && -f "$game/OptiScaler.ini" ]] || return 0
  need_python || { echo "DLSS Frame Generation: not set up ($NO_PYTHON)."; return 0; }
  fg_gpu "$feat" || { echo 'DLSS Frame Generation: not set up (it runs on RDNA3 and RDNA4 GPUs).'; return 0; }
  ! fg_was_off || was_off=1
  # NVIDIA's DLSS-G 310.9.16 when available (FG Lite, tuned kernels; also for games without DLSS-G), else the game's own
  if sl=$(fetch_dlssg); then
    extra=(--dll "$sl/nvngx_dlssg.dll" --streamline "$sl")
  else
    echo 'DLSS Frame Generation: no NVIDIA download; using the game'"'"'s own nvngx_dlssg.dll if it has one.'
  fi
  echo 'DLSS Frame Generation: translating its kernels for this GPU (a minute or two, once per DLL)...'
  (( PLUGIN == 0 )) || extra+=(--plugin --runtime "$RUNTIME" --opti-dir "$OPTI")
  if out=$(python3 "$feat" "$game" --fg dlssg "${extra[@]}" 2>&1); then
    (( PLUGIN == 0 )) || python3 "$RUNTIME/d4r_asi_install.py" --fg "$ROOT" --game "$GAME" ||
      echo 'DLSS Frame Generation: OptiScaler.ini was not updated (see above).'
    if (( was_off )); then
      # Backend only (the NGX route stays on the DLSS-G host, which passes everything through while it is off)
      python3 -c 'import importlib.util, sys
from pathlib import Path
s = importlib.util.spec_from_file_location("f", sys.argv[1]); f = importlib.util.module_from_spec(s); s.loader.exec_module(f)
f.set_d4r_ini(Path(sys.argv[2]), "off")' "$feat" "$RUNTIME" || true
      echo 'DLSS Frame Generation: kernels up to date; left off as d4r/d4r.ini says (Backend = dlssg turns it on).'
    elif (( PLUGIN )); then
      if grep -q 'OptiScaler generates the frames' <<<"$out"; then
        echo 'DLSS Frame Generation: ready. Select DLSS in the game, then turn on frame generation in OptiScaler'"'"'s menu (Insert).'
      else
        echo 'DLSS Frame Generation: ready. This game has its own: select DLSS and turn it on in the game'"'"'s settings.'
      fi
      ! grep '^Kept your own' <<<"$out" || true
      ! grep '^Proton prefix not found' <<<"$out" || true
      echo "  $RUNTIME/d4r.ini [FrameGeneration]: Model = auto (Lite on RDNA3, full on RDNA4) / full / lite, Backend = off."
    else
      if grep -q 'OptiScaler generates the frames' <<<"$out"; then
        echo 'DLSS Frame Generation: ready. The game has none of its own: select DLSS in the game, then turn on frame'
        echo '  generation in OptiScaler'"'"'s menu (Insert).'
      else
        echo 'DLSS Frame Generation: ready. Turn it on in the game.'
      fi
      echo '  d4r/d4r.ini [FrameGeneration]: Model = auto (Lite on RDNA3, full on RDNA4) / full / lite, Backend = off.'
    fi
  else
    echo "DLSS Frame Generation: not set up ($(printf '%s\n' "$out" | grep -v '^[[:space:]]*$' | tail -1))"
  fi
}
# AMD's FSR Ray Regeneration denoiser in d4r/ (cached in $CACHE/amd), on RDNA3 and RDNA4: FSR RR is then one of Ray
# Reconstruction's two denoisers. Not fatal: without it Ray Reconstruction uses DLSS RR.
setup_fsr_rr() {
  (( DO_FSR_RR )) || return 0
  local dst="$RUNTIME/amd_fidelityfx_denoiser_dx12.dll" cache="$CACHE/amd/amd_fidelityfx_denoiser_dx12-1.2.0.2740.dll"
  valid "$dst" "$FSR_RR_SHA256" && return 0
  if [[ -f "$RUNTIME/d4r-features.py" ]] && need_python && ! fg_gpu "$RUNTIME/d4r-features.py"; then
    return 0   # RDNA2: FSR RR needs RDNA3's or RDNA4's matrix instructions
  fi
  if ! valid "$cache" "$FSR_RR_SHA256"; then
    echo "FSR Ray Regeneration: AMD's denoiser lets Ray Reconstruction use FSR RR instead of DLSS RR (switchable in"
    echo "  OptiScaler's menu). AMD's FidelityFX SDK 2.3.0 binary, under AMD's license: $FSR_RR_LICENSE"
    ask 'Download it now (~14 MiB, once)?' y || { echo 'FSR Ray Regeneration: not downloaded (--no-fsr-rr skips this question).'; return 0; }
    if ! curl --fail --location --show-error --retry 3 --connect-timeout 30 --progress-bar --proto '=https' \
        --proto-redir '=https' --output "$TMP/fsr-rr.dll" "$FSR_RR_URL"; then
      echo 'FSR Ray Regeneration: download failed; Ray Reconstruction uses DLSS RR. Run install.sh again to retry.'; return 0
    fi
    valid "$TMP/fsr-rr.dll" "$FSR_RR_SHA256" ||
      { echo "FSR Ray Regeneration: SHA-256 mismatch for $FSR_RR_URL; not installed."; return 0; }
    mkdir -p -- "$CACHE/amd" && mv -f -- "$TMP/fsr-rr.dll" "$cache"
  fi
  cp -- "$cache" "$dst.tmp" && chmod 644 "$dst.tmp" && mv -f -- "$dst.tmp" "$dst"
  echo "Installed: $dst"
}
# OptiPatcher in OptiScaler's plugin folder ([Plugins] Path: d4r.asi's folder in an ASI install, else v10's default
# OptiScaler/plugins), with OptiScaler's ASI loading on. When it applies, OptiScaler turns DXGI spoofing off for that
# game by itself ("(OP) Yes, Spoof No" in its menu). Cached in $CACHE/optipatcher. A failure is reported, not fatal.
optipatcher_ini() {   # optipatcher_ini INI dir|enable: the plugin folder as a Linux path, or turn ASI loading on
  python3 - "$RUNTIME/d4r-features.py" "$1" "$GAME" "$2" <<'PY'
import importlib.util, sys
from pathlib import Path, PureWindowsPath
spec = importlib.util.spec_from_file_location('f', sys.argv[1]); f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)
ini, game, what = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
if what == 'enable':
    if f.ini_value(ini, 'Plugins', 'LoadAsiPlugins', '').strip().lower() not in ('true', '1', 'yes', 'on'):
        f.write_ini(ini, ini.read_bytes().decode('utf-8-sig'), [('Plugins', 'LoadAsiPlugins', 'true')])   # keeps CRLF
    sys.exit(0)
path = (f.ini_value(ini, 'Plugins', 'Path', '') or '').strip().strip('"')
if not path or path.lower() == 'auto':
    print(game / 'OptiScaler' / 'plugins')
elif PureWindowsPath(path).drive.upper() == 'Z:':   # Wine's drive for the Linux root
    print(Path('/', *PureWindowsPath(path).parts[1:]))
elif PureWindowsPath(path).drive or PureWindowsPath(path).root:
    sys.exit(f'[Plugins] Path {path} is not on Wine\'s Z: drive')
else:
    print(game.joinpath(*PureWindowsPath(path).parts))
PY
}
setup_optipatcher() {
  (( DO_OPTIPATCHER )) || return 0
  local ini="${D4R_OPTISCALER_INI:-$GAME/OptiScaler.ini}" plugins out cache
  cache="$CACHE/optipatcher/OptiPatcher_v$OPTIPATCHER_VERSION.asi"
  [[ -f "$ini" && -f "$RUNTIME/d4r-features.py" ]] || return 0
  need_python || { echo "OptiPatcher: not installed ($NO_PYTHON)."; return 0; }
  # the plugin leaves an OptiPatcher that is there
  if (( PLUGIN )) && [[ -n "$(find "$ROOT" -maxdepth 1 -type f -iname 'OptiPatcher*.asi' -print -quit)" ]]; then
    echo 'OptiPatcher is already installed.'; return 0
  fi
  if (( PLUGIN )); then out=$ROOT
  elif ! out=$(optipatcher_ini "$ini" dir 2>&1); then
    echo "OptiPatcher: not installed ($(printf '%s\n' "$out" | tail -1))."; return 0
  fi
  plugins=$out
  if valid "$plugins/OptiPatcher.asi" "$OPTIPATCHER_SHA256" &&
     [[ $(python3 -c 'import importlib.util, sys
from pathlib import Path
s = importlib.util.spec_from_file_location("f", sys.argv[1]); f = importlib.util.module_from_spec(s); s.loader.exec_module(f)
print(f.ini_value(Path(sys.argv[2]), "Plugins", "LoadAsiPlugins", "").strip().lower())' "$RUNTIME/d4r-features.py" "$ini") =~ ^(true|1|yes|on)$ ]]; then
    echo "OptiPatcher $OPTIPATCHER_VERSION is already installed."; return 0
  fi
  if ! valid "$cache" "$OPTIPATCHER_SHA256"; then
    echo 'OptiPatcher (MIT, https://github.com/optiscaler/OptiPatcher) makes supported games, such as Spider-Man 2,'
    echo "  hand OptiScaler DLSS's own inputs on AMD GPUs; other games are left as they are."
    ask "Download OptiPatcher $OPTIPATCHER_VERSION (~105 KiB) and add it to OptiScaler's plugins?" y ||
      { echo 'OptiPatcher: not installed (--no-optipatcher skips this question).'; return 0; }
    if ! curl --fail --location --show-error --retry 3 --connect-timeout 30 --silent --proto '=https' \
        --proto-redir '=https' --output "$TMP/OptiPatcher.asi" "$OPTIPATCHER_URL"; then
      echo 'OptiPatcher: download failed; not installed. Run install.sh again to retry.'; return 0
    fi
    valid "$TMP/OptiPatcher.asi" "$OPTIPATCHER_SHA256" ||
      { echo "OptiPatcher: SHA-256 mismatch for $OPTIPATCHER_URL; not installed."; return 0; }
    mkdir -p -- "$CACHE/optipatcher" && mv -f -- "$TMP/OptiPatcher.asi" "$cache"
  fi
  mkdir -p -- "$plugins" && cp -- "$cache" "$plugins/OptiPatcher.asi.tmp" && chmod 644 "$plugins/OptiPatcher.asi.tmp" &&
    mv -f -- "$plugins/OptiPatcher.asi.tmp" "$plugins/OptiPatcher.asi" ||
    { echo "OptiPatcher: could not write $plugins; not installed."; return 0; }
  if ! out=$(optipatcher_ini "$ini" enable 2>&1); then
    echo "OptiPatcher: copied to $plugins, but OptiScaler.ini was not updated ($(printf '%s\n' "$out" | tail -1))."; return 0
  fi
  echo "Installed: $plugins/OptiPatcher.asi (OptiScaler.ini [Plugins] LoadAsiPlugins=true)"
}
# d4r.asi beside this installer: connect it to OptiScaler (D3D12 pair, OptiScaler.ini)
setup_asi() {
  [[ -f "$ROOT/d4r.asi" ]] || return 0
  need_python || fail "$NO_PYTHON (see above)."
  local where=()
  if (( PLUGIN )); then where=(--game "$GAME"); else where=(--ini "$D4R_OPTISCALER_INI"); fi
  python3 "$RUNTIME/d4r_asi_install.py" "$ROOT" "${where[@]}" || fail 'could not set up d4r.asi (see above).'
}
done_msg() {
  setup_asi
  setup_fsr_rr
  setup_optipatcher
  setup_fg
  if (( ASI_LEGACY )); then
    echo 'Done. Start the game and select DLSS. This is OptiScaler 0.9: if the game does not offer DLSS, set the Steam launch'
    echo '  options that d4r/d4r-check.sh prints. An OptiScaler nightly needs none.'
  elif (( PLUGIN )); then
    # OptiScaler makes games offer DLSS on AMD only while it finds an nvngx_dlss.dll below its folder
    [[ -f "$RUNTIME/nvngx_dlss.dll" ]] ||
      echo "Warning: $RUNTIME/nvngx_dlss.dll is missing. Without it games do not offer DLSS. Run install.sh again without --engine-only."
    echo 'Done. Start the game and choose DLSS in its settings; d4r needs no Steam launch options. OptiScaler'"'"'s menu (Insert)'
    echo '  shows d4r as the upscaler.'
    echo "d4r's settings: $RUNTIME/d4r.ini. To remove d4r: bash \"$RUNTIME/uninstall.sh\""
  elif [[ -f "$ROOT/d4r.asi" ]]; then
    echo 'Done. Start the game and select DLSS; no launch options are needed.'
  elif [[ -f "$(dirname -- "$RUNTIME")/d4r_boot.dll" ]]; then
    echo 'Done. No Steam launch options are needed; select DLSS in the game (see the included README).'
  else
    echo 'Done. Follow the included README for Steam launch options.'
  fi
}
if [[ ! -f "$BUILDER" ]]; then
  (( DO_DLLS )) || fail "missing $BUILDER (this release has no engine-model builder)"   # --engine-only
  done_msg; exit 0
fi
# the builder lists the models it builds: Ray Reconstruction's for this GPU, Super Resolution's on every GPU
models=($(bash "$BUILDER" --list-rr-models) $(bash "$BUILDER" --list-sr-models))
drop_other_rr() {   # the Ray Reconstruction models of other GPUs, which earlier versions built everywhere
  local m
  for m in rr-d rr-e rr-f rr-f-fast rr-d-gfx11 rr-e-gfx11 rr-f-gfx11 rr-f-gfx11-fast rr-f-gfx10 rr-f-gfx10-fast; do
    [[ " ${models[*]} " == *" $m "* || ! -f "$RUNTIME/engine/$m/rr.txt" ]] || rm -rf -- "${RUNTIME:?}/engine/$m"
  done
}
# One build serves every game with the same DLLs, builder and model set: the key covers them and the accuracy choice.
key() {   # key EXACT(0|1)
  { echo "exact=$1"
    echo "models=${models[*]}"
    # K's (and on RDNA3 M's, L's and Ray Reconstruction's) native layers come from the kernels folder, for this GPU
    echo "arch=$(bash "$BUILDER" --gpu-arch)"
    [[ ! -d "$RUNTIME/kernels" ]] || (cd "$RUNTIME/kernels" && find . -type f \( -name '*.hsaco' -o -name rr-hip.txt \) -print0 | LC_ALL=C sort -z | xargs -0r sha256sum)
    # Model compilers accept per-layer K_DEFS_*, M_* arithmetic/tile options. Ray Reconstruction recipes ignore
    # inherited D4R_RR_*, D4R_RR2_* and D4R_PTX2RR_* (the builder clears them); the exact/fast choice is covered by
    # exact=$1 above. Only K_/M_ environment options can still change a model for the same accuracy choice.
    env | LC_ALL=C sort | sed -n -e '/^K_/p' -e '/^M_/p'
    sha256sum -- "$RUNTIME/nvngx_dlss.dll" "$RUNTIME/nvngx_dlssd.dll" 2>/dev/null | cut -d' ' -f1
    (cd "$RUNTIME/tools" && find . -type f ! -name '*.pyc' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum); } | sha256sum | cut -c1-16
}
have() { python3 "$RUNTIME/tools/models/model_tools.py" validate "$1" "${models[@]}" 2>/dev/null; }
STAMP="$RUNTIME/engine/.d4r-models"
[[ "$DO_ENGINE" == 0 ]] || need_python || fail "$NO_PYTHON (see above), so there are no engine models. --no-engine installs without them."
if [[ "$EXACT" == ask ]]; then
  EXACT=0
  for e in 0 1; do [[ -f "$STAMP" && "$(cat "$STAMP")" == "$(key $e)" ]] && EXACT=$e; done
fi
if (( REBUILD == 0 )) && [[ "$DO_ENGINE" != 0 && -f "$STAMP" && "$(cat "$STAMP")" == "$(key "$EXACT")" ]] && have "$RUNTIME/engine"; then
  echo 'The engine models in this folder are up to date.'
  done_msg; exit 0
fi
if [[ "$DO_ENGINE" == 0 ]]; then
  echo 'No engine models (--no-engine): d4r uses its normal path. Run install.sh again to build them.'
  done_msg; exit 0
fi
failed=()
KEY="$(key "$EXACT")"
SHARED="$CACHE/engine-models/$KEY"
copy_models() {   # copy_models FROM TO: whole model folders, each replaced by a rename
  local m
  mkdir -p -- "$2"
  for m in "${models[@]}"; do
    rm -rf -- "$2/$m.new"; cp -r -- "$1/$m" "$2/$m.new"
    rm -rf -- "$2/$m.old"; [[ ! -e "$2/$m" ]] || mv -- "$2/$m" "$2/$m.old"
    mv -- "$2/$m.new" "$2/$m"; rm -rf -- "$2/$m.old"
  done
}
if (( REBUILD == 0 )) && have "$SHARED"; then
  echo "Using the engine models built earlier ($SHARED)."
  copy_models "$SHARED" "$RUNTIME/engine"
else
  flags=(); (( EXACT == 0 )) || flags=(--exact)
  bash "$BUILDER" --rr-only "${flags[@]}" "$RUNTIME" || failed+=('Ray Reconstruction')
  if [[ -z "${D4R_PROTON:-}" && -z "$(bash "$BUILDER" --find-proton)" ]] && interactive; then
    echo 'The Super Resolution models render one test frame through Proton, and none was found in Steam.'
    read -r -p 'Path to a Proton folder (Enter to skip): ' D4R_PROTON || D4R_PROTON=''
    export D4R_PROTON
  fi
  if [[ -n "${D4R_PROTON:-}" || -n "$(bash "$BUILDER" --find-proton)" ]]; then
    bash "$BUILDER" --sr-only "${flags[@]}" "$RUNTIME" || failed+=('Super Resolution')
  else
    failed+=('Super Resolution')
    echo 'install.sh: no Proton found for the Super Resolution models.' >&2
  fi
  if (( ${#failed[@]} == 0 )); then
    # keep a copy for the next game
    rm -rf -- "$SHARED.tmp"; mkdir -p -- "$SHARED.tmp"
    for m in "${models[@]}"; do cp -r -- "$RUNTIME/engine/$m" "$SHARED.tmp/"; done
    rm -rf -- "$SHARED"; mv -- "$SHARED.tmp" "$SHARED"
  fi
fi
if (( ${#failed[@]} == 0 )); then
  printf '%s\n' "$KEY" > "$STAMP"
  drop_other_rr
  arch=$(bash "$BUILDER" --gpu-arch)
  [[ -z "$arch" ]] || echo "The engine models are for this GPU ($arch). After changing the graphics card, run install.sh again."
fi
if grep -qiE '^[[:space:]]*Enabled[[:space:]]*=[[:space:]]*(false|0|no|off)[[:space:]]*$' <(sed -n '/^\[Engine\]/,/^\[/p' "$RUNTIME/d4r.ini"); then
  echo 'Note: d4r/d4r.ini turns the engine off ([Engine] Enabled = false); set it to auto to use these models.'
fi
done_msg
if (( ${#failed[@]} )); then
  # not fatal: everything else is set up, and d4r runs what has no engine model on its normal path
  printf '\nNote: the engine models for %s were not built (reason above). d4r runs those on its normal path.\n' \
    "$(IFS=/; echo "${failed[*]}")"
  printf 'Fix the cause and run: bash install.sh --engine-only\n'
fi
