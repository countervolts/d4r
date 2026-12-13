#!/usr/bin/env bash
set -euo pipefail
# Builds OptiScaler for the Linux release on Linux: the source commit pinned in packaging/optiscaler-release.json with
# the patches below applied, compiled with clang-cl + lld-link against xwin's MSVC CRT and Windows SDK
# (scripts/optiscaler-linux, from m4r; clang-cl.patch only makes the sources compile with clang-cl). Prints the output
# folder (OptiScaler.dll, the patched OptiScaler.ini and the applied patches), reused while the commit and patches are
# unchanged. package_release.sh stages it in place of the release's own OptiScaler.dll.
# Patches: the d4r Ray Reconstruction denoiser switch (DLSS RR / FSR RR in OptiScaler's menu while the game runs). The
# other optiscaler-windows patches are for native Windows (under Proton the GPU is already reported as NVIDIA).
# Needs clang-cl, lld-link, llvm-rc, cmake, ninja and `xwin --accept-license splat --output ~/.xwin`.
# Env: OPTISCALER_SRC (clone, default build/optiscaler-linux-src), XWIN (default ~/.xwin), D4R_OPTISCALER_JOBS (default 4)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HERE="$ROOT/scripts/optiscaler-linux"
SRC="${OPTISCALER_SRC:-$ROOT/build/optiscaler-linux-src}"
XWIN="${XWIN:-$HOME/.xwin}"
COMMIT="$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['source_commit'])" \
  "$ROOT/packaging/optiscaler-release.json")"
PATCHES=("$ROOT/patches/optiscaler-windows/0008-d4r-rr-denoiser-switch.patch")
KEY="$( (echo "$COMMIT"; cat "${PATCHES[@]}" "$HERE"/*) | sha256sum | cut -c1-16)"
OUT="$ROOT/build/optiscaler-d4r-linux/$KEY"
if [[ -f "$OUT/OptiScaler.dll" && -f "$OUT/OptiScaler.ini" ]]; then
  echo "$OUT"
  exit 0
fi
for tool in clang-cl lld-link llvm-rc cmake ninja iconv; do
  command -v "$tool" >/dev/null || { echo "$tool not found" >&2; exit 1; }
done
[[ -d "$XWIN/crt/include" && -d "$XWIN/sdk/include/um" ]] ||
  { echo "no MSVC CRT / Windows SDK at $XWIN (xwin --accept-license splat --output $XWIN)" >&2; exit 1; }
if [[ ! -d "$SRC/.git" ]]; then
  git init -q "$SRC"
  git -C "$SRC" remote add origin https://github.com/optiscaler/OptiScaler.git
fi
git -C "$SRC" cat-file -e "$COMMIT^{commit}" 2>/dev/null || git -C "$SRC" fetch -q --depth 1 origin "$COMMIT"
# -f: the clone is a build cache; the patches are reapplied below.
git -C "$SRC" checkout -q -f "$COMMIT"
git -C "$SRC" clean -q -fdx
git -C "$SRC" submodule update --init --recursive --depth 1 -q
git -C "$SRC" submodule foreach -q --recursive 'git checkout -q -f -- . && git clean -q -fdx'
git -C "$SRC" apply "${PATCHES[@]}" "$HERE/clang-cl.patch"
# Windows sources include headers in whatever case: symlinks with the spelling they use
mapfile -t incs < <(python3 "$HERE/vcxproj.py" "$SRC/OptiScaler/OptiScaler.vcxproj" | sed -n 's/^INC //p')
python3 "$HERE/casefix.py" "$SRC" "${incs[@]}" >&2
BUILD="$ROOT/build/optiscaler-linux-build"
rm -rf "$BUILD"
cmake -S "$HERE" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DOPTI_ROOT="$SRC" -DXWIN="$XWIN" \
  -DCMAKE_TOOLCHAIN_FILE="$HERE/clang-cl-xwin.cmake" >&2
ninja -C "$BUILD" -j "${D4R_OPTISCALER_JOBS:-4}" >&2
mkdir -p "$OUT.tmp"
cp "$BUILD/OptiScaler.dll" "$SRC/OptiScaler.ini" "$OUT.tmp/"
cp "${PATCHES[@]}" "$OUT.tmp/"
rm -rf "$OUT"
mv "$OUT.tmp" "$OUT"
echo "$OUT"
