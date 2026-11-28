#!/usr/bin/env bash
# Builds the Minecraft JNI bridge (libd4r_mc.so), the offline replay test and the stock nvxrt layer next to them.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cmake -S "$HERE/native" -B "$HERE/build/native" -DCMAKE_BUILD_TYPE=Release
cmake --build "$HERE/build/native" -j"$(nproc)"
# the stock layer (no tracing): VK_NVX_binary_import emulation on RADV, built out of tree so d4r's fg/ stays untouched
SRC="$HERE/build/nvxrt-fix"
mkdir -p "$SRC"
cp "$ROOT"/fg/dlssg/nvxrt/{nvxrt.cpp,scan.cpp,util.cpp,util.h,Makefile,nvxrt_layer.json} "$SRC/"
(cd "$SRC" && patch -s -p0 nvxrt.cpp < "$HERE/patches/nvxrt-queuesubmit2-khr.patch")
make -C "$SRC" build/libVkLayer_nvxrt.so build/nvxrt_layer.json build/nvxrt-scan >/dev/null
LAYER="$SRC/build"
mkdir -p "$HERE/build/d4r/layer"
cp "$LAYER/libVkLayer_nvxrt.so" "$LAYER/nvxrt_layer.json" "$HERE/build/d4r/layer/"
cp "$HERE/build/native/libd4r_mc.so" "$HERE/build/d4r/"
cp "$SRC/build/nvxrt-scan" "$HERE/build/d4r/"
echo "built: $HERE/build/d4r/{libd4r_mc.so,layer/} and $HERE/build/native/fg_replay_test"

# Windows x86_64 build of the same three pieces (mingw-w64 cross compiler, statically linked), for the universal jar.
# Skipped when the cross compiler is not installed; the jar then only carries the Linux files.
WCXX=${WCXX:-x86_64-w64-mingw32-g++}
if command -v "$WCXX" >/dev/null; then
  WI="$HERE/build/win-include"; rm -rf "$WI"; mkdir -p "$WI/win32"
  cp -r /usr/include/vulkan /usr/include/vk_video "$WI/"
  JH=$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")/include
  cp "$JH/jni.h" "$WI/"
  cat > "$WI/jni_md.h" <<'JNIMD'
#ifndef _JAVASOFT_JNI_MD_H_
#define _JAVASOFT_JNI_MD_H_
#define JNIEXPORT __declspec(dllexport)
#define JNIIMPORT __declspec(dllimport)
typedef long jint;
typedef long long jlong;
typedef signed char jbyte;
#endif
JNIMD
  mkdir -p "$HERE/build/d4r/layer-windows"
  "$WCXX" -std=c++20 -O2 -s -shared -static -I"$HERE/native/fg" -I"$HERE/build/native" -I"$WI" \
    -o "$HERE/build/d4r/d4r_mc.dll" "$HERE/native/fg/fg_mc.cpp" "$HERE/native/fg/fg_engine.cpp"
  "$WCXX" -std=c++17 -O2 -s -shared -static -I"$WI" -o "$HERE/build/d4r/layer-windows/VkLayer_nvxrt.dll" "$SRC/nvxrt.cpp" "$SRC/util.cpp"
  sed 's#./libVkLayer_nvxrt.so#./VkLayer_nvxrt.dll#' "$SRC/build/nvxrt_layer.json" > "$HERE/build/d4r/layer-windows/nvxrt_layer.json"
  "$WCXX" -std=c++17 -O2 -s -static -o "$HERE/build/d4r/nvxrt-scan.exe" "$SRC/scan.cpp" "$SRC/util.cpp"
  echo "built Windows: $HERE/build/d4r/{d4r_mc.dll,nvxrt-scan.exe,layer-windows/}"
fi
