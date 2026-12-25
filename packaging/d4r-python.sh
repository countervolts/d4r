#!/usr/bin/env bash
# d4r's own Python with numpy, for the installer, the model builder and the frame generation setup: d4r/python's two
# archives (python-build-standalone's CPython and numpy's wheel from PyPI, unmodified), unpacked once into ~/.cache/d4r.
# The system's Python is never used, whatever is installed. The same files are downloaded if the archives are gone.
# scripts/package_release.sh reads these pins. Shipped as d4r/d4r-python.sh.
#
# usage: bash d4r/d4r-python.sh SCRIPT.py [ARGUMENTS]     runs SCRIPT.py with it
#        . d4r/d4r-python.sh; d4r_python || exit 1        puts it first in PATH, so python3 is this one, also for children
#   D4R_CACHE_DIR  the cache (default ~/.cache/d4r)
D4R_PYTHON_VERSION=3.14.11
D4R_PYTHON_URL=https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.14.11%2B20261215-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
D4R_PYTHON_SHA256=af8720bd1e0d71d84f3da6cbf0d8ac93fc1bc381e868f173c880a3f134bd0b19
D4R_NUMPY_VERSION=2.5.4
D4R_NUMPY_URL=https://files.pythonhosted.org/packages/16/d5/928078d2b28f26829b138b4a6c3980045022fb409f570657a224ae60ef4e/numpy-2.5.4-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
D4R_NUMPY_SHA256=d549420b8858885cea8838a727842249218b9c1da24dd517e25c9c7a948310a3
D4R_PYTHON_ARCHIVES="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/python"

# by its output: a truncated python3 can exit 0
d4r_python_works() { [[ "$("$1/bin/python3" -c 'import ctypes, numpy, sqlite3; print("works")' 2> /dev/null)" == works ]]; }
d4r_python_archive() {   # d4r_python_archive URL SHA256 DIR: the path of the release's copy, else of a download into DIR; verified
  local name=${1##*/} file
  name=${name//%2B/+}
  file="$D4R_PYTHON_ARCHIVES/$name"
  if [[ ! -f "$file" || "$(sha256sum < "$file" | cut -d' ' -f1)" != "$2" ]]; then
    echo "  d4r/python/$name is missing or damaged: downloading it..." >&2
    file="$3/$name"
    curl -fL --retry 3 --progress-bar -o "$file" "$1" >&2 || { echo "d4r-python: could not download $1" >&2; return 1; }
    [[ "$(sha256sum < "$file" | cut -d' ' -f1)" == "$2" ]] || { echo "d4r-python: $1 is not the expected file" >&2; return 1; }
  fi
  printf '%s\n' "$file"
}
d4r_python_unpack() (   # d4r_python_unpack DIR (a subshell: its own lock and cleanup)
  mkdir -p -- "$(dirname -- "$1")" && [[ -w "$(dirname -- "$1")" ]] ||
    { echo "d4r-python: cannot write to $(dirname -- "$1") (D4R_CACHE_DIR moves the cache)" >&2; exit 1; }
  exec 9> "$1.lock"
  flock 9 2> /dev/null || true   # two installers at once: the second finds it unpacked
  if d4r_python_works "$1"; then exit 0; fi
  echo "Unpacking d4r's own Python $D4R_PYTHON_VERSION (once: $1)..." >&2
  tmp="$(mktemp -d "$1.XXXXXX")" || exit 1
  trap 'rm -rf -- "$tmp"' EXIT
  python="$(d4r_python_archive "$D4R_PYTHON_URL" "$D4R_PYTHON_SHA256" "$tmp")" || exit 1
  numpy="$(d4r_python_archive "$D4R_NUMPY_URL" "$D4R_NUMPY_SHA256" "$tmp")" || exit 1
  tar -xzf "$python" -C "$tmp" || exit 1   # python/{bin,lib,...}
  "$tmp/python/bin/python3" -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \
    "$numpy" "$tmp/python/lib/python${D4R_PYTHON_VERSION%.*}/site-packages" || exit 1
  d4r_python_works "$tmp/python" || { echo "d4r-python: d4r's own Python does not start on this system, or cannot import numpy" >&2; exit 1; }
  rm -rf -- "$1" && mv -- "$tmp/python" "$1"
)
d4r_python() {
  local dir="${D4R_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/d4r}/python-$D4R_PYTHON_VERSION-numpy-$D4R_NUMPY_VERSION"
  [[ "$dir" == /* ]] || dir="$PWD/$dir"
  # the user's settings for their own Python would lead this one to other modules
  unset PYTHONHOME PYTHONPATH PYTHONSTARTUP
  export PYTHONNOUSERSITE=1
  if [[ "$PATH" == "$dir/bin:"* ]] && d4r_python_works "$dir"; then return 0; fi
  d4r_python_works "$dir" || d4r_python_unpack "$dir" || return 1
  export PATH="$dir/bin:$PATH"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  [[ $# -gt 0 ]] || { echo 'usage: bash d4r-python.sh SCRIPT.py [ARGUMENTS]' >&2; exit 2; }
  d4r_python || exit 1
  exec python3 "$@"
fi
