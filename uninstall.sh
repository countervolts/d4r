#!/usr/bin/env bash
# Removes d4r from a game: beside the proxy release's d4r/, inside the installed ASI plugin's d4r/, or from the extracted
# ASI package, which finds the plugin in the game you pick (like install.sh).
# Asks for one of two kinds of uninstall:
#   partial  d4r in this game only. The shared cache stays (~/.cache/d4r: NVIDIA's DLLs, the engine models; and the
#            DLSS-G kernel caches), so other games with d4r keep working and installing again is quick.
#   full     the same, plus the shared cache and the DLSS-G kernel caches. Other games with d4r then need
#            install.sh again for Frame Generation (their d4r.ini points at those kernels).
# What is d4r's: d4r/ as a whole; beside it, the files listed with their SHA-256 in d4r/package-files.sha256 (the
# release zip) and d4r/installed-files.sha256 (what install.sh added), each removed only while it still has that
# content. Releases without those lists, and files that changed (OptiScaler rewrites its INI), are recognised by
# their content as before. A game's own DLLs that d4r's ASI setup replaced come back from their .d4r-backup copies.
# The whole script is read before anything is deleted (it may delete itself).
{
set -euo pipefail

fail() { printf 'uninstall.sh: %s\n' "$*" >&2; exit 1; }
usage() {
  printf '%s\n' 'Usage: bash uninstall.sh [options] [extracted-release-directory]' \
    'Default directory: the one containing this script, regardless of your working directory.' \
    'Close the game first. Run it from a terminal and it asks which uninstall you want and confirms first.' \
    '  --partial      d4r in this game only; keep the shared cache for other games (the default with --yes)' \
    '  --full         also delete the shared cache (~/.cache/d4r, or D4R_CACHE_DIR: NVIDIA DLLs, engine models)' \
    '                 and the DLSS-G kernel caches (~/.cache/nvxrt, ~/.cache/nvxrt-gfx11)' \
    '  --purge-cache  same as --full' \
    '  --game DIR     ASI package: the game'"'"'s folder, when it is not above this script' \
    '  --yes          do not ask (also the behaviour without a terminal)' \
    '  --dry-run      only list what would be removed'
}
# d4r's own Python, first in PATH (d4r/d4r-python.sh); only finding a game from an extracted ASI package needs it
own_python() {
  if [[ -f "$RUNTIME/d4r-python.sh" ]]; then
    . "$RUNTIME/d4r-python.sh"
    ! d4r_python || return 0
  fi
  # named a game: do not remove something else instead
  [[ -z "$GAME_ARG" ]] || fail "d4r's own Python could not be set up, so $GAME_ARG was not searched. Run the uninstall.sh in the game's OptiScaler/plugins/d4r folder; it needs no Python. Nothing was changed."
  echo "uninstall.sh: d4r's own Python could not be set up, so no game was searched. If d4r is in a game, run the uninstall.sh" >&2
  echo "  in its OptiScaler/plugins/d4r folder; it needs no Python." >&2
  return 1
}
YES=0 KIND=ask DRY=0 GAME_ARG=''
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    -y|--yes) YES=1; shift ;;
    --partial) KIND=partial; shift ;;
    --full|--purge-cache) KIND=full; shift ;;
    --dry-run) DRY=1; shift ;;
    --game) [[ -n "${2:-}" ]] || { usage >&2; exit 2; }; GAME_ARG=$2; shift 2 ;;
    --game=*) GAME_ARG=${1#*=}; shift ;;
    -*) usage >&2; exit 2 ;;
    *) break ;;
  esac
done
[[ $# -le 1 ]] || { usage >&2; exit 2; }
ROOT=$(cd -- "${1:-$(dirname -- "${BASH_SOURCE[0]}")}" && pwd)
RUNTIME="$ROOT/d4r"
[[ ! -f "$ROOT/d4r.ini" ]] || RUNTIME="$ROOT"
[[ -f "$RUNTIME/nvngx.dll" && -f "$RUNTIME/d4r.ini" ]] || fail "no d4r runtime found in $ROOT"
PACKAGES=() GAME=''   # ASI: extracted packages inside the game folder, removed too
if [[ -f "$(dirname -- "$RUNTIME")/d4r.asi" ]]; then
  # run from the installed plugin (it has the install record; for OptiScaler 0.9 the files install.sh added), or from an
  # extracted package, which may be anywhere
  INPLACE=0
  if [[ -f "$RUNTIME/plugin-install.txt" || -f "$RUNTIME/installed-files.sha256" ]] ||
     { [[ -f "$RUNTIME/ngx/_nvngx.dll" ]] && ! grep -q '  d4r/ngx/_nvngx\.dll$' "$RUNTIME/package-files.sha256" 2>/dev/null; }; then INPLACE=1; fi
  if [[ -n "$GAME_ARG" || $INPLACE == 0 ]] && [[ -f "$RUNTIME/d4r_asi_install.py" ]] && own_python; then
    FOUND=$(mktemp)
    if python3 "$RUNTIME/d4r_asi_install.py" --locate "$(dirname -- "$RUNTIME")" --result "$FOUND" ${GAME_ARG:+--game "$GAME_ARG"} \
        $( (( YES == 0 )) || echo --yes); then
      { IFS= read -r GAME; IFS= read -r plugins; } < "$FOUND"
      rm -f -- "$FOUND"
      base=$(dirname -- "$RUNTIME")
      if [[ "$plugins" != "$base" ]]; then
        [[ "$base/" != "$GAME"/* ]] || PACKAGES+=("$base")
        ROOT=$plugins RUNTIME="$plugins/d4r"
      fi
    else
      rm -f -- "$FOUND"
      # a plugin folder from before the record, away from its game, still goes with this; a package is not one
      [[ -z "$GAME_ARG" && ! -f "$RUNTIME/../install.sh" ]] || exit 1
    fi
  fi
  if [[ -f "$RUNTIME/plugin-install.txt" ]]; then
    while IFS=$'\t' read -r kind f rest; do
      if [[ "$kind" == package && -f "$f/d4r/d4r_asi_install.py" ]]; then PACKAGES+=("$f"); fi
      if [[ "$kind" == ini && -z "$GAME" && -f "$f" ]]; then GAME=$(dirname -- "$f"); fi
    done < "$RUNTIME/plugin-install.txt"
  fi
  # a loaded DLL is mapped by the game's process
  if (( DRY == 0 )); then
    maps=$(grep -lsF -e " $(realpath -- "$RUNTIME")/" -e " $(realpath -- "$(dirname -- "$RUNTIME")")/d4r.asi" /proc/[0-9]*/maps | head -n 1 || true)
    if [[ -n "$maps" ]]; then
      fail "d4r is in use (process $(basename -- "$(dirname -- "$maps")")). Close the game, then run this again. Nothing was changed."
    fi
  fi
elif [[ -n "$GAME_ARG" ]]; then
  fail '--game is for the ASI package (d4r.asi)'
fi
CACHE="${D4R_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/d4r}"

interactive() { (( YES == 0 )) && [[ -t 0 && -t 1 ]]; }
ask() {   # ask "QUESTION" DEFAULT(y|n): 0 for yes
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
has() { grep -aqi -- "$2" "$1" 2>/dev/null; }   # has FILE TEXT: the file contains TEXT (any case)
sha() { sha256sum -- "$1" | cut -d' ' -f1; }

# The plan: paths to remove, files to restore (backup -> destination), INIs whose d4r route is reset, and notes.
REMOVE=() RESTORE_FROM=() RESTORE_TO=() INIS=() NOTES=()
UNDO=()   # ASI: OptiScaler.ini keys to set back, "FILE<TAB>SECTION<TAB>KEY<TAB>d4r's value<TAB>value before"
declare -A PLANNED=()
remove() {
  [[ -e "$1" || -L "$1" ]] || return 0
  [[ -z "${PLANNED[$1]:-}" ]] || return 0
  PLANNED[$1]=1; REMOVE+=("$1")
}
note() { NOTES+=("$*"); }
ini_value() {   # ini_value FILE SECTION KEY: its last value, which is the one OptiScaler uses
  awk -v s="$2" -v k="$3" '
    { sub(/\r$/, ""); if (NR == 1) sub(/^\357\273\277/, "") }
    /^[[:space:]]*\[/ { t = $0; sub(/^[[:space:]]*\[/, "", t); sub(/\].*$/, "", t); in_s = (tolower(t) == tolower(s)); next }
    in_s && /=/ && !/^[[:space:]]*[;#]/ {
      n = v = $0; sub(/=.*$/, "", n); gsub(/^[[:space:]]+|[[:space:]]+$/, "", n)
      if (tolower(n) == tolower(k)) { sub(/^[^=]*=/, "", v); gsub(/^[[:space:]]+|[[:space:]]+$/, "", v); value = v } }
    END { print value }' "$1"
}
plan_undo() {   # plan_undo FILE SECTION KEY OURS BEFORE: only where the value is still OURS, and once per key
  local now
  now=$(ini_value "$1" "$2" "$3")
  [[ -n "$now" && "${now,,}" == "${4,,}" && -z "${PLANNED[$1 $2.$3]:-}" ]] || return 0
  PLANNED["$1 $2.$3"]=1; UNDO+=("$1"$'\t'"$2"$'\t'"$3"$'\t'"$4"$'\t'"$5")
}

# ours FILE: d4r's vkd3d-proton, by the file lists' hashes; releases up to 2026-12-25 have the core as d4r12core.dll
ours() {
  [[ -f "$1" ]] || return 1
  [[ "$(basename -- "$1")" != d4r12core.dll* ]] || return 0
  ! has "$1" d4r12core || return 0
  # install.sh logs the backups it makes too: those are the game's
  [[ -n "$(grep -hsF -- "$(sha "$1")  " "$RUNTIME/package-files.sha256" "$RUNTIME/installed-files.sha256" | grep -vF '.d4r-backup')" ]]
}
# in_game FOLDER NAME: its path there, in any letter case (games ship the Agility SDK's D3D12Core.dll)
in_game() {
  local found
  found=$(find "$1" -maxdepth 1 -type f -iname "$2" -print -quit 2>/dev/null)
  printf '%s\n' "${found:-$1/$2}"
}
has_pair() { ours "$1/d4r12core.dll" || ours "$(in_game "$1" d3d12core.dll)"; }

if [[ -f "$RUNTIME/d3d12core.dll" || -f "$RUNTIME/d4r12core.dll" || -f "$(dirname -- "$RUNTIME")/d4r.asi" ]]; then
  # --- ASI: d4r.asi + d4r/ in OptiScaler's plugin folder; install.sh put the D3D12 pair beside the game -----------
  MODE=asi
  PLUGIN_DIR=$(dirname -- "$RUNTIME")
  remove "$PLUGIN_DIR/d4r.asi"
  for p in "${PACKAGES[@]}"; do remove "$p/d4r.asi"; remove "$p/d4r"; done
  d=$PLUGIN_DIR
  for _ in 1 2 3 4 5; do
    [[ -z "$GAME" ]] || ! has_pair "$GAME" || break
    if has_pair "$d"; then GAME=$d; break; fi
    [[ "$d" != / ]] || break
    d=$(dirname -- "$d")
  done
  if [[ -n "$GAME" ]]; then
    for name in d3d12.dll d3d12core.dll d4r12core.dll; do
      dst=$(in_game "$GAME" "$name") original=''
      # the oldest backup that is not one of d4r's own (updates used to back up the previous d4r version too)
      while IFS= read -r backup; do
        [[ -n "$backup" ]] || continue
        if [[ -z "$original" ]] && ! ours "$backup"; then original=$backup
        else remove "$backup"; fi
      done < <(ls -1tr -- "$dst".d4r-backup* 2>/dev/null)
      if [[ -n "$original" ]]; then
        RESTORE_FROM+=("$original"); RESTORE_TO+=("$dst"); PLANNED[$dst]=1
      elif ours "$dst"; then
        remove "$dst"
      elif [[ -f "$dst" ]]; then
        note "kept $dst: it is not d4r's"
      fi
    done
  else
    note "the game folder with d4r's d3d12core.dll was not found near $PLUGIN_DIR: setup never completed, nothing to restore"
  fi
  # NVIDIA's NGX core, which d4r_boot.dll added to the Proton prefix (it notes where), while it is still d4r's copy
  if [[ -f "$RUNTIME/prefix-files.txt" && -f "$RUNTIME/ngx/_nvngx.dll" ]]; then
    while IFS= read -r f; do
      [[ "$f" == /*/windows/system32/_nvngx.dll ]] && cmp -s -- "$f" "$RUNTIME/ngx/_nvngx.dll" || continue
      remove "$f"
    done < <(tr -d '\r' < "$RUNTIME/prefix-files.txt")
  fi
  # OptiScaler.ini routes NvngxPath to d4r.asi, or with Frame Generation to d4r's DLSS-G host in d4r/fg/dlssg: back
  # to auto, where it still points at this plugin. The INI can be beside the game, beside the loader, or in a Proton
  # prefix (GE-Proton's system32/umu).
  PLUGIN_WIN=''
  [[ ! -f "$RUNTIME/installation-plugin.txt" ]] || PLUGIN_WIN=$(tr -d '\r\n' < "$RUNTIME/installation-plugin.txt")
  candidates=("$PLUGIN_DIR/OptiScaler.ini" "$(dirname -- "$PLUGIN_DIR")/OptiScaler.ini")
  [[ -z "$GAME" ]] || candidates+=("$GAME/OptiScaler.ini")
  for steam in "$HOME/.local/share/Steam" "$HOME/.steam/steam" "$HOME/.var/app/com.valvesoftware.Steam/data/Steam"; do
    for f in "$steam"/steamapps/compatdata/*/pfx/drive_c/windows/system32/umu/OptiScaler.ini; do candidates+=("$f"); done
  done
  declare -A seen=()
  for f in "${candidates[@]}"; do
    [[ -f "$f" ]] || continue
    key=$(realpath -- "$f"); [[ -z "${seen[$key]:-}" ]] || continue; seen[$key]=1
    value=$(sed -n 's/^[[:space:]]*NvngxPath[[:space:]]*=[[:space:]]*//Ip' "$f" | tr -d '\r' | tail -n 1)
    lower=${value,,}; lower=${lower//\//\\}
    if [[ -n "$PLUGIN_WIN" && ( "$lower" == "${PLUGIN_WIN,,}" || "$lower" == *'\d4r\fg\dlssg\'* ) ]] ||
       [[ -z "$PLUGIN_WIN" && ( "$lower" == *d4r.asi || "$lower" == *'\d4r\fg\dlssg\'* ) && ( "$f" != */compatdata/* ) ]]; then
      INIS+=("$f")
    fi
  done
  # OptiScaler v10's plugin route: the keys the installer changed (d4r/plugin-install.txt), and any upscaler choice that
  # names d4r, which is gone after this. Proton prefixes hold other games' INIs too: there only what the record names.
  if [[ -f "$RUNTIME/plugin-install.txt" ]]; then
    while IFS=$'\t' read -r kind f name ours before; do
      [[ "$kind" == ini && -n "$before" ]] || continue
      # a game folder that was moved since: the INI found from here
      if [[ ! -f "$f" ]]; then
        for f in "${candidates[@]}"; do [[ -f "$f" && "$f" != */compatdata/* ]] && break; done
        [[ -f "$f" && "$f" != */compatdata/* ]] || continue
      fi
      plan_undo "$(realpath -- "$f")" "${name%%.*}" "${name#*.}" "$ours" "$before"
    done < "$RUNTIME/plugin-install.txt"
  fi
  for f in "${!seen[@]}"; do
    [[ "$f" != */compatdata/* ]] || continue
    for name in Dx11Upscaler Dx12Upscaler VulkanUpscaler RRUpscaler; do plan_undo "$f" Upscalers "$name" d4r auto; done
    plan_undo "$f" FrameGen FGNvngxReplacement d4r auto
  done
  (( ${#INIS[@]} + ${#UNDO[@]} )) || note 'no OptiScaler.ini routes to this d4r.asi (if OptiScaler fails to find DLSS, set [Libraries] NvngxPath=auto)'
  remove "$RUNTIME"
else
  # --- proxy: OptiScaler as dxgi.dll, d4r's vkd3d-proton pair and d4r/ in the game folder ----------------------
  MODE=proxy
  GAME=$(dirname -- "$RUNTIME")
  manifest="$RUNTIME/source/optiscaler.json"
  ours=0
  if [[ -f "$GAME/dxgi.dll" ]]; then
    if [[ -f "$manifest" ]] && grep -q "\"$(sha "$GAME/dxgi.dll")\"" "$manifest"; then ours=1
    elif has "$GAME/dxgi.dll" optiscaler; then ours=1
    fi
  fi
  if (( ours )); then
    remove "$GAME/dxgi.dll"; remove "$GAME/OptiScaler.ini"; remove "$GAME/OptiScaler.log"; remove "$GAME/OptiScaler"
    remove "$GAME/d4r_boot.dll"
    for f in "$GAME"/OptiScaler.ini.d4r-features-backup-*; do remove "$f"; done
  elif [[ -f "$GAME/dxgi.dll" ]]; then
    note "kept $GAME/dxgi.dll, OptiScaler.ini and OptiScaler/: that dxgi.dll is not OptiScaler"
  fi
  vkd3d=0
  for name in d3d12.dll d3d12core.dll; do
    if has "$GAME/$name" vkd3d; then remove "$GAME/$name"; vkd3d=1
    elif [[ -f "$GAME/$name" ]]; then note "kept $GAME/$name: it is not d4r's vkd3d-proton"; fi
  done
  # d4r's vkd3d-proton writes its shader cache beside the game
  if (( vkd3d )); then for f in "$GAME"/vkd3d-proton.cache*; do remove "$f"; done; fi
  for name in amd_fidelityfx_dx12.dll amd_fidelityfx_upscaler_dx12.dll; do
    [[ ! -f "$GAME/$name" ]] ||
      note "kept $GAME/$name (older d4r releases put it there, but games ship it too; verify the game's files in Steam if FSR breaks)"
  done
  remove "$GAME/D4R_README.txt"; remove "$GAME/install.sh"
  remove "$RUNTIME"
fi

# --- the file lists: the release's files and what install.sh added, each removed while it still matches ---------
# A line is "SHA256  PATH", PATH relative to the release folder (the one holding d4r/) or absolute. A path listed more than once (installs
# of different versions) is d4r's if it matches any of its hashes.
declare -A SUMS=()
LISTED=()
LISTS=("$RUNTIME/package-files.sha256" "$RUNTIME/installed-files.sha256")
for p in "${PACKAGES[@]}"; do LISTS+=("$p/d4r/package-files.sha256"); done
for list in "${LISTS[@]}"; do
  [[ -f "$list" ]] || continue
  from=$(dirname -- "$(dirname -- "$list")")
  while IFS= read -r line; do
    sum=${line%%  *} path=${line#*  }
    [[ "$sum" =~ ^[0-9a-f]{64}$ && -n "$path" && "$path" != "$line" ]] || continue
    [[ "$path" == /* ]] || path="$from/$path"
    case "$path" in "$RUNTIME"|"$RUNTIME"/*) continue ;; esac   # d4r/ goes as a whole
    case "$(basename -- "$path")" in *.d4r-backup*) continue ;; esac   # the game's originals: restored above
    [[ -n "${SUMS[$path]:-}" ]] || LISTED+=("$path")
    SUMS[$path]+=" $sum"
  done < "$list"
done
planned_dir() {   # planned_dir PATH: PATH or a folder above it is already being removed
  local d=$1
  while [[ "$d" != / && "$d" != . ]]; do [[ -z "${PLANNED[$d]:-}" ]] || return 0; d=$(dirname -- "$d"); done
  return 1
}
CHANGED=()
for path in "${LISTED[@]}"; do
  ! planned_dir "$path" || continue
  [[ -f "$path" || -L "$path" ]] || continue
  if [[ " ${SUMS[$path]} " == *" $(sha "$path") "* ]]; then remove "$path"; else CHANGED+=("$path"); fi
done
(( ${#CHANGED[@]} == 0 )) ||
  note "kept, changed since d4r installed them (delete them yourself if they are not yours):$(printf '\n    %s' "${CHANGED[@]}")"
BASE=$(dirname -- "$RUNTIME")
[[ "$(realpath -- "${BASH_SOURCE[0]}")" != "$BASE/uninstall.sh" ]] || remove "$BASE/uninstall.sh"
# the folders those files leave empty (OptiScaler/plugins, OptiScaler/streamline), never the game's own
DIRS=()
for path in "${LISTED[@]}"; do
  d=$(dirname -- "$path")
  while [[ "$d" != "$BASE" && "$d" != "$GAME" && "$d" != / ]] &&
        [[ "$d" == "$BASE"/* || ( $MODE == asi && -n "$GAME" && "$d" == "$GAME"/* ) ]]; do DIRS+=("$d"); d=$(dirname -- "$d"); done
done

# --- the shared caches (full uninstall) --------------------------------------------------------------------------
CACHES=()
for d in "$CACHE" "$HOME/.cache/nvxrt" "$HOME/.cache/nvxrt-gfx11"; do [[ -d "$d" ]] && CACHES+=("$d"); done
kc=$(sed -n '/^\[FrameGeneration\]/,/^\[/s/^[[:space:]]*KernelCache[[:space:]]*=[[:space:]]*//p' "$RUNTIME/d4r.ini" | tr -d '\r' | tail -n 1)
[[ "$kc" != /* || ! -d "$kc" || " ${CACHES[*]} " == *" $kc "* ]] || CACHES+=("$kc")

if [[ $MODE == asi ]]; then echo "d4r (ASI plugin in $PLUGIN_DIR${GAME:+, game folder $GAME}):"
else echo "d4r (in $GAME):"; fi
if [[ "$KIND" == ask ]]; then
  KIND=partial
  if interactive && (( ${#CACHES[@]} )); then
    size=$(du -shc -- "${CACHES[@]}" 2>/dev/null | tail -n 1 | cut -f1)
    echo
    echo 'Which uninstall?'
    echo '  1) Partial: d4r in this game only. Keeps the shared cache, so other games with d4r keep working and'
    echo "     installing again is quick (no downloads, no model builds)."
    echo "  2) Full: d4r in this game and the shared cache (${size:-?}):"
    printf '       %s\n' "${CACHES[@]}"
    echo '     Other games with d4r then need install.sh again for Frame Generation.'
    while true; do
      read -r -p 'Choose 1 or 2 [1] ' answer || { echo; answer=''; }
      case "${answer//[[:space:]]/}" in
        ''|1|p|P|partial) KIND=partial; break ;;
        2|f|F|full) KIND=full; break ;;
        *) echo '  Please answer 1 or 2 (or press Enter for partial).' ;;
      esac
    done
  fi
fi
[[ "$KIND" == full ]] || CACHES=()
echo
(( ${#REMOVE[@]} )) && { echo 'Remove:'; printf '  %s\n' "${REMOVE[@]}"; }
for i in "${!RESTORE_TO[@]}"; do printf 'Restore the game'"'"'s own %s\n  from %s\n' "${RESTORE_TO[$i]}" "${RESTORE_FROM[$i]}"; done
(( ${#INIS[@]} )) && { echo 'Set [Libraries] NvngxPath=auto (a backup is kept beside it) in:'; printf '  %s\n' "${INIS[@]}"; }
# false from before the install: OptiScaler loads no plugins then, as it was
if [[ $MODE == asi && " ${UNDO[*]} " == *$'\tPlugins\tLoadAsiPlugins\ttrue\tfalse'* ]]; then
  others=$(find "$PLUGIN_DIR" -maxdepth 1 -iname '*.asi' | while IFS= read -r f; do [[ -n "${PLANNED[$f]:-}" ]] || basename -- "$f"; done | paste -sd, -)
  [[ -z "$others" ]] || note "[Plugins] LoadAsiPlugins goes back to false, as it was before d4r. Set it to true if you use $others"
fi
(( ${#UNDO[@]} )) && {
  echo 'Set back in OptiScaler.ini (a backup is kept beside it):'
  for u in "${UNDO[@]}"; do IFS=$'\t' read -r f section key ours before <<< "$u"; echo "  [$section] $key: $ours -> $before  ($f)"; done
}
(( ${#CACHES[@]} )) && { echo 'Remove the shared cache:'; printf '  %s\n' "${CACHES[@]}"; }
(( ${#NOTES[@]} )) && printf 'Note: %s\n' "${NOTES[@]}"
if (( DRY )); then echo 'Dry run: nothing changed.'; exit 0; fi
ask "Uninstall d4r now ($KIND)?" y || { echo 'Nothing changed.'; exit 0; }

put_ini() {   # put_ini FILE: FILE.d4r-tmp, awk's output, becomes FILE; awk ends the last line even when FILE did not
  [[ -z "$(tail -c 1 -- "$1" | tr -d '\n')" ]] || truncate -s -1 -- "$1.d4r-tmp"
  chmod --reference="$1" -- "$1.d4r-tmp"
  mv -f -- "$1.d4r-tmp" "$1"
}
ini_reset() {   # ini_reset FILE SECTION KEY: KEY=auto in [SECTION], keeping the file's line endings
  awk -v s="[$2]" -v k="$3" '
    { line = $0; cr = (sub(/\r$/, "", line) ? "\r" : "") }
    line ~ /^[[:space:]]*\[/ { t = line; gsub(/[[:space:]]/, "", t); in_s = (tolower(t) == tolower(s)) }
    in_s && tolower(line) ~ "^[[:space:]]*" tolower(k) "[[:space:]]*=" { print k "=auto" cr; next }
    { print }' "$1" > "$1.d4r-tmp" && put_ini "$1"
}
for f in "${INIS[@]}"; do
  cp -p -- "$f" "$f.d4r-uninstall-backup"
  dlssg=0; grep -qi '^[[:space:]]*NvngxPath[[:space:]]*=.*d4r.fg.dlssg' "$f" && dlssg=1
  ini_reset "$f" Libraries NvngxPath
  # Frame Generation as install.sh set it (OptiScaler's DLSS-G output through d4r's host): back to OptiScaler's own
  (( dlssg == 0 )) || for k in Enabled FGInput FGOutput; do ini_reset "$f" FrameGen "$k"; done
  echo "Reset d4r's route: $f"
done
declare -A SAVED=()
for f in "${INIS[@]}"; do SAVED[$(realpath -- "$f")]=1; done   # the loop above has backed these up
for u in "${UNDO[@]}"; do
  IFS=$'\t' read -r f section key ours before <<< "$u"
  [[ -n "${SAVED[$f]:-}" ]] || cp -p -- "$f" "$f.d4r-uninstall-backup"
  SAVED[$f]=1
  # through the environment: awk -v would read the backslashes of a Windows path as escapes. BINMODE: awk on Windows
  # (Git Bash, MSYS2) keeps the CRs too; elsewhere it is a variable nothing reads
  OURS=$ours BEFORE=$before awk -v BINMODE=3 -v s="$section" -v k="$key" '
    { line = $0; cr = (sub(/\r$/, "", line) ? "\r" : "") }
    { t = line; if (NR == 1) sub(/^\357\273\277/, "", t) }
    t ~ /^[[:space:]]*\[/ { sub(/^[[:space:]]*\[/, "", t); sub(/\].*$/, "", t); in_s = (tolower(t) == tolower(s)) }
    in_s && line ~ /=/ && line !~ /^[[:space:]]*[;#]/ {
      n = v = line; sub(/=.*$/, "", n); gsub(/^[[:space:]]+|[[:space:]]+$/, "", n)
      sub(/^[^=]*=/, "", v); gsub(/^[[:space:]]+|[[:space:]]+$/, "", v)
      if (tolower(n) == tolower(k) && tolower(v) == tolower(ENVIRON["OURS"])) {
        if (ENVIRON["BEFORE"] != "<missing>") print k "=" ENVIRON["BEFORE"] cr
        next } }
    { print }' "$f" > "$f.d4r-tmp" && put_ini "$f"
  echo "Set back: [$section] $key ($f)"
done
for i in "${!RESTORE_TO[@]}"; do
  mv -f -- "${RESTORE_FROM[$i]}" "${RESTORE_TO[$i]}"
  echo "Restored: ${RESTORE_TO[$i]}"
done
for p in "${REMOVE[@]}"; do
  rm -rf -- "$p"
done
(( ${#REMOVE[@]} == 0 )) || echo "Removed ${#REMOVE[@]} d4r item(s)."
# deepest first
while IFS= read -r d; do
  [[ -z "$d" ]] || rmdir -- "$d" 2>/dev/null || true
done < <((( ${#DIRS[@]} )) && printf '%s\n' "${DIRS[@]}" | awk '{ print length($0) "\t" $0 }' | sort -rn | cut -f2- | uniq)
for d in "${CACHES[@]}"; do rm -rf -- "$d"; echo "Removed the shared cache: $d"; done
echo
echo 'd4r is uninstalled. If you added PROTON_FORCE_NVAPI=1 DXVK_NVAPI_GPU_ARCH=AD100 (or D4R_ variables) to the'
echo 'game'"'"'s Steam launch options for an older release, remove them. If the game shipped its own dxgi.dll or d3d12.dll, use'
echo 'Properties > Installed Files > Verify integrity of game files to get them back.'
exit 0
}
