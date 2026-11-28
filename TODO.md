# TODO

## 1. Windows RDNA2: native K kernels never load (about 12 fps)

The RX 6650 XT log shows K at about 77 ms per frame: every kernel is translated by ZLUDA, and none of the gfx1032
native layers are used.

Cause: in the native Windows branch of `tools/d4r_nvngx_shim_config.cpp` (around line 239), the shim never sets
`D4R_ZLUDA_CACHE_HOME`. The bridge then has no cache root, because there is no `XDG_CACHE_HOME` or `HOME` on
Windows, so it calls `prepare_native_kernels(NULL)`. That makes the manifest NULL, and the bridge unsets
`D4R_ZLUDA_NATIVE_DIR` without logging anything (`tools/wine_nvcuda_bridge.c`, lines 652 and 1103).

- [ ] VRAM interop fails on gfx1032 (`import 801`), so every frame is staged through host memory (about 10 ms).
      Check this once K is native.

## 3. Frame generation

- [ ] Added improved frame pacing 

- [ ] **#72 (RE Requiem, 9070 XT): trails on hair and hand edges that get worse with the multiplier.** Fix the
      frame dump first: it freezes the game right after `dump: triggered`, and only writes the params file. The params
      to check are placeholder camera vectors, identity `ClipToPrevClip`, MVs that are not dilated, and no HUD-less
      or UI inputs.
  - [ ] Get a dump from the reporter and check the params above.
- [ ] **HUD/UI corruption** (#66 Cyberpunk, Subnautica 2). The HUD-input log from 77dfcf6 is in place; get a log
      from the next nightly.
- [ ] **Latency above 4x** (Subnautica 2, #66). Retest on the next nightly.
- [ ] **#66: `grid barrier timed out` cost.** Retest with the new FG optimizations.

## 4. Games

- [ ] **#74 (Mortal Shell II, 9060 XT): Ray Reconstruction is never created.** RR D/E/F load, the game creates only
      SR preset K, and nothing in d4r's log says why ("Upscaler failed to run!" toasts too). d4r's side of the log
      never shows a RR CreateFeature, so the game (or OptiScaler answering capabilities itself) chose SR.
  - [ ] Get a log (d4r and OptiScaler) from a nightly with that line; then fix the side that drops RR.
- [ ] **#73 (Spider-Man 2, 9060 XT): `Input: FFX` smears trails**, and the first launch crashes with an out-of-VRAM
      error. OptiPatcher with `Input: DLSS` works. Either support the FFX route, or default to OptiPatcher with DLSS
      inputs.
- [ ] **Crash on boot with spoofing on** (7800 XT, Windows 11). Needs logs.
- [ ] **Crimson Desert crash** (9060 XT). Needs logs; possibly related to #34.

## 5. Packaging and release

- [ ] Ship d4r as an OptiScaler ASI plugin or custom DLL with an external `d4r` folder, so it works with any v10
      build (#73 and many Discord requests).
- [ ] Stop shipping a custom `OptiScaler.ini`; let `setup_windows.bat` write it.
- [ ] Have the installer fetch or enable OptiPatcher.
- [ ] Release 0.1.6 and a fresh Windows nightly.

## 6. Performance

- [ ] RR preset F on RDNA4 Windows (about 11.8 ms on a 9060 XT). This is the most requested item.
- [ ] RDNA4 K/M/L (9060 XT: K about 2 ms, M about 4 ms, L about 6 ms at Balanced 1440p). A community write-up
      (`d4r-vs-wronggpu-analysis.md` on Discord) reports M about 1 ms faster when recorded fully in the game's command
      list. Needs an RDNA4 owner to profile.

## 7. GitHub replies

- [ ] #68: answer the question about whether the Windows ZLUDA patches should carry patch 0009's LLVM
      strict-FP-division hunks. Then close.
- [ ] #66: items 1 and 4 are fixed; split the HUD part into its own issue and close.
- [ ] #71: RR padded inputs and the absolute NvngxPath landed in dbbbd88; keep it open for FG.
- [ ] #73: the pause-menu error spam is fixed in 8f99494.

## Linux

- Nothing open. Star Citizen needs GE or CachyOS Proton's built-in OptiScaler (0.9 pre10) plus fake system32 DLLs
  to get past EAC; d4r hasn't been tried there.
