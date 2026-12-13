# TODO

## 1. Windows RDNA2

- [ ] Confirm native K loads on the reporter's RX 6650 XT with the next nightly (was about 77 ms a frame, every
      kernel translated by ZLUDA).
- [ ] VRAM interop fails on gfx1032 (`import 801`), so every frame is staged through host memory (about 10 ms).
      Check this once K is native.

## 3. Frame generation

- [ ] Improved frame pacing (not started; the Minecraft engine's game-frame-time pacer in d17fb5f is a model).
- [ ] **#72 (RE Requiem, 9070 XT): trails on hair and hand edges that get worse with the multiplier.** The params to
      check are placeholder camera vectors, identity `ClipToPrevClip`, MVs that are not dilated, and no HUD-less or
      UI inputs. 77ce9c3's all-zero-matrix guard (#76) may already cover the `ClipToPrevClip` case.
  - [ ] Get a dump from the reporter and check the params above.
- [ ] **HUD/UI corruption** (#66 Cyberpunk, Subnautica 2). Needs a HUD-input log from a tester on the next nightly.
- [ ] **Latency above 4x** (Subnautica 2, #66). Retest on the next nightly.
- [ ] **#66: `grid barrier timed out` cost.** Retest with the new FG optimizations.

## 4. Games

- [ ] **#74 (Mortal Shell II, 9060 XT): Ray Reconstruction is never created.** RR D/E/F load, the game creates only
      SR preset K ("Upscaler failed to run!" toasts too); d4r never sees a RR CreateFeature, so the game (or
      OptiScaler answering capabilities itself) chose SR.
  - [ ] Get a log (d4r and OptiScaler) from a nightly with the capability line; then fix the side that drops RR.
- [ ] **#73 (Spider-Man 2, 9060 XT): `Input: FFX` smears trails**, and the first launch crashes with an out-of-VRAM
      error. OptiPatcher with `Input: DLSS` works.
  - [ ] Offer OptiPatcher in install.sh (Linux) too.
  - [ ] Out-of-VRAM crash on first launch: needs a log.
- [ ] **Crash on boot with spoofing on** (7800 XT, Windows 11). Needs logs.
- [ ] **Crimson Desert crash** (9060 XT). Needs logs; possibly related to #34.

## 5. Packaging and release

- [ ] Build the Windows package and check on the 9070 XT that k/m/l carry `hipnet.bin` and `hip/`.
- [ ] RR F's rr2 HIP stages (`kernels/rr/build_vkhip_f.sh`) need clang on the user's machine: not packaged.
- [ ] Linux release builds `<target>-swin-hip` for gfx110x only.
- [ ] Test install.ps1's OptiScaler.ini settings and OptiPatcher steps on Windows.
- [ ] Release 0.1.6 and a fresh Windows nightly.

## 6. Performance

- [ ] RR preset F on RDNA4 Windows (about 11.8 ms on a 9060 XT). This is the most requested item.
- [ ] RDNA4 K/M/L (9060 XT: K about 2 ms, M about 4 ms, L about 6 ms at Balanced 1440p). A community write-up
      (`d4r-vs-wronggpu-analysis.md` on Discord) reports M about 1 ms faster when recorded fully in the game's command
      list. Needs an RDNA4 owner to profile.
