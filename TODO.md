# TODO

## 1. Windows RDNA2

- [ ] Confirm native K loads on the reporter's RX 6650 XT with the next nightly (was about 77 ms a frame, every
      kernel translated by ZLUDA).
- [ ] VRAM interop fails on gfx1032 (`import 801`), so every frame is staged through host memory (about 10 ms).
      Check this once K is native.

## 2. Games

- [ ] **#73 (Spider-Man 2, 9060 XT): `Input: FFX` smears trails**, and the first launch crashes with an out-of-VRAM
      error. OptiPatcher with `Input: DLSS` works.
  - [ ] Offer OptiPatcher in install.sh (Linux) too.
  - [ ] Out-of-VRAM crash on first launch: needs a log.
- [ ] **Crash on boot with spoofing on** (7800 XT, Windows 11). Needs logs.
- [ ] **Crimson Desert crash** (9060 XT). Needs logs; possibly related to #34.

## 3. Packaging and release

- [ ] Build the Windows package and check on the 9070 XT that k/m/l carry `hipnet.bin` and `hip/`.
- [ ] Linux release builds `<target>-swin-hip` for gfx110x only.
- [ ] Test install.ps1's OptiScaler.ini settings and OptiPatcher steps on Windows.
- [ ] Release 0.1.6 and a fresh Windows nightly.
