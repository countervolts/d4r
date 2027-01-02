<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/d4r-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/d4r-logo-light.svg" />
    <img alt="d4r (dlss for radeon)" src="docs/assets/d4r-logo-dark.svg" width="300" />
  </picture>
</p>

<p align="center">
  Run NVIDIA's official DLSS Super Resolution, Frame Generation,<br />
  and Ray Reconstruction in games on AMD Radeon GPUs.
</p>

<p align="center">
  <a href="https://github.com/countervolts/d4r/releases"><img alt="Latest release" src="https://img.shields.io/github/v/release/countervolts/d4r?style=flat&logo=github&logoColor=white&label=Release&labelColor=2d333b&color=5a9600" height="26" /></a>
  &nbsp;
  <a href="https://github.com/countervolts/d4r/releases"><img alt="Total downloads" src="https://img.shields.io/github/downloads/countervolts/d4r/total?style=flat&logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0iI2Y4NzE3MSI+PHBhdGggZD0iTTIuNzUgMTRBMS43NSAxLjc1IDAgMCAxIDEgMTIuMjV2LTIuNWEuNzUuNzUgMCAwIDEgMS41IDB2Mi41YzAgLjEzOC4xMTIuMjUuMjUuMjVoMTAuNWEuMjUuMjUgMCAwIDAgLjI1LS4yNXYtMi41YS43NS43NSAwIDAgMSAxLjUgMHYyLjVBMS43NSAxLjc1IDAgMCAxIDEzLjI1IDE0WiIvPjxwYXRoIGQ9Ik03LjI1IDcuNjg5VjJhLjc1Ljc1IDAgMCAxIDEuNSAwdjUuNjg5bDEuOTctMS45NjlhLjc0OS43NDkgMCAxIDEgMS4wNiAxLjA2bC0zLjI1IDMuMjVhLjc0OS43NDkgMCAwIDEtMS4wNiAwTDQuMjIgNi43OGEuNzQ5Ljc0OSAwIDEgMSAxLjA2LTEuMDZsMS45NyAxLjk2OVoiLz48L3N2Zz4=&label=Downloads&labelColor=2d333b&color=d61f26" height="26" /></a>
  &nbsp;
  <a href="https://discord.gg/mgTWpSq8f5"><img alt="Discord" src="https://img.shields.io/badge/Discord-Join%20Server-5865F2?style=flat&logo=discord&logoColor=white&labelColor=2d333b" height="26" /></a>
  <br />
  <a href="https://github.com/countervolts/d4r-nightly/releases"><img alt="Nightly release" src="https://img.shields.io/github/v/release/countervolts/d4r-nightly?include_prereleases&style=flat&logo=github&logoColor=93c5fd&label=Nightly&labelColor=2d333b&color=2f6feb" height="24" /></a>
  &nbsp;
  <a href="https://github.com/countervolts/d4r/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/countervolts/d4r?style=flat&logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0iI2UzYjM0MSI+PHBhdGggZD0iTTggLjI1YS43NS43NSAwIDAgMSAuNjczLjQxOGwxLjg4MiAzLjgxNSA0LjIxLjYxMmEuNzUuNzUgMCAwIDEgLjQxNiAxLjI3OWwtMy4wNDYgMi45Ny43MTkgNC4xOTJhLjc1MS43NTEgMCAwIDEtMS4wODguNzkxTDggMTIuMzQ3bC0zLjc2NiAxLjk4YS43NS43NSAwIDAgMS0xLjA4OC0uNzlsLjcyLTQuMTk0TC44MTggNi4zNzRhLjc1Ljc1IDAgMCAxIC40MTYtMS4yOGw0LjIxLS42MTFMNy4zMjcuNjY4QS43NS43NSAwIDAgMSA4IC4yNVoiLz48L3N2Zz4=&label=Stars&labelColor=2d333b&color=9e6a03" height="24" /></a>
  &nbsp;
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/github/license/countervolts/d4r?style=flat&label=License&labelColor=2d333b&color=6e7681" height="24" /></a>
</p>

---

OptiScaler hands the game's DLSS call to d4r, which runs the network on its own native engine, or through [ZLUDA](https://github.com/vosen/ZLUDA) with hand-written RDNA2/3/4 kernels where the engine doesn't cover the model. Works on Linux (Proton) and Windows.

- **Models:** DLSS 3 CNN (E, F on Linux Vulkan), DLSS 4 transformer (K, default), DLSS 4.5 (M, L). Ray Reconstruction D/E/F. DLSS 5 is purposely not supported.
- **Frame Generation:** NVIDIA's DLSS-G (2x to 6x and FG Lite) on RDNA3 and RDNA4 ([docs](docs/frame-generation.md)).
- **Games:** [verified games](SUPPORTED_GAMES.md) (verified ones, not a complete list).
- **Also check out:** [x4r](https://github.com/countervolts/x4r) if you want to run XeSS (XMX) on Radeon.

> **Not affiliated with NVIDIA or AMD.** Contact: discord `._ayo` or the [d4r discord server](https://discord.gg/mgTWpSq8f5).

<details open>
<summary><b>Contents</b></summary>

- [Install](#install)
- [In game](#in-game)
- [GPU support](#gpu-support)
- [Results](#results)
- [Verified games](SUPPORTED_GAMES.md)
- [How it works / building](#how-it-works--building)

</details>

## Install

The zips contain no NVIDIA files; the installers download the official ones from NVIDIA and verify their SHA-256 hashes. Nightly builds live in [countervolts/d4r-nightly](https://github.com/countervolts/d4r-nightly). **Avoid anti-cheat games.**

| Package | Best for | Notes |
|---|---|---|
| **Plugin (`-asi` zip)** | Try this first | Adds d4r to a stock OptiScaler nightly so OptiScaler stays yours to update. New features land here. |
| **Full release** | Fallback if the plugin fails in your game | Ships its own OptiScaler. Still receives fixes. |

### Linux (Proton), plugin

1. Extract `d4r-<version>-linux-asi.zip` anywhere.
2. Run `bash install.sh` there and pick the game, or give its folder (needs `curl`, `sha256sum`, and `7-Zip`; no Python, `sudo`, or ROCm). If the game has no OptiScaler, it offers to download the version d4r was tested with.
3. Pick a Proton version in Steam (tested: `GE-Proton11-17`). No launch options needed.

Full guide: [ASI guide](packaging/ASI_README.txt).

### Windows, plugin

1. Put a current [OptiScaler v10 nightly](https://github.com/optiscaler/OptiScaler-nightly/releases) in the game and run its `setup_windows.bat` (0.9 cannot load ASI plugins; `install.cmd` checks this).
2. Extract `d4r-<version>-windows-asi.zip` anywhere, run `install.cmd`, and pick the game.
3. Launch the game and select DLSS.

Full guide: [ASI guide](packaging/ASI_README.txt).

### Linux (Proton), full release

1. Extract `d4r-<version>.zip` next to the game's main `.exe`.
2. Run `bash install.sh` there (needs `curl`, `sha256sum`, and `7-Zip`; no Python, `sudo`, or ROCm).
3. Pick a Proton version in Steam (tested: `GE-Proton11-3`). No launch options needed.

When updating, replace `dxgi.dll`, `d4r_boot.dll`, `d3d12.dll`, `d3d12core.dll`, and `d4r/nvngx.dll` together. Full guide: [D4R_README.txt](packaging/D4R_README.txt).

### Windows, full release

1. Extract the Windows zip next to the game's main `.exe` (move any existing `dxgi.dll`/`OptiScaler.ini` out first).
2. Run `install.cmd` (`install.bat` in the HIP/ZLUDA build).
3. Launch the game and select DLSS.

Needs Windows 10/11 and a current Adrenalin driver. Guides: [native D3D12](packaging/WINDOWS_README.txt), [HIP/ZLUDA](packaging/windows/WINDOWS_README.txt).

## In game

Open OptiScaler's menu (`Insert`):

- **Plugin (`-asi`):** select **`D4R`** in OptiScaler's *Upscaler* menu (set automatically if it was left on `auto`, otherwise pick it manually). Use the **`d4r` tab** to configure models, Ray Reconstruction, Frame Generation, and log options. Settings saved in the tab override `OptiScaler/plugins/d4r/d4r.ini`.
- **Full release:** `DLSS Settings` → *Render Presets Override* → pick `E`, `K`, `L`, or `M` → *Apply Changes*. Defaults live in `d4r/d4r.ini`.

In `d4r.ini`, `[DLSS] Speed = exact` is the default (matches NVIDIA's rounding). Setting `Speed = fast` cuts about 18-28% GPU time on RDNA4 (~50 dB from `exact`); `[Kernels] PreferAccuracy = true` keeps `exact` and disables `RoundHistory` ([numerics](docs/native-kernels.md#numerics)).

## GPU support

Based on the native engine builders (`build_engine_models.py`, `build_engine_models.sh`) and `fg_install.py`:

| Arch | GPUs | SR | RR | DLSS-G |
|---|---|---|---|---|
| RDNA4 | RX 9000 (`gfx120x`) | K, M, L (FP8), E/F† | D, E, F | 2x-6x, Lite |
| RDNA3 / 3.5 | RX 7000 (`gfx110x`), `gfx115x` | K, M, L, E/F† | D, E, F | 2x-6x, Lite |
| RDNA2 | RX 6000, Deck (`gfx103x`) | K, M, L\*, E/F† | F\* | No |
| RDNA1 & older | Older Radeon | No | No | No |

\* **RDNA2:** native `K, M, L` and RR `F` (`rr-f-gfx10`, `rr-f-gfx10-fast` on `Speed = fast`) run on the Linux Vulkan engine only (`v_dot2`). On Windows, native D3D12 requires WMMA (RDNA3+), so RDNA2 falls back to ZLUDA (with native `K` kernels). † **DLSS 3 CNN (`E, F`)** runs on the Linux Vulkan engine only (not on Windows D3D12). Details: [native kernels](docs/native-kernels.md), [Windows GPU coverage](docs/windows-gpu-support.md), [RDNA2 speedups](docs/rdna2-speedups.md).

## Results

### Windows, native D3D12

Median GPU time per evaluation in **ms** (full methodology and RTX comparisons in [performance](docs/performance.md)).

**RDNA4** (RX 9070 XT, Adrenalin `26.12.1`, Performance mode, 2026-12-26; L since 2026-12-28):

| Output | K | K fast | M | M fast | L | L fast | RR F |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1080p | 0.59 | 0.49 | 0.75 | 0.63 | 1.11 | 0.89 | 1.28 |
| 1440p | 0.92 | 0.78 | 1.30 | 1.05 | 1.90 | 1.52 | 2.18 |
| 4K | 1.92 | 1.61 | 2.85 | 2.32 | 4.12 | 3.29 | 5.07 |

**RDNA3** (RX 7700 XT, Adrenalin `26.12.1`, 1440p output, 2026-12-22):

| Preset | Quality | Balanced | Performance | Ultra Perf. |
|---|---:|---:|---:|---:|
| K (DXIL) | 1.72 | 1.69 | 1.66 | 1.63 |
| M | 7.11 | 5.72 | 4.47 | 2.52 |
| L | 10.92 | 8.72 | 6.60 | 3.46 |

### Linux, in-game FPS

*This table is not updated and is RDNA3 only.*

RX 7700 XT, Linux, Ghost of Tsushima, 1440p, highest settings (2026-11-12):

| Mode | K FPS | K (ms) | FSR 4.1.1 | FSR (ms) |
|---|---:|---:|---:|---:|
| Native AA | 56.5 | 1.72 | 53.9 | 2.20 |
| Quality | 73.7 | 1.66 | 70.4 | 2.19 |
| Balanced | 78.0 | 1.64 | 74.1 | 2.16 |
| Performance | 80.8 | 1.61 | 77.1 | 2.14 |
| Ultra Perf. | 85.7 | 1.57 | 78.9 | 2.09 |

More (1% lows, older runs, Linux RDNA4): [performance](docs/performance.md), [videos](docs/videos.md).

## How it works / building

See [architecture](docs/architecture.md), [native engine](engine/README.md), [D3D12 engine](engine/d3d12/README.md), and [building](docs/building.md). `scripts/package_release.sh` and `scripts/package_release_windows.sh` build the release zips.

## Star History

<a href="https://www.star-history.com/?type=date&repos=countervolts%2Fd4r">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=countervolts/d4r&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=countervolts/d4r&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=countervolts/d4r&type=date&legend=top-left" />
 </picture>
</a>

## License

GNU General Public License, version 3 only (`GPL-3.0-only`; see [LICENSE](LICENSE)). The patches in `patches/` are offered under the licenses of the projects they modify: ZLUDA (Apache-2.0 or MIT) and vkd3d-proton (LGPL-2.1). See [NOTICE](NOTICE). The downloaded NVIDIA files and the kernels built from NVIDIA's code are not covered by this license.
