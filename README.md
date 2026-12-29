# d4r (dlss 4 radeon)

want to run xess (xmx) on radeon? check out [x4r](https://github.com/countervolts/x4r)!

nightly releases for d4r can be found [here](https://github.com/countervolts/d4r-nightly)

d4r runs NVIDIA's official DLSS Super Resolution and experimental Ray Reconstruction in DirectX 12 games on AMD Radeon GPUs, on Linux (Proton) and Windows. OptiScaler hands the game's DLSS call to d4r, which runs the network on its own native engine, or through [ZLUDA](https://github.com/vosen/ZLUDA) with hand-written RDNA2/3/4 kernels where the engine doesn't cover the model.

- **Models:** DLSS 3 CNN (E), DLSS 4 transformer (K, default), DLSS 4.5 (M, L). Ray Reconstruction D/E/F is experimental. DLSS 5 is purposely not supported.
- **Frame Generation:** NVIDIA's DLSS-G (2x-6x and FG Lite) on RDNA3 and RDNA4 ([docs](docs/frame-generation.md)).
- **Games:** [supported games](SUPPORTED_GAMES.md).

> **Not affiliated with NVIDIA or AMD.** Contact: discord `._ayo` or the [d4r discord server](https://discord.gg/mgTWpSq8f5).

## Install

The zips contain no NVIDIA files; the installers download the official ones from NVIDIA and verify their SHA-256 hashes.

There are two packages. The **plugin** (`-asi` zip) adds d4r to a stock OptiScaler nightly and is the one to try first: OptiScaler stays yours to update. The **full release** brings its own OptiScaler; use it if the plugin does not work in your game. It gets fixes, but new features go to the plugin.

**Linux (Proton), plugin**

1. Extract `d4r-<version>-linux-asi.zip` anywhere.
2. Run `bash install.sh` there and pick the game, or give its folder (needs curl, sha256sum and 7-Zip; no Python, sudo or ROCm). If the game has no OptiScaler, it offers to download the version d4r was tested with.
3. Pick a Proton version in Steam (tested: GE-Proton11-17). No launch options needed.

Full guide: [ASI guide](packaging/ASI_README.txt).

**Windows, plugin**

1. Put a current [OptiScaler nightly](https://github.com/optiscaler/OptiScaler-nightly/releases) in the game and run its `setup_windows.bat`.
2. Extract `d4r-<version>-windows-asi.zip` anywhere, run `install.cmd` and pick the game.
3. Launch the game and select DLSS.

**Linux (Proton), full release**

1. Extract `d4r-<version>.zip` next to the game's main `.exe`.
2. Run `bash install.sh` there (needs curl, sha256sum and 7-Zip; no Python, sudo or ROCm).
3. Pick a Proton version in Steam (tested: GE-Proton11-3). No launch options needed.

When updating, replace `dxgi.dll`, `d4r_boot.dll`, `d3d12.dll`, `d3d12core.dll` and `d4r/nvngx.dll` together. Full guide: [D4R_README.txt](packaging/D4R_README.txt).

**Windows, full release**

1. Extract the Windows zip next to the game's main `.exe` (move any existing `dxgi.dll`/`OptiScaler.ini` out first).
2. Run `install.cmd` (`install.bat` in the HIP/ZLUDA build).
3. Launch the game and select DLSS.

Needs Windows 10/11 and a current Adrenalin driver. Guides: [native D3D12](packaging/WINDOWS_README.txt), [HIP/ZLUDA](packaging/windows/WINDOWS_README.txt). Avoid anti-cheat games.

## In game

Open OptiScaler's menu (Insert):

- **DLSS model:** DLSS Settings → *Render Presets Override* → pick E, K, L or M → *Apply Changes*.
- **FSR:** set *Upscaler (DX12)* to *FSR 3.X/4* (FSR 4.1 on RDNA3/4 under GE-Proton, else FSR 3.1).

Defaults live in `d4r/d4r.ini`. For accuracy over speed set `[Kernels] PreferAccuracy = true` ([numerics](docs/native-kernels.md#numerics)).

## Results

RX 7700 XT, Linux, Ghost of Tsushima, 1440p, highest settings (2026-11-12):

| Mode | K FPS | K GPU time | FSR 4.1.1 FPS | FSR GPU time |
|---|---:|---:|---:|---:|
| Native AA | 56.5 | 1.72 ms | 53.9 | 2.20 ms |
| Quality | 73.7 | 1.66 ms | 70.4 | 2.19 ms |
| Balanced | 78.0 | 1.64 ms | 74.1 | 2.16 ms |
| Performance | 80.8 | 1.61 ms | 77.1 | 2.14 ms |
| Ultra Performance | 85.7 | 1.57 ms | 78.9 | 2.09 ms |

More (Windows, M/L, 1% lows): [performance](docs/performance.md), [videos](docs/videos.md).

## GPU support

| GPUs | Native kernels |
|---|---|
| RDNA3 (RX 7000, gfx110x) and RDNA 3.5 iGPUs (gfx115x) | K, M, L |
| RDNA4 (RX 9000, gfx120x) | K, M, L (native FP8) |
| RDNA2 (RX 6000, Steam Deck, gfx103x) | K; engine RR preset F via `rr-f-gfx10` (`v_dot2`; Speed = fast uses the no-prune int8 DP4A fast model `rr-f-gfx10-fast` on the Vulkan engine route) |
| RDNA1 and older | unsupported |

Anything else falls back to ZLUDA and can be much slower. Details: [native kernels](docs/native-kernels.md), [Windows GPU coverage](docs/windows-gpu-support.md).

## How it works / building

See [architecture](docs/architecture.md), [native engine](engine/README.md), [D3D12 engine](engine/d3d12/README.md) and [building](docs/building.md). `scripts/package_release.sh` and `scripts/package_release_windows.sh` build the release zips.

## Star History

<a href="https://www.star-history.com/?type=date&repos=countervolts%2Fd4r">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=countervolts/d4r&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=countervolts/d4r&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=countervolts/d4r&type=date&legend=top-left" />
 </picture>
</a>

## License

GNU General Public License, version 3 only (GPL-3.0-only; see [LICENSE](LICENSE)). The patches in `patches/` are offered under the licenses of the projects they modify: ZLUDA (Apache-2.0 or MIT) and vkd3d-proton (LGPL-2.1). See [NOTICE](NOTICE). The downloaded NVIDIA files and the kernels built from NVIDIA's code are not covered by this license.
