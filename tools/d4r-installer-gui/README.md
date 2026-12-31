# D4R Windows Installer GUI

A lightweight WPF (.NET 8) graphical wrapper for installing D4R on Windows.

It downloads D4R releases from GitHub (or accepts a local archive or folder), verifies checksums when available, detects the GPU architecture, and runs the release's own installer script without changing how D4R itself works.

## Features

- Works best with the Universal two file install (`install.ps1 -Universal`), which keeps models and caches in `%LOCALAPPDATA%\d4r` (or `D4R_HOME`) and produces only `OptiScaler\plugins\d4r.asi` and `d4r.ini`.
- Includes an experimental **Install mode** selector (`Universal` / `Classic`) when supported by the selected release or local package, keeping the user's choice in `.d4r-gui.json`.
- After a Universal install finishes, runs a lightweight local read-only scan across Steam, Epic Games, GOG, and common game folders on all fixed drives to detect OptiScaler v10+ installs (Plugin API v3) and copy `d4r.asi` / `d4r.ini` directly into `plugins\`.
- Supports window Maximize/Restore and Windows 11 Snap Layouts with exact work-area framing across monitors and DPI scales.
- Backwards compatible fallback for older releases (`install-dependencies.py`, `install-dlss.ps1`, `install.cmd`, `install.bat`, and proxy `dxgi.dll` layouts).
- Automatic release checking for Stable (`countervolts/d4r`), Nightly (`countervolts/d4r-nightly`), and custom forks, URLs, or local archives/folders.
- Shows real disk state per version (`Installed`, `Cached`, `Online`) with per item cache cleanup buttons.
- All third party download and license checkboxes start unticked and clearly mark required first run acceptance before starting.
- Detects RDNA1, RDNA2, RDNA3, RDNA3.5, and RDNA4 via DXGI (read only) and queries `build-engine-models.py` when present.
- Fast parallel HTTP Range downloads stored in `releases\<source>\<tag>\` beside the executable so manual scripts remain accessible.
- Dedicated local log file (`d4r-installer-gui.log`) beside the executable (or in `%LOCALAPPDATA%\d4r` if not writable).
- Three dark themes (`Warm`, `Black`, `Slate`) toggled from the footer.

## Privacy

- No telemetry, analytics, or external requests beyond GitHub release metadata/assets and the URLs the release's own installer fetches after consent.
- Optional GitHub tokens are held in memory only and never written to disk or logs.
- Only `CustomSource` and `Theme` are stored in `%LOCALAPPDATA%\d4r\.d4r-gui.json`.

## Building

Requires the .NET 8 SDK on Windows (or cross targeting with `EnableWindowsTargeting=true`).

```powershell
dotnet publish tools\d4r-installer-gui\D4RInstaller.csproj -c Release -r win-x64 --no-self-contained -p:PublishSingleFile=true -o dist\D4RInstaller-win-x64
```

Can also be trimmed down or modified to run strictly against local files by removing the release download calls in `ReleaseChecker.cs`.
