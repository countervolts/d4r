# D4R Windows Installer GUI

A lightweight WPF (.NET 8) graphical wrapper for installing D4R on Windows.

It downloads D4R releases from GitHub (or accepts a local archive or folder), verifies checksums when the release publishes one (the window says "not verified" when it does not, as for the nightlies), detects the GPU architecture, and runs the release's own installer script without changing how D4R itself works.

## Features

- Works best with the Universal two file install (`install.ps1 -Universal`), which keeps models and caches in `%LOCALAPPDATA%\d4r` (or `D4R_HOME`) and produces only `OptiScaler\plugins\d4r.asi` and `d4r.ini`.
- Includes an experimental **Install mode** selector (`Universal` / `Classic`) when supported by the selected release or local package, keeping the user's choice in `.d4r-gui.json`.
- After a Universal install finishes, runs a lightweight local read-only scan across Steam, Epic Games, GOG, and common game folders on all fixed drives to detect OptiScaler v10+ installs (Plugin API v3) and copy `d4r.asi` / `d4r.ini` directly into `plugins\`.
- Supports window Maximize/Restore and Windows 11 Snap Layouts with exact work-area framing across monitors and DPI scales.
- Backwards compatible fallback for older releases (`install-dependencies.py`, `install-dlss.ps1`, `install.cmd`, `install.bat`, and proxy `dxgi.dll` layouts).
- Automatic release checking for Stable (`countervolts/d4r`), Nightly (`countervolts/d4r-nightly`), and custom forks, URLs, or local archives/folders.
- Shows real disk state per version (`Installed`, `Cached`, `Online`) with per item cache cleanup buttons.
- All third party download and license checkboxes start unticked and clearly mark required first run acceptance before starting. What is not ticked is left out of the install, and once a release is extracted the tool asks again before starting it if its script needs other files than you agreed to.
- A Classic install also offers OptiPatcher and DLSS Frame Generation (NVIDIA Streamline).
- Detects RDNA1, RDNA2, RDNA3, RDNA3.5, and RDNA4 via DXGI (read only) and queries `build-engine-models.py` when present.
- Fast parallel HTTP Range downloads stored in `releases\<source>\<tag>\` beside the executable so manual scripts remain accessible.
- Dedicated local log file (`d4r-installer-gui.log`) beside the executable (or in `%LOCALAPPDATA%\d4r` if not writable).
- Three dark themes (`Warm`, `Black`, `Slate`) toggled from the footer.

## Privacy

- No telemetry or analytics. The tool itself only contacts GitHub (release lists, files and checksums) and an address you enter as a custom source. The release's own installer then fetches the third party files you agreed to.
- GitHub tokens: `GH_TOKEN` or `GITHUB_TOKEN`, when set, goes with the release list requests to `api.github.com`, for the public repositories too (it raises the rate limit; if GitHub refuses it, the tool asks again without it). For a custom repository the token typed in the window comes first, and if GitHub refuses access without one, the tool runs `gh auth token` and uses the GitHub CLI's. Only custom repositories' files are downloaded with a token. The tool never writes a token to its settings or logs, but a custom address is saved as you typed it, so do not put one in there.
- Files it stores in `%LOCALAPPDATA%\d4r` (or `D4R_HOME` / `D4R_CACHE_DIR`), besides what the release's installer keeps there:
  - `.d4r-gui.json`: the last custom source, the theme, the install mode, and the accepted third-party dependency version keys (`CustomSource`, `Theme`, `InstallMode`, `Accepted*Key`; automatically reset if a release changes versions).
  - `.d4r-version`: channel, version, date and source of the last Universal install.
  - `.d4r-releases-cache.json`: the last Stable and Nightly release lists, shown when GitHub cannot be reached.
- Beside the executable, or in the folder above if that is not writable: `releases\` (downloaded packages) and `d4r-installer-gui.log` (GPU name, local paths, custom source, the installer's output). After a Universal install a copy of `OptiScaler\` is put beside the executable.

## Building

Requires the .NET 8 SDK on Windows (or cross targeting with `EnableWindowsTargeting=true`).

```powershell
dotnet publish tools\d4r-installer-gui\D4RInstaller.csproj -c Release -r win-x64 --no-self-contained -p:PublishSingleFile=true -o dist\D4RInstaller-win-x64
```

Can also be trimmed down or modified to run strictly against local files by removing the release download calls in `ReleaseChecker.cs`.

The logic has tests that need no network, GPU or window (`tests/installer-gui`):

```powershell
dotnet test tests\installer-gui
```
