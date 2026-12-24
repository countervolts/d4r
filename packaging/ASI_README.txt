d4r ASI add-on: d4r as a plugin for OptiScaler
==============================================

d4r runs NVIDIA's DLSS on AMD Radeon GPUs. This package is for people who already use
OptiScaler: it adds d4r to it as a plugin (d4r.asi) and does not contain, replace or change
OptiScaler itself. If you do not use OptiScaler, take d4r's full release instead.

There are two packages: d4r-<version>-windows-asi.zip for Windows and d4r-<version>-asi.zip for
Linux (Proton). Use the one for your system; their d4r folders are not the same.


What has been tested
--------------------
New: one tester has played it so far, Marvel's Spider-Man 2 on an RX 9060 XT with a stock
OptiScaler nightly: Super Resolution K and Ray Reconstruction F ran. DLSS Frame Generation
through the plugin, DirectX 11 games and Vulkan games are untested. Please report how it runs. Do not use it in games with anti-cheat: it can get an account banned.


Windows
-------
You need:
- an AMD Radeon GPU, RDNA3 or RDNA4 recommended, with AMD's current driver;
- a current OptiScaler v10 nightly in the game, unchanged, set up with its setup_windows.bat:
  https://github.com/optiscaler/OptiScaler-nightly/releases
  Older ones, such as 0.9 or the October 2026 nightlies, cannot load d4r as a plugin; the
  installer checks this and stops.

Install:
1. Close the game. Extract the whole zip anywhere, for example into the game folder.
2. Double-click install.cmd. Outside a game folder it lists the Steam, Epic and GOG games that
   have OptiScaler: type the game's number, or the folder that holds OptiScaler.ini. One
   extracted zip does for all your games: run it again for the next one.
   Without questions: install.cmd -Yes -Game "D:\Games\My Game"
3. Start the game and choose DLSS in its settings. OptiScaler's menu (Insert) has a d4r tab.

What install.cmd does:
- copies d4r.asi and the d4r folder into OptiScaler's plugin folder (OptiScaler\plugins, or the
  one [Plugins] Path in OptiScaler.ini names);
- downloads NVIDIA's DLSS files (about 1 GB, once for all games) and builds d4r's models from
  them on your PC. That takes a few minutes, once for all games: mostly work for the processor,
  plus a few test frames on the GPU. You need no Python: d4r brings its own and uses only that;
- sets these keys in OptiScaler.ini, after saving a copy as OptiScaler.ini.d4r-backup.<time>:
    [Plugins]   LoadAsiPlugins=true          (OptiScaler loads no plugins without it)
    [Upscalers] Dx12Upscaler=d4r             (only if it was auto)
    [Upscalers] RRUpscaler=d4r               (only if it was auto)
    [Hooks]     HookOriginalNvngxOnly=true   (only if it was auto)
- on RDNA3 and RDNA4, offers DLSS Frame Generation. If you say yes and have not picked another
  frame generation, it also sets [FrameGen] FGNvngxReplacement=d4r, FGInput=Upscaler,
  FGOutput=DLSSG and Enabled=true, [Spoofing] SpoofHAGS=true, and [fakenvapi] ForceReflex=2 and
  LowLatencyOutput=4, and adds NVIDIA's Streamline DLLs to OptiScaler\streamline;
- offers OptiPatcher, another OptiScaler plugin, which helps some games offer DLSS.

Values you chose yourself stay. If you picked another upscaler, choose "d4r" in OptiScaler's menu.
For a DirectX 11 game, choose "d4r" there too (untested).
Options: -Yes (no questions), -NoFrameGeneration, -NoOptiPatcher, -NoFsrRr, -NoEngine (no models).

Update: extract the new zip and run its install.cmd. It keeps the settings you changed in d4r.ini.
From d4r's full release: run that release's uninstall.cmd first, then put the OptiScaler nightly in
the game, then install the plugin.

Settings: the d4r tab in OptiScaler's menu (models, Ray Reconstruction, frame generation, log), or
all of them in OptiScaler\plugins\d4r\d4r.ini. What you save in the menu wins over d4r.ini.
Log: OptiScaler\plugins\d4r\d4r_nvngx.log. No log after a start means OptiScaler did not run d4r.

Uninstall: close the game and run OptiScaler\plugins\d4r\uninstall.cmd (add -DryRun to only see
what it would do). It removes d4r's files and sets the keys above back to what they were, where
they still have d4r's value. OptiScaler, its other settings and your other plugins stay, and so do
the OptiScaler.ini backups. It asks whether to also delete the downloads and models that other
games with d4r share.


Linux / Proton
--------------
You need Bash, Python 3, curl, sha256sum and 7zz, 7z or 7za, and an OptiScaler that is already set
up in the game (dxgi.dll, winmm.dll and so on, or GE-Proton's built-in one): a current v10 nightly,
or 0.9.4.

1. Put d4r.asi, the d4r folder and install.sh together in OptiScaler's plugin folder, for example
   <game>/OptiScaler/plugins/ (v10) or <game>/plugins/ (0.9.4).
2. Close the game and run there: bash install.sh
   It downloads and checks NVIDIA's DLLs, builds the models, copies the bundled D3D12 files
   (d3d12.dll and d4r12core.dll) beside the game's .exe and connects OptiScaler.ini, with backups
   (*.d4r-backup.*). For an INI that is not above the plugin folder (GE-Proton's
   windows/system32/umu/OptiScaler.ini): D4R_OPTISCALER_INI=/path/OptiScaler.ini bash install.sh
3. Steam launch options (tested with GE-Proton11-3):
     PROTON_FORCE_NVAPI=1 DXVK_NVAPI_GPU_ARCH=AD100 %command%

With v10 it sets the four keys above and [Plugins] Path. With 0.9.4 it points [Libraries] NvngxPath
at d4r.asi instead.

- OptiScaler must not be installed as d3d12.dll: d4r brings its own. OptiScaler's nvngx.dll mode
  loads no plugins.
- PROTON_OPTISCALER_CONFIG values are applied again at every start: keep them in line with the keys.
- If you move the game, run install.sh again.
- OptiScaler 0.9.4 only: d4r/d4r-features.py sets up its frame generation and latency options
  (python3 d4r-features.py --help).
- Uninstall: bash uninstall.sh (--dry-run lists the changes first). It also restores the game's own
  d3d12.dll from its backup.


Licenses
--------
d4r is GPL-3.0-only and not affiliated with NVIDIA, AMD or the OptiScaler project. Third-party
notices and sources are in d4r/licenses/ and d4r/source/SOURCES.txt. NVIDIA's files are downloaded
from NVIDIA under its own terms, and the models built from them are for your own use only:
  https://github.com/NVIDIA/DLSS/blob/v310.7.0/LICENSE.txt
  https://www.nvidia.com/en-us/drivers/nvidia-license/
https://github.com/countervolts/d4r
