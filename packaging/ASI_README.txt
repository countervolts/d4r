d4r ASI add-on: d4r as a plugin for OptiScaler
==============================================

d4r runs NVIDIA's DLSS on AMD Radeon GPUs. This package adds d4r to OptiScaler as a plugin
(d4r.asi). It does not contain, replace or change OptiScaler itself. On Linux the installer can
download OptiScaler for a game that does not have it. If the plugin does not work in your game,
take d4r's full release instead.

There are two packages: d4r-<version>-windows-asi.zip for Windows and d4r-<version>-linux-asi.zip for
Linux (Proton). Use the one for your system; their d4r folders are not the same.


What has been tested
--------------------
New, and played by few people so far. One tester ran Marvel's Spider-Man 2 on an RX 9060 XT with a stock
OptiScaler nightly on Windows: Super Resolution K and Ray Reconstruction F ran. On Linux it has been
played in Subliminal on an RX 7700 XT. DirectX 11 games and Vulkan games are untested. Please report
how it runs. Do not use it in games with anti-cheat: it can
get an account banned.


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
    [Upscalers] Dx12Upscaler=D4R             (only if it was auto)
    [Upscalers] RRUpscaler=D4R               (only if it was auto)
- on RDNA3 and RDNA4, offers DLSS Frame Generation. If you say yes and have not picked another
  frame generation, it also sets [FrameGen] FGNvngxReplacement=D4R, FGInput=Upscaler,
  FGOutput=DLSSG and Enabled=true, [Spoofing] SpoofHAGS=true, and [fakenvapi] ForceReflex=2 and
  LowLatencyOutput=4, and adds NVIDIA's Streamline DLLs to OptiScaler\streamline.
  You turn it on in OptiScaler's menu (Insert).
  In a game with its own DLSS Frame Generation (it has a sl.dlss_g.dll) you turn it on in the game's
  settings instead. There the keys are FGInput=nvngxfg, FGOutput=nofg and Enabled=false, ForceReflex=0,
  LowLatencyOutput=2 and LatencyFlex1Mode=2, and [Spoofing] SpoofedDeviceId=0x2C05 and
  SpoofedGPUName=NVIDIA GeForce RTX 5070 Ti (with OptiScaler's own RTX 4090 games offer 2x only).
  An install from before this gets them when you run install.cmd again. Not tested in a game yet;
- with -FramePacing driver, on RDNA4 and in a game with its own DLSS Frame Generation, lets AMD's
  driver time the generated frames: in a test program they came at far more even times and about
  15 ms sooner. Two games have run with it. The keys are then FGInput=dlssg, FGOutput=flipmeter,
  Enabled=auto and LowLatencyOutput=3. It makes one generated frame per real one (2x) and needs full
  screen or borderless full screen, V-Sync off and no overlay over the game: elsewhere only the game's
  own frames are shown. -FramePacing normal goes back; without the option it stays as it is;
- offers OptiPatcher, another OptiScaler plugin, which helps some games offer DLSS.

Values you chose yourself stay. If you picked another upscaler, choose "D4R" in OptiScaler's menu.
For a DirectX 11 game, choose "D4R" there too (untested).
Options: -Yes (no questions), -NoFrameGeneration, -FramePacing driver or normal, -NoOptiPatcher, -NoFsrRr,
-NoEngine (no models).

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
You need:
- an AMD Radeon GPU, RDNA3 or RDNA4 recommended;
- Bash, curl, sha256sum, 7zz, 7z or 7za, and a Proton in Steam. ROCm is in the package, and so is d4r's
  own Python, the only one it uses. Nothing needs sudo;
- a current OptiScaler v10 nightly in the game, unchanged, set up with its setup_linux.sh:
  https://github.com/optiscaler/OptiScaler-nightly/releases
  The installer stops at one that cannot load d4r as a plugin. For 0.9.4 see below.

Install:
1. Close the game. Extract the whole zip anywhere, for example into the game folder.
2. Run in the extracted folder: bash install.sh
   Outside a game folder it lists the Steam, Heroic, Legendary and Lutris games that have
   OptiScaler: type the game's number, or the folder that holds OptiScaler.ini. One extracted zip
   does for all your games: run it again for the next one.
   Without questions: bash install.sh --yes --game "/path/to/My Game"
   No OptiScaler in the game yet? Give the game's folder (--game, or at the question): the installer
   offers to download the OptiScaler nightly d4r was tested with (about 55 MB, once) and adds it as
   dxgi.dll. It never replaces a file that is there. With --yes, add --with-optiscaler.
3. Start the game and choose DLSS in its settings. OptiScaler's menu (Insert) has a d4r tab.
   d4r needs no Steam launch options. Old PROTON_FORCE_NVAPI=1 DXVK_NVAPI_GPU_ARCH=AD100 ones do
   no harm and can go.

What install.sh does:
- copies d4r.asi and the d4r folder into OptiScaler's plugin folder (OptiScaler/plugins, or the
  one [Plugins] Path in OptiScaler.ini names);
- downloads NVIDIA's DLSS files (about 1 GB, once for all games) and builds d4r's models from
  them on your PC (once for all games);
- copies d4r's d3d12.dll and d3d12core.dll beside the game's .exe. A file of the game's or yours
  that they replace is kept as <name>.d4r-backup.<time>;
- sets these keys in OptiScaler.ini, after saving a copy as OptiScaler.ini.d4r-backup.<time>:
    [Plugins]   LoadAsiPlugins=true          (OptiScaler loads no plugins without it)
    [Upscalers] Dx12Upscaler=D4R             (only if it was auto)
    [Upscalers] RRUpscaler=D4R               (only if it was auto)
    [Hooks]     HookOriginalNvngxOnly=true   (only if it was auto)
    [fakenvapi] UseFakenvapi=false           (only if it was auto)
- on RDNA3 and RDNA4, sets up DLSS Frame Generation. It asks before it downloads NVIDIA's files for
  it (about 263 MB, once). If you have not picked another frame generation, it also sets [FrameGen]
  FGNvngxReplacement=D4R, FGInput=Upscaler, FGOutput=DLSSG and Enabled=true, and [Spoofing]
  SpoofHAGS=true, and adds NVIDIA's Streamline DLLs to OptiScaler/streamline. Streamline files of
  your own stay. You turn it on in OptiScaler's menu (Insert), also in a game with its own DLSS Frame
  Generation: the game's own setting has no effect then;
- on RDNA3 and RDNA4, offers AMD's FSR Ray Regeneration, a second denoiser for Ray Reconstruction;
- offers OptiPatcher, another OptiScaler plugin, which helps some games offer DLSS.

Values you chose yourself stay. If you picked another upscaler, choose "D4R" in OptiScaler's menu.
Options: --yes (no questions), --no-fg, --no-optipatcher, --no-fsr-rr, --no-engine (no models).
bash install.sh --help lists the rest.

- OptiScaler must not be installed as d3d12.dll: d4r brings its own. dxgi.dll and winmm.dll are fine.
- If the installer says "Proton prefix not found" and the game hides frame generation: start the
  game once, close it and run install.sh again.
- If you move the game, run install.sh again.

Update: extract the new zip and run its install.sh. It keeps the settings you changed in d4r.ini.
From d4r's full release: run that release's uninstall.sh first, then put the OptiScaler nightly in
the game, then install the plugin.

Settings: the d4r tab in OptiScaler's menu, or all of them in OptiScaler/plugins/d4r/d4r.ini. What
you save in the menu wins over d4r.ini.

If something does not work: sh OptiScaler/plugins/d4r/d4r-check.sh
It lists what is missing or set wrong and changes nothing. If the plugin folder is not inside the
game folder, give it the game's folder. The logs are in OptiScaler/plugins/d4r:
- d4r_boot.log, written at every start: how the game was shown an NVIDIA GPU, and the frame
  generation layer. If it is missing after a start, OptiScaler did not load d4r.
- d4r_nvngx.log: DLSS itself.

Uninstall: close the game and run bash OptiScaler/plugins/d4r/uninstall.sh (add --dry-run to only
see what it would do). The uninstall.sh in the extracted zip works too and asks for the game. It
removes d4r's files, puts back a d3d12.dll that d4r replaced and sets the keys above back to what
they were, where they still have d4r's value. OptiScaler, its other settings and your other plugins
stay, and so do the OptiScaler.ini backups. It asks whether to also delete the downloads and models
that other games with d4r share.

OptiScaler 0.9.4, which has no plugin interface:
1. Put d4r.asi, the d4r folder and install.sh together in a plugin folder inside the game folder, for
   example <game>/plugins/, and run bash install.sh there. It points [Libraries] NvngxPath at
   d4r.asi and sets [Plugins] Path to that folder.
2. Steam launch options (tested with GE-Proton11-3):
     PROTON_FORCE_NVAPI=1 DXVK_NVAPI_GPU_ARCH=AD100 %command%
3. bash d4r/d4r-python.sh d4r/d4r-features.py --help shows how to set up its frame generation and
   latency options.
OptiScaler's nvngx.dll mode loads no plugins.

An OptiScaler.ini that is not above the plugin folder, such as GE-Proton's own
windows/system32/umu/OptiScaler.ini: put d4r.asi, the d4r folder and install.sh in a folder that can
stay there and run D4R_OPTISCALER_INI=/path/OptiScaler.ini bash install.sh. It then puts d3d12.dll and
d3d12core.dll beside that OptiScaler.ini: copy both from the d4r folder to the game's .exe yourself.
PROTON_OPTISCALER_CONFIG values are applied again at every start: keep them in line with the keys.


Licenses
--------
d4r is GPL-3.0-only and not affiliated with NVIDIA, AMD or the OptiScaler project. Third-party
notices and sources are in d4r/licenses/ and d4r/source/SOURCES.txt. NVIDIA's files are downloaded
from NVIDIA under its own terms, and the models built from them are for your own use only:
  https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt
  https://www.nvidia.com/en-us/drivers/nvidia-license/
https://github.com/countervolts/d4r
