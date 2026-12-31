Modified in this fork for CUDA Ray Reconstruction support and validation (2026).

d4r @VERSION@ (native Windows): NVIDIA DLSS on AMD Radeon GPUs in DirectX 12 games on Windows
===========================================================================================

d4r runs NVIDIA's DLSS Super Resolution (models K, M and L) and Ray Reconstruction (presets D, E and F) on
AMD Radeon GPUs in DirectX 12 games on Windows. OptiScaler (included) catches the game's DLSS calls and hands
them to d4r. d4r runs the networks on its own D3D12 engine, recorded into the game's own frame, from models
install.cmd builds on your machine. Anything the engine does not cover runs NVIDIA's DLSS itself through
ZLUDA (CUDA on AMD), where d4r's native kernels replace the heaviest DLSS kernels.

This is a nightly build. It has been tested on a Radeon RX 9070 XT (RDNA4, gfx1201) with AMD's Windows
driver, mainly in Cyberpunk 2077 with Ray Reconstruction (preset F). Other GPUs and games are untested.
Expect problems.


What you need
-------------
- An AMD Radeon GPU. RDNA4 (RX 9000 series) is the tested one. The engine needs the WMMA matrix
  instructions of RDNA3 and RDNA4. RDNA3 (RX 7000 series) is untested on Windows: what the engine cannot
  run there goes through ZLUDA. RDNA2 (RX 6000 series) has no WMMA: there DLSS runs through ZLUDA only,
  with native kernels for DLSS 4 (K); untested on Windows. This zip has native kernels for gfx1030-gfx1036, gfx1100-gfx1103 and
  gfx1200-gfx1201.
- Windows 10 or 11 with AMD's current Adrenalin driver. It includes the HIP runtime ZLUDA runs on; ROCm
  and the HIP SDK are not needed.
- Internet access for install.cmd, which downloads NVIDIA's DLLs under NVIDIA's terms (about 1 GiB once,
  mostly the NVIDIA driver package NGX is extracted from). Nothing else needs installing: the zip has the
  model builder's tools and its own Python 3.14 with numpy (d4r\python), which install.cmd unpacks into
  %LOCALAPPDATA%\d4r. A Python on your PC is neither needed nor used.


Install
-------
1. Extract everything in this zip into the folder that holds the game's main .exe (Cyberpunk 2077:
   bin\x64; Unreal Engine games: <game>\<Project>\Binaries\Win64, next to <Project>-Win64-Shipping.exe).
   You get dxgi.dll, OptiScaler.ini, the OptiScaler folder, install.cmd, install.ps1, this file and a
   d4r folder. If the folder already has a dxgi.dll or OptiScaler.ini (another OptiScaler install), move
   those out of the way first.
2. Double-click install.cmd. It downloads DLSS and DLSS Ray Reconstruction 310.9.16 and the NGX core
   from official NVIDIA sources, checks their SHA-256, and installs d4r\nvngx_dlss.dll,
   d4r\nvngx_dlssd.dll and d4r\ngx\_nvngx.dll. The driver package is extracted, never executed. It then
   builds the engine's models in d4r\engine from those DLLs:
   - Ray Reconstruction D, E and F straight from nvngx_dlssd.dll;
   - Super Resolution K, M and L (with their LDR variants) by rendering one test frame per model through
     d4r.
   This takes a few minutes and is mostly work for the processor: the models are built side by side, at
   low priority, as many as the free memory allows (about 2 GB each). Closing other programs first makes
   it faster on a PC with 16 GB or less. To set the number yourself: set D4R_MODEL_JOBS=2 before
   install.cmd in a command prompt.
   The DLLs and models are kept in %LOCALAPPDATA%\d4r, so installing d4r in the next game takes seconds.
   Failed builds keep their logs in %LOCALAPPDATA%\d4r\model-builds. Options: install.cmd -Yes accepts
   every question, -NoEngine only installs the DLLs, -EngineOnly only builds the models, -RebuildEngine
   builds them again, -NoFrameGeneration leaves frame generation as it is, -FramePacing is explained below.
3. Optional: double-click d4r\d4r-check.cmd to check the install.
4. Start the game and choose DLSS (and DLSS Ray Reconstruction) in its graphics settings.

The first time DLSS runs through ZLUDA, the game can freeze for a minute or more while DLSS's kernels are
compiled. They are cached in %LOCALAPPDATA%\zluda, so later starts are quick.


Settings
--------
d4r\d4r.ini holds d4r's settings for this game (each game has its own copy):
- [DLSS] Model: K (DLSS 4, default), M (DLSS 4.5) or L (DLSS 4.5 for Ultra Performance, especially 4K).
  Choosing the model does not change the render resolution.
- [RayReconstruction] Model: auto (default) follows the game; D, E or F picks a preset.
- [Engine] Enabled: auto (default) runs DLSS on d4r's D3D12 engine whenever its models are in d4r\engine;
  false always uses the ZLUDA path. Games and settings the engine does not cover keep using the ZLUDA path,
  and d4r\d4r_nvngx.log says which one ran and why.
- [Kernels] (the ZLUDA path only): PreferAccuracy = true selects separately built accuracy kernels, which
  favour fidelity over speed; NativeFp8 (RDNA4, on by default) selects native FP8 WMMA and the gfx12xx-fp8
  kernel folder; NativeKernels = off runs every DLSS kernel as ZLUDA translates it.
- Switching in game, from OptiScaler's menu (Insert): DLSS Settings > tick Render Presets Override, pick
  the preset and press Apply Changes ([OptiScaler] FollowPresets = false ignores it). OptiScaler.ini holds
  OptiScaler's own settings; [Libraries] NvngxPath=d4r\nvngx.dll selects d4r's shim and must stay.


DLSS Frame Generation
---------------------
On RDNA3 and RDNA4 install.cmd also sets up NVIDIA's DLSS Frame Generation (DLSS-G 310.9.16 from NVIDIA's
Streamline SDK, about 263 MiB more to download, once; it asks first). A game with its own DLSS Frame Generation
has it in its settings. In other games turn it on in OptiScaler's menu (Insert). d4r\d4r.ini [FrameGeneration]
picks the full model or the quicker FG Lite.

New, for RDNA4 and games with their own DLSS Frame Generation: "install.cmd -FramePacing driver" in a command
prompt lets AMD's driver time the generated frames. In Cyberpunk 2077's benchmark they came at far more even
times (2 % off instead of 13 to 15) and 8 ms sooner. Phantom Blade Zero has been played with it as well;
please report how other games run. It makes one generated frame per real one (2x) and needs full screen or
borderless full screen, V-Sync off and no overlay over the game: elsewhere only the game's own frames are
shown. "install.cmd -FramePacing normal" goes back; without the option an install keeps what it has.


Performance
-----------
GPU time of one frame on d4r's D3D12 engine, Radeon RX 9070 XT at its default clocks, AMD's Windows driver,
render size half the output (Performance mode):

  Output                 K        M        L      RR F
  1920x1080           0.59 ms  0.75 ms  1.11 ms  1.28 ms
  2560x1440           0.92 ms  1.30 ms  1.90 ms  2.18 ms
  3840x2160           1.92 ms  2.85 ms  4.12 ms  5.07 ms

On RDNA4, K and M compute what NVIDIA's own kernels do, to the last bit. [DLSS] Speed = fast in d4r.ini saves 15 to
20 % of their time by leaving out some of the roundings, a difference that cannot be seen. [DLSS] RoundHistory = true takes
no time and leaves NVIDIA's picture for one closer to what the game draws: M and L no longer get darker while the
camera stands still, and K draws thin lines smooth instead of dotted.

Every DLSS frame is shown in the frame it belongs to, so there is no added latency.


If something goes wrong
-----------------------
- d4r's log is d4r\d4r_nvngx.log, rewritten at every launch. "native D3D12 initialized" lists the models
  the engine loaded, and "engine frame 1 recorded on D3D12" means a feature runs on it. Lines starting
  with "d4r:" name missing files or settings.
- DLSS missing in the game's menu, or no d4r_nvngx.log: check that the files are next to the game's main
  .exe and run d4r\d4r-check.cmd. For OptiScaler's own log, set LogToFile=true in OptiScaler.ini's [Log]
  section: its "NVNGXProxy::InitNVNGX Loaded from" line should name d4r\nvngx.dll.
- install.cmd failed: it names the step and the log. Run it again after fixing the cause; finished
  downloads and models are reused.
- A wrong image: try another [DLSS] Model, or [Engine] Enabled = false, and report the problem with the log.
- Do not use d4r in games with anti-cheat. OptiScaler's DLL injection can get an account banned.
- XeFG, FSR FG and Nukem's DLL are included in OptiScaler\, with upstream licenses. They are off by
  default; select one in OptiScaler's menu (Insert). They are untested with d4r on Windows.
- Not supported: DirectX 11 or Vulkan games.


Uninstall
---------
Close the game and double-click uninstall.cmd in the game folder. It asks which uninstall you want:
- Partial: d4r in this game only. %LOCALAPPDATA%\d4r (NVIDIA's DLLs, the engine models, the model
  builder's Python and the DLSS-G kernels) stays, so other games with d4r keep working and installing
  again needs no downloads.
- Full: the same, plus %LOCALAPPDATA%\d4r. Other games with d4r then need install.cmd again.
It lists everything before it removes anything and asks first (uninstall.cmd -DryRun only lists it;
-Partial or -Full answer the question). d4r\package-files.sha256 lists every file of the release with its
SHA-256, and install.cmd adds the files it puts beside the game to d4r\installed-files.sha256: those are
removed only while they still match; any that changed are listed and kept. dxgi.dll, OptiScaler.ini and the
OptiScaler folder go with d4r's OptiScaler. %LOCALAPPDATA%\zluda (ZLUDA's compiled kernels) is ZLUDA's own
cache and can be deleted by hand.


Licenses
--------
d4r is GNU General Public License, version 3 only (GPL-3.0-only). The release also contains ZLUDA (Apache
2.0 or MIT, patched), OptiScaler 10.0.0-pre1 (GPL 3.0, unmodified; pinned nightly-20261225 prerelease),
Khronos' glslangValidator, Microsoft's DirectX Shader Compiler and Visual C++ runtime (for the model
builder). d4r\source\SOURCES.txt says where each file comes from, and d4r\licenses has the license texts.
d4r is not affiliated with NVIDIA, AMD or the OptiScaler project, and is provided "as is", without
warranty of any kind (GPL-3.0, sections 15 and 16).

NVIDIA DLLs are downloaded by install.cmd from NVIDIA/DLSS SDK 310.9.16 and driver 621.47. The
engine models install.cmd builds from them in d4r\engine are NVIDIA's data, for your own use: they must
not be shared. The included kernels compiled from NVIDIA PTX remain NVIDIA's property and are not covered
by d4r's license. See d4r\source\SOURCES.txt for their provenance.
