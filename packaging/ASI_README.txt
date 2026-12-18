d4r ASI add-on for Linux / Proton
================================

Change settings in the Insert overlay and use Save INI normally. Install sets the
d4r route and fills in missing d4r defaults; it never changes a value you chose
(except the route itself, which follows the plugin if you move it and run install again).

Optional FG/latency: d4r/d4r-features.py configures OptiScaler with an exact INI
backup. With v10, keep its complete OptiScaler/ dependency folder and use the
integrated latency provider; no separate fakenvapi.dll/router is needed.
For 0.9, pass the game folder and --runtime /path/to/plugins/d4r. Copy the matching
OptiScaler release's fakenvapi.dll, libxell.dll, libxess_fg.dll and (for FSR FG)
amd_fidelityfx_framegeneration_dx12.dll into that d4r folder, retaining licenses.
Example: python3 plugins/d4r/d4r-features.py . --runtime plugins/d4r --fg xefg --input dlssg
Restart, enable native DLSS FG in-game and activate FG in OptiScaler. For a game
without native FG use --input upscaler. Latency-only: --fg off --latency auto,
then enable Reflex in-game. AL2 requires host/vkd3d support; XeLL/LFX are fallbacks.
Disable: --fg off --latency proton. Setup preserves these choices.

1. Put d4r.asi, the d4r folder and the installer (install.sh on Linux, install.cmd on
   Windows) together in OptiScaler's plugins folder, e.g. <game>/plugins/.
   Custom plugin folders work too: keep the three together.
2. Run the installer there once: bash install.sh (Linux) or install.cmd (Windows).
   It downloads and verifies NVIDIA's DLLs, builds the models, copies the bundled D3D12
   wrapper and private core beside the game EXE and points OptiScaler.ini at d4r.asi,
   with backups. It finds OptiScaler.ini by looking in the plugin folder and above it.
   For another INI (GE-Proton's windows/system32/umu/OptiScaler.ini):
   D4R_OPTISCALER_INI=/path/OptiScaler.ini bash install.sh
3. Launch the game. Nothing else runs at launch.

Requires OptiScaler 0.9.4 or v10 through a game-local proxy (dxgi.dll, winmm.dll, etc.)
or GE-Proton's built-in loader, with [Plugins] LoadAsiPlugins=true already enabled. A plugin cannot enable
its own loader before it has been loaded. OptiScaler's nvngx.dll mode does not
load ASIs. OptiScaler installed as d3d12.dll conflicts with the patched D3D12 pair;
use another supported proxy name first. GE-Proton's built-in OptiScaler also
works with its prefix-local plugins folder. The installer edits the OptiScaler.ini above the plugin folder (or D4R_OPTISCALER_INI). Explicit
PROTON_OPTISCALER_CONFIG values are applied again by Proton at launch; keep
those consistent with d4r's route if you use that environment option.

The runtime, kernels, NVIDIA files, logs and d4r.ini stay inside plugins/d4r/.
The patched d3d12.dll and d4r12core.dll are kept there as an installation payload;
the installer copies d3d12.dll and d4r12core.dll beside the main game EXE.
The game's original D3D12Core.dll remains untouched. d4r's forwarder uses the
private core name to avoid Agility SDK loader interception.
Setup uses OptiScaler's regular Windows library hooks and disables its Agility
SDK upgrade so the supplied D3D12 implementation stays selected.
Close the game before running the installer. Changed files get .d4r-backup.* copies.
Unrelated settings, your existing OptiScaler proxy and other plugins are preserved.
Running the installer again is safe. It never changes the Proton installation or system packages.

The installer requires Bash, Python 3, curl, sha256sum and 7zz, 7z or 7za; no sudo is needed.
The NVIDIA driver archive (~915 MiB on first use) is extracted without being
executed, and temporary downloads are removed afterward. For a nonvidia archive,
supply the NVIDIA DLLs inside this d4r folder before launching instead; full
archives already include them. Internet access and NVIDIA's license terms apply:
  https://github.com/NVIDIA/DLSS/blob/v310.7.0/LICENSE.txt
  https://www.nvidia.com/en-us/drivers/nvidia-license/

Use a Proton version (tested: GE-Proton11-3) with these Steam launch options:
  PROTON_FORCE_NVAPI=1 DXVK_NVAPI_GPU_ARCH=AD100 %command%
Keep PROTON_USE_OPTISCALER for Proton's built-in OptiScaler. Remove it only when
using a separate game-local OptiScaler install.
Select DLSS in OptiScaler; choose your model in plugins/d4r/d4r.ini.

If you move the game/plugin folder, run the installer again to refresh the paths.
The ASI is the NGX backend itself; NvngxPath selects it, so only one backend is
active. HookOriginalNvngxOnly=true keeps the internal NVIDIA core load separate.
CUDA/GPU initialization stays lazy until NGX Init. Installation and loader tests
do not prove successful rendering in a game; native Vulkan remains experimental.

Uninstall: close the game and run bash uninstall.sh, or uninstall.cmd on Windows (--dry-run / -DryRun
lists the changes first). It asks for a partial uninstall (this game only) or a full one (also the shared
cache of NVIDIA's DLLs, engine models and DLSS-G kernels that other games with d4r reuse).
It restores the game's own d3d12.dll from its .d4r-backup (or removes setup's D3D12 files if
none existed before), sets OptiScaler.ini's [Libraries] NvngxPath back to auto where it points
at this d4r.asi or d4r's DLSS-G host (keeping a backup), and removes only d4r.asi, this d4r folder
and the files the release and its installer added (listed with their SHA-256 in d4r/, removed only
while unchanged). Your
OptiScaler loader, its other settings and other plugins stay.

d4r is GPL-3.0-only. Third-party notices and provenance are in d4r/licenses/ and
d4r/source/SOURCES.txt. NVIDIA files and derived kernels have separate terms.
https://github.com/countervolts/d4r
