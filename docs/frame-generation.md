# Frame generation and latency reduction (Linux/Proton)

d4r's full proxy package includes OptiScaler **10.0.0-pre1**, pinned to
[nightly-20261225](https://github.com/optiscaler/OptiScaler-nightly/releases/tag/nightly-20261225).
This is a prerelease. Its complete `OptiScaler/` dependency folder ships with the
package, including XeFG, XeLL, AMD FSR frame generation and Nukem's
`dlssg_to_fsr3_amd_is_better.dll`. Upstream license files are preserved in
`d4r/licenses/OptiScaler/`. The archive digest and source revision are pinned in
`packaging/optiscaler-release.json`; packaged provenance is in
`d4r/source/optiscaler.json`.

FG is disabled by default. Open OptiScaler's Insert menu, select the FG input
provided by the game and choose **XeFG** or **FSR FG** as output. Enable the matching
FG setting in-game. For games without native FG, use **Upscaler / OptiFG** input;
HUD handling may be less reliable. Restart when requested by OptiScaler.

Alternatively, close the game and run this from its executable folder:

```sh
bash d4r/d4r-python.sh d4r/d4r-features.py . --fg xefg --input dlssg
```

Use `--input fsrfg` for native FSR 3.1 FG, `fsrfg30` for FSR 3.0, or `upscaler`
for OptiFG. To select FSR FG output, replace `--fg xefg` with `--fg fsrfg`.
The helper checks dependencies before changing anything, preserves SR/RR choices,
and creates an exact INI backup. It also supports older 0.9 ASI installations. For d4r as a plugin of
a v10 nightly, see [the ASI plugin](#the-asi-plugin) instead.

XeFG needs borderless mode and SDR/HDR10 rather than scRGB/FP16 HDR. Treat D3D12
under Proton as requiring per-game testing. d4r's native Vulkan route has not been
validated with FG. NVIDIA's own DLSS FG runs through d4r's DLSS-G backend (see below). The bundled
Nukem DLL is an alternate DLSSG replacement; v10's DLSSG-output routes additionally
require matching Streamline files, which d4r does not bundle. The direct XeFG/FSR FG
routes above are the starting point for testing.

## NVIDIA DLSS Frame Generation (RDNA3/RDNA4)

`d4r/fg/dlssg` runs the game's own `nvngx_dlssg.dll` (2x/3x/4x) next to d4r's DLSS SR/RR, ported from
[dlssg-amd](https://github.com/itchyfeetleech/dlssg-amd). `install.sh` sets it up when the game ships `nvngx_dlssg.dll`
(again after a game update replaces it); by hand, with the game closed, from its executable folder:

```sh
bash d4r/d4r-python.sh d4r/d4r-features.py . --fg dlssg       # --exact, --lite, --dll PATH; --fg off undoes it
```

It translates the DLL's CUDA kernels for this GPU (RDNA4: `~/.cache/nvxrt`, with hand-written network kernels;
RDNA3: `~/.cache/nvxrt-gfx11`, with the same hand-written kernels in RDNA3's layout), routes OptiScaler's NGX path through the DLSS-G host, sets
`HwSchMode=2` in the Proton prefix and `[FrameGeneration] Backend = dlssg` in `d4r.ini`. `d4r_boot.dll` enables the
Vulkan layer at launch: no launch options. Enable DLSS Frame Generation in the game. `d4r.ini [FrameGeneration]
Model = lite` switches to NVIDIA's FG Lite (DLSS-G 310.9.16 or newer; RX 7700 XT 4x: 3.8 instead of 11.6 ms per real
frame), `Model = full` back; no setup run needed. DLSS-G 310.9.16 is the tested
version; 3.x DLLs (encrypted PTX) are refused, as are newer 310.x builds the translator cannot handle yet, without
changing anything (`--dll` can point at a 310.9.16 copy). Cost at 2560x1440: RDNA4 2.2 ms per real frame for 2x
(upstream, RX 9070); RDNA3 5.4 ms for 2x and 11.7 ms for 4x (RX 7700 XT, harness; Ghost of Tsushima 4x: 10.1 ms). Details: [fg/dlssg/README.md](../fg/dlssg/README.md).

### Frame pacing by AMD's driver (Windows, RDNA4)

In a game with its own DLSS Frame Generation, Streamline sends the generated and the real frames at even times, but each one
appears when the GPU gets to it. AMD's driver can hold a frame back until its time has come instead; OptiScaler offers that
as its FG output **Flip Meter**. d4r's Windows installer sets it up, in the full release and in the plugin:

```bat
install.cmd -FramePacing driver
install.cmd -FramePacing normal
```

The second one goes back, and without the option an install keeps what it has. DLSS-G still makes the frames, and the
game's own Frame Generation setting is still the switch.

| RX 9070 XT, test program, 2560x1440, 60 real / 120 shown fps | normal | driver |
|---|---:|---:|
| time between two shown frames, average distance from even (8.3 ms) | 1.0 to 4.3 ms | 0.03 to 0.08 ms |
| the same while a program on a second screen keeps drawing | 1.4 to 3.9 ms | 0.2 to 0.9 ms |
| from the start of the game's frame to the screen | 46 to 51 ms | 32 to 35 ms |

It has run in two games on that card. In Cyberpunk 2077's benchmark (path tracing, 47 real / 94 shown fps) the shown frames
were 13 to 15 % off even with the normal pacing and 2 % with the driver's, at the same frame rate, and a real frame took 53
instead of 61 ms to the screen. Phantom Blade Zero, held at 180 shown fps, was 8 % off, against 13 % without frame generation.
Please report how other games run. What it needs:

- An RDNA4 card and a game with its own DLSS Frame Generation. Otherwise the installer keeps the normal pacing and says so.
- Full screen or borderless full screen, V-Sync off, and nothing over the game: in a window, or with an overlay or another
  window on top, AMD's driver does not time the frames, and only the game's own ones are shown. OptiScaler's menu (Insert)
  says so under **Flip Meter Settings**.
- 2x. A game that asks for 3x or 4x gets 2x. For more, AMD's driver wants a value in the registry
  (`[FlipMeter] InterpolationCount` in OptiScaler.ini says which); d4r does not set it, and it is untested.

Besides the route, the installer picks Anti-Lag 2 for the game's Reflex (`[fakenvapi] LowLatencyOutput=3`). With LatencyFlex,
which the normal pacing uses, the driver's took 64 ms to the screen. A change you make to these keys in OptiScaler's menu
stays, as everywhere.

### The game's HUD (Windows)

A HUD that stands still over a moving scene is hard for DLSS-G: parts of it are dragged along, and the scene next to it smears.
Its full model can keep the two apart when it is told how much of the scene the HUD covers. Few games say so, but many hand
over their picture without the HUD, and d4r works the rest out from that: behind a HUD that stays as it is, the finished
picture changes only by what the HUD lets through.

| RX 9070 XT, 1440p, generated frames against the real ones they stand for | before | now |
|---|---:|---:|
| Phantom Blade Zero, 12 recorded fights and runs: the HUD | 30.3 dB | 32.4 dB |
| the 20 pixels around it | 26.5 dB | 27.7 dB |
| patches of the HUD that are visibly too bright or too dark | 5.9 % | 2.2 % |
| Cyberpunk 2077 with a made-up HUD: letters | 38.8 dB | 55.5 dB |
| a see-through map | 42.6 dB | 50.9 dB |

It is on by default and takes 0.02 ms per real frame (1.49 instead of 1.47 ms). What moves with the scene (names, marks over
enemies) gains nothing, and a menu over the whole screen looks as it did. It needs the full model with `Exact = false`, and a
game that hands over its picture without the HUD, in SDR or HDR10. `dlssg_host.log` says when it starts, usually a few frames
after the HUD appears. `KeepHud = false` under `[FrameGeneration]` in `d4r.ini` turns it off.

## Latency and GPU identity

v10 integrates Fakenvapi and hooks latency interfaces on the system NVAPI. Keep
`[fakenvapi] UseFakenvapi=false`: Proton must supply GPU identity, architecture and
topology for NGX. A separate `fakenvapi.dll` and d4r NVAPI router are unnecessary
with v10. OptiScaler selects its latency output automatically when it receives
supported latency markers. Enable Reflex in-game and check the active output in
OptiScaler. Host/vkd3d support is still needed for Anti-Lag 2. XeFG owns its XeLL
context. These settings do not change d4r's `[Latency] FrameAge`.

To explicitly restore automatic latency selection with FG disabled:

```sh
bash d4r/d4r-python.sh d4r/d4r-features.py . --fg off --latency auto
```

To disable FG and request Reflex output through Proton:

```sh
bash d4r/d4r-python.sh d4r/d4r-features.py . --fg off --latency proton
```

In v10, `--latency proton` selects `LowLatencyOutput=6` (Reflex); OptiScaler may
fall back if that output is unavailable. It does not remove OptiScaler's hooks.
For exact rollback, restore the printed `OptiScaler.ini.d4r-features-backup-*` file
while the game is closed.

## The ASI plugin

The `-asi` package adds d4r to your own OptiScaler nightly and keeps its version, dependencies and
FG choices. On RDNA3 and RDNA4 its `install.sh` sets up NVIDIA's DLSS Frame Generation (`--no-fg`
skips it): it translates the kernels, copies `nvngx_dlssg.dll` beside the DLSS-G host in
`d4r/fg/dlssg`, adds the Streamline DLLs that are missing in `OptiScaler/streamline`, and sets
`Backend = dlssg` in `d4r.ini`. `d4r.asi` registers the host with OptiScaler as the `d4r` DLSS-G
provider, so `NvngxPath` stays as it is. If no frame generation was picked in OptiScaler.ini, it sets
`FGNvngxReplacement=D4R`, `FGInput=Upscaler`, `FGOutput=DLSSG`, `Enabled=true` and `SpoofHAGS=true`.
With the output DLSSG OptiScaler switches a game's own DLSS-G off, so FG is turned on in
OptiScaler's menu in every game. `D4R_OWN_DLSSG=1 bash install.sh` instead leaves a game that ships
Streamline's `sl.dlss_g.dll` its own Frame Generation setting (`FGInput=nvngxfg`, `FGOutput=nofg`,
`Enabled=false`). That is not the default on Linux: Subliminal once stayed on a black screen with
it. A later run moves the values d4r set to the route the game needs and leaves the ones you
changed. If a frame generation was picked, it stays: to switch, pick the FG output **DLSSG** (for a
game with its own DLSS-G the FG input **DLSSG via Nvngx**) and **D4R** as the FG Nvngx replacement
in OptiScaler's menu, save the INI and restart the game. Do not run `d4r-features.py --fg` by hand
there: without the installer's options it sets up the proxy release's route.

Use **Save INI** normally. Later setup runs and updates leave saved upscaler, FG, spoofing and
overlay choices untouched. Keep OptiScaler's complete dependency folder.

### OptiScaler 0.9

For OptiScaler 0.9, pass `--runtime /path/to/plugins/d4r` and place matching
`fakenvapi.dll`, `libxell.dll`, `libxess_fg.dll` and (for FSR FG)
`amd_fidelityfx_framegeneration_dx12.dll` in that runtime folder with their licenses.
The legacy helper uses d4r's latency-only NVAPI router and directory overrides to
work around 0.9's XeLL/XeFG path parsing. Keep `Hooks.UseNtdllHooks=false` with it.

## Testing

Enable OptiScaler file logging. First verify that DLSS/RR still loads d4r's shim,
then select FG and confirm that its provider/context initializes. Use the FG debug
view to inspect interpolated frames, HUD handling and frame pacing. Check the
reported latency method. An FPS overlay alone does not prove interpolation or
reduced latency. Package tests establish staging and configuration only; game
image quality, timing and compatibility require actual game sessions.

Upstream references:

- [OptiScaler v10 changes](https://github.com/optiscaler/OptiScaler/releases/tag/nightly)
- [OptiScaler FG setup](https://github.com/optiscaler/OptiScaler/wiki/Frame-Generation-Options)
- [Pinned source configuration](https://github.com/optiscaler/OptiScaler/blob/586c83c89991d3a5fd9d5d35ebe88cf48052aceb/OptiScaler.ini)
