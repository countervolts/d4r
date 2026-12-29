# OptiScaler patches and the plugin

The full release ships its own OptiScaler build. The plugin (`d4r.asi`) runs in a stock nightly. This is what each patch in
`patches/optiscaler-windows` still does that the plugin does not, and so what is left before the full release can go.

The Linux release carries only 0008; the Windows release carries all ten. On 2026-12-28 the first nine applied cleanly to
OptiScaler `43c528c`, and none of them was upstream. 0010 applied to `17fca3b` on 2026-12-29.

| Patch | With the plugin | Left to do |
|---|---|---|
| 0001 DLSS through a replacement nvngx on any GPU | Not needed: d4r registers as an upscaler of its own | - |
| 0002 NGX module's Vulkan device extensions | **Missing** (Vulkan games on Windows) | Fix in d4r |
| 0003 Real DLSS-G on any GPU | Not needed for the menu: d4r registers as a frame generation provider. The Streamline architecture part is untested | Test a Streamline game on Windows |
| 0004 DLSS-G camera matrix with infinite depth | Done in d4r: the frame generation host builds the matrices (`fg/dlssg/host/camera_fix.h`). DLSS-G 310.9.16 gave the same frames without them, see below | Try a game with FSR frame generation and infinite depth |
| 0005 Frame generation aspect ratio from an empty rect | Done in d4r: the host takes the back buffer's ratio. No effect on the frames either | Try Ghost of Tsushima |
| 0006 Display adapter spoofing in SetupAPI | **Missing**: a driver warning at start in Nixxes ports | Fix in d4r |
| 0007 Registry spoofing skips d4r | **Missing**: K may take a slower RDNA3 route with Registry spoofing on | Read the driver version in d4r in a way the hook does not reach |
| 0008 Denoiser and speed switch in the menu | Covered by the d4r tab. OptiScaler still hides FP8 from AMD's FSR RR denoiser | Test FSR RR with the plugin |
| 0009 Presets and version for custom DLSS providers | OptiScaler's own preset override does not reach d4r; the d4r tab picks the model instead | - |
| 0010 The game's camera motion in the flip meter output | The host rebuilds it from the camera's place and axes, where those pass a check, see below | Offer it to OptiScaler |

"Covered" and "not needed" come from reading the code, except Super Resolution, Ray Reconstruction F and frame generation on
Linux, which were run in Subliminal.

0004 and 0005 were measured on 2026-12-28 on Linux (RX 7700 XT) by replaying eight captured 1440p frames at 4x, Lite and full:
zeros or arbitrary numbers in CameraViewToClip and ClipToCameraView, an infinite far plane and a NaN aspect ratio all gave
byte-identical frames, also with a turning camera in ClipToPrevClip, which did change them. So the ghosting 0004 describes is
not explained by these matrices in that version. Other DLSS-G versions, and what Streamline does with such values before
DLSS-G sees them, were not tested.

ClipToPrevClip is the matrix that matters, and OptiScaler's own frame generation outputs never fill it: an identity from the
flip meter, zeros from the DLSSG output. For the flip meter the full release's 0010 hands over the game's own, and without it
the host builds one from the camera's place and axes (`fg/dlssg/README.md`). Behind the DLSSG output it does not: there it
cannot tell which states the depth and motion textures are in, so it cannot check the camera's fields against them. The
Upscaler input has no camera to build from.
