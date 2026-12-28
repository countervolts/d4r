# d3daco: preset K's HIP layers as D3D12 pipelines

`d3daco` runs preset K's native HIP layer kernels (`engine/k/hipnet.bin`, `hip/*.hsaco`) as D3D12 compute pipelines
recorded into the game's own command list, between the engine's front and back stages. There is no HIP runtime, no
second queue, no fence or flag hand-off and no command-list split (d3dhip needs all of them; a failed split is what
made d3dhip fall back to the DXIL network).

## How

AMD's D3D12 driver extension (`amdxc64.dll`, `IAmdExtD3DDevice5::CreateComputePipelineFromElf`) creates a compute
pipeline from a PAL ELF. `engine/d3d12/aco_net_d3d12.cpp` builds one per HIP kernel with `engine/d3d12/pal_elf.h`:

1. `vkhip::Module` (engine/vkhip) parses the code object: `.text`, the kernel descriptors, and the data image
   (`.rodata`/`.data`/`.bss`, which the kernels reach PC-relative; the `s_getpc` triples are rewritten to the address of a
   D3D12 buffer holding that image).
2. AMD's Vulkan driver compiles a tiny compute shader (`pal_template.comp`, SPIR-V in `pal_template.h`) into a real PAL
   pipeline ELF. `pal_elf.h` keeps that ELF and replaces its code (a prologue, then the module's `.text`), its compute
   stage metadata (the kernel descriptor's rsrc1/2/3 fields, LDS size, workgroup size, wave size) and its pipeline
   hashes. Written from the public formats: ELF64, MessagePack, and the AMDPAL metadata of LLVM's AMDGPUUsage.
3. User SGPR 0 stays PAL's GlobalTable; SGPRs 1 and 2 are user-data entries 4 and 5 (the root UAV's address), the same
   three-SGPR shape AMD's compiler gives the template. The prologue copies them to s[0:1], where a HIP kernel expects
   its kernarg pointer, and moves the workgroup-id SGPRs down to where the kernel expects them. The pipeline hashes,
   the checksum and the driver cache hash get values of their own per kernel and configuration.
4. Root signature: one root UAV. Each dispatch's root descriptor is its 176-byte parameter block (`hip_net.cpp`'s
   `LayerParamsK`), in a device buffer written once. The kernels reach weights, activations, tokens and head by GPU
   address.

Preset K has 11 layers: 14 dispatches (the bottleneck layer's post phases) and 8 window phases, one per evaluation. The
weight images (each layer's `prep` kernel) are built at creation on a queue of its own.

## Use

Off by default until the PAL builder is checked on hardware (see below). When on, it runs preset K on RDNA3 when the
model folder has `hipnet.bin`, and falls through to d3dhip, then the DXIL network, when anything is missing (`d4r_nvngx.log`: `engine backend (D3D12, d3daco): ...`).

- `D4R_D3DACO_K=0` (default) never, `1` on any RDNA3 GPU even with `PreferAccuracy`, `2` on in the fast set only.
- gfx11 only (the code objects' machine is checked against the GPU); kernels must not spill (no scratch).
- Needs AMD's Vulkan driver at creation (the container) and `amdxc64.dll`'s extension.

## Checks

The PAL builder (`pal_elf.h`) replaced the first version's splicer on 2026-12-15. On 2026-12-28 it ran on an RX 7700 XT
(gfx1101, driver 32.0.32031.5009): the upscaler's output is byte-identical to d3dhip's over 128 frames at 1706x960 and
1280x720 -> 2560x1440, HDR and LDR; times are in docs/hillclimb/journal.md. 4K, DLAA, odd sizes and games are not checked yet.

### First version (RX 7800 XT, gfx1101, 26.11)

The full network on the shipped gfx1101 code objects, HIP launch against D3D12 pipelines, identical inputs: 0 bytes
differ at 1080p, 1440p and 2160p, on window phases 0, 1, 3, 5, 6. GPU time of the 14 dispatches, serialized by UAV barriers
(timestamps): 1080p 738 -> 718 us, 1440p 1199 -> 1131 us, 2160p 2319 -> 2293 us (HIP / D3D12). The DXIL network is about 1.47 ms
at 1440p in Cyberpunk (docs/windows-k-d3dhip.md).
