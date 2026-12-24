// The reconstruction and the downsample of RDNA4's fast set in turns, a few rows of blocks each, without a barrier
// (runtime_m.inc `turns`). The packed picture between them is 33 MB at 2560x1440: as two stages the downsample reads it back
// from past the L2 cache, in turns its rows are still there. Each row of reconstruction blocks has a counter of the blocks
// written, past the packed picture and zeroed every frame; a downsample block waits for the one or two rows its taps reach.
// Dispatches of one queue launch in order, so what a block waits for already runs; the wait is bounded all the same, as
// flow64.glsl's (which also says why these are atomics, and the buffer `coherent`).
// (Device scope, not flow64.glsl's queue family: that one declares SPIR-V's Vulkan memory model, and the including shaders,
// without cooperative matrices, are compiled for GLSL's: glslang then makes a module spirv-val refuses.)
#extension GL_KHR_memory_scope_semantics : require
void rowSignal(int row)
{
    memoryBarrierBuffer(); barrier();
    if (gl_LocalInvocationIndex == 0u)
        atomicAdd(ROWS_BUFFER[ROWS_FIRST + uint(row)], 1u, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsRelease);
}
void rowWait(int first, int last, int blocks)
{
    if (gl_LocalInvocationIndex < 2u)
    {
        const uint at = ROWS_FIRST + uint(gl_LocalInvocationIndex == 0u ? first : last);
        for (int spin = 0; spin < (1 << 18) && atomicLoad(ROWS_BUFFER[at], gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquire) < uint(blocks); ++spin) {}
    }
    barrier(); memoryBarrierBuffer();
}
