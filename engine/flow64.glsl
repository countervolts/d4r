// A Swin network without a barrier between its layers (RDNA4 on RADV): a window sets a flag once its outputs are written, and
// a window of the next layer waits for the flags of the windows that wrote the tokens it reads, at most 3 x 3. Ray
// Reconstruction preset F's stages (rr/rr2_x.comp, rr2_w.comp, rr2_m.comp: the "chain" shaders of rr.txt) and presets M and L's
// fast layers (layer_m64.comp M_CHAIN); k_flow.glsl does the same for preset K.
// - Dispatches of one queue launch in order, so a waiting window's producers already run. The wait is bounded all the same:
//   a lost flag costs pixels, not the GPU.
// - Only the main input is waited for. The windows waited for have waited themselves, over the levels below, for the
//   encoder windows of the same tokens (the skip) and, in RR F, for the guides' (one low token wider: a decoder's two
//   kernels shift their windows by half a window against each other, which covers it).
// - Nothing may overwrite tokens another layer still reads: RR F's arena has a layout of its own for the chain
//   (runtime_rr2.inc chainRegions), M's six bottleneck blocks a buffer each.
// - Mesa has no cache invalidation in a shader's barrier: the token buffers are `coherent`, and nowhere `readonly`.
// - The flags are read and written with atomics that acquire and release. A plain store after memoryBarrierBuffer() is not
//   enough where a workgroup is one wave: barrier() is nothing there, and RADV waits for the outputs' stores only before an
//   atomic or a real workgroup barrier (aco_insert_waitcnt.cpp finish_barriers), so the flag could overtake them.
// The includer defines FLOW_WORD(i), the eight words below; FLOW_W and FLOW_H, this layer's tokens; FLOW_FLAG(i), flag i's
// word in a `coherent` buffer; and needs GL_KHR_memory_scope_semantics.
#define FLOW_IN FLOW_WORD(0)          // the first flag of the layer waited for, 0: none
#define FLOW_OUT FLOW_WORD(1)         // the first flag of this layer, 0: none
#define FLOW_GX FLOW_WORD(2)          // the window columns and rows of the layer waited for
#define FLOW_GY FLOW_WORD(3)
#define FLOW_SHIFT FLOW_WORD(4)       // its window shift, x | y << 16
#define FLOW_MODE FLOW_WORD(5)        // its tokens: 0 this layer's, 1 twice as fine (a merge), 2 half (an expansion)
#define FLOW_COLS FLOW_WORD(6)        // this layer's window columns
#define FLOW_EPOCH FLOW_WORD(7)       // the frame, never 0
// the windows of the layer waited for along one axis that hold the tokens c0 ... c0 + 7, read through mirror()
ivec2 flowRange(int c0, int shift, int size)
{
    int a = c0, b = c0 + 7;
    if (FLOW_MODE == 2u) { a = c0 >> 1; b = (c0 + 7) >> 1; size >>= 1; }
    int lo = max(a, 0), hi = min(b, size - 1);
    if (a < 0) hi = max(hi, min(-a, size - 1));
    if (b > size - 1) lo = min(lo, max(2 * size - 2 - b, 0));
    if (FLOW_MODE == 1u) { lo = 2 * lo; hi = 2 * hi + 1; }
    return (ivec2(lo, hi) + shift) >> 3;
}
void flowWait(int x0, int y0)
{
    if (FLOW_IN != 0u) {
        const int lane = int(gl_LocalInvocationIndex);
        if (lane < 9) {
            const ivec2 rx = flowRange(x0, int(FLOW_SHIFT & 0xffffu), FLOW_W), ry = flowRange(y0, int(FLOW_SHIFT >> 16u), FLOW_H);
            const ivec2 n = ivec2(rx.x + lane % 3, ry.x + lane / 3);
            if (n.x <= rx.y && n.y <= ry.y && n.x < int(FLOW_GX) && n.y < int(FLOW_GY)) {
                const uint at = FLOW_IN + uint(n.y) * FLOW_GX + uint(n.x), epoch = FLOW_EPOCH;
                for (int spin = 0; spin < (1 << 18) && atomicLoad(FLOW_FLAG(at), gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsAcquire) != epoch; ++spin) {}
            }
        }
        barrier();
        memoryBarrierBuffer();
    }
}
void flowSignal()
{
    if (FLOW_OUT != 0u) {
        memoryBarrierBuffer(); barrier();
        if (gl_LocalInvocationIndex == 0u)
            atomicStore(FLOW_FLAG(FLOW_OUT + gl_WorkGroupID.y * FLOW_COLS + gl_WorkGroupID.x), FLOW_EPOCH, gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsRelease);
    }
}
