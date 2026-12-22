// Preset K's network without a barrier between its layers (layer_k64.comp, RDNA4 on RADV): a window sets a flag once its
// outputs are written, and a window of the next layer waits for the flags of the windows that wrote the tokens it reads,
// at most 3 x 3. The same protocol as vkhip's layers (kernels/k/pwin_layer.h PWIN_DATAFLOW), and the same results as with
// the barriers. The windows waited for must be among those that run (k_frame.cpp kLayerGroups; tests/test_wave64_layers.py).
// - Dispatches of one queue launch in order, so a waiting window's producers already run. The wait is bounded all the same:
//   a lost flag costs pixels, not the GPU.
// - The skip input needs no wait of its own: the windows a decoder waits for have waited, over the levels below, for the
//   encoder windows of the same tokens.
// - Every layer writes a buffer of its own (runtime.cpp), so nothing overwrites tokens another layer still reads.
// - Mesa has no cache invalidation in a shader's barrier: what crosses workgroups must be `coherent`, and an input
//   declared `readonly` could be loaded ahead of the wait. The token buffers are therefore the first and never the second.
struct KFlow {
    uint inAt, outAt;    // the first flag of the producer and of this layer, 0: none (no wait, no signal)
    uint gx, gy;         // the producer's window grid (its flags' stride)
    int sx, sy;          // the producer's window shift
    int mode;            // the producer's tokens: 0 this layer's, 1 twice as fine (a patch merge), 2 half (a patch expand)
    int pad;
};
layout(set = 0, binding = 0, std430) readonly buffer Pb { int W; int Hh; int sx; int sy; uint o[108]; KFlow flow; } p;
layout(set = 0, binding = 1, std430) readonly buffer Wb { f16vec4 w[]; } wb;
layout(set = 0, binding = 2, std430) coherent buffer Ib { f16vec4 a[]; } inb;
layout(set = 0, binding = 3, std430) coherent buffer Sb { f16vec4 a[]; } skb;
layout(set = 0, binding = 4, std430) coherent buffer O0 { f16vec4 a[]; } out0;
layout(set = 0, binding = 5, std430) coherent buffer O1 { f16vec4 a[]; } out1;
#define K_FLAG_STRIDE 8u
layout(set = 0, binding = 6, std430) volatile coherent buffer Fb { uint f[]; } flags;   // f[0]: the frame's epoch

// The producer's windows along one axis that hold the tokens c0 ... c0 + 7, read through mirror()
ivec2 flowRange(int c0, int shift, int size)
{
    int a = c0, b = c0 + 7;
    if (p.flow.mode == 2) { a = c0 >> 1; b = (c0 + 7) >> 1; size >>= 1; }
    int lo = max(a, 0), hi = min(b, size - 1);
    if (a < 0) hi = max(hi, min(-a, size - 1));
    if (b > size - 1) lo = min(lo, max(2 * size - 2 - b, 0));
    if (p.flow.mode == 1) { lo = 2 * lo; hi = 2 * hi + 1; }
    return (ivec2(lo, hi) + shift) >> 3;
}
void flowWait()
{
    if (p.flow.inAt != 0u) {
        const int lane = int(gl_LocalInvocationIndex);
        if (lane < 9) {
            const ivec2 rx = flowRange(8 * int(gl_WorkGroupID.x) - p.sx, p.flow.sx, p.W);
            const ivec2 ry = flowRange(8 * int(gl_WorkGroupID.y) - p.sy, p.flow.sy, p.Hh);
            const ivec2 n = ivec2(rx.x + lane % 3, ry.x + lane / 3);
            if (n.x <= rx.y && n.y <= ry.y && n.x < int(p.flow.gx) && n.y < int(p.flow.gy)) {
                const uint at = p.flow.inAt + (uint(n.y) * p.flow.gx + uint(n.x)) * K_FLAG_STRIDE, epoch = flags.f[0];
                for (int spin = 0; spin < (1 << 18) && flags.f[at] != epoch; ++spin) {}
            }
        }
        memoryBarrierBuffer(); barrier();
    }
}
void flowSignal()
{
    if (p.flow.outAt != 0u) {
        memoryBarrierBuffer(); barrier();
        if (gl_LocalInvocationIndex == 0u) {
            const uint at = (gl_WorkGroupID.y * uint((p.W + p.sx + 7) / 8) + gl_WorkGroupID.x) * K_FLAG_STRIDE;
            flags.f[p.flow.outAt + at] = flags.f[0];
        }
    }
}
