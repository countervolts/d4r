// ../flow64.glsl for AMD's D3D12 driver: a network without a barrier between its layers. A window sets a flag once its
// outputs are written; a window of the next layer waits for the flags of the windows that wrote the tokens it reads, at
// most 3 x 3 (flow64.glsl says why that is enough for the skips too). Dispatches of one queue launch in order, so a waiting
// window's producers already run; D3D12 does not promise it, so the wait is bounded: a lost flag costs pixels, not the GPU.
// The token buffers and the flags are `globallycoherent` UAVs. The flags are read with an atomic that changes nothing: a
// plain load in a loop without stores may be moved out of the loop. With FLOW_LOADS they are loaded, behind a barrier that
// keeps the load where it is. That sees a flag sooner, but asks more often, which takes time from the groups that are waited
// for: it pays where most of the GPU waits, in the small middle layers of preset K's exact set.
// The includer defines FLOW_WORD(i), the eight words below, FLOW_W and FLOW_H, this layer's tokens, and FLOW_FLAGS, a
// globallycoherent RWByteAddressBuffer; for a layer in several dispatches also FLOW_PARTS, the first flag of its groups.
// With FLOW_PIECES a dispatch may have only some of the layer's windows (k_frame.h, kTwoParts): flowFrom is its first one.
#define FLOW_IN FLOW_WORD(0)          // the first flag of the layer waited for, 0: none
#define FLOW_OUT FLOW_WORD(1)         // the first flag of this layer, 0: none
#define FLOW_GX FLOW_WORD(2)          // the window columns and rows of the layer waited for
#define FLOW_GY FLOW_WORD(3)
#define FLOW_SHIFT FLOW_WORD(4)       // its window shift, x | y << 16
#define FLOW_MODE FLOW_WORD(5)        // its tokens: 0 this layer's, 1 twice as fine (a merge), 2 half (an expansion); + 256 if its blocks are four token rows high
#define FLOW_COLS FLOW_WORD(6)        // this layer's window columns
#define FLOW_EPOCH FLOW_WORD(7)       // the frame, never 0
#ifndef FLOW_ROWS
#define FLOW_ROWS 8                   // the token rows in a block of this layer
#endif
#ifndef FLOW_SPINS
#define FLOW_SPINS (1u << 18)
#endif
#ifdef FLOW_PIECES
cbuffer FlowPiece : register(b1) { uint2 flowFrom; };
#endif
#ifdef FLOW_LOADS
#define FLOW_LOOK(at, seen) { DeviceMemoryBarrier(); seen = FLOW_FLAGS.Load(at); }
#else
#define FLOW_LOOK(at, seen) FLOW_FLAGS.InterlockedOr(at, 0u, seen);
#endif
int2 flowRange(int c0, int count, int shift, int size, uint mode, uint block)
{
    int a = c0, b = c0 + count - 1;
    if (mode == 2u) { a >>= 1; b >>= 1; size >>= 1; }
    int lo = max(a, 0), hi = min(b, size - 1);
    if (a < 0) hi = max(hi, min(-a, size - 1));
    if (b > size - 1) lo = min(lo, max(2 * size - 2 - b, 0));
    if (mode == 1u) { lo = 2 * lo; hi = 2 * hi + 1; }
    return (int2(lo, hi) + shift) >> block;
}
void flowWait(uint lane, int x0, int y0)
{
    const uint first = FLOW_IN;
    if (first != 0u && lane < 9u)
    {
        const uint shift = FLOW_SHIFT, word = FLOW_MODE, mode = word & 0xffu;
        const int2 rx = flowRange(x0, 8, int(shift & 0xffffu), FLOW_W, mode, 3u), ry = flowRange(y0, FLOW_ROWS, int(shift >> 16), FLOW_H, mode, 3u - (word >> 8));
        const int2 n = int2(rx.x, ry.x) + int2((uint2(0x24924u, 0x2A540u) >> (2u * lane)) & 3u);     // (lane % 3, lane / 3), two bits a lane
        const int gx = int(FLOW_GX);
        if (n.x <= rx.y && n.y <= ry.y && n.x < gx && n.y < int(FLOW_GY))
        {
            // (one product of 24 bits with its sum: one of 32 bits takes four times as long)
            const uint at = (uint(n.y) & 0xffffffu) * ((4u * uint(gx)) & 0xffffffu) + 4u * (uint(n.x) + first), epoch = FLOW_EPOCH;
            uint seen = 0u;
            [loop] for (uint spin = 0u; spin < FLOW_SPINS; ++spin)
            {
                FLOW_LOOK(at, seen)
                if (seen == epoch) break;
            }
        }
    }
    DeviceMemoryBarrierWithGroupSync();
}
void flowSignal(uint lane, uint2 group)
{
    const uint first = FLOW_OUT;
    DeviceMemoryBarrierWithGroupSync();
    if (first != 0u && lane == 0u)
    {
        uint before;
        FLOW_FLAGS.InterlockedExchange(4u * (first + group.y * FLOW_COLS + group.x), FLOW_EPOCH, before);
    }
}
#ifdef FLOW_PARTS
// A layer in several dispatches: each group of a window sets a flag of its own, sixteen words a window from FLOW_PARTS on, and the
// window's groups of the next dispatch wait for all [count] of them from [first] on. The last dispatch's groups look at each other's
// flags behind their own: who finds them all set, one or more, sets the window's flag for the next layer.
uint flowPartsSeen(uint at, uint count, uint lane, uint spins)
{
    const uint epoch = FLOW_EPOCH;
    uint seen = epoch;
    if (lane < count)
        [loop] for (uint spin = 0u; spin < spins; ++spin)
        {
            FLOW_LOOK(at + 4u * lane, seen)
            if (seen == epoch) break;
        }
    return seen ^ epoch;
}
void flowWaitParts(uint lane, uint window, uint first, uint count)
{
    flowPartsSeen(4u * (FLOW_PARTS + 16u * window + first), count, lane, FLOW_SPINS);
    DeviceMemoryBarrierWithGroupSync();
}
void flowSignalPart(uint lane, uint window, uint part)
{
    DeviceMemoryBarrierWithGroupSync();
    uint before;
    if (lane == 0u) FLOW_FLAGS.InterlockedExchange(4u * (FLOW_PARTS + 16u * window + part), FLOW_EPOCH, before);
}
void flowSignalLast(uint lane, uint window, uint first, uint count, uint mine)
{
    flowSignalPart(lane, window, first + mine);
    DeviceMemoryBarrier();
    const uint layer = FLOW_OUT;
    if (layer != 0u && lane < 32u)
    {
        const bool all = WaveActiveAllTrue(flowPartsSeen(4u * (FLOW_PARTS + 16u * window + first), count, lane, 1u) == 0u);
        uint before;
        if (all && lane == 0u) FLOW_FLAGS.InterlockedExchange(4u * (layer + window), FLOW_EPOCH, before);
    }
}
#endif
