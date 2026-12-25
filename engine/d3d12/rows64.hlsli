// ../rows64.glsl for AMD's D3D12 driver: the output filter and the downsample behind it in turns, a few rows of blocks each,
// without a barrier (runtime_m_d3d12.cpp and runtime_rr2_d3d12.inc `turns`). The packed picture between them is 33 MB at
// 2560x1440 (preset M; Ray Reconstruction's 50 MB): as two stages the downsample reads it back from past the L2 cache, in
// turns its rows are still there. Every row of filter blocks has a counter of the blocks written, zero at the start of a
// frame; a downsample block waits for the rows its taps reach.
// D3D12 has no first group for a dispatch: turn.row is the first row of this one's, turn.counters the counters' byte address
// in ROWS_BUFFER, the includer's globallycoherent RWByteAddressBuffer.
struct Turn { uint row, counters; };
ConstantBuffer<Turn> turn : register(b0);
#define ROW_AT(i) (turn.counters + 4u * (i))
void rowSignal(uint row, uint lane)
{
    DeviceMemoryBarrierWithGroupSync();
    uint before;
    if (lane == 0u) ROWS_BUFFER.InterlockedAdd(ROW_AT(row), 1u, before);
}
// (bounded, as flow.hlsli's: a lost count costs pixels, not the GPU)
void rowWait(int first, int last, uint blocks, uint lane)
{
    if (lane < 4u && first + int(lane) <= last)
    {
        uint seen = 0u;
        [loop] for (uint spin = 0u; spin < (1u << 16); ++spin)
        {
            ROWS_BUFFER.InterlockedOr(ROW_AT(uint(first + int(lane))), 0u, seen);
            if (seen >= blocks) break;
        }
    }
    DeviceMemoryBarrierWithGroupSync();
}
