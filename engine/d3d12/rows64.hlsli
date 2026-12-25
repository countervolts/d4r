// ../rows64.glsl for AMD's D3D12 driver: the reconstruction and the downsample in turns, a few rows of blocks each, without
// a barrier (runtime_m_d3d12.cpp `turns`). The packed picture between them is 33 MB at 2560x1440: as two stages the
// downsample reads it back from past the L2 cache, in turns its rows are still there. Every row of reconstruction blocks has
// a counter of the blocks written, zero at the start of a frame; a downsample block waits for the rows its taps reach.
// D3D12 has no first group for a dispatch: TURN_ROW is the first row of this one's. The includer defines ROWS_DONE's register.
struct Turn { uint row; };
ConstantBuffer<Turn> turn : register(b0);
#define TURN_ROW turn.row
globallycoherent RWByteAddressBuffer rowsDone : register(ROWS_DONE);
void rowSignal(uint row, uint lane)
{
    DeviceMemoryBarrierWithGroupSync();
    uint before;
    if (lane == 0u) rowsDone.InterlockedAdd(4u * row, 1u, before);
}
// (bounded, as flow.hlsli's: a lost count costs pixels, not the GPU)
void rowWait(int first, int last, uint blocks, uint lane)
{
    if (lane < 4u && first + int(lane) <= last)
    {
        uint seen = 0u;
        [loop] for (uint spin = 0u; spin < (1u << 16); ++spin)
        {
            rowsDone.InterlockedOr(4u * uint(first + int(lane)), 0u, seen);
            if (seen >= blocks) break;
        }
    }
    DeviceMemoryBarrierWithGroupSync();
}
