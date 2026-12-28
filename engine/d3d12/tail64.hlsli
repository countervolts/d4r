// The last three stages of preset M's and L's exact 64-lane set in turns on AMD's D3D12 driver, a few rows of blocks each and without a
// barrier between them (runtime_m_d3d12.cpp takeTurns): the expansion writes render texels, the reconstruction reads them and
// writes the packed picture, the downsample reads that. Both go through rings of a few hundred rows, which are written again
// while they are still in the caches: as whole images they are 125 MB at 3840x2160 that go out to the memory and partly back.
// Every row of blocks has a counter of the blocks done, zero at the start of a frame. A block waits for the rows it reads, and
// for the rows that read what it writes over; all of those were dispatched before it.
struct Turn
{
    uint3 blocks;                       // the blocks in a row of each stage
    uint row;                           // the dispatch's first row of blocks (D3D12 has no first group for one)
    uint texelRows, packedRows;         // the rings' rows, powers of two, less one
    uint expanded, rebuilt, filtered;   // the byte addresses of the three stages' counters
};
ConstantBuffer<Turn> turn : register(b0);
// Rows first ... last of a stage: a lane waits for one. (A plain read first, then an atomic one that changes nothing: the
// compiler may move a plain one out of the loop. Bounded: a lost count costs pixels, not the GPU)
void rowsWait(uint counters, uint blocks, int first, int last, uint lane)
{
    if (first + int(lane) <= last)
    {
        const uint at = counters + 4u * uint(first + int(lane));
        uint seen = rowsDone.Load(at);
        [loop] for (uint spin = 0u; seen < blocks && spin < (1u << 18); ++spin) rowsDone.InterlockedOr(at, 0u, seen);
    }
}
void rowDone(uint counters, uint row, uint lane)
{
    DeviceMemoryBarrierWithGroupSync();
    uint before;
    if (lane == 0u) rowsDone.InterlockedAdd(counters + 4u * row, 1u, before);
}
