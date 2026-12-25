// Reads a range of the weights so that the layers which need them next find them in the L2 cache: chunk.x its first 256-byte
// block, a lane a block. Nothing is written (the comparison is never true, which the driver does not know).
#if K_WEIGHTS_UAV
RWByteAddressBuffer weights : register(u1);
#else
ByteAddressBuffer weights : register(t1);
#endif
RWByteAddressBuffer unused : register(u2);
struct Chunk { uint row; };
ConstantBuffer<Chunk> chunk : register(b0);
[numthreads(64, 1, 1)]
void d4r_entry(uint3 id : SV_DispatchThreadID)
{
    const uint at = (chunk.row + id.x) * 256u;
    const uint v = weights.Load(at) ^ weights.Load(at + 64u) ^ weights.Load(at + 128u) ^ weights.Load(at + 192u);
    if (v == 0x7FC1D4E5u) unused.Store(0, v);
}
