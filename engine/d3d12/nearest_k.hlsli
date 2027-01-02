// Which texel has a pixel's motion: input_k64.hlsl leaves its choice for output_k64.hlsl, which then needs no depth. For each block of
// 16 x 16 pixels 64 bits, a sub-block of 2 x 2 pixels each, whether one of its pixels takes a neighbour's motion, and 2 bytes for each
// sub-block: 4 bits a pixel, x + 1 and y + 1 of that neighbour (written where the sub-block's bit is set). The sub-blocks are in Morton
// order; a row of blocks has its bits first
uint nearestBits(uint2 block, uint tokW) { return block.y * tokW * 34u + block.x * 8u; }
uint nearestCodes(uint2 block, uint tokW) { return block.y * tokW * 34u + tokW * 2u + block.x * 128u; }
