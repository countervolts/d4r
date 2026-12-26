// Where a render texel is in the buffer between preset M's expansion and its reconstruction (front_x64.hlsl, post_x64.hlsl): 16
// bytes of a texel in the first part, 8 in the second, a row after the other; in turns a ring of rows (tail64.hlsli).
#if ROWS_FLOW
uint texelAt(int2 at, int width) { return ((uint(at.y) & turn.texelRows) & 0xffffu) * (uint(width) & 0xffffu) + uint(at.x); }
uint texelsC(int2 size) { return 16u * (turn.texelRows + 1u) * uint(size.x); }
#else
uint texelAt(int2 at, int width) { return (uint(at.y) & 0xffffu) * (uint(width) & 0xffffu) + uint(at.x); }
uint texelsC(int2 size) { return 16u * uint(size.y) * uint(size.x); }
#endif
