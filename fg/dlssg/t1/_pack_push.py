# Kernel_OutputPushFine of DLSS-G 310.9.16 fills the holes of the generated frame from the pyramid. Its only write is
# the pixel store, and only where the hole flag is above 0. T0 loads four pyramid levels for every 16x16 tile and reads
# the flags last; here the flags come first and a tile without holes stops there. Hole pixels run T0's code unchanged.
# No subgroup operations: the kernel stays eligible for wave64 (wave64-gfx11.txt).
HASH = '940f071f868e81e4c9e48e8d8ec0f9fcabc33a019236e12b0292e236c1ae147a'
ENTRY = 'Kernel_OutputPushFine'

START = """    do { // block -> B8
        r_r44 = 16u;
"""
TEST = """    // hole flags (one bit per pixel, layout: pipe_packed.py): the first 32 lanes read half a row each
    uint fl_x = (gl_WorkGroupID.x << 4) + ((gl_LocalInvocationID.x & 1u) << 3), fl_y = (gl_WorkGroupID.y << 4) + (gl_LocalInvocationID.x >> 1), fl = 0u;
    if (gl_LocalInvocationID.x < 32u && fl_x < r_r32 && fl_y < r_r33) {
        fl = uint(nvx_tex_fetch_i(r_rd25, int((fl_x >> 1) + (fl_y & 3u)), int(fl_y >> 2)).x * 255.0 + 0.5);
        fl &= 255u >> (8u - min(r_r32 - fl_x, 8u));        // pixels outside the image have no flag
    }
    if (gl_LocalInvocationID.x < 32u) tile_flags[gl_LocalInvocationID.x] = fl;
    if (gl_LocalInvocationID.x == 32u) tile_holes = 0u;
    controlBarrier(gl_ScopeWorkgroup, gl_ScopeWorkgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
    if (fl != 0u) tile_holes = 1u;
    controlBarrier(gl_ScopeWorkgroup, gl_ScopeWorkgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
    if (tile_holes == 0u) return;
    bool hole = ((tile_flags[((gl_LocalInvocationID.x >> 4) << 1) + ((gl_LocalInvocationID.x >> 3) & 1u)] >> (gl_LocalInvocationID.x & 7u)) & 1u) != 0u;
"""
INSIDE = "        r_p57 = (r_p55) || (r_p56);\n"
FLAG = """            vec4 _t1 = nvx_tex_fetch_i(r_rd25, int(r_r27), int(r_r264));
            r_f227 = _t1.x;
            r_f228 = _t1.y;
            r_f229 = _t1.z;
            r_f230 = _t1.w;
            r_p64 = !((r_f227) > (uintBitsToFloat(0x00000000U)));
"""
# what TEST relies on: the size, the flag image, and the pixel of the last block
KEEP = ("r_r32 = nvx_p32(60u);", "r_r33 = nvx_p32(64u);", "r_rd25 = nvx_p64(0u);", "r_r13 = nvx_shl32(r_r75, 4u);", "r_r75 = gl_WorkGroupID.x;",
        "r_r14 = gl_WorkGroupID.y;", "r_r10 = gl_LocalInvocationID.x;", "r_r261 = r_r10 & 15u;", "r_r262 = nvx_shr32(r_r10, 4u);",
        "r_r27 = r_r13 + r_r261;", "r_r263 = nvx_shl32(r_r14, 4u);", "r_r264 = r_r263 | r_r262;", "r_p55 = (r_r27) >= (r_r32);",
        "r_p56 = (r_r264) >= (r_r33);")


def patch(src):
    if any(src.count(t) != 1 for t in (START, INSIDE, FLAG, 'void main() {\n') + KEEP) or src.count('nvx_sust') != 1 + src.split('void main() {\n')[0].count('nvx_sust'):
        return None
    src = src.replace(START, TEST + START).replace(INSIDE, "        r_p57 = !hole;\n").replace(FLAG, "            r_p64 = false;\n")
    return src.replace('void main() {\n', 'shared uint tile_holes, tile_flags[32];\n\nvoid main() {\n')
