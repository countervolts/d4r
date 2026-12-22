// Preset L's expansion stage for vkhip (engine/vkhip): the native block of dec0l_block.hip as a kernel of its own. Its
// result image goes to a buffer, which a Vulkan stage turns into the reconstruction's inputs (engine/dec0_l_head_wide.comp).
#include "dec0l_block.hip"
#ifndef D4R_L_WIDENED
#error "vkhip only: build with -DD4R_L_WIDENED"
#endif

struct Dec0LNetParams
{
    uint64_t w;
    int32_t sx, sy, tw, th;
    uint64_t in, skip;
    uint64_t out;             // per block (stride (tw + 9) / 8 blocks) the 4096 bytes of d4r_dec0l_block's result image
};
KERNEL __attribute__((amdgpu_flat_work_group_size(128, 128))) void rrlite_dec0l_net(Dec0LNetParams prm)
{
    const int bx = (int)__builtin_amdgcn_workgroup_id_x(), by = (int)__builtin_amdgcn_workgroup_id_y();
    d4r_dec0l_block(prm.w, prm.in, prm.skip, prm.sx, prm.sy, prm.tw, prm.th, bx, by,
                    (uint32_t*)prm.out + ((size_t)by * (size_t)((prm.tw + 9) / 8) + (size_t)bx) * 1024);
}
