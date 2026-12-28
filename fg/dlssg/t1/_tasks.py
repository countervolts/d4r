# T1 for RDNA3 under RADV: the 8 chained custom_block{0,1}_conv2 launches of DL2Net (a launch group) as one ordered list of tasks.
# A task = 16 x TH output pixels of one 16-channel tile of one layer, done by one wave. The waves take the tasks from a
# counter in list order (layer, row block, strip, channel tile); a task starts when the three row blocks around it are
# complete in the layer before. No grid barrier: when the last tasks of a layer run, the next layer is already under way.
#  - Progress: the counter of a row block counts its finished tasks over all layers. A task waits only for earlier tasks
#    and every wave does its tasks in list order, so the first unfinished task can always run: the list needs no
#    co-resident grid and cannot deadlock (the waits are bounded all the same, as in _fuse.GSYNC).
#  - Visibility: _fuse.group_rt makes the runtime's buffer references coherent, so inputs and residuals are read past the L0 and
#    L1 caches and a finished counter needs no cache invalidation. Only the weights (NvxR4, never written) are cached.
#  - Arithmetic: _conv.conv2's chain and epilogue per output element, products as in _sweep.py.
import _conv, _fuse, _sweep
import ptxc

COUNTERS = 31                             # uints after the task counter (region + 128) that nvxrt zeroes for a dispatch

RUNTIME = r'''
uint nvx_take(uint64_t reg)               // the next task
{
    uint t = 0u;
    if (gl_SubgroupInvocationID == 0u)
        t = atomicAdd(NvxU32A(reg + 128ul).v, 1u, gl_ScopeQueueFamily, 0, gl_SemanticsRelaxed);
    return subgroupBroadcastFirst(t);
}
// until counter c has reached `need`; a wave that polls SPIN times sets the poison flag (nvxrt then disables the group)
void nvx_wait(uint64_t reg, uint c, uint need)
{
    for (uint i = 0u; i < %(SPIN)du; i++) {
        uint d = 0u;
        if (gl_SubgroupInvocationID == 0u) {
            d = atomicLoad(NvxU32A(reg + 132ul + uint64_t(c * 4u)).v, gl_ScopeQueueFamily, 0, gl_SemanticsRelaxed);
            if ((i & 31u) == 31u && atomicLoad(NvxU32A(reg + 64ul).v, gl_ScopeQueueFamily, 0, gl_SemanticsRelaxed) != 0u)
                d = need;
            if (i + 1u == %(SPIN)du)
                atomicStore(NvxU32A(reg + 64ul).v, 1u, gl_ScopeQueueFamily, 0, gl_SemanticsRelaxed);
        }
        if (subgroupBroadcastFirst(d) >= need)
            break;
    }
}
void nvx_done(uint64_t reg, uint c)       // the task's results are visible before its counter says so
{
    memoryBarrier(gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsRelease);
    if (gl_SubgroupInvocationID == 0u)
        atomicAdd(NvxU32A(reg + 132ul + uint64_t(c * 4u)).v, 1u, gl_ScopeQueueFamily, 0, gl_SemanticsRelaxed);
}
'''

BODY = r'''
uint64_t wp, bp, ip, rp, op;
int H, W, x0, y0;
uint cpair, flag, lane, n, odd, zt;
coopmat<float16_t, %(CM)s, gl_MatrixUseB> b[%(S)d];
coopmat<float, %(CM)s, gl_MatrixUseAccumulator> bias;
uvec4 rs[%(TH)d];                          // residuals of the lane's four pixels per output row

%(TRADE)s%(FETCH_B)s
uint64_t out_at(uint64_t base, uint o, uint d)      // scalar address + the lane's offset
{
    return (base + uint64_t(((uint(y0 + int(o)) * uint(W) + uint(x0) + 2u * d) * cpair + zt * 8u) * 4u)) + uint64_t((out_px() * cpair + (n >> 1)) * 4u);
}
bool out_in(uint o, uint d) { return y0 + int(o) < H && x0 + int(out_px() + 2u * d) < W; }

void finish(coopmat<float, %(CM)s, gl_MatrixUseAccumulator> acc, uint o, bool edge)
{
    const f16vec2 k001 = f16vec2(uint16BitsToFloat16(nvx_f2h(uintBitsToFloat(0x3C23D70AU)))), k6 = f16vec2(6.0);
    uint v[4];                             // channel n of the pixels 4 i + odd, 4 i + 2 + odd
    [[unroll]] for (int i = 0; i < 4; i++) {
        f16vec2 h = unpackFloat2x16(packFloat2x16(f16vec2(float16_t(acc[2 * i]), float16_t(acc[2 * i + 1]))));
        precise f16vec2 m1 = h * k001;
        v[i] = packFloat2x16(min(max(max(m1, h), -k6), k6));
    }
    uvec4 c = trade(v);
    [[unroll]] for (uint d = 0u; d < 4u; d++) {
        precise f16vec2 r = unpackFloat2x16(c[d]) + unpackFloat2x16(rs[o][d]);
        if (!edge || out_in(o, d))
            NvxU32(out_at(op, o, d)).v = packFloat2x16(r);
    }
}

void task(bool edge)
{
    // input tile with a halo of one pixel, 0 outside the image: the first 16 pixels of a row, then the last two of %(SR)d rows
    uvec4 q_[%(NIT)d];
    [[unroll]] for (uint i = 0u; i < %(NIT)du; i++) {
        bool side = i >= %(NMAIN)du;
        uint r = side ? (i - %(NMAIN)du) * %(SR)du : i / %(PR)du;
        uint px = side ? 16u + ((lane / %(C8)du) & 1u) : lane & 15u, dr = side ? lane / %(C82)du : 0u;
        uint c8 = side ? lane %% %(C8)du : (lane >> 4);
        q_[i] = uvec4(0u);
        int gx = x0 - 1 + int(px), gy = y0 - 1 + int(r + dr);
        if (r + dr < %(TH)du + 2u && (!edge || (gx >= 0 && gy >= 0 && gx < W && gy < H)))
            q_[i] = NvxU32x4((ip + uint64_t(int64_t((y0 - 1 + int(r)) * W + x0 - 1) * %(C2)dl)) + uint64_t((dr * uint(W) + px) * %(C2)du + c8 * 16u)
                             + uint64_t(side ? 0u : (i %% %(PR)du) * 32u)).v;
    }
    [[unroll]] for (uint o = 0u; o < %(TH)du; o++)
        rs[o] = uvec4(0u);
    if (flag == 1u)
        [[unroll]] for (uint o = 0u; o < %(TH)du; o++)
            [[unroll]] for (uint d = 0u; d < 4u; d++)
                if (!edge || out_in(o, d))
                    rs[o][d] = NvxU32(out_at(rp, o, d)).v;
    [[unroll]] for (uint i = 0u; i < %(NIT)du; i++) {
        bool side = i >= %(NMAIN)du;
        uint r = side ? (i - %(NMAIN)du) * %(SR)du : i / %(PR)du;
        uint px = side ? 16u + ((lane / %(C8)du) & 1u) : lane & 15u, dr = side ? lane / %(C82)du : 0u;
        uint c8 = side ? lane %% %(C8)du : (lane >> 4);
        if (r + dr < %(TH)du + 2u) {
            uint d = (dr * %(RS)du + px * %(CS)du + c8 * 8u) / 2u + (r * %(RS)du + (side ? 0u : (i %% %(PR)du) * 16u)) / 2u;
            smem[d] = q_[i].x, smem[d + 1u] = q_[i].y, smem[d + 2u] = q_[i].z, smem[d + 3u] = q_[i].w;
        }
    }
    subgroupMemoryBarrierShared(); subgroupBarrier();
%(MMA)s
}

void main() {
    uint64_t reg = packUint2x32(uvec2(pc.w[0], pc.w[1]));
    uint count = min(NvxPW(reg).v, %(NM)du);
    nvx_pb = reg + 256ul;
    H = int(nvx_p32(52u)), W = int(nvx_p32(56u));         // the same for every layer of the chain
    uint nx = (uint(W) + 15u) / 16u, ny = (uint(H) + %(TH)du - 1u) / %(TH)du, per = nx * %(NT)du, nlay = per * ny;
    uint sh = 0u;                                         // a counter covers 1 << sh row blocks
    while (((ny - 1u) >> sh) >= %(COUNTERS)du)
        sh++;
    lane = gl_SubgroupInvocationID, n = lane & 15u, odd = lane >> 4;
    for (;;) {
        uint t = nvx_take(reg);
        if (t >= nlay * count)
            break;
        uint k = t / nlay, i0 = t %% nlay, ty = i0 / per;
        zt = i0 %% %(NT)du;                                 // per is a multiple of NT
        nvx_pb = reg + 256ul + uint64_t(k) * 256ul;
        wp = nvx_p64(0u), bp = nvx_p64(8u), ip = nvx_p64(32u), rp = nvx_p64(40u), op = nvx_p64(64u);
        cpair = nvx_p32(28u) >> 1, flag = nvx_p32(88u);
        x0 = int((i0 %% per) / %(NT)du) * 16, y0 = int(ty) * %(TH)d;
        [[unroll]] for (uint s = 0u; s < %(NB)du; s++)
            b[s] = fetch_b(s);
        bias = coopmat<float, %(CM)s, gl_MatrixUseAccumulator>(float(uint16BitsToFloat16(NvxU16(bp + uint64_t((zt * 16u + n) * 2u)).v)));
        if (k != 0u) {
            uint c1 = min(ty + 1u, ny - 1u) >> sh;
            for (uint c = (ty == 0u ? 0u : ty - 1u) >> sh; c <= c1; c++)
                nvx_wait(reg, c, k * per * (min((c + 1u) << sh, ny) - (c << sh)));
        }
        if (x0 > 0 && y0 > 0 && x0 + 16 < W && y0 + %(TH)d < H)
            task(false);
        else
            task(true);
        nvx_done(reg, ty >> sh);
    }
}
'''


def conv2_tasks(C, TH, PF, n_members):
    """C -> C channels; PF: input tiles (32 channels) or weight tiles (64) read ahead"""
    CB, CS = C // 16, C + _conv.PAD                # channel blocks; halves per pixel of the input tile in shared memory
    RS = 18 * CS
    C8, PR = C // 8, C // 16                       # 16-byte pieces per pixel; loads for the first 16 pixels of a row
    SR = 16 // C8                                  # rows whose last two pixels one load covers
    NMAIN = PR * (TH + 2)
    mma, NB = _sweep.products(CB, TH, PF)
    g = dict(CM=_conv.CM, TRADE=_sweep.TRADE, NT=C // 16, S=9 * CB, CS=CS, RS=RS, TH=TH, NB=NB, NM=n_members, C8=C8, C82=2 * C8, C2=2 * C, PR=PR, SR=SR,
             NMAIN=NMAIN, NIT=NMAIN + (TH + 2 + SR - 1) // SR, COUNTERS=COUNTERS, SPIN=_fuse.SPIN, MMA=mma)
    g['FETCH_B'] = _sweep.FETCH_B % g
    return (ptxc.HEADER + '#extension GL_EXT_shared_memory_block : require\n#extension GL_EXT_control_flow_attributes : require\n'
            'shared NvxSMU { uint smem[%d]; };\nshared NvxSMH { float16_t smh[%d]; };\n' % (RS * (TH + 2) // 2, RS * (TH + 2))
            + _fuse.group_rt(_conv.RT) + _sweep.READ + RUNTIME % g + BODY % g)
