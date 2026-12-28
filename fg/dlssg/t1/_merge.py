# T1 for RDNA3 under RADV: k_initial_merge + custom_block0_convPre as one launch (a launch group). The merge interleaves three of
# BlendCandidatesFused's buffers (8, 8 and 2 bytes per pixel) and a constant into the 20-byte pixels that convPre reads, and
# nothing else reads them. Here convPre's sweep (_sweep.py) takes its input tiles from the three buffers; the merged one is not written.
# If the sequence breaks off, the buffers do not chain or the output overlaps a source, the absorbed launches run one after
# the other instead, on one workgroup per CU (always co-resident) with a grid barrier in between (as in _dec.py).
import _conv, _fuse, _sweep
import ptxc

# k_initial_merge: 0 out, 8 / 16 / 24 the sources, 32 H, 36 W, 40 the constant (f32, stored as f16)
SOURCE = r'''
uint64_t s8a, s8b, s2;
uint hi;                                                // the constant, channel 9
void rows() {}

// input tile q: 16 pixels of input row y0 - 1 + q / 3, tap column q %% 3, their 10 channels; 0 outside the image
coopmat<float16_t, %(CM)s, gl_MatrixUseA> fetch_a(uint q, bool edge)
{
    uint r = q / 3u, tc = q %% 3u;
    int gy = y0 - 1 + int(r), gx = x0 - 1 + int(tc);
    uvec4 q0 = uvec4(0u), q1 = uvec4(0u);
    if (!edge || (gy >= 0 && gy < H && gx + int(n) >= 0 && gx + int(n) < W)) {
        int64_t p = int64_t(gy * W + x0 - 1);
        q0 = uvec4(NvxR2((s8a + uint64_t(p * 8l)) + uint64_t(n * 8u) + uint64_t(tc * 8u)).v, NvxR2((s8b + uint64_t(p * 8l)) + uint64_t(n * 8u) + uint64_t(tc * 8u)).v);
        q1.x = uint(NvxRH((s2 + uint64_t(p * 2l)) + uint64_t(n * 2u) + uint64_t(tc * 2u)).v) | hi;
    }
    coopmat<float16_t, %(CM)s, gl_MatrixUseA> m;
    NVX_SET8(m, 0u, q0)
    NVX_SET8(m, 8u, q1)
    return m;
}
'''

MAIN = r'''
uint64_t nvx_reg;
uint nvx_mp32(uint k, uint off) { return NvxPW(nvx_reg + 256ul + uint64_t(k) * 256ul + uint64_t(off)).v; }
uint64_t nvx_mp64(uint k, uint off) { return packUint2x32(uvec2(nvx_mp32(k, off), nvx_mp32(k, off + 4u))); }
bool apart(uint64_t a, uint64_t na, uint64_t b, uint64_t nb) { return a + na <= b || b + nb <= a; }

// grid barrier over the workgroups 0 .. %(NRES)d - 1, bounded: see _fuse.GSYNC
void nvx_sync()
{
    controlBarrier(gl_ScopeWorkgroup, gl_ScopeQueueFamily, gl_StorageSemanticsBuffer | gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
    if (gl_LocalInvocationIndex == 0u) {
        atomicAdd(NvxU32A(nvx_reg + 128ul).v, 1u, gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease);
        for (uint i = 0u; i < %(SPIN)du; i++) {
            if (atomicLoad(NvxU32A(nvx_reg + 128ul).v, gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsAcquire) >= min(gl_NumWorkGroups.x, %(NRES)du))
                break;
            if (i + 1u == %(SPIN)du)
                atomicStore(NvxU32A(nvx_reg + 64ul).v, 1u, gl_ScopeQueueFamily, 0, gl_SemanticsRelaxed);
        }
    }
    controlBarrier(gl_ScopeWorkgroup, gl_ScopeQueueFamily, gl_StorageSemanticsBuffer | gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
}

void main() {
    nvx_reg = packUint2x32(uvec2(pc.w[0], pc.w[1]));
    uint count = NvxPW(nvx_reg).v, group = gl_WorkGroupID.x, ngroups = gl_NumWorkGroups.x;
    int mH = int(nvx_mp32(0u, 32u)), mW = int(nvx_mp32(0u, 36u));
    uint64_t mout = nvx_mp64(0u, 0u), np = uint64_t(uint(max(mW, 0))) * uint64_t(uint(max(mH, 0)));
    s8a = nvx_mp64(0u, 8u), s8b = nvx_mp64(0u, 16u), s2 = nvx_mp64(0u, 24u);
    uint c9 = uint(nvx_f2h(uintBitsToFloat(nvx_mp32(0u, 40u))));
    hi = c9 << 16;
    bool fused = false;
    if (count >= 2u) {
        nvx_pb = nvx_reg + 512ul;
        params();
        uint64_t no = uint64_t(uint(max(W2, W / 2))) * uint64_t(uint(H2)) * uint64_t(cout * 2u);
        fused = ip == mout && W == mW && H == mH && cpair == 5u && apart(op, no, s8a, np * 8ul) && apart(op, no, s8b, np * 8ul) && apart(op, no, s2, np * 2ul);
    }
    if (!fused) {
        ngroups = min(ngroups, %(NRES)du);
        if (group >= ngroups)
            return;
        uint nl = gl_WorkGroupSize.x * gl_WorkGroupSize.y;
        for (uint i = group * nl + gl_LocalInvocationIndex; uint64_t(i) < np; i += ngroups * nl) {
            uvec2 a = NvxU32x2(s8a + uint64_t(i) * 8ul).v, c = NvxU32x2(s8b + uint64_t(i) * 8ul).v;
            uint64_t d = mout + uint64_t(i) * 20ul;
            NvxU32x4a4(d).v = uvec4(a, c);
            NvxU32(d + 16ul).v = uint(NvxU16(s2 + uint64_t(i) * 2ul).v) | hi;
        }
        if (count < 2u)
            return;
        nvx_sync();
    }
    weights();
    uint nx = (uint(W) + 15u) / 16u, tot = nx * ((uint(H) + %(TH)du - 1u) / %(TH)du);
    for (uint t = group; t < tot; t += ngroups) {
        x0 = int(t %% nx) * 16, y0 = int(t / nx) * %(TH)d;
        if (fused)
            task();
        else
            task_mem();
    }
}
'''


def merge_pool(COUT, TH=8, PF=3):
    """(GLSL, block) of the group: k_initial_merge, then the pooled convolution 10 -> COUT channels (_sweep.conv_pool)"""
    g = dict(_sweep.pool_parts(10, COUT, TH, PF, 'frag'), NRES=_conv.fit_persistent(_conv.TUNED_CUS, 1), SPIN=_fuse.SPIN)
    parts = _sweep.POOL + SOURCE + _sweep.POOL_SWEEP + _sweep.POOL_TASK
    # the second launch on its own: reads the merged pixels this dispatch wrote, past the CU's caches (coherent references)
    mem = (_sweep.POOL_INPUT + _sweep.POOL_SWEEP + '\nvoid task_mem()\n{\n    rows();\n    sweep(true);\n}\n').replace('NvxR4(', 'NvxU32x4a4(').replace('NvxR1(', 'NvxU32(')
    g['LOADA'] = g['LOADA'].replace('NvxR4(', 'NvxU32x4a4(').replace('NvxR1(', 'NvxU32(')
    for name in ('rows', 'sweep', 'fetch_a'):
        mem = mem.replace(name + '(', name + '_mem(')
    src = (ptxc.HEADER + '#extension GL_EXT_shared_memory_block : require\n#extension GL_EXT_control_flow_attributes : require\n' + _fuse.group_rt(_conv.RT) + _sweep.READ
           + 'layout(buffer_reference, buffer_reference_align = 2) readonly buffer NvxRH { uint16_t v; };\n' + (parts + mem + MAIN) % g)
    return src, (32, COUT // 16, 1)
