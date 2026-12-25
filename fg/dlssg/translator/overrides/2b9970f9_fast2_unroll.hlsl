// dxc: -T cs_6_6 -E main -enable-16bit-types -HV 2021 -denorm ftz
#undef NVX_BX
#undef NVX_BY
#undef NVX_BZ
#define NVX_BX 16
#define NVX_BY 16
#define NVX_BZ 1
#include "rt.hlsl"

#ifndef NVX_RDNA4_FAST
struct NvxTexInfo { uint ti; bool border; int2 maxc; };
NvxTexInfo nvx_tex_prep(uint64_t h)
{
    NvxTexInfo r;
    r.ti = nvx_ti(h);
    r.border = nvx_border(nvx_si(h));
    r.maxc = r.border ? int2(0, 0) : (nvx_tsize(r.ti) - 1);
    return r;
}
NvxTexInfo nvx_utex_prep(uint64_t h)
{
    NvxTexInfo r;
    r.ti = nvx_ti(h);
    r.border = nvx_border(nvx_si(h));
    r.maxc = r.border ? int2(0, 0) : (nvx_utsize(r.ti) - 1);
    return r;
}
float4 nvx_tex_fetch_c(NvxTexInfo t, int x, int y)
{
    int2 p = t.border ? int2(x, y) : clamp(int2(x, y), int2(0, 0), t.maxc);
    return nvx_tex(t.ti).Load(int3(p, 0));
}
uint4 nvx_utex_fetch_c(NvxTexInfo t, int x, int y)
{
    int2 p = t.border ? int2(x, y) : clamp(int2(x, y), int2(0, 0), t.maxc);
    return nvx_utex(t.ti).Load(int3(p, 0));
}
#endif

groupshared float sm_mx[324];
groupshared float sm_my[324];
groupshared float sm_d[324];

float decode_depth_2b(uint raw, uint invZero, float zNum) {
    uint m = ((raw & 0x60000000u) == 0u) ? 0x80000000u : 0x20000000u;
    uint s = ((raw & m) == 0u) ? 0u : 0x20000000u;
    float z = uintBitsToFloat(s | (raw & 0x1FFFFFFFu));
    float z2 = (invZero != 0u) ? (1.0 - z) : z;
    return zNum * nvx_rcp(nvx_fmax(z2, uintBitsToFloat(0x33D6BF95U)));
}
uint64_t pack_mv_2b(float d, float mvx, float mvy, float fW, float fH) {
    uint64_t hi = uint64_t(floatBitsToUint(d)) << 32u;
    uint64_t mx = (uint64_t(nvx_f2h(nvx_div_approx(-mvx, fW))) << 16u) & 0xFFFF0000ull;
    uint64_t my = uint64_t(nvx_f2h(nvx_div_approx(-mvy, fH)));
    return hi | mx | my;
}
void calc_radius_2b(uint lx, uint ly, uint px, uint py, float thrD, float c_mx, float c_my, float c_d, out uint radX, out uint radY) {
    uint base = ly * 18u + lx;
    float fx = float(px) + 0.5, fy = float(py) + 0.5;
    float fxm = fx - 1.0, fxp = fx + 1.0, fym = fy - 1.0, fyp = fy + 1.0;
    float x00 = fxm + sm_mx[base + 0u], y00 = fym + sm_my[base + 0u], d00 = sm_d[base + 0u];
    float maxX = nvx_fmax(x00, -10000.0), maxY = nvx_fmax(y00, -10000.0), maxD = nvx_fmax(d00, -10000.0);
    float minX = nvx_fmin(x00,  10000.0), minY = nvx_fmin(y00,  10000.0), minD = nvx_fmin(d00,  10000.0);
    float tx, ty, td;
    tx = fxm + sm_mx[base + 18u]; ty = fy  + sm_my[base + 18u]; td = sm_d[base + 18u]; maxX=max(maxX,tx);maxY=max(maxY,ty);maxD=max(maxD,td);minX=min(minX,tx);minY=min(minY,ty);minD=min(minD,td);
    tx = fxm + sm_mx[base + 36u]; ty = fyp + sm_my[base + 36u]; td = sm_d[base + 36u]; maxX=max(maxX,tx);maxY=max(maxY,ty);maxD=max(maxD,td);minX=min(minX,tx);minY=min(minY,ty);minD=min(minD,td);
    tx = fx  + sm_mx[base +  1u]; ty = fym + sm_my[base +  1u]; td = sm_d[base +  1u]; maxX=max(maxX,tx);maxY=max(maxY,ty);maxD=max(maxD,td);minX=min(minX,tx);minY=min(minY,ty);minD=min(minD,td);
    float cx = fx + c_mx, cy = fy + c_my; maxX=max(maxX,cx);maxY=max(maxY,cy);maxD=max(maxD,c_d);minX=min(minX,cx);minY=min(minY,cy);minD=min(minD,c_d);
    tx = fx  + sm_mx[base + 37u]; ty = fyp + sm_my[base + 37u]; td = sm_d[base + 37u]; maxX=max(maxX,tx);maxY=max(maxY,ty);maxD=max(maxD,td);minX=min(minX,tx);minY=min(minY,ty);minD=min(minD,td);
    tx = fxp + sm_mx[base +  2u]; ty = fym + sm_my[base +  2u]; td = sm_d[base +  2u]; maxX=max(maxX,tx);maxY=max(maxY,ty);maxD=max(maxD,td);minX=min(minX,tx);minY=min(minY,ty);minD=min(minD,td);
    tx = fxp + sm_mx[base + 20u]; ty = fy  + sm_my[base + 20u]; td = sm_d[base + 20u]; maxX=max(maxX,tx);maxY=max(maxY,ty);maxD=max(maxD,td);minX=min(minX,tx);minY=min(minY,ty);minD=min(minD,td);
    tx = fxp + sm_mx[base + 38u]; ty = fyp + sm_my[base + 38u]; td = sm_d[base + 38u]; maxX=max(maxX,tx);maxY=max(maxY,ty);maxD=max(maxD,td);minX=min(minX,tx);minY=min(minY,ty);minD=min(minD,td);
    radX = 2u; radY = 2u;
    if (abs(maxD - c_d) <= thrD && abs(minD - c_d) <= thrD) {
        radX = uint(max(min(int(ceil(max(abs(maxX - cx), abs(minX - cx)) + 0.5)), 5), 2));
        radY = uint(max(min(int(ceil(max(abs(maxY - cy), abs(minY - cy)) + 0.5)), 5), 2));
    }
}
[RootSignature(NVX_RS)]
[numthreads(256, 1, 1)]
[WaveSize(64)]
void main(uint3 nvx_g : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint W = nvx_p32(112u), H = nvx_p32(116u);
    float fW = float(W), fH = float(H);
    float t = uintBitsToFloat(nvx_p32(32u)), omT = 1.0 - t;
    float f2 = uintBitsToFloat(nvx_p32(120u)), thrD = uintBitsToFloat(nvx_p32(124u)), zNum = uintBitsToFloat(nvx_p32(128u));
    uint invZero = (uint16_t(nvx_p8(136u)) == uint16_t(0u)) ? 1u : 0u;
    uint64_t out0 = nvx_p64(40u), out1 = nvx_p64(48u);
    NvxTexInfo txM0 = nvx_tex_prep(nvx_p64(0u)), txM1 = nvx_tex_prep(nvx_p64(8u));
    NvxTexInfo txD0 = nvx_utex_prep(nvx_p64(16u)), txD1 = nvx_utex_prep(nvx_p64(24u));
    uint gx0 = nvx_g.x << 4u, gy0 = nvx_g.y << 4u;
    uint lx = tid & 15u, ly = tid >> 4u;
    uint px = gx0 | lx, py = gy0 + ly;
    bool inBounds = (px < W) && (py < H);

    // Phase 1
    {
        uint ty = (tid * 3641u) >> 16u, tx = tid - ty * 18u;
        int sx = int(gx0 + tx) - 1, sy = int(gy0 + ty) - 1;
        uint raw = nvx_utex_fetch_c(txD0, sx, sy).x;
        float4 m = nvx_tex_fetch_c(txM0, sx, sy);
        sm_mx[tid] = omT * (m.x * fW); sm_my[tid] = omT * (m.y * fH); sm_d[tid] = decode_depth_2b(raw, invZero, zNum);
        if (tid < 68u) {
            uint p2 = tid + 256u;
            uint ty2 = (p2 * 3641u) >> 16u, tx2 = p2 - ty2 * 18u;
            int sx2 = int(gx0 + tx2) - 1, sy2 = int(gy0 + ty2) - 1;
            uint raw2 = nvx_utex_fetch_c(txD0, sx2, sy2).x;
            float4 m2 = nvx_tex_fetch_c(txM0, sx2, sy2);
            sm_mx[p2] = omT * (m2.x * fW); sm_my[p2] = omT * (m2.y * fH); sm_d[p2] = decode_depth_2b(raw2, invZero, zNum);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    {
        uint ci = (ly + 1u) * 18u + (lx + 1u);
        float c_mx = sm_mx[ci], c_my = sm_my[ci], c_d = sm_d[ci];
        uint radX = 2u, radY = 2u;
        int ix0 = int(trunc(c_mx)), iy0 = int(trunc(c_my));
        int bx = int(px) + ix0, by = int(py) + iy0;
        int dirX = (c_mx > 0.0) ? 1 : -1, dirY = (c_my > 0.0) ? 1 : -1;
        float thrMv = nvx_fmax(nvx_div_approx(fma(c_mx, c_mx, c_my * c_my), f2), 1.0);
        uint64_t val = pack_mv_2b(c_d, c_mx, c_my, fW, fH);
        if (inBounds) calc_radius_2b(lx, ly, px, py, thrD, c_mx, c_my, c_d, radX, radY);
        
        if (inBounds && radX == 2u && radY == 2u) {
            if (uint(bx) < W && uint(by) < H)
                nvx_atomMin_NvxI64A(out0 + uint64_t(uint(by) * W + uint(bx)) * 8ull, int64_t(val));
            int dx1 = bx + dirX, dy1 = by + dirY;
            bool bxOk = uint(bx) < W, byOk = uint(by) < H, dx1Ok = uint(dx1) < W, dy1Ok = uint(dy1) < H;
            if (bxOk && dy1Ok) {
                uint ni = uint(int(ly) + 1 + dirY) * 18u + (lx + 1u);
                float emx = sm_mx[ni] - c_mx, emy = sm_my[ni] - c_my;
                if ((abs(float(uint(trunc(sm_d[ni]))) - c_d) < 3.0) || (fma(emx, emx, emy * emy) < thrMv))
                    nvx_atomMin_NvxI64A(out0 + uint64_t(uint(dy1) * W + uint(bx)) * 8ull, int64_t(val));
            }
            if (dx1Ok && byOk) {
                uint ni = (ly + 1u) * 18u + uint(int(lx) + 1 + dirX);
                float emx = sm_mx[ni] - c_mx, emy = sm_my[ni] - c_my;
                if ((abs(float(uint(trunc(sm_d[ni]))) - c_d) < 3.0) || (fma(emx, emx, emy * emy) < thrMv))
                    nvx_atomMin_NvxI64A(out0 + uint64_t(uint(by) * W + uint(dx1)) * 8ull, int64_t(val));
            }
            if (dx1Ok && dy1Ok) {
                uint ni = uint(int(ly) + 1 + dirY) * 18u + uint(int(lx) + 1 + dirX);
                float emx = sm_mx[ni] - c_mx, emy = sm_my[ni] - c_my;
                if ((abs(float(uint(trunc(sm_d[ni]))) - c_d) < 3.0) || (fma(emx, emx, emy * emy) < thrMv))
                    nvx_atomMin_NvxI64A(out0 + uint64_t(uint(dy1) * W + uint(dx1)) * 8ull, int64_t(val));
            }
        } else if (inBounds) {
            for (uint ix = 0u; ix < radX; ix++) {
                int ox = int(ix) * dirX, dx = bx + ox;
                if (uint(dx) >= W) continue;
                for (uint iy = 0u; iy < radY; iy++) {
                    int oy = int(iy) * dirY, dy = by + oy;
                    if (uint(dy) >= H) continue;
                    bool ok = true;
                    if ((ix | iy) != 0u) {
                        float nb_mx, nb_my, nb_d;
                        if (abs(ox) <= 1 && abs(oy) <= 1) {
                            uint ni = uint(int(ly) + 1 + oy) * 18u + uint(int(lx) + 1 + ox);
                            nb_mx = sm_mx[ni]; nb_my = sm_my[ni]; nb_d = sm_d[ni];
                        } else {
                            int sx = int(px) + ox, sy = int(py) + oy;
                            nb_d = decode_depth_2b(nvx_utex_fetch_c(txD0, sx, sy).x, invZero, zNum);
                            float4 m = nvx_tex_fetch_c(txM0, sx, sy);
                            nb_mx = omT * (m.x * fW); nb_my = omT * (m.y * fH);
                        }
                        ok = (abs(float(uint(trunc(nb_d))) - c_d) < 3.0) || (fma(nb_mx - c_mx, nb_mx - c_mx, (nb_my - c_my) * (nb_my - c_my)) < thrMv);
                    }
                    if (ok) nvx_atomMin_NvxI64A(out0 + uint64_t(uint(dy) * W + uint(dx)) * 8ull, int64_t(val));
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Phase 2
    {
        uint ty = (tid * 3641u) >> 16u, tx = tid - ty * 18u;
        int sx = int(gx0 + tx) - 1, sy = int(gy0 + ty) - 1;
        uint raw = nvx_utex_fetch_c(txD1, sx, sy).x;
        float4 m = nvx_tex_fetch_c(txM1, sx, sy);
        sm_mx[tid] = t * m.x; sm_my[tid] = t * m.y; sm_d[tid] = decode_depth_2b(raw, invZero, zNum);
        if (tid < 68u) {
            uint p2 = tid + 256u;
            uint ty2 = (p2 * 3641u) >> 16u, tx2 = p2 - ty2 * 18u;
            int sx2 = int(gx0 + tx2) - 1, sy2 = int(gy0 + ty2) - 1;
            uint raw2 = nvx_utex_fetch_c(txD1, sx2, sy2).x;
            float4 m2 = nvx_tex_fetch_c(txM1, sx2, sy2);
            sm_mx[p2] = t * m2.x; sm_my[p2] = t * m2.y; sm_d[p2] = decode_depth_2b(raw2, invZero, zNum);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    {
        uint ci = (ly + 1u) * 18u + (lx + 1u);
        float c_mx = sm_mx[ci], c_my = sm_my[ci], c_d = sm_d[ci];
        uint radX = 2u, radY = 2u;
        int ix0 = int(trunc(c_mx)), iy0 = int(trunc(c_my));
        int bx = int(px) + ix0, by = int(py) + iy0;
        int dirX = (c_mx > 0.0) ? 1 : -1, dirY = (c_my > 0.0) ? 1 : -1;
        float thrMv = nvx_fmax(nvx_div_approx(fma(c_mx, c_mx, c_my * c_my), f2), 1.0);
        uint64_t val = pack_mv_2b(c_d, c_mx, c_my, fW, fH);
        if (inBounds) calc_radius_2b(lx, ly, px, py, thrD, c_mx, c_my, c_d, radX, radY);
        
        if (inBounds && radX == 2u && radY == 2u) {
            if (uint(bx) < W && uint(by) < H)
                nvx_atomMin_NvxI64A(out1 + uint64_t(uint(by) * W + uint(bx)) * 8ull, int64_t(val));
            int dx1 = bx + dirX, dy1 = by + dirY;
            bool bxOk = uint(bx) < W, byOk = uint(by) < H, dx1Ok = uint(dx1) < W, dy1Ok = uint(dy1) < H;
            if (bxOk && dy1Ok) {
                uint ni = uint(int(ly) + 1 + dirY) * 18u + (lx + 1u);
                float emx = sm_mx[ni] - c_mx, emy = sm_my[ni] - c_my;
                if (fma(emx, emx, emy * emy) < thrMv)
                    nvx_atomMin_NvxI64A(out1 + uint64_t(uint(dy1) * W + uint(bx)) * 8ull, int64_t(val));
            }
            if (dx1Ok && byOk) {
                uint ni = (ly + 1u) * 18u + uint(int(lx) + 1 + dirX);
                float emx = sm_mx[ni] - c_mx, emy = sm_my[ni] - c_my;
                if (fma(emx, emx, emy * emy) < thrMv)
                    nvx_atomMin_NvxI64A(out1 + uint64_t(uint(by) * W + uint(dx1)) * 8ull, int64_t(val));
            }
            if (dx1Ok && dy1Ok) {
                uint ni = uint(int(ly) + 1 + dirY) * 18u + uint(int(lx) + 1 + dirX);
                float emx = sm_mx[ni] - c_mx, emy = sm_my[ni] - c_my;
                if (fma(emx, emx, emy * emy) < thrMv)
                    nvx_atomMin_NvxI64A(out1 + uint64_t(uint(dy1) * W + uint(dx1)) * 8ull, int64_t(val));
            }
        } else if (inBounds) {
            for (uint ix = 0u; ix < radX; ix++) {
                int ox = int(ix) * dirX, dx = bx + ox;
                if (uint(dx) >= W) continue;
                for (uint iy = 0u; iy < radY; iy++) {
                    int oy = int(iy) * dirY, dy = by + oy;
                    if (uint(dy) >= H) continue;
                    bool ok = true;
                    if ((ix | iy) != 0u) {
                        float nb_mx, nb_my;
                        if (abs(ox) <= 1 && abs(oy) <= 1) {
                            uint ni = uint(int(ly) + 1 + oy) * 18u + uint(int(lx) + 1 + ox);
                            nb_mx = sm_mx[ni]; nb_my = sm_my[ni];
                        } else {
                            float4 m = nvx_tex_fetch_c(txM1, int(px) + ox, int(py) + oy);
                            nb_mx = t * m.x; nb_my = t * m.y;
                        }
                        ok = fma(nb_mx - c_mx, nb_mx - c_mx, (nb_my - c_my) * (nb_my - c_my)) < thrMv;
                    }
                    if (ok) nvx_atomMin_NvxI64A(out1 + uint64_t(uint(dy) * W + uint(dx)) * 8ull, int64_t(val));
                }
            }
        }
    }
}
