// D4R parametric inverse-log output pass for opt-in D4R_RR2_POST_SCALE (1.0 <= scale < 1.5).
// - When iw == ow && ih == oh (scale = 1.0): exact 1:1 direct load (zero filtering overhead, 0 LDS).
// - When iw != ow || ih != oh (1.0 < scale < 1.5, e.g. 1.25): separable 4x4 Catmull-Rom bicubic
//   downsampling with 2x2 anti-ringing neighborhood clamp, preserving sharpness without HDR halos.
// Keeps the exact R2Down root signature, parameter block ABI, exposure read, and log->linear curve.
ByteAddressBuffer rrB0 : register(t0);
ByteAddressBuffer rrB1 : register(t1);
RWByteAddressBuffer rrB2 : register(u2);
RWByteAddressBuffer rrB5 : register(u5);
RWByteAddressBuffer rrB6 : register(u6);
RWByteAddressBuffer rrB7 : register(u7);
RWTexture2D<float4> S40 : register(u3);
RWTexture2D<float4> S56 : register(u4);

uint param32(uint o) { return rrB0.Load(o); }
uint64_t param64(uint o) { return uint64_t(rrB0.Load(o)) | (uint64_t(rrB0.Load(o + 4u)) << 32); }
uint param8(uint o) { return (rrB0.Load(o & ~3u) >> ((o & 3u) * 8u)) & 0xffu; }

float3 loadSrcPixel(int px, int py, int iw, int ih, int srcX0, int srcY0, int srcX1, int srcY1, uint maxW, uint maxH, uint baseRG, uint baseB)
{
    const int cx = clamp(px, 0, iw - 1);
    const int cy = clamp(py, 0, ih - 1);
    if (cx < srcX0 || cy < srcY0 || cx >= srcX1 || cy >= srcY1)
        return float3(0.0f, 0.0f, 0.0f);
    const uint rx = uint(cx - srcX0);
    const uint ry = uint(cy - srcY0);
    if (rx >= maxW || ry >= maxH)
        return float3(0.0f, 0.0f, 0.0f);
    const uint idx = maxW * ry + rx;
    const vector<uint16_t, 2> rg = rrB2.Load<vector<uint16_t, 2> >(baseRG + idx * 4u);
    const uint16_t bv = rrB2.Load<uint16_t>(baseB + idx * 2u);
    return float3(float(asfloat16(rg.x)), float(asfloat16(rg.y)), float(asfloat16(bv)));
}

float4 catmullWeights(float t)
{
    const float t2 = t * t;
    const float t3 = t2 * t;
    return float4(
        -0.5f * t + t2 - 0.5f * t3,
         1.0f - 2.5f * t2 + 1.5f * t3,
         0.5f * t + 2.0f * t2 - 1.5f * t3,
        -0.5f * t2 + 0.5f * t3
    );
}

float invLogTone(float v, float invExp)
{
    const float cLo = asfloat(0x38D1B717u); // 1e-4f
    const float cHi = asfloat(0x40400000u); // 3.0f
    float c = (v >= cHi) ? cHi : v;
    c = (c <= cLo || isnan(c)) ? cLo : c;
    const float k = (1.0f / asfloat(0x3EB851ECu)) * log2(10.0f); // (1/0.36) * log2(10)
    return ((exp2(c * k) - 1.0f) * 0.01f) * invExp;
}

[WaveSize(64)]
[numthreads(256, 1, 1)]
void d4r_entry(uint3 wg : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint tx = tid & 15u;
    const uint ty = tid >> 4u;
    const uint x = param32(128u) + (wg.x << 4u) + tx;
    const uint y = param32(132u) + (wg.y << 4u) + ty;

    const uint dstX1 = param32(136u);
    const uint dstY1 = param32(140u);
    const uint ow = param32(8u);
    const uint oh = param32(12u);
    if (x >= dstX1 || y >= dstY1 || x >= ow || y >= oh)
        return;

    const uint iw = param32(0u);
    const uint ih = param32(4u);
    const int srcX0 = int(param32(152u));
    const int srcY0 = int(param32(156u));
    const int srcX1 = int(param32(160u));
    const int srcY1 = int(param32(164u));
    const uint maxW = param32(144u);
    const uint maxH = param32(148u);
    const uint baseRG = uint(param64(24u));
    const uint baseB  = uint(param64(32u));

    float3 rgb;
    if (iw == ow && ih == oh)
    {
        // Fast 1:1 path (scale = 1.0): zero resampling overhead.
        rgb = loadSrcPixel(int(x), int(y), int(iw), int(ih), srcX0, srcY0, srcX1, srcY1, maxW, maxH, baseRG, baseB);
    }
    else
    {
        // Parametric Catmull-Rom 4x4 bicubic downsample with central 2x2 anti-ringing clamp.
        const float sx = (float(x) + 0.5f) * (float(iw) / float(ow)) - 0.5f;
        const float sy = (float(y) + 0.5f) * (float(ih) / float(oh)) - 0.5f;
        const int ix = int(floor(sx));
        const int iy = int(floor(sy));
        const float4 wx = catmullWeights(sx - float(ix));
        const float4 wy = catmullWeights(sy - float(iy));

        float3 acc = float3(0.0f, 0.0f, 0.0f);
        float3 nMin = float3(65504.0f, 65504.0f, 65504.0f);
        float3 nMax = float3(-65504.0f, -65504.0f, -65504.0f);
        [unroll] for (int dy = -1; dy <= 2; ++dy)
        {
            const float wyi = wy[dy + 1];
            float3 rowAcc = float3(0.0f, 0.0f, 0.0f);
            [unroll] for (int dx = -1; dx <= 2; ++dx)
            {
                const float3 c = loadSrcPixel(ix + dx, iy + dy, int(iw), int(ih), srcX0, srcY0, srcX1, srcY1, maxW, maxH, baseRG, baseB);
                rowAcc += c * wx[dx + 1];
                if ((dx == 0 || dx == 1) && (dy == 0 || dy == 1))
                {
                    nMin = min(nMin, c);
                    nMax = max(nMax, c);
                }
            }
            acc += rowAcc * wyi;
        }
        rgb = clamp(acc, nMin, nMax);
    }

    const float exposure = asfloat(rrB5.Load(uint(param64(72u))));
    const float invExp = 1.0f / exposure;
    const float lr = invLogTone(rgb.x, invExp);
    const float lg = invLogTone(rgb.y, invExp);
    const float lb = invLogTone(rgb.z, invExp);

    uint sw, sh;
    S40.GetDimensions(sw, sh);
    const uint ox = param32(48u) + x;
    const uint oy = param32(52u) + y;
    if (ox < sw && oy < sh)
        S40[int2(ox, oy)] = float4(lr, lg, lb, 1.0f);

    if (param64(56u) != 0ul && param8(312u) != 0u)
    {
        S56.GetDimensions(sw, sh);
        const uint sx = param32(64u) + x;
        const uint sy = param32(68u) + y;
        if (sx < sw && sy < sh)
            S56[int2(sx, sy)] = float4(1.0f, 0.0f, 0.0f, 0.0f);
    }
}
