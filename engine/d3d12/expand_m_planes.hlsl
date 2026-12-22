// Preset M's expansion beside the HIP network on RDNA 3 (m_d3d12_build.py: dec0_m_planes): dec0_m.comp's stage with the
// tokens in the network's order, [2][h][w][32] (m_planes.hlsl), and the same values bit for bit: the bias, 32 products
// at a time with one binary16 rounding after them, the result on the FP8 grid.
// A wave is one block of 4x4 tokens. A shared word holds a value of two tokens that are two apart in x, which one lane
// of an accumulator has together, and which are four pixels apart: a lane makes both pixels, two values an operation.
// AMD's D3D12 compiler issues a load where the source has it and waits right before its first use, so every step
// requests the next step's weights before it computes.
#include "../dialect_hlsl.h"
#include "../normalized_store.glsl"
#define TOKEN_STRIDE 36                             // words a token of 64 binary16 channels
#define VALUES 80                                   // a token's values, 20 a pixel (17 used)
#define D4R_WMMA_SHARED_WORDS (8 * VALUES)          // the tokens, then the values in their place
#include "ags_wmma.hlsli"
#include "m_endpoint.hlsli"
#include "activation_m_tables.hlsli"                // m_d3d12_build.py: SIGMOID, TANH, GATE by a binary16 value's bits
struct Params { int2 size; int tokW; uint reset; float2 rndOffs, rnd2hi, hiSize, histOffs; float sigma, rho; float2 renderInv; };
ByteAddressBuffer parameters : register(t0);
D4R_SAMPLER(motionTex, t1, s1)
D4R_SAMPLER(featTex, t2, s2)
RWTexture2D<float4> featOut : register(u3), gateOut : register(u4), mixOut : register(u5), covOut : register(u6);
ByteAddressBuffer tokens : register(t7);
ByteAddressBuffer weights : register(t8);           // [80][64] binary16: a lane's 16 values of an operand are contiguous
ByteAddressBuffer biases : register(t9);
#define EACH(n, count) [unroll] for (uint n = 0; n < (count); ++n)
// two FP8 codes, in the high bytes of the halves, as binary16 (exact)
uint fp8Pair(uint v)
{
    return u16word(asuint16(asfloat16(u16pair(((v >> 1) & 0x3f803f80u) | (v & 0x80008000u))) * float16_t2(256.0, 256.0)));
}
// both values on the FP8 grid, saturated (fp8_soft.glsl e4m3GridF32, whose zeros are positive as well)
float16_t2 grid(uint bits)
{
    const float16_t2 v = min(max(asfloat16(u16pair(bits)), float16_t2(-448.0, -448.0)), float16_t2(448.0, 448.0));
    const uint16_t2 e = max(u16pair(u16word(asuint16(v)) & 0x7c007c00u), uint16_t2(9 << 10, 9 << 10));
    const float16_t2 m = asfloat16(e + uint16_t2(0x1e00, 0x1e00));
    precise const float16_t2 up = v + m;
    precise const float16_t2 r = up - m;
    return r;
}
// the table places of both: a grid value's binary16 bits end at bit 7
uint2 places(uint bits)
{
    const uint h = u16word(asuint16(grid(bits)));
    return uint2((h >> 7) & 0x1ffu, h >> 23);
}
float low(uint v) { return f16tof32(v); }
float high(uint v) { return f16tof32(v >> 16); }
float16_t lowHalf(uint v) { return asfloat16(uint16_t(v & 0xffffu)); }
float16_t highHalf(uint v) { return asfloat16(uint16_t(v >> 16)); }
Matrix16 weight(uint column, uint k)
{
    const uint at = (column * 64 + 16 * k) * 2;
    const uint4 a = weights.Load4(at), b = weights.Load4(at + 16);
    Matrix16 m;
    EACH(i, 4) { m.reg[i] = a[i]; m.reg[4 + i] = b[i]; }
    return m;
}
[WaveSize(32)] [numthreads(32, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    const Params p = parameters.Load<Params>(0);
    const uint lane = WaveGetLaneIndex(), row = lane & 15, plane = lane >> 4;
    const int2 block = 4 * int2(group.xy);
    // two sets of tiles by turns: DXC makes a copied array an alias of its source, which the next request overwrites
    Matrix16 b[2][4];
    uint bias[5];
#define REQUEST(n) { EACH(k, 4) b[(n) & 1][k] = weight(16 * (n) + row, k); }
    REQUEST(0)
    EACH(n, 5) bias[n] = biases.Load(((16 * n + row) >> 1) * 4);
    const uint grids = uint(p.tokW) * (((uint(p.size.y) + 31) / 32) * 16);
    const uint source = (plane * grids + uint((block.y + int(row >> 2)) * p.tokW + block.x + int(row & 3))) * 32;
    const uint4 t0 = tokens.Load4(source), t1 = tokens.Load4(source + 16);
    EACH(d, 8) {
        const uint t = d < 4 ? t0[d & 3] : t1[d & 3], at = row * TOKEN_STRIDE + 16 * plane + 2 * d;
        matrixShared[at] = fp8Pair(((t & 0xffu) << 8) | ((t & 0xff00u) << 16));
        matrixShared[at + 1] = fp8Pair(((t >> 8) & 0xff00u) | (t & 0xff000000u));
    }
    GroupMemoryBarrier();
    Matrix16 a[4];
    EACH(k, 4) EACH(i, 8) a[k].reg[i] = matrixShared[row * TOKEN_STRIDE + 8 * k + i];
    GroupMemoryBarrier();
    const uint slot = plane * VALUES + row;
    EACH(n, 5) {
        Matrix16 acc = matrixFill(MatrixAcc32, asuint((row & 1) != 0 ? high(bias[n]) : low(bias[n])));
        if (n < 4) REQUEST(n + 1)
        acc = matrixMultiplyAdd(a[1], b[n & 1][1], matrixMultiplyAdd(a[0], b[n & 1][0], acc));
        acc = matrixConvert(MatrixAcc16, MatrixAcc32, matrixConvert(MatrixAcc32, MatrixAcc16, acc));
        acc = matrixMultiplyAdd(a[3], b[n & 1][3], matrixMultiplyAdd(a[2], b[n & 1][2], acc));
        // gfx11's binary16 accumulator holds element r in the low half of register r (rne16_ags.hlsli): token 2 r + plane
        const Matrix16 h = matrixConvert(MatrixAcc32, MatrixAcc16, acc);
        EACH(i, 4) matrixShared[slot + (2 * i * VALUES + 16 * n)] = (h.reg[2 * i] & 0xffffu) | (h.reg[2 * i + 1] << 16);
    }
    GroupMemoryBarrier();
    // the lane's pixels: `first` and the one four to its right
    const uint2 first = uint2(lane & 3, lane >> 2);
    const uint at = ((first.y >> 1) * 2 + (first.x >> 1)) * VALUES + ((first.y & 1) * 2 + (first.x & 1)) * 20;
    uint v[17];
    EACH(i, 17) v[i] = matrixShared[at + i];
    // values: 0, 1, 10 gates; 2..5 feature; 6..9 its blend; 11..13 mix; 14, 15, 16 covariance
    uint2 s0 = places(v[0]), s1 = places(v[1]), s2 = places(v[10]), ca = places(v[14]), cb = places(v[15]);
    uint2 blendAt[4], valueAt[4];
    EACH(i, 4) { valueAt[i] = places(v[2 + i]); blendAt[i] = places(v[6 + i]); }
    const float16_t2 m0 = grid(v[11]), m1 = grid(v[12]), m2 = grid(v[13]), r0 = grid(v[16]);
    uint gate[2][3], sigma[2][2], blend[2][4], value[2][4];
    int2 pixel[2]; bool inside[2];
    float2 motion[2]; float4 history[2];
    EACH(q, 2) {
        pixel[q] = 2 * block + int2(first) + int2(4 * q, 0);
        inside[q] = pixel[q].x < p.size.x && pixel[q].y < p.size.y;
        gate[q][0] = SIGMOID[s0[q]]; gate[q][1] = SIGMOID[s1[q]]; gate[q][2] = SIGMOID[s2[q]];
        sigma[q][0] = SIGMOID[ca[q]]; sigma[q][1] = SIGMOID[cb[q]];
        EACH(i, 4) { blend[q][i] = GATE[blendAt[i][q]]; value[q][i] = TANH[valueAt[i][q]]; }
        history[q] = float4(0.0, 0.0, 0.0, 0.0);
    }
    if (p.reset == 0) {
        bool shown[2]; float2 uv[2];
        const bool resized = any(textureSize(featTex, 0) != p.size);
        EACH(q, 2) motion[q] = motionTex.Load(int3(pixel[q], 0)).xy;
        EACH(q, 2) {
            precise float2 f = fma(float2(pixel[q]) + 0.5 - p.rndOffs, p.rnd2hi, motion[q]);
            shown[q] = all(f >= float2(0.0, 0.0)) && all(f <= p.hiSize);
            precise float2 normalized = fma(f, 1.0 / p.hiSize, p.histOffs * (1.0 / float2(p.size)));
            precise float2 texels = normalized * float2(p.size);
            if (resized) texels = clamp(texels, float2(0.5, 0.5), float2(p.size) - 0.5);
            precise float2 place = texels * p.renderInv;
            uv[q] = place;
        }
        float4 sampled[2];
        EACH(q, 2) sampled[q] = featTex.SampleLevel(featTex_s, uv[q], 0.0);
        EACH(q, 2) EACH(i, 4) history[q][i] = shown[q] ? sampled[q][i] : 0.0;
    }
    Matrix16 past;
    EACH(i, 8) past.reg[i] = asuint(history[i >> 2][i & 3]);
    past = matrixConvert(MatrixAcc32, MatrixAcc16, past);
    // a zero the compiler cannot see through: it fuses binary16 products into the sum in spite of `precise`, and
    // NVIDIA's code rounds each of the operations (GATE has 1 - gate in its high half)
    const uint16_t zero = uint16_t(p.reset >> 1);
    EACH(q, 2) {
        if (!inside[q]) continue;
        const int2 to = pixel[q];
        gateOut[to] = float4(high(gate[q][0]), high(gate[q][1]), high(gate[q][2]), 0.0);
        const float3 m = float3(m0[q], m1[q], m2[q]), ex = exp2((m - max(max(m.x, m.y), m.z)) * 1.442695);
        precise const float3 scaled = (ex * (1.0 / (ex.z + (ex.x + ex.y)))) * 255.0;
        mixOut[to] = float4(floor(scaled + 0.5) * (1.0 / 255.0), 0.0);
        const float sa = p.sigma * low(sigma[q][0]);
        const float sb = p.sigma * low(sigma[q][1]);
        const float t = float(r0[q]) * p.rho, s = t * t, m_ = abs(t);
        const float big = m_ >= 9.0109138 ? 1.0 : fma(1.0 / (exp2(m_ * 2.88539) + 1.0), -2.0, 1.0);
        const float rho = m_ >= 0.6 ? (t < 0.0 ? -big : big) : fma(fma(fma(fma(fma(0.01573968306183815, s, -0.05230396240949631), s, 0.13315297663211823), s, -0.33332768082618713), s, 0.0), t, t);
        covOut[to] = float4(sa * sa, sb * sb, sa * sb * rho, 0.0);
        float4 feature;
        EACH(i, 4) {
            precise const float16_t kept = highHalf(blend[q][i]) * lowHalf(past.reg[4 * q + i]);
            precise const float16_t added = lowHalf(blend[q][i]) * lowHalf(value[q][i]);
            precise const float16_t sum = asfloat16(uint16_t(asuint16(kept) ^ zero)) + asfloat16(uint16_t(asuint16(added) ^ zero));
            const float x = float(sum);             // |x| < 1.001: snorm8Value without its bounds
            const float code = floor(mad(abs(x), 127.0, 0.5)) * (1.0 / 127.0);
            feature[i] = x < 0.0 ? -code : code;
        }
        featOut[to] = feature;
    }
}
