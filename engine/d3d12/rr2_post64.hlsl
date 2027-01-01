// Preset F's output filter on AMD's D3D12 driver for a 64-lane wave: engine/rr/rr2_post64.comp, which describes the method.
// One lane does two pixels, one above the other, of the intermediate image (1.5 times the output).
// Against the Vulkan shader:
//   - POST_WIDE 1 (post_1x.dxil) holds 16 x 28 input texels for a group's 16 x 32 pixels instead of 12 x 21: rendering
//     above 3/4 of the output's size, up to DLAA's step of 2/3 texel;
//   - AMD's D3D12 driver truncates f32 to binary16: the colours get half a place first.
#ifndef POST_WIDE
#define POST_WIDE 0
#endif
#if POST_WIDE
#define COLS 16u
#define ROWS 28u
#else
#define COLS 12u
#define ROWS 21u
#endif
#define ROUNDED 1
#define HOLD_IN arena
#include "w64.hlsli"
ByteAddressBuffer params : register(t0);
ByteAddressBuffer PHASES : register(t1);    // the history filter's table, see history()
#if ROWS_FLOW       // in turns with the downsampler, without a barrier
globallycoherent
#endif
RWByteAddressBuffer arena : register(u2);
#if ROWS_FLOW
#define ROWS_BUFFER arena
#include "rows64.hlsli"
#endif
Texture2D<float16_t4> FEAT : register(t3);      // the network's three features: codes of 8 bits, in binary16 what rounding their f32 gives
Texture2D<float4> MVW : register(t4);           // the four motion vectors' weights
Texture2D<float16_t4> KERNEL : register(t5);    // the texels' Gaussians
Texture2D<float16_t4> HIST : register(t6);
Texture2D<float16_t4> MV03 : register(t7);      // motion vectors 0 and 3
Texture2D<float16_t4> MV2 : register(t8);
Texture2D<float16_t4> MV1 : register(t9);
SamplerState sMVW : register(s4);
SamplerState sHIST : register(s6);
SamplerState sMV1 : register(s9);
RWTexture2D<float4> HIST_OUT : register(u10);   // rgba16f
RWTexture2D<float4> HALF_OUT : register(u11);   // rgb10_a2
RWByteAddressBuffer expo : register(u12);
#define PU(o) params.Load(o)
#define PI(o) int(params.Load(o))
#define PF(o) asfloat(params.Load(o))
#define PI2(o) int2(params.Load2(o))
#define PF2(o) asfloat(params.Load2(o))
#define ADD(a, b) mad(a, opaqueOne, b)          // a sum by itself, in this order

static const float CURVE = 0.30103000998497009 * 0.36000001430511475;   // log2 -> log10, times 0.36
static const float UNCURVE = 3.3219280948873622 / 0.36000001430511475;
static const float LOW = 9.9999997473787516e-05, HIGH = 3.0;             // the curve's range
static const float EPS = 1.0000000133514320e-10;
// x colour r g, y the Gaussian's xy and colour b, z features 0 and 1, w feature 2; and the Gaussian's y^2 and x^2. (A multiple of 64
// slots: each lane fills one, and no conversion stands behind a condition of its lane)
#define SLOTS ((COLS * ROWS + 63u) & ~63u)
groupshared uint4 TEX[SLOTS];
groupshared uint GAUSS[SLOTS];

float2 up(float2 v) { return asfloat(asuint(v) + 0x1000u); }   // half a binary16 place
float3 up(float3 v) { return asfloat(asuint(v) + 0x1000u); }
uint pack2(float2 v) { v = up(v); return f32tof16(v.x) | (f32tof16(v.y) << 16); }
uint bits(float16_t2 v) { const uint16_t2 b = asuint16(v); return uint(b.x) | (uint(b.y) << 16); }
uint low(uint w) { return (w & 0xffffu) | (w << 16); }          // a word's low value in both halves
float3 curve3(float3 l) { return log2(max(1.0 + l, LOW)) * CURVE; }
float3 uncurve3(float3 y, float n)   // y * n, limited to [LOW, HIGH] -> L
{
    return exp2(clamp(y * (n * UNCURVE), LOW * UNCURVE, HIGH * UNCURVE)) - 1.0;
}
bool nan(float v) { return (asuint(v) & 0x7fffffffu) > 0x7f800000u; }

static float2 inv, middle;      // 1 / the picture's size, half of it (-1: no history)
static float inner;             // how far from the middle, in halves of the size, a point is inside for certain
static float3 exposure;
static float2 centre;           // the middle of the lane's upper pixel
static half total[2][6];        // their sums over the taps: the colour, the features
static float2 weights;
static float2 step_y;           // a texel's step down, and where the first one is
static float ratio;             // the history's exposure to this frame's

// PHASES, 513 rows: for each 1 / 512 of a texel the outer weight, the merged
// one, the other outer weight and the merged tap's place, a whole 1 / 256 of a texel, for which the weights are corrected.
// In a buffer, not a table of constants in here: the driver reads that a word at a time, 64 loads for 16, and works its address out in the
// middle of the code, where it overwrote the test for "no history" (post.dxil's first picture mixed with nothing: 36.6 dB for 50.8).
// The history at p (in pixels), times w. Catmull-Rom with the middle taps of both axes merged, without the four corners.
float3 history(float2 p, float w, float3 cur)
{
    const float2 q = floor(p - 0.5) + 0.5;
    const uint2 row = 16u * uint2(mad(saturate(p - q), 512.0, 0.5));   // (a motion that is not a number: the first texel)
    const float4 tx = asfloat(PHASES.Load4(row.x)), ty = asfloat(PHASES.Load4(row.y));
    const float2 w0 = float2(tx.x, ty.x), wm = float2(tx.y, ty.y), w3 = float2(tx.z, ty.z);     // (their sum is 1)
    const float2 at = (q + float2(tx.w, ty.w)) * inv, a0 = mad(q, inv, -inv), a3 = mad(q, inv, 2.0 * inv);
    const float n = w / mad(wm.y, -wm.x, wm.x + wm.y);      // the five weights' sum
    const float nx = n * wm.y, ny = n * wm.x;
    float3 r = float3(HIST.SampleLevel(sHIST, at, 0.0).rgb) * (nx * wm.x);
    r = mad(float3(HIST.SampleLevel(sHIST, float2(a0.x, at.y), 0.0).rgb), nx * w0.x, r);
    r = mad(float3(HIST.SampleLevel(sHIST, float2(at.x, a0.y), 0.0).rgb), ny * w0.y, r);
    r = mad(float3(HIST.SampleLevel(sHIST, float2(at.x, a3.y), 0.0).rgb), ny * w3.y, r);
    r = mad(float3(HIST.SampleLevel(sHIST, float2(a3.x, at.y), 0.0).rgb), nx * w3.x, r);
    // outside the picture the picture itself, at the history's exposure; first a cheap test that a wave well inside passes
    const float2 from = mad(p, 2.0 * inv, -1.0);
    [branch] if (WaveActiveAnyTrue(!(max(abs(from.x), abs(from.y)) <= inner)))
    {
        const float2 far = abs(p - middle) - middle;
        [branch] if (max(far.x, far.y) > 0.0) r = log2(max(mad(cur, exposure.y * exposure.z, 1.0), LOW)) * (CURVE * w);
    }
    return r;
}

// A block's place in the pictures and its lane's: the pixel, the texel and the coordinate across
struct Place { int2 px; uint rgAt, bAt, pitch; int2 org, end, tile, size, last; int atX; float uvX, invY; };
// One of the lane's two pixels, r = 0 the upper one: returns its new history (L)
float3 pixel(const bool edge, const Place at_, const uint r)
{
    const float2 p = float2(centre.x, r == 0u ? centre.y : ADD(centre.y, 1.0));
    float y = mad(p.y, step_y.x, step_y.y);
    const float2 uv = float2(at_.uvX, place21(y * at_.invY.xx).x);
    if (edge) y = clamp(y, 0.0, float(at_.last.y));     // (the jitter can leave the image)
    const int3 at = int3(at_.atX, int(y), 0);
    const float n = 1.0 / max(weights[r], EPS);
    const float3 cur = uncurve3(float3(total[r][0], total[r][1], total[r][2]), n);
    // what the network keeps of the history and of its difference to the picture
    const float a = saturate(PF(128) * float(total[r][3]));
    float2 m = float2(total[r][4], total[r][5]) * n;
    m = mad(a, 1.0 - m, m);
    const float4 mvw = MVW.SampleLevel(sMVW, uv, 0.0);
    const float16_t4 m03 = MV03.Load(at);
    // the candidates in the order of their weights, a vector's two halves in a word, which a choice takes in one instruction
    float w[4] = {mvw.x, mvw.y, mvw.z, mvw.w};
    uint mv[4] = {bits(m03.xy), bits(MV1.SampleLevel(sMV1, uv, 0.0).xy), bits(MV2.Load(at).xy), bits(m03.zw)};
#define ORDER(a, b, TOP, LESS) { const bool less = w[a] < w[b]; const float top = TOP(max(w[a], w[b])), rest = LESS(min(w[a], w[b])); \
        const uint v = select(less, mv[b], mv[a]); mv[b] = select(less, mv[a], mv[b]); mv[a] = v; w[a] = top; w[b] = rest; }
    ORDER(0, 1, , ) ORDER(2, 3, , ) ORDER(0, 2, saturate, ) ORDER(1, 3, , saturate) ORDER(1, 2, saturate, saturate)
#define PLACE(k) mad(unhalf(mv[k]), opaqueOne, p)
    const float wn = 1.0 / max(w[0] + w[1] + w[2] + w[3], EPS);
    float done = w[0] * wn;
    float3 h = history(PLACE(0), done, cur);
    [branch] if (done < 0.9)
    {
        h += history(PLACE(1), w[1] * wn, cur);
        done += w[1] * wn;
        [branch] if (done < 0.9)
        {
            h += history(PLACE(2), w[2] * wn, cur);
            done += w[2] * wn;
            [branch] if (done < 0.9)
            {
                h += history(PLACE(3), w[3] * wn, cur);
                done += w[3] * wn;
            }
        }
    }
    float3 old = uncurve3(h, 1.0 / done) * ratio;
    const float all_ = old.x + old.y + old.z + m.x + m.y;
    [branch] if (WaveActiveAnyTrue(!(abs(all_) < asfloat(0x7f800000u))))
    {
        const bool bad = nan(all_);     // then the picture alone
        old = bad ? cur : old;
        m = bad ? 1.0 : m;
    }
    const float3 d = cur - old, out1 = mad(d, m.x, old), out2 = mad(d, m.y, old);
    HIST_OUT[at_.px + int2(0, r)] = float4(up(curve3(out1)), 0.0);
    [branch] if (!edge || all(at_.px + int2(0, r) - at_.org < at_.tile))
    {
        const float3 o = up(curve3(out2));
        arena.Store(at_.rgAt + 4u * at_.pitch * r, f32tof16(o.x) | (f32tof16(o.y) << 16));
        arena.Store<uint16_t>(at_.bAt + 2u * at_.pitch * r, uint16_t(f32tof16(o.z)));
    }
    return out1;
}
// Both, and the half size history: the mean of 2 x 2 pixels of the new one
void pixels(const bool edge, const Place p)
{
    float3 sum = 0.0;
    float cnt = edge ? 0.0 : 4.0;
    [branch] if (!edge || all(p.px < p.end)) { sum = pixel(edge, p, 0u); if (edge) cnt = 1.0; }
    HOLD()      // (or the driver asks for the second pixel's reads while it works out the first one: registers, which cost waves)
    [branch] if (!edge || all(p.px + int2(0, 1) < p.end)) { sum += pixel(edge, p, 1u); if (edge) cnt += 1.0; }
    sum += QuadReadAcrossX(sum);
    if (edge) cnt += QuadReadAcrossX(cnt);
    [branch] if ((p.px.x & 1) == 0 && (!edge || (cnt > 0.0 && all((p.px >> 1) < ((p.size + 1) >> 1)))))
        HALF_OUT[p.px >> 1] = float4(CODE10(curve3(sum / cnt), 0.40816324949264526) * (1.0 / 1023.0), 1.0);
}

[WaveSize(64)]
[numthreads(256, 1, 1)]
void d4r_entry(uint3 groupId : SV_GroupID, uint id : SV_GroupIndex)
{
    lanes(groupId.xy);
#if ROWS_FLOW
    groupId.y += turn.row;
#endif
    const int2 org = PI2(176), group = int2(groupId.xy) * int2(16, 32), inSize = PI2(168);
    const float2 step_ = PF2(132), jit = PF2(140), invIn = PF2(200);
    const int2 first = int2(step_ * float2(org + group)) - 2;   // the window's first texel
    const uint picture = PU(0), pitch = PU(8);
    const float lane_ = float(id);
    // the tile's texels. Rows, columns and positions in f32, whose instructions take half as long as integer ones
    const bool within = all(first >= 0) && all(first + int2(COLS, ROWS + 1u) <= inSize) && all(abs(jit) <= 1.0);
    [unroll] for (uint part = 0u; part < (SLOTS + 255u) / 256u; ++part)
    {
        [branch] if (part == 0u || WaveReadLaneFirst(id) < SLOTS - 256u)
        {
            const float before = float(256u * part), row = floor(mad(lane_, 1.0 / float(COLS), (before + 0.5) / float(COLS)));
            float2 t = float2(mad(row, -float(COLS), lane_) + (float(first.x) + before), row + float(first.y));
            [branch] if (!within) t = clamp(t, 0.0, float2(inSize - 1));
            const int2 at = int2(t);
            const uint2 c_ = arena.Load2(picture + 8u * (uint(uint16_t(at.y)) * uint(uint16_t(pitch)) + uint(at.x)));
            const float16_t4 f = FEAT.Load(int3(at, 0)), k = KERNEL.Load(int3(at, 0));     // (the Gaussian's factors as in M's filter, front_x64.hlsl)
            const float3 c = log2(max(mad(float3(unhalf(c_.x), f16tof32(c_.y)), 100.0, 1.0), LOW)) * CURVE;
            TEX[id + 256u * part] = uint4(pack2(c.xy), pack2(float2(float(k.z) * -1.44265, c.z)), bits(f.xy), bits(f.zw));
            GAUSS[id + 256u * part] = pack2(float2(k.yx) * -0.721325);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    const float2 corner = float2(org + group);
    const float lineF = floor(lane_ * (1.0 / 16.0));        // the lane's pair of rows
    centre = float2(mad(lineF, -16.0, lane_) + (corner.x + 0.5), mad(lineF, 2.0, corner.y + 0.5));
    const float3 s = mad(float3(centre, mad(lineF, 2.0, corner.y + 1.5)), step_.xyy, jit.xyy), b = floor(s - 0.5);      // both pixels in the input image
    const uint tex0 = uint(mad(b.y, float(COLS), b.x) + float(int(COLS) * (-1 - first.y) - 1 - first.x));
    // The Gaussian in binary16, each operation rounded (AGS's element-wise operations on two values at a time: the driver neither adds
    // up the constants nor leaves a rounding out); a word holds both pixels. The lower one uses the upper one's rows, its distance
    // rounded from its own nearest row
    const uint ONE = 0x3C00u, MINUS = 0xBC00u;
    const uint2 d0 = h4(float4(ADD(0.5 - s, b), 0.0));
    const uint dx0 = low(d0.x), dy0 = (d0.x >> 16) | (add16(uint2(low(d0.y), 0u), uint2(b.z != b.y ? MINUS : 0u, 0u)).x << 16);
    const uint2 dx13 = add16(uint2(dx0, dx0), uint2(MINUS * 0x10001u, ONE * 0x10001u)), dy13 = add16(uint2(dy0, dy0), uint2(MINUS * 0x10001u, ONE * 0x10001u));
    const uint2 d4 = add16(uint2(dx0, dy0), uint2(0x40004000u, 0x40004000u));
    const uint dx[4] = {dx13.x, dx0, dx13.y, d4.x}, dy[4] = {dy13.x, dy0, dy13.y, d4.y};
    uint sum_[2][6] = {{0u, 0u, 0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u, 0u, 0u}};     // of a pixel: the colour, the features
    weights = 0.0;
    [unroll] for (uint i = 0u; i < 4u; ++i)
    {
        const uint dxx = mul16(uint2(dx[i], 0u), uint2(dx[i], 0u)).x;
        [unroll] for (uint j = 0u; j < 4u; ++j)
        {
            const uint t = tex0 + (COLS * j + i);
            const uint4 v = TEX[t];
            const uint g = GAUSS[t];
            const uint xx = low(mulr16(uint2(dxx, 0u), uint2(g >> 16, 0u)).x);
            const uint2 q = mulr16(uint2(dy[j], dx[i]), uint2(dy[j], dy[j]));
            const uint e = add16(mul16(uint2(q.y, 0u), uint2(low(v.y), 0u)), add16(mul16(uint2(q.x, 0u), uint2(low(g), 0u)), uint2(xx, 0u))).x;
            const float2 w = exp2(f32(uint2(e, 0u)).xy);
            const uint h = pack2(w);
            weights += w;
            const uint of[6] = {v.x, v.x >> 16, v.y >> 16, v.z, v.z >> 16, v.w};
            if (i + j < 6u) FOR(r, 2) FOR(c, 6) sum_[r][c] = low(add16(mul16(uint2(r == 0u ? h : h >> 16, 0u), uint2(of[c], 0u)), uint2(sum_[r][c], 0u)).x);
            else
            {
                // the last ones in the language's own operations: where a result leaves the block the driver splits AGS's into a product and a sum
                const half2 last = halves(h ^ (opaqueZero * 0x10001u));
                FOR(r, 2) FOR(c, 6) total[r][c] = mad(last[r], halves(of[c]).x, halves(sum_[r][c]).x);
            }
        }
    }

    const bool reset = (PU(208) & 0xffu) != 0u;
    const int2 size = PI2(148);
    inv = PF2(160); middle = reset ? -1.0 : 0.5 * float2(size); inner = reset ? -1.0 : 0.9999;
    exposure = WaveReadLaneFirst(asfloat(expo.Load3(0))); ratio = exposure.x / exposure.y;
    // the places again, which the sums need not hold: from the upper pixel's middle, with a step that the driver does not know to be the same
    step_y = float2(asfloat(asuint(step_.y) | opaqueZero), jit.y);
    const float x = mad(centre.x, asfloat(asuint(step_.x) | opaqueZero), jit.x);
    const int2 to = org + group + int2(16, 32);
    Place p;
    p.px = int2(centre.xy); p.size = size; p.org = org; p.end = min(size, PI2(184)); p.tile = PI2(192); p.pitch = uint(p.tile.x); p.last = inSize - 1;
    p.uvX = place21(x * invIn.xx).x; p.invY = invIn.y; p.atX = int(x);
    const uint base = uint(p.tile.x * org.y + org.x), place = uint(uint16_t(p.px.y)) * uint(uint16_t(p.pitch)) + uint(p.px.x);
    p.rgAt = PU(104) - 4u * base + 4u * place; p.bAt = PU(112) - 2u * base + 2u * place;
    // only blocks at a side test their pixels: code of their own, without which a condition of every lane would cost copies
    [branch] if (or(or(any(to > p.end), any(group + int2(16, 32) > p.tile)), !within)) { p.atX = clamp(p.atX, 0, p.last.x); pixels(true, p); }
    else pixels(false, p);
#if ROWS_FLOW
    rowSignal(groupId.y, id);
#endif
}
