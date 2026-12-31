// The output image of preset M's and L's downsample on D3D12 (down_m64.hlsl, down_x64.hlsl)
#if OUTPUT_E5B9G9R9
RWTexture2D<uint> outImg : register(u2);        // copied raw into the R9G9B9E5 output (runtime_m_d3d12.cpp)
// ../output_store.glsl: rounded to nearest; NaN and negative values store zero, overflow the maximum
uint finalOutputValue(float4 value, float last)
{
    const float3 c = min(max(value.rgb, 0.0), float(511u << 16u));
    const float top = max(c.r, max(c.g, c.b));
    const int floorLog2 = top > 0.0 ? int((asuint(top) >> 23u) & 255u) - 127 : -127;
    int e = max(-16, floorLog2) + 16;
    float scale = asfloat(uint(9 + 15 - e + 127) << 23);
    if (uint(floor(top * scale + 0.5)) == 512u) { e += 1; scale *= 0.5; }
    const uint3 m = uint3(floor(c * scale + 0.5));
    return m.r | (m.g << 9u) | (m.b << 18u) | (uint(e) << 27u);
}
#else       // (rgba16f: the driver's store truncates, as the exact set's does)
RWTexture2D<float4> outImg : register(u2);
float4 finalOutputValue(float4 value, float last) { return float4(outputCode(value.rgb, last), value.a); }
#endif
