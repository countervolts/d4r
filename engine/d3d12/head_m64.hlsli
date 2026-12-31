// ../head64.glsl for D3D12: what the expansion stage (front_m64.hlsl) leaves a render pixel for the reconstruction
// (post_m64.hlsl) in the gate and mix images.
#define STORE_HEAD(at, gates, mix2, rootDev, rho01) \
    gateOut[at] = UNORM8(float4(gates, (mix2).x)); mixOut[at] = float4(UNORM8((mix2).y), rootDev, rho01);
// variances xx, yy and covariance xy
float3 headCov(float4 mixTexel, float sigma)
{
    const float2 d = sigma * mixTexel.yz * mixTexel.yz;
    return float3(d * d, d.x * d.y * mad(mixTexel.w, 2.0, -1.0));
}
