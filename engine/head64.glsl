// What the expansion stages (front_m64.comp, layer_m64.comp KIND 4) leave a render pixel for the reconstruction
// (post_m64.comp), in the fast set: eight values in the gate and mix images, 8 bytes where the exact set takes 16 with
// the covariance's binary16 image; both stages are bound by memory. The third mix weight is what the first two leave of
// 1. The covariance is kept as the square roots of its two deviations over sigma (a step of 1/255 there is 1% of a
// variance at the middle of the range) and its correlation, 0..1 for -1..1.
#define STORE_HEAD(at, gates, mix2, rootDev, rho01) \
    imageStore(gateOut, at, vec4(gates, (mix2).x)); imageStore(mixOut, at, vec4((mix2).y, rootDev, rho01));
// variances xx, yy and covariance xy
vec3 headCov(vec4 mixTexel, float sigma)
{
    const vec2 d = sigma * mixTexel.yz * mixTexel.yz;
    return vec3(d * d, d.x * d.y * fma(mixTexel.w, 2.0, -1.0));
}
