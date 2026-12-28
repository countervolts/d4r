# Kernel_BlendCandidatesFused of DLSS-G 310.9.16: the translation with packed stores (layout and reasons: pipe_packed.py)
import re
HASH = '76f335da5674c1f1b2f664b6ebcbc93b4ec1c73c30b54c8c316a93a91b5c1e66'
ENTRY = 'Kernel_BlendCandidatesFused'

# the two candidate stores, next to each other, and the mask store
STORE = re.compile(r'( *)nvx_sust_p\((r_\w+), (int\(r_\w+\)), (int\(r_\w+\)), uvec4\(((?:floatBitsToUint\(r_\w+\)(?:, )?){4})\)\);\n')
MASK = re.compile(r'( *)nvx_sust_p\((r_\w+), (int\(r_\w+\)), (int\(r_\w+\)), uvec4\(floatBitsToUint\((r_\w+)\), 0u, 0u, 0x3f800000u\)\);\n')


def patch(src):
    m = list(STORE.finditer(src))
    if len(m) != 2 or m[0].end() != m[1].start() or m[0].group(3, 4) != m[1].group(3, 4) or 'void main() {' not in src:
        return None
    ind, first, x, y = m[0].group(1, 2, 3, 4)
    second = m[1].group(2)
    a, b = (re.findall(r'floatBitsToUint\(r_\w+\)', q.group(5)) for q in m)
    new = ('%snvx_sust_p(%s, %s, %s, uvec4(%s, %s, %s, %s));\n' % (ind, first, x, y, a[0], a[1], a[2], b[0]) +
           '%suvec2 pack_ = uvec2(%s, %s), right_ = subgroupShuffleXor(pack_, 1u);   // lane bit 0 is x bit 0\n' % (ind, b[1], b[2]) +
           '%sif ((%s & 1) == 0)\n%s    nvx_sust_p(%s, %s >> 1, %s, uvec4(pack_, right_));\n' % (ind, x, ind, second, x, y))
    src = src[:m[0].start()] + new + src[m[1].end():]
    k = list(MASK.finditer(src))
    if len(k) != 1 or k[0].group(3, 4) != (x, y):
        return None
    ind, img, x, y, flag = k[0].groups()
    new = ('%suint flags_ = subgroupBallot(%s > 0.0).x;                         // lane order is Morton order in 8x4 pixels\n' % (ind, flag) +
           '%sif (gl_SubgroupInvocationID == 0u)                                  // their first pixel: inside when any is\n' % ind +
           '%s    for (int k_ = 0; k_ < 4; k_++)\n' % ind +
           '%s        nvx_sust_p(%s, (%s >> 3) * 4 + k_, %s >> 2, uvec4(floatBitsToUint(float((flags_ >> (8 * k_)) & 255u) / 255.0), 0u, 0u, 0x3f800000u));\n' % (ind, img, x, y))
    return src[:k[0].start()] + new + src[k[0].end():]
