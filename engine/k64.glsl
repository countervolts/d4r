// layer_k64.comp and layer_k64_split.comp: a 64-lane wave's cooperative matrices, and preset K's arithmetic on them
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define FOR(i, n) [[unroll]] for (uint i = 0u; i < uint(n); ++i)
#define EL(i) [[unroll]] for (int i = 0; i < 4; ++i)
#define WAVE_SYNC subgroupMemoryBarrierShared();
const uint UC = uint(C), NT = uint(C) / 16u;

// A lane's elements of a 16x16 matrix on gfx12 (radv_nir_lower_cooperative_matrix.c): rows cb ... cb + 3 of column col for
// an accumulator and a B operand, columns cb ... cb + 3 of row col for an A operand
uint col, cb;
MA tileA(f16vec4 v) { MA a; EL(i) a[i] = v[i]; return a; }
MB tileB(f16vec4 v) { MB b; EL(i) b[i] = v[i]; return b; }
MA asA(MB b) { MA a; EL(i) a[i] = b[i]; return a; }   // the transposed matrix: the same elements per lane
MB asB(MA a) { MB b; EL(i) b[i] = a[i]; return b; }
f16vec4 half4(ACC a) { f16vec4 v; EL(i) v[i] = float16_t(a[i]); return v; }
ACC acc4(f16vec4 v) { ACC a; EL(i) a[i] = float(v[i]); return a; }
ACC bias(uint off, uint t) { return acc4(wb.w[(off + cb) / 4u + 4u * t]); }   // tile t of a vector
// A K x N weight matrix's tile (kt, nt), transposed: rows are output channels. RW: the lane's place in any of its tiles;
// the tile's constant offset is added last, so that it becomes the load's immediate field
#define RW(off, n) (((off) + cb) / 4u + col * ((n) / 4u))
#define TW(rw, n, kt, nt) wb.w[(rw) + ((kt) * 4u * (n) + (nt) * 4u)]
#define PROD(acc, a0, b0, a1, b1) { (acc) = coopMatMulAdd((a0), (b0), (acc)); (acc) = coopMatMulAdd((a1), (b1), (acc)); }

int mirror(int v, int n) { v = abs(v); return min(v, 2 * n - 2 - v); }
int tdiv2(int v) { return v < 0 ? -((-v) / 2) : v / 2; }
// (f32 throughout: the scores come out of their products as f32)
vec4 softmax_exp(vec4 s)
{
    const vec4 t = clamp(s, vec4(-21.640625), vec4(21.640625));
    return exp2(fma(t, fma(t * t, vec4(-0.00071191788), vec4(1.0)), vec4(-5.05078125)));
}
// x (0.5 + c (0.41216981 - 0.08108133 |c|)) with c = x clamped to [-2, 2], one operation shorter: beyond 2 the factor's own
// limits, 0 and 1, take the clamp's place, once the slope stops falling where the unclamped factor turns back (|x| = 2.54).
// (to a few 1e-5 of x)
MB gelu(ACC h)
{
    MB b;
    EL(i) {
        const float x = h[i], k = max(fma(-abs(x), 0.08108133, 0.41216981), 0.2060849);
        b[i] = float16_t(x * clamp(fma(x, k, 0.5), 0.0, 1.0));
    }
    return b;
}
// the sum over a 16x16 matrix's rows of this lane's column: the lanes 16 and 32 apart hold the other rows
float colSum(vec4 v)
{
    float s = v.x + v.y + v.z + v.w;
    s += subgroupShuffleXor(s, 32u);
    return s + subgroupShuffleXor(s, 16u);
}
