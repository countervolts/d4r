"""D4R_RR_G10_LEAN=1 (compile_rr2.py): fewer instructions in preset F's translated output pass (ptx2rr.py's
post.generated.comp, --unguarded), for RDNA2.

lean_post(text) returns the shader with
  - clamps, which PTX writes as a comparison and a select, as min and max;
  - log2 without the flush of denormal inputs around it;
  - the history filter's weights in binary16: exp2 of the binary16 exponent, summed in binary16.
Every edit checks the statements it replaces and counts them, so another DLL's kernel stops the build instead of
giving a shader nobody has looked at. The text is model data made from the user's DLL: do not commit it.
"""
import re

FLOOR = 'uintBitsToFloat(0x38D1B717u)'   # 1e-4
TAPS = 16                                # filter weight pairs


def _clamps(lines):
    """x' = x >= c ? c : x -> min(x, c), then y = x <= c ? c : x' -> max(x', c)"""
    test, clamped = {}, {}
    for i, line in enumerate(lines):
        if m := re.fullmatch(r'\s*(p\d+) = \((f\d+) (<=|>=) (.+?)\);', line):
            test[m[1]] = m[2], m[3], m[4]
        elif m := re.fullmatch(r'(\s*)(f\d+) = (p\d+) \? (.+?) : (f\d+);', line):
            x, op, bound = test.get(m[3], (None, None, None))
            if op == '>=' and m[5] == x and m[4] == bound:
                lines[i] = f'{m[1]}{m[2]} = min({x}, {bound});'
                clamped[m[2]] = x
            elif op == '<=' and m[4] == bound and clamped.get(m[5]) == x:
                lines[i] = f'{m[1]}{m[2]} = max({m[5]}, {bound});'
            elif op == '<=' and m[4] == bound == FLOOR:
                raise SystemExit(f'rr_lean_post: a floor of another form: {line.strip()}')
    return lines


def _weights(lines):
    start = next(i for i, line in enumerate(lines) if line.startswith('void main'))
    value = {}
    for line in lines[start:]:
        if m := re.fullmatch(r'\s*((?:f|l|r)\d+(?:_low|_high)?) = (.*);', line):
            value.setdefault(m[1], m[2])
    out, taps, sums = [], 0, 0
    for i, line in enumerate(lines):
        m = re.fullmatch(r'\s*(r\d+) = f16vec2\(float16_t\((f\d+)\), float16_t\(f\d+\)\);', line)
        if m and i > start and value.get(m[2], '').startswith('exp2('):
            # the pair of exponents was widened from binary16 halves: take them from there
            half = re.fullmatch(r'float\((l\d+)_low\)', value[value[m[2]][5:-1]])[1]
            line = f'    {m[1]} = exp2({value[half + "_low"].split(".")[0]}); wsum_ += {m[1]};'
            taps += 1
        elif i > start and (m := re.fullmatch(r'\s*f(24|25) = f\d+ \+ f\d+;', line)):
            line = f'    f{m[1]} = float(wsum_.{"x" if m[1] == "24" else "y"});'
            sums += 1
        out.append(line)
        if i == start + 1:
            out.append('    f16vec2 wsum_ = f16vec2(0.0hf);')
    if (taps, sums) != (TAPS, 2):
        raise SystemExit(f'rr_lean_post: {taps} filter weights and {sums} sums, expected {TAPS} and 2')
    return out


def lean_post(text):
    text, n = re.subn(r'(float lg2_ftz\(float x\) \{).*?\}', r'\1 return log2(x); }', text, flags=re.S)
    if n != 1:
        raise SystemExit('rr_lean_post: no lg2_ftz')
    return '\n'.join(_weights(_clamps(text.split('\n'))))
