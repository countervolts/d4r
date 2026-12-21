"""Lower translated F pixel work without changing bindings or dispatch geometry.

The split gather, hybrid enc0/dec0_1, and reconstruction passes share generated
bitcast, binary16-packing and FP8-encoding idioms. Proof-gated rewrites remove
round trips, redundant masks and duplicate shared reads, and combine adjacent
halfword buffer accesses at their original two-byte alignment.
Texture.Load supplies the zero border natively, avoiding redundant bounds tests.

Native float tanh replaces the FP64 OCML emulation. This is deliberately
approximate: F prioritizes throughput rather than bit-identical arithmetic.
The codec and memory rewrites preserve values, saturation and NaN handling;
divergent pixel work never uses the driver's unsafe AGS conversion lowering.
"""

import math
import os
import re
import struct

__all__ = ['optimize']


# --------------------------------------------------------------------------- scanners

_PAIRS = {'(': ')', '[': ']', '{': '}'}
_CALL = re.compile(r'([A-Za-z_]\w*)\s*\(')


def _skip(source, i):
    """First index at or after i that is not whitespace or a comment."""
    n = len(source)
    while i < n:
        c = source[i]
        if c in ' \t\r\n':
            i += 1
        elif source.startswith('//', i):
            j = source.find('\n', i)
            i = n if j < 0 else j + 1
        elif source.startswith('/*', i):
            j = source.find('*/', i + 2)
            i = n if j < 0 else j + 2
        else:
            break
    return i


def _match(source, i):
    """Index of the bracket closing the one at i (same bracket type)."""
    opening = source[i]
    if opening not in _PAIRS:
        raise ValueError('not an opening bracket: ' + opening)
    closing = _PAIRS[opening]
    depth = 0
    j = i
    n = len(source)
    while j < n:
        if source.startswith('//', j):
            k = source.find('\n', j)
            j = n if k < 0 else k
            continue
        if source.startswith('/*', j):
            k = source.find('*/', j + 2)
            j = n if k < 0 else k + 2
            continue
        c = source[j]
        if c == opening:
            depth += 1
        elif c == closing:
            depth -= 1
            if depth == 0:
                return j
        elif c in '"\'':
            quote = c
            j += 1
            while j < n and source[j] != quote:
                j += 2 if source[j] == '\\' else 1
        j += 1
    raise ValueError('unbalanced ' + opening)


def _calls(source, names):
    """(name, start, open) for every call of one of names, nested ones included."""
    pos = 0
    while True:
        m = _CALL.search(source, pos)
        if not m:
            return
        pos = m.end()
        if m.group(1) not in names:
            continue
        at = m.end() - 1
        if source[at] != '(':
            continue
        yield m.group(1), m.start(), at


def _arguments(text):
    """Split call arguments on top-level commas."""
    result = []
    depth = 0
    start = 0
    for i, c in enumerate(text):
        if c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
        elif c == ',' and depth == 0:
            result.append(text[start:i])
            start = i + 1
    result.append(text[start:])
    return result


def _sole_call(expr):
    """(name, argument, rest) when expr starts with exactly one call."""
    i = _skip(expr, 0)
    m = _CALL.match(expr, i)
    if not m:
        return None
    op = m.end() - 1
    close = _match(expr, op)
    return m.group(1), expr[op + 1:close], expr[close + 1:]


def _strip_parens(expr):
    e = expr.strip()
    while e.startswith('(') and _match(e, 0) == len(e) - 1:
        e = e[1:-1].strip()
    return e


def _apply(source, edits):
    """Apply (start, end, replacement) edits, right to left.

    Edits nested inside another edit (an inner call of a rewritten outer call)
    are dropped: their span is no longer valid once the outer replacement has
    been inserted, and applying it would delete the text between the two stale
    offsets.  The outer replacement keeps the inner text, so the caller's
    fixpoint loop rewrites it on the next pass.
    """
    kept = []
    for start, end, text in sorted(edits, key=lambda e: (e[0], -(e[1] - e[0]))):
        if kept and start < kept[-1][1]:
            continue
        kept.append((start, end, text))
    for start, end, text in reversed(kept):
        source = source[:start] + text + source[end:]
    return source


def _replace_calls(source, name, rewrite):
    """Rewrite every call of name to fixpoint; rewrite(name, argument) -> text."""
    for _ in range(8):
        edits = []
        for call, start, op in _calls(source, (name,)):
            close = _match(source, op)
            arg = source[op + 1:close]
            text = rewrite(call, arg)
            if text is not None and text != source[start:close + 1]:
                edits.append((start, close + 1, text))
        if not edits:
            return source
        source = _apply(source, edits)
    return source


# --------------------------------------------------------------------------- bit casts

_BITCAST_INVERSE = {'uintBitsToFloat': 'floatBitsToUint', 'intBitsToFloat': 'floatBitsToInt',
                    'floatBitsToUint': 'uintBitsToFloat', 'floatBitsToInt': 'intBitsToFloat'}


def _bitcast(source):
    """`uintBitsToFloat(floatBitsToUint(x))` (optionally `| 0u`) is x."""
    def rewrite(name, arg):
        call = _sole_call(arg)
        if not call or call[0] != _BITCAST_INVERSE.get(name):
            return None
        if not re.fullmatch(r'(?:\s*\|\s*0u?)*\s*', call[2]):
            return None
        return '(' + call[1] + ')'

    for _ in range(4):
        before = source
        for name in _BITCAST_INVERSE:
            source = _replace_calls(source, name, rewrite)
        if source == before:
            break
    return source


# --------------------------------------------------------------------------- half round trips

def _half_roundtrips(source):
    """`H(HU(x))`, with the identity masks the generated code adds, is x.

    `H(u)` is `asfloat16(uint16_t(u))`, `HU(h)` is `uint(asuint16(h))`: the
    pair reinterprets the binary16 and returns it unchanged.  This keeps NaN
    payloads and subnormals exactly.
    """
    def rewrite(name, arg):
        if name != 'H':
            return None
        call = _sole_call(arg)
        if not call or call[0] != 'HU' or call[2].strip():
            return None
        return '(' + call[1] + ')'

    # `| 0u` and `& 0xffffu` around HU's result are inside H's argument here,
    # so drop them from the argument before matching the sole call.
    def clean(source):
        edits = []
        for _, start, op in _calls(source, ('H',)):
            close = _match(source, op)
            arg = source[op + 1:close].strip()
            m = re.fullmatch(r'HU\(\s*(.*?)\s*\)\s*(?:(?:\|\s*0u|&\s*0x[fF]{4}u)\s*)*', arg, re.S)
            if not m:
                continue
            # balanced check: HU's argument must end where the regex says
            call = _sole_call(arg)
            if not call or call[0] != 'HU' or call[2].strip() and not re.fullmatch(
                    r'(?:\s*(?:\|\s*0u|&\s*0x[fF]{4}u))*\s*', call[2]):
                continue
            edits.append((start, close + 1, '(' + call[1] + ')'))
        return _apply(source, edits)

    for _ in range(4):
        before = source
        source = clean(source)
        source = _replace_calls(source, 'H', rewrite)
        if source == before:
            break
    return source


# --------------------------------------------------------------------------- FP8 encode

_CODEC_BODY = re.compile(
    r'(uint\s+h2e4m3_hw\s*\(\s*float16_t\s+h\s*,\s*bool\s+relu\s*\)\s*\{)'
    r'(?:(?!\n\}).)*?floate4m3BitsToUintEXT(?:(?!\n\}).)*?(\n\})', re.S)

_CODEC_HEAD = '''uint h2e4m3_hw(float16_t h, bool relu)
{
    if (isnan(h)) return 0x7fu;
    if (relu) h = h > float16_t(0.0) ? h : float16_t(0.0);
    return rrCode(float(h));
'''


def _codec(source):
    """Strength-reduce the generated scalar FP8 activation encode.

    `floate4m3BitsToUintEXT(floate4m3_t(x))` is `rrCode(rrQuant(x))`.  rrQuant
    returns the value rrCode(x) decodes to; rrCode of that is the identical
    code, so rrQuant's round/subnormal half is dead.  rrCode saturates at 448
    and maps NaN to 127, so for the non-NaN inputs the function has already
    filtered, the f16 clamp before the encode adds nothing.  The explicit
    `isnan` return keeps the unsigned 0x7f that rrCode's sign copy would turn
    into 0xff for a negative NaN.
    """
    def rewrite(name, arg):
        call = _sole_call(arg)
        if not call or call[0] != 'floate4m3_t' or call[2].strip():
            return None
        return 'rrCode(' + call[1] + ')'

    match = _CODEC_BODY.search(source)
    if match:
        source = (source[:match.start()] + _CODEC_HEAD + match.group(2) +
                  source[match.end():])
    return _replace_calls(source, 'floate4m3BitsToUintEXT', rewrite)


_H2U_HELPER = 'uint rrH2U(vector<float16_t, 2> v) { return uint(asuint16(v.x)) | (uint(asuint16(v.y)) << 16u); }\n'
_E4_HELPERS = '''uint rrE4H(uint h)
{
    const uint a = h & 0x7fffu;
    return a > 0x7c00u ? 0x7fu : rrCode(float(asfloat16(uint16_t(h))));
}
uint rrE4x2(uint w) { return rrE4H(w & 0xffffu) | (rrE4H(w >> 16u) << 8u); }
'''

# rrE4x2 where the wave runs uniformly, on AMD's driver: one hardware conversion
# of both halves clamped to +-448 (lane-local, v_cvt_pk_fp8_f32) instead of two
# software codecs. The clamp takes an infinity to its own bound, as rrCode does,
# and a NaN to a bound, which the selects replace by 0x7f: every input keeps its
# code. vkd3d-proton's rrCode is already the hardware conversion; the macro keeps
# its preprocessed source unchanged.
_E4_UNIFORM = '''#if D4R_VKD3D
#define rrE4x2W rrE4x2
#else
uint rrE4x2W(uint w)
{
    const vector<float16_t, 2> v = clamp(vector<float16_t, 2>(asfloat16(uint16_t(w & 0xffffu)),
                                                              asfloat16(uint16_t(w >> 16u))),
                                         float16_t(-448.0), float16_t(448.0));
    const uint4 h = uint4(uint(asuint16(v.x)) | (uint(asuint16(v.y)) << 16), 0u, 0u, 0u);
    uint c = convert(MatrixAcc16, MatrixB8, 0, m16(h)).reg[0] & 0xffffu;
    c = (w & 0x7fffu) > 0x7c00u ? (c & 0xff00u) | 0x7fu : c;
    c = ((w >> 16u) & 0x7fffu) > 0x7c00u ? (c & 0x00ffu) | 0x7f00u : c;
    return c;
}
#endif
'''
_E4_UNIFORM4 = '''#if D4R_VKD3D
uint2 rrE4x2W4(uint4 w)
{
    return uint2(rrE4x2(w.x) | (rrE4x2(w.y) << 16u),
                 rrE4x2(w.z) | (rrE4x2(w.w) << 16u));
}
#else
uint2 rrE4x2W4(uint4 w)
{
    const vector<float16_t, 2> v0 = clamp(vector<float16_t, 2>(asfloat16(uint16_t(w.x & 0xffffu)),
                                                               asfloat16(uint16_t(w.x >> 16u))),
                                          float16_t(-448.0), float16_t(448.0));
    const vector<float16_t, 2> v1 = clamp(vector<float16_t, 2>(asfloat16(uint16_t(w.y & 0xffffu)),
                                                               asfloat16(uint16_t(w.y >> 16u))),
                                          float16_t(-448.0), float16_t(448.0));
    const vector<float16_t, 2> v2 = clamp(vector<float16_t, 2>(asfloat16(uint16_t(w.z & 0xffffu)),
                                                               asfloat16(uint16_t(w.z >> 16u))),
                                          float16_t(-448.0), float16_t(448.0));
    const vector<float16_t, 2> v3 = clamp(vector<float16_t, 2>(asfloat16(uint16_t(w.w & 0xffffu)),
                                                               asfloat16(uint16_t(w.w >> 16u))),
                                          float16_t(-448.0), float16_t(448.0));
    const uint4 h = uint4(uint(asuint16(v0.x)) | (uint(asuint16(v0.y)) << 16),
                          uint(asuint16(v1.x)) | (uint(asuint16(v1.y)) << 16),
                          uint(asuint16(v2.x)) | (uint(asuint16(v2.y)) << 16),
                          uint(asuint16(v3.x)) | (uint(asuint16(v3.y)) << 16));
    const uint r[8] = convert(MatrixAcc16, MatrixB8, 0, m16(h)).reg;
    uint2 c = uint2(r[0], r[1]);
    c.x = (w.x & 0x7fffu) > 0x7c00u ? (c.x & 0xffffff00u) | 0x0000007fu : c.x;
    c.x = ((w.x >> 16u) & 0x7fffu) > 0x7c00u ? (c.x & 0xffff00ffu) | 0x00007f00u : c.x;
    c.x = (w.y & 0x7fffu) > 0x7c00u ? (c.x & 0xff00ffffu) | 0x007f0000u : c.x;
    c.x = ((w.y >> 16u) & 0x7fffu) > 0x7c00u ? (c.x & 0x00ffffffu) | 0x7f000000u : c.x;
    c.y = (w.z & 0x7fffu) > 0x7c00u ? (c.y & 0xffffff00u) | 0x0000007fu : c.y;
    c.y = ((w.z >> 16u) & 0x7fffu) > 0x7c00u ? (c.y & 0xffff00ffu) | 0x00007f00u : c.y;
    c.y = (w.w & 0x7fffu) > 0x7c00u ? (c.y & 0xff00ffffu) | 0x007f0000u : c.y;
    c.y = ((w.w >> 16u) & 0x7fffu) > 0x7c00u ? (c.y & 0x00ffffffu) | 0x7f000000u : c.y;
    return c;
}
#endif
'''

_ENTRY = re.compile(r'(?m)^void main\(\)')
# the split stages' window test (rr/gen_rr2_enc0.py): workgroup and subgroup
# indices against a uniform bound, the same for every lane of a wave
_VALID_DEF = re.compile(r'const bool rr2_valid = ((?:gl_SubgroupID < \d+u && )?gl_WorkGroupID\.x < rr2_gx);')
_VALID_IF = re.compile(r'if\s*\(\s*rr2_valid\s*\)$')


def _uniform_flow(source, at):
    """Whether `at`, inside main, runs with every lane of its wave.

    Each block open between main's brace and `at` must be a bare scope or the
    wave-uniform `if (rr2_valid)`; any other if / else / loop body may be
    divergent, where the driver's lowering of an AGS conversion is unsafe.
    """
    entry = _ENTRY.search(source)
    if not entry or at < entry.end():
        return False
    valid = bool(_VALID_DEF.search(source, entry.end(), at))
    i = source.index('{', entry.end())
    stack = []
    j = i + 1
    while True:
        j = _skip(source, j)
        if j >= at:
            break
        c = source[j]
        if c == '{':
            head = source[max(i + 1, j - 200):j].rstrip()
            stack.append(head[-1:] in (';', '{', '}') or (valid and bool(_VALID_IF.search(head))))
        elif c == '}':
            if not stack:
                return False
            stack.pop()
        elif c in '"\'':
            return False
        j += 1
    return all(stack)


def _packed_encode(source):
    """`f16x2_to_e4m3x2(H2(w) | var, false)` encodes two halves via rrE4x2(W).

    H2 splits w into two binary16 values and the codec raises them to f32; the
    helper takes the stored half bits directly.  When passed a f16vec2 variable
    directly, rrH2U packs its two halves without upconverting to f32.  Same codes
    (NaN -> 0x7f, saturating round to nearest even). In wave-uniform flow it is
    rrE4x2W, the hardware conversion (_E4_UNIFORM).
    """
    edits = []
    for _, start, op in _calls(source, ('f16x2_to_e4m3x2',)):
        close = _match(source, op)
        args = _arguments(source[op + 1:close])
        if len(args) != 2 or args[1].strip() != 'false':
            continue
        arg0 = args[0].strip()
        call = _sole_call(arg0)
        if call and call[0] == 'H2' and not call[2].strip():
            word = _arguments(call[1])
            if len(word) != 1 or not re.fullmatch(r'\s*[A-Za-z_]\w*\s*', word[0]):
                continue
            enc_arg = word[0].strip()
        elif re.fullmatch(r'[A-Za-z_]\w*', arg0):
            enc_arg = 'rrH2U(' + arg0 + ')'
        else:
            continue
        name = 'rrE4x2W' if _uniform_flow(source, start) else 'rrE4x2'
        edits.append((start, close + 1, name + '(' + enc_arg + ')'))
    if edits:
        source = _apply(source, edits)
    uniform = any(e[2].startswith('rrE4x2W(') for e in edits)
    need_h2u = 'rrH2U(' in source and 'uint rrH2U(' not in source
    need_e4 = edits and 'uint rrE4H(' not in source
    need_e4w = uniform and 'uint rrE4x2W(' not in source
    inject = ((_H2U_HELPER if need_h2u else '') +
              (_E4_HELPERS if need_e4 else '') +
              (_E4_UNIFORM if need_e4w else ''))
    if not inject:
        return source
    if re.search(r'(?m)^void main\(\)', source):
        at = re.search(r'(?m)^void main\(\)', source).start()
    else:
        at = source.find('#include "rr_wmma.hlsli"')
        at = source.find('\n', at) + 1
    return source[:at] + inject + source[at:]


_E4W_STMT = re.compile(
    r'^(\s*)([A-Za-z_]\w*)\s*=\s*(?:\(\s*)?(rrE4x2W\(([^;{}]+?)\))'
    r'(?:\s*&\s*0x[fF]{4}u)?(?:\s*\))?\s*;\s*$'
)
_E4W_ZERO = re.compile(r'^(\s*)([A-Za-z_]\w*)\s*=\s*0u?\s*;\s*$')
_E4W_PACK = re.compile(
    r'^(\s*)([A-Za-z_]\w*)\s*=\s*(?:uint\(\s*)?\(\s*([A-Za-z_]\w*)\s*\)\s*\|\s*'
    r'\(\s*([A-Za-z_]\w*)\s*<<\s*16u?\s*\)\s*(?:\)\s*)?;\s*$'
)
_ZERO_ASSIGN = re.compile(
    r'(?m)^\s*([A-Za-z_]\w*)\s*=\s*(?:0u?|H2\(0u?\)|f16vec2\(0\.0h?\))\s*;\s*$'
)
_ANY_ASSIGN = re.compile(r'(?m)^\s*([A-Za-z_]\w*)\s*(?:[+\-*/|&^]?=|<<=|>>=)')


def _fold_zero_e4w(source):
    """Replace rrE4x2W(zero_var) and rrE4x2W(rrH2U(zero_var)) with 0u when zero_var is strictly 0. Exact."""
    if 'rrE4x2W(' not in source:
        return source
    assign_counts = {}
    for m in _ANY_ASSIGN.finditer(source):
        v = m.group(1)
        assign_counts[v] = assign_counts.get(v, 0) + 1
    zero_counts = {}
    for m in _ZERO_ASSIGN.finditer(source):
        v = m.group(1)
        zero_counts[v] = zero_counts.get(v, 0) + 1
    zero_vars = {
        v for v, c in zero_counts.items()
        if c == assign_counts.get(v, 0) and not re.search(rf'\b{re.escape(v)}\s*\.\s*[xyzw]\s*=', source)
    }
    if not zero_vars:
        return source
    alts = '|'.join(re.escape(v) for v in sorted(zero_vars))
    pat = re.compile(
        rf'rrE4x2W\(\s*(?:rrH2U\(\s*(?:{alts})\s*\)|(?:{alts}))\s*\)'
    )
    return pat.sub('0u', source)


def _fold_unused_counters(source, stage):
    """Fold unused NGX inter-stage barrier parameter pointers (guaranteed 0 in D4R) on post/down/downp. Exact."""
    if stage == 'post':
        source = re.sub(r'\bPARAM64\((?:256|264)u?\)', '0ul', source)
    elif stage in ('down', 'downp'):
        source = re.sub(r'\bPARAM64\((?:168|176)u?\)', '0ul', source)
    return source
_IDENT = re.compile(r'\b([A-Za-z_]\w*)\b')
_DECL_LINE = re.compile(
    r'^\s*(?:uint|int|float|float16_t|f16vec2|bool)\s+[A-Za-z_]\w*\s*=\s*(?:0u?|0\.0h?|false)\b'
)


def _batch_e4_uniform(source):
    """Deduplicate and 4-way batch straight-line rrE4x2W runs into rrE4x2W4."""
    if 'rrE4x2W(' not in source:
        return source
    lines = source.splitlines(keepends=True)
    # Count identifier occurrences outside pure initializer declaration lines.
    all_uses = {}
    for idx, line in enumerate(lines):
        if _DECL_LINE.match(line):
            continue
        for tok in _IDENT.findall(line):
            all_uses[tok] = all_uses.get(tok, 0) + 1

    out = []
    batch_seq = 0
    i = 0
    n = len(lines)
    while i < n:
        m = _E4W_STMT.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        # Grow maximal straight-line run without aliasing LHS -> RHS or overwriting LHS.
        run_items = []
        run_assigned = set()
        zero_vars_in_run = set()
        j = i
        while j < n:
            me = _E4W_STMT.match(lines[j])
            if me:
                lhs, arg = me.group(2), me.group(4).strip()
                reads = set(_IDENT.findall(arg))
                if lhs in run_assigned or (reads & run_assigned):
                    break
                run_assigned.add(lhs)
                run_items.append(('enc', me.group(1), lhs, arg, lines[j]))
                j += 1
                continue
            mz = _E4W_ZERO.match(lines[j])
            if mz:
                lhs = mz.group(2)
                if lhs in run_assigned:
                    break
                run_assigned.add(lhs)
                zero_vars_in_run.add(lhs)
                run_items.append(('zero', mz.group(1), lhs, lines[j]))
                j += 1
                continue
            mp = _E4W_PACK.match(lines[j])
            if mp:
                dst, lo, hi = mp.group(2), mp.group(3), mp.group(4)
                if dst in run_assigned or lo not in run_assigned or hi not in run_assigned:
                    break
                run_assigned.add(dst)
                run_items.append(('pack', mp.group(1), dst, lo, hi, lines[j]))
                j += 1
                continue
            break

        enc_count = sum(1 for x in run_items if x[0] == 'enc')
        if enc_count < 2:
            out.extend(lines[i:j])
            i = j
            continue

        # Count uses of scalars within this run and outside it.
        run_lhs_uses = {}
        run_toks = {}
        for item in run_items:
            for tok in _IDENT.findall(item[-1]):
                run_toks[tok] = run_toks.get(tok, 0) + 1
            if item[0] == 'pack':
                run_lhs_uses[item[3]] = run_lhs_uses.get(item[3], 0) + 1
                run_lhs_uses[item[4]] = run_lhs_uses.get(item[4], 0) + 1

        lhs_to_arg = {item[2]: ' '.join(item[3].split()) for item in run_items if item[0] == 'enc'}
        zero_set = set(zero_vars_in_run)
        ext_live = {
            lhs for lhs in (set(lhs_to_arg) | zero_set)
            if (all_uses.get(lhs, 0) - run_toks.get(lhs, 0)) > 0
        }

        indent = run_items[0][1]
        packs = [x for x in run_items if x[0] == 'pack']
        # Count how many times each encode arg expression is needed across packs & external uses.
        arg_freq = {}
        for p in packs:
            for s in (p[3], p[4]):
                if s in zero_set:
                    continue
                a = lhs_to_arg[s]
                arg_freq[a] = arg_freq.get(a, 0) + 1
        for lhs in ext_live:
            if lhs in zero_set:
                continue
            a = lhs_to_arg[lhs]
            arg_freq[a] = arg_freq.get(a, 0) + 1

        # Greedy direct 2-pack (= 4-word) emission when all 4 args are non-zero, unique & not ext_live.
        emitted_packs = set()
        rebuilt = []
        idx_p = 0
        while idx_p + 1 < len(packs):
            p0, p1 = packs[idx_p], packs[idx_p + 1]
            s4 = (p0[3], p0[4], p1[3], p1[4])
            if not any(s in zero_set or s in ext_live for s in s4):
                a4 = [lhs_to_arg[s] for s in s4]
                if len(set(a4)) == 4 and all(arg_freq.get(a, 0) == 1 for a in a4):
                    qvar = f'rr4_q{batch_seq}'
                    batch_seq += 1
                    rebuilt.append(f'{indent}const uint2 {qvar} = rrE4x2W4(uint4({a4[0]}, {a4[1]}, {a4[2]}, {a4[3]}));\n')
                    rebuilt.append(f'{p0[1]}{p0[2]} = {qvar}.x;\n')
                    rebuilt.append(f'{p1[1]}{p1[2]} = {qvar}.y;\n')
                    emitted_packs.add(id(p0))
                    emitted_packs.add(id(p1))
                    idx_p += 2
                    continue
            idx_p += 1

        # Gather remaining unique expressions needed (preserving appearance order).
        rem_args = []
        rem_seen = set()
        for item in run_items:
            if item[0] == 'enc':
                lhs = item[2]
                a = lhs_to_arg[lhs]
                if a in rem_seen:
                    continue
                used_by_rem_pack = any(
                    id(p) not in emitted_packs and lhs in (p[3], p[4])
                    for p in packs
                )
                if lhs in ext_live or used_by_rem_pack:
                    rem_seen.add(a)
                    rem_args.append(a)

        arg_to_var = {}
        for off in range(0, len(rem_args), 4):
            chunk = rem_args[off:off + 4]
            if len(chunk) == 1:
                vname = f'rr4_e{batch_seq}'
                batch_seq += 1
                rebuilt.append(f'{indent}const uint {vname} = rrE4x2W({chunk[0]});\n')
                arg_to_var[chunk[0]] = vname
            else:
                padded = chunk + ['0u'] * (4 - len(chunk))
                qvar = f'rr4_q{batch_seq}'
                batch_seq += 1
                rebuilt.append(
                    f'{indent}const uint2 {qvar} = rrE4x2W4(uint4({padded[0]}, {padded[1]}, {padded[2]}, {padded[3]}));\n'
                )
                lanes = (f'{qvar}.x & 0xffffu', f'{qvar}.x >> 16u',
                         f'{qvar}.y & 0xffffu', f'{qvar}.y >> 16u')
                for k, a in enumerate(chunk):
                    vname = f'rr4_e{batch_seq}'
                    batch_seq += 1
                    rebuilt.append(f'{indent}const uint {vname} = {lanes[k]};\n')
                    arg_to_var[a] = vname

        for lhs in lhs_to_arg:
            if lhs in ext_live:
                rebuilt.append(f'{indent}{lhs} = {arg_to_var[lhs_to_arg[lhs]]};\n')
        for lhs in zero_vars_in_run:
            if lhs in ext_live:
                rebuilt.append(f'{indent}{lhs} = 0u;\n')
        for p in packs:
            if id(p) not in emitted_packs:
                vlo = None if p[3] in zero_set else arg_to_var[lhs_to_arg[p[3]]]
                vhi = None if p[4] in zero_set else arg_to_var[lhs_to_arg[p[4]]]
                if vlo is None and vhi is None:
                    rebuilt.append(f'{p[1]}{p[2]} = 0u;\n')
                elif vhi is None:
                    rebuilt.append(f'{p[1]}{p[2]} = {vlo};\n')
                elif vlo is None:
                    rebuilt.append(f'{p[1]}{p[2]} = ({vhi} << 16u);\n')
                else:
                    rebuilt.append(f'{p[1]}{p[2]} = ({vlo}) | ({vhi} << 16u);\n')

        out.extend(rebuilt)
        i = j
    result = ''.join(out)
    if 'rrE4x2W4(' in result and 'uint2 rrE4x2W4(' not in result:
        m_main = re.search(r'(?m)^void main\(\)', result)
        at = m_main.start() if m_main else (result.find('\n', result.find('#include "rr_wmma.hlsli"')) + 1)
        result = result[:at] + _E4_UNIFORM4 + result[at:]
    return result


# --------------------------------------------------------------------------- pair accessors

_PAIR_LOAD = re.compile(
    r'return\s+uint\(\s*(rrB\d+)\.Load<uint16_t>\(\s*\(\s*a\s*>>\s*1\s*\)\s*\*\s*2u\s*\)\s*\)\s*'
    r'\|\s*\(\s*uint\(\s*\1\.Load<uint16_t>\(\s*\(\s*\(\s*a\s*>>\s*1\s*\)\s*\+\s*1u\s*\)\s*\*\s*2u\s*\)\s*\)\s*<<\s*16\s*\)')
_PAIR_STORE = re.compile(
    r'(rrB\d+)\.Store<uint16_t>\(\s*\(\s*a\s*>>\s*1\s*\)\s*\*\s*2u\s*,\s*uint16_t\(\s*v\s*&\s*0x[fF]{4}u\s*\)\s*\)\s*;\s*'
    r'\1\.Store<uint16_t>\(\s*\(\s*\(\s*a\s*>>\s*1\s*\)\s*\+\s*1u\s*\)\s*\*\s*2u\s*,\s*uint16_t\(\s*v\s*>>\s*16\s*\)\s*\)\s*;')
_ACCESSOR = re.compile(r'\b(uint|void)\s+([A-Za-z_]\w*)\s*\(\s*uint\s+a\s*(,\s*uint\s+v\s*)?\)\s*\{')


def _pair_accessors(source):
    """Two adjacent binary16 words accessed as one 2-wide templated accessor.

    The address is `(a >> 1) * 2`, always even, so the template's element
    alignment (2 bytes) is all the load needs.  Values are identical: the
    second word is at offset +2.
    """
    pos = 0
    while True:
        m = _ACCESSOR.search(source, pos)
        if not m:
            return source
        open_ = m.end() - 1
        close = _match(source, open_)
        body = ' '.join(source[open_ + 1:close].split())
        ret, name, second = m.group(1), m.group(2), m.group(3)
        replacement = None
        if ret == 'uint' and not second:
            lm = _PAIR_LOAD.search(body)
            if lm:
                buf = lm.group(1)
                replacement = ('{ const vector<uint16_t, 2> rrPair_ = '
                               f'{buf}.Load<vector<uint16_t, 2> >((a >> 1) * 2u); '
                               'return uint(rrPair_.x) | (uint(rrPair_.y) << 16); }')
        elif ret == 'void' and second:
            sm = _PAIR_STORE.search(body)
            if sm:
                buf = sm.group(1)
                replacement = (f'{{ {buf}.Store<vector<uint16_t, 2> >((a >> 1) * 2u, '
                               'vector<uint16_t, 2>(uint16_t(v & 0xffffu), uint16_t(v >> 16))); }')
        if replacement is None:
            pos = close + 1
            continue
        head = f'{ret} {name}(uint a{second or ""}) '
        source = source[:m.start()] + head + replacement + source[close + 1:]
        pos = m.start() + len(head) + len(replacement)
    return source


# --------------------------------------------------------------------------- masks and casts

_TYPE = ('bool|int|uint|float|double|half|float16_t|uint16_t|int16_t|uint8_t|int8_t|'
         'uint64_t|int64_t|f16vec2|f16vec3|f16vec4|vec2|vec3|vec4|ivec2|ivec3|ivec4|'
         'uvec2|uvec3|uvec4|uint2|uint3|uint4|u16vec2|u16vec4|int2|int3|int4|'
         'bvec2|bvec3|bvec4|RRByte|RRHalf|RRFloat|RRHalf8|RRBytes8|Matrix16')

_UINT16_CALL = re.compile(
    r'(?:HU|PARAM16|SH16|GA16|GW16|GX\d+_16|rrE4H|rrE4x2W?)$')


def _declarations(source):
    """name -> declared type, for the flat declarations the translator emits."""
    result = {}
    pattern = re.compile(r'(?m)^[ \t]*(?:static\s+|shared\s+|groupshared\s+)?(?:const\s+)?'
                         r'(' + _TYPE + r')\s+([^;{}]+);')
    for m in pattern.finditer(source):
        typ = m.group(1)
        for item in _arguments(m.group(2)):
            v = re.match(r'\s*([A-Za-z_]\w*)', item)
            if v:
                result.setdefault(v.group(1), typ)
    return result


def _is16(expr, state, types):
    """Provably below 2^16, as the generated expressions spell it."""
    e = _strip_parens(expr)
    if re.fullmatch(r'\d+u?', e):
        return int(e.rstrip('u')) <= 0xffff
    if re.fullmatch(r'0[xX][0-9a-fA-F]+u?', e):
        return int(e.rstrip('u'), 16) <= 0xffff
    call = _sole_call(e)
    if call and not call[2].strip() and _UINT16_CALL.match(call[0]):
        return True
    if re.fullmatch(r'[A-Za-z_]\w*', e):
        return state.get(e, False)
    if re.fullmatch(r'.*&\s*0x[fF]{4}u', e, re.S):
        return True
    m = re.fullmatch(r'(.*?)\s*\|\s*0u?', e, re.S)
    if m:
        return _is16(m.group(1), state, types)
    return False


def _split_top(expr, op):
    """Split on a binary operator that is not inside brackets or a longer op."""
    result = []
    depth = 0
    start = 0
    i = 0
    while i < len(expr):
        c = expr[i]
        if c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
        elif depth == 0 and expr.startswith(op, i):
            if op in ('|', '&') and (expr.startswith(op * 2, i)):
                i += 2
                continue
            if op in ('<<', '>>') and i and expr[i - 1] == op[0]:
                i += 1
                continue
            result.append(expr[start:i])
            start = i + len(op)
            i = start
            continue
        i += 1
    result.append(expr[start:])
    return result


def _is_uint_literal(text):
    return bool(re.fullmatch(r'\s*(?:\d+u|0[xX][0-9a-fA-F]+u)\s*', text))


def _top_ternary(expr):
    """Split `cond ? a : b` at the top-level ? and matching :."""
    depth = 0
    nested = 0
    question = -1
    for i, c in enumerate(expr):
        if c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
        elif depth:
            continue
        elif c == '?' and not (i + 1 < len(expr) and expr[i + 1] == '?'):
            if question < 0:
                question = i
            else:
                nested += 1
        elif c == ':' and question >= 0:
            if nested:
                nested -= 1
            else:
                return expr[:question], expr[question + 1:i], expr[i + 1:]
    return None


def _uint_typed(expr, types):
    """The expression's type is already uint (so uint(expr) is a no-op)."""
    e = _strip_parens(expr)
    if _is_uint_literal(e):
        return True
    if re.fullmatch(r'[A-Za-z_]\w*', e):
        return types.get(e) == 'uint'
    if re.fullmatch(r'[A-Za-z_]\w*(?:\[[^]]*\])+', e):
        return types.get(re.match(r'[A-Za-z_]\w*', e).group(0)) == 'uint'
    call = _sole_call(e)
    if call and not call[2].strip():
        name = call[0]
        return (name == 'uint' or name in ('HU', 'HU2_', 'PARAM32', 'PARAM16', 'PARAM8',
                                           'SH32', 'SH16', 'bfi32', 'rrCode', 'rrE4H',
                                           'rrE4x2', 'rrE4x2W', 'h2e4m3_hw', 'f16x2_to_e4m3x2')
                or bool(re.fullmatch(r'(?:GA|GW|GX)\d+(?:_\d+)?', name)))
    m = re.fullmatch(r'(.+?)\s*&\s*0x[fF]{4}u', e, re.S)
    if m:
        return True
    ternary = _top_ternary(e)
    if ternary:
        return _uint_typed(ternary[1], types) and _uint_typed(ternary[2], types)
    for op in ('|', '&', '^', '+', '-', '*'):
        parts = _split_top(e, op)
        if len(parts) > 1:
            return all(_uint_typed(p, types) or _is_uint_literal(p) for p in parts)
    for op in ('<<', '>>'):
        parts = _split_top(e, op)
        if len(parts) == 2:
            shift = _strip_parens(parts[1])
            return (_uint_typed(parts[0], types) and
                    (bool(re.fullmatch(r'\d+u?', shift)) or
                     _uint_typed(shift, types)))
    return False


def _back_match(text, j, opening, closing):
    """Index of the opening bracket matching the closing one at j."""
    depth = 0
    k = j
    while k >= 0:
        if text[k] == closing:
            depth += 1
        elif text[k] == opening:
            depth -= 1
            if depth == 0:
                return k
        k -= 1
    return -1


def _drop_masks(text, state, types):
    """Drop `& 0xffffu` on values already truncated to 16 bits.

    Also unwraps `uint(...)` when its argument is a uint expression, and
    `uint16_t(v & 0xffffu)` (the conversion truncates already).
    """
    # uint16_t(x & 0xffffu): the cast truncates, the mask is redundant.
    text = re.sub(r'\buint16_t\(\s*([A-Za-z_]\w*)\s*&\s*0x[fF]{4}u\s*\)',
                  r'uint16_t(\1)', text)
    mask = re.compile(r'&\s*0x[fF]{4}u')
    pos = 0
    while True:
        m = mask.search(text, pos)
        if not m:
            return text
        j = m.start() - 1
        while j >= 0 and text[j] in ' \t\r\n':
            j -= 1
        if j < 0:
            pos = m.end()
            continue
        if text[j] == ')':
            k = _back_match(text, j, '(', ')')
            pre = re.search(r'([A-Za-z_]\w*)\s*$', text[:k]) if k >= 0 else None
            if pre:
                callee, arg = pre.group(1), text[k + 1:j]
                if _UINT16_CALL.match(callee) or callee == 'uint16_t':
                    text = text[:m.start()] + text[m.end():]
                    pos = m.start()
                    continue
                if callee == 'uint' and _uint_typed(arg, types):
                    repl = _strip_parens(arg)
                    text = text[:pre.start()] + repl + text[m.end():]
                    pos = pre.start() + len(repl)
                    continue
            pos = m.end()
            continue
        pre = re.search(r'[A-Za-z_]\w*$', text[:j + 1])
        name = pre.group(0) if pre else None
        if name and (state.get(name, False) or types.get(name) == 'uint16_t'):
            text = text[:pre.start()] + name + text[m.end():]
            pos = pre.start() + len(name)
            continue
        pos = m.end()


def _drop_high_half_masks(source, types):
    """`(uint_value >> 16u) & 0xffffu` is just the high half.

    A uint shifted right by 16 is already below 2^16.  The generated code masks
    it again after reading the upper half of a shared word (and the pair loads
    introduced above make the same shape); the AND is one VALU per read.
    """
    pattern = re.compile(r'(\b(?:[A-Za-z_]\w*)(?:\[[^]]*\])*)\s*>>\s*16u\s*&\s*0x[fF]{4}u')
    def rewrite(m):
        base = re.match(r'[A-Za-z_]\w*', m.group(1)).group(0)
        return m.group(1) + ' >> 16u' if types.get(base) == 'uint' else m.group(0)
    return pattern.sub(rewrite, source)


def _collapse_masks(text):
    """`x & 0xffffu & 0xffffu` is `x & 0xffffu` (the repeated masks are idempotent).

    The generated code masks some shared-memory reads twice (through the
    accessor and again at the use); removing the redundant outer operation can
    leave the inner one repeated, which this collapses.
    """
    return re.sub(r'&\s*0x([fF]{4})u(?:\s*&\s*0x[fF]{4}u)+',
                  lambda m: '& 0x' + m.group(1) + 'u', text)


def _rewrite_assignments(source, types):
    """Walk assignments in order, using the types/values proven above them.

    Only variables with a single assignment carry a proven width: the generated
    SSA temporaries mostly are single-assignment, and a variable written inside
    one branch could otherwise keep an older, wider value on the merge path.
    """
    state = {}
    assignments = {}
    for m in re.finditer(r'(?m)^([ \t]*)([A-Za-z_]\w*)\s*=(?!=)\s*([^;]*);', source):
        assignments[m.group(2)] = assignments.get(m.group(2), 0) + 1
    out = []
    last = 0
    for m in re.finditer(r'(?m)^([ \t]*)([A-Za-z_]\w*)\s*=(?!=)\s*([^;]*);', source):
        lhs = m.group(2)
        rhs = _drop_masks(m.group(3), state, types)
        out.append(source[last:m.start(3)])
        out.append(rhs)
        last = m.end(3)
        state[lhs] = _is16(rhs, state, types) and assignments[lhs] == 1
    out.append(source[last:])
    return ''.join(out)


def _drop_redundant_casts(source, types):
    """`uint(x)` where x is already uint, and `T(T(x))`."""
    def rewrite(name, arg):
        call = _sole_call(arg)
        if call and not call[2].strip() and call[0] == name:
            return name + '(' + call[1] + ')'
        if name == 'uint' and _uint_typed(arg, types):
            return _strip_parens(arg)
        return None

    for _ in range(6):
        before = source
        for name in ('uint', 'int', 'float'):
            source = _replace_calls(source, name, rewrite)
        if source == before:
            break
    return source


# --------------------------------------------------------------------------- shared read pairs

_SH_READ = re.compile(r'sh\[\s*\(\s*([A-Za-z_]\w*)\s*\+\s*(\d+)u\s*\)\s*>>\s*2\s*\]')


def _residue(expr, res):
    """Residue mod 4 of a uint address expression, or None when unknown."""
    e = _strip_parens(expr)
    call = _sole_call(e)
    if call and not call[2].strip() and call[0] in ('uint', 'uint16_t'):
        return _residue(call[1], res)
    if re.fullmatch(r'\d+u?', e):
        return int(e.rstrip('u')) % 4
    if re.fullmatch(r'0[xX][0-9a-fA-F]+u?', e):
        return int(e.rstrip('u'), 16) % 4
    if re.fullmatch(r'[A-Za-z_]\w*', e):
        return res.get(e)
    parts = _split_top(e, '+')
    if len(parts) > 1:
        values = [_residue(p, res) for p in parts]
        return None if any(v is None for v in values) else sum(values) % 4
    parts = _split_top(e, '-')
    if len(parts) == 2:
        a, b = _residue(parts[0], res), _residue(parts[1], res)
        return None if a is None or b is None else (a - b) % 4
    parts = _split_top(e, '*')
    if len(parts) > 1:
        values = [_residue(p, res) for p in parts]
        return 0 if any(v == 0 for v in values) else None
    parts = _split_top(e, '<<')
    if len(parts) == 2:
        a = _residue(parts[0], res)
        shift = _strip_parens(parts[1])
        if re.fullmatch(r'\d+u?', shift):
            k = int(shift.rstrip('u'))
            if k >= 2:
                return 0
            return None if a is None else (a << k) % 4
        return 0 if a == 0 else None
    return None


def _residues(source):
    """Mod 4 of every single-assignment uint variable (None when unknown)."""
    counts = {}
    initialized = {}
    for m in re.finditer(r'(?m)^([ \t]*)([A-Za-z_]\w*)\s*=(?!=)\s*([^;]*);', source):
        counts[m.group(2)] = counts.get(m.group(2), 0) + 1
    for m in re.finditer(r'(?m)^[ \t]*(?:static\s+|shared\s+|groupshared\s+)?(?:const\s+)?uint\s+([^;]+);', source):
        for item in _arguments(m.group(1)):
            v = re.fullmatch(r'\s*([A-Za-z_]\w*)\s*=\s*([^,]+?)\s*', item)
            if v:
                initialized[v.group(1)] = v.group(2)
    res = {}
    for m in re.finditer(r'(?m)^([ \t]*)([A-Za-z_]\w*)\s*=(?!=)\s*([^;]*);', source):
        name = m.group(2)
        if counts[name] != 1:
            res[name] = None
            continue
        res[name] = _residue(m.group(3), res)
    for name, value in initialized.items():
        if name not in res:
            res[name] = _residue(value, res)
    return res


def _shared_pairs(source):
    """Read the two halves of one shared word with one load.

    The generated gather and output passes read a binary16 pair as

        a = (sh[(base + 0u) >> 2] & 0xffffu);
        b = (sh[(base + 2u) >> 2] >> 16u & 0xffffu);

    (offsets 0/2, 4/6, 96/98, ...).  With `base` a multiple of 4 the two
    addresses are the same word; the shader's writers pack exactly those pairs
    into `sh[(. + 0u) >> 2]`, so the layout already requires the alignment.
    Proving it by residues mod 4, both reads become one local.  The two
    statements are adjacent and the first is a plain local assignment, so
    hoisting the load above it moves nothing across a barrier or a shared
    write.
    """
    res = _residues(source)
    pattern = r'(?m)^([ \t]*)([A-Za-z_]\w*)\s*=(?!=)\s*([^;]*);'
    statements = [(m.start(), m.end(), m.group(1), m.group(2), m.group(3))
                  for m in re.finditer(pattern, source)]
    edits = []
    n = 0
    i = 0
    while i < len(statements) - 1:
        first, second = statements[i], statements[i + 1]
        a = _SH_READ.search(first[4])
        b = _SH_READ.search(second[4])
        ok = (a and b and a.group(1) == b.group(1) and
              first[2] == second[2] and
              int(b.group(2)) == int(a.group(2)) + 2 and
              re.search(r'&\s*0x[fF]{4}u', first[4]) and
              re.search(r'>>\s*16u', second[4]))
        if ok:
            offset = int(a.group(2))
            residue = res.get(a.group(1))
            ok = residue is not None and (residue + offset) % 4 == 0
        if not ok:
            i += 1
            continue
        name = f'rrSh{n}_'
        n += 1
        load = a.group(0)
        replacement = (f'{first[2]}const uint {name} = {load};\n'
                       + source[first[0]:first[1]].replace(load, name) + '\n'
                       + source[second[0]:second[1]].replace(b.group(0), name))
        edits.append((first[0], second[1], replacement))
        i += 2
    return _apply(source, edits)


# --------------------------------------------------------------------------- constant guards

_GUARD = re.compile(r'\(\s*\(?\s*(\d+)u?\s*\)?\s*>=\s*32u\s*\?\s*0u\s*:\s*')


def _shift_guards(source):
    """`(k >= 32u ? 0u : x << k)` with literal k < 32 is the shift itself."""
    edits = []
    pos = 0
    while True:
        m = _GUARD.search(source, pos)
        if not m:
            break
        if int(m.group(1)) >= 32:
            pos = m.end()
            continue
        close = _match(source, m.start())
        value = source[m.end():close].strip()
        edits.append((m.start(), close + 1, value))
        pos = close + 1
    source = _apply(source, edits)
    source = re.sub(r'min\(\s*(\d+)u?\s*,\s*31u\s*\)',
                    lambda m: m.group(1) + 'u' if int(m.group(1)) <= 31 else m.group(0), source)
    source = re.sub(r'min\(\s*31u\s*,\s*(\d+)u?\s*\)',
                    lambda m: m.group(1) + 'u' if int(m.group(1)) <= 31 else m.group(0), source)
    return source


def _native_texture_loads(source):
    """D3D Texture.Load returns zero in every component outside the texture."""
    m = re.search(r'\bvec4\s+fetch0\(sampler2D t,\s*ivec2 c\)\s*\{', source)
    if not m:
        return source
    start = m.end() - 1
    end = _match(source, start)
    expected = ('constboolout_=any(greaterThanEqual(uvec2(c),uvec2(textureSize(t,0))));'
                'if(RR_ROBUST_IMAGES){constvec4v=texelFetch(t,c,0);'
                'returnvec4(v.xyz,out_?0.0:v.w);}'
                'returnout_?vec4(0.0):texelFetch(t,c,0);')
    if ''.join(source[start + 1:end].split()) != expected:
        return source
    return source[:start] + '{ return texelFetch(t, c, 0); }' + source[end + 1:]


def _native_tanh(source):
    """Avoid the FP64 polynomial in the hybrid decoder's per-pixel correction."""
    m = re.search(r'\bfloat\s+tanh_ocml\(float x\)\s*\{', source)
    if not m:
        return source
    start = m.end() - 1
    end = _match(source, start)
    if 'double' not in source[start:end]:
        return source
    return source[:start] + '{ return tanh(x); }' + source[end + 1:]


# --------------------------------------------------------------------------- driver

def _truncating_masks(source):
    """`uint16_t(x & 0xffffu)` is `uint16_t(x)`: the conversion truncates."""
    return re.sub(r'\buint16_t\(\s*([A-Za-z_]\w*)\s*&\s*0x[fF]{4}u\s*\)',
                  r'uint16_t(\1)', source)


_GA16_LOAD = re.compile(
    r'^(\s*)([A-Za-z_]\w*)\s*=\s*\(\s*([A-Za-z_]\w*)16\(\s*([^;{}()]+(?:\([^;{}()]*\))?)\s*\+\s*(\d+)u\s*\)\s*\)\s*;\s*$'
)


def _ga16_pairs(source):
    """Coalesce adjacent 16-bit buffer loads `A16(base + off)` / `A16(base + off+2)` into `A32`."""
    lines = source.splitlines(keepends=True)
    out = []
    seq = 0
    i = 0
    n = len(lines)
    while i < n:
        if i + 1 < n:
            m0 = _GA16_LOAD.match(lines[i])
            m1 = _GA16_LOAD.match(lines[i + 1]) if m0 else None
            if (m0 and m1
                    and m0.group(3) == m1.group(3)
                    and m0.group(4).strip() == m1.group(4).strip()
                    and int(m1.group(5)) == int(m0.group(5)) + 2
                    and m0.group(2) != m1.group(2)
                    and not re.search(rf'\b{re.escape(m0.group(2))}\b', m0.group(4))
                    and f'uint {m0.group(3)}32(' in source):
                indent, v0, v1 = m0.group(1), m0.group(2), m1.group(2)
                pfx, base, off = m0.group(3), m0.group(4).strip(), m0.group(5)
                tmp = f'rrGa{seq}_'
                seq += 1
                out.append(f'{indent}const uint {tmp} = {pfx}32({base} + {off}u);\n')
                out.append(f'{indent}{v0} = {tmp} & 0xffffu;\n')
                out.append(f'{indent}{v1} = {tmp} >> 16u;\n')
                i += 2
                continue
        out.append(lines[i])
        i += 1
    return ''.join(out)


_GA32_PAIR = re.compile(
    r'^([ \t]*)([A-Za-z_]\w*)\s*=\s*GA32\(([^;]+?)\s*\+\s*0u\);\r?\n'
    r'\1([A-Za-z_]\w*)\s*=\s*GA32\(\3\s*\+\s*4u\);\r?\n',
    re.M,
)


def _ga32_direct_pairs(source):
    """Coalesce adjacent `GA32(base + 0u)` / `GA32(base + 4u)` pairs into `GA64(base)`."""
    if 'GA64(' in source or 'rrGa64_' in source:
        return source
    anchor = re.search(r'^uint GA32\(uint a\)[^\n]*\n', source, re.M)
    if not anchor:
        return source
    seq = 0

    def repl(m):
        nonlocal seq
        indent, v0, addr, v1 = m.group(1), m.group(2), m.group(3).strip(), m.group(4)
        if v0 == v1 or re.search(rf'\b{re.escape(v0)}\b', addr):
            return m.group(0)
        tmp = f'rrGa64_{seq}_'
        seq += 1
        return f'{indent}const uint2 {tmp} = GA64({addr});\n{indent}{v0} = {tmp}.x;\n{indent}{v1} = {tmp}.y;\n'

    out = _GA32_PAIR.sub(repl, source)
    if seq == 0:
        return source
    anchor = re.search(r'^uint GA32\(uint a\)[^\n]*\n', out, re.M)
    return out[:anchor.end()] + 'uint2 GA64(uint a) { return rrB2.Load2(a); }\n' + out[anchor.end():]


_G32_DECL = re.compile(
    r'^(uint\s+(G[A-Za-z0-9_]*?)32\s*\(\s*uint\s+a\s*\)\s*\{[^\n]*?\b(rrB\d+)\.Load<[^\n]+\}\r?\n)',
    re.M,
)
_G32_QUAD = re.compile(
    r'^([ \t]*)([A-Za-z_]\w*)\s*=\s*(?P<u2f>uintBitsToFloat\s*\(\s*)?(?P<fn>[A-Za-z_]\w*?32)\((?P<addr>[^;]+?)\s*\+\s*0u\)\s*(?(u2f)\)|);\r?\n'
    r'\1([A-Za-z_]\w*)\s*=\s*(?(u2f)uintBitsToFloat\s*\(\s*|)(?P=fn)\((?P=addr)\s*\+\s*4u\)\s*(?(u2f)\)|);\r?\n'
    r'\1([A-Za-z_]\w*)\s*=\s*(?(u2f)uintBitsToFloat\s*\(\s*|)(?P=fn)\((?P=addr)\s*\+\s*8u\)\s*(?(u2f)\)|);\r?\n'
    r'\1([A-Za-z_]\w*)\s*=\s*(?(u2f)uintBitsToFloat\s*\(\s*|)(?P=fn)\((?P=addr)\s*\+\s*12u\)\s*(?(u2f)\)|);\r?\n',
    re.M,
)
_S16_PAIR = re.compile(
    r'^([ \t]*)(?P<spfx>[A-Za-z_]\w*?)16\(\s*(?P<addr>[^,;]+?)\s*\+\s*0u\s*,\s*([^;]+?)\s*\)\s*;\r?\n'
    r'\1(?P=spfx)16\(\s*(?P=addr)\s*\+\s*2u\s*,\s*([^;]+?)\s*\)\s*;\r?\n',
    re.M,
)
_S32_DECL = re.compile(
    r'^(void\s+(S[A-Za-z0-9_]*?)32\s*\(\s*uint\s+a\s*,\s*uint\s+v\s*\)\s*\{[^\n]*?\b(rrB\d+)\.Store<[^\n]+\}\r?\n)',
    re.M,
)
_S32_PAIR = re.compile(
    r'^([ \t]*)(?P<spfx>S[A-Za-z0-9_]*?)32\(\s*(?P<addr>[^,;]+?)\s*\+\s*0u\s*,\s*([^;]+?)\s*\)\s*;\r?\n'
    r'\1(?P=spfx)32\(\s*(?P=addr)\s*\+\s*4u\s*,\s*([^;]+?)\s*\)\s*;\r?\n',
    re.M,
)


def _quad_32_loads(source):
    """Coalesce four consecutive `*32(base + 0/4/8/12)` loads into one `Load4`."""
    decls = {m.group(2) + '32': (m.group(2), m.group(3)) for m in _G32_DECL.finditer(source)}
    if not decls:
        return source
    seq = 0
    needed = {}

    def repl(m):
        nonlocal seq
        indent = m.group(1)
        f2u = bool(m.group('u2f'))
        fn = m.group('fn')
        if fn not in decls or (f'{decls[fn][0]}128(' in source):
            return m.group(0)
        addr = m.group('addr').strip()
        vs = (m.group(2), m.group(6), m.group(7), m.group(8))
        if len(set(vs)) != 4 or any(re.search(rf'\b{re.escape(v)}\b', addr) for v in vs[:3]):
            return m.group(0)
        pfx, buf = decls[fn]
        fn128 = f'{pfx}128'
        needed[fn] = (fn128, buf)
        tmp = f'rrLd4_{seq}_'
        seq += 1
        wrap = (lambda c: f'uintBitsToFloat({c})') if f2u else (lambda c: c)
        return (f'{indent}const uint4 {tmp} = {fn128}({addr});\n'
                f'{indent}{vs[0]} = {wrap(tmp + ".x")};\n'
                f'{indent}{vs[1]} = {wrap(tmp + ".y")};\n'
                f'{indent}{vs[2]} = {wrap(tmp + ".z")};\n'
                f'{indent}{vs[3]} = {wrap(tmp + ".w")};\n')

    out = _G32_QUAD.sub(repl, source)
    if not needed:
        return source
    edits = []
    for m in _G32_DECL.finditer(out):
        full = m.group(2) + '32'
        if full in needed:
            fn128, buf = needed[full]
            if f'uint4 {fn128}(' not in out:
                edits.append((m.end(), m.end(), f'uint4 {fn128}(uint a) {{ return {buf}.Load4((a >> 2) * 4u); }}\n'))
    return _apply(out, edits) if edits else out


def _store_pairs(source):
    """Coalesce adjacent `*16(+0/+2)` -> `*32` and `*32(+0/+4)` -> `*64` stores."""
    def repl16(m):
        indent, pfx, addr = m.group(1), m.group('spfx'), m.group('addr').strip()
        lo, hi = m.group(4).strip(), m.group(5).strip()
        if f'void {pfx}32(' not in source:
            return m.group(0)
        return f'{indent}{pfx}32({addr}, (({lo}) & 0xffffu) | (({hi}) << 16u));\n'

    out = _S16_PAIR.sub(repl16, source)
    sdecls = {m.group(2) + '32': (m.group(2), m.group(3)) for m in _S32_DECL.finditer(out)}
    if not sdecls:
        return out
    needed = {}

    def repl32(m):
        indent, pfx, addr = m.group(1), m.group('spfx'), m.group('addr').strip()
        v0, v1 = m.group(4).strip(), m.group(5).strip()
        fn = pfx + '32'
        if fn not in sdecls or f'{pfx}64(' in out:
            return m.group(0)
        fn64 = f'{pfx}64'
        needed[fn] = (fn64, sdecls[fn][1])
        return f'{indent}{fn64}({addr}, uint2({v0}, {v1}));\n'

    out2 = _S32_PAIR.sub(repl32, out)
    if not needed:
        return out2
    edits = []
    for m in _S32_DECL.finditer(out2):
        full = m.group(2) + '32'
        if full in needed:
            fn64, buf = needed[full]
            if f'void {fn64}(' not in out2:
                edits.append((m.end(), m.end(),
                              f'void {fn64}(uint a, uint2 v) {{ {buf}.Store<vector<uint16_t, 4> >((a >> 1) * 2u, '
                              'vector<uint16_t, 4>(uint16_t(v.x), uint16_t(v.x >> 16), '
                              'uint16_t(v.y), uint16_t(v.y >> 16))); }\n'))
    return _apply(out2, edits) if edits else out2


_DIV28_PTX = re.compile(
    r'^([ \t]*)(\w+)\s*=\s*uint\(int\(\s*\(int64_t\(int\((\w+)\)\)\s*\*\s*int64_t\(int\(0x92492493u\)\)\)\s*>>\s*32\)\);\r?\n'
    r'\1(\w+)\s*=\s*\2\s*\+\s*\3;\r?\n'
    r'\1(\w+)\s*=\s*\(\4\)\s*>>\s*\(31u\);\r?\n'
    r'\1(\w+)\s*=\s*uint\(\s*\(int\(\4\)\)\s*>>\s*4u\);\r?\n'
    r'\1(\w+)\s*=\s*\6\s*\+\s*\5;',
    re.M,
)
_DIV12_PTX = re.compile(
    r'^([ \t]*)(\w+)\s*=\s*uint\(int\(\s*\(int64_t\(int\((\w+)\)\)\s*\*\s*int64_t\(715827883\)\)\s*>>\s*32\)\);\r?\n'
    r'\1(\w+)\s*=\s*\(\2\)\s*>>\s*\(31u\);\r?\n'
    r'\1(\w+)\s*=\s*uint\(\s*\(int\(\2\)\)\s*>>\s*1u\);\r?\n'
    r'\1(\w+)\s*=\s*\5\s*\+\s*\4;',
    re.M,
)


def _f32_hex_to_f16_hex(hex_str):
    """Exact IEEE-754 RNE f32->f16 bit conversion (returns None if |x| > 65504 or non-finite)."""
    u32 = int(hex_str, 16)
    f32 = struct.unpack('<f', struct.pack('<I', u32))[0]
    if not math.isfinite(f32) or abs(f32) > 65504.0:
        return None
    u16 = struct.unpack('<H', struct.pack('<e', f32))[0]
    return f'0x{u16:04x}u'


def _const_fold_f16(source, stage):
    """Fold single-assignment f32 consts (and const ternaries) cast to float16_t -> H(0x...u). Exact."""
    if stage not in ('post', 'down', 'downp'):
        return source
    assigns = {}
    for m in re.finditer(r'(?m)^\s*([A-Za-z_]\w*)\s*=(?!=)\s*([^;]+);', source):
        v = m.group(1)
        assigns[v] = assigns.get(v, 0) + 1
    const_f32 = {}
    tern_f32 = {}
    for m in re.finditer(r'(?m)^\s*(f\d+)\s*=\s*uintBitsToFloat\(\s*0x([0-9a-fA-F]+)u\s*\)\s*;', source):
        v = m.group(1)
        if assigns.get(v) == 1:
            h = _f32_hex_to_f16_hex(m.group(2))
            if h is not None:
                const_f32[v] = h
    for m in re.finditer(
            r'(?m)^\s*(f\d+)\s*=\s*(p\d+)\s*\?\s*uintBitsToFloat\(\s*0x([0-9a-fA-F]+)u\s*\)\s*:\s*uintBitsToFloat\(\s*0x([0-9a-fA-F]+)u\s*\)\s*;',
            source):
        v = m.group(1)
        if assigns.get(v) == 1:
            h1 = _f32_hex_to_f16_hex(m.group(3))
            h2 = _f32_hex_to_f16_hex(m.group(4))
            if h1 is not None and h2 is not None:
                tern_f32[v] = (m.group(2), h1, h2)
    out = source
    if const_f32:
        alts = '|'.join(re.escape(k) for k in sorted(const_f32, key=len, reverse=True))
        out = re.sub(rf'HU\(\s*\(\s*float16_t\(\s*\(\s*({alts})\s*\)\s*\)\s*\)\s*\)',
                     lambda m: const_f32[m.group(1)], out)
        out = re.sub(rf'\(?\s*float16_t\(\s*\(?\s*({alts})\s*\)?\s*\)\s*\)?',
                     lambda m: f'H({const_f32[m.group(1)]})', out)
    if tern_f32:
        alts = '|'.join(re.escape(k) for k in sorted(tern_f32, key=len, reverse=True))
        out = re.sub(rf'\(?\s*float16_t\(\s*\(?\s*({alts})\s*\)?\s*\)\s*\)?',
                     lambda m: f'({tern_f32[m.group(1)][0]} ? H({tern_f32[m.group(1)][1]}) : H({tern_f32[m.group(1)][2]}))',
                     out)
    return out


_SH_NEG_PAIR = re.compile(
    r'^([ \t]*)([A-Za-z_]\w*)\s*=\s*\(sh\[\s*\(([A-Za-z_]\w*)\s*\+\s*-\s*(\d+)u\)\s*>>\s*2\]\s*&\s*0x[fF]{4}u\);\r?\n'
    r'\1([A-Za-z_]\w*)\s*=\s*\(sh\[\s*\(\3\s*\+\s*-\s*(\d+)u\)\s*>>\s*2\]\s*>>\s*16u\);',
    re.M,
)


def _sh_neg_pairs(source, stage):
    """Coalesce adjacent negative-offset shared pairs in down/downp into one LDS read. Exact."""
    if stage not in ('down', 'downp'):
        return source
    seq = 0

    def repl(m):
        nonlocal seq
        indent, v0, base, off0, v1, off1 = m.groups()
        o0, o1 = int(off0), int(off1)
        if o0 - o1 != 2 or (o0 % 4) != 0 or v0 == v1:
            return m.group(0)
        tmp = f'rrShN{seq}_'
        seq += 1
        return f'{indent}const uint {tmp} = sh[({base} - {o0}u) >> 2];\n{indent}{v0} = {tmp} & 0xffffu;\n{indent}{v1} = {tmp} >> 16u;'

    return _SH_NEG_PAIR.sub(repl, source)


def _post_consts(source, stage):
    """Fold constant log2(10.0) in post. Exact."""
    if stage != 'post':
        return source
    return re.sub(r'f534 = uintBitsToFloat\(0x41200000u\);\s*f49 = lg2_ftz\(f534\);',
                  'f534 = 10.0; f49 = asfloat(0x40549a78u);', source)


def _fast_div_and_m24(source):
    """Replace small-range PTX 64-bit magic div28/div12 and mask quotient stride muls to u24."""
    qs = set()

    def repl28(m):
        qs.add(m.group(7))
        return f'{m.group(1)}{m.group(7)} = (({m.group(3)} & 0xffffffu) * 2341u) >> 16u;'

    def repl12(m):
        qs.add(m.group(6))
        return f'{m.group(1)}{m.group(6)} = (({m.group(3)} & 0xffffffu) * 5462u) >> 16u;'

    out = _DIV28_PTX.sub(repl28, source)
    out = _DIV12_PTX.sub(repl12, out)
    if not qs:
        return source
    pat = re.compile(r'\b(' + '|'.join(re.escape(q) for q in sorted(qs)) + r')\s*\*\s*(12u|28u|48u|96u|224u)\b')
    return pat.sub(r'(\1 & 0xffffffu) * \2', out)


_DOWNP_DEAD_HANDLES = (56, 224, 240, 272, 280, 320, 328, 336, 352, 368, 376)


def _downp_dead_handles(source, stage):
    """Fold always-null texture/surface handles in `downp` to zero.

    Neither runtime_rr2.inc nor runtime_rr2_d3d12.inc ever binds these slots
    (resolve() returns empty, so handle == 0) or sets byte 312 (alpha upscaling
    flag, 0 in downp.args). Folding them lets DXC prune ~1500 lines and 94 dead
    image_loads, dropping downp from V=113/ISA=15.7KB (6w/SIMD) to V=57/ISA=6.9KB
    (12w/SIMD, -158 us on 1440q+particles). Exact (inf dB).
    """
    if stage != 'downp':
        return source
    out = source
    for off in _DOWNP_DEAD_HANDLES:
        out = out.replace(f'PARAM64({off}u)', 'uint64_t(0)')
    out = out.replace('PARAM8(312u)', '0u')
    return out


_POST_GAUSS_START = '    r685 = 4294967295u;\n    rs59 = float16_t(int(r685));\n    rs60 = (rs52 + rs59);\n'
_POST_GAUSS_END = '    f24 = f503 + f446;\n    f25 = f504 + f447;\n'


def _post_roll_gaussian(source, stage):
    """Roll the outer 4x loop of post's 4x4 anisotropic Gaussian splat.

    Unrolled across all 16 taps, LLPC hoists 19 ds_loads up front and spikes
    post to 113 VGPRs (6 wave64/SIMD) solely in that region while the rest of
    the shader stays <= 93 VGPRs. Rolling outer tx=0..3 (guarded by postBlocks
    offset 276 == 0 in both Vulkan/D3D12 runtimes) with inner [unroll] ty=0..3
    preserves exact FMA/add order (inf dB) and drops post to V=71 (10 wave64/SIMD,
    +66.7% occupancy, -116..-132 us @ 1440q, -37 us @ 720p).
    """
    if stage != 'post':
        return source
    a = source.find(_POST_GAUSS_START)
    b = source.find(_POST_GAUSS_END, a) if a >= 0 else -1
    if a < 0 or b < 0:
        return source
    block = source[a:b + len(_POST_GAUSS_END)]
    # Verify exact expected tap signatures before rewriting.
    if (block.count('exp2(') != 32 or block.count('fma(') != 96 or
            'sh[ (r894 + 312u) >> 2]' not in block or
            'sh[ (r901 + 152u) >> 2]' not in block or
            'rs178 = r880.y;' not in block):
        return source
    rolled = (
        '    r685 = 4294967295u;\n'
        '    r835 = 2u;\n'
        '    r885 = r835 - r3;\n'
        '    r785 = 1u;\n'
        '    r886 = r785 - r4;\n'
        '    r887 = r886 + r9;\n'
        '    r888 = r887 * 96u;\n'
        '    r889 = 0u;\n'
        '    r890 = r889 + r888;\n'
        '    r891 = r8 + r885;\n'
        '    r892 = (r891) << (3u);\n'
        '    r893 = r892 + 4294967288u;\n'
        '    r894 = r890 + r893;\n'
        '    r1092 = 0u;\n'
        '    r895 = 2016u;\n'
        '    r896 = r895 + r888;\n'
        '    r897 = r896 + r893;\n'
        '    r898 = 4032u;\n'
        '    r899 = r887 * 48u + r898;\n'
        '    r900 = (r891) << (2u);\n'
        '    r901 = r899 + r900;\n'
        '    r837 = f16vec2(rs53, rs508);\n'
        '    f1744 = uintBitsToFloat(0x00000000u);\n'
        '    const uint rrP4Base_ = r901 - 4u;\n'
        '    f16vec2 rrA0_ = H2(0u), rrA1_ = H2(0u), rrA2_ = H2(0u), rrA3_ = H2(0u), rrA4_ = H2(0u), rrA5_ = H2(0u);\n'
        '    f24 = 0.0; f25 = 0.0;\n'
        '    [loop] for (uint tx_ = 0u; tx_ < (4u + rrB0.Load(276u)); ++tx_) {\n'
        '        const float16_t dx_ = rs52 + float16_t(int(tx_) - 1);\n'
        '        const float16_t dx2_ = dx_ * dx_;\n'
        '        const f16vec2 dxv_ = f16vec2(dx_, dx_);\n'
        '        [unroll] for (uint ty_ = 0u; ty_ < 4u; ++ty_) {\n'
        '            const uint off8_ = tx_ * 8u + ty_ * 96u;\n'
        '            const uint off4_ = tx_ * 4u + ty_ * 48u;\n'
        '            const uint s0_ = sh[(r894 + off8_) >> 2];\n'
        '            const uint s1_ = sh[(r894 + off8_ + 4u) >> 2];\n'
        '            const uint s2_ = sh[(r897 + off8_) >> 2];\n'
        '            const uint s3_ = sh[(r897 + off8_ + 4u) >> 2];\n'
        '            const uint s4_ = sh[(rrP4Base_ + off4_) >> 2];\n'
        '            const float16_t yo_ = float16_t(int(ty_) - 1);\n'
        '            const f16vec2 dy_ = r837 + f16vec2(yo_, yo_);\n'
        '            const f16vec2 a_ = (dy_ * dy_) * f16vec2(H(s4_ & 0xffffu), H(s4_ & 0xffffu));\n'
        '            const float16_t bx_ = dx2_ * H(s3_ >> 16u);\n'
        '            const f16vec2 c_ = f16vec2(bx_, bx_) + a_;\n'
        '            const f16vec2 d_ = (dxv_ * dy_) * f16vec2(H(s4_ >> 16u), H(s4_ >> 16u));\n'
        '            const f16vec2 e_ = c_ + d_;\n'
        '            const float w0_ = exp2(float(e_.x));\n'
        '            const float w1_ = exp2(float(e_.y));\n'
        '            const f16vec2 wh_ = f16vec2(float16_t(w0_), float16_t(w1_));\n'
        '            rrA0_ = fma(wh_, f16vec2(H(s0_ & 0xffffu), H(s0_ & 0xffffu)), rrA0_);\n'
        '            rrA1_ = fma(wh_, f16vec2(H(s0_ >> 16u), H(s0_ >> 16u)), rrA1_);\n'
        '            rrA2_ = fma(wh_, f16vec2(H(s1_ & 0xffffu), H(s1_ & 0xffffu)), rrA2_);\n'
        '            rrA3_ = fma(wh_, f16vec2(H(s1_ >> 16u), H(s1_ >> 16u)), rrA3_);\n'
        '            rrA4_ = fma(wh_, f16vec2(H(s2_ & 0xffffu), H(s2_ & 0xffffu)), rrA4_);\n'
        '            rrA5_ = fma(wh_, f16vec2(H(s2_ >> 16u), H(s2_ >> 16u)), rrA5_);\n'
        '            f24 = f24 + w0_;\n'
        '            f25 = f25 + w1_;\n'
        '        }\n'
        '    }\n'
        '    rs167 = rrA0_.x; rs170 = rrA0_.y;\n'
        '    rs168 = rrA1_.x; rs171 = rrA1_.y;\n'
        '    rs169 = rrA2_.x; rs172 = rrA2_.y;\n'
        '    rs173 = rrA3_.x; rs176 = rrA3_.y;\n'
        '    rs174 = rrA4_.x; rs177 = rrA4_.y;\n'
        '    rs175 = rrA5_.x; rs178 = rrA5_.y;\n'
    )
    return source[:a] + rolled + source[b + len(_POST_GAUSS_END):]


_ENC0G_DEAD_HANDLES = (208, 304, 320, 352, 1040, 1056, 1064)


_ENC0G_2W_OLD_HALF2 = '    r242 = uint(r16275 + 32u);'
_ENC0G_2W_OLD_HALF2_ALT = '    r242 = r16275 + 32u;'
_ENC0G_2W_STORE_HEAD = '    if (rr2_valid) {\n        const uint l_ = gl_SubgroupInvocationID, g_ = l_ >> 2u, t_ = l_ & 3u;\n'
_ENC0_OLD_SAVED = (
    '            rs138 = uint16BitsToFloat16(uint16_t(rrB2.Load<uint>((rr2_rec + 1024u + 6u * l_ + 0u) * 4u)));\n'
    '            rs139 = uint16BitsToFloat16(uint16_t(rrB2.Load<uint>((rr2_rec + 1024u + 6u * l_ + 1u) * 4u)));\n'
    '            rs140 = uint16BitsToFloat16(uint16_t(rrB2.Load<uint>((rr2_rec + 1024u + 6u * l_ + 2u) * 4u)));\n'
    '            rs253 = uint16BitsToFloat16(uint16_t(rrB2.Load<uint>((rr2_rec + 1024u + 6u * l_ + 3u) * 4u)));\n'
    '            rs254 = uint16BitsToFloat16(uint16_t(rrB2.Load<uint>((rr2_rec + 1024u + 6u * l_ + 4u) * 4u)));\n'
    '            rs255 = uint16BitsToFloat16(uint16_t(rrB2.Load<uint>((rr2_rec + 1024u + 6u * l_ + 5u) * 4u)));'
)
_ENC0_NEW_SAVED = (
    '            const uint3 rrSv_ = rrB2.Load3((rr2_rec + 1024u + 3u * l_) * 4u);\n'
    '            rs138 = uint16BitsToFloat16(uint16_t(rrSv_.x & 0xffffu));\n'
    '            rs139 = uint16BitsToFloat16(uint16_t(rrSv_.x >> 16u));\n'
    '            rs140 = uint16BitsToFloat16(uint16_t(rrSv_.y & 0xffffu));\n'
    '            rs253 = uint16BitsToFloat16(uint16_t(rrSv_.y >> 16u));\n'
    '            rs254 = uint16BitsToFloat16(uint16_t(rrSv_.z & 0xffffu));\n'
    '            rs255 = uint16BitsToFloat16(uint16_t(rrSv_.z >> 16u));'
)


def _enc0g_2w_pack(source, stage):
    """Split enc0g's 2x-unrolled 32-thread gather into 2 wave32/WG (64 threads)
    with LDS-coalesced Store4 writes and packed saved-half record (192->96 words).

    Folds 7 always-null PARAM64 handles, halves ISA (38.2->19.2 KB, fits 32 KB L0 I$),
    drops VGPRs 103->74 (16w/SIMD), and replaces 34 scattered stores with 5 linear Store4s.
    Paired with `_enc0_pack_saved` on `enc0`. Bit-exact (inf dB, -242 us on enc0 @ 1440q).
    """
    if stage != 'enc0g':
        return source
    if ('#define D4R_THREADS 32' not in source or
            '#define D4R_WORKGROUP_SIZE (32), (1), (1)' not in source or
            'shared uint sh[1];' not in source or
            'r501 = uint( (gl_LocalInvocationIndex % 32u));' not in source):
        return source
    m_start = source.find(_ENC0G_2W_OLD_HALF2)
    if m_start < 0:
        m_start = source.find(_ENC0G_2W_OLD_HALF2_ALT)
    m_end = source.find(_ENC0G_2W_STORE_HEAD, m_start) if m_start >= 0 else -1
    tail_end = source.find('\n#define D4R_HLSL_INIT_CALL', m_end) if m_end >= 0 else -1
    if m_start < 0 or m_end < 0 or tail_end < 0:
        return source
    store_blk = source[m_end:tail_end]
    # Verify expected 16 half-1 feature registers and 3 saved half registers before rewriting. The stores' values
    # may be parenthesised: gen_rr2_enc0.py writes them through RR2_RECW(w), which is (w) outside RR_GFX11.
    if (not re.search(r'\br241\)*;', store_blk) or 'float16BitsToUint16(rs138)' not in store_blk or
            'float16BitsToUint16(rs255)' not in store_blk):
        return source
    out = source.replace('#define D4R_THREADS 32', '#define D4R_THREADS 64', 1)
    out = out.replace('#define D4R_WORKGROUP_SIZE (32), (1), (1)', '#define D4R_WORKGROUP_SIZE (64), (1), (1)', 1)
    out = out.replace('shared uint sh[1];', 'shared uint sh[1];\nshared uint rrXfSt_[1216];', 1)
    out = out.replace(
        'r501 = uint( (gl_LocalInvocationIndex % 32u));',
        'const uint rr2_half = gl_LocalInvocationIndex >> 5u;\n    r501 = (gl_LocalInvocationIndex & 31u) + (rr2_half << 5u);',
        1,
    )
    m_start = out.find(_ENC0G_2W_OLD_HALF2)
    if m_start < 0:
        m_start = out.find(_ENC0G_2W_OLD_HALF2_ALT)
    tail_end = out.find('\n#define D4R_HLSL_INIT_CALL', m_start)
    new_tail = (
        '    }\n'
        '    if (rr2_valid) {\n'
        '        const uint l_ = gl_SubgroupInvocationID, g_ = l_ >> 2u, t_ = l_ & 3u, '
        'h32_ = (gl_LocalInvocationIndex >> 5u) * 32u, h3_ = (gl_LocalInvocationIndex >> 5u) * 3u;\n'
        '        const uint b0_ = rr2_uninter(h32_ + 0u + g_) * 16u + t_;\n'
        '        const uint b1_ = rr2_uninter(h32_ + 8u + g_) * 16u + t_;\n'
        '        const uint b2_ = rr2_uninter(h32_ + 16u + g_) * 16u + t_;\n'
        '        const uint b3_ = rr2_uninter(h32_ + 24u + g_) * 16u + t_;\n'
        '        rrXfSt_[b0_ + 0u] = r226; rrXfSt_[b1_ + 0u] = r227;\n'
        '        rrXfSt_[b0_ + 4u] = r230; rrXfSt_[b1_ + 4u] = r231;\n'
        '        rrXfSt_[b0_ + 8u] = r234; rrXfSt_[b1_ + 8u] = r235;\n'
        '        rrXfSt_[b0_ + 12u] = r238; rrXfSt_[b1_ + 12u] = r239;\n'
        '        rrXfSt_[b2_ + 0u] = r228; rrXfSt_[b3_ + 0u] = r229;\n'
        '        rrXfSt_[b2_ + 4u] = r232; rrXfSt_[b3_ + 4u] = r233;\n'
        '        rrXfSt_[b2_ + 8u] = r236; rrXfSt_[b3_ + 8u] = r237;\n'
        '        rrXfSt_[b2_ + 12u] = r240; rrXfSt_[b3_ + 12u] = r241;\n'
        '        rrXfSt_[1024u + 6u * l_ + h3_ + 0u] = uint(float16BitsToUint16(rs138));\n'
        '        rrXfSt_[1024u + 6u * l_ + h3_ + 1u] = uint(float16BitsToUint16(rs139));\n'
        '        rrXfSt_[1024u + 6u * l_ + h3_ + 2u] = uint(float16BitsToUint16(rs140));\n'
        '    }\n'
        '    barrier();\n'
        '    if (rr2_valid) {\n'
        '        const uint tid_ = gl_LocalInvocationIndex;\n'
        '        [unroll] for (uint k_ = 0u; k_ < 4u; ++k_) {\n'
        '            const uint w_ = (k_ * 64u + tid_) * 4u;\n'
        '            rrB2.Store4((rr2_rec + w_) * 4u, uint4(rrXfSt_[w_], rrXfSt_[w_ + 1u], rrXfSt_[w_ + 2u], rrXfSt_[w_ + 3u]));\n'
        '        }\n'
        '        if (tid_ < 24u) {\n'
        '            const uint s_ = 1024u + tid_ * 8u;\n'
        '            const uint p0_ = rrXfSt_[s_ + 0u] | (rrXfSt_[s_ + 1u] << 16u);\n'
        '            const uint p1_ = rrXfSt_[s_ + 2u] | (rrXfSt_[s_ + 3u] << 16u);\n'
        '            const uint p2_ = rrXfSt_[s_ + 4u] | (rrXfSt_[s_ + 5u] << 16u);\n'
        '            const uint p3_ = rrXfSt_[s_ + 6u] | (rrXfSt_[s_ + 7u] << 16u);\n'
        '            rrB2.Store4((rr2_rec + 1024u + tid_ * 4u) * 4u, uint4(p0_, p1_, p2_, p3_));\n'
        '        }\n'
        '    }\n'
        '}\n'
    )
    out = out[:m_start] + new_tail + out[tail_end:]
    for off in _ENC0G_DEAD_HANDLES:
        out = out.replace(f'PARAM64({off}u)', 'uint64_t(0)')
    return out


def _enc0_pack_saved(source, stage):
    """Unpack the 6 saved halfs written by `_enc0g_2w_pack` via one `rrB2.Load3`."""
    if stage != 'enc0' or _ENC0_OLD_SAVED not in source:
        return source
    return source.replace(_ENC0_OLD_SAVED, _ENC0_NEW_SAVED, 1)


_ENC0G_2W_STORE_TAIL = (
    '    barrier();\n'
    '    if (rr2_valid) {\n'
    '        const uint tid_ = gl_LocalInvocationIndex;\n'
    '        [unroll] for (uint k_ = 0u; k_ < 4u; ++k_) {\n'
    '            const uint w_ = (k_ * 64u + tid_) * 4u;\n'
    '            rrB2.Store4((rr2_rec + w_) * 4u, uint4(rrXfSt_[w_], rrXfSt_[w_ + 1u], rrXfSt_[w_ + 2u], rrXfSt_[w_ + 3u]));\n'
    '        }\n'
    '        if (tid_ < 24u) {\n'
    '            const uint s_ = 1024u + tid_ * 8u;\n'
    '            const uint p0_ = rrXfSt_[s_ + 0u] | (rrXfSt_[s_ + 1u] << 16u);\n'
    '            const uint p1_ = rrXfSt_[s_ + 2u] | (rrXfSt_[s_ + 3u] << 16u);\n'
    '            const uint p2_ = rrXfSt_[s_ + 4u] | (rrXfSt_[s_ + 5u] << 16u);\n'
    '            const uint p3_ = rrXfSt_[s_ + 6u] | (rrXfSt_[s_ + 7u] << 16u);\n'
    '            rrB2.Store4((rr2_rec + 1024u + tid_ * 4u) * 4u, uint4(p0_, p1_, p2_, p3_));\n'
    '        }\n'
    '    }'
)

_ENC0_EMBED_BLK = re.compile(
    r'\{\s*RRByte rr_byte_fb_\d+\[4\] = \(RRByte\[4\]\)0;.*?'
    r'XT\[\(\(wv \* 160u \+ 4u \* m\)[^\n]+\n\s*\}\s*\}\s*barrier\(\);',
    re.S,
)


def enc0g_micro_embed(source, stage, offsets=(0, 2304, 2560, 3584, 7424)):
    """Move enc0's 16-WMMA embed (XF -> XT) into enc0g directly from LDS `rrXfSt_`,
    writing 512 uint XT + 96 uint packed saved halfs (608 uint = 2,432 B vs 4,480 B,
    -45.7% VRAM traffic, r1216 -> r608). Requires Double-K `weights-enc0m-dx.bin` bound
    on enc0g and paired `enc0_load_xt` on enc0. 100% bit-exact (inf dB, -386 us Q / -244 us B / -131 us P)."""
    if stage != 'enc0g' or _ENC0G_2W_STORE_TAIL not in source or 'rr2_base / 4u + 1216u *' not in source:
        return source, False
    w_ewd0, w_ebd0_f, w_ewu0, ebranch, w_ebu_f = offsets
    out = source
    if 'ByteAddressBuffer rrB1' not in out:
        out = out.replace('RWByteAddressBuffer rrB2 : register(u2);',
                          'ByteAddressBuffer rrB1 : register(t1);\nRWByteAddressBuffer rrB2 : register(u2);', 1)
    new_tail = (
        '    barrier();\n'
        '    if (rr2_valid) {\n'
        '        const uint tid_ = gl_LocalInvocationIndex;\n'
        '        const uint wv_ = gl_SubgroupID, lane_ = gl_SubgroupInvocationID;\n'
        '        const uint hl_ = lane_ >> 4u, col_ = lane_ & 15u;\n'
        f'        const uint EBRANCH_ = {ebranch}u;\n'
        '        [loop] for (uint sub_ = 0u; sub_ < (2u + (rrB0.Load(0u) >> 31u)); ++sub_) {\n'
        '            const uint w_ = wv_ * 2u + sub_;\n'
        '            RRByte fb_[4];\n'
        '            [unroll] for (uint kt_ = 0u; kt_ < 4u; ++kt_) {\n'
        '                const uint a_ = (w_ * 256u + 4u * kt_) + col_ * 16u + (hl_ * 2u);\n'
        '                fb_[kt_] = uint2(rrXfSt_[a_], rrXfSt_[a_ + 1u]);\n'
        '            }\n'
        '            RRFloat X_[2];\n'
        '            [unroll] for (uint m_ = 0u; m_ < 2u; ++m_)\n'
        '                [unroll] for (uint i_ = 0u; i_ < 8u; ++i_)\n'
        f'                    X_[m_][i_] = rrB1.Load<float>(({w_ebu_f}u / 4u + (16u * m_ + 8u * hl_ + i_)) * 4u);\n'
        '            [unroll] for (uint br_ = 0u; br_ < 2u; ++br_) {\n'
        '                RRByte Hb_[2];\n'
        '                [unroll] for (uint c_ = 0u; c_ < 2u; ++c_) {\n'
        '                    RRFloat h_;\n'
        '                    [unroll] for (uint i_ = 0u; i_ < 8u; ++i_)\n'
        f'                        h_[i_] = rrB1.Load<float>((({w_ebd0_f}u + EBRANCH_ * br_) / 4u + (16u * c_ + 8u * hl_ + i_)) * 4u);\n'
        f'                    const uint4 d0_ = rrB1.Load4((({w_ewd0}u + EBRANCH_ * br_) + 256u * (c_ * 4u + 0u)) + lane_ * 16u);\n'
        f'                    const uint4 d1_ = rrB1.Load4((({w_ewd0}u + EBRANCH_ * br_) + 256u * (c_ * 4u + 2u)) + lane_ * 16u);\n'
        '                    h_ = rrMma(d0_.zw, fb_[1], rrMma(d0_.xy, fb_[0], h_));\n'
        '                    h_ = rrMma(d1_.zw, fb_[3], rrMma(d1_.xy, fb_[2], h_));\n'
        '                    RRFloat rrS_;\n'
        '                    [unroll] for (uint i_ = 0u; i_ < 8u; i_ += 2u) {\n'
        '                        const float2 xv_ = float2(h_[i_], h_[i_ + 1u]);\n'
        '                        const float2 yv_ = clamp(xv_, float2(-2.0, -2.0), float2(2.0, 2.0));\n'
        '                        const float2 gv_ = fma(yv_, fma(-abs(yv_), float2(0.0810546875, 0.0810546875), float2(0.412109375, 0.412109375)), float2(0.5, 0.5));\n'
        '                        const float2 pv_ = xv_ * gv_;\n'
        '                        rrS_[i_] = pv_.x; rrS_[i_ + 1u] = pv_.y;\n'
        '                    }\n'
        '                    Hb_[c_] = rrQuantSet(rrS_);\n'
        '                }\n'
        f'                const uint4 u0_ = rrB1.Load4((({w_ewu0}u + EBRANCH_ * br_) + 0u) + lane_ * 16u);\n'
        f'                const uint4 u1_ = rrB1.Load4((({w_ewu0}u + EBRANCH_ * br_) + 512u) + lane_ * 16u);\n'
        '                X_[0] = rrMma(u0_.zw, Hb_[1], rrMma(u0_.xy, Hb_[0], X_[0]));\n'
        '                X_[1] = rrMma(u1_.zw, Hb_[1], rrMma(u1_.xy, Hb_[0], X_[1]));\n'
        '            }\n'
        '            const RRByte q0_ = rrQuantMatrix(X_[0], false);\n'
        '            const RRByte q1_ = rrQuantMatrix(X_[1], false);\n'
        '            rrB2.Store4((rr2_rec + w_ * 128u + lane_ * 4u) * 4u, uint4(q0_.x, q0_.y, q1_.x, q1_.y));\n'
        '        }\n'
        '        if (tid_ < 24u) {\n'
        '            const uint s_ = 1024u + tid_ * 8u;\n'
        '            const uint p0_ = rrXfSt_[s_ + 0u] | (rrXfSt_[s_ + 1u] << 16u);\n'
        '            const uint p1_ = rrXfSt_[s_ + 2u] | (rrXfSt_[s_ + 3u] << 16u);\n'
        '            const uint p2_ = rrXfSt_[s_ + 4u] | (rrXfSt_[s_ + 5u] << 16u);\n'
        '            const uint p3_ = rrXfSt_[s_ + 6u] | (rrXfSt_[s_ + 7u] << 16u);\n'
        '            rrB2.Store4((rr2_rec + 512u + tid_ * 4u) * 4u, uint4(p0_, p1_, p2_, p3_));\n'
        '        }\n'
        '    }'
    )
    out = out.replace(_ENC0G_2W_STORE_TAIL, new_tail, 1)
    out = out.replace('rr2_base / 4u + 1216u *', 'rr2_base / 4u + 608u *', 1)
    return out, True


def enc0_load_xt(source, stage):
    """Paired with `enc0g_micro_embed`: replace enc0's embed prologue with a single
    coalesced `rrB2.Load4` into padded `XT[64 * 10]` and shrink record stride 1216 -> 608."""
    if stage != 'enc0' or 'rr2_base / 4u + 1216u *' not in source:
        return source, False
    if 'rrB2.Load3((rr2_rec + 1024u + 3u * l_) * 4u)' not in source:
        return source, False
    m = _ENC0_EMBED_BLK.search(source)
    if not m:
        return source, False
    new_emb = (
        '{\n'
        '        const uint4 rrXt_ = rrB2.Load4((rr2_xf + wv * 128u + lane * 4u) * 4u);\n'
        '        const uint rrXa_ = wv * 160u + col * 10u + hl * 2u;\n'
        '        XT[rrXa_] = rrXt_.x; XT[rrXa_ + 1u] = rrXt_.y;\n'
        '        XT[rrXa_ + 4u] = rrXt_.z; XT[rrXa_ + 5u] = rrXt_.w;\n'
        '    }\n'
        '    barrier();'
    )
    out = source[:m.start()] + new_emb + source[m.end():]
    out = out.replace('rr2_base / 4u + 1216u *', 'rr2_base / 4u + 608u *', 1)
    out = out.replace('rrB2.Load3((rr2_rec + 1024u + 3u * l_) * 4u)',
                      'rrB2.Load3((rr2_rec + 512u + 3u * l_) * 4u)', 1)
    return out, True


_QUNORM8_ISNAN = re.compile(
    r'vec4 q_unorm8\(vec4 v\)\s*\{\s*v = clamp\(mix\(v, vec4\(0\.0\), isnan\(v\)\), vec4\(0\.0\), vec4\(1\.0\)\);'
)


def _dec01_qunorm8_exact(source, stage):
    """Drop redundant isnan() guard in dec0_1's q_unorm8: min(max(v, 0), 1) maps NaN -> 0
    on gfx12 hardware (v_max_f32/v_min_f32 IEEE-754-2008). Saves 53 insns (-8.5 us Q), inf dB."""
    if stage != 'dec0_1':
        return source
    return _QUNORM8_ISNAN.sub('vec4 q_unorm8(vec4 v) {\n    v = min(max(v, vec4(0.0)), vec4(1.0));', source, count=1)


def optimize(source, stage, exact_only=False, fast_approx=False):
    """Peephole-optimize translated RR pixel HLSL (bindings unchanged).

    `stage` selects the context, but every rule is safe for any translated
    stage that includes rr_wmma.hlsli; only the shapes present change.
    When `exact_only` is True, approximate rewrites (such as `_native_tanh`)
    are skipped so the output remains 100% bit-exact. Non-exact FP16 exp2/T48
    rewrites stay strictly opt-in behind `fast_approx=True` (`D4R_F_FAST_APPROX=1`).
    """
    if not source or 'rr_wmma.hlsli' not in source:
        return source
    source = _native_texture_loads(source)
    if not exact_only:
        source = _native_tanh(source)
    source = _dec01_qunorm8_exact(source, stage)
    source = _downp_dead_handles(source, stage)
    source = _fold_unused_counters(source, stage)
    source = _shift_guards(source)
    source = _bitcast(source)
    source = _half_roundtrips(source)
    source = _codec(source)
    source = _packed_encode(source)
    source = _fold_zero_e4w(source)
    source = _batch_e4_uniform(source)
    source = _pair_accessors(source)
    source = _ga16_pairs(source)
    source = _ga32_direct_pairs(source)
    if stage not in ('post', 'dec0_1'):
        source = _quad_32_loads(source)
    source = _store_pairs(source)
    source = _fast_div_and_m24(source)
    types = _declarations(source)
    source = _drop_redundant_casts(source, types)
    source = _rewrite_assignments(source, types)
    source = _collapse_masks(source)
    source = _shared_pairs(source)
    types = _declarations(source)
    source = _rewrite_assignments(source, types)
    source = _collapse_masks(source)
    source = _drop_high_half_masks(source, types)
    source = _drop_redundant_casts(source, types)
    source = _collapse_masks(source)
    source = _truncating_masks(source)
    source = _fold_zero_e4w(source)
    source = _batch_e4_uniform(source)
    source = _const_fold_f16(source, stage)
    source = _sh_neg_pairs(source, stage)
    source = _fast_div_and_m24(source)
    source = _post_consts(source, stage)
    source = _post_roll_gaussian(source, stage)
    if not exact_only:
        source = _enc0g_2w_pack(source, stage)
        source = _enc0_pack_saved(source, stage)
        if fast_approx:
            source = _dec01_native_exp16(source, stage)
            source = _post_exp16_and_sec_bilinear(source, stage)
            if stage in ('enc0g', 'dec0_1'):
                source = source.replace('#define D4R_RNE16_EXTERNAL 1', '#define D4R_NATIVE_HALF 1', 1)
        elif stage == 'post' and os.environ.get('D4R_F_STRICT_POST') != '1':
            source = _post_exp16_and_sec_bilinear(source, stage)
            source = _post_still_wave_fastpath(source, stage)
        else:
            source = _post_still_wave_fastpath(source, stage)
        # (measured on RDNA4 only: the exact builds, RDNA3's among them, keep their shaders)
        source = _enc0g_t144_center_depth(source, stage)
        source = _enc0_downsample_2wave(source, stage)
    return source


_DEC01_ISIG_RE = re.compile(
    r'(f\d+) = float\((rs\d+)\);\s*'
    r'(f\d+) = \1 \* uintBitsToFloat\(0xBFB8AA3Bu\);\s*'
    r'(f\d+) = exp2\(\3\);\s*'
    r'(f\d+) = \4 \+ uintBitsToFloat\(0x3F800000u\);\s*'
    r'(f\d+) = f\d+ \* rcp_a\(\5\);\s*'
    r'(rs\d+) = \(float16_t\(\(\6\)\)\);'
)

_POST_CR_HIST_RE = re.compile(
    r'rd\d+ = uint64_t\(PARAM64\(48u\)\);\s*'
    r'f\d+ = uintBitsToFloat\(PARAM32\(160u\)\);\s*'
    r'f\d+ = uintBitsToFloat\(PARAM32\(164u\)\);\s*'
    r'f\d+ = (f\d+) \+ uintBitsToFloat\(0xBF000000u\);\s*'
    r'f\d+ = floor\(f\d+\);\s*'
    r'f\d+ = (f\d+) \+ uintBitsToFloat\(0xBF000000u\);\s*'
    r'.*?'
    r'f\d+ = rcp_a\(f\d+\);\s*'
    r'(f\d+) = f\d+ \* f\d+;\s*'
    r'(f\d+) = f\d+ \* f\d+;\s*'
    r'(f\d+) = f\d+ \* f\d+;',
    re.S,
)


def _dec01_native_exp16(source, stage):
    """Use native RDNA4 f16 exp2 and f16 sigmoid on dec0_1 when exact_only is False."""
    if stage != 'dec0_1':
        return source
    t = re.sub(r'\(float16_t\(\(exp2\(float\((rs\d+)\)\)\)\)\)', r'exp2(\1)', source)
    old_sig = 'float16_t sig(float16_t v) { return rcp16(exp2(float(v) * - 1.4426950216293335) + 1.0); }'
    new_sig = 'float16_t sig(float16_t v) { return float16_t(1.0h) / (exp2(v * float16_t(-1.442695h)) + float16_t(1.0h)); }'
    if old_sig in t:
        t = t.replace(old_sig, new_sig, 1)
    t = _DEC01_ISIG_RE.sub(r'\7 = sig(\2);', t)
    return t


def _post_exp16_and_sec_bilinear(source, stage):
    """Use native f16vec2 exp2 in the 4x4 Gaussian filter and 1-tap hardware bilinear T48
    for the 6 secondary/tertiary/quaternary MV history lookups (keeping primary MV blocks 0,4
    as 5-tap Catmull-Rom) on Preset F post.hlsl."""
    if stage != 'post':
        return source
    t = source
    old_exp = (
        '            const float w0_ = exp2(float(e_.x));\n'
        '            const float w1_ = exp2(float(e_.y));\n'
        '            const f16vec2 wh_ = f16vec2(float16_t(w0_), float16_t(w1_));\n'
    )
    new_exp = (
        '            const f16vec2 wh_ = exp2(e_);\n'
        '            const float w0_ = float(wh_.x);\n'
        '            const float w1_ = float(wh_.y);\n'
    )
    if old_exp in t:
        t = t.replace(old_exp, new_exp, 1)
    matches = _POST_CR_HIST_RE.findall(t)
    if len(matches) == 8:
        sec_blocks = {1, 2, 3, 5, 6, 7}
        idx = [0]
        def _repl(m):
            i = idx[0]
            idx[0] += 1
            if i not in sec_blocks:
                return m.group(0)
            xvar, yvar, out_b, out_g, out_r = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
            return (
                f'{{ const vec4 rrHb_ = textureLod(T48, vec2({xvar} * uintBitsToFloat(PARAM32(160u)), '
                f'{yvar} * uintBitsToFloat(PARAM32(164u))), 0.0);\n'
                f'                    {out_r} = rrHb_.x; {out_g} = rrHb_.y; {out_b} = rrHb_.z; }}'
            )
        t = _POST_CR_HIST_RE.sub(_repl, t)
    return t


_POST_1X_STAGE = re.compile(
    r'    r11 = \(\(r54 & 0xffffffu\) \* 5462u\) >> 16u;\n'
    r'    r58 = \(r11 & 0xffffffu\) \* 12u;\n'
    r'    r10 = r54 - r58;\n'
    r'(.*?)'
    r'    p3 = \(int\(r54\) > 251\);\n'
    r'    if \(! \(p3\)\)\n'
    r'    \{\n'
    r'(.*?)'
    r'        r67 = \(r11 & 0xffffffu\) \* 96u;\n'
    r'(.*?)'
    r'        r72 = 2016u;\n'
    r'(.*?)'
    r'        r75 = 4032u;\n'
    r'        r76 = \(r11 & 0xffffffu\) \* 48u \+ r75;\n'
    r'(.*?)'
    r'    \}\n',
    re.S,
)


def post_1x_cache(source):
    """Expand post.hlsl's shared-memory render cache from 12x21 (5040 B, max 0.50x)
    to 16x28 (8960 B, 2-pass, max 0.75x) for opt-in D4R_RR2_POST_SCALE=1 (iw=ow, ih=oh).
    Returns (rewritten_source, ok)."""
    if 'shared uint sh[1260];' not in source:
        return source, False
    m = _POST_1X_STAGE.search(source)
    if not m:
        return source, False
    t = source.replace('shared uint sh[1260];', 'shared uint sh[2240];', 1)
    m = _POST_1X_STAGE.search(t)
    g1, g2, g3, g4, g5 = m.groups()
    new_stage = (
        '    for (uint rrPass_ = 0u; rrPass_ < 2u; ++rrPass_)\n'
        '    {\n'
        '        const uint rrIdx_ = r54 + rrPass_ * 256u;\n'
        '        if (rrIdx_ < 448u)\n'
        '        {\n'
        '            r11 = rrIdx_ >> 4u;\n'
        '            r10 = rrIdx_ & 15u;\n'
        + g1 + g2
        + '            r67 = r11 * 128u;\n'
        + g3
        + '            r72 = 3584u;\n'
        + g4
        + '            r75 = 7168u;\n'
        + '            r76 = r11 * 64u + r75;\n'
        + g5
        + '        }\n'
        '    }\n'
    )
    t = t[:m.start()] + new_stage + t[m.end():]
    reps = (
        ('r888 = r887 * 96u;', 'r888 = r887 * 128u;'),
        ('r895 = 2016u;', 'r895 = 3584u;'),
        ('r898 = 4032u;', 'r898 = 7168u;'),
        ('r899 = r887 * 48u + r898;', 'r899 = r887 * 64u + r898;'),
        ('const uint off8_ = tx_ * 8u + ty_ * 96u;', 'const uint off8_ = tx_ * 8u + ty_ * 128u;'),
        ('const uint off4_ = tx_ * 4u + ty_ * 48u;', 'const uint off4_ = tx_ * 4u + ty_ * 64u;'),
    )
    for old, new in reps:
        if old not in t:
            return source, False
        t = t.replace(old, new, 1)
    return t, True


_POST_BICUBIC_BLOCK = re.compile(
    r'(?P<indent>[ \t]+)(?P<invx>f\d+) = uintBitsToFloat\(PARAM32\(160u\)\);\n'
    r'(?P=indent)(?P<invy>f\d+) = uintBitsToFloat\(PARAM32\(164u\)\);\n'
    r'(?:(?P=indent)[^\n]+\n){4}'
    r'(?P=indent)(?P<bx>f\d+) = f\d+ \+ uintBitsToFloat\(0x3F000000u\);\n'
    r'(?P=indent)(?P<by>f\d+) = f\d+ \+ uintBitsToFloat\(0x3F000000u\);\n'
    r'(?P<mid>(?:(?P=indent)[^\n]+\n){4})'
    r'(?P<rx_tail>'
    r'(?P=indent)r\d+ = uint\(clamp\(trunc\(f\d+\), 0\.0, 4294967040\.0\)\);\n'
    r'(?P=indent)(?P<rx>r\d+) = uint\(min\(r\d+, 512u\)\);\n'
    r'(?P=indent)rd\d+ = uint64_t\(uint64_t\(r\d+ \* 16u\)\);\n'
    r'(?P=indent)rd\d+ = uint64_t\((?:uint64_t\()?0u(?:l)?\)?\);\n'
    r'(?P=indent)rd\d+ = uint64_t\(uint64_t\(uint\(rd\d+\) \+ uint\(rd\d+\)\)\);\n'
    r'(?P=indent)f\d+ = uintBitsToFloat\(GW32\([^\n]+\n'
    r'(?P=indent)f\d+ = uintBitsToFloat\(GW32\([^\n]+\n'
    r'(?P=indent)f\d+ = uintBitsToFloat\(GW32\([^\n]+\n'
    r'(?P=indent)f\d+ = uintBitsToFloat\(GW32\([^\n]+\n'
    r'(?P=indent)f\d+ = min\(max\(f\d+, 0\.0\), 1\.0\);\n'
    r'(?P=indent)f\d+ = fma\(f\d+, uintBitsToFloat\(0x44000000u\), uintBitsToFloat\(0x3F000000u\)\);\n'
    r'(?P=indent)r\d+ = uint\(clamp\(trunc\(f\d+\), 0\.0, 4294967040\.0\)\);\n'
    r'(?P=indent)(?P<ry>r\d+) = uint\(min\(r\d+, 512u\)\);\n'
    r'(?:(?P=indent)[^\n]+\n){30,100}?'
    r'(?P=indent)f\d+ = rcp_a\(f\d+\);\n'
    r'(?P=indent)(?P<o2>f\d+) = f\d+ \* f\d+;\n'
    r'(?P=indent)(?P<o1>f\d+) = f\d+ \* f\d+;\n'
    r'(?P=indent)(?P<o0>f\d+) = f\d+ \* f\d+;\n)'
)


def _post_still_wave_fastpath(source, stage):
    """Wave-uniform integer-phase fastpath for Catmull-Rom blocks in post (inf dB, -282..-301 us @ 4K)."""
    if stage != 'post' or 'WaveActiveAllTrue(' in source:
        return source
    matches = list(_POST_BICUBIC_BLOCK.finditer(source))
    if len(matches) not in (2, 8):
        return source
    out = source
    for m in reversed(matches):
        ind = m.group('indent')
        rx_tail = m.group('rx_tail')
        ry_line = f"{ind}{m.group('ry')} = uint(min("
        ry_pos = rx_tail.find(ry_line)
        if ry_pos < 0:
            return source
        ry_end = rx_tail.index('\n', ry_pos) + 1
        head_lines = rx_tail[:ry_end]
        gw1_m = re.search(
            rf'({re.escape(ind)}rd\d+ = uint64_t\(uint64_t\(r\d+ \* 16u\)\);\n'
            rf'{re.escape(ind)}rd\d+ = uint64_t\((?:uint64_t\()?0u(?:l)?\)?\);\n'
            rf'{re.escape(ind)}rd\d+ = uint64_t\(uint64_t\(uint\(rd\d+\) \+ uint\(rd\d+\)\)\);\n'
            rf'(?:{re.escape(ind)}f\d+ = uintBitsToFloat\(GW32\([^\n]+\n){{4}})',
            head_lines,
        )
        if not gw1_m:
            return source
        head_no_gw1 = head_lines[:gw1_m.start()] + head_lines[gw1_m.end():]
        else_body = gw1_m.group(1) + rx_tail[ry_end:]
        else_indented = '\n'.join(('    ' + line if line else line) for line in else_body.splitlines()) + '\n'
        fast_block = (
            f"{ind}if (WaveActiveAllTrue(({m.group('rx')} | {m.group('ry')}) == 0u)) {{\n"
            f"{ind}    const vec4 rrStill_ = textureLod(T48, vec2({m.group('invx')} * {m.group('bx')}, "
            f"{m.group('invy')} * {m.group('by')}), 0.0);\n"
            f"{ind}    {m.group('o0')} = rrStill_[0];\n"
            f"{ind}    {m.group('o1')} = rrStill_[1];\n"
            f"{ind}    {m.group('o2')} = rrStill_[2];\n"
            f"{ind}}} else {{\n"
            f"{else_indented}"
            f"{ind}}}\n"
        )
        out = out[:m.start('rx_tail')] + head_no_gw1 + fast_block + out[m.end():]
    return out


_ENC0G_FETCH_RE = re.compile(
    r'\{\s*vec4 t_\s*=\s*fetch0\((T144|T552),\s*ivec2\(int\((\w+)\),\s*int\((\w+)\)\)\);\s*\n'
    r'\s*(\w+)\s*=\s*t_\[0\];\s*\n'
    r'\s*(\w+)\s*=\s*t_\[1\];\s*\n'
    r'\s*(\w+)\s*=\s*t_\[2\];\s*\n'
    r'\s*(\w+)\s*=\s*t_\[3\];\s*\n\s*\}'
)


def _enc0g_t144_center_depth(source, stage):
    """Deduplicate identical T144 fetches and reuse center T552 depth across branch (inf dB, -19 us @ 4K)."""
    if stage != 'enc0g' or 'rr_t552_c_' in source:
        return source
    all_fetches = list(_ENC0G_FETCH_RE.finditer(source))
    t144 = [m for m in all_fetches if m.group(1) == 'T144']
    t552 = [m for m in all_fetches if m.group(1) == 'T552']
    if len(t144) != 6 or len(t552) != 29:
        return source
    c144 = (t144[0].group(2), t144[0].group(3))
    if any((m.group(2), m.group(3)) != c144 for m in t144[1:]):
        return source
    # Verify center T552 pattern: index 0 shares center coords with one branch; 9 & 18 share the other;
    # indices 27 & 28 re-fetch the selected branch's center coords.
    if (t552[9].group(2), t552[9].group(3)) != (t552[18].group(2), t552[18].group(3)):
        return source
    if (t552[27].group(2), t552[27].group(3)) != (t552[28].group(2), t552[28].group(3)):
        return source
    anchor = '    rs3 = (PARAM8(1028u) & 0xffffu);'
    if source.count(anchor) != 1:
        return source
    r0, r1, r2, r3 = t144[0].group(4), t144[0].group(5), t144[0].group(6), t144[0].group(7)
    edits = []
    for m in t144[1:]:
        v0, v1, v2, v3 = m.group(4), m.group(5), m.group(6), m.group(7)
        edits.append((m.start(), m.end(), f'{v0} = {r0}; {v1} = {r1}; {v2} = {r2}; {v3} = {r3};'))
    for idx in (0, 9, 18):
        m = t552[idx]
        edits.append((m.end(), m.end(), f'\n        rr_t552_c_ = {m.group(4)};'))
    for idx in (27, 28):
        m = t552[idx]
        edits.append((m.start(), m.end(), f'{m.group(4)} = rr_t552_c_;'))
    # Safety check: no overlapping edit ranges
    edits.sort(key=lambda e: (e[0], e[1]))
    for i in range(len(edits) - 1):
        if edits[i][1] > edits[i + 1][0]:
            return source
    out = _apply(source, edits)
    return out.replace(anchor, '    float rr_t552_c_ = 0.0;\n' + anchor, 1)


_ENC0_DW_HEADER_RE = re.compile(
    r'(?P<hdr>'
    r'(?P<ind>[ \t]+)rs25 = \(PARAM16\(80u\) \);\n'
    r'(?:(?P=ind)[^\n]+\n){10,20}?)'
    r'[ \t]+\{\n'
    r'[ \t]+const uint l_ = gl_SubgroupInvocationID'
)


def _enc0_downsample_2wave(source, stage):
    """Run enc0's 64-pixel downsample stage across Waves 0 and 1 via XT (inf dB, -55..-70 us @ 4K)."""
    if stage != 'enc0' or 'gl_SubgroupID < 2u' in source:
        return source
    old_valid = 'const bool rr2_valid = gl_SubgroupID < 1u && (gl_NumWorkGroups.x - 1u - gl_WorkGroupID.x) < rr2_gx;'
    if source.count(old_valid) != 1:
        return source
    hm = _ENC0_DW_HEADER_RE.search(source)
    if not hm:
        return source
    hdr = hm.group('hdr')
    ind = hm.group('ind')
    i_prep = hm.start('hdr')
    p32_m = re.search(rf'\n{re.escape(ind)}r\d+ = PARAM32\(0u\);\n', source[i_prep:])
    if not p32_m:
        return source
    i_w0 = i_prep + p32_m.start() + 1
    prep_blk = source[i_prep:i_w0]
    pix_m = re.search(r'(?m)^\s*(r\d+)\s*=\s*uint\(\s*\(gl_LocalInvocationIndex % 32u\)\);', prep_blk)
    if not pix_m:
        return source
    pix_var = pix_m.group(1)
    # Match the duplicate Wave-0 second-half block cleanly (`tmp = gl_LocalInvocationIndex % 32u; tmp2 = tmp + 32u;`)
    w1_m = re.search(
        rf'\n{re.escape(ind)}(r\d+) = uint\( \(gl_LocalInvocationIndex % 32u\)\);\n'
        rf'{re.escape(ind)}r\d+ = \1 \+ 32u;',
        source[i_w0:],
    )
    if not w1_m:
        return source
    i_w1 = i_w0 + w1_m.start() + 1
    end_marker = f'\n{ind}}}\n}}'
    i_end = source.find(end_marker, i_w1)
    if i_end < 0:
        return source
    # Verify expected saved/upsample downsample registers before rewriting
    for sym in ('rs18', 'rs19', 'rs20', 'rs21', 'r471', 'r472', 'rs138', 'rs139', 'rs140', 'rs253', 'rs254', 'rs255'):
        if sym not in prep_blk:
            return source
    hdr_w1 = '\n'.join(('    ' + line if line else line) for line in hdr.splitlines()) + '\n'
    wave_split = (
        f'{ind}if (gl_SubgroupID == 0u) {{\n'
        f'{prep_blk}'
        f'{ind}    const uint rr2_x = gl_SubgroupInvocationID * 4u;\n'
        f'{ind}    XT[rr2_x + 0u] = uint(float16BitsToUint16(rs20)) | (uint(float16BitsToUint16(rs21)) << 16u);\n'
        f'{ind}    XT[rr2_x + 1u] = r472;\n'
        f'{ind}    XT[rr2_x + 2u] = uint(float16BitsToUint16(rs253)) | (uint(float16BitsToUint16(rs254)) << 16u);\n'
        f'{ind}    XT[rr2_x + 3u] = uint(float16BitsToUint16(rs255));\n'
        f'{ind}}}\n'
        f'{ind}barrier();\n'
        f'{ind}if (gl_SubgroupID < 2u) {{\n'
        f'{ind}    if (gl_SubgroupID == 1u) {{\n'
        f'{hdr_w1}'
        f'{ind}        {pix_var} = uint(gl_SubgroupInvocationID) + 32u;\n'
        f'{ind}        const uint rr2_x = gl_SubgroupInvocationID * 4u;\n'
        f'{ind}        const uint rr2_u0 = XT[rr2_x + 0u];\n'
        f'{ind}        rs18 = uint16BitsToFloat16(uint16_t(rr2_u0 & 0xffffu));\n'
        f'{ind}        rs19 = uint16BitsToFloat16(uint16_t(rr2_u0 >> 16u));\n'
        f'{ind}        r471 = XT[rr2_x + 1u];\n'
        f'{ind}        const uint rr2_u2 = XT[rr2_x + 2u];\n'
        f'{ind}        rs138 = uint16BitsToFloat16(uint16_t(rr2_u2 & 0xffffu));\n'
        f'{ind}        rs139 = uint16BitsToFloat16(uint16_t(rr2_u2 >> 16u));\n'
        f'{ind}        rs140 = uint16BitsToFloat16(uint16_t(XT[rr2_x + 3u] & 0xffffu));\n'
        f'{ind}    }}\n'
    )
    out = source[:i_prep] + wave_split + source[i_w0:i_w1] + f'{ind}}}' + source[i_end:]
    return out.replace(old_valid, 'const bool rr2_valid = (gl_NumWorkGroups.x - 1u - gl_WorkGroupID.x) < rr2_gx;', 1)
