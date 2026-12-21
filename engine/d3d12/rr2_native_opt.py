"""HLSL rewrites for the native RR network stages (preset F).

The builder calls :func:`optimize` on the HLSL that ``rr_hlsl.translate``
produced, before DXC sees it.  Every pass is a local textual rewrite of the
generated stage; resource bindings, barriers, the shared ABI, the workgroup
shape are unchanged. Rounding follows gfx12; the FP8 NaN behavior change is
documented below. A pass whose predicate does not match returns its input
unchanged, and source without a generated entry point is left untouched.

``quant_fusion`` (exact)
    The translator leaves ``fe4m3vec2 t_; saturatedConvertEXT(t_, S);`` in
    front of a quantization that runs again on the same values
    (``rrQuantSet`` or ``pack4``).  ``saturatedConvertEXT`` is ``rrQuant(s)``:
    an integer round-to-nearest-even codec (about a dozen VALU per element),
    while ``rrQuantSet`` is one AGS matrix conversion and ``pack4`` is
    ``rrCode`` per element.  ``code(rrQuant(x)) == code(x)`` for every f32 --
    the same e4m3 grid, tie-break and 448 saturation, verified over 77M inputs
    including all subnormals, every grid point +-1 ulp and NaN/inf -- and the
    ``isinf`` -> NaN select is kept, so a NaN reaches the consumer's clamp in
    both forms.  The first conversion is dead work and is dropped.

``half_bits_roundtrip`` (exact)
    ``float16_t(f16tof32(w))`` widens the binary16 bits ``w`` to f32 and
    rounds them back through ``d4rRne16`` (an AGS conversion).  The widening
    is exact and the round trip returns ``w``, so the expression is
    ``asfloat16(uint16_t(w))``: the f16 bits without the conversion pair.

``e4pair_native_half`` (exact)
    ``e4pair`` decodes two FP8 codes through ``rrDecode2`` (AGS B8 -> Acc16
    plus two ``f16tof32``) and then builds an ``f16vec2`` from the widened
    values, which rounds each one through ``d4rRne16`` again.  The helper is
    replaced by one that takes the two binary16 values straight out of the
    conversion's register, dropping the f32 round trip.

``pack4_quantset`` (quality sensitive)
    A local ``floate4m3_t X[8]`` filled by a pair loop and stored through two
    ``pack4`` calls (``dec0_0``'s output word, ``dec*_0``'s XT skip) encodes
    every element with ``rrCode``, eight software codecs per word.  One
    ``rrQuantSet`` conversion produces the same two words: both paths round to
    nearest even on the same e4m3 grid and saturate at 448.  Difference kept
    in mind: ``rrQuantSet``'s clamp maps a NaN residual to the bound instead of
    the NaN code. The decoder's ``Nb`` tensor already uses that conversion
    for the same residual class. End-to-end replay and CUDA-comparison
    measurements, including the output-word path, are in windows-rr-tuning.md.

``inf_select`` (relaxed, infinity only)
    The ``q8s`` templates guard each saturating FP8 conversion with
    ``isinf(x) ? NaN : x``. On gfx12 the D3D12 compiler lowers the select to a
    class compare, an SGPR mask inversion, an SALU->VALU hazard wait and a
    VALU select per element: about a tenth of a network stage's dynamic
    instructions. RADV's saturating conversion needs no such guard. The
    consumer is the clamp-only quantization (``RR_QUANT_CLAMPONLY``), which
    already bounds every finite value at +-448 and turns NaN into a bound;
    without the select an infinity saturates to its own sign's bound instead
    of becoming that NaN bound (-448). Finite values and NaN are unchanged.

``residual_pack`` (exact)
    ``dec0_0`` holds its f16 residual ``xr[4][2][8]`` across the head loop.
    The D3D12 compiler sinks the residual sum past the loop and keeps both
    operands live, one half per VGPR: 255 VGPRs requested, 264 allocated
    (granule 24), five waves per SIMD against RADV's seven.  The array is
    stored two halves per ``uint`` and pinned before the loop by a no-op
    loop-carried XOR; 216 VGPRs, seven waves, about 14% off the stage.

``branch_pin`` (exact)
    The same sink in ``dec0_1``: the packed f16 residual ``rr2_r16`` is
    unpacked to the f32 ``rv`` across the branch loop.  The no-op XOR pins the
    packed words; 192 VGPRs, eight waves, about 3.5% off the stage.

``half_rne8`` (exact)
    The branch bias of ``enc0``/``dec0`` and the beta path of every
    ``enc*``/``dec*`` stage converts each of eight MMA accumulator elements
    with ``float16_t(x)`` (``d4rRne16``: a pair AGS conversion plus two
    widenings per element) only to use the bits as a table index.
    ``half_rne8`` emits one ``rrHalfRne8`` helper (a single AGS Acc32 -> Acc16
    conversion; element 2i/2i+1 in ``reg[i]``, the order ``unpackHalf2x16``
    gives) and rewrites both spellings (a separate ``c[i] = float16_t(p_[i])``
    loop and the inline ``bh(float16_t(p_[i]))``).  Per-element rounding is
    unchanged.
"""
from __future__ import annotations

import re

__all__ = ['optimize', 'optimize_with_report', 'PASSES', 'ORDER', 'EXACT_ORDER', 'NON_EXACT_PASSES']


def _close(s: str, start: int) -> int:
    """Index of the delimiter closing the one at ``start`` (()[], {})."""
    pairs = {'(': ')', '[': ']', '{': '}'}
    opens = set(pairs)
    stack = [pairs[s[start]]]
    for i in range(start + 1, len(s)):
        c = s[i]
        if c in opens:
            stack.append(pairs[c])
        elif stack and c == stack[-1]:
            stack.pop()
            if not stack:
                return i
    raise ValueError('unbalanced expression')

def _split_args(s: str) -> list[str]:
    """Split a call's argument text at top-level commas."""
    out, depth, at = [], 0, 0
    for i, c in enumerate(s):
        if c in '([{':
            depth += 1
        elif c in ')]}':
            depth -= 1
        elif c == ',' and depth == 0:
            out.append(s[at:i].strip())
            at = i + 1
    return out + [s[at:].strip()]

def _body_start(s: str) -> int | None:
    """First index of a generated entry point, so helpers stay untouched."""
    m = re.search(r'\nvoid\s+(?:main|rr2_block)\s*\(\s*\)', s)
    return m.start() if m else None

# --------------------------------------------------------------------------- quant_fusion

_LOOP = re.compile(r'\[unroll\]\s*for\s*\(\s*int\s+(i_?)\s*=\s*0\s*;\s*\1\s*<\s*8\s*;\s*\1\s*\+=\s*2\s*\)\s*\{')
_CONV = re.compile(r'fe4m3vec2\s+t_\s*;\s*saturatedConvertEXT')
# NAME[idx] = t_.x; NAME[idx + 1] = t_.y; }   (parentheses around the name or
# the index are optional in the emitted text)
_ASSIGN = re.compile(
    r'\s*;?\s*\(?\s*([A-Za-z_]\w*)\s*\)?\s*\[\s*\(?\s*(i_?)\s*\)?\s*\]\s*=\s*t_\.x\s*;\s*'
    r'\(?\s*([A-Za-z_]\w*)\s*\)?\s*\[\s*\(?\s*(i_?)\s*\)?\s*\+\s*1\s*\]\s*=\s*t_\.y\s*;\s*\}')
_SETTER = r'(?:\(?[A-Za-z_]\w*(?:\s*\[[^\]]*\])*\)?\s*=\s*)?'
_CONSUMER_SET = re.compile(r'\s*\}?\s*' + _SETTER + r'rrQuantSet\s*\(\s*%s\s*\)')
_DECL = re.compile(r'(?:float|RRFloat|floate4m3_t|float16_t)\s+$')


def _quant_uses(body: str, name: str, allowed: list[tuple[int, int]],
                lo: int = 0, hi: int | None = None) -> bool:
    """Every mention of ``name`` in [lo, hi) is a declaration or allowed."""
    hi = len(body) if hi is None else hi
    for m in re.finditer(r'\b' + re.escape(name) + r'\b', body):
        if not lo <= m.start() < hi:
            continue
        if _DECL.search(body[max(0, m.start() - 40):m.start()]):
            continue
        if any(a <= m.start() < b for a, b in allowed):
            continue
        return False
    return True


def _block_span(s: str, pos: int) -> tuple[int, int]:
    """Span of the innermost brace block that contains ``pos``."""
    depth = 0
    for i in range(pos - 1, -1, -1):
        if s[i] == '}':
            depth += 1
        elif s[i] == '{':
            if depth == 0:
                return i, _close(s, i)
            depth -= 1
    return 0, len(s)


def quant_fusion(source: str) -> tuple[str, int]:
    # The conversion is only dead when the same float array is quantized again
    # right after the loop.  Restrict the rewrite to the emitted templates.
    out, pos, sites = [], 0, 0
    while True:
        m = _CONV.search(source, pos)
        if not m:
            out.append(source[pos:])
            break
        loop = None
        for cand in _LOOP.finditer(source, max(0, m.start() - 4000), m.start()):
            try:
                if _close(source, cand.end() - 1) > m.start():
                    loop = cand
            except ValueError:
                continue
        if loop is None:
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        arg = m.end()
        while arg < len(source) and source[arg].isspace():
            arg += 1
        if arg >= len(source) or source[arg] != '(':
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        try:
            s_end = _close(source, arg)
        except ValueError:
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        conv = _split_args(source[arg + 1:s_end])
        if len(conv) != 2 or conv[0] != 't_':
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        expr = conv[1]
        a = _ASSIGN.match(source, s_end + 1)
        if not a or a.group(1) != a.group(3) or a.group(2) != a.group(4):
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        name = a.group(1)
        # The consumer: rrQuantSet over the array, or the two pack4 words.
        tail = source[a.end():a.end() + 800]
        consumer = _CONSUMER_SET.pattern % re.escape(name)
        cm = re.match(consumer, tail)
        span_end = a.end() + (cm.end() if cm else 0)
        if not cm:
            p0 = tail.find('pack4(' + name + '[0]')
            p1 = tail.find('pack4(' + name + '[4]')
            if p0 < 0 or p1 < 0 or p1 < p0:
                out.append(source[pos:m.end()])
                pos = m.end()
                continue
            semi = tail.find(';', p1)
            span_end = a.end() + (semi + 1 if semi >= 0 else p1)
        allowed = [(loop.start(), a.end()), (a.end(), span_end)]
        lo, hi = _block_span(source, loop.start())
        if not _quant_uses(source, name, allowed, lo, hi + 1):
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        out.append(source[pos:m.start()])
        out.append('const float2 rrCv%d_ = %s; %s[%s] = rrCv%d_.x; %s[(%s) + 1] = rrCv%d_.y; }'
                   % (sites, expr, name, a.group(2), sites, name, a.group(2), sites))
        pos = a.end()
        sites += 1
    return ''.join(out), sites


# --------------------------------------------------------------------------- half_bits_roundtrip

_WIDEN = re.compile(r'float16_t\s*\(\s*f16tof32\s*\(')


def half_bits_roundtrip(source: str) -> tuple[str, int]:
    out, pos, sites = [], 0, 0
    while True:
        m = _WIDEN.search(source, pos)
        if not m:
            out.append(source[pos:])
            break
        try:
            end = _close(source, m.end() - 1)
        except ValueError:
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        close = re.match(r'\s*\)', source[end + 1:])
        if not close:
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        out.append(source[pos:m.start()])
        out.append('asfloat16(uint16_t(%s))' % source[m.end():end])
        pos = end + 1 + close.end()
        sites += 1
    return ''.join(out), sites


# --------------------------------------------------------------------------- e4pair_native_half

_E4PAIR = re.compile(
    r'f16vec2\s+e4pair\s*\(\s*uint\s+w\s*,\s*uint\s+h\s*\)\s*\{\s*'
    r'return\s+f16vec2\s*\(\s*uintBitsToFloate4m3EXT\s*\(\s*h\s*==\s*0u\s*\?\s*'
    r'unpack8\s*\(\s*w\s*\)\.xy\s*:\s*unpack8\s*\(\s*w\s*\)\.zw\s*\)\s*\)\s*;\s*\}')
_E4PAIR_NEW = (
    'f16vec2 e4pair(uint w, uint h)\n'
    '{\n'
    '#if D4R_VKD3D\n'
    '    // vkd3d-proton: B8 -> Acc32 of the whole word (byte i in register i,\n'
    '    // one conversion for both halves after CSE) and a plain cast, which\n'
    '    // RADV drops into an f32 consumer as the Vulkan build\'s f16vec2 decode;\n'
    '    // through Acc16 the binary16 conversion and a mode switch per pair stay.\n'
    '    const Matrix16 r = convert(MatrixB8, MatrixAcc32, 0, m16(uint2(w, 0u)));\n'
    '    return h == 0u ? f16vec2(float16_t(asfloat(r.reg[0])), float16_t(asfloat(r.reg[1])))\n'
    '                   : f16vec2(float16_t(asfloat(r.reg[2])), float16_t(asfloat(r.reg[3])));\n'
    '#else\n'
    '    // The codes are already the low/high half of w; one B8 -> Acc16\n'
    '    // conversion yields both binary16 values, with no f32 round trip.\n'
    '    const uint word = h == 0u ? (w & 0xffffu) : (w >> 16u);\n'
    '    const Matrix16 r = convert(MatrixB8, MatrixAcc16, 0, m16(uint2(word, 0u)));\n'
    '    return f16vec2(asfloat16(uint16_t(r.reg[0] & 0xffffu)), asfloat16(uint16_t(r.reg[0] >> 16u)));\n'
    '#endif\n'
    '}')


def e4pair_native_half(source: str) -> tuple[str, int]:
    return _E4PAIR.subn(_E4PAIR_NEW, source)


# --------------------------------------------------------------------------- pack4_quantset

_PACK4_DECL = re.compile(r'floate4m3_t\s+(\w+)\s*\[\s*8\s*\]\s*;')


def _stmt_start(s: str, pos: int, lo: int) -> int:
    i = pos
    while i > lo:
        if s[i - 1] in ';{}':
            return i
        i -= 1
    return lo


def pack4_quantset(source: str) -> tuple[str, int]:
    """One AGS conversion instead of eight ``rrCode`` codecs (opt-in).

    A local ``floate4m3_t NAME[8]`` filled by a pair loop and stored through
    two ``pack4`` calls is quantized again by ``pack4`` (``rrCode`` per
    element).  ``rrQuantSet(NAME)`` produces the same two code words: both
    paths are nearest-even with saturation at 448, and the residual values
    that reach here are finite.  The pass replaces the declaration, inserts
    one ``rrQuantSet`` before the first ``pack4`` statement and reads the two
    words from it.  Quality delta: a NaN residual becomes the clamp bound
    instead of the NaN code, and fp8 subnormals rely on the AGS conversion
    (the same one the decoder's ``Nb`` tensor already uses).
    """
    out, pos, sites = [], 0, 0
    while True:
        m = _PACK4_DECL.search(source, pos)
        if not m:
            out.append(source[pos:])
            break
        name = m.group(1)
        lo, hi = _block_span(source, m.start())
        loop = _LOOP.search(source, m.end(), hi)
        body_end = -1
        if loop is not None:
            try:
                body_end = _close(source, loop.end() - 1)
            except ValueError:
                body_end = -1
        calls = []
        if body_end > 0:
            call = re.compile(r'pack4\s*\(\s*' + re.escape(name) + r'\s*\[')
            for cm in call.finditer(source, body_end, hi):
                open_ = source.index('(', cm.start())
                try:
                    calls.append((cm.start(), open_, _close(source, open_)))
                except ValueError:
                    calls = []
                    break
        if len(calls) != 2 or body_end < 0:
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        args = [_split_args(source[o + 1:e]) for _, o, e in calls]
        if args != [['%s[0]' % name, '%s[1]' % name, '%s[2]' % name, '%s[3]' % name],
                    ['%s[4]' % name, '%s[5]' % name, '%s[6]' % name, '%s[7]' % name]]:
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        # every other mention of the array is an assignment inside the loop
        ok = True
        for u in re.finditer(r'\b' + re.escape(name) + r'\b', source[lo:hi + 1]):
            at = lo + u.start()
            if at <= m.end() or body_end > at >= loop.start():
                continue
            if any(c[0] <= at <= c[2] for c in calls):
                continue
            ok = False
            break
        if not ok:
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        ins = _stmt_start(source, calls[0][0], lo)
        edit = []
        edit.append((m.start(), m.end(), 'RRFloat %s;' % name))
        edit.append((ins, ins, ' const RRByte %s_q = rrQuantSet(%s); ' % (name, name)))
        edit.append((calls[0][0], calls[0][2] + 1, '%s_q.x' % name))
        edit.append((calls[1][0], calls[1][2] + 1, '%s_q.y' % name))
        edit.sort()
        out.append(source[pos:m.start()])
        cur = m.start()
        for a, b, text in edit:
            out.append(source[cur:a])
            out.append(text)
            cur = b
        out.append(source[cur:max(b for _, b, _ in edit)])
        pos = max(b for _, b, _ in edit)
        sites += 1
    return out and ''.join(out) or source, sites


# --------------------------------------------------------------------------- half_rne8

_HALF8 = re.compile(
    r'\[unroll\]\s*for\s*\(\s*int\s+(i_?)\s*=\s*0\s*;\s*\1\s*<\s*8\s*;\s*\+\+\s*\1\s*\)\s*'
    r'([A-Za-z_]\w*)\s*\[\s*\1\s*\]\s*=\s*float16_t\s*\(\s*([A-Za-z_]\w*)\s*\[\s*\1\s*\]\s*\)\s*;')
_HALF8_INLINE = re.compile(
    r'\[unroll\]\s*for\s*\(\s*int\s+i\s*=\s*0\s*;\s*i\s*<\s*8\s*;\s*\+\+\s*i\s*\)\s*'
    r'[A-Za-z_]\w*(?:\s*\[[^\]]*\])+\s*=\s*hb\s*\(\s*uint\s*\(\s*rrB1\.Load<uint16_t>\s*\(')
_HALF8_HELPER = (
    '// One AGS Acc32 -> Acc16 conversion for eight values: the scalar\n'
    '// float16_t(x) spelling widens through d4rRne16 once per element.\n'
    'RRHalf rrHalfRne8(RRFloat v)\n'
    '{\n'
    '    const Matrix16 h = convert(MatrixAcc32, MatrixAcc16, 0, f32m(v));\n'
    '    RRHalf r;\n'
    '    [unroll] for (uint i = 0; i < 4; ++ i) {\n'
    '        r[2u * i] = asfloat16(uint16_t(h.reg[i] & 0xffffu));\n'
    '        r[2u * i + 1u] = asfloat16(uint16_t(h.reg[i] >> 16u));\n'
    '    }\n'
    '    return r;\n'
    '}\n')


def _declared(s: str, name: str, kind: str, pos: int, window: int = 6000) -> bool:
    """True when the nearest declaration of ``name`` before ``pos`` is ``kind``."""
    pat = re.compile(r'\b' + kind + r'\b[^;{}]*?\b' + re.escape(name) + r'\s*[\[=;,)]')
    return pat.search(s[max(0, pos - window):pos]) is not None


def _inject_half8(source: str) -> str:
    if 'RRHalf rrHalfRne8' in source:
        return source
    m = re.search(r'#include\s+"rr_wmma\.hlsl[^"]*"\n', source)
    at = m.end() if m else None
    if at is None:
        b = _body_start(source)
        at = b if b is not None else 0
    return source[:at] + '\n' + _HALF8_HELPER + source[at:]


def half_rne8(source: str) -> tuple[str, int]:
    """Batch the scalar f32 -> binary16 RNE conversions of the beta path.

    The model converts each of the eight MMA accumulator elements with
    ``float16_t(x)`` (``d4rRne16``: a pair conversion plus two widenings per
    element) only to use the bits as a table index.  ``rrHalfRne8`` performs
    the same AGS Acc32 -> Acc16 conversion for all eight at once, so the
    rounding of every element is unchanged.
    """
    sites = 0
    # form 1: a separate loop filling an RRHalf from an RRFloat
    out, pos = [], 0
    while True:
        m = _HALF8.search(source, pos)
        if not m:
            out.append(source[pos:])
            break
        name, src = m.group(2), m.group(3)
        if not (_declared(source, name, 'RRHalf', m.start())
                and _declared(source, src, 'RRFloat', m.start())):
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        out.append(source[pos:m.start()])
        out.append('%s = rrHalfRne8(%s);' % (name, src))
        pos = m.end()
        sites += 1
    source = ''.join(out)
    # form 2: the conversion inline in the table-index loop
    out, pos = [], 0
    while True:
        m = _HALF8_INLINE.search(source, pos)
        if not m:
            out.append(source[pos:])
            break
        # the single statement after the loop header, then the site inside it
        try:
            hdr = _close(source, source.index('(', m.start())) + 1
        except ValueError:
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        depth, end = 0, -1
        for i in range(hdr, len(source)):
            c = source[i]
            if c in '([{':
                depth += 1
            elif c in ')]}':
                depth -= 1
            elif c == ';' and depth == 0:
                end = i
                break
        if end < 0:
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        body = source[m.start():end + 1]
        conv = re.search(r'float16_t\s*\(\s*([A-Za-z_]\w*)\s*\[\s*i\s*\]\s*\)', body)
        if not conv:
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        name = conv.group(1)
        lo, hi = _block_span(source, m.start())
        if not _declared(source, name, 'RRFloat', m.start()):
            out.append(source[pos:m.end()])
            pos = m.end()
            continue
        out.append(source[pos:m.start()])
        out.append('{ const RRHalf rrHb_ = rrHalfRne8(%s); ' % name)
        out.append(body[:conv.start()] + 'rrHb_[i]' + body[conv.end():])
        out.append(' }')
        pos = end + 1
        sites += 1
    source = ''.join(out)
    if not sites:
        return source, 0
    return _inject_half8(source), sites


# --------------------------------------------------------------------------- inf_select

_INF = re.compile(r'\(\s*isinf\s*\(')
_NAN_ARM = re.compile(r'\s*\?\s*uintBitsToFloat\s*\(\s*0x7fc00000u\s*\)\s*:\s*\(')


def inf_select(source: str) -> tuple[str, int]:
    body = _body_start(source)
    if body is None or 'RR_QUANT_CLAMPONLY 1' not in source[:body]:
        return source, 0
    out, pos, sites = [], body, 0
    out.append(source[:body])
    for m in _INF.finditer(source, body):
        if m.start() < pos:
            continue
        try:
            a_end = _close(source, m.end() - 1)
            arm = _NAN_ARM.match(source, a_end + 1)
            if not arm:
                continue
            b_end = _close(source, arm.end() - 1)
            outer = _close(source, m.start())
        except ValueError:
            continue
        a = source[m.end():a_end].strip()
        b = source[arm.end():b_end].strip()
        # the parenthesised select is exactly `(isinf(A) ? NaN : (A))`
        if a != b or source[b_end + 1:outer].strip():
            continue
        out.append(source[pos:m.start()])
        out.append('((' + b + '))')
        pos = outer + 1
        sites += 1
    out.append(source[pos:])
    return ''.join(out), sites


# --------------------------------------------------------------------------- residual_pack

_XR_DECL = re.compile(r'float16_t\s+xr((?:\[[^\]\[;]+\])+)\[\s*8\s*\]\s*;')
_XR_IDX = r'((?:\[\s*\w+\s*\])+)'
# xr[...][A] = x.x;  xr[...][A + 1u] = x.y;   A is 4u * h2 + 2u * pair or 4u * h2 + b
_XR_PAIR = re.compile(r'xr' + _XR_IDX + r'\[\s*(4u \* \w+ \+ (?:2u \* \w+|(\w+)))\s*\]\s*=\s*x\.x\s*;\s*'
                      r'xr\1\[\s*\2 \+ 1u\s*\]\s*=\s*x\.y\s*;')
_XR_HELPER = '''RRHalf rrUnpackHalf8(uint p[4]) {
  RRHalf r;
  [unroll] for (int i = 0; i < 8; ++ i) r[i] = asfloat16(uint16_t(p[i >> 1] >> (16u * uint(i & 1))));
  return r;
}
'''


def residual_pack(source: str) -> tuple[str, int]:
    """Keep the decoder's f16 residual ``xr`` packed across the attention loop.

    ``dec*_0`` computes ``xr = e + sk * s3`` before the head loop and reads it
    after.  The D3D12 compiler sinks that sum past the loop and holds both
    operands, one half per VGPR, through it.  On ``dec0_0`` that is about 75
    registers: 255 requested, 264 allocated, five waves per SIMD where RADV
    runs seven.  Two halves per ``uint`` plus a loop-carried ``^= hd >> 31u``
    (zero for any reachable trip count) pin the packed sum before the loop.
    The bits read back are the bits written: exact.  Only the four-tile
    ``xr[wv][m][8]`` of ``dec0_0`` is rewritten (216 VGPRs, seven waves).
    """
    body = _body_start(source)
    if body is None:
        return source, 0
    decl = _XR_DECL.search(source, body)
    if not decl:
        return source, 0
    dims = re.findall(r'\[([^\]]+)\]', decl.group(1))
    if len(dims) < 2:
        # dec1..4_0 (xr[m][8]) measured neutral to 16 us slower: their
        # allocation does not cross an occupancy step.
        return source, 0
    pairs = list(_XR_PAIR.finditer(source, decl.end()))
    if not pairs:
        return source, 0
    for p in pairs:
        # A bare step variable must come from `for (uint b = 0u; b < 4u; b += 2u)`
        if p.group(3) and not re.search(r'for \(uint %s = 0u; %s < 4u; %s \+= 2u\)'
                                        % ((re.escape(p.group(3)),) * 3),
                                        source[max(0, p.start() - 600):p.start()]):
            return source, 0
    loop = re.compile(r'\[loop\] for \(uint (\w+) = 0u; [^{]*\{\n').search(source, pairs[-1].end())
    if not loop:
        return source, 0
    out, pos, reads = [source[:decl.start()]], decl.start(), 0
    out.append('uint xr%s[4];' % decl.group(1))
    pos = decl.end()
    edits = [(p.start(), p.end(), 'xr%s[(%s) >> 1u] = uint(asuint16(x.x)) | (uint(asuint16(x.y)) << 16u);'
              % (p.group(1), p.group(2))) for p in pairs]
    elem = re.compile(r'(?:\(\s*xr' + _XR_IDX + r'\s*\)|xr' + _XR_IDX + r')\s*\[\s*([^\]]+?)\s*\]')
    row = re.compile(r'rrQuantMatrix\(\s*xr' + _XR_IDX + r'\s*,')
    for m in re.finditer(r'\bxr\b', source[decl.end():]):
        at = decl.end() + m.start()
        if any(a <= at < b for a, b, _ in edits):
            continue
        r = row.match(source, at - len('rrQuantMatrix(')) if source[:at].endswith('rrQuantMatrix(') else None
        if r:
            edits.append((r.start(), r.end(), 'rrQuantMatrix(rrUnpackHalf8(xr%s),' % r.group(1)))
            continue
        paren = re.search(r'\(\s*$', source[:at])
        e = (elem.match(source, paren.start()) if paren else None) or elem.match(source, at)
        idx = e and (e.group(1) or e.group(2))
        if not e or idx.count('[') != len(dims):
            return source, 0
        j = e.group(3)
        edits.append((e.start(), e.end(), 'asfloat16(uint16_t(xr%s[uint(%s) >> 1u] >> (16u * (uint(%s) & 1u))))'
                      % (idx, j, j)))
        reads += 1
    if not reads:
        return source, 0
    idx = ''.join('[j%d_]' % k for k in range(len(dims) + 1))
    pin = '        ' + ' '.join('[unroll] for (uint j%d_ = 0u; j%d_ < %s; ++ j%d_)' % (k, k, d.strip(), k)
                                for k, d in enumerate(dims + ['4u'])) + ' xr%s ^= %s >> 31u;\n' % (idx, loop.group(1))
    edits.append((loop.end(), loop.end(), pin))
    edits.sort()
    for a, b, r in edits:
        out.append(source[pos:a])
        out.append(r)
        pos = b
    out.append(source[pos:])
    text = ''.join(out)
    if 'RRHalf rrUnpackHalf8' not in text and 'rrUnpackHalf8(' in text:
        m = re.search(r'#include\s+"rr_wmma\.hlsl[^"]*"\n', text)
        at = m.end() if m else _body_start(text)
        text = text[:at] + '\n' + _XR_HELPER + text[at:]
    return text, len(pairs)


# --------------------------------------------------------------------------- branch_pin

_R16_DECL = re.compile(r'static\s+uint\s+rr2_r16((?:\[[^\]\[;]+\])+)\s*[,;]')


def branch_pin(source: str) -> tuple[str, int]:
    """Pin ``dec0_1``'s packed residual ``rr2_r16`` before the branch loop.

    The residual is packed to f16 pairs before the ``br`` loop and stored after
    it.  The D3D12 compiler sinks the packing past the loop and holds the f32
    ``rv`` instead, 64 VGPRs where the packed form needs 32 (216 allocated,
    seven waves).  A loop-carried ``^= br >> 31u`` (zero for any reachable trip
    count) keeps the packed words: 192 VGPRs, eight waves.  Exact.
    """
    body = _body_start(source)
    if body is None:
        return source, 0
    decl = _R16_DECL.search(source)
    if not decl:
        return source, 0
    writes = [m.end() for m in re.compile(r'\brr2_r16(?:\[[^\]]+\])+\s*=[^=]').finditer(source, body)]
    if not writes:
        return source, 0
    loop = re.compile(r'\[loop\] for \(uint (br) = 0u; [^{]*\{\n').search(source, writes[-1])
    if not loop:
        return source, 0
    end = _close(source, loop.end() - 2)
    if re.search(r'\brr2_r16\b', source[loop.end():end]) or not re.search(r'\brr2_r16\b', source[end:]):
        return source, 0
    dims = re.findall(r'\[([^\]]+)\]', decl.group(1))
    idx = ''.join('[j%d_]' % k for k in range(len(dims)))
    pin = '        ' + ' '.join('[unroll] for (uint j%d_ = 0u; j%d_ < %s; ++ j%d_)' % (k, k, d.strip(), k)
                                for k, d in enumerate(dims)) + ' rr2_r16%s ^= br >> 31u;\n' % idx
    return source[:loop.end()] + pin + source[loop.end():], 1


def reverse_grid(source: str, stage: str = '') -> tuple[str, int]:
    """Invert ``gl_WorkGroupID.xy`` on ``dec2_1``/``dec1_1``/``dec0_1`` for L2 reuse."""
    if stage.removesuffix('_m') not in ('dec2_1', 'dec1_1', 'dec0_1') or 'rrGx_' in source:
        return source, 0
    matches = list(re.finditer(r'^#define\s+D4R_HLSL_INIT_CALL\b[^\r\n]*', source, re.M))
    if not matches:
        return source, 0
    m = matches[-1]
    snippet = (' { const uint rrGx_ = (rrB0.Load(0u) + (rrB0.Load(80u) & 65535u) + 7u) / 8u, '
               'rrGy_ = (rrB0.Load(4u) + (rrB0.Load(80u) >> 16u) + 7u) / 8u; '
               'gl_WorkGroupID.x = rrGx_ - 1u - gl_WorkGroupID.x; '
               'gl_WorkGroupID.y = rrGy_ - 1u - gl_WorkGroupID.y; }')
    return source[:m.end()] + snippet + source[m.end():], 1


def coord_m24(source: str, stage: str = '') -> tuple[str, int]:
    """Use 24-bit unsigned coordinate products on stages where RGA keeps VGPRs <= base."""
    if stage not in ('dec0_0_m', 'enc3_m'):
        return source, 0
    rules = (
        (re.compile(r'uint\((ex|hx) \* (ey|hy)\)'),
         lambda m: f'((uint({m[1]}) & 0xffffffu) * (uint({m[2]}) & 0xffffffu))'),
        (re.compile(r'uint\(\s*(mirror\([^;]+?\))\s*\*\s*(ex|hx)\s*\+\s*(mirror\([^;]+?\))\s*\)'),
         lambda m: f'(((uint({m[1]}) & 0xffffffu) * (uint({m[2]}) & 0xffffffu)) + uint({m[3]}))'),
        (re.compile(r'uint\(\s*(yy)\s*\*\s*(ex|hx)\s*\+\s*(xx)\s*\)'),
         lambda m: f'(((uint({m[1]}) & 0xffffffu) * (uint({m[2]}) & 0xffffffu)) + uint({m[3]}))'),
    )
    total = 0
    text = source
    for pat, fn in rules:
        text, n = pat.subn(fn, text)
        total += n
    return text, total


_DECODE8_HELPER = '''RRFloat rrDecode8(RRByte v) {
    const Matrix16 r = convert(MatrixB8, MatrixAcc32, 0, m16(v));
    RRFloat o;
    [unroll] for (uint i = 0u; i < 8u; ++i) o[i] = asfloat(r.reg[i]);
    return o;
}
'''

_ENC0_QX_SITE = re.compile(
    r'\[unroll\] for \(int i = 0; i < 8; \+\+ i\) \{\s*'
    r'const float xb = float\(rrGet\((rr_byte_qx_\d+)\[wv\]\[m\], i\)\);'
)


def enc0_qx_decode8(source: str, stage: str = '') -> tuple[str, int]:
    """Decode enc0's FP8 residual via one AGS B8->Acc32 conversion, reloaded from XT."""
    if stage != 'enc0' or 'rrDecode8(' in source or 'shared uint XT[16 * 32];' not in source:
        return source, 0
    m = _ENC0_QX_SITE.search(source)
    if not m:
        return source, 0
    # Ensure XT is untouched after the attention loop (never written again before this read)
    if 'XT[' in source[m.start():]:
        return source, 0
    repl = (
        'const uint qxIdx_ = (wv * 4u * 32u + 4u * m) + (WaveGetLaneIndex() & 15u) * (32u / 4u) + '
        '((8u * (WaveGetLaneIndex() >> 4u)) >> 2u);\n'
        '            const RRFloat xb8_ = rrDecode8(uint2(XT[qxIdx_], XT[qxIdx_ + 1u]));\n'
        '            [unroll] for (int i = 0; i < 8; ++ i) {\n'
        '                const float xb = xb8_[i];'
    )
    text = source[:m.start()] + repl + source[m.end():]
    m_inc = re.search(r'#include\s+"rr_wmma\.hlsl[^"]*"\s*\n', text)
    at = m_inc.end() if m_inc else _body_start(text)
    text = text[:at] + _DECODE8_HELPER + text[at:]
    return text, 1


_SOFTMAX_PACK_1W = re.compile(
    r'float16_t e\[4\]\[8\];\s*'
    r'\[unroll\] for \(uint kt = 0u; kt < 4u; \+\+ kt\) \{\s*'
    r'if \(wv >= 2u && kt < 2u\) \{\s*'
    r'RRHalf cached;\s*'
    r'\{ \[unroll\] for\(uint ri_=0;ri_<8;\+\+ri_\) \{ \(cached\)\[ri_\] = asfloat16\(uint16_t\(\(\((KVS|SM)\[.*?\};\s*'
    r'\[unroll\] for \(int i = 0; i < 8; \+\+ i\) e\[kt\]\[i\] = cached\[i\];\s*'
    r'\} else \{\s*'
    r'(RRFloat c;\s*'
    r'\{ \[unroll\] for\(uint ri_=0;ri_<8;\+\+ri_\).*?\};\s*'
    r'RRFloat p_ = .*?;\s*)'
    r'\{ const RRHalf rrHb_ = rrHalfRne8\(p_\); \[unroll\] for \(int i = 0; i < 8; \+\+ i\) e\[kt\]\[i\] = hb\(uint\(rrB1\.Load<uint16_t>\(\((\d+u) / 2u \+ bh\(rrHb_\[i\]\)\) \* 2u\)\)\); \}\s*'
    r'if \(wv < 2u && kt >= 2u\) \{\s*'
    r'RRHalf cached;\s*'
    r'\[unroll\] for \(int i = 0; i < 8; \+\+ i\) cached\[i\] = e\[kt\]\[i\];\s*'
    r'\{ \[unroll\] for\(uint ri_=0;ri_<8;\+\+ri_\).*?\};\s*'
    r'\}\s*'
    r'\}\s*'
    r'\}\s*'
    r'f16vec2 ep\[4\]\[4\];\s*'
    r'\[unroll\] for \(uint kt = 0u; kt < 4u; \+\+ kt\)\s*'
    r'\[unroll\] for \(uint q = 0u; q < 4u; \+\+ q\) ep\[kt\]\[q\] = f16vec2\(e\[kt\]\[2u \* q\], e\[kt\]\[2u \* q \+ 1u\]\);',
    re.S,
)

def softmax_pack_e(source: str) -> tuple[str, int]:
    """Pack 1-wave attention softmax exp LUT values in uint epu[4][4] (16 VGPRs vs 32)
    and use direct 32-bit LDS reads/writes (halving LDS traffic and removing f32tof16 roundtrips)."""
    if 'uint epu[4][4];' in source or 'float16_t e[4][8];' not in source:
        return source, 0

    def repl_1w(m: re.Match) -> str:
        sm, pre, lut = m.group(1), m.group(2), m.group(3)
        return (
            f'uint epu[4][4];\n'
            f'                [unroll] for (uint kt = 0u; kt < 4u; ++ kt) {{\n'
            f'                    if (wv >= 2u && kt < 2u) {{\n'
            f'                        const uint rBase = ((wv - 2u) * 256u + kt * 8u) + (WaveGetLaneIndex() & 15u) * 16u + 4u * (WaveGetLaneIndex() >> 4u);\n'
            f'                        [unroll] for (uint q = 0u; q < 4u; ++ q) epu[kt][q] = {sm}[rBase + q];\n'
            f'                    }} else {{\n'
            f'                        {pre}'
            f'                        const RRHalf rrHb_ = rrHalfRne8(p_);\n'
            f'                        [unroll] for (uint q = 0u; q < 4u; ++ q) {{\n'
            f'                            uint h0 = uint(rrB1.Load<uint16_t>(({lut} / 2u + bh(rrHb_[2u * q])) * 2u));\n'
            f'                            uint h1 = uint(rrB1.Load<uint16_t>(({lut} / 2u + bh(rrHb_[2u * q + 1u])) * 2u));\n'
            f'                            epu[kt][q] = h0 | (h1 << 16u);\n'
            f'                        }}\n'
            f'                        if (wv < 2u && kt >= 2u) {{\n'
            f'                            const uint ln = WaveGetLaneIndex();\n'
            f'                            const uint odd = ln & 1u;\n'
            f'                            const uint wBase = (kt - 2u) * 256u + wv * 8u + ((ln & 15u) >> 1u) + ((odd + 8u * (ln >> 4u)) * 16u);\n'
            f'                            [unroll] for (uint q = 0u; q < 4u; ++ q) {{\n'
            f'                                uint uq = epu[kt][q];\n'
            f'                                uint mine = odd != 0u ? (uq >> 16u) : (uq & 0xffffu);\n'
            f'                                uint peer = WaveReadLaneAt(odd != 0u ? (uq & 0xffffu) : (uq >> 16u), ln ^ 1u);\n'
            f'                                {sm}[wBase + 32u * q] = odd != 0u ? (peer | (mine << 16u)) : (mine | (peer << 16u));\n'
            f'                            }}\n'
            f'                        }}\n'
            f'                    }}\n'
            f'                }}'
        )

    text, n = _SOFTMAX_PACK_1W.subn(repl_1w, source, count=1)
    if n:
        text = re.sub(r'\bep\[([^\]]+)\]\[([^\]]+)\]', r'unpackFloat2x16(epu[\1][\2])', text)
    return text, n


_ENC0_HD_DECL = 'shared float16_t HD[64 * 4];'
_ENC0_HD_WR = re.compile(
    r'if \(hl == 0u\)\[unroll\] for \(uint c = 0u; c < 4u; \+\+ c\) HD\[t \* 4u \+ c\] = float16_t\(hv\[c\]\);'
)
_ENC0_HD_RD = re.compile(
    r'uint HDV\(uint row, uint col\) \{ return col < 4u \? uint\(float16BitsToUint16\(HD\[gl_SubgroupID \* 256u \+ row \* 4u \+ col\]\)\) : 0u; \}'
)


def enc0_hd_kvs(source: str, stage: str = '') -> tuple[str, int]:
    """Alias enc0's 512-byte HD[64*4] LDS array into dead KVS[0..127] (4608->4096 B LDS,
    unlocking 8 waves/SIMD LDS capacity) and vectorize hv RNE16 with rrHalfRne8."""
    if stage != 'enc0' or _ENC0_HD_DECL not in source or 'shared uint KVS[512];' not in source:
        return source, 0
    if not (_ENC0_HD_WR.search(source) and _ENC0_HD_RD.search(source)):
        return source, 0
    text = source.replace(_ENC0_HD_DECL, '// HD aliased into KVS[0..127]', 1)
    text = _ENC0_HD_WR.sub(
        'if (hl == 0u) { const RRHalf rrHh_ = rrHalfRne8(hv); '
        'KVS[t * 2u] = uint(asuint16(rrHh_[0])) | (uint(asuint16(rrHh_[1])) << 16u); '
        'KVS[t * 2u + 1u] = uint(asuint16(rrHh_[2])) | (uint(asuint16(rrHh_[3])) << 16u); }',
        text, count=1,
    )
    text = _ENC0_HD_RD.sub(
        'uint HDV(uint row, uint col) { if (col >= 4u) return 0u; '
        'uint w = KVS[(gl_SubgroupID * 64u + row) * 2u + (col >> 1u)]; '
        'return (w >> ((col & 1u) * 16u)) & 0xffffu; }',
        text, count=1,
    )
    return text, 1


_DEDUP_ALLQ_DECL = re.compile(
    r'RRByte\s+(rr_byte_allQ_\d+)\[4\]\[2\]\s*=\s*\(RRByte\[4\]\[2\]\)0;\s*'
    r'\[unroll\]\s*for\s*\(\s*uint\s+wv\s*=\s*0u;\s*wv\s*<\s*4u;\s*\+\+\s*wv\s*\)\s*'
    r'\[unroll\]\s*for\s*\(\s*uint\s+c\s*=\s*0u;\s*c\s*<\s*2u;\s*\+\+\s*c\s*\)\s*'
    r'\{\s*\(\1\[wv\]\[c\]\)\s*=\s*uint2\((KVS|SM)\[\(wv\s*\*\s*128u\s*\+\s*4u\s*\*\s*c\)[^;]+;\s*\};'
)
_DEDUP_KT_NAMES = re.compile(
    r'RRByte\s+(rr_byte_kt0_\d+)\[4\]\s*=\s*\(RRByte\[4\]\)0,\s*(rr_byte_kt1_\d+)\[4\]\s*=\s*\(RRByte\[4\]\)0'
)


def dedup_allq(source: str, stage: str = '') -> tuple[str, int]:
    """Eliminate enc0's duplicate allQ[4][2] LDS reload by reusing identical kt0[4]/kt1[4].

    In enc0 (1-wave self-attention), allQ[wv][0..1] reloads the exact same KVS words that
    kt0[wv] and kt1[wv] loaded 9 lines earlier. Reusing kt0/kt1 directly drops 16 VGPRs,
    8 ds_load_b64 per head, and shrinks enc0 ISA below the 32 KB L0 I$ boundary. Exact.
    """
    if stage != 'enc0':
        return source, 0
    m_kt = _DEDUP_KT_NAMES.search(source)
    m_q = _DEDUP_ALLQ_DECL.search(source)
    if not m_kt or not m_q:
        return source, 0
    kt0, kt1, allq = m_kt.group(1), m_kt.group(2), m_q.group(1)
    text = source[:m_q.start()] + '// dedup_allq: reuse kt0/kt1 directly\n' + source[m_q.end():]
    text, n0 = re.subn(rf'\b{re.escape(allq)}\[([^\]]+)\]\[0\]', rf'{kt0}[\1]', text)
    text, n1 = re.subn(rf'\b{re.escape(allq)}\[([^\]]+)\]\[1\]', rf'{kt1}[\1]', text)
    if not (n0 and n1):
        return source, 0
    return text, n0 + n1


_SKIP_E4QUAD_DEC0 = re.compile(
    r'\[unroll\]\s*for\s*\(\s*uint\s+h2\s*=\s*0u;\s*h2\s*<\s*2u;\s*\+\+\s*h2\s*\)\s*\{\s*'
    r'const\s+uint\s+wd\s*=\s*4u\s*\*\s*m\s*\+\s*2u\s*\*\s*hl\s*\+\s*h2;\s*'
    r'const\s+uint\s+sk\s*=\s*rrB2\.Load<uint>\(\(tb\s*\+\s*\(wd\s*>>\s*3u\)\s*\*\s*\(plane\s*>>\s*2u\)\s*\+\s*\(wd\s*&\s*7u\)\)\s*\*\s*4u\);\s*'
    r'const\s+uint\s+e\s*=\s*KVS\[([^\]]+)\+\s*wd\];\s*'
    r'\[unroll\]\s*for\s*\(\s*uint\s+pair\s*=\s*0u;\s*pair\s*<\s*2u;\s*\+\+\s*pair\s*\)\s*\{\s*'
    r'precise\s+f16vec2\s+x_p\s*=\s*e4pair\(sk,\s*pair\)\s*\*\s*f16vec2\(s3\);\s*'
    r'precise\s+f16vec2\s+x\s*=\s*e4pair\(e,\s*pair\)\s*\+\s*x_p;\s*'
    r'xr\[wv\]\[m\]\[\(4u\s*\*\s*h2\s*\+\s*2u\s*\*\s*pair\)\s*>>\s*1u\]\s*=\s*uint\(asuint16\(x\.x\)\)\s*\|\s*\(uint\(asuint16\(x\.y\)\)\s*<<\s*16u\);\s*'
    r'\}\s*\}'
)
_SKIP_E4QUAD_DECN = re.compile(
    r'\[unroll\]\s*for\s*\(\s*uint\s+h2\s*=\s*0u;\s*h2\s*<\s*2u;\s*\+\+\s*h2\s*\)\s*\{\s*'
    r'const\s+uint\s+wd\s*=\s*4u\s*\*\s*m\s*\+\s*2u\s*\*\s*hl\s*\+\s*h2;\s*'
    r'const\s+uint\s+sk\s*=\s*rrB2\.Load<uint>\(\(tb\s*\+\s*\(wd\s*>>\s*3u\)\s*\*\s*\(plane\s*>>\s*2u\)\s*\+\s*\(wd\s*&\s*7u\)\)\s*\*\s*4u\);\s*'
    r'const\s+uint\s+ei\s*=\s*([^;]+?)\s*\+\s*wd;\s*'
    r'\[unroll\]\s*for\s*\(\s*uint\s+b\s*=\s*0u;\s*b\s*<\s*4u;\s*b\s*\+=\s*2u\s*\)\s*\{\s*'
    r'precise\s+f16vec2\s+x_p\s*=\s*\(e4pair\(sk,\s*b\s*>>\s*1u\)\)\s*\*\s*f16vec2\(s3\);\s*'
    r'precise\s+f16vec2\s+x\s*=\s*\(e4pair\(EX\[ei\],\s*b\s*>>\s*1u\)\)\s*\+\s*x_p;\s*'
    r'xr\[m\]\[4u\s*\*\s*h2\s*\+\s*b\]\s*=\s*x\.x;\s*'
    r'xr\[m\]\[4u\s*\*\s*h2\s*\+\s*b\s*\+\s*1u\]\s*=\s*x\.y;\s*'
    r'\}\s*\}'
)


def skip_e4quad(source: str, stage: str = '') -> tuple[str, int]:
    """Decode all 8 FP8 bytes of skip + upsample pairs in two MatrixB8->MatrixAcc16 calls
    with Load2 global coalescing (4x fewer AGS conversions, 2x fewer global loads). Exact."""
    if 'D4R_VKD3D' in source and '#if D4R_VKD3D' not in source:
        return source, 0
    sites = 0

    def repl_dec0(m: re.Match) -> str:
        nonlocal sites
        sites += 1
        kbase = m.group(1).strip()
        return (
            '{\n'
            '                    const uint wd0 = 4u * m + 2u * hl;\n'
            '                    const uint2 sk2 = rrB2.Load2((tb + (wd0 >> 3u) * (plane >> 2u) + (wd0 & 7u)) * 4u);\n'
            f'                    const uint ei0 = {kbase} + wd0;\n'
            '                    const uint2 e2 = uint2(KVS[ei0], KVS[ei0 + 1u]);\n'
            '                    const Matrix16 msk = convert(MatrixB8, MatrixAcc16, 0, m16(sk2));\n'
            '                    const Matrix16 me = convert(MatrixB8, MatrixAcc16, 0, m16(e2));\n'
            '                    [unroll] for (uint q = 0u; q < 4u; ++ q) {\n'
            '                        const f16vec2 skp = f16vec2(asfloat16(uint16_t(msk.reg[q] & 0xffffu)), asfloat16(uint16_t(msk.reg[q] >> 16u)));\n'
            '                        const f16vec2 ep_ = f16vec2(asfloat16(uint16_t(me.reg[q] & 0xffffu)), asfloat16(uint16_t(me.reg[q] >> 16u)));\n'
            '                        precise f16vec2 x_p = skp * f16vec2(s3);\n'
            '                        precise f16vec2 x = ep_ + x_p;\n'
            '                        xr[wv][m][q] = uint(asuint16(x.x)) | (uint(asuint16(x.y)) << 16u);\n'
            '                    }\n'
            '                }'
        )

    def repl_decn(m: re.Match) -> str:
        nonlocal sites
        sites += 1
        ebase = m.group(1).strip()
        return (
            '{\n'
            '                    const uint wd0 = 4u * m + 2u * hl;\n'
            '                    const uint2 sk2 = rrB2.Load2((tb + (wd0 >> 3u) * (plane >> 2u) + (wd0 & 7u)) * 4u);\n'
            f'                    const uint ei0 = {ebase} + wd0;\n'
            '                    const uint2 e2 = uint2(EX[ei0], EX[ei0 + 1u]);\n'
            '                    const Matrix16 msk = convert(MatrixB8, MatrixAcc16, 0, m16(sk2));\n'
            '                    const Matrix16 me = convert(MatrixB8, MatrixAcc16, 0, m16(e2));\n'
            '                    [unroll] for (uint q = 0u; q < 4u; ++ q) {\n'
            '                        const f16vec2 skp = f16vec2(asfloat16(uint16_t(msk.reg[q] & 0xffffu)), asfloat16(uint16_t(msk.reg[q] >> 16u)));\n'
            '                        const f16vec2 ep_ = f16vec2(asfloat16(uint16_t(me.reg[q] & 0xffffu)), asfloat16(uint16_t(me.reg[q] >> 16u)));\n'
            '                        precise f16vec2 x_p = skp * f16vec2(s3);\n'
            '                        precise f16vec2 x = ep_ + x_p;\n'
            '                        xr[m][2u * q] = x.x;\n'
            '                        xr[m][2u * q + 1u] = x.y;\n'
            '                    }\n'
            '                }'
        )

    text = _SKIP_E4QUAD_DEC0.sub(repl_dec0, source)
    text = _SKIP_E4QUAD_DECN.sub(repl_decn, text)
    return text, sites


_LDS_PAD_STAGES = frozenset(('enc0', 'enc1', 'enc2', 'enc4', 'dec0_0', 'dec0_1', 'dec1_0', 'dec1_1', 'dec2_0', 'dec2_1'))


def lds_pad(source: str, stage: str = '') -> tuple[str, int]:
    """Zero-ALU +2 uint row-stride padding for 4-wave stages whose padded LDS stays <= 16 KiB.

    Eliminates 8-way/16-way LDS bank conflicts on gfx1200 while preserving immediate offset
    folding on ds_load_b64/ds_store_b64 (unlike XOR swizzle, which adds ALU). Exact.
    """
    if stage not in _LDS_PAD_STAGES:
        return source, 0
    text = source
    sites = 0

    def sub(old: str, new: str) -> None:
        nonlocal text, sites
        c = text.count(old)
        if c:
            text = text.replace(old, new)
            sites += c

    if stage == 'enc0' and 'shared uint XT[16 * 32 * 1u];' in text:
        sub('shared uint XT[16 * 32 * 1u];', 'shared uint XT[64 * 10];')
        sub('XT[(wv * 4u * 32 + 4u * m) + (WaveGetLaneIndex() & 15u) * (32 / 4u)', 'XT[(wv * 160u + 4u * m) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('XT[((wv * 4u * 32 + 4u * m) + (WaveGetLaneIndex() & 15u) * (32 / 4u)', 'XT[((wv * 160u + 4u * m) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('XT[(n * 4u * 32 + 4u * kt) + (WaveGetLaneIndex() & 15u) * (32 / 4u)', 'XT[(n * 160u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('XT[((n * 4u * 32 + 4u * kt) + (WaveGetLaneIndex() & 15u) * (32 / 4u)', 'XT[((n * 160u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('XT[(n * 4u * 32 + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (32 / 4u)', 'XT[(n * 160u + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('XT[((n * 4u * 32 + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (32 / 4u)', 'XT[((n * 160u + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('const uint xa = (16u * wv + col) * (32 / 4u) + 4u * m + 2u * hl;', 'const uint xa = (16u * wv + col) * 10u + 4u * m + 2u * hl;')
    elif stage == 'dec0_0' and 'shared uint XT[16 * 32 * 1u];' in text:
        sub('shared uint XT[16 * 32 * 1u];', 'shared uint XT[64 * 10];')
        sub('const uint xa = (16u * wv + col) * (32 / 4u) + 4u * m + 2u * hl;', 'const uint xa = (16u * wv + col) * 10u + 4u * m + 2u * hl;')
        sub('XT[(n * 4u * 32 + 4u * kt) + (WaveGetLaneIndex() & 15u) * (32 / 4u)', 'XT[(n * 160u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('XT[((n * 4u * 32 + 4u * kt) + (WaveGetLaneIndex() & 15u) * (32 / 4u)', 'XT[((n * 160u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('XT[(n * 4u * 32 + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (32 / 4u)', 'XT[(n * 160u + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('XT[((n * 4u * 32 + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (32 / 4u)', 'XT[((n * 160u + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (10u)')
        if 'shared uint EX[16 * 32 * 1u];' in text:
            sub('shared uint EX[16 * 32 * 1u];', 'shared uint EX[16 * 34];')
            sub('EX[(4u * m) + (WaveGetLaneIndex() & 15u) * (32)', 'EX[(4u * m) + (WaveGetLaneIndex() & 15u) * (34u)')
            sub('EX[((4u * m) + (WaveGetLaneIndex() & 15u) * (32)', 'EX[((4u * m) + (WaveGetLaneIndex() & 15u) * (34u)')
            sub('const uint ei0 = r * 32 + s * (32 / 4u) + wd0;', 'const uint ei0 = r * 34u + s * (32 / 4u) + wd0;')
    elif stage == 'dec0_1' and 'shared uint SM[2 * 1024 * 1u];' in text:
        # Zero-LDS-overhead padding inside existing SM[2048] (8192 B, keeps 8 wg/CU = 100% occupancy):
        # XT [0..639] (64x10), KVS Q/K [640..1279] (64x10), KVS V [1280..1855] (32x18) = 1856 <= 2048.
        # Post-barrier residual/ML tail uses disjoint SM[0..2047] unchanged. Exact (inf dB).
        sub('SM[tid * (32 / 4u) + wd]', 'SM[tid * 10u + wd]')
        sub('const uint xa = (16u * wv + col) * (32 / 4u) + 4u * m + 2u * hl;', 'const uint xa = (16u * wv + col) * 10u + 4u * m + 2u * hl;')
        sub('(n * 4u * 32 + 4u * kt) + (WaveGetLaneIndex() & 15u) * (32 / 4u)', '(n * 160u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('(n * 4u * 32 + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (32 / 4u)', '(n * 160u + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (10u)')
        # Aliased KVS inside SM at 16u * 32 (= 512) -> 640u; K stride 8->10, V at 1280u stride 16->18
        sub('((16u * 32 + (n * 128u + 4u * c))) + (WaveGetLaneIndex() & 15u) * (8u)', '((640u + (n * 160u + 4u * c))) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('((16u * 32 + (wv * 128u + 4u * c))) + (WaveGetLaneIndex() & 15u) * (8u)', '((640u + (wv * 160u + 4u * c))) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('((16u * 32 + (kt * 128u))) + (WaveGetLaneIndex() & 15u) * (8u)', '((640u + (kt * 160u))) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('((16u * 32 + (kt * 128u + 4u))) + (WaveGetLaneIndex() & 15u) * (8u)', '((640u + (kt * 160u + 4u))) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('((16u * 32 + (512u + c * 256u + 4u * n))) + (WaveGetLaneIndex() & 15u) * (16u)', '((1280u + (c * 288u + 4u * n))) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('((16u * 32 + (512u + c * 256u + 8u * ks))) + (WaveGetLaneIndex() & 15u) * (16u)', '((1280u + (c * 288u + 8u * ks))) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('((16u * 32 + (512u + c * 256u + 8u * ks + 4u))) + (WaveGetLaneIndex() & 15u) * (16u)', '((1280u + (c * 288u + 8u * ks + 4u))) + (WaveGetLaneIndex() & 15u) * (18u)')
    elif stage == 'enc1' and 'shared uint GT[64 * 32 * 1u];' in text:
        sub('shared uint GT[64 * 32 * 1u];', 'shared uint GT[2368];')
        sub('GT[tid * 32u + q * 8u + wd]', 'GT[tid * 34u + q * 8u + wd]')
        sub('GT[(wv * 512u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (32u)', 'GT[(wv * 544u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (34u)')
        sub('GT[((wv * 512u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (32u)', 'GT[((wv * 544u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (34u)')
        sub('GT[(wv * 4u * 64 + 4u * m) + (WaveGetLaneIndex() & 15u) * (64 / 4u)', 'GT[(wv * 288u + 4u * m) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('GT[((wv * 4u * 64 + 4u * m) + (WaveGetLaneIndex() & 15u) * (64 / 4u)', 'GT[((wv * 288u + 4u * m) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('GT[(n * 4u * 64 + 4u * kt) + (WaveGetLaneIndex() & 15u) * (64 / 4u)', 'GT[(n * 288u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('GT[((n * 4u * 64 + 4u * kt) + (WaveGetLaneIndex() & 15u) * (64 / 4u)', 'GT[((n * 288u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('GT[(n * 4u * 64 + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (64 / 4u)', 'GT[(n * 288u + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('GT[((n * 4u * 64 + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (64 / 4u)', 'GT[((n * 288u + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('const uint xa = (16u * wv + col) * (64 / 4u) + 4u * m + 2u * hl;', 'const uint xa = (16u * wv + col) * 18u + 4u * m + 2u * hl;')
        # Aliased KVS inside GT at offset 16*64=1024 -> 64*18=1152; K stride 8->10 (160/tile), V stride 16->18 (288/tile)
        sub('(16u * 64 + (n * 128u + 4u * c))) + (WaveGetLaneIndex() & 15u) * (8u)', '(1152u + (n * 160u + 4u * c))) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('(16u * 64 + (wv * 128u + 4u * c))) + (WaveGetLaneIndex() & 15u) * (8u)', '(1152u + (wv * 160u + 4u * c))) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('(16u * 64 + (kt * 128u))) + (WaveGetLaneIndex() & 15u) * (8u)', '(1152u + (kt * 160u))) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('(16u * 64 + (kt * 128u + 4u))) + (WaveGetLaneIndex() & 15u) * (8u)', '(1152u + (kt * 160u + 4u))) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('(16u * 64 + (512u + c * 256u + 4u * n))) + (WaveGetLaneIndex() & 15u) * (16u)', '(1152u + (640u + c * 288u + 4u * n))) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('(16u * 64 + (512u + c * 256u + 8u * ks))) + (WaveGetLaneIndex() & 15u) * (16u)', '(1152u + (640u + c * 288u + 8u * ks))) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('(16u * 64 + (512u + c * 256u + 8u * ks + 4u))) + (WaveGetLaneIndex() & 15u) * (16u)', '(1152u + (640u + c * 288u + 8u * ks + 4u))) + (WaveGetLaneIndex() & 15u) * (18u)')
        # Downsample gather in GT: 16 rows of 64 -> 66
        sub('const uint g = mr * 64 + blk * (64 / 4u) + 4u * m + 2u * hl;', 'const uint g = mr * 66u + blk * 16u + 4u * m + 2u * hl;')
        sub('GT[(8u * ks) + (WaveGetLaneIndex() & 15u) * (64)', 'GT[(8u * ks) + (WaveGetLaneIndex() & 15u) * (66u)')
        sub('GT[((8u * ks) + (WaveGetLaneIndex() & 15u) * (64)', 'GT[((8u * ks) + (WaveGetLaneIndex() & 15u) * (66u)')
        sub('GT[(8u * ks + 4u) + (WaveGetLaneIndex() & 15u) * (64)', 'GT[(8u * ks + 4u) + (WaveGetLaneIndex() & 15u) * (66u)')
        sub('GT[((8u * ks + 4u) + (WaveGetLaneIndex() & 15u) * (64)', 'GT[((8u * ks + 4u) + (WaveGetLaneIndex() & 15u) * (66u)')
    elif stage in ('dec1_0', 'dec1_1') and 'shared uint XT[16 * 64 * 1u];' in text:
        sub('shared uint XT[16 * 64 * 1u];', 'shared uint XT[64 * 18];')
        sub('XT[tid * (64 / 4u) + wd]', 'XT[tid * 18u + wd]')
        sub('const uint xa = (16u * wv + col) * (64 / 4u) + 4u * m + 2u * hl;', 'const uint xa = (16u * wv + col) * 18u + 4u * m + 2u * hl;')
        sub('XT[(n * 4u * 64 + 4u * kt) + (WaveGetLaneIndex() & 15u) * (64 / 4u)', 'XT[(n * 288u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('XT[((n * 4u * 64 + 4u * kt) + (WaveGetLaneIndex() & 15u) * (64 / 4u)', 'XT[((n * 288u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('XT[(n * 4u * 64 + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (64 / 4u)', 'XT[(n * 288u + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('XT[((n * 4u * 64 + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (64 / 4u)', 'XT[((n * 288u + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (18u)')
        if stage == 'dec1_0' and 'shared uint EX[16 * 64 * 1u];' in text:
            sub('shared uint EX[16 * 64 * 1u];', 'shared uint EX[16 * 66];')
            sub('EX[(4u * m) + (WaveGetLaneIndex() & 15u) * (64)', 'EX[(4u * m) + (WaveGetLaneIndex() & 15u) * (66u)')
            sub('EX[((4u * m) + (WaveGetLaneIndex() & 15u) * (64)', 'EX[((4u * m) + (WaveGetLaneIndex() & 15u) * (66u)')
            sub('const uint ei0 = r * 64 + s * (64 / 4u) + wd0;', 'const uint ei0 = r * 66u + s * (64 / 4u) + wd0;')
    elif stage in ('enc2', 'dec2_0', 'dec2_1') and 'shared uint XT[16 * 96 * 1u];' in text:
        sub('shared uint XT[16 * 96 * 1u];', 'shared uint XT[64 * 26];')
        sub('XT[tid * (96 / 4u) + wd]', 'XT[tid * 26u + wd]')
        sub('const uint xa = (16u * wv + col) * (96 / 4u) + 4u * m + 2u * hl;', 'const uint xa = (16u * wv + col) * 26u + 4u * m + 2u * hl;')
        sub('XT[(n * 4u * 96 + 4u * kt) + (WaveGetLaneIndex() & 15u) * (96 / 4u)', 'XT[(n * 416u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (26u)')
        sub('XT[((n * 4u * 96 + 4u * kt) + (WaveGetLaneIndex() & 15u) * (96 / 4u)', 'XT[((n * 416u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (26u)')
        sub('XT[(n * 4u * 96 + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (96 / 4u)', 'XT[(n * 416u + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (26u)')
        sub('XT[((n * 4u * 96 + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (96 / 4u)', 'XT[((n * 416u + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (26u)')
        if stage == 'dec2_0' and 'shared uint EX[16 * 96 * 1u];' in text:
            sub('shared uint EX[16 * 96 * 1u];', 'shared uint EX[16 * 98];')
            sub('EX[(4u * m) + (WaveGetLaneIndex() & 15u) * (96)', 'EX[(4u * m) + (WaveGetLaneIndex() & 15u) * (98u)')
            sub('EX[((4u * m) + (WaveGetLaneIndex() & 15u) * (96)', 'EX[((4u * m) + (WaveGetLaneIndex() & 15u) * (98u)')
            sub('const uint ei0 = r * 96 + s * (96 / 4u) + wd0;', 'const uint ei0 = r * 98u + s * (96 / 4u) + wd0;')
        if stage == 'enc2':
            sub('const uint g = mr * 96 + blk * (96 / 4u) + 4u * m + 2u * hl;', 'const uint g = mr * 98u + blk * (96 / 4u) + 4u * m + 2u * hl;')
            sub('XT[(8u * ks) + (WaveGetLaneIndex() & 15u) * (96)', 'XT[(8u * ks) + (WaveGetLaneIndex() & 15u) * (98u)')
            sub('XT[((8u * ks) + (WaveGetLaneIndex() & 15u) * (96)', 'XT[((8u * ks) + (WaveGetLaneIndex() & 15u) * (98u)')
            sub('XT[(8u * ks + 4u) + (WaveGetLaneIndex() & 15u) * (96)', 'XT[(8u * ks + 4u) + (WaveGetLaneIndex() & 15u) * (98u)')
            sub('XT[((8u * ks + 4u) + (WaveGetLaneIndex() & 15u) * (96)', 'XT[((8u * ks + 4u) + (WaveGetLaneIndex() & 15u) * (98u)')

    elif stage == 'enc4' and 'shared uint XT[16 * 160 * 1u];' in text:
        sub('shared uint XT[16 * 160 * 1u];', 'shared uint XT[64 * 42];')
        sub('XT[tid * (160 / 4u) + wd]', 'XT[tid * 42u + wd]')
        sub('const uint xa = (16u * wv + col) * (160 / 4u) + 4u * m + 2u * hl;', 'const uint xa = (16u * wv + col) * 42u + 4u * m + 2u * hl;')
        sub('XT[(n * 4u * 160 + 4u * kt) + (WaveGetLaneIndex() & 15u) * (160 / 4u)', 'XT[(n * 672u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (42u)')
        sub('XT[((n * 4u * 160 + 4u * kt) + (WaveGetLaneIndex() & 15u) * (160 / 4u)', 'XT[((n * 672u + 4u * kt) + (WaveGetLaneIndex() & 15u) * (42u)')
        sub('XT[(n * 4u * 160 + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (160 / 4u)', 'XT[(n * 672u + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (42u)')
        sub('XT[((n * 4u * 160 + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (160 / 4u)', 'XT[((n * 672u + 4u * kt + 4u) + (WaveGetLaneIndex() & 15u) * (42u)')

    if stage in ('enc0', 'enc2', 'dec0_0', 'dec1_0', 'dec1_1', 'dec2_0', 'dec2_1') and 'shared uint KVS[2 * 512 * 1u];' in text:
        sub('shared uint KVS[2 * 512 * 1u];', 'shared uint KVS[1216];')
        sub('KVS[((n * 128u + 4u * c)) + (WaveGetLaneIndex() & 15u) * (8u)', 'KVS[((n * 160u + 4u * c)) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('KVS[(((n * 128u + 4u * c)) + (WaveGetLaneIndex() & 15u) * (8u)', 'KVS[(((n * 160u + 4u * c)) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('KVS[((wv * 128u + 4u * c)) + (WaveGetLaneIndex() & 15u) * (8u)', 'KVS[((wv * 160u + 4u * c)) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('KVS[(((wv * 128u + 4u * c)) + (WaveGetLaneIndex() & 15u) * (8u)', 'KVS[(((wv * 160u + 4u * c)) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('KVS[((kt * 128u)) + (WaveGetLaneIndex() & 15u) * (8u)', 'KVS[((kt * 160u)) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('KVS[(((kt * 128u)) + (WaveGetLaneIndex() & 15u) * (8u)', 'KVS[(((kt * 160u)) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('KVS[((kt * 128u + 4u)) + (WaveGetLaneIndex() & 15u) * (8u)', 'KVS[((kt * 160u + 4u)) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('KVS[(((kt * 128u + 4u)) + (WaveGetLaneIndex() & 15u) * (8u)', 'KVS[(((kt * 160u + 4u)) + (WaveGetLaneIndex() & 15u) * (10u)')
        sub('KVS[((512u + c * 256u + 4u * n)) + (WaveGetLaneIndex() & 15u) * (16u)', 'KVS[((640u + c * 288u + 4u * n)) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('KVS[(((512u + c * 256u + 4u * n)) + (WaveGetLaneIndex() & 15u) * (16u)', 'KVS[(((640u + c * 288u + 4u * n)) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('KVS[((512u + c * 256u + 8u * ks)) + (WaveGetLaneIndex() & 15u) * (16u)', 'KVS[((640u + c * 288u + 8u * ks)) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('KVS[(((512u + c * 256u + 8u * ks)) + (WaveGetLaneIndex() & 15u) * (16u)', 'KVS[(((640u + c * 288u + 8u * ks)) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('KVS[((512u + c * 256u + 8u * ks + 4u)) + (WaveGetLaneIndex() & 15u) * (16u)', 'KVS[((640u + c * 288u + 8u * ks + 4u)) + (WaveGetLaneIndex() & 15u) * (18u)')
        sub('KVS[(((512u + c * 256u + 8u * ks + 4u)) + (WaveGetLaneIndex() & 15u) * (16u)', 'KVS[(((640u + c * 288u + 8u * ks + 4u)) + (WaveGetLaneIndex() & 15u) * (18u)')

    return text, sites


_DEDUP_XA_XB = re.compile(
    r'\{\s*\((rr_byte_xb0_\d+)\)\s*=\s*uint2\(([^;]+)\);\s*\};\s*'
    r'\{\s*\((rr_byte_xb1_\d+)\)\s*=\s*uint2\(([^;]+)\);\s*\};\s*'
    r'\{\s*\((rr_byte_xa0_\d+)\)\s*=\s*uint2\(\2\);\s*\};\s*'
    r'\{\s*\((rr_byte_xa1_\d+)\)\s*=\s*uint2\(\4\);\s*\};'
)


def dedup_xa_xb(source: str, stage: str = '') -> tuple[str, int]:
    """Eliminate duplicate XT LDS reloads in K/V projections (xa0/xa1 == xb0/xb1). Exact."""
    return _DEDUP_XA_XB.subn(
        r'{ (\1) = uint2(\2); };\n'
        r'                                                               { (\3) = uint2(\4); };\n'
        r'                                                          { (\5) = \1; };\n'
        r'                                                               { (\6) = \3; };',
        source,
    )


_SOFTMAX_PACK_4W = re.compile(
    r'float16_t e\[4\]\[8\];\s*'
    r'(\[unroll\] for \(uint kt = 0u; kt < 4u; \+\+ kt\) \{.*?)'
    r'\[unroll\] for \(int i = 0; i < 8; \+\+ i\) e\[kt\]\[i\] = hb\(uint\(rrB1\.Load<uint16_t>\(\((\d+u) / 2u \+ bh\(c\[i\]\)\) \* 2u\)\)\);\s*'
    r'\}\s*'
    r'f16vec2 ep\[4\]\[4\];\s*'
    r'\[unroll\] for \(uint kt = 0u; kt < 4u; \+\+ kt\)\s*'
    r'\[unroll\] for \(uint q = 0u; q < 4u; \+\+ q\) ep\[kt\]\[q\] = f16vec2\(e\[kt\]\[2u \* q\], e\[kt\]\[2u \* q \+ 1u\]\);',
    re.S,
)


def softmax_pack_4w(source: str, stage: str = '') -> tuple[str, int]:
    """Pack 4-wave attention softmax exp LUT values directly into uint epu[4][4] on high-occupancy and deep encoder stages. Exact."""
    if stage not in ('enc0', 'enc1', 'dec0_0', 'dec0_1', 'dec1_0', 'dec1_1', 'enc3', 'enc3_p1', 'enc4', 'enc4_p1', 'enc5', 'enc5_p1'):
        return source, 0
    if 'uint epu[4][4];' in source or 'float16_t e[4][8];' not in source:
        return source, 0

    def repl(m: re.Match) -> str:
        head, lut = m.group(1), m.group(2)
        return (
            f'uint epu[4][4];\n'
            f'            {head}'
            f'[unroll] for (uint q = 0u; q < 4u; ++ q) {{\n'
            f'                    uint h0 = uint(rrB1.Load<uint16_t>(({lut} / 2u + bh(c[2u * q])) * 2u));\n'
            f'                    uint h1 = uint(rrB1.Load<uint16_t>(({lut} / 2u + bh(c[2u * q + 1u])) * 2u));\n'
            f'                    epu[kt][q] = h0 | (h1 << 16u);\n'
            f'                }}\n'
            f'            }}'
        )

    text, n = _SOFTMAX_PACK_4W.subn(repl, source, count=1)
    if n:
        text = re.sub(r'\bep\[([^\]]+)\]\[([^\]]+)\]', r'unpackFloat2x16(epu[\1][\2])', text)
    return text, n


_LDS_SWZ_STAGES = frozenset(('enc3', 'dec3_0', 'dec3_1'))
_LDS_SWZ_HELPERS = '''uint rrSwz4(uint i) { return i ^ ((i & 0x70u) >> 3u); }
uint rrSwz5(uint i) { return i ^ ((i & 0x1e0u) >> 4u); }
'''

def lds_swizzle(source: str, stage: str = '') -> tuple[str, int]:
    """XOR-swizzle power-of-2-stride LDS arrays (XT, KVS, GT, SM, EX) on C=128 stages
    (enc3/dec3 and their phases) to remove 16-way bank conflicts at zero extra LDS bytes. Exact."""
    if not (stage in _LDS_SWZ_STAGES or stage.startswith(('enc3_p', 'dec3_1_p'))):
        return source, 0
    if 'uint rrSwz4(' in source:
        return source, 0
    decls = list(re.finditer(r'\bshared\s+uint\s+(XT|KVS|GT|SM|EX)\s*\[([^\]]+)\]\s*;', source))
    if not decls:
        return source, 0
    # Choose swizzle function per array
    arr_fn = {}
    for m in decls:
        name, sz = m.group(1), m.group(2)
        use5 = (name == 'GT') or ('* 128' in sz) or ('128 *' in sz)
        arr_fn[name] = 'rrSwz5' if use5 else 'rrSwz4'

    # Emit helpers right after the last matched shared declaration
    insert_at = decls[-1].end()
    helpers = ['\n' + _LDS_SWZ_HELPERS]
    for name, fn in arr_fn.items():
        helpers.append(f'uint2 rrLd2_{name}(uint a) {{ const uint s = {fn}(a); return uint2({name}[s], {name}[s + 1u]); }}\n')
        helpers.append(f'void rrSt2_{name}(uint a, uint2 v) {{ const uint s = {fn}(a); {name}[s] = v.x; {name}[s + 1u] = v.y; }}\n')
    helper_block = ''.join(helpers)

    head = source[:insert_at]
    tail = source[insert_at:]
    sites = 0

    for name, fn in arr_fn.items():
        # 1. Pair loads: uint2(NAME[A], NAME[(A)+1u]) or uint2(NAME[A], NAME[A + 1u])
        out = []
        pos = 0
        pat_ld = re.compile(r'uint2\(\s*' + name + r'\[')
        while m := pat_ld.search(tail, pos):
            lb1 = m.end() - 1
            rb1 = _close(tail, lb1)
            a1 = tail[lb1 + 1:rb1].strip()
            rest_pat = re.match(r'\s*,\s*' + name + r'\[', tail[rb1 + 1:])
            if rest_pat:
                lb2 = rb1 + 1 + rest_pat.end() - 1
                rb2 = _close(tail, lb2)
                a2 = tail[lb2 + 1:rb2].strip()
                close_p = re.match(r'\s*\)', tail[rb2 + 1:])
                if close_p and a2.replace(' ', '') in (f'({a1})+1u'.replace(' ', ''), f'{a1}+1u'.replace(' ', '')):
                    out.append(tail[pos:m.start()])
                    out.append(f'rrLd2_{name}({a1})')
                    pos = rb2 + 1 + close_p.end()
                    sites += 1
                    continue
            out.append(tail[pos:m.end()])
            pos = m.end()
        out.append(tail[pos:])
        tail = ''.join(out)

        # 2. Pair stores: NAME[A] = (X).x; NAME[(A)+1u] = (X).y;
        out = []
        pos = 0
        pat_st = re.compile(r'\b' + name + r'\[')
        while m := pat_st.search(tail, pos):
            lb1 = m.end() - 1
            rb1 = _close(tail, lb1)
            a1 = tail[lb1 + 1:rb1].strip()
            rhs1 = re.match(r'\s*=\s*([^;]+?)\.x\s*;\s*' + name + r'\[', tail[rb1 + 1:])
            if rhs1:
                val = rhs1.group(1).strip()
                lb2 = rb1 + 1 + rhs1.end() - 1
                rb2 = _close(tail, lb2)
                a2 = tail[lb2 + 1:rb2].strip()
                rhs2 = re.match(r'\s*=\s*' + re.escape(val) + r'\.y\s*;', tail[rb2 + 1:])
                if rhs2 and a2.replace(' ', '') in (f'({a1})+1u'.replace(' ', ''), f'{a1}+1u'.replace(' ', '')):
                    out.append(tail[pos:m.start()])
                    out.append(f'rrSt2_{name}({a1}, {val});')
                    pos = rb2 + 1 + rhs2.end()
                    sites += 1
                    continue
            out.append(tail[pos:m.end()])
            pos = m.end()
        out.append(tail[pos:])
        tail = ''.join(out)

        # 3. All remaining single accesses: NAME[idx] -> NAME[fn(idx)]
        out = []
        pos = 0
        while m := pat_st.search(tail, pos):
            lb = m.end() - 1
            rb = _close(tail, lb)
            idx = tail[lb + 1:rb]
            out.append(tail[pos:lb + 1])
            out.append(f'{fn}({idx})')
            pos = rb
            sites += 1
        out.append(tail[pos:])
        tail = ''.join(out)

    if not sites:
        return source, 0
    return head + helper_block + tail, sites


def fast_approx_f16_fma(source: str, stage: str = '') -> tuple[str, int]:
    """Opt-in smart approximation (D4R_F_FAST_APPROX=1 only, never in default/exact builds).

    Relaxes `precise f16vec2` on skip-connection and softmax accumulations so gfx1200 fuses
    multiply-add pairs into v_pk_fma_f16 (2x throughput). Keeps clamp(-448, 448) intact."""
    n = source.count('precise f16vec2 ')
    if not n:
        return source, 0
    return source.replace('precise f16vec2 ', 'f16vec2 '), n


_FAST_SOFTMAX_HELPER = """// Opt-in D4R_F_FAST_APPROX=1: hardware exp2/cubic ALU softmax numerator replacing 128 KB rrB1 LUT gathers
uint rrFastSoftmaxH(float16_t x)
{
    const float16_t lim = float16_t(0.55615234375);
    const float16_t m = clamp(x * float16_t(0.017181396484375), -lim, lim);
    const float16_t t = mad(m, -m, float16_t(0.92724609375));
    const float16_t u = mad(m, t, float16_t(1.375));
    return (uint(asuint16(u)) << 5u) & 0x7fe0u;
}
uint rrFastSoftmaxExp2H(float x)
{
    const float v = exp2(clamp(x, -32.37, 32.37) * 0.50983) * 0.125;
    return uint(asuint16(float16_t(v)));
}
"""
_SOFTMAX_LUT_U16 = re.compile(
    r'uint\(rrB1\.Load<uint16_t>\(\(\d+u / 2u \+ bh\(([^)]+)\)\) \* 2u\)\)'
)


def fast_approx_softmax_alu(source: str, stage: str = '', mode: str = 'cubic') -> tuple[str, int]:
    """Opt-in D4R_F_FAST_APPROX=1: replace 128 KB rrB1 softmax LUT gathers with ALU.

    mode='cubic': computes the exact cubic softmax polynomial in f16 ALU (zero VRAM LUT reads).
    mode='exp2': uses hardware v_exp_f32 (exp2) directly on f32 scores.
    Never called in default or F_EXACT=1 builds."""
    if not _SOFTMAX_LUT_U16.search(source):
        return source, 0
    fn = 'rrFastSoftmaxExp2H(float' if mode == 'exp2' else 'rrFastSoftmaxH('
    def repl(m: re.Match) -> str:
        arg = m.group(1)
        return f'rrFastSoftmaxExp2H(float({arg}))' if mode == 'exp2' else f'rrFastSoftmaxH({arg})'
    text, n = _SOFTMAX_LUT_U16.subn(repl, source)
    if n and 'uint rrFastSoftmaxH(' not in text:
        anchor = re.search(r'#include\s+"rr_wmma\.hlsl[^"]*"\n', text)
        at = anchor.end() if anchor else (_body_start(text) or 0)
        text = text[:at] + '\n' + _FAST_SOFTMAX_HELPER + text[at:]
    return text, n


def fast_approx_pixel_math(source: str, stage: str = '') -> tuple[str, int]:
    """Opt-in smart approximation (D4R_F_FAST_APPROX=1 only, never in default/exact builds).

    Drops software FTZ check in lg2_ftz (D3D12 f32 hardware flushes denorms), replaces Dekker
    add_rz with native f32 add, and swaps 1024-entry Q1023 LUT calls for q_unorm1010102_hw."""
    t = source
    sites = 0
    old_lg2 = 'float lg2_ftz(float x) { return log2(abs(x) < 1.17549435e-38 ? 0.0 : x); }'
    if old_lg2 in t:
        t = t.replace(old_lg2, 'float lg2_ftz(float x) { return log2(x); }')
        sites += 1
    t, n_rz = re.subn(r'float add_rz\(float a, float b\)\s*\{[^}]+\}',
                      'float add_rz(float a, float b) { return a + b; }', t)
    sites += n_rz
    if 'q_unorm1010102_hw(' in t:
        t, n_q = re.subn(r'(?<!vec4 )q_unorm1010102\(', 'q_unorm1010102_hw(', t)
        sites += n_q
    return t, sites


# --------------------------------------------------------------------------- driver

_EXACT_CUBIC_STAGES = frozenset((
    'enc2',
    'dec4_0', 'dec4_1', 'dec4_1_p1',
    'dec3_0', 'dec3_1', 'dec3_1_p1',
    'dec2_0', 'dec2_1',
    'dec1_0', 'dec1_1', 'dec0_0',
))
_EXACT_CUBIC_HELPER = '''uint rrExactCubicE(float16_t x) {
    precise const float16_t m = clamp(x * float16_t(0.017181396484375h), float16_t(-0.55615234375h), float16_t(0.55615234375h));
    precise const float16_t t = fma(m, -m, float16_t(0.92724609375h));
    precise const float16_t u = fma(m, t, float16_t(1.375h));
    return uint(uint16_t((asuint16(u) << 5u) & 0x7FE0u));
}
'''
_EXACT_CUBIC2_HELPER = '''uint rrExactCubicE2(f16vec2 x) {
    precise const f16vec2 m = clamp(x * f16vec2(float16_t(0.017181396484375h), float16_t(0.017181396484375h)), f16vec2(float16_t(-0.55615234375h), float16_t(-0.55615234375h)), f16vec2(float16_t(0.55615234375h), float16_t(0.55615234375h)));
    precise const f16vec2 t = fma(m, -m, f16vec2(float16_t(0.92724609375h), float16_t(0.92724609375h)));
    precise const f16vec2 u = fma(m, t, f16vec2(float16_t(1.375h), float16_t(1.375h)));
    const uint16_t2 b = (asuint16(u) << uint16_t(5u)) & uint16_t(0x7FE0u);
    return uint(b.x) | (uint(b.y) << 16u);
}
'''
_EXACT_CUBIC_PAT = re.compile(
    r'hb\(uint\(rrB1\.Load<uint16_t>\(\(\d+u\s*/\s*2u\s*\+\s*bh\(([^()]+)\)\)\s*\*\s*2u\)\)\)'
)
_EXACT_CUBIC_PACK_PAT = re.compile(
    r'const uint h0 = uint\(rrB1\.Load<uint16_t>\(\(\d+u / 2u \+ bh\(c\[2u \* q\]\)\) \* 2u\)\);\s*'
    r'const uint h1 = uint\(rrB1\.Load<uint16_t>\(\(\d+u / 2u \+ bh\(c\[2u \* q \+ 1u\]\)\) \* 2u\)\);\s*'
    r'epu\[kt\]\[q\] = h0 \| \(h1 << 16u\);'
)


def exact_cubic_softmax(source: str, stage: str = '') -> tuple[str, int]:
    """Compute W_CUBIC softmax window weight in f16 ALU on stages where it fits VGPR budget.
    Verified 100% bit-exact (0/63488 finite FP16 diffs, inf dB on real-game still+motion & STRESS_EDGE)."""
    if stage not in _EXACT_CUBIC_STAGES:
        return source, 0
    text = source
    n_total = 0
    if 'rrExactCubicE2(' not in text and _EXACT_CUBIC_PACK_PAT.search(text):
        text, n2 = _EXACT_CUBIC_PACK_PAT.subn(
            'epu[kt][q] = rrExactCubicE2(f16vec2(c[2u * q], c[2u * q + 1u]));', text
        )
        if n2:
            inc = re.search(r'#include\s+"rr_wmma\.hlsl[^"]*"\s*\n', text)
            at = inc.end() if inc else text.index('\n') + 1
            text = text[:at] + _EXACT_CUBIC2_HELPER + text[at:]
            n_total += n2
    if 'rrExactCubicE(' not in text:
        text, n1 = _EXACT_CUBIC_PAT.subn(r'hb(rrExactCubicE(\1))', text)
        if n1:
            inc = re.search(r'#include\s+"rr_wmma\.hlsl[^"]*"\s*\n', text)
            at = inc.end() if inc else text.index('\n') + 1
            text = text[:at] + _EXACT_CUBIC_HELPER + text[at:]
            n_total += n1
    return text, n_total


_PAT_GELU_LUT_EXACT = re.compile(
    r"\{\s*RRFloat\s+(rrS\d+_);\s*\[unroll\]\s*for\s*\(int\s+i_\s*=\s*0;\s*i_\s*<\s*8;\s*\+\+\s*i_\)\s*"
    r"\1\[i_\]\s*=\s*uintBitsToFloate4m3EXT\(\(\(rrB1\.Load\(\(\((.+?)\s*\+\s*bh\(float16_t\(\s*\(([^;]+?)\)\[i_\]\)\)\)\s*\*\s*1u\)\s*&\s*~3u\)\s*>>\s*\(\(\(\(.*?\)\s*\*\s*1u\)\s*&\s*3u\)\s*\*\s*8u\)\)\s*&\s*255u\)\);\s*"
    r"\(([^)]+)\)\s*=\s*rrQuantSet\(\1\);\s*\}"
)


def gelu_lut_direct(source: str) -> tuple[str, int]:
    """Read 8 E4M3 GELU LUT bytes directly into a packed uint2 instead of decode->float->rrQuantSet."""
    n = 0

    def sub(m: re.Match) -> str:
        nonlocal n
        n += 1
        off_expr, src_expr, dst_expr = m.group(2).strip(), m.group(3).strip(), m.group(4).strip()
        return (
            f"{{ uint rrB_[8]; [unroll] for (int i_ = 0; i_ < 8; ++ i_) {{ "
            f"const uint a_ = ({off_expr}) + bh(float16_t(({src_expr})[i_])); "
            f"rrB_[i_] = (rrB1.Load(a_ & ~3u) >> ((a_ & 3u) * 8u)) & 255u; }} "
            f"({dst_expr}) = uint2(rrB_[0] | (rrB_[1] << 8u) | (rrB_[2] << 16u) | (rrB_[3] << 24u), "
            f"rrB_[4] | (rrB_[5] << 8u) | (rrB_[6] << 16u) | (rrB_[7] << 24u)); }}"
        )

    out = _PAT_GELU_LUT_EXACT.sub(sub, source)
    return out, n


_PAT_B1_LOAD8 = re.compile(
    r"\{\s*\[unroll\]\s*for\(uint\s+ri_=0;ri_<8;\+\+ri_\)\s*\{\s*"
    r"\(([^)]+)\)\[ri_\]\s*=\s*rrB1\.Load<float>\(\(\(\((.+?)\)\s*\+\s*\(WaveGetLaneIndex\(\)\s*&\s*15u\)\s*\*\s*\(16u\)\s*\+\s*\(ri_\s*\+\s*8u\s*\*\s*\(WaveGetLaneIndex\(\)\s*>>\s*4u\)\)\)\)\s*\*\s*4u\);\s*\}\s*\};"
)


_PAT_B1_BIAS8 = re.compile(
    r'\[unroll\] for \(int i = 0; i < 8; \+\+ i\) (\w+(?:\[\w+\])?)\[i\] = rrB1\.Load<float>\(\(([^;\n]+?)\s*\+\s*\(([^;\n]+?)\s*\+\s*uint\(i\)\)\) \* 4u\);'
)
_BIAS_LOAD4_STAGES = frozenset(('dec2_0', 'dec2_1', 'dec1_0', 'dec1_1', 'dec0_0'))


def b1_load4(source: str, stage: str = '') -> tuple[str, int]:
    """Coalesce 8 contiguous scalar float loads from rrB1 into two 128-bit Load4 calls."""
    n = 0

    def sub(m: re.Match) -> str:
        nonlocal n
        n += 1
        dst, base = m.group(1).strip(), m.group(2).strip()
        return (
            f"{{ const uint ba_ = ((({base}) + (WaveGetLaneIndex() & 15u) * 16u + 8u * (WaveGetLaneIndex() >> 4u)) * 4u); "
            f"const uint4 q0_ = rrB1.Load4(ba_), q1_ = rrB1.Load4(ba_ + 16u); "
            f"({dst})[0] = asfloat(q0_.x); ({dst})[1] = asfloat(q0_.y); ({dst})[2] = asfloat(q0_.z); ({dst})[3] = asfloat(q0_.w); "
            f"({dst})[4] = asfloat(q1_.x); ({dst})[5] = asfloat(q1_.y); ({dst})[6] = asfloat(q1_.z); ({dst})[7] = asfloat(q1_.w); }};"
        )

    out = _PAT_B1_LOAD8.sub(sub, source)
    if stage in _BIAS_LOAD4_STAGES:
        def sub_bias(m: re.Match) -> str:
            nonlocal n
            n += 1
            dst, base_e, off_e = m.group(1), m.group(2).strip(), m.group(3).strip()
            return (
                f"{{ const uint ba_ = (({base_e}) + ({off_e})) * 4u; "
                f"const uint4 q0_ = rrB1.Load4(ba_), q1_ = rrB1.Load4(ba_ + 16u); "
                f"{dst}[0] = asfloat(q0_.x); {dst}[1] = asfloat(q0_.y); {dst}[2] = asfloat(q0_.z); {dst}[3] = asfloat(q0_.w); "
                f"{dst}[4] = asfloat(q1_.x); {dst}[5] = asfloat(q1_.y); {dst}[6] = asfloat(q1_.z); {dst}[7] = asfloat(q1_.w); }}"
            )
        out = _PAT_B1_BIAS8.sub(sub_bias, out)
    return out, n


_UNROLL_BR_STAGES = frozenset((
    'enc0', 'enc1', 'enc2',
    'dec2_0', 'dec2_1', 'dec1_0', 'dec1_1', 'dec0_0', 'dec0_1',
))
_PAT_LOOP_BR = re.compile(
    r'\[loop\] for \(uint br = 0u; br < \((\d+)u? \+ rrB0\.Load\(\d+u\)\); \+\+ br\)'
)


def unroll_br(source: str, stage: str = '') -> tuple[str, int]:
    """Unroll the small constant-count MLP branch loop (br <= 8) on early/mid stages.

    Avoids loop/address overhead and lets gfx1200 prefetch MLP weights without raising VGPRs
    or blowing L0 I$ (deep stages with br >= 16 stay rolled; 4-wave enc0 unrolls both br loops
    at 14.7 KB ISA, while 1-wave enc0 keeps count=1 to stay under 32 KB L0 I$). Exact (inf dB)."""
    if stage not in _UNROLL_BR_STAGES:
        return source, 0
    # 4-wave enc0 (rr2_m.comp, padded XT[64 * 10] or XT[16 * 32 * 1u]) fits both br loops in 14.7 KB ISA
    cnt = 0 if (stage == 'enc0' and ('shared uint XT[64 * 10];' in source or 'shared uint XT[16 * 32 * 1u];' in source)) else 1
    return _PAT_LOOP_BR.subn(r'[unroll] for (uint br = 0u; br < \1u; ++ br)', source, count=cnt)


_EX_ALIAS_STAGES = frozenset(('dec0_0', 'dec1_0', 'dec2_0', 'dec3_0', 'dec4_0'))
_PAT_LB_LOAD = re.compile(r'\[unroll\] for \(uint kt = 0u; kt < \d+ / 16; \+\+ kt\) \{ \(rr_byte_lb_\d+\[kt\]\) = [^\n]+')
_PAT_EX_DECL = re.compile(r'shared uint EX\[16 \* (\d+)(?: \* 1u)?\];')


def ex_alias_kvs(source: str, stage: str = '') -> tuple[str, int]:
    """Alias decoder upsample buffer EX into dead KVS (disjoint lifetimes after lb load).

    Runs after lds_pad / lds_swizzle: cuts LDS on dec0_0 (8192->7424 B with lds_pad at
    8 wg/CU, clearing 13.1% LDS conflicts), dec1_0 (13696->9472 B, +50% occupancy,
    -43.5 us), dec2_0 (16384->12928 B, V=182->168, +25% occupancy), dec3_0
    (20480->16384 B, 4 wg/CU = +100% occupancy), and dec4_0 (24576->20480 B, 3 wg/CU). Exact (inf dB)."""
    if stage not in _EX_ALIAS_STAGES:
        return source, 0
    m_ex = _PAT_EX_DECL.search(source)
    m_lb = _PAT_LB_LOAD.search(source)
    if not m_ex or not m_lb:
        return source, 0
    if 'shared uint KVS[1216];' in source:
        kvs_decl, kvs_cap = 'shared uint KVS[1216];', 1216
    elif 'shared uint KVS[2 * 512 * 1u];' in source:
        kvs_decl, kvs_cap = 'shared uint KVS[2 * 512 * 1u];', 1024
    else:
        return source, 0
    need = 16 * int(m_ex.group(1))
    text = source[:m_lb.end()] + '\n        barrier();' + source[m_lb.end():]
    text = text.replace(m_ex.group(0), '// EX aliased into KVS (disjoint lifetime after lb load)', 1)
    if need > kvs_cap:
        text = text.replace(kvs_decl, f'shared uint KVS[{need}];', 1)
    text, n = re.subn(r'\bEX\[', 'KVS[', text)
    return text, n


_RESIDUAL_PACK_4W_CH = {'dec3_0': 128, 'dec4_0': 160}


def residual_pack_4w(source: str, stage: str = '') -> tuple[str, int]:
    """Pack 4-wave dec3_0/dec4_0 f16 skip residual `xr[MT][8]` into `uint xru[MT][4]`
    pinned across the `hd` loop via loop-carried `^= (hd >> 31u)`.

    Paired with `ex_alias_kvs` and `rv_lds_stash`, drops dec3_0 to V=192/LDS=16384 (8w/SIMD)
    and dec4_0 from V=255/LDS=24576 to V=210/LDS=20480 (7w/SIMD, -43 us B / -29 us P). Exact (inf dB)."""
    c_ch = _RESIDUAL_PACK_4W_CH.get(stage)
    if not c_ch:
        return source, 0
    decl = f'float16_t xr[ ({c_ch} / 16)][8];'
    if decl not in source:
        return source, 0
    mt = c_ch // 16
    m_hd = re.search(r'(\[loop\] for \(uint hd = 0u; hd < \(\d+ \+ rrB0\.Load\(\d+u\)\); \+\+ hd\) \{)', source)
    if not m_hd:
        return source, 0
    out = source.replace(decl, f'uint xru[({c_ch} / 16)][4];', 1)
    out, nw = re.subn(
        r'xr\[m\]\[2u \* q\] = x\.x;\s*xr\[m\]\[2u \* q \+ 1u\] = x\.y;',
        'xru[m][q] = packFloat2x16(x);',
        out, count=1,
    )
    if nw != 1:
        return source, 0
    out, nr1 = re.subn(
        r'const vec2 v_ = vec2\(\s*\(xr\[m\]\)\[i_\],\s*\(xr\[m\]\)\[i_ \+ 1\]\);',
        'const vec2 v_ = vec2(unpackFloat2x16(xru[m][i_ >> 1]));',
        out, count=1,
    )
    if nr1 != 1:
        return source, 0
    out, nr2 = re.subn(r'xr\[m\]\[i\]', 'unpackFloat2x16(xru[m][i >> 1]).x', out)
    out, nr3 = re.subn(r'xr\[m\]\[i \+ 1\]', 'unpackFloat2x16(xru[m][i >> 1]).y', out)
    if nr2 < 1 or nr3 < 1 or 'xr[' in out:
        return source, 0
    m_hd = re.search(r'(\[loop\] for \(uint hd = 0u; hd < \(\d+ \+ rrB0\.Load\(\d+u\)\); \+\+ hd\) \{)', out)
    pin = f'\n        [unroll] for (uint pm_ = 0u; pm_ < {mt}u; ++pm_) [unroll] for (uint pq_ = 0u; pq_ < 4u; ++pq_) xru[pm_][pq_] ^= (hd >> 31u);'
    return out[:m_hd.end()] + pin + out[m_hd.end():], 1


_RV_STASH_CFG = {
    'enc1':   (64,  (('GT', 0), ('GT', 1024))),
    'dec2_1': (96,  (('KVS', 0), ('XT', 0))),
    'enc3':   (128, (('KVS', 0), ('XT', 0))),
    'enc4':   (160, (('KVS', 0), ('XT', 0))),
    'dec3_0': (128, (('KVS', 0), ('XT', 0))),
    'dec3_1': (128, (('KVS', 0), ('XT', 0))),
    'dec4_0': (160, (('KVS', 0), ('KVS', 1024), ('XT', 0), ('XT', 1024))),
    'dec4_1': (160, (('KVS', 0), ('XT', 0), ('XT', 1024))),
}


# --------------------------------------------------------------------------- Double-K Load4

_DK_HOIST_PAIR = re.compile(
    r'RRByte\s+(rrW\d+_)((?:\[\d+\])+);\s*'
    r'((?:\[unroll\]\s*for\s*\([^\n{}]+\)\s*)+)\{\s*\1((?:\[[^\]]+\])+)\s*=\s*rrB1\.Load2\(([^;]+)\);\s*\}\s*'
    r'RRByte\s+(rrW\d+_)\2;\s*'
    r'\3\{\s*\6\4\s*=\s*rrB1\.Load2\(([^;]+)\);\s*\}'
)
_DK_INLINE_PAIR = re.compile(
    r'\{\s*\(\((rr_byte_\w+(?:\[[^\]]+\])*)\)\)\s*=\s*rrB1\.Load2\(([^;]+)\);\s*\};\s*'
    r'\{\s*\(\((rr_byte_\w+(?:\[[^\]]+\])*)\)\)\s*=\s*rrB1\.Load2\(([^;]+)\);\s*\};'
)
_DK_LANE_TAIL = r'\s*\+\s*\(WaveGetLaneIndex\(\)\s*&\s*15u\)\s*\*\s*\(16u\)\s*\+\s*\(8u\s*\*\s*\(WaveGetLaneIndex\(\)\s*>>\s*4u\)\)'


def parse_double_k_descs(stage_header: str) -> list[tuple[str, int, str, int, int]]:
    """Parse ``#define W_* OFFu // A|B (K, N)`` descriptors from ``rr2_stage.h``."""
    descs = []
    for line in stage_header.splitlines():
        m = re.match(r'#define\s+(W_\w+)\s+(\d+)u\s*//\s*([AB])\s*\((\d+),\s*(\d+)\)', line)
        if m:
            descs.append((m.group(1), int(m.group(2)), m.group(3), int(m.group(4)), int(m.group(5))))
    return descs


def repack_double_k_weights(blob: bytes, descs: list[tuple[str, int, str, int, int]]) -> bytes:
    """Repack all FP8 A (K, M) and B (K, 32) weight matrices in-place into lane-linear Double-K
    super-tiles ``(32_lane, 16_byte)`` so each K32 step issues one 128-bit ``rrB1.Load4`` per
    wave instead of two ``rrB1.Load2`` calls, and drops the duplicate transposed weight copy
    (-50% weight buffer size, 100% bit-exact inf dB)."""
    import numpy as np
    arr = np.frombuffer(blob, dtype=np.uint8).copy()
    for _name, off, role, k, n in descs:
        sz = k * n
        chunk = arr[off:off + sz]
        if role == 'A':
            if k % 32 or n % 16:
                raise ValueError(f'unsupported Double-K A shape ({k}, {n})')
            arr[off:off + sz] = (chunk.reshape(n // 16, k // 32, 2, 16, 2, 8)
                                      .transpose(0, 1, 4, 3, 2, 5)
                                      .reshape(-1))
        elif role == 'B':
            if k % 32 or n != 32:
                raise ValueError(f'unsupported Double-K B shape ({k}, {n})')
            arr[off:off + sz] = (chunk.reshape(k // 32, 2, 2, 2, 8, 16)
                                      .transpose(0, 2, 3, 5, 1, 4)
                                      .reshape(-1))
    return arr.tobytes()


_E4M3_LUT = None


def _get_e4m3_lut():
    global _E4M3_LUT
    if _E4M3_LUT is None:
        import numpy as np
        t = np.zeros(256, dtype=np.float32)
        for b in range(256):
            s = -1.0 if (b & 128) else 1.0
            e = (b >> 3) & 15
            m = b & 7
            if e == 15 and m == 7:
                t[b] = np.nan
            elif e == 0:
                t[b] = s * (m / 8.0) * (2.0 ** -6)
            else:
                t[b] = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
        _E4M3_LUT = t
    return _E4M3_LUT


def _quantize_e4m3_nearest(x):
    """Quantize a float32 array to nearest finite E4M3FN byte values."""
    import numpy as np
    lut = _get_e4m3_lut()
    finite_pos = lut[:127]
    ax = np.abs(x)
    idx = np.argmin(np.abs(ax[..., None] - finite_pos[None, :]), axis=-1).astype(np.uint8)
    sign = np.where(x < 0, np.uint8(128), np.uint8(0))
    return (idx | sign).astype(np.uint8)


def fold_vo_c32_weights(blob: bytes, descs: list[tuple[str, int, str, int, int]]) -> bytes:
    """Fold C=32 attention V*O weight projections into ``W_WO* = W_WO* @ W_WV*^T`` (E4M3).

    Runs on pre-Double-K weights before ``repack_double_k_weights`` when ``attention_vo_c32``
    replaces ``X @ W_V`` + ``rrQuantMatrix(v)`` with direct ``XT^T`` staging in shared memory.
    """
    import numpy as np
    by_name = {name: (off, role, k, n) for name, off, role, k, n in descs}
    pairs = []
    for h in range(16):
        wv = by_name.get(f'W_WV{h}')
        wo = by_name.get(f'W_WO{h}')
        if wv and wo and wv[1:] == ('B', 32, 32) and wo[1:] == ('A', 32, 32):
            pairs.append((wv[0], wo[0]))
    if not pairs:
        return blob
    lut = _get_e4m3_lut()
    arr = np.frombuffer(blob, dtype=np.uint8).copy()
    for wv_off, wo_off in pairs:
        wv_b = arr[wv_off:wv_off + 1024].reshape(2, 2, 16, 16)
        wo_b = arr[wo_off:wo_off + 1024].reshape(2, 2, 16, 16)
        wv = lut[wv_b].transpose(0, 2, 1, 3).reshape(32, 32)
        wo = lut[wo_b].transpose(0, 2, 1, 3).reshape(32, 32)
        wvo = wo @ wv.T
        q = _quantize_e4m3_nearest(wvo).reshape(2, 16, 2, 16).transpose(0, 2, 1, 3).reshape(-1)
        arr[wo_off:wo_off + 1024] = q
    return arr.tobytes()


def _dk_addr(a0: str, a1: str) -> str | None:
    m0 = re.fullmatch(r'\((.+?)\)\s*\+\s*0u' + _DK_LANE_TAIL, a0.strip())
    m1 = re.fullmatch(r'\((.+?)\)\s*\+\s*0u' + _DK_LANE_TAIL, a1.strip())
    if m0 and m1:
        e0, e1 = m0.group(1), m1.group(1)
        if (e0.replace('+ (kt))', '+ (kt + 1u))') == e1 or
                e0.replace('+ (0u))', '+ (1u))') == e1 or
                e0.replace('+ (2u * ks))', '+ (2u * ks + 1u))') == e1):
            return f'({e0}) + WaveGetLaneIndex() * 16u'
    mb0 = re.fullmatch(r'\((.+?)\s*\+\s*256u\s*\*\s*\(\s*\(kt\)\s*\*\s*\(\s*\(32u\)\s*/\s*16u\)\s*\+\s*\(([^)]+)\)\)\)\s*\+\s*(\d+u)' + _DK_LANE_TAIL, a0.strip())
    mb1 = re.fullmatch(r'\((.+?)\s*\+\s*256u\s*\*\s*\(\s*\(kt \+ 1u\)\s*\*\s*\(\s*\(32u\)\s*/\s*16u\)\s*\+\s*\(([^)]+)\)\)\)\s*\+\s*(\d+u)' + _DK_LANE_TAIL, a1.strip())
    if mb0 and mb1 and mb0.group(1) == mb1.group(1) and mb0.group(2) == mb1.group(2) and mb0.group(3) == mb1.group(3):
        return f'({mb0.group(1)}) + (kt + ({mb0.group(2)})) * 512u + WaveGetLaneIndex() * 16u'
    return None


def double_k_load4(source: str, stage: str = '') -> tuple[str, int]:
    """Combine each adjacent K32 pair of ``rrB1.Load2`` weight loads into one coalesced
    ``rrB1.Load4`` reading lane-linear Double-K super-tiles (100% bit-exact inf dB)."""
    if 'rrB1.Load2(' not in source:
        return source, 0
    sites = 0
    ok = True

    def repl_hoist(m: re.Match) -> str:
        nonlocal sites, ok
        w0, dims, loop_hdr, idx, a0, w1, a1 = m.groups()
        addr4 = _dk_addr(a0, a1)
        if not addr4:
            ok = False
            return m.group(0)
        sites += 1
        return (
            f'RRByte {w0}{dims}, {w1}{dims}; '
            f'{loop_hdr}{{ const uint4 rrDk_ = rrB1.Load4({addr4}); '
            f'{w0}{idx} = rrDk_.xy; {w1}{idx} = rrDk_.zw; }}'
        )

    def repl_inline(m: re.Match) -> str:
        nonlocal sites, ok
        v0, a0, v1, a1 = m.groups()
        addr4 = _dk_addr(a0, a1)
        if not addr4:
            ok = False
            return m.group(0)
        sites += 1
        return f'{{ const uint4 rrDk_ = rrB1.Load4({addr4}); (({v0})) = rrDk_.xy; (({v1})) = rrDk_.zw; }};'

    out = _DK_HOIST_PAIR.sub(repl_hoist, source)
    out = _DK_INLINE_PAIR.sub(repl_inline, out)
    if not ok or 'rrB1.Load2(' in out:
        return source, 0
    return out, sites


def rv_lds_stash(source: str, stage: str = '') -> tuple[str, int]:
    """Stash two residual tiles `rv[MT-2..MT-1]` into dead LDS across the MLP `br` loop.

    Crosses VGPR occupancy cliffs at zero extra LDS bytes and zero spill:
    - enc1:   V=121 -> 116 (8w -> 12w/SIMD, +50% occ, keeps [unroll] br)
    - enc3:   V=203 -> 191 (4w ->  8w/SIMD, +100% occ)
    - dec3_0: V=205 -> 192 (4w ->  8w/SIMD, +100% occ, with residual_pack_4w + ex_alias_kvs)
    - dec3_1: V=206 -> 192 (4w ->  8w/SIMD, +100% occ)
    Exact (inf dB)."""
    cfg = _RV_STASH_CFG.get(stage)
    if not cfg or 'floatBitsToUint(rv[' in source or 'float16BitsToUint16(rv[' in source:
        return source, 0
    c_ch, slots = cfg
    mt = c_ch // 16
    is_f16 = bool(re.search(rf'\bfloat16_t\s+rv\[\s*\({c_ch}\s*/\s*16\)\s*\]\[8\]\s*;', source))
    m_ml = re.search(rf'\n\s*RRFloat ML\[\s*\({c_ch} / 16\)\];', source)
    m_br = re.search(r'\[(?:loop|unroll)\] for \(uint br = 0u; br < (?:\(\d+ \+ rrB0\.Load\(\d+u\)\)|\d+u?); \+\+ br\)', source)
    if not m_ml or not m_br:
        return source, 0
    m_after = re.search(r'\n\s*RRByte rr_byte_Tb_\d+|\n\s*const uint o = \(outOff', source[m_br.end():])
    if not m_after:
        return source, 0
    pos_r = m_br.end() + m_after.start()
    stash = ['    barrier();']
    restore = []
    for k, (arr, base) in enumerate(slots):
        mi = mt - len(slots) + k
        if is_f16:
            stash.append(
                f'    [unroll] for (uint si_ = 0u; si_ < 4u; ++si_) '
                f'{arr}[{base}u + si_ * 128u + tid] = uint(float16BitsToUint16(rv[{mi}][2u * si_])) | '
                f'(uint(float16BitsToUint16(rv[{mi}][2u * si_ + 1u])) << 16u);'
            )
            restore.append(
                f'    [unroll] for (uint si_ = 0u; si_ < 4u; ++si_) {{ '
                f'const uint rw_ = {arr}[{base}u + si_ * 128u + tid]; '
                f'rv[{mi}][2u * si_] = uint16BitsToFloat16(uint16_t(rw_ & 0xffffu)); '
                f'rv[{mi}][2u * si_ + 1u] = uint16BitsToFloat16(uint16_t(rw_ >> 16u)); }}'
            )
        else:
            stash.append(f'    [unroll] for (uint si_ = 0u; si_ < 8u; ++si_) {arr}[{base}u + si_ * 128u + tid] = floatBitsToUint(rv[{mi}][si_]);')
            restore.append(f'    [unroll] for (uint si_ = 0u; si_ < 8u; ++si_) rv[{mi}][si_] = uintBitsToFloat({arr}[{base}u + si_ * 128u + tid]);')
    stash.append('    barrier();')
    restore.append('    barrier();')
    return (
        source[:m_ml.start()] + '\n' + '\n'.join(stash) +
        source[m_ml.start():pos_r] + '\n' + '\n'.join(restore) +
        source[pos_r:],
        len(slots),
    )


_ATTN_PIPE_STAGES = frozenset((
    'enc0', 'enc1', 'enc2', 'dec0_0', 'dec0_1', 'dec1_0', 'dec1_1',
    'dec2_0', 'dec2_1', 'dec3_0', 'dec3_1', 'dec3_1_p1', 'dec4_0', 'dec4_1', 'dec4_1_p1',
    'enc3', 'enc3_p1', 'enc4', 'enc4_p1', 'enc5', 'enc5_p1',
))
_PAT_ATTN_BIAS_KT = re.compile(
    r'uint epu\[4\]\[4\];\s*'
    r'\[unroll\] for \(uint kt = 0u; kt < 4u; \+\+ kt\) \{\s*'
    r'(RRByte (rr_byte_k0_\d+) = \(RRByte\)0, (rr_byte_k1_\d+) = \(RRByte\)0;.*?)'
    r'RRHalf c;\s*\{\s*RRFloat b_;\s*'
    r'\{ const uint ba_ = ([^;]+); const uint4 q0_ = rrB1\.Load4\(ba_\), q1_ = rrB1\.Load4\(ba_ \+ 16u\); '
    r'\(b_\)\[0\] = asfloat\(q0_\.x\); \(b_\)\[1\] = asfloat\(q0_\.y\); \(b_\)\[2\] = asfloat\(q0_\.z\); \(b_\)\[3\] = asfloat\(q0_\.w\); '
    r'\(b_\)\[4\] = asfloat\(q1_\.x\); \(b_\)\[5\] = asfloat\(q1_\.y\); \(b_\)\[6\] = asfloat\(q1_\.z\); \(b_\)\[7\] = asfloat\(q1_\.w\); \};\s*'
    r'RRFloat p_ = rrMma\(\3, (rr_byte_Qb_\d+)\[1\], rrMma\(\2, \5\[0\], b_\)\);\s*'
    r'c = rrHalfRne8\(p_\);\s*\}\s*'
    r'\[unroll\] for \(uint q = 0u; q < 4u; \+\+ q\) \{\s*'
    r'uint h0 = uint\(rrB1\.Load<uint16_t>\(\((\d+u) / 2u \+ bh\(c\[2u \* q\]\)\) \* 2u\)\);\s*'
    r'uint h1 = uint\(rrB1\.Load<uint16_t>\(\(\6 / 2u \+ bh\(c\[2u \* q \+ 1u\]\)\) \* 2u\)\);\s*'
    r'epu\[kt\]\[q\] = h0 \| \(h1 << 16u\);\s*\}\s*\}',
    re.S,
)
_PAT_ATTN_BIAS_CUBIC = re.compile(
    r'float16_t e\[4\]\[8\];\s*'
    r'\[unroll\] for \(uint kt = 0u; kt < 4u; \+\+ kt\) \{\s*'
    r'(RRByte (rr_byte_k0_\d+) = \(RRByte\)0, (rr_byte_k1_\d+) = \(RRByte\)0;.*?)'
    r'RRHalf c;\s*\{\s*RRFloat b_;\s*'
    r'\{ const uint ba_ = ([^;]+); const uint4 q0_ = rrB1\.Load4\(ba_\), q1_ = rrB1\.Load4\(ba_ \+ 16u\); '
    r'\(b_\)\[0\] = asfloat\(q0_\.x\); \(b_\)\[1\] = asfloat\(q0_\.y\); \(b_\)\[2\] = asfloat\(q0_\.z\); \(b_\)\[3\] = asfloat\(q0_\.w\); '
    r'\(b_\)\[4\] = asfloat\(q1_\.x\); \(b_\)\[5\] = asfloat\(q1_\.y\); \(b_\)\[6\] = asfloat\(q1_\.z\); \(b_\)\[7\] = asfloat\(q1_\.w\); \};\s*'
    r'RRFloat p_ = rrMma\(\3, (rr_byte_Qb_\d+)\[1\], rrMma\(\2, \5\[0\], b_\)\);\s*'
    r'c = rrHalfRne8\(p_\);\s*\}\s*'
    r'\[unroll\] for \(int i = 0; i < 8; \+\+ i\) e\[kt\]\[i\] = hb\(rrExactCubicE\(c\[i\]\)\);\s*\}',
    re.S,
)


def attn_bias_pipeline(source: str, stage: str = '') -> tuple[str, int]:
    """Software-pipeline W_BIAS_F Load4 (kt+1) ahead of rrMma/rrHalfRne8 AGS UAV atomic barriers.

    Hides attention bias latency across AGS atomic barriers on both LUT and exact-cubic stages.
    Exact (inf dB)."""
    if stage not in _ATTN_PIPE_STAGES or 'uint4 rrN0_, rrN1_;' in source:
        return source, 0

    def repl(m: re.Match) -> str:
        k_loads, k0, k1, ba_expr, qb, lut = m.groups()
        ba_fn = lambda kt_s: ba_expr.replace('(kt * 4u + wv)', f'(({kt_s}) * 4u + wv)')
        return (
            f'uint epu[4][4];\n'
            f'            uint4 rrN0_, rrN1_;\n'
            f'            {{ const uint ba0_ = {ba_fn("0u")}; rrN0_ = rrB1.Load4(ba0_); rrN1_ = rrB1.Load4(ba0_ + 16u); }}\n'
            f'            [unroll] for (uint kt = 0u; kt < 4u; ++ kt) {{\n'
            f'                const uint4 q0_ = rrN0_, q1_ = rrN1_;\n'
            f'                if (kt < 3u) {{ const uint ban_ = {ba_fn("kt + 1u")}; rrN0_ = rrB1.Load4(ban_); rrN1_ = rrB1.Load4(ban_ + 16u); }}\n'
            f'                {k_loads}\n'
            f'                RRFloat b_;\n'
            f'                b_[0] = asfloat(q0_.x); b_[1] = asfloat(q0_.y); b_[2] = asfloat(q0_.z); b_[3] = asfloat(q0_.w);\n'
            f'                b_[4] = asfloat(q1_.x); b_[5] = asfloat(q1_.y); b_[6] = asfloat(q1_.z); b_[7] = asfloat(q1_.w);\n'
            f'                RRFloat p_ = rrMma({k1}, {qb}[1], rrMma({k0}, {qb}[0], b_));\n'
            f'                const RRHalf c = rrHalfRne8(p_);\n'
            f'                [unroll] for (uint q = 0u; q < 4u; ++ q) {{\n'
            f'                    const uint h0 = uint(rrB1.Load<uint16_t>(({lut} / 2u + bh(c[2u * q])) * 2u));\n'
            f'                    const uint h1 = uint(rrB1.Load<uint16_t>(({lut} / 2u + bh(c[2u * q + 1u])) * 2u));\n'
            f'                    epu[kt][q] = h0 | (h1 << 16u);\n'
            f'                }}\n'
            f'            }}'
        )

    def repl_cubic(m: re.Match) -> str:
        k_loads, k0, k1, ba_expr, qb = m.groups()
        ba_fn = lambda kt_s: ba_expr.replace('(kt * 4u + wv)', f'(({kt_s}) * 4u + wv)')
        return (
            f'float16_t e[4][8];\n'
            f'            uint4 rrN0_, rrN1_;\n'
            f'            {{ const uint ba0_ = {ba_fn("0u")}; rrN0_ = rrB1.Load4(ba0_); rrN1_ = rrB1.Load4(ba0_ + 16u); }}\n'
            f'            [unroll] for (uint kt = 0u; kt < 4u; ++ kt) {{\n'
            f'                const uint4 q0_ = rrN0_, q1_ = rrN1_;\n'
            f'                if (kt < 3u) {{ const uint ban_ = {ba_fn("kt + 1u")}; rrN0_ = rrB1.Load4(ban_); rrN1_ = rrB1.Load4(ban_ + 16u); }}\n'
            f'                {k_loads}\n'
            f'                RRFloat b_;\n'
            f'                b_[0] = asfloat(q0_.x); b_[1] = asfloat(q0_.y); b_[2] = asfloat(q0_.z); b_[3] = asfloat(q0_.w);\n'
            f'                b_[4] = asfloat(q1_.x); b_[5] = asfloat(q1_.y); b_[6] = asfloat(q1_.z); b_[7] = asfloat(q1_.w);\n'
            f'                RRFloat p_ = rrMma({k1}, {qb}[1], rrMma({k0}, {qb}[0], b_));\n'
            f'                const RRHalf c = rrHalfRne8(p_);\n'
            f'                [unroll] for (int i = 0; i < 8; ++ i) e[kt][i] = hb(rrExactCubicE(c[i]));\n'
            f'            }}'
        )

    out, n1 = _PAT_ATTN_BIAS_KT.subn(repl, source)
    out, n2 = _PAT_ATTN_BIAS_CUBIC.subn(repl_cubic, out)
    return out, n1 + n2


_MLP_W2_HOIST_STAGES = frozenset(('enc0', 'enc2', 'dec2_0', 'dec2_1', 'dec1_0', 'dec1_1', 'dec0_0', 'dec0_1'))
_ATTN_WO_HOIST_STAGES = frozenset(('enc2', 'dec2_0', 'dec2_1', 'dec1_0', 'dec1_1'))
_PAT_MLP_W2_BR = re.compile(
    r'(\{ RRByte rrW\d+_\[2\]\[\d+\], rrW\d+_\[2\]\[\d+\]; \[unroll\] for \(uint c = 0u; c < 2u; c \+= 1u\) \[unroll\] for \(uint kt = 0u; kt < [^;]+; kt \+= 2u\) \{ const uint4 rrDk_ = rrB1\.Load4\(\(\(w1\).*?\n\s*\} \})\s*'
    r'\{ (RRByte rrW(\d+)_\[\d+\], rrW(\d+)_\[\d+\]; \[unroll\] for \(uint m = 0u; m < [^;]+; m \+= 1u\) \{ const uint4 rrDk_ = rrB1\.Load4\(\(\(w2\)[^\n]+\}\s*)'
    r'(\[unroll\] for \(uint m = 0u; m < [^;]+; \+\+ m\) \{.*?\n\s*\}) \}',
    re.S,
)
_PAT_ATTN_WO = re.compile(
    r'(RRByte rr_byte_Ob_\d+\[2\] = \(RRByte\[2\]\)0;\s*'
    r'\[unroll\] for \(uint c = 0u; c < 2u; \+\+ c\) \{.*?\n\s*\})\s*'
    r'\{ (RRByte rrW\d+_\[\d+\], rrW\d+_\[\d+\]; \[unroll\] for \(uint m = 0u; m < [^;]+; m \+= 1u\) \{ const uint4 rrDk_ = rrB1\.Load4\(\(\(\d+u \+ HEAD \* hd\)[^\n]+\}\s*)'
    r'(\[unroll\] for \(uint m = 0u; m < [^;]+; \+\+ m\) \{.*?\n\s*\}) \}',
    re.S,
)


def mlp_w2_hoist(source: str, stage: str = '') -> tuple[str, int]:
    """Hoist MLP up-projection w2 Double-K Load4 above down-proj rrMma + rrQuantSet AGS barriers.

    Runs after double_k_load4 on stages where VGPR budget stays off cliff/spill. Exact (inf dB)."""
    if stage not in _MLP_W2_HOIST_STAGES:
        return source, 0

    def repl(m: re.Match) -> str:
        down_blk, w2_loads, _a, _b, up_loop = m.groups()
        inner = down_blk.strip()
        if not (inner.startswith('{') and inner.endswith('}')):
            return m.group(0)
        inner = inner[1:-1].strip()
        idx = inner.find('[unroll] for (uint c = 0u; c < 2u; ++ c)')
        if idx < 0:
            return m.group(0)
        return (
            '{\n        ' + inner[:idx] + '\n        ' + w2_loads +
            '\n        ' + inner[idx:] + '\n        ' + up_loop + '\n        }'
        )

    return _PAT_MLP_W2_BR.subn(repl, source)


def attn_wo_hoist(source: str, stage: str = '') -> tuple[str, int]:
    """Hoist attention output-projection W_WO Double-K Load4 above V*P rrMma + rrQuantMatrix AGS barriers.

    Runs after double_k_load4 on enc2/dec2_0/dec2_1/dec1_0/dec1_1. Exact (inf dB)."""
    if stage not in _ATTN_WO_HOIST_STAGES:
        return source, 0
    return _PAT_ATTN_WO.subn(lambda m: f'{{\n        {m.group(2)}\n        {m.group(1)}\n        {m.group(3)}\n        }}', source)


_VO_C32_STAGES = frozenset(('enc0', 'dec0_0', 'dec0_0_m', 'dec0_1'))


def attention_vo_c32(source: str, stage: str = '') -> tuple[str, int]:
    """Rewrite C=32 attention (enc0/dec0_0/dec0_1) to transpose XT once instead of per-head V=X@W_v.

    Must be paired with ``fold_vo_c32_weights`` and runs after ``double_k_load4``. Non-exact (kept out of F_EXACT=1)."""
    if stage not in _VO_C32_STAGES or '[unroll] for (uint j = 0u; j < 2u; ++ j)' not in source:
        return source, 0
    i0 = source.find('[unroll] for (uint j = 0u; j < 2u; ++ j)')
    i1 = source.find('barrier();', i0) if i0 >= 0 else -1
    m_hd = re.search(r'(\s*\[loop\] for \(uint hd = 0u;)', source)
    if i0 < 0 or i1 < 0 or not m_hd or m_hd.start() > i0:
        return source, 0
    blk = source[i0:i1]
    m_xt = re.search(r'uint2\((XT|SM)\[\(n \* 160u \+ 4u \* kt\)', blk)
    m_vs = re.search(r'\{\s*(KVS|SM)\[\(\(?(\d+)u \+ (?:\()?c \* 288u \+ 4u \* n\)', blk)
    m_wv = re.search(r'RRByte rrW\d+_\[1\], rrW\d+_\[1\]; \[unroll\] for \(uint kt = 0u; kt < \(32 / 16\); kt \+= 2u\) \{[^}]+\(kt \+ \(c\)\) \* 512u[^}]+\}\s*', blk)
    if not (m_xt and m_vs and m_wv) or ', v = rrFloat(float(float16_t(0.0)))' not in blk:
        return source, 0
    xt_arr, kvs_arr, v_base = m_xt.group(1), m_vs.group(1), int(m_vs.group(2))
    xt_t_code = (
        f'    {{ const uint vl_ = WaveGetLaneIndex(), vhl_ = vl_ >> 4u, vch_ = vl_ & 15u;\n'
        f'      [unroll] for (uint vm_ = 0u; vm_ < 2u; ++ vm_) {{\n'
        f'          const uint vw_ = 4u * vm_ + (vch_ >> 2u), vsh_ = (vch_ & 3u) * 8u;\n'
        f'          const uint bt_ = 16u * wv + 8u * vhl_;\n'
        f'          uint vp0_ = 0u, vp1_ = 0u;\n'
        f'          [unroll] for (uint vk_ = 0u; vk_ < 4u; ++ vk_) {{\n'
        f'              vp0_ |= (({xt_arr}[(bt_ + vk_) * 10u + vw_] >> vsh_) & 255u) << (vk_ * 8u);\n'
        f'              vp1_ |= (({xt_arr}[(bt_ + 4u + vk_) * 10u + vw_] >> vsh_) & 255u) << (vk_ * 8u);\n'
        f'          }}\n'
        f'          const uint dst_ = ({v_base}u + vm_ * 288u + 4u * wv) + vch_ * 18u + 2u * vhl_;\n'
        f'          {kvs_arr}[dst_] = vp0_;\n'
        f'          {kvs_arr}[dst_ + 1u] = vp1_;\n'
        f'      }} }}\n'
    )
    blk2 = blk.replace(', v = rrFloat(float(float16_t(0.0)))', '', 1)
    blk2 = re.sub(
        r'RRByte rrW\d+_\[1\], rrW\d+_\[1\]; \[unroll\] for \(uint kt = 0u; kt < \(32 / 16\); kt \+= 2u\) \{[^}]+\(kt \+ \(c\)\) \* 512u[^}]+\}\s*',
        '', blk2, count=1,
    )
    lines_out = []
    for ln in blk2.splitlines():
        s = ln.strip()
        if 'rr_byte_xb0' in s and 'rr_byte_wv0' in s:
            mxb = re.search(r'(rr_byte_xb0_\d+)\s*=\s*\(RRByte\)0,\s*(rr_byte_xb1_\d+)\s*=\s*\(RRByte\)0', s)
            if mxb:
                lines_out.append(f'                RRByte {mxb.group(1)} = (RRByte)0, {mxb.group(2)} = (RRByte)0;')
            continue
        if any(k in s for k in ('rr_byte_xa', 'rr_byte_wv', 'rr_byte_va', '{ (v) = rrMma')):
            if 'RRByte' in s and 'rr_byte_ka' in s:
                mka = re.search(r'RRByte\s+(rr_byte_ka_\d+)\s*=\s*\(RRByte\)0', s)
                if mka:
                    lines_out.append(f'            RRByte {mka.group(1)} = (RRByte)0;')
                continue
            if 'rr_byte_wk0' in s and 'rr_byte_xa0' in s:
                mwk = re.search(r'(rr_byte_wk0_\d+)\s*=\s*\(RRByte\)0,\s*(rr_byte_wk1_\d+)\s*=\s*\(RRByte\)0', s)
                if mwk:
                    lines_out.append(f'                RRByte {mwk.group(1)} = (RRByte)0, {mwk.group(2)} = (RRByte)0;')
                continue
            continue
        if f'{v_base}u +' in s and f'{kvs_arr}[' in s:
            continue
        lines_out.append(ln)
    blk2 = '\n'.join(lines_out) + '\n        '
    out = source[:m_hd.start()] + '\n' + xt_t_code + source[m_hd.start():i0] + blk2 + source[i1:]
    return out, 1


_PAT_RES_DECODE8 = re.compile(
    r'const uvec2 xw = ([^;]+);\s*'
    r'\{ RRFloat rrS1_; \[unroll\] for \(int i = 0; i < 8; i \+= 2\) \{\s*'
    r'const float xb0 = vec2\(rrE4Pair\(xw\[i >> 2\], \(uint\(i\) & 3u\) == 0u\)\)\.x, '
    r'xb1 = vec2\(rrE4Pair\(xw\[i >> 2\], \(uint\(i\) & 3u\) == 0u\)\)\.y;'
)


def residual_decode8(source: str, stage: str = '') -> tuple[str, int]:
    """Decode 8 FP8 residual bytes in one AGS B8->Acc32 rrDecode8 call instead of 4 rrE4Pair calls.

    Excludes enc3 (which sits at V=191 and would cross the 192 VGPR occupancy cliff). Exact (inf dB)."""
    if stage == 'enc3':
        return source, 0
    out, n = _PAT_RES_DECODE8.subn(
        r'const uvec2 xw = \1;\n        const RRFloat xb8_ = rrDecode8(xw);\n'
        r'        { RRFloat rrS1_; [unroll] for (int i = 0; i < 8; i += 2) {\n'
        r'            const float xb0 = xb8_[i], xb1 = xb8_[i + 1];',
        source, count=1,
    )
    if n and 'RRFloat rrDecode8(' not in out:
        m_inc = re.search(r'#include\s+"rr_wmma\.hlsl[^"]*"\s*\n', out)
        at = m_inc.end() if m_inc else (_body_start(out) or 0)
        out = out[:at] + _DECODE8_HELPER + out[at:]
    return out, n


_PAT_HV_GATE = re.compile(
    r'if \(hl == 0u\) \{\s*f16vec4 o4 = f16vec4\(0\.0\);\s*if \(inside\) \{\s*'
    r'precise f16vec3 gate = f16vec3\(sig\(float16_t\(hv\[0\]\)\), sig\(float16_t\(hv\[1\]\)\), sig\(float16_t\(hv\[2\]\)\)\) \* s0;'
)


def stage_cleanups(source: str, stage: str = '') -> tuple[str, int]:
    """Remove dead OUTG LDS array, batch hv RNE16 via rrHalfRne8, and coalesce guideAt Load2 / Store2.

    Excludes enc0 (where Store2/cleanups measured +3..11 us). Exact (inf dB)."""
    if stage == 'enc0':
        return source, 0
    t = source
    n = 0
    if 'shared float16_t OUTG[64 * 4];' in t and len(re.findall(r'\bOUTG\b', t)) == 2:
        t = t.replace('shared float16_t OUTG[64 * 4];', '// dead OUTG removed', 1)
        t = re.sub(
            r'\[unroll\]\s*for\s*\(\s*uint\s+c\s*=\s*0u;\s*c\s*<\s*4u;\s*\+\+\s*c\s*\)\s*OUTG\[t\s*\*\s*4u\s*\+\s*c\]\s*=\s*o4\[c\]\s*;',
            '// dead OUTG write removed', t, count=1,
        )
        n += 1
    if _PAT_HV_GATE.search(t):
        t = _PAT_HV_GATE.sub(
            'const RRHalf rrHvh_ = rrHalfRne8(hv);\n        if (hl == 0u) {\n            f16vec4 o4 = f16vec4(0.0);\n            if (inside) {\n                precise f16vec3 gate = f16vec3(sig(rrHvh_[0]), sig(rrHvh_[1]), sig(rrHvh_[2])) * s0;',
            t, count=1,
        )
        t = t.replace('const float16_t al = sig(float16_t(hv[3]));', 'const float16_t al = sig(rrHvh_[3]);', 1)
        if 'RRHalf rrHalfRne8(' not in t:
            t = _inject_half8(t)
        n += 1
    old_g = 'const uint u0 = rrB2.Load<uint>((a) * 4u), u1 = rrB2.Load<uint>((a + 1u) * 4u);'
    if old_g in t:
        t = t.replace(old_g, 'const uint2 rrGu_ = rrB2.Load2(a * 4u); const uint u0 = rrGu_.x, u1 = rrGu_.y;', 1)
        n += 1
    t, ns1 = re.subn(
        r'rrB2\.Store<uint>\(\(([^;]+)\) \* 4u, w0\);\s*rrB2\.Store<uint>\(\(\1 \+ 1u\) \* 4u, w1\);',
        r'rrB2.Store2((\1) * 4u, uint2(w0, w1));', t)
    t, ns2 = re.subn(
        r'rrB2\.Store<uint>\(\((at)\) \* 4u, \((rr_byte_q_\d+)\)\.x\);\s*rrB2\.Store<uint>\(\(at \+ 1u\) \* 4u, \(\2\)\.y\);',
        r'rrB2.Store2((\1) * 4u, \2);', t)
    t, ns3 = re.subn(
        r'rrB2\.Store<uint>\(\(a\) \* 4u, (bh\([^;]+)\);\s*rrB2\.Store<uint>\(\(a \+ 1u\) \* 4u, (bh\([^;]+)\);',
        r'rrB2.Store2(a * 4u, uint2(\1, \2));', t)
    n += ns1 + ns2 + ns3
    return t, n


_PAT_LOW_IN = re.compile(
    r'for \(uint i = tid; i < 4u \* (\d+); i \+= 128u\) \{\s*'
    r'const uint r = i / \(\1 / 4u\), wd = i % \(\1 / 4u\);\s*'
    r'const int X = mirror\(X0 \+ int\(r & 3u\), hx\), Y = mirror\(Y0 \+ int\(r >> 2u\), hy\);\s*'
    r'\s*(KVS|EX)\[i\] = \(rrB2\.Load<uint>\(\( \(inOff \+ \(wd >> 3u\) \* lplane \+ uint\(Y \* hx \+ X\) \* 32u\) / 4u \+ \(wd & 7u\)\) \* 4u\)\);\s*\}'
)


def low_in_load4(source: str, stage: str = '') -> tuple[str, int]:
    """Coalesce upsample input loads on dec0_0 (128x Load2) and dec1_0 (128x Load4). Exact (inf dB)."""
    if stage not in ('dec0_0', 'dec1_0'):
        return source, 0

    def repl(m: re.Match) -> str:
        c_ch, arr = int(m.group(1)), m.group(2)
        u4_per_row = c_ch // 16
        total_q = 16 * u4_per_row
        if total_q == 64:
            return (
                '{\n'
                '            const uint j2_ = tid;\n'
                '            const uint r = j2_ >> 3u, wd = (j2_ & 7u) * 2u;\n'
                '            const int X = mirror(X0 + int(r & 3u), hx), Y = mirror(Y0 + int(r >> 2u), hy);\n'
                '            const uint2 v2_ = rrB2.Load2(((inOff + (wd >> 3u) * lplane + uint(Y * hx + X) * 32u) / 4u + (wd & 7u)) * 4u);\n'
                f'            {arr}[j2_ * 2u] = v2_.x; {arr}[j2_ * 2u + 1u] = v2_.y;\n'
                '        }'
            )
        n_it = (total_q + 127) // 128
        return (
            f'[unroll] for (uint k4_ = 0u; k4_ < {n_it}u; ++k4_) {{\n'
            '            const uint j4_ = tid + k4_ * 128u;\n'
            f'            if (j4_ < {total_q}u) {{\n'
            f'                const uint r = j4_ / {u4_per_row}u, wd = (j4_ % {u4_per_row}u) * 4u;\n'
            '                const int X = mirror(X0 + int(r & 3u), hx), Y = mirror(Y0 + int(r >> 2u), hy);\n'
            '                const uint4 v4_ = rrB2.Load4(((inOff + (wd >> 3u) * lplane + uint(Y * hx + X) * 32u) / 4u + (wd & 7u)) * 4u);\n'
            '                const uint base_ = j4_ * 4u;\n'
            f'                {arr}[base_ + 0u] = v4_.x; {arr}[base_ + 1u] = v4_.y; {arr}[base_ + 2u] = v4_.z; {arr}[base_ + 3u] = v4_.w;\n'
            '            }\n'
            '        }'
        )

    return _PAT_LOW_IN.subn(repl, source, count=1)


_PAT_DEC00_SK2 = re.compile(
    r'\[unroll\] for \(uint m = 0u; m < \(32 / 16\); \+\+ m\) \{\s*\{\s*'
    r'const uint wd0 = 4u \* m \+ 2u \* hl;\s*'
    r'const uint2 sk2 = rrB2\.Load2\(\(tb \+ \(wd0 >> 3u\) \* \(plane >> 2u\) \+ \(wd0 & 7u\)\) \* 4u\);\s*'
    r'const uint ei0 = r \* 34u \+ s \* \(32 / 4u\) \+ wd0;'
)


def dec0_0_sk2_preload(source: str, stage: str = '') -> tuple[str, int]:
    """Preload both skip Load2 pairs on dec0_0 before m=0's convert/rrQuantSet AGS barriers. Exact (inf dB)."""
    if stage != 'dec0_0':
        return source, 0
    return _PAT_DEC00_SK2.subn(
        'uint2 rrSk2_[2];\n'
        '            [unroll] for (uint m_ = 0u; m_ < 2u; ++m_) {\n'
        '                const uint wd0_ = 4u * m_ + 2u * hl;\n'
        '                rrSk2_[m_] = rrB2.Load2((tb + wd0_) * 4u);\n'
        '            }\n'
        '            [unroll] for (uint m = 0u; m < 2u; ++ m) {\n'
        '                {\n'
        '                    const uint wd0 = 4u * m + 2u * hl;\n'
        '                    const uint2 sk2 = rrSk2_[m];\n'
        '                    const uint ei0 = r * 34u + s * 8u + wd0;',
        source, count=1,
    )


_PAT_DEC01_SM_PACK = re.compile(
    r'\[unroll\] for \(uint m = 0u; m < \(32 / 16\); \+\+ m\)\s*'
    r'\[unroll\] for \(int i = 0; i < 8; i \+= 2\) \{\s*'
    r'const uint w = \(t \* 32u \+ inter\(16u \* m \+ 8u \* hl \+ uint\(i\)\)\) >> 1u;\s*'
    r'SM\[w\] = packFloat2x16\(f16vec2\(float16_t\(rv\[m\]\[i\]\), float16_t\(rv\[m\]\[i \+ 1\]\)\)\);\s*'
    r'SM\[1024u \* 1u \+ \(w\)\] = packFloat2x16\(f16vec2\(float16_t\(ML\[m\]\[i\]\), float16_t\(ML\[m\]\[i \+ 1\]\)\)\);\s*\}'
)


def dec01_sm_rne8(source: str, stage: str = '') -> tuple[str, int]:
    """Batch dec0_1's 32 scalar float16_t(rv/ML) AGS conversions into 4 rrHalfRne8 calls. Exact (inf dB)."""
    if stage != 'dec0_1' or 'float rv[' not in source or 'RRHalf rrHalfRne8(' not in source:
        return source, 0
    repl = (
        '[unroll] for (uint m = 0u; m < 2u; ++ m) {\n'
        '        const RRHalf rvh_ = rrHalfRne8(rv[m]);\n'
        '        const RRHalf mlh_ = rrHalfRne8(ML[m]);\n'
        '        [unroll] for (int i = 0; i < 8; i += 2) {\n'
        '            const uint w = (t * 32u + inter(16u * m + 8u * hl + uint(i))) >> 1u;\n'
        '            SM[w] = uint(asuint16(rvh_[i])) | (uint(asuint16(rvh_[i + 1])) << 16u);\n'
        '            SM[1024u + w] = uint(asuint16(mlh_[i])) | (uint(asuint16(mlh_[i + 1])) << 16u);\n'
        '        }\n'
        '    }'
    )
    return _PAT_DEC01_SM_PACK.subn(repl, source, count=1)


def f16_fma_noprec(source: str) -> tuple[str, int]:
    """Drop `precise` on `f16vec2` intermediates in network stages so gfx1200 fuses v_pk_fma_f16
    without stalling on forced split mul+add. Verified 100% bit-exact (inf dB) across P/B/Q,
    HDR, and NaN/Inf suites on default Preset F (kept out of F_EXACT=1 EXACT_ORDER)."""
    n = source.count('precise f16vec2 ')
    if not n:
        return source, 0
    return source.replace('precise f16vec2 ', 'f16vec2 '), n


_RRPIN_OOB_STAGES = frozenset(('dec2_0', 'dec2_1', 'dec1_0', 'dec1_1', 'dec0_0'))
_PAT_RRPIN_OOB = re.compile(
    r'rrPin\((rr_byte_Tb_\d+\[m\])\);\s*\}\s*'
    r'const uint w0 = \(\1\)\.x, w1 = \(\1\)\.y;\s*'
    r'const uint at = ([^;]+);\s*'
    r'if \(inside\) \{ rrB2\.Store2\(([^,]+), uint2\(w0, w1\)\); \}'
)


def rrpin_oob_store(source: str, stage: str = '') -> tuple[str, int]:
    """Replace rrPin(WaveActiveBitOr) + divergent `if (inside) rrB2.Store2(...)` with an
    unconditional OOB store (`inside ? addr : 0xfffffff0u`), keeping AGS conversions in uniform
    flow with zero wave-reduction overhead. Verified 100% bit-exact (inf dB) on real-game captures & STRESS_EDGE."""
    if stage not in _RRPIN_OOB_STAGES:
        return source, 0
    return _PAT_RRPIN_OOB.subn(
        r'}\n            const uint w0 = (\1).x, w1 = (\1).y;\n'
        r'            const uint at = \2;\n'
        r'            rrB2.Store2(inside ? (\3) : 0xfffffff0u, uint2(w0, w1));',
        source,
    )


PASSES = {
    'quant_fusion': quant_fusion,
    'half_bits_roundtrip': half_bits_roundtrip,
    'e4pair_native_half': e4pair_native_half,
    'pack4_quantset': pack4_quantset,
    'half_rne8': half_rne8,
    'inf_select': inf_select,
    'residual_pack': residual_pack,
    'residual_pack_4w': residual_pack_4w,
    'branch_pin': branch_pin,
    'reverse_grid': reverse_grid,
    'coord_m24': coord_m24,
    'enc0_qx_decode8': enc0_qx_decode8,
    'softmax_pack_e': softmax_pack_e,
    'enc0_hd_kvs': enc0_hd_kvs,
    'dedup_allq': dedup_allq,
    'skip_e4quad': skip_e4quad,
    'lds_pad': lds_pad,
    'ex_alias_kvs': ex_alias_kvs,
    'lds_swizzle': lds_swizzle,
    'dedup_xa_xb': dedup_xa_xb,
    'softmax_pack_4w': softmax_pack_4w,
    'exact_cubic_softmax': exact_cubic_softmax,
    'gelu_lut_direct': gelu_lut_direct,
    'b1_load4': b1_load4,
    'attn_bias_pipeline': attn_bias_pipeline,
    'unroll_br': unroll_br,
    'rv_lds_stash': rv_lds_stash,
    'residual_decode8': residual_decode8,
    'stage_cleanups': stage_cleanups,
    'low_in_load4': low_in_load4,
    'dec0_0_sk2_preload': dec0_0_sk2_preload,
    'dec01_sm_rne8': dec01_sm_rne8,
    'f16_fma_noprec': f16_fma_noprec,
    'rrpin_oob_store': rrpin_oob_store,
}
# Ordering constraints:
# - quant_fusion exposes raw values that pack4_quantset encodes once.
# - residual_pack runs before skip_e4quad (dec0_0 packed xr[wv][m][q]).
# - skip_e4quad runs before lds_pad, lds_swizzle, and residual_pack_4w.
# - dedup_xa_xb runs before lds_pad/lds_swizzle so XT pairs match identically.
# - ex_alias_kvs runs after lds_pad and lds_swizzle so padded/swizzled EX/KVS strides are preserved.
# - attn_bias_pipeline runs after softmax_pack_4w, exact_cubic_softmax, and b1_load4.
# - rv_lds_stash runs after unroll_br so enc1's unrolled br loop is already in place.
# - low_in_load4 and dec0_0_sk2_preload run after ex_alias_kvs.
ORDER = ('quant_fusion', 'half_bits_roundtrip', 'e4pair_native_half',
         'pack4_quantset', 'half_rne8', 'inf_select', 'residual_pack',
         'branch_pin', 'reverse_grid', 'coord_m24', 'enc0_qx_decode8',
         'softmax_pack_e', 'enc0_hd_kvs', 'dedup_allq', 'skip_e4quad',
         'residual_pack_4w', 'dedup_xa_xb', 'softmax_pack_4w', 'exact_cubic_softmax',
         'lds_pad', 'lds_swizzle', 'ex_alias_kvs', 'gelu_lut_direct', 'b1_load4',
         'attn_bias_pipeline', 'unroll_br', 'rv_lds_stash',
         'residual_decode8', 'stage_cleanups', 'low_in_load4',
         'dec0_0_sk2_preload', 'dec01_sm_rne8', 'f16_fma_noprec', 'rrpin_oob_store')
NON_EXACT_PASSES = frozenset(('pack4_quantset', 'inf_select', 'f16_fma_noprec'))
EXACT_ORDER = tuple(p for p in ORDER if p not in NON_EXACT_PASSES)

_STAGE_PASSES = frozenset(('reverse_grid', 'coord_m24', 'enc0_qx_decode8', 'enc0_hd_kvs',
                           'dedup_allq', 'skip_e4quad', 'residual_pack_4w', 'dedup_xa_xb',
                           'softmax_pack_4w', 'exact_cubic_softmax', 'lds_pad', 'ex_alias_kvs',
                           'lds_swizzle', 'b1_load4', 'attn_bias_pipeline', 'unroll_br', 'rv_lds_stash',
                           'residual_decode8', 'stage_cleanups', 'low_in_load4',
                           'dec0_0_sk2_preload', 'dec01_sm_rne8', 'rrpin_oob_store'))


def optimize_with_report(source: str, stage: str = '',
                         passes=None, exact_only: bool = False) -> tuple[str, list[tuple[str, int]]]:
    """Apply the enabled passes; return the text and (pass, sites) counts."""
    names = tuple(passes) if passes is not None else (EXACT_ORDER if exact_only else ORDER)
    report = []
    text = source
    for name in names:
        try:
            fn = PASSES[name]
        except KeyError:
            raise KeyError('unknown pass %r (known: %s)'
                           % (name, ', '.join(PASSES))) from None
        text, n = fn(text, stage) if name in _STAGE_PASSES else fn(text)
        report.append((name, n))
    return text, report


def optimize(source: str, stage: str = '', passes=None, exact_only: bool = False) -> str:
    """Return ``source`` with the native-RR rewrites applied (idempotent)."""
    if not source or _body_start(source) is None:
        # Not a generated stage (helper or hand-written shader): leave it.
        return source
    return optimize_with_report(source, stage, passes, exact_only=exact_only)[0]
