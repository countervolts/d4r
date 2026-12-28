#!/usr/bin/env python3
"""Renumber the vector registers of a compiled gfx11 kernel so its matrix products read from different register banks, and
regenerate its delay hints.

Banks: a gfx11 v_wmma_f32_16x16x16_f16 takes 32 clocks only when its operands start in the right VGPR banks (register
number modulo 4): A and B in neighbouring banks and C in the next one, or just A and B in different banks when C is an
inline constant. With all three in one bank, which is what LLVM's allocator gives (every tuple starts at a multiple of 8),
a product takes 34 clocks, or 35 in a dependent chain (RX 7700 XT, any number of waves per SIMD).

Hints: a vector operation that reads one of the last four vector results stalls the SIMD for every wave on it unless an
s_delay_alu holds back its own wave. The compiler does not see the dependencies inside inline assembly.

The tool changes register numbers and hints, drops the packs that put a register's two halves back where they already are
(tidy) and changes nothing else: same instructions, same order, same scalar registers. It
rebuilds the values that live in each register (definitions, uses, control flow), groups those an instruction needs side by
side, gives every group a new place, and then proves the result in a separate pass over the finished text: every operand of
every instruction must read the same value as before. A kernel it cannot handle is an error, never a guess.

    wmma_banks.py IN.s OUT.s [--limit N]      N: vector registers a kernel may use (default: what it uses now, rounded up
                                              to the allocation granule, so the number of waves per SIMD stays the same)
"""
import argparse
import random
import re
import sys

GRANULE = 24  # gfx1100/gfx1101 wave32 VGPR allocation granule
REG = re.compile(r'(?<![\w.$@])v(?:\[(\d+):(\d+)\]|(\d+)(\.[lh])?)(?![\w.\[])')
LABEL = re.compile(r'^([.\w$]+):')


class Error(Exception):
    pass


# ------------------------------------------------------------------------------------------------ instructions
class Ref:
    """One vector-register operand: its text span, first register, count, halves (1 low, 2 high, 3 both)."""
    __slots__ = ('a', 'b', 'reg', 'n', 'half', 'tuple', 'defn', 'rmw')

    def __init__(self, m, defn, rmw):
        self.a, self.b = m.span()
        self.tuple = m[1] is not None
        self.reg = int(m[1] if self.tuple else m[3])
        self.n = int(m[2]) - self.reg + 1 if self.tuple else 1
        self.half = {None: 3, '.l': 1, '.h': 2}[m[4]] if not self.tuple else 3
        self.defn, self.rmw = defn, rmw

    def units(self):
        for r in range(self.reg, self.reg + self.n):
            if self.half & 1: yield 2 * r
            if self.half & 2: yield 2 * r + 1


VALU = re.compile(r'v_(cvt|pk|pack|fma|mul|add|sub|and|or|xor|xnor|not|lshl|lshr|ashr|mov|max|min|mad|cndmask|bfe|bfi|bfm|bfrev|align|'
                  r'perm_|rsq|rcp|exp|log|sqrt|mbcnt|med3|floor|ceil|trunc|rndne|fract|ldexp|frexp|div|dot[24]_|wmma|minmax|maxmin|xad|cls|clz|ctz)')
PARTIAL = re.compile(r'v_(fmac|pk_fmac|dot\w*acc|dot\w*c_|permlane|writelane|fma_mixlo|fma_mixhi|mad_mixlo|mad_mixhi)|\w+_d16')
SOURCES = re.compile(r'v_cmp|v_readfirstlane|v_readlane|(global|buffer|flat|scratch|ds)_store')
LOADS = re.compile(r'(global|buffer|flat|scratch|ds)_load|ds_(bpermute|permute|swizzle)')
MULTI = re.compile(r'v_(mad_[iu]64|lshlrev_b64|lshrrev_b64|ashrrev_i64|wmma|mul_f64|add_f64|fma_f64)')
UNKNOWN = re.compile(r'v_(movrel|swap|interp)|image_|exp$|\w+_atomic|lds_')
# lane moves inside a wave: every row and bank enabled, no 8-lane tables, no fetch of inactive lanes
DPP = re.compile(r'(quad_perm:\[[0-3],[0-3],[0-3],[0-3]\]|row_(shr|shl|ror|xmask|share):\d+) row_mask:0xf bank_mask:0xf( bound_ctrl:1)?\s*$')


class Inst:
    __slots__ = ('line', 'text', 'name', 'refs', 'succ', 'pred', 'label_target', 'load', 'dpp')

    def __init__(self, line, text):
        self.line, self.text = line, text
        self.name = text.split()[0]
        self.succ, self.pred, self.label_target = [], [], None
        self.refs = []
        self.load = bool(LOADS.match(self.name))
        self.dpp = False
        for part in re.finditer(r'(?:^|::)\s*(\w+)([^:]|:(?!:))*', text):
            self._part(part[1], part.start(1), part.end())

    def _part(self, name, start, end):
        body = self.text[start:end]
        ms = [m for m in REG.finditer(self.text, start + len(name), end)]
        if not ms:
            return
        self.dpp = '_dpp' in name or 'dpp' in body
        if UNKNOWN.match(name) or 'sdwa' in body or (self.dpp and not DPP.search(body)):
            raise Error('unsupported instruction: ' + self.text)
        if name.startswith('v_dual_'):
            name = 'v_' + name[7:]
        first = self.text.find(',', start + len(name))
        first = end if first < 0 or first > end else first
        for k, m in enumerate(ms):
            defn = rmw = False
            if k == 0 and m.end() <= first and not SOURCES.match(name):
                if not (VALU.match(name) or PARTIAL.match(name) or LOADS.match(name)):
                    raise Error('unknown instruction: ' + self.text)
                # a lane whose source lane is switched off keeps its old value (Kernel clears this where every lane is on)
                defn, rmw = True, bool(PARTIAL.match(name)) or (self.dpp and 'bound_ctrl:1' not in body)
            self.refs.append(Ref(m, defn, rmw))


class Kernel:
    def __init__(self, name, lines, begin, end):
        self.name, self.begin, self.end = name, begin, end
        self.insts, labels = [], {}
        pending = []
        for i in range(begin, end):
            s = lines[i].split(';')[0].split('//')[0].rstrip()
            m = LABEL.match(s)
            if m:
                pending.append(m[1])
                continue
            t = s.strip()
            if not t or t[0] == '.':
                continue
            for l in pending: labels[l] = len(self.insts)
            pending = []
            self.insts.append(Inst(i, s))
        n = len(self.insts)
        for i, x in enumerate(self.insts):
            if x.name in ('s_setpc_b64', 's_swappc_b64', 's_call_b64'):
                raise Error('indirect control flow')
            if x.name == 's_endpgm':
                continue
            if x.name.startswith('s_cbranch') or x.name == 's_branch':
                x.succ.append(labels[x.text.split()[1]])
                if x.name == 's_branch':
                    continue
            if i + 1 < n:
                x.succ.append(i + 1)
        self._masked_lanes()
        for i, x in enumerate(self.insts):
            if x.dpp and self.full[i] and '_dpp' in x.name and not PARTIAL.match(x.name): x.refs[0].rmw = False
            for s in x.succ:
                if i not in self.insts[s].pred: self.insts[s].pred.append(i)

    # Lanes switched off by a narrower EXEC keep their registers and continue where EXEC widens again. That is a control
    # flow edge of its own (the compiler drops the branch around short regions).
    def _masked_lanes(self):
        ins, n = self.insts, len(self.insts)
        full = [None] * n  # EXEC known to be all lanes before the instruction, with the scalar registers that hold it
        work = [(0, True, frozenset())]
        while work:
            i, st, saved = work.pop()
            old = full[i]
            new = (st, saved) if old is None else (st and old[0], saved & old[1])
            if new == old:
                continue
            full[i] = new
            st, saved = new
            x = ins[i]
            ops = [o.strip() for o in x.text.split(None, 1)[1].split(',')] if len(x.text.split(None, 1)) > 1 else []
            if x.name.startswith('s_') and ops and not x.name.startswith(('s_cmp', 's_cbranch', 's_branch', 's_wait', 's_delay', 's_clause', 's_bitcmp')):
                d = ops[0]
                if '_saveexec_' in x.name:
                    saved = saved - {d} | ({d} if st else set())
                    st = False
                elif d in ('exec_lo', 'exec'):
                    st = (x.name.startswith('s_or_b32') and any(o in saved for o in ops[1:])) or (x.name.startswith('s_mov') and (ops[1] in saved or ops[1] == '-1'))
                else:
                    regs = {d}
                    m = re.match(r's\[(\d+):(\d+)\]', d)
                    if m: regs = {'s%d' % r for r in range(int(m[1]), int(m[2]) + 1)}
                    saved = saved - regs
                    if x.name == 's_mov_b32' and ops[1] == 'exec_lo' and st: saved = saved | {d}
            elif x.name.startswith('v_cmpx'):
                st = False
            elif x.name.startswith(('v_cmp', 'v_readfirstlane', 'v_readlane')):
                saved = saved - {ops[0]}
            for s in x.succ: work.append((s, st, saved))
        self.full = [f is not None and f[0] for f in full]

        def writes_exec(x):
            return x.name.startswith('v_cmpx') or '_saveexec_' in x.name or re.match(r's_\w+\s+exec', x.text.strip()) is not None

        for i, x in enumerate(ins):
            if not writes_exec(x): continue
            narrow = not (x.name.startswith('s_or_b32') or x.name.startswith('s_mov'))
            if not narrow: continue
            seen, stack, targets = set(), list(x.succ), set()
            while stack:
                j = stack.pop()
                if j in seen: continue
                seen.add(j)
                y = ins[j]
                if writes_exec(y) and not y.name.startswith('v_cmpx'):
                    targets.add(j)
                    after = [s for s in y.succ if self.full[s]]
                    if after and len(after) == len(y.succ): continue
                if self.full[j]: continue
                stack.extend(y.succ)
            for j in targets:
                for s in ins[j].succ:
                    if s not in x.succ: x.succ.append(s)


# ------------------------------------------------------------------------------------------------ values
class Values:
    """Live ranges and values per half register. Time slots: 2 i reads and 2 i + 1 writes of instruction i."""

    def __init__(self, k):
        ins, n = k.insts, len(k.insts)
        use, dfn = [0] * n, [0] * n
        for i, x in enumerate(ins):
            for r in x.refs:
                m = 0
                for u in r.units(): m |= 1 << u
                if r.defn:
                    dfn[i] |= m
                    if r.rmw: use[i] |= m
                else:
                    use[i] |= m
        live = [0] * (n + 1)  # before instruction i
        out = [0] * n
        work, queued = list(range(n)), [True] * n
        while work:
            i = work.pop()
            queued[i] = False
            o = 0
            for s in ins[i].succ: o |= live[s]
            out[i] = o
            new = use[i] | (o & ~dfn[i])
            if new != live[i]:
                live[i] = new
                for p in ins[i].pred:
                    if not queued[p]: queued[p] = True; work.append(p)
        self.live, self.out, self.use, self.dfn = live, out, use, dfn
        self.parent = []
        self.unit = []

        # values: one node per definition, per joining point and per undefined read; joined where a use can see both
        before, state = [None] * n, [None] * n
        entry = {}
        def node(u):
            self.parent.append(len(self.parent)); self.unit.append(u)
            return len(self.parent) - 1
        def bits(m):
            while m:
                b = m & -m
                yield b.bit_length() - 1
                m ^= b
        self.bits = bits
        joins = [i == 0 or len(ins[i].pred) != 1 or ins[i].pred[0] != i - 1 for i in range(n)]
        for i in range(n):
            if joins[i]: before[i] = {u: node(u) for u in bits(live[i])}
        self.entry = dict(before[0])
        self.refs = [None] * n
        for i in range(n):
            cur = before[i] if joins[i] else {u: state[i - 1][u] for u in bits(live[i])}
            before[i] = cur
            now = dict(cur)
            rs = []
            for r in ins[i].refs:
                if not r.defn: rs.append([cur[u] for u in r.units()])
                else:
                    vs = []
                    for u in r.units():
                        v = node(u)
                        if r.rmw: self.join(v, cur[u])
                        now[u] = v; vs.append(v)
                    rs.append(vs)
            self.refs[i] = rs
            state[i] = now
        for i in range(n):
            for s in ins[i].succ:
                if joins[s]:
                    for u, v in before[s].items(): self.join(v, state[i][u])
        self.before, self.after = before, state

        # occupancy of each value
        mask = {}
        for i in range(n):
            for u in bits(live[i]):
                v = self.find(before[i][u]); mask[v] = mask.get(v, 0) | 1 << 2 * i
            for u in bits(out[i] | dfn[i]):
                v = self.find(state[i][u]); mask[v] = mask.get(v, 0) | 2 << 2 * i
        # a load writes its registers some time before the wait that covers it, even where nothing reads them
        for i, x in enumerate(ins):
            if not x.load: continue
            for u in x.refs[0].units() if x.refs and x.refs[0].defn else ():
                v = self.find(state[i][u]); seen, stack = set(), list(x.succ)
                while stack:
                    j = stack.pop()
                    if j in seen: continue
                    seen.add(j)
                    if (use[j] | dfn[j]) >> u & 1 or (ins[j].name == 's_waitcnt' and self.covers(ins[j].text, x.name)): continue
                    mask[v] |= 3 << 2 * j
                    stack.extend(ins[j].succ)
        self.mask = mask

    @staticmethod
    def covers(text, load):
        if re.search(r's_waitcnt\s+0\b', text): return True
        return ('lgkmcnt(0)' in text) if load.startswith('ds_') else ('vmcnt(0)' in text and not load.startswith('flat'))

    def find(self, v):
        p = self.parent
        while p[v] != v:
            p[v] = p[p[v]]; v = p[v]
        return v

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b: self.parent[max(a, b)] = min(a, b)


# ------------------------------------------------------------------------------------------------ groups
def good(a, b, c):
    """The product reads its operands without a bank conflict (first registers modulo 4; c None: an inline constant)."""
    if c is None: return (b - a) % 4 != 0
    return ((b - a) % 4, (c - a) % 4) in ((1, 2), (3, 1))


class Groups:
    """Values that keep their distance: registers of one operand, tied accumulators."""

    def __init__(self, k, v):
        self.k, self.v = k, v
        self.parent = {}
        ins = k.insts
        for i, x in enumerate(ins):
            for r, vs in zip(x.refs, v.refs[i]):
                for w in vs[1:]: self.join(vs[0], w)
            if x.name.startswith('v_wmma'):
                d, c = x.refs[0], x.refs[3] if len(x.refs) > 3 else None
                if len(x.refs) < 3: raise Error('matrix product without two operands: ' + x.text)
                if c and c.reg == d.reg: self.join(v.refs[i][0][0], v.refs[i][3][0])
            elif MULTI.match(x.name) and x.refs and x.refs[0].defn:
                d = x.refs[0]
                for r, vs in list(zip(x.refs, v.refs[i]))[1:]:
                    if r.reg < d.reg + d.n and d.reg < r.reg + r.n: self.join(v.refs[i][0][0], vs[0])
        # occupancy per group: {original unit: slots}
        self.occ = {}
        for w, m in v.mask.items():
            g = self.occ.setdefault(self.find(w), {})
            u = v.unit[w]
            g[u] = g.get(u, 0) | m
        # a multi-register result must not overlap the sources of its own instruction
        for i, x in enumerate(ins):
            if MULTI.match(x.name) and x.refs and x.refs[0].defn:
                g = self.occ[self.find(v.refs[i][0][0])]
                for w in v.refs[i][0]: g[v.unit[w]] |= 1 << 2 * i
        self.fixed = {self.find(w) for w in v.entry.values()}
        # products: (weight, a, b, c group or None, first registers)
        loops = self.loops()
        self.products = []
        for i, x in enumerate(ins):
            if x.name.startswith('v_wmma'):
                vs = v.refs[i]
                a, b = (self.find(vs[1][0]), x.refs[1].reg), (self.find(vs[2][0]), x.refs[2].reg)
                c = (self.find(vs[3][0]), x.refs[3].reg) if len(x.refs) > 3 else None
                self.products.append((loops[i], a, b, c))
        # dual instructions: X and Y read different banks, one writes an even and the other an odd register
        self.duals = []
        for i, x in enumerate(ins):
            if '::' in x.text: self.duals.append((i, dual_operands(x)))

    def loops(self):
        ins = self.k.insts
        w = [1] * len(ins)
        for i, x in enumerate(ins):
            for s in x.succ:
                if s <= i and self.k.full[i]:
                    for j in range(s, i + 1): w[j] *= 4
        return w

    def find(self, w):
        w = self.v.find(w)
        p = self.parent
        while p.setdefault(w, w) != w:
            p[w] = p[p[w]]; w = p[w]
        return w

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b: self.parent[max(a, b)] = min(a, b)


def dual_operands(x):
    """Per half of a dual instruction: (index of its first operand in x.refs, operand position 0 dst, 1 src0, 2 src1, 3 src2)."""
    cut = x.text.index('::')
    out = []
    for lo, hi in ((0, cut), (cut + 2, len(x.text))):
        body = x.text[lo:hi]
        pos = {}
        start = lo + len(body) - len(body.lstrip()) + len(body.split()[0])
        for q, part in enumerate(body[start - lo:].split(',')):
            for k, r in enumerate(x.refs):
                if start <= r.a < start + len(part): pos[q] = k
            start += len(part) + 1
        out.append((body.split()[0], pos))
    return out


def dual_ok(names, x, reg):
    (nx, px), (ny, py) = names
    if 0 in px and 0 in py and (reg(px[0]) - reg(py[0])) % 2 == 0: return False
    for q, m in ((1, 4), (2, 4), (3, 2)):
        if q in px and q in py and (reg(px[q]) - reg(py[q])) % m == 0: return False
    for (n, p), (n2, p2) in ((names[0], names[1]), (names[1], names[0])):
        if 'fmac' in n and 0 in p:  # the destination is also src2
            o = p2.get(3, p2.get(0) if 'fmac' in n2 else None)
            if o is not None and (reg(p[0]) - reg(o)) % 2 == 0: return False
    return True


# ------------------------------------------------------------------------------------------------ placement
class Placement:
    def __init__(self, g, limit, seed=0):
        self.g, self.limit = g, limit
        self.rng = random.Random(seed)
        self.span = {w: (min(o) // 2, max(o) // 2) for w, o in g.occ.items()}
        self.rows = {}
        for w, o in g.occ.items():  # per register: (offset from the group's first register, low slots, high slots)
            lo = self.span[w][0]
            self.rows[w] = [(r - lo, o.get(2 * r, 0), o.get(2 * r + 1, 0)) for r in sorted({u // 2 for u in o})]
        self.start = {w: min((m & -m).bit_length() for m in o.values() if m) for w, o in g.occ.items()}
        self.size = {w: self.span[w][1] - self.span[w][0] + 1 for w in g.occ}
        self.half = {w: False for w in g.occ}  # 16-bit operands: registers below 128 have the short encoding
        for i, x in enumerate(g.k.insts):
            for r, vs in zip(x.refs, g.v.refs[i]):
                if r.half != 3: self.half[g.find(vs[0])] = True
        self.dual = {}
        for i, names in g.duals:
            for vs in g.v.refs[i]: self.dual.setdefault(g.find(vs[0]), []).append((i, names))
        self.role = {}
        for wt, a, b, c in g.products:
            for q, r in enumerate((a, b, c)):
                if r: self.role.setdefault(r[0], []).append((wt, q, r[1] - self.span[r[0]][0]))

    def run(self, pattern, priority):
        """Place every group; pattern: wanted first register modulo 4 of A, B and C. None when one does not fit."""
        lo = [0] * self.limit
        hi = [0] * self.limit
        base = {}
        fixed = sorted(self.g.fixed)
        order = fixed + sorted((w for w in self.g.occ if w not in self.g.fixed),
                               key=lambda w: (-priority.get(w, 0), -(self.size[w] >= 8), -(w in self.role), self.start[w], -self.size[w]))
        for w in order:
            want = {}
            for wt, q, off in self.role.get(w, ()):
                m = (pattern[q] - off) % 4
                want[m] = want.get(m, 0) + wt
            best = None
            cands = [self.span[w][0]] if w in self.g.fixed else range(self.limit - self.size[w] + 1)
            if want and w not in self.g.fixed:  # best residue first
                rank = sorted(range(4), key=lambda m: -want.get(m, 0))
                cands = [c for m in rank for c in range(m, self.limit - self.size[w] + 1, 4)]
            for c in cands:
                if all(not (lo[c + d] & l or hi[c + d] & h) for d, l, h in self.rows[w]) and self.duals_ok(w, c, base):
                    best = c
                    break
            if best is None:
                return None, w
            base[w] = best
            for d, l, h in self.rows[w]:
                lo[best + d] |= l
                hi[best + d] |= h
        return base, None

    def duals_ok(self, w, c, base):
        for i, names in self.dual.get(w, ()):
            x, refs = self.g.k.insts[i], self.g.v.refs[i]
            def place(k):
                q = self.g.find(refs[k][0])
                b = c if q == w else base.get(q)
                return None if b is None else b + x.refs[k].reg - self.span[q][0]
            regs = [place(k) for k in range(len(x.refs))]
            sub = [(n, {q: k for q, k in p.items() if regs[k] is not None}) for n, p in names]
            if not dual_ok(sub, x, lambda k: regs[k]): return False
        return True

    def cost(self, base):
        bad = 0
        for wt, a, b, c in self.g.products:
            p = [None if r is None else base[r[0]] + r[1] - self.span[r[0]][0] for r in (a, b, c)]
            bad += wt * (not good(*p))
        return bad

    def solve(self, tries):
        best = None
        patterns = [(a, (a + 1) % 4, (a + 2) % 4) for a in range(4)] + [(a, (a + 3) % 4, (a + 1) % 4) for a in range(4)]
        for pattern in patterns:
            priority = {}
            for t in range(tries):
                base, failed = self.run(pattern, priority)
                if base is None:
                    priority[failed] = priority.get(failed, 0) + 1 + self.rng.random()
                    continue
                c = self.cost(base)
                if best is None or c < best[0]: best = (c, base)
                break
            if best and best[0] == 0: break
        return best


# ------------------------------------------------------------------------------------------------ text
def rewrite(k, g, place, base):
    """New text per line of the kernel's instructions."""
    out, top = {}, 0
    for i, x in enumerate(k.insts):
        s, at = '', 0
        far = False
        for r, vs in zip(x.refs, g.v.refs[i]):
            w = g.find(vs[0])
            n = r.reg + base[w] - place.span[w][0]
            top = max(top, n + r.n)
            if r.half != 3 and n >= 128: far = True
            new = 'v[%d:%d]' % (n, n + r.n - 1) if r.tuple else 'v%d%s' % (n, {3: '', 1: '.l', 2: '.h'}[r.half])
            s += x.text[at:r.a] + new
            at = r.b
        s += x.text[at:]
        if far: s = re.sub(r'^(\s*\w+)_e32\b', r'\1_e64', s)
        out[x.line] = s
    return out, top


def without_hints(k):
    """The kernel's flow without its s_delay_alu instructions."""
    q = object.__new__(Kernel)
    keep = [i for i, x in enumerate(k.insts) if x.name != 's_delay_alu']
    at, n = {}, len(keep)
    for new, i in enumerate(keep): at[i] = new
    for i in range(len(k.insts) - 1, -1, -1):
        if i not in at: at[i] = at[i + 1]
    q.insts = []
    for i in keep:
        x = k.insts[i]; y = object.__new__(Inst)
        for s in Inst.__slots__: setattr(y, s, getattr(x, s, None))
        y.succ = [at[s] for s in x.succ]; y.pred = []
        q.insts.append(y)
    for i, x in enumerate(q.insts):
        for s in x.succ:
            if i not in q.insts[s].pred: q.insts[s].pred.append(i)
    return q


def prove(old, new):
    """Every use in `new` reads the value its counterpart in `old` reads: a map from old to new registers that holds at
    every instruction, built forward from the definitions and required to agree where control flow joins."""
    a, b = old.insts, new.insts
    if any(x.name == 's_delay_alu' for x in a + b): old, new = without_hints(old), without_hints(new); a, b = old.insts, new.insts
    if len(a) != len(b): raise Error('instruction count changed')
    for x, y in zip(a, b):
        if REG.sub('R', x.text).replace('_e32', '').replace('_e64', '') != REG.sub('R', y.text).replace('_e32', '').replace('_e64', ''):
            raise Error('instruction changed: %s -> %s' % (x.text, y.text))
        if sorted(set(x.succ)) != sorted(set(y.succ)) or [r.half for r in x.refs] != [r.half for r in y.refs]: raise Error('structure changed: ' + y.text)
    live = Values(old).live
    where = [None] * len(a)  # old unit -> new unit that holds its value, for the units that are still read
    where[0] = {u: u for u in range(512)}
    work = [0]
    while work:
        i = work.pop()
        cur = dict(where[i])
        for r, q in zip(a[i].refs, b[i].refs):
            if r.defn and not r.rmw: continue
            for u, w in zip(r.units(), q.units()):
                if cur.get(u) != w: raise Error('operand reads another value: %s -> %s' % (a[i].text.strip(), b[i].text.strip()))
        # a new definition takes over its register: any other value there is lost
        for r, q in zip(a[i].refs, b[i].refs):
            if not r.defn: continue
            us, ws = list(r.units()), list(q.units())
            for u in us: cur.pop(u, None)
            taken = set(ws)
            for u in [u for u, w in cur.items() if w in taken]: del cur[u]
        for r, q in zip(a[i].refs, b[i].refs):
            if r.defn:
                for u, w in zip(r.units(), q.units()): cur[u] = w
        for s in a[i].succ:
            keep = {u: w for u, w in cur.items() if live[s] >> u & 1}
            if where[s] is None:
                where[s] = keep; work.append(s)
            else:
                m = {u: w for u, w in where[s].items() if keep.get(u) == w}
                if len(m) != len(where[s]): where[s] = m; work.append(s)


# ------------------------------------------------------------------------------------------------ delay hints
TRANS = re.compile(r'v_(exp|log|rcp|rsq|sqrt|sin|cos)_')
SREG = re.compile(r'(?<![\w.$@])(?:s\[(\d+):(\d+)\]|s(\d+)|(vcc_lo|vcc|exec_lo|exec|m0|scc))(?![\w.\[])')
LATENCY = 4        # operations (or as many clocks of a longer one) between a vector result and its reader without a stall
TRANS_LATENCY = 8


def scalars(text):
    out = set()
    for m in SREG.finditer(text):
        if m[1]: out.update('s%d' % r for r in range(int(m[1]), int(m[2]) + 1))
        elif m[3]: out.add('s' + m[3])
        else: out.add(m[4].replace('_lo', ''))
    return out


def delays(texts):
    """Instruction texts of one basic block, with s_delay_alu regenerated from the real dependencies. A vector operation that
    reads a result still in the pipeline stalls the SIMD for every wave on it; the hint makes only its own wave wait. (The
    compiler's own hints do not see inside inline assembly.)"""
    out = []
    regs = {}      # unit or scalar -> (kind, number of that kind, clock when written)
    nvalu = ntrans = clock = 0
    last = None    # position of the last hint in out that has room for a second one, instructions since
    skip = 0
    for text in texts:
        name = text.split()[0]
        if name == 's_delay_alu': continue
        valu, salu = name.startswith('v_'), name.startswith('s_') and not name.startswith(('s_waitcnt', 's_clause', 's_nop', 's_barrier', 's_load', 's_buffer', 's_sendmsg', 's_cbranch', 's_branch', 's_endpgm', 's_sleep'))
        if name.startswith(('ds_', 'global_', 'buffer_', 'flat_', 'scratch_')) or name in ('s_waitcnt_depctr', 's_sendmsg_rtn_b64', 's_sendmsg_rtn_b32'): regs = {}  # these wait for every vector result
        ids = []
        x = Inst(0, text)
        dst = text.split(None, 1)[1].split(',')[0] if ' ' in text.strip() else ''
        if valu or salu:
            reads = set()
            for r in x.refs:
                if not r.defn or r.rmw: reads.update(r.units())
            body = text.split(None, 1)[1] if len(text.split(None, 1)) > 1 else ''
            srcs = scalars(','.join(body.split(',')[1:]) if '::' not in body else body)
            if 'cndmask' in name and '_e32' in name or 'cndmask' in text and '::' in text: srcs.add('vcc')
            if name.startswith('v_cmpx') or name.startswith('v_cmp') and dst.startswith('v'): srcs |= scalars(dst) if dst.strip()[0:1] == 's' else set()
            v = t = s = None
            for u in reads | srcs:
                if u not in regs: continue
                kind, num, at = regs[u]
                if kind == 'v':
                    n = nvalu - num + 1
                    if n <= 4 and clock - at < LATENCY: v = n if v is None else min(v, n)
                elif kind == 't':
                    n = ntrans - num + 1
                    if n <= 3 and clock - at < TRANS_LATENCY: t = n if t is None else min(t, n)
                elif valu and clock - at < 1: s = 1
            if t: ids.append(4 + t)
            if v: ids.append(v)
            if s and len(ids) < 2: ids.append(8 + s)
        if ids:
            if len(ids) == 1 and last is not None and skip < 6:
                out[last] = out[last][:2] + (ids[0], skip); last = None
            else:
                out.append(('delay', ids[0], ids[1] if len(ids) > 1 else 0, 0))
                last = len(out) - 1 if len(ids) == 1 else None
                skip = 0
        out.append(text)
        skip += 1
        # results
        cost = 32 if 'wmma' in name else 1 if valu else 0
        clock += cost
        if valu:
            tr = bool(TRANS.match(name))
            if tr: ntrans += 1
            else: nvalu += 1
            for r in x.refs:
                if r.defn:
                    for u in r.units(): regs[u] = ('t', ntrans, clock) if tr else ('v', nvalu, clock)
            if name.startswith(('v_cmp', 'v_readfirstlane', 'v_readlane')) or name.startswith('v_add_co') or name.startswith('v_sub_co'):
                for u in scalars(dst if name.startswith('v_cmp') or name.startswith('v_read') else text.split(',')[1]) | ({'exec'} if name.startswith('v_cmpx') else set()): regs[u] = ('v', nvalu, clock)
        elif salu:
            for u in scalars(dst) | {'scc'}: regs[u] = ('s', 0, clock)
    names = {0: 'NO_DEP', 1: 'VALU_DEP_1', 2: 'VALU_DEP_2', 3: 'VALU_DEP_3', 4: 'VALU_DEP_4', 5: 'TRANS32_DEP_1', 6: 'TRANS32_DEP_2', 7: 'TRANS32_DEP_3', 9: 'SALU_CYCLE_1'}
    skips = {1: 'NEXT', 2: 'SKIP_1', 3: 'SKIP_2', 4: 'SKIP_3', 5: 'SKIP_4'}
    done = []
    for o in out:
        if isinstance(o, tuple):
            s = '\ts_delay_alu instid0(%s)' % names[o[1]]
            if o[2] and not o[3]: s += ' | instid1(%s)' % names[o[2]]
            elif o[2]: s += ' | instskip(%s) | instid1(%s)' % (skips[o[3]], names[o[2]])
            done.append(s)
        else: done.append(o)
    return done


def hint(lines, begin, end):
    """The kernel's lines with regenerated hints."""
    out, block = [], []

    def flush():
        out.extend(delays(block))
        block.clear()

    for l in lines[begin:end]:
        s = l.split(';')[0].split('//')[0].rstrip()
        t = s.strip()
        if not t or t[0] == '.' and not LABEL.match(t):
            if t: flush(); out.append(l)
            continue
        if LABEL.match(s): flush(); out.append(l); continue
        block.append(s)
        if t.startswith(('s_cbranch', 's_branch', 's_endpgm')): flush()
    flush()
    return out


def kernels(lines):
    names = {m[1] for l in lines for m in [re.match(r'\s*\.type\s+(\w+),@function', l)] if m}
    i = 0
    while i < len(lines):
        m = LABEL.match(lines[i])
        if m and m[1] in names:
            j = i + 1
            while not re.match(r'\.Lfunc_end', lines[j]): j += 1
            yield m[1], i + 1, j
            i = j
        i += 1


PACK = re.compile(r'\s*v_pack_b32_f16(?:_e64)?\s+v(\d+),\s*v\1\.l,\s*v\1\.h\s*(?:;.*)?$')


def tidy(lines):
    """The lines without the packs that put a register's two halves back where they already are."""
    return [l for l in lines if not PACK.match(l)]


def process(lines, limit=None, tries=400, verbose=True, hints=True):
    lines = tidy(lines)
    for name, begin, end in list(kernels(lines)):
        if not any('v_wmma_f32_16x16x16_f16' in l for l in lines[begin:end]): continue
        k = Kernel(name, lines, begin, end)
        g = Groups(k, Values(k))
        used = max(r.reg + r.n for x in k.insts for r in x.refs)
        top = min(256, limit or (used + GRANULE - 1) // GRANULE * GRANULE)
        p = Placement(g, top)
        before = p.cost({w: p.span[w][0] for w in g.occ})
        total = sum(q[0] for q in g.products)
        best = p.solve(tries)
        if best is None or best[0] >= before:
            print('%s: kept (no better placement in %d registers; %d of %d products slowed)' % (name, top, before, total))
            continue
        text, count = rewrite(k, g, p, best[1])
        for i, s in text.items(): lines[i] = s
        prove(k, Kernel(name, lines, begin, end))
        count = max(count, 1)
        for i, l in enumerate(lines):  # register counts: descriptor, symbols, metadata
            if re.match(r'\s*\.set %s\.num_vgpr, \d+' % re.escape(name), l): lines[i] = re.sub(r'\d+\s*$', str(count), l)
        at = next(i for i, l in enumerate(lines) if re.match(r'\s*\.amdhsa_kernel %s\s*$' % re.escape(name), l))
        while '.amdhsa_next_free_vgpr' not in lines[at]: at += 1
        lines[at] = re.sub(r'\d+\s*$', str(count), lines[at])
        meta = next((i for i, l in enumerate(lines) if re.match(r'\s*\.name:\s+%s\s*$' % re.escape(name), l)), None)
        if meta is not None:
            for i in range(meta, len(lines)):
                if '.vgpr_count:' in lines[i]:
                    lines[i] = re.sub(r'\d+\s*$', str(count), lines[i]); break
        if hints:
            body = hint(lines, begin, end)
            prove(k, Kernel(name, body, 0, len(body)))
            lines[begin:end] = body
        if verbose: print('%s: products slowed by bank conflicts %d -> %d of %d, registers %d -> %d' % (name, before, best[0], total, used, count))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('src'); ap.add_argument('dst')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--tries', type=int, default=400); ap.add_argument('--no-hints', action='store_true')
    a = ap.parse_args()
    with open(a.src) as f: lines = f.read().split('\n')
    try:
        lines = process(lines, a.limit, a.tries, hints=not a.no_hints)
    except Error as e:
        sys.exit('wmma_banks: %s: %s' % (a.src, e))
    with open(a.dst, 'w') as f: f.write('\n'.join(lines))


if __name__ == '__main__':
    main()
