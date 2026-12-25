"""The arena of preset F for two stages in flight (compile_rr2.py D4R_RR_G10_OPT "overlap"; runtime.cpp Overlap).

NVIDIA's layout reuses a region in the very next stage. Here every region gets a place that no stage writes while the
stage before may still use what lay there. relayout(lines) changes the stages' pointers in rr.txt's lines and adds
"arena UNITS"; UNITS is 16 * ARENA16, which the shaders know as OPT_ARENA16."""
ARENA16 = 244

# stage: its level, its channels, and those of the merged tokens it hands to the next level (0: none)
STAGES = {'enc0': (0, 32, 0), 'enc1': (1, 64, 96), 'enc2': (2, 96, 128), 'enc3': (3, 128, 160), 'enc4': (4, 160, 160), 'enc5': (5, 160, 0),
          **{f'dec{level}_{k}': (level, channels, 0) for level, channels in ((4, 160), (3, 128), (2, 96), (1, 64), (0, 32)) for k in (0, 1)}}
READS, WRITES = (8, 16, 48, 56), (32, 40, 64, 72)     # the pointers' places in a stage's parameter block


class Region:
    def __init__(self, size, stage, writer):
        self.size, self.first, self.last, self.writer, self.uses, self.at = size, stage, stage, writer, [], None

    def meets(self, other):     # both hold data in the same or in neighbouring stages
        return self.last + 1 >= other.first and other.last + 1 >= self.first


def relayout(lines):
    lines = list(lines)
    order, line_of, pointers = [], {}, {}
    for i, line in enumerate(lines):
        w = line.split()
        if w and w[0] == 'stage' and w[1] in STAGES:
            order.append(w[1])
            line_of[w[1]] = i
            pointers[w[1]] = {int(a): float(b) for a, b in (x.split(':') for x in w[9].split(','))}
    regions, here = [], {}      # here: the region at an old place
    for k, stage in enumerate(order):
        level, channels, merged = STAGES[stage]
        old = pointers[stage]
        for p in READS:
            if p in old:
                here[old[p]].last = k
                here[old[p]].uses.append((stage, p))
        for p in WRITES:
            if p not in old or (p == 40 and not merged):
                continue
            size = {32: channels * 32 / 4 ** level, 40: merged * 32 / 4 ** (level + 1), 64: 256 / 4 ** level, 72: 256 / 4 ** (level + 1)}[p]
            here[old[p]] = Region(size, k, stage)
            here[old[p]].uses.append((stage, p))
            regions.append(here[old[p]])
    regions[-1].last = 99      # the network's guide output, for the output pass
    final = next(r for r in regions if r.writer == 'dec0_1')
    placed = []
    for r in sorted((r for r in regions if r is not final), key=lambda r: (-r.size, r.first)):      # first fit, large ones first
        align, r.at = min(max(r.size, .25), 64), 0
        for a in sorted((a for a in placed if a.meets(r)), key=lambda a: (a.at, a.at + a.size)):
            if r.at + r.size <= a.at:
                break
            r.at = -(-max(r.at, a.at + a.size) // align) * align
        placed.append(r)
    final.at = max(a.at + a.size for a in placed if a.last + 1 >= final.first)      # last, so that the output tiles can use what lies before it
    placed.append(final)
    units = int(-(-max(a.at + a.size for a in placed) // 16) * 16)
    for a in placed:
        for b in placed:
            assert a is b or not a.meets(b) or a.at + a.size <= b.at or b.at + b.size <= a.at, (a.uses, b.uses)
    assert units == 16 * ARENA16, units
    for r in placed:
        for stage, p in r.uses:
            pointers[stage][p] = r.at
    pointers['enc0'].pop(40, None)
    for stage in order:
        w = lines[line_of[stage]].split()
        w[9] = ','.join(f'{p}:{at:g}' for p, at in pointers[stage].items())
        lines[line_of[stage]] = ' '.join(w)
    return lines[:3] + [f'arena {units}'] + lines[3:]
