"""The numbers that NGX gives its kernels for presets K, M and Ray Reconstruction F, as the D3D12 backend's stages for RDNA 4 take
them, to the last bit; and that the other backends keep the ones their stages were checked with."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'engine'
sys.path[:0] = [str(ENGINE)]
from shim_source import definition_body, shim_source  # noqa: E402
from test_m_exact_set import between  # noqa: E402

SHIM = shim_source()
RR = (ENGINE / 'd3d12/runtime_rr2_d3d12.inc').read_text(encoding='utf-8')
RR_PARAMETERS = (ENGINE / 'rr_frame_parameters.h').read_text(encoding='utf-8')


def run_host(code, *sources):
    """what CODE prints: a line's first word and its numbers (floats as %a)"""
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'numbers.exe'
        (Path(tmp) / 'numbers.cpp').write_text(code, encoding='utf-8')
        subprocess.run(['g++', '-std=c++20', '-O2', '-I', str(ENGINE), str(Path(tmp) / 'numbers.cpp'), *map(str, sources), '-o', str(exe)],
                       check=True)
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
    number = lambda v: float.fromhex(v) if 'x' in v or 'n' in v else int(v)
    return {words[0]: [number(v) for v in words[1:]] for words in map(str.split, out.splitlines())}


class SizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.got = run_host(r'''
#include "exposure_grid.h"
#include "m_sizes.h"
#include <cstdio>
int main() {
    for (auto [w, h] : {std::array{1366u, 1079u}, {1920u, 1080u}, {1707u, 961u}}) {
        const d4r::MSizes s(w, h);
        std::printf("sizes%u %u %u %u %u %u %u\n", w, s.hiW, s.hiH, s.halfW, s.halfH, s.evenW, s.evenH);
    }
    struct { const char* name; uint32_t rw, rh, ow, oh; int quality; } grids[] = {
        {"dlaa", 1153, 1085, 1201, 1197, 5}, {"ultra", 1153, 1085, 1201, 1197, 3}, {"quality", 1153, 1085, 1201, 1197, 2},
        {"below", 1938, 1938, 2000, 2000, 5}, {"above", 1942, 1942, 2000, 2000, 5}, {"performance", 1280, 720, 2560, 1440, 0},
        {"third", 854, 480, 2560, 1440, 0}, {"small", 600, 338, 1280, 720, 0}};
    for (const auto& g : grids) {
        const auto v = d4r::exposureGrid(g.rw, g.rh, g.ow, g.oh, g.quality);
        std::printf("%s %u %u\n", g.name, v[0], v[1]);
    }
    // no frame takes more groups than there is memory for
    unsigned over = 0;
    for (uint32_t o = 32; o < 4000; o += 37) for (uint32_t r = o / 3; r <= o; r += 11) for (int q : {0, 2, 3, 5}) {
        const auto v = d4r::exposureGrid(r, r, o, o, q);
        over += uint64_t((v[0] + 31) / 32) * ((v[1] + 31) / 32) > d4r::exposureBlocks(o, o);
    }
    std::printf("over %u\n", over);
}
''')

    def test_preset_m_s_pictures(self):
        self.assertEqual(self.got['sizes1366'], [2049, 1619, 1025, 810, 1366, 1080])
        self.assertEqual(self.got['sizes1920'], [2880, 1620, 1440, 810, 1920, 1080])
        self.assertEqual(self.got['sizes1707'], [2561, 1442, 1281, 721, 1708, 962])

    def test_the_exposure_s_grid(self):
        self.assertEqual([self.got[k] for k in ('dlaa', 'ultra', 'quality')], [[576, 542], [576, 542], [600, 598]])
        self.assertEqual([self.got[k] for k in ('below', 'above')], [[969, 969], [1000, 1000]])
        self.assertEqual([self.got[k] for k in ('performance', 'third', 'small')], [[1280, 720], [427, 256], [300, 256]])
        self.assertEqual(self.got['over'], [0])


class GrowthTests(unittest.TestCase):
    """The shim's grow_m_capacity: what a climbing dynamic resolution makes of preset M's buffers"""
    def climb(self, created, output, frames):
        code = f'''
#include "m_sizes.h"
#include <algorithm>
#include <cstdio>
struct Feature {{ uint32_t width = {created[0]}, height = {created[1]}, outWidth = {output[0]}, outHeight = {output[1]}, engineMCapacity[2] = {{0, 0}}, engineMGrowths = 0; }};
{definition_body(SHIM, 'static bool grow_m_capacity(')}
int main() {{
    Feature f; int n = 0;
    for (const auto& v : {{{', '.join('std::pair{%du, %du}' % v for v in frames)}}}) {{
        const bool grown = grow_m_capacity(f, v.first, v.second);
        std::printf("frame%d %d %u %u\\n", n++, int(grown), f.engineMCapacity[0], f.engineMCapacity[1]);
    }}
}}'''
        return [(bool(v[0]), v[1], v[2]) for v in run_host(code).values()]

    def test_sixths_of_the_output(self):
        got = self.climb((640, 360), (1280, 720), [(640, 360), (500, 280), (704, 396), (720, 405), (854, 480), (860, 484), (1100, 619), (1280, 720)])
        self.assertEqual(got, [(False, 640, 360), (False, 640, 360), (True, 704, 396), (True, 854, 480), (False, 854, 480), (True, 1067, 600),
                               (True, 1280, 720), (False, 1280, 720)])

    def test_a_first_frame_above_the_creation_size_counts(self):
        self.assertEqual(self.climb((640, 360), (1280, 720), [(720, 405), (730, 411)]), [(True, 720, 405), (True, 854, 480)])

    def test_never_below_the_frame(self):
        self.assertEqual(self.climb((500, 300), (1201, 701), [(520, 310), (530, 320), (838, 667)])[-1], (True, 1001, 667))


class PresetKTests(unittest.TestCase):
    """k_frame.cpp's numbers with FrameSettings::strict (`ngx`) and without it (`own`: Vulkan, RDNA 3 and external networks)"""
    @classmethod
    def setUpClass(cls):
        cls.got = run_host(r'''
#include "k_frame.h"
#include <cstdio>
using namespace d4r;
int main() {
    const Shape shape = makeKShape(933, 1050);
    const auto print = [](const char* set, const char* name, std::initializer_list<float> values) {
        std::printf("%s.%s", set, name);
        for (float v : values) std::printf(" %a", v);
        std::puts("");
    };
    for (bool strict : {false, true}) {
        const char* const set = strict ? "ngx" : "own";
        FrameSettings s{622, 700}; s.strict = strict; s.autoExposure = true; s.quality = 5;
        const FrameParams low = makeKFrameParams(shape, s);
        s.displayMotion = true;
        const FrameParams high = makeKFrameParams(shape, s);
        s.displayMotion = false;
        print(set, "ratio", {low.input.out2rnd[0], low.input.out2rnd[1], low.output.out2rnd[0], low.output.out2rnd[1]});
        print(set, "nearest", {low.output.near2rnd[0], low.output.near2rnd[1], high.output.near2rnd[0], high.output.near2rnd[1]});
        print(set, "motion", {low.input.mvScale[0], low.input.mvScale[1], high.input.mvScale[0], high.input.mvScale[1]});
        print(set, "history", {low.input.invHist[0], low.input.invHist[1], low.output.invOut[0], low.output.invOut[1]});
        uint32_t evaluation = 0, sinceReset = 0;
        for (int f = 0; f < 12; ++f) {          // a reset in the sixth frame
            s.reset = f == 0 || f == 5;
            const KGameRect all{true, 0, 0};
            const KGamePlan plan = planKGameFrame(shape, s, true, all, all, all, all, false, evaluation, &sinceReset);
            int cycle = -1;
            for (int n = 7; n >= 0; --n) {
                const auto windows = makeKWindows(shape, n);
                bool same = true;
                for (unsigned i = 0; i < KLayers; ++i) same = same && windows[i].sx == plan.windows[i].sx && windows[i].sy == plan.windows[i].sy;
                if (same) cycle = n;
            }
            const ExposureParams e = makeKExposureParams(shape, plan.exposure);
            std::printf("%s.frame%d %d %d %d %d\n", set, f, int(plan.exposure.measure), cycle, e.sampleSize[0], e.sampleSize[1]);
        }
    }
}
''', ENGINE / 'k_frame.cpp')

    def frames(self, which, column):
        return [self.got[f'{which}.frame{f}'][column] for f in range(12)]

    def test_ratios(self):
        f = np.float32
        ratio = [float(f(r) * (f(1) / f(o))) for r, o in ((622, 933), (700, 1050))]
        whole = [float(f(o) * (f(1) / f(o))) for o in (933, 1050)]
        self.assertEqual(whole[0], 1 - 2 ** -24)            # not one
        for which in ('own', 'ngx'):
            self.assertEqual(self.got[which + '.ratio'], ratio * 2)
        self.assertEqual(self.got['ngx.nearest'], ratio + whole)
        self.assertEqual(self.got['ngx.motion'], [float(f(1) / f(v)) for v in ratio + whole])
        self.assertEqual(self.got['own.nearest'], ratio * 2)
        self.assertEqual(self.got['own.motion'], [float(f(1) / f(v)) for v in ratio] + [1, 1])

    def test_history(self):
        f = np.float32
        padded = [float(f(1) / f(p)) for p in (944, 1056)]
        product = [float((f(1) / f(o)) * (f(o) / f(p))) for o, p in ((933, 944), (1050, 1056))]
        self.assertNotEqual(product, padded)                # a last bit
        self.assertEqual(self.got['ngx.history'], product + padded)
        self.assertEqual(self.got['own.history'], padded * 2)

    def test_schedules(self):
        self.assertEqual(self.frames('ngx', 0), [1, 0] * 6)                             # every second evaluation
        self.assertEqual(self.frames('own', 0), [1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0])   # and a reset's
        self.assertEqual(self.frames('ngx', 1), [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6])   # the windows start again there
        self.assertEqual(self.frames('own', 1), [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3])

    def test_exposure_grid(self):
        self.assertEqual([self.got['ngx.frame0'][2:], self.got['own.frame0'][2:]], [[311, 350], [466, 525]])

    def test_others_keep_their_numbers(self):
        header = (ENGINE / 'k_frame.h').read_text(encoding='utf-8')
        self.assertIn('bool strict = false;', header)
        self.assertIn('int quality = -1;', header)
        runtime, game = ((ENGINE / f'd3d12/{name}.cpp').read_text(encoding='utf-8') for name in ('runtime_d3d12', 'game_d3d12'))
        self.assertIn('m.strict = m.inputRows[0].state && m.inputRows[1].state;', runtime)      # RDNA 4's Windows package only
        self.assertIn('settings.strict = g.model.strict() && !g.external;', game)
        self.assertNotIn('strict', (ENGINE / 'runtime_k.inc').read_text(encoding='utf-8') if (ENGINE / 'runtime_k.inc').exists() else '')


class JitteredVectorTests(unittest.TestCase):
    """MVJittered: the change of the jitter, which NGX's kernels get in binary16, cut off twice"""
    @classmethod
    def setUpClass(cls):
        cls.got = run_host('#include <cmath>\n#include <cstdint>\n#include <cstdio>\n#include <cstring>\n#include <initializer_list>\n'
                           'struct Feature { unsigned flags; };\nstruct FrameParams { float jitterX, jitterY, mvScaleX, mvScaleY, mvOffsetX = 0, mvOffsetY = 0; };\n' +
                           '\n'.join(definition_body(SHIM, 'inline ' + head) for head in
                                     ('uint16_t float_to_half(', 'float half_to_float(', 'float cut_to_half(', 'void jittered_motion_offset(')) + r'''
int main() {
    unsigned wrong = 0;
    for (uint32_t bits = 0; bits < 0x47800000u; bits += 977) for (float sign : {1.f, -1.f}) {
        float value; std::memcpy(&value, &bits, 4); value *= sign;
        const float cut = cut_to_half(value);
        const uint16_t half = float_to_half(cut);       // the next one away from zero is past the value
        wrong += half_to_float(half) != cut || std::fabs(cut) > std::fabs(value) || std::signbit(cut) != std::signbit(value) ||
                 (cut != value && !(std::fabs(half_to_float(uint16_t(half + 1))) > std::fabs(value)));
    }
    std::printf("wrong %u\n", wrong);
    std::printf("cut %a %a %a\n", cut_to_half(.3f), cut_to_half(-.3f), cut_to_half(70000.f));
    const float previous[2] = {.25f, -.125f};
    const FrameParams p{-.3f, .4f, -1280.f, 720.f};
    float with[2] = {0, 0}, without[2] = {0, 0}, scaleless[2] = {0, 0};
    jittered_motion_offset(Feature{4}, p, previous, with);
    jittered_motion_offset(Feature{0x4b & ~4u}, p, previous, without);
    jittered_motion_offset(Feature{4}, FrameParams{1, 1, 0, 1}, previous, scaleless);
    float both[2] = {0, 0}, own[2] = {0, 0};
    const FrameParams moved{-.3f, .4f, -1280.f, 720.f, .7f, -1.3f};
    jittered_motion_offset(Feature{4}, moved, previous, both);
    jittered_motion_offset(Feature{0}, moved, previous, own);
    std::printf("both %a %a\nown %a %a\n", both[0], both[1], own[0], own[1]);
    std::printf("offset %a %a\nwithout %a %a\nscaleless %a %a\n", with[0], with[1], without[0], without[1], scaleless[0], scaleless[1]);
}
''')

    def test_cut(self):
        self.assertEqual(self.got['wrong'], [0])
        self.assertEqual(self.got['cut'], [0.2998046875, -0.2998046875, 65504])

    def test_offset(self):
        def cut(v):                 # towards zero, from the nearest
            h = np.float16(v)
            return np.float32(np.nextafter(h, np.float16(0)) if abs(float(h)) > abs(float(v)) else h)
        f = np.float32
        self.assertEqual(self.got['offset'], [float(cut(cut(f(-.3) - f(.25)) / f(-1280))), float(cut(cut(f(.4) - f(-.125)) / f(720)))])
        # MV.Offset, with and without the jitter's change
        self.assertEqual(self.got['both'], [float(cut((f(.7) + cut(f(-.3) - f(.25))) / f(-1280))),
                                            float(cut((f(-1.3) + cut(f(.4) - f(-.125))) / f(720)))])
        self.assertEqual(self.got['own'], [float(cut(f(.7) / f(-1280))), float(cut(f(-1.3) / f(720)))])
        self.assertEqual(self.got['without'] + self.got['scaleless'], [0] * 4)


class PresetFTests(unittest.TestCase):
    def test_sizes(self):
        code = '#include <cstdint>\n#include <cstdio>\n#include <initializer_list>\nstruct Sizes { struct { bool gfx11; } model; uint32_t ow, oh, ew, eh, iw, ih, cw, ch, qw, qh;\nvoid set() {\n' + \
            between(RR, 'const uint32_t odd = model.gfx11 ? 0 : 1;', 'iw = defaultIw;') + 'iw = defaultIw; ih = defaultIh;\n' + \
            between(RR, 'cw = (iw + odd) / 2;', 'const char *twEnv') + r'''} };
int main() {
    for (bool gfx11 : {false, true}) for (uint32_t n : {395u, 338u, 1920u}) {
        Sizes s{{gfx11}, n, n}; s.set();
        std::printf("%s%u %u %u %u %u\n", gfx11 ? "rdna3." : "", n, s.ew, s.iw, s.cw, s.qw);
    }
}'''
        got = run_host(code)
        self.assertEqual([got[k] for k in ('395', '338', '1920')], [[396, 594, 297, 149], [338, 507, 254, 127], [1920, 2880, 1440, 720]])
        self.assertEqual([got['rdna3.' + k] for k in ('395', '338', '1920')], [[395, 593, 296, 148], [338, 507, 253, 127], [1920, 2880, 1440, 720]])

    def test_camera(self):
        """the six matrices, the projection's jitter, and what the next frame gets"""
        got = run_host('#include "rr_camera.h"\n#include <cstdint>\n#include <cstdio>\n#include <cstring>\n#include <vector>\nusing namespace d4r;\n' +
                       definition_body(RR_PARAMETERS, 'void putF(') + '\ntemplate <class S> ' + definition_body(RR_PARAMETERS, 'void putCamera(') + r'''
struct Settings { float jitter[2] = {0, 0}, worldToView[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, viewToClip[16] = {2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 1, 0, 0, .1f, 0}; };
int main() {
    std::vector<uint8_t> p(1100);
    rr_camera::Matrix view{}, clip{};
    Settings s;
    for (int frame = 0; frame < 3; ++frame) {
        s.worldToView[12] = float(frame); s.jitter[0] = .25f; s.jitter[1] = -.5f;
        putCamera(p, 644, s, frame == 0, 640.f, 360.f, view, clip);
        float m[6][16]; std::memcpy(m, p.data() + 644, sizeof m);
        const char* const names[] = {"previous", "clip", "jittered"};
        for (int i = 0; i < 3; ++i) { std::printf("%s%d", names[i], frame); for (float v : m[i]) std::printf(" %a", v); std::puts(""); }
    }
}''')
        f = np.float32
        clip = [2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 1, 0, 0, float(f(.1)), 0]
        jittered = clip[:]
        jittered[8], jittered[9] = float((f(.25) + f(.25)) / f(640)), float(f(1) / f(360))
        moved = clip[:]
        moved[12] = -2              # the camera was one to the side
        for frame in range(3):
            self.assertEqual(got[f'clip{frame}'], clip)
            self.assertEqual(got[f'jittered{frame}'], jittered)
            self.assertEqual(got[f'previous{frame}'], moved if frame else clip)

    def test_rdna3_keeps_its_camera(self):
        self.assertRegex(RR, r'if \(model\.gfx11\)\s+putCameraGfx11\(p, settings, rst\);\s+else\s+putCamera\(p, 644, settings, rst, fr, fh, prevView, prevClip\);')

    def test_the_particle_layer_is_filtered(self):
        import compile_rr_dxil
        linear = re.search(r'stage == R2DownP\)\s+return ([^;]+);', definition_body(RR, 'bool r2TextureLinear(')).group(1)
        self.assertEqual(re.findall(r'offset == (\d+)', linear), ['208', '224', '256', '272'])
        vulkan = (ENGINE / 'runtime_rr2.inc').read_text(encoding='utf-8')
        self.assertIn('G(in.colorBeforeParticles, true, in.colorBeforeParticlesLayout)', vulkan)
        read = 'x = textureLod(T208, vec2(a, b), c);\n'
        opacity = read.replace('208', '224')
        text = compile_rr_dxil.within_render_size('uint PARAM32(uint o) { return 0u; }\nvoid main() {\n' + 2 * read + opacity + '}\n')
        self.assertEqual(text.count('= layer208(vec2(a, b));'), 2)
        self.assertEqual(text.count('= layer224(vec2(a, b));'), 1)
        self.assertEqual(text.count('min(uv * used, used - 0.5) / whole'), 2)
        for other in (read + opacity, 2 * read, 3 * read + opacity):
            with self.assertRaises(ValueError):
                compile_rr_dxil.within_render_size('uint PARAM32(uint o) { return 0u; }\nvoid main() {\n' + other + '}\n')

    def test_the_output_filter_s_cache_holds_every_texel_it_reads(self):
        """a group's 16 pixels take 12 columns of the cache; the sizes that need more have the wide filter"""
        a, b = map(int, re.search(r'column13 = (\d+)ull \* rw > (\d+)ull \* iw && 16ull \* rw % iw != 0;', RR).groups())
        self.assertIn('postWide = postScale1x || (model.post1x && (column13 || 3ull * ow < 4ull * rw || 3ull * oh < 4ull * rh));', RR)
        needed = set()
        for rw in range(700, 2600, 53):
            for ow in range(rw * 4 // 3 // 2 * 2 + 2, 2 * rw, 34):     # (from 4/3 on; below, the wide filter runs anyway)
                iw = ow * 3 // 2
                start = np.arange(0, iw, 16, dtype=np.int64)
                # the last pixel's last column, less the window's first, at a jitter of just under half a texel
                last = ((2 * start + 31) * rw - 1) // (2 * iw) + 4 - start * rw // iw
                if last.max() > 11:
                    needed.add((rw, ow))
                    self.assertTrue(a * rw > b * iw and 16 * rw % iw != 0, (rw, ow))
        self.assertGreater(len(needed), 100)
        self.assertFalse(a * 1706 > b * 3840)        # 3/2 scaling keeps the usual one

    def test_every_guide_is_reported_as_read(self):
        evaluate = definition_body(SHIM, 'static bool engine_evaluate_d3d12_rr(')
        read = sorted(re.findall(r'spare\("([\w.]+)"\)', evaluate))
        listed = re.search(r'static const char\* const spare\[\] = \{([^}]*)\}', definition_body(SHIM, 'static void log_guides(')).group(1)
        self.assertEqual(sorted(re.findall(r'"([\w.]+)"', listed)), read)
        self.assertEqual(len(read), 8)
        self.assertIn('const bool every = model->preset() == 6 && !model->gfx11();', evaluate)


class VulkanTests(unittest.TestCase):
    """what the Vulkan backend takes over from the D3D12 one"""
    RUNTIME = (ENGINE / 'runtime_rr2.inc').read_text(encoding='utf-8')

    def test_preset_f_gets_the_same_numbers(self):
        self.assertIn('putCamera(p, 644, settings, rst, fr, fh, prevView, prevClip);', self.RUNTIME)
        self.assertIn('putF(p, 456, settings.motionOffset[0]); putF(p, 460, settings.motionOffset[1]);', self.RUNTIME)
        self.assertIn('ew = (ow + 1) & ~1u; eh = (oh + 1) & ~1u;', self.RUNTIME)
        self.assertIn('images.specularHitDistance || images.specularMotion ? 256u : 0u', self.RUNTIME)

    def test_preset_f_binds_the_guides_where_the_other_backend_does(self):
        vulkan = dict(re.findall(r'case (208|288|304|320|352): return in\.(\w+) \?', self.RUNTIME))
        d3d12 = dict(re.findall(r'case (208|288|304|320|352):\s+return in\.(\w+)\.resource \?', RR))
        self.assertEqual(len(vulkan), 5)
        self.assertEqual(vulkan, d3d12)

    def test_m_rounds_its_stored_motion_to_nearest(self):
        text = (ENGINE / 'enc0_features.glsl').read_text(encoding='utf-8')
        body = definition_body(text, 'float mv16(')
        got = run_host('#include <cmath>\n#include <cstdint>\n#include <cstdio>\n#include <cstring>\nusing uint = uint32_t;\n'
                       'uint floatBitsToUint(float v) { uint b; std::memcpy(&b, &v, 4); return b; }\n'
                       'float uintBitsToFloat(uint b) { float v; std::memcpy(&v, &b, 4); return v; }\n'
                       'float roundEven(float v) { return std::nearbyint(v); }\n' + body.replace('16777216.0', '16777216.0f').replace('1.0 /', '1.0f /') + r'''
int main() {
    std::printf("bits");
    for (uint64_t b = 0; b < 0x100000000ull; b += 99991) std::printf(" %u", floatBitsToUint(mv16(uintBitsToFloat(uint(b)))));
    std::printf(" 0\n");
}
''')['bits'][:-1]
        values = np.arange(0, 1 << 32, 99991, dtype=np.uint64).astype(np.uint32).view(np.float32)
        with np.errstate(over='ignore', invalid='ignore'):
            wanted = values.astype(np.float16).astype(np.float32)
        real = ~np.isnan(values)
        np.testing.assert_array_equal(np.array(got, np.uint32)[real], wanted.view(np.uint32)[real])
        self.assertEqual(text.count('vec4(MV16('), 3)


if __name__ == '__main__':
    unittest.main()
