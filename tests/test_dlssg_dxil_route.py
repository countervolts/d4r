"""fg/dlssg on native Windows: glsl2hlsl.py's forms for T1 and DXIL-route kernels.

No NVIDIA code: the snippets are written here."""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
FG = ROOT / 'fg/dlssg'
sys.path.insert(0, str(FG / 'translator'))
sys.path.insert(0, str(FG / 't1'))
import _conv  # noqa: E402
import build_hlsl  # noqa: E402
import glsl2hlsl  # noqa: E402
import output_pull  # noqa: E402
import push_fine  # noqa: E402
import unpack_pull  # noqa: E402


class Forms(unittest.TestCase):
    def test_view_store_with_a_load_in_its_value(self):
        self.assertEqual(glsl2hlsl.rewrite_view('smh[o + 1u] = f(smh[o]) - smh[smh[2u]];', 'smh', 'smh'),
                         'nvx_smh_st(o + 1u, f(nvx_smh_ld(o)) - nvx_smh_ld(nvx_smh_ld(2u)));')

    def test_clustered_operations(self):
        self.assertEqual(glsl2hlsl.clustered_ops('s = subgroupClusteredAdd(vec2(a, g(b)), 16);'),
                         's = nvx_clustered_add16(vec2(a, g(b)));')
        self.assertEqual(glsl2hlsl.clustered_ops('b = subgroupClusteredOr(b, 8u);'), 'b = nvx_clustered_or8(b);')
        with self.assertRaises(glsl2hlsl.Err):
            glsl2hlsl.clustered_ops('subgroupClusteredAdd(x, n)')

    def test_array_constructor_and_file_scope_variables(self):
        self.assertEqual(glsl2hlsl.array_ctors('const uint C[2] = uint[2](4u, f(1u));'), 'const uint C[2] = { 4u, f(1u) };')
        self.assertEqual(glsl2hlsl.static_globals('uint a;\nvoid f() {\n    uint b;\n}'), 'static uint a;\nvoid f() {\n    uint b;\n}')

    def test_unconverted_glsl_is_an_error(self):
        with self.assertRaises(glsl2hlsl.Err):
            glsl2hlsl.convert_body('void main() {\n    x = subgroupShuffleXor(x, 1u);\n}\n')

    def test_lane_operations_only_where_asked_for(self):
        src = ('shared uint row0[20], row1[20];\nshared vec4 half_[64];\nvoid f(uint line) {\n'
               '    uint x = subgroupShuffleXor(line, 1u);\n    uvec4 b = subgroupBallot(x > 0u);\n'
               '    bool c = subgroupInverseBallot(b);\n    uint outline = 0u;\n}\n')
        out = glsl2hlsl.lane_ops(src)
        self.assertEqual(out, 'groupshared uint row0[20], row1[20];\ngroupshared vec4 half_[64];\nvoid f(uint line_) {\n'
                              '    uint x = nvx_shuffle_xor(line_, 1u);\n    uvec4 b = WaveActiveBallot(x > 0u);\n'
                              '    bool c = nvx_inverse_ballot(b);\n    uint outline = 0u;\n}\n')
        runtime = (Path(glsl2hlsl.__file__).parent / 'rt.hlsl').read_text(encoding='utf-8')
        self.assertIn('bool nvx_inverse_ballot(', runtime)
        self.assertIn('nvx_shuffle_xor', runtime)

    def test_texture_gathers_of_the_image_passes(self):
        out = glsl2hlsl.lane_ops('vec4 m = textureGather(sampler2D(nvx_tex[nonuniformEXT(ti)], nvx_smp[nonuniformEXT(si)]),\n'
                                 '        (vec2(p) + 1.0) / vec2(textureSize(nvx_tex[nonuniformEXT(ti)], 0)), 0);\n'
                                 'bool all3 = bitfieldExtract(a, int(l.x), 3) == 7u;\n')
        self.assertEqual(out, 'vec4 m = nvx_tex(ti).GatherRed(nvx_smp(si), (vec2(p) + 1.0) / vec2(nvx_tsize(ti)));\n'
                              'bool all3 = (((a) >> l.x) & 7u) == 7u;\n')

    def test_kernels_that_compute_pointer_offsets_list_them(self):
        """cubin_d3d12.cpp checks only the listed parameters: a pair of integers read as a pointer sends the kernel to the
        Vulkan route when a game's buffer is at that address (issue #109)"""
        for variant, cb in (('b0', 2), ('b1', 1)):
            glsl, _ = _conv.bot1(CB=cb, TH=8, warps=8, variant=variant)
            listed = re.findall(r'// pointer parameters:([ \d]+)\n', glsl)
            self.assertEqual(len(listed), 1, variant)
            used = {eval(e.replace('u', ''), {'z': z}) for e in re.findall(r'nvx_p64\((\d[^()]*)\)', glsl) for z in range(3)}
            self.assertEqual(sorted(used), [int(v) for v in listed[0].split()], variant)

    def test_wave_size_is_the_hosts(self):
        self.assertIn('[WaveSize(NVX_WAVE)]', glsl2hlsl.ENTRY)



class PackedImages(unittest.TestCase):
    """t1/pipe_packed.py's three kernels hand images on in their own layout: build_hlsl.py converts all of them or none"""
    HASHES = {'76f335da': 'Kernel_BlendCandidatesFused', '6d656fea': 'Kernel_OutputPull', '940f071f': 'Kernel_OutputPushFine'}

    def build(self, broken, without_t1=()):
        def convert(src, lanes=False):
            if 'BROKEN' in src:
                raise glsl2hlsl.Err('no')
            return src, [], set()
        with tempfile.TemporaryDirectory() as cache:
            Path(cache, 'arch').write_text('gfx11\n')
            for module, entry in {**self.HASHES, 'aaaaaaaa': 'other'}.items():
                d = Path(cache, 'kernels', module + '0' * 56)
                d.mkdir(parents=True)
                (d / (entry + '.comp')).write_text('plain\n')
                if module not in without_t1:
                    (d / (entry + '.t1.comp')).write_text('BROKEN\n' if module in broken else 't1\n')
                (d / (entry + '.meta')).write_text('entry %s\n' % entry)
            with mock.patch.object(build_hlsl.glsl2hlsl, 'convert', convert), \
                    mock.patch.object(sys, 'argv', ['build_hlsl.py', cache]), mock.patch('builtins.print'):
                build_hlsl.main()
            made = {f.name[:8]: f.read_text() for f in Path(cache, 'hlsl').glob('*.hlsl') if f.name[8:9] == '_'}
            return made, Path(cache, 'hlsl', 'failed.txt').read_text()

    def test_all_three(self):
        made, failed = self.build(())
        self.assertEqual(set(made), {*self.HASHES, 'aaaaaaaa'})
        self.assertNotIn('pipe_packed', failed)

    def test_none_when_one_does_not_convert(self):
        for one in self.HASHES:
            made, failed = self.build((one,))
            self.assertEqual(set(made), {'aaaaaaaa'}, one)
            self.assertIn('pipe_packed', failed)

    def test_rdna4_kernels_of_the_same_names_keep_the_plain_fallback(self):
        made, failed = self.build(('6d656fea', '940f071f'), without_t1=('76f335da',))       # (no T1 kernel for the blend)
        self.assertEqual(set(made), {*self.HASHES, 'aaaaaaaa'})
        self.assertIn('plain', made['6d656fea'])
        self.assertNotIn('pipe_packed', failed)

    def test_only_the_packed_set_replaces_the_blend(self):
        users = [f.name for f in (FG / 't1').glob('*.py') if re.search(r'^HASH = .76f335da', f.read_text(encoding='utf-8'), re.M)]
        self.assertEqual(users, ['_pack_blend.py'])

    def test_other_kernels_keep_the_plain_fallback(self):
        made, _ = self.build(('aaaaaaaa',))
        self.assertEqual(set(made), {*self.HASHES, 'aaaaaaaa'})
        self.assertIn('plain', made['aaaaaaaa'])


class Rdna4Images(unittest.TestCase):
    """build_hlsl.py RDNA4_IMAGES: three of RDNA 4's T1 image passes on the D3D12 route, everything else as before"""
    PASSES = {'940f071f': 'Kernel_OutputPushFine', '7185c71d': 'Kernel_Prev2CurrUnpackPull', '6d656fea': 'Kernel_OutputPull'}
    OTHERS = {'7947c805': 'Kernel_DownsampleRGBAndEstimateUIFused', 'aaaaaaaa': 'other'}
    PLAIN = ['#undef NVX_WAVE', '#define NVX_WAVE 32', 'plain', 'tuned']

    def build(self, arch='gfx12', broken=(), images=None):
        def convert(src, lanes=False):
            if src == 't1\n' and not lanes or 'BROKEN' in src:
                raise glsl2hlsl.Err('no')
            return src, [], set()
        with tempfile.TemporaryDirectory() as cache:
            Path(cache, 'arch').write_text(arch + '\n')
            for module, entry in {**self.PASSES, **self.OTHERS}.items():
                d = Path(cache, 'kernels', module + '0' * 56)
                d.mkdir(parents=True)
                (d / (entry + '.comp')).write_text('plain\n')
                (d / (entry + '.t1.comp')).write_text('BROKEN\n' if module in broken else 't1\n')
                (d / (entry + '.meta')).write_text('entry %s\n' % entry)
            with mock.patch.object(build_hlsl.glsl2hlsl, 'convert', convert), \
                    mock.patch.object(build_hlsl.rdna4_opt, 'apply', lambda name, source, fast: (source + 'tuned\n', None)), \
                    mock.patch.object(build_hlsl, 'RDNA4_IMAGES', build_hlsl.RDNA4_IMAGES if images is None else images), \
                    mock.patch.object(sys, 'argv', ['build_hlsl.py', cache]), mock.patch('builtins.print'):
                build_hlsl.main()
            return {f.name[:8]: f.read_text().splitlines()[1:] for f in Path(cache, 'hlsl').glob('*.hlsl') if f.name[8:9] == '_'}

    def test_three_passes_run_in_waves_of_64(self):
        made = self.build()
        for module in self.PASSES:
            self.assertEqual(made[module], ['#undef NVX_WAVE', '#define NVX_WAVE 64', 't1'], module)
        for module in self.OTHERS:
            self.assertEqual(made[module], self.PLAIN, module)

    def test_a_pass_that_does_not_convert_keeps_the_plain_fallback(self):
        for one in self.PASSES:
            made = self.build(broken=(one,))
            self.assertEqual([m for m in self.PASSES if made[m] == self.PLAIN], [one])

    def test_switched_off(self):
        self.assertEqual(set(map(tuple, self.build(images={}).values())), {tuple(self.PLAIN)})
        code = 'import sys; sys.path.insert(0, sys.argv[1]); import build_hlsl; print(len(build_hlsl.RDNA4_IMAGES))'
        clean = {k: v for k, v in os.environ.items() if not k.startswith(('NVX_', 'PTXC_'))}
        for env, n in (({}, 3), ({'NVX_T1_WIN_IMAGES': '0'}, 0), ({'NVX_HLSL_RDNA4_OPT': '0'}, 0)):
            r = subprocess.run([sys.executable, '-B', '-c', code, str(FG / 'translator')], env={**clean, **env}, capture_output=True, text=True, check=True)
            self.assertEqual(int(r.stdout), n, env)

    def test_their_names_and_code(self):
        """the names are the T1 files' own, and nothing in their code is left for the plain fallback to catch"""
        names = ['%s_%s' % (m.HASH[:8], m.ENTRY) for m in (push_fine, unpack_pull, output_pull)]
        self.assertEqual(sorted(names), sorted(build_hlsl.RDNA4_IMAGES))
        with mock.patch.object(_conv, 'WIN12', True):
            unpack, meta = unpack_pull.build('shared uint smem[980];\n\nvoid main() {\n}\n')
        self.assertIn('t1_wave 64', meta)
        for body in (push_fine.BODY, unpack, output_pull.BODY):
            self.assertIsNone(glsl2hlsl.LEFTOVER.search(glsl2hlsl.convert_body(glsl2hlsl.lane_ops(body))))


class Precompile(unittest.TestCase):
    """build_hlsl.py precompile: the files that the host (cubin_d3d12.cpp dxPso) looks for, made with its flags"""

    def test_names_flags_and_failures(self):
        calls = []

        def dxc(cmd, **_):
            calls.append(cmd)
            Path(cmd[cmd.index('-Fo') + 1]).write_text('dxil')
            return subprocess.CompletedProcess(cmd, int('bad' in cmd[-1]))
        with tempfile.TemporaryDirectory() as cache:
            out, dxil = Path(cache, 'hlsl'), Path(cache, 'dxil')
            out.mkdir()
            head = '// dxc: -T cs_6_6 -DNVX_OFF32\n'
            (out / 'a_good.fa.hlsl').write_text(head + '// t1_block 32 4 1\n// t1_grid 1 2 4 8 1 1\n')
            (out / 'b_bad.hlsl').write_text(head + '// t1_block 32 2 1\n')
            (out / 'c_block_in_its_meta.hlsl').write_text(head + 'void main() {}\n')
            (out / 'rt.hlsl').write_text('')
            with mock.patch.object(build_hlsl.subprocess, 'run', dxc):
                self.assertEqual(build_hlsl.precompile(str(out), str(dxil), 'dxc'), (1, 1))
            self.assertEqual([f.name for f in dxil.iterdir()], ['a_good.fa.32x4x1.dxil'])
        good = next(c for c in calls if 'a_good' in c[-1])
        self.assertEqual(good[:7], ['dxc', '-nologo', '-T', 'cs_6_6', '-DNVX_OFF32', '-DNVX_BX=32', '-DNVX_BY=4'])

    def test_host_uses_the_same_names(self):
        host = (FG / 'host/cubin_d3d12.cpp').read_text(encoding='utf-8')
        self.assertIn('".%ux%ux%u%s", block[0], block[1], block[2]', host)
        self.assertIn('" -DNVX_BX=%u -DNVX_BY=%u -DNVX_BZ=%u%s"', host)
        self.assertIn('g_cache + "/dxil"', host)


class WindowsImagePasses(unittest.TestCase):
    """the switch NVX_T1_WIN_IMAGES (t1/_conv.py IMAGES11)"""

    def flags(self, module, platform='win32', what='_conv.IMAGES11, m.APPLIES', **env):
        code = ("import sys; sys.platform = %r; sys.path[:0] = sys.argv[1:]; import _conv, %s as m; "
                "print(%s)" % (platform, module, what))
        clean = {k: v for k, v in os.environ.items() if not k.startswith(('NVX_', 'PTXC_'))}
        r = subprocess.run([sys.executable, '-B', '-c', code, str(FG / 't1'), str(FG / 'translator')], env={**clean, 'PTXC_LAYOUT': 'gfx11', **env},
                           capture_output=True, text=True, check=True)
        return r.stdout.split()

    def test_on_for_windows_unless_switched_off(self):
        for module in ('pipe_packed', 'pipe_scatter', 'unpack_pull', 'downsample'):
            self.assertEqual(self.flags(module), ['True', str(module != 'downsample')], module)  # (no gain there on Windows)
            self.assertEqual(self.flags(module, NVX_T1_WIN_IMAGES='0'), ['False', 'False'], module)

    def test_linux_has_all_of_them(self):
        for module in ('pipe_packed', 'pipe_scatter', 'unpack_pull', 'downsample'):
            self.assertEqual(self.flags(module, platform='linux'), ['True', 'True'], module)

    def test_rdna4_has_arrays_on_windows_only(self):
        def arrays(**k):
            return self.flags('unpack_pull', what="'nvx_row0[20]' in m.build('shared uint smem[980];' + chr(10) * 2 + 'void main() {')[0], m.APPLIES", PTXC_LAYOUT='gfx12', **k)
        self.assertEqual(arrays(), ['True', 'True'])
        self.assertEqual(arrays(NVX_T1_WIN_IMAGES='0'), ['False', 'True'])
        self.assertEqual(arrays(platform='linux'), ['False', 'True'])


if __name__ == '__main__':
    unittest.main()
