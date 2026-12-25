"""Opt-in RDNA2 int8 DP4A path: weight tile layout, record sizing, env gating and exact-default checks."""
import pathlib
import subprocess
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'engine' / 'rr'))
from rrmath import e4m3, q8  # noqa: E402


class Rdna2Int8Test(unittest.TestCase):
    def test_q8_tiles_layout_and_scales(self):
        from rr2_pack import q8_tiles
        rng = np.random.default_rng(1234)
        a = q8((rng.standard_normal((32, 16)) * 0.5).astype(np.float16))   # K=32, N=16 -> one column tile, 2 K tiles
        out = np.frombuffer(q8_tiles(a), dtype='<u4')
        kt = 2
        self.assertEqual(out.size, (16 + 64 * kt))
        v = e4m3(a).astype(np.float32)
        scale = (np.max(np.abs(v), axis=0) / np.float32(127.0)).astype(np.float32)
        inv = np.where(scale > 0, np.float32(127.0) / np.max(np.abs(v), axis=0), np.float32(0.0))
        q = np.clip(np.rint(v * inv[None, :]), -127, 127).astype(np.int8)
        np.testing.assert_array_equal(out[:16].view(np.float32), scale)
        # each K16 tile has 16 output rows of 4 packed words (4 consecutive K bytes each)
        qu = q.view(np.uint8)
        for kti in range(kt):
            block = out[16 + kti * 64:16 + (kti + 1) * 64].view(np.uint8).reshape(16, 16)
            np.testing.assert_array_equal(block, qu[kti * 16:(kti + 1) * 16, :].T)

    def test_q8_tiles_group8_scales(self):
        from rr2_pack import q8_tiles
        rng = np.random.default_rng(99)
        a = q8((rng.standard_normal((32, 32)) * 0.5).astype(np.float16))
        out = np.frombuffer(q8_tiles(a, 8), dtype='<u4')
        kt, nt = 2, 2
        self.assertEqual(out.size, nt * (16 + 64 * kt))
        v = e4m3(a).astype(np.float32)
        mxg = np.max(np.abs(v).reshape(32, 4, 8), axis=(0, 2))
        scale = (mxg / np.float32(127.0)).astype(np.float32)   # one scale per 8 output columns
        got = out.reshape(nt, 16 + 64 * kt)[:, :16].reshape(32).view(np.float32)
        for n in range(32):
            self.assertEqual(got[n], scale[n // 8])
        self.assertEqual(np.any(out[:16] == 0), False)

    def test_phase_record_words_match_shader_layouts(self):
        code = ("import sys; sys.path.insert(0, 'engine'); import compile_rr2 as c; "
                "print(c.phase_record_words(128, 4, 16, False, True), "
                "c.phase_record_words(160, 8, 20, True, True))")
        base = {'PATH': '/usr/bin:/bin', 'D4R_RR_GFX10': '1', 'D4R_RR_GFX10_INT8': '1'}
        out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=base, text=True, capture_output=True,
                             check=True).stdout.split()
        self.assertEqual(out, ['17792', '31744'])
        # the exact fallback layout differs (and stays available for stages not in the int8 list)
        code2 = ("import sys; sys.path.insert(0, 'engine'); import compile_rr2 as c; "
                 "print(c.phase_record_words(128, 4, 16, False, False), "
                 "c.phase_record_words(160, 8, 20, True, False))")
        out2 = subprocess.run([sys.executable, '-c', code2], cwd=ROOT, env=base, text=True, capture_output=True,
                              check=True).stdout.split()
        self.assertEqual(out2, ['20480', '29696'])

    def test_int8_env_gates_compiler_and_exact_default_untouched(self):
        code = ("import sys; sys.path.insert(0, 'engine'); import compile_rr2 as c; "
                "print(any('-DRR_G10_INT8' in d for d in c.gfx11_defs('dec2_1')))")
        code_list = ("import sys; sys.path.insert(0, 'engine'); import compile_rr2 as c; "
                     "print(any('-DRR_G10_INT8' in d for d in c.gfx11_defs('dec2_1')))")
        base = {'PATH': '/usr/bin:/bin'}
        r0 = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=dict(base, D4R_RR_GFX10='1'),
                            text=True, capture_output=True, check=True).stdout.strip()
        self.assertEqual(r0, 'False')
        r1 = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                            env=dict(base, D4R_RR_GFX10='1', D4R_RR_GFX10_INT8='1'),
                            text=True, capture_output=True, check=True).stdout.strip()
        self.assertEqual(r1, 'True')
        r2 = subprocess.run([sys.executable, '-c', code_list], cwd=ROOT,
                            env=dict(base, D4R_RR_GFX10='1', D4R_RR_GFX10_INT8='1',
                                     D4R_RR_GFX10_INT8_STAGES='dec1_1'),
                            text=True, capture_output=True, check=True).stdout.strip()
        self.assertEqual(r2, 'False')
        src = (ROOT / 'engine' / 'compile_rr2.py').read_text()
        self.assertIn("use_int8 = int8_on", src)
        self.assertIn("src = 'rr2_q8.comp' if use_int8", src)
        # Session 4 defaults: WO_FOLD on for C == 32 stages, GRP8 off; both env-overridable.
        defs_code = ("import sys; sys.path.insert(0, 'engine'); import compile_rr2 as c; "
                     "print(','.join(s + ':' + str(int('-DRR_G10_WO_FOLD' in c.gfx11_defs(s))) + ':' + "
                     "str(int('-DRR_G10_GRP8' in c.gfx11_defs(s))) "
                     "for s in ('enc0', 'dec0_0', 'dec0_1', 'dec1_1')))")
        d = subprocess.run([sys.executable, '-c', defs_code], cwd=ROOT,
                           env=dict(base, D4R_RR_GFX10='1', D4R_RR_GFX10_INT8='1'),
                           text=True, capture_output=True, check=True).stdout.strip()
        self.assertEqual(d, 'enc0:1:0,dec0_0:1:0,dec0_1:1:0,dec1_1:0:0')
        d2 = subprocess.run([sys.executable, '-c', defs_code], cwd=ROOT,
                            env=dict(base, D4R_RR_GFX10='1', D4R_RR_GFX10_INT8='1',
                                     D4R_RR_G10_INT8_WOFOLD='', D4R_RR_G10_INT8_GRP8='dec1_1'),
                            text=True, capture_output=True, check=True).stdout.strip()
        self.assertEqual(d2, 'enc0:0:0,dec0_0:0:0,dec0_1:0:0,dec1_1:0:1')

    def test_tokl_and_enc0_tail_env_gating(self):
        code = ("import sys; sys.path.insert(0, 'engine'); import compile_rr2 as c; "
                "print(','.join(s + ':' + str(int('-DRR_G10_TOKL' in c.gfx11_defs(s))) "
                "for s in ('enc0', 'dec0_0', 'dec0_1', 'dec1_1')))")
        # (the C == 64 / 96 token-lane cores are D4R_RR_G10_TOKLW's: test_toklw_and_pressure_env_gating)
        base = {'PATH': '/usr/bin:/bin', 'D4R_RR_GFX10': '1', 'D4R_RR_GFX10_INT8': '1', 'D4R_RR_G10_TOKLW': ''}
        on = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=base,
                            text=True, capture_output=True, check=True).stdout.strip()
        self.assertEqual(on, 'enc0:1,dec0_0:1,dec0_1:1,dec1_1:0')   # default on for the three C == 32 stages
        off = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                             env=dict(base, D4R_RR_G10_TOKL=''), text=True,
                             capture_output=True, check=True).stdout.strip()
        self.assertEqual(off, 'enc0:0,dec0_0:0,dec0_1:0,dec1_1:0')
        one = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                             env=dict(base, D4R_RR_G10_TOKL='dec0_1'), text=True,
                             capture_output=True, check=True).stdout.strip()
        self.assertEqual(one, 'enc0:0,dec0_0:0,dec0_1:1,dec1_1:0')
        # pair-branch MLP keeps precedence on its stages (token-lane is skipped there)
        pair = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                              env=dict(base, D4R_RR_G10_TOKL='all', D4R_RR_G10_MLP_PAIR='dec0_0'), text=True,
                              capture_output=True, check=True).stdout.strip()
        self.assertEqual(pair, 'enc0:1,dec0_0:0,dec0_1:1,dec1_1:0')
        # int8-only: an exact gfx10 build never gets the token-lane define
        exact = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                               env={'PATH': '/usr/bin:/bin', 'D4R_RR_GFX10': '1', 'D4R_RR_G10_TOKL': 'all'},
                               text=True, capture_output=True, check=True).stdout.strip()
        self.assertEqual(exact, 'enc0:0,dec0_0:0,dec0_1:0,dec1_1:0')

    def test_toklw_and_pressure_env_gating(self):
        code = ("import sys; sys.path.insert(0, 'engine'); import compile_rr2 as c; "
                "f = lambda s: ''.join(k for k, d in (('T', '-DRR_G10_TOKL'), ('q', '-DRR_G10_TOKLW_NOQK'), "
                "('m', '-DRR_G10_TOKLW_NOMLP'), ('O', '-DRR_G10_RV_OPAQUE'), ('F', '-DRR_G10_DFENCE')) "
                "if d in c.gfx11_defs(s)) or '-'; "
                "print(','.join(s + ':' + f(s) for s in ('enc1', 'enc2', 'dec1_0', 'dec2_0', 'dec3_1', 'dec4_1', 'enc4')))")
        base = {'PATH': '/usr/bin:/bin', 'D4R_RR_GFX10': '1', 'D4R_RR_GFX10_INT8': '1'}
        run = lambda env: subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=dict(base, **env), text=True,
                                         capture_output=True, check=True).stdout.strip()
        # defaults: C 64 both token-lane parts, C 96 the MLP only; opaque r / fence per the measured stage lists
        self.assertEqual(run({}), 'enc1:TOF,enc2:TqOF,dec1_0:TOF,dec2_0:TqF,dec3_1:OF,dec4_1:-,enc4:F')
        self.assertEqual(run({'D4R_RR_G10_TOKLW': '', 'D4R_RR_G10_RV_OPAQUE': '', 'D4R_RR_G10_DFENCE': ''}),
                         'enc1:-,enc2:-,dec1_0:-,dec2_0:-,dec3_1:-,dec4_1:-,enc4:-')
        self.assertEqual(run({'D4R_RR_G10_TOKLW': 'enc1:qk dec2_0', 'D4R_RR_G10_RV_OPAQUE': 'all',
                              'D4R_RR_G10_DFENCE': 'dec4_1'}),
                         'enc1:TmO,enc2:O,dec1_0:O,dec2_0:TO,dec3_1:O,dec4_1:OF,enc4:O')
        # the pair-branch MLP keeps its stages; the exact gfx10 build never gets any of these defines
        self.assertEqual(run({'D4R_RR_G10_MLP_PAIR': 'dec1_0'})[:28], 'enc1:TOF,enc2:TqOF,dec1_0:OF')
        exact = subprocess.run([sys.executable, '-c', code], cwd=ROOT, text=True, capture_output=True, check=True,
                               env={'PATH': '/usr/bin:/bin', 'D4R_RR_GFX10': '1', 'D4R_RR_G10_TOKLW': 'all',
                                    'D4R_RR_G10_RV_OPAQUE': 'all', 'D4R_RR_G10_DFENCE': 'all'}).stdout.strip()
        self.assertEqual(exact, 'enc1:-,enc2:-,dec1_0:-,dec2_0:-,dec3_1:-,dec4_1:-,enc4:-')

    def test_mlp_pair_env_gating(self):
        code = ("import sys; sys.path.insert(0, 'engine'); import compile_rr2 as c; "
                "print(','.join(s + ':' + str(int('-DRR_G10_MLP_PAIR' in c.gfx11_defs(s))) "
                "for s in ('dec0_0', 'dec1_1', 'enc1')))")
        base = {'PATH': '/usr/bin:/bin', 'D4R_RR_GFX10': '1', 'D4R_RR_GFX10_INT8': '1'}
        off = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=base,
                             text=True, capture_output=True, check=True).stdout.strip()
        self.assertEqual(off, 'dec0_0:0,dec1_1:0,enc1:0')
        on = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                            env=dict(base, D4R_RR_G10_MLP_PAIR='dec0_0 dec1_1'),
                            text=True, capture_output=True, check=True).stdout.strip()
        self.assertEqual(on, 'dec0_0:1,dec1_1:1,enc1:0')
        phased = subprocess.run([sys.executable, '-c',
                                 "import sys; sys.path.insert(0, 'engine'); import compile_rr2 as c; "
                                 "c.gfx11_defs('enc3')"], cwd=ROOT,
                                env=dict(base, D4R_RR_G10_MLP_PAIR='enc3'),
                                text=True, capture_output=True)
        self.assertNotEqual(phased.returncode, 0)
        self.assertIn('only for stages without phased shaders', phased.stderr)

    def test_opt_in_output_passes_and_native_downsampler(self):
        # G10_INT8 builds post/down unguarded and swaps in the native downsampler, only for the opt-in model.
        code = ("import sys; sys.path.insert(0, 'engine'); import compile_rr2 as c; "
                "print(c.G10_INT8, ','.join(sorted(c.G10_INT8_OUTPUTS)) or '-', "
                "any('-DRR_G10_INT8' in d for d in c.gfx11_defs('dec2_1')), "
                "any('-DRR_G10_INT8' in d for d in c.gfx11_defs('dec1_1')))")
        base = {'PATH': '/usr/bin:/bin'}
        exact = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=dict(base, D4R_RR_GFX10='1'),
                               text=True, capture_output=True, check=True).stdout.split()
        self.assertEqual(exact, ['False', '-', 'False', 'False'])
        opt = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                             env=dict(base, D4R_RR_GFX10='1', D4R_RR_GFX10_INT8='1'),
                             text=True, capture_output=True, check=True).stdout.split()
        self.assertEqual(opt, ['True', 'down,post', 'True', 'True'])
        subset = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                                env=dict(base, D4R_RR_GFX10='1', D4R_RR_GFX10_INT8='1',
                                         D4R_RR_GFX10_INT8_STAGES='dec1_1'),
                                text=True, capture_output=True, check=True).stdout.split()
        self.assertEqual(subset, ['True', 'down,post', 'False', 'True'])
        src = (ROOT / 'engine' / 'compile_rr2.py').read_text()
        self.assertIn("G10_INT8_OUTPUTS = {'post', 'down'} if G10_INT8 else set()", src)
        self.assertIn("int8_out = stage in G10_INT8_OUTPUTS", src)
        self.assertIn("and not UNGUARDED and not int8_out", src)
        self.assertIn("stage == 'down' and (G10_INT8 or NATIVE_DOWN)", src)
        down = (ROOT / 'engine' / 'rr' / 'rr2_down_opt.comp').read_text()
        for token in ('image2D S40', 'ValBuf', 'shared f16vec2 SRG', 'shared f16vec2 HRG'):
            self.assertIn(token, down)
        self.assertIn('PRM32(144)', down)   # tile rectangle clamped to the generated down manifest layout

    def test_q8_shader_present_and_no_binary_data_in_sources(self):
        q8 = (ROOT / 'engine' / 'rr' / 'rr2_q8.comp').read_text()
        self.assertIn('Q8_DOT16', q8)
        self.assertIn('rr_gfx10_int8.glsl', q8)
        self.assertIn('RR2_PHASE == 5', q8)   # phased int8: KIND 2 input pass
        self.assertIn('shared uint SMK[2176]', q8)   # dec0_1 shared-memory alias (+ padded Q5 slices)
        self.assertIn('shared uint SCM[6u * 144u]', q8)   # C == 32 symmetric score reuse (padded row stride)
        # Session 4: shared-memory bank-conflict padding (odd word strides for the 16-row shared tiles).
        for token in ('#define Q8_XS (C / 4 + 1)', '#define Q8_EXS (C + 1)', '#define Q8_XGXS (C / 2 + 1)',
                      '#define Q8_QK_STRIDE 9', '#define Q8_V_STRIDE 17', '#define Q8_FEAT_STRIDE 13',
                      '#define Q8_SCM_STRIDE 9', '#define Q5M(i) SMK[1088u + (i)]',
                      'Q5R(row * 17u + (col >> 1u))', 'Q5M(row * 17u + (col >> 1u))',
                      't * 17u + (inter(16u * m + 8u * hl + uint(i)) >> 1u)',
                      '64u * Q8_XS', 'slot * Q8_XS + 4u * m + 2u * hl'):
            self.assertIn(token, q8)
        # Session 4: KIND 4 embedding compacts the 43 live feature slots into 48 K rows (3 tiles).
        for token in ('uint cws[7];', 'const uint wi = j < 6u ? hp * 6u + j : 12u + hp;',
                      'LDA8(wa, W_Q_EWD0 + QEBRANCH * br, 48u, c, kt)',
                      'LDAS(sa, W_Q_EWD0 + QEBRANCH * br, 48u, c)'):
            self.assertIn(token, q8)
        # Session 4: KIND 2 expansion residual decodes both skip/expansion code words with packed g11_sc4.
        self.assertIn('const uvec2 skv = g11_sc4(sk), ev = g11_sc4(XT8[ei]);', q8)
        self.assertNotIn('e4pair(XT8[ei]', q8)
        # Session 4: C == 32 WO_FOLD is on by default for the int8 path; GRP8 is opt-in.
        self.assertIn("os.environ.get('D4R_RR_G10_INT8_WOFOLD', 'enc0 dec0_0 dec0_1')",
                      (ROOT / 'engine' / 'compile_rr2.py').read_text())
        self.assertIn("os.environ.get('D4R_RR_G10_INT8_WOFOLD', 'enc0 dec0_0 dec0_1')",
                      (ROOT / 'engine' / 'rr' / 'rr2_pack.py').read_text())
        self.assertIn("os.environ.get('D4R_RR_G10_INT8_GRP8', '')",
                      (ROOT / 'engine' / 'compile_rr2.py').read_text())
        self.assertIn("os.environ.get('D4R_RR_G10_INT8_GRP8', '')",
                      (ROOT / 'engine' / 'rr' / 'rr2_pack.py').read_text())
        self.assertIn('Q8_ACC_ADD(AT[c], sum, sa, p_eff)', q8)
        self.assertIn('RR_G10_WO_FOLD', q8)
        # Session 5: bit-identical enc0 gather record compaction (14 words per token, raw words 14/15 dropped) and
        # the opt-in paired-branch MLP (D4R_RR_G10_MLP_PAIR).
        for token in ('#ifdef RR2_XF14', 'XF_SRC[XF_AT + slot * 14u + wi]', 'XF_SRC[XF_AT + slot * 16u + wi]',
                      '#elif RR2_PHASE == 0 && defined(RR_G10_MLP_PAIR)', 'W_Q_WUP0',
                      'Q8_DOT16(sum, wa, HbP[kt])', 'Q8_MAX' if False else 'q8_pack4_f16(packFloat2x16(hfP[pb][c][0])'):
            self.assertIn(token, q8)
        gen = (ROOT / 'engine' / 'rr' / 'gen_rr2_enc0.py').read_text()
        for token in ('xt_words = 14 if compact else 16', "compact = block_arg == 'rr2_q8.comp'",
                      "('#define RR2_XF14 1\\n' if compact else '')"):
            self.assertIn(token, gen)
        for fn in (ROOT / 'engine' / 'compile_rr2.py', ROOT / 'engine' / 'rr' / 'rr2_pack.py'):
            self.assertIn("os.environ.get('D4R_RR_G10_MLP_PAIR', '')", fn.read_text())
        self.assertIn("D4R_RR_G10_MLP_PAIR is only for stages without phased shaders",
                      (ROOT / 'engine' / 'compile_rr2.py').read_text())
        glsl = (ROOT / 'engine' / 'rr' / 'rr_gfx10_int8.glsl').read_text()
        for token in ('RR_G10_GRP8', 'Q8_DEQ_INIT', 'Q8_DEQ_TERM', 'Q8_ADD_F32_R', 'q8_acc_fma',
                      '#define Q8_MAX_VAL 448.0',
                      'f16vec2 q8_sat2(', 'uint q8_pack4_f16_sat(', 'void q8_sat_hac('):
            self.assertIn(token, glsl)
        # Saturation clamps operands/scale maxima to exact's +-448 FP8 range; the common path is guarded by a
        # subgroup-uniform check and the saturating clamp runs only on the rare out-of-range path.
        self.assertIn('GL_KHR_shader_subgroup_vote : require', q8)
        for token in ('subgroupAny(sat_mf)', 'subgroupAny(sat_mx)', 'subgroupAny(sat_x)',
                      'subgroupAny(sat_q)', 'subgroupAny(sat_v)', 'subgroupAny(sat_r)'):
            self.assertIn(token, q8)
        self.assertGreaterEqual(q8.count('subgroupAny(sat_h)'), 4)   # KIND4/pair/MLP/TOKL hidden sites
        self.assertIn('q8_pack4_f16_sat(', q8)
        # Session 6: token-lane / scalar-SGPR-weight DP4A MLP core (RR_G10_TOKL) for the C == 32 stages, and the
        # enc0 translated tail split over two of the four block waves (D4R_RR2_ENC0_TAIL_WAVES).
        for token in ('RR_G10_TOKL', 'buffer W32U', '#if defined(RR_TOKL)', 'dotPacked4x8EXT(int(q_.x), int(arm[',
                      'KV(576u + tl_hh * 64u + tok_tl)', 'q8_f16max_word(packFloat2x16(hv2[k]), lbits)',
                      'Token-lane / scalar-SGPR-weight KIND4 embedding branches', 'Token-lane / scalar-SGPR-weight QK projection',
                      'SCM[576u + tl_hh * 64u + tok_tl]', 'SCM[544u + tl_hh * 64u + tok_tl]',
                      '#elif RR2_PHASE == 0 && defined(RR_G10_MLP_PAIR)'):
            self.assertIn(token, q8)
        for token in ("os.environ.get('D4R_RR_G10_TOKL', 'enc0 dec0_0 dec0_1')", "D4R_RR2_ENC0_TAIL_WAVES", "['--tail-waves', G10_ENC0_TAIL_WAVES]"):
            self.assertIn(token, (ROOT / 'engine' / 'compile_rr2.py').read_text())
        for token in ('TW = int(sys.argv[sys.argv.index(\'--tail-waves\') + 1]) if \'--tail-waves\' in sys.argv else 1',
                      'gl_SubgroupID < {TW}u && gl_WorkGroupID.x < rr2_gx'):
            self.assertIn(token, gen)
        self.assertEqual(q8.count('Q8_ACT(hv_, '), 8)    # act formula: phased/single/pair, token-lane MLP (C 32, C 64/96, MLPSPLIT, OPT_MLP) + enc0 embedding
        self.assertIn('#define Q8_ACT(d, x) precise f16vec2 h_ = x;', (ROOT / 'engine' / 'rr' / 'rr_gfx10_int8.glsl').read_text())
        # Session 7: C 64 / 96 token-lane cores, opaque packed r / x, the down-projection fence
        for token in ('#define RR_TOKLW_QK 1', '#define RR_TOKLW_MLP 1', 'shared uint TLX[128];',
                      'TLX[tl_hh * 64u + tok_tl] = packFloat2x16(hmx);', 'float MLt[C / 2u];',
                      'Q8_ACC_SET(ML[NOB + p], i, uintBitsToFloat(XT8[(8u * hl + uint(i)) * 66u + tok_cur]))',
                      '#define RV_PACK_OPAQUE ^ rvz_', '#define XR_PACK_OPAQUE ^ xrz_',
                      'if (c == 0u) subgroupBarrier();'):
            self.assertIn(token, q8)
        # Session 8: QK16 low-rank Wqk, packed binary16 AT/ML sums (ACC16) and branch-split C32 MLP (MLPSPLIT)
        for token in ('#ifdef RR_G10_ACC16', 'struct G10P8', '#define Q8ACC G10P8', '#define Q8_ACC_SET',
                      '#define Q8_ACC_GET', '#define Q8_ACC_ADD_P', 'Q8_ACC_ADD(AT[m], sum, sa, osc)',
                      'Q8_ACC_ADD(ML[m], sum, sa, hsc)', '#ifdef RR_G10_QK16', '#define Q8_QKT 1u',
                      'if (tl_hh == 0u)', '#elif defined(RR_TOKL) && defined(RR_G10_MLPSPLIT)'):
            self.assertIn(token, q8)
        self.assertIn('float16_t q8_acc_fma(float a, float b, float16_t c)', glsl)
        pack_src = (ROOT / 'engine' / 'rr' / 'rr2_pack.py').read_text()
        self.assertIn("os.environ.get('D4R_RR_G10_QK16', '')", pack_src)
        self.assertIn('def qk_low_rank(dll, stage, r=16):', pack_src)
        comp_src = (ROOT / 'engine' / 'compile_rr2.py').read_text()
        for token in ("os.environ.get('D4R_RR_G10_QK16', '')",
                      "os.environ.get('D4R_RR_G10_ACC16', '')",
                      "os.environ.get('D4R_RR_G10_MLPSPLIT', '')",
                      "(['-DRR_G10_QK16'] if int8_on and stage in G10_QK16 else [])",
                      "(['-DRR_G10_ACC16'] if int8_on and stage in G10_ACC16 else [])",
                      "(['-DRR_G10_MLPSPLIT'] if int8_on and stage in G10_MLPSPLIT else [])"):
            self.assertIn(token, comp_src)
        # Session 9 prune/HSTAT calibration support is intentionally omitted (not source-reproducible)
        self.assertFalse((ROOT / 'engine' / 'rr' / 's9').exists())
        for rel in ('engine/compile_rr2.py', 'engine/rr/rr2_pack.py', 'engine/rr/rr2_q8.comp',
                    'engine/rr/rr_gfx10_int8.glsl'):
            src = (ROOT / rel).read_text()
            for token in ('RR_NH_RUN', 'RR_NB_RUN', 'RR_G10_HSTAT', 'S9_STUB', 'D4R_RR_G10_PRUNE',
                          'g10_prune_defs', 'prune_env', 'hstat_tables'):
                self.assertNotIn(token, src, f'{rel}: {token}')
        self.assertEqual(q8.count('RV_PACK_OPAQUE;'), 3)
        self.assertNotIn('g11_wid2', q8)   # direct int8 quantisation (no intermediate e4m3 rounding)
        # Session 3: packed cubic mask keeps both f16 halves' low 10 bits (bits 5..14) in one packed operation.
        self.assertIn('(packFloat2x16(u_) & 0x03ff03ffu) << 5u', q8)
        self.assertNotIn('uint16BitsToFloat16(uint16_t((uint(float16BitsToUint16(u_.x)) << 5u)', q8)
        # Session 3: merge computes each CM tile once (guard instead of clamping duplicate waves onto the last tile).
        self.assertEqual(q8.count('if (m < CM / 16u) {'), 5)
        self.assertNotIn('min(wv + 4u * j, CM / 16u - 1u)', q8)
        # Session 3: exact two-feature guide head (Q8G2) replaces the full 8-element RAC/HAC guide product.
        for token in ('Q8G2 hv;', 'BV(BH, 2u * hl)', 'LDAG(a0, W_WH, C, 0u, kt)', 'q8_g2_k32b(', 'q8_g2_k32bf(',
                      'subgroupShuffleXor(packFloat2x16(hvH2), 16u)',
                      'sig(hvHo2.y)', 'HD[RR2_WIN * 256u + t * 4u + 2u] = hvHo2.x;'):
            self.assertIn(token, q8)
        self.assertNotIn('K32BF(hvH, hv,', q8)
        for p in (ROOT / 'engine' / 'rr').glob('rr_gfx10_int8.glsl'):
            txt = p.read_text()
            self.assertIn('dotPacked4x8EXT', txt)
            self.assertIn('q8_pack4_codep', txt)
            self.assertIn('12582912.0', txt)   # 1.5 * 2^23 signed round-to-nearest bitcast packing
            self.assertIn('floatBitsToUint', txt)
            for token in ('struct Q8G2', 'uint q8_grow(uint l) { return 2u * (l >> 4u) + (l & 1u); }',
                          '#define LDAG(', 'Q8G2 q8_g2_mma(', 'Q8G2 q8_g2_k32b(', 'f16vec2 q8_g2_k32bf('):
                self.assertIn(token, txt)
        # no generated model/NVIDIA-derived binaries in shareable source
        for p in (ROOT / 'engine' / 'rr' / 'rr2_q8.comp', ROOT / 'engine' / 'rr' / 'rr_gfx10_int8.glsl',
                  ROOT / 'engine' / 'rr' / 'rr2_down_opt.comp'):
            raw = p.read_bytes()
            self.assertFalse(any(b > 127 for b in raw[:4096]))


if __name__ == '__main__':
    unittest.main()
