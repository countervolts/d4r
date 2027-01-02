"""Preset isolation, invalid-setting rejection, and environment precedence."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from platform_support import WINDOWS, bash

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "scripts" / "d4r_config.py"
RR_VARIABLES = ("D4R_RR_ENABLE", "D4R_RR_PRESET", "D4R_RR_BACKEND", "D4R_FSR_RR_DLL", "D4R_FSR_RR_STABILITY_BIAS",
                "D4R_FSR_RR_DETAIL", "D4R_RR_SPEED")


def run_config(text, **overrides):
    """Runs d4r_config.py over `text`; returns (exit code, exports of interest).

    d4r_config.py also emits its own defaults for unrelated variables, so the result is
    filtered to the Ray Reconstruction and Super Sampling preset variables - the ones whose
    independence from each other is under test here.
    """
    with tempfile.TemporaryDirectory() as directory:
        ini = Path(directory) / "d4r.ini"
        ini.write_text(text)
        env = dict(os.environ)
        for name in RR_VARIABLES + ("D4R_DLSS_PRESET",):
            env.pop(name, None)
        env.update(overrides)
        result = subprocess.run(["python3", str(CONFIG), "--config", str(ini)], env=env,
                                capture_output=True, text=True)
    interesting = set(RR_VARIABLES) | {"D4R_DLSS_PRESET"}
    decided = {}
    for line in result.stdout.splitlines():
        if line.startswith("export "):
            key, _, value = line[len("export "):].partition("=")
            if key in interesting:
                decided[key] = value
    return result.returncode, decided


class RayReconstructionConfigTests(unittest.TestCase):
    def test_rr_and_super_sampling_presets_do_not_collide(self):
        code, decided = run_config("[RayReconstruction]\nEnable = true\nModel = E\n[DLSS]\nModel = K\n")
        self.assertEqual(code, 0)
        self.assertEqual(decided["D4R_RR_ENABLE"], "1")
        self.assertEqual(decided["D4R_RR_PRESET"], "5")     # Ray Reconstruction preset E
        self.assertEqual(decided["D4R_DLSS_PRESET"], "11")  # Super Sampling preset K

    def test_dlss_45_ray_reconstruction_is_model_f(self):
        code, decided = run_config("[RayReconstruction]\nEnable = true\nModel = F\n")
        self.assertEqual(code, 0)
        self.assertEqual(decided["D4R_RR_PRESET"], "6")     # preset F: nvngx_dlssd.dll 310.9 or later

    def test_invalid_rr_settings_are_rejected_rather_than_guessed(self):
        for text in ("[RayReconstruction]\nModel = G\n",
                     "[RayReconstruction]\nModel = K\n",
                     "[RayReconstruction]\nEnable = maybe\n"):
            with self.subTest(ini=text):
                code, decided = run_config(text)
                self.assertNotEqual(code, 0, f"accepted {text!r} as {decided}")
                for name in RR_VARIABLES:
                    self.assertNotIn(name, decided)

    def test_environment_wins_over_the_ini(self):
        # An explicitly exported variable is the user's decision and must survive.
        code, decided = run_config("[RayReconstruction]\nEnable = true\nModel = E\n",
                                   D4R_RR_ENABLE="0", D4R_RR_PRESET="4")
        self.assertEqual(code, 0)
        self.assertNotIn("D4R_RR_ENABLE", decided)
        self.assertNotIn("D4R_RR_PRESET", decided)


class RayReconstructionBackendTests(unittest.TestCase):
    """[RayReconstruction] Backend picks the denoiser; it never changes the DLSS presets."""

    def test_default_leaves_dlss_in_place(self):
        code, decided = run_config("[RayReconstruction]\nEnable = true\n")
        self.assertEqual(code, 0)
        self.assertNotIn("D4R_RR_BACKEND", decided)  # the shim's default is dlss

    def test_backends_are_exported_and_independent_of_presets(self):
        for backend in ("dlss", "fsr", "FSR"):
            with self.subTest(backend=backend):
                code, decided = run_config(f"[RayReconstruction]\nBackend = {backend}\nModel = E\n[DLSS]\nModel = K\n")
                self.assertEqual(code, 0)
                self.assertEqual(decided["D4R_RR_BACKEND"], backend.lower())
                self.assertEqual(decided["D4R_RR_PRESET"], "5")
                self.assertEqual(decided["D4R_DLSS_PRESET"], "11")

    def test_unknown_backend_is_rejected(self):
        for value in ("amd", "fsr4", "native", "temporal"):
            with self.subTest(value=value):
                code, decided = run_config(f"[RayReconstruction]\nBackend = {value}\n")
                self.assertNotEqual(code, 0)
                self.assertNotIn("D4R_RR_BACKEND", decided)

    def test_denoiser_path_and_environment_precedence(self):
        code, decided = run_config("[RayReconstruction]\nBackend = fsr\nFsrDenoiser = /opt/amd/denoiser.dll\n")
        self.assertEqual(code, 0)
        self.assertEqual(decided["D4R_FSR_RR_DLL"], "/opt/amd/denoiser.dll")
        code, decided = run_config("[RayReconstruction]\nBackend = fsr\n", D4R_RR_BACKEND="dlss")
        self.assertEqual(code, 0)
        self.assertNotIn("D4R_RR_BACKEND", decided)

    def test_templates_keep_dlss_as_the_default(self):
        import configparser
        for name in ("config/d4r.ini.default", "packaging/d4r.ini"):
            ini = configparser.ConfigParser(inline_comment_prefixes=(";",))
            ini.read(ROOT / name)
            self.assertEqual(ini.get("RayReconstruction", "Backend"), "dlss", name)
            self.assertEqual(ini.get("RayReconstruction", "FsrDenoiser"), "auto", name)
            self.assertEqual(ini.get("RayReconstruction", "FsrStabilityBias"), "auto", name)
            self.assertEqual(ini.get("RayReconstruction", "FsrDetail"), "0", name)

    def test_fsr_tuning_keys(self):
        code, decided = run_config("[RayReconstruction]\nBackend = fsr\nFsrStabilityBias = auto\nFsrDetail = 0.25\n")
        self.assertEqual(code, 0)
        self.assertNotIn("D4R_FSR_RR_STABILITY_BIAS", decided)  # auto: AMD's own default
        self.assertEqual(decided["D4R_FSR_RR_DETAIL"], "0.25")
        code, decided = run_config("[RayReconstruction]\nFsrStabilityBias = 0\n")
        self.assertEqual(code, 0)
        self.assertEqual(decided["D4R_FSR_RR_STABILITY_BIAS"], "0")
        for text in ("FsrStabilityBias = -1", "FsrStabilityBias = low", "FsrDetail = 1.5", "FsrDetail = x"):
            with self.subTest(text=text):
                code, _ = run_config(f"[RayReconstruction]\n{text}\n")
                self.assertNotEqual(code, 0)
        code, decided = run_config("[RayReconstruction]\nFsrStabilityBias = 0\n", D4R_FSR_RR_STABILITY_BIAS="1")
        self.assertEqual(code, 0)
        self.assertNotIn("D4R_FSR_RR_STABILITY_BIAS", decided)

class RayReconstructionSpeedTests(unittest.TestCase):
    """[RayReconstruction] Speed picks the exact or fast model; exact stays the default."""

    def test_default_is_exact(self):
        code, decided = run_config("[RayReconstruction]\nEnable = true\n")
        self.assertEqual(code, 0)
        self.assertNotIn("D4R_RR_SPEED", decided)   # the shim's default: the exact model

    def test_speeds_are_exported(self):
        for value, want in (("exact", "exact"), ("fast", "fast"), ("Fastest", "fast"), ("ultra", "fast")):
            with self.subTest(value=value):
                code, decided = run_config(f"[RayReconstruction]\nSpeed = {value}\nModel = F\n")
                self.assertEqual(code, 0)
                self.assertEqual(decided["D4R_RR_SPEED"], want)
                self.assertEqual(decided["D4R_RR_PRESET"], "6")

    def test_unknown_speed_is_rejected(self):
        for value in ("faster", "turbo", "1"):
            with self.subTest(value=value):
                code, decided = run_config(f"[RayReconstruction]\nSpeed = {value}\n")
                self.assertNotEqual(code, 0)
                self.assertNotIn("D4R_RR_SPEED", decided)

    def test_rdna2_fast_model_is_packaged_built_and_selected_by_gpu_arithmetic(self):
        builder = (ROOT / "packaging/build_engine_models.sh").read_text()
        self.assertIn('RR_F_GFX10_FLAGS=(', builder)
        self.assertIn('RR_F_GFX10_FAST_FLAGS=(', builder)
        self.assertIn('D4R_RR_GFX10_INT8=0', builder)
        self.assertIn('D4R_RR_GFX10_INT8=1', builder)
        self.assertIn('D4R_RR_G10_QK16="enc0 dec0_0 dec0_1"', builder)
        self.assertIn('D4R_RR_G10_ACC16="enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1"', builder)
        self.assertRegex(builder, r"env \"\$\{RR_ENV_CLEAR\[@\]\}\" \"\$\{RR_F_GFX10_FAST_FLAGS\[@\]\}\" python3 \"\$KIT/engine/compile_rr2\.py\"[^\n]*rr-f-gfx10-fast")
        self.assertRegex(builder, r"place rr-f-gfx10-fast [^\n]*rr-f-gfx10-fast")
        # No host-dependent post-processing (the model is the compiler's output); no prune/calibration data.
        self.assertNotIn('for stage in enc0 enc0g; do', builder)
        self.assertNotIn('"$opt" -O', builder)
        self.assertNotIn('D4R_SPIRV_OPT:-', builder)
        self.assertNotIn('shutil.which(\'spirv-opt\')', builder)
        self.assertNotIn('D4R_RR_G10_PRUNE', builder)
        self.assertNotIn('HSTAT', builder)
        for path in ("install.sh", "packaging/model_tools.py", "scripts/d4r_config.py",
                     "tools/d4r_nvngx_shim_config.cpp"):
            self.assertIn("rr-f-gfx10-fast", (ROOT / path).read_text(), path)
        shim = (ROOT / "tools/d4r_nvngx_shim_native.cpp").read_text()
        self.assertIn("d4r_rr_model_folder(slot, g_vk.matrixF16, g_vk.float8)", shim)


class ModelBuildEnvironmentTests(unittest.TestCase):
    """The engine model builder must not let inherited developer/compiler switches change a model."""

    @staticmethod
    def builder_block():
        builder = (ROOT / "packaging/build_engine_models.sh").read_text()
        start = builder.index('# BEGIN RR build environment')
        end = builder.index('# END RR build environment') + len('# END RR build environment')
        return builder[start:end]

    def probe(self, flags_name, environment, args=()):
        block = self.builder_block()
        probe = (
            "import json, os, sys\n"
            "sys.path.insert(0, 'engine')\n"
            "import compile_rr2 as c\n"
            "stages = ('enc0', 'dec0_0', 'dec0_1', 'enc3', 'enc4', 'dec4_0', 'dec1_1', 'dec2_1')\n"
            "print(json.dumps({\n"
            "  'GFX10': c.GFX10, 'GFX11': c.GFX11, 'ULTRA': c.ULTRA, 'RELAXED': c.RELAXED,\n"
            "  'POOLED': c.POOLED, 'UNGUARDED': c.UNGUARDED,\n"
            "  'G10_RELAX_LEVEL': c.G10_RELAX_LEVEL, 'G10_DP4A': c.G10_DP4A, 'G10_INT8': c.G10_INT8,\n"
            "  'INT8_STAGES': sorted(c.G10_INT8_STAGES), 'PACK': sorted(c.G10_PACK),\n"
            "  'QK16': sorted(c.G10_QK16), 'ACC16': sorted(c.G10_ACC16),\n"
            "  'MLPSPLIT': sorted(c.G10_MLPSPLIT), 'TOKL': sorted(c.G10_TOKL),\n"
            "  'TOKLW': {k: sorted(v) for k, v in c.G10_TOKLW.items()},\n"
            "  'ENC0_TAIL': c.G10_ENC0_TAIL_WAVES, 'PHASED': c.PHASED,\n"
            "  'DEFS': {s: c.gfx11_defs(s) for s in stages},\n"
            "  'M_EXACT': os.environ.get('M_EXACT'),\n"
            "  'ENV': {k: os.environ.get(k) for k in (\n"
            "    'D4R_RR_GFX10', 'D4R_RR_GFX11', 'D4R_RR_ULTRA', 'D4R_RR_RELAXED',\n"
            "    'D4R_RR_GFX10_RELAXED', 'D4R_RR_GFX10_DP4A', 'D4R_RR_GFX10_INT8',\n"
            "    'D4R_RR_GFX10_INT8_STAGES', 'D4R_RR_G10_QK16', 'D4R_RR_G10_ACC16',\n"
            "    'D4R_RR_G10_MLPSPLIT', 'D4R_RR_G10_PACK', 'D4R_RR_G10_TOKL',\n"
            "    'D4R_RR_G10_RV_OPAQUE', 'D4R_RR_G10_DFENCE', 'D4R_RR_G10_WIDE_XT',\n"
            "    'D4R_RR2_QK16', 'D4R_RR2_BANDS', 'D4R_RR2_PHASES', 'D4R_RR2_PHASED',\n"
            "    'D4R_RR2_POOLED', 'D4R_RR2_UNGUARDED', 'D4R_RR2_SPLIT', 'D4R_RR_MIX',\n"
            "    'D4R_RR_FUSE', 'D4R_PTX2RR_NO_PAIR', 'D4R_SPIRV_OPT')}}))\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            script = Path(temporary) / 'probe.py'
            script.write_text(probe)
            setup = f'set -- {" ".join(shlex.quote(a) for a in args)}\n'
            command = (setup + block + chr(10) + 'env "${RR_ENV_CLEAR[@]}" "${' + flags_name + '[@]}" python3 '
                       + shlex.quote(str(script)) + chr(10))
            result = subprocess.run(bash("-c", command), cwd=ROOT, env=environment,
                                    capture_output=True, text=True, check=True)
        import json
        return json.loads(result.stdout)

    def recipe_probe(self, args, array_name, environment):
        """Runs the builder's environment block + option parsing, then reports the env one recipe receives."""
        block = self.builder_block()
        code = (
            "import json, os\n"
            "keys = ('D4R_RR_RELAXED', 'D4R_RR2_POOLED', 'D4R_RR2_UNGUARDED', 'D4R_RR_GFX10',\n"
            "        'D4R_RR_GFX11', 'D4R_RR_ULTRA', 'D4R_RR_GFX10_INT8', 'D4R_RR_MIX', 'D4R_RR_FUSE',\n"
            "        'M_EXACT', 'D4R_SPIRV_OPT', 'D4R_RR_POST_3_2')\n"
            "print(json.dumps({k: os.environ.get(k) for k in keys}, sort_keys=True))\n"
        )
        setup = f'set -- {" ".join(shlex.quote(a) for a in args)}\n'
        command = (setup + block + chr(10)
                   + 'env "${RR_ENV_CLEAR[@]}" "${' + array_name + '[@]}" python3 -c ' + shlex.quote(code) + chr(10))
        result = subprocess.run(bash("-c", command), cwd=ROOT, env=environment,
                                capture_output=True, text=True, check=True)
        import json
        return json.loads(result.stdout)

    @staticmethod
    def hostile_environment():
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("D4R_RR", "D4R_RR2", "D4R_PTX2RR", "K_", "M_"))}
        env.update({
            "D4R_RR_GFX10": "1", "D4R_RR_GFX11": "1", "D4R_RR_ULTRA": "1",
            "D4R_RR_RELAXED": "2", "D4R_RR_GFX10_RELAXED": "2", "D4R_RR_GFX10_DP4A": "1",
            "D4R_RR_GFX10_INT8": "1", "D4R_RR_GFX10_INT8_STAGES": "dec1_1",
            "D4R_RR_G10_QK16": "all", "D4R_RR_G10_ACC16": "all", "D4R_RR_G10_MLPSPLIT": "all",
            "D4R_RR_G10_PACK": "all", "D4R_RR_G10_TOKL": "", "D4R_RR_G10_TOKLW": "",
            "D4R_RR_G10_RV_OPAQUE": "all", "D4R_RR_G10_DFENCE": "all",
            "D4R_RR_G10_INT8_WOFOLD": "", "D4R_RR_G10_INT8_GRP8": "all",
            "D4R_RR_G10_WIDE_XT": "", "D4R_RR_G10_WIDE_KVS": "",
            "D4R_RR_G11_KPAD": "3", "D4R_RR_G11_VPAD": "4", "D4R_RR_G11_QKV_ROLLED": "1",
            "D4R_RR2_QK16": "all", "D4R_RR2_QKTRI": "all", "D4R_RR2_VO": "all", "D4R_RR2_MLPK": "dec0_0:64",
            "D4R_RR2_MLPCAL": "/nonexistent", "D4R_RR2_HEADS": "dec0_0:0",
            "D4R_RR2_HEADCAL": "/nonexistent", "D4R_RR2_XF12": "0", "D4R_RR2_BANDS": "0",
            "D4R_RR2_BANDS_N": "9", "D4R_RR2_BLOCK_DIR": "/nonexistent", "D4R_RR2_PHASES": "0",
            "D4R_RR2_PHASED": "", "D4R_RR2_TAIL_WAVES": "1", "D4R_RR2_ENC0_TAIL_WAVES": "1",
            "D4R_RR2_GROUP": "4", "D4R_RR2_POOLED": "rgba32f", "D4R_RR2_UNGUARDED": "1",
            "D4R_RR2_SPLIT": "0", "D4R_RR2_WPOS": "1", "D4R_RR2_WU": "1",
            "D4R_RR_FUSE": "1", "D4R_RR_MIX": "1", "D4R_RR_POST_3_2": "1",
            "D4R_RR_LLPC_SAT": "1", "D4R_RR_ANY_KERNELS": "1", "D4R_PTX2RR_NO_PAIR": "1",
            "D4R_SPIRV_OPT": "/nonexistent/spirv-opt",
        })
        return env

    def test_default_recipes_keep_relaxed_arithmetic_and_clear_hostile_env(self):
        hostile = self.hostile_environment()
        de = self.recipe_probe([], "RR_DE_ARITH", hostile)
        self.assertEqual(de["D4R_RR_RELAXED"], "3")
        self.assertIsNone(de["D4R_RR2_POOLED"])
        self.assertIsNone(de["M_EXACT"])
        fp8 = self.recipe_probe([], "RR_F_FP8_FLAGS", hostile)
        self.assertEqual(fp8["D4R_RR_RELAXED"], "3")
        self.assertIsNone(fp8["D4R_RR2_POOLED"])
        self.assertIsNone(fp8["D4R_RR2_UNGUARDED"])
        self.assertEqual(fp8["D4R_RR_FUSE"], "0")
        self.assertEqual(fp8["D4R_RR_MIX"], "0")
        self.assertIsNone(fp8["D4R_SPIRV_OPT"])
        parsed = self.probe("RR_F_FP8_FLAGS", hostile)
        self.assertEqual(parsed["RELAXED"], 3)
        self.assertFalse(parsed["GFX10"])
        self.assertFalse(parsed["GFX11"])
        self.assertEqual(parsed["POOLED"], "rgb10_a2")
        self.assertTrue(parsed["UNGUARDED"])
        self.assertIsNone(parsed["M_EXACT"])

    def test_every_preset_f_model_has_the_filter_below_4_over_3(self):
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("D4R_RR", "D4R_PTX2RR"))}
        for recipe in ("FP8", "GFX11", "GFX10", "FAST", "GFX11_FAST", "GFX10_FAST"):
            with self.subTest(recipe):
                self.assertEqual(self.recipe_probe([], f"RR_F_{recipe}_FLAGS", clean)["D4R_RR_POST_3_2"], "1")

    def test_exact_option_selects_exact_rr_arithmetic_and_ignores_hostile_env(self):
        for environment in (
                {k: v for k, v in os.environ.items()
                 if not k.startswith(("D4R_RR", "D4R_RR2", "D4R_PTX2RR", "K_", "M_"))},
                self.hostile_environment()):
            with self.subTest(hostile=bool(environment.get("D4R_RR_GFX10"))):
                de = self.recipe_probe(["--exact"], "RR_DE_ARITH", environment)
                self.assertEqual(de["D4R_RR_RELAXED"], "0")
                self.assertEqual(de["D4R_RR2_POOLED"], "rgba32f")
                self.assertEqual(de["M_EXACT"], "1")
                self.assertIsNone(de["D4R_RR_MIX"])
                self.assertIsNone(de["D4R_SPIRV_OPT"])
                fp8 = self.recipe_probe(["--exact"], "RR_F_FP8_FLAGS", environment)
                self.assertEqual(fp8["D4R_RR_RELAXED"], "0")
                self.assertEqual(fp8["D4R_RR2_POOLED"], "rgba32f")
                self.assertIsNone(fp8["D4R_RR2_UNGUARDED"])
                self.assertEqual(fp8["D4R_RR_GFX10"], "0")
                self.assertEqual(fp8["D4R_RR_GFX11"], "0")
                self.assertEqual(fp8["D4R_RR_ULTRA"], "0")
                self.assertEqual(fp8["D4R_RR_GFX10_INT8"], "0")
                self.assertEqual(fp8["D4R_RR_MIX"], "0")
                self.assertEqual(fp8["D4R_RR_FUSE"], "0")
                self.assertEqual(fp8["M_EXACT"], "1")
                parsed = self.probe("RR_F_FP8_FLAGS", environment, args=("--exact",))
                self.assertEqual(parsed["RELAXED"], 0)
                self.assertEqual(parsed["POOLED"], "rgba32f")
                self.assertFalse(parsed["UNGUARDED"])
                self.assertFalse(parsed["GFX10"])
                self.assertFalse(parsed["GFX11"])
                self.assertFalse(parsed["ULTRA"])
                self.assertFalse(parsed["G10_INT8"])
                self.assertEqual(parsed["M_EXACT"], "1")
                all_defs = " ".join(" ".join(v) for v in parsed["DEFS"].values())
                for flag in ("-DRR_NATIVE", "-DRR_RELAXED=", "-DRR_FUSE"):
                    self.assertNotIn(flag, all_defs)

    def test_exact_option_leaves_fixed_and_fast_recipes_unchanged(self):
        hostile = self.hostile_environment()
        for flags_name in ("RR_F_GFX11_FLAGS", "RR_F_GFX10_FLAGS", "RR_F_FAST_FLAGS",
                           "RR_F_GFX11_FAST_FLAGS", "RR_F_GFX10_FAST_FLAGS"):
            with self.subTest(recipe=flags_name):
                default = self.probe(flags_name, hostile)
                exact = self.probe(flags_name, hostile, args=("--exact",))
                self.assertEqual(default.pop("M_EXACT"), None)
                self.assertEqual(exact.pop("M_EXACT"), "1")
                self.assertEqual(default, exact)
        gfx10 = self.probe("RR_F_GFX10_FLAGS", hostile)
        self.assertTrue(gfx10["GFX10"])
        self.assertEqual(gfx10["RELAXED"], 0)
        self.assertFalse(gfx10["G10_INT8"])
        fast = self.probe("RR_F_GFX10_FAST_FLAGS", hostile)
        self.assertTrue(fast["GFX10"])
        self.assertEqual(fast["RELAXED"], 0)
        self.assertTrue(fast["G10_INT8"])
        self.assertEqual(fast["QK16"], sorted(["enc0", "dec0_0", "dec0_1"]))
        self.assertEqual(fast["ACC16"], sorted(
            ["enc3", "enc4", "enc5", "dec4_0", "dec4_1", "dec3_0", "dec3_1"]))
        self.assertEqual(fast["ENV"]["D4R_RR2_POOLED"], "rgb10_a2")
        self.assertEqual(fast["ENV"]["D4R_RR2_UNGUARDED"], "0")
        self.assertEqual(fast["ENV"]["D4R_RR_G10_TOKL"], "enc0 dec0_0 dec0_1")
        gfx11_fast = self.probe("RR_F_GFX11_FAST_FLAGS", hostile)
        self.assertTrue(gfx11_fast["GFX11"])
        self.assertTrue(gfx11_fast["ULTRA"])
        self.assertEqual(gfx11_fast["RELAXED"], 2)

    def test_rdna4_fast_recipe_uses_the_fp8_fast_profile_only(self):
        result = self.probe("RR_F_FAST_FLAGS", self.hostile_environment())
        self.assertFalse(result["GFX10"])
        self.assertFalse(result["GFX11"])
        self.assertFalse(result["ULTRA"])   # ULTRA names the RDNA3 build
        self.assertEqual(result["RELAXED"], 3)
        levers = ("-DRR2_QK16", "-DRR2_VO", "-DRR2_CUBIC_ALU", "-DRR2_NO_SOFTMAX_DIV")
        for lever in levers[:2]:
            self.assertEqual({s for s, defs in result["DEFS"].items() if lever in defs},
                             {"enc0", "dec0_0", "dec0_1"}, lever)
        for lever in levers[2:]:
            self.assertIn(lever, result["DEFS"]["enc3"])
        # on Linux the standard model shares the rank-16 QK and the folded projections (compile_rr2.py FOLD), an --exact one nothing
        standard = self.probe("RR_F_FP8_FLAGS", self.hostile_environment())
        for lever in levers[:2]:
            self.assertEqual({s for s, defs in standard["DEFS"].items() if lever in defs},
                             set() if WINDOWS else {"enc0", "dec0_0", "dec0_1"}, lever)
        exact = self.probe("RR_F_FP8_FLAGS", self.hostile_environment(), args=("--exact",))
        for result, absent in ((standard, levers[2:]), (exact, levers)):
            for stage, defs in result["DEFS"].items():
                for lever in absent:
                    self.assertNotIn(lever, defs, stage)

    def test_rdna3_fast_recipe_keeps_every_query_dimension(self):
        for name, value in ((None, None), ("D4R_RR2_QKTRI", "all")):
            fast = self.probe("RR_F_GFX11_FAST_FLAGS", {**self.hostile_environment(), **({name: value} if name else {})})
            for stage, defs in fast["DEFS"].items():
                self.assertNotIn("-DRR2_QK16", defs, stage)   # rank 16 drops part of the scores
                self.assertIn("-DRR2_QKTRI", defs, stage)     # the rotation keeps them
        for recipe in ("RR_F_GFX11_FLAGS", "RR_F_FP8_FLAGS", "RR_F_FAST_FLAGS", "RR_F_GFX10_FLAGS", "RR_F_GFX10_FAST_FLAGS"):
            for stage, defs in self.probe(recipe, self.hostile_environment())["DEFS"].items():
                self.assertNotIn("-DRR2_QKTRI", defs, f"{recipe} {stage}")

    def test_rotated_query_weights_give_the_same_scores(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy is not installed")
        code = ("import sys; sys.path.insert(0, 'engine/rr')\n"
                "import numpy as np\n"
                "from rr2_pack import qk_triangular\n"
                "rng = np.random.default_rng(1)\n"
                "for c in (32, 64, 96, 128, 160):\n"
                "    w, x = rng.normal(size=(c, 32)), rng.normal(size=(64, c))\n"
                "    t = qk_triangular(w.copy())\n"
                "    assert not t[:16, 16:].any() and t[16:, 16:].any()\n"
                "    assert np.allclose((x @ t) @ (x @ t).T, (x @ w) @ (x @ w).T, rtol=0, atol=1e-9)\n")
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)

    def test_rdna4_fast_model_is_built_and_listed_everywhere(self):
        builder = (ROOT / "packaging/build_engine_models.sh").read_text()
        self.assertRegex(builder, r'"\$\{RR_F_FAST_FLAGS\[@\]\}" python3 "\$KIT/engine/compile_rr2\.py"[^\n]*/rr-f-fast"')
        self.assertRegex(builder, r"place rr-f-fast ")
        for path in ("install.sh", "packaging/model_tools.py", "scripts/d4r_config.py",
                     "tools/d4r_nvngx_shim_config.cpp", "tools/d4r_engine_compat.h"):
            self.assertRegex((ROOT / path).read_text(), r"\brr-f-fast\b", path)

    def test_exact_gfx10_recipe_ignores_hostile_environment(self):
        result = self.probe("RR_F_GFX10_FLAGS", self.hostile_environment())
        self.assertTrue(result["GFX10"])
        self.assertFalse(result["ULTRA"])
        self.assertEqual(result["RELAXED"], 0)
        self.assertEqual(result["G10_RELAX_LEVEL"], 0)
        self.assertFalse(result["G10_DP4A"])
        self.assertFalse(result["G10_INT8"])
        self.assertEqual(result["INT8_STAGES"], [])
        self.assertEqual(result["PACK"], ["dec1_0", "dec2_1", "enc2"])   # exact default preserved
        self.assertEqual(result["ENV"]["D4R_RR_GFX10_INT8"], "0")
        self.assertEqual(result["ENV"]["D4R_RR_GFX10_DP4A"], "0")
        self.assertEqual(result["ENV"]["D4R_RR_GFX10_RELAXED"], "0")
        self.assertEqual(result["ENV"]["D4R_RR_RELAXED"], "0")
        self.assertEqual(result["ENV"]["D4R_RR_ULTRA"], "0")
        for name in ("D4R_RR_G10_QK16", "D4R_RR_G10_ACC16", "D4R_RR_G10_MLPSPLIT"):
            self.assertEqual(result["ENV"][name], "", name)
        for name in ("D4R_RR_G10_PACK", "D4R_RR_G10_TOKL", "D4R_RR_G10_RV_OPAQUE",
                     "D4R_RR_G10_DFENCE", "D4R_RR_G10_WIDE_XT", "D4R_RR2_QK16", "D4R_RR2_BANDS",
                     "D4R_RR2_PHASES", "D4R_RR2_PHASED", "D4R_PTX2RR_NO_PAIR"):
            self.assertIsNone(result["ENV"][name], name)
        self.assertEqual(result["ENV"]["D4R_RR_MIX"], "0")
        self.assertEqual(result["ENV"]["D4R_RR_FUSE"], "0")
        self.assertIsNone(result["ENV"]["D4R_SPIRV_OPT"])
        all_defs = " ".join(" ".join(v) for v in result["DEFS"].values())
        for flag in ("-DRR_G10_INT8", "-DRR_G10_QK16", "-DRR_G10_ACC16", "-DRR_G10_MLPSPLIT",
                     "-DRR_G10_DP4A", "-DRR_G10_RELAXED", "-DRR_RELAXED=", "-DRR_G10_GRP8",
                     "-DRR_G11_KPAD", "-DRR_G11_VPAD", "-DRR_G11_QKV_ROLLED", "-DRR2_G11_CODE2",
                     "-DRR_FUSE"):
            self.assertNotIn(flag, all_defs)
        # The exact recipe still inherits compile_rr2.py's exact stage defaults (PACK, wide operands).
        self.assertIn("-DRR_G10_PACK", " ".join(result["DEFS"]["dec2_1"]))
        self.assertIn("-DRR_G11_WIDE_XT", " ".join(result["DEFS"]["dec0_0"]))
        self.assertIn("-DRR_G11_WIDE_KVS", " ".join(result["DEFS"]["enc0"]))

    def test_fast_gfx10_recipe_clears_unwanted_knobs(self):
        result = self.probe("RR_F_GFX10_FAST_FLAGS", self.hostile_environment())
        self.assertTrue(result["GFX10"])
        self.assertFalse(result["ULTRA"])
        self.assertEqual(result["RELAXED"], 0)
        self.assertEqual(result["G10_RELAX_LEVEL"], 0)
        self.assertFalse(result["G10_DP4A"])
        self.assertTrue(result["G10_INT8"])
        self.assertEqual(result["INT8_STAGES"], ["all"])
        self.assertEqual(result["PACK"], [])
        self.assertEqual(result["QK16"], sorted(["enc0", "dec0_0", "dec0_1"]))
        self.assertEqual(result["ACC16"], sorted(
            ["enc3", "enc4", "enc5", "dec4_0", "dec4_1", "dec3_0", "dec3_1"]))
        self.assertEqual(result["MLPSPLIT"], [])
        self.assertEqual(result["ENC0_TAIL"], "2")
        self.assertEqual(result["TOKL"], sorted(["enc0", "dec0_0", "dec0_1"]))
        self.assertEqual(result["PHASED"], ["enc3", "enc4", "enc5", "dec4_0", "dec4_1", "dec3_0", "dec3_1"])
        self.assertEqual(result["ENV"]["D4R_RR_GFX10_DP4A"], "0")
        self.assertEqual(result["ENV"]["D4R_RR_G10_MLPSPLIT"], "")
        self.assertEqual(result["ENV"]["D4R_RR_G10_PACK"], "")
        self.assertEqual(result["ENV"]["D4R_RR_GFX10_INT8_STAGES"], "all")
        self.assertEqual(result["ENV"]["D4R_RR_G10_TOKL"], "enc0 dec0_0 dec0_1")
        self.assertEqual(result["ENV"]["D4R_RR_G10_WIDE_XT"], "dec0_0 enc2 dec2_1")
        self.assertEqual(result["ENV"]["D4R_RR2_POOLED"], "rgb10_a2")
        self.assertEqual(result["ENV"]["D4R_RR2_UNGUARDED"], "0")
        self.assertEqual(result["ENV"]["D4R_RR2_SPLIT"], "1")
        for name in ("D4R_RR2_QK16", "D4R_RR2_BANDS", "D4R_RR2_PHASES", "D4R_RR2_PHASED",
                     "D4R_PTX2RR_NO_PAIR"):
            self.assertIsNone(result["ENV"][name], name)
        self.assertEqual(result["ENV"]["D4R_RR_MIX"], "0")
        self.assertEqual(result["ENV"]["D4R_RR_FUSE"], "0")
        self.assertIsNone(result["ENV"]["D4R_SPIRV_OPT"])
        for stage, defs in result["DEFS"].items():
            joined = " ".join(defs)
            self.assertIn("-DRR_G10_INT8", joined, stage)
            for flag in ("-DRR_G10_DP4A", "-DRR_G10_MLPSPLIT", "-DRR_G10_GRP8",
                         "-DRR_G10_RELAXED", "-DRR_RELAXED=", "-DRR_G11_KPAD", "-DRR_G11_VPAD",
                         "-DRR_G11_QKV_ROLLED", "-DRR2_G11_CODE2", "-DRR_FUSE"):
                self.assertNotIn(flag, joined, f"{stage}: {flag}")
        self.assertIn("-DRR_G10_TOKL", " ".join(result["DEFS"]["enc0"]))
        self.assertIn("-DRR_G10_QK16", " ".join(result["DEFS"]["enc0"]))
        self.assertNotIn("-DRR_G10_QK16", " ".join(result["DEFS"]["enc3"]))
        self.assertIn("-DRR_G10_ACC16", " ".join(result["DEFS"]["enc3"]))
        self.assertIn("-DRR_G10_WO_FOLD", " ".join(result["DEFS"]["dec0_0"]))
        self.assertNotIn("-DRR_G11_WIDE_XT", " ".join(result["DEFS"]["dec0_0"]))   # int8 stages use codes


class CompileRR2Gfx10SpeedTests(unittest.TestCase):
    """D4R_RR_GFX10 builds exact by default; the relaxed level 2 and int8 Session 8 builds are explicit opt-ins."""

    def compile_vars(self, **flags):
        code = "import sys; sys.path.insert(0, 'engine'); import compile_rr2 as c; " \
               "print(c.G10_RELAX_LEVEL, c.G10_RELAXED, c.ULTRA, c.ARITH, c.RELAXED, ' '.join(c.gfx11_defs('enc1')))"
        env = {k: v for k, v in os.environ.items() if not k.startswith(("D4R_RR", "D4R_RR2"))}
        env.update(flags)
        return subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, env=env, text=True).strip()

    def test_gfx10_exact_and_fast_defines(self):
        exact = self.compile_vars(D4R_RR_GFX10="1")
        self.assertTrue(exact.startswith("0 False False gfx10 0 "))
        self.assertIn("-DRR_GFX10", exact)
        self.assertNotIn("-DRR_G10_RELAXED", exact)
        self.assertNotIn("-DRR_RELAXED=2", exact)
        for flags in (dict(D4R_RR_GFX10="1", D4R_RR_GFX10_RELAXED="2"),
                      dict(D4R_RR_GFX10="1", D4R_RR_ULTRA="1")):
            with self.subTest(flags=flags):
                fast = self.compile_vars(**flags)
                self.assertTrue(fast.startswith("2 True False gfx10 0 "), fast)
                self.assertIn("-DRR_G10_RELAXED", fast)
                self.assertIn("-DRR_RELAXED=2", fast)

    def test_ultra_shorthand_keeps_explicit_relaxed_1_and_logs(self):
        code = "import sys; sys.path.insert(0, 'engine'); import compile_rr2 as c; " \
               "print(c.G10_RELAX_LEVEL, c.G10_RELAXED, c.ULTRA, 'D4R_RR_ULTRA' in __import__('os').environ)"
        env = {k: v for k, v in os.environ.items() if not k.startswith(("D4R_RR", "D4R_RR2"))}
        env.update(D4R_RR_GFX10="1", D4R_RR_GFX10_RELAXED="1", D4R_RR_ULTRA="1")
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, text=True,
                                capture_output=True, check=True)
        self.assertEqual(result.stdout.strip(), "1 True False False")
        self.assertIn("keeping explicit D4R_RR_GFX10_RELAXED=1 over D4R_RR_ULTRA=1", result.stderr)

    def test_gfx10_int8_session8_stage_defines(self):
        code = "import sys; sys.path.insert(0, 'engine'); import compile_rr2 as c; " \
               "print('|'.join(' '.join(c.gfx11_defs(s)) for s in " \
               "('enc0', 'dec0_0', 'dec0_1', 'enc3', 'enc4', 'dec4_0', 'enc1')))"
        base = {k: v for k, v in os.environ.items() if not k.startswith(("D4R_RR", "D4R_RR2"))}
        env = dict(base, D4R_RR_GFX10="1", D4R_RR_GFX10_INT8="1",
                   D4R_RR_G10_QK16="enc0 dec0_0 dec0_1",
                   D4R_RR_G10_ACC16="enc3 enc4 enc5 dec4_0 dec4_1 dec3_0 dec3_1")
        rows = subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, env=env,
                                       text=True).strip().split("|")
        enc0, dec0_0, dec0_1, enc3, enc4, dec4_0, enc1 = rows
        for row in (enc0, dec0_0, dec0_1):
            self.assertIn("-DRR_G10_INT8", row)
            self.assertIn("-DRR_G10_QK16", row)
            self.assertNotIn("-DRR_G10_ACC16", row)
        for row in (enc3, enc4, dec4_0):
            self.assertIn("-DRR_G10_INT8", row)
            self.assertIn("-DRR_G10_ACC16", row)
            self.assertNotIn("-DRR_G10_QK16", row)
        self.assertIn("-DRR_G10_INT8", enc1)
        self.assertNotIn("-DRR_G10_QK16", enc1)
        self.assertNotIn("-DRR_G10_ACC16", enc1)
        # exact gfx10 and default int8 builds never receive the Session 8 lossy defines
        for flags in (dict(D4R_RR_GFX10="1", D4R_RR_G10_QK16="enc0", D4R_RR_G10_ACC16="enc3"),
                      dict(D4R_RR_GFX10="1", D4R_RR_GFX10_INT8="1")):
            rows = subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, env=dict(base, **flags),
                                           text=True).strip().split("|")
            self.assertNotIn("-DRR_G10_QK16", " ".join(rows))
            self.assertNotIn("-DRR_G10_ACC16", " ".join(rows))


if __name__ == "__main__":
    unittest.main()
