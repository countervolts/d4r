"""Mid-game frames the engine cannot record must not stall the game (crash/hang report, 2026-12-21).

Alan Wake 2 (vkd3d-proton, RR F): after 16 distinct input combinations the RR adapter's binding budget switched to
copies, the copy path refused SHADER_READ_ONLY_OPTIMAL inputs, and the refusal created the CUDA feature
synchronously on the game thread; the log ended inside NGX's CreateFeature.
"""
import re
import unittest
from pathlib import Path

from shim_source import shim_source

ROOT = Path(__file__).resolve().parents[1]


class EngineFallbackSafetyTest(unittest.TestCase):
    def test_rr_copy_path_accepts_shader_read_only_inputs(self):
        game_rr = (ROOT / 'engine/game_rr.cpp').read_text()
        self.assertNotIn('cannot be copied', game_rr)
        internal = (ROOT / 'engine/game_internal.h').read_text()
        copy = internal[internal.index('inline void copyInput('):]
        copy = copy[:copy.index('\n}\n')]
        # the source moves to TRANSFER_SRC_OPTIMAL for the copy and back to its own layout afterwards
        self.assertIn('VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL', copy)
        self.assertIn('transitionSource(cb, original, original.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, true)', copy)
        self.assertIn('VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image.layout, false', copy)

    def test_vulkan_engine_skips_uncovered_frames(self):
        native = (ROOT / 'tools/d4r_nvngx_shim_native.cpp').read_text()
        self.assertNotIn('covering its rectangle', native)
        self.assertEqual(len(re.findall(r'return engine_vk_skip_uncovered\(', native)), 3)   # M/L, E/F, RR
        for reset in ('feature.engineM == nullptr || feature.engineHistoryLost',
                      'resized || feature.engineHistoryLost',
                      'feature.engineR == nullptr || feature.engineHistoryLost'):
            self.assertIn(reset, native)

    def test_evaluate_never_falls_back_for_skipped_or_internal_frames(self):
        source = shim_source()
        self.assertIn('if (feature->engineFrameSkipped)\n', source)
        self.assertNotIn('feature->nativeD3d12 && feature->engineFrameSkipped', source)
        skip = source.index('if (feature->engineFrameSkipped)\n')
        internal = source.index('feature->cudaCreationDeferred && feature->owner != nullptr')
        failed = source.index('feature->cudaCreationDeferred && feature->cudaFallbackFailed')
        create = source.index('creating CUDA fallback for feature')
        self.assertLess(skip, internal)
        self.assertLess(internal, failed)
        self.assertLess(failed, create)
        self.assertIn('feature->cudaFallbackFailed = true;', source)

    def test_engine_only_vulkan_runs_k_for_presets_the_engine_lacks(self):
        # Preset E in a Vulkan game with EngineOnly called NGX's CUDA functions, which that mode never loads (crash)
        source = (ROOT / 'tools/d4r_vulkan_frontend.inl').read_text()
        engine = source[source.index('static bool native_vk_engine('):]
        refuse = engine[engine.index('auto refuse = '):engine.index('    };\n')]
        self.assertIn('g.engineOnly && g_nativeVkEngineReady && !feature.rayReconstruction && feature.preset != 11', refuse)
        self.assertLess(refuse.index('feature.preset = 11;'), refuse.index('return native_vk_engine(owner, cmd, p, result);'))
        self.assertLess(refuse.index('return native_vk_engine('), refuse.index('feature.engineRefused = true;'))
        evaluate = source[source.index('NgxResult NVSDK_NGX_VULKAN_EvaluateFeature('):]
        self.assertLess(evaluate.index('if (g.engineOnly)'), evaluate.index('create_cuda_feature('))


if __name__ == '__main__':
    unittest.main()
