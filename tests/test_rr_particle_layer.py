"""Preset F's particle layer: its history moves with encoder 0's motion of this frame, not with the game's colour."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RrParticleLayerTests(unittest.TestCase):
    def test_downsampler_reads_the_motion_encoder_0_wrote(self):
        for engine in ('engine/runtime_rr2.inc', 'engine/d3d12/runtime_rr2_d3d12.inc'):
            with self.subTest(engine=engine):
                source = (ROOT / engine).read_text()
                resolver = source[source.index('stage == R2Dec0B'):]
                stage = resolver[resolver.index('stage == R2DownP'):resolver.index('stage == R2Pooled')]
                bound = dict(re.findall(r'if \(!surface && offset == (\d+)\)\s*return ([^;]+);', stage))
                self.assertEqual(bound['80'], 'T(feat[par])')
                self.assertTrue(bound['208'].startswith('in.colorBeforeParticles'))
                self.assertTrue(bound['256'].startswith('T(pb[par ^ 1]'))
                encoder = source[:source.index('stage == R2Dec0B')]
                self.assertRegex(encoder, r'case 368:\s*return T\(feat\[par\]\);')
