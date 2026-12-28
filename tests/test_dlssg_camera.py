"""The camera projection the DLSS-G host builds when the caller gives none (fg/dlssg/host/camera_fix.h)."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CXX = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")

PROBE = r"""
#include "camera_fix.h"
#include <cstdio>
#include <cstdlib>
int main(int argc, char** argv)
{
    if (argc != 6) return 2;
    float m[16], inverse[16];
    if (!camfix::projection(strtof(argv[1], nullptr), strtof(argv[2], nullptr), strtof(argv[3], nullptr),
                            strtof(argv[4], nullptr), atoi(argv[5]) != 0, m, inverse)) { puts("none"); return 0; }
    for (float v : m) printf("%.9g ", v);
    for (float v : inverse) printf("%.9g ", v);
    const float zero[16] = {};
    float bad[16] = {1};
    bad[5] = NAN;
    printf("%d %d %d", camfix::usable(m), camfix::usable(zero), camfix::usable(bad));
}
"""


@unittest.skipUnless(CXX, "no C++ compiler")
class CameraProjection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        source, cls.probe = Path(cls.dir.name) / "probe.cpp", Path(cls.dir.name) / "probe"
        source.write_text(PROBE)
        subprocess.run([CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "fg/dlssg/host"), str(source),
                        "-o", str(cls.probe)], check=True)

    def build(self, near, far, fov, aspect, inverted):
        out = subprocess.run([str(self.probe), *map(str, (near, far, fov, aspect, int(inverted)))], check=True,
                             capture_output=True, text=True).stdout.split()
        if out == ["none"]:
            return None
        self.assertEqual(out[32:], ["1", "0", "0"])   # usable: the result, all zeros, a NaN
        values = list(map(float, out[:32]))
        return values[:16], values[16:]

    def test_matches_a_game(self):
        # Streamline's constants of a reverse-Z game with native DLSS-G
        m, inverse = self.build(10, 1e7, 1.06249964, 1.77777779, True)
        want = {0: 0.957288444, 5: 1.70184612, 10: -1.00000091e-06, 11: -1, 14: 10.0000086}
        for i, v in enumerate(m):
            # the game's view space looks along +z, OptiScaler's along -z
            self.assertAlmostEqual(abs(v), abs(want.get(i, 0)), delta=2e-6 * max(1, abs(want.get(i, 0))))
        self.assertAlmostEqual(inverse[0], 1.04461718, places=5)
        self.assertAlmostEqual(inverse[5], 0.587597191, places=5)

    def test_depth_range_and_inverse(self):
        for inverted in (False, True):
            for far in (1000.0, "inf", 0):
                with self.subTest(inverted=inverted, far=far):
                    m, inverse = self.build(0.5, far, 1.0, 1.5, inverted)
                    depth = lambda z: (-z * m[10] + m[14]) / (-z * m[11])
                    self.assertAlmostEqual(depth(0.5), 1.0 if inverted else 0.0, places=5)
                    self.assertAlmostEqual(depth(1000.0 if far == 1000.0 else 1e9), 0.0 if inverted else 1.0, places=5)
                    for r in range(4):
                        for c in range(4):
                            got = sum(m[4 * r + k] * inverse[4 * k + c] for k in range(4))
                            self.assertAlmostEqual(got, float(r == c), places=5)

    def test_swapped_planes(self):
        self.assertEqual(self.build(1000, 0.5, 1, 1.5, True), self.build(0.5, 1000, 1, 1.5, True))

    def test_no_camera(self):
        for values in ((0, 100, 1, 1.5), ("nan", 100, 1, 1.5), (1, 100, 0, 1.5), (1, 100, "nan", 1.5), (1, 100, 1, "nan"),
                       (1, 100, 1, 0), (1, 1, 1, 1.5)):
            with self.subTest(values=values):
                self.assertIsNone(self.build(*values, False))


if __name__ == "__main__":
    unittest.main()
