"""The camera's projection and motion the DLSS-G host builds when the caller gives none (fg/dlssg/host/camera_fix.h)."""
import math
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


MOTION_PROBE = r"""
#include "camera_fix.h"
#include <cstdio>
using namespace camfix;
static bool read(Camera& c)
{
    float inverted = 0;
    float* vectors[] = {c.pos, c.right, c.up, c.forward};
    for (float* v : vectors)
        if (scanf("%f %f %f", v, v + 1, v + 2) != 3) return false;
    if (scanf("%f %f %f %f %f", &c.nearPlane, &c.farPlane, &c.fov, &c.aspect, &inverted) != 5) return false;
    c.inverted = inverted != 0;
    return true;
}
// The two cameras a caller gives, this frame's first; then the two the picture was really taken with. The picture: a floor and a
// wall, a sky, and OTHERS percent of the places covered by something that moves on its own.
int main()
{
    Camera given[2], real[2];
    unsigned others = 0;
    Trust trust;
    while (read(given[0]) && read(given[1]) && read(real[0]) && read(real[1]) && scanf("%u", &others) == 1) {
        float matrices[1 + kDoubts][16] = {}, back[16] = {}, truth[16] = {};
        const bool built = usable(given[0]) && usable(given[1]) && reprojection(given[0], given[1], matrices[0]) &&
                           reprojection(given[1], given[0], back) && doubts(given[0], given[1], matrices + 1);
        if (!built || !reprojection(real[0], real[1], truth)) { puts("none"); continue; }
        const float width = 1280, height = 720;
        const Motion m = compare(matrices, width, height, [&](int column, int row, float* depth, float* x, float* y) {
            const float distance = row < 6 ? 0.0f : row < 14 ? 30.0f : 60.0f / (row - 12);
            if (distance == 0.0f) return false;
            float clip[16], inverse[16];
            projection(real[0].nearPlane, real[0].farPlane, real[0].fov, real[0].aspect, real[0].inverted, clip, inverse);
            *depth = -clip[10] + clip[14] / distance;
            move(truth, place(column, kColumns), place(row, kRows), *depth, x, y);
            *x *= width, *y *= height;
            if (unsigned(column * 37 + row * 61 + 34) % 100 < others)   // the first place as well
                *x += 25, *y -= 9;
            return true;
        });
        const bool said = trust.judge(m);
        printf("%u %.6g", m.points, m.seen);
        for (float left : m.left) printf(" %.6g", left);
        printf(" %d %d", said, trust.given());
        for (const float* values : {matrices[0], back})
            for (int i = 0; i < 16; ++i) printf(" %.9g", values[i]);
        puts("");
    }
}
"""


def camera(pos=(120.0, 30.0, -75.0), yaw=0.6, pitch=0.35, near=0.1, far=1000.0, fov=1.05, aspect=16 / 9, inverted=False, **changes):
    """Position, right, up and forward axes and the lens, in the order the probe reads them."""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    axes = {"right": (cy, 0.0, -sy), "up": (-sy * sp, cp, -cy * sp), "forward": (sy * cp, sp, cy * cp)}
    axes.update(changes)
    return [*pos, *axes["right"], *axes["up"], *axes["forward"], near, far, fov, aspect, float(inverted)]


def opposite(values, first):
    """The same camera with the axis that starts at FIRST (3 right, 6 up, 9 forward) the other way round."""
    return [-v if first <= i < first + 3 else v for i, v in enumerate(values)]


@unittest.skipUnless(CXX, "no C++ compiler")
class CameraMotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        source, cls.probe = Path(cls.dir.name) / "motion.cpp", Path(cls.dir.name) / "motion"
        source.write_text(MOTION_PROBE)
        subprocess.run([CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "fg/dlssg/host"), str(source),
                        "-o", str(cls.probe)], check=True)

    def run_probe(self, *pictures):
        """PICTURES: (given now, given before, really now, really before, percent of others); one judge for all of them."""
        text = "\n".join(" ".join(repr(float(v)) for part in picture[:4] for v in part) + f" {picture[4]}" for picture in pictures)
        out = subprocess.run([str(self.probe)], input=text, check=True, capture_output=True, text=True).stdout.splitlines()
        self.assertEqual(len(out), len(pictures))
        names = ("points", "seen", "left", "mirrored", "upside down", "same place", "said", "given")
        results = []
        for line in out:
            if line == "none":
                results.append(None)
                continue
            values = list(map(float, line.split()))
            results.append(dict(zip(names, values)) | {"matrix": values[8:24], "back": values[24:40]})
        return results

    # Between two frames: a turn to the side, one upwards, and a step ahead and to the left
    NOW = camera()
    SIDE, UP, STEP = camera(yaw=0.59), camera(pitch=0.36), camera(pos=(119.7, 29.95, -75.4))
    KINDS = (SIDE, UP, STEP)

    def test_matrix_moves_points_as_the_cameras_see_them(self):
        def seen(c, point):   # clip space of a point in the world: x, y, depth, distance
            d = [point[i] - c[i] for i in range(3)]
            x, y, z = (sum(d[k] * c[first + k] for k in range(3)) for first in (3, 6, 9))
            near, far, fov, aspect, inverted = c[12:]
            tall = 1 / math.tan(fov / 2)
            if math.isinf(far):
                a, b = (0.0, near) if inverted else (1.0, -near)
            else:
                a, b = (-near / (far - near), near * far / (far - near)) if inverted else \
                       (far / (far - near), -near * far / (far - near))
            return x * tall / aspect, y * tall, a * z + b, z
        for inverted in (False, True):
            for far in (1000.0, math.inf):
                lens = {"far": far, "inverted": inverted}
                now, before = camera(**lens), camera(pos=(119.2, 30.4, -74.5), yaw=0.52, pitch=0.41, fov=1.0, **lens)
                result, = self.run_probe((now, before, now, before, 0))
                for point in ((130, 34, -60), (128, 36, -66), (190, 60, 20)):
                    for start, end, matrix in ((now, before, result["matrix"]), (before, now, result["back"])):
                        clip, want = seen(start, point), seen(end, point)
                        got = [sum(clip[r] * matrix[4 * r + c] for r in range(4)) for c in range(4)]
                        with self.subTest(inverted=inverted, far=far, point=point, there=start is now):
                            for i in range(3):
                                self.assertAlmostEqual(got[i] / got[3], want[i] / want[3], delta=2e-3)

    def test_no_camera(self):
        now, before = self.NOW, self.SIDE
        for wrong in (camera(pos=(0, 0, 0)), camera(up=(0, 0, 0)), camera(right=(1.0, 1.0, 0.0)), camera(pos=(math.nan, 1, 1)),
                      camera(near=0), camera(fov=math.nan)):
            with self.subTest(camera=wrong):
                self.assertEqual(self.run_probe((wrong, before, now, before, 0), (now, wrong, now, before, 0)), [None, None])

    def test_right_cameras_are_trusted_once_every_kind_of_motion_agreed(self):
        results = self.run_probe(*((self.NOW, kind, self.NOW, kind, 20) for kind in self.KINDS))
        for r in results:
            self.assertGreater(r["points"], 900)
            self.assertLess(r["points"], 48 * 27)   # without the sky
            self.assertGreater(r["seen"], 4)
            self.assertLess(r["left"], 0.05)   # the fifth that moves on its own does not matter
            self.assertEqual(r["said"], 1)
        side, up, step = results
        for r, wrong in (side, "mirrored"), (up, "upside down"), (step, "same place"):
            self.assertGreater(r[wrong], 0.9 * r["seen"])
        for r, same in (side, "same place"), (up, "same place"), (up, "mirrored"):
            self.assertLess(r[same], 0.05 * r["seen"])
        self.assertEqual([r["given"] for r in results], [0, 0, 1])

    def test_a_still_camera_says_nothing(self):
        slow = camera(yaw=0.5995)
        self.assertEqual([r["said"] for r in self.run_probe((self.NOW, self.NOW, self.NOW, self.NOW, 0),
                                                            (self.NOW, slow, self.NOW, slow, 0))], [0, 0])

    def test_wrong_cameras_are_never_trusted(self):
        def scaled(c, factor):
            return [v * factor for v in c[:3]] + c[3:]
        wrong = {
            "right is left": lambda c: opposite(c, 3),
            "up is down": lambda c: opposite(c, 6),
            "looks backwards": lambda c: opposite(c, 9),
            "never moves": lambda c: list(self.NOW[:3]) + c[3:],
            "never turns": lambda c: c[:3] + list(self.NOW[3:]),
            "place in other units": lambda c: scaled(c, 100),
            "place in larger units": lambda c: scaled(c, 0.01),
            "near plane": lambda c: c[:12] + [c[12] * 10] + c[13:],
            "near plane, a little": lambda c: c[:12] + [c[12] * 1.15] + c[13:],
        }
        for name, change in wrong.items():
            with self.subTest(wrong=name):
                results = self.run_probe(*((change(self.NOW), change(kind), self.NOW, kind, 0) for kind in self.KINDS * 4))
                self.assertEqual([r["given"] for r in results], [0] * len(results))

    def test_an_upside_down_camera_shows_only_in_motion_up_or_down(self):
        now, side, step = (camera(pitch=0, **change) for change in ({}, {"yaw": 0.59}, {"pos": (119.7, 30, -75.4)}))
        results = self.run_probe(*((opposite(now, 6), opposite(before, 6), now, before, 0) for before in (side, step) * 2))
        for r in results:
            self.assertLess(r["left"], 0.05 * r["seen"])
        self.assertEqual([r["given"] for r in results], [0] * 4)

    def test_trust_is_taken_back(self):
        good = [(self.NOW, kind, self.NOW, kind, 0) for kind in self.KINDS]
        down = opposite(self.NOW, 6), opposite(self.UP, 6), self.NOW, self.UP, 0
        results = self.run_probe(*good, down, down, down, *good)
        self.assertEqual([r["given"] for r in results], [0, 0, 1, 1, 1, 0, 0, 0, 1])


if __name__ == "__main__":
    unittest.main()
