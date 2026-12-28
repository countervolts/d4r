"""CPU camera transforms: inversion and relative camera motion before RR dispatch."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RrCameraTests(unittest.TestCase):
    def test_inverse_and_relative_camera_translation(self):
        source = r'''
#include "engine/rr_camera.h"
#include <cassert>
#include <cmath>
using namespace d4r::rr_camera;
int main() {
    const Matrix identity{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    // A dense, asymmetric matrix catches row/column and cofactor-sign mistakes.
    const Matrix dense{2,1,3,4, 0,3,2,1, 1,0,4,2, 2,3,0,5};
    const Matrix product = multiply(dense, inverse(dense));
    for (int i = 0; i < 16; ++i) assert(std::abs(product[i] - identity[i]) < 2e-6f);
    Matrix current = identity, previous = identity;
    current[12] = 3; previous[12] = 2;
    const auto camera = transforms(current, identity, previous, identity, 4, 2);
    Matrix expectedPrevious = identity; expectedPrevious[12] = -1;
    const Matrix pixels{2,0,0,0, 0,-1,0,0, 0,0,1,0, 2,1,0,1};
    const Matrix expectedPixels = multiply(expectedPrevious, pixels);
    for (int i = 0; i < 16; ++i) {
        assert(camera.previousClip[i] == expectedPrevious[i]);
        assert(camera.inverseClip[i] == identity[i]);
        assert(camera.previousPixels[i] == expectedPixels[i]);
    }
    const Matrix inversePixelProduct = multiply(pixels, camera.inversePixels);
    for (int i = 0; i < 16; ++i) assert(inversePixelProduct[i] == identity[i]);
    // Reset is represented by passing the current camera as the previous camera.
    const auto reset = transforms(current, identity, current, identity, 4, 2);
    for (int i = 0; i < 16; ++i) assert(reset.previousClip[i] == identity[i]);
}
'''
        with tempfile.TemporaryDirectory() as temporary:
            runner = Path(temporary) / 'camera'
            subprocess.run(['c++', '-O2', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                            '-I', str(ROOT), '-x', 'c++', '-', '-o', str(runner)],
                           input=source, text=True, check=True, capture_output=True)
            subprocess.run([str(runner)], check=True, timeout=10)

    def test_preset_f_reprojects_with_the_previous_camera(self):
        parameters = (ROOT / 'engine/rr_frame_parameters.h').read_text()
        helpers = parameters[parameters.index('using Mat4 ='):parameters.index('void putMat(')]
        source = '#include <array>\n#include <cmath>\n#include <cassert>\n#include <utility>\n' + helpers + r'''
int main() {
    // The camera at 8000 5 0 looking along z, before that 1 to the left and turned by a quarter.
    const Mat4 now{1,0,0,0, 0,1,0,0, 0,0,1,0, -8000,-5,0,1};
    const Mat4 before{0,0,-1,0, 0,1,0,0, 1,0,0,0, 0,-5,7999,1};
    const Mat4 still = viewFromCamera(now, now), moved = viewFromCamera(before, now);
    for (int i = 12; i < 15; ++i) assert(std::fabs(still[i]) < 1e-9);
    // 3 to the right of the camera and 2 ahead of it is 4 and 2 from the earlier one, which sees z as x and -x as z.
    const double point[4] = {3, 0, 2, 1}, seen[4] = {2, 0, -4, 1};
    for (int c = 0; c < 4; ++c) {
        double v = 0;
        for (int r = 0; r < 4; ++r) v += point[r] * moved[4 * r + c];
        assert(std::fabs(v - seen[c]) < 1e-9);
    }
}
'''
        with tempfile.TemporaryDirectory() as temporary:
            runner = Path(temporary) / 'camera'
            subprocess.run(['c++', '-O2', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-x', 'c++', '-', '-o', str(runner)],
                           input=source, text=True, check=True, capture_output=True)
            subprocess.run([str(runner)], check=True, timeout=10)
        code = (ROOT / 'engine/d3d12/runtime_rr2_d3d12.inc').read_text()
        self.assertIn('putMat(p, 644, last);', code)
        self.assertIn('putMat(p, 964, mul(last, toPixels));', code)
        self.assertIn('putCamera(p, 644, settings, rst, fr, fh, prevView, prevClip);', (ROOT / 'engine/runtime_rr2.inc').read_text())
