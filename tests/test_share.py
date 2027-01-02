"""Sharing DLSS times: when a model is measured, what is sent, and that the site accepts exactly that."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CODE = r'''
#undef NDEBUG
#include "tools/d4r_share.h"
#include <cassert>
#include <cstring>
using namespace d4r_share;
int main() {
    const Key q{"K", false, 1706, 960, 2560, 1440}, p{"K", false, 1280, 720, 2560, 1440};
    Sampler s; std::vector<Result> sent; std::vector<double> when;
    unsigned timed = 0; double now = 0;
    const auto play = [&](const Key& key, double until, double ms) {
        for (; now < until; now += 0.01)
            if (s.wants(key.preset, now)) { ++timed; if (auto r = s.add(key, ms, now)) { sent.push_back(*r); when.push_back(now); } }
    };
    play(q, 60, 1.5); assert(sent.empty() && timed == 0);            // nothing is timed without a press
    s.press(now); assert(s.measuring(now));
    play(q, 90, 1.5); assert(sent.size() == 1 && when[0] > 69.9 && when[0] < 70.1 && sent[0].median == 1.5);
    assert(sent[0].frames >= Sampler::kFrames && !s.measuring(now) && timed == sent[0].frames);
    play(q, 1000, 1.5); assert(sent.size() == 1 && timed == sent[0].frames && !s.gave_up(now)); // one press, one result
    s.press(now); play(q, 1005, 2.0); play(p, 1030, 1.0);            // a new resolution begins the measurement again
    assert(sent.size() == 2 && sent[1].key == p && sent[1].median == 1 && when[1] > 1014);
    s.press(now); s.cancel(); play(q, 1100, 1.5); assert(sent.size() == 2);
    {   // two models at once: both are measured, then it ends
        Sampler two; int results = 0; two.press(0);
        for (double t = 0; t < 30; t += 0.01) for (const char* preset : {"K", "RR_F"})
            if (two.wants(preset, t) && two.add({preset, false, 1706, 960, 2560, 1440}, 2, t)) ++results;
        assert(results == 2 && !two.measuring(30));
    }
    {   // nothing runs, or too slowly: it gives up and says so once; the worst 1 % is a real frame's time
        Sampler slow; slow.press(0);
        for (double t = 0; t < 100; t += 2) if (slow.wants("M", t)) assert(!slow.add({"M", false, 960, 540, 1920, 1080}, 5, t));
        assert(slow.gave_up(100) && !slow.gave_up(100));
        Sampler mixed; mixed.press(0); std::optional<Result> r; int i = 0;
        for (double t = 0; !r; t += 0.01) if (mixed.wants("K", t)) r = mixed.add(q, ++i % 50 == 0 ? 9 : 1, t);
        assert(r->median == 1 && r->worst == 9);
    }
    uint8_t bytes[16]; std::memset(bytes, 0xff, 16);
    assert(uuid_of(bytes) == "ffffffff-ffff-4fff-bfff-ffffffffffff" && is_id(uuid_of(bytes)));
    assert(!is_id("") && !is_id("ffffffff-ffff-1fff-bfff-ffffffffffff") && !is_id("FFFFFFFF-ffff-4fff-bfff-ffffffffffff"));
    assert(driver_word("Mesa", "Mesa 26.3.2-arch1.1 (git-0123)") == "Mesa 26.3.2-arch1.1");
    assert(driver_word("Mesa", "Mesa 26.4.0-devel") == "Mesa 26.4.0-devel" && driver_word("Mesa", "\"<x>") == "" && driver_word("AMD", "32.0.1.2") == "AMD 32.0.1.2");
    const std::string good = "k3x9.AbC-_123.xyzXYZ";
    assert(ticket_of("{\"ticket\":\"" + good + "\"}") == good && ticket_of("") == "" && ticket_of("{\"error\":\"x\"}") == "");
    assert(ticket_of("{\"ticket\":\"short\"}") == "" && ticket_of("{\"ticket\":\"" + good) == "" && ticket_of("{\"ticket\":\"" + good + "\\\"\"}") == "");
    Result r = sent[1]; r.key = q; r.median = 2; r.worst = 2.25;
    std::puts(json_of({"00000000-0000-4000-8000-000000000000", "0.2.2", "linux", "747e:ff", "Mesa 26.3.2"}, r, ticket_of("{\"ticket\":\"" + std::string(40, 'x') + "\"}")).c_str());
    const uint8_t digest[32] = {DIGEST};
    std::puts(code_of(digest).c_str());
}
'''


class ShareTest(unittest.TestCase):
    def test_measuring_and_the_site_agree(self):
        import hashlib
        digest = hashlib.sha256(b'd4r-report:00000000-0000-4000-8000-000000000000').digest()
        with tempfile.TemporaryDirectory() as folder:
            source, binary = Path(folder, 't.cpp'), Path(folder, 't')
            source.write_text(CODE.replace('DIGEST', ','.join(map(str, digest))))
            subprocess.run(['c++', '-std=c++20', '-Wall', '-Wextra', '-Werror', '-I', ROOT, source, '-o', binary], check=True)
            sent, code = subprocess.run([binary], check=True, capture_output=True, text=True).stdout.splitlines()
        self.assertEqual(json.loads(sent)['median'], 2.0)
        self.assertEqual(code, '7ccs3-q558-znry-pzb4w')
        if not shutil.which('node'):
            self.skipTest('node is not installed: the site did not check the result')
        script = "import('./lib.js').then(l => { const r = l.readResult(JSON.parse(process.argv[1])); console.log(r ? r.code + ' ' + r.median : 'refused'); })"
        out = subprocess.run(['node', '-e', script, sent], cwd=ROOT / 'web/performance', capture_output=True, text=True)
        self.assertEqual(out.stdout.strip(), f'{code} 2', out.stderr)

    def test_nothing_is_shared_behind_fsr_ray_regeneration(self):
        backend = (ROOT / 'tools/d4r_fsr_rr_backend.inl').read_text(encoding='utf-8')
        body = backend.split('static NgxResult fsr_rr_evaluate(', 1)[1].split('{', 1)[1]
        self.assertTrue(body.lstrip().startswith('share_fsr_rr_frame();'))   # before the upscaler behind it is timed
        shared = (ROOT / 'web/performance/lib.js').read_text(encoding='utf-8').split('export const PRESETS = {', 1)[1].split('};', 1)[0]
        self.assertNotIn('fsr', shared.lower())


if __name__ == '__main__':
    unittest.main()
