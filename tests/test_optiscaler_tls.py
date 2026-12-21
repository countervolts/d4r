"""scripts/patch_optiscaler_tls.py on a synthetic copy of the hook it rewrites."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from patch_optiscaler_tls import LENGTH, ORIGINAL, TLS_CHECK, patch_bytes  # noqa: E402

START, FLAG = 32, b'\x78\x56\x34\x12'
INSTANCE, HANDLER, IMPORT = 0x4000, 0x5000, 0x6000   # the three rel32 targets


def hook():
    rel = lambda target, end: struct.pack('<i', target - (START + end))
    code = (b'\x40\x53\x48\x83\xEC\x20\x48\x8B\xD9\x48\x85\xC9\x75\x0B\xB8\x0D\x00\x00\xC0\x48\x83\xC4\x20\x5B\xC3'
            b'\xE8' + rel(INSTANCE, 30) + b'\x80\xB8' + FLAG + b'\x00\x75\x1E\x48\x8B\xD3\x48\x8D\x4C\x24\x30'
            b'\xE8' + rel(HANDLER, 52) + b'\x80\x7C\x24\x34\x00\x74\x0A\x8B\x44\x24\x30\x48\x83\xC4\x20\x5B\xC3'
            b'\x48\x8B\x05' + rel(IMPORT, 76) + b'\x48\x8B\xCB\x48\x83\xC4\x20\x5B\x48\xFF\xE0')
    assert len(code) == LENGTH
    return b'\xCC' * START + code + b'\x90' * 32


class OptiScalerTlsTests(unittest.TestCase):
    def target(self, data, at):
        return at + 4 + struct.unpack_from('<i', data, at)[0]

    def test_rewrite(self):
        before = hook()
        after, status = patch_bytes(before)
        self.assertEqual(status, 'patched')
        self.assertEqual(len(after), len(before))
        self.assertEqual(after[:START + 9], before[:START + 9])               # the unwind data's prologue
        self.assertEqual(after[START + LENGTH:], before[START + LENGTH:])
        code = after[START:START + LENGTH]
        jump = code.index(b'\xFF\x25')
        passing = code.index(b'\x48\x8B\xCB\x48\x83\xC4\x20\x5B')
        check = code.index(TLS_CHECK)
        calls = [i for i in range(check + len(TLS_CHECK), passing) if code[i] == 0xE8]
        self.assertEqual([self.target(after, START + i + 1) for i in calls], [INSTANCE, HANDLER])
        self.assertLess(check, calls[0])                                      # tested before Config::Instance
        self.assertEqual(self.target(after, START + jump + 2), IMPORT)
        self.assertIn(b'\x80\xB8' + FLAG + b'\x00\x75', code)
        # NULL handle, no TLS array, flag set, not handled: all four go to the original
        flag, handled = code.index(FLAG) + 5, code.index(b'\x80\x7C\x24\x34\x00') + 5
        for at in (12, check + len(TLS_CHECK), flag, handled):
            self.assertIn(code[at], (0x74, 0x75))
            self.assertEqual(at + 2 + code[at + 1], passing)

    def test_leaves_other_files_alone(self):
        patched = patch_bytes(hook())[0]
        self.assertEqual(patch_bytes(patched), (patched, 'already patched'))
        for data in (b'', b'\x00' * 4096, hook() + hook()):   # absent or ambiguous
            self.assertEqual(patch_bytes(data), (data, 'not found'))
        self.assertIsNotNone(ORIGINAL.search(hook()))


if __name__ == '__main__':
    unittest.main()
