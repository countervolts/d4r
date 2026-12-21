#!/usr/bin/env python3
"""Make OptiScaler's LdrUnloadDll hook safe on threads without implicit TLS.

usage: patch_optiscaler_tls.py DLL [DLL...]   (OptiScaler.dll or the staged dxgi.dll; patched in place)

OptiScaler's hkLdrUnloadDll calls Config::Instance() first. That is an MSVC thread-safe static, which reads
TEB->ThreadLocalStoragePointer (gs:[0x58]). Overwatch (build 26959007, 2026-12-10) has Overwatch_loader.dll
call FreeLibrary from threads created without loader initialisation, whose TLS array is NULL, so the hook
faults reading address 0x18 and the game exits within seconds of starting.

The rewritten hook passes such calls (and a NULL module handle) straight to the original LdrUnloadDll; on
every other thread it behaves as before. The prologue bytes are unchanged and the code stays inside the
function's .pdata range, so its unwind data remains valid. Already-patched files are left alone.
"""
import re
import struct
import sys

# hkLdrUnloadDll as MSVC v143 compiles it (OptiScaler 0.9.x / 10): rel32 operands and the config offset vary.
ORIGINAL = re.compile(
    rb'\x40\x53\x48\x83\xEC\x20\x48\x8B\xD9\x48\x85\xC9\x75\x0B\xB8\x0D\x00\x00\xC0'
    rb'\x48\x83\xC4\x20\x5B\xC3'
    rb'\xE8(?P<instance>.{4})'                       # call Config::Instance
    rb'\x80\xB8(?P<flag>.{4})\x00\x75\x1E'           # cmp byte [rax+flag],0 ; jne original
    rb'\x48\x8B\xD3\x48\x8D\x4C\x24\x30'
    rb'\xE8(?P<handler>.{4})'                        # call the unload handler
    rb'\x80\x7C\x24\x34\x00\x74\x0A\x8B\x44\x24\x30\x48\x83\xC4\x20\x5B\xC3'
    rb'\x48\x8B\x05(?P<original>.{4})'                # mov rax,[o_LdrUnloadDll]
    rb'\x48\x8B\xCB\x48\x83\xC4\x20\x5B\x48\xFF\xE0', re.DOTALL)
LENGTH = 87
TLS_CHECK = b'\x65\x48\x83\x3C\x25\x58\x00\x00\x00\x00'  # cmp qword ptr gs:[0x58],0


def rel(_, field_end, target):
    return struct.pack('<i', target - field_end)


def rewrite(m):
    start = m.start()
    abs_ = lambda group, end: end + struct.unpack('<i', m.group(group))[0]
    instance = abs_('instance', start + 30)
    handler = abs_('handler', start + 52)
    original = abs_('original', start + 76)
    code = bytearray()
    code += b'\x40\x53\x48\x83\xEC\x20\x48\x8B\xD9'     # push rbx; sub rsp,20h; mov rbx,rcx
    jumps = []                                         # short-jump displacement bytes aimed at pass
    code += b'\x48\x85\xC9\x74\x00'                      # test rcx,rcx; jz pass
    jumps.append(len(code) - 1)
    code += TLS_CHECK + b'\x74\x00'                      # no TLS array: jz pass
    jumps.append(len(code) - 1)
    code += b'\xE8' + rel(None, start + len(code) + 5, instance)
    code += b'\x80\xB8' + m.group('flag') + b'\x00\x75\x00'  # Config flag set: jne pass
    jumps.append(len(code) - 1)
    code += b'\x48\x8B\xD3\x48\x8D\x4C\x24\x30'
    code += b'\xE8' + rel(None, start + len(code) + 5, handler)
    code += b'\x80\x7C\x24\x34\x00\x74\x00'              # not handled: je pass
    jumps.append(len(code) - 1)
    code += b'\x8B\x44\x24\x30\x48\x83\xC4\x20\x5B\xC3'   # return the handler's status
    pass_at = len(code)                                # pass:
    for at in jumps:
        code[at] = pass_at - (at + 1)
    code += b'\x48\x8B\xCB\x48\x83\xC4\x20\x5B'           # mov rcx,rbx; add rsp,20h; pop rbx
    code += b'\xFF\x25' + rel(None, start + len(code) + 6, original)  # jmp [o_LdrUnloadDll]
    assert len(code) <= LENGTH, len(code)
    return bytes(code.ljust(LENGTH, b'\xCC'))


def patch_bytes(data):
    """Returns (bytes, status); status is 'patched', 'already patched' or 'not found' (bytes unchanged)."""
    data = bytearray(data)
    if re.search(re.escape(TLS_CHECK) + rb'\x74.\xE8', data, re.DOTALL):
        return bytes(data), 'already patched'
    found = list(ORIGINAL.finditer(data))
    if len(found) != 1:
        return bytes(data), 'not found'
    m = found[0]
    data[m.start():m.start() + LENGTH] = rewrite(m)
    return bytes(data), 'patched'


def patch(path):
    with open(path, 'rb') as handle:
        data, status = patch_bytes(handle.read())
    if status == 'not found':
        raise SystemExit(f'{path}: no single LdrUnloadDll hook of the known shape; not patched')
    if status == 'patched':
        with open(path, 'wb') as handle:
            handle.write(data)
    return status


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for p in sys.argv[1:]:
        print(f'{p}: {patch(p)}')
