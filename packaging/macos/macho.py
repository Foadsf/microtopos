"""Read Mach-O headers and cut one processor's program out of a universal ("fat") file.

The parser is taken from https://github.com/Foadsf/floss-macos-gui-mwe (tools/macpack/macho.py at 0226b8c),
Copyright (c) 2026 Foad S. Farimani, MIT License; `is_macho` and `thin` are added here.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

MH_MAGIC_64 = 0xFEEDFACF
FAT_MAGIC = 0xCAFEBABE
CPU_NAMES = {0x01000007: "x86_64", 0x0100000C: "arm64"}
# LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB, LC_REEXPORT_DYLIB, LC_LAZY_LOAD_DYLIB, LC_LOAD_UPWARD_DYLIB
DYLIB_COMMANDS = {0x0C, 0x80000018, 0x8000001F, 0x20, 0x80000023}


@dataclass
class Slice:
    arch: str
    data: bytes = field(repr=False)
    dylibs: list[str] = field(default_factory=list)


def is_macho(head: bytes) -> bool:
    if len(head) < 8:
        return False
    if struct.unpack_from("<I", head)[0] == MH_MAGIC_64:
        return True
    # a Java class file starts with the same four bytes; its next word is a version number of 45 or more
    magic, count = struct.unpack_from(">2I", head)
    return magic == FAT_MAGIC and 0 < count < 20


def parse_thin(data: bytes) -> Slice:
    magic, cputype, _subtype, _filetype, ncmds = struct.unpack_from("<5I", data, 0)
    if magic != MH_MAGIC_64:
        raise ValueError(f"not a 64-bit little-endian Mach-O (magic {magic:#x})")
    s = Slice(CPU_NAMES.get(cputype, f"cpu{cputype:#x}"), data)
    off = 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<2I", data, off)
        if cmd in DYLIB_COMMANDS:
            name = struct.unpack_from("<I", data, off + 8)[0]
            s.dylibs.append(data[off + name: off + cmdsize].split(b"\0", 1)[0].decode())
        off += cmdsize
    return s


def slices(data: bytes) -> list[Slice]:
    """All processors' programs in a thin or universal Mach-O."""
    if struct.unpack_from(">I", data, 0)[0] != FAT_MAGIC:
        return [parse_thin(data)]
    out = []
    for i in range(struct.unpack_from(">I", data, 4)[0]):
        _cpu, _sub, offset, size, _align = struct.unpack_from(">5I", data, 8 + 20 * i)
        out.append(parse_thin(data[offset: offset + size]))
    return out


def thin(data: bytes, arch: str) -> bytes:
    """The bytes of `arch` alone; an error when the file has no code for it."""
    found = slices(data)
    for s in found:
        if s.arch == arch:
            return s.data
    raise ValueError(f"no {arch} code in this file, only {[s.arch for s in found]}")
