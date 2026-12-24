"""Check a macOS release zip on Linux, without using the code that built it.

    python3 packaging/macos/verify.py release/microtopos-0.14.0-macos-arm64.zip

Needs Info-ZIP `unzip` and LLVM's `llvm-otool` and `llvm-lipo`. It unpacks the zip and checks:

* the bundle's identity and the camera-permission text;
* that every program file is for the one processor and needs no newer macOS than Info.plist promises;
* that every library a program file loads is inside the bundle or part of macOS;
* the signature: each code page's hash, and the seal over every file (recomputed here from Apple's documented format).

It cannot show that the program starts: only a Mac can.
"""

from __future__ import annotations

import hashlib
import os
import plistlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROGRAM_MAGICS = (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe")
FROM_MACOS = ("/usr/lib/", "/System/Library/")
# The PySide6 6.12 wheels are labelled "macOS 14.0", but the files in them say 14.4 (Qt) and 26.0 (the Python bindings).
# The Mac-built releases carry the same files. Nothing else may ask for more than Info.plist promises, and these may not
# ask for more than they do now.
LABELLED_NEWER = {"/PySide6/": (26, 0), "/shiboken6/": (26, 0)}
CODE_DIRECTORY, SUPERBLOB = 0xFADE0C02, 0xFADE0CC0
SLOT_INFO_PLIST, SLOT_RESOURCES = 1, 3
HASHES = {1: "sha1", 2: "sha256"}


def tool(name: str) -> str:
    for candidate in (name, *(f"{name}-{v}" for v in range(22, 13, -1))):
        if path := shutil.which(candidate):
            return path
    raise SystemExit(f"{name} is not installed (Ubuntu package: llvm)")


def output_of(*command: str) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in (text.split(".") + ["0"])[:2])


def load_commands(otool_output: str) -> dict:
    """What `otool -l` says about one program file."""
    out = {"loads": [], "rpaths": [], "id": None, "minos": None}
    cmd = ""
    for line in otool_output.splitlines():
        word = line.split()
        if len(word) < 2:
            continue
        if word[0] == "cmd":
            cmd = word[1]
        elif word[0] == "name" and cmd == "LC_ID_DYLIB":
            out["id"] = word[1]
        elif word[0] == "name" and cmd.startswith("LC_") and "DYLIB" in cmd:
            out["loads"].append(re.sub(r" \(offset \d+\)$", "", line.strip()[5:]))
        elif word[0] == "path" and cmd == "LC_RPATH":
            out["rpaths"].append(re.sub(r" \(offset \d+\)$", "", line.strip()[5:]))
        elif (cmd, word[0]) in (("LC_BUILD_VERSION", "minos"), ("LC_VERSION_MIN_MACOSX", "version")):
            out["minos"] = word[1]
    return out


def too_new(newer: dict[Path, str | None]) -> list[Path]:
    """Of the files that ask for more than was promised, the ones that are not a known case in LABELLED_NEWER."""
    def known(p: Path, minos: str | None) -> bool:
        return minos is not None and any(part in p.as_posix() and version_tuple(minos) <= limit
                                         for part, limit in LABELLED_NEWER.items())

    return [p for p, minos in newer.items() if not known(p, minos)]


def unresolved(path: Path, info: dict, main_exe: Path, ids: set[str]) -> list[str]:
    """The libraries `path` loads that are neither macOS's nor in the bundle. A library may also be found by the name
    it calls itself once something else has loaded it (PySide6 relies on that for libshiboken6)."""
    def place(name: str) -> Path:
        return Path(name.replace("@loader_path", str(path.parent)).replace("@executable_path", str(main_exe.parent)))

    missing = []
    for lib in info["loads"]:
        if lib.startswith(FROM_MACOS):
            continue
        if lib.startswith("@rpath/"):
            found = any(place(r + lib[len("@rpath"):]).is_file() for r in info["rpaths"]) or lib in ids
        else:
            found = lib.startswith("@") and place(lib).is_file()
        if not found:
            missing.append(lib)
    return missing


def code_directories(data: bytes) -> list[bytes]:
    """The code directories in a thin Mach-O's signature; empty when it is not signed."""
    ncmds, off = struct.unpack_from("<I", data, 16)[0], 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<2I", data, off)
        if cmd == 0x1D:  # LC_CODE_SIGNATURE
            start = struct.unpack_from("<I", data, off + 8)[0]
            magic, _length, count = struct.unpack_from(">3I", data, start)
            if magic != SUPERBLOB:
                raise ValueError(f"signature starts with {magic:#x}")
            out = []
            for i in range(count):
                _slot, at = struct.unpack_from(">2I", data, start + 12 + 8 * i)
                blob_magic, blob_length = struct.unpack_from(">2I", data, start + at)
                if blob_magic == CODE_DIRECTORY:
                    out.append(data[start + at: start + at + blob_length])
            return out
        off += size
    return []


def signature_problems(data: bytes, special: dict[int, bytes] | None = None) -> list[str]:
    """Recompute every page hash of a thin Mach-O, and the hashes of the bundle files in `special` ({slot: content})."""
    directories = code_directories(data)
    if not directories:
        return ["not signed"]
    problems = []
    for cd in directories:
        hash_offset, _ident, n_special, n_code, limit = struct.unpack_from(">5I", cd, 16)
        size, kind, _platform, page_bits = struct.unpack_from("4B", cd, 36)
        digest = HASHES[kind]
        page = 1 << page_bits

        def stored(slot: int, cd=cd, base=hash_offset, size=size) -> bytes:
            return cd[base + slot * size: base + (slot + 1) * size]

        if n_code != -(-limit // page):
            problems.append(f"{n_code} page hashes for {limit} bytes")
        bad = [i for i in range(n_code)
               if hashlib.new(digest, data[i * page: min((i + 1) * page, limit)]).digest()[:size] != stored(i)]
        if bad:
            problems.append(f"{len(bad)} of {n_code} pages do not match their {digest} hash")
        for slot, content in (special or {}).items():
            if slot > n_special or hashlib.new(digest, content).digest()[:size] != stored(-slot):
                problems.append(f"special slot {slot} does not match")
    return problems


def seal_problems(contents: Path) -> list[str]:
    """Compare _CodeSignature/CodeResources with the files: each one listed, unchanged, and nothing extra."""
    sealed = plistlib.loads((contents / "_CodeSignature" / "CodeResources").read_bytes())["files2"]
    exempt = {"Info.plist", "PkgInfo", "_CodeSignature/CodeResources", "MacOS/microtopos"}
    present = {p.relative_to(contents).as_posix(): p for p in contents.rglob("*") if p.is_symlink() or p.is_file()}
    problems = [f"not sealed: {name}" for name in sorted(present.keys() - sealed.keys() - exempt)]
    problems += [f"sealed but missing: {name}" for name in sorted(sealed.keys() - present.keys())]
    for name in sorted(sealed.keys() & present.keys()):
        entry, path = sealed[name], present[name]
        if path.is_symlink():
            ok = entry.get("symlink") == os.readlink(path)
        else:
            ok = entry.get("hash2") == hashlib.sha256(path.read_bytes()).digest()
        if not ok:
            problems.append(f"changed since it was sealed: {name}")
    return problems


def verify(zip_path: Path) -> list[str]:
    arch = zip_path.stem.rsplit("-macos-", 1)[-1]
    version = re.match(r"microtopos-(.+)-macos-", zip_path.name)[1]
    problems: list[str] = []

    def check(title: str, found: list[str]) -> None:
        print(f"  [{'FAIL' if found else 'ok'}] {title}")
        for line in found[:20]:
            print(f"         {line}")
        problems.extend(found)

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([shutil.which("unzip") or "unzip", "-q", str(zip_path), "-d", tmp], check=True)
        app = Path(tmp).resolve() / "microtopos.app"
        contents, exe = app / "Contents", app / "Contents" / "MacOS" / "microtopos"
        plist_bytes = (contents / "Info.plist").read_bytes()
        plist = plistlib.loads(plist_bytes)
        expected = {"CFBundleIdentifier": "org.microtopos.MicroTopos", "CFBundleExecutable": "microtopos",
                    "CFBundleShortVersionString": version, "LSMinimumSystemVersion": "14.0"}
        check("identity, version and camera-permission text in Info.plist",
              [f"{k} is {plist.get(k)!r}" for k, v in expected.items() if plist.get(k) != v]
              + ([] if "camera" in plist.get("NSCameraUsageDescription", "") else ["no camera-permission text"]))
        check("the program is executable", [] if os.access(exe, os.X_OK) else [str(exe)])

        site = contents / "Resources" / "python" / "lib" / "python3.12" / "site-packages"
        wanted = ("microtopos/app.py", "microtopos/gui/icons/check.svg", "serial/__init__.py", "usb1/__init__.py",
                  "libusb_package/libusb-1.0.dylib", "PySide6/Qt/plugins/platforms/libqcocoa.dylib")
        check("MicroTopos, the serial library, libusb and the macOS window plugin are inside",
              [f"missing: {w}" for w in wanted if not (site / w).is_file()])

        programs = []
        for p in sorted(app.rglob("*")):
            if p.is_file() and not p.is_symlink():
                with open(p, "rb") as f:
                    if f.read(4) in PROGRAM_MAGICS:
                        programs.append(p)
        otool, lipo = tool("llvm-otool"), tool("llvm-lipo")
        listing = output_of(otool, "-l", *map(str, programs))  # one "PATH:" line before each file's commands
        parts = re.split(rf"^({re.escape(str(app))}/.+):$", listing, flags=re.MULTILINE)[1:]
        infos = {Path(p): load_commands(text) for p, text in zip(parts[::2], parts[1::2], strict=True)}
        if list(infos) != programs:
            raise SystemExit(f"llvm-otool described {len(infos)} of {len(programs)} program files")
        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            archs = dict(zip(programs, pool.map(lambda p: output_of(lipo, "-archs", str(p)).split(), programs),
                             strict=True))
        ids = {i["id"] for i in infos.values() if i["id"]}

        def name(p: Path) -> str:
            return p.relative_to(contents).as_posix()

        check(f"{len(programs)} program files, all for {arch} only (llvm-lipo)",
              [f"{name(p)}: {a}" for p, a in archs.items() if a != [arch]] or ([] if len(programs) > 50 else ["too few"]))
        promised = version_tuple(plist["LSMinimumSystemVersion"])
        newer = {p: i["minos"] for p, i in infos.items() if not i["minos"] or version_tuple(i["minos"]) > promised}
        refused = too_new(newer)
        check(f"none asks for a macOS newer than {plist['LSMinimumSystemVersion']}, PySide6 aside (llvm-otool)",
              [f"{name(p)}: {newer[p]}" for p in refused])
        if len(newer) > len(refused):
            print(f"  [note] {len(newer) - len(refused)} PySide6 files are labelled for a newer macOS: "
                  f"{', '.join(sorted({v for p, v in newer.items() if p not in refused}))}. "
                  "Whether they load on macOS 14 is not known from here")
        check("every library they load is in the bundle or part of macOS (llvm-otool)",
              [f"{name(p)} loads {lib}" for p, i in infos.items() for lib in unresolved(p, i, exe, ids)])

        seal = (contents / "_CodeSignature" / "CodeResources").read_bytes()
        special = {SLOT_INFO_PLIST: plist_bytes, SLOT_RESOURCES: seal}
        check("every program file is signed and each code page matches its hash",
              [f"{name(p)}: {why}" for p in programs
               for why in signature_problems(p.read_bytes(), special if p == exe else None)])
        check("the seal covers every file in the bundle, unchanged", seal_problems(contents))
    return problems


if __name__ == "__main__":
    failed = False
    for arg in sys.argv[1:] or sys.exit(__doc__):
        print(arg)
        failed |= bool(verify(Path(arg)))
    sys.exit(1 if failed else 0)
