"""The Linux build of the macOS app (packaging/macos): the parts of it that need neither a Mac nor a download.

The program files here are made byte by byte from Apple's published layout, not by the code under test. Whether the
finished app starts is judged on a real Mac by the `accept-macos` job of .github/workflows/release.yml."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import plistlib
import re
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MACOS = ROOT / "packaging" / "macos"

pytestmark = pytest.mark.characterization("tests_bite swaps only the microtopos package, so it cannot judge packaging/; "
                                          "each check was made to fail by hand (the pull request lists the mutations)")

CPU = {"x86_64": 0x01000007, "arm64": 0x0100000C}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, MACOS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def tools(monkeypatch):
    """(macho, build, verify). build.py imports macho by name, as it does when run as a script."""
    for name in ("macho", "build", "verify"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    loaded = tuple(_load(name) for name in ("macho", "build", "verify"))
    yield loaded
    for name in ("macho", "build", "verify"):
        sys.modules.pop(name, None)


def program(arch: str, loads: tuple[str, ...] = (), body: bytes = b"", signed: bool = False) -> bytes:
    """A 64-bit Mach-O library: header, one LC_LOAD_DYLIB per name, `body`, and on request an ad-hoc signature."""
    commands = b""
    for name in loads:
        text = name.encode() + b"\0"
        text += b"\0" * (-len(text) % 8)
        commands += struct.pack("<6I", 0x0C, 24 + len(text), 24, 0, 0, 0) + text
    count = len(loads) + signed
    limit = 32 + len(commands) + 16 * signed + len(body)
    if signed:
        commands += struct.pack("<4I", 0x1D, 16, limit, 4096)
    code = struct.pack("<8I", 0xFEEDFACF, CPU[arch], 0, 6, count, len(commands), 0, 0) + commands + body
    if not signed:
        return code
    hashes = b"".join(hashlib.sha256(code[i: i + 4096]).digest() for i in range(0, limit, 4096))
    ident = b"t\0"
    directory = struct.pack(">9I4BI", 0xFADE0C02, 44 + len(ident) + len(hashes), 0x20001, 2, 44 + len(ident), 44, 0,
                            len(hashes) // 32, limit, 32, 2, 0, 12, 0) + ident + hashes
    return code + struct.pack(">5I", 0xFADE0CC0, 20 + len(directory), 1, 0, 20) + directory


def universal(**parts: bytes) -> bytes:
    header, blob, at = struct.pack(">2I", 0xCAFEBABE, len(parts)), b"", 4096
    for arch, data in parts.items():
        header += struct.pack(">5I", CPU[arch], 0, at + len(blob), len(data), 12)
        blob += data + b"\0" * (-len(data) % 4096)
    return header.ljust(4096, b"\0") + blob


def test_only_the_wanted_processor_is_kept(tools, tmp_path):
    macho, build, _ = tools
    arm, intel = program("arm64", body=b"A" * 5000), program("x86_64", body=b"I" * 3000)
    (tmp_path / "both.dylib").write_bytes(universal(x86_64=intel, arm64=arm))
    (tmp_path / "Thing.class").write_bytes(b"\xca\xfe\xba\xbe\0\0\0\x41" + b"java" * 9)  # not a program file
    build.make_thin(tmp_path, "arm64")
    assert (tmp_path / "both.dylib").read_bytes() == arm
    assert (tmp_path / "Thing.class").read_bytes().endswith(b"javajava")
    with pytest.raises(ValueError, match=r"no arm64 code in this file, only \['x86_64'\]"):
        macho.thin(intel, "arm64")


def _qt(name: str) -> str:
    return f"@rpath/{name}.framework/Versions/A/{name}"


def test_qt_keeps_what_is_loaded_and_nothing_else(tools, tmp_path):
    """QtGui loads QtDBus, which nothing imports directly: it must stay. QtQuick is loaded only by a module and a
    plugin that go, so it goes."""
    _, build, _ = tools
    side = tmp_path / "PySide6"
    files = {
        "QtCore.abi3.so": (_qt("QtCore"),), "QtGui.abi3.so": (_qt("QtGui"),), "QtQuick.abi3.so": (_qt("QtQuick"),),
        "Qt/plugins/platforms/libqcocoa.dylib": (_qt("QtGui"),),
        "Qt/plugins/imageformats/libqsvg.dylib": (_qt("QtSvg"),),
        "Qt/plugins/imageformats/libqpdf.dylib": (_qt("QtPdf"),),
        "Qt/plugins/qmltooling/libqmldbg.dylib": (_qt("QtQuick"),),
    }
    graph = {"QtCore": (), "QtGui": (_qt("QtCore"), _qt("QtDBus")), "QtDBus": (_qt("QtCore"),), "QtPdf": (),
             "QtSvg": (_qt("QtGui"), "/usr/lib/libc++.1.dylib"), "QtQuick": (_qt("QtGui"),)}
    for name, loads in graph.items():
        files[f"Qt/lib/{name}.framework/Versions/A/{name}"] = loads
    for rel, loads in files.items():
        (side / rel).parent.mkdir(parents=True, exist_ok=True)
        (side / rel).write_bytes(program("arm64", loads))
    for copy in ("Resources", "Versions/A/Resources"):  # a wheel holds two copies where Apple's layout has a link
        plist = side / "Qt/lib/QtCore.framework" / copy / "Info.plist"
        plist.parent.mkdir(parents=True)
        plist.write_text("core")
    (side / "Qt/qml").mkdir()

    build.prune_qt(side)

    assert {p.name for p in (side / "Qt/lib").iterdir()} == {f"{n}.framework" for n in
                                                            ("QtCore", "QtGui", "QtDBus", "QtSvg")}
    assert {p.name for p in side.glob("*.so")} == {"QtCore.abi3.so", "QtGui.abi3.so"}
    assert {p.relative_to(side / "Qt/plugins").as_posix() for p in (side / "Qt/plugins").rglob("*") if p.is_file()} == {
        "platforms/libqcocoa.dylib", "imageformats/libqsvg.dylib"}
    core = side / "Qt/lib/QtCore.framework"
    assert os.readlink(core / "Versions/Current") == "A"
    assert os.readlink(core / "QtCore") == "Versions/Current/QtCore"
    # the target is compared, not followed: Windows cannot follow a link written the way macOS needs it
    assert os.readlink(core / "Resources") == "Versions/Current/Resources"
    assert (core / "Versions/A/Resources/Info.plist").read_text() == "core"


def test_the_zip_keeps_links_and_execute_permission(tools, tmp_path):
    """Checked in the zip's own records: that is what macOS restores them from."""
    _, build, _ = tools
    app = tmp_path / "microtopos.app"
    (app / "Contents/MacOS").mkdir(parents=True)
    exe, text = app / "Contents/MacOS/microtopos", app / "Contents/text"
    exe.write_bytes(b"x")
    text.write_bytes(b"t")
    exe.chmod(0o755)
    (app / "Contents/link").symlink_to("text")
    build.write_zip(app, tmp_path / "out.zip")
    with zipfile.ZipFile(tmp_path / "out.zip") as z:
        modes = {i.filename: (i.create_system, oct(i.external_attr >> 16)) for i in z.infolist()}
        assert z.read("microtopos.app/Contents/link") == b"text"
    assert modes["microtopos.app/Contents/link"] == (3, "0o120755")
    if os.name != "nt":  # Windows has no execute permission to keep; the build runs on Linux
        assert modes["microtopos.app/Contents/MacOS/microtopos"] == (3, "0o100755")
    assert modes["microtopos.app/Contents/text"][1] in ("0o100644", "0o100755" if os.name == "nt" else "0o100644")


def test_a_changed_program_or_file_is_reported(tools, tmp_path):
    """The verifier's own checks must be able to fail: one flipped byte, one unsealed file, one missing library."""
    _, _, verify = tools
    good = program("arm64", body=bytes(range(256)) * 40, signed=True)
    assert verify.signature_problems(good) == []
    for at in (200, 9000):
        bad = bytearray(good)
        bad[at] ^= 1
        assert verify.signature_problems(bytes(bad)) == ["1 of 3 pages do not match their sha256 hash"]
    assert verify.signature_problems(program("arm64")) == ["not signed"]

    contents = tmp_path / "Contents"
    (contents / "_CodeSignature").mkdir(parents=True)
    (contents / "a").write_bytes(b"a")
    seal = {"files2": {"a": {"hash2": hashlib.sha256(b"a").digest()}}}
    (contents / "_CodeSignature/CodeResources").write_bytes(plistlib.dumps(seal))
    assert verify.seal_problems(contents) == []
    (contents / "a").write_bytes(b"b")
    (contents / "extra").write_bytes(b"")
    assert verify.seal_problems(contents) == ["not sealed: extra", "changed since it was sealed: a"]


def test_a_library_that_is_not_in_the_bundle_is_reported(tools, tmp_path):
    _, _, verify = tools
    (tmp_path / "libs").mkdir()
    (tmp_path / "libs/libhere.dylib").write_bytes(b"")
    info = verify.load_commands("""
          cmd LC_LOAD_DYLIB
         name @loader_path/libs/libhere.dylib (offset 24)
          cmd LC_LOAD_DYLIB
         name @rpath/libhere.dylib (offset 24)
          cmd LC_LOAD_WEAK_DYLIB
         name /opt/homebrew/lib/libgone.dylib (offset 24)
          cmd LC_LOAD_DYLIB
         name @rpath/libgone.dylib (offset 24)
          cmd LC_LOAD_DYLIB
         name @rpath/libloadedbefore.dylib (offset 24)
          cmd LC_LOAD_DYLIB
         name /usr/lib/libSystem.B.dylib (offset 24)
          cmd LC_RPATH
         path @loader_path/libs (offset 12)
          cmd LC_BUILD_VERSION
        minos 13.0
    """)
    assert info["minos"] == "13.0"
    assert verify.unresolved(tmp_path / "x.so", info, tmp_path / "exe", {"@rpath/libloadedbefore.dylib"}) == [
        "/opt/homebrew/lib/libgone.dylib", "@rpath/libgone.dylib"]


def test_only_the_known_pyside_files_may_ask_for_a_newer_macos(tools):
    _, _, verify = tools
    asks = {"/x/PySide6/QtCore.abi3.so": "26.0", "/x/PySide6/QtGui.abi3.so": "27.0", "/x/numpy/a.so": "14.4",
            "/x/scipy/b.so": None}
    assert [p.as_posix() for p in verify.too_new({Path(p): v for p, v in asks.items()})] == [
        "/x/PySide6/QtGui.abi3.so", "/x/numpy/a.so", "/x/scipy/b.so"]


def test_the_bundle_says_who_it_is_and_why_it_wants_the_camera(tools):
    """Same identifier and camera text as the PyInstaller build: macOS files the user's camera permission under them."""
    _, build, _ = tools
    spec = (ROOT / "packaging" / "microtopos.spec").read_text(encoding="utf-8")
    plist = build.info_plist("1.2.3")
    assert plist["CFBundleIdentifier"] == re.search(r'bundle_identifier="([^"]+)"', spec)[1]
    text = "".join(re.findall(r'"([^"]*)"', spec.split('"NSCameraUsageDescription":')[1].split(', "NSHigh')[0]))
    assert plist["NSCameraUsageDescription"] == text
    assert plist["CFBundleShortVersionString"] == "1.2.3" and plist["LSMinimumSystemVersion"] == "14.0"


def test_the_bundle_leaves_out_only_the_unused_qt_packages(tools, tmp_path):
    """The packages come from uv.lock with the serial extra; everything the app declares is still in the list."""
    _, build, _ = tools
    skip = [a for name in build.UNUSED_PACKAGES for a in ("--no-emit-package", name)]
    out = subprocess.run(["uv", "export", "--frozen", "--no-dev", "--extra", "serial", "--no-emit-project",
                          "--no-hashes", *skip, "-q"], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    names = set(re.findall(r"^([a-z0-9-]+)==", out, re.MULTILINE))
    assert {"numpy", "scipy", "opencv-python-headless", "scikit-image", "pyside6-essentials", "shiboken6", "pyqtgraph",
            "pyopengl", "tifffile", "pyserial", "libusb1", "libusb-package"} <= names
    assert not names & {"pyside6", "pyside6-addons", "pyside6-webengine"}
