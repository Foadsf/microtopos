"""Build microtopos.app for macOS on Linux: no Mac, no Xcode, no Apple SDK.

    uv run --no-project --python 3.12 packaging/macos/build.py --arch arm64      (or x86_64)

PyInstaller cannot build for another system, so the bundle is put together from ready-made parts instead: a relocatable
CPython for macOS, the locked macOS wheels, and a small launcher compiled with `zig cc`. rcodesign gives it the same
ad-hoc signature the PyInstaller build has. The approach and the pinned tools come from
https://github.com/Foadsf/floss-macos-gui-mwe. `verify.py` checks the result with other tools; that it runs is shown
only by a real Mac (the `accept-macos` job of release.yml).
"""

from __future__ import annotations

import argparse
import compileall
import hashlib
import os
import plistlib
import py_compile
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import macho

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
WORK = ROOT / "packaging" / "macos" / "work"
MIN_MACOS = "14.0"  # README: "macOS 14+"
UV_PLATFORM = {"arm64": "aarch64-apple-darwin", "x86_64": "x86_64-apple-darwin"}
ZIG_TARGET = {"arm64": "aarch64-macos", "x86_64": "x86_64-macos"}

# The PySide6 package on PyPI is an umbrella over 450 MB that MicroTopos does not use (WebEngine, PDF, add-ons)
UNUSED_PACKAGES = ("pyside6", "pyside6-addons", "pyside6-pdf", "pyside6-webengine")

# Qt: what MicroTopos and pyqtgraph import, plus the plugins they need. The frameworks follow from the load commands.
QT_MODULES = ("QtCore", "QtDBus", "QtGui", "QtNetwork", "QtOpenGL", "QtOpenGLWidgets", "QtSvg", "QtTest", "QtWidgets")
QT_PLUGINS = ("platforms/*", "styles/*", "iconengines/*", "imageformats/*")
QT_PLUGINS_UNUSED = ("imageformats/libqpdf.dylib",)  # would pull in QtPdf
PYSIDE_UNUSED = ("*.app", "*.pyi", "doc", "glue", "include", "scripts", "typesystems", "libpyside6qml*",
                 "Qt/libexec", "Qt/metatypes", "Qt/qml", "Qt/translations", "Qt/modules", "Qt/mkspecs", "Qt/sbom",
                 "assistant", "balsam", "balsamui", "designer", "linguist", "lrelease", "lupdate", "qmlformat",
                 "qmllint", "qmlls", "qsb", "svgtoqml", "rcc", "uic", "qmlimportscanner", "qmltyperegistrar")
STDLIB_UNUSED = ("config-3.12-darwin", "ensurepip", "idlelib", "lib2to3", "site-packages", "test", "tkinter",
                 "turtledemo", "turtle.py", "EXTERNALLY-MANAGED", "lib-dynload/_tkinter*", "lib-dynload/_test*")
PACKAGES_UNUSED = ("bin", "pyqtgraph/examples", "pyqtgraph/jupyter", "numpy/f2py/tests", "*/tests", "*/*/tests",
                   "*/*/*/tests", "*/*/*/*/tests", "OpenGL/DLLS",
                   *(f"skimage/data/*.{ext}" for ext in ("gif", "jpg", "npy", "npz", "png", "tif")))  # sample pictures


def fetch(spec: dict, folder: Path) -> Path:
    """Download and unpack one pinned archive; anything but the pinned bytes is refused."""
    archive = WORK / "downloads" / spec["url"].rsplit("/", 1)[-1]
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print(f"  download {spec['url']}")
        with urllib.request.urlopen(spec["url"], timeout=300) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        archive.unlink()
        raise SystemExit(f"{archive.name}: SHA-256 is {digest}, toolchain.toml expects {spec['sha256']}")
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    with tarfile.open(archive) as t:
        t.extractall(folder, filter="tar")
    return folder


def drop(root: Path, patterns: tuple[str, ...]) -> None:
    for pattern in patterns:
        for p in list(root.glob(pattern)):
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
            elif p.exists() or p.is_symlink():
                p.unlink()


def macho_files(root: Path) -> list[Path]:
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            with open(p, "rb") as f:
                if macho.is_macho(f.read(8)):
                    out.append(p)
    return out


def make_thin(root: Path, arch: str) -> None:
    """Keep only `arch` in every program file: the Qt wheels carry both processors."""
    for p in macho_files(root):
        data = p.read_bytes()
        kept = macho.thin(data, arch)
        if len(kept) != len(data):
            p.write_bytes(kept)


def prune_qt(pyside: Path) -> None:
    """Keep the Qt modules and plugins listed above and exactly the frameworks they load."""
    drop(pyside, PYSIDE_UNUSED)
    for p in pyside.glob("Qt*.abi3.so"):
        if p.name.split(".")[0] not in QT_MODULES:
            p.unlink()
    plugins = pyside / "Qt" / "plugins"
    keep = {p for pattern in QT_PLUGINS for p in plugins.glob(pattern)}
    keep -= {plugins / name for name in QT_PLUGINS_UNUSED}
    for p in sorted(plugins.rglob("*"), reverse=True):
        if p.is_dir():
            if not any(p.iterdir()):
                p.rmdir()
        elif p not in keep:
            p.unlink()

    frameworks = pyside / "Qt" / "lib"
    todo, needed = macho_files(pyside / "Qt" / "plugins") + sorted(pyside.glob("*.so")) + sorted(
        pyside.glob("*.dylib")), set()
    while todo:
        for lib in macho.parse_thin(todo.pop().read_bytes()).dylibs:
            m = re.fullmatch(r"@rpath/(Qt\w+)\.framework/Versions/A/\1", lib)
            if m and m[1] not in needed:
                needed.add(m[1])
                todo.append(frameworks / f"{m[1]}.framework" / "Versions" / "A" / m[1])
    for p in list(frameworks.iterdir()):
        if p.name.removesuffix(".framework") not in needed:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        else:
            restore_framework_links(p)
    print(f"  Qt frameworks: {' '.join(sorted(needed))}")


def restore_framework_links(framework: Path) -> None:
    """A wheel cannot hold symbolic links, so its frameworks lack the ones Apple's layout requires, and carry a second
    copy of Resources in place of one."""
    for p in list(framework.iterdir()):
        if p.name != "Versions":
            shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    versions = framework / "Versions"
    if not (versions / "Current").is_symlink():
        shutil.rmtree(versions / "Current", ignore_errors=True)
        (versions / "Current").symlink_to("A")
    for p in sorted((versions / "A").iterdir()):
        (framework / p.name).symlink_to(f"Versions/Current/{p.name}")


def install_packages(site: Path, arch: str) -> None:
    """The versions and hashes in uv.lock, as macOS wheels."""
    req = WORK / arch / "requirements.txt"
    skip = [a for name in UNUSED_PACKAGES for a in ("--no-emit-package", name)]
    subprocess.run(["uv", "export", "--frozen", "--no-dev", "--extra", "serial", "--no-emit-project", *skip, "-q",
                    "-o", str(req)], cwd=ROOT, check=True)
    subprocess.run(["uv", "pip", "install", "--no-deps", "--only-binary", ":all:", "--require-hashes",
                    "--link-mode", "copy", "--target", str(site), "--python-platform", UV_PLATFORM[arch],
                    "--python-version", "3.12", "-r", str(req)],
                   cwd=ROOT, check=True, env={**os.environ, "MACOSX_DEPLOYMENT_TARGET": MIN_MACOS})
    shutil.copytree(ROOT / "microtopos", site / "microtopos", ignore=shutil.ignore_patterns("__pycache__"))


def info_plist(version: str) -> dict:
    """The PyInstaller build's entries, with the real version and the oldest macOS the wheels allow."""
    return {
        "CFBundleDisplayName": "microtopos",
        "CFBundleExecutable": "microtopos",
        "CFBundleIdentifier": "org.microtopos.MicroTopos",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": "microtopos",
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": version,
        "LSMinimumSystemVersion": MIN_MACOS,
        "NSCameraUsageDescription": "MicroTopos reads the microscope camera to stitch mosaics and measure height maps.",
        "NSHighResolutionCapable": True,
        "NSPrincipalClass": "NSApplication",
    }


def compile_python(root: Path) -> None:
    """Bytecode for every module, marked "do not check the source": the app may not write any later (signature), and
    unpacking a zip can change the source's date."""
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("run this script with Python 3.12: it writes bytecode for the bundled Python 3.12")
    compileall.compile_dir(root, maxlevels=30, quiet=2, stripdir=str(root), workers=os.cpu_count() or 1,
                           invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)


def write_zip(app: Path, target: Path) -> None:
    """The app as one zip that keeps symbolic links and execute permissions, which macOS needs back."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(app.rglob("*")):
            link = p.is_symlink()
            if p.is_dir() and not link:
                continue
            info = zipfile.ZipInfo(p.relative_to(app.parent).as_posix(), (2026, 1, 1, 0, 0, 0))
            info.create_system = 3  # Unix: external_attr holds the file mode
            info.compress_type = zipfile.ZIP_DEFLATED
            mode = stat.S_IFLNK | 0o755 if link else stat.S_IFREG | (0o755 if p.stat().st_mode & 0o111 else 0o644)
            info.external_attr = mode << 16
            z.writestr(info, os.readlink(p) if link else p.read_bytes())


def build(arch: str) -> Path:
    version = re.search(r'__version__ = "([^"]+)"', (ROOT / "microtopos" / "__init__.py").read_text("utf-8"))[1]
    pins = tomllib.loads((HERE / "toolchain.toml").read_text("utf-8"))
    print(f"== pinned tools and Python for macOS {arch}")
    zig, rcodesign = (fetch(pins["tools"][t], WORK / t) / pins["tools"][t]["bin"] for t in ("zig", "rcodesign"))
    python = fetch(pins["python"][arch], WORK / arch / "cpython") / "python"

    app = WORK / arch / "microtopos.app"
    shutil.rmtree(app, ignore_errors=True)
    contents = app / "Contents"
    lib = contents / "Resources" / "python" / "lib"
    stdlib = lib / "python3.12"
    (contents / "MacOS").mkdir(parents=True)
    lib.mkdir(parents=True)

    print("== Python and packages")
    shutil.copy2(python / "lib" / "libpython3.12.dylib", lib)
    shutil.copytree(python / "lib" / "python3.12", stdlib, symlinks=True)
    drop(stdlib, STDLIB_UNUSED)
    site = stdlib / "site-packages"
    install_packages(site, arch)
    drop(site, PACKAGES_UNUSED)
    make_thin(app, arch)
    prune_qt(site / "PySide6")
    compile_python(lib)

    print("== launcher")
    (contents / "Info.plist").write_bytes(plistlib.dumps(info_plist(version)))
    exe = contents / "MacOS" / "microtopos"
    cache = str(WORK / "zig-cache")
    subprocess.run([str(zig), "cc", "-target", f"{ZIG_TARGET[arch]}.{MIN_MACOS}", "-std=gnu11", "-O2", "-Wall", "-s",
                    "-Wl,-headerpad_max_install_names",  # room for the signature's load command
                    f"-I{python / 'include' / 'python3.12'}", str(HERE / "launcher.c"), "-o", str(exe)],
                   check=True, env={**os.environ, "ZIG_GLOBAL_CACHE_DIR": cache, "ZIG_LOCAL_CACHE_DIR": cache})

    print("== signature (ad-hoc)")
    # Each library first: cutting out one processor or stripping leaves some with no valid signature of their own, and
    # Apple silicon refuses to load those. Then the bundle, which seals every file.
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        list(pool.map(lambda p: subprocess.run([str(rcodesign), "sign", str(p)], check=True, capture_output=True),
                      macho_files(contents / "Resources")))
    subprocess.run([str(rcodesign), "sign", str(app)], check=True)

    target = ROOT / "release" / f"microtopos-{version}-macos-{arch}.zip"
    write_zip(app, target)
    size = sum(p.stat().st_size for p in app.rglob("*") if p.is_file() and not p.is_symlink())
    print(f"built {target} ({target.stat().st_size / 1e6:.0f} MB; unpacked {size / 1e6:.0f} MB)")
    print(f"PUBLISHED={target.as_posix()}")
    return target


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=sorted(UV_PLATFORM), required=True)
    build(ap.parse_args().arch)
