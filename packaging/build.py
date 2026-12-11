"""Build a portable MicroTopos executable for the current platform with PyInstaller.

    uv run --with pyinstaller python packaging/build.py

Linux: one self-contained file. Windows: one .exe (console hidden when started from Explorer).
macOS: a .app bundle (the portable form on macOS), zipped.
"""

import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from microtopos import __version__

SYSTEMS = {"Linux": "linux", "Windows": "windows", "Darwin": "macos"}
ARCHES = {"x86_64": "x86_64", "AMD64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}


def system_name(platform_system: str) -> str:
    """The release name for a `platform.system()` value, or a clear error for an unlisted platform."""
    try:
        return SYSTEMS[platform_system]
    except KeyError as exc:
        raise SystemExit(f"unsupported platform {platform_system!r}: this build script knows "
                         f"{sorted(SYSTEMS)}") from exc


def require_artefact(path: Path) -> Path:
    """The PyInstaller output the build is about to publish; a missing one is a build failure with its path,
    not a bare FileNotFoundError from the copy."""
    if not path.exists():
        raise SystemExit(f"expected build artefact {path} is missing: the PyInstaller build did not produce it")
    return path


def main() -> None:
    system = system_name(platform.system())
    arch = ARCHES.get(platform.machine(), platform.machine())
    name = f"microtopos-{__version__}-{system}-{arch}"
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "microtopos.spec"], check=True,
                   cwd=ROOT / "packaging")

    dist = ROOT / "packaging" / "dist"
    out = ROOT / "release"
    out.mkdir(exist_ok=True)
    if system == "macos":
        target = out / f"{name}.zip"
        require_artefact(dist / "microtopos.app")
        subprocess.run(["ditto", "-c", "-k", "--keepParent", str(dist / "microtopos.app"), str(target)], check=True)
        # test what users download: the app extracted from the published zip, not the build tree
        unpacked = ROOT / "packaging" / "unzipped"
        shutil.rmtree(unpacked, ignore_errors=True)
        subprocess.run(["ditto", "-x", "-k", str(target), str(unpacked)], check=True)
        exe = unpacked / "microtopos.app" / "Contents" / "MacOS" / "microtopos"
        print(f"built {target} ({target.stat().st_size / 1e6:.0f} MB)")
        print(f"PUBLISHED={target.as_posix()}")  # the artefact users download (the .zip, not the .app inside it)
        print(f"EXE={exe.as_posix()}")  # the self-test executable, from the unzipped published copy
    elif system == "windows":
        target = out / f"{name}.exe"
        require_artefact(dist / "microtopos.exe")
        shutil.copy2(dist / "microtopos.exe", target)
        exe = target
        print(f"built {target} ({target.stat().st_size / 1e6:.0f} MB)")
        print(f"EXE={exe.as_posix()}")
    else:
        target = out / name
        require_artefact(dist / "microtopos")
        shutil.copy2(dist / "microtopos", target)
        target.chmod(0o755)
        exe = target
        print(f"built {target} ({target.stat().st_size / 1e6:.0f} MB)")
        print(f"EXE={exe.as_posix()}")


if __name__ == "__main__":
    main()
