"""Build a portable MicroTopos executable for the current platform with PyInstaller.

    uv run --with pyinstaller python packaging/build.py

Linux: one self-contained file. Windows: one .exe (console hidden when started from Explorer).
macOS: a .app bundle (the portable form on macOS), zipped.
"""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from microtopos import __version__

system = {"Linux": "linux", "Windows": "windows", "Darwin": "macos"}[platform.system()]
machine = platform.machine().lower()
arch = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
name = f"microtopos-{__version__}-{system}-{arch}"
subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "microtopos.spec"], check=True,
               cwd=ROOT / "packaging")

dist = ROOT / "packaging" / "dist"
out = ROOT / "release"
out.mkdir(exist_ok=True)
if system == "macos":
    target = out / f"{name}.zip"
    if os.environ.get("MICROTOPOS_MAC_SIGN_IDENTITY"):
        subprocess.run(["codesign", "--verify", "--deep", "--strict", str(dist / "microtopos.app")], check=True)
    subprocess.run(["ditto", "-c", "-k", "--keepParent", str(dist / "microtopos.app"), str(target)], check=True)
    # test what users download: the app extracted from the published zip, not the build tree
    unpacked = ROOT / "packaging" / "unzipped"
    shutil.rmtree(unpacked, ignore_errors=True)
    subprocess.run(["ditto", "-x", "-k", str(target), str(unpacked)], check=True)
    exe = unpacked / "microtopos.app" / "Contents" / "MacOS" / "microtopos"
elif system == "windows":
    target = out / f"{name}.exe"
    shutil.copy2(dist / "microtopos.exe", target)
    if thumbprint := os.environ.get("MICROTOPOS_WINDOWS_SIGN_THUMBPRINT"):
        subprocess.run(["signtool", "sign", "/sha1", thumbprint, "/fd", "SHA256", "/tr",
                        os.environ.get("MICROTOPOS_TIMESTAMP_URL", "http://timestamp.digicert.com"),
                        "/td", "SHA256", str(target)], check=True)
        subprocess.run(["signtool", "verify", "/pa", "/all", str(target)], check=True)
    exe = target
else:
    target = out / name
    shutil.copy2(dist / "microtopos", target)
    target.chmod(0o755)
    exe = target
print(f"built {target} ({target.stat().st_size / 1e6:.0f} MB)")
print(f"EXE={exe.as_posix()}")
