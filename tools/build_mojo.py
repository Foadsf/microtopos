"""Build the native Mojo Python extension module into microtopos/_native_mojo<EXT_SUFFIX>.

    python tools/build_mojo.py [--debug] [--check]
"""

from __future__ import annotations

import argparse
import importlib
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "microtopos_mojo" / "pybridge.mojo"


def target_path() -> Path:
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    return ROOT / "microtopos" / f"_native_mojo{suffix}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--debug", action="store_true", help="compile with debug symbols instead of -O3")
    ap.add_argument("--check", action="store_true", help="verify the compiled extension imports cleanly")
    a = ap.parse_args(argv)

    mojo = shutil.which("mojo")
    if mojo is None:
        sibling = Path(sys.executable).resolve().parent / "mojo"
        if sibling.is_file():
            mojo = str(sibling)
    if mojo is None:
        raise SystemExit("mojo compiler not found on PATH; activate your Modular/Pixi or Mojo venv first")
    if not SRC.exists():
        raise SystemExit(f"missing Mojo bridge source: {SRC}")

    out = target_path()
    cmd = [mojo, "build", str(SRC), "--emit", "shared-lib", "-I", str(ROOT), "-o", str(out)]
    if not a.debug:
        cmd.append("-O3")
    print("+", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, cwd=ROOT, check=False)
    if res.returncode != 0:
        return res.returncode

    if a.check:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        mod = importlib.import_module("microtopos._native_mojo")
        print(f"loaded {mod.__file__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
