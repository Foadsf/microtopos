"""`microtopos-ctl`: send one command to a running MicroTopos window over its control socket (gui/control.py).

    microtopos-ctl status
    microtopos-ctl press "Reset mosaic"
    microtopos-ctl record on
    microtopos-ctl set-z 180 --direction up --result "#3"
    microtopos-ctl stepped on --divisions 2 --knob-um 10
    microtopos-ctl step-height 0 0 200 300  400 0 600 300
    microtopos-ctl calibrate-knob 102
    microtopos-ctl export gsf ~/height.gsf
    microtopos-ctl raw '{"cmd": "profile", "x0": 0, "y0": 0, "x1": 700, "y1": 0}'

Prints the reply's result as JSON; exit 0 when the window did it, 1 when it refused (the reason on stderr), 2 when
no window answered. Uses only the standard library (a Unix-domain socket; Windows named pipes are opened as files).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import tempfile
from pathlib import Path


def runtime_dir() -> Path:
    """Where control sockets and their pointer file live: $XDG_RUNTIME_DIR (per-user, mode 0700) where it exists."""
    base = os.environ.get("XDG_RUNTIME_DIR") if sys.platform.startswith("linux") else None
    return Path(base or tempfile.gettempdir()) / "MicroTopos"


def server_name(pid: int) -> str:
    """The window's QLocalServer name: a full socket path on POSIX, a pipe name on Windows."""
    if sys.platform == "win32":
        return f"microtopos-control-{pid}"
    return str(runtime_dir() / f"control-{pid}.sock")


def _find(pid: int | None) -> str:
    if pid is not None:
        return server_name(pid)
    pointer = runtime_dir() / "control-latest"
    if not pointer.exists():
        raise FileNotFoundError(f"no MicroTopos window with a control socket (no {pointer})")
    return pointer.read_text(encoding="utf-8").strip()


def _cancel_win32_io(f) -> None:
    """Cancel a pending synchronous read on a Windows pipe handle so `f.close()` does not block."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        import msvcrt

        handle = msvcrt.get_osfhandle(f.fileno())
        cancel = ctypes.windll.kernel32.CancelIoEx
        cancel.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cancel.restype = ctypes.c_int
        cancel(ctypes.c_void_p(handle), None)
    except (AttributeError, OSError, ValueError):
        pass


def _readline_with_timeout(f, timeout: float) -> bytes:
    """One blocking pipe read with a deadline. A Windows named pipe opened as a file has no timeout of its own,
    so the read runs on a daemon thread and on timeout pending I/O on the handle is cancelled with CancelIoEx so
    closing the pipe does not block behind the stuck read."""
    import queue
    import threading

    q: queue.Queue[bytes | BaseException] = queue.Queue()

    def _read():
        try:
            q.put(f.readline())
        except BaseException as e:  # noqa: BLE001 - report the failure to the waiting thread
            q.put(e)

    t = threading.Thread(target=_read, daemon=True)
    t.start()
    try:
        line = q.get(timeout=timeout)
    except queue.Empty as exc:
        _cancel_win32_io(f)
        t.join(timeout=1.0)
        raise TimeoutError(f"no reply within {timeout:g} s") from exc
    if isinstance(line, BaseException):
        raise line
    return line


def request(req: dict, pid: int | None = None, timeout: float = 30.0) -> dict:
    """Send one request, return the reply dict."""
    name = _find(pid)
    data = (json.dumps(req) + "\n").encode()
    if sys.platform == "win32":
        with open(rf"\\.\pipe\{name}", "r+b", buffering=0) as f:
            f.write(data)
            line = _readline_with_timeout(f, timeout)
    else:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(name)
            s.sendall(data)
            line = b""
            while not line.endswith(b"\n"):
                chunk = s.recv(65536)
                if not chunk:
                    break
                line += chunk
    return json.loads(line)


def _onoff(v: str) -> bool:
    if v.lower() in ("on", "true", "1", "yes"):
        return True
    if v.lower() in ("off", "false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("on or off")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="microtopos-ctl", description=__doc__.split("\n\n")[0])
    ap.add_argument("--pid", type=int, help="the window's process (default: the newest window)")
    ap.add_argument("--timeout", type=float, default=30.0)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("status", "help", "reset-mosaic"):
        sub.add_parser(name)
    p = sub.add_parser("buttons")
    p.add_argument("--all", action="store_true", help="also buttons on hidden tabs and pages")
    sub.add_parser("press").add_argument("text")
    p = sub.add_parser("check")
    p.add_argument("text")
    p.add_argument("on", type=_onoff)
    sub.add_parser("tab").add_argument("name")
    sub.add_parser("objective").add_argument("name")
    sub.add_parser("result").add_argument("id", help='"#N"')
    sub.add_parser("record").add_argument("on", type=_onoff)
    p = sub.add_parser("set-z")
    p.add_argument("travel_um", type=float)
    p.add_argument("--direction", default="unknown", choices=["up", "down", "unknown"])
    p.add_argument("--keep", action="store_true")
    p.add_argument("--result")
    p = sub.add_parser("export")
    p.add_argument("fmt", choices=["gsf", "tiff", "stl"])
    p.add_argument("path")
    p.add_argument("--result")
    p = sub.add_parser("stepped", help="stepped sweeps: on/off, divisions per step, typed knob scale")
    p.add_argument("on", nargs="?", type=_onoff)
    p.add_argument("--divisions", type=int)
    p.add_argument("--knob-um", dest="knob_um", type=float, help="µm per division (typed in: ESTIMATED)")
    p.add_argument("--travel-mm", dest="travel_mm", type=float,
                   help="the last sweep's dial travel, reading at Finish minus at Start (0 = not given)")
    p.add_argument("--frames-per-stop", dest="frames_per_stop", type=int,
                   help="frames averaged at each stop marked with Enter")
    p = sub.add_parser("step-height", help="step height A->B on the selected result; rectangles in µm")
    p.add_argument("a", type=float, nargs=4, metavar=("AX0", "AY0", "AX1", "AY1"))
    p.add_argument("b", type=float, nargs=4, metavar=("BX0", "BY0", "BX1", "BY1"))
    p.add_argument("--result")
    sub.add_parser("calibrate-knob", help="set the knob scale so the last step height equals this (µm)"
                   ).add_argument("reference_um", type=float)
    p = sub.add_parser("profile")
    for k in ("x0", "y0", "x1", "y1"):
        p.add_argument(k, type=float)
    p = sub.add_parser("exposure")
    p.add_argument("value", nargs="?", type=int)
    p.add_argument("--auto", action="store_true")
    sub.add_parser("size", help="capture size WxH of the current camera").add_argument("size")
    sub.add_parser("gain", help="analog gain of a camera that has one (1..15.75)").add_argument("value", type=float)
    sub.add_parser("screenshot").add_argument("path")
    sub.add_parser("raw").add_argument("json", help="a request object, e.g. '{\"cmd\": \"status\"}'")
    a = ap.parse_args(argv)

    if a.cmd == "raw":
        raw = a.json
    else:
        raw = None
    try:
        if raw is not None:
            req = json.loads(raw)  # a malformed raw request is "no answer", not a traceback (exit 2)
        else:
            req = {k: v for k, v in vars(a).items() if k not in ("pid", "timeout") and v is not None}
            if a.cmd in ("export", "screenshot"):
                req["path"] = str(Path(os.path.expanduser(req["path"])).absolute())
            if a.cmd == "buttons":
                req["all"] = bool(req.get("all"))
        reply = request(req, a.pid, a.timeout)
    except (OSError, ValueError) as e:
        print(f"microtopos-ctl: no answer: {e}", file=sys.stderr)
        sys.exit(2)
    if reply.get("ok"):
        print(json.dumps(reply.get("result"), indent=2, ensure_ascii=False, default=str))
        sys.exit(0)
    print(f"microtopos-ctl: {reply.get('error')}", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
