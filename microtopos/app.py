"""Command-line entry point: `uv run microtopos [--simulator]`."""

from __future__ import annotations

import argparse
import sys

from . import __version__

# harmless Qt warnings that otherwise flood the console (window-manager size hints, XCB/Wayland notes)
_QT_NOISE = ("propagateSizeHints", "QXcbConnection", "Wayland does not support", "requestActivate")


def _quiet_qt(verbose: bool):
    """Route Qt's own messages into the log ("microtopos.qt"); the harmless noise (_QT_NOISE) and Qt debug output
    at DEBUG. Without -v, real Qt warnings still reach the console as before."""
    import logging

    from PySide6.QtCore import QtMsgType, qInstallMessageHandler

    log = logging.getLogger("microtopos.qt")
    levels = {QtMsgType.QtDebugMsg: logging.DEBUG, QtMsgType.QtInfoMsg: logging.INFO,
              QtMsgType.QtWarningMsg: logging.WARNING, QtMsgType.QtCriticalMsg: logging.ERROR,
              QtMsgType.QtFatalMsg: logging.CRITICAL}

    def handler(kind, _ctx, msg):
        noise = kind == QtMsgType.QtDebugMsg or any(n in msg for n in _QT_NOISE)
        log.log(logging.DEBUG if noise else levels.get(kind, logging.WARNING), "%s", msg)
        if not verbose and not noise:
            sys.stderr.write(msg + "\n")

    qInstallMessageHandler(handler)


def main():
    from . import logs, safe_console

    safe_console()
    ap = argparse.ArgumentParser(description="MicroTopos: live stitching, shape from focus and surface metrology")
    ap.add_argument("--simulator", action="store_true", help="ignore cameras, use the synthetic specimen")
    ap.add_argument("--replay", metavar="DIR", help="play back a recording made with microtopos-record")
    ap.add_argument("--selftest", nargs=argparse.REMAINDER, metavar="ARGS",
                    help="run the ground-truth self-test (e.g. --selftest --quick --gui) and exit")
    ap.add_argument("--batch", nargs=argparse.REMAINDER, metavar="ARGS",
                    help="reconstruct every sweep of a recording offline (RECORDING OUTDIR [options]) and exit")
    ap.add_argument("--bench", nargs=argparse.REMAINDER, metavar="ARGS",
                    help="benchmark the CPU and OpenCL focus measure on this computer and exit")
    ap.add_argument("-v", "--verbose", action="store_true", help="also print the log (INFO) to the console")
    logs.add_cli_options(ap)
    ap.add_argument("--no-control", action="store_true",
                    help="do not open the control socket (microtopos-ctl drives the window through it)")
    ap.add_argument("--version", action="version", version=f"MicroTopos {__version__}")
    args = ap.parse_args()
    if args.selftest is not None:
        from .selftest import main as selftest_main

        selftest_main(args.selftest)
        return  # both selftest and batch exit themselves (SystemExit), but a future main that returns normally
    if args.batch is not None:  # must not fall through to the GUI: the help text promises "and exit"
        from .batch import main as batch_main

        batch_main(args.batch)
        return
    if args.bench is not None:
        from .backend import main as bench_main

        bench_main(args.bench)
        sys.exit(0)
    logs.setup_from_args(args, "microtopos")
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication

    pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)
    _quiet_qt(args.verbose)
    app = QApplication(sys.argv)
    app.setApplicationName("MicroTopos")
    app.setOrganizationName("MicroTopos")
    from .gui.main_window import MainWindow

    w = MainWindow(simulator_only=args.simulator or bool(args.replay), replay=args.replay, verbose=args.verbose)
    if not args.no_control:
        from .gui.control import ControlServer

        w.control = ControlServer(w)
        w.control.start()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
