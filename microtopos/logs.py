"""Logging for the GUI and the command-line tools: the standard library's `logging`, set up once per process.

Every module logs to its own logger under "microtopos" (`logging.getLogger(__name__)`). `setup()` attaches:

* a rotating log file (always; INFO by default, DEBUG with --debug), so what the GUI did can be read afterwards
  without screenshots: the engine's event log, every message shown to the user, button presses, camera control
  writes and what the device answered, background jobs with their durations, and every uncaught exception with
  its traceback, in any thread;
* the console (stderr) only when asked (-v: INFO, --debug: DEBUG); otherwise the console stays quiet;
* `faulthandler` on a second file, so a crash inside Qt or OpenCV (no Python traceback) still leaves the stack of
  every thread behind.

The file lives in the per-user log folder (Linux: $XDG_STATE_HOME/MicroTopos/logs, ~/.local/state by default;
Windows: %LOCALAPPDATA%/MicroTopos/logs; macOS: ~/Library/Logs/MicroTopos), unless --log-file or
MICROTOPOS_LOG_FILE says otherwise. MICROTOPOS_LOG_LEVEL sets the level when no option does.
"""

from __future__ import annotations

import faulthandler
import logging
import logging.handlers
import os
import platform
import sys
import threading
from pathlib import Path

ROOT = "microtopos"
FORMAT = "%(asctime)s.%(msecs)03d %(levelname)-7s %(threadName)-14s %(name)s: %(message)s"
DATEFMT = "%Y-%m-%d %H:%M:%S"
MAX_BYTES = 5 * 1024 * 1024
BACKUPS = 5
_HANDLER_TAG = "_microtopos_handler"  # marks handlers setup() owns, so a second call replaces them

_fault_file = None  # kept open for faulthandler for the life of the process


def default_log_dir() -> Path:
    """The per-user log folder (see the module docstring); MICROTOPOS_LOG_DIR overrides it (the tests set it)."""
    if os.environ.get("MICROTOPOS_LOG_DIR"):
        return Path(os.environ["MICROTOPOS_LOG_DIR"])
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "MicroTopos" / "logs"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Logs" / "MicroTopos"
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return base / "MicroTopos" / "logs"


def _level(value) -> int:
    if isinstance(value, int):
        return value
    lvl = logging.getLevelNamesMapping().get(str(value).upper())
    if lvl is None:
        raise ValueError(f"unknown log level {value!r} (DEBUG, INFO, WARNING, ERROR)")
    return lvl


def setup(level: str | int | None = None, console: str | int | None = None, log_file: str | os.PathLike | None = None,
          program: str = "microtopos") -> Path:
    """Configure the "microtopos" loggers for this process and return the log file's path.

    level: the file's level (default MICROTOPOS_LOG_LEVEL, else INFO). console: the console's level, None for
    no console output. log_file: the file (default MICROTOPOS_LOG_FILE, else `<default_log_dir()>/<program>.log`).
    Calling it again replaces the handlers it attached before (tests, a second window)."""
    global _fault_file
    file_level = _level(level if level is not None else os.environ.get("MICROTOPOS_LOG_LEVEL", "INFO"))
    path = Path(log_file or os.environ.get("MICROTOPOS_LOG_FILE") or default_log_dir() / f"{program}.log")
    path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger(ROOT)
    for h in [h for h in root.handlers if getattr(h, _HANDLER_TAG, False)]:
        root.removeHandler(h)
        h.close()
    fmt = logging.Formatter(FORMAT, DATEFMT)
    fh = logging.handlers.RotatingFileHandler(path, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(file_level)
    setattr(fh, _HANDLER_TAG, True)
    root.addHandler(fh)
    levels = [file_level]
    if console is not None:
        ch = logging.StreamHandler(sys.stderr)
        ch.setFormatter(fmt)
        ch.setLevel(_level(console))
        setattr(ch, _HANDLER_TAG, True)
        root.addHandler(ch)
        levels.append(ch.level)
    root.setLevel(min(levels))
    root.propagate = False  # a host application's root handlers do not print our records twice

    if _fault_file is None:
        try:
            _fault_file = open(path.with_name(f"{program}-faults.log"), "a", encoding="utf-8")  # noqa: SIM115
            faulthandler.enable(_fault_file, all_threads=True)
        except OSError as e:
            root.warning("faulthandler not enabled: %s", e)
    _install_excepthooks()
    log = logging.getLogger(ROOT)
    from . import __version__

    log.info("%s %s started: Python %s, %s, pid %d, argv %s, log level file %s console %s, log %s",
             program, __version__, platform.python_version(), platform.platform(), os.getpid(), sys.argv,
             logging.getLevelName(file_level), "off" if console is None else logging.getLevelName(_level(console)),
             path)
    return path


def _install_excepthooks() -> None:
    """Log every uncaught exception, in the main thread and in any other thread, with its traceback, then hand it
    to the previous hook (so the console still shows it as before)."""
    log = logging.getLogger(ROOT + ".uncaught")
    if getattr(sys.excepthook, "_microtopos", False):
        return
    prev_sys, prev_thread = sys.excepthook, threading.excepthook

    def sys_hook(etype, value, tb):
        if not issubclass(etype, KeyboardInterrupt):
            log.critical("uncaught exception", exc_info=(etype, value, tb))
        prev_sys(etype, value, tb)

    def thread_hook(args):
        if args.exc_type is not SystemExit:
            log.critical("uncaught exception in thread %s", getattr(args.thread, "name", "?"),
                         exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
        prev_thread(args)

    sys_hook._microtopos = True
    sys.excepthook, threading.excepthook = sys_hook, thread_hook


def add_cli_options(ap) -> None:
    """--debug, --log-level and --log-file on an argparse parser (the GUI and the command-line tools)."""
    ap.add_argument("--debug", action="store_true", help="log at DEBUG level to the log file and the console")
    ap.add_argument("--log-level", metavar="LEVEL", help="log file level: DEBUG, INFO (default), WARNING, ERROR")
    ap.add_argument("--log-file", metavar="PATH", help=f"log file (default: {default_log_dir()}/<program>.log)")


def setup_from_args(args, program: str) -> Path:
    """setup() from the options add_cli_options added (and -v/--verbose where the parser has it)."""
    verbose = getattr(args, "verbose", False)
    level = "DEBUG" if args.debug else args.log_level
    console = "DEBUG" if args.debug else ("INFO" if verbose else None)
    return setup(level=level, console=console, log_file=args.log_file, program=program)
