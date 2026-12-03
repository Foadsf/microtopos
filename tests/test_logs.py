"""The log file (microtopos.logs): what the GUI and the engine did must be readable afterwards without screenshots."""

from __future__ import annotations

import logging
import threading

import numpy as np
import pytest

from microtopos import logs
from microtopos.calibration import CalibrationStore
from microtopos.live import LiveEngine
from microtopos.mosaic import Mosaic
from microtopos.optics import Objective


@pytest.fixture
def logfile(tmp_path):
    path = logs.setup(level="INFO", console=None, log_file=tmp_path / "mt.log", program="test")
    yield path
    root = logging.getLogger(logs.ROOT)
    for h in [h for h in root.handlers if getattr(h, logs._HANDLER_TAG, False)]:
        root.removeHandler(h)
        h.close()


def _text(path) -> str:
    for h in logging.getLogger(logs.ROOT).handlers:
        h.flush()
    return path.read_text(encoding="utf-8")


def test_engine_events_and_levels_reach_the_file(logfile):
    eng = LiveEngine(CalibrationStore(None), Objective("10x / 0.25", 10, 0.25))
    eng.log("sweep detected: 117 frames", 42)
    logging.getLogger("microtopos.camera").debug("v4l2-ctl: set sharpness=0")  # below the file's INFO level
    logging.getLogger("microtopos.camera").warning("v4l2-ctl: setting x=1 exited 255")
    text = _text(logfile)
    assert "test " in text and "started" in text  # the start line names program, version, Python, log path
    assert "INFO    MainThread     microtopos.live: #42 sweep detected: 117 frames" in text
    assert "microtopos.camera: v4l2-ctl: setting x=1 exited 255" in text and "WARNING" in text
    assert "sharpness=0" not in text


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")  # pytest's own hook sees it too
def test_uncaught_exception_in_a_thread_is_logged_with_its_traceback(logfile):
    def worker():
        raise ZeroDivisionError("boom in a worker")

    t = threading.Thread(target=worker, name="capture:test")
    t.start()
    t.join()
    text = _text(logfile)
    assert "CRITICAL" in text and "uncaught exception in thread capture:test" in text
    assert "Traceback (most recent call last)" in text and "ZeroDivisionError: boom in a worker" in text


def test_mosaic_tracking_decisions_are_logged(logfile):
    """Keyframes and loss of tracking are INFO records (the per-frame match details are DEBUG)."""
    rng = np.random.default_rng(3)
    world = rng.normal(128, 30, (400, 900)).astype(np.float32)
    world = np.clip(world, 0, 255)
    m = Mosaic()
    for x in range(0, 300, 12):
        m.track(world[100:280, x:x + 320])
    m.track(rng.normal(128, 30, (180, 320)).astype(np.float32))  # an unrelated view: tracking is lost
    text = _text(logfile)
    assert "microtopos.mosaic: keyframe 1 added at" in text
    assert "microtopos.mosaic: tracking lost at" in text


def test_unknown_level_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown log level"):
        logs.setup(level="LOUD", log_file=tmp_path / "x.log")
