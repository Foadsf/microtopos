"""closeEvent (AP-11): a worker that ignores `cancel` must not hang the close forever.

The stuck job waits on an event the test controls. A watchdog timer releases it after 3 s, so on the base
branch (where the wait loop never exits) the close returns after ~3 s instead of hanging the harness; on the
fixed branch it returns after the patched 0.2 s wait. The assertion bound (2 s) separates the two.
"""

from __future__ import annotations

import threading
import time

import pyqtgraph as pg
import pytest
from PySide6.QtCore import QStandardPaths, QTimer
from PySide6.QtWidgets import QApplication

from microtopos.gui import main_window as mw_mod
from microtopos.gui.main_window import Job, MainWindow


@pytest.fixture(scope="module")
def qapp():
    QStandardPaths.setTestModeEnabled(True)
    app = QApplication.instance() or QApplication([])
    pg.setConfigOptions(imageAxisOrder="row-major")
    yield app


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "run"))
    w = MainWindow(simulator_only=True)
    w.show()
    for _ in range(20):
        qapp.processEvents()
    yield w
    for j in list(w.jobs):
        if j.isRunning():
            j.wait(30000)
    w.close()
    qapp.processEvents()


def test_close_returns_when_a_job_ignores_cancel(window, qapp, monkeypatch):
    monkeypatch.setattr(mw_mod, "CLOSE_JOB_WAIT_S", 0.2)
    release = threading.Event()

    def _stuck(progress=None, cancelled=None):
        release.wait(30)  # ignores `cancel`: a stuck serial/OpenCV call

    job = Job(_stuck, label="stuck job")
    window.jobs.append(job)
    job.start()
    for _ in range(100):
        if job.isRunning():
            break
        time.sleep(0.01)
    assert job.isRunning()
    QTimer.singleShot(3000, release.set)  # watchdog: never hang the harness, even on the base branch
    t0 = time.perf_counter()
    window.close()
    qapp.processEvents()
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"close took {elapsed:.1f} s with a job that ignores cancel"
    release.set()
    assert job.wait(5000)
    window.jobs.remove(job)
