"""V4L2Controls (AP-8, AP-15): no lock is held across a v4l2-ctl call, and one failed control does not
discard the controls that were already applied."""

from __future__ import annotations

import subprocess
import threading
import time

import pytest

from microtopos.camera import V4L2Controls


@pytest.fixture
def controls(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/v4l2-ctl" if name == "v4l2-ctl" else None)
    return V4L2Controls("/dev/video0")


_LIST = ("exposure_time_absolute 0x009a0902 (int) : min=1 max=10000 step=1 default=300 value=300\n"
         "gain 0x00980913 (int) : min=0 max=100 step=1 default=0 value=0\n")


def test_list_does_not_hold_the_lock_across_the_subprocess(monkeypatch, controls):
    """While list() waits on a slow v4l2-ctl, another thread must be able to take the lock at once: the lock
    only guards the short state update."""
    started = threading.Event()

    def slow(*a, **k):
        started.set()
        time.sleep(0.5)
        return subprocess.CompletedProcess(a[0], 0, stdout=_LIST, stderr="")

    monkeypatch.setattr(subprocess, "run", slow)
    got = {}
    t = threading.Thread(target=lambda: got.setdefault("r", controls.list()))
    t.start()
    assert started.wait(2)
    t0 = time.perf_counter()
    acquired = controls._lock.acquire(timeout=2)
    took = time.perf_counter() - t0
    if acquired:
        controls._lock.release()
    t.join(2)
    assert acquired and took < 0.4, "list() held the lock across the subprocess call"
    assert got["r"]["gain"]["value"] == 0


def test_set_continues_after_a_failure_and_reports_what_stuck(monkeypatch, controls):
    """The second control's v4l2-ctl call raises; the first control was applied and the third is still tried,
    and the real list() read-back reports the values while preserving the failure in last_error."""
    calls = []
    list_out = _LIST + "brightness 0x00980900 (int) : min=0 max=100 step=1 default=0 value=7\n"

    def fake_run(argv, **k):
        calls.append(argv[-1])
        if argv[-1] == "--list-ctrls":
            return subprocess.CompletedProcess(argv, 0, stdout=list_out, stderr="")
        if "gain" in argv[-1]:
            raise subprocess.TimeoutExpired(argv, 3)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    got = controls.set(exposure_time_absolute=300, gain=50, brightness=7)
    assert calls == [
        "--set-ctrl=exposure_time_absolute=300",
        "--set-ctrl=gain=50",
        "--set-ctrl=brightness=7",
        "--list-ctrls",
    ]
    assert got == {"exposure_time_absolute": 300, "gain": 0, "brightness": 7}
    assert controls.last_error  # preserved even though the follow-up list() succeeded
