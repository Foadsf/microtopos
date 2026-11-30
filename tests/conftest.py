"""Test-suite skip policy (one place).

A skip is legitimate only when a capability is absent from the machine (no OpenCL device, no Xvfb, an optional
package that is not installed). A skip must never turn a WRONG result into "not run".

* `require_opencl()` skips with the reason "no OpenCL device" when OpenCV has no usable OpenCL device. When the
  environment variable MICROTOPOS_REQUIRE_OPENCL=1 is set (CI on a runner that has an OpenCL runtime), the same
  condition FAILS instead, so a broken runtime cannot hide behind a skip.
* MICROTOPOS_STRICT_SKIPS=1 turns every skip whose reason does not match ALLOWED_SKIP_REASONS into a failure that
  quotes the reason (collection-time skips such as a module-level importorskip included).
"""

from __future__ import annotations

import gc
import os
import re
import shutil
import sys
import threading
import time

import cv2
import numpy as np
import pytest

# Reasons that describe an absent capability. Never add a reason that describes a wrong or diverging result.
ALLOWED_SKIP_REASONS = (
    r"^no OpenCL device$",
    r"^native Mojo extension not built ",  # optional native Mojo backend (built via tools/build_mojo.py)
    r"^needs Xvfb and a window manager ",  # a test that needs a real X server and window manager (Linux only)
    r"^Windows memory query ",  # a Windows-only API test on another platform
)


def skip_reason_allowed(reason: str) -> bool:
    return any(re.search(p, reason) for p in ALLOWED_SKIP_REASONS)


def _env_on(name: str) -> bool:
    return os.environ.get(name, "") == "1"


def opencl_device_available() -> bool:
    """True when OpenCV reports OpenCL and a default device can actually be created."""
    try:
        if not cv2.ocl.haveOpenCL():
            return False
        cv2.ocl.setUseOpenCL(True)
        cv2.UMat(np.zeros((8, 8), np.float32)).get()  # forces context/device creation
        return bool(cv2.ocl.Device.getDefault().available())
    except cv2.error:
        return False


def require_opencl() -> None:
    """Skip ("no OpenCL device") when there is no OpenCL device; fail instead when MICROTOPOS_REQUIRE_OPENCL=1."""
    if opencl_device_available():
        return
    if _env_on("MICROTOPOS_REQUIRE_OPENCL"):
        pytest.fail("MICROTOPOS_REQUIRE_OPENCL=1 but no usable OpenCL device was found", pytrace=False)
    pytest.skip("no OpenCL device")


def require_mojo():
    """Return compiled microtopos._native_mojo; skip when not built, or fail when MICROTOPOS_REQUIRE_MOJO=1."""
    from microtopos import backend

    mod = backend._load_mojo()
    if mod is not None:
        return mod
    if _env_on("MICROTOPOS_REQUIRE_MOJO"):
        pytest.fail("MICROTOPOS_REQUIRE_MOJO=1 but microtopos._native_mojo is not built", pytrace=False)
    pytest.skip("native Mojo extension not built (run python tools/build_mojo.py)")


@pytest.fixture(scope="session", autouse=True)
def _settings_away_from_the_user(tmp_path_factory):
    """No test may read or write the user's saved MicroTopos settings (on Windows: the registry, which
    QSettings.setPath does not redirect). The application reads MICROTOPOS_SETTINGS_DIR (main_window.app_settings);
    it is set for the whole session, subprocesses included, before any module- or session-scoped window exists."""
    previous = os.environ.get("MICROTOPOS_SETTINGS_DIR")
    os.environ["MICROTOPOS_SETTINGS_DIR"] = str(tmp_path_factory.mktemp("settings-session"))
    yield
    if previous is None:
        os.environ.pop("MICROTOPOS_SETTINGS_DIR", None)
    else:
        os.environ["MICROTOPOS_SETTINGS_DIR"] = previous


@pytest.fixture(autouse=True)
def _fresh_settings(tmp_path_factory, monkeypatch):
    """Every test starts from empty settings, so what one test's window saved (objective, exposure, layout) cannot
    change the result of another."""
    monkeypatch.setenv("MICROTOPOS_SETTINGS_DIR", str(tmp_path_factory.mktemp("settings")))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """After each test (once pytest has dropped its fixture values), delete the MicroTopos windows it closed. A
    closed top-level window is not deleted by Qt, and its signal connections keep it, its engine and its results
    alive: the suite grew by 100-380 MB per GUI test, to 10.6 GB on a 15 GB laptop, where the kernel's OOM killer
    then took other applications down (2026-11-28). Windows still shown (module-scoped fixtures) are left alone; a
    run that never imported the GUI is not touched."""
    yield
    mw = sys.modules.get("microtopos.gui.main_window")
    if mw is None:
        return
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    for w in app.topLevelWidgets():
        if isinstance(w, mw.MainWindow) and not w.isVisible():
            w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    gc.collect()


def started_threads() -> list[threading.Thread]:
    """Live threads started with `threading.Thread` (a source's capture thread, the live engine, a sweep consumer,
    an executor's worker). Threads that Qt or a library created natively and Python merely noticed are a different
    class (`_DummyThread`) and are not listed."""
    return [t for t in threading.enumerate() if type(t) is threading.Thread and t.is_alive()]


THREAD_GRACE_S = 10.0  # how long a thread that is stopping (a join that timed out, a sweep consumer) may take


def threads_left_running(before: set, grace_s: float | None = None) -> list[threading.Thread]:
    """Threads started since `before` that are still alive; a thread that is stopping gets `grace_s`."""
    deadline = time.monotonic() + (THREAD_GRACE_S if grace_s is None else grace_s)
    while True:
        left = [t for t in started_threads() if t not in before]
        if not left or time.monotonic() >= deadline:
            return left
        time.sleep(0.05)


@pytest.fixture(scope="module", autouse=True)
def _no_thread_outlives_its_module():
    """A thread that a test module starts and never stops is a failure of that module.

    A source or engine thread is a daemon that renders with OpenCV; still running when the interpreter exits, it made
    the process abort (exit 134 "terminate called without an active exception") on Linux after every test had passed."""
    before = set(started_threads())
    yield
    left = threads_left_running(before)
    if left:
        pytest.fail("threads started by this module are still running (a test swapped or dropped a source without "
                    f"stopping it): {sorted(t.name for t in left)}", pytrace=False)


@pytest.fixture
def opencl():
    """Fixture form of require_opencl(): the test runs only on a machine with an OpenCL device."""
    require_opencl()


@pytest.fixture
def mojo():
    """Fixture form of require_mojo(): returns microtopos._native_mojo when built, else capability-skips."""
    return require_mojo()


@pytest.fixture
def windows_memory_query():
    """For the test of the Windows-only memory query (ctypes GlobalMemoryStatusEx)."""
    if sys.platform != "win32":
        pytest.skip("Windows memory query is only available on Windows")


@pytest.fixture
def xvfb_and_window_manager():
    """For a test that needs a real X server and window manager: offscreen Qt maximises synchronously."""
    if not (shutil.which("xvfb-run") and shutil.which("metacity")):
        pytest.skip("needs Xvfb and a window manager (metacity): offscreen Qt maximises synchronously")


def _strict_outcome(rep, what: str) -> None:
    if not (_env_on("MICROTOPOS_STRICT_SKIPS") and rep.skipped):
        return
    if hasattr(rep, "wasxfail"):  # pytest reports an expected failure as "skipped"; it is judged by strict=True instead
        return
    reason = rep.longrepr[2] if isinstance(rep.longrepr, tuple) else str(rep.longrepr)
    reason = re.sub(r"^Skipped: ", "", reason)
    if not skip_reason_allowed(reason):
        rep.outcome = "failed"
        rep.longrepr = f"MICROTOPOS_STRICT_SKIPS: {what} skipped for a reason that is not an absent capability: {reason!r}"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    _strict_outcome(outcome.get_result(), "test")


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    _strict_outcome(outcome.get_result(), "collection")

