"""Workspace round trips through File actions and the crash recovery of an interrupted GUI process."""
import os
import signal
import subprocess
import sys
import textwrap

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu, QMessageBox

from microtopos import export
from microtopos.gui.main_window import MainWindow


@pytest.fixture
def window(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr("microtopos.gui.main_window.list_cameras", lambda: [])
    w = MainWindow(simulator_only=True, data_dir=tmp_path)
    w.show()
    app.processEvents()
    yield w
    w.close()


def surface(offset):
    h = np.arange(256, dtype=np.float32).reshape(16, 16) + offset
    return {"label": f"map {offset}", "height": h, "height_raw": h, "edf": h.astype(np.uint8), "edf_proc": h,
            "watershed_labels": h.astype(np.int32), "sl_surface": h, "confidence": np.full_like(h, .75),
            "um_per_px": .25, "um_per_px_capture": .25, "z_unit": "um", "objective": "40x / 0.85",
            "valid_fraction": 1.0, "frames_used": 10, "frames_in": 10, "measure": "DoG band-pass"}


def action(w, shortcut):
    return next(a for a in w.findChildren(QAction) if a.shortcut() == shortcut)


def submenu(w, title):
    menu = next(m for m in w.findChildren(QMenu) if m.title() == title)
    menu.aboutToShow.emit()
    return menu


def test_file_session_keeps_every_map_selection_and_recent_path(window, monkeypatch, tmp_path):
    w = window
    for offset in (2, 7):
        r = surface(offset)
        w._set_result(r)
        w._remember(r)
    w.cmb_hist.setCurrentIndex(1)
    dst = tmp_path / "two.npz"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(dst), ""))
    action(w, QKeySequence.Save).trigger()
    recent = submenu(w, "Recent sessions")
    assert [a.text() for a in recent.actions()] == [str(dst)]
    w.cmb_hist.setCurrentIndex(0)
    recent.actions()[0].trigger()
    assert w.cmb_hist.currentIndex() == 1
    assert [r["label"] for r in w.history] == ["map 7", "map 2"]
    np.testing.assert_array_equal(w.p_height.img.image, surface(2)["height"])
    w.cmb_hist.setCurrentIndex(0)
    np.testing.assert_array_equal(w.p_height.img.image, surface(7)["height"])
    np.testing.assert_array_equal(w.result["watershed_labels"], surface(7)["watershed_labels"])

    # A bad nonselected map must fail before even the selected map or the history changes.
    bad = tmp_path / "bad.npz"
    valid, broken = surface(10), surface(99)
    broken["confidence"] = np.ones((1, 1))
    export.save_session(bad, valid, {}, history=[valid, broken])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(bad), ""))
    action(w, QKeySequence.Open).trigger()
    assert "Could not open session" in w.toast.text()
    np.testing.assert_array_equal(w.p_height.img.image, surface(7)["height"])
    assert w.cmb_hist.count() == 2


def test_close_cancel_and_cancelled_save_keep_unsaved_result(window, monkeypatch):
    w = window
    r = surface(3)
    w._set_result(r)
    w._remember(r)
    for choice in (QMessageBox.Cancel, QMessageBox.Save):
        monkeypatch.setattr(QMessageBox, "question", lambda *a, answer=choice: answer)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: ("", ""))
        assert not w.close() and w.isVisible()
        np.testing.assert_array_equal(w.result["height"], surface(3)["height"])
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Discard)
    assert w.close()


def test_recover_autosave_from_process_that_exited_without_closing(window, tmp_path):
    a, b = surface(17), surface(29)
    src = tmp_path / "source.npz"
    export.save_session(src, a, {}, history=[a, b])
    code = """
        import os, signal, sys, time
        from pathlib import Path
        from PySide6.QtWidgets import QApplication
        from microtopos.gui import main_window
        main_window.list_cameras = lambda: []
        app = QApplication([])
        w = main_window.MainWindow(simulator_only=True, data_dir=Path(sys.argv[1]))
        w._open_session(sys.argv[2])
        assert len(w.history) == 2, w.toast.text()
        w.cmb_hist.setCurrentIndex(1)
        w.autosave_timer.setSingleShot(True)
        w.autosave_timer.start(10)
        deadline = time.monotonic() + 15
        while w._autosaved_session is None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.01)
        assert w._recovery_path.is_file()
        os.kill(os.getpid(), signal.SIGTERM)
    """
    crash = subprocess.run([sys.executable, "-c", textwrap.dedent(code), str(tmp_path), str(src)],
                           check=False, capture_output=True, text=True, timeout=90)
    assert crash.returncode == (signal.SIGTERM if os.name == "nt" else -signal.SIGTERM), crash.stderr
    recover = submenu(window, "Recover autosave")
    assert len(recover.actions()) == 1 and recover.actions()[0].isEnabled()
    recover.actions()[0].trigger()
    assert window.cmb_hist.currentIndex() == 1 and window.cmb_hist.count() == 2, window.toast.text()
    np.testing.assert_array_equal(window.p_height.img.image, b["height"])
    window.cmb_hist.setCurrentIndex(0)
    np.testing.assert_array_equal(window.p_height.img.image, a["height"])
    assert not submenu(window, "Recover autosave").actions()[0].isEnabled()  # recovery is owned by this window
    assert window.close()
    assert not list(window._recovery_path.parent.glob("workspace-*.npz"))
