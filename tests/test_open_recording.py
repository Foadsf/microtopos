"""File › Open recording…: a recorded folder becomes the source of the running window."""

import json
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QFileDialog

from microtopos.gui import main_window
from microtopos.recording import RecordingWriter


@pytest.fixture
def window(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(main_window, "list_cameras", list)
    w = main_window.MainWindow(simulator_only=True, data_dir=tmp_path / "data")
    w.show()
    app.processEvents()
    yield w
    w.close()
    app.processEvents()


def record(folder, first, n=3):
    writer = RecordingWriter(folder, "saved-camera")
    for i in range(n):
        writer.add(np.full((32, 48, 3), first + i, np.uint8), seq=i, t=i / 20)
    writer.close()
    return folder


def open_folder(w, monkeypatch, folder):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(folder))
    next(a for a in w.findChildren(QAction) if a.text() == "Open &recording…").trigger()


def engine_reaches(w, grey):
    """Whether the engine's newest preview becomes a frame of this grey value."""
    end = time.monotonic() + 20
    while time.monotonic() < end:
        QApplication.processEvents()
        preview = w.engine.snapshot().preview
        if preview is not None and abs(float(np.median(preview)) - grey) < 0.5:
            return True
        time.sleep(0.01)
    return False


def test_the_engine_gets_the_frames_of_the_recording_that_was_opened(window, monkeypatch, tmp_path):
    w = window
    w.tabs.setCurrentIndex(3)
    open_folder(w, monkeypatch, record(tmp_path / "a", 40))
    assert engine_reaches(w, 42) and w.engine.source is w.source
    assert w.replay_widget.isVisible() and w.replay_seek.maximum() == 2 and w.tabs.currentIndex() == 0
    # a second recording takes the place of the first in the Source list, with its own length
    open_folder(w, monkeypatch, record(tmp_path / "b", 90, n=6))
    assert engine_reaches(w, 95) and w.replay_seek.maximum() == 5
    names = [w.cmb_source.itemText(i) for i in range(w.cmb_source.count())]
    assert names == ["Simulator (synthetic specimen)", f"Recording: {tmp_path / 'b'}"]
    assert w.cmb_source.currentIndex() == 1
    # away and back through the Source list plays the recording opened last
    w.cmb_source.setCurrentIndex(0)
    assert w.source is w.sim_source and not w.replay_widget.isVisible()
    w.cmb_source.setCurrentIndex(1)
    assert engine_reaches(w, 95)


def test_a_folder_that_is_no_recording_leaves_the_source_running(window, monkeypatch, tmp_path):
    w = window
    before = w.source
    open_folder(w, monkeypatch, tmp_path)
    assert "Recording not opened" in w.toast.text() and "frames.json" in w.toast.text()
    assert w.source is before and before._thread.is_alive() and w.cmb_source.count() == 1


def test_a_source_that_does_not_stop_is_kept_and_the_list_says_so(window, monkeypatch, tmp_path):
    w = window
    before = w.source
    with monkeypatch.context() as m:
        m.setattr(before, "stop", lambda: False)
        open_folder(w, m, record(tmp_path / "a", 40))
    assert w.source is before and w.replay is None
    assert [w.cmb_source.itemText(i) for i in range(w.cmb_source.count())] == ["Simulator (synthetic specimen)"]
    assert w.cmb_source.currentIndex() == 0


def test_what_is_wrong_with_a_recording_is_said_when_it_opens(window, monkeypatch, tmp_path):
    folder = record(tmp_path / "a", 40)
    manifest = json.loads((folder / "frames.json").read_text(encoding="utf-8"))
    manifest["complete"] = False
    (folder / "frames.json").write_text(json.dumps(manifest), encoding="utf-8")
    open_folder(window, monkeypatch, folder)
    assert "Playing 3 frames" in window.toast.text() and "not closed cleanly" in window.toast.text()
