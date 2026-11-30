"""Exercise the running window's file actions with actual recordings and third-party TIFF files."""

import hashlib
import json
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QFileDialog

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


def _action(window, text):
    return next(a for a in window.menuBar().findChildren(QAction) if text in a.text().replace("&", ""))


def _wait_until(check, window):
    deadline = time.monotonic() + 35
    while not check() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(.01)
    assert check(), window.toast.text()


def test_open_recording_and_batch_from_file_menu(window, monkeypatch, tmp_path):
    folder, dest = tmp_path / "rec", tmp_path / "results"
    dest.mkdir()
    writer = RecordingWriter(folder, "saved-camera")
    for i in range(3):
        writer.add(np.full((32, 36, 3), 12 + i, np.uint8), seq=i, t=i / 10)
    writer.close()
    recording_dialogs = iter((folder, tmp_path, folder, dest))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(next(recording_dialogs)))
    _action(window, "Open recording").trigger()
    assert window.source.folder == folder and window.source.total_frames == 3
    assert window.source.camera_name == "saved-camera" and window.replay_widget.isVisible()
    _action(window, "Open recording").trigger()
    assert window.source.folder == folder and "Cannot open recording" in window.toast.text()
    _action(window, "Run batch analysis").trigger()
    summary = dest / "batch.json"
    _wait_until(lambda: summary.exists() and not window.jobs, window)
    saved = json.loads(summary.read_text(encoding="utf8"))
    assert saved["frames"] == 3 and saved["sweeps"] == [] and saved["corrupt_frames"] == 0
    assert saved["manifest_sha256"] == hashlib.sha256((folder / "frames.json").read_bytes()).hexdigest()
    assert "0 of 0 sweeps" in window.toast.text()


def _stack():
    rng = np.random.default_rng(31)
    texture = rng.uniform(-1, 1, (64, 96))
    centre = np.where(np.indices(texture.shape)[1] < 48, 4., 9.)
    return np.array([32768 + 30000 * texture * np.exp(-0.5 * ((z - centre) / 1.9) ** 2)
                     for z in range(15)], dtype=np.uint16)


def test_ome_import_reconstructs_height_in_supplied_units(window, monkeypatch, tmp_path):
    path = tmp_path / "focus.ome.tif"
    tifffile.imwrite(path, _stack(), metadata={"axes": "ZYX", "PhysicalSizeX": 800., "PhysicalSizeXUnit": "nm",
                                              "PhysicalSizeY": .8, "PhysicalSizeYUnit": "µm",
                                              "PhysicalSizeZ": 500., "PhysicalSizeZUnit": "nm"})
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    QTimer.singleShot(0, lambda: QApplication.activeModalWidget().accept())
    _action(window, "Import TIFF").trigger()
    _wait_until(lambda: window.result is not None, window)
    r = window.result
    assert r["stack_file"] == str(path) and window.history[0] is r
    assert r["z_values"] == [i / 2 for i in range(15)] and r["um_per_px"] == pytest.approx(.8)
    left, right = (np.nanmedian(r["height"][15:-15, s]) for s in (slice(12, 34), slice(64, 84)))
    assert right - left == pytest.approx(2.5, abs=.08)
    assert "Imported stack" in window.report.toPlainText()


def test_unlabelled_stack_requires_spacing_and_accepts_descending_z(window, monkeypatch, tmp_path):
    path = tmp_path / "third-party.tif"
    tifffile.imwrite(path, _stack(), metadata=None, photometric="minisblack")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    initial = []

    def enter_spacing():
        dialog = QApplication.activeModalWidget()
        ok = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)
        initial.append(ok.isEnabled())
        dialog.pixel.setValue(.8)
        dialog.step.setValue(-.5)
        ok.click()

    QTimer.singleShot(0, enter_spacing)
    _action(window, "Import TIFF").trigger()
    assert initial == [False]
    _wait_until(lambda: window.result is not None, window)
    r = window.result
    assert r["z_values"] == [i / 2 for i in range(-14, 1)]
    assert np.nanmedian(r["height"][15:-15, 64:84]) - np.nanmedian(r["height"][15:-15, 12:34]) == pytest.approx(-2.5, abs=.08)


@pytest.mark.parametrize(("metadata", "message"), [
    ({"axes": "TYX"}, "found TYX"),
    ({"axes": "ZYX", "PhysicalSizeX": .5, "PhysicalSizeY": 1.}, "square pixels"),
])
def test_stack_refuses_time_axes_and_unequal_pixel_sizes(window, monkeypatch, tmp_path, metadata, message):
    path = tmp_path / "bad.ome.tif"
    tifffile.imwrite(path, _stack(), metadata=metadata)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    _action(window, "Import TIFF").trigger()
    assert message in window.toast.text() and window.result is None

