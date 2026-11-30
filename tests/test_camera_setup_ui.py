"""Camera setup through the visible source, demo and advanced controls."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QStandardPaths, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QToolButton

from microtopos.gui import main_window
from microtopos.recording import RecordingWriter


@pytest.fixture
def open_window(monkeypatch):
    QStandardPaths.setTestModeEnabled(True)
    app = QApplication.instance() or QApplication([])
    pg.setConfigOptions(imageAxisOrder="row-major")
    monkeypatch.setattr(main_window, "list_cameras", list)
    windows = []

    def start(**kwargs):
        window = main_window.MainWindow(**kwargs)
        windows.append(window)
        window.show()
        app.processEvents()
        return window

    yield start
    for window in windows:
        window.close()
    app.processEvents()


def test_first_run_focus_sweep_is_available_on_the_camera_step(open_window):
    window = open_window()
    window.tabs.setCurrentIndex(1)
    sweep = next((button for button in window.demo_box.findChildren(QPushButton)
                  if button.text() == "Run focus sweep"), None)
    assert sweep is not None and sweep.isVisible()
    assert window.cmb_source.isVisible()
    assert window.cmb_source.mapToGlobal(window.cmb_source.rect().bottomLeft()).y() < (
        sweep.mapToGlobal(sweep.rect().topLeft()).y()
    )
    assert not window.sim_source.busy()
    QTest.mouseClick(sweep, Qt.LeftButton)
    assert window.sim_source.busy(), "the visible action must start a simulator sweep"
    assert window.tabs.tabText(window.tabs.currentIndex()) == "Live"


def test_camera_disclosure_preserves_rotation_and_stage_controls(open_window):
    window = open_window()
    toggle = next((button for button in window.findChildren(QToolButton)
                   if button.text() == "Advanced camera settings"), None)
    assert toggle is not None and toggle.isVisible()
    assert not window.sp_rot.isVisible()
    assert not window.cmb_stg.isVisible()
    toggle.setFocus(Qt.TabFocusReason)
    QTest.keyClick(toggle, Qt.Key_Space)
    assert window.sp_rot.isVisible() and window.cmb_stg.isVisible()
    window.sp_rot.setValue(12.5)
    assert window.p_live.rotation == 12.5
    QTest.mouseClick(toggle, Qt.LeftButton)
    assert not window.sp_rot.isVisible()
    QTest.mouseClick(toggle, Qt.LeftButton)
    assert window.sp_rot.isVisible() and window.sp_rot.value() == 12.5
    assert window.cmb_stg.currentText() == "Simulated stage"
    assert window.btn_stg_connect.isVisible()


def test_camera_step_describes_playback_and_switches_back_to_simulator(open_window, tmp_path):
    writer = RecordingWriter(tmp_path, "sim")
    writer.add(np.full((16, 16, 3), 20, np.uint8), seq=0, t=0.0)
    writer.close()
    window = open_window(replay=str(tmp_path))
    assert "Recording playback" in window.lbl_readback.text()
    assert not window.demo_box.isVisible()
    assert not window.cmb_res.isVisible()
    window.cmb_source.setCurrentIndex(0)
    assert window.demo_box.isVisible()
    assert window.lbl_readback.text() == "Simulator output 640×360"


def test_stage_raster_button_writes_simulated_tile(open_window, tmp_path, monkeypatch):
    import json
    import time

    factory = main_window.SimulatorSource
    monkeypatch.setattr(main_window, "SimulatorSource",
                        lambda seed, objective: factory(seed, objective, width=96, height=72))
    monkeypatch.setattr(main_window.QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    window = open_window(simulator_only=True, data_dir=tmp_path / 'calibration')
    assert not window.btn_raster.isEnabled()
    window.btn_stg_connect.click()
    until = time.monotonic() + 15
    while not window.btn_raster.isEnabled() and time.monotonic() < until:
        QTest.qWait(20)
    assert window.btn_raster.isEnabled()
    window.raster_rows.setValue(1)
    window.raster_cols.setValue(1)
    window.sp_stg_n.setValue(18)
    window.btn_raster.click()
    until = time.monotonic() + 90
    while window.btn_raster.text() == "Cancel raster" and time.monotonic() < until:
        QTest.qWait(20)
    path, = tmp_path.glob("raster-*/raster.json")
    manifest = json.loads(path.read_text())
    assert manifest["status"] == "complete"
    tile, = manifest["tiles"]
    assert (tile["x_um"], tile["y_um"], tile["frames"]) == (0, 0, 18)
    assert (path.parent / tile["folder"] / "height.tif").is_file()
