"""First-launch appearance and controls for inspecting a saved height map."""

import os
from contextlib import contextmanager

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QToolButton

from microtopos import export
from microtopos.gui import main_window
from microtopos.gui.theme import DARK, LIGHT


@pytest.fixture
def open_window(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(main_window, "list_cameras", list)

    @contextmanager
    def open_one():
        window = main_window.MainWindow(simulator_only=True, data_dir=tmp_path)
        try:
            window.show()
            window.timer.stop()
            app.processEvents()
            yield window
        finally:
            window.close()
            app.processEvents()

    return open_one


def test_light_first_launch_and_remembered_menu_choice(open_window):
    with open_window() as w:
        assert not w.dark_theme_action.isChecked()
        assert w.p_live.backgroundBrush().color().name() == LIGHT["surface"]
        w.dark_theme_action.trigger()
        assert w.p_live.backgroundBrush().color().name() == DARK["surface"]
    with open_window() as w:
        assert w.dark_theme_action.isChecked()
        assert w.p_live.backgroundBrush().color().name() == DARK["surface"]
        w.dark_theme_action.trigger()
    with open_window() as w:
        assert not w.dark_theme_action.isChecked()
        assert w.p_live.backgroundBrush().color().name() == LIGHT["surface"]


def test_open_height_map_then_inspect_and_cancel_an_exclusion(open_window, tmp_path, monkeypatch):
    path = tmp_path / "surface.npz"
    heights = np.arange(256, dtype=np.float32).reshape(16, 16)
    export.save_session(path, {
        "height": heights, "height_raw": heights, "edf": heights.astype(np.uint8), "edf_proc": heights,
        "sl_surface": heights, "confidence": np.full_like(heights, 0.75), "um_per_px": 0.25, "um_per_px_capture": 0.25,
        "z_unit": "um", "objective": "40x / 0.85", "valid_fraction": 1.0, "frames_used": 10,
        "frames_in": 10, "measure": "DoG band-pass",
    }, {})
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    with open_window() as w:
        w.tabs.setCurrentIndex(3)
        assert w.p_height.empty.isVisible()
        assert not w.cmb_height.isVisible()
        assert not w.prof_plot.isVisible()
        assert not w.p_height.bar.isVisible()
        action = next(a for a in w.findChildren(QAction) if a.shortcut() == QKeySequence.Open)
        action.trigger()
        assert w.toast.text().startswith("Opened "), w.toast.text()
        assert w.prof_plot.isVisible() and w.cmb_height.isVisible()
        legend = w.p_height.bar.getAxis("left")
        assert w.p_height.bar.isVisible() and legend.labelUnits == "µm"
        assert not w.btn_view_height.isVisible()
        assert not w.btn_mask.isVisible()
        w.cmb_height.setCurrentText("Confidence")
        assert legend.labelText == "confidence" and legend.labelUnits == ""
        np.testing.assert_array_equal(w.p_height.img.image, np.full_like(heights, 0.75))
        toggle = next(b for b in w.findChildren(QToolButton) if b.text() == "Height tools")
        toggle.setFocus()
        QTest.keyClick(toggle, Qt.Key_Space)
        assert w.btn_mask.isVisible()
        w.btn_mask.click()
        assert w.mask_roi.isVisible()
        QTest.keyClick(toggle, Qt.Key_Space)
        assert not w.mask_roi.isVisible() and not w.btn_tool_cancel.isVisible()
        w.cmb_height.setCurrentText("Unfiltered height")
        np.testing.assert_array_equal(w.p_height.img.image, heights)
        w.tabs.setCurrentIndex(0)
        assert w.btn_view_height.isVisible()


def test_export_uses_selected_layer_profile_and_printable_report(open_window, tmp_path, monkeypatch):
    import tifffile

    path = tmp_path / "reference.npz"
    heights = np.arange(256, dtype=np.float32).reshape(16, 16)
    confidence = np.full_like(heights, 0.75)
    export.save_session(path, {
        "height": heights, "height_raw": heights, "edf": heights.astype(np.uint8), "edf_proc": heights,
        "sl_surface": heights / 10, "confidence": confidence, "um_per_px": 0.25, "um_per_px_capture": 0.25,
        "z_unit": "um", "objective": "40x / 0.85", "valid_fraction": 1.0, "frames_used": 10,
        "frames_in": 10, "measure": "DoG band-pass",
    }, {})
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    with open_window() as w:
        actions = {a.text(): a for a in w.findChildren(QAction)}
        assert not w.export_menu.isEnabled()
        w._load_session()
        assert w.export_menu.isEnabled()
        w.cmb_height.setCurrentText("Confidence")
        monkeypatch.setattr(w, "_save_path", lambda title, name, filt: str(tmp_path / name))
        monkeypatch.setattr(w, "_confirm_export", lambda *args: True)
        actions["TIFF height map…"].trigger()
        np.testing.assert_array_equal(tifffile.imread(tmp_path / "height.tif"), confidence)
        assert not w.mesh_action.isEnabled()
        actions["Displayed profile (.csv)…"].trigger()
        profile = np.genfromtxt(tmp_path / "profile.csv", delimiter=",", skip_header=1)
        assert (profile[:, 1] == 0.75).all() and profile[-1, 0] > 2
        actions["Printable report (.pdf)…"].trigger()
        assert (tmp_path / "report.pdf").read_bytes().startswith(b"%PDF-")
        w.cmb_height.setCurrentText("Unfiltered height")
        actions["TIFF height map…"].trigger()
        np.testing.assert_array_equal(tifffile.imread(tmp_path / "height.tif"), heights)
