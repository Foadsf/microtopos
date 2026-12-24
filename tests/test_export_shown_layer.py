"""File › Export: the height layer the Height tab shows, and the plotted profile as CSV. The maps are planes with known
coefficients, so every exported value has a closed form."""

import csv
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import tifffile
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from microtopos import export
from microtopos.gui import main_window
from microtopos.gui.control import _qpoint

UM = 0.25  # µm per pixel
H, W = 40, 60
Y, X = np.mgrid[:H, :W].astype(np.float32) * UM
UNFILTERED = 3.0 + 0.4 * X - 0.2 * Y  # µm
FILTERED = 0.05 * X + 0.1 * Y
CONFIDENCE = 0.2 + 0.04 * X


@pytest.fixture
def window(monkeypatch, tmp_path):
    """A window with an opened session, whose dialogs save to tmp_path and confirm."""
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(main_window, "list_cameras", list)
    unfiltered = UNFILTERED.copy()
    unfiltered[:, 32:36] = np.nan  # no depth from 8 to 8.75 µm
    export.save_session(tmp_path / "s.npz", {
        "height": unfiltered, "height_raw": unfiltered, "edf": np.zeros((H, W), np.uint8), "edf_proc": FILTERED,
        "sl_surface": FILTERED, "confidence": CONFIDENCE, "um_per_px": UM, "um_per_px_capture": UM, "z_unit": "um",
        "objective": "40x / 0.85", "valid_fraction": 1.0, "frames_used": 10, "frames_in": 10, "measure": "DoG band-pass",
        "form_name": "plane", "lambda_s_um": 0.8, "lambda_c_um": 0.0}, {})
    w = main_window.MainWindow(simulator_only=True, data_dir=tmp_path / "data")
    w.show()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(tmp_path / "s.npz"), ""))
    w._load_session()
    assert w.result is not None, w.toast.text()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda _parent, _title, name, _filt: (
        str(tmp_path / os.path.basename(name)), ""))
    w.said = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: w.said.append(box.text()) or QMessageBox.Save)
    yield w
    w.close()
    app.processEvents()


def export_action(w, text):
    next(a for a in w.findChildren(QAction) if a.text() == text).trigger()


@pytest.mark.parametrize(("shown", "exported", "surface"), [
    ("Unfiltered height", "Unfiltered height", UNFILTERED), ("Filtered height", "Filtered height", FILTERED),
    ("Confidence", "Filtered height", FILTERED)])
def test_height_exports_follow_the_height_tab_and_name_the_layer(window, tmp_path, shown, exported, surface):
    window.cmb_height.setCurrentText(shown)
    export_action(window, "TIFF height map…")
    export_action(window, "Gwyddion height map (.gsf)…")
    tif = tifffile.imread(tmp_path / "height.tif")
    ok = np.isfinite(tif)
    np.testing.assert_allclose(tif[ok], surface[ok], atol=1e-5)
    assert ok.mean() == pytest.approx(1 - 4 / W if exported == "Unfiltered height" else 1)
    _meta, gsf = export.read_gwyddion_gsf(tmp_path / "height.gsf")
    np.testing.assert_allclose(gsf[ok], surface[ok] * 1e-6, atol=1e-11)
    assert all(text.startswith(f"<b>{exported}: ") for text in window.said) and len(window.said) == 2
    info = json.loads((tmp_path / "height.json").read_text(encoding="utf-8"))
    assert info["layer"] == exported
    # what was not applied to the unfiltered height is not recorded for it
    assert (info.get("form_name"), info.get("lambda_s_um")) == (
        ("plane", 0.8) if exported == "Filtered height" else (None, None))


def test_the_control_socket_still_exports_the_filtered_layer(window, tmp_path):
    from microtopos.gui.control import ControlServer

    window.cmb_height.setCurrentText("Unfiltered height")
    ControlServer(window).cmd_export("tiff", str(tmp_path / "ctl.tif"))
    np.testing.assert_allclose(tifffile.imread(tmp_path / "ctl.tif"), FILTERED, atol=1e-6)
    assert json.loads((tmp_path / "ctl.json").read_text(encoding="utf-8"))["layer"] == "Filtered height"


@pytest.mark.parametrize(("shown", "column", "a", "b", "c"), [
    ("Unfiltered height", "height_um", 3.0, 0.4, -0.2), ("Filtered height", "height_um", 0.0, 0.05, 0.1),
    ("Confidence", "confidence", 0.2, 0.04, 0.0)])
def test_the_profile_csv_holds_the_plotted_layer_along_the_line(window, tmp_path, shown, column, a, b, c):
    window.cmb_height.setCurrentText(shown)
    p0, p1 = (2.0, 1.0), (12.0, 8.5)  # µm; 12.5 µm apart
    for handle, p in zip(window.prof_roi.getHandles(), (p0, p1), strict=True):
        window.prof_roi.movePoint(handle, window.prof_roi.mapFromParent(_qpoint(*p)))
    export_action(window, "Profile (.csv)…")
    with open(tmp_path / "profile.csv", encoding="utf-8", newline="") as f:
        head, *rows = csv.reader(f)
    assert head == ["distance_um", "x_um", "y_um", column] and len(rows) == 50  # one point per pixel length
    d, x, y = np.array([[float(v) for v in row[:3]] for row in rows]).T
    assert (d[0], d[-1]) == (0.0, pytest.approx(12.5, abs=1e-3))
    np.testing.assert_allclose(x, p0[0] + 0.8 * d, atol=1e-3)
    np.testing.assert_allclose(y, p0[1] + 0.6 * d, atol=1e-3)
    empty = np.array([row[3] == "" for row in rows])
    # bilinear sampling needs both neighbours: from the last valid column at 7.75 µm to the next one at 9 µm
    np.testing.assert_array_equal(empty, (x > 7.75) & (x < 9.0) if shown == "Unfiltered height" else np.zeros(50, bool))
    v = np.array([float(row[3]) for row, e in zip(rows, empty, strict=True) if not e])
    np.testing.assert_allclose(v, (a + b * x + c * y)[~empty], atol=2e-3)
    info = json.loads((tmp_path / "profile.json").read_text(encoding="utf-8"))
    assert info["layer"] == shown and info["points"] == 50
    assert info["start_um"] == pytest.approx(p0, abs=1e-3) and info["end_um"] == pytest.approx(p1, abs=1e-3)


def test_a_profile_line_outside_the_map_exports_nothing(window, tmp_path):
    window.prof_roi.setPos(1000.0, 1000.0)
    export_action(window, "Profile (.csv)…")
    assert "outside the image" in window.toast.text() and not (tmp_path / "profile.csv").exists()
