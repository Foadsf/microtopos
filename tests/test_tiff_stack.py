"""Import a focus stack from a TIFF file, through the File menu and the import dialog.

The stacks are made here from a closed form, not with the app's optics: a random texture whose contrast at focus
position z is exp(-(z - h)² / 2 s²) around a surface of known height h."""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QFileDialog

from microtopos import fieldcurvature, objectives, tiff_stack, zstack
from microtopos.gui import main_window

UP, DOWN = 1, -1
STEP_UM = 2.5  # height of the right half above the left
STEEP = 0.5  # µm between planes
N = 25


def stack(z, top=65535, dtype=np.uint16):
    """Planes at the focus positions z: left half in focus at 4 µm, right half at 4 + STEP_UM."""
    texture = np.random.default_rng(31).uniform(-1, 1, (72, 112))
    h = np.where(np.arange(112) < 56, 4.0, 4.0 + STEP_UM)
    return np.stack([np.rint(top * (0.5 + 0.45 * texture * np.exp(-0.5 * ((v - h) / 1.5) ** 2))) for v in z]).astype(dtype)


Z = np.arange(N) * STEEP


def step_of(r):
    h = r["height"]
    assert np.isfinite(h[12:-12, 12:44]).mean() > 0.9 and np.isfinite(h[12:-12, 68:100]).mean() > 0.9
    return float(np.nanmedian(h[12:-12, 68:100]) - np.nanmedian(h[12:-12, 12:44]))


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


def import_file(w, monkeypatch, path, answer):
    """File › Import TIFF focus stack… on `path`; answer(dialog) fills the dialog in and is called while it is open."""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    QTimer.singleShot(0, lambda: answer(QApplication.activeModalWidget()))
    next(a for a in w.findChildren(QAction) if a.text() == "&Import TIFF focus stack…").trigger()


def wait_for_result(w):
    end = time.monotonic() + 60
    while (w.result is None or w.jobs) and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert w.result is not None, w.toast.text()
    return w.result


def test_ome_stack_uses_the_files_spacing_and_asks_for_the_direction(window, monkeypatch, tmp_path):
    path = tmp_path / "focus.ome.tif"
    tifffile.imwrite(path, stack(Z), metadata={"axes": "ZYX", "PhysicalSizeX": 800.0, "PhysicalSizeXUnit": "nm",
                                               "PhysicalSizeY": 0.8, "PhysicalSizeYUnit": "µm",
                                               "PhysicalSizeZ": 500.0, "PhysicalSizeZUnit": "nm"})
    seen = []

    def answer(dlg):
        seen.append((dlg.pixel.value(), dlg.step.value(), dlg.direction.currentText()))
        dlg.direction.setCurrentText(next(k for k, v in main_window.DIRECTIONS.items() if v == DOWN))
        dlg.ok.click()

    import_file(window, monkeypatch, path, answer)
    r = wait_for_result(window)
    assert seen == [(0.8, 0.5, "Unknown")]
    assert r["um_per_px"] == pytest.approx(0.8) and r["z_unit"] == "um"
    assert step_of(r) == pytest.approx(-STEP_UM, abs=0.05)  # later planes focus farther from the objective
    assert (r["z_orientation"], r["z_status"], r["lateral_status"]) == ("stated", "ESTIMATED", "ESTIMATED")
    assert window.history == [r]
    report = window.report.toPlainText()
    assert "Imported stack (focus.ome.tif)" in report and "0.5 µm between planes, from the file" in report
    assert "knob" not in report.split("Surface operator")[0]  # not described as a hand sweep


def test_a_plain_stack_needs_both_lengths_and_an_unknown_direction_is_flagged(window, monkeypatch, tmp_path):
    path = tmp_path / "plain.tif"
    tifffile.imwrite(path, stack(Z, 255, np.uint8), photometric="minisblack", metadata=None)
    enabled = []

    def answer(dlg):
        for set_next in (lambda: dlg.pixel.setValue(0.8), lambda: dlg.step.setValue(0.5), dlg.ok.click):
            enabled.append(dlg.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok).isEnabled())
            set_next()

    import_file(window, monkeypatch, path, answer)
    r = wait_for_result(window)
    assert enabled == [False, False, True]
    assert step_of(r) == pytest.approx(STEP_UM, abs=0.05)
    assert r["z_orientation"] == "unknown" and "the relief may be inverted" in window.report.toPlainText()
    assert "0.5 µm between planes, stated on import" in window.report.toPlainText()


def test_an_imported_map_is_kept_apart_from_what_was_captured_here(window, monkeypatch, tmp_path):
    path = tmp_path / "plain.tif"
    tifffile.imwrite(path, stack(Z), photometric="minisblack", metadata=None)

    def answer(dlg):
        dlg.pixel.setValue(0.8)
        dlg.step.setValue(0.5)
        dlg.direction.setCurrentText(next(k for k, v in main_window.DIRECTIONS.items() if v == UP))
        dlg.ok.click()

    import_file(window, monkeypatch, path, answer)
    r = wait_for_result(window)
    captured = {**r, "pose": (0.0, 0.0), "z_mode": None}
    assert "not captured here" in window._repeat_check(r, captured)
    with pytest.raises(ValueError, match="import the stack again"):  # "Set Z" assumes camera frames of knob movement
        window._apply_result_z(r, 100.0, "Unknown", True)
    with pytest.raises(fieldcurvature.FieldCurvatureError, match="imported stack"):
        fieldcurvature.measure(r, 8.0)


OBJ = objectives.resolve("10x / 0.25", objset=objectives.default_set())
ST = zstack.ZSettings(workers=1)


@pytest.mark.parametrize("descending", [False, True])
def test_uneven_plane_positions_give_the_true_heights(tmp_path, descending):
    """Positions 0.3 to 0.7 µm apart: an even spacing of the same total travel is wrong by far more than the
    tolerance. A file whose positions fall instead of rise gives the same heights: only the user states a direction."""
    gaps = 0.5 + 0.2 * np.sin(np.arange(N - 1) / 4.0)
    z = np.concatenate([[0.0], np.cumsum(gaps)])
    path = tmp_path / "uneven.ome.tif"
    stated = 7000.0 + (-z if descending else z)  # a stage reads any offset
    tifffile.imwrite(path, stack(z), metadata={"axes": "ZYX", "PhysicalSizeX": 0.8, "PhysicalSizeY": 0.8,
                                               "PhysicalSizeZ": 0.5, "Plane": {"PositionZ": list(stated / 1000.0),
                                                                              "PositionZUnit": ["mm"] * N}})
    info = tiff_stack.inspect_stack(path)
    r = tiff_stack.reconstruct_stack(path, info, info.pixel_um, None, UP, OBJ, ST)
    left, right = np.nanmedian(r["height"][12:-12, 12:44]), np.nanmedian(r["height"][12:-12, 68:100])
    assert [left, right] == pytest.approx([4.0, 4.0 + STEP_UM], abs=0.06)
    if_even = np.interp(4.0, z, np.linspace(0, z[-1], N))  # where an even spacing would put the left half
    assert abs(if_even - 4.0) > 0.3


def test_twelve_bit_values_give_the_same_map_as_sixteen_bit_ones(tmp_path):
    """A 12-bit camera stores 0..4095 in 16-bit pixels. Read as a fraction of 65535 the image would be 16 times too
    dark."""
    out = {}
    for name, top in (("full", 65535), ("camera", 4095)):
        path = tmp_path / f"{name}.tif"
        tifffile.imwrite(path, stack(Z, top), photometric="minisblack", metadata=None)
        out[name] = tiff_stack.reconstruct_stack(path, tiff_stack.inspect_stack(path), 0.8, 0.5, UP, OBJ, ST)
    assert (out["full"]["stack_bits"], out["camera"]["stack_bits"]) == (16, 12)
    assert np.mean(out["camera"]["edf"]) == pytest.approx(127.5, rel=0.03)
    np.testing.assert_allclose(out["camera"]["edf"], out["full"]["edf"], atol=1.0)
    assert step_of(out["camera"]) == pytest.approx(STEP_UM, abs=0.05)


@pytest.mark.parametrize(("data", "metadata", "why"), [
    (stack(Z), {"axes": "TYX"}, "axes TYX"),
    (stack(Z), {"axes": "ZYX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 1.0}, "not square"),
    (stack(Z)[:5], {"axes": "ZYX"}, "at least 7"),
    (stack(Z).astype(np.float32), {"axes": "ZYX"}, "float32"),
])
def test_files_that_are_not_a_grey_focus_stack_are_refused_with_the_reason(window, monkeypatch, tmp_path, data, metadata, why):
    path = tmp_path / "bad.ome.tif"
    tifffile.imwrite(path, data, metadata=metadata)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    window._import_stack()
    assert why in window.toast.text() and "Not imported" in window.toast.text()
    assert window.result is None and not window.jobs


def test_a_compression_that_cannot_be_read_is_refused_when_the_file_is_chosen(tmp_path):
    """Written uncompressed, then marked LZW: the installed packages can neither write nor read LZW."""
    path = tmp_path / "lzw.tif"
    tifffile.imwrite(path, stack(Z), photometric="minisblack", metadata=None)
    with tifffile.TiffFile(path, mode="r+b") as tif:
        for page in tif.pages:
            page.tags["Compression"].overwrite(5)
    with pytest.raises(ValueError, match="compressed .LZW."):
        tiff_stack.inspect_stack(path)
