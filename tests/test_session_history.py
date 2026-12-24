"""File › Save session keeps every height map of the history, and Open session brings them back."""

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QApplication, QFileDialog

from microtopos import export
from microtopos.gui import main_window


def surface(n, objective="40x / 0.85", unit="um"):
    """Height map number n: every array has its own values, so a mix-up between maps or arrays shows."""
    h = np.arange(192, dtype=np.float32).reshape(12, 16) + 1000 * n
    h[n, 0] = np.nan
    return {"label": f"map {n}", "height": h, "height_raw": h + 1, "edf": np.full((12, 16), n, np.uint8), "edf_proc": h + 2,
            "sl_surface": h + 3, "confidence": np.full_like(h, n / 100), "height_reconstructed": h + 4,
            "um_per_px": 0.25 + n, "um_per_px_capture": 0.25, "z_unit": unit, "objective": objective, "Sq": 0.5 + n,
            "warnings": [f"warning {n}"], "valid_fraction": 1.0, "frames_used": 10, "frames_in": 10,
            "measure": "DoG band-pass", "result_id": f"id{n}"}


ARRAYS = [k for k, v in surface(1).items() if isinstance(v, np.ndarray)]


def assert_same_map(got, n):
    want = surface(n)
    for k in ARRAYS:
        np.testing.assert_array_equal(got[k], want[k], err_msg=k)
        assert got[k].dtype == want[k].dtype
    assert [got[k] for k in ("um_per_px", "z_unit", "objective", "Sq", "warnings", "result_id")] == [
        want[k] for k in ("um_per_px", "z_unit", "objective", "Sq", "warnings", "result_id")]


@pytest.fixture
def open_window(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(main_window, "list_cameras", list)
    windows = []

    def start(*numbers):
        w = main_window.MainWindow(simulator_only=True, data_dir=tmp_path / "data")
        windows.append(w)
        for n in numbers:
            r = surface(n)
            w._set_result(r)
            w._remember(r)
        w.show()
        app.processEvents()
        return w

    yield start
    for w in windows:
        w.close()
    app.processEvents()


def trigger(w, shortcut):
    next(a for a in w.findChildren(QAction) if a.shortcut() == QKeySequence(shortcut)).trigger()


def numbers(w):
    return [round(h["Sq"] - 0.5) for h in w.history]


def test_every_map_comes_back_in_order_with_the_same_one_selected(open_window, monkeypatch, tmp_path):
    path = tmp_path / "s.npz"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    first = open_window(1, 2, 3)  # the history lists the newest first
    first.cmb_hist.setCurrentIndex(1)
    trigger(first, "Ctrl+S")
    assert "with all 3 height maps" in first.toast.text()
    w = open_window()
    trigger(w, "Ctrl+O")
    assert "3 height maps" in w.toast.text()
    assert numbers(w) == [3, 2, 1] and w.cmb_hist.currentIndex() == 1 and w.result is w.history[1]
    for h, n in zip(w.history, (3, 2, 1), strict=True):
        assert_same_map(h, n)
        assert h["label"] == f"s.npz: map {n}"
    w.cmb_hist.setCurrentIndex(2)  # a map that was not the selected one is as usable as that one
    np.testing.assert_array_equal(w.p_height.img.image, surface(1)["sl_surface"])
    trigger(w, "Ctrl+S")  # saved again, the file name is not put before the label a second time
    again = open_window()
    trigger(again, "Ctrl+O")
    assert [h["label"] for h in again.history] == ["s.npz: map 3", "s.npz: map 2", "s.npz: map 1"]
    assert again.cmb_hist.currentIndex() == 2


def test_opening_never_pushes_out_more_maps_than_the_selected_one_needs(open_window, monkeypatch, tmp_path):
    maps = [surface(n) for n in (1, 2, 3, 4)]
    export.save_session(tmp_path / "s.npz", maps[2], {}, history=maps)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(tmp_path / "s.npz"), ""))
    w = open_window(5, 6, 7, 8, 9, 10, 11, 5)
    trigger(w, "Ctrl+O")
    assert numbers(w) == [1, 3, 5, 11, 10, 9, 8, 7, 6, 5]  # two free places: the selected map 3 and the newest other
    assert w.result is w.history[1] and "2 of its 4 height maps" in w.toast.text()


def test_an_older_program_opens_the_selected_map_of_the_file(tmp_path):
    """What MicroTopos 0.14 reads (export.load_session at c348a21): `result`, the arrays of SESSION_ARRAYS by their bare
    names, and a schema of at most 2."""
    maps = [surface(n) for n in (1, 2, 3)]
    export.save_session(tmp_path / "s.npz", maps[1], {"measure": "SML"}, history=maps)
    with np.load(tmp_path / "s.npz", allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"]))
        assert meta["schema"] == 2 and len(meta["history"]) == 3
        assert_same_map({**meta["result"], **{k: z[k] for k in ARRAYS}}, 2)


@pytest.mark.parametrize(("damage", "why"), [("wrong shape", "confidence has shape (3, 3)"),
                                             ("no height", "list of height maps is damaged")])
def test_a_damaged_map_of_the_history_changes_nothing_in_the_window(open_window, monkeypatch, tmp_path, damage, why):
    good, bad = surface(1), surface(2)
    if damage == "wrong shape":
        bad["confidence"] = np.ones((3, 3), np.float32)
    else:
        del bad["height"]
    export.save_session(tmp_path / "s.npz", good, {}, history=[good, bad])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(tmp_path / "s.npz"), ""))
    w = open_window(7)
    trigger(w, "Ctrl+O")
    assert "Could not open session" in w.toast.text() and why in w.toast.text()
    assert numbers(w) == [7] and w.result is w.history[0]
