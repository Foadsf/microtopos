"""Field curvature (fieldcurvature.py): the bowl of the objective, measured on a flat surface, is subtracted from the
height maps of other specimens. Checked against the simulator, whose bowl and specimens are written out here."""

from __future__ import annotations

import functools
import json

import cv2
import numpy as np
import pytest

from microtopos import zstack
from microtopos.calibration import CalibrationStore, bgr_to_luma, field_curvature_for
from microtopos.fieldcurvature import FieldCurvature, FieldCurvatureError, measure
from microtopos.objectives import resolve
from microtopos.selftest import BUILTIN
from microtopos.simulator import SpecimenSimulator

OBJ = resolve("10x / 0.25", objset=BUILTIN)
W, H = 640, 360
STEP_UM = 30.0
BOWL_UM = 45.0  # the bowl of the simulated objective, µm at half an image width from the centre


def bowl(shape=(H, W)) -> np.ndarray:
    h, w = shape
    x = np.linspace(-1 + 1 / w, 1 - 1 / w, w)[None, :]
    y = np.linspace(-1 + 1 / h, 1 - 1 / h, h)[:, None] * H / W
    return (BOWL_UM * (x**2 + y**2)).astype(np.float32)


def _specimen(kind: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """True height (µm) at (x, y), in half image widths from the centre of the view."""
    tilt = 6.0 * x - 4.0 * y
    if kind == "flat":
        return tilt
    if kind == "step":  # an edge left of the centre, where the bowl is not symmetric about it
        return tilt + np.where(x > -0.3, STEP_UM, 0.0)
    if kind == "dome":  # a specimen that is itself curved, nearly as much as the bowl and the other way round
        return tilt - 30.0 * (x**2 + y**2)
    raise ValueError(kind)


@functools.cache
def _stops(kind: str, seed: int, down: bool = False):
    """A stepped sweep over the specimen, one noisy frame with hand tremor per stop, through the curved field."""
    sim = SpecimenSimulator(seed, OBJ, W, H)
    px = sim.world_um_per_px / sim.um_per_px * 2.0 / W
    x = (np.arange(sim.world_w) - sim.world_w / 2) * px
    y = (np.arange(sim.world_h) - sim.world_h / 2) * px
    sim.world_height = _specimen(kind, x[None, :], y[:, None]).astype(np.float32)
    sim.world_height_pf = cv2.GaussianBlur(sim.world_height, (0, 0), 1.0)
    sim.field_curvature_um = bowl()
    _, truth = sim.truth_patch()
    sharp = truth + bowl()
    step = 4.0
    zs = np.arange(sharp.min() - 25.0, sharp.max() + 25.0, step)
    if down:
        zs = zs[::-1]
    frames = []
    for z in zs:
        sim.focus_z_um = float(z)
        frames.append(bgr_to_luma(sim.render()[0]))
    return frames, zs, step, truth


def _reconstruct(kind, seed, ref=None, down=False, **kw):
    frames, _, step, truth = _stops(kind, seed, down)
    res = zstack.reconstruct_marked_stops(frames, step, OBJ, OBJ.nominal_um_per_px(W), z_sign=-1 if down else 1,
                                          field_curvature=ref, **kw)
    return res, cv2.resize(truth, res["height"].shape[::-1], interpolation=cv2.INTER_AREA)


@functools.cache
def _reference() -> FieldCurvature:
    return measure(_reconstruct("flat", 5)[0], OBJ.dof_um, "2026-12-24")


def _levelled(d: np.ndarray, edge: int = 16) -> np.ndarray:
    """`d` without its best plane, inside a border of `edge` px."""
    d = d[edge:-edge, edge:-edge]
    yy, xx = np.mgrid[: d.shape[0], : d.shape[1]]
    ok = np.isfinite(d)
    A = np.stack([np.ones(ok.sum()), xx[ok], yy[ok]], 1)
    out = np.full(d.shape, np.nan)
    out[ok] = d[ok] - A @ np.linalg.lstsq(A, d[ok], rcond=None)[0]
    return out


def _rms(a) -> float:
    return float(np.sqrt(np.nanmean(np.square(a))))


def _edge_height(h: np.ndarray) -> float:
    """Height of the step across its edge, the mean of narrow bands on both sides."""
    c = round((1 - 0.3) / 2 * h.shape[1])
    rows = slice(40, -40)
    return float(np.nanmedian(h[rows, c + 14:c + 40]) - np.nanmedian(h[rows, c - 40:c - 14]))


# ------------------------------------------------------------------------------------------------ the measurement
def test_the_bowl_is_measured_on_a_flat_surface_and_the_step_of_another_specimen_recovered():
    """Reference from one simulated flat specimen (tilted, other texture and noise), applied to a specimen with a
    30 µm step. Both known quantities come back: the bowl within 3 %, the step within 5 %. Without the correction the
    same map is wrong by the bowl: that control shows the test would notice."""
    ref = _reference()
    assert ref.bowl_um == pytest.approx(BOWL_UM, rel=0.03)
    assert ref.corner_um == pytest.approx(BOWL_UM * (1 + (H / W) ** 2), rel=0.03)

    plain, truth = _reconstruct("step", 6)
    fixed, _ = _reconstruct("step", 6, ref)
    assert _rms(_levelled(plain["height"] - truth)) > 7.0
    assert _rms(_levelled(fixed["height"] - truth)) < 0.6
    assert _edge_height(fixed["height"]) == pytest.approx(_edge_height(truth), rel=0.05)
    assert abs(_edge_height(plain["height"]) - _edge_height(truth)) > 0.1 * STEP_UM
    # tilt is not the reference's to remove: the specimen's own (6, -4) µm per half width is still there
    d = fixed["height"] - truth
    assert abs(np.nanmean(d[:, -40:]) - np.nanmean(d[:, :40])) < 1.0
    assert fixed["field_curvature"]["applied"] and FieldCurvature.from_json(fixed["field_curvature"]["reference"]) == ref
    assert plain["field_curvature"] is None and "field_curvature_um" not in plain


def test_the_curvature_of_a_specimen_is_kept():
    """A specimen that is itself a dome keeps its dome: only the reference is subtracted, nothing is fitted to it."""
    fixed, truth = _reconstruct("dome", 7, _reference())
    assert _rms(_levelled(truth)) > 5.0
    assert _rms(_levelled(fixed["height"] - truth)) < 0.6


def test_a_sweep_turned_down_is_corrected_with_the_same_sign():
    fixed, truth = _reconstruct("step", 6, _reference(), down=True)
    assert _rms(_levelled(fixed["height"] - truth)) < 0.6


# ------------------------------------------------------------------------------------------------ refusals
def test_the_correction_and_the_capture_resolution_detail_do_not_undo_each_other():
    """The second fit at capture resolution looks for the focus where it is, on the curved surface: started from heights
    already corrected, it would put part of the bowl back."""
    st = zstack.ZSettings(proc_width=W // 2)  # frames wider than the processing width, so the second fit runs
    ref = _with(_reference(), bowl_um=BOWL_UM)
    plain, _ = _reconstruct("step", 5, settings=st)
    corrected, _ = _reconstruct("step", 5, ref, settings=st)
    assert plain["fine_detail_share"] > 0.1 and corrected["field_curvature"]["applied"]
    assert corrected["fine_detail_share"] == pytest.approx(plain["fine_detail_share"], abs=1e-6)
    np.testing.assert_allclose(corrected["height"] + ref.surface(corrected["height"].shape), plain["height"], atol=1e-3)


def _with(ref: FieldCurvature, **kw) -> FieldCurvature:
    return FieldCurvature.from_json({**ref.to_json(), **kw})


@pytest.mark.parametrize(("change", "why"), [
    ({"objective": "4x / 0.10"}, "measured with 4x / 0.10"),
    ({"mode": "1280x720"}, "measured on 1280x720 frames"),  # the same aspect ratio is no licence to rescale
    ({"mode": "640x360/green"}, "measured on 640x360/green frames"),
])
def test_a_reference_of_another_objective_or_camera_mode_is_refused(change, why):
    plain, _ = _reconstruct("step", 6)
    res, _ = _reconstruct("step", 6, _with(_reference(), **change))
    np.testing.assert_array_equal(res["height"], plain["height"])
    assert not res["field_curvature"]["applied"] and why in res["field_curvature"]["why_not"]
    assert [w for w in res["warnings"] if w.startswith("Field curvature not corrected") and why in w]


def test_heights_of_unknown_direction_are_not_corrected():
    """Also on the stepped path, which hands z labels to reconstruct although their sign was assumed."""
    frames, _, step, _ = _stops("step", 6)
    um = OBJ.nominal_um_per_px(W)
    res = zstack.reconstruct_marked_stops(frames, step, OBJ, um, z_sign=None, field_curvature=_reference())
    plain, _ = _reconstruct("step", 6)
    np.testing.assert_array_equal(res["height"], plain["height"])
    assert "direction" in res["field_curvature"]["why_not"]


def _hand(z_unit, scale, sign, ref):
    frames, _, _, _ = _stops("step", 6)
    return zstack.reconstruct(frames, None, OBJ, OBJ.nominal_um_per_px(W), z_unit, scale, z_sign=sign,
                              field_curvature=ref)


def test_the_bowl_stays_in_um_when_the_z_scale_of_a_sweep_is_stated_afterwards():
    """A hand sweep reconstructed in frames is not corrected (a bowl in µm means nothing there); once its µm per frame
    and direction are stated it is, and stating another scale gives what a reconstruction at that scale gives. The bowl
    of the optics does not grow with the scale of the sweep."""
    ref = _reference()
    frames = _hand("frames", None, None, ref)
    assert "focus frames" in frames["field_curvature"]["why_not"] and "field_curvature_um" not in frames
    at4, at5 = _hand("um", 4.0, 1, ref), _hand("um", 5.0, 1, ref)
    for start, factor in ((frames, 5.0), (at4, 1.25)):
        r = zstack.rescale_heights(start, factor, "um", field_curvature=ref, oriented=True)
        assert r["field_curvature"]["applied"]
        assert not [w for w in r["warnings"] if w.startswith("Field curvature")]
        for k in ("height", "height_raw"):
            np.testing.assert_allclose(r[k], at5[k], atol=2e-3)
        assert r["Sq"] == pytest.approx(at5["Sq"], rel=1e-3)
    back = zstack.rescale_heights(at4, 0.25, "frames", oriented=False)
    np.testing.assert_allclose(back["height"], frames["height"], atol=2e-3)
    assert not back["field_curvature"]["applied"]


def _flat_map(**kw) -> dict:
    """A result as measure() needs it: a bowl of 100 µm on 200 x 150 px, tilted."""
    y, x = np.mgrid[-0.75:0.75:150j, -1:1:200j]
    h = 100.0 * (x**2 + y**2) + 20 * x + np.random.default_rng(1).normal(0, 4, x.shape)
    return {"objective": "4x / 0.10", "edf": np.zeros((1536, 2046)), "height": h, "z_unit": "um",
            "z_orientation": "stated", "z_status": "ESTIMATED", "focus_channel": "green", "x": x, "y": y, **kw}


def test_what_cannot_be_a_reference_is_refused_with_the_reason():
    good = _flat_map()
    ref = measure(good, 62.5)
    assert ref.bowl_um == pytest.approx(100, rel=0.02) and ref.mode == "2046x1536/green"
    x, y = good["x"], good["y"]
    corner = np.where((x > 0.4) & (y > 0.3), np.nan, good["height"])
    for change, why in (({"z_unit": "frames"}, "focus frames"), ({"z_orientation": "unknown"}, "direction"),
                        ({"height": corner}, "3 of its 4 corners"),
                        ({"height": good["height"] + np.where(x > 0.1, 150.0, 0.0)}, "not flat"),
                        ({"height": good["height"] + 40.0 * x**2}, "cylinder"),
                        ({"height_tools": [{"tool": "level3"}]}, "original heights were not kept")):
        with pytest.raises(FieldCurvatureError, match=why):
            measure({**good, **change}, 62.5)


def test_a_reference_can_be_taken_from_a_map_that_was_already_corrected_or_levelled():
    good = _flat_map()
    surface = _with(measure(good, 62.5), bowl_um=60.0).surface(good["height"].shape)
    again = {**good, "height": np.zeros_like(surface), "height_tools": [{"tool": "level3"}],
             "height_reconstructed": good["height"] - surface, "field_curvature_um": surface}
    assert measure(again, 62.5).bowl_um == pytest.approx(measure(good, 62.5).bowl_um, rel=1e-3)


# ------------------------------------------------------------------------------------------------ storage
def test_references_are_stored_per_objective_and_mode_and_follow_the_knob_calibration(tmp_path):
    base = measure(_flat_map(z_knob_um_per_div=10.0), 62.5)
    dial = _with(base, mode="1022x768/green", knob_um_per_div=None)
    store = CalibrationStore(tmp_path)
    store.get(base.objective).field_curvature = {base.mode: base.to_json(), dial.mode: dial.to_json()}
    assert store.rescale_field_curvature(10.0, 12.0) == 1  # only the one that rests on the knob
    store.save()
    cal = CalibrationStore(tmp_path).get(base.objective)
    got = field_curvature_for(cal, (1536, 2046), "green")
    assert got.bowl_um == pytest.approx(1.2 * base.bowl_um) and got.knob_um_per_div == 12.0
    assert field_curvature_for(cal, (768, 1022), "green").bowl_um == pytest.approx(base.bowl_um)
    other = field_curvature_for(cal, (1536, 2046), "luma")  # none for this mode: handed over to be refused by name
    assert "frames" in other.refusal(base.objective, (1536, 2046), "luma", "um", True)
    assert field_curvature_for(CalibrationStore(None).get("10x / 0.25"), (1536, 2046)) is None


# ------------------------------------------------------------------------------------------------ microtopos-batch
def _record(folder, kind, seed):
    from microtopos.recording import RecordingWriter

    frames, _, step, _ = _stops(kind, seed)
    wr = RecordingWriter(folder, "test camera", {"fourcc": "Bayer 8-bit"})
    n = 0
    for f in frames:
        for _ in range(5):  # a pause of five frames per stop
            grey = np.clip(f + np.random.default_rng(n).normal(0, 0.6, f.shape), 0, 255).astype(np.uint8)
            wr.add(cv2.merge([grey // 2, grey, grey // 3]), n, n * 0.2)
            n += 1
    wr.close()
    return step


def test_batch_measures_a_reference_and_applies_it(tmp_path, monkeypatch):
    """Through the command line: a reference from the recording of the flat surface, subtracted from the recording of
    the step. It is keyed to the green channel, which a raw-Bayer recording is measured on."""
    import tifffile

    from microtopos import batch

    monkeypatch.setattr(batch, "load_set", lambda _d: BUILTIN)
    step = _record(tmp_path / "flat", "flat", 5)
    _record(tmp_path / "step", "step", 6)
    ref, common = tmp_path / "ref.json", ["--objective", OBJ.name, "--stepped", str(step), "--direction", "up"]

    def run(*argv):
        with pytest.raises(SystemExit) as e:
            batch.main([str(a) for a in argv])
        return e.value.code

    assert run(tmp_path / "flat", tmp_path / "o1", *common, "--save-field-curvature", ref) == 0
    stored = FieldCurvature.from_json(json.loads(ref.read_text()))
    assert stored.bowl_um == pytest.approx(BOWL_UM, rel=0.05) and stored.mode == f"{W}x{H}/green"
    assert run(tmp_path / "step", tmp_path / "o2", *common, "--field-curvature", ref) == 0
    truth = _stops("step", 6)[3]
    h = tifffile.imread(tmp_path / "o2" / "sweep-01" / "height.tif")
    assert _rms(_levelled(h - cv2.resize(truth, h.shape[::-1], interpolation=cv2.INTER_AREA))) < 1.2
    report = json.loads((tmp_path / "o2" / "sweep-01" / "report.json").read_text())
    assert report["field_curvature"]["applied"] and report["field_curvature"]["reference"]["bowl_um"] == stored.bowl_um

    ref.write_text(json.dumps({**stored.to_json(), "mode": f"{W}x{H}"}))  # measured on luma
    assert "does not apply" in run(tmp_path / "step", tmp_path / "o3", *common, "--field-curvature", ref)
    assert not (tmp_path / "o3" / "batch.json").exists()
    assert "--direction" in run(tmp_path / "step", tmp_path / "o4", *common[:4], "--field-curvature", ref)


def test_batch_takes_the_reference_from_the_calibration_of_the_program(tmp_path):
    from microtopos.batch import load_field_curvature

    ref = measure(_flat_map(), 62.5)
    store = CalibrationStore(tmp_path)
    store.get(ref.objective).field_curvature[ref.mode] = ref.to_json()
    store.save()
    assert load_field_curvature(tmp_path / "calibration.json", ref.objective, (1536, 2046), "green", True) == ref
    for objective, shape, why in ((ref.objective, (768, 1022), "2046x1536"), ("10x / 0.25", (1536, 2046), "no field")):
        with pytest.raises(FieldCurvatureError, match=why):
            load_field_curvature(tmp_path / "calibration.json", objective, shape, "green", True)


# ------------------------------------------------------------------------------------------------ the window
@pytest.fixture
def window(tmp_path, monkeypatch):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg
    from PySide6.QtCore import QStandardPaths
    from PySide6.QtWidgets import QApplication

    from microtopos.gui.main_window import MainWindow

    QStandardPaths.setTestModeEnabled(True)
    app = QApplication.instance() or QApplication([])
    pg.setConfigOptions(imageAxisOrder="row-major")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    w = MainWindow(simulator_only=True)
    w.store = CalibrationStore(tmp_path / "calibration")
    w.show()
    w.timer.stop()
    app.processEvents()
    yield app, w
    w.close()
    app.processEvents()


def _wait(app, cond, timeout=120.0):
    import time

    t0 = time.time()
    while time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.01)
        if cond():
            return True
    return False


def _capture(app, w, kind, seed):
    """A stepped capture of the specimen as from a camera, marked stops included, through the window."""
    from microtopos.live import SweepCapture

    frames, _, _, truth = _stops(kind, seed)
    stops = [{"frame": f, "color": None, "seqs": [k]} for k, f in enumerate(frames)]
    before = w.result
    w._reconstruct(SweepCapture(frames, None, (0.0, 0.0), OBJ.name, frames[0].shape, False, 1.0, manual=True,
                                seqs=list(range(len(frames))), optics=OBJ, stops=stops, focus_channel="green"))
    assert _wait(app, lambda: w.result is not before and not w.jobs), w.recent_messages
    r = w.result
    return r, cv2.resize(truth, r["height"].shape[::-1], interpolation=cv2.INTER_AREA)


def test_gui_stores_the_field_curvature_and_corrects_later_maps(window):
    """The button takes the displayed map of the flat surface; the next capture is corrected and says so in the report
    and in its mosaic group; calibrating the knob scales reference and heights together; clearing ends it."""
    from microtopos.gui.main_window import z_key

    app, w = window
    w.cmb_obj.setCurrentText(OBJ.name)
    w.cmb_dir.setCurrentIndex(1)  # up
    w.sp_step_div.setValue(1)
    w.sp_knob.setValue(4.0)
    w._knob_edited()
    w.chk_stepped.setChecked(True)
    flat, _ = _capture(app, w, "flat", 5)
    assert flat["field_curvature"] is None
    w.btn_curvature.click()
    mode = f"{W}x{H}/green"
    stored = FieldCurvature.from_json(CalibrationStore(w.store.directory).get(OBJ).field_curvature[mode])
    assert stored.bowl_um == pytest.approx(BOWL_UM, rel=0.03) and stored.knob_um_per_div == 4.0
    assert mode in w.lbl_curvature.text()

    r, truth = _capture(app, w, "step", 6)
    assert _rms(_levelled(r["height"] - truth)) < 1.0
    w._show_result()
    assert "Field curvature" in w.report.toPlainText() and "subtracted, reference" in w.report.toPlainText()
    assert z_key(r) != z_key({**r, "field_curvature": None})

    w.last_step = {"step_height": 40.0, "standard_error": 0.4, "result_id": r["result_id"]}
    assert w._calibrate_knob(50.0)[0]
    assert _wait(app, lambda: w.result is not r and not w.jobs)
    np.testing.assert_allclose(w.result["height"], 1.25 * r["height"], rtol=1e-3, atol=2e-3)
    now = field_curvature_for(w.store.get(OBJ), (H, W), "green")
    assert now.bowl_um == pytest.approx(1.25 * stored.bowl_um) and now.knob_um_per_div == pytest.approx(5.0)

    w.sp_knob.setValue(6.0)  # typed in: the reference is not touched, but the result says that they differ
    w._knob_edited()
    r, _ = _capture(app, w, "dome", 7)
    assert r["field_curvature"]["applied"]
    assert [x for x in r["warnings"] if "measured with the knob at 5" in x]

    w.sim_source = None  # calibration of a real camera, which the simulator may not clear
    w.btn_clear_curvature.click()
    assert not CalibrationStore(w.store.directory).get(OBJ).field_curvature


def test_gui_says_why_a_map_cannot_be_the_reference(window):
    app, w = window
    w.btn_curvature.click()
    assert "flat, textured surface first" in " ".join(map(str, w.recent_messages))
    w.cmb_obj.setCurrentText(OBJ.name)
    w.cmb_dir.setCurrentIndex(0)  # unknown
    w.sp_step_div.setValue(1)
    w.sp_knob.setValue(4.0)
    w._knob_edited()
    w.chk_stepped.setChecked(True)
    _capture(app, w, "flat", 5)
    w.btn_curvature.click()
    assert "direction" in str(w.recent_messages[-1]) and not w.store.get(OBJ).field_curvature
