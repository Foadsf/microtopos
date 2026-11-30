"""Regression tests for defects found in the post-v0.12 audit (PRs #27, #29, #31 and kinematics)."""

from __future__ import annotations

import math
import os
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
import scipy.sparse as sp
from PySide6.QtWidgets import QApplication

from microtopos import chromatic, distortion, edgemtf, jpegq, kinematics, response, stills
from microtopos.calibration import (
    CalibrationStore,
    ObjectiveCalibration,
    bgr_to_luma,
    distortion_for,
    lateral_ca_for,
    psf_for,
)
from microtopos.camera import FrameSource
from microtopos.distortion import DistortionEstimator, RadialModel
from microtopos.gui import main_window
from microtopos.live import DwellStill, LiveEngine
from microtopos.objectives import ObjectiveError, ObjectiveSet, commit_edit, resolve
from microtopos.stacking import stack_frames


class _DummySource(FrameSource):
    def __init__(self, camera_name: str = "TestCam"):
        super().__init__()
        self.camera_name = camera_name

    def _run(self):
        pass


def test_lateral_ca_rescaled_accepts_landscape_preview_sizes_and_live_engine_runs(tmp_path):
    """Landscape modes whose 640-px preview rounds height by up to 0.5 px (e.g. 1360x768 -> 640x361) must work."""
    ca = chromatic.LateralCA((1360, 768), 1.003, (0.4, -0.2), 0.997, (-0.3, 0.2), significant=True)
    scaled = ca.rescaled(640, 361)
    assert scaled.size == (640, 361)
    assert scaled.scale_r == ca.scale_r and scaled.scale_b == ca.scale_b
    assert scaled.shift_r == pytest.approx((0.4 * 640 / 1360, -0.2 * 640 / 1360), rel=1e-9)

    store = CalibrationStore(tmp_path / "cal")
    obj = resolve("10x / 0.25")
    store.get(obj).lateral_ca["1360x768"] = ca.to_json()
    eng = LiveEngine(store, obj)
    eng.color_mode = True
    frame = np.full((768, 1360, 3), 120, np.uint8)
    eng.process_frame(frame, 0.04, 1)
    assert eng.errors == 0
    assert eng.snapshot().preview_rgb is not None
    assert eng.snapshot().preview_rgb.shape == (361, 640, 3)


def test_corrupt_persisted_calibrations_do_not_crash_loaders_or_live_engine(tmp_path):
    obj = resolve("10x / 0.25")
    store = CalibrationStore(tmp_path / "cal")
    cal = store.get(obj)

    for bad_ca in ("null", "[]", '{"size": [1]}'):
        cal.lateral_ca["640x480"] = bad_ca
        assert lateral_ca_for(cal, (480, 640)) is None

    for bad_dist in ("not-a-dict", {"model": "brown-radial", "normalisation": "half-diagonal"}):
        cal.distortion["640x480"] = bad_dist
        assert distortion_for(cal, (480, 640)) is None

    eng = LiveEngine(store, obj)
    eng.set_source(_DummySource("BadCam"))
    assert eng._undistort_maps((480, 640), (480, 640)) is None

    # Corrupt response JSON and zero/NaN LUTs must be refused rather than causing AttributeError / ZeroDivisionError
    with pytest.raises(ValueError):
        response.ResponseCurve(np.zeros((1, 256), np.float32), "luma", (0.01,), ((0, 255),), 128, "test", 0.0)
    with pytest.raises(ValueError):
        response.ResponseCurve.from_json("not-a-dict")

    store._responses()["BadCam|640x480"] = "not-a-dict"
    assert store.get_response("BadCam", (480, 640)) is None
    store._responses()["readout:BadCam|640x480"] = "not-a-dict"
    assert eng.readout_for((480, 640)) is None
    eng.forget_readout()
    store._responses()["readout:BadCam|640x480"] = {"rho": float("nan")}
    assert eng.readout_for((480, 640)) is None

    cal.measured_psf["640x480"] = {"psf_sigma_px": 1.25, "mtf50_cyc_per_px": None, "date": "2026-11-30"}
    sig, src = psf_for(cal, obj, (480, 640), 0.5)
    assert sig == 1.25 and "MTF50 nan cyc/px" in src


def test_edgemtf_double_edge_negative_span_and_large_guess():
    # Double-edge (narrow slanted bar, like a stage-micrometer line) must not crash converting NaN to int
    h, w = 120, 120
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    xc = 60.0 + 0.08 * (yy - h / 2.0)
    # Bright step followed closely by a dark drop produces opposite-polarity derivative nearby
    img = 60.0 + 140.0 * (1.0 / (1.0 + np.exp(-(xx - xc) / 1.2)) - 0.85 / (1.0 + np.exp(-(xx - (xc + 8.0)) / 1.2)))
    try:
        r = edgemtf.measure_edge(img, saturation=250.0)
        assert math.isfinite(r["psf_sigma_px"]) and r["psf_sigma_px"] > 0
    except ValueError as e:
        assert "NaN" not in str(e), f"unexpected NaN conversion failure: {e}"

    # Negative half-span must return empty cleanly instead of raising IndexError
    c, esf, n = edgemtf._esf(np.array([0.0, 1.0]), np.array([10.0, 20.0]), -2.0)
    assert esf is None and len(c) == 0 and len(n) == 0

    # _fit_sigma with an out-of-bounds initial guess (> 100) must clamp and still recover the true sigma
    x = np.arange(-12.0, 12.0, edgemtf.BIN_PX)
    true_sigma = 1.4
    c_ang, s_ang = math.cos(math.radians(5.0)), math.sin(math.radians(5.0))
    extra = 2.0 * edgemtf.BIN_PX ** 2 / 12.0
    lsf = 100.0 * edgemtf.lsf_model(x, math.sqrt(true_sigma ** 2 + extra), c_ang, s_ang)
    got_sig, _ = edgemtf._fit_sigma(x, lsf, c_ang, s_ang, guess=250.0)
    assert got_sig == pytest.approx(true_sigma, rel=0.02)


def test_stills_prepare_linearizes_grayscale_jpeg():
    rng = np.random.default_rng(7)
    gray = rng.integers(40, 200, size=(64, 64), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    jpg = buf.tobytes()
    assert len(jpegq.parse_jpeg(jpg).components) == 1
    still = DwellStill(frames=[gray], jpegs=[jpg], colour=None, corrector=None, linearize=True, wb_gains=None,
                       exposure=None, objective=resolve("10x / 0.25"), color_mode=False, response=None)
    prep = stills.prepare(still, restore_jpeg=True)
    expected = bgr_to_luma(jpegq.restore_frame(jpg, stills.DEBLOCK_ITERATIONS, colour=False)["y"], True, None)
    np.testing.assert_allclose(prep["frames"][0], expected, atol=1e-4)


def test_response_inconsistency_refuses_when_no_exposure_reaches_min_observations():
    lut = ((np.arange(256, dtype=np.float32) / 255.0) ** 2.2)[None, :]
    curve = response.ResponseCurve(lut, "luma", (0.01, 0.04), ((0, 255),), 128, "test", 0.0)
    # 8x8 has 64 pixels < MIN_CONSISTENCY_OBSERVATIONS (100): must raise, never silently return 0.0
    stack = np.zeros((2, 8, 8, 1), np.uint8)
    stack[0] = 100
    stack[1] = 100  # physically inconsistent with a 4x exposure jump
    with pytest.raises(ValueError, match="too few well-exposed pixels"):
        response._inconsistency_dn(stack, np.array([0.01, 0.04]), curve)


def test_distortion_jac_is_sparse_and_zero_inliers_raises_clean_value_error(monkeypatch):
    est = DistortionEstimator((128, 128))
    est._pid = np.array([0, 0, 1, 1], np.int64)
    est._pairs = [(np.zeros((2, 2)), np.zeros((2, 2))), (np.zeros((2, 2)), np.zeros((2, 2)))]
    # Ensure _jac_full never calls np.hstack to build a dense zero block
    monkeypatch.setattr(distortion.np, "hstack", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("dense hstack")))
    Jk = np.ones((8, 2), np.float64)
    J = est._jac_full(Jk)
    assert sp.isspmatrix_csr(J) and J.shape == (8, 6)
    np.testing.assert_allclose(J[:, :2].toarray(), Jk)
    np.testing.assert_allclose(J[:, 2:].toarray(),
                               [[-1, 0, 0, 0], [0, -1, 0, 0], [-1, 0, 0, 0], [0, -1, 0, 0],
                                [0, 0, -1, 0], [0, 0, 0, -1], [0, 0, -1, 0], [0, 0, 0, -1]])

    # If a converged solve still leaves zero inliers, result() must raise a clear ValueError (not concatenate error)
    est2 = DistortionEstimator((128, 128))
    rng = np.random.default_rng(1)
    est2._pairs = [(rng.uniform(10, 118, (10, 2)), rng.uniform(10, 118, (10, 2))) for _ in range(4)]
    monkeypatch.setattr(est2, "progress", lambda: {"ready": True, "missing": [], "field_coverage": 0.9})

    class _Sol:
        success = True
        message = "ok"
        x = np.zeros(2 + 2 * 4)

    monkeypatch.setattr(distortion, "least_squares", lambda *a, **kw: _Sol())
    with pytest.raises(ValueError, match="no inlier"):
        est2.result()


def test_jpegq_rejects_malformed_sof_and_zero_dqt_with_value_error():
    # Truncated SOF0 (declares 3 components but provides only 1 byte after nc)
    trunc_sof = b"\xff\xd8\xff\xc0\x00\x09\x08\x00\x10\x00\x10\x03\x01\xff\xd9"
    with pytest.raises(ValueError):
        jpegq.parse_jpeg(trunc_sof)

    # SOF0 with 0 sampling factor (h=0, v=0)
    zero_hv = b"\xff\xd8\xff\xdb\x00\x43\x00" + bytes([8] * 64) + b"\xff\xc0\x00\x0b\x08\x00\x10\x00\x10\x01\x01\x00\x00\xff\xd9"
    with pytest.raises(ValueError, match="sampling factor"):
        jpegq.parse_jpeg(zero_hv)

    # DQT with a 0 quantisation step
    zero_dqt = b"\xff\xd8\xff\xdb\x00\x43\x00" + bytes([0] + [8] * 63) + b"\xff\xc0\x00\x0b\x08\x00\x10\x00\x10\x01\x01\x11\x00\xff\xd9"
    with pytest.raises(ValueError, match="zero quantisation"):
        jpegq.parse_jpeg(zero_dqt)


def test_kinematics_motion_match_rejects_double_negative_overlap(monkeypatch):
    a = np.zeros((16, 16), np.float32)
    b = np.zeros((16, 16), np.float32)
    monkeypatch.setattr(kinematics, "phase_shift", lambda *_a, **_kw: (28.0, 28.0, 0.5))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dx, dy, q = kinematics.motion_match(a, b)
    assert (dx, dy, q) == (28.0, 28.0, 0.0)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_objective_calibration_has_data_includes_optics_calibrations(tmp_path):
    store = CalibrationStore(tmp_path / "cal")
    for attr, val in (
        ("lateral_ca", {"640x480": chromatic.LateralCA((640, 480), 1.002, (0.0, 0.0), 0.998, (0.0, 0.0)).to_json()}),
        ("measured_psf", {"640x480": {"psf_sigma_px": 1.1, "mtf50_cyc_per_px": 0.25, "date": "2026-11-30"}}),
        ("distortion", {"640x480": RadialModel((480, 640), -0.02, 0.0).to_json()}),
    ):
        c = ObjectiveCalibration("ObjB")
        setattr(c, attr, val)
        assert c.has_data, f"has_data must be True when {attr} is present"

    # Renaming ObjA onto ObjB that holds only measured_psf must be refused by commit_edit
    obj_a = resolve("10x / 0.25")
    obj_b = resolve("40x / 0.85")
    store.get(obj_b).measured_psf["640x480"] = {"psf_sigma_px": 1.1, "mtf50_cyc_per_px": 0.25, "date": "2026-11-30"}
    old_set = ObjectiveSet([obj_a, obj_b])
    renamed_a = obj_a.__class__(**{**obj_a.__dict__, "name": obj_b.name})
    with pytest.raises(ObjectiveError):
        commit_edit(None, store, old_set, [renamed_a], renames={obj_a.name: obj_b.name})


def test_stacking_nan_noise_falls_back_to_finite_rl_threshold(monkeypatch):
    rng = np.random.default_rng(42)
    base = rng.normal(120.0, 20.0, (96, 96)).astype(np.float32)
    frames = [base.copy() for _ in range(4)]

    # Force a large shift on one frame so no pixel has count == nu (valid is all False -> noise_stack is NaN)
    from microtopos import stacking

    class _Reg:
        def __init__(self, dx):
            self.ok = True
            self.warp = np.array([[1.0, 0.0, dx], [0.0, 1.0, 0.0]], np.float32)

    shifts_iter = iter([_Reg(0.0), _Reg(0.0), _Reg(96.0)])
    monkeypatch.setattr(stacking, "register_pair", lambda *_a, **_kw: next(shifts_iter))
    seen_sigma = []
    real_rl = stacking.richardson_lucy

    def spy_rl(img, psf, noise_sigma, *a, **kw):
        seen_sigma.append(noise_sigma)
        return real_rl(img, psf, noise_sigma, *a, **kw)

    monkeypatch.setattr(stacking, "richardson_lucy", spy_rl)
    r = stack_frames(frames, deconvolve_psf_sigma=1.0)
    assert math.isnan(r["noise_sigma_stack"])
    assert seen_sigma and math.isfinite(seen_sigma[0]) and seen_sigma[0] > 0


def test_flat_estimate_linearize_uses_linearized_thresholds(tmp_path):
    eng = LiveEngine(CalibrationStore(tmp_path / "cal"), resolve("10x / 0.25"))
    eng.linearize = True
    eng.start_flat_estimate()
    frame = np.full((128, 128, 3), 128, np.uint8)
    eng.process_frame(frame, 0.04, 1)
    est = eng._flat_req["est"]
    expected_sat = float(bgr_to_luma(np.array([[250]], np.uint8), True, None)[0, 0])
    expected_black = float(bgr_to_luma(np.array([[4]], np.uint8), True, None)[0, 0])
    assert est.saturation == pytest.approx(expected_sat, rel=1e-5)
    assert est.black_floor == pytest.approx(expected_black, rel=1e-5)


def test_readout_and_distortion_cancel_on_source_or_shape_change_and_disp_tracks_skips(tmp_path):
    store = CalibrationStore(tmp_path / "cal")
    eng = LiveEngine(store, resolve("10x / 0.25"))
    src1 = _DummySource("Cam1")
    eng.set_source(src1)
    f_small = np.full((128, 128, 3), 100, np.uint8)

    # 1. Source change cancels readout estimate cleanly
    eng.start_readout_estimate()
    eng.process_frame(f_small, 0.04, 1)
    eng.set_source(_DummySource("Cam2"))
    eng.process_frame(f_small, 0.08, 2)
    assert eng.readout_progress() is None
    assert eng.readout_status and "cancelled" in eng.readout_status

    # 2. Capture size change cancels readout estimate cleanly
    eng.start_readout_estimate()
    eng.process_frame(f_small, 0.12, 3)
    eng.process_frame(np.full((160, 160, 3), 100, np.uint8), 0.16, 4)
    assert eng.readout_progress() is None
    assert eng.readout_status and "cancelled" in eng.readout_status

    # 3. Skipped frames (seq gap = 4) must accumulate full displacement in r["disp"], not shift / 4
    eng.start_readout_estimate()
    eng._frame_shape = (128, 128)
    prev = np.full((128, 128), 100.0, np.float32)
    eng._seq_hist.append(10)
    still_feat = kinematics.Features(0.0, 0.99, 0.0, 0.0, 1.0, 0.0, dx_field=0.0, dy_field=0.0, cut=False)
    eng._feed_readout(prev, still_feat)
    eng._seq_hist.append(14)  # step = 4 frames skipped
    fast_feat = kinematics.Features(20.0, 0.95, 0.0, 0.0, 1.0, 0.0, dx_field=20.0 / 128.0, dy_field=0.0, cut=False)
    eng._feed_readout(prev, fast_feat)
    assert eng._ro_req["disp"][0] == pytest.approx(20.0, abs=1e-4)

    # 4. Distortion estimate sets status when objective changes mid-pan
    eng.start_distortion_estimate()
    eng.process_frame(f_small, 0.20, 5)
    eng.set_objective(resolve("40x / 0.85"))
    eng.process_frame(f_small, 0.24, 6)
    assert eng._dist_req is None
    assert eng.distortion_status and "cancelled" in eng.distortion_status


def test_gui_cancellation_button_reset_and_zero_min_exposure(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(main_window, "list_cameras", list)
    w = main_window.MainWindow(simulator_only=True, data_dir=tmp_path)
    notes = []
    w.notify = lambda m, k="info", *a, **kw: notes.append((k, m))
    try:
        w.timer.stop()
        # Distortion button resets when engine auto-cancels on objective change
        w.btn_measure_dist.click()
        assert w.btn_measure_dist.text() == "Cancel distortion measurement"
        w.engine.distortion_status = "Lens distortion measurement cancelled: the camera mode or objective changed."
        w.engine._dist_req = None
        w._poll_distortion()
        assert w.btn_measure_dist.text() == "Measure lens distortion"
        assert any("cancelled" in m for _, m in notes)

        # Readout button resets when engine auto-cancels
        w.btn_measure_ro.click()
        assert w.btn_measure_ro.text() == "Cancel rolling-shutter measurement"
        w.engine.readout_status = "Rolling shutter measurement cancelled: the camera or capture size changed."
        w.engine._ro_req = None
        w._poll_readout()
        assert w.btn_measure_ro.text() == "Measure rolling shutter"

        # _ca_collect cancels and re-enables button when source_generation changes instead of looping forever
        w._ca_req = {"frames": [], "seq": -1, "gen": w.engine.source_generation - 1, "obj": w.obj,
                     "t0": 0.0, "shape": None}
        w.btn_measure_ca.setEnabled(False)
        w._ca_collect()
        assert w.btn_measure_ca.isEnabled() and w._ca_req is None

        # _exposure_series handles V4L2 min == 0 without ValueError
        monkeypatch.setattr(w.source, "exposure_range", lambda: (0, 1000), raising=False)
        series = w._exposure_series(5)
        assert series[0] == 1 and series[-1] == 1000 and len(series) == 5
    finally:
        w.close()
        app.processEvents()
