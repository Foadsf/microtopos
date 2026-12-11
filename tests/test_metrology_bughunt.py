"""Regression tests for the metrology / focus / calibration slice (ME-1..ME-12) of the 2026-12-10 bug hunt.

Every test here fails on the base branch (verified with `git stash`) and passes with the fix. Numerical
claims are checked against closed forms or independently built ground truth, per AGENTS.md rule 3.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
import test_edgemtf as te
import test_flatfield as tf

from microtopos import batch, export, metrology
from microtopos.batch import run_batch
from microtopos.calibration import radiometric_key
from microtopos.edgemtf import measure_edge
from microtopos.objectives import Objective, default_set, resolve
from microtopos.recording import RecordingWriter
from microtopos.sff import theoretical_fwhm_um
from microtopos.simulator import SpecimenSimulator

OBJ = resolve("10x / 0.25", objset=default_set())


def _jpeg(img):
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.reshape(-1)


def _sim_recording(folder, n_sweep=70):
    """One simulated hand sweep (as in tests/test_pipeline.py), as a recording on disk."""
    sim = SpecimenSimulator(3, OBJ)
    zs = sim.sweep_trajectory(n_frames=n_sweep)
    z0 = float(zs[0])
    w = RecordingWriter(folder, "sim")
    path = [z0] * 40 + list(zs) + [float(zs[-1])] * 40
    for i, z in enumerate(path):
        sim.focus_z_um = z
        bgr, _ = sim.render()
        w.add(_jpeg(bgr), i + 1, 0.04 * i)
    w.close()


# -------------------------------------------------------------------------------- ME-1 / ME-2 (batch)

def test_batch_typed_in_z_is_estimated_not_calibrated(tmp_path):
    """ME-1: a --z-um-per-frame value typed on the command line is stated, not measured against a
    reference for this data, so the sweep report must say ESTIMATED (run_stepped already does)."""
    _sim_recording(tmp_path / "rec")
    s = run_batch(tmp_path / "rec", tmp_path / "out", z_um_per_frame=0.5, log=lambda *_: None)
    assert s["sweeps"] and "error" not in s["sweeps"][0], s["sweeps"]
    report = json.loads((tmp_path / "out" / "sweep-01" / "report.json").read_text(encoding="utf-8"))
    assert report["z_status"] == "ESTIMATED", report["z_status"]
    assert "as stated" in report["z_source"] and "--z-um-per-frame" in report["z_source"], report["z_source"]
    assert "0.5" in report["z_source"]


def test_batch_main_exits_nonzero_when_every_sweep_failed(tmp_path, monkeypatch):
    """ME-2: a batch whose sweeps were detected but all failed to reconstruct must exit non-zero, and
    batch.json must record how many reconstructed."""
    _sim_recording(tmp_path / "rec")

    def boom(*a, **k):
        raise ValueError("no focus information in this sweep")

    monkeypatch.setattr("microtopos.batch.zstack.reconstruct", boom)
    with pytest.raises(SystemExit) as e:
        batch.main([str(tmp_path / "rec"), str(tmp_path / "out")])
    assert e.value.code != 0
    s = json.loads((tmp_path / "out" / "batch.json").read_text(encoding="utf-8"))
    assert s["sweeps"] and all("error" in x for x in s["sweeps"])
    assert s["ok"] == 0


# -------------------------------------------------------------------------------- ME-3 / ME-4

def test_profile_parameters_flat_profile_withholds_skewness_and_kurtosis():
    """ME-3: a flat roughness profile has undefined skewness/kurtosis (Gaussian kurtosis is 3, not 0),
    so Rsk/Rku must be absent, not 0.0. A sine control pins the values when they are defined: Rsk = 0
    and Rku = 3/2 exactly (mean(sin^4) / mean(sin^2)^2 = (3/8) / (1/2)^2)."""
    flat = np.full(200, 2.5, np.float64)
    res = metrology.profile_parameters(flat, 0.5)
    assert res["Ra"] == pytest.approx(0.0, abs=1e-12) and res["Rq"] == pytest.approx(0.0, abs=1e-12)
    assert "Rsk" not in res and "Rku" not in res, res
    x = np.arange(4000, dtype=np.float64) * 0.5
    sine = np.sin(2.0 * np.pi * x / 20.0)  # 100 whole periods: line levelling leaves the sine
    res = metrology.profile_parameters(sine, 0.5)
    assert res["Rsk"] == pytest.approx(0.0, abs=0.02)
    assert res["Rku"] == pytest.approx(1.5, rel=0.02)


def test_height_parameters_flat_surface_withholds_skewness_and_kurtosis():
    """ME-4: a flat surface must not report Ssk/Sku as NaN (Sdq/Sdr are omitted in the same function);
    analyze() output must then be strict-JSON serialisable."""
    z = np.full((64, 64), 3.0, np.float32)
    hp = metrology.height_parameters(z, 1.0)
    assert hp["Sa"] == pytest.approx(0.0, abs=1e-12) and hp["Sq"] == pytest.approx(0.0, abs=1e-12)
    assert hp["Sp"] == pytest.approx(0.0, abs=1e-12) and hp["Sz"] == pytest.approx(0.0, abs=1e-12)
    assert "Ssk" not in hp and "Sku" not in hp, hp
    r = metrology.analyze(z, np.full((64, 64), 128, np.float32), 1.0, "um", 2.0)
    assert "Ssk" not in r and "Sku" not in r
    json.dumps(export._jsonable(r), allow_nan=False)  # raises if any NaN survived into the report


# -------------------------------------------------------------------------------- ME-5

def _gauss_peaks(shape, centres, amps, sigma=4.0):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    z = np.zeros(shape, np.float64)
    for (r, c), a in zip(centres, amps):
        z += a * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * sigma * sigma))
    return z.astype(np.float32)


def test_feature_parameters_withhold_s5p_s5v_s10z_with_fewer_than_five_peaks():
    """ME-5: S5p/S5v are the means of the FIVE highest peaks / deepest pits (ISO 25178-2). With two
    peaks the mean of two is not S5p, so S5p, S5v and S10z must be withheld; Spd still counts the two.
    With five peaks and five pits the closed-form means (peak heights above the mean plane) are reported."""
    centres = [(20, 20), (20, 60)]
    z2 = _gauss_peaks((80, 80), centres, [5.0, 3.0])
    f = metrology.feature_parameters(z2, 1.0)
    area_mm2 = 80 * 80 * (1e-3) ** 2
    assert f["Spd_per_mm2"] == pytest.approx(2 / area_mm2, rel=0.01)
    assert "S5p" not in f and "S5v" not in f and "S10z" not in f, f
    pcentres = [(20, 20), (20, 60), (20, 100), (60, 20), (60, 100)]
    pitcentres = [(60, 60), (100, 20), (100, 60), (100, 100), (40, 60)]
    amps = [1.0, 2.0, 3.0, 4.0, 5.0]
    z5 = _gauss_peaks((120, 120), pcentres, amps) - _gauss_peaks((120, 120), pitcentres, amps)
    f5 = metrology.feature_parameters(z5, 1.0)
    mean_plane = float(np.mean(z5))
    s5p_true = float(np.mean([z5[r, c] for r, c in pcentres])) - mean_plane
    s5v_true = float(np.mean([-(z5[r, c]) for r, c in pitcentres])) + mean_plane
    assert f5["S5p"] == pytest.approx(s5p_true, rel=0.01), (f5["S5p"], s5p_true)
    assert f5["S5v"] == pytest.approx(s5v_true, rel=0.01), (f5["S5v"], s5v_true)
    assert f5["S10z"] == pytest.approx(s5p_true + s5v_true, rel=0.01)
    assert f5["S10z"] == pytest.approx(f5["S5p"] + f5["S5v"], rel=1e-9)


# -------------------------------------------------------------------------------- ME-6

def test_level_three_points_refuses_near_collinear_points():
    """ME-6: points spanning 2000 px in x but 1 px in y pass the old absolute-determinant check, yet the
    fitted slope in the short direction is amplified ~2000x by height noise. They must be refused, while
    a fat triangle on the same plane still removes the tilt exactly."""
    yy, xx = np.mgrid[0:2000, 0:2100].astype(np.float64)
    z = (3.0 + 0.004 * xx - 0.007 * yy).astype(np.float32)
    with pytest.raises(ValueError, match="collinear"):
        metrology.level_three_points(z, [(0.0, 0.0), (1000.0, 0.0), (2000.0, 1.0)])
    leveled = metrology.level_three_points(z, [(10.0, 10.0), (2000.0, 10.0), (1000.0, 1990.0)],
                                           radius_px=2)
    assert np.nanmax(np.abs(leveled)) < 1e-4


# -------------------------------------------------------------------------------- ME-7

def test_profile_parameters_withholds_rz_when_a_section_has_no_valid_samples():
    """ME-7: a λc section with no valid samples must not silently drop out of the Rz mean while
    n_sections still reports the full count, and a 1-sample section must not contribute a 0.0 range.
    Rz is withheld and n_sections_used reports how many sections qualified (77 of 78 here)."""
    step_um, lam_c, n = 0.5, 25.0, 4000
    x = np.arange(n, dtype=np.float64) * step_um
    prof = np.sin(2.0 * np.pi * x / 8.0) + 3.0 * np.sin(2.0 * np.pi * x / 100.0)
    whole = metrology.profile_parameters(prof, step_um, lam_c_um=lam_c)
    assert "Rz" in whole and whole["n_sections"] == 78 and whole["n_sections_used"] == 78
    holed = prof.copy()
    # Section 10 of the evaluation length covers x in [274.75, 299.75) µm, i.e. samples 550..599.
    holed[550:600] = np.nan
    res = metrology.profile_parameters(holed, step_um, lam_c_um=lam_c)
    assert "Rz" not in res, res
    assert res["n_sections"] == 78 and res["n_sections_used"] == 77
    assert "Ra" in res and "Rq" in res  # only Rz is withheld


# -------------------------------------------------------------------------------- ME-8

def test_measure_edge_with_dark_plateau_at_zero_dn():
    """ME-8: a dark plateau at 0 DN is a valid dark level, not clipping. The edge must measure with the
    same MTF50 / sigma as the same edge with DARK = 40, while a genuinely saturated bright side is still
    refused."""
    dark0 = te.render_edge(128, 192, 1.5, 8.0, dark=0.0, bright=200.0).astype(np.uint8)
    r0 = measure_edge(dark0)
    assert r0["dark_level"] == pytest.approx(0.0, abs=1.0)
    assert r0["edge_contrast"] == pytest.approx(200.0, rel=0.01)
    dark40 = te.render_edge(128, 192, 1.5, 8.0, dark=40.0, bright=200.0).astype(np.uint8)
    r40 = measure_edge(dark40)
    assert r0["mtf50_cyc_per_px"] == pytest.approx(r40["mtf50_cyc_per_px"], rel=0.03)
    assert r0["psf_sigma_px"] == pytest.approx(1.5, rel=0.05)
    assert r0["psf_sigma_px"] == pytest.approx(r40["psf_sigma_px"], rel=0.03)
    saturated = te.render_edge(128, 192, 1.5, 8.0, dark=40.0, bright=255.0).astype(np.uint8)
    with pytest.raises(ValueError, match="clipped"):
        measure_edge(saturated)


# -------------------------------------------------------------------------------- ME-9

def _flat_measure(im):
    return np.full(im.shape, float(im.max() - im.min()), np.float32)


def test_theoretical_fwhm_returns_none_on_a_small_texture():
    """ME-9: a texture smaller than ~40 px on a side leaves an empty crop after the 20 px border cut, so
    np.percentile raised instead of the documented None. A 256 px texture still gives a value."""
    obj = Objective("ruler 0.5", 10.0, 0.5)
    x = np.arange(256)
    big = np.tile((128 + 60 * np.cos(2 * np.pi * x / 16)).astype(np.float32), (256, 1))
    assert theoretical_fwhm_um(obj, 1.0, _flat_measure, big) is not None
    small = np.tile((128 + 60 * np.cos(2 * np.pi * np.arange(32) / 16)).astype(np.float32), (32, 1))
    assert theoretical_fwhm_um(obj, 1.0, _flat_measure, small) is None


# -------------------------------------------------------------------------------- ME-10

def test_radiometric_key_distinguishes_close_exposures():
    """ME-10: darks recorded at 7.8 ms and 8.4 ms shared the key '@8' (integer rounding), so the wrong
    dark was applied. Keys are now at 0.1 ms as recorded, while whole-ms exposures keep their old key."""
    assert radiometric_key((10, 20), 7.8) != radiometric_key((10, 20), 8.4)
    assert radiometric_key((10, 20), 7.8) == "20x10@7.8"
    assert radiometric_key((10, 20), 8.4) == "20x10@8.4"
    assert radiometric_key((10, 20), 8.0) == "20x10@8"  # legacy integer keys still match
    assert radiometric_key((10, 20), None) == "20x10@auto"
    darks = {radiometric_key((10, 20), 7.8): "dark-7.8", radiometric_key((10, 20), 8.4): "dark-8.4"}
    assert darks[radiometric_key((10, 20), 7.8)] == "dark-7.8"
    assert darks[radiometric_key((10, 20), 8.4)] == "dark-8.4"


# -------------------------------------------------------------------------------- ME-11

def test_analyze_default_s_filter_note_is_in_warnings_too():
    """ME-11: when the default λs is unresolvable at this sampling, the note must appear in warnings as
    well as filter_notes, so a consumer reading only warnings learns the S-filter was not applied."""
    rng = np.random.default_rng(0)
    z = rng.normal(0.0, 1.0, (64, 64)).astype(np.float32)
    edf = np.full((64, 64), 128, np.float32)
    # λs defaults to the optical cutoff (lateral_cutoff_um = 2.0 µm) at 1.0 µm/px: 2 px < 4 px, unresolvable.
    r = metrology.analyze(z, edf, 1.0, "um", 2.0)
    assert r["lambda_s_um"] == 0.0
    assert r["filter_notes"] and "No S-filter" in r["filter_notes"][0]
    assert any("No S-filter" in w for w in r["warnings"]), r["warnings"]
    assert r["filter_notes"][0] in r["warnings"]


# -------------------------------------------------------------------------------- ME-12

def test_flat_estimator_singular_result_is_a_value_error_not_linalg_error():
    """ME-12(a): result() must raise the documented ValueError('not ready') when the normal equations are
    singular, even if progress() reports ready. The singular state is set up directly: it is the state the
    guard exists for (a polynomial direction left unobserved by the accumulated motion)."""
    est = tf.estimate(1, tf.lissajous(100, 0.6))
    assert est.progress()["ready"]
    est._N[:] = 0.0
    # LinAlgError subclasses ValueError, so the match and the exact type are what distinguish the
    # documented refusal from the raw linear-algebra error.
    with pytest.raises(ValueError, match="not ready") as exc:
        est.result()
    assert type(exc.value) is ValueError


def test_flat_estimator_level_ignores_frames_with_no_valid_pixels():
    """ME-12(b): an accepted frame with no valid pixels (all black here) must not drag the default level
    down: the level is the mean over the frames that had valid pixels. On the base the two black frames
    divide the level by 102/100, a ~2 % bias."""
    est = tf.estimate(1, tf.lissajous(100, 0.6))
    assert est.progress()["ready"]
    frames_before = est.progress()["frames"]
    before = est.result()["flat"].copy()
    black = np.zeros((tf.H, tf.W), np.float32)
    assert est.add(black, (30.0, 20.0)) and est.add(black, (30.0, 20.0))
    after = est.result()["flat"]
    assert after.mean() == pytest.approx(before.mean(), rel=1e-6), (after.mean(), before.mean())
    np.testing.assert_allclose(after, before, rtol=1e-6)
    assert est.result()["frames_used"] == frames_before + 2
