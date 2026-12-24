"""Accuracy of the depth fit and of the refinement after it, against closed forms and simulated ground truth.

The peak-fit window is sized in z (sff.PEAK_WINDOW_FWHM), so more frames over the same travel must give better heights
and the same focus-curve width; the refinement may smooth only what the measured noise explains.
"""

import cv2
import numpy as np
import pytest

from microtopos import sff, zstack
from microtopos.selftest import _frames, _obj
from microtopos.simulator import SpecimenSimulator

SIGMA = 1.0  # of the Gaussian focus curves below, z units
SHAPE = (120, 160)


def _curves(n: int, noise: float, peaks: tuple[float, float] = (-1.0, 1.0)):
    """Gaussian focus curves of known peak and width on n samples over -5..5, with white noise on the log values."""
    r = np.random.default_rng(5)
    z = np.linspace(-5.0, 5.0, n)
    peak = r.uniform(*peaks, SHAPE)
    lf = -((z[:, None, None] - peak) ** 2) / (2 * SIGMA**2)
    lf = np.maximum(lf, -4.0)  # the floor a real curve has
    return np.exp(lf + r.normal(0.0, noise, lf.shape)).astype(np.float32), z, peak


def _rms(fit, peak):
    return float(np.sqrt(np.mean((fit.z_raw - peak) ** 2)))


def test_four_times_the_frames_halve_the_height_noise():
    """Independent noise per frame averages down as 1 / sqrt(frames). With a window of 5 samples it grew instead."""
    err = {n: _rms(sff.fit_depth(*_curves(n, 0.05)[:2]), _curves(n, 0.05)[2]) for n in (41, 161)}
    assert err[161] == pytest.approx(err[41] / 2, rel=0.12), err


@pytest.mark.parametrize("n", [41, 161, 321])
def test_the_focus_curve_width_does_not_depend_on_the_frame_rate(n):
    """FWHM of a Gaussian = 2 sqrt(2 ln 2) sigma, whatever the number of frames (the DOF ruler divides by it)."""
    fv, z, _ = _curves(n, 0.05)
    assert sff.fit_depth(fv, z).fwhm_z_median == pytest.approx(2.3548 * SIGMA, rel=0.03)


@pytest.mark.parametrize("n", [41, 161])
def test_the_predicted_height_noise_is_the_scatter_for_white_noise(n):
    fv, z, peak = _curves(n, 0.05)
    fit = sff.fit_depth(fv, z)
    assert np.sqrt(np.mean(fit.z_noise**2)) == pytest.approx(_rms(fit, peak), rel=0.12)


def test_the_fit_is_centred_on_the_peak_and_not_on_the_highest_sample():
    """With noise of 0.3 the highest of 161 samples lies up to a sigma beside the peak. A window left around it gives
    0.065 rms, one moved to the fitted peak 0.047."""
    fv, z, peak = _curves(161, 0.3)
    assert _rms(sff.fit_depth(fv, z), peak) < 0.055


@pytest.mark.parametrize("noise", [0.05, 0.5])
def test_the_fit_window_follows_the_curve_and_not_its_noise(noise):
    fv, z, _ = _curves(161, noise)
    assert sff.peak_half_window(fv, z) == pytest.approx(sff.PEAK_WINDOW_FWHM * 2.3548 * SIGMA, rel=0.06)


def test_peaks_just_after_the_start_of_the_sweep():
    """0.3 to 1 sigma from the first frame. A window shortened to stay symmetric there has too few samples."""
    fv, z, peak = _curves(161, 0.15, (-4.7, -4.0))
    fit = sff.fit_depth(fv, z)
    valid = np.isfinite(fit.z)
    assert valid.mean() > 0.95
    err = (fit.z - peak)[valid]
    assert np.sqrt(np.mean(err**2)) < 0.11 and abs(err.mean()) < 0.03


@pytest.mark.characterization("the direction of a sweep did not matter before either; the new window and the search "
                              "for the nearest sample must keep it so")
def test_a_descending_sweep_gives_the_same_heights():
    fv, z, _ = _curves(81, 0.05)
    np.testing.assert_allclose(sff.fit_depth(fv[::-1], z[::-1]).z_raw, sff.fit_depth(fv, z).z_raw, atol=1e-4)


def _relief(noise: float):
    """Fine relief (period 10 px, amplitude 1) with noise correlated over 7 px, as a 7 px focus window makes it."""
    r = np.random.default_rng(2)
    _, x = np.mgrid[0:200, 0:200]
    truth = np.sin(2 * np.pi * x / 10.0).astype(np.float32)
    n = cv2.blur(r.normal(0, 1, truth.shape).astype(np.float32), (7, 7))
    z = truth + noise * n / n.std()
    guide = r.normal(100, 20, truth.shape).astype(np.float32)
    out, _ = sff.refine_depth(z, np.ones_like(z), guide, 3, np.full_like(z, max(noise, 1e-6)))
    return truth, z, out


def test_fine_relief_survives_the_refinement_when_there_is_no_noise():
    truth, _, out = _relief(0.0)
    c = (slice(20, -20),) * 2
    gain = float(np.sum(out[c] * truth[c]) / np.sum(truth[c] ** 2))
    assert gain == pytest.approx(1.0, abs=0.01)


def test_the_refinement_still_smooths_where_noise_dominates():
    truth, z, out = _relief(5.0)
    assert np.nanstd(out - truth) < 0.8 * np.std(z - truth)


@pytest.fixture(scope="module", params=[("10x / 0.25", 3), ("40x / 0.85", 2)], ids=lambda p: p[0])
def dense_sweep(request):
    name, seed = request.param
    obj = _obj(name)
    sim = SpecimenSimulator(seed, obj)
    _, truth = sim.truth_patch()
    zs = sim.sweep_trajectory(n_frames=130)
    frames, _ = _frames(sim, zs)
    return zstack.reconstruct(frames, zs, obj, obj.nominal_um_per_px(640), "um"), truth, obj


def _rmse(h, truth):
    c = (slice(16, -16),) * 2
    e = (h - truth)[c]
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean((e - np.median(e)) ** 2)))


def test_heights_of_a_dense_sweep(dense_sweep):
    """RMS height error against the simulated surface, noise, tremor, breathing and JPEG on. Before the window was
    sized in z: 0.117 (10x) and 0.077 (40x) of the depth of field."""
    r, truth, obj = dense_sweep
    limit = {"10x / 0.25": 0.095, "40x / 0.85": 0.067}[obj.name]
    assert _rmse(r["height"], truth) / obj.dof_um < limit


@pytest.mark.characterization("the fixed smoothing did not hurt the noisier heights of the 5-sample fit; it does hurt the "
                              "new ones (all of it applied: this test fails)")
def test_the_refinement_does_not_make_the_heights_worse(dense_sweep):
    r, truth, _ = dense_sweep
    raw = np.where(np.isfinite(r["height"]), r["height_raw"], np.nan)
    assert _rmse(r["height"], truth) < 1.03 * _rmse(raw, truth)
