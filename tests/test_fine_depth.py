"""The second depth fit at capture resolution (sff.FinePeak, sff.add_fine_detail, ZSettings.fine_depth): the streaming
fit against a direct least-squares fit, its error estimate against repeated noise, and the height map against the
simulator's true surface, with and without enough texture."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from microtopos import sff, zstack
from microtopos.calibration import bgr_to_luma
from microtopos.selftest import _obj
from microtopos.simulator import SpecimenSimulator

W, H = 960, 240


def _curves(z, peak, width, noise, rng):
    lf = -((z[:, None, None] - peak) ** 2) / (2.0 * width**2) + rng.normal(0.0, noise, (len(z), *peak.shape))
    return np.exp(lf)


@pytest.mark.parametrize("descending", [False, True])
def test_the_streaming_fit_equals_a_direct_least_squares_fit(descending):
    rng = np.random.default_rng(1)
    z = np.sort(rng.uniform(-4.0, 4.0, 60))[:: -1 if descending else 1]  # uneven steps, as in a hand sweep
    peak = rng.uniform(-4.0, 4.0, (40, 7))  # up to the ends of the sweep, where the window is one-sided
    centre = peak + rng.uniform(-0.3, 0.3, peak.shape)
    fv, h = _curves(z, peak, 1.0, 0.05, rng), 1.5
    fit = sff.FinePeak(centre, h)
    for fm, zk in zip(fv, z, strict=True):
        fit.add(fm, zk)
    offset, _ = fit.result()
    checked = 0
    for y, x in np.ndindex(peak.shape):
        near = np.abs(z - centre[y, x]) <= h
        a, b, _ = np.polyfit(z[near] - centre[y, x], np.log(fv[near, y, x]), 2) if near.sum() >= 5 else (1, 0, 0)
        want = -b / (2 * a) if a < 0 and abs(b / (2 * a)) <= h else np.nan
        if np.isnan(want):
            assert np.isnan(offset[y, x])
        else:
            assert offset[y, x] == pytest.approx(want, abs=2e-3)
            checked += 1
    assert checked > 200


def test_the_stated_error_is_the_scatter_of_repeated_fits():
    rng = np.random.default_rng(2)
    z = np.linspace(-3.0, 3.0, 61)
    peak = np.zeros((64, 64))
    fit = sff.FinePeak(peak + 0.2, 1.5)
    for fm, zk in zip(_curves(z, peak, 1.0, 0.1, rng), z, strict=True):
        fit.add(fm, zk)
    offset, noise = fit.result()
    assert np.mean(offset) == pytest.approx(-0.2, abs=0.004)
    assert np.std(offset) == pytest.approx(np.sqrt(np.mean(noise**2)), rel=0.06)


def _surface(rng, sigma, shape=(120, 200)):
    s = cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), sigma)
    return s / s.std()


def test_detail_is_added_in_proportion_to_what_noise_does_not_explain():
    rng = np.random.default_rng(3)
    coarse, relief = 10.0 * _surface(rng, 20.0), _surface(rng, 2.0)
    size = coarse.shape[::-1]
    for noise, low, high in ((0.1, 0.97, 1.0), (1.0, 0.40, 0.60)):  # Wiener weight 1 / (1 + noise^2)
        offset = relief + noise * _surface(rng, 2.0)
        out, share = sff.add_fine_detail(coarse, offset, np.full_like(offset, noise), 3)
        assert low <= share <= high
        gain = float(np.sum((out - coarse) * relief) / np.sum(relief**2))
        assert low - 0.05 <= gain <= high + 0.05
    pure = _surface(rng, 2.0)  # an offset that is all noise
    out, share = sff.add_fine_detail(coarse, pure, np.ones_like(pure), 3)
    assert share < 0.15 and np.std(out - coarse) < 0.25
    # finer grid in, pixels without a fine fit and pixels without a height
    fine = cv2.resize(relief, (2 * size[0], 2 * size[1]), interpolation=cv2.INTER_LINEAR)
    fine[:40] = np.nan
    holed = coarse.copy()
    holed[60:70, 50:60] = np.nan
    out, _ = sff.add_fine_detail(holed, fine, np.full_like(fine, 0.05), 3)
    assert np.array_equal(out[:19], coarse[:19])
    assert np.array_equal(np.isnan(out), np.isnan(holed))
    assert np.nanstd((out - holed - relief)[25:]) < 0.1


def _sweep(name, seed, contrast=1.0):
    """(frames, z, objective, µm/px, true height) of a simulated sweep; contrast < 1 fades the texture under fixed noise."""
    obj = _obj(name)
    sim = SpecimenSimulator(seed, obj, W, H, world_margin=1.2)
    _, truth = sim.truth_patch()
    z = np.linspace(truth.min() - 1.5 * obj.dof_um, truth.max() + 1.5 * obj.dof_um, 40)
    rng, frames = np.random.default_rng(seed), []
    for zk in z:
        sim.focus_z_um = float(zk)
        g = bgr_to_luma(sim.render(noise=contrast == 1.0)[0]).astype(np.float32)
        if contrast != 1.0:
            g = np.clip(np.rint(0.5 * g.mean() + contrast * (g - g.mean()) + rng.normal(0, 1.3, g.shape)), 0, 255)
        frames.append(g.astype(np.float32))
    return frames, z, obj, sim.um_per_px, truth


def _run(sweep, **settings):
    frames, z, obj, um, _ = sweep
    return zstack.reconstruct(frames, z, obj, um, "um", settings=zstack.ZSettings(proc_width=W // 2, **settings))


def _error_and_gain(result, sweep):
    """(RMS height error in depths of field, gain of the relief about 10 px wide) at the capture resolution."""
    truth, obj = sweep[4], sweep[2]
    h = cv2.resize(result["height"], (W, H), interpolation=cv2.INTER_LINEAR)
    inner = (slice(24, -24),) * 2
    ok = np.isfinite(h)[inner]
    e = (h - truth)[inner][ok]
    filled = np.where(np.isfinite(h), h, truth).astype(np.float32)
    band = [cv2.GaussianBlur(a, (0, 0), 2) - cv2.GaussianBlur(a, (0, 0), 4) for a in (filled, truth.astype(np.float32))]
    a, b = (q[inner][ok] for q in band)
    return float(np.std(e)) / obj.dof_um, float(np.sum(a * b) / np.sum(b * b))


@pytest.mark.parametrize("name, seed", [("10x / 0.25", 5), ("4x / 0.10", 3)])
def test_frames_wider_than_the_processing_width_keep_their_fine_relief(name, seed):
    sweep = _sweep(name, seed)
    coarse, fine = _run(sweep, fine_depth=False), _run(sweep)
    (e0, g0), (e1, g1) = _error_and_gain(coarse, sweep), _error_and_gain(fine, sweep)
    assert e1 < 0.75 * e0  # measured 0.57 and 0.67
    assert g0 < 0.3 and 0.4 < g1 < 1.05  # measured 0.26 -> 0.63 and 0.15 -> 0.48
    assert np.array_equal(np.isnan(coarse["height"]), np.isnan(fine["height"]))
    assert coarse["fine_detail_share"] is None and 0.4 < fine["fine_detail_share"] <= 1.0


def test_a_faint_texture_leaves_the_height_map_as_it_was():
    sweep = _sweep("10x / 0.25", 5, contrast=0.04)
    coarse, fine = _run(sweep, fine_depth=False), _run(sweep)
    assert np.isfinite(coarse["height"]).mean() > 0.5  # there is a height map to spoil
    assert fine["fine_detail_share"] < 0.02
    assert np.nanstd(fine["height"] - coarse["height"]) < 0.005 * sweep[2].dof_um


def test_strips_and_one_piece_give_the_same_fine_heights(monkeypatch):
    sweep = _sweep("10x / 0.25", 5)
    whole = _run(sweep)
    monkeypatch.setattr(zstack, "plan_strips", lambda *_a, **_k: 3)
    strips = _run(sweep)
    assert strips["n_strips"] == 3 and whole["n_strips"] == 1
    assert strips["fine_detail_share"] == pytest.approx(whole["fine_detail_share"], abs=1e-3)
    assert np.nanmax(np.abs(strips["height"] - whole["height"])) < 0.01 * sweep[2].dof_um


def test_nothing_is_fitted_twice_when_the_frames_fit_the_processing_width():
    frames, z, obj, um, _ = _sweep("10x / 0.25", 5)
    r = zstack.reconstruct(frames, z, obj, um, "um", settings=zstack.ZSettings(proc_width=W))
    assert r["fine_detail_share"] is None
