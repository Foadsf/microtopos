"""Hand sweeps that turn back more than once: every turnaround is found and one pass through focus is used.

A real 4x recording (380 frames of a flat roughness specimen, turned back at frames 148 and 290) was cut at one
turnaround only, so the "monotonic part" reconstructed held the other one and passed through focus twice."""

import functools
import itertools

import cv2
import numpy as np
import pytest

from microtopos import sff, zstack
from microtopos.objectives import resolve
from microtopos.selftest import BUILTIN, _frames
from microtopos.simulator import SpecimenSimulator

OBJ = resolve("40x / 0.85", objset=BUILTIN)


def _through(levels, steps):
    """Positions of a knob that moves from level to level by `steps` per frame (one number, or one per pass), and the
    frames where it turns back."""
    z, turns = [levels[0]], []
    for (a, b), step in zip(itertools.pairwise(levels), np.broadcast_to(steps, len(levels) - 1), strict=True):
        m = round(abs(b - a) / step)
        z += list(a + (b - a) * np.arange(1, m + 1) / m)
        turns.append(len(z) - 1)
    return np.array(z), turns[:-1]


@functools.cache
def _simulated(levels, seed=22, per_pass=34):
    """Reconstruction of a simulated sweep between `levels` (0 and 1: 3 depths of field below and above the relief),
    the true turnarounds, the true height map (um) and the true um per frame."""
    sim = SpecimenSimulator(seed, OBJ)
    _, hz = sim.truth_patch()
    lo, hi = float(hz.min()) - 3 * OBJ.dof_um, float(hz.max()) + 3 * OBJ.dof_um
    step = (hi - lo) / per_pass
    zs, turns = _through([lo + f * (hi - lo) for f in levels], step)
    frames, _ = _frames(sim, zs)
    res = zstack.reconstruct(frames, None, OBJ, OBJ.nominal_um_per_px(frames[0].shape[1]), "frames",
                             settings=zstack.ZSettings(workers=2), z_sign=1)
    return res, turns, hz, step


def _check_heights(res, hz, step):
    """Heights in frames of the pass used, times the true um per frame, against the simulator's relief."""
    h = res["height"]
    gt = cv2.resize(hz, (h.shape[1], h.shape[0]), interpolation=cv2.INTER_AREA)
    ok = np.isfinite(h)
    assert ok.mean() > 0.85
    slope, offset = np.polyfit(gt[ok], h[ok] * step, 1)
    residual = h[ok] * step - (slope * gt[ok] + offset)
    assert abs(slope - 1) < 0.05, slope
    assert np.sqrt(np.mean(residual ** 2)) < 0.25 * OBJ.dof_um


def test_sweep_that_turned_back_twice_is_reconstructed_from_its_one_full_pass():
    """Like the real recording: from just past focus down and out, up through focus, and back to focus. The upward pass
    is the only one that takes the field through focus."""
    res, turns, hz, step = _simulated((0.6, 0.0, 1.0, 0.45))
    _check_heights(res, hz, step)
    assert len(res["reversals"]) == 2 and np.abs(np.subtract(res["reversals"], turns)).max() <= 2, (res["reversals"], turns)
    assert res["frames_used"] <= turns[1] - turns[0] + 5
    assert any(f"frames {res['reversals'][0]} and {res['reversals'][1]}" in w for w in res["warnings"])


def test_longer_pass_that_never_leaves_focus_on_one_side_is_not_the_one_used():
    """One turnaround: from focus slowly out to one side (the longer part), then a faster pass back through focus. The
    first part starts at focus, so most strips have no peak inside it; the second has them all inside."""
    out, back = np.linspace(0.0, 6.0, 41), np.linspace(6.0, -1.75, 32)  # 0.15 and 0.25 per frame
    res = _reconstruct_blurred(np.concatenate([out, back[1:]]))
    # neighbouring strips are 0.5 apart: 2 frames of the pass back, the higher one first
    strips = [float(np.nanmedian(c[:, 12:-12])) for c in np.array_split(res["height_raw"], len(STRIPS), axis=1)]
    assert np.abs((strips - np.mean(strips)) - (STRIPS.mean() - STRIPS) / 0.25).max() < 0.2, strips
    assert len(res["reversals"]) == 1 and abs(res["reversals"][0] - 40) <= 3, res["reversals"]
    assert res["reversals"][0] + 1 > res["frames_in"] - res["reversals"][0]  # the part not used is the longer one
    assert res["frames_used"] <= len(back) + 3
    assert not any("No single pass" in w for w in res["warnings"])


def test_sweep_without_any_pass_through_focus_says_so():
    """From focus out and back to focus: neither part has focus inside it."""
    z, turns = _through([0.0, 5.0, 0.0], 0.2)
    res = _reconstruct_blurred(z)
    assert any("No single pass" in w for w in res["warnings"])
    assert res["reversals"] == turns


STRIPS = np.linspace(-1.0, 1.0, 5)  # heights of the target's vertical strips


def _reconstruct_blurred(z):
    """Reconstruction of a random texture in vertical strips, each blurred by |z - its height| px, with a stated
    direction, so heights are frames since the start of the pass used."""
    rng = np.random.default_rng(5)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (240, 320)).astype(np.float32), (0, 0), 0.8)
    tex = 128 + 30 * tex / tex.std()
    cols = np.array_split(np.arange(320), len(STRIPS))
    frames = []
    for v in z:
        f = np.hstack([cv2.GaussianBlur(tex, (0, 0), max(0.05, abs(v - h)))[:, c]
                       for h, c in zip(STRIPS, cols, strict=True)])
        frames.append(np.clip(f + rng.normal(0, 0.5, f.shape), 0, 255).astype(np.float32))
    return zstack.reconstruct(frames, None, OBJ, OBJ.nominal_um_per_px(320), "frames",
                              settings=zstack.ZSettings(workers=2), z_sign=1)


# ------------------------------------------------------------------------------------------- turnarounds from tiles
def _tiles(z, relief, seed=1):
    """Focus curves of 36 tiles at heights within +/- relief / 2 (in depths of field) for the focus positions z."""
    rng = np.random.default_rng(seed)
    h = rng.uniform(-relief / 2, relief / 2, 36)
    t = rng.uniform(0.5, 2, 36) * (1 + 30 / (1 + (np.asarray(z)[:, None] - h) ** 2) ** 2)
    return t * np.exp(0.01 * rng.normal(size=t.shape))


@pytest.mark.parametrize("levels", [(-4.0, 4.0, -4.0, 4.0), (-4.0, 4.5, -4.5, 4.0), (0.0, 4.0, -4.0, 0.0),
                                    (-4.0, 4.0, -4.0, 4.0, -4.0)], ids=str)
@pytest.mark.parametrize("relief", [0.1, 1.5])
def test_every_turnaround_is_found_and_none_at_focus(levels, relief):
    """Each pass goes through focus, so tiles peak three or four times and the midpoint of the first and last peak is
    a focus crossing (frame 60 of the first case), not a turnaround; on the nearly flat specimen a pass is also as
    symmetric about its focus as a turnaround is."""
    z, turns = _through(levels, 0.2)
    found = sff.find_reversals(_tiles(z, relief))
    assert len(found) == len(turns) and np.abs(np.subtract(found, turns)).max() <= 1, (found, turns)


@pytest.mark.parametrize("steps", [(0.16, 0.2, 0.16), (0.2, 0.16, 0.2)], ids=str)
def test_focus_of_the_middle_pass_is_not_a_turnaround_when_the_passes_differ_in_speed(steps):
    """On a nearly flat specimen the focus of the middle pass mirrors better than the turnarounds, whose two sides ran
    at different speeds."""
    z, turns = _through((-4.0, 4.0, -4.0, 4.0), steps)
    found = sff.find_reversals(_tiles(z, 0.1))
    assert len(found) == 2 and np.abs(np.subtract(found, turns)).max() <= 1, (found, turns)


@pytest.mark.parametrize("back", [-4.0, -3.0])
def test_sweep_that_turned_back_once_on_a_flat_specimen_is_cut_once(back):
    z, turns = _through((-4.0, 4.0, back), 0.2)
    found = sff.find_reversals(_tiles(z, 0.1))
    assert len(found) == 1 and abs(found[0] - turns[0]) <= 1, (found, turns)
