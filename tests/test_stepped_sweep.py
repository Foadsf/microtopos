"""Stepped hand sweep (zstack.reconstruct_stepped, sff.find_plateaus): heights in µm from a known knob step,
whatever the speed of each turn. Checked against the simulator's true heights."""

from __future__ import annotations

import functools

import cv2
import numpy as np
import pytest

from microtopos import sff, zstack
from microtopos.calibration import bgr_to_luma
from microtopos.objectives import resolve
from microtopos.selftest import BUILTIN
from microtopos.simulator import SpecimenSimulator


@functools.cache
def _sweep(seed: int, objective: str, down: bool = False):
    """A stepped sweep as the camera sees it: tremor and noise on every frame, also while the knob is left alone."""
    obj = resolve(objective, objset=BUILTIN)
    sim = SpecimenSimulator(seed, obj)
    zs, pid, step = sim.stepped_trajectory(down=down)
    frames = []
    for z in zs:
        sim.focus_z_um = float(z)
        frames.append(bgr_to_luma(sim.render()[0]))
    return obj, sim, zs, pid, step, frames


def _slope_r(res, sim):
    """Least-squares slope and correlation of the reconstructed against the true height (inner region)."""
    _, gt = sim.truth_patch()
    h = res["height"]
    g = cv2.resize(gt, (h.shape[1], h.shape[0]), interpolation=cv2.INTER_AREA)
    c = (slice(16, -16), slice(16, -16))
    v = np.isfinite(h[c])
    assert v.mean() > 0.85
    return float(np.polyfit(g[c][v], h[c][v], 1)[0]), float(np.corrcoef(g[c][v], h[c][v])[0, 1])


@pytest.mark.parametrize(("seed", "objective", "down"), [(11, "40x / 0.85", False), (22, "10x / 0.25", False),
                                                         (33, "40x / 0.85", True)])
def test_stepped_sweep_gives_true_heights_in_um(seed, objective, down):
    """Slope 1 +/- 5 % against the truth, also for a sweep turned downwards with the direction stated (a sign error
    would give -1); the turns take 1-3 frames at random, which the even-speed assumption cannot absorb."""
    obj, sim, _, _, step, frames = _sweep(seed, objective, down)
    res = zstack.reconstruct_stepped(frames, step, obj, obj.nominal_um_per_px(frames[0].shape[1]),
                                     z_sign=-1 if down else 1, step_source="test")
    slope, r = _slope_r(res, sim)
    assert abs(slope - 1) <= 0.05 and r >= 0.98, (slope, r)
    assert res["z_mode"] == "stepped" and res["z_step_um"] == step and res["z_orientation"] == "stated"
    assert res["warnings"][0].startswith(f"Stepped sweep: {len(res['stepped_pauses'])} pauses found")


def test_pauses_near_focus_are_found_one_by_one():
    """Every pause found in the focus region is ONE true position (a merge there would mix two z values), and none
    is split: as many pauses are found there as were made. Far out of focus merges are allowed."""
    obj, sim, zs, pid, _, frames = _sweep(11, "40x / 0.85")
    _, hz = sim.truth_patch()
    lo, hi = hz.min() - obj.dof_um, hz.max() + obj.dof_um
    pl = sff.find_plateaus(frames)
    found_near = 0
    for a, b in pl.runs:
        ids = set(pid[a:b].tolist()) - {-1}
        zr = zs[a:b]
        if (zr >= lo).any() and (zr <= hi).any():
            assert len(ids) == 1, (a, b, ids)
            found_near += 1
    made_near = len({int(k) for k, z in zip(pid, zs, strict=True) if k >= 0 and lo <= z <= hi})
    assert found_near == made_near


def test_a_continuous_sweep_is_refused_as_stepped():
    """A sweep turned without pauses has no positions to count: refused with what to do, never a made-up scale."""
    obj = resolve("40x / 0.85", objset=BUILTIN)
    sim = SpecimenSimulator(44, obj)
    frames = []
    for z in sim.sweep_trajectory():
        sim.focus_z_um = float(z)
        frames.append(bgr_to_luma(sim.render()[0]))
    with pytest.raises(ValueError, match="pauses .* a stepped sweep needs at least 7"):
        zstack.reconstruct_stepped(frames, 1.0, obj, obj.nominal_um_per_px(frames[0].shape[1]), z_sign=1)


UNSEEN = 3  # stops in the middle of the sweep that leave no trace in the images


@functools.cache
def _sweep_with_unseen_stops(seed: int = 22, objective: str = "10x / 0.25"):
    """A stepped sweep in which UNSEEN consecutive stops in the middle of the relief change nothing in the images
    (the focus moves, the picture does not: nothing there is near focus at a high magnification). The camera keeps
    showing the last pause before them, so those pauses merge into one long still run; the true z goes on."""
    obj = resolve(objective, objset=BUILTIN)
    sim = SpecimenSimulator(seed, obj)
    zs, pid, step = sim.stepped_trajectory(pause=(6, 8), turn=(1, 2))
    n_stops = int(pid.max()) + 1
    k0 = n_stops // 2
    frozen_z = zs[pid == k0 - 1][0]
    shown = np.where((pid >= k0) & (pid < k0 + UNSEEN) | ((pid == -1) & (np.arange(len(pid)) > np.argmax(pid == k0 - 1))
                                                          & (np.arange(len(pid)) < np.argmax(pid == k0 + UNSEEN))),
                     frozen_z, zs)
    frames = []
    for z in shown:
        sim.focus_z_um = float(z)
        frames.append(bgr_to_luma(sim.render()[0]))
    return obj, sim, zs, pid, step, frames, n_stops, (float(zs[pid == k0][0]), float(zs[pid == k0 + UNSEEN - 1][0]))


def test_dial_travel_puts_back_the_stops_nothing_showed():
    """Given the dial travel, every pause gets its true stop number although UNSEEN stops left no pause in the images
    (they are placed where the sweep spent the time for them), and the heights match the truth on both sides of
    them: slope 1 +/- 5 %. Without the travel the stops above the gap are UNSEEN steps short: the same check fails."""
    obj, sim, _, pid, step, frames, n_stops, (z_lo, z_hi) = _sweep_with_unseen_stops()
    um = obj.nominal_um_per_px(frames[0].shape[1])
    res = zstack.reconstruct_stepped(frames, step, obj, um, z_sign=1, travel_um=(n_stops - 1) * step,
                                     positions=np.arange(len(frames)) * 4)
    true_stop = [int(pid[a]) for a, _ in res["stepped_pauses"]]
    assert res["stepped_stops"] == true_stop
    assert any("stops were not (nothing in focus" in w for w in res["warnings"]), res["warnings"]

    def slope_off_the_gap(r):
        _, gt = sim.truth_patch()
        h = r["height"]
        g = cv2.resize(gt, (h.shape[1], h.shape[0]), interpolation=cv2.INTER_AREA)
        seen = (g < z_lo - obj.dof_um) | (g > z_hi + obj.dof_um)  # pixels whose focus the camera did show
        v = np.isfinite(h) & seen
        v[:16] = v[-16:] = False
        v[:, :16] = v[:, -16:] = False
        assert (g[v] < z_lo).sum() > 500 and (g[v] > z_hi).sum() > 500  # relief on both sides of the unseen stops
        return float(np.polyfit(g[v], h[v], 1)[0])

    assert abs(slope_off_the_gap(res) - 1) <= 0.05
    blind = zstack.reconstruct_stepped(frames, step, obj, um, z_sign=1)
    assert abs(slope_off_the_gap(blind) - 1) > 0.05


def test_a_dial_travel_that_does_not_fit_the_pauses_is_not_used():
    """A travel too short for the pauses seen (most of them would have to be split pauses) is not applied: one step
    per pause, as without it, and the result says why; a travel that is not a whole number of steps is flagged."""
    obj, _, _, _, step, frames, _, _ = _sweep_with_unseen_stops()
    um = obj.nominal_um_per_px(frames[0].shape[1])
    res = zstack.reconstruct_stepped(frames, step, obj, um, z_sign=1, travel_um=10.4 * step)
    assert res["stepped_stops"] == list(range(len(res["stepped_pauses"])))
    assert any("does not fit the" in w and "It was not used" in w for w in res["warnings"]), res["warnings"]
    assert any("not a whole number" in w for w in res["warnings"])


# ------------------------------------------------------------------------------------------------ the GUI path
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


def test_gui_reconstructs_a_stepped_capture_and_the_knob_calibration_rescales_it(window):
    """With Stepped sweeps ticked, a captured hand sweep (no z labels) is reconstructed from its pauses with
    divisions x knob µm per division: heights match the truth, labelled ESTIMATED (typed-in knob). Calibrating the
    knob against a step of known height then sets the knob to old x reference / measured, CALIBRATED, and rescales
    the result by the same factor."""
    from microtopos.live import SweepCapture

    app, w = window
    obj, sim, _, _, step, frames = _sweep(22, "10x / 0.25")
    w.cmb_obj.setCurrentText(obj.name)
    knob = round(step / 2, 3)  # the box keeps three decimals (1 nm)
    w.sp_step_div.setValue(2)
    w.sp_knob.setValue(knob)
    w._knob_edited()
    w.chk_stepped.setChecked(True)
    assert w.knob() == (pytest.approx(knob), "ESTIMATED", "typed in")
    # simulated frames: the nominal lateral scale, whatever calibration an earlier test left in the store
    cap = SweepCapture(frames, None, (0.0, 0.0), obj.name, frames[0].shape, True, 1.0, manual=True,
                       seqs=list(range(len(frames))), optics=obj)
    w._reconstruct(cap)
    assert _wait(app, lambda: w.result is not None and not w.jobs), w.recent_messages
    r = w.result
    assert r["z_mode"] == "stepped" and r["z_status"] == "ESTIMATED" and r["z_step_um"] == pytest.approx(2 * knob)
    assert "2 division(s)" in r["z_source"]
    um_pp = obj.nominal_um_per_px(frames[0].shape[1])
    assert r["um_per_px_capture"] == pytest.approx(um_pp)
    slope, _ = _slope_r(r, sim)
    assert abs(slope - 1) <= 0.05, slope

    h_before = np.nanmedian(np.abs(r["height"] - np.nanmedian(r["height"])))
    w.last_step = {"step_height": -40.0, "standard_error": 0.4, "result_id": r["result_id"]}
    ok, _ = w._calibrate_knob(50.0)  # the shim is 50 µm; the map said 40: everything is 1.25x larger
    assert ok
    assert w.knob()[0] == pytest.approx(knob * 1.25) and w.knob()[1] == "CALIBRATED"
    w._knob_edited()  # leaving the box, which shows the value rounded, must not turn it back into a typed estimate
    assert w.knob()[0] == pytest.approx(knob * 1.25) and w.knob()[1] == "CALIBRATED"
    assert _wait(app, lambda: w.result is not r and not w.jobs)
    r2 = w.result
    h_after = np.nanmedian(np.abs(r2["height"] - np.nanmedian(r2["height"])))
    assert h_after / h_before == pytest.approx(1.25, rel=1e-3)
    assert r2["z_status"] == "CALIBRATED" and r2["z_step_um"] == pytest.approx(2 * knob * 1.25)


def test_gui_dial_travel_reaches_the_reconstruction_and_is_cleared_by_the_next_capture(window):
    """The 'Dial travel' box (or microtopos-ctl stepped --travel-mm) is used by the next reconstruction of a stepped
    capture: the stops nothing showed are put back and the heights match the truth across them; Start Z capture
    clears the box, so a travel never carries into the next sweep."""
    from microtopos.live import SweepCapture

    app, w = window
    obj, sim, _, _, step, frames, n_stops, (z_lo, z_hi) = _sweep_with_unseen_stops()
    w.cmb_obj.setCurrentText(obj.name)
    w.sp_step_div.setValue(1)
    w.sp_knob.setValue(round(step, 3))
    w._knob_edited()
    w.chk_stepped.setChecked(True)
    w.sp_travel.setValue((n_stops - 1) * round(step, 3) / 1000.0)
    cap = SweepCapture(frames, None, (0.0, 0.0), obj.name, frames[0].shape, True, 1.0, manual=True,
                       seqs=list(range(0, 4 * len(frames), 4)), optics=obj)
    w._reconstruct(cap)
    assert _wait(app, lambda: w.result is not None and not w.jobs), w.recent_messages
    r = w.result
    assert r["z_travel_um"] == pytest.approx(w.sp_travel.value() * 1000.0)  # the box keeps 1 µm, finer than a dial
    assert abs(r["z_travel_um"] - (n_stops - 1) * step) < 0.5
    assert "dial travel" in r["z_source"]
    _, gt = sim.truth_patch()
    h = r["height"]
    g = cv2.resize(gt, (h.shape[1], h.shape[0]), interpolation=cv2.INTER_AREA)
    v = np.isfinite(h) & ((g < z_lo - obj.dof_um) | (g > z_hi + obj.dof_um))
    v[:16] = v[-16:] = False
    v[:, :16] = v[:, -16:] = False
    assert abs(float(np.polyfit(g[v], h[v], 1)[0]) - 1) <= 0.05
    w._toggle_manual()  # Start Z capture
    assert w.sp_travel.value() == 0
    w._toggle_manual()


def _cap(frames, obj, *, manual, completeness):
    from microtopos.live import SweepCapture

    return SweepCapture(frames, None, (0.0, 0.0), obj.name, frames[0].shape, True, completeness, manual=manual,
                        seqs=list(range(len(frames))), optics=obj)


def test_a_stepped_sweep_found_on_its_own_is_refused_with_what_to_do(window):
    """The live engine ends a focus movement it found on its own at the first pause, so with Stepped sweeps ticked
    such a capture holds one or two of the steps: refused with the way to capture it, never reconstructed."""
    app, w = window
    obj, _, _, _, step, frames = _sweep(22, "10x / 0.25")
    w.cmb_obj.setCurrentText(obj.name)
    w.sp_knob.setValue(round(step, 3))
    w._knob_edited()
    w.chk_stepped.setChecked(True)
    w._reconstruct(_cap(frames, obj, manual=False, completeness=1.0))
    app.processEvents()
    assert w.result is None and not w.jobs
    assert any("Stepped sweeps: use Start Z capture" in m for m in w.recent_messages), w.recent_messages


def test_an_incidental_refocus_does_not_replace_the_kept_sweep(window):
    """With automatic reconstruction off a sweep is kept for 'Reconstruct last sweep'; a later focus movement too small
    to be a sweep (seen on the microscope 2026-12-04: a 240-frame capture replaced by a 92-frame refocus) leaves it."""
    app, w = window
    obj, _, _, _, _, frames = _sweep(22, "10x / 0.25")
    w.chk_autorec.setChecked(False)
    w._on_sweep(_cap(frames, obj, manual=True, completeness=1.0))
    w._on_sweep(_cap(frames[:20], obj, manual=False, completeness=0.0))
    app.processEvents()
    assert w.btn_lastsweep.text() == f"Reconstruct last sweep ({len(frames)} frames)"
