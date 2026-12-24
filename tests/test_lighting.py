"""Heights do not depend on the lighting: focus values are contrast-normalised (focus.contrast_normalise)."""

from __future__ import annotations

import cv2
import numpy as np

from microtopos import zstack
from microtopos.calibration import focus_signal
from microtopos.objectives import resolve
from microtopos.selftest import BUILTIN
from microtopos.simulator import SpecimenSimulator


def _right_side_error(change: bool, seed: int = 22) -> tuple[float, float]:
    """A stepped sweep at 10x/0.25 reconstructed from dark-subtracted stops (2 frames each). With `change`, a
    second light comes on halfway through the sweep: from then on the right 60 % of the field is lit up to 2.5x
    as brightly (a ramp), the left 40 % as before. Returns, on the right side, the rms of the height error about
    its median (µm) and the fraction of pixels more than 3 µm off."""
    obj = resolve("10x / 0.25", objset=BUILTIN)
    sim = SpecimenSimulator(seed, obj)
    _, gt = sim.truth_patch()
    step = obj.dof_um / 3
    z0 = float(gt.min()) - 3 * obj.dof_um
    n = int(np.ceil((float(gt.max()) + 3 * obj.dof_um - z0) / step)) + 1
    w, h = sim.out_w, sim.out_h
    ramp = np.clip((np.arange(w, dtype=np.float32) - 0.4 * w) / (0.4 * w), 0, 1)
    light = np.repeat((1.0 + 1.5 * ramp)[None, :], h, axis=0)
    stops = []
    for k in range(n):
        sim.focus_z_um = z0 + k * step
        f = np.mean([focus_signal(sim.render()[0]) for _ in range(2)], axis=0) - sim.dark_level
        stops.append((f * light if change and k >= n // 2 else f).astype(np.float32))
    res = zstack.reconstruct_marked_stops(stops, step, obj, obj.nominal_um_per_px(w), z_sign=1)
    hm = res["height"]
    g = cv2.resize(gt, (hm.shape[1], hm.shape[0]), interpolation=cv2.INTER_AREA)
    e = (hm - g)[16:-16, int(0.6 * hm.shape[1]):-16]
    e = e[np.isfinite(e)]
    assert e.size > 0.9 * (hm.shape[0] - 32) * (0.4 * hm.shape[1] - 16)
    d = e - np.median(e)
    return float(np.sqrt(np.mean(d * d))), float(np.mean(np.abs(d) > 3.0))


def test_a_light_switched_on_during_a_sweep_does_not_change_the_heights(monkeypatch):
    """A second light switched on halfway through a sweep, brightening one side of the field up to 2.5x, leaves
    the height error there as it is under steady light (rms within 10 %, pixels more than 3 µm off within half a
    percentage point). Control: with the raw focus energy (no normalisation) the same sweep scatters the heights
    (rms more than 1.8x, ~16 % of the pixels more than 3 µm off on this specimen)."""
    rms_steady, bad_steady = _right_side_error(change=False)
    rms, bad = _right_side_error(change=True)
    assert rms <= 1.10 * rms_steady and bad <= bad_steady + 0.005, (rms, rms_steady, bad, bad_steady)
    monkeypatch.setattr(zstack, "contrast_normalise", lambda fm, img, window: fm)
    rms_raw, bad_raw = _right_side_error(change=True)
    assert rms_raw > 1.8 * rms_steady and bad_raw > 0.08, (rms_raw, rms_steady, bad_raw)
