"""The channel focus and depth are measured on (calibration.focus_channel / LiveEngine.focus_channel)."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from microtopos import calibration, kinematics, live, zstack
from microtopos.calibration import CalibrationStore, focus_signal, radiometric_key
from microtopos.camera import ReplaySource
from microtopos.objectives import resolve
from microtopos.recording import RecordingWriter
from microtopos.selftest import BUILTIN
from microtopos.simulator import SpecimenSimulator

# blue, green, red focus offsets of the ToupTek at 10x/0.25 relative to green, as measured (calibration.py)
AXIAL_CA_10X = (-8.9, 0.0, -3.3)


def _colour_stop_heights(channel: str, seed: int = 22):
    """Height error (reconstructed minus true, µm) of a stepped sweep over a specimen whose texture is red on the
    left half and blue on the right half, through an objective whose colours focus AXIAL_CA_10X apart (simulator
    set_colour_specimen: raw Bayer frames demosaiced as the ToupTek driver does). Every stop is the mean of 3
    frames measured on `channel`."""
    obj = resolve("10x / 0.25", objset=BUILTIN)
    sim = SpecimenSimulator(seed, obj)
    sim.set_colour_specimen(AXIAL_CA_10X)
    _, gt = sim.truth_patch()
    step = obj.dof_um / 3
    z0 = float(gt.min()) - 3 * obj.dof_um
    n = int(np.ceil((float(gt.max()) + 3 * obj.dof_um - z0) / step)) + 1
    stops = []
    for k in range(n):
        sim.focus_z_um = z0 + k * step
        stops.append(np.mean([focus_signal(sim.render()[0], channel) for _ in range(3)], axis=0))
    res = zstack.reconstruct_marked_stops(stops, step, obj, obj.nominal_um_per_px(stops[0].shape[1]), z_sign=1)
    h = res["height"]
    g = cv2.resize(gt, (h.shape[1], h.shape[0]), interpolation=cv2.INTER_AREA)
    return h - g


def test_colour_focus_shift_follows_the_texture_colour_on_luma_but_not_on_green():
    """Where the colours of the objective focus at different heights (as measured on the ToupTek at 10x: blue
    8.9 µm, red 3.3 µm from green), a height measured on luma depends on the colour of the texture: the red half
    and the blue half of the specimen come out at different heights relative to the truth. On green they do not.
    Luma is run as the control that shows the shift is there to be seen."""
    for channel, check in (("luma", lambda d: d > 0.6), ("green", lambda d: d < 0.25)):
        e = _colour_stop_heights(channel)
        w = e.shape[1]
        inner = slice(16, -16)
        left = np.nanmedian(e[inner, 16:w // 2 - 20])
        right = np.nanmedian(e[inner, w // 2 + 20:-16])
        assert np.isfinite(e[inner, 16:-16]).mean() > 0.9
        assert check(abs(left - right)), (channel, left, right)


def _engine_stop(channel: str, darks: dict[str, float]) -> np.ndarray:
    """One marked stop of a noise-free frame B, G, R = 0, 100, 250 through a LiveEngine measuring `channel`, with
    uniform dark frames stored under the given radiometric keys."""
    obj = resolve("10x / 0.25", objset=BUILTIN)
    store = CalibrationStore(None)
    eng = live.LiveEngine(store, obj)
    eng.sync_callbacks = True
    eng.focus_channel = channel
    h, w = 120, 160
    for key, v in darks.items():
        store.get(obj).darks[key] = np.full((h, w), v, np.float32)
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 1], img[..., 2] = 100, 250
    caps = []
    eng.on_sweep = caps.append
    eng.stop_frames = 2
    eng.sm.override = kinematics.Override.Z
    for i in range(16):
        if i == 1:
            assert eng.mark_stop()
        eng.process_frame(img, i * 0.25, i + 1)
    eng.sm.override = kinematics.Override.AUTO
    eng.process_frame(img, 4.0, 17)
    (cap,) = [c for c in caps if c.manual]
    assert cap.focus_channel == channel
    return cap.stops[0]["frame"]


def test_the_engine_measures_its_focus_channel_and_applies_only_that_channels_dark():
    """Luma of B, G, R = 0, 100, 250 is 0.587 * 100 + 0.299 * 250 = 133.4 DN; green is 100 DN. A dark recorded on
    luma (key WxH@exposure) is subtracted from luma frames only, a dark recorded on green (key .../green) from
    green frames only: neither is applied to the other channel's frames."""
    key = radiometric_key((120, 160), None)
    darks = {key: 10.0, radiometric_key((120, 160), None, "green"): 30.0}
    assert key + "/green" in darks
    assert _engine_stop("luma", {})[60, 80] == pytest.approx(133.4, abs=0.6)
    assert _engine_stop("green", {})[60, 80] == pytest.approx(100.0, abs=1e-3)
    assert _engine_stop("luma", darks)[60, 80] == pytest.approx(133.4 - 10.0, abs=0.6)
    assert _engine_stop("green", darks)[60, 80] == pytest.approx(100.0 - 30.0, abs=1e-3)


@pytest.mark.parametrize(("fourcc", "channel"), [("Bayer 8-bit", "green"), ("MJPG", "luma")])
def test_a_replayed_recording_is_measured_on_its_cameras_channel(tmp_path, fourcc, channel):
    """The live engine takes the channel from its source: a recording of a raw Bayer camera that MicroTopos
    demosaiced (the ToupTek driver's read-back says fourcc "Bayer 8-bit") is measured on green, a webcam's
    (MJPG) on luma, also when the engine measured the other channel before."""
    img = np.zeros((60, 80, 3), np.uint8)
    img[..., 1], img[..., 2] = 100, 250
    w = RecordingWriter(tmp_path / "r", "cam", readback={"fourcc": fourcc})
    for i in range(4):
        w.add(img, i + 1, 0.05 * i)
    w.close()
    eng = live.LiveEngine(CalibrationStore(None), resolve("10x / 0.25", objset=BUILTIN))
    eng.focus_channel = "luma" if channel == "green" else "green"
    eng.start()
    src = ReplaySource(str(tmp_path / "r"), exhaustive=True)
    eng.set_source(src)
    src.start()
    t0 = time.time()
    while not src.done and time.time() - t0 < 20:
        time.sleep(0.05)
    time.sleep(0.3)
    eng.stop()
    src.stop()
    assert src.done and eng.error is None and eng.snapshot().seq == 4
    assert eng.focus_channel == channel
    assert calibration.native_focus_channel(src.readback) == channel


def test_linearized_green_follows_the_green_curve_of_the_camera_response():
    """focus_signal on green with linearize: gamma 2.2 without a measured response; a luma response applied to the
    green values; a BGR response through its own green curve (here a square law, while blue and red are linear,
    so a mix-up of the curves or of the channel changes the value), each scaled so DN 255 gives 255."""
    from microtopos.response import ResponseCurve

    img = np.zeros((4, 4, 3), np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 90, 200, 30  # green away from the curves' 128 DN reference
    assert focus_signal(img, "green") == pytest.approx(200.0)
    assert focus_signal(img, "green", True) == pytest.approx(255 * (200 / 255) ** 2.2, rel=1e-4)
    dn = np.arange(256, dtype=np.float32)
    sq, lin = (dn / 128) ** 2, dn / 128
    luma = ResponseCurve(sq[None, :], "luma", (0.01,), ((0, 255),), 128, "test", 0.0)
    assert focus_signal(img, "green", True, luma) == pytest.approx(255 * (200 / 255) ** 2, rel=1e-3)
    bgr = ResponseCurve(np.stack([lin, sq, lin]), "bgr", (0.01,), ((0, 255),) * 3, 128, "test", 0.0)
    assert focus_signal(img, "green", True, bgr) == pytest.approx(255 * (200 / 255) ** 2, rel=1e-3)
    with pytest.raises(ValueError, match="unknown focus channel"):
        focus_signal(img, "red")
