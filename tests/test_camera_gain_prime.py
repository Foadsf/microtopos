"""Hidden gain on UVC cameras that offer an exposure time but no gain control (the Bresser MikrOkular).

Measured on the MikrOkular, 2026-12-03 (microtopos/camera.py, GAIN_PRIME_*): its automatic exposure sets an analog
gain, and manual exposure keeps whatever gain the last automatic run chose. After automatic exposure had metered a
bright image, manual exposure gave a black image (1.1 DN) on a scene that reads ~11 DN after metering the scene
itself, and no manual exposure time brought it back; a USB replug did. The fake camera below models exactly that
documented behaviour; it is a simulation of the device, not the device.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from microtopos.camera import GAIN_PRIME_AUTO_MODE, CameraInfo, CameraSource

AE_TARGET_DN = 56.0  # the MikrOkular's automatic exposure settles near 56 DN mean (measured 2026-12-03)
BLACK_DN = 1.0
SCENE = 0.2  # scene brightness: DN per (gain x 100 us of exposure)


class _HiddenGainCamera:
    """Fake UVC camera plus its v4l2 controls. Brightness = black + scene x gain x exposure. In automatic mode
    (3) every frame moves the gain halfway (in log) toward the gain that gives AE_TARGET_DN at the current
    exposure; in manual mode (1) the gain is frozen. There is no gain control. Frames are MJPEG bytes in a single
    row, as V4L2 delivers them with CONVERT_RGB off."""

    available = True
    last_error = None

    def __init__(self, gain: float):
        self.gain = gain
        self.mode = 1
        self.exposure = 312
        self.sharpness = 10

    # -- V4L2Controls
    def list(self):
        return {"auto_exposure": {"type": "menu", "min": 0, "max": 3, "value": self.mode},
                "exposure_time_absolute": {"type": "int", "min": 78, "max": 738, "value": self.exposure},
                "sharpness": {"type": "int", "min": 0, "max": 60, "value": self.sharpness}}

    def set(self, **values):
        for k, v in values.items():
            if k == "auto_exposure":
                self.mode = int(v)
            elif k == "exposure_time_absolute":
                self.exposure = int(v)
            elif k == "sharpness":
                self.sharpness = int(v)
        cur = self.list()
        return {k: cur.get(k, {}).get("value") for k in values}

    # -- cv2.VideoCapture
    def level(self) -> float:
        return BLACK_DN + SCENE * self.gain * self.exposure

    def read(self):
        time.sleep(0.002)
        if self.mode == GAIN_PRIME_AUTO_MODE:
            want = (AE_TARGET_DN - BLACK_DN) / (SCENE * self.exposure)
            self.gain *= (want / self.gain) ** 0.5
        img = np.full((48, 64), np.clip(self.level(), 0, 255), np.float32)
        img += np.indices(img.shape).sum(0) % 2  # a little texture so the encoder has something to keep
        ok, buf = cv2.imencode(".jpg", np.clip(img + 0.5, 0, 255).astype(np.uint8))
        return ok, buf.reshape(1, -1)

    def get(self, *a):
        return 0.0

    def getBackendName(self):
        return "fake"

    def release(self):
        pass


def _source(cam: _HiddenGainCamera, monkeypatch) -> CameraSource:
    src = CameraSource(CameraInfo(0, "fake MikrOkular", "/dev/video-fake"))
    src.controls = cam

    class _Cap:  # VideoCapture.set (properties) must not collide with the controls' set(**values)
        read = staticmethod(cam.read)
        get = staticmethod(cam.get)
        getBackendName = staticmethod(cam.getBackendName)
        release = staticmethod(cam.release)

        @staticmethod
        def set(*a):
            return True

    monkeypatch.setattr(src, "open", lambda: _Cap())
    return src


def _mean_of_latest(src) -> float:
    item = src.latest()
    assert item is not None
    return float(item[0].mean())


def _wait(cond, timeout=10.0):
    t0 = time.perf_counter()
    while not cond():
        assert time.perf_counter() - t0 < timeout, "timed out"
        time.sleep(0.005)


def test_stream_start_primes_the_hidden_gain_before_locking_manual_exposure(monkeypatch):
    """The camera comes up with the gain an earlier, brighter scene left (dark at every manual exposure). With
    a manual exposure requested, the first published frames must already be at the brightness the camera's own
    automatic exposure chooses for this scene, scaled by the requested exposure: closed form below."""
    cam = _HiddenGainCamera(gain=0.002)  # left low: 1 + 0.2 * 0.002 * 312 = 1.1 DN, as measured
    assert cam.level() == pytest.approx(1.1, abs=0.05)
    src = _source(cam, monkeypatch)
    src.set_manual_exposure(400)  # not streaming yet: recorded, applied by the capture thread with its first frame
    src.start()
    try:
        _wait(lambda: src.latest() is not None and "gain_primed" in src.applied)
        _wait(lambda: src.latest()[2] >= 3)
        assert cam.mode == 1 and cam.exposure == 400  # locked in manual at the requested exposure
        # set_manual_exposure before the stream wrote 400 at once, so automatic exposure settled the gain where 400
        # gives its target, and the lock keeps both (+0.5 DN: the mean of the fake's one-DN checkerboard texture)
        assert _mean_of_latest(src) == pytest.approx(AE_TARGET_DN + 0.5, rel=0.02)
        assert "settled" in src.applied["gain_primed"] and "NOT" not in src.applied["gain_primed"]
    finally:
        src.stop()


def test_request_gain_prime_restores_a_gain_lost_while_streaming(monkeypatch):
    """Set once's path: the gain drops (here: set directly, as an automatic run on a bright scene leaves it) while
    the stream runs in manual exposure; a requested prime brings the brightness back to the closed form."""
    cam = _HiddenGainCamera(gain=1.0)
    src = _source(cam, monkeypatch)
    src.set_manual_exposure(312)
    src.start()
    try:
        _wait(lambda: "gain_primed" in src.applied and src.latest() is not None)
        cam.gain = 0.002
        seq = src.latest()[2]
        _wait(lambda: src.latest()[2] > seq + 2)
        assert _mean_of_latest(src) < 3.0  # the black image the MikrOkular showed
        before = src.applied_seq
        assert src.request_gain_prime() is True
        _wait(lambda: src.applied_seq > before and "gain_primed" in src.applied)
        seq = src.latest()[2]
        _wait(lambda: src.latest()[2] > seq + 2)
        assert _mean_of_latest(src) == pytest.approx(AE_TARGET_DN + 0.5, rel=0.02)
        assert cam.mode == 1 and cam.exposure == 312
    finally:
        src.stop()


def test_automatic_exposure_request_does_not_prime(monkeypatch):
    cam = _HiddenGainCamera(gain=1.0)
    src = _source(cam, monkeypatch)
    src.set_manual_exposure(None)
    src.start()
    try:
        _wait(lambda: src.applied_seq >= 2)
        assert cam.mode == GAIN_PRIME_AUTO_MODE and "gain_primed" not in src.applied
        assert src.request_gain_prime() is True  # accepted while streaming, but with automatic exposure ...
        before = src.applied_seq
        _wait(lambda: src.applied_seq > before)
        assert "gain_primed" not in src.applied  # ... applying it runs no priming
    finally:
        src.stop()
    assert src.request_gain_prime() is False  # not streaming: nothing to prime now
