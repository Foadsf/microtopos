"""Linux Y16 capture against a simulated VideoCapture and advertised V4L2 formats."""

import os
import subprocess
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from microtopos import camera
from microtopos.calibration import CalibrationStore
from microtopos.gui import main_window
from microtopos.kinematics import Override
from microtopos.live import LiveEngine
from microtopos.objectives import default_set
from microtopos.recording import decode, load_manifest

FORMATS = """[0]: 'MJPG' (Motion-JPEG)
 Size: Discrete 80x60
 [1]: 'Y16 ' (16-bit Greyscale)
 Size: Discrete 96x64
"""


class SimulatedCapture:
    def __init__(self, plane):
        self.props = {}
        self.plane = plane

    def set(self, key, value):
        if key == cv2.CAP_PROP_EXPOSURE:
            return False
        self.props[key] = value
        return True

    def get(self, key):
        return self.props.get(key, 0.)

    def getBackendName(self):
        return "Simulated V4L2"

    def isOpened(self):
        return True

    def read(self):
        time.sleep(.015)
        if self.get(cv2.CAP_PROP_FOURCC) == cv2.VideoWriter_fourcc(*"Y16 "):
            return True, self.plane.astype("<u2", copy=True).view(np.uint8).reshape(1, -1)
        return True, np.zeros((60, 80, 3), np.uint8)

    def release(self):
        pass


def _wait(app, ready):
    deadline = time.monotonic() + 10
    while not ready() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.015)
    assert ready()


def test_select_y16_record_native_samples_and_recover_sub_dn_measurements(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    plane = np.random.default_rng(4).integers(10000, 60000, (64, 96), dtype=np.uint16)
    plane[0, :4] = (0, 32768, 32769, 65535)
    monkeypatch.setattr(camera.cv2, "VideoCapture", lambda *args: SimulatedCapture(plane))
    monkeypatch.setattr(camera.shutil, "which", lambda _: "v4l2-ctl")
    monkeypatch.setattr(camera.subprocess, "run", lambda cmd, **kwargs: subprocess.CompletedProcess(
        cmd, 0, stdout=FORMATS if "--list-formats-ext" in cmd else ""))
    info = camera.CameraInfo(1, "Y16 instrument", "/dev/video1")
    monkeypatch.setattr(main_window, "list_cameras", lambda: [info])
    window = main_window.MainWindow(simulator_only=True, data_dir=tmp_path / "data")
    window.settings.setValue("rec_dir", str(tmp_path / "recordings"))
    try:
        window.cmb_source.setCurrentIndex(1)
        assert window.cmb_res.currentText() == "80x60"
        window.cmb_format.setCurrentIndex(window.cmb_format.findData("Y16"))
        assert window.cmb_res.currentText() == "96x64"
        _wait(app, lambda: window.source.latest() is not None)
        image, _, seq, _ = window.source.latest()
        np.testing.assert_array_equal(image, plane, strict=True)
        assert window.source.jpeg_for(seq) is None
        assert window.source.applied.get("exposure_control", "").startswith("driver rejected")
        window.btn_rec.click()
        _wait(app, lambda: window.source.rec_frames >= 3)
        window.btn_rec.click()
        manifest = load_manifest(window.rec_folder)
        assert manifest.meta["readback"]["fourcc"] == "Y16" and manifest.mode == "decoded-png"
        saved = decode(manifest.files[0])
        np.testing.assert_array_equal(saved, plane, strict=True)
    finally:
        window.close()
        app.processEvents()

    engine = LiveEngine(CalibrationStore(None), default_set().objectives[1])
    engine.sync_callbacks = True
    captures = []
    engine.on_sweep = captures.append
    engine.set_override(Override.Z)
    for i in range(15):
        engine.process_frame(saved, i / 25, i + 1)
    engine.flush()
    intensity = captures[0].frames[-1]
    np.testing.assert_allclose(intensity, plane.astype(float) / 257, atol=2e-5, rtol=0)
    assert intensity[0, 2] - intensity[0, 1] == pytest.approx(1 / 257, abs=1e-5)


def test_rejects_eight_bit_frame_from_negotiated_y16_driver(monkeypatch):
    plane = np.ones((60, 80), np.uint8)
    device = SimulatedCapture(plane)
    device.read = lambda: (True, plane)
    monkeypatch.setattr(camera.cv2, "VideoCapture", lambda *args: device)
    src = camera.CameraSource(camera.CameraInfo(0, "fake"), 80, 60, pixel_format="Y16")
    src.start()
    try:
        deadline = time.monotonic() + 5
        while src.error is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert "driver delivered (60, 80) uint8" in (src.error or "")
        assert src.latest() is None
    finally:
        src.stop()

