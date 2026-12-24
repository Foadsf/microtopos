"""The libusb ToupTek camera (usbcam.py, camera.UsbCameraSource) against a fake bridge that models the protocol as
measured on a UCMOS03100KPA (04b4:1506) on 2026-12-18: register writes by vendor request 0x0B, an MT9T001-compatible
register map, Bayer frames ended by a short or zero-length packet, a dark last column. The fake is a model of that
measurement, not the camera: these tests prove the driver logic, the hardware run is recorded in usbcam.py."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from microtopos import camera, usbcam
from microtopos.camera import CameraInfo, UsbCameraSource, camera_modes, make_camera_source

MODEL = usbcam.UCMOS03100KPA
DEFAULTS = {0x01: 0x14, 0x02: 0x20, 0x03: 1535, 0x04: 2047, 0x05: 0x8E, 0x06: 0x19, 0x08: 0, 0x09: 0x0619,
            0x0A: 0, 0x22: 0, 0x23: 0, 0x35: 0x08}
BLACK = 11.0
REF_ROWS = 1000  # the fake's scene values are DN above black at 1000 rows and gain 1


def gain_of(reg: int) -> float:
    return (1 + ((reg >> 6) & 1)) * (reg & 0x3F) / 8


class FakeBridge(usbcam.Transport):
    """Cypress-FX2 ToupTek bridge with an MT9T001-compatible sensor, as measured (see the module docstring).

    The scene is a BGR float image (DN above black at REF_ROWS rows, gain 1) sampled on the Bayer grid the model
    declares: R at (0, 0), G at (0, 1) and (1, 0), B at (1, 1). The last column of every line is 0."""

    def __init__(self, scene_fn=None, ack=usbcam.ACK):
        self.regs = dict(DEFAULTS)
        self.log: list[tuple] = []
        self.streaming = False
        self.on_data = None
        self.size = 0
        self.ack = ack
        self.scene_fn = scene_fn or (lambda h, w: np.full((h, w, 3), 50.0, np.float32))
        self.drop_next = 0  # bytes to lose from the next frame (a host that fell behind)
        self.stall = False
        self.closed = False
        self.frames_sent = 0

    # USB
    def control_in(self, request, value, index, length):
        self.log.append(("in", request, value, index))
        if request == usbcam.REQ_KEY:
            return self.ack
        if request == usbcam.REQ_SENSOR_WRITE:
            if index == usbcam.R_RESET and value == 1:
                self.regs = dict(DEFAULTS)
            else:
                self.regs[index] = value
            return self.ack
        raise AssertionError(f"unknown request 0x{request:02X}")  # the bridge hangs on those: never send them

    def control_out(self, request, value, index):
        self.log.append(("out", request, value, index))
        assert request == usbcam.REQ_BRIDGE and index == usbcam.BRIDGE_INDEX
        if value == usbcam.BRIDGE_START:
            self.streaming = True
        elif value == usbcam.BRIDGE_STOP:
            self.streaming = False

    def start_bulk(self, endpoint, transfer_size, n_transfers, on_data):
        assert endpoint == usbcam.BULK_EP and n_transfers >= 4
        self.size, self.on_data = transfer_size, on_data

    def stop_bulk(self):
        self.on_data = None

    def close(self):
        self.closed = True

    def handle_events(self, timeout_s):
        time.sleep(0.002)
        if not self.streaming or self.on_data is None or self.stall:
            return
        data = self.frame_bytes()
        if self.drop_next:
            data, self.drop_next = data[: len(data) - self.drop_next], 0
        for i in range(0, len(data), self.size):
            self.on_data(data[i:i + self.size])
        if len(data) % self.size == 0:
            self.on_data(b"")  # zero-length packet ends a frame whose size is a multiple of the transfer
        self.frames_sent += 1

    # sensor
    def shape(self) -> tuple[int, int]:
        skip = (self.regs[0x22] & 7) + 1
        return (self.regs[0x03] + 1) // skip, (self.regs[0x04] + 1) // skip

    def frame_bytes(self) -> bytes:
        h, w = self.shape()
        rows = (self.regs[0x08] << 16) | self.regs[0x09]
        scene = self.scene_fn(h, w) * gain_of(self.regs[0x35]) * rows / REF_ROWS
        raw = np.empty((h, w), np.float32)
        raw[0::2, 0::2] = scene[0::2, 0::2, 2]  # R
        raw[0::2, 1::2] = scene[0::2, 1::2, 1]  # G
        raw[1::2, 0::2] = scene[1::2, 0::2, 1]  # G
        raw[1::2, 1::2] = scene[1::2, 1::2, 0]  # B
        raw = np.clip(np.rint(raw + BLACK), 0, 255).astype(np.uint8)
        raw[:, -1] = 0
        return raw.tobytes()


def writes(fake: FakeBridge) -> list[tuple[int, int]]:
    return [(i, v) for kind, r, v, i in fake.log if kind == "in" and r == usbcam.REQ_SENSOR_WRITE]


# ------------------------------------------------------------------------------------------------ protocol units
@pytest.mark.parametrize("gain, reg, actual", [(1.0, 8, 1.0), (2.5, 20, 2.5), (7.875, 63, 7.875), (8.0, 0x60, 8.0),
                                               (15.75, 0x7F, 15.75), (0.5, 8, 1.0), (40.0, 0x7F, 15.75)])
def test_gain_register_follows_the_measured_formula(gain, reg, actual):
    got_reg, got = usbcam.gain_register(gain)
    assert (got_reg, got) == (reg, actual)
    assert gain_of(got_reg) == pytest.approx(got)


def test_exposure_rows_use_the_measured_row_time():
    full, binned = MODEL.modes
    assert usbcam.exposure_rows(0.1, full) == round(0.1 / 106.68e-6) == 937
    assert usbcam.exposure_rows(0.1, binned) == round(0.1 / 64.02e-6) == 1562
    assert usbcam.exposure_rows(0.0, full) == 1


def test_assembler_keeps_only_whole_frames():
    a = usbcam.FrameAssembler(expected=1000, transfer_size=256)
    for chunk in (b"x" * 256, b"x" * 256, b"x" * 256, b"x" * 232):  # exactly 1000 bytes, short last packet
        a.feed(chunk)
    for chunk in (b"y" * 256, b"y" * 256, b"y" * 100):  # 612 bytes: lost data
        a.feed(chunk)
    for chunk in (b"z" * 256, b"z" * 256, b"z" * 256, b"z" * 232):
        a.feed(chunk)
    assert [f[:1] for f in a.frames] == [b"x", b"z"]
    assert (a.complete, a.broken) == (2, 1)


def test_assembler_resynchronises_when_no_frame_end_arrives():
    a = usbcam.FrameAssembler(expected=512, transfer_size=256)
    for _ in range(4):
        a.feed(b"q" * 256)  # 1024 bytes and no end marker: more than a frame plus a transfer
    assert a.broken == 1
    a.feed(b"r" * 256)
    a.feed(b"r" * 256)
    a.feed(b"")
    assert list(a.frames) == [b"r" * 512]


# ------------------------------------------------------------------------------------------------ camera protocol
def test_configure_resets_the_sensor_first_and_programs_the_mode():
    fake = FakeBridge()
    cam = usbcam.ToupTekCamera(fake, MODEL)
    cam.handshake()
    fake.regs[0x08] = 8  # what gspca_touptek's MU800 table leaves behind: a shutter of 8 x 65536 rows
    cam.configure(MODEL.modes[1], 0.05, 2.0)
    w = writes(fake)
    assert w[:2] == [(usbcam.R_RESET, 1), (usbcam.R_RESET, 0)]
    assert fake.regs[0x08] == 0 and fake.regs[0x09] == round(0.05 / 64.02e-6)
    assert fake.regs[0x0A] == usbcam.PIXCLK_HALF
    assert fake.regs[0x22] == fake.regs[0x23] == 0x09
    assert fake.regs[0x35] == 16 and cam.gain == 2.0
    assert [(k, r, v) for k, r, v, i in fake.log if k == "out"] == [("out", 1, 1), ("out", 1, 0), ("out", 1, 1)]


def test_an_unacknowledged_register_write_raises():
    cam = usbcam.ToupTekCamera(FakeBridge(ack=b"\x00"), MODEL)
    with pytest.raises(usbcam.UsbCameraError, match="key request"):
        cam.handshake()
    cam = usbcam.ToupTekCamera(FakeBridge(), MODEL)
    cam.t.ack = b"\x01"
    with pytest.raises(usbcam.UsbCameraError, match="not acknowledged"):
        cam.write(0x09, 100)


def test_frames_are_demosaiced_cropped_and_coloured_by_the_declared_bayer_grid():
    def red(h, w):
        s = np.zeros((h, w, 3), np.float32)
        s[..., 2] = 120.0
        return s

    fake = FakeBridge(red)
    cam = usbcam.ToupTekCamera(fake, MODEL)
    cam.handshake()
    cam.configure(MODEL.modes[0], REF_ROWS * MODEL.modes[0].row_time_s, 1.0)
    cam.start()
    raw = cam.next_frame(0.1)
    assert raw.shape == (1536, 2048)
    bgr = usbcam.to_bgr(raw, MODEL)
    assert bgr.shape == (1536, 2046, 3)  # the dark last column and its Bayer partner are gone
    inner = bgr[8:-8, 8:-8].reshape(-1, 3).mean(0)
    assert inner[2] == pytest.approx(BLACK + 120, abs=1.0)
    assert inner[0] == pytest.approx(BLACK, abs=1.0) and inner[1] == pytest.approx(BLACK, abs=1.0)
    assert bgr[:, -1].mean() > BLACK - 1  # no dark column at the right edge


def test_a_frame_that_lost_bytes_is_dropped_not_shown():
    fake = FakeBridge()
    cam = usbcam.ToupTekCamera(fake, MODEL)
    cam.handshake()
    cam.configure(MODEL.modes[1], 0.05, 1.0)
    cam.start()
    fake.drop_next = 4096
    assert cam.next_frame(0.1) is None
    assert cam.assembler.broken == 1
    assert cam.next_frame(0.1).shape == (768, 1024)


# ------------------------------------------------------------------------------------------------ frame source
@pytest.fixture
def usb_info(monkeypatch):
    dev = usbcam.UsbDevice(MODEL, 1, 8)
    monkeypatch.setattr(usbcam, "list_devices", lambda: [dev])
    return CameraInfo(-1, MODEL.name, dev.path, usb=dev)


def wait_for(cond, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.01)
    return False


def make_source(info, fake, size=(1022, 768), **kw):
    src = UsbCameraSource(info, *size, transport_factory=lambda dev: fake, **kw)
    return src


def test_camera_list_and_modes_include_the_usb_camera(usb_info, monkeypatch):
    monkeypatch.setattr(camera.glob, "glob", lambda pattern: ["/dev/video9"])
    monkeypatch.setattr(camera, "_v4l2_usb_id", lambda idx: (0x04B4, 0x1506))  # gspca_touptek bound by hand
    cams = camera.list_cameras()
    assert [c.path for c in cams] == [usb_info.path], "the unusable V4L2 node of the same camera is not listed"
    assert camera_modes(cams[0]) == ["2046x1536", "1022x768"]
    src = make_camera_source(cams[0], 1022, 768, gain=3.0)
    assert isinstance(src, UsbCameraSource) and src.mode is MODEL.modes[1] and src._gain_want == 3.0


def test_source_streams_with_measured_black_and_requested_exposure_and_gain(usb_info):
    fake = FakeBridge()
    src = make_source(usb_info, fake, gain=2.0)
    src.set_manual_exposure(500)  # 50 ms
    src.start()
    try:
        assert wait_for(lambda: src.latest() is not None and src.applied.get("exposure_rows"))
        frame = src.latest()[0]
        assert frame.shape == (768, 1022, 3)
        rows = round(0.05 / 64.02e-6)
        assert src.applied["exposure_rows"] == rows
        assert src.applied["exposure_ms"] == pytest.approx(rows * 64.02e-3, abs=1e-3)
        assert src.applied["gain"] == 2.0 and fake.regs[0x35] == 16
        assert src.black_dn == pytest.approx(BLACK, abs=0.5)
        expect = BLACK + 50.0 * 2.0 * rows / REF_ROWS
        assert float(frame[16:-16, 16:-16].mean()) == pytest.approx(expect, abs=1.5)
        src.set_gain(4.0)
        assert wait_for(lambda: fake.regs[0x35] == 32)
        assert src.exposure_range() == (1, 20000)
    finally:
        assert src.stop()
    assert fake.closed and not fake.streaming


def test_software_automatic_exposure_reaches_the_target(usb_info):
    def scene(h, w):
        s = np.full((h, w, 3), 20.0, np.float32)
        s[: h // 2] = 60.0  # the brighter half sets the 99.5th percentile
        return s

    fake = FakeBridge(scene)
    src = make_source(usb_info, fake)
    src.set_manual_exposure(None)
    src.start()
    try:
        def settled():
            item = src.latest()
            return item is not None and abs(np.percentile(item[0], 99.5) - src.AE_TARGET_DN) < 12
        assert wait_for(settled, 8.0), src.applied
        assert src.applied["auto_exposure"] == "software"
        rows = fake.regs[0x09]
        assert BLACK + 60.0 * rows / REF_ROWS == pytest.approx(src.AE_TARGET_DN, rel=src.AE_DEADBAND + 0.02)
    finally:
        src.stop()


def test_lost_camera_reconnects_and_permission_errors_stop_with_the_hint(usb_info):
    fakes = [FakeBridge(), FakeBridge()]
    made = []

    def factory(dev):
        made.append(dev)
        return fakes[len(made) - 1]

    src = UsbCameraSource(usb_info, 1022, 768, transport_factory=factory)
    src.NO_FRAME_S = 0.3
    src.RECONNECT_WAIT_S = 0.05
    src.start()
    try:
        assert wait_for(lambda: src.latest() is not None)
        fakes[0].stall = True  # unplugged: no more data
        assert wait_for(lambda: len(made) == 2 and fakes[1].frames_sent > 3, 5.0)
        assert fakes[0].closed
    finally:
        src.stop()

    def refused(dev):
        raise usbcam.UsbCameraError(f"no permission to open {MODEL.name}: {usbcam.permission_hint()}")

    src = UsbCameraSource(usb_info, 1022, 768, transport_factory=refused)
    src.start()
    assert wait_for(lambda: src._thread is not None and not src._thread.is_alive())
    assert "permission" in src.error
    src.stop()


def test_recording_writes_demosaiced_frames(usb_info, tmp_path):
    from microtopos.recording import load_manifest

    fake = FakeBridge()
    src = make_source(usb_info, fake)
    src.set_manual_exposure(300)
    src.start()
    try:
        assert wait_for(lambda: src.latest() is not None)
        src.start_recording(tmp_path / "rec")
        t_rec = time.perf_counter()
        # longer than the 1 s frame-rate window, whose counter must not be mistaken for the frame number
        assert wait_for(lambda: src.rec_frames >= 3 and time.perf_counter() - t_rec > 2.2, 5.0)
        n = src.stop_recording()
    finally:
        src.stop()
    m = load_manifest(tmp_path / "rec")
    assert n >= 3 and m.mode == "decoded-png" and m.meta.get("complete") is True and not m.warnings
    # one number per delivered frame, counting up across the whole recording (sweep timing relies on it)
    assert np.all(np.diff(m.seqs) == 1), m.seqs
    from microtopos.recording import decode
    assert decode(m.files[0]).shape == (768, 1022, 3)


def test_stop_does_not_wait_behind_a_device_call(usb_info):
    """The capture thread owns the device; stop() from another thread returns promptly."""
    fake = FakeBridge()
    src = make_source(usb_info, fake)
    src.start()
    assert wait_for(lambda: src.latest() is not None)
    t0 = time.time()
    done = threading.Event()
    threading.Thread(target=lambda: (src.stop(), done.set()), daemon=True).start()
    assert done.wait(3.0) and time.time() - t0 < 3.0


def test_gui_lists_the_usb_camera_and_its_gain_box_drives_the_sensor(usb_info, monkeypatch):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg
    from PySide6.QtCore import QStandardPaths
    from PySide6.QtWidgets import QApplication

    from microtopos.gui import main_window

    QStandardPaths.setTestModeEnabled(True)
    app = QApplication.instance() or QApplication([])
    pg.setConfigOptions(imageAxisOrder="row-major")
    fake = FakeBridge()
    monkeypatch.setattr(main_window, "list_cameras", lambda: [usb_info])
    monkeypatch.setattr(usbcam, "Libusb1Transport", lambda dev: fake)
    w = main_window.MainWindow()
    try:
        w.show()
        app.processEvents()
        assert isinstance(w.source, UsbCameraSource), "a USB microscope camera is preferred over the simulator"
        assert [w.cmb_res.itemText(i) for i in range(w.cmb_res.count())] == ["2046x1536", "1022x768"]
        assert not w.gain_row.isHidden() and (w.sp_gain.minimum(), w.sp_gain.maximum()) == (1.0, 15.75)
        assert (w.sl_exp.minimum(), w.sl_exp.maximum()) == (1, 20000)
        w.sp_gain.setValue(6.0)
        assert wait_for(lambda: (app.processEvents(), fake.regs[0x35] == 48)[1])
        from microtopos.gui.control import ControlServer

        ctl = ControlServer(w)  # the control socket's commands, without opening the socket
        assert ctl.handle(b'{"cmd": "gain", "value": 5}') == {"ok": True, "result": {"gain": 5.0}}
        assert wait_for(lambda: (app.processEvents(), fake.regs[0x35] == 40)[1])
        assert not ctl.handle(b'{"cmd": "size", "size": "640x480"}')["ok"]
        assert ctl.handle(b'{"cmd": "size", "size": "1022x768"}')["ok"]
        assert isinstance(w.source, UsbCameraSource) and w.source.mode is MODEL.modes[1]
        assert wait_for(lambda: (app.processEvents(), fake.regs[0x22] == 0x09 and w.source.latest() is not None
                                 and w.source.latest()[0].shape == (768, 1022, 3))[1])
        w.cmb_source.setCurrentIndex(0)  # the simulator has no gain
        app.processEvents()
        assert w.gain_row.isHidden()
    finally:
        w.close()
        app.processEvents()


def test_gui_restores_a_saved_exposure_beyond_the_default_slider_range(usb_info, monkeypatch):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg
    from PySide6.QtCore import QStandardPaths
    from PySide6.QtWidgets import QApplication

    from microtopos.gui import main_window

    QStandardPaths.setTestModeEnabled(True)
    app = QApplication.instance() or QApplication([])
    pg.setConfigOptions(imageAxisOrder="row-major")
    fake = FakeBridge()
    monkeypatch.setattr(main_window, "list_cameras", lambda: [usb_info])
    monkeypatch.setattr(usbcam, "Libusb1Transport", lambda dev: fake)
    w = main_window.MainWindow()
    try:
        w.settings.setValue("exposure", 6409)  # 640.9 ms, set on this camera in an earlier session
        w._on_source(w.cmb_source.currentIndex())
        app.processEvents()
        assert w.sl_exp.value() == 6409
        assert wait_for(lambda: fake.regs[0x09] == round(0.6409 / 106.68e-6))
    finally:
        w.close()
        app.processEvents()


def test_record_cli_records_the_usb_camera(usb_info, monkeypatch, tmp_path, capsys):
    from microtopos import record
    from microtopos.recording import load_manifest

    fake = FakeBridge()
    monkeypatch.setattr(record, "list_cameras", lambda: [usb_info])
    monkeypatch.setattr(usbcam, "Libusb1Transport", lambda dev: fake)
    record.main([str(tmp_path / "rec"), "--seconds", "2", "--exposure", "200", "--gain", "2", "--camera", "toup"])
    m = load_manifest(tmp_path / "rec")
    assert len(m.files) >= 2 and m.mode == "decoded-png"
    assert fake.regs[0x35] == 16 and fake.regs[0x09] == round(0.02 / 106.68e-6)
    assert "saved" in capsys.readouterr().out


def test_a_frozen_executable_finds_the_libusb_its_hook_put_at_the_bundle_root(tmp_path, monkeypatch):
    import platform
    import sys

    import libusb_package

    lib = tmp_path / usbcam.LIBUSB_NAMES.get(platform.system(), "libusb-1.0.so")
    lib.write_bytes(b"")
    monkeypatch.setattr(libusb_package, "get_library_path", lambda: None)  # what it returns inside the bundle
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert usbcam._bundled_libusb() == lib
    monkeypatch.setattr(sys, "frozen", False)
    assert usbcam._bundled_libusb() is None
