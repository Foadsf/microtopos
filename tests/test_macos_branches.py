"""The code MicroTopos runs only on macOS, exercised on every platform by telling the module it is on macOS.

This proves which branch is taken and what it returns, not that macOS then behaves as expected: no camera, serial
port or socket of a real Mac is involved. The suite runs on a real Mac in .github/workflows/macos-acceptance.yml."""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest

from microtopos import camera, ctl, logs, stage, usbcam, zstack

pytestmark = pytest.mark.characterization("covers macOS branches that already worked but ran only on a macOS runner")

SUN_PATH_MAX = 103  # macOS: sockaddr_un.sun_path is 104 bytes including the final NUL
MAC_TMPDIR = "/var/folders/zz/zyxvpxvq6csfxvn_n0000000000000/T"  # the per-user form of $TMPDIR on macOS


def on_macos(monkeypatch, module):
    monkeypatch.setattr(module, "sys", SimpleNamespace(platform="darwin"))


@pytest.mark.parametrize("native_works", [True, False])
def test_the_camera_opens_through_avfoundation_and_falls_back_to_any_backend(monkeypatch, native_works):
    tried = []

    class Capture:
        def __init__(self, index, api):
            tried.append((index, api))
            self.ok = native_works or api == cv2.CAP_ANY

        def isOpened(self):
            return self.ok

        def set(self, *_):
            return True

        def get(self, _):
            return 0.0

        def getBackendName(self):
            return "FAKE"

    on_macos(monkeypatch, camera)
    monkeypatch.setattr(camera.cv2, "VideoCapture", Capture)
    source = camera.CameraSource(camera.CameraInfo(index=3, path="3", name="fake"))
    source.open()
    assert tried == [(3, cv2.CAP_AVFOUNDATION)] + ([] if native_works else [(3, cv2.CAP_ANY)])


def test_logs_go_to_the_users_library_folder(monkeypatch):
    on_macos(monkeypatch, logs)
    monkeypatch.delenv("MICROTOPOS_LOG_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", "/ignored")  # a Linux convention
    assert logs.default_log_dir() == Path.home() / "Library" / "Logs" / "MicroTopos"


def test_the_control_socket_path_fits_in_a_macos_socket_address(monkeypatch):
    on_macos(monkeypatch, ctl)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/ignored")  # a Linux convention
    monkeypatch.setattr(ctl.tempfile, "gettempdir", lambda: MAC_TMPDIR)
    name = Path(ctl.server_name(99998))  # the largest process id on macOS
    assert name == Path(MAC_TMPDIR) / "MicroTopos" / "control-99998.sock"
    assert len(os.fsencode(name)) <= SUN_PATH_MAX


def test_serial_ports_without_pyserial_are_the_usb_call_out_devices(monkeypatch):
    on_macos(monkeypatch, stage)
    monkeypatch.setattr(stage, "_HAS_PYSERIAL", False)
    found = {"/dev/cu.usb*": ["/dev/cu.usbserial-2", "/dev/cu.usbmodem1"], "/dev/ttyUSB*": ["/dev/ttyUSB0"]}
    monkeypatch.setattr(stage.glob, "glob", lambda pattern: found.get(pattern, []))
    assert stage.list_serial_ports() == ["/dev/cu.usbmodem1", "/dev/cu.usbserial-2"]


def test_available_memory_is_unknown_not_guessed(monkeypatch):
    """macOS has neither /proc/meminfo nor SC_AVPHYS_PAGES: the answer must be None, never a number."""
    on_macos(monkeypatch, zstack)

    def no_proc(*_a, **_k):
        raise FileNotFoundError("/proc/meminfo")

    def no_name(_):
        raise ValueError("unrecognized configuration name")

    monkeypatch.setattr(zstack, "open", no_proc, raising=False)
    monkeypatch.setattr(zstack, "os", SimpleNamespace(sysconf=no_name))
    assert zstack.available_memory_bytes() is None


def test_the_usb_camera_hint_does_not_ask_for_a_driver_or_a_udev_rule(monkeypatch):
    monkeypatch.setattr(usbcam, "os", SimpleNamespace(name="posix", uname=lambda: SimpleNamespace(sysname="Darwin")))
    hint = usbcam.permission_hint()
    assert "macOS needs no driver" in hint
    assert "udev" not in hint and "Zadig" not in hint


def test_the_app_bundle_finds_its_libusb_dylib(tmp_path, monkeypatch):
    import libusb_package

    for name in ("libusb-1.0.so", "libusb-1.0.dll", "libusb-1.0.dylib"):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(libusb_package, "get_library_path", lambda: None)  # what it returns inside the bundle
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert usbcam._bundled_libusb() == tmp_path / "libusb-1.0.dylib"
