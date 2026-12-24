"""ToupTek-family USB 2.0 microscope cameras (Cypress FX2 bridge, vendor protocol), driven from user space over libusb.

No vendor SDK and no kernel module: the protocol below is spoken through libusb (python-libusb1, with the libusb
build that `libusb-package` ships for Windows, macOS and Linux on x86-64 and ARM), so the same code runs on every
platform libusb supports. The Linux kernel's `gspca_touptek` driver knows this protocol family but only the 8 MP
MU800's frame sizes, and it drops every frame of this camera.

Protocol, as measured on a UCMOS03100KPA sold by BMS (USB 04b4:1506) on 2026-12-18 (Linux, xHCI, USB 2.0):

* vendor IN request 0x16 (wValue 0): the key request of gspca touptek.c; key 0 means no XOR on later requests.
  The camera answers 0x08.
* vendor OUT request 0x01, wIndex 0x0F: wValue 1, 0, 1 is the bridge set-up replayed from touptek.c; wValue 3
  starts the stream, wValue 0 stops it.
* vendor IN request 0x0B, wValue = data, wIndex = sensor register: writes one 16-bit sensor register and answers
  0x08. No register READ request is known (a blind scan of IN requests hung the bridge until a replug), so the
  sensor is identified by behaviour only: it obeys an Aptina MT9T001-compatible register map. Checked: window
  rows/columns (0x03/0x04) change the frame size exactly; shutter width (0x09) changes the exposure and stretches
  the frame period to shutter + 1 rows; pixel clock control (0x0A) 0/1/2 divides the frame rate by 1/2/4; soft
  reset (0x0D) restores the default window; row/column address mode (0x22/0x23 = 0x09) gives 2x2 binned frames of
  the full field; global gain (0x35) follows (1 + bit 6) x bits[5:0] / 8 (signal above black 8.4, 16.9, 33.8,
  67.2 DN at 1x, 2x, 4x, 8x).
* bulk IN endpoint 0x82 carries 8-bit Bayer data, width x height bytes per frame, the frame ended by a short or
  zero-length packet. Green sits at (row 0, col 1) and (row 1, col 0) (equal means, neighbour correlation 0.91 vs
  0.83 on the other diagonal). The last column of every line is not image data (mean 0.5 DN, below the 11.5 DN
  black level) and is cropped, with its Bayer partner, so the delivered width is two pixels less than the window.
* the host must keep several bulk transfers queued: with one synchronous read at a time the bridge dropped ~15 %
  of every frame. With 32 queued 256 KiB transfers and the pixel clock halved (register 0x0A = 1) every frame was
  complete (2048x1536: 166.6 ms per 1562-row frame; binned 1024x768: 50.9 ms per 794-row frame, shutter 400). At the full
  pixel clock 2048x1536 needs ~38 MB/s, more than the bus delivered here, and lost ~0.4 % of every frame.
* row time (exposure unit), measured from frame periods at the halved pixel clock: 106.68 us per row at 2048x1536
  (three vertical-blanking steps: 106.80, 106.56, 106.68 us), 64.02 us per row binned 1024x768 (shutter 2400 and
  4800 rows: 153.72 and 307.29 ms frame periods).

Everything above was measured on one camera, on Linux. Windows (WinUSB bound with Zadig) and macOS use the same
libusb calls but have NOT been run with this camera.
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------- protocol
REQ_KEY = 0x16
REQ_BRIDGE = 0x01
REQ_SENSOR_WRITE = 0x0B
BRIDGE_INDEX = 0x000F
BRIDGE_SETUP = (1, 0, 1)
BRIDGE_START = 3
BRIDGE_STOP = 0
ACK = b"\x08"
BULK_EP = 0x82
CONTROL_TIMEOUT_MS = 500

# MT9T001-compatible registers
R_ROW_START, R_COL_START, R_ROW_SIZE, R_COL_SIZE = 0x01, 0x02, 0x03, 0x04
R_HBLANK, R_VBLANK = 0x05, 0x06
R_SHUTTER_UPPER, R_SHUTTER = 0x08, 0x09
R_PIXCLK = 0x0A
R_RESET = 0x0D
R_ROW_MODE, R_COL_MODE = 0x22, 0x23
R_GLOBAL_GAIN = 0x35

PIXCLK_HALF = 1  # register 0x0A = 1: pixel clock / 2 (see the module docstring for why)
VBLANK_ROWS = 0x19  # the sensor's default vertical blanking, the setting the row times were measured with
ROW_START, COL_START = 0x14, 0x20  # the sensor's default window origin (after a soft reset)

GAIN_MIN, GAIN_MAX = 1.0, 15.75
EXPOSURE_MIN_S = 1e-4
EXPOSURE_MAX_S = 2.0
TRANSFER_SIZE = 256 * 1024
TRANSFERS_QUEUED = 32
FIRST_FRAMES_DROPPED = 2  # frames exposed partly under the previous settings after (re)configuration


class UsbCameraError(RuntimeError):
    pass


@dataclass(frozen=True)
class Mode:
    width: int          # window width as streamed (bytes per line)
    height: int
    address_mode: int   # registers 0x22/0x23 (0: full resolution; 0x09: skip 2x + bin 2x)
    row_time_s: float   # measured, at PIXCLK_HALF
    note: str = ""

    @property
    def delivered(self) -> tuple[int, int]:
        """(width, height) of the image handed to the application: the last column pair is cropped."""
        return self.width - 2, self.height

    @property
    def label(self) -> str:
        return f"{self.delivered[0]}x{self.delivered[1]}"


@dataclass(frozen=True)
class Model:
    vid: int
    pid: int
    name: str
    sensor: str
    modes: tuple[Mode, ...]
    bayer_to_bgr: int  # cv2 conversion code for the frame as streamed
    pixel_pitch_um: float  # sensor datasheet value; the object-space scale also depends on the relay lens


UCMOS03100KPA = Model(
    0x04B4, 0x1506, "ToupTek UCMOS03100KPA (BMS)", "MT9T001-compatible, 2048x1536",
    (Mode(2048, 1536, 0x00, 106.68e-6, "full resolution"),
     Mode(1024, 768, 0x09, 64.02e-6, "2x2 binned, full field")),
    cv2.COLOR_BayerBG2BGR, 3.2,
)
MODELS: dict[tuple[int, int], Model] = {(m.vid, m.pid): m for m in (UCMOS03100KPA,)}


def gain_register(gain: float) -> tuple[int, float]:
    """Register 0x35 value for an analog gain, and the gain it actually sets: (1 + bit 6) x bits[5:0] / 8."""
    g = float(np.clip(gain, GAIN_MIN, GAIN_MAX))
    if g <= 63 / 8:
        n = int(np.clip(round(g * 8), 8, 63))
        return n, n / 8
    n = int(np.clip(round(g * 4), 32, 63))
    return 0x40 | n, 2 * n / 8


def exposure_rows(seconds: float, mode: Mode) -> int:
    """Shutter width in rows for an exposure time (at least one row)."""
    return max(1, round(float(seconds) / mode.row_time_s))


# ---------------------------------------------------------------------------------------------------- transport
class Transport:
    """What the camera protocol needs from USB. `Libusb1Transport` is the real one; tests use a fake device."""

    def control_in(self, request: int, value: int, index: int, length: int) -> bytes:
        raise NotImplementedError

    def control_out(self, request: int, value: int, index: int) -> None:
        raise NotImplementedError

    def start_bulk(self, endpoint: int, transfer_size: int, n_transfers: int,
                   on_data: Callable[[bytes], None]) -> None:
        """Queue `n_transfers` bulk IN transfers and keep them queued; `on_data` gets each completion's bytes (a
        completion shorter than `transfer_size`, possibly empty, ends a frame). Runs in `handle_events`."""
        raise NotImplementedError

    def handle_events(self, timeout_s: float) -> None:
        raise NotImplementedError

    def stop_bulk(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


_usb1_lock = threading.Lock()
_usb1_loaded = False


def _usb1():
    """python-libusb1 bound to the libusb that libusb-package ships (so no system libusb is needed anywhere)."""
    global _usb1_loaded
    import usb1

    with _usb1_lock:
        if not _usb1_loaded:
            try:
                path = _bundled_libusb()
                if path is not None:
                    loader = ctypes.WinDLL if os.name == "nt" else ctypes.CDLL  # libusb uses WINAPI on Windows
                    usb1.loadLibrary(loader(str(path)))
                    _log.info("libusb loaded from %s", path)
            except (ImportError, OSError) as e:  # fall back to the libusb python-libusb1 finds by itself
                _log.warning("libusb from libusb-package not loaded (%s); using the system libusb", e)
            _usb1_loaded = True
    return usb1


LIBUSB_NAMES = {"Windows": "libusb-1.0.dll", "Darwin": "libusb-1.0.dylib"}  # else libusb-1.0.so (libusb-package)


def _bundled_libusb():
    """The libusb that libusb-package ships: next to its module when installed; in a PyInstaller executable its hook
    puts it at the bundle root, where libusb_package.get_library_path() does not look."""
    import platform
    import sys
    from pathlib import Path

    import libusb_package

    path = libusb_package.get_library_path()
    if path is None and getattr(sys, "frozen", False):
        cand = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / LIBUSB_NAMES.get(platform.system(),
                                                                                             "libusb-1.0.so")
        path = cand if cand.is_file() else None
    return path


def permission_hint() -> str:
    if os.name == "nt":
        return ("bind the WinUSB driver to the camera once with Zadig (zadig.akeo.ie, GPL): Options > List All "
                "Devices, pick 'USB2.0 Camera', driver WinUSB, Install Driver")
    if os.uname().sysname == "Darwin":
        return "close any other program that uses the camera (macOS needs no driver for it)"
    return ("install the udev rule once: sudo cp packaging/linux/70-microtopos-usb-cameras.rules /etc/udev/rules.d/ "
            "&& sudo udevadm control --reload && sudo udevadm trigger, then replug the camera")


@dataclass
class UsbDevice:
    model: Model
    bus: int
    address: int

    @property
    def path(self) -> str:
        return f"usb:{self.bus:03d}:{self.address:03d}"


def list_devices() -> list[UsbDevice]:
    """Supported cameras on the bus. Enumeration needs no access rights; opening may (see permission_hint)."""
    try:
        usb1 = _usb1()
    except ImportError:
        return []
    found = []
    try:
        with usb1.USBContext() as ctx:
            for d in ctx.getDeviceIterator(skip_on_error=True):
                m = MODELS.get((d.getVendorID(), d.getProductID()))
                if m is not None:
                    found.append(UsbDevice(m, d.getBusNumber(), d.getDeviceAddress()))
    except Exception as e:  # noqa: BLE001 - no usable libusb must not stop the app from listing other cameras
        _log.warning("USB camera enumeration failed: %s", e)
    return found


class Libusb1Transport(Transport):
    def __init__(self, dev: UsbDevice):
        usb1 = _usb1()
        self._usb1 = usb1
        self.ctx = usb1.USBContext()
        self.ctx.open()
        self.handle = None
        try:
            for d in self.ctx.getDeviceIterator(skip_on_error=True):
                if (d.getVendorID(), d.getProductID(), d.getBusNumber(), d.getDeviceAddress()) == (
                        dev.model.vid, dev.model.pid, dev.bus, dev.address):
                    try:
                        self.handle = d.open()
                    except usb1.USBErrorAccess:
                        raise UsbCameraError(f"no permission to open {dev.model.name}: {permission_hint()}") from None
                    except usb1.USBErrorNotSupported:
                        raise UsbCameraError(f"{dev.model.name} has no libusb-capable driver: "
                                             f"{permission_hint()}") from None
                    break
            if self.handle is None:
                raise UsbCameraError(f"{dev.model.name} is no longer at {dev.path} (unplugged?)")
            try:
                self.handle.setAutoDetachKernelDriver(True)  # e.g. gspca_touptek bound with new_id
            except usb1.USBError:
                pass  # not supported on this platform: nothing is bound there
            try:
                self.handle.claimInterface(0)
            except usb1.USBErrorBusy:
                raise UsbCameraError(f"{dev.model.name} is in use by another program") from None
        except BaseException:
            self.close()
            raise
        self._transfers = []
        self._streaming = False

    def control_in(self, request, value, index, length):
        return bytes(self.handle.controlRead(0xC0, request, value, index, length, CONTROL_TIMEOUT_MS))

    def control_out(self, request, value, index):
        self.handle.controlWrite(0x40, request, value, index, b"", CONTROL_TIMEOUT_MS)

    def start_bulk(self, endpoint, transfer_size, n_transfers, on_data):
        usb1 = self._usb1
        self._streaming = True

        def cb(t):
            if t.getStatus() == usb1.TRANSFER_COMPLETED:
                n = t.getActualLength()
                on_data(bytes(t.getBuffer()[:n]))
            if self._streaming:
                try:
                    t.submit()
                except usb1.USBError as e:
                    _log.warning("bulk transfer resubmit failed: %s", e)

        for _ in range(n_transfers):
            t = self.handle.getTransfer()
            t.setBulk(endpoint, transfer_size, callback=cb, timeout=0)
            t.submit()
            self._transfers.append(t)

    def handle_events(self, timeout_s):
        self.ctx.handleEventsTimeout(timeout_s)

    def stop_bulk(self):
        self._streaming = False
        for t in self._transfers:
            try:
                t.cancel()
            except self._usb1.USBError:
                pass  # already finished
        for _ in range(40):  # let the cancellations complete (they are delivered through event handling)
            if not any(t.isSubmitted() for t in self._transfers):
                break
            self.ctx.handleEventsTimeout(0.025)
        self._transfers = []

    def close(self):
        try:
            if self._transfers:
                self.stop_bulk()
        except Exception as e:  # noqa: BLE001 - closing an unplugged device must still release the context
            _log.debug("stopping bulk transfers on close: %s", e)
        if self.handle is not None:
            try:
                self.handle.releaseInterface(0)
            except Exception as e:  # noqa: BLE001 - unplugged: nothing to release
                _log.debug("releasing the interface on close: %s", e)
            self.handle.close()
            self.handle = None
        if self.ctx is not None:
            self.ctx.close()
            self.ctx = None


# ---------------------------------------------------------------------------------------------------- frames
class FrameAssembler:
    """Joins bulk completions into frames. A completion shorter than the transfer size ends a frame; a frame is
    kept only if it has exactly the expected size (anything else lost data and is counted as broken)."""

    def __init__(self, expected: int, transfer_size: int):
        self.expected = expected
        self.transfer_size = transfer_size
        self._buf = bytearray()
        self.frames: deque[bytes] = deque(maxlen=4)
        self.complete = 0
        self.broken = 0

    def feed(self, data: bytes) -> None:
        self._buf += data
        if len(data) == self.transfer_size:
            if len(self._buf) > self.expected + self.transfer_size:  # no end marker for too long: resynchronise
                self.broken += 1
                self._buf = bytearray()
            return
        if len(self._buf) == self.expected:
            self.frames.append(bytes(self._buf))
            self.complete += 1
        elif self._buf:
            self.broken += 1
        self._buf = bytearray()


def to_bgr(raw: np.ndarray, model: Model) -> np.ndarray:
    """Demosaic a streamed frame (height x width bytes) and crop the non-image last column pair. The colour is the
    sensor's own (no white balance here: the application's white balance, calibration.white_balance_gains, applies
    on top like for every other camera)."""
    return cv2.cvtColor(np.ascontiguousarray(raw[:, :-2]), model.bayer_to_bgr)


# ---------------------------------------------------------------------------------------------------- camera
class ToupTekCamera:
    """One open camera: configure, stream, change exposure and gain. Not thread-safe: use from one thread."""

    def __init__(self, transport: Transport, model: Model):
        self.t = transport
        self.model = model
        self.mode: Mode | None = None
        self.rows = 0
        self.gain = 1.0
        self.assembler: FrameAssembler | None = None

    def write(self, reg: int, value: int) -> None:
        r = self.t.control_in(REQ_SENSOR_WRITE, int(value) & 0xFFFF, reg, 1)
        if r != ACK:
            raise UsbCameraError(f"sensor register 0x{reg:02X} write not acknowledged ({r.hex() or 'no reply'})")

    def handshake(self) -> None:
        r = self.t.control_in(REQ_KEY, 0, 0, 2)
        if r[:1] != ACK:
            raise UsbCameraError(f"camera did not answer the key request ({r.hex() or 'no reply'})")
        for v in BRIDGE_SETUP:
            self.t.control_out(REQ_BRIDGE, v, BRIDGE_INDEX)

    def configure(self, mode: Mode, exposure_s: float, gain: float) -> None:
        """Soft-reset the sensor (so no state from an earlier program survives) and program `mode`."""
        self.write(R_RESET, 1)
        self.write(R_RESET, 0)
        self.write(R_PIXCLK, PIXCLK_HALF)
        self.write(R_ROW_START, ROW_START)
        self.write(R_COL_START, COL_START)
        self.write(R_ROW_SIZE, 1535)  # the window is always the full field; binning sets the output size
        self.write(R_COL_SIZE, 2047)
        self.write(R_VBLANK, VBLANK_ROWS)
        self.write(R_ROW_MODE, mode.address_mode)
        self.write(R_COL_MODE, mode.address_mode)
        self.mode = mode
        self.set_exposure(exposure_s)
        self.set_gain(gain)

    def set_exposure(self, seconds: float) -> float:
        """Set the exposure; returns the exposure actually set (whole rows)."""
        assert self.mode is not None
        rows = exposure_rows(float(np.clip(seconds, EXPOSURE_MIN_S, EXPOSURE_MAX_S)), self.mode)
        self.write(R_SHUTTER_UPPER, rows >> 16)
        self.write(R_SHUTTER, rows & 0xFFFF)
        self.rows = rows
        return rows * self.mode.row_time_s

    def set_gain(self, gain: float) -> float:
        reg, actual = gain_register(gain)
        self.write(R_GLOBAL_GAIN, reg)
        self.gain = actual
        return actual

    def set_gain_register(self, value: int) -> None:
        self.write(R_GLOBAL_GAIN, value)

    def start(self) -> None:
        assert self.mode is not None
        self.assembler = FrameAssembler(self.mode.width * self.mode.height, TRANSFER_SIZE)
        self.t.start_bulk(BULK_EP, TRANSFER_SIZE, TRANSFERS_QUEUED, self.assembler.feed)
        self.t.control_out(REQ_BRIDGE, BRIDGE_START, BRIDGE_INDEX)

    def stop(self) -> None:
        try:
            self.t.control_out(REQ_BRIDGE, BRIDGE_STOP, BRIDGE_INDEX)
        finally:
            self.t.stop_bulk()

    def next_frame(self, timeout_s: float) -> np.ndarray | None:
        """The oldest complete frame (height x width uint8), waiting up to `timeout_s`; None if none arrived."""
        assert self.assembler is not None and self.mode is not None
        if not self.assembler.frames:
            self.t.handle_events(timeout_s)
        if not self.assembler.frames:
            return None
        buf = self.assembler.frames.popleft()
        return np.frombuffer(buf, np.uint8).reshape(self.mode.height, self.mode.width)

    @property
    def frame_period_s(self) -> float:
        """Expected frame period: the frame is max(height + blanking + 1, shutter + 1) rows long (measured)."""
        assert self.mode is not None
        return (max(self.mode.height + VBLANK_ROWS + 1, self.rows + 1)) * self.mode.row_time_s


def exposure_seconds(value_100us: float) -> float:
    """The app's exposure unit (100 us, as UVC) in seconds."""
    return float(value_100us) * 1e-4


def exposure_units(seconds: float) -> int:
    return max(1, math.floor(seconds / 1e-4 + 0.5))
