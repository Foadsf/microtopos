"""Control socket: drive a running MicroTopos window from a script or an agent (`microtopos-ctl`).

The window listens on a local socket (QLocalServer: a Unix-domain socket on Linux and macOS, a named pipe on Windows)
that only the same user can open. Requests and replies are one JSON object per line:

    {"cmd": "status"}                      -> {"ok": true, "result": {...}}
    {"cmd": "press", "text": "Reset mosaic"}
    {"cmd": "nope"}                        -> {"ok": false, "error": "unknown command 'nope'; commands: ..."}

Every command runs on the GUI thread between events and returns at once: nothing here waits for a reconstruction or
a recording (poll "status" for that), and nothing opens a modal dialog (Set Z and export take their values as
arguments). There is no command that evaluates code. Each request and its outcome is logged (microtopos.logs).

Trust model: the socket is only openable by the same user (QLocalServer.UserAccessOption, runtime dir mode 0700),
and any process running as that user is fully trusted: it can press any button, change calibration and export
files. There is no per-window token (a same-user attacker is out of scope for this socket); what the socket does
refuse is overwriting: `screenshot` and `export` never replace an existing file, including the mask and provenance
files an export writes beside the height map.

The socket path is written to `<runtime dir>/MicroTopos/control-<pid>` and the newest to `.../control-latest`, so a
client finds the window without being told its pid (microtopos.ctl).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import shiboken6
from PySide6.QtCore import QObject
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QAbstractButton

from ..ctl import runtime_dir, server_name
from ..kinematics import Override

_log = logging.getLogger(__name__)
MAX_REQUEST = 1 << 20


class ControlServer(QObject):
    """One per window. `window` is the MainWindow; commands call its own handlers, the ones its buttons call."""

    def __init__(self, window):
        super().__init__(window)
        self.w = window
        self.server = QLocalServer(self)
        self.server.setSocketOptions(QLocalServer.UserAccessOption)
        self.name = server_name(os.getpid())
        self.pointer = runtime_dir() / "control-latest"
        self._buf: dict[QLocalSocket, bytes] = {}

    def start(self) -> bool:
        runtime_dir().mkdir(parents=True, exist_ok=True, mode=0o700)
        QLocalServer.removeServer(self.name)  # a socket file left by a crashed window with this pid
        if not self.server.listen(self.name):
            _log.warning("control socket not started at %s: %s", self.name, self.server.errorString())
            return False
        self.server.newConnection.connect(self._accept)
        self.pointer.write_text(self.name + "\n", encoding="utf-8")
        _log.info("control socket listening at %s (microtopos-ctl)", self.name)
        return True

    def stop(self) -> None:
        if self.server.isListening():
            self.server.close()
            QLocalServer.removeServer(self.name)
        try:
            if self.pointer.read_text(encoding="utf-8").strip() == self.name:
                self.pointer.unlink()
        except OSError:
            pass

    # ---------------------------------------------------------------- transport
    def _accept(self):
        while self.server.hasPendingConnections():
            s = self.server.nextPendingConnection()
            self._buf[s] = b""
            s.readyRead.connect(lambda s=s: self._read(s))
            s.disconnected.connect(lambda s=s: self._drop(s))

    def _drop(self, s: QLocalSocket):
        self._buf.pop(s, None)
        # On Windows a pipe can report `disconnected` while the server is closing, after Qt deleted the socket.
        if shiboken6.isValid(s):
            s.deleteLater()

    def _read(self, s: QLocalSocket):
        self._buf[s] = self._buf.get(s, b"") + bytes(s.readAll())
        while b"\n" in self._buf[s]:
            line, self._buf[s] = self._buf[s].split(b"\n", 1)
            if line.strip():
                s.write((json.dumps(self.handle(line), default=str) + "\n").encode())
                s.flush()
        if len(self._buf.get(s, b"")) > MAX_REQUEST:
            s.write(b'{"ok": false, "error": "request too long"}\n')
            s.disconnectFromServer()

    def handle(self, line: bytes) -> dict:
        """Run one request (bytes of one JSON line) and return the reply. Never raises."""
        try:
            req = json.loads(line)
            cmd = req.pop("cmd")
        except (ValueError, KeyError, AttributeError, TypeError):
            return {"ok": False, "error": 'a request is one JSON object with a "cmd" key'}
        fn = getattr(self, f"cmd_{cmd.replace('-', '_')}", None) if isinstance(cmd, str) else None
        if fn is None:
            return {"ok": False, "error": f"unknown command {cmd!r}; commands: {', '.join(self.commands())}"}
        _log.info("control: %s %s", cmd, req)
        try:
            res = fn(**req)
        except TypeError as e:
            return {"ok": False, "error": f"{cmd}: {e}"}
        except Exception as e:  # noqa: BLE001 - a bad request must not take the window down; logged with traceback
            _log.exception("control: %s failed", cmd)
            return {"ok": False, "error": f"{cmd}: {type(e).__name__}: {e}"}
        if isinstance(res, tuple):  # (False, why)
            _log.info("control: %s refused: %s", cmd, res[1])
            return {"ok": False, "error": res[1]}
        return {"ok": True, "result": res}

    @classmethod
    def commands(cls) -> list[str]:
        return sorted(n[4:].replace("_", "-") for n in dir(cls) if n.startswith("cmd_"))

    # ---------------------------------------------------------------- helpers
    def _buttons(self):
        return [b for b in self.w.findChildren(QAbstractButton) if b.text()]

    def _button(self, text: str):
        found = [b for b in self._buttons() if b.text() == text]
        if not found:
            near = sorted({b.text() for b in self._buttons() if text.lower() in b.text().lower()})
            return None, f"no button {text!r}" + (f"; similar: {near}" if near else " (command 'buttons' lists them)")
        enabled = [b for b in found if b.isEnabled()]
        if not enabled:
            return None, f"button {text!r} is disabled"
        return enabled[0], None

    # ---------------------------------------------------------------- commands
    def cmd_help(self):
        """The commands and what they take."""
        return {c: (getattr(self, f"cmd_{c.replace('-', '_')}").__doc__ or "").strip() for c in self.commands()}

    def cmd_status(self):
        """Chips, coach, result card, results, objective, recording, tab, mosaic, engine, camera, job, log file."""
        w = self.w
        s = w.engine.snapshot()
        m = w.engine.mosaic
        src = w.source
        chips = [c.text() for c in (w.chip_src, w.chip_state, w.chip_xy, w.chip_z, w.chip_rad, w.chip_rec, w.chip_sat)
                 if c.isVisible() and c.text()]
        root = logging.getLogger("microtopos")
        log_file = next((getattr(h, "baseFilename", None) for h in root.handlers if hasattr(h, "baseFilename")), None)
        return {
            "chips": chips,
            "banner": w.banner.label.text() if w.banner.isVisible() else None,
            "guide": w.guide.text(),
            "result_card": w.lbl_card.text(),
            "results": [h.get("label") for h in w.history],
            "selected_result": (w.result or {}).get("label"),
            # what the Report tab lists for the selected result, and how its z was scaled
            "result_warnings": [str(x) for x in (w.result or {}).get("warnings", [])],
            "result_z": {**{k: (w.result or {})[k] for k in ("z_mode", "z_status", "z_step_um", "z_source",
                                                               "z_orientation", "frames_in") if k in (w.result or {})},
                         **({"pauses": len(w.result["stepped_pauses"])} if "stepped_pauses" in (w.result or {})
                            else {}),
                         **({"marked_stops": w.result["stepped_marked"]} if "stepped_marked" in (w.result or {})
                            else {})},
            "stops_marked": w.engine.stops_marked if w.engine.sm.override == Override.Z else None,
            "stop_busy": w.engine.stop_busy,
            "objective": w.obj.name,
            "objectives": [w.cmb_obj.itemText(i) for i in range(w.cmb_obj.count())],
            "tab": w.tabs.tabText(w.tabs.currentIndex()),
            "recording": bool(getattr(src, "recording", False)),
            "recording_frames": getattr(src, "rec_frames", 0),
            "recording_dir": str(getattr(src, "rec_dir", "") or "") or None,
            "engine": {"state": str(s.state), "seq": s.seq, "error": getattr(s, "engine_error", None),
                       "focus_channel": w.engine.focus_channel},
            "mosaic": {"keyframes": len(m.keyframes), "insets": len(m.insets), "areas": m.areas, "lost": m.lost,
                       "hold": s.mosaic_hold},
            "camera": {"readback": dict(getattr(src, "readback", {}) or {}),
                       "applied": dict(getattr(src, "applied", {}) or {}),
                       "error": getattr(src, "error", None)} if hasattr(src, "applied") else None,
            "job": w.lbl_job.text() or None,
            "profile": w.prof_label.text() or None,
            "recent_messages": list(getattr(w, "recent_messages", [])),
            "log_file": log_file,
        }

    def cmd_buttons(self, all: bool = False):
        """Push buttons and check boxes by their text (visible ones; all=true for every one), enabled, checked."""
        return [{"text": b.text(), "enabled": b.isEnabled(), "visible": b.isVisible(),
                 "checked": b.isChecked() if b.isCheckable() else None, "tip": b.toolTip()[:120]}
                for b in self._buttons() if all or b.isVisible()]

    def cmd_press(self, text: str):
        """Click the button (or check box) with exactly this text, whichever tab it is on."""
        b, why = self._button(text)
        if b is None:
            return False, why
        b.click()
        return {"pressed": text, "checked": b.isChecked() if b.isCheckable() else None}

    def cmd_check(self, text: str, on: bool):
        """Set a check box (or checkable button) with this text on or off."""
        b, why = self._button(text)
        if b is None:
            return False, why
        if not b.isCheckable():
            return False, f"{text!r} is not checkable"
        if b.isChecked() != bool(on):
            b.click()  # click, not setChecked: the same signals as a user's click
        return {"text": text, "checked": b.isChecked()}

    def cmd_tab(self, name: str):
        """Show a tab by its title (Live, Mosaic, All-in-focus, Height, 3D, Report)."""
        titles = [self.w.tabs.tabText(i) for i in range(self.w.tabs.count())]
        if name not in titles:
            return False, f"no tab {name!r}; tabs: {titles}"
        self.w.tabs.setCurrentIndex(titles.index(name))
        return {"tab": name}

    def cmd_objective(self, name: str):
        """Select an objective by its list name (status lists them)."""
        if self.w.cmb_obj.findText(name) < 0:
            return False, f"no objective {name!r}"
        self.w.cmb_obj.setCurrentText(name)
        return {"objective": self.w.obj.name}

    def cmd_result(self, id: str):  # "#N" as the GUI shows it
        """Select result '#N' (the result card, Set Z, the profile and exports act on it)."""
        for i, h in enumerate(self.w.history):
            if str(h.get("label", "")).split()[0] == id:
                self.w.cmb_hist.setCurrentIndex(i)
                self.w._pick_history(i)
                return {"selected": h.get("label")}
        return False, f"no result {id}; results: {[h.get('label') for h in self.w.history]}"

    def cmd_record(self, on: bool):
        """Record raw stream on or off (the camera's own frames, to recordings/)."""
        from ..camera import CameraSource

        b = self.w.btn_rec
        if not isinstance(self.w.source, CameraSource):
            return False, "recording needs a camera (the source is not one)"
        if b.isChecked() != bool(on):
            b.click()
        src = self.w.source
        return {"recording": bool(getattr(src, "recording", False)), "frames": getattr(src, "rec_frames", 0),
                "dir": str(getattr(src, "rec_dir", "") or "") or None}

    def cmd_reset_mosaic(self):
        """Reset mosaic (as the button: keeps insets only with 'Keep insets on reset' ticked)."""
        self.w._reset_mosaic()
        m = self.w.engine.mosaic
        return {"keyframes": len(m.keyframes), "insets": len(m.insets)}

    def cmd_set_z(self, travel_um: float, direction: str = "Unknown", keep: bool = False, result: str | None = None):
        """Set Z of the selected (or `result` '#N') hand sweep: knob travel in µm, direction 'up', 'down' or
        'unknown', keep = also store µm per frame for later sweeps. Runs as a job: poll status for the card."""
        from .main_window import DIRECTIONS

        if result is not None:
            sel = self.cmd_result(result)
            if isinstance(sel, tuple):
                return sel
        r = self.w.result
        if r is None or r.get("z_orientation") == "known":
            return False, "select a hand-sweep result first"
        if self.w.job is not None and self.w.job.isRunning():
            return False, "a job is running; try again when it has finished"
        label = {"up": "Up (focal plane toward the objective)", "down": "Down (focal plane away from the objective)",
                 "unknown": "Unknown"}.get(str(direction).lower(), direction)
        if label not in DIRECTIONS:
            return False, f"direction must be up, down or unknown, not {direction!r}"
        if not 0 <= float(travel_um) <= 1e4:
            return False, "travel_um must be within 0..10000 (0 = relative)"
        self.w._apply_result_z(r, float(travel_um), label, bool(keep))
        return {"result": r.get("label"), "travel_um": float(travel_um), "direction": label, "keep": bool(keep)}

    def cmd_stepped(self, on: bool | None = None, divisions: int | None = None, knob_um: float | None = None,
                    travel_mm: float | None = None, frames_per_stop: int | None = None):
        """Stepped sweeps on/off, divisions per step, a typed knob scale (µm per division; ESTIMATED), and the last
        sweep's dial travel in mm (0 = not given; used by the next Reconstruct last sweep), and the frames averaged at
        each stop marked with Enter. Returns the settings and the knob's status and source."""
        w = self.w
        if frames_per_stop is not None:
            if not w.sp_stop_frames.minimum() <= int(frames_per_stop) <= w.sp_stop_frames.maximum():
                return False, f"frames_per_stop must be {w.sp_stop_frames.minimum()}..{w.sp_stop_frames.maximum()}"
            w.sp_stop_frames.setValue(int(frames_per_stop))
        if travel_mm is not None:
            if not 0 <= float(travel_mm) <= w.sp_travel.maximum():
                return False, f"travel_mm must be 0..{w.sp_travel.maximum():g} (0 = not given)"
            w.sp_travel.setValue(float(travel_mm))
        if divisions is not None:
            if not 1 <= int(divisions) <= 200:
                return False, "divisions must be 1..200"
            w.sp_step_div.setValue(int(divisions))
        if knob_um is not None:
            if not 0 <= float(knob_um) <= 1000:
                return False, "knob_um must be 0..1000 (0 = unknown)"
            w.sp_knob.setValue(float(knob_um))
            w._knob_edited()
        if on is not None:
            w.chk_stepped.setChecked(bool(on))
        um, status, src = w.knob()
        return {"stepped": w.chk_stepped.isChecked(), "divisions": w.sp_step_div.value(), "knob_um_per_div": um,
                "dial_travel_mm": w.sp_travel.value() or None, "frames_per_stop": w.engine.stop_frames,
                "knob_status": status, "knob_source": src, "knob_label": w.lbl_knob.text()}

    def cmd_step_height(self, a: list, b: list, result: str | None = None):
        """'Step height A→B' on the selected (or `result`) height map: a and b are rectangles [x0, y0, x1, y1] in µm
        (A the base, B the raised part). Returns the step and its standard error."""
        w = self.w
        if result is not None:
            sel = self.cmd_result(result)
            if isinstance(sel, tuple):
                return sel
        if w.result is None:
            return False, "no result selected"
        for roi, rect in ((w.step_roi_a, a), (w.step_roi_b, b)):
            x0, y0, x1, y1 = (float(v) for v in rect)
            if x1 <= x0 or y1 <= y0:
                return False, "a rectangle is [x0, y0, x1, y1] with x1 > x0 and y1 > y0 (µm)"
            roi.setPos([x0, y0], finish=False)
            roi.setSize([x1 - x0, y1 - y0])
        w.last_step = None
        w._measure_step_roi()
        m = w.last_step
        if m is None:
            return False, (list(w.recent_messages) or ["step height not measured"])[-1]
        return {"step_height": m["step_height"], "standard_error": m["standard_error"], "pixels_a": m["pixels_a"],
                "pixels_b": m["pixels_b"], "unit": w.result.get("z_unit"), "readout": w.lbl_height.text()}

    def cmd_calibrate_knob(self, reference_um: float):
        """Correct the knob's µm per division so that the last step height of the selected stepped-sweep result equals
        `reference_um` (the shim thickness from the micrometer); rescales that result."""
        if not 0 < float(reference_um) <= 10000:
            return False, "reference_um must be within 0..10000"
        ok, msg = self.w._calibrate_knob(float(reference_um))
        if not ok:
            return False, msg
        um, status, src = self.w.knob()
        return {"knob_um_per_div": um, "knob_status": status, "knob_source": src}

    def cmd_profile(self, x0: float, y0: float, x1: float, y1: float):
        """Put the Height tab's profile line from (x0, y0) to (x1, y1) µm and return its readout."""
        w = self.w
        if w.result is None:
            return False, "no result selected"
        h0, h1 = w.prof_roi.getHandles()
        w.prof_roi.movePoint(h0, w.prof_roi.mapFromParent(_qpoint(x0, y0)), finish=False)
        w.prof_roi.movePoint(h1, w.prof_roi.mapFromParent(_qpoint(x1, y1)))
        w._update_profile()
        return {"profile": w.prof_label.text()}

    def cmd_export(self, fmt: str, path: str, result: str | None = None):
        """Export the selected (or `result`) height map without a dialog: fmt gsf, tiff or stl; path must not exist."""
        if result is not None:
            sel = self.cmd_result(result)
            if isinstance(sel, tuple):
                return sel
        kinds = {"gsf": ("Gwyddion field", "Filtered height map, Gwyddion .gsf", "filled with the median"),
                 "tiff": ("32-bit TIFF", "Filtered height map, 32-bit TIFF", "NaN"),
                 "stl": ("STL", "Height map as a binary STL (visualisation)", "dropped")}
        if fmt not in kinds:
            return False, f"fmt must be one of {sorted(kinds)}"
        p = Path(path).expanduser().absolute()
        if p.exists():
            return False, f"{p} exists; pick a new name"
        for derived in (p.with_suffix(".mask.png"), p.with_suffix(".json")):
            if derived.exists():
                return False, f"{derived} exists; pick a new name"
        if not p.parent.is_dir():
            return False, f"folder {p.parent} does not exist"
        title, what, invalid = kinds[fmt]
        writer_fmt = {"tiff": "tif"}.get(fmt, fmt)  # export.export_height's name for the format
        paths = self.w._export(writer_fmt, title, p.name, "", what, invalid, path=str(p), overwrite=False)
        if not paths:
            return False, "nothing written (no result selected, or the write failed: see recent_messages)"
        return {"written": [str(x) for x in paths]}

    def cmd_exposure(self, value: int | None = None, auto: bool = False):
        """Manual exposure in device units (100 µs), or auto=true for the camera's automatic exposure."""
        w = self.w
        if auto:
            w.chk_autoexp.setChecked(True)
        else:
            if value is None:
                return False, "give value (device units) or auto=true"
            w.chk_autoexp.setChecked(False)
            w.sl_exp.setValue(int(value))
            w._apply_exposure()
        return {"auto": w.chk_autoexp.isChecked(), "value": w.sl_exp.value()}

    def cmd_size(self, size: str):
        """Capture size 'WxH' of the current camera, as the Capture size list (the camera reopens at that size)."""
        w = self.w
        sizes = [w.cmb_res.itemText(i) for i in range(w.cmb_res.count())]
        if w.camera_mode.isHidden():
            return False, "the current source has no capture sizes"
        if size not in sizes:
            return False, f"size must be one of {sizes}"
        w.cmb_res.setCurrentText(size)  # currentIndexChanged reopens the camera at that size
        return {"size": w.cmb_res.currentText()}

    def cmd_gain(self, value: float):
        """Analog gain (1..15.75) of a camera whose gain can be set; as the Gain box in Advanced camera settings."""
        w = self.w
        rng = getattr(w.source, "gain_range", None)
        if rng is None:
            return False, "the current source has no settable gain"
        lo, hi = rng()
        if not lo <= float(value) <= hi:
            return False, f"gain must be within {lo}..{hi}"
        w.sp_gain.setValue(float(value))  # valueChanged applies it and stores the setting
        return {"gain": w.sp_gain.value()}

    def cmd_screenshot(self, path: str):
        """Render the window itself to a PNG (no desktop capture, works on any display)."""
        p = Path(path).expanduser().absolute()
        if p.exists():
            return False, f"{p} exists; pick a new name"
        if not p.parent.is_dir():
            return False, f"folder {p.parent} does not exist"
        if not self.w.grab().save(str(p)):
            return False, f"could not write {p}"
        return {"written": str(p)}


def _qpoint(x: float, y: float):
    from PySide6.QtCore import QPointF

    return QPointF(float(x), float(y))
