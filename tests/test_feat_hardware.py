"""Feature tests for hardware integration: stage driver, calibration aspect ratios, 16-bit recording, replay transport."""

from __future__ import annotations

import itertools
import json
import os
import re
import sys
import threading
import time

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QApplication

from microtopos import objectives, zstack
from microtopos.calibration import (
    CalibrationStore,
    ObjectiveCalibration,
    RadiometricCorrector,
    bgr_to_luma,
    bgr_to_rgb_u8,
)
from microtopos.camera import (
    FrameSource,
    ReplaySource,
    SimulatorSource,
)
from microtopos.gui.main_window import MainWindow
from microtopos.kinematics import Override
from microtopos.live import LiveEngine
from microtopos.recording import RecordingError, RecordingWriter, decode
from microtopos.simulator import SpecimenSimulator
from microtopos.stage import (
    GrblStageDriver,
    SimulatedStageDriver,
    StageError,
    StagePose,
    capture_z_sweep,
    list_serial_ports,
    parse_grbl_status,
)

OBJ = objectives.resolve("10x / 0.25", objset=objectives.default_set())


# ------------------------------------------------------------------------------------------------ stage
class FakeGrbl:
    """A stateful model of a Grbl 1.1 controller behind a pyserial-like port (write / readline / flush / close).

    It follows the Grbl v1.1 interface documentation (gnea/grbl wiki, written from the published interface, not
    run against a real board):
      * "Real-time status reports": `?` (no newline) is answered immediately by
        `<State|MPos:x,y,z|FS:f,s>` or `<State|WPos:x,y,z|FS:f,s>`; machine positions are mm with 3 decimals.
        `WCO:x,y,z` (WPos = MPos - WCO) is added to the first report, to the first report after any change of
        the offsets and then every 10th report.
      * "$10 - Status report options": bit 0 selects MPos (1) instead of WPos (0).
      * "$13 - Report in inches": positions in status reports (MPos, WPos, WCO) are inches with 4 decimals when 1;
        G20/G21 set only the units of G-code commands. `$$` lists the settings, one `$N=value` line each, then `ok`.
      * Machine states: a feed hold suspends the move (`Hold:0`) until cycle start (`~`) resumes it; check mode
        (`$C`) parses G-code and answers `ok` without moving, state `Check`.
      * "Response messages": every G-code line gets `ok` or `error:N` (error:9 = G-code locked out during
        alarm, error:20 = unsupported command, error:22 = feed rate not set, error:2 = bad number format).
      * "Push messages": `ALARM:N` pushed when an alarm is raised (soft limit = ALARM:2); the state is then
        `Alarm` and G-code is rejected with error:9 until `$X`.
      * G92 / G10 L20 P1 set the work offset so the *current* position reads as the given work value (the
        machine position does not change); G53 makes one G0/G1 line use machine coordinates; G4 and G92 wait for
        the motion queue to drain; `G1` returns `ok` as soon as the move is queued, and the state is `Run`
        until the simulated move time (distance / feed) has elapsed.
    Test hooks: `silent` (never answers), `garble` (next N status reports are corrupted), `travel_mm` (soft
    limits), `trigger_alarm()`, `feed_hold()` / `cycle_start()`, `list_report_units` (False: `$$` omits `$13`).
    """

    def __init__(self, report: str = "MPos", wco=(0.0, 0.0, 0.0), start=(0.0, 0.0, 0.0), feed_mm_min=None):
        self.is_open = True
        self.written: list[str] = []
        self.mpos = list(start)
        self.wco = list(wco)
        self.report = report
        self.feed = feed_mm_min  # modal F; None = not yet set (error:22 on a G1)
        self.silent = False
        self.garble = 0
        self.travel_mm: tuple[float, float] | None = None  # (min, max) soft limit for every axis
        self.alarm = False
        self._out: list[bytes] = []
        self._move: tuple[list[float], list[float], float, float] | None = None  # start, end, t0, duration
        self._reports = 0
        self._wco_dirty = True
        self.model = "relative"
        self.report_inches = False  # $13
        self.list_report_units = True
        self.check_mode = False  # $C
        self._held: list[float] | None = None  # target of a move suspended by a feed hold

    # -- simulated physics
    def _position(self) -> list[float]:
        if self._move is None:
            return self.mpos
        a, b, t0, dur = self._move
        f = 1.0 if dur <= 0 else min(1.0, (time.monotonic() - t0) / dur)
        if f >= 1.0:
            self.mpos, self._move = list(b), None
            return self.mpos
        return [a[i] + (b[i] - a[i]) * f for i in range(3)]

    def _moving(self) -> bool:
        self._position()
        return self._move is not None

    def _settle(self) -> None:
        if self._move is not None:
            self.mpos, self._move = list(self._move[1]), None

    def feed_hold(self) -> None:
        """Suspend the current move where it is (state Hold:0) until cycle_start()."""
        if self._move is not None:
            pos = self._position()
            if self._move is not None:
                self._held, self._move, self.mpos = list(self._move[1]), None, list(pos)

    def cycle_start(self) -> None:
        """Resume a held move from where it stopped, at the modal feed."""
        if self._held is not None:
            here, target, self._held = list(self.mpos), self._held, None
            dist = max(abs(target[i] - here[i]) for i in range(3))
            self._move = (here, target, time.monotonic(), 0.0 if not self.feed else dist / self.feed * 60.0)

    def trigger_alarm(self, code: int = 1) -> None:
        self._settle()
        self.alarm = True
        self._out.append(f"ALARM:{code}\r\n".encode())

    # -- serial API
    def write(self, data: bytes) -> int:
        self.written.append(data.decode("ascii", errors="replace"))
        if self.silent:
            return len(data)
        for ch in data.decode("ascii"):
            if ch == "?":
                self._out.append(self._status_report())
        for line in data.decode("ascii").replace("?", "").splitlines():
            if line.strip():
                self._out.extend((reply + "\r\n").encode() for reply in self._execute(line.strip()).split("\r\n"))
        return len(data)

    def flush(self) -> None:
        pass

    def reset_input_buffer(self) -> None:
        self._out.clear()

    def readline(self) -> bytes:
        if self._out:
            return self._out.pop(0)
        time.sleep(0.002)  # pyserial returns b"" once its read timeout expires
        return b""

    def close(self) -> None:
        self.is_open = False

    # -- protocol
    def _status_report(self) -> bytes:
        self._reports += 1
        pos = self._position()
        moving = self._moving()
        state = ("Alarm" if self.alarm else "Hold:0" if self._held is not None else "Run" if moving
                 else "Check" if self.check_mode else "Idle")
        wpos = [pos[i] - self.wco[i] for i in range(3)]
        key, val = ("MPos", pos) if self.report == "MPos" else ("WPos", wpos)

        def fmt(v):
            return ",".join(f"{c / 25.4:.4f}" for c in v) if self.report_inches else ",".join(f"{c:.3f}" for c in v)

        fields = [state, f"{key}:" + fmt(val), "FS:0,0"]
        if self._wco_dirty or self._reports % 10 == 0:
            fields.append("WCO:" + fmt(self.wco))
            self._wco_dirty = False
        if self.garble > 0:
            self.garble -= 1
            fields = [state, "MPos:1.0,,3.0", "FS:0,0"]
        return f"<{'|'.join(fields)}>\r\n".encode()

    def _execute(self, line: str) -> str:
        if line == "$X":
            self.alarm = False
            return "ok"
        if line == "$$":
            units = [f"$13={int(self.report_inches)}"] if self.list_report_units else []
            return "\r\n".join(["$0=10", f"$10={int(self.report == 'MPos')}", *units, "$110=500.000", "ok"])
        if line.startswith("$13="):
            self.report_inches = bool(int(line[4:]))
            return "ok"
        if line == "$C":
            self.check_mode = not self.check_mode
            return "ok"
        if line.startswith("$10="):
            self.report = "MPos" if int(line[4:]) & 1 else "WPos"
            self._wco_dirty = True
            return "ok"
        words = re.findall(r"([A-Z])\s*(-?\d+\.?\d*)", line.upper())
        if not words or line.startswith("$"):
            return "error:20"
        g = [float(v) for k, v in words if k == "G"]
        axes = {k: float(v) for k, v in words if k in "XYZ"}
        for k, v in words:
            if k == "F":
                if float(v) <= 0:
                    return "error:22"
                self.feed = float(v)
        if any(k not in "GXYZFPLN" for k, _ in words):
            return "error:20"
        if self.alarm:
            return "error:9"
        if 21.0 in g or (90.0 in g and not any(x in g for x in (0.0, 1.0, 53.0, 92.0))):
            return "ok"
        if 4.0 in g:
            self._settle()
            return "ok"
        if 92.0 in g:
            self._settle()
            for k, v in axes.items():
                i = "XYZ".index(k)
                self.wco[i] = self.mpos[i] - v
            self._wco_dirty = True
            return "ok"
        if 10.0 in g:  # G10 L20 P1 (set the G54 offset so the current position reads as the given value)
            self._settle()
            for k, v in axes.items():
                i = "XYZ".index(k)
                self.wco[i] = self.mpos[i] - v
            self._wco_dirty = True
            return "ok"
        if 1.0 in g or 0.0 in g:
            if 1.0 in g and not self.feed:
                return "error:22"
            if self.check_mode:
                return "ok"  # parsed, not executed
            here = list(self._position())
            target = list(here)
            for k, v in axes.items():
                i = "XYZ".index(k)
                target[i] = v if 53.0 in g else v + self.wco[i]
            if self.travel_mm and any(not (self.travel_mm[0] <= t <= self.travel_mm[1]) for t in target):
                self.trigger_alarm(2)
                return "ok"  # the alarm is pushed; the line itself was accepted
            dist = max(abs(target[i] - here[i]) for i in range(3))
            dur = 0.0 if not self.feed else dist / self.feed * 60.0
            self._move = (here, target, time.monotonic(), dur)
            self.mpos = here
            return "ok"
        return "error:20"


def _grbl(fake: FakeGrbl, **kw) -> GrblStageDriver:
    kw.setdefault("timeout", 0.3)
    kw.setdefault("feedrate_mm_min", 6000.0)
    return GrblStageDriver("COM-FAKE", serial_factory=lambda *a, **k: fake, **kw)


def test_list_serial_ports_degrades_without_pyserial(monkeypatch):
    import microtopos.stage as st

    monkeypatch.setattr(st, "_HAS_PYSERIAL", False)
    ports = list_serial_ports()
    assert isinstance(ports, list)


def test_simulated_stage_move_zero_home_poll():
    drv = SimulatedStageDriver()
    drv.connect()
    assert drv.pose().connected is True

    p = drv.move_to(x_um=10.0, y_um=20.0, z_um=5.0)
    assert (p.x_um, p.y_um, p.z_um) == (10.0, 20.0, 5.0)
    assert p.connected is True

    p = drv.move_rel(dx_um=5.0)
    assert p.x_um == pytest.approx(15.0)

    p = drv.zero()
    assert (p.x_um, p.y_um, p.z_um) == (0.0, 0.0, 0.0)

    p = drv.pose()
    assert (p.x_um, p.y_um, p.z_um) == (0.0, 0.0, 0.0)

    drv.close()
    assert drv.pose().connected is False


def test_simulated_stage_refuses_move_when_closed():
    drv = SimulatedStageDriver()
    drv.connect()
    drv.move_to(z_um=3.0)
    drv.close()
    with pytest.raises(StageError, match="not connected"):
        drv.move_to(z_um=7.0)
    drv.connect()  # reconnecting restores a working stage, and the refused move changed nothing
    assert drv.pose().z_um == 3.0


def test_simulated_stage_z_sweep_moves_through_the_positions():
    drv = SimulatedStageDriver()
    drv.connect()
    seen = [drv.move_to(z_um=z).z_um for z in [0.0, 10.0, -5.0, 20.0]]
    assert seen == [0.0, 10.0, -5.0, 20.0]
    assert drv.pose().z_um == pytest.approx(20.0)


def test_simulated_stage_with_sim_source():
    sim = SimulatorSource(1, OBJ, 160, 120)
    sim.start()
    try:
        drv = SimulatedStageDriver(sim_source=sim)
        p = drv.pose()
        assert p.connected is True
        assert p.x_um == pytest.approx(sim.sim.stage_x_um)
        assert p.z_um == pytest.approx(sim.sim.focus_z_um)
    finally:
        sim.stop()


# -- Grbl driver against the simulated controller (no pyserial needed: the port is injected)
def _xyz(p) -> tuple[float, float, float]:
    return (p.x_um, p.y_um, p.z_um)


def test_grbl_connect_sets_units_and_reads_the_position():
    fake = FakeGrbl(start=(1.234, 2.345, 3.456))
    drv = _grbl(fake)
    drv.connect()
    sent = [w.strip() for w in fake.written]
    assert "G21" in sent and "G90" in sent
    p = drv.pose()
    assert _xyz(p) == pytest.approx((1234.0, 2345.0, 3456.0))
    assert p.connected is True and p.moving is False
    drv.close()
    assert not fake.is_open
    assert drv.pose().connected is False


@pytest.mark.parametrize("report", ["MPos", "WPos"])
def test_grbl_zero_pose_and_move_share_one_frame(report):
    # the controller still carries an offset from an earlier G92 (WCO != 0) and may report MPos or WPos ($10)
    fake = FakeGrbl(report=report, wco=(1.0, 2.0, 3.0), start=(10.0, 20.0, 30.0))
    drv = _grbl(fake)
    drv.connect()
    assert _xyz(drv.pose()) == pytest.approx((10000.0, 20000.0, 30000.0))  # machine frame, whatever is reported

    drv.move_to(x_um=15000.0, z_um=25000.0)
    assert fake.mpos == pytest.approx([15.0, 20.0, 25.0])
    assert _xyz(drv.pose()) == pytest.approx((15000.0, 20000.0, 25000.0))

    assert _xyz(drv.zero()) == (0.0, 0.0, 0.0)
    assert _xyz(drv.pose()) == pytest.approx((0.0, 0.0, 0.0))  # zero and pose agree (the audited bug)
    assert fake.wco == [1.0, 2.0, 3.0]  # the controller's own offsets are not touched

    drv.move_to(x_um=100.0)  # 100 um from the new origin
    assert fake.mpos == pytest.approx([15.1, 20.0, 25.0])
    assert _xyz(drv.pose()) == pytest.approx((100.0, 0.0, 0.0))
    assert _xyz(drv.move_rel(dy_um=50.0)) == pytest.approx((100.0, 50.0, 0.0))

    fake._execute("G92 X0 Y0 Z0")  # another sender redefines the work offset behind the driver's back
    assert _xyz(drv.pose()) == pytest.approx((100.0, 50.0, 0.0))
    assert _xyz(drv.move_to(z_um=40.0)) == pytest.approx((100.0, 50.0, 40.0))
    assert fake.mpos == pytest.approx([15.1, 20.05, 25.04])


@pytest.mark.parametrize("report", ["MPos", "WPos"])
def test_grbl_pose_after_zero_is_zero_not_the_old_machine_position(report):
    fake = FakeGrbl(report=report, start=(5.0, 0.0, 2.5))  # a plain controller, no prior offsets
    drv = _grbl(fake)
    drv.connect()
    assert _xyz(drv.pose()) == pytest.approx((5000.0, 0.0, 2500.0))
    assert _xyz(drv.zero()) == (0.0, 0.0, 0.0)
    assert _xyz(drv.pose()) == pytest.approx((0.0, 0.0, 0.0))
    assert _xyz(drv.move_to(x_um=250.0)) == pytest.approx((250.0, 0.0, 0.0))
    assert fake.mpos == pytest.approx([5.25, 0.0, 2.5])


def test_grbl_units_are_converted_in_one_place():
    fake = FakeGrbl()
    drv = _grbl(fake, um_per_unit=500.0)  # one controller unit = 500 um
    drv.connect()
    p = drv.move_to(x_um=1000.0)
    assert any("X2.00000" in w for w in fake.written)
    assert fake.mpos[0] == pytest.approx(2.0)
    assert p.x_um == pytest.approx(1000.0)


def test_grbl_move_waits_for_idle_and_nowait_reports_run():
    fake = FakeGrbl()
    drv = _grbl(fake, feedrate_mm_min=300.0)  # 5 mm/s: a 1 mm move takes 0.2 s
    drv.connect()
    p = drv.move_to(x_um=1000.0, wait=False)
    assert p.moving is True and p.x_um < 1000.0  # the controller reports Run, not the target
    t0 = time.perf_counter()
    done = drv.move_to(x_um=2000.0, wait=True)
    assert time.perf_counter() - t0 >= 0.1  # it really waited for the motion to finish
    assert done.moving is False and done.x_um == pytest.approx(2000.0)
    assert fake.mpos[0] == pytest.approx(2.0)


class _NeverWcoGrbl(FakeGrbl):
    """A controller that never sends WCO. While it reports MPos, `connect()` succeeds without one; once it is
    switched to WPos reporting, the driver has no offset to apply and the old `pose()` would wait through 40
    status round-trips under the serial lock before raising."""

    def _status_report(self):
        raw = super()._status_report()
        fields = [f for f in raw.decode().strip().strip("<>").split("|") if not f.startswith("WCO:")]
        return ("<" + "|".join(fields) + ">\r\n").encode()


def test_grbl_pose_fails_in_one_poll_and_leaves_frame_unlabelled_when_wco_missing():
    """AP-9: pose() makes at most one status poll when WPos arrives without WCO (instead of holding the
    serial lock across _WCO_POLLS polls) and raises StageError so FrameSource._publish leaves the frame
    unlabelled rather than attaching a stale pose."""
    fake = _NeverWcoGrbl(report="MPos")
    drv = _grbl(fake)
    drv.connect()
    assert drv.pose() == StagePose(0.0, 0.0, 0.0, False, True)  # the pose connect() confirmed
    fake.mpos = [1.0, 2.0, 3.0]
    fake.report = "WPos"  # the controller stops reporting MPos (e.g. $10 changed) and never sends WCO
    polls_before = fake.written.count("?")
    t0 = time.perf_counter()
    with pytest.raises(StageError, match="WCO"):
        drv.pose()
    took = time.perf_counter() - t0
    assert fake.written.count("?") - polls_before == 1  # exactly one status poll, not _WCO_POLLS
    assert took < 1.0
    src = FrameSource()
    src.stage_driver = drv
    src.label_with_stage = True
    src._publish(np.zeros((8, 8, 3), np.uint8))
    assert src.latest()[3] is None  # unlabelled, never a stale (0, 0, 0) pose


def test_grbl_pose_is_answered_while_another_thread_waits_for_a_move():
    """The camera thread reads the stage for every frame it publishes: a waiting move must not keep the port for
    its whole duration, or the live view freezes until the stage arrives."""
    fake = FakeGrbl()
    drv = _grbl(fake, feedrate_mm_min=600.0)  # 10 mm/s: the 20 mm move below takes 2 s
    drv.connect()
    done = {}
    mover = threading.Thread(target=lambda: done.update(pose=drv.move_to(x_um=20000.0, wait=True)))
    mover.start()
    try:
        assert _until(lambda: any("X20.00000" in w for w in fake.written), 5.0)
        seen = drv.pose()  # from this thread, while the other one waits for Idle
    finally:
        mover.join(15.0)
    assert seen.moving is True and seen.x_um < 20000.0
    assert done["pose"].moving is False and done["pose"].x_um == pytest.approx(20000.0)


def test_grbl_inch_reports_are_converted_to_micrometres():
    """$13=1 makes Grbl report positions in inches whatever G20/G21 say; read as mm they were 25.4x too small."""
    fake = FakeGrbl(feed_mm_min=6000.0)
    fake.report_inches = True
    drv = _grbl(fake)
    drv.connect()
    p = drv.move_to(x_um=-250.0, z_um=1000.0)
    assert fake.mpos == pytest.approx([-0.25, 0.0, 1.0])  # the command is mm (G21)
    assert p.z_um == pytest.approx(1000.0, abs=3.0)  # inch reports have 4 decimals: 2.54 um resolution
    assert p.x_um == pytest.approx(-250.0, abs=3.0)


def test_grbl_inch_reports_with_wpos_and_wco_are_converted_to_micrometres():
    fake = FakeGrbl(report="WPos", wco=(5.0, -3.0, 2.0), feed_mm_min=6000.0)
    fake.report_inches = True
    drv = _grbl(fake)
    drv.connect()
    drv.zero()
    p = drv.move_to(y_um=500.0)
    assert fake.mpos[1] == pytest.approx(0.5)
    assert p.y_um == pytest.approx(500.0, abs=3.0)


def test_grbl_without_a_report_unit_setting_is_refused():
    """A controller whose $$ does not list $13 reports positions in an unknown unit: connect refuses it."""
    fake = FakeGrbl()
    fake.list_report_units = False
    drv = _grbl(fake)
    with pytest.raises(StageError, match=r"\$13"):
        drv.connect()
    assert drv.pose() == StagePose()  # not connected: the port was released


class _HoldingGrbl(FakeGrbl):
    """A feed hold lands on the 1st status report of a move; cycle start comes `resume_after` reports later
    (None: never). The fake moves in wall-clock time, so a hold on a later report let a slow runner finish the move
    before the hold arrived (macOS CI, 2026-11-28)."""

    def __init__(self, *a, resume_after=None, **k):
        super().__init__(*a, **k)
        self.resume_after = resume_after
        self._move_reports = 0
        self._held_reports = 0

    def _status_report(self):
        if self._move is not None and self._held is None:
            self._move_reports += 1
            if self._move_reports == 1:
                self.feed_hold()
        elif self._held is not None:
            self._held_reports += 1
            if self.resume_after is not None and self._held_reports > self.resume_after:
                self.cycle_start()
        return super()._status_report()


def test_grbl_move_waits_through_a_feed_hold_until_the_move_finishes():
    fake = _HoldingGrbl(feed_mm_min=60.0, resume_after=5)
    drv = _grbl(fake, feedrate_mm_min=60.0)
    drv.connect()
    p = drv.move_to(z_um=1000.0)
    assert fake._held_reports > 5  # the hold happened and was waited through
    assert p.z_um == pytest.approx(1000.0, abs=1.0) and not p.moving


@pytest.mark.characterization("the driver was right; the fake's hold now lands on the first report of a 0.3 s move, "
                              "so a slow runner cannot finish the move before the hold (failed on macOS CI)")
def test_grbl_move_held_until_the_deadline_raises_instead_of_reporting_arrival():
    fake = _HoldingGrbl(feed_mm_min=60.0)
    drv = _grbl(fake, feedrate_mm_min=60.0)
    drv.connect()
    with pytest.raises(StageError, match="Hold"):
        drv.move_to(z_um=300.0)  # 0.3 s of travel: the deadline is 0.3 s + 2 x 0.3 s
    assert drv.pose().moving  # a suspended move is busy, not idle


def test_grbl_move_in_check_mode_raises_because_nothing_moves():
    fake = FakeGrbl(feed_mm_min=6000.0)
    drv = _grbl(fake)
    drv.connect()
    fake.check_mode = True
    with pytest.raises(StageError, match="Check"):
        drv.move_to(z_um=1000.0)
    assert fake.mpos == [0.0, 0.0, 0.0]


def test_grbl_error_reply_raises_and_pose_stays_truthful():
    fake = FakeGrbl(start=(1.0, 0.0, 0.0))
    drv = _grbl(fake, feedrate_mm_min=0.0)  # F0 -> the controller answers error:22
    drv.connect()
    with pytest.raises(StageError, match="error:22"):
        drv.move_to(x_um=5000.0, z_um=2500.0)
    assert fake.mpos == [1.0, 0.0, 0.0]
    assert _xyz(drv.pose()) == pytest.approx((1000.0, 0.0, 0.0))  # not the optimistic (5000, 0, 2500)


def test_grbl_alarm_raises_and_blocks_until_cleared():
    fake = FakeGrbl()
    fake.travel_mm = (0.0, 10.0)
    drv = _grbl(fake)
    drv.connect()
    with pytest.raises(StageError, match="ALARM:2"):
        drv.move_to(x_um=50000.0)  # beyond the soft limit
    assert fake.mpos == [0.0, 0.0, 0.0]
    with pytest.raises(StageError, match="Alarm"):
        drv.pose()  # no position is reported while the controller is locked
    with pytest.raises(StageError):
        drv.move_to(x_um=1000.0)
    fake.alarm = False  # operator unlocks ($X)
    assert _xyz(drv.move_to(x_um=1000.0)) == pytest.approx((1000.0, 0.0, 0.0))


def test_grbl_silent_controller_raises_instead_of_a_stale_pose():
    fake = FakeGrbl(start=(1.0, 2.0, 3.0))
    drv = _grbl(fake, timeout=0.1)
    drv.connect()
    assert drv.pose().x_um == pytest.approx(1000.0)
    fake.silent = True
    with pytest.raises(StageError, match="no status report"):
        drv.pose()
    with pytest.raises(StageError):
        drv.move_to(x_um=9000.0)
    assert fake.mpos == [1.0, 2.0, 3.0]


def test_grbl_connect_fails_cleanly_when_the_controller_is_silent():
    fake = FakeGrbl()
    fake.silent = True
    drv = _grbl(fake, timeout=0.1)
    with pytest.raises(StageError):
        drv.connect()
    assert not fake.is_open
    assert drv.pose().connected is False


def test_grbl_garbled_status_is_retried_then_reported_as_stage_error():
    fake = FakeGrbl(start=(1.0, 2.0, 3.0))
    drv = _grbl(fake)
    drv.connect()
    fake.garble = 1  # one corrupted report: the next one is good
    assert _xyz(drv.pose()) == pytest.approx((1000.0, 2000.0, 3000.0))
    fake.garble = 99
    with pytest.raises(StageError, match="garbled") as ei:
        drv.pose()
    assert not isinstance(ei.value, ValueError)


@pytest.mark.parametrize("line, expected", [
    ("<Idle|MPos:1.000,2.000,3.000|FS:0,0>", ("Idle", (1.0, 2.0, 3.0), None, None)),
    ("<Hold:0|WPos:-1.5,0.000,2.250|WCO:1.000,1.000,1.000>", ("Hold:0", None, (-1.5, 0.0, 2.25), (1.0, 1.0, 1.0))),
    ("<Run|MPos:0.000,0.000,0.000|WPos:0.000,0.000,0.000|Ov:100,100,100>",
     ("Run", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), None)),
])
def test_parse_grbl_status(line, expected):
    assert parse_grbl_status(line) == expected


@pytest.mark.parametrize("line", ["", "ok", "<Idle|MPos:1.0,,3.0>", "<Idle|MPos:1.0,2.0>", "<|MPos:1,2,3>",
                                  "<Idle|MPos:a,b,c>", "Idle|MPos:1,2,3"])
def test_parse_grbl_status_rejects_garbage(line):
    with pytest.raises(ValueError):
        parse_grbl_status(line)


def test_grbl_stage_driver_raises_when_not_connected():
    drv = GrblStageDriver("/dev/nonexistent")
    with pytest.raises(StageError, match="stage not connected"):
        drv.move_to(x_um=100.0)
    with pytest.raises(RuntimeError):  # StageError is a RuntimeError for callers that only know that
        drv.zero()


def test_grbl_connect_without_pyserial_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "serial", None)  # makes `import serial` fail like a missing package
    with pytest.raises(ImportError, match=r"microtopos\[serial\]"):
        GrblStageDriver("COM9").connect()


# ------------------------------------------------------------------------------------------------ calibration
def test_um_per_px_nominal_fallback():
    c = ObjectiveCalibration(objective="10x / 0.25")  # no calibrated lateral scale
    v = c.um_per_px(1920)
    expected = OBJ.nominal_um_per_px(1920)
    assert v == pytest.approx(expected)


def _lin(v):
    """255 * (v / 255) ** 2.2, the gamma-2.2 decode, written independently of the implementation."""
    return 255.0 * (v / 255.0) ** 2.2


def test_bgr_to_luma_uint16_uses_the_257_scale_exactly():
    # 65535 is full scale, so one 8-bit step is 257 counts: 32768 -> 127.502, not 128.0 (a /256 scale would give 128)
    y = bgr_to_luma(np.full((8, 8, 3), 32768, dtype=np.uint16))
    assert y.dtype == np.float32
    assert np.all(y == pytest.approx(32768 / 257, abs=1e-4))
    assert bgr_to_luma(np.full((2, 2, 3), 65535, dtype=np.uint16))[0, 0] == pytest.approx(255.0, abs=1e-4)
    assert bgr_to_luma(np.zeros((2, 2, 3), dtype=np.uint16))[0, 0] == 0.0
    # 2-D (monochrome) input takes the same scale
    assert bgr_to_luma(np.full((4, 4), 32768, dtype=np.uint16))[0, 0] == pytest.approx(32768 / 257, abs=1e-4)


def test_bgr_to_luma_rec601_weights_for_uint8_and_uint16():
    # B, G, R = 10, 20, 30: Y' = 0.114 B + 0.587 G + 0.299 R = 21.85
    px8 = np.zeros((2, 2, 3), dtype=np.uint8)
    px8[...] = (10, 20, 30)
    assert np.all(bgr_to_luma(px8) == 22.0)  # OpenCV's uint8 luma is rounded to a whole level
    y16 = bgr_to_luma(px8.astype(np.uint16) * 257)
    assert np.all(y16 == pytest.approx(21.85, abs=1e-4))  # the uint16 path keeps the fraction
    assert np.all(bgr_to_luma(np.full((2, 2, 3), 128, dtype=np.uint8)) == 128.0)


def test_bgr_to_luma_16bit_gradient_keeps_more_than_8_bits_of_levels():
    ramp = np.arange(0, 65536, 64, dtype=np.uint16)  # 1024 distinct 16-bit levels
    img16 = np.repeat(np.repeat(ramp[None, :, None], 4, axis=0), 3, axis=2)
    y = bgr_to_luma(img16)
    assert len(np.unique(y)) >= 1000  # an 8-bit pipeline could keep at most 256
    assert np.all(np.diff(y[0]) > 0)  # strictly increasing: no two 16-bit levels collapsed
    y8 = bgr_to_luma((img16 >> 8).astype(np.uint8))
    assert len(np.unique(y8)) <= 256  # the contrast case: the same ramp squeezed to 8 bits


def test_bgr_to_luma_linearize_has_real_values():
    # linear-light Rec.709 luminance of gamma-2.2 data: 0.0722 B + 0.7152 G + 0.2126 R, each channel decoded first
    px = np.zeros((2, 2, 3), dtype=np.uint8)
    px[...] = (64, 128, 192)
    want = 0.0722 * _lin(64) + 0.7152 * _lin(128) + 0.2126 * _lin(192)
    assert np.all(bgr_to_luma(px, linearize=True) == pytest.approx(want, rel=1e-5))
    assert bgr_to_luma(px, linearize=True)[0, 0] < bgr_to_luma(px)[0, 0]  # mid-greys are darker in linear light
    # uint16 input: the same decode of 32768/257 counts
    g16 = bgr_to_luma(np.full((2, 2, 3), 32768, dtype=np.uint16), linearize=True)
    assert np.all(g16 == pytest.approx(_lin(32768 / 257), rel=1e-5))
    # monochrome: no weights, just the decode
    assert bgr_to_luma(np.full((3, 3), 100, dtype=np.uint8), linearize=True)[0, 0] == pytest.approx(_lin(100), rel=1e-5)


def test_bgr_to_rgb_u8_swaps_channels_and_rounds_the_16bit_scale():
    img_bgr = np.zeros((4, 4, 3), dtype=np.uint8)
    img_bgr[...] = (10, 20, 30)
    rgb = bgr_to_rgb_u8(img_bgr)
    assert rgb.dtype == np.uint8 and np.all(rgb == (30, 20, 10))
    # uint16 -> 8-bit by /257 (+0.5, truncated): 0->0, 128->0, 129->1, 257->1, 32768->128, 32896->128, 65280->254, 65535->255 (a /256 scale gives 129 for 32896 and 255 for 65280)
    for v16, v8 in [(0, 0), (128, 0), (129, 1), (257, 1), (32768, 128), (32896, 128), (65280, 254), (65535, 255)]:
        got = bgr_to_rgb_u8(np.full((2, 2, 3), v16, dtype=np.uint16))
        assert np.all(got == v8), (v16, int(got[0, 0, 0]), v8)
    gray = bgr_to_rgb_u8(np.full((4, 4), 50, dtype=np.uint8))
    assert gray.shape == (4, 4, 3) and np.all(gray == 50)


def test_radiometric_corrector_three_channel_image_with_2d_dark_and_flat():
    h, w = 4, 4
    dark = np.full((h, w), 10.0, np.float32)
    flat = np.full((h, w), 110.0, np.float32)
    flat[:, w // 2:] = 210.0  # signal 100 | 200: mean 150, gain 1.5 | 0.75
    img = np.full((h, w, 3), 60.0, np.float32)
    out = RadiometricCorrector(dark, flat)(img)
    assert out.shape == (h, w, 3) and out.dtype == np.float32
    assert np.all(out[:, :w // 2] == pytest.approx(75.0)) and np.all(out[:, w // 2:] == pytest.approx(37.5))
    # a dark/flat stored at another size is resampled to the frame (uniform fields keep their value)
    small = RadiometricCorrector(np.full((2, 2), 10.0, np.float32), np.full((2, 2), 110.0, np.float32))
    assert np.all(small(img) == pytest.approx(50.0))
    # no reference at all: the image comes back unchanged (as float32)
    assert np.array_equal(RadiometricCorrector()(img.astype(np.uint8)), img)


def test_radiometric_corrector_three_channel_image_with_per_channel_dark_and_flat():
    h, w = 4, 4
    dark = np.zeros((h, w, 3), np.float32)
    dark[...] = (5.0, 10.0, 15.0)
    flat = dark + np.array([100.0, 200.0, 300.0], np.float32)  # signal 100 / 200 / 300: mean 200
    img = dark + 50.0
    out = RadiometricCorrector(dark, flat)(img)
    np.testing.assert_allclose(out, np.broadcast_to(np.array([100.0, 50.0, 50.0 / 1.5], np.float32), out.shape), rtol=1e-5)
    assert np.all(RadiometricCorrector(dark, None)(img) == pytest.approx(50.0))  # dark only: plain subtraction


def test_camera_source_has_no_16bit_capture_mode():
    """The 'Y16' capture request could never take effect (the stream is always opened as MJPG and decoded here),
    so the mode and its readback claim are gone. 16-bit data enters through recordings only."""
    import inspect

    from microtopos.camera import CameraSource

    assert "high_bit_depth" not in inspect.signature(CameraSource).parameters
    assert "Y16" not in inspect.getsource(CameraSource)
    assert "16-bit raw" not in inspect.getsource(CameraSource)


class _FakeCap:
    def __init__(self):
        self.sets: list[tuple[int, float]] = []

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.sets.append((prop, value))
        return True

    def get(self, prop):
        return 0.0

    def getBackendName(self):
        return "FAKE"


def test_camera_open_requests_mjpg_and_the_manual_exposure_fallback_leaves_gain_alone(monkeypatch):
    from microtopos.camera import CameraInfo, CameraSource

    cap = _FakeCap()
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: cap)
    src = CameraSource(CameraInfo(0, "cam"))
    src.open()
    assert (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")) in cap.sets
    cap.sets.clear()
    src.controls.available = False  # no v4l2-ctl: the OpenCV property fallback is the path under test
    src.set_manual_exposure(100)  # not streaming: recorded as the request
    src._apply_now(cap)  # what the capture thread does with its open device on the next frame
    props = [p for p, _ in cap.sets]
    assert cv2.CAP_PROP_EXPOSURE in props and cv2.CAP_PROP_AUTO_WB in props
    assert cv2.CAP_PROP_GAIN not in props  # the user's gain is not overwritten behind their back


@pytest.mark.parametrize("out, expected", [
    ("ioctl: VIDIOC_ENUM_FMT\n\tType: Video Capture\n\n\t[0]: 'MJPG' (Motion-JPEG, compressed)\n", True),
    ("ioctl: VIDIOC_ENUM_FMT\n\tIndex       : 0\n\tType        : Video Capture\n\tPixel Format: 'MJPG' (compressed)\n",
     True),  # older v4l-utils print the entry like this, without the [0]: form
    ("ioctl: VIDIOC_ENUM_FMT\n\tType: Video Capture\n", False),  # a node with no formats is not a camera
    ("", False),
])
def test_v4l2_capture_detection_accepts_both_list_formats_layouts(monkeypatch, out, expected):
    import subprocess
    from types import SimpleNamespace

    import microtopos.camera as cam

    monkeypatch.setattr(cam.shutil, "which", lambda name: "/usr/bin/v4l2-ctl")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out, returncode=0))
    assert cam._v4l2_is_capture("/dev/video0") is expected


def test_lateral_magnification_round_trip(tmp_path):
    store = CalibrationStore(tmp_path)
    c = store.get("10x / 0.25")
    c.lateral_um_per_px_full = 0.3
    c.lateral_magnification = 10.0
    c.lateral_source = "stage micrometer"
    store.touch("10x / 0.25")
    store.save()

    back = CalibrationStore(tmp_path)
    c2 = back.get("10x / 0.25")
    assert c2.lateral_um_per_px_full == pytest.approx(0.3)
    assert c2.lateral_magnification == pytest.approx(10.0)
    assert c2.lateral_source == "stage micrometer"
    assert c2.revision == 1


# ------------------------------------------------------------------------------------------------ recording
def test_16bit_png_write_and_decode_round_trip(tmp_path):
    img16 = np.random.default_rng(0).integers(0, 65535, (20, 30), dtype=np.uint16)
    w = RecordingWriter(tmp_path / "r16")
    w.add(img16, 1, 0.0)
    w.close()
    m = json.loads((tmp_path / "r16" / "frames.json").read_text())
    assert m["complete"] is True
    assert m["frames"][0]["file"].endswith(".png")
    got = decode(tmp_path / "r16" / "000000.png")
    assert got is not None
    assert got.dtype == np.uint16
    assert np.array_equal(got, img16)


def test_16bit_png_keep_8bit_behavior(tmp_path):
    img8 = np.random.default_rng(1).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    w = RecordingWriter(tmp_path / "r8")
    w.add(img8, 1, 0.0)
    w.close()
    got = decode(tmp_path / "r8" / "000000.png")
    assert got is not None
    assert got.dtype == np.uint8
    assert got.shape == img8.shape


def test_16bit_gradient_survives_record_decode_and_luma_with_all_its_levels(tmp_path):
    ramp = np.arange(0, 65536, 64, dtype=np.uint16)
    img16 = np.repeat(np.repeat(ramp[None, :, None], 4, axis=0), 3, axis=2)
    w = RecordingWriter(tmp_path / "g16")
    w.add(img16, 1, 0.0)
    w.close()
    got = decode(tmp_path / "g16" / "000000.png")
    assert got is not None and got.dtype == np.uint16 and np.array_equal(got, img16)
    assert len(np.unique(bgr_to_luma(got))) >= 1000  # all 1024 levels are still distinct after the luma conversion


def _count_imdecode(monkeypatch) -> list[int]:
    calls: list[int] = []
    real = cv2.imdecode

    me = threading.get_ident()

    def counting(buf, flags):
        if threading.get_ident() == me:  # a simulator thread of another window also decodes (its JPEG noise)
            calls.append(flags)
        return real(buf, flags)

    monkeypatch.setattr(cv2, "imdecode", counting)
    return calls


@pytest.mark.parametrize("kind", ["png_colour", "png_gray", "png_bgra", "jpeg"])
def test_decode_decodes_the_file_once_and_matches_imread_colour(tmp_path, monkeypatch, kind):
    base = np.random.default_rng(3).integers(0, 256, (16, 24, 3), dtype=np.uint8)
    img = {"png_colour": base, "png_gray": base[..., 0].copy(), "png_bgra": np.dstack([base, np.full((16, 24), 200, np.uint8)]),
           "jpeg": base}[kind]
    ext = ".jpg" if kind == "jpeg" else ".png"
    ok, buf = cv2.imencode(ext, img)
    assert ok
    p = tmp_path / f"frame{ext}"
    p.write_bytes(buf.tobytes())
    expected = cv2.imdecode(buf, cv2.IMREAD_COLOR)  # what decode() has always returned for 8-bit files
    calls = _count_imdecode(monkeypatch)
    got = decode(p)
    assert got.dtype == np.uint8 and got.shape == (16, 24, 3) and np.array_equal(got, expected)
    assert len(calls) == 1, f"the file was decoded {len(calls)} times"


def test_decode_of_a_jpeg_wrapped_in_a_png_strip_decodes_each_layer_once(tmp_path, monkeypatch):
    base = np.random.default_rng(4).integers(0, 256, (16, 24, 3), dtype=np.uint8)
    ok, jpg = cv2.imencode(".jpg", base)
    assert ok
    ok, strip = cv2.imencode(".png", np.frombuffer(jpg.tobytes(), np.uint8).reshape(1, -1))  # the 1xN layout of #5
    assert ok
    p = tmp_path / "strip.png"
    p.write_bytes(strip.tobytes())
    expected = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
    calls = _count_imdecode(monkeypatch)
    got = decode(p)
    assert np.array_equal(got, expected)
    assert len(calls) == 2  # the PNG container, then the JPEG inside it


def test_non_jpeg_1d_bytes_marks_incomplete(tmp_path):
    w = RecordingWriter(tmp_path / "bad")
    with pytest.raises(RecordingError):
        w.add(np.arange(64, dtype=np.uint8), 1, 0.0)
    w.close()
    m = json.loads((tmp_path / "bad" / "frames.json").read_text())
    assert m["complete"] is False
    assert m["error"]


# ------------------------------------------------------------------------------------------------ replay transport
def _make_replay_recording(tmp_path, n=10, dt=0.1):
    """n lossless PNG frames; frame i is a flat image of grey level i (so the pixel value names the frame), t = i*dt."""
    d = tmp_path / "rec"
    d.mkdir()
    w = RecordingWriter(d, "sim")
    for i in range(n):
        img = np.full((24, 32, 3), fill_value=i, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", img)
        assert ok
        (d / f"{i:06d}.png").write_bytes(buf.tobytes())
        w.entries.append({"file": f"{i:06d}.png", "seq": i + 1, "t": dt * i, "bytes": len(buf.tobytes()),
                          "crc32": 0})
        w.bytes += len(buf.tobytes())
    w.meta["mode"] = "decoded-png"
    w.meta["complete"] = True
    w._write_manifest()
    return d


class _Tap(ReplaySource):
    """A ReplaySource that logs what reaches the consumer: (recording frame index, source clock time) per published
    frame. Everything the tests assert is read from this output, never from the source's internal state."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._log: list[tuple[int, float]] = []
        self._log_lock = threading.Lock()

    def _publish(self, frame, truth=None, ts=None, step=1, jpeg=None):
        with self._log_lock:
            self._log.append((int(frame[0, 0, 0]), self._now()))
        super()._publish(frame, truth, ts, step, jpeg)

    def idx(self) -> list[int]:
        with self._log_lock:
            return [i for i, _ in self._log]

    def times(self) -> list[float]:
        with self._log_lock:
            return [t for _, t in self._log]


class _DecodeGate:
    """Holds the playback thread inside decode() of the next frame it decodes once armed, so a test can issue a
    transport command at a precisely known point of the thread's loop (an in-flight frame, nothing committed)."""

    def __init__(self, monkeypatch):
        import microtopos.recording as rec

        self._real = rec.decode
        self.entered = threading.Event()
        self.release = threading.Event()
        self._armed = False
        monkeypatch.setattr(rec, "decode", self)

    def arm(self):
        self.entered.clear()
        self.release.clear()
        self._armed = True

    def __call__(self, path):
        if self._armed and not self.entered.is_set():
            self.entered.set()
            self.release.wait(10)
            self._armed = False
        return self._real(path)


@pytest.fixture
def gate(monkeypatch):
    return _DecodeGate(monkeypatch)


@pytest.fixture
def replay(tmp_path):
    made: list[_Tap] = []

    def make(n=60, dt=0.02, **kw) -> _Tap:
        base = tmp_path / f"case{len(made)}"
        base.mkdir()
        rs = _Tap(str(_make_replay_recording(base, n, dt)), **kw)
        made.append(rs)
        return rs

    yield make
    for rs in made:
        rs.stop()


def _until(cond, timeout=10.0) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.002)
    return False


def _stays_silent(rs: _Tap, window: float) -> None:
    """Nothing is published for `window` seconds (an absence can only be observed over a bounded window)."""
    n = len(rs.idx())
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < window:
        assert len(rs.idx()) == n, "a frame was published while the source was paused"
        time.sleep(0.005)


def test_replay_plays_every_frame_in_order_then_stops_and_resume_restarts(replay):
    rs = replay(n=12, dt=0.01)
    rs.start()
    assert _until(lambda: rs.done)
    assert rs.idx() == list(range(12))
    rs.resume()  # at the end, resume restarts from the first frame
    assert _until(lambda: len(rs.idx()) >= 14)
    assert rs.idx()[12:14] == [0, 1]


def test_replay_seek_lands_on_the_requested_frame_and_clamps(replay):
    rs = replay(n=40, dt=0.02)
    rs.start()
    assert _until(lambda: len(rs.idx()) >= 3)
    rs.pause()
    rs.seek(30)
    assert _until(lambda: rs.idx()[-1] == 30)
    _stays_silent(rs, 0.15)  # a seek while paused shows that frame and nothing else
    rs.seek(999)
    assert _until(lambda: rs.idx()[-1] == 39)
    rs.seek(-5)
    assert _until(lambda: rs.idx()[-1] == 0)


def test_replay_seek_while_playing_continues_with_the_next_frame(replay):
    rs = replay(n=80, dt=0.02)
    rs.start()
    assert _until(lambda: len(rs.idx()) >= 2)
    rs.seek(50)
    assert _until(lambda: 51 in rs.idx())
    got = rs.idx()
    assert got[got.index(50) + 1] == 51
    assert max(got[:got.index(50)]) < 50  # nothing from beyond the target was published before it


def test_replay_pause_stops_publication_and_resume_continues_from_the_same_place(replay):
    rs = replay(n=200, dt=0.02)
    rs.start()
    assert _until(lambda: len(rs.idx()) >= 5)
    assert rs.toggle_pause() is True
    n, last = len(rs.idx()), rs.idx()[-1]
    _stays_silent(rs, 0.3)  # 15 frame intervals
    assert rs.toggle_pause() is False
    assert _until(lambda: len(rs.idx()) >= n + 3)
    assert rs.idx()[n:n + 3] == [last + 1, last + 2, last + 3]  # no repeat, no skip


def test_replay_resume_after_a_paused_seek_continues_with_the_next_frame(replay):
    rs = replay(n=200, dt=0.02)
    rs.start()
    assert _until(lambda: len(rs.idx()) >= 2)
    rs.pause()
    rs.seek(40)
    assert _until(lambda: rs.idx()[-1] == 40)
    n = len(rs.idx())
    rs.resume()
    assert _until(lambda: len(rs.idx()) >= n + 2)
    assert rs.idx()[n:n + 2] == [41, 42]  # frame 40 is on screen already; it is not published a second time


class _VirtualClock:
    """Time that moves only when the playback thread waits, or when a stubbed decode spends it. The replay schedule
    then makes the same decisions on any machine, and the published times are exact: a wall-clock version of these
    tests measured the CI runner (26.7 ms/frame where 5 ms was asked on a loaded macOS runner), not the scheduler."""

    def __init__(self):
        self.t = 0.0
        self._actions: list[tuple[float, object]] = []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        end = self.t + max(s, 0.0)
        due = [a for a in self._actions if a[0] <= end]
        for a in due:
            self._actions.remove(a)
        self.t = end
        for _, action in due:  # what happened while the thread slept is seen when it wakes, as with a real sleep
            action()
        time.sleep(0)  # let the test thread run

    def at(self, t: float, action) -> None:
        self._actions.append((t, action))


EXACT = 1e-6  # s; the virtual schedule is exact up to float rounding, far inside 5 % of the shortest interval (250 us)


@pytest.mark.characterization("the speed-change re-anchoring is on main already; this guards it on a virtual clock")
@pytest.mark.parametrize("before, after", [(1.0, 4.0), (4.0, 0.5)])
def test_replay_speed_change_takes_effect_without_stall_or_burst(replay, before, after):
    dt = 0.02
    clock = _VirtualClock()
    t_change = 12.5 * dt / before  # half way between frames 12 and 13
    rs = replay(n=240, dt=dt, speed=before, clock=clock.now, sleep=clock.sleep)
    clock.at(t_change, lambda: rs.set_speed(after))
    rs.start()
    assert _until(lambda: len(rs.idx()) >= 30)
    t = rs.times()
    assert rs.idx()[:30] == list(range(30))
    k = next(i for i, ti in enumerate(t) if ti > t_change)  # the first frame published after the change
    assert k == 13
    gap = t[k] - t[k - 1]
    assert gap <= max(dt / before, dt / after) + EXACT, f"playback stalled {gap * 1000:.1f} ms at the speed change"
    intervals = [b - a for a, b in itertools.pairwise(t[k:k + 13])]
    assert all(abs(i - dt / after) <= EXACT for i in intervals), \
        f"{[round(i * 1000, 3) for i in intervals]} ms/frame after the change, wanted {dt / after * 1000:.1f}"


def test_replay_that_falls_behind_sends_no_catch_up_burst(replay, monkeypatch):
    """Frame 10 takes 150 ms to decode (six intervals at 25 ms): a slow disk, an oversleep, a loaded machine. Playback
    resumes at the recorded interval from that frame; catching up sent the overdue frames back to back (v0.10.1 on
    macOS CI: 2.9 ms/frame where 5 ms was wanted, after the playback thread overslept)."""
    import microtopos.recording as rec

    dt, held, late = 0.025, 10, 0.15
    clock = _VirtualClock()
    real_decode = rec.decode

    def slow_decode(path):
        if path.name == f"{held:06d}.png":
            clock.t += late
        return real_decode(path)

    monkeypatch.setattr(rec, "decode", slow_decode)
    rs = replay(n=40, dt=dt, clock=clock.now, sleep=clock.sleep)
    rs.start()
    assert _until(lambda: len(rs.idx()) >= held + 6)
    assert rs.idx()[:held + 6] == list(range(held + 6))  # every frame, none skipped
    t = rs.times()
    assert abs(t[held] - (held * dt + late)) <= EXACT  # the held frame is shown as soon as it is decoded
    intervals = [b - a for a, b in itertools.pairwise(t[held:held + 6])]
    assert all(abs(i - dt) <= EXACT for i in intervals), \
        f"catch-up burst after falling behind: {[round(i * 1000, 3) for i in intervals]} ms, wanted {dt * 1000:.0f}"


def test_replay_loop_wraps_without_skipping_or_repeating_a_frame(replay):
    rs = replay(n=7, dt=0.005, loop=True)
    rs.start()
    assert _until(lambda: len(rs.idx()) >= 30)
    assert rs.idx()[:30] == [i % 7 for i in range(30)]
    rs.set_loop(False)
    assert _until(lambda: rs.done)  # without loop it ends at the last frame
    assert rs.idx()[-1] == 6


def test_replay_loop_switched_on_after_the_end_then_pause_and_play_continues(replay):
    """Loop switched on after the recording ended: playback runs again, so Pause then Play continues with the next
    frame (the end-of-recording flag stayed set and Play restarted from frame 0). Every command fires on the
    playback thread at a set virtual time, so the pause lands mid-recording on every machine."""
    n, dt = 8, 0.01
    clock = _VirtualClock()
    rs = replay(n=n, dt=dt, clock=clock.now, sleep=clock.sleep)
    clock.at(0.20, lambda: rs.set_loop(True))  # the recording ended at 0.07
    clock.at(0.245, rs.pause)  # between the 3rd and 4th frame of the second pass
    clock.at(0.30, rs.resume)
    rs.start()
    assert _until(lambda: len(rs.idx()) >= n + 6)
    second = rs.idx()[n:n + 6]
    assert second[:3] == [0, 1, 2], second  # the pause came after frame 2
    assert second[3:] == [3, 4, 5], f"Play after Pause went to {second[3:]}, wanted [3, 4, 5]"


def test_replay_loop_wrap_keeps_the_frame_interval(replay):
    """At the wrap frame 0 follows the last frame after one frame interval, like every other frame (it came at the
    same instant, so the last frame was shown for 0 s at every wrap)."""
    n, dt = 5, 0.1
    clock = _VirtualClock()
    rs = replay(n=n, dt=dt, loop=True, clock=clock.now, sleep=clock.sleep)
    rs.start()
    assert _until(lambda: len(rs.idx()) >= 2 * n + 1)
    assert rs.idx()[:2 * n + 1] == [i % n for i in range(2 * n + 1)]
    intervals = [b - a for a, b in itertools.pairwise(rs.times()[:2 * n + 1])]
    assert all(abs(i - dt) <= EXACT for i in intervals), [round(i * 1000, 3) for i in intervals]


@pytest.mark.parametrize("delta, expected", [(+1, 4), (-1, 2)])
def test_replay_frame_step_passes_a_damaged_frame(replay, delta, expected):
    """A step onto a damaged frame counts it and lands on the next good frame in the direction of the step, as
    playback does (the step published nothing and every later step aimed at the same damaged frame again)."""
    rs = replay(n=7, dt=0.05)
    (rs.files[3]).write_bytes(b"not a png at all" * 4)
    rs.start()
    assert _until(lambda: len(rs.idx()) >= 1)
    rs.pause()
    start = 3 - delta
    rs.seek(start)
    assert _until(lambda: rs.idx()[-1] == start)
    n0, corrupt0 = len(rs.idx()), rs.corrupt
    rs.step_frames(delta)
    assert _until(lambda: len(rs.idx()) > n0)
    assert rs.idx()[n0:] == [expected]
    assert rs.position == expected
    assert rs.corrupt == corrupt0 + 1


def test_replay_two_steps_before_the_thread_publishes_coalesce_into_one(replay, gate):
    """step_frames bases on the last *published* position (documented): two +1 steps issued before the thread
    has published the first one are one step, never a skip; a later step starts from the new position."""
    rs = replay(n=60, dt=0.02)
    rs.start()
    assert _until(lambda: len(rs.idx()) >= 2)
    rs.pause()
    rs.seek(20)
    assert _until(lambda: rs.idx()[-1] == 20)
    gate.arm()
    rs.step_frames(1)
    assert gate.entered.wait(5)  # the thread is decoding frame 21; nothing is committed yet
    rs.step_frames(1)
    gate.release.set()
    assert _until(lambda: rs.idx()[-1] == 21)
    _stays_silent(rs, 0.2)
    assert rs.idx().count(21) == 1 and rs.idx()[-2:] == [20, 21]
    rs.step_frames(1)
    assert _until(lambda: rs.idx()[-1] == 22)
    rs.step_frames(-2)
    assert _until(lambda: rs.idx()[-1] == 20)


def test_replay_step_racing_playback_never_publishes_a_stale_frame(replay, gate):
    rs = replay(n=100, dt=0.02)
    rs.start()
    assert _until(lambda: len(rs.idx()) >= 3)
    gate.arm()
    assert gate.entered.wait(5)  # playing: the thread holds an in-flight frame decoded before the step
    n, last = len(rs.idx()), rs.idx()[-1]
    rs.step_frames(3)
    gate.release.set()
    assert _until(lambda: len(rs.idx()) > n)
    _stays_silent(rs, 0.2)
    assert rs.idx()[n:] == [last + 3]  # the in-flight frame (last + 1) was dropped, not shown after the step


def test_replay_pause_racing_playback_drops_the_in_flight_frame(replay, gate):
    rs = replay(n=100, dt=0.02)
    rs.start()
    assert _until(lambda: len(rs.idx()) >= 3)
    gate.arm()
    assert gate.entered.wait(5)
    n, last = len(rs.idx()), rs.idx()[-1]
    rs.pause()
    gate.release.set()
    _stays_silent(rs, 0.2)
    assert len(rs.idx()) == n
    rs.resume()
    assert _until(lambda: len(rs.idx()) > n)
    assert rs.idx()[n] == last + 1  # the dropped frame is shown on resume: nothing lost


def test_exhaustive_replay_refuses_transport_controls_instead_of_ignoring_them(tmp_path):
    """Lossless (back-pressured) replay is driven by the consumer; pause/seek/step/speed have no meaning there and
    must say so rather than silently do nothing."""
    rs = ReplaySource(str(_make_replay_recording(tmp_path)), exhaustive=True)
    assert rs.transport_supported is False
    for call in (rs.pause, rs.resume, rs.toggle_pause, lambda: rs.seek(3), lambda: rs.step_frames(1),
                 lambda: rs.set_speed(2.0)):
        with pytest.raises(RuntimeError, match="exhaustive"):
            call()
    rs.set_loop(True)  # looping does work in this mode
    assert rs.loop is True
    other = tmp_path / "second"
    other.mkdir()
    assert ReplaySource(str(_make_replay_recording(other))).transport_supported is True


def test_replay_total_frames(tmp_path):
    d = _make_replay_recording(tmp_path, n=7)
    assert ReplaySource(str(d)).total_frames == 7


# ------------------------------------------------------------------------------------------------ stage -> frames -> height map
class _RenderedStageSource(FrameSource):
    """A camera-like source (no simulator truth of its own): it renders the specimen at whatever Z its stage is
    at and publishes the bare frame, so the only Z label a frame can get is the attached stage's readout."""

    def __init__(self, sim, stage):
        super().__init__()
        self.sim = sim
        self.stage = stage
        self.stage_driver = stage

    def _run(self):
        while self._running:
            self.sim.focus_z_um = self.stage.pose().z_um
            bgr, _ = self.sim.render()
            self._publish(bgr)
            time.sleep(0.04)


def _reference_height(sim, h):
    """Simulator relief resampled onto the reconstruction grid (um), and the valid central crop."""
    _, gt = sim.truth_patch()
    g = cv2.resize(gt, (h.shape[1], h.shape[0]), interpolation=cv2.INTER_AREA)
    c = (slice(16, -16), slice(16, -16))
    return g[c], h[c]


def _check_height_matches_relief(h, sim):
    g, hh = _reference_height(sim, h)
    ok = np.isfinite(hh)
    # A stage that dwells at each position delivers several frames per z. They used to leave 8-30 % valid pixels (the
    # run-to-run spread was blamed on timing and the floor lowered to 0.2); zstack.reconstruct now keeps one frame per
    # position and the GUI sweep gives 0.93 every time. r and slope below are the accuracy criteria.
    assert ok.mean() > 0.8, f"valid pixels {ok.mean():.2f}"
    r = float(np.corrcoef(g[ok], hh[ok])[0, 1])
    slope = float(np.polyfit(g[ok], hh[ok], 1)[0])
    assert r >= 0.95, f"Pearson r {r:.3f}"
    assert abs(slope - 1.0) <= 0.10, f"height slope {slope:.3f}"


def test_engine_stage_z_labels_a_non_simulated_source_and_reconstructs_in_um():
    """Real-camera path: frames carry the attached stage's Z (um), the capture is NOT flagged simulated, and the
    sweep reconstructed with those labels reproduces the specimen relief."""
    obj = objectives.default_set().objectives[1]
    sim = SpecimenSimulator(3, obj, 320, 180)
    stage = SimulatedStageDriver()
    lo, hi = SimulatorSource(3, obj, 320, 180).relief_range_um()
    zs = [float(z) for z in np.linspace(lo, hi, 36)]
    stage.move_to(z_um=hi)
    src = _RenderedStageSource(sim, stage)
    caps: list = []
    eng = LiveEngine(CalibrationStore(None), obj)
    eng.on_sweep = caps.append
    eng.start()
    eng.set_source(src)
    src.start()
    try:
        poses = capture_z_sweep(stage, src, eng, zs, settle_s=5.0)
        t0 = time.time()
        while not caps and time.time() - t0 < 10:
            time.sleep(0.02)
    finally:
        src.stop()
        eng.stop()
    assert [p.z_um for p in poses] == zs
    assert len(caps) == 1
    cap = caps[0]
    assert cap.manual is True and cap.simulated is False  # a stage measurement is not a simulation
    assert cap.z is not None and len(cap.z) == len(cap.frames)
    assert set(np.unique(cap.z)) >= set(zs)  # every commanded position was captured
    assert set(np.unique(cap.z)) <= set(zs) | {hi}  # and no other Z was ever labelled
    assert np.all(np.diff(cap.z) >= 0) and cap.z[-1] == zs[-1]  # monotonic and in the commanded direction
    res = zstack.reconstruct(cap.frames, cap.z, obj, obj.nominal_um_per_px(cap.frames[0].shape[1]), "um")
    _check_height_matches_relief(res["height"], sim)


def test_capture_z_sweep_needs_a_stage_attached_to_the_source():
    """Negative control: without the stage readout on the frames no Z label exists, so the sweep refuses."""
    obj = objectives.default_set().objectives[1]
    stage = SimulatedStageDriver()
    src = _RenderedStageSource(SpecimenSimulator(3, obj, 160, 90), stage)
    src.stage_driver = None  # the stage moves the focus, but nothing labels the frames
    eng = LiveEngine(CalibrationStore(None), obj)
    eng.start()
    eng.set_source(src)
    src.start()
    try:
        with pytest.raises(StageError, match="no frame was captured"):
            capture_z_sweep(stage, src, eng, [0.0, 1.0, 2.0], settle_s=0.5)
    finally:
        src.stop()
        eng.stop()
    assert eng.sm.override == Override.AUTO  # the capture was ended again after the failure


@pytest.mark.characterization("a failing or closed stage already left frames unlabelled; the test now sets the "
                              "motorised-sweep flag that labelling requires (tests/test_gui_regressions.py)")
def test_frames_are_unlabelled_not_invented_when_the_stage_fails(monkeypatch):
    class _Broken(SimulatedStageDriver):
        def pose(self):
            raise StageError("no status report within 2 s")

    src = FrameSource()
    src.stage_driver = _Broken()
    src.label_with_stage = True  # inside a motorised Z sweep (stage.capture_z_sweep), where frames get stage labels
    src._publish(np.zeros((4, 4, 3), np.uint8))
    assert src.latest()[3] is None
    ok = SimulatedStageDriver()
    ok.move_to(z_um=1.5)
    src.stage_driver = ok
    src._publish(np.zeros((4, 4, 3), np.uint8))
    assert src.latest()[3].focus_z_um == 1.5
    ok.close()
    src._publish(np.zeros((4, 4, 3), np.uint8))
    assert src.latest()[3] is None  # a closed stage labels nothing


# -- GUI (offscreen)
@pytest.fixture(scope="module")
def qapp(tmp_path_factory):
    QStandardPaths.setTestModeEnabled(True)
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    w = MainWindow(simulator_only=True)
    w.show()
    _pump(qapp, 20)
    w.timer.stop()
    yield w
    w.close()
    _pump(qapp, 5)


def _pump(app, n=25):
    for _ in range(n):
        app.processEvents()


def _wait(app, cond, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


def _stage_idle(w):
    return not any(j.isRunning() for j in w.jobs)


def test_gui_grbl_connect_without_pyserial_shows_a_clear_message(window, qapp, monkeypatch):
    w = window
    monkeypatch.setitem(sys.modules, "serial", None)  # pyserial not installed
    seen: list[str] = []
    real_notify = w.notify
    monkeypatch.setattr(w, "notify", lambda text, kind="info": (seen.append(text), real_notify(text, kind))[1])
    crashed: list = []
    monkeypatch.setattr(sys, "excepthook", lambda *a: crashed.append(a))
    w.cmb_stg.setCurrentText("GRBL serial port")
    w.btn_stg_connect.click()
    assert _wait(qapp, lambda: _stage_idle(w) and any("microtopos[serial]" in s for s in seen))
    assert not crashed
    assert w.stage_driver is None
    assert w.btn_stg_connect.text() == "Connect" and not w.btn_stg_zero.isEnabled()


def test_gui_grbl_stage_error_is_reported_not_raised(window, qapp, monkeypatch):
    w = window
    fake = FakeGrbl()
    fake.silent = True  # a controller that does not answer
    import microtopos.gui.main_window as mw

    monkeypatch.setattr(mw, "GrblStageDriver", lambda port: GrblStageDriver(port, serial_factory=lambda *a, **k: fake,
                                                                          timeout=0.1))
    seen: list[str] = []
    real_notify = w.notify
    monkeypatch.setattr(w, "notify", lambda text, kind="info": (seen.append(text), real_notify(text, kind))[1])
    w.cmb_stg.setCurrentText("GRBL serial port")
    w.btn_stg_connect.click()
    assert _wait(qapp, lambda: _stage_idle(w) and any("no status report" in s or "no reply" in s for s in seen))
    assert w.stage_driver is None


@pytest.mark.characterization("disconnect already closed the port; the test now waits for the disconnect job "
                               "that closes it instead of racing it (failed on a slow macOS runner)")
def test_gui_grbl_stage_connect_jog_zero_with_the_fake_controller(window, qapp, monkeypatch):
    w = window
    fake = FakeGrbl(start=(5.0, 0.0, 2.5))
    import microtopos.gui.main_window as mw

    monkeypatch.setattr(mw, "GrblStageDriver", lambda port: GrblStageDriver(port, serial_factory=lambda *a, **k: fake,
                                                                          timeout=0.3, feedrate_mm_min=6000.0))
    w.cmb_stg.setCurrentText("GRBL serial port")
    w.btn_stg_connect.click()
    assert _wait(qapp, lambda: w.stage_driver is not None and _stage_idle(w))
    assert "+5000.00" in w.lbl_stg_pose.text() and "+2500.00" in w.lbl_stg_pose.text()
    jog = {b.text(): b for b in w.stage_jog_buttons}
    jog["X +10 µm"].click()
    assert _wait(qapp, lambda: _stage_idle(w) and "X +5010.00" in w.lbl_stg_pose.text())
    assert fake.mpos == pytest.approx([5.010, 0.0, 2.5])  # the controller moved 10 um in X and nothing else
    jog["Y −10 µm"].click()
    assert _wait(qapp, lambda: _stage_idle(w) and "Y -10.00" in w.lbl_stg_pose.text())
    assert fake.mpos == pytest.approx([5.010, -0.010, 2.5])
    w.btn_stg_zero.click()
    assert _wait(qapp, lambda: _stage_idle(w) and "X +0.00" in w.lbl_stg_pose.text())  # the label follows zero()
    assert "Z +0.00" in w.lbl_stg_pose.text()
    assert w.source.stage_driver is w.stage_driver  # attached to the active source
    w.btn_stg_connect.click()  # disconnect
    assert w.stage_driver is None and w.source.stage_driver is None  # detached at once, before the port closes
    assert _wait(qapp, lambda: _stage_idle(w))  # the port is closed by the "Stage disconnect" job
    assert not fake.is_open


def test_gui_stage_z_sweep_captures_stage_z_and_reconstructs_in_um(window, qapp):
    """Connect the simulated stage, press 'Z sweep': the stage is driven through the range while the live engine
    captures it; the capture's z labels are the commanded stage Z (um) and the height map reproduces the relief."""
    w = window
    w.btn_stg_connect.click()
    assert _wait(qapp, lambda: w.stage_driver is not None and _stage_idle(w))
    assert w.source.stage_driver is w.stage_driver  # attached to the active source
    z0, z1, n = w.sp_stg_z0.value(), w.sp_stg_z1.value(), w.sp_stg_n.value()
    assert z1 > z0 and n >= 16
    commanded = np.linspace(z0, z1, n)
    assert commanded[-1] - commanded[0] > 2.0  # the default range is the specimen relief, not a token +/-5 um
    w.btn_stg_zsweep.click()
    assert _wait(qapp, lambda: w.result is not None, timeout=60.0), "no height map was reconstructed"
    cap = w.last_cap
    assert cap.manual is True and cap.simulated is True
    assert cap.z is not None and len(cap.z) == len(cap.frames) >= n
    uz = np.unique(cap.z)
    assert set(np.round(commanded, 9)) <= set(np.round(uz, 9))  # every commanded position captured
    assert set(np.round(uz, 9)) <= set(np.round(commanded, 9))  # and nothing else (pre-roll sits at the first Z)
    assert np.all(np.diff(cap.z) >= 0)  # monotonic
    assert cap.z[0] == pytest.approx(z0) and cap.z[-1] == pytest.approx(z1)  # sign: ascending, as commanded
    assert w.result["z_unit"] == "um" and w.result["z_status"] == "SIMULATED"
    _check_height_matches_relief(w.result["height"], w.sim_source.sim)
    assert w.stage_driver.pose().z_um == pytest.approx(z1)  # the stage ends where the sweep ended


def test_gui_z_sweep_cancelled_before_the_first_position_says_so(window, qapp, monkeypatch):
    """A sweep that returns no stage positions (cancelled at once) is reported, not indexed into."""
    w = window
    import microtopos.gui.main_window as mw

    w.btn_stg_connect.click()
    assert _wait(qapp, lambda: w.stage_driver is not None and _stage_idle(w))
    monkeypatch.setattr(mw, "capture_z_sweep", lambda *a, **k: [])
    seen: list[str] = []
    real_notify = w.notify
    monkeypatch.setattr(w, "notify", lambda text, kind="info": (seen.append(text), real_notify(text, kind))[1])
    crashed: list = []
    monkeypatch.setattr(sys, "excepthook", lambda *a: crashed.append(a))
    w.btn_stg_zsweep.click()
    assert _wait(qapp, lambda: _stage_idle(w) and any("cancelled before the first stage position" in s for s in seen))
    assert not crashed
    assert w.btn_stg_zsweep.text() == "Z sweep"


def test_gui_closing_the_window_closes_the_stage_port(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    import microtopos.gui.main_window as mw

    fake = FakeGrbl()
    monkeypatch.setattr(mw, "GrblStageDriver", lambda port: GrblStageDriver(port, serial_factory=lambda *a, **k: fake,
                                                                          timeout=0.3, feedrate_mm_min=6000.0))
    w = MainWindow(simulator_only=True)
    w.show()
    _pump(qapp, 20)
    w.timer.stop()
    w.cmb_stg.setCurrentText("GRBL serial port")
    w.btn_stg_connect.click()
    assert _wait(qapp, lambda: w.stage_driver is not None and _stage_idle(w))
    assert fake.is_open
    w.close()
    _pump(qapp, 5)
    assert not fake.is_open and w.stage_driver is None


def _open_replay_window(qapp, tmp_path, monkeypatch, exhaustive):
    import microtopos.gui.main_window as mw

    class _Replay(ReplaySource):
        def __init__(self, folder):
            super().__init__(folder, exhaustive=exhaustive)

    monkeypatch.setattr(mw, "ReplaySource", _Replay)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    w = MainWindow(simulator_only=True, replay=str(_make_replay_recording(tmp_path, n=6)))
    w.show()
    _pump(qapp, 20)
    return w


@pytest.mark.parametrize("exhaustive", [False, True])
def test_gui_replay_transport_controls_follow_what_the_source_supports(qapp, tmp_path, monkeypatch, exhaustive):
    w = _open_replay_window(qapp, tmp_path, monkeypatch, exhaustive)
    try:
        assert w.replay_widget.isVisibleTo(w)
        controls = (w.btn_replay_pause, w.btn_replay_step_b, w.btn_replay_step_f, w.replay_seek, w.cmb_replay_speed)
        assert all(c.isEnabled() is (not exhaustive) for c in controls)
        assert w.chk_replay_loop.isEnabled()  # looping works in both modes
    finally:
        w.close()
        _pump(qapp, 5)
