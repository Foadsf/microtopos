"""The control socket (gui/control.py + microtopos-ctl): a script drives a real window through a real local socket."""

from __future__ import annotations

import os
import threading
import time

import pyqtgraph as pg
import pytest
from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QApplication

from microtopos import ctl
from microtopos.gui.control import ControlServer
from microtopos.gui.main_window import MainWindow


@pytest.fixture(scope="module")
def qapp():
    QStandardPaths.setTestModeEnabled(True)
    app = QApplication.instance() or QApplication([])
    pg.setConfigOptions(imageAxisOrder="row-major")
    yield app


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "run"))
    w = MainWindow(simulator_only=True)
    w.control = ControlServer(w)
    assert w.control.start()
    w.show()
    for _ in range(20):
        qapp.processEvents()
    yield w
    w.close()
    qapp.processEvents()


def _ask(qapp, req: dict, timeout=20.0) -> dict:
    """Send `req` from another thread (as microtopos-ctl would, from another process) while the GUI loop runs."""
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", ctl.request(req, timeout=timeout)))
    t.start()
    t0 = time.time()
    while t.is_alive() and time.time() - t0 < timeout:
        qapp.processEvents()
        time.sleep(0.005)
    t.join(1)
    assert "r" in out, "no reply"
    return out["r"]


def test_status_and_refusals_over_the_socket(window, qapp):
    pointer = ctl.runtime_dir() / "control-latest"
    assert pointer.read_text().strip() == window.control.name and window.control.server.isListening()
    assert os.name == "nt" or os.path.exists(window.control.name)  # a socket file on POSIX, a named pipe on Windows
    r = _ask(qapp, {"cmd": "status"})
    assert r["ok"] and r["result"]["objective"] == window.obj.name and r["result"]["tab"] == "Live"
    assert r["result"]["recording"] is False and "keyframes" in r["result"]["mosaic"]
    bad = _ask(qapp, {"cmd": "format-disk"})
    assert not bad["ok"] and "unknown command 'format-disk'" in bad["error"] and "status" in bad["error"]
    assert not _ask(qapp, {"cmd": "press", "text": "No such button"})["ok"]
    assert not _ask(qapp, {"cmd": "record", "on": True})["ok"]  # the simulator has no raw stream to record


def test_objective_and_tab_commit_where_accessibility_could_not(window, qapp):
    """Over AT-SPI a QComboBox choice is selected but never committed (measured 2026-11-14); here it is."""
    other = next(window.cmb_obj.itemText(i) for i in range(window.cmb_obj.count())
                 if window.cmb_obj.itemText(i) != window.obj.name)
    r = _ask(qapp, {"cmd": "objective", "name": other})
    assert r["ok"] and window.obj.name == other and window.engine.objective.name == other
    r = _ask(qapp, {"cmd": "tab", "name": "Mosaic"})
    assert r["ok"] and window.tabs.tabText(window.tabs.currentIndex()) == "Mosaic"
    assert not _ask(qapp, {"cmd": "tab", "name": "Nowhere"})["ok"]


def test_press_reaches_a_button_on_a_hidden_tab_and_messages_are_reported(window, qapp):
    """Reset mosaic sits on the Mosaic tab; the Live tab is shown. The press acts, and status repeats what the user
    was told."""
    assert window.tabs.tabText(window.tabs.currentIndex()) == "Live"
    gen = window.engine.mosaic_generation
    r = _ask(qapp, {"cmd": "press", "text": "Reset mosaic"})
    assert r["ok"] and window.engine.mosaic_generation == gen + 1  # restarted (the live simulator refills it)
    st = _ask(qapp, {"cmd": "status"})["result"]
    assert st["recent_messages"][-1].endswith("info: Mosaic cleared.")


def test_screenshot_renders_the_window(window, qapp, tmp_path):
    p = tmp_path / "w.png"
    r = _ask(qapp, {"cmd": "screenshot", "path": str(p)})
    assert r["ok"] and p.stat().st_size > 1000 and p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_screenshot_refuses_an_existing_file(window, qapp, tmp_path):
    """AP-2: a screenshot must never silently overwrite an existing file."""
    p = tmp_path / "w.png"
    p.write_bytes(b"keep me")
    r = _ask(qapp, {"cmd": "screenshot", "path": str(p)})
    assert not r["ok"] and "exists" in r["error"]
    assert p.read_bytes() == b"keep me"


def test_export_refuses_an_existing_mask_or_sidecar(window, qapp, tmp_path):
    """AP-2: export refuses when the derived mask/sidecar already exists, and writes nothing at all."""
    import numpy as np

    window.result = {"label": "#1", "sl_surface": np.zeros((4, 4)), "um_per_px": 1.0, "z_unit": "um",
                     "objective": "10x / 0.25", "z_status": "NOMINAL"}
    p = tmp_path / "h.gsf"
    (tmp_path / "h.mask.png").write_bytes(b"keep me")
    r = _ask(qapp, {"cmd": "export", "fmt": "gsf", "path": str(p)})
    assert not r["ok"] and "exists" in r["error"]
    assert not p.exists() and (tmp_path / "h.mask.png").read_bytes() == b"keep me"
    (tmp_path / "h.mask.png").unlink()
    (tmp_path / "h.json").write_text("keep me", encoding="utf-8")
    r = _ask(qapp, {"cmd": "export", "fmt": "gsf", "path": str(p)})
    assert not r["ok"] and "exists" in r["error"]
    assert not p.exists() and (tmp_path / "h.json").read_text(encoding="utf-8") == "keep me"


def test_export_tiff_over_the_socket_writes_the_height_map(window, qapp, tmp_path):
    """`microtopos-ctl export tiff` (the name the socket offers) writes the selected map as 32-bit float, values and
    invalid pixels (NaN) as they are."""
    import numpy as np
    import tifffile

    h = np.arange(12, dtype=np.float32).reshape(3, 4) * 1.5 - 4.0
    h[1, 2] = np.nan
    window.result = {"label": "#1", "sl_surface": h, "um_per_px": 0.5, "z_unit": "um",
                     "objective": "10x / 0.25", "z_status": "NOMINAL"}
    p = tmp_path / "h.tif"
    r = _ask(qapp, {"cmd": "export", "fmt": "tiff", "path": str(p)})
    assert r["ok"], r
    np.testing.assert_array_equal(tifffile.imread(p), h)


def test_stepped_settings_over_the_socket(window, qapp):
    """Stepped sweeps, divisions and a typed knob scale are set and read back; a typed scale is an ESTIMATE."""
    r = _ask(qapp, {"cmd": "stepped", "on": True, "divisions": 3, "knob_um": 9.5})
    assert r["ok"], r
    res = r["result"]
    assert res["stepped"] and res["divisions"] == 3 and res["knob_um_per_div"] == 9.5
    assert res["knob_status"] == "ESTIMATED" and window.chk_stepped.isChecked()
    assert "Step 28.5 µm" in res["knob_label"]
    r = _ask(qapp, {"cmd": "stepped", "travel_mm": 0.305})
    assert r["ok"] and r["result"]["dial_travel_mm"] == pytest.approx(0.305)
    assert window.sp_travel.value() == pytest.approx(0.305)
    assert not _ask(qapp, {"cmd": "stepped", "travel_mm": -1})["ok"]
    assert not _ask(qapp, {"cmd": "stepped", "divisions": 0})["ok"]
    assert not _ask(qapp, {"cmd": "calibrate-knob", "reference_um": 100})["ok"]  # no stepped result selected


def test_frames_per_stop_is_set_in_the_gui_and_by_microtopos_ctl(window, qapp, capsys):
    """'Frames per stop' (Z scale section) and `microtopos-ctl stepped --frames-per-stop N` set how many frames the
    engine averages into each stop marked with Enter; out-of-range values are refused and change nothing."""
    window.sp_stop_frames.setValue(12)
    assert window.engine.stop_frames == 12
    code = {}

    def run(argv):
        try:
            ctl.main(argv)
        except SystemExit as e:
            code["c"] = e.code

    t = threading.Thread(target=run, args=(["stepped", "--frames-per-stop", "5"],))
    t.start()
    t0 = time.time()
    while t.is_alive() and time.time() - t0 < 20:
        qapp.processEvents()
        time.sleep(0.005)
    t.join(1)
    assert code["c"] == 0, capsys.readouterr().err
    assert '"frames_per_stop": 5' in capsys.readouterr().out
    assert window.engine.stop_frames == 5 and window.sp_stop_frames.value() == 5
    assert not _ask(qapp, {"cmd": "stepped", "frames_per_stop": 0})["ok"]
    assert window.engine.stop_frames == 5


def test_status_reports_the_selected_results_warnings_and_z_scale(window, qapp):
    """What the Report tab lists, and how z was scaled (stepped: the pauses found), without a screenshot."""
    window.result = {"label": "#7", "warnings": ["Stepped sweep: 9 pauses found in 60 frames, taken as 7.67 µm apart"],
                     "z_mode": "stepped", "z_status": "CALIBRATED", "z_step_um": 7.67, "frames_in": 60,
                     "stepped_pauses": [[6 * k, 6 * k + 4] for k in range(9)]}
    r = _ask(qapp, {"cmd": "status"})["result"]
    assert r["result_warnings"] == window.result["warnings"]
    assert r["result_z"] == {"z_mode": "stepped", "z_status": "CALIBRATED", "z_step_um": 7.67, "frames_in": 60,
                             "pauses": 9}


@pytest.mark.characterization("POSIX AF_UNIX already had socket.settimeout on main; this exercises live QLocalServer "
                              "timeout end to end including Windows named-pipe CancelIoEx")
def test_ctl_request_times_out_cleanly_against_a_silent_server(qapp, tmp_path, monkeypatch):
    """A server that accepts a connection and never replies must time out cleanly without hanging on pipe close."""
    import tempfile
    from pathlib import Path

    from PySide6.QtNetwork import QLocalServer

    # Create a short socket directory before redirecting TMPDIR to pytest's long tmp_path (macOS sun_path <= 104 B).
    with tempfile.TemporaryDirectory(prefix="mt-") as sock_dir:
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
        monkeypatch.setenv("TMPDIR", str(tmp_path))
        srv = QLocalServer()
        name = f"microtopos-silent-{os.getpid()}" if os.name == "nt" else str(Path(sock_dir) / "s.sock")
        QLocalServer.removeServer(name)
        assert srv.listen(name), srv.errorString()
        conns = []
        srv.newConnection.connect(lambda: conns.append(srv.nextPendingConnection()))
        d = ctl.runtime_dir()
        d.mkdir(parents=True, exist_ok=True)
        (d / "control-latest").write_text(name, encoding="utf-8")
        err = {}

        def _run():
            try:
                ctl.request({"cmd": "status"}, timeout=0.3)
            except OSError as e:
                err["e"] = e

        t0 = time.perf_counter()
        th = threading.Thread(target=_run, daemon=True)
        th.start()
        while th.is_alive() and time.perf_counter() - t0 < 2.0:
            qapp.processEvents()
            time.sleep(0.01)
        elapsed = time.perf_counter() - t0
        for c in conns:
            c.disconnectFromServer()
        srv.close()
        th.join(1.0)
        assert not th.is_alive() and elapsed < 1.5, f"ctl.request hung for {elapsed:.2f} s"
        assert isinstance(err.get("e"), TimeoutError)
