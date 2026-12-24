"""The picture for looking at (display.py, the Live tab's View list, display copies of saved images), and that the
measurement does not notice it."""

import json
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QPoint, QPointF, QStandardPaths
from PySide6.QtWidgets import QApplication

from microtopos import export, stills, zstack
from microtopos.calibration import CalibrationStore
from microtopos.camera import FrameSource
from microtopos.display import finish_picture, picture_look, product_look
from microtopos.gui.main_window import VIEW_MEASURED, VIEW_PICTURE, VIEW_RAW, MainWindow
from microtopos.kinematics import Override
from microtopos.live import LiveEngine
from microtopos.objectives import resolve
from microtopos.simulator import SpecimenSimulator
from microtopos.stacking import stack_frames

BLACK = 11.0
LAMP = np.array([0.82, 1.0, 0.74])  # B, G, R seen for a grey specimen: the green cast of the ToupTek's raw frames


def _grey_specimen(peak=150.0, h=120, w=160, seed=1):
    """Reflectance 0..1 of a neutral specimen (a tenth of the area near black, as in a real field) and its frame from
    a linear camera with a pedestal, B G R uint8."""
    r = np.random.default_rng(seed)
    refl = np.sort(r.beta(1.2, 2.0, h * w)).reshape(h, w).astype(np.float64)
    refl[:h // 10] = 0.0
    refl /= refl.max()
    return refl, np.clip(BLACK + refl[..., None] * LAMP * peak + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ the finishing itself
def test_a_grey_specimen_from_a_linear_camera_comes_out_grey_and_on_the_curve():
    refl, bgr = _grey_specimen()
    before = bgr.copy()
    look = picture_look(bgr, balanced=False, linear=True)
    assert np.array(look.gains) == pytest.approx(1 / LAMP, rel=0.02)
    out = finish_picture(bgr, look).astype(np.float64)
    np.testing.assert_array_equal(bgr, before)
    mid = (refl > 0.1) & (refl < 0.9)
    white = np.percentile(refl, 99.7)
    expected = 255.0 * (refl[mid] / white) ** 0.6
    for c in range(3):
        assert np.abs(out[mid][:, c] - expected).max() < 5.0, c  # DN of 255; the input's rounding alone gives 2-3


def test_clipped_highlights_do_not_leave_the_picture_green():
    """In the razor-blade recordings the edge is clipped: scaling each channel to its own bright percentile then
    changes nothing, and the picture stayed green."""
    refl, bgr = _grey_specimen(peak=90.0)
    bgr[-6:] = 255
    out = finish_picture(bgr, picture_look(bgr, balanced=False, linear=True)).astype(np.float64)
    m = out[(refl > 0.2) & (refl < 0.6)].mean(axis=0)
    assert m[0] == pytest.approx(m[1], rel=0.03) and m[2] == pytest.approx(m[1], rel=0.03)


def test_an_encoded_camera_gets_no_second_curve():
    refl, bgr = _grey_specimen()
    look = picture_look(bgr, balanced=False, linear=False)
    out = finish_picture(bgr, look)[..., 1].astype(np.float64)
    mid = (refl > 0.1) & (refl < 0.9)
    assert np.abs(out[mid] - 255.0 * refl[mid] / np.percentile(refl, 99.7)).max() < 4.0
    assert "curve" not in look.describe() and "x^0.6" in picture_look(bgr, balanced=False, linear=True).describe()


def test_the_users_balance_is_not_balanced_again():
    _, bgr = _grey_specimen()
    look = picture_look(bgr, balanced=True, linear=False)
    out = finish_picture(bgr, look).astype(np.float64)
    m = out[60:100].mean(axis=(0, 1))  # R, G, B
    assert m[0] / m[1] == pytest.approx(LAMP[2], rel=0.02) and m[2] / m[1] == pytest.approx(LAMP[0], rel=0.02)
    assert "your white balance" in look.describe() and "automatic" not in look.describe()


def test_a_covered_lens_stays_dark():
    noise = np.random.default_rng(0).normal(11, 0.7, (120, 160, 3)).round().astype(np.uint8)
    out = finish_picture(noise, picture_look(noise, balanced=False, linear=False))
    assert out.max() < 60  # 3 DN of noise is not spread over the whole range


# ------------------------------------------------------------------------------------------------ the measurement
def _sweep_run(colour_view: bool):
    sim = SpecimenSimulator(4, resolve("10x / 0.25"), 160, 120)
    eng = LiveEngine(CalibrationStore(None), resolve("10x / 0.25"))
    eng.colour_view = colour_view
    eng.sync_callbacks = True
    caps, previews, pictures = [], [], []
    eng.on_sweep = caps.append
    k = 0
    for override, zs in ((Override.AUTO, [0.0] * 10), (Override.Z, sim.sweep_trajectory(n_frames=24))):
        eng.sm.override = override
        for z in zs:
            sim.focus_z_um = float(z)
            bgr, truth = sim.render()
            sent = bgr.copy()
            k += 1
            eng.process_frame(bgr, k * 0.04, k, truth=truth)
            np.testing.assert_array_equal(bgr, sent)  # a recording and the next consumer see the camera's frame
            s = eng.snapshot()
            previews.append((s.preview, s.state, s.brenner_hist, s.raw_p995, s.saturation))
            pictures.append(None if s.colour is None else (s.colour.camera_bgr, s.colour.picture_bgr))
        if override is Override.AUTO:
            still = eng.dwell_still()
    kept_in_colour = sum(item[5] is not None for item in eng._preroll)  # (frame, z, tiles, seq, time, colour)
    eng.flush()
    return caps, previews, pictures, still, kept_in_colour


def test_heights_focus_and_stacks_are_bit_identical_with_and_without_the_picture():
    on, seen_on, pics_on, still_on, kept_in_colour = _sweep_run(True)
    off, seen_off, pics_off, still_off, _ = _sweep_run(False)
    assert all(p is not None and p[1].shape == (120, 160, 3) for p in pics_on)  # the picture path really ran ...
    assert all(p is None for p in pics_off)  # ... in one of the two only
    for (p, *rest), (q, *rest_off) in zip(seen_on, seen_off, strict=True):
        np.testing.assert_array_equal(p, q)
        assert rest == rest_off
    assert len(on) == len(off) == 1
    a, b = on[0], off[0]
    assert a.color_frames is None and b.color_frames is None and kept_in_colour == 0  # sweeps are not kept in colour for the picture's sake
    assert a.seqs == b.seqs and len(a.frames) >= 20
    for x, y in zip(a.frames, b.frames, strict=True):
        np.testing.assert_array_equal(x, y)
    st, sim_um = zstack.ZSettings(workers=1), SpecimenSimulator(4, resolve("10x / 0.25"), 160, 120).um_per_px
    ra, rb = (zstack.reconstruct(c.frames, c.z, resolve("10x / 0.25"), sim_um, "um", settings=st) for c in (a, b))
    assert np.isfinite(ra["height"]).mean() > 0.3
    for key in ("height", "height_raw", "confidence", "edf"):
        np.testing.assert_array_equal(ra[key], rb[key])
    # still images: in colour now, with the same luma
    pa, pb = stills.prepare(still_on), stills.prepare(still_off)
    assert pa["colour"] is not None and pb["colour"] is None
    sa, sb = stack_frames(pa["frames"], colour=pa["colour"]), stack_frames(pb["frames"], colour=pb["colour"])
    np.testing.assert_array_equal(sa["image"], sb["image"])
    assert sa["colour"].shape == (*sa["image"].shape, 3)


def test_the_still_picture_is_averaged_and_the_raw_one_is_not():
    sim = SpecimenSimulator(4, resolve("10x / 0.25"), 160, 120)
    eng = LiveEngine(CalibrationStore(None), resolve("10x / 0.25"))
    eng.colour_view = True
    rng = np.random.default_rng(3)
    clean = sim.render(tremor=False, noise=False)[0]
    for k in range(1, 9):
        frame = np.clip(clean + rng.normal(0, 4, clean.shape) + 0.5, 0, 255).astype(np.uint8)
        eng.process_frame(frame, k * 0.04, k)
    s = eng.snapshot()
    np.testing.assert_array_equal(s.colour.camera_bgr, frame)

    def noise(img):
        return float(np.std((img.astype(np.float64) - clean)[10:-10, 10:-10]))

    assert noise(s.colour.picture_bgr) < 0.5 * noise(frame)  # 8 frames: 0.35


def test_a_trembling_view_is_averaged_on_the_newest_position():
    clean = SpecimenSimulator(4, resolve("10x / 0.25"), 160, 120).render(tremor=False, noise=False)[0]
    eng = LiveEngine(CalibrationStore(None), resolve("10x / 0.25"))
    eng.colour_view = True
    eng.sm.override = Override.PAUSE  # still, whatever the motion detector makes of whole pixels on so small a frame
    frames = [np.roll(clean, (k % 2, k % 3), axis=(0, 1)) for k in range(9)]  # whole pixels, so the truth is exact
    for k, f in enumerate(frames, 1):
        eng.process_frame(f, k * 0.04, k)
    c = eng.snapshot().colour
    assert len(c._frames) == 8  # the average did not restart: all eight positions are in it
    inner = (slice(10, -10), slice(10, -10))

    def rms(img):
        return float(np.sqrt(np.mean((img.astype(np.float64) - frames[-1])[inner] ** 2)))

    assert rms(c.picture_bgr) < 0.15 * rms(np.mean(np.stack(frames[1:]).astype(np.float64), axis=0))


def test_sixteen_bit_still_frames_keep_their_scale():
    from microtopos.live import DwellStill

    _, bgr = _grey_specimen()
    luma = [np.full(bgr.shape[:2], 80, np.uint8)] * 8
    still = DwellStill(luma, None, [bgr.astype(np.uint16) * 257] * 8, None, False, None, None, None, color_mode=True)
    assert np.abs(stills.prepare(still)["colour"][0] - bgr).max() < 0.01


# ------------------------------------------------------------------------------------------------ the window
class _GreenCamera(FrameSource):
    """A raw-Bayer camera (by its read-back, a simulated one) that sends one still frame of a grey specimen."""

    def __init__(self, bgr):
        super().__init__()
        self.readback = {"fourcc": "Bayer 8-bit"}
        self.bgr = bgr

    def _run(self):
        while self._running:
            self._publish(self.bgr.copy())
            time.sleep(0.03)


@pytest.fixture(scope="module")
def qapp():
    QStandardPaths.setTestModeEnabled(True)
    app = QApplication.instance() or QApplication([])
    pg.setConfigOptions(imageAxisOrder="row-major")
    yield app


def _pump(app, cond, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.02)
        if cond():
            return
    raise AssertionError("condition not reached")


def _window(app, tmp_path, monkeypatch, bgr):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    w = MainWindow(simulator_only=True)
    w.notify = lambda *a, **k: None
    cam = _GreenCamera(bgr)
    w.engine.set_source(None)
    w.source.stop()
    w.sim_source, w.source = None, cam
    cam.start()
    w.engine.set_source(cam)
    w.show()
    _pump(app, lambda: (c := w.engine.snapshot().colour) is not None and np.array_equal(c.camera_bgr, bgr))
    return w


def _tick(w, n=1):
    for _ in range(n):
        w._tick()


def _spread(rgb):
    m = rgb.reshape(-1, 3).astype(np.float64).mean(axis=0)
    return float((m.max() - m.min()) / m.max())


def test_live_opens_on_a_balanced_colour_picture_with_raw_one_choice_away(qapp, tmp_path, monkeypatch):
    _, bgr = _grey_specimen()
    w = _window(qapp, tmp_path, monkeypatch, bgr)
    try:
        assert w.cmb_view.isVisible() and w.cmb_view.currentIndex() == VIEW_PICTURE  # not inside Preview options
        _tick(w, 30)  # the look changes gradually from the simulator's frames
        shown = w.p_live.data
        assert shown.shape == bgr.shape and shown.dtype == np.uint8
        assert _spread(shown) < 0.03 and _spread(bgr) > 0.2
        assert np.median(shown) > 1.5 * np.median(bgr)  # brighter
        assert "display only: automatic white balance (a guess), x^0.6" in w.lbl_live.text()
        assert "can be wrong on a coloured specimen" in w.lbl_live.toolTip()
        assert w.btn_wb.text() == "White balance: automatic"
        # the cursor still reads the camera's values
        y, x = 70, 40
        w.p_live._moved(w.p_live.group.mapToScene(QPointF((x + 0.5) * w.p_live.um_per_px,
                                                         (y + 0.5) * w.p_live.um_per_px)))
        b, g, r = bgr[y, x]
        assert f"R {r}  G {g}  B {b} DN" in w.p_live.readout.toPlainText()

        w.cmb_view.setCurrentIndex(VIEW_RAW)
        _tick(w)
        np.testing.assert_array_equal(w.p_live.data, bgr[..., ::-1])
        assert "white balance" not in w.lbl_live.text()

        w.cmb_view.setCurrentIndex(VIEW_MEASURED)
        _tick(w)
        np.testing.assert_array_equal(w.p_live.data, w.engine.snapshot().preview)
        assert np.abs(w.p_live.data - bgr[..., 1]).max() < 0.01  # a raw Bayer camera is measured on green
    finally:
        w.close()


def test_the_users_white_balance_replaces_the_automatic_one(qapp, tmp_path, monkeypatch):
    _, bgr = _grey_specimen()
    w = _window(qapp, tmp_path, monkeypatch, bgr)
    try:
        w.engine.wb_gains = None
        w.btn_wb.click()
        assert w.btn_wb.text() == "White balance: set"
        w.engine.wb_gains = (1.0, 1.0, 2.0)  # a balance nobody would guess: the picture must follow it
        _tick(w, 30)
        m = w.p_live.data.reshape(-1, 3).astype(np.float64).mean(axis=0)
        assert m[0] > 1.15 * m[1] and "your white balance" in w.lbl_live.text()
        w.btn_wb.customContextMenuRequested.emit(QPoint(1, 1))
        _tick(w, 30)
        assert w.btn_wb.text() == "White balance: automatic" and _spread(w.p_live.data) < 0.03
    finally:
        w.close()


def test_a_dark_image_is_still_reported_when_the_picture_is_bright(qapp, tmp_path, monkeypatch):
    _, bgr = _grey_specimen(peak=26.0)
    w = _window(qapp, tmp_path, monkeypatch, bgr)
    try:
        _tick(w, 30)
        assert np.percentile(w.p_live.data, 99) > 150  # it does not look dark any more ...
        assert "very dark image" in w.lbl_live.text()  # ... so it has to be said
        w.cmb_view.setCurrentIndex(VIEW_MEASURED)
        w.chk_stretch.setChecked(True)
        _tick(w)
        assert "very dark image" in w.lbl_live.text() and "display stretched" in w.lbl_live.text()
    finally:
        w.close()


def test_the_stack_is_shown_and_saved_with_a_display_copy(qapp, tmp_path, monkeypatch):
    _, bgr = _grey_specimen()
    w = _window(qapp, tmp_path, monkeypatch, bgr)
    try:
        _pump(qapp, lambda: len(w.engine.dwell_still().frames) >= 8)
        w._run_stack()
        _pump(qapp, lambda: w.sr_result is not None, timeout=60)
        raw = w.sr_result["colour"]
        assert np.abs(raw - bgr).max() < 1.0  # the data is the camera's
        assert _spread(w.p_edf.data) < 0.03 and "automatic white balance" in w.lbl_edf.text()
        monkeypatch.setattr(w, "_save_path", lambda *a: str(tmp_path / "s.tif"))
        w._export_still()
        side = json.loads((tmp_path / "s.json").read_text())
        assert side["files"] == ["s.tif", "s.rgb.tif", "s.display.png"]
        assert side["display_picture"]["display_processed"] is True and side["display_picture"]["exponent"] == 0.6
        np.testing.assert_array_equal(cv2.imread(str(tmp_path / "s.display.png"))[..., ::-1], w.p_edf.data)
        w.cmb_view.setCurrentIndex(VIEW_RAW)  # the All-in-focus tab follows the same choice at once
        assert _spread(w.p_edf.data) > 0.2 and "white balance" not in w.lbl_edf.text().replace("colour: ", "")
    finally:
        w.close()


# ------------------------------------------------------------------------------------------------ files
def _png_description(data: bytes) -> str:
    i = data.index(b"tEXt")
    n = int.from_bytes(data[i - 4:i], "big")
    key, text = data[i + 4:i + 4 + n].split(b"\0", 1)
    assert key == b"Description"
    return text.decode("latin-1")


def test_the_report_keeps_the_raw_colour_image_and_marks_the_display_copy(tmp_path):
    _, bgr = _grey_specimen()
    r = {"edf": bgr[..., 1].astype(np.float32), "edf_rgb": bgr[..., ::-1].copy(), "height": np.zeros((60, 80)),
         "um_per_px": 0.5, "z_unit": "um", "focus_channel": "green", "white_balance": None}
    export.write_report_bundle(tmp_path, r, {})
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / "edf_rgb.png")), bgr)
    assert b"tEXt" not in (tmp_path / "edf_rgb.png").read_bytes()
    data = (tmp_path / "edf_rgb_display.png").read_bytes()
    assert _png_description(data).startswith("Display-processed, not camera values: automatic white balance")
    shown = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]  # libpng checks the chunk's CRC
    np.testing.assert_array_equal(shown, finish_picture(bgr, product_look(r, bgr)))
    assert _spread(shown) < 0.03
    meta = json.loads((tmp_path / "report.json").read_text())["edf_rgb_display"]
    assert meta["display_processed"] is True and meta["exponent"] == 0.6 and meta["balance"] == "automatic"
