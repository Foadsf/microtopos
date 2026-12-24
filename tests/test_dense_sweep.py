"""Long Z captures from a camera that delivers JPEG keep every frame (live.KeptJpeg), within a fixed amount of memory,
and the reconstruction of so dense a sweep finds what it found on the thinned one, with less noise in the heights.

The frames come from a defocus model written here, not from the simulator the package ships with. Every frame is given
to the engine one by one (or through the exhaustive replay, which waits for the engine), so nothing depends on how fast
the machine is."""

from __future__ import annotations

import functools
import json

import cv2
import numpy as np
import pytest

from microtopos import batch, live, sff, zstack
from microtopos.calibration import CalibrationStore, RadiometricCorrector
from microtopos.camera import ReplaySource
from microtopos.kinematics import Override
from microtopos.objectives import resolve
from microtopos.registration import register_sweep
from microtopos.selftest import BUILTIN

OBJECTIVE = "10x / 0.25"
SHAPE = (120, 160)
HEIGHTS = np.repeat(np.linspace(-1.5, 1.5, SHAPE[1])[None], SHAPE[0], axis=0)  # a ramp, in units of the sweep below


@functools.cache
def _bank():
    r = np.random.default_rng(3)
    tex = cv2.GaussianBlur(r.normal(0, 1, SHAPE).astype(np.float32), (0, 0), 1.0)
    tex = 120 + 40 * tex / tex.std()
    sigmas = np.linspace(0.3, 6.0, 40)
    return sigmas, np.stack([cv2.GaussianBlur(tex, (0, 0), float(s)) for s in sigmas])


def _view(z: float, heights=HEIGHTS) -> np.ndarray:
    """The noiseless grey image with the focal plane at z: each pixel blurred in proportion to its distance from it."""
    sigmas, bank = _bank()
    s = np.clip(0.3 + 1.6 * np.abs(z - heights), sigmas[0], sigmas[-1])
    f = (s - sigmas[0]) / (sigmas[1] - sigmas[0])
    i = np.minimum(f.astype(int), len(sigmas) - 2)
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
    return bank[i, yy, xx] * (1 - (f - i)) + bank[i + 1, yy, xx] * (f - i)


def _frames(zs, noise: float, seed: int = 0, heights=HEIGHTS) -> list[np.ndarray]:
    r = np.random.default_rng(seed)
    return [np.clip(_view(z, heights) + r.normal(0, noise, SHAPE) + 0.5, 0, 255).astype(np.uint8) for z in zs]


def _jpeg(grey: np.ndarray, quality: int = 95) -> bytes:
    colour = np.dstack([0.8 * grey, grey, 0.9 * grey]).astype(np.uint8)  # three different channels
    return cv2.imencode(".jpg", colour, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def _bgr(data: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def _engine():
    eng = live.LiveEngine(CalibrationStore(None), resolve(OBJECTIVE, objset=BUILTIN))
    eng.sync_callbacks = True
    caps = []
    eng.on_sweep = caps.append
    eng.sm.override = Override.Z
    return eng, caps


def _finish(eng, caps, jpegs):
    eng.sm.override = Override.AUTO
    n = len(jpegs)
    eng.process_frame(_bgr(jpegs[-1]), n * 0.16, n + 1, jpeg=jpegs[-1])
    assert len(caps) == 1
    return caps[0]


def test_a_long_capture_keeps_every_frame_as_it_was_measured():
    """300 frames, with the gamma setting and the white balance changed on the way: all are there afterwards, each with
    the grey and colour pixels of the settings it was captured with (written out here from the definitions)."""
    eng, caps = _engine()
    eng.color_mode = True
    jpegs = [_jpeg(f) for f in _frames(np.linspace(-3, 3, 300), 2.0)]
    gains = (1.2, 1.0, 0.7)
    for i, j in enumerate(jpegs):
        eng.linearize = i >= 100
        eng.wb_gains = gains if i >= 200 else None
        eng.process_frame(_bgr(j), i * 0.16, i + 1, jpeg=j)
    cap = _finish(eng, caps, jpegs)
    assert cap.seqs == list(range(1, 301)) and len(cap.frames) == len(cap.color_frames) == 300
    for i in (0, 99, 100, 199, 200, 299):
        bgr = _bgr(jpegs[i])
        if i < 100:
            y = bgr.astype(float) @ [0.114, 0.587, 0.299]
        else:
            y = 255 * (bgr / 255.0) ** 2.2 @ [0.0722, 0.7152, 0.2126]
        assert np.abs(cap.frames[i].astype(float) - y).max() <= 1.01, i  # rounded once or twice
        colour = np.clip(np.floor(bgr * np.array(gains) + 0.5), 0, 255) if i >= 200 else bgr
        assert np.abs(cap.color_frames[i].astype(float) - colour).max() <= (1 if i >= 200 else 0), i


@pytest.mark.parametrize(("noisy", "n"), [(False, 1000), (True, 400)])
def test_the_frames_of_a_capture_stay_within_the_memory_limit(noisy, n):
    """The kept JPEG data never exceeds the MAX_SWEEP_FRAMES decoded frames the buffer was always allowed, not even for
    frames that hardly compress; the number of frames is limited too, and thinning keeps both ends of the sweep."""
    eng, caps = _engine()
    r = np.random.default_rng(1)
    pool = [_jpeg(r.integers(0, 255, SHAPE).astype(np.uint8), 100) if noisy else _jpeg(_view(-3 + k / 5), 40)
            for k in range(31)]
    jpegs = [pool[i * 31 // n] for i in range(n)]
    for i, j in enumerate(jpegs):
        eng.process_frame(_bgr(j), i * 0.16, i + 1, jpeg=j)
    cap = _finish(eng, caps, jpegs)
    held = sum(len(jpegs[s - 1]) for s in cap.seqs)
    assert held <= live.MAX_SWEEP_FRAMES * SHAPE[0] * SHAPE[1]
    assert cap.seqs[0] == 1 and cap.seqs[-1] >= n - 3
    gaps = np.diff(cap.seqs)  # evenly thinned, but for the gap at each place where the full buffer doubled the spacing
    assert np.sum(gaps != np.median(gaps)) <= 2, gaps
    if not noisy:
        assert live.MAX_SWEEP_JPEG_FRAMES / 2 <= len(cap.frames) <= live.MAX_SWEEP_JPEG_FRAMES


def _recording(folder, frames):
    folder.mkdir()
    entries = []
    for i, f in enumerate(frames):
        (folder / f"{i:06d}.jpg").write_bytes(_jpeg(f))
        entries.append({"file": f"{i:06d}.jpg", "seq": i + 1, "t": i * 0.16})
    (folder / "frames.json").write_text(json.dumps({"format": "microtopos-recording", "version": 2, "complete": True,
                                                    "mode": "mjpeg-raw", "frames": entries}), encoding="utf-8")
    return folder


def test_the_engine_thread_keeps_every_frame_of_a_replayed_capture(tmp_path):
    """The path the app takes: a source with the camera's JPEG files, the engine's own thread, Start and Finish."""
    import time

    src = ReplaySource(str(_recording(tmp_path / "rec", _frames(np.linspace(-3, 3, 260), 2.0))), exhaustive=True)
    eng, caps = _engine()
    eng.set_source(src)
    eng.sm.override = Override.Z
    eng.start()
    src.start()
    try:
        while not (src.done and src.consumed_seq >= 260):
            time.sleep(0.01)
    finally:
        src.stop()
        eng.stop()
    last = src.latest()
    eng.sm.override = Override.AUTO
    eng.process_frame(last[0], last[1] + 0.16, last[2] + 1)
    assert len(caps) == 1 and caps[0].seqs == list(range(1, 261))


def test_batch_analysis_keeps_the_jpeg_data_too(tmp_path, monkeypatch):
    """microtopos-batch on a recording of the camera's JPEG files: the sweep it finds is the same, frame for frame,
    when the memory limit is lowered to 40 decoded frames, because no decoded frame is held."""
    rec = _recording(tmp_path / "rec", _frames([*[-4.0] * 25, *np.linspace(-4, 4, 280), *[4.0] * 45], 1.0))
    found = []
    for limit in (live.MAX_SWEEP_FRAMES, 40):
        monkeypatch.setattr(live, "MAX_SWEEP_FRAMES", limit)
        out = batch.run_batch(rec, tmp_path / f"out{limit}", OBJECTIVE, settings=zstack.ZSettings(workers=1))
        found.append([(s["frames"], s["seq_first"], s["seq_last"]) for s in out["sweeps"] if "error" not in s])
    assert found[0] == found[1] and len(found[0]) == 1 and found[0][0][0] > 100, found


def _reconstruct(frames, pos):
    return zstack.reconstruct(frames, None, resolve(OBJECTIVE, objset=BUILTIN), 1.0, "frames", None,
                              zstack.ZSettings(workers=2), sample_pos=np.asarray(pos, float), z_sign=1)


def test_the_kept_frames_lower_the_height_noise():
    """Two captures of one 480-frame sweep that differ only in camera noise; half their height difference in variance
    is the noise of one. Reconstructed from every frame the engine kept, and from every 4th of them: noise that is
    independent from frame to frame averages down as 1 / sqrt(frames), a factor 2 (0.5 +/- 0.1)."""
    maps = {1: [], 4: []}
    for seed in (1, 2):
        eng, caps = _engine()
        jpegs = [_jpeg(f, 90) for f in _frames(np.linspace(-4, 4, 480), 3.0, seed)]
        for i, j in enumerate(jpegs):
            eng.process_frame(_bgr(j), i * 0.16, i + 1, jpeg=j)
        cap = _finish(eng, caps, jpegs)
        assert len(cap.frames) == 480
        for every, heights in maps.items():
            r = _reconstruct(cap.frames[::every], cap.seqs[::every])
            assert r["reversal_at"] is None and r["frames_used"] == 480 // every
            slope = np.polyfit(HEIGHTS[12:-12, 12:-12].ravel(), r["height_raw"][12:-12, 12:-12].ravel(), 1)[0]
            assert slope == pytest.approx(479 / 8, rel=0.05)  # source frames per unit of height
            heights.append(r["height_raw"][12:-12, 12:-12])
    noise = {k: float(np.std(a - b) / np.sqrt(2)) for k, (a, b) in maps.items()}
    assert noise[1] == pytest.approx(0.5 * noise[4], rel=0.2), noise


def test_a_dense_sweep_that_turned_back_twice_is_reconstructed_from_its_one_full_pass():
    """601 frames from focus down and out, up through focus, and back to focus. The turnarounds are looked for on every
    4th frame (on all of them neither is found); they, the pass and its heights are in frames of the whole sweep."""
    step = 13 / 600
    zs = np.concatenate([np.arange(0, -3, -step), np.arange(-3, 3.5, step), np.arange(3.5, 0, -step)])
    down, up = int(np.argmin(zs)), int(np.argmax(zs))
    r = _reconstruct(_frames(zs, 2.0), np.arange(len(zs)))
    assert len(r["reversals"]) == 2 and np.abs(np.subtract(r["reversals"], (down, up))).max() <= 4, r["reversals"]
    assert r["reversal_at"] == r["reversals"][0]
    assert any("frames {} and {}".format(*r["reversals"]) in w for w in r["warnings"]), r["warnings"]
    assert r["frames_used"] == r["reversals"][1] - r["reversals"][0] + 1  # every frame of the pass, both ends included
    slope = np.polyfit(HEIGHTS[12:-12, 12:-12].ravel(), r["height_raw"][12:-12, 12:-12].ravel(), 1)[0]
    assert slope == pytest.approx(1 / step, rel=0.05)  # source frames per unit of height


def test_each_kept_frame_is_decoded_once_for_the_depth_and_once_at_capture_resolution(monkeypatch):
    """Decoding is most of what a kept JPEG costs, so the second depth fit and the all-in-focus image share one."""
    asked = []
    bgr = live.KeptJpeg.bgr
    monkeypatch.setattr(live.KeptJpeg, "bgr", lambda kept: asked.append(kept.data) or bgr(kept))
    recipe = live.FrameRecipe("luma", False, None, RadiometricCorrector(), None)
    kept = [live.KeptJpeg(_jpeg(f), recipe) for f in _frames(np.linspace(-4, 4, 60), 1.0)]
    r = zstack.reconstruct(live.SweepFrames(kept), np.linspace(0, 60, 60), resolve(OBJECTIVE, objset=BUILTIN), 1.0,
                           "um", None, zstack.ZSettings(workers=2, proc_width=80))
    assert r["frames_used"] == 60 and r["fine_detail_share"] is not None  # the second fit ran
    assert [asked.count(k.data) for k in kept[1:]] == [2] * 59  # the first one is also asked for its size


def test_a_dense_sweep_that_does_not_fit_in_memory_is_thinned_and_says_so(monkeypatch):
    zs = np.linspace(-4, 4, 300)
    frames = _frames(zs, 2.0)
    obj = resolve(OBJECTIVE, objset=BUILTIN)
    h, w = SHAPE
    halo = zstack.strip_halo_rows("DoG band-pass", obj.focus_window_px(1.0), obj.psf_sigma_px(1.0))
    need = zstack.estimate_tiled_peak_bytes(150, h, w, 8, halo)
    assert need < zstack.estimate_tiled_peak_bytes(300, h, w, h, halo)
    monkeypatch.setattr(zstack, "available_memory_bytes", lambda: int(need / 0.8) + 1)
    r = _reconstruct(frames, range(300))
    assert r["frames_used"] == 150 and np.allclose(np.diff(r["sample_positions"]), 2)
    assert any("Too little free memory for all 300 frames" in t for t in r["warnings"])


def test_a_dense_stepped_sweep_has_the_pauses_of_the_thinned_one_averaged_over_all_their_frames():
    """12 stops of 30 frames with turns of 6. The pauses are those the same sweep has with every 2nd frame; the frames
    in between go into the averages (a pause of k thinned frames now holds 2 (k - 1) + 1)."""
    zs = []
    for k in range(12):
        if k:
            zs += list(np.linspace(-3.3 + 0.6 * (k - 1), -3.3 + 0.6 * k, 8)[1:-1])
        zs += [-3.3 + 0.6 * k] * 30
    eng, caps = _engine()
    jpegs = [_jpeg(f, 80) for f in _frames(zs, 3.0)]
    for i, j in enumerate(jpegs):
        eng.process_frame(_bgr(j), i * 0.16, i + 1, jpeg=j)
    cap = _finish(eng, caps, jpegs)
    assert len(cap.frames) == len(zs) == 426 and cap.pause_stride == 2
    obj, st = resolve(OBJECTIVE, objset=BUILTIN), zstack.ZSettings(workers=2)
    thin = zstack.reconstruct_stepped(list(cap.frames[::2]), 0.6, obj, 1.0, z_sign=1, settings=st, positions=range(0, 426, 2))
    full = zstack.reconstruct_stepped(cap.frames, 0.6, obj, 1.0, z_sign=1, settings=st, positions=range(426),
                                     stride=cap.pause_stride)
    assert full["stepped_pauses"] == [[2 * a, 2 * (b - 1) + 1] for a, b in thin["stepped_pauses"]]
    assert full["stepped_pause_positions"] == thin["stepped_pause_positions"]
    assert full["stepped_stops"] == thin["stepped_stops"]


def test_the_registration_chain_does_not_drift_further_on_a_dense_sweep():
    """480 noisy frames of one still view: the true shift is 0 throughout, so what the chain adds up is its error."""
    r = np.random.default_rng(7)
    frames = [(_view(0.0) + r.normal(0, 25, SHAPE)).astype(np.float32) for _ in range(480)]
    spread = {}
    for stride in (1, 4):
        w = np.array([W[:, 2] for W in register_sweep(frames, factor=1, workers=2, stride=stride)[0]])
        assert np.all(w[240] == 0)  # the reference frame
        spread[stride] = float(np.sqrt(np.mean((w - w.mean(0)) ** 2)))
    assert spread[4] < 0.7 * spread[1]


@pytest.mark.parametrize(("n", "stride"), [(240, 1), (241, 2), (480, 2), (481, 4), (960, 4)])
def test_the_detectors_see_the_density_the_old_buffer_gave_them(n, stride):
    assert sff.coarse_stride(n) == stride


def test_dark_and_flat_corrections_are_those_of_the_capture():
    """The correction in force when a frame was captured belongs to it, also if a new one is recorded afterwards."""
    dark = np.full(SHAPE, 20.0, np.float32)
    j = _jpeg(_view(0.0))
    rec = live.FrameRecipe("luma", False, None, RadiometricCorrector(dark), None)
    got = live.SweepFrames([live.KeptJpeg(j, rec)])[0]
    want = _bgr(j).astype(float) @ [0.114, 0.587, 0.299] - 20
    assert np.abs(got - np.clip(want, 0, 255)).max() <= 1.01
