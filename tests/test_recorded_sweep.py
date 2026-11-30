"""Compare the disk-backed recording entry point with the in-memory reconstruction."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from microtopos import batch, objectives, zstack
from microtopos.calibration import CalibrationStore, bgr_to_luma
from microtopos.recording import RecordingWriter
from microtopos.simulator import SpecimenSimulator


@pytest.fixture
def sweep(tmp_path):
    obj = objectives.resolve("10x / 0.25", objset=objectives.default_set())
    sim = SpecimenSimulator(43, obj, out_w=160, out_h=120)
    folder = tmp_path / "recording"
    writer = RecordingWriter(folder)
    frames = []
    for i, z in enumerate(sim.sweep_trajectory(n_frames=31)):
        sim.focus_z_um = float(z)
        img, _ = sim.render()
        writer.add(img, 2 * i + 1, i / 12)
        frames.append(np.clip(bgr_to_luma(img) + 0.5, 0, 255).astype(np.uint8))
    writer.close()
    return folder, frames, obj


def test_single_sweep_cli_matches_in_memory(sweep, tmp_path):
    folder, frames, obj = sweep
    scale = CalibrationStore(None).get(obj).um_per_px(160, obj, 120)
    expected = zstack.reconstruct(frames, None, obj, scale, "frames",
                                  sample_pos=np.arange(1, 2 * len(frames), 2))
    out = tmp_path / "out"
    batch.main([str(folder), str(out), "--single-sweep", "--working-mib", "18"])
    report = json.loads((out / "report.json").read_text())
    assert 1 < report["n_strips"] < 120
    assert report["sample_positions"] == expected["sample_positions"]
    assert report["frames_in"] == len(frames)
    height = cv2.imread(str(out / "height.tif"), cv2.IMREAD_UNCHANGED)
    assert np.isfinite(height).sum() > 100
    np.testing.assert_allclose(height, expected["sl_surface"], atol=1e-4, equal_nan=True)
    edf = cv2.imread(str(out / "edf.png"), cv2.IMREAD_GRAYSCALE)
    assert np.max(np.abs(edf.astype(float) - expected["edf"])) <= 1.01
    assert not list(out.glob(".microtopos-weights-*"))


def test_single_sweep_refuses_insufficient_memory_and_disk(sweep, tmp_path, monkeypatch):
    folder, _, obj = sweep
    out = tmp_path / "out"
    with pytest.raises(MemoryError, match="budget"):
        batch.run_single_sweep(folder, out, obj, working_mib=1)
    monkeypatch.setattr(zstack.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    with pytest.raises(OSError, match="scratch disk space"):
        batch.run_single_sweep(folder, out, obj)
    assert list(out.iterdir()) == []


def test_single_sweep_decode_failure_names_frame_and_cleans_up(sweep, tmp_path):
    folder, _, obj = sweep
    (folder / "000004.png").write_bytes(b"broken")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="000004.png"):
        batch.run_single_sweep(folder, out, obj)
    assert list(out.iterdir()) == []


def test_cancel_after_spilling_weights_removes_scratch(sweep, tmp_path):
    folder, _, obj = sweep
    out = tmp_path / "out"
    observed_bytes = []

    def cancelled():
        for file in out.glob(".microtopos-weights-*"):
            if file.stat().st_size:
                observed_bytes.append(file.stat().st_size)
                return True
        return False

    with pytest.raises(zstack.Cancelled):
        batch.run_single_sweep(folder, out, obj, working_mib=18, cancelled=cancelled)
    assert observed_bytes[0] >= 2 * 160
    assert list(out.iterdir()) == []


def test_recording_exceeding_live_frame_limit_recovers_peak(tmp_path):
    # Each half has a distinct Gaussian focus envelope. Tile energy peaks at its known frame number.
    n, h, w = 251, 72, 96
    texture = np.random.default_rng(38).uniform(-100., 100., size=(h, w))
    peak = np.where(np.arange(w) < w // 2, 80, 170)
    writer = RecordingWriter(tmp_path / "recording")
    for k in range(n):
        gain = 0.18 + 0.82 * np.exp(-0.5 * ((k - peak) / 35) ** 2)
        writer.add(np.rint(128 + texture * gain).astype(np.uint8), k, k / 10)
    writer.close()
    obj = objectives.resolve("10x / 0.25", objset=objectives.default_set())
    result = batch.run_single_sweep(writer.folder, tmp_path / "out", obj, working_mib=45)
    assert result["frames_used"] == result["frames_in"] == n
    assert result["n_strips"] > 1
    # For a hand sweep, pause removal subtracts unobserved travel. Here the independent peak gap is 90 frames.
    left = np.nanmedian(result["height"][12:-12, 10:36])
    right = np.nanmedian(result["height"][12:-12, 60:86])
    source_peaks = np.interp([left, right], result["z_values"], result["sample_positions"])
    np.testing.assert_allclose(source_peaks, [80, 170], atol=2)
