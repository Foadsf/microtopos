"""Regression tests for the stitching & geometry slice (ST-1–ST-5) of the microtopos bug hunt.

Each test fails on the base branch (verified with `git stash`, except the ST-4 characterization test,
which guards behaviour that was already right and is marked as such).
"""

import numpy as np
import pytest

from microtopos import metrology, objectives, zstack
from microtopos.superres import richardson_lucy

# ------------------------------------------------------------------------------------------------ ST-1


def test_richardson_lucy_counts_updates_not_loop_passes():
    """An image already at the noise level gets 0 updates and reports 0, not 1 (ST-1)."""
    obs = np.full((32, 32), 100.0, np.float32)
    out, iters = richardson_lucy(obs, sigma_px=1.0, noise_sigma=1.0, max_iter=30)
    assert iters == 0
    np.testing.assert_array_equal(out, np.maximum(obs, 1e-3))  # untouched input, not one update


@pytest.mark.characterization(
    "control: the one-update count and closed form were already right; the bug is only the zero-update count"
)
def test_richardson_lucy_single_update_matches_the_closed_form():
    """With max_iter=1 the single update is exactly b * blur(b / blur(b)) and reports 1 (ST-1)."""
    import cv2

    rng = np.random.default_rng(0)
    edge = np.zeros((64, 64), np.float32)
    edge[:, 32:] = 200.0
    edge += rng.normal(0, 0.5, edge.shape).astype(np.float32)
    out, iters = richardson_lucy(edge, sigma_px=1.0, noise_sigma=0.0, max_iter=1)
    assert iters == 1
    b = np.maximum(edge.astype(np.float32), 1e-3)
    conv = cv2.GaussianBlur(b, (0, 0), 1.0)
    expected = b * cv2.GaussianBlur(b / np.maximum(conv, 1e-3), (0, 0), 1.0)
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-4)
    assert not np.array_equal(out, b)  # the update really changed the image


# ------------------------------------------------------------------------------------------------ ST-3


def _rescale_result(z_sign=1, z_um_per_frame_used=2.0, z_step_um=0.5):
    """A hand-sweep result with the full scale/direction provenance filled in."""
    h = np.random.default_rng(0).normal(0, 1, (32, 32)).astype(np.float32)
    edf = np.full((32, 32), 128, np.float32)
    cutoff = objectives.resolve("10x / 0.25").lateral_cutoff_um
    m_def = metrology.analyze(h, edf, 0.5, "frames", cutoff, lam_s_um=None)
    return {
        **m_def,
        "height": h,
        "height_raw": h.copy(),
        "edf_proc": edf,
        "um_per_px": 0.5,
        "objective": "10x / 0.25",
        "z_values": [0.0, 1.0, 2.0],
        "z_first": 0.0,
        "z_last": 2.0,
        "fwhm_z": 4.0,
        "frame_indices": [10, 11, 12],
        "sample_positions": [1.0, 2.0, 3.0],
        "z_sign": z_sign,
        "z_orientation": "stated" if z_sign else "unknown",
        "z_um_per_frame_used": z_um_per_frame_used,
        "z_step_um": z_step_um,
    }


def test_rescale_heights_updates_scale_and_direction_provenance():
    """Rescaling updates z_um_per_frame_used / z_step_um by |factor| and flips z_sign for factor < 0 (ST-3)."""
    r = _rescale_result()
    r2 = zstack.rescale_heights(r, 2.0, "um")
    assert r2["z_um_per_frame_used"] == pytest.approx(4.0)  # 2.0 * |2.0|, not the old 2.0
    assert r2["z_step_um"] == pytest.approx(1.0)  # 0.5 * |2.0|
    assert r2["z_sign"] == 1 and r2["z_orientation"] == "stated"
    assert r2["z_values"] == [0.0, 2.0, 4.0] and r2["fwhm_z"] == pytest.approx(8.0)

    r3 = zstack.rescale_heights(r, -1.0, "um")
    assert r3["z_um_per_frame_used"] == pytest.approx(2.0)  # |factor| == 1: scale unchanged
    assert r3["z_step_um"] == pytest.approx(0.5)
    assert r3["z_sign"] == -1  # direction flipped, not the old +1
    assert r3["z_orientation"] == "stated"  # still stated, only the sign flipped
    assert r3["z_values"] == [-2.0, -1.0, -0.0] and r3["fwhm_z"] == pytest.approx(4.0)


@pytest.mark.characterization(
    "guard: unknown direction / absent scales were already left alone; the bug is only the stale present values"
)
def test_rescale_heights_leaves_unknown_direction_and_absent_scales_alone():
    """No sign to flip when z_sign is None, and absent scale fields are not invented (ST-3)."""
    r = _rescale_result(z_sign=None)
    r.pop("z_um_per_frame_used")
    r.pop("z_step_um")
    r2 = zstack.rescale_heights(r, -2.0, "um")
    assert r2["z_sign"] is None and r2["z_orientation"] == "unknown"
    assert "z_um_per_frame_used" not in r2 and "z_step_um" not in r2
    assert r2["z_values"] == [-4.0, -2.0, -0.0] and r2["fwhm_z"] == pytest.approx(8.0)


# ------------------------------------------------------------------------------------------------ ST-2


def _relax_mosaic(pos, ref):
    """Three keyframes on a line with odometry + loop edges saying they belong at 0/60/120 px."""
    from microtopos.mosaic import Mosaic

    m = Mosaic()
    img = np.full((8, 8), 128, np.uint8).astype(np.float32)
    fb = m._bp(np.full((16, 16), 128, np.float32))
    for x, y in pos:
        m._add_keyframe(img, fb, 1.0, float(x), float(y), None, (0.0, 0.0))
    m.edges = [(0, 1, 60.0, 0.0, 1.0), (1, 2, 60.0, 0.0, 1.0), (0, 2, 120.0, 0.0, 1.0)]
    m.ref = ref
    m.x, m.y = pos[ref]
    m.prev_xy = pos[ref]
    m.last_good = (img, fb, pos[ref], 0.0)
    return m


def test_relax_tracker_follows_the_reference_keyframes_actual_move():
    """When the ref's solved correction is below the 0.5 px move threshold the tracker stays put (ST-2).

    Keyframe 1 is 0.9 px off (so the graph moves it, to 60.0), the ref is only 0.4 px off (120.4 vs 120.0)
    and stays: on the base the tracker still shifted by the ref's full 0.4 px correction.
    """
    m = _relax_mosaic([(0.0, 0.0), (59.1, 0.0), (120.4, 0.0)], ref=2)
    m._relax()
    assert (m.keyframes[1].x, m.keyframes[1].y) == pytest.approx((60.0, 0.0), abs=0.01)
    assert (m.keyframes[2].x, m.keyframes[2].y) == pytest.approx((120.4, 0.0), abs=1e-9)
    assert (m.x, m.y) == pytest.approx((120.4, 0.0), abs=1e-9)
    assert m.prev_xy == pytest.approx((120.4, 0.0), abs=1e-9)
    assert m.last_good[2] == pytest.approx((120.4, 0.0), abs=1e-9)


@pytest.mark.characterization("control: when the ref moves past the threshold the tracker already followed it")
def test_relax_tracker_moves_with_a_reference_that_moves():
    """When the ref's correction exceeds 0.5 px the tracker moves by exactly the ref's displacement (ST-2)."""
    m = _relax_mosaic([(0.0, 0.0), (59.1, 0.0), (121.0, 0.0)], ref=2)
    m._relax()
    assert (m.keyframes[1].x, m.keyframes[1].y) == pytest.approx((60.0, 0.0), abs=0.01)
    assert (m.keyframes[2].x, m.keyframes[2].y) == pytest.approx((120.0, 0.0), abs=0.01)
    assert (m.x, m.y) == pytest.approx((120.0, 0.0), abs=0.01)
    assert m.prev_xy == pytest.approx((120.0, 0.0), abs=0.01)
    assert m.last_good[2] == pytest.approx((120.0, 0.0), abs=0.01)


# ------------------------------------------------------------------------------------------------ ST-5


def test_empty_sweeps_raise_value_error_not_index_error():
    """register_sweep([]) and dwell_superres([]) raise ValueError, as the callers' except ValueError expects (ST-5)."""
    from microtopos.registration import register_sweep
    from microtopos.superres import dwell_superres

    with pytest.raises(ValueError, match="empty sweep"):
        register_sweep([])
    with pytest.raises(ValueError, match="no frames"):
        dwell_superres([], 1.0)


def test_register_sweep_refuses_mismatched_frame_shapes_up_front():
    """Frames of different sizes are refused before any pair is registered (ST-5).

    Without the guard the pairs are silently resized to a common size and a warp is returned for frames
    that never shared a field of view.
    """
    from microtopos.registration import register_sweep

    frames = [np.zeros((32, 32), np.float32), np.zeros((16, 16), np.float32)]
    with pytest.raises(ValueError, match="same size"):
        register_sweep(frames)


# ------------------------------------------------------------------------------------------------ ST-4


@pytest.mark.characterization(
    "keeping is intended, not the bug: a mosaic with no keyframes never tracked a "
    "frame, so the camera has not moved within it and the insets are already in the "
    "new mosaic's frame; the docstring now says so explicitly"
)
def test_restart_with_no_keyframes_keeps_insets_unshifted_and_silent():
    """An empty old mosaic keeps its insets at their coordinates, with no drop message (ST-4).

    This is the documented exception to "no inset is kept": that sentence covers a camera not tracked into
    the old mosaic because it belongs to another objective/mode (the anchor-None drop, already covered by
    test_a_restart_drops_insets_it_cannot_place... in test_mosaic_audit.py). With no keyframes no frame was
    ever tracked, so x/y are still the origin and keeping unshifted is exact, not a guess.
    """
    from microtopos import objectives
    from microtopos.calibration import CalibrationStore
    from microtopos.live import LiveEngine

    obj = objectives.resolve("10x / 0.25", objset=objectives.default_set())
    eng = LiveEngine(CalibrationStore(None), obj)
    eng.mosaic.add_inset("4x / 0.10", 2.5, 1.0, 2.0, np.zeros((8, 8), np.uint8))
    eng.reset_mosaic(keep_insets=True)
    assert len(eng.mosaic.insets) == 1
    assert (eng.mosaic.insets[0].x_um, eng.mosaic.insets[0].y_um) == (1.0, 2.0)
    assert not any("without its insets" in e for e in eng.events)
    eng.reset_mosaic()  # without keep_insets the inset goes with the rest of the graph
    assert not eng.mosaic.insets
