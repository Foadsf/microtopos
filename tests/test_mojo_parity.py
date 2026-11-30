"""Numerical parity, fresh/boundary-input, and negative-control tests for the native Mojo port."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from scipy.special import ndtr

from microtopos import (
    backend,
    chromatic,
    distortion,
    edgemtf,
    flatfield,
    focus,
    jpegq,
    objectives,
    optics,
    response,
    rollingshutter,
    simulator,
    stacking,
    superres,
    units,
    verdict,
    zstack,
)
from microtopos.calibration import bgr_to_luma


def _sample_image(seed: int = 0, h: int = 160, w: int = 224) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.uniform(10.0, 240.0, (h, w)).astype(np.float32), (0, 0), 1.3)


# ------------------------------------------------------------------ backend wiring & fallback (always runs)


def test_mojo_backend_metadata_and_cpu_fallback(monkeypatch):
    """Backend advertises all 5 focus measures for Mojo and falls back cleanly to CPU when unavailable."""
    assert backend.MOJO_MEASURES == focus.MEASURES
    info = backend.mojo_info()
    assert isinstance(info, dict) and "have_mojo" in info

    img = _sample_image(seed=1, h=48, w=64)
    monkeypatch.setattr(backend, "_load_mojo", lambda: None)
    assert backend.mojo_info() == {"have_mojo": False}
    for measure in focus.MEASURES:
        out, used = backend.focus_map_backend(img, measure, window=7, psf_sigma_px=1.0, backend="mojo")
        assert used == "cpu"
        assert np.array_equal(out, focus.focus_map(img, measure, 7, 1.0))

    p = img.copy()
    w = np.ones_like(img)
    gf, used_gf = backend.guided_filter_backend(p, w, img, radius=2, eps=1e-2, backend="mojo")
    assert used_gf == "cpu"
    ref_gf, _ = backend.guided_filter_backend(p, w, img, radius=2, eps=1e-2, backend="cpu")
    assert np.array_equal(gf, ref_gf, equal_nan=True)


# ------------------------------------------------------------------ focus & guided filter (core compute kernels)


@pytest.mark.parametrize("measure", focus.MEASURES)
def test_focus_map_mojo_parity_and_negative_control(mojo, measure: str):
    img = _sample_image(seed=11)
    ref = focus.focus_map(img, measure, window=9, psf_sigma_px=1.2)
    out, used = backend.focus_map_backend(img, measure, window=9, psf_sigma_px=1.2, backend="mojo")
    assert used == "mojo"
    assert out.dtype == np.float32 and out.shape == img.shape
    rel, _ = backend.parity(ref, out)
    assert rel <= backend.PARITY_REL_L2, f"{measure}: rel_l2={rel}"
    # Negative control: 1% scale error must fail parity
    bad_rel, _ = backend.parity(ref, out * 1.01)
    assert bad_rel > backend.PARITY_REL_L2


def test_focus_map_mojo_fresh_and_boundary_inputs(mojo):
    """12 fresh/boundary inputs: non-SIMD widths, tiny frames, uint8/uint16, flat, zero, checkerboard, big window."""
    rng = np.random.default_rng(42)
    cases = [
        ("non_simd_17x23", rng.uniform(0, 255, (17, 23)).astype(np.float32), 5, 1.0),
        ("non_simd_31x47", rng.uniform(0, 255, (31, 47)).astype(np.float32), 7, 1.1),
        ("non_simd_63x127", rng.uniform(0, 255, (63, 127)).astype(np.float32), 9, 1.5),
        ("tiny_5x7", rng.uniform(0, 255, (5, 7)).astype(np.float32), 3, 0.8),
        ("row_strip_1x19", rng.uniform(0, 255, (1, 19)).astype(np.float32), 5, 1.0),
        ("col_strip_19x1", rng.uniform(0, 255, (19, 1)).astype(np.float32), 5, 1.0),
        ("uint8_no_wrap", rng.integers(0, 256, (64, 93), dtype=np.uint8), 7, 1.0),
        ("uint16_no_overflow", rng.integers(0, 65536, (48, 67), dtype=np.uint16), 7, 1.0),
        ("flat_constant", np.full((32, 37), 123.5, dtype=np.float32), 9, 1.0),
        ("all_zeros", np.zeros((29, 33), dtype=np.float32), 5, 1.0),
        ("checkerboard", ((np.indices((35, 41)).sum(axis=0) & 1) * 255.0).astype(np.float32), 7, 1.0),
        ("large_window_31", _sample_image(seed=9, h=97, w=113), 31, 2.2),
    ]
    for label, img, win, psf in cases:
        for measure in focus.MEASURES:
            ref = focus.focus_map(img, measure, window=win, psf_sigma_px=psf)
            out, used = backend.focus_map_backend(img, measure, window=win, psf_sigma_px=psf, backend="mojo")
            assert used == "mojo", (label, measure)
            assert np.isfinite(out).all(), (label, measure)
            rel, mx = backend.parity(ref, out)
            if float(np.linalg.norm(ref)) < 1e-6:
                assert mx <= 1e-4, f"{label}/{measure}: mx={mx}"
            else:
                assert rel <= backend.PARITY_REL_L2, f"{label}/{measure}: rel={rel}"


def test_brenner_and_tile_scores_mojo_parity_fresh_inputs(mojo):
    rng = np.random.default_rng(13)
    images = [
        _sample_image(seed=s, h=h, w=w)
        for s, (h, w) in enumerate([(64, 80), (97, 113), (33, 47), (120, 160), (41, 29), (16, 16)])
    ]
    images += [
        rng.integers(0, 256, (45, 53), dtype=np.uint8),
        rng.integers(0, 65536, (37, 43), dtype=np.uint16),
        np.zeros((24, 24), dtype=np.float32),
        np.tile(np.linspace(0, 255, 61, dtype=np.float32), (31, 1)),
    ]
    for img in images:
        ref_b = focus.brenner(img)
        got_b = mojo.brenner(img)
        if ref_b == 0.0:
            assert got_b == 0.0
        else:
            assert abs(got_b - ref_b) / ref_b <= 1e-5
        ref_t = focus.tile_scores(img, grid=4, measure_sigma=1.0)
        got_t = np.asarray(mojo.tile_scores(img, 4, 1.0), dtype=np.float32)
        if float(np.linalg.norm(ref_t)) < 1e-6:
            assert float(np.abs(ref_t - got_t).max()) <= 1e-4
        else:
            rel = float(np.linalg.norm(ref_t - got_t) / np.linalg.norm(ref_t))
            assert rel <= backend.PARITY_REL_L2


def test_guided_filter_mojo_parity_fresh_and_boundary_inputs(mojo):
    rng = np.random.default_rng(21)
    cases = [
        (64, 80, 4, 1e-2, "sparse_nan"),
        (31, 47, 3, 1e-2, "non_simd"),
        (17, 29, 2, 1e-1, "tiny_non_simd"),
        (55, 73, 0, 1e-2, "radius_zero"),
        (48, 64, 8, 1e-3, "large_radius"),
        (40, 50, 4, 1e-2, "hole_nan"),
        (24, 32, 3, 1e-2, "all_nan"),
        (33, 39, 3, 1e-2, "zero_weights"),
        (45, 51, 5, 1.0, "high_eps"),
        (60, 77, 4, 1e-2, "flat_guide"),
    ]
    for idx, (h, w, r, eps, mode) in enumerate(cases):
        guide = np.full((h, w), 100.0, np.float32) if mode == "flat_guide" else _sample_image(seed=idx + 1, h=h, w=w)
        p = (40.0 * cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 3.0)).astype(np.float32)
        wgt = rng.uniform(0.1, 1.0, (h, w)).astype(np.float32)
        if mode == "sparse_nan":
            p[::7, ::9] = np.nan
        elif mode == "hole_nan":
            p[:14, :14] = np.nan
        elif mode == "all_nan":
            p[:] = np.nan
        elif mode == "zero_weights":
            wgt[:] = 0.0
        ref, u_ref = backend.guided_filter_backend(p, wgt, guide, radius=r, eps=eps, backend="cpu")
        out, u_mojo = backend.guided_filter_backend(p, wgt, guide, radius=r, eps=eps, backend="mojo")
        assert u_ref == "cpu" and u_mojo == "mojo"
        assert np.array_equal(np.isnan(ref), np.isnan(out)), mode
        if np.isfinite(ref).any():
            rel, _ = backend.parity(ref, out)
            assert rel <= backend.PARITY_REL_L2, f"{mode}: rel={rel}"
            bad_rel, _ = backend.parity(ref, out * 1.01)
            assert bad_rel > backend.PARITY_REL_L2, mode


# ------------------------------------------------------------------ units, verdict, optics, objectives


def test_units_and_verdict_mojo_parity(mojo):
    for raw in ("um", " µm ", "μm", "micrometre", "micrometer", "frames", " frame "):
        assert mojo.units_canon(raw) == units.canon(raw)
        assert mojo.units_is_um(raw) == units.is_um(raw)
        assert mojo.units_label(raw) == units.label(raw)
    assert mojo.units_is_um(None) is False
    assert mojo.units_is_um("meters") is False
    with pytest.raises(Exception, match="unknown unit"):
        mojo.units_canon("meters")
    with pytest.raises(Exception, match="missing unit"):
        mojo.units_canon(None)

    rows = [
        ("c1", 1, "0.1", "<1", True),
        ("c2", 2, "0.2", "<1", True),
        ("c3", 3, "note", "-", None),
    ]
    py_s = verdict.summarize([verdict.from_row(r) for r in rows])
    mj_s = mojo.verdict_summarize(rows)
    assert (mj_s["passed"], mj_s["failed"], mj_s["info"], mj_s["errors"], mj_s["ok"]) == (
        py_s.passed, py_s.failed, py_s.info, py_s.errors, py_s.ok
    )
    rows_fail = [*rows, ("c4", 4, "2.0", "<1", False)]
    mj_f = mojo.verdict_summarize(rows_fail)
    assert mj_f["failed"] == 1 and mj_f["ok"] is False
    assert mojo.verdict_summarize([])["ok"] is False


def test_optics_and_objectives_mojo_parity(mojo):
    all_objs = list(optics.BUILTIN_OBJECTIVES) + list(objectives.PRESETS[objectives.LEITZ_NPL_PRESET])
    for obj in all_objs:
        um_px = obj.nominal_um_per_px(640)
        got = mojo.objective_metrics(obj.name, obj.magnification, obj.na, obj.immersion_n, um_px, 3.5)
        assert got["is_oil"] == obj.is_oil
        assert got["nominal_um_per_px"] == pytest.approx(obj.nominal_um_per_px(), rel=1e-12)
        assert got["rayleigh_um"] == pytest.approx(obj.rayleigh_um, rel=1e-12)
        assert got["lateral_cutoff_um"] == pytest.approx(obj.lateral_cutoff_um, rel=1e-12)
        assert got["nyquist_pixel_um"] == pytest.approx(obj.nyquist_pixel_um, rel=1e-12)
        assert got["optical_oversampling"] == pytest.approx(obj.optical_oversampling(um_px), rel=1e-12)
        assert got["dof_um"] == pytest.approx(obj.dof_um, rel=1e-12)
        assert got["airy_sigma_um"] == pytest.approx(obj.airy_sigma_um, rel=1e-12)
        assert got["half_angle_rad"] == pytest.approx(obj.half_angle_rad, rel=1e-12)
        assert got["defocus_sigma_um"] == pytest.approx(float(obj.defocus_sigma_um(3.5)), rel=1e-12)
        assert got["psf_sigma_px"] == pytest.approx(obj.psf_sigma_px(um_px), rel=1e-12)
        assert got["focus_window_px"] == obj.focus_window_px(um_px)

        res = mojo.objectives_resolve(obj.name)
        assert res["name"] == obj.name and res["na"] == pytest.approx(obj.na)

    with pytest.raises(Exception, match="not in the objective list"):
        mojo.objectives_resolve("No Such Objective")
    with pytest.raises(Exception, match="immersion_n"):
        mojo.objective_metrics("bad", 10.0, 1.5, 1.0, 0.5, 1.0)  # NA > immersion_n


# ------------------------------------------------------------------ distortion


def test_distortion_mojo_parity_fresh_inputs(mojo):
    cases = [
        (120, 160, -0.045, 0.008),
        (97, 131, 0.032, -0.005),
        (63, 79, -0.08, 0.02),
        (80, 80, 0.0, 0.0),
        (101, 149, 0.06, 0.015),
        (45, 67, -0.02, -0.01),
        (128, 192, -0.055, 0.0),
        (73, 111, 0.0, 0.025),
        (90, 120, 0.018, -0.004),
        (51, 89, -0.03, 0.006),
    ]
    for idx, (h, w, k1, k2) in enumerate(cases):
        img = _sample_image(seed=idx + 10, h=h, w=w)
        model = distortion.RadialModel((h, w), k1=k1, k2=k2)
        ref = model.undistort(img)
        got = mojo.radial_undistort(img, k1, k2)
        rel, _ = backend.parity(ref, got)
        assert rel <= 5e-4, f"case {idx}: rel={rel}"

        pts = [(0.0, 0.0), (w - 1.0, h - 1.0), (w * 0.25, h * 0.75), ((w - 1) * 0.5, (h - 1) * 0.5)]
        out = mojo.radial_distort_undistort_pts(h, w, k1, k2, pts)
        assert out["corner_displacement_px"] == pytest.approx(model.corner_displacement_px, abs=1e-12)
        py_dist = model.distort_points(np.array(pts))
        np.testing.assert_allclose(np.array(out["distorted"]), py_dist, atol=1e-11)
        np.testing.assert_allclose(np.array(out["undistorted"]), np.array(pts), atol=1e-9)
        _, py_du1, py_du2 = distortion._undistort(py_dist, model.centre, model.radius, k1, k2)
        np.testing.assert_allclose(np.array(out["du_dk1"]), py_du1, atol=1e-10)
        np.testing.assert_allclose(np.array(out["du_dk2"]), py_du2, atol=1e-10)

    # Sign-flip negative control
    img = _sample_image(seed=4, h=120, w=160)
    ref = distortion.RadialModel(img.shape, k1=-0.045, k2=0.008).undistort(img)
    flipped = mojo.radial_undistort(img, 0.045, -0.008)
    assert backend.parity(ref, flipped)[0] > 1e-2


# ------------------------------------------------------------------ rollingshutter


def test_rollingshutter_mojo_parity_fresh_inputs(mojo):
    cases = [
        (120, 160, 12.5, -4.0, 0.72),
        (97, 131, -8.0, 3.5, 0.5),
        (63, 79, 5.0, 0.0, 0.9),
        (80, 100, 0.0, 6.0, 0.65),
        (111, 149, 15.0, 8.0, 0.4),
        (73, 91, -10.0, -5.0, 0.8),
        (64, 64, 0.0, 0.0, 0.7),
        (55, 83, 4.2, -2.1, 0.0),
        (128, 192, -6.5, 4.5, 0.85),
        (90, 120, 9.0, -7.0, 0.55),
    ]
    for idx, (h, w, vx, vy, rho) in enumerate(cases):
        img = _sample_image(seed=idx + 30, h=h, w=w)
        np.testing.assert_allclose(
            np.array(mojo.skew_matrix(vx, vy, rho, h)), rollingshutter.skew_matrix((vx, vy), rho, h), atol=1e-12
        )
        ref = rollingshutter.deskew(img, (vx, vy), rho)
        got = mojo.deskew(img, vx, vy, rho)
        rel, _ = backend.parity(ref, got)
        assert rel <= 5e-4, f"case {idx}: rel={rel}"
        pts = [(10.0, 12.0), (w - 5.0, h - 7.0), (w * 0.5, h * 0.5)]
        np.testing.assert_allclose(
            np.array(mojo.deskew_points(pts, vx, vy, rho, h)),
            rollingshutter.deskew_points(np.array(pts), (vx, vy), rho, h),
            atol=1e-10,
        )

    # Exact OLS recovery of rho from pair skews
    true_rho = 0.68
    H = 180
    vels = [((0.0, 0.0), (10.0, 0.0)), ((0.0, 0.0), (0.0, 8.0)), ((-5.0, 3.0), (6.0, -4.0)), ((2.0, 2.0), (2.2, 2.1))]
    pairs = []
    for va, vb in vels:
        Sa = rollingshutter.skew_matrix(va, true_rho, H)[:, :2]
        Sb = rollingshutter.skew_matrix(vb, true_rho, H)[:, :2]
        A = Sb @ np.linalg.inv(Sa)
        pairs.append((A[0, 0], A[0, 1], A[1, 0], A[1, 1], va[0], va[1], vb[0], vb[1], H))
    est = mojo.estimate_readout_from_skews(pairs)
    assert est["observable"] is True
    assert est["n_pairs"] == 3 and est["n_low_dv"] == 1
    assert est["rho"] == pytest.approx(true_rho, abs=1e-10)

    # Sign-flip negative control
    img = _sample_image(seed=5, h=120, w=160)
    ref = rollingshutter.deskew(img, (12.5, -4.0), 0.72)
    flipped = mojo.deskew(img, -12.5, 4.0, 0.72)
    assert backend.parity(ref, flipped)[0] > 1e-2


# ------------------------------------------------------------------ jpegq & jpegq_chroma


def test_jpegq_and_chroma_mojo_parity_fresh_inputs(mojo):
    for q in (20, 35, 43, 50, 75, 90, 95):
        np.testing.assert_array_equal(mojo.ijg_table(q, True, True), jpegq.ijg_table(q, jpegq.IJG_LUMA).ravel())
        np.testing.assert_array_equal(mojo.ijg_table(q, False, True), jpegq.ijg_table(q, jpegq.IJG_CHROMA).ravel())

    shapes_quals = [
        (128, 160, 43),
        (96, 128, 30),
        (100, 130, 50),  # non-multiple-of-8
        (64, 96, 25),
        (80, 112, 65),
        (72, 88, 40),
        (67, 83, 55),  # prime dimensions
        (128, 128, 75),
        (64, 128, 35),
        (96, 64, 60),
    ]
    for idx, (h, w, q) in enumerate(shapes_quals):
        img = np.clip(_sample_image(seed=idx + 50, h=h, w=w), 5, 250).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        assert ok
        data = enc.tobytes()
        py_info = jpegq.parse_jpeg(data)
        mj_info = mojo.parse_jpeg(data)
        assert mj_info["width"] == py_info.width and mj_info["height"] == py_info.height
        assert mj_info["estimated_quality"] == py_info.estimated_quality(0)

        y8 = jpegq.decode_luma(data)
        qt = py_info.qtable(0)
        ref = jpegq.deblock(y8, qt, iterations=1, grid=2, threshold=0.3)
        got = mojo.deblock(y8.astype(np.float32), qt, 1, 2, 0.3)
        rel, _ = backend.parity(ref, got)
        assert rel <= 1e-4, f"case {idx}: rel={rel}"
        assert abs(mojo.blockiness(got) - jpegq.blockiness(ref)) <= 1e-4
        assert mojo.blockiness(got) < mojo.blockiness(y8.astype(np.float32))

    # Guided chroma upsampling parity on a 3-channel JPEG
    bgr = np.stack([
        np.clip(_sample_image(seed=1, h=96, w=128), 10, 240),
        np.clip(_sample_image(seed=2, h=96, w=128), 10, 240),
        np.clip(_sample_image(seed=3, h=96, w=128), 10, 240),
    ], axis=-1).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 50])
    assert ok
    data = enc.tobytes()
    info = jpegq.parse_jpeg(data)
    dec_bgr = jpegq.decode_bgr(data)
    guide_y = jpegq.decode_luma(data).astype(np.float32)
    ref_up = jpegq.upsample_chroma(dec_bgr, info, guide_y, radius=1, eps=4.0)
    got_up = mojo.upsample_chroma(dec_bgr, data, guide_y, 1, 4.0)
    for c in range(3):
        rel, _ = backend.parity(ref_up[..., c], got_up[..., c])
        assert rel <= 5e-4, f"chroma ch {c}: rel={rel}"

    # Malformed / zero-DQT JPEG rejection (audit fix parity)
    with pytest.raises(Exception, match="no SOI marker"):
        mojo.parse_jpeg(b"not a jpeg")
    bad_dqt = b"\xff\xd8\xff\xdb\x00\x43\x00" + bytes(64) + b"\xff\xc0\x00\x0b\x08\x00\x10\x00\x10\x01\x01\x11\x00\xff\xd9"
    with pytest.raises(Exception, match="zero step in DQT"):
        mojo.parse_jpeg(bad_dqt)


# ------------------------------------------------------------------ flatfield


def test_flatfield_mojo_parity(mojo):
    h, w = 80, 100
    # True smooth degree-4 log-gain polynomial
    exps = flatfield._exponents(4)
    true_c = np.array([0.05, -0.03, -0.18, 0.02, -0.15, 0.01, -0.01, 0.01, 0.0, -0.04, 0.0, -0.02, 0.0, -0.03])
    xs_grid = np.linspace(-0.85, 0.85, 16)
    ys_grid = np.linspace(-0.85, 0.85, 12)
    xg, yg = np.meshgrid(xs_grid, ys_grid)
    xf, yf = xg.ravel(), yg.ravel()
    t_cur = flatfield._terms(xf, yf, exps)

    pairs = []
    for k in range(24):
        ang = 2.0 * np.pi * k / 24.0
        dx = 14.0 * np.cos(ang)
        dy = 12.0 * np.sin(ang)
        dxn = 2.0 * dx / (w - 1)
        dyn = 2.0 * dy / (h - 1)
        t_prev = flatfield._terms(xf - dxn, yf - dyn, exps)
        lr = (t_cur - t_prev) @ true_c
        pairs.append((xf.tolist(), yf.tolist(), lr.tolist(), float(dx), float(dy)))

    res = mojo.flatfield_solve(h, w, pairs)
    # Build exact reference gain
    xx = np.linspace(-1.0, 1.0, w)
    yy = np.linspace(-1.0, 1.0, h)
    lg = np.zeros((h, w))
    for c, (i, j) in zip(true_c, exps):
        lg += c * np.outer(yy**j, xx**i)
    ref_gain = np.exp(lg - lg.max())
    ref_gain = (ref_gain / ref_gain.mean()).astype(np.float32)

    rel, _ = backend.parity(ref_gain, res["gain"])
    assert rel <= 1e-6
    assert res["residual_rms"] < 1e-10
    assert res["pairs"] == 24 and res["isotropy"] > 0.9

    # Negative control: fewer than MIN_PAIRS must raise
    with pytest.raises(Exception, match="below threshold"):
        mojo.flatfield_solve(h, w, pairs[:5])


# ------------------------------------------------------------------ chromatic


def test_chromatic_mojo_parity_fresh_inputs(mojo):
    cases = [
        (96, 128, 1.004, 0.4, -0.3, 0.996, -0.2, 0.5),
        (73, 101, 1.008, -0.6, 0.2, 0.993, 0.4, -0.4),
        (64, 80, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        (81, 117, 0.997, 0.8, 0.6, 1.005, -0.5, 0.3),
        (60, 90, 1.002, -0.3, -0.7, 0.998, 0.7, 0.2),
        (100, 140, 1.006, 0.0, 0.5, 0.995, 0.0, -0.5),
        (55, 77, 1.003, 0.5, 0.0, 0.997, -0.5, 0.0),
        (88, 120, 0.995, -0.4, 0.4, 1.004, 0.4, -0.4),
        (70, 95, 1.007, 0.2, -0.6, 0.994, -0.3, 0.6),
        (65, 85, 1.001, 0.9, -0.9, 0.999, -0.9, 0.9),
    ]
    for idx, (h, w, sr, rx, ry, sb, bx, by) in enumerate(cases):
        bgr = np.stack([
            _sample_image(seed=idx * 3 + 1, h=h, w=w),
            _sample_image(seed=idx * 3 + 2, h=h, w=w),
            _sample_image(seed=idx * 3 + 3, h=h, w=w),
        ], axis=-1)
        ca = chromatic.LateralCA((w, h), sr, (rx, ry), sb, (bx, by))
        ref = ca.apply(bgr)
        got = mojo.chromatic_apply(bgr, sr, rx, ry, sb, bx, by)
        assert np.array_equal(ref[..., 1], got[..., 1])  # green channel unchanged
        for ch in (0, 2):
            rel, _ = backend.parity(ref[..., ch], got[..., ch])
            # OpenCV cv2.warpAffine quantizes INTER_LANCZOS4 coords to 1/32 px (5-bit LUT) & matrix to 1/1024 px,
            # introducing ~8e-4 rel L2 vs continuous float64 Lanczos-4 in Mojo (measured directly against NumPy).
            assert rel <= 1.2e-3, f"case {idx} ch {ch}: rel={rel}"

    # Closed-form band-limited sinusoid check: continuous Lanczos-4 matches analytic warped truth to < 2e-4
    h_s, w_s = 96, 128
    yy, xx = np.mgrid[0:h_s, 0:w_s].astype(np.float64)
    sr, rx, ry = 1.005, 0.45, -0.35
    cx, cy = (w_s - 1) * 0.5, (h_s - 1) * 0.5
    def _field(x, y):
        return 128.0 + 60.0 * np.cos(0.25 * x + 0.15 * y)

    bgr_s = np.stack([_field(xx, yy), _field(xx, yy), _field(xx, yy)], axis=-1).astype(np.float32)
    ca_s = chromatic.LateralCA((w_s, h_s), sr, (rx, ry), 1.0, (0.0, 0.0))
    cv_s = ca_s.apply(bgr_s)
    got_s = mojo.chromatic_apply(bgr_s, sr, rx, ry, 1.0, 0.0, 0.0)
    sx = cx + sr * (xx - cx) + rx
    sy = cy + sr * (yy - cy) + ry
    truth_r = _field(sx, sy).astype(np.float32)
    sl = (slice(8, -8), slice(8, -8))
    rel_analytic, _ = backend.parity(truth_r[sl], got_s[sl][..., 2])
    rel_opencv, _ = backend.parity(truth_r[sl], cv_s[sl][..., 2])
    assert rel_analytic <= 1e-3 and rel_analytic < rel_opencv, (rel_analytic, rel_opencv)
    # Sign-flip negative control
    flipped_s = mojo.chromatic_apply(bgr_s, 2.0 - sr, -rx, -ry, 1.0, 0.0, 0.0)
    assert backend.parity(truth_r[sl], flipped_s[sl][..., 2])[0] > 1e-2

    # Audit-fix parity: landscape preview rounding (1360x768 -> 640x361) must succeed; mismatched AR must fail
    rw, rh, rsr, rrx, rry = mojo.chromatic_rescaled(1360, 768, 1.004, 1.0, -0.5, 640, 361)
    assert (rw, rh) == (640, 361)
    assert rsr == pytest.approx(1.004)
    assert rrx == pytest.approx(640.0 / 1360.0)
    assert rry == pytest.approx(-0.5 * (640.0 / 1360.0))
    with pytest.raises(Exception, match="aspect ratio differs"):
        mojo.chromatic_rescaled(1360, 768, 1.004, 1.0, -0.5, 640, 480)

    # Tile displacement OLS fit parity (with and without rotation)
    rng = np.random.default_rng(31)
    pts = rng.uniform(-100, 100, (30, 2))
    disp = 0.003 * pts + np.array([0.4, -0.25]) + rng.normal(0, 0.01, (30, 2))
    for rot in (False, True):
        py_p, py_u = chromatic._fit(pts, disp, rotation=rot)
        mj_p, mj_u = mojo.chromatic_fit(pts.tolist(), disp.tolist(), rot)
        np.testing.assert_allclose(mj_p, py_p, atol=1e-10)
        np.testing.assert_allclose(mj_u, py_u, atol=1e-10)


# ------------------------------------------------------------------ edgemtf


def test_edgemtf_mojo_parity_fresh_inputs(mojo):
    # Direct lsf_model parity
    for x in (-2.0, -0.5, 0.0, 0.3, 1.7):
        for s in (0.0, 0.1, 0.35):
            assert mojo.lsf_model(x, 1.2, 0.95, s) == pytest.approx(float(edgemtf.lsf_model(np.array(x), 1.2, 0.95, s)), rel=1e-10)

    # 10 synthetic slanted edges: vertical, horizontal, both polarities, varying angles/sigmas/noise
    cases = [
        (160, 160, 6.0, 1.4, False, 1.0, 0.0),
        (160, 160, -8.5, 1.0, False, 1.0, 0.0),
        (160, 160, 7.0, 1.8, True, 1.0, 0.0),
        (160, 160, -5.5, 1.2, False, -1.0, 0.0),
        (180, 160, 12.0, 0.8, False, 1.0, 0.0),
        (160, 180, 15.0, 2.2, True, -1.0, 0.0),
        (160, 160, 4.5, 1.5, False, 1.0, 0.5),
        (160, 160, 20.0, 1.3, False, 1.0, 0.0),
        (170, 150, -11.0, 1.1, True, 1.0, 0.3),
        (150, 170, 9.2, 2.0, False, -1.0, 0.2),
    ]
    rng = np.random.default_rng(99)
    for idx, (h, w, deg, true_sigma, horiz, pol, noise_sd) in enumerate(cases):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        tilt = np.deg2rad(deg)
        if horiz:
            dist = (yy - (h * 0.5 + np.tan(tilt) * (xx - w * 0.5))) * np.cos(tilt)
        else:
            dist = (xx - (w * 0.5 + np.tan(tilt) * (yy - h * 0.5))) * np.cos(tilt)
        edge = 40.0 + 160.0 * ndtr(pol * dist / np.hypot(true_sigma, 1.0 / np.sqrt(12.0)))
        if noise_sd > 0:
            edge = edge + rng.normal(0.0, noise_sd, (h, w))
        ref = edgemtf.measure_edge(edge)
        got = mojo.measure_edge(edge)
        assert got["orientation"] == ref["orientation"]
        assert got["polarity"] == ref["polarity"]
        assert abs(got["angle_deg"] - ref["angle_deg"]) < 0.05, idx
        assert abs(got["mtf50_cyc_per_px"] - ref["mtf50_cyc_per_px"]) < 2e-3, idx
        assert abs(got["psf_sigma_px"] - ref["psf_sigma_px"]) < 2e-2, idx

    # Negative controls: flat image and vertical (0-deg) edge must raise
    with pytest.raises(Exception, match="no edge"):
        mojo.measure_edge(np.full((64, 64), 128.0))
    vert = np.tile(np.where(np.arange(64) < 32, 40.0, 200.0), (64, 1))
    with pytest.raises(Exception, match="too close to vertical/horizontal"):
        mojo.measure_edge(vert)


# ------------------------------------------------------------------ response


def test_response_mojo_parity_fresh_inputs(mojo):
    dn = np.arange(256, dtype=np.float64)
    for gamma in (1.0, 1.8, 2.2, 2.6):
        lut = ((dn / 128.0) ** gamma).astype(np.float32)
        lut[0] = 0.0
        curve = response.ResponseCurve(
            lut=lut[None, :],
            channels="luma",
            exposures_s=(0.01, 0.04, 0.16),
            observed_range=((8, 245),),
            reference_dn=128,
            method="synthetic",
            inconsistency_dn=0.0,
        )
        rng = np.random.default_rng(int(gamma * 100))
        rad_true = rng.uniform(0.2, 40.0, (43, 57)).astype(np.float64)
        exps = [0.005, 0.02, 0.08, 0.32]
        frames = [
            np.clip(np.round(128.0 * np.power(np.clip(rad_true * t, 0.0, 1e6), 1.0 / gamma)), 0, 255).astype(np.uint8)
            for t in exps
        ]
        # Force a corner to be completely unusable (all 0 or all 255)
        for f in frames:
            f[:4, :4] = 255
            f[-4:, -4:] = 0

        ref = response.merge_hdr(frames, exps, curve)
        got = mojo.merge_hdr_luma(frames, exps, lut.tolist(), 8, 245)
        assert np.array_equal(ref["unusable"], got["unusable"].astype(bool))
        rel_r, _ = backend.parity(ref["radiance"], got["radiance"])
        rel_w, _ = backend.parity(ref["weight"], got["weight"])
        assert rel_r <= 1e-5 and rel_w <= 1e-5
        assert got["gamma_equivalent"] == pytest.approx(curve.gamma_equivalent(), rel=1e-6)
        ref_tm = response.tonemap_for_display(ref["radiance"])
        assert int(np.abs(ref_tm.astype(int) - got["tonemapped"].astype(int)).max()) <= 1


# ------------------------------------------------------------------ stacking


def test_stacking_mojo_parity_fresh_inputs(mojo):
    # Immerkaer noise sigma across 10 shapes/textures
    for idx, (h, w) in enumerate([(32, 40), (63, 79), (17, 23), (96, 128), (5, 5), (3, 9), (41, 61), (80, 60), (29, 37), (120, 160)]):
        img = _sample_image(seed=idx + 70, h=h, w=w)
        ref_s = superres.immerkaer_sigma(img)
        got_s = mojo.immerkaer_sigma(img)
        assert got_s == pytest.approx(ref_s, rel=1e-5, abs=1e-5), (idx, h, w, ref_s, got_s)

    # Stack aligned frames with known shifts, gain flicker, and transient outlier
    rng = np.random.default_rng(123)
    base = np.clip(_sample_image(seed=8, h=80, w=96), 20.0, 230.0)
    shifts = [(0.0, 0.0), (1.25, -0.5), (-0.75, 1.0), (0.5, 0.75), (-1.0, -0.5), (0.25, -1.25)]
    gains = [1.0, 1.08, 0.94, 1.03, 0.97, 1.05]
    frames = []
    for k, ((dx, dy), g) in enumerate(zip(shifts, gains)):
        M = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], np.float32)
        shifted = cv2.warpAffine(base, M, (96, 80), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        f = shifted * g + rng.normal(0.0, 0.8, base.shape).astype(np.float32)
        if k == 2:
            f[35:45, 40:50] = 250.0  # transient hot-spot outlier
        frames.append(f.astype(np.float32))

    py_stack = stacking.stack_frames(frames, reference="first", clip_sigma=3.0)
    got = mojo.stack_aligned(frames, shifts, 0, 3.0)
    assert got["image"].shape == (80, 96)
    y0, y1, x0, x1 = got["common_box"]
    assert y1 > y0 and x1 > x0
    assert got["valid"][y0:y1, x0:x1].all()
    assert got["pixels_clipped_fraction"] > 0.001  # outlier was rejected
    for g_ref, g_got in zip(gains, got["gains"]):
        assert g_got == pytest.approx(g_ref, rel=0.02)
    # Outlier region stays close to clean base, not pulled up to 250, and agrees with Python stack_frames
    assert float(np.abs(got["image"][36:44, 41:49] - base[36:44, 41:49]).mean()) < 3.0
    rel_stack, _ = backend.parity(py_stack["image"][y0:y1, x0:x1], got["image"][y0:y1, x0:x1])
    assert rel_stack <= 5e-3, f"stacking parity vs Python stack_frames: {rel_stack}"


# ------------------------------------------------------------------ linalg & simulator


def test_linalg_and_simulator_mojo_parity(mojo):
    rng = np.random.default_rng(55)
    x = np.linspace(-3.0, 3.0, 40)
    for deg in (1, 2, 3, 4):
        y = sum((k + 0.5) * x**k for k in range(deg + 1)) + rng.normal(0, 0.01, x.shape)
        np.testing.assert_allclose(mojo.linalg_polyfit(x.tolist(), y.tolist(), deg), np.polyfit(x, y, deg), atol=1e-9)

    for npad in (16, 64, 256, 1024):
        sig = rng.normal(size=npad // 2)
        np.testing.assert_allclose(
            mojo.linalg_rfft_mag(sig.tolist(), npad), np.abs(np.fft.rfft(sig, npad)), atol=1e-10
        )

    img = _sample_image(seed=15, h=64, w=80)
    sigma_map = np.linspace(0.5, 4.0, 64 * 80, dtype=np.float32).reshape(64, 80)
    ref_vb = simulator._variable_blur(img, sigma_map)
    got_vb = mojo.variable_blur(img, sigma_map)
    rel, _ = backend.parity(ref_vb, got_vb)
    assert rel <= 1e-4

    sim_out = mojo.simulator_smoke(7, 96, 64)
    assert sim_out["bgr"].shape == (64, 96, 3)
    assert np.isfinite(sim_out["bgr"]).all() and float(sim_out["bgr"].std()) > 5.0
    assert len(sim_out["trajectory"]) == 12


# ------------------------------------------------------------------ end-to-end zstack wiring


def test_zstack_reconstruct_uses_mojo_backend_and_matches_cpu(mojo):
    obj = objectives.resolve("10x / 0.25", objset=objectives.default_set())
    sim = simulator.SpecimenSimulator(3, obj, out_w=160, out_h=120)
    zs = sim.sweep_trajectory(n_frames=9)
    frames = []
    for z_k in zs:
        sim.focus_z_um = float(z_k)
        bgr, _ = sim.render(tremor=False, noise=False)
        frames.append(bgr_to_luma(bgr))

    r_cpu = zstack.reconstruct(frames, zs, obj, sim.um_per_px, "um", settings=zstack.ZSettings(backend="cpu", allow_tiling=False))
    r_mojo = zstack.reconstruct(frames, zs, obj, sim.um_per_px, "um", settings=zstack.ZSettings(backend="mojo", allow_tiling=False))
    assert r_cpu["backend"] == "cpu"
    assert r_mojo["backend"] == "mojo"
    assert np.array_equal(np.isnan(r_cpu["height"]), np.isnan(r_mojo["height"]))
    rel_h, _ = backend.parity(r_cpu["height"], r_mojo["height"])
    assert rel_h <= 1e-4
