"""Z-stack reconstruction: segment -> register -> focus volume -> depth -> refine -> all-in-focus -> metrology.

Depth and metrology run at a processing resolution (<= proc_width px wide); the all-in-focus image is fused
at the capture resolution. In the same pass over the full frames the depth is fitted a second time, with the smaller
focus window that resolution allows, and what it adds beyond its own noise goes into the height map (fine_depth;
`fine_detail_share` in the result, None when the frames are not wider than proc_width). Qt-free, so it runs in a worker thread and in the self-tests.

Z coordinates
  * z_labels given (simulator truth or a measured drive): physical, signed z per frame; orientation "known".
  * hand sweep (z_labels None): the coordinate of each kept frame is the number of SOURCE frames since the
    first kept frame (`sample_pos`, e.g. the camera sequence numbers), not its index in the thinned list, so
    thinning and dropped frames keep their spacing. Frames detected as a pause add no travel. This assumes a
    constant knob speed while moving. Multiplied by `z_um_per_frame` (a scale for THIS sweep) and `z_sign`
    (+1: the focal plane moved up, toward the objective; -1: down). Without a stated sign the orientation is
    "unknown" and the relief may be inverted; the result says so.
"""

from __future__ import annotations

import collections
import datetime
import itertools
import logging
import math
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from . import metrology, sff, units
from .backend import focus_map_backend
from .calibration import bgr_to_rgb_u8
from .fieldcurvature import FieldCurvature
from .focus import brightness_reach_px, contrast_normalise, focus_map, tile_scores
from .optics import Objective
from .registration import RegistrationCancelled, register_sweep, warp_scale_shift, warp_support, warp_to_reference

_log = logging.getLogger(__name__)


class Cancelled(Exception):
    pass


class OnDemandFrames:
    """Read-only sequence of n frames produced by `make(k)` when asked (no resident stack)."""

    def __init__(self, n: int, make):
        self._n, self._make = n, make

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, k: int) -> np.ndarray:
        return self._make(k)


@dataclass
class ZSettings:
    measure: str = "DoG band-pass"
    proc_width: int = 960
    form_order: int = 1
    lam_s_um: float | None = None  # None = optical cutoff lambda/(2 NA)
    lam_c_um: float = 0.0
    workers: int = 4
    conf_threshold: float = 0.25
    memory_fraction: float = 0.8  # refuse a job whose estimated peak exceeds this share of available memory
    backend: str = "cpu"  # "cpu" (reference) or "opencl" (focus measure + guided filter; CPU fallback; see backend.py)
    correct_breathing: bool = False  # EXPERIMENTAL: per-frame magnification drift from the pair scales, folded into the warps
    fine_depth: bool = True  # frames wider than proc_width: add relief detail from a second fit at capture resolution
    allow_tiling: bool = True  # strip-wise (tiled) reconstruction to bound peak memory when RAM is tight


def rescale_warp(W: np.ndarray, f: float) -> np.ndarray:
    """Warp estimated on an image downsampled by f (INTER_AREA) -> warp at full resolution."""
    A = W[:, :2].astype(np.float64)
    c = np.full(2, (f - 1) / 2.0)
    t = f * W[:, 2].astype(np.float64) + (np.eye(2) - A) @ c
    return np.hstack([A, t[:, None]]).astype(np.float32)


def _windows_available_bytes() -> int | None:
    """Available physical memory from GlobalMemoryStatusEx (Windows only)."""
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        return None
    return int(stat.ullAvailPhys)


def available_memory_bytes() -> int | None:
    """Memory available to a new allocation: MemAvailable on Linux, GlobalMemoryStatusEx on Windows, sysconf
    where the OS offers it. None when unknown (macOS has no standard-library query: there the memory guard and
    the strip-wise path are not used, the sweep always runs in one piece)."""
    if sys.platform == "win32":
        try:
            return _windows_available_bytes()
        except (OSError, AttributeError):
            return None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return None


def estimate_peak_bytes(n: int, ph: int, pw: int) -> int:
    """Estimated peak of the processing stage: processing + aligned + focus volumes, and one more for the fit (it
    works on blocks of rows and needs less than that in a tall frame)."""
    return int(4 * n * ph * pw * 4 + 12 * ph * pw * 4)


def strip_halo_rows(measure: str, window: int, psf_px: float) -> int:
    """Rows of context a strip needs on each side so its focus map equals the full-frame one: the focus window's
    half width plus the measure's own filter reach (DoG: Gaussian kernel radius of the wide blur, ~4 sigma; Sobel and
    the SML kernel: 1 px; Vollath shifts columns only), or the reach of the local brightness box of the contrast
    normalisation when that is wider. The warp needs no halo: each strip is warped straight
    from the full frame (see registration.warp_to_reference rows=)."""
    reach = {"DoG band-pass": math.ceil(4.0 * 2.5 * max(0.8, 0.8 * psf_px)) + 1, "Tenengrad": 1, "SML": 1}.get(measure, 0)
    return int(max(reach + window // 2, brightness_reach_px(window)) + 2)


def estimate_tiled_peak_bytes(n: int, ph: int, pw: int, n_strips: int, halo: int) -> int:
    """Lower-bound peak of the strip-wise path: the weights of every frame kept as uint16 (2 bytes) plus, per strip
    with its halo rows, the aligned, focus and fit (log) volumes and one temporary (4 float32 volumes)."""
    rows = min(ph, math.ceil(ph / n_strips) + 2 * halo)
    return int(2 * n * ph * pw + 4 * 4 * n * rows * pw + 12 * ph * pw * 4)


def plan_strips(n: int, ph: int, pw: int, halo: int, avail: int | None, memory_fraction: float,
                allow_tiling: bool) -> int:
    """Number of horizontal strips the reconstruction runs in (1 = in one piece).

    Raises MemoryError when the job does not fit in memory_fraction x avail: untiled if tiling is not allowed,
    otherwise only when even the smallest possible strip (one row plus its halo) does not fit. Unknown memory
    (avail None) means no guard and one piece."""
    if avail is None:
        return 1
    budget = memory_fraction * avail
    need = estimate_peak_bytes(n, ph, pw)
    if need <= budget:
        return 1
    if allow_tiling:
        for s in range(2, ph + 1):
            if estimate_tiled_peak_bytes(n, ph, pw, s, halo) <= budget:
                return s
        floor = estimate_tiled_peak_bytes(n, ph, pw, ph, halo)
        raise MemoryError(f"This sweep needs about {need / 2**30:.1f} GiB, and still {floor / 2**30:.1f} GiB when "
                          f"processed in strips, but only {avail / 2**30:.1f} GiB is available; lower the "
                          "processing width or sweep with fewer frames.")
    raise MemoryError(f"This sweep needs about {need / 2**30:.1f} GiB but only {avail / 2**30:.1f} GiB is "
                      "available; lower the processing width or sweep with fewer frames.")


def in_order(make, keys, workers: int):
    """make(k) for every k, in order, computed by `workers` threads that stay at most `workers` items ahead (frames
    decoded from JPEG are large, so only a few exist at a time)."""
    with ThreadPoolExecutor(max(1, workers)) as ex:
        ahead = collections.deque()
        for k in keys:
            ahead.append(ex.submit(make, k))
            if len(ahead) > workers:
                yield ahead.popleft().result()
        while ahead:
            yield ahead.popleft().result()


def moving_frames(tiles: np.ndarray, stride: int) -> np.ndarray:
    """Indices of the frames that are not in a pause (sff.drop_pauses), decided on every stride-th frame: the frames
    leading up to one of those share its fate, so a pause takes the same travel out of the sweep at any density."""
    coarse = tiles[::stride]
    moving = np.zeros(len(coarse), bool)
    moving[sff.drop_pauses(coarse)] = True
    nearest = np.minimum(-(-np.arange(len(tiles)) // stride), len(coarse) - 1)
    return np.flatnonzero(moving[nearest])


def hand_sweep_z(positions: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Coordinate of each kept frame: source frames travelled since the first one, pauses excluded.

    positions: sample position (source frame number or time in frame periods) of every candidate frame.
    keep: indices into positions that are not pause frames (keep[0] == 0). The interval that ends at a dropped
    (pause) frame contributes no travel; every other interval contributes its full length.
    """
    p = np.asarray(positions, np.float64)
    step = np.diff(p)
    moving = np.zeros(len(p), bool)
    moving[np.asarray(keep)] = True
    contrib = np.where(moving[1:], step, 0.0)
    cum = np.concatenate([[0.0], np.cumsum(contrib)])
    return cum[np.asarray(keep)]


FIELD_CURVATURE_NOTE = "Field curvature"  # how every warning about it starts, so a rescale can replace them


def _subtract_field_curvature(heights: dict[str, np.ndarray], ref: FieldCurvature | None, objective: str,
                              frame: tuple[int, int], channel: str, z_unit: str, oriented: bool) -> dict:
    """`heights` (maps covering the whole frame) with the reference's surface subtracted, and its provenance:
    `field_curvature` (None without a reference; else whether it was applied, why not, and the reference itself),
    `field_curvature_um` (the surface subtracted) when it was, and `warnings` when it was refused."""
    if ref is None:
        return {**heights, "field_curvature": None, "warnings": []}
    why = ref.refusal(objective, frame, channel, z_unit, oriented)
    prov = {"applied": not why, "why_not": why, "corner_um": ref.corner_um, "reference": ref.to_json()}
    if why:
        return {**heights, "field_curvature": prov,
                "warnings": [f"{FIELD_CURVATURE_NOTE} not corrected: {why}."]}
    surface = ref.surface(next(iter(heights.values())).shape)
    return {**{k: (h - surface).astype(np.float32) for k, h in heights.items()}, "field_curvature": prov,
            "field_curvature_um": surface, "warnings": []}


def field_curvature_text(result: dict) -> str:
    """One line on the field-curvature correction of a result, for the report."""
    fc = result.get("field_curvature")
    if not fc:
        return "not corrected (no reference)"
    if not fc["applied"]:
        return f"not corrected: {fc['why_not']}"
    ref = FieldCurvature.from_json(fc["reference"])
    return f"subtracted, reference {ref.describe()}"


def reconstruct(frames: Sequence[np.ndarray], z_labels: np.ndarray | None, objective: Objective, um_per_px: float,
                z_unit: str, z_um_per_frame: float | None = None, settings: ZSettings | None = None,
                progress=None, cancelled=None, sample_pos: np.ndarray | None = None,
                z_sign: int | None = None,
                color_frames: Sequence[np.ndarray] | None = None, field_curvature: FieldCurvature | None = None,
                focus_channel: str = "luma") -> dict:
    """frames: radiometrically corrected luma (uint8 or float32), all the same size; um_per_px is THEIR pixel size.
    A sequence that is not a list is taken to produce its frames when asked (live.SweepFrames decodes the camera's
    JPEG), so each is asked for as few times as possible.

    z_labels: physical z per frame (simulator ground truth or a motorised drive), or None for a hand sweep.
    z_um_per_frame: µm per source frame for this sweep; used only when z_labels is None.
    sample_pos: source frame number of each frame (default 0, 1, 2, ...); used only when z_labels is None.
    z_sign: +1 / -1 when the sweep direction is known (hand sweep); None = orientation unknown.
    color_frames: full-resolution colour (BGR or grey; uint8, uint16 or float on the 0..255 scale) image per frame,
    aligned with `frames`; when given, an all-in-focus colour image is fused with the same warps and weights and
    returned as `edf_rgb` (uint8 RGB).
    field_curvature: the objective's field-curvature reference; subtracted from the heights before any levelling when
    it belongs to this objective, frame size and `focus_channel` (the channel `frames` were measured on) and the
    heights are signed µm. Otherwise the heights stay as they are and `field_curvature` in the result says why.
    """
    st = settings or ZSettings()
    z_unit = units.canon(z_unit)
    t_all = time.perf_counter()
    timings: dict[str, float] = {}
    warnings: list[str] = []

    def check_cancel():
        if cancelled and cancelled():
            raise Cancelled()

    def step(name, frac, msg):
        check_cancel()
        if progress:
            progress(frac, msg)
        timings[name] = time.perf_counter()

    def done(name):
        timings[name] = round(time.perf_counter() - timings[name], 3)

    if len(frames) == 0:
        raise ValueError("empty sweep")
    H, W = frames[0].shape
    if z_labels is not None and len(z_labels) != len(frames):
        raise ValueError(f"{len(z_labels)} z labels for {len(frames)} frames")
    if color_frames is not None and len(color_frames) != len(frames):
        raise ValueError(f"{len(color_frames)} colour frames for {len(frames)} frames")
    if sample_pos is not None:
        sample_pos = np.asarray(sample_pos, np.float64)
        if len(sample_pos) != len(frames) or not np.all(np.isfinite(sample_pos)) or np.any(np.diff(sample_pos) <= 0):
            raise ValueError("sample positions must be finite, strictly increasing and one per frame")
    if z_sign not in (None, 1, -1):
        raise ValueError("z_sign must be +1, -1 or None")
    f = max(1.0, W / float(st.proc_width))
    pw, ph = round(W / f), round(H / f)
    f = W / pw
    um_proc = um_per_px * f

    # 1 ---- segmentation on small tiles -------------------------------------------------------------
    step("segment", 0.02, "Analysing sweep direction...")
    small_w = 320
    sw, sh = small_w, round(H * small_w / W)

    n_in = len(frames)
    # Frames that are decoded when asked for are kept at processing size (uint8, as cv2.resize gives it), so that no
    # later step but the fusion at capture resolution decodes them again.
    small = None if isinstance(frames, list) or frames[0].dtype != np.uint8 else np.empty((n_in, ph, pw), np.uint8)

    def tiles_of(i: int) -> np.ndarray:
        fr = frames[i]
        if fr.shape != (H, W):
            raise ValueError("frames of a sweep must all have the same size")
        if small is not None:
            small[i] = cv2.resize(fr, (pw, ph), interpolation=cv2.INTER_AREA)
        return tile_scores(cv2.resize(fr, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32), grid=6)

    tiles = []
    for tile in in_order(tiles_of, range(n_in), st.workers):
        check_cancel()
        tiles.append(tile)
    tiles = np.array(tiles)
    reversals: list[int] = []
    if z_labels is not None:
        z_all = np.asarray(z_labels, np.float64)
        a, b = sff.monotonic_segments_from_z(z_all)[0]
        idx = np.arange(a, b)
        z = z_all[idx]
        reversals = [int(e) for e in (a, b) if 0 < e < n_in]
        orientation, scale_used = "known", None
    else:
        # turnarounds and the choice of the pass at the density the detectors were made for; frame numbers of the sweep
        stride = sff.coarse_stride(n_in)
        reversals = [t * stride for t in sff.find_reversals(tiles[::stride])]
        # one pass, both turnaround frames included: the longest that takes the field through focus, because a longer
        # one that starts or stops at focus has no peak to fit there; the longest of all when none does
        edges = [0, *reversals, n_in - 1]
        passes = [(a, b + 1) for a, b in itertools.pairwise(edges)]
        through = [sff.completeness(tiles[a:b:stride]) >= sff.MIN_COMPLETENESS for a, b in passes]
        used = max(range(len(passes)), key=lambda k: (through[k], passes[k][1] - passes[k][0]))
        idx = np.arange(*passes[used])
        keep = moving_frames(tiles[idx], stride)
        pos = (sample_pos if sample_pos is not None else np.arange(n_in, dtype=np.float64))[idx]
        z = hand_sweep_z(pos, keep)
        idx = idx[keep]
        scale_used = z_um_per_frame or 1.0
        z = z * scale_used * (z_sign or 1)
        orientation = "stated" if z_sign else "unknown"
        if z_sign is None:
            warnings.append("Sweep direction unknown: heights are relative focus progression and the relief may be "
                            "inverted. State the direction (Z scale step) to fix the sign.")
        if z_unit == units.UM:
            warnings.append("Hand-sweep Z scale assumes a constant knob speed during the sweep.")
    # the turnaround the pass used starts at (the one it ends at, for the first pass)
    reversal_at = max((r for r in reversals if r <= int(np.min(idx))), default=reversals[0]) if reversals else None
    if reversal_at is not None:
        where = f"frame {reversals[0]}" if len(reversals) == 1 else (
            "frames " + ", ".join(map(str, reversals[:-1])) + f" and {reversals[-1]}")
        warnings.append(f"Focus direction reversed at {where}; used one monotonic part only, frames {int(np.min(idx))} "
                        f"to {int(np.max(idx))} ({len(idx)} of {n_in} frames)"
                        + ("; a stated direction refers to that pass." if z_labels is None else "."))
        if z_labels is None and not through[used]:
            warnings.append(f"No single pass between the turnarounds took {sff.MIN_COMPLETENESS:.0%} of the field "
                            "completely through focus; heights where focus lies at the end of the pass are missing or "
                            "unreliable. Sweep again in one direction.")
    if z_labels is not None and len(idx) > 1:
        # A motorised stage settles at each position, and frames keep arriving meanwhile: several frames share one z.
        # The peak fit runs over consecutive samples, so a window of them spanning one or two distinct z values has no
        # curvature to fit (a real capture went from 93 % to 8-18 % valid pixels). Keep the last, settled frame of each
        # run of unchanged z, as the hand-sweep path does for pauses (sff.drop_pauses).
        tol = 1e-4 * float(np.ptp(z)) if np.ptp(z) > 0 else 0.0
        last_of_run = np.append(np.abs(np.diff(z)) > tol, True)
        if not last_of_run.all():
            warnings.append(f"{int((~last_of_run).sum())} of {len(idx)} frames were taken while z had not changed; "
                            f"the last frame at each of the {int(last_of_run.sum())} positions was used.")
            idx, z = idx[last_of_run], z[last_of_run]
    if len(idx) < 7:
        raise ValueError(f"Too few usable frames in the sweep ({len(idx)}); sweep more slowly or further.")
    if z[-1] < z[0]:
        idx, z = idx[::-1], z[::-1]
    window = objective.focus_window_px(um_proc)
    psf_px = objective.psf_sigma_px(um_proc)
    halo = strip_halo_rows(st.measure, window, psf_px)
    n_all = len(idx)
    while True:  # a dense sweep that does not fit even in strips is thinned; one of COARSE_FRAMES or less is refused
        n = len(idx)
        try:
            n_strips = plan_strips(n, ph, pw, halo, available_memory_bytes(), st.memory_fraction, st.allow_tiling)
            break
        except MemoryError:
            if n <= sff.COARSE_FRAMES:
                raise
            idx, z = idx[::2], z[::2]
    if n < n_all:
        warnings.append(f"Too little free memory for all {n_all} frames of the sweep: {n}, evenly spread, were used. "
                        "The heights are noisier than with all of them.")
    done("segment")

    # 2 ---- registration at processing resolution -------------------------------------------------------
    step("register", 0.08, "Registering frames...")

    def proc_frame(k: int) -> np.ndarray:
        r = np.empty((ph, pw), np.float32)
        i = idx[k]
        r[...] = small[i] if small is not None else cv2.resize(frames[i], (pw, ph), interpolation=cv2.INTER_AREA)
        return r

    if n_strips == 1:
        proc = np.empty((n, ph, pw), np.float32)
        for k in range(n):
            proc[k] = proc_frame(k)
        small = None
        proc_seq = list(proc)
    else:  # strip-wise: no resident n x ph x pw float stack; frames are resized when a pair or a strip needs them
        proc_seq = OnDemandFrames(n, proc_frame)
    reg_factor = 2 if pw >= 480 else 1
    try:
        warps, pairs = register_sweep(proc_seq, factor=reg_factor, workers=st.workers, cancelled=cancelled,
                                      progress=(lambda q: progress(0.08 + 0.3 * q, "Registering frames..."))
                                      if progress else None,
                                      correct_breathing=st.correct_breathing,
                                      z=None if not st.correct_breathing else [float(v) for v in z], notes=warnings,
                                      stride=sff.coarse_stride(n))
    except RegistrationCancelled:
        raise Cancelled() from None
    eccs = np.array([p.ecc for p in pairs if p.ok])
    fails = int(sum(not p.ok for p in pairs))
    unobservable = int(sum(not p.observable for p in pairs))
    scales = [warp_scale_shift(Wk, (ph, pw))[0] for Wk in warps]
    if fails:
        warnings.append(f"{fails} of {len(pairs)} frame pairs fell back to translation-only registration"
                        + (f" ({unobservable} without observable motion; assumed still)." if unobservable else "."))
    if unobservable > 0.3 * len(pairs):
        warnings.append("Registration could not observe the motion of most frames (little texture): lateral "
                        "alignment is unsupported, treat the result with caution.")
    done("register")

    # 3 ---- focus volume, depth fit, fusion weights -----------------------------------------------------------
    step("focus", 0.4, "Computing focus volume...")
    support = np.ones((ph, pw), bool)
    for k in range(n):
        support &= warp_support((ph, pw), warps[k])
    # the focus window reaches window//2 px: pixels that close to unobserved border are not supported either
    r = window // 2
    support = cv2.erode(support.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)
    ran = set()

    def focus_of(img: np.ndarray) -> np.ndarray:
        fm, used = focus_map_backend(img, st.measure, window, psf_px, st.backend)
        ran.add(used)
        return contrast_normalise(fm, img, window)

    edf_proc = np.zeros((ph, pw), np.float32)

    if n_strips == 1:
        aligned = np.empty_like(proc)
        for k in range(n):
            warp_to_reference(proc[k], warps[k], out=aligned[k])
        del proc, proc_seq
        fv = np.empty_like(aligned)
        for k in range(n):
            if k % 16 == 0:
                check_cancel()
            fv[k] = focus_of(aligned[k])
        done("focus")

        # 4 ---- depth -------------------------------------------------------------------------------------
        step("depth", 0.5, "Fitting depth and confidence...")
        half_window = sff.peak_half_window(fv[:, ::sff.WIDTH_STRIDE, ::sff.WIDTH_STRIDE], z)
        fit = sff.fit_depth(fv, z, st.conf_threshold, half_window)
        wts = sff.softmax_weights_inplace(fv)  # fv is not needed any more: becomes the fusion weights
        del fv
        for k in range(n):
            edf_proc += wts[k] * aligned[k]
        del aligned

        def wts_of(j: int) -> np.ndarray:
            return wts[j]
    else:
        # Strip-wise (tiled) reconstruction to bound peak memory. Each strip of rows [y0, y1) is computed with
        # `halo` extra rows on each side (taken from the real frame, clamped at the image edge), so everything a
        # pixel's value depends on (focus window, filter reach) is present and the core rows equal the
        # full-frame computation. Per-pixel steps (fit, softmax weights, weighted sum) run per strip; spatially
        # global steps (support erosion above, refine_depth and everything after it) run once on the stitched
        # 2-D maps. The weights are kept for all frames as uint16 for the capture-resolution fusion.
        z_fit = np.empty((ph, pw), np.float32)
        z_raw = np.empty((ph, pw), np.float32)
        conf = np.empty((ph, pw), np.float32)
        z_noise = np.empty((ph, pw), np.float32)
        peak_idx = np.empty((ph, pw), np.int32)
        wts16 = np.empty((n, ph, pw), np.uint16)
        fwhm_samples = []
        # the peak-fit window is one number for the whole field (sff.peak_half_window), measured on the same pixels
        # as in the one-piece path; fitting each strip with its own would leave steps between strips
        m = sff.WIDTH_STRIDE
        sparse = np.empty((n, len(range(0, ph, m)), len(range(0, pw, m))), np.float32)
        full = np.empty((ph, pw), np.float32)
        for k in range(n):
            if k % 16 == 0:
                check_cancel()
            warp_to_reference(proc_frame(k), warps[k], out=full)
            sparse[k] = focus_of(full)[::m, ::m]
        half_window = sff.peak_half_window(sparse, z)
        del sparse, full
        for rows in np.array_split(np.arange(ph), n_strips):
            y0, y1 = int(rows[0]), int(rows[-1]) + 1
            r0, r1 = max(0, y0 - halo), min(ph, y1 + halo)
            core = slice(y0 - r0, y1 - r0)
            aligned = np.empty((n, r1 - r0, pw), np.float32)
            fv = np.empty_like(aligned)
            full = np.empty((ph, pw), np.float32)
            for k in range(n):
                if k % 16 == 0:
                    check_cancel()
                # the whole frame is warped (bit-identical to the one-piece path: a sub-frame warp differs in the
                # last bits of OpenCV's fixed-point coordinates) and only the strip's rows are kept
                warp_to_reference(proc_frame(k), warps[k], out=full)
                aligned[k] = full[r0:r1]
                fv[k] = focus_of(aligned[k])
            sfit = sff.fit_depth(fv[:, core], z, st.conf_threshold, half_window)
            w = sff.softmax_weights_inplace(fv[:, core])
            for k in range(n):
                edf_proc[y0:y1] += w[k] * aligned[k, core]
            wts16[:, y0:y1] = np.clip(np.rint(w * 65535.0), 0, 65535).astype(np.uint16)
            z_fit[y0:y1], z_raw[y0:y1], conf[y0:y1], peak_idx[y0:y1] = (sfit.z, sfit.z_raw, sfit.confidence,
                                                                          sfit.peak_index)
            z_noise[y0:y1] = sfit.z_noise
            fwhm_samples.append(sfit.fwhm_z_samples)
            del aligned, fv, w, sfit, full
        samples = np.concatenate(fwhm_samples)
        fwhm = float(np.nanmedian(samples)) if samples.size else float("nan")
        fit = sff.DepthFit(z_fit, z_raw, conf, peak_idx, fwhm, samples, z_noise)
        done("focus")
        step("depth", 0.5, "Fitting depth and confidence...")

        def wts_of(j: int) -> np.ndarray:
            return wts16[j].astype(np.float32) * np.float32(1.0 / 65535.0)

    fit.z[~support] = np.nan
    fit.confidence[~support] = 0.0
    check_cancel()
    height, used = sff.refine_depth(fit.z, fit.confidence, edf_proc, max(2, window // 2), fit.z_noise,
                                    backend=st.backend)
    ran |= used  # the guided filter can run on OpenCL even when the focus measure has no OpenCL version
    height[~support] = np.nan
    done("depth")

    # 5 ---- all-in-focus at capture resolution ---------------------------------------------------------
    step("edf", 0.62, "Fusing all-in-focus image...")
    acc = sff.EDFAccumulator((H, W))
    fine = None
    if st.fine_depth and f > 1.0 and half_window > 0 and np.isfinite(height).any():
        centre = np.where(np.isfinite(height), height, np.nanmedian(height)).astype(np.float32)
        fine = sff.FinePeak(cv2.resize(centre, (W, H), interpolation=cv2.INTER_LINEAR), half_window)
        window_f, psf_f = objective.focus_window_px(um_per_px), objective.psf_sigma_px(um_per_px)
    for j, full_frame in enumerate(in_order(lambda i: frames[i], idx, st.workers)):
        check_cancel()
        Wf = rescale_warp(warps[j], f)
        fr = warp_to_reference(full_frame.astype(np.float32), Wf)
        if fine is not None:
            fm, used = focus_map_backend(fr, st.measure, window_f, psf_f, st.backend)
            ran.add(used)
            fine.add(contrast_normalise(fm, fr, window_f), z[j])
        acc.add(fr, cv2.resize(wts_of(j), (W, H), interpolation=cv2.INTER_LINEAR))
        if progress and j % 8 == 0:
            progress(0.62 + 0.23 * j / n, "Fusing all-in-focus image...")
    edf = np.clip(acc.result(), 0, 255).astype(np.float32)

    fine_share = None
    if fine is not None:
        fine_offset, fine_noise = fine.result()
        height, fine_share = sff.add_fine_detail(height, fine_offset, fine_noise, max(2, window // 2))
        del fine
    # only now: the second fit looks for the focus where it is, which is on the curved surface
    curvature = _subtract_field_curvature({"height": height, "height_raw": fit.z_raw}, field_curvature, objective.name,
                                          (H, W), focus_channel, z_unit, orientation in ("known", "stated"))
    warnings += curvature.pop("warnings")
    height, z_raw_map = curvature.pop("height"), curvature.pop("height_raw")

    # colour all-in-focus fusion with the same warps and weights
    edf_rgb = None
    if color_frames is not None:
        acc_rgb = sff.EDFAccumulator((H, W, 3))
        for j, colour in enumerate(in_order(lambda i: color_frames[i], idx, st.workers)):
            check_cancel()
            # one conversion to 0..255 RGB (uint16 / 257, grey -> 3 channels): calibration.bgr_to_rgb_u8
            c_fr = bgr_to_rgb_u8(colour).astype(np.float32)
            Wf = rescale_warp(warps[j], f)
            acc_rgb.add(warp_to_reference(c_fr, Wf),
                        cv2.resize(wts_of(j), (W, H), interpolation=cv2.INTER_LINEAR))
            if progress and j % 8 == 0:
                progress(0.84 + 0.04 * j / n, "Fusing the colour all-in-focus image...")
        edf_rgb = np.clip(np.rint(acc_rgb.result()), 0, 255).astype(np.uint8)
        del acc_rgb
    del acc
    done("edf")

    # 6 ---- metrology ---------------------------------------------------------------------------------
    step("metrology", 0.88, "Surface metrology...")
    m = metrology.analyze(height, edf_proc, um_proc, z_unit, objective.lateral_cutoff_um, st.form_order,
                          st.lam_s_um, st.lam_c_um)
    warnings += m.pop("warnings")
    done("metrology")

    # DOF ruler (only meaningful for an uncalibrated hand sweep): theoretical FWHM / measured FWHM in frames. The
    # numerator is a model estimate (sff.theoretical_fwhm_um), so the result is an ESTIMATE of um/frame, never a calibration.
    dof_ruler = None
    if z_labels is None and np.isfinite(fit.fwhm_z_median) and fit.fwhm_z_median > 0:
        fw_um = sff.theoretical_fwhm_um(objective, um_proc, lambda im: focus_map(im, st.measure, window, psf_px),
                                       edf_proc)
        if fw_um is not None:
            dof_ruler = fw_um / (fit.fwhm_z_median / scale_used)

    timings["total"] = round(time.perf_counter() - t_all, 3)
    if progress:
        progress(1.0, f"Done in {timings['total']:.1f} s")
    return {
        **m,
        "edf": edf, "edf_proc": edf_proc.astype(np.float32), "edf_rgb": edf_rgb,
        "height": height, "height_raw": z_raw_map, **curvature, "focus_channel": focus_channel,
        "confidence": fit.confidence, "support": support, "um_per_px_capture": um_per_px, "objective": objective.name,
        "objective_spec": objective.to_dict(),
        "frames_in": n_in, "frames_used": int(n), "reversal_at": reversal_at,
        "reversals": reversals,
        "z_first": float(z[0]), "z_last": float(z[-1]), "fwhm_z": fit.fwhm_z_median,
        "z_orientation": orientation, "z_sign": z_sign if z_labels is None else None,
        "z_um_per_frame_used": scale_used if z_labels is None and z_unit == units.UM else None,
        "dof_ruler_um_per_frame": dof_ruler, "ecc_mean": float(eccs.mean()) if eccs.size else None,
        "ecc_min": float(eccs.min()) if eccs.size else None, "registration_fallbacks": fails,
        "registration_unobservable": unobservable, "support_fraction": float(support.mean()), "n_strips": n_strips,
        "breathing_scale_range": float(max(scales) - min(scales)), "focus_window_px": window,
        "fine_detail_share": fine_share,
        "measure": st.measure, "backend": "+".join(sorted(ran)), "timings": timings, "warnings": warnings,
        "frame_indices": idx.tolist(), "z_values": z.tolist(),
        "sample_positions": (None if z_labels is not None else
                             [float(v) for v in (sample_pos if sample_pos is not None else np.arange(n_in))[idx]]),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }



def _unsigned_field_curvature(ref: FieldCurvature | None, objective: Objective, r: dict) -> dict:
    """The refusal of a reference for a stepped sweep `r` whose direction was not stated (reconstruct sees z labels
    and cannot know that their sign was assumed)."""
    return _subtract_field_curvature({}, ref, objective.name, r["edf"].shape[:2], r["focus_channel"], r["z_unit"],
                                     oriented=False)


STEPPED_MIN_PAUSES = 7  # the depth fit needs this many z positions (reconstruct's own floor)
# more pauses than this taken as one stop split in two although frames show a turn between the halves: the dial
# travel does not fit and is not used
STEPPED_MAX_SPLIT_FRACTION = 0.1
STEPPED_TRAVEL_TOLERANCE = 0.3  # steps: a dial travel further than this from a whole number of steps is flagged


def reconstruct_stepped(frames: Sequence[np.ndarray], step_um: float, objective: Objective, um_per_px: float,
                        z_sign: int | None = None, settings: ZSettings | None = None, progress=None, cancelled=None,
                        color_frames: Sequence[np.ndarray] | None = None, min_still: int = sff.PLATEAU_MIN_STILL,
                        step_source: str = "", travel_um: float | None = None, positions=None,
                        field_curvature: FieldCurvature | None = None, focus_channel: str = "luma",
                        stride: int = 1) -> dict:
    """A stepped hand sweep: the user turns the fine focus by the same number of scale divisions, lets go, waits, and
    turns again. Each pause (sff.find_plateaus) is one z position, `step_um` apart (the knob's µm per division times
    the divisions per step), so the heights do not depend on how fast or evenly the knob was turned.

    The frames of a pause, except its first (it may still carry the end of the movement), are averaged into one frame
    and reconstructed with z labels k * step_um * sign. Pauses missed while the view is far out of focus shift every
    later z by one step, which moves the whole relief but does not change it; a turn that is not the stated size
    changes the scale of everything above it, and nothing in the images can tell. z_sign: +1 the focal plane moved up
    (toward the objective), -1 down, None unknown (the relief may be inverted; the result says so).

    travel_um: the sweep's travel read on a dial indicator (reading at Finish minus at Start), or None. It fixes the
    number of stops, travel / step + 1; stops that left no pause in the images (nothing in focus, usually between two
    surfaces at a high magnification) are put back where the sweep spent the time for them (sff.place_unseen_stops),
    so the pauses on both sides keep their true distance. positions: capture time of each frame (camera frame
    numbers), for those durations; default the frame index.
    field_curvature, focus_channel: as in reconstruct; not subtracted while z_sign is None.

    stride: look for the pauses on every stride-th frame only; the averages still take every frame of a pause. More
    frames per pause split more pauses in two, fewer lose the short ones, so neither is right for every sweep. The app
    passes live.SweepCapture.pause_stride.
    """
    if not (step_um > 0 and math.isfinite(step_um)):
        raise ValueError("the step must be a positive number of µm")
    if z_sign not in (None, 1, -1):
        raise ValueError("z_sign must be +1, -1 or None")
    if progress:
        progress(0.01, "Finding the pauses of the stepped sweep...")
    pl = sff.find_plateaus(frames[::stride], min_still)
    if len(pl.runs) < STEPPED_MIN_PAUSES:
        raise ValueError(f"Found {len(pl.runs)} pauses in {len(frames)} frames; a stepped sweep needs at least "
                         f"{STEPPED_MIN_PAUSES}. Turn the knob by the step, let go for about a second "
                         f"(at least {min_still * stride} frames), and repeat through focus.")

    def frames_of(a, b):  # every frame between the first and the last still one the detector looked at
        return a * stride, (b - 1) * stride + 1

    def mean_of(seq, a, b):
        lo, hi = frames_of(a + 1 if b - a > 1 else a, b)
        acc = np.asarray(seq[lo], np.float64)
        for i in range(lo + 1, hi):
            acc = acc + np.asarray(seq[i], np.float64)
        return (acc / (hi - lo)).astype(np.float32)

    avg = [mean_of(frames, a, b) for a, b in pl.runs]
    avg_c = [mean_of(color_frames, a, b) for a, b in pl.runs] if color_frames is not None else None
    pos = np.arange(len(frames), dtype=np.float64) if positions is None else np.asarray(positions, np.float64)
    if len(pos) != len(frames):
        raise ValueError(f"{len(pos)} positions for {len(frames)} frames")
    pos = pos[::stride]  # of the frames the pauses are counted in
    stop_warn = []
    if travel_um is not None:
        if not (travel_um > 0 and math.isfinite(travel_um)):
            raise ValueError("the dial travel must be a positive number of µm")
        n_steps = travel_um / step_um
        n_stops = round(n_steps) + 1
        if abs(n_steps - round(n_steps)) > STEPPED_TRAVEL_TOLERANCE:
            stop_warn.append(f"The dial travel {travel_um:g} µm is {n_steps:.2f} steps of {step_um:g} µm, not a whole "
                             "number: a stop was not the stated size, or the travel was misread.")
        stops = sff.place_unseen_stops(pl.runs, pos, n_stops)
        same = np.diff(stops) == 0
        shared = int(np.sum(same))
        doubtful = int(np.sum(same & ~sff.without_turn(pl.runs, pos)))  # split although frames show a turn between
        unseen = n_stops - len(np.unique(stops))
        if doubtful > max(1, STEPPED_MAX_SPLIT_FRACTION * len(pl.runs)):
            stop_warn.append(f"The dial travel {travel_um:g} µm ({n_stops} stops of {step_um:g} µm) does not fit the "
                             f"{len(pl.runs)} pauses seen: {doubtful} of them, with turning time between them, would "
                             "have to be one stop split in two. It was not used; heights take one step per pause. "
                             "Check the dial reading and the step.")
            stops = np.arange(len(pl.runs))
            shared = unseen = 0
        if unseen:
            stop_warn.append(f"Dial travel {travel_um:g} µm = {n_stops} stops of {step_um:g} µm; {len(pl.runs)} "
                             f"pauses were seen and {unseen} stops were not (nothing in focus there to show them). "
                             "Those were put where the sweep spent the time for them; each one put in the wrong gap "
                             "between two pauses changes the heights across that gap by one step.")
        if shared:
            stop_warn.append(f"{shared} pause(s) came sooner after the previous one than a turn takes and were "
                             f"taken as one stop split in two ({shared - doubtful} with no frame between the halves).")
    else:
        stops = np.arange(len(pl.runs))
    z = stops.astype(np.float64) * step_um * (z_sign or 1)
    _log.info("stepped sweep: %d pauses at frames %s (positions %s), stops %s, step %g um, travel %s",
              len(pl.runs), [list(frames_of(*p)) for p in pl.runs], [float(pos[a]) for a, _ in pl.runs], stops.tolist(), step_um,
              travel_um)
    r = reconstruct(avg, z, objective, um_per_px, units.UM, settings=settings, progress=progress,
                    cancelled=cancelled, color_frames=avg_c, field_curvature=field_curvature if z_sign else None,
                    focus_channel=focus_channel)
    warn = [f"Stepped sweep: {len(pl.runs)} pauses found in {len(frames)} frames, taken as {step_um:g} µm apart"
            + (f" ({step_source})" if step_source else "") + ". "
            + (f"Stops numbered with the dial travel ({travel_um:g} µm)." if travel_um is not None else
               "If you turned the knob a different number of times, pauses were missed (between two surfaces this "
               "changes the step between them; give the dial travel) or a turn was not the stated size.")]
    warn += stop_warn
    if z_sign is None:
        warn.append("Sweep direction unknown: the relief may be inverted. State the direction (Z scale step).")
        unsigned = _unsigned_field_curvature(field_curvature, objective, r)
        warn += unsigned.pop("warnings")
        r = {**r, **unsigned}
    used = [pl.runs[i] for i in r["frame_indices"]]
    return {**r, "warnings": warn + r["warnings"], "z_orientation": "stated" if z_sign else "unknown",
            "z_sign": z_sign, "z_mode": "stepped", "z_step_um": float(step_um), "z_step_source": step_source,
            "stepped_pauses": [list(frames_of(*p)) for p in pl.runs], "stepped_stops": stops.tolist(),
            "stepped_pause_positions": [float(pos[a]) for a, _ in pl.runs], "z_travel_um": travel_um,
            "frames_in": len(frames),
            "frame_indices": [a * stride for a, _ in used]}



def reconstruct_marked_stops(stops: list[np.ndarray], step_um: float, objective: Objective, um_per_px: float,
                             z_sign: int | None = None, settings: ZSettings | None = None, progress=None,
                             cancelled=None, color_stops: list[np.ndarray] | None = None, step_source: str = "",
                             travel_um: float | None = None, field_curvature: FieldCurvature | None = None,
                             focus_channel: str = "luma") -> dict:
    """A stepped hand sweep whose stops the user marked one by one (Enter at each stop, live.LiveEngine.mark_stop):
    `stops` holds one image per stop (the average of its frames), in order, `step_um` apart. Nothing is detected
    or guessed: stop k is at z = k * step_um * sign. The dial travel, when given, is only checked: travel / step
    should be the number of marked stops less one, else the result says that a stop was marked twice or missed,
    or a turn was not the stated size. z_sign, field_curvature and focus_channel as in reconstruct_stepped."""
    if not (step_um > 0 and math.isfinite(step_um)):
        raise ValueError("the step must be a positive number of µm")
    if z_sign not in (None, 1, -1):
        raise ValueError("z_sign must be +1, -1 or None")
    if len(stops) < STEPPED_MIN_PAUSES:
        raise ValueError(f"{len(stops)} stop(s) were marked; a stepped capture needs at least {STEPPED_MIN_PAUSES}. "
                         "At each stop let go of the knob and press Enter, then wait for 'Stop captured'.")
    warn = [f"Stepped capture: {len(stops)} stops marked by hand, taken as {step_um:g} µm apart"
            + (f" ({step_source})" if step_source else "") + "."]
    if travel_um is not None:
        if not (travel_um > 0 and math.isfinite(travel_um)):
            raise ValueError("the dial travel must be a positive number of µm")
        n_steps = travel_um / step_um
        if abs(n_steps - (len(stops) - 1)) > STEPPED_TRAVEL_TOLERANCE:
            warn.append(f"{len(stops)} stops were marked ({len(stops) - 1} steps), but the dial travel {travel_um:g} "
                        f"µm is {n_steps:.2f} steps of {step_um:g} µm: a stop was marked twice or missed, or a turn "
                        "was not the stated size. Heights take one step per marked stop.")
    if z_sign is None:
        warn.append("Sweep direction unknown: the relief may be inverted. State the direction (Z scale step).")
    z = np.arange(len(stops), dtype=np.float64) * step_um * (z_sign or 1)
    _log.info("stepped capture: %d marked stops, step %g um, travel %s", len(stops), step_um, travel_um)
    r = reconstruct([np.asarray(f, np.float32) for f in stops], z, objective, um_per_px, units.UM, settings=settings,
                    progress=progress, cancelled=cancelled, color_frames=color_stops,
                    field_curvature=field_curvature if z_sign else None, focus_channel=focus_channel)
    if z_sign is None:
        unsigned = _unsigned_field_curvature(field_curvature, objective, r)
        warn += unsigned.pop("warnings")
        r = {**r, **unsigned}
    return {**r, "warnings": warn + r["warnings"], "z_orientation": "stated" if z_sign else "unknown",
            "z_sign": z_sign, "z_mode": "stepped", "z_step_um": float(step_um), "z_step_source": step_source,
            "stepped_marked": len(stops), "stepped_stops": list(range(len(stops))), "z_travel_um": travel_um,
            "frames_in": len(stops)}

# every array of heights a result can hold, scaled together by rescale_heights; height_reconstructed (the height before
# the GUI's height tools) is among them, so "Reset height tools" restores it in the new scale
HEIGHT_ARRAYS = ("height", "height_raw", "height_reconstructed")


def rescale_heights(result: dict, factor: float, new_unit: str, settings: ZSettings | None = None,
                    field_curvature: FieldCurvature | None = None, oriented: bool | None = None) -> dict:
    """A new result with every height scaled by `factor` (sign included) and metrology recomputed.

    Used when the user states the travel or direction of a hand sweep after it was reconstructed. All height
    operators (form removal, Gaussian filters, 3-point levelling, exclusion masks) are linear or commute with a
    scale, so scaling the fitted depth, and the depth from before the height tools, is exact.

    The field curvature is a property of the optics in µm and does not scale with this sweep: what was subtracted is
    added back first, and the reference is subtracted from the rescaled heights, if they are signed µm. field_curvature:
    the reference to use, default the one the result was given at reconstruction. oriented: whether the direction is
    known after the rescale (default: as in the result). A plane that a height tool removed stays removed, but it was
    chosen on the old heights; level again if the points must read exactly zero.
    """
    if not np.isfinite(factor) or factor == 0:
        raise ValueError("scale factor must be finite and non-zero")
    out = dict(result)
    before = result.get("field_curvature_um")
    prov = result.get("field_curvature")
    heights = {k: ((result[k] + before if isinstance(before, np.ndarray) else result[k]) * factor).astype(np.float32)
               for k in HEIGHT_ARRAYS if isinstance(result.get(k), np.ndarray)}
    if field_curvature is None and prov:
        field_curvature = FieldCurvature.from_json(prov["reference"])
    if oriented is None:
        oriented = result.get("z_orientation") in ("known", "stated")
    out.pop("field_curvature_um", None)
    curvature = _subtract_field_curvature(heights, field_curvature, result["objective"],
                                          result["edf"].shape[:2] if field_curvature is not None else (0, 0),
                                          result.get("focus_channel", "luma"), units.canon(new_unit), oriented)
    curvature_warn = curvature.pop("warnings")
    out.update(curvature)
    z_vals = [v * factor for v in result.get("z_values", [])]
    if factor < 0:
        z_vals.reverse()
        if isinstance(result.get("frame_indices"), list):
            out["frame_indices"] = list(reversed(result["frame_indices"]))
        if isinstance(result.get("sample_positions"), list):
            out["sample_positions"] = list(reversed(result["sample_positions"]))
    out["z_values"] = z_vals
    if "z_first" in result:  # keep z ascending, as reconstruct returns it
        a, b = result["z_first"] * factor, result["z_last"] * factor
        out["z_first"], out["z_last"] = min(a, b), max(a, b)
    if isinstance(result.get("fwhm_z"), (int, float)) and np.isfinite(result["fwhm_z"]):
        out["fwhm_z"] = float(result["fwhm_z"]) * abs(factor)
    # The scale/direction provenance describes the new sweep, not the old one: a negative factor flips the
    # stated direction, and the µm-per-frame / µm-per-step scales grow with |factor|. `z_orientation` needs
    # no change: a stated direction stays stated (only its sign flips), an unknown/known one stays that way.
    # `dof_ruler_um_per_frame` is deliberately untouched: its numerator and denominator scale together.
    if isinstance(result.get("z_um_per_frame_used"), (int, float)):
        out["z_um_per_frame_used"] = float(result["z_um_per_frame_used"]) * abs(factor)
    if isinstance(result.get("z_step_um"), (int, float)):
        out["z_step_um"] = float(result["z_step_um"]) * abs(factor)
    if factor < 0 and result.get("z_sign") is not None:
        out["z_sign"] = -result["z_sign"]
    rep_cleared = any(k in out for k in ("sigma_inst", "repeat_offset", "repeat_overlap", "sigma_inst_lt_Sq_over_10"))
    for k in ("sigma_inst", "repeat_offset", "repeat_overlap", "sigma_inst_lt_Sq_over_10"):
        out.pop(k, None)
    out["z_unit"] = units.canon(new_unit)
    st = settings or ZSettings()
    from .objectives import resolve_result
    lam_s = result.get("lambda_s_requested_um")
    if lam_s is None:
        if any("No S-filter: the default" in n for n in result.get("filter_notes", [])):
            lam_s = None
        else:
            lam_s = result.get("lambda_s_um")
    lam_c = result.get("lambda_c_requested_um", result.get("lambda_c_um", 0.0))
    m = metrology.analyze(out["height"], out["edf_proc"], out["um_per_px"], out["z_unit"],
                          resolve_result(out).lateral_cutoff_um, out.get("form_order", st.form_order),
                          lam_s, lam_c)
    for k in metrology.PARAMETER_KEYS:
        out.pop(k, None)
    metro_warn = m.pop("warnings")
    out.update(m)
    extra_warn = (["Repeatability cleared: Z scale of this sweep was changed after comparison."]
                  if rep_cleared else [])
    out["warnings"] = [w for w in result.get("warnings", []) if not metrology.is_metrology_warning(w)
                       and "Sweep direction unknown" not in w and not w.startswith(FIELD_CURVATURE_NOTE)
                       ] + curvature_warn + extra_warn + metro_warn
    return out
