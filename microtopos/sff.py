"""Shape from focus: sweep segmentation, sub-frame depth fitting in z, confidence, edge-aware refinement,
all-in-focus fusion and the experimental depth-of-field ruler."""

from __future__ import annotations

import itertools
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

# ---------------------------------------------------------------------------------------------- segmentation


def monotonic_segments_from_z(z: np.ndarray, min_len: int = 5) -> list[tuple[int, int]]:
    """Split known z labels at direction reversals; pauses (dz == 0) inherit the previous direction."""
    dz = np.sign(np.diff(z))
    for i in range(1, len(dz)):
        if dz[i] == 0:
            dz[i] = dz[i - 1]
    cuts = [0] + [i + 1 for i in range(1, len(dz)) if dz[i] * dz[i - 1] < 0] + [len(z)]
    segs = [(a, b) for a, b in itertools.pairwise(cuts) if b - a >= min_len]
    return sorted(segs, key=lambda s: s[1] - s[0], reverse=True) or [(0, len(z))]


# Largest mirror / travel ratio (see _mirror_travel) at which a turnaround located from focus peaks that include a
# maximum at the first or last frame is accepted. Such a maximum is also what a single pass that starts or ends
# sharp on another layer (dust, a cover slip) shows in every tile, so it needs the mirror evidence a peak inside the
# sweep does not. Measured on simulated hand sweeps (seeds 10-25, 10x / 0.25 and 40x / 0.85, tremor on): true
# turnarounds 0.08-0.39; the single passes with a decaying layer at either end of tests/test_reported_bugs.py B8
# (30-300 % of the surface's contrast) 0.62-0.80. Not every such single pass scores that high: on synthetic tile
# curves (36 tiles, 25-70 frames, focus gain 5-50, an end layer of 0.3-3 x the gain decaying over 1.5-6 frames)
# 3 of 600 and 2 of 400 random draws still score 0.42-0.50 at or past the end midpoint and are accepted as a
# turnaround (two are kept as strict known failures in tests/test_reconstruction_regressions.py); true turnarounds of
# the same synthetic family score at most 0.12. find_optical_reversal searches every frame without peak evidence and
# keeps its stricter 0.35.
BOUNDARY_PEAK_MIRROR_MAX = 0.5


def _mirror_travel(v: np.ndarray, t: int, cap: int) -> tuple[float, float]:
    """Mean distance between the standardised tile vectors of frames t-m and t+m (mirror) and of t-m and t
    (travel), over m = 1 .. min(t, n-1-t, cap). At a turnaround mirror is small while travel is not."""
    arm = min(t, len(v) - 1 - t, cap)
    m = np.arange(1, arm + 1)
    return (float(np.linalg.norm(v[t - m] - v[t + m], axis=1).mean()),
            float(np.linalg.norm(v[t - m] - v[t], axis=1).mean()))


def find_optical_reversal(tiles: np.ndarray, min_arm: int = 4) -> int | None:
    """Turnaround index of a sweep with unknown z, from per-tile focus vectors (n_frames x n_tiles).

    At a reversal at T, frame T-m and T+m see the same focus plane, so their tile vectors match while
    frames T-m and T differ. A pause makes both distances small and is therefore not mistaken for one.
    """
    n = len(tiles)
    if n < 2 * min_arm + 1:
        return None
    v = np.log(tiles + 1e-6)
    v = (v - v.mean(0)) / (v.std(0) + 1e-6)
    noise = np.median(np.linalg.norm(np.diff(v, axis=0), axis=1)) + 1e-6
    best, best_score = None, 0.35
    for t in range(min_arm, n - min_arm):
        mirror, travel = _mirror_travel(v, t, 12)
        if travel < 3 * noise:
            continue
        score = mirror / travel
        if score < best_score:
            best, best_score = t, score
    return best


def _sharpest_at(v: np.ndarray, t: int, cap: int = 12) -> bool:
    """Whether most tiles are sharper at frame t than on average over the frames around it (v as in _mirror_travel).

    A pass through focus looks like that, and where the specimen is flat it is as symmetric about t as a turnaround
    is, so the mirror distance cannot tell the two apart. At a turnaround outside the focus planes tiles are at
    their blurriest instead."""
    arm = min(t, len(v) - 1 - t, cap)
    return arm > 0 and float(np.median(v[t] - v[t - arm:t + arm + 1].mean(0))) > 0


def _midpoint_tolerance(n: int) -> float:
    """Frames within which per-tile turnaround midpoints count as agreeing (n frames in the sweep)."""
    return max(3.0, 0.06 * n)


def _agreeing_median(mids: list[float], n: int, n_tiles: int) -> float | None:
    """Median turnaround of the per-tile midpoints when enough tiles give one and most of them agree."""
    if len(mids) < max(3, 0.25 * n_tiles):
        return None
    mids_a = np.array(mids)
    med = float(np.median(mids_a))
    if (np.abs(mids_a - med) <= _midpoint_tolerance(n)).mean() < 0.6:
        return None
    return med


def find_reversal(tiles: np.ndarray, min_prominence: float = 0.5, min_arm: int = 4) -> int | None:
    """Turnaround index from tiles that come into focus twice (forward pass and return pass).

    For each tile with two clear focus peaks at frames a < b, the turnaround lies near (a + b) / 2.
    A tile with two height levels can also show two peaks, so a reversal is accepted only when such
    midpoints agree across many tiles; the estimate is then refined with the mirror score.

    Tiles in focus three times or more leave open which peaks belong to one turnaround. In a sweep that turned back
    once the first and the last peak do (a tile with two heights peaks twice on each pass); in one that turned back
    twice their midpoint lies inside the middle pass, and the turnarounds are the midpoints of the first two and of
    the last two peaks. Each of the three is tried; one where the tiles are not at their sharpest is preferred, then
    the one whose surroundings mirror best. This function returns one turnaround; find_reversals finds all of them.

    When the user turns back and stops near focus, the return pass's peak is the last frame: the curve is still
    rising there. Such an end maximum (or a start maximum, for a sweep that starts near focus) counts as a peak
    when it is prominent, but only if peaks inside the sweep did not already decide, and only if the frames
    around the turnaround mirror each other (BOUNDARY_PEAK_MIRROR_MAX), because a single pass that starts or ends
    sharp on another layer has the same maximum in every tile. Its midpoint (a + last) / 2 is a lower bound of the
    turnaround (the return peak lies at or beyond the last frame), so the search extends towards that end. Tiles with
    a maximum at both ends and one peak between them were in focus three times: each end gives a turnaround with the
    peak between, and the one that mirrors better is returned.
    """
    from scipy.signal import find_peaks

    n = len(tiles)
    lt = np.log(tiles + 1e-6)
    mids: tuple[list[float], ...] = ([], [], [])  # per tile: first and last peak, first two peaks, last two peaks
    from_start, to_end = [], []  # tiles with a maximum at both ends: midpoint of the inner peak and each of them
    mids_ends, sides = [], [0, 0]  # sides: tiles whose second peak is the first / the last frame
    for j in range(lt.shape[1]):
        tr = np.convolve(np.pad(lt[:, j], 1, mode="edge"), np.ones(3) / 3, mode="valid")
        pk, _ = find_peaks(tr, prominence=min_prominence, distance=4)
        if len(pk) >= 2:
            for pairs, a, b in zip(mids, (0, 0, -2), (-1, 1, -1), strict=True):
                pairs.append(0.5 * (pk[a] + pk[b]))
            mids_ends.append(mids[0][-1])
            continue
        # a maximum at either end of the sweep is a peak of the curve mirrored about that end (full reflection,
        # so its prominence is measured against the trough on its one real side)
        pe, _ = find_peaks(np.pad(tr, n - 1, mode="reflect"), prominence=min_prominence, distance=4)
        pe = np.unique(pe[(pe >= n - 1) & (pe <= 2 * n - 2)] - (n - 1))
        if len(pe) == 2 and len(pk) == 1 and (pe[0] == 0) != (pe[1] == n - 1):  # one inner peak, one end
            mids_ends.append(0.5 * (pe[0] + pe[1]))
            sides[int(pe[1] == n - 1)] += 1
        elif len(pe) == 3 and len(pk) == 1:  # one inner peak, both ends
            from_start.append(0.5 * (pe[0] + pe[1]))
            to_end.append(0.5 * (pe[1] + pe[2]))
    v = (lt - lt.mean(0)) / (lt.std(0) + 1e-6)
    found, found_rank = None, (True, np.inf)
    for med in dict.fromkeys(_agreeing_median(pairs, n, lt.shape[1]) for pairs in mids):
        if med is None:
            continue
        best, best_s, score = round(med), np.inf, np.inf
        for t in range(max(2, int(med) - 6), min(n - 2, int(med) + 7)):
            s, travel = _mirror_travel(v, t, 15)
            if s < best_s:
                best, best_s, score = t, s, s / max(travel, 1e-12)
        rank = (_sharpest_at(v, best), score)
        if found is None or rank < found_rank:
            found, found_rank = best, rank
    if found is not None:
        return found
    best, best_score = None, BOUNDARY_PEAK_MIRROR_MAX
    for ends, (at_start, at_end) in ((mids_ends, sides), (from_start, (1, 0)), (to_end, (0, 1))):
        med = _agreeing_median(ends, n, lt.shape[1])
        if med is None or n < 2 * min_arm + 1:
            continue
        # unless start maxima dominate, the midpoint is a lower bound of the turnaround (the return peak lies at or
        # beyond the last frame): search no further below it than the midpoints themselves may disagree
        lo = min_arm if at_start > at_end else max(min_arm, int(np.floor(med - _midpoint_tolerance(n))))
        hi = n - min_arm if at_end > at_start else min(n - min_arm, int(med) + 7)
        for t in range(lo, hi):
            mirror, travel = _mirror_travel(v, t, 12)
            score = mirror / max(travel, 1e-12)
            if score < best_score:
                best, best_score = t, score
    if best is not None:
        return best
    return find_optical_reversal(tiles)


def find_reversals(tiles: np.ndarray) -> list[int]:
    """Every turnaround of a sweep with unknown z, in frame order: find_reversal, then the same search in the parts
    on either side of what it found, until no part holds another one.

    Within a part, a turnaround where the tiles are at their sharpest is not accepted: on a flat specimen it is the
    focus crossing of one pass, and cutting there would halve a good pass. A sweep that turns back a second time
    right at focus is therefore not split there."""
    first = find_reversal(tiles)
    if first is None:
        return []
    turns, parts = [first], [(0, first + 1), (first, len(tiles))]
    while parts:
        a, b = parts.pop()
        t = find_reversal(tiles[a:b])
        if t is None or not 0 < t < b - a - 1:
            continue
        lt = np.log(tiles[a:b] + 1e-6)
        if _sharpest_at((lt - lt.mean(0)) / (lt.std(0) + 1e-6), t):
            continue
        turns.append(a + t)
        parts += [(a, a + t + 1), (a + t, b)]
    return sorted(turns)


# A focus movement is a usable sweep once at least this fraction of the field went blurry -> sharp -> blurry.
# The live engine, the GUI and the batch tool all decide through this constant (live.SweepCapture.usable), and
# zstack.reconstruct picks the pass of a sweep that turned back by it.
MIN_COMPLETENESS = 0.5


def completeness(tiles) -> float:
    """Fraction of field tiles that went blurry -> sharp -> blurry at some point during the sweep.

    A tile counts if some frame k is clearly sharper (> 0.3 in log energy) than the blurriest frame before it
    AND than the blurriest frame after it. Later refocusing (sharp again at the end) does not undo that.
    """
    if len(tiles) < 5:
        return 0.0
    t = np.log(np.asarray(tiles) + 1e-6)
    before = np.minimum.accumulate(t, axis=0)
    after = np.minimum.accumulate(t[::-1], axis=0)[::-1]
    ok = ((t - before) > 0.3) & ((t - after) > 0.3)
    return float(np.mean(ok.any(axis=0)))


@dataclass
class Plateaus:
    """The still runs of a stepped sweep (sff.find_plateaus): frame index ranges [a, b), in capture order."""

    runs: list[tuple[int, int]]
    change: np.ndarray  # focus change of each frame from the one before (change[0] = 0), in units of the threshold
    noise: float  # the still-frame change level the threshold was derived from
    moves: list[int]  # frames between consecutive runs (how long each turn of the knob took)


# What a denser sweep must not change is computed on the sweep thinned 2:1 until it has at most this many frames:
# reversals, the pauses of a live capture, and the chain the frames are registered along. The detectors' limits count
# frames (smoothing over 3, peaks at least 4 apart, 3 still frames make a pause) and were chosen on sweeps the live
# engine had thinned to 120-240 frames. On every frame of a longer one they misfire: a real single pass of 749 frames
# (MikrOkular, 10x, 2026-12-04) got a reversal in its middle (none when thinned 2:1 or 4:1), and a simulated stepped
# sweep of 763 frames got 44 pauses for its 37 stops (31 to 36 at 4:1). The depth fit and the averages of a stop use
# every frame.
COARSE_FRAMES = 240


def coarse_stride(n: int) -> int:
    """Every how many frames of an n-frame sweep that thinned sweep takes (a power of two)."""
    s = 1
    while math.ceil(n / s) > COARSE_FRAMES:
        s *= 2
    return s


# A frame belongs to a pause when its focus change from each of the PLATEAU_LAGS frames before it stays below
# PLATEAU_NOISE_FACTOR times the still level. The still level is a low percentile of all the frame-to-frame changes,
# because in a stepped sweep most frames are still. Comparing over two frames as well as one catches a turn that is
# spread thinly over several frames. Measured on the MikrOkular at 4x (sweep of 2026-12-03, 36 tiles at 320 px): still
# frames 0.006-0.011, turning the knob 0.01-0.11 (log band-pass energy, RMS over tiles).
PLATEAU_NOISE_PERCENTILE = 20
PLATEAU_NOISE_FACTOR = 2.0
PLATEAU_LAGS = (1, 2)
PLATEAU_MIN_STILL = 3  # consecutive still frames that make a pause (shorter ones are hesitations within a turn)
PLATEAU_WIDTH = 320  # px and PLATEAU_GRID tiles: the same focus tiles zstack.reconstruct segments a sweep with
PLATEAU_GRID = 6


def find_plateaus(frames, min_still: int = PLATEAU_MIN_STILL) -> Plateaus:
    """Pauses of a stepped hand sweep: the focus knob turned a fixed amount, released, turned again.

    Each frame is reduced to PLATEAU_WIDTH px and described by the log band-pass energy of PLATEAU_GRID x PLATEAU_GRID
    tiles (focus.tile_scores). While the knob is still, those change only by camera noise; a turn moves the focus and
    changes them. A run of at least `min_still` frames that each differ from their predecessors by less than the
    threshold is one pause, i.e. one z position. Far out of focus a turn may change too little to be seen: the two
    pauses then merge into one, which shifts every later z by one step (the relief keeps its shape).
    """
    from .focus import tile_scores

    n = len(frames)
    if n < 2:
        return Plateaus([(0, n)] if n else [], np.zeros(n), 0.0, [])
    h, w = frames[0].shape[:2]
    sw, sh = PLATEAU_WIDTH, max(PLATEAU_GRID, round(h * PLATEAU_WIDTH / w))
    v = np.array([np.log(tile_scores(cv2.resize(np.asarray(fr, np.float32), (sw, sh), interpolation=cv2.INTER_AREA),
                                     grid=PLATEAU_GRID) + 1e-6) for fr in frames])

    def change(lag):
        d = np.full(n, np.inf)
        d[lag:] = np.sqrt(np.mean((v[lag:] - v[:-lag]) ** 2, axis=1))
        return d

    d1 = change(1)
    noise = float(np.percentile(d1[1:], PLATEAU_NOISE_PERCENTILE))
    thr = PLATEAU_NOISE_FACTOR * noise
    if thr <= 0:
        return Plateaus([(0, n)], np.zeros(n), noise, [])
    # frame k continues the pause of frame k-1 when it is close to k-1 and (if k-2 is in the same pause) to k-2
    still = np.zeros(n, bool)
    runs, a = [], 0
    for k in range(1, n + 1):
        if k < n:
            still[k] = d1[k] < thr and all(change_k < thr for change_k in
                                           (float(np.sqrt(np.mean((v[k] - v[k - lag]) ** 2)))
                                            for lag in PLATEAU_LAGS[1:] if k - lag >= a))
        if k == n or not still[k]:
            if k - a >= min_still:
                runs.append((a, k))
            a = k
    # A noise spike inside a pause splits it in two, which would count one turn too many. Neighbouring runs whose
    # MEAN focus vectors agree to within the threshold scaled to their lengths are one position: merge them.
    merged: list[tuple[int, int]] = []
    for a1, b1 in runs:
        if merged:
            a0, b0 = merged[-1]
            dist = float(np.sqrt(np.mean((v[a0:b0].mean(0) - v[a1:b1].mean(0)) ** 2)))
            if dist < thr * np.sqrt((1 / (b0 - a0) + 1 / (b1 - a1)) / 2):
                merged[-1] = (a0, b1)  # one position (the spike frames between are averaged in too)
                continue
        merged.append((a1, b1))
    runs = merged
    d1[0] = 0.0
    moves = [nxt[0] - cur[1] for cur, nxt in itertools.pairwise(runs)]
    return Plateaus(runs, d1 / thr, noise, moves)


def turn_times(runs: list[tuple[int, int]], positions) -> tuple[np.ndarray, float]:
    """Time from the end of each pause of a stepped sweep to the start of the next (from its last frame to the next
    one's first, so one frame interval when nothing turned between them), and that frame interval (the median
    spacing of `positions`)."""
    pos = np.asarray(positions, np.float64)
    starts = np.array([pos[a] for a, _ in runs])
    ends = np.array([pos[b - 1] for _, b in runs])
    frame = float(np.median(np.diff(pos))) if len(pos) > 1 else 0.0
    return starts[1:] - ends[:-1], frame


def without_turn(runs: list[tuple[int, int]], positions) -> np.ndarray:
    """For each pair of neighbouring pauses, whether no frame was taken between them (a pause that a noise spike or
    a settling stage split in two): the one case where two pauses are certainly one stop."""
    turns, frame = turn_times(runs, positions)
    return turns <= 1.5 * frame


def place_unseen_stops(runs: list[tuple[int, int]], positions, n_stops: int) -> np.ndarray:
    """Stop number (0 .. n_stops - 1) of each pause of a stepped sweep whose total number of stops is known (from a
    dial indicator's travel).

    The pauses found in the images (sff.find_plateaus) need not be the stops made: where nothing in the view is near
    focus a turn changes the images too little, so the pauses on either side merge into one long still run or none
    is found at all; and a noise spike can split one pause in two. The capture times say how many stops each
    stretch held. With T the typical stop-and-turn cycle (the median time from the start of one pause to the start
    of the next) and P the typical pause (median length), the time from the start of one pause to the start of the
    next holds t / T steps (a long pause that merged stops nobody saw, and the turns hidden in it, included). The
    first and the last pause may last any time: the hand rests there before the first turn and before Finish, or
    stops nobody saw merged into them, and either way the stops they hold shift every pause alike. So the first
    pause counts as a typical one ending where it ends (the gap after it is measured from P before its end), and
    the stops before it number anything between the time before it and the time before its last P, over T; after
    the last pause, anything between (the time after its start) / T - 1 and (the time after its end + P) / T - 1.
    The stop numbers are the non-decreasing integers 0 .. n_stops - 1 whose steps match those times best in least
    squares (dynamic programming over pauses and stop numbers). Two pauses get the same number (one pause split in
    two) when the second came about half a cycle or less after the first and no turn separates them: that choice
    also costs ((turn time - one frame) / typical turn)^2, the turn time being from the end of one to the start of
    the next. A stop placed in the wrong gap between pauses changes the heights
    across that gap by one step. `positions` is the capture time of each frame in any unit (camera frame numbers).
    """
    p = len(runs)
    if p < 2 or n_stops < 1:
        return np.arange(p)
    pos = np.asarray(positions, np.float64)
    starts = np.array([pos[a] for a, _ in runs])
    ends = np.array([pos[b - 1] for _, b in runs])  # last frame of each pause
    cycle = float(np.median(np.diff(starts)))
    rest = float(np.median(ends - starts))
    if not cycle > 0:
        return np.arange(p)
    first = ends[0] - rest  # where the first pause would start if it were a typical one
    gaps = np.diff(np.concatenate(([first], starts[1:]))) / cycle
    turns, frame = turn_times(runs, pos)  # one frame when nothing turned
    turn = max(float(np.median(turns)) - frame, frame, 1e-9)
    split = ((turns - frame) / turn) ** 2  # the cost of calling two pauses one stop

    def outside(x, ends_of_range):  # squared distance of x from the range [lo, hi]
        lo, hi = min(ends_of_range), max(ends_of_range)
        return np.maximum(np.maximum(lo - x, x - hi), 0.0) ** 2

    s = np.arange(n_stops)
    cost = outside(s, ((starts[0] - pos[0]) / cycle, (first - pos[0]) / cycle))
    back = np.zeros((p, n_stops), int)
    for k, g in enumerate(gaps, start=1):
        step = s[:, None] - s[None, :]  # [new, previous]
        total = np.where(step >= 0, cost[None, :] + (g - step) ** 2 + np.where(step == 0, split[k - 1], 0.0), np.inf)
        back[k] = np.argmin(total, axis=1)
        cost = total[s, back[k]]
    cost = cost + outside(n_stops - 1 - s, ((pos[-1] - starts[-1]) / cycle - 1, (pos[-1] - ends[-1] + rest) / cycle - 1))
    out = np.empty(p, int)
    out[-1] = int(np.argmin(cost))
    for k in range(p - 1, 0, -1):
        out[k - 1] = back[k, out[k]]
    return out


def drop_pauses(tiles: np.ndarray, rel: float = 0.25) -> np.ndarray:
    """Indices to keep when z is unknown: consecutive frames whose tile vectors barely change are a pause."""
    v = np.log(tiles + 1e-6)
    v = (v - v.mean(0)) / (v.std(0) + 1e-6)
    step = np.linalg.norm(np.diff(v, axis=0), axis=1)
    thr = rel * np.median(step)
    keep = [0]
    for k in range(1, len(v)):
        if np.linalg.norm(v[k] - v[keep[-1]]) > thr:
            keep.append(k)
    return np.array(keep)


# ---------------------------------------------------------------------------------------------- depth fit


@dataclass
class DepthFit:
    z: np.ndarray  # fitted depth (same unit as the z labels), NaN where unreliable
    z_raw: np.ndarray  # before masking/refinement
    confidence: np.ndarray  # 0..1
    peak_index: np.ndarray
    fwhm_z_median: float  # median focus-curve FWHM in z units (from the Gaussian fit)
    fwhm_z_samples: np.ndarray | None = None  # the per-pixel FWHMs that median is taken over (strip-wise stitching)
    # Random error (1 sigma, z units) of z_raw that the scatter of the focus samples about the fitted peak implies.
    # Used to decide how much smoothing a pixel needs (refine_depth), NOT an uncertainty statement: on simulated
    # sweeps it is 0.66 to 0.86 of the scatter between repeats, and it knows nothing of systematic error.
    z_noise: np.ndarray | None = None


def _gather(fv, idx):
    return np.take_along_axis(fv, idx[None], axis=0)[0]


# Peak-fit window. The fit uses the focus samples within PEAK_WINDOW_FWHM x (the FWHM of the focus curve) of the peak,
# in z, so that its width belongs to the optics and not to the frame rate. A fixed number of samples (5, before) spans
# less and less of the curve as a sweep gets denser: the curvature, and with it the peak, is then fitted to noise.
# Measured on simulated sweeps (10x and 40x, 2 seeds each, final height RMSE / DOF): 5 samples 0.072-0.108 at 50
# frames and 0.071-0.117 at 130; this window 0.062-0.092 and 0.056-0.090. 0.65 lies on the flat part of the optimum
# (0.5 to 0.8); at 1.0 the flanks, which are not Gaussian, start to bias the peak.
PEAK_WINDOW_FWHM = 0.65
_WIDTH_MIN_PIXELS = 50  # confident pixels needed to call their median curve typical
_WIDTH_MAX_CURVES = 5000  # and enough of them for a median: more only cost time
WIDTH_STRIDE = 4  # the width is measured on every 4th pixel each way


def _peak_operators(z: np.ndarray, half_window: float
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares parabola y = a dz^2 + b dz + c around each sample k, as linear operators on the samples:
    a = A[k] @ y, b = B[k] @ y and c = C[k] @ y, with dz = z - z[k]. The fit uses the samples within `half_window` of z[k]
    and always the two neighbours each side. Near an end of the sweep the window is one-sided, not shortened: real
    sweeps often start almost in focus, and the few samples a symmetric window has there do not show a peak.
    Also returns which samples each fit uses (n x n, bool) and the largest |dz| among them."""
    n = len(z)
    A, B, C = (np.zeros((n, n), np.float32) for _ in range(3))
    used, reach = np.zeros((n, n), bool), np.zeros(n)
    for k in range(n):
        dz = z - z[k]
        use = (np.abs(dz) <= half_window) | (np.abs(np.arange(n) - k) <= 2)
        r = max(float(np.abs(dz[use]).max()), 1e-12)
        u = dz[use] / r
        P = np.linalg.pinv(np.stack([u * u, u, np.ones_like(u)], axis=1))
        A[k, use], B[k, use], C[k, use], used[k], reach[k] = P[0] / r**2, P[1] / r, P[2], use, r
    return A, B, C, used, reach


def _fit_peak(lf: np.ndarray, z: np.ndarray, k: np.ndarray, operators: tuple) -> tuple[np.ndarray, np.ndarray]:
    """(z of the vertex, curvature a) of the parabola fitted around sample k of each pixel's curve; the vertex is
    held inside the fitted window, and is z[k] where the parabola has no maximum. `operators`: _peak_operators(z, ...)."""
    A, B, _, _, reach = operators
    a, b = np.zeros(k.shape, np.float32), np.zeros(k.shape, np.float32)
    for j in range(len(z)):
        a += A[:, j][k] * lf[j]
        b += B[:, j][k] * lf[j]
    peaked = a < 0
    lim = reach[k]
    delta = np.where(peaked, -b / (2.0 * np.where(peaked, a, -1.0)), 0.0)
    return z[k] + np.clip(delta, -lim, lim), a


def _peak_noise(lf: np.ndarray, z: np.ndarray, k: np.ndarray, operators: tuple) -> np.ndarray:
    """Standard error (z units) of the vertex _fit_peak finds around sample k: the residual scatter of the fitted
    samples, carried through the least-squares solution at the vertex (d z = -(db + 2 dz da) / 2a)."""
    A, B, C, used, _ = operators
    a, b, c = (np.zeros(k.shape, np.float32) for _ in range(3))
    for j in range(len(z)):
        a += A[:, j][k] * lf[j]
        b += B[:, j][k] * lf[j]
        c += C[:, j][k] * lf[j]
    rss = np.zeros(k.shape, np.float32)
    for j in range(len(z)):
        x = (z[j] - z[k]).astype(np.float32)
        rss += used[:, j][k] * (lf[j] - ((a * x + b) * x + c)) ** 2
    var = rss / np.maximum(used.sum(axis=1) - 3, 1)[k]
    with np.errstate(divide="ignore", invalid="ignore"):
        d = -b / (2.0 * a)
        norm2 = ((B * B).sum(axis=1)[k] + 4.0 * d * (A * B).sum(axis=1)[k] + 4.0 * d * d * (A * A).sum(axis=1)[k])
        return np.where(a < 0, np.sqrt(var * norm2) / (2.0 * np.abs(a)), np.nan).astype(np.float32)


def _curve_confidence(lf: np.ndarray, k: np.ndarray) -> np.ndarray:
    """0..1 per pixel: the peak's prominence over the curve's floor (log units) combined with its robust SNR."""
    curves = np.ascontiguousarray(np.moveaxis(lf, 0, -1))  # sorting along contiguous memory is faster
    floor = np.percentile(curves, 10, axis=-1)
    prominence = _gather(lf, k) - floor  # natural-log units: 0.7 = peak twice the floor
    # measurement noise of the curve from its second differences (a smooth focus curve has ~0 there)
    d2 = np.diff(curves, 2, axis=-1) if len(lf) >= 3 else np.zeros_like(curves)
    noise = np.median(np.abs(d2), axis=-1) * 1.4826 / np.sqrt(6.0) + 1e-3
    return np.clip((prominence - 0.2) / 0.8, 0, 1) * np.clip((prominence / noise - 3.0) / 5.0, 0, 1)


def _log_focus(fv: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(fv, 1e-12)).astype(np.float32)


def _gaussian_fwhm(a: np.ndarray) -> np.ndarray:
    return 2.3548 * np.sqrt(-1.0 / (2.0 * a.astype(np.float64)))


def _typical_curve(lf: np.ndarray, z: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """(offset from the peak in z units, log focus relative to the peak, index of offset 0): the median of the curves
    (one column of `lf` each) laid over one another at their highest sample k. The median takes the noise out, and
    curves cut off at different sides by the ends of the sweep complete one another."""
    n, cols = len(z), np.arange(lf.shape[1])
    top = lf[k, cols]
    offsets, dz, curve = [], [], []
    for m in range(1 - n, n):
        at = k + m
        ok = (at >= 0) & (at < n)
        if ok.sum() < _WIDTH_MIN_PIXELS:
            continue
        offsets.append(m)
        dz.append(np.median(z[at[ok]] - z[k[ok]]))
        curve.append(np.median(lf[at[ok], cols[ok]] - top[ok]))
    return np.array(dz), np.array(curve), offsets.index(0)


def peak_half_window(fv: np.ndarray, z: np.ndarray) -> float:
    """Half width (z units) of the window fit_depth fits the focus peak in: PEAK_WINDOW_FWHM x the FWHM of the typical
    focus curve of `fv` (n x h x w; a subsample of the field, fv[:, ::WIDTH_STRIDE, ::WIDTH_STRIDE], is enough).

    The width is read at half height, on the sides of the peak the sweep covers that far; it does not depend on how the
    top is sampled. 0.0 (the 5-sample fit) when fewer than _WIDTH_MIN_PIXELS pixels have a confident peak."""
    z = np.asarray(z, np.float64)
    lf = _log_focus(fv)
    k = np.argmax(lf, axis=0)
    good = (k >= 1) & (k <= len(z) - 2) & (_curve_confidence(lf, k) > 0.5)
    if good.sum() < _WIDTH_MIN_PIXELS:
        return 0.0
    lf, k = lf[:, good], k[good]
    every = max(1, k.size // _WIDTH_MAX_CURVES)
    dz, curve, i0 = _typical_curve(lf[:, ::every], z, k[::every])
    if not 1 <= i0 <= len(dz) - 2:
        return 0.0
    curve[i0] = 0.5 * (curve[i0 - 1] + curve[i0 + 1])  # every curve's highest sample is there: noise lifts it
    half_height = curve[i0] - np.log(2.0)
    sides = []
    for step in (-1, 1):
        x, y = np.abs(dz[i0::step]), curve[i0::step]
        below = np.flatnonzero(y < half_height)
        if below.size:
            j = below[0]
            sides.append(x[j - 1] + (x[j] - x[j - 1]) * (y[j - 1] - half_height) / (y[j - 1] - y[j]))
    fwhm = 2.0 * float(np.mean(sides)) if sides else float(np.ptp(z))
    return PEAK_WINDOW_FWHM * fwhm


_FIT_ROWS = 32  # rows fitted at a time: small enough that the intermediate volumes stay in the cache
_FIT_THREADS = 4


def _fit_rows(fv: np.ndarray, z: np.ndarray, operators: tuple) -> tuple[np.ndarray, ...]:
    """(z of the peak, curvature, confidence, index of the highest sample, noise of z) of each curve of `fv`."""
    n = len(z)
    lf = _log_focus(fv)
    k = np.argmax(lf, axis=0)
    z_peak, _ = _fit_peak(lf, z, k, operators)
    sgn = 1.0 if z[-1] >= z[0] else -1.0
    nearest = np.searchsorted(sgn * 0.5 * (z[1:] + z[:-1]), sgn * z_peak)
    z_peak, a = _fit_peak(lf, z, nearest, operators)
    peak_ok = (k >= 1) & (k <= n - 2) & (nearest >= 1) & (nearest <= n - 2) & (a < 0)
    conf = (_curve_confidence(lf, k) * peak_ok).astype(np.float32)
    return z_peak.astype(np.float32), a, conf, k, _peak_noise(lf, z, nearest, operators)


def fit_depth(fv: np.ndarray, z: np.ndarray, conf_threshold: float = 0.25,
              half_window: float | None = None) -> DepthFit:
    """Per-pixel peak of the focus curve, fitted as a Gaussian (parabola in log FV) on the actual z values.

    z must be strictly monotonic. The least-squares fit uses the samples within `half_window` (z units) of the
    peak and at least two each side; None measures it on this volume (peak_half_window). A caller that fits a field
    in parts must pass the same value for every part. The fit is done twice: around the highest sample, which noise
    can put beside the peak, then around the sample nearest to the first result. Confidence combines the peak's
    prominence over the curve's floor (in log units) with its robust SNR, and is zero at the sweep ends.
    """
    z = np.asarray(z, np.float64)
    if half_window is None:
        half_window = peak_half_window(fv[:, ::WIDTH_STRIDE, ::WIDTH_STRIDE], z)
    operators = _peak_operators(z, half_window)
    h = fv.shape[1]
    blocks = [slice(y, min(y + _FIT_ROWS, h)) for y in range(0, h, _FIT_ROWS)]
    with ThreadPoolExecutor(_FIT_THREADS) as pool:  # pixels are independent, and numpy releases the GIL
        parts = list(pool.map(lambda rows: _fit_rows(fv[:, rows], z, operators), blocks))
    z_raw, a, conf, k, noise = (np.concatenate(maps) for maps in zip(*parts, strict=True))

    sure = conf > 0.5
    fwhm_samples = _gaussian_fwhm(a[sure]) if np.any(sure) else np.array([np.nan])
    fwhm = float(np.nanmedian(fwhm_samples))
    zm = np.where(conf >= conf_threshold, z_raw, np.nan).astype(np.float32)
    return DepthFit(zm, z_raw, conf, k.astype(np.int32), fwhm, fwhm_samples, noise)


# ---------------------------------------------------------------------------------------------- refinement


# Share of the depth noise variance that the guided filter takes out, i.e. that is found in (depth - smoothed depth).
# Measured on pairs of simulated sweeps of one surface that differ only in their noise (10x and 40x, 2 seeds each,
# full and 0.3 x contrast, 50 and 110 frames): 0.37 to 0.46, mean 0.41. It is well below 1 because the noise of
# neighbouring pixels is already correlated over the focus window.
SMOOTHED_NOISE_SHARE = 0.4
REFINE_STATS_WINDOWS = 3  # side of the box the noise and the removed detail are compared over, in filter widths


def refine_depth(z: np.ndarray, conf: np.ndarray, guide: np.ndarray, radius: int, noise: np.ndarray,
                 *, backend: str = "cpu") -> tuple[np.ndarray, set[str]]:
    """Outlier rejection, then edge-aware smoothing (guided by the all-in-focus image) as far as the noise calls for.

    noise: 1-sigma random error of z per pixel (DepthFit.z_noise). The smoothing removes noise but also relief finer
    than its window, so its full strength is right only where noise is most of what it removes. Around each pixel the
    variance it removes is compared with the noise variance it is expected to remove, and that share of the smoothing
    is applied (the local Wiener weight): all of it on a noisy surface, little on a well-textured one.

    backend selects "cpu" (reference) or "opencl" for the guided filter (CPU fallback if OpenCL is
    unavailable or fails); see backend.guided_filter_backend. Returns (refined depth, the set of backends the
    guided filter actually ran on), so the caller can record what ran.
    """
    from .backend import guided_filter_backend
    g = guide.astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-6)
    zr = np.nanstd(z) if np.any(np.isfinite(z)) else 1.0
    eps = (0.1) ** 2
    zn = z / (zr + 1e-9)
    sm, used = guided_filter_backend(zn, conf, g, radius, eps, backend)
    ran = {used}
    resid = np.abs(zn - sm)
    r_ok = resid[np.isfinite(resid)]
    if r_ok.size:
        thr = 4.0 * 1.4826 * np.median(r_ok) + 1e-6
        zn = np.where(resid > thr, np.nan, zn)
        sm, used = guided_filter_backend(zn, conf, g, radius, eps, backend)
        ran.add(used)
    sd = noise / (zr + 1e-9)
    known = np.isfinite(zn) & np.isfinite(sm) & np.isfinite(sd)
    side = REFINE_STATS_WINDOWS * (2 * radius + 1)

    def around(a: np.ndarray) -> np.ndarray:  # sum over the box; both sides of the ratio have the same count
        return cv2.boxFilter(np.where(known, a, 0.0).astype(np.float32), cv2.CV_32F, (side, side), normalize=False,
                             borderType=cv2.BORDER_REFLECT)

    removed = around(np.square(zn - sm))
    share = np.clip(SMOOTHED_NOISE_SHARE * around(np.square(sd)) / np.maximum(removed, 1e-12), 0.0, 1.0)
    out = (zn + share * (sm - zn)) * (zr + 1e-9)
    return out.astype(np.float32), ran


class FinePeak:
    """The focus peak fitted a second time, at another (finer) resolution than the depth map it starts from, without
    keeping a focus volume: the sums of the least-squares fit are collected frame by frame.

    centre: the z each pixel's window is centred on (finite everywhere). half_window: z units; the frames within it of
    the centre take part, which near an end of the sweep leaves a one-sided window, as in fit_depth. The model is
    fit_depth's: a parabola in log focus."""

    def __init__(self, centre: np.ndarray, half_window: float):
        if not half_window > 0:
            raise ValueError("the fine fit needs a positive half window")
        self.centre, self.half_window = centre.astype(np.float32), float(half_window)
        self._m = np.zeros((5, *centre.shape), np.float32)  # sums of u^0..u^4, u = (z - centre) / half_window
        self._t = np.zeros((3, *centre.shape), np.float32)  # sums of y, y u, y u^2
        self._yy = np.zeros(centre.shape, np.float32)
        # the first log focus inside each pixel's own window, subtracted: float32 sums of large values lose the peak
        self._y0 = np.zeros(centre.shape, np.float32)

    def add(self, fm: np.ndarray, z: float) -> None:
        """One frame's focus map (the shape of `centre`) taken at focus position z."""
        with ThreadPoolExecutor(_FIT_THREADS) as pool:  # pixels are independent, and numpy releases the GIL
            list(pool.map(lambda y: self._add_rows(y, fm, z), range(0, len(self.centre), _FIT_ROWS)))

    def _add_rows(self, y0: int, fm: np.ndarray, z: float) -> None:
        rows = slice(y0, y0 + _FIT_ROWS)
        u = (np.float32(z) - self.centre[rows]) / np.float32(self.half_window)
        w = (np.abs(u) <= 1.0).astype(np.float32)
        if not w.any():
            return
        y = _log_focus(fm[rows])
        self._y0[rows] = np.where((self._m[0, rows] == 0) & (w > 0), y, self._y0[rows])
        y = (y - self._y0[rows]) * w
        self._yy[rows] += y * y
        for j in range(5):
            self._m[j, rows] += w
            if j < 3:
                self._t[j, rows] += y
                y *= u
            w *= u

    def result(self) -> tuple[np.ndarray, np.ndarray]:
        """(offset of the peak from the centre, its standard error), z units; NaN where fewer than 5 frames took part,
        the curve has no maximum, or the maximum lies outside the window."""
        with ThreadPoolExecutor(_FIT_THREADS) as pool:
            parts = list(pool.map(self._solve_rows, range(0, len(self.centre), _FIT_ROWS)))
        offset, noise = (np.concatenate(maps) for maps in zip(*parts, strict=True))
        return offset, noise

    def _solve_rows(self, y0: int) -> tuple[np.ndarray, np.ndarray]:
        rows = slice(y0, y0 + _FIT_ROWS)
        m, t = self._m[:, rows].astype(np.float64), self._t[:, rows].astype(np.float64)
        # inverse of the symmetric normal matrix [[m4, m3, m2], [m3, m2, m1], [m2, m1, m0]] for (a, b, c)
        i11, i12, i13 = m[2] * m[0] - m[1] ** 2, m[2] * m[1] - m[3] * m[0], m[3] * m[1] - m[2] ** 2
        i22, i23, i33 = m[4] * m[0] - m[2] ** 2, m[3] * m[2] - m[4] * m[1], m[4] * m[2] - m[3] ** 2
        det = m[4] * i11 + m[3] * i12 + m[2] * i13
        with np.errstate(divide="ignore", invalid="ignore"):
            a = (i11 * t[2] + i12 * t[1] + i13 * t[0]) / det
            b = (i12 * t[2] + i22 * t[1] + i23 * t[0]) / det
            c = (i13 * t[2] + i23 * t[1] + i33 * t[0]) / det
            u = -b / (2.0 * a)
            var = np.maximum(self._yy[rows] - a * t[2] - b * t[1] - c * t[0], 0.0) / np.maximum(m[0] - 3.0, 1.0)
            se = np.sqrt(var * (i22 + 4.0 * u * i12 + 4.0 * u * u * i11) / det) / (2.0 * np.abs(a))
            ok = (m[0] >= 5) & (det > 1e-9) & (a < 0) & (np.abs(u) <= 1.0) & np.isfinite(se)
        h = self.half_window
        return (np.where(ok, u * h, np.nan).astype(np.float32), np.where(ok, se * h, np.nan).astype(np.float32))


def add_fine_detail(height: np.ndarray, offset: np.ndarray, noise: np.ndarray, radius: int) -> tuple[np.ndarray, float]:
    """`height` plus the part of a finer fit's `offset` from it that is not explained by the fit's own noise.

    offset, noise: FinePeak.result() for a centre interpolated from `height`, on a grid at least as fine. Around each
    pixel the mean square of the offset is compared with the variance its noise accounts for; the rest is relief that
    the coarser fit had averaged away, and its share of the total is the share of the offset that is added (the local
    Wiener weight, the counterpart of refine_depth's). Where noise explains it all, `height` stays as it was.
    Returns (height, mean share over the valid pixels)."""
    ok = np.isfinite(offset)
    size = height.shape[::-1]

    def to_grid(a: np.ndarray) -> np.ndarray:
        return cv2.resize(np.where(ok, a, 0.0).astype(np.float32), size, interpolation=cv2.INTER_AREA)

    n = np.maximum(cv2.resize(ok.astype(np.float32), size, interpolation=cv2.INTER_AREA), 1e-6)
    d, var = to_grid(offset) / n, to_grid(np.square(noise)) / n
    known = np.isfinite(height) & (n > 0.5)
    side = REFINE_STATS_WINDOWS * (2 * radius + 1)

    def around(a: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(np.where(known, a, 0.0).astype(np.float32), cv2.CV_32F, (side, side), normalize=False,
                             borderType=cv2.BORDER_REFLECT)

    total = around(d * d)
    share = np.where(known, np.clip(1.0 - around(var) / np.maximum(total, 1e-20), 0.0, 1.0), 0.0)
    out = np.where(known, height + share * d, height).astype(np.float32)
    return out, float(share[known].mean()) if known.any() else 0.0


# ---------------------------------------------------------------------------------------------- fusion


class EDFAccumulator:
    """Streaming Laplacian-pyramid fusion: add (frame, weight) pairs one at a time, normalised at the end.

    Weights should already be normalised across the stack per pixel; they are low-pass filtered by the
    Gaussian pyramid, which avoids seams between frames. `shape` is (H, W) for grey frames or (H, W, channels)
    for colour frames fused with a (H, W) weight; the pyramid depth depends on (H, W) only, so a colour fusion
    uses the same levels as the grey one.
    """

    def __init__(self, shape: tuple[int, ...], levels: int = 5):
        self.shape = shape
        self.levels = max(1, min(levels, int(np.log2(min(shape[:2]))) - 3))  # (H, W) or (H, W, channels)
        self.acc = None
        self.wsum = None

    def _gauss(self, a):
        pyr = [a]
        for _ in range(self.levels):
            pyr.append(cv2.pyrDown(pyr[-1]))
        return pyr

    def add(self, frame: np.ndarray, weight: np.ndarray) -> None:
        g = self._gauss(frame.astype(np.float32))
        lap = [g[i] - cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0])) for i in range(self.levels)]
        lap.append(g[-1])
        wp = self._gauss(weight.astype(np.float32))
        if frame.ndim == 3:  # colour frame fused with a luma weight: each pyramid level (H,W) -> (H,W,1)
            wp = [level[..., None] for level in wp]
        if self.acc is None:
            self.acc = [np.zeros_like(x) for x in lap]
            self.wsum = [np.zeros_like(x) for x in wp]
        for i in range(len(lap)):
            self.acc[i] += wp[i] * lap[i]
            self.wsum[i] += wp[i]

    def result(self) -> np.ndarray:
        parts = [a / np.maximum(w, 1e-6) for a, w in zip(self.acc, self.wsum)]
        out = parts[-1]
        for i in range(self.levels - 1, -1, -1):
            out = cv2.pyrUp(out, dstsize=(parts[i].shape[1], parts[i].shape[0])) + parts[i]
        return out


def softmax_weights(fv: np.ndarray, temperature: float = 0.25) -> np.ndarray:
    """Per-pixel softmax over log focus energy; temperature is in natural-log units."""
    return softmax_weights_inplace(np.array(fv, np.float32, copy=True), temperature)


def softmax_weights_inplace(fv: np.ndarray, temperature: float = 0.25) -> np.ndarray:
    """Same as softmax_weights, but overwrites the float32 volume fv (no extra full-size volume)."""
    if fv.dtype != np.float32:
        raise TypeError("softmax_weights_inplace needs a float32 volume")
    np.maximum(fv, 1e-12, out=fv)
    np.log(fv, out=fv)
    peak = fv.max(axis=0)
    fv -= peak[None]
    fv /= temperature
    np.exp(fv, out=fv)
    fv /= fv.sum(axis=0, keepdims=True)
    return fv


# ---------------------------------------------------------------------------------------------- DOF ruler


def theoretical_fwhm_um(objective, um_per_px: float, measure_fn, texture: np.ndarray) -> float | None:
    """A THEORETICAL ESTIMATE of the FWHM (um of defocus) of the focus measure's response curve for this
    objective and this specimen. It is a model prediction, not a calibration: nothing is measured against a
    reference, and it carries the model's own error (the DOF ruler built on it was off by -40 % to +27 % on
    13 simulated sweeps).

    Method: the (already in-focus-ish) all-in-focus texture is blurred with the objective's defocus model at
    defocus steps of dof/3 over +-4 dof, `measure_fn` is applied to every blurred copy, and each half-maximum
    crossing is located between its two bracketing samples by bisection on the same model response (to 1/256 of a
    step), so a response narrower than two steps (100x / 1.25 oil) still has a width. Hand-checkable limit: for a
    pure sinusoid of spatial
    frequency f (cycles/px) and a measure that is its peak-to-peak amplitude, the response is the Gaussian
    exp(-2 pi^2 f^2 s^2) with s = |dz| tan(theta) / (2 um_per_px), so FWHM = 2 sqrt(2 ln 2) um_per_px /
    (pi f tan(theta)) (tests/test_feat_zstack_backend.py checks this to 1 % for two objectives).

    Heuristics (not derived from the optics, and each moves the answer): the defocused PSF is a Gaussian
    (Airy sigma = 0.21 lambda / NA; geometric blur disc of radius |dz| tan(theta) approximated by a Gaussian of
    sigma = R / 2, added in quadrature); the texture is taken as the true in-focus image (its own PSF blur is
    only subtracted in quadrature); the centre 256 x 256 px is used and 20 px are cut from each border of the
    response; the 75th percentile of the response map stands for the field; the sampling step is dof/3 and the
    range +-4 dof; NA below 0.24 is refused (flat response). Returns None when the response carries no focus
    information (objective not usable, zero or non-finite energy, or a half-maximum not bracketed inside the
    search range): a blank crop must not yield the search width. Also None when the texture is too small for
    the 20 px border cut (crop 40 px or less on a side): the cut would leave an empty crop.
    """
    if objective is None or not np.isfinite(objective.na) or objective.na <= 0:
        return None
    dof = objective.dof_um
    if not np.isfinite(dof) or dof <= 0:
        return None
    # Below 0.24 NA the search range is huge and the response is flat: no meaningful ruler.
    if objective.na < 0.24:
        return None
    step = dof / 3.0
    search = np.arange(-4 * dof, 4 * dof + step, step)
    if len(search) < 3:
        return None
    h, w = texture.shape
    c = min(h, w, 256) // 2
    tex = texture[h // 2 - c:h // 2 + c, w // 2 - c:w // 2 + c].astype(np.float32)
    if min(tex.shape) <= 40:
        # The 20 px border cut in response() would leave an empty crop and np.percentile would raise:
        # a texture this small carries no focus information at this cut.
        return None
    airy = objective.airy_sigma_um

    def response(d: float) -> float:
        # extra blur on top of the in-focus PSF already present in the texture
        s = float(np.sqrt(max(objective.defocus_sigma_um(d) ** 2 - airy * airy, 0.0))) / um_per_px
        img = cv2.GaussianBlur(tex, (0, 0), s) if s > 0.05 else tex
        return float(np.percentile(measure_fn(img)[20:-20, 20:-20], 75))

    resp = np.array([response(d) for d in search], np.float64)
    if not np.all(np.isfinite(resp)) or resp.max() <= 1e-9:
        return None
    half = float(resp.max()) / 2.0
    above = np.nonzero(resp >= half)[0]
    # one sample above half is enough (a high-NA response can be narrower than two steps); the half maximum must
    # still be crossed inside the search range on both sides
    if above.size == 0 or above[0] == 0 or above[-1] == len(resp) - 1:  # not bracketed: no defined width
        return None

    def cross(i: int) -> float:
        """Crossing of `half` between samples i and i+1 in defocus units: the bracket is narrowed by bisection on
        the model response to 1/256 of a step, then interpolated linearly."""
        a, b, ra, rb = float(search[i]), float(search[i + 1]), resp[i], resp[i + 1]
        for _ in range(8):
            m = 0.5 * (a + b)
            rm = response(m)
            if (rm >= half) == (ra >= half):
                a, ra = m, rm
            else:
                b, rb = m, rm
        den = rb - ra
        t = (half - ra) / den if abs(den) > 1e-12 * half else 0.5
        return a + t * (b - a)

    # above[0] is the first sample >= half: the upward crossing lies between above[0]-1 and above[0];
    # above[-1] is the last sample >= half: the downward crossing lies between above[-1] and above[-1]+1.
    fwhm = abs(cross(above[-1]) - cross(above[0] - 1))
    return float(fwhm) if np.isfinite(fwhm) and fwhm > 0 else None
