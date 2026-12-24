"""Live engine: pulls the newest frame, corrects it, classifies motion, feeds the mosaic and the Z buffer.

Runs in its own thread (Qt-free). The GUI polls `snapshot()`; finished sweeps and objective-change hints
are delivered through callbacks, which the GUI marshals onto its own thread.
"""

from __future__ import annotations

import collections
import functools
import logging
import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import rollingshutter
from .calibration import (
    FLAT_ESTIMATED,
    FLAT_RECORDED,
    CalibrationStore,
    RadiometricCorrector,
    apply_white_balance,
    bgr_to_luma,
    bgr_to_rgb_u8,
    distortion_for,
    focus_signal,
    lateral_ca_for,
    radiometric_key,
)
from .camera import FrameSource, SimulatorSource
from .distortion import DistortionEstimator, RadialModel
from .flatfield import BLACK_FLOOR, SATURATED_LUMA, FlatEstimator
from .focus import focus_map
from .kinematics import Override, State, StateMachine
from .mosaic import (
    Mosaic,
    MosaicInset,
    height_partitions,
    inset_boxes,
    preview_factor,
    render_tiles,
    render_tiles_rgb,
    underlay_insets,
)
from .optics import Objective
from .registration import register_pair
from .sff import MIN_COMPLETENESS, coarse_stride
from .sff import completeness as _completeness
from .stage import StageReadout

_log = logging.getLogger(__name__)

PREVIEW_W = 640
# A sweep in progress is thinned 2:1 (which keeps the full z range) when it would take more memory than
# MAX_SWEEP_FRAMES decoded luma frames, or hold more than MAX_SWEEP_JPEG_FRAMES frames. A frame that came with the
# camera's JPEG is kept as those bytes and decoded again for the reconstruction (KeptJpeg): on the MikrOkular about
# 0.13 MB instead of 2.1 MB at 1920x1080, so there the second limit applies. It bounds the reconstruction's time: on a
# laptop, a capture of 749 frames took 57 s with a limit of 480 (375 kept) and 121 s with 960, for 0-2.5 % less height
# error on simulated sweeps.
MAX_SWEEP_FRAMES = 240
MAX_SWEEP_JPEG_FRAMES = 480
PREROLL = 12
HOLD_FRAMES = 50  # ~4 s at 12.5 fps
# A stop marked by the user during a stepped Z capture (LiveEngine.mark_stop): the frames of the first
# STOP_SETTLE_S after the request are skipped (the stand still shakes from the hand letting go of the knob), the
# next LiveEngine.stop_frames (default STOP_FRAMES) are averaged into that stop's image, in floating point before
# any rounding to 8 bits. On the ToupTek camera (gain 4, 171 ms, 2026-12-21) photon shot noise was about 3x the
# read noise in variance, so N averaged frames gain about sqrt(N) in SNR, as one N times longer exposure would.
STOP_SETTLE_S = 1.0
STOP_FRAMES = 8
STOP_FRAMES_MAX = 64


def _is_simulated(truth) -> bool:
    """Simulator ground truth is simulated; a stage readout (`StageReadout`) is a measurement, not a simulation."""
    return truth is not None and not isinstance(truth, StageReadout)


# rolling-shutter measurement (preview pixels per frame): a frame slower than READOUT_STILL_PX is a still reference,
# one at READOUT_FAST_PX or more pairs with it while within READOUT_REACH of the shorter side; READOUT_PAIRS pairs
READOUT_STILL_PX = 0.3
READOUT_FAST_PX = 3.0
READOUT_REACH = 0.3
READOUT_PAIRS = 24

@dataclass
class DwellStill:
    """The engine's still frames with what is needed to rebuild them from the camera data (LiveEngine.dwell_still)."""
    frames: list  # corrected luma, uint8, full resolution (what the live pipeline used)
    jpegs: list | None  # the camera's JPEG per frame (bytes or recorded .jpg path), when every frame has one
    colour: list | None  # BGR frames when colour was kept and there is no JPEG data (simulator, raw Bayer camera)
    corrector: RadiometricCorrector | None  # dark/flat of this objective, size and exposure
    linearize: bool
    wb_gains: tuple[float, float, float] | None
    exposure: float | None
    objective: Objective | None
    color_mode: bool = False  # products return a colour image too (LiveEngine.color_mode or colour_view)
    lateral_ca: object | None = None  # chromatic.LateralCA of the objective at this size, applied to colour only
    response: object | None = None  # measured camera response used when linearize is on (None: gamma 2.2)


@dataclass(frozen=True)
class FrameRecipe:
    """What the engine does to a camera frame at one moment: the channel it measures, linearisation, dark/flat
    correction and white balance. Kept with a frame's JPEG, it gives the same pixels again later, whatever the
    settings are by then."""
    focus_channel: str
    linearize: bool
    response: object | None
    corrector: RadiometricCorrector
    wb_gains: tuple[float, float, float] | None

    def signal(self, bgr: np.ndarray) -> np.ndarray:
        """The uncorrected single-channel image that is measured (float32, 0..255 scale)."""
        return focus_signal(bgr, self.focus_channel, self.linearize, self.response)

    def luma_u8(self, bgr: np.ndarray) -> np.ndarray:
        return _round_u8(self.corrector(self.signal(bgr)))

    def colour(self, bgr: np.ndarray) -> np.ndarray:
        return apply_white_balance(bgr, self.wb_gains)


def _round_u8(corrected: np.ndarray) -> np.ndarray:
    return np.clip(corrected + 0.5, 0, 255).astype(np.uint8)


@dataclass(frozen=True)
class KeptJpeg:
    """A sweep frame kept as the camera's JPEG (its bytes, or the recorded .jpg file) instead of decoded pixels."""
    data: bytes | Path
    recipe: FrameRecipe

    @property
    def nbytes(self) -> int:
        return len(self.data) if isinstance(self.data, bytes) else 0  # a recorded file takes no memory

    def bgr(self) -> np.ndarray:
        buf = np.frombuffer(self.data, np.uint8) if isinstance(self.data, bytes) else np.fromfile(self.data, np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
        if img is None:
            raise ValueError("a frame of the sweep no longer decodes"
                             + ("" if isinstance(self.data, bytes) else f" ({self.data})"))
        return img


class SweepFrames(Sequence):
    """The luma (or, with colour=True, the BGR) frames of a sweep, of which some are kept as JPEG: those are decoded
    each time they are asked for, into exactly the pixels the live engine measured."""

    def __init__(self, kept: list, colour: bool = False):
        self._kept, self._colour = kept, colour

    def __len__(self) -> int:
        return len(self._kept)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return SweepFrames(self._kept[i], self._colour)
        k = self._kept[i]
        if not isinstance(k, KeptJpeg):
            return k
        return k.recipe.colour(k.bgr()) if self._colour else k.recipe.luma_u8(k.bgr())


@dataclass
class SweepCapture:
    frames: Sequence  # full-resolution corrected luma, uint8 (a SweepFrames when frames were kept as JPEG)
    z: np.ndarray | None  # physical z per frame when known (simulator / motor), else None
    pose: tuple[float, float]  # mosaic camera position at sweep start (preview pixels)
    objective: str
    shape: tuple[int, int]
    simulated: bool
    completeness: float  # fraction of 6x6 field tiles whose focus peak lies inside the sweep (not at an end)
    seqs: list = field(default_factory=list)  # source sequence number of every frame (gaps = frames not kept)
    stamps: list = field(default_factory=list)  # capture time of every frame (s)
    source_id: str = ""
    source_generation: int = 0
    mosaic_generation: int = 0
    exposure: float | None = None
    linearize: bool = False
    preview_shape: tuple[int, int] = (0, 0)  # live preview size at capture (for pinning into the mosaic)
    optics: Objective | None = None  # the objective's optics at capture (the list may be edited before reconstruction)
    manual: bool = False  # True when captured under manual Z override (Space)
    color_frames: Sequence | None = None  # colour (BGR) frames matching `frames`, when the engine runs in colour mode
    white_balance: tuple[float, float, float] | None = None  # (B, G, R) gains already applied to color_frames
    linearization: str = ""  # LiveEngine.linearization at capture: what the luma values are
    focus_channel: str = "luma"  # LiveEngine.focus_channel at capture: `frames` are this channel of the colour image
    lateral_ca: object | None = None  # chromatic.LateralCA to apply to color_frames (not yet applied)
    # stops the user marked (LiveEngine.mark_stop), in order: dicts with "frame" (float32 average of the stop's
    # corrected luma frames at full resolution, not rounded), "color" (uint8 BGR average or None), "seqs", "stamps",
    # "z"
    stops: list = field(default_factory=list)
    # The pauses of a stepped capture are looked for on every pause_stride-th frame (zstack.reconstruct_stepped). The
    # engine sets it so that they are found at the density they were found at when it kept at most 240 frames.
    pause_stride: int = 1

    @property
    def usable(self) -> bool:
        """Whether this capture is a sweep to reconstruct: complete enough, or deliberately marked by the user.

        The engine also emits incomplete parts (a held half-sweep at the end of input, or one that timed out)
        so that the GUI can tell the user why nothing was reconstructed; consumers must ask here."""
        return self.manual or self.completeness >= MIN_COMPLETENESS


class SweepBuffer:
    """Frames of a sweep in progress with their z, tiles, sequence numbers and times, thinned together. A frame is
    its pixels, or a KeptJpeg (then `bgr` is the same KeptJpeg in colour mode)."""

    COLUMNS = ("frames", "color_frames", "z", "tiles", "seqs", "stamps")

    def __init__(self):
        self.frames, self.color_frames, self.z, self.tiles, self.seqs, self.stamps = [], [], [], [], [], []
        self.stops: list[dict] = []  # marked stops (SweepCapture.stops): kept whole, never thinned

    def append(self, frame, z, tiles, seq, ts, bgr=None):
        self.frames.append(frame)
        self.color_frames.append(bgr)
        self.z.append(z)
        self.tiles.append(tiles)
        self.seqs.append(seq)
        self.stamps.append(ts)

    def full(self, frame_bytes: int) -> bool:
        """Whether the buffer must be thinned before the next frame; frame_bytes: size of one decoded luma frame."""
        held = sum(f.nbytes if isinstance(f, KeptJpeg) else frame_bytes for f in self.frames)
        return len(self) >= MAX_SWEEP_JPEG_FRAMES or held >= MAX_SWEEP_FRAMES * frame_bytes

    def thin(self):
        for name in self.COLUMNS:
            setattr(self, name, getattr(self, name)[::2])

    def drop_from(self, seq: int) -> None:
        """Remove every frame whose source sequence number is `seq` or later."""
        n = sum(1 for q in self.seqs if q < seq)
        for name in self.COLUMNS:
            setattr(self, name, getattr(self, name)[:n])

    def __len__(self):
        return len(self.frames)


class ColourFrame:
    """One camera frame for looking at, reduced to the preview's size when it is first needed."""

    def __init__(self, bgr: np.ndarray, size: tuple[int, int], lateral_ca):
        self._full, self.size, self._ca = bgr, size, lateral_ca

    @functools.cached_property
    def camera(self) -> np.ndarray:
        """As the camera sent it: B, G, R, uint8; a grey frame has three equal channels."""
        small, self._full = self._full, None
        h, w = small.shape[:2]
        if w >= 2 * self.size[0] and w % 2 == 0 and h % 2 == 0:  # halving first is several times faster
            small = cv2.resize(small, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        if self.size[0] < w:
            small = cv2.resize(small, self.size, interpolation=cv2.INTER_AREA)
        return small if small.dtype == np.uint8 and small.ndim == 3 else bgr_to_rgb_u8(small)[..., ::-1].copy()

    @functools.cached_property
    def picture(self) -> np.ndarray:
        """Without colour fringes, float32; B, G, R and a fourth channel that only makes OpenCV's warp faster."""
        img = self.camera.astype(np.float32) if self._ca is None else self._ca.rescaled(*self.size).apply(self.camera)
        return cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)


class ColourView:
    """The newest frames in colour, for looking at. The engine only passes references on; the work is done by whoever
    asks (the window, when it draws), so the engine's lock is never held for a picture. Use from one thread."""

    def __init__(self, frames: list[tuple[ColourFrame, np.ndarray]]):
        self._frames = frames  # (frame, position), oldest first; more than one while the view is still

    @property
    def camera_bgr(self) -> np.ndarray:
        """The newest frame as the camera sent it (ColourFrame.camera)."""
        return self._frames[-1][0].camera

    @functools.cached_property
    def picture_bgr(self) -> np.ndarray:
        """The mean of the frames, each moved onto the newest like LiveEngine._aligned_average, without colour fringes;
        B, G, R, float32. Pixels a moved frame does not cover repeat its edge."""
        newest, at = self._frames[-1]
        if len(self._frames) == 1:
            return cv2.cvtColor(newest.picture, cv2.COLOR_BGRA2BGR)
        acc = np.zeros_like(newest.picture)
        for frame, pos in self._frames:
            d = at - pos
            img = frame.picture
            if max(abs(d[0]), abs(d[1])) > 0.05:  # px: less is not visible, and a stand nobody touches moves by 0.01
                img = cv2.warpAffine(img, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), frame.size,
                                     flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            cv2.accumulate(img, acc)
        return cv2.cvtColor(acc * np.float32(1.0 / len(self._frames)), cv2.COLOR_BGRA2BGR)


@dataclass
class Snapshot:
    preview: np.ndarray | None = None
    preview_rgb: np.ndarray | None = None  # colour preview matching `preview`, when colour mode is on
    colour: ColourView | None = None  # the newest frames in colour, for looking at (LiveEngine.colour_view)
    state: State = State.DWELL
    fps_in: float = 0.0
    fps_proc: float = 0.0
    shift_px: float = 0.0
    response: float = 0.0
    z_score: float = 0.0
    brenner_hist: list = field(default_factory=list)
    saturation: float = 0.0
    sweep_frames: int = 0
    coverage: np.ndarray | None = None  # per-pixel running max of focus energy during the sweep (preview res)
    in_focus: np.ndarray | None = None  # pixels currently within 70% of their running max
    frame_shape: tuple[int, int] = (0, 0)
    mosaic_version: int = 0
    mosaic_lost: bool = False
    mosaic_hold: str | None = None  # why live frames are not tracked into the mosaic (another objective or mode)
    dwell_frames: int = 0
    seq: int = 0
    mosaic_xy: tuple = (0.0, 0.0)  # live camera position in mosaic pixels (preview scale)
    preview_shape: tuple = (0, 0)
    sweep_completeness: float = 0.0  # live: fraction of the field that has gone blurry -> sharp -> blurry
    engine_error: str | None = None  # last processing failure (the engine keeps running)
    source_generation: int = 0
    mosaic_generation: int = 0
    raw_p995: float | None = None  # 99.5th percentile of uncorrected camera luma (for auto-exposure)


ENGINE_THREAD_NAME = "live-engine"  # the names let the test suite find a thread nobody stopped (tests/conftest.py)
SWEEP_THREAD_NAME = "sweep-consumer"


class LiveEngine:
    def __init__(self, store: CalibrationStore, objective: Objective):
        self.store = store
        self.objective = objective
        self.sm = StateMachine()
        self.mosaic = Mosaic()
        self.source: FrameSource | None = None
        self.exposure: float | None = None
        self.linearize = False
        # the channel frames are measured on (calibration.FOCUS_CHANNELS): set from the source by the engine loop
        # (FrameSource.focus_channel), by hand in batch use and tests
        self.focus_channel = "luma"
        self.color_mode = False  # when True, colour frames flow through SweepBuffer.color_frames and the RGB mosaic
        # colour for looking at, whatever color_mode says: Snapshot.colour and the colour of still
        # images (the last 16 still frames). The measurement never reads it; the window switches it on. It is apart
        # from color_mode because that keeps every sweep frame in colour, 2 GB at 2046x1536.
        self.colour_view = False
        # (B, G, R) gains applied to every colour output (preview, sweep colour frames, colour mosaic), never to luma:
        # the measurement, darks and flats stay independent of the white balance
        self.wb_gains: tuple[float, float, float] | None = None
        # when an objective change restarts the mosaic, keep the previous objective's mosaic as an overview inset
        self.keep_overview_insets = True
        self.on_sweep = None  # callback(SweepCapture)
        self.on_objective_hint = None  # callback(ratio)
        self.sync_callbacks = False  # True: call on_sweep in the engine thread (deterministic batch processing)
        self._lock = threading.Lock()
        self._snap = Snapshot()
        self.verbose = False  # kept for callers; the console shows the log with -v (microtopos.logs)
        self._running = False
        self._thread = None
        self._last_seq = -1
        self._last_src = None
        self.source_generation = 0  # +1 whenever the source changes: older frames and requests are stale
        self.mosaic_generation = 0  # +1 whenever the mosaic restarts: late height maps are not pinned into it
        self.error: str | None = None
        self.errors = 0
        self._preroll = collections.deque(maxlen=PREROLL)
        self._seq_hist = collections.deque(maxlen=8)  # sequence numbers of the newest frames given to the state machine
        self._buf = SweepBuffer()
        self._sweep_pose = (0.0, 0.0)
        self._sweep_mgen = 0  # mosaic generation the open sweep's pose belongs to (sampled when it started)
        self._sweep_simulated = False
        self._sweep_manual = False  # the open sweep (if any) was captured under manual Z override
        self._n_preroll = 0
        self._stride, self._zcount = 1, 0
        self._held = None  # an incomplete sweep kept for HOLD_FRAMES in case focusing resumes
        self.on_stop = None  # callback(number of stops marked in the open capture), after each marked stop
        self._stop_req = False  # mark_stop asked for a stop; the engine thread starts collecting it
        self._stop = None  # the stop being collected: settle deadline, running sums, frame numbers
        self.stops_marked = 0  # stops marked in the open capture (read by the GUI; written by the engine thread)
        self.stop_frames = STOP_FRAMES  # frames averaged into each marked stop
        self._pending_patches: list = []
        self._mosaic_view = ((np.full((8, 8), np.nan, np.float32), (0, 0), 1), [], 0, 0, None)
        self._mosaic_rgb_view: np.ndarray | None = None
        self._view_version = -1
        self._view_t = 0.0
        self._areas_seen = 1
        self._mosaic_hold: str | None = None  # see _mosaic_mismatch
        self._cov = None
        self._dwell = collections.deque(maxlen=16)
        # per dwell frame: the camera's JPEG (bytes or recorded .jpg path) and, without one, the colour frame
        self._dwell_jpeg = collections.deque(maxlen=16)
        self._dwell_bgr = collections.deque(maxlen=16)
        self._avg = collections.deque(maxlen=8)  # (preview, position, ColourFrame) of the last still frames, for the display
        self._avg_pos = np.zeros(2)
        self._bhist = collections.deque(maxlen=200)
        self._calib_req = None
        self._flat_req = None  # an estimated-flat request (start_flat_estimate)
        self.flat_status: str | None = None  # the last estimate's outcome, for the GUI
        self.last_flat_estimate: dict | None = None  # FlatEstimator.result() of the last completed estimate
        self._ro_req = None  # rolling-shutter measurement in progress (start_readout_estimate)
        self.readout_status: str | None = None
        self._dist_req = None  # lens-distortion estimate in progress (start_distortion_estimate)
        self.distortion_status: str | None = None
        self.calib_error: str | None = None
        self.events: collections.deque = collections.deque(maxlen=500)  # (seq, text) for diagnostics
        self._last_state = None
        self._t0 = time.perf_counter()
        self._corrector = None
        self._corrector_key = None
        self.mosaic_version = 0

    # ------------------------------------------------------------------ control
    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name=ENGINE_THREAD_NAME)
        self._thread.start()

    def stop(self) -> bool:
        """Stop the engine thread; True when it has really stopped."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
            return not self._thread.is_alive()
        return True

    def set_source(self, src: FrameSource | None):
        with self._lock:
            self.source = src
            self.source_generation += 1
            self._last_seq, self._last_src = -1, None
            self._cancel_calibration("the source changed")
            self._reset_motion()
            self.mosaic.reset()  # a different source shows a different specimen or scale
            self.mosaic_generation += 1
            self.mosaic_version += 1

    def set_objective(self, obj: Objective, restart_mosaic: bool = False, keep_insets: bool = False) -> bool:
        """Switch to `obj`. With restart_mosaic, a mosaic made with another objective (its pixels have another
        scale, _mosaic_mismatch) is restarted for `obj`, keeping its insets if keep_insets and, if
        keep_overview_insets is set and the magnification changes, adding the old mosaic as an overview inset, all
        placed in the new mosaic's coordinates (_restart_mosaic). A mosaic made with `obj` (an opened session)
        is kept and tracked into again. Returns whether the mosaic was restarted."""
        with self._lock:
            old_obj = self.objective
            restart = restart_mosaic and self.mosaic.objective != obj.name
            if restart:
                self._restart_mosaic(keep_insets, obj, overview=self.keep_overview_insets
                                     and obj.magnification != old_obj.magnification)
            self.objective = obj
            self._corrector_key = None
            self._cancel_calibration("the objective changed")
            self._reset_motion()
            return restart

    def mark_stop(self) -> bool:
        """The user is at the next stop of a stepped Z capture and has let go of the knob. The engine skips the
        frames of the next STOP_SETTLE_S, then averages `stop_frames` into that stop. False (nothing asked) while
        no manual Z capture is open or the previous stop is still being collected. Called from the GUI thread: it
        only sets a flag the engine thread reads, so it never waits for the engine."""
        if self.sm.override != Override.Z or self._stop_req or self._stop is not None:
            return False
        self._stop_req = True
        return True

    @property
    def stop_busy(self) -> bool:
        """A marked stop is waiting to settle or being averaged."""
        return self._stop_req or self._stop is not None

    def _collect_stop(self, state, corr, cbgr, seq, ts, z_true) -> None:
        if state != State.Z_SWEEP:
            if self.sm.override == Override.Z:  # the capture is still opening: its first frame comes next
                return
            if self._stop is not None or self._stop_req:  # Finish came before the stop was complete: not kept
                self.log("marked stop not kept: the capture ended before its frames were taken", seq)
            self._stop_req, self._stop = False, None
            return
        if self._stop_req:
            self._stop_req = False
            self._stop = {"after": ts + STOP_SETTLE_S, "sum": None, "csum": None, "seqs": [], "stamps": [], "z": []}
        st = self._stop
        if st is None or ts < st["after"]:
            return
        f = np.asarray(corr, np.float32)  # the corrected luma before it is rounded to 8 bits
        st["sum"] = f.copy() if st["sum"] is None else st["sum"] + f
        if cbgr is not None:
            c = cbgr.astype(np.float32)
            st["csum"] = c if st["csum"] is None else st["csum"] + c
        st["seqs"].append(seq)
        st["stamps"].append(ts)
        st["z"].append(z_true)
        n = len(st["seqs"])
        if n < max(1, int(self.stop_frames)):
            return
        color = np.clip(st["csum"] / n + 0.5, 0, 255).astype(np.uint8) if st["csum"] is not None else None
        self._buf.stops.append({"frame": st["sum"] / n, "color": color, "seqs": st["seqs"], "stamps": st["stamps"],
                                "z": st["z"]})
        self._stop = None
        self.stops_marked = len(self._buf.stops)
        self.log(f"stop {self.stops_marked} marked: frames {st['seqs'][0]}..{st['seqs'][-1]}", seq)
        if self.on_stop:
            self.on_stop(self.stops_marked)

    def set_override(self, mode: Override):
        with self._lock:
            self.sm.override = mode

    def reset_mosaic(self, keep_insets: bool = False):
        """Start a new mosaic; with keep_insets the insets are kept, placed in the new mosaic's coordinates."""
        with self._lock:
            self._restart_mosaic(keep_insets, self.objective)

    def _preview_um(self, obj: Objective, shape) -> float:
        """Lateral scale of a live preview of `shape` with `obj`: the calibration's, else nominal."""
        return self.store.get(obj).um_per_px(shape[1], obj, shape[0])

    def _restart_mosaic(self, keep_insets: bool, obj: Objective, overview: bool = False) -> None:
        """Replace the mosaic by an empty one for `obj` (call under the lock).

        Inset positions are in the old mosaic's µm frame. The new mosaic's first keyframe is the next view, at the
        camera's current place, so every kept inset (and, with `overview`, the old mosaic itself as an inset at
        its scale) is moved by the camera's view centre: from its place in the old frame to the first view's
        centre in the new one. This assumes the stage does not move before the next frame and, across an
        objective change, parcentred objectives. While tracking is lost the camera's last known position is used:
        an objective change loses the track itself (the view changes) before the new objective is selected. When
        the camera is not tracked into the old mosaic at all (another objective or camera mode) its position there
        is unknown: then nothing can be placed and no inset is kept. An old mosaic with no keyframes at all is
        not that case: no frame was ever tracked into it, so the camera has not moved within it (the first
        tracked frame always adds a keyframe, so x/y are still the origin), and its insets already sit in the
        frame whose origin is the camera's current place — the same place the new mosaic starts from. They are
        therefore kept unshifted, on the same "the stage does not move before the next frame" assumption as the
        anchored case, and no "without its insets" message is logged for them."""
        m = self.mosaic
        shape = m.frame_shape or (tuple(self._snap.preview_shape) if self._snap.preview_shape[0] else None)
        um_new = self._preview_um(obj, shape) if shape else None
        insets = list(m.insets) if keep_insets else []
        if m.keyframes:
            anchor = None
            if m.um_per_px and self._mosaic_hold is None:
                h, w = m.frame_shape
                anchor = ((m.x + (w - 1) / 2.0) * m.um_per_px, (m.y + (h - 1) / 2.0) * m.um_per_px)
            if overview and anchor is not None:
                img, origin = m.image()
                if np.isfinite(img).any():
                    insets.append(MosaicInset(m.objective, m.um_per_px, origin[0] * m.um_per_px,
                                              origin[1] * m.um_per_px, img, m.current_area))
            if insets and (anchor is None or um_new is None):
                self.log("mosaic restarted without its insets: where the camera is in the old mosaic is unknown")
                insets = []
            elif insets:
                h, w = shape
                sx, sy = (w - 1) / 2.0 * um_new - anchor[0], (h - 1) / 2.0 * um_new - anchor[1]
                insets = [MosaicInset(it.objective, it.um_per_px, it.x_um + sx, it.y_um + sy, it.image, 0)
                          for it in insets]
        m.reset()
        m.insets.extend(insets)
        if um_new is not None:  # what the new mosaic's pixels will be (the engine refreshes it while tracking)
            m.objective, m.um_per_px = obj.name, um_new
        self._areas_seen = 1
        self._pending_patches.clear()
        self.mosaic_generation += 1
        self.mosaic_version += 1

    def mosaic_state(self) -> tuple[dict, dict[str, np.ndarray]]:
        """Serialized pose graph of the live mosaic, taken under the engine lock (the engine thread mutates the
        mosaic); safe to write to disk afterwards, the arrays are never modified in place."""
        with self._lock:
            return self.mosaic.to_state_arrays()

    def load_mosaic_state(self, meta: dict, arrays: dict[str, np.ndarray]):
        """Replace the mosaic with a serialized pose graph (keyframes, edges, patches, insets) and re-render.

        The replaced mosaic's coordinates mean nothing in the loaded one, so this is a new mosaic generation: a
        height map from a sweep captured before the load is not pinned into it (as after reset_mosaic)."""
        with self._lock:
            self.mosaic.load_state_arrays(meta, arrays)
            self._areas_seen = self.mosaic.areas
            self._pending_patches.clear()
            self.mosaic_generation += 1
            self.mosaic_version += 1
        self._render_now()

    def _render_now(self):
        """Render the current mosaic state into the snapshot view (called from the GUI thread). The canvas is
        snapshotted under the lock and rendered after it (copy-on-write: the engine thread cannot change it)."""
        with self._lock:
            req = self._render_request()
        self._render(*req)

    def _render_request(self):
        """Arguments of _render for the current state; call under the lock."""
        return self.mosaic.canvas_snapshot(), self.mosaic_version, len(self.mosaic.keyframes)

    def _reset_motion(self):
        self.sm.reset()
        self._held = None
        self._preroll.clear()
        self._seq_hist.clear()
        self._buf = SweepBuffer()
        self._stop_req, self._stop = False, None
        self.stops_marked = 0
        self._sweep_simulated = False
        self._sweep_manual = False
        self._n_preroll = 0
        self._cov = None
        self._dwell.clear()
        self._dwell_jpeg.clear()
        self._dwell_bgr.clear()
        self._avg.clear()
        self._avg_pos = np.zeros(2)

    def request_calibration(self, kind: str, n: int = 24):
        """Average the next n raw frames into a dark or flat frame. The source, objective, exposure and gamma
        setting are frozen now; if any changes before the average is complete, the request is cancelled."""
        with self._lock:
            if isinstance(self.source, SimulatorSource) and self.store.directory is not None:
                self.calib_error = f"{kind.capitalize()} frame cancelled: the simulator never writes to disk."
                self._calib_req = None
                return
            self.calib_error = None
            self._calib_req = {"kind": kind, "n": n, "frames": [], "gen": self.source_generation,
                               "objective": self.objective.name, "exposure": self.exposure,
                               "linearize": self.linearize, "shape": None}

    def _cancel_calibration(self, why: str):
        if self._calib_req is not None:
            self.calib_error = f"{self._calib_req['kind'].capitalize()} frame cancelled: {why}."
            self._calib_req = None

    def start_flat_estimate(self) -> None:
        """Estimate this objective's flat field from the frames of the next pan (flatfield.FlatEstimator) and store
        it like a recorded flat, under the current capture size and exposure. The source, objective, exposure and
        gamma setting are frozen now; a change cancels the estimate."""
        with self._lock:
            self.flat_status = None
            self._flat_req = {"gen": self.source_generation, "objective": self.objective.name,
                              "exposure": self.exposure, "linearize": self.linearize, "est": None}

    def cancel_flat_estimate(self, why: str = "cancelled") -> None:
        with self._lock:
            if self._flat_req is not None:
                self._flat_req = None
                self.flat_status = f"Flat estimate {why}."

    def flat_estimate_progress(self) -> dict | None:
        """The running estimate's FlatEstimator.progress(), or None when none is running."""
        r = self._flat_req
        est = None if r is None else r["est"]
        return None if est is None else est.progress()

    def _feed_flat_estimate(self, raw: np.ndarray, feat) -> None:
        """Offer every frame to the estimator with the motion detector's shift (its own gate picks the frames). On
        the simulator this gave the same gain error as shifts measured by register_pair (0.5-1.3 % either way), so
        no second registration runs on the engine thread. A scene cut (no measurable motion) restarts the chain."""
        r = self._flat_req
        if (r["gen"] != self.source_generation or r["objective"] != self.objective.name
                or r["exposure"] != self.exposure or r["linearize"] != self.linearize
                or (r["est"] is not None and r["est"].shape != raw.shape)):
            self._flat_req = None
            self.flat_status = "Flat estimate cancelled: the camera mode, exposure or objective changed."
            return
        h, w = raw.shape
        if r["est"] is None:
            cal = self.store.get(self.objective)
            dark = cal.darks.get(radiometric_key(raw.shape, self.exposure, self.focus_channel))
            if self.linearize:
                resp = self.response_for(raw.shape)
                sat_lim = float(bgr_to_luma(np.array([[round(SATURATED_LUMA)]], np.uint8), True, resp)[0, 0])
                black_lim = float(bgr_to_luma(np.array([[round(BLACK_FLOOR)]], np.uint8), True, resp)[0, 0])
            else:
                sat_lim, black_lim = SATURATED_LUMA, BLACK_FLOOR
            r["est"] = FlatEstimator(raw.shape, downsample=max(2, w // 320), dark=dark,
                                     saturation=sat_lim, black_floor=black_lim)
            r["est"].add(raw, None)
            return
        if feat.cut:
            r["est"].break_chain()
            r["est"].add(raw, None)
            return
        r["est"].add(raw, (feat.dx_field * w, feat.dy_field * h))
        if r["est"].progress()["ready"]:
            res = r["est"].result()
            rkey = radiometric_key(raw.shape, self.exposure, self.focus_channel)
            self._flat_req = None
            note = (f"{FLAT_ESTIMATED}: {res['pairs']} frame pairs, {res['travel']:.1f} fields of travel, residual "
                    f"{res['residual_rms']:.3f}, brightness change {res['brightness_rms']:.3f} (log units)")
            if self.store.directory is not None and isinstance(self.source, SimulatorSource):
                self.flat_status = "Flat estimated, not stored: the simulator never writes to disk. " + note
                self.last_flat_estimate = res
                return
            cal = self.store.get(self.objective)
            with self.store._lock:
                cal.flats[rkey] = res["flat"]
                cal.flat_sources[rkey] = note
                self.store.touch(self.objective)
                self.store.save()
            self.last_flat_estimate = res
            self.flat_status = f"Flat stored for {rkey}. " + note

    # ---------------------------------------------------------------- rolling shutter
    def readout_for(self, shape: tuple[int, int]) -> float | None:
        """The camera's measured rolling-shutter readout fraction for this capture size, or None."""
        cam = getattr(self.source, "camera_name", "")
        key = (cam, tuple(shape[:2]))
        if getattr(self, "_ro_key", None) != key:
            v = self.store.get_camera_value("readout", cam, shape[:2])
            rho = None
            if isinstance(v, dict) and v.get("rho") is not None:
                try:
                    cand = float(v["rho"])
                    if math.isfinite(cand):
                        rho = cand
                except (TypeError, ValueError):
                    pass
            self._ro_key, self._ro = key, rho
        return self._ro

    def forget_readout(self) -> None:
        self._ro_key = None

    def start_readout_estimate(self) -> None:
        """Collect (still frame, fast-pan frame) pairs for rollingshutter.estimate_readout: the user holds still,
        then pans fast, stops, pans fast in another direction... Pairs are taken while the view is within
        READOUT_REACH of the still frame (preview pixels, the velocities' unit)."""
        with self._lock:
            self.readout_status = None
            self._ro_req = {"gen": self.source_generation, "ref": None, "disp": np.zeros(2), "pairs": [],
                            "shape": None, "prev_shape": None}

    def cancel_readout_estimate(self, why: str = "cancelled") -> None:
        with self._lock:
            if self._ro_req is not None:
                self._ro_req = None
                self.readout_status = f"Rolling shutter measurement {why}."

    def readout_progress(self) -> tuple[int, int] | None:
        r = self._ro_req
        return None if r is None else (len(r["pairs"]), READOUT_PAIRS)

    def take_readout_pairs(self) -> tuple[list, tuple[int, int]] | None:
        """The collected pairs and the frame shape they belong to, once READOUT_PAIRS are in (ends the request)."""
        with self._lock:
            r = self._ro_req
            if r is None or len(r["pairs"]) < READOUT_PAIRS:
                return None
            self._ro_req = None
            return r["pairs"], r["shape"]

    def _feed_readout(self, prev: np.ndarray, feat) -> None:
        r = self._ro_req
        if len(r["pairs"]) >= READOUT_PAIRS:
            return
        if r["shape"] is None:
            r["shape"] = self._frame_shape
            r["prev_shape"] = prev.shape
        if (r["gen"] != self.source_generation
                or r["prev_shape"] != prev.shape
                or r["shape"] != self._frame_shape):
            self._ro_req = None
            self.readout_status = "Rolling shutter measurement cancelled: the camera or capture size changed."
            return
        ph, pw = prev.shape
        shift = np.array([feat.dx_field * pw, feat.dy_field * ph])
        v = self._velocity(feat, pw, ph)
        speed = float(np.hypot(*v))
        if speed < READOUT_STILL_PX and not feat.cut:  # at rest: this frame is the new still reference
            r["ref"] = (prev.copy(), (float(v[0]), float(v[1])))
            r["disp"] = np.zeros(2)
            r["shape"] = self._frame_shape
            r["prev_shape"] = prev.shape
            return
        if r["ref"] is None:
            return
        r["disp"] = r["disp"] + shift
        if feat.cut or float(np.hypot(*r["disp"])) > READOUT_REACH * min(pw, ph):
            r["ref"] = None  # too far from the still frame (or lost): wait for the next stop
            return
        if speed >= READOUT_FAST_PX:
            r["pairs"].append((r["ref"][0], r["ref"][1], prev.copy(), (float(v[0]), float(v[1]))))

    def _velocity(self, feat, pw: int, ph: int) -> np.ndarray:
        """Motion per SOURCE frame (preview px): the engine processes the newest frame and may skip some, so the shift
        since the previous processed frame is divided by the sequence gap. The rolling shutter's skew follows the
        speed per frame interval (a skipped frame halved the measured readout in a GUI run)."""
        step = self._seq_hist[-1] - self._seq_hist[-2] if len(self._seq_hist) >= 2 else 1
        return np.array([feat.dx_field * pw, feat.dy_field * ph]) / max(1, step)

    def _mosaic_frame(self, prev, prev_rgb, feat, shape):
        """The preview (and its colour) as the mosaic should stitch it: the rolling shutter's skew of this frame's
        motion removed first, then the objective's radial distortion (the camera applied them in the reverse order:
        the optics distort, then the rows are read out one after another)."""
        ph, pw = prev.shape
        rho = self.readout_for(shape)
        if rho is not None:
            v = self._velocity(feat, pw, ph)
            if np.hypot(*v) >= READOUT_STILL_PX:
                prev = rollingshutter.deskew(prev, v, rho)
                prev_rgb = None if prev_rgb is None else rollingshutter.deskew(prev_rgb, v, rho)
        maps = self._undistort_maps(shape, (ph, pw))
        if maps is not None:
            prev = cv2.remap(prev, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if prev_rgb is not None:
                prev_rgb = cv2.remap(prev_rgb, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return prev, prev_rgb

    def _undistort_maps(self, shape, preview_shape):
        """remap maps of the objective's estimated distortion at preview size (the model is normalised to the
        half-diagonal, so it carries over to a scaled copy of the same field), cached; None without a model."""
        cal = self.store.get(self.objective)
        d = cal.distortion.get(f"{shape[1]}x{shape[0]}")
        sig = (d.get("k1"), d.get("k2")) if isinstance(d, dict) else None
        key = (self.objective.name, tuple(shape[:2]), tuple(preview_shape), sig)
        if getattr(self, "_undist_key", None) != key:
            model = distortion_for(cal, shape[:2])
            self._undist_key = key
            self._undist_maps = None if model is None else \
                RadialModel(tuple(preview_shape), model.k1, model.k2).undistort_maps()
        return self._undist_maps

    # ---------------------------------------------------------------- lens distortion
    def start_distortion_estimate(self) -> None:
        """Estimate the objective's radial distortion from the next pan (distortion.DistortionEstimator). The GUI
        takes the estimator once it is ready (take_distortion_estimator) and solves it off the engine thread."""
        with self._lock:
            self.distortion_status = None
            self._dist_req = {"gen": self.source_generation, "objective": self.objective.name, "est": None,
                              "shape": None}

    def cancel_distortion_estimate(self, why: str = "cancelled") -> None:
        with self._lock:
            if self._dist_req is not None:
                self._dist_req = None
                self.distortion_status = f"Lens distortion measurement {why}."

    def distortion_progress(self) -> dict | None:
        r = self._dist_req
        return None if r is None or r["est"] is None else r["est"].progress()

    def take_distortion_estimator(self):
        """(estimator, frame shape, objective name) once ready (ends the request), else None."""
        with self._lock:
            r = self._dist_req
            if r is None or r["est"] is None or not r["est"].progress()["ready"]:
                return None
            self._dist_req = None
            return r["est"], r["shape"], r["objective"]

    def _feed_distortion(self, raw: np.ndarray, feat) -> None:
        r = self._dist_req
        if r["gen"] != self.source_generation or r["objective"] != self.objective.name \
                or (r["shape"] is not None and r["shape"] != raw.shape):
            self._dist_req = None
            self.distortion_status = "Lens distortion measurement cancelled: the camera mode or objective changed."
            return
        h, w = raw.shape
        if r["est"] is None:
            cal = self.store.get(self.objective)
            dark = cal.darks.get(radiometric_key(raw.shape, self.exposure, self.focus_channel))
            r["est"] = DistortionEstimator(raw.shape, dark=float(np.mean(dark)) if dark is not None else 0.0)
            r["shape"] = raw.shape
            r["est"].add(raw, None)
            return
        if r["est"].progress()["ready"]:
            return
        if not feat.cut:  # a cut has no measurable motion: the frame is not offered
            r["est"].add(raw, (feat.dx_field * w, feat.dy_field * h))

    def calibration_progress(self):
        c = self._calib_req
        return None if c is None else (c["kind"], len(c["frames"]), c["n"])

    def dwell_frames(self) -> list[np.ndarray]:
        with self._lock:
            return list(self._dwell)

    def _aligned_average(self) -> np.ndarray:
        """Mean of the averaging buffer, each frame translated (bilinear) onto the newest frame's position; pixels a
        shifted frame does not cover use only the frames that cover them."""
        newest = self._avg[-1][1]
        h, w = self._avg[-1][0].shape
        acc = np.zeros((h, w), np.float64)
        cnt = np.zeros((h, w), np.float64)
        ones = np.ones((h, w), np.float32)
        for img, pos, _colour in self._avg:
            d = newest - pos
            M = np.float32([[1, 0, d[0]], [0, 1, d[1]]])
            acc += cv2.warpAffine(img.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR)
            cnt += cv2.warpAffine(ones, M, (w, h), flags=cv2.INTER_LINEAR)
        return (acc / np.maximum(cnt, 1e-6)).astype(np.float32)

    def dwell_still(self) -> DwellStill:
        """Everything a still-image product (stack, super-resolution) needs about the current still frames, taken
        under the lock in one piece so the frames, their JPEG data and the corrections belong together."""
        with self._lock:
            frames = list(self._dwell)
            shape = frames[0].shape if frames else (0, 0)
            jpegs = list(self._dwell_jpeg)
            bgrs = list(self._dwell_bgr)
            return DwellStill(frames=frames,
                              jpegs=jpegs if frames and all(j is not None for j in jpegs) else None,
                              colour=bgrs if frames and all(b is not None for b in bgrs) else None,
                              corrector=self._corrector_for(shape) if frames else None,
                              linearize=self.linearize, wb_gains=self.wb_gains, exposure=self.exposure,
                              objective=self.objective, color_mode=self.color_mode or self.colour_view,
                              lateral_ca=(self.lateral_ca_for(shape)
                                          if frames and (self.color_mode or self.colour_view) else None),
                              response=self.response_for(shape) if frames and self.linearize else None)

    def snapshot(self) -> Snapshot:
        return self._snap  # replaced atomically by the engine thread; never blocks the GUI

    def _emit(self, buf: SweepBuffer, pose, n_pre, shape, simulated, prev_shape, manual: bool = False,
              mosaic_generation: int | None = None):
        """Deliver a sweep. `pose` is the mosaic position when the sweep started and `mosaic_generation` the
        generation of the mosaic that position is in (sampled at the same moment: a mosaic restarted or replaced
        during the sweep makes the pose stale, and the height map is then not pinned)."""
        if len(buf) - n_pre < 8 or not self.on_sweep:
            return
        z = None if any(v is None for v in buf.z) else np.array(buf.z)
        c_frames = list(buf.color_frames) if self.color_mode and all(c is not None for c in buf.color_frames) else None
        frames = list(buf.frames)
        if any(isinstance(f, KeptJpeg) for f in frames):
            frames = SweepFrames(frames)
            c_frames = SweepFrames(c_frames, colour=True) if c_frames is not None else None
        cap = SweepCapture(frames, z, pose, self.objective.name, shape, simulated, _completeness(buf.tiles),
                           list(buf.seqs), list(buf.stamps), getattr(self.source, "source_id", ""),
                           self.source_generation,
                           self.mosaic_generation if mosaic_generation is None else mosaic_generation,
                           self.exposure, self.linearize, prev_shape,
                           self.objective, manual=manual, color_frames=c_frames,
                           white_balance=self.wb_gains if c_frames is not None else None,
                           linearization=self.linearization(shape), focus_channel=self.focus_channel,
                           lateral_ca=self.lateral_ca_for(shape) if c_frames is not None else None,
                           stops=list(buf.stops), pause_stride=coarse_stride(len(frames)))
        if self.sync_callbacks:
            self.on_sweep(cap)
        else:
            threading.Thread(target=self.on_sweep, args=(cap,), daemon=True, name=SWEEP_THREAD_NAME).start()

    def log(self, text: str, seq: int = 0, level: int = logging.INFO):
        """An engine event: kept for Diagnostics and written to the log (microtopos.logs)."""
        line = f"{time.perf_counter() - self._t0:7.1f}s #{seq:<5d} {text}"
        self.events.append(line)  # shown in Diagnostics
        _log.log(level, "#%d %s", seq, text)

    def mosaic_image(self):
        """Latest mosaic rendering, prepared by the engine thread:
        ((preview image, origin, reduction d), height partitions, n_keyframes, n_patches)."""
        return self._mosaic_view[:4]

    def mosaic_view(self):
        """mosaic_image() plus the scale of that rendering's pixel grid (µm per full-resolution mosaic pixel, None
        when the mosaic has not recorded one), read together: (view, partitions, n_keyframes, n_patches, um)."""
        return self._mosaic_view

    def _mosaic_mismatch(self, shape) -> str | None:
        """Why a live preview of `shape` cannot be tracked into the mosaic, or None when it can.

        Mosaic pixels are preview pixels of one objective and camera mode (Mosaic.objective, frame_shape). A
        frame from another objective has another scale, one from another mode another size (and possibly field):
        tracking it into the mosaic would merge two scales into one pose graph or fail on the size. Such a mosaic
        (typically an opened session) is kept as it is and frames are not tracked until the objective and mode
        match again; Reset mosaic starts a new one for the current objective."""
        m = self.mosaic
        if not m.keyframes:
            return None
        if m.objective != self.objective.name:
            return f"the mosaic was made with {m.objective or 'an unrecorded objective'}, not {self.objective.name}"
        if m.frame_shape != tuple(shape):
            fh, fw = m.frame_shape
            return f"the mosaic was made at preview {fw}×{fh}, the camera now gives {shape[1]}×{shape[0]}"
        return None

    def mosaic_full(self):
        """Full-resolution mosaic canvas and its height partitions, e.g. for saving. The canvas is snapshotted
        under the engine lock (briefly) and rendered after it: the image shows one state of the mosaic. Insets are
        not drawn into it (they are saved with the mosaic state; the live view draws them under the canvas)."""
        with self._lock:
            snap = self.mosaic.canvas_snapshot()
        img, origin, _ = render_tiles(snap.tiles, snap.tile, 1, snap.tiles_low)
        return (img, origin), height_partitions(snap.patches)

    def add_height_patch(self, pose, edf_preview, height_preview, z_unit, z_key=None, rid="",
                         mosaic_generation: int | None = None):
        """Queue a height map for the mosaic. It is applied by the engine thread only if the mosaic is still the
        one the sweep was captured in (same mosaic generation); a reset or source change makes it stale."""
        self._pending_patches.append(("add", pose, edf_preview, height_preview, z_unit, z_key, rid,
                                      self.mosaic_generation if mosaic_generation is None else mosaic_generation))

    def remove_height_patch(self, rid: str):
        self._pending_patches.append(("remove", rid))

    # ------------------------------------------------------------------ loop
    def _corrector_for(self, shape):
        cal = self.store.get(self.objective)
        key = radiometric_key(shape, self.exposure, self.focus_channel)
        full_key = (self.objective.name, key, id(cal.darks.get(key)), id(cal.flats.get(key)))
        if full_key != self._corrector_key:
            self._corrector = RadiometricCorrector(cal.darks.get(key), cal.flats.get(key))
            self._corrector_key = full_key
        return self._corrector

    def _loop(self):
        t0, n = time.perf_counter(), 0
        fps_proc = 0.0
        while self._running:
            src, gen = self.source, self.source_generation
            item = src.latest() if src else None
            if item is None or (src is self._last_src and item[2] == self._last_seq):
                time.sleep(0.004)
                continue
            bgr, ts, seq, truth = item
            render = None
            with self._lock:
                if gen != self.source_generation or src is not self.source:  # switched while we fetched
                    continue
                self.focus_channel = src.focus_channel
                self._last_src, self._last_seq = src, seq
                try:
                    render = self._process(bgr, truth, src.fps, fps_proc, seq, ts, src.jpeg_for(seq))
                except Exception as e:  # noqa: BLE001 - one bad frame must not kill the engine
                    self.errors += 1
                    self.error = f"{type(e).__name__}: {e}"
                    self.log(f"processing error ({self.errors}): {self.error}", seq, logging.ERROR)
                    if self.errors <= 3:  # the first few with their traceback; a bad frame can repeat every frame
                        _log.error("traceback of processing error %d", self.errors, exc_info=True)
                    self._snap = Snapshot(**{**self._snap.__dict__, "engine_error": self.error})
            src.consumed(seq)
            if render is not None:  # render outside the lock: controls never wait for it
                self._render(*render)
            n += 1
            if time.perf_counter() - t0 > 1:
                fps_proc, t0, n = n / (time.perf_counter() - t0), time.perf_counter(), 0

    def process_frame(self, bgr, ts: float, seq: int, truth=None, render: bool = False, jpeg=None) -> None:
        """Synchronous processing of one frame (batch mode, tests). Exceptions propagate."""
        with self._lock:
            req = self._process(bgr, truth, 0.0, 0.0, seq, ts, jpeg)
            self._last_seq = seq
        if render and req is not None:
            self._render(*req)

    def flush(self) -> None:
        """End of input (batch mode): deliver a held or still-running sweep instead of dropping it."""
        with self._lock:
            if self._held is not None:
                held, self._held = self._held, None
                self._emit(held[0], held[1], held[2], held[4], held[5], held[6], manual=held[7],
                           mosaic_generation=held[8])
            elif self.sm.state == State.Z_SWEEP and len(self._buf) \
                    and _completeness(self._buf.tiles) >= MIN_COMPLETENESS:
                h, w = self._frame_shape  # of every frame in the buffer: another size starts a new one
                sim = self._sweep_simulated
                self._emit(self._buf, self._sweep_pose, self._n_preroll, (h, w), sim, self._snap.preview_shape,
                           manual=self.sm.override == Override.Z, mosaic_generation=self._sweep_mgen)
                self._buf = SweepBuffer()

    def _render(self, snap, version, nkf):
        """Render a canvas snapshot (Mosaic.canvas_snapshot) into the views the GUI polls; runs without the lock."""
        tiles, tile, patches = snap.tiles, snap.tile, snap.patches
        tiles_rgb = snap.tiles_rgb if self.color_mode else None
        # insets are drawn under the canvas, at their scale in this mosaic's grid (unknown grid: not drawn)
        insets = snap.insets if snap.um_per_px else []
        d = preview_factor(tiles, tile, 1600, inset_boxes(insets, snap.um_per_px) if insets else [])
        view = render_tiles(tiles, tile, d, snap.tiles_low)  # (grey image, origin, d): the grey view is always there
        rgb = None
        if tiles_rgb:
            # the colour canvas, cut to the grey view's box so that both share its origin and its µm axes
            rgb = _crop_rgb_to_view(render_tiles_rgb(tiles_rgb, tile, d), tiles_rgb, tile, view)
        if insets:
            view, rgb = underlay_insets(view, rgb, insets, snap.um_per_px)
        self._mosaic_view = (view, height_partitions(patches), nkf, len(patches), snap.um_per_px)
        self._mosaic_rgb_view = rgb
        self._view_version = version

    def mosaic_image_rgb(self) -> np.ndarray | None:
        """Colour rendering (RGBA uint8, alpha = valid) aligned pixel for pixel with `mosaic_image()`'s image, or
        None when no colour keyframes were added. Prepared by the engine thread like `mosaic_image`."""
        return self._mosaic_rgb_view

    # The GUI changes the mosaic through these, under the engine lock: the engine thread splats into the same tiles.
    def set_mosaic_blending(self, mode: str):
        with self._lock:
            self.mosaic.set_blending(mode)
            self.mosaic_version += 1

    def set_mosaic_track_rotation(self, on: bool):
        with self._lock:
            self.mosaic.track_rotation = bool(on)

    def add_mosaic_inset(self, objective: str, um_per_px: float, x_um: float, y_um: float, image: np.ndarray):
        with self._lock:
            self.mosaic.add_inset(objective, um_per_px, x_um, y_um, image)
            self.mosaic_version += 1

    def response_for(self, shape: tuple[int, int]):
        """The measured response of the source's camera in this capture size (CalibrationStore.get_response)."""
        cam = getattr(self.source, "camera_name", "")
        key = (cam, tuple(shape[:2]))
        if getattr(self, "_response_key", None) != key:
            self._response_key, self._response = key, self.store.get_response(cam, shape[:2])
        return self._response

    def forget_response(self) -> None:
        """A response was measured or replaced: look it up again on the next frame."""
        self._response_key = None

    def lateral_ca_for(self, shape: tuple[int, int]):
        """The objective's measured lateral chromatic aberration for this capture size (colour outputs only)."""
        cal = self.store.get(self.objective)
        key = (self.objective.name, tuple(shape[:2]), cal.lateral_ca.get(f"{shape[1]}x{shape[0]}"))
        if getattr(self, "_ca_key", None) != key:
            self._ca_key, self._ca = key, lateral_ca_for(cal, shape[:2])
        return self._ca

    def linearization(self, shape: tuple[int, int]) -> str:
        """What 'linearize' means for frames of this size now: the provenance word for results."""
        if not self.linearize:
            return "off (gamma-encoded luma Y')" if self.focus_channel == "luma" else "off (green channel, as delivered)"
        c = self.response_for(shape)
        return (f"measured camera response (gamma-equivalent {c.gamma_equivalent():.2f})" if c is not None
                else "gamma 2.2 assumed (no measured response for this camera and size)")

    def _process(self, bgr, truth, fps_in, fps_proc, seq, ts, jpeg=None):
        response = self.response_for(bgr.shape) if self.linearize else None
        raw = focus_signal(bgr, self.focus_channel, self.linearize, response)
        if raw.shape != getattr(self, "_frame_shape", raw.shape):
            # a camera mode change (or reconnect at another size): motion, sweep and mosaic belong to the old mode
            self.log(f"frame size changed {self._frame_shape[1]}x{self._frame_shape[0]} -> "
                     f"{raw.shape[1]}x{raw.shape[0]}: motion tracking and the mosaic restart", seq)
            self._reset_motion()
            self.mosaic.reset()
            self.mosaic_generation += 1
            self.mosaic_version += 1
        self._frame_shape = raw.shape
        req = self._calib_req
        if req is not None:
            if req["shape"] is None:
                req["shape"] = raw.shape
            if (req["gen"] != self.source_generation or req["objective"] != self.objective.name
                    or req["exposure"] != self.exposure or req["linearize"] != self.linearize
                    or req["shape"] != raw.shape):
                self._cancel_calibration("the camera mode, exposure or objective changed while recording")
            elif _is_simulated(truth) and self.store.directory is not None:
                self._cancel_calibration("the simulator never writes to disk")
            else:
                req["frames"].append(raw)
                if len(req["frames"]) >= req["n"]:
                    cal = self.store.get(req["objective"])
                    avg = np.mean(np.stack(req["frames"]).astype(np.float64), 0).astype(np.float32)
                    rkey = radiometric_key(raw.shape, req["exposure"], self.focus_channel)
                    with self.store._lock:
                        (cal.darks if req["kind"] == "dark" else cal.flats)[rkey] = avg
                        if req["kind"] == "flat":
                            cal.flat_sources[rkey] = FLAT_RECORDED
                        self.store.touch(req["objective"])
                        self.store.save()
                    self._corrector_key = None
                    self._calib_req = None
        raw_luma = bgr_to_luma(bgr, False) if self.linearize else raw
        raw_p995 = float(np.percentile(raw_luma[::4, ::4], 99.5))
        corrector = self._corrector_for(raw.shape)
        corr = corrector(raw)
        sat = float(np.mean(raw_luma >= 250))
        full_u8 = _round_u8(corr)
        h, w = raw.shape
        pw = min(PREVIEW_W, w)
        ph = round(h * pw / w)
        prev = cv2.resize(corr, (pw, ph), interpolation=cv2.INTER_AREA) if pw < w else corr
        prev_rgb = None
        cbgr = apply_white_balance(bgr, self.wb_gains) if self.color_mode else None
        if self.color_mode:
            small = cv2.resize(cbgr, (pw, ph), interpolation=cv2.INTER_AREA) if pw < w else cbgr
            ca = self.lateral_ca_for((h, w))
            if ca is not None:  # the colour preview (and so the colour mosaic) without fringes, at preview size
                small = ca.rescaled(pw, ph).apply(small) if pw < w else ca.apply(small)
            prev_rgb = bgr_to_rgb_u8(small)
        colour = None
        if self.colour_view:
            colour = ColourFrame(bgr, (pw, ph), self.lateral_ca_for((h, w)) if bgr.ndim == 3 else None)

        while self._pending_patches:
            op = self._pending_patches.pop(0)
            if op[0] == "remove":
                if self.mosaic.remove_patch(op[1]):
                    self.mosaic_version += 1
                continue
            _, pose, e, hp, zu, zkey, rid, mgen = op
            if mgen != self.mosaic_generation:
                self.log("height map not pinned: its sweep was not captured in this mosaic (restarted or replaced "
                         "since, or not tracking at the time)", seq)
                continue
            self.mosaic.add_height_patch(pose[0], pose[1], e, hp, zu, zkey, rid)
            self.mosaic_version += 1
        um = self._preview_um(self.objective, prev.shape)
        hold = self._mosaic_mismatch(prev.shape)
        if hold != self._mosaic_hold:
            self.log(f"mosaic: live frames are not tracked into it: {hold}" if hold
                     else "mosaic: live frames are tracked into it again", seq)
            self._mosaic_hold = hold
        fm = focus_map(prev, "DoG band-pass", 9, self.objective.psf_sigma_px(um))
        th, tw = fm.shape[0] // 6, fm.shape[1] // 6
        tiles = fm[:th * 6, :tw * 6].reshape(6, th, 6, tw).mean(axis=(1, 3)).ravel()
        if self.sm.state == State.Z_SWEEP:
            self.sm.sweep_complete = _completeness(self._buf.tiles + [tiles]) >= MIN_COMPLETENESS
        self._seq_hist.append(seq)
        state, feat, events = self.sm.update(prev)
        if self._flat_req is not None:
            self._feed_flat_estimate(raw, feat)
        if self._ro_req is not None:
            self._feed_readout(prev, feat)
        if self._dist_req is not None:
            self._feed_distortion(raw, feat)
        if state != self._last_state:
            self.log(f"state {state.value}  (shift {feat.shift_px:.1f}px, corr {feat.response:.2f}, z {feat.z_score:+.1f})", seq)
            self._last_state = state
        self._bhist.append(feat.brenner)
        z_true = getattr(truth, "focus_z_um", None)
        simulated = _is_simulated(truth)
        for ev in events:
            if ev.kind == "sweep_started":
                if self._held is not None and ev.detail.get("manual"):
                    # Start Z capture begins a new capture: the earlier, incomplete movement goes its own way
                    held, self._held = self._held, None
                    self.log("manual capture started: the earlier incomplete focus movement is not part of it", seq)
                    self._emit(held[0], held[1], held[2], held[4], held[5], held[6], mosaic_generation=held[8])
                if self._held is not None:  # focusing resumed soon after an incomplete sweep: continue it
                    self._buf, self._sweep_pose, self._n_preroll = self._held[:3]
                    self._sweep_simulated = self._held[5]
                    self._sweep_manual = self._held[7]
                    self._sweep_mgen = self._held[8]
                    self._held = None
                    self.log("sweep resumed (merged with the previous incomplete part)", seq)
                else:
                    self._buf = SweepBuffer()
                    self.stops_marked = 0
                    for item in self._preroll:  # the blurry start is part of the sweep
                        self._buf.append(*item)
                    self._n_preroll = len(self._buf)
                    self._sweep_pose = (self.mosaic.x, self.mosaic.y)
                    # not tracking into the mosaic: the pose is not this view's, so the height map is never pinned
                    self._sweep_mgen = self.mosaic_generation if hold is None else -1
                    self._sweep_simulated = simulated
                    self._sweep_manual = self.sm.override == Override.Z
                    self._cov = None
                self._stride, self._zcount = 1, 0
            elif ev.kind == "sweep_ended":
                aborted = bool(ev.detail.get("aborted"))
                if aborted:
                    # the frames that showed the motion are not part of the sweep; everything before them is one view
                    k = min(int(ev.detail.get("moving_frames", 1)), len(self._seq_hist))
                    self._buf.drop_from(self._seq_hist[-k])
                comp = _completeness(self._buf.tiles)
                manual = bool(ev.detail.get("manual"))
                self.log(f"sweep ended: {len(self._buf)} frames ({self._n_preroll} pre-roll), completeness "
                         f"{comp:.2f}{', ABORTED by motion' if aborted else ''}"
                         f"{', manual' if manual else ''}", seq)
                sim_sweep = self._sweep_simulated or simulated
                if aborted:
                    # a sweep that had already passed the field through focus is a sweep whatever happened next
                    # (the user moved on at once, or the fully defocused image stopped matching itself); an
                    # incomplete one is dropped, since after motion it cannot be continued
                    self._held = None
                    if comp >= MIN_COMPLETENESS:
                        self.log("the frames before the motion are a complete sweep: kept", seq)
                        self._emit(self._buf, self._sweep_pose, self._n_preroll, (h, w), sim_sweep, prev.shape,
                                   mosaic_generation=self._sweep_mgen)
                elif manual or comp >= MIN_COMPLETENESS:
                    self._emit(self._buf, self._sweep_pose, self._n_preroll, (h, w), sim_sweep, prev.shape,
                               manual=manual, mosaic_generation=self._sweep_mgen)
                else:  # incomplete: hold it for a few seconds in case focusing resumes
                    self._held = (self._buf, self._sweep_pose, self._n_preroll, seq + HOLD_FRAMES, (h, w), sim_sweep,
                                  prev.shape, manual, self._sweep_mgen)
                self._buf = SweepBuffer()
            elif ev.kind == "objective_change":
                self.log(f"view changed (magnification ratio {ev.detail.get('magnification_ratio')})", seq)
            if ev.kind == "objective_change" and self.on_objective_hint:
                self.on_objective_hint(ev.detail.get("magnification_ratio"))
        # what a sweep keeps of this frame: the camera's JPEG when there is one (far smaller), else the pixels
        kept, kept_c = full_u8, cbgr
        if jpeg is not None:
            kept = KeptJpeg(jpeg, FrameRecipe(self.focus_channel, self.linearize, response, corrector, self.wb_gains))
            kept_c = kept if self.color_mode else None
        self._preroll.append((kept, z_true, tiles, seq, ts, kept_c))
        if self._held is not None and (seq > self._held[3] or state == State.PAN):
            held, self._held = self._held, None
            if state != State.PAN:  # the stage moved: the held part no longer belongs to this view
                self._emit(held[0], held[1], held[2], held[4], held[5], held[6], mosaic_generation=held[8])

        self._collect_stop(state, corr, cbgr, seq, ts, z_true)
        in_focus = None
        if state == State.Z_SWEEP:
            if self._zcount % self._stride == 0:
                if self._buf.full(full_u8.nbytes):  # a long, slow sweep: thin it 2:1 instead of cutting it
                    self._buf.thin()  # sequence numbers are thinned too, so z spacing stays in source frames
                    self._n_preroll = (self._n_preroll + 1) // 2
                    self._stride *= 2
                self._buf.append(kept, z_true, tiles, seq, ts, kept_c)
            self._zcount += 1
            self._cov = fm if self._cov is None else np.maximum(self._cov, fm)
            in_focus = fm >= 0.7 * self._cov
        if hold is None and state in (State.PAN, State.DWELL, State.OBJECTIVE_CHANGE) \
                and self.sm.override != Override.PAUSE:
            # the mosaic's grid is this objective's preview at this mode: record (or refresh) what it is
            self.mosaic.objective, self.mosaic.um_per_px = self.objective.name, um
            was_lost = self.mosaic.lost
            m_prev, m_rgb = self._mosaic_frame(prev, prev_rgb, feat, (h, w))
            added, _ = self.mosaic.track(m_prev, rgb=m_rgb)
            ev = self.mosaic.last_event  # set by this track() call: a join also changes `areas`, the other way
            if ev == "new_area":
                self.log(f"mosaic: started separate area ({self.mosaic.areas} now; position of this view unknown)", seq)
            elif ev == "areas_joined":
                self.log(f"mosaic: this view links two areas; they are joined ({self.mosaic.areas} now)", seq)
            self._areas_seen = self.mosaic.areas
            if self.mosaic.lost != was_lost:
                self.log("mosaic tracking LOST" if self.mosaic.lost else "mosaic tracking recovered", seq)
            if added:
                self.mosaic_version += 1
        render = None
        now = time.perf_counter()
        if self.mosaic_version != self._view_version and now - self._view_t > 0.5:
            # rendering happens after the lock is released (at most twice a second, at display size)
            self._view_t = now
            render = self._render_request()
        if state == State.DWELL:
            self._dwell.append(full_u8)
            self._dwell_jpeg.append(jpeg)
            keep_colour = (self.color_mode or self.colour_view) and jpeg is None and bgr.ndim == 3
            self._dwell_bgr.append(bgr if keep_colour else None)
            # display only: the averaged frames are aligned on the newest one, so hand tremor does not blur the average.
            # Each frame is registered to the previous one (ECC at ~320 px: 0.007 px median error on a trembling test
            # texture, against 0.22 px for the motion detector's phase correlation, which blurred the average);
            # a failed registration restarts the average. this(x) = previous(x - d): a frame seen at position p moves
            # by p_now - p onto the newest.
            if self._avg:
                r = register_pair(self._avg[-1][0], prev, max(1, prev.shape[1] // 320))
                if r.ok:
                    self._avg_pos = self._avg_pos + r.warp[:, 2].astype(np.float64)
                else:
                    self._avg.clear()
                    self._avg_pos = np.zeros(2)
            self._avg.append((prev, self._avg_pos.copy(), colour))
            display = self._aligned_average() if len(self._avg) > 1 else prev
        else:
            self._dwell.clear()
            self._dwell_jpeg.clear()
            self._dwell_bgr.clear()
            self._avg.clear()
            self._avg_pos = np.zeros(2)
            display = prev
        view = None
        if colour is not None:
            view = ColourView([(c, at) for _p, at, c in self._avg if c is not None] or [(colour, np.zeros(2))])
        self._snap = Snapshot(
            preview=display.astype(np.float32), preview_rgb=prev_rgb, colour=view, state=state, fps_in=fps_in, fps_proc=fps_proc,
            shift_px=feat.shift_px,
            response=feat.response, z_score=feat.z_score, brenner_hist=list(self._bhist), saturation=sat,
            sweep_frames=len(self._buf), coverage=self._cov, in_focus=in_focus, frame_shape=(h, w),
            mosaic_version=self._view_version, mosaic_lost=self.mosaic.lost or hold is not None, mosaic_hold=hold,
            dwell_frames=len(self._dwell), seq=seq,
            mosaic_xy=(self.mosaic.x, self.mosaic.y), preview_shape=prev.shape,
            sweep_completeness=_completeness(self._buf.tiles) if state == State.Z_SWEEP and seq % 4 == 0
            else (self._snap.sweep_completeness if state == State.Z_SWEEP else 0.0),
            engine_error=self.error, source_generation=self.source_generation,
            mosaic_generation=self.mosaic_generation, raw_p995=raw_p995)
        return render


def _crop_rgb_to_view(rgb: np.ndarray | None, tiles_rgb: dict, tile: int, view) -> np.ndarray | None:
    """Cut the uncropped colour canvas (`render_tiles_rgb`, which starts at its own top-left tile) to the box of the
    grey view (`render_tiles`: image cropped to the valid area, origin in full-resolution mosaic pixels, reduction
    d). Pixels of that box with no colour data are transparent (alpha 0)."""
    if rgb is None:
        return None
    img, (ox, oy), d = view
    x0 = min(k[0] for k in tiles_rgb) * tile  # full-resolution position of the colour canvas's top-left pixel
    y0 = min(k[1] for k in tiles_rgb) * tile
    out = np.zeros((img.shape[0], img.shape[1], 4), np.uint8)
    cx, cy = (ox - x0) // d, (oy - y0) // d  # the grey box's top-left in colour-canvas pixels
    sx0, sy0 = max(0, cx), max(0, cy)
    sx1, sy1 = min(rgb.shape[1], cx + img.shape[1]), min(rgb.shape[0], cy + img.shape[0])
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - cy:sy1 - cy, sx0 - cx:sx1 - cx] = rgb[sy0:sy1, sx0:sx1]
    return out
