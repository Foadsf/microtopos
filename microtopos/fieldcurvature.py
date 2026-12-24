"""Field curvature of an objective, measured on a flat textured surface and subtracted from height maps.

The points an objective images sharply at one focus setting lie on a curved surface, not on a plane. In a focus sweep
the corners of a flat specimen therefore come into focus at another setting than its centre, and shape from focus
reports that difference as height: a bowl that belongs to the optics, the same in every map made with that objective
and camera mode. FieldCurvature is the reference for it: the smooth part of ONE height map of a surface known to be
flat, stored by CalibrationStore and subtracted by zstack.reconstruct before any levelling.

What the reference holds and what it cannot:
  * The surface is a paraboloid, bowl_um * r^2 with r the distance from the image centre in half image widths. How the
    flat surface was tilted on the stage cannot be told from a tilt of the focal surface (nor, for a paraboloid, from
    an optical axis beside the image centre), so tilt is never part of a reference and is left to levelling, as before.
    One coefficient, because more did not help. Five stepped sweeps with the ToupTek camera at 4x/0.10 (a blade on a
    caliper beam on 19 and twice on 20 December 2026, a turned comparator twice on 21 December) gave bowl_um = 104, 105,
    115, 107 and 109, each +/- 2 to 3. The bowl of any one of them, subtracted from any other, brought the spread of
    the levelled map (block medians) from about 20 um down to 4 on the beam and from 40 down to 8 on the comparator.
    Adding r^4 changed that by at most 0.5 um; separate x^2, xy, y^2 terms carried the cylinder form of the comparator
    over to the beam.
  * The curvature of the reference surface itself is taken for the optics and appears inverted in later maps, so it has
    to be flat to well below the heights to be measured. A cylinder is recognised and refused (MAX_ANISOTROPY); a
    surface curved alike in all directions cannot be told from the optics.
  * It is fitted to the reference surface only. The map being corrected is never fitted, so a specimen that is really
    curved keeps its curvature.
  * Heights are in µm along +z toward the objective. A map in focus frames, or of unknown direction, can neither be a
    reference nor be corrected: its scale or its sign is not known.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from . import units

FORMAT = "microtopos-field-curvature"
VERSION = 1

MIN_VALID_BLOCK = 0.2  # share of valid pixels for a block of the GRID x GRID layout to count as covered
GRID = 4
MIN_COVERED = 0.75  # share of the blocks that must be covered; the four corner blocks always must be
# The reference surface counts as flat and smooth when the block medians of its departure from the fitted surface have
# an rms below this share of the bowl, or below this share of the depth of field where the bowl is small.
MAX_MISFIT_OF_BOWL = 0.15
MAX_MISFIT_OF_DOF = 0.25
MISFIT_BLOCKS = 12  # blocks across the width for that check
# A bowl of the optics is the same in every direction, a cylinder is not. The two principal curvatures of the reference
# surface may differ by this share of the bowl (or by MAX_MISFIT_OF_DOF of the depth of field): in those sweeps by 4 %
# on the blade and beam that filled the field, and by 25 % on both maps of the cylindrical comparator.
MAX_ANISOTROPY = 0.2


class FieldCurvatureError(ValueError):
    """A height map that cannot serve as a field-curvature reference, or a file that does not hold one."""


def mode_key(shape: tuple[int, int], channel: str = "luma") -> str:
    """Camera mode a reference belongs to: "WxH" of the captured frame, with "/green" for heights measured on the
    green channel (colours focus at different depths; the same suffix as calibration.radiometric_key)."""
    return f"{shape[1]}x{shape[0]}" + ("" if channel == "luma" else f"/{channel}")


def _coordinates(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape
    x = (np.arange(w) + 0.5) * 2.0 / w - 1.0
    y = ((np.arange(h) + 0.5) * 2.0 / h - 1.0) * h / w
    return np.broadcast_to(x[None, :], shape), np.broadcast_to(y[:, None], shape)


@dataclass(frozen=True)
class FieldCurvature:
    objective: str
    mode: str  # mode_key of the frames it was measured on
    bowl_um: float  # height at half an image width from the image centre, above the centre; grows with r^2
    misfit_um: float = 0.0  # rms departure of the reference surface's block medians from the fitted surface
    date: str = ""
    z_status: str = ""  # of the height map it was fitted to: CALIBRATED, ESTIMATED or SIMULATED
    z_source: str = ""
    knob_um_per_div: float | None = None  # the knob scale those heights rest on, when they came from knob steps
    source: dict = field(default_factory=dict)  # which result: result_id, label

    @property
    def frame(self) -> tuple[int, int]:
        """(height, width) of the frames it was measured on."""
        w, h = self.mode.split("/")[0].split("x")
        return int(h), int(w)

    def surface(self, shape: tuple[int, int]) -> np.ndarray:
        """The height (µm) a flat, level surface would show, on a map of `shape` covering the whole frame; 0 at the
        image centre."""
        x, y = _coordinates(shape)
        return (self.bowl_um * (x * x + y * y)).astype(np.float32)

    @property
    def corner_um(self) -> float:
        """Height of the image corners above the centre."""
        h, w = self.frame
        return self.bowl_um * (1.0 + (h / w) ** 2)

    def refusal(self, objective: str, shape: tuple[int, int], channel: str, z_unit: str, oriented: bool) -> str:
        """Why this reference must not be subtracted from a map with these properties, or "" when it may be."""
        if objective != self.objective:
            return f"it was measured with {self.objective}, this map with {objective}"
        mode = mode_key(shape, channel)
        if mode != self.mode:
            return f"it was measured on {self.mode} frames, this map on {mode} frames"
        if not units.is_um(z_unit):
            return "this map is in focus frames, not in µm"
        if not oriented:
            return "the sweep direction of this map is unknown, so its heights may be inverted"
        return ""

    def rescaled(self, factor: float, knob_um_per_div: float | None = None) -> FieldCurvature:
        """The reference after the Z scale it rests on was corrected by `factor`."""
        return replace(self, bowl_um=self.bowl_um * factor, misfit_um=self.misfit_um * abs(factor), knob_um_per_div=knob_um_per_div)

    def to_json(self) -> dict:
        return {"format": FORMAT, "version": VERSION, **asdict(self)}

    @classmethod
    def from_json(cls, d: dict) -> FieldCurvature:
        """Raises FieldCurvatureError when `d` is not a usable reference."""
        try:
            if d["format"] != FORMAT or int(d["version"]) > VERSION:
                raise FieldCurvatureError(f"not a {FORMAT} version {VERSION} entry")
            bowl = float(d["bowl_um"])
            if not math.isfinite(bowl):
                raise FieldCurvatureError("damaged field-curvature value")
            knob = d.get("knob_um_per_div")
            ref = cls(str(d["objective"]), str(d["mode"]), bowl, float(d.get("misfit_um") or 0.0),
                      str(d.get("date", "")), str(d.get("z_status", "")), str(d.get("z_source", "")),
                      float(knob) if knob else None, dict(d.get("source") or {}))
            if min(ref.frame) <= 0:
                raise FieldCurvatureError("damaged frame size")
            return ref
        except FieldCurvatureError:
            raise
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise FieldCurvatureError(f"damaged field-curvature entry: {e}") from None

    def describe(self) -> str:
        return (f"{self.objective}, {self.mode}, "
                f"corners {self.corner_um:+.3g} µm from the centre, "
                f"measured {self.date or 'on an unknown date'} ({self.z_status or 'Z status unknown'})")


def _fit(height: np.ndarray, *terms) -> tuple[list[float], np.ndarray]:
    """Least-squares plane + terms(x, y), with outliers (beyond 3.5 robust sigma) left out. Returns the coefficients
    of the terms and the departure of every pixel from the fit."""
    x, y = _coordinates(height.shape)
    basis = [np.ones_like(x), x, y] + [t(x, y) for t in terms]
    step = max(1, int(math.sqrt(height.size / 60000)))
    sub = (slice(step // 2, None, step),) * 2
    A = np.stack([b[sub].ravel() for b in basis], axis=1)
    z = height[sub].ravel().astype(np.float64)
    ok = np.isfinite(z)
    use = ok.copy()
    q = np.zeros(A.shape[1])
    for _ in range(8):
        q = np.linalg.lstsq(A[use], z[use], rcond=None)[0]
        r = z - A @ q
        med = np.median(r[use])
        new = ok & (np.abs(r - med) <= 3.5 * 1.4826 * np.median(np.abs(r[use] - med)) + 1e-9)
        if np.array_equal(new, use):
            break
        use = new
    return [float(v) for v in q[3:]], height - sum(c * b for c, b in zip(q, basis, strict=True))


def _block_medians(a: np.ndarray, across: int) -> np.ndarray:
    down = max(2, round(across * a.shape[0] / a.shape[1]))
    out = []
    for rows in np.array_split(a, down, axis=0):
        for b in np.array_split(rows, across, axis=1):
            v = b[np.isfinite(b)]
            if v.size >= MIN_VALID_BLOCK * b.size:
                out.append(float(np.median(v)))
    return np.array(out)


def measure(result: dict, dof_um: float, date: str = "") -> FieldCurvature:
    """The reference from the reconstruction `result` of a flat, textured surface (a zstack.reconstruct result).

    Uses the heights from before the height tools, and with any field-curvature correction added back. Raises
    FieldCurvatureError, saying what to do, when the map cannot serve: heights not in µm or of unknown direction,
    corners without data, or a surface that is not flat and smooth."""
    if result.get("z_mode") == "imported":
        raise FieldCurvatureError("The height map is of an imported stack, whose camera and optics are not known. Sweep "
                                  "the flat surface here.")
    if not units.is_um(result.get("z_unit")):
        raise FieldCurvatureError("The height map is in focus frames. State its Z scale first (a stepped sweep, or "
                                  "Set Z…).")
    if result.get("z_orientation") not in ("known", "stated"):
        raise FieldCurvatureError("The sweep direction of the height map is unknown, so the bowl may be inverted. "
                                  "State the direction and sweep again.")
    if result.get("height_tools") and "height_reconstructed" not in result:
        raise FieldCurvatureError("The height map was levelled or masked and its original heights were not kept. "
                                  "Sweep the flat surface again.")
    h = np.asarray(result.get("height_reconstructed", result["height"]), np.float64)
    if isinstance(result.get("field_curvature_um"), np.ndarray):
        h = h + result["field_curvature_um"]
    valid = np.isfinite(h)
    cover = np.array([[b.mean() for b in np.array_split(rows, GRID, axis=1)]
                      for rows in np.array_split(valid, GRID, axis=0)]) >= MIN_VALID_BLOCK
    if not cover[[0, 0, -1, -1], [0, -1, 0, -1]].all() or cover.mean() < MIN_COVERED:
        raise FieldCurvatureError(f"The height map covers {cover.mean():.0%} of the field and "
                                  f"{int(cover[[0, 0, -1, -1], [0, -1, 0, -1]].sum())} of its 4 corners; the reference "
                                  "needs all four corners. Use a surface with texture everywhere, and start and end "
                                  "the sweep with the whole image out of focus.")
    (bowl,), residual = _fit(h, lambda x, y: x * x + y * y)
    (xx, xy, yy), _ = _fit(h, lambda x, y: x * x, lambda x, y: x * y, lambda x, y: y * y)
    anisotropy = math.hypot(xx - yy, xy)  # difference of the principal curvatures, in the unit of bowl_um
    if anisotropy > max(MAX_ANISOTROPY * abs(bowl), MAX_MISFIT_OF_DOF * dof_um):
        raise FieldCurvatureError("The surface is not flat: its curvature differs between directions by "
                                  f"{anisotropy:.3g} µm at half the image width, as on a cylinder, while a bowl of the "
                                  f"optics ({bowl:.3g} µm here) is the same in every direction. Use a flat surface.")
    knob = result.get("z_knob_um_per_div")
    mode = mode_key(result["edf"].shape[:2], result.get("focus_channel", "luma"))
    ref = FieldCurvature(str(result["objective"]), mode,
                         bowl, float(np.sqrt(np.mean(_block_medians(residual, MISFIT_BLOCKS) ** 2))), date,
                         str(result.get("z_status") or ""), str(result.get("z_source") or ""),
                         float(knob) if knob else None,
                         {k: result[k] for k in ("result_id", "label", "timestamp") if result.get(k)})
    limit = max(MAX_MISFIT_OF_BOWL * abs(ref.corner_um), MAX_MISFIT_OF_DOF * dof_um)
    if ref.misfit_um > limit:
        raise FieldCurvatureError("The surface is not flat and smooth enough: it departs from a smooth bowl by "
                                  f"{ref.misfit_um:.3g} µm rms (at most {limit:.3g} µm for this objective). Use a flat "
                                  "surface without steps or edges.")
    return ref
