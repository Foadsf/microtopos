"""Import a focus stack from a grayscale TIFF file: one page per focus position, reconstructed like a sweep whose z
positions are known.

What the file says (OME-TIFF pixel size, plane spacing or plane positions) is offered to the user and never taken as
calibrated. The direction is never taken from the file: its Z may be the position of the stage or that of the
objective, which move the focal plane through the specimen in opposite directions.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import tifffile

from . import units, zstack
from .objectives import Objective

MIN_PLANES = 7  # zstack.reconstruct needs as many
_UM = {"nm": 1e-3, "µm": 1.0, "μm": 1.0, "um": 1.0, "mm": 1e3, "m": 1e6}  # both Unicode code points of µ


@dataclass(frozen=True)
class StackInfo:
    """What a stack file says about itself; None where it says nothing."""
    axes: str
    shape: tuple[int, int, int]
    pixel_um: float | None
    step_um: float | None  # distance between neighbouring planes
    travel_um: tuple[float, ...] | None  # distance of each plane from the first (OME plane positions)


def _length_um(attrs, name: str) -> float | None:
    """An OME length in µm; None when it is absent or its unit is not a length (OME's "reference frame")."""
    unit = attrs.get(name + "Unit", "µm" if name.startswith("PhysicalSize") else "reference frame")
    if name not in attrs or unit not in _UM:
        return None
    return float(attrs[name]) * _UM[unit]


def _plane_travel(pixels, n: int) -> tuple[float, ...] | None:
    """|z - z of the first plane| from the OME plane positions; None unless every plane has one in a length unit."""
    z = {}
    for plane in pixels.findall("{*}Plane"):
        v = _length_um(plane.attrib, "PositionZ")
        if v is not None:
            z[int(plane.attrib["TheZ"])] = v
    if set(z) != set(range(n)):
        return None
    pos = np.array([z[k] for k in range(n)])
    step = np.diff(pos)
    if not (np.all(step > 0) or np.all(step < 0)):
        raise ValueError("the plane positions in the file do not run in one direction")
    return tuple(float(v) for v in np.abs(pos - pos[0]))


def _describe(tif: tifffile.TiffFile) -> StackInfo:
    if len(tif.series) != 1:
        raise ValueError(f"the file holds {len(tif.series)} images, not one focus stack")
    series = tif.series[0]
    axes, shape = series.axes, tuple(int(v) for v in series.shape)
    # Q and I: pages the file does not label
    if len(shape) != 3 or axes[1:] != "YX" or axes[0] not in "ZQI":
        raise ValueError(f"not a grayscale focus stack (planes, height, width): axes {axes}, size {shape}")
    if shape[0] < MIN_PLANES:
        raise ValueError(f"{shape[0]} planes; a focus stack needs at least {MIN_PLANES}")
    if series.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"the pixels are {series.dtype}; 8- or 16-bit unsigned grey values are needed")
    packing = series.keyframe.compression
    if packing not in tifffile.TIFF.DECOMPRESSORS:
        raise ValueError(f"the pages are compressed ({getattr(packing, 'name', packing)}), which cannot be read here; "
                         "save the stack uncompressed")
    pixel = step = travel = None
    if tif.ome_metadata:
        pixels = ElementTree.fromstring(tif.ome_metadata).find("./{*}Image/{*}Pixels")
        if pixels is not None:
            x, y, step = (_length_um(pixels.attrib, "PhysicalSize" + a) for a in "XYZ")
            if x is not None and y is not None:
                if abs(x - y) > 1e-3 * abs(x):
                    raise ValueError(f"the pixels are not square ({x:g} × {y:g} µm)")
                pixel = x
            travel = _plane_travel(pixels, shape[0])
    for v in (pixel, step):
        if v is not None and not (np.isfinite(v) and v > 0):
            raise ValueError(f"the file states an impossible size ({v:g} µm)")
    return StackInfo(axes, shape, pixel, step, travel)


def inspect_stack(path: Path | str) -> StackInfo:
    """Raises ValueError, saying why, for a file that is not one grayscale focus stack."""
    with tifffile.TiffFile(path) as tif:
        return _describe(tif)


class _GreyFrames:
    """The planes on the 0..255 scale reconstruct works on, each converted when it is asked for: the stack stays in
    memory once, in the file's own pixel type. All planes are divided by the same number, the largest value the
    pixels can hold (10-, 12- and 14-bit cameras store their values in 16 bits), so focus peaks do not move."""

    def __init__(self, planes: np.ndarray):
        top = int(planes.max())
        self.bits = next(b for b in (8, 10, 12, 14, 16) if top < 1 << b)
        self._planes, self._scale = planes, np.float32(255.0 / ((1 << self.bits) - 1))

    def __len__(self) -> int:
        return len(self._planes)

    def __getitem__(self, k: int) -> np.ndarray:
        return self._planes[k] * self._scale


def reconstruct_stack(path: Path | str, info: StackInfo, pixel_um: float, step_um: float | None, z_sign: int | None,
                      objective: Objective, settings: zstack.ZSettings, *, progress=None, cancelled=None) -> dict:
    """The height map of the stack in `path`, a zstack.reconstruct result. Heights are relative to the first plane.

    pixel_um: µm per (square) pixel. step_um: distance between neighbouring planes, not used when `info` has the plane
    positions. z_sign: +1 when later planes focus closer to the objective, -1 when farther, None when that is unknown."""
    if not (np.isfinite(pixel_um) and pixel_um > 0):
        raise ValueError("the pixel size must be positive")
    if info.travel_um is not None:
        z, source = np.array(info.travel_um), "plane positions in the file"
    else:
        if step_um is None or not (np.isfinite(step_um) and step_um > 0):
            raise ValueError("the distance between planes must be positive")
        z = np.arange(info.shape[0]) * float(step_um)
        source = f"{step_um:g} µm between planes, " + (
            "from the file" if info.step_um and math.isclose(step_um, info.step_um, rel_tol=1e-3) else "stated on import")
    with tifffile.TiffFile(path) as tif:
        if _describe(tif) != info:
            raise ValueError("the file changed after it was opened")
        frames = _GreyFrames(tif.series[0].asarray())
    r = zstack.reconstruct(frames, z * (z_sign or 1), objective, pixel_um, units.UM, settings=settings,
                           progress=progress, cancelled=cancelled)
    name = Path(path).name
    if z_sign is None:
        r["warnings"].insert(0, "Direction of the imported stack unknown: the relief may be inverted.")
    r.update(z_mode="imported", z_status="ESTIMATED", lateral_status="ESTIMATED", z_source=source, z_sign=z_sign,
             z_orientation="stated" if z_sign else "unknown", source_id=f"imported from {name}", stack_file=name,
             stack_bits=frames.bits, capture_shape=list(info.shape[1:]), result_id=uuid.uuid4().hex[:12])
    return r
