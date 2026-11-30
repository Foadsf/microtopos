"""Import single-series, scalar TIFF focus stacks into the ordinary reconstruction pipeline."""

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
from xml.etree import ElementTree

import numpy as np
import tifffile

from . import units, zstack
from .calibration import bgr_to_luma


@dataclass(frozen=True)
class StackInfo:
    axes: str
    shape: tuple
    pixel_um: float | None
    step_um: float | None
    positions_um: tuple | None


def _length(attrs, name, default_unit="µm"):
    if name not in attrs:
        return None
    unit = attrs.get(name + "Unit", default_unit)
    factor = {"nm": .001, "µm": 1., "μm": 1., "um": 1., "mm": 1000., "m": 1e6}.get(unit)
    if factor is None:
        raise ValueError(f"Unsupported OME {name} unit: {unit}")
    value = float(attrs[name]) * factor
    if not np.isfinite(value) or (name.startswith("PhysicalSize") and value <= 0):
        raise ValueError(f"Invalid OME {name}: {value}")
    return value


def _inspect(tif):
    if len(tif.series) != 1:
        raise ValueError("Select a TIFF with a single image series.")
    series = tif.series[0]
    axes, shape = series.axes, series.shape
    if len(shape) != 3 or axes[-2:] != "YX" or axes[0] not in "ZQI":
        raise ValueError(f"Expected a grayscale ZYX stack or unlabelled YX pages; found {axes} {shape}.")
    if shape[0] < 7:
        raise ValueError("At least seven Z planes are required.")
    if series.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"Expected unsigned 8- or 16-bit intensity planes; found {series.dtype}.")
    xy = step = positions = None
    if tif.ome_metadata:
        pixels = ElementTree.fromstring(tif.ome_metadata).find("./{*}Image/{*}Pixels")
        if pixels is None:
            raise ValueError("OME image has no Pixels metadata.")
        x, y = (_length(pixels.attrib, "PhysicalSize" + axis) for axis in "XY")
        if x is not None and y is not None:
            if not np.isclose(x, y, rtol=1e-6, atol=0):
                raise ValueError("Reconstruction requires square pixels; OME X and Y spacing differ.")
            xy = x
        step = _length(pixels.attrib, "PhysicalSizeZ")
        specified = {}
        for plane in pixels.findall("{*}Plane"):
            if "PositionZ" in plane.attrib:
                index = int(plane.attrib["TheZ"])
                if index in specified:
                    raise ValueError("Duplicate OME plane position.")
                specified[index] = _length(plane.attrib, "PositionZ", default_unit="reference frame")
        if specified:
            if set(specified) != set(range(shape[0])):
                raise ValueError("OME Z positions must cover every plane.")
            positions = tuple(specified[i] for i in range(shape[0]))
            increments = np.diff(positions)
            if not (np.all(increments > 0) or np.all(increments < 0)):
                raise ValueError("OME Z positions must increase or decrease monotonically.")
    return StackInfo(axes, shape, xy, step, positions)


def inspect_stack(path):
    with tifffile.TiffFile(path) as tif:
        return _inspect(tif)


def reconstruct_stack(path, info, pixel_um, signed_step_um, objective, settings, *, progress=None, cancelled=None):
    """Use explicit page coordinates. An OME plane position table takes precedence over uniform spacing."""
    if not np.isfinite(pixel_um) or pixel_um <= 0:
        raise ValueError("Square pixel size must be positive (µm/px).")
    if info.positions_um is None:
        if signed_step_um is None or not np.isfinite(signed_step_um) or signed_step_um == 0:
            raise ValueError("Specify signed Z travel between pages in µm.")
        z = np.arange(info.shape[0]) * signed_step_um
        source = f"{signed_step_um:g} µm/page, confirmed on import"
    else:
        z = np.asarray(info.positions_um)
        source = "OME per-plane PositionZ"
    if cancelled and cancelled():
        raise zstack.Cancelled()
    with tifffile.TiffFile(path) as tif:
        if _inspect(tif) != info:
            raise ValueError("Stack metadata changed since selection. Reopen the file.")
        planes = tif.series[0].asarray()
    frames = [bgr_to_luma(plane) for plane in planes]
    del planes
    result = zstack.reconstruct(frames, z, objective, pixel_um, units.UM, settings=settings,
                                progress=progress, cancelled=cancelled)
    result.update(z_status="ESTIMATED", lateral_status="ESTIMATED", z_source=source,
                  capture_shape=list(info.shape[1:]), result_id=uuid4().hex[:12],
                  stack_file=str(Path(path)), stack_axes=info.axes, stack_pixel_um=pixel_um,
                  stack_step_um=signed_step_um if info.positions_um is None else None)
    return result
