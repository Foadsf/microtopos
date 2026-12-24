"""Exports: Gwyddion Simple Field (.gsf), binary STL, 32-bit float TIFF, report bundle, session files."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import platform
import shutil
import struct
import tempfile
import zlib
from pathlib import Path

import cv2
import numpy as np
import tifffile

from .display import PictureLook, finish_picture, product_look


class ExportError(OSError):
    pass


@contextlib.contextmanager
def _atomic_file(path: Path | str):
    """A temporary file next to the target, renamed into place when the block succeeds (no half-written files)."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w+b") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _atomic_bytes(path: Path | str, data: bytes) -> Path:
    with _atomic_file(path) as f:
        f.write(data)
    return Path(path)


def _png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ExportError("PNG encoding failed")
    return buf.tobytes()


def display_png(bgr: np.ndarray, look: PictureLook) -> bytes:
    """A colour image finished for looking at (display.finish_picture), as a PNG whose Description says so."""
    png = _png_bytes(cv2.cvtColor(finish_picture(bgr, look), cv2.COLOR_RGB2BGR))
    chunk = b"tEXt" + b"Description\0" + f"Display-processed, not camera values: {look.describe()}".encode("latin-1")
    head = 8 + 25  # the PNG signature and the IHDR chunk; text goes after them
    return (png[:head] + struct.pack(">I", len(chunk) - 4) + chunk + struct.pack(">I", zlib.crc32(chunk))
            + png[head:])


def write_mask_png(path: Path | str, valid: np.ndarray) -> Path:
    """Validity mask (255 = measured, 0 = no reliable depth) beside a height export."""
    return _atomic_bytes(path, _png_bytes(valid.astype(np.uint8) * 255))


def write_sidecar(path: Path | str, info: dict) -> Path:
    """Provenance JSON beside an export (units, scale, how invalid pixels were written)."""
    return _atomic_bytes(path, json.dumps(_jsonable(info), indent=2, allow_nan=False).encode("utf-8"))

def _gsf_text(title: str) -> str:
    """One GSF header value: printable ASCII only. A newline in a title (the objective name is user-editable)
    would inject arbitrary header lines, and a non-ASCII character would crash the ASCII header encode; both
    become '?' instead."""
    return "".join(c if 32 <= ord(c) < 127 else "?" for c in str(title))


def write_gwyddion_gsf(
    filepath: Path | str,
    height_map: np.ndarray,
    pixel_um: float,
    z_calibrated_in_um: bool = True,
    title: str = "MicroTopos_Height",
) -> float:
    """
    Writes a Gwyddion Simple Field 1.0 (.gsf) file in SI meters.
    Replaces NaNs with the median valid height (documented in header comment).
    Returns the NaN fill value used (in output units).
    """
    h, w = height_map.shape
    z_scale = 1e-6 if z_calibrated_in_um else 1.0
    z_unit = "m" if z_calibrated_in_um else "frames"

    valid = np.isfinite(height_map)
    fill_val = float(np.median(height_map[valid])) * z_scale if np.any(valid) else 0.0
    data_si = np.where(valid, height_map * z_scale, fill_val).astype("<f4")

    xreal_m = float(w * pixel_um * 1e-6)
    yreal_m = float(h * pixel_um * 1e-6)

    header_lines = [
        "Gwyddion Simple Field 1.0",
        f"XRes = {w}",
        f"YRes = {h}",
        f"XReal = {xreal_m:.9e}",
        f"YReal = {yreal_m:.9e}",
        "XOffset = 0.0",
        "YOffset = 0.0",
        "XYUnits = m",
        f"ZUnits = {z_unit}",
        f"Title = {_gsf_text(title)}",
        f"NaNFillValue = {fill_val:.9e}",
        "",
    ]
    header_bytes = "\n".join(header_lines).encode("ascii", errors="replace")
    # GSF spec: pad with 1 to 4 NUL bytes so total header length is divisible by 4
    pad_len = 4 - (len(header_bytes) % 4)
    header_padded = header_bytes + (b"\x00" * pad_len)

    _atomic_bytes(filepath, header_padded + data_si.tobytes(order="C"))
    return fill_val


def read_gwyddion_gsf(filepath: Path | str) -> tuple[dict[str, str], np.ndarray]:
    """Reads back a Gwyddion .gsf file to verify header metadata and float32 payload."""
    raw = Path(filepath).read_bytes()
    nul_pos = raw.find(b"\x00")
    if nul_pos < 0:
        raise ValueError("Invalid GSF file: missing NUL padding.")
    data_offset = nul_pos + (4 - (nul_pos % 4))
    header_text = raw[:nul_pos].decode("ascii", errors="replace")

    meta: dict[str, str] = {}
    for line in header_text.splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()

    xres = int(meta["XRes"])
    yres = int(meta["YRes"])
    arr = np.frombuffer(raw, dtype="<f4", count=xres * yres, offset=data_offset).reshape((yres, xres))
    return meta, arr.copy()


def write_binary_stl(
    filepath: Path | str,
    height_map: np.ndarray,
    pixel_um: float,
    max_grid_dim: int = 160,
) -> tuple[int, tuple[float, float]]:
    """
    Writes an IEEE 754 binary STL with true cross-product facet normals
    while preserving the exact aspect ratio of `height_map` and rescaling `dx, dy` accordingly!
    Returns (num_triangles, (span_x_um, span_y_um)).
    """
    h, w = height_map.shape
    valid = np.isfinite(height_map)
    fill = float(np.median(height_map[valid])) if np.any(valid) else 0.0
    z_clean = np.where(valid, height_map, fill).astype(np.float32)

    scale = min(1.0, float(max_grid_dim) / float(max(h, w)))
    gh = max(4, round(h * scale))
    gw = max(4, round(w * scale))
    z_mesh = cv2.resize(z_clean, (gw, gh), interpolation=cv2.INTER_AREA) if (gh, gw) != (h, w) else z_clean

    # Rescale dx and dy so total physical span (w - 1)*pixel_um is preserved!
    dx = float((w - 1) * pixel_um) / float(gw - 1)
    dy = float((h - 1) * pixel_um) / float(gh - 1)

    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    X = xx * dx
    Y = yy * dy
    Z = z_mesh

    # Build two triangles per grid quad vectorized
    v00 = np.stack([X[:-1, :-1], Y[:-1, :-1], Z[:-1, :-1]], axis=-1)
    v10 = np.stack([X[:-1, 1:], Y[:-1, 1:], Z[:-1, 1:]], axis=-1)
    v11 = np.stack([X[1:, 1:], Y[1:, 1:], Z[1:, 1:]], axis=-1)
    v01 = np.stack([X[1:, :-1], Y[1:, :-1], Z[1:, :-1]], axis=-1)

    # Triangle 1: (v00, v10, v11), Triangle 2: (v00, v11, v01)
    t1 = np.stack([v00, v10, v11], axis=-2).reshape(-1, 3, 3)
    t2 = np.stack([v00, v11, v01], axis=-2).reshape(-1, 3, 3)
    tris = np.concatenate([t1, t2], axis=0)

    # True facet unit normals via cross product (v1 - v0) x (v2 - v0)
    e1 = tris[:, 1, :] - tris[:, 0, :]
    e2 = tris[:, 2, :] - tris[:, 0, :]
    normals = np.cross(e1, e2)
    n_len = np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-12
    normals = (normals / n_len).astype("<f4")

    n_tri = len(tris)
    stl_dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ])
    records = np.empty(n_tri, dtype=stl_dtype)
    records["normal"] = normals
    records["v0"] = tris[:, 0, :].astype("<f4")
    records["v1"] = tris[:, 1, :].astype("<f4")
    records["v2"] = tris[:, 2, :].astype("<f4")
    records["attr"] = 0

    header = b"MicroTopos binary STL visualisation surface (units: um; invalid pixels filled)".ljust(80, b"\x00")
    _atomic_bytes(filepath, header + struct.pack("<I", n_tri) + records.tobytes())

    return n_tri, (float((w - 1) * pixel_um), float((h - 1) * pixel_um))


def read_binary_stl_bounds(filepath: Path | str) -> tuple[int, tuple[float, float], np.ndarray]:
    """Reads back a binary STL file and returns (num_triangles, (span_x, span_y), normals)."""
    raw = Path(filepath).read_bytes()
    n_tri = struct.unpack("<I", raw[80:84])[0]
    stl_dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ])
    recs = np.frombuffer(raw, dtype=stl_dtype, count=n_tri, offset=84)
    xs = np.concatenate([recs["v0"][:, 0], recs["v1"][:, 0], recs["v2"][:, 0]])
    ys = np.concatenate([recs["v0"][:, 1], recs["v1"][:, 1], recs["v2"][:, 1]])
    span_x = float(np.max(xs) - np.min(xs))
    span_y = float(np.max(ys) - np.min(ys))
    return n_tri, (span_x, span_y), recs["normal"].copy()


def write_float32_tiff(filepath: Path | str, height_map: np.ndarray, pixel_um: float):
    """Writes standard single-channel 32-bit float TIFF (not .ome.tiff) with cm resolution tags."""
    px_per_cm = 1e4 / max(pixel_um, 1e-4)
    buf = io.BytesIO()
    tifffile.imwrite(buf, height_map.astype(np.float32), resolution=(px_per_cm, px_per_cm),
                     resolutionunit="CENTIMETER")  # NaN (no reliable depth) is kept as NaN
    _atomic_bytes(filepath, buf.getvalue())


def export_profile(path: Path | str, distance_um: np.ndarray, x_um: np.ndarray, y_um: np.ndarray, value: np.ndarray,
                   column: str, provenance: dict) -> list[Path]:
    """A profile as CSV (one row per point; an empty cell where there is no value) and its provenance JSON."""
    path = Path(path)
    buf = io.StringIO()
    wr = csv.writer(buf, lineterminator="\n")
    wr.writerow(["distance_um", "x_um", "y_um", column])
    for *where, v in zip(distance_um, x_um, y_um, value, strict=True):
        wr.writerow([*(f"{w:.6g}" for w in where), f"{v:.7g}" if np.isfinite(v) else ""])
    info = {"file": path.name, "format": "csv", "points": len(value), "start_um": [x_um[0], y_um[0]],
            "end_um": [x_um[-1], y_um[-1]], **provenance}
    return [_atomic_bytes(path, buf.getvalue().encode("utf-8")), write_sidecar(path.with_suffix(".json"), info)]


def export_still(path: Path | str, image: np.ndarray, um_per_px: float, provenance: dict,
                 colour: np.ndarray | None = None, colour_float: bool = False,
                 look: PictureLook | None = None) -> list[Path]:
    """A still-image product (stack, super-resolution, HDR): the luma as a 32-bit float TIFF in the product's own
    units (camera DN, or relative radiance for HDR; never heights), the colour version as a 16-bit RGB TIFF
    (DN x 257) beside it when there is one (colour_float: 32-bit float RGB in the product's units, for radiance),
    and the provenance JSON. look: also write the colour version finished for looking at, as `<name>.display.png`,
    marked display-processed in the file and in the JSON. Returns the paths written."""
    path = Path(path)
    paths = [path]
    write_float32_tiff(path, image, um_per_px)
    if colour is not None:
        rgb = (np.asarray(colour, np.float32)[..., ::-1] if colour_float else
               np.clip(np.asarray(colour, np.float64)[..., ::-1] * 257.0 + 0.5, 0, 65535).astype(np.uint16))
        buf = io.BytesIO()
        px_per_cm = 1e4 / max(um_per_px, 1e-4)
        tifffile.imwrite(buf, rgb, photometric="rgb", resolution=(px_per_cm, px_per_cm), resolutionunit="CENTIMETER")
        paths.append(_atomic_bytes(path.with_suffix(".rgb.tif"), buf.getvalue()))
        if look is not None:
            paths.append(_atomic_bytes(path.with_suffix(".display.png"), display_png(np.clip(colour, 0, 255), look)))
            provenance = {**provenance, "display_picture": look.as_dict()}
    paths.append(write_sidecar(path.with_suffix(".json"), {**provenance, "um_per_px": um_per_px,
                                                           "values": provenance.get("values", "camera DN"),
                                                           "files": [p.name for p in paths]}))
    return paths


def _jsonable(v):
    """Strict-JSON value: numpy scalars become Python numbers, non-finite numbers become null, arrays are dropped."""
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, np.ndarray):
        return None
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items() if not isinstance(x, np.ndarray)}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def write_report_bundle(folder: Path | str, result: dict, versions: dict) -> list[Path]:
    """report.json (all scalar results + provenance), summary.csv, edf.png, confidence.png, valid_mask.png, and
    edf_rgb.png when the sweep was captured in colour, with edf_rgb_display.png, the same image finished for looking
    at (marked display-processed in the file, its numbers under edf_rgb_display in report.json).

    Every file is produced in a staging folder and checked first; only a complete bundle is moved into place,
    so a failed encoder or a full disk never leaves a partial bundle that looks complete.
    """
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    meta = {k: _jsonable(v) for k, v in result.items() if not isinstance(v, np.ndarray)}
    meta["software"] = {"python": platform.python_version(), **versions}
    rgb = result.get("edf_rgb")  # colour all-in-focus, RGB uint8 (zstack.reconstruct with colour frames)
    bgr = (cv2.cvtColor(np.ascontiguousarray(rgb, np.uint8), cv2.COLOR_RGB2BGR)
           if isinstance(rgb, np.ndarray) and rgb.ndim == 3 and rgb.shape[2] == 3 else None)
    if bgr is not None:
        look = product_look(result, bgr)
        meta["edf_rgb_display"] = look.as_dict()
    stage = Path(tempfile.mkdtemp(prefix=".microtopos-report-", dir=out))
    try:
        files = {"report.json": json.dumps(meta, indent=2, allow_nan=False).encode("utf-8")}
        csv_buf = io.StringIO()
        wr = csv.writer(csv_buf, lineterminator="\n")
        wr.writerow(["parameter", "value"])
        for k, v in meta.items():
            if not isinstance(v, (dict, list)):
                wr.writerow([k, "" if v is None else v])
        files["summary.csv"] = csv_buf.getvalue().encode("utf-8")
        files["edf.png"] = _png_bytes(np.clip(result["edf"], 0, 255).astype(np.uint8))
        if bgr is not None:
            files["edf_rgb.png"] = _png_bytes(bgr)
            files["edf_rgb_display.png"] = display_png(bgr, look)
        if isinstance(result.get("confidence"), np.ndarray):
            files["confidence.png"] = _png_bytes(np.clip(result["confidence"] * 255, 0, 255).astype(np.uint8))
        if isinstance(result.get("height"), np.ndarray):
            files["valid_mask.png"] = _png_bytes(np.isfinite(result["height"]).astype(np.uint8) * 255)
        for name, data in files.items():
            (stage / name).write_bytes(data)
            if (stage / name).stat().st_size != len(data):
                raise ExportError(f"short write for {name}")
        json.loads((stage / "report.json").read_text(encoding="utf-8"))  # parses strictly
        done = []
        try:
            for name in files:
                existed = (out / name).exists()
                os.replace(stage / name, out / name)
                done.append((out / name, existed))
        except BaseException:
            # a failed move must not leave a partial bundle: remove every file this call moved in, and re-raise
            for path, existed in done:
                if not existed:
                    path.unlink(missing_ok=True)
            raise
        return [p for p, _ in done]
    finally:
        shutil.rmtree(stage, ignore_errors=True)


SESSION_SCHEMA = 2
# height_reconstructed: the height before the user's height tools (levelling, exclusions listed in height_tools), so
# "Reset height tools" works on an opened session. Optional within schema 2: files written before it was stored open
# with their edited height and no reset (the window says why); older programs ignore the extra array.
SESSION_ARRAYS = ("edf", "edf_rgb", "edf_proc", "height", "height_raw", "height_reconstructed", "sl_surface",
                  "field_curvature_um", "confidence", "support", "mosaic_image", "height_mosaic")
# The other height maps of the history: optional within schema 2 too. meta["history"] lists every map in the order of the
# history, null for the selected one (stored as before, so an older program opens that map and ignores the rest).
MAP_ARRAYS = tuple(k for k in SESSION_ARRAYS if k not in ("mosaic_image", "height_mosaic"))
MAP_ARRAY_PREFIX = "map{}_"
MOSAIC_ARRAY_PREFIX = "mosaic_"
MOSAIC_META_KEY = "mosaic_meta"
MOSAIC_ARRAYS_KEY = "mosaic_arrays"
_LIMIT_PX = 400_000_000  # refuse absurd arrays from a damaged or foreign file before touching the UI


def _fields(result: dict) -> dict:
    return {k: _jsonable(v) for k, v in result.items() if not isinstance(v, np.ndarray)}


def save_session(path: Path | str, result: dict | None, settings: dict, extra: dict | None = None,
                 history: list[dict] | None = None) -> None:
    """Schema-2 session: the result's original arrays (incl. the processing EDF and filtered surface), all scalars
    and warnings, settings, and optionally a mosaic (keyframes, edges, patches, insets). `result` may be None for
    a mosaic-only session; a Mosaic instance is passed via result["mosaic"] (or extra["mosaic"]). A mosaic that
    another thread is still tracking is passed as the (meta, arrays) snapshot taken under its lock
    (LiveEngine.mosaic_state()): a Mosaic instance is serialized here, on the calling thread. history: the height maps
    of the window, `result` among them; the others are stored uncompressed, so that saving takes hardly longer (a map
    of 27 MB: 0.04 s instead of 2.6 s, and 21 MB compressed)."""
    import zipfile

    from .mosaic import Mosaic

    others = {i: h for i, h in enumerate(history or []) if h is not result}
    if history and len(others) != len(history) - 1:
        raise ExportError("the selected height map must be in the history once")
    result = dict(result or {})
    result.update(extra or {})
    mosaic = result.pop("mosaic", None)
    if mosaic is not None and not isinstance(mosaic, (Mosaic, tuple)):
        raise ExportError("result['mosaic'] must be a Mosaic instance or its (meta, arrays) state")
    arrays = {k: result[k] for k in SESSION_ARRAYS if isinstance(result.get(k), np.ndarray)}
    blob = {"schema": SESSION_SCHEMA, "result": _fields(result), "settings": _jsonable(settings),
            "has_result": "height" in arrays}
    if mosaic is not None:
        mmeta, marrays = mosaic if isinstance(mosaic, tuple) else mosaic.to_state_arrays()
        blob[MOSAIC_META_KEY] = mmeta
        blob[MOSAIC_ARRAYS_KEY] = sorted(marrays)
        arrays.update({MOSAIC_ARRAY_PREFIX + k: v for k, v in marrays.items()})
    if others:
        blob["history"] = [_fields(others[i]) if i in others else None for i in range(len(history))]
    with _atomic_file(path) as f:
        np.savez_compressed(f, __meta__=np.array(json.dumps(blob, allow_nan=False)), **arrays)
        if others:
            with zipfile.ZipFile(f, "a", zipfile.ZIP_STORED) as z:
                for i, h in others.items():
                    for k in MAP_ARRAYS:
                        if isinstance(h.get(k), np.ndarray):
                            with z.open(MAP_ARRAY_PREFIX.format(i) + k + ".npy", "w", force_zip64=True) as member:
                                np.lib.format.write_array(member, h[k], allow_pickle=False)


def load_session(path: Path | str) -> tuple[dict, dict]:
    """Load and validate a session. Raises ValueError for a file that is inconsistent; returns (result, settings).

    result["session_schema"] says which schema the file had; schema-1 files lack the processing EDF and the
    filtered surface, and result["migrated"] lists what the caller has to recompute. When the file contains a
    saved mosaic, result["mosaic"] holds the reconstructed Mosaic (tracking can continue from it). When it contains
    more than one height map, result["history"] lists them in order, validated like the result, with None in the place
    of the result itself.
    """
    from .mosaic import Mosaic

    with np.load(path, allow_pickle=False) as z:
        if "__meta__" not in z.files:
            raise ValueError("not a MicroTopos session")
        meta = json.loads(str(z["__meta__"]))

        def with_arrays(fields: dict, names: tuple, prefix: str = "") -> dict:
            out = dict(fields)
            for k in names:
                if prefix + k in z.files:
                    a = z[prefix + k]
                    if a.size > _LIMIT_PX:
                        raise ValueError(f"array {prefix + k} is too large ({a.shape})")
                    out[k] = a
            return out

        result = with_arrays(meta.get("result", {}), SESSION_ARRAYS)
        history = [None if h is None else with_arrays(h, MAP_ARRAYS, MAP_ARRAY_PREFIX.format(i))
                   for i, h in enumerate(meta.get("history", []))]
        marrays = {}
        if MOSAIC_META_KEY in meta:
            for name in meta.get(MOSAIC_ARRAYS_KEY, []):
                key = MOSAIC_ARRAY_PREFIX + name
                if key in z.files:
                    a = z[key]
                    if a.size > _LIMIT_PX:
                        raise ValueError(f"array {key} is too large ({a.shape})")
                    marrays[name] = a
    schema = int(meta.get("schema", 1))
    if schema > SESSION_SCHEMA:
        raise ValueError(f"session schema {schema} is newer than this program supports ({SESSION_SCHEMA})")
    _validate_map(result, schema)
    if history:
        if sum(h is None for h in history) != 1 or any("height" not in (h or result) for h in history):
            raise ValueError("the list of height maps is damaged")
        for h in filter(None, history):
            _validate_map(h, schema)
        result["history"] = history
    if MOSAIC_META_KEY in meta:
        mosaic = Mosaic()
        mosaic.load_state_arrays(meta[MOSAIC_META_KEY], marrays)
        result["mosaic"] = mosaic
    return result, meta.get("settings", {})


def _validate_map(result: dict, schema: int) -> None:
    """Check one height map of a session file (or a result without one) and note what its schema did not store."""
    from . import units

    result["session_schema"] = schema
    result["migrated"] = [k for k in ("edf_proc", "sl_surface") if "height" in result and k not in result]
    if "height" in result:
        h = result["height"]
        if h.ndim != 2:
            raise ValueError("height map is not 2-D")
        for k in ("height_raw", "height_reconstructed", "field_curvature_um", "confidence", "edf_proc", "sl_surface", "support"):
            if k in result and result[k].shape != h.shape:
                raise ValueError(f"{k} has shape {result[k].shape}, height has {h.shape}")
        rgb = result.get("edf_rgb")
        if rgb is not None and (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != h.shape):
            raise ValueError(f"edf_rgb has shape {rgb.shape}, height has {h.shape}")
        um = result.get("um_per_px")
        if not isinstance(um, (int, float)) or not np.isfinite(um) or um <= 0:
            raise ValueError("missing or invalid pixel size")
        if "z_unit" not in result:
            raise ValueError("missing height unit")
        result["z_unit"] = units.canon(result["z_unit"])


def export_height(path: Path | str, fmt: str, height: np.ndarray, um_per_px: float, z_unit: str,
                  provenance: dict | None = None, title: str = "MicroTopos height",
                  overwrite: bool = True) -> list[Path]:
    """Height export plus its validity mask (<name>.mask.png) and provenance (<name>.json).

    gsf: SI metres (z in frames if uncalibrated); invalid pixels are filled with the median for Gwyddion, so the
         mask is the record of which pixels were measured.
    tif: 32-bit float, invalid pixels are NaN.
    stl: visualisation mesh, invalid pixels filled with the median, z in µm (frames x pixel size if uncalibrated);
         not a measurement archive.
    overwrite: when False (used by the control socket), refuse before writing anything if the target or either
         derived file (.mask.png, .json) already exists. Interactive Save-As (which asks the user to confirm
         replacement) and batch re-runs leave overwrite=True.
    """
    from . import units

    p = Path(path)
    if not overwrite:
        for target in (p, p.with_suffix(".mask.png"), p.with_suffix(".json")):
            if target.exists():
                raise ExportError(f"{target} exists; pick a new name")
    is_um = units.is_um(z_unit)
    info = {"file": p.name, "format": fmt, "pixel_um": um_per_px, "z_unit": units.label(z_unit),
            "shape": list(height.shape), "valid_fraction": float(np.mean(np.isfinite(height))),
            "mask": p.with_suffix(".mask.png").name, **(provenance or {})}
    if fmt == "gsf":
        fill = write_gwyddion_gsf(p, height, um_per_px, is_um, title)
        info["invalid_pixels"] = f"filled with the median ({fill:.6g} {'m' if is_um else 'frames'}); see mask"
    elif fmt == "tif":
        write_float32_tiff(p, height, um_per_px)
        info["invalid_pixels"] = "NaN"
    elif fmt == "stl":
        z = height if is_um else height * um_per_px
        n, _ = write_binary_stl(p, z, um_per_px, max_grid_dim=400)
        info.update(triangles=n, invalid_pixels="filled with the median (display surface)",
                    note="visualisation mesh, not a measurement archive"
                    + ("" if is_um else "; z = focus frames x pixel size, not µm"))
    else:
        raise ValueError(f"unknown export format {fmt!r}")
    return [p, write_mask_png(p.with_suffix(".mask.png"), np.isfinite(height)), write_sidecar(p.with_suffix(".json"),
                                                                                              info)]
