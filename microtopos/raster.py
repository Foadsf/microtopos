"""Finite XY rasters of measured-Z stacks on the connected specimen simulator."""
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from . import __version__, export, units, zstack
from .calibration import bgr_to_luma
from .stage import SimulatedStageDriver, StageError


def acquire_raster(driver, folder, rows, columns, overlap, z_start, z_end, steps, progress=None, cancelled=None):
    """Scan a serpentine grid centred on the current simulator pose. Publish each tile only after export."""
    if not isinstance(driver, SimulatedStageDriver) or driver.sim_source is None:
        raise StageError("Raster acquisition requires a connected simulated specimen stage.")
    if not (1 <= rows <= 16 and 1 <= columns <= 16 and 0 <= overlap < 1 and 7 <= steps <= 240):
        raise ValueError("Use 1 to 16 rows/columns, overlap in [0,1) and 7 to 240 Z samples.")
    if not all(map(math.isfinite, (z_start, z_end))) or z_start == z_end:
        raise ValueError("The Z range must have two different finite endpoints.")
    source = driver.sim_source
    start = driver.pose()
    if not start.connected or start.moving:
        raise StageError("Connect the simulated stage and wait for pending motion to finish.")
    with source.lock:
        sim = source.sim
        field_x, field_y = sim.out_w * sim.um_per_px, sim.out_h * sim.um_per_px
        limit_x = (sim.world_w * sim.world_um_per_px - field_x) / 2
        limit_y = (sim.world_h * sim.world_um_per_px - field_y) / 2
    dx, dy = field_x * (1 - overlap), field_y * (1 - overlap)
    if abs(start.x_um) + (columns - 1) * dx / 2 > limit_x or abs(start.y_um) + (rows - 1) * dy / 2 > limit_y:
        raise ValueError("Grid extends beyond the simulated specimen. Reduce the grid or increase the overlap.")
    avail = zstack.available_memory_bytes()
    if avail is not None and steps * sim.out_w * sim.out_h * 4 > 0.5 * avail:
        raise MemoryError("Insufficient memory to capture one raster tile.")
    zs = np.linspace(z_start, z_end, steps)
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="raster-", dir=out))
    manifest = {"status": "running", "source": "specimen simulator", "seed": sim.seed, "rows": rows,
                "columns": columns, "overlap": overlap, "z_positions_um": zs.tolist(), "tiles": []}

    def save():
        tmp = run / ".raster.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.replace(run / "raster.json")

    def check():
        if cancelled and cancelled():
            raise zstack.Cancelled()

    save()
    try:
        for row in range(rows):
            for col in (range(columns) if row % 2 == 0 else reversed(range(columns))):
                check()
                x = start.x_um + (col - (columns - 1) / 2) * dx
                y = start.y_um + (row - (rows - 1) / 2) * dy
                name = f"r{row + 1:02d}-c{col + 1:02d}"
                frames, measured = [], []
                for z in zs:
                    check()
                    driver.move_to(x, y, float(z))
                    with source.lock:
                        if source.sim is not sim or source.busy():
                            raise StageError("The simulator changed during the raster.")
                        image, truth = sim.render()
                    if (truth.stage_x_um, truth.stage_y_um, truth.focus_z_um) != (x, y, z):
                        raise StageError("Simulator pose changed before the frame was captured.")
                    frames.append(bgr_to_luma(image))
                    measured.append(truth.focus_z_um)
                total = rows * columns
                idx = len(manifest["tiles"])

                def tile_progress(fraction, message, idx=idx, total=total, name=name):
                    if progress:
                        progress((idx + fraction) / total, f"{name}: {message}")

                result = zstack.reconstruct(frames, np.array(measured), sim.objective, sim.um_per_px, units.UM,
                                            settings=zstack.ZSettings(workers=1), progress=tile_progress,
                                            cancelled=cancelled)
                check()
                tile = {"folder": name, "row": row + 1, "column": col + 1, "x_um": x, "y_um": y,
                        "z_first_um": measured[0], "z_last_um": measured[-1], "frames": len(measured)}
                result.update(tile=tile, source="specimen simulator", lateral_status="SIMULATED", z_status="SIMULATED")
                with tempfile.TemporaryDirectory(dir=run) as staging:
                    bundle = Path(staging) / name
                    export.write_report_bundle(bundle, result, {"microtopos": __version__})
                    export.export_height(bundle / "height.tif", "tif", result["height"],
                                         result["um_per_px"], result["z_unit"], provenance=tile,
                                         title="Simulated stage focus height")
                    bundle.rename(run / name)
                manifest["tiles"].append(tile)
                save()
                del result, frames
        manifest["status"] = "complete"
    except zstack.Cancelled:
        manifest["status"] = "cancelled"
        raise
    finally:
        if manifest["status"] == "running":
            manifest["status"] = "failed"
        save()
    return run
