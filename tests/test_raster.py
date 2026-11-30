"""Simulated raster acceptance, including stage coordinates, registered focus height and cancellation."""
import json

import cv2
import numpy as np
import pytest

from microtopos import objectives, raster, zstack
from microtopos.camera import SimulatorSource
from microtopos.stage import SimulatedStageDriver, StageError


def source_driver():
    obj = objectives.resolve("10x / 0.25", objset=objectives.default_set())
    source = SimulatorSource(4, obj, 128, 96)
    return source, SimulatedStageDriver(source)


def test_measured_raster_tiles_are_registered_in_stage_coordinates(tmp_path):
    src, driver = source_driver()
    lo, hi = src.relief_range_um()
    run = raster.acquire_raster(driver, tmp_path, 2, 2, 0.50, lo, hi, 35)
    manifest = json.loads((run / "raster.json").read_text())
    assert manifest["status"] == "complete"
    assert [t["folder"] for t in manifest["tiles"]] == ["r01-c01", "r01-c02", "r02-c02", "r02-c01"]
    dx, dy = 32 * src.sim.um_per_px, 24 * src.sim.um_per_px
    for t, (x, y) in zip(manifest["tiles"], [(-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy)], strict=True):
        np.testing.assert_allclose([t["x_um"], t["y_um"]], [x, y], atol=1e-7)
        report = json.loads((run / t["folder"] / "report.json").read_text())
        assert report["tile"] == t
        assert report["frames_used"] == 35
        assert report["z_unit"] == "um"
        height = cv2.imread(str(run / t["folder"] / "height.tif"), cv2.IMREAD_UNCHANGED)
        _, expected = src.sim.truth_patch(stage_x_um=x, stage_y_um=y)
        valid = np.isfinite(height)
        assert np.mean(valid) > 0.30
        assert np.nanmedian(np.abs(height - expected)) < src.sim.objective.dof_um


def test_raster_cancels_between_tiles_and_refuses_invalid_grid(tmp_path):
    src, driver = source_driver()
    lo, hi = src.relief_range_um()
    with pytest.raises(StageError, match="simulated"):
        raster.acquire_raster(object(), tmp_path, 1, 1, 0.5, lo, hi, 16)
    with pytest.raises(ValueError, match="extends beyond"):
        raster.acquire_raster(driver, tmp_path, 16, 1, 0.0, lo, hi, 16)
    assert driver.pose().x_um == driver.pose().y_um == 0
    with pytest.raises(zstack.Cancelled):
        raster.acquire_raster(driver, tmp_path, 1, 2, 0.5, lo, hi, 24,
                              cancelled=lambda: any(tmp_path.glob("raster-*/r01-c01/height.tif")))
    run, = tmp_path.iterdir()
    manifest = json.loads((run / "raster.json").read_text())
    assert manifest["status"] == "cancelled"
    assert [t["folder"] for t in manifest["tiles"]] == ["r01-c01"]
    assert not (run / "r01-c02").exists()
