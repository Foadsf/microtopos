import numpy as np
import pytest

from microtopos.mosaic import Mosaic


def test_pyramid_preserves_an_isolated_impulse_and_its_fractional_world_position():
    image = np.zeros((81, 81), np.float32)
    image[40, 40] = 100
    m = Mosaic(tile=32)
    m.set_blending("pyramid")
    m._splat(image, -3.25, 1.5)
    canvas, (x0, y0) = m.image()
    y, x = np.indices(canvas.shape)
    mass = np.nan_to_num(canvas)
    assert mass.sum() == pytest.approx(100, abs=0.5)
    assert (mass * (x + x0)).sum() / mass.sum() == pytest.approx(36.75, abs=0.04)
    assert (mass * (y + y0)).sum() / mass.sum() == pytest.approx(41.5, abs=0.04)
    m._splat(image, -3.25, 1.5, weight=-1)
    assert not np.isfinite(m.image()[0]).any()


def test_pyramid_reproduces_all_spatial_frequencies_in_an_integer_tile():
    rng = np.random.default_rng(23)
    image = rng.uniform(20, 160, (87, 91)).astype(np.float32)
    m = Mosaic(tile=32)
    m.set_blending("pyramid")
    m._splat(image, 0, 0)
    canvas, (ox, oy) = m.image()
    patch = canvas[20-oy:60-oy, 20-ox:60-ox]
    np.testing.assert_allclose(patch, image[20:60, 20:60], atol=1e-4)
