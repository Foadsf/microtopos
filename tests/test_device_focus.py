import numpy as np
import pytest

from microtopos import backend, device_focus, focus


@pytest.mark.parametrize("target", list(device_focus.RUNTIMES))
def test_accelerator_selection_checks_device_output_and_labels_fallback(monkeypatch, target):
    frame = np.random.default_rng(12).normal(100, 20, (53, 61)).astype(np.float32)
    reference = focus.focus_map(frame, "SML", 9)
    monkeypatch.setattr(device_focus, "find_spec", lambda name: True)
    def emulate(name, pixels):
        assert name == target
        return device_focus._modified_laplacian(np.pad(pixels, 1, mode="edge"))
    monkeypatch.setattr(device_focus, "_run", emulate)
    device_focus.validated.cache_clear()
    try:
        score, used = backend.focus_map_backend(frame, "SML", 9, 1, target)
        assert used == target
        np.testing.assert_allclose(score, reference, atol=1e-4)
        monkeypatch.setattr(device_focus, "_run", lambda name, pixels: 1.05 * emulate(name, pixels))
        device_focus.validated.cache_clear()
        score, used = backend.focus_map_backend(frame, "SML", 9, 1, target)
        assert used == "cpu"
        np.testing.assert_array_equal(score, reference)
    finally:
        device_focus.validated.cache_clear()
