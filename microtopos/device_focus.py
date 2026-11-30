"""Optional device implementations of the modified Laplacian used by SML.

The one-pixel border and final box average use the CPU reference's boundary
conditions. Only report a device after it reproduces a known textured input.
"""

from functools import lru_cache
from importlib.util import find_spec

import cv2
import numpy as np

from .focus import _box, focus_map

RUNTIMES = {"cuda": "cupy", "sycl": "dpnp", "vulkan": "wgpu", "npu": "openvino"}


def installed_backends():
    return [name for name, module in RUNTIMES.items() if find_spec(module) is not None]


def _modified_laplacian(p):
    centre = 2 * p[1:-1, 1:-1]
    return (abs(centre - p[1:-1, :-2] - p[1:-1, 2:])
            + abs(centre - p[:-2, 1:-1] - p[2:, 1:-1]))


@lru_cache(maxsize=4)
def _compile_npu(shape, device="NPU"):
    import openvino as ov
    from openvino import opset13 as op

    pixels = op.parameter([1, 1, *shape], np.float32)
    kernels = np.zeros((2, 1, 3, 3), np.float32)
    kernels[0, 0, 1, :] = kernels[1, 0, :, 1] = [-1, 2, -1]
    lap = op.convolution(pixels, op.constant(kernels), [1, 1], [0, 0], [0, 0], [1, 1])
    energy = op.reduce_sum(op.absolute(lap), op.constant([1], np.int64), keep_dims=True)
    return ov.Core().compile_model(ov.Model([energy], [pixels]), device)


_SHADER = """
@group(0) @binding(0) var<storage, read> pixels: array<f32>;
@group(0) @binding(1) var<storage, read_write> energy: array<f32>;
@group(0) @binding(2) var<storage, read> shape: array<u32>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= shape[0] || id.y >= shape[1]) { return; }
    let stride = shape[0] + 2u;
    let i = (id.y + 1u) * stride + id.x + 1u;
    let c = 2.0 * pixels[i];
    energy[id.y * shape[0] + id.x] = abs(c - pixels[i-1u] - pixels[i+1u])
                                    + abs(c - pixels[i-stride] - pixels[i+stride]);
}
"""


def _run(backend, image):
    p = np.pad(np.asarray(image, dtype=np.float32), 1, mode="edge")
    if backend == "cuda":
        import cupy as cp
        return cp.asnumpy(_modified_laplacian(cp.asarray(p)))
    if backend == "sycl":
        import dpnp
        return dpnp.asnumpy(_modified_laplacian(dpnp.asarray(p, device="gpu")))
    if backend == "npu":
        model = _compile_npu(p.shape)
        # Each simultaneous reconstruction call owns its request and its output.
        response = model.create_infer_request().infer([p[None, None]])
        return response[model.output(0)][0, 0].copy()
    if backend == "vulkan":
        from wgpu.utils import get_default_device
        from wgpu.utils.compute import compute_with_buffers

        if str(get_default_device().adapter.info["backend_type"]).lower() != "vulkan":
            raise RuntimeError("The WebGPU runtime did not select Vulkan.")
        h, w = image.shape
        buffers = compute_with_buffers({0: p, 2: np.array([w, h], np.uint32)}, {1: (h, w, "f")}, _SHADER,
                                       n=((w + 7) // 8, (h + 7) // 8, 1))
        return np.asarray(buffers[1])
    raise ValueError(f"Unknown device backend {backend}")


@lru_cache(maxsize=len(RUNTIMES))
def validated(backend):
    if find_spec(RUNTIMES[backend]) is None:
        return False
    sample = np.random.default_rng(106).uniform(0, 255, (37, 53)).astype(np.float32)
    try:
        energy = _run(backend, sample)
        return bool(np.allclose(_box(energy, 5), focus_map(sample, "SML", 5), atol=2e-3, rtol=2e-4))
    except (ImportError, RuntimeError, OSError, cv2.error):
        return False


def device_sml(image, window, backend):
    if validated(backend):
        try:
            return _box(_run(backend, image), window), backend
        except (RuntimeError, OSError, cv2.error):
            pass  # a driver may refuse a larger image after passing the small parity check
    return focus_map(image, "SML", window), "cpu"
