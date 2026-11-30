"""CPU reference parity check matching microtopos/backend.py."""

from std.math import abs, isfinite, sqrt
from std.utils.numerics import nan
from .image import Image2D

comptime PARITY_REL_L2: Float64 = 1e-5


def parity(a: Image2D[DType.float32], b: Image2D[DType.float32]) raises -> Tuple[Float64, Float64]:
    """(relative L2 difference, max absolute difference) over mutually finite pixels."""
    if a.height != b.height or a.width != b.width:
        raise Error("parity: image shapes differ")
    var d2: Float64 = 0.0
    var a2: Float64 = 0.0
    var max_abs: Float64 = 0.0
    var count = 0
    for i in range(a.size()):
        var av = Float64(a.data[i])
        var bv = Float64(b.data[i])
        if isfinite(av) and isfinite(bv):
            var d = av - bv
            d2 += d * d
            a2 += av * av
            max_abs = max(max_abs, abs(d))
            count += 1
    if count == 0:
        var nan64 = nan[DType.float64]()
        return (nan64, nan64)
    return (sqrt(d2) / max(sqrt(a2), 1e-30), max_abs)
