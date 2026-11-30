"""Rolling-shutter readout fraction estimation and frame/point deskewing."""

from std.collections import List
from std.math import hypot, sqrt
from .distortion import Point2D
from .image import Image2D, sample_bilinear_replicate

comptime MIN_PAIR_DV_PX: Float64 = 1.0
comptime RHO_SE_MAX: Float64 = 0.05


@fieldwise_init
struct Affine2x3(Copyable, ImplicitlyCopyable, Movable, Writable):
    var a00: Float64
    var a01: Float64
    var tx: Float64
    var a10: Float64
    var a11: Float64
    var ty: Float64


@fieldwise_init
struct PairSkew(Copyable, ImplicitlyCopyable, Movable):
    var a00: Float64
    var a01: Float64
    var a10: Float64
    var a11: Float64
    var vx_a: Float64
    var vy_a: Float64
    var vx_b: Float64
    var vy_b: Float64
    var height: Int


@fieldwise_init
struct ReadoutEstimate(Copyable, Movable, Writable):
    var observable: Bool
    var rho: Optional[Float64]
    var rho_se: Optional[Float64]
    var residual_rms: Optional[Float64]
    var n_pairs: Int
    var n_low_dv: Int
    var reason: String


def skew_matrix(vx: Float64, vy: Float64, rho: Float64, height: Int) raises -> Affine2x3:
    """2x3 affine map from global-shutter pixel coords to rolling-shutter coords about middle row."""
    if height <= 0:
        raise Error("height must be positive")
    var k = rho / Float64(height)
    var den = 1.0 - vy * k
    if den <= 0.0:
        raise Error("vertical speed reaches or exceeds rolling-shutter readout speed")
    var c = Float64(height - 1) * 0.5
    var a01 = vx * k / den
    var a11 = 1.0 / den
    return Affine2x3(1.0, a01, -a01 * c, 0.0, a11, c - a11 * c)


def deskew(frame: Image2D[DType.float32], vx: Float64, vy: Float64, rho: Float64) raises -> Image2D[DType.float32]:
    """Resample rolling-shutter frame onto middle-row global-shutter grid (BORDER_REPLICATE)."""
    var h = frame.height
    var w = frame.width
    var M = skew_matrix(vx, vy, rho, h)
    var out = Image2D[DType.float32](h, w)
    if h == 0 or w == 0:
        return out^
    var o_ptr = out.data.unsafe_ptr()

    for y in range(h):
        var fy = Float64(y)
        var sy = M.a11 * fy + M.ty
        var x_bias = M.a01 * fy + M.tx
        var off = y * w
        for x in range(w):
            o_ptr[unsafe_offset=off + x] = sample_bilinear_replicate(frame, Float64(x) + x_bias, sy)

    return out^


def deskew_points(pts: List[Point2D], vx: Float64, vy: Float64, rho: Float64, height: Int) raises -> List[Point2D]:
    """Closed-form inverse of skew_matrix mapping rolling-shutter points to global-shutter coordinates."""
    var M = skew_matrix(vx, vy, rho, height)
    var c = Float64(height - 1) * 0.5
    var inv_a11 = 1.0 / M.a11
    var inv_a01 = -M.a01 * inv_a11
    var out = List[Point2D](capacity=len(pts))
    for i in range(len(pts)):
        var dy = pts[i].y - c
        var gx = pts[i].x + inv_a01 * dy
        var gy = c + inv_a11 * dy
        out.append(Point2D(gx, gy))
    return out^


def estimate_readout_from_skews(pairs: List[PairSkew]) -> ReadoutEstimate:
    """Exact OLS readout fraction rho through the origin from registered pair affines."""
    var g_vals = List[Float64]()
    var y_vals = List[Float64]()
    var n_low = 0
    for i in range(len(pairs)):
        var p = pairs[i]
        if hypot(p.vx_b - p.vx_a, p.vy_b - p.vy_a) < MIN_PAIR_DV_PX:
            n_low += 1
            continue
        var H = Float64(p.height)
        g_vals.append((p.a11 * p.vx_b - p.vx_a) / H)
        g_vals.append((p.a11 * p.vy_b - p.vy_a) / H)
        g_vals.append(0.0)
        g_vals.append(0.0)
        y_vals.append(p.a01)
        y_vals.append(p.a11 - 1.0)
        y_vals.append(p.a00 - 1.0)
        y_vals.append(p.a10)

    var n_used = len(g_vals) // 4
    if n_used == 0:
        return ReadoutEstimate(
            False, None, None, None, 0, n_low,
            String("no pair with velocity difference >= MIN_PAIR_DV_PX"),
        )

    var sgg: Float64 = 0.0
    var sgy: Float64 = 0.0
    for i in range(len(g_vals)):
        sgg += g_vals[i] * g_vals[i]
        sgy += g_vals[i] * y_vals[i]

    var rho = (sgy / sgg) if sgg > 0.0 else 0.0
    var rss: Float64 = 0.0
    for i in range(len(g_vals)):
        var r = y_vals[i] - rho * g_vals[i]
        rss += r * r
    var dof = max(len(y_vals) - 1, 1)
    var rms = sqrt(rss / Float64(dof))
    if sgg <= 0.0:
        return ReadoutEstimate(False, None, None, rms, n_used, n_low, String("degenerate regressors"))
    var se = rms / sqrt(sgg)
    if se > RHO_SE_MAX:
        return ReadoutEstimate(
            False, None, None, rms, n_used, n_low,
            String("standard error of rho exceeds RHO_SE_MAX"),
        )
    return ReadoutEstimate(True, rho, se, rms, n_used, n_low, String(""))
