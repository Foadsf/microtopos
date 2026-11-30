"""Lateral chromatic aberration model, Lanczos-4 correction, and tile-displacement fitter."""

from std.collections import List
from std.math import abs, hypot, sqrt
from .distortion import Point2D
from .image import Image2D, ImageBGR32, sample_lanczos4_replicate
from .linalg import invert_dense, solve_dense
from .rollingshutter import Affine2x3

comptime LOWPASS_SIGMA: Float64 = 0.8
comptime ECC_MARGIN: Int = 8
comptime TILE: Int = 32
comptime BORDER: Int = 8
comptime TEXTURE_MIN_RMS: Float64 = 0.5
comptime MIN_TILES: Int = 6
comptime MAX_TILES_PER_FRAME: Int = 300
comptime MAX_ITER: Int = 6
comptime CONVERGED_PX: Float64 = 1e-4
comptime MIN_FRINGE_PX: Float64 = 0.05
comptime SIGNIFICANCE_K: Float64 = 3.0


@always_inline
def _centre(width: Int, height: Int) -> Point2D:
    return Point2D(Float64(width - 1) * 0.5, Float64(height - 1) * 0.5)


@always_inline
def model_warp(s: Float64, tx: Float64, ty: Float64, width: Int, height: Int) -> Affine2x3:
    var c = _centre(width, height)
    var tr_x = (1.0 - s) * c.x + tx
    var tr_y = (1.0 - s) * c.y + ty
    return Affine2x3(s, 0.0, tr_x, 0.0, s, tr_y)


def corner_fringe(s: Float64, tx: Float64, ty: Float64, width: Int, height: Int) -> Float64:
    var c = _centre(width, height)
    var xs: Array[Float64, 4] = [0.0, Float64(width - 1), 0.0, Float64(width - 1)]
    var ys: Array[Float64, 4] = [0.0, 0.0, Float64(height - 1), Float64(height - 1)]
    var best: Float64 = 0.0
    for i in range(4):
        var dx = (s - 1.0) * (xs[i] - c.x) + tx
        var dy = (s - 1.0) * (ys[i] - c.y) + ty
        var d = hypot(dx, dy)
        if d > best:
            best = d
    return best


def warp_plane_lanczos4(plane: Image2D[DType.float32], W: Affine2x3) -> Image2D[DType.float32]:
    """Resample plane with WARP_INVERSE_MAP Lanczos-4 and BORDER_REPLICATE."""
    var h = plane.height
    var w = plane.width
    var out = Image2D[DType.float32](h, w)
    if h == 0 or w == 0:
        return out^
    var o_ptr = out.data.unsafe_ptr()

    for y in range(h):
        var sy = W.a11 * Float64(y) + W.ty
        var off = y * w
        for x in range(w):
            var sx = W.a00 * Float64(x) + W.tx
            o_ptr[unsafe_offset=off + x] = sample_lanczos4_replicate(plane, sx, sy)

    return out^


@fieldwise_init
struct LateralCA(Copyable, ImplicitlyCopyable, Movable, Writable):
    var width: Int
    var height: Int
    var scale_r: Float64
    var shift_r_x: Float64
    var shift_r_y: Float64
    var scale_b: Float64
    var shift_b_x: Float64
    var shift_b_y: Float64
    var u_scale_r: Float64
    var u_shift_r_x: Float64
    var u_shift_r_y: Float64
    var u_scale_b: Float64
    var u_shift_b_x: Float64
    var u_shift_b_y: Float64
    var rotation_mrad_r: Float64
    var rotation_mrad_b: Float64
    var u_rotation_mrad_r: Float64
    var u_rotation_mrad_b: Float64
    var frames: Int
    var tiles: Int
    var significant: Bool

    def warp(self, channel: StringSlice) raises -> Affine2x3:
        if channel == "r":
            return model_warp(self.scale_r, self.shift_r_x, self.shift_r_y, self.width, self.height)
        if channel == "b":
            return model_warp(self.scale_b, self.shift_b_x, self.shift_b_y, self.width, self.height)
        raise Error(String("channel must be 'r' or 'b', not '", channel, "'"))

    def fringe_px_at_corner(self) -> Float64:
        return max(
            corner_fringe(self.scale_r, self.shift_r_x, self.shift_r_y, self.width, self.height),
            corner_fringe(self.scale_b, self.shift_b_x, self.shift_b_y, self.width, self.height),
        )

    def apply(self, bgr: ImageBGR32) raises -> ImageBGR32:
        """Resample R and B onto G with Lanczos-4, clipped to [0, 255]; G is copied unchanged."""
        if bgr.width() != self.width or bgr.height() != self.height:
            raise Error("frame dimensions do not match LateralCA measured size; use rescaled() if same FOV")
        var out = ImageBGR32(self.height, self.width)
        out.g = bgr.g.copy()
        var warped_r = warp_plane_lanczos4(bgr.r, self.warp("r"))
        var warped_b = warp_plane_lanczos4(bgr.b, self.warp("b"))
        for i in range(out.g.size()):
            out.r.data[i] = min(max(warped_r.data[i], Float32(0.0)), Float32(255.0))
            out.b.data[i] = min(max(warped_b.data[i], Float32(0.0)), Float32(255.0))
        return out^

    def rescaled(self, new_width: Int, new_height: Int) raises -> LateralCA:
        """Scale shifts for a binned/resized capture of the same field; checks short-side rounding tolerance."""
        if new_width <= 0 or new_height <= 0:
            raise Error("rescaled dimensions must be positive")
        var w0 = Float64(self.width)
        var h0 = Float64(self.height)
        var k = Float64(new_width) / w0
        # Rounding to an integer pixel on the short side can project to > 0.5 px on the long side by w0 / h0.
        var short_err = (
            abs(h0 * k - Float64(new_height))
            if w0 >= h0
            else abs(w0 * (Float64(new_height) / h0) - Float64(new_width))
        )
        if short_err > 0.5:
            raise Error("aspect ratio differs; measure lateral chromatic aberration in that capture mode")
        return LateralCA(
            new_width,
            new_height,
            self.scale_r,
            self.shift_r_x * k,
            self.shift_r_y * k,
            self.scale_b,
            self.shift_b_x * k,
            self.shift_b_y * k,
            self.u_scale_r,
            self.u_shift_r_x * k,
            self.u_shift_r_y * k,
            self.u_scale_b,
            self.u_shift_b_x * k,
            self.u_shift_b_y * k,
            self.rotation_mrad_r,
            self.rotation_mrad_b,
            self.u_rotation_mrad_r,
            self.u_rotation_mrad_b,
            self.frames,
            self.tiles,
            self.significant,
        )


def tile_origins(width: Int, height: Int) -> List[Tuple[Int, Int]]:
    var nx = (width - 2 * BORDER) // TILE
    var ny = (height - 2 * BORDER) // TILE
    if nx <= 0 or ny <= 0:
        return List[Tuple[Int, Int]]()
    var x0 = (width - nx * TILE) // 2
    var y0 = (height - ny * TILE) // 2
    var out = List[Tuple[Int, Int]](capacity=nx * ny)
    for j in range(ny):
        for i in range(nx):
            out.append((x0 + i * TILE, y0 + j * TILE))
    return out^


@fieldwise_init
struct CAFitResult(Copyable, Movable):
    var params: List[Float64]
    var uncertainties: List[Float64]


def fit_tile_displacements(
    points: List[Point2D],
    displacements: List[Point2D],
    rotation: Bool = False,
) raises -> CAFitResult:
    """OLS fit of d = a * X + b (+ theta * (-Y, X)) with standard uncertainties from residual covariance."""
    var n = len(points)
    var p_dim = 4 if rotation else 3
    if n != len(displacements) or 2 * n <= p_dim:
        raise Error("insufficient tile displacements for chromatic fit")

    var AtA = List[Float64](length=p_dim * p_dim, fill=0.0)
    var Aty = List[Float64](length=p_dim, fill=0.0)

    for i in range(n):
        var X = points[i].x
        var Y = points[i].y
        var dx = displacements[i].x
        var dy = displacements[i].y
        var rx: List[Float64] = [X, 1.0, 0.0]
        var ry: List[Float64] = [Y, 0.0, 1.0]
        if rotation:
            rx.append(-Y)
            ry.append(X)
        for r in range(p_dim):
            Aty[r] += rx[r] * dx + ry[r] * dy
            for c in range(p_dim):
                AtA[r * p_dim + c] += rx[r] * rx[c] + ry[r] * ry[c]

    var p = solve_dense(p_dim, AtA, Aty)
    var rss: Float64 = 0.0
    for i in range(n):
        var X = points[i].x
        var Y = points[i].y
        var px = p[0] * X + p[1] + (-p[3] * Y if rotation else 0.0)
        var py = p[0] * Y + p[2] + (p[3] * X if rotation else 0.0)
        var ex = displacements[i].x - px
        var ey = displacements[i].y - py
        rss += ex * ex + ey * ey
    var dof = max(1, 2 * n - p_dim)
    var sigma2 = rss / Float64(dof)
    var inv_AtA = invert_dense(p_dim, AtA)
    var u = List[Float64](length=p_dim, fill=0.0)
    for k in range(p_dim):
        u[k] = sqrt(max(sigma2 * inv_AtA[k * p_dim + k], 0.0))
    return CAFitResult(p^, u^)


def channel_is_significant(
    s: Float64,
    tx: Float64,
    ty: Float64,
    u_s: Float64,
    u_tx: Float64,
    u_ty: Float64,
    width: Int,
    height: Int,
) -> Bool:
    var c = _centre(width, height)
    var xs: Array[Float64, 4] = [0.0, Float64(width - 1), 0.0, Float64(width - 1)]
    var ys: Array[Float64, 4] = [0.0, 0.0, Float64(height - 1), Float64(height - 1)]
    var best_k = 0
    var best_mag: Float64 = -1.0
    var mags = Array[Float64, 4](fill=0.0)
    var u_ds = Array[Float64, 4](fill=0.0)
    for k in range(4):
        var rx = xs[k] - c.x
        var ry = ys[k] - c.y
        var dx = (s - 1.0) * rx + tx
        var dy = (s - 1.0) * ry + ty
        var m = hypot(dx, dy)
        var R = hypot(rx, ry)
        mags[k] = m
        u_ds[k] = sqrt((u_s * R) * (u_s * R) + u_tx * u_tx + u_ty * u_ty)
        if m > best_mag:
            best_mag = m
            best_k = k
    return mags[best_k] > max(SIGNIFICANCE_K * u_ds[best_k], MIN_FRINGE_PX)
