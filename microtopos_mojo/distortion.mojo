"""Brown radial lens distortion model (half-diagonal normalized, OpenCV convention)."""

from std.collections import List
from std.math import abs, hypot, sqrt
from .image import Image2D, sample_bilinear_replicate

comptime K_BOUND: Float64 = 0.1
comptime COVERAGE_FACTOR: Float64 = 3.0
comptime TRACKER_REL_U: Float64 = 0.02
comptime ROBUST_SCALE_PX: Float64 = 0.3
comptime OUTLIER_SCALES: Float64 = 5.0


@fieldwise_init
struct Point2D(Copyable, ImplicitlyCopyable, Movable, Writable):
    var x: Float64
    var y: Float64


@fieldwise_init
struct UndistortSample(Copyable, ImplicitlyCopyable, Movable):
    var u: Point2D
    var du_dk1: Point2D
    var du_dk2: Point2D


@fieldwise_init
struct RadialModel(Copyable, ImplicitlyCopyable, Movable, Writable):
    var height: Int
    var width: Int
    var k1: Float64
    var k2: Float64

    @always_inline
    def cx(self) -> Float64:
        return Float64(self.width - 1) * 0.5

    @always_inline
    def cy(self) -> Float64:
        return Float64(self.height - 1) * 0.5

    @always_inline
    def radius(self) -> Float64:
        return hypot(self.cx(), self.cy())

    @always_inline
    def corner_displacement_px(self) -> Float64:
        """Signed radial corner displacement D(u) - u at r = 1 (negative = barrel)."""
        return self.radius() * (self.k1 + self.k2)

    @always_inline
    def distort_point(self, u: Point2D) -> Point2D:
        var c_x = self.cx()
        var c_y = self.cy()
        var R = self.radius()
        var nx = (u.x - c_x) / R
        var ny = (u.y - c_y) / R
        var r2 = nx * nx + ny * ny
        var f = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        return Point2D(c_x + R * nx * f, c_y + R * ny * f)

    def undistort_point_with_jac(self, p: Point2D) -> UndistortSample:
        """Newton inversion of ru * (1 + k1*ru^2 + k2*ru^4) = rd to 1e-12 with analytic Jacobians."""
        var c_x = self.cx()
        var c_y = self.cy()
        var R = self.radius()
        var xdx = (p.x - c_x) / R
        var xdy = (p.y - c_y) / R
        var rd = sqrt(xdx * xdx + xdy * xdy)
        var ru = rd
        for _ in range(30):
            var r2 = ru * ru
            var f = ru * (1.0 + self.k1 * r2 + self.k2 * r2 * r2) - rd
            var fp = 1.0 + 3.0 * self.k1 * r2 + 5.0 * self.k2 * r2 * r2
            var step = f / fp
            ru -= step
            if abs(step) < 1e-12:
                break
        var r2 = ru * ru
        var fp = 1.0 + 3.0 * self.k1 * r2 + 5.0 * self.k2 * r2 * r2
        var safe = rd if rd > 0.0 else 1.0
        var s = (ru / safe) if rd > 0.0 else 1.0
        var dru1 = -(ru * r2) / fp
        var dru2 = -(ru * r2 * r2) / fp
        var u = Point2D(c_x + R * xdx * s, c_y + R * xdy * s)
        var du1 = Point2D(R * xdx * (dru1 / safe), R * xdy * (dru1 / safe))
        var du2 = Point2D(R * xdx * (dru2 / safe), R * xdy * (dru2 / safe))
        return UndistortSample(u, du1, du2)

    def undistort_points(self, pts: List[Point2D]) -> List[Point2D]:
        var out = List[Point2D](capacity=len(pts))
        for i in range(len(pts)):
            out.append(self.undistort_point_with_jac(pts[i]).u)
        return out^

    def undistort(self, img: Image2D[DType.float32]) raises -> Image2D[DType.float32]:
        """Parallel bilinear undistortion: output pixel u samples observed image at D(u)."""
        if img.height != self.height or img.width != self.width:
            raise Error("image shape does not match RadialModel shape")
        var h = self.height
        var w = self.width
        var out = Image2D[DType.float32](h, w)
        if h == 0 or w == 0:
            return out^
        var c_x = self.cx()
        var c_y = self.cy()
        var R = self.radius()
        var k1 = self.k1
        var k2 = self.k2
        var o_ptr = out.data.unsafe_ptr()

        for y in range(h):
            var ny = (Float64(y) - c_y) / R
            var ny2 = ny * ny
            var off = y * w
            for x in range(w):
                var nx = (Float64(x) - c_x) / R
                var r2 = nx * nx + ny2
                var f = 1.0 + k1 * r2 + k2 * r2 * r2
                var sx = c_x + R * nx * f
                var sy = c_y + R * ny * f
                o_ptr[unsafe_offset=off + x] = sample_bilinear_replicate(img, sx, sy)

        return out^
