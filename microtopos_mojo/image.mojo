"""Contiguous 2D/3D image buffers, exact OpenCV border indexing, SIMD filters and resampling."""

from std.algorithm import vectorize
from std.collections import List
from std.math import abs, cos, exp, floor, pi, round, sin
from std.sys import simd_width_of


@always_inline
def border_reflect(idx: Int, n: Int) -> Int:
    """Exact OpenCV BORDER_REFLECT: c b a | a b c d | d c b."""
    if n <= 1:
        return 0
    var i = idx
    while i < 0 or i >= n:
        if i < 0:
            i = -i - 1
        else:
            i = 2 * n - 1 - i
    return i


@always_inline
def border_reflect_101(idx: Int, n: Int) -> Int:
    """Exact OpenCV BORDER_DEFAULT / BORDER_REFLECT_101 (and NumPy mode='reflect'): d c b | a b c d | c b a."""
    if n <= 1:
        return 0
    var i = idx
    while i < 0 or i >= n:
        if i < 0:
            i = -i
        else:
            i = 2 * n - 2 - i
    return i


@always_inline
def border_replicate(idx: Int, n: Int) -> Int:
    """Exact OpenCV BORDER_REPLICATE: a a a | a b c d | d d d."""
    if n <= 1 or idx < 0:
        return 0
    if idx >= n:
        return n - 1
    return idx


@always_inline
def _border_idx[reflect_101: Bool](idx: Int, n: Int) -> Int:
    comptime if reflect_101:
        return border_reflect_101(idx, n)
    else:
        return border_reflect(idx, n)


struct Image2D[dtype: DType](Copyable, Movable):
    """Owned row-major contiguous H x W image buffer."""

    var height: Int
    var width: Int
    var data: List[Scalar[Self.dtype]]

    def __init__(out self, height: Int, width: Int, fill: Scalar[Self.dtype] = 0):
        self.height = height
        self.width = width
        self.data = List[Scalar[Self.dtype]](length=height * width, fill=fill)

    def __init__(out self, height: Int, width: Int, var data: List[Scalar[Self.dtype]]) raises:
        if height < 0 or width < 0 or len(data) != height * width:
            raise Error("Image2D buffer length does not match height * width")
        self.height = height
        self.width = width
        self.data = data^

    @always_inline
    def size(self) -> Int:
        return self.height * self.width

    @always_inline
    def get(self, y: Int, x: Int) -> Scalar[Self.dtype]:
        return self.data[y * self.width + x]

    @always_inline
    def set(mut self, y: Int, x: Int, val: Scalar[Self.dtype]):
        self.data[y * self.width + x] = val

    @always_inline
    def get_reflect(self, y: Int, x: Int) -> Scalar[Self.dtype]:
        return self.data[border_reflect(y, self.height) * self.width + border_reflect(x, self.width)]

    @always_inline
    def get_reflect_101(self, y: Int, x: Int) -> Scalar[Self.dtype]:
        return self.data[border_reflect_101(y, self.height) * self.width + border_reflect_101(x, self.width)]

    @always_inline
    def get_replicate(self, y: Int, x: Int) -> Scalar[Self.dtype]:
        return self.data[border_replicate(y, self.height) * self.width + border_replicate(x, self.width)]

    def to_float32(self) -> Image2D[DType.float32]:
        """Promote any scalar image to Float32 before differencing or squaring."""
        var out = Image2D[DType.float32](self.height, self.width)
        var n = self.size()
        if n == 0:
            return out^
        var src = self.data.unsafe_ptr()
        var dst = out.data.unsafe_ptr()
        comptime W = simd_width_of[DType.float32]()

        def convert[width: Int](i: Int) {imm src, imm dst}:
            var v = src.unsafe_load[width=width](i).cast[DType.float32]()
            dst.unsafe_store(i, v)

        vectorize[W](n, convert)
        return out^


struct ImageBGR32(Copyable, Movable):
    """Planar float32 BGR image (3 contiguous H x W planes for optimal SIMD alignment)."""

    var b: Image2D[DType.float32]
    var g: Image2D[DType.float32]
    var r: Image2D[DType.float32]

    def __init__(out self, height: Int, width: Int):
        self.b = Image2D[DType.float32](height, width)
        self.g = Image2D[DType.float32](height, width)
        self.r = Image2D[DType.float32](height, width)

    @always_inline
    def height(self) -> Int:
        return self.g.height

    @always_inline
    def width(self) -> Int:
        return self.g.width


def gaussian_kernel_1d(sigma: Float64) -> List[Float32]:
    """Matches OpenCV's CV_32F getGaussianKernel((0, 0), sigma) sizing and normalization."""
    if sigma <= 0.0:
        var id_ker = List[Float32](length=1, fill=1.0)
        return id_ker^
    var ksize = Int(round(sigma * 8.0 + 1.0)) | 1
    if ksize < 3:
        ksize = 3
    var half = ksize // 2
    var ker = List[Float32](length=ksize, fill=0.0)
    var inv_2s2 = -0.5 / (sigma * sigma)
    var total: Float64 = 0.0
    for i in range(ksize):
        var x = Float64(i - half)
        var w = exp(x * x * inv_2s2)
        ker[i] = Float32(w)
        total += w
    var inv_total = Float32(1.0 / total)
    for i in range(ksize):
        ker[i] *= inv_total
    return ker^


def convolve_separable[reflect_101: Bool = True](
    src: Image2D[DType.float32],
    kx: List[Float32],
    ky: List[Float32],
) -> Image2D[DType.float32]:
    """Row-parallel, SIMD-vectorized separable 2D convolution with compile-time OpenCV border mode."""
    var h = src.height
    var w = src.width
    var out = Image2D[DType.float32](h, w)
    if h == 0 or w == 0:
        return out^

    var rx = len(kx) // 2
    var ry = len(ky) // 2
    var tmp = Image2D[DType.float32](h, w)

    var s_ptr = src.data.unsafe_ptr()
    var t_ptr = tmp.data.unsafe_ptr()
    var o_ptr = out.data.unsafe_ptr()
    var kx_ptr = kx.unsafe_ptr()
    var ky_ptr = ky.unsafe_ptr()
    var kxl = len(kx)
    var kyl = len(ky)
    comptime W = simd_width_of[DType.float32]()

    # Horizontal pass
    for y in range(h):
        var row_off = y * w
        var inner_end = w - rx
        var left_lim = min(rx, w)
        for x in range(left_lim):
            var acc: Float32 = 0.0
            for k in range(kxl):
                acc += s_ptr[unsafe_offset=row_off + _border_idx[reflect_101](x + k - rx, w)] * kx_ptr[unsafe_offset=k]
            t_ptr[unsafe_offset=row_off + x] = acc
        if inner_end > rx:
            var count = inner_end - rx

            def vec_x[width: Int](i: Int) {imm s_ptr, imm t_ptr, imm kx_ptr, imm row_off, imm rx, imm kxl}:
                var x = rx + i
                var acc = SIMD[DType.float32, width](0.0)
                for k in range(kxl):
                    acc += s_ptr.unsafe_load[width=width](row_off + x + k - rx) * kx_ptr[unsafe_offset=k]
                t_ptr.unsafe_store(row_off + x, acc)

            vectorize[W](count, vec_x)
        for x in range(max(inner_end, left_lim), w):
            var acc: Float32 = 0.0
            for k in range(kxl):
                acc += s_ptr[unsafe_offset=row_off + _border_idx[reflect_101](x + k - rx, w)] * kx_ptr[unsafe_offset=k]
            t_ptr[unsafe_offset=row_off + x] = acc

    # Vertical pass
    for y in range(h):
        var out_off = y * w

        def vec_y[width: Int](x: Int) {imm t_ptr, imm o_ptr, imm ky_ptr, imm y, imm h, imm w, imm ry, imm kyl, imm out_off}:
            var acc = SIMD[DType.float32, width](0.0)
            for k in range(kyl):
                var sy = _border_idx[reflect_101](y + k - ry, h)
                acc += t_ptr.unsafe_load[width=width](sy * w + x) * ky_ptr[unsafe_offset=k]
            o_ptr.unsafe_store(out_off + x, acc)

        vectorize[W](w, vec_y)

    return out^


def convolve_separable_reflect(
    src: Image2D[DType.float32],
    kx: List[Float32],
    ky: List[Float32],
) -> Image2D[DType.float32]:
    """Separable 2D convolution using OpenCV BORDER_REFLECT."""
    return convolve_separable[reflect_101=False](src, kx, ky)


def gaussian_blur(
    src: Image2D[DType.float32],
    sigma: Float64,
    reflect_101: Bool = True,
) -> Image2D[DType.float32]:
    """2D isotropic Gaussian blur matching cv2.GaussianBlur((0, 0), sigma)."""
    var k = gaussian_kernel_1d(sigma)
    if reflect_101:
        return convolve_separable[reflect_101=True](src, k, k)
    return convolve_separable[reflect_101=False](src, k, k)


def box_filter(
    src: Image2D[DType.float32],
    win: Int,
    normalize: Bool = True,
    reflect_101: Bool = False,
) -> Image2D[DType.float32]:
    """O(1)-per-pixel separable sliding-window box filter (Float64 intermediate, single normalization)."""
    var h = src.height
    var w = src.width
    if h == 0 or w == 0:
        return Image2D[DType.float32](h, w)
    if win <= 1:
        return src.copy()

    var r = win // 2
    var tmp = Image2D[DType.float64](h, w)
    var out = Image2D[DType.float32](h, w)
    var inv_area = (1.0 / Float64(win * win)) if normalize else 1.0

    var s_ptr = src.data.unsafe_ptr()
    var t_ptr = tmp.data.unsafe_ptr()
    var o_ptr = out.data.unsafe_ptr()

    # Horizontal running sum (kept unnormalized in Float64 to avoid double-rounding drift)
    for y in range(h):
        var off = y * w
        var acc: Float64 = 0.0
        for dx in range(-r, win - r):
            var sx = border_reflect_101(dx, w) if reflect_101 else border_reflect(dx, w)
            acc += Float64(s_ptr[unsafe_offset=off + sx])
        t_ptr[unsafe_offset=off] = acc
        for x in range(1, w):
            var old_x = border_reflect_101(x - 1 - r, w) if reflect_101 else border_reflect(x - 1 - r, w)
            var new_x = border_reflect_101(x + win - 1 - r, w) if reflect_101 else border_reflect(x + win - 1 - r, w)
            acc += Float64(s_ptr[unsafe_offset=off + new_x]) - Float64(s_ptr[unsafe_offset=off + old_x])
            t_ptr[unsafe_offset=off + x] = acc

    # Vertical running sum with single Float64 normalization
    for x in range(w):
        var acc: Float64 = 0.0
        for dy in range(-r, win - r):
            var sy = border_reflect_101(dy, h) if reflect_101 else border_reflect(dy, h)
            acc += t_ptr[unsafe_offset=sy * w + x]
        o_ptr[unsafe_offset=x] = Float32(acc * inv_area)
        for y in range(1, h):
            var old_y = border_reflect_101(y - 1 - r, h) if reflect_101 else border_reflect(y - 1 - r, h)
            var new_y = border_reflect_101(y + win - 1 - r, h) if reflect_101 else border_reflect(y + win - 1 - r, h)
            acc += t_ptr[unsafe_offset=new_y * w + x] - t_ptr[unsafe_offset=old_y * w + x]
            o_ptr[unsafe_offset=y * w + x] = Float32(acc * inv_area)

    return out^


@always_inline
def sample_bilinear_replicate(src: Image2D[DType.float32], x: Float64, y: Float64) -> Float32:
    """Bilinear sample at continuous pixel coordinates (x, y) with BORDER_REPLICATE."""
    var x0 = Int(floor(x))
    var y0 = Int(floor(y))
    var fx = Float32(x - Float64(x0))
    var fy = Float32(y - Float64(y0))
    var v00 = src.get_replicate(y0, x0)
    var v10 = src.get_replicate(y0, x0 + 1)
    var v01 = src.get_replicate(y0 + 1, x0)
    var v11 = src.get_replicate(y0 + 1, x0 + 1)
    var top = v00 + fx * (v10 - v00)
    var bot = v01 + fx * (v11 - v01)
    return top + fy * (bot - top)


@always_inline
def _lanczos4_weight(t: Float64) -> Float64:
    var at = abs(t)
    if at < 1e-12:
        return 1.0
    if at >= 4.0:
        return 0.0
    var pix = pi * at
    var pix4 = pix * 0.25
    return (sin(pix) / pix) * (sin(pix4) / pix4)


@always_inline
def sample_lanczos4_replicate(src: Image2D[DType.float32], x: Float64, y: Float64) -> Float32:
    """8x8 Lanczos-4 sample at (x, y) with BORDER_REPLICATE."""
    var x0 = Int(floor(x))
    var y0 = Int(floor(y))
    var wx = Array[Float64, 8](fill=0.0)
    var wy = Array[Float64, 8](fill=0.0)
    var sx: Float64 = 0.0
    var sy: Float64 = 0.0
    for k in range(8):
        var dx = x - Float64(x0 - 3 + k)
        var dy = y - Float64(y0 - 3 + k)
        wx[k] = _lanczos4_weight(dx)
        wy[k] = _lanczos4_weight(dy)
        sx += wx[k]
        sy += wy[k]
    var acc: Float64 = 0.0
    for ky in range(8):
        var row_sum: Float64 = 0.0
        var py = border_replicate(y0 - 3 + ky, src.height)
        for kx in range(8):
            var px = border_replicate(x0 - 3 + kx, src.width)
            row_sum += Float64(src.get(py, px)) * wx[kx]
        acc += row_sum * wy[ky]
    return Float32(acc / (sx * sy))
