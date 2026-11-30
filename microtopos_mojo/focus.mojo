"""Focus measures (DoG, Tenengrad, SML, Vollath F4/F5, Brenner, tile scores) and weighted guided filter."""

from std.algorithm import vectorize
from std.collections import List
from std.math import abs, isfinite
from std.sys import simd_width_of
from std.utils.numerics import nan
from .image import (
    Image2D,
    border_reflect,
    box_filter,
    convolve_separable,
    gaussian_blur,
)

comptime MEASURE_DOG = "DoG band-pass"
comptime MEASURE_TENENGRAD = "Tenengrad"
comptime MEASURE_SML = "SML"
comptime MEASURE_VOLLATH_F4 = "Vollath F4"
comptime MEASURE_VOLLATH_F5 = "Vollath F5"


def _shift_left_reflect(src: Image2D[DType.float32], k: Int) -> Image2D[DType.float32]:
    """img(x + k) with right border reflected (never wraps left edge onto right)."""
    var h = src.height
    var w = src.width
    var out = Image2D[DType.float32](h, w)
    if h == 0 or w == 0:
        return out^
    var s_ptr = src.data.unsafe_ptr()
    var o_ptr = out.data.unsafe_ptr()

    for y in range(h):
        var off = y * w
        for x in range(w):
            o_ptr[unsafe_offset=off + x] = s_ptr[unsafe_offset=off + border_reflect(x + k, w)]
    return out^


def focus_map(
    img: Image2D[DType.float32],
    measure: StringSlice = MEASURE_DOG,
    window: Int = 9,
    psf_sigma_px: Float64 = 1.0,
) raises -> Image2D[DType.float32]:
    """Local focus energy averaged over a window x window box (exact OpenCV border parity)."""
    if window < 1:
        raise Error("focus_map: window must be >= 1")
    var h = img.height
    var w = img.width
    var n = img.size()
    if n == 0:
        return Image2D[DType.float32](h, w)
    comptime W = simd_width_of[DType.float32]()

    if measure == MEASURE_DOG:
        var s1 = max(0.8, 0.8 * psf_sigma_px)
        var g1 = gaussian_blur(img, s1, reflect_101=True)
        var g2 = gaussian_blur(img, 2.5 * s1, reflect_101=True)
        var energy = Image2D[DType.float32](h, w)
        var p1 = g1.data.unsafe_ptr()
        var p2 = g2.data.unsafe_ptr()
        var pe = energy.data.unsafe_ptr()

        def dog_sq[width: Int](i: Int) {imm p1, imm p2, imm pe}:
            var d = p1.unsafe_load[width=width](i) - p2.unsafe_load[width=width](i)
            pe.unsafe_store(i, d * d)

        vectorize[W](n, dog_sq)
        return box_filter(energy, window, normalize=True)

    if measure == MEASURE_TENENGRAD:
        var deriv: List[Float32] = [-1.0, 0.0, 1.0]
        var smooth: List[Float32] = [1.0, 2.0, 1.0]
        var gx = convolve_separable[reflect_101=True](img, deriv, smooth)
        var gy = convolve_separable[reflect_101=True](img, smooth, deriv)
        var mag2 = Image2D[DType.float32](h, w)
        var px = gx.data.unsafe_ptr()
        var py = gy.data.unsafe_ptr()
        var pm = mag2.data.unsafe_ptr()

        def ten_sq[width: Int](i: Int) {imm px, imm py, imm pm}:
            var vx = px.unsafe_load[width=width](i)
            var vy = py.unsafe_load[width=width](i)
            pm.unsafe_store(i, vx * vx + vy * vy)

        vectorize[W](n, ten_sq)
        return box_filter(mag2, window, normalize=True)

    if measure == MEASURE_SML:
        var k_lap: List[Float32] = [-1.0, 2.0, -1.0]
        var k_id: List[Float32] = [1.0]
        var lx = convolve_separable[reflect_101=False](img, k_lap, k_id)
        var ly = convolve_separable[reflect_101=False](img, k_id, k_lap)
        var sum_abs = Image2D[DType.float32](h, w)
        var px = lx.data.unsafe_ptr()
        var py = ly.data.unsafe_ptr()
        var ps = sum_abs.data.unsafe_ptr()

        def sml_abs[width: Int](i: Int) {imm px, imm py, imm ps}:
            var vx = abs(px.unsafe_load[width=width](i))
            var vy = abs(py.unsafe_load[width=width](i))
            ps.unsafe_store(i, vx + vy)

        vectorize[W](n, sml_abs)
        return box_filter(sum_abs, window, normalize=True)

    if measure == MEASURE_VOLLATH_F4 or measure == MEASURE_VOLLATH_F5:
        var i1 = _shift_left_reflect(img, 1)
        var prod1 = Image2D[DType.float32](h, w)
        var p0 = img.data.unsafe_ptr()
        var p1 = i1.data.unsafe_ptr()
        var pp1 = prod1.data.unsafe_ptr()

        def mul1[width: Int](i: Int) {imm p0, imm p1, imm pp1}:
            pp1.unsafe_store(i, p0.unsafe_load[width=width](i) * p1.unsafe_load[width=width](i))

        vectorize[W](n, mul1)
        var b1 = box_filter(prod1, window, normalize=True)
        var pb1 = b1.data.unsafe_ptr()
        var out = Image2D[DType.float32](h, w)
        var po = out.data.unsafe_ptr()

        if measure == MEASURE_VOLLATH_F4:
            var i2 = _shift_left_reflect(img, 2)
            var prod2 = Image2D[DType.float32](h, w)
            var p2 = i2.data.unsafe_ptr()
            var pp2 = prod2.data.unsafe_ptr()

            def mul2[width: Int](i: Int) {imm p0, imm p2, imm pp2}:
                pp2.unsafe_store(i, p0.unsafe_load[width=width](i) * p2.unsafe_load[width=width](i))

            vectorize[W](n, mul2)
            var b2 = box_filter(prod2, window, normalize=True)
            var pb2 = b2.data.unsafe_ptr()

            def sub_f4[width: Int](i: Int) {imm pb1, imm pb2, imm po}:
                var d = pb1.unsafe_load[width=width](i) - pb2.unsafe_load[width=width](i)
                po.unsafe_store(i, max(d, SIMD[DType.float32, width](0.0)))

            vectorize[W](n, sub_f4)
            return out^
        else:
            var m = box_filter(img, window, normalize=True)
            var pm = m.data.unsafe_ptr()

            def sub_f5[width: Int](i: Int) {imm pb1, imm pm, imm po}:
                var mv = pm.unsafe_load[width=width](i)
                var d = pb1.unsafe_load[width=width](i) - mv * mv
                po.unsafe_store(i, max(d, SIMD[DType.float32, width](0.0)))

            vectorize[W](n, sub_f5)
            return out^

    raise Error(String("unknown focus measure '", measure, "'"))


def brenner(img: Image2D[DType.float32]) -> Float64:
    """Mean squared 2-pixel horizontal difference (accumulated in Float64)."""
    var h = img.height
    var w = img.width
    if w <= 2 or h <= 0:
        return 0.0
    var ptr = img.data.unsafe_ptr()
    var count = w - 2
    comptime W = simd_width_of[DType.float32]()
    var total: Float64 = 0.0
    for y in range(h):
        var off = y * w
        var acc: Float64 = 0.0

        def vec_b[width: Int](x: Int) {imm ptr, imm off, mut acc}:
            var d = ptr.unsafe_load[width=width](off + x + 2) - ptr.unsafe_load[width=width](off + x)
            var d64 = d.cast[DType.float64]()
            acc += (d64 * d64).reduce_add()

        vectorize[W](count, vec_b)
        total += acc
    return total / Float64(h * count)


def tile_scores(
    img: Image2D[DType.float32],
    grid: Int = 4,
    measure_sigma: Float64 = 1.0,
) raises -> List[Float32]:
    """Band-pass energy per tile of a grid x grid layout."""
    if grid <= 0 or img.height < grid or img.width < grid:
        raise Error("tile_scores: grid must be positive and <= image dimensions")
    var g1 = gaussian_blur(img, measure_sigma, reflect_101=True)
    var g2 = gaussian_blur(img, 2.5 * measure_sigma, reflect_101=True)
    var h = img.height
    var w = img.width
    var th = h // grid
    var tw = w // grid
    var inv_area = 1.0 / Float64(th * tw)
    var scores = List[Float32](length=grid * grid, fill=0.0)
    var p1 = g1.data.unsafe_ptr()
    var p2 = g2.data.unsafe_ptr()

    for ty in range(grid):
        for tx in range(grid):
            var acc: Float64 = 0.0
            for y in range(ty * th, (ty + 1) * th):
                var off = y * w + tx * tw
                for x in range(tw):
                    var d = Float64(p1[unsafe_offset=off + x] - p2[unsafe_offset=off + x])
                    acc += d * d
            scores[ty * grid + tx] = Float32(acc * inv_area)
    return scores^


def guided_filter_weighted(
    p: Image2D[DType.float32],
    w_in: Image2D[DType.float32],
    guide: Image2D[DType.float32],
    radius: Int,
    eps: Float32 = 1e-2,
) raises -> Image2D[DType.float32]:
    """Edge-preserving weighted guided filter (He et al.), exact parity with backend._guided_filter_cpu."""
    if p.height != w_in.height or p.width != w_in.width or p.height != guide.height or p.width != guide.width:
        raise Error("guided_filter_weighted: p, w and guide must have identical shapes")
    if radius < 0:
        raise Error("guided_filter_weighted: radius must be >= 0")
    var h = p.height
    var w = p.width
    var n = p.size()
    if n == 0:
        return Image2D[DType.float32](h, w)
    var win = 2 * radius + 1

    var w_clean = Image2D[DType.float32](h, w)
    var wI = Image2D[DType.float32](h, w)
    var wp = Image2D[DType.float32](h, w)
    var wII = Image2D[DType.float32](h, w)
    var wIp = Image2D[DType.float32](h, w)
    var pos_mask = Image2D[DType.float32](h, w)

    for i in range(n):
        var pv = p.data[i]
        var ok = isfinite(pv)
        var wv = w_in.data[i] if ok else Float32(0.0)
        var p0 = pv if ok else Float32(0.0)
        var iv = guide.data[i]
        w_clean.data[i] = wv
        wI.data[i] = wv * iv
        wp.data[i] = wv * p0
        wII.data[i] = wv * iv * iv
        wIp.data[i] = wv * iv * p0
        pos_mask.data[i] = Float32(1.0) if wv > 0.0 else Float32(0.0)

    var sw = box_filter(w_clean, win, normalize=False)
    var b_wI = box_filter(wI, win, normalize=False)
    var b_wp = box_filter(wp, win, normalize=False)
    var b_wII = box_filter(wII, win, normalize=False)
    var b_wIp = box_filter(wIp, win, normalize=False)

    var A = Image2D[DType.float32](h, w)
    var B = Image2D[DType.float32](h, w)
    for i in range(n):
        var denom = sw.data[i] + Float32(1e-6)
        var mI = b_wI.data[i] / denom
        var mp = b_wp.data[i] / denom
        var vI = b_wII.data[i] / denom - mI * mI
        var cIp = b_wIp.data[i] / denom - mI * mp
        var a_val = cIp / (vI + eps)
        A.data[i] = a_val
        B.data[i] = mp - a_val * mI

    var mean_A = box_filter(A, win, normalize=True)
    var mean_B = box_filter(B, win, normalize=True)
    var support = box_filter(pos_mask, win, normalize=True)

    var out = Image2D[DType.float32](h, w)
    var nan_val = nan[DType.float32]()
    for i in range(n):
        if support.data[i] > Float32(0.15):
            out.data[i] = mean_A.data[i] * guide.data[i] + mean_B.data[i]
        else:
            out.data[i] = nan_val
    return out^
