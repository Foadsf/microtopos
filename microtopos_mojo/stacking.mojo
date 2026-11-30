"""Aligned, outlier-robust MAD sigma-clipped frame stacking with Lanczos-4 resampling."""

from std.collections import List
from std.math import abs, floor, isfinite, pi, round, sqrt
from std.utils.numerics import nan
from .distortion import Point2D
from .image import Image2D, ImageBGR32, box_filter, sample_lanczos4_replicate
from .linalg import _sort_f64_inplace, mad_sigma_f64, median_f64, percentile_f64

comptime MAD_TO_SIGMA: Float64 = 1.4826
comptime LANCZOS_TAPS_BEFORE: Int = 3
comptime LANCZOS_TAPS_AFTER: Int = 4
comptime GAIN_LOW_DN: Float32 = 5.0
comptime GAIN_HIGH_DN: Float32 = 250.0


def immerkaer_sigma(img: Image2D[DType.float32]) raises -> Float64:
    """Immerkaer (1996) noise sigma = sqrt(pi/2) * mean|I * N| / 6 on the flattest 50% of the image."""
    var h = img.height
    var w = img.width
    if h < 3 or w < 3:
        return 0.0
    var img2 = Image2D[DType.float32](h, w)
    for i in range(h * w):
        var v = img.data[i]
        img2.data[i] = v * v
    var mean9 = box_filter(img, 9, normalize=True, reflect_101=True)
    var mean9_sq = box_filter(img2, 9, normalize=True, reflect_101=True)

    var interior_n = (h - 2) * (w - 2)
    var lap_abs = List[Float64](capacity=interior_n)
    var local_var = List[Float64](capacity=interior_n)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            var v = (
                Float64(img.get(y - 1, x - 1))
                - 2.0 * Float64(img.get(y - 1, x))
                + Float64(img.get(y - 1, x + 1))
                - 2.0 * Float64(img.get(y, x - 1))
                + 4.0 * Float64(img.get(y, x))
                - 2.0 * Float64(img.get(y, x + 1))
                + Float64(img.get(y + 1, x - 1))
                - 2.0 * Float64(img.get(y + 1, x))
                + Float64(img.get(y + 1, x + 1))
            )
            lap_abs.append(abs(v))
            var m = mean9.get(y, x)
            local_var.append(Float64(mean9_sq.get(y, x) - m * m))

    var med_var = percentile_f64(local_var, 50.0)
    var acc: Float64 = 0.0
    var cnt = 0
    for i in range(interior_n):
        if local_var[i] <= med_var:
            acc += lap_abs[i]
            cnt += 1
    if cnt == 0:
        return 0.0
    return sqrt(pi * 0.5) * (acc / Float64(cnt)) / 6.0


@always_inline
def _axis_lanczos_ok(idx: Int, n: Int, shift: Float64) -> Bool:
    """Exact OpenCV 1/32-px grid snapping support test for Lanczos-4."""
    var q = round((Float64(idx) + shift) * 32.0) / 32.0
    var base = floor(q)
    var whole = q == base
    var before = 0 if whole else LANCZOS_TAPS_BEFORE
    var after = 0 if whole else LANCZOS_TAPS_AFTER
    return (Int(base) - before >= 0) and (Int(base) + after <= n - 1)


def warp_translation_lanczos4_masked(
    img: Image2D[DType.float32],
    dx: Float64,
    dy: Float64,
) -> Image2D[DType.float32]:
    """aligned(x, y) = img(x + dx, y + dy) with NaN outside full Lanczos-4 tap support."""
    var h = img.height
    var w = img.width
    var out = Image2D[DType.float32](h, w)
    if h == 0 or w == 0:
        return out^
    var nan_val = nan[DType.float32]()
    var o_ptr = out.data.unsafe_ptr()

    for y in range(h):
        var off = y * w
        if not _axis_lanczos_ok(y, h, dy):
            for x in range(w):
                o_ptr[unsafe_offset=off + x] = nan_val
            continue
        var sy = Float64(y) + dy
        for x in range(w):
            if _axis_lanczos_ok(x, w, dx):
                o_ptr[unsafe_offset=off + x] = sample_lanczos4_replicate(img, Float64(x) + dx, sy)
            else:
                o_ptr[unsafe_offset=off + x] = nan_val

    return out^


@fieldwise_init
struct StackResult(Copyable, Movable):
    var image: Image2D[DType.float32]
    var colour: Optional[ImageBGR32]
    var count: Image2D[DType.int32]
    var valid: Image2D[DType.uint8]
    var common_box: Array[Int, 4]  # (y0, y1, x0, x1) half-open
    var frames_used: Int
    var noise_sigma_single: Float64
    var noise_sigma_stack: Float64
    var gains: List[Float64]
    var pixels_clipped_fraction: Float64


def stack_aligned_frames(
    frames: List[Image2D[DType.float32]],
    shifts: List[Point2D],
    ref_index: Int,
    colour: Optional[List[ImageBGR32]] = None,
    clip_sigma: Float64 = 3.0,
) raises -> StackResult:
    """Resample registered frames onto the reference grid, normalize brightness gains, and MAD-clip merge."""
    var nu = len(frames)
    if nu < 2 or nu != len(shifts):
        raise Error("stack_aligned_frames requires >= 2 frames with matching shifts")
    if ref_index < 0 or ref_index >= nu:
        raise Error("stack_aligned_frames: ref_index out of range")
    if clip_sigma < 1.0:
        raise Error("clip_sigma must be at least 1.0")
    var h = frames[0].height
    var w = frames[0].width
    var n = h * w

    # 1. Lanczos-4 resample onto reference grid with exact support masking
    var warped = List[Image2D[DType.float32]](capacity=nu)
    for i in range(nu):
        warped.append(warp_translation_lanczos4_masked(frames[i], shifts[i].x, shifts[i].y))

    # 2. Brightness gain normalization relative to reference frame
    var gains = List[Float64](length=nu, fill=1.0)
    var min_overlap = Int(0.1 * Float64(n))
    for i in range(nu):
        if i == ref_index:
            continue
        var sum_i: Float64 = 0.0
        var sum_r: Float64 = 0.0
        var cnt = 0
        for p in range(n):
            var vi = warped[i].data[p]
            var vr = warped[ref_index].data[p]
            if isfinite(vi) and isfinite(vr) and vi > GAIN_LOW_DN and vi < GAIN_HIGH_DN and vr > GAIN_LOW_DN and vr < GAIN_HIGH_DN:
                sum_i += Float64(vi)
                sum_r += Float64(vr)
                cnt += 1
        if cnt > min_overlap and sum_r > 0.0:
            var g = sum_i / sum_r
            gains[i] = g
            var inv_g = Float32(1.0 / g)
            for p in range(n):
                if isfinite(warped[i].data[p]):
                    warped[i].data[p] *= inv_g

    # 3. Noise floor = max(temporal MAD median on 4x4 subsample, median Immerkaer sigma, 1e-6)
    var temp_mads = List[Float64]()
    for y in range(0, h, 4):
        for x in range(0, w, 4):
            var p = y * w + x
            var col_vals = List[Float64](capacity=nu)
            var all_ok = True
            for i in range(nu):
                var v = warped[i].data[p]
                if not isfinite(v):
                    all_ok = False
                    break
                col_vals.append(Float64(v))
            if all_ok:
                temp_mads.append(mad_sigma_f64(col_vals))
    var temporal = median_f64(temp_mads) if len(temp_mads) > 0 else 0.0
    var spatial_list = List[Float64](capacity=nu)
    for i in range(nu):
        spatial_list.append(immerkaer_sigma(frames[i]))
    var floor_sigma = max(max(temporal, median_f64(spatial_list)), 1e-6)

    # 4. Per-pixel MAD sigma-clipped merge
    var image = Image2D[DType.float32](h, w)
    var count = Image2D[DType.int32](h, w)
    var kept_n = Image2D[DType.int32](h, w)
    var se2 = Image2D[DType.float64](h, w)
    var kept_flags = List[UInt8](length=nu * n, fill=0)
    var nan32 = nan[DType.float32]()
    var nan64 = nan[DType.float64]()

    var total_obs = 0
    var total_kept = 0
    var buf = List[Float64](capacity=nu)
    var dev_buf = List[Float64](capacity=nu)

    for p in range(n):
        buf.clear()
        for i in range(nu):
            var v = warped[i].data[p]
            if isfinite(v):
                buf.append(Float64(v))
        var cnt = len(buf)
        count.data[p] = Int32(cnt)
        total_obs += cnt
        if cnt == 0:
            image.data[p] = nan32
            kept_n.data[p] = 0
            se2.data[p] = nan64
            continue
        _sort_f64_inplace(buf)
        var med = 0.5 * (buf[(cnt - 1) // 2] + buf[cnt // 2])
        dev_buf.clear()
        for k in range(cnt):
            dev_buf.append(abs(buf[k] - med))
        _sort_f64_inplace(dev_buf)
        var mad = 0.5 * (dev_buf[(cnt - 1) // 2] + dev_buf[cnt // 2])
        var lim = clip_sigma * max(MAD_TO_SIGMA * mad, floor_sigma)

        var sum_k: Float64 = 0.0
        var nk = 0
        for i in range(nu):
            var v = warped[i].data[p]
            if isfinite(v) and abs(Float64(v) - med) <= lim:
                kept_flags[i * n + p] = 1
                sum_k += Float64(v)
                nk += 1
        var mean = (sum_k / Float64(nk)) if nk > 0 else med
        var ss: Float64 = 0.0
        for i in range(nu):
            if kept_flags[i * n + p] != 0:
                var d = Float64(warped[i].data[p]) - mean
                ss += d * d
        image.data[p] = Float32(mean)
        kept_n.data[p] = Int32(nk)
        total_kept += nk
        se2.data[p] = (ss / Float64(nk - 1) / Float64(nk)) if nk > 1 else nan64

    # 5. Validity mask, common_box, and temporal noise summary
    var valid = Image2D[DType.uint8](h, w, 0)
    var y0 = h
    var y1 = 0
    var x0 = w
    var x1 = 0
    var se_sum: Float64 = 0.0
    var single_sum: Float64 = 0.0
    var fin_n = 0
    for y in range(h):
        for x in range(w):
            var p = y * w + x
            if Int(count.data[p]) == nu:
                valid.data[p] = 1
                y0 = min(y0, y)
                y1 = max(y1, y + 1)
                x0 = min(x0, x)
                x1 = max(x1, x + 1)
                var s2 = se2.data[p]
                if isfinite(s2):
                    se_sum += s2
                    single_sum += s2 * Float64(kept_n.data[p])
                    fin_n += 1
    var cbox: Array[Int, 4] = [y0, y1, x0, x1] if y1 > y0 else [0, 0, 0, 0]
    var noise_stack = sqrt(se_sum / Float64(fin_n)) if fin_n > 0 else nan64
    var noise_single = sqrt(single_sum / Float64(fin_n)) if fin_n > 0 else nan64
    var clipped_frac = 1.0 - Float64(total_kept) / Float64(max(total_obs, 1))

    # 6. Optional aligned colour merge with identical sample masks & gains
    var col_out: Optional[ImageBGR32] = None
    if colour:
        var cols = colour.value().copy()
        var acc_b = List[Float64](length=n, fill=0.0)
        var acc_g = List[Float64](length=n, fill=0.0)
        var acc_r = List[Float64](length=n, fill=0.0)
        for i in range(nu):
            var wb = warp_translation_lanczos4_masked(cols[i].b, shifts[i].x, shifts[i].y)
            var wg = warp_translation_lanczos4_masked(cols[i].g, shifts[i].x, shifts[i].y)
            var wr = warp_translation_lanczos4_masked(cols[i].r, shifts[i].x, shifts[i].y)
            var inv_g = 1.0 / gains[i]
            for p in range(n):
                if kept_flags[i * n + p] != 0:
                    acc_b[p] += Float64(wb.data[p]) * inv_g
                    acc_g[p] += Float64(wg.data[p]) * inv_g
                    acc_r[p] += Float64(wr.data[p]) * inv_g
        var res_c = ImageBGR32(h, w)
        for p in range(n):
            var nk = Int(kept_n.data[p])
            if nk > 0:
                var inv_nk = 1.0 / Float64(nk)
                res_c.b.data[p] = Float32(acc_b[p] * inv_nk)
                res_c.g.data[p] = Float32(acc_g[p] * inv_nk)
                res_c.r.data[p] = Float32(acc_r[p] * inv_nk)
            else:
                res_c.b.data[p] = nan32
                res_c.g.data[p] = nan32
                res_c.r.data[p] = nan32
        col_out = res_c^

    return StackResult(
        image^, col_out^, count^, valid^, cbox^, nu, noise_single, noise_stack, gains^, clipped_frac
    )
