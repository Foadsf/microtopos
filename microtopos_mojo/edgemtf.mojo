"""Slanted-edge ESF, LSF, MTF, MTF50 and Gaussian optical PSF sigma measurement."""

from std.collections import List
from std.math import abs, atan, ceil, cos, exp, floor, isfinite, pi, sin, sqrt
from std.utils.numerics import inf, nan
from .image import Image2D
from .linalg import (
    interp_1d,
    mad_sigma_f64,
    median_f64,
    ndtr,
    percentile_f64,
    polyfit_1d,
    rfft_magnitude,
    solve_dense,
)

comptime OVERSAMPLE: Int = 4
comptime BIN_PX: Float64 = 1.0 / Float64(OVERSAMPLE)
comptime MAX_TILT_DEG: Float64 = 40.0
comptime MIN_SWEEP_PX: Float64 = 2.0
comptime MIN_ROWS: Int = 20
comptime MAX_SAGITTA_PX: Float64 = 0.5
comptime MAX_ROW_SCATTER_PX: Float64 = 1.0
comptime MIN_SNR: Float64 = 10.0
comptime LOW_SNR: Float64 = 25.0
comptime SPAN_LSF_WIDTHS: Float64 = 20.0
comptime MIN_SPAN_LSF_WIDTHS: Float64 = 6.0
comptime MIN_SPAN_PX: Float64 = 8.0
comptime MTF_MAX_FREQ: Float64 = 1.0
comptime _ITERATIONS: Int = 4


@always_inline
def mtf50_to_lp_per_mm(mtf50_cyc_per_px: Float64, um_per_px: Float64) -> Float64:
    return 1000.0 * mtf50_cyc_per_px / um_per_px


@always_inline
def _hamming(x: Float64, half: Float64) -> Float64:
    if abs(x) > half:
        return 0.0
    return 0.54 + 0.46 * cos(pi * x / half)


@always_inline
def _psi(u: Float64) -> Float64:
    return u * ndtr(u) + exp(-0.5 * u * u) / sqrt(2.0 * pi)


@always_inline
def _np_sinc(x: Float64) -> Float64:
    if abs(x) < 1e-12:
        return 1.0
    var pix = pi * x
    return sin(pix) / pix


@always_inline
def lsf_model(x: Float64, sigma: Float64, c: Float64, s: Float64) -> Float64:
    """Unit-area Gaussian(sigma) convolved with boxes of width c and s."""
    var sg = max(sigma, 1e-6)
    if s < 1e-4:
        return (ndtr((x + c * 0.5) / sg) - ndtr((x - c * 0.5) / sg)) / c
    var hp = (c + s) * 0.5
    var hm = (c - s) * 0.5
    return (sg / (c * s)) * (
        _psi((x + hp) / sg)
        - _psi((x + hm) / sg)
        - _psi((x - hm) / sg)
        + _psi((x - hp) / sg)
    )


struct EdgeMTFResult(Copyable, Movable):
    var angle_deg: Float64
    var orientation: String
    var polarity: Int
    var edge_x: Float64
    var edge_y: Float64
    var freq_cyc_per_px: List[Float64]
    var mtf_value: List[Float64]
    var mtf50_cyc_per_px: Float64
    var psf_sigma_px: Float64
    var lsf_sigma_px: Float64
    var edge_contrast: Float64
    var dark_level: Float64
    var bright_level: Float64
    var noise_sigma: Float64
    var snr: Float64
    var n_rows: Int
    var span_px: Float64
    var esf_x_px: List[Float64]
    var esf: List[Float64]
    var lsf_x_px: List[Float64]
    var lsf: List[Float64]
    var warnings: List[String]

    def __init__(
        out self,
        angle_deg: Float64,
        var orientation: String,
        polarity: Int,
        edge_x: Float64,
        edge_y: Float64,
        var freq_cyc_per_px: List[Float64],
        var mtf_value: List[Float64],
        mtf50_cyc_per_px: Float64,
        psf_sigma_px: Float64,
        lsf_sigma_px: Float64,
        edge_contrast: Float64,
        dark_level: Float64,
        bright_level: Float64,
        noise_sigma: Float64,
        snr: Float64,
        n_rows: Int,
        span_px: Float64,
        var esf_x_px: List[Float64],
        var esf: List[Float64],
        var lsf_x_px: List[Float64],
        var lsf: List[Float64],
        var warnings: List[String],
    ):
        self.angle_deg = angle_deg
        self.orientation = orientation^
        self.polarity = polarity
        self.edge_x = edge_x
        self.edge_y = edge_y
        self.freq_cyc_per_px = freq_cyc_per_px^
        self.mtf_value = mtf_value^
        self.mtf50_cyc_per_px = mtf50_cyc_per_px
        self.psf_sigma_px = psf_sigma_px
        self.lsf_sigma_px = lsf_sigma_px
        self.edge_contrast = edge_contrast
        self.dark_level = dark_level
        self.bright_level = bright_level
        self.noise_sigma = noise_sigma
        self.snr = snr
        self.n_rows = n_rows
        self.span_px = span_px
        self.esf_x_px = esf_x_px^
        self.esf = esf^
        self.lsf_x_px = lsf_x_px^
        self.lsf = lsf^
        self.warnings = warnings^


def _line_fit(y: List[Float64], x: List[Float64]) raises -> Tuple[Float64, Float64, List[Bool]]:
    """Least-squares line x = a + b*y with 3-sigma MAD outlier rejection."""
    var n = len(y)
    var keep = List[Bool](length=n, fill=True)
    for _ in range(3):
        var yk = List[Float64]()
        var xk = List[Float64]()
        for i in range(n):
            if keep[i]:
                yk.append(y[i])
                xk.append(x[i])
        var coef = polyfit_1d(yk, xk, 1)
        var b = coef[0]
        var a = coef[1]
        var rk = List[Float64](capacity=len(yk))
        for i in range(n):
            if keep[i]:
                rk.append(x[i] - (a + b * y[i]))
        var mad = mad_sigma_f64(rk)
        var thr = max(3.0 * mad, 0.5)
        var new_keep = List[Bool](length=n, fill=False)
        var n_new = 0
        var same = True
        for i in range(n):
            var r = x[i] - (a + b * y[i])
            var ok = abs(r) <= thr
            new_keep[i] = ok
            if ok:
                n_new += 1
            if ok != keep[i]:
                same = False
        if n_new < 3 or same:
            break
        keep = new_keep^
    var yk = List[Float64]()
    var xk = List[Float64]()
    for i in range(n):
        if keep[i]:
            yk.append(y[i])
            xk.append(x[i])
    var coef = polyfit_1d(yk, xk, 1)
    return (coef[1], coef[0], keep^)


def _row_centroids(
    d: Image2D[DType.float64],
    a: Float64,
    b: Float64,
    hw: Float64,
) -> Tuple[List[Float64], List[Float64], List[Float64]]:
    var ys = List[Float64]()
    var xs = List[Float64]()
    var steps = List[Float64]()
    for y in range(d.height):
        var xc = a + b * Float64(y)
        var lo = Int(ceil(xc - hw))
        var hi = Int(floor(xc + hw))
        if lo < 1 or hi > d.width - 2:
            continue
        var tot: Float64 = 0.0
        var xtot: Float64 = 0.0
        var stot: Float64 = 0.0
        for x in range(lo, hi + 1):
            var dv = d.get(y, x)
            var seg = dv * _hamming(Float64(x) - xc, hw)
            tot += seg
            xtot += Float64(x) * seg
            stot += dv
        if tot <= 0.0:
            continue
        ys.append(Float64(y))
        xs.append(xtot / tot)
        steps.append(stot)
    return (ys^, xs^, steps^)


def _build_esf(
    dist: List[Float64],
    val: List[Float64],
    half: Float64,
) -> Tuple[List[Float64], List[Float64], Bool]:
    var nb = Int(floor(half / BIN_PX))
    if nb < 1:
        return (List[Float64](), List[Float64](), False)
    var n_bins = 2 * nb
    var edge0 = -Float64(nb) * BIN_PX
    var edge_end = Float64(nb) * BIN_PX
    var centres = List[Float64](length=n_bins, fill=0.0)
    for k in range(n_bins):
        centres[k] = edge0 + (Float64(k) + 0.5) * BIN_PX

    var cnt = List[Int](length=n_bins, fill=0)
    var sv = List[Float64](length=n_bins, fill=0.0)
    var sd = List[Float64](length=n_bins, fill=0.0)

    for i in range(len(dist)):
        var di = dist[i]
        if di >= edge0 and di < edge_end:
            var idx = Int(floor((di - edge0) / BIN_PX))
            if idx >= 0 and idx < n_bins:
                cnt[idx] += 1
                sv[idx] += val[i]
                sd[idx] += di

    for k in range(n_bins):
        if cnt[k] == 0:
            return (centres^, List[Float64](), False)

    var mean_d = List[Float64](length=n_bins, fill=0.0)
    var mean_v = List[Float64](length=n_bins, fill=0.0)
    for k in range(n_bins):
        var inv_c = 1.0 / Float64(cnt[k])
        mean_d[k] = sd[k] * inv_c
        mean_v[k] = sv[k] * inv_c

    var esf = List[Float64](length=n_bins, fill=0.0)
    for k in range(n_bins):
        esf[k] = interp_1d(centres[k], mean_d, mean_v)
    return (centres^, esf^, True)


def _fit_sigma_lm(
    x: List[Float64],
    lsf: List[Float64],
    c: Float64,
    s: Float64,
    guess: Float64,
) raises -> Tuple[Float64, Float64]:
    """Bounded Levenberg-Marquardt fit of amp * lsf_model(x - x0, sqrt(sg^2 + extra), c, s) + base."""
    var n = len(x)
    if n < 4:
        raise Error("no usable edge peak in the line spread function")
    var extra = 2.0 * BIN_PX * BIN_PX / 12.0
    var lsf_sum: Float64 = 0.0
    var x_sum: Float64 = 0.0
    for i in range(n):
        lsf_sum += lsf[i]
        x_sum += x[i] * lsf[i]
    if not isfinite(lsf_sum) or lsf_sum <= 0.0:
        raise Error("no usable edge peak in the line spread function")
    var x0g = x_sum / lsf_sum
    if not isfinite(x0g):
        raise Error("no usable edge peak in the line spread function")
    var sg0 = min(max(guess if isfinite(guess) else 0.5, 0.3), 99.0)
    var amp0 = max(lsf_sum * BIN_PX, 1e-9)
    var q: Array[Float64, 4] = [amp0, x0g, sg0, 0.0]
    var lo: Array[Float64, 4] = [0.0, x0g - 3.0, 0.0, -1e30]
    var hi: Array[Float64, 4] = [1e30, x0g + 3.0, 100.0, 1e30]

    def eval_cost(
        qv: Array[Float64, 4],
        xv: List[Float64],
        yv: List[Float64],
        cv: Float64,
        sv: Float64,
        ex: Float64,
    ) -> Float64:
        var eff = sqrt(qv[2] * qv[2] + ex)
        var cost: Float64 = 0.0
        for i in range(len(xv)):
            var r = qv[0] * lsf_model(xv[i] - qv[1], eff, cv, sv) + qv[3] - yv[i]
            cost += r * r
        return cost

    var lam = 1e-3
    var cur_cost = eval_cost(q, x, lsf, c, s, extra)
    var eps_fd: Array[Float64, 4] = [1e-6, 1e-6, 1e-6, 1e-6]

    for _ in range(80):
        var JtJ = List[Float64](length=16, fill=0.0)
        var Jtr = List[Float64](length=4, fill=0.0)
        var eff = sqrt(q[2] * q[2] + extra)
        for i in range(n):
            var xi = x[i]
            var f0 = q[0] * lsf_model(xi - q[1], eff, c, s) + q[3]
            var ri = f0 - lsf[i]
            var jrow = Array[Float64, 4](fill=0.0)
            for p in range(4):
                var qp = q.copy()
                qp[p] += eps_fd[p]
                var eff_p = sqrt(qp[2] * qp[2] + extra)
                var fp = qp[0] * lsf_model(xi - qp[1], eff_p, c, s) + qp[3]
                jrow[p] = (fp - f0) / eps_fd[p]
            for r in range(4):
                Jtr[r] += jrow[r] * ri
                for col in range(4):
                    JtJ[r * 4 + col] += jrow[r] * jrow[col]
        var A = JtJ.copy()
        var rhs = List[Float64](length=4, fill=0.0)
        for k in range(4):
            A[k * 4 + k] += lam * max(A[k * 4 + k], 1.0)
            rhs[k] = -Jtr[k]
        try:
            var step = solve_dense(4, A, rhs)
            var cand = q.copy()
            var max_step: Float64 = 0.0
            for k in range(4):
                cand[k] = min(max(q[k] + step[k], lo[k]), hi[k])
                max_step = max(max_step, abs(cand[k] - q[k]))
            var next_cost = eval_cost(cand, x, lsf, c, s, extra)
            if next_cost < cur_cost:
                q = cand^
                cur_cost = next_cost
                lam = max(lam * 0.3, 1e-12)
                if max_step < 1e-8:
                    break
            else:
                lam = min(lam * 5.0, 1e10)
        except:
            lam = min(lam * 10.0, 1e10)
    return (q[2], q[1])


def measure_edge(
    img: Image2D[DType.float64],
    saturation: Optional[Float64] = None,
    lower_limit: Optional[Float64] = None,
) raises -> EdgeMTFResult:
    """Measure ESF, LSF, MTF, MTF50 and Gaussian optical blur from one straight edge."""
    var warnings = List[String]()
    var clip_frac: Float64 = 0.0
    if not saturation:
        warnings.append(String("float image without a saturation level: clipping was not checked"))
    else:
        var hi_lim = saturation.value()
        var n_hi = 0
        for i in range(img.size()):
            if img.data[i] >= hi_lim:
                n_hi += 1
        clip_frac = Float64(n_hi) / Float64(max(img.size(), 1))
    if lower_limit:
        var lo_lim = lower_limit.value()
        var n_lo = 0
        for i in range(img.size()):
            if img.data[i] <= lo_lim:
                n_lo += 1
        clip_frac = max(clip_frac, Float64(n_lo) / Float64(max(img.size(), 1)))
    if clip_frac > 0.001:
        raise Error("the edge is clipped: >0.1% of ROI pixels are at the sensor limit")
    if min(img.height, img.width) < 16:
        raise Error("ROI is too small; needs at least 16 px each way")

    # Orientation
    var gx: Float64 = 0.0
    var gy: Float64 = 0.0
    for y in range(img.height):
        for x in range(img.width - 1):
            gx += abs(img.get(y, x + 1) - img.get(y, x))
    for y in range(img.height - 1):
        for x in range(img.width):
            gy += abs(img.get(y + 1, x) - img.get(y, x))
    var transposed = gy > gx
    var h = img.width if transposed else img.height
    var w = img.height if transposed else img.width
    var a = Image2D[DType.float64](h, w)
    for y in range(h):
        for x in range(w):
            a.set(y, x, img.get(x, y) if transposed else img.get(y, x))

    # Central horizontal derivative and polarity
    var d = Image2D[DType.float64](h, w, 0.0)
    var d_vals = List[Float64](capacity=h * w)
    var max_abs_a: Float64 = 0.0
    var step_sum: Float64 = 0.0
    for y in range(h):
        var left2 = 0.5 * (a.get(y, 0) + a.get(y, 1))
        var right2 = 0.5 * (a.get(y, w - 2) + a.get(y, w - 1))
        step_sum += right2 - left2
        for x in range(w):
            max_abs_a = max(max_abs_a, abs(a.get(y, x)))
            var dv = 0.5 * (a.get(y, x + 1) - a.get(y, x - 1)) if (x > 0 and x < w - 1) else 0.0
            d.set(y, x, dv)
            d_vals.append(dv)
    var noise0 = mad_sigma_f64(d_vals) * sqrt(2.0)
    var step = step_sum / Float64(h)
    if abs(step) <= 1e-9 * max(1.0, max_abs_a) or abs(step) < 3.0 * noise0:
        raise Error("no edge: the ROI has no intensity step that stands out of the noise")
    var pol = 1.0 if step > 0.0 else -1.0
    for i in range(d.size()):
        d.data[i] *= pol

    # Coarse 5-tap smoothed derivative peak per row
    var peaks = List[Float64](length=h, fill=-1e300)
    var xa_all = List[Float64](length=h, fill=0.0)
    for y in range(h):
        var best_v = -1e300
        var best_x = 3
        for x in range(3, w - 3):
            var s5 = 0.2 * (d.get(y, x - 2) + d.get(y, x - 1) + d.get(y, x) + d.get(y, x + 1) + d.get(y, x + 2))
            if s5 > best_v:
                best_v = s5
                best_x = x
        peaks[y] = best_v
        xa_all[y] = Float64(best_x)
    var p90 = percentile_f64(peaks, 90.0)
    var y_has = List[Float64]()
    var x_has = List[Float64]()
    for y in range(h):
        if peaks[y] > 0.3 * p90:
            y_has.append(Float64(y))
            x_has.append(xa_all[y])
    if len(y_has) < MIN_ROWS:
        raise Error("the edge is too short")
    var fit0 = _line_fit(y_has, x_has)
    var la = fit0[0]
    var lb = fit0[1]
    var keep0 = fit0[2].copy()
    var n_keep0 = 0
    for i in range(len(keep0)):
        if keep0[i]:
            n_keep0 += 1
    if n_keep0 < MIN_ROWS:
        raise Error("the edge is too short")

    # Iterative Hamming-windowed centroid refinement
    var hw: Float64 = 8.0
    var ys = List[Float64]()
    var xs = List[Float64]()
    for _ in range(_ITERATIONS):
        var rc = _row_centroids(d, la, lb, hw)
        var r_ys = rc[0].copy()
        var r_xs = rc[1].copy()
        var r_st = rc[2].copy()
        if len(r_ys) >= MIN_ROWS:
            var med_st = median_f64(r_st)
            var fy = List[Float64]()
            var fx = List[Float64]()
            for i in range(len(r_ys)):
                if r_st[i] > 0.5 * med_st:
                    fy.append(r_ys[i])
                    fx.append(r_xs[i])
            r_ys = fy^
            r_xs = fx^
        if len(r_ys) < MIN_ROWS:
            raise Error("the edge is too short or too close to the ROI border")
        var lf = _line_fit(r_ys, r_xs)
        la = lf[0]
        lb = lf[1]
        var keep = lf[2].copy()
        ys = List[Float64]()
        xs = List[Float64]()
        for i in range(len(r_ys)):
            if keep[i]:
                ys.append(r_ys[i])
                xs.append(r_xs[i])

        var theta_it = atan(lb)
        var cth_it = cos(theta_it)
        var min_side = 1e300
        var dist_it = List[Float64](capacity=len(ys) * w)
        var val_it = List[Float64](capacity=len(ys) * w)
        for i in range(len(ys)):
            var yi = Int(ys[i])
            var xei = la + lb * ys[i]
            min_side = min(min_side, min(xei, Float64(w - 1) - xei))
            for x in range(w):
                dist_it.append(pol * (Float64(x) - xei) * cth_it)
                val_it.append(a.get(yi, x))
        var avail_it = min_side * cth_it
        if avail_it < BIN_PX:
            break
        var esf_res = _build_esf(dist_it, val_it, min(avail_it, 24.0))
        if not esf_res[2]:
            break
        var esf0 = esf_res[1].copy()
        var m_lsf = len(esf0) - 1
        var tot: Float64 = 0.0
        var xtot: Float64 = 0.0
        for k in range(m_lsf):
            var lv = esf0[k + 1] - esf0[k]
            tot += lv
            xtot += Float64(k) * BIN_PX * lv
        if tot <= 0.0:
            break
        var mu = xtot / tot
        var vnum: Float64 = 0.0
        var vden: Float64 = 0.0
        for k in range(m_lsf):
            var xk = Float64(k) * BIN_PX
            if abs(xk - mu) <= 8.0:
                var lv = esf0[k + 1] - esf0[k]
                vnum += (xk - mu) * (xk - mu) * lv
                vden += lv
        if not isfinite(vden) or vden <= 0.0:
            break
        var raw_var = vnum / vden
        var variance = max(raw_var, 0.1) if isfinite(raw_var) else 0.1
        hw = min(max(3.0 * sqrt(variance) / cth_it + 2.0, 4.0), 0.45 * Float64(w))

    # Straightness & tilt checks
    var cq = polyfit_1d(ys, xs, 2)
    var y_min = ys[0]
    var y_max = ys[0]
    for i in range(1, len(ys)):
        y_min = min(y_min, ys[i])
        y_max = max(y_max, ys[i])
    var ym = 0.5 * (y_max + y_min)
    var half_len = 0.5 * (y_max - y_min)
    var rss_q: Float64 = 0.0
    var t2_vals = List[Float64](length=len(ys), fill=0.0)
    var t2_mean: Float64 = 0.0
    for i in range(len(ys)):
        var pred = (cq[0] * ys[i] + cq[1]) * ys[i] + cq[2]
        var qres = xs[i] - pred
        rss_q += qres * qres
        var ti = (ys[i] - ym) / max(half_len, 1.0)
        t2_vals[i] = ti * ti
        t2_mean += ti * ti
    t2_mean /= Float64(len(ys))
    var scatter = sqrt(rss_q / Float64(len(ys)))
    var sag = abs(cq[0]) * half_len * half_len
    var t2_var: Float64 = 0.0
    for i in range(len(ys)):
        var dt = t2_vals[i] - t2_mean
        t2_var += dt * dt
    var se_c = scatter / max(sqrt(t2_var), 1e-9)
    if sag > MAX_SAGITTA_PX and sag > 4.0 * se_c:
        raise Error("the edge is curved beyond MAX_SAGITTA_PX")
    if scatter > MAX_ROW_SCATTER_PX:
        raise Error("the edge is too noisy or ragged")

    var n_rows = len(ys)
    var theta = atan(lb)
    var tilt_deg = abs(theta * 180.0 / pi)
    if tilt_deg > MAX_TILT_DEG:
        raise Error("edge tilt exceeds MAX_TILT_DEG (40 deg)")
    var sweep = Float64(n_rows) * abs(lb)
    if sweep < MIN_SWEEP_PX:
        raise Error("edge is too close to vertical/horizontal for 4x super-sampling")

    var cth = cos(theta)
    var sth = abs(sin(theta))
    var min_side = 1e300
    var dist = List[Float64](capacity=n_rows * w)
    var val = List[Float64](capacity=n_rows * w)
    for i in range(n_rows):
        var yi = Int(ys[i])
        var xei = la + lb * ys[i]
        min_side = min(min_side, min(xei, Float64(w - 1) - xei))
        for x in range(w):
            dist.append(pol * (Float64(x) - xei) * cth)
            val.append(a.get(yi, x))
    var avail = min_side * cth

    def run_pipeline(
        half_span: Float64,
        dist_v: List[Float64],
        val_v: List[Float64],
        c_v: Float64,
        s_v: Float64,
    ) raises -> Tuple[List[Float64], List[Float64], List[Float64], List[Float64], Float64, Float64]:
        var res = _build_esf(dist_v, val_v, half_span)
        if not res[2]:
            raise Error("empty 1/4-px ESF bins: tilt is too close to a small-integer slope")
        var centres = res[0].copy()
        var esf = res[1].copy()
        var m = len(esf) - 1
        var lx = List[Float64](length=m, fill=0.0)
        var lsf = List[Float64](length=m, fill=0.0)
        var tot: Float64 = 0.0
        var xtot: Float64 = 0.0
        for k in range(m):
            lx[k] = centres[k] + 0.5 * BIN_PX
            lsf[k] = (esf[k + 1] - esf[k]) / BIN_PX
            tot += lsf[k]
            xtot += lx[k] * lsf[k]
        if tot <= 0.0:
            raise Error("no edge: ESF does not rise")
        var mu = xtot / tot
        var core_lim = max(6.0, half_span / 3.0)
        var core_x = List[Float64]()
        var core_y = List[Float64]()
        var vnum: Float64 = 0.0
        var vden: Float64 = 0.0
        for k in range(m):
            if abs(lx[k] - mu) <= core_lim:
                core_x.append(lx[k])
                core_y.append(lsf[k])
                vnum += (lx[k] - mu) * (lx[k] - mu) * lsf[k]
                vden += lsf[k]
        if len(core_x) < 4 or not isfinite(vden) or vden <= 0.0:
            raise Error("no usable edge peak in the line spread function")
        var raw_var = vnum / vden
        var variance = max(raw_var, BIN_PX * BIN_PX) if isfinite(raw_var) else BIN_PX * BIN_PX
        var fitted = _fit_sigma_lm(core_x, core_y, c_v, s_v, sqrt(variance))
        return (centres^, esf^, lx^, lsf^, fitted[0], fitted[1])

    var first = min(avail, 24.0)
    if first < MIN_SPAN_PX:
        raise Error("the edge is too close to the ROI border")
    var p1 = run_pipeline(first, dist, val, cth, sth)
    var sig = p1[4]
    var width = sqrt(sig * sig + 1.0 / 12.0)
    var need_min = max(MIN_SPAN_PX, MIN_SPAN_LSF_WIDTHS * width)
    if avail < need_min:
        raise Error("the edge is too close to the ROI border for its blur (needs 6 LSF widths)")
    var half = min(avail, max(MIN_SPAN_PX, SPAN_LSF_WIDTHS * width))
    if half < SPAN_LSF_WIDTHS * width:
        warnings.append(String("ESF span limited by the ROI; LSF window may slightly raise MTF50"))
    var p2 = run_pipeline(half, dist, val, cth, sth)
    var centres = p2[0].copy()
    var esf = p2[1].copy()
    var lx = p2[2].copy()
    var lsf = p2[3].copy()
    sig = p2[4]
    var x0 = p2[5]
    width = sqrt(sig * sig + 1.0 / 12.0)

    # Windowed LSF -> FFT -> MTF
    var n_lsf = len(lsf)
    var npad = 8192
    while npad < n_lsf:
        npad <<= 1
    var wlsf = List[Float64](length=n_lsf, fill=0.0)
    for k in range(n_lsf):
        wlsf[k] = lsf[k] * _hamming(lx[k] - x0, half)
    var spec = rfft_magnitude(wlsf, npad)
    var df = 1.0 / (Float64(npad) * BIN_PX)
    var freq = List[Float64]()
    var mtf = List[Float64]()
    var s0 = spec[0]
    if not isfinite(s0) or s0 <= 0.0:
        raise Error("degenerate MTF DC component")
    for k in range(len(spec)):
        var f = Float64(k) * df
        if f > MTF_MAX_FREQ + 1e-12:
            break
        var sc = _np_sinc(f * BIN_PX)
        freq.append(f)
        mtf.append((spec[k] / s0) / (sc * sc))

    var mtf50 = nan[DType.float64]()
    var found50 = False
    for k in range(1, len(mtf)):
        if mtf[k] < 0.5:
            mtf50 = freq[k - 1] + (mtf[k - 1] - 0.5) * (freq[k] - freq[k - 1]) / (mtf[k - 1] - mtf[k])
            found50 = True
            break
    if not found50:
        warnings.append(String("MTF stays above 0.5 up to 1.0 cycle/pixel; MTF50 is not defined"))

    # Plateau levels and robust noise
    var plateau = 3.0 * width + 1.0
    var lo_vals = List[Float64]()
    var hi_vals = List[Float64]()
    for k in range(len(centres)):
        if centres[k] < x0 - plateau:
            lo_vals.append(esf[k])
        elif centres[k] > x0 + plateau:
            hi_vals.append(esf[k])
    var dark = median_f64(lo_vals) if len(lo_vals) > 0 else esf[0]
    var bright = median_f64(hi_vals) if len(hi_vals) > 0 else esf[len(esf) - 1]
    var contrast = bright - dark

    var resid = List[Float64]()
    for i in range(len(dist)):
        if abs(dist[i] - x0) > plateau and abs(dist[i]) < half:
            resid.append(val[i] - interp_1d(dist[i], centres, esf))
    var noise = mad_sigma_f64(resid) if len(resid) > 0 else 0.0
    var snr = (contrast / noise) if noise > 0.0 else inf[DType.float64]()
    if contrast <= 0.0 or snr < MIN_SNR:
        raise Error("the edge is too noisy (SNR below MIN_SNR)")
    if snr < LOW_SNR:
        warnings.append(String("low contrast/noise: MTF values above ~0.5 cycle/pixel are noise-dominated"))

    var yc = median_f64(ys)
    var xcen = la + lb * yc
    var ex = yc if transposed else xcen
    var ey = xcen if transposed else yc
    var orient = String("horizontal") if transposed else String("vertical")
    return EdgeMTFResult(
        theta * 180.0 / pi, orient^, Int(pol), ex, ey, freq^, mtf^, mtf50, sig, width,
        contrast, dark, bright, noise, snr, n_rows, half, centres^, esf^, lx^, lsf^, warnings^,
    )
