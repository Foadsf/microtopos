"""Shared numerical primitives: dense linear solver, OLS, inverse, sorting/medians, and radix-2 RFFT."""

from std.collections import List
from std.math import abs, cos, erf, floor, pi, sin, sqrt


@always_inline
def ndtr(x: Float64) -> Float64:
    """Standard normal CDF Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))."""
    return 0.5 * (1.0 + erf(x * 0.7071067811865475))


def _sort_f64_inplace(mut a: List[Float64]):
    """In-place heapsort for O(n log n) worst-case deterministic sorting."""
    var n = len(a)
    if n <= 1:
        return

    def sift_down(mut arr: List[Float64], start: Int, end: Int):
        var root = start
        while 2 * root + 1 <= end:
            var child = 2 * root + 1
            var swap_idx = root
            if arr[swap_idx] < arr[child]:
                swap_idx = child
            if child + 1 <= end and arr[swap_idx] < arr[child + 1]:
                swap_idx = child + 1
            if swap_idx == root:
                return
            var tmp = arr[root]
            arr[root] = arr[swap_idx]
            arr[swap_idx] = tmp
            root = swap_idx

    for start in range((n - 2) // 2, -1, -1):
        sift_down(a, start, n - 1)
    for end in range(n - 1, 0, -1):
        var tmp = a[end]
        a[end] = a[0]
        a[0] = tmp
        sift_down(a, 0, end - 1)


def median_f64(values: List[Float64]) raises -> Float64:
    """Exact median of finite Float64 values (matches np.median)."""
    var n = len(values)
    if n == 0:
        raise Error("median of empty sequence")
    var s = values.copy()
    _sort_f64_inplace(s)
    var mid = n // 2
    if (n & 1) == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def percentile_f64(values: List[Float64], pct: Float64) raises -> Float64:
    """Linear-interpolated percentile in [0, 100] (matches np.percentile)."""
    var n = len(values)
    if n == 0:
        raise Error("percentile of empty sequence")
    var s = values.copy()
    _sort_f64_inplace(s)
    if n == 1:
        return s[0]
    var pos = min(max(pct, 0.0), 100.0) * 0.01 * Float64(n - 1)
    var lo = Int(floor(pos))
    var hi = min(lo + 1, n - 1)
    var frac = pos - Float64(lo)
    return s[lo] * (1.0 - frac) + s[hi] * frac


def mad_sigma_f64(values: List[Float64]) raises -> Float64:
    """Robust Gaussian sigma estimate 1.4826 * median(|x - median(x)|)."""
    var med = median_f64(values)
    var dev = List[Float64](capacity=len(values))
    for i in range(len(values)):
        dev.append(abs(values[i] - med))
    return 1.4826 * median_f64(dev)


def solve_dense(n: Int, A_in: List[Float64], b_in: List[Float64]) raises -> List[Float64]:
    """Solve n x n linear system A x = b via Gaussian elimination with partial pivoting."""
    if n <= 0 or len(A_in) != n * n or len(b_in) != n:
        raise Error("solve_dense: invalid matrix/vector dimensions")
    var A = A_in.copy()
    var b = b_in.copy()
    for col in range(n):
        var piv = col
        var best = abs(A[col * n + col])
        for row in range(col + 1, n):
            var v = abs(A[row * n + col])
            if v > best:
                best = v
                piv = row
        if best < 1e-15:
            raise Error("singular matrix in solve_dense")
        if piv != col:
            for k in range(col, n):
                var tmp = A[col * n + k]
                A[col * n + k] = A[piv * n + k]
                A[piv * n + k] = tmp
            var tb = b[col]
            b[col] = b[piv]
            b[piv] = tb
        var diag = A[col * n + col]
        for row in range(col + 1, n):
            var factor = A[row * n + col] / diag
            for k in range(col + 1, n):
                A[row * n + k] -= factor * A[col * n + k]
            b[row] -= factor * b[col]
    var x = List[Float64](length=n, fill=0.0)
    for row in range(n - 1, -1, -1):
        var s = b[row]
        for k in range(row + 1, n):
            s -= A[row * n + k] * x[k]
        x[row] = s / A[row * n + row]
    return x^


def invert_dense(n: Int, A_in: List[Float64]) raises -> List[Float64]:
    """Gauss-Jordan inverse of an n x n dense matrix."""
    if n <= 0 or len(A_in) != n * n:
        raise Error("invert_dense: invalid matrix dimensions")
    var A = A_in.copy()
    var inv = List[Float64](length=n * n, fill=0.0)
    for i in range(n):
        inv[i * n + i] = 1.0
    for col in range(n):
        var piv = col
        var best = abs(A[col * n + col])
        for row in range(col + 1, n):
            var v = abs(A[row * n + col])
            if v > best:
                best = v
                piv = row
        if best < 1e-15:
            raise Error("singular matrix in invert_dense")
        if piv != col:
            for k in range(n):
                var ta = A[col * n + k]
                A[col * n + k] = A[piv * n + k]
                A[piv * n + k] = ta
                var ti = inv[col * n + k]
                inv[col * n + k] = inv[piv * n + k]
                inv[piv * n + k] = ti
        var inv_diag = 1.0 / A[col * n + col]
        for k in range(n):
            A[col * n + k] *= inv_diag
            inv[col * n + k] *= inv_diag
        for row in range(n):
            if row == col:
                continue
            var f = A[row * n + col]
            for k in range(n):
                A[row * n + k] -= f * A[col * n + k]
                inv[row * n + k] -= f * inv[col * n + k]
    return inv^


def polyfit_1d(x: List[Float64], y: List[Float64], deg: Int) raises -> List[Float64]:
    """Least-squares polynomial fit returning coefficients [c_deg, ..., c_0] (matches np.polyfit)."""
    var m = deg + 1
    var n = len(x)
    if deg < 0 or n != len(y) or n < m:
        raise Error("insufficient or mismatched points for polynomial fit")
    var AtA = List[Float64](length=m * m, fill=0.0)
    var Aty = List[Float64](length=m, fill=0.0)
    var row = List[Float64](length=m, fill=0.0)
    for i in range(n):
        var xp = 1.0
        for p in range(deg, -1, -1):
            row[p] = xp
            xp *= x[i]
        var yi = y[i]
        for r in range(m):
            Aty[r] += row[r] * yi
            for c in range(m):
                AtA[r * m + c] += row[r] * row[c]
    return solve_dense(m, AtA, Aty)


def interp_1d(x_query: Float64, xp: List[Float64], fp: List[Float64]) -> Float64:
    """Piecewise-linear interpolation on ascending xp (matches np.interp clamping at endpoints)."""
    var n = len(xp)
    if n == 0:
        return 0.0
    if x_query <= xp[0]:
        return fp[0]
    if x_query >= xp[n - 1]:
        return fp[n - 1]
    var lo = 0
    var hi = n - 1
    while hi - lo > 1:
        var mid = (lo + hi) >> 1
        if xp[mid] <= x_query:
            lo = mid
        else:
            hi = mid
    var dx = xp[hi] - xp[lo]
    if dx <= 0.0:
        return fp[lo]
    var t = (x_query - xp[lo]) / dx
    return fp[lo] + t * (fp[hi] - fp[lo])


def rfft_magnitude(signal: List[Float64], npad: Int) raises -> List[Float64]:
    """Magnitude spectrum |RFFT(signal, npad)| for power-of-two npad via iterative radix-2 Cooley-Tukey."""
    if npad <= 0 or (npad & (npad - 1)) != 0:
        raise Error("npad must be a positive power of two")
    var re = List[Float64](length=npad, fill=0.0)
    var im = List[Float64](length=npad, fill=0.0)
    var copy_n = min(len(signal), npad)
    for i in range(copy_n):
        re[i] = signal[i]

    # Bit-reversal permutation
    var j = 0
    for i in range(1, npad):
        var bit = npad >> 1
        while (j & bit) != 0:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            var tr = re[i]
            re[i] = re[j]
            re[j] = tr

    # Butterfly stages
    var length = 2
    while length <= npad:
        var half = length >> 1
        var ang = -2.0 * pi / Float64(length)
        var wlen_re = cos(ang)
        var wlen_im = sin(ang)
        var i = 0
        while i < npad:
            var w_re = 1.0
            var w_im = 0.0
            for k in range(half):
                var u_re = re[i + k]
                var u_im = im[i + k]
                var v_re = re[i + k + half] * w_re - im[i + k + half] * w_im
                var v_im = re[i + k + half] * w_im + im[i + k + half] * w_re
                re[i + k] = u_re + v_re
                im[i + k] = u_im + v_im
                re[i + k + half] = u_re - v_re
                im[i + k + half] = u_im - v_im
                var nw_re = w_re * wlen_re - w_im * wlen_im
                w_im = w_re * wlen_im + w_im * wlen_re
                w_re = nw_re
            i += length
        length <<= 1

    var n_freq = npad // 2 + 1
    var mag = List[Float64](length=n_freq, fill=0.0)
    for k in range(n_freq):
        mag[k] = sqrt(re[k] * re[k] + im[k] * im[k])
    return mag^
