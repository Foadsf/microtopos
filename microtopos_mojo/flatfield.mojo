"""Estimated flat field from a panned specimen via degree-4 pairwise log-ratio normal equations."""

from std.collections import List
from std.math import abs, exp, hypot, sqrt
from .image import Image2D

comptime SATURATED_LUMA: Float32 = 250.0
comptime BLACK_FLOOR: Float32 = 4.0
comptime POLY_TERMS: Int = 14  # 1 <= i + j <= 4
comptime MIN_PAIR_OVERLAP: Float64 = 0.2
comptime MIN_PAIRS: Int = 20
comptime MIN_TRAVEL_FIELDS: Float64 = 2.0
comptime MIN_ISOTROPY: Float64 = 0.3


@always_inline
def _poly4_terms(x: Float64, y: Float64) -> Array[Float64, POLY_TERMS]:
    """Evaluates x^i * y^j for 1 <= i + j <= 4 in exact _exponents(4) order."""
    var x2 = x * x
    var x3 = x2 * x
    var x4 = x3 * x
    var y2 = y * y
    var y3 = y2 * y
    var y4 = y3 * y
    var t = Array[Float64, POLY_TERMS](fill=0.0)
    # degree 1
    t[0] = x; t[1] = y
    # degree 2
    t[2] = x2; t[3] = x * y; t[4] = y2
    # degree 3
    t[5] = x3; t[6] = x2 * y; t[7] = x * y2; t[8] = y3
    # degree 4
    t[9] = x4; t[10] = x3 * y; t[11] = x2 * y2; t[12] = x * y3; t[13] = y4
    return t^


def solve_linear_14(
    N: Array[Float64, POLY_TERMS * POLY_TERMS],
    b: Array[Float64, POLY_TERMS],
) raises -> Array[Float64, POLY_TERMS]:
    """Solve 14x14 linear system N * c = b via Gaussian elimination with partial pivoting."""
    var A = Array[Float64, POLY_TERMS * POLY_TERMS](fill=0.0)
    var rhs = Array[Float64, POLY_TERMS](fill=0.0)
    for i in range(POLY_TERMS * POLY_TERMS):
        A[i] = N[i]
    for i in range(POLY_TERMS):
        rhs[i] = b[i]

    for col in range(POLY_TERMS):
        var piv = col
        var best = abs(A[col * POLY_TERMS + col])
        for row in range(col + 1, POLY_TERMS):
            var v = abs(A[row * POLY_TERMS + col])
            if v > best:
                best = v
                piv = row
        if best < 1e-14:
            raise Error("singular flat-field normal equations")
        if piv != col:
            for k in range(col, POLY_TERMS):
                var tmp = A[col * POLY_TERMS + k]
                A[col * POLY_TERMS + k] = A[piv * POLY_TERMS + k]
                A[piv * POLY_TERMS + k] = tmp
            var tr = rhs[col]
            rhs[col] = rhs[piv]
            rhs[piv] = tr
        var diag = A[col * POLY_TERMS + col]
        for row in range(col + 1, POLY_TERMS):
            var factor = A[row * POLY_TERMS + col] / diag
            for k in range(col + 1, POLY_TERMS):
                A[row * POLY_TERMS + k] -= factor * A[col * POLY_TERMS + k]
            rhs[row] -= factor * rhs[col]

    var x = Array[Float64, POLY_TERMS](fill=0.0)
    for row in range(POLY_TERMS - 1, -1, -1):
        var s = rhs[row]
        for k in range(row + 1, POLY_TERMS):
            s -= A[row * POLY_TERMS + k] * x[k]
        x[row] = s / A[row * POLY_TERMS + row]
    return x^


@fieldwise_init
struct FlatFieldResult(Copyable, Movable):
    var gain: Image2D[DType.float32]
    var residual_rms: Float64
    var brightness_rms: Float64
    var frames_used: Int
    var pairs: Int
    var travel: Float64
    var isotropy: Float64


struct FlatFieldAccumulator(Copyable, Movable):
    """Stateful normal-equation accumulator matching flatfield.FlatEstimator."""

    var height: Int
    var width: Int
    var N: Array[Float64, POLY_TERMS * POLY_TERMS]
    var b: Array[Float64, POLY_TERMS]
    var rr: Float64
    var Smm: Array[Float64, POLY_TERMS * POLY_TERMS]
    var Smb: Array[Float64, POLY_TERMS]
    var Sbb: Float64
    var nobs: Int
    var pairs: Int
    var frames: Int
    var travel: Float64
    var sxx: Float64
    var syy: Float64
    var sxy: Float64

    def __init__(out self, height: Int, width: Int):
        self.height = height
        self.width = width
        self.N = Array[Float64, POLY_TERMS * POLY_TERMS](fill=0.0)
        self.b = Array[Float64, POLY_TERMS](fill=0.0)
        self.rr = 0.0
        self.Smm = Array[Float64, POLY_TERMS * POLY_TERMS](fill=0.0)
        self.Smb = Array[Float64, POLY_TERMS](fill=0.0)
        self.Sbb = 0.0
        self.nobs = 0
        self.pairs = 0
        self.frames = 0
        self.travel = 0.0
        self.sxx = 0.0
        self.syy = 0.0
        self.sxy = 0.0

    def isotropy(self) -> Float64:
        var tr = self.sxx + self.syy
        if tr <= 0.0:
            return 0.0
        var det = self.sxx * self.syy - self.sxy * self.sxy
        var disc = sqrt(max(tr * tr * 0.25 - det, 0.0))
        var lo = tr * 0.5 - disc
        var hi = tr * 0.5 + disc
        return sqrt(max(lo, 0.0) / hi)

    def ready(self) -> Bool:
        return (
            self.pairs >= MIN_PAIRS
            and self.travel >= MIN_TRAVEL_FIELDS
            and self.isotropy() >= MIN_ISOTROPY
        )

    def accumulate_pair(
        mut self,
        xs_norm: List[Float64],
        ys_norm: List[Float64],
        log_ratios: List[Float64],
        dx_px: Float64,
        dy_px: Float64,
    ):
        """Fold one registered pair's valid reduced-grid cells directly into the 14x14 normal equations."""
        var n = len(log_ratios)
        if n == 0:
            return
        var dxn = 2.0 * dx_px / Float64(self.width - 1)
        var dyn = 2.0 * dy_px / Float64(self.height - 1)
        var mr = Array[Float64, POLY_TERMS](fill=0.0)
        var mb: Float64 = 0.0

        for idx in range(n):
            var t_cur = _poly4_terms(xs_norm[idx], ys_norm[idx])
            var t_prev = _poly4_terms(xs_norm[idx] - dxn, ys_norm[idx] - dyn)
            var row = Array[Float64, POLY_TERMS](fill=0.0)
            for j in range(POLY_TERMS):
                row[j] = t_cur[j] - t_prev[j]
                mr[j] += row[j]
            var yv = log_ratios[idx]
            mb += yv
            self.rr += yv * yv
            for j in range(POLY_TERMS):
                var rj = row[j]
                self.b[j] += rj * yv
                for k in range(j, POLY_TERMS):
                    self.N[j * POLY_TERMS + k] += rj * row[k]

        for j in range(POLY_TERMS):
            for k in range(j):
                self.N[j * POLY_TERMS + k] = self.N[k * POLY_TERMS + j]

        var inv_n = 1.0 / Float64(n)
        mb *= inv_n
        self.Sbb += mb * mb
        for j in range(POLY_TERMS):
            mr[j] *= inv_n
            self.Smb[j] += mr[j] * mb
        for j in range(POLY_TERMS):
            for k in range(POLY_TERMS):
                self.Smm[j * POLY_TERMS + k] += mr[j] * mr[k]

        self.nobs += n
        self.pairs += 1
        var sx = dx_px / Float64(self.width)
        var sy = dy_px / Float64(self.height)
        self.travel += hypot(sx, sy)
        self.sxx += sx * sx
        self.syy += sy * sy
        self.sxy += sx * sy

    def solve(self) raises -> FlatFieldResult:
        if not self.ready():
            raise Error("estimated flat field not ready (pairs, travel, or isotropy below threshold)")
        var coef = solve_linear_14(self.N, self.b)

        var cb: Float64 = 0.0
        var cNc: Float64 = 0.0
        var cSmb: Float64 = 0.0
        var cSmmc: Float64 = 0.0
        for j in range(POLY_TERMS):
            cb += coef[j] * self.b[j]
            cSmb += coef[j] * self.Smb[j]
            for k in range(POLY_TERMS):
                cNc += coef[j] * self.N[j * POLY_TERMS + k] * coef[k]
                cSmmc += coef[j] * self.Smm[j * POLY_TERMS + k] * coef[k]

        var residual_rms = sqrt(max(self.rr - 2.0 * cb + cNc, 0.0) / Float64(self.nobs))
        var brightness_rms = sqrt(max(self.Sbb - 2.0 * cSmb + cSmmc, 0.0) / Float64(self.pairs))

        var log_g = Image2D[DType.float64](self.height, self.width)
        var max_lg = Float64(-1e300)
        for y in range(self.height):
            var yn = -1.0 + 2.0 * Float64(y) / Float64(self.height - 1)
            for x in range(self.width):
                var xn = -1.0 + 2.0 * Float64(x) / Float64(self.width - 1)
                var terms = _poly4_terms(xn, yn)
                var val: Float64 = 0.0
                for j in range(POLY_TERMS):
                    val += coef[j] * terms[j]
                log_g.set(y, x, val)
                if val > max_lg:
                    max_lg = val

        var gain = Image2D[DType.float32](self.height, self.width)
        var sum_g: Float64 = 0.0
        for i in range(log_g.size()):
            var g = exp(log_g.data[i] - max_lg)
            gain.data[i] = Float32(g)
            sum_g += g
        var inv_mean = Float32(Float64(gain.size()) / sum_g)
        for i in range(gain.size()):
            gain.data[i] *= inv_mean

        return FlatFieldResult(
            gain^, residual_rms, brightness_rms, self.frames, self.pairs, self.travel, self.isotropy()
        )
