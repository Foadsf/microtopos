"""Measured inverse camera response LUTs, two-pass exposure-bracket HDR merge, and display tonemap."""

from std.collections import List
from std.math import isfinite, log, round
from std.utils.numerics import nan
from .image import Image2D
from .linalg import interp_1d, percentile_f64, polyfit_1d

comptime LEVELS: Int = 256
comptime MIN_DISTINCT_EXPOSURES: Int = 3
comptime MIN_EXPOSURE_SPAN: Float64 = 4.0
comptime MIN_MEASURED_LEVELS: Int = 16
comptime DEFAULT_SAMPLES: Int = 400
comptime DEFAULT_SMOOTHNESS: Float64 = 30.0
comptime GAMMA_FIT_MIN_DN: Int = 10
comptime MIN_LEVEL_COUNT: Int = 2
comptime REFERENCE_DN: Int = 128
comptime MONOTONIC_TOLERANCE: Float64 = 0.02
comptime BLACK_DN: Int = 4
comptime CLIP_DN: Int = 250
comptime STEP_CLIP_DN: Int = 240
comptime MIN_STEP_RISE_DN: Float64 = 1.0
comptime MAX_INCONSISTENCY_DN: Float64 = 4.0


def hat_weights(black_dn: Int = BLACK_DN, clip_dn: Int = CLIP_DN) -> Array[Float64, LEVELS]:
    """Triangle weight per DN: zero at/below black_dn and at/above clip_dn."""
    var w = Array[Float64, LEVELS](fill=0.0)
    for z in range(LEVELS):
        w[z] = max(Float64(min(z - black_dn, clip_dn - z)), 0.0)
    return w^


def finish_channel(g: Array[Float64, LEVELS], lo: Int, hi: Int) raises -> Array[Float64, LEVELS]:
    """Verify monotonicity within MONOTONIC_TOLERANCE on [lo, hi] and extrapolate outside."""
    if lo < 0 or hi >= LEVELS or lo > hi:
        raise Error("finish_channel: invalid observed range")
    var out = Array[Float64, LEVELS](fill=0.0)
    var run_max = g[lo]
    for z in range(lo, hi + 1):
        if g[z] > run_max:
            run_max = g[z]
        if g[z] < run_max * (1.0 - MONOTONIC_TOLERANCE):
            raise Error("estimated camera response is non-monotonic beyond MONOTONIC_TOLERANCE")
        out[z] = run_max
    if lo > 0:
        for z in range(lo):
            out[z] = out[lo] * Float64(z) / Float64(lo)
    var m = min(8, hi - lo)
    var slope = (out[hi] - out[hi - m]) / Float64(m) if m > 0 else 0.0
    for z in range(hi + 1, LEVELS):
        out[z] = out[hi] + slope * Float64(z - hi)
    return out^


struct ResponseCurve(Copyable, Movable):
    """Single-channel (luma) or 3-channel (BGR) 256-entry inverse response curve g: DN -> relative exposure."""

    var num_channels: Int  # 1 (luma) or 3 (bgr)
    var lut: List[Float32]  # num_channels * 256
    var obs_lo: Array[Int, 3]
    var obs_hi: Array[Int, 3]
    var reference_dn: Int
    var inconsistency_dn: Float64

    def __init__(
        out self,
        num_channels: Int,
        var lut: List[Float32],
        obs_lo: Array[Int, 3],
        obs_hi: Array[Int, 3],
        reference_dn: Int,
        inconsistency_dn: Float64,
    ) raises:
        if (num_channels != 1 and num_channels != 3) or len(lut) != num_channels * LEVELS:
            raise Error("ResponseCurve expects 1 or 3 channels of 256 LUT entries")
        for c in range(num_channels):
            if obs_lo[c] < 0 or obs_hi[c] >= LEVELS or obs_lo[c] > obs_hi[c]:
                raise Error("ResponseCurve observed_range is out of bounds")
            var base = c * LEVELS
            for z in range(LEVELS):
                var v = lut[base + z]
                if not isfinite(v) or v < 0.0:
                    raise Error("a camera response LUT must be finite and non-negative")
                if z >= obs_lo[c] and z <= obs_hi[c] and v <= 0.0:
                    raise Error("a camera response LUT must be strictly positive on measured levels")
            for z in range(1, LEVELS):
                if lut[base + z] < lut[base + z - 1]:
                    raise Error("a camera response LUT must be non-decreasing")
        self.num_channels = num_channels
        self.lut = lut^
        self.obs_lo = obs_lo.copy()
        self.obs_hi = obs_hi.copy()
        self.reference_dn = reference_dn
        self.inconsistency_dn = inconsistency_dn

    @always_inline
    def is_measured(self, c: Int, dn: Int) -> Bool:
        return dn >= self.obs_lo[c] and dn <= self.obs_hi[c]

    @always_inline
    def lut_val(self, c: Int, dn: Int) -> Float32:
        return self.lut[c * LEVELS + dn]

    def linearize_u8(self, img: Image2D[DType.uint8], channel: Int = 0) -> Image2D[DType.float32]:
        var out = Image2D[DType.float32](img.height, img.width)
        var base = channel * LEVELS
        for i in range(img.size()):
            out.data[i] = self.lut[base + Int(img.data[i])]
        return out^

    def linearize_f32(self, img: Image2D[DType.float32], channel: Int = 0) -> Image2D[DType.float32]:
        var out = Image2D[DType.float32](img.height, img.width)
        var base = channel * LEVELS
        for i in range(img.size()):
            var v = min(max(Float64(img.data[i]), 0.0), Float64(LEVELS - 1))
            var lo = Int(v)
            var hi = min(lo + 1, LEVELS - 1)
            var frac = v - Float64(lo)
            var g0 = Float64(self.lut[base + lo])
            var g1 = Float64(self.lut[base + hi])
            out.data[i] = Float32(g0 + frac * (g1 - g0))
        return out^

    def gamma_equivalent(self) raises -> Float64:
        var xs = List[Float64]()
        var ys = List[Float64]()
        for c in range(self.num_channels):
            var count_c = 0
            for dn in range(GAMMA_FIT_MIN_DN, LEVELS):
                if self.is_measured(c, dn):
                    xs.append(log(Float64(dn)))
                    ys.append(log(Float64(self.lut_val(c, dn))))
                    count_c += 1
            if count_c < 2:
                raise Error("fewer than 2 measured levels >= GAMMA_FIT_MIN_DN")
        return polyfit_1d(xs, ys, 1)[0]


@fieldwise_init
struct HDRMergeResult(Copyable, Movable):
    var radiance: Image2D[DType.float32]
    var weight: Image2D[DType.float32]
    var unusable: Image2D[DType.uint8]  # 1 where unusable, 0 where usable


def merge_hdr_luma(
    frames: List[Image2D[DType.uint8]],
    exposures_s: List[Float64],
    curve: ResponseCurve,
    black_dn: Int = BLACK_DN,
    clip_dn: Int = CLIP_DN,
) raises -> HDRMergeResult:
    """Two-pass weighted HDR merge matching response.merge_hdr (bias-free near black/clip thresholds)."""
    var nf = len(frames)
    if nf == 0 or nf != len(exposures_s):
        raise Error("frames and exposures_s must be non-empty and equal length")
    for j in range(nf):
        if not isfinite(exposures_s[j]) or exposures_s[j] <= 0.0:
            raise Error("exposure times must be finite and positive")

    var h = frames[0].height
    var w = frames[0].width
    var n = h * w
    for j in range(1, nf):
        if frames[j].height != h or frames[j].width != w:
            raise Error("all HDR bracket frames must have identical shape")

    var hat = hat_weights(black_dn, clip_dn)
    var lut_xp = List[Float64](length=LEVELS, fill=0.0)
    var dn_grid = List[Float64](length=LEVELS, fill=0.0)
    var hat_list = List[Float64](length=LEVELS, fill=0.0)
    for z in range(LEVELS):
        lut_xp[z] = Float64(curve.lut_val(0, z))
        dn_grid[z] = Float64(z)
        hat_list[z] = hat[z]

    # Pass 1: weights from observed DN
    var num1 = List[Float64](length=n, fill=0.0)
    var den1 = List[Float64](length=n, fill=0.0)
    for j in range(nf):
        var inv_t = 1.0 / exposures_s[j]
        for i in range(n):
            var z = Int(frames[j].data[i])
            if curve.is_measured(0, z):
                var wgt = hat[z]
                num1[i] += wgt * Float64(curve.lut_val(0, z)) * inv_t
                den1[i] += wgt

    var first = List[Float64](length=n, fill=0.0)
    var unusable = Image2D[DType.uint8](h, w, 0)
    for i in range(n):
        if den1[i] <= 0.0:
            unusable.data[i] = 1
            first[i] = 0.0
        else:
            first[i] = num1[i] / den1[i]

    # Pass 2: weights from predicted DN = g^-1(E0 * t_j)
    var num2 = List[Float64](length=n, fill=0.0)
    var den2 = List[Float64](length=n, fill=0.0)
    for j in range(nf):
        var tj = exposures_s[j]
        var inv_t = 1.0 / tj
        for i in range(n):
            if unusable.data[i] != 0:
                continue
            var z = Int(frames[j].data[i])
            if not curve.is_measured(0, z):
                continue
            var pred_dn = interp_1d(first[i] * tj, lut_xp, dn_grid)
            var wgt = interp_1d(pred_dn, dn_grid, hat_list)
            num2[i] += wgt * Float64(curve.lut_val(0, z)) * inv_t
            den2[i] += wgt

    var rad = Image2D[DType.float32](h, w)
    var wout = Image2D[DType.float32](h, w)
    var nan_f32 = nan[DType.float32]()
    for i in range(n):
        if unusable.data[i] != 0:
            rad.data[i] = nan_f32
            wout.data[i] = Float32(0.0)
        elif den2[i] > 0.0:
            rad.data[i] = Float32(num2[i] / den2[i])
            wout.data[i] = Float32(den2[i])
        else:
            rad.data[i] = Float32(first[i])
            wout.data[i] = Float32(den1[i])
    return HDRMergeResult(rad^, wout^, unusable^)


def tonemap_for_display(radiance: Image2D[DType.float32]) raises -> Image2D[DType.uint8]:
    """DISPLAY ONLY: log-scale relative radiance between 0.5 and 99.5 percentiles."""
    var out = Image2D[DType.uint8](radiance.height, radiance.width, 0)
    var logs = List[Float64]()
    for i in range(radiance.size()):
        var v = Float64(radiance.data[i])
        if isfinite(v) and v > 0.0:
            logs.append(log(v))
    if len(logs) == 0:
        return out^
    var lo = percentile_f64(logs, 0.5)
    var hi = percentile_f64(logs, 99.5)
    var span = (hi - lo) if hi > lo else 1.0
    for i in range(radiance.size()):
        var v = Float64(radiance.data[i])
        if isfinite(v) and v > 0.0:
            var scaled = round((log(v) - lo) / span * 255.0)
            out.data[i] = UInt8(Int(min(max(scaled, 0.0), 255.0)))
    return out^
