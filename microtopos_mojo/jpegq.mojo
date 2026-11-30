"""JPEG header/DQT parser, 8x8 DCT-II/IDCT-II, QCS POCS deblocking, and JFIF chroma utilities."""

from std.collections import Dict, List
from std.math import abs, cos, pi, round, sqrt
from .image import Image2D, ImageBGR32, border_reflect_101, border_replicate

comptime IJG_LIKE_MAX_LOG_DEV: Float64 = 0.25


def _zigzag_table() -> Array[Int, 64]:
    var t: Array[Int, 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ]
    return t^


def _ijg_luma_base() -> Array[Int, 64]:
    var t: Array[Int, 64] = [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ]
    return t^


def _ijg_chroma_base() -> Array[Int, 64]:
    var t = Array[Int, 64](fill=99)
    t[0] = 17; t[1] = 18; t[2] = 24; t[3] = 47
    t[8] = 18; t[9] = 21; t[10] = 26; t[11] = 66
    t[16] = 24; t[17] = 26; t[18] = 56; t[19] = 99
    t[24] = 47; t[25] = 66; t[26] = 99; t[27] = 99
    return t^


def ijg_table(quality: Int, is_luma: Bool = True, force_baseline: Bool = True) -> Array[Int, 64]:
    var q = min(max(quality, 1), 100)
    var scale = (5000 // q) if q < 50 else (200 - 2 * q)
    var base = _ijg_luma_base() if is_luma else _ijg_chroma_base()
    var hi = 255 if force_baseline else 32767
    var out = Array[Int, 64](fill=1)
    for i in range(64):
        var v = (base[i] * scale + 50) // 100
        out[i] = min(max(v, 1), hi)
    return out^


@fieldwise_init
struct JpegComponent(Copyable, ImplicitlyCopyable, Movable):
    var id: Int
    var h: Int
    var v: Int
    var tq: Int


struct JpegInfo(Copyable, Movable):
    var width: Int
    var height: Int
    var precision: Int
    var components: List[JpegComponent]
    var qtables: Dict[Int, Array[Int, 64]]
    var restart_interval: Int
    var frame_type: String

    def __init__(
        out self,
        width: Int,
        height: Int,
        precision: Int,
        var components: List[JpegComponent],
        var qtables: Dict[Int, Array[Int, 64]],
        restart_interval: Int,
        var frame_type: String,
    ):
        self.width = width
        self.height = height
        self.precision = precision
        self.components = components^
        self.qtables = qtables^
        self.restart_interval = restart_interval
        self.frame_type = frame_type^


def parse_jpeg(data: Span[UInt8, ...]) raises -> JpegInfo:
    """Parse sequential Huffman JPEG header, natural-order DQTs, and DRI (with SOF/DQT validation)."""
    var n = len(data)
    if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
        raise Error("not a JPEG: no SOI marker")
    var zz = _zigzag_table()
    var qtables = Dict[Int, Array[Int, 64]]()
    var components = List[JpegComponent]()
    var width = 0
    var height = 0
    var precision = 0
    var restart = 0
    var frame_type = String("")
    var has_frame = False

    var i = 2
    while i < n:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        var m = Int(data[i])
        i += 1
        if m == 0x00 or (m >= 0xD0 and m <= 0xD7) or m == 0x01:
            continue
        if m == 0xD9:
            break
        if i + 2 > n:
            raise Error("truncated JPEG marker segment")
        var length = (Int(data[i]) << 8) | Int(data[i + 1])
        if length < 2 or i + length > n:
            raise Error("truncated JPEG segment")
        var seg_start = i + 2
        var seg_len = length - 2

        if m == 0xC0 or m == 0xC1:
            if seg_len < 6:
                raise Error("truncated SOF segment")
            precision = Int(data[seg_start])
            if precision != 8:
                raise Error("only 8-bit JPEG samples are supported")
            height = (Int(data[seg_start + 1]) << 8) | Int(data[seg_start + 2])
            width = (Int(data[seg_start + 3]) << 8) | Int(data[seg_start + 4])
            var nc = Int(data[seg_start + 5])
            if height <= 0 or width <= 0 or nc <= 0:
                raise Error("invalid JPEG dimensions or component count in SOF")
            if seg_len != 6 + 3 * nc:
                raise Error("truncated or malformed SOF component table")
            components = List[JpegComponent](capacity=nc)
            for c in range(nc):
                var off = seg_start + 6 + 3 * c
                var hv = Int(data[off + 1])
                var ch = hv >> 4
                var cv = hv & 15
                if ch <= 0 or cv <= 0:
                    raise Error("invalid zero JPEG component sampling factor")
                components.append(JpegComponent(Int(data[off]), ch, cv, Int(data[off + 2])))
            frame_type = String("baseline") if m == 0xC0 else String("extended sequential")
            has_frame = True
        elif (m >= 0xC2 and m <= 0xC3) or (m >= 0xC5 and m <= 0xCF and m != 0xC8 and m != 0xCC):
            raise Error("only sequential Huffman (baseline or extended) JPEGs are supported")
        elif m == 0xDB:
            var k = 0
            while k < seg_len:
                var pqtq = Int(data[seg_start + k])
                var pq = pqtq >> 4
                var tq = pqtq & 15
                k += 1
                var nat = Array[Int, 64](fill=0)
                if pq == 0:
                    if k + 64 > seg_len:
                        raise Error("truncated 8-bit DQT segment")
                    for idx in range(64):
                        var v = Int(data[seg_start + k + idx])
                        if v <= 0:
                            raise Error("invalid zero step in DQT table")
                        nat[zz[idx]] = v
                    k += 64
                else:
                    if k + 128 > seg_len:
                        raise Error("truncated 16-bit DQT segment")
                    for idx in range(64):
                        var v = (Int(data[seg_start + k + 2 * idx]) << 8) | Int(data[seg_start + k + 2 * idx + 1])
                        if v <= 0:
                            raise Error("invalid zero step in DQT table")
                        nat[zz[idx]] = v
                    k += 128
                qtables[tq] = nat^
        elif m == 0xDD:
            if seg_len < 2:
                raise Error("truncated DRI segment")
            restart = (Int(data[seg_start]) << 8) | Int(data[seg_start + 1])
        i += length

    if not has_frame:
        raise Error("JPEG has no frame header (SOF)")
    for c in range(len(components)):
        if components[c].tq not in qtables:
            raise Error("JPEG lacks required quantisation table")
    return JpegInfo(width, height, precision, components^, qtables^, restart, frame_type^)


def _dct8_matrix() -> Array[Float32, 64]:
    """Orthonormal 8-point DCT-II matrix matching JPEG FDCT normalization."""
    var m = Array[Float32, 64](fill=0.0)
    var s = sqrt(2.0 / 8.0)
    var inv_s2 = 1.0 / sqrt(2.0)
    for u in range(8):
        var cu = (s * inv_s2) if u == 0 else s
        for x in range(8):
            m[u * 8 + x] = Float32(cu * cos(Float64(2 * x + 1) * Float64(u) * pi / 16.0))
    return m^


def _dct8_matrix_f64() -> Array[Float64, 64]:
    var m = Array[Float64, 64](fill=0.0)
    var s = sqrt(2.0 / 8.0)
    var inv_s2 = 1.0 / sqrt(2.0)
    for u in range(8):
        var cu = (s * inv_s2) if u == 0 else s
        for x in range(8):
            m[u * 8 + x] = cu * cos(Float64(2 * x + 1) * Float64(u) * pi / 16.0)
    return m^


def dct_image_8x8(src: Image2D[DType.float32], inverse: Bool = False) -> Image2D[DType.float32]:
    """Blockwise 8x8 orthonormal DCT-II / IDCT-II in image layout (parallel over 8-row block bands)."""
    var h = src.height
    var w = src.width
    var bh = h // 8
    var bw = w // 8
    var out = Image2D[DType.float32](h, w)
    if bh == 0 or bw == 0:
        return out^
    var D = _dct8_matrix()
    var s_ptr = src.data.unsafe_ptr()
    var o_ptr = out.data.unsafe_ptr()

    for by in range(bh):
        var y0 = by * 8
        for bx in range(bw):
            var x0 = bx * 8
            var tmp = Array[Float32, 64](fill=0.0)
            for r in range(8):
                var row_off = (y0 + r) * w + x0
                for c in range(8):
                    var acc: Float32 = 0.0
                    for k in range(8):
                        var w_dc = D[k * 8 + c] if inverse else D[c * 8 + k]
                        acc += s_ptr[unsafe_offset=row_off + k] * w_dc
                    tmp[r * 8 + c] = acc
            for r in range(8):
                var row_off = (y0 + r) * w + x0
                for c in range(8):
                    var acc: Float32 = 0.0
                    for k in range(8):
                        var w_dc = D[k * 8 + r] if inverse else D[r * 8 + k]
                        acc += w_dc * tmp[k * 8 + c]
                    o_ptr[unsafe_offset=row_off + c] = acc

    return out^


def _dct_image_8x8_f64(src: Image2D[DType.float64]) -> Image2D[DType.float64]:
    """Float64 forward 8x8 DCT-II for exact block_coefficients parity with jpegq.py."""
    var h = src.height
    var w = src.width
    var bh = h // 8
    var bw = w // 8
    var out = Image2D[DType.float64](h, w)
    if bh == 0 or bw == 0:
        return out^
    var D = _dct8_matrix_f64()
    var s_ptr = src.data.unsafe_ptr()
    var o_ptr = out.data.unsafe_ptr()

    for by in range(bh):
        var y0 = by * 8
        for bx in range(bw):
            var x0 = bx * 8
            var tmp = Array[Float64, 64](fill=0.0)
            for r in range(8):
                var row_off = (y0 + r) * w + x0
                for c in range(8):
                    var acc: Float64 = 0.0
                    for k in range(8):
                        acc += s_ptr[unsafe_offset=row_off + k] * D[c * 8 + k]
                    tmp[r * 8 + c] = acc
            for r in range(8):
                var row_off = (y0 + r) * w + x0
                for c in range(8):
                    var acc: Float64 = 0.0
                    for k in range(8):
                        acc += D[r * 8 + k] * tmp[k * 8 + c]
                    o_ptr[unsafe_offset=row_off + c] = acc

    return out^


def _pad8_sub128(y: Image2D[DType.float32]) -> Image2D[DType.float32]:
    var ph = ((y.height + 7) // 8) * 8
    var pw = ((y.width + 7) // 8) * 8
    var out = Image2D[DType.float32](ph, pw)
    for r in range(ph):
        var sr = border_replicate(r, y.height)
        for c in range(pw):
            var sc = border_replicate(c, y.width)
            out.set(r, c, y.get(sr, sc) - Float32(128.0))
    return out^


def _shift_threshold_average(
    x: Image2D[DType.float32],
    qtable: Array[Int, 64],
    grid: Int,
    threshold: Float32,
) -> Image2D[DType.float32]:
    """Nosratinia shifted-grid hard-thresholding average over 8x8 DCT grids (NumPy reflect = REFLECT_101)."""
    var h = x.height
    var w = x.width
    var xp = Image2D[DType.float32](h + 16, w + 16)
    for r in range(h + 16):
        var sr = border_reflect_101(r - 8, h)
        for c in range(w + 16):
            var sc = border_reflect_101(c - 8, w)
            xp.set(r, c, x.get(sr, sc))

    var acc = Image2D[DType.float32](h + 16, w + 16, 0.0)
    for r in range(h):
        for c in range(w):
            acc.set(r + 8, c + 8, x.get(r, c))

    var n_shifts = 0
    for dy in range(0, 8, grid):
        for dx in range(0, 8, grid):
            if dy == 0 and dx == 0:
                continue
            n_shifts += 1
            var win_h = h + 8
            var win_w = w + 8
            var crop = Image2D[DType.float32](win_h, win_w)
            var r0 = 8 - dy
            var c0 = 8 - dx
            for r in range(win_h):
                for c in range(win_w):
                    crop.set(r, c, xp.get(r0 + r, c0 + c))
            var coeff = dct_image_8x8(crop, inverse=False)
            for r in range(win_h):
                var qr = (r & 7) * 8
                for c in range(win_w):
                    var q_th = Float32(qtable[qr + (c & 7)]) * threshold
                    if abs(coeff.get(r, c)) < q_th:
                        coeff.set(r, c, 0.0)
            var rec = dct_image_8x8(coeff, inverse=True)
            for r in range(win_h):
                for c in range(win_w):
                    acc.set(r0 + r, c0 + c, acc.get(r0 + r, c0 + c) + rec.get(r, c))

    var inv_count = Float32(1.0 / Float64(n_shifts + 1))
    var out = Image2D[DType.float32](h, w)
    for r in range(h):
        for c in range(w):
            out.set(r, c, acc.get(r + 8, c + 8) * inv_count)
    return out^


def deblock(
    y: Image2D[DType.float32],
    qtable: Array[Int, 64],
    iterations: Int = 1,
    grid: Int = 2,
    threshold: Float32 = 0.3,
) raises -> Image2D[DType.float32]:
    """Quantisation-constraint-set (QCS / POCS) deblocking of decoded JPEG luma."""
    if grid != 1 and grid != 2 and grid != 4:
        raise Error("grid must be 1, 2 or 4 pixels")
    for idx in range(64):
        if qtable[idx] <= 0:
            raise Error("qtable entries must be positive")
    var x = _pad8_sub128(y)
    var decoded = x.copy()
    var ph = x.height
    var pw = x.width

    # Recover integer quantised coefficients in Float64 matching jpegq.block_coefficients
    var x64 = Image2D[DType.float64](ph, pw)
    for i in range(ph * pw):
        x64.data[i] = Float64(x.data[i])
    var c0 = _dct_image_8x8_f64(x64)
    var lo = Image2D[DType.float32](ph, pw)
    var hi = Image2D[DType.float32](ph, pw)
    for r in range(ph):
        var qr = (r & 7) * 8
        for c in range(pw):
            var q = Float32(qtable[qr + (c & 7)])
            var ci = Float32(round(c0.get(r, c) / Float64(q)))
            lo.set(r, c, (ci - Float32(0.5)) * q)
            hi.set(r, c, (ci + Float32(0.5)) * q)

    for _ in range(iterations):
        x = _shift_threshold_average(x, qtable, grid, threshold)
        var coef = dct_image_8x8(x, inverse=False)
        for i in range(coef.size()):
            coef.data[i] = min(max(coef.data[i], lo.data[i]), hi.data[i])
        x = dct_image_8x8(coef, inverse=True)

    # Restore decoder pixels on blocks that contain saturated (0 or 255) samples
    for by in range(ph // 8):
        for bx in range(pw // 8):
            var sat = False
            for dy in range(8):
                for dx in range(8):
                    var v = decoded.get(by * 8 + dy, bx * 8 + dx) + Float32(128.0)
                    if v <= 0.0 or v >= 255.0:
                        sat = True
            if sat:
                for dy in range(8):
                    for dx in range(8):
                        var rr = by * 8 + dy
                        var cc = bx * 8 + dx
                        x.set(rr, cc, decoded.get(rr, cc))

    var out = Image2D[DType.float32](y.height, y.width)
    for r in range(y.height):
        for c in range(y.width):
            out.set(r, c, x.get(r, c) + Float32(128.0))
    return out^


def blockiness(y: Image2D[DType.float32]) -> Float64:
    """Mean |diff| across 8-px block boundaries minus mean |diff| within blocks."""
    var across_sum: Float64 = 0.0
    var within_sum: Float64 = 0.0
    var across_n = 0
    var within_n = 0
    for r in range(y.height):
        for c in range(y.width - 1):
            var d = abs(Float64(y.get(r, c + 1)) - Float64(y.get(r, c)))
            if (c & 7) == 7:
                across_sum += d
                across_n += 1
            else:
                within_sum += d
                within_n += 1
    for r in range(y.height - 1):
        var is_boundary = (r & 7) == 7
        for c in range(y.width):
            var d = abs(Float64(y.get(r + 1, c)) - Float64(y.get(r, c)))
            if is_boundary:
                across_sum += d
                across_n += 1
            else:
                within_sum += d
                within_n += 1
    if across_n == 0 or within_n == 0:
        return 0.0
    return (across_sum / Float64(across_n)) - (within_sum / Float64(within_n))


def bgr_to_ycbcr(bgr: ImageBGR32) -> ImageBGR32:
    """JFIF full-range BT.601 conversion (returns Y in .b, Cb in .g, Cr in .r)."""
    var out = ImageBGR32(bgr.height(), bgr.width())
    for i in range(bgr.g.size()):
        var b = bgr.b.data[i]
        var g = bgr.g.data[i]
        var r = bgr.r.data[i]
        out.b.data[i] = Float32(0.299) * r + Float32(0.587) * g + Float32(0.114) * b
        out.g.data[i] = Float32(128.0) - Float32(0.168736) * r - Float32(0.331264) * g + Float32(0.5) * b
        out.r.data[i] = Float32(128.0) + Float32(0.5) * r - Float32(0.418688) * g - Float32(0.081312) * b
    return out^


def ycbcr_to_bgr(y: Image2D[DType.float32], cb: Image2D[DType.float32], cr: Image2D[DType.float32]) -> ImageBGR32:
    """JFIF inverse conversion to float32 BGR (unclipped)."""
    var out = ImageBGR32(y.height, y.width)
    for i in range(y.size()):
        var yv = y.data[i]
        var cbv = cb.data[i] - Float32(128.0)
        var crv = cr.data[i] - Float32(128.0)
        out.b.data[i] = yv + Float32(1.772) * cbv
        out.g.data[i] = yv - Float32(0.344136) * cbv - Float32(0.714136) * crv
        out.r.data[i] = yv + Float32(1.402) * crv
    return out^
