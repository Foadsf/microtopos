"""IJG quality estimator and guided chroma upsampling completing jpegq.mojo."""

from std.math import abs, floor, log
from .image import Image2D, ImageBGR32, border_replicate, box_filter
from .jpegq import IJG_LIKE_MAX_LOG_DEV, JpegInfo, bgr_to_ycbcr, ijg_table, ycbcr_to_bgr


def ijg_fit(table: Array[Int, 64], is_luma: Bool = True) -> Tuple[Int, Float64]:
    """(best IJG quality 1..100, mean |log(table / ijg_table(q))|)."""
    var log_t = Array[Float64, 64](fill=0.0)
    for i in range(64):
        log_t[i] = log(Float64(max(table[i], 1)))
    var best_q = 1
    var best_dev = Float64(1e300)
    for q in range(1, 101):
        var ref_tbl = ijg_table(q, is_luma, force_baseline=False)
        var dev_sum: Float64 = 0.0
        for i in range(64):
            dev_sum += abs(log_t[i] - log(Float64(ref_tbl[i])))
        var dev = dev_sum / 64.0
        if dev < best_dev:
            best_dev = dev
            best_q = q
    return (best_q, best_dev)


def estimated_quality(info: JpegInfo, component: Int = 0) raises -> Optional[Int]:
    var tq = info.components[component].tq
    var fit = ijg_fit(info.qtables[tq], is_luma=(component == 0))
    if fit[1] <= IJG_LIKE_MAX_LOG_DEV:
        return fit[0]
    return None


def _downsample_cells(img: Image2D[DType.float32], fx: Int, fy: Int) -> Image2D[DType.float32]:
    """Average over fy x fx cells with edge replication to whole cells."""
    var gh = (img.height + fy - 1) // fy
    var gw = (img.width + fx - 1) // fx
    var out = Image2D[DType.float32](gh, gw)
    var inv = Float32(1.0 / Float64(fx * fy))
    for gy in range(gh):
        for gx in range(gw):
            var acc: Float32 = 0.0
            for dy in range(fy):
                var sy = border_replicate(gy * fy + dy, img.height)
                for dx in range(fx):
                    var sx = border_replicate(gx * fx + dx, img.width)
                    acc += img.get(sy, sx)
            out.set(gy, gx, acc * inv)
    return out^


def _undo_fancy_upsampling(
    low_in: Image2D[DType.float32],
    fx: Int,
    fy: Int,
    rounds: Int = 8,
) -> Image2D[DType.float32]:
    """Invert libjpeg's 2x triangle upsampling smoothing via 8 Jacobi iterations."""
    var low = low_in.copy()
    if fx == 2 and low.width >= 3:
        var m = low.copy()
        var c = low.copy()
        var nxt_buf = Image2D[DType.float32](low.height, low.width)
        for _ in range(rounds):
            for y in range(low.height):
                for x in range(low.width):
                    var prev = c.get(y, max(x - 1, 0))
                    var nxt = c.get(y, min(x + 1, low.width - 1))
                    nxt_buf.set(y, x, (Float32(8.0) * m.get(y, x) - prev - nxt) / Float32(6.0))
            c = nxt_buf.copy()
        low = c^
    if fy == 2 and low.height >= 3:
        var m = low.copy()
        var c = low.copy()
        var nxt_buf = Image2D[DType.float32](low.height, low.width)
        for _ in range(rounds):
            for y in range(low.height):
                var py = max(y - 1, 0)
                var ny = min(y + 1, low.height - 1)
                for x in range(low.width):
                    nxt_buf.set(y, x, (Float32(8.0) * m.get(y, x) - c.get(py, x) - c.get(ny, x)) / Float32(6.0))
            c = nxt_buf.copy()
        low = c^
    return low^


def _upsample_bilinear(
    img: Image2D[DType.float32],
    fx: Int,
    fy: Int,
    out_w: Int,
    out_h: Int,
) -> Image2D[DType.float32]:
    """Half-pixel-centre bilinear upsampling matching cv2.resize(..., INTER_LINEAR)[:out_h, :out_w]."""
    var out = Image2D[DType.float32](out_h, out_w)
    var inv_fx = 1.0 / Float64(fx)
    var inv_fy = 1.0 / Float64(fy)
    for y in range(out_h):
        var sy = (Float64(y) + 0.5) * inv_fy - 0.5
        var y0 = Int(floor(sy))
        var wy = Float32(sy - Float64(y0))
        var r0 = border_replicate(y0, img.height)
        var r1 = border_replicate(y0 + 1, img.height)
        for x in range(out_w):
            var sx = (Float64(x) + 0.5) * inv_fx - 0.5
            var x0 = Int(floor(sx))
            var wx = Float32(sx - Float64(x0))
            var c0 = border_replicate(x0, img.width)
            var c1 = border_replicate(x0 + 1, img.width)
            var top = img.get(r0, c0) + wx * (img.get(r0, c1) - img.get(r0, c0))
            var bot = img.get(r1, c0) + wx * (img.get(r1, c1) - img.get(r1, c0))
            out.set(y, x, top + wy * (bot - top))
    return out^


def upsample_chroma(
    bgr: ImageBGR32,
    info: JpegInfo,
    guide_y: Image2D[DType.float32],
    radius: Int = 1,
    eps: Float32 = 4.0,
) raises -> ImageBGR32:
    """Guided chroma upsampling making Cb/Cr edges follow the luma guide (clipped 0..255)."""
    if len(info.components) != 3:
        raise Error("chroma upsampling needs a three-component (YCbCr) JPEG")
    if bgr.height() != guide_y.height or bgr.width() != guide_y.width:
        raise Error("image and guide sizes differ")

    var hmax = 1
    var vmax = 1
    for c in range(3):
        hmax = max(hmax, info.components[c].h)
        vmax = max(vmax, info.components[c].v)

    var ycc = bgr_to_ycbcr(bgr)
    var h = guide_y.height
    var w = guide_y.width
    var win = 2 * radius + 1

    def restore_plane(
        plane: Image2D[DType.float32],
        fx: Int,
        fy: Int,
        guide: Image2D[DType.float32],
        win_sz: Int,
        reg: Float32,
        ow: Int,
        oh: Int,
    ) -> Image2D[DType.float32]:
        if fx == 1 and fy == 1:
            return plane.copy()
        var gl = _downsample_cells(guide, fx, fy)
        var pl = _undo_fancy_upsampling(_downsample_cells(plane, fx, fy), fx, fy)
        var mi = box_filter(gl, win_sz, normalize=True)
        var mp = box_filter(pl, win_sz, normalize=True)
        var gl2 = Image2D[DType.float32](gl.height, gl.width)
        var glpl = Image2D[DType.float32](gl.height, gl.width)
        for i in range(gl.size()):
            gl2.data[i] = gl.data[i] * gl.data[i]
            glpl.data[i] = gl.data[i] * pl.data[i]
        var b_gl2 = box_filter(gl2, win_sz, normalize=True)
        var b_glpl = box_filter(glpl, win_sz, normalize=True)
        var a_lo = Image2D[DType.float32](gl.height, gl.width)
        var b_lo = Image2D[DType.float32](gl.height, gl.width)
        for i in range(gl.size()):
            var cov = b_glpl.data[i] - mi.data[i] * mp.data[i]
            var var_i = b_gl2.data[i] - mi.data[i] * mi.data[i]
            var a = cov / (var_i + reg)
            a_lo.data[i] = a
            b_lo.data[i] = mp.data[i] - a * mi.data[i]
        var a_sm = box_filter(a_lo, win_sz, normalize=True)
        var b_sm = box_filter(b_lo, win_sz, normalize=True)
        var a_hi = _upsample_bilinear(a_sm, fx, fy, ow, oh)
        var b_hi = _upsample_bilinear(b_sm, fx, fy, ow, oh)
        var out = Image2D[DType.float32](oh, ow)
        for i in range(out.size()):
            out.data[i] = a_hi.data[i] * guide.data[i] + b_hi.data[i]
        return out^

    var cb = restore_plane(ycc.g, hmax // info.components[1].h, vmax // info.components[1].v, guide_y, win, eps, w, h)
    var cr = restore_plane(ycc.r, hmax // info.components[2].h, vmax // info.components[2].v, guide_y, win, eps, w, h)
    var res = ycbcr_to_bgr(guide_y, cb, cr)
    for i in range(res.g.size()):
        res.b.data[i] = min(max(res.b.data[i], Float32(0.0)), Float32(255.0))
        res.g.data[i] = min(max(res.g.data[i], Float32(0.0)), Float32(255.0))
        res.r.data[i] = min(max(res.r.data[i], Float32(0.0)), Float32(255.0))
    return res^
