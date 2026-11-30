"""Unified C-ABI Python extension (`microtopos._native_mojo`) exposing all ported Mojo MicroTopos modules."""

from std.collections import List
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from microtopos_mojo.backend import parity
from microtopos_mojo.chromatic import LateralCA, channel_is_significant, fit_tile_displacements
from microtopos_mojo.distortion import Point2D, RadialModel
from microtopos_mojo.edgemtf import lsf_model, measure_edge, mtf50_to_lp_per_mm
from microtopos_mojo.flatfield import FlatFieldAccumulator
from microtopos_mojo.focus import brenner, focus_map, guided_filter_weighted, tile_scores
from microtopos_mojo.image import Image2D, ImageBGR32
from microtopos_mojo.jpegq import bgr_to_ycbcr, blockiness, deblock, ijg_table, parse_jpeg, ycbcr_to_bgr
from microtopos_mojo.jpegq_chroma import estimated_quality, upsample_chroma
from microtopos_mojo.linalg import mad_sigma_f64, median_f64, percentile_f64, polyfit_1d, rfft_magnitude, solve_dense
from microtopos_mojo.objectives import ObjectiveSet, problems, resolve
from microtopos_mojo.optics import Objective
from microtopos_mojo.response import ResponseCurve, finish_channel, hat_weights, merge_hdr_luma, tonemap_for_display
from microtopos_mojo.rollingshutter import PairSkew, deskew, deskew_points, estimate_readout_from_skews, skew_matrix
from microtopos_mojo.simulator import SpecimenSimulator, variable_blur
from microtopos_mojo.stacking import immerkaer_sigma, stack_aligned_frames
from microtopos_mojo.units import canon, is_um, label
from microtopos_mojo.verdict import CheckResult, from_row, normalize, summarize


def _np_to_img32(arr: PythonObject) raises -> Image2D[DType.float32]:
    var np = Python.import_module("numpy")
    var c = np.ascontiguousarray(arr, dtype=np.float32)
    var h = Int(py=c.shape[0])
    var w = Int(py=c.shape[1])
    var img = Image2D[DType.float32](h, w)
    if h * w > 0:
        var src = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(py=c.__array_interface__["data"][0]))
        var dst = img.data.unsafe_ptr()
        for i in range(h * w):
            dst[unsafe_offset=i] = src[unsafe_offset=i]
    return img^


def _np_to_img64(arr: PythonObject) raises -> Image2D[DType.float64]:
    var np = Python.import_module("numpy")
    var c = np.ascontiguousarray(arr, dtype=np.float64)
    var h = Int(py=c.shape[0])
    var w = Int(py=c.shape[1])
    var img = Image2D[DType.float64](h, w)
    if h * w > 0:
        var src = Pointer[Float64, MutAnyOrigin](unsafe_from_address=Int(py=c.__array_interface__["data"][0]))
        var dst = img.data.unsafe_ptr()
        for i in range(h * w):
            dst[unsafe_offset=i] = src[unsafe_offset=i]
    return img^


def _np_to_imgu8(arr: PythonObject) raises -> Image2D[DType.uint8]:
    var np = Python.import_module("numpy")
    var c = np.ascontiguousarray(arr, dtype=np.uint8)
    var h = Int(py=c.shape[0])
    var w = Int(py=c.shape[1])
    var img = Image2D[DType.uint8](h, w)
    if h * w > 0:
        var src = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(py=c.__array_interface__["data"][0]))
        var dst = img.data.unsafe_ptr()
        for i in range(h * w):
            dst[unsafe_offset=i] = src[unsafe_offset=i]
    return img^


def _np_to_bgr32(arr: PythonObject) raises -> ImageBGR32:
    var np = Python.import_module("numpy")
    var c = np.ascontiguousarray(arr, dtype=np.float32)
    var h = Int(py=c.shape[0])
    var w = Int(py=c.shape[1])
    var bgr = ImageBGR32(h, w)
    if h * w > 0:
        var src = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(py=c.__array_interface__["data"][0]))
        var pb = bgr.b.data.unsafe_ptr()
        var pg = bgr.g.data.unsafe_ptr()
        var pr = bgr.r.data.unsafe_ptr()
        for i in range(h * w):
            pb[unsafe_offset=i] = src[unsafe_offset=3 * i]
            pg[unsafe_offset=i] = src[unsafe_offset=3 * i + 1]
            pr[unsafe_offset=i] = src[unsafe_offset=3 * i + 2]
    return bgr^


def _img32_to_np(img: Image2D[DType.float32]) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var out = np.empty(Python.tuple(img.height, img.width), dtype=np.float32)
    if img.size() > 0:
        var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(py=out.__array_interface__["data"][0]))
        var src = img.data.unsafe_ptr()
        for i in range(img.size()):
            dst[unsafe_offset=i] = src[unsafe_offset=i]
    return out


def _imgu8_to_np(img: Image2D[DType.uint8]) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var out = np.empty(Python.tuple(img.height, img.width), dtype=np.uint8)
    if img.size() > 0:
        var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(py=out.__array_interface__["data"][0]))
        var src = img.data.unsafe_ptr()
        for i in range(img.size()):
            dst[unsafe_offset=i] = src[unsafe_offset=i]
    return out


def _imgi32_to_np(img: Image2D[DType.int32]) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var out = np.empty(Python.tuple(img.height, img.width), dtype=np.int32)
    if img.size() > 0:
        var dst = Pointer[Int32, MutAnyOrigin](unsafe_from_address=Int(py=out.__array_interface__["data"][0]))
        var src = img.data.unsafe_ptr()
        for i in range(img.size()):
            dst[unsafe_offset=i] = src[unsafe_offset=i]
    return out


def _bgr32_to_np(bgr: ImageBGR32) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var h = bgr.height()
    var w = bgr.width()
    var out = np.empty(Python.tuple(h, w, 3), dtype=np.float32)
    if h * w > 0:
        var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(py=out.__array_interface__["data"][0]))
        var pb = bgr.b.data.unsafe_ptr()
        var pg = bgr.g.data.unsafe_ptr()
        var pr = bgr.r.data.unsafe_ptr()
        for i in range(h * w):
            dst[unsafe_offset=3 * i] = pb[unsafe_offset=i]
            dst[unsafe_offset=3 * i + 1] = pg[unsafe_offset=i]
            dst[unsafe_offset=3 * i + 2] = pr[unsafe_offset=i]
    return out


def _py_seq_to_f64_list(seq: PythonObject) raises -> List[Float64]:
    var n = len(seq)
    var out = List[Float64](capacity=n)
    for i in range(n):
        out.append(Float64(py=seq[i]))
    return out^


def _py_bytes_to_u8_list(data_obj: PythonObject) raises -> List[UInt8]:
    var np = Python.import_module("numpy")
    var arr = np.ascontiguousarray(np.frombuffer(data_obj, dtype=np.uint8), dtype=np.uint8)
    var n = Int(py=arr.size)
    var out = List[UInt8](length=n, fill=0)
    if n > 0:
        var src = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(py=arr.__array_interface__["data"][0]))
        var dst = out.unsafe_ptr()
        for i in range(n):
            dst[unsafe_offset=i] = src[unsafe_offset=i]
    return out^


# ---- focus & backend ----

def py_focus_map(img: PythonObject, measure: PythonObject, win: PythonObject, psf: PythonObject) raises -> PythonObject:
    return _img32_to_np(focus_map(_np_to_img32(img), String(py=measure), Int(py=win), Float64(py=psf)))


def py_brenner(img: PythonObject) raises -> PythonObject:
    return PythonObject(brenner(_np_to_img32(img)))


def py_tile_scores(img: PythonObject, grid: PythonObject, sigma: PythonObject) raises -> PythonObject:
    var scores = tile_scores(_np_to_img32(img), Int(py=grid), Float64(py=sigma))
    var py_list = Python.list()
    for i in range(len(scores)):
        py_list.append(Float64(scores[i]))
    return py_list


def py_guided_filter(
    p: PythonObject, w: PythonObject, g: PythonObject, r: PythonObject, eps: PythonObject
) raises -> PythonObject:
    return _img32_to_np(
        guided_filter_weighted(_np_to_img32(p), _np_to_img32(w), _np_to_img32(g), Int(py=r), Float32(Float64(py=eps)))
    )


def py_parity(a: PythonObject, b: PythonObject) raises -> PythonObject:
    var p = parity(_np_to_img32(a), _np_to_img32(b))
    return Python.tuple(p[0], p[1])


# ---- units & verdict ----

def py_units_canon(u: PythonObject) raises -> PythonObject:
    if u is Python.none():
        return PythonObject(canon(None))
    return PythonObject(canon(String(py=u)))


def py_units_is_um(u: PythonObject) raises -> PythonObject:
    if u is Python.none():
        return PythonObject(is_um(None))
    return PythonObject(is_um(String(py=u)))


def py_units_label(u: PythonObject) raises -> PythonObject:
    if u is Python.none():
        return PythonObject(label(None))
    return PythonObject(label(String(py=u)))


def py_verdict_summarize(rows: PythonObject) raises -> PythonObject:
    var n = len(rows)
    var results = List[CheckResult](capacity=n)
    for i in range(n):
        var r = rows[i]
        var ok_obj = r[4]
        var ok_opt: Optional[Bool] = None
        if ok_obj is not Python.none():
            ok_opt = Bool(py=ok_obj)
        results.append(from_row(String(py=r[0]), Int(py=r[1]), String(py=r[2]), String(py=r[3]), ok_opt))
    var s = summarize(results)
    var d = Python.dict()
    d["passed"] = s.passed
    d["failed"] = s.failed
    d["info"] = s.info
    d["errors"] = s.errors
    d["ok"] = s.ok()
    return d


# ---- optics & objectives ----

def py_objective_metrics(
    name: PythonObject,
    mag: PythonObject,
    na: PythonObject,
    imm_n: PythonObject,
    um_per_px: PythonObject,
    dz_um: PythonObject,
) raises -> PythonObject:
    var obj = Objective.make(String(py=name), Float64(py=mag), Float64(py=na), Float64(py=imm_n))
    obj.validate()
    var upx = Float64(py=um_per_px)
    var d = Python.dict()
    d["is_oil"] = obj.is_oil()
    d["nominal_um_per_px"] = obj.nominal_um_per_px()
    d["rayleigh_um"] = obj.rayleigh_um()
    d["lateral_cutoff_um"] = obj.lateral_cutoff_um()
    d["nyquist_pixel_um"] = obj.nyquist_pixel_um()
    d["optical_oversampling"] = obj.optical_oversampling(upx)
    d["dof_um"] = obj.dof_um()
    d["airy_sigma_um"] = obj.airy_sigma_um()
    d["half_angle_rad"] = obj.half_angle_rad()
    d["defocus_sigma_um"] = obj.defocus_sigma_um(Float64(py=dz_um))
    d["psf_sigma_px"] = obj.psf_sigma_px(upx)
    d["focus_window_px"] = obj.focus_window_px(upx)
    return d


def py_objectives_resolve(name: PythonObject) raises -> PythonObject:
    var objset = ObjectiveSet.default_set()
    var opt_name: Optional[String] = None
    if name is not Python.none():
        opt_name = String(py=name)
    var obj = resolve(opt_name, None, objset)
    var d = Python.dict()
    d["name"] = obj.name
    d["magnification"] = obj.magnification
    d["na"] = obj.na
    d["immersion_n"] = obj.immersion_n
    return d


# ---- distortion ----

def py_radial_undistort(img: PythonObject, k1: PythonObject, k2: PythonObject) raises -> PythonObject:
    var src = _np_to_img32(img)
    var model = RadialModel(src.height, src.width, Float64(py=k1), Float64(py=k2))
    return _img32_to_np(model.undistort(src))


def py_radial_distort_undistort_pts(
    h: PythonObject, w: PythonObject, k1: PythonObject, k2: PythonObject, pts: PythonObject
) raises -> PythonObject:
    var model = RadialModel(Int(py=h), Int(py=w), Float64(py=k1), Float64(py=k2))
    var n = len(pts)
    var dist_out = Python.list()
    var undist_out = Python.list()
    var j1_out = Python.list()
    var j2_out = Python.list()
    for i in range(n):
        var pt = Point2D(Float64(py=pts[i][0]), Float64(py=pts[i][1]))
        var dp = model.distort_point(pt)
        dist_out.append(Python.tuple(dp.x, dp.y))
        var u = model.undistort_point_with_jac(dp)
        undist_out.append(Python.tuple(u.u.x, u.u.y))
        j1_out.append(Python.tuple(u.du_dk1.x, u.du_dk1.y))
        j2_out.append(Python.tuple(u.du_dk2.x, u.du_dk2.y))
    var d = Python.dict()
    d["corner_displacement_px"] = model.corner_displacement_px()
    d["distorted"] = dist_out
    d["undistorted"] = undist_out
    d["du_dk1"] = j1_out
    d["du_dk2"] = j2_out
    return d


# ---- rollingshutter ----

def py_skew_matrix(vx: PythonObject, vy: PythonObject, rho: PythonObject, height: PythonObject) raises -> PythonObject:
    var M = skew_matrix(Float64(py=vx), Float64(py=vy), Float64(py=rho), Int(py=height))
    return Python.tuple(
        Python.tuple(M.a00, M.a01, M.tx),
        Python.tuple(M.a10, M.a11, M.ty),
    )


def py_deskew(img: PythonObject, vx: PythonObject, vy: PythonObject, rho: PythonObject) raises -> PythonObject:
    return _img32_to_np(deskew(_np_to_img32(img), Float64(py=vx), Float64(py=vy), Float64(py=rho)))


def py_deskew_points(
    pts: PythonObject, vx: PythonObject, vy: PythonObject, rho: PythonObject, height: PythonObject
) raises -> PythonObject:
    var n = len(pts)
    var plist = List[Point2D](capacity=n)
    for i in range(n):
        plist.append(Point2D(Float64(py=pts[i][0]), Float64(py=pts[i][1])))
    var res = deskew_points(plist, Float64(py=vx), Float64(py=vy), Float64(py=rho), Int(py=height))
    var out = Python.list()
    for i in range(len(res)):
        out.append(Python.tuple(res[i].x, res[i].y))
    return out


def py_estimate_readout_from_skews(pairs_obj: PythonObject) raises -> PythonObject:
    var n = len(pairs_obj)
    var pairs = List[PairSkew](capacity=n)
    for i in range(n):
        var p = pairs_obj[i]
        pairs.append(
            PairSkew(
                Float64(py=p[0]), Float64(py=p[1]), Float64(py=p[2]), Float64(py=p[3]),
                Float64(py=p[4]), Float64(py=p[5]), Float64(py=p[6]), Float64(py=p[7]),
                Int(py=p[8]),
            )
        )
    var est = estimate_readout_from_skews(pairs)
    var d = Python.dict()
    d["observable"] = est.observable
    d["rho"] = PythonObject(est.rho.value()) if est.rho else Python.none()
    d["rho_se"] = PythonObject(est.rho_se.value()) if est.rho_se else Python.none()
    d["residual_rms"] = PythonObject(est.residual_rms.value()) if est.residual_rms else Python.none()
    d["n_pairs"] = est.n_pairs
    d["n_low_dv"] = est.n_low_dv
    d["reason"] = est.reason
    return d


# ---- jpegq & jpegq_chroma ----

def py_parse_jpeg(data_obj: PythonObject) raises -> PythonObject:
    var buf = _py_bytes_to_u8_list(data_obj)
    var info = parse_jpeg(Span(buf))
    var q0 = estimated_quality(info, 0)
    var d = Python.dict()
    d["width"] = info.width
    d["height"] = info.height
    d["precision"] = info.precision
    d["restart_interval"] = info.restart_interval
    d["frame_type"] = info.frame_type
    d["n_components"] = len(info.components)
    d["estimated_quality"] = PythonObject(q0.value()) if q0 else Python.none()
    var comps = Python.list()
    for c in range(len(info.components)):
        comps.append(
            Python.tuple(info.components[c].id, info.components[c].h, info.components[c].v, info.components[c].tq)
        )
    d["components"] = comps
    return d


def py_ijg_table(q: PythonObject, is_luma: PythonObject, force_baseline: PythonObject) raises -> PythonObject:
    var t = ijg_table(Int(py=q), Bool(py=is_luma), Bool(py=force_baseline))
    var out = Python.list()
    for i in range(64):
        out.append(t[i])
    return out


def py_deblock(
    img: PythonObject, qtable: PythonObject, iters: PythonObject, grid: PythonObject, thr: PythonObject
) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var qflat = np.ascontiguousarray(qtable, dtype=np.int64).reshape(64)
    var qt = Array[Int, 64](fill=1)
    for i in range(64):
        qt[i] = Int(py=qflat[i])
    return _img32_to_np(deblock(_np_to_img32(img), qt, Int(py=iters), Int(py=grid), Float32(Float64(py=thr))))


def py_blockiness(img: PythonObject) raises -> PythonObject:
    return PythonObject(blockiness(_np_to_img32(img)))


def py_upsample_chroma(
    bgr: PythonObject, jpeg_bytes: PythonObject, guide_y: PythonObject, radius: PythonObject, eps: PythonObject
) raises -> PythonObject:
    var buf = _py_bytes_to_u8_list(jpeg_bytes)
    var info = parse_jpeg(Span(buf))
    var res = upsample_chroma(_np_to_bgr32(bgr), info, _np_to_img32(guide_y), Int(py=radius), Float32(Float64(py=eps)))
    return _bgr32_to_np(res)


# ---- flatfield ----

def py_flatfield_solve(
    h: PythonObject, w: PythonObject, pairs_obj: PythonObject
) raises -> PythonObject:
    var acc = FlatFieldAccumulator(Int(py=h), Int(py=w))
    var n_pairs = len(pairs_obj)
    acc.frames = n_pairs + 1
    for i in range(n_pairs):
        var item = pairs_obj[i]
        var xs = _py_seq_to_f64_list(item[0])
        var ys = _py_seq_to_f64_list(item[1])
        var lr = _py_seq_to_f64_list(item[2])
        acc.accumulate_pair(xs, ys, lr, Float64(py=item[3]), Float64(py=item[4]))
    var res = acc.solve()
    var d = Python.dict()
    d["gain"] = _img32_to_np(res.gain)
    d["residual_rms"] = res.residual_rms
    d["brightness_rms"] = res.brightness_rms
    d["pairs"] = res.pairs
    d["travel"] = res.travel
    d["isotropy"] = res.isotropy
    return d


# ---- chromatic ----

def py_chromatic_apply(
    bgr: PythonObject,
    scale_r: PythonObject,
    shift_r_x: PythonObject,
    shift_r_y: PythonObject,
    scale_b: PythonObject,
    shift_b_x: PythonObject,
    shift_b_y: PythonObject,
) raises -> PythonObject:
    var img = _np_to_bgr32(bgr)
    var ca = LateralCA(
        img.width(), img.height(),
        Float64(py=scale_r), Float64(py=shift_r_x), Float64(py=shift_r_y),
        Float64(py=scale_b), Float64(py=shift_b_x), Float64(py=shift_b_y),
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1, 10, True,
    )
    return _bgr32_to_np(ca.apply(img))


def py_chromatic_rescaled(
    w: PythonObject,
    h: PythonObject,
    scale_r: PythonObject,
    shift_r_x: PythonObject,
    shift_r_y: PythonObject,
    new_w: PythonObject,
    new_h: PythonObject,
) raises -> PythonObject:
    var ca = LateralCA(
        Int(py=w), Int(py=h),
        Float64(py=scale_r), Float64(py=shift_r_x), Float64(py=shift_r_y),
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1, 10, True,
    )
    var r = ca.rescaled(Int(py=new_w), Int(py=new_h))
    return Python.tuple(r.width, r.height, r.scale_r, r.shift_r_x, r.shift_r_y)


def py_chromatic_fit(pts: PythonObject, disp: PythonObject, rotation: PythonObject) raises -> PythonObject:
    var n = len(pts)
    var pl = List[Point2D](capacity=n)
    var dl = List[Point2D](capacity=n)
    for i in range(n):
        pl.append(Point2D(Float64(py=pts[i][0]), Float64(py=pts[i][1])))
        dl.append(Point2D(Float64(py=disp[i][0]), Float64(py=disp[i][1])))
    var res = fit_tile_displacements(pl, dl, Bool(py=rotation))
    var ps = Python.list()
    var us = Python.list()
    for i in range(len(res.params)):
        ps.append(res.params[i])
        us.append(res.uncertainties[i])
    return Python.tuple(ps, us)


# ---- edgemtf ----

def py_lsf_model(x: PythonObject, sigma: PythonObject, c: PythonObject, s: PythonObject) raises -> PythonObject:
    return PythonObject(lsf_model(Float64(py=x), Float64(py=sigma), Float64(py=c), Float64(py=s)))


def py_measure_edge(img: PythonObject) raises -> PythonObject:
    var r = measure_edge(_np_to_img64(img))
    var d = Python.dict()
    d["angle_deg"] = r.angle_deg
    d["orientation"] = r.orientation
    d["polarity"] = r.polarity
    d["edge_xy"] = Python.tuple(r.edge_x, r.edge_y)
    d["mtf50_cyc_per_px"] = r.mtf50_cyc_per_px
    d["psf_sigma_px"] = r.psf_sigma_px
    d["lsf_sigma_px"] = r.lsf_sigma_px
    d["edge_contrast"] = r.edge_contrast
    d["dark_level"] = r.dark_level
    d["bright_level"] = r.bright_level
    d["noise_sigma"] = r.noise_sigma
    d["snr"] = r.snr
    d["n_rows"] = r.n_rows
    d["span_px"] = r.span_px
    return d


# ---- response ----

def py_merge_hdr_luma(
    frames_obj: PythonObject,
    exposures_obj: PythonObject,
    lut_obj: PythonObject,
    obs_lo: PythonObject,
    obs_hi: PythonObject,
) raises -> PythonObject:
    var nf = len(frames_obj)
    var frames = List[Image2D[DType.uint8]](capacity=nf)
    for i in range(nf):
        frames.append(_np_to_imgu8(frames_obj[i]))
    var exps = _py_seq_to_f64_list(exposures_obj)
    var lut_f64 = _py_seq_to_f64_list(lut_obj)
    var lut = List[Float32](capacity=len(lut_f64))
    for i in range(len(lut_f64)):
        lut.append(Float32(lut_f64[i]))
    var lo_arr: Array[Int, 3] = [Int(py=obs_lo), 0, 0]
    var hi_arr: Array[Int, 3] = [Int(py=obs_hi), 0, 0]
    var curve = ResponseCurve(1, lut^, lo_arr, hi_arr, 128, 0.0)
    var res = merge_hdr_luma(frames, exps, curve)
    var d = Python.dict()
    d["radiance"] = _img32_to_np(res.radiance)
    d["weight"] = _img32_to_np(res.weight)
    d["unusable"] = _imgu8_to_np(res.unusable)
    d["gamma_equivalent"] = curve.gamma_equivalent()
    d["tonemapped"] = _imgu8_to_np(tonemap_for_display(res.radiance))
    return d


# ---- stacking ----

def py_immerkaer_sigma(img: PythonObject) raises -> PythonObject:
    return PythonObject(immerkaer_sigma(_np_to_img32(img)))


def py_stack_aligned(
    frames_obj: PythonObject, shifts_obj: PythonObject, ref_index: PythonObject, clip_sigma: PythonObject
) raises -> PythonObject:
    var nf = len(frames_obj)
    var frames = List[Image2D[DType.float32]](capacity=nf)
    var shifts = List[Point2D](capacity=nf)
    for i in range(nf):
        frames.append(_np_to_img32(frames_obj[i]))
        shifts.append(Point2D(Float64(py=shifts_obj[i][0]), Float64(py=shifts_obj[i][1])))
    var r = stack_aligned_frames(frames, shifts, Int(py=ref_index), None, Float64(py=clip_sigma))
    var d = Python.dict()
    d["image"] = _img32_to_np(r.image)
    d["count"] = _imgi32_to_np(r.count)
    d["valid"] = _imgu8_to_np(r.valid)
    d["common_box"] = Python.tuple(r.common_box[0], r.common_box[1], r.common_box[2], r.common_box[3])
    d["noise_sigma_single"] = r.noise_sigma_single
    d["noise_sigma_stack"] = r.noise_sigma_stack
    d["pixels_clipped_fraction"] = r.pixels_clipped_fraction
    var gs = Python.list()
    for i in range(len(r.gains)):
        gs.append(r.gains[i])
    d["gains"] = gs
    return d


# ---- linalg & simulator ----

def py_linalg_polyfit(x: PythonObject, y: PythonObject, deg: PythonObject) raises -> PythonObject:
    var c = polyfit_1d(_py_seq_to_f64_list(x), _py_seq_to_f64_list(y), Int(py=deg))
    var out = Python.list()
    for i in range(len(c)):
        out.append(c[i])
    return out


def py_linalg_rfft_mag(sig: PythonObject, npad: PythonObject) raises -> PythonObject:
    var m = rfft_magnitude(_py_seq_to_f64_list(sig), Int(py=npad))
    var out = Python.list()
    for i in range(len(m)):
        out.append(m[i])
    return out


def py_variable_blur(img: PythonObject, sigma: PythonObject) raises -> PythonObject:
    return _img32_to_np(variable_blur(_np_to_img32(img), _np_to_img32(sigma)))


def py_simulator_smoke(seed: PythonObject, w: PythonObject, h: PythonObject) raises -> PythonObject:
    var obj = Objective.make("10x / 0.25", 10.0, 0.25)
    var sim = SpecimenSimulator(Int(py=seed), obj, Int(py=w), Int(py=h))
    var rendered = sim.render(tremor=False, noise=False, breathing=False, blur=True)
    var traj = sim.sweep_trajectory(reversal=False, n_frames=12)
    var tlist = Python.list()
    for i in range(len(traj)):
        tlist.append(traj[i])
    var d = Python.dict()
    d["bgr"] = _bgr32_to_np(rendered[0])
    d["trajectory"] = tlist
    return d


@export
def PyInit__native_mojo() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("_native_mojo")
        m.def_function[py_focus_map]("focus_map")
        m.def_function[py_brenner]("brenner")
        m.def_function[py_tile_scores]("tile_scores")
        m.def_function[py_guided_filter]("guided_filter")
        m.def_function[py_parity]("parity")
        m.def_function[py_units_canon]("units_canon")
        m.def_function[py_units_is_um]("units_is_um")
        m.def_function[py_units_label]("units_label")
        m.def_function[py_verdict_summarize]("verdict_summarize")
        m.def_function[py_objective_metrics]("objective_metrics")
        m.def_function[py_objectives_resolve]("objectives_resolve")
        m.def_function[py_radial_undistort]("radial_undistort")
        m.def_function[py_radial_distort_undistort_pts]("radial_distort_undistort_pts")
        m.def_function[py_skew_matrix]("skew_matrix")
        m.def_function[py_deskew]("deskew")
        m.def_function[py_deskew_points]("deskew_points")
        m.def_function[py_estimate_readout_from_skews]("estimate_readout_from_skews")
        m.def_function[py_parse_jpeg]("parse_jpeg")
        m.def_function[py_ijg_table]("ijg_table")
        m.def_function[py_deblock]("deblock")
        m.def_function[py_blockiness]("blockiness")
        m.def_function[py_upsample_chroma]("upsample_chroma")
        m.def_function[py_flatfield_solve]("flatfield_solve")
        m.def_function[py_chromatic_apply]("chromatic_apply")
        m.def_function[py_chromatic_rescaled]("chromatic_rescaled")
        m.def_function[py_chromatic_fit]("chromatic_fit")
        m.def_function[py_lsf_model]("lsf_model")
        m.def_function[py_measure_edge]("measure_edge")
        m.def_function[py_merge_hdr_luma]("merge_hdr_luma")
        m.def_function[py_immerkaer_sigma]("immerkaer_sigma")
        m.def_function[py_stack_aligned]("stack_aligned")
        m.def_function[py_linalg_polyfit]("linalg_polyfit")
        m.def_function[py_linalg_rfft_mag]("linalg_rfft_mag")
        m.def_function[py_variable_blur]("variable_blur")
        m.def_function[py_simulator_smoke]("simulator_smoke")
        return m.finalize()
    except e:
        abort(String("error initializing _native_mojo: ", e))
