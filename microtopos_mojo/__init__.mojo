"""Native Mojo compute package for MicroTopos."""

from .backend import PARITY_REL_L2, parity
from .chromatic import LateralCA, channel_is_significant, fit_tile_displacements, tile_origins
from .distortion import Point2D, RadialModel, UndistortSample
from .edgemtf import EdgeMTFResult, lsf_model, measure_edge, mtf50_to_lp_per_mm
from .flatfield import FlatFieldAccumulator, FlatFieldResult
from .focus import (
    MEASURE_DOG,
    MEASURE_SML,
    MEASURE_TENENGRAD,
    MEASURE_VOLLATH_F4,
    MEASURE_VOLLATH_F5,
    brenner,
    focus_map,
    guided_filter_weighted,
    tile_scores,
)
from .image import Image2D, ImageBGR32, box_filter, convolve_separable, gaussian_blur
from .jpegq import JpegComponent, JpegInfo, bgr_to_ycbcr, blockiness, deblock, ijg_table, parse_jpeg, ycbcr_to_bgr
from .jpegq_chroma import estimated_quality, ijg_fit, upsample_chroma
from .linalg import invert_dense, mad_sigma_f64, median_f64, percentile_f64, polyfit_1d, rfft_magnitude, solve_dense
from .objectives import ObjectiveSet, problems, resolve, validate
from .optics import Objective, builtin_objectives, leitz_npl_objectives
from .response import HDRMergeResult, ResponseCurve, finish_channel, hat_weights, merge_hdr_luma, tonemap_for_display
from .rollingshutter import (
    Affine2x3,
    PairSkew,
    ReadoutEstimate,
    deskew,
    deskew_points,
    estimate_readout_from_skews,
    skew_matrix,
)
from .simulator import FrameTruth, SpecimenSimulator, variable_blur
from .stacking import StackResult, immerkaer_sigma, stack_aligned_frames, warp_translation_lanczos4_masked
from .units import FRAMES, UM, canon, is_um, label
from .verdict import CheckResult, Status, Summary, from_row, normalize, summarize
