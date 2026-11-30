"""Optical model of microscope objectives: sampling, diffraction, depth of field and defocus blur."""

from std.algorithm import vectorize
from std.collections import List
from std.math import abs, asin, ceil, isfinite, sqrt, tan
from std.sys import simd_width_of
from .image import Image2D

comptime SENSOR_FULL_WIDTH_PX: Int = 1920
# Unverified fallback; real object-space scale must come from a stage-micrometer calibration.
comptime NOMINAL_SENSOR_PITCH_UM: Float64 = 3.0
comptime WAVELENGTH_UM: Float64 = 0.55

comptime MAG_MIN: Float64 = 0.5
comptime MAG_MAX: Float64 = 250.0
comptime N_MIN: Float64 = 1.0
comptime N_MAX: Float64 = 1.8


@fieldwise_init
struct Objective(Copyable, Movable, Writable):
    var name: String
    var magnification: Float64
    var na: Float64
    var immersion_n: Float64
    var cover: String
    var maker: String
    var series: String

    @staticmethod
    def make(
        name: StringSlice,
        magnification: Float64,
        na: Float64,
        immersion_n: Float64 = 1.0,
        cover: StringSlice = "",
        maker: StringSlice = "",
        series: StringSlice = "",
    ) -> Objective:
        return Objective(
            String(name),
            magnification,
            na,
            immersion_n,
            String(cover),
            String(maker),
            String(series),
        )

    def validate(self) raises:
        var stripped = String(self.name.strip())
        if stripped.byte_length() == 0 or stripped != self.name or len(stripped.codepoints()) > 60 or "|" in stripped:
            raise Error(String("invalid objective name: '", self.name, "'"))
        if not (isfinite(self.magnification) and isfinite(self.na) and isfinite(self.immersion_n)):
            raise Error(String("objective '", self.name, "' has non-finite optical parameter"))
        if self.magnification < MAG_MIN or self.magnification > MAG_MAX:
            raise Error(String("objective '", self.name, "' magnification out of range"))
        if self.immersion_n < N_MIN or self.immersion_n > N_MAX:
            raise Error(String("objective '", self.name, "' immersion index out of range"))
        if self.na <= 0.0 or self.na > self.immersion_n:
            raise Error(String("objective '", self.name, "' NA must satisfy 0 < NA <= immersion_n"))
        if len(self.cover.codepoints()) > 12:
            raise Error(String("objective '", self.name, "' cover-glass note exceeds 12 chars"))

    @always_inline
    def is_oil(self) -> Bool:
        return self.immersion_n > 1.0

    @always_inline
    def nominal_um_per_px(self, frame_width: Int = SENSOR_FULL_WIDTH_PX) -> Float64:
        return (
            NOMINAL_SENSOR_PITCH_UM
            / self.magnification
            * Float64(SENSOR_FULL_WIDTH_PX)
            / Float64(frame_width)
        )

    @always_inline
    def rayleigh_um(self) -> Float64:
        return 0.61 * WAVELENGTH_UM / self.na

    @always_inline
    def lateral_cutoff_um(self) -> Float64:
        return WAVELENGTH_UM / (2.0 * self.na)

    @always_inline
    def nyquist_pixel_um(self) -> Float64:
        return WAVELENGTH_UM / (4.0 * self.na)

    @always_inline
    def optical_oversampling(self, um_per_px: Float64) -> Float64:
        return self.nyquist_pixel_um() / um_per_px

    @always_inline
    def dof_um(self) -> Float64:
        var n = self.immersion_n
        return n * WAVELENGTH_UM / (self.na * self.na) + n * NOMINAL_SENSOR_PITCH_UM / (
            self.magnification * self.na
        )

    @always_inline
    def airy_sigma_um(self) -> Float64:
        return 0.21 * WAVELENGTH_UM / self.na

    @always_inline
    def half_angle_rad(self) -> Float64:
        return asin(min(0.999, self.na / self.immersion_n))

    @always_inline
    def defocus_sigma_um(self, dz_um: Float64) -> Float64:
        var geo = abs(dz_um) * (tan(self.half_angle_rad()) * 0.5)
        var airy = self.airy_sigma_um()
        return sqrt(airy * airy + geo * geo)

    def defocus_sigma_map_px(
        self,
        height_um: Image2D[DType.float32],
        focus_z_um: Float64,
        um_per_px: Float64,
    ) -> Image2D[DType.float32]:
        """Vectorized per-pixel defocus sigma in camera pixels."""
        var out = Image2D[DType.float32](height_um.height, height_um.width)
        var n = height_um.size()
        if n == 0:
            return out^
        var z_ptr = height_um.data.unsafe_ptr()
        var o_ptr = out.data.unsafe_ptr()
        var fz = Float32(focus_z_um)
        var k_geo = Float32(tan(self.half_angle_rad()) * 0.5)
        var airy2 = Float32(self.airy_sigma_um() * self.airy_sigma_um())
        var inv_px = Float32(1.0 / um_per_px)
        comptime W = simd_width_of[DType.float32]()

        def kernel[width: Int](i: Int) {imm z_ptr, imm o_ptr, imm fz, imm k_geo, imm airy2, imm inv_px}:
            var dz = z_ptr.unsafe_load[width=width](i) - fz
            var geo = abs(dz) * k_geo
            var sig_um = sqrt(airy2 + geo * geo)
            o_ptr.unsafe_store(i, sig_um * inv_px)

        vectorize[W](n, kernel)
        return out^

    @always_inline
    def psf_sigma_px(self, um_per_px: Float64) -> Float64:
        return max(0.5, self.airy_sigma_um() / um_per_px)

    @always_inline
    def focus_window_px(self, um_per_px: Float64) -> Int:
        var side = Int(ceil(6.0 * self.psf_sigma_px(um_per_px)))
        if side < 7:
            side = 7
        return side | 1


def builtin_objectives() -> List[Objective]:
    var out = List[Objective]()
    out.append(Objective.make("4x / 0.10", 4.0, 0.10))
    out.append(Objective.make("10x / 0.25", 10.0, 0.25))
    out.append(Objective.make("40x / 0.85", 40.0, 0.85))
    out.append(Objective.make("100x / 1.25 oil", 100.0, 1.25, 1.515))
    return out^


def leitz_npl_objectives() -> List[Objective]:
    var out = List[Objective]()
    out.append(Objective.make("NPL 5x / 0.09", 5.0, 0.09, 1.0, "∞/-", "Leitz Wetzlar", "NPL"))
    out.append(Objective.make("NPL 10x / 0.20", 10.0, 0.20, 1.0, "∞/-", "Leitz Wetzlar", "NPL"))
    out.append(Objective.make("NPL 20x / 0.40", 20.0, 0.40, 1.0, "∞/-", "Leitz Wetzlar", "NPL"))
    out.append(Objective.make("NPL Fluotar 50x / 0.85", 50.0, 0.85, 1.0, "∞/0", "Leitz Wetzlar", "NPL FLUOTAR"))
    return out^
