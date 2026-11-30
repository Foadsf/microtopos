"""Physics-based synthetic specimen and camera simulator in native Mojo."""

from std.collections import List
from std.math import cos, exp, floor, log, pi, sin, sqrt
from .image import Image2D, ImageBGR32, border_reflect, convolve_separable, gaussian_blur
from .optics import Objective


struct SeededRng(Copyable, ImplicitlyCopyable, Movable):
    """Deterministic Xoshiro256** PRNG seeded via SplitMix64."""

    var s0: UInt64
    var s1: UInt64
    var s2: UInt64
    var s3: UInt64

    def __init__(out self, seed: UInt64):
        var z = seed

        def splitmix(mut state: UInt64) -> UInt64:
            state += 0x9E3779B97F4A7C15
            var x = state
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
            x = (x ^ (x >> 27)) * 0x94D049BB133111EB
            return x ^ (x >> 31)

        self.s0 = splitmix(z)
        self.s1 = splitmix(z)
        self.s2 = splitmix(z)
        self.s3 = splitmix(z)

    @always_inline
    def next_u64(mut self) -> UInt64:
        var r = self.s1 * 5
        var res = ((r << 7) | (r >> 57)) * 9
        var t = self.s1 << 17
        self.s2 ^= self.s0
        self.s3 ^= self.s1
        self.s1 ^= self.s2
        self.s0 ^= self.s3
        self.s2 ^= t
        self.s3 = (self.s3 << 45) | (self.s3 >> 19)
        return res

    @always_inline
    def uniform01(mut self) -> Float64:
        return Float64(self.next_u64() >> 11) * (1.0 / 9007199254740992.0)

    @always_inline
    def uniform(mut self, lo: Float64, hi: Float64) -> Float64:
        return lo + (hi - lo) * self.uniform01()

    @always_inline
    def randint(mut self, lo: Int, hi: Int) -> Int:
        return lo + Int(self.next_u64() % UInt64(hi - lo))

    @always_inline
    def normal(mut self, mean: Float64 = 0.0, std: Float64 = 1.0) -> Float64:
        var u1 = max(self.uniform01(), 1e-15)
        var u2 = self.uniform01()
        return mean + std * sqrt(-2.0 * log(u1)) * cos(2.0 * pi * u2)


@fieldwise_init
struct FrameTruth(Copyable, ImplicitlyCopyable, Movable, Writable):
    var stage_x_um: Float64
    var stage_y_um: Float64
    var focus_z_um: Float64
    var shift_x_px: Float64
    var shift_y_px: Float64
    var breathing_scale: Float64


def variable_blur(img: Image2D[DType.float32], sigma: Image2D[DType.float32]) -> Image2D[DType.float32]:
    """Spatially varying Gaussian blur via log-spaced uniform blur bank interpolation."""
    if img.size() == 0:
        return Image2D[DType.float32](img.height, img.width)
    var s_lo = Float64(sigma.data[0])
    var s_hi = s_lo
    for i in range(1, sigma.size()):
        var v = Float64(sigma.data[i])
        s_lo = min(s_lo, v)
        s_hi = max(s_hi, v)
    s_hi = min(s_hi, 40.0)

    var levels = List[Float32]()
    levels.append(Float32(s_lo))
    while Float64(levels[len(levels) - 1]) < s_hi:
        levels.append(Float32(Float64(levels[len(levels) - 1]) * 1.35 + 0.15))

    var bank = List[Image2D[DType.float32]](capacity=len(levels))
    for k in range(len(levels)):
        bank.append(gaussian_blur(img, max(Float64(levels[k]), 0.3), reflect_101=True))
    if len(levels) == 1:
        return bank[0].copy()

    var out = Image2D[DType.float32](img.height, img.width)
    var n_lev = len(levels)
    var lo_l = levels[0]
    var hi_l = levels[n_lev - 1]
    for i in range(img.size()):
        var sv = min(max(sigma.data[i], lo_l), hi_l)
        var idx = 0
        while idx + 1 < n_lev - 1 and levels[idx + 1] < sv:
            idx += 1
        var a = (sv - levels[idx]) / (levels[idx + 1] - levels[idx])
        out.data[i] = (Float32(1.0) - a) * bank[idx].data[i] + a * bank[idx + 1].data[i]
    return out^


struct SpecimenSimulator(Copyable, Movable):
    var seed: Int
    var rng: SeededRng
    var objective: Objective
    var out_w: Int
    var out_h: Int
    var um_per_px: Float64
    var world_um_per_px: Float64
    var world_w: Int
    var world_h: Int
    var dark_level: Float64
    var gain: Float64
    var read_noise: Float64
    var shot_k: Float64
    var tremor_px: Float64
    var breathing_per_um: Float64
    var flicker: Float64
    var stage_x_um: Float64
    var stage_y_um: Float64
    var focus_z_um: Float64
    var world_height: Image2D[DType.float32]
    var world_albedo: Image2D[DType.float32]
    var world_albedo_pf: Image2D[DType.float32]
    var world_height_pf: Image2D[DType.float32]
    var vignette: Image2D[DType.float32]

    def __init__(
        out self,
        seed: Int,
        objective: Objective,
        out_w: Int = 640,
        out_h: Int = 360,
        textureless_patch: Bool = False,
        world_margin: Float64 = 2.2,
    ):
        self.seed = seed
        self.rng = SeededRng(UInt64(seed))
        self.objective = objective.copy()
        self.out_w = out_w
        self.out_h = out_h
        self.um_per_px = objective.nominal_um_per_px(out_w)
        self.world_um_per_px = self.um_per_px * 0.5
        self.world_w = Int(Float64(out_w) * 2.0 * world_margin)
        self.world_h = Int(Float64(out_h) * 2.0 * world_margin)

        self.dark_level = self.rng.uniform(3.0, 16.0)
        self.gain = self.rng.uniform(0.75, 1.2)
        self.read_noise = self.rng.uniform(0.8, 2.5)
        self.shot_k = self.rng.uniform(0.05, 0.2)
        self.tremor_px = self.rng.uniform(0.1, 0.45)
        self.breathing_per_um = self.rng.uniform(2e-4, 1.5e-3) / max(objective.dof_um(), 1e-3)
        self.flicker = self.rng.uniform(0.002, 0.01)
        self.stage_x_um = 0.0
        self.stage_y_um = 0.0
        self.focus_z_um = 0.0

        var ww = self.world_w
        var wh = self.world_h
        var px = self.world_um_per_px
        var fov_um = Float64(out_w) * self.um_per_px

        var n_grains = self.rng.randint(60, 140)
        var seed_y = List[Float64](capacity=n_grains)
        var seed_x = List[Float64](capacity=n_grains)
        var g_h = List[Float32](capacity=n_grains)
        var g_a = List[Float32](capacity=n_grains)
        for _ in range(n_grains):
            seed_y.append(self.rng.uniform(0.0, Float64(wh)))
            seed_x.append(self.rng.uniform(0.0, Float64(ww)))
            g_h.append(Float32(self.rng.normal(0.0, 0.25)))
            g_a.append(Float32(self.rng.uniform(0.45, 0.85)))

        var gid = Image2D[DType.int32](wh, ww, 0)
        for gy in range(0, wh, 4):
            for gx in range(0, ww, 4):
                var best_g = 0
                var best_d2 = 1e300
                var fy = Float64(gy)
                var fx = Float64(gx)
                for g in range(n_grains):
                    var dy = fy - seed_y[g]
                    var dx = fx - seed_x[g]
                    var d2 = dy * dy + dx * dx
                    if d2 < best_d2:
                        best_d2 = d2
                        best_g = g
                for dy in range(4):
                    if gy + dy >= wh:
                        break
                    for dx in range(4):
                        if gx + dx >= ww:
                            break
                        gid.set(gy + dy, gx + dx, Int32(best_g))

        var edges = Image2D[DType.float32](wh, ww, 0.0)
        var raw_gh = Image2D[DType.float32](wh, ww, 0.0)
        for y in range(wh):
            for x in range(ww):
                var g = Int(gid.get(y, x))
                raw_gh.set(y, x, g_h[g])
                var diff_y = (y > 0) and (gid.get(y, x) != gid.get(y - 1, x))
                var diff_x = (x > 0) and (gid.get(y, x) != gid.get(y, x - 1))
                if diff_y or diff_x:
                    edges.set(y, x, Float32(1.0))
        var boundary = gaussian_blur(edges, 1.2, reflect_101=True)
        var h_map = gaussian_blur(raw_gh, 2.0, reflect_101=True)

        var k_wave = 2.0 * pi / (fov_um * self.rng.uniform(0.6, 1.2))
        var ph1 = self.rng.uniform(0.0, 6.0)
        var ph2 = self.rng.uniform(0.0, 6.0)
        var ang = self.rng.uniform(0.0, pi)
        var ca = cos(ang)
        var sa = sin(ang)
        var c0 = 0.5 * (Float64(ww - 1) * px * ca + Float64(wh - 1) * px * sa)
        var scar_inv = 1.0 / (2.0 * (0.12 * fov_um) * (0.12 * fov_um))
        var scar_k = 2.0 * pi / (0.02 * fov_um)

        var n_pits = self.rng.randint(8, 20)
        var pit_y = List[Float64](capacity=n_pits)
        var pit_x = List[Float64](capacity=n_pits)
        var pit_inv2r2 = List[Float64](capacity=n_pits)
        for _ in range(n_pits):
            pit_y.append(self.rng.uniform(0.0, Float64(wh)))
            pit_x.append(self.rng.uniform(0.0, Float64(ww)))
            var rad = self.rng.uniform(0.01, 0.03) * fov_um / px
            pit_inv2r2.append(1.0 / (2.0 * rad * rad))

        var scar_img = Image2D[DType.float32](wh, ww, 0.0)
        var h_sum: Float64 = 0.0
        for y in range(wh):
            var uy = Float64(y) * px
            for x in range(ww):
                var ux = Float64(x) * px
                var hv = Float64(h_map.get(y, x))
                hv += 0.35 * sin(k_wave * ux + ph1) * cos(0.8 * k_wave * uy + ph2)
                var rot = ux * ca + uy * sa
                var sc = exp(-((rot - c0) * (rot - c0)) * scar_inv)
                scar_img.set(y, x, Float32(sc))
                hv += -0.45 * sc + 0.08 * sc * sin(rot * scar_k)
                for p in range(n_pits):
                    var dy = Float64(y) - pit_y[p]
                    var dx = Float64(x) - pit_x[p]
                    hv -= 0.3 * exp(-(dy * dy + dx * dx) * pit_inv2r2[p])
                hv -= 0.05 * Float64(boundary.get(y, x))
                h_map.set(y, x, Float32(hv))
                h_sum += hv

        var h_mean = h_sum / Float64(wh * ww)
        var h_var: Float64 = 0.0
        for i in range(h_map.size()):
            var d = Float64(h_map.data[i]) - h_mean
            h_var += d * d
        var h_std = sqrt(h_var / Float64(h_map.size())) + 1e-6
        var relief = min(max(4.0 * objective.dof_um(), 1.5), 120.0)
        var h_scale = (relief * 0.25) / h_std
        for i in range(h_map.size()):
            h_map.data[i] = Float32((Float64(h_map.data[i]) - h_mean) * h_scale)
        self.world_height = h_map^

        var alb = Image2D[DType.float32](wh, ww, 0.0)
        for i in range(alb.size()):
            var g = Int(gid.data[i])
            alb.data[i] = g_a[g] * (Float32(1.0) - Float32(0.45) * boundary.data[i]) - Float32(0.12) * scar_img.data[i]
        var scales: Array[Float64, 3] = [1.0, 2.0, 4.0]
        var amps: Array[Float64, 3] = [0.10, 0.08, 0.06]
        for k in range(3):
            var noise = Image2D[DType.float32](wh, ww, 0.0)
            for i in range(noise.size()):
                noise.data[i] = Float32(self.rng.normal(0.0, 1.0))
            var sm = gaussian_blur(noise, scales[k], reflect_101=True)
            var m_s: Float64 = 0.0
            for i in range(sm.size()):
                m_s += Float64(sm.data[i])
            m_s /= Float64(sm.size())
            var v_s: Float64 = 0.0
            for i in range(sm.size()):
                var dv = Float64(sm.data[i]) - m_s
                v_s += dv * dv
            var sd = sqrt(v_s / Float64(sm.size())) + 1e-6
            var fac = Float32(amps[k] / sd)
            for i in range(alb.size()):
                alb.data[i] += sm.data[i] * fac

        if textureless_patch:
            var cy = wh // 2
            var cx = ww // 2
            var hh = out_h // 3
            var hw_p = out_w // 3
            for y in range(cy - hh, cy + hh):
                for x in range(cx - hw_p, cx + hw_p):
                    alb.set(y, x, Float32(0.7))

        var deriv: List[Float32] = [-1.0, 0.0, 1.0]
        var smooth: List[Float32] = [1.0, 2.0, 1.0]
        var dhx = convolve_separable[reflect_101=True](self.world_height, deriv, smooth)
        var dhy = convolve_separable[reflect_101=True](self.world_height, smooth, deriv)
        var inv_8px = Float32(1.0 / (8.0 * px))
        for i in range(alb.size()):
            var slope = (dhx.data[i] + dhy.data[i]) * inv_8px
            var shade = min(max(Float32(1.0) + Float32(0.1) * slope, Float32(0.6)), Float32(1.4))
            alb.data[i] = min(max(alb.data[i] * shade * Float32(200.0), Float32(10.0)), Float32(240.0))

        self.world_albedo = alb^
        self.world_albedo_pf = gaussian_blur(self.world_albedo, 1.0, reflect_101=True)
        self.world_height_pf = gaussian_blur(self.world_height, 1.0, reflect_101=True)

        var vig = Image2D[DType.float32](out_h, out_w, 1.0)
        var v_str = self.rng.uniform(0.15, 0.3)
        for y in range(out_h):
            var vy = -1.0 + 2.0 * Float64(y) / Float64(max(out_h - 1, 1))
            for x in range(out_w):
                var vx = -1.0 + 2.0 * Float64(x) / Float64(max(out_w - 1, 1))
                vig.set(y, x, Float32(min(max(1.0 - v_str * (vx * vx * 0.8 + vy * vy), 0.5), 1.0)))
        self.vignette = vig^

    def _sample_world(
        self,
        world: Image2D[DType.float32],
        scale: Float64,
        shift_x: Float64,
        shift_y: Float64,
        sx_um: Float64,
        sy_um: Float64,
    ) -> Image2D[DType.float32]:
        var s = (self.um_per_px / self.world_um_per_px) / scale
        var cx = Float64(self.world_w) * 0.5 + sx_um / self.world_um_per_px
        var cy = Float64(self.world_h) * 0.5 + sy_um / self.world_um_per_px
        var u0 = Float64(self.out_w - 1) * 0.5 + shift_x
        var v0 = Float64(self.out_h - 1) * 0.5 + shift_y
        var tx = cx - s * u0
        var ty = cy - s * v0
        var out = Image2D[DType.float32](self.out_h, self.out_w)
        var h = self.out_h
        var w = self.out_w
        var o_ptr = out.data.unsafe_ptr()

        for y in range(h):
            var wy = s * Float64(y) + ty
            var y0 = Int(floor(wy))
            var fy = Float32(wy - Float64(y0))
            var r0 = border_reflect(y0, world.height)
            var r1 = border_reflect(y0 + 1, world.height)
            var off = y * w
            for x in range(w):
                var wx = s * Float64(x) + tx
                var x0 = Int(floor(wx))
                var fx = Float32(wx - Float64(x0))
                var c0 = border_reflect(x0, world.width)
                var c1 = border_reflect(x0 + 1, world.width)
                var top = world.get(r0, c0) + fx * (world.get(r0, c1) - world.get(r0, c0))
                var bot = world.get(r1, c0) + fx * (world.get(r1, c1) - world.get(r1, c0))
                o_ptr[unsafe_offset=off + x] = top + fy * (bot - top)

        return out^

    def truth_patch(self) -> Tuple[Image2D[DType.float32], Image2D[DType.float32]]:
        var alb = self._sample_world(self.world_albedo_pf, 1.0, 0.0, 0.0, self.stage_x_um, self.stage_y_um)
        var ht = self._sample_world(self.world_height_pf, 1.0, 0.0, 0.0, self.stage_x_um, self.stage_y_um)
        return (alb^, ht^)

    def render(
        mut self,
        tremor: Bool = True,
        noise: Bool = True,
        breathing: Bool = True,
        blur: Bool = True,
    ) -> Tuple[ImageBGR32, FrameTruth]:
        var sx = self.rng.normal(0.0, self.tremor_px) if tremor else 0.0
        var sy = self.rng.normal(0.0, self.tremor_px) if tremor else 0.0
        var scale = (1.0 + self.breathing_per_um * self.focus_z_um) if breathing else 1.0
        var alb = self._sample_world(self.world_albedo_pf, scale, sx, sy, self.stage_x_um, self.stage_y_um)
        var img = alb.copy()
        if blur:
            var z = self._sample_world(self.world_height_pf, scale, sx, sy, self.stage_x_um, self.stage_y_um)
            var sig = self.objective.defocus_sigma_map_px(z, self.focus_z_um, self.um_per_px)
            img = variable_blur(alb, sig)
        var flick = 1.0 + (self.rng.normal(0.0, self.flicker) if noise else 0.0)
        var bgr = ImageBGR32(self.out_h, self.out_w)
        for i in range(img.size()):
            var v = Float64(img.data[i]) * Float64(self.vignette.data[i]) * self.gain * flick + self.dark_level
            if noise:
                var sd = sqrt(self.read_noise * self.read_noise + self.shot_k * max(v, 0.0))
                v += self.rng.normal(0.0, 1.0) * sd
            var u8 = Float32(Int(min(max(v + 0.5, 0.0), 255.0)))
            bgr.b.data[i] = Float32(Int(min(max(Float64(u8) * 0.93, 0.0), 255.0)))
            bgr.g.data[i] = u8
            bgr.r.data[i] = Float32(Int(min(max(Float64(u8) * 1.05, 0.0), 255.0)))
        var truth = FrameTruth(self.stage_x_um, self.stage_y_um, self.focus_z_um, sx, sy, scale)
        return (bgr^, truth)

    def sweep_trajectory(mut self, reversal: Bool = False, n_frames: Optional[Int] = None) -> List[Float64]:
        var tp = self.truth_patch()
        var hz = tp[1].copy()
        var zmin = Float64(hz.data[0])
        var zmax = zmin
        for i in range(1, hz.size()):
            var v = Float64(hz.data[i])
            zmin = min(zmin, v)
            zmax = max(zmax, v)
        var dof = self.objective.dof_um()
        var z0 = zmin - 3.0 * dof * self.rng.uniform(0.8, 1.2)
        var z1 = zmax + 3.0 * dof * self.rng.uniform(0.8, 1.2)
        if self.rng.uniform01() < 0.5:
            var tmp = z0
            z0 = z1
            z1 = tmp
        var n = n_frames.value() if n_frames else self.rng.randint(40, 70)
        var amp = self.rng.uniform(0.2, 0.6)
        var freq = self.rng.uniform(0.5, 2.0)
        var ph = self.rng.uniform(0.0, 1.0)
        var tp_c = self.rng.uniform(0.3, 0.7)
        var tp_w = self.rng.uniform(0.02, 0.05)

        var cum = List[Float64](length=n, fill=0.0)
        for i in range(1, n):
            var ti = Float64(i) / Float64(n - 1)
            var vel = 1.0 + amp * sin(2.0 * pi * (freq * ti + ph))
            vel *= 1.0 - 0.95 * exp(-((ti - tp_c) / tp_w) * ((ti - tp_c) / tp_w))
            cum[i] = cum[i - 1] + max(vel, 0.02)
        var z = List[Float64](capacity=n + n // 2)
        var denom = cum[n - 1]
        for i in range(n):
            z.append(z0 + (z1 - z0) * cum[i] / denom)
        if reversal:
            var lo_m = max(8, Int(Float64(n) * 0.25))
            var hi_m = max(9, Int(Float64(n) * 0.50))
            var m = self.rng.randint(lo_m, hi_m)
            var sc = self.rng.uniform(0.8, 1.2)
            var z_last = z[n - 1]
            for k in range(1, m + 1):
                z.append(z_last - (z1 - z0) * Float64(k) / Float64(n) * sc)
        return z^
