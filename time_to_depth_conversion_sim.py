"""General-audience animation: Why We Need Time-to-Depth Conversion.

Plain-language visual explanation designed to slot cleanly into
``seismic_presentation.py`` (via ``_StorySceneProxy`` / ``StoryPartSpec``),
focusing on *why* even a clean, de-blurred, stacked, and migrated seismic
picture still misleads us until we convert its vertical axis from **Echo Time
(Seconds)** into **True Depth (Meters / Kilometers)**.

Story arc (``TimeToDepthConversionSim``):
1. **A Stopwatch Is Not a Ruler (Stretched & Squashed Layers)**: Microphones
   record *seconds* of round-trip listening time, while drills measure *meters*.
   Sending a live sound pulse through `1,000 m` of slow mud (`2.0 km/s`),
   `1,000 m` of fast hard rock (`4.0 km/s`), and `500 m` of slow sand (`2.0 km/s`)
   shows why slow rock stretches out in time (`1.00 s`), fast rock squashes in
   half (`0.50 s`), and `500 m` of slow sand looks identical in thickness to
   `1,000 m` of fast rock!
2. **Sideways Speed Changes Invent Fake Hills & Bowls**: Over a **100% flat**
   rock layer (`2.0 km` deep), a fast salt pod (`4.3 km/s`) lets echoes return
   early (pulling wiggles **up** into a **Fake Hill**), while a slow gas pocket
   (`1.5 km/s`) delays echoes (pushing wiggles **down** into a **Fake Bowl**).
   Drilling that promising "hill" on the Time section hits flat, empty rock!
3. **How Time-to-Depth Conversion Fixes the Picture**: Combines a 2D Rock-Speed
   Map with exact meter markers from a Calibration Well using the plain rule
   ``Real Depth = (Round-Trip Time / 2) * Rock Speed`` — stretching fast zones
   down and lifting slow zones up so the warped Time section morphs smoothly
   into the true flat `2.0 km` Depth section.
4. **Why Drills Need It — Shifted Trap Peaks**: Even over a real oil/gas dome
   that has already been migrated, a fast rock overhang on one side shifts the
   *apparent peak in Time* sideways away from the *true shallowest peak in
   Meters*. Drilling the Time Peak misses into wet flank rock below the water
   line, whereas drilling the Depth Peak hits the true crest of the trap.

Standalone render commands:
    manim -pql time_to_depth_conversion_sim.py TimeToDepthConversionSim
    manim -qh time_to_depth_conversion_sim.py TimeToDepthConversionSim

Integration into ``seismic_presentation.py`` (e.g. right after Migration):
    from time_to_depth_conversion_sim import TimeToDepthConversionSim
    # Add to STORY_PARTS:
    # StoryPartSpec(12, "Why We Need Time-to-Depth Conversion", TimeToDepthConversionSim),
"""

from manim import *
import numpy as np


# =============================================================================
# COLORMAP & UPSAMPLING HELPERS (UNIFIED WITH PRESENTATION PALETTE)
# =============================================================================
def _bilinear_upsample(arr: np.ndarray, scale: int = 4) -> np.ndarray:
    """Pure-NumPy 2D bilinear upsampling so speed maps render smooth without blocks."""
    if scale <= 1:
        return arr
    h, w = arr.shape
    yi = np.linspace(0.0, h - 1.0, h * scale)
    xi = np.linspace(0.0, w - 1.0, w * scale)
    y0 = np.floor(yi).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    wy = (yi - y0)[:, None]
    x0 = np.floor(xi).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    wx = (xi - x0)[None, :]
    top = arr[y0][:, x0] * (1.0 - wx) + arr[y0][:, x1] * wx
    bot = arr[y1][:, x0] * (1.0 - wx) + arr[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy


def velocity_to_rgb(
    v_kms: np.ndarray, vmin: float = 1.48, vmax: float = 4.35, scale: int = 4
) -> np.ndarray:
    """Maps a 2D rock-speed field (km/s) to the presentation's dark geophysical palette.

    Color progression (slow -> background -> fast):
      1.5 km/s (slow gas / soft mud) : luminous cyan    (#24D6F2)
      2.0 km/s (cool overburden)     : deep ocean blue  (#154273)
      2.4 km/s (normal background)   : dark slate teal  (#1C585E)
      3.4 km/s (stiff rock)          : warm bronze      (#A6782A)
      4.3 km/s (fast salt / chalk)   : bright gold      (#F8A826)
    """
    up = _bilinear_upsample(v_kms.astype(np.float32), scale=scale)
    u = np.clip((up - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)

    stops = np.array([0.0, 0.20, 0.38, 0.72, 1.0], dtype=np.float32)
    r_s = np.array([36.0, 21.0, 28.0, 166.0, 248.0], dtype=np.float32)
    g_s = np.array([214.0, 66.0, 88.0, 120.0, 168.0], dtype=np.float32)
    b_s = np.array([242.0, 115.0, 94.0, 42.0, 38.0], dtype=np.float32)

    r = np.interp(u, stops, r_s)
    g = np.interp(u, stops, g_s)
    b = np.interp(u, stops, b_s)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


# =============================================================================
# EXACT TRAVEL-TIME & DEPTH-CONVERSION PHYSICS ENGINE
# =============================================================================
class TimeToDepthModel:
    """Precomputes exact physical two-way travel times T(x, z) and depth mappings Z(x, t)."""

    def __init__(self):
        self._build_act1_column_model()
        self._build_act2_flat_floor_anomaly_model()
        self._build_act4_shifted_crest_trap_model()

    @staticmethod
    def _ricker(tau: np.ndarray, f0: float) -> np.ndarray:
        arg = (np.pi * f0 * tau) ** 2
        return (1.0 - 2.0 * arg) * np.exp(-arg)

    # -------------------------------------------------------------------------
    # Model A (Act 1): 1D Equal-Meter Layers vs. Stretched/Squashed Seconds
    # -------------------------------------------------------------------------
    def _build_act1_column_model(self):
        self.z1_max = 3.0  # km (3,000 m total column)
        self.t1_max = 2.40  # s total listening window

        # Boundaries at 1,000 m (1.0 km), 2,000 m (2.0 km), and 2,500 m (2.5 km)
        self.col_edges_km = [0.0, 1.0, 2.0, 2.5, 3.0]
        self.col_speeds_kms = [2.0, 4.0, 2.0, 2.5]
        self.col_names = [
            "Slow Soft Mud",
            "Fast Hard Rock",
            "Slow Sand",
            "Deep Basement",
        ]
        self.col_colors = ["#1E3F66", "#6D5324", "#1B5E5A", "#283242"]

        # Exact cumulative two-way echo times at each boundary:
        #   0.0 km -> 0.00 s
        #   1.0 km -> 1.00 s  (1,000 m @ 2,000 m/s -> 1.00 s round-trip)
        #   2.0 km -> 1.50 s  (1,000 m @ 4,000 m/s -> 0.50 s round-trip!)
        #   2.5 km -> 2.00 s  (  500 m @ 2,000 m/s -> 0.50 s round-trip!)
        #   3.0 km -> 2.40 s
        self.col_twt_edges = [0.0]
        for k in range(4):
            dz = self.col_edges_km[k + 1] - self.col_edges_km[k]
            self.col_twt_edges.append(
                round(self.col_twt_edges[-1] + 2.0 * dz / self.col_speeds_kms[k], 4)
            )
        self.col_oneway_edges = [0.5 * t for t in self.col_twt_edges]

        # Boundary reflection spikes at 1,000 m, 2,000 m, 2,500 m
        self.col_refl_z = [1.0, 2.0, 2.5]
        self.col_refl_twt = [1.00, 1.50, 2.00]
        self.col_refl_amps = [+0.48, -0.52, +0.36]

        # Dense 1D seismic trace in listening time t in [0, 2.40 s]
        self.nt1 = 360
        self.t1_axis = np.linspace(0.0, self.t1_max, self.nt1)
        self.trace_1d_time = np.zeros(self.nt1, dtype=np.float64)
        for t0, amp in zip(self.col_refl_twt, self.col_refl_amps):
            self.trace_1d_time += amp * self._ricker(self.t1_axis - t0, f0=11.5)

    def oneway_depth_at_time(self, t_oneway: float) -> float:
        """Exact depth z (km) of a downgoing pulse at elapsed time t_oneway (s)."""
        if t_oneway <= 0.0:
            return 0.0
        for k in range(4):
            t_a, t_b = self.col_oneway_edges[k], self.col_oneway_edges[k + 1]
            if t_oneway <= t_b:
                z_a = self.col_edges_km[k]
                return z_a + (t_oneway - t_a) * self.col_speeds_kms[k]
        return self.z1_max

    def echo_depth_at_time(self, boundary_idx: int, t_now: float) -> float | None:
        """Exact depth z (km) of an upgoing echo from boundary_idx (0, 1, or 2) at t_now."""
        t_hit = self.col_oneway_edges[boundary_idx + 1]
        t_surf = self.col_twt_edges[boundary_idx + 1]
        if t_now < t_hit or t_now > t_surf:
            return None
        # Symmetry of 1D vertical round-trip path: depth at t_now equals downgoing depth at (t_surf - t_now)
        return self.oneway_depth_at_time(t_surf - t_now)

    # -------------------------------------------------------------------------
    # Model B (Acts 2 & 3): Flat 2.0 km Layer Under Fast Salt & Slow Gas Pocket
    # -------------------------------------------------------------------------
    def _build_act2_flat_floor_anomaly_model(self):
        self.nu_b = 180
        self.nz_b = 240
        self.z_max_b = 3.0  # km
        self.t_max_b = 2.75  # s

        self.u_b = np.linspace(0.0, 1.0, self.nu_b)
        self.z_b = np.linspace(0.0, self.z_max_b, self.nz_b)
        dz = self.z_b[1] - self.z_b[0]
        U, Z = np.meshgrid(self.u_b, self.z_b)

        # Background rock speed + Fast Salt Pod (left, u=0.28) + Slow Gas Pocket (right, u=0.72)
        v_bg = 2.20 + 0.22 * (Z / self.z_max_b)
        self.salt_u, self.salt_z, self.salt_su, self.salt_sz = 0.28, 1.18, 0.125, 0.34
        self.gas_u, self.gas_z, self.gas_su, self.gas_sz = 0.72, 1.18, 0.125, 0.34

        salt_term = 2.08 * np.exp(
            -(((U - self.salt_u) / self.salt_su) ** 2 + ((Z - self.salt_z) / self.salt_sz) ** 2)
        )
        gas_term = -0.78 * np.exp(
            -(((U - self.gas_u) / self.gas_su) ** 2 + ((Z - self.gas_z) / self.gas_sz) ** 2)
        )
        self.v_map_b = np.clip(v_bg + salt_term + gas_term, 1.45, 4.35)

        # Exact cumulative two-way travel time T(z, u) = 2 * integral_0^z dz' / v(z', u)
        self.twt_grid_b = 2.0 * np.cumsum(dz / self.v_map_b, axis=0)
        self.twt_grid_b[0, :] = 0.0
        self.owt_grid_b = 0.5 * self.twt_grid_b

        # Three 100% FLAT physical rock layers across the survey!
        self.flat_depths_km = [0.52, 2.00, 2.56]
        self.flat_amps = [-0.28, +0.62, -0.34]
        self.flat_horizon_twt = []
        for zh in self.flat_depths_km:
            t_curve = np.array(
                [np.interp(zh, self.z_b, self.twt_grid_b[:, iu]) for iu in range(self.nu_b)]
            )
            self.flat_horizon_twt.append(t_curve)

        # Precompute 23 wiggle columns in BOTH Time (Seconds) and Depth (km) for Acts 2 & 3!
        self.n_wig_b = 23
        self.wig_us_b = np.linspace(0.045, 0.955, self.n_wig_b)
        self.ns_b = 240
        self.t_samples_b = np.linspace(0.0, self.t_max_b, self.ns_b)
        self.z_samples_b = np.linspace(0.0, self.z_max_b, self.ns_b)

        # For smooth Act 3 morphing (Time -> Depth), evaluate each trace on the fixed depth grid z_samples_b:
        # At depth sample z_k, its signal amplitude is Ricker(z - z_h) and its screen vertical fraction
        # morphs directly from (T(u, z_k) / t_max_b) at alpha=0 to (z_k / z_max_b) at alpha=1!
        self.wig_sig_on_z_b = np.zeros((self.n_wig_b, self.ns_b), dtype=np.float64)
        self.wig_tfrac_on_z_b = np.zeros((self.n_wig_b, self.ns_b), dtype=np.float64)
        self.wig_zfrac_on_z_b = self.z_samples_b / self.z_max_b

        # Pure time-domain traces for Act 2 progressive drawing as echoes arrive
        self.wig_sig_time_b = np.zeros((self.n_wig_b, self.ns_b), dtype=np.float64)

        for j, uw in enumerate(self.wig_us_b):
            iu = int(round(uw * (self.nu_b - 1)))
            twt_col = np.interp(self.z_samples_b, self.z_b, self.twt_grid_b[:, iu])
            self.wig_tfrac_on_z_b[j] = twt_col / self.t_max_b

            sig_z = np.zeros(self.ns_b, dtype=np.float64)
            sig_t = np.zeros(self.ns_b, dtype=np.float64)
            for h_idx, (zh, amp) in enumerate(zip(self.flat_depths_km, self.flat_amps)):
                th = float(self.flat_horizon_twt[h_idx][iu])
                # Consistent wavelet width in depth & time
                sig_z += amp * self._ricker(self.z_samples_b - zh, f0=11.0)
                sig_t += amp * self._ricker(self.t_samples_b - th, f0=12.0)
            self.wig_sig_on_z_b[j] = sig_z
            self.wig_sig_time_b[j] = sig_t

    def ray_bounce_depth_b(self, u_pos: float, t_now: float, z_target: float = 2.00) -> tuple[float, bool]:
        """Exact physical depth z (km) of a vertical sound pulse bouncing off z_target at u_pos.

        Returns (z_km, finished_round_trip).
        """
        iu = int(np.clip(round(u_pos * (self.nu_b - 1)), 0, self.nu_b - 1))
        owt_col = self.owt_grid_b[:, iu]
        t_hit = float(np.interp(z_target, self.z_b, owt_col))
        t_done = 2.0 * t_hit
        if t_now <= 0.0:
            return 0.0, False
        if t_now <= t_hit:
            return float(np.interp(t_now, owt_col, self.z_b)), False
        if t_now <= t_done:
            return float(np.interp(t_done - t_now, owt_col, self.z_b)), False
        return 0.0, True

    # -------------------------------------------------------------------------
    # Model C (Act 4): Real Anticline Trap Under a Left-Side Fast Overhang
    # -------------------------------------------------------------------------
    def _build_act4_shifted_crest_trap_model(self):
        self.nu_c = 200
        self.nz_c = 260
        self.z_max_c = 3.0  # km
        self.t_max_c = 2.65  # s

        self.u_c = np.linspace(0.0, 1.0, self.nu_c)
        self.z_c = np.linspace(0.0, self.z_max_c, self.nz_c)
        dz = self.z_c[1] - self.z_c[0]
        U, Z = np.meshgrid(self.u_c, self.z_c)

        # True reservoir dome top in Depth (km):
        # True shallowest crest is at u = 0.68 (z = 1.68 km); flanks dip to ~2.22 km.
        self.true_crest_u = 0.68
        self.z_dome_top = 2.22 - 0.54 * np.exp(-(((self.u_c - self.true_crest_u) / 0.30) ** 2))
        self.z_dome_base = self.z_dome_top + 0.30
        self.z_owc = 1.85  # Horizontal oil/gas-water contact at 1.85 km depth!

        # Fast salt/chalk overhang sitting over the LEFT flank of the dome (centered at u = 0.36)
        self.z_overhang_top = np.full(self.nu_c, 0.28)
        self.z_overhang_bot = 0.32 + 1.25 * np.exp(-(((self.u_c - 0.36) / 0.20) ** 2))

        w_top = np.clip((Z - 0.24) / 0.10, 0.0, 1.0)
        w_bot = np.clip((self.z_overhang_bot[None, :] - Z) / 0.10, 0.0, 1.0)
        below_dome = np.clip((Z - self.z_dome_top[None, :]) / 0.10, 0.0, 1.0)
        self.v_map_c = 1.95 + 2.40 * w_top * w_bot + 0.45 * below_dome

        # Exact cumulative two-way travel time T(z, u)
        self.twt_grid_c = 2.0 * np.cumsum(dz / self.v_map_c, axis=0)
        self.twt_grid_c[0, :] = 0.0

        self.t_overhang_bot = np.array(
            [np.interp(self.z_overhang_bot[iu], self.z_c, self.twt_grid_c[:, iu]) for iu in range(self.nu_c)]
        )
        self.t_dome_top = np.array(
            [np.interp(self.z_dome_top[iu], self.z_c, self.twt_grid_c[:, iu]) for iu in range(self.nu_c)]
        )
        self.t_dome_base = np.array(
            [np.interp(self.z_dome_base[iu], self.z_c, self.twt_grid_c[:, iu]) for iu in range(self.nu_c)]
        )

        # Locate exact Apparent Peak in Time vs. True Peak in Depth!
        self.idx_time_peak = int(np.argmin(self.t_dome_top))
        self.idx_depth_peak = int(np.argmin(self.z_dome_top))
        self.time_peak_u = float(self.u_c[self.idx_time_peak])        # ~0.41
        self.depth_peak_u = float(self.u_c[self.idx_depth_peak])      # ~0.68
        self.z_at_time_peak = float(self.z_dome_top[self.idx_time_peak])   # ~1.98 km (> 1.85 km OWC -> WET!)
        self.z_at_depth_peak = float(self.z_dome_top[self.idx_depth_peak])  # ~1.68 km (< 1.85 km OWC -> GAS/OIL!)
        self.t_at_time_peak = float(self.t_dome_top[self.idx_time_peak])
        self.t_at_depth_peak = float(self.t_dome_top[self.idx_depth_peak])

        # Precompute 25 crisp migrated wiggle traces for Time Section (Left) and Depth Section (Right)
        self.n_wig_c = 25
        self.wig_us_c = np.linspace(0.04, 0.96, self.n_wig_c)
        self.ns_c = 220
        self.t_samples_c = np.linspace(0.0, self.t_max_c, self.ns_c)
        self.z_samples_c = np.linspace(0.0, self.z_max_c, self.ns_c)

        self.wig_time_c = np.zeros((self.n_wig_c, self.ns_c), dtype=np.float64)
        self.wig_depth_c = np.zeros((self.n_wig_c, self.ns_c), dtype=np.float64)

        for j, uw in enumerate(self.wig_us_c):
            iu = int(round(uw * (self.nu_c - 1)))
            # Overhang base reflection fades out smoothly on the right where overhang vanishes
            overhang_strength = float(np.clip((self.z_overhang_bot[iu] - 0.36) / 0.55, 0.0, 1.0))
            t_ev = [
                (float(self.t_overhang_bot[iu]), -0.34 * overhang_strength),
                (float(self.t_dome_top[iu]), +0.62),
                (float(self.t_dome_base[iu]), -0.38),
            ]
            z_ev = [
                (float(self.z_overhang_bot[iu]), -0.34 * overhang_strength),
                (float(self.z_dome_top[iu]), +0.62),
                (float(self.z_dome_base[iu]), -0.38),
            ]
            tr_t = np.zeros(self.ns_c, dtype=np.float64)
            tr_z = np.zeros(self.ns_c, dtype=np.float64)
            for t0, amp in t_ev:
                if abs(amp) > 0.02:
                    tr_t += amp * self._ricker(self.t_samples_c - t0, f0=13.0)
            for z0, amp in z_ev:
                if abs(amp) > 0.02:
                    tr_z += amp * self._ricker(self.z_samples_c - z0, f0=12.0)
            self.wig_time_c[j] = tr_t
            self.wig_depth_c[j] = tr_z


# =============================================================================
# MAIN MANIM SCENE (STANDALONE + SEISMIC_PRESENTATION.PY COMPATIBLE)
# =============================================================================
class TimeToDepthConversionSim(Scene):
    """Visualizes in plain language why seismic images need Time-to-Depth Conversion."""

    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.model = TimeToDepthModel()

        self.act_1_stopwatch_vs_ruler()
        self._clear_stage()

        self.act_2_fake_hills_and_bowls()
        self._clear_stage()

        self.act_3_how_conversion_stretches_to_meters()
        self._clear_stage()

        self.act_4_real_trap_shifted_peak_payoff()

    # -------------------------------------------------------------------------
    # Shared scene helpers (100% compatible with seismic_presentation._StorySceneProxy)
    # -------------------------------------------------------------------------
    def _clear_stage(self):
        for mob in list(self.mobjects):
            for sub in mob.get_family():
                sub.clear_updaters()
        if self.mobjects:
            self.play(*[FadeOut(mob) for mob in list(self.mobjects)], run_time=0.55)
        self.clear()

    @staticmethod
    def _fit_text(
        content: str, font_size: int = 22, color=WHITE, max_width: float = 12.2
    ) -> Text:
        txt = Text(content, font_size=font_size, color=color)
        if txt.width > max_width:
            txt.scale_to_fit_width(max_width)
        return txt

    def _make_badge(
        self, label: str, border_col, fill_col: str = "#101928", font_size: int = 13, max_w: float = 3.4
    ) -> VGroup:
        txt = self._fit_text(label, font_size, border_col, max_width=max_w)
        bg = RoundedRectangle(
            width=txt.width + 0.28,
            height=txt.height + 0.18,
            corner_radius=0.07,
            fill_color=fill_col,
            fill_opacity=0.95,
            stroke_color=border_col,
            stroke_width=1.6,
        )
        txt.move_to(bg)
        return VGroup(bg, txt)

    def _make_vertical_axis_ticks(
        self,
        x_edge: float,
        y_top: float,
        y_bot: float,
        tick_specs: list[tuple[str, float]],
        axis_title: str,
        col=GREY_A,
    ) -> VGroup:
        """Builds clean left-hand vertical ticks + rotated axis title with zero overlap."""
        ticks_grp = VGroup()
        h = y_top - y_bot
        for lbl_str, frac in tick_specs:
            yt = y_top - frac * h
            t_line = Line([x_edge - 0.10, yt, 0], [x_edge, yt, 0], color=col, stroke_width=1.4)
            t_txt = self._fit_text(lbl_str, 11, GREY_B).next_to(t_line, LEFT, buff=0.06)
            ticks_grp.add(VGroup(t_line, t_txt))
        title_mob = self._fit_text(axis_title, 13, col).rotate(PI / 2)
        title_mob.next_to(ticks_grp, LEFT, buff=0.14)
        title_mob.set_y(0.5 * (y_top + y_bot))
        return VGroup(ticks_grp, title_mob)

    def _build_velocity_colorbar(
        self, center: np.ndarray, width: float = 4.2, height: float = 0.15
    ) -> Group:
        """Compact horizontal rock-speed color legend (1.5 km/s Slow -> 4.3 km/s Fast)."""
        grad_row = np.linspace(1.48, 4.35, 160, dtype=np.float32)[None, :]
        grad_arr = np.repeat(grad_row, 10, axis=0)
        bar_img = ImageMobject(velocity_to_rgb(grad_arr, scale=1))
        bar_img.stretch_to_fit_width(width)
        bar_img.stretch_to_fit_height(height)
        bar_img.move_to(center)

        border = Rectangle(width=width, height=height, stroke_color=GREY_B, stroke_width=1.2).move_to(center)
        slow_lbl = self._fit_text("1.5 km/s (Slow)", 11, TEAL_A).next_to(border, LEFT, buff=0.10)
        fast_lbl = self._fit_text("4.3 km/s (Fast)", 11, ORANGE).next_to(border, RIGHT, buff=0.10)
        return Group(bar_img, border, slow_lbl, fast_lbl)

    @staticmethod
    def _make_side_bracket(
        x_anchor: float,
        y_hi: float,
        y_lo: float,
        direction: float,
        col,
        arm: float = 0.12,
    ) -> VGroup:
        """Clean `[` or `]` caliper bracket spanning [y_lo, y_hi] on left (-1) or right (+1)."""
        x_out = x_anchor + direction * arm
        return VGroup(
            Line([x_anchor, y_hi - 0.02, 0], [x_out, y_hi - 0.02, 0], color=col, stroke_width=2.0),
            Line([x_out, y_hi - 0.02, 0], [x_out, y_lo + 0.02, 0], color=col, stroke_width=2.2),
            Line([x_anchor, y_lo + 0.02, 0], [x_out, y_lo + 0.02, 0], color=col, stroke_width=2.0),
        )

    # -------------------------------------------------------------------------
    # ACT 1: Microphones Record Seconds, Drills Measure Meters!
    # -------------------------------------------------------------------------
    def act_1_stopwatch_vs_ruler(self):
        title = self._fit_text(
            "1. Why Time Pictures Trick Us: A Stopwatch Is Not a Ruler!", 27, BLUE_B
        ).to_edge(UP, buff=0.20)
        subtitle = self._fit_text(
            "Our microphones only measure HOW MANY SECONDS an echo takes — not HOW MANY METERS deep the rock really is!",
            16,
            GREY_B,
            max_width=12.5,
        ).next_to(title, DOWN, buff=0.08)

        y_top, y_bot = 1.92, -2.38
        col_h = y_top - y_bot
        m = self.model

        # Left Panel: True Underground Rock Column (in Meters / km)
        earth_cx, earth_w = -4.25, 2.36
        earth_left = earth_cx - 0.5 * earth_w
        earth_right = earth_cx + 0.5 * earth_w

        earth_hdr = self._fit_text(
            "REAL UNDERGROUND (Ruler: Meters)", 16, GREEN_B, max_width=3.5
        ).move_to([earth_cx, y_top + 0.50, 0])
        earth_sub = self._fit_text(
            "True physical thickness of each rock layer", 12, GREY_B, max_width=3.4
        ).move_to([earth_cx, y_top + 0.22, 0])

        earth_layers = VGroup()
        earth_labels = VGroup()
        for k in range(4):
            z0, z1 = m.col_edges_km[k], m.col_edges_km[k + 1]
            y0 = y_top - (z0 / m.z1_max) * col_h
            y1 = y_top - (z1 / m.z1_max) * col_h
            ym = 0.5 * (y0 + y1)
            rect = Rectangle(
                width=earth_w,
                height=y0 - y1,
                fill_color=m.col_colors[k],
                fill_opacity=0.94,
                stroke_color=GREY_B,
                stroke_width=1.2,
            ).move_to([earth_cx, ym, 0])
            earth_layers.add(rect)

            spd_m = int(round(m.col_speeds_kms[k] * 1000))
            name_lbl = self._fit_text(m.col_names[k], 14, WHITE, max_width=earth_w - 0.20)
            spd_lbl = self._fit_text(
                f"Speed: {spd_m:,} m/s",
                12,
                YELLOW_C if m.col_speeds_kms[k] >= 3.5 else TEAL_A,
                max_width=earth_w - 0.22,
            )
            if (y0 - y1) > 0.95:
                VGroup(name_lbl, spd_lbl).arrange(DOWN, buff=0.07).move_to([earth_cx, ym, 0])
                earth_labels.add(name_lbl, spd_lbl)
            else:
                compact = self._fit_text(
                    f"{m.col_names[k]} ({spd_m:,} m/s)", 11, WHITE, max_width=earth_w - 0.14
                ).move_to([earth_cx, ym, 0])
                earth_labels.add(compact)

        earth_frame = Rectangle(
            width=earth_w, height=col_h, fill_opacity=0.0, stroke_color=GREEN_B, stroke_width=2.0
        ).move_to([earth_cx, 0.5 * (y_top + y_bot), 0])

        meter_ticks = self._make_vertical_axis_ticks(
            earth_left,
            y_top,
            y_bot,
            [
                ("0 m", 0.0),
                ("1,000 m", 1.0 / 3.0),
                ("2,000 m", 2.0 / 3.0),
                ("2,500 m", 2.5 / 3.0),
                ("3,000 m", 1.0),
            ],
            "True Depth (Meters)",
            col=GREEN_B,
        )

        # Surface source + microphone icon atop Earth column
        src_star = Dot([earth_cx - 0.35, y_top + 0.05, 0], radius=0.075, color=RED_B)
        mic_tri = (
            RegularPolygon(n=3, fill_color=YELLOW_C, fill_opacity=1.0, stroke_color=WHITE, stroke_width=1.0)
            .scale(0.09)
            .rotate(PI)
            .move_to([earth_cx + 0.35, y_top + 0.06, 0])
        )

        # Center Stopwatch & Plain Rule Card (pure Text — zero LaTeX needed!)
        mid_cx = -0.62
        clock_card = RoundedRectangle(
            width=2.05,
            height=1.35,
            corner_radius=0.10,
            fill_color="#101826",
            fill_opacity=0.95,
            stroke_color=YELLOW_C,
            stroke_width=1.7,
        ).move_to([mid_cx, 0.55, 0])
        clock_hdr = self._fit_text("ECHO STOPWATCH", 13, YELLOW_C, max_width=1.85).move_to(
            [mid_cx, 0.96, 0]
        )
        clock_readout = self._fit_text("0.00 sec", 22, WHITE, max_width=1.80).move_to(
            [mid_cx, 0.52, 0]
        )
        clock_note = self._fit_text("Round-trip time", 11, GREY_B).move_to([mid_cx, 0.14, 0])

        vs_badge = self._make_badge(
            "Seconds  !=  Meters!", ORANGE, fill_col="#1E1410", font_size=13, max_w=2.05
        ).move_to([mid_cx, -0.55, 0])

        # Right Panel: Seismic Recording in Listening Time (Seconds)
        time_cx, time_w = 2.68, 2.20
        time_left = time_cx - 0.5 * time_w
        time_right = time_cx + 0.5 * time_w

        time_hdr = self._fit_text(
            "SEISMIC PICTURE (Stopwatch: Seconds)", 16, ORANGE, max_width=3.8
        ).move_to([time_cx, y_top + 0.50, 0])
        time_sub = self._fit_text(
            "What our surface microphone actually plots", 12, GREY_B, max_width=3.7
        ).move_to([time_cx, y_top + 0.22, 0])

        time_bg = Rectangle(
            width=time_w,
            height=col_h,
            fill_color="#0e1420",
            fill_opacity=0.95,
            stroke_color=ORANGE,
            stroke_width=2.0,
        ).move_to([time_cx, 0.5 * (y_top + y_bot), 0])

        # Subtle time-zone bands showing how the 4 rock layers map unevenly onto the Time axis!
        time_bands = VGroup()
        for k in range(4):
            t0, t1 = m.col_twt_edges[k], m.col_twt_edges[k + 1]
            yt0 = y_top - (t0 / m.t1_max) * col_h
            yt1 = y_top - (t1 / m.t1_max) * col_h
            band = Rectangle(
                width=time_w - 0.04,
                height=yt0 - yt1,
                fill_color=m.col_colors[k],
                fill_opacity=0.38,
                stroke_color=GREY_C,
                stroke_width=0.8,
                stroke_opacity=0.5,
            ).move_to([time_cx, 0.5 * (yt0 + yt1), 0])
            time_bands.add(band)

        time_ticks = self._make_vertical_axis_ticks(
            time_left,
            y_top,
            y_bot,
            [
                ("0.0 s", 0.0),
                ("1.0 s", 1.0 / m.t1_max),
                ("1.5 s", 1.5 / m.t1_max),
                ("2.0 s", 2.0 / m.t1_max),
                ("2.4 s", 1.0),
            ],
            "Echo Time (Seconds)",
            col=ORANGE,
        )

        trace_baseline = Line(
            [time_cx, y_top, 0],
            [time_cx, y_bot, 0],
            stroke_color=GREY_B,
            stroke_width=0.9,
            stroke_opacity=0.35,
        )
        live_trace = VMobject(stroke_color=YELLOW_C, stroke_width=2.3)

        # Live wave pulse & 3 upgoing echoes inside the Left (Meters) column
        down_pulse = Dot([earth_cx - 0.35, y_top, 0], radius=0.09, color=RED_B)
        down_ring = Circle(radius=0.15, stroke_color=RED_B, stroke_width=2.0).move_to(down_pulse)
        echo_dots = VGroup(
            *[Dot([earth_cx + 0.35, y_top, 0], radius=0.075, color=TEAL_A).set_opacity(0.0) for _ in range(3)]
        )

        # Arrival flash markers on the Right (Time) column at 1.00 s, 1.50 s, 2.00 s
        arrival_lines = VGroup()
        for twt_hit in m.col_refl_twt:
            yh = y_top - (twt_hit / m.t1_max) * col_h
            arrival_lines.add(
                DashedLine(
                    [time_left + 0.06, yh, 0],
                    [time_right - 0.06, yh, 0],
                    color=YELLOW_C,
                    stroke_width=1.5,
                    dash_length=0.07,
                ).set_stroke(opacity=0.0)
            )

        t_tracker = ValueTracker(0.0)
        last_tick = [-1]

        def update_act1_sim(_mob):
            t_now = float(t_tracker.get_value())
            q_tick = int(round(t_now * 20.0))
            if q_tick != last_tick[0]:
                last_tick[0] = q_tick
                clock_readout.become(
                    self._fit_text(f"{t_now:.2f} sec", 22, WHITE, max_width=1.80).move_to(
                        [mid_cx, 0.52, 0]
                    )
                )

            # 1. Downgoing primary pulse in True Meters column
            z_down = m.oneway_depth_at_time(t_now)
            y_down = y_top - (z_down / m.z1_max) * col_h
            if z_down < m.z1_max - 0.01:
                down_pulse.move_to([earth_cx - 0.35, y_down, 0]).set_opacity(1.0)
                down_ring.move_to([earth_cx - 0.35, y_down, 0]).set_stroke(opacity=0.75)
            else:
                down_pulse.set_opacity(0.0)
                down_ring.set_stroke(opacity=0.0)

            # 2. Three upgoing boundary echoes racing back to the microphone
            for idx in range(3):
                z_ec = m.echo_depth_at_time(idx, t_now)
                if z_ec is not None:
                    y_ec = y_top - (z_ec / m.z1_max) * col_h
                    echo_dots[idx].move_to([earth_cx + 0.35, y_ec, 0]).set_opacity(0.95)
                else:
                    echo_dots[idx].set_opacity(0.0)

            # 3. Progressive seismic wiggle trace drawing downward in Seconds
            n_vis = max(2, int(round((t_now / m.t1_max) * (m.nt1 - 1))) + 1)
            n_vis = min(n_vis, m.nt1)
            ys = y_top - (m.t1_axis[:n_vis] / m.t1_max) * col_h
            xs = time_cx + (m.trace_1d_time[:n_vis] / 0.58) * (0.40 * time_w)
            live_trace.set_points_as_corners(np.column_stack([xs, ys, np.zeros(n_vis)]))

            for idx, twt_hit in enumerate(m.col_refl_twt):
                arrival_lines[idx].set_stroke(opacity=0.80 if t_now >= twt_hit else 0.0)

        # Beat 1: Introduce True Rock Column (Meters) vs Seismic Recording Panel (Seconds)
        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(earth_layers),
            FadeIn(earth_labels),
            Create(earth_frame),
            FadeIn(earth_hdr),
            FadeIn(earth_sub),
            FadeIn(meter_ticks),
            FadeIn(src_star),
            FadeIn(mic_tri),
            FadeIn(clock_card),
            FadeIn(clock_hdr),
            FadeIn(clock_readout),
            FadeIn(clock_note),
            FadeIn(time_bg),
            FadeIn(time_hdr),
            FadeIn(time_sub),
            FadeIn(time_ticks),
            Create(trace_baseline),
            run_time=1.3,
        )

        # Beat 2: Run the live sound-pulse & echo stopwatch race!
        sim_driver = VGroup(down_pulse, down_ring, echo_dots, live_trace, arrival_lines)
        update_act1_sim(sim_driver)
        self.add(time_bands.set_opacity(0.0), sim_driver)

        sim_driver.add_updater(update_act1_sim)
        self.play(t_tracker.animate.set_value(m.t1_max), run_time=4.2, rate_func=linear)
        sim_driver.remove_updater(update_act1_sim)
        update_act1_sim(sim_driver)

        self.play(
            time_bands.animate.set_fill(opacity=0.36).set_stroke(opacity=0.45),
            FadeIn(vs_badge, scale=1.08),
            run_time=0.8,
        )

        # Beat 3: Show caliper brackets proving Equal Meters != Equal Seconds!
        y_m0 = y_top
        y_m1 = y_top - (1.0 / 3.0) * col_h
        y_m2 = y_top - (2.0 / 3.0) * col_h
        y_m3 = y_top - (2.5 / 3.0) * col_h

        b_e1 = self._make_side_bracket(earth_right + 0.06, y_m0, y_m1, +1.0, GREEN_B, arm=0.10)
        b_e2 = self._make_side_bracket(earth_right + 0.06, y_m1, y_m2, +1.0, GREEN_B, arm=0.10)
        b_e3 = self._make_side_bracket(earth_right + 0.06, y_m2, y_m3, +1.0, TEAL_A, arm=0.10)

        lbl_e1 = self._fit_text("1,000 m", 12, GREEN_B, max_width=1.05).next_to(b_e1, RIGHT, buff=0.06)
        lbl_e2 = self._fit_text("1,000 m\n(Same!)", 11, GREEN_B, max_width=1.05).next_to(b_e2, RIGHT, buff=0.06)
        lbl_e3 = self._fit_text("500 m\n(Half!)", 11, TEAL_A, max_width=1.05).next_to(b_e3, RIGHT, buff=0.06)

        y_t0 = y_top
        y_t1 = y_top - (1.00 / m.t1_max) * col_h
        y_t2 = y_top - (1.50 / m.t1_max) * col_h
        y_t3 = y_top - (2.00 / m.t1_max) * col_h

        b_t1 = self._make_side_bracket(time_right + 0.07, y_t0, y_t1, +1.0, RED_B, arm=0.11)
        b_t2 = self._make_side_bracket(time_right + 0.07, y_t1, y_t2, +1.0, YELLOW_C, arm=0.11)
        b_t3 = self._make_side_bracket(time_right + 0.07, y_t2, y_t3, +1.0, ORANGE, arm=0.11)

        lbl_t1 = self._fit_text("1.00 s  (Stretched 2x!)", 12, RED_B, max_width=2.45).next_to(
            b_t1, RIGHT, buff=0.07
        )
        lbl_t2 = self._fit_text("0.50 s  (Squashed 1/2!)", 12, YELLOW_C, max_width=2.45).next_to(
            b_t2, RIGHT, buff=0.07
        )
        lbl_t3 = self._fit_text("0.50 s  (500 m = 1,000 m!)", 12, ORANGE, max_width=2.55).next_to(
            b_t3, RIGHT, buff=0.07
        )

        takeaway = self._fit_text(
            "Slow rock looks artificially THICK and fast rock looks SQUASHED — drillers need METERS, not SECONDS!",
            17,
            YELLOW_C,
            max_width=12.5,
        ).move_to([0.0, -3.28, 0])
        takeaway_box = SurroundingRectangle(
            takeaway, color=YELLOW_C, buff=0.12, corner_radius=0.08, stroke_width=1.7
        )

        self.play(
            Create(b_e1),
            Create(b_e2),
            Create(b_e3),
            FadeIn(lbl_e1),
            FadeIn(lbl_e2),
            FadeIn(lbl_e3),
            Create(b_t1),
            Create(b_t2),
            Create(b_t3),
            FadeIn(lbl_t1),
            FadeIn(lbl_t2),
            FadeIn(lbl_t3),
            run_time=1.3,
        )
        self.play(FadeIn(takeaway), Create(takeaway_box), run_time=0.9)
        self.wait(2.4)

    # -------------------------------------------------------------------------
    # ACT 2: Sideways Speed Changes Invent Fake Hills & Fake Bowls!
    # -------------------------------------------------------------------------
    def act_2_fake_hills_and_bowls(self):
        title = self._fit_text(
            "2. Bigger Danger: Sideways Speed Changes Invent Fake Hills & Bowls!", 26, BLUE_B
        ).to_edge(UP, buff=0.20)
        subtitle = self._fit_text(
            "Watch what happens to a 100% FLAT rock layer when sound passes through fast salt on the left and slow gas on the right:",
            15,
            GREY_B,
            max_width=12.6,
        ).next_to(title, DOWN, buff=0.08)

        m = self.model
        pw, ph = 5.35, 3.22
        py = -0.36
        l_cx, r_cx = -3.28, 3.42
        l_center = np.array([l_cx, py, 0.0])
        r_center = np.array([r_cx, py, 0.0])
        y_top = py + 0.5 * ph
        y_bot = py - 0.5 * ph

        # Left Panel: True Underground Cross-Section in Kilometers (100% Flat Layer!)
        v_img = ImageMobject(velocity_to_rgb(m.v_map_b, scale=3))
        v_img.stretch_to_fit_width(pw)
        v_img.stretch_to_fit_height(ph)
        v_img.move_to(l_center)

        l_frame = Rectangle(width=pw, height=ph, stroke_color=GREEN_B, stroke_width=2.0).move_to(l_center)
        l_hdr = self._fit_text(
            "REAL UNDERGROUND (Depth in km)", 16, GREEN_B, max_width=5.2
        ).move_to([l_cx, y_top + 0.48, 0])
        l_sub = self._fit_text(
            "Target rock floor at 2.0 km is 100% DEAD FLAT!", 12, GREY_B, max_width=5.2
        ).move_to([l_cx, y_top + 0.22, 0])

        l_ticks = self._make_vertical_axis_ticks(
            l_cx - 0.5 * pw,
            y_top,
            y_bot,
            [("0.0", 0.0), ("1.0", 1.0 / 3.0), ("2.0", 2.0 / 3.0), ("3.0", 1.0)],
            "True Depth (km)",
            col=GREEN_B,
        )

        # True flat horizontal layers in Depth panel
        true_flat_lines = VGroup()
        for idx, (zh, col_h, sw) in enumerate(
            [(0.52, GREY_A, 1.4), (2.00, WHITE, 2.8), (2.56, GREY_B, 1.4)]
        ):
            yh = y_top - (zh / m.z_max_b) * ph
            true_flat_lines.add(
                Line(
                    [l_cx - 0.5 * pw, yh, 0],
                    [l_cx + 0.5 * pw, yh, 0],
                    color=col_h,
                    stroke_width=sw,
                )
            )
        flat_lbl = self._make_badge(
            "100% FLAT Layer (2.0 km Deep)", WHITE, fill_col="#0E1A18", font_size=11, max_w=3.0
        ).move_to([l_cx, y_top - (2.00 / m.z_max_b) * ph - 0.24, 0])

        # Dashed anomaly outlines & labels on Left Panel
        ang = np.linspace(0.0, 2.0 * np.pi, 72)
        salt_pts = np.column_stack(
            [
                (l_cx - 0.5 * pw) + (m.salt_u + 1.15 * m.salt_su * np.cos(ang)) * pw,
                y_top - ((m.salt_z + 1.15 * m.salt_sz * np.sin(ang)) / m.z_max_b) * ph,
                np.zeros_like(ang),
            ]
        )
        gas_pts = np.column_stack(
            [
                (l_cx - 0.5 * pw) + (m.gas_u + 1.15 * m.gas_su * np.cos(ang)) * pw,
                y_top - ((m.gas_z + 1.15 * m.gas_sz * np.sin(ang)) / m.z_max_b) * ph,
                np.zeros_like(ang),
            ]
        )
        salt_outline = DashedVMobject(
            VMobject().set_points_as_corners(salt_pts), num_dashes=20, dashed_ratio=0.6
        ).set_stroke(color=YELLOW_C, width=2.0)
        gas_outline = DashedVMobject(
            VMobject().set_points_as_corners(gas_pts), num_dashes=20, dashed_ratio=0.6
        ).set_stroke(color=TEAL_A, width=2.0)

        salt_tag = self._fit_text("Fast Salt\n(4.3 km/s)", 12, YELLOW_C).move_to(
            [(l_cx - 0.5 * pw) + m.salt_u * pw, y_top - (m.salt_z / m.z_max_b) * ph, 0]
        )
        gas_tag = self._fit_text("Slow Gas\n(1.5 km/s)", 12, TEAL_A).move_to(
            [(l_cx - 0.5 * pw) + m.gas_u * pw, y_top - (m.gas_z / m.z_max_b) * ph, 0]
        )

        cbar = self._build_velocity_colorbar(
            np.array([l_cx, y_bot - 0.28, 0.0]), width=3.2, height=0.13
        )

        # Right Panel: Seismic Section in Echo Time (Seconds)
        r_bg = Rectangle(
            width=pw,
            height=ph,
            fill_color="#0c121d",
            fill_opacity=0.96,
            stroke_color=ORANGE,
            stroke_width=2.0,
        ).move_to(r_center)
        r_hdr = self._fit_text(
            "SEISMIC PICTURE (Echo Time in Seconds)", 16, ORANGE, max_width=5.2
        ).move_to([r_cx, y_top + 0.48, 0])
        r_sub = self._fit_text(
            "Early echoes plot HIGHER; late echoes plot LOWER!", 12, GREY_B, max_width=5.2
        ).move_to([r_cx, y_top + 0.22, 0])

        r_ticks = self._make_vertical_axis_ticks(
            r_cx - 0.5 * pw,
            y_top,
            y_bot,
            [
                ("0.0", 0.0),
                ("0.9", 0.9 / m.t_max_b),
                ("1.8", 1.8 / m.t_max_b),
                ("2.7", 2.7 / m.t_max_b),
            ],
            "Echo Time (s)",
            col=ORANGE,
        )

        dx_wig = pw * (m.wig_us_b[1] - m.wig_us_b[0])
        baselines = VGroup()
        time_wiggles = VGroup()
        for j, uw in enumerate(m.wig_us_b):
            xw = (r_cx - 0.5 * pw) + uw * pw
            baselines.add(
                Line([xw, y_top, 0], [xw, y_bot, 0], stroke_color=GREY_C, stroke_width=0.55, stroke_opacity=0.22)
            )
            time_wiggles.add(VMobject(stroke_color=TEAL_A, stroke_width=1.55, stroke_opacity=0.92))

        # Distorted 2.0 km horizon guide curve in Time (for highlight after traces draw)
        u_dense = m.u_b
        xs_r_dense = (r_cx - 0.5 * pw) + u_dense * pw
        ys_t_floor = y_top - (m.flat_horizon_twt[1] / m.t_max_b) * ph
        warped_floor_curve = VMobject(stroke_color=YELLOW_C, stroke_width=2.6).set_points_as_corners(
            np.column_stack([xs_r_dense, ys_t_floor, np.zeros_like(xs_r_dense)])
        )
        ys_ref_flat = np.full_like(xs_r_dense, y_top - (float(m.flat_horizon_twt[1][0]) / m.t_max_b) * ph)
        ref_flat_dash = DashedLine(
            [r_cx - 0.5 * pw, float(ys_ref_flat[0]), 0],
            [r_cx + 0.5 * pw, float(ys_ref_flat[0]), 0],
            color=GREY_B,
            stroke_width=1.3,
            dash_length=0.08,
        )

        # 15 synchronized vertical sound-pulse dots racing down to the 2.0 km flat floor and back!
        n_rays = 15
        ray_us = np.linspace(0.08, 0.92, n_rays)
        ray_dots = VGroup()
        ray_tails = VGroup()
        for ur in ray_us:
            xr = (l_cx - 0.5 * pw) + ur * pw
            ray_dots.add(Dot([xr, y_top, 0], radius=0.055, color=YELLOW_C))
            ray_tails.add(
                Line([xr, y_top, 0], [xr, y_top - 0.01, 0], stroke_color=YELLOW_C, stroke_width=1.4, stroke_opacity=0.45)
            )

        race_t = ValueTracker(0.0)

        def update_act2_race(_mob):
            t_now = float(race_t.get_value())
            # Update synchronized bouncing sound pulses in Left (Meters) panel
            for k, ur in enumerate(ray_us):
                xr = (l_cx - 0.5 * pw) + ur * pw
                z_cur, done = m.ray_bounce_depth_b(float(ur), t_now, z_target=2.00)
                y_cur = y_top - (z_cur / m.z_max_b) * ph
                if done:
                    ray_dots[k].move_to([xr, y_top, 0]).set_opacity(0.0)
                    ray_tails[k].set_stroke(opacity=0.0)
                else:
                    ray_dots[k].move_to([xr, y_cur, 0]).set_opacity(0.95)
                    ray_tails[k].put_start_and_end_on(
                        [xr, y_top, 0], [xr, min(y_cur, y_top - 0.02), 0]
                    ).set_stroke(opacity=0.32)

            # Simultaneously draw the 23 Time-Section wiggle traces downward as listening time advances!
            n_vis = max(2, int(round((t_now / m.t_max_b) * (m.ns_b - 1))) + 1)
            n_vis = min(n_vis, m.ns_b)
            ys = y_top - (m.t_samples_b[:n_vis] / m.t_max_b) * ph
            for j, uw in enumerate(m.wig_us_b):
                xw = (r_cx - 0.5 * pw) + uw * pw
                xs = xw + (m.wig_sig_time_b[j, :n_vis] / 0.68) * (dx_wig * 0.45)
                time_wiggles[j].set_points_as_corners(np.column_stack([xs, ys, np.zeros(n_vis)]))

        # Beat 1: Reveal True Flat Earth (Left) & Empty Time Section (Right)
        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.add(v_img)
        self.play(
            Create(l_frame),
            FadeIn(l_hdr),
            FadeIn(l_sub),
            FadeIn(l_ticks),
            Create(true_flat_lines),
            FadeIn(flat_lbl),
            Create(salt_outline),
            Create(gas_outline),
            FadeIn(salt_tag),
            FadeIn(gas_tag),
            FadeIn(cbar),
            FadeIn(r_bg),
            FadeIn(r_hdr),
            FadeIn(r_sub),
            FadeIn(r_ticks),
            Create(baselines),
            run_time=1.3,
        )

        # Beat 2: Drop synchronized sound pulses — fast salt returns EARLY, slow gas returns LATE!
        race_group = VGroup(ray_dots, ray_tails, time_wiggles)
        update_act2_race(race_group)
        self.add(race_group)

        race_group.add_updater(update_act2_race)
        self.play(race_t.animate.set_value(m.t_max_b), run_time=4.0, rate_func=linear)
        race_group.remove_updater(update_act2_race)
        update_act2_race(race_group)

        # Beat 3: Call out the FAKE HILL (Pull-Up) & FAKE BOWL (Push-Down) + Costly Dry-Hole Drill Test!
        iu_salt = int(round(m.salt_u * (m.nu_b - 1)))
        iu_gas = int(round(m.gas_u * (m.nu_b - 1)))
        x_r_salt = (r_cx - 0.5 * pw) + m.salt_u * pw
        x_r_gas = (r_cx - 0.5 * pw) + m.gas_u * pw
        y_r_salt = y_top - (float(m.flat_horizon_twt[1][iu_salt]) / m.t_max_b) * ph
        y_r_gas = y_top - (float(m.flat_horizon_twt[1][iu_gas]) / m.t_max_b) * ph

        pullup_arrow = Arrow(
            [x_r_salt, float(ys_ref_flat[0]) - 0.04, 0],
            [x_r_salt, y_r_salt + 0.04, 0],
            buff=0.0,
            color=RED_B,
            stroke_width=3.0,
        )
        pushdown_arrow = Arrow(
            [x_r_gas, float(ys_ref_flat[0]) + 0.04, 0],
            [x_r_gas, y_r_gas - 0.04, 0],
            buff=0.0,
            color=BLUE_B,
            stroke_width=3.0,
        )

        fake_hill_badge = self._make_badge(
            "FAKE HILL! (Early Echo)", RED_B, fill_col="#241114", font_size=12, max_w=2.45
        ).move_to([x_r_salt + 0.12, y_r_salt - 0.56, 0])
        fake_bowl_badge = self._make_badge(
            "FAKE BOWL! (Late Echo)", BLUE_B, fill_col="#101C2B", font_size=12, max_w=2.45
        ).move_to([x_r_gas - 0.12, y_r_gas + 0.54, 0])

        self.play(
            Create(ref_flat_dash),
            Create(warped_floor_curve),
            GrowArrow(pullup_arrow),
            GrowArrow(pushdown_arrow),
            FadeIn(fake_hill_badge, scale=1.08),
            FadeIn(fake_bowl_badge, scale=1.08),
            run_time=1.2,
        )

        # Drill the promising "Fake Hill" on the Time section -> lands on a flat, barren floor in Reality!
        x_l_salt = (l_cx - 0.5 * pw) + m.salt_u * pw
        y_l_floor = y_top - (2.00 / m.z_max_b) * ph

        rig_r = Polygon(
            [x_r_salt - 0.13, y_top, 0],
            [x_r_salt + 0.13, y_top, 0],
            [x_r_salt + 0.04, y_top + 0.26, 0],
            [x_r_salt - 0.04, y_top + 0.26, 0],
            stroke_color=RED_B,
            stroke_width=1.8,
        )
        rig_l = Polygon(
            [x_l_salt - 0.13, y_top, 0],
            [x_l_salt + 0.13, y_top, 0],
            [x_l_salt + 0.04, y_top + 0.26, 0],
            [x_l_salt - 0.04, y_top + 0.26, 0],
            stroke_color=RED_B,
            stroke_width=1.8,
        )
        drill_r = Line([x_r_salt, y_top, 0], [x_r_salt, y_r_salt, 0], color=RED_B, stroke_width=3.0)
        drill_l = Line([x_l_salt, y_top, 0], [x_l_salt, y_l_floor, 0], color=RED_B, stroke_width=3.0)

        dry_badge = self._make_badge(
            "NO HILL HERE — COSTLY DRY HOLE!", RED_B, fill_col="#291013", font_size=12, max_w=3.2
        ).move_to([x_l_salt + 0.55, y_l_floor + 0.36, 0])

        takeaway = self._fit_text(
            "Fast rock above pulls echoes UP into a FAKE HILL; slow rock pushes echoes DOWN into a FAKE BOWL!",
            17,
            YELLOW_C,
            max_width=12.5,
        ).move_to([0.0, -3.32, 0])
        takeaway_box = SurroundingRectangle(
            takeaway, color=YELLOW_C, buff=0.12, corner_radius=0.08, stroke_width=1.7
        )

        self.play(FadeIn(rig_r), FadeIn(rig_l), Create(drill_r), Create(drill_l), run_time=1.1)
        self.play(
            FadeIn(dry_badge, scale=1.1),
            FadeIn(takeaway),
            Create(takeaway_box),
            run_time=1.0,
        )
        self.wait(2.4)

    # -------------------------------------------------------------------------
    # ACT 3: How Time-to-Depth Conversion Works (Stretching by Rock Speed)
    # -------------------------------------------------------------------------
    def act_3_how_conversion_stretches_to_meters(self):
        title = self._fit_text(
            "3. How Time-to-Depth Conversion Fixes It: Stretching by Rock Speed", 26, BLUE_B
        ).to_edge(UP, buff=0.18)

        rule_card = RoundedRectangle(
            width=10.6,
            height=0.46,
            corner_radius=0.08,
            fill_color="#111C2D",
            fill_opacity=0.96,
            stroke_color=YELLOW_C,
            stroke_width=1.6,
        ).next_to(title, DOWN, buff=0.08)
        rule_txt = self._fit_text(
            "Plain Rule:   Real Depth (meters)   =   ( Round-Trip Echo Time  ÷  2 )   ×   Rock Speed (m/s)",
            16,
            YELLOW_C,
            max_width=10.2,
        ).move_to(rule_card)

        m = self.model
        pw, ph = 5.30, 3.02
        py = -0.52
        l_cx, r_cx = -3.30, 3.40
        l_center = np.array([l_cx, py, 0.0])
        r_center = np.array([r_cx, py, 0.0])
        y_top = py + 0.5 * ph
        y_bot = py - 0.5 * ph

        # Left Panel: Our 2D Rock-Speed Map (from Well Logs + Survey Velocity Analysis / FWI)
        v_img = ImageMobject(velocity_to_rgb(m.v_map_b, scale=3))
        v_img.stretch_to_fit_width(pw)
        v_img.stretch_to_fit_height(ph)
        v_img.move_to(l_center)

        l_frame = Rectangle(width=pw, height=ph, stroke_color=TEAL_A, stroke_width=2.0).move_to(l_center)
        l_hdr = self._fit_text(
            "INPUT 1: 2D ROCK-SPEED MAP (km/s)", 15, TEAL_A, max_width=5.1
        ).move_to([l_cx, y_top + 0.44, 0])
        l_sub = self._fit_text(
            "From Calibration Well Logs + Survey Speed Analysis", 12, GREY_B, max_width=5.1
        ).move_to([l_cx, y_top + 0.19, 0])

        l_ticks = self._make_vertical_axis_ticks(
            l_cx - 0.5 * pw,
            y_top,
            y_bot,
            [("0.0", 0.0), ("1.0", 1.0 / 3.0), ("2.0", 2.0 / 3.0), ("3.0", 1.0)],
            "Depth (km)",
            col=TEAL_A,
        )

        # Calibration Well on Left Speed Map (u = 0.12)
        well_u = 0.12
        xw_l = (l_cx - 0.5 * pw) + well_u * pw
        cal_well = VGroup(
            DashedLine([xw_l, y_top, 0], [xw_l, y_bot + 0.15, 0], color=YELLOW_C, stroke_width=2.0, dash_length=0.07),
            Polygon(
                [xw_l - 0.12, y_top, 0],
                [xw_l + 0.12, y_top, 0],
                [xw_l + 0.04, y_top + 0.24, 0],
                [xw_l - 0.04, y_top + 0.24, 0],
                stroke_color=YELLOW_C,
                stroke_width=1.7,
            ),
            self._fit_text("Well Tie\n(Exact m)", 10, YELLOW_C).move_to([xw_l + 0.42, y_top - 0.28, 0]),
        )

        fast_note = self._make_badge(
            "Fast 4.3 km/s -> Stretch DOWN", YELLOW_C, fill_col="#231B0E", font_size=11, max_w=2.4
        ).move_to([(l_cx - 0.5 * pw) + m.salt_u * pw + 0.10, y_top - (m.salt_z / m.z_max_b) * ph, 0])
        slow_note = self._make_badge(
            "Slow 1.5 km/s -> Pull UP", TEAL_A, fill_col="#0D2026", font_size=11, max_w=2.2
        ).move_to([(l_cx - 0.5 * pw) + m.gas_u * pw - 0.06, y_top - (m.gas_z / m.z_max_b) * ph, 0])

        cbar = self._build_velocity_colorbar(
            np.array([l_cx, y_bot - 0.26, 0.0]), width=3.2, height=0.13
        )

        # Right Panel: Morphs live from BEFORE (Time in Seconds) -> AFTER (True Depth in km)!
        r_bg = Rectangle(
            width=pw,
            height=ph,
            fill_color="#0c121d",
            fill_opacity=0.96,
            stroke_color=ORANGE,
            stroke_width=2.2,
        ).move_to(r_center)

        r_hdr_before = self._fit_text(
            "BEFORE: SEISMIC IN TIME (Seconds)", 15, ORANGE, max_width=5.1
        ).move_to([r_cx, y_top + 0.44, 0])
        r_sub_before = self._fit_text(
            "Warped by Fake Hill (left) & Fake Bowl (right)", 12, RED_B, max_width=5.1
        ).move_to([r_cx, y_top + 0.19, 0])

        r_hdr_after = self._fit_text(
            "AFTER: CONVERTED TO DEPTH (Kilometers)", 15, GREEN_B, max_width=5.1
        ).move_to([r_cx, y_top + 0.44, 0])
        r_sub_after = self._fit_text(
            "True flat 2.0 km rock layer & exact meter thicknesses restored!", 12, GREEN_B, max_width=5.1
        ).move_to([r_cx, y_top + 0.19, 0])

        r_ticks_time = self._make_vertical_axis_ticks(
            r_cx - 0.5 * pw,
            y_top,
            y_bot,
            [
                ("0.0", 0.0),
                ("0.9", 0.9 / m.t_max_b),
                ("1.8", 1.8 / m.t_max_b),
                ("2.7", 2.7 / m.t_max_b),
            ],
            "Time (s)",
            col=ORANGE,
        )
        r_ticks_depth = self._make_vertical_axis_ticks(
            r_cx - 0.5 * pw,
            y_top,
            y_bot,
            [("0.0", 0.0), ("1.0", 1.0 / 3.0), ("2.0", 2.0 / 3.0), ("3.0", 1.0)],
            "Depth (km)",
            col=GREEN_B,
        )

        dx_wig = pw * (m.wig_us_b[1] - m.wig_us_b[0])
        baselines = VGroup()
        morph_wiggles = VGroup()
        for j, uw in enumerate(m.wig_us_b):
            xw = (r_cx - 0.5 * pw) + uw * pw
            baselines.add(
                Line([xw, y_top, 0], [xw, y_bot, 0], stroke_color=GREY_C, stroke_width=0.55, stroke_opacity=0.22)
            )
            morph_wiggles.add(VMobject(stroke_color=ORANGE, stroke_width=1.6, stroke_opacity=0.92))

        morph_horizon = VMobject(stroke_color=YELLOW_C, stroke_width=2.7)
        xs_r_dense = (r_cx - 0.5 * pw) + m.u_b * pw
        tfrac_floor_dense = m.flat_horizon_twt[1] / m.t_max_b
        zfrac_floor_dense = np.full_like(tfrac_floor_dense, 2.00 / m.z_max_b)

        conv_alpha = ValueTracker(0.0)

        def update_time_to_depth_morph(_mob):
            a = float(conv_alpha.get_value())
            w_col = interpolate_color(ORANGE, TEAL_A, a)
            for j, uw in enumerate(m.wig_us_b):
                xw = (r_cx - 0.5 * pw) + uw * pw
                v_frac = (1.0 - a) * m.wig_tfrac_on_z_b[j] + a * m.wig_zfrac_on_z_b
                mask = (v_frac >= 0.0) & (v_frac <= 1.0)
                ys = y_top - v_frac[mask] * ph
                xs = xw + (m.wig_sig_on_z_b[j, mask] / 0.68) * (dx_wig * 0.45)
                morph_wiggles[j].set_points_as_corners(np.column_stack([xs, ys, np.zeros_like(xs)]))
                morph_wiggles[j].set_stroke(color=w_col, opacity=0.92)

            h_frac = (1.0 - a) * tfrac_floor_dense + a * zfrac_floor_dense
            ys_h = y_top - h_frac * ph
            morph_horizon.set_points_as_corners(
                np.column_stack([xs_r_dense, ys_h, np.zeros_like(xs_r_dense)])
            )
            morph_horizon.set_stroke(color=interpolate_color(YELLOW_C, GREEN_B, a))

        update_time_to_depth_morph(morph_wiggles)

        # Visual stretch/pull action arrows on the Right Panel before morphing
        iu_salt = int(round(m.salt_u * (m.nu_b - 1)))
        iu_gas = int(round(m.gas_u * (m.nu_b - 1)))
        x_rs = (r_cx - 0.5 * pw) + m.salt_u * pw
        x_rg = (r_cx - 0.5 * pw) + m.gas_u * pw
        y_t_salt = y_top - float(tfrac_floor_dense[iu_salt]) * ph
        y_t_gas = y_top - float(tfrac_floor_dense[iu_gas]) * ph
        y_z_flat = y_top - (2.00 / m.z_max_b) * ph

        stretch_down_arrows = VGroup(
            *[
                Arrow(
                    [x_rs + dx, y_t_salt - 0.03, 0],
                    [x_rs + dx, y_z_flat + 0.03, 0],
                    buff=0.0,
                    color=YELLOW_C,
                    stroke_width=2.8,
                )
                for dx in (-0.24, 0.0, 0.24)
            ]
        )
        pull_up_arrows = VGroup(
            *[
                Arrow(
                    [x_rg + dx, y_t_gas + 0.03, 0],
                    [x_rg + dx, y_z_flat - 0.03, 0],
                    buff=0.0,
                    color=TEAL_A,
                    stroke_width=2.8,
                )
                for dx in (-0.24, 0.0, 0.24)
            ]
        )

        # Beat 1: Show Plain Rule + Speed Map (Left) + Warped Time Picture (Right)
        self.play(Write(title), FadeIn(rule_card), FadeIn(rule_txt), run_time=1.0)
        self.add(v_img)
        self.play(
            Create(l_frame),
            FadeIn(l_hdr),
            FadeIn(l_sub),
            FadeIn(l_ticks),
            FadeIn(cal_well),
            FadeIn(fast_note),
            FadeIn(slow_note),
            FadeIn(cbar),
            FadeIn(r_bg),
            FadeIn(r_hdr_before),
            FadeIn(r_sub_before),
            FadeIn(r_ticks_time),
            Create(baselines),
            FadeIn(morph_wiggles),
            Create(morph_horizon),
            run_time=1.4,
        )
        self.play(
            LaggedStart(*(GrowArrow(a) for a in stretch_down_arrows), lag_ratio=0.12),
            LaggedStart(*(GrowArrow(a) for a in pull_up_arrows), lag_ratio=0.12),
            run_time=0.9,
        )
        self.wait(1.0)

        # Beat 2: Smoothly convert every wiggle trace from Seconds -> True Kilometers!
        morph_grp = VGroup(morph_wiggles, morph_horizon)
        morph_grp.add_updater(update_time_to_depth_morph)
        self.play(
            conv_alpha.animate.set_value(1.0),
            ReplacementTransform(r_hdr_before, r_hdr_after),
            ReplacementTransform(r_sub_before, r_sub_after),
            ReplacementTransform(r_ticks_time, r_ticks_depth),
            r_bg.animate.set_stroke(color=GREEN_B, width=2.3),
            FadeOut(stretch_down_arrows),
            FadeOut(pull_up_arrows),
            run_time=3.0,
            rate_func=smooth,
        )
        morph_grp.remove_updater(update_time_to_depth_morph)
        update_time_to_depth_morph(morph_grp)

        restored_badge = self._make_badge(
            "Fake Hill & Fake Bowl GONE — True 2.0 km Flat Layer Restored!",
            GREEN_B,
            fill_col="#0E2318",
            font_size=12,
            max_w=4.8,
        ).move_to([r_cx, y_z_flat - 0.34, 0])

        takeaway = self._fit_text(
            "Multiplying one-way echo time by the 2D rock-speed map puts every layer at its TRUE METER DEPTH!",
            17,
            YELLOW_C,
            max_width=12.5,
        ).move_to([0.0, -3.34, 0])
        takeaway_box = SurroundingRectangle(
            takeaway, color=YELLOW_C, buff=0.12, corner_radius=0.08, stroke_width=1.7
        )

        self.play(
            FadeIn(restored_badge, scale=1.06),
            FadeIn(takeaway),
            Create(takeaway_box),
            run_time=1.0,
        )
        self.wait(2.4)

    # -------------------------------------------------------------------------
    # ACT 4: Real-World Payoff — Even Real Traps Shift Their Peak in Time!
    # -------------------------------------------------------------------------
    def act_4_real_trap_shifted_peak_payoff(self):
        title = self._fit_text(
            "4. Why Drills Need It: Even Real Traps Shift Their Highest Spot in Time!", 25, BLUE_B
        ).to_edge(UP, buff=0.18)
        subtitle = self._fit_text(
            "Even AFTER Migration, a fast rock overhang on the left pulls the Time Peak sideways away from the real oil/gas crest!",
            15,
            GREY_B,
            max_width=12.6,
        ).next_to(title, DOWN, buff=0.08)

        m = self.model
        pw, ph = 5.38, 3.16
        py = -0.38
        l_cx, r_cx = -3.26, 3.40
        l_center = np.array([l_cx, py, 0.0])
        r_center = np.array([r_cx, py, 0.0])
        y_top = py + 0.5 * ph
        y_bot = py - 0.5 * ph

        # Left Panel: Migrated Seismic Section STILL IN TIME (Seconds)
        l_bg = Rectangle(
            width=pw,
            height=ph,
            fill_color="#0c121d",
            fill_opacity=0.96,
            stroke_color=ORANGE,
            stroke_width=2.0,
        ).move_to(l_center)
        l_hdr = self._fit_text(
            "MIGRATED SEISMIC IN TIME (Seconds)", 15, ORANGE, max_width=5.2
        ).move_to([l_cx, y_top + 0.48, 0])
        l_sub = self._fit_text(
            "Fast overhang on left pulls the dome's peak LEFTWARD!", 12, GREY_B, max_width=5.2
        ).move_to([l_cx, y_top + 0.22, 0])

        l_ticks = self._make_vertical_axis_ticks(
            l_cx - 0.5 * pw,
            y_top,
            y_bot,
            [
                ("0.0", 0.0),
                ("0.9", 0.9 / m.t_max_c),
                ("1.8", 1.8 / m.t_max_c),
                ("2.6", 2.6 / m.t_max_c),
            ],
            "Echo Time (s)",
            col=ORANGE,
        )

        # Build wiggle traces + positive-lobe teal fills for Left (Time) section
        dx_wig = pw * (m.wig_us_c[1] - m.wig_us_c[0])
        ys_t_wig = y_top - (m.t_samples_c / m.t_max_c) * ph
        l_baselines, l_lobes, l_wiggles = VGroup(), VGroup(), VGroup()
        for j, uw in enumerate(m.wig_us_c):
            xw = (l_cx - 0.5 * pw) + uw * pw
            deflect = (m.wig_time_c[j] / 0.72) * (dx_wig * 0.46)
            l_baselines.add(
                Line([xw, y_top, 0], [xw, y_bot, 0], stroke_color=GREY_C, stroke_width=0.5, stroke_opacity=0.22)
            )
            fill_pts = np.vstack(
                [
                    [xw, y_top, 0.0],
                    np.column_stack([xw + np.maximum(deflect, 0.0), ys_t_wig, np.zeros(m.ns_c)]),
                    [xw, y_bot, 0.0],
                ]
            )
            l_lobes.add(Polygon(*fill_pts, fill_color=ORANGE, fill_opacity=0.30, stroke_width=0))
            l_wiggles.add(
                VMobject(stroke_color=WHITE, stroke_width=1.35, stroke_opacity=0.88).set_points_as_corners(
                    np.column_stack([xw + deflect, ys_t_wig, np.zeros(m.ns_c)])
                )
            )

        xs_l_dense = (l_cx - 0.5 * pw) + m.u_c * pw
        ys_l_dome = y_top - (m.t_dome_top / m.t_max_c) * ph
        l_dome_curve = VMobject(stroke_color=ORANGE, stroke_width=2.6).set_points_as_corners(
            np.column_stack([xs_l_dense, ys_l_dome, np.zeros(m.nu_c)])
        )

        # Subtle outline of the fast overhang in Time on Left Panel
        ov_mask = m.z_overhang_bot > 0.40
        ov_idx = np.where(ov_mask)[0]
        l_ov_poly = VMobject()
        if len(ov_idx) >= 4:
            ox = xs_l_dense[ov_idx]
            oy_top = y_top - (0.28 / 1.95 * 2.0 / m.t_max_c) * ph * np.ones_like(ox)
            oy_bot = y_top - (m.t_overhang_bot[ov_idx] / m.t_max_c) * ph
            l_ov_poly = Polygon(
                *np.vstack(
                    [
                        np.column_stack([ox, oy_top, np.zeros_like(ox)]),
                        np.column_stack([ox[::-1], oy_bot[::-1], np.zeros_like(ox)]),
                    ]
                ),
                fill_color=YELLOW_C,
                fill_opacity=0.18,
                stroke_color=YELLOW_C,
                stroke_width=1.4,
            )
        l_ov_lbl = self._fit_text("Fast Rock Overhang\n(4.3 km/s)", 11, YELLOW_C).move_to(
            [(l_cx - 0.5 * pw) + 0.34 * pw, y_top - 0.44, 0]
        )

        # Right Panel: Converted Seismic Section IN TRUE DEPTH (Kilometers)
        r_bg = Rectangle(
            width=pw,
            height=ph,
            fill_color="#0c121d",
            fill_opacity=0.96,
            stroke_color=GREEN_B,
            stroke_width=2.2,
        ).move_to(r_center)
        r_hdr = self._fit_text(
            "CONVERTED SEISMIC IN DEPTH (Kilometers)", 15, GREEN_B, max_width=5.2
        ).move_to([r_cx, y_top + 0.48, 0])
        r_sub = self._fit_text(
            "True rock shapes in meters + real shallowest oil/gas crest!", 12, GREEN_B, max_width=5.2
        ).move_to([r_cx, y_top + 0.22, 0])

        r_ticks = self._make_vertical_axis_ticks(
            r_cx - 0.5 * pw,
            y_top,
            y_bot,
            [("0.0", 0.0), ("1.0", 1.0 / 3.0), ("2.0", 2.0 / 3.0), ("3.0", 1.0)],
            "True Depth (km)",
            col=GREEN_B,
        )

        xs_r_dense = (r_cx - 0.5 * pw) + m.u_c * pw
        ys_r_dome = y_top - (m.z_dome_top / m.z_max_c) * ph
        ys_r_base = y_top - (m.z_dome_base / m.z_max_c) * ph
        y_r_owc = y_top - (m.z_owc / m.z_max_c) * ph

        # Fast overhang polygon in True Depth on Right Panel
        r_ov_poly = VMobject()
        if len(ov_idx) >= 4:
            rx = xs_r_dense[ov_idx]
            ry_top = y_top - (m.z_overhang_top[ov_idx] / m.z_max_c) * ph
            ry_bot = y_top - (m.z_overhang_bot[ov_idx] / m.z_max_c) * ph
            r_ov_poly = Polygon(
                *np.vstack(
                    [
                        np.column_stack([rx, ry_top, np.zeros_like(rx)]),
                        np.column_stack([rx[::-1], ry_bot[::-1], np.zeros_like(rx)]),
                    ]
                ),
                fill_color=YELLOW_C,
                fill_opacity=0.20,
                stroke_color=YELLOW_C,
                stroke_width=1.4,
            )

        # Golden Hydrocarbon Gas/Oil Cap trapped above z_owc (1.85 km) at the TRUE crest (u = 0.68)!
        hc_mask = m.z_dome_top < m.z_owc
        hc_idx = np.where(hc_mask)[0]
        gas_cap = VMobject()
        if len(hc_idx) >= 4:
            gx = xs_r_dense[hc_idx]
            gy_top = ys_r_dome[hc_idx]
            gy_bot = np.maximum(ys_r_base[hc_idx], y_r_owc)
            gas_cap = Polygon(
                *np.vstack(
                    [
                        np.column_stack([gx, gy_top, np.zeros_like(gx)]),
                        np.column_stack([gx[::-1], gy_bot[::-1], np.zeros_like(gx)]),
                    ]
                ),
                fill_color=YELLOW_C,
                fill_opacity=0.52,
                stroke_color=YELLOW_B,
                stroke_width=1.5,
            )

        owc_line = DashedLine(
            [r_cx - 0.5 * pw + 0.12, y_r_owc, 0],
            [r_cx + 0.5 * pw - 0.12, y_r_owc, 0],
            color=BLUE_B,
            stroke_width=1.6,
            dash_length=0.08,
        )
        owc_lbl = self._fit_text("Oil/Water Line (1.85 km)", 10, BLUE_B).move_to(
            [r_cx + 0.5 * pw - 1.05, y_r_owc - 0.14, 0]
        )

        # Build wiggle traces + positive-lobe teal fills for Right (True Depth) section
        ys_z_wig = y_top - (m.z_samples_c / m.z_max_c) * ph
        r_baselines, r_lobes, r_wiggles = VGroup(), VGroup(), VGroup()
        for j, uw in enumerate(m.wig_us_c):
            xw = (r_cx - 0.5 * pw) + uw * pw
            deflect = (m.wig_depth_c[j] / 0.72) * (dx_wig * 0.46)
            r_baselines.add(
                Line([xw, y_top, 0], [xw, y_bot, 0], stroke_color=GREY_C, stroke_width=0.5, stroke_opacity=0.22)
            )
            fill_pts = np.vstack(
                [
                    [xw, y_top, 0.0],
                    np.column_stack([xw + np.maximum(deflect, 0.0), ys_z_wig, np.zeros(m.ns_c)]),
                    [xw, y_bot, 0.0],
                ]
            )
            r_lobes.add(Polygon(*fill_pts, fill_color=TEAL_A, fill_opacity=0.34, stroke_width=0))
            r_wiggles.add(
                VMobject(stroke_color=WHITE, stroke_width=1.35, stroke_opacity=0.88).set_points_as_corners(
                    np.column_stack([xw + deflect, ys_z_wig, np.zeros(m.ns_c)])
                )
            )

        r_dome_curve = VMobject(stroke_color=TEAL_A, stroke_width=2.6).set_points_as_corners(
            np.column_stack([xs_r_dense, ys_r_dome, np.zeros(m.nu_c)])
        )

        # Calibration Well on far left of Depth panel (u = 0.11)
        x_cal = (r_cx - 0.5 * pw) + 0.11 * pw
        cal_well = VGroup(
            DashedLine([x_cal, y_top, 0], [x_cal, y_bot + 0.16, 0], color=GREY_A, stroke_width=1.6, dash_length=0.07),
            self._fit_text("Well Tie", 10, GREY_A).move_to([x_cal + 0.24, y_top - 0.18, 0]),
        )

        # Peak markers & Two-Well Drilling Showdown!
        x_l_tpeak = (l_cx - 0.5 * pw) + m.time_peak_u * pw
        y_l_tpeak = y_top - (m.t_at_time_peak / m.t_max_c) * ph

        x_r_tpeak = (r_cx - 0.5 * pw) + m.time_peak_u * pw
        y_r_tpeak = y_top - (m.z_at_time_peak / m.z_max_c) * ph

        x_r_dpeak = (r_cx - 0.5 * pw) + m.depth_peak_u * pw
        y_r_dpeak = y_top - (m.z_at_depth_peak / m.z_max_c) * ph

        time_peak_dot = Dot([x_l_tpeak, y_l_tpeak, 0], radius=0.075, color=RED_B)
        time_peak_tag = self._make_badge(
            "Apparent Peak in TIME", RED_B, fill_col="#261114", font_size=11, max_w=2.4
        ).move_to([x_l_tpeak + 0.25, y_l_tpeak - 0.42, 0])

        depth_peak_dot = Dot([x_r_dpeak, y_r_dpeak, 0], radius=0.075, color=GREEN_B)

        # Well A (Red): Drilled at the "Time Peak" (u ~ 0.41) -> lands BELOW water contact in wet rock!
        rig_l_a = Polygon(
            [x_l_tpeak - 0.11, y_top, 0],
            [x_l_tpeak + 0.11, y_top, 0],
            [x_l_tpeak + 0.04, y_top + 0.23, 0],
            [x_l_tpeak - 0.04, y_top + 0.23, 0],
            stroke_color=RED_B,
            stroke_width=1.8,
        )
        drill_l_a = Line([x_l_tpeak, y_top, 0], [x_l_tpeak, y_l_tpeak, 0], color=RED_B, stroke_width=2.8)

        rig_r_a = Polygon(
            [x_r_tpeak - 0.11, y_top, 0],
            [x_r_tpeak + 0.11, y_top, 0],
            [x_r_tpeak + 0.04, y_top + 0.23, 0],
            [x_r_tpeak - 0.04, y_top + 0.23, 0],
            stroke_color=RED_B,
            stroke_width=1.8,
        )
        drill_r_a = Line([x_r_tpeak, y_top, 0], [x_r_tpeak, y_r_tpeak, 0], color=RED_B, stroke_width=2.8)
        miss_badge = self._make_badge(
            "Time-Peak Well: MISS! (Wet Flank, 1.98 km)",
            RED_B,
            fill_col="#291013",
            font_size=11,
            max_w=3.1,
        ).move_to([x_r_tpeak - 0.15, y_r_tpeak - 0.36, 0])

        # Well B (Green): Drilled at the "Depth Peak" (u = 0.68) -> hits true shallowest gas/oil crest!
        rig_r_b = Polygon(
            [x_r_dpeak - 0.11, y_top, 0],
            [x_r_dpeak + 0.11, y_top, 0],
            [x_r_dpeak + 0.04, y_top + 0.23, 0],
            [x_r_dpeak - 0.04, y_top + 0.23, 0],
            stroke_color=GREEN_B,
            stroke_width=1.9,
        )
        drill_r_b = Line([x_r_dpeak, y_top, 0], [x_r_dpeak, y_r_dpeak + 0.05, 0], color=GREEN_B, stroke_width=3.0)
        hit_badge = self._make_badge(
            "Depth-Peak Well: HIT! (True Crest, 1.68 km)",
            GREEN_B,
            fill_col="#0E2518",
            font_size=11,
            max_w=3.2,
        ).move_to([x_r_dpeak + 0.08, y_top - 0.40, 0])

        shift_arrow = Arrow(
            [x_r_tpeak + 0.06, y_r_dpeak + 0.22, 0],
            [x_r_dpeak - 0.06, y_r_dpeak + 0.22, 0],
            buff=0.0,
            color=YELLOW_C,
            stroke_width=2.6,
        )

        # Beat 1: Show Migrated Time Section (Left) vs Depth-Converted Section (Right)
        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(l_bg),
            FadeIn(l_hdr),
            FadeIn(l_sub),
            FadeIn(l_ticks),
            FadeIn(l_ov_poly),
            FadeIn(l_ov_lbl),
            Create(l_baselines),
            FadeIn(l_lobes),
            LaggedStart(*(Create(w) for w in l_wiggles), lag_ratio=0.015),
            Create(l_dome_curve),
            run_time=1.5,
        )
        self.play(
            FadeIn(time_peak_dot, scale=1.3),
            FadeIn(time_peak_tag),
            FadeIn(r_bg),
            FadeIn(r_hdr),
            FadeIn(r_sub),
            FadeIn(r_ticks),
            FadeIn(r_ov_poly),
            FadeIn(gas_cap),
            Create(owc_line),
            FadeIn(owc_lbl),
            FadeIn(cal_well),
            Create(r_baselines),
            FadeIn(r_lobes),
            LaggedStart(*(Create(w) for w in r_wiggles), lag_ratio=0.015),
            Create(r_dome_curve),
            FadeIn(depth_peak_dot, scale=1.3),
            run_time=1.7,
        )

        # Beat 2: Drill the "Time Peak" (Wet Flank Miss!) vs the "Depth Peak" (True Reservoir Crest Hit!)
        self.play(
            FadeIn(rig_l_a),
            FadeIn(rig_r_a),
            Create(drill_l_a),
            Create(drill_r_a),
            run_time=1.0,
        )
        self.play(
            FadeIn(miss_badge, scale=1.08),
            GrowArrow(shift_arrow),
            run_time=0.9,
        )
        self.play(
            FadeIn(rig_r_b),
            Create(drill_r_b),
            FadeIn(hit_badge, scale=1.08),
            run_time=1.0,
        )

        # Final Presentation Summary Strip
        summary_strip = VGroup(
            RoundedRectangle(
                width=12.3,
                height=0.54,
                corner_radius=0.10,
                fill_color="#111A29",
                fill_opacity=0.96,
                stroke_color=TEAL_B,
                stroke_width=1.7,
            ),
            self._fit_text(
                "WHY WE NEED IT:   Migration fixes echo ANGLES, but Time-to-Depth Conversion gives TRUE METER SHAPES & DRILL DEPTHS!",
                15,
                YELLOW_C,
                max_width=11.9,
            ),
        )
        summary_strip[1].move_to(summary_strip[0])
        summary_strip.move_to([0.0, -3.32, 0])

        self.play(FadeIn(summary_strip, shift=UP * 0.08), run_time=0.9)
        self.wait(3.2)
