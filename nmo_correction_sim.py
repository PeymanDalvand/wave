"""General-audience animation: Normal Moveout (NMO) Correction & Stacking.

Direct continuation of ``well_tie_source_extraction_sim.py`` (after Well-Tie
de-blurring has sharpened each trace into crisp echoes).

Story arc (``NMOCorrectionSim``):
1. **Multi-Angle CMP Illumination -> Why Flat Rock Looks Curved**: Opens on the
   full 2D survey cross-section to show how every vertical line (CMP) is
   illuminated several times — like taking photographs of the same underground
   line from narrow, medium, and wide angles — then opens one CMP gather to show
   why wider-angle rays arrive later along curved hyperbolas.
2. **Finding the Right Speed (Velocity Analysis)**: Sweeps a trial rock speed
   across the CMP gather and watches a live Alignment (Semblance) chart peak as
   each layer snaps flat — picking the true depth-varying speed profile v_RMS(t0).
3. **Applying NMO Correction & The Stretch Mute**: Flattens all three layers
   using v_RMS(t0), zooms in on a shallow far-offset echo to show NMO wavelet
   stretch (explaining why de-blurring must happen BEFORE NMO), and applies a
   35% stretch mute to remove distorted samples.
4. **The Payoff — Stacking Out the Noise**: Takes a noisy field CMP gather,
   contrasts stacking without NMO (smeared/canceled) against NMO + Mute + Stack
   (random noise cancels while flat echoes add constructively), and reveals the
   clean 4-layer underground map.
5. **The Big Picture — Full Stacked Seismic Section**: Zooms back out to the
   same 26-midpoint survey cross-section from ``well_tie_source_extraction_sim``
   and sweeps NMO + Stacking across every midpoint to replace noisy traces with
   a crisp, continuous 2D Stacked Seismic Section.

Render command:
    manim -pql nmo_correction_sim.py NMOCorrectionSim
"""

from manim import *
import numpy as np


# =============================================================================
# PHYSICS ENGINE: CMP GATHER, DIX VELOCITY, SEMBLANCE, NMO & STACKING
# =============================================================================
class NMOModel:
    """Precomputes 1D layered Earth, CMP hyperbolas, semblance, NMO, and stack."""

    def __init__(self, nt: int = 400, dt: float = 0.0025, n_offsets: int = 13):
        self.nt = nt
        self.dt = dt
        self.t = np.arange(nt) * dt  # 0.0 to 1.0 s two-way time

        # Exact same 4 geological layers & 3 interfaces as well_tie_source_extraction_sim.py
        self.interfaces = [0.26, 0.54, 0.78]  # Zero-offset two-way time t0 (s)
        self.reflections = [-0.32, +0.56, -0.28]
        self.layer_names = ["Soft Shale", "Gas Sand", "Hard Limestone", "Deep Shale"]
        self.layer_colors = ["#23395B", "#6B4E2E", "#1F5E5B", "#2C3545"]

        # Layer interval sound speeds (m/s) -> continuous Dix RMS velocity profile
        self.v_int = [1800.0, 2350.0, 3150.0]
        v_int_t = np.where(
            self.t <= self.interfaces[0],
            self.v_int[0],
            np.where(self.t <= self.interfaces[1], self.v_int[1], self.v_int[2]),
        )
        cum_v2 = np.cumsum(v_int_t ** 2) * dt
        self.v_rms_profile = np.sqrt(cum_v2 / np.maximum(self.t + dt, dt))
        self.v_rms_profile[0] = self.v_int[0]
        self.v_rms_interfaces = [
            float(self.v_rms_profile[int(round(t0 / dt))]) for t0 in self.interfaces
        ]

        # Survey geometry: 13 symmetric source-receiver offsets from 0 m to 800 m
        self.n_offsets = n_offsets
        self.max_offset = 800.0
        self.offsets = np.linspace(0.0, self.max_offset, n_offsets)

        # Clean, de-blurred zero-phase wavelet (f0 = 26 Hz) coming out of Part 1
        self.f0 = 26.0
        self.stretch_mute_limit = 0.35  # Mute samples stretched by more than 35%

        # Build clean CMP gather: shape (n_offsets, nt)
        self.cmp_clean = self._synthesize_cmp_gather()
        self.cmp_max = float(np.max(np.abs(self.cmp_clean)))

        # Apply exact NMO with true depth-varying v_RMS(t0): unmuted vs. stretch-muted
        self.cmp_nmo_unmuted = self.apply_nmo(self.cmp_clean, self.v_rms_profile, stretch_mute=None)
        self.cmp_nmo_muted, self.mute_mask = self.apply_nmo(
            self.cmp_clean, self.v_rms_profile, stretch_mute=self.stretch_mute_limit, return_mask=True
        )

        # Exact mute boundary curve t_mute(x) where (t(t0, x) - t0) / t0 == stretch_mute_limit
        self.mute_boundary_t0 = self._compute_mute_boundary(self.stretch_mute_limit)

        # Act 2 Velocity Analysis: real semblance across trial speeds 1300..3200 m/s
        self.v_grid = np.linspace(1300.0, 3200.0, 120)
        self.semblance_curves = self._compute_layer_semblance(self.v_grid)

        # Act 4 Noisy Field CMP Gather + Stacking Payoff
        rng = np.random.default_rng(42)
        raw_noise = rng.standard_normal((n_offsets, nt))
        # Band-limit noise to seismic frequencies so it looks like real field noise
        kernel = np.hanning(9)
        kernel /= np.sum(kernel)
        band_noise = np.array([np.convolve(row, kernel, mode="same") for row in raw_noise])
        band_noise /= np.std(band_noise) + 1e-12
        self.noise_sigma = 0.30
        self.cmp_noisy = self.cmp_clean + self.noise_sigma * band_noise
        self.noisy_max = float(np.max(np.abs(self.cmp_noisy)))

        self.cmp_noisy_nmo_muted, _ = self.apply_nmo(
            self.cmp_noisy, self.v_rms_profile, stretch_mute=self.stretch_mute_limit, return_mask=True
        )
        # Stack WITHOUT NMO (curves smear and cancel)
        self.stack_raw_noisy = np.mean(self.cmp_noisy, axis=0)
        # Stack WITH NMO + Stretch Mute (normalize by active unmuted fold at each time)
        active_fold = np.maximum(np.sum(self.mute_mask, axis=0), 1.0)
        self.stack_nmo_noisy = np.sum(self.cmp_noisy_nmo_muted, axis=0) / active_fold

        # Measure actual noise reduction in quiet windows between reflections
        quiet = np.ones(nt, dtype=bool)
        for t0 in self.interfaces:
            idx = int(round(t0 / dt))
            quiet[max(0, idx - 22) : min(nt, idx + 22)] = False
        quiet[:25] = False  # Exclude muted shallow top
        single_rms = float(np.std(self.cmp_noisy[:, quiet]))
        stack_rms = float(np.std(self.stack_nmo_noisy[quiet]))
        self.noise_reduction_factor = single_rms / (stack_rms + 1e-12)

    @staticmethod
    def _ricker(tau: np.ndarray, f0: float) -> np.ndarray:
        arg = (np.pi * f0 * tau) ** 2
        return (1.0 - 2.0 * arg) * np.exp(-arg)

    def hyperbola_time(self, t0: float, x: np.ndarray | float, v: float) -> np.ndarray | float:
        """Exact hyperbolic two-way reflection travel time t(x) = sqrt(t0^2 + (x/v)^2)."""
        return np.sqrt(t0 ** 2 + (x / v) ** 2)

    def _synthesize_cmp_gather(self) -> np.ndarray:
        gather = np.zeros((self.n_offsets, self.nt), dtype=np.float64)
        for j, x in enumerate(self.offsets):
            for t0, amp, v_rms in zip(self.interfaces, self.reflections, self.v_rms_interfaces):
                t_arr = float(self.hyperbola_time(t0, x, v_rms))
                gather[j] += amp * self._ricker(self.t - t_arr, self.f0)
        return gather

    def apply_nmo(
        self,
        gather: np.ndarray,
        v_model: float | np.ndarray,
        stretch_mute: float | None = None,
        return_mask: bool = False,
    ):
        """Sample-by-sample NMO mapping d_NMO(t0, x) = d(sqrt(t0^2 + (x/v)^2), x)."""
        v_arr = (
            np.full(self.nt, float(v_model), dtype=np.float64)
            if np.isscalar(v_model)
            else np.asarray(v_model, dtype=np.float64)
        )
        out = np.zeros_like(gather)
        mask = np.ones_like(gather)
        t_safe = np.maximum(self.t, 1e-4)

        for j, x in enumerate(self.offsets):
            t_raw = np.sqrt(self.t ** 2 + (x / v_arr) ** 2)
            tr = np.interp(t_raw, self.t, gather[j], left=0.0, right=0.0)
            if stretch_mute is not None:
                stretch = (t_raw - self.t) / t_safe
                # Smooth taper across [stretch_mute, stretch_mute + 0.06]
                w = np.clip((stretch_mute + 0.06 - stretch) / 0.06, 0.0, 1.0)
                w = np.where(self.t < 0.02, 0.0 if x > 0 else 1.0, w)
                tr = tr * w
                mask[j] = w
            out[j] = tr

        if return_mask:
            return out, mask
        return out

    def _compute_mute_boundary(self, limit: float) -> np.ndarray:
        """Largest zero-offset time t0(x) where kinematic stretch exceeds `limit`."""
        t_safe = np.maximum(self.t, 1e-4)
        boundary = np.zeros(self.n_offsets, dtype=np.float64)
        for j, x in enumerate(self.offsets):
            t_raw = np.sqrt(self.t ** 2 + (x / self.v_rms_profile) ** 2)
            stretch = (t_raw - self.t) / t_safe
            muted_idx = np.where(stretch > limit)[0]
            boundary[j] = float(self.t[muted_idx[-1]]) if len(muted_idx) > 0 else 0.0
        return boundary

    def _compute_layer_semblance(self, v_grid: np.ndarray) -> np.ndarray:
        """Semblance alignment score S(layer, v) in [0, 1] for each of the 3 reflectors."""
        curves = np.zeros((len(self.interfaces), len(v_grid)), dtype=np.float64)
        half_win = 10  # +/- 25 ms window around each zero-offset reflector time
        for iv, v_try in enumerate(v_grid):
            nmo_try = self.apply_nmo(self.cmp_clean, float(v_try), stretch_mute=None)
            for k, t0 in enumerate(self.interfaces):
                c_idx = int(round(t0 / self.dt))
                lo, hi = max(0, c_idx - half_win), min(self.nt, c_idx + half_win + 1)
                win = nmo_try[:, lo:hi]
                num = float(np.sum(np.sum(win, axis=0) ** 2))
                den = float(self.n_offsets * np.sum(win ** 2)) + 1e-12
                curves[k, iv] = num / den
        return curves


# =============================================================================
# MAIN MANIM SCENE
# =============================================================================
class NMOCorrectionSim(Scene):
    """Plain-language animation of NMO geometry, velocity picking, stretch, and stacking."""

    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.model = NMOModel()

        self.act_1_why_flat_layers_look_curved()
        self._clear_stage()

        self.act_2_velocity_analysis()
        self._clear_stage()

        self.act_3_nmo_correction_and_stretch()
        self._clear_stage()

        self.act_4_stacking_payoff()
        self._clear_stage()

        self.act_5_full_survey_stacked_section()

    # -------------------------------------------------------------------------
    # Shared visual helpers (matched to well_tie_source_extraction_sim.py)
    # -------------------------------------------------------------------------
    def _clear_stage(self):
        for mob in list(self.mobjects):
            for sub in mob.get_family():
                sub.clear_updaters()
        if self.mobjects:
            self.play(*[FadeOut(mob) for mob in list(self.mobjects)], run_time=0.55)
        self.clear()

    @staticmethod
    def _fit_text(content: str, font_size: int = 22, color=WHITE, max_width: float = 12.2) -> Text:
        txt = Text(content, font_size=font_size, color=color)
        if txt.width > max_width:
            txt.scale_to_fit_width(max_width)
        return txt

    @staticmethod
    def _vertical_trace_points(
        x_center: float,
        y_top: float,
        y_bot: float,
        max_half_w: float,
        trace: np.ndarray,
        max_amp: float,
        frac: float = 1.0,
    ) -> np.ndarray:
        n_total = len(trace)
        n_vis = max(2, int(round(np.clip(frac, 0.0, 1.0) * n_total)))
        ys = y_top - np.linspace(0.0, 1.0, n_total)[:n_vis] * (y_top - y_bot)
        xs = x_center + np.clip(trace[:n_vis] / (max_amp + 1e-12), -1.0, 1.0) * max_half_w
        return np.column_stack([xs, ys, np.zeros(n_vis)])

    def _build_flat_earth_block(self, x_center: float, width: float, y_top: float, y_bot: float, show_labels: bool = True):
        """Flat 4-layer subsurface block matching WellTieSourceExtraction."""
        col_h = y_top - y_bot
        edges = [0.0, *self.model.interfaces, 1.0]
        layers = VGroup()
        labels = VGroup()
        for k in range(4):
            z0, z1 = edges[k], edges[k + 1]
            h = (z1 - z0) * col_h
            ym = y_top - 0.5 * (z0 + z1) * col_h
            rect = Rectangle(
                width=width, height=h,
                fill_color=self.model.layer_colors[k], fill_opacity=0.95,
                stroke_color=GREY_B, stroke_width=1.0,
            ).move_to([x_center, ym, 0])
            layers.add(rect)
            if show_labels:
                lbl = self._fit_text(self.model.layer_names[k], 13, GREY_A, max_width=width - 0.25)
                lbl.move_to([x_center - width * 0.26, ym, 0])
                labels.add(lbl)
        outer = Rectangle(
            width=width, height=col_h,
            fill_opacity=0.0, stroke_color=GREY_B, stroke_width=1.6,
        ).move_to([x_center, 0.5 * (y_top + y_bot), 0])
        return VGroup(layers, labels, outer)

    def _gather_x_positions(self, x_center: float, width: float) -> tuple[np.ndarray, float]:
        xs = np.linspace(x_center - width * 0.43, x_center + width * 0.43, self.model.n_offsets)
        dx = float(xs[1] - xs[0])
        return xs, dx

    def _build_gather_curves(
        self,
        gather: np.ndarray,
        x_center: float,
        width: float,
        y_top: float,
        y_bot: float,
        max_amp: float,
        color=TEAL_A,
        stroke_width: float = 1.8,
        amp_scale: float = 0.68,
    ) -> VGroup:
        xs, dx = self._gather_x_positions(x_center, width)
        half_w = dx * amp_scale
        curves = VGroup()
        for j, x0 in enumerate(xs):
            pts = self._vertical_trace_points(x0, y_top, y_bot, half_w, gather[j], max_amp, frac=1.0)
            c = VMobject(stroke_color=color, stroke_width=stroke_width).set_points_as_corners(pts)
            curves.add(c)
        return curves

    # -------------------------------------------------------------------------
    # ACT 1: Multi-Angle CMP Illumination -> Why Flat Rock Looks Curved
    # -------------------------------------------------------------------------
    def act_1_why_flat_layers_look_curved(self):
        # =====================================================================
        # PART A: EVERY VERTICAL LINE (CMP) IS ILLUMINATED FROM MANY ANGLES
        # =====================================================================
        bp_title = self._fit_text(
            "1. How Seismic Surveys Work: Multi-Angle 'Photos' of Every Line", 27, BLUE_B
        ).to_edge(UP, buff=0.18)
        bp_sub = self._fit_text(
            "Every vertical underground line (CMP) is illuminated several times — like taking photos from different angles!",
            16, GREY_B, max_width=12.6,
        ).next_to(bp_title, DOWN, buff=0.08)

        sec_left, sec_right = -5.65, 5.65
        sec_top, sec_bot = 0.62, -2.25
        sec_w = sec_right - sec_left
        sec_h = sec_top - sec_bot
        inner_top, inner_bot = sec_top - 0.05, sec_bot + 0.05
        inner_h = inner_top - inner_bot

        sec_box = Rectangle(
            width=sec_w, height=sec_h,
            fill_color="#0c121d", fill_opacity=0.95,
            stroke_color=GREY_B, stroke_width=1.6,
        ).move_to([0.0, 0.5 * (sec_top + sec_bot), 0])

        n_survey = 26
        focus_cmp = 12
        xs_tr = np.linspace(sec_left + 0.32, sec_right - 0.32, n_survey)

        # 4-layer dipping geology bands across the 2D survey cross-section
        x_dense = np.linspace(sec_left, sec_right, 120)
        u_dense = (x_dense - xs_tr[0]) / (xs_tr[-1] - xs_tr[0])
        dip_dense = 0.045 * np.sin(2.0 * np.pi * np.clip(u_dense, 0.0, 1.0)) + 0.03 * np.clip(u_dense, 0.0, 1.0)

        horizon_ys = [np.full_like(x_dense, sec_top)]
        for pos in self.model.interfaces:
            hy = inner_top - np.clip(pos + dip_dense, 0.02, 0.98) * inner_h
            horizon_ys.append(hy)
        horizon_ys.append(np.full_like(x_dense, sec_bot))

        geology_bands = VGroup()
        layer_edge_lbls = VGroup()
        for k in range(4):
            top_pts = np.column_stack([x_dense, horizon_ys[k], np.zeros_like(x_dense)])
            bot_pts = np.column_stack([x_dense[::-1], horizon_ys[k + 1][::-1], np.zeros_like(x_dense)])
            poly = Polygon(
                *np.vstack([top_pts, bot_pts]),
                fill_color=self.model.layer_colors[k],
                fill_opacity=0.52,
                stroke_color=GREY_C,
                stroke_width=0.6,
                stroke_opacity=0.35,
            )
            geology_bands.add(poly)
            ym_left = 0.5 * (float(horizon_ys[k][6]) + float(horizon_ys[k + 1][6]))
            layer_edge_lbls.add(
                self._fit_text(self.model.layer_names[k], 12, GREY_A, max_width=1.45).move_to([sec_left + 0.82, ym_left, 0])
            )

        # Vertical CMP grid lines across the entire underground section
        cmp_lines = VGroup()
        cmp_top_ticks = VGroup()
        for j, x0 in enumerate(xs_tr):
            is_focus = (j == focus_cmp)
            c_line = DashedLine(
                [x0, sec_top, 0], [x0, sec_bot, 0],
                color=YELLOW_C if is_focus else GREY_B,
                stroke_width=2.6 if is_focus else 0.95,
                stroke_opacity=1.0 if is_focus else 0.30,
                dash_length=0.07,
            )
            cmp_lines.add(c_line)
            cmp_top_ticks.add(
                Dot([x0, sec_top, 0], radius=0.048 if is_focus else 0.026, color=YELLOW_C if is_focus else GREY_B)
            )

        # Helper to compute exact reflector y at any CMP index j
        def reflector_y_at(cmp_idx: int, layer_idx: int = 1) -> float:
            u_val = cmp_idx / (n_survey - 1)
            dip_val = 0.045 * np.sin(2.0 * np.pi * u_val) + 0.03 * u_val
            p_val = float(np.clip(self.model.interfaces[layer_idx] + dip_val, 0.04, 0.94))
            return inner_top - p_val * inner_h

        # Target CMP line (CMP 13) + reflection bounce points on all 3 boundaries
        fx = float(xs_tr[focus_cmp])
        focus_tag = self._fit_text("Target Line (CMP 13)", 14, YELLOW_C).move_to([fx, sec_bot - 0.24, 0])
        focus_bounce_dots = VGroup(*[
            Dot([fx, reflector_y_at(focus_cmp, k), 0], radius=0.062, color=YELLOW_C)
            for k in range(3)
        ])

        # Build 4 Multi-Angle "Photograph" V-Rays converging on the SAME vertical line (CMP 13)!
        angle_specs = [
            (0.45, BLUE_B, "Photo 1: Narrow Angle (Nearly Straight Down)"),
            (1.25, TEAL_A, "Photo 2: Medium Angle (Wider View of Same Line)"),
            (2.15, GREEN_B, "Photo 3: Wide Angle (Same Underground Line!)"),
            (3.15, ORANGE, "Photo 4: Far Angle (4th View of the Exact Same Line!)"),
        ]
        target_by = reflector_y_at(focus_cmp, 1)  # Strong middle Limestone boundary
        angle_ray_groups = []
        angle_badges = []

        # Status / Photo Counter Pill above the cross-section
        pill_center = [0.0, 1.52, 0.0]
        pill_bg = RoundedRectangle(
            width=8.6, height=0.52, corner_radius=0.10,
            fill_color="#131c2e", fill_opacity=0.96,
            stroke_color=TEAL_A, stroke_width=1.5,
        ).move_to(pill_center)
        init_pill_txt = self._fit_text(
            "Step 1: Divide the underground into vertical lines (Common Midpoints / CMPs)",
            15, TEAL_A, max_width=8.2,
        ).move_to(pill_center)

        for half_span, col, desc in angle_specs:
            sx, rx = fx - half_span, fx + half_span
            s_marker = VGroup(
                Circle(radius=0.10, stroke_color=col, stroke_width=1.8, fill_color=col, fill_opacity=0.28).move_to([sx, sec_top + 0.12, 0]),
                Dot([sx, sec_top + 0.12, 0], radius=0.052, color=col),
            )
            r_marker = RegularPolygon(n=3, fill_color=col, fill_opacity=1.0, stroke_color=WHITE, stroke_width=1.1).scale(0.09).rotate(PI).move_to(
                [rx, sec_top + 0.12, 0]
            )
            # Primary V-ray to middle boundary + subtle V-ray to shallow boundary on the SAME CMP line!
            ray_main = VGroup(
                Arrow([sx, sec_top + 0.04, 0], [fx, target_by, 0], buff=0.03, color=col, stroke_width=2.8, max_tip_length_to_length_ratio=0.10),
                Arrow([fx, target_by, 0], [rx, sec_top + 0.04, 0], buff=0.03, color=col, stroke_width=2.8, max_tip_length_to_length_ratio=0.10),
            )
            shallow_by = reflector_y_at(focus_cmp, 0)
            ray_shallow = VGroup(
                DashedLine([sx, sec_top + 0.04, 0], [fx, shallow_by, 0], color=col, stroke_width=1.3, stroke_opacity=0.45, dash_length=0.06),
                DashedLine([fx, shallow_by, 0], [rx, sec_top + 0.04, 0], color=col, stroke_width=1.3, stroke_opacity=0.45, dash_length=0.06),
            )
            angle_ray_groups.append(VGroup(ray_shallow, ray_main, s_marker, r_marker))
            angle_badges.append(self._fit_text(desc, 15, col, max_width=8.2).move_to(pill_center))

        # Mini multi-angle ray fans at neighboring CMP lines (showing EVERY line gets multi-angle photos!)
        neighbor_fans = VGroup()
        neighbor_tags = VGroup()
        for n_idx, lbl_name in [(5, "CMP 6"), (19, "CMP 20")]:
            nx = float(xs_tr[n_idx])
            n_by = reflector_y_at(n_idx, 1)
            c_hi = DashedLine([nx, sec_top, 0], [nx, sec_bot, 0], color=TEAL_A, stroke_width=2.0, dash_length=0.07)
            b_dot = Dot([nx, n_by, 0], radius=0.052, color=TEAL_A)
            fan = VGroup(c_hi, b_dot)
            for h_sp, f_col in [(0.35, BLUE_B), (0.95, TEAL_A), (1.55, GREEN_B)]:
                fan.add(
                    Line([nx - h_sp, sec_top + 0.04, 0], [nx, n_by, 0], color=f_col, stroke_width=1.7, stroke_opacity=0.75),
                    Line([nx, n_by, 0], [nx + h_sp, sec_top + 0.04, 0], color=f_col, stroke_width=1.7, stroke_opacity=0.75),
                )
            neighbor_fans.add(fan)
            neighbor_tags.add(self._fit_text(f"{lbl_name} (Multi-Angle!)", 12, TEAL_A).move_to([nx, sec_bot - 0.24, 0]))

        every_line_txt = self._fit_text(
            "Every vertical line (CMP) across the survey gets photographed from many angles!",
            15, GREEN_B, max_width=8.2,
        ).move_to(pill_center)

        src_legend = VGroup(
            Dot(ORIGIN, radius=0.05, color=ORANGE),
            self._fit_text("Sound Source", 12, GREY_A),
            RegularPolygon(n=3, fill_color=TEAL_A, fill_opacity=1.0, stroke_width=0).scale(0.08).rotate(PI),
            self._fit_text("Receiver", 12, GREY_A),
        ).arrange(RIGHT, buff=0.10).move_to([4.25, sec_top + 0.42, 0])

        bp_banner = self._fit_text(
            "Each angle gives 1 trace — let's open ONE CMP line to see all its multi-angle 'photos' side by side!",
            17, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.08, 0])
        bp_banner_box = SurroundingRectangle(bp_banner, color=YELLOW_C, buff=0.13, corner_radius=0.08, stroke_width=1.5)

        # Animate Part A step-by-step so the concept is crystal clear!
        self.play(Write(bp_title), FadeIn(bp_sub), run_time=0.9)
        self.play(
            FadeIn(sec_box), FadeIn(geology_bands), FadeIn(layer_edge_lbls),
            FadeIn(pill_bg), FadeIn(init_pill_txt),
            LaggedStart(*(Create(cl) for cl in cmp_lines), lag_ratio=0.02),
            FadeIn(cmp_top_ticks),
            FadeIn(focus_tag), FadeIn(focus_bounce_dots),
            run_time=1.4,
        )
        self.play(FadeIn(src_legend), run_time=0.4)

        # Fire 4 expanding angles onto the EXACT SAME vertical CMP line!
        cur_pill_txt = init_pill_txt
        for m, (ray_grp, badge_txt) in enumerate(zip(angle_ray_groups, angle_badges)):
            _, col, _ = angle_specs[m]
            self.play(
                ReplacementTransform(cur_pill_txt, badge_txt),
                 pill_bg.animate.set_stroke(color=col),
                FadeIn(ray_grp[2]), FadeIn(ray_grp[3]),
                Create(ray_grp[0]),
                GrowArrow(ray_grp[1][0]),
                GrowArrow(ray_grp[1][1]),
                Flash(focus_bounce_dots[1], color=col, flash_radius=0.22),
                run_time=0.85,
            )
            cur_pill_txt = badge_txt
            # Keep previous angle rays visible (slightly softened) so the multi-angle fan builds up!
            if m < len(angle_ray_groups) - 1:
                ray_grp[0].set_stroke(opacity=0.22)
                ray_grp[1].set_stroke(opacity=0.52)

        # Show neighboring CMP lines also getting their own multi-angle fans!
        self.play(
            ReplacementTransform(cur_pill_txt, every_line_txt),
            pill_bg.animate.set_stroke(color=GREEN_B),
            FadeIn(neighbor_fans),
            FadeIn(neighbor_tags),
            FadeIn(bp_banner),
            Create(bp_banner_box),
            run_time=1.2,
        )
        self.wait(2.6)

        # Transition cleanly into Part B (Opening that single CMP line's multi-angle gather!)
        part_a_bp_mobs = [
            bp_sub, sec_box, geology_bands, layer_edge_lbls,
            cmp_lines, cmp_top_ticks, focus_tag, focus_bounce_dots,
            pill_bg, every_line_txt, src_legend,
            *angle_ray_groups, neighbor_fans, neighbor_tags,
            bp_banner, bp_banner_box,
        ]
        title = self._fit_text(
            "1. Inside One CMP Line: Why Wider-Angle 'Photos' Curve", 28, BLUE_B
        ).to_edge(UP, buff=0.22)
        subtitle = self._fit_text(
            "Line up all 13 angle 'photos' of that single CMP line: wider angles travel farther, arriving later!",
            17, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.10)

        self.play(
            ReplacementTransform(bp_title, title),
            *[FadeOut(m) for m in part_a_bp_mobs],
            FadeIn(subtitle),
            run_time=0.85,
        )

        # =====================================================================
        # PART B: INSIDE ONE CMP LINE — OFFSET & MOVEOUT HYPERBOLAS
        # =====================================================================
        y_top, y_bot = 1.25, -2.50
        col_h = y_top - y_bot

        # Left Panel: 2D Flat Earth + Moving Symmetric Source & Receiver
        earth_x, earth_w = -3.55, 5.15
        earth_block = self._build_flat_earth_block(earth_x, earth_w, y_top, y_bot, show_labels=True)
        earth_hdr = self._fit_text("FLAT UNDERGROUND (Same 4 Layers)", 16, TEAL_A, max_width=5.2).move_to(
            [earth_x, y_top + 0.88, 0]
        )

        # Vertical Common Midpoint (CMP) reference line
        cmp_line = DashedLine(
            [earth_x, y_top + 0.08, 0], [earth_x, y_bot, 0],
            color=YELLOW_C, stroke_width=1.6, dash_length=0.08,
        )
        cmp_tag = self._fit_text("Midpoint (CMP)", 13, YELLOW_C).move_to([earth_x, y_bot - 0.24, 0])

        # Moving Source (left of CMP) and Receiver (right of CMP) + 3 V-shaped raypaths
        src_dot = Dot([earth_x, y_top + 0.14, 0], radius=0.09, color=ORANGE)
        rcv_dot = Dot([earth_x, y_top + 0.14, 0], radius=0.09, color=TEAL_A)
        src_lbl = self._fit_text("Source", 13, ORANGE).next_to(src_dot, UP, buff=0.06)
        rcv_lbl = self._fit_text("Receiver", 13, TEAL_A).next_to(rcv_dot, UP, buff=0.06)
        offset_bar = Line([earth_x, y_top + 0.14, 0], [earth_x, y_top + 0.14, 0], color=YELLOW_C, stroke_width=2.0)

        ray_colors = [YELLOW_C, TEAL_A, BLUE_B]
        down_rays = VGroup()
        up_rays = VGroup()
        bounce_dots = VGroup()
        for k, pos in enumerate(self.model.interfaces):
            by = y_top - pos * col_h
            down_rays.add(Line([earth_x, y_top, 0], [earth_x, by, 0], color=ray_colors[k], stroke_width=2.2))
            up_rays.add(Line([earth_x, by, 0], [earth_x, y_top, 0], color=ray_colors[k], stroke_width=2.2))
            bounce_dots.add(Dot([earth_x, by, 0], radius=0.055, color=ray_colors[k]))

        # Live Offset Readout above the Earth block
        offset_readout = self._fit_text("Offset x = 0 m  (Straight Down)", 15, YELLOW_C, max_width=5.1).move_to(
            [earth_x, y_top + 0.54, 0]
        )

        # Right Panel: CMP Gather (Offset horizontal vs. Time vertical)
        g_x, g_w = 2.85, 5.35
        g_box = Rectangle(
            width=g_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=GREY_B, stroke_width=1.6,
        ).move_to([g_x, 0.5 * (y_top + y_bot), 0])
        g_hdr = self._fit_text("RECORDED CMP GATHER (De-blurred Traces)", 16, YELLOW_C, max_width=5.4).move_to(
            [g_x, y_top + 0.88, 0]
        )
        g_sub = self._fit_text("Near (0 m)   --->   Offset Distance (x)   --->   Far (800 m)", 13, GREY_B, max_width=5.4).move_to(
            [g_x, y_top + 0.22, 0]
        )

        # Time axis arrow on the left of the gather
        t_arrow = Arrow([g_x - g_w / 2 - 0.28, y_top - 0.06, 0], [g_x - g_w / 2 - 0.28, y_top - 0.92, 0],
                        buff=0, color=GREY_B, stroke_width=2.0, max_tip_length_to_length_ratio=0.22)
        t_lbl = self._fit_text("Time", 13, GREY_B).rotate(PI / 2).next_to(t_arrow, LEFT, buff=0.05)

        # Horizontal flat t0 reference guides in the gather
        t0_guides = VGroup(*[
            DashedLine(
                [g_x - g_w / 2 + 0.06, y_top - pos * col_h, 0],
                [g_x + g_w / 2 - 0.06, y_top - pos * col_h, 0],
                color=GREY_C, stroke_width=1.0, stroke_opacity=0.35, dash_length=0.08,
            )
            for pos in self.model.interfaces
        ])

        # Build the 13 CMP traces (initially invisible; revealed as offset sweeps outward)
        xs_g, dx_g = self._gather_x_positions(g_x, g_w)
        gather_curves = self._build_gather_curves(
            self.model.cmp_clean, g_x, g_w, y_top, y_bot, self.model.cmp_max,
            color=TEAL_A, stroke_width=2.0, amp_scale=0.66,
        )
        for c in gather_curves:
            c.set_opacity(0.0)

        # Highlight vertical bar marking the currently firing trace in the gather
        active_col_bar = Line([xs_g[0], y_top, 0], [xs_g[0], y_bot, 0], color=YELLOW_C, stroke_width=1.8, stroke_opacity=0.65)

        # Smooth hyperbolic curves connecting the 3 reflection arrivals across offsets
        hyp_curves = VGroup()
        x_dense = np.linspace(0.0, self.model.max_offset, 80)
        x_screen_dense = np.linspace(xs_g[0], xs_g[-1], 80)
        for k, (t0, vr) in enumerate(zip(self.model.interfaces, self.model.v_rms_interfaces)):
            t_dense = self.model.hyperbola_time(t0, x_dense, vr)
            y_dense = y_top - t_dense * col_h
            pts = np.column_stack([x_screen_dense, y_dense, np.zeros_like(x_dense)])
            hyp = DashedVMobject(
                VMobject(stroke_color=ray_colors[k], stroke_width=2.2).set_points_as_corners(pts),
                num_dashes=26,
            )
            hyp_curves.add(hyp)

        # Dynamic offset sweep controller
        idx_tracker = ValueTracker(0.0)
        driver = VectorizedPoint()
        self.add(driver)

        max_half_span = earth_w * 0.44
        last_shown = [-1]

        def update_act1(_mob):
            val = idx_tracker.get_value()
            frac_x = val / (self.model.n_offsets - 1)
            half_span = frac_x * max_half_span
            sx = earth_x - half_span
            rx = earth_x + half_span

            src_dot.move_to([sx, y_top + 0.14, 0])
            rcv_dot.move_to([rx, y_top + 0.14, 0])
            src_lbl.next_to(src_dot, UP, buff=0.05)
            rcv_lbl.next_to(rcv_dot, UP, buff=0.05)
            if half_span > 0.04:
                offset_bar.put_start_and_end_on([sx, y_top + 0.14, 0], [rx, y_top + 0.14, 0])
                offset_bar.set_opacity(0.75)
            else:
                offset_bar.set_opacity(0.0)

            for k, pos in enumerate(self.model.interfaces):
                by = y_top - pos * col_h
                down_rays[k].put_start_and_end_on([sx, y_top, 0], [earth_x, by, 0])
                up_rays[k].put_start_and_end_on([earth_x, by, 0], [rx, y_top, 0])

            cur_j = int(np.clip(round(val), 0, self.model.n_offsets - 1))
            active_col_bar.put_start_and_end_on([xs_g[cur_j], y_top, 0], [xs_g[cur_j], y_bot, 0])
            for j in range(self.model.n_offsets):
                if j <= cur_j:
                    gather_curves[j].set_opacity(1.0)
                    gather_curves[j].set_stroke(color=YELLOW_C if j == cur_j else TEAL_A)
                else:
                    gather_curves[j].set_opacity(0.0)

            if cur_j != last_shown[0]:
                last_shown[0] = cur_j
                x_m = self.model.offsets[cur_j]
                tag = "(Straight Down)" if cur_j == 0 else "(Longer Angled Path!)"
                new_txt = self._fit_text(f"Offset x = {x_m:.0f} m  {tag}", 15, YELLOW_C, max_width=5.1).move_to(
                    [earth_x, y_top + 0.54, 0]
                )
                offset_readout.become(new_txt)

        update_act1(driver)

        self.play(
            FadeIn(earth_block), FadeIn(earth_hdr), Create(cmp_line), FadeIn(cmp_tag),
            FadeIn(g_box), FadeIn(g_hdr), FadeIn(g_sub), FadeIn(t_arrow), FadeIn(t_lbl),
            Create(t0_guides),
            run_time=1.1,
        )
        self.add(
            offset_bar, down_rays, up_rays, bounce_dots,
            src_dot, rcv_dot, src_lbl, rcv_lbl, offset_readout,
            active_col_bar, gather_curves,
        )

        # Sweep from offset 0 m out to 800 m
        driver.add_updater(update_act1)
        self.play(idx_tracker.animate.set_value(self.model.n_offsets - 1), run_time=5.0, rate_func=linear)
        driver.remove_updater(update_act1)
        update_act1(driver)

        # Highlight the NMO Hyperbolas & delta_t_NMO delay bracket on the shallowest layer
        t0_1 = self.model.interfaces[0]
        t_far_1 = float(self.model.hyperbola_time(t0_1, self.model.max_offset, self.model.v_rms_interfaces[0]))
        y_t0_1 = y_top - t0_1 * col_h
        y_tfar_1 = y_top - t_far_1 * col_h
        nmo_arrow = DoubleArrow(
            [xs_g[-1] + 0.28, y_t0_1, 0], [xs_g[-1] + 0.28, y_tfar_1, 0],
            buff=0.02, color=ORANGE, stroke_width=2.4, tip_length=0.14,
        )
        nmo_lbl = self._fit_text("Delay increases with offset", 13, ORANGE, max_width=1.2).next_to(nmo_arrow, RIGHT, buff=0.06)

        for c in gather_curves:
            c.set_stroke(color=TEAL_A)

        takeaway = self._fit_text(
            "Key Insight: Even perfectly flat rock layers curve into hyperbolas because angled rays travel farther!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0, -3.38, 0])

        self.play(
            FadeOut(active_col_bar),
            LaggedStart(*(Create(h) for h in hyp_curves), lag_ratio=0.22),
            GrowArrow(nmo_arrow), FadeIn(nmo_lbl),
            FadeIn(takeaway),
            run_time=1.5,
        )
        self.wait(2.8)

    # -------------------------------------------------------------------------
    # ACT 2: Finding the Right Speed (Velocity Analysis)
    # -------------------------------------------------------------------------
    def act_2_velocity_analysis(self):
        title = self._fit_text(
            "2. Finding the Right Speed: Velocity Analysis", 28, BLUE_B
        ).to_edge(UP, buff=0.22)
        formula = MathTex(
            r"t(x) = \sqrt{t_0^2 + \frac{x^2}{v^2}}"
            r"\;\;\longrightarrow\;\;"
            r"\text{Test speeds } v \text{ until each curve snaps flat!}",
            font_size=26, color=GREY_A,
        ).next_to(title, DOWN, buff=0.10)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)

        y_top, y_bot = 1.25, -2.50
        col_h = y_top - y_bot

        # Left Panel: Trial NMO-Corrected Gather
        g_x, g_w = -2.95, 5.45
        g_box = Rectangle(
            width=g_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=GREY_B, stroke_width=1.6,
        ).move_to([g_x, 0.5 * (y_top + y_bot), 0])
        g_hdr = self._fit_text("photos of a line!", 16, TEAL_A, max_width=5.4).move_to(
            [g_x, y_top + 0.54, 0]
        )
        status_badge = self._fit_text("let's find the speed in each layer!", 15, ORANGE, max_width=5.4).move_to(
            [g_x, y_top + 0.22, 0]
        )

        # Flat horizontal target guides at the 3 true zero-offset times
        target_guides = VGroup(*[
            DashedLine(
                [g_x - g_w / 2 + 0.06, y_top - pos * col_h, 0],
                [g_x + g_w / 2 - 0.06, y_top - pos * col_h, 0],
                color=YELLOW_C, stroke_width=1.3, stroke_opacity=0.45, dash_length=0.08,
            )
            for pos in self.model.interfaces
        ])

        xs_g, dx_g = self._gather_x_positions(g_x, g_w)
        trial_curves = self._build_gather_curves(
            self.model.cmp_clean, g_x, g_w, y_top, y_bot, self.model.cmp_max,
            color=TEAL_A, stroke_width=2.0, amp_scale=0.66,
        )

        # Right Panel: Alignment Score (Semblance) vs. Speed Chart
        s_x, s_w = 3.15, 5.15
        s_left, s_right = s_x - s_w / 2, s_x + s_w / 2
        s_box = Rectangle(
            width=s_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=GREY_B, stroke_width=1.6,
        ).move_to([s_x, 0.5 * (y_top + y_bot), 0])
        s_hdr = self._fit_text("2. Alignment Score (Velocity Spectrum)", 16, YELLOW_C, max_width=5.1).move_to(
            [s_x, y_top + 0.54, 0]
        )
        s_sub = self._fit_text("Peaks show the exact speed that flattens each layer", 13, GREY_B, max_width=5.1).move_to(
            [s_x, y_top + 0.22, 0]
        )

        v_min, v_max = float(self.model.v_grid[0]), float(self.model.v_grid[-1])

        def v_to_x(v_val: float) -> float:
            frac = (v_val - v_min) / (v_max - v_min)
            return s_left + 0.35 + frac * (s_w - 0.70)

        # Speed axis tick labels along the bottom of the semblance panel
        v_ticks = VGroup()
        for vt in [1500, 2000, 2500, 3000]:
            tx = v_to_x(vt)
            v_ticks.add(
                Line([tx, y_bot, 0], [tx, y_bot + 0.10, 0], color=GREY_B, stroke_width=1.4),
                self._fit_text(f"{vt}", 12, GREY_B).move_to([tx, y_bot - 0.20, 0]),
            )
        v_axis_lbl = self._fit_text("Trial Rock Speed (m/s)", 13, GREY_A).move_to([s_x, y_bot - 0.45, 0])

        # Draw the 3 real Semblance curves horizontally at each reflector depth
        semb_colors = [YELLOW_C, TEAL_A, BLUE_B]
        semb_mobs = VGroup()
        pick_dots = VGroup()
        pick_labels = VGroup()
        pick_pts = []

        for k, (t0, vr) in enumerate(zip(self.model.interfaces, self.model.v_rms_interfaces)):
            base_y = y_top - t0 * col_h
            base_line = Line([s_left + 0.25, base_y, 0], [s_right - 0.25, base_y, 0], color=GREY_D, stroke_width=1.0)
            xs_v = np.array([v_to_x(v) for v in self.model.v_grid])
            ys_s = base_y + self.model.semblance_curves[k] * 0.56
            curve = VMobject(stroke_color=semb_colors[k], stroke_width=2.6).set_points_as_corners(
                np.column_stack([xs_v, ys_s, np.zeros_like(xs_v)])
            )
            layer_tag = self._fit_text(f"Echo {k + 1}", 12, semb_colors[k]).move_to([s_left + 0.46, base_y - 0.16, 0])
            semb_mobs.add(base_line, curve, layer_tag)

            px = v_to_x(vr)
            py = base_y
            pick_pts.append([px, py, 0])
            dot = Dot([px, py, 0], radius=0.085, color=GREEN_B)
            lbl = self._fit_text(f"{vr:.0f} m/s", 13, GREEN_B).move_to([px + 0.58, py - 0.18, 0])
            pick_dots.add(dot)
            pick_labels.add(lbl)

        # Smooth green v_RMS(t0) profile connecting the 3 picked velocities
        v_prof_xs = np.array([v_to_x(v) for v in self.model.v_rms_profile])
        v_prof_ys = y_top - self.model.t * col_h
        v_profile_line = VMobject(stroke_color=GREEN_B, stroke_width=3.2).set_points_as_corners(
            np.column_stack([v_prof_xs, v_prof_ys, np.zeros_like(v_prof_xs)])
        )
        v_prof_tag = self._fit_text("Picked Speed Profile v(t0)", 14, GREEN_B, max_width=2.8).move_to(
            [s_right - 1.50, y_top - 0.28, 0]
        )

        # Vertical scan bar moving with v_trial
        scan_bar = Line([v_to_x(1350.0), y_top, 0], [v_to_x(1350.0), y_bot, 0], color=WHITE, stroke_width=2.0, stroke_opacity=0.8)

        v_tracker = ValueTracker(1350.0)
        driver = VectorizedPoint()
        self.add(driver)

        last_v_int = [-1]

        def update_vel(_mob):
            v_cur = v_tracker.get_value()
            sx = v_to_x(v_cur)
            scan_bar.put_start_and_end_on([sx, y_top, 0], [sx, y_bot, 0])

            # Compute live trial NMO gather at v_cur
            nmo_try = self.model.apply_nmo(self.model.cmp_clean, v_cur, stretch_mute=None)
            half_w = dx_g * 0.66
            for j, x0 in enumerate(xs_g):
                pts = self._vertical_trace_points(x0, y_top, y_bot, half_w, nmo_try[j], self.model.cmp_max, frac=1.0)
                trial_curves[j].set_points_as_corners(pts)

            v_int = int(round(v_cur / 10.0) * 10)
            if v_int != last_v_int[0]:
                last_v_int[0] = v_int
                if v_cur < 1650:
                    msg, col = f"Trial Speed: {v_cur:.0f} m/s  |  Too Slow (Bends Up!)", ORANGE
                elif abs(v_cur - self.model.v_rms_interfaces[0]) < 65:
                    msg, col = f"Trial Speed: {v_cur:.0f} m/s  |  Echo 1 Flat!", GREEN_B
                elif abs(v_cur - self.model.v_rms_interfaces[1]) < 65:
                    msg, col = f"Trial Speed: {v_cur:.0f} m/s  |  Echo 2 Flat!", GREEN_B
                elif abs(v_cur - self.model.v_rms_interfaces[2]) < 65:
                    msg, col = f"Trial Speed: {v_cur:.0f} m/s  |  Echo 3 Flat!", GREEN_B
                elif v_cur > 2800:
                    msg, col = f"Trial Speed: {v_cur:.0f} m/s  |  Too Fast (Sags Down!)", RED_B
                else:
                    msg, col = f"Trial Speed: {v_cur:.0f} m/s  |  Scanning...", YELLOW_C
                new_badge = self._fit_text(msg, 15, col, max_width=5.4).move_to([g_x, y_top + 0.22, 0])
                status_badge.become(new_badge)

        update_vel(driver)

        self.play(Write(title), FadeIn(formula), run_time=0.9)
        self.play(
            FadeIn(g_box), FadeIn(g_hdr), FadeIn(status_badge), Create(target_guides), Create(trial_curves),
            FadeIn(s_box), FadeIn(s_hdr), FadeIn(s_sub), FadeIn(v_ticks), FadeIn(v_axis_lbl),
            FadeIn(semb_mobs), Create(scan_bar),
            run_time=1.3,
        )
        self.wait(1.0)

        # Sweep velocity: Too Slow -> Pick 1 -> Pick 2 -> Pick 3 -> Too Fast
        driver.add_updater(update_vel)

        for k, vr in enumerate(self.model.v_rms_interfaces):
            self.play(v_tracker.animate.set_value(vr), run_time=1.6, rate_func=smooth)
            self.play(FadeIn(pick_dots[k], scale=1.5), FadeIn(pick_labels[k]), run_time=0.45)
            self.wait(0.45)

        self.play(v_tracker.animate.set_value(3100.0), run_time=1.4, rate_func=smooth)
        self.wait(0.9)

        driver.remove_updater(update_vel)

        # Draw the combined depth-varying v_RMS(t0) speed profile
        takeaway = self._fit_text(
            "Takeaway: Deeper rocks are faster — picking all 3 peaks gives us the speed profile v(t0)!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0, -3.38, 0])

        self.play(
            FadeOut(scan_bar),
            Create(v_profile_line),
            FadeIn(v_prof_tag),
            FadeIn(takeaway),
            run_time=1.3,
        )
        self.wait(2.6)

    # -------------------------------------------------------------------------
    # ACT 3: Applying NMO Correction & The Stretch Mute
    # -------------------------------------------------------------------------
    def act_3_nmo_correction_and_stretch(self):
        title = self._fit_text(
            "3. Applying NMO Correction & The Stretch Mute", 28, BLUE_B
        ).to_edge(UP, buff=0.22)
        subtitle = self._fit_text(
            "Using our picked speed profile flattens every layer at once — but stretches shallow far-offset echoes!",
            17, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.10)

        y_top, y_bot = 1.25, -2.50
        col_h = y_top - y_bot

        # Left Panel: CMP Gather morphing from Raw Hyperbolas -> Flat NMO -> Muted NMO
        g_x, g_w = -3.30, 5.45
        g_box = Rectangle(
            width=g_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=GREY_B, stroke_width=1.6,
        ).move_to([g_x, 0.5 * (y_top + y_bot), 0])
        g_hdr = self._fit_text("CMP Gather: Before -> After NMO", 16, TEAL_A, max_width=5.4).move_to(
            [g_x, y_top + 0.54, 0]
        )
        g_sub_raw = self._fit_text("Before NMO: Curved hyperbolas", 14, YELLOW_C, max_width=5.4).move_to(
            [g_x, y_top + 0.22, 0]
        )
        g_sub_flat = self._fit_text("After NMO: All 3 layers flattened!", 14, GREEN_B, max_width=5.4).move_to(
            [g_x, y_top + 0.22, 0]
        )
        g_sub_muted = self._fit_text("After Stretch Mute: Distorted corner removed!", 14, TEAL_A, max_width=5.4).move_to(
            [g_x, y_top + 0.22, 0]
        )

        xs_g, dx_g = self._gather_x_positions(g_x, g_w)
        flat_guides = VGroup(*[
            DashedLine(
                [g_x - g_w / 2 + 0.06, y_top - pos * col_h, 0],
                [g_x + g_w / 2 - 0.06, y_top - pos * col_h, 0],
                color=GREY_C, stroke_width=1.1, stroke_opacity=0.35, dash_length=0.08,
            )
            for pos in self.model.interfaces
        ])

        morph_curves = self._build_gather_curves(
            self.model.cmp_clean, g_x, g_w, y_top, y_bot, self.model.cmp_max,
            color=YELLOW_C, stroke_width=2.0, amp_scale=0.66,
        )

        # Stretch Mute Zone polygon (shaded orange/red wedge in upper-right shallow far-offset corner)
        mute_poly_pts = [[xs_g[0], y_top, 0]]
        for j, x0 in enumerate(xs_g):
            ty = y_top - self.model.mute_boundary_t0[j] * col_h
            mute_poly_pts.append([x0, ty, 0])
        mute_poly_pts.append([g_x + g_w / 2, y_top - self.model.mute_boundary_t0[-1] * col_h, 0])
        mute_poly_pts.append([g_x + g_w / 2, y_top, 0])
        mute_zone = Polygon(
            *mute_poly_pts,
            fill_color=RED_B, fill_opacity=0.22,
            stroke_color=ORANGE, stroke_width=2.0,
        )
        mute_lbl = self._fit_text("Stretch Mute Zone (>35%)", 13, ORANGE, max_width=2.5).move_to(
            [g_x + g_w * 0.22, y_top - 0.42, 0]
        )

        # Highlight boxes around Echo 1 at Near Offset (x=0) vs Far Offset (x=800m)
        y_e1 = y_top - self.model.interfaces[0] * col_h
        near_box = RoundedRectangle(
            width=0.46, height=0.62, corner_radius=0.05,
            fill_color=TEAL_A, fill_opacity=0.14, stroke_color=TEAL_A, stroke_width=1.8,
        ).move_to([xs_g[0], y_e1, 0])
        far_box = RoundedRectangle(
            width=0.46, height=0.92, corner_radius=0.05,
            fill_color=ORANGE, fill_opacity=0.16, stroke_color=ORANGE, stroke_width=1.8,
        ).move_to([xs_g[-1], y_e1, 0])

        # Right Top Panel: Zoomed Wavelet Stretch Comparison (Real NMO Output!)
        z_x, z_w, z_h, z_y = 3.15, 5.45, 1.98, 0.44
        z_box = RoundedRectangle(
            width=z_w, height=z_h, corner_radius=0.10,
            fill_color="#121926", fill_opacity=0.95,
            stroke_color=ORANGE, stroke_width=1.5,
        ).move_to([z_x, z_y, 0])
        z_hdr = self._fit_text("Zoom: Echo 1 Pulse (Near vs. Far After NMO)", 15, ORANGE, max_width=5.3).move_to(
            [z_x, z_y + z_h / 2 + 0.22, 0]
        )

        # Extract real windowed echo around t0 = 0.26 s (+/- 0.09 s) from Near (j=0) and Far (j=-1)
        t_win_lo, t_win_hi = 0.16, 0.36
        i_lo = int(round(t_win_lo / self.model.dt))
        i_hi = int(round(t_win_hi / self.model.dt))
        w_near = self.model.cmp_nmo_unmuted[0, i_lo:i_hi]
        w_far = self.model.cmp_nmo_unmuted[-1, i_lo:i_hi]
        w_max = max(float(np.max(np.abs(w_near))), float(np.max(np.abs(w_far)))) + 1e-12

        zx_pts = np.linspace(z_x - z_w * 0.43, z_x + z_w * 0.43, len(w_near))
        z_base_top = z_y + 0.42
        z_base_bot = z_y - 0.44
        near_zoom_curve = VMobject(stroke_color=TEAL_A, stroke_width=2.8).set_points_as_corners(
            np.column_stack([zx_pts, z_base_top + (w_near / w_max) * 0.34, np.zeros_like(zx_pts)])
        )
        far_zoom_curve = VMobject(stroke_color=ORANGE, stroke_width=2.8).set_points_as_corners(
            np.column_stack([zx_pts, z_base_bot + (w_far / w_max) * 0.34, np.zeros_like(zx_pts)])
        )
        near_zoom_lbl = self._fit_text("Near (0 m): Crisp & Narrow", 13, TEAL_A, max_width=2.6).move_to(
            [z_x - z_w * 0.22, z_base_top + 0.42, 0]
        )
        far_zoom_lbl = self._fit_text("Far (800 m): Stretched & Lower Freq!", 13, ORANGE, max_width=3.2).move_to(
            [z_x - z_w * 0.16, z_base_bot + 0.42, 0]
        )

        # Right Bottom Card: Why Stretch Matters (links directly back to De-blurring!)
        info_items = VGroup(
            self._fit_text("Why NMO Stretch Matters", 17, WHITE, max_width=5.1),
            MathTex(r"\frac{\Delta f}{f} \approx \frac{\Delta t_{\text{NMO}}}{t_0}", font_size=26, color=YELLOW_C),
            self._fit_text("1. Shallow far traces move up fast -> pulse stretches wider.", 14, GREY_A, max_width=5.1),
            self._fit_text("2. This is why we DE-BLUR BEFORE NMO (pulse still crisp!).", 14, TEAL_A, max_width=5.1),
            self._fit_text("3. We mute stretched (>35%) samples before stacking.", 14, ORANGE, max_width=5.1),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([z_x, -1.76, 0])
        info_box = RoundedRectangle(
            width=z_w, height=info_items.height + 0.34, corner_radius=0.10,
            fill_color="#121926", fill_opacity=0.95, stroke_color=GREY_B, stroke_width=1.4,
        ).move_to(info_items)

        # Smooth time-shift morph from raw (alpha=0) -> exact NMO-corrected (alpha=1)
        alpha = ValueTracker(0.0)
        driver = VectorizedPoint()
        self.add(driver)

        t_arr = self.model.t
        v_prof = self.model.v_rms_profile
        half_w = dx_g * 0.66

        def update_nmo_morph(_mob):
            a = alpha.get_value()
            col = interpolate_color(YELLOW_C, TEAL_A, a)
            for j, x in enumerate(self.model.offsets):
                t_raw_target = np.sqrt(t_arr ** 2 + (x / v_prof) ** 2)
                t_sample = (1.0 - a) * t_arr + a * t_raw_target
                tr = np.interp(t_sample, t_arr, self.model.cmp_clean[j], left=0.0, right=0.0)
                pts = self._vertical_trace_points(xs_g[j], y_top, y_bot, half_w, tr, self.model.cmp_max, frac=1.0)
                morph_curves[j].set_points_as_corners(pts)
                morph_curves[j].set_color(col)

        update_nmo_morph(driver)

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(g_box), FadeIn(g_hdr), FadeIn(g_sub_raw), Create(flat_guides), Create(morph_curves),
            run_time=1.2,
        )
        self.wait(0.8)

        # Step 1: Animate NMO flattening!
        driver.add_updater(update_nmo_morph)
        self.play(
            alpha.animate.set_value(1.0),
            ReplacementTransform(g_sub_raw, g_sub_flat),
            run_time=3.2,
            rate_func=smooth,
        )
        driver.remove_updater(update_nmo_morph)
        update_nmo_morph(driver)

        # Step 2: Reveal the NMO Stretch zoom comparison and explanation card
        self.play(
            FadeIn(near_box), FadeIn(far_box),
            FadeIn(z_box), FadeIn(z_hdr),
            Create(near_zoom_curve), FadeIn(near_zoom_lbl),
            Create(far_zoom_curve), FadeIn(far_zoom_lbl),
            run_time=1.3,
        )
        self.play(FadeIn(info_box), LaggedStart(*(FadeIn(it, shift=RIGHT * 0.08) for it in info_items), lag_ratio=0.18), run_time=1.3)
        self.wait(1.4)

        # Step 3: Apply the 35% Stretch Mute to the gather
        muted_targets = self._build_gather_curves(
            self.model.cmp_nmo_muted, g_x, g_w, y_top, y_bot, self.model.cmp_max,
            color=TEAL_A, stroke_width=2.0, amp_scale=0.66,
        )
        takeaway = self._fit_text(
            "Ready to Stack: All 3 rock echoes are aligned flat and distorted shallow stretch is muted out!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0, -3.38, 0])

        self.play(
            FadeOut(near_box), FadeOut(far_box),
            FadeIn(mute_zone), FadeIn(mute_lbl),
            Transform(morph_curves, muted_targets),
            ReplacementTransform(g_sub_flat, g_sub_muted),
            FadeIn(takeaway),
            run_time=1.5,
        )
        self.wait(2.8)

    # -------------------------------------------------------------------------
    # ACT 4: The Payoff — Stacking Cancels Noise & Reveals the True Earth
    # -------------------------------------------------------------------------
    def act_4_stacking_payoff(self):
        nmo_gather = self.model.apply_nmo(
            self.model.cmp_noisy, self.model.v_rms_profile, stretch_mute=None,
        )
        stacked_trace = np.mean(nmo_gather, axis=0)
        clean_stack = np.mean(self.model.cmp_nmo_unmuted, axis=0)
        noise_reduction = np.std(self.model.cmp_noisy - self.model.cmp_clean) / max(
            float(np.std(stacked_trace - clean_stack)), 1e-12,
        )
        title = self._fit_text(
            "4. The Payoff: Stacking Cancels Noise & Reveals the Earth", 27, BLUE_B
        ).to_edge(UP, buff=0.22)
        subtitle = self._fit_text(
            "Field traces are buried in random noise. Averaging flat NMO traces cancels noise and boosts real echoes!",
            17, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.10)

        y_top, y_bot = 1.32, -2.42
        col_h = y_top - y_bot

        # Column 1: Noisy Raw CMP Gather
        c1_x, c1_w = -4.65, 3.25
        c1_box = Rectangle(
            width=c1_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=YELLOW_C, stroke_width=1.5,
        ).move_to([c1_x, 0.5 * (y_top + y_bot), 0])
        c1_hdr = self._fit_text("1. Noisy Field Gather", 15, YELLOW_C, max_width=3.2).move_to([c1_x, y_top + 0.44, 0])
        c1_sub = self._fit_text("(Curved echoes hidden in noise)", 12, GREY_B, max_width=3.2).move_to([c1_x, y_top + 0.18, 0])
        c1_curves = self._build_gather_curves(
            self.model.cmp_noisy, c1_x, c1_w, y_top, y_bot, self.model.noisy_max,
            color=YELLOW_C, stroke_width=1.4, amp_scale=0.62,
        )

        # Column 2: NMO-Corrected Noisy Gather
        c2_x, c2_w = -0.80, 3.25
        c2_box = Rectangle(
            width=c2_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=TEAL_B, stroke_width=1.5,
        ).move_to([c2_x, 0.5 * (y_top + y_bot), 0])
        c2_hdr = self._fit_text("2. NMO-Corrected Gather", 15, TEAL_A, max_width=3.2).move_to([c2_x, y_top + 0.44, 0])
        c2_sub = self._fit_text("(Real echoes now line up flat!)", 12, GREEN_B, max_width=3.2).move_to([c2_x, y_top + 0.18, 0])
        c2_curves = self._build_gather_curves(
            nmo_gather, c2_x, c2_w, y_top, y_bot, self.model.noisy_max,
            color=TEAL_B, stroke_width=1.4, amp_scale=0.62,
        )

        # Arrows between columns
        arr_12 = Arrow([c1_x + c1_w / 2 + 0.06, -0.55, 0], [c2_x - c2_w / 2 - 0.06, -0.55, 0],
                       buff=0.04, color=TEAL_A, stroke_width=2.6)
        arr_23 = Arrow([c2_x + c2_w / 2 + 0.06, -0.55, 0], [1.46, -0.55, 0],
                       buff=0.04, color=GREEN_B, stroke_width=2.6)
        arr_23_lbl = self._fit_text("Avg", 13, GREEN_B).next_to(arr_23, UP, buff=0.06)

        # Column 3: Stacked Trace (First Bad Stack without NMO -> Then Clean NMO Stack!)
        c3_x, c3_w = 2.52, 1.98
        c3_box = Rectangle(
            width=c3_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=GREEN_B, stroke_width=1.5,
        ).move_to([c3_x, 0.5 * (y_top + y_bot), 0])
        c3_zero = Line([c3_x, y_top, 0], [c3_x, y_bot, 0], stroke_color=GREY_D, stroke_width=1.0)
        c3_hdr = self._fit_text("3. Stacked Trace", 15, GREEN_B, max_width=2.1).move_to([c3_x, y_top + 0.44, 0])
        c3_sub_bad = self._fit_text("Without NMO: Smeared!", 12, ORANGE, max_width=2.1).move_to([c3_x, y_top + 0.18, 0])
        c3_sub_good = self._fit_text("With NMO: Crisp & Clean!", 12, GREEN_B, max_width=2.1).move_to([c3_x, y_top + 0.18, 0])

        stack_max = max(
            float(np.max(np.abs(stacked_trace))),
            float(np.max(np.abs(self.model.stack_raw_noisy))),
        )
        bad_stack_curve = VMobject(stroke_color=ORANGE, stroke_width=2.5).set_points_as_corners(
            self._vertical_trace_points(c3_x, y_top, y_bot, c3_w * 0.41, self.model.stack_raw_noisy, stack_max, frac=1.0)
        )
        good_stack_curve = VMobject(stroke_color=TEAL_A, stroke_width=2.8).set_points_as_corners(
            self._vertical_trace_points(c3_x, y_top, y_bot, c3_w * 0.41, stacked_trace, stack_max, frac=1.0)
        )

        # Column 4: Revealed 4-Layer Subsurface Earth Map (closes the loop with Part 1!)
        c4_x, c4_w = 5.10, 2.25
        revealed_earth = self._build_flat_earth_block(c4_x, c4_w, y_top, y_bot, show_labels=False)
        # Centered layer names inside the narrower Column 4
        edges = [0.0, *self.model.interfaces, 1.0]
        c4_labels = VGroup()
        for k in range(4):
            ym = y_top - 0.5 * (edges[k] + edges[k + 1]) * col_h
            lbl = self._fit_text(self.model.layer_names[k], 13, WHITE, max_width=c4_w - 0.18).move_to([c4_x, ym, 0])
            c4_labels.add(lbl)
        revealed_earth.add(c4_labels)

        mystery_cover = VGroup(
            Rectangle(
                width=c4_w, height=col_h,
                fill_color="#070a10", fill_opacity=0.97,
                stroke_color=GREY_B, stroke_width=1.5,
            ).move_to([c4_x, 0.5 * (y_top + y_bot), 0]),
            self._fit_text("?", 42, GREY_D).move_to([c4_x, 0.5 * (y_top + y_bot) + 0.20, 0]),
            self._fit_text("Hidden Layers", 14, GREY_B).move_to([c4_x, 0.5 * (y_top + y_bot) - 0.36, 0]),
        )
        c4_hdr = self._fit_text("4. Earth Image", 15, WHITE, max_width=2.3).move_to([c4_x, y_top + 0.44, 0])
        c4_sub = self._fit_text("(3 boundaries clear!)", 12, YELLOW_C, max_width=2.3).move_to([c4_x, y_top + 0.18, 0])

        tie_guides = VGroup(*[
            DashedLine(
                [c3_x + c3_w / 2, y_top - pos * col_h, 0],
                [c4_x - c4_w / 2, y_top - pos * col_h, 0],
                color=TEAL_A, stroke_width=1.4, dash_length=0.07,
            )
            for pos in self.model.interfaces
        ])

        # Vertical sweep bar across Column 2 showing the stacking average in action
        xs_c2, _ = self._gather_x_positions(c2_x, c2_w)
        sum_bar = Line([xs_c2[0], y_top, 0], [xs_c2[0], y_bot, 0], color=GREEN_B, stroke_width=2.4, stroke_opacity=0.85)

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(c1_box), FadeIn(c1_hdr), FadeIn(c1_sub), Create(c1_curves),
            FadeIn(c3_box), FadeIn(c3_zero), FadeIn(c3_hdr), FadeIn(c3_sub_bad),
            FadeIn(revealed_earth), FadeIn(mystery_cover), FadeIn(c4_hdr), FadeIn(c4_sub),
            run_time=1.2,
        )

        # Show what happens if you stack WITHOUT NMO first
        self.play(Create(bad_stack_curve), run_time=1.0)
        self.wait(1.2)

        # Now apply NMO in Column 2
        self.play(
            GrowArrow(arr_12),
            FadeIn(c2_box), FadeIn(c2_hdr), FadeIn(c2_sub), Create(c2_curves),
            GrowArrow(arr_23), FadeIn(arr_23_lbl),
            run_time=1.3,
        )

        # Sweep summing bar across the flat NMO gather while morphing Bad Stack -> Clean NMO Stack
        self.add(sum_bar)
        self.play(
            sum_bar.animate.put_start_and_end_on([xs_c2[-1], y_top, 0], [xs_c2[-1], y_bot, 0]),
            Transform(bad_stack_curve, good_stack_curve),
            ReplacementTransform(c3_sub_bad, c3_sub_good),
            run_time=2.4,
            rate_func=smooth,
        )
        self.play(FadeOut(sum_bar), run_time=0.35)

        # Uncover the 4-layer subsurface Earth image & show the full pipeline takeaway!
        snr_note = self._fit_text(f"Noise Drops ({noise_reduction:.1f}x Cleaner!)", 13, GREEN_B, max_width=2.4).move_to(
            [c3_x, y_bot - 0.26, 0]
        )
        closing = self._fit_text(
            "Full Pipeline: Well Tie & De-blur -> Velocity Analysis & NMO -> Stack = Clearer Echoes!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0, -3.38, 0])

        self.play(
            Create(tie_guides),
            FadeOut(mystery_cover, shift=RIGHT * 0.25),
            FadeIn(snr_note),
            FadeIn(closing),
            run_time=1.4,
        )
        self.wait(2.4)

    # -------------------------------------------------------------------------
    # ACT 5: Return to Full Survey Big Picture -> Crisp Stacked Seismic Section
    # -------------------------------------------------------------------------
    def act_5_full_survey_stacked_section(self):
        title = self._fit_text(
            "5. Back to the Full Survey: The Stacked Seismic Section", 28, BLUE_B
        ).to_edge(UP, buff=0.20)
        sub_before = self._fit_text(
            "Before NMO & Stacking: Single noisy traces across miles hide weak rock boundaries.",
            16, GREY_B, max_width=12.5,
        ).next_to(title, DOWN, buff=0.08)
        sub_after = self._fit_text(
            "After NMO + Mute + Stack at every midpoint: Noise vanishes and crisp Stacked Traces map the geology!",
            16, GREEN_B, max_width=12.5,
        ).next_to(title, DOWN, buff=0.08)

        # Exact same survey frame & geometry as well_tie_source_extraction_sim.py Act 2 / Act 5!
        sec_left, sec_right = -5.65, 5.65
        sec_top, sec_bot = 0.78, -2.22
        sec_w = sec_right - sec_left
        sec_h = sec_top - sec_bot
        inner_top, inner_bot = sec_top - 0.06, sec_bot + 0.06
        inner_h = inner_top - inner_bot

        sec_box = Rectangle(
            width=sec_w, height=sec_h,
            fill_color="#0c121d", fill_opacity=0.95,
            stroke_color=GREY_B, stroke_width=1.6,
        ).move_to([0.0, 0.5 * (sec_top + sec_bot), 0])

        hdr_before = self._fit_text(
            "Before: Noisy Unstacked Traces Across Miles (1 Trace per Midpoint)",
            14, YELLOW_C, max_width=8.6,
        ).move_to([1.35, sec_top + 0.58, 0])
        hdr_after = self._fit_text(
            "After: Clean 2D Stacked Seismic Section (13 Offsets NMO-Stacked per Midpoint!)",
            14, GREEN_B, max_width=8.8,
        ).move_to([1.35, sec_top + 0.58, 0])

        # Exact same 26 midpoints, well index, and gentle horizon dip as WellTieSourceExtraction
        n_survey = 26
        well_idx = 5
        xs_tr = np.linspace(sec_left + 0.32, sec_right - 0.32, n_survey)
        dx_tr = xs_tr[1] - xs_tr[0]

        x_dense = np.linspace(sec_left, sec_right, 120)
        u_dense = (x_dense - xs_tr[0]) / (xs_tr[-1] - xs_tr[0])
        dip_dense = 0.045 * np.sin(2.0 * np.pi * np.clip(u_dense, 0.0, 1.0)) + 0.03 * np.clip(u_dense, 0.0, 1.0)

        horizon_ys = [np.full_like(x_dense, sec_top)]
        for pos in self.model.interfaces:
            hy = inner_top - np.clip(pos + dip_dense, 0.02, 0.98) * inner_h
            horizon_ys.append(hy)
        horizon_ys.append(np.full_like(x_dense, sec_bot))

        geology_bands = VGroup()
        for k in range(4):
            top_pts = np.column_stack([x_dense, horizon_ys[k], np.zeros_like(x_dense)])
            bot_pts = np.column_stack([x_dense[::-1], horizon_ys[k + 1][::-1], np.zeros_like(x_dense)])
            poly = Polygon(
                *np.vstack([top_pts, bot_pts]),
                fill_color=self.model.layer_colors[k],
                fill_opacity=0.38,
                stroke_width=0.0,
            )
            geology_bands.add(poly)

        # Synthesize realistic noisy single-fold traces vs. NMO+Mute+Stacked traces at all 26 CMP midpoints!
        rng_sec = np.random.default_rng(108)
        kern = np.hanning(9)
        kern /= np.sum(kern)
        active_fold = np.maximum(np.sum(self.model.mute_mask, axis=0), 1.0)

        noisy_single_traces = VGroup()
        stacked_baselines = VGroup()
        stacked_traces = VGroup()

        for j, x0 in enumerate(xs_tr):
            u = j / (n_survey - 1)
            dip = 0.045 * np.sin(2.0 * np.pi * u) + 0.03 * u
            t0_shifted = [float(np.clip(pos + dip, 0.04, 0.94)) for pos in self.model.interfaces]

            # Build clean 13-offset CMP gather at midpoint j
            cmp_j = np.zeros((self.model.n_offsets, self.model.nt), dtype=np.float64)
            for ioff, x_off in enumerate(self.model.offsets):
                for t0_s, amp, vr in zip(t0_shifted, self.model.reflections, self.model.v_rms_interfaces):
                    t_arr = float(np.sqrt(t0_s ** 2 + (x_off / vr) ** 2))
                    cmp_j[ioff] += amp * self.model._ricker(self.model.t - t_arr, self.model.f0)

            # Add independent band-limited field noise to all 13 offsets at midpoint j
            raw_n = rng_sec.standard_normal((self.model.n_offsets, self.model.nt))
            bn = np.array([np.convolve(row, kern, mode="same") for row in raw_n])
            bn /= np.std(bn) + 1e-12
            cmp_j_noisy = cmp_j + self.model.noise_sigma * bn

            # Before: single unstacked mid-offset trace (curved + noisy)
            single_tr = cmp_j_noisy[self.model.n_offsets // 2]
            # After: NMO + Stretch Mute + 13-fold Stack at midpoint j!
            nmo_j, _ = self.model.apply_nmo(
                cmp_j_noisy, self.model.v_rms_profile, stretch_mute=self.model.stretch_mute_limit, return_mask=True
            )
            stack_tr = np.sum(nmo_j, axis=0) / active_fold

            is_well_tr = (j == well_idx)
            ref_max = max(float(np.max(np.abs(single_tr))), float(np.max(np.abs(stack_tr)))) + 1e-12

            pts_before = self._vertical_trace_points(
                x0, inner_top, inner_bot,
                dx_tr * (0.48 if is_well_tr else 0.42),
                single_tr, ref_max, frac=1.0,
            )
            c_before = VMobject(
                stroke_color=YELLOW_C if is_well_tr else ORANGE,
                stroke_width=2.4 if is_well_tr else 1.25,
                stroke_opacity=0.95 if is_well_tr else 0.62,
            ).set_points_as_corners(pts_before)
            noisy_single_traces.add(c_before)

            stacked_baselines.add(
                Line([x0, inner_top, 0], [x0, inner_bot, 0], stroke_color=GREY_D, stroke_width=0.75, stroke_opacity=0.0)
            )
            pts_after = self._vertical_trace_points(
                x0, inner_top, inner_bot,
                dx_tr * (0.50 if is_well_tr else 0.44),
                stack_tr, float(np.max(np.abs(stack_tr))) + 1e-12, frac=1.0,
            )
            c_after = VMobject(
                stroke_color=YELLOW_C if is_well_tr else TEAL_A,
                stroke_width=2.7 if is_well_tr else 1.95,
                stroke_opacity=0.0,
            ).set_points_as_corners(pts_after)
            stacked_traces.add(c_after)

        # Single Well Rig at the exact same location as WellTieSourceExtraction
        wx = xs_tr[well_idx]
        one_well_line = DashedLine(
            [wx, sec_top, 0], [wx, sec_bot, 0],
            color=YELLOW_C, stroke_width=2.2, dash_length=0.08,
        )
        one_rig = VGroup(
            Polygon(
                [wx - 0.22, sec_top, 0], [wx + 0.22, sec_top, 0],
                [wx + 0.07, sec_top + 0.46, 0], [wx - 0.07, sec_top + 0.46, 0],
                stroke_color=YELLOW_C, stroke_width=2.0, fill_opacity=0.0,
            ),
            Line([wx - 0.15, sec_top + 0.22, 0], [wx + 0.15, sec_top + 0.22, 0], color=YELLOW_C, stroke_width=1.4),
            self._fit_text("ONE Well", 14, YELLOW_C).move_to([wx, sec_top + 0.68, 0]),
        )
        legend_lbl = self._fit_text(
            f"Noise Canceled ({self.model.noise_reduction_factor:.1f}x Cleaner)  |  Continuous Horizons Revealed!",
            13, TEAL_A, max_width=8.6,
        ).move_to([1.35, sec_top + 0.24, 0])

        # Vertical NMO-Stacking sweep bar wiping left -> right across all 26 midpoints
        sweep_x = ValueTracker(sec_left)
        sweep_bar = Line(
            [sec_left, sec_top + 0.05, 0], [sec_left, sec_bot - 0.05, 0],
            stroke_color=GREEN_B, stroke_width=3.2,
        )

        driver = VectorizedPoint()
        self.add(driver)

        def update_stack_wipe(_mob):
            sx = sweep_x.get_value()
            sweep_bar.put_start_and_end_on([sx, sec_top + 0.05, 0], [sx, sec_bot - 0.05, 0])
            for j, x0 in enumerate(xs_tr):
                blend = float(np.clip((sx - x0 + 0.20) / 0.35, 0.0, 1.0))
                base_op = 0.95 if j == well_idx else 0.62
                after_op = 1.0 if j == well_idx else 0.92
                noisy_single_traces[j].set_stroke(opacity=base_op * (1.0 - blend))
                stacked_baselines[j].set_stroke(opacity=0.35 * blend)
                stacked_traces[j].set_stroke(opacity=after_op * blend)

        # 1. Show the noisy unstacked survey cross-section first
        self.play(Write(title), FadeIn(sub_before), run_time=0.9)
        self.play(
            FadeIn(sec_box),
            FadeIn(hdr_before),
            FadeIn(noisy_single_traces),
            FadeIn(one_rig),
            Create(one_well_line),
            run_time=1.2,
        )
        self.wait(1.2)

        # 2. Sweep NMO + Mute + Stack across all midpoints to reveal the Stacked Section!
        self.add(geology_bands, stacked_baselines, stacked_traces, one_well_line, sweep_bar)
        geology_bands.set_opacity(0.0)
        self.bring_to_back(sec_box)

        driver.add_updater(update_stack_wipe)
        self.play(
            sweep_x.animate.set_value(sec_right + 0.35),
            ReplacementTransform(sub_before, sub_after),
            ReplacementTransform(hdr_before, hdr_after),
            geology_bands.animate.set_opacity(0.38),
            FadeIn(legend_lbl),
            run_time=3.6,
            rate_func=linear,
        )
        driver.remove_updater(update_stack_wipe)
        update_stack_wipe(driver)
        self.play(FadeOut(sweep_bar), run_time=0.35)

        # 3. Final Big-Picture Goal Banner
        goal_banner = self._fit_text(
            "THE STACKED SECTION: NMO + Stacking turns noisy gathers into a crisp 2D image of underground layers!",
            18, YELLOW_C, max_width=12.4,
        ).move_to([0.0, -3.05, 0])
        goal_box = SurroundingRectangle(
            goal_banner, color=YELLOW_C, buff=0.14, corner_radius=0.08, stroke_width=2.0
        )

        self.play(
            sec_box.animate.set_stroke(color=GREEN_B, width=2.2),
            FadeIn(goal_banner, scale=1.03),
            Create(goal_box),
            run_time=1.1,
        )
        self.wait(3.2)
