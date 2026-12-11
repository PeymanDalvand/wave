"""General-audience animation: Deriving the Reflectivity Series from Well Logs.

At the single Well Location on a seismic survey, we lower wireline logging tools
down the borehole across 4 rock layers (Soft Shale, Gas Sand, Hard Limestone,
Deep Shale) to measure:
  - Gamma Ray (rock type: shale vs. reservoir)
  - Bulk Density rho_b(z)
  - Sonic Slowness Delta_t(z) -> Wave Speed Vp(z)
From rho_b(z) and Vp(z), we compute Acoustic Impedance Z(z) = rho_b(z) * Vp(z)
and derive the ground-truth Reflectivity Series (-0.32, +0.56, -0.28) directly!

Render command:
    manim -pql well_log_to_wave_sim.py WellLogsToVelocityAndWave
"""

from manim import *
import numpy as np


# =============================================================================
# SYNTHETIC PETROPHYSICAL LOG & REFLECTIVITY GENERATOR
# =============================================================================
class PetrophysicalModel:
    """
    Generates realistic synthetic well logs across the exact same 4 geological
    zones used across the reflectivity, well-tie, and NMO scenes:
      Zone 1 (0.00 - 0.26): Soft Shale     (rho = 2.20 g/cc, Vp = 2.50 km/s -> Z = 5.50)
      Zone 2 (0.26 - 0.54): Gas Sand       (rho = 1.90 g/cc, Vp = 1.50 km/s -> Z = 2.85)
      Zone 3 (0.54 - 0.78): Hard Limestone (rho = 2.50 g/cc, Vp = 4.00 km/s -> Z = 10.00)
      Zone 4 (0.78 - 1.00): Deep Shale     (rho = 2.40 g/cc, Vp = 2.35 km/s -> Z = 5.64)
    Boundary reflection coefficients R = (Z2 - Z1) / (Z2 + Z1):
      [-0.32, +0.56, -0.28]
    """

    def __init__(self, n_samples: int = 240):
        self.N = n_samples
        self.z_norm = np.linspace(0.0, 1.0, n_samples)

        self.interfaces = [0.26, 0.54, 0.78]
        self.layer_names = ["Soft Shale", "Gas Sand", "Limestone", "Deep Shale"]
        self.layer_colors = ["#23395B", "#6B4E2E", "#1F5E5B", "#2C3545"]
        self.densities = [2.20, 1.90, 2.50, 2.40]
        self.velocities_kms = [2.50, 1.50, 4.00, 2.35]  # km/s
        self.impedances = [round(r * v, 2) for r, v in zip(self.densities, self.velocities_kms)]
        self.reflections = [
            round(
                (self.impedances[k + 1] - self.impedances[k])
                / (self.impedances[k + 1] + self.impedances[k]),
                2,
            )
            for k in range(3)
        ]  # [-0.32, +0.56, -0.28]

        self.gr_block = np.zeros(n_samples)
        self.rho_block = np.zeros(n_samples)
        self.sw_block = np.zeros(n_samples)
        self.vp_block = np.zeros(n_samples)   # km/s
        self.dt_block = np.zeros(n_samples)   # Sonic slowness in us/ft
        self.z_block = np.zeros(n_samples)    # Acoustic impedance (g/cc * km/s)

        for i, z in enumerate(self.z_norm):
            if z < self.interfaces[0]:
                k, gr, sw = 0, 96.0, 0.94
            elif z < self.interfaces[1]:
                k, gr, sw = 1, 24.0, 0.22
            elif z < self.interfaces[2]:
                k, gr, sw = 2, 18.0, 0.90
            else:
                k, gr, sw = 3, 88.0, 0.95

            self.gr_block[i] = gr
            self.sw_block[i] = sw
            self.rho_block[i] = self.densities[k]
            self.vp_block[i] = self.velocities_kms[k]
            self.dt_block[i] = 304.8 / self.velocities_kms[k]
            self.z_block[i] = self.impedances[k]

        # Deterministic wireline measurement texture for realistic raw log curves
        wiggle = (
            0.45 * np.sin(38.0 * np.pi * self.z_norm)
            + 0.35 * np.cos(74.0 * np.pi * self.z_norm)
            + 0.20 * np.sin(130.0 * np.pi * self.z_norm)
        )
        kernel = np.ones(5) / 5.0
        self.gr = np.convolve(self.gr_block, kernel, mode="same") + 6.0 * wiggle
        self.rho = np.convolve(self.rho_block, kernel, mode="same") + 0.035 * wiggle
        self.sw = np.clip(np.convolve(self.sw_block, kernel, mode="same") + 0.03 * wiggle, 0.05, 1.0)
        self.dt = np.convolve(self.dt_block, kernel, mode="same") - 5.0 * wiggle
        self.vp = 304.8 / self.dt
        self.z_raw = self.rho * self.vp


# =============================================================================
# MAIN MANIM SCENE: WELL LOGS -> IMPEDANCE -> REFLECTIVITY SERIES
# =============================================================================
class WellLogsToVelocityAndWave(Scene):
    """Demonstrates how petrophysical well logs derive the Reflectivity Series at a well."""

    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.model = PetrophysicalModel(n_samples=240)

        self.act_1_wireline_logging_in_well()
        self.act_2_derive_reflectivity_from_logs()

    @staticmethod
    def _fit_text(content: str, font_size: int = 20, color=WHITE, max_width: float = 12.2) -> Text:
        txt = Text(content, font_size=font_size, color=color)
        if txt.width > max_width:
            txt.scale_to_fit_width(max_width)
        return txt

    # -------------------------------------------------------------------------
    # ACT 1: Lowering Wireline Well Logs to Measure Density & Wave Speed
    # -------------------------------------------------------------------------
    def act_1_wireline_logging_in_well(self):
        self.top_title = self._fit_text(
            "1. At the Well Location: Measuring Rock with Wireline Well Logs",
            26, BLUE_B,
        ).to_edge(UP, buff=0.20)
        self.top_sub = self._fit_text(
            "Lowering a logging tool down the borehole measures Rock Density and Wave Speed directly at every depth.",
            16, GREY_B, max_width=12.5,
        ).next_to(self.top_title, DOWN, buff=0.08)

        # Shared vertical track geometry (leaves clear space for headers above & takeaway below)
        self.z_top = 1.82
        self.z_bot = -2.78
        self.col_h = self.z_top - self.z_bot

        # Column 0: Geological Column & Borehole (x = -5.72)
        self.well_x = -5.72
        self.geo_col = self.build_geological_column(x_center=self.well_x, width=1.46)

        # Columns 1 - 4: Petrophysical Well Logs
        self.tr_gr = self.build_log_track(
            x_center=-4.02, width=1.36, title_str="Gamma Ray", unit_str="0   GR (API)   150", color=GREEN_C
        )
        self.tr_rho = self.build_log_track(
            x_center=-2.38, width=1.36, title_str="Density ρb", unit_str="1.7  g/cc  2.8", color=RED_C
        )
        self.tr_dt = self.build_log_track(
            x_center=-0.74, width=1.36, title_str="Sonic Log Δt", unit_str="220  μs/ft  60", color=TEAL_B
        )
        self.tr_vp = self.build_log_track(
            x_center=0.94, width=1.42, title_str="Speed Vp", unit_str="1.2  km/s  4.5", color=YELLOW_C
        )

        # Right-side explanation card during wireline logging
        formula_card = VGroup(
            self._fit_text("How Well Logs Work:", 20, YELLOW_C, max_width=3.9),
            MathTex(r"1.\;\text{Gamma Ray} \rightarrow \text{Rock Type}", font_size=21, color=GREEN_C),
            MathTex(r"2.\;\text{Density Log} \rightarrow \rho_b(z)", font_size=21, color=RED_C),
            MathTex(r"3.\;\text{Sonic Log } \Delta t \rightarrow V_p(z) = \frac{1}{\Delta t(z)}", font_size=21, color=TEAL_B),
            Line(LEFT * 1.85, RIGHT * 1.85, stroke_color=GREY_D, stroke_width=1.0),
            self._fit_text("Goal at the Well Location:", 16, WHITE, max_width=3.9),
            MathTex(r"Z(z) = \rho_b(z)\cdot V_p(z) \;\longrightarrow\; \text{Reflectivity } R(z)", font_size=21, color=YELLOW_C),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.19).move_to([4.25, -0.45, 0])
        for item in formula_card:
            if item.width > 3.95:
                item.scale_to_fit_width(3.95)
        formula_box = RoundedRectangle(
            width=4.35, height=formula_card.height + 0.42, corner_radius=0.10,
            fill_color="#121824", fill_opacity=0.95, stroke_color=GREY_B, stroke_width=1.4,
        ).move_to(formula_card)

        self.play(Write(self.top_title), FadeIn(self.top_sub), run_time=0.9)
        self.play(
            FadeIn(self.geo_col),
            FadeIn(self.tr_gr["group"]),
            FadeIn(self.tr_rho["group"]),
            FadeIn(self.tr_dt["group"]),
            FadeIn(self.tr_vp["group"]),
            FadeIn(formula_box),
            FadeIn(formula_card),
            run_time=1.1,
        )

        # Wireline logging tool (sonde) + cable descending the borehole
        depth_tracker = ValueTracker(0.01)

        cable = always_redraw(lambda: Line(
            [self.well_x, self.z_top + 0.24, 0],
            [self.well_x, self.z_top - depth_tracker.get_value() * self.col_h, 0],
            color=GREY_A, stroke_width=2.4,
        ))
        sonde = always_redraw(lambda: RoundedRectangle(
            width=0.16, height=0.38, corner_radius=0.05,
            fill_color=YELLOW_C, fill_opacity=1.0, stroke_color=WHITE, stroke_width=1.4,
        ).move_to([self.well_x, self.z_top - depth_tracker.get_value() * self.col_h, 0]))

        gr_curve = always_redraw(lambda: self.get_partial_curve(
            self.tr_gr, self.model.gr, 0.0, 150.0, depth_tracker.get_value(), GREEN_C
        ))
        rho_curve = always_redraw(lambda: self.get_partial_curve(
            self.tr_rho, self.model.rho, 1.7, 2.8, depth_tracker.get_value(), RED_C
        ))
        dt_curve = always_redraw(lambda: self.get_partial_curve(
            self.tr_dt, self.model.dt, 220.0, 60.0, depth_tracker.get_value(), TEAL_B
        ))
        vp_raw_curve = always_redraw(lambda: self.get_partial_curve(
            self.tr_vp, self.model.vp, 1.2, 4.5, depth_tracker.get_value(), YELLOW_D, stroke_w=2.0
        ))

        self.add(cable, sonde, gr_curve, rho_curve, dt_curve, vp_raw_curve)

        # Animate logging from top to bottom of the well
        self.play(depth_tracker.animate.set_value(1.0), run_time=4.2, rate_func=linear)

        for mob in [cable, sonde, gr_curve, rho_curve, dt_curve, vp_raw_curve]:
            mob.clear_updaters()

        # Overlay crisp blocked layer averages for Density & Wave Speed
        self.rho_blocked_curve = self.get_partial_curve(
            self.tr_rho, self.model.rho_block, 1.7, 2.8, 1.0, WHITE, stroke_w=3.2
        )
        self.vp_blocked_curve = self.get_partial_curve(
            self.tr_vp, self.model.vp_block, 1.2, 4.5, 1.0, WHITE, stroke_w=3.2
        )
        block_note = self._fit_text(
            "White step curves = Blocked Layer Density ρb(z) & Wave Speed Vp(z)",
            16, YELLOW_C, max_width=12.4,
        ).move_to([0.0, -3.38, 0])

        self.play(
            Create(self.rho_blocked_curve),
            Create(self.vp_blocked_curve),
            FadeIn(block_note),
            run_time=1.0,
        )
        self.wait(1.8)

        self.formula_group = VGroup(formula_box, formula_card)
        self.logging_extras = VGroup(cable, sonde, block_note)

    # -------------------------------------------------------------------------
    # ACT 2: Deriving Impedance Z(z) & the Reflectivity Series R(z) from Logs
    # -------------------------------------------------------------------------
    def act_2_derive_reflectivity_from_logs(self):
        new_title = self._fit_text(
            "2. Deriving the Reflectivity Series from Well Logs (Z = ρb × Vp → Spikes)",
            25, BLUE_B,
        ).to_edge(UP, buff=0.20)
        new_sub = self._fit_text(
            "Multiply logged Density × Speed to get Impedance Z(z), then read each boundary jump as a Reflectivity Spike!",
            16, GREY_B, max_width=12.5,
        ).next_to(new_title, DOWN, buff=0.08)

        self.play(
            ReplacementTransform(self.top_title, new_title),
            ReplacementTransform(self.top_sub, new_sub),
            FadeOut(self.formula_group),
            FadeOut(self.logging_extras),
            run_time=0.85,
        )

        # Column 5: Derived Acoustic Impedance Z(z) = rho_b(z) * Vp(z) (x = 2.82)
        self.tr_z = self.build_log_track(
            x_center=2.82, width=1.54, title_str="Impedance Z", unit_str="Z = ρb × Vp", color=ORANGE
        )
        arr_to_z = Arrow(
            [self.tr_vp["box"].get_right()[0] + 0.04, -0.48, 0],
            [self.tr_z["box"].get_left()[0] - 0.04, -0.48, 0],
            buff=0.02, color=ORANGE, stroke_width=2.4, max_tip_length_to_length_ratio=0.35,
        )

        # Column 6: Derived Reflectivity Series R(z) (x = 5.18)
        refl_x, refl_w = 5.18, 2.22
        tr_refl = self.build_log_track(
            x_center=refl_x, width=refl_w, title_str="Reflectivity R(z)", unit_str="-0.6   Spikes   +0.6", color=TEAL_A
        )
        refl_zero_line = Line(
            [refl_x, self.z_top, 0], [refl_x, self.z_bot, 0],
            stroke_color=GREY_C, stroke_width=1.3,
        )
        arr_to_r = Arrow(
            [self.tr_z["box"].get_right()[0] + 0.04, -0.48, 0],
            [tr_refl["box"].get_left()[0] - 0.04, -0.48, 0],
            buff=0.02, color=TEAL_A, stroke_width=2.4, max_tip_length_to_length_ratio=0.35,
        )

        # Dashed layer-interface guide lines extending across Density -> Reflectivity
        interface_guides = VGroup()
        for z_int in self.model.interfaces:
            y_pos = self.z_top - z_int * self.col_h
            interface_guides.add(DashedLine(
                [self.tr_rho["box"].get_left()[0], y_pos, 0],
                [tr_refl["box"].get_right()[0], y_pos, 0],
                color=GREY_B, stroke_width=1.2, stroke_opacity=0.45, dash_length=0.07,
            ))

        z_raw_curve = self.get_partial_curve(
            self.tr_z, self.model.z_raw, 1.5, 11.5, 1.0, ORANGE, stroke_w=1.8
        ).set_stroke(opacity=0.65)
        z_block_curve = self.get_partial_curve(
            self.tr_z, self.model.z_block, 1.5, 11.5, 1.0, YELLOW_C, stroke_w=3.4
        )

        self.play(
            FadeIn(self.tr_z["group"]),
            GrowArrow(arr_to_z),
            Create(z_raw_curve),
            Create(z_block_curve),
            Create(interface_guides),
            FadeIn(tr_refl["group"]),
            Create(refl_zero_line),
            GrowArrow(arr_to_r),
            run_time=1.3,
        )

        # Build the Reflectivity Series spikes & sweep a scanner down Impedance -> Reflectivity
        spike_groups = VGroup()
        flash_rings = VGroup()
        for pos, amp in zip(self.model.interfaces, self.model.reflections):
            sy = self.z_top - pos * self.col_h
            dx = (amp / 0.65) * (refl_w * 0.40)
            col = TEAL_A if amp > 0 else ORANGE
            stem = Line([refl_x, sy, 0], [refl_x + dx, sy, 0], stroke_color=col, stroke_width=4.2)
            tip = Dot([refl_x + dx, sy, 0], radius=0.058, color=col)
            lbl = self._fit_text(f"{amp:+.2f}", 13, col).move_to(
                [refl_x + dx + (0.28 if amp > 0 else -0.28), sy + 0.16, 0]
            )
            spike_groups.add(VGroup(stem, tip, lbl).set_opacity(0.0))

            ring = Circle(radius=0.14, stroke_color=WHITE, stroke_width=2.2, fill_color=col, fill_opacity=0.25)
            ring.move_to([refl_x + dx, sy, 0]).set_opacity(0.0)
            flash_rings.add(ring)

        scan_frac = ValueTracker(0.0)
        scanner_bar = Line(
            [self.tr_z["box"].get_left()[0], self.z_top, 0],
            [tr_refl["box"].get_right()[0], self.z_top, 0],
            stroke_color=YELLOW_C, stroke_width=2.2,
        )
        zero_trace_trail = VMobject(stroke_color=TEAL_B, stroke_width=2.4)

        live_scan_group = VGroup(scanner_bar, zero_trace_trail, spike_groups, flash_rings)

        def update_reflectivity_scan(_mob):
            f = float(np.clip(scan_frac.get_value(), 0.0, 1.0))
            cur_y = self.z_top - f * self.col_h
            scanner_bar.put_start_and_end_on(
                [self.tr_z["box"].get_left()[0], cur_y, 0],
                [tr_refl["box"].get_right()[0], cur_y, 0],
            )
            zero_trace_trail.set_points_as_corners([[refl_x, self.z_top, 0], [refl_x, cur_y, 0]])

            for idx, pos in enumerate(self.model.interfaces):
                if f >= pos:
                    spike_groups[idx].set_opacity(1.0)
                else:
                    spike_groups[idx].set_opacity(0.0)
                dist = abs(f - pos)
                glow = float(np.exp(-((dist / 0.03) ** 2))) if dist < 0.07 else 0.0
                flash_rings[idx].set_opacity(0.9 * glow)

        update_reflectivity_scan(live_scan_group)
        self.add(live_scan_group)

        live_scan_group.add_updater(update_reflectivity_scan)
        self.play(scan_frac.animate.set_value(1.0), run_time=4.2, rate_func=linear)
        live_scan_group.remove_updater(update_reflectivity_scan)
        update_reflectivity_scan(live_scan_group)

        self.play(FadeOut(scanner_bar), run_time=0.4)

        refl_highlight = SurroundingRectangle(
            tr_refl["box"], color=YELLOW_C, buff=0.05, corner_radius=0.06, stroke_width=2.6
        )
        takeaway = self._fit_text(
            "Derived from Well Logs! At the Well Location we now know the exact Reflectivity Series (-0.32, +0.56, -0.28).",
            17, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.38, 0])

        self.play(
            Create(refl_highlight),
            FadeIn(takeaway, shift=UP * 0.08),
            run_time=1.0,
        )
        self.wait(2.8)

    # -------------------------------------------------------------------------
    # HELPER METHODS FOR GEOLOGICAL COLUMN & LOG TRACKS
    # -------------------------------------------------------------------------
    def build_geological_column(self, x_center: float, width: float) -> VGroup:
        group = VGroup()
        bounds = [0.0] + self.model.interfaces + [1.0]
        z_tags = ["Z = 5.50", "Z = 2.85", "Z = 10.0", "Z = 5.64"]

        for i in range(4):
            y1 = self.z_top - bounds[i] * self.col_h
            y2 = self.z_top - bounds[i + 1] * self.col_h
            h = y1 - y2
            rect = Rectangle(
                width=width, height=h,
                fill_color=self.model.layer_colors[i], fill_opacity=0.82,
                stroke_color=GREY_B, stroke_width=1.2,
            ).move_to([x_center, 0.5 * (y1 + y2), 0])

            lbl = VGroup(
                self._fit_text(self.model.layer_names[i], 13, WHITE, max_width=width - 0.14),
                self._fit_text(z_tags[i], 11, YELLOW_B, max_width=width - 0.14),
            ).arrange(DOWN, buff=0.04).move_to(rect.get_center())
            group.add(rect, lbl)

        borehole = Rectangle(
            width=0.20, height=self.col_h,
            fill_color="#0b0f17", fill_opacity=0.88,
            stroke_color=GREY_A, stroke_width=1.1,
        ).move_to([x_center, 0.5 * (self.z_top + self.z_bot), 0])

        hdr = self._fit_text("Wellbore", 16, WHITE, max_width=width + 0.1).move_to([x_center, self.z_top + 0.44, 0])
        sub = self._fit_text("4 Rock Layers", 11, GREY_B, max_width=width + 0.1).move_to([x_center, self.z_top + 0.18, 0])
        group.add(borehole, hdr, sub)
        return group

    def build_log_track(self, x_center: float, width: float, title_str: str, unit_str: str, color) -> dict:
        box = Rectangle(
            width=width, height=self.col_h,
            fill_color="#121824", fill_opacity=0.72,
            stroke_color=GREY_C, stroke_width=1.4,
        ).move_to([x_center, 0.5 * (self.z_top + self.z_bot), 0])

        grid = VGroup()
        for frac in [0.25, 0.5, 0.75]:
            y = self.z_top - frac * self.col_h
            grid.add(Line(
                [x_center - width / 2, y, 0], [x_center + width / 2, y, 0],
                color=GREY_D, stroke_width=0.9,
            ))

        hdr = self._fit_text(title_str, 15, color, max_width=width + 0.16).move_to([x_center, self.z_top + 0.44, 0])
        sub = self._fit_text(unit_str, 11, GREY_B, max_width=width + 0.16).move_to([x_center, self.z_top + 0.18, 0])

        return {
            "box": box,
            "x_left": x_center - width / 2.0,
            "width": width,
            "group": VGroup(box, grid, hdr, sub),
        }

    def get_partial_curve(
        self, track: dict, values: np.ndarray, vmin: float, vmax: float,
        depth_frac: float, color, stroke_w: float = 2.5,
    ) -> VMobject:
        max_idx = max(2, int(depth_frac * (self.model.N - 1)) + 1)
        pts = []
        for i in range(min(max_idx, self.model.N)):
            y = self.z_top - self.model.z_norm[i] * self.col_h
            norm_x = np.clip((values[i] - vmin) / (vmax - vmin), 0.03, 0.97)
            x = track["x_left"] + norm_x * track["width"]
            pts.append([x, y, 0])
        curve = VMobject(color=color, stroke_width=stroke_w)
        curve.set_points_as_corners(pts)
        return curve


WellLogsToReflectivity = WellLogsToVelocityAndWave