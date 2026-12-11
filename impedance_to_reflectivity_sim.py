"""General-audience animation: how Layer Reflectivity Spikes come from Impedance.

Companion / prequel to ``well_tie_source_extraction_sim.py`` using the exact
same 4-layer underground model (Soft Shale, Gas Sand, Hard Limestone, Deep Shale)
and the exact same three reflection spikes (-0.32, +0.56, -0.28).

Story arc (``ImpedanceToReflectivity``):
1. **What Is Impedance? ("Rock Push-Back")**: Combines Rock Density and Wave
   Speed (Z = density * speed) across the 4 layers to build the step-like
   Impedance Staircase, showing why uniform rock interiors stay flat.
2. **The Reflectivity Rule (Same vs. Harder vs. Softer)**: Sends live 1D sound
   pulses across three rock contacts to show R = (Z2 - Z1) / (Z2 + Z1) in plain
   terms: zero step = no echo, harder rock below = positive spike, softer rock
   below = flipped negative spike.
3. **Deriving Layer Spikes from the Impedance Staircase**: Sweeps a scanner
   down the 4-layer Impedance log so flat sections trace zero and each step
   pops out the exact Reflectivity Spike (-0.32, +0.56, -0.28).
4. **Bridge to Seismic Traces (Sliding the Source Pulse on Reflectivity)**:
   Slides the sound pulse continuously down the derived Reflectivity Spikes so
   each boundary scales/flips the pulse in real time, drawing out the recorded
   seismic trace sample-by-sample.

Render command:
    manim -pql impedance_to_reflectivity_sim.py ImpedanceToReflectivity
"""

from manim import *
import numpy as np


# =============================================================================
# 1D IMPEDANCE, REFLECTIVITY & WAVE-PULSE MODEL
# =============================================================================
class ImpedanceReflectivityModel:
    """Consistent 4-layer petrophysical impedance and reflectivity model."""

    def __init__(self, nt: int = 400, dt: float = 0.0025):
        self.nt = nt
        self.dt = dt
        self.t = np.arange(nt) * dt  # 0.0 to 1.0 s two-way time (normalized depth)

        # Same 4 layers & 3 interface positions as well_tie_source_extraction_sim.py
        self.interfaces = [0.26, 0.54, 0.78]
        self.layer_names = ["Soft Shale", "Gas Sand", "Hard Limestone", "Deep Shale"]
        self.layer_colors = ["#23395B", "#6B4E2E", "#1F5E5B", "#2C3545"]

        # Realistic Density (g/cc) and Wave Speed (km/s) -> Impedance Z = rho * Vp
        self.densities = [2.20, 1.90, 2.50, 2.40]
        self.velocities = [2.50, 1.50, 4.00, 2.35]
        self.impedances = [round(r * v, 2) for r, v in zip(self.densities, self.velocities)]
        # Impedances: [5.50, 2.85, 10.00, 5.64]

        # Exact normal-incidence reflection coefficients R = (Z_below - Z_above) / (Z_below + Z_above)
        # Yields [-0.32, +0.56, -0.28], matching well_tie_source_extraction_sim.py!
        self.reflections = [
            round((self.impedances[k + 1] - self.impedances[k]) / (self.impedances[k + 1] + self.impedances[k]), 2)
            for k in range(3)
        ]

        # Step-function logs across depth / time
        self.rho_step = np.zeros(nt, dtype=np.float64)
        self.vp_step = np.zeros(nt, dtype=np.float64)
        self.z_step = np.zeros(nt, dtype=np.float64)
        self.r_series = np.zeros(nt, dtype=np.float64)

        bounds = [0] + [int(round(p * (nt - 1))) for p in self.interfaces] + [nt]
        for k in range(4):
            self.rho_step[bounds[k] : bounds[k + 1]] = self.densities[k]
            self.vp_step[bounds[k] : bounds[k + 1]] = self.velocities[k]
            self.z_step[bounds[k] : bounds[k + 1]] = self.impedances[k]

        self.interface_indices = [int(round(p * (nt - 1))) for p in self.interfaces]
        for idx, amp in zip(self.interface_indices, self.reflections):
            self.r_series[idx] = amp

        # Clean zero-phase Ricker source pulse for Act 4 bridge
        self.zero_lag = 48
        self.nw = 97
        self.tau = (np.arange(self.nw) - self.zero_lag) * dt
        self.wavelet = self._ricker(self.tau, f0=22.0)

        # Individual boundary echo wavelets & composite seismic trace
        self.individual_echoes = []
        for idx, amp in zip(self.interface_indices, self.reflections):
            echo = np.zeros(nt, dtype=np.float64)
            for k in range(self.nw):
                row = idx + (k - self.zero_lag)
                if 0 <= row < nt:
                    echo[row] = amp * self.wavelet[k]
            self.individual_echoes.append(echo)
        self.composite_trace = np.sum(self.individual_echoes, axis=0)

    @staticmethod
    def _ricker(tau: np.ndarray, f0: float) -> np.ndarray:
        arg = (np.pi * f0 * tau) ** 2
        w = (1.0 - 2.0 * arg) * np.exp(-arg)
        return w / (np.max(np.abs(w)) + 1e-12)

    @staticmethod
    def precompute_boundary_wave(r_coeff: float, n_x: int = 160, n_frames: int = 90) -> np.ndarray:
        """Analytic 1D incident + reflected + transmitted bell pulse across x = 0."""
        x = np.linspace(-1.0, 1.0, n_x)
        c1 = 1.0
        c2 = 1.0 if abs(r_coeff) < 1e-6 else (1.28 if r_coeff > 0 else 0.76)
        t_vals = np.linspace(-0.70, 0.52, n_frames)
        width = 0.11

        frames = np.zeros((n_frames, n_x), dtype=np.float64)
        t_trans = 1.0 - 0.32 * abs(r_coeff)  # Clean visual transmitted amplitude
        for i, t_now in enumerate(t_vals):
            # Incident pulse traveling right in x < 0, hitting x = 0 at t_now = 0
            u_inc = np.exp(-0.5 * ((x - c1 * t_now) / width) ** 2)
            # Reflected pulse traveling left in x < 0
            u_ref = r_coeff * np.exp(-0.5 * ((x + c1 * t_now) / width) ** 2)
            # Transmitted pulse traveling right in x >= 0
            u_trn = t_trans * np.exp(-0.5 * ((x - c2 * t_now) / (width * c2 / c1)) ** 2)
            frames[i] = np.where(x < 0.0, u_inc + u_ref, u_trn)
        return frames


# =============================================================================
# MAIN MANIM SCENE
# =============================================================================
class ImpedanceToReflectivity(Scene):
    """Explains in simple terms how Layer Reflectivity Spikes come from Impedance."""

    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.model = ImpedanceReflectivityModel()

        self.act_1_what_is_impedance()
        self._clear_stage()

        self.act_2_reflectivity_rule_three_cases()
        self._clear_stage()

        self.act_3_derive_spikes_from_impedance()
        self._clear_stage()

        self.act_4_spikes_to_seismic_trace()
        self._clear_stage()

        self.act_5_two_missing_pieces_and_well_location()

    # -------------------------------------------------------------------------
    # Shared helpers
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

    def _build_earth_column(self, x_center: float, width: float, y_top: float, y_bot: float) -> VGroup:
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
                stroke_color=GREY_B, stroke_width=1.1,
            ).move_to([x_center, ym, 0])
            layers.add(rect)
            lbl = self._fit_text(self.model.layer_names[k], 14, WHITE, max_width=width - 0.16)
            lbl.move_to([x_center, ym, 0])
            labels.add(lbl)

        outer = Rectangle(
            width=width, height=col_h,
            fill_opacity=0.0, stroke_color=GREY_B, stroke_width=1.6,
        ).move_to([x_center, 0.5 * (y_top + y_bot), 0])
        return VGroup(layers, labels, outer)

    @staticmethod
    def _step_curve_points(x_left: float, width: float, y_top: float, y_bot: float,
                           values: np.ndarray, vmin: float, vmax: float, frac: float = 1.0) -> np.ndarray:
        n_total = len(values)
        n_vis = max(2, int(round(np.clip(frac, 0.0, 1.0) * n_total)))
        ys = y_top - np.linspace(0.0, 1.0, n_total)[:n_vis] * (y_top - y_bot)
        norm = np.clip((values[:n_vis] - vmin) / (vmax - vmin + 1e-12), 0.04, 0.96)
        xs = x_left + norm * width
        return np.column_stack([xs, ys, np.zeros(n_vis)])

    @staticmethod
    def _vertical_trace_points(x_center: float, y_top: float, y_bot: float, max_half_w: float,
                               trace: np.ndarray, max_amp: float) -> np.ndarray:
        n_total = len(trace)
        ys = y_top - np.linspace(0.0, 1.0, n_total) * (y_top - y_bot)
        xs = x_center + np.clip(trace / (max_amp + 1e-12), -1.0, 1.0) * max_half_w
        return np.column_stack([xs, ys, np.zeros(n_total)])

    # -------------------------------------------------------------------------
    # ACT 1: What Is Acoustic Impedance? ("Rock Push-Back")
    # -------------------------------------------------------------------------
    def act_1_what_is_impedance(self):
        title = self._fit_text(
            "1. Where Do Layer Spikes Come From? Meet Rock 'Impedance'", 27, BLUE_B
        ).to_edge(UP, buff=0.22)

        eq_banner = MathTex(
            r"\text{Acoustic Impedance } Z \;=\; \text{Density } (\rho) \;\times\; \text{Wave Speed } (V)",
            font_size=28, color=YELLOW_C,
        ).next_to(title, DOWN, buff=0.12)

        y_top, y_bot = 1.18, -2.55
        col_h = y_top - y_bot

        # Col 1: 4-Layer Underground Rock Column
        earth_x, earth_w = -5.15, 2.05
        earth_col = self._build_earth_column(earth_x, earth_w, y_top, y_bot)
        earth_hdr = self._fit_text("Underground Layers", 15, WHITE, max_width=2.1).move_to([earth_x, y_top + 0.42, 0])
        earth_sub = self._fit_text("(Depth downward)", 12, GREY_B, max_width=2.1).move_to([earth_x, y_top + 0.16, 0])

        # Helper for log track boxes
        def make_track(x_c: float, w: float, hdr_txt: str, sub_txt: str, col):
            box = Rectangle(
                width=w, height=col_h,
                fill_color="#0e1420", fill_opacity=0.92,
                stroke_color=col, stroke_width=1.5,
            ).move_to([x_c, 0.5 * (y_top + y_bot), 0])
            h_lbl = self._fit_text(hdr_txt, 15, col, max_width=w + 0.25).move_to([x_c, y_top + 0.42, 0])
            s_lbl = self._fit_text(sub_txt, 12, GREY_B, max_width=w + 0.25).move_to([x_c, y_top + 0.16, 0])
            return box, VGroup(box, h_lbl, s_lbl)

        rho_x, rho_w = -2.65, 1.75
        vp_x, vp_w = -0.35, 1.75
        z_x, z_w = 2.25, 2.15

        rho_box, rho_grp = make_track(rho_x, rho_w, "Density (rho)", "1.7   g/cc   2.8", RED_B)
        vp_box, vp_grp = make_track(vp_x, vp_w, "Wave Speed (V)", "1.0   km/s   4.5", TEAL_B)
        z_box, z_grp = make_track(z_x, z_w, "Impedance (Z)", "Staircase of Hardness", YELLOW_C)

        op_mul = self._fit_text("x", 26, WHITE).move_to([-1.50, 0.5 * (y_top + y_bot), 0])
        op_eq = self._fit_text("=", 28, YELLOW_C).move_to([0.85, 0.5 * (y_top + y_bot), 0])

        # Guide lines across tracks
        guides = VGroup(*[
            DashedLine(
                [earth_x - earth_w / 2, y_top - pos * col_h, 0],
                [z_x + z_w / 2, y_top - pos * col_h, 0],
                color=GREY_C, stroke_width=1.0, stroke_opacity=0.28, dash_length=0.07,
            )
            for pos in self.model.interfaces
        ])

        # Right-side plain-language explanation card
        explain_items = VGroup(
            self._fit_text("In Plain Words:", 18, YELLOW_C, max_width=2.6),
            self._fit_text("Impedance Z measures how", 14, GREY_A, max_width=2.6),
            self._fit_text("strongly rock pushes back", 14, GREY_A, max_width=2.6),
            self._fit_text("when squeezed by a wave.", 14, GREY_A, max_width=2.6),
            Line(LEFT * 1.2, RIGHT * 1.2, stroke_color=GREY_D, stroke_width=1.0),
            self._fit_text("Gas Sand: light & slow", 14, ORANGE, max_width=2.6),
            self._fit_text("  -> Low Z = 2.85 (Soft)", 13, ORANGE, max_width=2.6),
            self._fit_text("Limestone: heavy & fast", 14, TEAL_A, max_width=2.6),
            self._fit_text("  -> High Z = 10.0 (Hard)", 13, TEAL_A, max_width=2.6),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([5.05, -0.68, 0])
        explain_box = RoundedRectangle(
            width=2.85, height=explain_items.height + 0.40, corner_radius=0.10,
            fill_color="#121926", fill_opacity=0.95, stroke_color=GREY_B, stroke_width=1.3,
        ).move_to(explain_items)

        # Dynamic curves drawn downward
        rho_curve = VMobject(stroke_color=RED_B, stroke_width=2.8)
        vp_curve = VMobject(stroke_color=TEAL_B, stroke_width=2.8)
        z_curve = VMobject(stroke_color=YELLOW_C, stroke_width=3.4)

        progress = ValueTracker(0.01)
        driver = VectorizedPoint()
        self.add(driver)

        def update_logs(_mob):
            f = progress.get_value()
            rho_curve.set_points_as_corners(
                self._step_curve_points(rho_box.get_left()[0], rho_w, y_top, y_bot, self.model.rho_step, 1.7, 2.8, f)
            )
            vp_curve.set_points_as_corners(
                self._step_curve_points(vp_box.get_left()[0], vp_w, y_top, y_bot, self.model.vp_step, 1.0, 4.5, f)
            )
            z_curve.set_points_as_corners(
                self._step_curve_points(z_box.get_left()[0], z_w, y_top, y_bot, self.model.z_step, 1.5, 11.5, f)
            )

        update_logs(driver)

        # Impedance value labels inside each step of the Z track
        edges = [0.0, *self.model.interfaces, 1.0]
        z_val_labels = VGroup()
        for k in range(4):
            ym = y_top - 0.5 * (edges[k] + edges[k + 1]) * col_h
            norm_z = (self.model.impedances[k] - 1.5) / (11.5 - 1.5)
            zx = z_box.get_left()[0] + norm_z * z_w
            offset_x = 0.46 if norm_z < 0.55 else -0.48
            lbl = self._fit_text(f"Z={self.model.impedances[k]:.2g}", 13, YELLOW_C).move_to([zx + offset_x, ym, 0])
            z_val_labels.add(lbl)

        self.play(Write(title), FadeIn(eq_banner), run_time=0.9)
        self.play(
            FadeIn(earth_col), FadeIn(earth_hdr), FadeIn(earth_sub),
            Create(guides),
            FadeIn(rho_grp), FadeIn(op_mul), FadeIn(vp_grp), FadeIn(op_eq), FadeIn(z_grp),
            FadeIn(explain_box), FadeIn(explain_items[:4]),
            run_time=1.2,
        )
        self.add(rho_curve, vp_curve, z_curve)

        driver.add_updater(update_logs)
        self.play(progress.animate.set_value(1.0), run_time=3.6, rate_func=linear)
        driver.remove_updater(update_logs)

        self.play(
            LaggedStart(*(FadeIn(lbl) for lbl in z_val_labels), lag_ratio=0.15),
            FadeIn(explain_items[4:]),
            run_time=1.1,
        )

        takeaway = self._fit_text(
            "Key Idea: Inside each layer, Impedance Z is flat. Echoes ONLY happen at the steps where Z jumps!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0, -3.38, 0])
        self.play(FadeIn(takeaway), run_time=0.8)
        self.wait(2.5)

    # -------------------------------------------------------------------------
    # ACT 2: The Reflectivity Rule — Same vs. Harder vs. Softer Rock
    # -------------------------------------------------------------------------
    def act_2_reflectivity_rule_three_cases(self):
        title = self._fit_text(
            "2. The Reflectivity Rule: How an Impedance Jump Creates a Spike", 26, BLUE_B
        ).to_edge(UP, buff=0.20)

        formula = MathTex(
            r"\text{Reflectivity } R \;=\; \frac{Z_{\text{below}} - Z_{\text{above}}}{Z_{\text{below}} + Z_{\text{above}}}"
            r"\qquad \Big(\text{Step Change} \;\div\; \text{Total Hardness}\Big)",
            font_size=26, color=YELLOW_C,
        ).next_to(title, DOWN, buff=0.10)
        if formula.width > 12.3:
            formula.scale_to_fit_width(12.3)

        # Three horizontal mini-labs stacked or side-by-side: side-by-side cards!
        cases = [
            (
                -4.25, "Case A: Same Hardness", "Z1 = 5.5  ->  Z2 = 5.5",
                0.0, "#23395B", "#23395B", GREY_B,
                "R = 0  (No Spike)", "Zero step -> 100% passes through!",
            ),
            (
                0.0, "Case B: Soft -> Hard Rock", "Gas (2.85) -> Lime (10.0)",
                +0.56, "#6B4E2E", "#1F5E5B", TEAL_A,
                "R = +0.56  (Positive Spike)", "Z jumps UP -> Upright (+) echo!",
            ),
            (
                4.25, "Case C: Hard -> Soft Rock", "Shale (5.5) -> Gas (2.85)",
                -0.32, "#23395B", "#6B4E2E", ORANGE,
                "R = -0.32  (Negative Spike)", "Z drops DOWN -> Flipped (-) echo!",
            ),
        ]

        card_w, wave_h = 3.85, 1.95
        wave_y = 0.42
        spike_y = -1.55
        spike_h = 1.05

        static_groups = VGroup()
        wave_curves = []
        wave_frames_list = []
        xs_list = []
        spike_groups = VGroup()

        for x_c, hdr_str, z_str, r_val, col_l, col_r, accent, r_str, note_str in cases:
            # Top wave tank showing Z1 | Z2 boundary
            left_half = Rectangle(
                width=card_w / 2, height=wave_h,
                fill_color=col_l, fill_opacity=0.88, stroke_width=0,
            ).move_to([x_c - card_w / 4, wave_y, 0])
            right_half = Rectangle(
                width=card_w / 2, height=wave_h,
                fill_color=col_r, fill_opacity=0.88, stroke_width=0,
            ).move_to([x_c + card_w / 4, wave_y, 0])
            tank_border = Rectangle(
                width=card_w, height=wave_h,
                fill_opacity=0.0, stroke_color=accent, stroke_width=1.6,
            ).move_to([x_c, wave_y, 0])
            b_line = DashedLine(
                [x_c, wave_y + wave_h / 2, 0], [x_c, wave_y - wave_h / 2, 0],
                color=WHITE, stroke_width=1.5, dash_length=0.07,
            )
            base_line = Line(
                [x_c - card_w / 2 + 0.10, wave_y - 0.18, 0],
                [x_c + card_w / 2 - 0.10, wave_y - 0.18, 0],
                stroke_color=GREY_C, stroke_width=1.0, stroke_opacity=0.45,
            )
            c_hdr = self._fit_text(hdr_str, 16, accent, max_width=card_w).move_to([x_c, wave_y + wave_h / 2 + 0.40, 0])
            c_sub = self._fit_text(z_str, 13, GREY_A, max_width=card_w).move_to([x_c, wave_y + wave_h / 2 + 0.16, 0])

            # Precomputed 1D wave splitting across boundary
            frames = self.model.precompute_boundary_wave(r_val)
            xs = np.linspace(x_c - card_w / 2 + 0.10, x_c + card_w / 2 - 0.10, frames.shape[1])
            curve = VMobject(stroke_color=YELLOW_C, stroke_width=2.8)
            wave_frames_list.append(frames)
            xs_list.append((xs, wave_y - 0.18))
            wave_curves.append(curve)

            # Bottom mini-panel showing the resulting Reflectivity Spike at the boundary
            s_box = RoundedRectangle(
                width=card_w, height=spike_h, corner_radius=0.08,
                fill_color="#101724", fill_opacity=0.95,
                stroke_color=GREY_C, stroke_width=1.2,
            ).move_to([x_c, spike_y, 0])
            s_zero = Line(
                [x_c - card_w * 0.40, spike_y - 0.12, 0],
                [x_c + card_w * 0.40, spike_y - 0.12, 0],
                stroke_color=GREY_D, stroke_width=1.2,
            )
            r_lbl = self._fit_text(r_str, 15, accent, max_width=card_w - 0.2).move_to([x_c, spike_y + 0.32, 0])

            # Vertical spike stem at boundary center x_c
            dy = (r_val / 0.65) * 0.36
            if abs(r_val) < 1e-6:
                spk_visual = Dot([x_c, spike_y - 0.12, 0], radius=0.045, color=GREY_B)
            else:
                stem = Line(
                    [x_c, spike_y - 0.12, 0],
                    [x_c, spike_y - 0.12 + dy, 0],
                    stroke_color=accent, stroke_width=4.2,
                )
                tip = Dot([x_c, spike_y - 0.12 + dy, 0], radius=0.055, color=accent)
                spk_visual = VGroup(stem, tip)

            note_lbl = self._fit_text(note_str, 13, accent, max_width=card_w).move_to([x_c, spike_y - spike_h / 2 - 0.24, 0])

            static_groups.add(VGroup(left_half, right_half, tank_border, b_line, base_line, c_hdr, c_sub, s_box, s_zero))
            spike_groups.add(VGroup(r_lbl, spk_visual, note_lbl))

        frame_alpha = ValueTracker(0.0)
        driver = VectorizedPoint()
        self.add(driver)

        def update_waves(_mob):
            a = frame_alpha.get_value()
            for curve, frames, (xs, by) in zip(wave_curves, wave_frames_list, xs_list):
                idx = int(np.clip(round(a * (len(frames) - 1)), 0, len(frames) - 1))
                ys = np.clip(by + 0.62 * frames[idx], by - 0.68, by + 0.96)
                curve.set_points_as_corners(np.column_stack([xs, ys, np.zeros_like(xs)]))

        update_waves(driver)

        self.play(Write(title), FadeIn(formula), run_time=0.9)
        self.play(FadeIn(static_groups), *[Create(c) for c in wave_curves], run_time=1.0)

        driver.add_updater(update_waves)
        self.play(frame_alpha.animate.set_value(1.0), run_time=3.4, rate_func=linear)
        driver.remove_updater(update_waves)

        self.play(LaggedStart(*(FadeIn(sg, shift=UP * 0.08) for sg in spike_groups), lag_ratio=0.20), run_time=1.1)

        takeaway = self._fit_text(
            "Spike Direction & Size: Bigger Z step = taller spike; Harder below = (+), Softer below = (-).",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0, -3.38, 0])
        self.play(FadeIn(takeaway), run_time=0.8)
        self.wait(2.5)

    # -------------------------------------------------------------------------
    # ACT 3: Deriving the Layer Reflectivity Spikes from the Impedance Log
    # -------------------------------------------------------------------------
    def act_3_derive_spikes_from_impedance(self):
        title = self._fit_text(
            "3. Deriving Layer Reflectivity Spikes from the Impedance Log", 27, BLUE_B
        ).to_edge(UP, buff=0.22)
        subtitle = self._fit_text(
            "Slide a 'Step Detector' down the Impedance staircase: flat zones give 0, steps pop out spikes!",
            17, GREY_B, max_width=12.5,
        ).next_to(title, DOWN, buff=0.10)

        y_top, y_bot = 1.22, -2.55
        col_h = y_top - y_bot

        # Col 1: 4-Layer Underground Column
        c1_x, c1_w = -5.15, 2.05
        earth_col = self._build_earth_column(c1_x, c1_w, y_top, y_bot)
        c1_hdr = self._fit_text("1. Rock Layers", 15, WHITE, max_width=2.1).move_to([c1_x, y_top + 0.40, 0])
        c1_sub = self._fit_text("(4 Geological Zones)", 12, GREY_B, max_width=2.1).move_to([c1_x, y_top + 0.15, 0])

        # Col 2: Impedance Staircase Z(t)
        c2_x, c2_w = -2.35, 2.25
        c2_box = Rectangle(
            width=c2_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=YELLOW_C, stroke_width=1.5,
        ).move_to([c2_x, 0.5 * (y_top + y_bot), 0])
        c2_hdr = self._fit_text("2. Impedance Z(t)", 15, YELLOW_C, max_width=2.35).move_to([c2_x, y_top + 0.40, 0])
        c2_sub = self._fit_text("(Measured Staircase)", 12, GREY_B, max_width=2.35).move_to([c2_x, y_top + 0.15, 0])
        z_curve = VMobject(stroke_color=YELLOW_C, stroke_width=3.2).set_points_as_corners(
            self._step_curve_points(c2_box.get_left()[0], c2_w, y_top, y_bot, self.model.z_step, 1.5, 11.5, 1.0)
        )

        # Col 3: Derived Reflectivity Spikes r(t)
        c3_x, c3_w = 0.55, 2.35
        c3_box = Rectangle(
            width=c3_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=TEAL_B, stroke_width=1.5,
        ).move_to([c3_x, 0.5 * (y_top + y_bot), 0])
        c3_zero = Line([c3_x, y_top, 0], [c3_x, y_bot, 0], stroke_color=GREY_D, stroke_width=1.2)
        c3_hdr = self._fit_text("3. Reflectivity Spikes r(t)", 15, TEAL_A, max_width=2.55).move_to([c3_x, y_top + 0.40, 0])
        c3_sub = self._fit_text("(Derived Step Jumps)", 12, GREY_B, max_width=2.55).move_to([c3_x, y_top + 0.15, 0])

        # Zero-trail line drawn behind scanner + 3 spike graphics
        zero_trail = Line([c3_x, y_top, 0], [c3_x, y_top - 0.01, 0], stroke_color=GREY_B, stroke_width=2.0)
        spike_mobs = VGroup()
        for pos, amp in zip(self.model.interfaces, self.model.reflections):
            sy = y_top - pos * col_h
            dx = (amp / 0.62) * (c3_w * 0.40)
            col = TEAL_A if amp > 0 else ORANGE
            stem = Line([c3_x, sy, 0], [c3_x + dx, sy, 0], stroke_color=col, stroke_width=4.0)
            dot = Dot([c3_x + dx, sy, 0], radius=0.055, color=col)
            val_x = c3_x + dx + (0.34 if amp > 0 else -0.34)
            val_lbl = self._fit_text(f"{amp:+.2f}", 13, col).move_to([val_x, sy + 0.14, 0])
            spike_mobs.add(VGroup(stem, dot, val_lbl).set_opacity(0.0))

        # Col 4 (Right): Step-by-step boundary math ledger
        ledger_hdr = self._fit_text("Boundary Calculations:", 17, WHITE, max_width=3.8).move_to([4.35, y_top - 0.20, 0])
        b_cards = VGroup()
        b_specs = [
            (
                "Boundary 1: Shale -> Gas Sand",
                f"R1 = (2.85 - 5.50) / (2.85 + 5.50) = {self.model.reflections[0]:+.2f}",
                "Hard to Soft -> Negative (-) Spike",
                ORANGE, -0.02,
            ),
            (
                "Boundary 2: Gas Sand -> Limestone",
                f"R2 = (10.0 - 2.85) / (10.0 + 2.85) = {self.model.reflections[1]:+.2f}",
                "Soft to Hard -> Strong Positive (+) Spike",
                TEAL_A, -1.12,
            ),
            (
                "Boundary 3: Limestone -> Deep Shale",
                f"R3 = (5.64 - 10.0) / (5.64 + 10.0) = {self.model.reflections[2]:+.2f}",
                "Hard to Soft -> Negative (-) Spike",
                ORANGE, -2.22,
            ),
        ]
        for b_title, b_math, b_meaning, col, yc in b_specs:
            lines = VGroup(
                self._fit_text(b_title, 14, col, max_width=3.85),
                self._fit_text(b_math, 13, WHITE, max_width=3.85),
                self._fit_text(b_meaning, 12, GREY_B, max_width=3.85),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.07).move_to([4.35, yc, 0])
            c_box = RoundedRectangle(
                width=4.15, height=lines.height + 0.24, corner_radius=0.08,
                fill_color="#121926", fill_opacity=0.95, stroke_color=col, stroke_width=1.3,
            ).move_to(lines)
            b_cards.add(VGroup(c_box, lines).set_opacity(0.0))

        # Horizontal scanner bar sweeping across Earth, Z, and r(t)
        scan_tracker = ValueTracker(0.01)
        scan_bar = Line(
            [c1_x - c1_w / 2, y_top, 0], [c3_x + c3_w / 2, y_top, 0],
            stroke_color=WHITE, stroke_width=2.0, stroke_opacity=0.8,
        )
        scan_dot_z = Dot(radius=0.055, color=YELLOW_C)

        driver = VectorizedPoint()
        self.add(driver)

        def update_scanner(_mob):
            d = scan_tracker.get_value()
            sy = y_top - d * col_h
            scan_bar.put_start_and_end_on([c1_x - c1_w / 2, sy, 0], [c3_x + c3_w / 2, sy, 0])
            zero_trail.put_start_and_end_on([c3_x, y_top, 0], [c3_x, sy, 0])

            s_idx = min(int(round(d * (self.model.nt - 1))), self.model.nt - 1)
            norm_z = (self.model.z_step[s_idx] - 1.5) / (11.5 - 1.5)
            scan_dot_z.move_to([c2_box.get_left()[0] + norm_z * c2_w, sy, 0])

            for idx, pos in enumerate(self.model.interfaces):
                vis = 1.0 if d >= pos else 0.0
                spike_mobs[idx].set_opacity(vis)
                b_cards[idx].set_opacity(vis)

        update_scanner(driver)

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(earth_col), FadeIn(c1_hdr), FadeIn(c1_sub),
            FadeIn(c2_box), FadeIn(c2_hdr), FadeIn(c2_sub), Create(z_curve),
            FadeIn(c3_box), FadeIn(c3_zero), FadeIn(c3_hdr), FadeIn(c3_sub),
            FadeIn(ledger_hdr),
            run_time=1.2,
        )
        self.add(zero_trail, spike_mobs, b_cards, scan_bar, scan_dot_z)

        driver.add_updater(update_scanner)
        self.play(scan_tracker.animate.set_value(1.0), run_time=4.6, rate_func=linear)
        driver.remove_updater(update_scanner)
        self.play(FadeOut(scan_bar), FadeOut(scan_dot_z), run_time=0.4)

        takeaway = self._fit_text(
            "Result: Impedance Z is the staircase of rock layers; Reflectivity Spikes mark ONLY the steps!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0, -3.38, 0])
        self.play(FadeIn(takeaway), run_time=0.8)
        self.wait(2.6)

    # -------------------------------------------------------------------------
    # ACT 4: Sliding the Source Pulse Down the Reflectivity Spikes -> Trace
    # -------------------------------------------------------------------------
    def act_4_spikes_to_seismic_trace(self):
        title = self._fit_text(
            "4. Sliding the Source Pulse Down Reflectivity -> Seismic Trace", 26, BLUE_B
        ).to_edge(UP, buff=0.22)
        subtitle = self._fit_text(
            "Slide the Sound Pulse down the Layer Spikes: wherever it overlaps a spike, it draws a scaled echo!",
            17, GREY_B, max_width=12.5,
        ).next_to(title, DOWN, buff=0.10)

        y_top, y_bot = 1.25, -2.45
        col_h = y_top - y_bot

        # Panel 1 (x = -4.95): Impedance Staircase Z(t)
        p1_x, p1_w = -4.95, 2.05
        p1_box = Rectangle(
            width=p1_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=YELLOW_C, stroke_width=1.5,
        ).move_to([p1_x, 0.5 * (y_top + y_bot), 0])
        p1_hdr = self._fit_text("1. Impedance Z(t)", 15, YELLOW_C, max_width=2.15).move_to([p1_x, y_top + 0.40, 0])
        p1_sub = self._fit_text("(Rock Hardness)", 12, GREY_B, max_width=2.15).move_to([p1_x, y_top + 0.15, 0])
        p1_curve = VMobject(stroke_color=YELLOW_C, stroke_width=3.0).set_points_as_corners(
            self._step_curve_points(p1_box.get_left()[0], p1_w, y_top, y_bot, self.model.z_step, 1.5, 11.5, 1.0)
        )

        arr_step = Arrow([-3.78, -0.60, 0], [-2.95, -0.60, 0], buff=0.04, color=TEAL_A, stroke_width=2.6)
        arr_step_lbl = self._fit_text("Steps", 12, TEAL_A).next_to(arr_step, UP, buff=0.06)

        # Panel 2 (x = -0.75): Reflectivity Spikes r(t) + SLIDING Source Pulse Window!
        p2_x, p2_w = -0.75, 4.10
        spk_axis_x = p2_x - 0.92  # Left sub-lane: fixed Layer Spikes r(t)
        pls_axis_x = p2_x + 1.02  # Right sub-lane: sliding Source Pulse s(t - tau)

        p2_box = Rectangle(
            width=p2_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=TEAL_B, stroke_width=1.6,
        ).move_to([p2_x, 0.5 * (y_top + y_bot), 0])
        p2_hdr = self._fit_text("2. Slide Pulse Down Reflectivity Spikes", 15, TEAL_A, max_width=4.15).move_to(
            [p2_x, y_top + 0.40, 0]
        )
        p2_sub = VGroup(
            self._fit_text("Spikes r(t)", 12, TEAL_A),
            self._fit_text("   *   ", 12, WHITE),
            self._fit_text("Sliding Pulse s(t)", 12, RED_B),
        ).arrange(RIGHT, buff=0.04).move_to([p2_x, y_top + 0.15, 0])

        spk_zero = Line([spk_axis_x, y_top, 0], [spk_axis_x, y_bot, 0], stroke_color=GREY_D, stroke_width=1.2)
        pls_zero = DashedLine(
            [pls_axis_x, y_top, 0], [pls_axis_x, y_bot, 0],
            color=RED_B, stroke_width=1.0, stroke_opacity=0.35, dash_length=0.07,
        )

        # Build the 3 Reflectivity Spikes + glowing rings when the sliding pulse overlaps them
        p2_spikes = VGroup()
        hit_rings = VGroup()
        spike_tip_coords = []
        for pos, amp in zip(self.model.interfaces, self.model.reflections):
            sy = y_top - pos * col_h
            dx = (amp / 0.62) * 0.78
            col = TEAL_A if amp > 0 else ORANGE
            stem = Line([spk_axis_x, sy, 0], [spk_axis_x + dx, sy, 0], stroke_color=col, stroke_width=4.0)
            tip = Dot([spk_axis_x + dx, sy, 0], radius=0.055, color=col)
            lbl = self._fit_text(f"{amp:+.2f}", 12, col).move_to(
                [spk_axis_x + dx + (0.28 if amp > 0 else -0.28), sy + 0.14, 0]
            )
            p2_spikes.add(VGroup(stem, tip, lbl))
            spike_tip_coords.append((spk_axis_x + dx, sy, col))

            ring = Circle(radius=0.14, stroke_color=WHITE, stroke_width=2.4, fill_color=col, fill_opacity=0.25)
            ring.move_to([spk_axis_x + dx, sy, 0]).set_opacity(0.0)
            hit_rings.add(ring)

        arr_out = Arrow([1.45, -0.60, 0], [2.32, -0.60, 0], buff=0.04, color=YELLOW_C, stroke_width=2.8)
        arr_out_lbl = self._fit_text("Overlap", 12, YELLOW_C).next_to(arr_out, UP, buff=0.06)

        # Panel 3 (x = 4.15): Resulting Seismic Trace Building Live Top-to-Bottom
        p3_x, p3_w = 4.15, 3.25
        p3_box = Rectangle(
            width=p3_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=YELLOW_C, stroke_width=1.6,
        ).move_to([p3_x, 0.5 * (y_top + y_bot), 0])
        p3_zero = Line([p3_x, y_top, 0], [p3_x, y_bot, 0], stroke_color=GREY_D, stroke_width=1.1)
        p3_hdr = self._fit_text("3. Resulting Seismic Trace", 15, YELLOW_C, max_width=3.3).move_to([p3_x, y_top + 0.40, 0])
        p3_sub = self._fit_text("(Drawn live as the pulse slides!)", 12, GREY_B, max_width=3.3).move_to(
            [p3_x, y_top + 0.15, 0]
        )

        # Faint layer horizon guides across Spikes -> Trace
        horizon_guides = VGroup(*[
            DashedLine(
                [spk_axis_x, y_top - pos * col_h, 0],
                [p3_x + p3_w / 2, y_top - pos * col_h, 0],
                color=GREY_C, stroke_width=1.0, stroke_opacity=0.25, dash_length=0.07,
            )
            for pos in self.model.interfaces
        ])

        # Faint individual stamped echoes (revealed subtly behind the gold trace as the pulse passes each spike)
        max_tr = float(np.max(np.abs(self.model.composite_trace)))
        ghost_echoes = VGroup()
        for amp, echo_arr in zip(self.model.reflections, self.model.individual_echoes):
            col = TEAL_A if amp > 0 else ORANGE
            gc = VMobject(stroke_color=col, stroke_width=2.0, stroke_opacity=0.0).set_points_as_corners(
                self._vertical_trace_points(p3_x, y_top, y_bot, p3_w * 0.40, echo_arr, max_tr)
            )
            ghost_echoes.add(gc)

        # Dynamic sliding Source Pulse window, horizontal read-head tie line, and growing Seismic Trace
        win_half_t = float(np.max(np.abs(self.model.tau)))  # 0.12 s half-window
        win_half_h = win_half_t * col_h
        sliding_window = RoundedRectangle(
            width=p2_w - 0.18, height=2.0 * win_half_h, corner_radius=0.08,
            fill_color=RED_B, fill_opacity=0.11,
            stroke_color=RED_B, stroke_width=1.5,
        )
        sliding_pulse_curve = VMobject(stroke_color=RED_B, stroke_width=3.0)
        pulse_center_dot = Dot(radius=0.05, color=RED_B)

        scan_bridge = DashedLine(stroke_color=YELLOW_C, stroke_width=1.6, stroke_opacity=0.8, dash_length=0.07)
        pen_dot = Dot(radius=0.06, color=YELLOW_C)
        live_trace_curve = VMobject(stroke_color=YELLOW_C, stroke_width=3.2)

        slide_tracker = ValueTracker(0.01)
        driver = VectorizedPoint()
        self.add(driver)

        def update_sliding_convolution(_mob):
            frac = float(np.clip(slide_tracker.get_value(), 0.005, 1.0))
            center_y = y_top - frac * col_h

            # 1. Position clipped sliding Source Pulse window spanning across the spikes AND pulse!
            top_clip = min(y_top - 0.02, center_y + win_half_h)
            bot_clip = max(y_bot + 0.02, center_y - win_half_h)
            box_h = max(0.08, top_clip - bot_clip)
            sliding_window.stretch_to_fit_height(box_h)
            sliding_window.move_to([p2_x, 0.5 * (top_clip + bot_clip), 0])

            # Sample the flipped wavelet s(frac - t_sample) so convolution overlap is exact
            t_samples = frac - self.model.tau
            valid = (t_samples >= 0.0) & (t_samples <= 1.0)
            if np.count_nonzero(valid) >= 2:
                ys_w = y_top - t_samples[valid] * col_h
                xs_w = pls_axis_x + self.model.wavelet[valid] * 0.62
                order = np.argsort(-ys_w)
                sliding_pulse_curve.set_points_as_corners(
                    np.column_stack([xs_w[order], ys_w[order], np.zeros(len(order))])
                )
            pulse_center_dot.move_to([pls_axis_x + 0.62, center_y, 0])

            # 2. Highlight any Reflectivity Spike currently inside the sliding pulse window!
            for idx, (pos, amp) in enumerate(zip(self.model.interfaces, self.model.reflections)):
                dt_dist = abs(frac - pos)
                w_val = float(np.exp(-((np.pi * 22.0 * dt_dist) ** 2))) if dt_dist < 0.085 else 0.0
                hit_rings[idx].set_opacity(0.85 * w_val)
                # Fade in faint individual stamped echo once the pulse center crosses the spike
                passed = float(np.clip((frac - pos + 0.04) / 0.08, 0.0, 1.0))
                ghost_echoes[idx].set_stroke(opacity=0.28 * passed)

            # 3. Draw the resulting convolved Seismic Trace down to the current slide position
            n_vis = max(2, int(round(frac * self.model.nt)))
            ys_tr = y_top - np.linspace(0.0, 1.0, self.model.nt)[:n_vis] * col_h
            xs_tr = p3_x + np.clip(self.model.composite_trace[:n_vis] / (max_tr + 1e-12), -1.0, 1.0) * (p3_w * 0.40)
            pts_tr = np.column_stack([xs_tr, ys_tr, np.zeros(n_vis)])
            live_trace_curve.set_points_as_corners(pts_tr)

            pen_pt = pts_tr[-1]
            pen_dot.move_to(pen_pt)
            scan_bridge.put_start_and_end_on([spk_axis_x - 0.15, center_y, 0], pen_pt)

        update_sliding_convolution(driver)

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(p1_box), FadeIn(p1_hdr), FadeIn(p1_sub), Create(p1_curve),
            GrowArrow(arr_step), FadeIn(arr_step_lbl),
            FadeIn(p2_box), FadeIn(p2_hdr), FadeIn(p2_sub),
            Create(spk_zero), Create(pls_zero), FadeIn(p2_spikes),
            Create(horizon_guides),
            GrowArrow(arr_out), FadeIn(arr_out_lbl),
            FadeIn(p3_box), Create(p3_zero), FadeIn(p3_hdr), FadeIn(p3_sub),
            run_time=1.3,
        )
        self.add(ghost_echoes, hit_rings, sliding_window, sliding_pulse_curve, pulse_center_dot, scan_bridge, live_trace_curve, pen_dot)
        self.play(
            FadeIn(sliding_window), Create(sliding_pulse_curve), FadeIn(pulse_center_dot),
            FadeIn(scan_bridge), FadeIn(pen_dot),
            run_time=0.7,
        )

        # Slide the source pulse smoothly from the top of the reflectivity series to the bottom!
        driver.add_updater(update_sliding_convolution)
        self.play(slide_tracker.animate.set_value(1.0), run_time=6.2, rate_func=linear)
        driver.remove_updater(update_sliding_convolution)
        update_sliding_convolution(driver)

        self.play(
            FadeOut(sliding_window), FadeOut(sliding_pulse_curve), FadeOut(pulse_center_dot),
            FadeOut(scan_bridge), FadeOut(pen_dot),
            run_time=0.6,
        )

        summary = self._fit_text(
            "Big Picture: Sliding the Source Pulse down Reflectivity draws the Trace — and De-blurring reverses it!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0, -3.38, 0])
        self.play(FadeIn(summary), run_time=0.8)
        self.wait(3.0)

    # -------------------------------------------------------------------------
    # ACT 5: Two Things Are Missing (Reflectivity & Source) + The Well Location
    # -------------------------------------------------------------------------
    def act_5_two_missing_pieces_and_well_location(self):
        title = self._fit_text(
            "5. What Is Missing in Real Data? Two Unknowns — And One Clue!", 27, BLUE_B
        ).to_edge(UP, buff=0.20)

        # --- Top Row: Recorded Trace = Reflectivity (Missing #1) * Source (Missing #2) ---
        row_y = 1.86
        card_h = 1.56

        # Known Card: Recorded Trace
        k_cx, k_w = -4.32, 3.45
        k_box = RoundedRectangle(
            width=k_w, height=card_h, corner_radius=0.10,
            fill_color="#101826", fill_opacity=0.95, stroke_color=YELLOW_C, stroke_width=2.0,
        ).move_to([k_cx, row_y, 0])
        k_tag = self._fit_text("KNOWN (MEASURED)", 12, YELLOW_C).move_to([k_cx, row_y + 0.52, 0])
        k_title = self._fit_text("Recorded Trace", 20, WHITE, max_width=3.1).move_to([k_cx, row_y + 0.14, 0])
        # Mini horizontal wiggle preview
        ts_mini = np.linspace(0.0, 1.0, 140)
        ys_mini = (row_y - 0.36) + (self.model.composite_trace[::2][:140] / (float(np.max(np.abs(self.model.composite_trace))) + 1e-12)) * 0.24
        xs_mini = np.linspace(k_cx - 1.30, k_cx + 1.30, len(ys_mini))
        k_wiggle = VMobject(stroke_color=YELLOW_C, stroke_width=2.2).set_points_as_corners(
            np.column_stack([xs_mini, ys_mini, np.zeros_like(xs_mini)])
        )
        known_card = VGroup(k_box, k_tag, k_title, k_wiggle)

        eq_sign = self._fit_text("=", 30, WHITE).move_to([-2.26, row_y, 0])

        # Missing #1 Card: Reflectivity
        m1_cx, m1_w = -0.05, 3.65
        m1_box = RoundedRectangle(
            width=m1_w, height=card_h, corner_radius=0.10,
            fill_color="#171219", fill_opacity=0.96, stroke_color=RED_B, stroke_width=2.2,
        ).move_to([m1_cx, row_y, 0])
        m1_tag = self._fit_text("MISSING #1  (UNKNOWN ?)", 12, RED_B).move_to([m1_cx, row_y + 0.52, 0])
        m1_title = self._fit_text("1. Reflectivity", 21, TEAL_A, max_width=3.3).move_to([m1_cx, row_y + 0.10, 0])
        m1_desc = self._fit_text("Hidden underground layer spikes", 13, GREY_A, max_width=3.3).move_to([m1_cx, row_y - 0.36, 0])
        missing1_card = VGroup(m1_box, m1_tag, m1_title, m1_desc)

        conv_sign = self._fit_text("*", 30, WHITE).move_to([2.12, row_y, 0])

        # Missing #2 Card: Source Pulse
        m2_cx, m2_w = 4.30, 3.65
        m2_box = RoundedRectangle(
            width=m2_w, height=card_h, corner_radius=0.10,
            fill_color="#171219", fill_opacity=0.96, stroke_color=RED_B, stroke_width=2.2,
        ).move_to([m2_cx, row_y, 0])
        m2_tag = self._fit_text("MISSING #2  (UNKNOWN ?)", 12, RED_B).move_to([m2_cx, row_y + 0.52, 0])
        m2_title = self._fit_text("2. Source Pulse", 21, ORANGE, max_width=3.3).move_to([m2_cx, row_y + 0.10, 0])
        m2_desc = self._fit_text("Exact sound pulse inside the Earth", 13, GREY_A, max_width=3.3).move_to([m2_cx, row_y - 0.36, 0])
        missing2_card = VGroup(m2_box, m2_tag, m2_title, m2_desc)

        # --- Bottom Section: 2D Survey & The ONE Location Where We Can Derive Reflectivity (The Well!) ---
        sec_left, sec_right = -5.65, 5.65
        sec_top, sec_bot = 0.18, -2.55
        sec_w = sec_right - sec_left
        sec_h = sec_top - sec_bot

        sec_box = Rectangle(
            width=sec_w, height=sec_h,
            fill_color="#0c121d", fill_opacity=0.95,
            stroke_color=GREY_B, stroke_width=1.6,
        ).move_to([0.0, 0.5 * (sec_top + sec_bot), 0])

        sec_hdr = self._fit_text(
            "Seismic Survey Across Miles: Where Can We Find Reflectivity Directly?",
            15, GREY_A, max_width=9.6,
        ).move_to([0.85, sec_top + 0.42, 0])

        n_survey = 26
        well_idx = 6
        xs_tr = np.linspace(sec_left + 0.32, sec_right - 0.32, n_survey)
        dx_tr = xs_tr[1] - xs_tr[0]
        max_tr = float(np.max(np.abs(self.model.composite_trace))) + 1e-12

        survey_traces = VGroup()
        for j, x0 in enumerate(xs_tr):
            u = j / (n_survey - 1)
            shift_samples = int(round((0.04 * np.sin(2.0 * np.pi * u) + 0.025 * u) * self.model.nt))
            tr_col = np.roll(self.model.composite_trace, shift_samples)
            if shift_samples > 0:
                tr_col[:shift_samples] = 0.0
            is_well = (j == well_idx)
            pts = self._vertical_trace_points(
                x0, sec_top - 0.06, sec_bot + 0.06,
                dx_tr * (0.48 if is_well else 0.38), tr_col, max_tr,
            )
            survey_traces.add(
                VMobject(
                    stroke_color=TEAL_B,
                    stroke_width=1.35,
                    stroke_opacity=0.65,
                ).set_points_as_corners(pts)
            )

        # Well rig + borehole at well_idx
        wx = float(xs_tr[well_idx])
        well_line = DashedLine(
            [wx, sec_top, 0], [wx, sec_bot, 0],
            color=YELLOW_C, stroke_width=2.6, dash_length=0.08,
        )
        well_rig = VGroup(
            Polygon(
                [wx - 0.22, sec_top, 0], [wx + 0.22, sec_top, 0],
                [wx + 0.07, sec_top + 0.44, 0], [wx - 0.07, sec_top + 0.44, 0],
                stroke_color=YELLOW_C, stroke_width=2.2, fill_opacity=0.0,
            ),
            Line([wx - 0.14, sec_top + 0.21, 0], [wx + 0.14, sec_top + 0.21, 0], color=YELLOW_C, stroke_width=1.5),
            self._fit_text("WELL LOCATION", 13, YELLOW_C).move_to([wx, sec_top + 0.64, 0]),
        )

        well_callout_bg = RoundedRectangle(
            width=5.45, height=1.18, corner_radius=0.10,
            fill_color="#1B2418", fill_opacity=0.96, stroke_color=YELLOW_C, stroke_width=2.0,
        ).move_to([1.95, -1.18, 0])
        well_callout_txt = VGroup(
            self._fit_text("ONE Location Gives Us Reflectivity!", 18, YELLOW_C, max_width=5.05),
            self._fit_text("At the Well Location, we lower Well Logs into", 14, WHITE, max_width=5.05),
            self._fit_text("the borehole to derive Reflectivity directly!", 14, TEAL_A, max_width=5.05),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09).move_to(well_callout_bg)
        well_arrow = Arrow(
            well_callout_bg.get_left() + LEFT * 0.04,
            [wx + 0.14, -1.18, 0],
            buff=0.05, color=YELLOW_C, stroke_width=3.0,
        )

        takeaway = self._fit_text(
            "Next Step: Go into that Well Location and use Well Logs to derive the Reflectivity Series!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.38, 0])

        # Animate Act 5
        self.play(Write(title), run_time=0.8)
        self.play(FadeIn(known_card), FadeIn(eq_sign), run_time=0.8)
        self.play(
            FadeIn(missing1_card, shift=UP * 0.10),
            FadeIn(conv_sign),
            FadeIn(missing2_card, shift=UP * 0.10),
            run_time=1.2,
        )
        self.wait(2.0)

        self.play(
            FadeIn(sec_box),
            FadeIn(sec_hdr),
            LaggedStart(*(Create(c) for c in survey_traces), lag_ratio=0.025),
            run_time=1.3,
        )
        self.play(
            FadeIn(well_rig, shift=DOWN * 0.10),
            Create(well_line),
            survey_traces[well_idx].animate.set_stroke(color=YELLOW_C, width=2.8, opacity=1.0),
            m1_box.animate.set_stroke(color=TEAL_A, width=2.8),
            run_time=1.1,
        )
        self.play(
            FadeIn(well_callout_bg),
            FadeIn(well_callout_txt),
            GrowArrow(well_arrow),
            FadeIn(takeaway),
            run_time=1.1,
        )
        self.wait(3.0)

