"""General-audience animation: why the source pulse matters & how a Well Tie extracts it.

Story arc (``WellTieSourceExtraction``):
1. **Same Subsurface, Different Sources**: Sends three different sound pulses
   (a sharp pop, a low boom, and a ringing airgun bubble) into the *exact same*
   four-layer Earth, producing three very different surface traces.
2. **Drilling a Well (Ground Truth)**: Lowers a logging tool down a borehole to
   measure rock hardness directly and reveal the true layer-boundary spikes.
3. **Deterministic Extraction (The Well Tie)**: Uses the known well boundaries
   and the recorded surface trace to solve directly for the unknown sound pulse
   via damped least-squares deconvolution, locking the predicted trace onto the
   field recording.
4. **What Is De-blurring? (Extracting Layer Spikes)**: First shows the purpose
   of de-blurring — turning blurry, ringing wiggles into sharp layer spikes —
   then uses the extracted pulse to de-blur a new trace away from the well and
   reveal a hidden thin layer.
5. **The Ultimate Goal (Full Survey Reflectivity Spikes)**: Returns to the big
   multi-trace survey picture from Act 2 and transforms all those blurry traces
   into clean Reflectivity Spikes across the entire underground section.

Render command:
    manim -pql well_tie_source_extraction_sim.py WellTieSourceExtraction
"""

from manim import *
import numpy as np


# =============================================================================
# DETERMINISTIC CONVOLUTION & WELL-TIE WAVELET EXTRACTION ENGINE
# =============================================================================
class WellTieModel:
    """Precomputes 1D earth reflectivity, multi-source traces, and deterministic well tie."""

    def __init__(self, nt: int = 400, dt: float = 0.0025):
        self.nt = nt
        self.dt = dt
        self.t = np.arange(nt) * dt  # 0.0 to 1.0 s two-way time

        # Four geological layers separated by three interfaces (normalized depth / time)
        self.interfaces = [0.26, 0.54, 0.78]
        self.reflections = [-0.32, +0.56, -0.28]
        self.layer_names = ["Soft Shale", "Gas Sand", "Hard Limestone", "Deep Shale"]
        self.layer_colors = ["#23395B", "#6B4E2E", "#1F5E5B", "#2C3545"]
        self.layer_impedances = [2.2, 1.15, 3.6, 2.3]  # Stylized relative rock hardness

        # Build true Earth reflectivity series r(t) & blocked rock-hardness log Z(t)
        self.r = np.zeros(nt, dtype=np.float64)
        self.impedance_log = np.zeros(nt, dtype=np.float64)
        idx_bounds = [0] + [int(round(pos * (nt - 1))) for pos in self.interfaces] + [nt]
        for k in range(4):
            self.impedance_log[idx_bounds[k] : idx_bounds[k + 1]] = self.layer_impedances[k]
        for pos, amp in zip(self.interfaces, self.reflections):
            idx = int(round(pos * (nt - 1)))
            self.r[idx] = amp

        # Add subtle realistic texture to the logged rock hardness curve
        fine_ripple = 0.04 * np.sin(52.0 * np.pi * self.t) + 0.025 * np.cos(95.0 * np.pi * self.t)
        self.impedance_log_raw = np.convolve(self.impedance_log, np.ones(5) / 5.0, mode="same") + fine_ripple

        # Wavelet lag axis: -0.08 s to +0.16 s (nw = 97 samples)
        self.zero_lag = 32
        self.nw = 97
        self.tau = (np.arange(self.nw) - self.zero_lag) * dt

        # Three distinct source pulses for Act 1
        self.pulse_sharp = self._ricker(self.tau, f0=28.0)
        self.pulse_boom = self._ricker(self.tau, f0=9.5)
        self.pulse_ringing = self._ringing_bubble(self.tau)

        # Convolve each source pulse with the EXACT SAME Earth reflectivity r(t)
        self.R_mat = self._build_convolution_matrix(self.r)
        self.trace_sharp = self.R_mat @ self.pulse_sharp
        self.trace_boom = self.R_mat @ self.pulse_boom
        self.trace_ringing = self.R_mat @ self.pulse_ringing

        # Act 2 & 3 "Mystery Survey Source": realistic delayed, ringing airgun pulse
        self.true_mystery_pulse = self.pulse_ringing.copy()
        rng = np.random.default_rng(7)
        self.recorded_trace = self.R_mat @ self.true_mystery_pulse + 0.008 * rng.standard_normal(nt)

        # Initial naive guess pulse (a simple centered pop) vs. Deterministic Well-Tie Extraction
        self.guess_pulse = 0.75 * self._ricker(self.tau, f0=18.0)
        self.extracted_pulse = self.extract_wavelet_deterministic(self.recorded_trace, ridge=1e-2)

        self.predicted_from_guess = self.R_mat @ self.guess_pulse
        self.predicted_from_extracted = self.R_mat @ self.extracted_pulse

        # Act 4: New location AWAY from the well (includes a thin reservoir layer!)
        self.away_interfaces = [0.22, 0.30, 0.58, 0.80]
        self.away_reflections = [-0.34, +0.36, +0.52, -0.30]
        self.away_layer_names = ["Soft Shale", "Thin Gas", "Mid Shale", "Hard Lime", "Deep Shale"]
        self.away_layer_colors = ["#23395B", "#7A542E", "#2B4162", "#1F5E5B", "#2C3545"]
        self.r_away = np.zeros(nt, dtype=np.float64)
        for pos, amp in zip(self.away_interfaces, self.away_reflections):
            self.r_away[int(round(pos * (nt - 1)))] = amp

        W_true = self._build_wavelet_matrix(self.true_mystery_pulse)
        self.trace_away = W_true @ self.r_away + 0.006 * rng.standard_normal(nt)

        # De-blurring filter ("Anti-Pulse") & recovered layer spikes using ONLY extracted_pulse
        self.deblur_filter = self._compute_spiking_filter(self.extracted_pulse, ridge=2e-2)
        W_ext = self._build_wavelet_matrix(self.extracted_pulse)
        self.r_wiener_away, self.r_spikes_away = self._deblur_sparse_spikes(W_ext, self.trace_away)

    @staticmethod
    def _ricker(tau: np.ndarray, f0: float) -> np.ndarray:
        arg = (np.pi * f0 * tau) ** 2
        w = (1.0 - 2.0 * arg) * np.exp(-arg)
        return w / (np.max(np.abs(w)) + 1e-12)

    @staticmethod
    def _ringing_bubble(tau: np.ndarray) -> np.ndarray:
        """Causal-looking shifted pulse followed by a decaying bubble reverberation."""
        t_shift = tau - 0.014
        primary = (1.0 - 2.0 * (np.pi * 22.0 * t_shift) ** 2) * np.exp(-((np.pi * 22.0 * t_shift) ** 2))
        tail_env = np.where(t_shift > 0.0, np.exp(-t_shift / 0.052), 0.0)
        bubble = -0.58 * np.sin(2.0 * np.pi * 19.0 * np.maximum(t_shift, 0.0)) * tail_env
        w = primary + bubble
        # Smoothly taper endpoints to zero
        taper = np.hanning(len(tau))
        w = w * np.sqrt(taper)
        return w / (np.max(np.abs(w)) + 1e-12)

    def _build_convolution_matrix(self, reflectivity: np.ndarray) -> np.ndarray:
        """Toeplitz convolution matrix R_mat so that trace = R_mat @ wavelet."""
        mat = np.zeros((self.nt, self.nw), dtype=np.float64)
        for col_idx in range(self.nw):
            shift = col_idx - self.zero_lag
            if shift >= 0:
                mat[shift:, col_idx] = reflectivity[: self.nt - shift]
            else:
                mat[: self.nt + shift, col_idx] = reflectivity[-shift:]
        return mat

    def extract_wavelet_deterministic(self, recorded_trace: np.ndarray, ridge: float = 1e-2) -> np.ndarray:
        """Industry well-tie deterministic wavelet extraction: (R^T R + lambda I)^(-1) R^T d."""
        lhs = self.R_mat.T @ self.R_mat + ridge * np.eye(self.nw)
        rhs = self.R_mat.T @ recorded_trace
        return np.linalg.solve(lhs, rhs)

    def _build_wavelet_matrix(self, wavelet: np.ndarray) -> np.ndarray:
        """Toeplitz wavelet matrix W (nt x nt) so that trace = W @ reflectivity."""
        W = np.zeros((self.nt, self.nt), dtype=np.float64)
        for j in range(self.nt):
            for k in range(self.nw):
                row = j + (k - self.zero_lag)
                if 0 <= row < self.nt:
                    W[row, j] = wavelet[k]
        return W

    def _compute_spiking_filter(self, wavelet: np.ndarray, ridge: float = 2e-2) -> np.ndarray:
        """Wiener spiking ('anti-pulse') filter f such that wavelet * f approximates a sharp spike."""
        n_f = self.nw
        conv_len = self.nw + n_f - 1
        C = np.zeros((conv_len, n_f), dtype=np.float64)
        for col in range(n_f):
            C[col : col + self.nw, col] = wavelet
        spike = np.zeros(conv_len, dtype=np.float64)
        spike[self.zero_lag + n_f // 2] = 1.0
        flt = np.linalg.solve(C.T @ C + ridge * np.eye(n_f), C.T @ spike)
        return flt / (np.max(np.abs(flt)) + 1e-12)

    def _deblur_sparse_spikes(self, W: np.ndarray, trace: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Recover band-limited Wiener de-blurred trace and sparse layer spikes via IRLS."""
        wt_w = W.T @ W
        wt_d = W.T @ trace
        r_wiener = np.linalg.solve(wt_w + 0.08 * np.eye(self.nt), wt_d)

        r_est = r_wiener.copy()
        for _ in range(6):
            weights = 1.0 / (np.abs(r_est) + 0.012)
            r_est = np.linalg.solve(wt_w + 0.010 * np.diag(weights), wt_d)
        # Clean tiny numerical background below 12% of peak for crisp visual spike display
        cutoff = 0.12 * np.max(np.abs(r_est))
        r_clean = np.where(np.abs(r_est) >= cutoff, r_est, 0.0)
        return r_wiener, r_clean


# =============================================================================
# MAIN MANIM SCENE
# =============================================================================
class WellTieSourceExtraction(Scene):
    """Plain-language animation of source signatures and deterministic Well-Tie extraction."""

    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.model = WellTieModel()

        self.act_1_same_earth_different_sources()
        self._clear_stage()

        self.act_2_drill_well_for_ground_truth()
        self._clear_stage()

        self.act_3_deterministic_well_tie()
        self._clear_stage()

        self.act_4_deblurring_to_layer_spikes()
        self._clear_stage()

        self.act_5_full_survey_reflectivity_goal()

    # -------------------------------------------------------------------------
    # Shared visual helpers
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

    def _build_earth_column(self, x_center: float, width: float, y_top: float, y_bot: float, show_spikes: bool = True):
        """Layered subsurface block with optional boundary reflection spikes."""
        col_h = y_top - y_bot
        edges = [0.0, *self.model.interfaces, 1.0]
        layers = VGroup()
        labels = VGroup()
        layer_w = width * (0.58 if show_spikes else 1.0)
        layer_x = x_center - (width - layer_w) / 2 if show_spikes else x_center

        for k in range(4):
            z0, z1 = edges[k], edges[k + 1]
            h = (z1 - z0) * col_h
            ym = y_top - 0.5 * (z0 + z1) * col_h
            rect = Rectangle(
                width=layer_w, height=h,
                fill_color=self.model.layer_colors[k], fill_opacity=0.95,
                stroke_color=GREY_B, stroke_width=1.0,
            ).move_to([layer_x, ym, 0])
            layers.add(rect)
            lbl = self._fit_text(self.model.layer_names[k], 14, GREY_A, max_width=layer_w - 0.16)
            lbl.move_to([layer_x, ym, 0])
            labels.add(lbl)

        outer = Rectangle(
            width=width, height=col_h,
            fill_opacity=0.0, stroke_color=GREY_B, stroke_width=1.6,
        ).move_to([x_center, 0.5 * (y_top + y_bot), 0])

        group = VGroup(layers, labels, outer)
        if show_spikes:
            spike_x0 = x_center + width * 0.21
            spike_half_w = width * 0.18
            axis_line = Line([spike_x0, y_top, 0], [spike_x0, y_bot, 0], stroke_color=GREY_C, stroke_width=1.2)
            spikes = VGroup(axis_line)
            for pos, amp in zip(self.model.interfaces, self.model.reflections):
                sy = y_top - pos * col_h
                dx = (amp / 0.6) * spike_half_w
                col = TEAL_A if amp > 0 else ORANGE
                stem = Line([spike_x0, sy, 0], [spike_x0 + dx, sy, 0], stroke_color=col, stroke_width=3.2)
                tip = Dot([spike_x0 + dx, sy, 0], radius=0.045, color=col)
                spikes.add(stem, tip)
            group.add(spikes)

        return group

    def _make_pulse_preview_card(self, x_center: float, y_center: float, width: float, height: float,
                                 title_str: str, pulse: np.ndarray, color):
        """Compact box showing the input sound pulse shape above a trace column."""
        box = RoundedRectangle(
            width=width, height=height, corner_radius=0.08,
            fill_color="#121926", fill_opacity=0.95,
            stroke_color=color, stroke_width=1.5,
        ).move_to([x_center, y_center, 0])
        hdr = self._fit_text(title_str, 15, color, max_width=width - 0.16)
        hdr.next_to(box, UP, buff=0.06)

        baseline = Line(
            [x_center - width * 0.43, y_center - 0.04, 0],
            [x_center + width * 0.43, y_center - 0.04, 0],
            stroke_color=GREY_D, stroke_width=1.0,
        )
        xs = np.linspace(x_center - width * 0.43, x_center + width * 0.43, len(pulse))
        ys = (y_center - 0.04) + pulse * (height * 0.36)
        curve = VMobject(stroke_color=color, stroke_width=2.6)
        curve.set_points_as_corners(np.column_stack([xs, ys, np.zeros_like(xs)]))
        return VGroup(box, baseline, curve, hdr)

    @staticmethod
    def _vertical_trace_points(x_center: float, y_top: float, y_bot: float, max_half_w: float,
                               trace: np.ndarray, max_amp: float, frac: float = 1.0) -> np.ndarray:
        n_total = len(trace)
        n_vis = max(2, int(round(np.clip(frac, 0.0, 1.0) * n_total)))
        ys = y_top - np.linspace(0.0, 1.0, n_total)[:n_vis] * (y_top - y_bot)
        xs = x_center + np.clip(trace[:n_vis] / max_amp, -1.0, 1.0) * max_half_w
        return np.column_stack([xs, ys, np.zeros(n_vis)])

    # -------------------------------------------------------------------------
    # ACT 1: Different Sources -> Different Traces for the Same Subsurface
    # -------------------------------------------------------------------------
    def act_1_same_earth_different_sources(self):
        title = self._fit_text(
            "1. Same Underground Rock — Different Sound Pulses", 28, BLUE_B
        ).to_edge(UP, buff=0.22)
        subtitle = self._fit_text(
            "Each rock boundary echoes back a copy of whatever sound pulse we send in.",
            18, GREY_B,
        ).next_to(title, DOWN, buff=0.10)

        y_top, y_bot = 1.18, -2.55
        col_h = y_top - y_bot

        # Left column: Fixed Earth + 3 boundary spikes
        earth_x, earth_w = -5.05, 2.30
        earth_col = self._build_earth_column(earth_x, earth_w, y_top, y_bot, show_spikes=True)
        earth_hdr = self._fit_text("FIXED UNDERGROUND", 15, TEAL_A, max_width=2.35).move_to([earth_x, 2.24, 0])
        earth_sub = self._fit_text("4 Layers | 3 Spikes", 13, GREY_B, max_width=2.35).move_to([earth_x, 1.94, 0])

        # Three side-by-side source + trace columns
        specs = [
            (-1.72, "Source A: Sharp Pop", self.model.pulse_sharp, self.model.trace_sharp, BLUE_B, "3 crisp, separate echoes"),
            (1.42, "Source B: Low Boom", self.model.pulse_boom, self.model.trace_boom, ORANGE, "Wide, blurry echoes"),
            (4.56, "Source C: Ringing Bubble", self.model.pulse_ringing, self.model.trace_ringing, YELLOW_C, "Ringing looks like extra layers!"),
        ]
        max_amp = max(
            float(np.max(np.abs(self.model.trace_sharp))),
            float(np.max(np.abs(self.model.trace_boom))),
            float(np.max(np.abs(self.model.trace_ringing))),
        )

        pulse_cards = VGroup()
        trace_frames = VGroup()
        trace_curves = VGroup()
        captions = VGroup()
        guide_lines = VGroup()

        for z_int in self.model.interfaces:
            gy = y_top - z_int * col_h
            guide_lines.add(DashedLine(
                [earth_x + earth_w / 2, gy, 0], [5.64, gy, 0],
                color=GREY_C, stroke_width=1.0, stroke_opacity=0.30, dash_length=0.08,
            ))

        trace_w = 2.12
        for x_col, p_title, pulse, tr_data, col, note_str in specs:
            pulse_cards.add(self._make_pulse_preview_card(x_col, 1.88, trace_w, 0.68, p_title, pulse, col))
            t_box = Rectangle(
                width=trace_w, height=col_h,
                fill_color="#0e1420", fill_opacity=0.85,
                stroke_color=GREY_B, stroke_width=1.4,
            ).move_to([x_col, 0.5 * (y_top + y_bot), 0])
            zero_line = Line([x_col, y_top, 0], [x_col, y_bot, 0], stroke_color=GREY_D, stroke_width=1.0)
            trace_frames.add(VGroup(t_box, zero_line))

            curve = VMobject(stroke_color=col, stroke_width=2.6)
            curve.set_points_as_corners(
                self._vertical_trace_points(x_col, y_top, y_bot, trace_w * 0.42, tr_data, max_amp, frac=0.01)
            )
            trace_curves.add(curve)

            cap = self._fit_text(note_str, 14, col, max_width=trace_w + 0.35).move_to([x_col, y_bot - 0.28, 0])
            captions.add(cap)

        time_arrow = Arrow([-3.32, y_top - 0.08, 0], [-3.32, y_top - 0.85, 0], buff=0, color=GREY_B, stroke_width=2.0, max_tip_length_to_length_ratio=0.22)
        time_txt = self._fit_text("Time", 13, GREY_B).rotate(PI / 2).next_to(time_arrow, LEFT, buff=0.06)
        time_lbl = VGroup(time_arrow, time_txt)

        # Sweeping wave-front bar descending through the Earth column
        progress = ValueTracker(0.01)
        scan_line = Line(
            [earth_x - earth_w / 2, y_top, 0], [5.64, y_top, 0],
            stroke_color=WHITE, stroke_width=1.6, stroke_opacity=0.65,
        )

        driver = VectorizedPoint()
        self.add(driver)

        def update_act1(_mob):
            frac = progress.get_value()
            cur_y = y_top - frac * col_h
            scan_line.put_start_and_end_on([earth_x - earth_w / 2, cur_y, 0], [5.64, cur_y, 0])
            for idx, (x_col, _, _, tr_data, _, _) in enumerate(specs):
                pts = self._vertical_trace_points(x_col, y_top, y_bot, trace_w * 0.42, tr_data, max_amp, frac=frac)
                trace_curves[idx].set_points_as_corners(pts)

        update_act1(driver)

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(earth_col), FadeIn(earth_hdr), FadeIn(earth_sub),
            Create(guide_lines), FadeIn(time_lbl),
            FadeIn(pulse_cards), FadeIn(trace_frames),
            run_time=1.1,
        )
        self.add(scan_line, trace_curves)

        driver.add_updater(update_act1)
        self.play(progress.animate.set_value(1.0), run_time=4.4, rate_func=linear)
        driver.remove_updater(update_act1)
        self.play(FadeOut(scan_line), LaggedStart(*(FadeIn(c, shift=UP * 0.08) for c in captions), lag_ratio=0.18), run_time=0.9)

        takeaway = self._fit_text(
            "Puzzle: In the field we ONLY see the trace — is a wiggle a real rock layer, or just a ringing source?",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0, -3.42, 0])
        self.play(FadeIn(takeaway), run_time=0.8)
        self.wait(2.6)

    # -------------------------------------------------------------------------
    # ACT 2: Why One Well + Drilling That Well for Ground Truth
    # -------------------------------------------------------------------------
    def act_2_drill_well_for_ground_truth(self):
        # =====================================================================
        # PART A: THOUSANDS OF TRACES, BUT WE CAN ONLY AFFORD ONE WELL
        # =====================================================================
        why_title = self._fit_text(
            "2. Why Well Ties? Thousands of Traces — Only One Well", 28, BLUE_B
        ).to_edge(UP, buff=0.22)
        why_sub = self._fit_text(
            "A seismic survey records thousands of blurry traces across miles, and we cannot drill thousands of wells!",
            17, GREY_B, max_width=12.5,
        ).next_to(why_title, DOWN, buff=0.10)

        sec_left, sec_right = -5.65, 5.65
        sec_top, sec_bot = 0.78, -2.22
        sec_w = sec_right - sec_left
        sec_h = sec_top - sec_bot

        sec_box = Rectangle(
            width=sec_w, height=sec_h,
            fill_color="#0c121d", fill_opacity=0.95,
            stroke_color=GREY_B, stroke_width=1.6,
        ).move_to([0.0, 0.5 * (sec_top + sec_bot), 0])
        sec_hdr = self._fit_text(
            "Full Seismic Survey: 1,000s of Traces Across Miles (Blurred by the Same Source)",
            14, TEAL_A, max_width=8.6,
        ).move_to([1.35, sec_top + 0.88, 0])

        # Build 26 laterally continuous blurry survey traces across the panel
        n_survey = 26
        well_idx = 5
        xs_tr = np.linspace(sec_left + 0.32, sec_right - 0.32, n_survey)
        dx_tr = xs_tr[1] - xs_tr[0]
        W_myst = self.model._build_wavelet_matrix(self.model.true_mystery_pulse)

        many_traces = VGroup()
        no_well_marks = VGroup()
        for j, x0 in enumerate(xs_tr):
            u = j / (n_survey - 1)
            # Gently dipping horizons across the 2D line
            dip = 0.045 * np.sin(2.0 * np.pi * u) + 0.03 * u
            r_col = np.zeros(self.model.nt, dtype=np.float64)
            for pos, amp in zip(self.model.interfaces, self.model.reflections):
                idx = int(np.clip(round((pos + dip) * (self.model.nt - 1)), 2, self.model.nt - 3))
                r_col[idx] = amp
            tr_col = W_myst @ r_col
            tr_max = float(np.max(np.abs(tr_col))) + 1e-12
            is_well_tr = (j == well_idx)
            pts = self._vertical_trace_points(
                x0, sec_top - 0.06, sec_bot + 0.06,
                dx_tr * (0.48 if is_well_tr else 0.40),
                tr_col, tr_max, frac=1.0,
            )
            curve = VMobject(
                stroke_color=YELLOW_C if is_well_tr else TEAL_B,
                stroke_width=2.6 if is_well_tr else 1.25,
                stroke_opacity=1.0 if is_well_tr else 0.65,
            ).set_points_as_corners(pts)
            many_traces.add(curve)

            if not is_well_tr and j % 2 == 1:
                mark = self._fit_text("x", 14, RED_B).move_to([x0, sec_top + 0.20, 0])
                no_well_marks.add(mark)

        # Single Well Rig & glowing borehole line standing directly on top of trace #well_idx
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
        no_wells_lbl = self._fit_text(
            "x  No wells at the other 99.9% of traces (drilling thousands of wells is impossible!)",
            15, RED_B, max_width=8.0,
        ).move_to([1.55, sec_top + 0.62, 0])

        why_banner = self._fit_text(
            "Why Well Ties Matter: Tie ONE well to find the Sound Pulse — then derive the layers on all 1,000s of traces!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.05, 0])
        why_box = SurroundingRectangle(why_banner, color=YELLOW_C, buff=0.14, corner_radius=0.08, stroke_width=1.4)

        self.play(Write(why_title), FadeIn(why_sub), run_time=0.9)
        self.play(
            FadeIn(sec_box), FadeIn(sec_hdr),
            LaggedStart(*(Create(c) for c in many_traces), lag_ratio=0.025),
            run_time=1.4,
        )
        self.play(
            LaggedStart(*(FadeIn(m, shift=DOWN * 0.06) for m in no_well_marks), lag_ratio=0.04),
            FadeIn(no_wells_lbl),
            run_time=1.0,
        )
        self.play(
            FadeIn(one_rig, shift=DOWN * 0.08),
            Create(one_well_line),
            FadeIn(why_banner),
            Create(why_box),
            run_time=1.1,
        )
        self.wait(2.6)

        # Transition from the wide survey view into logging that ONE well in detail
        part_a_well_mobs = [
            why_sub, sec_box, sec_hdr, many_traces,
            no_well_marks, no_wells_lbl, one_rig, one_well_line,
            why_banner, why_box,
        ]
        title = self._fit_text(
            "2. Zooming Into That One Well: Measuring the True Rock Layers", 27, BLUE_B
        ).to_edge(UP, buff=0.22)
        subtitle = self._fit_text(
            "Lowering sensors down our single borehole measures rock hardness directly — no guesswork!",
            18, GREY_B,
        ).next_to(title, DOWN, buff=0.10)

        self.play(
            ReplacementTransform(why_title, title),
            *[FadeOut(m) for m in part_a_well_mobs],
            FadeIn(subtitle),
            run_time=0.85,
        )

        # =====================================================================
        # PART B: LOGGING THAT ONE WELL FOR GROUND TRUTH
        # =====================================================================
        y_top, y_bot = 1.32, -2.55
        col_h = y_top - y_bot

        # 1. Left column: Earth + Borehole + Logging Tool
        well_x, earth_w = -5.05, 2.15
        earth_col = self._build_earth_column(well_x, earth_w, y_top, y_bot, show_spikes=False)
        borehole = Rectangle(
            width=0.22, height=col_h,
            fill_color="#070a10", fill_opacity=0.92,
            stroke_color=GREY_B, stroke_width=1.0,
        ).move_to([well_x, 0.5 * (y_top + y_bot), 0])

        # Simple derrick / rig icon above the borehole
        rig = VGroup(
            Polygon(
                [well_x - 0.26, y_top, 0], [well_x + 0.26, y_top, 0],
                [well_x + 0.08, y_top + 0.48, 0], [well_x - 0.08, y_top + 0.48, 0],
                stroke_color=GREY_A, stroke_width=1.8, fill_opacity=0.0,
            ),
            Line([well_x - 0.18, y_top + 0.22, 0], [well_x + 0.18, y_top + 0.22, 0], color=GREY_A, stroke_width=1.4),
            self._fit_text("Well Rig", 14, YELLOW_C).move_to([well_x, y_top + 0.68, 0]),
        )

        # 2. Second column: Measured Rock Hardness & True Boundary Spikes
        log_x, log_w = -2.35, 2.25
        log_box = Rectangle(
            width=log_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.9,
            stroke_color=TEAL_B, stroke_width=1.5,
        ).move_to([log_x, 0.5 * (y_top + y_bot), 0])
        log_hdr = self._fit_text("Well Log: True Boundaries", 16, TEAL_A, max_width=2.5).move_to([log_x, y_top + 0.45, 0])
        log_sub = self._fit_text("Rock Hardness & Echo Spikes", 13, GREY_B, max_width=2.5).move_to([log_x, y_top + 0.18, 0])

        # 3. Third column: Surface Seismic Trace recorded right at the well
        rec_x, rec_w = 0.45, 2.15
        rec_box = Rectangle(
            width=rec_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.9,
            stroke_color=YELLOW_C, stroke_width=1.5,
        ).move_to([rec_x, 0.5 * (y_top + y_bot), 0])
        rec_zero = Line([rec_x, y_top, 0], [rec_x, y_bot, 0], stroke_color=GREY_D, stroke_width=1.0)
        rec_hdr = self._fit_text("Surface Trace at Well", 16, YELLOW_C, max_width=2.4).move_to([rec_x, y_top + 0.45, 0])
        rec_sub = self._fit_text("(Contains unknown ringing)", 13, GREY_B, max_width=2.4).move_to([rec_x, y_top + 0.18, 0])

        rec_max = float(np.max(np.abs(self.model.recorded_trace)))
        rec_curve = VMobject(stroke_color=YELLOW_C, stroke_width=2.5)
        rec_curve.set_points_as_corners(
            self._vertical_trace_points(rec_x, y_top, y_bot, rec_w * 0.42, self.model.recorded_trace, rec_max, frac=1.0)
        )

        # 4. Right plain-language explanation card
        card_items = VGroup(
            self._fit_text("How the Well Solves the Puzzle", 19, WHITE, max_width=4.0),
            self._fit_text("Every seismic trace combines two things:", 15, GREY_A, max_width=4.0),
            VGroup(
                self._fit_text("Surface Trace", 16, YELLOW_C),
                self._fit_text("=", 16, WHITE),
                self._fit_text("Pulse (?)", 16, RED_B),
                self._fit_text("*", 18, WHITE),
                self._fit_text("Boundaries", 16, TEAL_A),
            ).arrange(RIGHT, buff=0.10).scale_to_fit_width(3.95),
            Line(LEFT * 1.9, RIGHT * 1.9, stroke_color=GREY_D, stroke_width=1.0),
            self._fit_text("[Known] Surface Trace: recorded at top", 15, YELLOW_C, max_width=3.95),
            self._fit_text("[Known] True Boundaries: logged in well", 15, TEAL_A, max_width=3.95),
            self._fit_text("Result: Only ONE unknown left — the Pulse!", 15, RED_B, max_width=3.95),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([4.15, -0.55, 0])
        card_box = RoundedRectangle(
            width=4.35, height=card_items.height + 0.48, corner_radius=0.10,
            fill_color="#121926", fill_opacity=0.95, stroke_color=GREY_B, stroke_width=1.4,
        ).move_to(card_items)

        # Dynamic logging tool + hardness curve + revealed spikes
        depth_tracker = ValueTracker(0.02)
        cable = Line([well_x, y_top + 0.25, 0], [well_x, y_top - 0.02 * col_h, 0], stroke_color=GREY_A, stroke_width=2.2)
        sonde = RoundedRectangle(
            width=0.15, height=0.34, corner_radius=0.05,
            fill_color=YELLOW_C, fill_opacity=1.0, stroke_color=WHITE, stroke_width=1.3,
        ).move_to([well_x, y_top - 0.02 * col_h, 0])

        imp_curve = VMobject(stroke_color=TEAL_B, stroke_width=2.2)
        spike_stems = VGroup()
        for pos, amp in zip(self.model.interfaces, self.model.reflections):
            sy = y_top - pos * col_h
            dx = (amp / 0.6) * (log_w * 0.28)
            col = TEAL_A if amp > 0 else ORANGE
            stem = Line([log_x + 0.30, sy, 0], [log_x + 0.30 + dx, sy, 0], stroke_color=col, stroke_width=3.6)
            dot = Dot([log_x + 0.30 + dx, sy, 0], radius=0.05, color=col)
            spike_stems.add(VGroup(stem, dot).set_opacity(0.0))

        driver = VectorizedPoint()
        self.add(driver)

        def update_logging(_mob):
            d = depth_tracker.get_value()
            tool_y = y_top - d * col_h
            cable.put_start_and_end_on([well_x, y_top + 0.25, 0], [well_x, tool_y, 0])
            sonde.move_to([well_x, tool_y, 0])

            n_vis = max(2, int(round(d * self.model.nt)))
            ys = y_top - self.model.t[:n_vis] * col_h
            z_vals = self.model.impedance_log_raw[:n_vis]
            xs = (log_x - log_w * 0.40) + ((z_vals - 0.8) / 3.2) * (log_w * 0.42)
            imp_curve.set_points_as_corners(np.column_stack([xs, ys, np.zeros(n_vis)]))

            for idx, pos in enumerate(self.model.interfaces):
                spike_stems[idx].set_opacity(1.0 if d >= pos else 0.0)

        update_logging(driver)

        self.play(
            FadeIn(earth_col), FadeIn(borehole), FadeIn(rig),
            FadeIn(log_box), FadeIn(log_hdr), FadeIn(log_sub),
            FadeIn(rec_box), FadeIn(rec_zero), FadeIn(rec_hdr), FadeIn(rec_sub), Create(rec_curve),
            FadeIn(card_box), FadeIn(card_items[:4]),
            run_time=1.2,
        )
        self.add(cable, sonde, imp_curve, spike_stems)

        driver.add_updater(update_logging)
        self.play(depth_tracker.animate.set_value(1.0), run_time=4.0, rate_func=linear)
        driver.remove_updater(update_logging)

        self.play(LaggedStart(*(FadeIn(item, shift=RIGHT * 0.1) for item in card_items[4:]), lag_ratio=0.25), run_time=1.3)

        takeaway = self._fit_text(
            "Next: Match the Well Boundaries to the Surface Trace to extract the exact Sound Pulse ('Well Tie').",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0, -3.38, 0])
        self.play(FadeIn(takeaway), run_time=0.8)
        self.wait(2.4)

    # -------------------------------------------------------------------------
    # ACT 3: Deterministic Extraction (The Well Tie)
    # -------------------------------------------------------------------------
    def act_3_deterministic_well_tie(self):
        title = self._fit_text(
            "3. Deterministic Extraction (Well Tie): Finding the True Pulse", 27, BLUE_B
        ).to_edge(UP, buff=0.22)

        formula = MathTex(
            r"\text{Known Well Boundaries} \;+\; \text{Surface Trace}"
            r"\;\;\longrightarrow\;\; \text{Solve Directly for Sound Pulse}",
            font_size=26, color=GREY_A,
        ).next_to(title, DOWN, buff=0.12)
        if formula.width > 12.2:
            formula.scale_to_fit_width(12.2)

        y_top, y_bot = 1.65, -2.25
        col_h = y_top - y_bot

        # Panel 1 (Left): Known Well Boundaries r(t)
        p1_x, p1_w = -4.75, 2.35
        p1_box = Rectangle(
            width=p1_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.9,
            stroke_color=TEAL_B, stroke_width=1.5,
        ).move_to([p1_x, 0.5 * (y_top + y_bot), 0])
        p1_hdr = self._fit_text("1. Well Boundaries", 17, TEAL_A, max_width=2.5).move_to([p1_x, y_top + 0.44, 0])
        p1_sub = self._fit_text("(Measured in borehole)", 13, GREY_B, max_width=2.5).move_to([p1_x, y_top + 0.18, 0])
        p1_axis = Line([p1_x, y_top, 0], [p1_x, y_bot, 0], stroke_color=GREY_D, stroke_width=1.2)
        p1_spikes = VGroup()
        for pos, amp in zip(self.model.interfaces, self.model.reflections):
            sy = y_top - pos * col_h
            dx = (amp / 0.6) * (p1_w * 0.36)
            col = TEAL_A if amp > 0 else ORANGE
            p1_spikes.add(
                Line([p1_x, sy, 0], [p1_x + dx, sy, 0], stroke_color=col, stroke_width=3.6),
                Dot([p1_x + dx, sy, 0], radius=0.05, color=col),
            )

        # Panel 2 (Center): Candidate / Extracted Sound Pulse s(tau)
        p2_x, p2_w, p2_h = -0.85, 3.35, 2.65
        p2_y = 0.05
        p2_box = RoundedRectangle(
            width=p2_w, height=p2_h, corner_radius=0.10,
            fill_color="#121926", fill_opacity=0.95,
            stroke_color=RED_B, stroke_width=1.6,
        ).move_to([p2_x, p2_y, 0])
        p2_hdr = self._fit_text("2. Sound Pulse Shape", 17, RED_B, max_width=3.3).move_to([p2_x, y_top + 0.44, 0])
        p2_sub_guess = self._fit_text("First try: Simple Guess Pulse", 14, ORANGE, max_width=3.3).move_to([p2_x, p2_y + p2_h / 2 + 0.22, 0])
        p2_sub_solved = self._fit_text("Solved: Extracted Pulse from Well Tie!", 14, GREEN_B, max_width=3.4).move_to([p2_x, p2_y + p2_h / 2 + 0.22, 0])

        p2_base = Line(
            [p2_x - p2_w * 0.44, p2_y - 0.12, 0],
            [p2_x + p2_w * 0.44, p2_y - 0.12, 0],
            stroke_color=GREY_D, stroke_width=1.1,
        )
        w_xs = np.linspace(p2_x - p2_w * 0.44, p2_x + p2_w * 0.44, self.model.nw)
        w_scale = p2_h * 0.36 / max(float(np.max(np.abs(self.model.extracted_pulse))), 1.0)

        # Faint true pulse reference (shown after extraction to verify accuracy)
        true_pulse_pts = np.column_stack([w_xs, (p2_y - 0.12) + self.model.true_mystery_pulse * w_scale, np.zeros(self.model.nw)])
        true_pulse_ref = DashedVMobject(
            VMobject(stroke_color=YELLOW_C, stroke_width=2.0).set_points_as_corners(true_pulse_pts),
            num_dashes=28,
        )
        true_ref_lbl = self._fit_text("Dashed gold = true hidden source", 13, YELLOW_C, max_width=3.2).move_to([p2_x, p2_y - p2_h / 2 - 0.24, 0])

        active_pulse_curve = VMobject(stroke_color=ORANGE, stroke_width=3.2)

        # Panel 3 (Right): Well Tie Comparison (Recorded Trace vs. Predicted Synthetic Trace)
        p3_x, p3_w = 3.65, 3.65
        p3_box = Rectangle(
            width=p3_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.9,
            stroke_color=GREY_B, stroke_width=1.5,
        ).move_to([p3_x, 0.5 * (y_top + y_bot), 0])
        p3_hdr = self._fit_text("3. Well Tie Check (Trace Match)", 17, YELLOW_C, max_width=3.7).move_to([p3_x, y_top + 0.44, 0])
        p3_legend = VGroup(
            self._fit_text("Gold: Recorded", 13, YELLOW_C),
            self._fit_text("  |  ", 13, GREY_B),
            self._fit_text("Teal: Pulse * Well", 13, TEAL_A),
        ).arrange(RIGHT, buff=0.06).move_to([p3_x, y_top + 0.18, 0])

        rec_max = max(
            float(np.max(np.abs(self.model.recorded_trace))),
            float(np.max(np.abs(self.model.predicted_from_guess))),
        )
        rec_trace_curve = VMobject(stroke_color=YELLOW_C, stroke_width=2.6)
        rec_trace_curve.set_points_as_corners(
            self._vertical_trace_points(p3_x, y_top, y_bot, p3_w * 0.40, self.model.recorded_trace, rec_max, frac=1.0)
        )
        synth_trace_curve = VMobject(stroke_color=TEAL_A, stroke_width=2.6)

        status_mismatch = self._fit_text("Mismatch: Guess Pulse misses the ringing!", 14, ORANGE, max_width=3.7).move_to([p3_x, y_bot - 0.26, 0])
        status_locked = self._fit_text("Well Tie Locked: 99% Waveform Match!", 14, GREEN_B, max_width=3.7).move_to([p3_x, y_bot - 0.26, 0])

        # Operators between panels
        op_conv = self._fit_text("*", 34, WHITE).move_to([-2.95, 0.05, 0])
        op_arrow = Arrow([-2.68 + 3.60, 0.05, 0], [p3_x - p3_w / 2 - 0.12, 0.05, 0], buff=0.05, color=GREY_A, stroke_width=2.4)

        # Morph tracker: alpha = 0 (naive guess) -> alpha = 1 (deterministically extracted wavelet)
        alpha = ValueTracker(0.0)
        driver = VectorizedPoint()
        self.add(driver)

        def update_tie(_mob):
            a = alpha.get_value()
            cur_pulse = (1.0 - a) * self.model.guess_pulse + a * self.model.extracted_pulse
            cur_synth = (1.0 - a) * self.model.predicted_from_guess + a * self.model.predicted_from_extracted

            w_ys = (p2_y - 0.12) + cur_pulse * w_scale
            active_pulse_curve.set_points_as_corners(np.column_stack([w_xs, w_ys, np.zeros(self.model.nw)]))
            active_pulse_curve.set_color(interpolate_color(ORANGE, GREEN_B, a))

            synth_pts = self._vertical_trace_points(p3_x, y_top, y_bot, p3_w * 0.40, cur_synth, rec_max, frac=1.0)
            synth_trace_curve.set_points_as_corners(synth_pts)

        update_tie(driver)

        self.play(Write(title), FadeIn(formula), run_time=0.9)
        self.play(
            FadeIn(p1_box), FadeIn(p1_hdr), FadeIn(p1_sub), Create(p1_axis), FadeIn(p1_spikes),
            FadeIn(op_conv),
            FadeIn(p2_box), FadeIn(p2_hdr), Create(p2_base), FadeIn(p2_sub_guess), Create(active_pulse_curve),
            GrowArrow(op_arrow),
            FadeIn(p3_box), FadeIn(p3_hdr), FadeIn(p3_legend), Create(rec_trace_curve), Create(synth_trace_curve),
            FadeIn(status_mismatch),
            run_time=1.4,
        )
        self.wait(1.6)

        # Animate the deterministic Well-Tie solve morphing guess -> exact extracted wavelet
        driver.add_updater(update_tie)
        self.play(
            alpha.animate.set_value(1.0),
            ReplacementTransform(p2_sub_guess, p2_sub_solved),
            ReplacementTransform(status_mismatch, status_locked),
            run_time=3.2,
            rate_func=smooth,
        )
        driver.remove_updater(update_tie)
        update_tie(driver)

        self.play(
            Create(true_pulse_ref),
            FadeIn(true_ref_lbl),
            Indicate(p2_box, color=GREEN_B, scale_factor=1.02),
            run_time=1.1,
        )

        final_note = self._fit_text(
            "Takeaway: One well unlocks the true Sound Pulse — now let's use it to DE-BLUR traces!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0, -3.38, 0])
        self.play(FadeIn(final_note), run_time=0.8)
        self.wait(2.4)

    # -------------------------------------------------------------------------
    # ACT 4: What Is De-blurring? (Purpose First, Then Live Spike Extraction)
    # -------------------------------------------------------------------------
    def act_4_deblurring_to_layer_spikes(self):
        # =====================================================================
        # PART A: THE PURPOSE OF DE-BLURRING (Why we want Layer Spikes)
        # =====================================================================
        title_purpose = self._fit_text(
            "4. Purpose of De-blurring: Extracting the Layer Spikes", 28, BLUE_B
        ).to_edge(UP, buff=0.22)
        sub_purpose = self._fit_text(
            "A raw trace is smeared by the sound pulse. De-blurring strips the pulse away to leave pure layer spikes.",
            17, GREY_B, max_width=12.4,
        ).next_to(title_purpose, DOWN, buff=0.10)

        y_top, y_bot = 1.45, -2.35
        col_h = y_top - y_bot
        away_max = float(np.max(np.abs(self.model.trace_away)))

        # Left side: Blurry Recorded Trace + Problem Callouts
        blur_x, blur_w = -3.35, 2.35
        blur_box = Rectangle(
            width=blur_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=YELLOW_C, stroke_width=1.6,
        ).move_to([blur_x, 0.5 * (y_top + y_bot), 0])
        blur_zero = Line([blur_x, y_top, 0], [blur_x, y_bot, 0], stroke_color=GREY_D, stroke_width=1.0)
        blur_hdr = self._fit_text("What We Record: Blurry Wiggles", 17, YELLOW_C, max_width=3.2).move_to([blur_x, y_top + 0.42, 0])
        blur_sub = self._fit_text("(Boundaries + Pulse mixed together)", 13, GREY_B, max_width=3.2).move_to([blur_x, y_top + 0.16, 0])

        blur_curve = VMobject(stroke_color=YELLOW_C, stroke_width=2.7)
        blur_curve.set_points_as_corners(
            self._vertical_trace_points(blur_x, y_top, y_bot, blur_w * 0.41, self.model.trace_away, away_max, frac=1.0)
        )

        # Highlight the two problems on the blurry trace
        thin_y = y_top - 0.26 * col_h
        thin_highlight = RoundedRectangle(
            width=blur_w - 0.16, height=0.66, corner_radius=0.06,
            fill_color=ORANGE, fill_opacity=0.16, stroke_color=ORANGE, stroke_width=1.4,
        ).move_to([blur_x, thin_y, 0])
        thin_lbl = VGroup(
            self._fit_text("2 close boundaries", 14, ORANGE, max_width=2.1),
            self._fit_text("smeared together!", 14, ORANGE, max_width=2.1),
        ).arrange(DOWN, aligned_edge=RIGHT, buff=0.05).next_to(thin_highlight, LEFT, buff=0.16)

        ring_y = y_top - 0.67 * col_h
        ring_highlight = RoundedRectangle(
            width=blur_w - 0.16, height=0.68, corner_radius=0.06,
            fill_color=RED_B, fill_opacity=0.14, stroke_color=RED_B, stroke_width=1.4,
        ).move_to([blur_x, ring_y, 0])
        ring_lbl = VGroup(
            self._fit_text("Bubble ringing looks", 14, RED_B, max_width=2.1),
            self._fit_text("like fake layers!", 14, RED_B, max_width=2.1),
        ).arrange(DOWN, aligned_edge=RIGHT, buff=0.05).next_to(ring_highlight, LEFT, buff=0.16)

        # Center Goal Arrow
        goal_arrow = Arrow([-1.65, -0.35, 0], [1.15, -0.35, 0], buff=0.05, color=TEAL_A, stroke_width=4.0)
        goal_title = self._fit_text("DE-BLURRING", 18, TEAL_A, max_width=2.5).next_to(goal_arrow, UP, buff=0.12)
        goal_sub = self._fit_text("Remove Pulse Blur", 14, GREY_A, max_width=2.5).next_to(goal_arrow, DOWN, buff=0.12)

        # Right side: Desired Layer Spikes
        spk_x, spk_w = 2.85, 2.35
        spk_box = Rectangle(
            width=spk_w, height=col_h,
            fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=TEAL_B, stroke_width=1.6,
        ).move_to([spk_x, 0.5 * (y_top + y_bot), 0])
        spk_zero = Line([spk_x, y_top, 0], [spk_x, y_bot, 0], stroke_color=GREY_D, stroke_width=1.2)
        spk_hdr = self._fit_text("Goal: Pure Layer Spikes", 17, TEAL_A, max_width=3.2).move_to([spk_x, y_top + 0.42, 0])
        spk_sub = self._fit_text("(1 Spike = 1 Real Rock Boundary)", 13, GREEN_B, max_width=3.2).move_to([spk_x, y_top + 0.16, 0])

        goal_spikes = VGroup()
        for pos, amp in zip(self.model.away_interfaces, self.model.away_reflections):
            sy = y_top - pos * col_h
            dx = (amp / 0.6) * (spk_w * 0.38)
            col = TEAL_A if amp > 0 else ORANGE
            goal_spikes.add(
                Line([spk_x, sy, 0], [spk_x + dx, sy, 0], stroke_color=col, stroke_width=3.8),
                Dot([spk_x + dx, sy, 0], radius=0.052, color=col),
            )

        benefit_notes = VGroup(
            self._fit_text("Thin layer top & base", 14, GREEN_B, max_width=2.3),
            self._fit_text("cleanly separated!", 14, GREEN_B, max_width=2.3),
            self._fit_text("Fake ringing gone!", 14, TEAL_A, max_width=2.3),
        )
        benefit_top = VGroup(benefit_notes[0], benefit_notes[1]).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        benefit_top.move_to([5.35, thin_y, 0])
        benefit_bot = benefit_notes[2].move_to([5.35, ring_y, 0])

        purpose_banner = self._fit_text(
            "Purpose of De-blurring: Turn messy echoes into crisp spikes that pinpoint every rock boundary.",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0, -3.35, 0])

        self.play(Write(title_purpose), FadeIn(sub_purpose), run_time=0.9)
        self.play(
            FadeIn(blur_box), FadeIn(blur_zero), FadeIn(blur_hdr), FadeIn(blur_sub), Create(blur_curve),
            run_time=1.0,
        )
        self.play(
            FadeIn(thin_highlight), FadeIn(thin_lbl),
            FadeIn(ring_highlight), FadeIn(ring_lbl),
            run_time=1.0,
        )
        self.play(
            GrowArrow(goal_arrow), FadeIn(goal_title), FadeIn(goal_sub),
            FadeIn(spk_box), FadeIn(spk_zero), FadeIn(spk_hdr), FadeIn(spk_sub),
            LaggedStart(*(FadeIn(mob) for mob in goal_spikes), lag_ratio=0.10),
            FadeIn(benefit_top), FadeIn(benefit_bot),
            FadeIn(purpose_banner),
            run_time=1.5,
        )
        self.wait(2.5)

        # Clear Part A to run the Live De-blurring Pipeline in Part B
        part_a_mobs = [
            sub_purpose, blur_box, blur_zero, blur_hdr, blur_sub, blur_curve,
            thin_highlight, thin_lbl, ring_highlight, ring_lbl,
            goal_arrow, goal_title, goal_sub,
            spk_box, spk_zero, spk_hdr, spk_sub, goal_spikes,
            benefit_top, benefit_bot, purpose_banner,
        ]
        title_how = self._fit_text(
            "4. How De-blurring Works: Using Our Extracted Pulse Away from the Well", 26, BLUE_B
        ).to_edge(UP, buff=0.22)
        sub_how = self._fit_text(
            "Move to a new spot with NO well: build an 'Anti-Pulse' filter from Act 3 to extract the hidden spikes!",
            17, GREY_B, max_width=12.5,
        ).next_to(title_how, DOWN, buff=0.10)

        self.play(
            ReplacementTransform(title_purpose, title_how),
            *[FadeOut(m) for m in part_a_mobs],
            FadeIn(sub_how),
            run_time=0.9,
        )

        # =====================================================================
        # PART B: LIVE DE-BLURRING AWAY FROM THE WELL -> LAYER SPIKES + ROCK MAP
        # =====================================================================
        y_top2, y_bot2 = 1.38, -2.45
        col_h2 = y_top2 - y_bot2

        # Col 1 (x = -5.15): Blurry Survey Trace at New Spot
        c1_x, c1_w = -5.15, 2.05
        c1_box = Rectangle(
            width=c1_w, height=col_h2,
            fill_color="#0e1420", fill_opacity=0.9,
            stroke_color=YELLOW_C, stroke_width=1.5,
        ).move_to([c1_x, 0.5 * (y_top2 + y_bot2), 0])
        c1_zero = Line([c1_x, y_top2, 0], [c1_x, y_bot2, 0], stroke_color=GREY_D, stroke_width=1.0)
        c1_hdr = self._fit_text("1. Blurry Trace", 16, YELLOW_C, max_width=2.15).move_to([c1_x, y_top2 + 0.42, 0])
        c1_sub = self._fit_text("(1 of 1,000s — no well!)", 13, GREY_B, max_width=2.15).move_to([c1_x, y_top2 + 0.16, 0])
        c1_curve = VMobject(stroke_color=YELLOW_C, stroke_width=2.5)
        c1_curve.set_points_as_corners(
            self._vertical_trace_points(c1_x, y_top2, y_bot2, c1_w * 0.41, self.model.trace_away, away_max, frac=1.0)
        )

        # Col 2 (x = -1.95): Extracted Pulse -> Anti-Pulse De-blurring Filter
        c2_x, c2_w, c2_h, c2_y = -1.95, 2.65, 2.35, -0.45
        c2_box = RoundedRectangle(
            width=c2_w, height=c2_h, corner_radius=0.10,
            fill_color="#121926", fill_opacity=0.95,
            stroke_color=GREEN_B, stroke_width=1.5,
        ).move_to([c2_x, c2_y, 0])
        c2_hdr = self._fit_text("2. De-blurring Filter", 16, GREEN_B, max_width=2.7).move_to([c2_x, y_top2 + 0.42, 0])
        c2_sub_pulse = self._fit_text("Known Pulse (from Well Tie)", 13, GREEN_B, max_width=2.7).move_to([c2_x, c2_y + c2_h / 2 + 0.20, 0])
        c2_sub_inv = self._fit_text("'Anti-Pulse' Inverse Filter", 13, TEAL_A, max_width=2.7).move_to([c2_x, c2_y + c2_h / 2 + 0.20, 0])
        c2_base = Line([c2_x - c2_w * 0.43, c2_y, 0], [c2_x + c2_w * 0.43, c2_y, 0], stroke_color=GREY_D, stroke_width=1.0)

        f_xs = np.linspace(c2_x - c2_w * 0.43, c2_x + c2_w * 0.43, self.model.nw)
        pulse_norm = self.model.extracted_pulse / (np.max(np.abs(self.model.extracted_pulse)) + 1e-12)
        flt_norm = self.model.deblur_filter
        filter_curve = VMobject(stroke_color=GREEN_B, stroke_width=2.8)
        filter_curve.set_points_as_corners(
            np.column_stack([f_xs, c2_y + pulse_norm * (c2_h * 0.36), np.zeros(self.model.nw)])
        )
        inv_pts = np.column_stack([f_xs, c2_y + flt_norm * (c2_h * 0.36), np.zeros(self.model.nw)])

        op_apply = self._fit_text("*", 32, WHITE).move_to([-3.68, -0.45, 0])
        op_out = Arrow([-0.45, -0.45, 0], [0.52, -0.45, 0], buff=0.04, color=TEAL_A, stroke_width=2.6)

        # Col 3 (x = 1.72): Live De-blurring Output (Blurry Wiggles -> Sharp Spikes!)
        c3_x, c3_w = 1.72, 2.15
        c3_box = Rectangle(
            width=c3_w, height=col_h2,
            fill_color="#0e1420", fill_opacity=0.9,
            stroke_color=TEAL_B, stroke_width=1.5,
        ).move_to([c3_x, 0.5 * (y_top2 + y_bot2), 0])
        c3_zero = Line([c3_x, y_top2, 0], [c3_x, y_bot2, 0], stroke_color=GREY_D, stroke_width=1.1)
        c3_hdr = self._fit_text("3. Extracted Spikes", 16, TEAL_A, max_width=2.25).move_to([c3_x, y_top2 + 0.42, 0])
        c3_sub_before = self._fit_text("Before: Blurry wiggles", 13, YELLOW_C, max_width=2.25).move_to([c3_x, y_top2 + 0.16, 0])
        c3_sub_after = self._fit_text("After: 4 Crisp Spikes!", 13, GREEN_B, max_width=2.25).move_to([c3_x, y_top2 + 0.16, 0])

        # Normalize the 3 stages on a common [-1, 1] display scale for smooth morphing
        blur_norm = self.model.trace_away / (away_max + 1e-12)
        wiener_norm = self.model.r_wiener_away / (np.max(np.abs(self.model.r_wiener_away)) + 1e-12)
        spikes_norm = self.model.r_spikes_away / (np.max(np.abs(self.model.r_spikes_away)) + 1e-12)

        deblur_curve = VMobject(stroke_color=YELLOW_C, stroke_width=2.6)
        spike_dots = VGroup()
        peak_indices = np.where(np.abs(spikes_norm) > 0.15)[0]
        for idx in peak_indices:
            sy = y_top2 - (idx / (self.model.nt - 1)) * col_h2
            sx = c3_x + np.clip(spikes_norm[idx], -1.0, 1.0) * (c3_w * 0.41)
            d_col = TEAL_A if spikes_norm[idx] > 0 else ORANGE
            spike_dots.add(Dot([sx, sy, 0], radius=0.05, color=d_col).set_opacity(0.0))

        # Col 4 (x = 4.78): Unknown Rock Column -> Revealed 5-Layer Subsurface Map!
        c4_x, c4_w = 4.78, 2.35
        edges_away = [0.0, *self.model.away_interfaces, 1.0]
        revealed_layers = VGroup()
        for k in range(5):
            z0, z1 = edges_away[k], edges_away[k + 1]
            h = (z1 - z0) * col_h2
            ym = y_top2 - 0.5 * (z0 + z1) * col_h2
            rect = Rectangle(
                width=c4_w, height=h,
                fill_color=self.model.away_layer_colors[k], fill_opacity=0.95,
                stroke_color=GREY_B, stroke_width=1.1,
            ).move_to([c4_x, ym, 0])
            lbl = self._fit_text(self.model.away_layer_names[k], 13, WHITE, max_width=c4_w - 0.16).move_to([c4_x, ym, 0])
            revealed_layers.add(VGroup(rect, lbl))

        mystery_cover = VGroup(
            Rectangle(
                width=c4_w, height=col_h2,
                fill_color="#070a10", fill_opacity=0.97,
                stroke_color=GREY_B, stroke_width=1.5,
            ).move_to([c4_x, 0.5 * (y_top2 + y_bot2), 0]),
            self._fit_text("?", 42, GREY_D).move_to([c4_x, 0.5 * (y_top2 + y_bot2) + 0.22, 0]),
            self._fit_text("Hidden Layers", 15, GREY_B).move_to([c4_x, 0.5 * (y_top2 + y_bot2) - 0.35, 0]),
        )
        c4_hdr = self._fit_text("4. Underground Map", 16, WHITE, max_width=2.45).move_to([c4_x, y_top2 + 0.42, 0])
        c4_sub = self._fit_text("(Revealed without a well!)", 13, YELLOW_C, max_width=2.45).move_to([c4_x, y_top2 + 0.16, 0])

        tie_guides = VGroup(*[
            DashedLine(
                [c3_x + c3_w / 2, y_top2 - pos * col_h2, 0],
                [c4_x - c4_w / 2, y_top2 - pos * col_h2, 0],
                color=TEAL_A, stroke_width=1.3, dash_length=0.07,
            )
            for pos in self.model.away_interfaces
        ])

        deblur_alpha = ValueTracker(0.0)
        driver = VectorizedPoint()
        self.add(driver)

        def update_deblur(_mob):
            a = deblur_alpha.get_value()
            if a <= 0.5:
                w = a / 0.5
                sig = (1.0 - w) * blur_norm + w * wiener_norm
                col = interpolate_color(YELLOW_C, TEAL_B, w)
            else:
                w = (a - 0.5) / 0.5
                sig = (1.0 - w) * wiener_norm + w * spikes_norm
                col = interpolate_color(TEAL_B, TEAL_A, w)
            pts = self._vertical_trace_points(c3_x, y_top2, y_bot2, c3_w * 0.41, sig, 1.0, frac=1.0)
            deblur_curve.set_points_as_corners(pts)
            deblur_curve.set_color(col)
            dot_op = float(np.clip((a - 0.72) / 0.28, 0.0, 1.0))
            for d in spike_dots:
                d.set_opacity(dot_op)

        update_deblur(driver)

        self.play(
            FadeIn(c1_box), FadeIn(c1_zero), FadeIn(c1_hdr), FadeIn(c1_sub), Create(c1_curve),
            FadeIn(op_apply),
            FadeIn(c2_box), FadeIn(c2_hdr), Create(c2_base), FadeIn(c2_sub_pulse), Create(filter_curve),
            GrowArrow(op_out),
            FadeIn(c3_box), FadeIn(c3_zero), FadeIn(c3_hdr), FadeIn(c3_sub_before), Create(deblur_curve),
            FadeIn(revealed_layers), FadeIn(mystery_cover), FadeIn(c4_hdr), FadeIn(c4_sub),
            run_time=1.3,
        )
        self.add(spike_dots)

        # Step 1: Turn the known Extracted Pulse into its "Anti-Pulse" Inverse Filter
        inv_filter_target = VMobject(stroke_color=TEAL_A, stroke_width=2.8).set_points_as_corners(inv_pts)
        self.play(
            Transform(filter_curve, inv_filter_target),
             c2_box.animate.set_stroke(color=TEAL_A),
            ReplacementTransform(c2_sub_pulse, c2_sub_inv),
            run_time=1.3,
        )

        # Step 2: Run the De-blurring Filter to collapse blurry wiggles into crisp Layer Spikes!
        driver.add_updater(update_deblur)
        self.play(
            deblur_alpha.animate.set_value(1.0),
            ReplacementTransform(c3_sub_before, c3_sub_after),
            run_time=3.2,
            rate_func=smooth,
        )
        driver.remove_updater(update_deblur)
        update_deblur(driver)

        # Step 3: Lift the mystery cover to show the newly discovered Thin Gas layer & rock column
        thin_callout = self._fit_text("Thin Gas Layer Revealed!", 14, YELLOW_C, max_width=2.5).move_to(
            [c4_x, y_bot2 - 0.26, 0]
        )
        summary = self._fit_text(
            "Big Picture: 1 Well Tie finds the Pulse — letting us derive sharp layers across 1,000s of un-drilled traces!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0, -3.38, 0])

        self.play(
            Create(tie_guides),
            FadeOut(mystery_cover, shift=RIGHT * 0.25),
            FadeIn(thin_callout),
            FadeIn(summary),
            run_time=1.4,
        )
        self.wait(2.4)

    # -------------------------------------------------------------------------
    # ACT 5: Return to Act 2's Survey Picture -> Replace Traces with Reflectivity
    # -------------------------------------------------------------------------
    def act_5_full_survey_reflectivity_goal(self):
        title = self._fit_text(
            "5. Back to the Full Survey: From Blurry Traces to Reflectivity", 28, BLUE_B
        ).to_edge(UP, buff=0.20)
        sub_before = self._fit_text(
            "Remember our 1,000s of blurry survey traces from Act 2, with only ONE well?",
            16, GREY_B, max_width=12.5,
        ).next_to(title, DOWN, buff=0.08)
        sub_after = self._fit_text(
            "De-blurring every trace with our Well-Tie pulse replaces messy wiggles with pure Reflectivity Spikes!",
            16, GREEN_B, max_width=12.5,
        ).next_to(title, DOWN, buff=0.08)

        # Exact same survey frame & geometry as Act 2 Part A (shifted slightly down for clean top clearance)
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
            "Before: 1,000s of Blurry Seismic Traces (Pulse + Rock Mixed)",
            14, TEAL_A, max_width=8.6,
        ).move_to([1.35, sec_top + 0.58, 0])
        hdr_after = self._fit_text(
            "After: Reflectivity Series Across the Entire Underground!",
            14, GREEN_B, max_width=8.6,
        ).move_to([1.35, sec_top + 0.58, 0])

        # Underlying 4 geological zones across the 2D section (faded in softly once revealed)
        n_survey = 26
        well_idx = 5
        xs_tr = np.linspace(sec_left + 0.32, sec_right - 0.32, n_survey)
        dx_tr = xs_tr[1] - xs_tr[0]
        W_myst = self.model._build_wavelet_matrix(self.model.true_mystery_pulse)

        # Build horizon y-coordinates across the section so geology matches Act 2's exact dip!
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

        # Build both the blurry traces (Act 2) AND the target Reflectivity Series spikes at every column!
        many_traces = VGroup()
        refl_baselines = VGroup()
        refl_columns = VGroup()

        for j, x0 in enumerate(xs_tr):
            u = j / (n_survey - 1)
            dip = 0.045 * np.sin(2.0 * np.pi * u) + 0.03 * u
            r_col = np.zeros(self.model.nt, dtype=np.float64)
            col_spikes = VGroup()

            refl_baselines.add(
                Line([x0, inner_top, 0], [x0, inner_bot, 0], stroke_color=GREY_D, stroke_width=0.8, stroke_opacity=0.45)
            )

            for pos, amp in zip(self.model.interfaces, self.model.reflections):
                p_dip = float(np.clip(pos + dip, 0.02, 0.98))
                idx = int(np.clip(round(p_dip * (self.model.nt - 1)), 2, self.model.nt - 3))
                r_col[idx] = amp

                sy = inner_top - p_dip * inner_h
                spk_dx = (amp / 0.60) * (dx_tr * 0.44)
                s_col = YELLOW_C if j == well_idx else (TEAL_A if amp > 0 else ORANGE)
                stem = Line([x0, sy, 0], [x0 + spk_dx, sy, 0], stroke_color=s_col, stroke_width=2.8)
                tip = Dot([x0 + spk_dx, sy, 0], radius=0.032, color=s_col)
                col_spikes.add(stem, tip)

            refl_columns.add(col_spikes)

            tr_col = W_myst @ r_col
            tr_max = float(np.max(np.abs(tr_col))) + 1e-12
            is_well_tr = (j == well_idx)
            pts = self._vertical_trace_points(
                x0, inner_top, inner_bot,
                dx_tr * (0.48 if is_well_tr else 0.40),
                tr_col, tr_max, frac=1.0,
            )
            curve = VMobject(
                stroke_color=YELLOW_C if is_well_tr else TEAL_B,
                stroke_width=2.6 if is_well_tr else 1.25,
                stroke_opacity=1.0 if is_well_tr else 0.65,
            ).set_points_as_corners(pts)
            many_traces.add(curve)

        # Single Well Rig at the exact same position as Act 2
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
        legend_lbl = VGroup(
            self._fit_text("(+) Hard-below spike", 13, TEAL_A),
            self._fit_text("   |   ", 13, GREY_B),
            self._fit_text("(-) Soft-below spike", 13, ORANGE),
        ).arrange(RIGHT, buff=0.05).move_to([1.35, sec_top + 0.24, 0])

        # Vertical processing sweep bar wiping left -> right across the survey!
        sweep_x = ValueTracker(sec_left)
        sweep_bar = Line(
            [sec_left, sec_top + 0.05, 0], [sec_left, sec_bot - 0.05, 0],
            stroke_color=GREEN_B, stroke_width=3.2,
        )

        # Initially hide reflectivity spikes
        for col_s, base_l in zip(refl_columns, refl_baselines):
            col_s.set_opacity(0.0)
            base_l.set_stroke(opacity=0.0)

        driver = VectorizedPoint()
        self.add(driver)

        def update_survey_wipe(_mob):
            sx = sweep_x.get_value()
            sweep_bar.put_start_and_end_on([sx, sec_top + 0.05, 0], [sx, sec_bot - 0.05, 0])
            for j, x0 in enumerate(xs_tr):
                # Smoothly switch each trace to its Reflectivity Spike column as the sweep passes x0
                blend = float(np.clip((sx - x0 + 0.20) / 0.35, 0.0, 1.0))
                base_op = 1.0 if j == well_idx else 0.65
                many_traces[j].set_stroke(opacity=base_op * (1.0 - blend))
                refl_baselines[j].set_stroke(opacity=0.42 * blend)
                refl_columns[j].set_opacity(blend)

        # 1. Show Act 2's familiar blurry survey picture first
        self.play(Write(title), FadeIn(sub_before), run_time=0.9)
        self.play(
            FadeIn(sec_box),
            FadeIn(hdr_before),
            FadeIn(many_traces),
            FadeIn(one_rig),
            Create(one_well_line),
            run_time=1.2,
        )
        self.wait(1.2)

        # 2. Sweep across the entire survey: replace blurry traces with Reflectivity Series!
        self.add(geology_bands, refl_baselines, refl_columns, one_well_line, sweep_bar)
        geology_bands.set_opacity(0.0)
        # Keep sec_box behind geology_bands
        self.bring_to_back(sec_box)

        driver.add_updater(update_survey_wipe)
        self.play(
            sweep_x.animate.set_value(sec_right + 0.35),
            ReplacementTransform(sub_before, sub_after),
            ReplacementTransform(hdr_before, hdr_after),
            geology_bands.animate.set_opacity(0.38),
            FadeIn(legend_lbl),
            run_time=3.6,
            rate_func=linear,
        )
        driver.remove_updater(update_survey_wipe)
        update_survey_wipe(driver)
        self.play(FadeOut(sweep_bar), run_time=0.35)

        # 3. Bold final callout: "THIS IS THE GOAL!"
        goal_banner = self._fit_text(
            "THIS IS THE GOAL: Replace blurry wiggles with crisp Reflectivity Spikes that map every rock layer!",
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
