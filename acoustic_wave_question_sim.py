"""General-audience animation: What Is an Acoustic Wave & What the Wave Equation Answers.

Plain-language opening / conceptual scene (zero math formulas, zero LaTeX) built
to work both standalone and inside ``seismic_presentation.py`` (via
``_StorySceneProxy`` / ``StoryPartSpec``).

Story arc (``AcousticWaveQuestionSim``):
1. **A Person Speaks — What Does the Air Actually Do?**: A person speaks on the
   left, launching a traveling compression-and-stretch ripple across hundreds of
   air particles. Pinned sample particles prove that air does NOT blow across
   the room like wind — the *push* travels outward while each particle only
   rocks back and forth around its own resting spot.
2. **The Central Question (Distance R & Time T)**: Spotlights ONE specific air
   particle sitting at **Distance R** from the speaker alongside a live
   **Time T** clock and a 10x magnified zoom window, asking:
   *"When a person speaks, HOW MUCH will a particle at distance R move after
   time T?"*
3. **The Answer — The Wave Equation (No Formula Needed!)**: Reveals that we can
   answer that exact question for *any* distance R and *any* time T using **The
   Wave Equation** — presented not as scary symbols, but as the universal
   neighbor-pushing physical rule that takes (Sound Source + Distance R & Time T
   + Material) and predicts exact particle motion in air, water, or solid rock.

Standalone render commands:
    manim -pql acoustic_wave_question_sim.py AcousticWaveQuestionSim
    manim -qh acoustic_wave_question_sim.py AcousticWaveQuestionSim

Integration into ``seismic_presentation.py``:
    from acoustic_wave_question_sim import AcousticWaveQuestionSim
    # Add to STORY_PARTS (e.g. as Part 1 opening):
    # StoryPartSpec(1, "Acoustic Waves: Distance R, Time T & The Wave Equation", AcousticWaveQuestionSim),
"""

from manim import *
import numpy as np


# =============================================================================
# CAUSAL LONGITUDINAL ACOUSTIC PARTICLE WAVE MODEL (PURE NUMPY)
# =============================================================================
class AcousticVoiceModel:
    """Strictly causal longitudinal acoustic wave model radiated from a speaker's mouth.

    Before arrival time t_arr(r) = (r - r_min) / c, particle displacement is
    identically zero (0.0), so a particle at distance R stays completely still
    until the spoken sound wave physically reaches R.
    """

    def __init__(
        self,
        wave_speed: float = 2.75,
        f0: float = 1.45,
        tau_p: float = 0.22,
    ):
        self.c = wave_speed
        self.f0 = f0
        self.tau_p = tau_p

        # Precompute normalization factor so peak wavelet swing equals +1.0
        tau_probe = np.linspace(0.0, 2.0, 800)
        u_probe = tau_probe / self.tau_p
        raw_probe = (u_probe * np.exp(1.0 - u_probe)) * np.sin(2.0 * np.pi * self.f0 * tau_probe)
        self._norm = float(np.max(np.abs(raw_probe))) + 1e-12
        self.tau_peak = float(tau_probe[int(np.argmax(raw_probe))])  # ~0.18 s after wavefront arrival

    def wavelet_and_compression(self, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluates normalized causal particle displacement & local compression for retarded time tau.

        Args:
            tau: Retarded time array ``t - (r - r0) / c`` in seconds.

        Returns:
            disp: Normalized longitudinal displacement in [-0.65, +1.0], 0 for tau <= 0.
            comp: Normalized local compression (proportional to pressure) in [-1.0, +1.0].
        """
        tau_arr = np.asarray(tau, dtype=np.float64)
        disp = np.zeros_like(tau_arr)
        comp = np.zeros_like(tau_arr)

        active = (tau_arr > 0.0) & (tau_arr < 2.15)
        if not np.any(active):
            return disp, comp

        ta = tau_arr[active]
        u = ta / self.tau_p
        env = u * np.exp(1.0 - u)
        omega = 2.0 * np.pi * self.f0
        s = np.sin(omega * ta)
        c_term = np.cos(omega * ta)

        disp[active] = (env * s) / self._norm

        # Acoustic pressure / compression is proportional to time derivative d(disp)/dtau
        denv = ((1.0 - u) / self.tau_p) * np.exp(1.0 - u)
        deriv = (denv * s + env * omega * c_term) / (omega * self._norm)
        comp[active] = np.clip(deriv, -1.0, 1.0)
        return disp, comp

    def evaluate_particles(
        self,
        rest_xy: np.ndarray,
        mouth_xy: np.ndarray,
        t_now: float,
        amp_scale: float = 0.24,
        r0: float = 0.25,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Computes displaced 2D positions, radial shift magnitudes, and compression at time t_now."""
        rel = rest_xy - mouth_xy[None, :]
        r = np.sqrt(rel[:, 0] ** 2 + rel[:, 1] ** 2)
        r_safe = np.maximum(r, 1e-6)
        dirs = rel / r_safe[:, None]

        tau = t_now - np.maximum(r - r0, 0.0) / self.c
        disp_norm, comp_norm = self.wavelet_and_compression(tau)

        # Gentle 2D cylindrical geometric spreading 1 / sqrt(1 + r / 4.5)
        atten = 1.0 / np.sqrt(1.0 + np.maximum(r - r0, 0.0) / 4.5)
        radial_shift = amp_scale * atten * disp_norm
        cur_xy = rest_xy + dirs * radial_shift[:, None]
        return cur_xy, radial_shift, comp_norm * atten

    def single_particle_shift(
        self, distance_r: float, t_now: float, amp_scale: float = 0.24, r0: float = 0.25
    ) -> float:
        """Exact horizontal displacement (screen units) of a centerline particle at distance_r."""
        tau = np.array([t_now - max(distance_r - r0, 0.0) / self.c])
        disp_norm, _ = self.wavelet_and_compression(tau)
        atten = 1.0 / np.sqrt(1.0 + max(distance_r - r0, 0.0) / 4.5)
        return float(amp_scale * atten * disp_norm[0])


# =============================================================================
# MAIN MANIM SCENE (STANDALONE + SEISMIC_PRESENTATION.PY COMPATIBLE)
# =============================================================================
class AcousticWaveQuestionSim(Scene):
    """Plain-language visualization of an acoustic wave and what the Wave Equation answers."""

    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.model = AcousticVoiceModel()

        self.act_1_person_speaking_air_particles()
        self._clear_stage()

        self.act_2_question_distance_r_time_t()
        self._clear_stage()

        self.act_3_wave_equation_answers_it()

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
        self,
        label: str,
        border_col,
        fill_col: str = "#101928",
        font_size: int = 13,
        max_w: float = 3.8,
        pad_x: float = 0.26,
        pad_y: float = 0.16,
    ) -> VGroup:
        txt = self._fit_text(label, font_size, border_col, max_width=max_w)
        bg = RoundedRectangle(
            width=txt.width + pad_x,
            height=txt.height + pad_y,
            corner_radius=0.07,
            fill_color=fill_col,
            fill_opacity=0.95,
            stroke_color=border_col,
            stroke_width=1.6,
        )
        txt.move_to(bg)
        return VGroup(bg, txt)

    def _build_speaking_person(
        self, mouth_xy: np.ndarray, scale: float = 1.0
    ) -> tuple[VGroup, VGroup, VMobject]:
        """Builds a friendly side-profile speaking person whose mouth sits cleanly at mouth_xy.

        Returns:
            person_grp: Static head, eye, nose, shoulders silhouette + vocal arcs container.
            voice_arcs: Concentric golden vocal sound arcs right in front of the mouth.
            lower_lip: Animated lower lip / jaw line that opens slightly while speaking.
        """
        mx, my = float(mouth_xy[0]), float(mouth_xy[1])
        s = scale

        # Head & face profile polygon facing RIGHT, anchored relative to mouth (mx, my)
        head_center = np.array([mx - 0.36 * s, my + 0.16 * s, 0.0])
        cranium = Circle(
            radius=0.40 * s,
            fill_color="#16263B",
            fill_opacity=1.0,
            stroke_color=BLUE_B,
            stroke_width=2.2,
        ).move_to(head_center)

        # Nose & upper-face profile wedge on the right side of the head
        nose_pts = [
            [mx - 0.05 * s, my + 0.34 * s, 0.0],
            [mx + 0.10 * s, my + 0.17 * s, 0.0],
            [mx - 0.02 * s, my + 0.11 * s, 0.0],
            [mx - 0.03 * s, my + 0.03 * s, 0.0],
            [mx - 0.18 * s, my + 0.03 * s, 0.0],
        ]
        nose = Polygon(
            *nose_pts,
            fill_color="#16263B",
            fill_opacity=1.0,
            stroke_color=BLUE_B,
            stroke_width=2.0,
        )

        # Neck & shoulders base
        shoulders = RoundedRectangle(
            width=0.76 * s,
            height=0.52 * s,
            corner_radius=0.18 * s,
            fill_color="#132033",
            fill_opacity=1.0,
            stroke_color=BLUE_C,
            stroke_width=2.0,
        ).move_to([mx - 0.40 * s, my - 0.56 * s, 0.0])

        neck = Rectangle(
            width=0.26 * s,
            height=0.26 * s,
            fill_color="#16263B",
            fill_opacity=1.0,
            stroke_width=0.0,
        ).move_to([mx - 0.38 * s, my - 0.26 * s, 0.0])

        eye = Dot([mx - 0.16 * s, my + 0.25 * s, 0.0], radius=0.038 * s, color=WHITE)

        upper_lip = Line(
            [mx - 0.13 * s, my + 0.02 * s, 0.0],
            [mx - 0.01 * s, my + 0.02 * s, 0.0],
            color=YELLOW_C,
            stroke_width=2.4,
        )
        lower_lip = Line(
            [mx - 0.13 * s, my - 0.02 * s, 0.0],
            [mx - 0.01 * s, my - 0.02 * s, 0.0],
            color=YELLOW_C,
            stroke_width=2.4,
        )

        voice_arcs = VGroup(
            *[
                Arc(
                    radius=(0.16 + 0.11 * k) * s,
                    start_angle=-0.36 * PI,
                    angle=0.72 * PI,
                    arc_center=[mx + 0.02 * s, my, 0.0],
                    stroke_color=YELLOW_C,
                    stroke_width=2.3,
                ).set_stroke(opacity=0.0)
                for k in range(3)
            ]
        )

        body = VGroup(shoulders, neck, cranium, nose, eye, upper_lip, lower_lip, voice_arcs)
        return body, voice_arcs, lower_lip

    @staticmethod
    def _update_voice_cue(
        voice_arcs: VGroup, lower_lip: VMobject, mouth_xy: np.ndarray, t_now: float, scale: float = 1.0
    ):
        """Animates lip opening and concentric vocal sound arcs while the speaker makes the sound."""
        mx, my = float(mouth_xy[0]), float(mouth_xy[1])
        s = scale
        if 0.01 <= t_now <= 0.95:
            open_amt = float(np.sin(np.pi * np.clip(t_now / 0.95, 0.0, 1.0)) ** 1.3)
            drop = 0.065 * s * open_amt
            lower_lip.put_start_and_end_on(
                [mx - 0.13 * s, my - 0.02 * s - 0.4 * drop, 0.0],
                [mx - 0.01 * s, my - 0.02 * s - drop, 0.0],
            )
            for k, arc in enumerate(voice_arcs):
                phase = np.clip((t_now - 0.08 * k) / 0.70, 0.0, 1.0)
                op = float(np.sin(np.pi * phase) * 0.90) if 0.0 < phase < 1.0 else 0.0
                arc.set_stroke(opacity=op)
        else:
            lower_lip.put_start_and_end_on(
                [mx - 0.13 * s, my - 0.02 * s, 0.0],
                [mx - 0.01 * s, my - 0.02 * s, 0.0],
            )
            for arc in voice_arcs:
                arc.set_stroke(opacity=0.0)

    @staticmethod
    def _build_jittered_particle_grid(
        x_left: float,
        x_right: float,
        y_bot: float,
        y_top: float,
        n_cols: int,
        n_rows: int,
        seed: int = 17,
        pin_center_row: bool = True,
    ) -> tuple[np.ndarray, int]:
        """Creates a natural air-particle grid where the middle row stays strictly aligned on y_mid."""
        rng = np.random.default_rng(seed)
        xs = np.linspace(x_left, x_right, n_cols)
        ys = np.linspace(y_bot, y_top, n_rows)
        dx = xs[1] - xs[0]
        dy = ys[1] - ys[0]
        mid_row = n_rows // 2

        pts = []
        for r_idx, y0 in enumerate(ys):
            for c_idx, x0 in enumerate(xs):
                if pin_center_row and r_idx == mid_row:
                    pts.append([x0, y0])
                else:
                    jx = float(rng.uniform(-0.22, 0.22) * dx)
                    jy = float(rng.uniform(-0.22, 0.22) * dy)
                    pts.append([np.clip(x0 + jx, x_left, x_right), np.clip(y0 + jy, y_bot, y_top)])
        return np.array(pts, dtype=np.float64), mid_row

    # -------------------------------------------------------------------------
    # ACT 1: A Person Speaks — What Does an Acoustic Wave Actually Do to Air?
    # -------------------------------------------------------------------------
    def act_1_person_speaking_air_particles(self):
        title = self._fit_text(
            "1. What Happens to the Air When a Person Speaks?", 28, BLUE_B
        ).to_edge(UP, buff=0.20)
        subtitle = self._fit_text(
            "Air is made of tiny particles — watch whether particles fly across the room or simply pass a push along!",
            16,
            GREY_B,
            max_width=12.5,
        ).next_to(title, DOWN, buff=0.08)

        mouth_xy = np.array([-5.05, -0.05, 0.0])
        person, voice_arcs, lower_lip = self._build_speaking_person(mouth_xy, scale=1.08)
        speaker_lbl = self._fit_text("Person Speaking", 14, BLUE_B).move_to([-5.45, -1.02, 0.0])
        speech_tag = self._make_badge(
            '"Hello!"', YELLOW_C, fill_col="#231D0E", font_size=14, max_w=1.8
        ).move_to([-5.28, 0.88, 0.0])

        # Air chamber panel holding 279 particles (9 rows x 31 cols)
        box_left, box_right = -4.55, 6.15
        box_bot, box_top = -1.65, 1.55
        air_box = RoundedRectangle(
            width=box_right - box_left + 0.36,
            height=box_top - box_bot + 0.36,
            corner_radius=0.12,
            fill_color="#0d1421",
            fill_opacity=0.94,
            stroke_color=GREY_C,
            stroke_width=1.5,
        ).move_to([0.5 * (box_left + box_right), 0.5 * (box_bot + box_top), 0.0])

        air_hdr = self._fit_text(
            "Air Particles in the Room (Each dot starts at its Resting Spot)", 15, TEAL_A, max_width=8.5
        ).move_to([0.5 * (box_left + box_right), box_top + 0.42, 0.0])

        n_cols, n_rows = 31, 9
        rest_xy, mid_row = self._build_jittered_particle_grid(
            box_left + 0.12, box_right - 0.12, box_bot + 0.12, box_top - 0.12, n_cols, n_rows
        )

        # Pin 3 sample particles along the center row to prove they oscillate around home!
        pin_cols = [5, 15, 25]
        pin_indices = [mid_row * n_cols + c for c in pin_cols]
        pin_set = set(pin_indices)

        pin_guides = VGroup()
        for p_idx in pin_indices:
            px, py = rest_xy[p_idx]
            pin_guides.add(
                DashedLine(
                    [px, py - 0.36, 0],
                    [px, py + 0.36, 0],
                    color=YELLOW_C,
                    stroke_width=1.5,
                    dash_length=0.06,
                ).set_stroke(opacity=0.65)
            )
        pin_caption = self._fit_text(
            "Yellow dashed pins = Resting Spots of 3 sample air particles", 13, YELLOW_C
        ).move_to([0.5 * (box_left + box_right), box_bot - 0.40, 0.0])

        dots = VGroup()
        base_col = interpolate_color(GREY_B, BLUE_C, 0.42)
        for idx, (px, py) in enumerate(rest_xy):
            if idx in pin_set:
                dots.add(Dot([px, py, 0.0], radius=0.078, color=YELLOW_C))
            else:
                dots.add(Dot([px, py, 0.0], radius=0.048, color=base_col))

        # Legend for Squeeze (Compression) vs Stretch (Rarefaction)
        leg_squeeze = VGroup(
            Dot(radius=0.055, color=ORANGE),
            self._fit_text("Crowded Push (Squeeze)", 12, ORANGE),
        ).arrange(RIGHT, buff=0.08)
        leg_stretch = VGroup(
            Dot(radius=0.055, color=TEAL_A),
            self._fit_text("Spread Apart (Stretch)", 12, TEAL_A),
        ).arrange(RIGHT, buff=0.08)
        legend = VGroup(leg_squeeze, leg_stretch).arrange(RIGHT, buff=0.65).move_to(
            [3.25, box_top + 0.42, 0.0]
        )
        air_hdr.move_to([-1.65, box_top + 0.42, 0.0])

        t_sim = ValueTracker(0.0)
        mouth_2d = mouth_xy[:2]

        def update_act1_particles(_mob):
            t_now = float(t_sim.get_value())
            self._update_voice_cue(voice_arcs, lower_lip, mouth_xy, t_now, scale=1.08)

            cur_xy, _, comp = self.model.evaluate_particles(
                rest_xy, mouth_2d, t_now, amp_scale=0.30, r0=0.45
            )
            for idx, dot in enumerate(dots):
                dot.move_to([cur_xy[idx, 0], cur_xy[idx, 1], 0.0])
                if idx in pin_set:
                    continue
                c_val = float(comp[idx])
                if c_val >= 0.04:
                    alpha = min(c_val * 1.45, 1.0)
                    dot.set_color(interpolate_color(base_col, ORANGE, alpha))
                elif c_val <= -0.04:
                    alpha = min(-c_val * 1.45, 1.0)
                    dot.set_color(interpolate_color(base_col, TEAL_A, alpha))
                else:
                    dot.set_color(base_col)

        # Beat 1: Quiet room with air particles at rest
        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(air_box),
            FadeIn(air_hdr),
            FadeIn(legend),
            FadeIn(person),
            FadeIn(speaker_lbl),
            FadeIn(dots),
            Create(pin_guides),
            FadeIn(pin_caption),
            run_time=1.3,
        )
        self.wait(0.8)

        # Beat 2: Person speaks! Watch the acoustic compression wave cross the room!
        self.play(FadeIn(speech_tag, scale=1.12), run_time=0.35)
        stage_driver = VGroup(dots, voice_arcs, lower_lip)
        stage_driver.add_updater(update_act1_particles)
        self.play(t_sim.animate.set_value(5.4), run_time=4.8, rate_func=linear)
        stage_driver.remove_updater(update_act1_particles)
        update_act1_particles(stage_driver)

        takeaway = self._fit_text(
            "An ACOUSTIC WAVE is a traveling push: the sound crosses the room, while each particle stays near home!",
            17,
            YELLOW_C,
            max_width=12.5,
        ).move_to([0.0, -3.28, 0.0])
        takeaway_box = SurroundingRectangle(
            takeaway, color=YELLOW_C, buff=0.12, corner_radius=0.08, stroke_width=1.7
        )

        self.play(FadeOut(speech_tag), FadeIn(takeaway), Create(takeaway_box), run_time=0.9)
        self.wait(2.2)

    # -------------------------------------------------------------------------
    # ACT 2: The Big Question — How Much Will a Particle at Distance R Move After Time T?
    # -------------------------------------------------------------------------
    def act_2_question_distance_r_time_t(self):
        title = self._fit_text(
            "2. The Big Question: Distance R and Time T", 27, BLUE_B
        ).to_edge(UP, buff=0.16)

        q_card = RoundedRectangle(
            width=12.2,
            height=0.50,
            corner_radius=0.09,
            fill_color="#1A180D",
            fill_opacity=0.96,
            stroke_color=YELLOW_C,
            stroke_width=1.8,
        ).next_to(title, DOWN, buff=0.08)
        q_txt = self._fit_text(
            "QUESTION:   A person speaks — HOW MUCH will an air particle at distance R move after time T ?",
            17,
            YELLOW_C,
            max_width=11.8,
        ).move_to(q_card)

        # Upper-left & center: Speaking person + Air particle corridor
        mouth_xy = np.array([-5.00, 1.06, 0.0])
        person, voice_arcs, lower_lip = self._build_speaking_person(mouth_xy, scale=0.92)
        speaker_lbl = self._fit_text("Speaker", 12, BLUE_B).move_to([-5.36, 0.18, 0.0])

        corr_left, corr_right = -4.60, 3.65
        corr_bot, corr_top = 0.24, 1.88
        corr_box = RoundedRectangle(
            width=corr_right - corr_left + 0.28,
            height=corr_top - corr_bot + 0.22,
            corner_radius=0.10,
            fill_color="#0d1421",
            fill_opacity=0.95,
            stroke_color=GREY_C,
            stroke_width=1.5,
        ).move_to([0.5 * (corr_left + corr_right), 0.5 * (corr_bot + corr_top), 0.0])

        n_cols, n_rows = 29, 7
        rest_xy, mid_row = self._build_jittered_particle_grid(
            corr_left + 0.10, corr_right - 0.10, corr_bot + 0.10, corr_top - 0.10, n_cols, n_rows, seed=23
        )

        # Spotlight ONE Target Particle at Distance R along the exact centerline (col 20 of 29)!
        target_col = 20
        target_idx = mid_row * n_cols + target_col
        target_rest_x, target_rest_y = float(rest_xy[target_idx, 0]), float(rest_xy[target_idx, 1])
        dist_R_screen = target_rest_x - float(mouth_xy[0])  # ~6.27 screen units

        dots = VGroup()
        dim_col = interpolate_color(GREY_C, BLUE_D, 0.45)
        for idx, (px, py) in enumerate(rest_xy):
            if idx == target_idx:
                dots.add(Dot([px, py, 0.0], radius=0.095, color=RED_B))
            else:
                dots.add(Dot([px, py, 0.0], radius=0.042, color=dim_col))

        target_halo = Circle(
            radius=0.17, stroke_color=YELLOW_C, stroke_width=2.2
        ).move_to([target_rest_x, target_rest_y, 0.0])
        target_rest_pin = DashedLine(
            [target_rest_x, corr_bot + 0.04, 0.0],
            [target_rest_x, corr_top - 0.04, 0.0],
            color=YELLOW_C,
            stroke_width=1.6,
            dash_length=0.06,
        )

        # Prominent "Distance R" double-headed dimension bar above the corridor
        r_y = 2.18
        r_tick_l = Line([mouth_xy[0], corr_top - 0.05, 0], [mouth_xy[0], r_y + 0.12, 0], color=TEAL_A, stroke_width=1.6)
        r_tick_r = Line([target_rest_x, corr_top - 0.05, 0], [target_rest_x, r_y + 0.12, 0], color=YELLOW_C, stroke_width=1.8)
        r_arrow = DoubleArrow(
            [mouth_xy[0], r_y, 0.0],
            [target_rest_x, r_y, 0.0],
            buff=0.04,
            color=TEAL_A,
            stroke_width=2.6,
            max_tip_length_to_length_ratio=0.04,
        )
        r_badge = self._make_badge(
            "Distance  R", TEAL_A, fill_col="#0D2126", font_size=14, max_w=2.4
        ).move_to([0.5 * (mouth_xy[0] + target_rest_x), r_y + 0.28, 0.0])

        # Upper-Right Card: Elapsed Time T Clock
        clk_cx, clk_cy = 5.18, 1.06
        clk_card = RoundedRectangle(
            width=2.36,
            height=1.86,
            corner_radius=0.10,
            fill_color="#101826",
            fill_opacity=0.96,
            stroke_color=YELLOW_C,
            stroke_width=1.8,
        ).move_to([clk_cx, clk_cy, 0.0])
        clk_hdr = self._fit_text("CLOCK: TIME  T", 14, YELLOW_C, max_width=2.1).move_to(
            [clk_cx, clk_cy + 0.62, 0.0]
        )
        clk_val = self._fit_text("T = 0.00 s", 22, WHITE, max_width=2.1).move_to(
            [clk_cx, clk_cy + 0.12, 0.0]
        )
        clk_status = self._fit_text("Particle still at rest", 12, GREY_B, max_width=2.15).move_to(
            [clk_cx, clk_cy - 0.46, 0.0]
        )

        # Bottom-Left Card: 10x Magnified Zoom Window of the Target Particle at Distance R!
        zm_cx, zm_cy = -3.32, -1.45
        zm_w, zm_h = 5.75, 2.34
        zm_card = RoundedRectangle(
            width=zm_w,
            height=zm_h,
            corner_radius=0.10,
            fill_color="#0e1624",
            fill_opacity=0.96,
            stroke_color=RED_B,
            stroke_width=1.8,
        ).move_to([zm_cx, zm_cy, 0.0])
        zm_hdr = self._fit_text(
            "MAGNIFIED VIEW OF PARTICLE AT DISTANCE R", 14, RED_B, max_width=5.4
        ).move_to([zm_cx, zm_cy + 0.88, 0.0])

        zm_rest_line = DashedLine(
            [zm_cx, zm_cy - 0.82, 0.0],
            [zm_cx, zm_cy + 0.62, 0.0],
            color=GREY_A,
            stroke_width=1.7,
            dash_length=0.07,
        )
        zm_rest_lbl = self._fit_text("Resting Spot (0)", 12, GREY_B).move_to(
            [zm_cx, zm_cy - 0.96, 0.0]
        )

        zm_track_line = Line(
            [zm_cx - 2.30, zm_cy - 0.12, 0.0],
            [zm_cx + 2.30, zm_cy - 0.12, 0.0],
            stroke_color=GREY_C,
            stroke_width=1.2,
            stroke_opacity=0.5,
        )
        zm_particle = Dot([zm_cx, zm_cy - 0.12, 0.0], radius=0.20, color=RED_B)
        zm_halo = Circle(radius=0.30, stroke_color=YELLOW_C, stroke_width=2.2).move_to(zm_particle)

        # Dynamic horizontal displacement arrow & label inside Zoom Window
        zm_shift_arrow = VMobject(stroke_color=YELLOW_C, stroke_width=3.2)
        zm_shift_lbl = self._fit_text("Movement = 0 (Wave not here yet)", 13, GREY_B, max_width=5.2).move_to(
            [zm_cx, zm_cy + 0.44, 0.0]
        )

        # Dashed zoom callout lines connecting Target Particle down to Zoom Card
        zoom_connectors = VGroup(
            DashedLine(
                [target_rest_x - 0.12, corr_bot - 0.08, 0.0],
                [zm_cx - 1.35, zm_cy + 0.5 * zm_h, 0.0],
                color=RED_B,
                stroke_width=1.2,
                dash_length=0.08,
            ).set_stroke(opacity=0.45),
            DashedLine(
                [target_rest_x + 0.12, corr_bot - 0.08, 0.0],
                [zm_cx + 1.35, zm_cy + 0.5 * zm_h, 0.0],
                color=RED_B,
                stroke_width=1.2,
                dash_length=0.08,
            ).set_stroke(opacity=0.45),
        )

        # Bottom-Right Card: Live Particle Movement vs. Time T Graph
        gr_cx, gr_cy = 3.25, -1.45
        gr_w, gr_h = 6.15, 2.34
        gr_card = RoundedRectangle(
            width=gr_w,
            height=gr_h,
            corner_radius=0.10,
            fill_color="#0e1624",
            fill_opacity=0.96,
            stroke_color=TEAL_A,
            stroke_width=1.8,
        ).move_to([gr_cx, gr_cy, 0.0])
        gr_hdr = self._fit_text(
            "PARTICLE MOVEMENT AT DISTANCE R  vs.  TIME T", 14, TEAL_A, max_width=5.8
        ).move_to([gr_cx, gr_cy + 0.88, 0.0])

        ax_left = gr_cx - 2.35
        ax_right = gr_cx + 2.65
        ax_y0 = gr_cy - 0.12
        ax_half_h = 0.72

        gr_zero_axis = Line([ax_left, ax_y0, 0], [ax_right, ax_y0, 0], color=GREY_B, stroke_width=1.4)
        gr_y_axis = Line(
            [ax_left, ax_y0 - ax_half_h, 0], [ax_left, ax_y0 + ax_half_h, 0], color=GREY_A, stroke_width=1.6
        )
        gr_fwd_lbl = self._fit_text("Forward (+)", 10, YELLOW_C).next_to(
            [ax_left, ax_y0 + 0.52, 0], LEFT, buff=0.08
        )
        gr_bwd_lbl = self._fit_text("Back (-)", 10, TEAL_A).next_to(
            [ax_left, ax_y0 - 0.52, 0], LEFT, buff=0.08
        )
        gr_t_lbl = self._fit_text("Time T  --->", 11, GREY_A).move_to([gr_cx + 0.15, gr_cy - 0.98, 0.0])

        # Exact timing milestones for the Target Particle at Distance R!
        r0 = 0.40
        t_arrive = (dist_R_screen - r0) / self.model.c
        t_peak = t_arrive + self.model.tau_peak  # Exact moment of peak forward displacement!
        t_total = 4.30

        n_gr = 260
        t_grid = np.linspace(0.0, t_total, n_gr)
        shifts_grid = np.array(
            [self.model.single_particle_shift(dist_R_screen, float(tt), amp_scale=0.28, r0=r0) for tt in t_grid]
        )
        max_shift = float(np.max(np.abs(shifts_grid))) + 1e-9

        live_curve = VMobject(stroke_color=YELLOW_C, stroke_width=2.5)
        live_tip_dot = Dot([ax_left, ax_y0, 0.0], radius=0.065, color=YELLOW_C)

        t_tracker = ValueTracker(0.0)
        mouth_2d = mouth_xy[:2]
        last_q = [-1]

        def update_act2_scene(_mob):
            t_now = float(t_tracker.get_value())
            self._update_voice_cue(voice_arcs, lower_lip, mouth_xy, t_now, scale=0.92)

            # 1. Update all 203 air particles + target particle halo
            cur_xy, radial_shift, comp = self.model.evaluate_particles(
                rest_xy, mouth_2d, t_now, amp_scale=0.28, r0=r0
            )
            for idx, dot in enumerate(dots):
                dot.move_to([cur_xy[idx, 0], cur_xy[idx, 1], 0.0])
                if idx == target_idx:
                    continue
                c_val = float(comp[idx])
                if c_val >= 0.04:
                    dot.set_color(interpolate_color(dim_col, ORANGE, min(c_val * 1.4, 1.0)))
                elif c_val <= -0.04:
                    dot.set_color(interpolate_color(dim_col, TEAL_A, min(-c_val * 1.4, 1.0)))
                else:
                    dot.set_color(dim_col)

            tx_cur, ty_cur = float(cur_xy[target_idx, 0]), float(cur_xy[target_idx, 1])
            target_halo.move_to([tx_cur, ty_cur, 0.0])

            # 2. Update 10x Magnified Zoom Window
            dx_target = float(radial_shift[target_idx])
            zoom_dx = (dx_target / max_shift) * 1.65  # Bold +-1.65 units inside zoom box!
            zm_particle.move_to([zm_cx + zoom_dx, zm_cy - 0.12, 0.0])
            zm_halo.move_to(zm_particle)

            zm_shift_arrow.clear_points()
            if abs(zoom_dx) > 0.08:
                y_arr = zm_cy + 0.16
                pts_a = np.array(
                    [
                        [zm_cx, y_arr, 0.0],
                        [zm_cx + zoom_dx, y_arr, 0.0],
                    ]
                )
                zm_shift_arrow.set_points_as_corners(pts_a)

            # 3. Update quantized Time T readout & status without LaTeX
            q_step = int(round(t_now * 20.0))
            if q_step != last_q[0]:
                last_q[0] = q_step
                clk_val.become(
                    self._fit_text(f"T = {t_now:.2f} s", 22, WHITE, max_width=2.1).move_to(
                        [clk_cx, clk_cy + 0.12, 0.0]
                    )
                )
                if t_now < t_arrive - 0.02:
                    st_str, st_col = "Wave still traveling...", GREY_B
                    zm_str, zm_col = "Movement = 0  (Wave hasn't reached R yet!)", GREY_B
                elif t_now < t_arrive + 1.45:
                    st_str, st_col = "Wave passing R now!", YELLOW_C
                    zm_str, zm_col = "Particle MOVING!  How much at Time T ?", YELLOW_C
                else:
                    st_str, st_col = "Back at Resting Spot", GREEN_B
                    zm_str, zm_col = "Settled back to Resting Spot (0)", GREEN_B
                clk_status.become(
                    self._fit_text(st_str, 12, st_col, max_width=2.15).move_to(
                        [clk_cx, clk_cy - 0.46, 0.0]
                    )
                )
                zm_shift_lbl.become(
                    self._fit_text(zm_str, 13, zm_col, max_width=5.2).move_to(
                        [zm_cx, zm_cy + 0.48, 0.0]
                    )
                )

            # 4. Update Live Motion vs. Time T Graph
            n_vis = max(2, int(round((t_now / t_total) * (n_gr - 1))) + 1)
            n_vis = min(n_vis, n_gr)
            xs_g = ax_left + (t_grid[:n_vis] / t_total) * (ax_right - ax_left)
            ys_g = ax_y0 + (shifts_grid[:n_vis] / max_shift) * (ax_half_h * 0.88)
            live_curve.set_points_as_corners(np.column_stack([xs_g, ys_g, np.zeros(n_vis)]))
            live_tip_dot.move_to([xs_g[-1], ys_g[-1], 0.0])

        # Beat 1: Pose the question & reveal Distance R, Clock T, and Zoom Window
        self.play(Write(title), FadeIn(q_card), FadeIn(q_txt), run_time=1.0)
        self.play(
            FadeIn(corr_box),
            FadeIn(person),
            FadeIn(speaker_lbl),
            FadeIn(dots),
            Create(target_rest_pin),
            Create(target_halo),
            Create(r_tick_l),
            Create(r_tick_r),
            FadeIn(r_arrow),
            FadeIn(r_badge),
            FadeIn(clk_card),
            FadeIn(clk_hdr),
            FadeIn(clk_val),
            FadeIn(clk_status),
            run_time=1.3,
        )
        self.play(
            Create(zoom_connectors),
            FadeIn(zm_card),
            FadeIn(zm_hdr),
            Create(zm_rest_line),
            FadeIn(zm_rest_lbl),
            Create(zm_track_line),
            FadeIn(zm_particle),
            Create(zm_halo),
            FadeIn(zm_shift_lbl),
            FadeIn(gr_card),
            FadeIn(gr_hdr),
            Create(gr_zero_axis),
            Create(gr_y_axis),
            FadeIn(gr_fwd_lbl),
            FadeIn(gr_bwd_lbl),
            FadeIn(gr_t_lbl),
            run_time=1.2,
        )

        driver = VGroup(dots, target_halo, voice_arcs, lower_lip, zm_particle, zm_halo, zm_shift_arrow, live_curve, live_tip_dot)
        update_act2_scene(driver)
        self.add(zm_shift_arrow, live_curve, live_tip_dot)

        # Beat 2: Person speaks -> run right up to peak movement at Time T and FREEZE to ask "HOW MUCH?"
        driver.add_updater(update_act2_scene)
        self.play(t_tracker.animate.set_value(t_peak), run_time=2.5, rate_func=linear)
        driver.remove_updater(update_act2_scene)
        update_act2_scene(driver)

        # Highlight the exact freeze-frame question at (Distance R, Time T)!
        x_peak_gr = ax_left + (t_peak / t_total) * (ax_right - ax_left)
        y_peak_gr = ax_y0 + (ax_half_h * 0.88)
        freeze_t_line = DashedLine(
            [x_peak_gr, ax_y0, 0.0],
            [x_peak_gr, y_peak_gr, 0.0],
            color=RED_B,
            stroke_width=2.2,
            dash_length=0.06,
        )
        how_much_badge = self._make_badge(
            "HOW MUCH did it move at (R, T) ?",
            YELLOW_C,
            fill_col="#261E0B",
            font_size=13,
            max_w=3.3,
        ).move_to([x_peak_gr + 0.55, y_peak_gr - 0.42, 0.0])

        zm_brace_arrow = DoubleArrow(
            [zm_cx, zm_cy + 0.16, 0.0],
            [zm_cx + 1.65, zm_cy + 0.16, 0.0],
            buff=0.02,
            color=YELLOW_C,
            stroke_width=2.8,
            max_tip_length_to_length_ratio=0.10,
        )
        q_mark_badge = self._make_badge(
            "?  mm", YELLOW_C, fill_col="#281F0A", font_size=13, max_w=1.2
        ).move_to([zm_cx + 0.82, zm_cy - 0.54, 0.0])

        self.play(
            FadeIn(zm_brace_arrow),
            FadeIn(q_mark_badge, scale=1.15),
            Create(freeze_t_line),
            FadeIn(how_much_badge, scale=1.1),
            Indicate(clk_card, color=YELLOW_C, scale_factor=1.04),
            run_time=1.0,
        )
        self.wait(1.8)

        # Beat 3: Unfreeze and finish watching the wave pass & particle return to rest
        self.play(FadeOut(zm_brace_arrow), FadeOut(q_mark_badge), run_time=0.4)
        driver.add_updater(update_act2_scene)
        self.play(t_tracker.animate.set_value(t_total), run_time=2.2, rate_func=linear)
        driver.remove_updater(update_act2_scene)
        update_act2_scene(driver)

        takeaway = self._fit_text(
            "Pick ANY distance R and ANY time T — how can we predict that exact particle movement?",
            17,
            YELLOW_C,
            max_width=12.5,
        ).move_to([0.0, -3.32, 0.0])
        takeaway_box = SurroundingRectangle(
            takeaway, color=YELLOW_C, buff=0.12, corner_radius=0.08, stroke_width=1.7
        )
        self.play(FadeIn(takeaway), Create(takeaway_box), run_time=0.9)
        self.wait(2.2)

    # -------------------------------------------------------------------------
    # ACT 3: The Answer — We Can Answer This With the WAVE EQUATION! (No Formula!)
    # -------------------------------------------------------------------------
    def act_3_wave_equation_answers_it(self):
        title = self._fit_text(
            "3. The Answer: We Can Answer This With the WAVE EQUATION!", 26, GREEN_B
        ).to_edge(UP, buff=0.18)
        subtitle = self._fit_text(
            "No need to write down any math formula — the Wave Equation is simply the physical rule connecting neighbors!",
            15,
            GREY_B,
            max_width=12.5,
        ).next_to(title, DOWN, buff=0.08)

        # Upper Concept Diagram: 3 Plain Inputs -> [ THE WAVE EQUATION ] -> Exact Movement at (R, T)!
        in_x = -4.35
        in_w, in_h = 3.55, 0.54
        in_specs = [
            ("1. The Sound Source", "How the person's voice pushed", BLUE_B, 2.26),
            ("2. Where & When (R, T)", "Distance R  and  Time T", YELLOW_C, 1.56),
            ("3. The Material", "Air, Ocean Water, or Solid Rock", TEAL_A, 0.86),
        ]
        input_cards = VGroup()
        in_arrows = VGroup()

        eng_cx, eng_cy = 0.0, 1.56
        eng_w, eng_h = 3.45, 1.92
        eng_outer = RoundedRectangle(
            width=eng_w + 0.14,
            height=eng_h + 0.14,
            corner_radius=0.15,
            fill_opacity=0.0,
            stroke_color=YELLOW_C,
            stroke_width=1.4,
            stroke_opacity=0.45,
        ).move_to([eng_cx, eng_cy, 0.0])
        eng_box = RoundedRectangle(
            width=eng_w,
            height=eng_h,
            corner_radius=0.12,
            fill_color="#132036",
            fill_opacity=0.98,
            stroke_color=YELLOW_C,
            stroke_width=2.6,
        ).move_to([eng_cx, eng_cy, 0.0])
        eng_title = self._fit_text("THE WAVE EQUATION", 20, YELLOW_C, max_width=3.1).move_to(
            [eng_cx, eng_cy + 0.36, 0.0]
        )
        eng_rule = Line(
            [eng_cx - 1.35, eng_cy + 0.06, 0],
            [eng_cx + 1.35, eng_cy + 0.06, 0],
            color=YELLOW_C,
            stroke_width=1.2,
            stroke_opacity=0.5,
        )
        eng_desc = self._fit_text(
            "The universal physical rule of\nhow each particle pushes its neighbor",
            12,
            GREY_A,
            max_width=3.15,
        ).move_to([eng_cx, eng_cy - 0.38, 0.0])
        engine_group = VGroup(eng_outer, eng_box, eng_title, eng_rule, eng_desc)

        for hdr_s, sub_s, col_s, cy_s in in_specs:
            card_bg = RoundedRectangle(
                width=in_w,
                height=in_h,
                corner_radius=0.08,
                fill_color="#0f1826",
                fill_opacity=0.96,
                stroke_color=col_s,
                stroke_width=1.7,
            ).move_to([in_x, cy_s, 0.0])
            t1 = self._fit_text(hdr_s, 13, col_s, max_width=3.3).move_to([in_x, cy_s + 0.10, 0.0])
            t2 = self._fit_text(sub_s, 10, GREY_B, max_width=3.3).move_to([in_x, cy_s - 0.13, 0.0])
            input_cards.add(VGroup(card_bg, t1, t2))
            in_arrows.add(
                Arrow(
                    [in_x + 0.5 * in_w + 0.06, cy_s, 0.0],
                    [eng_cx - 0.5 * eng_w - 0.08, eng_cy + 0.32 * (cy_s - eng_cy), 0.0],
                    buff=0.0,
                    color=col_s,
                    stroke_width=2.3,
                )
            )

        out_cx = 4.38
        out_w, out_h = 3.50, 1.92
        out_arrow = Arrow(
            [eng_cx + 0.5 * eng_w + 0.08, eng_cy, 0.0],
            [out_cx - 0.5 * out_w - 0.08, eng_cy, 0.0],
            buff=0.0,
            color=GREEN_B,
            stroke_width=3.0,
        )
        out_box = RoundedRectangle(
            width=out_w,
            height=out_h,
            corner_radius=0.12,
            fill_color="#0E241B",
            fill_opacity=0.97,
            stroke_color=GREEN_B,
            stroke_width=2.3,
        ).move_to([out_cx, eng_cy, 0.0])
        out_hdr = self._fit_text("EXACT PREDICTION!", 18, GREEN_B, max_width=3.2).move_to(
            [out_cx, eng_cy + 0.44, 0.0]
        )
        out_body = self._fit_text(
            "Tells us HOW MUCH\nthe particle at Distance R\nmoves after Time T!",
            13,
            WHITE,
            max_width=3.2,
        ).move_to([out_cx, eng_cy - 0.24, 0.0])
        output_group = VGroup(out_box, out_hdr, out_body)

        # Lower Live Demonstration Strip: One Rule Predicts EVERY Distance (R1, R2, R3) at ANY Time T!
        demo_cy = -1.38
        demo_box = RoundedRectangle(
            width=12.4,
            height=2.24,
            corner_radius=0.11,
            fill_color="#0c1320",
            fill_opacity=0.95,
            stroke_color=BLUE_C,
            stroke_width=1.6,
        ).move_to([0.0, demo_cy, 0.0])
        demo_hdr = self._fit_text(
            "One Rule Predicts Every Distance R and Every Time T  (Near R1  •  Middle R2  •  Far R3)",
            14,
            BLUE_B,
            max_width=11.6,
        ).move_to([-0.85, demo_cy + 0.86, 0.0])
        demo_clock = self._fit_text("Time T = 0.00 s", 14, YELLOW_C, max_width=2.2).move_to(
            [4.95, demo_cy + 0.86, 0.0]
        )

        mouth_xy = np.array([-5.10, demo_cy - 0.14, 0.0])
        person, voice_arcs, lower_lip = self._build_speaking_person(mouth_xy, scale=0.82)

        p_left, p_right = -4.55, 5.75
        p_bot, p_top = demo_cy - 0.92, demo_cy + 0.52
        n_cols, n_rows = 33, 5
        rest_xy, mid_row = self._build_jittered_particle_grid(
            p_left, p_right, p_bot, p_top, n_cols, n_rows, seed=31
        )

        probe_specs = [
            (7, "Near  R1", YELLOW_C),
            (18, "Mid  R2", TEAL_A),
            (29, "Far  R3", GREEN_B),
        ]
        probe_map = {mid_row * n_cols + c_idx: (lbl, col) for c_idx, lbl, col in probe_specs}

        dots = VGroup()
        probe_halos = VGroup()
        probe_pins = VGroup()
        probe_labels = VGroup()
        probe_indices = []
        probe_colors = []

        dim_col = interpolate_color(GREY_C, BLUE_D, 0.45)
        for idx, (px, py) in enumerate(rest_xy):
            if idx in probe_map:
                lbl_s, col_s = probe_map[idx]
                dots.add(Dot([px, py, 0.0], radius=0.085, color=col_s))
                probe_halos.add(Circle(radius=0.15, stroke_color=col_s, stroke_width=2.0).move_to([px, py, 0.0]))
                probe_pins.add(
                    DashedLine([px, p_bot, 0], [px, p_top, 0], color=col_s, stroke_width=1.4, dash_length=0.06).set_stroke(
                        opacity=0.6
                    )
                )
                probe_labels.add(self._fit_text(lbl_s, 12, col_s).move_to([px, p_top + 0.14, 0.0]))
                probe_indices.append(idx)
                probe_colors.append(col_s)
            else:
                dots.add(Dot([px, py, 0.0], radius=0.038, color=dim_col))

        t_demo = ValueTracker(0.0)
        mouth_2d = mouth_xy[:2]
        last_q3 = [-1]

        def update_act3_demo(_mob):
            t_now = float(t_demo.get_value())
            self._update_voice_cue(voice_arcs, lower_lip, mouth_xy, t_now, scale=0.82)

            cur_xy, _, comp = self.model.evaluate_particles(
                rest_xy, mouth_2d, t_now, amp_scale=0.30, r0=0.40
            )
            for idx, dot in enumerate(dots):
                dot.move_to([cur_xy[idx, 0], cur_xy[idx, 1], 0.0])
                if idx in probe_map:
                    continue
                c_val = float(comp[idx])
                if c_val >= 0.04:
                    dot.set_color(interpolate_color(dim_col, ORANGE, min(c_val * 1.4, 1.0)))
                elif c_val <= -0.04:
                    dot.set_color(interpolate_color(dim_col, TEAL_A, min(-c_val * 1.4, 1.0)))
                else:
                    dot.set_color(dim_col)

            for k, p_idx in enumerate(probe_indices):
                probe_halos[k].move_to([cur_xy[p_idx, 0], cur_xy[p_idx, 1], 0.0])

            q_step = int(round(t_now * 20.0))
            if q_step != last_q3[0]:
                last_q3[0] = q_step
                demo_clock.become(
                    self._fit_text(f"Time T = {t_now:.2f} s", 14, YELLOW_C, max_width=2.2).move_to(
                        [4.95, demo_cy + 0.86, 0.0]
                    )
                )

        # Beat 1: Build the conceptual Wave Equation diagram (Inputs -> Wave Equation -> Answer)
        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            LaggedStart(*(FadeIn(c, shift=RIGHT * 0.12) for c in input_cards), lag_ratio=0.16),
            run_time=1.0,
        )
        self.play(
            LaggedStart(*(GrowArrow(a) for a in in_arrows), lag_ratio=0.12),
            FadeIn(engine_group, scale=0.95),
            run_time=1.1,
        )
        self.play(
            GrowArrow(out_arrow),
            FadeIn(output_group, shift=RIGHT * 0.12),
            run_time=0.9,
        )

        # Beat 2: Run the multi-distance live demonstration underneath!
        self.play(
            FadeIn(demo_box),
            FadeIn(demo_hdr),
            FadeIn(demo_clock),
            FadeIn(person),
            FadeIn(dots),
            Create(probe_pins),
            Create(probe_halos),
            FadeIn(probe_labels),
            run_time=1.1,
        )

        demo_driver = VGroup(dots, probe_halos, voice_arcs, lower_lip)
        demo_driver.add_updater(update_act3_demo)
        self.play(t_demo.animate.set_value(5.3), run_time=4.4, rate_func=linear)
        demo_driver.remove_updater(update_act3_demo)
        update_act3_demo(demo_driver)

        # Closing bridge takeaway connecting everyday voice in air to water & underground rock!
        summary_strip = VGroup(
            RoundedRectangle(
                width=12.4,
                height=0.54,
                corner_radius=0.10,
                fill_color="#111A29",
                fill_opacity=0.96,
                stroke_color=TEAL_B,
                stroke_width=1.7,
            ),
            self._fit_text(
                "Whether it is a voice in AIR, a sound ping in WATER, or an echo deep in ROCK — the Wave Equation predicts every particle!",
                15,
                YELLOW_C,
                max_width=12.0,
            ),
        )
        summary_strip[1].move_to(summary_strip[0])
        summary_strip.move_to([0.0, -3.32, 0.0])

        self.play(FadeIn(summary_strip, shift=UP * 0.08), run_time=0.9)
        self.wait(3.0)
