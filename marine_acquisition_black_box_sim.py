"""General-audience animation: Marine Seismic Acquisition & the Subsurface Black Box.

Shows a seismic survey boat towing a sound source and a 10-receiver hydrophone
cable over an opaque underground "Black Box". Sound waves go down into the
black box, faint echoes return to the receivers, and the shipboard screen builds
the 10 recorded wiggle traces — emphasizing that this recorded data is the ONLY
clue we have to reveal the hidden rock layers beneath the seafloor.

Render command:
    manim -pql marine_acquisition_black_box_sim.py MarineAcquisitionBlackBox
"""

from manim import *
import numpy as np


# =============================================================================
# SYNTHETIC MARINE SHOT-GATHER GENERATOR
# =============================================================================
class MarineSurveyData:
    """Precomputes a realistic 10-channel marine shot gather from hidden layers."""

    def __init__(self, n_rec: int = 10, nt: int = 360, dt: float = 0.0035):
        self.n_rec = n_rec
        self.nt = nt
        self.dt = dt
        self.t = np.arange(nt) * dt  # 0.00 to ~1.26 s two-way time
        self.t_max = float(self.t[-1])

        # Receiver offsets behind the source (meters)
        self.offsets = np.linspace(120.0, 1100.0, n_rec)

        # Hidden subsurface reflection events: (zero-offset time t0, v_rms, reflection amplitude)
        # Event 1: Seafloor reflection; Events 2 & 3: Mystery boundaries inside the Black Box
        self.events = [
            (0.26, 1500.0, +0.55),
            (0.58, 2050.0, -0.38),
            (0.88, 2550.0, +0.46),
        ]

        self.traces = np.zeros((n_rec, nt), dtype=np.float64)
        self.arrival_times = np.zeros((len(self.events), n_rec), dtype=np.float64)

        rng = np.random.default_rng(11)
        f0 = 20.0
        for r_idx, x_off in enumerate(self.offsets):
            trace = 0.012 * rng.standard_normal(nt)
            for e_idx, (t0, v_rms, amp) in enumerate(self.events):
                t_arr = float(np.sqrt(t0 ** 2 + (x_off / v_rms) ** 2))
                self.arrival_times[e_idx, r_idx] = t_arr
                # Mild spherical spreading decay with travel time
                spreading = (t0 / t_arr) ** 0.75
                arg = (np.pi * f0 * (self.t - t_arr)) ** 2
                wavelet = (1.0 - 2.0 * arg) * np.exp(-arg)
                trace += amp * spreading * wavelet
            self.traces[r_idx] = trace

        self.max_amp = float(np.max(np.abs(self.traces))) + 1e-12


# =============================================================================
# MAIN MANIM SCENE
# =============================================================================
class MarineAcquisitionBlackBox(Scene):
    """Marine seismic boat over a Subsurface Black Box recording our only clue."""

    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.survey = MarineSurveyData()

        # ---------------------------------------------------------------------
        # 1. Title & Header
        # ---------------------------------------------------------------------
        title = self._fit_text(
            "Marine Seismic Acquisition: Peering Into a Black Box", 29, BLUE_B
        ).to_edge(UP, buff=0.22)
        subtitle = self._fit_text(
            "A survey boat sends sound down and listens for echoes — because we cannot see through solid rock.",
            17, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.10)

        # ---------------------------------------------------------------------
        # 2. Left Cross-Section: Ocean + Boat + Streamer + Subsurface Black Box
        # ---------------------------------------------------------------------
        sec_left, sec_right = -6.50, -0.35
        sec_w = sec_right - sec_left
        sea_y = 1.15
        seabed_y = -0.32
        bot_y = -2.68
        sec_cx = 0.5 * (sec_left + sec_right)

        # Ocean water layer
        water_rect = Rectangle(
            width=sec_w, height=sea_y - seabed_y,
            fill_color="#0F3556", fill_opacity=0.95, stroke_width=0,
        ).move_to([sec_cx, 0.5 * (sea_y + seabed_y), 0])

        # Gently rippling sea surface
        sea_xs = np.linspace(sec_left, sec_right, 140)
        sea_surface = VMobject(stroke_color=BLUE_B, stroke_width=2.4)
        sea_surface.set_points_as_corners(
            np.column_stack([sea_xs, sea_y + 0.032 * np.sin(5.2 * (sea_xs - sec_left)), np.zeros_like(sea_xs)])
        )

        # Seismic Survey Boat (sailing left, towing source & streamer to the right)
        boat_x = -5.72
        hull = Polygon(
            [boat_x - 0.60, sea_y + 0.24, 0],
            [boat_x + 0.54, sea_y + 0.24, 0],
            [boat_x + 0.42, sea_y - 0.03, 0],
            [boat_x - 0.42, sea_y - 0.03, 0],
            fill_color="#E2E8F0", fill_opacity=1.0, stroke_color=WHITE, stroke_width=1.5,
        )
        stripe = Line(
            [boat_x - 0.46, sea_y + 0.05, 0], [boat_x + 0.45, sea_y + 0.05, 0],
            color=RED_C, stroke_width=3.2,
        )
        cabin = Rectangle(
            width=0.42, height=0.22,
            fill_color="#94A3B8", fill_opacity=1.0, stroke_color=WHITE, stroke_width=1.2,
        ).move_to([boat_x - 0.08, sea_y + 0.35, 0])
        bridge_win = Rectangle(
            width=0.26, height=0.075,
            fill_color="#1E293B", fill_opacity=1.0, stroke_width=0,
        ).move_to([boat_x - 0.10, sea_y + 0.375, 0])
        mast = VGroup(
            Line([boat_x - 0.08, sea_y + 0.46, 0], [boat_x - 0.08, sea_y + 0.66, 0], color=GREY_A, stroke_width=1.6),
            Line([boat_x - 0.19, sea_y + 0.59, 0], [boat_x + 0.03, sea_y + 0.59, 0], color=GREY_A, stroke_width=1.4),
        )
        boat_lbl = self._fit_text("Seismic Boat", 14, WHITE).move_to([boat_x - 0.04, sea_y + 0.84, 0])
        vessel = VGroup(hull, stripe, cabin, bridge_win, mast, boat_lbl)

        # Towed Sound Source (Airgun) & 10-Hydrophone Streamer Cable
        stern_pt = np.array([boat_x + 0.48, sea_y + 0.05, 0.0])
        src_pt = np.array([-4.78, sea_y - 0.30, 0.0])
        rec_xs = np.linspace(-4.08, -0.68, self.survey.n_rec)
        rec_y = sea_y - 0.26
        rec_pts = [np.array([rx, rec_y, 0.0]) for rx in rec_xs]

        src_cable = Line(stern_pt, src_pt, color=YELLOW_C, stroke_width=1.7)
        src_ring = Circle(
            radius=0.11, stroke_color=YELLOW_C, stroke_width=1.8,
            fill_color=YELLOW_C, fill_opacity=0.25,
        ).move_to(src_pt)
        src_dot = Dot(src_pt, radius=0.055, color=YELLOW_C)
        src_lbl = self._fit_text("Sound Source", 12, YELLOW_C).move_to([src_pt[0] - 0.12, src_pt[1] - 0.25, 0])

        streamer_cable = VMobject(stroke_color=TEAL_A, stroke_width=1.8)
        streamer_cable.set_points_as_corners([stern_pt, np.array([rec_xs[0] - 0.20, rec_y, 0.0]), *rec_pts])
        hydrophones = VGroup(*[
            Dot(pt, radius=0.046, color=YELLOW_C if idx < 2 else TEAL_A)
            for idx, pt in enumerate(rec_pts)
        ])
        rec_flashes = VGroup(*[
            Circle(radius=0.12, stroke_color=WHITE, stroke_width=2.0, fill_color=YELLOW_C, fill_opacity=0.3)
            .move_to(pt).set_opacity(0.0)
            for pt in rec_pts
        ])
        r1_tag = self._fit_text("R1", 12, YELLOW_C).next_to(rec_pts[0], DOWN, buff=0.07)
        r5_tag = self._fit_text("R5", 12, TEAL_A).next_to(rec_pts[4], DOWN, buff=0.07)
        r10_tag = self._fit_text("R10", 12, TEAL_A).next_to(rec_pts[-1], DOWN, buff=0.07)
        streamer_lbl = self._fit_text("Towed Hydrophone Receivers (R1 - R10)", 13, TEAL_A, max_width=3.6)
        streamer_lbl.move_to([0.5 * (rec_xs[0] + rec_xs[-1]), sea_y + 0.30, 0])

        towed_gear = VGroup(
            src_cable, streamer_cable, src_ring, src_dot, src_lbl,
            hydrophones, r1_tag, r5_tag, r10_tag, streamer_lbl,
        )

        # Subsurface Black Box (everything below the seafloor)
        black_box_rect = Rectangle(
            width=sec_w, height=seabed_y - bot_y,
            fill_color="#05070B", fill_opacity=0.98,
            stroke_color=GREY_B, stroke_width=2.0,
        ).move_to([sec_cx, 0.5 * (seabed_y + bot_y), 0])

        hatch_lines = VGroup(*[
            Line(
                [sec_left + offset, seabed_y - 0.04, 0],
                [max(sec_left + 0.04, sec_left + offset - 1.25), bot_y + 0.04, 0],
                stroke_color=GREY_C, stroke_width=1.0, stroke_opacity=0.13,
            )
            for offset in np.linspace(0.65, sec_w - 0.10, 10)
        ])
        q_left = self._fit_text("?", 48, GREY_D).move_to([sec_left + 0.80, 0.5 * (seabed_y + bot_y), 0])
        q_right = self._fit_text("?", 48, GREY_D).move_to([sec_right - 0.80, 0.5 * (seabed_y + bot_y), 0])
        bb_title = self._fit_text("SUBSURFACE BLACK BOX", 21, WHITE, max_width=4.6).move_to(
            [sec_cx, 0.5 * (seabed_y + bot_y) + 0.25, 0]
        )
        bb_sub = self._fit_text("Hidden Rock Layers — Cannot See Inside!", 15, YELLOW_C, max_width=4.6).move_to(
            [sec_cx, 0.5 * (seabed_y + bot_y) - 0.28, 0]
        )
        seabed_line = Line([sec_left, seabed_y, 0], [sec_right, seabed_y, 0], color=GREY_A, stroke_width=2.2)
        seabed_lbl = self._fit_text("Seafloor", 13, GREY_A).move_to([sec_left + 0.55, seabed_y + 0.16, 0])
        outer_frame = Rectangle(
            width=sec_w, height=sea_y - bot_y,
            fill_opacity=0.0, stroke_color=GREY_B, stroke_width=1.8,
        ).move_to([sec_cx, 0.5 * (sea_y + bot_y), 0])

        black_box_group = VGroup(black_box_rect, hatch_lines, q_left, q_right, bb_title, bb_sub)

        # ---------------------------------------------------------------------
        # 3. Right Panel: Recorded Seismic Data (10 Receiver Wiggle Traces)
        # ---------------------------------------------------------------------
        rec_left, rec_right = 1.90, 6.35
        rec_top, rec_bot = 1.15, -2.68
        rec_panel_cx = 0.5 * (rec_left + rec_right)
        rec_panel_w = rec_right - rec_left
        rec_panel_h = rec_top - rec_bot

        panel_bg = Rectangle(
            width=rec_panel_w + 0.65, height=rec_panel_h + 0.22,
            fill_color="#0e1420", fill_opacity=0.94,
            stroke_color=GREY_B, stroke_width=1.6,
        ).move_to([rec_panel_cx, 0.5 * (rec_top + rec_bot), 0])

        panel_hdr = self._fit_text("Recorded Seismic Data (R1 - R10)", 18, YELLOW_C, max_width=5.1).move_to(
            [rec_panel_cx, rec_top + 0.74, 0]
        )
        panel_sub = self._fit_text("Echo wiggles vs. Listening Time", 13, GREY_B, max_width=5.0).move_to(
            [rec_panel_cx, rec_top + 0.46, 0]
        )

        # Downward time axis on the left of the recording panel
        time_axis = NumberLine(
            x_range=[0.0, 1.2, 0.4],
            length=rec_panel_h,
            rotation=-PI / 2,
            include_numbers=True,
            include_tip=False,
            label_direction=LEFT,
            font_size=14,
            decimal_number_config={"num_decimal_places": 1},
        )
        time_axis.shift(np.array([rec_left - 0.38, rec_top, 0]) - time_axis.n2p(0.0))
        time_lbl = self._fit_text("Time (s)", 14, GREY_A).rotate(PI / 2).next_to(time_axis, LEFT, buff=0.12)

        col_xs = np.linspace(rec_left + 0.08, rec_right - 0.08, self.survey.n_rec)
        col_dx = col_xs[1] - col_xs[0]
        baselines = VGroup()
        col_labels = VGroup()
        full_pts_list = []
        live_curves = VGroup()

        for idx, cx in enumerate(col_xs):
            col = YELLOW_C if idx < 2 else TEAL_A
            baselines.add(Line([cx, rec_top, 0], [cx, rec_bot, 0], stroke_width=0.7, stroke_opacity=0.22, color=GREY_B))
            col_labels.add(self._fit_text(f"R{idx + 1}", 12, col).move_to([cx, rec_top + 0.21, 0]))

            ys = rec_top - (self.survey.t / self.survey.t_max) * rec_panel_h
            xs = cx + (self.survey.traces[idx] / self.survey.max_amp) * (col_dx * 0.58)
            pts = np.column_stack([xs, ys, np.zeros_like(ys)])
            full_pts_list.append(pts)

            curve = VMobject(stroke_color=col, stroke_width=2.0)
            curve.set_points_as_corners([pts[0], pts[0]])
            live_curves.add(curve)

        playhead = Line(
            [rec_left - 0.25, rec_top, 0], [rec_right + 0.25, rec_top, 0],
            stroke_color=YELLOW_C, stroke_width=1.4, stroke_opacity=0.75,
        )
        gather_panel = VGroup(panel_bg, panel_hdr, panel_sub, time_axis, time_lbl, baselines, col_labels)

        # ---------------------------------------------------------------------
        # 4. Live Acoustic Wavefronts (Water Column Only — Clipped Above Black Box!)
        # ---------------------------------------------------------------------
        down_wave_curves = VGroup(*[VMobject(stroke_color=YELLOW_C, stroke_width=2.8) for _ in range(2)])
        up_wave_curves = VGroup(*[VMobject(stroke_color=TEAL_A, stroke_width=2.5) for _ in range(3)])

        def clipped_water_arc_points(center_xy: tuple[float, float], radius: float, n_pts: int = 90):
            """Sample a circle and keep ONLY points strictly inside the water column."""
            if radius <= 0.05:
                return None
            angles = np.linspace(0.0, 2.0 * np.pi, n_pts)
            xs = center_xy[0] + radius * np.cos(angles)
            ys = center_xy[1] + radius * np.sin(angles)
            mask = (xs >= sec_left + 0.03) & (xs <= sec_right - 0.03) & (ys <= sea_y - 0.02) & (ys >= seabed_y + 0.01)
            if np.count_nonzero(mask) < 3:
                return None
            # Keep the longest contiguous segment inside the water rectangle
            idx_true = np.where(mask)[0]
            splits = np.where(np.diff(idx_true) > 1)[0] + 1
            runs = np.split(idx_true, splits)
            best = max(runs, key=len)
            if len(best) < 3:
                return None
            return np.column_stack([xs[best], ys[best], np.zeros(len(best))])

        sim_clock = ValueTracker(0.0)
        driver = VectorizedPoint()
        self.add(driver)

        def update_acquisition(_mob):
            t_cur = sim_clock.get_value()  # 0.0 -> survey.t_max (~1.26 s)

            # A. Downgoing source wavefronts expanding from airgun into the Black Box
            water_speed_vis = 4.4  # visual units / s in water
            for k, w_mob in enumerate(down_wave_curves):
                dt_w = t_cur - 0.05 * k
                r_down = water_speed_vis * dt_w
                pts = clipped_water_arc_points((src_pt[0], src_pt[1]), r_down)
                if pts is not None and 0.0 < dt_w < 0.70:
                    fade = float(np.clip(1.0 - dt_w / 0.70, 0.0, 1.0))
                    w_mob.set_points_as_corners(pts)
                    w_mob.set_stroke(opacity=0.85 * fade)
                else:
                    w_mob.set_stroke(opacity=0.0)

            # B. Upgoing reflected wavefronts emerging OUT of the Black Box toward R1-R10
            # Virtual image sources below the seafloor timed to hit R1..R10 with realistic moveout
            image_sources = [
                (-4.78, seabed_y - 0.35, 0.14, YELLOW_C),
                (-4.58, seabed_y - 0.95, 0.40, TEAL_A),
                (-4.38, seabed_y - 1.45, 0.68, TEAL_B),
            ]
            for (ix, iy, t_launch, col), u_mob in zip(image_sources, up_wave_curves):
                dt_u = t_cur - t_launch
                r_up = 7.2 * dt_u
                pts = clipped_water_arc_points((ix, iy), r_up)
                if pts is not None and 0.0 < dt_u < 0.72:
                    fade = float(np.clip(1.0 - dt_u / 0.72, 0.0, 1.0))
                    u_mob.set_points_as_corners(pts)
                    u_mob.set_stroke(color=col, opacity=0.80 * fade)
                else:
                    u_mob.set_stroke(opacity=0.0)

            # C. Flash hydrophones R1-R10 whenever an echo arrives at that receiver!
            for r_idx in range(self.survey.n_rec):
                glow = 0.0
                for e_idx in range(len(self.survey.events)):
                    dt_hit = abs(t_cur - self.survey.arrival_times[e_idx, r_idx])
                    if dt_hit < 0.045:
                        glow = max(glow, float(np.exp(-((dt_hit / 0.022) ** 2))))
                rec_flashes[r_idx].set_opacity(0.9 * glow)

            # D. Draw the 10 Recorded Seismic Traces downward in real time
            frac = float(np.clip(t_cur / self.survey.t_max, 0.0, 1.0))
            n_vis = max(2, int(round(frac * self.survey.nt)))
            for pts, curve in zip(full_pts_list, live_curves):
                curve.set_points_as_corners(pts[:n_vis])
            playhead.set_y(rec_top - frac * rec_panel_h)

        update_acquisition(driver)

        # ---------------------------------------------------------------------
        # 5. Animate the Scene!
        # ---------------------------------------------------------------------
        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(water_rect), Create(sea_surface), FadeIn(vessel),
            FadeIn(seabed_line), FadeIn(seabed_lbl),
            FadeIn(black_box_group), FadeIn(outer_frame),
            run_time=1.2,
        )
        self.play(
            FadeIn(towed_gear),
            FadeIn(gather_panel),
            FadeIn(playhead),
            run_time=1.0,
        )
        self.add(down_wave_curves, up_wave_curves, rec_flashes, live_curves)

        # Fire the airgun source & record the returning echoes!
        self.play(Flash(src_pt, color=YELLOW_C, flash_radius=0.30), run_time=0.45)

        driver.add_updater(update_acquisition)
        self.play(sim_clock.animate.set_value(self.survey.t_max), run_time=6.4, rate_func=linear)
        driver.remove_updater(update_acquisition)
        update_acquisition(driver)

        self.play(
            FadeOut(down_wave_curves), FadeOut(up_wave_curves), FadeOut(playhead),
            run_time=0.4,
        )

        # ---------------------------------------------------------------------
        # 6. Final Emphasis: "This recorded data is the ONLY thing we have!"
        # ---------------------------------------------------------------------
        only_clue_box = SurroundingRectangle(
            panel_bg, color=YELLOW_C, buff=0.06, corner_radius=0.08, stroke_width=2.8
        )
        only_badge = VGroup(
            RoundedRectangle(
                width=2.55, height=0.40, corner_radius=0.08,
                fill_color="#2A210B", fill_opacity=0.96, stroke_color=YELLOW_C, stroke_width=1.6,
            ),
            self._fit_text("OUR ONLY CLUE!", 15, YELLOW_C, max_width=2.35),
        ).move_to([rec_panel_cx, rec_bot + 0.28, 0])

        bridge_arrow = Arrow(
            [0.62, -1.55, 0], [sec_right + 0.08, -1.55, 0],
            buff=0.04, color=YELLOW_C, stroke_width=3.2,
        )
        bridge_lbl = self._fit_text("Unlock?", 13, YELLOW_C).next_to(bridge_arrow, UP, buff=0.06)

        takeaway = self._fit_text(
            "This recorded seismic data is the ONLY thing we have to reveal the hidden layers!",
            19, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.38, 0])

        self.play(
            Create(only_clue_box),
            FadeIn(only_badge, scale=1.08),
            GrowArrow(bridge_arrow),
            FadeIn(bridge_lbl),
            Indicate(q_left, color=YELLOW_C),
            Indicate(q_right, color=YELLOW_C),
            FadeIn(takeaway),
            run_time=1.4,
        )
        self.wait(3.2)

    @staticmethod
    def _fit_text(content: str, font_size: int = 22, color=WHITE, max_width: float = 12.2) -> Text:
        txt = Text(content, font_size=font_size, color=color)
        if txt.width > max_width:
            txt.scale_to_fit_width(max_width)
        return txt
