"""General-audience animation: Two Ways to Look at Recorded Seismic Traces.

Takes the exact 10-receiver Recorded Seismic Data trace box (R1 - R10) from
``marine_acquisition_black_box_sim.py`` and contrasts the two fundamental ways
geophysicists look into those traces:
  1. The Wave Equation Approach (simulating full wavefields, amplitudes & phase)
  2. No Wave Equation — Tomography (picking arrival times & tracing geometric rays)
— highlighting the surprising fact that the second (no-wave-equation) approach
is the main practical way of looking into seismic data!

Render command:
    manim -pql two_trace_approaches_sim.py TwoTraceApproaches
"""

from manim import *
import numpy as np

from marine_acquisition_black_box_sim import MarineSurveyData


def build_marine_trace_box(
    survey: MarineSurveyData,
    rec_left: float = -5.85,
    rec_right: float = -1.65,
    rec_top: float = 1.15,
    rec_bot: float = -2.68,
) -> dict:
    """Rebuilds the exact 10-trace Recorded Seismic Data box from MarineAcquisitionBlackBox."""
    rec_panel_cx = 0.5 * (rec_left + rec_right)
    rec_panel_w = rec_right - rec_left
    rec_panel_h = rec_top - rec_bot

    def fit_text(content: str, font_size: int = 22, color=WHITE, max_width: float = 12.2) -> Text:
        txt = Text(content, font_size=font_size, color=color)
        if txt.width > max_width:
            txt.scale_to_fit_width(max_width)
        return txt

    panel_bg = Rectangle(
        width=rec_panel_w + 0.65,
        height=rec_panel_h + 0.22,
        fill_color="#0e1420",
        fill_opacity=0.94,
        stroke_color=GREY_B,
        stroke_width=1.6,
    ).move_to([rec_panel_cx, 0.5 * (rec_top + rec_bot), 0])

    panel_hdr = fit_text("Recorded Seismic Data (R1 - R10)", 18, YELLOW_C, max_width=4.9).move_to(
        [rec_panel_cx, rec_top + 0.82, 0]
    )
    panel_sub = fit_text("Echo wiggles vs. Listening Time", 13, GREY_B, max_width=4.8).move_to(
        [rec_panel_cx, rec_top + 0.54, 0]
    )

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
    time_axis.shift(np.array([rec_left - 0.36, rec_top, 0]) - time_axis.n2p(0.0))
    time_lbl = fit_text("Time (s)", 14, GREY_A).rotate(PI / 2).next_to(time_axis, LEFT, buff=0.11)

    col_xs = np.linspace(rec_left + 0.08, rec_right - 0.08, survey.n_rec)
    col_dx = col_xs[1] - col_xs[0]
    baselines = VGroup()
    col_labels = VGroup()
    trace_curves = VGroup()

    for idx, cx in enumerate(col_xs):
        col = YELLOW_C if idx < 2 else TEAL_A
        baselines.add(
            Line([cx, rec_top, 0], [cx, rec_bot, 0], stroke_width=0.7, stroke_opacity=0.22, color=GREY_B)
        )
        col_labels.add(fit_text(f"R{idx + 1}", 12, col).move_to([cx, rec_top + 0.29, 0]))

        ys = rec_top - (survey.t / survey.t_max) * rec_panel_h
        xs = cx + (survey.traces[idx] / survey.max_amp) * (col_dx * 0.58)
        pts = np.column_stack([xs, ys, np.zeros_like(ys)])

        curve = VMobject(stroke_color=col, stroke_width=2.0)
        curve.set_points_as_corners(pts)
        trace_curves.add(curve)

    clue_border = SurroundingRectangle(
        panel_bg, color=YELLOW_C, buff=0.05, corner_radius=0.08, stroke_width=2.2
    )

    frame_group = VGroup(panel_bg, panel_hdr, panel_sub, time_axis, time_lbl, baselines, col_labels)
    return {
        "frame": frame_group,
        "panel_bg": panel_bg,
        "traces": trace_curves,
        "clue_border": clue_border,
        "col_xs": col_xs,
        "rec_top": rec_top,
        "rec_bot": rec_bot,
        "rec_panel_h": rec_panel_h,
        "rec_panel_cx": rec_panel_cx,
    }


class TwoTraceApproaches(Scene):
    """Contrasts Wave-Equation vs. No-Wave-Equation (Tomography) views of the recorded traces."""

    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.survey = MarineSurveyData()

        # ---------------------------------------------------------------------
        # 1. Title & Subtitle
        # ---------------------------------------------------------------------
        title = self._fit_text(
            "Two Ways to Look at Recorded Seismic Traces", 29, BLUE_B
        ).to_edge(UP, buff=0.20)
        subtitle = self._fit_text(
            "Once we record these 10 surface wiggle traces, how do we unlock what lies underground?",
            17, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.08)

        # ---------------------------------------------------------------------
        # 2. Left Panel: Exact Recorded Seismic Data Trace Box from Marine Acquisition
        # ---------------------------------------------------------------------
        tbox = build_marine_trace_box(
            self.survey, rec_left=-5.82, rec_right=-1.68, rec_top=1.12, rec_bot=-2.66
        )
        panel_bg = tbox["panel_bg"]
        trace_Right_x = panel_bg.get_right()[0] + 0.08

        # Travel-time pick curves & dots overlaid on the trace box when introducing Tomography
        pick_overlays = VGroup()
        for e_idx in range(len(self.survey.events)):
            t_arrs = self.survey.arrival_times[e_idx]
            ys = tbox["rec_top"] - (t_arrs / self.survey.t_max) * tbox["rec_panel_h"]
            pts = np.column_stack([tbox["col_xs"], ys, np.zeros_like(ys)])
            p_line = DashedVMobject(
                VMobject().set_points_as_corners(pts),
                num_dashes=16,
                dashed_ratio=0.6,
            ).set_stroke(color=ORANGE, width=2.4, opacity=0.95)
            p_dots = VGroup(*[
                Dot([x, y, 0], radius=0.042, color=ORANGE) for x, y in zip(tbox["col_xs"], ys)
            ])
            pick_overlays.add(VGroup(p_line, p_dots))

        # ---------------------------------------------------------------------
        # 3. Card 1 (Top-Right): First — The Wave Equation Approach
        # ---------------------------------------------------------------------
        card_cx = 3.45
        card_w = 6.36

        c1_cy, c1_h = 1.48, 2.24
        c1_box = RoundedRectangle(
            width=card_w, height=c1_h, corner_radius=0.12,
            fill_color="#101928", fill_opacity=0.96,
            stroke_color=BLUE_B, stroke_width=2.2,
        ).move_to([card_cx, c1_cy, 0])

        c1_hdr = self._fit_text(
            "1. The Wave Equation Approach", 21, BLUE_B, max_width=5.9
        ).move_to([card_cx, c1_cy + 0.80, 0]).align_to(c1_box.get_left() + RIGHT * 0.24, LEFT)

        # Mini wavefield viewport inside Card 1
        wf_cx, wf_cy = 1.62, c1_cy - 0.22
        wf_w, wf_h = 2.32, 1.32
        wf_frame = Rectangle(
            width=wf_w, height=wf_h,
            fill_color="#09101C", fill_opacity=1.0,
            stroke_color=BLUE_D, stroke_width=1.4,
        ).move_to([wf_cx, wf_cy, 0])
        wf_layer_line = Line(
            [wf_cx - wf_w / 2, wf_cy - 0.14, 0],
            [wf_cx + wf_w / 2, wf_cy - 0.14, 0],
            color=TEAL_D, stroke_width=1.4,
        )
        wf_src = Dot([wf_cx - 0.45, wf_cy + wf_h / 2 - 0.12, 0], radius=0.05, color=YELLOW_C)

        # Clip expanding semi-circular wavefronts cleanly inside wf_frame
        wf_rings = VGroup(*[VMobject(stroke_color=BLUE_B, stroke_width=2.2) for _ in range(3)])
        wf_echo_rings = VGroup(*[VMobject(stroke_color=TEAL_A, stroke_width=2.0) for _ in range(2)])
        wf_phase = ValueTracker(0.0)

        def _set_clipped_box_circle(mob: VMobject, cx0: float, cy0: float, r: float) -> bool:
            mob.clear_points()
            if r <= 0.04:
                return False
            ang = np.linspace(-0.5 * np.pi, 1.5 * np.pi, 120)
            xs = cx0 + r * np.cos(ang)
            ys = cy0 + r * np.sin(ang)
            m = (
                (xs >= wf_cx - wf_w / 2 + 0.03)
                & (xs <= wf_cx + wf_w / 2 - 0.03)
                & (ys >= wf_cy - wf_h / 2 + 0.03)
                & (ys <= wf_cy + wf_h / 2 - 0.03)
            )
            if np.count_nonzero(m) < 3:
                return False
            idx = np.where(m)[0]
            runs = [seg for seg in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(seg) >= 3]
            if not runs:
                return False
            for seg in runs:
                pts = np.column_stack([xs[seg], ys[seg], np.zeros(len(seg))])
                mob.start_new_path(pts[0])
                mob.add_points_as_corners(pts[1:])
            return True

        def update_mini_wavefield(_mob):
            p = float(wf_phase.get_value())
            sx, sy = wf_src.get_center()[:2]
            for k, ring in enumerate(wf_rings):
                rk = 1.65 * (p - 0.18 * k)
                if 0.0 < rk < 2.2 and _set_clipped_box_circle(ring, sx, sy, rk):
                    fade = float(np.clip(1.0 - rk / 2.2, 0.25, 1.0))
                    ring.set_stroke(opacity=0.88 * fade)
                else:
                    ring.set_stroke(opacity=0.0)
            # Upgoing reflected wavefronts from virtual mirror source below interface
            mir_y = 2.0 * (wf_cy - 0.14) - sy
            for k, ering in enumerate(wf_echo_rings):
                rk = 1.65 * (p - 0.34 - 0.18 * k)
                if rk > abs(wf_cy - 0.14 - mir_y) and rk < 2.1 and _set_clipped_box_circle(ering, sx, mir_y, rk):
                    ering.set_stroke(opacity=0.78)
                else:
                    ering.set_stroke(opacity=0.0)

        wf_eq = MathTex(
            r"\frac{\partial^2 u}{\partial t^2} = v^2 \nabla^2 u",
            font_size=24, color=BLUE_A,
        )
        c1_bullets = VGroup(
            wf_eq,
            self._fit_text("• Simulates full wave physics", 15, GREY_A, max_width=3.45),
            self._fit_text("• Models every wiggle & echo", 15, GREY_A, max_width=3.45),
            self._fit_text("• Physically complete, heavy cost", 14, GREY_B, max_width=3.45),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.13).move_to([4.68, c1_cy - 0.20, 0])

        wf_live_group = VGroup(wf_rings, wf_echo_rings)
        wf_phase.set_value(0.72)
        update_mini_wavefield(wf_live_group)

        card1_static = VGroup(c1_box, c1_hdr, wf_frame, wf_layer_line, wf_src, c1_bullets)

        arrow_1 = Arrow(
            [trace_Right_x, 0.35, 0],
            [c1_box.get_left()[0] - 0.06, c1_cy, 0],
            buff=0.04, color=BLUE_B, stroke_width=3.2,
        )

        # ---------------------------------------------------------------------
        # 4. Card 2 (Bottom-Right): Second — No Wave Equation (Tomography)
        # ---------------------------------------------------------------------
        c2_cy, c2_h = -1.42, 2.32
        c2_box = RoundedRectangle(
            width=card_w, height=c2_h, corner_radius=0.12,
            fill_color="#141A24", fill_opacity=0.96,
            stroke_color=ORANGE, stroke_width=2.2,
        ).move_to([card_cx, c2_cy, 0])

        c2_hdr = self._fit_text(
            "2. No Wave Equation (Tomography)", 21, ORANGE, max_width=5.9
        ).move_to([card_cx, c2_cy + 0.82, 0]).align_to(c2_box.get_left() + RIGHT * 0.24, LEFT)

        # Mini travel-time tomography cell grid + ray paths inside Card 2
        tm_cx, tm_cy = 1.62, c2_cy - 0.22
        tm_w, tm_h = 2.32, 1.34
        n_gr, n_gc = 4, 6
        cw, ch = tm_w / n_gc, tm_h / n_gr
        cell_palette = [
            ["#1B365D", "#1E3F66", "#23496D", "#1E3F66", "#1B365D", "#183052"],
            ["#244D70", "#2E6B7E", "#3D8C84", "#357B82", "#265373", "#214669"],
            ["#2D5E78", "#4A8F6E", "#8A6D2F", "#7A622D", "#3B7574", "#2B5973"],
            ["#1F3B5C", "#294D6A", "#386375", "#345C71", "#264865", "#1D3654"],
        ]
        tomo_cells = VGroup()
        x0_tm = tm_cx - tm_w / 2
        y0_tm = tm_cy + tm_h / 2
        for r in range(n_gr):
            for c in range(n_gc):
                cell = Rectangle(
                    width=cw, height=ch,
                    fill_color=cell_palette[r][c], fill_opacity=0.92,
                    stroke_color=GREY_D, stroke_width=0.9,
                ).move_to([x0_tm + (c + 0.5) * cw, y0_tm - (r + 0.5) * ch, 0])
                tomo_cells.add(cell)

        tomo_border = Rectangle(
            width=tm_w, height=tm_h, fill_opacity=0.0, stroke_color=ORANGE, stroke_width=1.4
        ).move_to([tm_cx, tm_cy, 0])

        tm_src_pt = np.array([x0_tm + 0.24, y0_tm - 0.08, 0.0])
        tm_src = Dot(tm_src_pt, radius=0.052, color=YELLOW_C)
        tm_rec_xs = np.linspace(x0_tm + 0.72, x0_tm + tm_w - 0.18, 4)
        tm_recs = VGroup(*[
            Triangle(fill_color=TEAL_A, fill_opacity=1.0, stroke_width=0)
            .scale(0.055).rotate(PI).move_to([rx, y0_tm - 0.06, 0])
            for rx in tm_rec_xs
        ])

        # Curved / refracted tomography rays through the velocity grid
        tomo_rays = VGroup()
        ray_depths = [0.42, 0.72, 0.98, 1.18]
        for rx, dp in zip(tm_rec_xs, ray_depths):
            u_s = np.linspace(0.0, 1.0, 28)
            rxs = (1.0 - u_s) * tm_src_pt[0] + u_s * rx
            rys = (y0_tm - 0.08) - dp * np.sin(np.pi * u_s)
            ray = VMobject(stroke_color=YELLOW_C, stroke_width=2.1)
            ray.set_points_as_corners(np.column_stack([rxs, rys, np.zeros_like(u_s)]))
            tomo_rays.add(ray)

        tomo_formula = MathTex(
            r"t = \int_{\text{ray}} \frac{ds}{v(x,z)}",
            font_size=22, color=YELLOW_B,
        )
        c2_bullets = VGroup(
            tomo_formula,
            self._fit_text("• No wave equation solved!", 15, ORANGE, max_width=3.45),
            self._fit_text("• Uses arrival times & ray paths", 15, GREY_A, max_width=3.45),
            self._fit_text("• Maps rock speed across cells", 15, GREY_A, max_width=3.45),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.13).move_to([4.68, c2_cy - 0.20, 0])

        card2_static = VGroup(c2_box, c2_hdr, tomo_cells, tomo_border, tm_src, tm_recs, c2_bullets)

        arrow_2 = Arrow(
            [trace_Right_x, -1.25, 0],
            [c2_box.get_left()[0] - 0.06, c2_cy, 0],
            buff=0.04, color=ORANGE, stroke_width=3.2,
        )

        # ---------------------------------------------------------------------
        # 5. Animate the Scene Step-by-Step!
        # ---------------------------------------------------------------------
        # Beat 1: Recorded Trace Box from Marine Acquisition
        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(tbox["frame"]),
            LaggedStart(*(Create(c) for c in tbox["traces"]), lag_ratio=0.06),
            Create(tbox["clue_border"]),
            run_time=1.5,
        )
        self.wait(1.8)

        # Beat 2: Approach 1 — The Wave Equation Approach
        wf_phase.set_value(0.05)
        update_mini_wavefield(wf_live_group)
        self.play(
            GrowArrow(arrow_1),
            FadeIn(card1_static, shift=RIGHT * 0.12),
            run_time=1.1,
        )
        self.add(wf_live_group)
        wf_live_group.add_updater(update_mini_wavefield)
        self.play(wf_phase.animate.set_value(1.15), run_time=2.4, rate_func=linear)
        wf_live_group.remove_updater(update_mini_wavefield)
        wf_phase.set_value(0.82)
        update_mini_wavefield(wf_live_group)
        self.wait(1.8)

        # Beat 3: Approach 2 — No Wave Equation (Tomography)
        self.play(
            GrowArrow(arrow_2),
            FadeIn(card2_static, shift=RIGHT * 0.12),
            run_time=1.1,
        )
        self.play(
            LaggedStart(*(Create(r) for r in tomo_rays), lag_ratio=0.15),
            LaggedStart(*(FadeIn(p) for p in pick_overlays), lag_ratio=0.18),
            run_time=2.0,
        )
        self.wait(1.8)

        # Beat 4: The Surprising Twist — Approach #2 is the MAIN way of looking into it!
        c1_dim_veil = RoundedRectangle(
            width=card_w, height=c1_h, corner_radius=0.12,
            fill_color="#0b0f17", fill_opacity=0.42, stroke_width=0,
        ).move_to(c1_box)

        main_glow_box = SurroundingRectangle(
            c2_box, color=YELLOW_C, buff=0.06, corner_radius=0.14, stroke_width=3.6
        )
        main_badge_bg = RoundedRectangle(
            width=2.58, height=0.38, corner_radius=0.09,
            fill_color="#3B2A07", fill_opacity=0.98, stroke_color=YELLOW_C, stroke_width=1.8,
        )
        main_badge_txt = self._fit_text(
            "SURPRISINGLY: MAIN WAY!", 13, YELLOW_C, max_width=2.36
        ).move_to(main_badge_bg)
        main_badge = VGroup(main_badge_bg, main_badge_txt).move_to(
            [c2_box.get_right()[0] - 1.42, c2_box.get_top()[1] + 0.12, 0]
        )

        takeaway = self._fit_text(
            "Surprisingly, the No-Wave-Equation (Tomography) approach is the MAIN way we look into these traces!",
            19, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.40, 0])

        self.play(
            FadeIn(c1_dim_veil),
            arrow_1.animate.set_stroke(opacity=0.40),
            arrow_2.animate.set_color(YELLOW_C).set_stroke(width=4.4),
            Create(main_glow_box),
            FadeIn(main_badge, scale=1.12),
            FadeIn(takeaway, shift=UP * 0.08),
            run_time=1.4,
        )
        self.play(Indicate(c2_hdr, color=YELLOW_C, scale_factor=1.04), run_time=0.9)
        self.wait(3.2)

    @staticmethod
    def _fit_text(content: str, font_size: int = 22, color=WHITE, max_width: float = 12.2) -> Text:
        txt = Text(content, font_size=font_size, color=color)
        if txt.width > max_width:
            txt.scale_to_fit_width(max_width)
        return txt
