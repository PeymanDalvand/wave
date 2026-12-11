"""Narrative checkpoint & finale scenes for the Wave & Seismic Presentation.

Implements the three "Are We Happy Now?" story checkpoints:
  1. ``AreWeHappyNoiseBridge``:
       "Are we happy now that we have reflectivity everywhere? No — real field
        data has heavy noise! Solution: take 'photographs' of each underground
        line multiple times from different angles to cancel the noise."
  2. ``AreWeHappyMigrationBridge``:
       "Are we happy now after NMO stacking? No — curved humps and bowls
        (anticlines and synclines) appear bigger or smaller than true rock!
        We must move traces to their true locations — Migration."
  3. ``AreWeHappyFinalSurvey``:
       "Are we happy now? YES!" — reveals the completed, finished 2D seismic
        survey cross-section tying the calibration well and migrated anticline
        reservoir trap.

Render individual bridge scenes:
    manim -pql presentation_story_bridges_sim.py AreWeHappyNoiseBridge
    manim -pql presentation_story_bridges_sim.py AreWeHappyMigrationBridge
    manim -pql presentation_story_bridges_sim.py AreWeHappyFinalSurvey
"""

from manim import *
import numpy as np


def _fit_text(content: str, font_size: int = 22, color=WHITE, max_width: float = 12.4) -> Text:
    txt = Text(content, font_size=font_size, color=color)
    if txt.width > max_width:
        txt.scale_to_fit_width(max_width)
    return txt


# =============================================================================
# CHECKPOINT 1: "ARE WE HAPPY NOW?" -> NO, HEAVY NOISES -> MULTI-ANGLE PHOTOS
# =============================================================================
class AreWeHappyNoiseBridge(Scene):
    """Transitions from Full-Survey Reflectivity into Multi-Angle NMO & Stacking."""

    def construct(self):
        self.camera.background_color = "#0b0f17"

        q_title = _fit_text("Are We Happy Now?", 34, YELLOW_C).to_edge(UP, buff=0.20)
        q_sub = _fit_text(
            "We derived the Reflectivity Series across the whole seismic survey... are we done?",
            18, GREY_B, max_width=12.4,
        ).next_to(q_title, DOWN, buff=0.08)

        ans_title = _fit_text(
            "Are We Happy Now?   NO — Real Data Has Heavy Noise!", 31, RED_B
        ).to_edge(UP, buff=0.20)
        ans_sub = _fit_text(
            "Real field recordings are NOT clean and perfect — heavy random noise buries the true layer echoes!",
            17, ORANGE, max_width=12.4,
        ).next_to(ans_title, DOWN, buff=0.08)

        # Survey cross-section box
        sec_left, sec_right = -5.65, 5.65
        sec_top, sec_bot = 0.72, -2.28
        sec_w = sec_right - sec_left
        sec_h = sec_top - sec_bot
        inner_top, inner_bot = sec_top - 0.06, sec_bot + 0.06
        inner_h = inner_top - inner_bot

        sec_box = Rectangle(
            width=sec_w, height=sec_h,
            fill_color="#0c121d", fill_opacity=0.95,
            stroke_color=TEAL_B, stroke_width=1.8,
        ).move_to([0.0, 0.5 * (sec_top + sec_bot), 0])

        hdr_clean = _fit_text(
            "Idealized Survey Reflectivity (Looks Clean & Perfect...)", 15, TEAL_A, max_width=9.5
        ).move_to([0.0, sec_top + 0.34, 0])
        hdr_noisy = _fit_text(
            "Reality in the Field: Single Traces Are Flooded with Random Noise!", 15, RED_B, max_width=9.8
        ).move_to([0.0, sec_top + 0.34, 0])

        n_traces = 26
        nt = 220
        t_arr = np.linspace(0.0, 1.0, nt)
        xs_tr = np.linspace(sec_left + 0.32, sec_right - 0.32, n_traces)
        dx_tr = xs_tr[1] - xs_tr[0]
        interfaces = [0.26, 0.54, 0.78]
        amps = [-0.32, +0.56, -0.28]

        rng = np.random.default_rng(42)
        clean_signals = []
        noisy_signals = []
        trace_mobs = VGroup()

        # Zero-phase clean Ricker spikes vs heavy noisy traces
        for j, x0 in enumerate(xs_tr):
            u = j / (n_traces - 1)
            dip = 0.045 * np.sin(2.0 * np.pi * u) + 0.03 * u
            sig = np.zeros(nt, dtype=np.float64)
            for pos, amp in zip(interfaces, amps):
                arg = (np.pi * 28.0 * (t_arr - (pos + dip))) ** 2
                sig += amp * (1.0 - 2.0 * arg) * np.exp(-arg)
            noise = 0.34 * rng.standard_normal(nt)
            noise = np.convolve(noise, np.array([0.25, 0.5, 0.25]), mode="same")
            clean_signals.append(sig)
            noisy_signals.append(sig + noise)

            ys = inner_top - t_arr * inner_h
            xs = x0 + (sig / 0.65) * (dx_tr * 0.42)
            mob = VMobject(stroke_color=TEAL_A, stroke_width=1.7, stroke_opacity=0.88)
            mob.set_points_as_corners(np.column_stack([xs, ys, np.zeros(nt)]))
            trace_mobs.add(mob)

        # Beat 1: Show clean survey & ask "Are We Happy Now?"
        self.play(Write(q_title), FadeIn(q_sub), run_time=0.9)
        self.play(
            FadeIn(sec_box),
            FadeIn(hdr_clean),
            LaggedStart(*(Create(m) for m in trace_mobs), lag_ratio=0.02),
            run_time=1.3,
        )
        self.wait(1.8)

        # Beat 2: "NO! Real data has heavy noises!" -> morph clean traces into noisy traces
        noise_blend = ValueTracker(0.0)

        def update_noise(_mob):
            b = float(noise_blend.get_value())
            ys = inner_top - t_arr * inner_h
            col = interpolate_color(TEAL_A, ORANGE, b)
            for j, x0 in enumerate(xs_tr):
                cur = (1.0 - b) * clean_signals[j] + b * noisy_signals[j]
                xs = x0 + np.clip(cur / 0.85, -1.1, 1.1) * (dx_tr * 0.44)
                trace_mobs[j].set_points_as_corners(np.column_stack([xs, ys, np.zeros(nt)]))
                trace_mobs[j].set_stroke(color=col, opacity=0.82)

        trace_mobs.add_updater(update_noise)
        self.play(
            ReplacementTransform(q_title, ans_title),
            ReplacementTransform(q_sub, ans_sub),
            ReplacementTransform(hdr_clean, hdr_noisy),
            sec_box.animate.set_stroke(color=RED_B, width=2.0),
            noise_blend.animate.set_value(1.0),
            run_time=1.8,
        )
        trace_mobs.remove_updater(update_noise)
        update_noise(trace_mobs)
        self.wait(1.8)

        # Beat 3: Show how we beat the noise — Multi-angle "photographs" of each vertical line!
        focus_idx = 13
        fx = float(xs_tr[focus_idx])
        target_y = inner_top - 0.56 * inner_h

        cmp_line = DashedLine(
            [fx, sec_top, 0], [fx, sec_bot, 0],
            color=YELLOW_C, stroke_width=2.8, dash_length=0.08,
        )
        bounce_dot = Dot([fx, target_y, 0], radius=0.075, color=YELLOW_C)

        photo_rays = VGroup()
        for h_span, r_col in [(0.55, BLUE_B), (1.35, TEAL_A), (2.25, GREEN_B), (3.15, YELLOW_C)]:
            sx, rx = fx - h_span, fx + h_span
            s_dot = Dot([sx, sec_top + 0.10, 0], radius=0.055, color=r_col)
            r_tri = (
                Triangle(fill_color=r_col, fill_opacity=1.0, stroke_width=0)
                .scale(0.08).rotate(PI).move_to([rx, sec_top + 0.10, 0])
            )
            v_ray = VGroup(
                Arrow([sx, sec_top + 0.04, 0], [fx, target_y, 0], buff=0.04, color=r_col, stroke_width=2.8, max_tip_length_to_length_ratio=0.11),
                Arrow([fx, target_y, 0], [rx, sec_top + 0.04, 0], buff=0.04, color=r_col, stroke_width=2.8, max_tip_length_to_length_ratio=0.11),
                s_dot,
                r_tri,
            )
            photo_rays.add(v_ray)

        hdr_solution = _fit_text(
            "How We Beat Noise: Photograph Every Underground Line Multiple Times from Different Angles!",
            15, GREEN_B, max_width=10.8,
        ).move_to([0.0, sec_top + 0.42, 0])

        sol_banner = _fit_text(
            "Take multi-angle 'photographs' of each vertical line so random noise cancels out (NMO & Stacking)!",
            18, YELLOW_C, max_width=12.5,
        ).move_to([0.0, -3.22, 0])
        sol_box = SurroundingRectangle(
            sol_banner, color=YELLOW_C, buff=0.13, corner_radius=0.08, stroke_width=1.8
        )

        self.play(
            trace_mobs.animate.set_stroke(opacity=0.26),
            ReplacementTransform(hdr_noisy, hdr_solution),
            sec_box.animate.set_stroke(color=TEAL_A, width=2.0),
            Create(cmp_line),
            FadeIn(bounce_dot, scale=1.3),
            run_time=0.9,
        )
        self.play(
            LaggedStart(*(FadeIn(rg) for rg in photo_rays), lag_ratio=0.22),
            FadeIn(sol_banner),
            Create(sol_box),
            run_time=1.8,
        )
        self.wait(2.8)


# =============================================================================
# CHECKPOINT 2: "ARE WE HAPPY NOW?" -> NO, ANTICLINES & SYNCLINES DISTORTED!
# =============================================================================
class AreWeHappyMigrationBridge(Scene):
    """Transitions from NMO Stacked Section into Seismic Migration."""

    def construct(self):
        self.camera.background_color = "#0b0f17"

        q_title = _fit_text("Are We Happy Now?", 34, YELLOW_C).to_edge(UP, buff=0.18)
        q_sub = _fit_text(
            "Noise is gone and flat layers look crystal clear... are we finally done?",
            18, GREY_B, max_width=12.4,
        ).next_to(q_title, DOWN, buff=0.08)

        ans_title = _fit_text(
            "Are We Happy Now?   NO — Humps & Bowls Look Bigger or Smaller!", 29, ORANGE
        ).to_edge(UP, buff=0.18)
        ans_sub = _fit_text(
            "Curved structures (Anticlines & Synclines) bounce echoes sideways, distorting their size on the section!",
            16, GREY_A, max_width=12.5,
        ).next_to(ans_title, DOWN, buff=0.08)

        self.play(Write(q_title), FadeIn(q_sub), run_time=0.9)
        self.wait(1.6)
        self.play(
            ReplacementTransform(q_title, ans_title),
            ReplacementTransform(q_sub, ans_sub),
            run_time=0.9,
        )

        # Two side-by-side comparison panels: Left = Anticline (Hump), Right = Syncline (Bowl)
        p_w, p_h = 5.75, 3.25
        p_y = -0.58
        left_cx, right_cx = -3.22, 3.22

        def make_panel(cx: float, hdr: str, col):
            bg = RoundedRectangle(
                width=p_w, height=p_h, corner_radius=0.10,
                fill_color="#0d1422", fill_opacity=0.95,
                stroke_color=col, stroke_width=1.8,
            ).move_to([cx, p_y, 0])
            h_txt = _fit_text(hdr, 19, col, max_width=5.4).move_to([cx, p_y + p_h / 2 + 0.28, 0])
            return bg, h_txt

        l_bg, l_hdr = make_panel(left_cx, "Upward Hump (Anticline)", TEAL_A)
        r_bg, r_hdr = make_panel(right_cx, "Downward Bowl (Syncline)", BLUE_B)

        u = np.linspace(-1.0, 1.0, 160)
        xs_local = u * (p_w * 0.43)

        # --- Left Panel: Anticline (True dome vs. WIDER unmigrated image) ---
        y_base_l = p_y - 0.88
        y_true_anti = y_base_l + 1.38 * np.exp(-((u / 0.36) ** 2))
        y_unmig_anti = y_base_l + 1.38 * np.exp(-((u / 0.64) ** 2))  # Spread wider / bigger!

        true_anti_pts = np.column_stack([left_cx + xs_local, y_true_anti, np.zeros_like(u)])
        unmig_anti_pts = np.column_stack([left_cx + xs_local, y_unmig_anti, np.zeros_like(u)])

        true_anti_curve = DashedVMobject(
            VMobject().set_points_as_corners(true_anti_pts), num_dashes=28, dashed_ratio=0.62
        ).set_stroke(color=TEAL_A, width=3.0)
        unmig_anti_curve = VMobject(stroke_color=ORANGE, stroke_width=3.8).set_points_as_corners(unmig_anti_pts)

        anti_true_lbl = _fit_text("True Anticline", 13, TEAL_A).move_to([left_cx, y_base_l + 0.35, 0])
        anti_bad_lbl = _fit_text("Seismic Section: Shown BIGGER / WIDER!", 14, ORANGE, max_width=5.2).move_to(
            [left_cx, p_y - p_h / 2 + 0.24, 0]
        )

        # --- Right Panel: Syncline (True bowl vs. NARROWER / pinched unmigrated trough) ---
        y_top_r = p_y + 0.72
        y_true_syn = y_top_r - 1.35 * np.exp(-((u / 0.56) ** 2))
        y_unmig_syn = y_top_r - 1.35 * np.exp(-((u / 0.28) ** 2))  # Pinched narrower / smaller!

        true_syn_pts = np.column_stack([right_cx + xs_local, y_true_syn, np.zeros_like(u)])
        unmig_syn_pts = np.column_stack([right_cx + xs_local, y_unmig_syn, np.zeros_like(u)])

        true_syn_curve = DashedVMobject(
            VMobject().set_points_as_corners(true_syn_pts), num_dashes=28, dashed_ratio=0.62
        ).set_stroke(color=BLUE_B, width=3.0)
        unmig_syn_curve = VMobject(stroke_color=ORANGE, stroke_width=3.8).set_points_as_corners(unmig_syn_pts)

        syn_true_lbl = _fit_text("True Syncline", 13, BLUE_B).move_to([right_cx - 1.55, y_top_r - 0.52, 0])
        syn_bad_lbl = _fit_text("Seismic Section: Trough Shown SMALLER / PINCHED!", 14, ORANGE, max_width=5.3).move_to(
            [right_cx, p_y - p_h / 2 + 0.24, 0]
        )

        self.play(
            FadeIn(l_bg), FadeIn(l_hdr),
            FadeIn(r_bg), FadeIn(r_hdr),
            Create(true_anti_curve), FadeIn(anti_true_lbl),
            Create(true_syn_curve), FadeIn(syn_true_lbl),
            run_time=1.2,
        )
        self.play(
            Create(unmig_anti_curve), FadeIn(anti_bad_lbl),
            Create(unmig_syn_curve), FadeIn(syn_bad_lbl),
            run_time=1.3,
        )
        self.wait(2.0)

        # Beat 3: Show Migration moving the distorted traces back to their true locations!
        anti_arrows = VGroup(
            Arrow([left_cx - 1.65, y_base_l + 0.66, 0], [left_cx - 0.92, y_base_l + 0.66, 0], buff=0.03, color=YELLOW_C, stroke_width=3.2),
            Arrow([left_cx + 1.65, y_base_l + 0.66, 0], [left_cx + 0.92, y_base_l + 0.66, 0], buff=0.03, color=YELLOW_C, stroke_width=3.2),
        )
        syn_arrows = VGroup(
            Arrow([right_cx - 0.58, y_top_r - 0.72, 0], [right_cx - 1.22, y_top_r - 0.72, 0], buff=0.03, color=YELLOW_C, stroke_width=3.2),
            Arrow([right_cx + 0.58, y_top_r - 0.72, 0], [right_cx + 1.22, y_top_r - 0.72, 0], buff=0.03, color=YELLOW_C, stroke_width=3.2),
        )

        anti_fixed_curve = VMobject(stroke_color=GREEN_B, stroke_width=3.8).set_points_as_corners(true_anti_pts)
        syn_fixed_curve = VMobject(stroke_color=GREEN_B, stroke_width=3.8).set_points_as_corners(true_syn_pts)

        anti_ok_lbl = _fit_text("Moved Inward to True Anticline Size!", 14, GREEN_B, max_width=5.2).move_to(
            anti_bad_lbl
        )
        syn_ok_lbl = _fit_text("Moved Outward to True Syncline Size!", 14, GREEN_B, max_width=5.2).move_to(
            syn_bad_lbl
        )

        mig_banner = _fit_text(
            "Rectify by moving traces back to their true underground locations — this process is called MIGRATION!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.18, 0])
        mig_box = SurroundingRectangle(
            mig_banner, color=YELLOW_C, buff=0.13, corner_radius=0.08, stroke_width=1.8
        )

        self.play(
            GrowArrow(anti_arrows[0]), GrowArrow(anti_arrows[1]),
            GrowArrow(syn_arrows[0]), GrowArrow(syn_arrows[1]),
            FadeIn(mig_banner), Create(mig_box),
            run_time=1.0,
        )
        self.play(
            Transform(unmig_anti_curve, anti_fixed_curve),
            Transform(unmig_syn_curve, syn_fixed_curve),
            ReplacementTransform(anti_bad_lbl, anti_ok_lbl),
            ReplacementTransform(syn_bad_lbl, syn_ok_lbl),
            run_time=1.6,
            rate_func=smooth,
        )
        self.wait(2.8)


# =============================================================================
# CHECKPOINT 3 (GRAND FINALE): "ARE WE HAPPY NOW?" -> YES! FINISHED SURVEY!
# =============================================================================
class AreWeHappyFinalSurvey(Scene):
    """Final 'Are we happy now? YES!' reveal showing the completed seismic survey."""

    def construct(self):
        self.camera.background_color = "#0b0f17"

        q_title = _fit_text("Are We Happy Now?", 36, YELLOW_C).to_edge(UP, buff=0.20)
        q_sub = _fit_text(
            "De-blurred, noise-free stacked, and migrated to true rock geometry...",
            18, GREY_B, max_width=12.4,
        ).next_to(q_title, DOWN, buff=0.08)

        yes_title = _fit_text(
            "Are We Happy Now?   YES — The Seismic Survey Is Complete!", 31, GREEN_B
        ).to_edge(UP, buff=0.18)
        yes_sub = _fit_text(
            "From blind surface echoes over a Black Box to an accurate, true-position image of the underground!",
            17, TEAL_A, max_width=12.5,
        ).next_to(yes_title, DOWN, buff=0.08)

        self.play(Write(q_title), FadeIn(q_sub), run_time=0.9)
        self.wait(1.3)
        self.play(
            ReplacementTransform(q_title, yes_title),
            ReplacementTransform(q_sub, yes_sub),
            run_time=0.9,
        )

        # --- Build the Finished, Publication-Grade 2D Seismic Survey Cross-Section ---
        sec_left, sec_right = -5.65, 5.85
        sec_top, sec_bot = 1.28, -2.52
        sec_w = sec_right - sec_left
        sec_h = sec_top - sec_bot

        sec_bg = Rectangle(
            width=sec_w, height=sec_h,
            fill_color="#0b111c", fill_opacity=1.0, stroke_width=0,
        ).move_to([0.5 * (sec_left + sec_right), 0.5 * (sec_top + sec_bot), 0])

        # Continuous 4-layer geological cross-section with gentle regional dip + migrated Anticline Trap!
        nx_dense = 220
        u_d = np.linspace(0.0, 1.0, nx_dense)
        xs_d = sec_left + u_d * sec_w

        # Normalized depths (0 = top, 1 = bottom) with a prominent Anticline dome centered at u = 0.68
        dome = 0.21 * np.exp(-(((u_d - 0.68) / 0.145) ** 2))
        gentle = 0.025 * np.sin(2.0 * np.pi * u_d)
        h1_norm = np.clip(0.27 + gentle - 0.65 * dome, 0.08, 0.92)
        h2_norm = np.clip(0.54 + gentle - 1.00 * dome, 0.16, 0.92)
        h3_norm = np.clip(0.80 + gentle - 0.75 * dome, 0.30, 0.95)

        y_sur = np.full_like(xs_d, sec_top)
        y_h1 = sec_top - h1_norm * sec_h
        y_h2 = sec_top - h2_norm * sec_h
        y_h3 = sec_top - h3_norm * sec_h
        y_bot_arr = np.full_like(xs_d, sec_bot)

        horizons = [y_sur, y_h1, y_h2, y_h3, y_bot_arr]
        layer_cols = ["#203554", "#5C4528", "#1D5A57", "#273142"]
        layer_names = ["Overburden Shale", "Sandstone Reservoir", "Hard Limestone", "Deep Shale"]

        geo_polys = VGroup()
        for k in range(4):
            top_p = np.column_stack([xs_d, horizons[k], np.zeros(nx_dense)])
            bot_p = np.column_stack([xs_d[::-1], horizons[k + 1][::-1], np.zeros(nx_dense)])
            geo_polys.add(
                Polygon(
                    *np.vstack([top_p, bot_p]),
                    fill_color=layer_cols[k],
                    fill_opacity=0.60,
                    stroke_width=0,
                )
            )

        # Golden hydrocarbon gas/oil accumulation trapped at the crest of the Anticline (between h1 and h2!)
        contact_y = float(sec_top - 0.44 * sec_h)
        trap_mask = (u_d >= 0.50) & (u_d <= 0.86) & (y_h1 > contact_y)
        trap_idx = np.where(trap_mask)[0]
        gas_cap = VMobject()
        if len(trap_idx) >= 4:
            tx = xs_d[trap_idx]
            ty_top = y_h1[trap_idx]
            ty_bot = np.maximum(y_h2[trap_idx], contact_y)
            valid = ty_top > ty_bot
            if np.count_nonzero(valid) >= 4:
                tx, ty_top, ty_bot = tx[valid], ty_top[valid], ty_bot[valid]
                gas_pts = np.vstack([
                    np.column_stack([tx, ty_top, np.zeros_like(tx)]),
                    np.column_stack([tx[::-1], ty_bot[::-1], np.zeros_like(tx)]),
                ])
                gas_cap = Polygon(
                    *gas_pts,
                    fill_color=YELLOW_C,
                    fill_opacity=0.45,
                    stroke_color=YELLOW_B,
                    stroke_width=1.4,
                )

        # Crisp true reflector horizon curves
        horizon_lines = VGroup(
            VMobject(stroke_color=ORANGE, stroke_width=2.0, stroke_opacity=0.85).set_points_as_corners(
                np.column_stack([xs_d, y_h1, np.zeros(nx_dense)])
            ),
            VMobject(stroke_color=TEAL_A, stroke_width=2.4, stroke_opacity=0.90).set_points_as_corners(
                np.column_stack([xs_d, y_h2, np.zeros(nx_dense)])
            ),
            VMobject(stroke_color=ORANGE, stroke_width=1.9, stroke_opacity=0.80).set_points_as_corners(
                np.column_stack([xs_d, y_h3, np.zeros(nx_dense)])
            ),
        )

        # 34 crisp, de-blurred, stacked, migrated wiggle traces locked onto the true horizons!
        n_wig = 34
        nz_s = 220
        z_norm = np.linspace(0.0, 1.0, nz_s)
        wig_us = np.linspace(0.035, 0.965, n_wig)
        dx_wig = (sec_w * (wig_us[1] - wig_us[0]))
        refl_amps = [-0.34, +0.58, -0.30]

        baselines = VGroup()
        wiggle_curves = VGroup()
        pos_lobes = VGroup()

        for uw in wig_us:
            xw = sec_left + uw * sec_w
            dm = 0.21 * np.exp(-(((uw - 0.68) / 0.145) ** 2))
            gt = 0.025 * np.sin(2.0 * np.pi * uw)
            z_ints = [
                float(np.clip(0.27 + gt - 0.65 * dm, 0.08, 0.92)),
                float(np.clip(0.54 + gt - 1.00 * dm, 0.16, 0.92)),
                float(np.clip(0.80 + gt - 0.75 * dm, 0.30, 0.95)),
            ]

            tr = np.zeros(nz_s, dtype=np.float64)
            for z0, amp in zip(z_ints, refl_amps):
                arg = (np.pi * 24.0 * (z_norm - z0)) ** 2
                tr += amp * (1.0 - 2.0 * arg) * np.exp(-arg)

            ys = sec_top - z_norm * sec_h
            deflect = (tr / 0.62) * (dx_wig * 0.44)
            xs_w = xw + deflect

            baselines.add(
                Line([xw, sec_top, 0], [xw, sec_bot, 0], stroke_color=GREY_C, stroke_width=0.55, stroke_opacity=0.25)
            )

            # Positive wiggle fill polygon for classic finished seismic section look
            xs_pos = xw + np.maximum(deflect, 0.0)
            fill_pts = np.vstack([
                [xw, sec_top, 0.0],
                np.column_stack([xs_pos, ys, np.zeros(nz_s)]),
                [xw, sec_bot, 0.0],
            ])
            pos_lobes.add(
                Polygon(*fill_pts, fill_color=TEAL_A, fill_opacity=0.38, stroke_width=0)
            )

            wiggle_curves.add(
                VMobject(stroke_color=WHITE, stroke_width=1.45, stroke_opacity=0.90).set_points_as_corners(
                    np.column_stack([xs_w, ys, np.zeros(nz_s)])
                )
            )

        # Outer frame, axes labels, layer tags, Calibration Well, and Anticline Trap label
        sec_frame = Rectangle(
            width=sec_w, height=sec_h,
            fill_opacity=0.0, stroke_color=GREEN_B, stroke_width=2.4,
        ).move_to(sec_bg)

        depth_axis_lbl = _fit_text("Depth (km)", 14, GREY_A).rotate(PI / 2).next_to(sec_frame, LEFT, buff=0.36)
        depth_ticks = VGroup()
        for d_km, frac in [("0.0", 0.0), ("1.0", 0.33), ("2.0", 0.67), ("3.0", 1.0)]:
            yt = sec_top - frac * sec_h
            t_line = Line([sec_left - 0.10, yt, 0], [sec_left, yt, 0], color=GREY_A, stroke_width=1.4)
            t_lbl = _fit_text(d_km, 11, GREY_B).next_to(t_line, LEFT, buff=0.06)
            depth_ticks.add(VGroup(t_line, t_lbl))

        # Layer labels on far left
        layer_tags = VGroup()
        for k, y_mid_frac in enumerate([0.14, 0.41, 0.67, 0.90]):
            layer_tags.add(
                _fit_text(layer_names[k], 12, WHITE, max_width=1.75).move_to(
                    [sec_left + 1.02, sec_top - y_mid_frac * sec_h, 0]
                )
            )

        # Calibration Well on left (u = 0.21) + Discovery Trap Badge on right (u = 0.68)
        cal_x = sec_left + 0.21 * sec_w
        cal_well = VGroup(
            DashedLine([cal_x, sec_top, 0], [cal_x, sec_bot + 0.18, 0], color=YELLOW_C, stroke_width=2.0, dash_length=0.07),
            Polygon(
                [cal_x - 0.18, sec_top, 0], [cal_x + 0.18, sec_top, 0],
                [cal_x + 0.06, sec_top + 0.38, 0], [cal_x - 0.06, sec_top + 0.38, 0],
                stroke_color=YELLOW_C, stroke_width=1.8, fill_opacity=0.0,
            ),
            _fit_text("Calibration Well", 12, YELLOW_C).move_to([cal_x, sec_top + 0.54, 0]),
        )

        crest_x = sec_left + 0.68 * sec_w
        crest_y = float(sec_top - (0.27 - 0.65 * 0.21 + 0.07) * sec_h)
        trap_badge_bg = RoundedRectangle(
            width=3.15, height=0.42, corner_radius=0.08,
            fill_color="#14291D", fill_opacity=0.96, stroke_color=GREEN_B, stroke_width=1.8,
        ).move_to([crest_x, sec_top + 0.34, 0])
        trap_badge_txt = _fit_text("Migrated Anticline Reservoir Trap", 13, GREEN_B, max_width=2.95).move_to(trap_badge_bg)
        trap_ptr = Arrow(
            trap_badge_bg.get_bottom(), [crest_x, crest_y + 0.08, 0],
            buff=0.04, color=YELLOW_C, stroke_width=2.4,
        )
        trap_callout = VGroup(trap_badge_bg, trap_badge_txt, trap_ptr)

        # Bottom summary strip
        summary_strip = VGroup(
            RoundedRectangle(
                width=12.1, height=0.58, corner_radius=0.10,
                fill_color="#111A29", fill_opacity=0.96, stroke_color=TEAL_B, stroke_width=1.6,
            ),
            _fit_text(
                "FINISHED SEISMIC SECTION:  Well-Tie De-blurred   •   Multi-Angle NMO Stacked   •   2D RTM Migrated",
                16, YELLOW_C, max_width=11.7,
            ),
        )
        summary_strip[1].move_to(summary_strip[0])
        summary_strip.move_to([0.0, -3.28, 0])

        # Animate the Grand Finale Survey Reveal!
        self.play(
            FadeIn(sec_bg),
            FadeIn(geo_polys),
            FadeIn(gas_cap),
            Create(horizon_lines),
            Create(sec_frame),
            FadeIn(depth_axis_lbl),
            FadeIn(depth_ticks),
            run_time=1.3,
        )
        self.play(
            Create(baselines),
            FadeIn(pos_lobes),
            LaggedStart(*(Create(w) for w in wiggle_curves), lag_ratio=0.02),
            run_time=1.8,
        )
        self.play(
            FadeIn(layer_tags),
            FadeIn(cal_well),
            FadeIn(trap_callout),
            FadeIn(summary_strip, shift=UP * 0.08),
            run_time=1.2,
        )
        self.wait(4.5)
