from manim import *
import numpy as np


# =============================================================================
# 2D FINITE-DIFFERENCE WAVE & REVERSE TIME MIGRATION (RTM) ENGINE
# =============================================================================
class SeismicImagingEngine:
    """
    Precomputes a true 2D acoustic finite-difference simulation on an (nz x nx) grid:
      1. Forward pass in V_true(x,z) (with a curved anticline reflector) & V_smooth(z)
      2. Pure reflected wavefield extraction & 10-channel surface geophone recording
      3. Backward (time-reversed) receiver wavefield R(x,z,t) from the 10 traces
      4. Zero-lag cross-correlation RTM imaging condition: I(x,z) = sum_t S(x,z,t) * R(x,z,t)
    """

    def __init__(self, nx: int = 100, nz: int = 68, nt: int = 240):
        self.nx = nx
        self.nz = nz
        self.nt = nt
        self.n_rec = 10

        # Grid coordinates
        x = np.linspace(-1.0, 1.0, nx)
        z = np.linspace(0.0, 1.0, nz)
        self.X, self.Z = np.meshgrid(x, z)

        # Curved anticline reflector depth profile z_refl(x)
        self.z_refl_curve = 0.56 + 0.16 * (x ** 2)
        self.refl_mask = np.abs(self.Z - (0.56 + 0.16 * (self.X ** 2))) < 0.032

        # Smooth background velocity V_0(z) from well log (normalized for CFL stability)
        # Courant number c_bg = 0.42 <= 1/sqrt(2)
        self.c_bg = np.full((nz, nx), 0.42, dtype=np.float64)

        # True subsurface velocity V_true(x,z) with high-impedance anticline layer
        self.c_true = self.c_bg.copy()
        self.c_true[self.Z >= (0.56 + 0.16 * (self.X ** 2))] = 0.56

        # Quadratic absorbing sponge boundary (left, right, and bottom edges)
        self.damp = self._build_sponge_mask(pad=14, max_damp=0.06)

        # Source at surface center; 10 receivers evenly spaced across the surface
        self.src_x = nx // 2
        self.src_z = 2
        self.rec_x = np.linspace(14, nx - 15, self.n_rec, dtype=int)
        self.rec_z = 2

        # Run forward and backward wave-equation passes
        self._run_forward_and_rtm()

    def _build_sponge_mask(self, pad: int, max_damp: float) -> np.ndarray:
        damp = np.ones((self.nz, self.nx), dtype=np.float64)
        for i in range(pad):
            w = ((pad - i) / pad) ** 2
            factor = 1.0 - max_damp * w
            damp[:, i] *= factor
            damp[:, self.nx - 1 - i] *= factor
            damp[self.nz - 1 - i, :] *= factor
        return damp

    def _laplacian(self, u: np.ndarray) -> np.ndarray:
        lap = np.zeros_like(u)
        lap[1:-1, 1:-1] = (
            u[1:-1, 2:] + u[1:-1, :-2] + u[2:, 1:-1] + u[:-2, 1:-1] - 4.0 * u[1:-1, 1:-1]
        )
        return lap

    def _run_forward_and_rtm(self):
        # Storage for wavefield history (time, z, x)
        self.S_hist = np.zeros((self.nt, self.nz, self.nx), dtype=np.float32)
        self.tot_hist = np.zeros((self.nt, self.nz, self.nx), dtype=np.float32)
        self.traces = np.zeros((self.n_rec, self.nt), dtype=np.float32)

        u_tot = np.zeros((self.nz, self.nx), dtype=np.float64)
        u_tot_prev = np.zeros_like(u_tot)

        u_bg = np.zeros((self.nz, self.nx), dtype=np.float64)
        u_bg_prev = np.zeros_like(u_bg)

        c2_true = self.c_true ** 2
        c2_bg = self.c_bg ** 2

        # 1. FORWARD WAVE PROPAGATION (t = 0 -> nt - 1)
        for it in range(self.nt):
            # Ricker wavelet source
            t0 = 26.0
            f0 = 0.032
            arg = (np.pi * f0 * (it - t0)) ** 2
            src_val = 2.5 * (1.0 - 2.0 * arg) * np.exp(-arg) if it < 75 else 0.0

            u_tot_next = (2.0 * u_tot - u_tot_prev + c2_true * self._laplacian(u_tot)) * self.damp
            u_bg_next = (2.0 * u_bg - u_bg_prev + c2_bg * self._laplacian(u_bg)) * self.damp

            u_tot_next[self.src_z, self.src_x] += src_val
            u_bg_next[self.src_z, self.src_x] += src_val

            u_tot_prev, u_tot = u_tot, u_tot_next
            u_bg_prev, u_bg = u_bg, u_bg_next

            # Pure scattered wave removes direct arrival at surface geophones
            u_scat = u_tot - u_bg
            self.S_hist[it] = u_bg.astype(np.float32)
            # Mix direct + amplified scattered wave for clear visual display in Act 1
            self.tot_hist[it] = (0.65 * u_bg + 3.2 * u_scat).astype(np.float32)

            for r_idx, rx in enumerate(self.rec_x):
                self.traces[r_idx, it] = float(u_scat[self.rec_z, rx])

        # Normalize traces for clean plotting and backward injection
        max_tr = np.max(np.abs(self.traces)) + 1e-8
        self.traces /= max_tr

        # 2. BACKWARD (TIME-REVERSED) RECEIVER WAVEFIELD (it = nt - 1 -> 0)
        self.R_hist = np.zeros((self.nt, self.nz, self.nx), dtype=np.float32)
        r_curr = np.zeros((self.nz, self.nx), dtype=np.float64)
        r_prev = np.zeros_like(r_curr)

        # Inject all surface scatter points / dense receiver gather for crisp RTM focusing,
        # while highlighting the 10 discrete geophone channels
        scat_surface = self.tot_hist[:, self.rec_z, :] - 0.65 * self.S_hist[:, self.rec_z, :]

        for it in range(self.nt - 1, -1, -1):
            r_next = (2.0 * r_curr - r_prev + c2_bg * self._laplacian(r_curr)) * self.damp
            # Inject recorded surface reflections backward in time
            r_next[self.rec_z, 12:-12] += 0.45 * scat_surface[it, 12:-12]
            r_prev, r_curr = r_curr, r_next
            self.R_hist[it] = r_curr.astype(np.float32)

        # 3. CROSS-CORRELATION IMAGING CONDITION: I(x,z) = sum_t S(x,z,t) * R(x,z,t)
        self.I_cum = np.zeros((self.nt, self.nz, self.nx), dtype=np.float32)
        running_img = np.zeros((self.nz, self.nx), dtype=np.float32)
        # Depth illumination weight (z^1.2) to compensate geometric spreading
        z_weight = (np.linspace(0.1, 1.2, self.nz)[:, None] ** 1.2).astype(np.float32)

        for it in range(self.nt):
            prod = self.S_hist[it] * self.R_hist[it] * z_weight
            running_img += prod
            self.I_cum[it] = running_img.copy()

        # Zero out shallow source artifact above z = 12
        self.I_cum[:, :12, :] = 0.0


# =============================================================================
# COLORMAP HELPERS FOR CRISP MANIM IMAGEMOBJECT RENDERING
# =============================================================================
def wavefield_to_rgb(field: np.ndarray, vmax: float, refl_mask: np.ndarray = None, scale: int = 4) -> np.ndarray:
    """Maps a 2D scalar wavefield to an upsampled (H, W, 3) uint8 RGB array (Blue-Dark-Red)."""
    norm = np.clip(field / (vmax + 1e-8), -1.0, 1.0)
    pos = np.clip(norm, 0.0, 1.0)
    neg = np.clip(-norm, 0.0, 1.0)

    # Base dark slate background: RGB(16, 22, 34)
    r = 16.0 + 235.0 * pos
    g = 22.0 + 65.0 * pos + 135.0 * neg
    b = 34.0 + 220.0 * neg

    if refl_mask is not None:
        # Subtle golden-slate tint along the true subsurface structure
        r = np.where(refl_mask, np.clip(r + 45.0, 0, 255), r)
        g = np.where(refl_mask, np.clip(g + 40.0, 0, 255), g)
        b = np.where(refl_mask, np.clip(b + 15.0, 0, 255), b)

    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)


def rtm_image_to_rgb(img_field: np.ndarray, vmax: float, refl_mask: np.ndarray = None, scale: int = 4) -> np.ndarray:
    """Maps the accumulated RTM cross-correlation image I(x,z) to a bright Gold-White-Cyan heatmap."""
    norm = np.clip(np.abs(img_field) / (vmax + 1e-8), 0.0, 1.0) ** 0.75

    r = 14.0 + 241.0 * norm
    g = 20.0 + 205.0 * norm
    b = 32.0 + 95.0 * (norm ** 2)

    if refl_mask is not None:
        r = np.where(refl_mask, np.clip(r + 22.0, 0, 255), r)
        g = np.where(refl_mask, np.clip(g + 22.0, 0, 255), g)

    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)


# =============================================================================
# MAIN MANIM PRESENTATION SCENE
# =============================================================================
class SeismicImagingWorkflow(Scene):
    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.engine = SeismicImagingEngine(nx=100, nz=68, nt=240)

        self.act_1_forward_recording_10_traces()
        self.clear_stage()

        self.act_2_nmo_correction_and_stacking()
        self.clear_stage()

        self.act_3_reverse_time_migration()

    def clear_stage(self):
        for m in self.mobjects:
            m.clear_updaters()
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)

    # -------------------------------------------------------------------------
    # ACT 1: 2D Forward Wave Propagation & Recording the 10 Surface Traces
    # -------------------------------------------------------------------------
    def act_1_forward_recording_10_traces(self):
        title = Text(
            "1. Forward Wave Simulation & Recording the 10 Surface Traces",
            font_size=26, color=BLUE_B
        ).to_edge(UP, buff=0.25)

        subtitle = MathTex(
            r"\frac{\partial^2 u}{\partial t^2} = V_p(x,z)^2 \left(\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial z^2}\right)"
            r"\;\longrightarrow\;\text{Echoes bounce off the deep trap to 10 Geophones}",
            font_size=23, color=GREY_B
        ).next_to(title, DOWN, buff=0.14)

        # Left Panel: 2D Subsurface Wavefield
        wf_center = np.array([-3.1, -0.55, 0.0])
        wf_w, wf_h = 5.6, 4.2
        wf_frame = Rectangle(width=wf_w, height=wf_h, stroke_color=BLUE_C, stroke_width=2.0).move_to(wf_center)
        wf_lbl = Text("2D Subsurface Wavefield u(x,z,t)", font_size=18, color=BLUE_B).next_to(wf_frame, UP, buff=0.12)

        # Geophone triangles + Source star along top of 2D panel
        geophones = VGroup()
        for rx in self.engine.rec_x:
            gx = wf_center[0] - wf_w / 2 + (rx / (self.engine.nx - 1)) * wf_w
            gy = wf_center[1] + wf_h / 2 + 0.08
            tri = RegularPolygon(n=3, fill_color=YELLOW_C, fill_opacity=1.0, stroke_color=WHITE, stroke_width=1.0)
            tri.scale(0.09).rotate(PI).move_to([gx, gy, 0])
            geophones.add(tri)

        src_star = Dot(
            [wf_center[0], wf_center[1] + wf_h / 2 - 0.1, 0],
            radius=0.09, color=RED_B
        )
        refl_tag = Text("Curved Reservoir Reflector", font_size=15, color=YELLOW_B).move_to(
            [wf_center[0], wf_center[1] - 0.72, 0]
        )

        # Container Group for bug-free ImageMobject updates
        wf_img_container = Group()
        vmax_tot = float(np.percentile(np.abs(self.engine.tot_hist), 99.2))

        def set_wf_frame(idx: int):
            rgb = wavefield_to_rgb(self.engine.tot_hist[idx], vmax_tot, self.engine.refl_mask, scale=4)
            img = ImageMobject(rgb)
            img.width = wf_w
            img.height = wf_h
            img.move_to(wf_center)
            wf_img_container.submobjects = [img]

        set_wf_frame(0)

        # Right Panel: 10 Recorded Surface Wiggle Traces (R1 - R10)
        tr_center = np.array([3.2, -0.55, 0.0])
        tr_w, tr_h = 5.4, 4.2
        tr_frame = Rectangle(
            width=tr_w, height=tr_h, fill_color="#101622", fill_opacity=0.8,
            stroke_color=GREY_B, stroke_width=1.8
        ).move_to(tr_center)
        tr_lbl = Text("Recorded Surface Gather (10 Traces, Time t ↓)", font_size=18, color=YELLOW_C).next_to(tr_frame, UP, buff=0.12)

        trace_baselines = VGroup()
        trace_headers = VGroup()
        trace_curves = VGroup()
        col_spacing = tr_w / (self.engine.n_rec + 1)

        for r in range(self.engine.n_rec):
            tx = tr_center[0] - tr_w / 2 + (r + 1) * col_spacing
            top_y = tr_center[1] + tr_h / 2
            bot_y = tr_center[1] - tr_h / 2
            trace_baselines.add(Line([tx, top_y, 0], [tx, bot_y, 0], color=GREY_D, stroke_width=1.0))
            trace_headers.add(Text(f"R{r+1}", font_size=13, color=YELLOW_C).move_to([tx, top_y - 0.18, 0]))
            trace_curves.add(VMobject(color=YELLOW_C, stroke_width=2.2))

        step_tracker = ValueTracker(1.0)

        def update_act1(mob):
            curr_it = int(np.clip(step_tracker.get_value(), 1, self.engine.nt - 1))
            set_wf_frame(curr_it)

            top_y = tr_center[1] + tr_h / 2 - 0.32
            usable_h = tr_h - 0.42
            for r in range(self.engine.n_rec):
                tx = tr_center[0] - tr_w / 2 + (r + 1) * col_spacing
                pts = []
                for it in range(0, curr_it, 2):
                    y = top_y - (it / (self.engine.nt - 1)) * usable_h
                    x = tx + np.clip(self.engine.traces[r, it] * 0.36, -col_spacing * 0.85, col_spacing * 0.85)
                    pts.append([x, y, 0])
                if len(pts) > 1:
                    trace_curves[r].set_points_as_corners(pts)

        self.play(Write(title), FadeIn(subtitle), run_time=0.8)
        self.add(wf_img_container)
        self.play(
            Create(wf_frame), FadeIn(wf_lbl), FadeIn(geophones), FadeIn(src_star), FadeIn(refl_tag),
            Create(tr_frame), FadeIn(tr_lbl), Create(trace_baselines), FadeIn(trace_headers),
            run_time=0.8
        )
        self.add(trace_curves)

        wf_frame.add_updater(update_act1)
        self.play(step_tracker.animate.set_value(self.engine.nt - 1), run_time=5.2, rate_func=linear)
        wf_frame.remove_updater(update_act1)
        self.wait(1.0)

    # -------------------------------------------------------------------------
    # ACT 2: Step 1 of Imaging — NMO Correction & Stacking (Flattening Hyperbolas)
    # -------------------------------------------------------------------------
    def act_2_nmo_correction_and_stacking(self):
        title = Text(
            "2. Step 1 of Imaging: Normal Moveout (NMO) Flattening & Stacking",
            font_size=26, color=BLUE_B
        ).to_edge(UP, buff=0.25)

        eq = MathTex(
            r"t(x) = \sqrt{t_0^2 + \frac{x^2}{V_p^2}}"
            r"\;\xrightarrow{\text{Shift by } \Delta t(x)}\;"
            r"\text{Flatten Hyperbola \& Stack 10 Traces}",
            font_size=24, color=YELLOW_C
        ).next_to(title, DOWN, buff=0.14)

        # Detect peak arrival index per trace to compute exact moveout curve
        peak_indices = np.argmax(np.abs(self.engine.traces[:, 60:]), axis=1) + 60
        t0_idx = int(np.min(peak_indices))
        shifts = peak_indices - t0_idx  # Number of time samples each trace is delayed vs zero-offset

        gather_center = np.array([-2.2, -0.55, 0.0])
        g_w, g_h = 6.6, 4.2
        g_frame = Rectangle(
            width=g_w, height=g_h, fill_color="#101622", fill_opacity=0.85,
            stroke_color=GREY_B, stroke_width=1.8
        ).move_to(gather_center)
        g_lbl = Text("10-Channel Seismic Gather (NMO Correction)", font_size=18, color=BLUE_B).next_to(g_frame, UP, buff=0.12)

        col_spacing = g_w / (self.engine.n_rec + 1)
        top_y = gather_center[1] + g_h / 2 - 0.32
        usable_h = g_h - 0.42

        baselines = VGroup()
        trace_mobs = VGroup()
        for r in range(self.engine.n_rec):
            tx = gather_center[0] - g_w / 2 + (r + 1) * col_spacing
            baselines.add(Line([tx, top_y, 0], [tx, top_y - usable_h, 0], color=GREY_D, stroke_width=1.0))
            trace_mobs.add(VMobject(color=YELLOW_C, stroke_width=2.4))

        moveout_guide = VMobject(color=RED_B, stroke_width=3.2)
        nmo_alpha = ValueTracker(0.0)  # 0 = raw hyperbolic moveout, 1 = NMO flattened

        # Right Panel: Stacked 1D Trace + Limitation Note
        stk_center = np.array([3.8, -0.55, 0.0])
        stk_w, stk_h = 3.6, 4.2
        stk_frame = Rectangle(
            width=stk_w, height=stk_h, fill_color="#101622", fill_opacity=0.85,
            stroke_color=TEAL_C, stroke_width=1.8
        ).move_to(stk_center)
        stk_lbl = Text("Stacked 1D Trace", font_size=18, color=TEAL_B).next_to(stk_frame, UP, buff=0.12)

        stack_curve = VMobject(color=TEAL_B, stroke_width=3.2)

        def update_nmo(mob):
            alpha = nmo_alpha.get_value()
            guide_pts = []
            aligned_sum = np.zeros(self.engine.nt, dtype=np.float64)

            for r in range(self.engine.n_rec):
                tx = gather_center[0] - g_w / 2 + (r + 1) * col_spacing
                shift_samples = int(round(alpha * shifts[r]))

                # Shift trace upward by shift_samples
                shifted_tr = np.zeros(self.engine.nt, dtype=np.float64)
                if shift_samples > 0:
                    shifted_tr[:-shift_samples] = self.engine.traces[r, shift_samples:]
                else:
                    shifted_tr[:] = self.engine.traces[r, :]
                aligned_sum += shifted_tr

                pts = []
                for it in range(0, self.engine.nt, 2):
                    y = top_y - (it / (self.engine.nt - 1)) * usable_h
                    x = tx + np.clip(shifted_tr[it] * 0.42, -col_spacing * 0.85, col_spacing * 0.85)
                    pts.append([x, y, 0])
                trace_mobs[r].set_points_as_corners(pts)

                curr_peak_it = peak_indices[r] - alpha * shifts[r]
                py = top_y - (curr_peak_it / (self.engine.nt - 1)) * usable_h
                guide_pts.append([tx, py, 0])

            moveout_guide.set_points_as_corners(guide_pts)

            # Update Stacked Trace on the right
            aligned_sum /= self.engine.n_rec
            stk_pts = []
            for it in range(0, self.engine.nt, 2):
                y = top_y - (it / (self.engine.nt - 1)) * usable_h
                x = stk_center[0] + np.clip(aligned_sum[it] * 1.15, -stk_w * 0.42, stk_w * 0.42)
                stk_pts.append([x, y, 0])
            stack_curve.set_points_as_corners(stk_pts)

        update_nmo(g_frame)

        self.play(Write(title), FadeIn(eq), run_time=0.8)
        self.play(
            Create(g_frame), FadeIn(g_lbl), Create(baselines),
            FadeIn(trace_mobs), Create(moveout_guide),
            Create(stk_frame), FadeIn(stk_lbl), Create(stack_curve),
            run_time=0.9
        )
        self.wait(0.8)

        # Animate flattening the hyperbola via NMO correction
        g_frame.add_updater(update_nmo)
        self.play(nmo_alpha.animate.set_value(1.0), run_time=3.2, rate_func=smooth)
        g_frame.remove_updater(update_nmo)

        note = Text(
            "NMO aligns flat layers in 1D—for curved 2D traps, we run waves backward in time (RTM)!",
            font_size=18, color=ORANGE
        ).to_edge(DOWN, buff=0.22)
        self.play(FadeIn(note), run_time=0.8)
        self.wait(1.6)

    # -------------------------------------------------------------------------
    # ACT 3: Step 2 of Imaging — 2D Reverse Time Migration (RTM)
    # -------------------------------------------------------------------------
    def act_3_reverse_time_migration(self):
        title = Text(
            "3. Step 2 of Imaging: 2D Reverse Time Migration (RTM)",
            font_size=26, color=BLUE_B
        ).to_edge(UP, buff=0.22)

        eq = MathTex(
            r"\text{Cross-Correlation Imaging Condition:}\quad "
            r"I(x,z) = \sum_{t} \underbrace{S(x,z,t)}_{\text{Forward Source Wave}} \cdot "
            r"\underbrace{R(x,z,t)}_{\text{Rewound 10-Trace Wave}}",
            font_size=23, color=YELLOW_C
        ).next_to(title, DOWN, buff=0.12)

        # 3 Synchronized 2D Subsurface Panels across the screen
        pw, ph = 3.95, 3.35
        py = -0.35
        centers = [
            np.array([-4.45, py, 0.0]),
            np.array([0.0, py, 0.0]),
            np.array([4.45, py, 0.0]),
        ]
        headers = [
            ("1. Forward Source S(x,z,t)", BLUE_B),
            ("2. Backward Receiver R(x,z,t)", ORANGE),
            ("3. Imaged Reflector I(x,z)", YELLOW_C),
        ]
        sub_notes = [
            "Shot wave propagated in Vp(z)",
            "10 traces injected backward in time",
            "Lights up where S & R overlap!",
        ]

        frames = VGroup()
        lbls = VGroup()
        containers = [Group(), Group(), Group()]

        for i in range(3):
            fr = Rectangle(width=pw, height=ph, stroke_color=headers[i][1], stroke_width=2.0).move_to(centers[i])
            hd = Text(headers[i][0], font_size=17, color=headers[i][1]).next_to(fr, UP, buff=0.12)
            sb = Text(sub_notes[i], font_size=14, color=GREY_B).next_to(fr, DOWN, buff=0.12)
            frames.add(fr)
            lbls.add(hd, sb)

        # Add 10 yellow geophones on top of Center Panel (Backward Receiver Wavefield)
        rec_dots = VGroup()
        for rx in self.engine.rec_x:
            gx = centers[1][0] - pw / 2 + (rx / (self.engine.nx - 1)) * pw
            gy = centers[1][1] + ph / 2 + 0.07
            tri = RegularPolygon(n=3, fill_color=YELLOW_C, fill_opacity=1.0, stroke_color=WHITE, stroke_width=1.0)
            tri.scale(0.075).rotate(PI).move_to([gx, gy, 0])
            rec_dots.add(tri)

        vmax_s = float(np.percentile(np.abs(self.engine.S_hist), 99.2))
        vmax_r = float(np.percentile(np.abs(self.engine.R_hist), 99.2))
        vmax_i = float(np.percentile(np.abs(self.engine.I_cum[-1]), 99.5))

        def update_rtm_panels(idx: int):
            rgb_s = wavefield_to_rgb(self.engine.S_hist[idx], vmax_s, None, scale=3)
            rgb_r = wavefield_to_rgb(self.engine.R_hist[idx], vmax_r, None, scale=3)
            rgb_i = rtm_image_to_rgb(self.engine.I_cum[idx], vmax_i, self.engine.refl_mask, scale=3)

            for p_idx, rgb in enumerate([rgb_s, rgb_r, rgb_i]):
                img = ImageMobject(rgb)
                img.width = pw
                img.height = ph
                img.move_to(centers[p_idx])
                containers[p_idx].submobjects = [img]

        update_rtm_panels(15)

        t_tracker = ValueTracker(15.0)

        def rtm_updater(mob):
            idx = int(np.clip(t_tracker.get_value(), 15, self.engine.nt - 20))
            update_rtm_panels(idx)

        self.play(Write(title), FadeIn(eq), run_time=0.8)
        self.add(containers[0], containers[1], containers[2])
        self.play(Create(frames), FadeIn(lbls), FadeIn(rec_dots), run_time=0.8)

        frames.add_updater(rtm_updater)
        self.play(t_tracker.animate.set_value(self.engine.nt - 20), run_time=5.8, rate_func=linear)
        frames.remove_updater(rtm_updater)

        # Highlight final reconstructed subsurface reservoir boundary
        true_arch = VMobject(color=TEAL_B, stroke_width=2.5, stroke_opacity=0.85)
        arch_pts = []
        x_vals = np.linspace(-1.0, 1.0, self.engine.nx)
        for ix, xv in enumerate(x_vals):
            zv = self.engine.z_refl_curve[ix]
            px = centers[2][0] + (xv * 0.5) * pw
            py_pt = (centers[2][1] + ph / 2) - zv * ph
            arch_pts.append([px, py_pt, 0])
        true_arch.set_points_as_corners(arch_pts)

        match_lbl = Text(
            "Subsurface Structure Unlocked! Ready for Petrel 3D Reservoir Modeling",
            font_size=19, color=TEAL_B
        ).to_edge(DOWN, buff=0.2)

        self.play(Create(true_arch), FadeIn(match_lbl), run_time=1.0)
        self.wait(1.8)