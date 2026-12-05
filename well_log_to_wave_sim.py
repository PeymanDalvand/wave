from manim import *
import numpy as np


# =============================================================================
# SYNTHETIC PETROPHYSICAL LOG GENERATOR & HETEROGENEOUS WAVE SOLVER
# =============================================================================
class PetrophysicalModel:
    """
    Generates realistic synthetic well logs across 4 geological zones (0 to 1000 m):
      Zone 1 (0.00 - 0.28): Soft Overburden Shale
      Zone 2 (0.28 - 0.52): Hydrocarbon Sandstone (Gas/Oil drops rho_b, Sw, and Vp)
      Zone 3 (0.52 - 0.76): Stiff Limestone / Carbonate (High rho_b, fast Vp)
      Zone 4 (0.76 - 1.00): Deep Compacted Shale
    """

    def __init__(self, n_samples: int = 240):
        self.N = n_samples
        self.z_norm = np.linspace(0.0, 1.0, n_samples)  # 0 = surface, 1 = 1000 m depth

        # Layer interface depths (normalized)
        self.interfaces = [0.28, 0.52, 0.76]

        # Blocked (layer-average) properties
        self.gr_block = np.zeros(n_samples)
        self.rho_block = np.zeros(n_samples)
        self.sw_block = np.zeros(n_samples)
        self.dt_block = np.zeros(n_samples)  # Sonic slowness in us/ft
        self.vp_block = np.zeros(n_samples)  # Wave speed in m/s

        for i, z in enumerate(self.z_norm):
            if z < self.interfaces[0]:
                # Zone 1: Overburden Shale
                self.gr_block[i] = 95.0
                self.rho_block[i] = 2.35
                self.sw_block[i] = 0.95
                self.dt_block[i] = 138.0
            elif z < self.interfaces[1]:
                # Zone 2: Hydrocarbon Sandstone (low GR, low Sw -> gas/oil effect)
                self.gr_block[i] = 24.0
                self.rho_block[i] = 2.08
                self.sw_block[i] = 0.22
                self.dt_block[i] = 165.0
            elif z < self.interfaces[2]:
                # Zone 3: Stiff Limestone (low GR, high density, very low slowness)
                self.gr_block[i] = 18.0
                self.rho_block[i] = 2.68
                self.sw_block[i] = 0.90
                self.dt_block[i] = 72.0
            else:
                # Zone 4: Deep Compacted Shale
                self.gr_block[i] = 88.0
                self.rho_block[i] = 2.48
                self.sw_block[i] = 0.95
                self.dt_block[i] = 105.0

        # Convert Sonic slowness (us/ft) to Velocity Vp (m/s): Vp = 304800 / dt
        self.vp_block = 304800.0 / self.dt_block

        # Add deterministic petrophysical texture so raw logs look like real wireline measurements
        wiggle = (
            0.45 * np.sin(38.0 * np.pi * self.z_norm)
            + 0.35 * np.cos(74.0 * np.pi * self.z_norm)
            + 0.20 * np.sin(130.0 * np.pi * self.z_norm)
        )
        # Smooth transitions slightly for raw logs
        kernel = np.ones(5) / 5.0
        self.gr = np.convolve(self.gr_block, kernel, mode="same") + 6.5 * wiggle
        self.rho = np.convolve(self.rho_block, kernel, mode="same") + 0.04 * wiggle
        self.sw = np.clip(np.convolve(self.sw_block, kernel, mode="same") + 0.03 * wiggle, 0.05, 1.0)
        self.dt = np.convolve(self.dt_block, kernel, mode="same") - 5.5 * wiggle
        self.vp = 304800.0 / self.dt


class HeterogeneousWaveSolver1D:
    """
    True 1D conservative acoustic wave solver driven by the well-log derived
    density rho(z) and wave speed Vp(z):
        rho(z) * d^2u/dt^2 = d/dz [ kappa(z) * du/dz ],  where kappa(z) = rho(z) * Vp(z)^2
    """

    def __init__(self, model: PetrophysicalModel):
        self.N = model.N
        self.dz = 1.0 / (self.N - 1)

        # Normalize physical parameters for visual wave propagation speed on screen
        # Reference velocity = 3000 m/s -> visual c_ref = 0.36 normalized depth units / sec
        self.rho = model.rho_block.copy()
        self.c = (model.vp_block / 3000.0) * 0.36
        self.kappa = self.rho * (self.c ** 2)

        # Harmonic/arithmetic interface stiffness K_{i+1/2} for conservative flux
        self.k_half = 0.5 * (self.kappa[:-1] + self.kappa[1:]) / (self.dz ** 2)
        self.m_node = self.rho.copy()

        self.u = np.zeros(self.N, dtype=np.float64)
        self.v = np.zeros(self.N, dtype=np.float64)
        self.a = np.zeros(self.N, dtype=np.float64)
        self.t = 0.0

        # Absorbing sponge boundary at the bottom of the model (z -> 1.0) so bottom doesn't reflect
        self.damping = np.zeros(self.N, dtype=np.float64)
        sponge = 35
        for i in range(self.N - sponge, self.N):
            s = (i - (self.N - sponge)) / sponge
            self.damping[i] = 18.0 * (s ** 2)

    def step(self, dt: float, substeps: int = 20):
        dt_s = dt / substeps
        for _ in range(substeps):
            self.t += dt_s

            # Ricker wavelet source at the surface (z = 0)
            f0 = 3.2
            t0 = 0.42
            arg = (np.pi * f0 * (self.t - t0)) ** 2
            src = (1.0 - 2.0 * arg) * np.exp(-arg) if self.t < 1.0 else 0.0

            # Fluxes across springs: F_{i+1/2} = K_{i+1/2} * (u_{i+1} - u_i)
            flux = self.k_half * (self.u[1:] - self.u[:-1])

            # Interior nodes: m_i * a_i = F_{i+1/2} - F_{i-1/2}
            self.a[1:-1] = (flux[1:] - flux[:-1]) / self.m_node[1:-1] - self.damping[1:-1] * self.v[1:-1]

            # Free surface with injected source wavelet at index 1
            self.a[0] = (flux[0] / self.m_node[0])
            self.v[1:-1] += self.a[1:-1] * dt_s
            self.v[0] += self.a[0] * dt_s
            self.u[0:self.N - 1] += self.v[0:self.N - 1] * dt_s

            # Soft source injection near surface so upward reflections still record at index 0
            self.u[1] += 0.035 * src


# =============================================================================
# MAIN MANIM PRESENTATION SCENE
# =============================================================================
class WellLogsToVelocityAndWave(Scene):
    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.model = PetrophysicalModel(n_samples=240)

        self.act_1_missing_velocity_piece()
        self.act_2_wireline_logging_and_vp()
        self.act_3_forward_wave_simulation()

    # -------------------------------------------------------------------------
    # ACT 1: Why We Need Subsurface Velocity Vp(z)
    # -------------------------------------------------------------------------
    def act_1_missing_velocity_piece(self):
        title = Text(
            "1. The Missing Piece: Subsurface Wave Speed Vp(z)",
            font_size=28, color=BLUE_B
        ).to_edge(UP, buff=0.3)

        wave_eq = MathTex(
            r"\frac{\partial^2 u}{\partial t^2} = \underbrace{V_p(z)^2}_{\text{Missing!}} \frac{\partial^2 u}{\partial z^2}",
            r"\qquad \text{where} \qquad",
            r"V_p(z) = \sqrt{\frac{\text{Rock Stiffness } \kappa(z)}{\text{Rock Density } \rho_b(z)}}",
            font_size=31
        ).next_to(title, DOWN, buff=0.22)
        wave_eq[0][9:18].set_color(YELLOW_C)
        wave_eq[2][0:5].set_color(YELLOW_C)

        analogy_box = SurroundingRectangle(wave_eq, color=BLUE_D, buff=0.16, corner_radius=0.1, stroke_width=1.5)

        subtitle = Text(
            "Surface traces only show arrival times. To simulate waves underground, we drill a well and log the rock!",
            font_size=20, color=GREY_B
        ).next_to(analogy_box, DOWN, buff=0.2)

        self.play(Write(title), run_time=0.8)
        self.play(FadeIn(wave_eq), Create(analogy_box), FadeIn(subtitle), run_time=1.2)
        self.wait(1.8)

        # Fade out intro banners to make room for the full logging & simulation dashboard
        self.play(FadeOut(wave_eq), FadeOut(analogy_box), FadeOut(subtitle), FadeOut(title), run_time=0.7)

    # -------------------------------------------------------------------------
    # ACT 2: Wireline Logging (GR, Density/Saturation, Sonic -> Derived Vp)
    # -------------------------------------------------------------------------
    def act_2_wireline_logging_and_vp(self):
        self.top_title = Text(
            "2. Deriving Wave Speed Vp(z) from Petrophysical Well Logs",
            font_size=26, color=BLUE_B
        ).to_edge(UP, buff=0.22)

        # Vertical geometry for all tracks
        self.z_top = 2.25
        self.z_bot = -3.25
        self.col_h = self.z_top - self.z_bot

        # Build Left Geological Column & Borehole (centered at x = -5.6)
        self.geo_col = self.build_geological_column(x_center=-5.6, width=1.6)

        # Build 4 Well Log Track Frames
        # Track 1: Gamma Ray (GR)
        self.tr_gr = self.build_log_track(
            x_center=-3.55, width=1.6, title_str="Gamma Ray", unit_str="0      GR (API)     150", color=GREEN_C
        )
        # Track 2: Bulk Density (rho_b) & Water Saturation (Sw)
        self.tr_rho = self.build_log_track(
            x_center=-1.55, width=1.6, title_str="Density & Sw", unit_str="1.9  ρb (g/cc)  2.9", color=RED_C
        )
        # Track 3: Sonic Slowness (Delta t)
        self.tr_dt = self.build_log_track(
            x_center=0.45, width=1.6, title_str="Sonic Log", unit_str="190   Δt (μs/ft)   50", color=TEAL_B
        )
        # Track 4: Derived Velocity Vp(z) (Raw + Blocked Model)
        self.tr_vp = self.build_log_track(
            x_center=2.65, width=1.9, title_str="Wave Speed Vp", unit_str="1500  Vp (m/s)  4800", color=YELLOW_C
        )

        # Formula callout on the right during logging
        formula_card = VGroup(
            Text("How Logs Unlock Vp(z):", font_size=20, color=YELLOW_C),
            MathTex(r"1.\;\text{GR} \rightarrow \text{Shale vs. Reservoir}", font_size=21, color=GREEN_C),
            MathTex(r"2.\;\rho_b, S_w \rightarrow \text{Mass } m \text{ \& Fluid}", font_size=21, color=RED_C),
            MathTex(r"3.\;\Delta t \rightarrow \text{Travel Time / ft}", font_size=21, color=TEAL_B),
            MathTex(r"V_p(z) = \frac{1}{\Delta t(z)} = \sqrt{\frac{\kappa(\rho_b, S_w)}{\rho_b(z)}}", font_size=23, color=YELLOW_C),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([5.3, 0.2, 0])
        formula_box = SurroundingRectangle(formula_card, color=GREY_C, buff=0.2, corner_radius=0.1, stroke_width=1.5)

        self.play(
            FadeIn(self.top_title),
            FadeIn(self.geo_col),
            FadeIn(self.tr_gr["group"]),
            FadeIn(self.tr_rho["group"]),
            FadeIn(self.tr_dt["group"]),
            FadeIn(self.tr_vp["group"]),
            FadeIn(formula_card),
            Create(formula_box),
            run_time=1.0
        )

        # Wireline logging tool (sonde) + cable descending the borehole
        depth_tracker = ValueTracker(0.01)
        well_x = -5.6

        cable = always_redraw(lambda: Line(
            [well_x, self.z_top + 0.35, 0],
            [well_x, self.z_top - depth_tracker.get_value() * self.col_h, 0],
            color=GREY_A, stroke_width=2.5
        ))
        sonde = always_redraw(lambda: RoundedRectangle(
            width=0.18, height=0.42, corner_radius=0.06,
            fill_color=YELLOW_C, fill_opacity=1.0, stroke_color=WHITE, stroke_width=1.5
        ).move_to([well_x, self.z_top - depth_tracker.get_value() * self.col_h, 0]))

        # Dynamic log curves drawn as the tool logs downward
        gr_curve = always_redraw(lambda: self.get_partial_curve(
            self.tr_gr, self.model.gr, 0.0, 150.0, depth_tracker.get_value(), GREEN_C
        ))
        rho_curve = always_redraw(lambda: self.get_partial_curve(
            self.tr_rho, self.model.rho, 1.9, 2.9, depth_tracker.get_value(), RED_C
        ))
        sw_curve = always_redraw(lambda: self.get_partial_curve(
            self.tr_rho, self.model.sw, 0.0, 1.1, depth_tracker.get_value(), BLUE_C, stroke_w=1.8
        ))
        # Note: Sonic Delta-t is plotted reversed (high slowness on left, low slowness/fast on right)
        dt_curve = always_redraw(lambda: self.get_partial_curve(
            self.tr_dt, self.model.dt, 190.0, 50.0, depth_tracker.get_value(), TEAL_B
        ))
        vp_raw_curve = always_redraw(lambda: self.get_partial_curve(
            self.tr_vp, self.model.vp, 1500.0, 4800.0, depth_tracker.get_value(), YELLOW_D, stroke_w=2.0
        ))

        self.add(cable, sonde, gr_curve, rho_curve, sw_curve, dt_curve, vp_raw_curve)

        # Animate logging from surface (z=0) to bottom (z=1000m)
        self.play(depth_tracker.animate.set_value(1.0), run_time=4.5, rate_func=linear)

        # Lock curves in place and overlay the Blocked Velocity Model Vp_block(z)
        for mob in [cable, sonde, gr_curve, rho_curve, sw_curve, dt_curve, vp_raw_curve]:
            mob.clear_updaters()

        self.vp_blocked_curve = self.get_partial_curve(
            self.tr_vp, self.model.vp_block, 1500.0, 4800.0, 1.0, WHITE, stroke_w=3.8
        )
        block_lbl = Text("Blocked Vp(z) Model", font_size=16, color=WHITE).next_to(self.tr_vp["box"], DOWN, buff=0.1)

        self.play(Create(self.vp_blocked_curve), FadeIn(block_lbl), run_time=1.0)
        self.wait(1.0)

        # Save references for Act 3 transition
        self.formula_group = VGroup(formula_card, formula_box)
        self.logging_extras = VGroup(cable, sonde, block_lbl)
        self.static_curves = VGroup(gr_curve, rho_curve, sw_curve, dt_curve, vp_raw_curve, self.vp_blocked_curve)

    # -------------------------------------------------------------------------
    # ACT 3: Forward Wave Simulation Using the Logged Velocity Model
    # -------------------------------------------------------------------------
    def act_3_forward_wave_simulation(self):
        new_title = Text(
            "3. Solving the Wave Equation with Logged Vp(z) & ρb(z)",
            font_size=26, color=BLUE_B
        ).to_edge(UP, buff=0.22)

        # Remove formula card on the right to open the Wave Propagation & Surface Trace arena
        self.play(
            ReplacementTransform(self.top_title, new_title),
            FadeOut(self.formula_group),
            FadeOut(self.logging_extras),
            run_time=0.8
        )

        # Build the 1D Wave Propagation Column (x = 4.55) & Surface Seismic Trace (x = 6.15)
        sim_x = 4.55
        sim_w = 1.35
        sim_box = Rectangle(width=sim_w, height=self.col_h, stroke_color=WHITE, stroke_width=1.8).move_to(
            [sim_x, 0.5 * (self.z_top + self.z_bot), 0]
        )
        sim_hdr = Text("Wavefield u(z,t)", font_size=17, color=ORANGE).next_to(sim_box, UP, buff=0.22)

        # Layer boundary dashed lines extending across Vp track and Wavefield column
        interface_lines = VGroup()
        for z_int in self.model.interfaces:
            y_pos = self.z_top - z_int * self.col_h
            interface_lines.add(DashedLine(
                [self.tr_vp["box"].get_left()[0], y_pos, 0],
                [sim_box.get_right()[0], y_pos, 0],
                color=GREY_B, stroke_width=1.5, stroke_opacity=0.7
            ))

        # Coupled oscillating rock particles + vertical waveform inside the simulation column
        n_vis_masses = 36
        vis_indices = np.linspace(0, self.model.N - 1, n_vis_masses, dtype=int)
        rock_dots = VGroup(*[
            Dot(radius=0.045, color=BLUE_B, fill_opacity=0.85) for _ in range(n_vis_masses)
        ])
        wave_curve = VMobject(color=ORANGE, stroke_width=3.5)

        # Surface Geophone & Recorded Wiggle Trace on the far right (x = 6.15)
        trace_x = 6.15
        trace_w = 1.25
        trace_box = Rectangle(width=trace_w, height=self.col_h, stroke_color=GREY_B, stroke_width=1.5).move_to(
            [trace_x, 0.5 * (self.z_top + self.z_bot), 0]
        )
        trace_hdr = Text("Surface Trace", font_size=17, color=YELLOW_C).next_to(trace_box, UP, buff=0.22)
        trace_sub = Text("Time t ↓", font_size=14, color=GREY_B).next_to(trace_hdr, DOWN, buff=0.04)

        geophone = RegularPolygon(n=3, fill_color=YELLOW_C, fill_opacity=1.0, stroke_color=WHITE, stroke_width=1.5)
        geophone.scale(0.14).rotate(PI).move_to([sim_x, self.z_top + 0.12, 0])

        surface_trace_curve = VMobject(color=YELLOW_C, stroke_width=3.0)

        self.play(
            Create(sim_box), FadeIn(sim_hdr), Create(interface_lines),
            FadeIn(rock_dots), Create(trace_box), FadeIn(trace_hdr), FadeIn(trace_sub),
            FadeIn(geophone),
            run_time=0.9
        )
        self.add(wave_curve, surface_trace_curve)

        # Initialize the physics solver using the exact logged model
        solver = HeterogeneousWaveSolver1D(self.model)
        recorded_times = []
        recorded_amps = []
        max_sim_time = 6.2

        def update_wave_sim(mob, dt):
            solver.step(dt, substeps=22)

            # 1. Update live wavefield curve u(z, t)
            wave_pts = []
            for i in range(self.model.N):
                y_pos = self.z_top - self.model.z_norm[i] * self.col_h
                x_pos = sim_x + np.clip(solver.u[i] * 0.48, -sim_w * 0.46, sim_w * 0.46)
                wave_pts.append([x_pos, y_pos, 0])
            wave_curve.set_points_as_corners(wave_pts)

            # 2. Update oscillating rock particles (vertical longitudinal displacement)
            for k, idx in enumerate(vis_indices):
                y_eq = self.z_top - self.model.z_norm[idx] * self.col_h
                y_disp = y_eq - solver.u[idx] * 0.14
                rock_dots[k].move_to([sim_x - 0.38, y_disp, 0])

            # 3. Update surface geophone trace u(z=0, t)
            if solver.t <= max_sim_time:
                recorded_times.append(solver.t)
                recorded_amps.append(solver.u[1])
                if len(recorded_times) > 1:
                    t_pts = []
                    for t_val, amp in zip(recorded_times, recorded_amps):
                        ty = self.z_top - (t_val / max_sim_time) * self.col_h
                        tx = trace_x + np.clip(amp * 0.45, -trace_w * 0.45, trace_w * 0.45)
                        t_pts.append([tx, ty, 0])
                    surface_trace_curve.set_points_as_corners(t_pts)

        update_wave_sim(wave_curve, 0.0)
        wave_curve.add_updater(update_wave_sim)
        self.wait(max_sim_time)
        wave_curve.remove_updater(update_wave_sim)
        self.wait(1.5)

    # -------------------------------------------------------------------------
    # HELPER METHODS FOR GEOLOGICAL COLUMN & LOG TRACKS
    # -------------------------------------------------------------------------
    def build_geological_column(self, x_center: float, width: float) -> VGroup:
        group = VGroup()
        bounds = [0.0] + self.model.interfaces + [1.0]
        names = ["Shale", "Gas Sand", "Limestone", "Deep Shale"]
        colors = ["#3b4d3b", "#d9a441", "#3a6ea5", "#2d3b2d"]
        vp_tags = ["2210 m/s", "1850 m/s", "4230 m/s", "2900 m/s"]

        for i in range(4):
            y1 = self.z_top - bounds[i] * self.col_h
            y2 = self.z_top - bounds[i + 1] * self.col_h
            h = y1 - y2
            rect = Rectangle(
                width=width, height=h,
                fill_color=colors[i], fill_opacity=0.65,
                stroke_color=GREY_B, stroke_width=1.2
            ).move_to([x_center, 0.5 * (y1 + y2), 0])

            lbl = VGroup(
                Text(names[i], font_size=15, color=WHITE),
                Text(vp_tags[i], font_size=13, color=YELLOW_B)
            ).arrange(DOWN, buff=0.05).move_to(rect.get_center())
            group.add(rect, lbl)

        # Central borehole shaft
        borehole = Rectangle(
            width=0.24, height=self.col_h,
            fill_color="#0b0f17", fill_opacity=0.85,
            stroke_color=GREY_A, stroke_width=1.2
        ).move_to([x_center, 0.5 * (self.z_top + self.z_bot), 0])

        hdr = Text("Wellbore & Layers", font_size=17, color=WHITE).next_to(group, UP, buff=0.22)
        group.add(borehole, hdr)
        return group

    def build_log_track(self, x_center: float, width: float, title_str: str, unit_str: str, color) -> dict:
        box = Rectangle(
            width=width, height=self.col_h,
            fill_color="#121824", fill_opacity=0.6,
            stroke_color=GREY_C, stroke_width=1.5
        ).move_to([x_center, 0.5 * (self.z_top + self.z_bot), 0])

        # Horizontal depth grid lines inside track
        grid = VGroup()
        for frac in [0.25, 0.5, 0.75]:
            y = self.z_top - frac * self.col_h
            grid.add(Line(
                [x_center - width / 2, y, 0], [x_center + width / 2, y, 0],
                color=GREY_D, stroke_width=1.0
            ))

        hdr = Text(title_str, font_size=17, color=color).next_to(box, UP, buff=0.22)
        sub = Text(unit_str, font_size=12, color=GREY_B).next_to(hdr, DOWN, buff=0.04)

        return {
            "box": box,
            "x_left": x_center - width / 2.0,
            "width": width,
            "group": VGroup(box, grid, hdr, sub),
        }

    def get_partial_curve(
        self, track: dict, values: np.ndarray, vmin: float, vmax: float,
        depth_frac: float, color, stroke_w: float = 2.6
    ) -> VMobject:
        max_idx = max(2, int(depth_frac * (self.model.N - 1)))
        pts = []
        for i in range(max_idx):
            y = self.z_top - self.model.z_norm[i] * self.col_h
            norm_x = np.clip((values[i] - vmin) / (vmax - vmin), 0.02, 0.98)
            x = track["x_left"] + norm_x * track["width"]
            pts.append([x, y, 0])
        curve = VMobject(color=color, stroke_width=stroke_w)
        curve.set_points_as_corners(pts)
        return curve