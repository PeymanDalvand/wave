from manim import *
import numpy as np


def make_spring_vertices(p1: np.ndarray, p2: np.ndarray, coils: int = 8, radius: float = 0.12) -> list[np.ndarray]:
    """Generate 3D vertices for a dynamic zig-zag spring between p1 and p2."""
    diff = p2 - p1
    length = np.linalg.norm(diff)
    if length < 1e-4:
        return [p1, p2]
    t_hat = diff / length
    n_hat = np.array([-t_hat[1], t_hat[0], 0.0])

    pts = [p1, p1 + 0.1 * diff]
    n_peaks = 2 * coils
    for k in range(n_peaks):
        frac = 0.1 + 0.8 * (k + 0.5) / n_peaks
        sign = 1.0 if k % 2 == 0 else -1.0
        pts.append(p1 + frac * diff + sign * radius * n_hat)
    pts.extend([p1 + 0.9 * diff, p2])
    return pts


class CoupledChainSolver:
    """
    1D coupled mass-spring chain solver derived from macroscopic (rho, kappa)
    so that wave speed c = sqrt(kappa / rho) remains invariant as dx -> 0.
    """

    def __init__(self, n_masses: int, length: float = 10.0, rho: float = 1.0, kappa: float = 6.25, area: float = 1.0):
        self.N = n_masses
        self.L = length
        self.dx = length / n_masses
        self.rho = rho
        self.kappa = kappa
        self.area = area
        self.c = np.sqrt(kappa / rho)

        # Microscopic lumped parameters mapped from macroscopic continuum properties
        self.m = rho * area * self.dx
        self.K = kappa * area / self.dx

        self.x_eq = np.linspace(0.0, length, n_masses)
        self.u = np.zeros(n_masses, dtype=np.float64)
        self.vel = np.zeros(n_masses, dtype=np.float64)
        self.acc = np.zeros(n_masses, dtype=np.float64)
        self.t = 0.0

        # Absorbing sponge damping at the right boundary to prevent reflections
        self.damping = np.zeros(n_masses, dtype=np.float64)
        sponge_len = max(3, int(0.22 * n_masses))
        for idx in range(n_masses - sponge_len, n_masses):
            s = (idx - (n_masses - sponge_len)) / sponge_len
            self.damping[idx] = 8.0 * (s ** 2)

    def step(self, dt: float, source_fn=None, substeps: int = 12):
        dt_sub = dt / substeps
        k_over_m = self.K / self.m

        for _ in range(substeps):
            self.t += dt_sub
            if source_fn is not None:
                self.u[0] = source_fn(self.t)
                self.vel[0] = 0.0

            # F = ma on interior masses: K * (u_{i+1} - 2*u_i + u_{i-1})
            self.acc[1:-1] = (
                k_over_m * (self.u[2:] - 2.0 * self.u[1:-1] + self.u[:-2])
                - self.damping[1:-1] * self.vel[1:-1]
            )
            self.vel[1:-1] += self.acc[1:-1] * dt_sub
            self.u[1:-1] += self.vel[1:-1] * dt_sub

    def get_pressure(self) -> np.ndarray:
        """Compute acoustic pressure p = -kappa * du/dx via central differences."""
        du_dx = np.gradient(self.u, self.dx)
        return -self.kappa * du_dx


class MassSpringToAcousticWave(Scene):
    def construct(self):
        self.camera.background_color = "#0e1117"

        self.act_1_single_oscillator()
        self.clear_stage()

        self.act_2_discrete_coupled_chain()
        self.clear_stage()

        self.act_3_continuum_limit()

    def clear_stage(self):
        for m in self.mobjects:
            m.clear_updaters()
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.6)

    # -------------------------------------------------------------------------
    # ACT 1: Single Mass-Spring Oscillator (Amplitude = Distance from Rest -> Graph)
    # -------------------------------------------------------------------------
    def act_1_single_oscillator(self):
        title = Text("1. Single Oscillator: Amplitude & Temporal Vibration", font_size=28, color=BLUE_B).to_edge(
            UP, buff=0.30
        )
        eq = MathTex(
            r"F = ma \implies m\frac{d^2u}{dt^2} = -Ku",
            font_size=33,
        ).next_to(title, DOWN, buff=0.16)
        mappings = VGroup()
        for symbol, substitution, color in (
            ("F", "-Ku", RED_C),
            ("a", r"\frac{d^2u}{dt^2}", BLUE_B),
        ):
            source = MathTex(symbol, font_size=26, color=color)
            target = MathTex(substitution, font_size=26, color=color)
            box = SurroundingRectangle(target, color=color, buff=0.09, stroke_width=2)
            arrow = Arrow(LEFT * 0.26, RIGHT * 0.26, buff=0, color=color, stroke_width=3)
            mappings.add(VGroup(source, arrow, VGroup(box, target)).arrange(RIGHT, buff=0.16))
        mappings.arrange(RIGHT, buff=0.95).next_to(eq, DOWN, buff=0.18)

        # Physical anchor wall & Resting Position (u = 0)
        wall_x = -5.45
        eq_x = -2.35
        center_y = -0.58
        amp = 1.10
        omega = 3.2

        wall = Line([wall_x, center_y - 1.0, 0], [wall_x, center_y + 1.0, 0], stroke_width=6, color=GREY_B)
        eq_dashed = DashedLine(
            [eq_x, center_y - 1.42, 0],
            [eq_x, center_y + 1.22, 0],
            color=GREY_A,
            stroke_width=2.2,
            stroke_opacity=0.80,
            dash_length=0.09,
        )
        eq_label = VGroup(
            Text("Resting Position", font_size=15, color=GREY_A),
            MathTex(r"x_0 \;(u = 0)", font_size=21, color=GREY_B),
        ).arrange(DOWN, buff=0.05).next_to(eq_dashed, DOWN, buff=0.08)

        # Symmetric +/- Amplitude turnaround markers around the resting position
        disp_y = center_y - 0.72
        plus_a_phys_tick = DashedLine(
            [eq_x + amp, disp_y - 0.18, 0], [eq_x + amp, center_y + 0.45, 0],
            color=TEAL_A, stroke_width=1.6, stroke_opacity=0.55, dash_length=0.07,
        )
        minus_a_phys_tick = DashedLine(
            [eq_x - amp, disp_y - 0.18, 0], [eq_x - amp, center_y + 0.45, 0],
            color=ORANGE, stroke_width=1.6, stroke_opacity=0.55, dash_length=0.07,
        )
        plus_a_phys_lbl = MathTex("+A", font_size=21, color=TEAL_A).move_to([eq_x + amp + 0.28, disp_y, 0])
        minus_a_phys_lbl = MathTex("-A", font_size=21, color=ORANGE).move_to([eq_x - amp - 0.28, disp_y, 0])

        # Start at rest (u = 0), then pull out to u = +A before releasing!
        state = {"u": 0.0, "t": 0.0}

        front = Square(side_length=0.75, fill_color=BLUE_D, fill_opacity=1, stroke_color=BLUE_B, stroke_width=1.5)
        depth = RIGHT * 0.18 + UP * 0.14
        upper_left, upper_right = front.get_corner(UL), front.get_corner(UR)
        lower_right = front.get_corner(DR)
        top = Polygon(
            upper_left, upper_right, upper_right + depth, upper_left + depth,
            fill_color=BLUE_C, fill_opacity=1, stroke_color=BLUE_B, stroke_width=1.5,
        )
        side = Polygon(
            upper_right, lower_right, lower_right + depth, upper_right + depth,
            fill_color=BLUE_E, fill_opacity=1, stroke_color=BLUE_B, stroke_width=1.5,
        )
        mass_label = MathTex("m", font_size=28).move_to(front)
        center_pin = Dot(front.get_bottom(), radius=0.048, color=YELLOW_C)
        mass_box = VGroup(top, side, front, mass_label, center_pin)
        mass_box.shift(np.array([eq_x + state["u"], center_y, 0]) - front.get_center())

        spring = VGroup(
            VMobject(color=GREY_D, stroke_width=6),
            VMobject(color=GREY_A, stroke_width=2.8),
        )
        coil_phase = np.linspace(0, 8 * TAU, 161)
        coil_taper = np.sin(np.pi * np.clip(coil_phase / TAU, 0, 1) / 2) * np.sin(
            np.pi * np.clip((coil_phase[-1] - coil_phase) / TAU, 0, 1) / 2
        )
        anchor = np.array([wall_x, center_y, 0])

        def update_coil():
            tip = front.get_left() + LEFT * 0.12
            points = anchor + (coil_phase / coil_phase[-1])[:, None] * (tip - anchor)
            points[:, 0] += 0.075 * coil_taper * np.cos(coil_phase)
            points[:, 1] += 0.18 * coil_taper * np.sin(coil_phase)
            points = np.vstack((points, front.get_left() + RIGHT * 0.14))
            for strand in spring:
                strand.set_points_as_corners(points)

        update_coil()

        # Restoring Force vector above the mass
        force_shaft = VMobject(stroke_color=RED_C, stroke_width=3)
        force_head = VMobject(fill_color=RED_C, fill_opacity=1, stroke_width=0)
        force_arrow = VGroup(force_shaft, force_head)
        force_label = MathTex(r"F = -Ku", font_size=25, color=RED_C)

        def update_force_arrow(curr_x: float):
            signed_length = -0.55 * state["u"]
            direction = RIGHT if signed_length >= 0 else LEFT
            length = abs(signed_length)
            head_length = 0.11
            start = np.array([curr_x, center_y + 0.65, 0])
            tip = start + length * direction
            base = tip - head_length * direction
            visible = float(length > head_length)
            force_shaft.set_points_as_corners([start, base])
            force_shaft.set_stroke(opacity=visible)
            force_head.set_points_as_corners([tip, base + UP * 0.05, base + DOWN * 0.05, tip])
            force_head.set_fill(opacity=visible)
            force_label.next_to((start + tip) / 2, UP, buff=0.14)
            force_label.set_opacity(visible)

        # Time-history axes on the right (1:1 vertical scale with physical horizontal u!)
        ax = Axes(
            x_range=[0, 6, 1],
            y_range=[-1.5, 1.5, 0.5],
            x_length=5.35,
            y_length=2.85,
            axis_config={"include_tip": False, "color": GREY_B},
        ).to_edge(RIGHT, buff=0.65)
        ax.shift(np.array([0.0, center_y - ax.c2p(0, 0)[1], 0.0]))

        ax_labels = VGroup(
            MathTex("t", font_size=26).next_to(ax.x_axis, RIGHT, buff=0.14),
            MathTex(r"u(t)", font_size=26, color=YELLOW_C).next_to(ax.y_axis, UP, buff=0.10),
        )
        rest_axis_tag = Text("Rest (0)", font_size=13, color=GREY_A).next_to(
            ax.c2p(0.0, 0.0), LEFT, buff=0.10
        )

        # +/- Amplitude envelope lines & labels on the u(t) graph
        plus_a_graph_line = DashedLine(
            ax.c2p(0, amp), ax.c2p(6.0, amp),
            color=TEAL_A, stroke_width=1.6, stroke_opacity=0.55, dash_length=0.08,
        )
        minus_a_graph_line = DashedLine(
            ax.c2p(0, -amp), ax.c2p(6.0, -amp),
            color=ORANGE, stroke_width=1.6, stroke_opacity=0.55, dash_length=0.08,
        )
        plus_a_graph_lbl = MathTex("+A", font_size=21, color=TEAL_A).next_to(ax.c2p(0, amp), LEFT, buff=0.10)
        minus_a_graph_lbl = MathTex("-A", font_size=21, color=ORANGE).next_to(ax.c2p(0, -amp), LEFT, buff=0.10)

        # Live synchronized displacement arrows:
        #   1) Horizontal arrow under the block (distance from Resting Position x_0)
        #   2) Vertical arrow on the graph (height from Resting Line u = 0)
        phys_drop_tick = DashedLine(ORIGIN, DOWN * 0.1, color=YELLOW_C, stroke_width=1.5, dash_length=0.05)
        phys_disp_shaft = VMobject(stroke_width=4.0)
        phys_disp_head = VMobject(fill_opacity=1.0, stroke_width=0.0)
        phys_disp_arrow = VGroup(phys_disp_shaft, phys_disp_head)

        graph_disp_shaft = VMobject(stroke_width=4.0)
        graph_disp_head = VMobject(fill_opacity=1.0, stroke_width=0.0)
        graph_disp_arrow = VGroup(graph_disp_shaft, graph_disp_head)
        graph_dot = Dot(ax.c2p(0, 0), radius=0.07, color=YELLOW_C)
        trace_curve = VMobject(color=YELLOW_C, stroke_width=3.5)
        trace_curve.set_points_as_corners([ax.c2p(0.0, 0.0), ax.c2p(0.001, 0.0)])

        def _set_signed_arrow(shaft: VMobject, head: VMobject, p_start: np.ndarray, p_end: np.ndarray, color):
            vec = p_end - p_start
            dist = float(np.linalg.norm(vec))
            head_len = 0.12
            if dist <= 0.04:
                shaft.set_stroke(opacity=0.0)
                head.set_fill(opacity=0.0)
                return
            u_dir = vec / dist
            perp = np.array([-u_dir[1], u_dir[0], 0.0])
            hl = min(head_len, 0.55 * dist)
            base = p_end - hl * u_dir
            shaft.set_points_as_corners([p_start, base])
            shaft.set_stroke(color=color, opacity=1.0)
            head.set_points_as_corners([p_end, base + 0.065 * perp, base - 0.065 * perp, p_end])
            head.set_fill(color=color, opacity=1.0)

        def sync_visuals_to_state():
            u_val = float(state["u"])
            t_val = float(np.clip(state["t"], 0.0, 6.0))
            curr_x = eq_x + u_val
            col = TEAL_A if u_val >= 0.0 else ORANGE

            mass_box.shift(np.array([curr_x, center_y, 0]) - front.get_center())
            update_coil()
            update_force_arrow(curr_x)

            phys_drop_tick.put_start_and_end_on([curr_x, front.get_bottom()[1], 0], [curr_x, disp_y, 0])
            _set_signed_arrow(
                phys_disp_shaft, phys_disp_head,
                np.array([eq_x, disp_y, 0.0]), np.array([curr_x, disp_y, 0.0]), col,
            )

            p_g0 = ax.c2p(t_val, 0.0)
            p_gu = ax.c2p(t_val, u_val)
            _set_signed_arrow(graph_disp_shaft, graph_disp_head, p_g0, p_gu, col)
            graph_dot.move_to(p_gu)

        sync_visuals_to_state()

        # Permanent Amplitude A bracket revealed at the 2nd positive peak on the graph (t = 2*pi/omega)
        t_peak_2 = float(TAU / omega)
        peak_bracket = DoubleArrow(
            ax.c2p(t_peak_2, 0.0), ax.c2p(t_peak_2, amp),
            buff=0.03, color=GREEN_B, stroke_width=2.6, tip_length=0.12,
        )
        peak_lbl = Text("Amplitude A", font_size=14, color=GREEN_B).next_to(
            ax.c2p(t_peak_2, amp), UP, buff=0.08
        )
        peak_callout = VGroup(peak_bracket, peak_lbl).set_opacity(0.0)

        # Group all dynamic mobjects together so Manim redraws every moving part on every frame!
        live_osc_group = VGroup(
            spring, mass_box, force_arrow, force_label,
            phys_drop_tick, phys_disp_arrow,
            trace_curve, graph_disp_arrow, peak_callout, graph_dot,
        )

        # Step 1: Introduce oscillator at its Resting Position (u = 0) & empty u(t) graph
        self.play(Write(title), FadeIn(eq), run_time=0.8)
        self.play(
            Create(wall), Create(eq_dashed), FadeIn(eq_label),
            Create(spring), FadeIn(mass_box), FadeIn(mappings),
            Create(ax), FadeIn(ax_labels), FadeIn(rest_axis_tag), FadeIn(graph_dot),
            run_time=0.9,
        )
        self.add(live_osc_group)
        self.wait(0.4)

        # Step 2: Pull mass from Resting Position (u = 0) to Amplitude (+A) & map 1:1 onto graph!
        pull_tracker = ValueTracker(0.0)

        def update_pull(_mob):
            state["u"] = float(pull_tracker.get_value())
            sync_visuals_to_state()
            p0 = ax.c2p(0.0, state["u"])
            trace_curve.set_points_as_corners([p0, p0 + RIGHT * 0.001])

        live_osc_group.add_updater(update_pull)
        self.play(
            pull_tracker.animate.set_value(amp),
            Create(plus_a_phys_tick), Create(minus_a_phys_tick),
            FadeIn(plus_a_phys_lbl), FadeIn(minus_a_phys_lbl),
            Create(plus_a_graph_line), Create(minus_a_graph_line),
            FadeIn(plus_a_graph_lbl), FadeIn(minus_a_graph_lbl),
            run_time=1.5,
            rate_func=smooth,
        )
        live_osc_group.remove_updater(update_pull)
        update_pull(live_osc_group)

        # Highlight how horizontal distance from rest maps directly to vertical height on the graph
        phys_amp_txt = Text("Distance from Rest = Amplitude A", font_size=14, color=TEAL_A).move_to(
            [eq_x + 0.5 * amp, disp_y - 0.28, 0]
        )
        phys_amp_bg = RoundedRectangle(
            width=phys_amp_txt.width + 0.18, height=phys_amp_txt.height + 0.10,
            corner_radius=0.05, fill_color="#0e1117", fill_opacity=0.92, stroke_width=0.0,
        ).move_to(phys_amp_txt)
        phys_amp_tag = VGroup(phys_amp_bg, phys_amp_txt)

        bridge_curve = CurvedArrow(
            np.array([eq_x + 0.72 * amp, disp_y - 0.06, 0]),
            ax.c2p(0.0, 0.55 * amp) + LEFT * 0.16,
            angle=0.38, color=YELLOW_C, stroke_width=2.6, tip_length=0.16,
        )
        amp_banner = Text(
            "Amplitude (A) = Max distance from Resting Position  |  Right (+u) plots UP, Left (-u) plots DOWN",
            font_size=16, color=YELLOW_C,
        ).move_to([0.0, -3.48, 0])
        if amp_banner.width > 12.6:
            amp_banner.scale_to_fit_width(12.6)

        self.play(
            FadeIn(phys_amp_tag),
            Create(bridge_curve),
            FadeIn(amp_banner),
            run_time=0.9,
        )
        self.wait(1.3)
        self.play(FadeOut(bridge_curve), FadeOut(phys_amp_tag), run_time=0.45)

        # Step 3: Release & oscillate smoothly while live horizontal/vertical arrows track u(t)!
        t_osc = ValueTracker(0.0)

        def update_single(_mob):
            t_now = float(t_osc.get_value())
            state["t"] = t_now
            state["u"] = amp * float(np.cos(omega * t_now))
            sync_visuals_to_state()

            n_pts = max(2, int(round(t_now * 45)) + 1)
            ts = np.linspace(0.0, min(t_now, 6.0), n_pts)
            us = amp * np.cos(omega * ts)
            trace_curve.set_points_as_corners([ax.c2p(float(ti), float(ui)) for ti, ui in zip(ts, us)])

            if t_now >= t_peak_2:
                op = float(np.clip((t_now - t_peak_2) / 0.25, 0.0, 1.0))
                peak_callout.set_opacity(op)

        live_osc_group.add_updater(update_single)
        self.play(t_osc.animate.set_value(5.6), run_time=5.6, rate_func=linear)
        live_osc_group.remove_updater(update_single)
        update_single(live_osc_group)
        self.wait(1.0)

    # -------------------------------------------------------------------------
    # ACT 2: Discrete 1D Coupled Chain (Spatial Coupling via Hooke's Law)
    # -------------------------------------------------------------------------
    def act_2_discrete_coupled_chain(self):
        title = Text("2. Coupled 1D Mass-Spring Chain: Spatial Stencil", font_size=28, color=BLUE_B).to_edge(UP, buff=0.35)
        eq = MathTex(
            r"m\frac{d^2u_i}{dt^2} = \underbrace{K(u_{i+1}-u_i)}_{F_{\text{right}}} - \underbrace{K(u_i-u_{i-1})}_{F_{\text{left}}} = K(u_{i+1} - 2u_i + u_{i-1})",
            font_size=30
        ).next_to(title, DOWN, buff=0.2)

        n_chain = 15
        solver = CoupledChainSolver(n_masses=n_chain, length=11.0, rho=1.0, kappa=5.5)

        chain_y = 0.65
        x_left = -5.5
        scale_disp = 0.38  # Keep compression visible without letting neighboring masses overlap
        focus_idx = 6      # Highlighted mass "i"

        springs = VGroup(*[
            VGroup(VMobject(stroke_width=4.6), VMobject(stroke_width=2.0))
            for _ in range(n_chain - 1)
        ])
        masses = VGroup()
        front_faces = []
        depth = RIGHT * 0.07 + UP * 0.06
        for i in range(n_chain):
            front_color, top_color, side_color = (
                (YELLOW_D, YELLOW_A, GOLD_E) if i == focus_idx else (BLUE_D, BLUE_B, BLUE_E)
            )
            front = Square(
                side_length=0.36 if i == focus_idx else 0.28,
                fill_color=front_color, fill_opacity=1,
                stroke_color=top_color, stroke_width=1.1,
            )
            upper_left, upper_right = front.get_corner(UL), front.get_corner(UR)
            lower_right = front.get_corner(DR)
            top = Polygon(
                upper_left, upper_right, upper_right + depth, upper_left + depth,
                fill_color=top_color, fill_opacity=1, stroke_width=0,
            )
            side = Polygon(
                upper_right, lower_right, lower_right + depth, upper_right + depth,
                fill_color=side_color, fill_opacity=1, stroke_width=0,
            )
            masses.add(VGroup(top, side, front))
            front_faces.append(front)

        coil_fraction = np.linspace(0, 1, 81)
        coil_phase = 4 * TAU * coil_fraction
        coil_taper = np.minimum(1, 8 * np.minimum(coil_fraction, 1 - coil_fraction))

        i_label = MathTex("m_i", font_size=26, color=YELLOW_C)
        strain_legend = VGroup(
            Text("compressed", font_size=17, color=RED_C),
            Text("stretched", font_size=17, color=BLUE_C),
        ).arrange(RIGHT, buff=0.45).move_to([3.9, 1.25, 0])

        # Lower plot for discrete displacement u_i (distance of each mass from its resting position)
        ax = Axes(
            x_range=[0, 11.0, 1.0],
            y_range=[-1.1, 1.1, 0.5],
            x_length=11.0,
            y_length=2.4,
            axis_config={"include_tip": False, "color": GREY_B},
        ).shift(DOWN * 1.9)
        ax_label = VGroup(
            MathTex(r"u_i(t)", font_size=26, color=YELLOW_C),
            Text("= Distance from Rest", font_size=15, color=GREY_A),
        ).arrange(RIGHT, buff=0.14).next_to(ax.y_axis, UP, buff=0.08).align_to(ax.y_axis, LEFT)

        # Resting-position alignment guide for highlighted mass m_i down to its stem on the graph
        focus_rest_x = x_left + solver.x_eq[focus_idx]
        focus_rest_line = DashedLine(
            [focus_rest_x, chain_y + 0.48, 0],
            ax.c2p(solver.x_eq[focus_idx], 0.0),
            color=GREY_B, stroke_width=1.5, stroke_opacity=0.55, dash_length=0.07,
        )
        focus_rest_tag = Text("Rest", font_size=13, color=GREY_A).move_to(
            [focus_rest_x, chain_y - 0.54, 0]
        )
        focus_disp_line = Line(
            [focus_rest_x, chain_y - 0.32, 0], [focus_rest_x, chain_y - 0.32, 0],
            color=YELLOW_C, stroke_width=4.0,
        )

        stems = VGroup(*[
            Line(ORIGIN, UP * 0.01, color=YELLOW_C if i == focus_idx else BLUE_C, stroke_width=4.0 if i == focus_idx else 3.0)
            for i in range(n_chain)
        ])
        dots = VGroup(*[Dot(radius=0.065 if i == focus_idx else 0.058, color=YELLOW_C if i == focus_idx else TEAL_B) for i in range(n_chain)])
        envelope = VMobject(color=TEAL_C, stroke_width=2, stroke_opacity=0.6)

        def source_wavelet(t):
            # Single smooth Gaussian derivative pulse
            t0 = 0.9
            tau = (t - t0) / 0.28
            return -0.85 * tau * np.exp(-0.5 * tau ** 2) if t < 2.5 else 0.0

        def make_spring_updater(index):
            left_face, right_face = front_faces[index:index + 2]
            equilibrium_gap = (
                solver.x_eq[index + 1] - solver.x_eq[index]
                - (left_face.width + right_face.width + depth[0]) / 2
            )

            def update_spring(mob):
                start = left_face.get_right() + depth / 2
                end = right_face.get_left()
                visual_extension = scale_disp * (solver.u[index + 1] - solver.u[index])
                strain = visual_extension / equilibrium_gap
                strain_strength = min(abs(strain) / 0.25, 1.0)
                if strain < -0.02:
                    strain_color = interpolate_color(GREY_B, RED, strain_strength)
                elif strain > 0.02:
                    strain_color = interpolate_color(GREY_B, BLUE, strain_strength)
                else:
                    strain_color = GREY_B

                points = start + (end - start) * coil_fraction[:, None]
                points[:, 0] += min(0.035, (end[0] - start[0]) / 12) * coil_taper * np.sin(coil_phase)
                points[:, 1] += 0.10 * coil_taper * np.cos(coil_phase)
                mob[0].set_points_as_corners(points)
                mob[0].set_stroke(color=interpolate_color(strain_color, BLACK, 0.42))
                mob[1].set_points_as_corners(points)
                mob[1].set_stroke(color=interpolate_color(strain_color, WHITE, 0.30))

            return update_spring

        def update_chain(mob, dt):
            solver.step(dt, source_fn=source_wavelet, substeps=10)

            for i in range(n_chain):
                px = x_left + solver.x_eq[i] + scale_disp * solver.u[i]
                masses[i].shift(np.array([px, chain_y, 0]) - front_faces[i].get_center())

            i_label.next_to(masses[focus_idx], UP, buff=0.15)
            focus_curr_x = x_left + solver.x_eq[focus_idx] + scale_disp * solver.u[focus_idx]
            if abs(focus_curr_x - focus_rest_x) > 1e-3:
                focus_disp_line.put_start_and_end_on(
                    [focus_rest_x, chain_y - 0.32, 0], [focus_curr_x, chain_y - 0.32, 0]
                )
                focus_disp_line.set_stroke(
                    color=TEAL_A if solver.u[focus_idx] >= 0 else ORANGE, opacity=1.0
                )
            else:
                focus_disp_line.set_stroke(opacity=0.0)

            pts = []
            for i in range(n_chain):
                base_pt = ax.c2p(solver.x_eq[i], 0)
                top_pt = ax.c2p(solver.x_eq[i], solver.u[i])
                if np.linalg.norm(top_pt - base_pt) < 1e-3:
                    top_pt = base_pt + np.array([0, 1e-3, 0])
                stems[i].put_start_and_end_on(base_pt, top_pt)
                if i == focus_idx:
                    stems[i].set_color(TEAL_A if solver.u[i] >= 0 else ORANGE)
                else:
                    stems[i].set_color(TEAL_B if solver.u[i] >= 0 else ORANGE)
                dots[i].move_to(top_pt)
                pts.append(top_pt)
            envelope.set_points_as_corners(pts)

        simulation_driver = VectorizedPoint()
        self.add(simulation_driver)
        update_chain(masses, 0.0)
        spring_updaters = [make_spring_updater(i) for i in range(n_chain - 1)]
        for spring, updater in zip(springs, spring_updaters):
            updater(spring)
        self.play(Write(title), FadeIn(eq), run_time=0.8)
        self.play(
            Create(focus_rest_line), FadeIn(focus_rest_tag), Create(focus_disp_line),
            Create(springs), FadeIn(masses), FadeIn(i_label), FadeIn(strain_legend),
            Create(ax), FadeIn(ax_label), Create(stems), FadeIn(dots), Create(envelope),
            run_time=0.8
        )
        for spring, updater in zip(springs, spring_updaters):
            spring.add_updater(updater)
        simulation_driver.add_updater(update_chain)

        # Pause at the first negative minimum of u_i, then isolate its two spring forces.
        arrival_time = 3.4
        self.wait(arrival_time)
        simulation_driver.remove_updater(update_chain)
        for spring, updater in zip(springs, spring_updaters):
            spring.remove_updater(updater)

        other_masses = VGroup(*[
            masses[index] for index in range(n_chain) if index != focus_idx
        ])
        other_springs = VGroup(*[
            springs[index]
            for index in range(n_chain - 1)
            if index not in (focus_idx - 1, focus_idx)
        ])
        plot_group = VGroup(
            focus_rest_line, focus_rest_tag, focus_disp_line,
            ax, ax_label, stems, dots, envelope,
        )
        focus_triplet = VGroup(
            springs[focus_idx - 1], masses[focus_idx], springs[focus_idx], i_label
        )
        focus_center = focus_triplet.get_center().copy()

        self.play(
            FadeOut(other_masses), FadeOut(other_springs),
            FadeOut(plot_group), FadeOut(strain_legend),
            focus_triplet.animate.move_to([0, 0.15, 0]),
            run_time=0.9,
        )

        mass_center = masses[focus_idx].get_center()
        right_origin = mass_center + UP * 0.62
        left_origin = mass_center + DOWN * 0.62

        right_neighbor_arrow = Arrow(
            right_origin, right_origin + RIGHT * 1.35,
            buff=0, color=BLUE_C, stroke_width=5,
        )
        right_self_arrow = Arrow(
            right_origin, right_origin + LEFT * 1.35,
            buff=0, color=RED_C, stroke_width=5,
        )
        left_neighbor_arrow = Arrow(
            left_origin, left_origin + LEFT * 1.35,
            buff=0, color=ORANGE, stroke_width=5,
        )
        left_self_arrow = Arrow(
            left_origin, left_origin + RIGHT * 1.35,
            buff=0, color=RED_C, stroke_width=5,
        )

        right_neighbor_label = MathTex(r"Ku_{i+1}", font_size=25, color=BLUE_C)
        right_neighbor_label.next_to(right_neighbor_arrow, UP, buff=0.08)
        right_self_label = MathTex(r"-Ku_i", font_size=25, color=RED_C)
        right_self_label.next_to(right_self_arrow, UP, buff=0.08)
        left_neighbor_label = MathTex(r"Ku_{i-1}", font_size=25, color=ORANGE)
        left_neighbor_label.next_to(left_neighbor_arrow, DOWN, buff=0.08)
        left_self_label = MathTex(r"-Ku_i", font_size=25, color=RED_C)
        left_self_label.next_to(left_self_arrow, DOWN, buff=0.08)

        force_diagram = VGroup(
            right_neighbor_arrow, right_self_arrow,
            left_neighbor_arrow, left_self_arrow,
            right_neighbor_label, right_self_label,
            left_neighbor_label, left_self_label,
        )

        self.play(
            GrowArrow(right_neighbor_arrow), GrowArrow(right_self_arrow),
            GrowArrow(left_neighbor_arrow), GrowArrow(left_self_arrow),
            FadeIn(right_neighbor_label), FadeIn(right_self_label),
            FadeIn(left_neighbor_label), FadeIn(left_self_label),
            run_time=1.2,
        )
        self.wait(2.2)

        self.play(
            FadeOut(force_diagram),
            focus_triplet.animate.move_to(focus_center),
            run_time=0.8,
        )

        resume_fade_time = 0.8
        for spring, updater in zip(springs, spring_updaters):
            spring.add_updater(updater)
        simulation_driver.add_updater(update_chain)
        self.play(
            FadeIn(other_masses, suspend_mobject_updating=False),
            FadeIn(other_springs, suspend_mobject_updating=False),
            FadeIn(plot_group, suspend_mobject_updating=False),
            FadeIn(strain_legend, suspend_mobject_updating=False),
            run_time=resume_fade_time,
        )
        self.wait(5.8 - arrival_time - resume_fade_time)
        simulation_driver.remove_updater(update_chain)
        for spring, updater in zip(springs, spring_updaters):
            spring.remove_updater(updater)

    # -------------------------------------------------------------------------
    # ACT 3: Continuum Limit (dx -> 0 with invariant c = sqrt(kappa / rho))
    # -------------------------------------------------------------------------
    def act_3_continuum_limit(self):
        title = Text("3. Super fine chain", font_size=27, color=BLUE_B).to_edge(UP, buff=0.25)
        discrete_eq = MathTex(
            r"m\frac{d^2u_i}{dt^2}"
            r"=K(u_{i+1}-2u_i+u_{i-1})",
            font_size=28,
        ).next_to(title, DOWN, buff=0.12)
        velocity_tex = r"v = \sqrt{\frac{\kappa}{\rho}}"
        continuum_eq = MathTex(
            r"\rho = \frac{m}{A\Delta x}, \quad \kappa = \frac{K\Delta x}{A} \implies "
            r"\frac{\partial^2u}{\partial t^2} = c^2\frac{\partial^2u}{\partial x^2} "
            r"\quad v = \sqrt{\frac{\kappa}{\rho}}",
            font_size=25,
            substrings_to_isolate=[velocity_tex],
        ).move_to([0, 2.05, 0])
        velocity_term = continuum_eq.get_part_by_tex(velocity_tex)
        velocity_term.set_color(YELLOW_C)
        velocity_box = SurroundingRectangle(
            velocity_term,
            color=YELLOW_C,
            buff=0.08,
            stroke_width=2.5,
        )
        missing_label = Text("We only Need this!", font_size=16, color=YELLOW_C)
        missing_label.next_to(velocity_box, DOWN, buff=0.06)

        # Two solvers sharing the EXACT same macroscopic (rho, kappa), differing only in N
        solver_coarse = CoupledChainSolver(n_masses=14, length=10.0, rho=1.0, kappa=6.25)
        solver_fine = CoupledChainSolver(n_masses=100, length=10.0, rho=1.0, kappa=6.25)

        ax_coarse = Axes(
            x_range=[0, 10, 1], y_range=[-1.1, 1.1, 0.5], x_length=10.5, y_length=1.8,
            axis_config={"include_tip": False, "color": GREY_B}
        ).shift(UP * 0.15)
        lbl_coarse = Text("Coarse Discrete Chain", font_size=20, color=ORANGE).next_to(ax_coarse, UP, buff=0.1).align_to(ax_coarse, LEFT)

        ax_fine = Axes(
            x_range=[0, 10, 1], y_range=[-1.1, 1.1, 0.5], x_length=10.5, y_length=1.8,
            axis_config={"include_tip": False, "color": GREY_B}
        ).shift(DOWN * 2.35)
        lbl_fine = Text("Superfine chain", font_size=20, color=TEAL_B).next_to(ax_fine, UP, buff=0.1).align_to(ax_fine, LEFT)

        coarse_line = VMobject(color=ORANGE, stroke_width=3.0)
        coarse_dots = VGroup(*[Dot(radius=0.065, color=ORANGE) for _ in range(solver_coarse.N)])
        fine_curve = VMobject(color=TEAL_B, stroke_width=3.5)
        live_limit_group = VGroup(coarse_line, coarse_dots, fine_curve)

        def ricker_source(t):
            f0 = 1.1
            t0 = 1.0
            arg = (np.pi * f0 * (t - t0)) ** 2
            return 0.9 * (1.0 - 2.0 * arg) * np.exp(-arg) if t < 2.2 else 0.0

        def update_limit(mob, dt):
            solver_coarse.step(dt, source_fn=ricker_source, substeps=12)
            solver_fine.step(dt, source_fn=ricker_source, substeps=16)

            pts_c = [ax_coarse.c2p(solver_coarse.x_eq[i], solver_coarse.u[i]) for i in range(solver_coarse.N)]
            coarse_line.set_points_as_corners(pts_c)
            for i, pt in enumerate(pts_c):
                coarse_dots[i].move_to(pt)

            pts_f = [ax_fine.c2p(solver_fine.x_eq[i], solver_fine.u[i]) for i in range(solver_fine.N)]
            fine_curve.set_points_as_corners(pts_f)

        update_limit(live_limit_group, 0.0)
        self.play(Write(title), FadeIn(discrete_eq), run_time=0.8)
        self.play(
            FadeIn(continuum_eq), Create(velocity_box), FadeIn(missing_label),
            run_time=0.8,
        )
        self.play(Indicate(velocity_term, color=YELLOW_C), run_time=0.6)
        self.play(
            Create(ax_coarse), FadeIn(lbl_coarse), Create(coarse_line), FadeIn(coarse_dots),
            Create(ax_fine), FadeIn(lbl_fine), Create(fine_curve),
            run_time=0.8
        )
        self.add(live_limit_group)
        live_limit_group.add_updater(update_limit)
        self.wait(5.5)
        live_limit_group.remove_updater(update_limit)


