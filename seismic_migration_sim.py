"""General-audience animation: Seismic Migration with Unified Anticline Wiggle Traces.

Direct continuation of ``well_tie_source_extraction_sim.py`` (De-blurring) and
``nmo_correction_sim.py`` (NMO Correction & Stacking).

Story arc (``SeismicMigrationSim``):
1. **Why NMO & Stacking Aren't Enough (Curved Rock Lies!)**: Shows a curved
   anticline reservoir trap where echoes bounce at 90 degrees to the rock slope
   rather than straight down. Plotting those echoes vertically builds a 13-trace
   Unmigrated Anticline Wiggle Section whose flanks look too wide and too shallow.
2. **How Real 2D Waves Bounce Off the Curved Trap**: Runs a true 2D acoustic
   finite-difference wave simulation over the same curved anticline and records
   the reflected anticline wiggles at 10 surface receivers (R1-R10).
3. **How Migration Works — Swinging Echo Wiggles Back Into Place**: Uses the
   same 13 unmigrated anticline wiggle traces in plain language (no heavy math)
   to show why equal travel distance traces out a semi-circle underground, how
   neighboring semi-circles line up along the true trap, and animates the wide
   unmigrated anticline wiggles collapsing inward onto the narrow reservoir trap.
4. **The Payoff — Unmigrated Stack vs. Migrated Wiggle Section**: Contrasts the
   13-trace Unmigrated Anticline Wiggles against the 13-trace Migrated Anticline
   Wiggles side by side, testing a flank well on both to show why migration turns
   a costly shallow miss into an exact hit on the reservoir.

Render command:
    manim -pql seismic_migration_sim.py SeismicMigrationSim
"""

from manim import *
import numpy as np


# =============================================================================
# 2D ANTICLINE RAY, WAVEFRONT-ARC WIGGLE MIGRATION & FD WAVE ENGINE
# =============================================================================
class SeismicMigrationEngine:
    """
    Precomputes consistent physics across all 4 acts on an isotropic (nz x nx)
    viewport:
      1. Strictly convex anticline reservoir trap z_anticline(x) with exact
         90-degree normal-incidence ray mapping (x_bounce, z_bounce, r_unmig)
      2. Unified 13-trace vertical wiggle sections (Unmigrated Stack, Circular-Arc
         Migration intermediate states, and Migrated Section)
      3. True 2D acoustic finite-difference forward shot over the exact same
         anticline for Act 2's wavefield movie and 10 recorded receiver wiggles
    """

    def __init__(self, nx: int = 100, nz: int = 68, nt: int = 250, pad: int = 32, n_wiggles: int = 13):
        self.nx = nx
        self.nz = nz
        self.nt = nt
        self.pad = pad
        self.nx_p = nx + 2 * pad
        self.nz_p = nz + pad
        self.n_rec = 10
        self.n_wiggles = n_wiggles

        # True isotropic physical coordinates (dx == dz) matching aspect ratio W / H
        self.H = 1.0
        self.W = (nx - 1) / (nz - 1)  # ~1.4776
        self.dx = self.W / (nx - 1)

        self.x_full = (np.arange(self.nx_p) - (pad + (nx - 1) / 2.0)) * self.dx
        self.z_full = np.arange(self.nz_p) * self.dx
        self.X_f, self.Z_f = np.meshgrid(self.x_full, self.z_full)

        # Visible viewport coordinates
        self.x_vis = self.x_full[pad : pad + nx]
        self.z_vis = self.z_full[:nz]
        self.X_vis, self.Z_vis = np.meshgrid(self.x_vis, self.z_vis)

        # Strictly convex anticline reservoir trap: crest at z = 0.31, dipping flanks to ~0.85
        # Convexity guarantees single-valued 90-deg normal rays and exact semi-circle tangency!
        self.z_crest = 0.31
        self.dome_k = 0.27
        self.dome_s = 0.26
        self.z_refl_vis = self.z_anticline(self.x_vis)
        self.refl_mask = np.abs(self.Z_vis - self.z_anticline(self.X_vis)) < 0.022

        # Smooth background velocity V_0 (CFL-stable Courant number c_bg = 0.42)
        self.c_bg_val = 0.42
        self.c_bg = np.full((self.nz_p, self.nx_p), self.c_bg_val, dtype=np.float64)

        # True subsurface velocity V_true(x, z) with high-impedance anticline reservoir
        self.c_true = self.c_bg.copy()
        self.c_true[self.Z_f >= self.z_anticline(self.X_f)] = 0.56

        # Quadratic absorbing sponge living strictly inside the outer pad region
        self.damp = self._build_sponge_mask(pad=pad, max_damp=0.08)

        # Surface geometry for Act 2 center shot (10 visible surface receivers)
        self.src_x_vis = nx // 2
        self.src_z = 2
        self.rec_x_vis = np.linspace(10, nx - 11, self.n_rec, dtype=int)
        self.rec_z = 2

        # 1. Exact normal-incidence ray mapping on dense grid + 13 unified wiggle columns
        self._compute_normal_ray_and_wiggle_sections()

        # 2. 2D acoustic finite-difference forward wave simulation for Act 2
        self._run_forward_shot()

    def z_anticline(self, x_arr: np.ndarray | float) -> np.ndarray | float:
        return self.z_crest + self.dome_k * (np.sqrt(1.0 + (np.asarray(x_arr) / self.dome_s) ** 2) - 1.0)

    def dz_anticline(self, x_arr: np.ndarray | float) -> np.ndarray | float:
        xa = np.asarray(x_arr)
        return self.dome_k * (xa / (self.dome_s ** 2)) / np.sqrt(1.0 + (xa / self.dome_s) ** 2)

    @staticmethod
    def ricker_pulse(dz: np.ndarray, f_z: float = 13.5) -> np.ndarray:
        arg = (np.pi * f_z * dz) ** 2
        return (1.0 - 2.0 * arg) * np.exp(-arg)

    def _build_sponge_mask(self, pad: int, max_damp: float) -> np.ndarray:
        damp = np.ones((self.nz_p, self.nx_p), dtype=np.float64)
        for i in range(pad):
            w = ((pad - i) / pad) ** 2
            factor = 1.0 - max_damp * w
            damp[:, i] *= factor
            damp[:, self.nx_p - 1 - i] *= factor
            damp[self.nz_p - 1 - i, :] *= factor
        return damp

    @staticmethod
    def _laplacian(u: np.ndarray) -> np.ndarray:
        lap = np.zeros_like(u)
        lap[1:-1, 1:-1] = (
            u[1:-1, 2:] + u[1:-1, :-2] + u[2:, 1:-1] + u[:-2, 1:-1] - 4.0 * u[1:-1, 1:-1]
        )
        return lap

    def _compute_normal_ray_and_wiggle_sections(self):
        """Exact 90-degree normal reflection mapping and 13-trace anticline wiggle sections."""
        xb_dense = np.linspace(-1.6, 1.6, 5001)
        zb_dense = self.z_anticline(xb_dense)
        dz_dense = self.dz_anticline(xb_dense)

        # Normal-incidence ray from (x_b, z_b) hits surface z = 0 at x_s = x_b + z_b * dz/dx
        xs_from_xb = xb_dense + zb_dense * dz_dense
        r_from_xb = zb_dense * np.sqrt(1.0 + dz_dense ** 2)

        # Dense mapping across visible x_vis
        self.x_bounce = np.interp(self.x_vis, xs_from_xb, xb_dense)
        self.z_bounce = self.z_anticline(self.x_bounce)
        self.z_unmig_curve = np.interp(self.x_vis, xs_from_xb, r_from_xb)

        # Dense parametric grid for exact circular-arc migration morph (alpha in [0, 1])
        self.xs_morph_grid = np.linspace(-0.85 * self.W, 0.85 * self.W, 401)
        xb_m = np.interp(self.xs_morph_grid, xs_from_xb, xb_dense)
        zb_m = self.z_anticline(xb_m)
        r_m = np.interp(self.xs_morph_grid, xs_from_xb, r_from_xb)
        self.r_morph_grid = r_m
        self.theta_morph_grid = np.arctan2(xb_m - self.xs_morph_grid, zb_m)

        # 13 symmetric vertical wiggle-trace midpoints across [-0.43*W, +0.43*W]
        self.x_wiggles = np.linspace(-0.43 * self.W, 0.43 * self.W, self.n_wiggles)
        self.xb_wiggles = np.interp(self.x_wiggles, xs_from_xb, xb_dense)
        self.zb_wiggles = self.z_anticline(self.xb_wiggles)
        self.z_unmig_wiggles = np.interp(self.x_wiggles, xs_from_xb, r_from_xb)
        self.z_true_wiggles = self.z_anticline(self.x_wiggles)

        # Vertical depth/time sampling grid for wiggle traces
        self.nz_wig = 240
        self.z_wig_axis = np.linspace(0.04, 0.96, self.nz_wig)

        # Precompute exact Unmigrated (alpha=0) and Migrated (alpha=1) 13-trace wiggle sections
        self.wiggles_unmig = self.wiggle_section_at_alpha(0.0)
        self.wiggles_mig = self.wiggle_section_at_alpha(1.0)

    def horizon_depths_at_alpha(self, x_query: np.ndarray, alpha: float) -> np.ndarray:
        """
        Swings every surface echo along its constant-traveltime circle of radius r
        by angle alpha * theta (alpha=0 -> vertical unmigrated plot; alpha=1 -> exact
        true anticline tangent points).
        """
        ang = float(np.clip(alpha, 0.0, 1.0)) * self.theta_morph_grid
        x_rot = self.xs_morph_grid + self.r_morph_grid * np.sin(ang)
        z_rot = self.r_morph_grid * np.cos(ang)
        return np.interp(x_query, x_rot, z_rot)

    def wiggle_section_at_alpha(self, alpha: float) -> np.ndarray:
        """Synthesizes the 13 vertical anticline wiggle traces at migration progress alpha in [0, 1]."""
        z_centers = self.horizon_depths_at_alpha(self.x_wiggles, alpha)
        sec = np.zeros((self.n_wiggles, self.nz_wig), dtype=np.float64)
        for m in range(self.n_wiggles):
            # Mild geometric spreading weight so flanks stay realistic and crisp
            amp = (self.z_crest / max(float(z_centers[m]), self.z_crest)) ** 0.22
            sec[m] = amp * self.ricker_pulse(self.z_wig_axis - z_centers[m])
        return sec

    def _run_forward_shot(self):
        """Runs 2D acoustic FD forward wave propagation for Act 2."""
        src_x = self.src_x_vis + self.pad
        c2_true = self.c_true ** 2
        c2_bg = self.c_bg ** 2

        u_tot = np.zeros((self.nz_p, self.nx_p), dtype=np.float64)
        u_tot_prev = np.zeros_like(u_tot)
        u_bg = np.zeros((self.nz_p, self.nx_p), dtype=np.float64)
        u_bg_prev = np.zeros_like(u_bg)

        self.tot_hist = np.zeros((self.nt, self.nz, self.nx), dtype=np.float32)
        self.traces = np.zeros((self.n_rec, self.nt), dtype=np.float32)

        t_src, f0 = 26.0, 0.036
        for it in range(self.nt):
            arg = (np.pi * f0 * (it - t_src)) ** 2
            src_val = 2.5 * (1.0 - 2.0 * arg) * np.exp(-arg) if it < 75 else 0.0

            u_tot_next = (2.0 * u_tot - u_tot_prev + c2_true * self._laplacian(u_tot)) * self.damp
            u_bg_next = (2.0 * u_bg - u_bg_prev + c2_bg * self._laplacian(u_bg)) * self.damp
            u_tot_next[self.src_z, src_x] += src_val
            u_bg_next[self.src_z, src_x] += src_val

            u_tot_prev, u_tot = u_tot, u_tot_next
            u_bg_prev, u_bg = u_bg, u_bg_next

            u_scat = u_tot - u_bg
            self.tot_hist[it] = (0.65 * u_bg + 3.5 * u_scat)[: self.nz, self.pad : self.pad + self.nx].astype(
                np.float32
            )
            for r_idx, rx_v in enumerate(self.rec_x_vis):
                self.traces[r_idx, it] = float(u_scat[self.rec_z, rx_v + self.pad])

        self.traces /= float(np.max(np.abs(self.traces))) + 1e-8


# =============================================================================
# COLORMAP HELPER FOR ACT 2 2D WAVEFIELD RENDERING
# =============================================================================
def wavefield_to_rgb(field: np.ndarray, vmax: float, refl_mask: np.ndarray = None, scale: int = 4) -> np.ndarray:
    """Maps a 2D scalar wavefield to an upsampled (H, W, 3) uint8 RGB array (Blue-Dark-Red)."""
    norm = np.clip(field / (vmax + 1e-8), -1.0, 1.0)
    pos = np.clip(norm, 0.0, 1.0)
    neg = np.clip(-norm, 0.0, 1.0)

    r = 14.0 + 236.0 * pos
    g = 20.0 + 70.0 * pos + 145.0 * neg
    b = 32.0 + 220.0 * neg

    if refl_mask is not None:
        r = np.where(refl_mask, np.clip(r + 42.0, 0, 255), r)
        g = np.where(refl_mask, np.clip(g + 44.0, 0, 255), g)
        b = np.where(refl_mask, np.clip(b + 20.0, 0, 255), b)

    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)


# =============================================================================
# MAIN MANIM PRESENTATION SCENE
# =============================================================================
class SeismicMigrationSim(Scene):
    """Plain-language animation of why migration is needed and how anticline wiggles migrate."""

    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.engine = SeismicMigrationEngine(nx=100, nz=68, nt=250, pad=32, n_wiggles=13)

        self.act_1_why_nmo_stack_needs_migration()
        self._clear_stage()

        self.act_2_forward_2d_wave_simulation()
        self._clear_stage()

        self.act_3_reverse_time_migration()
        self._clear_stage()

        self.act_4_unmigrated_vs_migrated_payoff()

    # -------------------------------------------------------------------------
    # Shared visual & wiggle-section helpers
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

    def _phys_to_screen(self, x_p: float, z_p: float, center: np.ndarray, pw: float, ph: float) -> np.ndarray:
        """Maps physical viewport coordinates (x_p in [-W/2, W/2], z_p in [0, H]) to screen coords."""
        u = (x_p + 0.5 * self.engine.W) / self.engine.W
        v = z_p / self.engine.H
        sx = center[0] - 0.5 * pw + u * pw
        sy = center[1] + 0.5 * ph - v * ph
        return np.array([sx, sy, 0.0])

    def _curve_on_panel(
        self,
        x_arr: np.ndarray,
        z_arr: np.ndarray,
        center: np.ndarray,
        pw: float,
        ph: float,
        color,
        stroke_width: float = 2.8,
        stroke_opacity: float = 1.0,
    ) -> VMobject:
        pts = [self._phys_to_screen(float(xp), float(zp), center, pw, ph) for xp, zp in zip(x_arr, z_arr)]
        return VMobject(stroke_color=color, stroke_width=stroke_width, stroke_opacity=stroke_opacity).set_points_as_corners(
            pts
        )

    def _dome_fill_polygon(self, center: np.ndarray, pw: float, ph: float, fill_opacity: float = 0.95) -> Polygon:
        pts = [
            self._phys_to_screen(float(xp), float(zp), center, pw, ph)
            for xp, zp in zip(self.engine.x_vis, self.engine.z_refl_vis)
        ]
        pts.append(self._phys_to_screen(float(self.engine.x_vis[-1]), self.engine.H, center, pw, ph))
        pts.append(self._phys_to_screen(float(self.engine.x_vis[0]), self.engine.H, center, pw, ph))
        return Polygon(*pts, fill_color="#1F5E5B", fill_opacity=fill_opacity, stroke_width=0.0)

    def _wiggle_trace_points_on_panel(
        self,
        trace_idx: int,
        trace_vals: np.ndarray,
        center: np.ndarray,
        pw: float,
        ph: float,
        amp_scale: float = 0.72,
    ) -> np.ndarray:
        """Screen-space polyline points for one vertical wiggle trace on an isotropic panel."""
        x_p = float(self.engine.x_wiggles[trace_idx])
        dx_p = float(self.engine.x_wiggles[1] - self.engine.x_wiggles[0])
        dx_screen = (dx_p / self.engine.W) * pw
        max_half_w = dx_screen * amp_scale

        sx_base = self._phys_to_screen(x_p, 0.0, center, pw, ph)[0]
        top_sy = center[1] + 0.5 * ph
        ys = top_sy - (self.engine.z_wig_axis / self.engine.H) * ph
        xs = sx_base + np.clip(trace_vals, -1.15, 1.15) * max_half_w
        return np.column_stack([xs, ys, np.zeros_like(xs)])

    def _build_wiggle_section_on_panel(
        self,
        section_data: np.ndarray,
        center: np.ndarray,
        pw: float,
        ph: float,
        color,
        stroke_width: float = 2.2,
        amp_scale: float = 0.72,
    ) -> tuple[VGroup, VGroup]:
        """Builds the 13 vertical baselines and 13 anticline wiggle curves on a panel."""
        baselines = VGroup()
        wiggles = VGroup()
        z_lo = float(self.engine.z_wig_axis[0])
        z_hi = float(self.engine.z_wig_axis[-1])

        for m in range(self.engine.n_wiggles):
            xp = float(self.engine.x_wiggles[m])
            p_top = self._phys_to_screen(xp, z_lo, center, pw, ph)
            p_bot = self._phys_to_screen(xp, z_hi, center, pw, ph)
            baselines.add(Line(p_top, p_bot, stroke_color=GREY_D, stroke_width=0.9, stroke_opacity=0.48))

            pts = self._wiggle_trace_points_on_panel(m, section_data[m], center, pw, ph, amp_scale=amp_scale)
            wiggles.add(VMobject(stroke_color=color, stroke_width=stroke_width).set_points_as_corners(pts))

        return baselines, wiggles

    def _clipped_semicircle_on_panel(
        self,
        xs_center: float,
        radius_p: float,
        center: np.ndarray,
        pw: float,
        ph: float,
        color,
        stroke_width: float = 2.0,
        stroke_opacity: float = 0.75,
        theta_min: float = -0.5 * np.pi,
        theta_max: float = 0.5 * np.pi,
    ) -> VMobject:
        """Constant-traveltime circular arc centered at (xs_center, 0), clipped inside the panel."""
        thetas = np.linspace(theta_min, theta_max, 180)
        xp = xs_center + radius_p * np.sin(thetas)
        zp = radius_p * np.cos(thetas)
        mask = (
            (xp >= -0.492 * self.engine.W)
            & (xp <= 0.492 * self.engine.W)
            & (zp >= 0.015)
            & (zp <= 0.985 * self.engine.H)
        )
        xp_c, zp_c = xp[mask], zp[mask]
        arc = VMobject(stroke_color=color, stroke_width=stroke_width, stroke_opacity=stroke_opacity)
        if len(xp_c) >= 2:
            pts = [self._phys_to_screen(float(x_i), float(z_i), center, pw, ph) for x_i, z_i in zip(xp_c, zp_c)]
            arc.set_points_as_corners(pts)
        return arc

    # -------------------------------------------------------------------------
    # ACT 1: Why NMO & Stacking Aren't Enough (Building the Anticline Wiggles!)
    # -------------------------------------------------------------------------
    def act_1_why_nmo_stack_needs_migration(self):
        title = self._fit_text(
            "1. Why NMO & Stacking Aren't Enough: Curved Rock Lies!", 27, BLUE_B
        ).to_edge(UP, buff=0.20)
        subtitle = self._fit_text(
            "NMO + Stack plots every echo straight down — on a curved trap, angled bounces build a distorted wiggle section!",
            16, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.09)

        # Isotropic panel dimensions matching engine aspect ratio W / H = 1.4776
        pw, ph = 5.32, 3.60
        py = -0.50
        left_c = np.array([-3.42, py, 0.0])
        right_c = np.array([3.42, py, 0.0])

        # Left Panel: True Curved Anticline Trap (2-layer filled subsurface block)
        left_bg = Rectangle(
            width=pw, height=ph, fill_color="#1b2b44", fill_opacity=0.95,
            stroke_color=TEAL_B, stroke_width=1.8,
        ).move_to(left_c)
        dome_fill = self._dome_fill_polygon(left_c, pw, ph, fill_opacity=0.95)
        true_curve_left = self._curve_on_panel(
            self.engine.x_vis, self.engine.z_refl_vis, left_c, pw, ph, TEAL_A, stroke_width=3.2
        )
        left_border = Rectangle(width=pw, height=ph, fill_opacity=0.0, stroke_color=GREY_B, stroke_width=1.6).move_to(
            left_c
        )

        left_hdr = self._fit_text("TRUE UNDERGROUND (Curved Anticline Trap)", 15, TEAL_A, max_width=5.3).move_to(
            [left_c[0], py + ph / 2 + 0.62, 0]
        )
        left_sub = self._fit_text("Echoes bounce at 90 deg to the slope — NOT straight down!", 13, GREY_B, max_width=5.3).move_to(
            [left_c[0], py + ph / 2 + 0.34, 0]
        )
        trap_lbl = self._fit_text("Anticline Reservoir", 14, WHITE).move_to(
            self._phys_to_screen(0.0, 0.72, left_c, pw, ph)
        )

        # Right Panel: Unmigrated Stacked Wiggle Section (what NMO + Stack actually builds!)
        right_bg = Rectangle(
            width=pw, height=ph, fill_color="#0e1420", fill_opacity=0.95,
            stroke_color=ORANGE, stroke_width=1.8,
        ).move_to(right_c)
        right_hdr = self._fit_text("UNMIGRATED STACK (What NMO + Stack Builds)", 15, ORANGE, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.62, 0]
        )
        right_sub = self._fit_text("Plots each echo wiggle straight down beneath its sensor", 13, GREY_B, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.34, 0]
        )

        # Build the exact 13 Unmigrated Anticline Wiggle Traces on the Right Panel (revealed as sensor walks!)
        unmig_baselines, unmig_wiggles = self._build_wiggle_section_on_panel(
            self.engine.wiggles_unmig, right_c, pw, ph, color=ORANGE, stroke_width=2.2, amp_scale=0.72
        )
        for wig in unmig_wiggles:
            wig.set_stroke(opacity=0.0)

        # Walking zero-offset sensor + True 90-deg Normal Ray + Assumed Vertical Ray
        x_start = float(self.engine.x_wiggles[0])
        x_end = float(self.engine.x_wiggles[-1])

        sensor_dot_l = Dot(radius=0.082, color=YELLOW_C)
        sensor_dot_r = Dot(radius=0.082, color=YELLOW_C)
        bounce_dot = Dot(radius=0.072, color=TEAL_A)
        assumed_dot_l = Dot(radius=0.062, color=ORANGE)
        assumed_dot_r = Dot(radius=0.072, color=ORANGE)

        true_ray = Line(ORIGIN, DOWN, color=TEAL_A, stroke_width=2.8)
        assumed_ray_l = DashedLine(ORIGIN, DOWN, color=ORANGE, stroke_width=2.2, dash_length=0.07)
        assumed_ray_r = DashedLine(ORIGIN, DOWN, color=ORANGE, stroke_width=2.0, dash_length=0.07)
        unmig_peak_guide = VMobject(stroke_color=ORANGE, stroke_width=1.6, stroke_opacity=0.55)

        xs_tracker = ValueTracker(x_start)
        driver = VectorizedPoint()
        self.add(driver)

        def update_walk(_mob):
            xs = float(np.clip(xs_tracker.get_value(), x_start, x_end))
            xb = float(np.interp(xs, self.engine.x_vis, self.engine.x_bounce))
            zb = float(self.engine.z_anticline(xb))
            za = float(np.interp(xs, self.engine.x_vis, self.engine.z_unmig_curve))

            p_surf_l = self._phys_to_screen(xs, 0.0, left_c, pw, ph)
            p_bnc_l = self._phys_to_screen(xb, zb, left_c, pw, ph)
            p_ass_l = self._phys_to_screen(xs, za, left_c, pw, ph)

            p_surf_r = self._phys_to_screen(xs, 0.0, right_c, pw, ph)
            p_ass_r = self._phys_to_screen(xs, za, right_c, pw, ph)

            sensor_dot_l.move_to(p_surf_l)
            bounce_dot.move_to(p_bnc_l)
            assumed_dot_l.move_to(p_ass_l)
            true_ray.put_start_and_end_on(p_surf_l, p_bnc_l)
            assumed_ray_l.put_start_and_end_on(p_surf_l, p_ass_l)

            sensor_dot_r.move_to(p_surf_r)
            assumed_dot_r.move_to(p_ass_r)
            assumed_ray_r.put_start_and_end_on(p_surf_r, p_ass_r)

            # Reveal each vertical anticline wiggle trace as the sensor sweeps past its column
            step_dx = float(self.engine.x_wiggles[1] - self.engine.x_wiggles[0])
            for m, xw in enumerate(self.engine.x_wiggles):
                op = float(np.clip((xs - float(xw) + 0.35 * step_dx) / (0.45 * step_dx), 0.0, 1.0))
                unmig_wiggles[m].set_stroke(opacity=op)

            mask_g = (self.engine.x_vis >= x_start - 1e-4) & (self.engine.x_vis <= xs + 1e-4)
            xv_sub = self.engine.x_vis[mask_g]
            zv_sub = self.engine.z_unmig_curve[mask_g]
            if len(xv_sub) >= 2:
                pts_r = [self._phys_to_screen(float(xk), float(zk), right_c, pw, ph) for xk, zk in zip(xv_sub, zv_sub)]
                unmig_peak_guide.set_points_as_corners(pts_r)
            else:
                unmig_peak_guide.set_points_as_corners([p_ass_r, p_ass_r + RIGHT * 0.01])

        update_walk(driver)

        ray_legend = VGroup(
            self._fit_text("Solid Teal = True 90 deg Bounce", 13, TEAL_A),
            self._fit_text("  |  ", 13, GREY_B),
            self._fit_text("Dashed Orange = Plotted Straight Down", 13, ORANGE),
        ).arrange(RIGHT, buff=0.06).move_to([left_c[0], py - ph / 2 - 0.26, 0])

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(left_bg), FadeIn(dome_fill), Create(true_curve_left), FadeIn(left_border),
            FadeIn(left_hdr), FadeIn(left_sub), FadeIn(trap_lbl), FadeIn(ray_legend),
            FadeIn(right_bg), Create(unmig_baselines), FadeIn(right_hdr), FadeIn(right_sub),
            run_time=1.1,
        )
        self.add(
            assumed_ray_l, true_ray, sensor_dot_l, bounce_dot, assumed_dot_l,
            unmig_peak_guide, unmig_wiggles, assumed_ray_r, sensor_dot_r, assumed_dot_r,
        )

        # Walk midpoint across all 13 columns to build the Unmigrated Anticline Wiggle Section
        driver.add_updater(update_walk)
        self.play(xs_tracker.animate.set_value(x_end), run_time=5.2, rate_func=linear)
        driver.remove_updater(update_walk)
        for wig in unmig_wiggles:
            wig.set_stroke(opacity=1.0)

        # Overlay True Anticline (dashed Teal) on the Right Panel to reveal how smeared the wiggles are!
        true_ghost_right = DashedVMobject(
            self._curve_on_panel(
                self.engine.x_vis,
                self.engine.z_refl_vis,
                right_c, pw, ph, TEAL_A, stroke_width=2.8,
            ),
            num_dashes=30,
        )

        # Two migration arrows pointing from misplaced outer flank wiggle peaks back to true bounce points
        mig_arrows = VGroup()
        for m_idx in [1, 11]:
            p_from = self._phys_to_screen(
                float(self.engine.x_wiggles[m_idx]), float(self.engine.z_unmig_wiggles[m_idx]), right_c, pw, ph
            )
            p_to = self._phys_to_screen(
                float(self.engine.xb_wiggles[m_idx]), float(self.engine.zb_wiggles[m_idx]), right_c, pw, ph
            )
            mig_arrows.add(
                Arrow(p_from, p_to, buff=0.06, color=YELLOW_C, stroke_width=2.8, max_tip_length_to_length_ratio=0.22)
            )

        err_lbl = self._fit_text(
            "Anticline wiggles look too WIDE & too SHALLOW on the flanks!", 13, ORANGE, max_width=5.3
        ).move_to([right_c[0], py - ph / 2 - 0.26, 0])

        takeaway = self._fit_text(
            "What Is Migration? Moving misplaced echo wiggles sideways & deeper back to their true bounce points!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.32, 0])

        self.play(
            FadeOut(true_ray), FadeOut(assumed_ray_l), FadeOut(sensor_dot_l), FadeOut(bounce_dot), FadeOut(assumed_dot_l),
            FadeOut(assumed_ray_r), FadeOut(sensor_dot_r), FadeOut(assumed_dot_r),
            Create(true_ghost_right),
            LaggedStart(*(GrowArrow(a) for a in mig_arrows), lag_ratio=0.2),
            FadeIn(err_lbl),
            FadeIn(takeaway),
            run_time=1.4,
        )
        self.wait(2.8)

    # -------------------------------------------------------------------------
    # ACT 2: 2D Forward Wave Simulation & Recording Surface Anticline Wiggles
    # -------------------------------------------------------------------------
    def act_2_forward_2d_wave_simulation(self):
        title = self._fit_text(
            "2. How Real 2D Sound Waves Bounce Off the Anticline", 28, BLUE_B
        ).to_edge(UP, buff=0.20)
        subtitle = self._fit_text(
            "A single surface shot spreads in 2D, bounces off the curved trap at an angle, and records curved echo wiggles!",
            16, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.09)

        pw, ph = 5.32, 3.60
        py = -0.50
        wf_center = np.array([-3.42, py, 0.0])
        tr_center = np.array([3.42, py, 0.0])

        # Left Panel: 2D Subsurface Wavefield
        wf_frame = Rectangle(width=pw, height=ph, stroke_color=BLUE_C, stroke_width=2.0).move_to(wf_center)
        wf_hdr = self._fit_text("2D Sound Wave Bouncing Underground", 16, BLUE_B, max_width=5.3).move_to(
            [wf_center[0], py + ph / 2 + 0.62, 0]
        )
        wf_sub = self._fit_text("Red/Blue = Sound wave spreading & echoing off the dome", 13, GREY_B, max_width=5.3).move_to(
            [wf_center[0], py + ph / 2 + 0.34, 0]
        )
        true_arch_overlay = self._curve_on_panel(
            self.engine.x_vis, self.engine.z_refl_vis, wf_center, pw, ph, TEAL_A, stroke_width=2.0, stroke_opacity=0.65
        )

        # 10 Receiver triangles + Center Source dot along top of 2D panel
        geophones = VGroup()
        for rx_v in self.engine.rec_x_vis:
            gx = wf_center[0] - pw / 2 + (rx_v / (self.engine.nx - 1)) * pw
            gy = wf_center[1] + ph / 2 + 0.07
            tri = RegularPolygon(n=3, fill_color=YELLOW_C, fill_opacity=1.0, stroke_color=WHITE, stroke_width=1.0)
            tri.scale(0.082).rotate(PI).move_to([gx, gy, 0])
            geophones.add(tri)

        src_star = Dot([wf_center[0], wf_center[1] + ph / 2 - 0.09, 0], radius=0.085, color=RED_B)
        refl_tag = self._fit_text("Curved Anticline Trap", 14, YELLOW_B).move_to(
            self._phys_to_screen(0.0, 0.72, wf_center, pw, ph)
        )

        wf_img_container = Group()
        vmax_tot = float(np.percentile(np.abs(self.engine.tot_hist), 99.2))

        def set_wf_frame(idx: int):
            rgb = wavefield_to_rgb(self.engine.tot_hist[idx], vmax_tot, self.engine.refl_mask, scale=4)
            img = ImageMobject(rgb)
            img.width = pw
            img.height = ph
            img.move_to(wf_center)
            wf_img_container.submobjects = [img]

        set_wf_frame(0)

        # Right Panel: 10 Recorded Surface Wiggle Traces (R1 - R10)
        tr_frame = Rectangle(
            width=pw, height=ph, fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=GREY_B, stroke_width=1.8,
        ).move_to(tr_center)
        tr_hdr = self._fit_text("Recorded Echo Wiggles (Receivers R1 - R10)", 16, YELLOW_C, max_width=5.3).move_to(
            [tr_center[0], py + ph / 2 + 0.62, 0]
        )
        tr_sub = self._fit_text("Listening time goes down — crest echo arrives earliest!", 13, GREY_B, max_width=5.3).move_to(
            [tr_center[0], py + ph / 2 + 0.34, 0]
        )

        trace_baselines = VGroup()
        trace_headers = VGroup()
        trace_curves = VGroup()
        col_spacing = pw / (self.engine.n_rec + 1)

        for r in range(self.engine.n_rec):
            tx = tr_center[0] - pw / 2 + (r + 1) * col_spacing
            top_y = tr_center[1] + ph / 2
            bot_y = tr_center[1] - ph / 2
            trace_baselines.add(Line([tx, top_y - 0.30, 0], [tx, bot_y + 0.06, 0], color=GREY_D, stroke_width=1.0))
            trace_headers.add(self._fit_text(f"R{r + 1}", 12, YELLOW_C).move_to([tx, top_y - 0.16, 0]))
            trace_curves.add(VMobject(color=YELLOW_C, stroke_width=2.1))

        step_tracker = ValueTracker(1.0)
        driver = VectorizedPoint()
        self.add(driver)

        def update_act2(_mob):
            curr_it = int(np.clip(step_tracker.get_value(), 1, self.engine.nt - 1))
            set_wf_frame(curr_it)

            top_y = tr_center[1] + ph / 2 - 0.32
            usable_h = ph - 0.40
            for r in range(self.engine.n_rec):
                tx = tr_center[0] - pw / 2 + (r + 1) * col_spacing
                its = np.arange(0, curr_it, 2)
                if len(its) > 1:
                    ys = top_y - (its / (self.engine.nt - 1)) * usable_h
                    xs = tx + np.clip(self.engine.traces[r, its] * 0.36, -col_spacing * 0.82, col_spacing * 0.82)
                    trace_curves[r].set_points_as_corners(np.column_stack([xs, ys, np.zeros_like(xs)]))

        update_act2(driver)

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.add(wf_img_container)
        self.play(
            Create(true_arch_overlay), Create(wf_frame), FadeIn(wf_hdr), FadeIn(wf_sub),
            FadeIn(geophones), FadeIn(src_star), FadeIn(refl_tag),
            Create(tr_frame), FadeIn(tr_hdr), FadeIn(tr_sub), Create(trace_baselines), FadeIn(trace_headers),
            run_time=1.0,
        )
        self.add(trace_curves)

        driver.add_updater(update_act2)
        self.play(step_tracker.animate.set_value(self.engine.nt - 1), run_time=5.0, rate_func=linear)
        driver.remove_updater(update_act2)
        update_act2(driver)

        note = self._fit_text(
            "Puzzle: Each trace records WHEN an echo arrived, not WHICH ANGLE it came from — how do we move wiggles back?",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.32, 0])
        self.play(FadeIn(note), run_time=0.8)
        self.wait(2.2)

    # -------------------------------------------------------------------------
    # ACT 3: How Migration Works — Swinging Anticline Wiggles Back Into Place
    # -------------------------------------------------------------------------
    def act_3_reverse_time_migration(self):
        title = self._fit_text(
            "3. How Migration Works: Swinging Echo Wiggles Back Into Place", 27, BLUE_B
        ).to_edge(UP, buff=0.20)
        subtitle = self._fit_text(
            "A trace only knows HOW FAR an echo traveled — so its true bounce point lies somewhere on a semi-circle!",
            16, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.09)

        pw, ph = 5.32, 3.60
        py = -0.50
        left_c = np.array([-3.42, py, 0.0])
        right_c = np.array([3.42, py, 0.0])

        # =====================================================================
        # LEFT PANEL: Equal Travel Time = Semi-Circles Tangent to the True Trap
        # =====================================================================
        left_bg = Rectangle(
            width=pw, height=ph, fill_color="#0e1420", fill_opacity=0.95,
            stroke_color=YELLOW_C, stroke_width=1.8,
        ).move_to(left_c)
        left_hdr = self._fit_text("1. WHERE COULD EACH ECHO COME FROM?", 15, YELLOW_C, max_width=5.3).move_to(
            [left_c[0], py + ph / 2 + 0.62, 0]
        )
        left_sub_1 = self._fit_text("Pick 1 flank trace: same travel time = a semi-circle!", 13, GREY_B, max_width=5.3).move_to(
            [left_c[0], py + ph / 2 + 0.34, 0]
        )
        left_sub_2 = self._fit_text("Combine all traces: semi-circles line up on the true trap!", 13, TEAL_A, max_width=5.3).move_to(
            [left_c[0], py + ph / 2 + 0.34, 0]
        )

        # Same 13 Unmigrated Anticline Wiggle Traces on the Left Panel
        l_baselines, l_unmig_wiggles = self._build_wiggle_section_on_panel(
            self.engine.wiggles_unmig, left_c, pw, ph, color=ORANGE, stroke_width=2.0, amp_scale=0.68
        )

        # Focus Flank Trace (Trace 10 on the right flank: x = +0.424)
        demo_m = 10
        x_demo = float(self.engine.x_wiggles[demo_m])
        r_demo = float(self.engine.z_unmig_wiggles[demo_m])
        xb_demo = float(self.engine.xb_wiggles[demo_m])
        zb_demo = float(self.engine.zb_wiggles[demo_m])

        p_demo_surf = self._phys_to_screen(x_demo, 0.0, left_c, pw, ph)
        p_demo_vert = self._phys_to_screen(x_demo, r_demo, left_c, pw, ph)
        p_demo_true = self._phys_to_screen(xb_demo, zb_demo, left_c, pw, ph)

        demo_sensor = Dot(p_demo_surf, radius=0.082, color=YELLOW_C)
        demo_vert_dot = Dot(p_demo_vert, radius=0.072, color=ORANGE)
        demo_vert_line = DashedLine(p_demo_surf, p_demo_vert, color=ORANGE, stroke_width=2.2, dash_length=0.07)
        dist_tag = self._fit_text("Distance d", 12, ORANGE).next_to(demo_vert_line, RIGHT, buff=0.06)

        # Swinging compass radius arm tracing the constant-distance semi-circle directly from its tip!
        theta_min_demo = -0.44 * np.pi
        theta_max_demo = float(np.arcsin(np.clip((0.485 * self.engine.W - x_demo) / r_demo, -0.95, 0.95)))
        compass_angle = ValueTracker(theta_max_demo)
        compass_arm = Line(p_demo_surf, p_demo_vert, color=YELLOW_C, stroke_width=2.5)
        compass_tip = Dot(p_demo_vert, radius=0.068, color=YELLOW_C)
        demo_semicircle = VMobject(stroke_color=YELLOW_C, stroke_width=2.6, stroke_opacity=0.95)
        demo_bounce_dot = Dot(p_demo_true, radius=0.078, color=TEAL_A)

        # Fan of constant-traveltime semi-circles across 7 traces showing constructive tangency!
        fan_indices = [1, 3, 5, 6, 7, 9, 11]
        fan_arcs = VGroup()
        fan_sensors = VGroup()
        fan_tangent_dots = VGroup()
        for m_f in fan_indices:
            xf = float(self.engine.x_wiggles[m_f])
            rf = float(self.engine.z_unmig_wiggles[m_f])
            xbf = float(self.engine.xb_wiggles[m_f])
            zbf = float(self.engine.zb_wiggles[m_f])
            fan_arcs.add(
                self._clipped_semicircle_on_panel(
                    xf, rf, left_c, pw, ph, color=YELLOW_B, stroke_width=1.8, stroke_opacity=0.58
                )
            )
            fan_sensors.add(Dot(self._phys_to_screen(xf, 0.0, left_c, pw, ph), radius=0.055, color=YELLOW_C))
            fan_tangent_dots.add(Dot(self._phys_to_screen(xbf, zbf, left_c, pw, ph), radius=0.062, color=TEAL_A))

        envelope_curve_left = self._curve_on_panel(
            self.engine.x_vis, self.engine.z_refl_vis, left_c, pw, ph, TEAL_A, stroke_width=3.2
        )
        left_note_1 = self._fit_text(
            "Every point on this semi-circle has the exact same echo arrival time!", 13, YELLOW_C, max_width=5.3
        ).move_to([left_c[0], py - ph / 2 - 0.26, 0])
        left_note_2 = self._fit_text(
            "All semi-circles touch along the true rock arch — crossing tails cancel!", 13, TEAL_A, max_width=5.3
        ).move_to([left_c[0], py - ph / 2 - 0.26, 0])

        # =====================================================================
        # RIGHT PANEL: Collapsing the Wide Anticline Wiggles onto the True Trap
        # =====================================================================
        right_bg = Rectangle(
            width=pw, height=ph, fill_color="#0e1420", fill_opacity=0.95,
            stroke_color=ORANGE, stroke_width=1.8,
        ).move_to(right_c)
        right_dome_fill = self._dome_fill_polygon(right_c, pw, ph, fill_opacity=0.38)
        right_dome_fill.set_opacity(0.0)
        right_border = Rectangle(
            width=pw, height=ph, fill_opacity=0.0, stroke_color=ORANGE, stroke_width=1.8
        ).move_to(right_c)

        right_hdr = self._fit_text("2. MIGRATING THE ANTICLINE WIGGLES", 15, ORANGE, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.62, 0]
        )
        right_sub_before = self._fit_text("Before: Wide, shallow unmigrated anticline wiggles", 13, ORANGE, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.34, 0]
        )
        right_sub_after = self._fit_text("After: Migrated wiggles focus onto the true trap!", 13, GREEN_B, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.34, 0]
        )

        r_baselines, r_morph_wiggles = self._build_wiggle_section_on_panel(
            self.engine.wiggles_unmig, right_c, pw, ph, color=ORANGE, stroke_width=2.3, amp_scale=0.72
        )
        unmig_ghost_right = DashedVMobject(
            self._curve_on_panel(
                self.engine.x_vis, self.engine.z_unmig_curve, right_c, pw, ph, ORANGE, stroke_width=1.7, stroke_opacity=0.50
            ),
            num_dashes=28,
        )
        true_target_right = DashedVMobject(
            self._curve_on_panel(
                self.engine.x_vis, self.engine.z_refl_vis, right_c, pw, ph, TEAL_A, stroke_width=2.6
            ),
            num_dashes=30,
        )

        # Curved migration trajectory arrows along the exact circular swing paths on both flanks
        swing_arrows = VGroup()
        for m_sw in [1, 3, 9, 11]:
            p_start = self._phys_to_screen(
                float(self.engine.x_wiggles[m_sw]), float(self.engine.z_unmig_wiggles[m_sw]), right_c, pw, ph
            )
            p_end = self._phys_to_screen(
                float(self.engine.xb_wiggles[m_sw]), float(self.engine.zb_wiggles[m_sw]), right_c, pw, ph
            )
            swing_arrows.add(
                Arrow(p_start, p_end, buff=0.05, color=YELLOW_C, stroke_width=2.3, max_tip_length_to_length_ratio=0.24)
            )

        center_arrow = Arrow([-0.64, py, 0], [0.64, py, 0], buff=0.05, color=TEAL_A, stroke_width=3.4)
        center_lbl = self._fit_text("Migrate", 14, TEAL_A).next_to(center_arrow, UP, buff=0.08)

        right_note = self._fit_text(
            "Flank wiggles swing inward & deeper — crest wiggle stays put!", 13, GREEN_B, max_width=5.3
        ).move_to([right_c[0], py - ph / 2 - 0.26, 0])

        # --- Animate Act 3 Step-by-Step ---
        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(left_bg), Create(l_baselines), FadeIn(l_unmig_wiggles), FadeIn(left_hdr), FadeIn(left_sub_1),
            GrowArrow(center_arrow), FadeIn(center_lbl),
            FadeIn(right_bg), FadeIn(right_dome_fill), Create(r_baselines), FadeIn(r_morph_wiggles),
            Create(unmig_ghost_right), FadeIn(right_border), FadeIn(right_hdr), FadeIn(right_sub_before),
            run_time=1.2,
        )

        # Step 1: Isolate Flank Trace 10 on the Left Panel & swing its equal-distance semi-circle
        self.play(
            *[
                l_unmig_wiggles[m].animate.set_stroke(
                    opacity=1.0 if m == demo_m else 0.25,
                    width=2.8 if m == demo_m else 1.7,
                )
                for m in range(self.engine.n_wiggles)
            ],
            FadeIn(demo_sensor, scale=1.3),
            Create(demo_vert_line),
            FadeIn(demo_vert_dot),
            FadeIn(dist_tag),
            run_time=0.9,
        )

        compass_driver = VectorizedPoint()
        self.add(compass_driver, demo_semicircle, compass_arm, compass_tip)

        def update_compass(_mob):
            th = float(compass_angle.get_value())
            xp = x_demo + r_demo * np.sin(th)
            zp = r_demo * np.cos(th)
            p_tip = self._phys_to_screen(xp, zp, left_c, pw, ph)
            compass_arm.put_start_and_end_on(p_demo_surf, p_tip)
            compass_tip.move_to(p_tip)

            # Trail the yellow semi-circle directly from theta_max_demo to current compass tip!
            th_arr = np.linspace(theta_max_demo, th, 100)
            x_tr = x_demo + r_demo * np.sin(th_arr)
            z_tr = r_demo * np.cos(th_arr)
            valid = (
                (x_tr >= -0.492 * self.engine.W)
                & (x_tr <= 0.492 * self.engine.W)
                & (z_tr >= 0.015)
                & (z_tr <= 0.985 * self.engine.H)
            )
            xv_c, zv_c = x_tr[valid], z_tr[valid]
            if len(xv_c) >= 2:
                arc_pts = [self._phys_to_screen(float(xi), float(zi), left_c, pw, ph) for xi, zi in zip(xv_c, zv_c)]
                demo_semicircle.set_points_as_corners(arc_pts)
            else:
                demo_semicircle.set_points_as_corners([p_tip, p_tip + LEFT * 0.005])

        update_compass(compass_driver)
        compass_driver.add_updater(update_compass)
        self.play(
            compass_angle.animate.set_value(theta_min_demo),
            FadeIn(left_note_1),
            run_time=1.8,
            rate_func=smooth,
        )
        compass_driver.remove_updater(update_compass)
        update_compass(compass_driver)

        self.play(
            compass_arm.animate.put_start_and_end_on(p_demo_surf, p_demo_true),
            compass_tip.animate.move_to(p_demo_true),
            FadeIn(demo_bounce_dot, scale=1.5),
            run_time=0.7,
        )
        self.wait(0.6)

        # Step 2: Add neighboring semi-circles -> their tangent envelope reveals the True Anticline!
        self.play(
            FadeOut(compass_arm), FadeOut(compass_tip), FadeOut(dist_tag), FadeOut(demo_vert_line), FadeOut(demo_vert_dot),
            demo_semicircle.animate.set_stroke(opacity=0.45, width=1.8),
            LaggedStart(*(Create(arc) for arc in fan_arcs), lag_ratio=0.08),
            FadeIn(fan_sensors),
            ReplacementTransform(left_sub_1, left_sub_2),
            run_time=1.5,
        )
        self.play(
            FadeIn(fan_tangent_dots, scale=1.3),
            Create(envelope_curve_left),
            ReplacementTransform(left_note_1, left_note_2),
            Create(true_target_right),
            LaggedStart(*(GrowArrow(a) for a in swing_arrows), lag_ratio=0.12),
            run_time=1.3,
        )
        self.wait(0.6)

        # Step 3: Animate the 13 Unmigrated Anticline Wiggles collapsing inward onto the True Trap!
        mig_alpha = ValueTracker(0.0)
        morph_driver = VectorizedPoint()
        self.add(morph_driver)

        def update_wiggle_migration(_mob):
            a = float(mig_alpha.get_value())
            sec_curr = self.engine.wiggle_section_at_alpha(a)
            col = interpolate_color(ORANGE, TEAL_A, a)
            b_col = interpolate_color(ORANGE, GREEN_B, a)
            right_border.set_stroke(color=b_col)
            right_dome_fill.set_fill(opacity=0.38 * a)
            for m in range(self.engine.n_wiggles):
                pts = self._wiggle_trace_points_on_panel(m, sec_curr[m], right_c, pw, ph, amp_scale=0.72)
                r_morph_wiggles[m].set_points_as_corners(pts)
                r_morph_wiggles[m].set_stroke(color=col)

        morph_driver.add_updater(update_wiggle_migration)
        self.play(
            mig_alpha.animate.set_value(1.0),
            right_hdr.animate.set_color(GREEN_B),
            ReplacementTransform(right_sub_before, right_sub_after),
            swing_arrows.animate.set_opacity(0.32),
            FadeIn(right_note),
            run_time=3.4,
            rate_func=smooth,
        )
        morph_driver.remove_updater(update_wiggle_migration)
        update_wiggle_migration(morph_driver)

        takeaway = self._fit_text(
            "Migration swings wide flank wiggles inward & steeper along their travel-time arcs onto the true trap!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.32, 0])
        self.play(FadeIn(takeaway), run_time=0.9)
        self.wait(2.6)

    # -------------------------------------------------------------------------
    # ACT 4: The Payoff — Unmigrated Wiggles vs. Migrated Wiggles (Drilling!)
    # -------------------------------------------------------------------------
    def act_4_unmigrated_vs_migrated_payoff(self):
        title = self._fit_text(
            "4. The Payoff: Unmigrated Stack vs. Migrated Wiggle Section", 27, BLUE_B
        ).to_edge(UP, buff=0.20)
        subtitle = self._fit_text(
            "Same 13 anticline wiggle traces before & after migration — focusing the flanks so we drill in the right spot!",
            16, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.09)

        pw, ph = 5.32, 3.60
        py = -0.50
        left_c = np.array([-3.42, py, 0.0])
        right_c = np.array([3.42, py, 0.0])

        # Left Panel: BEFORE MIGRATION (13 Unmigrated Anticline Wiggle Traces)
        left_bg = Rectangle(
            width=pw, height=ph, fill_color="#0e1420", fill_opacity=0.95,
            stroke_color=ORANGE, stroke_width=2.0,
        ).move_to(left_c)
        left_dome_hint = self._dome_fill_polygon(left_c, pw, ph, fill_opacity=0.20)
        left_dome_hint.set_opacity(0.0)
        l_baselines, l_wiggles = self._build_wiggle_section_on_panel(
            self.engine.wiggles_unmig, left_c, pw, ph, color=ORANGE, stroke_width=2.3, amp_scale=0.72
        )
        left_frame = Rectangle(width=pw, height=ph, fill_opacity=0.0, stroke_color=ORANGE, stroke_width=2.0).move_to(
            left_c
        )
        left_hdr = self._fit_text("BEFORE MIGRATION (Unmigrated Wiggles)", 15, ORANGE, max_width=5.3).move_to(
            [left_c[0], py + ph / 2 + 0.62, 0]
        )
        left_sub = self._fit_text("Flank wiggles sit too wide & too shallow!", 13, GREY_B, max_width=5.3).move_to(
            [left_c[0], py + ph / 2 + 0.34, 0]
        )

        # Right Panel: AFTER MIGRATION (13 Migrated Anticline Wiggle Traces)
        right_bg = Rectangle(
            width=pw, height=ph, fill_color="#0e1420", fill_opacity=0.95,
            stroke_color=GREEN_B, stroke_width=2.0,
        ).move_to(right_c)
        right_dome_fill = self._dome_fill_polygon(right_c, pw, ph, fill_opacity=0.38)
        r_baselines, r_wiggles = self._build_wiggle_section_on_panel(
            self.engine.wiggles_mig, right_c, pw, ph, color=TEAL_A, stroke_width=2.4, amp_scale=0.72
        )
        right_frame = Rectangle(width=pw, height=ph, fill_opacity=0.0, stroke_color=GREEN_B, stroke_width=2.0).move_to(
            right_c
        )
        right_hdr = self._fit_text("AFTER MIGRATION (Migrated Wiggles)", 15, GREEN_B, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.62, 0]
        )
        right_sub = self._fit_text("All 13 wiggles lock onto the true reservoir trap!", 13, GREEN_B, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.34, 0]
        )

        center_arrow = Arrow([-0.64, py, 0], [0.64, py, 0], buff=0.05, color=TEAL_A, stroke_width=3.5)
        arrow_lbl = self._fit_text("Migrate", 14, TEAL_A).next_to(center_arrow, UP, buff=0.08)

        # True Anticline reference overlay on both panels (dashed Teal)
        true_overlay_left = DashedVMobject(
            self._curve_on_panel(self.engine.x_vis, self.engine.z_refl_vis, left_c, pw, ph, TEAL_A, stroke_width=2.6),
            num_dashes=32,
        )
        true_overlay_right = DashedVMobject(
            self._curve_on_panel(self.engine.x_vis, self.engine.z_refl_vis, right_c, pw, ph, GREEN_B, stroke_width=2.6),
            num_dashes=32,
        )

        # Flank Drilling Test along Flank Trace 11 (x = +0.530: huge gap between unmigrated & true rock!)
        drill_m = 11
        x_d = float(self.engine.x_wiggles[drill_m])
        z_unmig_d = float(self.engine.z_unmig_wiggles[drill_m])
        z_true_d = float(self.engine.z_true_wiggles[drill_m])

        def make_mini_rig(top_pt: np.ndarray, rig_color) -> VGroup:
            rx, ry = float(top_pt[0]), float(top_pt[1])
            return VGroup(
                Polygon(
                    [rx - 0.10, ry, 0], [rx + 0.10, ry, 0],
                    [rx + 0.032, ry + 0.18, 0], [rx - 0.032, ry + 0.18, 0],
                    stroke_color=rig_color, stroke_width=1.8, fill_opacity=0.0,
                ),
                Line([rx - 0.068, ry + 0.09, 0], [rx + 0.068, ry + 0.09, 0], color=rig_color, stroke_width=1.2),
            )

        # Left drill stops at misleading shallow unmigrated orange wiggle peak (MISSES real reservoir!)
        l_top = self._phys_to_screen(x_d, 0.0, left_c, pw, ph)
        l_stop = self._phys_to_screen(x_d, z_unmig_d, left_c, pw, ph)
        l_true = self._phys_to_screen(x_d, z_true_d, left_c, pw, ph)
        l_rig = make_mini_rig(l_top, RED_B)
        l_well_line = Line(l_top, l_stop, color=RED_B, stroke_width=3.0)
        l_miss_badge = VGroup()
        l_miss_txt = self._fit_text("Misses Trap!", 13, RED_B)
        l_miss_bg = RoundedRectangle(
            width=l_miss_txt.width + 0.22, height=l_miss_txt.height + 0.14,
            corner_radius=0.06, fill_color="#121926", fill_opacity=0.94, stroke_color=RED_B, stroke_width=1.3,
        )
        l_miss_badge.add(l_miss_bg, l_miss_txt).next_to(l_stop, LEFT, buff=0.14)
        l_err_arrow = DoubleArrow(l_stop, l_true, buff=0.03, color=YELLOW_C, stroke_width=2.2, tip_length=0.11)

        # Right drill targets migrated wiggle peak and hits the true anticline reservoir dead-on!
        r_top = self._phys_to_screen(x_d, 0.0, right_c, pw, ph)
        r_hit = self._phys_to_screen(x_d, z_true_d, right_c, pw, ph)
        r_rig = make_mini_rig(r_top, GREEN_B)
        r_well_line = Line(r_top, r_hit, color=GREEN_B, stroke_width=3.0)
        r_hit_badge = VGroup()
        r_hit_txt = self._fit_text("Exact Hit!", 13, GREEN_B)
        r_hit_bg = RoundedRectangle(
            width=r_hit_txt.width + 0.22, height=r_hit_txt.height + 0.14,
            corner_radius=0.06, fill_color="#121926", fill_opacity=0.94, stroke_color=GREEN_B, stroke_width=1.3,
        )
        r_hit_badge.add(r_hit_bg, r_hit_txt).next_to(r_hit, LEFT, buff=0.14)

        left_cap = self._fit_text("Dashed Teal = True Rock (Orange wiggles shifted!)", 13, ORANGE, max_width=5.3).move_to(
            [left_c[0], py - ph / 2 - 0.26, 0]
        )
        right_cap = self._fit_text("Migrated wiggle peaks match the true rock arch!", 13, GREEN_B, max_width=5.3).move_to(
            [right_c[0], py - ph / 2 - 0.26, 0]
        )

        closing = self._fit_text(
            "Complete Pipeline: De-blur Wiggles -> Stack Out Noise (NMO) -> Migrate Curves Into True Position!",
            17, YELLOW_C, max_width=12.4,
        ).move_to([0.0, -3.32, 0])
        closing_box = SurroundingRectangle(
            closing, color=YELLOW_C, buff=0.12, corner_radius=0.08, stroke_width=1.8
        )

        # --- Animate Act 4 ---
        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(left_bg), FadeIn(left_dome_hint), Create(l_baselines),
            LaggedStart(*(Create(w) for w in l_wiggles), lag_ratio=0.04),
            Create(left_frame), FadeIn(left_hdr), FadeIn(left_sub),
            GrowArrow(center_arrow), FadeIn(arrow_lbl),
            FadeIn(right_bg), FadeIn(right_dome_fill), Create(r_baselines),
            LaggedStart(*(Create(w) for w in r_wiggles), lag_ratio=0.04),
            Create(right_frame), FadeIn(right_hdr), FadeIn(right_sub),
            run_time=1.6,
        )
        self.wait(0.8)

        # Overlay the true anticline boundary on both wiggle sections
        self.play(
            left_dome_hint.animate.set_fill(opacity=0.24),
            Create(true_overlay_left),
            Create(true_overlay_right),
            FadeIn(left_cap),
            FadeIn(right_cap),
            run_time=1.2,
        )

        # Drill the flank well simultaneously on both wiggle sections!
        l_stop_dot = Dot(l_stop, radius=0.078, color=RED_B)
        r_hit_dot = Dot(r_hit, radius=0.085, color=GREEN_B)
        self.play(FadeIn(l_rig), FadeIn(r_rig), run_time=0.5)
        self.play(Create(l_well_line), Create(r_well_line), run_time=1.1)
        self.play(
            FadeIn(l_stop_dot, scale=1.4),
            GrowArrow(l_err_arrow),
            FadeIn(l_miss_badge),
            FadeIn(r_hit_dot, scale=1.4),
            Flash(r_hit_dot, color=GREEN_B, flash_radius=0.24),
            FadeIn(r_hit_badge),
            FadeIn(closing),
            Create(closing_box),
            run_time=1.3,
        )
        self.wait(3.0)
