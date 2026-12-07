"""General-audience animation: Seismic Migration & 2D Reverse Time Migration (RTM).

Direct continuation of ``well_tie_source_extraction_sim.py`` (De-blurring) and
``nmo_correction_sim.py`` (NMO Correction & Stacking).

Story arc (``SeismicMigrationSim``):
1. **Why NMO & Stacking Aren't Enough (Curved Rock Lies!)**: Shows a curved
   anticline reservoir trap where zero-offset echoes bounce perpendicular to
   the slope rather than straight down. Plotting those echoes vertically
   (what NMO + Stack does) smears the anticline outward and too shallow on the
   flanks.
2. **How Real 2D Waves Bounce Off the Trap**: Runs a true 2D acoustic
   finite-difference forward wave simulation over the same curved anticline and
   records the scattered reflections at 10 surface geophones (R1-R10).
3. **How Migration Works — Rewinding the Wave Movie (2D RTM)**: Propagates the
   source wave S(x,z,t) forward in the smooth speed model V0(z) while injecting
   the recorded echoes R(x,z,t) backward in time, cross-correlating them so the
   image lights up only where both wavefronts collide on the true reflector.
4. **The Payoff — Unmigrated Stack vs. Multi-Shot Migration**: Contrasts the
   distorted unmigrated stack (exploding-reflector simulation) against a
   9-shot 2D RTM image that focuses the entire dome from flank to flank in its
   true underground position.

Render command:
    manim -pql seismic_migration_sim.py SeismicMigrationSim
"""

from manim import *
import numpy as np


# =============================================================================
# 2D FINITE-DIFFERENCE WAVE, EXPLODING-REFLECTOR & MULTI-SHOT RTM ENGINE
# =============================================================================
class SeismicMigrationEngine:
    """
    Precomputes true 2D acoustic finite-difference simulations on an isotropic
    (nz x nx) viewport surrounded by an external absorbing sponge layer:
      1. Exact Fermat normal-ray bounce mapping for the Gaussian anticline trap
      2. Exploding-reflector zero-offset unmigrated stacked image D_unmig(x, z)
      3. Center-shot forward wavefield, 10 surface traces, backward wavefield R,
         and cumulative single-shot RTM imaging history I_cum(t, z, x)
      4. 9-shot illumination-normalized, Laplacian-sharpened RTM image I_full(z, x)
    """

    def __init__(self, nx: int = 100, nz: int = 68, nt: int = 260, pad: int = 32):
        self.nx = nx
        self.nz = nz
        self.nt = nt
        self.pad = pad
        self.nx_p = nx + 2 * pad
        self.nz_p = nz + pad
        self.n_rec = 10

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

        # Gaussian anticline reservoir trap: flat flanks at z=0.74, crest at z=0.40
        self.z_base = 0.74
        self.dome_h = 0.34
        self.sigma = 0.38
        self.z_refl_vis = self.z_anticline(self.x_vis)
        self.refl_mask = np.abs(self.Z_vis - self.z_anticline(self.X_vis)) < 0.024

        # Smooth background velocity V_0 (CFL-stable Courant number c_bg = 0.42)
        self.c_bg_val = 0.42
        self.c_bg = np.full((self.nz_p, self.nx_p), self.c_bg_val, dtype=np.float64)

        # True subsurface velocity V_true(x, z) with high-impedance anticline reservoir
        self.c_true = self.c_bg.copy()
        self.c_true[self.Z_f >= self.z_anticline(self.X_f)] = 0.56

        # Quadratic absorbing sponge living strictly inside the outer pad region
        self.damp = self._build_sponge_mask(pad=pad, max_damp=0.08)

        # Surface geometry for Act 2 & Act 3 center shot (10 visible geophones)
        self.src_x_vis = nx // 2
        self.src_z = 2
        self.rec_x_vis = np.linspace(10, nx - 11, self.n_rec, dtype=int)
        self.rec_z = 2

        # 1. Exact Fermat normal-ray mapping for Act 1 (zero-offset bounce vs vertical plot)
        self._compute_normal_ray_mapping()

        # 2. Exploding-reflector unmigrated stacked image for Act 1 & Act 4
        self._run_exploding_reflector_stack()

        # 3. Center-shot full wavefield history + 9-shot multi-shot RTM stack
        self._run_rtm_suite()

    def z_anticline(self, x_arr: np.ndarray | float) -> np.ndarray | float:
        return self.z_base - self.dome_h * np.exp(-((x_arr / self.sigma) ** 2))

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

    def _compute_normal_ray_mapping(self):
        """Fermat's principle: shortest normal reflection path from (x_surf, 0) to anticline."""
        xr_dense = np.linspace(-1.5, 1.5, 1600)
        zr_dense = self.z_anticline(xr_dense)
        self.x_bounce = np.zeros(self.nx, dtype=np.float64)
        self.z_bounce = np.zeros(self.nx, dtype=np.float64)
        self.z_unmig_curve = np.zeros(self.nx, dtype=np.float64)

        for ix, xs in enumerate(self.x_vis):
            dists = np.sqrt((xs - xr_dense) ** 2 + zr_dense ** 2)
            best = int(np.argmin(dists))
            self.x_bounce[ix] = xr_dense[best]
            self.z_bounce[ix] = zr_dense[best]
            self.z_unmig_curve[ix] = dists[best]

    def _run_exploding_reflector_stack(self):
        """2D FD exploding-reflector simulation -> physically exact unmigrated stacked image."""
        c2_bg = self.c_bg ** 2
        refl_dist = np.abs(self.Z_f - self.z_anticline(self.X_f))
        refl_weight = np.exp(-0.5 * (refl_dist / (0.60 * self.dx)) ** 2)

        u = np.zeros((self.nz_p, self.nx_p), dtype=np.float64)
        u_prev = np.zeros_like(u)
        nt_exp = 230
        surf_rec = np.zeros((nt_exp, self.nx), dtype=np.float32)

        t_src, f0 = 26.0, 0.036
        for it in range(nt_exp):
            arg = (np.pi * f0 * (it - t_src)) ** 2
            wav = (1.0 - 2.0 * arg) * np.exp(-arg) if it < 75 else 0.0
            u_next = (2.0 * u - u_prev + c2_bg * self._laplacian(u)) * self.damp
            u_next += wav * refl_weight
            u_prev, u = u, u_next
            surf_rec[it] = u[self.rec_z, self.pad : self.pad + self.nx].astype(np.float32)

        # Align the zero-phase peak at the flat dome crest (zero dip -> zero shift)
        iz_crest = self.z_refl_vis[self.nx // 2] * (self.nz - 1)
        it_crest_peak = float(np.argmax(np.abs(surf_rec[:, self.nx // 2])))
        t_lag = it_crest_peak - (iz_crest - float(self.rec_z)) / self.c_bg_val

        self.unmig_img = np.zeros((self.nz, self.nx), dtype=np.float32)
        it_axis = np.arange(nt_exp, dtype=np.float64)
        z_app_cells = float(self.rec_z) + self.c_bg_val * (it_axis - t_lag)
        z_grid_cells = np.arange(self.nz, dtype=np.float64)
        for ix in range(self.nx):
            self.unmig_img[:, ix] = np.interp(z_grid_cells, z_app_cells, surf_rec[:, ix], left=0.0, right=0.0)
        self.unmig_img[:10, :] = 0.0

    def _run_single_shot(self, src_x_vis: int, save_history: bool = False):
        """Runs forward + backward 2D acoustic FD wavefields for one shot."""
        src_x = src_x_vis + self.pad
        c2_true = self.c_true ** 2
        c2_bg = self.c_bg ** 2

        u_tot = np.zeros((self.nz_p, self.nx_p), dtype=np.float64)
        u_tot_prev = np.zeros_like(u_tot)
        u_bg = np.zeros((self.nz_p, self.nx_p), dtype=np.float64)
        u_bg_prev = np.zeros_like(u_bg)

        S_vis = np.zeros((self.nt, self.nz, self.nx), dtype=np.float32)
        scat_surf = np.zeros((self.nt, self.nx_p), dtype=np.float32)
        tot_vis = np.zeros((self.nt, self.nz, self.nx), dtype=np.float32) if save_history else None
        traces = np.zeros((self.n_rec, self.nt), dtype=np.float32) if save_history else None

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
            S_vis[it] = u_bg[: self.nz, self.pad : self.pad + self.nx].astype(np.float32)
            scat_surf[it] = u_scat[self.rec_z, :].astype(np.float32)

            if save_history:
                tot_vis[it] = (0.65 * u_bg + 3.5 * u_scat)[: self.nz, self.pad : self.pad + self.nx].astype(np.float32)
                for r_idx, rx_v in enumerate(self.rec_x_vis):
                    traces[r_idx, it] = float(u_scat[self.rec_z, rx_v + self.pad])

        if save_history:
            traces /= float(np.max(np.abs(traces))) + 1e-8

        # Backward (time-reversed) receiver wavefield R(x, z, t)
        R_vis = np.zeros((self.nt, self.nz, self.nx), dtype=np.float32) if save_history else None
        r_curr = np.zeros((self.nz_p, self.nx_p), dtype=np.float64)
        r_prev = np.zeros_like(r_curr)
        running = np.zeros((self.nz, self.nx), dtype=np.float32)
        ap_lo = self.pad // 3
        ap_hi = self.nx_p - self.pad // 3

        for it in range(self.nt - 1, -1, -1):
            r_next = (2.0 * r_curr - r_prev + c2_bg * self._laplacian(r_curr)) * self.damp
            r_next[self.rec_z, ap_lo:ap_hi] += 0.45 * scat_surf[it, ap_lo:ap_hi]
            r_prev, r_curr = r_curr, r_next
            r_crop = r_curr[: self.nz, self.pad : self.pad + self.nx].astype(np.float32)
            if save_history:
                R_vis[it] = r_crop
            running += S_vis[it] * r_crop

        illum = np.sum(S_vis ** 2, axis=0)

        if save_history:
            eps = 0.05 * float(np.max(illum)) + 1e-8
            I_cum = np.zeros((self.nt, self.nz, self.nx), dtype=np.float32)
            acc = np.zeros((self.nz, self.nx), dtype=np.float32)
            for it in range(self.nt):
                acc += S_vis[it] * R_vis[it]
                sh = -self._laplacian(acc / (illum + eps))
                sh[:12, :] = 0.0
                sh[-4:, :] = 0.0
                sh[:, :2] = 0.0
                sh[:, -2:] = 0.0
                I_cum[it] = sh.astype(np.float32)
            return running, illum, S_vis, R_vis, tot_vis, traces, I_cum

        return running, illum

    def _run_rtm_suite(self):
        """Computes center-shot histories (Acts 2 & 3) and 9-shot stacked RTM (Act 4)."""
        # 9 shots across and slightly outside viewport for full flank-to-flank illumination
        self.shot_xs_vis = [-14, 0, 16, 33, 50, 67, 84, 100, 114]

        img_num = np.zeros((self.nz, self.nx), dtype=np.float32)
        img_den = np.zeros((self.nz, self.nx), dtype=np.float32)

        for sx in self.shot_xs_vis:
            if sx == self.src_x_vis:
                num, den, S_vis, R_vis, tot_vis, traces, I_cum = self._run_single_shot(sx, save_history=True)
                self.S_hist = S_vis
                self.R_hist = R_vis
                self.tot_hist = tot_vis
                self.traces = traces
                self.I_cum = I_cum
                self.I_single_shot = I_cum[-1].copy()
            else:
                num, den = self._run_single_shot(sx, save_history=False)
            img_num += num
            img_den += den

        eps = 0.04 * float(np.max(img_den)) + 1e-8
        img_full = -self._laplacian(img_num / (img_den + eps))
        img_full[:12, :] = 0.0
        img_full[-4:, :] = 0.0
        img_full[:, :2] = 0.0
        img_full[:, -2:] = 0.0
        self.I_multi_shot = img_full.astype(np.float32)


# =============================================================================
# COLORMAP HELPERS FOR CRISP MANIM IMAGEMOBJECT RENDERING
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


def image_to_gold_rgb(
    img_field: np.ndarray,
    vmax: float,
    refl_mask: np.ndarray = None,
    gamma: float = 0.65,
    scale: int = 4,
) -> np.ndarray:
    """Maps a seismic image (unmigrated stack or RTM I(x,z)) to a high-contrast Dark-Gold-White map."""
    norm = np.clip(np.abs(img_field) / (vmax + 1e-8), 0.0, 1.0) ** gamma

    r = 14.0 + 241.0 * norm
    g = 20.0 + 205.0 * norm
    b = 32.0 + 115.0 * (norm ** 2)

    if refl_mask is not None:
        r = np.where(refl_mask, np.clip(r + 16.0, 0, 255), r)
        g = np.where(refl_mask, np.clip(g + 22.0, 0, 255), g)
        b = np.where(refl_mask, np.clip(b + 18.0, 0, 255), b)

    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)


# =============================================================================
# MAIN MANIM PRESENTATION SCENE
# =============================================================================
class SeismicMigrationSim(Scene):
    """Plain-language animation of why migration is needed and how 2D RTM works."""

    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.engine = SeismicMigrationEngine(nx=100, nz=68, nt=260, pad=32)

        self.act_1_why_nmo_stack_needs_migration()
        self._clear_stage()

        self.act_2_forward_2d_wave_simulation()
        self._clear_stage()

        self.act_3_reverse_time_migration()
        self._clear_stage()

        self.act_4_unmigrated_vs_migrated_payoff()

    # -------------------------------------------------------------------------
    # Shared visual helpers (matched to well_tie & nmo_correction_sim.py)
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
        self, x_arr: np.ndarray, z_arr: np.ndarray, center: np.ndarray, pw: float, ph: float, color, stroke_width: float = 2.8
    ) -> VMobject:
        pts = [self._phys_to_screen(float(xp), float(zp), center, pw, ph) for xp, zp in zip(x_arr, z_arr)]
        return VMobject(stroke_color=color, stroke_width=stroke_width).set_points_as_corners(pts)

    # -------------------------------------------------------------------------
    # ACT 1: Why NMO & Stacking Aren't Enough (Curved Rock Lies!)
    # -------------------------------------------------------------------------
    def act_1_why_nmo_stack_needs_migration(self):
        title = self._fit_text(
            "1. Why NMO & Stacking Aren't Enough: Curved Rock Lies!", 27, BLUE_B
        ).to_edge(UP, buff=0.22)
        subtitle = self._fit_text(
            "NMO + Stack assumes echoes bounce straight down — on a curved trap, angled bounces get plotted in the wrong spot!",
            16, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.10)

        # Isotropic panel dimensions matching engine aspect ratio W / H = 1.4776
        pw, ph = 5.32, 3.60
        py = -0.45
        left_c = np.array([-3.35, py, 0.0])
        right_c = np.array([3.35, py, 0.0])

        # Left Panel: True Curved Anticline Trap (2-layer filled subsurface block)
        left_bg = Rectangle(
            width=pw, height=ph, fill_color="#1b2b44", fill_opacity=0.95,
            stroke_color=TEAL_B, stroke_width=1.8,
        ).move_to(left_c)

        dome_poly_pts = [self._phys_to_screen(float(xp), float(zp), left_c, pw, ph)
                         for xp, zp in zip(self.engine.x_vis, self.engine.z_refl_vis)]
        dome_poly_pts.append(self._phys_to_screen(float(self.engine.x_vis[-1]), self.engine.H, left_c, pw, ph))
        dome_poly_pts.append(self._phys_to_screen(float(self.engine.x_vis[0]), self.engine.H, left_c, pw, ph))
        dome_fill = Polygon(*dome_poly_pts, fill_color="#1F5E5B", fill_opacity=0.95, stroke_width=0.0)
        true_curve_left = self._curve_on_panel(
            self.engine.x_vis, self.engine.z_refl_vis, left_c, pw, ph, TEAL_A, stroke_width=3.2
        )
        left_border = Rectangle(width=pw, height=ph, fill_opacity=0.0, stroke_color=GREY_B, stroke_width=1.6).move_to(left_c)

        left_hdr = self._fit_text("TRUE UNDERGROUND (Curved Anticline Trap)", 15, TEAL_A, max_width=5.3).move_to(
            [left_c[0], py + ph / 2 + 0.50, 0]
        )
        left_sub = self._fit_text("Echoes bounce at 90 deg to the slope — NOT straight down!", 13, GREY_B, max_width=5.3).move_to(
            [left_c[0], py + ph / 2 + 0.22, 0]
        )
        trap_lbl = self._fit_text("Anticline Reservoir", 14, WHITE).move_to(
            self._phys_to_screen(0.0, 0.72, left_c, pw, ph)
        )

        # Right Panel: Unmigrated Stacked Section (what NMO + Stack actually builds!)
        right_bg = Rectangle(
            width=pw, height=ph, fill_color="#0e1420", fill_opacity=0.95,
            stroke_color=ORANGE, stroke_width=1.8,
        ).move_to(right_c)
        right_hdr = self._fit_text("UNMIGRATED STACK (What NMO + Stack Builds)", 15, ORANGE, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.50, 0]
        )
        right_sub = self._fit_text("Plots each echo straight down beneath the surface sensor", 13, GREY_B, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.22, 0]
        )

        # Walking zero-offset midpoint (Source = Receiver) + True Normal Ray + Assumed Vertical Ray
        ix_start, ix_end = 8, self.engine.nx - 9
        sensor_dot_l = Dot(radius=0.085, color=YELLOW_C)
        sensor_dot_r = Dot(radius=0.085, color=YELLOW_C)
        bounce_dot = Dot(radius=0.075, color=TEAL_A)
        assumed_dot_l = Dot(radius=0.065, color=ORANGE)
        assumed_dot_r = Dot(radius=0.075, color=ORANGE)

        true_ray = Line(ORIGIN, DOWN, color=TEAL_A, stroke_width=2.8)
        assumed_ray_l = DashedLine(ORIGIN, DOWN, color=ORANGE, stroke_width=2.2, dash_length=0.07)
        assumed_ray_r = DashedLine(ORIGIN, DOWN, color=ORANGE, stroke_width=2.0, dash_length=0.07)

        unmig_trace_curve = VMobject(stroke_color=ORANGE, stroke_width=3.2)

        # Dynamic walk controller
        ix_tracker = ValueTracker(float(ix_start))
        driver = VectorizedPoint()
        self.add(driver)

        def update_walk(_mob):
            ix = int(np.clip(round(ix_tracker.get_value()), ix_start, ix_end))
            xs = float(self.engine.x_vis[ix])
            xb = float(self.engine.x_bounce[ix])
            zb = float(self.engine.z_bounce[ix])
            za = float(self.engine.z_unmig_curve[ix])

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

            pts_r = [
                self._phys_to_screen(float(self.engine.x_vis[k]), float(self.engine.z_unmig_curve[k]), right_c, pw, ph)
                for k in range(ix_start, ix + 1)
            ]
            if len(pts_r) >= 2:
                unmig_trace_curve.set_points_as_corners(pts_r)
            else:
                unmig_trace_curve.set_points_as_corners([p_ass_r, p_ass_r + RIGHT * 0.01])

        update_walk(driver)

        # Compact ray legend under left panel
        ray_legend = VGroup(
            self._fit_text("Solid Teal = True 90 deg Bounce", 13, TEAL_A),
            self._fit_text("  |  ", 13, GREY_B),
            self._fit_text("Dashed Orange = Assumed Vertical", 13, ORANGE),
        ).arrange(RIGHT, buff=0.06).move_to([left_c[0], py - ph / 2 - 0.28, 0])

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(left_bg), FadeIn(dome_fill), Create(true_curve_left), FadeIn(left_border),
            FadeIn(left_hdr), FadeIn(left_sub), FadeIn(trap_lbl), FadeIn(ray_legend),
            FadeIn(right_bg), FadeIn(right_hdr), FadeIn(right_sub),
            run_time=1.1,
        )
        self.add(
            assumed_ray_l, true_ray, sensor_dot_l, bounce_dot, assumed_dot_l,
            assumed_ray_r, sensor_dot_r, assumed_dot_r, unmig_trace_curve,
        )

        # Walk midpoint across the entire anticline
        driver.add_updater(update_walk)
        self.play(ix_tracker.animate.set_value(float(ix_end)), run_time=5.2, rate_func=linear)
        driver.remove_updater(update_walk)
        update_walk(driver)

        # Reveal the distortion: overlay True Anticline (dashed Teal) on the Right Panel!
        true_ghost_right = DashedVMobject(
            self._curve_on_panel(
                self.engine.x_vis[ix_start : ix_end + 1],
                self.engine.z_refl_vis[ix_start : ix_end + 1],
                right_c, pw, ph, TEAL_A, stroke_width=2.6,
            ),
            num_dashes=30,
        )

        # Show 2 migration displacement arrows (moving misplaced orange echoes back to true teal flanks)
        mig_arrows = VGroup()
        for sample_ix in [22, 77]:
            p_from = self._phys_to_screen(
                float(self.engine.x_vis[sample_ix]), float(self.engine.z_unmig_curve[sample_ix]), right_c, pw, ph
            )
            p_to = self._phys_to_screen(
                float(self.engine.x_bounce[sample_ix]), float(self.engine.z_bounce[sample_ix]), right_c, pw, ph
            )
            mig_arrows.add(Arrow(p_from, p_to, buff=0.06, color=YELLOW_C, stroke_width=2.6, max_tip_length_to_length_ratio=0.22))

        err_lbl = self._fit_text(
            "Anticline looks too WIDE & too SHALLOW on the flanks!", 13, ORANGE, max_width=5.2
        ).move_to([right_c[0], py - ph / 2 - 0.28, 0])

        takeaway = self._fit_text(
            "What Is Migration? Moving misplaced echoes sideways & back to their true underground bounce point!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.38, 0])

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
    # ACT 2: 2D Forward Wave Simulation & Recording the 10 Surface Traces
    # -------------------------------------------------------------------------
    def act_2_forward_2d_wave_simulation(self):
        title = self._fit_text(
            "2. How Real 2D Waves Bounce Off the Curved Trap", 28, BLUE_B
        ).to_edge(UP, buff=0.22)

        subtitle = MathTex(
            r"\frac{\partial^2 u}{\partial t^2} = V_p(x,z)^2 \left(\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial z^2}\right)"
            r"\;\longrightarrow\;\text{Echoes bounce off the dome to 10 Geophones}",
            font_size=23, color=GREY_B,
        ).next_to(title, DOWN, buff=0.10)
        if subtitle.width > 12.4:
            subtitle.scale_to_fit_width(12.4)

        # Left Panel: 2D Subsurface Wavefield (exact isotropic aspect ratio)
        wf_center = np.array([-3.25, -0.45, 0.0])
        wf_w, wf_h = 5.32, 3.60
        wf_frame = Rectangle(width=wf_w, height=wf_h, stroke_color=BLUE_C, stroke_width=2.0).move_to(wf_center)
        wf_lbl = self._fit_text("2D Subsurface Wavefield u(x,z,t)", 17, BLUE_B, max_width=5.3).next_to(
            wf_frame, UP, buff=0.22
        )

        # 10 Geophone triangles + Source dot along top of 2D panel
        geophones = VGroup()
        for rx_v in self.engine.rec_x_vis:
            gx = wf_center[0] - wf_w / 2 + (rx_v / (self.engine.nx - 1)) * wf_w
            gy = wf_center[1] + wf_h / 2 + 0.08
            tri = RegularPolygon(n=3, fill_color=YELLOW_C, fill_opacity=1.0, stroke_color=WHITE, stroke_width=1.0)
            tri.scale(0.085).rotate(PI).move_to([gx, gy, 0])
            geophones.add(tri)

        src_star = Dot([wf_center[0], wf_center[1] + wf_h / 2 - 0.10, 0], radius=0.09, color=RED_B)
        refl_tag = self._fit_text("Curved Anticline Trap", 14, YELLOW_B).move_to(
            self._phys_to_screen(0.0, 0.72, wf_center, wf_w, wf_h)
        )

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
        tr_center = np.array([3.25, -0.45, 0.0])
        tr_w, tr_h = 5.32, 3.60
        tr_frame = Rectangle(
            width=tr_w, height=tr_h, fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=GREY_B, stroke_width=1.8,
        ).move_to(tr_center)
        tr_lbl = self._fit_text("Recorded Surface Gather (10 Traces, Time Down)", 17, YELLOW_C, max_width=5.3).next_to(
            tr_frame, UP, buff=0.22
        )

        trace_baselines = VGroup()
        trace_headers = VGroup()
        trace_curves = VGroup()
        col_spacing = tr_w / (self.engine.n_rec + 1)

        for r in range(self.engine.n_rec):
            tx = tr_center[0] - tr_w / 2 + (r + 1) * col_spacing
            top_y = tr_center[1] + tr_h / 2
            bot_y = tr_center[1] - tr_h / 2
            trace_baselines.add(Line([tx, top_y - 0.30, 0], [tx, bot_y + 0.06, 0], color=GREY_D, stroke_width=1.0))
            trace_headers.add(self._fit_text(f"R{r + 1}", 12, YELLOW_C).move_to([tx, top_y - 0.16, 0]))
            trace_curves.add(VMobject(color=YELLOW_C, stroke_width=2.1))

        step_tracker = ValueTracker(1.0)
        driver = VectorizedPoint()
        self.add(driver)

        def update_act2(_mob):
            curr_it = int(np.clip(step_tracker.get_value(), 1, self.engine.nt - 1))
            set_wf_frame(curr_it)

            top_y = tr_center[1] + tr_h / 2 - 0.32
            usable_h = tr_h - 0.40
            for r in range(self.engine.n_rec):
                tx = tr_center[0] - tr_w / 2 + (r + 1) * col_spacing
                its = np.arange(0, curr_it, 2)
                if len(its) > 1:
                    ys = top_y - (its / (self.engine.nt - 1)) * usable_h
                    xs = tx + np.clip(self.engine.traces[r, its] * 0.36, -col_spacing * 0.82, col_spacing * 0.82)
                    trace_curves[r].set_points_as_corners(np.column_stack([xs, ys, np.zeros_like(xs)]))

        update_act2(driver)

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.add(wf_img_container)
        self.play(
            Create(wf_frame), FadeIn(wf_lbl), FadeIn(geophones), FadeIn(src_star), FadeIn(refl_tag),
            Create(tr_frame), FadeIn(tr_lbl), Create(trace_baselines), FadeIn(trace_headers),
            run_time=1.0,
        )
        self.add(trace_curves)

        driver.add_updater(update_act2)
        self.play(step_tracker.animate.set_value(self.engine.nt - 1), run_time=5.0, rate_func=linear)
        driver.remove_updater(update_act2)
        update_act2(driver)

        note = self._fit_text(
            "Now we have the recorded surface echoes — to find WHERE they bounced, we rewind the wave movie!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.38, 0])
        self.play(FadeIn(note), run_time=0.8)
        self.wait(2.2)

    # -------------------------------------------------------------------------
    # ACT 3: How Migration Works — 2D Reverse Time Migration (RTM)
    # -------------------------------------------------------------------------
    def act_3_reverse_time_migration(self):
        title = self._fit_text(
            "3. How Migration Works: Rewinding the Wave Movie (2D RTM)", 27, BLUE_B
        ).to_edge(UP, buff=0.22)

        eq = MathTex(
            r"I(x,z) = \sum_{t} \underbrace{S(x,z,t)}_{\text{Forward Shot Wave}} \cdot "
            r"\underbrace{R(x,z,t)}_{\text{Rewound Echo Wave}}"
            r"\;\;\longrightarrow\;\;\text{Bright where both collide!}",
            font_size=24, color=YELLOW_C,
        ).next_to(title, DOWN, buff=0.10)
        if eq.width > 12.4:
            eq.scale_to_fit_width(12.4)

        # 3 Synchronized 2D Subsurface Panels (exact isotropic aspect ratio 1.478)
        pw, ph = 3.92, 2.65
        py = -0.30
        centers = [
            np.array([-4.45, py, 0.0]),
            np.array([0.0, py, 0.0]),
            np.array([4.45, py, 0.0]),
        ]
        headers = [
            ("1. Forward Shot S(x,z,t)", BLUE_B),
            ("2. Rewound Echoes R(x,z,t)", ORANGE),
            ("3. Migrated Image I(x,z)", YELLOW_C),
        ]
        sub_notes = [
            "Sent down through smooth speed V0(z)",
            "Surface echoes played backward in time",
            "Lights up where S & R meet in space + time!",
        ]

        frames = VGroup()
        lbls = VGroup()
        containers = [Group(), Group(), Group()]

        for i in range(3):
            fr = Rectangle(width=pw, height=ph, stroke_color=headers[i][1], stroke_width=2.0).move_to(centers[i])
            hd = self._fit_text(headers[i][0], 16, headers[i][1], max_width=3.9).next_to(fr, UP, buff=0.14)
            sb = self._fit_text(sub_notes[i], 13, GREY_B, max_width=3.9).next_to(fr, DOWN, buff=0.14)
            frames.add(fr)
            lbls.add(hd, sb)

        # Geophones on top of Center Panel (Backward Receiver Injection)
        rec_dots = VGroup()
        for rx_v in self.engine.rec_x_vis:
            gx = centers[1][0] - pw / 2 + (rx_v / (self.engine.nx - 1)) * pw
            gy = centers[1][1] + ph / 2 + 0.06
            tri = RegularPolygon(n=3, fill_color=YELLOW_C, fill_opacity=1.0, stroke_color=WHITE, stroke_width=1.0)
            tri.scale(0.07).rotate(PI).move_to([gx, gy, 0])
            rec_dots.add(tri)

        # Operator symbols between panels
        op_mul = self._fit_text("x", 28, WHITE).move_to([-2.225, py, 0])
        op_eq = self._fit_text("=", 28, YELLOW_C).move_to([2.225, py, 0])

        vmax_s = float(np.percentile(np.abs(self.engine.S_hist), 99.2))
        vmax_r = float(np.percentile(np.abs(self.engine.R_hist), 99.2))
        vmax_i = float(np.percentile(np.abs(self.engine.I_single_shot), 99.2))

        def update_rtm_panels(idx: int):
            rgb_s = wavefield_to_rgb(self.engine.S_hist[idx], vmax_s, None, scale=3)
            rgb_r = wavefield_to_rgb(self.engine.R_hist[idx], vmax_r, None, scale=3)
            rgb_i = image_to_gold_rgb(self.engine.I_cum[idx], vmax_i, self.engine.refl_mask, gamma=0.68, scale=3)

            for p_idx, rgb in enumerate([rgb_s, rgb_r, rgb_i]):
                img = ImageMobject(rgb)
                img.width = pw
                img.height = ph
                img.move_to(centers[p_idx])
                containers[p_idx].submobjects = [img]

        t_start_idx, t_end_idx = 18, self.engine.nt - 18
        update_rtm_panels(t_start_idx)

        t_tracker = ValueTracker(float(t_start_idx))
        driver = VectorizedPoint()
        self.add(driver)

        def rtm_updater(_mob):
            idx = int(np.clip(t_tracker.get_value(), t_start_idx, t_end_idx))
            update_rtm_panels(idx)

        self.play(Write(title), FadeIn(eq), run_time=0.9)
        self.add(containers[0], containers[1], containers[2])
        self.play(
            Create(frames), FadeIn(lbls), FadeIn(rec_dots), FadeIn(op_mul), FadeIn(op_eq),
            run_time=1.0,
        )

        driver.add_updater(rtm_updater)
        self.play(t_tracker.animate.set_value(float(t_end_idx)), run_time=5.6, rate_func=linear)
        driver.remove_updater(rtm_updater)
        rtm_updater(driver)

        # Bridge to Act 4: single center shot illuminates the crest; multi-shot illuminates the flanks!
        crest_curve = self._curve_on_panel(
            self.engine.x_vis, self.engine.z_refl_vis, centers[2], pw, ph, TEAL_A, stroke_width=2.2
        )
        bridge_note = self._fit_text(
            "One center shot focuses the dome crest cleanly — next, combine shots across the surface to light up the flanks!",
            17, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.38, 0])

        self.play(Create(crest_curve), FadeIn(bridge_note), run_time=1.2)
        self.wait(2.4)

    # -------------------------------------------------------------------------
    # ACT 4: The Payoff — Unmigrated Stack vs. Multi-Shot Migrated Image
    # -------------------------------------------------------------------------
    def act_4_unmigrated_vs_migrated_payoff(self):
        title = self._fit_text(
            "4. The Payoff: Unmigrated Stack vs. 2D Migration", 28, BLUE_B
        ).to_edge(UP, buff=0.22)
        subtitle = self._fit_text(
            "Combining 9 shots illuminates the full trap and moves the flanks back to their true underground position!",
            17, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.10)

        pw, ph = 5.32, 3.60
        py = -0.42
        left_c = np.array([-3.35, py, 0.0])
        right_c = np.array([3.35, py, 0.0])

        # Left Panel: Before Migration (Real 2D FD Exploding-Reflector Unmigrated Stack)
        vmax_unmig = float(np.percentile(np.abs(self.engine.unmig_img), 99.0))
        rgb_unmig = image_to_gold_rgb(self.engine.unmig_img, vmax_unmig, None, gamma=0.68, scale=4)
        img_left = ImageMobject(rgb_unmig)
        img_left.width = pw
        img_left.height = ph
        img_left.move_to(left_c)

        left_frame = Rectangle(width=pw, height=ph, stroke_color=ORANGE, stroke_width=2.0).move_to(left_c)
        left_hdr = self._fit_text("BEFORE MIGRATION (Unmigrated Stack)", 16, ORANGE, max_width=5.3).move_to(
            [left_c[0], py + ph / 2 + 0.50, 0]
        )
        left_sub = self._fit_text("Flanks look too wide & too shallow!", 13, GREY_B, max_width=5.3).move_to(
            [left_c[0], py + ph / 2 + 0.22, 0]
        )

        # Right Panel: After Migration (Starts with 1-Shot RTM -> Smoothly reveals 9-Shot RTM!)
        vmax_1 = float(np.percentile(np.abs(self.engine.I_single_shot), 99.2))
        vmax_9 = float(np.percentile(np.abs(self.engine.I_multi_shot), 99.0))
        rgb_rtm_1 = image_to_gold_rgb(self.engine.I_single_shot, vmax_1, None, gamma=0.65, scale=4)
        rgb_rtm_9 = image_to_gold_rgb(self.engine.I_multi_shot, vmax_9, None, gamma=0.62, scale=4)

        img_right_1 = ImageMobject(rgb_rtm_1)
        img_right_1.width = pw
        img_right_1.height = ph
        img_right_1.move_to(right_c)

        img_right_9 = ImageMobject(rgb_rtm_9)
        img_right_9.width = pw
        img_right_9.height = ph
        img_right_9.move_to(right_c)

        right_frame = Rectangle(width=pw, height=ph, stroke_color=GREEN_B, stroke_width=2.0).move_to(right_c)
        right_hdr = self._fit_text("AFTER MIGRATION (2D RTM)", 16, GREEN_B, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.50, 0]
        )
        right_sub_1 = self._fit_text("1 Center Shot: Crest lit, flanks dim", 13, YELLOW_C, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.22, 0]
        )
        right_sub_9 = self._fit_text("9 Shots Combined: Full dome focused in true place!", 13, GREEN_B, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.22, 0]
        )

        # Shot position dots along the top of the right panel (visible shots inside [0, nx-1])
        shot_dots = VGroup()
        for sx_v in self.engine.shot_xs_vis:
            if 0 <= sx_v <= self.engine.nx - 1:
                gx = right_c[0] - pw / 2 + (sx_v / (self.engine.nx - 1)) * pw
                gy = right_c[1] + ph / 2 + 0.06
                shot_dots.add(Dot([gx, gy, 0], radius=0.065, color=YELLOW_C))

        # True Anticline reference overlay on both panels (dashed Teal)
        true_overlay_left = DashedVMobject(
            self._curve_on_panel(self.engine.x_vis, self.engine.z_refl_vis, left_c, pw, ph, TEAL_A, stroke_width=2.4),
            num_dashes=32,
        )
        true_overlay_right = DashedVMobject(
            self._curve_on_panel(self.engine.x_vis, self.engine.z_refl_vis, right_c, pw, ph, TEAL_A, stroke_width=2.4),
            num_dashes=32,
        )

        # Flank Drilling Comparison at x_drill = +0.38 (ix = 75)
        drill_ix = 75
        x_d = float(self.engine.x_vis[drill_ix])
        z_unmig_d = float(self.engine.z_unmig_curve[drill_ix])
        z_true_d = float(self.engine.z_refl_vis[drill_ix])

        # Left drill stops at misleading shallow unmigrated bright event (MISSES real reservoir!)
        l_top = self._phys_to_screen(x_d, 0.0, left_c, pw, ph)
        l_stop = self._phys_to_screen(x_d, z_unmig_d, left_c, pw, ph)
        l_true = self._phys_to_screen(x_d, z_true_d, left_c, pw, ph)
        drill_miss = VGroup(
            Line(l_top, l_stop, color=RED_B, stroke_width=2.8),
            Dot(l_stop, radius=0.075, color=RED_B),
            DoubleArrow(l_stop, l_true, buff=0.02, color=ORANGE, stroke_width=2.0, tip_length=0.11),
            self._fit_text("Well Misses!", 13, RED_B).next_to(l_stop, LEFT, buff=0.10),
        )

        # Right drill targets migrated bright arch and hits the true reservoir dead-on!
        r_top = self._phys_to_screen(x_d, 0.0, right_c, pw, ph)
        r_hit = self._phys_to_screen(x_d, z_true_d, right_c, pw, ph)
        drill_hit = VGroup(
            Line(r_top, r_hit, color=GREEN_B, stroke_width=2.8),
            Dot(r_hit, radius=0.08, color=GREEN_B),
            self._fit_text("Exact Hit!", 13, GREEN_B).next_to(r_hit, LEFT, buff=0.10),
        )

        center_arrow = Arrow([-0.52, py, 0], [0.52, py, 0], buff=0.05, color=TEAL_A, stroke_width=3.6)
        arrow_lbl = self._fit_text("2D RTM", 14, TEAL_A).next_to(center_arrow, UP, buff=0.08)

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(img_left), Create(left_frame), FadeIn(left_hdr), FadeIn(left_sub),
            GrowArrow(center_arrow), FadeIn(arrow_lbl),
            FadeIn(img_right_1), Create(right_frame), FadeIn(right_hdr), FadeIn(right_sub_1),
            run_time=1.2,
        )
        self.wait(1.0)

        # Light up the multi-shot array and smoothly reveal the full 9-shot RTM image!
        self.play(
            LaggedStart(*(FadeIn(d, scale=1.5) for d in shot_dots), lag_ratio=0.10),
            FadeIn(img_right_9),
            ReplacementTransform(right_sub_1, right_sub_9),
            run_time=1.8,
        )
        self.remove(img_right_1)

        # Overlay the true anticline curve + flank drilling comparison on both panels
        left_cap = self._fit_text("Dashed Teal = True Rock (Flanks shifted!)", 13, ORANGE, max_width=5.3).move_to(
            [left_c[0], py - ph / 2 - 0.26, 0]
        )
        right_cap = self._fit_text("Dashed Teal locks straight onto Migrated Image!", 13, GREEN_B, max_width=5.3).move_to(
            [right_c[0], py - ph / 2 - 0.26, 0]
        )
        closing = self._fit_text(
            "Complete Pipeline: Well Tie & De-blur -> Velocity & NMO -> 2D Migration = Ready for 3D Reservoir Modeling!",
            17, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.38, 0])

        self.play(
            Create(true_overlay_left), Create(true_overlay_right),
            FadeIn(drill_miss), FadeIn(drill_hit),
            FadeIn(left_cap), FadeIn(right_cap),
            FadeIn(closing),
            run_time=1.5,
        )
        self.wait(3.0)
