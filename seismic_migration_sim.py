"""General-audience animation: Seismic Migration & 2D Reverse Time Migration (RTM).

Direct continuation of ``well_tie_source_extraction_sim.py`` (De-blurring) and
``nmo_correction_sim.py`` (NMO Correction & Stacking).

Story arc (``SeismicMigrationSim``):
1. **Why NMO & Stacking Aren't Enough (Curved Rock Lies!)**: Shows a curved
   anticline reservoir trap where zero-offset echoes bounce at 90 degrees to the
   slope rather than straight down. Plotting those echoes vertically builds a
   13-trace Unmigrated Anticline Wiggle Section whose flanks look too wide and
   too shallow.
2. **How Real 2D Waves Bounce Off the Anticline**: Runs a true 2D acoustic
   finite-difference forward wave simulation over the same curved anticline and
   records the scattered anticline echo wiggles at 10 surface receivers (R1-R10).
3. **How Migration Works — Rewinding the Wave Movie (2D RTM)**: Rewinds Scene 2's
   recorded anticline wiggles backward in time into the 2D receiver wavefield
   R(x,z,t) while propagating the forward shot wave S(x,z,t) downward, cross-
   correlating them (S x R) so the 13 RTM Migrated Anticline Wiggle Traces build
   live right where both wavefronts collide on the reflector.
4. **The Payoff — Unmigrated Stack vs. Multi-Shot 2D RTM Wiggles**: Contrasts the
   13-trace 2D FD Unmigrated Anticline Wiggles against the 1-shot -> 13-shot 2D
   FD RTM Anticline Wiggles side by side, drilling a flank well on both to show
   why 2D RTM turns a costly shallow miss into an exact hit on the reservoir.

Render command:
    manim -pql seismic_migration_sim.py SeismicMigrationSim
"""

from manim import *
import numpy as np


# =============================================================================
# 2D FINITE-DIFFERENCE WAVE, EXPLODING-REFLECTOR & MULTI-SHOT RTM WIGGLE ENGINE
# =============================================================================
class SeismicMigrationEngine:
    """
    Precomputes true 2D acoustic finite-difference simulations on an isotropic
    (nz x nx) viewport surrounded by a wide-aperture padded domain:
      1. Exact 90-degree normal-ray bounce mapping for the Gaussian anticline trap
      2. 2D FD exploding-reflector simulation -> 13 Unmigrated Anticline Wiggle Traces
      3. Center-shot forward wavefield S, 10 surface receiver traces, backward
         rewound wavefield R, and cumulative 1-shot 2D RTM wiggle history I_cum_wiggles
      4. 13-shot wide-aperture, source-receiver illumination-normalized 2D FD RTM
         image -> 13 Multi-Shot Migrated Anticline Wiggle Traces
    """

    def __init__(
        self,
        nx: int = 100,
        nz: int = 68,
        nt: int = 280,
        pad: int = 68,
        sponge_w: int = 26,
        n_wiggles: int = 13,
    ):
        self.nx = nx
        self.nz = nz
        self.nt = nt
        self.pad = pad
        self.sponge_w = sponge_w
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

        # Smooth, single-valued Gaussian anticline trap: flanks at z=0.75, crest at z=0.40
        self.z_base = 0.75
        self.dome_h = 0.35
        self.sigma = 0.43
        self.z_refl_vis = self.z_anticline(self.x_vis)
        self.refl_mask = np.abs(self.Z_vis - self.z_anticline(self.X_vis)) < 0.022

        # Smooth background velocity V_0 (CFL-stable Courant number c_bg = 0.42)
        self.c_bg_val = 0.42
        self.c_bg = np.full((self.nz_p, self.nx_p), self.c_bg_val, dtype=np.float64)

        # Sub-cell centered velocity step across z_anticline(x) for sub-pixel RTM precision
        frac = np.clip((self.Z_f - self.z_anticline(self.X_f)) / self.dx + 0.5, 0.0, 1.0)
        self.c_true = self.c_bg_val + (0.56 - self.c_bg_val) * frac

        # Quadratic absorbing sponge in the outer `sponge_w` cells of `pad`, leaving wide aperture
        self.damp = self._build_sponge_mask(sponge_w=sponge_w, max_damp=0.085)

        # Surface geometry for Act 2 & Act 3 center shot (10 visible surface geophones)
        self.src_x_vis = nx // 2
        self.src_z = 2
        self.rec_x_vis = np.linspace(10, nx - 11, self.n_rec, dtype=int)
        self.rec_z = 2

        # 13 symmetric vertical wiggle-trace columns across the visible anticline viewport
        self.wiggle_cols = np.linspace(7, nx - 8, self.n_wiggles, dtype=int)
        self.x_wiggles = self.x_vis[self.wiggle_cols]
        self.z_true_wiggles = self.z_anticline(self.x_wiggles)
        self.nz_wig = 220
        self.z_wig_axis = np.linspace(0.05, 0.95, self.nz_wig)

        # 1. Exact 90-degree normal-ray mapping for Act 1
        self._compute_normal_ray_mapping()

        # 2. 2D FD exploding-reflector simulation -> 13 Unmigrated Anticline Wiggle Traces
        self._run_exploding_reflector_wiggles()

        # 3. Center-shot 2D RTM movie histories + 13-shot 2D RTM Migrated Anticline Wiggles
        self._run_rtm_suite()

    def z_anticline(self, x_arr: np.ndarray | float) -> np.ndarray | float:
        return self.z_base - self.dome_h * np.exp(-((np.asarray(x_arr) / self.sigma) ** 2))

    def dz_anticline(self, x_arr: np.ndarray | float) -> np.ndarray | float:
        xa = np.asarray(x_arr)
        return self.dome_h * (2.0 * xa / (self.sigma ** 2)) * np.exp(-((xa / self.sigma) ** 2))

    def _build_sponge_mask(self, sponge_w: int, max_damp: float) -> np.ndarray:
        damp = np.ones((self.nz_p, self.nx_p), dtype=np.float64)
        for i in range(sponge_w):
            w = ((sponge_w - i) / sponge_w) ** 2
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
        """Exact 90-degree normal reflection path from (x_surf, 0) to anticline."""
        xb_dense = np.linspace(-1.6, 1.6, 5001)
        zb_dense = self.z_anticline(xb_dense)
        dz_dense = self.dz_anticline(xb_dense)
        xs_dense = xb_dense + zb_dense * dz_dense
        r_dense = zb_dense * np.sqrt(1.0 + dz_dense ** 2)

        self.x_bounce = np.interp(self.x_vis, xs_dense, xb_dense)
        self.z_bounce = self.z_anticline(self.x_bounce)
        self.z_unmig_curve = np.interp(self.x_vis, xs_dense, r_dense)

        self.xb_wiggles = np.interp(self.x_wiggles, xs_dense, xb_dense)
        self.zb_wiggles = self.z_anticline(self.xb_wiggles)
        self.z_unmig_wiggles = np.interp(self.x_wiggles, xs_dense, r_dense)

    def _run_exploding_reflector_wiggles(self):
        """2D FD exploding-reflector simulation -> 13 Unmigrated Anticline Wiggle Traces."""
        c2_bg = self.c_bg ** 2
        refl_dist = np.abs(self.Z_f - self.z_anticline(self.X_f))
        refl_weight = np.exp(-0.5 * (refl_dist / (0.65 * self.dx)) ** 2)

        u = np.zeros((self.nz_p, self.nx_p), dtype=np.float64)
        u_prev = np.zeros_like(u)
        nt_exp = 240
        surf_rec = np.zeros((nt_exp, self.nx), dtype=np.float64)

        t_src, f0 = 26.0, 0.036
        for it in range(nt_exp):
            arg = (np.pi * f0 * (it - t_src)) ** 2
            wav = (1.0 - 2.0 * arg) * np.exp(-arg) if it < 75 else 0.0
            u_next = (2.0 * u - u_prev + c2_bg * self._laplacian(u)) * self.damp + wav * refl_weight
            u_prev, u = u, u_next
            surf_rec[it] = u[self.rec_z, self.pad : self.pad + self.nx]

        # Align zero-phase crest peak (zero dip -> exact crest depth)
        iz_crest = self.z_anticline(0.0) / self.dx
        it_crest_peak = float(np.argmax(surf_rec[:, self.nx // 2]))
        t_lag = it_crest_peak - (iz_crest - float(self.rec_z)) / self.c_bg_val
        z_app_phys = (float(self.rec_z) + self.c_bg_val * (np.arange(nt_exp, dtype=np.float64) - t_lag)) * self.dx

        self.wiggles_unmig = np.zeros((self.n_wiggles, self.nz_wig), dtype=np.float64)
        for m, col in enumerate(self.wiggle_cols):
            tr = np.interp(self.z_wig_axis, z_app_phys, surf_rec[:, col], left=0.0, right=0.0)
            tr[self.z_wig_axis < 0.16] = 0.0
            self.wiggles_unmig[m] = tr
        self.wiggles_unmig /= float(np.max(np.abs(self.wiggles_unmig))) + 1e-8

    def _extract_wiggles_from_rtm_grid(self, rtm_dz: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n_wiggles, self.nz_wig), dtype=np.float64)
        for m, col in enumerate(self.wiggle_cols):
            tr = np.interp(self.z_wig_axis, self.z_vis, rtm_dz[:, col], left=0.0, right=0.0)
            tr[self.z_wig_axis < 0.18] = 0.0
            out[m] = tr
        return out

    def _run_single_shot(self, src_x_vis: int, save_history: bool = False):
        """Runs forward S(x,z,t) + backward time-reversed R(x,z,t) 2D FD passes for one shot."""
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
        running = np.zeros((self.nz, self.nx), dtype=np.float64)
        r_energy = np.zeros((self.nz, self.nx), dtype=np.float64)
        ap_lo = self.sponge_w
        ap_hi = self.nx_p - self.sponge_w

        for it in range(self.nt - 1, -1, -1):
            r_next = (2.0 * r_curr - r_prev + c2_bg * self._laplacian(r_curr)) * self.damp
            r_next[self.rec_z, ap_lo:ap_hi] += 0.45 * scat_surf[it, ap_lo:ap_hi]
            r_prev, r_curr = r_curr, r_next
            r_crop = r_curr[: self.nz, self.pad : self.pad + self.nx]
            if save_history:
                R_vis[it] = r_crop.astype(np.float32)
            running += S_vis[it] * r_crop
            r_energy += r_crop ** 2

        s_energy = np.sum(S_vis.astype(np.float64) ** 2, axis=0)

        if save_history:
            denom_1 = np.sqrt(s_energy * r_energy)
            eps_1 = 0.10 * float(np.max(denom_1)) + 1e-8
            I_cum_wiggles = np.zeros((self.nt, self.n_wiggles, self.nz_wig), dtype=np.float32)
            acc = np.zeros((self.nz, self.nx), dtype=np.float64)
            # Accumulate in true rewind order (t = T -> 0) matching backward receiver injection!
            for it in range(self.nt - 1, -1, -1):
                acc += S_vis[it] * R_vis[it]
                dz_it = -np.gradient(acc / (denom_1 + eps_1), axis=0)
                dz_it[:13, :] = 0.0
                I_cum_wiggles[it] = self._extract_wiggles_from_rtm_grid(dz_it).astype(np.float32)

            norm_1 = float(np.max(np.abs(I_cum_wiggles[0]))) + 1e-8
            I_cum_wiggles /= norm_1
            return running, s_energy, r_energy, S_vis, R_vis, tot_vis, traces, I_cum_wiggles

        return running, s_energy, r_energy

    def _run_rtm_suite(self):
        """Computes center-shot RTM wiggle history (Acts 2 & 3) and 13-shot RTM wiggles (Act 4)."""
        shots = np.linspace(-34, self.nx + 33, 13, dtype=int)
        shots[len(shots) // 2] = self.src_x_vis
        self.shot_xs_vis = [int(s) for s in shots]

        img_num = np.zeros((self.nz, self.nx), dtype=np.float64)
        den_s = np.zeros((self.nz, self.nx), dtype=np.float64)
        den_r = np.zeros((self.nz, self.nx), dtype=np.float64)

        for sx in self.shot_xs_vis:
            if sx == self.src_x_vis:
                num, ds, dr, S_vis, R_vis, tot_vis, traces, I_cum_w = self._run_single_shot(sx, save_history=True)
                self.S_hist = S_vis
                self.R_hist = R_vis
                self.tot_hist = tot_vis
                self.traces = traces
                self.I_cum_wiggles = I_cum_w
                self.wiggles_rtm_1 = I_cum_w[0].astype(np.float64).copy()
            else:
                num, ds, dr = self._run_single_shot(sx, save_history=False)
            img_num += num
            den_s += ds
            den_r += dr

        denom_full = np.sqrt(den_s * den_r)
        eps_full = 0.08 * float(np.max(denom_full)) + 1e-8
        rtm_dz_full = -np.gradient(img_num / (denom_full + eps_full), axis=0)
        rtm_dz_full[:13, :] = 0.0

        w_multi = self._extract_wiggles_from_rtm_grid(rtm_dz_full)
        # Gentle trace-to-trace illumination balance so flank wiggles are crisp & readable
        g_max = float(np.max(np.abs(w_multi))) + 1e-8
        for m in range(self.n_wiggles):
            t_max = float(np.max(np.abs(w_multi[m])))
            w_multi[m] /= 0.36 * g_max + 0.64 * t_max + 1e-8
        self.wiggles_rtm_multi = w_multi


# =============================================================================
# SMOOTH BILINEAR WAVEFIELD COLORMAP FOR CRISP MANIM IMAGEMOBJECT RENDERING
# =============================================================================
def _bilinear_upsample(arr: np.ndarray, scale: int = 4) -> np.ndarray:
    """Pure-NumPy 2D bilinear upsampling so wavefields render smooth without pixel blocks."""
    if scale <= 1:
        return arr
    h, w = arr.shape
    yi = np.linspace(0.0, h - 1.0, h * scale)
    xi = np.linspace(0.0, w - 1.0, w * scale)
    y0 = np.floor(yi).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    wy = (yi - y0)[:, None]
    x0 = np.floor(xi).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    wx = (xi - x0)[None, :]
    top = arr[y0][:, x0] * (1.0 - wx) + arr[y0][:, x1] * wx
    bot = arr[y1][:, x0] * (1.0 - wx) + arr[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy


def wavefield_to_rgb(field: np.ndarray, vmax: float, refl_mask: np.ndarray = None, scale: int = 4) -> np.ndarray:
    """Maps a 2D scalar wavefield to a smooth upsampled (H, W, 3) uint8 RGB array (Blue-Dark-Red)."""
    up = _bilinear_upsample(field.astype(np.float32), scale=scale)
    norm = np.clip(up / (vmax + 1e-8), -1.0, 1.0)
    pos = np.clip(norm, 0.0, 1.0)
    neg = np.clip(-norm, 0.0, 1.0)

    r = 14.0 + 236.0 * pos
    g = 20.0 + 70.0 * pos + 145.0 * neg
    b = 32.0 + 220.0 * neg

    if refl_mask is not None:
        mask_up = _bilinear_upsample(refl_mask.astype(np.float32), scale=scale) > 0.4
        r = np.where(mask_up, np.clip(r + 36.0, 0, 255), r)
        g = np.where(mask_up, np.clip(g + 40.0, 0, 255), g)
        b = np.where(mask_up, np.clip(b + 18.0, 0, 255), b)

    return np.stack([r, g, b], axis=-1).astype(np.uint8)


# =============================================================================
# MAIN MANIM PRESENTATION SCENE
# =============================================================================
class SeismicMigrationSim(Scene):
    """Plain-language animation of why migration is needed and how 2D RTM migrates anticline wiggles."""

    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.engine = SeismicMigrationEngine()

        self.act_1_why_nmo_stack_needs_migration()
        self._clear_stage()

        self.act_2_forward_2d_wave_simulation()
        self._clear_stage()

        self.act_3_reverse_time_migration()
        self._clear_stage()

        self.act_4_unmigrated_vs_migrated_payoff()

    # -------------------------------------------------------------------------
    # Shared visual & anticline wiggle-section helpers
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

        # Right Panel: Unmigrated Stacked Wiggle Section (13 real 2D FD exploding-reflector wiggle traces!)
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

        unmig_baselines, unmig_wiggles = self._build_wiggle_section_on_panel(
            self.engine.wiggles_unmig, right_c, pw, ph, color=ORANGE, stroke_width=2.2, amp_scale=0.72
        )
        for wig in unmig_wiggles:
            wig.set_stroke(opacity=0.0)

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
        unmig_peak_guide = VMobject(stroke_color=ORANGE, stroke_width=1.6, stroke_opacity=0.50)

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

        driver.add_updater(update_walk)
        self.play(xs_tracker.animate.set_value(x_end), run_time=5.2, rate_func=linear)
        driver.remove_updater(update_walk)
        for wig in unmig_wiggles:
            wig.set_stroke(opacity=1.0)

        true_ghost_right = DashedVMobject(
            self._curve_on_panel(
                self.engine.x_vis, self.engine.z_refl_vis, right_c, pw, ph, TEAL_A, stroke_width=2.8
            ),
            num_dashes=30,
        )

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
            "What Is Migration? Moving misplaced echo wiggles back to their true underground bounce points!",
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
            "A surface shot spreads in 2D, bounces off the curved trap, and records anticline echo wiggles at R1 - R10!",
            16, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.09)

        pw, ph = 5.32, 3.60
        py = -0.50
        wf_center = np.array([-3.42, py, 0.0])
        tr_center = np.array([3.42, py, 0.0])

        # Left Panel: Smooth 2D Subsurface Wavefield
        wf_frame = Rectangle(width=pw, height=ph, stroke_color=BLUE_C, stroke_width=2.0).move_to(wf_center)
        wf_hdr = self._fit_text("2D Subsurface Wavefield u(x,z,t)", 16, BLUE_B, max_width=5.3).move_to(
            [wf_center[0], py + ph / 2 + 0.62, 0]
        )
        wf_sub = self._fit_text("Shot wave spreads down & echoes off the curved dome", 13, GREY_B, max_width=5.3).move_to(
            [wf_center[0], py + ph / 2 + 0.34, 0]
        )
        true_arch_overlay = self._curve_on_panel(
            self.engine.x_vis, self.engine.z_refl_vis, wf_center, pw, ph, TEAL_A, stroke_width=2.0, stroke_opacity=0.65
        )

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

        vmax_tot = float(np.percentile(np.abs(self.engine.tot_hist), 99.2))
        wf_img = ImageMobject(wavefield_to_rgb(self.engine.tot_hist[0], vmax_tot, self.engine.refl_mask, scale=4))
        wf_img.width = pw
        wf_img.height = ph
        wf_img.move_to(wf_center)

        # Right Panel: 10 Recorded Surface Wiggle Traces (R1 - R10)
        tr_frame = Rectangle(
            width=pw, height=ph, fill_color="#0e1420", fill_opacity=0.92,
            stroke_color=GREY_B, stroke_width=1.8,
        ).move_to(tr_center)
        tr_hdr = self._fit_text("Recorded Anticline Wiggles (R1 - R10)", 16, YELLOW_C, max_width=5.3).move_to(
            [tr_center[0], py + ph / 2 + 0.62, 0]
        )
        tr_sub = self._fit_text("Time goes down — dome crest echo arrives earliest!", 13, GREY_B, max_width=5.3).move_to(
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

        step_tracker = ValueTracker(2.0)

        def update_wf_img(mob):
            curr_it = int(np.clip(step_tracker.get_value(), 1, self.engine.nt - 1))
            mob.pixel_array[:, :, :3] = wavefield_to_rgb(
                self.engine.tot_hist[curr_it], vmax_tot, self.engine.refl_mask, scale=4
            )

        def update_traces(_mob):
            curr_it = int(np.clip(step_tracker.get_value(), 2, self.engine.nt - 1))
            top_y = tr_center[1] + ph / 2 - 0.32
            usable_h = ph - 0.40
            for r in range(self.engine.n_rec):
                tx = tr_center[0] - pw / 2 + (r + 1) * col_spacing
                its = np.arange(0, curr_it, 2)
                if len(its) > 1:
                    ys = top_y - (its / (self.engine.nt - 1)) * usable_h
                    xs = tx + np.clip(self.engine.traces[r, its] * 0.36, -col_spacing * 0.82, col_spacing * 0.82)
                    trace_curves[r].set_points_as_corners(np.column_stack([xs, ys, np.zeros_like(xs)]))

        update_wf_img(wf_img)
        update_traces(trace_curves)

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.add(wf_img)
        self.play(
            Create(true_arch_overlay), Create(wf_frame), FadeIn(wf_hdr), FadeIn(wf_sub),
            FadeIn(geophones), FadeIn(src_star), FadeIn(refl_tag),
            Create(tr_frame), FadeIn(tr_hdr), FadeIn(tr_sub), Create(trace_baselines), FadeIn(trace_headers),
            run_time=1.0,
        )
        self.add(trace_curves)

        wf_img.add_updater(update_wf_img)
        trace_curves.add_updater(update_traces)
        self.play(step_tracker.animate.set_value(self.engine.nt - 1), run_time=5.0, rate_func=linear)
        wf_img.remove_updater(update_wf_img)
        trace_curves.remove_updater(update_traces)
        update_wf_img(wf_img)
        update_traces(trace_curves)

        note = self._fit_text(
            "Now we have the recorded anticline wiggles — to find WHERE they bounced, we rewind the wave movie (2D RTM)!",
            18, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.32, 0])
        self.play(FadeIn(note), run_time=0.8)
        self.wait(2.2)

    # -------------------------------------------------------------------------
    # ACT 3: How Migration Works — 2D Reverse Time Migration (RTM) with Wiggles!
    # -------------------------------------------------------------------------
    def act_3_reverse_time_migration(self):
        title = self._fit_text(
            "3. How Migration Works: Rewinding the Wave Movie (2D RTM)", 27, BLUE_B
        ).to_edge(UP, buff=0.18)
        subtitle = self._fit_text(
            "RTM Cross-Correlation:  I(x,z) = Sum_t [ Forward Shot S(x,z,t)  x  Rewound Echoes R(x,z,t) ]  ->  Wiggles form where both collide!",
            15, YELLOW_C, max_width=12.6,
        ).next_to(title, DOWN, buff=0.08)

        # 3 Synchronized 2D Subsurface Panels (exact isotropic aspect ratio 1.4776)
        pw, ph = 3.88, 2.62
        py = -0.78
        centers = [
            np.array([-4.48, py, 0.0]),
            np.array([0.0, py, 0.0]),
            np.array([4.48, py, 0.0]),
        ]
        headers = [
            ("1. Forward Shot S(x,z,t)", BLUE_B),
            ("2. Rewound Echoes R(x,z,t)", ORANGE),
            ("3. RTM Migrated Wiggles I(x,z)", TEAL_A),
        ]
        sub_notes = [
            "Shot wave propagated forward in smooth speed",
            "Recorded wiggles injected backward in time",
            "Anticline wiggles light up where S & R collide!",
        ]

        frames = VGroup()
        lbls = VGroup()

        for i in range(3):
            fill_op = 0.95 if i == 2 else 0.0
            fr = Rectangle(
                width=pw, height=ph,
                fill_color="#0e1420", fill_opacity=fill_op,
                stroke_color=headers[i][1], stroke_width=2.0,
            ).move_to(centers[i])
            hd = self._fit_text(headers[i][0], 15, headers[i][1], max_width=3.9).move_to(
                [centers[i][0], py + ph / 2 + 0.28, 0]
            )
            sb = self._fit_text(sub_notes[i], 12, GREY_B, max_width=3.9).move_to(
                [centers[i][0], py - ph / 2 - 0.20, 0]
            )
            frames.add(fr)
            lbls.add(hd, sb)

        # Source dot on Panel 1 + 10 Receiver triangles on Panel 2
        p1_src = Dot([centers[0][0], centers[0][1] + ph / 2 - 0.07, 0], radius=0.07, color=RED_B)
        rec_dots = VGroup()
        for rx_v in self.engine.rec_x_vis:
            gx = centers[1][0] - pw / 2 + (rx_v / (self.engine.nx - 1)) * pw
            gy = centers[1][1] + ph / 2 + 0.055
            tri = RegularPolygon(n=3, fill_color=YELLOW_C, fill_opacity=1.0, stroke_color=WHITE, stroke_width=1.0)
            tri.scale(0.068).rotate(PI).move_to([gx, gy, 0])
            rec_dots.add(tri)

        # Compact Mini-Gather ABOVE Center Panel showing Scene 2's 10 Recorded Anticline Wiggles Rewinding!
        mini_c = np.array([0.0, 1.88, 0.0])
        mini_w, mini_h = 3.88, 0.96
        mini_box = Rectangle(
            width=mini_w, height=mini_h,
            fill_color="#0e1420", fill_opacity=0.95,
            stroke_color=YELLOW_C, stroke_width=1.5,
        ).move_to(mini_c)
        mini_hdr = self._fit_text(
            "Scene 2 Recorded Wiggles (Rewinding Time Upward!)", 13, YELLOW_C, max_width=4.4
        ).next_to(mini_box, UP, buff=0.07)

        mini_baselines = VGroup()
        mini_wiggles = VGroup()
        m_spacing = mini_w / (self.engine.n_rec + 1)
        m_top = mini_c[1] + mini_h / 2 - 0.06
        m_usable_h = mini_h - 0.12
        its_all = np.arange(0, self.engine.nt, 2)
        ys_mini = m_top - (its_all / (self.engine.nt - 1)) * m_usable_h

        for r in range(self.engine.n_rec):
            tx = mini_c[0] - mini_w / 2 + (r + 1) * m_spacing
            mini_baselines.add(Line([tx, m_top, 0], [tx, m_top - m_usable_h, 0], color=GREY_D, stroke_width=0.7))
            xs_m = tx + np.clip(self.engine.traces[r, its_all] * 0.24, -m_spacing * 0.80, m_spacing * 0.80)
            mini_wiggles.add(
                VMobject(color=YELLOW_C, stroke_width=1.6, stroke_opacity=0.90).set_points_as_corners(
                    np.column_stack([xs_m, ys_mini, np.zeros_like(xs_m)])
                )
            )

        # Live Rewind Time Scan Bar inside mini-gather + feed arrows into Panel 2 receivers
        rewind_bar = Line(
            [mini_c[0] - mini_w / 2 + 0.04, m_top, 0],
            [mini_c[0] + mini_w / 2 - 0.04, m_top, 0],
            color=ORANGE, stroke_width=2.6,
        )
        feed_arrows = VGroup(
            Arrow([-0.85, mini_c[1] - mini_h / 2 - 0.02, 0], [-0.85, py + ph / 2 + 0.44, 0], buff=0.02, color=ORANGE, stroke_width=2.0, max_tip_length_to_length_ratio=0.35),
            Arrow([0.0, mini_c[1] - mini_h / 2 - 0.02, 0], [0.0, py + ph / 2 + 0.44, 0], buff=0.02, color=ORANGE, stroke_width=2.0, max_tip_length_to_length_ratio=0.35),
            Arrow([0.85, mini_c[1] - mini_h / 2 - 0.02, 0], [0.85, py + ph / 2 + 0.44, 0], buff=0.02, color=ORANGE, stroke_width=2.0, max_tip_length_to_length_ratio=0.35),
        )

        # Panel 3: Live 13-Trace 2D RTM Migrated Anticline Wiggle Section!
        t_lo_idx, t_hi_idx = 22, 226
        rtm_baselines, rtm_live_wiggles = self._build_wiggle_section_on_panel(
            self.engine.I_cum_wiggles[t_hi_idx], centers[2], pw, ph, color=TEAL_A, stroke_width=2.1, amp_scale=0.72
        )
        p3_border = Rectangle(width=pw, height=ph, fill_opacity=0.0, stroke_color=TEAL_A, stroke_width=2.0).move_to(
            centers[2]
        )

        # Operator symbols between the 3 panels
        op_mul = self._fit_text("x", 28, WHITE).move_to([-2.24, py, 0])
        op_eq = self._fit_text("=", 28, YELLOW_C).move_to([2.24, py, 0])

        vmax_s = float(np.percentile(np.abs(self.engine.S_hist[:, 10:, :]), 99.3))
        vmax_r = float(np.percentile(np.abs(self.engine.R_hist[:, 10:, :]), 99.3))

        img_s = ImageMobject(wavefield_to_rgb(self.engine.S_hist[t_hi_idx], vmax_s, self.engine.refl_mask, scale=3))
        img_s.width = pw
        img_s.height = ph
        img_s.move_to(centers[0])

        img_r = ImageMobject(wavefield_to_rgb(self.engine.R_hist[t_hi_idx], vmax_r, self.engine.refl_mask, scale=3))
        img_r.width = pw
        img_r.height = ph
        img_r.move_to(centers[1])

        t_tracker = ValueTracker(float(t_hi_idx))

        def update_img_s(mob):
            idx = int(np.clip(t_tracker.get_value(), t_lo_idx, t_hi_idx))
            mob.pixel_array[:, :, :3] = wavefield_to_rgb(
                self.engine.S_hist[idx], vmax_s, self.engine.refl_mask, scale=3
            )

        def update_img_r(mob):
            idx = int(np.clip(t_tracker.get_value(), t_lo_idx, t_hi_idx))
            mob.pixel_array[:, :, :3] = wavefield_to_rgb(
                self.engine.R_hist[idx], vmax_r, self.engine.refl_mask, scale=3
            )

        def update_rtm_vectors(_mob):
            idx = int(np.clip(t_tracker.get_value(), t_lo_idx, t_hi_idx))
            bar_y = m_top - (idx / (self.engine.nt - 1)) * m_usable_h
            rewind_bar.put_start_and_end_on(
                [mini_c[0] - mini_w / 2 + 0.04, bar_y, 0],
                [mini_c[0] + mini_w / 2 - 0.04, bar_y, 0],
            )
            cur_wig = self.engine.I_cum_wiggles[idx]
            for m in range(self.engine.n_wiggles):
                pts = self._wiggle_trace_points_on_panel(m, cur_wig[m], centers[2], pw, ph, amp_scale=0.72)
                rtm_live_wiggles[m].set_points_as_corners(pts)

        update_img_s(img_s)
        update_img_r(img_r)
        update_rtm_vectors(rtm_live_wiggles)

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.add(img_s, img_r)
        self.play(
            FadeIn(mini_box), FadeIn(mini_hdr), Create(mini_baselines), FadeIn(mini_wiggles),
            FadeIn(rewind_bar), FadeIn(feed_arrows),
            Create(frames), FadeIn(lbls), FadeIn(p1_src), FadeIn(rec_dots),
            Create(rtm_baselines), FadeIn(rtm_live_wiggles), FadeIn(p3_border),
            FadeIn(op_mul), FadeIn(op_eq),
            run_time=1.2,
        )

        img_s.add_updater(update_img_s)
        img_r.add_updater(update_img_r)
        rtm_live_wiggles.add_updater(update_rtm_vectors)
        self.play(t_tracker.animate.set_value(float(t_lo_idx)), run_time=5.8, rate_func=linear)
        img_s.remove_updater(update_img_s)
        img_r.remove_updater(update_img_r)
        rtm_live_wiggles.remove_updater(update_rtm_vectors)
        update_img_s(img_s)
        update_img_r(img_r)
        update_rtm_vectors(rtm_live_wiggles)

        # Overlay true anticline arch on Panel 3: single center shot focuses the crest wiggles cleanly!
        crest_curve = DashedVMobject(
            self._curve_on_panel(self.engine.x_vis, self.engine.z_refl_vis, centers[2], pw, ph, YELLOW_C, stroke_width=2.2),
            num_dashes=26,
        )
        bridge_note = self._fit_text(
            "1 center shot RTM focuses the dome crest wiggles — next, combine shots across the surface to focus the flanks!",
            17, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.42, 0])

        self.play(Create(crest_curve), FadeIn(bridge_note), run_time=1.2)
        self.wait(2.4)

    # -------------------------------------------------------------------------
    # ACT 4: The Payoff — Unmigrated Wiggles vs. Multi-Shot 2D RTM Wiggles
    # -------------------------------------------------------------------------
    def act_4_unmigrated_vs_migrated_payoff(self):
        title = self._fit_text(
            "4. The Payoff: Unmigrated Stack vs. Multi-Shot 2D RTM", 28, BLUE_B
        ).to_edge(UP, buff=0.20)
        subtitle = self._fit_text(
            "Combining multi-shot 2D RTM illuminates the full anticline and focuses all 13 wiggle traces into true position!",
            16, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.09)

        pw, ph = 5.32, 3.60
        py = -0.50
        left_c = np.array([-3.42, py, 0.0])
        right_c = np.array([3.42, py, 0.0])

        # Left Panel: BEFORE MIGRATION (13 Real 2D FD Exploding-Reflector Unmigrated Anticline Wiggles)
        left_bg = Rectangle(
            width=pw, height=ph, fill_color="#0e1420", fill_opacity=0.95,
            stroke_color=ORANGE, stroke_width=2.0,
        ).move_to(left_c)
        left_dome_hint = self._dome_fill_polygon(left_c, pw, ph, fill_opacity=0.22)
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
        left_sub = self._fit_text("Flank wiggles look too wide & too shallow!", 13, GREY_B, max_width=5.3).move_to(
            [left_c[0], py + ph / 2 + 0.34, 0]
        )

        # Right Panel: AFTER MIGRATION (Starts with 1-Shot RTM Wiggles -> Reveals Multi-Shot 2D RTM Wiggles!)
        right_bg = Rectangle(
            width=pw, height=ph, fill_color="#0e1420", fill_opacity=0.95,
            stroke_color=GREEN_B, stroke_width=2.0,
        ).move_to(right_c)
        right_dome_fill = self._dome_fill_polygon(right_c, pw, ph, fill_opacity=0.36)
        right_dome_fill.set_opacity(0.0)

        r_baselines, r_wiggles_1 = self._build_wiggle_section_on_panel(
            self.engine.wiggles_rtm_1, right_c, pw, ph, color=YELLOW_C, stroke_width=2.2, amp_scale=0.72
        )
        _, r_wiggles_multi = self._build_wiggle_section_on_panel(
            self.engine.wiggles_rtm_multi, right_c, pw, ph, color=TEAL_A, stroke_width=2.4, amp_scale=0.72
        )

        right_frame = Rectangle(width=pw, height=ph, fill_opacity=0.0, stroke_color=GREEN_B, stroke_width=2.0).move_to(
            right_c
        )
        right_hdr = self._fit_text("AFTER MIGRATION (2D RTM Wiggles)", 15, GREEN_B, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.62, 0]
        )
        right_sub_1 = self._fit_text("1 Center Shot RTM: Crest wiggles sharp, flanks dim", 13, YELLOW_C, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.34, 0]
        )
        right_sub_multi = self._fit_text("Multi-Shot 2D RTM: Full anticline focused in true place!", 13, GREEN_B, max_width=5.3).move_to(
            [right_c[0], py + ph / 2 + 0.34, 0]
        )

        # Visible surface shot position dots along top of Right Panel
        center_shot_dot = Dot([right_c[0], right_c[1] + ph / 2 + 0.06, 0], radius=0.068, color=RED_B)
        shot_dots = VGroup()
        for sx_v in self.engine.shot_xs_vis:
            if 0 <= sx_v <= self.engine.nx - 1:
                gx = right_c[0] - pw / 2 + (sx_v / (self.engine.nx - 1)) * pw
                gy = right_c[1] + ph / 2 + 0.06
                shot_dots.add(Dot([gx, gy, 0], radius=0.062, color=YELLOW_C))

        center_arrow = Arrow([-0.64, py, 0], [0.64, py, 0], buff=0.05, color=TEAL_A, stroke_width=3.5)
        arrow_lbl = self._fit_text("2D RTM", 14, TEAL_A).next_to(center_arrow, UP, buff=0.08)

        # True Anticline reference overlay on both panels (dashed Teal / Green)
        true_overlay_left = DashedVMobject(
            self._curve_on_panel(self.engine.x_vis, self.engine.z_refl_vis, left_c, pw, ph, TEAL_A, stroke_width=2.6),
            num_dashes=32,
        )
        true_overlay_right = DashedVMobject(
            self._curve_on_panel(self.engine.x_vis, self.engine.z_refl_vis, right_c, pw, ph, GREEN_B, stroke_width=2.6),
            num_dashes=32,
        )

        # Flank Drilling Comparison along Flank Trace 10 (x = +0.410: clear separation & clean rig room)
        drill_m = 10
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

        l_top = self._phys_to_screen(x_d, 0.0, left_c, pw, ph)
        l_stop = self._phys_to_screen(x_d, z_unmig_d, left_c, pw, ph)
        l_true = self._phys_to_screen(x_d, z_true_d, left_c, pw, ph)
        l_rig = make_mini_rig(l_top, RED_B)
        l_well_line = Line(l_top, l_stop, color=RED_B, stroke_width=3.0)
        l_miss_txt = self._fit_text("Misses Trap!", 13, RED_B)
        l_miss_bg = RoundedRectangle(
            width=l_miss_txt.width + 0.22, height=l_miss_txt.height + 0.14,
            corner_radius=0.06, fill_color="#121926", fill_opacity=0.94, stroke_color=RED_B, stroke_width=1.3,
        )
        l_miss_badge = VGroup(l_miss_bg, l_miss_txt).next_to(l_stop, LEFT, buff=0.14)
        l_err_arrow = DoubleArrow(l_stop, l_true, buff=0.02, color=YELLOW_C, stroke_width=2.2, tip_length=0.10)

        r_top = self._phys_to_screen(x_d, 0.0, right_c, pw, ph)
        r_hit = self._phys_to_screen(x_d, z_true_d, right_c, pw, ph)
        r_rig = make_mini_rig(r_top, GREEN_B)
        r_well_line = Line(r_top, r_hit, color=GREEN_B, stroke_width=3.0)
        r_hit_txt = self._fit_text("Exact Hit!", 13, GREEN_B)
        r_hit_bg = RoundedRectangle(
            width=r_hit_txt.width + 0.22, height=r_hit_txt.height + 0.14,
            corner_radius=0.06, fill_color="#121926", fill_opacity=0.94, stroke_color=GREEN_B, stroke_width=1.3,
        )
        r_hit_badge = VGroup(r_hit_bg, r_hit_txt).next_to(r_hit, LEFT, buff=0.14)

        left_cap = self._fit_text("Dashed Teal = True Rock (Orange wiggles shifted!)", 13, ORANGE, max_width=5.3).move_to(
            [left_c[0], py - ph / 2 - 0.26, 0]
        )
        right_cap = self._fit_text("2D RTM wiggle peaks lock straight onto True Rock!", 13, GREEN_B, max_width=5.3).move_to(
            [right_c[0], py - ph / 2 - 0.26, 0]
        )

        closing = self._fit_text(
            "Complete Pipeline: Well Tie & De-blur -> Velocity & NMO Stack -> 2D RTM Migration = True Trap Image!",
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
            LaggedStart(*(Create(w) for w in r_wiggles_1), lag_ratio=0.04),
            Create(right_frame), FadeIn(right_hdr), FadeIn(right_sub_1),
            FadeIn(center_shot_dot),
            run_time=1.5,
        )
        self.wait(0.9)

        # Light up the multi-shot surface array and transform 1-Shot RTM Wiggles -> Multi-Shot 2D RTM Wiggles!
        self.play(
            FadeOut(center_shot_dot),
            LaggedStart(*(FadeIn(d, scale=1.5) for d in shot_dots), lag_ratio=0.08),
            Transform(r_wiggles_1, r_wiggles_multi),
            right_dome_fill.animate.set_fill(opacity=0.36),
            ReplacementTransform(right_sub_1, right_sub_multi),
            run_time=1.9,
            rate_func=smooth,
        )

        # Overlay the true anticline boundary + flank drilling comparison on both wiggle sections
        l_stop_dot = Dot(l_stop, radius=0.078, color=RED_B)
        r_hit_dot = Dot(r_hit, radius=0.085, color=GREEN_B)

        self.play(
            left_dome_hint.animate.set_fill(opacity=0.22),
            Create(true_overlay_left),
            Create(true_overlay_right),
            FadeIn(left_cap),
            FadeIn(right_cap),
            FadeIn(l_rig),
            FadeIn(r_rig),
            run_time=1.2,
        )
        self.play(
            FadeOut(shot_dots),
            Create(l_well_line),
            Create(r_well_line),
            run_time=1.0,
        )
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
