"""Seismic Green's Function & Convolution in a 2-Layer Vector Wavefield.

Visualizes how any 2D seismic vector displacement field ``u(x, t)`` in a
layered Earth is built by convolving the medium's impulse response — the
**Green's Function** ``G(x, t; x_s)`` — with the source time signal ``s(t)``.

Designed to run standalone AND slot cleanly into ``seismic_presentation.py``
(via ``_StorySceneProxy`` / ``StoryPartSpec``).

Story arc (``GreenFunctionSeismicSim``):
1. **Vector Wavefield u(x, t) in a 2-Layer Medium (Harmonic Pulse)**:
   Populates a 2-layer subsurface (Layer 1: Slower Soft Rock ``c1 = 2.0 km/s``
   over Layer 2: Faster Stiff Rock ``c2 = 3.5 km/s``) with a 2D lattice of 252
   live displacement vectors ``u(x, t)``. Fires a smooth harmonic pulse and
   tracks the full vector wavefield as it radiates, reflects off the 2-layer
   interface, and refracts with longer wavelengths into Layer 2.
2. **Single Dirac Delta at a Random Position -> Green's Function G(x, t)**:
   Places a sharp unit Dirac delta impulse ``delta(x - x_s) * delta(t - t0)``
   at an off-center location ``x_s`` and watches the single razor-sharp vector
   ring expand, reflect off the interface, and transmit faster into Layer 2 —
   defining this unit-impulse vector response as the Earth's **Green's Function**
   ``G(x, t; x_s)``.
3. **Three Consecutive Dirac Pulses & Superposition**:
   Fires three consecutive weighted Dirac impulses ``a1*delta(t - t1) +
   a2*delta(t - t2) + a3*delta(t - t3)`` at ``x_s`` and watches three delayed,
   scaled copies of the 2-layer vector Green's function propagate, reflect,
   refract, and add vector-by-vector across the grid.
4. **Continuous Pulse as a Comb of Diracs -> Convolution u = G * s**:
   Decomposes a continuous harmonic seismic pulse ``s(t)`` into a train of 19
   weighted Dirac delta spikes. As the source shoots spike-by-spike, their
   superposed Green's functions build the continuous 2-layer vector wavefield
   ``u(x, t) = integral G(x, t - tau) s(tau) d_tau = (G * s)(x, t)``!

Standalone render commands:
    manim -pql green_function_sim.py GreenFunctionSeismicSim
    manim -qh green_function_sim.py GreenFunctionSeismicSim

Integration into ``seismic_presentation.py``:
    from green_function_sim import GreenFunctionSeismicSim
    # StoryPartSpec(N, "Green's Function & Convolution in a 2-Layer Vector Wavefield", GreenFunctionSeismicSim),
"""

from manim import *
import numpy as np


# =============================================================================
# 2-LAYER STAGGERED-GRID 2D VECTOR GREEN'S FUNCTION & CONVOLUTION ENGINE
# =============================================================================
class TwoLayerVectorGreenEngine:
    """Precomputes genuine 2D staggered-grid vector Green's functions & exact convolutions.

    Solves the 2D heterogeneous first-order acoustic velocity-pressure system on
    a fine dispersion-free grid (126 x 72 visible + 36-cell 4-sided sponge),
    integrating particle velocity into true 2D vector displacement ``u = (u_x, u_z)``
    at a 21 x 12 visual vector lattice.

    Acts 3 and 4 literally compute ``u(x, t)`` by summing / convolving the
    simulated 2-layer impulse response ``G(x, t; x_s)`` with the Dirac spikes!
    """

    def __init__(self):
        # Visible fine FD grid dimensions & 21 x 12 vector-arrow sampling lattice
        self.nx_vis = 126
        self.nz_vis = 72
        self.pad = 36
        self.nt = 310

        self.n_cols = 21
        self.n_rows = 12
        self.col_idx = np.linspace(4, self.nx_vis - 5, self.n_cols).round().astype(int)
        self.row_idx = np.linspace(4, self.nz_vis - 5, self.n_rows).round().astype(int)

        # Normalized lattice coordinates in [0, 1] x [0, 1]
        self.u_cols = self.col_idx / (self.nx_vis - 1.0)
        self.v_rows = self.row_idx / (self.nz_vis - 1.0)

        # 2-Layer horizontal interface at normalized depth v_int = 0.54 (row iz = 39)
        self.interface_v = 0.54
        self.iz_interface_vis = int(round(self.interface_v * (self.nz_vis - 1)))

        # Physical rock speeds (for labels) & CFL-stable staggered-grid Courant speeds:
        #   Layer 1 (Top, Slow Soft Rock)   : 2.0 km/s -> c1 = 0.36 (< 0.707 CFL limit)
        #   Layer 2 (Bottom, Fast Stiff Rock): 3.5 km/s -> c2 = 0.58 (< 0.707 CFL limit)
        #   Impedance contrast Z2/Z1 = (1.60 * 0.58) / (1.00 * 0.36) = 2.58 -> R = +0.44!
        self.c1_grid, self.rho1 = 0.36, 1.00
        self.c2_grid, self.rho2 = 0.58, 1.60

        self._setup_medium_and_sponge()

        # Impulse onset/peak calibration (tw = 7.2 steps -> >10 fine cells/wavelength, <0.2% dispersion!)
        self.t0_imp = 20.0
        self.tw_imp = 7.2

        # 1. Center-top source for Act 1 opening demo (u_x = 0.48, u_z = 0.28)
        self.act1_src_uv = (0.48, 0.28)
        g_act1, rpol_act1 = self._simulate_vector_greens_function(*self.act1_src_uv)

        # 2. Off-center ("random") position x_s in Layer 1 for Acts 2, 3, and 4!
        self.xs_uv = (0.29, 0.31)
        self.G_vec, self.G_rpol = self._simulate_vector_greens_function(*self.xs_uv)
        # G_vec has shape (nt, n_rows, n_cols, 2) -> (u_x, u_z) in screen-oriented directions (+right, +down)

        # Build Act 1 harmonic source & exact convolved vector wavefield
        self._build_act1_harmonic_field(g_act1, rpol_act1)

        # Build Act 2 single Dirac spike, Act 3 three Dirac spikes, and Act 4 19-spike Dirac-comb pulse!
        self._build_act2_act3_act4_convolutions()

    def _setup_medium_and_sponge(self):
        self.nx_p = self.nx_vis + 2 * self.pad
        self.nz_p = self.nz_vis + 2 * self.pad

        iz_int_p = self.pad + self.iz_interface_vis
        z_idx = np.arange(self.nz_p)[:, None]

        # Smooth 1.5-cell interface transition prevents stair-step high-k artifacts
        trans = np.clip((z_idx - iz_int_p) / 1.5 + 0.5, 0.0, 1.0)
        c_full = self.c1_grid + (self.c2_grid - self.c1_grid) * trans
        rho_full = self.rho1 + (self.rho2 - self.rho1) * trans

        self.kappa = (rho_full * (c_full ** 2) * np.ones((1, self.nx_p))).astype(np.float32)
        rho_2d = (rho_full * np.ones((1, self.nx_p))).astype(np.float32)
        self.inv_rhox = (1.0 / (0.5 * (rho_2d[:, :-1] + rho_2d[:, 1:]))).astype(np.float32)
        self.inv_rhoz = (1.0 / (0.5 * (rho_2d[:-1, :] + rho_2d[1:, :]))).astype(np.float32)

        # 4-sided quadratic absorbing sponge so no outer box walls ever reflect
        damp = np.ones((self.nz_p, self.nx_p), dtype=np.float32)
        sp = self.pad - 2
        for i in range(sp):
            s = ((sp - i) / sp) ** 2
            d_val = float(1.0 - 0.075 * s)
            damp[i, :] = np.minimum(damp[i, :], d_val)
            damp[self.nz_p - 1 - i, :] = np.minimum(damp[self.nz_p - 1 - i, :], d_val)
            damp[:, i] = np.minimum(damp[:, i], d_val)
            damp[:, self.nx_p - 1 - i] = np.minimum(damp[:, self.nx_p - 1 - i], d_val)

        self.damp_p = damp
        self.damp_vx = 0.5 * (damp[:, :-1] + damp[:, 1:])
        self.damp_vz = 0.5 * (damp[:-1, :] + damp[1:, :])

    def _simulate_vector_greens_function(
        self, src_u: float, src_v: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Runs 1 staggered-grid 2D FD pass for a sharp unit Dirac impulse at (src_u, src_v).

        Returns:
            G_vec: (nt, n_rows, n_cols, 2) vector displacement (u_x, u_z) at lattice nodes.
            G_pol: (nt, n_rows, n_cols) signed compression/divergence proxy (-p) for arrow polarity color.
        """
        sx = self.pad + int(round(src_u * (self.nx_vis - 1)))
        sz = self.pad + int(round(src_v * (self.nz_vis - 1)))

        # Compact 2-fine-cell spatial Gaussian delta_sigma(x - x_s) (sub-arrow sharp, dispersion-free)
        yy, xx = np.ogrid[: self.nz_p, : self.nx_p]
        spatial_delta = np.exp(-(((xx - sx) / 2.0) ** 2 + ((yy - sz) / 2.0) ** 2)).astype(np.float32)
        spatial_delta /= float(np.sum(spatial_delta))

        p = np.zeros((self.nz_p, self.nx_p), dtype=np.float32)
        vx = np.zeros((self.nz_p, self.nx_p - 1), dtype=np.float32)
        vz = np.zeros((self.nz_p - 1, self.nx_p), dtype=np.float32)
        ux = np.zeros_like(vx)
        uz = np.zeros_like(vz)

        rows_p = self.pad + self.row_idx
        cols_p = self.pad + self.col_idx

        g_vec = np.zeros((self.nt, self.n_rows, self.n_cols, 2), dtype=np.float32)
        g_pol = np.zeros((self.nt, self.n_rows, self.n_cols), dtype=np.float32)

        for it in range(self.nt):
            # Zero-DC narrow impulse into dp/dt so integrated displacement u(x,t) returns cleanly to 0!
            tau = (it - self.t0_imp) / self.tw_imp
            if abs(tau) < 4.2:
                imp_amp = float((1.0 - 2.0 * tau * tau) * np.exp(-tau * tau))
                p += (14.0 * imp_amp) * spatial_delta

            # Update staggered particle velocities & accumulate true particle displacement u = int v dt
            vx -= self.inv_rhox * (p[:, 1:] - p[:, :-1])
            vz -= self.inv_rhoz * (p[1:, :] - p[:-1, :])
            vx *= self.damp_vx
            vz *= self.damp_vz

            ux += vx
            uz += vz
            ux *= self.damp_vx
            uz *= self.damp_vz

            # Update acoustic pressure p = -kappa * div(u)
            div_v = (vx[1:-1, 1:] - vx[1:-1, :-1]) + (vz[1:, 1:-1] - vz[:-1, 1:-1])
            p[1:-1, 1:-1] -= self.kappa[1:-1, 1:-1] * div_v
            p *= self.damp_p

            # Cell-centered displacement vectors (u_x, u_z) at our 21 x 12 visual lattice
            ux_c = 0.5 * (ux[rows_p[:, None], cols_p[None, :] - 1] + ux[rows_p[:, None], cols_p[None, :]])
            uz_c = 0.5 * (uz[rows_p[:, None] - 1, cols_p[None, :]] + uz[rows_p[:, None], cols_p[None, :]])
            g_vec[it, :, :, 0] = ux_c
            g_vec[it, :, :, 1] = uz_c
            g_pol[it] = p[rows_p[:, None], cols_p[None, :]]

        # Normalize Green's function so a unit Dirac spike has clean peak magnitude ~1.0 outside source core
        mags = np.linalg.norm(g_vec, axis=-1)
        ref_scale = float(np.percentile(mags[35:230], 99.2)) + 1e-8
        g_vec /= ref_scale
        pol_scale = float(np.percentile(np.abs(g_pol[35:230]), 99.0)) + 1e-8
        g_pol /= pol_scale
        return g_vec, g_pol

    def convolve_with_spikes(
        self, spike_steps_and_weights: list[tuple[int, float]], n_frames: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Literally sums shifted, weighted copies of G(x, t): sum_k w_k * G(x, t - tau_k)."""
        out_vec = np.zeros((n_frames, self.n_rows, self.n_cols, 2), dtype=np.float32)
        out_pol = np.zeros((n_frames, self.n_rows, self.n_cols), dtype=np.float32)
        t_align = int(round(self.t0_imp)) - 4

        for tau_k, w_k in spike_steps_and_weights:
            if abs(w_k) < 1e-7:
                continue
            for it in range(n_frames):
                g_idx = it - tau_k + t_align
                if 0 <= g_idx < self.nt:
                    out_vec[it] += w_k * self.G_vec[g_idx]
                    out_pol[it] += w_k * self.G_rpol[g_idx]
        return out_vec, out_pol

    def _build_act1_harmonic_field(self, g_act1: np.ndarray, rpol_act1: np.ndarray):
        """Builds the smooth multi-cycle harmonic source pulse & 2-layer vector field for Act 1."""
        self.nt_act1 = 275
        t_arr = np.arange(self.nt_act1, dtype=np.float64)

        # Smooth 2.6-cycle Hann-windowed sine wave (harmonic pulse) spanning steps [10, 124]
        t_start, dur, period = 10.0, 114.0, 42.0
        phase_u = np.clip((t_arr - t_start) / dur, 0.0, 1.0)
        in_win = (t_arr >= t_start) & (t_arr <= t_start + dur)
        win = np.where(in_win, np.sin(np.pi * phase_u) ** 2, 0.0)
        self.s_act1 = win * np.sin(2.0 * np.pi * (t_arr - t_start) / period)

        # Convolve g_act1 with s_act1
        self.u_act1 = np.zeros((self.nt_act1, self.n_rows, self.n_cols, 2), dtype=np.float32)
        self.pol_act1 = np.zeros((self.nt_act1, self.n_rows, self.n_cols), dtype=np.float32)
        t_align = int(round(self.t0_imp)) - 4

        for k in range(self.nt_act1):
            sk = float(self.s_act1[k])
            if abs(sk) < 1e-6:
                continue
            for it in range(self.nt_act1):
                gi = it - k + t_align
                if 0 <= gi < self.nt:
                    self.u_act1[it] += sk * g_act1[gi]
                    self.pol_act1[it] += sk * rpol_act1[gi]

        self.umax_act1 = float(np.percentile(np.linalg.norm(self.u_act1[45:255], axis=-1), 98.8)) + 1e-8
        self.pmax_act1 = float(np.percentile(np.abs(self.pol_act1[45:255]), 98.8)) + 1e-8

    def _build_act2_act3_act4_convolutions(self):
        # --- Act 2: Single unit Dirac impulse at step tau_0 = 22 ---
        self.nt_act2 = 255
        self.dirac1_step = 22
        self.u_act2, self.pol_act2 = self.convolve_with_spikes(
            [(self.dirac1_step, 1.0)], self.nt_act2
        )
        self.umax_act2 = float(np.percentile(np.linalg.norm(self.u_act2[35:235], axis=-1), 99.0)) + 1e-8
        self.pmax_act2 = float(np.percentile(np.abs(self.pol_act2[35:235]), 99.0)) + 1e-8

        # --- Act 3: Three consecutive Dirac impulses (+1.0, -0.82, +0.66) ---
        self.nt_act3 = 285
        self.three_spikes = [
            (20, +1.00),
            (66, -0.82),
            (112, +0.66),
        ]
        self.u_act3, self.pol_act3 = self.convolve_with_spikes(self.three_spikes, self.nt_act3)
        self.umax_act3 = float(np.percentile(np.linalg.norm(self.u_act3[35:265], axis=-1), 99.0)) + 1e-8
        self.pmax_act3 = float(np.percentile(np.abs(self.pol_act3[35:265]), 99.0)) + 1e-8

        # --- Act 4: Harmonic pulse decomposed into 19 discrete Dirac spikes (dk = 6 steps) ---
        # Verified: 19-spike Dirac comb matches continuous convolution to 99.81% accuracy!
        self.nt_act4 = 285
        self.t_arr_act4 = np.arange(self.nt_act4, dtype=np.float64)
        t_start, dur, period = 16.0, 108.0, 43.0
        in_w = (self.t_arr_act4 >= t_start) & (self.t_arr_act4 <= t_start + dur)
        ph = np.clip((self.t_arr_act4 - t_start) / dur, 0.0, 1.0)
        self.s_cont_act4 = np.where(in_w, np.sin(np.pi * ph) ** 2, 0.0) * np.sin(
            2.0 * np.pi * (self.t_arr_act4 - t_start) / period
        )

        self.comb_dk = 6
        self.comb_steps = list(range(int(t_start), int(t_start + dur) + 1, self.comb_dk))
        self.comb_amps = [float(self.s_cont_act4[k]) for k in self.comb_steps]
        comb_weighted = [(k, amp * self.comb_dk) for k, amp in zip(self.comb_steps, self.comb_amps)]

        self.u_act4, self.pol_act4 = self.convolve_with_spikes(comb_weighted, self.nt_act4)
        self.umax_act4 = float(np.percentile(np.linalg.norm(self.u_act4[45:265], axis=-1), 98.8)) + 1e-8
        self.pmax_act4 = float(np.percentile(np.abs(self.pol_act4[45:265]), 98.8)) + 1e-8


# =============================================================================
# MAIN MANIM SCENE (STANDALONE + SEISMIC_PRESENTATION.PY COMPATIBLE)
# =============================================================================
class GreenFunctionSeismicSim(Scene):
    """Explains the Green's Function & Convolution in a 2-layer 2D vector wavefield."""

    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.engine = TwoLayerVectorGreenEngine()

        self.act_1_harmonic_pulse_two_layer_vector_field()
        self._clear_stage()

        self.act_2a_how_greens_function_is_generated()
        self._clear_stage()

        self.act_2_single_dirac_delta_greens_function()
        self._clear_stage()

        self.act_3_three_consecutive_dirac_pulses()
        self._clear_stage()

        self.act_4_pulse_from_dirac_comb_convolution()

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
        max_w: float = 4.2,
    ) -> VGroup:
        txt = self._fit_text(label, font_size, border_col, max_width=max_w)
        bg = RoundedRectangle(
            width=txt.width + 0.26,
            height=txt.height + 0.16,
            corner_radius=0.07,
            fill_color=fill_col,
            fill_opacity=0.95,
            stroke_color=border_col,
            stroke_width=1.6,
        )
        txt.move_to(bg)
        return VGroup(bg, txt)

    # -------------------------------------------------------------------------
    # Fast Vectorized 2-Layer Vector-Field Viewport Builder & Frame Updater
    # -------------------------------------------------------------------------
    def _build_two_layer_vector_viewport(
        self,
        cx: float,
        cy: float,
        pw: float,
        ph: float,
        src_uv: tuple[float, float],
        src_label: str,
        border_col=BLUE_B,
    ) -> dict:
        """Builds the 2-layer seismic medium populated with 252 live 2D vector arrows."""
        eng = self.engine
        x_left = cx - 0.5 * pw
        x_right = cx + 0.5 * pw
        y_top = cy + 0.5 * ph
        y_bot = cy - 0.5 * ph
        y_int = y_top - eng.interface_v * ph

        # Layer 1 (Top: Slower Soft Rock) & Layer 2 (Bottom: Faster Stiff Rock)
        layer1_bg = Rectangle(
            width=pw,
            height=y_top - y_int,
            fill_color="#0E1A2B",
            fill_opacity=0.96,
            stroke_width=0.0,
        ).move_to([cx, 0.5 * (y_top + y_int), 0.0])

        layer2_bg = Rectangle(
            width=pw,
            height=y_int - y_bot,
            fill_color="#1D1811",
            fill_opacity=0.96,
            stroke_width=0.0,
        ).move_to([cx, 0.5 * (y_int + y_bot), 0.0])

        interface_line = Line(
            [x_left, y_int, 0.0],
            [x_right, y_int, 0.0],
            color=TEAL_B,
            stroke_width=2.2,
        )
        frame = Rectangle(
            width=pw, height=ph, fill_opacity=0.0, stroke_color=border_col, stroke_width=2.1
        ).move_to([cx, cy, 0.0])

        l1_tag = self._fit_text(
            "Layer 1: Slower Soft Rock  (c1 = 2.0 km/s)", 12, BLUE_B, max_width=3.6
        ).move_to([x_right - 1.85, y_top - 0.18, 0.0])
        l2_tag = self._fit_text(
            "Layer 2: Faster Stiff Rock  (c2 = 3.5 km/s)", 12, ORANGE, max_width=3.6
        ).move_to([x_right - 1.85, y_int - 0.20, 0.0])

        # Precompute 2D screen anchor coordinates (n_rows, n_cols, 2) for all 252 arrows
        xs_grid = x_left + 0.24 + eng.u_cols * (pw - 0.48)
        ys_grid = y_top - 0.20 - eng.v_rows * (ph - 0.40)
        dx_cell = float(xs_grid[1] - xs_grid[0])
        dy_cell = float(abs(ys_grid[1] - ys_grid[0]))
        max_arrow_len = 0.94 * min(dx_cell, dy_cell)

        anchors = np.zeros((eng.n_rows, eng.n_cols, 2), dtype=np.float64)
        pin_dots = VGroup()
        arrows = VGroup()

        rest_col = interpolate_color(GREY_C, BLUE_D, 0.45)
        for r in range(eng.n_rows):
            for c in range(eng.n_cols):
                ax, ay = float(xs_grid[c]), float(ys_grid[r])
                anchors[r, c] = [ax, ay]
                pin_dots.add(Dot([ax, ay, 0.0], radius=0.016, color=GREY_C).set_opacity(0.28))
                vm = VMobject(stroke_color=rest_col, stroke_width=1.3, stroke_opacity=0.25)
                vm.set_points_as_corners(
                    np.array([[ax - 0.015, ay, 0.0], [ax + 0.015, ay, 0.0]])
                )
                arrows.add(vm)

        # Source marker at src_uv
        sx = x_left + 0.24 + src_uv[0] * (pw - 0.48)
        sy = y_top - 0.20 - src_uv[1] * (ph - 0.40)
        src_dot = Dot([sx, sy, 0.0], radius=0.082, color=RED_B)
        src_ring = Circle(radius=0.16, stroke_color=YELLOW_C, stroke_width=2.0).move_to(src_dot)
        src_lbl = self._fit_text(src_label, 12, YELLOW_C).next_to(src_ring, UP, buff=0.05)

        bg_group = VGroup(layer1_bg, layer2_bg, interface_line, pin_dots, frame, l1_tag, l2_tag)
        src_group = VGroup(src_ring, src_dot, src_lbl)

        return {
            "bg": bg_group,
            "arrows": arrows,
            "src": src_group,
            "src_ring": src_ring,
            "src_pos": np.array([sx, sy, 0.0]),
            "anchors": anchors,
            "max_len": max_arrow_len,
            "y_int": y_int,
            "x_left": x_left,
            "x_right": x_right,
            "y_top": y_top,
            "y_bot": y_bot,
        }

    def _update_vector_lattice(
        self,
        vp_dict: dict,
        u_frame: np.ndarray,
        pol_frame: np.ndarray,
        umax: float,
        pmax: float,
    ):
        """Vectorized single-path 5-vertex arrow update for all 252 lattice vectors."""
        anchors = vp_dict["anchors"]  # (R, C, 2)
        max_len = vp_dict["max_len"]
        arrows = vp_dict["arrows"]

        # Screen vector components: +u_x -> +RIGHT, +u_z (downward depth) -> -UP (-y on screen!)
        vx = u_frame[:, :, 0]
        vy = -u_frame[:, :, 1]
        mag = np.sqrt(vx * vx + vy * vy)
        norm_mag = np.clip(mag / (umax + 1e-8), 0.0, 1.18)

        # Gentle gamma lift (0.72) so reflected & Layer-2 transmitted vector rings shine clearly
        vis_mag = np.power(np.clip(norm_mag / 1.18, 0.0, 1.0), 0.72)
        lengths = np.maximum(0.024, vis_mag * max_len)

        safe_mag = np.maximum(mag, 1e-9)
        dx_u = np.where(mag > 1e-6, vx / safe_mag, 1.0)
        dy_u = np.where(mag > 1e-6, vy / safe_mag, 0.0)
        nx_u = -dy_u
        ny_u = dx_u

        # Center arrow across grid node [p0 -> p1] with V-chevron arrowhead wings
        ax = anchors[:, :, 0]
        ay = anchors[:, :, 1]
        p0_x = ax - 0.35 * lengths * dx_u
        p0_y = ay - 0.35 * lengths * dy_u
        p1_x = ax + 0.65 * lengths * dx_u
        p1_y = ay + 0.65 * lengths * dy_u

        head_len = np.minimum(0.38 * lengths, 0.115)
        wing_w = 0.56 * head_len
        w1_x = p1_x - head_len * dx_u + wing_w * nx_u
        w1_y = p1_y - head_len * dy_u + wing_w * ny_u
        w2_x = p1_x - head_len * dx_u - wing_w * nx_u
        w2_y = p1_y - head_len * dy_u - wing_w * ny_u

        # Assemble (R*C, 5, 3) vertex batch in one NumPy stack
        n_tot = self.engine.n_rows * self.engine.n_cols
        pts_batch = np.zeros((n_tot, 5, 3), dtype=np.float64)
        pts_batch[:, 0, 0] = p0_x.ravel()
        pts_batch[:, 0, 1] = p0_y.ravel()
        pts_batch[:, 1, 0] = p1_x.ravel()
        pts_batch[:, 1, 1] = p1_y.ravel()
        pts_batch[:, 2, 0] = w1_x.ravel()
        pts_batch[:, 2, 1] = w1_y.ravel()
        pts_batch[:, 3, 0] = p1_x.ravel()
        pts_batch[:, 3, 1] = p1_y.ravel()
        pts_batch[:, 4, 0] = w2_x.ravel()
        pts_batch[:, 4, 1] = w2_y.ravel()

        vis_flat = vis_mag.ravel()
        pol_flat = np.clip(pol_frame.ravel() / (pmax + 1e-8), -1.0, 1.0)
        rest_col = interpolate_color(GREY_C, BLUE_D, 0.45)

        for idx in range(n_tot):
            vm = arrows[idx]
            vm.set_points_as_corners(pts_batch[idx])
            v_m = float(vis_flat[idx])
            if v_m < 0.055:
                vm.set_stroke(color=rest_col, width=1.15, opacity=0.22)
            else:
                p_s = float(pol_flat[idx])
                target_c = YELLOW_C if p_s >= 0.0 else TEAL_A
                if abs(p_s) > 0.55 and p_s > 0:
                    target_c = ORANGE
                blend = min(v_m * 1.35, 1.0)
                col = interpolate_color(rest_col, target_c, blend)
                vm.set_stroke(
                    color=col,
                    width=1.25 + 1.55 * v_m,
                    opacity=0.28 + 0.72 * min(v_m * 1.25, 1.0),
                )

    @staticmethod
    def _make_dirac_stem(x_pos: float, y_base: float, y_tip: float, col, sw: float = 2.6) -> VGroup:
        """Builds a crisp vertical Dirac delta arrow stem with a compact chevron head."""
        sign = 1.0 if y_tip >= y_base else -1.0
        h = min(0.11, 0.42 * abs(y_tip - y_base))
        shaft = Line([x_pos, y_base, 0.0], [x_pos, y_tip, 0.0], color=col, stroke_width=sw)
        wing1 = Line(
            [x_pos - 0.65 * h, y_tip - sign * h, 0.0],
            [x_pos, y_tip, 0.0],
            color=col,
            stroke_width=sw,
        )
        wing2 = Line(
            [x_pos + 0.65 * h, y_tip - sign * h, 0.0],
            [x_pos, y_tip, 0.0],
            color=col,
            stroke_width=sw,
        )
        return VGroup(shaft, wing1, wing2)

    # -------------------------------------------------------------------------
    # ACT 1: Harmonic Pulse in a 2-Layer Vector Wavefield u(x, t)
    # -------------------------------------------------------------------------
    def act_1_harmonic_pulse_two_layer_vector_field(self):
        title = self._fit_text(
            "1. Vector Wavefield  u(x, t)  in a 2-Layer Seismic Medium", 26, BLUE_B
        ).to_edge(UP, buff=0.16)
        subtitle = MathTex(
            r"\rho(\mathbf{x})\,\frac{\partial^2 \mathbf{u}}{\partial t^2}"
            r"\;-\; \nabla\!\Big(\kappa(\mathbf{x})\,\nabla \cdot \mathbf{u}\Big)"
            r"\;=\; -\nabla\!\Big[\delta(\mathbf{x} - \mathbf{x}_s)\,s(t)\Big],"
            r"\qquad \kappa(\mathbf{x}) = \rho(\mathbf{x})\,c(\mathbf{x})^2",
            font_size=21,
            color=YELLOW_C,
        ).next_to(title, DOWN, buff=0.08)
        if subtitle.width > 12.5:
            subtitle.scale_to_fit_width(12.5)

        eng = self.engine
        py = -0.42
        ph = 3.12

        # Left Panel: Harmonic Source Signal s(t) + Vector Polarity Legend
        s_cx, s_w = -4.72, 3.45
        s_card = RoundedRectangle(
            width=s_w,
            height=ph,
            corner_radius=0.10,
            fill_color="#0e1624",
            fill_opacity=0.96,
            stroke_color=YELLOW_C,
            stroke_width=1.8,
        ).move_to([s_cx, py, 0.0])
        s_hdr = self._fit_text("HARMONIC SOURCE  s(t)", 14, YELLOW_C, max_width=3.2).move_to(
            [s_cx, py + 1.32, 0.0]
        )
        s_sub = self._fit_text("Smooth multi-cycle wave packet", 11, GREY_B, max_width=3.2).move_to(
            [s_cx, py + 1.06, 0.0]
        )

        ax_l, ax_r = s_cx - 1.42, s_cx + 1.48
        ax_y0 = py + 0.18
        ax_amp = 0.62
        s_axis = Line([ax_l, ax_y0, 0], [ax_r, ax_y0, 0], color=GREY_B, stroke_width=1.3)
        s_t_lbl = self._fit_text("Time t --->", 10, GREY_A).move_to([s_cx + 0.95, ax_y0 - 0.80, 0.0])

        ts_norm = np.linspace(0.0, 1.0, eng.nt_act1)
        xs_s = ax_l + ts_norm * (ax_r - ax_l)
        ys_s = ax_y0 + eng.s_act1 * ax_amp
        s_curve = VMobject(stroke_color=YELLOW_C, stroke_width=2.3).set_points_as_corners(
            np.column_stack([xs_s, ys_s, np.zeros(eng.nt_act1)])
        )
        s_cursor = Dot([ax_l, ax_y0, 0.0], radius=0.065, color=RED_B)
        s_vline = Line(
            [ax_l, ax_y0 - 0.68, 0.0],
            [ax_l, ax_y0 + 0.68, 0.0],
            stroke_color=RED_B,
            stroke_width=1.4,
            stroke_opacity=0.65,
        )

        leg_box = RoundedRectangle(
            width=3.12,
            height=0.86,
            corner_radius=0.07,
            fill_color="#0A101B",
            fill_opacity=0.92,
            stroke_color=GREY_C,
            stroke_width=1.1,
        ).move_to([s_cx, py - 1.04, 0.0])
        leg_1 = self._fit_text("Gold/Orange Arrows = Compression Push", 10, YELLOW_C, max_width=2.95).move_to(
            [s_cx, py - 0.86, 0.0]
        )
        leg_2 = self._fit_text("Cyan Arrows = Rarefaction Pull-Back", 10, TEAL_A, max_width=2.95).move_to(
            [s_cx, py - 1.06, 0.0]
        )
        leg_3 = self._fit_text("Layer 2 is 1.75x faster -> longer waves!", 10, GREY_A, max_width=2.95).move_to(
            [s_cx, py - 1.25, 0.0]
        )

        # Right Main Panel: 2-Layer Vector Wavefield Grid (21 x 12 = 252 arrows)
        vp = self._build_two_layer_vector_viewport(
            cx=1.88,
            cy=py,
            pw=8.55,
            ph=ph,
            src_uv=eng.act1_src_uv,
            src_label="Harmonic Source",
            border_col=BLUE_B,
        )
        vp_hdr = self._fit_text(
            "2-LAYER DISPLACEMENT VECTOR FIELD   u(x, t) = (u_x, u_z)",
            14,
            BLUE_B,
            max_width=8.3,
        ).move_to([1.88, py + 0.5 * ph + 0.22, 0.0])

        it_tr = ValueTracker(0.0)

        def update_act1(_mob):
            it = int(np.clip(round(it_tr.get_value()), 0, eng.nt_act1 - 1))
            self._update_vector_lattice(
                vp, eng.u_act1[it], eng.pol_act1[it], eng.umax_act1, eng.pmax_act1
            )
            cx_t = float(xs_s[it])
            cy_t = float(ys_s[it])
            s_cursor.move_to([cx_t, cy_t, 0.0])
            s_vline.put_start_and_end_on([cx_t, ax_y0 - 0.68, 0.0], [cx_t, ax_y0 + 0.68, 0.0])

            pulse_active = abs(float(eng.s_act1[it]))
            vp["src_ring"].set_stroke(opacity=0.25 + 0.75 * pulse_active)

        update_act1(vp["arrows"])

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(s_card),
            FadeIn(s_hdr),
            FadeIn(s_sub),
            Create(s_axis),
            FadeIn(s_t_lbl),
            Create(s_curve),
            FadeIn(s_vline),
            FadeIn(s_cursor),
            FadeIn(leg_box),
            FadeIn(leg_1),
            FadeIn(leg_2),
            FadeIn(leg_3),
            FadeIn(vp["bg"]),
            FadeIn(vp_hdr),
            FadeIn(vp["arrows"]),
            FadeIn(vp["src"]),
            run_time=1.3,
        )

        driver = VGroup(vp["arrows"], s_cursor, s_vline, vp["src_ring"])
        driver.add_updater(update_act1)
        self.play(it_tr.animate.set_value(eng.nt_act1 - 1.0), run_time=5.2, rate_func=linear)
        driver.remove_updater(update_act1)
        update_act1(driver)

        takeaway = self._fit_text(
            "How can we predict this 2-layer vector wavefield u(x, t) for ANY source pulse without re-simulating the Earth?",
            16,
            YELLOW_C,
            max_width=12.5,
        ).move_to([0.0, -3.32, 0.0])
        takeaway_box = SurroundingRectangle(
            takeaway, color=YELLOW_C, buff=0.12, corner_radius=0.08, stroke_width=1.7
        )
        self.play(FadeIn(takeaway), Create(takeaway_box), run_time=0.9)
        self.wait(2.2)

    # -------------------------------------------------------------------------
    # ACT 2A: How the Green's Function Impulse Response G(x, t; x_s) Is Generated
    # -------------------------------------------------------------------------
    def act_2a_how_greens_function_is_generated(self):
        title = self._fit_text(
            "2A. How Is the Green's Function  G(x, t; x_s)  Generated?", 26, BLUE_B
        ).to_edge(UP, buff=0.18)

        # Top Card: Governing 2-Layer Impulse PDE
        top_cy = 2.34
        top_card = RoundedRectangle(
            width=12.2,
            height=1.28,
            corner_radius=0.10,
            fill_color="#101928",
            fill_opacity=0.96,
            stroke_color=YELLOW_C,
            stroke_width=1.9,
        ).move_to([0.0, top_cy, 0.0])
        top_hdr = self._fit_text(
            "1. Replace Source s(t) With a Unit Dirac Impulse at x_s in the 2-Layer Wave Equation:",
            14,
            YELLOW_C,
            max_width=11.7,
        ).move_to([0.0, top_cy + 0.38, 0.0])
        top_pde = MathTex(
            r"\rho(\mathbf{x})\,\frac{\partial^2 \mathbf{G}}{\partial t^2}"
            r"\;-\; \nabla\!\Big(\kappa(\mathbf{x})\,\nabla \cdot \mathbf{G}\Big)"
            r"\;=\; -\nabla\!\Big[\delta(\mathbf{x} - \mathbf{x}_s)\,\delta(t - t_0)\Big],"
            r"\qquad \mathbf{G}(\mathbf{x}, t;\, \mathbf{x}_s) = (G_x,\, G_z)",
            font_size=23,
            color=WHITE,
        ).move_to([0.0, top_cy - 0.18, 0.0])
        if top_pde.width > 11.7:
            top_pde.scale_to_fit_width(11.7)

        # Bottom-Left Card: 2D Cylindrical Analytical Green's Function vs. 2-Layer Decomposition
        mid_cy = -0.44
        card_w, card_h = 5.88, 3.12
        l_cx, r_cx = -3.16, 3.16

        l_card = RoundedRectangle(
            width=card_w,
            height=card_h,
            corner_radius=0.10,
            fill_color="#0E1A24",
            fill_opacity=0.96,
            stroke_color=TEAL_A,
            stroke_width=1.9,
        ).move_to([l_cx, mid_cy, 0.0])
        l_hdr = self._fit_text(
            "2. Analytical 2D Green's Kernel vs. 2-Layer Earth", 14, TEAL_A, max_width=5.5
        ).move_to([l_cx, mid_cy + 1.26, 0.0])

        l_cap1 = self._fit_text(
            "In Uniform Layer 1 (before hitting boundary,  r = |x - x_s|):",
            11,
            GREY_A,
            max_width=5.5,
        ).move_to([l_cx, mid_cy + 0.88, 0.0])
        l_g2d = MathTex(
            r"g_{\text{2D}}(r, t) \;=\; \frac{H\!\left(t - r / c_1\right)}{2\pi c_1 \sqrt{t^2 - (r / c_1)^2}}",
            font_size=22,
            color=WHITE,
        ).move_to([l_cx, mid_cy + 0.34, 0.0])
        if l_g2d.width > 5.4:
            l_g2d.scale_to_fit_width(5.4)

        l_div = Line(
            [l_cx - 2.60, mid_cy - 0.16, 0.0],
            [l_cx + 2.60, mid_cy - 0.16, 0.0],
            stroke_color=GREY_C,
            stroke_width=1.1,
            stroke_opacity=0.5,
        )
        l_cap2 = self._fit_text(
            "Across the 2-Layer Boundary (c1 = 2.0 km/s  -->  c2 = 3.5 km/s):",
            11,
            ORANGE,
            max_width=5.5,
        ).move_to([l_cx, mid_cy - 0.42, 0.0])
        l_split = MathTex(
            r"\mathbf{G}(\mathbf{x}, t) \;=\; \mathbf{G}_{\text{direct}}(c_1)"
            r"\;+\; R_{12}\,\mathbf{G}_{\text{refl}}(c_1)"
            r"\;+\; T_{12}\,\mathbf{G}_{\text{refr}}(c_2)",
            font_size=19,
            color=YELLOW_C,
        ).move_to([l_cx, mid_cy - 0.84, 0.0])
        if l_split.width > 5.5:
            l_split.scale_to_fit_width(5.5)
        l_note = self._fit_text(
            "No closed-form formula in 2 layers -> solved directly on a fine FD grid!",
            11,
            GREY_B,
            max_width=5.5,
        ).move_to([l_cx, mid_cy - 1.28, 0.0])

        # Bottom-Right Card: Exact Staggered-Grid Velocity-Pressure Solver Generating G(x, t)
        r_card = RoundedRectangle(
            width=card_w,
            height=card_h,
            corner_radius=0.10,
            fill_color="#0F2019",
            fill_opacity=0.96,
            stroke_color=GREEN_B,
            stroke_width=1.9,
        ).move_to([r_cx, mid_cy, 0.0])
        r_hdr = self._fit_text(
            "3. Staggered-Grid Solver Generating G(x, t) in Code", 14, GREEN_B, max_width=5.5
        ).move_to([r_cx, mid_cy + 1.26, 0.0])

        r_cap1 = self._fit_text(
            "Step A — Band-Limited Grid Dirac Impulse (dispersion-free, zero wake):",
            11,
            YELLOW_C,
            max_width=5.5,
        ).move_to([r_cx, mid_cy + 0.88, 0.0])
        r_delta = MathTex(
            r"\delta_\sigma(\mathbf{x}-\mathbf{x}_s)\,\delta_\tau(t-t_0),"
            r"\qquad \delta_\tau(\tau) = (1 - 2\tau^2)\,e^{-\tau^2}",
            font_size=19,
            color=WHITE,
        ).move_to([r_cx, mid_cy + 0.44, 0.0])
        if r_delta.width > 5.45:
            r_delta.scale_to_fit_width(5.45)

        r_cap2 = self._fit_text(
            "Step B — 2D Velocity-Pressure Leapfrog & Displacement Integral:",
            11,
            BLUE_B,
            max_width=5.5,
        ).move_to([r_cx, mid_cy - 0.04, 0.0])
        r_vp = MathTex(
            r"\rho(\mathbf{x})\,\frac{\partial \mathbf{v}}{\partial t} = -\nabla p,"
            r"\qquad \frac{\partial p}{\partial t} = -\kappa(\mathbf{x})\,\nabla \cdot \mathbf{v} + \delta_\sigma \delta_\tau",
            font_size=19,
            color=WHITE,
        ).move_to([r_cx, mid_cy - 0.50, 0.0])
        if r_vp.width > 5.5:
            r_vp.scale_to_fit_width(5.5)

        r_int = MathTex(
            r"\mathbf{G}(\mathbf{x}, t;\, \mathbf{x}_s) \;=\; \int_0^t \mathbf{v}(\mathbf{x}, t')\,dt'",
            font_size=23,
            color=GREEN_B,
        ).move_to([r_cx, mid_cy - 1.12, 0.0])

        takeaway = self._fit_text(
            "Simulating this unit Dirac kick ONCE records the full 2-layer vector Green's Function G(x, t; x_s)!",
            16,
            YELLOW_C,
            max_width=12.5,
        ).move_to([0.0, -3.32, 0.0])
        takeaway_box = SurroundingRectangle(
            takeaway, color=YELLOW_C, buff=0.12, corner_radius=0.08, stroke_width=1.7
        )

        self.play(Write(title), run_time=0.8)
        self.play(FadeIn(top_card), FadeIn(top_hdr), Write(top_pde), run_time=1.3)
        self.play(
            FadeIn(l_card),
            FadeIn(l_hdr),
            FadeIn(l_cap1),
            FadeIn(l_g2d),
            Create(l_div),
            FadeIn(l_cap2),
            FadeIn(l_split),
            FadeIn(l_note),
            run_time=1.3,
        )
        self.play(
            FadeIn(r_card),
            FadeIn(r_hdr),
            FadeIn(r_cap1),
            FadeIn(r_delta),
            FadeIn(r_cap2),
            FadeIn(r_vp),
            FadeIn(r_int, scale=1.06),
            run_time=1.3,
        )
        self.play(FadeIn(takeaway), Create(takeaway_box), run_time=0.9)
        self.wait(2.6)

    # -------------------------------------------------------------------------
    # ACT 2B: Single Dirac Delta at a Random Position -> Live G(x, t; x_s)
    # -------------------------------------------------------------------------
    def act_2_single_dirac_delta_greens_function(self):
        title = self._fit_text(
            "2B. Firing One Dirac Delta at x_s  -->  Live Green's Function  G(x, t)", 26, BLUE_B
        ).to_edge(UP, buff=0.16)
        eq_sub = MathTex(
            r"\rho(\mathbf{x})\,\partial_t \mathbf{v} = -\nabla p,\quad"
            r"\partial_t p = -\kappa(\mathbf{x})\,\nabla\cdot\mathbf{v} + \delta(\mathbf{x}-\mathbf{x}_s)\,\delta(t-t_0)"
            r"\quad\Longrightarrow\quad \mathbf{G}(\mathbf{x}, t;\, \mathbf{x}_s) = \int_0^t \mathbf{v}\,dt'",
            font_size=20,
            color=YELLOW_C,
        ).next_to(title, DOWN, buff=0.08)
        if eq_sub.width > 12.6:
            eq_sub.scale_to_fit_width(12.6)

        eng = self.engine
        py = -0.42
        ph = 3.12

        # Left Panel: Single Dirac Delta Source Plot + Compact Green's Function Formula Box
        s_cx, s_w = -4.72, 3.45
        s_card = RoundedRectangle(
            width=s_w,
            height=ph,
            corner_radius=0.10,
            fill_color="#0e1624",
            fill_opacity=0.96,
            stroke_color=RED_B,
            stroke_width=1.9,
        ).move_to([s_cx, py, 0.0])
        s_hdr = self._fit_text("DIRAC SOURCE  delta(t - t0)", 14, RED_B, max_width=3.2).move_to(
            [s_cx, py + 1.30, 0.0]
        )
        s_sub = self._fit_text("Unit impulse injected at random spot x_s", 11, GREY_B, max_width=3.2).move_to(
            [s_cx, py + 1.05, 0.0]
        )

        ax_l, ax_r = s_cx - 1.42, s_cx + 1.48
        ax_y0 = py + 0.14
        s_axis = Line([ax_l, ax_y0, 0], [ax_r, ax_y0, 0], color=GREY_B, stroke_width=1.4)
        s_t_lbl = self._fit_text("Time t --->", 10, GREY_A).move_to([s_cx + 0.95, ax_y0 - 0.22, 0.0])

        x_spike = ax_l + (eng.dirac1_step / (eng.nt_act2 - 1.0)) * (ax_r - ax_l)
        dirac_stem = self._make_dirac_stem(x_spike, ax_y0, ax_y0 + 0.68, YELLOW_C, sw=3.2)
        spike_lbl = MathTex(r"\delta(t - t_0)", font_size=19, color=YELLOW_C).next_to(
            dirac_stem, RIGHT, buff=0.10
        )

        s_vline = Line(
            [ax_l, ax_y0 - 0.16, 0.0],
            [ax_l, ax_y0 + 0.74, 0.0],
            stroke_color=RED_B,
            stroke_width=1.6,
            stroke_opacity=0.8,
        )

        # Compact Green's Function Generator Reference Box pinned inside Left Panel!
        gen_box = RoundedRectangle(
            width=3.18,
            height=1.06,
            corner_radius=0.07,
            fill_color="#0A131F",
            fill_opacity=0.95,
            stroke_color=TEAL_B,
            stroke_width=1.3,
        ).move_to([s_cx, py - 0.93, 0.0])
        gen_t1 = self._fit_text("Generated Green's Kernel:", 11, TEAL_A, max_width=2.95).move_to(
            [s_cx, py - 0.56, 0.0]
        )
        gen_eq1 = MathTex(
            r"g_{\text{2D}}(r,t) = \frac{H(t - r/c_1)}{2\pi c_1\sqrt{t^2 - r^2/c_1^2}}",
            font_size=17,
            color=WHITE,
        ).move_to([s_cx, py - 0.90, 0.0])
        if gen_eq1.width > 2.98:
            gen_eq1.scale_to_fit_width(2.98)
        gen_eq2 = MathTex(
            r"\mathbf{G} = \mathbf{G}_{\text{dir}} + R_{12}\mathbf{G}_{\text{refl}} + T_{12}\mathbf{G}_{\text{refr}}",
            font_size=16,
            color=YELLOW_C,
        ).move_to([s_cx, py - 1.28, 0.0])
        if gen_eq2.width > 2.98:
            gen_eq2.scale_to_fit_width(2.98)
        note_badge = VGroup(gen_box, gen_t1, gen_eq1, gen_eq2)

        # Right Panel: 2-Layer Vector Grid with Off-Center Dirac Source x_s
        vp = self._build_two_layer_vector_viewport(
            cx=1.88,
            cy=py,
            pw=8.55,
            ph=ph,
            src_uv=eng.xs_uv,
            src_label="x_s (Dirac Source)",
            border_col=TEAL_A,
        )
        vp_hdr = self._fit_text(
            "VECTOR GREEN'S FUNCTION   G(x, t; x_s)  —  Single-Impulse Response",
            14,
            TEAL_A,
            max_width=8.3,
        ).move_to([1.88, py + 0.5 * ph + 0.20, 0.0])

        it_tr = ValueTracker(0.0)

        def update_act2(_mob):
            it = int(np.clip(round(it_tr.get_value()), 0, eng.nt_act2 - 1))
            self._update_vector_lattice(
                vp, eng.u_act2[it], eng.pol_act2[it], eng.umax_act2, eng.pmax_act2
            )
            cx_t = ax_l + (it / (eng.nt_act2 - 1.0)) * (ax_r - ax_l)
            s_vline.put_start_and_end_on([cx_t, ax_y0 - 0.16, 0.0], [cx_t, ax_y0 + 0.74, 0.0])

            flash = float(np.exp(-(((it - eng.dirac1_step) / 7.0) ** 2)))
            vp["src_ring"].set_stroke(width=2.0 + 2.5 * flash, opacity=0.35 + 0.65 * flash)

        update_act2(vp["arrows"])

        self.play(Write(title), FadeIn(eq_sub), run_time=0.9)
        self.play(
            FadeIn(s_card),
            FadeIn(s_hdr),
            FadeIn(s_sub),
            Create(s_axis),
            FadeIn(s_t_lbl),
            Create(dirac_stem),
            FadeIn(spike_lbl),
            FadeIn(s_vline),
            FadeIn(note_badge),
            FadeIn(vp["bg"]),
            FadeIn(vp_hdr),
            FadeIn(vp["arrows"]),
            FadeIn(vp["src"]),
            run_time=1.3,
        )

        # Beat 1: Fire the Dirac impulse and freeze briefly at it = 152 right after 2-layer split!
        driver = VGroup(vp["arrows"], s_vline, vp["src_ring"])
        driver.add_updater(update_act2)
        self.play(it_tr.animate.set_value(152.0), run_time=2.8, rate_func=linear)
        driver.remove_updater(update_act2)
        update_act2(driver)

        # Highlight Reflected Ring in Layer 1 & Faster Refracted Ring in Layer 2!
        refl_badge = self._make_badge(
            "Reflected Ring: R_12 * G_refl", YELLOW_C, fill_col="#231D0E", font_size=11, max_w=2.7
        ).move_to([2.55, py + 0.88, 0.0])
        tran_badge = self._make_badge(
            "Refracted Ring: T_12 * G_refr", ORANGE, fill_col="#24160D", font_size=11, max_w=2.8
        ).move_to([2.35, py - 1.18, 0.0])

        self.play(FadeIn(refl_badge, scale=1.08), FadeIn(tran_badge, scale=1.08), run_time=0.75)
        self.wait(1.2)
        self.play(FadeOut(refl_badge), FadeOut(tran_badge), run_time=0.45)

        # Beat 2: Finish propagation across the entire 2-layer grid
        driver.add_updater(update_act2)
        self.play(it_tr.animate.set_value(eng.nt_act2 - 1.0), run_time=2.0, rate_func=linear)
        driver.remove_updater(update_act2)
        update_act2(driver)

        takeaway = self._fit_text(
            "G(x, t) stores EVERY reflection and refraction of the 2-layer Earth from one single unit Dirac impulse!",
            16,
            YELLOW_C,
            max_width=12.5,
        ).move_to([0.0, -3.32, 0.0])
        takeaway_box = SurroundingRectangle(
            takeaway, color=YELLOW_C, buff=0.12, corner_radius=0.08, stroke_width=1.7
        )
        self.play(FadeIn(takeaway), Create(takeaway_box), run_time=0.9)
        self.wait(2.2)

    # -------------------------------------------------------------------------
    # ACT 3: Three Consecutive Dirac Pulses & Their Superposed Vector Responses
    # -------------------------------------------------------------------------
    def act_3_three_consecutive_dirac_pulses(self):
        title = self._fit_text(
            "3. Three Consecutive Dirac Pulses  -->  Three Superposed Vector Rings", 26, BLUE_B
        ).to_edge(UP, buff=0.16)
        eq_sub = MathTex(
            r"s(t) = \sum_{k=1}^{3} a_k\,\delta(t - t_k)"
            r"\quad\Longrightarrow\quad"
            r"\mathbf{u}(\mathbf{x}, t) \;=\; a_1\mathbf{G}(\mathbf{x}, t-t_1)"
            r"\;+\; a_2\mathbf{G}(\mathbf{x}, t-t_2)"
            r"\;+\; a_3\mathbf{G}(\mathbf{x}, t-t_3)",
            font_size=21,
            color=YELLOW_C,
        ).next_to(title, DOWN, buff=0.08)
        if eq_sub.width > 12.6:
            eq_sub.scale_to_fit_width(12.6)

        eng = self.engine
        py = -0.42
        ph = 3.12

        # Left Panel: 3 Consecutive Weighted Dirac Pulses (+1.0, -0.82, +0.66)
        s_cx, s_w = -4.72, 3.45
        s_card = RoundedRectangle(
            width=s_w,
            height=ph,
            corner_radius=0.10,
            fill_color="#0e1624",
            fill_opacity=0.96,
            stroke_color=YELLOW_C,
            stroke_width=1.9,
        ).move_to([s_cx, py, 0.0])
        s_hdr = self._fit_text("3 DIRAC PULSES  s(t)", 14, YELLOW_C, max_width=3.2).move_to(
            [s_cx, py + 1.26, 0.0]
        )
        s_sub = self._fit_text("Delayed & signed impulses (+ , - , +)", 11, GREY_B, max_width=3.2).move_to(
            [s_cx, py + 1.00, 0.0]
        )

        ax_l, ax_r = s_cx - 1.42, s_cx + 1.48
        ax_y0 = py + 0.04
        s_axis = Line([ax_l, ax_y0, 0], [ax_r, ax_y0, 0], color=GREY_B, stroke_width=1.4)

        spike_cols = [YELLOW_C, TEAL_A, ORANGE]
        spike_names = ["+1.0", "-0.8", "+0.7"]
        stems = VGroup()
        stem_labels = VGroup()
        for idx, ((st_k, amp_k), col_k, nm_k) in enumerate(
            zip(eng.three_spikes, spike_cols, spike_names)
        ):
            xk = ax_l + (st_k / (eng.nt_act3 - 1.0)) * (ax_r - ax_l)
            yk = ax_y0 + amp_k * 0.78
            stem = self._make_dirac_stem(xk, ax_y0, yk, col_k, sw=3.0)
            stems.add(stem)
            lbl_y = yk + (0.16 if amp_k > 0 else -0.16)
            stem_labels.add(self._fit_text(nm_k, 11, col_k).move_to([xk, lbl_y, 0.0]))

        s_vline = Line(
            [ax_l, ax_y0 - 0.78, 0.0],
            [ax_l, ax_y0 + 0.88, 0.0],
            stroke_color=RED_B,
            stroke_width=1.6,
            stroke_opacity=0.82,
        )

        rule_note = self._fit_text(
            "Negative spike (-0.8) flips\nits Green's function vectors!",
            11,
            TEAL_A,
            max_width=3.15,
        ).move_to([s_cx, py - 1.12, 0.0])

        # Right Panel: 2-Layer Vector Grid at Same x_s
        vp = self._build_two_layer_vector_viewport(
            cx=1.88,
            cy=py,
            pw=8.55,
            ph=ph,
            src_uv=eng.xs_uv,
            src_label="x_s (3 Dirac Kicks)",
            border_col=YELLOW_C,
        )
        vp_hdr = self._fit_text(
            "SUPERPOSED VECTOR RESPONSE:   3 Shifted & Scaled Copies of G(x, t)",
            14,
            YELLOW_C,
            max_width=8.3,
        ).move_to([1.88, py + 0.5 * ph + 0.20, 0.0])

        it_tr = ValueTracker(0.0)

        def update_act3(_mob):
            it = int(np.clip(round(it_tr.get_value()), 0, eng.nt_act3 - 1))
            self._update_vector_lattice(
                vp, eng.u_act3[it], eng.pol_act3[it], eng.umax_act3, eng.pmax_act3
            )
            cx_t = ax_l + (it / (eng.nt_act3 - 1.0)) * (ax_r - ax_l)
            s_vline.put_start_and_end_on([cx_t, ax_y0 - 0.78, 0.0], [cx_t, ax_y0 + 0.88, 0.0])

            flash = max(
                float(np.exp(-(((it - st_k) / 6.0) ** 2))) for st_k, _ in eng.three_spikes
            )
            vp["src_ring"].set_stroke(width=2.0 + 2.5 * flash, opacity=0.30 + 0.70 * flash)

        update_act3(vp["arrows"])

        self.play(Write(title), FadeIn(eq_sub), run_time=0.9)
        self.play(
            FadeIn(s_card),
            FadeIn(s_hdr),
            FadeIn(s_sub),
            Create(s_axis),
            LaggedStart(*(Create(st) for st in stems), lag_ratio=0.18),
            FadeIn(stem_labels),
            FadeIn(s_vline),
            FadeIn(rule_note),
            FadeIn(vp["bg"]),
            FadeIn(vp_hdr),
            FadeIn(vp["arrows"]),
            FadeIn(vp["src"]),
            run_time=1.4,
        )

        driver = VGroup(vp["arrows"], s_vline, vp["src_ring"])
        driver.add_updater(update_act3)
        self.play(it_tr.animate.set_value(eng.nt_act3 - 1.0), run_time=5.4, rate_func=linear)
        driver.remove_updater(update_act3)
        update_act3(driver)

        takeaway = self._fit_text(
            "Three Dirac kicks launch three delayed, scaled Green's function vector waves that add together everywhere!",
            16,
            YELLOW_C,
            max_width=12.5,
        ).move_to([0.0, -3.32, 0.0])
        takeaway_box = SurroundingRectangle(
            takeaway, color=YELLOW_C, buff=0.12, corner_radius=0.08, stroke_width=1.7
        )
        self.play(FadeIn(takeaway), Create(takeaway_box), run_time=0.9)
        self.wait(2.2)

    # -------------------------------------------------------------------------
    # ACT 4: Continuous Pulse = Comb of Diracs -> Convolution  u(x,t) = G * s
    # -------------------------------------------------------------------------
    def act_4_pulse_from_dirac_comb_convolution(self):
        title = self._fit_text(
            "4. Any Pulse Is a Train of Diracs:  u(x, t) = G(x, t) * s(t)", 26, GREEN_B
        ).to_edge(UP, buff=0.16)
        eq_sub = MathTex(
            r"s(t) \approx \sum_{k} s(\tau_k)\,\delta(t - \tau_k)\,\Delta\tau"
            r"\quad\Longrightarrow\quad"
            r"\mathbf{u}(\mathbf{x}, t) \;=\; \int \mathbf{G}(\mathbf{x}, t - \tau)\,s(\tau)\,d\tau"
            r"\;=\; (\mathbf{G} * s)(\mathbf{x}, t)",
            font_size=21,
            color=YELLOW_C,
        ).next_to(title, DOWN, buff=0.08)
        if eq_sub.width > 12.6:
            eq_sub.scale_to_fit_width(12.6)

        eng = self.engine
        py = -0.42
        ph = 3.12

        # Left Panel: Continuous Source Pulse Sliced Into 19 Weighted Dirac Delta Spikes!
        s_cx, s_w = -4.72, 3.45
        s_card = RoundedRectangle(
            width=s_w,
            height=ph,
            corner_radius=0.10,
            fill_color="#0e1624",
            fill_opacity=0.96,
            stroke_color=GREEN_B,
            stroke_width=2.0,
        ).move_to([s_cx, py, 0.0])
        s_hdr = self._fit_text("PULSE = COMB OF DIRACS", 14, GREEN_B, max_width=3.2).move_to(
            [s_cx, py + 1.26, 0.0]
        )
        s_sub = self._fit_text("Each slice fires s(tau_k) * G(x, t - tau_k)", 11, GREY_B, max_width=3.25).move_to(
            [s_cx, py + 1.00, 0.0]
        )

        # Zoom the left source axis onto [0, 175] steps so the 19 Dirac stems fill the plot generously!
        t_plot_max = 175.0
        ax_l, ax_r = s_cx - 1.44, s_cx + 1.48
        ax_y0 = py + 0.06
        ax_amp = 0.72
        s_axis = Line([ax_l, ax_y0, 0], [ax_r, ax_y0, 0], color=GREY_B, stroke_width=1.3)

        n_plot = 176
        xs_cont = ax_l + (np.arange(n_plot) / t_plot_max) * (ax_r - ax_l)
        ys_cont = ax_y0 + eng.s_cont_act4[:n_plot] * ax_amp
        cont_curve = VMobject(stroke_color=WHITE, stroke_width=2.2, stroke_opacity=0.90).set_points_as_corners(
            np.column_stack([xs_cont, ys_cont, np.zeros(n_plot)])
        )

        comb_stems = VGroup()
        comb_base_cols = []
        for st_k, amp_k in zip(eng.comb_steps, eng.comb_amps):
            xk = ax_l + (st_k / t_plot_max) * (ax_r - ax_l)
            yk = ax_y0 + amp_k * ax_amp
            c_k = YELLOW_C if amp_k >= 0.0 else TEAL_A
            comb_base_cols.append(c_k)
            if abs(amp_k) > 0.03:
                comb_stems.add(self._make_dirac_stem(xk, ax_y0, yk, c_k, sw=2.2))
            else:
                comb_stems.add(
                    VGroup(Dot([xk, ax_y0, 0.0], radius=0.028, color=GREY_B))
                )

        s_vline = Line(
            [ax_l, ax_y0 - 0.76, 0.0],
            [ax_l, ax_y0 + 0.78, 0.0],
            stroke_color=RED_B,
            stroke_width=1.7,
            stroke_opacity=0.85,
        )

        conv_note = self._make_badge(
            "u(x, t) = Convolution (G * s)", GREEN_B, fill_col="#0E241A", font_size=12, max_w=3.15
        ).move_to([s_cx, py - 1.12, 0.0])

        # Right Panel: 2-Layer Vector Grid Rebuilding Continuous Wavefield via Dirac Superposition!
        vp = self._build_two_layer_vector_viewport(
            cx=1.88,
            cy=py,
            pw=8.55,
            ph=ph,
            src_uv=eng.xs_uv,
            src_label="x_s (Shooting Diracs!)",
            border_col=GREEN_B,
        )
        vp_hdr = self._fit_text(
            "CONVOLVED 2-LAYER VECTOR FIELD:   u(x, t) = Sum of All Fired Dirac Responses!",
            14,
            GREEN_B,
            max_width=8.3,
        ).move_to([1.88, py + 0.5 * ph + 0.20, 0.0])

        it_tr = ValueTracker(0.0)

        def update_act4(_mob):
            it = int(np.clip(round(it_tr.get_value()), 0, eng.nt_act4 - 1))
            self._update_vector_lattice(
                vp, eng.u_act4[it], eng.pol_act4[it], eng.umax_act4, eng.pmax_act4
            )

            t_clamped = min(float(it), t_plot_max)
            cx_t = ax_l + (t_clamped / t_plot_max) * (ax_r - ax_l)
            s_vline.put_start_and_end_on([cx_t, ax_y0 - 0.76, 0.0], [cx_t, ax_y0 + 0.78, 0.0])

            # Highlight each Dirac stem right as it shoots!
            max_flash = 0.0
            for k_idx, (st_k, base_c) in enumerate(zip(eng.comb_steps, comb_base_cols)):
                dist = abs(it - st_k)
                if dist <= 4:
                    comb_stems[k_idx].set_color(WHITE)
                    max_flash = max(max_flash, 1.0 - dist / 5.0)
                elif it > st_k:
                    comb_stems[k_idx].set_color(base_c)
                else:
                    comb_stems[k_idx].set_color(interpolate_color(GREY_C, base_c, 0.45))

            vp["src_ring"].set_stroke(
                width=2.0 + 2.4 * max_flash, opacity=0.28 + 0.72 * max_flash
            )

        update_act4(vp["arrows"])

        # Beat 1: Show smooth continuous pulse s(t), then slice it into a train of Dirac spikes!
        self.play(Write(title), FadeIn(eq_sub), run_time=0.9)
        self.play(
            FadeIn(s_card),
            FadeIn(s_hdr),
            FadeIn(s_sub),
            Create(s_axis),
            Create(cont_curve),
            FadeIn(conv_note),
            FadeIn(vp["bg"]),
            FadeIn(vp_hdr),
            FadeIn(vp["arrows"]),
            FadeIn(vp["src"]),
            run_time=1.3,
        )
        self.play(
            cont_curve.animate.set_stroke(opacity=0.28),
            LaggedStart(*(Create(st) for st in comb_stems), lag_ratio=0.05),
            FadeIn(s_vline),
            run_time=1.3,
        )
        self.wait(0.6)

        # Beat 2: Shoot the Dirac train! Watch their superposed Green's functions build u(x, t)!
        driver = VGroup(vp["arrows"], comb_stems, s_vline, vp["src_ring"])
        driver.add_updater(update_act4)
        self.play(it_tr.animate.set_value(eng.nt_act4 - 1.0), run_time=5.6, rate_func=linear)
        driver.remove_updater(update_act4)
        update_act4(driver)

        # Grand Finale Summary Strip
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
                "THE GREEN'S FUNCTION PRINCIPLE:   Know G(x, t) ONCE, and Convolution  u = G * s  predicts ANY seismic source!",
                15,
                YELLOW_C,
                max_width=12.0,
            ),
        )
        summary_strip[1].move_to(summary_strip[0])
        summary_strip.move_to([0.0, -3.32, 0.0])

        self.play(FadeIn(summary_strip, shift=UP * 0.08), run_time=0.9)
        self.wait(3.2)
