"""General-audience & intuitive physics animation: The Helmholtz Equation.

Explains *what* the Helmholtz Equation is, *how* it comes directly from the Wave
Equation by factoring out a single-frequency clock, *how* static single-frequency
Helmholtz spatial snapshots rebuild any moving wave pulse, and *why* engineers
and geophysicists love solving wave problems in the frequency domain.

Designed to run standalone AND slot cleanly into ``seismic_presentation.py``
(via ``_StorySceneProxy`` / ``StoryPartSpec``).

Story arc (``HelmholtzEquationSim``):
1. **A Short Clap (Time Movie) vs. A Steady Hum (Single Frequency)**:
   Contrasts a transient wave pulse — where every instant ``t`` looks different
   — against a steady single-note hum ``cos(2*pi*f*t)``, where every point in
   space shares the *exact same spinning clock* and differs only in swing size
   (amplitude) and timing offset (phase).
2. **Factoring Out the Clock (Wave Equation -> Helmholtz Equation)**:
   Shows visually and algebraically how plugging ``u(x,t) = U(x) * exp(-i*w*t)``
   into the Wave Equation turns ``d^2/dt^2`` into ``-w^2`` and cancels the clock,
   leaving the purely spatial **Helmholtz Equation**:
       ``nabla^2 U(x) + (w / c(x))^2 U(x) = -S(x)``
   Demonstrates live on an exact 1D heterogeneous tridiagonal Helmholtz solver
   across Normal Shale (2.4 km/s), Slow Gas (1.35 km/s), and Fast Salt (4.0 km/s)
   how raising frequency ``f`` tightens ripples while slow/fast rock bunches or
   stretches wavelengths.
3. **2D Helmholtz Snapshots & Rebuilding a Moving Wave (The Fourier Bridge)**:
   Runs a true 2D acoustic finite-difference wave movie over a Fast Salt Lens
   and Slow Gas Pocket (left) and extracts exact 2D heterogeneous Helmholtz
   solutions at Low (4 Hz), Mid (10 Hz), and High (18 Hz) frequencies (right),
   then sums frequency modes back together to rebuild the localized wave pulse.
4. **Why We Use It in Practice (No Time-Stepping & Multi-Scale Seismic FWI)**:
   Contrasts marching sequentially through 1,000 time steps for every boat shot
   against factoring a few single-frequency Helmholtz matrices (solving 100
   shots at once!) and stepping from Low Bass -> High Treble in seismic Full
   Waveform Inversion to avoid cycle-skipping and sharpen rock boundaries.

Standalone render commands:
    manim -pql helmholtz_equation_sim.py HelmholtzEquationSim
    manim -qh helmholtz_equation_sim.py HelmholtzEquationSim

Integration into ``seismic_presentation.py``:
    from helmholtz_equation_sim import HelmholtzEquationSim
    # StoryPartSpec(N, "The Helmholtz Equation: Wave Movies as Spatial Snapshots", HelmholtzEquationSim),
"""

from manim import *
import numpy as np


# =============================================================================
# PURE-NUMPY SMOOTHING & GEOPHYSICAL COLORMAP HELPERS
# =============================================================================
def _gaussian_smooth_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable 2D Gaussian filter in pure NumPy (edge-padded, zero SciPy needed)."""
    if sigma <= 0.25:
        return arr.copy()
    rad = max(1, int(np.ceil(3.0 * sigma)))
    k = np.arange(-rad, rad + 1, dtype=np.float64)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    w /= np.sum(w)

    pad_y = np.pad(arr, ((rad, rad), (0, 0)), mode="edge")
    tmp = np.zeros_like(arr, dtype=np.float64)
    for i in range(-rad, rad + 1):
        tmp += w[i + rad] * pad_y[i + rad : i + rad + arr.shape[0], :]

    pad_x = np.pad(tmp, ((0, 0), (rad, rad)), mode="edge")
    out = np.zeros_like(arr, dtype=np.float64)
    for i in range(-rad, rad + 1):
        out += w[i + rad] * pad_x[:, i + rad : i + rad + arr.shape[1]]
    return out


def _bilinear_upsample(arr: np.ndarray, scale: int = 4) -> np.ndarray:
    """Pure-NumPy 2D bilinear upsampling so 2D fields render smooth without pixel blocks."""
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


def velocity_to_rgb(
    v_kms: np.ndarray, vmin: float = 1.50, vmax: float = 3.75, scale: int = 4
) -> np.ndarray:
    """Maps a 2D rock-speed field (km/s) to the presentation's dark geophysical palette."""
    up = _bilinear_upsample(v_kms.astype(np.float32), scale=scale)
    u = np.clip((up - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)

    stops = np.array([0.0, 0.22, 0.44, 0.74, 1.0], dtype=np.float32)
    r_s = np.array([36.0, 20.0, 28.0, 162.0, 248.0], dtype=np.float32)
    g_s = np.array([214.0, 64.0, 88.0, 118.0, 168.0], dtype=np.float32)
    b_s = np.array([242.0, 112.0, 94.0, 42.0, 38.0], dtype=np.float32)

    r = np.interp(u, stops, r_s)
    g = np.interp(u, stops, g_s)
    b = np.interp(u, stops, b_s)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def wavefield_over_velocity_rgb(
    wave: np.ndarray,
    wmax: float,
    v_kms: np.ndarray,
    vmin: float = 1.50,
    vmax: float = 3.75,
    scale: int = 3,
    bg_weight: float = 0.44,
) -> np.ndarray:
    """Blends a signed 2D time wavefield or Helmholtz spatial field over dimmed rock speed."""
    base = velocity_to_rgb(v_kms, vmin=vmin, vmax=vmax, scale=scale).astype(np.float32) * bg_weight
    up_w = _bilinear_upsample(wave.astype(np.float32), scale=scale)
    norm = np.clip(up_w / (wmax + 1e-8), -1.0, 1.0)
    pos = np.clip(norm, 0.0, 1.0)
    neg = np.clip(-norm, 0.0, 1.0)

    r = np.clip(base[:, :, 0] + 236.0 * pos, 0.0, 255.0)
    g = np.clip(base[:, :, 1] + 115.0 * pos + 175.0 * neg, 0.0, 255.0)
    b = np.clip(base[:, :, 2] + 238.0 * neg, 0.0, 255.0)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


# =============================================================================
# 1D & 2D EXACT HELMHOLTZ + WAVE EQUATION PHYSICS ENGINE (PURE NUMPY)
# =============================================================================
class HelmholtzSimulationEngine:
    """Precomputes genuine 1D tridiagonal and 2D FD-FFT heterogeneous Helmholtz fields."""

    def __init__(self):
        self._build_1d_heterogeneous_helmholtz()
        self._build_2d_wave_and_helmholtz()

    # -------------------------------------------------------------------------
    # Exact 1D Complex Tridiagonal Helmholtz Solver with Sommerfeld Boundaries
    # -------------------------------------------------------------------------
    @staticmethod
    def solve_1d_helmholtz(
        x: np.ndarray, c_profile: np.ndarray, freq_hz: float, src_x: float = 0.06
    ) -> np.ndarray:
        """Solves d^2 U / dx^2 + (2*pi*f / c(x))^2 U = -S(x) with exact 1D radiation BCs."""
        n = len(x)
        dx = float(x[1] - x[0])
        inv_dx2 = 1.0 / (dx * dx)
        omega = 2.0 * np.pi * freq_hz
        k = omega / c_profile

        sub = np.full(n, inv_dx2, dtype=np.complex128)
        sup = np.full(n, inv_dx2, dtype=np.complex128)
        diag = (-2.0 * inv_dx2 + k ** 2).astype(np.complex128)

        # 2nd-order Sommerfeld outgoing radiation boundary conditions at x[0] and x[-1]
        diag[0] = (-2.0 + 2.0j * k[0] * dx) * inv_dx2 + k[0] ** 2
        sup[0] = 2.0 * inv_dx2
        sub[0] = 0.0

        sub[-1] = 2.0 * inv_dx2
        diag[-1] = (-2.0 + 2.0j * k[-1] * dx) * inv_dx2 + k[-1] ** 2
        sup[-1] = 0.0

        # Smooth narrow Gaussian source normalized so amplitude scales cleanly across f
        sigma_s = 0.012
        rhs = (
            -2.0
            * k[0]
            * np.exp(-(((x - src_x) / sigma_s) ** 2))
            / (sigma_s * np.sqrt(np.pi))
        ).astype(np.complex128)

        # Complex Thomas tridiagonal elimination
        for i in range(1, n):
            w = sub[i] / diag[i - 1]
            diag[i] -= w * sup[i - 1]
            rhs[i] -= w * rhs[i - 1]

        u_sol = np.zeros(n, dtype=np.complex128)
        u_sol[-1] = rhs[-1] / diag[-1]
        for i in range(n - 2, -1, -1):
            u_sol[i] = (rhs[i] - sup[i] * u_sol[i + 1]) / diag[i]
        return u_sol

    def _build_1d_heterogeneous_helmholtz(self):
        self.nx_1d = 380
        self.x_1d = np.linspace(0.0, 1.0, self.nx_1d)

        # Three distinct rock-speed zones across x in [0, 1]:
        #   [0.00, 0.33): Normal Shale (2.40 km/s)
        #   [0.33, 0.66): Slow Gas Sand (1.35 km/s -> wavelengths bunch up!)
        #   [0.66, 1.00]: Fast Hard Salt (4.00 km/s -> wavelengths stretch wide!)
        self.zone_bounds = [0.33, 0.66]
        c_raw = np.where(
            self.x_1d < 0.33,
            2.40,
            np.where(self.x_1d < 0.66, 1.35, 4.00),
        )
        # Slight 3-node interface smoothing for crisp physical impedance transitions
        kernel = np.array([0.2, 0.6, 0.2])
        self.c_1d = np.convolve(np.pad(c_raw, (1, 1), mode="edge"), kernel, mode="valid")

        # Precompute 64 exact 1D Helmholtz solutions across f in [3.2 Hz, 11.2 Hz] (< 10 ms total)
        self.n_freqs_1d = 64
        self.freqs_1d = np.linspace(3.2, 11.2, self.n_freqs_1d)
        self.u_1d_bank = np.zeros((self.n_freqs_1d, self.nx_1d), dtype=np.complex128)
        for idx, f_hz in enumerate(self.freqs_1d):
            u_f = self.solve_1d_helmholtz(self.x_1d, self.c_1d, float(f_hz), src_x=0.05)
            # Phase-align at source x=0.05 so frequency sweep morphs smoothly without phase jitter
            src_idx = int(round(0.05 * (self.nx_1d - 1)))
            ph0 = np.exp(-1.0j * np.angle(u_f[src_idx]))
            self.u_1d_bank[idx] = u_f * ph0

        self.u_1d_max = float(np.max(np.abs(self.u_1d_bank))) + 1e-9

    # -------------------------------------------------------------------------
    # Exact 2D Heterogeneous Wave Movie + Temporal-FFT 2D Helmholtz Fields
    # -------------------------------------------------------------------------
    def _build_2d_wave_and_helmholtz(self):
        self.nx = 90
        self.nz = 56
        self.pad = 24
        self.nt = 260
        self.n_fft = 512

        self.nx_p = self.nx + 2 * self.pad
        self.nz_p = self.nz + 2 * self.pad

        # Normalized viewport coordinates u in [0, 1], v in [0, 1]
        xv = (np.arange(self.nx_p) - self.pad) / (self.nx - 1)
        zv = (np.arange(self.nz_p) - self.pad) / (self.nz - 1)
        X, Z = np.meshgrid(xv, zv)

        # True 2D rock-speed model (km/s): smooth gradient + Fast Salt Lens (left) + Slow Gas Pocket (right)
        v_bg = 2.15 + 0.42 * np.clip(Z, 0.0, 1.0)
        self.salt_pos = (0.30, 0.54, 0.145, 0.175)  # (u_c, v_c, su, sv)
        self.gas_pos = (0.70, 0.56, 0.145, 0.175)

        salt_anom = 1.48 * np.exp(
            -(((X - self.salt_pos[0]) / self.salt_pos[2]) ** 2 + ((Z - self.salt_pos[1]) / self.salt_pos[3]) ** 2)
        )
        gas_anom = -0.72 * np.exp(
            -(((X - self.gas_pos[0]) / self.gas_pos[2]) ** 2 + ((Z - self.gas_pos[1]) / self.gas_pos[3]) ** 2)
        )
        v_full_kms = np.clip(v_bg + salt_anom + gas_anom, 1.50, 3.75)

        self.v_true_vis = v_full_kms[
            self.pad : self.pad + self.nz, self.pad : self.pad + self.nx
        ].astype(np.float32)
        self.v_init_vis = v_bg[
            self.pad : self.pad + self.nz, self.pad : self.pad + self.nx
        ].astype(np.float32)

        # Multi-scale FWI progression snapshots (Start -> Low 4 Hz -> Mid 9 Hz -> High 18 Hz) for Act 4
        anom_vis = self.v_true_vis - self.v_init_vis
        self.v_fwi_stages = [
            self.v_init_vis,
            (self.v_init_vis + 0.72 * _gaussian_smooth_2d(anom_vis, sigma=4.2)).astype(np.float32),
            (self.v_init_vis + 0.90 * _gaussian_smooth_2d(anom_vis, sigma=1.8)).astype(np.float32),
            self.v_true_vis,
        ]

        # Map physical km/s -> CFL-stable Courant number c_grid in [0.22, 0.55] (< 0.707 stability limit)
        c_grid = (v_full_kms / 3.75) * 0.54
        c2 = (c_grid ** 2).astype(np.float32)

        # 4-sided quadratic absorbing sponge around the visible viewport (unbounded 2D medium)
        damp = np.ones((self.nz_p, self.nx_p), dtype=np.float32)
        sp = self.pad - 2
        for i in range(sp):
            s = ((sp - i) / sp) ** 2
            d_val = float(1.0 - 0.085 * s)
            damp[i, :] = np.minimum(damp[i, :], d_val)
            damp[self.nz_p - 1 - i, :] = np.minimum(damp[self.nz_p - 1 - i, :], d_val)
            damp[:, i] = np.minimum(damp[:, i], d_val)
            damp[:, self.nx_p - 1 - i] = np.minimum(damp[:, self.nx_p - 1 - i], d_val)

        # Broadband Ricker wavelet centered at DFT bin m0 = 17 (strong energy across bins 6..32)
        self.src_x_vis = self.nx // 2
        self.src_z_vis = 8
        sx = self.pad + self.src_x_vis
        sz = self.pad + self.src_z_vis

        f0_grid = 17.0 / self.n_fft
        t0_step = 42.0
        it_arr = np.arange(self.nt, dtype=np.float64)
        arg = (np.pi * f0_grid * (it_arr - t0_step)) ** 2
        wavelet = ((1.0 - 2.0 * arg) * np.exp(-arg)).astype(np.float32)

        # Vectorized 2D acoustic finite-difference time march (~25 ms in pure NumPy)
        u_prev = np.zeros((self.nz_p, self.nx_p), dtype=np.float32)
        u_curr = np.zeros_like(u_prev)
        self.u_movie_vis = np.zeros((self.nt, self.nz, self.nx), dtype=np.float32)

        for it in range(self.nt):
            lap = (
                u_curr[:-2, 1:-1]
                + u_curr[2:, 1:-1]
                + u_curr[1:-1, :-2]
                + u_curr[1:-1, 2:]
                - 4.0 * u_curr[1:-1, 1:-1]
            )
            u_next = np.zeros_like(u_curr)
            u_next[1:-1, 1:-1] = (
                2.0 * u_curr[1:-1, 1:-1] - u_prev[1:-1, 1:-1] + c2[1:-1, 1:-1] * lap
            )
            u_next *= damp
            u_next[sz, sx] += wavelet[it]

            u_prev, u_curr = u_curr, u_next
            self.u_movie_vis[it] = u_curr[
                self.pad : self.pad + self.nz, self.pad : self.pad + self.nx
            ]

        self.wmax_movie = float(np.percentile(np.abs(self.u_movie_vis[55:190]), 99.3)) + 1e-8

        # Exact 2D Heterogeneous Helmholtz Solutions via Temporal DFT!
        # Since u(x,z,t) satisfies d_tt u - c(x,z)^2 nabla^2 u = s(x,z,t) with u=0 at t=0 and t->T,
        # U_hat(x,z,w) / W_hat(w) is the exact unit-source 2D Helmholtz Green's function!
        u_fft = np.fft.rfft(self.u_movie_vis.astype(np.float64), n=self.n_fft, axis=0)
        w_fft = np.fft.rfft(wavelet.astype(np.float64), n=self.n_fft)

        # Bins m = 7 (~4 Hz Low Bass), m = 16 (~10 Hz Mid), m = 28 (~18 Hz High Treble)
        self.helm_bins = [7, 16, 28]
        self.helm_labels_hz = ["Low  f = 4 Hz", "Mid  f = 10 Hz", "High  f = 18 Hz"]
        self.helm_2d_complex = []
        self.helm_2d_real = []
        self.helm_2d_max = []

        for m_bin in self.helm_bins:
            g_field = u_fft[m_bin] / (w_fft[m_bin] + 1e-12)
            # Normalize phase at source pixel so rings emanate symmetrically
            ph_src = np.exp(-1.0j * np.angle(g_field[self.src_z_vis, self.src_x_vis]))
            g_aligned = (g_field * ph_src).astype(np.complex64)
            re_part = np.real(g_aligned).astype(np.float32)
            vmax_m = float(np.percentile(np.abs(re_part), 98.8)) + 1e-8
            self.helm_2d_complex.append(g_aligned)
            self.helm_2d_real.append(re_part)
            self.helm_2d_max.append(vmax_m)

        # Precompute Fourier synthesis snapshots at target frame it_snap = 136
        # showing 1 Freq -> 4 Freqs -> 12 Freqs -> All Freqs rebuilding the localized wave pulse!
        self.it_snap = 136
        self.recon_cutoffs = [
            (7, 8, "1 Frequency (Pure Hum)"),
            (5, 11, "6 Frequencies Combined"),
            (3, 20, "17 Frequencies Combined"),
            (1, 46, "All Frequencies = Exact Pulse!"),
        ]
        self.recon_snapshots = []
        self.recon_max = []
        for m_lo, m_hi, _ in self.recon_cutoffs:
            masked = np.zeros_like(u_fft)
            masked[m_lo:m_hi] = u_fft[m_lo:m_hi]
            rec_movie = np.fft.irfft(masked, n=self.n_fft, axis=0)
            snap = rec_movie[self.it_snap].astype(np.float32)
            s_max = float(np.percentile(np.abs(snap), 99.0)) + 1e-8
            self.recon_snapshots.append(snap)
            self.recon_max.append(s_max)


# =============================================================================
# MAIN MANIM SCENE (STANDALONE + SEISMIC_PRESENTATION.PY COMPATIBLE)
# =============================================================================
class HelmholtzEquationSim(Scene):
    """Visualizes the Helmholtz Equation from steady hums to 2D frequency-domain wavefields."""

    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.engine = HelmholtzSimulationEngine()

        self.act_1_pulse_movie_vs_steady_hum()
        self._clear_stage()

        self.act_2_factoring_out_the_clock_1d_helmholtz()
        self._clear_stage()

        self.act_3_2d_helmholtz_snapshots_and_fourier_bridge()
        self._clear_stage()

        self.act_4_why_we_use_helmholtz_in_practice()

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

    def _make_anomaly_outlines(
        self, center: np.ndarray, pw: float, ph: float
    ) -> tuple[VMobject, VMobject]:
        """Dashed outlines of the Fast Salt Lens (Gold) & Slow Gas Pocket (Cyan) inside a 2D panel."""
        ang = np.linspace(0.0, 2.0 * np.pi, 72)
        x_left = center[0] - 0.5 * pw
        y_top = center[1] + 0.5 * ph

        su_c, sv_c, s_ru, s_rv = self.engine.salt_pos
        gu_c, gv_c, g_ru, g_rv = self.engine.gas_pos

        s_pts = np.column_stack(
            [
                x_left + (su_c + 1.12 * s_ru * np.cos(ang)) * pw,
                y_top - (sv_c + 1.12 * s_rv * np.sin(ang)) * ph,
                np.zeros_like(ang),
            ]
        )
        g_pts = np.column_stack(
            [
                x_left + (gu_c + 1.12 * g_ru * np.cos(ang)) * pw,
                y_top - (gv_c + 1.12 * g_rv * np.sin(ang)) * ph,
                np.zeros_like(ang),
            ]
        )
        s_dash = DashedVMobject(
            VMobject().set_points_as_corners(s_pts), num_dashes=18, dashed_ratio=0.6
        ).set_stroke(color=YELLOW_C, width=1.8)
        g_dash = DashedVMobject(
            VMobject().set_points_as_corners(g_pts), num_dashes=18, dashed_ratio=0.6
        ).set_stroke(color=TEAL_A, width=1.8)
        return s_dash, g_dash

    # -------------------------------------------------------------------------
    # ACT 1: A Short Clap (Time Movie) vs. A Steady Hum (Single Frequency)
    # -------------------------------------------------------------------------
    def act_1_pulse_movie_vs_steady_hum(self):
        title = self._fit_text(
            "1. From a Wave Movie to One Pure Note: Why Time Can Disappear", 27, BLUE_B
        ).to_edge(UP, buff=0.18)
        subtitle = self._fit_text(
            "Compare a short clap (every moment looks different) against a continuous single-note hum:",
            16,
            GREY_B,
            max_width=12.5,
        ).next_to(title, DOWN, buff=0.08)

        ch_left, ch_right = -5.95, 3.35
        ch_w = ch_right - ch_left
        ch_cx = 0.5 * (ch_left + ch_right)

        # --- Top Chamber: Transient Short Clap / Pulse (Time Movie u(x, t)) ---
        top_cy, top_h = 1.38, 1.56
        top_box = RoundedRectangle(
            width=ch_w,
            height=top_h,
            corner_radius=0.10,
            fill_color="#0d1421",
            fill_opacity=0.95,
            stroke_color=ORANGE,
            stroke_width=1.8,
        ).move_to([ch_cx, top_cy, 0.0])
        top_hdr = self._fit_text(
            "A. SHORT CLAP / PULSE  —  Every Moment t Looks Different (Must Track a Full Movie!)",
            14,
            ORANGE,
            max_width=ch_w,
        ).move_to([ch_cx, top_cy + 0.5 * top_h + 0.22, 0.0])

        top_axis = Line(
            [ch_left + 0.25, top_cy, 0],
            [ch_right - 0.20, top_cy, 0],
            stroke_color=GREY_C,
            stroke_width=1.1,
            stroke_opacity=0.45,
        )
        clap_src = Dot([ch_left + 0.30, top_cy, 0], radius=0.085, color=ORANGE)
        pulse_curve = VMobject(stroke_color=ORANGE, stroke_width=2.7)

        # Right Info Card for Top Chamber
        card_cx = 5.05
        top_info = RoundedRectangle(
            width=2.85,
            height=top_h,
            corner_radius=0.10,
            fill_color="#141310",
            fill_opacity=0.95,
            stroke_color=ORANGE,
            stroke_width=1.6,
        ).move_to([card_cx, top_cy, 0.0])
        top_info_t1 = self._fit_text("NEEDS TIME  t", 15, ORANGE, max_width=2.55).move_to(
            [card_cx, top_cy + 0.36, 0.0]
        )
        top_info_t2 = self._fit_text(
            "Silent -> Hit -> Silent\nMust march step-by-step\nthrough 100s of frames!",
            11,
            GREY_A,
            max_width=2.60,
        ).move_to([card_cx, top_cy - 0.22, 0.0])

        # --- Bottom Chamber: Continuous Pure-Tone Hum (Single Frequency f) ---
        bot_cy, bot_h = -1.12, 1.82
        bot_box = RoundedRectangle(
            width=ch_w,
            height=bot_h,
            corner_radius=0.10,
            fill_color="#0d1522",
            fill_opacity=0.95,
            stroke_color=TEAL_A,
            stroke_width=2.0,
        ).move_to([ch_cx, bot_cy, 0.0])
        bot_hdr = self._fit_text(
            "B. STEADY PURE-NOTE HUM (Frequency f)  —  Every Point Shares the EXACT SAME Rhythm!",
            14,
            TEAL_A,
            max_width=ch_w,
        ).move_to([ch_cx, bot_cy + 0.5 * bot_h + 0.22, 0.0])

        bot_axis = Line(
            [ch_left + 0.25, bot_cy, 0],
            [ch_right - 0.20, bot_cy, 0],
            stroke_color=GREY_C,
            stroke_width=1.1,
            stroke_opacity=0.45,
        )

        # Gentle velocity jump inside Bottom Chamber at midpoint so Amplitude |U(x)| & Wavelength change!
        mid_x_split = ch_left + 0.56 * ch_w
        slow_zone_bg = Rectangle(
            width=ch_right - mid_x_split - 0.04,
            height=bot_h - 0.06,
            fill_color=TEAL_E,
            fill_opacity=0.16,
            stroke_width=0.0,
        ).move_to([0.5 * (mid_x_split + ch_right - 0.04), bot_cy, 0.0])
        split_line = DashedLine(
            [mid_x_split, bot_cy - 0.5 * bot_h + 0.08, 0],
            [mid_x_split, bot_cy + 0.5 * bot_h - 0.08, 0],
            color=GREY_B,
            stroke_width=1.3,
            dash_length=0.06,
        )
        z_lbl_1 = self._fit_text("Fast Medium", 11, GREY_B).move_to(
            [0.5 * (ch_left + mid_x_split), bot_cy - 0.5 * bot_h + 0.18, 0.0]
        )
        z_lbl_2 = self._fit_text("Slower Medium (Shorter Ripples)", 11, TEAL_B).move_to(
            [0.5 * (mid_x_split + ch_right), bot_cy - 0.5 * bot_h + 0.18, 0.0]
        )

        # Solve exact 1D Helmholtz profile for Bottom Chamber steady hum!
        n_pts = 300
        u_norm_ax = np.linspace(0.0, 1.0, n_pts)
        xs_ch = (ch_left + 0.30) + u_norm_ax * (ch_w - 0.52)
        c_hum = np.where(u_norm_ax < 0.55, 2.8, 1.55)
        c_hum = np.convolve(np.pad(c_hum, (2, 2), mode="edge"), np.ones(5) / 5.0, mode="valid")
        u_hum_complex = self.engine.solve_1d_helmholtz(u_norm_ax, c_hum, freq_hz=6.2, src_x=0.01)
        u_hum_complex /= float(np.max(np.abs(u_hum_complex))) + 1e-12
        env_abs = np.abs(u_hum_complex) * 0.62

        env_top_dash = DashedVMobject(
            VMobject().set_points_as_corners(
                np.column_stack([xs_ch, bot_cy + env_abs, np.zeros(n_pts)])
            ),
            num_dashes=36,
            dashed_ratio=0.6,
        ).set_stroke(color=YELLOW_C, width=1.5, opacity=0.72)
        env_bot_dash = DashedVMobject(
            VMobject().set_points_as_corners(
                np.column_stack([xs_ch, bot_cy - env_abs, np.zeros(n_pts)])
            ),
            num_dashes=36,
            dashed_ratio=0.6,
        ).set_stroke(color=YELLOW_C, width=1.5, opacity=0.72)
        env_lbl = self._fit_text("Static Envelope |U(x)|", 11, YELLOW_C).move_to(
            [ch_left + 1.55, bot_cy + 0.72, 0.0]
        )

        hum_src = Dot([xs_ch[0], bot_cy, 0.0], radius=0.09, color=YELLOW_C)
        hum_curve = VMobject(stroke_color=TEAL_A, stroke_width=2.7)

        # Two highlighted spatial sample points showing fixed swing size & phase offset
        p1_i, p2_i = 82, 225
        p1_dot = Dot([xs_ch[p1_i], bot_cy, 0], radius=0.075, color=YELLOW_C)
        p2_dot = Dot([xs_ch[p2_i], bot_cy, 0], radius=0.075, color=GREEN_B)

        # Right Card for Bottom Chamber: The Spinning Master Clock exp(-i*w*t)!
        clk_card = RoundedRectangle(
            width=2.85,
            height=bot_h,
            corner_radius=0.10,
            fill_color="#0E1E24",
            fill_opacity=0.96,
            stroke_color=YELLOW_C,
            stroke_width=1.8,
        ).move_to([card_cx, bot_cy, 0.0])
        clk_hdr = self._fit_text("ONE SHARED CLOCK", 14, YELLOW_C, max_width=2.6).move_to(
            [card_cx, bot_cy + 0.64, 0.0]
        )
        dial_center = np.array([card_cx - 0.72, bot_cy - 0.12, 0.0])
        dial_ring = Circle(radius=0.44, stroke_color=TEAL_A, stroke_width=2.0).move_to(dial_center)
        dial_hand = Line(dial_center, dial_center + RIGHT * 0.38, color=YELLOW_C, stroke_width=3.0)
        dial_tip = Dot(dial_center + RIGHT * 0.38, radius=0.055, color=YELLOW_C)
        clk_caption = self._fit_text(
            "Same rhythm  f\neverywhere!\nOnly Amplitude &\nPhase vary in  x.",
            11,
            WHITE,
            max_width=1.45,
        ).move_to([card_cx + 0.56, bot_cy - 0.12, 0.0])

        t_anim = ValueTracker(0.0)

        def update_act1(_mob):
            t_now = float(t_anim.get_value())

            # A. Top transient Ricker clap propagating across x and exiting
            c_p = 0.29
            tau = (t_now - 0.35) - u_norm_ax / c_p
            arg = (np.pi * 4.5 * tau) ** 2
            y_pulse = np.where(np.abs(tau) < 0.45, (1.0 - 2.0 * arg) * np.exp(-arg), 0.0) * 0.56
            pulse_curve.set_points_as_corners(
                np.column_stack([xs_ch, top_cy + y_pulse, np.zeros(n_pts)])
            )
            clap_src.move_to([xs_ch[0], top_cy + float(y_pulse[0]), 0.0])

            # B. Bottom steady single-frequency hum Re{ U(x) * exp(-i * omega * t) }
            omega_vis = 2.0 * np.pi * 0.85
            phase_rot = np.exp(-1.0j * omega_vis * t_now)
            y_hum = np.real(u_hum_complex * phase_rot) * 0.62
            hum_curve.set_points_as_corners(
                np.column_stack([xs_ch, bot_cy + y_hum, np.zeros(n_pts)])
            )
            hum_src.move_to([xs_ch[0], bot_cy + float(y_hum[0]), 0.0])
            p1_dot.move_to([xs_ch[p1_i], bot_cy + float(y_hum[p1_i]), 0.0])
            p2_dot.move_to([xs_ch[p2_i], bot_cy + float(y_hum[p2_i]), 0.0])

            # Spinning master clock hand
            ang = -omega_vis * t_now
            tip_pos = dial_center + 0.38 * np.array([np.cos(ang), np.sin(ang), 0.0])
            dial_hand.put_start_and_end_on(dial_center, tip_pos)
            dial_tip.move_to(tip_pos)

        driver = VGroup(pulse_curve, clap_src, hum_curve, hum_src, p1_dot, p2_dot, dial_hand, dial_tip)
        update_act1(driver)

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(top_box),
            FadeIn(top_hdr),
            Create(top_axis),
            FadeIn(top_info),
            FadeIn(top_info_t1),
            FadeIn(top_info_t2),
            FadeIn(bot_box),
            FadeIn(slow_zone_bg),
            Create(split_line),
            FadeIn(z_lbl_1),
            FadeIn(z_lbl_2),
            FadeIn(bot_hdr),
            Create(bot_axis),
            Create(env_top_dash),
            Create(env_bot_dash),
            FadeIn(env_lbl),
            FadeIn(clk_card),
            FadeIn(clk_hdr),
            Create(dial_ring),
            FadeIn(clk_caption),
            run_time=1.4,
        )
        self.add(driver)

        driver.add_updater(update_act1)
        self.play(t_anim.animate.set_value(4.8), run_time=4.8, rate_func=linear)
        driver.remove_updater(update_act1)
        update_act1(driver)

        takeaway = self._fit_text(
            "KEY IDEA:  For a pure tone, we already know the clock — we only need to solve for the SPATIAL shape U(x)!",
            17,
            YELLOW_C,
            max_width=12.5,
        ).move_to([0.0, -3.30, 0.0])
        takeaway_box = SurroundingRectangle(
            takeaway, color=YELLOW_C, buff=0.12, corner_radius=0.08, stroke_width=1.7
        )
        self.play(FadeIn(takeaway), Create(takeaway_box), run_time=0.9)
        self.wait(2.2)

    # -------------------------------------------------------------------------
    # ACT 2: Factoring Out the Clock -> The Helmholtz Equation & Live 1D Solver
    # -------------------------------------------------------------------------
    def act_2_factoring_out_the_clock_1d_helmholtz(self):
        title = self._fit_text(
            "2. Factoring Out the Clock: Wave Equation  -->  Helmholtz Equation", 26, BLUE_B
        ).to_edge(UP, buff=0.16)

        # --- Upper Algebraic & Conceptual Bridge (3 Clean Non-Overlapping Cards) ---
        y_cards = 2.16

        # Card Left: Time-Domain Wave Equation
        w_box = RoundedRectangle(
            width=4.25,
            height=1.48,
            corner_radius=0.10,
            fill_color="#161310",
            fill_opacity=0.96,
            stroke_color=ORANGE,
            stroke_width=1.8,
        ).move_to([-4.22, y_cards, 0.0])
        w_hdr = self._fit_text("Wave Equation (Space + Time)", 13, ORANGE, max_width=4.0).move_to(
            [-4.22, y_cards + 0.50, 0.0]
        )
        w_eq = MathTex(
            r"\frac{\partial^2 u}{\partial t^2} \;=\; c(x)^2 \nabla^2 u + s(x,t)",
            font_size=25,
            color=WHITE,
        ).move_to([-4.22, y_cards + 0.04, 0.0])
        w_sub = self._fit_text("Clock t ticks inside u(x, t)", 11, GREY_B).move_to(
            [-4.22, y_cards - 0.48, 0.0]
        )
        wave_card = VGroup(w_box, w_hdr, w_eq, w_sub)

        # Center Substitution Bridge
        sub_top = MathTex(
            r"u(x,t) = U(x)\,e^{-i\omega t}", font_size=22, color=YELLOW_C
        ).move_to([0.0, y_cards + 0.44, 0.0])
        bridge_arrow = Arrow(
            [-1.72, y_cards + 0.04, 0.0],
            [1.72, y_cards + 0.04, 0.0],
            buff=0.0,
            color=YELLOW_C,
            stroke_width=3.0,
        )
        sub_bot = MathTex(
            r"\frac{\partial^2}{\partial t^2} \;\longrightarrow\; -\omega^2",
            font_size=22,
            color=TEAL_A,
        ).move_to([0.0, y_cards - 0.34, 0.0])
        cancel_lbl = self._fit_text("(Cancel spinning clock!)", 11, GREY_A).move_to(
            [0.0, y_cards - 0.68, 0.0]
        )
        bridge_grp = VGroup(sub_top, bridge_arrow, sub_bot, cancel_lbl)

        # Card Right: Frequency-Domain Helmholtz Equation!
        h_box = RoundedRectangle(
            width=4.35,
            height=1.48,
            corner_radius=0.10,
            fill_color="#0E221A",
            fill_opacity=0.97,
            stroke_color=GREEN_B,
            stroke_width=2.2,
        ).move_to([4.18, y_cards, 0.0])
        h_hdr = self._fit_text("Helmholtz Equation (NO Time t!)", 13, GREEN_B, max_width=4.1).move_to(
            [4.18, y_cards + 0.50, 0.0]
        )
        h_eq = MathTex(
            r"\nabla^2 U(x) + \frac{\omega^2}{c(x)^2}\,U(x) = -S(x)",
            font_size=25,
            color=WHITE,
        ).move_to([4.18, y_cards + 0.04, 0.0])
        h_sub = self._fit_text(
            "Purely Spatial!   Wavenumber k(x) = 2*pi*f / c(x)", 11, YELLOW_C, max_width=4.1
        ).move_to([4.18, y_cards - 0.48, 0.0])
        helm_card = VGroup(h_box, h_hdr, h_eq, h_sub)

        # --- Lower Interactive 1D Heterogeneous Helmholtz Chamber ---
        lab_left, lab_right = -6.15, 6.15
        lab_w = lab_right - lab_left
        lab_top, lab_bot = 0.58, -2.52
        lab_h = lab_top - lab_bot
        lab_cy = 0.5 * (lab_top + lab_bot)

        lab_hdr = self._fit_text(
            "Exact 1D Helmholtz Solution U(x) Across 3 Rock Speeds:", 15, BLUE_B, max_width=7.4
        ).move_to([-2.40, lab_top + 0.26, 0.0])
        freq_readout = self._fit_text(
            "Frequency  f = 3.2 Hz  (Low Bass -> Wide Ripples)", 15, YELLOW_C, max_width=5.2
        ).move_to([3.55, lab_top + 0.26, 0.0])

        # Three colored rock-speed zones matching engine.zone_bounds = [0.33, 0.66]
        z_edges = [0.0, 0.33, 0.66, 1.0]
        z_fills = ["#121E30", "#0D2730", "#261E10"]
        z_titles = [
            ("Normal Shale  (c = 2.4 km/s)", GREY_A),
            ("Slow Gas Sand  (c = 1.35 km/s -> Bunches Up!)", TEAL_A),
            ("Fast Hard Salt  (c = 4.0 km/s -> Stretches Wide!)", YELLOW_C),
        ]
        zone_rects = VGroup()
        zone_dividers = VGroup()
        zone_labels = VGroup()

        for k in range(3):
            x0 = lab_left + z_edges[k] * lab_w
            x1 = lab_left + z_edges[k + 1] * lab_w
            zr = Rectangle(
                width=x1 - x0,
                height=lab_h,
                fill_color=z_fills[k],
                fill_opacity=0.95,
                stroke_width=0.0,
            ).move_to([0.5 * (x0 + x1), lab_cy, 0.0])
            zone_rects.add(zr)
            zone_labels.add(
                self._fit_text(z_titles[k][0], 12, z_titles[k][1], max_width=(x1 - x0) - 0.18).move_to(
                    [0.5 * (x0 + x1), lab_top - 0.24, 0.0]
                )
            )
            if k > 0:
                zone_dividers.add(
                    DashedLine([x0, lab_bot, 0], [x0, lab_top, 0], color=GREY_B, stroke_width=1.5, dash_length=0.07)
                )

        lab_frame = Rectangle(
            width=lab_w, height=lab_h, fill_opacity=0.0, stroke_color=BLUE_B, stroke_width=1.9
        ).move_to([0.0, lab_cy, 0.0])

        y_wave_mid = lab_cy - 0.14
        zero_line = Line(
            [lab_left + 0.10, y_wave_mid, 0],
            [lab_right - 0.10, y_wave_mid, 0],
            stroke_color=GREY_C,
            stroke_width=1.0,
            stroke_opacity=0.45,
        )

        xs_1d = lab_left + 0.12 + self.engine.x_1d * (lab_w - 0.24)
        src_x_screen = float(lab_left + 0.12 + 0.05 * (lab_w - 0.24))
        src_marker = VGroup(
            DashedLine([src_x_screen, lab_bot + 0.12, 0], [src_x_screen, lab_top - 0.42, 0], color=RED_B, stroke_width=1.4),
            Dot([src_x_screen, y_wave_mid, 0], radius=0.08, color=RED_B),
            self._fit_text("Source S(x)", 11, RED_B).move_to([src_x_screen + 0.36, lab_bot + 0.22, 0]),
        )

        env_up_curve = VMobject(stroke_color=GREY_A, stroke_width=1.4, stroke_opacity=0.50)
        env_dn_curve = VMobject(stroke_color=GREY_A, stroke_width=1.4, stroke_opacity=0.50)
        imag_curve = VMobject(stroke_color=TEAL_A, stroke_width=1.6, stroke_opacity=0.48)
        real_curve = VMobject(stroke_color=YELLOW_C, stroke_width=2.8, stroke_opacity=0.98)

        curve_legend = VGroup(
            self._fit_text("Yellow = Spatial Field Re{U(x)}", 11, YELLOW_C),
            self._fit_text("Cyan = 90-deg Partner Im{U(x)}", 11, TEAL_A),
            self._fit_text("Grey = Amplitude |U(x)|", 11, GREY_A),
        ).arrange(RIGHT, buff=0.55).move_to([0.45, lab_bot + 0.22, 0.0])

        f_idx_tracker = ValueTracker(0.0)
        clock_phase = ValueTracker(0.0)
        last_f_q = [-1]

        def update_1d_helmholtz(_mob):
            f_pos = float(np.clip(f_idx_tracker.get_value(), 0.0, self.engine.n_freqs_1d - 1.0))
            i0 = int(np.floor(f_pos))
            i1 = min(i0 + 1, self.engine.n_freqs_1d - 1)
            w_f = f_pos - i0
            u_cur = (1.0 - w_f) * self.engine.u_1d_bank[i0] + w_f * self.engine.u_1d_bank[i1]
            f_hz = float((1.0 - w_f) * self.engine.freqs_1d[i0] + w_f * self.engine.freqs_1d[i1])

            # Optional clock rotation exp(-i * phi) for Beat 3 ("plug clock back in!")
            phi = float(clock_phase.get_value())
            u_rot = u_cur * np.exp(-1.0j * phi)

            amp_gain = 1.02 / self.engine.u_1d_max
            y_re = y_wave_mid + np.real(u_rot) * amp_gain
            y_im = y_wave_mid + np.imag(u_rot) * amp_gain
            y_env = np.abs(u_cur) * amp_gain

            n1 = self.engine.nx_1d
            z0 = np.zeros(n1)
            real_curve.set_points_as_corners(np.column_stack([xs_1d, y_re, z0]))
            imag_curve.set_points_as_corners(np.column_stack([xs_1d, y_im, z0]))
            env_up_curve.set_points_as_corners(np.column_stack([xs_1d, y_wave_mid + y_env, z0]))
            env_dn_curve.set_points_as_corners(np.column_stack([xs_1d, y_wave_mid - y_env, z0]))

            q_i = int(round(f_pos))
            if q_i != last_f_q[0]:
                last_f_q[0] = q_i
                note_tag = (
                    "(Low Bass -> Wide Ripples)"
                    if f_hz < 5.5
                    else ("(Mid Tone -> Tighter Ripples)" if f_hz < 8.5 else "(High Treble -> Fine Ripples!)")
                )
                freq_readout.become(
                    self._fit_text(
                        f"Frequency  f = {f_hz:.1f} Hz  {note_tag}", 15, YELLOW_C, max_width=5.3
                    ).move_to([3.52, lab_top + 0.26, 0.0])
                )

        # Beat 1: Show Wave Equation -> Clock Cancellation -> Helmholtz Equation!
        self.play(Write(title), run_time=0.8)
        self.play(FadeIn(wave_card, shift=RIGHT * 0.12), run_time=0.9)
        self.play(
            FadeIn(sub_top, shift=DOWN * 0.08),
            GrowArrow(bridge_arrow),
            FadeIn(sub_bot, shift=UP * 0.08),
            FadeIn(cancel_lbl),
            run_time=1.1,
        )
        self.play(FadeIn(helm_card, shift=RIGHT * 0.12), run_time=1.0)
        self.wait(1.0)

        # Beat 2: Reveal the 1D Heterogeneous Helmholtz Laboratory & sweep Frequency f upward!
        driver_1d = VGroup(env_up_curve, env_dn_curve, imag_curve, real_curve)
        update_1d_helmholtz(driver_1d)

        self.play(
            FadeIn(zone_rects),
            Create(zone_dividers),
            FadeIn(zone_labels),
            Create(lab_frame),
            FadeIn(lab_hdr),
            FadeIn(freq_readout),
            Create(zero_line),
            FadeIn(src_marker),
            FadeIn(curve_legend),
            Create(real_curve),
            FadeIn(imag_curve),
            FadeIn(env_up_curve),
            FadeIn(env_dn_curve),
            run_time=1.4,
        )

        driver_1d.add_updater(update_1d_helmholtz)
        self.play(
            f_idx_tracker.animate.set_value(self.engine.n_freqs_1d - 1.0),
            run_time=3.8,
            rate_func=smooth,
        )
        driver_1d.remove_updater(update_1d_helmholtz)
        update_1d_helmholtz(driver_1d)

        # Beat 3: Multiply static U(x) by the spinning clock exp(-i*w*t) -> live wave returns instantly!
        driver_1d.add_updater(update_1d_helmholtz)
        self.play(clock_phase.animate.set_value(4.0 * np.pi), run_time=2.2, rate_func=linear)
        driver_1d.remove_updater(update_1d_helmholtz)
        update_1d_helmholtz(driver_1d)

        takeaway = self._fit_text(
            "Higher frequency f packs ripples tighter; slow rock bunches k(x) = w/c(x) up while fast rock stretches it out!",
            17,
            YELLOW_C,
            max_width=12.5,
        ).move_to([0.0, -3.30, 0.0])
        takeaway_box = SurroundingRectangle(
            takeaway, color=YELLOW_C, buff=0.12, corner_radius=0.08, stroke_width=1.7
        )
        self.play(FadeIn(takeaway), Create(takeaway_box), run_time=0.9)
        self.wait(2.2)

    # -------------------------------------------------------------------------
    # ACT 3: 2D Helmholtz Snapshots & Rebuilding a Moving Pulse (Fourier Bridge)
    # -------------------------------------------------------------------------
    def act_3_2d_helmholtz_snapshots_and_fourier_bridge(self):
        title = self._fit_text(
            "3. 2D Helmholtz Spatial Fields: Splitting & Rebuilding a Moving Wave", 26, BLUE_B
        ).to_edge(UP, buff=0.18)
        subtitle = self._fit_text(
            "Any 2D wave pulse (left) splits via Fourier Transform into static single-frequency 2D Helmholtz maps (right)!",
            15,
            GREY_B,
            max_width=12.6,
        ).next_to(title, DOWN, buff=0.08)

        eng = self.engine

        # --- Left Panel: 2D Time-Domain Wave Movie u(x, z, t) ---
        l_cx, l_cy = -3.65, -0.34
        l_pw, l_ph = 4.82, 3.00
        l_center = np.array([l_cx, l_cy, 0.0])

        wf_img = ImageMobject(
            wavefield_over_velocity_rgb(eng.u_movie_vis[10], eng.wmax_movie, eng.v_true_vis, scale=3)
        )
        wf_img.stretch_to_fit_width(l_pw)
        wf_img.stretch_to_fit_height(l_ph)
        wf_img.move_to(l_center)

        l_frame = Rectangle(width=l_pw, height=l_ph, stroke_color=ORANGE, stroke_width=2.1).move_to(l_center)
        l_hdr = self._fit_text("TIME MOVIE  u(x, z, t)", 15, ORANGE, max_width=4.7).move_to(
            [l_cx, l_cy + 0.5 * l_ph + 0.44, 0.0]
        )
        l_sub = self._fit_text(
            "Fast Salt (Gold, left)  •  Slow Gas (Cyan, right)", 12, GREY_B, max_width=4.7
        ).move_to([l_cx, l_cy + 0.5 * l_ph + 0.18, 0.0])

        l_salt_dash, l_gas_dash = self._make_anomaly_outlines(l_center, l_pw, l_ph)
        l_src_dot = Dot(
            [
                l_cx - 0.5 * l_pw + (eng.src_x_vis / (eng.nx - 1)) * l_pw,
                l_cy + 0.5 * l_ph - (eng.src_z_vis / (eng.nz - 1)) * l_ph,
                0.0,
            ],
            radius=0.065,
            color=RED_B,
        )
        l_caption = self._fit_text(
            "Wavefront leads ahead through Fast Salt & lags in Slow Gas", 11, GREY_A, max_width=4.8
        ).move_to([l_cx, l_cy - 0.5 * l_ph - 0.24, 0.0])

        # Center Fourier Arrow
        ft_arrow = Arrow([-1.06, l_cy, 0.0], [-0.26, l_cy, 0.0], buff=0.0, color=YELLOW_C, stroke_width=3.0)
        ft_lbl = self._fit_text("Fourier\nSplit", 12, YELLOW_C).next_to(ft_arrow, UP, buff=0.08)

        # --- Right 2x2 Grid: 3 Static 2D Helmholtz Maps + 1 Fourier Rebuilt Pulse! ---
        card_w, card_h = 2.84, 1.54
        grid_specs = [
            (1.38, 0.64, BLUE_B),    # Top-Left: Low f = 4 Hz
            (4.68, 0.64, TEAL_A),    # Top-Right: Mid f = 10 Hz
            (1.38, -1.36, YELLOW_C), # Bottom-Left: High f = 18 Hz
            (4.68, -1.36, GREEN_B),  # Bottom-Right: Rebuilt Pulse (Sum of Helmholtz Modes!)
        ]

        helm_imgs = []
        helm_overlays = VGroup()

        for k in range(3):
            cx, cy, col_k = grid_specs[k]
            ctr = np.array([cx, cy, 0.0])
            h_img = ImageMobject(
                wavefield_over_velocity_rgb(
                    eng.helm_2d_real[k], eng.helm_2d_max[k], eng.v_true_vis, scale=3, bg_weight=0.36
                )
            )
            h_img.stretch_to_fit_width(card_w)
            h_img.stretch_to_fit_height(card_h)
            h_img.move_to(ctr)
            helm_imgs.append(h_img)

            fr = Rectangle(width=card_w, height=card_h, stroke_color=col_k, stroke_width=1.8).move_to(ctr)
            hd = self._fit_text(
                f"Helmholtz: {eng.helm_labels_hz[k]}", 12, col_k, max_width=2.8
            ).move_to([cx, cy + 0.5 * card_h + 0.18, 0.0])
            sd, gd = self._make_anomaly_outlines(ctr, card_w, card_h)
            helm_overlays.add(VGroup(fr, hd, sd, gd))

        # Quadrant 4 (Bottom-Right): Live Fourier Reconstruction from Helmholtz Snapshots!
        rcx, rcy, rcol = grid_specs[3]
        r_ctr = np.array([rcx, rcy, 0.0])
        recon_img = ImageMobject(
            wavefield_over_velocity_rgb(
                eng.recon_snapshots[0], eng.recon_max[0], eng.v_true_vis, scale=3, bg_weight=0.40
            )
        )
        recon_img.stretch_to_fit_width(card_w)
        recon_img.stretch_to_fit_height(card_h)
        recon_img.move_to(r_ctr)

        recon_frame = Rectangle(width=card_w, height=card_h, stroke_color=rcol, stroke_width=2.1).move_to(r_ctr)
        recon_hdr = self._fit_text(
            eng.recon_cutoffs[0][2], 12, rcol, max_width=2.85
        ).move_to([rcx, rcy + 0.5 * card_h + 0.18, 0.0])
        r_sd, r_gd = self._make_anomaly_outlines(r_ctr, card_w, card_h)

        # Beat 1: Play the 2D Time-Domain Wave Movie stopping at it_snap = 136!
        it_tracker = ValueTracker(10.0)

        def update_2d_movie(mob):
            it = int(np.clip(round(it_tracker.get_value()), 0, eng.nt - 1))
            mob.pixel_array[:, :, :3] = wavefield_over_velocity_rgb(
                eng.u_movie_vis[it], eng.wmax_movie, eng.v_true_vis, scale=3
            )

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.add(wf_img)
        self.play(
            Create(l_frame),
            FadeIn(l_hdr),
            FadeIn(l_sub),
            Create(l_salt_dash),
            Create(l_gas_dash),
            FadeIn(l_src_dot),
            FadeIn(l_caption),
            run_time=1.1,
        )

        wf_img.add_updater(update_2d_movie)
        self.play(it_tracker.animate.set_value(float(eng.it_snap)), run_time=2.8, rate_func=linear)
        wf_img.remove_updater(update_2d_movie)
        update_2d_movie(wf_img)

        # Beat 2: Split the 2D wave movie into Static Single-Frequency 2D Helmholtz Fields!
        self.play(GrowArrow(ft_arrow), FadeIn(ft_lbl), run_time=0.7)
        for k in range(3):
            self.play(
                FadeIn(helm_imgs[k]),
                FadeIn(helm_overlays[k]),
                run_time=0.75,
            )

        # Beat 3: Add Helmholtz frequencies back together in Quadrant 4 -> rebuilds the exact moving wave!
        self.play(
            FadeIn(recon_img),
            Create(recon_frame),
            FadeIn(recon_hdr),
            Create(r_sd),
            Create(r_gd),
            run_time=0.8,
        )

        for stage_idx in range(1, len(eng.recon_cutoffs)):
            self.wait(0.65)
            recon_img.pixel_array[:, :, :3] = wavefield_over_velocity_rgb(
                eng.recon_snapshots[stage_idx],
                eng.recon_max[stage_idx],
                eng.v_true_vis,
                scale=3,
                bg_weight=0.42,
            )
            new_hdr = self._fit_text(
                eng.recon_cutoffs[stage_idx][2], 12, GREEN_B, max_width=2.85
            ).move_to([rcx, rcy + 0.5 * card_h + 0.18, 0.0])
            self.play(
                ReplacementTransform(recon_hdr, new_hdr),
                Indicate(recon_frame, color=YELLOW_C, scale_factor=1.03),
                run_time=0.65,
            )
            recon_hdr = new_hdr

        takeaway = self._fit_text(
            "Static 2D Helmholtz maps capture smooth shapes at LOW f and fine rock details at HIGH f — summing them rebuilds any pulse!",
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
    # ACT 4: Why Engineers & Geophysicists Love Helmholtz (Multi-Shot & FWI)
    # -------------------------------------------------------------------------
    def act_4_why_we_use_helmholtz_in_practice(self):
        title = self._fit_text(
            "4. Why We Use the Helmholtz Equation in Practice", 27, GREEN_B
        ).to_edge(UP, buff=0.18)
        subtitle = self._fit_text(
            "Two huge practical wins: solve 100s of boat shots without time-stepping, and focus images from Low -> High frequency!",
            15,
            GREY_B,
            max_width=12.6,
        ).next_to(title, DOWN, buff=0.08)

        eng = self.engine
        pw, ph = 5.75, 3.32
        py = -0.36
        l_cx, r_cx = -3.22, 3.22

        # --- Left Card: Computational Win (1,000 Time Steps vs. A Few Frequencies) ---
        l_card = RoundedRectangle(
            width=pw,
            height=ph,
            corner_radius=0.11,
            fill_color="#0e1624",
            fill_opacity=0.96,
            stroke_color=BLUE_B,
            stroke_width=1.9,
        ).move_to([l_cx, py, 0.0])
        l_hdr = self._fit_text(
            "WIN 1: SKIP THOUSANDS OF TIME STEPS", 15, BLUE_B, max_width=5.3
        ).move_to([l_cx, py + 1.34, 0.0])

        # Top sub-box inside Left Card: Time-Stepping Wave Equation
        t_box = RoundedRectangle(
            width=5.25,
            height=1.12,
            corner_radius=0.08,
            fill_color="#1A1310",
            fill_opacity=0.95,
            stroke_color=ORANGE,
            stroke_width=1.5,
        ).move_to([l_cx, py + 0.48, 0.0])
        t_title = self._fit_text(
            "Time-Domain Wave Equation:", 13, ORANGE, max_width=4.9
        ).move_to([l_cx - 1.05, py + 0.80, 0.0])
        t_steps = self._fit_text(
            "t1 -> t2 -> t3 -> ... -> t1,000   (x 100 Separate Boat Shots!)",
            12,
            WHITE,
            max_width=4.95,
        ).move_to([l_cx, py + 0.45, 0.0])
        t_note = self._fit_text(
            "Must replay the entire movie from scratch for every single shot",
            11,
            GREY_B,
            max_width=4.95,
        ).move_to([l_cx, py + 0.14, 0.0])

        # Bottom sub-box inside Left Card: Frequency-Domain Helmholtz Equation
        f_box = RoundedRectangle(
            width=5.25,
            height=1.28,
            corner_radius=0.08,
            fill_color="#0E2219",
            fill_opacity=0.96,
            stroke_color=GREEN_B,
            stroke_width=1.8,
        ).move_to([l_cx, py - 0.86, 0.0])
        f_title = self._fit_text(
            "Helmholtz Equation:  A(w) U = -S(w)", 13, GREEN_B, max_width=4.9
        ).move_to([l_cx - 0.72, py - 0.44, 0.0])

        f_pills = VGroup(
            self._make_badge("4 Hz", BLUE_B, font_size=11, max_w=1.1),
            self._make_badge("9 Hz", TEAL_A, font_size=11, max_w=1.1),
            self._make_badge("18 Hz", YELLOW_C, font_size=11, max_w=1.1),
            self._fit_text("-->  Factor Matrix ONCE  -->  100 Shots Fast!", 11, WHITE, max_width=3.0),
        ).arrange(RIGHT, buff=0.10).move_to([l_cx, py - 0.86, 0.0])
        if f_pills.width > 5.0:
            f_pills.scale_to_fit_width(5.0).move_to([l_cx, py - 0.86, 0.0])

        f_note = self._fit_text(
            "Pick ONLY the frequencies you need — zero time-stepping!",
            11,
            YELLOW_C,
            max_width=4.95,
        ).move_to([l_cx, py - 1.26, 0.0])

        left_group = VGroup(l_card, l_hdr, t_box, t_title, t_steps, t_note, f_box, f_title, f_pills, f_note)

        # --- Right Card: Multi-Scale Seismic Imaging / FWI (Low -> High Helmholtz Frequencies) ---
        r_card = RoundedRectangle(
            width=pw,
            height=ph,
            corner_radius=0.11,
            fill_color="#0e1624",
            fill_opacity=0.96,
            stroke_color=YELLOW_C,
            stroke_width=1.9,
        ).move_to([r_cx, py, 0.0])
        r_hdr = self._fit_text(
            "WIN 2: MULTI-SCALE SEISMIC IMAGING (LOW -> HIGH f)", 14, YELLOW_C, max_width=5.4
        ).move_to([r_cx, py + 1.34, 0.0])

        vp_w, vp_h = 4.65, 2.02
        vp_ctr = np.array([r_cx, py - 0.04, 0.0])
        fwi_img = ImageMobject(velocity_to_rgb(eng.v_fwi_stages[0], scale=4))
        fwi_img.stretch_to_fit_width(vp_w)
        fwi_img.stretch_to_fit_height(vp_h)
        fwi_img.move_to(vp_ctr)

        vp_frame = Rectangle(width=vp_w, height=vp_h, stroke_color=GREY_A, stroke_width=1.8).move_to(vp_ctr)
        s_dash, g_dash = self._make_anomaly_outlines(vp_ctr, vp_w, vp_h)

        stage_Readout = self._fit_text(
            "Stage 0: Smooth Starting Speed Guess (Missing Salt & Gas)", 12, GREY_A, max_width=5.2
        ).move_to([r_cx, py + 1.06, 0.0])

        stage_tags = [
            ("Start", GREY_B),
            ("+ 4 Hz (Broad)", BLUE_B),
            ("+ 9 Hz (Medium)", TEAL_A),
            ("+ 18 Hz (Sharp!)", GREEN_B),
        ]
        pills_bar = VGroup(
            *[self._make_badge(lbl, col, font_size=11, max_w=1.35) for lbl, col in stage_tags]
        ).arrange(RIGHT, buff=0.12).move_to([r_cx, py - 1.30, 0.0])
        if pills_bar.width > 5.35:
            pills_bar.scale_to_fit_width(5.35).move_to([r_cx, py - 1.30, 0.0])

        # Beat 1: Reveal Win 1 (Left) and Starting Model of Win 2 (Right)
        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(FadeIn(left_group), FadeIn(r_card), FadeIn(r_hdr), run_time=1.2)
        self.play(
            FadeIn(fwi_img),
            Create(vp_frame),
            Create(s_dash),
            Create(g_dash),
            FadeIn(stage_Readout),
            FadeIn(pills_bar),
            run_time=1.0,
        )

        # Beat 2: Step smoothly from Start -> Low 4 Hz -> Mid 9 Hz -> High 18 Hz Helmholtz FWI!
        stage_descriptions = [
            ("Stage 0: Smooth Starting Speed Guess", GREY_A),
            ("1. Solve 4 Hz Helmholtz: Broad waves find big shapes (no cycle-skip!)", BLUE_B),
            ("2. Add 9 Hz Helmholtz: Medium ripples tighten salt & gas boundaries", TEAL_A),
            ("3. Add 18 Hz Helmholtz: Fine ripples lock in sharp rock speeds!", GREEN_B),
        ]
        blend_tr = ValueTracker(0.0)

        for s_idx in range(1, 4):
            v_prev = eng.v_fwi_stages[s_idx - 1]
            v_next = eng.v_fwi_stages[s_idx]
            blend_tr.set_value(0.0)

            def _make_blend_updater(va=v_prev, vb=v_next):
                def _upd(mob):
                    a = float(np.clip(blend_tr.get_value(), 0.0, 1.0))
                    v_cur = (1.0 - a) * va + a * vb
                    mob.pixel_array[:, :, :3] = velocity_to_rgb(v_cur, scale=4)

                return _upd

            upd_fn = _make_blend_updater()
            new_readout = self._fit_text(
                stage_descriptions[s_idx][0], 12, stage_descriptions[s_idx][1], max_width=5.3
            ).move_to([r_cx, py + 1.06, 0.0])

            fwi_img.add_updater(upd_fn)
            self.play(
                blend_tr.animate.set_value(1.0),
                ReplacementTransform(stage_Readout, new_readout),
                Indicate(pills_bar[s_idx], color=YELLOW_C, scale_factor=1.08),
                vp_frame.animate.set_stroke(color=stage_descriptions[s_idx][1], width=2.1),
                run_time=1.35,
                rate_func=smooth,
            )
            fwi_img.remove_updater(upd_fn)
            upd_fn(fwi_img)
            stage_Readout = new_readout
            self.wait(0.55)

        # Closing Summary Banner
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
                "THE HELMHOLTZ EQUATION:   Factor out the single-frequency clock to turn long wave movies into fast spatial puzzles!",
                15,
                YELLOW_C,
                max_width=12.0,
            ),
        )
        summary_strip[1].move_to(summary_strip[0])
        summary_strip.move_to([0.0, -3.32, 0.0])

        self.play(FadeIn(summary_strip, shift=UP * 0.08), run_time=0.9)
        self.wait(3.2)
