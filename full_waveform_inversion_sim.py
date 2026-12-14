"""General-audience animation: Full Waveform Inversion (FWI) — Matching Every Wiggle.

Connects back to ``two_trace_approaches_sim.py`` (Approach 1: The Wave Equation
Approach) and ``seismic_migration_sim.py`` (2D Forward & Rewound Wave Movies) to
explain how Full Waveform Inversion turns raw surface wiggle recordings directly
into a sharp underground rock-speed map.

Story arc (``FullWaveformInversionSim``):
1. **Matching Every Wiggle, Not Just Arrival Times**: Runs a true 2D acoustic
   finite-difference simulation through a smooth starting speed guess and compares
   the simulated wiggles at R1-R10 against the real recorded wiggles, revealing
   both missing echoes and shifted arrival timing (the wiggle mismatch).
2. **Inside One FWI Step (Rewinding Only the Wiggle Errors)**: Sends the forward
   simulated wave down while rewinding *only* the R1-R10 wiggle mismatch errors
   backward in time. Where the forward wave and rewound error wave collide, FWI
   builds a 2D Speed Update Map showing where rock speed must go faster or slower.
3. **The Iterative FWI Loop (Watching the Underground Snap Into Focus)**: Runs a
   real multi-shot 2D finite-difference FWI loop across 12 iterations, morphing
   the blurry starting guess into a sharp velocity map (revealing a fast shallow
   salt lens and a slow gas-sand pocket) as simulated wiggles lock onto the real
   data and total mismatch drops near zero.
4. **The Catch & The Payoff (Cycle Skipping & Tomography + FWI)**: Visualizes the
   "half-a-wiggle" cycle-skipping trap (locking onto the wrong peak when the
   starting speed is too far off), shows how smooth Tomography + low bass notes
   prevent it, and contrasts smooth Ray Tomography against sharp FWI.

Render command:
    manim -pql full_waveform_inversion_sim.py FullWaveformInversionSim
"""

from manim import *
import numpy as np


# =============================================================================
# PURE-NUMPY SMOOTHING & COLORMAP HELPERS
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


def _inv_helmholtz_2d(arr: np.ndarray, k0: float = 0.20) -> np.ndarray:
    """2D Sobolev / Gauss-Newton normal-operator preconditioner (-Laplacian + k0^2)^(-1).

    Compensates the Ricker wavelet's second-derivative (-d_tt) band-limited filter
    so reflection + diving adjoint gradients recover solid rock-speed bodies cleanly.
    """
    h, w = arr.shape
    ky = 2.0 * np.pi * np.fft.fftfreq(h)[:, None]
    kx = 2.0 * np.pi * np.fft.rfftfreq(w)[None, :]
    spec = np.fft.rfft2(arr - np.mean(arr))
    return np.fft.irfft2(spec / (kx ** 2 + ky ** 2 + k0 ** 2), s=(h, w)).real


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


def velocity_to_rgb(v_kms: np.ndarray, vmin: float = 1.72, vmax: float = 3.35, scale: int = 4) -> np.ndarray:
    """Maps a 2D rock-speed field (km/s) to a high-contrast dark-theme geophysical palette.

    Color progression (low -> mid -> high speed):
      1.72 km/s (slow gas pocket)  : luminous cyan    (#24D6F2)
      2.02 km/s (ocean water)      : deep ocean blue  (#133E6C)
      2.42 km/s (background shale) : dark slate teal  (#1C585E)
      2.90 km/s (deeper rock)      : warm bronze      (#9E742A)
      3.35 km/s (fast salt lens)   : bright gold      (#F8A826)
    """
    up = _bilinear_upsample(v_kms.astype(np.float32), scale=scale)
    u = np.clip((up - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)

    stops = np.array([0.0, 0.19, 0.44, 0.73, 1.0], dtype=np.float32)
    r_s = np.array([36.0, 19.0, 28.0, 158.0, 248.0], dtype=np.float32)
    g_s = np.array([214.0, 62.0, 88.0, 116.0, 168.0], dtype=np.float32)
    b_s = np.array([242.0, 108.0, 94.0, 42.0, 38.0], dtype=np.float32)

    r = np.interp(u, stops, r_s)
    g = np.interp(u, stops, g_s)
    b = np.interp(u, stops, b_s)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def wavefield_over_velocity_rgb(
    wave: np.ndarray,
    wmax: float,
    v_kms: np.ndarray,
    vmin: float = 1.80,
    vmax: float = 3.35,
    scale: int = 4,
) -> np.ndarray:
    """Blends a live 2D wavefield cleanly over a dimmed velocity background."""
    base = velocity_to_rgb(v_kms, vmin=vmin, vmax=vmax, scale=scale).astype(np.float32) * 0.52
    up_w = _bilinear_upsample(wave.astype(np.float32), scale=scale)
    norm = np.clip(up_w / (wmax + 1e-8), -1.0, 1.0)
    pos = np.clip(norm, 0.0, 1.0)
    neg = np.clip(-norm, 0.0, 1.0)

    r = np.clip(base[:, :, 0] + 235.0 * pos, 0.0, 255.0)
    g = np.clip(base[:, :, 1] + 95.0 * pos + 165.0 * neg, 0.0, 255.0)
    b = np.clip(base[:, :, 2] + 235.0 * neg, 0.0, 255.0)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def signed_field_to_rgb(field: np.ndarray, vmax: float, mask: np.ndarray = None, scale: int = 3) -> np.ndarray:
    """Maps a signed 2D wavefield or speed-update gradient to Cyan-Dark-Gold/Red RGB."""
    up = _bilinear_upsample(field.astype(np.float32), scale=scale)
    norm = np.clip(up / (vmax + 1e-8), -1.0, 1.0)
    pos = np.clip(norm, 0.0, 1.0)
    neg = np.clip(-norm, 0.0, 1.0)

    r = 14.0 + 236.0 * pos
    g = 20.0 + 135.0 * pos + 150.0 * neg
    b = 32.0 + 15.0 * pos + 215.0 * neg

    if mask is not None:
        m_up = _bilinear_upsample(mask.astype(np.float32), scale=scale) > 0.4
        r = np.where(m_up, np.clip(r + 34.0, 0, 255), r)
        g = np.where(m_up, np.clip(g + 38.0, 0, 255), g)
        b = np.where(m_up, np.clip(b + 20.0, 0, 255), b)

    return np.stack([r, g, b], axis=-1).astype(np.uint8)


# =============================================================================
# 2D FINITE-DIFFERENCE FULL WAVEFORM INVERSION (FWI) ENGINE
# =============================================================================
class FWISimulationEngine:
    """Precomputes real 2D acoustic finite-difference wavefields & multi-shot FWI updates.

    Everything displayed on screen — forward wavefields, observed vs. predicted R1-R10
    wiggle traces, time-reversed residual wavefields, adjoint sensitivity kernels,
    and 16 iterative velocity updates — is produced directly by the 2D wave equation.
    """

    def __init__(
        self,
        nx: int = 80,
        nz: int = 52,
        nt: int = 195,
        pad: int = 22,
        sponge_w: int = 16,
        n_iter: int = 12,
    ):
        self.nx = nx
        self.nz = nz
        self.nt = nt
        self.pad = pad
        self.sponge_w = sponge_w
        self.n_iter = n_iter
        self.nx_p = nx + 2 * pad
        self.nz_p = nz + pad
        self.n_rec = 10

        # Isotropic physical viewport (dx == dz, H = 1.0, W / H = 79 / 51 ~ 1.549)
        self.H = 1.0
        self.W = (nx - 1) / (nz - 1)
        self.dx = self.H / (nz - 1)

        self.x_full = (np.arange(self.nx_p) - (pad + (nx - 1) / 2.0)) * self.dx
        self.z_full = np.arange(self.nz_p) * self.dx
        self.X_f, self.Z_f = np.meshgrid(self.x_full, self.z_full)

        self.x_vis = self.x_full[pad : pad + nx]
        self.z_vis = self.z_full[:nz]
        self.X_vis, self.Z_vis = np.meshgrid(self.x_vis, self.z_vis)

        # Surface acquisition geometry (center shot for Acts 1-2; 7-shot array for FWI in Act 3)
        self.src_z = 2
        self.rec_z = 2
        self.center_src_vis = nx // 2
        self.rec_x_vis = np.linspace(7, nx - 8, self.n_rec, dtype=int)
        self.shot_xs_vis = np.linspace(5, nx - 6, 7, dtype=int)
        self.n_shots = len(self.shot_xs_vis)

        # Quadratic absorbing sponge on left, right, and bottom boundaries
        self.damp = self._build_sponge_mask(sponge_w=sponge_w, max_damp=0.095)

        # Source Ricker wavelet (f0 chosen so initial phase error < 1/2 cycle -> true FWI convergence!)
        it_arr = np.arange(self.nt, dtype=np.float64)
        t_src, f0 = 25.0, 0.027
        arg = (np.pi * f0 * (it_arr - t_src)) ** 2
        self.wavelet = np.where(it_arr < 76, 2.6 * (1.0 - 2.0 * arg) * np.exp(-arg), 0.0)

        # Build initial smooth guess c_init(x,z) and hidden true Earth c_true(x,z)
        self._build_velocity_models()

        # Precompute homogeneous water wavefield so direct surface blasts cancel cleanly
        _, self.surf_water_shots = self._forward_multi_shot(self.c_water_grid)

        # True observed multi-shot surface data (our ONLY clue!)
        _, surf_true_shots = self._forward_multi_shot(self.c_true)
        self.obs_scat_shots = surf_true_shots - self.surf_water_shots

        # Center-shot detailed wavefield & R1-R10 histories for Act 1 & Act 2
        self._run_center_shot_diagnostics()

        # Run genuine 12-iteration 7-shot 2D finite-difference FWI loop for Act 3!
        self._run_multishot_fwi_loop()

    def c_to_kms(self, c_arr: np.ndarray) -> np.ndarray:
        """Linearly maps Courant number c in [0.305, 0.520] to rock speed in [1.72, 3.35] km/s."""
        return 1.72 + ((c_arr - 0.305) / (0.520 - 0.305)) * (3.35 - 1.72)

    def _build_sponge_mask(self, sponge_w: int, max_damp: float) -> np.ndarray:
        damp = np.ones((self.nz_p, self.nx_p), dtype=np.float64)
        for i in range(sponge_w):
            w = ((sponge_w - i) / sponge_w) ** 2
            fac = 1.0 - max_damp * w
            damp[:, i] *= fac
            damp[:, self.nx_p - 1 - i] *= fac
            damp[self.nz_p - 1 - i, :] *= fac
        return damp

    def _build_velocity_models(self):
        """Builds smooth starting velocity c_init and true 2D target model c_true."""
        self.c_water_val = 0.345
        self.c_water_grid = np.full((self.nz_p, self.nx_p), self.c_water_val, dtype=np.float64)

        sea_step = 0.5 * (1.0 + np.tanh((self.Z_f - 0.13) / 0.020))
        deep_arch = 0.78 - 0.045 * np.exp(-((self.X_f / 0.55) ** 2))
        deep_step = 0.5 * (1.0 + np.tanh((self.Z_f - deep_arch) / 0.022))

        # Smooth starting model (e.g., from Ray Tomography): water + smooth depth ramp + deep regional base
        self.c_init = (
            self.c_water_val
            + sea_step * (0.036 + 0.060 * np.clip((self.Z_f - 0.13) / 0.85, 0.0, 1.0))
            + 0.042 * deep_step
        )

        # Hidden Anomaly 1: Fast Shallow Salt / Carbonate Lens on the left-center (+0.115 Courant -> ~3.28 km/s)
        r_salt = ((self.X_f + 0.28) / 0.26) ** 2 + ((self.Z_f - 0.35) / 0.105) ** 2
        self.salt_body = np.exp(-(r_salt ** 1.75))

        # Hidden Anomaly 2: Low-Speed Gas-Sand Pocket on the right-center (-0.096 Courant -> ~1.75 km/s)
        r_gas = ((self.X_f - 0.28) / 0.25) ** 2 + ((self.Z_f - 0.41) / 0.105) ** 2
        self.gas_body = np.exp(-(r_gas ** 1.75))

        self.c_true = np.clip(
            self.c_init + 0.115 * self.salt_body - 0.096 * self.gas_body,
            0.305,
            0.522,
        )

        # Visible-viewport km/s maps & subtle boundary contour masks for overlays
        self.v_init_vis = self.c_to_kms(self.c_init[: self.nz, self.pad : self.pad + self.nx])
        self.v_true_vis = self.c_to_kms(self.c_true[: self.nz, self.pad : self.pad + self.nx])

        salt_vis = self.salt_body[: self.nz, self.pad : self.pad + self.nx]
        gas_vis = self.gas_body[: self.nz, self.pad : self.pad + self.nx]
        self.anomaly_outline_mask = ((salt_vis > 0.34) & (salt_vis < 0.58)) | (
            (gas_vis > 0.34) & (gas_vis < 0.58)
        )

        # Subsurface update taper mask (keeps known water layer fixed during FWI updates)
        z_taper = np.clip((self.Z_f - 0.16) / 0.06, 0.0, 1.0)
        x_taper = np.ones_like(self.X_f)
        ap_margin = self.pad - 3
        for i in range(ap_margin):
            w = np.sin(0.5 * np.pi * (i / max(1, ap_margin))) ** 2
            x_taper[:, i] = w
            x_taper[:, self.nx_p - 1 - i] = w
        z_bot_margin = self.pad
        for j in range(z_bot_margin):
            w = np.sin(0.5 * np.pi * (j / max(1, z_bot_margin))) ** 2
            z_taper[self.nz_p - 1 - j, :] *= w
        self.update_mask = z_taper * x_taper

    @staticmethod
    def _laplacian_batch(u: np.ndarray) -> np.ndarray:
        """Vectorized 5-point 2D Laplacian across all shots simultaneously: shape (S, nz_p, nx_p)."""
        lap = np.zeros_like(u)
        lap[:, 1:-1, 1:-1] = (
            u[:, 1:-1, 2:]
            + u[:, 1:-1, :-2]
            + u[:, 2:, 1:-1]
            + u[:, :-2, 1:-1]
            - 4.0 * u[:, 1:-1, 1:-1]
        )
        return lap

    def _forward_multi_shot(self, c_model: np.ndarray, store_utt: bool = False):
        """Propagates all 7 surface shots simultaneously in vectorized float32 3D NumPy."""
        s_cnt = self.n_shots
        c2 = (c_model.astype(np.float32) ** 2)[None, :, :]
        damp3 = self.damp.astype(np.float32)[None, :, :]
        shot_cols = self.shot_xs_vis + self.pad
        shot_idx = np.arange(s_cnt)

        u = np.zeros((s_cnt, self.nz_p, self.nx_p), dtype=np.float32)
        u_prev = np.zeros_like(u)
        surf = np.zeros((s_cnt, self.nt, self.nx_p), dtype=np.float32)
        utt_hist = np.zeros((self.nt, s_cnt, self.nz_p, self.nx_p), dtype=np.float32) if store_utt else None

        for it in range(self.nt):
            lap = self._laplacian_batch(u)
            u_next = (2.0 * u - u_prev + c2 * lap) * damp3
            if self.wavelet[it] != 0.0:
                u_next[shot_idx, self.src_z, shot_cols] += np.float32(self.wavelet[it])
            if store_utt:
                utt_hist[it] = u_next - 2.0 * u + u_prev
            u_prev, u = u, u_next
            surf[:, it, :] = u[:, self.rec_z, :]

        return utt_hist, surf

    def _extract_center_r10(self, c_model: np.ndarray) -> np.ndarray:
        """Extracts center-shot R1-R10 scattered wiggle traces directly from shot #3 (center shot!)."""
        center_s = self.n_shots // 2
        _, surf = self._forward_multi_shot_single(c_model, int(self.shot_xs_vis[center_s]))
        rec_cols = self.rec_x_vis + self.pad
        return (surf[:, rec_cols] - self.surf_water_shots[center_s, :, :][:, rec_cols]).T

    def _forward_multi_shot_single(self, c_model: np.ndarray, sx_vis: int):
        c2 = (c_model.astype(np.float32) ** 2)[None, :, :]
        damp3 = self.damp.astype(np.float32)[None, :, :]
        sx = sx_vis + self.pad
        u = np.zeros((1, self.nz_p, self.nx_p), dtype=np.float32)
        u_prev = np.zeros_like(u)
        surf = np.zeros((self.nt, self.nx_p), dtype=np.float32)
        for it in range(self.nt):
            u_next = (2.0 * u - u_prev + c2 * self._laplacian_batch(u)) * damp3
            if self.wavelet[it] != 0.0:
                u_next[0, self.src_z, sx] += np.float32(self.wavelet[it])
            u_prev, u = u, u_next
            surf[it] = u[0, self.rec_z, :]
        return u, surf

    def _run_center_shot_diagnostics(self):
        """Precomputes Act 1 & Act 2 full 2D wavefield movies and 1-shot FWI adjoint update."""
        c2_init = (self.c_init.astype(np.float32) ** 2)[None, :, :]
        c2_true = (self.c_true.astype(np.float32) ** 2)[None, :, :]
        c2_w = (self.c_water_grid.astype(np.float32) ** 2)[None, :, :]
        damp3 = self.damp.astype(np.float32)[None, :, :]
        sx = self.center_src_vis + self.pad
        rec_cols = self.rec_x_vis + self.pad

        u0 = np.zeros((1, self.nz_p, self.nx_p), dtype=np.float32)
        u0_p = np.zeros_like(u0)
        ut = np.zeros_like(u0)
        ut_p = np.zeros_like(u0)
        uw = np.zeros_like(u0)
        uw_p = np.zeros_like(u0)

        self.fwd_init_vis = np.zeros((self.nt, self.nz, self.nx), dtype=np.float32)
        utt_init_vis = np.zeros((self.nt, self.nz, self.nx), dtype=np.float32)
        res_surf_full = np.zeros((self.nt, self.nx_p), dtype=np.float32)

        tr_obs = np.zeros((self.n_rec, self.nt), dtype=np.float32)
        tr_init = np.zeros((self.n_rec, self.nt), dtype=np.float32)

        for it in range(self.nt):
            u0_n = (2.0 * u0 - u0_p + c2_init * self._laplacian_batch(u0)) * damp3
            ut_n = (2.0 * ut - ut_p + c2_true * self._laplacian_batch(ut)) * damp3
            uw_n = (2.0 * uw - uw_p + c2_w * self._laplacian_batch(uw)) * damp3
            if self.wavelet[it] != 0.0:
                w_it = np.float32(self.wavelet[it])
                u0_n[0, self.src_z, sx] += w_it
                ut_n[0, self.src_z, sx] += w_it
                uw_n[0, self.src_z, sx] += w_it

            utt_init_vis[it] = (u0_n - 2.0 * u0 + u0_p)[0, : self.nz, self.pad : self.pad + self.nx]

            u0_p, u0 = u0, u0_n
            ut_p, ut = ut, ut_n
            uw_p, uw = uw, uw_n

            # Blend incident + amplified scattered field so echoes show clearly in Act 1 movie
            scat0 = u0[0] - uw[0]
            self.fwd_init_vis[it] = (0.55 * uw[0] + 2.8 * scat0)[: self.nz, self.pad : self.pad + self.nx]

            tr_init[:, it] = scat0[self.rec_z, rec_cols]
            tr_obs[:, it] = (ut[0] - uw[0])[self.rec_z, rec_cols]
            res_surf_full[it, :] = u0[0, self.rec_z, :] - ut[0, self.rec_z, :]

        self.trace_scale = float(np.max(np.abs(tr_obs))) + 1e-8
        self.traces_obs = (tr_obs / self.trace_scale).astype(np.float32)
        self.traces_init = (tr_init / self.trace_scale).astype(np.float32)
        self.traces_res_init = self.traces_init - self.traces_obs

        # Backpropagate the waveform residual backward in time (t = T -> 0) for Act 2!
        q = np.zeros((1, self.nz_p, self.nx_p), dtype=np.float32)
        q_p = np.zeros_like(q)
        ap_lo = self.sponge_w
        ap_hi = self.nx_p - self.sponge_w

        self.adj_res_vis = np.zeros((self.nt, self.nz, self.nx), dtype=np.float32)
        for it in range(self.nt - 1, -1, -1):
            q_n = (2.0 * q - q_p + c2_init * self._laplacian_batch(q)) * damp3
            q_n[0, self.rec_z, ap_lo:ap_hi] += 0.55 * res_surf_full[it, ap_lo:ap_hi]
            q_p, q = q, q_n
            self.adj_res_vis[it] = q[0, : self.nz, self.pad : self.pad + self.nx]

        # Accumulate live Speed Update direction (-grad = -2/c * sum utt * q) as t rewinds T -> 0!
        # Positive (+Gold) = Speed Up (Fast Salt Lens), Negative (-Cyan) = Slow Down (Gas Pocket)!
        c_vis = self.c_init[: self.nz, self.pad : self.pad + self.nx]
        mask_vis = self.update_mask[: self.nz, self.pad : self.pad + self.nx]
        s_illum = np.sum(utt_init_vis.astype(np.float64) ** 2, axis=0)
        q_illum = np.sum(self.adj_res_vis.astype(np.float64) ** 2, axis=0)
        denom = np.sqrt(s_illum * q_illum)
        eps = 0.14 * float(np.max(denom)) + 1e-10

        self.grad_cum_vis = np.zeros((self.nt, self.nz, self.nx), dtype=np.float32)
        acc = np.zeros((self.nz, self.nx), dtype=np.float64)
        for it in range(self.nt - 1, -1, -1):
            acc -= (2.0 / c_vis) * utt_init_vis[it].astype(np.float64) * self.adj_res_vis[it].astype(np.float64)
            precond = _inv_helmholtz_2d((acc / (denom + eps)) * mask_vis, k0=0.22)
            step_map = _gaussian_smooth_2d(precond * mask_vis, sigma=1.10)
            self.grad_cum_vis[it] = step_map.astype(np.float32)

    def _run_multishot_fwi_loop(self):
        """Runs 12 iterations of genuine 7-shot multiscale 2D finite-difference FWI."""
        c_curr = self.c_init.copy()
        ap_lo = self.sponge_w
        ap_hi = self.nx_p - self.sponge_w
        damp3 = self.damp.astype(np.float32)[None, :, :]
        center_s = self.n_shots // 2
        rec_cols = self.rec_x_vis + self.pad

        self.v_iters_vis = np.zeros((self.n_iter + 1, self.nz, self.nx), dtype=np.float32)
        self.traces_iters = np.zeros((self.n_iter + 1, self.n_rec, self.nt), dtype=np.float32)
        self.misfit_pct = np.zeros(self.n_iter + 1, dtype=np.float64)

        # Multiscale Sobolev wavenumber + spatial smoothing schedule: broad bodies first -> sharp edges later
        k0_sched = np.linspace(0.18, 0.38, self.n_iter)
        sigmas = np.linspace(2.0, 0.65, self.n_iter)
        prev_dir = np.zeros_like(c_curr)

        for k in range(self.n_iter + 1):
            self.v_iters_vis[k] = self.c_to_kms(
                c_curr[: self.nz, self.pad : self.pad + self.nx]
            ).astype(np.float32)

            utt_hist, surf_pred = self._forward_multi_shot(c_curr, store_utt=(k < self.n_iter))
            pred_scat = surf_pred - self.surf_water_shots

            # Center shot (index center_s) is strictly shot_xs_vis[3] == nx // 2 -> reuse directly!
            tr_k = pred_scat[center_s, :, :][:, rec_cols].T / self.trace_scale
            self.traces_iters[k] = tr_k.astype(np.float32)

            res_shots = pred_scat - self.obs_scat_shots
            res_ap = res_shots[:, :, ap_lo:ap_hi]
            loss = float(np.sum(res_ap.astype(np.float64) ** 2))
            if k == 0:
                loss0 = loss + 1e-12
            self.misfit_pct[k] = 100.0 * (loss / loss0)

            if k == self.n_iter:
                break

            # Multi-shot adjoint backpropagation of surface waveform residuals
            c2 = (c_curr.astype(np.float32) ** 2)[None, :, :]
            q = np.zeros((self.n_shots, self.nz_p, self.nx_p), dtype=np.float32)
            q_prev = np.zeros_like(q)
            grad_num = np.zeros((self.nz_p, self.nx_p), dtype=np.float64)
            s_illum = np.zeros((self.nz_p, self.nx_p), dtype=np.float64)
            q_illum = np.zeros((self.nz_p, self.nx_p), dtype=np.float64)

            for it in range(self.nt - 1, -1, -1):
                q_next = (2.0 * q - q_prev + c2 * self._laplacian_batch(q)) * damp3
                q_next[:, self.rec_z, ap_lo:ap_hi] += res_shots[:, it, ap_lo:ap_hi]
                q_prev, q = q, q_next

                utt_t = utt_hist[it]
                # Exact negative gradient = steepest-descent velocity update direction!
                grad_num -= np.sum((utt_t * q).astype(np.float64), axis=0)
                s_illum += np.sum((utt_t ** 2).astype(np.float64), axis=0)
                q_illum += np.sum((q ** 2).astype(np.float64), axis=0)

            hess_diag = np.sqrt(s_illum * q_illum)
            eps_ill = 0.08 * float(np.max(hess_diag)) + 1e-12
            raw_dir = (2.0 / c_curr) * (grad_num / (hess_diag + eps_ill)) * self.update_mask
            gn_dir = _inv_helmholtz_2d(raw_dir, k0=float(k0_sched[k])) * self.update_mask
            smooth_dir = _gaussian_smooth_2d(gn_dir, sigma=float(sigmas[k])) * self.update_mask

            search_dir = smooth_dir + (0.25 * prev_dir if k > 0 else 0.0)
            max_d = float(np.max(np.abs(search_dir))) + 1e-12
            unit_dir = search_dir / max_d

            # Exact 2-point parabolic step-size estimation along unit_dir!
            eps_probe = 0.024 if k < 5 else 0.015
            c_probe = np.clip(c_curr + eps_probe * unit_dir, 0.302, 0.525)
            _, s_probe = self._forward_multi_shot(c_probe, store_utt=False)
            d_pred_probe = (s_probe - self.surf_water_shots)[:, :, ap_lo:ap_hi]
            delta_d = (d_pred_probe - pred_scat[:, :, ap_lo:ap_hi]).astype(np.float64)
            denom_ls = float(np.sum(delta_d ** 2)) + 1e-14
            numer_ls = -float(np.sum(res_ap.astype(np.float64) * delta_d))
            opt_alpha = float(np.clip((numer_ls / denom_ls) * eps_probe, 0.0, 0.065))

            if opt_alpha > 1e-5:
                c_try = np.clip(c_curr + opt_alpha * unit_dir, 0.302, 0.525)
                c_curr = c_try
                prev_dir = unit_dir
            else:
                prev_dir = np.zeros_like(c_curr)


# =============================================================================
# MAIN MANIM PRESENTATION SCENE
# =============================================================================
class FullWaveformInversionSim(Scene):
    """Plain-language 4-act visual explanation of Full Waveform Inversion (FWI)."""

    def construct(self):
        self.camera.background_color = "#0b0f17"
        self.engine = FWISimulationEngine()

        self.act_1_matching_every_wiggle()
        self._clear_stage()

        self.act_2_rewinding_the_wiggle_errors()
        self._clear_stage()

        self.act_3_iterative_fwi_convergence()
        self._clear_stage()

        self.act_4_cycle_skipping_and_payoff()

    # -------------------------------------------------------------------------
    # Shared scene helpers (compatible with seismic_presentation._StorySceneProxy)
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

    def _build_anomaly_ellipse_outlines(
        self, center: np.ndarray, pw: float, ph: float, salt_col=YELLOW_C, gas_col=TEAL_A
    ) -> tuple[VMobject, VMobject]:
        """Dashed physical-space outlines of the true Fast Salt Lens & Slow Gas Pocket."""
        ang = np.linspace(0.0, 2.0 * np.pi, 90)
        s_pts = [
            self._phys_to_screen(-0.28 + 0.22 * float(np.cos(a)), 0.35 + 0.09 * float(np.sin(a)), center, pw, ph)
            for a in ang
        ]
        g_pts = [
            self._phys_to_screen(0.28 + 0.21 * float(np.cos(a)), 0.43 + 0.086 * float(np.sin(a)), center, pw, ph)
            for a in ang
        ]
        salt_dash = DashedVMobject(
            VMobject().set_points_as_corners(s_pts), num_dashes=22, dashed_ratio=0.6
        ).set_stroke(color=salt_col, width=2.2)
        gas_dash = DashedVMobject(
            VMobject().set_points_as_corners(g_pts), num_dashes=22, dashed_ratio=0.6
        ).set_stroke(color=gas_col, width=2.2)
        return salt_dash, gas_dash

    def _make_surface_sensors(self, center: np.ndarray, pw: float, ph: float, include_shot: bool = True) -> VGroup:
        """Builds R1-R10 surface hydrophone triangles (and optional red shot dot) along panel top."""
        grp = VGroup()
        for idx, rx_v in enumerate(self.engine.rec_x_vis):
            gx = center[0] - pw / 2 + (rx_v / (self.engine.nx - 1)) * pw
            gy = center[1] + ph / 2 + 0.06
            col = YELLOW_C if idx < 2 else TEAL_A
            tri = RegularPolygon(n=3, fill_color=col, fill_opacity=1.0, stroke_color=WHITE, stroke_width=0.9)
            tri.scale(0.075).rotate(PI).move_to([gx, gy, 0])
            grp.add(tri)
        if include_shot:
            grp.add(Dot([center[0], center[1] + ph / 2 - 0.08, 0], radius=0.08, color=RED_B))
        return grp

    def _build_velocity_colorbar(self, center: np.ndarray, width: float = 4.5, height: float = 0.16) -> VGroup:
        """Builds a compact horizontal rock-speed legend bar (1.8 km/s Slow -> 3.4 km/s Fast)."""
        grad_row = np.linspace(1.80, 3.35, 160, dtype=np.float32)[None, :]
        grad_arr = np.repeat(grad_row, 10, axis=0)
        bar_img = ImageMobject(velocity_to_rgb(grad_arr, scale=1))
        bar_img.stretch_to_fit_width(width)
        bar_img.stretch_to_fit_height(height)
        bar_img.move_to(center)

        border = Rectangle(width=width, height=height, stroke_color=GREY_B, stroke_width=1.2).move_to(center)
        slow_lbl = self._fit_text("1.8 km/s (Slow)", 11, TEAL_A).next_to(border, LEFT, buff=0.10)
        fast_lbl = self._fit_text("3.4 km/s (Fast)", 11, ORANGE).next_to(border, RIGHT, buff=0.10)
        return Group(bar_img, border, slow_lbl, fast_lbl)

    # -------------------------------------------------------------------------
    # ACT 1: Matching Every Wiggle, Not Just Arrival Times
    # -------------------------------------------------------------------------
    def act_1_matching_every_wiggle(self):
        title = self._fit_text(
            "1. Full Waveform Inversion (FWI): Matching Every Wiggle", 28, BLUE_B
        ).to_edge(UP, buff=0.20)
        subtitle = self._fit_text(
            "Instead of picking just arrival times, FWI simulates the 2D wave movie and compares EVERY recorded wiggle!",
            16, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.08)

        pw, ph = 5.32, 3.48
        py = -0.46
        wf_center = np.array([-3.42, py, 0.0])
        tr_center = np.array([3.42, py, 0.0])

        # Left Panel: Smooth Starting Speed Guess + Live 2D Wave Movie
        wf_frame = Rectangle(width=pw, height=ph, stroke_color=BLUE_B, stroke_width=2.0).move_to(wf_center)
        wf_hdr = self._fit_text("OUR STARTING SPEED GUESS (Smooth Map)", 15, BLUE_B, max_width=5.3).move_to(
            [wf_center[0], py + ph / 2 + 0.62, 0]
        )
        wf_sub = self._fit_text("Missing hidden fast salt & slow gas — let's simulate a shot!", 13, GREY_B, max_width=5.3).move_to(
            [wf_center[0], py + ph / 2 + 0.34, 0]
        )

        sensors = self._make_surface_sensors(wf_center, pw, ph, include_shot=True)
        cbar = self._build_velocity_colorbar(np.array([wf_center[0], py - ph / 2 - 0.24, 0]), width=2.85, height=0.14)

        wmax_fwd = float(np.percentile(np.abs(self.engine.fwd_init_vis), 99.2))
        wf_img = ImageMobject(
            wavefield_over_velocity_rgb(self.engine.fwd_init_vis[0], wmax_fwd, self.engine.v_init_vis, scale=4)
        )
        wf_img.stretch_to_fit_width(pw)
        wf_img.stretch_to_fit_height(ph)
        wf_img.move_to(wf_center)

        salt_ghost, gas_ghost = self._build_anomaly_ellipse_outlines(wf_center, pw, ph, YELLOW_C, TEAL_A)
        ghost_lbl_s = self._fit_text("Hidden Fast Lens?", 12, YELLOW_C).move_to(
            self._phys_to_screen(-0.28, 0.35, wf_center, pw, ph)
        )
        ghost_lbl_g = self._fit_text("Hidden Gas Pocket?", 12, TEAL_A).move_to(
            self._phys_to_screen(0.28, 0.43, wf_center, pw, ph)
        )

        # Right Panel: 10 Surface Wiggle Traces — Real Recorded (Yellow) vs Simulated Guess (Blue)
        tr_frame = Rectangle(
            width=pw, height=ph, fill_color="#0e1420", fill_opacity=0.95,
            stroke_color=GREY_B, stroke_width=1.8,
        ).move_to(tr_center)
        tr_hdr = self._fit_text("SURFACE WIGGLES (R1 - R10): Real vs. Simulated", 15, YELLOW_C, max_width=5.3).move_to(
            [tr_center[0], py + ph / 2 + 0.62, 0]
        )
        tr_sub = self._fit_text("Yellow = Real Boat Data   |   Blue = Simulated From Guess", 13, GREY_B, max_width=5.3).move_to(
            [tr_center[0], py + ph / 2 + 0.34, 0]
        )

        col_spacing = pw / (self.engine.n_rec + 1)
        top_y = tr_center[1] + ph / 2 - 0.32
        usable_h = ph - 0.42
        its_full = np.arange(0, self.engine.nt, 2)
        ys_full = top_y - (its_full / (self.engine.nt - 1)) * usable_h

        baselines = VGroup()
        r_headers = VGroup()
        obs_curves = VGroup()
        sim_curves = VGroup()
        err_ribbons = VGroup()

        amp_gain = col_spacing * 0.64
        for r in range(self.engine.n_rec):
            tx = tr_center[0] - pw / 2 + (r + 1) * col_spacing
            baselines.add(Line([tx, top_y, 0], [tx, top_y - usable_h, 0], color=GREY_D, stroke_width=0.9))
            r_headers.add(self._fit_text(f"R{r + 1}", 11, YELLOW_C).move_to([tx, top_y + 0.16, 0]))

            xs_obs = tx + np.clip(self.engine.traces_obs[r, its_full], -1.15, 1.15) * amp_gain
            obs_curves.add(
                VMobject(stroke_color=YELLOW_C, stroke_width=2.1, stroke_opacity=0.92).set_points_as_corners(
                    np.column_stack([xs_obs, ys_full, np.zeros_like(xs_obs)])
                )
            )
            sim_curves.add(VMobject(stroke_color=BLUE_B, stroke_width=2.2))

            xs_sim_end = tx + np.clip(self.engine.traces_init[r, its_full], -1.15, 1.15) * amp_gain
            poly_pts = np.vstack([
                np.column_stack([xs_obs, ys_full, np.zeros_like(ys_full)]),
                np.column_stack([xs_sim_end[::-1], ys_full[::-1], np.zeros_like(ys_full)]),
            ])
            err_ribbons.add(Polygon(*poly_pts, fill_color=RED_B, fill_opacity=0.45, stroke_width=0))

        step_tracker = ValueTracker(2.0)

        def update_wf(mob):
            it = int(np.clip(step_tracker.get_value(), 0, self.engine.nt - 1))
            mob.pixel_array[:, :, :3] = wavefield_over_velocity_rgb(
                self.engine.fwd_init_vis[it], wmax_fwd, self.engine.v_init_vis, scale=4
            )

        def update_sim_traces(_mob):
            it = int(np.clip(step_tracker.get_value(), 3, self.engine.nt - 1))
            its = np.arange(0, it, 2)
            if len(its) < 2:
                return
            ys = top_y - (its / (self.engine.nt - 1)) * usable_h
            for r in range(self.engine.n_rec):
                tx = tr_center[0] - pw / 2 + (r + 1) * col_spacing
                xs_s = tx + np.clip(self.engine.traces_init[r, its], -1.15, 1.15) * amp_gain
                sim_curves[r].set_points_as_corners(np.column_stack([xs_s, ys, np.zeros_like(xs_s)]))

        update_wf(wf_img)
        update_sim_traces(sim_curves)

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.add(wf_img)
        self.play(
            Create(wf_frame), FadeIn(wf_hdr), FadeIn(wf_sub), FadeIn(sensors), FadeIn(cbar),
            Create(tr_frame), FadeIn(tr_hdr), FadeIn(tr_sub), Create(baselines), FadeIn(r_headers),
            LaggedStart(*(Create(c) for c in obs_curves), lag_ratio=0.04),
            run_time=1.3,
        )
        self.add(sim_curves)

        # Simulate the 2D shot wave through our smooth starting guess!
        wf_img.add_updater(update_wf)
        sim_curves.add_updater(update_sim_traces)
        self.play(step_tracker.animate.set_value(self.engine.nt - 1), run_time=4.4, rate_func=linear)
        wf_img.remove_updater(update_wf)
        sim_curves.remove_updater(update_sim_traces)
        update_wf(wf_img)
        update_sim_traces(sim_curves)

        # Beat 2: Highlight the red Wiggle Mismatch between Simulated (Blue) and Real (Yellow)!
        err_badge_1 = self._make_callout_badge("Missing Shallow Echoes!", RED_B).move_to(
            [tr_center[0] - 1.18, py + 0.52, 0]
        )
        err_badge_2 = self._make_callout_badge("Shifted Arrival Timing!", ORANGE).move_to(
            [tr_center[0] + 1.12, py - 1.05, 0]
        )
        tr_leg = self._fit_text(
            "Red Shading = Wiggle Mismatch (Simulated Guess minus Real Recording)", 13, RED_B, max_width=5.3
        ).move_to([tr_center[0], py - ph / 2 - 0.24, 0])

        takeaway = self._fit_text(
            "If our simulated wiggles don't match the real recordings, our underground speed map MUST be wrong!",
            18, YELLOW_C, max_width=12.5,
        ).move_to([0.0, -3.34, 0])

        self.play(
            FadeIn(err_ribbons),
            Create(salt_ghost), Create(gas_ghost),
            FadeIn(ghost_lbl_s), FadeIn(ghost_lbl_g),
            FadeIn(err_badge_1, scale=1.1),
            FadeIn(err_badge_2, scale=1.1),
            FadeIn(tr_leg),
            FadeIn(takeaway),
            run_time=1.4,
        )
        self.wait(2.6)

    # -------------------------------------------------------------------------
    # ACT 2: Inside One FWI Step — Rewinding Only the Wiggle Errors
    # -------------------------------------------------------------------------
    def act_2_rewinding_the_wiggle_errors(self):
        title = self._fit_text(
            "2. How FWI Knows Where to Fix the Speed Map", 28, BLUE_B
        ).to_edge(UP, buff=0.18)
        subtitle = self._fit_text(
            "Rewind ONLY the wiggle mismatch errors backward in time:  Forward Wave  x  Rewound Error  =  Speed Update!",
            15, YELLOW_C, max_width=12.6,
        ).next_to(title, DOWN, buff=0.08)

        pw, ph = 3.88, 2.55
        py = -0.80
        centers = [
            np.array([-4.48, py, 0.0]),
            np.array([0.0, py, 0.0]),
            np.array([4.48, py, 0.0]),
        ]
        headers = [
            ("1. Forward Simulated Wave", BLUE_B),
            ("2. Rewound Wiggle Errors", ORANGE),
            ("3. Speed Update Map (Delta V)", TEAL_A),
        ]
        sub_notes = [
            "Shot wave moving down in current guess",
            "Mismatch errors sent backward from R1-R10",
            "Gold = Speed Up!   |   Cyan = Slow Down!",
        ]

        frames = VGroup()
        lbls = VGroup()
        for i in range(3):
            fr = Rectangle(width=pw, height=ph, stroke_color=headers[i][1], stroke_width=2.0).move_to(centers[i])
            hd = self._fit_text(headers[i][0], 15, headers[i][1], max_width=3.9).move_to(
                [centers[i][0], py + ph / 2 + 0.28, 0]
            )
            sb = self._fit_text(sub_notes[i], 12, GREY_B, max_width=3.9).move_to(
                [centers[i][0], py - ph / 2 - 0.20, 0]
            )
            frames.add(fr)
            lbls.add(hd, sb)

        p1_src = Dot([centers[0][0], centers[0][1] + ph / 2 - 0.07, 0], radius=0.07, color=RED_B)
        rec_dots = self._make_surface_sensors(centers[1], pw, ph, include_shot=False)

        # Mini-Gather ABOVE Center Panel showing Act 1's Wiggle Mismatch Errors rewinding!
        mini_c = np.array([0.0, 1.86, 0.0])
        mini_w, mini_h = 3.88, 0.94
        mini_box = Rectangle(
            width=mini_w, height=mini_h,
            fill_color="#0e1420", fill_opacity=0.95,
            stroke_color=RED_B, stroke_width=1.6,
        ).move_to(mini_c)
        mini_hdr = self._fit_text(
            "Act 1 Wiggle Mismatch Errors (Rewinding Upward!)", 13, RED_B, max_width=4.5
        ).next_to(mini_box, UP, buff=0.06)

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
            xs_m = tx + np.clip(self.engine.traces_res_init[r, its_all] * 0.95, -1.1, 1.1) * (m_spacing * 0.65)
            mini_wiggles.add(
                VMobject(color=RED_B, stroke_width=1.7, stroke_opacity=0.92).set_points_as_corners(
                    np.column_stack([xs_m, ys_mini, np.zeros_like(xs_m)])
                )
            )

        rewind_bar = Line(
            [mini_c[0] - mini_w / 2 + 0.04, m_top, 0],
            [mini_c[0] + mini_w / 2 - 0.04, m_top, 0],
            color=ORANGE, stroke_width=2.6,
        )
        feed_arrows = VGroup(
            Arrow([-0.88, mini_c[1] - mini_h / 2 - 0.02, 0], [-0.88, py + ph / 2 + 0.44, 0], buff=0.02, color=ORANGE, stroke_width=2.0, max_tip_length_to_length_ratio=0.35),
            Arrow([0.0, mini_c[1] - mini_h / 2 - 0.02, 0], [0.0, py + ph / 2 + 0.44, 0], buff=0.02, color=ORANGE, stroke_width=2.0, max_tip_length_to_length_ratio=0.35),
            Arrow([0.88, mini_c[1] - mini_h / 2 - 0.02, 0], [0.88, py + ph / 2 + 0.44, 0], buff=0.02, color=ORANGE, stroke_width=2.0, max_tip_length_to_length_ratio=0.35),
        )

        op_mul = self._fit_text("x", 28, WHITE).move_to([-2.24, py, 0])
        op_eq = self._fit_text("=", 28, YELLOW_C).move_to([2.24, py, 0])

        t_lo, t_hi = 18, self.engine.nt - 8
        vmax_f = float(np.percentile(np.abs(self.engine.fwd_init_vis[:, 8:, :]), 99.2))
        vmax_q = float(np.percentile(np.abs(self.engine.adj_res_vis[:, 8:, :]), 99.2))
        vmax_g = float(np.percentile(np.abs(self.engine.grad_cum_vis[t_lo]), 99.0))

        img_fwd = ImageMobject(
            signed_field_to_rgb(self.engine.fwd_init_vis[t_hi], vmax_f, None, scale=3)
        )
        img_adj = ImageMobject(
            signed_field_to_rgb(self.engine.adj_res_vis[t_hi], vmax_q, None, scale=3)
        )
        img_grd = ImageMobject(
            signed_field_to_rgb(self.engine.grad_cum_vis[t_hi], vmax_g, None, scale=3)
        )
        for im, c in zip((img_fwd, img_adj, img_grd), centers):
            im.stretch_to_fit_width(pw)
            im.stretch_to_fit_height(ph)
            im.move_to(c)

        # Crisp vector dashed reference hints on Panels 1 & 2
        hint_ellipses = VGroup()
        for c_hint in (centers[0], centers[1]):
            hs, hg = self._build_anomaly_ellipse_outlines(c_hint, pw, ph, GREY_B, GREY_B)
            hs.set_stroke(width=1.4, opacity=0.38)
            hg.set_stroke(width=1.4, opacity=0.38)
            hint_ellipses.add(hs, hg)

        t_tracker = ValueTracker(float(t_hi))

        def update_p1(mob):
            idx = int(np.clip(t_tracker.get_value(), t_lo, t_hi))
            mob.pixel_array[:, :, :3] = signed_field_to_rgb(
                self.engine.fwd_init_vis[idx], vmax_f, None, scale=3
            )

        def update_p2(mob):
            idx = int(np.clip(t_tracker.get_value(), t_lo, t_hi))
            mob.pixel_array[:, :, :3] = signed_field_to_rgb(
                self.engine.adj_res_vis[idx], vmax_q, None, scale=3
            )

        def update_p3(mob):
            idx = int(np.clip(t_tracker.get_value(), t_lo, t_hi))
            mob.pixel_array[:, :, :3] = signed_field_to_rgb(
                self.engine.grad_cum_vis[idx], vmax_g, None, scale=3
            )
            bar_y = m_top - (idx / (self.engine.nt - 1)) * m_usable_h
            rewind_bar.put_start_and_end_on(
                [mini_c[0] - mini_w / 2 + 0.04, bar_y, 0],
                [mini_c[0] + mini_w / 2 - 0.04, bar_y, 0],
            )

        update_p1(img_fwd)
        update_p2(img_adj)
        update_p3(img_grd)

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.add(img_fwd, img_adj, img_grd)
        self.play(
            FadeIn(mini_box), FadeIn(mini_hdr), Create(mini_baselines), FadeIn(mini_wiggles),
            FadeIn(rewind_bar), FadeIn(feed_arrows),
            FadeIn(hint_ellipses), Create(frames), FadeIn(lbls), FadeIn(p1_src), FadeIn(rec_dots),
            FadeIn(op_mul), FadeIn(op_eq),
            run_time=1.2,
        )

        img_fwd.add_updater(update_p1)
        img_adj.add_updater(update_p2)
        img_grd.add_updater(update_p3)
        self.play(t_tracker.animate.set_value(float(t_lo)), run_time=5.4, rate_func=linear)
        img_fwd.remove_updater(update_p1)
        img_adj.remove_updater(update_p2)
        img_grd.remove_updater(update_p3)
        update_p1(img_fwd)
        update_p2(img_adj)
        update_p3(img_grd)

        # Overlay true anomaly outlines + "Speed Up" / "Slow Down" tags on Panel 3!
        s_dash, g_dash = self._build_anomaly_ellipse_outlines(centers[2], pw, ph, YELLOW_C, TEAL_A)
        tag_fast = self._make_callout_badge("+ Speed Up!", YELLOW_C, font_size=11).move_to(
            self._phys_to_screen(-0.28, 0.19, centers[2], pw, ph)
        )
        tag_slow = self._make_callout_badge("- Slow Down!", TEAL_A, font_size=11).move_to(
            self._phys_to_screen(0.28, 0.62, centers[2], pw, ph)
        )
        takeaway = self._fit_text(
            "Where the forward wave and rewound error wave meet, FWI learns where rock speed must go FASTER or SLOWER!",
            17, YELLOW_C, max_width=12.6,
        ).move_to([0.0, -3.40, 0])

        self.play(
            Create(s_dash), Create(g_dash),
            FadeIn(tag_fast, scale=1.1), FadeIn(tag_slow, scale=1.1),
            FadeIn(takeaway),
            run_time=1.2,
        )
        self.wait(2.4)

    # -------------------------------------------------------------------------
    # ACT 3: The Iterative FWI Loop — Watching the Underground Snap Into Focus
    # -------------------------------------------------------------------------
    def act_3_iterative_fwi_convergence(self):
        title = self._fit_text(
            "3. The FWI Loop: Watching the Underground Snap Into Focus", 28, BLUE_B
        ).to_edge(UP, buff=0.18)
        subtitle = self._fit_text(
            "Repeat across many shots:  Simulate Waves -> Measure Error -> Rewind Error -> Update Speed Map!",
            16, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.08)

        # Left Panel: Evolving 2D FWI Velocity Model V_k(x,z) across Iterations 0 -> 12
        pw, ph = 5.32, 3.48
        py = -0.44
        v_center = np.array([-3.42, py, 0.0])

        v_frame = Rectangle(width=pw, height=ph, stroke_color=TEAL_A, stroke_width=2.2).move_to(v_center)
        v_hdr = self._fit_text("FWI ROCK SPEED MAP V(x,z)", 15, TEAL_A, max_width=3.25).move_to(
            [v_center[0] - 0.98, py + ph / 2 + 0.34, 0]
        )

        shot_dots = VGroup()
        for sx_v in self.engine.shot_xs_vis:
            gx = v_center[0] - pw / 2 + (sx_v / (self.engine.nx - 1)) * pw
            shot_dots.add(Dot([gx, v_center[1] + ph / 2 + 0.06, 0], radius=0.055, color=YELLOW_C))

        cbar = self._build_velocity_colorbar(np.array([v_center[0], py - ph / 2 - 0.24, 0]), width=2.85, height=0.14)

        v_img = ImageMobject(velocity_to_rgb(self.engine.v_iters_vis[0], scale=4))
        v_img.stretch_to_fit_width(pw)
        v_img.stretch_to_fit_height(ph)
        v_img.move_to(v_center)

        iter_badge_bg = RoundedRectangle(
            width=1.74, height=0.36, corner_radius=0.08,
            fill_color="#122236", fill_opacity=0.96, stroke_color=YELLOW_C, stroke_width=1.6,
        ).move_to([v_center[0] + 1.79, py + ph / 2 + 0.34, 0])

        # Top-Right Panel: Live R1-R10 Wiggle Convergence (Real Yellow vs. FWI Teal)
        tr_w, tr_h = 5.32, 1.92
        tr_c = np.array([3.42, 0.44, 0.0])
        tr_box = Rectangle(
            width=tr_w, height=tr_h, fill_color="#0e1420", fill_opacity=0.95,
            stroke_color=GREY_B, stroke_width=1.8,
        ).move_to(tr_c)
        tr_hdr = self._fit_text(
            "Wiggle Fit (R1 - R10): Real (Yellow) vs. FWI Model (Teal)", 14, YELLOW_C, max_width=5.2
        ).move_to([tr_c[0], tr_c[1] + tr_h / 2 + 0.22, 0])

        col_sp = tr_w / (self.engine.n_rec + 1)
        t_top = tr_c[1] + tr_h / 2 - 0.10
        t_use = tr_h - 0.20
        its = np.arange(0, self.engine.nt, 2)
        ys_tr = t_top - (its / (self.engine.nt - 1)) * t_use
        amp_g = col_sp * 0.64

        tr_bases = VGroup()
        obs_wiggles = VGroup()
        fwi_wiggles = VGroup()
        for r in range(self.engine.n_rec):
            tx = tr_c[0] - tr_w / 2 + (r + 1) * col_sp
            tr_bases.add(Line([tx, t_top, 0], [tx, t_top - t_use, 0], color=GREY_D, stroke_width=0.75))
            xs_o = tx + np.clip(self.engine.traces_obs[r, its], -1.15, 1.15) * amp_g
            obs_wiggles.add(
                VMobject(stroke_color=YELLOW_C, stroke_width=2.0, stroke_opacity=0.90).set_points_as_corners(
                    np.column_stack([xs_o, ys_tr, np.zeros_like(xs_o)])
                )
            )
            xs_f = tx + np.clip(self.engine.traces_iters[0, r, its], -1.15, 1.15) * amp_g
            fwi_wiggles.add(
                VMobject(stroke_color=BLUE_B, stroke_width=2.1).set_points_as_corners(
                    np.column_stack([xs_f, ys_tr, np.zeros_like(xs_f)])
                )
            )

        # Bottom-Right Panel: Total Wiggle Mismatch Curve (Error % vs. Iteration 0 -> 16)
        err_w, err_h = 5.32, 1.32
        err_c = np.array([3.42, -1.62, 0.0])
        err_box = Rectangle(
            width=err_w, height=err_h, fill_color="#0e1420", fill_opacity=0.95,
            stroke_color=GREY_B, stroke_width=1.8,
        ).move_to(err_c)
        err_hdr = self._fit_text("Total Wiggle Mismatch Error", 14, ORANGE, max_width=3.2).move_to(
            [err_c[0] - 0.95, err_c[1] + err_h / 2 + 0.20, 0]
        )

        x_lo, x_hi = err_c[0] - err_w / 2 + 0.52, err_c[0] + err_w / 2 - 0.26
        y_lo, y_hi = err_c[1] - err_h / 2 + 0.24, err_c[1] + err_h / 2 - 0.16
        err_axes = VGroup(
            Line([x_lo, y_hi, 0], [x_lo, y_lo, 0], color=GREY_B, stroke_width=1.3),
            Line([x_lo, y_lo, 0], [x_hi, y_lo, 0], color=GREY_B, stroke_width=1.3),
            self._fit_text("100%", 10, GREY_B).move_to([x_lo - 0.26, y_hi, 0]),
            self._fit_text("0%", 10, GREY_B).move_to([x_lo - 0.20, y_lo, 0]),
            self._fit_text("Iter 0", 10, GREY_B).move_to([x_lo + 0.10, y_lo - 0.14, 0]),
            self._fit_text(f"Iter {self.engine.n_iter}", 10, GREY_B).move_to([x_hi - 0.15, y_lo - 0.14, 0]),
        )

        n_it = self.engine.n_iter
        curve_all_pts = np.array([
            [
                x_lo + (k / n_it) * (x_hi - x_lo),
                y_lo + np.clip(self.engine.misfit_pct[k] / 100.0, 0.0, 1.0) * (y_hi - y_lo),
                0.0,
            ]
            for k in range(n_it + 1)
        ])
        err_ghost_curve = DashedVMobject(
            VMobject().set_points_as_corners(curve_all_pts), num_dashes=24
        ).set_stroke(color=GREY_D, width=1.4)
        err_live_curve = VMobject(stroke_color=ORANGE, stroke_width=3.0).set_points_as_corners(
            [curve_all_pts[0], curve_all_pts[0] + RIGHT * 0.01]
        )
        err_dot = Dot(curve_all_pts[0], radius=0.075, color=YELLOW_C)

        it_tracker = ValueTracker(0.0)

        iter_txt = always_redraw(
            lambda: self._fit_text(
                f"Iteration {int(round(it_tracker.get_value()))} / {n_it}", 13, YELLOW_C
            ).move_to(iter_badge_bg)
        )

        def _interp_misfit(val: float) -> float:
            k0 = int(np.clip(np.floor(val), 0, n_it))
            k1 = min(k0 + 1, n_it)
            alpha = float(val - k0)
            return (1.0 - alpha) * float(self.engine.misfit_pct[k0]) + alpha * float(self.engine.misfit_pct[k1])

        pct_txt = always_redraw(
            lambda: self._fit_text(
                f"Mismatch: {_interp_misfit(it_tracker.get_value()):.0f}%",
                13,
                GREEN_B if it_tracker.get_value() > 0.72 * n_it else ORANGE,
            ).move_to([err_c[0] + 1.55, err_c[1] + err_h / 2 + 0.20, 0])
        )

        def update_fwi_loop(_mob):
            val = float(np.clip(it_tracker.get_value(), 0.0, float(n_it)))
            k0 = int(np.floor(val))
            k1 = min(k0 + 1, n_it)
            alpha = val - k0

            # Smoothly interpolate 2D velocity field between iterations k0 and k1
            v_blend = (1.0 - alpha) * self.engine.v_iters_vis[k0] + alpha * self.engine.v_iters_vis[k1]
            v_img.pixel_array[:, :, :3] = velocity_to_rgb(v_blend, scale=4)

            # Smoothly interpolate R1-R10 predicted wiggles and morph color Blue -> Teal/Green
            wig_col = interpolate_color(BLUE_B, GREEN_B, val / n_it)
            tr_blend = (1.0 - alpha) * self.engine.traces_iters[k0] + alpha * self.engine.traces_iters[k1]
            for r in range(self.engine.n_rec):
                tx = tr_c[0] - tr_w / 2 + (r + 1) * col_sp
                xs_f = tx + np.clip(tr_blend[r, its], -1.15, 1.15) * amp_g
                fwi_wiggles[r].set_points_as_corners(np.column_stack([xs_f, ys_tr, np.zeros_like(xs_f)]))
                fwi_wiggles[r].set_stroke(color=wig_col)

            # Update misfit curve & glowing dot
            cur_x = x_lo + (val / n_it) * (x_hi - x_lo)
            cur_y = y_lo + np.clip(_interp_misfit(val) / 100.0, 0.0, 1.0) * (y_hi - y_lo)
            cur_pt = np.array([cur_x, cur_y, 0.0])
            err_dot.move_to(cur_pt)
            pts_so_far = list(curve_all_pts[: k0 + 1]) + [cur_pt]
            if len(pts_so_far) >= 2:
                err_live_curve.set_points_as_corners(pts_so_far)

        driver = VectorizedPoint()
        self.add(driver)
        update_fwi_loop(driver)

        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.add(v_img)
        self.play(
            Create(v_frame), FadeIn(v_hdr), FadeIn(iter_badge_bg), FadeIn(iter_txt),
            FadeIn(shot_dots), FadeIn(cbar),
            Create(tr_box), FadeIn(tr_hdr), Create(tr_bases),
            FadeIn(obs_wiggles), FadeIn(fwi_wiggles),
            Create(err_box), FadeIn(err_hdr), FadeIn(pct_txt),
            FadeIn(err_axes), Create(err_ghost_curve), Create(err_live_curve), FadeIn(err_dot),
            run_time=1.3,
        )

        # Sweep smoothly across all 16 real 2D FD FWI iterations!
        driver.add_updater(update_fwi_loop)
        self.play(it_tracker.animate.set_value(float(n_it)), run_time=6.4, rate_func=linear)
        driver.remove_updater(update_fwi_loop)
        update_fwi_loop(driver)

        # Overlay true anomaly outlines to verify FWI recovered both hidden bodies!
        salt_true, gas_true = self._build_anomaly_ellipse_outlines(v_center, pw, ph, WHITE, WHITE)
        salt_tag = self._make_callout_badge("Fast Salt Lens (3.3 km/s)", YELLOW_C, font_size=12).move_to(
            self._phys_to_screen(-0.28, 0.19, v_center, pw, ph)
        )
        gas_tag = self._make_callout_badge("Gas Reservoir (1.8 km/s)", TEAL_A, font_size=12).move_to(
            self._phys_to_screen(0.28, 0.62, v_center, pw, ph)
        )
        takeaway = self._fit_text(
            "Step by step, matching every wiggle carves out a sharp, true-speed map of the hidden rock bodies!",
            18, YELLOW_C, max_width=12.5,
        ).move_to([0.0, -3.38, 0])

        self.play(
            Create(salt_true), Create(gas_true),
            FadeIn(salt_tag, scale=1.1), FadeIn(gas_tag, scale=1.1),
            Flash(err_dot, color=GREEN_B, flash_radius=0.22),
            FadeIn(takeaway),
            run_time=1.3,
        )
        self.wait(2.8)

    # -------------------------------------------------------------------------
    # ACT 4: The Catch (Cycle Skipping) & Why Tomography + FWI Team Up
    # -------------------------------------------------------------------------
    def act_4_cycle_skipping_and_payoff(self):
        title = self._fit_text(
            "4. The Catch (Cycle Skipping) & The Modern Dream Team", 28, BLUE_B
        ).to_edge(UP, buff=0.18)
        subtitle = self._fit_text(
            "If the starting speed guess is off by more than half a wiggle, FWI locks onto the WRONG peak!",
            16, GREY_B, max_width=12.6,
        ).next_to(title, DOWN, buff=0.08)

        pw, ph = 5.32, 3.42
        py = -0.44
        left_c = np.array([-3.42, py, 0.0])
        right_c = np.array([3.42, py, 0.0])

        # --- LEFT PANEL: Cycle Skipping ("Half-a-Wiggle" Wrong Peak Trap) & Multiscale Fix ---
        l_box = RoundedRectangle(
            width=pw, height=ph, corner_radius=0.10,
            fill_color="#0e1420", fill_opacity=0.96, stroke_color=RED_B, stroke_width=2.0,
        ).move_to(left_c)
        l_hdr_bad = self._fit_text("THE CATCH: 'Cycle Skipping' (Wrong Peak!)", 15, RED_B, max_width=5.2).move_to(
            [left_c[0], py + ph / 2 + 0.30, 0]
        )
        l_hdr_fix = self._fit_text("THE FIX: Smooth Start + Low Bass Notes First!", 15, GREEN_B, max_width=5.2).move_to(
            l_hdr_bad
        )

        t_ax = np.linspace(-1.0, 1.0, 320)
        xs_w = left_c[0] + t_ax * (pw * 0.43)
        y_mid = py + 0.16
        axis_line = Line([xs_w[0], y_mid, 0], [xs_w[-1], y_mid, 0], color=GREY_D, stroke_width=1.1)

        def _multi_cycle_wavelet(t_vals: np.ndarray, shift: float, freq: float) -> np.ndarray:
            dt = t_vals - shift
            env = np.exp(-((dt / 0.42) ** 2))
            return env * np.cos(2.0 * np.pi * freq * dt)

        # True multi-cycle wiggle centered at t = 0 (freq = 2.4 -> period T = 0.417)
        freq_hi = 2.4
        period = 1.0 / freq_hi  # ~0.417
        amp_h = 0.88

        obs_hi = _multi_cycle_wavelet(t_ax, 0.0, freq_hi)
        obs_curve = VMobject(stroke_color=YELLOW_C, stroke_width=2.8).set_points_as_corners(
            np.column_stack([xs_w, y_mid + amp_h * obs_hi, np.zeros_like(xs_w)])
        )

        shift_tracker = ValueTracker(0.76 * period)  # > 0.5 period -> cycle-skipped toward +1 full period!
        freq_tracker = ValueTracker(freq_hi)
        sim_col_tracker = ValueTracker(0.0)  # 0 = RED_B (trapped), 1 = GREEN_B (locked)

        sim_curve = VMobject(stroke_width=2.8)
        obs_live_curve = obs_curve.copy()

        def update_cycle_demo(_mob):
            f_cur = float(freq_tracker.get_value())
            sh_cur = float(shift_tracker.get_value())
            c_blend = float(sim_col_tracker.get_value())

            y_obs = y_mid + amp_h * _multi_cycle_wavelet(t_ax, 0.0, f_cur)
            y_sim = y_mid + amp_h * _multi_cycle_wavelet(t_ax, sh_cur, f_cur)

            obs_live_curve.set_points_as_corners(np.column_stack([xs_w, y_obs, np.zeros_like(xs_w)]))
            sim_curve.set_points_as_corners(np.column_stack([xs_w, y_sim, np.zeros_like(xs_w)]))
            sim_curve.set_stroke(color=interpolate_color(RED_B, GREEN_B, c_blend))

        cyc_driver = VectorizedPoint()
        self.add(cyc_driver)
        update_cycle_demo(cyc_driver)

        # Peak markers illustrating Peak #1 locking onto Neighbor Peak #2 when shifted > 1/2 cycle!
        p_true_x = left_c[0]
        p_wrong_x = left_c[0] + period * (pw * 0.43)
        true_peak_dot = Dot([p_true_x, y_mid + amp_h, 0], radius=0.07, color=YELLOW_C)
        wrong_peak_dot = Dot([p_wrong_x, y_mid + amp_h * float(np.exp(-((period / 0.42) ** 2))), 0], radius=0.07, color=RED_B)
        wrong_arrow = CurvedArrow(
            [left_c[0] + 0.76 * period * (pw * 0.43), y_mid + amp_h + 0.05, 0],
            [p_wrong_x, y_mid + amp_h + 0.05, 0],
            angle=-0.7, color=RED_B, stroke_width=2.6,
        )

        l_status_bad = self._fit_text(
            "Shifted > 1/2 wiggle -> Locks onto WRONG neighbor peak!", 13, RED_B, max_width=5.0
        ).move_to([left_c[0], py - ph / 2 + 0.34, 0])
        l_status_low = self._fit_text(
            "Step 1: Smooth speed + broad bass note -> Only ONE wide hill!", 13, BLUE_B, max_width=5.0
        ).move_to(l_status_bad)
        l_status_good = self._fit_text(
            "Step 2: Add sharp high notes -> True Peak #1 locked onto Peak #1!", 13, GREEN_B, max_width=5.0
        ).move_to(l_status_bad)

        wiggle_leg = VGroup(
            self._fit_text("Yellow = Real Wiggle", 12, YELLOW_C),
            self._fit_text("|", 12, GREY_B),
            self._fit_text("Overlay = Simulated Guess", 12, GREY_A),
        ).arrange(RIGHT, buff=0.16).move_to([left_c[0], py + ph / 2 - 0.24, 0])

        # --- RIGHT PANEL: Ray Tomography Alone (Blurry) vs. Tomography + FWI (Razor-Sharp!) ---
        r_frame = Rectangle(width=pw, height=ph, stroke_color=ORANGE, stroke_width=2.2).move_to(right_c)
        r_hdr_tomo = self._fit_text(
            "RAY TOMOGRAPHY ALONE (Smooth Background)", 15, ORANGE, max_width=5.2
        ).move_to([right_c[0], py + ph / 2 + 0.30, 0])
        r_hdr_fwi = self._fit_text(
            "TOMOGRAPHY + FWI (Razor-Sharp Speed Map!)", 15, TEAL_A, max_width=5.2
        ).move_to(r_hdr_tomo)

        wipe_tracker = ValueTracker(0.0)  # 0 = pure Tomography, 1 = pure FWI

        def _split_tomo_fwi_rgb(split_frac: float) -> np.ndarray:
            tomo_rgb = velocity_to_rgb(self.engine.v_init_vis, scale=4)
            fwi_rgb = velocity_to_rgb(self.engine.v_iters_vis[-1], scale=4)
            if split_frac <= 0.001:
                return tomo_rgb
            if split_frac >= 0.999:
                return fwi_rgb
            col_cut = int(round(split_frac * tomo_rgb.shape[1]))
            out = tomo_rgb.copy()
            out[:, :col_cut, :] = fwi_rgb[:, :col_cut, :]
            return out

        r_img = ImageMobject(_split_tomo_fwi_rgb(0.0))
        r_img.stretch_to_fit_width(pw)
        r_img.stretch_to_fit_height(ph)
        r_img.move_to(right_c)

        # Smooth curved geometric rays overlaid during the Tomography view
        tomo_rays = VGroup()
        src_pt_r = self._phys_to_screen(-0.62, 0.03, right_c, pw, ph)
        for rx_p, dp_p in [(-0.15, 0.28), (0.15, 0.48), (0.42, 0.66), (0.64, 0.82)]:
            u_s = np.linspace(0.0, 1.0, 32)
            pts = [
                self._phys_to_screen(
                    float((1.0 - u) * (-0.62) + u * rx_p),
                    float(0.03 + dp_p * np.sin(np.pi * u)),
                    right_c, pw, ph,
                )
                for u in u_s
            ]
            tomo_rays.add(VMobject(stroke_color=YELLOW_C, stroke_width=2.0, stroke_opacity=0.82).set_points_as_corners(pts))

        wipe_line = Line(
            [right_c[0] - pw / 2, py + ph / 2, 0],
            [right_c[0] - pw / 2, py - ph / 2, 0],
            color=WHITE, stroke_width=3.0,
        )

        r_cap_tomo = self._fit_text(
            "Arrival-time rays give smooth average speed — salt & gas stay blurry!", 12, ORANGE, max_width=5.3
        ).move_to([right_c[0], py - ph / 2 - 0.22, 0])
        r_cap_fwi = self._fit_text(
            "FWI uses every wiggle to reveal sharp Salt & Gas speeds directly!", 12, GREEN_B, max_width=5.3
        ).move_to(r_cap_tomo)

        # --- Animate Act 4 ---
        self.play(Write(title), FadeIn(subtitle), run_time=0.9)
        self.play(
            FadeIn(l_box), FadeIn(l_hdr_bad), Create(axis_line), FadeIn(wiggle_leg),
            Create(obs_live_curve), Create(sim_curve),
            FadeIn(true_peak_dot), FadeIn(l_status_bad),
            run_time=1.2,
        )

        # Beat 1: Show cycle skipping snapping onto the WRONG neighboring peak (+1 full period!)
        cyc_driver.add_updater(update_cycle_demo)
        self.play(
            Create(wrong_arrow),
            FadeIn(wrong_peak_dot, scale=1.3),
            shift_tracker.animate.set_value(1.0 * period),
            run_time=1.5,
        )
        self.wait(1.2)

        # Beat 2: Fix cycle skipping — switch to broad Low-Frequency Bass Note + Smooth Start, align to 0, then sharpen!
        self.play(
            FadeOut(wrong_arrow), FadeOut(wrong_peak_dot),
            ReplacementTransform(l_hdr_bad, l_hdr_fix),
            ReplacementTransform(l_status_bad, l_status_low),
            l_box.animate.set_stroke(color=BLUE_B),
            freq_tracker.animate.set_value(0.75),
            shift_tracker.animate.set_value(0.32 * period),
            sim_col_tracker.animate.set_value(0.55),
            run_time=1.4,
        )
        self.play(
            shift_tracker.animate.set_value(0.0),
            sim_col_tracker.animate.set_value(1.0),
            run_time=1.2,
        )
        self.play(
            ReplacementTransform(l_status_low, l_status_good),
            l_box.animate.set_stroke(color=GREEN_B),
            freq_tracker.animate.set_value(freq_hi),
            Flash(true_peak_dot, color=GREEN_B, flash_radius=0.22),
            run_time=1.3,
        )
        cyc_driver.remove_updater(update_cycle_demo)
        update_cycle_demo(cyc_driver)

        # Beat 3: Right Panel — Ray Tomography smooth start -> Wipes across into sharp FWI rock-speed map!
        self.add(r_img)
        self.play(
            Create(r_frame), FadeIn(r_hdr_tomo),
            LaggedStart(*(Create(r) for r in tomo_rays), lag_ratio=0.12),
            FadeIn(r_cap_tomo),
            run_time=1.3,
        )
        self.wait(1.0)

        def update_wipe(_mob):
            wf = float(np.clip(wipe_tracker.get_value(), 0.0, 1.0))
            r_img.pixel_array[:, :, :3] = _split_tomo_fwi_rgb(wf)
            wx = right_c[0] - pw / 2 + wf * pw
            wipe_line.put_start_and_end_on([wx, py + ph / 2, 0], [wx, py - ph / 2, 0])

        wipe_driver = VectorizedPoint()
        self.add(wipe_driver, wipe_line)
        wipe_driver.add_updater(update_wipe)

        self.play(
            FadeOut(tomo_rays),
            ReplacementTransform(r_hdr_tomo, r_hdr_fwi),
            ReplacementTransform(r_cap_tomo, r_cap_fwi),
            r_frame.animate.set_stroke(color=TEAL_A),
            wipe_tracker.animate.set_value(1.0),
            run_time=2.2,
            rate_func=smooth,
        )
        wipe_driver.remove_updater(update_wipe)
        update_wipe(wipe_driver)

        fwi_salt_tag = self._make_callout_badge("Sharp Salt Speed!", YELLOW_C, font_size=11).move_to(
            self._phys_to_screen(-0.28, 0.19, right_c, pw, ph)
        )
        fwi_gas_tag = self._make_callout_badge("Direct Gas Trap!", GREEN_B, font_size=11).move_to(
            self._phys_to_screen(0.28, 0.62, right_c, pw, ph)
        )

        closing = self._fit_text(
            "Modern Dream Team:  Tomography gives the smooth starting speed  ->  FWI matches every wiggle for sharp detail!",
            17, YELLOW_C, max_width=12.4,
        ).move_to([0.0, -3.36, 0])
        closing_box = SurroundingRectangle(
            closing, color=YELLOW_C, buff=0.12, corner_radius=0.08, stroke_width=1.8
        )

        self.play(
            FadeOut(wipe_line),
            FadeIn(fwi_salt_tag, scale=1.1),
            FadeIn(fwi_gas_tag, scale=1.1),
            FadeIn(closing),
            Create(closing_box),
            run_time=1.2,
        )
        self.wait(3.2)

    # -------------------------------------------------------------------------
    # Compact badge helper matching wave presentation style
    # -------------------------------------------------------------------------
    def _make_callout_badge(self, label: str, border_col, font_size: int = 12) -> VGroup:
        txt = self._fit_text(label, font_size, border_col, max_width=2.8)
        bg = RoundedRectangle(
            width=txt.width + 0.24,
            height=txt.height + 0.14,
            corner_radius=0.07,
            fill_color="#101826",
            fill_opacity=0.94,
            stroke_color=border_col,
            stroke_width=1.5,
        )
        txt.move_to(bg)
        return VGroup(bg, txt)
