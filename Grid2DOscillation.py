"""A 2D mass-spring lattice modeling a seismic shot gather.

A vertical Gaussian pulse injected at the surface propagates through a
stiffer middle layer and a sponge-absorbed lower boundary, while ten
"surface receivers" record scrolling wiggle traces -- the discrete,
lumped-parameter analogue of a shot gather. Physics lives in
``seismic_lib.MassSpringGrid2D``.
"""

from manim import *
import numpy as np


class MassSpringGrid2D:
    """Self-contained 2D lumped mass-spring lattice with stiff layer and bottom sponge."""

    def __init__(
        self,
        n_rows: int,
        n_cols: int,
        total_length: float,
        total_mass: float,
        base_stiffness_y: float,
        base_stiffness_x: float,
        anchor_y: float = 3.5,
        stiff_band: tuple[float, float] = (0.40, 0.76),
        stiff_multiplier: float = 8.0,
        sponge_start_frac: float = 0.76,
        sponge_max_damping: float = 25.0,
    ):
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.anchor_y = anchor_y
        self.dy = total_length / n_rows
        self.mass = total_mass / (n_rows * n_cols)

        # Equilibrium vertical y-coordinates of rows 0 .. n_rows - 1
        self.eq_y = anchor_y - (np.arange(n_rows, dtype=np.float64) + 1.0) * self.dy

        # Series/parallel continuum scaling across n_rows x n_cols lattice
        ky_base = (base_stiffness_y / n_cols) * n_rows
        kx_base = (base_stiffness_x / n_rows) * n_cols

        self.ky = np.full(n_rows, ky_base, dtype=np.float64)
        stiff_i0 = int(n_rows * stiff_band[0])
        stiff_i1 = int(n_rows * stiff_band[1])
        self.ky[stiff_i0:stiff_i1] *= stiff_multiplier
        self.kx = float(kx_base)

        # Absorbing sponge profile at the bottom of the grid
        self.sponge_start = int(n_rows * sponge_start_frac)
        self.damping = np.zeros(n_rows, dtype=np.float64)
        sponge_len = max(1, n_rows - self.sponge_start)
        ramp = (np.arange(sponge_len, dtype=np.float64) + 1.0) / sponge_len
        self.damping[self.sponge_start:] = sponge_max_damping * (ramp ** 2)

        # Mild lateral edge sponge (outermost 6 columns) to reduce side-wall reflections
        self.col_damping = np.zeros(n_cols, dtype=np.float64)
        edge_w = min(6, n_cols // 8)
        if edge_w > 0:
            edge_ramp = ((np.arange(edge_w, dtype=np.float64) + 1.0) / edge_w) ** 2
            self.col_damping[:edge_w] = (0.45 * sponge_max_damping) * edge_ramp[::-1]
            self.col_damping[-edge_w:] = (0.45 * sponge_max_damping) * edge_ramp

        self.u = np.zeros((n_rows, n_cols), dtype=np.float64)
        self.v = np.zeros((n_rows, n_cols), dtype=np.float64)
        self.position = self.eq_y[:, None] + self.u
        self.time = 0.0

    def apply_gaussian_pulse(
        self, row: int, col: int, row_width: float, col_width: float, amplitude: float = 1.0
    ):
        r = np.arange(self.n_rows, dtype=np.float64)[:, None]
        c = np.arange(self.n_cols, dtype=np.float64)[None, :]
        self.u += amplitude * np.exp(
            -0.5 * (((r - row) / row_width) ** 2 + ((c - col) / col_width) ** 2)
        )
        self.position = self.eq_y[:, None] + self.u

    def displacement(self) -> np.ndarray:
        return self.u

    def step(self, dt: float, dt_sim: float = 0.002):
        if dt <= 0.0:
            return
        n_sub = max(1, int(np.ceil(dt / dt_sim)))
        h = dt / n_sub
        ky_col = self.ky[:, None]
        total_damp = self.damping[:, None] + self.col_damping[None, :]
        inv_m = 1.0 / self.mass

        for _ in range(n_sub):
            u_above = np.empty_like(self.u)
            u_above[0] = 0.0
            u_above[1:] = self.u[:-1]
            f_up = ky_col * (u_above - self.u)

            f_down = np.zeros_like(self.u)
            f_down[:-1] = self.ky[1:, None] * (self.u[1:] - self.u[:-1])

            f_horiz = np.zeros_like(self.u)
            du_x = self.u[:, 1:] - self.u[:, :-1]
            f_horiz[:, :-1] += self.kx * du_x
            f_horiz[:, 1:] -= self.kx * du_x

            acc = (f_up + f_down + f_horiz) * inv_m - total_damp * self.v
            self.v += acc * h
            self.u += self.v * h
            self.time += h

        self.position = self.eq_y[:, None] + self.u

N_ROWS = 50
N_COLS = 101
TOTAL_LENGTH = 6.0
TOTAL_MASS = 5.0
BASE_STIFFNESS_Y = 30.0
BASE_STIFFNESS_X = 5.0
STIFF_BAND = (0.40, 0.76)
STIFF_MULTIPLIER = 8.0
SPONGE_START_FRAC = 0.76
SPONGE_MAX_DAMPING = 25.0
SPACING_X = 0.12
ANCHOR_Y = 3.05
PULSE_ROW = 5
PULSE_ROW_WIDTH = N_ROWS * 0.05
PULSE_COL_WIDTH = N_COLS * 0.05
SIM_TIME_STEP = 0.002
TIME_SCALE = 0.04
RECEIVER_COLUMNS = [N_COLS // 2 + 5 * i for i in range(1, 11)]


class Grid2DOscillation(Scene):
    """A 2D lattice shot-gather simulation with ten scrolling receiver traces."""

    def construct(self):
        self.camera.background_color = "#0b0f17"

        # 1. Physics
        grid = MassSpringGrid2D(
            n_rows=N_ROWS,
            n_cols=N_COLS,
            total_length=TOTAL_LENGTH,
            total_mass=TOTAL_MASS,
            base_stiffness_y=BASE_STIFFNESS_Y,
            base_stiffness_x=BASE_STIFFNESS_X,
            anchor_y=ANCHOR_Y,
            stiff_band=STIFF_BAND,
            stiff_multiplier=STIFF_MULTIPLIER,
            sponge_start_frac=SPONGE_START_FRAC,
            sponge_max_damping=SPONGE_MAX_DAMPING,
        )
        center_col = N_COLS // 2
        grid.apply_gaussian_pulse(PULSE_ROW, center_col, PULSE_ROW_WIDTH, PULSE_COL_WIDTH, amplitude=1.0)

        stiff_start = int(N_ROWS * STIFF_BAND[0])
        sponge_start = grid.sponge_start
        sponge_pad = N_ROWS - sponge_start

        # 2. Spatial layout
        start_x = -(N_COLS // 2) * SPACING_X
        x_positions = np.linspace(start_x, -start_x, N_COLS)

        # 3. Visual Setup (Explicit Blocks and Springs)
        def block_color(i):
            if i < stiff_start:
                return BLUE
            elif i < sponge_start:
                return GREEN
            return interpolate_color(GREEN, RED, (i - sponge_start) / sponge_pad)

        block_size = 0.06
        spring_thickness = 1.0

        blocks = VGroup(*[
            Square(side_length=block_size, fill_color=block_color(i), fill_opacity=1, stroke_width=0)
            .move_to([x_positions[j], grid.position[i, j], 0])
            for i in range(N_ROWS) for j in range(N_COLS)
        ])

        v_springs = VGroup(*[VMobject(stroke_color=GRAY_C, stroke_width=spring_thickness) for _ in range(N_COLS)])
        h_springs = VGroup(*[
            VMobject(stroke_color=GRAY_C, stroke_width=spring_thickness, stroke_opacity=0.5) for _ in range(N_ROWS)
        ])

        # Ten surface receivers to the right of the source, each with a scrolling trace
        receivers = VGroup(*[
            Triangle(fill_color=YELLOW, fill_opacity=1, stroke_width=0)
            .scale(0.08)
            .rotate(PI)
            .move_to([x_positions[col], ANCHOR_Y + 0.2, 0])
            for col in RECEIVER_COLUMNS
        ])

        traces = VGroup(*[VMobject(stroke_color=YELLOW, stroke_width=1.5) for _ in RECEIVER_COLUMNS])
        trace_history = {col: [] for col in RECEIVER_COLUMNS}

        title = Text("Seismic Shot Gather (10 Surface Receivers)", font_size=28).to_edge(UP, buff=0.2)
        self.add(v_springs, h_springs, blocks, receivers, traces, title)

        prev_y = grid.position.copy()
        col_bufs = []
        for j in range(N_COLS):
            buf = np.zeros((N_ROWS + 1, 3), dtype=np.float64)
            buf[:, 0] = x_positions[j]
            buf[0, 1] = ANCHOR_Y
            buf[1:, 1] = grid.position[:, j]
            col_bufs.append(buf)

        row_bufs = []
        for i in range(N_ROWS):
            buf = np.zeros((N_COLS, 3), dtype=np.float64)
            buf[:, 0] = x_positions
            buf[:, 1] = grid.position[i]
            row_bufs.append(buf)

        # 4. The Physics-Driven Update Loop
        def update_system(mob, dt):
            grid.step(dt * TIME_SCALE, dt_sim=SIM_TIME_STEP)

            dy_flat = (grid.position - prev_y).ravel()
            prev_y[:] = grid.position
            for k in np.flatnonzero(np.abs(dy_flat) > 1e-6):
                blocks[int(k)].points[:, 1] += float(dy_flat[k])

            for j in range(N_COLS):
                col_bufs[j][1:, 1] = grid.position[:, j]
                v_springs[j].set_points_as_corners(col_bufs[j])

            for i in range(N_ROWS):
                row_bufs[i][:, 1] = grid.position[i]
                h_springs[i].set_points_as_corners(row_bufs[i])

            # Update the traces scrolling downward with time
            if dt > 0:
                displacement = grid.displacement()
                for idx, col in enumerate(RECEIVER_COLUMNS):
                    disp = displacement[0, col]
                    px = x_positions[col] + disp * 1.5
                    py = ANCHOR_Y - (grid.time * 10.0)
                    trace_history[col].append(np.array([px, py, 0]))
                    if len(trace_history[col]) > 1:
                        traces[idx].set_points_as_corners(trace_history[col])

        update_system(blocks, 0.0)
        blocks.add_updater(update_system)
        self.wait(15)
        blocks.remove_updater(update_system)