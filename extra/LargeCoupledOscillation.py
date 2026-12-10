"""From a pair of coupled masses to propagation and recording in a 1D medium."""

from manim import *
import numpy as np

from seismic_lib import MassSpringChain1D

NUM_BLOCKS = 100
TOTAL_LENGTH = 5.4
ANCHOR = np.array([-2.35, 2.45, 0])
RECEIVER_INDEX = 32
SHALLOW_INDEX = 21
SPONGE_START = 0.76
SIM_DURATION = 0.65
PLAYBACK_DURATION = 12
BLOCK_SIDE = 0.044


def shaded_block(front_color, top_color, side_color):
    front = Square(side_length=0.8, fill_color=front_color, fill_opacity=1,
                   stroke_color=top_color, stroke_width=1.2)
    depth = RIGHT * 0.16 + UP * 0.12
    upper_left, upper_right, lower_right = (front.get_corner(corner) for corner in (UL, UR, DR))
    top = Polygon(upper_left, upper_right, upper_right + depth, upper_left + depth,
                  fill_color=top_color, fill_opacity=1, stroke_width=0)
    side = Polygon(upper_right, lower_right, lower_right + depth, upper_right + depth,
                   fill_color=side_color, fill_opacity=1, stroke_width=0)
    return VGroup(top, side, front)


def metallic_coil(start, end):
    fraction = np.linspace(0, 1, 101)
    phase = fraction * 5 * TAU
    taper = np.minimum(1, 10 * np.minimum(fraction, 1 - fraction))
    points = start + fraction[:, None] * (end - start)
    points[:, 0] += 0.14 * taper * np.cos(phase)
    points[:, 1] += 0.03 * taper * np.sin(phase)
    return VGroup(*[
        VMobject(stroke_color=color, stroke_width=width).set_points_as_corners(points)
        for color, width in ((GREY_D, 6), (GREY_A, 2.5))
    ])


def play_chain(scene, *, stiff_band=None, intro=None):
    """Use the same source, receiver, axes and playback for both media."""
    chain = MassSpringChain1D(
        n=NUM_BLOCKS, total_length=TOTAL_LENGTH, total_mass=5.0,
        base_stiffness=15.0, gravity=0, anchor_y=ANCHOR[1],
        stiff_band=stiff_band, sponge_start_frac=SPONGE_START,
    )
    chain.apply_gaussian_pulse(10, 4, amplitude=0.035)
    rest_y = np.r_[ANCHOR[1], chain.equilibrium]
    stiff_start, stiff_end = [int(NUM_BLOCKS * edge) for edge in stiff_band] if stiff_band else (0, 0)

    def block_color(index):
        if index >= chain.sponge_start:
            return GREY_D
        return GREEN_C if stiff_start <= index < stiff_end else BLUE_C

    blocks = VGroup(*[
        Square(side_length=BLOCK_SIDE, fill_color=block_color(index), fill_opacity=1, stroke_width=0)
        for index in range(chain.n)
    ])
    links = VGroup(*[Line(stroke_width=2.5) for _ in blocks])
    ceiling = Line(LEFT * 0.65, RIGHT * 0.65, color=GREY_B).move_to(ANCHOR)
    title = Text(
        "A Traveling Wave Meets a Stiffer Layer" if stiff_band else "From Coupled Motion to a Traveling Wave",
        font_size=32,
    ).to_edge(UP, buff=0.25)
    plot_heading = Text("Receiver displacement", font_size=24, color=YELLOW).move_to([2.75, 2.05, 0])
    axes = Axes(
        x_range=[0, SIM_DURATION, 0.1], y_range=[-0.04, 0.04, 0.02],
        x_length=5.15, y_length=2.7,
        axis_config={"include_numbers": True, "font_size": 17, "include_tip": False},
    ).move_to([2.75, -0.05, 0])
    time_label = Text("Simulation time (s)", font_size=17).next_to(axes, DOWN, buff=0.22)
    trace = VMobject(stroke_color=YELLOW, stroke_width=2.5)
    receiver_dot = Dot(radius=0.058, color=YELLOW)
    probe_dot = Dot(radius=0.047, color=GREY_A)
    receiver_label = Text("Receiver", font_size=18, color=YELLOW).next_to(
        [ANCHOR[0], chain.equilibrium[RECEIVER_INDEX], 0], LEFT, buff=0.26,
    )
    shallow_label = Text("Shallow marker", font_size=17, color=GREY_A).next_to(
        [ANCHOR[0], chain.equilibrium[SHALLOW_INDEX], 0], LEFT, buff=0.26,
    )
    tie = DashedLine(stroke_color=YELLOW, stroke_width=1.2, stroke_opacity=0, dash_length=0.09)

    def region(start, end, label, color):
        top, bottom = rest_y[start], rest_y[end]
        bar = Line([ANCHOR[0] - 0.16, top, 0], [ANCHOR[0] - 0.16, bottom, 0],
                   stroke_color=color, stroke_width=3)
        return VGroup(bar, Text(label, font_size=17, color=color).next_to(bar, LEFT, buff=0.14))

    regions = VGroup(region(chain.sponge_start, chain.n, "Absorbing boundary", GREY_B))
    if stiff_band:
        regions.add(region(stiff_start, stiff_end, "Stiffer layer", GREEN_C))
    else:
        regions.add(Text("Uniform medium", font_size=19, color=BLUE_B).next_to(ceiling, LEFT, buff=0.2))

    legend = VGroup(Text("Compression", font_size=17, color=RED_B),
                    Text("Extension", font_size=17, color=BLUE_B)).arrange(RIGHT, buff=0.35)
    legend.move_to([2.75, -2.35, 0])
    history = [[0, chain.displacement()[RECEIVER_INDEX]]]
    arrived = False

    def refresh_geometry():
        positions = np.column_stack((np.full(chain.n + 1, ANCHOR[0]),
                                     np.r_[ANCHOR[1], chain.position], np.zeros(chain.n + 1)))
        strain = (np.diff(rest_y) - np.diff(positions[:, 1])) / (TOTAL_LENGTH / NUM_BLOCKS)
        displacement = chain.displacement()
        for index, (block, link) in enumerate(zip(blocks, links)):
            block.move_to(positions[index + 1])
            link.put_start_and_end_on(positions[index], positions[index + 1])
            color = RED_B if strain[index] < 0 else BLUE_B
            neutral = GREY_E if index >= chain.sponge_start else GREY_D
            strength = min(abs(strain[index]) * 32, 1)
            link.set_stroke(interpolate_color(neutral, color, strength), width=2 + strength * 8)
        receiver_dot.move_to(positions[RECEIVER_INDEX + 1])
        probe_dot.move_to(positions[SHALLOW_INDEX + 1])
        for marker, index in ((receiver_dot, RECEIVER_INDEX), (probe_dot, SHALLOW_INDEX)):
            marker.set_stroke(marker.get_fill_color(), width=min(abs(displacement[index]) * 480, 7))

    def advance(_mob, dt):
        nonlocal arrived
        step = min(dt * SIM_DURATION / PLAYBACK_DURATION, SIM_DURATION - chain.time)
        if step <= 0:
            return
        chain.step(step)
        refresh_geometry()
        displacement = chain.displacement()[RECEIVER_INDEX]
        history.append([chain.time, displacement])
        arrived = arrived or abs(displacement) >= 0.002
        if arrived:
            points = [axes.c2p(time, value) for time, value in history]
            trace.set_points_as_corners(points)
            tie.put_start_and_end_on(receiver_dot.get_right(), points[-1])
            tie.set_stroke(opacity=0.5)

    refresh_geometry()
    driver = VectorizedPoint()
    scene.add(driver)
    display = VGroup(regions, links, blocks, ceiling, title, legend, axes, plot_heading, time_label,
                     probe_dot, shallow_label, receiver_dot, receiver_label)
    if intro is not None:
        scene.play(FadeOut(intro), FadeIn(display), run_time=0.65)
    else:
        scene.add(display)
    scene.add(tie, trace)
    driver.add_updater(advance)
    scene.wait(PLAYBACK_DURATION)
    driver.clear_updaters()
    scene.wait(0.6)


class LargeCoupledOscillation(Scene):
    """Show a pulse traveling through a uniform chain and reaching a receiver."""

    def construct(self):
        anchor = np.array([-3.7, 2.75, 0])
        upper = shaded_block(BLUE_D, BLUE_B, BLUE_E).move_to(anchor + DOWN * 1.55)
        lower = shaded_block(RED_D, RED_B, RED_E).move_to(anchor + DOWN * 3.25)
        springs = VGroup(metallic_coil(anchor, upper[2].get_top()),
                         metallic_coil(upper[2].get_bottom(), lower[2].get_top()))
        ceiling = Line(LEFT * 2, RIGHT * 2, stroke_width=4).move_to(anchor)
        pair = VGroup(springs, upper, lower)
        title = Text("Two Coupled Masses", font_size=32).to_edge(UP, buff=0.25)
        self.add(ceiling, pair, title)
        self.wait(0.45)
        self.play(pair.animate.scale(BLOCK_SIDE / upper[2].width).next_to(ANCHOR, DOWN, buff=0),
                  ceiling.animate.scale(0.325).move_to(ANCHOR), run_time=1.35)
        play_chain(self, intro=VGroup(ceiling, pair, title))