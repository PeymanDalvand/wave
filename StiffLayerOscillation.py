"""Compare the uniform chain with one that contains a stiffer middle layer."""

from importlib import import_module

from manim import Scene

play_chain = import_module("3_LargeCoupledOscillation").play_chain
STIFF_BAND = (0.44, 0.76)


class StiffLayerOscillation(Scene):
    """Show the effect of a stiffness contrast on the same receiver trace."""

    def construct(self):
        play_chain(self, stiff_band=STIFF_BAND)