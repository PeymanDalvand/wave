"""Unified live-narration video presentation for the 9 seismic imaging scenes.

Combines all 9 active root simulation scenes (ignoring ``extra/``) into a
cohesive, speaker-paced presentation with chapter title cards, progress strip,
opening roadmap, and closing workflow summary:

  1. MarineAcquisitionBlackBox  (marine_acquisition_black_box_sim.py)
  2. TwoTraceApproaches         (two_trace_approaches_sim.py)
  3. MassSpringToAcousticWave   (acoustic_derivation_sim.py)
  4. Grid2DOscillation          (Grid2DOscillation.py)
  5. WellLogsToVelocityAndWave  (well_log_to_wave_sim.py)
  6. ImpedanceToReflectivity    (impedance_to_reflectivity_sim.py)
  7. WellTieSourceExtraction    (well_tie_source_extraction_sim.py)
  8. NMOCorrectionSim           (nmo_correction_sim.py)
  9. SeismicMigrationSim        (seismic_migration_sim.py)

Render the full presentation (1080p60 high quality or 480p15 preview):
    manim -qh seismic_presentation.py SeismicVideoPresentation
    manim -pql seismic_presentation.py SeismicVideoPresentation

Or render any individual paced chapter standalone:
    manim -qh seismic_presentation.py Chapter1Acquisition
    manim -qh seismic_presentation.py Chapter2TwoApproaches
    manim -qh seismic_presentation.py Chapter9SeismicMigrationRTM
"""

from dataclasses import dataclass
from typing import Type

from manim import *
import numpy as np

from marine_acquisition_black_box_sim import MarineAcquisitionBlackBox
from two_trace_approaches_sim import TwoTraceApproaches
from acoustic_derivation_sim import MassSpringToAcousticWave
from Grid2DOscillation import Grid2DOscillation
from well_log_to_wave_sim import WellLogsToVelocityAndWave
from impedance_to_reflectivity_sim import ImpedanceToReflectivity
from well_tie_source_extraction_sim import WellTieSourceExtraction
from nmo_correction_sim import NMOCorrectionSim
from seismic_migration_sim import SeismicMigrationSim


# =============================================================================
# SPEAKING-PACE CONFIGURATION (TUNE HERE IF NEEDED)
# =============================================================================
BG_COLOR = "#0b0f17"

# Multiplies non-physics visual transitions & ValueTracker sweeps (~1.35x slower)
PRESENTATION_PACE = 1.35

# Scales static speaking holds (while preserving dt-calibrated physics updaters)
HOLD_SCALE = 1.65
MID_BEAT_MIN_HOLD = 2.4      # Mid-act pauses (>= 0.75s) expand to at least 2.4s
TAKEAWAY_MIN_HOLD = 3.8      # Equations & end-of-act takeaways hold >= 3.8s
TAKEAWAY_MAX_HOLD = 5.2      # Cap individual holds so pacing never drags

# Title & summary card hold times (seconds)
OPENING_CARD_HOLD = 4.0
CHAPTER_CARD_HOLD = 3.5
CLOSING_CARD_HOLD = 5.0


# =============================================================================
# CHAPTER METADATA
# =============================================================================
@dataclass(frozen=True)
class ChapterSpec:
    number: int
    short_tag: str
    title: str
    subtitle: str
    speaking_prompt: str
    scene_cls: Type[Scene]


CHAPTERS: tuple[ChapterSpec, ...] = (
    ChapterSpec(
        number=1,
        short_tag="Acquisition",
        title="Peering Into the Subsurface Black Box",
        subtitle="Marine seismic acquisition — sending sound down and listening for echoes",
        speaking_prompt="Surface echo traces are our only measurement of the hidden rock layers below.",
        scene_cls=MarineAcquisitionBlackBox,
    ),
    ChapterSpec(
        number=2,
        short_tag="Two Ways",
        title="Two Ways to Look at Recorded Traces",
        subtitle="Wave-equation physics vs. No-wave-equation travel-time tomography",
        speaking_prompt="Surprisingly, the no-wave-equation (tomography) route is the main way we look into traces.",
        scene_cls=TwoTraceApproaches,
    ),
    ChapterSpec(
        number=3,
        short_tag="Wave Physics",
        title="From Mass-Spring Chains to the Wave Equation",
        subtitle="Oscillation amplitude, coupled neighbors, and the continuum limit",
        speaking_prompt="Local restoring forces propagate disturbances at wave speed v = √(κ / ρ).",
        scene_cls=MassSpringToAcousticWave,
    ),
    ChapterSpec(
        number=4,
        short_tag="2D Lattice",
        title="A 2D Lattice Shot Gather",
        subtitle="Wavefront spreading, layer reflection, and 10 scrolling receiver traces",
        speaking_prompt="Extending mass-spring coupling to 2D shows how one shot illuminates an offset array.",
        scene_cls=Grid2DOscillation,
    ),
    ChapterSpec(
        number=5,
        short_tag="Well Logs",
        title="Unlocking Wave Speed from Well Logs",
        subtitle="Wireline logging (Gamma Ray, Density, Sonic) and 1D wave simulation",
        speaking_prompt="Borehole logs measure rock speed Vp(z) and density ρb(z) directly inside the Earth.",
        scene_cls=WellLogsToVelocityAndWave,
    ),
    ChapterSpec(
        number=6,
        short_tag="Impedance",
        title="Acoustic Impedance & Reflectivity Spikes",
        subtitle="Why rock contrasts echo while uniform rock interiors stay silent",
        speaking_prompt="Steps in acoustic impedance Z = ρ · Vp generate signed reflection spikes at boundaries.",
        scene_cls=ImpedanceToReflectivity,
    ),
    ChapterSpec(
        number=7,
        short_tag="Well Tie",
        title="The Source Pulse, Well Ties & De-blurring",
        subtitle="Extracting the unknown source wavelet to sharpen the seismic survey",
        speaking_prompt="Matching well reflectivity to surface data lets us remove source ringing across the section.",
        scene_cls=WellTieSourceExtraction,
    ),
    ChapterSpec(
        number=8,
        short_tag="NMO & Stack",
        title="Normal Moveout (NMO) & Multi-Offset Stacking",
        subtitle="Velocity semblance, hyperbola flattening, stretch mute, and noise cancellation",
        speaking_prompt="Aligning multi-angle CMP reflections cancels random noise into a crisp stacked section.",
        scene_cls=NMOCorrectionSim,
    ),
    ChapterSpec(
        number=9,
        short_tag="2D RTM",
        title="Seismic Migration & 2D Reverse Time Migration",
        subtitle="Rewinding the 2D wavefield to focus curved structures into true position",
        speaking_prompt="Cross-correlating forward and time-reversed 2D waves places the anticline trap accurately.",
        scene_cls=SeismicMigrationSim,
    ),
)


# =============================================================================
# ISOLATED CHAPTER PROXY WITH PHYSICS-SAFE SPEAKING PACE
# =============================================================================
class _ChapterSceneProxy:
    """Runs a standalone Scene subclass inside a host presentation Scene.

    Isolates per-scene helper methods (such as ``_build_earth_column`` or
    ``_vertical_trace_points``) and per-scene attributes (``self.model``,
    ``self.engine``) so chapters never collide, while routing ``play`` and
    ``wait`` through the host scene's physics-safe speaking-pace controller.
    """

    _STAGE_CLEAR_METHODS = frozenset({"_clear_stage", "clear_stage"})

    def __init__(self, host_scene: "PacedPresentationBase", sim_cls: Type[Scene]):
        object.__setattr__(self, "_host", host_scene)
        object.__setattr__(self, "_sim_cls", sim_cls)

    def __getattr__(self, name: str):
        host = object.__getattribute__(self, "_host")
        sim_cls = object.__getattribute__(self, "_sim_cls")

        if name == "play":
            return host._paced_play
        if name == "wait":
            return host._paced_wait

        # Intercept stage-clearing helpers to guarantee an end-of-act hold first
        if name in self._STAGE_CLEAR_METHODS and name in sim_cls.__dict__:
            raw_clear = sim_cls.__dict__[name].__get__(self, type(self))

            def _wrapped_clear(*args, **kwargs):
                host._ensure_end_of_act_hold()
                return raw_clear(*args, **kwargs)

            return _wrapped_clear

        # Look up methods/descriptors defined on the simulation Scene subclass
        for cls in sim_cls.__mro__:
            if cls is Scene or cls is object:
                break
            if name in cls.__dict__:
                attr = cls.__dict__[name]
                if hasattr(attr, "__get__"):
                    return attr.__get__(self, type(self))
                return attr

        # Delegate remaining Manim Scene attributes (camera, mobjects, add, etc.)
        return getattr(host, name)


# =============================================================================
# BASE PRESENTATION ENGINE (CARDS + SPEAKING-PACE CONTROLLER)
# =============================================================================
class PacedPresentationBase(Scene):
    """Base Manim Scene providing chapter cards and physics-aware pacing."""

    def setup(self):
        self.camera.background_color = BG_COLOR
        self._recent_static_hold = 0.0

    @staticmethod
    def _fit_text(content: str, font_size: int = 24, color=WHITE, max_width: float = 12.2) -> Text:
        txt = Text(content, font_size=font_size, color=color)
        if txt.width > max_width:
            txt.scale_to_fit_width(max_width)
        return txt

    def _has_active_dt_physics(self) -> bool:
        """True when any on-stage mobject has a dt-stepping physics updater."""
        for mob in self.mobjects:
            for member in mob.get_family():
                if member.has_time_based_updater():
                    return True
        return False

    def _paced_play(self, *args, **kwargs):
        # Preserve exact timing if a dt-based physics updater is actively stepping
        if self._has_active_dt_physics():
            self._recent_static_hold = 0.0
            return Scene.play(self, *args, **kwargs)

        run_time = float(kwargs.get("run_time", 1.0))
        only_fadeouts = len(args) > 0 and all(isinstance(a, FadeOut) for a in args)

        if only_fadeouts:
            kwargs["run_time"] = min(max(run_time * 1.15, 0.55), 0.85)
        else:
            kwargs["run_time"] = round(run_time * PRESENTATION_PACE, 3)

        self._recent_static_hold = 0.0
        return Scene.play(self, *args, **kwargs)

    def _paced_wait(self, duration: float = 1.0, *args, **kwargs):
        dur = float(duration)
        # Never alter duration while a dt-based physics solver is integrating!
        if self._has_active_dt_physics():
            self._recent_static_hold = 0.0
            return Scene.wait(self, dur, *args, **kwargs)

        if dur < 0.75:
            paced = round(dur * PRESENTATION_PACE, 3)
        elif dur < 1.75:
            paced = round(max(MID_BEAT_MIN_HOLD, dur * HOLD_SCALE), 3)
        else:
            paced = round(float(np.clip(dur * HOLD_SCALE, TAKEAWAY_MIN_HOLD, TAKEAWAY_MAX_HOLD)), 3)

        self._recent_static_hold += paced
        return Scene.wait(self, paced, *args, **kwargs)

    def _detach_all_updaters(self):
        for mob in self.mobjects:
            for member in mob.get_family():
                member.clear_updaters()

    def _ensure_end_of_act_hold(self, target_hold: float = TAKEAWAY_MIN_HOLD):
        """Guarantees the speaker gets a full takeaway pause before clearing an act."""
        self._detach_all_updaters()
        remaining = round(target_hold - self._recent_static_hold, 3)
        if remaining > 0.15:
            Scene.wait(self, remaining)
        self._recent_static_hold = target_hold

    def _fade_clear_all(self, fade_time: float = 0.7):
        self._detach_all_updaters()
        if self.mobjects:
            Scene.play(self, *[FadeOut(m) for m in list(self.mobjects)], run_time=fade_time)
        self.clear()
        self.camera.background_color = BG_COLOR
        self._recent_static_hold = 0.0

    # -------------------------------------------------------------------------
    # PRESENTATION CARDS (OPENING, CHAPTER DIVIDERS, CLOSING RECAP)
    # -------------------------------------------------------------------------
    def _build_progress_strip(self, active_number: int) -> VGroup:
        total = len(CHAPTERS)
        xs = np.linspace(-5.95, 5.95, total)
        y = 3.22

        track = Line([xs[0], y, 0], [xs[-1], y, 0], color=GREY_D, stroke_width=2.2)
        done_end_x = xs[max(0, active_number - 1)]
        done_track = Line([xs[0], y, 0], [done_end_x, y, 0], color=TEAL_B, stroke_width=2.8)

        nodes = VGroup()
        tags = VGroup()
        for idx, spec in enumerate(CHAPTERS):
            num = idx + 1
            x = float(xs[idx])
            if num < active_number:
                fill_c, stroke_c, txt_c, r = "#134E4A", TEAL_B, TEAL_B, 0.16
            elif num == active_number:
                fill_c, stroke_c, txt_c, r = "#3B2F0B", YELLOW_C, YELLOW_C, 0.21
            else:
                fill_c, stroke_c, txt_c, r = "#161E2E", GREY_D, GREY_C, 0.15

            circ = Circle(
                radius=r, fill_color=fill_c, fill_opacity=1.0,
                stroke_color=stroke_c, stroke_width=2.2 if num == active_number else 1.5,
            ).move_to([x, y, 0])
            num_lbl = self._fit_text(str(num), 13 if num != active_number else 15, txt_c).move_to(circ)
            tag_lbl = self._fit_text(
                spec.short_tag, 11 if num != active_number else 12,
                YELLOW_C if num == active_number else (TEAL_B if num < active_number else GREY_C),
                max_width=1.28,
            ).next_to(circ, DOWN, buff=0.10)
            nodes.add(VGroup(circ, num_lbl))
            tags.add(tag_lbl)

        return VGroup(track, done_track, nodes, tags)

    def play_opening_card(self):
        self.camera.background_color = BG_COLOR

        eyebrow = self._fit_text(
            "SEISMIC IMAGING PRESENTATION  •  FROM SURFACE ECHOES TO SUBSURFACE MAPS",
            15, TEAL_B, max_width=11.8,
        ).move_to([0, 2.75, 0])

        main_title = self._fit_text(
            "Revealing the Underground with Sound Waves",
            39, WHITE, max_width=12.2,
        ).move_to([0, 1.98, 0])

        divider = Line([-4.6, 1.44, 0], [4.6, 1.44, 0], color=BLUE_D, stroke_width=2.0)

        subtitle = self._fit_text(
            "Tomography vs. Wave Physics  •  Well Logs & Impedance  •  Well-Tie De-blurring  •  NMO & 2D RTM",
            18, BLUE_B, max_width=12.2,
        ).move_to([0, 0.96, 0])

        # 3x3 roadmap grid previewing the 9 chapters
        cards = VGroup()
        for spec in CHAPTERS:
            box = RoundedRectangle(
                width=3.92, height=0.80, corner_radius=0.10,
                fill_color="#131B2B", fill_opacity=0.95,
                stroke_color=BLUE_D if spec.number <= 5 else TEAL_D, stroke_width=1.5,
            )
            num_txt = self._fit_text(f"0{spec.number}", 14, YELLOW_C).move_to(
                box.get_corner(UL) + np.array([0.30, -0.22, 0])
            )
            tag_txt = self._fit_text(spec.short_tag, 16, WHITE, max_width=3.10).next_to(
                num_txt, RIGHT, buff=0.14
            )
            desc_txt = self._fit_text(spec.title, 11, GREY_B, max_width=3.60).move_to(
                box.get_center() + np.array([0.0, -0.17, 0])
            )
            cards.add(VGroup(box, num_txt, tag_txt, desc_txt))

        row1 = VGroup(*cards[:3]).arrange(RIGHT, buff=0.24)
        row2 = VGroup(*cards[3:6]).arrange(RIGHT, buff=0.24)
        row3 = VGroup(*cards[6:]).arrange(RIGHT, buff=0.24)
        roadmap = VGroup(row1, row2, row3).arrange(DOWN, buff=0.20).move_to([0, -1.32, 0])

        Scene.play(self, FadeIn(eyebrow), Write(main_title), Create(divider), run_time=1.2)
        Scene.play(
            self,
            FadeIn(subtitle),
            LaggedStart(*(FadeIn(c, shift=UP * 0.12) for c in cards), lag_ratio=0.07),
            run_time=1.4,
        )
        Scene.wait(self, OPENING_CARD_HOLD)
        self._fade_clear_all(fade_time=0.75)

    def play_chapter_card(self, spec: ChapterSpec):
        self.camera.background_color = BG_COLOR
        progress = self._build_progress_strip(spec.number)

        badge_bg = RoundedRectangle(
            width=2.55, height=0.44, corner_radius=0.10,
            fill_color="#2A210B", fill_opacity=0.95, stroke_color=YELLOW_C, stroke_width=1.6,
        )
        badge_txt = self._fit_text(
            f"CHAPTER {spec.number:02d} / {len(CHAPTERS):02d}", 15, YELLOW_C, max_width=2.30
        ).move_to(badge_bg)
        badge = VGroup(badge_bg, badge_txt).move_to([0, 1.35, 0])

        title = self._fit_text(spec.title, 36, WHITE, max_width=11.8).move_to([0, 0.48, 0])
        subtitle = self._fit_text(spec.subtitle, 20, BLUE_B, max_width=11.6).move_to([0, -0.25, 0])

        prompt_box = RoundedRectangle(
            width=11.2, height=0.92, corner_radius=0.12,
            fill_color="#121A2A", fill_opacity=0.95, stroke_color=TEAL_D, stroke_width=1.6,
        ).move_to([0, -1.55, 0])
        prompt_txt = self._fit_text(
            spec.speaking_prompt, 18, TEAL_A, max_width=10.6
        ).move_to(prompt_box)
        prompt_group = VGroup(prompt_box, prompt_txt)

        Scene.play(
            self,
            FadeIn(progress),
            FadeIn(badge, scale=1.05),
            FadeIn(title, shift=UP * 0.10),
            run_time=0.95,
        )
        Scene.play(self, FadeIn(subtitle), FadeIn(prompt_group), run_time=0.75)
        Scene.wait(self, CHAPTER_CARD_HOLD)
        self._fade_clear_all(fade_time=0.65)

    def play_closing_card(self):
        self.camera.background_color = BG_COLOR

        eyebrow = self._fit_text("COMPLETE SEISMIC IMAGING WORKFLOW", 15, TEAL_B).move_to([0, 3.12, 0])
        title = self._fit_text(
            "From Surface Echoes to True Subsurface Structure",
            35, WHITE, max_width=12.0,
        ).move_to([0, 2.46, 0])

        summary_points = [
            ("01  Acquisition", "Record surface echo traces over the black box"),
            ("02  Two Ways", "Wave equation vs. main tomography approach"),
            ("03  Wave Equation", "Link stiffness & density via v = √(κ / ρ)"),
            ("04  2D Lattice", "Model wavefronts & 10-receiver shot gathers"),
            ("05  Well Logs", "Measure depth velocity Vp(z) in a borehole"),
            ("06  Impedance", "Turn Z = ρ·Vp steps into reflectivity spikes"),
            ("07  Well Tie", "Extract the source pulse & de-blur traces"),
            ("08  NMO & Stack", "Flatten CMP hyperbolas & stack out noise"),
            ("09  2D RTM", "Migrate tilted echoes to the anticline trap"),
        ]

        items = VGroup()
        for head, body in summary_points:
            card = RoundedRectangle(
                width=3.92, height=0.84, corner_radius=0.10,
                fill_color="#131B2B", fill_opacity=0.95, stroke_color=BLUE_D, stroke_width=1.5,
            )
            h_txt = self._fit_text(head, 16, YELLOW_C, max_width=3.55).move_to(
                card.get_top() + np.array([0.0, -0.23, 0])
            ).align_to(card.get_left() + np.array([0.20, 0, 0]), LEFT)
            b_txt = self._fit_text(body, 12, GREY_A, max_width=3.55).move_to(
                card.get_bottom() + np.array([0.0, 0.22, 0])
            ).align_to(card.get_left() + np.array([0.20, 0, 0]), LEFT)
            items.add(VGroup(card, h_txt, b_txt))

        r1 = VGroup(*items[:3]).arrange(RIGHT, buff=0.24)
        r2 = VGroup(*items[3:6]).arrange(RIGHT, buff=0.24)
        r3 = VGroup(*items[6:]).arrange(RIGHT, buff=0.24)
        grid = VGroup(r1, r2, r3).arrange(DOWN, buff=0.22).move_to([0, -0.25, 0])

        closing_note = self._fit_text(
            "Physics + Tomography + Well Ground Truth + Signal Processing + Migration = Subsurface Image",
            18, TEAL_A, max_width=12.2,
        ).move_to([0, -3.28, 0])

        Scene.play(self, FadeIn(eyebrow), Write(title), run_time=1.0)
        Scene.play(
            self,
            LaggedStart(*(FadeIn(it, shift=UP * 0.10) for it in items), lag_ratio=0.08),
            run_time=1.6,
        )
        Scene.play(self, FadeIn(closing_note), run_time=0.8)
        Scene.wait(self, CLOSING_CARD_HOLD)

    def run_chapter(self, spec: ChapterSpec, include_card: bool = True, clear_after: bool = True):
        if include_card:
            self.play_chapter_card(spec)
        proxy = _ChapterSceneProxy(self, spec.scene_cls)
        spec.scene_cls.construct(proxy)
        self._ensure_end_of_act_hold(TAKEAWAY_MIN_HOLD)
        if clear_after:
            self._fade_clear_all(fade_time=0.75)


# =============================================================================
# FULL END-TO-END PRESENTATION SCENE
# =============================================================================
class SeismicVideoPresentation(PacedPresentationBase):
    """Complete 9-chapter live-narration video presentation."""

    def construct(self):
        self.play_opening_card()
        for spec in CHAPTERS:
            self.run_chapter(spec, include_card=True, clear_after=True)
        self.play_closing_card()


# =============================================================================
# INDIVIDUAL PACED CHAPTER SCENES (OPTIONAL PER-CHAPTER RENDERING)
# =============================================================================
class Chapter1Acquisition(PacedPresentationBase):
    def construct(self):
        self.run_chapter(CHAPTERS[0], include_card=True, clear_after=False)


class Chapter2TwoApproaches(PacedPresentationBase):
    def construct(self):
        self.run_chapter(CHAPTERS[1], include_card=True, clear_after=False)


class Chapter3AcousticDerivation(PacedPresentationBase):
    def construct(self):
        self.run_chapter(CHAPTERS[2], include_card=True, clear_after=False)


class Chapter4LatticeShotGather(PacedPresentationBase):
    def construct(self):
        self.run_chapter(CHAPTERS[3], include_card=True, clear_after=False)


class Chapter5WellLogsToWave(PacedPresentationBase):
    def construct(self):
        self.run_chapter(CHAPTERS[4], include_card=True, clear_after=False)


class Chapter6ImpedanceToReflectivity(PacedPresentationBase):
    def construct(self):
        self.run_chapter(CHAPTERS[5], include_card=True, clear_after=False)


class Chapter7WellTieDeconvolution(PacedPresentationBase):
    def construct(self):
        self.run_chapter(CHAPTERS[6], include_card=True, clear_after=False)


class Chapter8NMOCorrectionAndStack(PacedPresentationBase):
    def construct(self):
        self.run_chapter(CHAPTERS[7], include_card=True, clear_after=False)


class Chapter9SeismicMigrationRTM(PacedPresentationBase):
    def construct(self):
        self.run_chapter(CHAPTERS[8], include_card=True, clear_after=False)
