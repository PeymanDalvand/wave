"""Unified live-narration video presentation following the custom 13-part story arc.

Narrative sequence (``SeismicVideoPresentation`` — ignoring ``extra/``):
  01. What Is an Acoustic Wave: Speaking Person, Particle at Distance R & Time T,
      Answered by the Wave Equation (``AcousticWaveQuestionSim``)
  02. Pure Wave Equation Opening (``MassSpringToAcousticWave``) — no seismic context yet!
  03. Fun 2D Grid Wave Propagation Demo (``Grid2DOscillation``)
  04. Marine Seismic Acquisition: Boat, Black Box & Trace Box (``MarineAcquisitionBlackBox``)
  05. Two Approaches to Look at the Recorded Trace Box: Wave Equation vs.
      No Wave Equation / Tomography — surprisingly the main approach! (``TwoTraceApproaches``)
  06. What Is Reflectivity + Two Missing Pieces (Reflectivity & Source) +
      One Location Where We Can Derive Reflectivity: The Well! (``ImpedanceToReflectivity``)
  07. Deriving the Reflectivity Series from Well Logs (``WellLogsToVelocityAndWave``)
  08. Why the Source Pulse Matters + Deriving the Source Pulse at the Well +
      Deriving Reflectivity Across the Whole Survey (``WellTieSourceExtraction``)
  09. "Are We Happy Now? NO — Heavy Noise!" -> Multi-Angle Photographs (``AreWeHappyNoiseBridge``)
  10. Multi-Angle CMP Illumination, Velocity Analysis, NMO & Stacking (``NMOCorrectionSim``)
  11. "Are We Happy Now? NO — Anticlines & Synclines Look Bigger/Smaller!" ->
      Move Traces to True Locations: Migration (``AreWeHappyMigrationBridge``)
  12. Seismic Migration & 2D Reverse Time Migration (``SeismicMigrationSim``)
  13. "Are We Happy Now? YES!" -> Finished Seismic Survey Section (``AreWeHappyFinalSurvey``)

Render the complete presentation:
    manim -qh seismic_presentation.py SeismicVideoPresentation
    manim -pql seismic_presentation.py SeismicVideoPresentation

Or render any individual paced part standalone:
    manim -qh seismic_presentation.py Part01AcousticWaveQuestion
    manim -qh seismic_presentation.py Part13FinishedSurveyFinale
"""

from dataclasses import dataclass
from typing import Type

from manim import *
import numpy as np

from acoustic_wave_question_sim import AcousticWaveQuestionSim
from acoustic_derivation_sim import MassSpringToAcousticWave
from Grid2DOscillation import Grid2DOscillation
from marine_acquisition_black_box_sim import MarineAcquisitionBlackBox
from two_trace_approaches_sim import TwoTraceApproaches
from impedance_to_reflectivity_sim import ImpedanceToReflectivity
from well_log_to_wave_sim import WellLogsToVelocityAndWave
from well_tie_source_extraction_sim import WellTieSourceExtraction
from presentation_story_bridges_sim import (
    AreWeHappyNoiseBridge,
    AreWeHappyMigrationBridge,
    AreWeHappyFinalSurvey,
)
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
BETWEEN_PARTS_PAUSE = 1.0    # Clean breathing beat on dark background between parts


# =============================================================================
# ORDERED 13-PART STORYLINE METADATA
# =============================================================================
@dataclass(frozen=True)
class StoryPartSpec:
    number: int
    title: str
    scene_cls: Type[Scene]
    end_hold: float = TAKEAWAY_MIN_HOLD


STORY_PARTS: tuple[StoryPartSpec, ...] = (
    StoryPartSpec(1, "Acoustic Waves: Speaking Person, Distance R, Time T & The Wave Equation", AcousticWaveQuestionSim),
    StoryPartSpec(2, "Pure Wave Equation Derivation", MassSpringToAcousticWave),
    StoryPartSpec(3, "2D Mass-Spring Grid Wave Propagation", Grid2DOscillation),
    StoryPartSpec(4, "Marine Seismic Acquisition & Recorded Trace Box", MarineAcquisitionBlackBox),
    StoryPartSpec(5, "Two Approaches to Recorded Traces (Wave Eq vs. Tomography)", TwoTraceApproaches),
    StoryPartSpec(6, "Reflectivity, Two Missing Pieces & The Well Location", ImpedanceToReflectivity),
    StoryPartSpec(7, "Deriving the Reflectivity Series from Well Logs", WellLogsToVelocityAndWave),
    StoryPartSpec(8, "Source Pulse Importance, Well Tie & Full-Survey Reflectivity", WellTieSourceExtraction),
    StoryPartSpec(9, "Are We Happy Now? No — Heavy Noise & Multi-Angle Photos", AreWeHappyNoiseBridge),
    StoryPartSpec(10, "NMO Velocity Analysis, Flattening & Stacking Out Noise", NMOCorrectionSim),
    StoryPartSpec(11, "Are We Happy Now? No — Anticline/Syncline Distortion & Migration", AreWeHappyMigrationBridge),
    StoryPartSpec(12, "Seismic Migration & 2D Reverse Time Migration", SeismicMigrationSim),
    StoryPartSpec(13, "Are We Happy Now? Yes — Finished Seismic Survey Section", AreWeHappyFinalSurvey, end_hold=6.0),
)


# =============================================================================
# ISOLATED SCENE PROXY WITH PHYSICS-SAFE SPEAKING PACE
# =============================================================================
class _StorySceneProxy:
    """Runs a standalone Scene subclass inside a host presentation Scene.

    Isolates per-scene helper methods (such as ``_build_earth_column`` or
    ``_vertical_trace_points``) and per-scene attributes (``self.model``,
    ``self.engine``) so parts never collide, while routing ``play`` and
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

        if name in self._STAGE_CLEAR_METHODS and name in sim_cls.__dict__:
            raw_clear = sim_cls.__dict__[name].__get__(self, type(self))

            def _wrapped_clear(*args, **kwargs):
                host._ensure_end_of_act_hold()
                return raw_clear(*args, **kwargs)

            return _wrapped_clear

        for cls in sim_cls.__mro__:
            if cls is Scene or cls is object:
                break
            if name in cls.__dict__:
                attr = cls.__dict__[name]
                if hasattr(attr, "__get__"):
                    return attr.__get__(self, type(self))
                return attr

        return getattr(host, name)


# =============================================================================
# BASE PRESENTATION ENGINE (SPEAKING-PACE CONTROLLER)
# =============================================================================
class PacedPresentationBase(Scene):
    """Base Manim Scene providing physics-aware live-narration pacing."""

    def setup(self):
        self.camera.background_color = BG_COLOR
        self._recent_static_hold = 0.0

    def _has_active_dt_physics(self) -> bool:
        """True when any on-stage mobject has a dt-stepping physics updater."""
        for mob in self.mobjects:
            for member in mob.get_family():
                if member.has_time_based_updater():
                    return True
        return False

    def _paced_play(self, *args, **kwargs):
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
        """Guarantees the speaker gets a full takeaway pause before clearing."""
        self._detach_all_updaters()
        remaining = round(target_hold - self._recent_static_hold, 3)
        if remaining > 0.15:
            Scene.wait(self, remaining)
        self._recent_static_hold = target_hold

    def _fade_clear_all(self, fade_time: float = 0.75, pause_after: float = BETWEEN_PARTS_PAUSE):
        self._detach_all_updaters()
        if self.mobjects:
            Scene.play(self, *[FadeOut(m) for m in list(self.mobjects)], run_time=fade_time)
        self.clear()
        self.camera.background_color = BG_COLOR
        if pause_after > 0:
            Scene.wait(self, pause_after)
        self._recent_static_hold = 0.0

    def run_story_part(self, spec: StoryPartSpec, clear_after: bool = True):
        self.camera.background_color = BG_COLOR
        proxy = _StorySceneProxy(self, spec.scene_cls)
        spec.scene_cls.construct(proxy)
        self._ensure_end_of_act_hold(spec.end_hold)
        if clear_after:
            self._fade_clear_all(fade_time=0.75, pause_after=BETWEEN_PARTS_PAUSE)


# =============================================================================
# FULL END-TO-END PRESENTATION SCENE
# =============================================================================
class SeismicVideoPresentation(PacedPresentationBase):
    """Complete 13-part live-narration video presentation."""

    def construct(self):
        total = len(STORY_PARTS)
        for idx, spec in enumerate(STORY_PARTS):
            is_last = (idx == total - 1)
            self.run_story_part(spec, clear_after=not is_last)


# =============================================================================
# INDIVIDUAL PACED STORY-PART SCENES (OPTIONAL STANDALONE RENDERING)
# =============================================================================
class Part01AcousticWaveQuestion(PacedPresentationBase):
    def construct(self):
        self.run_story_part(STORY_PARTS[0], clear_after=False)


class Part02WaveEquation(PacedPresentationBase):
    def construct(self):
        self.run_story_part(STORY_PARTS[1], clear_after=False)


class Part03Grid2DOscillation(PacedPresentationBase):
    def construct(self):
        self.run_story_part(STORY_PARTS[2], clear_after=False)


class Part04MarineAcquisition(PacedPresentationBase):
    def construct(self):
        self.run_story_part(STORY_PARTS[3], clear_after=False)


class Part05TwoApproaches(PacedPresentationBase):
    def construct(self):
        self.run_story_part(STORY_PARTS[4], clear_after=False)


class Part06ReflectivityAndMissingPieces(PacedPresentationBase):
    def construct(self):
        self.run_story_part(STORY_PARTS[5], clear_after=False)


class Part07WellLogsToReflectivity(PacedPresentationBase):
    def construct(self):
        self.run_story_part(STORY_PARTS[6], clear_after=False)


class Part08SourcePulseAndWellTie(PacedPresentationBase):
    def construct(self):
        self.run_story_part(STORY_PARTS[7], clear_after=False)


class Part09AreWeHappyNoise(PacedPresentationBase):
    def construct(self):
        self.run_story_part(STORY_PARTS[8], clear_after=False)


class Part10NMOCorrectionAndStack(PacedPresentationBase):
    def construct(self):
        self.run_story_part(STORY_PARTS[9], clear_after=False)


class Part11AreWeHappyMigration(PacedPresentationBase):
    def construct(self):
        self.run_story_part(STORY_PARTS[10], clear_after=False)


class Part12SeismicMigration(PacedPresentationBase):
    def construct(self):
        self.run_story_part(STORY_PARTS[11], clear_after=False)


class Part13FinishedSurveyFinale(PacedPresentationBase):
    def construct(self):
        self.run_story_part(STORY_PARTS[12], clear_after=False)
