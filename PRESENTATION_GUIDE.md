# Seismic Video Presentation — Render & Live Speaker Guide

[`seismic_presentation.py`](seismic_presentation.py) combines all 9 root simulation scenes into a unified **10:47** live-narration video presentation (ignoring `extra/`), with an opening roadmap, chapter divider cards, progress bar, physics-safe `1.35x` transition pacing, `3.8–5.2s` equation/takeaway holds, and a closing workflow summary.

---

## 1. Render Commands

### Render the new scene standalone
```bash
manim -pql two_trace_approaches_sim.py TwoTraceApproaches
manim -qh two_trace_approaches_sim.py TwoTraceApproaches
```

### Render the complete 9-chapter presentation (single MP4)
```bash
# High quality (1080p, 60 fps)
manim -qh seismic_presentation.py SeismicVideoPresentation

# Fast preview (480p, 15 fps)
manim -pql seismic_presentation.py SeismicVideoPresentation

# Medium quality (720p, 30 fps)
manim -qm seismic_presentation.py SeismicVideoPresentation
```

### Render individual paced chapters (optional)
Each chapter can also be rendered on its own with its chapter title card and live-speaking pace:
```bash
manim -qh seismic_presentation.py Chapter1Acquisition
manim -qh seismic_presentation.py Chapter2TwoApproaches
manim -qh seismic_presentation.py Chapter3AcousticDerivation
manim -qh seismic_presentation.py Chapter4LatticeShotGather
manim -qh seismic_presentation.py Chapter5WellLogsToWave
manim -qh seismic_presentation.py Chapter6ImpedanceToReflectivity
manim -qh seismic_presentation.py Chapter7WellTieDeconvolution
manim -qh seismic_presentation.py Chapter8NMOCorrectionAndStack
manim -qh seismic_presentation.py Chapter9SeismicMigrationRTM
```

### Adjusting the speaking pace
At the top of `seismic_presentation.py`, you can fine-tune the pace with single constants (without disturbing any `dt`-stepped physics simulations):
- `PRESENTATION_PACE = 1.35` — scales visual animations and `ValueTracker` sweeps (`1.0` = original speed, `1.5` = slower).
- `HOLD_SCALE = 1.65` — scales static speaking pauses.
- `TAKEAWAY_MIN_HOLD = 3.8` / `TAKEAWAY_MAX_HOLD = 5.2` — minimum/maximum hold duration on equations and end-of-act takeaways.
- `CHAPTER_CARD_HOLD = 3.5` — hold time on each chapter divider slide.

---

## 2. Timestamped Live Narration Cue Sheet (`10:47` Total)

| Timecode | Segment | Duration | Live Narration Talking Points |
| :--- | :--- | :---: | :--- |
| `00:00 – 00:08` | **Opening Title & 9-Step Roadmap** | `8.3s` | Introduce the central question: how do we turn sound echoes recorded at the surface into an accurate image of underground rock layers and traps? |
| `00:08 – 00:38` | **Chapter 1 — Peering Into the Subsurface Black Box** (`MarineAcquisitionBlackBox`) | `29.7s` | A survey vessel fires an acoustic source and listens along a 10-hydrophone streamer. We cannot see through solid rock — these 10 recorded wiggle traces are **our only clue** to unlock what lies below. |
| `00:38 – 01:22` | **Chapter 2 — Two Ways to Look at Recorded Traces** (`TwoTraceApproaches`) | `43.5s` | Starting from that exact 10-trace recording box, there are **two ways** to look at these traces:<br>**1. The Wave Equation Approach** — simulating full wavefields, every wiggle, amplitude, and reflection.<br>**2. No Wave Equation (Tomography)** — picking arrival times across receivers and tracing geometric rays through rock cells.<br>**Punchline:** *Surprisingly, the second (no-wave-equation / tomography) approach is the main practical way we look into seismic traces!* |
| `01:22 – 02:34` | **Chapter 3 — From Mass-Spring Chains to the Wave Equation** (`MassSpringToAcousticWave`) | `72.2s` | **Act 1:** A single mass-spring defines **amplitude** as distance from the resting position mapped directly onto the $u(t)$ graph.<br>**Act 2:** Coupling neighboring masses ($F_{\text{right}} - F_{\text{left}}$) lets disturbances travel as a wave.<br>**Act 3:** Taking the superfine continuum limit ($\Delta x \to 0$) yields the acoustic wave equation where wave speed depends only on rock stiffness and density: $v = \sqrt{\kappa / \rho}$. |
| `02:34 – 03:02` | **Chapter 4 — A 2D Lattice Shot Gather** (`Grid2DOscillation`) | `28.4s` | Extending coupled masses and springs into 2D shows circular wavefront spreading, reflection off the stiffer green layer, absorption in the bottom sponge, and hyperbolic arrival curves scrolling down 10 surface receivers. |
| `03:02 – 03:46` | **Chapter 5 — Unlocking Wave Speed from Well Logs** (`WellLogsToVelocityAndWave`) | `43.4s` | **Act 1:** Surface arrival times alone don't give true depth rock speed $V_p(z)$.<br>**Act 2:** Lowering a wireline tool measures Gamma Ray, Density/Saturation, and Sonic slowness to build a blocked $V_p(z)$ model.<br>**Act 3:** Driving the 1D wave solver with logged $V_p(z)$ and $\rho_b(z)$ predicts the surface seismic trace. |
| `03:46 – 05:01` | **Chapter 6 — Acoustic Impedance & Reflectivity Spikes** (`ImpedanceToReflectivity`) | `75.7s` | **Act 1:** Multiply density by velocity to get **Acoustic Impedance** ($Z = \rho V_p$, "rock push-back").<br>**Act 2:** Three boundary rules — same rock gives no echo; harder rock gives a positive echo; softer rock flips the echo negative.<br>**Act 3:** Scanning the 4-layer impedance staircase extracts sharp reflectivity spikes ($-0.32, +0.56, -0.28$).<br>**Act 4:** Sliding the source pulse down those spikes constructs the seismic trace (convolution). |
| `05:01 – 07:00` | **Chapter 7 — The Source Pulse, Well Ties & De-blurring** (`WellTieSourceExtraction`) | `118.4s` | **Act 1:** Different sound sources over the *same* Earth produce completely different blurry traces.<br>**Act 2:** Drilling one calibration well gives ground-truth reflectivity spikes.<br>**Act 3:** Deterministic **Well Tie** compares the well spikes with the recorded trace to extract the unknown source pulse.<br>**Act 4:** De-blurring (deconvolution) compresses ringing wiggles back into sharp spikes, revealing a hidden thin bed away from the well.<br>**Act 5:** Sweeping deconvolution across the entire survey sharpens every trace. |
| `07:00 – 09:18` | **Chapter 8 — Normal Moveout (NMO) & Multi-Offset Stacking** (`NMOCorrectionSim`) | `138.6s` | **Act 1:** Multiple shots illuminate each Common Midpoint (CMP) from narrow to wide angles, making flat layers look like curved hyperbolas.<br>**Act 2:** Velocity semblance scanning finds the $v_{\text{RMS}}(t_0)$ profile that flattens every reflection.<br>**Act 3:** NMO stretches shallow far-offset wavelets — explaining why de-blurring comes *before* NMO and why a stretch mute is applied.<br>**Act 4:** Stacking aligned traces cancels random noise while boosting true echoes.<br>**Act 5:** Applying NMO + Stack across all midpoints builds a clean 2D stacked section. |
| `09:18 – 10:37` | **Chapter 9 — Seismic Migration & 2D Reverse Time Migration** (`SeismicMigrationSim`) | `79.0s` | **Act 1:** Over a curved anticline trap, echoes bounce perpendicular to the slope, so plotting them vertically makes the structure look too wide and flanks too shallow.<br>**Act 2:** A 2D finite-difference wave simulation records the true scattered anticline echoes at R1–R10.<br>**Act 3:** **2D Reverse Time Migration (RTM)** propagates the source forward $S(x,z,t)$ and rewinds receiver traces backward $R(x,z,t)$, cross-correlating $S \times R$ where they collide.<br>**Act 4:** Combining 13 shots focuses the true anticline wiggles, turning a costly flank miss into an exact reservoir hit. |
| `10:37 – 10:47` | **Closing Workflow Summary** | `9.4s` | Recap the complete 9-stage pipeline from raw marine echoes to a migrated subsurface image and invite questions. |
