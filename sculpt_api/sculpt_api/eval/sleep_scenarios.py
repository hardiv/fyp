"""Non-cyclical sleep-need scenarios (EVAL-ONLY).

Beyond the menstrual cycle and injury, what else moves the estimator's view on sleep need? The
estimator has **no direct sensor** for training load, stress, season or habit — it sees only
``(hours, morning_recovery, cycle_phase)`` and a measurement model ``recovery ≈ r* + β₁·(hours − need)``.
So every one of these factors can only act *through recovery*: anything that lowers recovery for the
same hours slept is read as "need went up". That gives two classes of test:

  * **Tracking** (the estimator does the right thing): the latent true need genuinely shifts for a
    non-cyclical reason and recovery is a sufficient supervisor to track it.
      - :class:`Overtraining`     — sustained high load raises true need, a deload brings it back.
      - :class:`SeasonalDrift`    — a slow ~annual need swing the random-walk *level* must absorb
        (distinct from the 28-day Fourier seasonal, which only fires for cyclical users).
      - :class:`SleepRestriction` — hours fall but true need is unchanged; the estimate must HOLD at
        true need and not chase the reduced hours down.
  * **Confound** (the estimator's honest limit): :class:`StressConfound` suppresses recovery WITHOUT
    a true need change, so the filter — with β₁ and r* fixed — misattributes it as elevated need. This
    is the identifiability boundary that motivates the full system's multi-channel R(t) (separate
    strain/HRV/illness channels in ``engine/bodystate.py``).

Each scenario is one non-cyclical (male) persona so the driver is isolated from the cycle. They run
through the *same* production Kalman estimator and simulation loop as the rest of the rig.
"""

from __future__ import annotations

import math
from typing import List, Tuple

from sculpt_api.eval.sleep_personas import Scenario, UserConfig


def _logistic(x: float, k: float, x0: float) -> float:
    """Numerically-safe logistic ``1/(1+e^{-k(x-x0)})``."""
    z = k * (x - x0)
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


class Overtraining(Scenario):
    """Sustained high training load slowly raises recovery-sleep need; a deload brings it back.

    ``need_delta`` is a smooth hump: ramps up after ``rise``, plateaus through the block, decays after
    the ``deload``. The estimator never sees the load — it infers the need rise from the recovery debt.
    """

    expectation = "Track the load-driven need bump up, then back down after deload (low MAE = good)."

    def __init__(self, peak: float = 1.3, rise: int = 110, deload: int = 230):
        self.peak = peak
        self.rise = rise
        self.deload = deload

    def need_delta(self, day: int) -> float:
        return self.peak * _logistic(day, 0.10, self.rise) * (1.0 - _logistic(day, 0.12, self.deload))

    def annotations(self) -> List[Tuple[int, int, str, str]]:
        return [
            (90, self.deload, "Overtraining block (load ↑ → recovery debt)", "#e67e22"),
            (self.deload, self.deload + 50, "Deload (load ↓)", "#2980b9"),
        ]


class SleepRestriction(Scenario):
    """A chronic life change (work crunch / new baby): habitual hours fall, true need is unchanged."""

    expectation = "HOLD at true need as hours fall — must not chase the reduced hours down (low MAE)."

    def __init__(self, depth: float = 1.4, onset: int = 60):
        self.depth = depth
        self.onset = onset

    def habit_delta(self, day: int) -> float:
        return -self.depth * _logistic(day, 0.08, self.onset + 30)

    def annotations(self) -> List[Tuple[int, int, str, str]]:
        return [(self.onset, 365, "Chronic sleep restriction (hours ↓, need fixed)", "#7f8c8d")]


class SeasonalDrift(Scenario):
    """A slow ~annual swing in true need (e.g. higher in winter) — longer than the menstrual cycle."""

    expectation = "Track the slow annual swing via the random-walk level (low MAE = q_level adequate)."

    def __init__(self, amp: float = 0.7, period: int = 365):
        self.amp = amp
        self.period = period

    def need_delta(self, day: int) -> float:
        return self.amp * math.sin(2.0 * math.pi * day / self.period)

    def annotations(self) -> List[Tuple[int, int, str, str]]:
        return [
            (0, self.period // 2, "Annual need ↑ (e.g. winter)", "#5dade2"),
            (self.period // 2, 365, "Annual need ↓ (e.g. summer)", "#f7dc6f"),
        ]


class StressConfound(Scenario):
    """A stress/illness block suppresses recovery WITHOUT changing true need — the confound.

    With β₁ and r* fixed, the filter has nowhere to put the unexplained recovery shortfall except
    ``need``, so the estimate bulges upward over the block even though the truth is flat. The bulge
    magnitude is the misattribution — the honest limit that motivates a multi-channel R(t).
    """

    expectation = "True need is FLAT; the estimate WILL bulge up here — max error = the misattribution."

    def __init__(self, depth: float = 0.12, start: int = 100, end: int = 160):
        self.depth = depth
        self.start = start
        self.end = end

    def recovery_delta(self, day: int) -> float:
        return -self.depth * _logistic(day, 0.3, self.start) * (1.0 - _logistic(day, 0.3, self.end))

    def annotations(self) -> List[Tuple[int, int, str, str]]:
        return [(self.start, self.end, "Stress/illness block (recovery ↓, NOT a need change)", "#c0392b")]


# One isolated non-cyclical persona per scenario. β₁ matches the pin so the exchange rate is clean
# and the scenario driver is the whole story.
SCENARIO_USERS: List[UserConfig] = [
    UserConfig("s1_overtraining", "S1 · overtraining block + deload (load → sleep need)",
               "M", baseline=7.0, habit_mean=7.10, beta1_true=0.25,
               rec_noise=0.04, sleep_noise=0.45, scenario=Overtraining()),
    UserConfig("s2_sleep_restriction", "S2 · chronic sleep restriction (hours ↓, need fixed)",
               "M", baseline=7.5, habit_mean=7.55, beta1_true=0.25,
               rec_noise=0.04, sleep_noise=0.45, scenario=SleepRestriction()),
    UserConfig("s3_seasonal_drift", "S3 · slow annual need drift (non-cyclical level tracking)",
               "M", baseline=7.0, habit_mean=7.05, beta1_true=0.25,
               rec_noise=0.04, sleep_noise=0.45, scenario=SeasonalDrift()),
    UserConfig("s4_stress_confound", "S4 · stress/illness block — recovery confound (mis-attribution)",
               "M", baseline=7.0, habit_mean=7.05, beta1_true=0.25,
               rec_noise=0.04, sleep_noise=0.45, scenario=StressConfound()),
]
