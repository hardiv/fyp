"""Persona / scenario spec for the sleep-need benchmarks (EVAL-ONLY).

This is the *single source of truth* for the synthetic users, cycle shapes, injuries and the
generative recovery model used by both sleep-need benchmark figures:

  * the estimator-VARIANT comparison (``sleep_estimators`` + ``sleep_plots.variant_figure``)
    — evidence for selecting Kalman (DESIGN_REFERENCE Appendix A.1); and
  * the per-user population-prior → personalised CONVERGENCE figures
    (``sleep_plots.convergence_figure``).

Ported verbatim (personas, cycle harmonics, injuries, noise, generative law) from the two retired
root scripts ``../sleep_need_demo.py`` and ``../sleep_need_rules_compare.py`` so the regenerated
figures are equivalent to the historical ``results/``. The two scripts shared this spec; here it
lives in one place.

**Determinism fix (flagged).** The root scripts seeded the per-user simulation RNG with
``abs(hash(cfg.name))``, which is *not* reproducible across processes (``str`` hashing is salted by
``PYTHONHASHSEED``). We derive the per-user seed deterministically from the name via ``zlib.crc32``
instead, so the benchmark is seeded + reproducible (a requirement of the eval rig). The warm-start
RNGs already used fixed integer seeds and are unchanged.

EVAL/DEV-ONLY: imports numpy (a ``[dev]`` dependency). Never imported by the product path; the
shipped engine stays pure-Python.
"""

from __future__ import annotations

import math
import zlib
from typing import List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Shared constants (identical across both retired root scripts)
# ---------------------------------------------------------------------------
PRE_TRAIN_DAYS = 100
LIVE_DAYS = 365

POPULATION_BASELINE = 7.0   # h — population prior (warm-start) for both sexes
BETA1_POP = 0.25            # population recovery slope the estimator is anchored to
R_TARGET = 0.85             # recovery level that defines "need met"

CYCLE_LENGTH = 28           # common cadence so the per-sex population prior is shared
WARMSTART_SEED_F = 20240601
WARMSTART_SEED_M = 20240602

# Fixed population cyclic shape (females): zero-meaned harmonics over the cycle.
POP_SHAPE: Tuple[Tuple[float, int, float], ...] = ((0.45, 1, 0.79), (0.15, 2, 0.30))

# Converged-accuracy window (final N live days) used by every MAE figure/metric.
CONVERGED_WINDOW = 56

# ---------------------------------------------------------------------------
# Cycle phase bands (fractions of the cycle) — shared figure styling.
# ---------------------------------------------------------------------------
PHASES: List[Tuple[str, float, float, str]] = [
    ("Menstrual",        0.000, 0.179, "#c0392b"),
    ("Early follicular", 0.179, 0.357, "#2980b9"),
    ("Late follicular",  0.357, 0.536, "#f39c12"),
    ("Ovulation",        0.536, 0.607, "#8e44ad"),
    ("Early luteal",     0.607, 0.786, "#27ae60"),
    ("Late luteal",      0.786, 1.000, "#4a4a4a"),
]


def phase_colour(cf: float) -> str:
    for _, lo, hi, colour in PHASES:
        if lo <= cf < hi:
            return colour
    return PHASES[-1][3]


def fourier(cf: float, harmonics: Sequence[Tuple[float, int, float]]) -> float:
    v = 2 * np.pi * cf
    return float(sum(a * np.cos(k * v - 2 * np.pi * p) for a, k, p in harmonics))


def population_need_female(cf: float) -> float:
    return POPULATION_BASELINE + fourier(cf, POP_SHAPE)


def user_seed(name: str) -> int:
    """Deterministic per-user RNG seed (replaces the salted ``abs(hash(name))`` of the scripts)."""
    return zlib.crc32(name.encode("utf-8"))


# ---------------------------------------------------------------------------
# Injury: logistic spike in true need + acute sleep-independent recovery penalty.
# ---------------------------------------------------------------------------
class Injury:
    def __init__(self, day: int, peak_delta: float, decline_k: float = 0.12,
                 decline_offset: int = 35, acute_drop: float = 0.12, acute_k: float = 0.30):
        self.day = day                  # live-day index of onset
        self.peak_delta = peak_delta    # extra hours of need at the peak
        self.decline_k = decline_k      # logistic decline rate (healing)
        self.inflection = day + decline_offset
        self.acute_drop = acute_drop    # max recovery penalty at onset
        self.acute_k = acute_k          # acute window decay rate

    def need_bump(self, day: int) -> float:
        if day < self.day:
            return 0.0
        return self.peak_delta / (1.0 + math.exp(self.decline_k * (day - self.inflection)))

    def acute_penalty(self, day: int) -> float:
        if day < self.day:
            return 0.0
        return self.acute_drop * math.exp(-self.acute_k * (day - self.day))

    def sleep_disruption(self, day: int) -> float:
        if day < self.day:
            return 0.0
        return -0.40 * math.exp(-0.22 * (day - self.day))


# ---------------------------------------------------------------------------
# Per-user configuration.
# ---------------------------------------------------------------------------
class Scenario:
    """Optional non-cyclical drivers layered on a persona (overtraining, restriction, …).

    Three hooks, all keyed on the live-phase day index (``day ≥ 0``), all no-ops by default so the
    base personas are unaffected:

      * ``need_delta(day)``     — added to the latent *true* sleep need (e.g. overtraining raises it).
      * ``habit_delta(day)``    — added to the user's actual hours slept (e.g. a chronic restriction).
      * ``recovery_delta(day)`` — added to the morning recovery *without* changing true need (e.g. a
                                  stress/illness block — the confound the estimator cannot disentangle).

    ``annotations()`` returns ``(start_day, end_day, label, colour)`` spans for the figure, so each
    scenario is self-describing. ``expectation`` states what a *correct* estimate looks like, so the
    summary can say whether a given error number is good (tracking) or expected-bad (the confound).
    """

    expectation: str = ""

    def need_delta(self, day: int) -> float:
        return 0.0

    def habit_delta(self, day: int) -> float:
        return 0.0

    def recovery_delta(self, day: int) -> float:
        return 0.0

    def annotations(self) -> List[Tuple[int, int, str, str]]:
        return []


class UserConfig:
    def __init__(self, name: str, title: str, sex: str, baseline: float, habit_mean: float,
                 beta1_true: float, rec_noise: float, sleep_noise: float,
                 shape=None, disruption=None, injury: Optional[Injury] = None,
                 scenario: Optional[Scenario] = None):
        self.name = name
        self.title = title
        self.sex = sex                  # "F" | "M"
        self.baseline = baseline
        self.habit_mean = habit_mean
        self.beta1_true = beta1_true
        self.rec_noise = rec_noise
        self.sleep_noise = sleep_noise
        self.shape = shape              # female cyclic harmonics (≠ POP_SHAPE)
        self.disruption = disruption    # female late-cycle sleep dip (lo, hi, depth)
        self.injury = injury            # Injury | None
        self.scenario = scenario        # Scenario | None (non-cyclical drivers)

    @property
    def is_female(self) -> bool:
        return self.sex == "F"

    @property
    def injured(self) -> bool:
        return self.injury is not None

    def cyclic(self, cf) -> float:
        if self.sex == "F" and self.shape is not None and cf is not None:
            return fourier(cf, self.shape)
        return 0.0

    def true_need(self, day: int, cf) -> float:
        n = self.baseline + self.cyclic(cf)
        if self.injury is not None and day >= 0:
            n += self.injury.need_bump(day)
        if self.scenario is not None and day >= 0:
            n += self.scenario.need_delta(day)
        return n


# ---------------------------------------------------------------------------
# User roster: 5 female (cyclical) + 5 male (non-cyclical). Titles carry the β₁
# annotation from sleep_need_demo.py; both scripts shared the same numeric roster.
# ---------------------------------------------------------------------------
USERS: List[UserConfig] = [
    # ---- Female (cyclical) -------------------------------------------------
    UserConfig("f1_textbook", "F1 · textbook (shape ≈ population, β₁ matches pin)",
               "F", baseline=7.35, habit_mean=7.15, beta1_true=0.25,
               rec_noise=0.04, sleep_noise=0.40,
               shape=((0.50, 1, 0.79), (0.16, 2, 0.30)), disruption=(0.786, 1.0, 0.38)),
    UserConfig("f2_high_need", "F2 · high need + big swing, chronic deficit, β₁ steep",
               "F", baseline=8.20, habit_mean=7.05, beta1_true=0.32,
               rec_noise=0.05, sleep_noise=0.50,
               shape=((0.80, 1, 0.72), (0.30, 2, 0.45)), disruption=(0.70, 1.0, 0.55)),
    UserConfig("f3_short_flat", "F3 · short sleeper, flat cycle, β₁ shallow",
               "F", baseline=6.40, habit_mean=6.55, beta1_true=0.20,
               rec_noise=0.05, sleep_noise=0.35,
               shape=((0.18, 1, 0.85), (0.06, 2, 0.10)), disruption=(0.82, 1.0, 0.20)),
    UserConfig("f4_noisy_injury", "F4 · phase-shifted peak, noisy recovery, INJURY",
               "F", baseline=7.10, habit_mean=7.20, beta1_true=0.28,
               rec_noise=0.09, sleep_noise=0.55,
               shape=((0.55, 1, 0.45), (0.22, 2, 0.65)), disruption=(0.45, 0.70, 0.40),
               injury=Injury(day=70, peak_delta=1.5)),
    UserConfig("f5_mid_injury", "F5 · moderate need, mid-timeline INJURY",
               "F", baseline=7.60, habit_mean=7.45, beta1_true=0.24,
               rec_noise=0.05, sleep_noise=0.45,
               shape=((0.38, 1, 0.80), (0.12, 2, 0.25)), disruption=(0.80, 1.0, 0.30),
               injury=Injury(day=150, peak_delta=1.2)),

    # ---- Male (non-cyclical) ----------------------------------------------
    UserConfig("m1_baseline", "M1 · steady low need, β₁ matches pin",
               "M", baseline=6.50, habit_mean=6.55, beta1_true=0.25,
               rec_noise=0.04, sleep_noise=0.45),
    UserConfig("m2_high_need", "M2 · high need, chronic deficit, β₁ steep",
               "M", baseline=8.10, habit_mean=7.30, beta1_true=0.31,
               rec_noise=0.05, sleep_noise=0.50),
    UserConfig("m3_noisy", "M3 · average need, very noisy recovery, β₁ shallow",
               "M", baseline=7.20, habit_mean=7.25, beta1_true=0.19,
               rec_noise=0.10, sleep_noise=0.60),
    UserConfig("m4_early_injury", "M4 · low need, EARLY INJURY (day 50)",
               "M", baseline=6.50, habit_mean=6.55, beta1_true=0.25,
               rec_noise=0.04, sleep_noise=0.45,
               injury=Injury(day=50, peak_delta=1.5)),
    UserConfig("m5_late_injury", "M5 · high need, LATE INJURY (day 180), β₁ steep",
               "M", baseline=7.90, habit_mean=7.60, beta1_true=0.30,
               rec_noise=0.06, sleep_noise=0.55,
               injury=Injury(day=180, peak_delta=1.8, acute_drop=0.15)),
]

# Estimator variants compared in the selection benchmark (Kalman = PRODUCTION estimator).
RULES: Tuple[str, ...] = (
    "sign", "proportional", "hours-unit", "geometric", "geometric-smooth", "kalman",
)
