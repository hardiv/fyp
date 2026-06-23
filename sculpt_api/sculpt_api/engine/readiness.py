"""Implements Part II §1.7 readiness functions."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Mapping, Optional, Tuple


# Amplitude of the direct luteal readiness discount (R4 ``h_phase``). This is the
# readiness-side counterpart of the ``cycle_phase → (sleep_deficit, systemic_recovery)`` modulation
# (MODULATION_CATALOGUE prior_strength ≈ 0.15) and the ``cycle_sens_prior_mean`` (0.15): the same
# weak-prior luteal effect (#7), wired so it trims readiness *directly* rather than only via the
# sleep-deficit edge (which vanishes when the user is not sleep-deprived). Sign-constrained ≤ 1.0 —
# the luteal phase can only LOWER readiness, never raise it (R5 / MONOTONIC_CATALOGUE).
_LUTEAL_READINESS_AMPLITUDE = 0.12


def luteal_readiness_factor(cycle_fraction: Optional[float]) -> float:
    """``h_phase(c) = 1 − amp · max(0, sin(2π(c − 0.5)))`` — symmetric peak at mid-luteal (R4).

    Returns 1.0 (no discount) when ``cycle_fraction`` is None (male users / no cycle data, A.6) and
    across the follicular half (c ∈ [0, 0.5], where the sine term is non-positive). Peaks at
    c ≈ 0.75 (mid-luteal) where ``h_phase ≈ 0.88``. Always ≤ 1.0 (sign-constrained, R5).
    """
    if cycle_fraction is None:
        return 1.0
    luteal = max(0.0, math.sin(2.0 * math.pi * (float(cycle_fraction) - 0.5)))
    return 1.0 - _LUTEAL_READINESS_AMPLITUDE * luteal


def systemic_readiness_default(
    systemic_recovery: float,
    readiness_scale: float = 1.0,
    cycle_fraction: Optional[float] = None,
) -> float:
    """Readiness assigned to a demanded muscle with NO known fatigue: ``clamp(scale * R)``.

    This is the graceful-degradation default (Part II §1.7 / Appendix A.6 / R4, §16). A demanded
    muscle absent from the fatigue/readiness state must degrade to the *systemic* recovery level —
    i.e. "no fatigue evidence ⇒ as ready as the body is overall" — rather than reading as maximally
    unready (0), which would fabricate a phantom mismatch and could force a REDUCE on missing data.

    ``compute_readiness``'s global branch uses exactly this value, and ``decision.dominant_mismatch``
    must use the SAME default so the decision and its reconstructed-readiness explanation stay
    consistent (faithful by construction — invariant 2).

    ``cycle_fraction`` applies the same luteal discount ``h_phase`` (R4) as ``compute_readiness`` so a
    demanded muscle absent from the fatigue state still carries the cycle-phase trim consistently.
    """
    h_phase = luteal_readiness_factor(cycle_fraction)
    return max(0.0, min(1.0, float(readiness_scale) * float(systemic_recovery) * h_phase))


def compute_readiness(
    systemic_recovery: float,
    fatigue_by_muscle: Mapping[str, float],
    demanded_muscles: Iterable[str],
    readiness_scale: float = 1.0,
    cycle_fraction: Optional[float] = None,
) -> Tuple[Dict[str, float], float]:
    """Compute r_m=R*(1-f_m)*h_phase and Rbar=min demanded axes (R4).

    ``cycle_fraction`` (when not None) applies the luteal readiness discount ``h_phase`` (R4 /
    :func:`luteal_readiness_factor`) to every per-muscle readiness, the graceful-degradation default,
    and hence the global minimum — so a borderline session in the luteal phase can be trimmed past
    the DEFER floor. ``h_phase = 1`` (no-op) when ``cycle_fraction`` is None (A.6 graceful
    degradation; male users carry no cycle channel).

    ``readiness_scale`` is a single multiplicative calibration knob on the readiness *scale*
    (``OPEN(readiness_scale)``, default 1.0 = no-op). It rescales the readiness-vs-demand operating
    point shared by every muscle and the global axis without touching the R(t)/fatigue estimators or
    the factor attribution — so it moves the engine's KEEP/REDUCE/DEFER thresholds as a group while
    leaving which factors are cited (faithfulness) unchanged. Calibrated on a held-out split (C-CAL).
    """
    scale = float(readiness_scale)
    h_phase = luteal_readiness_factor(cycle_fraction)
    per_muscle: Dict[str, float] = {}
    for muscle, fatigue in fatigue_by_muscle.items():
        readiness = scale * systemic_recovery * (1.0 - max(0.0, min(1.0, float(fatigue)))) * h_phase
        per_muscle[muscle] = max(0.0, min(1.0, readiness))

    default = systemic_readiness_default(systemic_recovery, scale, cycle_fraction)
    demanded = list(dict.fromkeys(demanded_muscles))
    if demanded:
        minima = [per_muscle.get(m, default) for m in demanded]
        global_readiness = max(0.0, min(1.0, min(minima)))
    else:
        global_readiness = default
    return per_muscle, global_readiness
