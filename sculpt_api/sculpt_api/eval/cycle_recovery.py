"""Phase A — characterise how the menstrual cycle reaches recovery & readiness (EVAL-ONLY).

The cycle does **not** touch the per-muscle fatigue EKF (locked decision #14 — fatigue is decay +
ACWR + performance residuals, no cycle term). Where it acts is the **systemic recovery** axis `R(t)`:
``engine/bodystate.py::_cycle_phase_modulation`` scales the *sleep-deficit* edge by
``m_phase(c) = 1 + amp·max(0, sin(2π(c−0.5)))`` (peak mid-luteal c≈0.75, flat across the follicular
half), with ``amp`` the catalogue's weak ``prior_strength`` (#7). Fatigue and recovery then combine
into readiness ``r_m = R·(1−f_m)·h_phase``.

This is a **sensitivity characterisation** of the shipped, deterministic mechanism (the amplitude is a
fixed weak prior — *not* a learned/personalised parameter; that is Phase B). The key, faithful point
it makes visible is the §8 interaction primitive: the cycle's effect on recovery is **conditional on a
sleep deficit** — at zero deficit the luteal phase costs nothing; the same debt costs progressively
more recovery in luteal as the deficit grows. We drive the **production** R(t) functions directly so
the figure is evidence about shipped code.

EVAL/DEV-ONLY: imports numpy. Never imported by the product path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Tuple

import numpy as np

from sculpt_api.engine.bodystate import (
    _cycle_phase_modulation,
    compute_systemic_recovery_from_deltas,
    resolve_recovery_coeffs,
)

# Sleep-deficit levels (hours below need) whose cycle dependence we trace.
SLEEP_DEFICITS_H: Tuple[float, ...] = (0.0, 1.0, 2.0)
F_LEGS = 0.30           # fixed per-muscle leg fatigue, so readiness = R·(1−f_legs) is illustrative
CYCLE_SAMPLES = 96      # phase resolution over one cycle
_FOLLICULAR_C = 0.25    # representative follicular phase (m_phase = 1)
_LUTEAL_C = 0.75        # mid-luteal trough (m_phase peak)


@dataclass
class CycleRecoveryResult:
    """Swept R(t) / readiness across the cycle plus the luteal-suppression metrics."""

    cycle_fractions: np.ndarray
    modulation_amp: float
    r_by_deficit: dict          # deficit_h → R(t) over the cycle
    readiness_by_deficit: dict  # deficit_h → readiness over the cycle
    suppression: dict           # deficit_h → {"R_foll","R_lut","drop_R","drop_readiness","drop_pct"}


def sweep_cycle(config: Mapping[str, Any]) -> CycleRecoveryResult:
    """Sweep the **production** R(t) across the cycle at each sleep-deficit level."""
    cfs = np.linspace(0.0, 1.0, CYCLE_SAMPLES, endpoint=False)
    amp = _cycle_phase_modulation(_LUTEAL_C, config) - 1.0  # peak modulation amplitude (≈prior_strength)

    r_by_deficit: dict = {}
    readiness_by_deficit: dict = {}
    suppression: dict = {}

    for deficit in SLEEP_DEFICITS_H:
        r_curve = np.zeros(len(cfs))
        for i, cf in enumerate(cfs):
            coeffs = resolve_recovery_coeffs(config, cycle_fraction=float(cf))
            r_curve[i] = compute_systemic_recovery_from_deltas({"delta_sleep": deficit}, config, coeffs)
        r_by_deficit[deficit] = r_curve
        readiness_by_deficit[deficit] = r_curve * (1.0 - F_LEGS)

        # Follicular vs luteal-trough suppression (the cycle's effect at this deficit).
        c_foll = resolve_recovery_coeffs(config, cycle_fraction=_FOLLICULAR_C)
        c_lut = resolve_recovery_coeffs(config, cycle_fraction=_LUTEAL_C)
        r_foll = compute_systemic_recovery_from_deltas({"delta_sleep": deficit}, config, c_foll)
        r_lut = compute_systemic_recovery_from_deltas({"delta_sleep": deficit}, config, c_lut)
        suppression[deficit] = {
            "R_foll": r_foll,
            "R_lut": r_lut,
            "drop_R": r_foll - r_lut,
            "drop_readiness": (r_foll - r_lut) * (1.0 - F_LEGS),
            "drop_pct": (100.0 * (r_foll - r_lut) / r_foll) if r_foll > 0 else 0.0,
        }

    return CycleRecoveryResult(
        cycle_fractions=cfs, modulation_amp=amp,
        r_by_deficit=r_by_deficit, readiness_by_deficit=readiness_by_deficit,
        suppression=suppression,
    )
