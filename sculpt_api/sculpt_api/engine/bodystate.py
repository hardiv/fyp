"""Implements Part II §1.1, §1.5 and §1.6 for the structured R(t) and simple fatigue.

C10 extends the linear special case of R(t)=σ(b0 − Σ_x w_x·m_x·δ_x) beyond sleep+HRV to
resting-HR, strain and illness deviations.  Each channel:

  * is a **non-negative deviation** subtracted from the intercept (more deviation → less
    recovery);
  * has its weight **sign-clamped** against the ``MONOTONIC_CATALOGUE`` — a configured weight
    whose effective influence violates the declared sign is projected to 0 (R5; Khosravi
    et al., UAI 2012);
  * **drops out** when its input channel is missing (A.6 graceful degradation).

The sleep-deficit edge is **modulated** by cycle phase via the ``MODULATION_CATALOGUE``
``cycle_phase → (sleep_deficit, systemic_recovery)`` entry: the same sleep debt costs more
recovery in the luteal phase for a phase-sensitive user (R3; §8 primitive; weak prior, #7).

The learned GA2M monotone map (R9) is a LATER checkpoint; this keeps the structured linear
form with enforced monotonicity.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple

from sculpt_api.kb import ExerciseKB
from sculpt_api.kb.catalogue import MODULATION_CATALOGUE, MONOTONIC_CATALOGUE
from sculpt_api.engine.sleep_need import cycle_fraction_from_day


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# Recovery channels: (delta key, config weight key, MONOTONIC_CATALOGUE driver name).
# Every channel is a deviation subtracted from b0 (declared monotonic sign −1 on recovery).
_RECOVERY_CHANNELS: Tuple[Tuple[str, str, str], ...] = (
    ("delta_sleep", "r_b_sleep", "sleep_deficit"),
    ("delta_hrv", "r_b_hrv", "hrv_ratio"),
    ("delta_rhr", "r_b_rhr", "rhr_elevation"),
    ("delta_strain", "r_b_strain", "strain"),
    ("delta_illness", "r_b_illness", "illness"),
)


def _declared_recovery_sign(driver: str, monotonics=MONOTONIC_CATALOGUE) -> Optional[int]:
    """Return the declared monotonic sign of ``driver → systemic_recovery`` (or None)."""
    for m in monotonics:
        if m.driver == driver and m.target == "systemic_recovery":
            return int(m.sign)
    return None


def _clamp_deviation_weight(weight: float, driver: str, monotonics=MONOTONIC_CATALOGUE) -> float:
    """Project a deviation weight onto the declared sign constraint (R5).

    A channel is subtracted as ``− w·δ`` (δ ≥ 0), so its effective influence on recovery has
    sign ``−sign(w)``.  Given the catalogue's declared sign ``s`` for ``driver → recovery``:
      * ``s == −1`` (deviation should *reduce* recovery): allow ``w ≥ 0`` → ``max(0, w)``;
      * ``s == +1`` (deviation should *raise* recovery): allow ``w ≤ 0`` → ``min(0, w)``;
      * driver not declared: no constraint → keep ``w``.
    A "backwards" configured weight is thus projected to 0.
    """
    w = float(weight)
    s = _declared_recovery_sign(driver, monotonics)
    if s == -1:
        return max(0.0, w)
    if s == 1:
        return min(0.0, w)
    return w


def _cycle_phase_modulation(
    cycle_fraction: Optional[float],
    config: Mapping[str, Any],
    modulations=MODULATION_CATALOGUE,
) -> float:
    """m_phase(c) for the cycle_phase → (sleep_deficit, systemic_recovery) edge (cyclical(1)).

    Returns a multiplier ≥ 1 that peaks in mid-luteal (c≈0.75) and is 1 across the follicular
    half (c ∈ [0, 0.5]); amplitude is the data-driven ``prior_strength`` of the matching
    ``MODULATION_CATALOGUE`` entry.  Returns 1.0 (no modulation) when no cycle phase is known
    (A.6) or no matching modulation is declared.
    """
    if cycle_fraction is None:
        return 1.0
    # Personalised override (R5/§7): when the live engine has a per-user learned cycle
    # sensitivity ``β_phase`` it is supplied via ``cycle_phase_amp_override`` and used in place of
    # the fixed catalogue prior. A cold user's β_phase equals the population prior (≡ the catalogue
    # ``prior_strength``), so an unseen user reproduces the catalogue behaviour exactly.
    override = config.get("cycle_phase_amp_override")
    if override is not None:
        amp = float(override)
    else:
        amp = 0.0
        for mod in modulations:
            if mod.modulator == "cycle_phase" and tuple(mod.edge) == ("sleep_deficit", "systemic_recovery"):
                amp = float(mod.prior_strength)
                break
    if amp == 0.0:
        return 1.0
    luteal = max(0.0, math.sin(2.0 * math.pi * (float(cycle_fraction) - 0.5)))
    return 1.0 + amp * luteal


def resolve_recovery_coeffs(
    config: Mapping[str, Any],
    *,
    cycle_fraction: Optional[float] = None,
) -> Dict[str, Any]:
    """Resolve the effective R(t) coefficients: sign-clamped weights + cycle modulation.

    Returns ``{"b0": float, "weights": {delta_key: effective_weight}}``.  The same resolved
    coefficients are used for the live R(t) **and** the Shapley attribution utility, so the
    explanation is faithful to the decision (no coefficient drift between them).
    """
    m_phase = _cycle_phase_modulation(cycle_fraction, config)
    weights: Dict[str, float] = {}
    for delta_key, weight_key, driver in _RECOVERY_CHANNELS:
        w = _clamp_deviation_weight(float(config[weight_key]), driver)
        if delta_key == "delta_sleep":
            w *= m_phase  # cycle_phase modulates the sleep-deficit edge (MODULATION_CATALOGUE)
        weights[delta_key] = w
    return {"b0": float(config["r_b0"]), "weights": weights}


def compute_systemic_recovery_from_deltas(
    deltas: Mapping[str, float],
    config: Mapping[str, Any],
    coeffs: Optional[Mapping[str, Any]] = None,
) -> float:
    """Compute the linear special case R(t)=σ(b0 − Σ_x w_x·δ_x) from prepared deltas.

    When ``coeffs`` is given (resolved by :func:`resolve_recovery_coeffs`) its sign-clamped,
    cycle-modulated weights are used; otherwise default coefficients are resolved from config
    (no modulation).  Channels absent from ``deltas`` contribute 0 (A.6).
    """
    resolved = coeffs if coeffs is not None else resolve_recovery_coeffs(config)
    linear = float(resolved["b0"])
    for delta_key, weight in resolved["weights"].items():
        linear -= float(weight) * float(deltas.get(delta_key, 0.0))
    return max(0.0, min(1.0, _sigmoid(linear)))


def compute_systemic_recovery(
    observations: Mapping[str, Any], config: Mapping[str, Any]
) -> Tuple[float, Dict[str, float], Dict[str, float], list[str], Dict[str, Any]]:
    """Compute the structured R(t) and return (recovery, deltas, raw, warnings, coeffs).

    Beyond sleep + HRV (C0–C2), this adds the resting-HR, strain and illness deviation
    channels (C10).  Missing channels drop out of ``deltas`` (A.6).  The returned ``coeffs``
    carry the sign-clamped, cycle-modulated weights so attribution can reproduce R(t) exactly.
    """
    warnings: list[str] = []
    raw: Dict[str, float] = {}
    deltas: Dict[str, float] = {}

    # --- sleep deficit (always present) ---
    sleep_hours = observations.get("sleep_hours")
    sleep_need = float(observations.get("sleep_need_hours") or config["sleep_need_default_hours"])
    delta_sleep = max(0.0, sleep_need - float(sleep_hours or 0.0)) if sleep_hours is not None else 0.0
    deltas["delta_sleep"] = delta_sleep
    raw["sleep_hours"] = float(sleep_hours) if sleep_hours is not None else float("nan")
    raw["sleep_need_hours"] = sleep_need

    # --- HRV deficit ---
    hrv = observations.get("hrv")
    hrv_baseline = observations.get("hrv_baseline")
    if hrv is not None and hrv_baseline is not None and float(hrv_baseline) > 0:
        deltas["delta_hrv"] = max(0.0, (float(hrv_baseline) - float(hrv)) / float(hrv_baseline))
        raw["hrv"] = float(hrv)
        raw["hrv_baseline"] = float(hrv_baseline)
    else:
        warnings.append("hrv missing: omitted from attribution")

    # --- resting-HR elevation (C10) ---
    rhr = observations.get("resting_hr")
    rhr_baseline = observations.get("rhr_baseline")
    if rhr is not None and rhr_baseline is not None and float(rhr_baseline) > 0:
        deltas["delta_rhr"] = max(0.0, (float(rhr) - float(rhr_baseline)) / float(rhr_baseline))
        raw["resting_hr"] = float(rhr)
        raw["rhr_baseline"] = float(rhr_baseline)

    # --- strain (C10) ---
    wearable = observations.get("wearable") or {}
    strain = wearable.get("strain") if isinstance(wearable, Mapping) else None
    if strain is not None:
        scale = float(config["strain_scale"])
        deltas["delta_strain"] = max(0.0, (float(strain) - float(config["strain_baseline"])) / scale)
        raw["strain"] = float(strain)

    # --- illness / body-temperature deviation (C10) ---
    body_temp_dev = observations.get("body_temp_dev")
    if body_temp_dev is not None:
        deltas["delta_illness"] = max(0.0, float(body_temp_dev) / float(config["illness_temp_scale"]))
        raw["body_temp_dev"] = float(body_temp_dev)

    cycle_day = observations.get("menstrual_cycle_day")
    cycle_fraction = (
        cycle_fraction_from_day(cycle_day, config["cycle_period_days_default"])
        if cycle_day is not None
        else None
    )
    coeffs = resolve_recovery_coeffs(config, cycle_fraction=cycle_fraction)
    recovery = compute_systemic_recovery_from_deltas(deltas, config, coeffs)
    return recovery, deltas, raw, warnings, coeffs


def compute_muscle_fatigue(
    baseline_fatigue: Mapping[str, float],
    session_progress: Mapping[str, Any],
    config: Mapping[str, Any],
    kb: ExerciseKB,
) -> Dict[str, float]:
    """Simple deterministic within-session accumulator added to baseline fatigue.

    Used as the long-term fatigue carrier only when EKF states are unavailable (legacy /
    backwards-compat path).  C7+: the EKF filtered latent is the live source; this
    accumulator computes within-session G_m contributions fed into the EKF predict step.
    """
    fatigue = {k: max(0.0, min(1.0, float(v))) for k, v in baseline_fatigue.items()}
    completed = session_progress.get("completed", []) if session_progress else []
    scale = float(config["fatigue_volume_scale"])

    for item in completed:
        exercise_id = item.get("exercise_id")
        if not exercise_id:
            continue
        exercise = kb.get_exercise(str(exercise_id))
        contribution = exercise["contribution"]
        reps = float(item.get("actual_reps") or 0.0)
        load = float(item.get("actual_load") or 0.0)
        intensity = float(item.get("actual_intensity") or 1.0)
        volume = reps * load * intensity
        for muscle, share in contribution.items():
            base = fatigue.get(muscle, 0.0)
            add = (volume / scale) * float(share)
            fatigue[muscle] = max(0.0, min(1.0, base + add))
    return fatigue


def compute_session_G_m(
    session_progress: Mapping[str, Any],
    config: Mapping[str, Any],
    kb: ExerciseKB,
) -> Dict[str, float]:
    """Compute per-muscle within-session fatigue contribution G_m from completed sets.

    Returns the raw delta G_m per muscle (the pure within-session contribution, without
    adding to any baseline). Fed into ``FatigueEKF.predict`` as the G_m term (§1.1/R10).

    Planning mode (no completed sets) returns an empty dict → EKF predict uses G_m=0
    for all muscles, which is predict-only (locked decision #10).

    Cite: Part II §1.1; locked decision #14.
    """
    G_m: Dict[str, float] = {}
    completed = session_progress.get("completed", []) if session_progress else []
    scale = float(config["fatigue_volume_scale"])
    for item in completed:
        exercise_id = item.get("exercise_id")
        if not exercise_id:
            continue
        exercise = kb.get_exercise(str(exercise_id))
        contribution = exercise["contribution"]
        reps = float(item.get("actual_reps") or 0.0)
        load_val = float(item.get("actual_load") or 0.0)
        intensity = float(item.get("actual_intensity") or 1.0)
        volume = reps * load_val * intensity
        for muscle, share in contribution.items():
            G_m[muscle] = G_m.get(muscle, 0.0) + (volume / scale) * float(share)
    return G_m


def compute_session_load_today(
    session_progress: Mapping[str, Any],
    kb: ExerciseKB,
) -> Dict[str, float]:
    """Compute per-muscle total volume load today for the ACWR load-history window.

    This is the raw volume (reps × load) weighted by muscle contribution share, appended
    to the ``MuscleFatigueState.daily_loads`` window during session_end in ``/v1/outcome``.
    """
    load_today: Dict[str, float] = {}
    completed = session_progress.get("completed", []) if session_progress else []
    for item in completed:
        exercise_id = item.get("exercise_id")
        if not exercise_id:
            continue
        exercise = kb.get_exercise(str(exercise_id))
        contribution = exercise["contribution"]
        reps = float(item.get("actual_reps") or 0.0)
        load_val = float(item.get("actual_load") or 0.0)
        volume = reps * load_val
        for muscle, share in contribution.items():
            load_today[muscle] = load_today.get(muscle, 0.0) + volume * float(share)
    return load_today
