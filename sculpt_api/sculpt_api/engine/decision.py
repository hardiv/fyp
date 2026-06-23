"""Implements Part II §1.8 minimal-action selection with one decisive guardrail."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

from sculpt_api.kb import ExerciseKB


def dominant_mismatch(
    demand: Mapping[str, float],
    readiness_by_muscle: Mapping[str, float],
    default_readiness: float = 0.0,
) -> float:
    """Return max(d_m-r_m) over demanded axes.

    A demanded muscle absent from ``readiness_by_muscle`` reads at ``default_readiness`` — the
    systemic-recovery graceful-degradation level the pipeline passes (``systemic_readiness_default``),
    NOT 0. Defaulting a missing channel to 0 fabricated maximal unreadiness and could force a phantom
    REDUCE on missing data (the C-READY honesty fix; Part II §1.7 A.6 / R4, §16).
    """
    if not demand:
        return 0.0
    return max(float(v) - float(readiness_by_muscle.get(k, default_readiness)) for k, v in demand.items())


def select_item_action(
    *,
    item: Mapping[str, Any],
    demand: Mapping[str, float],
    readiness_by_muscle: Mapping[str, float],
    fatigue_by_muscle: Mapping[str, float],
    global_readiness: float,
    config: Mapping[str, Any],
    kb: ExerciseKB,
    default_readiness: float = 0.0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Pick the smallest intensity reduction restoring dominant mismatch <= 0.

    Guardrail evaluation iterates ALL catalogue guardrails (C9 — generic catalogue
    evaluation).  The first firing HARD_CONSTRAINT guardrail is decisive; adding a new
    guardrail via catalogue data alone fires it here with no engine code change (§1.11/C9).
    """
    planned_intensity = float(item.get("planned_intensity") or 0.0)

    # DEFER takes precedence over a guardrail REDUCE: if the WHOLE session is not viable (global
    # readiness below the rest-day floor), resting is strictly safer than merely reducing the
    # intensity of one exercise, so we defer before evaluating any per-exercise guardrail. (At the
    # current floor 0.20 the overload guardrail — fatigue ≥ 0.85 ⇒ readiness ≤ ~0.10 — is therefore
    # subsumed by DEFER in the live path; it still fires for any future guardrail/condition that can
    # trigger while global readiness stays above the floor, as exercised by the unit tests.)
    if global_readiness < float(config["global_readiness_defer_floor"]):
        return (
            {"kind": "DEFER", "axis": "SESSION", "magnitude": "FULL", "value": -1.0},
            {
                "decisive_voice": "SOFT_POLICY",
                "guardrail": False,
                "deferred_by_session": True,
                "global_readiness": round(float(global_readiness), 3),
            },
        )

    # C9: Iterate ALL catalogue guardrails — first HARD_CONSTRAINT that fires is decisive.
    guardrail_name, guardrail_severity = kb.evaluate_all_guardrails(
        planned_intensity=planned_intensity,
        demanded_muscles=demand,
        fatigue=fatigue_by_muscle,
        config=config,
    )
    if guardrail_name is not None:
        return (
            {
                "kind": "REDUCE",
                "axis": "INTENSITY",
                "magnitude": "SIGNIFICANT",
                "value": float(config["action_values"]["REDUCE.SIGNIFICANT"]),
            },
            {
                "decisive_voice": "HARD_CONSTRAINT",
                "guardrail": True,
                "guardrail_name": guardrail_name,
                "severity": guardrail_severity,
            },
        )

    current = dominant_mismatch(demand, readiness_by_muscle, default_readiness)
    if current <= 0:
        # Demand already fits readiness. If there is COMFORTABLE headroom on every demanded muscle,
        # progress (the §0/§6 "go harder" / intensity-up action) instead of merely keeping. Otherwise
        # the workout is well-matched → KEEP. Gated by config (off ⇒ protective-only policy).
        progression = _select_progression(
            demand, readiness_by_muscle, default_readiness, config
        )
        if progression is not None:
            action, meta = progression
            return action, meta
        return (
            {"kind": "KEEP", "axis": "INTENSITY", "magnitude": "NONE", "value": 0.0},
            {"decisive_voice": "SOFT_POLICY", "guardrail": False},
        )

    candidates = ["REDUCE.SLIGHT", "REDUCE.MODERATE", "REDUCE.SIGNIFICANT"]
    for code in candidates:
        reduction = abs(float(config["action_values"][code]))
        projected = {
            m: max(0.0, min(1.0, float(v) * (1.0 - reduction))) for m, v in demand.items()
        }
        if dominant_mismatch(projected, readiness_by_muscle, default_readiness) <= 0:
            magnitude = code.split(".", 1)[1]
            return (
                {
                    "kind": "REDUCE",
                    "axis": "INTENSITY",
                    "magnitude": magnitude,
                    "value": float(config["action_values"][code]),
                },
                {"decisive_voice": "SOFT_POLICY", "guardrail": False},
            )

    return (
        {
            "kind": "REDUCE",
            "axis": "INTENSITY",
            "magnitude": "SIGNIFICANT",
            "value": float(config["action_values"]["REDUCE.SIGNIFICANT"]),
        },
        {"decisive_voice": "SOFT_POLICY", "guardrail": False},
    )


def _select_progression(
    demand: Mapping[str, float],
    readiness_by_muscle: Mapping[str, float],
    default_readiness: float,
    config: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]] | None:
    """Pick the largest INCREASE that keeps the session within readiness, or None to KEEP.

    The §0/§6 "go harder" action, symmetric to REDUCE. An increase is acceptable only if, AFTER it,
    EVERY demanded muscle still sits within its readiness with a safety buffer:
    ``demand·(1+inc) ≤ readiness·(1 − progress_safety_margin)``. This single rule both GATES
    progression (a workout already near its readiness ceiling has no acceptable increase → KEEP) and
    CAPS it (intensity is never pushed up to the readiness limit). The largest acceptable step is
    chosen, so a well-matched workout stays KEEP and only a genuinely roomy one progresses — and it is
    scale-invariant (ratio-based), so it generalises across users/exercises/readiness levels.

    Disabled (returns None) unless ``config['enable_progression']`` is set: the bare engine runs the
    protective-only policy (KEEP/REDUCE/DEFER); the product API opts in. Returns None when no muscle
    carries positive demand.
    """
    if not config.get("enable_progression", False):
        return None
    positive = {m: float(d) for m, d in demand.items() if float(d) > 0.0}
    if not positive:
        return None

    margin = float(config.get("progress_safety_margin", 0.05))

    def _fits_with_margin(increase: float) -> bool:
        return all(
            d * (1.0 + increase)
            <= float(readiness_by_muscle.get(m, default_readiness)) * (1.0 - margin)
            for m, d in positive.items()
        )

    # The binding (tightest) muscle — the one closest to its readiness limit — caps how far we can
    # progress; surface it so the explanation can cite the real headroom (faithful by construction).
    binding = min(
        positive, key=lambda m: float(readiness_by_muscle.get(m, default_readiness)) / positive[m]
    )

    # Largest increase that keeps every muscle within readiness MINUS the safety margin.
    for code in ("INCREASE.MODERATE", "INCREASE.SLIGHT"):
        increase = float(config["action_values"][code])
        if _fits_with_margin(increase):
            magnitude = code.split(".", 1)[1]
            return (
                {
                    "kind": "INCREASE",
                    "axis": "INTENSITY",
                    "magnitude": magnitude,
                    "value": increase,
                },
                {
                    "decisive_voice": "SOFT_POLICY",
                    "guardrail": False,
                    "progression": True,
                    "binding_muscle": binding,
                    "binding_readiness": round(
                        float(readiness_by_muscle.get(binding, default_readiness)), 3
                    ),
                    "binding_demand": round(float(positive[binding]), 3),
                },
            )
    return None
