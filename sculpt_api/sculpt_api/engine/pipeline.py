"""Implements Part II §1 orchestrator as pure recommend(...) function."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Mapping

from sculpt_api.engine.attribution import compute_counterfactual_deltas
from sculpt_api.engine.bodystate import compute_muscle_fatigue, compute_systemic_recovery
from sculpt_api.engine.decision import select_item_action
from sculpt_api.engine.demand import compute_item_demand
from sculpt_api.engine.readiness import compute_readiness, systemic_readiness_default
from sculpt_api.engine.render import render_explanation
from sculpt_api.engine.sleep_need import cycle_fraction_from_day
from sculpt_api.engine.types import (
    Action,
    DiscardedFactor,
    Explanation,
    FactorContribution,
    RecommendResult,
    SessionDecision,
    Suggestion,
)
from sculpt_api.kb import ExerciseKB


def _mode_from_progress(session_progress: Mapping[str, Any]) -> str:
    completed = session_progress.get("completed", []) if session_progress else []
    return "live" if completed else "planning"


def recommend(
    user_state: Mapping[str, Any],
    plan: List[Mapping[str, Any]],
    session_progress: Mapping[str, Any],
    kb: ExerciseKB,
    config: Mapping[str, Any],
    observations: Mapping[str, Any],
    user_id: str,
    day: int,
) -> RecommendResult:
    """Pure deterministic recommender pipeline."""
    mode = _mode_from_progress(session_progress)
    baseline_fatigue = user_state.get("fatigue_baseline", {})

    systemic_r, deltas, raw, warnings, recovery_coeffs = compute_systemic_recovery(
        observations, config
    )
    fatigue = compute_muscle_fatigue(baseline_fatigue, session_progress, config, kb)

    # Cycle phase (R4 luteal readiness discount h_phase): the same fraction bodystate uses to
    # modulate the sleep-deficit edge (R3), threaded forward so the luteal phase ALSO trims readiness
    # directly — independent of any sleep deficit (Bug-3 fix). None ⇒ h_phase=1 (male users / no
    # cycle data, A.6). Recomputed here (rather than re-plumbing compute_systemic_recovery's return)
    # so the readiness stage and its attribution share one cycle_fraction value (faithful).
    cycle_day = observations.get("menstrual_cycle_day")
    cycle_fraction = (
        cycle_fraction_from_day(cycle_day, config["cycle_period_days_default"])
        if cycle_day is not None
        else None
    )

    demanded_muscles: List[str] = []
    item_demands: Dict[str, Dict[str, float]] = {}
    for item in plan:
        demand = compute_item_demand(item, kb)
        item_demands[str(item.get("id"))] = demand
        demanded_muscles.extend(demand.keys())

    readiness_scale = float(config.get("readiness_scale", 1.0))
    readiness_by_muscle, global_readiness = compute_readiness(
        systemic_r, fatigue, demanded_muscles,
        readiness_scale=readiness_scale, cycle_fraction=cycle_fraction,
    )
    # Graceful-degradation default for a demanded muscle absent from the fatigue state: the systemic
    # recovery level, NOT 0 (C-READY honesty fix). Shared with compute_readiness's global branch so
    # the decision and its explanation reconstruct the same readiness (faithful by construction).
    default_readiness = systemic_readiness_default(systemic_r, readiness_scale, cycle_fraction)
    proceed = global_readiness >= float(config["global_readiness_defer_floor"])
    session_decision = SessionDecision(
        action="PROCEED" if proceed else "DEFER",
        global_readiness=round(global_readiness, 6),
        deferred_reason=None if proceed else "global_readiness_below_floor",
    )

    suggestions: List[Suggestion] = []
    interaction_ids: List[int] = []
    for idx, item in enumerate(plan):
        item_id = str(item.get("id"))
        exercise_id = item.get("exercise_id")
        demand = item_demands[item_id]

        action_payload, guardrail_meta = select_item_action(
            item=item,
            demand=demand,
            readiness_by_muscle=readiness_by_muscle,
            fatigue_by_muscle=fatigue,
            global_readiness=global_readiness,
            config=config,
            kb=kb,
            default_readiness=default_readiness,
        )

        explanation_payload = compute_counterfactual_deltas(
            demand=demand,
            deltas=deltas,
            fatigue_by_muscle=fatigue,
            raw=raw,
            guardrail_meta=guardrail_meta,
            action=action_payload,
            config=config,
            coeffs=recovery_coeffs,
            cycle_fraction=cycle_fraction,
        )
        explanation_payload["text"] = render_explanation(
            explanation_payload, action_payload["kind"], guardrail_meta
        )

        contribution_objs = [
            FactorContribution(
                factor=row["factor"],
                role=row["role"],
                voice=row["voice"],
                signed_magnitude=float(row["signed_magnitude"]),
                phrase=row["phrase"],
            )
            for row in explanation_payload["contributions"]
        ]
        discarded_objs = [
            DiscardedFactor(
                factor=row["factor"],
                signed_magnitude=float(row["signed_magnitude"]),
            )
            for row in explanation_payload["discarded"]
        ]

        suggestion = Suggestion(
            item_id=item_id,
            exercise_id=str(exercise_id) if exercise_id is not None else None,
            action=Action(
                kind=action_payload["kind"],
                axis=action_payload["axis"],
                magnitude=action_payload["magnitude"],
                value=float(action_payload["value"]),
            ),
            label="KEEP" if action_payload["kind"] == "KEEP" else action_payload["kind"],
            decisive_voice=explanation_payload["decisive_voice"],
            explanation=Explanation(
                contributions=contribution_objs,
                discarded=discarded_objs,
                decisive_voice=explanation_payload["decisive_voice"],
                text=explanation_payload["text"],
            ),
            projection={
                f"f_{muscle}_after": round(min(1.0, max(0.0, fatigue.get(muscle, 0.0))), 6)
                for muscle in demand
            },
        )
        suggestions.append(suggestion)
        interaction_ids.append(9000 + idx + 1)

    readiness_payload: Dict[str, object] = {
        "systemic_R": round(systemic_r, 6),
        "per_muscle": {k: round(v, 6) for k, v in sorted(readiness_by_muscle.items())},
        "aerobic": round(systemic_r, 6),
    }
    return RecommendResult(
        user_id=user_id,
        day=day,
        mode=mode,
        session_decision=session_decision,
        readiness=readiness_payload,
        suggestions=suggestions,
        interaction_ids=interaction_ids,
        warnings=warnings,
    )


def result_to_dict(result: RecommendResult) -> Dict[str, Any]:
    """Convert result dataclass graph into plain serialisable dict."""
    return asdict(result)
