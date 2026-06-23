"""Implements Part II §1.9 strength demand from the exercise KB."""

from __future__ import annotations

from typing import Any, Dict, Mapping

from sculpt_api.kb import ExerciseKB


def compute_item_demand(item: Mapping[str, Any], kb: ExerciseKB) -> Dict[str, float]:
    """Compute d_m = clip(planned_intensity * contribution_share_m)."""
    exercise_id = item.get("exercise_id")
    if not exercise_id:
        return {}
    exercise = kb.get_exercise(str(exercise_id))
    intensity = float(item.get("planned_intensity") or exercise["default_intensity"])
    return {
        muscle: max(0.0, min(1.0, intensity * float(share)))
        for muscle, share in exercise["contribution"].items()
    }
