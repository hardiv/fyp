"""Typed, data-driven exercise KB backed by the declarative catalogue (C6).

The ``ExerciseKnowledgeBase`` now delegates exercise lookups and guardrail evaluation to
``catalogue.DEFAULT_CATALOGUE`` so that adding a new exercise or guardrail requires a data
entry only (DESIGN_REFERENCE §2, R5/R6).

For backwards compatibility the module-level ``EXERCISES`` dict and ``DEFAULT_KB`` singleton
are retained; the underlying data is now sourced from the typed catalogue.

Method citations (§16): R5/R6 (declarative KB principle, C6).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping

from sculpt_api.kb.catalogue import DEFAULT_CATALOGUE, Catalogue
from sculpt_api.kb.primitives import KBValidationError

# Re-export KBValidationError so callers can import it from here
__all__ = ["ExerciseKnowledgeBase", "DEFAULT_KB", "EXERCISES", "KBValidationError"]

# ---------------------------------------------------------------------------
# Legacy dict (kept for backwards compatibility; sourced from catalogue)
# ---------------------------------------------------------------------------

EXERCISES: Dict[str, Dict[str, Any]] = {
    d.exercise_id: {
        "default_intensity": d.default_intensity,
        "contribution": d.contribution,
    }
    for d in DEFAULT_CATALOGUE.demand_maps
}


class ExerciseKnowledgeBase:
    """Data-backed exercise KB backed by the typed catalogue (C6).

    Exercise lookups use catalogue ``DemandMap`` entries; guardrail evaluation delegates to
    ``Catalogue.evaluate_guardrail`` so new guardrails need only a catalogue data entry.
    """

    def __init__(
        self,
        exercises: Mapping[str, Mapping[str, Any]],
        fallback_profile: Mapping[str, Any] | None = None,
        catalogue: Catalogue = DEFAULT_CATALOGUE,
    ) -> None:
        self._exercises = {str(k): dict(v) for k, v in exercises.items()}
        self._fallback_profile = dict(
            fallback_profile
            or {
                "default_intensity": 0.65,
                "contribution": {"core": 0.05},
            }
        )
        self._catalogue = catalogue

    def get_exercise(self, exercise_id: str) -> Dict[str, Any]:
        """Return exercise from KB or deterministic fallback profile."""
        # Prefer catalogue DemandMap (typed) over legacy dict
        dm = self._catalogue.demand_map_by_id(exercise_id)
        if dm is not None:
            return {"default_intensity": dm.default_intensity, "contribution": dict(dm.contribution)}
        if exercise_id in self._exercises:
            return dict(self._exercises[exercise_id])
        return dict(self._fallback_profile)

    def evaluate_overload_risk(
        self,
        *,
        planned_intensity: float,
        demanded_muscles: Mapping[str, float],
        fatigue: Mapping[str, float],
        config: Mapping[str, Any],
    ) -> bool:
        """Implements overload_risk hard guardrail (first catalogue entry, Part II §2.6/§1.11).

        Delegates to the catalogue so the guardrail is data-driven and can be replaced
        or extended without code changes.
        """
        return self._catalogue.evaluate_guardrail(
            "overload_risk",
            planned_intensity=planned_intensity,
            demanded_muscles=demanded_muscles,
            fatigue=fatigue,
            config=config,
        )

    def evaluate_all_guardrails(
        self,
        *,
        planned_intensity: float,
        demanded_muscles: Mapping[str, float],
        fatigue: Mapping[str, float],
        config: Mapping[str, Any],
    ) -> tuple:
        """Iterate ALL catalogue guardrails; return (name, severity) of the first firing
        HARD_CONSTRAINT entry, or (None, None) if none fire.

        Evaluation order: HARD_CONSTRAINT guardrails first (in catalogue order), then
        SOFT_POLICY.  The first firing HARD_CONSTRAINT is returned immediately — it is the
        decisive guardrail (§1.11, C9).  Adding a new HARD_CONSTRAINT guardrail to the
        catalogue data requires NO code change to this method.
        """
        # First pass: HARD_CONSTRAINT (safety-critical)
        for g in self._catalogue.guardrails:
            if g.severity == "HARD_CONSTRAINT":
                if self._catalogue.evaluate_guardrail(
                    g.name,
                    planned_intensity=planned_intensity,
                    demanded_muscles=demanded_muscles,
                    fatigue=fatigue,
                    config=config,
                ):
                    return (g.name, g.severity)
        # Second pass: SOFT_POLICY (advisory)
        for g in self._catalogue.guardrails:
            if g.severity == "SOFT_POLICY":
                if self._catalogue.evaluate_guardrail(
                    g.name,
                    planned_intensity=planned_intensity,
                    demanded_muscles=demanded_muscles,
                    fatigue=fatigue,
                    config=config,
                ):
                    return (g.name, g.severity)
        return (None, None)


DEFAULT_KB = ExerciseKnowledgeBase(EXERCISES)


def get_exercise(exercise_id: str) -> Dict[str, Any]:
    """Return exercise from KB or a deterministic fallback profile."""
    return DEFAULT_KB.get_exercise(exercise_id)


def evaluate_overload_risk(
    *,
    planned_intensity: float,
    demanded_muscles: Mapping[str, float],
    fatigue: Mapping[str, float],
    config: Mapping[str, Any],
) -> bool:
    """Implements overload_risk hard guardrail from Part II §2.6/§1.11."""
    return DEFAULT_KB.evaluate_overload_risk(
        planned_intensity=planned_intensity,
        demanded_muscles=demanded_muscles,
        fatigue=fatigue,
        config=config,
    )
