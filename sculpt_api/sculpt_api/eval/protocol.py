"""Shared ``Recommender`` protocol (Part II §3.5 / DESIGN_REFERENCE §10).

Every recommender — the glass-box engine and every black-box baseline — implements this protocol
so that faithfulness, regret, and data-efficiency are measured on identical simulator inputs.

The engine's ``recommend()`` call is wrapped in ``EngineRecommender`` below; baselines live in
``eval/baselines.py``.  **Nothing in this module may be imported by product-path modules.**
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Shared input types (minimal, decoupled from the engine's internal types)
# ---------------------------------------------------------------------------

@dataclass
class EvalUserState:
    """Minimal user state bundle consumed by any Recommender implementation."""
    user_id: str
    fatigue_baseline: Dict[str, float]
    systemic_recovery: float  # R ∈ [0,1]
    sleep_hours: Optional[float] = None
    hrv: Optional[float] = None
    hrv_baseline: Optional[float] = None
    menstrual_cycle_day: Optional[int] = None
    sleep_need_hours: float = 7.5
    # Extended R(t) observable channels (C-DEFER) — present on illness/injury days (None ⇒ absent).
    resting_hr: Optional[float] = None
    rhr_baseline: Optional[float] = None
    body_temp_dev: Optional[float] = None


@dataclass
class EvalPlanItem:
    """One planned exercise set."""
    item_id: str
    exercise_id: str
    planned_intensity: float       # relative to capacity, [0,1]
    planned_reps: int = 5
    planned_load: float = 100.0   # kg


@dataclass
class EvalSessionProgress:
    """Completed sets so far (empty = planning mode)."""
    completed: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class EvalSuggestion:
    """Output of a Recommender: one suggestion per plan item."""
    item_id: str
    action_kind: str             # KEEP | REDUCE | DEFER
    action_magnitude: str        # NONE | SLIGHT | MODERATE | SIGNIFICANT
    action_value: float          # numeric magnitude in [-1,0]
    decisive_voice: str          # SOFT_POLICY | HARD_CONSTRAINT
    # Factor attribution: factor_name → signed contribution
    attribution: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Recommender protocol
# ---------------------------------------------------------------------------

class Recommender(ABC):
    """Shared protocol implemented by the engine and all eval baselines.

    ``recommend`` must be deterministic for the glass-box engine; stochastic baselines
    must expose a ``seed`` parameter for reproducibility.
    """

    @abstractmethod
    def recommend(
        self,
        user_state: EvalUserState,
        plan: List[EvalPlanItem],
        session_progress: EvalSessionProgress,
    ) -> List[EvalSuggestion]:
        """Return one ``EvalSuggestion`` per plan item, in order."""
        ...

    def name(self) -> str:
        return self.__class__.__name__


# ---------------------------------------------------------------------------
# Engine wrapper — wraps the existing sculpt_api pipeline as a Recommender
# ---------------------------------------------------------------------------

class EngineRecommender(Recommender):
    """Wraps the glass-box ``pipeline.recommend`` as a ``Recommender``.

    This is the product engine; deterministic; attribution comes from the engine's own
    Shapley computation (C5 — exact Shapley after that checkpoint lands).
    """

    def __init__(self, kb: Any, config: Dict[str, Any]) -> None:
        from sculpt_api.engine.pipeline import recommend as _recommend
        self._recommend = _recommend
        self._kb = kb
        self._config = config

    def recommend(
        self,
        user_state: EvalUserState,
        plan: List[EvalPlanItem],
        session_progress: EvalSessionProgress,
    ) -> List[EvalSuggestion]:
        # Convert to engine's format
        plan_dicts = [
            {
                "id": item.item_id,
                "exercise_id": item.exercise_id,
                "planned_intensity": item.planned_intensity,
                "planned_reps": item.planned_reps,
            }
            for item in plan
        ]
        obs: Dict[str, Any] = {
            "sleep_hours": user_state.sleep_hours,
            "sleep_need_hours": user_state.sleep_need_hours,
            "hrv": user_state.hrv,
            "hrv_baseline": user_state.hrv_baseline,
            "menstrual_cycle_day": user_state.menstrual_cycle_day,
            # Extended R(t) channels (C-DEFER): illness/injury observables (None drops out, A.6).
            "resting_hr": user_state.resting_hr,
            "rhr_baseline": user_state.rhr_baseline,
            "body_temp_dev": user_state.body_temp_dev,
        }
        progress: Dict[str, Any] = {"completed": session_progress.completed}
        result = self._recommend(
            user_state={"fatigue_baseline": user_state.fatigue_baseline},
            plan=plan_dicts,
            session_progress=progress,
            kb=self._kb,
            config=self._config,
            observations=obs,
            user_id=user_state.user_id,
            day=0,
        )
        suggestions = []
        for s in result.suggestions:
            # Include ALL Shapley values (both cited contributions and sub-threshold discarded)
            # for faithfulness evaluation.  The citation_threshold is a UI decision; for
            # structural comparison with g, we need the full attribution vector.
            attr = {
                c.factor: c.signed_magnitude
                for c in s.explanation.contributions
            }
            attr.update({
                d.factor: d.signed_magnitude
                for d in s.explanation.discarded
            })
            suggestions.append(EvalSuggestion(
                item_id=s.item_id,
                action_kind=s.action.kind,
                action_magnitude=s.action.magnitude,
                action_value=s.action.value,
                decisive_voice=s.decisive_voice,
                attribution=attr,
            ))
        return suggestions

    def name(self) -> str:
        return "GlassBoxEngine"
