"""Implements Part II §4.2 and §4.3 API schemas using Pydantic v2."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Wearable(BaseModel):
    strain: Optional[float] = None


class Nutrition(BaseModel):
    protein_grams: Optional[float] = None
    calories_deficit: Optional[float] = None


class Observations(BaseModel):
    sleep_hours: Optional[float] = None
    sleep_quality: Optional[float] = None
    hrv: Optional[float] = None
    hrv_baseline: Optional[float] = None
    resting_hr: Optional[float] = None
    rhr_baseline: Optional[float] = None
    wearable: Optional[Wearable] = None
    body_temp_dev: Optional[float] = None
    menstrual_cycle_day: Optional[int] = None
    nutrition: Optional[Nutrition] = None
    injury_flag: List[str] = Field(default_factory=list)


class CardioPlan(BaseModel):
    distance_km: float
    planned_pace_min_km: Optional[float] = None


class PlanItem(BaseModel):
    id: str
    exercise_id: Optional[str] = None
    planned_intensity: Optional[float] = None
    planned_sets: Optional[int] = None
    planned_reps: Optional[int] = None
    cardio: Optional[CardioPlan] = None


class CompletedItem(BaseModel):
    item_id: str
    exercise_id: Optional[str] = None
    actual_load: Optional[float] = None
    actual_reps: Optional[int] = None
    actual_intensity: Optional[float] = None
    rpe: Optional[float] = None
    minute: Optional[float] = None
    completed: Optional[bool] = None
    set_added: Optional[bool] = None
    set_deleted: Optional[bool] = None


class SessionProgress(BaseModel):
    completed: List[CompletedItem] = Field(default_factory=list)


class RecommendRequest(BaseModel):
    user_id: Optional[str] = None
    day: int
    observations: Observations
    plan: List[PlanItem]
    session_progress: SessionProgress


class ActionModel(BaseModel):
    kind: str
    axis: str
    magnitude: str
    value: float


class FactorContributionModel(BaseModel):
    factor: str
    role: str
    voice: Literal["SOFT_POLICY", "HARD_CONSTRAINT"]
    signed_magnitude: float
    phrase: str


class DiscardedFactorModel(BaseModel):
    factor: str
    signed_magnitude: float


class ExplanationModel(BaseModel):
    contributions: List[FactorContributionModel]
    discarded: List[DiscardedFactorModel] = Field(default_factory=list)
    decisive_voice: Literal["SOFT_POLICY", "HARD_CONSTRAINT"]
    text: str


class SuggestionModel(BaseModel):
    item_id: str
    exercise_id: Optional[str] = None
    action: ActionModel
    label: str
    decisive_voice: Literal["SOFT_POLICY", "HARD_CONSTRAINT"]
    explanation: ExplanationModel
    projection: Dict[str, float] = Field(default_factory=dict)


class SessionDecisionModel(BaseModel):
    action: Literal["PROCEED", "DEFER"]
    global_readiness: float
    deferred_reason: Optional[str] = None


class ReadinessModel(BaseModel):
    systemic_R: float
    per_muscle: Dict[str, float]
    aerobic: float


class RecommendResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str
    day: int
    mode: Literal["planning", "live"]
    session_decision: SessionDecisionModel
    readiness: ReadinessModel
    suggestions: List[SuggestionModel]
    interaction_ids: List[int]
    warnings: List[str] = Field(default_factory=list)


class ExerciseModel(BaseModel):
    """Read-only projection of one catalogue exercise for the app's plan builder (C-WIRE-1).

    ``exercise_id``/``default_intensity``/``contribution``/``swap_candidates`` mirror the KB
    byte-for-byte; ``name``/``primary_muscles`` are derived presentation conveniences for the
    picker UI (never engine reasoning).
    """

    exercise_id: str
    name: str
    default_intensity: float
    contribution: Dict[str, float]
    primary_muscles: List[str]
    swap_candidates: List[str] = Field(default_factory=list)


class UserPersonaModel(BaseModel):
    """Demo persona metadata for the picker (C-WIRE-1). ``description``/``scenario`` describe the
    seeded scenario, not a recommendation explanation."""

    user_id: str
    name: str
    description: str
    scenario: str


class UserPersonaDetailModel(UserPersonaModel):
    """Persona detail: a representative morning ``Observations`` payload plus the next free day so
    the app can immediately start a session against a non-cold user without colliding with the
    seeded history timeline."""

    latest_observations: Observations
    history_days: int
    next_day: int


class MorningBriefRequest(BaseModel):
    """Morning dashboard inputs — same observations vector a session would use."""

    user_id: Optional[str] = None
    day: int
    observations: Observations


class MorningBriefResponse(BaseModel):
    """Learned ideals for the home dashboard (fatigue EKF + sleep-need Kalman)."""

    sleep_need_hours: float
    muscle_fatigue: Dict[str, float]
    muscle_fatigue_typical: Dict[str, float]
    per_muscle_readiness: Dict[str, float]


class OutcomeRequest(BaseModel):
    user_id: Optional[str] = None
    day: int
    outcomes: List[dict] = Field(default_factory=list)
    morning_recovery: Optional[float] = None
    session_end: bool = False
