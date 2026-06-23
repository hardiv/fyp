"""Engine datatypes for Part II §1.8-§1.12 decision trace."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Action:
    kind: str
    axis: str
    magnitude: str
    value: float


@dataclass(frozen=True)
class FactorContribution:
    factor: str
    role: str
    voice: str
    signed_magnitude: float
    phrase: str


@dataclass(frozen=True)
class DiscardedFactor:
    factor: str
    signed_magnitude: float


@dataclass(frozen=True)
class Explanation:
    contributions: List[FactorContribution]
    discarded: List[DiscardedFactor]
    decisive_voice: str
    text: str


@dataclass(frozen=True)
class Suggestion:
    item_id: str
    exercise_id: Optional[str]
    action: Action
    label: str
    decisive_voice: str
    explanation: Explanation
    projection: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SessionDecision:
    action: str
    global_readiness: float
    deferred_reason: Optional[str]


@dataclass(frozen=True)
class RecommendResult:
    user_id: str
    day: int
    mode: str
    session_decision: SessionDecision
    readiness: Dict[str, object]
    suggestions: List[Suggestion]
    interaction_ids: List[int]
    warnings: List[str]
