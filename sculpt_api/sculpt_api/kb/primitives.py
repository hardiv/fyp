"""Typed KB primitives for the declarative knowledge base (DESIGN_REFERENCE §2, R5/R6, C6).

Defines four typed primitives that form the data-driven, expert-editable KB:

* ``Monotonic``  — a factor→target relationship with a sign constraint.
* ``Modulation`` — how a modulator scales a (driver, target) edge.
* ``DemandMap``  — contribution map + demand scaling for one exercise.
* ``Guardrail``  — declarative rule: when condition fires → forbid/force action.

Adding a new guardrail or rule requires **no code change** — only a new data entry in the
catalogue (``catalogue.py``).

The KB validates itself at load time; a bad entry raises ``KBValidationError``.

Method citations (§16):
  R5 (Khosravi et al., UAI 2012) — sign-constrained influence; ``Monotonic.sign``.
  R6 (DESIGN_REFERENCE §2) — declarative data-driven KB principle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple


# ---------------------------------------------------------------------------
# Validation error
# ---------------------------------------------------------------------------

class KBValidationError(ValueError):
    """Raised at KB load time when a primitive fails validation (fail-fast / 503 at boot)."""


# ---------------------------------------------------------------------------
# Monotonic  (R5 — sign-constrained influence)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Monotonic:
    """A monotonic factor→target relationship.

    Attributes:
        driver:        Factor name driving the target (e.g. "fatigue").
        target:        Target quantity influenced (e.g. "readiness").
        sign:          "+1" = higher driver → higher target; "-1" = higher driver → lower target.
        strength_prior: Prior on the influence strength (OPEN constant ∈ (0, 1]).

    R5 citation: Khosravi et al., UAI 2012 — sign-constrained regression priors.
    """
    driver: str
    target: str
    sign: Literal[1, -1]
    strength_prior: float = 0.5

    def validate(self) -> None:
        """Raise ``KBValidationError`` if this entry is invalid."""
        if not self.driver:
            raise KBValidationError("Monotonic.driver must be non-empty")
        if not self.target:
            raise KBValidationError("Monotonic.target must be non-empty")
        if self.sign not in (1, -1):
            raise KBValidationError(f"Monotonic.sign must be 1 or -1, got {self.sign!r}")
        if not (0.0 < self.strength_prior <= 1.0):
            raise KBValidationError(
                f"Monotonic.strength_prior must be in (0, 1], got {self.strength_prior}"
            )


# ---------------------------------------------------------------------------
# Modulation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Modulation:
    """How a modulator scales a (driver, target) edge.

    Attributes:
        modulator:      Factor that modulates the edge (e.g. "cycle_phase").
        edge:           (driver, target) tuple the modulation applies to.
        form:           "cyclical(K)" for a K-component sinusoidal; "linear" for linear scaling.
        prior_strength: OPEN prior on modulation magnitude ∈ [0, 1].
    """
    modulator: str
    edge: Tuple[str, str]
    form: str  # "cyclical(K)" or "linear"
    prior_strength: float = 0.3

    def validate(self) -> None:
        if not self.modulator:
            raise KBValidationError("Modulation.modulator must be non-empty")
        if len(self.edge) != 2 or not self.edge[0] or not self.edge[1]:
            raise KBValidationError(f"Modulation.edge must be a 2-tuple of non-empty strings, got {self.edge!r}")
        if not (self.form.startswith("cyclical(") or self.form == "linear"):
            raise KBValidationError(
                f"Modulation.form must be 'cyclical(K)' or 'linear', got {self.form!r}"
            )
        if not (0.0 <= self.prior_strength <= 1.0):
            raise KBValidationError(
                f"Modulation.prior_strength must be in [0, 1], got {self.prior_strength}"
            )


# ---------------------------------------------------------------------------
# DemandMap
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DemandMap:
    """Contribution map + demand scaling for one exercise.

    Attributes:
        exercise_id:         Unique exercise identifier.
        default_intensity:   Default planned intensity ∈ (0, 1].
        contribution:        Muscle → share dict; each share ∈ (0, 1]. Shares are *full-effort*
                             per-muscle fractions (§5/R6: the same p_{e,m} drives demand AND fatigue),
                             NOT a normalised distribution — primary movers ≈ 0.7–1.0, secondary
                             ≈ 0.3–0.5 — so they do NOT have to sum to ≤ 1 across muscles.
        swap_candidates:     Exercise IDs that are valid easier swaps (relative difficulty).
    """
    exercise_id: str
    default_intensity: float
    contribution: Dict[str, float]
    swap_candidates: List[str] = field(default_factory=list)

    def validate(self) -> None:
        if not self.exercise_id:
            raise KBValidationError("DemandMap.exercise_id must be non-empty")
        if not (0.0 < self.default_intensity <= 1.0):
            raise KBValidationError(
                f"DemandMap.default_intensity must be in (0, 1], got {self.default_intensity}"
            )
        if not self.contribution:
            raise KBValidationError(f"DemandMap.contribution must be non-empty for {self.exercise_id!r}")
        for muscle, share in self.contribution.items():
            if not (0.0 < share <= 1.0):
                raise KBValidationError(
                    f"DemandMap contribution share for muscle {muscle!r} in {self.exercise_id!r} "
                    f"must be in (0, 1], got {share}"
                )
        # NB: no sum constraint. Shares are full-effort per-muscle fractions (§5/R6), not a
        # normalised distribution, so a compound lift legitimately sums > 1 across its movers.


# ---------------------------------------------------------------------------
# Guardrail
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Guardrail:
    """Declarative guardrail rule (HARD_CONSTRAINT; §1.11 decisive voice).

    Attributes:
        name:     Unique identifier for this guardrail.
        when:     Condition description (human-readable; evaluated by the engine's condition fn).
        forbid:   Action kind forbidden when condition fires (e.g. "HIGH_INTENSITY").
        force:    Action kind forced when condition fires (e.g. "REDUCE").
        severity: "HARD_CONSTRAINT" (must fire) or "SOFT_POLICY" (may be overridden).
        config_keys: Config key names the engine reads to evaluate this guardrail's condition.
    """
    name: str
    when: str
    forbid: Optional[str]
    force: Optional[str]
    severity: Literal["HARD_CONSTRAINT", "SOFT_POLICY"]
    config_keys: List[str] = field(default_factory=list)

    def validate(self) -> None:
        if not self.name:
            raise KBValidationError("Guardrail.name must be non-empty")
        if not self.when:
            raise KBValidationError(f"Guardrail {self.name!r}: .when must be non-empty")
        if self.forbid is None and self.force is None:
            raise KBValidationError(
                f"Guardrail {self.name!r}: at least one of forbid/force must be set"
            )
        if self.severity not in ("HARD_CONSTRAINT", "SOFT_POLICY"):
            raise KBValidationError(
                f"Guardrail {self.name!r}: severity must be HARD_CONSTRAINT or SOFT_POLICY, "
                f"got {self.severity!r}"
            )


# ---------------------------------------------------------------------------
# Validation utilities
# ---------------------------------------------------------------------------

def validate_all(
    *,
    monotonics: List[Monotonic] = (),
    modulations: List[Modulation] = (),
    demand_maps: List[DemandMap] = (),
    guardrails: List[Guardrail] = (),
) -> None:
    """Validate all KB primitives, raising ``KBValidationError`` on the first error.

    Called at KB load time (fail-fast / 503 at boot if KB is invalid).
    """
    for m in monotonics:
        m.validate()
    for m in modulations:
        m.validate()
    for d in demand_maps:
        d.validate()
    for g in guardrails:
        g.validate()

    # Cross-validation: guardrail names must be unique
    names = [g.name for g in guardrails]
    if len(names) != len(set(names)):
        seen = set()
        for n in names:
            if n in seen:
                raise KBValidationError(f"Duplicate guardrail name: {n!r}")
            seen.add(n)

    # DemandMap exercise IDs must be unique
    ex_ids = [d.exercise_id for d in demand_maps]
    if len(ex_ids) != len(set(ex_ids)):
        seen = set()
        for e in ex_ids:
            if e in seen:
                raise KBValidationError(f"Duplicate DemandMap exercise_id: {e!r}")
            seen.add(e)
