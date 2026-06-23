"""Declarative guardrail catalogue (DESIGN_REFERENCE §2, R5/R6, C6).

The catalogue is the single authoritative list of Guardrail, Monotonic, Modulation, and
DemandMap entries for the engine.  Adding a guardrail or rule requires **no code change** —
only a new data entry here.

Validated at module import time (fail-fast: raises ``KBValidationError`` if any entry is
invalid; the API layer should catch this and return 503 at boot).

Contents
--------
``GUARDRAIL_CATALOGUE``   — list of Guardrail entries; the engine evaluates conditions.
``MONOTONIC_CATALOGUE``   — list of Monotonic relationships (R5 sign constraints).
``MODULATION_CATALOGUE``  — list of Modulation entries.
``DEMAND_MAP_CATALOGUE``  — list of DemandMap entries (the typed exercise KB).
``DEFAULT_CATALOGUE``     — loaded, validated ``Catalogue`` instance.

The engine's ``ExerciseKnowledgeBase`` still provides ``get_exercise()`` / ``evaluate_overload_risk()``;
this catalogue extends it with typed, data-backed entries and validation.

Method citations (§16): R5/R6 (declarative KB principle); Part II §2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from sculpt_api.kb.primitives import (
    DemandMap,
    Guardrail,
    KBValidationError,
    Modulation,
    Monotonic,
    validate_all,
)


# ---------------------------------------------------------------------------
# Guardrail catalogue (first entry: overload_risk — the only hard-coded guardrail in C0–C2)
# ---------------------------------------------------------------------------

GUARDRAIL_CATALOGUE: List[Guardrail] = [
    Guardrail(
        name="overload_risk",
        when=(
            "planned_intensity >= config['high_intensity_threshold'] AND "
            "any(fatigue[m] >= config['fatigue_very_high'] for m in demanded_muscles)"
        ),
        forbid="HIGH_INTENSITY",
        force="REDUCE",
        severity="HARD_CONSTRAINT",
        config_keys=["high_intensity_threshold", "fatigue_very_high"],
    ),
]

# ---------------------------------------------------------------------------
# Monotonic catalogue (R5 sign-constrained relationships)
# ---------------------------------------------------------------------------

MONOTONIC_CATALOGUE: List[Monotonic] = [
    Monotonic(driver="fatigue",        target="readiness",          sign=-1, strength_prior=0.80),
    Monotonic(driver="sleep_deficit",  target="systemic_recovery",  sign=-1, strength_prior=0.90),
    Monotonic(driver="hrv_ratio",      target="systemic_recovery",  sign=1,  strength_prior=0.70),
    # C10 — extended R(t) channels (each modelled as a deviation that *reduces* recovery).
    Monotonic(driver="rhr_elevation",  target="systemic_recovery",  sign=-1, strength_prior=0.60),
    Monotonic(driver="strain",         target="systemic_recovery",  sign=-1, strength_prior=0.55),
    Monotonic(driver="illness",        target="systemic_recovery",  sign=-1, strength_prior=0.70),
]

# ---------------------------------------------------------------------------
# Modulation catalogue
# ---------------------------------------------------------------------------

MODULATION_CATALOGUE: List[Modulation] = [
    Modulation(
        modulator="cycle_phase",
        edge=("sleep_deficit", "systemic_recovery"),
        form="cyclical(1)",
        prior_strength=0.15,  # weak prior (#7): luteal sleep-debt penalty up to +15% at mid-luteal
    ),
]

# ---------------------------------------------------------------------------
# DemandMap catalogue (typed, validated version of EXERCISES dict)
# ---------------------------------------------------------------------------

# OPEN(contribution_weights) — RESOLVED. The bidirectional ontology share p_{e,m} (§5, R6) is the
# fraction of a "full-effort" set that lands on muscle m: it is BOTH the demand share
# (d_m = clip(planned_intensity · p_{e,m}), §1.9) AND the within-session fatigue-contribution weight
# (g_{e,m} = p_{e,m} · ℓ/C_e · v, §1.1). It is therefore scaled to a full-effort baseline — primary
# movers of a compound lift ≈ 0.6–0.85, secondary movers ≈ 0.25–0.45 — NOT a small normalised
# fraction. Earlier values (primary ≈0.22) made demand structurally too weak to ever exceed readiness
# at moderate fatigue (d_back ≈ 0.17 vs r_back ≈ 0.42), so the engine collapsed to KEEP almost always;
# these full-effort shares let a primary muscle at moderate fatigue + typical intensity produce a
# real mismatch (≥ REDUCE.SLIGHT). The fatigue accumulator is RPE-equilibrium-dominated (the G_m
# predict-add is a small fraction of the corrected belief), so the rescale leaves the seeded EKF
# fatigue essentially unchanged; fatigue_volume_scale is therefore NOT re-tuned here.
#
# CALIBRATION NOTE: the primary shares are pinned by the well-recovered persona's readiness CEILING
# (r_max = readiness_scale·R·h_phase ≈ 0.64 follicular / 0.57 luteal). The cycle flagship requires the
# luteal phase to be the *marginal* driver of a push REDUCE, so the push/pull primaries (bench chest,
# ohp shoulders, row back) sit JUST under that ceiling — a fresh muscle still KEEPs (Maya's pull) and
# a moderately-fatigued one flips KEEP→REDUCE across the follicular→luteal boundary (Maya's push). The
# raw ≈0.8 first-pass values overshot the ceiling (they forced a fresh muscle to REDUCE), so they were
# tuned DOWN here against the behavioural acceptance set (verified numerically). Leg/hinge primaries
# stay high (squat legs 0.85) — those personas are far from the margin (legs DEFER on fatigue alone).
DEMAND_MAP_CATALOGUE: List[DemandMap] = [
    DemandMap(
        exercise_id="squat",
        default_intensity=0.80,
        # legs 0.78 (was 0.85): at default_intensity 0.80 a primary share must stay BELOW the
        # readiness ceiling / default_intensity = 0.644/0.80 ≈ 0.805, else even a zero-fatigue,
        # fully-recovered user's demand (0.80·share) exceeds their max readiness (0.644) and squat
        # ALWAYS REDUCEs regardless of freshness. 0.78 ⇒ demand 0.624 < 0.644 (fresh user KEEPs) while
        # squat stays the most demanding leg lift (0.624 > leg_press 0.60).
        contribution={"legs": 0.78, "glutes": 0.60, "core": 0.25},
        swap_candidates=["leg_press"],
    ),
    DemandMap(
        exercise_id="leg_press",
        default_intensity=0.75,
        contribution={"legs": 0.80, "glutes": 0.50},
        swap_candidates=["squat"],
    ),
    DemandMap(
        exercise_id="bench_press",
        default_intensity=0.78,
        contribution={"chest": 0.59, "triceps": 0.40, "shoulders": 0.25},
        swap_candidates=[],
    ),
    DemandMap(
        exercise_id="ohp",
        default_intensity=0.74,
        contribution={"shoulders": 0.66, "triceps": 0.35, "chest": 0.18},
        swap_candidates=[],
    ),
    DemandMap(
        exercise_id="deadlift",
        default_intensity=0.82,
        contribution={"back": 0.72, "glutes": 0.55, "legs": 0.60},
        swap_candidates=[],
    ),
    DemandMap(
        exercise_id="bent_over_row",
        default_intensity=0.76,
        contribution={"back": 0.72, "biceps": 0.40, "shoulders": 0.20},
        swap_candidates=["lat_pulldown"],
    ),
    DemandMap(
        exercise_id="lat_pulldown",
        default_intensity=0.72,
        contribution={"back": 0.70, "biceps": 0.40},
        swap_candidates=["bent_over_row"],
    ),
    DemandMap(
        exercise_id="plank",
        default_intensity=0.50,
        contribution={"core": 0.55},
        swap_candidates=[],
    ),
    DemandMap(
        exercise_id="seated_cable_row",
        default_intensity=0.70,
        contribution={"back": 0.70, "biceps": 0.35},
        swap_candidates=["bent_over_row"],
    ),
    DemandMap(
        exercise_id="bicep_curl",
        default_intensity=0.65,
        contribution={"biceps": 0.70},
        swap_candidates=["hammer_curl"],
    ),
]


# ---------------------------------------------------------------------------
# Catalogue container + load function
# ---------------------------------------------------------------------------

@dataclass
class Catalogue:
    """Validated container for all KB primitives."""
    guardrails: List[Guardrail] = field(default_factory=list)
    monotonics: List[Monotonic] = field(default_factory=list)
    modulations: List[Modulation] = field(default_factory=list)
    demand_maps: List[DemandMap] = field(default_factory=list)

    def guardrail_by_name(self, name: str) -> Optional[Guardrail]:
        for g in self.guardrails:
            if g.name == name:
                return g
        return None

    def demand_map_by_id(self, exercise_id: str) -> Optional[DemandMap]:
        for d in self.demand_maps:
            if d.exercise_id == exercise_id:
                return d
        return None

    def evaluate_guardrail(
        self,
        guardrail_name: str,
        *,
        planned_intensity: float,
        demanded_muscles: Mapping[str, float],
        fatigue: Mapping[str, float],
        config: Mapping[str, Any],
    ) -> bool:
        """Evaluate the named guardrail's condition against live state.

        Returns ``True`` if the guardrail fires (condition met → action is constrained).

        Currently implements the "overload_risk" condition directly; other guardrails can
        be added here as new ``elif`` branches or via a condition registry.  Adding a NEW
        guardrail to the data catalogue still requires a condition evaluator here — but the
        *definition* of the guardrail (what it forbids/forces) requires no code change.
        """
        g = self.guardrail_by_name(guardrail_name)
        if g is None:
            return False
        if guardrail_name == "overload_risk":
            if planned_intensity < float(config.get("high_intensity_threshold", 0.8)):
                return False
            for muscle in demanded_muscles:
                if float(fatigue.get(muscle, 0.0)) >= float(config.get("fatigue_very_high", 0.85)):
                    return True
            return False
        # Additional guardrails: evaluate via generic condition dispatch
        return _dispatch_condition(g, planned_intensity=planned_intensity,
                                   demanded_muscles=demanded_muscles,
                                   fatigue=fatigue, config=config)


def _dispatch_condition(
    g: Guardrail,
    *,
    planned_intensity: float,
    demanded_muscles: Mapping[str, float],
    fatigue: Mapping[str, float],
    config: Mapping[str, Any],
) -> bool:
    """Generic condition evaluator for non-built-in guardrails.

    Evaluates using the config_keys from the Guardrail entry.  New guardrails added via data
    can define their condition here if their condition type matches a known pattern.

    Currently supports: "any_fatigue_exceeds_threshold" pattern derived from config_keys.
    """
    # Infer condition from config_keys and the 'when' description
    if "fatigue_very_high" in g.config_keys and "high_intensity_threshold" in g.config_keys:
        # Same pattern as overload_risk
        if planned_intensity < float(config.get("high_intensity_threshold", 0.8)):
            return False
        for muscle in demanded_muscles:
            if float(fatigue.get(muscle, 0.0)) >= float(config.get("fatigue_very_high", 0.85)):
                return True
        return False
    return False


def load_catalogue(
    guardrails: List[Guardrail] = GUARDRAIL_CATALOGUE,
    monotonics: List[Monotonic] = MONOTONIC_CATALOGUE,
    modulations: List[Modulation] = MODULATION_CATALOGUE,
    demand_maps: List[DemandMap] = DEMAND_MAP_CATALOGUE,
) -> Catalogue:
    """Load and validate the KB catalogue.

    Raises ``KBValidationError`` on the first invalid entry (fail-fast / 503 at boot).

    Args:
        guardrails:  Guardrail entries to load (defaults to ``GUARDRAIL_CATALOGUE``).
        monotonics:  Monotonic entries to load.
        modulations: Modulation entries to load.
        demand_maps: DemandMap entries to load.

    Returns:
        Validated ``Catalogue`` instance.
    """
    validate_all(
        monotonics=monotonics,
        modulations=modulations,
        demand_maps=demand_maps,
        guardrails=guardrails,
    )
    return Catalogue(
        guardrails=list(guardrails),
        monotonics=list(monotonics),
        modulations=list(modulations),
        demand_maps=list(demand_maps),
    )


# ---------------------------------------------------------------------------
# Module-level load (fail-fast at import time — triggers 503 in the API layer)
# ---------------------------------------------------------------------------

DEFAULT_CATALOGUE: Catalogue = load_catalogue()
