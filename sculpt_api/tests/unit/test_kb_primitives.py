"""Tests for C6 — Declarative KB Primitives + Guardrail Catalogue (DESIGN_REFERENCE §2, R5/R6).

Test coverage:
  1. KB load + validation failure: invalid entry raises KBValidationError at load time.
  2. New guardrail added via data alone fires correctly (no code change required).
  3. Monotonic sign enforced: Monotonic with sign=0 raises KBValidationError.
  4. Modulation scales edge: Modulation entry with invalid form raises KBValidationError.
  5. DemandMap catalogue matches legacy EXERCISES dict (backwards compat).
  6. evaluate_overload_risk fires for high fatigue + high intensity (end-to-end via catalogue).
  7. evaluate_overload_risk does not fire for low intensity (guardrail not triggered).
"""

from __future__ import annotations

import pytest

from sculpt_api.kb.catalogue import (
    Catalogue,
    DEFAULT_CATALOGUE,
    DEMAND_MAP_CATALOGUE,
    GUARDRAIL_CATALOGUE,
    MODULATION_CATALOGUE,
    MONOTONIC_CATALOGUE,
    load_catalogue,
)
from sculpt_api.kb.exercises import DEFAULT_KB, EXERCISES
from sculpt_api.kb.primitives import (
    DemandMap,
    Guardrail,
    KBValidationError,
    Modulation,
    Monotonic,
    validate_all,
)
from sculpt_api.kb.config import get_config


# ---------------------------------------------------------------------------
# 1. KB load + validation failure
# ---------------------------------------------------------------------------

class TestKBLoadValidation:
    def test_default_catalogue_loads_without_error(self):
        """DEFAULT_CATALOGUE is validated at module import — just check it exists."""
        assert DEFAULT_CATALOGUE is not None
        assert len(DEFAULT_CATALOGUE.guardrails) >= 1
        assert len(DEFAULT_CATALOGUE.demand_maps) >= 6

    def test_invalid_monotonic_sign_raises(self):
        """Monotonic with sign=0 must raise KBValidationError."""
        m = Monotonic(driver="fatigue", target="readiness", sign=0)  # type: ignore[arg-type]
        with pytest.raises(KBValidationError, match="sign"):
            m.validate()

    def test_invalid_strength_prior_raises(self):
        """Monotonic with strength_prior=0.0 (not in (0,1]) must raise."""
        m = Monotonic(driver="fatigue", target="readiness", sign=-1, strength_prior=0.0)
        with pytest.raises(KBValidationError, match="strength_prior"):
            m.validate()

    def test_invalid_guardrail_no_action_raises(self):
        """Guardrail with both forbid=None and force=None must raise."""
        g = Guardrail(
            name="bad_guardrail",
            when="always",
            forbid=None,
            force=None,
            severity="HARD_CONSTRAINT",
        )
        with pytest.raises(KBValidationError, match="forbid"):
            g.validate()

    def test_invalid_guardrail_bad_severity_raises(self):
        """Guardrail with invalid severity must raise."""
        g = Guardrail(
            name="bad_severity",
            when="condition",
            forbid="HIGH_INTENSITY",
            force=None,
            severity="UNKNOWN",  # type: ignore[arg-type]
        )
        with pytest.raises(KBValidationError, match="severity"):
            g.validate()

    def test_invalid_demand_map_share_out_of_range_raises(self):
        """DemandMap with share > 1.0 must raise."""
        d = DemandMap(
            exercise_id="bad_ex",
            default_intensity=0.8,
            contribution={"legs": 1.5},  # > 1.0
        )
        with pytest.raises(KBValidationError, match="share"):
            d.validate()

    def test_demand_map_shares_may_sum_over_one(self):
        """Shares are full-effort per-muscle fractions (§5/R6), NOT a normalised distribution, so a
        compound lift legitimately sums > 1 across its movers — the old sum ≤ 1 cap was removed when
        the contribution map was rescaled to full-effort demand (Bug-1 fix). Only the per-share (0,1]
        bound remains."""
        d = DemandMap(
            exercise_id="ok_compound",
            default_intensity=0.8,
            contribution={"legs": 0.85, "glutes": 0.60, "core": 0.25},  # sum = 1.70, allowed
        )
        d.validate()  # must not raise

    def test_invalid_modulation_form_raises(self):
        """Modulation with invalid form must raise."""
        m = Modulation(
            modulator="cycle_phase",
            edge=("sleep", "recovery"),
            form="polynomial",  # not a valid form
        )
        with pytest.raises(KBValidationError, match="form"):
            m.validate()

    def test_duplicate_guardrail_names_raises(self):
        """Two guardrails with the same name must raise at validate_all."""
        g1 = Guardrail(name="dup", when="x", forbid="A", force=None, severity="HARD_CONSTRAINT")
        g2 = Guardrail(name="dup", when="y", forbid="B", force=None, severity="HARD_CONSTRAINT")
        with pytest.raises(KBValidationError, match="Duplicate"):
            validate_all(guardrails=[g1, g2])

    def test_load_catalogue_with_invalid_entry_raises(self):
        """load_catalogue should raise KBValidationError on invalid entry."""
        bad_guardrail = Guardrail(
            name="",  # empty name
            when="x",
            forbid="HIGH",
            force=None,
            severity="HARD_CONSTRAINT",
        )
        with pytest.raises(KBValidationError):
            load_catalogue(guardrails=[bad_guardrail])


# ---------------------------------------------------------------------------
# 2. New guardrail added via data alone fires correctly
# ---------------------------------------------------------------------------

class TestNewGuardrailDataOnly:
    def test_new_guardrail_fires_via_catalogue(self):
        """A guardrail added only via data (no code change) fires when condition is met."""
        # Add a new "overload_risk_like" guardrail via data
        new_guard = Guardrail(
            name="high_fatigue_chest",
            when=(
                "planned_intensity >= config['high_intensity_threshold'] AND "
                "fatigue['chest'] >= config['fatigue_very_high']"
            ),
            forbid="HIGH_INTENSITY",
            force="REDUCE",
            severity="HARD_CONSTRAINT",
            config_keys=["high_intensity_threshold", "fatigue_very_high"],
        )
        # Load catalogue with the new guardrail
        catalogue = load_catalogue(
            guardrails=GUARDRAIL_CATALOGUE + [new_guard],
            monotonics=MONOTONIC_CATALOGUE,
            modulations=MODULATION_CATALOGUE,
            demand_maps=DEMAND_MAP_CATALOGUE,
        )
        config = get_config()

        # Fires: high intensity + high chest fatigue
        fired = catalogue.evaluate_guardrail(
            "high_fatigue_chest",
            planned_intensity=0.9,
            demanded_muscles={"chest": 0.2},
            fatigue={"chest": 0.92},
            config=config,
        )
        assert fired is True, "New guardrail should fire with high chest fatigue + high intensity"

    def test_new_guardrail_does_not_fire_low_intensity(self):
        """Same new guardrail does NOT fire when intensity is below threshold."""
        new_guard = Guardrail(
            name="high_fatigue_chest",
            when="...",
            forbid="HIGH_INTENSITY",
            force=None,
            severity="HARD_CONSTRAINT",
            config_keys=["high_intensity_threshold", "fatigue_very_high"],
        )
        catalogue = load_catalogue(
            guardrails=GUARDRAIL_CATALOGUE + [new_guard],
            monotonics=MONOTONIC_CATALOGUE,
            modulations=MODULATION_CATALOGUE,
            demand_maps=DEMAND_MAP_CATALOGUE,
        )
        config = get_config()

        not_fired = catalogue.evaluate_guardrail(
            "high_fatigue_chest",
            planned_intensity=0.5,  # below threshold
            demanded_muscles={"chest": 0.2},
            fatigue={"chest": 0.92},
            config=config,
        )
        assert not_fired is False


# ---------------------------------------------------------------------------
# 3. Monotonic sign enforced
# ---------------------------------------------------------------------------

class TestMonotonicSign:
    def test_valid_negative_sign(self):
        """Monotonic(sign=-1) should validate without error."""
        m = Monotonic(driver="fatigue", target="readiness", sign=-1, strength_prior=0.8)
        m.validate()  # should not raise

    def test_valid_positive_sign(self):
        """Monotonic(sign=+1) should validate without error."""
        m = Monotonic(driver="hrv_ratio", target="recovery", sign=1, strength_prior=0.7)
        m.validate()  # should not raise

    def test_invalid_sign_raises(self):
        """Monotonic with sign=0 must fail."""
        m = Monotonic(driver="x", target="y", sign=0)  # type: ignore[arg-type]
        with pytest.raises(KBValidationError):
            m.validate()

    def test_catalogue_monotonics_all_valid(self):
        """All Monotonic entries in the default catalogue must have valid signs."""
        for m in MONOTONIC_CATALOGUE:
            assert m.sign in (1, -1), f"Monotonic {m.driver}→{m.target} has invalid sign {m.sign}"


# ---------------------------------------------------------------------------
# 4. Modulation scales edge
# ---------------------------------------------------------------------------

class TestModulationScalesEdge:
    def test_valid_cyclical_form(self):
        """Modulation with form='cyclical(1)' should validate."""
        m = Modulation(
            modulator="cycle_phase",
            edge=("sleep", "recovery"),
            form="cyclical(1)",
            prior_strength=0.3,
        )
        m.validate()  # should not raise

    def test_valid_linear_form(self):
        """Modulation with form='linear' should validate."""
        m = Modulation(
            modulator="temp_dev",
            edge=("fatigue", "performance"),
            form="linear",
            prior_strength=0.2,
        )
        m.validate()  # should not raise

    def test_invalid_form_raises(self):
        """Modulation with invalid form raises KBValidationError."""
        m = Modulation(
            modulator="x",
            edge=("a", "b"),
            form="quadratic",  # invalid
        )
        with pytest.raises(KBValidationError, match="form"):
            m.validate()

    def test_invalid_prior_strength_raises(self):
        """Modulation with prior_strength > 1.0 raises."""
        m = Modulation(
            modulator="x",
            edge=("a", "b"),
            form="linear",
            prior_strength=1.5,  # out of range
        )
        with pytest.raises(KBValidationError, match="prior_strength"):
            m.validate()


# ---------------------------------------------------------------------------
# 5. DemandMap catalogue matches legacy EXERCISES dict
# ---------------------------------------------------------------------------

class TestDemandMapBackwardsCompat:
    def test_squat_demand_map_matches_exercises(self):
        """Catalogue DemandMap for 'squat' matches the legacy EXERCISES dict."""
        dm = DEFAULT_CATALOGUE.demand_map_by_id("squat")
        assert dm is not None
        assert dm.default_intensity == EXERCISES["squat"]["default_intensity"]
        assert dm.contribution == EXERCISES["squat"]["contribution"]

    def test_all_exercises_have_demand_maps(self):
        """Every key in legacy EXERCISES dict has a DemandMap in the catalogue."""
        catalogue_ids = {d.exercise_id for d in DEFAULT_CATALOGUE.demand_maps}
        for ex_id in EXERCISES:
            assert ex_id in catalogue_ids, f"Exercise {ex_id!r} missing from DemandMap catalogue"

    def test_default_kb_get_exercise_via_catalogue(self):
        """DEFAULT_KB.get_exercise() uses catalogue DemandMap (typed source)."""
        result = DEFAULT_KB.get_exercise("squat")
        assert result["default_intensity"] == 0.80
        # Full-effort share after the Bug-1 rescale (was 0.22; primary mover of a compound lift).
        # 0.78 keeps default-intensity demand (0.624) below the readiness ceiling (0.644) so a fresh
        # user can KEEP a squat (the Bug-A ceiling fix).
        assert result["contribution"]["legs"] == 0.78


# ---------------------------------------------------------------------------
# 6 + 7. evaluate_overload_risk fires / does not fire
# ---------------------------------------------------------------------------

class TestEvaluateOverloadRisk:
    def test_fires_high_intensity_high_fatigue(self):
        """Guardrail fires: planned_intensity >= threshold AND muscle fatigue >= very_high."""
        config = get_config()
        assert DEFAULT_KB.evaluate_overload_risk(
            planned_intensity=0.9,
            demanded_muscles={"legs": 0.22},
            fatigue={"legs": 0.92},
            config=config,
        ) is True

    def test_no_fire_low_intensity(self):
        """Guardrail does NOT fire below the intensity threshold."""
        config = get_config()
        assert DEFAULT_KB.evaluate_overload_risk(
            planned_intensity=0.5,
            demanded_muscles={"legs": 0.22},
            fatigue={"legs": 0.95},
            config=config,
        ) is False

    def test_no_fire_low_fatigue(self):
        """Guardrail does NOT fire when fatigue is low even at high intensity."""
        config = get_config()
        assert DEFAULT_KB.evaluate_overload_risk(
            planned_intensity=0.9,
            demanded_muscles={"legs": 0.22},
            fatigue={"legs": 0.30},
            config=config,
        ) is False
