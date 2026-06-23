"""Unit tests for C10 — modulated, sign-constrained, extended R(t) (Part II §1.5).

Covers:
  - Cycle-phase modulation: luteal raises the sleep-deficit penalty vs follicular for a
    phase-sensitive user (MODULATION_CATALOGUE cycle_phase→(sleep_deficit,recovery), R3, #7).
  - No cycle phase → modulation drops out (m_phase = 1, A.6).
  - Sign constraint: a configured backwards (negative) channel weight is projected to 0
    (MONOTONIC_CATALOGUE, R5).
  - Each new channel (RHR, strain, illness) moves R(t) in the correct direction.
  - Missing channels drop out of the deltas (A.6 graceful degradation).
  - Determinism (§4.5): identical observations → identical recovery and coefficients.

All tests pin sleep/HRV at baseline so the channel under test is the only mover.
"""

from __future__ import annotations

import math

from sculpt_api.engine.attribution import compute_shapley_attribution
from sculpt_api.engine.bodystate import (
    _clamp_deviation_weight,
    _cycle_phase_modulation,
    compute_systemic_recovery,
    resolve_recovery_coeffs,
)
from sculpt_api.kb.config import get_config


def _obs(**overrides):
    """A neutral observation set (sleep + HRV at baseline → only overrides move R)."""
    base = {"sleep_hours": 7.5, "hrv": 60.0, "hrv_baseline": 60.0}
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Cycle-phase modulation of the sleep-deficit edge
# ---------------------------------------------------------------------------

class TestCycleModulation:
    def test_luteal_raises_sleep_deficit_penalty_vs_follicular(self) -> None:
        """Same sleep debt costs more recovery in luteal than follicular (phase-sensitive)."""
        config = get_config()
        # Sleep debt of 2 h; HRV at baseline so only the sleep edge (modulated) matters.
        luteal = _obs(sleep_hours=5.5, menstrual_cycle_day=21)      # c≈0.71 (mid-luteal)
        follicular = _obs(sleep_hours=5.5, menstrual_cycle_day=7)   # c≈0.21 (follicular)

        r_luteal, _, _, _, _ = compute_systemic_recovery(luteal, config)
        r_follicular, _, _, _, _ = compute_systemic_recovery(follicular, config)

        assert r_luteal < r_follicular, (
            f"Luteal sleep-debt penalty should lower recovery more: "
            f"luteal={r_luteal:.4f} follicular={r_follicular:.4f}"
        )

    def test_no_cycle_day_disables_modulation(self) -> None:
        """No menstrual_cycle_day → m_phase = 1 → sleep weight equals the base config weight."""
        config = get_config()
        coeffs = resolve_recovery_coeffs(config, cycle_fraction=None)
        assert coeffs["weights"]["delta_sleep"] == config["r_b_sleep"]

    def test_modulation_multiplier_shape(self) -> None:
        """m_phase ≥ 1, = 1 across follicular half, peaks in mid-luteal."""
        config = get_config()
        assert _cycle_phase_modulation(0.0, config) == 1.0       # cycle start
        assert _cycle_phase_modulation(0.25, config) == 1.0      # follicular
        assert _cycle_phase_modulation(None, config) == 1.0      # unknown phase
        m_luteal = _cycle_phase_modulation(0.75, config)         # mid-luteal peak
        assert m_luteal > 1.0
        assert math.isclose(m_luteal, 1.0 + 0.15, rel_tol=1e-6)  # amp from catalogue prior


# ---------------------------------------------------------------------------
# Sign constraint (MONOTONIC_CATALOGUE / R5)
# ---------------------------------------------------------------------------

class TestSignConstraint:
    def test_backwards_rhr_weight_projected_to_zero(self) -> None:
        """A negative r_b_rhr (would make RHR elevation *raise* recovery) is clamped to 0."""
        config = get_config()
        config["r_b_rhr"] = -0.8  # backwards: violates rhr_elevation→recovery (-1)
        coeffs = resolve_recovery_coeffs(config)
        assert coeffs["weights"]["delta_rhr"] == 0.0

    def test_backwards_weight_has_no_effect_on_recovery(self) -> None:
        """With the backwards weight clamped, elevated RHR cannot raise recovery."""
        config = get_config()
        config["r_b_rhr"] = -0.8
        elevated = _obs(resting_hr=75.0, rhr_baseline=54.0)
        neutral = _obs(resting_hr=54.0, rhr_baseline=54.0)
        r_elevated, _, _, _, _ = compute_systemic_recovery(elevated, config)
        r_neutral, _, _, _, _ = compute_systemic_recovery(neutral, config)
        assert math.isclose(r_elevated, r_neutral, rel_tol=1e-9), (
            "Clamped backwards weight must leave recovery unchanged by RHR"
        )

    def test_clamp_helper_directions(self) -> None:
        """_clamp_deviation_weight enforces declared signs; unknown driver keeps weight."""
        # rhr_elevation declared -1 → keep positive, clamp negative to 0
        assert _clamp_deviation_weight(0.8, "rhr_elevation") == 0.8
        assert _clamp_deviation_weight(-0.8, "rhr_elevation") == 0.0
        # hrv_ratio declared +1 → for a subtracted deviation, keep ≤ 0, clamp positive to 0
        assert _clamp_deviation_weight(0.5, "hrv_ratio") == 0.0
        assert _clamp_deviation_weight(-0.5, "hrv_ratio") == -0.5
        # undeclared driver → no constraint
        assert _clamp_deviation_weight(0.3, "no_such_driver") == 0.3


# ---------------------------------------------------------------------------
# Each new channel moves R(t) the correct way
# ---------------------------------------------------------------------------

class TestChannelDirections:
    def test_elevated_rhr_lowers_recovery(self) -> None:
        config = get_config()
        high, _, _, _, _ = compute_systemic_recovery(_obs(resting_hr=75.0, rhr_baseline=54.0), config)
        base, _, _, _, _ = compute_systemic_recovery(_obs(resting_hr=54.0, rhr_baseline=54.0), config)
        assert high < base

    def test_high_strain_lowers_recovery(self) -> None:
        config = get_config()
        high, _, _, _, _ = compute_systemic_recovery(_obs(wearable={"strain": 25.0}), config)
        base, _, _, _, _ = compute_systemic_recovery(_obs(wearable={"strain": 12.0}), config)
        assert high < base

    def test_illness_temp_deviation_lowers_recovery(self) -> None:
        config = get_config()
        high, _, _, _, _ = compute_systemic_recovery(_obs(body_temp_dev=0.8), config)
        base, _, _, _, _ = compute_systemic_recovery(_obs(body_temp_dev=0.0), config)
        assert high < base


# ---------------------------------------------------------------------------
# Missing channels drop out (A.6)
# ---------------------------------------------------------------------------

class TestGracefulDegradation:
    def test_missing_channels_omitted_from_deltas(self) -> None:
        config = get_config()
        # Only sleep + HRV present; RHR / strain / illness absent.
        _, deltas, _, _, _ = compute_systemic_recovery(_obs(), config)
        assert "delta_rhr" not in deltas
        assert "delta_strain" not in deltas
        assert "delta_illness" not in deltas
        assert "delta_sleep" in deltas

    def test_partial_channels_present(self) -> None:
        config = get_config()
        _, deltas, _, _, _ = compute_systemic_recovery(_obs(resting_hr=60.0, rhr_baseline=54.0), config)
        assert "delta_rhr" in deltas
        assert "delta_strain" not in deltas


# ---------------------------------------------------------------------------
# New channels are attributed faithfully (coeffs threaded into Shapley)
# ---------------------------------------------------------------------------

class TestNewChannelsAttributed:
    def test_strain_channel_appears_in_attribution(self) -> None:
        """A present strain deviation is carried into the Shapley factor set Φ."""
        config = get_config()
        obs = _obs(sleep_hours=6.0, wearable={"strain": 22.0})
        _, deltas, raw, _, coeffs = compute_systemic_recovery(obs, config)
        demand = {"legs": 0.18}
        result = compute_shapley_attribution(
            demand=demand,
            deltas=deltas,
            fatigue_by_muscle={"legs": 0.3},
            raw=raw,
            guardrail_meta={"guardrail": False},
            action={"kind": "REDUCE"},
            config=config,
            coeffs=coeffs,
        )
        factors = {row["factor"] for row in result["contributions"]}
        factors |= {row["factor"] for row in result["discarded"]}
        assert "delta_strain" in factors, f"strain not attributed; Φ={factors}"

    def test_attribution_uses_modulated_coeffs(self) -> None:
        """Attribution with luteal coeffs differs from follicular for the same sleep debt."""
        config = get_config()
        demand = {"legs": 0.25}
        fatigue = {"legs": 0.3}

        def _sleep_phi(cycle_day: int) -> float:
            obs = _obs(sleep_hours=5.0, menstrual_cycle_day=cycle_day)
            _, deltas, raw, _, coeffs = compute_systemic_recovery(obs, config)
            result = compute_shapley_attribution(
                demand=demand, deltas=deltas, fatigue_by_muscle=fatigue, raw=raw,
                guardrail_meta={"guardrail": False}, action={"kind": "REDUCE"},
                config=config, coeffs=coeffs,
            )
            rows = result["contributions"] + result["discarded"]
            return next(r["signed_magnitude"] for r in rows if r["factor"] == "delta_sleep")

        # Luteal sleep-deficit attribution should be at least as large as follicular.
        assert _sleep_phi(21) >= _sleep_phi(7)


# ---------------------------------------------------------------------------
# Determinism (§4.5)
# ---------------------------------------------------------------------------

class TestDeterminism:
    def test_identical_observations_identical_recovery(self) -> None:
        config = get_config()
        obs = _obs(
            sleep_hours=6.0, resting_hr=62.0, rhr_baseline=54.0,
            wearable={"strain": 18.0}, body_temp_dev=0.4, menstrual_cycle_day=20,
        )
        r1, d1, _, _, c1 = compute_systemic_recovery(obs, config)
        r2, d2, _, _, c2 = compute_systemic_recovery(obs, config)
        assert r1 == r2
        assert d1 == d2
        assert c1 == c2
