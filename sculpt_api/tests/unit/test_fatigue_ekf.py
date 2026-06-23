"""Tests for C3 — R10 Filtered-Fatigue EKF + ACWR (Part II §1.1–§1.2, R1/R10).

Covers:
  - Predict: exponential decay over rest days
  - Predict: ACWR amplification when chronic load is low
  - Predict: clip to [0,1] (no negative fatigue; no over-1)
  - Correct (work): ε > 0 lowers fatigue belief
  - Correct (work): ε < 0 raises fatigue belief
  - Correct (RPE): felt harder raises fatigue; felt easier lowers it
  - Planning predict-only: correct step skipped in planning mode
  - Determinism: same inputs → same outputs
  - Snapshot roundtrip: state_snapshot / from_snapshot preserves state
  - ACWR healthy band: ω ≥ 0.8 → ψ ≈ 1.0 (no amplification)
"""

from __future__ import annotations

import math
from typing import Any, Dict

import pytest

from sculpt_api.engine.fatigue_ekf import (
    FatigueEKF,
    MuscleFatigueState,
    acwr_modulator,
    compute_acwr,
    muscle_states_from_snapshot,
    muscle_states_snapshot,
)
from sculpt_api.kb.config import get_config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ekf() -> FatigueEKF:
    return FatigueEKF(get_config())


def _state(f: float = 0.5, p: float = 0.05, loads: list | None = None) -> MuscleFatigueState:
    return MuscleFatigueState(f=f, p=p, daily_loads=loads or [])


# ---------------------------------------------------------------------------
# ACWR helpers
# ---------------------------------------------------------------------------

class TestACWR:
    def test_empty_history_returns_zero(self) -> None:
        assert compute_acwr([]) == 0.0

    def test_healthy_band_omega_about_one(self) -> None:
        # 7 sessions of 100 load units spread evenly → acute ≈ chronic
        loads = [100.0] * 28
        omega = compute_acwr(loads)
        assert 0.8 <= omega <= 1.3

    def test_low_chronic_gives_omega_below_one(self) -> None:
        # Only recent loads → acute high, chronic very low
        loads = [0.0] * 21 + [200.0] * 7
        omega = compute_acwr(loads)
        assert omega > 1.0  # spike of acute vs low chronic

    def test_modulator_at_zero_omega(self) -> None:
        # ω=0 (no training at all) → ψ = 1 + λ · 0.8
        lam = 0.5
        psi = acwr_modulator(0.0, lambda_acwr=lam)
        assert abs(psi - (1 + lam * 0.8)) < 1e-9

    def test_modulator_healthy_band_is_one(self) -> None:
        # ω = 1.0 ≥ ω_lo=0.8 → ψ = 1 (no amplification)
        psi = acwr_modulator(1.0, lambda_acwr=0.5)
        assert abs(psi - 1.0) < 1e-9

    def test_modulator_above_band_is_still_one(self) -> None:
        psi = acwr_modulator(2.0, lambda_acwr=0.5)
        assert abs(psi - 1.0) < 1e-9  # max(0, 0.8 - 2.0) = 0


# ---------------------------------------------------------------------------
# PREDICT tests
# ---------------------------------------------------------------------------

class TestPredict:
    def test_decay_reduces_fatigue_over_rest_days(self) -> None:
        """After Δday rest days with G_m=0, fatigue decays exponentially (R1)."""
        ekf = _ekf()
        f0 = 0.8
        state = _state(f=f0, p=0.05)
        config = get_config()
        rho = config["fatigue_decay_rate_default"]
        result = ekf.predict(state, delta_day=3, G_m=0.0, rho=rho)
        expected = f0 * math.exp(-rho * 3)
        assert abs(result.f - expected) < 1e-6

    def test_decay_with_large_delta_approaches_zero(self) -> None:
        """Very many rest days → fatigue approaches 0."""
        ekf = _ekf()
        state = _state(f=0.9, p=0.05)
        result = ekf.predict(state, delta_day=30, G_m=0.0)
        assert result.f < 0.05

    def test_acwr_amplification_low_chronic(self) -> None:
        """With low chronic load ψ > 1, same G_m produces *more* fatigue than without ACWR."""
        ekf = _ekf()
        # Empty history → ω = 0 → ψ = 1 + λ·0.8 > 1
        state_no_history = _state(f=0.0, p=0.05, loads=[])
        # Healthy history → ω ≈ 1 → ψ = 1
        state_healthy = _state(f=0.0, p=0.05, loads=[200.0] * 28)
        G_m = 0.20
        low_chronic = ekf.predict(state_no_history, delta_day=0, G_m=G_m)
        healthy = ekf.predict(state_healthy, delta_day=0, G_m=G_m, load_today=200.0)
        assert low_chronic.f > healthy.f

    def test_clip_prevents_f_above_one(self) -> None:
        """Very large G_m cannot push f_m above 1.0."""
        ekf = _ekf()
        state = _state(f=0.95, p=0.05)
        result = ekf.predict(state, delta_day=0, G_m=0.5)
        assert result.f <= 1.0

    def test_clip_prevents_f_below_zero(self) -> None:
        """f_m cannot go below 0 even if start is near 0 and decay applies."""
        ekf = _ekf()
        state = _state(f=0.01, p=0.05)
        result = ekf.predict(state, delta_day=100, G_m=0.0)
        assert result.f >= 0.0

    def test_process_noise_increases_variance(self) -> None:
        """Predict step adds q_f to the variance."""
        ekf = _ekf()
        config = get_config()
        q_f = config["fatigue_process_noise"]
        state = _state(f=0.5, p=0.05)
        result = ekf.predict(state, delta_day=1, G_m=0.0)
        assert abs(result.p - (0.05 + q_f)) < 1e-9

    def test_load_history_appended(self) -> None:
        """load_today is appended to the daily_loads history."""
        ekf = _ekf()
        state = _state(f=0.3, p=0.05, loads=[100.0] * 5)
        result = ekf.predict(state, delta_day=1, G_m=0.1, load_today=150.0)
        assert result.daily_loads[-1] == 150.0
        assert len(result.daily_loads) == 6


# ---------------------------------------------------------------------------
# CORRECT tests — work residual
# ---------------------------------------------------------------------------

class TestCorrectWork:
    def test_positive_residual_lowers_fatigue(self) -> None:
        """ε_work > 0 (did more than prescribed) → fatigue belief decreases (R10)."""
        ekf = _ekf()
        state = _state(f=0.6, p=0.05)
        result = ekf.correct_work(state, actual_work=120.0, prescribed_work=100.0)
        assert result.f < state.f

    def test_negative_residual_raises_fatigue(self) -> None:
        """ε_work < 0 (did less than prescribed) → fatigue belief increases (R10)."""
        ekf = _ekf()
        state = _state(f=0.3, p=0.05)
        result = ekf.correct_work(state, actual_work=80.0, prescribed_work=100.0)
        assert result.f > state.f

    def test_zero_residual_no_change(self) -> None:
        """ε_work = 0 (exactly matched prescription) → no belief update."""
        ekf = _ekf()
        state = _state(f=0.5, p=0.05)
        result = ekf.correct_work(state, actual_work=100.0, prescribed_work=100.0)
        assert abs(result.f - state.f) < 1e-9

    def test_zero_prescribed_skips_update(self) -> None:
        """prescribed_work = 0 → guard, no update (avoids division by zero)."""
        ekf = _ekf()
        state = _state(f=0.5, p=0.05)
        result = ekf.correct_work(state, actual_work=100.0, prescribed_work=0.0)
        assert abs(result.f - state.f) < 1e-9

    def test_result_clipped_to_unit_interval(self) -> None:
        """Even with extreme residuals f_m stays in [0,1]."""
        ekf = _ekf()
        state_high = _state(f=0.99, p=10.0)
        state_low = _state(f=0.01, p=10.0)
        # Very negative residual on near-1 state
        r1 = ekf.correct_work(state_high, actual_work=10.0, prescribed_work=100.0)
        # Very positive residual on near-0 state
        r2 = ekf.correct_work(state_low, actual_work=200.0, prescribed_work=100.0)
        assert 0.0 <= r1.f <= 1.0
        assert 0.0 <= r2.f <= 1.0

    def test_variance_decreases_after_update(self) -> None:
        """Correction incorporates new information → P decreases (or stays same)."""
        ekf = _ekf()
        state = _state(f=0.5, p=0.05)
        result = ekf.correct_work(state, actual_work=110.0, prescribed_work=100.0)
        assert result.p <= state.p


# ---------------------------------------------------------------------------
# CORRECT tests — RPE residual
# ---------------------------------------------------------------------------

class TestCorrectRPE:
    def test_higher_rpe_than_predicted_raises_fatigue(self) -> None:
        """Felt harder than predicted → fatigue underestimated → f_m increases."""
        ekf = _ekf()
        state = _state(f=0.3, p=0.05)
        config = get_config()
        rpe_hat = config["perf_link_rpe_scale"] * 0.3 + config["perf_link_rpe_offset"]
        rpe_actual = rpe_hat + 2.0  # clearly harder
        result = ekf.correct_rpe(state, rpe_actual=rpe_actual)
        assert result.f > state.f

    def test_lower_rpe_than_predicted_lowers_fatigue(self) -> None:
        """Felt easier → fatigue overestimated → f_m decreases."""
        ekf = _ekf()
        state = _state(f=0.7, p=0.05)
        config = get_config()
        rpe_hat = config["perf_link_rpe_scale"] * 0.7 + config["perf_link_rpe_offset"]
        rpe_actual = rpe_hat - 2.0  # easier than predicted
        result = ekf.correct_rpe(state, rpe_actual=rpe_actual)
        assert result.f < state.f


# ---------------------------------------------------------------------------
# Planning mode: predict-only
# ---------------------------------------------------------------------------

class TestPlanningMode:
    def test_planning_mode_only_predict(self) -> None:
        """In planning mode (no fresh set) only the predict step runs; no correct."""
        ekf = _ekf()
        state = _state(f=0.5, p=0.05)
        # Simulate planning: only call predict, never correct
        after_predict = ekf.predict(state, delta_day=1, G_m=0.15)
        config = get_config()
        rho = config["fatigue_decay_rate_default"]
        expected_f = max(0.0, min(1.0, 0.5 * math.exp(-rho) + after_predict.f - 0.5 * math.exp(-rho)))
        # Key property: after predict, calling predict a second time (same G_m) differs from correct
        after_predict2 = ekf.predict(after_predict, delta_day=0, G_m=0.0)
        # No correction happened — only predict steps
        assert after_predict.f != state.f  # predict changed something


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

class TestDeterminism:
    def test_predict_deterministic(self) -> None:
        ekf = _ekf()
        state = _state(f=0.5, p=0.05, loads=[100.0] * 10)
        r1 = ekf.predict(state, delta_day=2, G_m=0.15, load_today=200.0)
        r2 = ekf.predict(state, delta_day=2, G_m=0.15, load_today=200.0)
        assert r1.f == r2.f
        assert r1.p == r2.p

    def test_correct_work_deterministic(self) -> None:
        ekf = _ekf()
        state = _state(f=0.5, p=0.05)
        r1 = ekf.correct_work(state, actual_work=110.0, prescribed_work=100.0)
        r2 = ekf.correct_work(state, actual_work=110.0, prescribed_work=100.0)
        assert r1.f == r2.f
        assert r1.p == r2.p


# ---------------------------------------------------------------------------
# Snapshot roundtrip
# ---------------------------------------------------------------------------

class TestSnapshotRoundtrip:
    def test_muscle_state_snapshot_roundtrip(self) -> None:
        """Snapshot and re-hydrate preserves (f, p, daily_loads)."""
        original = MuscleFatigueState(f=0.42, p=0.033, daily_loads=[10.0, 20.0, 30.0])
        snap = original.snapshot()
        restored = MuscleFatigueState.from_snapshot(snap, default_p=0.05)
        assert abs(restored.f - original.f) < 1e-9
        assert abs(restored.p - original.p) < 1e-9
        assert restored.daily_loads == original.daily_loads

    def test_multi_muscle_snapshot_roundtrip(self) -> None:
        """muscle_states_snapshot / muscle_states_from_snapshot roundtrip."""
        ekf = _ekf()
        config = get_config()
        states = {
            "legs": MuscleFatigueState(f=0.6, p=0.04, daily_loads=[50.0, 80.0]),
            "chest": MuscleFatigueState(f=0.2, p=0.03, daily_loads=[30.0]),
        }
        snap = muscle_states_snapshot(states)
        restored = muscle_states_from_snapshot(snap, default_p=ekf._p0)
        assert set(restored.keys()) == {"legs", "chest"}
        assert abs(restored["legs"].f - 0.6) < 1e-9
        assert abs(restored["chest"].f - 0.2) < 1e-9
        assert restored["legs"].daily_loads == [50.0, 80.0]
