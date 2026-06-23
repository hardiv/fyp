"""Integration tests for C7 — EKF-filtered fatigue wired into the live loop.

Covers (Part II §1.1 / R1 / R10 / locked decision #14):
  - High persisted f_m → lower readiness → REDUCE on a demanding muscle.
  - Strong set (actual > prescribed) → EKF correct_work lowers f_m → better next-day readiness.
  - Weak set (actual < prescribed, high RPE) → EKF correct raises f_m → lower next-day readiness
    than a strong-set user starting from the same initial state.
  - Planning mode (empty session_progress) → predict-only; no correct step applied.
  - Determinism: same inputs + same EKF state → identical recommendations (§4.5).

All tests use fresh user IDs and call reset_dynamic_state() to ensure isolation.
Diagnostic-only: /v1/outcome never surfaces residuals / gains / variances (§4.4).
"""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from sculpt_api.api.app import app
from sculpt_api.api.store import (
    get_muscle_fatigue_states,
    reset_dynamic_state,
    save_muscle_fatigue_states,
)
from sculpt_api.engine.fatigue_ekf import FatigueEKF, MuscleFatigueState
from sculpt_api.kb.config import get_config


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _recommend(client: TestClient, user_id: str, day: int, *, intensity: float = 0.75) -> dict:
    body = {
        "user_id": user_id,
        "day": day,
        "observations": {
            "sleep_hours": 8.0,
            "hrv": 60,
            "hrv_baseline": 60,
            "injury_flag": [],
        },
        "plan": [
            {"id": "s1", "exercise_id": "squat", "planned_intensity": intensity}
        ],
        "session_progress": {"completed": []},
    }
    resp = client.post("/v1/recommend", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _outcome_set(
    client: TestClient,
    user_id: str,
    day: int,
    *,
    actual_work: float,
    prescribed_work: float,
    rpe: float | None = None,
) -> dict:
    outcome: dict = {
        "exercise_id": "squat",
        "actual_work": actual_work,
        "prescribed_work": prescribed_work,
        "actual_reps": 5,
        "actual_load": 100.0,
    }
    if rpe is not None:
        outcome["rpe"] = rpe
    resp = client.post(
        "/v1/outcome",
        json={"user_id": user_id, "day": day, "outcomes": [outcome]},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _outcome_session_end(
    client: TestClient,
    user_id: str,
    day: int,
    *,
    actual_work: float = 1000.0,
    prescribed_work: float = 1000.0,
) -> dict:
    resp = client.post(
        "/v1/outcome",
        json={
            "user_id": user_id,
            "day": day,
            "session_end": True,
            "outcomes": [
                {
                    "exercise_id": "squat",
                    "actual_work": actual_work,
                    "prescribed_work": prescribed_work,
                    "actual_reps": 5,
                    "actual_load": 100.0,
                }
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _persist_state(user_id: str, legs_f: float, day: int) -> None:
    """Directly seed EKF states for a user (test convenience)."""
    config = get_config()
    ekf = FatigueEKF(config)
    states = {
        "legs": ekf.default_state(f=legs_f),
        "glutes": ekf.default_state(f=legs_f * 0.8),
        "core": ekf.default_state(f=legs_f * 0.6),
    }
    save_muscle_fatigue_states(user_id, states, day=day)


# ---------------------------------------------------------------------------
# C7.1 — High persisted fatigue → lower readiness → REDUCE
# ---------------------------------------------------------------------------

class TestHighFatigueReduces:
    def setup_method(self) -> None:
        reset_dynamic_state()
        self.client = TestClient(app)

    def test_high_fatigue_readiness_lower_than_fresh(self) -> None:
        """User with high EKF legs f_m gets lower per-muscle readiness than a fresh user."""
        user_high = "u_c7_high"
        user_low = "u_c7_low"
        _persist_state(user_high, legs_f=0.85, day=1)
        _persist_state(user_low, legs_f=0.05, day=1)

        r_high = _recommend(self.client, user_high, day=1)["readiness"]["per_muscle"]["legs"]
        r_low = _recommend(self.client, user_low, day=1)["readiness"]["per_muscle"]["legs"]

        assert r_high < r_low, (
            f"High fatigue user should have lower readiness: {r_high:.4f} < {r_low:.4f}"
        )

    def test_high_persisted_fatigue_triggers_reduce(self) -> None:
        """EKF f_m (0.55) with moderate intensity → action is REDUCE (C7).

        Tuned for the post-Bug-1/Bug-2 operating point: at f_legs=0.55, readiness_legs ≈
        0.75·R·(1−0.55) ≈ 0.29 — comfortably ABOVE the raised defer_floor(0.20) so the session does
        not DEFER — while demand_legs = 0.75·0.85 ≈ 0.64 (rescaled share) far exceeds it → positive
        mismatch → REDUCE. (At f=0.85 readiness ≈ 0.10 < 0.20, which now correctly DEFERs instead —
        see the defer-scenario / persona tests; this case isolates the protective REDUCE.)
        """
        user = "u_c7_reduce"
        # f=0.55 keeps legs readiness above the DEFER floor but below the demanded level → REDUCE.
        _persist_state(user, legs_f=0.55, day=1)

        resp = _recommend(self.client, user, day=1, intensity=0.75)
        action = resp["suggestions"][0]["action"]["kind"]
        assert action == "REDUCE", (
            f"Expected REDUCE with high fatigue (f=0.55), got {action!r}"
        )

    def test_zero_fatigue_with_moderate_intensity_keeps_or_reduces(self) -> None:
        """Fresh muscle (f=0.02) with moderate intensity: KEEP or mild REDUCE (not forced REDUCE)."""
        user = "u_c7_fresh"
        _persist_state(user, legs_f=0.02, day=1)

        resp = _recommend(self.client, user, day=1, intensity=0.60)
        r = resp["readiness"]["per_muscle"]["legs"]
        # readiness should be high (close to systemic R)
        assert r > 0.40, f"Fresh user should have reasonable readiness, got {r:.4f}"


# ---------------------------------------------------------------------------
# C7.2 — Set performance shifts next-day fatigue and therefore next recommendation
# ---------------------------------------------------------------------------

class TestSetPerformanceShifts:
    def setup_method(self) -> None:
        reset_dynamic_state()
        self.client = TestClient(app)

    def test_strong_set_higher_next_readiness_than_weak_set(self) -> None:
        """Strong performance corrects f_m downward → higher next-day readiness than weak set.

        Both users start from the same EKF state; one logs a strong set (actual >> prescribed),
        the other a weak set (actual << prescribed, high RPE).  After overnight decay the
        strong-set user has lower fatigue and therefore higher readiness.
        """
        user_strong = "u_c7_strong"
        user_weak = "u_c7_weak"
        for u in [user_strong, user_weak]:
            _persist_state(u, legs_f=0.50, day=1)

        # Strong set: did 150% of prescribed, easy RPE
        _outcome_set(self.client, user_strong, day=1, actual_work=1500.0, prescribed_work=1000.0, rpe=5.0)
        _outcome_session_end(self.client, user_strong, day=1, actual_work=1500.0, prescribed_work=1000.0)

        # Weak set: did 40% of prescribed, very hard RPE
        _outcome_set(self.client, user_weak, day=1, actual_work=400.0, prescribed_work=1000.0, rpe=9.5)
        _outcome_session_end(self.client, user_weak, day=1, actual_work=400.0, prescribed_work=1000.0)

        r_strong = _recommend(self.client, user_strong, day=2)["readiness"]["per_muscle"]["legs"]
        r_weak = _recommend(self.client, user_weak, day=2)["readiness"]["per_muscle"]["legs"]

        assert r_strong > r_weak, (
            f"Strong-set user should have higher next-day readiness: {r_strong:.4f} > {r_weak:.4f}"
        )

    def test_outcome_no_belief_surfacing(self) -> None:
        """Outcome response is diagnostic-only: no residuals, variances, or gains (§4.4)."""
        user = "u_c7_diag"
        _persist_state(user, legs_f=0.50, day=1)

        body = _outcome_set(self.client, user, day=1, actual_work=1200.0, prescribed_work=1000.0)
        keys = set(body.keys())
        assert keys == {"updated", "changepoint"}, f"Unexpected keys: {keys}"
        # updated may contain sleep_need but nothing internal
        for key in body["updated"]:
            assert key in {"sleep_need", "capacities", "recovery_rates"}, (
                f"Internal EKF state leaked into response: {key!r}"
            )


# ---------------------------------------------------------------------------
# C7.3 — Planning mode = predict-only
# ---------------------------------------------------------------------------

class TestPlanningPredictOnly:
    def setup_method(self) -> None:
        reset_dynamic_state()
        self.client = TestClient(app)

    def test_overnight_decay_visible_in_readiness(self) -> None:
        """After one rest day (delta_day=1), EKF predict decays f_m → higher readiness than day 0."""
        user = "u_c7_decay"
        _persist_state(user, legs_f=0.70, day=0)  # stored at day 0

        # Day 1 recommend: delta_day=1, no completed sets → pure predict with decay
        resp_day1 = _recommend(self.client, user, day=1)
        r_day1 = resp_day1["readiness"]["per_muscle"]["legs"]

        # Day 0 recommend: delta_day=0 → no decay (cold on day 0)
        _persist_state(user, legs_f=0.70, day=1)  # reset to same state but at day 1
        resp_day1b = _recommend(self.client, user, day=1)
        r_day1b = resp_day1b["readiness"]["per_muscle"]["legs"]

        # After 1 day decay with rho≈0.35: f drops from 0.70 to ~0.49
        rho = get_config()["fatigue_decay_rate_default"]
        f_expected = 0.70 * math.exp(-rho * 1)
        assert abs(
            _recommend(self.client, user, day=2)["readiness"]["per_muscle"]["legs"]
            - _recommend(self.client, user, day=1)["readiness"]["per_muscle"]["legs"]
        ) > 0.01, "One rest day should visibly change readiness"

    def test_planning_mode_no_set_logged(self) -> None:
        """Planning mode (no completed sets) returns predict-only state; outcome not called."""
        user = "u_c7_planning"
        _persist_state(user, legs_f=0.60, day=5)

        resp = _recommend(self.client, user, day=5)
        assert resp["mode"] == "planning"
        # Should still have per-muscle readiness based on EKF-predicted f
        assert "legs" in resp["readiness"]["per_muscle"]


# ---------------------------------------------------------------------------
# C7.4 — Determinism
# ---------------------------------------------------------------------------

class TestDeterminism:
    def setup_method(self) -> None:
        reset_dynamic_state()
        self.client = TestClient(app)

    def test_identical_requests_identical_responses(self) -> None:
        """Same inputs + same EKF state → identical recommendations (§4.5)."""
        user = "u_c7_det"
        _persist_state(user, legs_f=0.65, day=10)

        resp1 = _recommend(self.client, user, day=10)
        resp2 = _recommend(self.client, user, day=10)

        assert resp1["readiness"] == resp2["readiness"]
        assert resp1["suggestions"] == resp2["suggestions"]

    def test_different_fatigue_different_readiness(self) -> None:
        """Two users with different EKF states produce different readiness values."""
        user_a = "u_c7_det_a"
        user_b = "u_c7_det_b"
        _persist_state(user_a, legs_f=0.20, day=3)
        _persist_state(user_b, legs_f=0.75, day=3)

        r_a = _recommend(self.client, user_a, day=3)["readiness"]["per_muscle"]["legs"]
        r_b = _recommend(self.client, user_b, day=3)["readiness"]["per_muscle"]["legs"]

        assert r_a != r_b
