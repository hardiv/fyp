"""Integration tests for C-POOL — R2 recovery-rate pooling wired into the live loop.

Covers (Part II §1.4 / R2 / R10):
  - Cold-start: a user with no learned rate uses the EKF ``rho_default`` in the predict step, so the
    recommend path is byte-identical to pre-R2 behaviour (overnight decay matches exp(-rho_default)).
  - Learning: feeding rest-gap innovations via /v1/outcome across genuine rest gaps moves the pooled
    ρ_m^u away from the default, and the recommend-path predict consumes the learned rate (a
    slow-recovery user decays less over a rest day than a default-rate user).
  - Diagnostic-only (§4.4): the outcome response surfaces recovery_rates (posterior means) but never
    variances / innovations / gains.

Isolation: fresh user IDs + reset_dynamic_state() (also clears the process-wide pooler).
"""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from sculpt_api.api.app import app
from sculpt_api.api.store import (
    get_recovery_pooler,
    reset_dynamic_state,
    save_muscle_fatigue_states,
)
from sculpt_api.engine.fatigue_ekf import FatigueEKF
from sculpt_api.kb.config import get_config


def _recommend(client, user_id, day, *, intensity=0.75):
    body = {
        "user_id": user_id,
        "day": day,
        "observations": {"sleep_hours": 8.0, "hrv": 60, "hrv_baseline": 60, "injury_flag": []},
        "plan": [{"id": "s1", "exercise_id": "squat", "planned_intensity": intensity}],
        "session_progress": {"completed": []},
    }
    resp = client.post("/v1/recommend", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _seed(user_id, legs_f, day):
    cfg = get_config()
    ekf = FatigueEKF(cfg)
    save_muscle_fatigue_states(user_id, {"legs": ekf.default_state(f=legs_f)}, day=day)


class TestColdStartUsesDefault:
    def setup_method(self):
        reset_dynamic_state()
        self.client = TestClient(app)

    def test_overnight_decay_matches_rho_default(self):
        """No learned rate ⇒ predict uses rho_default; one rest day decays f by exp(-rho_default)."""
        cfg = get_config()
        rho = cfg["fatigue_decay_rate_default"]
        user = "u_pool_cold"
        _seed(user, legs_f=0.70, day=0)
        # Day 1: delta_day=1, planning mode (predict-only). f_legs ≈ 0.70*exp(-rho).
        r1 = _recommend(self.client, user, day=1)["readiness"]["per_muscle"]["legs"]
        # Reconstruct what readiness implies about f via a second user seeded at the expected f.
        f_expected = 0.70 * math.exp(-rho)
        _seed("u_pool_ref", legs_f=f_expected, day=1)
        r_ref = _recommend(self.client, "u_pool_ref", day=1)["readiness"]["per_muscle"]["legs"]
        assert r1 == pytest.approx(r_ref, abs=1e-6)

    def test_pooler_untouched_means_default(self):
        cfg = get_config()
        pooler = get_recovery_pooler(cfg)
        assert not pooler.has_estimate("nobody")
        assert pooler.rho("nobody", "legs", default=cfg["fatigue_decay_rate_default"]) == cfg[
            "fatigue_decay_rate_default"
        ]


class TestLearnsRateFromRestGaps:
    def setup_method(self):
        reset_dynamic_state()
        self.client = TestClient(app)

    def _fast_recovery_session(self, user, day):
        """Log a session whose corrected fatigue drops BELOW the default-rate decay ⇒ the muscle
        recovered faster than ρ_default assumed, so the inferred rest-gap rate is ABOVE the default.

        Strong work (actual > prescribed) lowers ``f_m`` via the work-residual correct step; with no
        intervening load the corrected ``f_after`` < the predicted decay ⇒ a clean, non-saturating
        fast-recovery rest-gap innovation.
        """
        return self.client.post(
            "/v1/outcome",
            json={
                "user_id": user,
                "day": day,
                "session_end": True,
                "outcomes": [
                    {
                        "exercise_id": "squat",
                        "actual_work": 1200.0,     # above prescribed ⇒ less fatigue than expected
                        "prescribed_work": 1000.0,
                        "actual_reps": 5,
                        "actual_load": 100.0,
                    }
                ],
            },
        ).json()

    def test_learns_above_default_and_surfaces_rate(self):
        cfg = get_config()
        rho_default = cfg["fatigue_decay_rate_default"]
        user = "u_pool_fast"
        _seed(user, legs_f=0.6, day=0)
        body = None
        for day in (3, 6, 9):
            body = self._fast_recovery_session(user, day)
            # re-seed legs high again so each gap presents a fresh fast-recovery signal
            _seed(user, legs_f=0.6, day=day)
        pooler = get_recovery_pooler(cfg)
        assert pooler.has_estimate(user)
        learned = pooler.rho(user, "legs", default=rho_default)
        # A muscle that consistently recovers faster than assumed ⇒ inferred rate above the default.
        assert learned > rho_default
        # The outcome response surfaced the learned rate (posterior mean).
        assert "recovery_rates" in body["updated"]
        assert body["updated"]["recovery_rates"]["legs"] == pytest.approx(
            round(learned, 6), abs=1e-6
        )

    def test_learned_rate_changes_predict_path(self):
        """A learned FAST rate ⇒ more overnight decay than a default-rate user from the same f."""
        cfg = get_config()
        user_fast = "u_pool_fast2"
        _seed(user_fast, legs_f=0.6, day=0)
        for day in (3, 6, 9, 12):
            self._fast_recovery_session(user_fast, day)
            _seed(user_fast, legs_f=0.6, day=day)
        pooler = get_recovery_pooler(cfg)
        learned = pooler.rho(user_fast, "legs", default=cfg["fatigue_decay_rate_default"])
        assert learned > cfg["fatigue_decay_rate_default"]

        # Seed both the learned-rate user and a fresh (default-rate) user at the SAME f, one rest day.
        _seed(user_fast, legs_f=0.5, day=20)
        _seed("u_pool_default", legs_f=0.5, day=20)
        r_fast = _recommend(self.client, user_fast, day=21)["readiness"]["per_muscle"]["legs"]
        r_default = _recommend(self.client, "u_pool_default", day=21)["readiness"]["per_muscle"]["legs"]
        # Faster recovery ⇒ lower residual fatigue ⇒ HIGHER readiness than the default-rate user.
        assert r_fast > r_default

    def test_outcome_response_diagnostic_only(self):
        user = "u_pool_diag"
        _seed(user, legs_f=0.6, day=0)
        body = self._fast_recovery_session(user, day=3)
        assert set(body.keys()) == {"updated", "changepoint"}
        for key in body["updated"]:
            assert key in {"sleep_need", "capacities", "recovery_rates"}, key
        # recovery_rates must be plain floats (means), never (mean, var) pairs or nested belief state.
        for v in body["updated"].get("recovery_rates", {}).values():
            assert isinstance(v, float)
