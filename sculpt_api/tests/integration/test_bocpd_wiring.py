"""Integration — BOCPD surfaced through the live ``/v1/outcome`` ``changepoint`` channel (R8 / §4.4).

A silent recovery-kinetics shift logged across rest gaps eventually trips the pooler's BOCPD; the
outcome response then lists the flagged muscle by NAME in ``changepoint`` (never a run-length
posterior / probability — §4.4 no-belief-surfacing).  A stable history flags nothing.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from sculpt_api.api.app import app
from sculpt_api.api.store import reset_dynamic_state, save_muscle_fatigue_states
from sculpt_api.engine.fatigue_ekf import FatigueEKF
from sculpt_api.kb.config import get_config


def _seed(user, legs_f, day):
    ekf = FatigueEKF(get_config())
    save_muscle_fatigue_states(user, {"legs": ekf.default_state(f=legs_f)}, day=day)


def _session(client, user, day, *, actual_work, injury=False):
    body = {
        "user_id": user,
        "day": day,
        "session_end": True,
        "outcomes": [{
            "exercise_id": "squat",
            "actual_work": actual_work,
            "prescribed_work": 1000.0,
            "actual_reps": 5,
            "actual_load": 100.0,
        }],
    }
    if injury:
        body["injury_flag"] = True
    return client.post("/v1/outcome", json=body).json()


class TestChangepointSignal:
    def setup_method(self):
        reset_dynamic_state()
        self.client = TestClient(app)

    def test_response_shape_has_changepoint_list(self):
        _seed("u_cp_shape", legs_f=0.6, day=0)
        body = _session(self.client, "u_cp_shape", day=3, actual_work=1000.0)
        assert "changepoint" in body
        assert isinstance(body["changepoint"], list)
        # NAMES only — never numbers / belief state (no-belief-surfacing §4.4).
        for entry in body["changepoint"]:
            assert isinstance(entry, str)

    def test_stable_history_flags_no_changepoint(self):
        user = "u_cp_stable"
        _seed(user, legs_f=0.6, day=0)
        last = None
        for day in range(3, 40, 3):
            last = _session(self.client, user, day=day, actual_work=1000.0)
            _seed(user, legs_f=0.6, day=day)
        assert last is not None
        assert last["changepoint"] == []

    def test_silent_kinetics_shift_eventually_flags_muscle(self):
        """Establish a fast-recovery baseline, then silently switch to slow recovery ⇒ BOCPD flags legs."""
        user = "u_cp_shift"
        _seed(user, legs_f=0.6, day=0)
        # Baseline: strong overperformance ⇒ low corrected fatigue ⇒ fast inferred recovery rate.
        day = 3
        for _ in range(25):
            _session(self.client, user, day=day, actual_work=1400.0)
            _seed(user, legs_f=0.6, day=day)
            day += 3
        # Silent shift: underperformance ⇒ high corrected fatigue ⇒ slow inferred recovery rate.
        flagged = False
        for _ in range(15):
            body = _session(self.client, user, day=day, actual_work=650.0)
            _seed(user, legs_f=0.6, day=day)
            day += 3
            if "legs" in body["changepoint"]:
                flagged = True
                break
        assert flagged, "a silent recovery-kinetics shift was never flagged as a change point"
