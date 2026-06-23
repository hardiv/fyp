"""Integration: per-user cycle sensitivity β_phase is learned via /v1/outcome and consumed by
/v1/recommend (§7/R5 wiring).

Mirrors the sleep-need wiring contract: the recommend call records the morning context, the
outcome call drives the estimator from the supervising ``morning_recovery`` on luteal,
sleep-deficit days, and a subsequent recommend reflects the personalised β_phase through the
recovery-axis modulation. A cold user (no history) sits at the population prior and so reproduces
the catalogue behaviour exactly.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from sculpt_api.api.app import app
from sculpt_api.api.store import get_cycle_sensitivity_estimator, reset_dynamic_state
from sculpt_api.kb.config import get_config

# Luteal day with a clear sleep deficit — the only regime where β_phase is identifiable.
_LUTEAL_DAY = 19
_DEFICIT_SLEEP_H = 5.5


def _recommend_body(user: str, day: int) -> dict:
    return {
        "user_id": user,
        "day": day,
        "observations": {
            "sleep_hours": _DEFICIT_SLEEP_H,
            "menstrual_cycle_day": _LUTEAL_DAY,
        },
        "plan": [
            {
                "id": "s1",
                "exercise_id": "plank",
                "planned_intensity": 0.6,
                "planned_sets": 4,
                "planned_reps": 5,
            }
        ],
        "session_progress": {"completed": []},
    }


def test_cycle_sensitivity_learns_and_is_consumed() -> None:
    reset_dynamic_state()
    client = TestClient(app)
    user = "u_cycle_loop"

    prior = get_cycle_sensitivity_estimator(user, get_config()).sensitivity()

    last_beta = prior
    for day in range(1, 26):
        assert client.post("/v1/recommend", json=_recommend_body(user, day)).status_code == 200
        # Recovery comes in below the follicular prediction on these luteal-deficit days, evidence
        # of genuine cycle sensitivity; the estimator should raise β_phase toward the user's truth.
        out = client.post(
            "/v1/outcome",
            json={"user_id": user, "day": day, "morning_recovery": 0.45, "session_end": True},
        )
        assert out.status_code == 200
        last_beta = out.json()["updated"]["cycle_sensitivity"]

    # β_phase moved decisively above the weak population prior (personalisation did the work).
    assert last_beta > prior + 0.1

    # The learned sensitivity is persisted and consumed: a luteal-deficit recommend for the trained
    # user yields lower systemic recovery than the same request from a cold (prior) user.
    trained_R = client.post("/v1/recommend", json=_recommend_body(user, 26)).json()[
        "readiness"
    ]["systemic_R"]
    cold_R = client.post("/v1/recommend", json=_recommend_body("u_cycle_cold", 1)).json()[
        "readiness"
    ]["systemic_R"]
    assert trained_R < cold_R
