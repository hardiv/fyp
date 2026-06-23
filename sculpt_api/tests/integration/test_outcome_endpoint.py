"""Integration tests for the /v1/outcome path driving the sleep-need Kalman estimator (§1.5, §4.4).

The estimator is driven by the recovery *outcome* — never a policy reward. These tests exercise the
full loop: a morning ``/v1/recommend`` records context, ``/v1/outcome`` pairs it with
``morning_recovery`` to update the latent need, and a subsequent ``/v1/recommend`` reflects the
personalised need in ``R(t)``.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from sculpt_api.api.app import app
from sculpt_api.api.store import reset_dynamic_state


def _recommend_body(user_id: str, day: int, sleep_hours: float):
    return {
        "user_id": user_id,
        "day": day,
        "observations": {
            "sleep_hours": sleep_hours,
            "hrv": 60,
            "hrv_baseline": 60,
            "injury_flag": [],
        },
        "plan": [
            {
                "id": "set1",
                "exercise_id": "squat",
                "planned_intensity": 0.9,
                "planned_sets": 4,
                "planned_reps": 5,
            }
        ],
        "session_progress": {"completed": []},
    }


def test_outcome_updates_sleep_need_and_feeds_recovery() -> None:
    reset_dynamic_state()
    client = TestClient(app)
    user = "u_sleep_loop"

    # Morning of day 1: recommend records context and uses the prior need (7.5h).
    first = client.post("/v1/recommend", json=_recommend_body(user, 1, 6.0))
    assert first.status_code == 200
    baseline_R = first.json()["readiness"]["systemic_R"]

    # Recovery came in worse than the prior would predict (slept 6.0h, recovered only 0.40):
    # the supervising outcome should RAISE the latent need.
    outcome = client.post(
        "/v1/outcome",
        json={"user_id": user, "day": 1, "morning_recovery": 0.40, "session_end": True},
    )
    assert outcome.status_code == 200
    body = outcome.json()
    assert set(body.keys()) == {"updated", "changepoint"}
    assert body["updated"]["sleep_need"] > 7.5  # need revised upward
    # No-belief-surfacing: posterior means only, no residuals/variances/gains.
    assert set(body["updated"].keys()) <= {
        "sleep_need",
        "cycle_sensitivity",
        "capacities",
        "recovery_rates",
    }

    # Morning of day 2, same poor sleep: the higher need => larger sleep debt => lower R(t).
    second = client.post("/v1/recommend", json=_recommend_body(user, 2, 6.0))
    assert second.status_code == 200
    assert second.json()["readiness"]["systemic_R"] < baseline_R


def test_outcome_without_morning_recovery_is_noop() -> None:
    reset_dynamic_state()
    client = TestClient(app)
    user = "u_sleep_norec"

    client.post("/v1/recommend", json=_recommend_body(user, 1, 7.0))
    outcome = client.post(
        "/v1/outcome",
        json={"user_id": user, "day": 1, "session_end": True},
    )
    assert outcome.status_code == 200
    assert outcome.json() == {"updated": {}, "changepoint": []}


def test_outcome_without_prior_recommend_does_not_crash() -> None:
    reset_dynamic_state()
    client = TestClient(app)
    outcome = client.post(
        "/v1/outcome",
        json={"user_id": "u_sleep_orphan", "day": 99, "morning_recovery": 0.6},
    )
    assert outcome.status_code == 200
    # No context to pair with: reports the prior estimate, no update persisted.
    assert outcome.json()["updated"]["sleep_need"] == 7.5


def test_better_recovery_lowers_need_estimate() -> None:
    reset_dynamic_state()
    client = TestClient(app)
    user = "u_sleep_good"

    # Slept 7.0h (below the 7.5h prior need) yet recovered 0.90 — well above the predicted
    # r̂ = 0.85 + 0.25·(7.0 − 7.5) = 0.725. Better-than-predicted => the latent need is revised DOWN.
    client.post("/v1/recommend", json=_recommend_body(user, 1, 7.0))
    outcome = client.post(
        "/v1/outcome",
        json={"user_id": user, "day": 1, "morning_recovery": 0.90},
    )
    assert outcome.status_code == 200
    assert outcome.json()["updated"]["sleep_need"] < 7.5  # great recovery => lower need


def test_estimator_persists_across_outcomes() -> None:
    reset_dynamic_state()
    client = TestClient(app)
    user = "u_sleep_persist"

    needs = []
    for day in range(1, 6):
        client.post("/v1/recommend", json=_recommend_body(user, day, 6.0))
        out = client.post(
            "/v1/outcome",
            json={"user_id": user, "day": day, "morning_recovery": 0.40},
        )
        needs.append(out.json()["updated"]["sleep_need"])

    # Persisted state => the estimate moves monotonically upward toward the true (higher) need.
    assert needs == sorted(needs)
    assert needs[-1] > needs[0]
