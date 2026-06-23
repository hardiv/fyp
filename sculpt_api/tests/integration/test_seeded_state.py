"""Seeded-state smoke tests (C-WIRE-1).

Proves the demo is not cold-start trivial: replaying each persona's multi-week history through
the *real* ``/v1/recommend`` → ``/v1/outcome`` path at startup leaves non-default learned state in
the in-memory store — EKF per-muscle fatigue, the C-POOL recovery-rate pooler, and the sleep-need
estimator — and a seeded user's first ``/v1/recommend`` reflects it.

Also guards the C-BOCPD caveat: a fresh boot (seed replay over stationary per-persona kinetics)
must NOT surface a spurious change-point on the first post-seed call.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from sculpt_api.api.app import app
from sculpt_api.api.seed import PERSONAS, get_persona, seed_demo_users
from sculpt_api.api.store import (
    get_fatigue_last_day,
    get_muscle_fatigue_states,
    get_recovery_pooler,
    get_sleep_estimator,
    reset_dynamic_state,
)
from sculpt_api.kb.config import get_config


UNDER = "u_seed_underrecovered"


def _reseed() -> dict:
    reset_dynamic_state()
    return seed_demo_users(force=True)


def test_seed_replay_leaves_learned_ekf_pooler_sleep_state() -> None:
    _reseed()
    config = get_config()

    # EKF: per-muscle latent fatigue exists and the day cursor advanced (not cold-start).
    states = get_muscle_fatigue_states(UNDER, config)
    assert states, "seeded user has no EKF muscle states"
    assert get_fatigue_last_day(UNDER) is not None
    # Learned from a cold start (every muscle begins at f=0): the replay built non-zero fatigue
    # that is not the u_default fixture baseline (0.45) — it is the EKF's own filtered value.
    assert states["legs"].f > 0.0
    assert states["legs"].f != 0.45
    # Maya carries a deliberate post-leg-day fatigue spike; Sam is globally under-recovered.
    recovered_states = get_muscle_fatigue_states("u_seed_recovered", config)
    assert recovered_states["legs"].f >= 0.85
    assert recovered_states["back"].f <= 0.20

    # C-POOL: the pooler learned a per-user recovery-rate estimate from the rest-gap innovations.
    pooler = get_recovery_pooler(config)
    assert pooler.has_estimate(UNDER)

    # Sleep-need estimator: the supervising morning_recovery outcomes moved it off the 7.5h prior.
    need = get_sleep_estimator(UNDER, config).need(0.0)
    assert abs(need - 7.5) > 1e-6


def test_seed_replay_does_not_surface_spurious_changepoint() -> None:
    report = _reseed()
    # Stationary per-persona kinetics => no change-point should be declared during replay.
    for user_id, rep in report.items():
        assert rep["changepoints"] == [], f"{user_id} surfaced a spurious change-point: {rep}"

    # And an immediate post-seed outcome must not surface a leftover change-point on the first call.
    client = TestClient(app)
    out = client.post(
        "/v1/outcome",
        json={"user_id": UNDER, "day": get_persona(UNDER).next_day, "session_end": True},
    )
    assert out.status_code == 200
    assert out.json()["changepoint"] == []


_RECOVERED = "u_seed_recovered"

# Neutral observations isolate the learned EKF fatigue: identical systemic R(t) across probes, so
# any per-muscle readiness difference comes from the seeded latent state, not the morning inputs.
_NEUTRAL_OBS = {"sleep_hours": 8.0, "hrv": 60, "hrv_baseline": 60, "injury_flag": []}


def _probe_legs_readiness(client, user_id: str, day: int) -> float:
    body = {
        "user_id": user_id,
        "day": day,
        "observations": _NEUTRAL_OBS,
        "plan": [
            {
                "id": "set1",
                "exercise_id": "squat",
                "planned_intensity": 0.8,
                "planned_sets": 4,
                "planned_reps": 5,
            }
        ],
        "session_progress": {"completed": []},
    }
    resp = client.post("/v1/recommend", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["readiness"]["per_muscle"]["legs"]


def test_seeded_first_recommend_reflects_learned_state() -> None:
    _reseed()
    client = TestClient(app)
    day = get_persona(UNDER).next_day  # 21 — same schedule for both personas

    under_legs = _probe_legs_readiness(client, UNDER, day)
    recovered_legs = _probe_legs_readiness(client, _RECOVERED, day)
    # Maya's leg-day carryover pins high leg fatigue — profiles must diverge from cold start.
    assert recovered_legs < 0.35

    cold_legs = _probe_legs_readiness(client, "u_cold_probe", day)
    assert under_legs != cold_legs
    assert recovered_legs != cold_legs
    assert under_legs != recovered_legs


def test_personas_cover_three_scenarios() -> None:
    scenarios = {p.scenario for p in PERSONAS}
    assert {"well_recovered", "under_recovered", "in_cycle"} <= scenarios
