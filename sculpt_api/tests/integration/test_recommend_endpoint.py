from fastapi.testclient import TestClient

from sculpt_api.api.app import app


def _request(user_id: str, hrv):
    return {
        "user_id": user_id,
        "day": 412,
        "observations": {
            "sleep_hours": 6.1,
            "sleep_quality": 0.7,
            "hrv": hrv,
            "hrv_baseline": 60,
            "resting_hr": 58,
            "rhr_baseline": 54,
            "wearable": {"strain": 12.4},
            "body_temp_dev": 0.3,
            "menstrual_cycle_day": 22,
            "nutrition": {"protein_grams": 120, "calories_deficit": -200},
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


def test_recommend_endpoint_invariants() -> None:
    client = TestClient(app)

    payload = _request("u_fatigued_legs", 55)
    first = client.post("/v1/recommend", json=payload)
    second = client.post("/v1/recommend", json=payload)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()
    assert first.json()["mode"] == "planning"

    suggestion = first.json()["suggestions"][0]
    assert suggestion["action"]["kind"] == "REDUCE"
    factors = [c["factor"] for c in suggestion["explanation"]["contributions"]]
    discarded = [c["factor"] for c in suggestion["explanation"]["discarded"]]
    # f_legs must appear either as a cited or discarded factor (Shapley values may be
    # sub-threshold when demand fractions are small but f_legs is always present in Φ)
    assert "f_legs" in factors or "f_legs" in discarded

    # u_guardrail_legs carries legs fatigue 0.92 (≥ fatigue_very_high) — the overload guardrail's
    # condition. But at the shipped defer floor (0.20) such fatigue drives global readiness well below
    # the floor, and a session DEFER now (correctly) takes precedence over a guardrail REDUCE: rest is
    # the safer action (engine/decision.py). So the live decision here is DEFER, not the HARD_CONSTRAINT
    # guardrail. (The guardrail mechanism itself is still unit-tested with a viable session, and the
    # data-only guardrail wiring in test_guardrail_catalogue_live disables the floor to isolate it.)
    guard_payload = _request("u_guardrail_legs", 55)
    guard = client.post("/v1/recommend", json=guard_payload)
    assert guard.status_code == 200
    guard_suggestion = guard.json()["suggestions"][0]
    assert guard_suggestion["action"]["kind"] == "DEFER"
    assert "deferred" in guard_suggestion["explanation"]["text"].lower()

    null_hrv_payload = _request("u_fatigued_legs", None)
    null_hrv = client.post("/v1/recommend", json=null_hrv_payload)
    assert null_hrv.status_code == 200
    for item in null_hrv.json()["suggestions"]:
        item_factors = [c["factor"] for c in item["explanation"]["contributions"]]
        assert all("hrv" not in factor for factor in item_factors)
