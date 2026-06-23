"""Progression (INCREASE / "go harder") through the live API — design §0/§6 intensity-up action.

Under genuine readiness headroom (well recovered, low fatigue, no cycle penalty) the PRODUCT API
recommends increasing intensity to progress, not just KEEP. This is a general policy (driven by the
readiness/demand ratio), demonstrated here on a well-recovered user; it is gated so a well-matched or
under-recovered session still KEEPs/REDUCEs/DEFERs, and disabled in the bare engine (eval) default.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from sculpt_api.api.app import app
from sculpt_api.api.store import reset_dynamic_state


def _recommend(client: TestClient, user_id: str, exercise_id: str, intensity: float, obs: dict) -> dict:
    body = {
        "user_id": user_id,
        "day": 1,
        "observations": obs,
        "plan": [{"id": "s1", "exercise_id": exercise_id, "planned_intensity": intensity}],
        "session_progress": {"completed": []},
    }
    resp = client.post("/v1/recommend", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["suggestions"][0]


# Well recovered: good sleep, HRV above baseline, no cycle penalty → high readiness.
_GREEN = {"sleep_hours": 8.5, "hrv": 72, "hrv_baseline": 62, "resting_hr": 50, "rhr_baseline": 55}


def test_well_recovered_low_demand_progresses() -> None:
    reset_dynamic_state()
    client = TestClient(app)
    # Fresh user (no stored fatigue) + light bench: ample headroom → INCREASE.
    s = _recommend(client, "u_progress_fresh", "bench_press", 0.55, _GREEN)
    assert s["action"]["kind"] == "INCREASE"
    assert s["action"]["axis"] == "INTENSITY"
    assert s["action"]["value"] > 0.0
    text = s["explanation"]["text"]
    assert "progressing" in text.lower()
    # Faithful: a deferral/REDUCE template is NOT used; no belief internals (#10).
    assert "deferred" not in text.lower() and "fatigue is elevated" not in text.lower()


def test_demanding_load_does_not_blindly_progress() -> None:
    reset_dynamic_state()
    client = TestClient(app)
    # Even a well-recovered user, on a DEMANDING squat at default intensity (legs demand near/over
    # readiness), is NOT progressed: progression is gated on real headroom, so the engine REDUCEs (no
    # headroom to push) rather than going harder. (The matched-but-fits → KEEP boundary is covered by
    # the unit test test_no_progression_when_well_matched.)
    s = _recommend(client, "u_progress_demanding", "squat", 0.80, _GREEN)
    assert s["action"]["kind"] in ("REDUCE", "DEFER")
    assert s["action"]["kind"] != "INCREASE"


def test_progression_is_disabled_in_bare_engine_default() -> None:
    # The shipped product opts in; the engine default (used by the eval benchmark) must NOT progress.
    from sculpt_api.kb.config import get_config

    assert get_config().get("enable_progression", False) is False
