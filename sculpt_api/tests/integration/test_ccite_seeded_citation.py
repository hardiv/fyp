"""C-CITE acceptance — the flagship fatigued case cites its group (R9 / Bosschieter §16).

The conductor-found bug: a protective REDUCE on a fully-observed leg lift rendered "Adjustment
applied with no additional cited factors" — zero cited contributions — even though every muscle
carried genuine fatigue. Root cause was split-then-filter in the attribution layer: the
``fatigue_group``'s big combined Shapley value was split proportionally back to each muscle, every
per-muscle share fell below ``citation_threshold``, and nothing survived the filter.

PERSONA NOTE (post Bug-1/Bug-2): the original flagship used the **under-recovered** persona (Sam) on
``squat``. After the safety-floor raise (Bug 2: ``global_readiness_defer_floor`` 0.08→0.20) Sam is so
under-recovered that every demanded session now correctly **DEFERs** (he should rest, not train), so
he no longer exercises the protective-REDUCE path. The REDUCE-citation flagship therefore moves to
the **in-cycle** persona (Lena): moderate fatigue + good systemic recovery ⇒ she REDUCEs (readiness
above the defer floor) rather than deferring — the exact case this citation rule guards.

This drives the **real** ``/v1/recommend`` path over the seeded persona's learned EKF state and
asserts the protective REDUCE cites the fatigue group as a single faithful contribution whose
magnitude is the group's combined Shapley (read off the computation, not fabricated).
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from sculpt_api.api.app import app
from sculpt_api.api.seed import get_persona, seed_demo_users
from sculpt_api.api.store import reset_dynamic_state
from sculpt_api.kb.config import get_config

INCYCLE = "u_seed_incycle"


def _reseed() -> None:
    reset_dynamic_state()
    seed_demo_users(force=True)


def _recommend_leg_lift(client: TestClient, exercise_id: str, intensity: float) -> dict:
    persona = get_persona(INCYCLE)
    body = {
        "user_id": INCYCLE,
        "day": persona.next_day,
        "observations": persona.latest_observations,
        "plan": [
            {
                "id": "s1",
                "exercise_id": exercise_id,
                "planned_intensity": intensity,
                "planned_sets": 4,
                "planned_reps": 5,
            }
        ],
        "session_progress": {"completed": []},
    }
    resp = client.post("/v1/recommend", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["suggestions"][0]


def test_under_recovered_reduce_cites_fatigue_group() -> None:
    _reseed()
    client = TestClient(app)
    # A demanding, fully-observed leg lift (squat trains legs/glutes/core — all seeded by the
    # full-body replay). The combined fatigue_group dominates while each per-muscle share is
    # individually smaller: the exact split-then-filter case the fix targets.
    suggestion = _recommend_leg_lift(client, "squat", 1.0)

    assert suggestion["action"]["kind"] == "REDUCE", "the in-cycle persona must REDUCE (not DEFER)"
    assert suggestion["decisive_voice"] == "SOFT_POLICY"

    contributions = suggestion["explanation"]["contributions"]
    assert contributions, "the protective REDUCE must cite at least one contribution (was empty)"

    group = next((c for c in contributions if c["factor"] == "fatigue_group"), None)
    assert group is not None, f"expected a fatigue_group citation, got {contributions}"

    # Faithful magnitude: equals the group's combined Shapley == sum of the per-muscle shares
    # surfaced in the discarded breakdown (so it is read from the computation, not fabricated).
    member_share_sum = sum(
        c["signed_magnitude"]
        for c in suggestion["explanation"]["discarded"]
        if c["factor"].startswith("f_")
    )
    assert abs(group["signed_magnitude"] - member_share_sum) < 1e-5
    # C-MSS: the fatigue group survives the noise floor and is the cited minimal-sufficient set.
    assert abs(group["signed_magnitude"]) >= get_config()["citation_noise_floor"]

    # Honest phrase naming the dominant fatigued muscle(s); no belief internals (#10).
    assert "legs" in group["phrase"]
    text = suggestion["explanation"]["text"]
    assert text != "Adjustment applied with no additional cited factors."
    for leak in ("variance", "gain", "run-length", "posterior", "covariance"):
        assert leak not in text.lower()


def test_under_recovered_plank_keeps_with_existing_phrasing() -> None:
    """Low-demand plank (single core muscle) still KEEPs with its unchanged KEEP phrasing."""
    _reseed()
    client = TestClient(app)
    suggestion = _recommend_leg_lift(client, "plank", 0.5)

    assert suggestion["action"]["kind"] == "KEEP"
    assert suggestion["explanation"]["contributions"] == []
    assert suggestion["explanation"]["text"] == (
        "Plan remains unchanged — demand fits current readiness."
    )
