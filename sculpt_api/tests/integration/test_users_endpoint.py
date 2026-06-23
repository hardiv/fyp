"""Integration tests for GET /v1/users and /v1/users/{id} — demo persona catalogue (C-WIRE-1).

These return static persona *metadata* (id, display name, scenario blurb, a representative
morning ``Observations`` payload, and the next free day) so the app's persona picker can start a
session against a non-cold user. Persona descriptions describe the seeded scenario, NOT engine
reasoning — they are never a paraphrase of a recommendation explanation (the faithfulness
invariant lives on the /v1/recommend path).
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from sculpt_api.api.app import app
from sculpt_api.api.seed import PERSONAS


def test_users_endpoint_lists_personas() -> None:
    client = TestClient(app)
    resp = client.get("/v1/users")
    assert resp.status_code == 200

    body = resp.json()
    assert isinstance(body, list)
    assert len(body) == len(PERSONAS)
    assert len(body) >= 3  # well-recovered / under-recovered / in-cycle

    ids = {u["user_id"] for u in body}
    assert ids == {p.user_id for p in PERSONAS}
    for u in body:
        assert u["name"] and u["description"] and u["scenario"]


def test_user_detail_carries_observations_and_next_day() -> None:
    client = TestClient(app)
    persona = PERSONAS[0]
    resp = client.get(f"/v1/users/{persona.user_id}")
    assert resp.status_code == 200

    body = resp.json()
    assert body["user_id"] == persona.user_id
    # A representative morning observation the app can immediately POST to /v1/recommend.
    assert "latest_observations" in body
    assert body["latest_observations"]["sleep_hours"] is not None
    # The next free timeline day (after the seeded history) so the app continues, not collides.
    assert body["history_days"] >= 1
    assert body["next_day"] > body["history_days"]


def test_unknown_user_is_404() -> None:
    client = TestClient(app)
    resp = client.get("/v1/users/u_does_not_exist")
    assert resp.status_code == 404


def test_dev_reseed_returns_per_persona_report() -> None:
    # The local-dev reproducibility endpoint (C-SCRIPTS): reset + replay, returns the seed report.
    client = TestClient(app)
    resp = client.post("/v1/dev/reseed", json={})
    assert resp.status_code == 200
    report = resp.json()["reseeded"]
    assert set(report) == {p.user_id for p in PERSONAS}
    for rep in report.values():
        # Stationary seed kinetics ⇒ a clean replay never surfaces a spurious change-point.
        assert rep["sessions"] >= 1 and rep["changepoints"] == []
