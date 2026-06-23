"""Integration tests for GET /v1/exercises — the readable exercise library (C-WIRE-1).

Read-only projection of the declarative catalogue (``kb/exercises.EXERCISES`` /
``DEMAND_MAP_CATALOGUE``) so the app can build plans. No engine change; the endpoint must
mirror the catalogue exactly (faithful: the app never invents exercise data).
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from sculpt_api.api.app import app
from sculpt_api.kb.exercises import EXERCISES


def test_exercises_endpoint_mirrors_catalogue() -> None:
    client = TestClient(app)
    resp = client.get("/v1/exercises")
    assert resp.status_code == 200

    body = resp.json()
    assert isinstance(body, list)
    returned_ids = {e["exercise_id"] for e in body}
    # Every catalogue exercise is exposed, and nothing is invented.
    assert returned_ids == set(EXERCISES.keys())

    by_id = {e["exercise_id"]: e for e in body}
    squat = by_id["squat"]
    # default_intensity + contribution mirror the KB byte-for-byte.
    assert squat["default_intensity"] == EXERCISES["squat"]["default_intensity"]
    assert squat["contribution"] == EXERCISES["squat"]["contribution"]
    # Derived presentation fields for the picker UI (not engine reasoning).
    assert squat["name"]  # human-readable, non-empty
    assert set(squat["primary_muscles"]) == set(EXERCISES["squat"]["contribution"].keys())
    # primary_muscles ordered by descending share.
    shares = EXERCISES["squat"]["contribution"]
    assert squat["primary_muscles"] == sorted(shares, key=lambda m: shares[m], reverse=True)
    assert "swap_candidates" in squat


def test_exercises_endpoint_is_deterministic() -> None:
    client = TestClient(app)
    assert client.get("/v1/exercises").json() == client.get("/v1/exercises").json()
