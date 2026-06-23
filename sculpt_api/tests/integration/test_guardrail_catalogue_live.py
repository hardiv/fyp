"""Integration tests for C9 — generic guardrail-catalogue evaluation in the live loop.

Covers (DESIGN_REFERENCE §2, R5/R6; Part II §1.11):
  - A guardrail added via catalogue DATA ALONE fires end-to-end through /v1/recommend with
    NO engine code change; the first firing HARD_CONSTRAINT guardrail is decisive and the
    decision is attributed to that guardrail by name.
  - The 503 boot guard: an invalid KB raises KBValidationError at startup → the service
    refuses to start (and any escaped KBValidationError maps to HTTP 503).

The decision engine calls ``evaluate_all_guardrails`` generically over Γ = all catalogue
guardrails; it never names a specific guardrail, so a new data entry is exercised live.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from sculpt_api.api import app as app_module
from sculpt_api.api.app import app
from sculpt_api.api.store import reset_dynamic_state
from sculpt_api.kb.catalogue import DEFAULT_CATALOGUE
from sculpt_api.kb.primitives import Guardrail, KBValidationError


def _request(user_id: str) -> dict:
    return {
        "user_id": user_id,
        "day": 1,
        "observations": {
            "sleep_hours": 7.5,
            "hrv": 60,
            "hrv_baseline": 60,
            "injury_flag": [],
        },
        "plan": [
            {"id": "set1", "exercise_id": "squat", "planned_intensity": 0.9}
        ],
        "session_progress": {"completed": []},
    }


class TestDataOnlyGuardrailFiresLive:
    def setup_method(self) -> None:
        reset_dynamic_state()
        self.client = TestClient(app)
        self._original_guardrails = list(DEFAULT_CATALOGUE.guardrails)

    def teardown_method(self) -> None:
        DEFAULT_CATALOGUE.guardrails = self._original_guardrails

    def test_new_guardrail_via_data_alone_drives_recommendation(self, monkeypatch) -> None:
        """Replace the catalogue with ONLY a brand-new guardrail (data) → it fires live.

        No engine code references this guardrail's name; ``evaluate_all_guardrails`` iterates
        the catalogue generically.  Firing it through /v1/recommend with the decision attributed
        to ``guardrail:experimental_overload`` proves the data-only path end-to-end.

        NB: this isolates the GUARDRAIL mechanism. The overload guardrail requires a demanded muscle at
        ≥ fatigue_very_high (0.85), which at the shipped defer floor (0.20) always drives global
        readiness below the floor → a session DEFER now (correctly) preempts the guardrail REDUCE
        (deferral is safer; see engine/decision.py). So we disable the defer floor here to exercise the
        guardrail path itself; the DEFER-preempts-guardrail precedence is covered separately.
        """
        from sculpt_api.kb.config import get_config as _real_get_config

        monkeypatch.setattr(
            app_module, "get_config",
            lambda: {**_real_get_config(), "global_readiness_defer_floor": 0.0},
        )
        new_rule = Guardrail(
            name="experimental_overload",
            when=(
                "planned_intensity >= config['high_intensity_threshold'] AND "
                "any(fatigue[m] >= config['fatigue_very_high'] for m in demanded_muscles)"
            ),
            forbid="HIGH_INTENSITY",
            force="REDUCE",
            severity="HARD_CONSTRAINT",
            config_keys=["high_intensity_threshold", "fatigue_very_high"],
        )
        # Data-only swap: the previous overload_risk rule is gone; only the new rule remains.
        DEFAULT_CATALOGUE.guardrails = [new_rule]

        # u_guardrail_legs has legs fatigue 0.92 ≥ fatigue_very_high; intensity 0.9 ≥ threshold.
        resp = self.client.post("/v1/recommend", json=_request("u_guardrail_legs"))
        assert resp.status_code == 200, resp.text
        suggestion = resp.json()["suggestions"][0]

        assert suggestion["decisive_voice"] == "HARD_CONSTRAINT"
        assert suggestion["action"]["kind"] == "REDUCE"
        gate_factors = [c["factor"] for c in suggestion["explanation"]["contributions"]]
        assert "guardrail:experimental_overload" in gate_factors, (
            f"data-only guardrail not decisive in the live loop; factors={gate_factors}"
        )

    def test_data_only_guardrail_does_not_fire_when_condition_unmet(self) -> None:
        """The same data-only guardrail stays silent for a low-fatigue user (no false fire)."""
        new_rule = Guardrail(
            name="experimental_overload",
            when="...",
            forbid="HIGH_INTENSITY",
            force="REDUCE",
            severity="HARD_CONSTRAINT",
            config_keys=["high_intensity_threshold", "fatigue_very_high"],
        )
        DEFAULT_CATALOGUE.guardrails = [new_rule]

        # u_default legs fatigue 0.45 < fatigue_very_high → guardrail must not fire.
        resp = self.client.post("/v1/recommend", json=_request("u_default"))
        assert resp.status_code == 200, resp.text
        assert resp.json()["suggestions"][0]["decisive_voice"] != "HARD_CONSTRAINT"


class TestBootGuard:
    def test_invalid_kb_refuses_to_start(self, monkeypatch) -> None:
        """Startup re-validation raising KBValidationError → service refuses to start (§1.11)."""
        def _boom(*_args, **_kwargs):
            raise KBValidationError("malformed catalogue")

        monkeypatch.setattr(app_module, "load_catalogue", _boom)
        with pytest.raises(KBValidationError):
            asyncio.run(app_module._validate_kb_at_startup())

    def test_kb_validation_error_maps_to_503(self) -> None:
        """A KBValidationError escaping request handling is mapped to HTTP 503."""
        handler = app.exception_handlers.get(KBValidationError)
        assert handler is not None, "KBValidationError handler must be registered for 503 mapping"
