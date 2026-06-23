"""Tiny pure-stdlib HTTP + pretty-print helpers shared by the demo scripts (C-SCRIPTS).

No third-party dependency (``urllib`` only) so the scripts run against a live ``sculpt_api`` with
nothing to install. The demo scripts call ``/v1/recommend`` (read-only — it never persists), so they
are reproducible on a running backend; ``reseed()`` is offered for a clean slate when desired.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, List

DEFAULT_BASE_URL = "http://localhost:8000"


def _request(base_url: str, method: str, path: str, body: Any = None) -> Any:
    url = f"{base_url.rstrip('/')}{path}"
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {} if body is None else {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as resp:  # noqa: S310 (localhost demo)
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # surface the backend's detail, then re-raise
        detail = exc.read().decode("utf-8", "replace")
        raise SystemExit(f"{method} {path} -> HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(
            f"Could not reach {url}: {exc.reason}. Is the backend running "
            f"(uvicorn sculpt_api.api.app:app)?"
        ) from exc


def get(base_url: str, path: str) -> Any:
    return _request(base_url, "GET", path)


def post(base_url: str, path: str, body: Any) -> Any:
    return _request(base_url, "POST", path, body)


def reseed(base_url: str) -> None:
    """Reset learned state + replay the persona seed so a run starts from a clean slate."""
    post(base_url, "/v1/dev/reseed", {})


def build_plan(exercises: List[Dict[str, Any]], ids: List[str], intensity: float | None) -> List[Dict[str, Any]]:
    """Build a plan from library exercise ids (each at its own default intensity unless overridden)."""
    by_id = {e["exercise_id"]: e for e in exercises}
    plan: List[Dict[str, Any]] = []
    for i, ex_id in enumerate(ids):
        if ex_id not in by_id:
            continue
        plan.append(
            {
                "id": f"set_{i}",
                "exercise_id": ex_id,
                "planned_intensity": intensity if intensity is not None else by_id[ex_id]["default_intensity"],
                "planned_sets": 4,
                "planned_reps": 5,
            }
        )
    return plan


def print_recommendation(rec: Dict[str, Any]) -> None:
    """Pretty-print a /v1/recommend response: the action AND the reasoning (verbatim, cited)."""
    decision = rec["session_decision"]
    readiness = rec["readiness"]
    print(
        f"  readiness: systemic_R={readiness['systemic_R']:.3f}   "
        f"session={decision['action']}"
        + (f" ({decision['deferred_reason']})" if decision.get("deferred_reason") else "")
    )
    for sug in rec["suggestions"]:
        action = sug["action"]
        ex = sug.get("exercise_id") or sug["item_id"]
        print(
            f"\n  • {ex:<12} {action['kind']}/{action['magnitude']} "
            f"[{sug['decisive_voice']}]"
        )
        print(f"      why: {sug['explanation']['text']}")
        contributions = sug["explanation"]["contributions"]
        if contributions:
            print("      cited factors (rendered verbatim, in backend order):")
            for c in contributions:
                print(
                    f"        - {c['factor']} [{c['voice']}] "
                    f"{c['signed_magnitude']:+.3f} — {c['phrase']}"
                )
        else:
            print("      cited factors: none (no driver crosses the citation floor)")
