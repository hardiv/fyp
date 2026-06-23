from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any, Dict


def build_payload() -> Dict[str, Any]:
    return {
        "user_id": "u_fatigued_legs",
        "day": 1,
        "observations": {
            "sleep_hours": 5.2,
            "sleep_need_hours": 8.0,
            "sleep_quality": 0.58,
            "hrv": 46.0,
            "hrv_baseline": 60.0,
            "resting_hr": 60,
            "rhr_baseline": 54,
            "wearable": {"strain": 14.2},
            "body_temp_dev": 0.35,
            "menstrual_cycle_day": 23,
            "nutrition": {"protein_grams": 105, "calories_deficit": -150},
            "injury_flag": [],
        },
        "plan": [
            {
                "id": "set1",
                "exercise_id": "squat",
                "planned_intensity": 0.90,
                "planned_sets": 4,
                "planned_reps": 5,
            },
            {
                "id": "set2",
                "exercise_id": "leg_press",
                "planned_intensity": 0.82,
                "planned_sets": 3,
                "planned_reps": 10,
            },
        ],
        "session_progress": {"completed": []},
    }


def call_recommend_endpoint(base_url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    endpoint = f"{base_url.rstrip('/')}/v1/recommend"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as response:
        body = response.read().decode("utf-8")
        return json.loads(body)


def print_reasons(result: Dict[str, Any]) -> None:
    decision = result.get("session_decision", {})
    print("=== Why This Recommendation Was Made ===")
    print(
        f"Session action: {decision.get('action')} "
        f"(global_readiness={decision.get('global_readiness')})"
    )

    for suggestion in result.get("suggestions", []):
        action = suggestion.get("action", {})
        print()
        print(
            f"Item {suggestion.get('item_id')} ({suggestion.get('exercise_id')}): "
            f"{action.get('kind')} {action.get('magnitude')}"
        )
        print(f"Decisive voice: {suggestion.get('decisive_voice')}")
        print("Top contributions:")
        for row in suggestion.get("explanation", {}).get("contributions", []):
            print(
                f"- {row.get('factor')} | role={row.get('role')} | "
                f"signed_magnitude={row.get('signed_magnitude')} | {row.get('phrase')}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Call /v1/recommend for the bad-sleep luteal leg-day scenario."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Base API URL, for example http://127.0.0.1:8000",
    )
    args = parser.parse_args()

    payload = build_payload()

    print("=== Scenario Summary ===")
    print("Bad sleep, luteal phase, leg day planned, run performed yesterday")
    print(f"POST {args.base_url.rstrip('/')}/v1/recommend")
    print()

    try:
        result = call_recommend_endpoint(args.base_url, payload)
    except urllib.error.HTTPError as err:
        err_body = err.read().decode("utf-8", errors="replace")
        print(f"HTTP error: {err.code} {err.reason}")
        print(err_body)
        return 1
    except urllib.error.URLError as err:
        print("Could not reach the API endpoint.")
        print("Start the server first with:")
        print("  ./.venv/bin/uvicorn sculpt_api.api.app:app --reload")
        print(f"Details: {err.reason}")
        return 1

    print("=== Endpoint Response (full JSON) ===")
    print(json.dumps(result, indent=2))
    print()
    print_reasons(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
