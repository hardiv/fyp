from __future__ import annotations

import json
from dataclasses import asdict

from sculpt_api.engine.pipeline import recommend
from sculpt_api.kb import DEFAULT_KB
from sculpt_api.kb.config import get_config


def main() -> None:
    # Simulated user profile for today's recommendation call.
    # "Run yesterday" is reflected in elevated lower-body baseline fatigue.
    user_state = {
        "fatigue_baseline": {
            "legs": 0.82,
            "glutes": 0.68,
            "core": 0.40,
            "chest": 0.20,
            "triceps": 0.18,
            "shoulders": 0.22,
            "back": 0.36,
        }
    }

    # Planned lower-body session for today.
    plan = [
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
    ]

    # Planning mode: nothing completed yet in this session.
    session_progress = {"completed": []}

    # Realistic observations: bad sleep + luteal phase + carry-over strain.
    observations = {
        "sleep_hours": 5.2,
        "sleep_need_hours": 8.0,
        "sleep_quality": 0.58,
        "hrv": 46.0,
        "hrv_baseline": 60.0,
        "resting_hr": 60,
        "rhr_baseline": 54,
        "wearable": {"strain": 14.2},
        "body_temp_dev": 0.35,
        "menstrual_cycle_day": 23,  # Typical luteal-window day marker.
        "nutrition": {"protein_grams": 105, "calories_deficit": -150},
        "injury_flag": [],
    }

    result = recommend(
        user_state=user_state,
        plan=plan,
        session_progress=session_progress,
        kb=DEFAULT_KB,
        config=get_config(),
        observations=observations,
        user_id="u_demo_luteal_leg_day",
        day=1,
    )

    result_dict = asdict(result)

    print("=== Scenario Summary ===")
    print("Bad sleep, luteal phase, leg day planned, run performed yesterday")
    print()

    print("=== Engine Recommendation (full JSON) ===")
    print(json.dumps(result_dict, indent=2))
    print()

    print("=== Why This Recommendation Was Made ===")
    print(
        f"Session action: {result_dict['session_decision']['action']} "
        f"(global_readiness={result_dict['session_decision']['global_readiness']})"
    )

    for suggestion in result_dict["suggestions"]:
        print()
        print(
            f"Item {suggestion['item_id']} ({suggestion['exercise_id']}): "
            f"{suggestion['action']['kind']} {suggestion['action']['magnitude']}"
        )
        print(f"Decisive voice: {suggestion['decisive_voice']}")
        print("Top contributions:")
        for row in suggestion["explanation"]["contributions"]:
            print(
                f"- {row['factor']} | role={row['role']} | "
                f"signed_magnitude={row['signed_magnitude']:.6f} | {row['phrase']}"
            )

        discarded = suggestion["explanation"]["discarded"]
        if discarded:
            print("Below-threshold factors:")
            for row in discarded:
                print(
                    f"- {row['factor']} | signed_magnitude={row['signed_magnitude']:.6f}"
                )


if __name__ == "__main__":
    main()
