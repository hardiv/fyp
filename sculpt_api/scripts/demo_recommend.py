#!/usr/bin/env python3
"""demo_recommend — start-to-finish recommendation walkthrough (C-SCRIPTS, Workflow A).

Replaces the scattered curl snippets with one reproducible script. Against a running ``sculpt_api`` it:
  1. lists the demo profiles (GET /v1/users);
  2. picks one (``--user``, default Maya);
  3. builds a plan from the live exercise library (GET /v1/exercises);
  4. POSTs /v1/recommend and prints the ACTION and the REASONING — ``action`` + ``explanation.text``
     + the cited ``contributions`` (each with its ``voice``) — exactly as the backend returns them.

Pure stdlib (urllib); no secrets. Read-only (recommend never persists), so it is reproducible.

Usage (backend running on :8000):
    ./.venv/bin/python scripts/demo_recommend.py
    ./.venv/bin/python scripts/demo_recommend.py --user u_seed_underrecovered
    ./.venv/bin/python scripts/demo_recommend.py --intensity 0.95 --reseed
"""

from __future__ import annotations

import argparse

from _demo_http import (
    DEFAULT_BASE_URL,
    build_plan,
    get,
    post,
    print_recommendation,
    reseed,
)

DEFAULT_PLAN_IDS = ["squat", "bench_press", "deadlift", "ohp"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="backend base URL")
    parser.add_argument("--user", default="u_seed_recovered", help="persona user_id")
    parser.add_argument(
        "--intensity", type=float, default=None,
        help="override planned intensity for every plan item (default: each exercise's own)",
    )
    parser.add_argument("--reseed", action="store_true", help="reset + replay the seed first")
    args = parser.parse_args()

    if args.reseed:
        reseed(args.base_url)

    print("PROFILES (GET /v1/users)")
    users = get(args.base_url, "/v1/users")
    for u in users:
        marker = " <-" if u["user_id"] == args.user else ""
        print(f"  {u['user_id']:<24} {u['name']}  [{u['scenario']}]{marker}")

    detail = get(args.base_url, f"/v1/users/{args.user}")
    exercises = get(args.base_url, "/v1/exercises")
    plan = build_plan(exercises, DEFAULT_PLAN_IDS, args.intensity)
    if not plan:
        raise SystemExit("Could not build a plan from the library.")

    print(f"\nSELECTED  {detail['name']}  [{detail['scenario']}]   day {detail['next_day']}")
    plan_desc = ", ".join(f"{p['exercise_id']}@{p['planned_intensity']:.2f}" for p in plan)
    print(f"PLAN      {plan_desc}")
    cycle = detail["latest_observations"].get("menstrual_cycle_day")
    if cycle is not None:
        print(f"          (menstrual_cycle_day={cycle} carried in the seeded vector)")

    rec = post(
        args.base_url,
        "/v1/recommend",
        {
            "user_id": detail["user_id"],
            "day": detail["next_day"],
            "observations": detail["latest_observations"],
            "plan": plan,
            "session_progress": {"completed": []},
        },
    )

    print(f"\nRECOMMENDATION ({rec['mode']} mode)")
    print_recommendation(rec)


if __name__ == "__main__":
    main()
