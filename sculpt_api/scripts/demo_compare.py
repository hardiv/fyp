#!/usr/bin/env python3
"""demo_compare — the edit-and-see loop: same profile + plan, two observation vectors (C-SCRIPTS).

Shows how the recommendation AND the cited reasoning change when only the morning observations change
— the loop the app's manual *Observations* screen drives. Two modes:

  default            well-rested  vs  poor-sleep / low-HRV  (the headline edit-and-see contrast);
  --isolate-cycle    poor-sleep WITH a luteal cycle day  vs  the SAME vector with no cycle day —
                     isolating the §7 cycle×recovery modulation (only the cycle channel differs).

Pure stdlib; read-only (recommend never persists), so it is reproducible.

Usage (backend running on :8000):
    ./.venv/bin/python scripts/demo_compare.py
    ./.venv/bin/python scripts/demo_compare.py --user u_seed_recovered --isolate-cycle
"""

from __future__ import annotations

import argparse
from typing import Any, Dict

from _demo_http import DEFAULT_BASE_URL, build_plan, get, post, print_recommendation, reseed


def _recommend(base_url: str, detail: Dict[str, Any], plan, observations: Dict[str, Any]) -> Dict[str, Any]:
    return post(
        base_url,
        "/v1/recommend",
        {
            "user_id": detail["user_id"],
            "day": detail["next_day"],
            "observations": observations,
            "plan": plan,
            "session_progress": {"completed": []},
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="backend base URL")
    parser.add_argument("--user", default="u_seed_recovered", help="persona user_id")
    parser.add_argument("--intensity", type=float, default=0.9, help="planned squat intensity")
    parser.add_argument(
        "--isolate-cycle", action="store_true",
        help="compare poor-sleep WITH a luteal cycle day vs the same vector with no cycle day",
    )
    parser.add_argument("--reseed", action="store_true", help="reset + replay the seed first")
    args = parser.parse_args()

    if args.reseed:
        reseed(args.base_url)

    detail = get(args.base_url, f"/v1/users/{args.user}")
    exercises = get(args.base_url, "/v1/exercises")
    plan = build_plan(exercises, ["squat"], args.intensity)

    print(f"PROFILE  {detail['name']}  [{detail['scenario']}]   day {detail['next_day']}")
    print(f"PLAN     squat@{args.intensity:.2f}\n")

    # A degraded morning vector (poor sleep, suppressed HRV, elevated resting HR). HRV/RHR baselines
    # come from the seed so the deltas are real.
    seed = detail["latest_observations"]
    poor = {
        "sleep_hours": 5.0,
        "sleep_quality": 0.4,
        "hrv": 40,
        "hrv_baseline": seed.get("hrv_baseline", 65),
        "resting_hr": 66,
        "rhr_baseline": seed.get("rhr_baseline", 52),
    }

    if args.isolate_cycle:
        # Only the cycle channel differs between the two vectors — isolates the §7 modulation.
        luteal = {**poor, "menstrual_cycle_day": 21}     # peak luteal
        no_cycle = dict(poor)                            # no cycle channel
        label_a, vec_a = "POOR SLEEP, peak-luteal cycle day", luteal
        label_b, vec_b = "POOR SLEEP, no cycle channel", no_cycle
    else:
        # Headline edit-and-see: the persona's well-rested seed vs the degraded vector (cycle, if the
        # persona has one, is carried in BOTH so the contrast is sleep/HRV, not the cycle).
        rested = dict(seed)
        cycle = seed.get("menstrual_cycle_day")
        if cycle is not None:
            poor["menstrual_cycle_day"] = cycle
        label_a, vec_a = "WELL-RESTED (seeded vector)", rested
        label_b, vec_b = "POOR SLEEP / LOW HRV", poor

    rec_a = _recommend(args.base_url, detail, plan, vec_a)
    rec_b = _recommend(args.base_url, detail, plan, vec_b)

    print(f"── A: {label_a} ──")
    print_recommendation(rec_a)
    print(f"\n── B: {label_b} ──")
    print_recommendation(rec_b)

    a_r = rec_a["readiness"]["systemic_R"]
    b_r = rec_b["readiness"]["systemic_R"]
    a_act = rec_a["suggestions"][0]["action"]
    b_act = rec_b["suggestions"][0]["action"]
    print("\n── DIFF ──")
    print(f"  systemic_R: {a_r:.3f}  →  {b_r:.3f}   ({b_r - a_r:+.3f})")
    print(
        f"  action:     {a_act['kind']}/{a_act['magnitude']}  →  {b_act['kind']}/{b_act['magnitude']}"
    )
    a_cited = [c["factor"] for c in rec_a["suggestions"][0]["explanation"]["contributions"]]
    b_cited = [c["factor"] for c in rec_b["suggestions"][0]["explanation"]["contributions"]]
    print(f"  cited:      {a_cited or 'none'}  →  {b_cited or 'none'}")


if __name__ == "__main__":
    main()
