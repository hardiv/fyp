"""Human-reviewable sanity demo for the sleep-need Kalman estimator (Part II §1.5, A.1).

Pure-text (no plotting / no numpy). Mirrors the benchmark simulator's generative recovery model
``r = r* + β₁·(h − true_need) − acute`` and prints, per persona, how the estimate tracks the
latent need. Run:  ``python scripts/demo_sleep_need_kalman.py``
"""

from __future__ import annotations

import math

from sculpt_api.engine.sleep_need import SleepNeedEstimator
from sculpt_api.kb.config import get_config


def recovery(beta1: float, r_target: float, hours: float, true_need: float, acute: float = 0.0) -> float:
    return r_target + beta1 * (hours - true_need) - acute


def bar(value: float, lo: float = 6.0, hi: float = 9.5, width: int = 30) -> str:
    frac = max(0.0, min(1.0, (value - lo) / (hi - lo)))
    return "█" * int(round(frac * width))


def demo_flat(config) -> None:
    beta1, r_target = config["sleep_kalman_beta1"], config["sleep_kalman_r_target"]
    true_need = 8.3
    est = SleepNeedEstimator.from_config(config)  # prior 7.5
    print(f"\n[Persona A] constant true need = {true_need} h, prior = {est.need():.2f} h")
    print("  day   estimate   |bar|")
    for day in range(1, 121):
        est.update(sleep_hours=7.4, recovery=recovery(beta1, r_target, 7.4, true_need), cycle_fraction=0.0)
        if day in (1, 5, 15, 30, 60, 120):
            print(f"  {day:>3}    {est.need():.3f} h   {bar(est.need())}")
    print(f"  -> converged error = {abs(est.need() - true_need):.3f} h")


def demo_cycle(config) -> None:
    beta1, r_target = config["sleep_kalman_beta1"], config["sleep_kalman_r_target"]
    base, amp, period = 7.5, 0.8, 28

    def true_need(cf: float) -> float:
        return base + amp * math.cos(2.0 * math.pi * cf)

    est = SleepNeedEstimator.from_config(config)
    for day in range(period * 40):
        cf = (day % period) / period
        est.update(sleep_hours=7.5, recovery=recovery(beta1, r_target, 7.5, true_need(cf)), cycle_fraction=cf)

    print("\n[Persona B] cyclical need (peak at phase 0.0, trough at 0.5) — learned seasonal:")
    print("  phase   true     estimate   |bar|")
    for cf in (0.0, 0.25, 0.5, 0.75):
        print(f"   {cf:.2f}   {true_need(cf):.2f} h   {est.need(cf):.3f} h   {bar(est.need(cf))}")
    print("  -> the seasonal term PREDICTS the dip lag-free (does not chase it).")


def demo_anomaly(config) -> None:
    beta1, r_target = config["sleep_kalman_beta1"], config["sleep_kalman_r_target"]

    def settle(est, need, days):
        for _ in range(days):
            est.update(sleep_hours=7.5, recovery=recovery(beta1, r_target, 7.5, need), cycle_fraction=0.0)

    baseline = SleepNeedEstimator.from_config(config)
    flagged = SleepNeedEstimator.from_config(config)
    settle(baseline, 7.5, 200)
    settle(flagged, 7.5, 200)

    new_need = 9.0
    flagged.update(sleep_hours=7.5, recovery=recovery(beta1, r_target, 7.5, new_need), cycle_fraction=0.0, anomaly=True)
    baseline.update(sleep_hours=7.5, recovery=recovery(beta1, r_target, 7.5, new_need), cycle_fraction=0.0, anomaly=False)
    settle(flagged, new_need, 5)
    settle(baseline, new_need, 5)

    print(f"\n[Persona C] regime shift 7.5 -> {new_need} h, 6 days post-shift:")
    print(f"  no-flag estimate    = {baseline.need():.3f} h   {bar(baseline.need())}")
    print(f"  anomaly-flag estimate = {flagged.need():.3f} h   {bar(flagged.need())}")
    print("  -> the anomaly flag inflates level process noise => faster re-convergence (A.1).")


def main() -> None:
    config = get_config()
    print("=" * 64)
    print("Sleep-need Kalman state-space estimator — sanity demo (Part II §1.5)")
    print("=" * 64)
    demo_flat(config)
    demo_cycle(config)
    demo_anomaly(config)
    print()


if __name__ == "__main__":
    main()
