"""Unit tests for the sleep-need Kalman state-space estimator (Part II §1.5, Appendix A.1).

These tests encode the design's claims:
  - latent need = level + Fourier seasonal, corrected from a recovery prediction;
  - better-than-predicted recovery LOWERS the need estimate (and vice versa);
  - the seasonal component predicts the cyclical dip rather than chasing it;
  - the update NEVER divides by the slope beta1 (stable for weakly identified slopes);
  - missing recovery degrades gracefully to a predict-only step (A.6);
  - an anomaly/injury flag inflates level process noise for fast re-convergence (A.1).
"""

from __future__ import annotations

import math

from sculpt_api.engine.sleep_need import SleepNeedEstimator
from sculpt_api.kb.config import get_config


def _config(**overrides):
    config = dict(get_config())
    config.update(overrides)
    return config


def _recovery(beta1, r_target, hours, true_need, acute=0.0):
    """The generative recovery model used by the benchmark simulator (results/)."""
    return r_target + beta1 * (hours - true_need) - acute


def test_estimator_starts_at_population_prior() -> None:
    config = _config()
    est = SleepNeedEstimator.from_config(config)
    assert math.isclose(est.need(0.0), config["sleep_need_default_hours"], abs_tol=1e-9)


def test_converges_to_true_need_under_clean_data() -> None:
    config = _config()
    beta1 = config["sleep_kalman_beta1"]
    r_target = config["sleep_kalman_r_target"]
    true_need = 8.3

    est = SleepNeedEstimator.from_config(config)  # prior 7.5
    for _ in range(400):
        h = 7.4  # chronically under-slept relative to need
        r = _recovery(beta1, r_target, h, true_need)
        est.update(sleep_hours=h, recovery=r, cycle_fraction=0.0)

    assert abs(est.need(0.0) - true_need) < 0.1


def test_better_than_predicted_recovery_lowers_need() -> None:
    config = _config()
    est = SleepNeedEstimator.from_config(config)
    prior = est.need(0.0)
    # Slept exactly at the current estimate but recovered better than predicted.
    est.update(sleep_hours=prior, recovery=config["sleep_kalman_r_target"] + 0.10, cycle_fraction=0.0)
    assert est.need(0.0) < prior


def test_worse_than_predicted_recovery_raises_need() -> None:
    config = _config()
    est = SleepNeedEstimator.from_config(config)
    prior = est.need(0.0)
    est.update(sleep_hours=prior, recovery=config["sleep_kalman_r_target"] - 0.10, cycle_fraction=0.0)
    assert est.need(0.0) > prior


def test_seasonal_component_tracks_the_cycle_dip() -> None:
    """A periodic true need is recovered by the Fourier seasonal, predicted lag-free."""
    config = _config()
    beta1 = config["sleep_kalman_beta1"]
    r_target = config["sleep_kalman_r_target"]
    base, amp = 7.5, 0.8  # peak need at cf=0, trough at cf=0.5

    def true_need(cf: float) -> float:
        return base + amp * math.cos(2.0 * math.pi * cf)

    est = SleepNeedEstimator.from_config(config)
    period = 28
    for day in range(period * 40):
        cf = (day % period) / period
        h = 7.5
        r = _recovery(beta1, r_target, h, true_need(cf))
        est.update(sleep_hours=h, recovery=r, cycle_fraction=cf)

    peak = est.need(0.0)
    trough = est.need(0.5)
    mid = est.need(0.25)
    assert peak > mid > trough  # correct ordering across the phase
    assert (peak - trough) > 1.2  # meaningful amplitude (~1.6 expected), not washed out
    assert abs(peak - true_need(0.0)) < 0.3
    assert abs(trough - true_need(0.5)) < 0.3


def test_stable_for_weakly_identified_slope() -> None:
    """The state-space form never divides by beta1, so a tiny slope stays bounded."""
    config = _config(sleep_kalman_beta1=0.02)  # very weak / weakly identified slope
    beta1 = config["sleep_kalman_beta1"]
    r_target = config["sleep_kalman_r_target"]
    true_need = 8.0

    est = SleepNeedEstimator.from_config(config)  # prior 7.5
    for _ in range(300):
        h = 7.0
        r = _recovery(beta1, r_target, h, true_need)
        est.update(sleep_hours=h, recovery=r, cycle_fraction=0.0)

    need = est.need(0.0)
    assert math.isfinite(need)
    assert config["sleep_need_min_hours"] <= need <= config["sleep_need_max_hours"]
    assert need > 7.5  # nudged in the correct direction despite the weak slope


def test_missing_recovery_degrades_to_predict_only() -> None:
    config = _config()
    est = SleepNeedEstimator.from_config(config)
    before = est.need(0.0)
    uncertainty_before = est.uncertainty()

    est.update(sleep_hours=7.0, recovery=None, cycle_fraction=0.0)

    assert math.isclose(est.need(0.0), before, abs_tol=1e-9)  # no correction applied
    assert est.uncertainty() > uncertainty_before  # process noise still grew covariance


def test_output_is_clamped_to_safe_hours() -> None:
    config = _config(sleep_need_max_hours=8.0)
    est = SleepNeedEstimator.from_config(config)
    beta1 = config["sleep_kalman_beta1"]
    r_target = config["sleep_kalman_r_target"]
    for _ in range(500):
        est.update(sleep_hours=6.0, recovery=_recovery(beta1, r_target, 6.0, 10.0), cycle_fraction=0.0)
    assert math.isclose(est.need(0.0), 8.0, abs_tol=1e-9)  # clamped
    assert est.need_raw(0.0) > 8.0  # latent is not clamped


def test_anomaly_flag_speeds_re_convergence() -> None:
    """An injury/anomaly flag inflates level process noise => faster regime re-convergence."""
    config = _config()
    beta1 = config["sleep_kalman_beta1"]
    r_target = config["sleep_kalman_r_target"]

    def settle(est, need, days):
        for _ in range(days):
            est.update(sleep_hours=7.5, recovery=_recovery(beta1, r_target, 7.5, need), cycle_fraction=0.0)

    baseline = SleepNeedEstimator.from_config(config)
    flagged = SleepNeedEstimator.from_config(config)
    settle(baseline, 7.5, 200)
    settle(flagged, 7.5, 200)

    # Regime shift: true need jumps to 9.0. Both see identical data; flagged marks the first
    # day as an anomaly.
    new_need = 9.0
    flagged.update(
        sleep_hours=7.5,
        recovery=_recovery(beta1, r_target, 7.5, new_need),
        cycle_fraction=0.0,
        anomaly=True,
    )
    baseline.update(
        sleep_hours=7.5,
        recovery=_recovery(beta1, r_target, 7.5, new_need),
        cycle_fraction=0.0,
        anomaly=False,
    )
    for _ in range(5):
        settle(flagged, new_need, 1)
        settle(baseline, new_need, 1)

    assert flagged.need(0.0) > baseline.need(0.0)  # moved further toward the new regime


def test_snapshot_roundtrip_preserves_state() -> None:
    config = _config()
    beta1 = config["sleep_kalman_beta1"]
    r_target = config["sleep_kalman_r_target"]
    est = SleepNeedEstimator.from_config(config)
    for _ in range(50):
        est.update(sleep_hours=7.0, recovery=_recovery(beta1, r_target, 7.0, 8.0), cycle_fraction=0.3)

    snapshot = est.state_snapshot()
    restored = SleepNeedEstimator.from_snapshot(snapshot, config)
    assert math.isclose(restored.need(0.3), est.need(0.3), abs_tol=1e-12)

    # Continuing from the snapshot matches continuing the original.
    est.update(sleep_hours=7.0, recovery=_recovery(beta1, r_target, 7.0, 8.0), cycle_fraction=0.3)
    restored.update(sleep_hours=7.0, recovery=_recovery(beta1, r_target, 7.0, 8.0), cycle_fraction=0.3)
    assert math.isclose(restored.need(0.3), est.need(0.3), abs_tol=1e-12)
