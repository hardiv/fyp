"""C-BOCPD — BOCPD wired into the recovery-rate pooler (R8 / Part II §1.4).

The pooler runs a per-(user,muscle) Adams–MacKay detector on the rest-gap log-rate stream when
``recovery_pool_use_bocpd`` is on; a declared change drives the variance inflation (data-driven) and
is surfaced via ``consume_changepoints``.  When off, the legacy one-shot injury inflation is the
trigger (the seam R8 upgrades).  The injury flag is *corroborating* evidence, never the sole trigger.
"""

from __future__ import annotations

import math

from sculpt_api.engine.recovery_pool import RecoveryRatePooler

_PARTITION = {"legs": "large_compound_mover", "biceps": "small_isolator"}


def _cfg(use_bocpd: bool):
    return {
        "fatigue_decay_rate_default": 0.35,
        "recovery_pool_sigma_gamma2": 0.25,
        "recovery_pool_sigma_class2": 0.06,
        "recovery_pool_sigma_delta2": 0.01,
        "recovery_pool_obs_noise2": 0.20,
        "recovery_pool_floor_gamma": 1e-4,
        "recovery_pool_floor_class": 3e-4,
        "recovery_pool_floor_delta": 2e-3,
        "recovery_pool_injury_inflation": 25.0,
        "recovery_pool_use_bocpd": use_bocpd,
        "cp_hazard_rate": 0.02,
        "cp_obs_variance": 0.20,
        "cp_prior_var": 1.0,
        "cp_detection_threshold": 0.30,
        "cp_run_horizon": 2,
        "cp_injury_hazard_boost": 4.0,
    }


def test_default_is_off_when_key_absent():
    """A config WITHOUT the key keeps the pure partial-pooling behaviour (no BOCPD, no flags)."""
    pooler = RecoveryRatePooler({"fatigue_decay_rate_default": 0.35}, _PARTITION)
    for _ in range(20):
        pooler.observe_log_rate("u", "legs", math.log(0.35))
    assert pooler.consume_changepoints("u") == []


def test_detects_regime_shift_and_surfaces_muscle():
    pooler = RecoveryRatePooler(_cfg(use_bocpd=True), _PARTITION)
    # Establish a baseline around log(0.4), then shift the stream to log(0.15) (a clear kinetics drop).
    for _ in range(40):
        pooler.observe_log_rate("u", "legs", math.log(0.40))
    assert pooler.consume_changepoints("u") == []  # no false trigger on the stable baseline
    fired = False
    for _ in range(10):
        res = pooler.observe_log_rate("u", "legs", math.log(0.15))
        fired = fired or res["changepoint"] > 0.5
    assert fired, "a clear regime shift was not detected"
    assert "legs" in pooler.consume_changepoints("u")
    # consume clears the pending set.
    assert pooler.consume_changepoints("u") == []


def test_changepoint_inflates_variance_for_faster_reconvergence():
    """After a detected change the pooled rate moves toward the new truth faster than the off-arm."""
    on = RecoveryRatePooler(_cfg(use_bocpd=True), _PARTITION)
    off = RecoveryRatePooler(_cfg(use_bocpd=False), _PARTITION)
    for p in (on, off):
        for _ in range(80):
            p.observe_log_rate("u", "legs", math.log(0.40))
    # Silent shift to a much slower rate; feed a few post-shift observations (no injury flag).
    for _ in range(5):
        on.observe_log_rate("u", "legs", math.log(0.15))
        off.observe_log_rate("u", "legs", math.log(0.15))
    err_on = abs(on.rho("u", "legs", default=0.35) - 0.15)
    err_off = abs(off.rho("u", "legs", default=0.35) - 0.15)
    assert err_on < err_off, f"BOCPD did not re-converge faster: on={err_on:.4f} off={err_off:.4f}"


def test_injury_is_corroborating_not_sole_trigger():
    """On a STATIONARY stream the injury flag (corroborating) must not manufacture a detection storm."""
    pooler = RecoveryRatePooler(_cfg(use_bocpd=True), _PARTITION)
    fires = 0
    for _ in range(120):
        res = pooler.observe_log_rate("u", "legs", math.log(0.40), injury=True)
        fires += int(res["changepoint"] > 0.5)
    assert fires <= 12, f"injury corroboration fabricated changes on a stationary stream: {fires}/120"


def test_legacy_seam_injury_inflation_when_off():
    """use_bocpd=False ⇒ injury flag still inflates (legacy seam); changepoint signal stays 0."""
    pooler = RecoveryRatePooler(_cfg(use_bocpd=False), _PARTITION)
    for _ in range(10):
        pooler.observe_log_rate("u", "legs", math.log(0.40))
    res = pooler.observe_log_rate("u", "legs", math.log(0.40), injury=True)
    assert res["changepoint"] == 0.0
    # Injury inflated the variance ⇒ the very next observation has a larger gain than the steady state.
    res2 = pooler.observe_log_rate("u", "legs", math.log(0.10))
    assert res2["k_delta"] > 0.02
