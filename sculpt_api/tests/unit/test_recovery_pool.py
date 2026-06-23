"""Unit tests for the R2 hierarchical recovery-rate pooler (engine/recovery_pool.py).

Covers (Part I §15 R2 / Part II §1.4 / locked decision #7):
  - Cold-start: ``rho(..., default)`` returns the EKF fallback until the first observation
    (so the live EKF path is byte-identical to pre-R2 behaviour).
  - Recovers a known rate from clean log-rate observations within tolerance.
  - R2 ORDERING PROPERTY: γ_u moves first, δ_m^u last — derived from the gain ordering
    K_γ > K_class > K_δ (guaranteed by σ_δ ≪ σ_γ) and confirmed over a sequence.
  - Rest-gap observable: ``rest_gap_log_rate`` maths + graceful None on degenerate gaps.
  - Injury inflation accelerates adaptation.
  - Snapshot round-trip.

Pure-Python estimator; no engine threshold or KB rate is used as ground truth (anti-circular).
"""

from __future__ import annotations

import math

import pytest

from sculpt_api.engine.recovery_pool import RecoveryRatePooler

_PARTITION = {
    "legs": "large_compound_mover",
    "glutes": "large_compound_mover",
    "back": "large_compound_mover",
    "chest": "large_compound_mover",
    "shoulders": "small_isolator",
    "triceps": "small_isolator",
    "biceps": "small_isolator",
    "core": "core",
}


def _cfg(**over):
    base = {
        "fatigue_decay_rate_default": 0.35,
        "recovery_pool_sigma_gamma2": 0.25,
        "recovery_pool_sigma_class2": 0.06,
        "recovery_pool_sigma_delta2": 0.01,
        "recovery_pool_obs_noise2": 0.20,
        "recovery_pool_floor_gamma": 1e-4,
        "recovery_pool_floor_class": 3e-4,
        "recovery_pool_floor_delta": 2e-3,
        "recovery_pool_injury_inflation": 25.0,
    }
    base.update(over)
    return base


def _pooler(**over):
    return RecoveryRatePooler(_cfg(**over), _PARTITION)


# ---------------------------------------------------------------------------
# Cold-start fallback
# ---------------------------------------------------------------------------

def test_cold_start_returns_default_until_first_observation():
    p = _pooler()
    assert not p.has_estimate("u1")
    assert p.rho("u1", "legs", default=0.35) == 0.35
    assert p.rho("u1", "legs", default=None) is None
    # An observation flips it on.
    p.observe_log_rate("u1", "legs", math.log(0.5))
    assert p.has_estimate("u1")
    assert p.rho("u1", "legs", default=0.35) != 0.35


# ---------------------------------------------------------------------------
# Recovery of a known rate
# ---------------------------------------------------------------------------

def test_recovers_known_rate_from_clean_observations():
    """Repeated clean log-rate observations of a known ρ ⇒ rho() converges to it (within tol)."""
    p = _pooler()
    true_rho = 0.50
    y = math.log(true_rho)
    for _ in range(200):
        for m in _PARTITION:
            p.observe_log_rate("u1", m, y)
    for m in _PARTITION:
        assert p.rho("u1", m, default=0.35) == pytest.approx(true_rho, abs=0.03), m


def test_recovers_distinct_per_muscle_rates():
    """Two muscles with different true rates are both recovered (δ_m^u captures the deviation)."""
    p = _pooler()
    fast, slow = 0.70, 0.30
    for _ in range(300):
        p.observe_log_rate("u1", "biceps", math.log(fast))
        p.observe_log_rate("u1", "legs", math.log(slow))
    assert p.rho("u1", "biceps", default=0.35) == pytest.approx(fast, abs=0.05)
    assert p.rho("u1", "legs", default=0.35) == pytest.approx(slow, abs=0.05)


# ---------------------------------------------------------------------------
# R2 ordering property: γ moves first, δ last
# ---------------------------------------------------------------------------

def test_gain_ordering_gamma_first_delta_last():
    """First-observation Kalman gains obey K_γ > K_class > K_δ (σ_δ ≪ σ_γ ⇒ γ moves first)."""
    p = _pooler()
    gains = p.observe_log_rate("u1", "legs", math.log(0.5))
    assert gains["k_gamma"] > gains["k_class"] > gains["k_delta"] > 0.0


def test_gamma_adapts_faster_than_delta_over_sequence():
    """Over a sequence, |γ_u| moves more than |δ_m^u| — the R2 'γ first, δ last' property."""
    p = _pooler()
    # User whose global recovery is well above the prior; feed several muscles.
    y = math.log(0.65)
    for _ in range(5):
        for m in ("legs", "glutes", "back", "chest"):
            p.observe_log_rate("u1", m, y)
    dec = p.decomposition("u1", "legs")
    assert abs(dec["gamma"]) > abs(dec["delta"]), (
        f"γ ({dec['gamma']:.3f}) should move more than δ ({dec['delta']:.3f})"
    )
    # γ_u is shared across muscles, so it carries most of the common shift.
    assert abs(dec["gamma"]) > abs(dec["c_class"]) or abs(dec["gamma"]) > 0.1


# ---------------------------------------------------------------------------
# Rest-gap observable (R10)
# ---------------------------------------------------------------------------

def test_rest_gap_log_rate_value():
    # f_after = f_before * exp(-rho*delta)  ⇒  recovered rho == rho
    rho = 0.4
    fb, delta = 0.8, 2.0
    fa = fb * math.exp(-rho * delta)
    y = RecoveryRatePooler.rest_gap_log_rate(fb, fa, delta)
    assert y is not None
    assert math.exp(y) == pytest.approx(rho, abs=1e-9)


@pytest.mark.parametrize(
    "fb,fa,delta",
    [
        (0.5, 0.5, 1.0),   # no decay
        (0.5, 0.6, 1.0),   # fatigue rose (not a rest gap)
        (0.5, 0.4, 0.0),   # no elapsed time
        (0.0, 0.0, 1.0),   # degenerate
    ],
)
def test_rest_gap_log_rate_none_on_degenerate(fb, fa, delta):
    assert RecoveryRatePooler.rest_gap_log_rate(fb, fa, delta) is None


def test_update_from_rest_gap_moves_estimate():
    p = _pooler()
    # A genuine decay implying ρ ≈ 0.5
    fb = 0.8
    fa = fb * math.exp(-0.5 * 2)
    assert p.update_from_rest_gap("u1", "legs", f_before=fb, f_after=fa, delta_day=2)
    assert p.has_estimate("u1")
    # Uninformative gap is skipped.
    assert not p.update_from_rest_gap("u2", "legs", f_before=0.5, f_after=0.5, delta_day=1)
    assert not p.has_estimate("u2")


# ---------------------------------------------------------------------------
# Injury inflation
# ---------------------------------------------------------------------------

def test_injury_inflation_accelerates_adaptation():
    """An injury-flagged observation moves the estimate further (bigger gain) than a normal one."""
    y = math.log(0.8)  # far from the prior (log 0.35)
    base = _pooler()
    base.observe_log_rate("u1", "legs", y, injury=False)
    inj = _pooler()
    inj.observe_log_rate("u1", "legs", y, injury=True)
    # Injury inflation ⇒ the post-update estimate lands closer to the new target (faster adaptation).
    dist_inj = abs(math.log(inj.rho("u1", "legs", 0.35)) - y)
    dist_base = abs(math.log(base.rho("u1", "legs", 0.35)) - y)
    assert dist_inj < dist_base


# ---------------------------------------------------------------------------
# Decomposition + snapshot
# ---------------------------------------------------------------------------

def test_decomposition_keys_and_consistency():
    p = _pooler()
    p.observe_log_rate("u1", "legs", math.log(0.5))
    d = p.decomposition("u1", "legs")
    assert set(d) == {"class", "gamma", "c_class", "delta", "log_rho", "rho"}
    assert d["class"] == "large_compound_mover"
    assert d["log_rho"] == pytest.approx(d["gamma"] + d["c_class"] + d["delta"])
    assert d["rho"] == pytest.approx(math.exp(d["log_rho"]))


def test_snapshot_roundtrip():
    p = _pooler()
    for m in ("legs", "biceps", "core"):
        for _ in range(10):
            p.observe_log_rate("u1", m, math.log(0.45))
    snap = p.snapshot()
    q = _pooler()
    q.load_snapshot(snap)
    for m in ("legs", "biceps", "core"):
        assert q.rho("u1", m, 0.35) == pytest.approx(p.rho("u1", m, 0.35))
    assert q.has_estimate("u1")


def test_unmapped_muscle_defaults_to_core_class():
    p = _pooler()
    assert p.class_of("forearm_unknown") == "core"
