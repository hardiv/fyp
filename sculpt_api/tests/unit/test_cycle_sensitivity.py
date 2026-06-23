"""Unit tests for the learned cycle-sensitivity β_phase estimator (engine, pure-Python)."""

from __future__ import annotations

from sculpt_api.engine.cycle_sensitivity import CycleSensitivityEstimator, luteal_weight
from sculpt_api.kb.config import get_config

CONFIG = get_config()
R0 = CONFIG["cycle_sens_r0"]
K_SLEEP = CONFIG["cycle_sens_k_sleep"]


def _recovery(beta_true: float, deficit: float, cf: float) -> float:
    return R0 - K_SLEEP * deficit * (1.0 + beta_true * luteal_weight(cf))


def test_prior_init_is_the_weak_population_value():
    est = CycleSensitivityEstimator.from_config(CONFIG)
    assert abs(est.sensitivity() - CONFIG["cycle_sens_prior_mean"]) < 1e-12


def test_converges_to_a_strong_true_sensitivity():
    beta_true = 0.40
    est = CycleSensitivityEstimator.from_config(CONFIG)
    for _ in range(400):
        # mid-luteal days with a real deficit carry the β_phase signal
        est.update(sleep_deficit=1.5, recovery=_recovery(beta_true, 1.5, 0.75), cycle_fraction=0.75)
    assert abs(est.sensitivity() - beta_true) < 0.05


def test_follicular_and_zero_deficit_carry_no_information():
    est = CycleSensitivityEstimator.from_config(CONFIG)
    before = est.sensitivity()
    # Follicular phase: luteal(c) = 0 ⇒ H = 0 ⇒ predict-only (β unchanged).
    est.update(sleep_deficit=2.0, recovery=0.5, cycle_fraction=0.25)
    assert est.sensitivity() == before
    # No sleep deficit ⇒ nothing for the cycle to scale ⇒ predict-only.
    est.update(sleep_deficit=0.0, recovery=0.5, cycle_fraction=0.75)
    assert est.sensitivity() == before


def test_sign_constraint_holds_against_backwards_evidence():
    # Recovery HIGHER in luteal (as if the cycle *helped*) implies β_phase < 0; the R5 sign clamp
    # must project it to ≥ 0 rather than cite a backwards cycle effect.
    est = CycleSensitivityEstimator.from_config(CONFIG)
    for _ in range(200):
        est.update(sleep_deficit=1.5, recovery=_recovery(-0.4, 1.5, 0.75), cycle_fraction=0.75)
    assert est.sensitivity() >= 0.0
    assert est.sensitivity() < 0.05


def test_predict_only_on_missing_recovery():
    est = CycleSensitivityEstimator.from_config(CONFIG)
    before = est.sensitivity()
    est.update(sleep_deficit=1.5, recovery=None, cycle_fraction=0.75)
    assert est.sensitivity() == before


def test_snapshot_roundtrip():
    est = CycleSensitivityEstimator.from_config(CONFIG)
    for _ in range(20):
        est.update(sleep_deficit=1.2, recovery=_recovery(0.3, 1.2, 0.75), cycle_fraction=0.75)
    restored = CycleSensitivityEstimator.from_snapshot(est.state_snapshot(), CONFIG)
    assert abs(restored.sensitivity() - est.sensitivity()) < 1e-12
    assert abs(restored.uncertainty() - est.uncertainty()) < 1e-12
