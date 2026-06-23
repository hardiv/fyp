"""Shared sleep-need benchmark simulation loop + metrics (EVAL-ONLY).

One deterministic simulation per (estimator, user): a deterministic warm-start on the shared per-sex
population prior, then a 365-day live phase whose ``(hours, recovery[, cycle])`` stream the estimator
consumes. Returns every series the figures plot plus three scalar metrics that quantify the
responsiveness-vs-smoothness trade-off (DESIGN_REFERENCE A.1):

  * ``mae_final``         — converged accuracy: mean |estimate − true need| over the final 56 days.
  * ``jitter``            — day-to-day |Δestimate| over the live phase (lower = smoother/predictable).
  * ``turning_point_lag`` — days the estimate trails the true need's turning points (cross-correlation
                            argmax over lags 0..21). 0 for users whose true need is essentially flat.

The warm-start + live loop and the generative recovery model are ported verbatim from the retired
root scripts so both figure families (variant comparison, convergence) are equivalent to the
historical ``results/``; only the estimator differs. Kalman = the production estimator (see
``sleep_estimators.KalmanProductionAdapter``).

> **DIVERGENCE D-bench (flag).** The historical ``results/kalman/`` figures were drawn by the
> *prototype* ``KalmanRule`` in ``sleep_need_rules_compare.py``. The regenerated Kalman figures run
> the **production** ``SleepNeedEstimator``, which differs in three benchmarked-but-not-identical
> constants — ``q_seasonal`` (1e-5 vs the prototype's 2e-4), ``σ_r²`` (2.5e-3 vs 0.06²≈3.6e-3) and the
> injury adaptation mechanism (production: *additive* level-noise inflation ``×anomaly_inflation`` for
> one predict step; prototype: a one-shot ``P[0,0] ×= 60`` covariance multiply). The figures are
> therefore *equivalent in structure and personas* but not pixel-identical at the injury onsets and in
> seasonal stiffness. This is the intended outcome — the report's Kalman evidence now reflects shipped
> code, and any behavioural gap is a finding, surfaced in CHECKPOINT_LOG, not hidden.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np

from sculpt_api.eval.sleep_estimators import make_estimator
from sculpt_api.eval.sleep_personas import (
    BETA1_POP,
    CONVERGED_WINDOW,
    CYCLE_LENGTH,
    LIVE_DAYS,
    POPULATION_BASELINE,
    PRE_TRAIN_DAYS,
    R_TARGET,
    UserConfig,
    WARMSTART_SEED_F,
    WARMSTART_SEED_M,
    population_need_female,
    user_seed,
)

_MAX_LAG = 21  # days; cap for the turning-point cross-correlation search


@dataclass
class SimResult:
    """All series + metrics for one (estimator, user) run."""

    cfg: UserConfig
    kind: str
    pretrain_days: np.ndarray
    pretrain_need: np.ndarray
    pretrain_model: np.ndarray
    live_days: np.ndarray
    live_need: np.ndarray
    live_actual: np.ndarray
    live_recovery: np.ndarray
    live_model: np.ndarray
    mae_final: float
    jitter: float
    turning_point_lag: float


def _turning_point_lag(model: np.ndarray, need: np.ndarray) -> float:
    """Lag (days, ≥0) at which the estimate best matches the true need by cross-correlation.

    Captures how far the estimate trails the true need's turning points (seasonal peaks/troughs,
    injury onsets) — the responsiveness half of the trade-off. Returns 0.0 when the true need is
    essentially flat (no turning point to track, e.g. a steady non-injured male).
    """
    need = np.asarray(need, dtype=float)
    model = np.asarray(model, dtype=float)
    if need.std() < 0.05 or model.std() < 1e-9:
        return 0.0
    n = need - need.mean()
    best_lag, best_corr = 0, -np.inf
    for lag in range(0, _MAX_LAG + 1):
        if lag == 0:
            a, b = model, n
        else:
            a, b = model[lag:], n[:-lag]
        a = a - a.mean()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom < 1e-9:
            continue
        corr = float(np.dot(a, b) / denom)
        if corr > best_corr:
            best_corr, best_lag = corr, lag
    return float(best_lag)


def simulate(cfg: UserConfig, kind: str, config: Mapping[str, Any]) -> SimResult:
    """Run the full warm-start + live simulation for one (user, estimator-variant)."""
    rng = np.random.default_rng(user_seed(cfg.name))
    CL = CYCLE_LENGTH
    is_female = cfg.is_female
    injured = cfg.injured

    scenario = cfg.scenario

    def actual_sleep(day: int, cf) -> float:
        h = cfg.habit_mean
        if is_female and cfg.disruption is not None and cf is not None:
            lo, hi, depth = cfg.disruption
            if lo <= cf < hi:
                h += -depth * np.sin(np.pi * (cf - lo) / (hi - lo))
        if injured:
            h += cfg.injury.sleep_disruption(day)
        if scenario is not None:
            h += scenario.habit_delta(day)
        return float(np.clip(h + rng.normal(0.0, cfg.sleep_noise), 3.5, 11.0))

    def recovery_score(actual_h: float, true_need: float, day: int) -> float:
        acute = cfg.injury.acute_penalty(day) if injured else 0.0
        # A scenario recovery_delta suppresses recovery WITHOUT changing true_need (the confound).
        scen_rec = scenario.recovery_delta(day) if scenario is not None else 0.0
        r = (R_TARGET + cfg.beta1_true * (actual_h - true_need) - acute + scen_rec
             + rng.normal(0.0, cfg.rec_noise))
        return float(np.clip(r, 0.0, 1.0))

    est = make_estimator(kind, cfg, init=POPULATION_BASELINE, config=config)

    def ctx(cycle_day) -> Optional[dict]:
        return {"cycle": cycle_day} if is_female else {}

    # --- WARM-START on the shared per-sex population prior (deterministic) ----
    # Observations sit exactly on the population recovery line (no outcome noise): the population
    # prior expressed as data, so the day-0 posterior is confident and the live estimate eases onto
    # the user's truth instead of lurching past it.
    wrng = np.random.default_rng(WARMSTART_SEED_F if is_female else WARMSTART_SEED_M)
    if is_female:
        for _ in range(5):
            for d in range(CL):
                need_pop = population_need_female(d / CL)
                habit = POPULATION_BASELINE + wrng.normal(0.0, 0.40)
                r = R_TARGET + BETA1_POP * (habit - need_pop)
                est.observe(habit, float(np.clip(r, 0.0, 1.0)), {"cycle": float(d)})
        warmstart_by_day = np.array(
            [est.estimate({"cycle": float(d)}) for d in range(CL)])
    else:
        for _ in range(5 * CL):
            habit = POPULATION_BASELINE + wrng.normal(0.0, 0.40)
            r = R_TARGET + BETA1_POP * (habit - POPULATION_BASELINE)
            est.observe(habit, float(np.clip(r, 0.0, 1.0)), {})
        warm_val = est.estimate({})

    # --- pre-training plot data (days -PRE_TRAIN_DAYS .. 0) ------------------
    pretrain_days = np.arange(-PRE_TRAIN_DAYS, 0)
    pretrain_cf = (np.arange(PRE_TRAIN_DAYS) % CL) / CL
    if is_female:
        pretrain_model = np.array(
            [warmstart_by_day[int(round(cf * CL)) % CL] for cf in pretrain_cf])
        pretrain_need = np.array([cfg.true_need(-1, cf) for cf in pretrain_cf])
    else:
        pretrain_model = np.full(PRE_TRAIN_DAYS, warm_val)
        pretrain_need = np.full(PRE_TRAIN_DAYS, cfg.baseline)

    # --- LIVE phase ----------------------------------------------------------
    live_days = np.arange(0, LIVE_DAYS)
    live_start = PRE_TRAIN_DAYS % CL
    live_cf = ((live_start + live_days) % CL) / CL if is_female else [None] * LIVE_DAYS
    live_need = np.array([cfg.true_need(d, live_cf[d]) for d in range(LIVE_DAYS)])
    live_actual = np.array([actual_sleep(d, live_cf[d]) for d in range(LIVE_DAYS)])
    live_recovery = np.array([recovery_score(live_actual[d], live_need[d], d)
                              for d in range(LIVE_DAYS)])

    live_model = np.zeros(LIVE_DAYS)
    for d in range(LIVE_DAYS):
        cd = float((live_start + d) % CL) if is_female else None
        live_model[d] = est.estimate(ctx(cd))
        # the user reports the injury the day it happens -> flag the anomaly that day
        anomaly = bool(injured and d == cfg.injury.day)
        est.observe(live_actual[d], live_recovery[d], ctx(cd), anomaly=anomaly)

    mae_final = float(np.mean(np.abs(live_model[-CONVERGED_WINDOW:] - live_need[-CONVERGED_WINDOW:])))
    jitter = float(np.mean(np.abs(np.diff(live_model))))
    turning_point_lag = _turning_point_lag(live_model, live_need)

    return SimResult(
        cfg=cfg, kind=kind,
        pretrain_days=pretrain_days, pretrain_need=pretrain_need, pretrain_model=pretrain_model,
        live_days=live_days, live_need=live_need, live_actual=live_actual,
        live_recovery=live_recovery, live_model=live_model,
        mae_final=mae_final, jitter=jitter, turning_point_lag=turning_point_lag,
    )
