"""Fatigue-EKF benchmark simulation + metrics (EVAL-ONLY).

The methodological twin of the sleep-need benchmark, for the per-muscle fatigue **filtered latent**
(locked decision #14 / R10). It answers: *does the predict/correct filter track the true latent
fatigue, and what does the correct step buy over the pure computed accumulator it replaced (D1)?*

Ground truth is reused from the KB-independent :mod:`sculpt_api.eval.simulator`: per-user hidden
leak rates, accumulation scale and performance noise (a **leaky integrator**, structurally unlike the
EKF's exp-decay + EKF-correct dynamics — the anti-circularity property of DESIGN_REFERENCE §10). The
estimator must *infer* the latent through a different internal model, so a benchmark here is honest.

Three variants of the **production** ``engine.fatigue_ekf.FatigueEKF`` are compared on the *same*
truth + observation-noise stream:

  * ``accumulator`` — PREDICT only (no correct step): the pre-R10 "computed accumulator" (D1). Same
    production ``FatigueEKF.predict``, but never corrected — so it drifts whenever its decay/accumulation
    constants differ from the true leaky integrator, with no observable to pull it back.
  * ``ekf-work``   — PREDICT + objective work-residual correction (``correct_work``).
  * ``ekf-full``   — PREDICT + work + RPE residual (``correct_rpe``): the shipped §2.7 fusion path.

Observation model. Each set yields an objective *work* observation ``actual_work = base·(1−f_true)·(1+ν)``
(less work done when truly fatigued) and a subjective *RPE* observation ``rpe = scale·f_true+offset+ν``.
``actual_work`` / ``rpe`` depend only on the truth + noise (precomputed once, shared across variants);
``prescribed_work`` depends on each variant's *current belief* (the prescription tracks the estimate),
so the work residual ``actual/prescribed−1`` carries the belief error the filter corrects.

EVAL/DEV-ONLY: imports numpy. Never imported by the product path.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np

from sculpt_api.engine.fatigue_ekf import FatigueEKF
from sculpt_api.eval.simulator import SimulatorUser

# Benchmark scenario constants (a single representative muscle per user keeps the figure legible).
MUSCLE = "legs"
N_DAYS = 140
TRAIN_EVERY = 3          # train legs every 3rd day → 2-day rest gaps that exercise the decay step
SETS_PER_SESSION = 2     # per-set performance residuals (the EKF correct step is per set)
G_M_BELIEF = 0.22        # engine's believed within-session contribution (assumes accumulation scale=1)
BASE_WORK = 100.0        # nominal prescribed work at zero fatigue
WORK_OBS_NOISE = 0.03    # objective channel: tight
RPE_OBS_NOISE = 0.40     # subjective channel: wide
CONVERGED_WINDOW = 40    # final-window MAE (post warm-up)

VARIANTS: Tuple[str, ...] = ("accumulator", "ekf-work", "ekf-full")
N_USERS = 8


@dataclass
class _Truth:
    """Shared ground truth + precomputed observations for one user (variant-independent)."""

    f_true: np.ndarray                                   # daily true fatigue f_m(t)
    train_days: List[int]                                # session days
    delta_day: Dict[int, int]                            # session day → days since previous session
    observations: Dict[int, List[Tuple[float, float]]]   # session day → [(actual_work, rpe_actual)]


@dataclass
class FatigueSimResult:
    """All series + metrics for one (user, variant) run."""

    user_id: str
    variant: str
    days: np.ndarray
    f_true: np.ndarray
    f_est: np.ndarray
    train_days: List[int] = field(default_factory=list)
    mae_final: float = float("nan")
    mae_all: float = float("nan")
    jitter: float = float("nan")


def _generate_truth(user: SimulatorUser, seed: int) -> _Truth:
    """Evolve the true latent fatigue (leaky integrator) and precompute per-set observations."""
    rng = random.Random(seed)
    leak = user.fatigue_leak_rates.get(MUSCLE, 0.35)
    scale = user.fatigue_accumulation_scale

    f = rng.uniform(0.0, 0.15)
    f_true = np.zeros(N_DAYS)
    train_days: List[int] = []
    delta_day: Dict[int, int] = {}
    observations: Dict[int, List[Tuple[float, float]]] = {}
    last_session = None

    for t in range(N_DAYS):
        # Daily passive recovery (leaky integrator), then accumulation on a training day.
        f = f * (1.0 - leak)
        if t % TRAIN_EVERY == 0:
            accum = scale * G_M_BELIEF + rng.gauss(0.0, user.perf_noise_std)
            f = min(1.0, max(0.0, f + max(0.0, accum)))
            train_days.append(t)
            delta_day[t] = (t - last_session) if last_session is not None else t
            last_session = t
            # Per-set observations depend only on the truth + noise (belief folded in at runtime).
            sets = []
            for _ in range(SETS_PER_SESSION):
                actual_work = BASE_WORK * max(0.0, 1.0 - f) * (1.0 + rng.gauss(0.0, WORK_OBS_NOISE))
                rpe_actual = rng.gauss(0.0, RPE_OBS_NOISE)  # noise; true RPE link added at runtime
                sets.append((actual_work, rpe_actual))
            observations[t] = sets
        f_true[t] = f

    return _Truth(f_true=f_true, train_days=train_days, delta_day=delta_day, observations=observations)


def _run_variant(user: SimulatorUser, variant: str, truth: _Truth,
                 config: Mapping[str, Any]) -> FatigueSimResult:
    """Run one estimator variant over the shared truth stream."""
    ekf = FatigueEKF(config)
    rho = float(config["fatigue_decay_rate_default"])
    rpe_scale = float(config["perf_link_rpe_scale"])
    rpe_offset = float(config["perf_link_rpe_offset"])

    state = ekf.default_state(f=0.0)
    f_est = np.zeros(N_DAYS)
    last_session = None

    for t in range(N_DAYS):
        if t in truth.observations:  # training day
            state = ekf.predict(state, delta_day=truth.delta_day[t], G_m=G_M_BELIEF,
                                load_today=1000.0, rho=rho)
            if variant != "accumulator":
                f_true_today = float(truth.f_true[t])
                for actual_work, rpe_noise in truth.observations[t]:
                    prescribed = BASE_WORK * max(0.05, 1.0 - state.f)
                    state = ekf.correct_work(state, actual_work=actual_work,
                                             prescribed_work=prescribed)
                    if variant == "ekf-full":
                        rpe_actual = rpe_scale * f_true_today + rpe_offset + rpe_noise
                        state = ekf.correct_rpe(state, rpe_actual=rpe_actual)
            last_session = t
            f_est[t] = state.f
        else:  # rest day: the reported current fatigue is the posterior projected forward by decay
            gap = (t - last_session) if last_session is not None else 0
            f_est[t] = state.f * math.exp(-rho * gap) if last_session is not None else state.f

    days = np.arange(N_DAYS)
    err = np.abs(f_est - truth.f_true)
    return FatigueSimResult(
        user_id=user.user_id, variant=variant, days=days, f_true=truth.f_true, f_est=f_est,
        train_days=truth.train_days,
        mae_final=float(np.mean(err[-CONVERGED_WINDOW:])),
        mae_all=float(np.mean(err)),
        jitter=float(np.mean(np.abs(np.diff(f_est)))),
    )


def simulate_user(user: SimulatorUser, config: Mapping[str, Any], *,
                  seed: int) -> Dict[str, FatigueSimResult]:
    """Run all variants for one user on a shared truth stream; returns variant → result."""
    truth = _generate_truth(user, seed)
    return {variant: _run_variant(user, variant, truth, config) for variant in VARIANTS}


def make_users(n_users: int = N_USERS, seed: int = 42) -> List[SimulatorUser]:
    """Draw a deterministic roster of synthetic users from the simulator's population."""
    rng = random.Random(seed)
    return [SimulatorUser.create(f"user_{i:03d}", rng) for i in range(n_users)]
