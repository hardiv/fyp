"""Phase B — cycle-sensitivity ``β_phase`` convergence benchmark (EVAL-ONLY).

Mirrors the sleep-need convergence story for the §7 *flagship* parameter: synthetic users with widely
different **true** cycle sensitivities (population science is contested — some users are insensitive,
some strongly affected) all start from the same **weak** population prior, and the personal posterior
must move to each individual's truth from recovery data alone.

Generative model (KB-independent knowns ``r0_true``/``k_sleep_true`` pinned, matching the estimator —
the *learned* quantity is ``β_phase``)::

    luteal(c) = max(0, sin(2π(c−0.5)))
    r(t) = r0 − k_sleep · δ_sleep(t) · (1 + β_phase_true · luteal(c)) + noise

``β_phase`` is revealed only on luteal days with a sleep deficit (elsewhere the recovery carries no
information about it), so convergence speed depends on the user's deficit exposure — itself a finding.

Drives the **production** ``engine.cycle_sensitivity.CycleSensitivityEstimator``. EVAL/DEV-only (numpy).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, List, Mapping

import numpy as np

from sculpt_api.engine.cycle_sensitivity import CycleSensitivityEstimator, luteal_weight

N_DAYS = 200
CYCLE_LENGTH = 28
REC_NOISE = 0.03
CONVERGE_TOL = 0.05      # |β̂ − β_true| ≤ tol counts as converged
CONVERGED_WINDOW = 30    # final-window error


@dataclass
class CycleUser:
    name: str
    title: str
    beta_true: float
    mean_deficit: float   # habitual hours below need (identifiability fuel)


# Spread of true sensitivities. The weak prior (0.15) is wrong for the insensitive and the strong
# users — exactly where personalisation must do the work. ``cl_*`` has little sleep deficit, so β_phase
# is only weakly identified (slow convergence) — the honest dependence on deficit exposure.
CYCLE_USERS: List[CycleUser] = [
    CycleUser("ci_insensitive", "CI · cycle-insensitive (β_true=0.0)", 0.00, 1.3),
    CycleUser("cm_population", "CM · ≈ population (β_true=0.15)", 0.15, 1.3),
    CycleUser("cs_moderate", "CS · moderately sensitive (β_true=0.30)", 0.30, 1.3),
    CycleUser("cv_strong", "CV · strongly sensitive (β_true=0.50)", 0.50, 1.3),
    CycleUser("cl_strong_lowdef", "CL · strong but sleeps near need (β_true=0.45, low deficit)", 0.45, 0.5),
]


@dataclass
class CycleSensResult:
    user: CycleUser
    days: np.ndarray
    beta_est: np.ndarray
    prior_mean: float
    final_err: float
    converge_day: int      # first day estimate enters (and stays within) tol of truth; -1 if never


def simulate_user(user: CycleUser, config: Mapping[str, Any], *, seed: int) -> CycleSensResult:
    rng = random.Random(seed)
    r0 = float(config["cycle_sens_r0"])
    k_sleep = float(config["cycle_sens_k_sleep"])
    est = CycleSensitivityEstimator.from_config(config)
    prior_mean = est.sensitivity()

    beta_est = np.zeros(N_DAYS)
    for t in range(N_DAYS):
        cf = (t % CYCLE_LENGTH) / CYCLE_LENGTH
        luteal = luteal_weight(cf)
        deficit = max(0.0, user.mean_deficit + rng.gauss(0.0, 0.4))
        r = r0 - k_sleep * deficit * (1.0 + user.beta_true * luteal) + rng.gauss(0.0, REC_NOISE)
        r = max(0.0, min(1.0, r))
        est.update(sleep_deficit=deficit, recovery=r, cycle_fraction=cf)
        beta_est[t] = est.sensitivity()

    err = np.abs(beta_est - user.beta_true)
    final_err = float(np.mean(err[-CONVERGED_WINDOW:]))

    # First day from which the estimate stays within tol of the truth for the rest of the run.
    converge_day = -1
    for t in range(N_DAYS):
        if np.all(err[t:] <= CONVERGE_TOL):
            converge_day = t
            break

    return CycleSensResult(user=user, days=np.arange(N_DAYS), beta_est=beta_est,
                           prior_mean=prior_mean, final_err=final_err, converge_day=converge_day)


def simulate_all(config: Mapping[str, Any]) -> List[CycleSensResult]:
    return [simulate_user(u, config, seed=7000 + i) for i, u in enumerate(CYCLE_USERS)]
