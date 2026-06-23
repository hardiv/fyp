"""Data-efficiency demo for R2 hierarchical recovery-rate pooling (EVAL-ONLY).

The thesis claim (Part I §15 R2 / §7): pooling ``ρ_m^u`` across the user's global recovery factor
``γ_u`` and the muscle-class offset ``c_class`` **identifies per-muscle recovery rates from fewer
logged observations** than fitting each muscle independently — the data-efficiency win that
motivates partial pooling in the sparse-personal-data regime.

Anti-circularity (Invariant 2)
------------------------------
* The ground truth is generated **here in the eval rig** by a hierarchical generative model whose
  *magnitudes* are KB-INDEPENDENT and **unknown to the engine** — the pooler starts from a neutral
  class-agnostic prior and must INFER ``γ_u``, the class offsets, and the per-muscle deviations from
  noisy rest-gap innovations.  This module does **not** import ``kb/config``; it reads only the
  muscle→class *partition* (which muscles are compound movers — structural physiology, not a rate).
* It runs on an **independent roster** (default seed ``1234`` — the calibration seed, DISTINCT from
  the eval roster's seed ``42``), never on the eval set.

The comparison is fair by construction: the no-pooling baseline gets the **same** observations and
the **same** neutral prior; the *only* difference is whether ``γ_u`` and ``c_class`` are shared
across muscles.  So any advantage is attributable to pooling, not to a tuned prior.

The rest-gap observable (R10)
-----------------------------
Across a rest gap of ``Δ`` days with no intervening load, fatigue decays ``f_after =
f_before·exp(−ρ_true·Δ)``; the EKF's *corrected* posteriors give a noisy reading of this pair, so a
single rest-gap innovation is a noisy estimate of ``ln ρ`` (see
``RecoveryRatePooler.rest_gap_log_rate``).  We feed these innovations to both estimators and track
the mean absolute error to the true ``ρ_m`` as the number of logged observations grows.

Run (from ``sculpt_api/``)::

    python -m sculpt_api.eval.recovery_pool_demo            # -> results/eval/recovery_pool/

**EVAL-ONLY**: never imported by the product path. matplotlib/numpy are ``[eval]`` dependencies.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

from sculpt_api.engine.recovery_pool import RecoveryRatePooler
from sculpt_api.kb.muscle_classes import MUSCLE_CLASS_PARTITION, RECOVERY_CLASSES

_RESULTS_ROOT = Path(__file__).parent.parent.parent / "results" / "eval"
_DEFAULT_OUTPUT_DIR = _RESULTS_ROOT / "recovery_pool"

# Independent roster seed — the CALIBRATION seed, deliberately DISTINCT from the eval seed (42).
INDEPENDENT_ROSTER_SEED: int = 1234

# Muscle universe = the catalogue's (kept local so this module needs no kb/config import).
MUSCLES: Tuple[str, ...] = (
    "legs", "glutes", "chest", "back", "shoulders", "core", "triceps", "biceps",
)

# --- KB-INDEPENDENT hierarchical ground-truth generative parameters (unknown to the engine). ---
# log ρ_true = μ0 + γ_u(true) + c_class(true) + δ_m^u(true), all in log-rate (days⁻¹) space.
_TRUE_BASE_LOG_RATE: float = math.log(0.40)          # μ0
_TRUE_CLASS_OFFSET: Dict[str, float] = {             # large movers recover slower (smaller ρ)
    "large_compound_mover": -0.30,
    "small_isolator": 0.25,
    "core": 0.0,
}
_TRUE_SIGMA_GAMMA: float = 0.35   # spread of personal global recovery factors across users
_TRUE_SIGMA_DELTA: float = 0.10   # spread of per-muscle deviations within a user/class

# Rest-gap observation model (the noisy R10 innovation).
_OBS_NOISE_STD: float = 0.15      # log-space noise on a single corrected rest-gap reading
_REST_GAP_DAYS: Tuple[int, ...] = (1, 2, 3)
_F_BEFORE_RANGE: Tuple[float, float] = (0.40, 0.90)

# Learning-curve checkpoints (number of logged rest-gap observations per muscle).
DEFAULT_CHECKPOINTS: Tuple[int, ...] = (1, 2, 3, 5, 8, 12, 20, 40, 80)
# Error tolerance for the "observations-to-tolerance" data-efficiency headline (days⁻¹, abs).
DEFAULT_TOLERANCE: float = 0.05


# ---------------------------------------------------------------------------
# No-pooling baseline (matched prior; per-muscle, no cross-muscle sharing)
# ---------------------------------------------------------------------------

class NoPoolEstimator:
    """Independent per-muscle log-rate estimator — the no-pooling control.

    Identical machinery to one cell of the pooler (a scalar Gaussian updated by the same noisy
    log-rate observations) but with **no shared** ``γ_u`` / ``c_class`` term: every muscle is learnt
    from its own observations only.  Same neutral prior mean and a matched *total* prior variance, so
    the contrast isolates the effect of pooling.
    """

    def __init__(
        self,
        *,
        prior_mean: float,
        prior_var: float,
        obs_noise2: float,
        floor: float,
    ) -> None:
        self._prior_mean = prior_mean
        self._prior_var = prior_var
        self._obs2 = obs_noise2
        self._floor = floor
        self._belief: Dict[Tuple[str, str], List[float]] = {}

    def observe_log_rate(self, user: str, muscle: str, y: float) -> None:
        key = (user, muscle)
        mean, var = self._belief.get(key, [self._prior_mean, self._prior_var])
        S = var + self._obs2
        K = var / S
        mean = mean + K * (y - mean)
        var = max((1.0 - K) * var, self._floor)
        self._belief[key] = [mean, var]

    def rho(self, user: str, muscle: str) -> float:
        mean, _ = self._belief.get((user, muscle), [self._prior_mean, self._prior_var])
        return math.exp(mean)


# ---------------------------------------------------------------------------
# Hierarchical ground-truth roster
# ---------------------------------------------------------------------------

@dataclass
class _TruthUser:
    user_id: str
    true_rho: Dict[str, float]  # muscle → true ρ_m (days⁻¹)


def _make_truth_roster(
    n_users: int,
    seed: int,
    partition: Mapping[str, str],
) -> List[_TruthUser]:
    """Draw a hierarchical KB-independent ground-truth roster (γ_u + c_class + δ_m^u)."""
    rng = random.Random(seed)
    users: List[_TruthUser] = []
    for u in range(n_users):
        gamma = rng.gauss(0.0, _TRUE_SIGMA_GAMMA)
        true_rho: Dict[str, float] = {}
        for m in MUSCLES:
            c = _TRUE_CLASS_OFFSET[partition.get(m, "core")]
            delta = rng.gauss(0.0, _TRUE_SIGMA_DELTA)
            true_rho[m] = math.exp(_TRUE_BASE_LOG_RATE + gamma + c + delta)
        users.append(_TruthUser(user_id=f"pool_user_{u:03d}", true_rho=true_rho))
    return users


def _rest_gap_observation(true_rho: float, rng: random.Random) -> Optional[float]:
    """Draw one noisy rest-gap log-rate observation for a muscle of true rate ``true_rho``."""
    leak_decay = math.exp(-true_rho)  # (1 − leak) per day
    f_before = rng.uniform(*_F_BEFORE_RANGE)
    delta = rng.choice(_REST_GAP_DAYS)
    f_after = f_before * (leak_decay ** delta) * math.exp(rng.gauss(0.0, _OBS_NOISE_STD))
    f_after = min(f_after, f_before * 0.999)  # keep it a genuine decay
    return RecoveryRatePooler.rest_gap_log_rate(f_before, f_after, delta)


# ---------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------

@dataclass
class DataEfficiencyResult:
    """Learning curves + the data-efficiency headline."""
    checkpoints: List[int]
    pool_mae: List[float]              # mean abs error to true ρ_m, pooled, per checkpoint
    nopool_mae: List[float]            # mean abs error to true ρ_m, independent, per checkpoint
    tolerance: float
    pool_obs_to_tol: Optional[int]     # observations the pooled estimator needs to reach tolerance
    nopool_obs_to_tol: Optional[int]   # observations the independent estimator needs
    n_users: int
    seed: int
    extra: Dict[str, float] = field(default_factory=dict)


def _obs_to_tolerance(checkpoints: List[int], mae: List[float], tol: float) -> Optional[int]:
    """First checkpoint at which the (cumulative-min smoothed) error is ≤ tol; None if never."""
    best = float("inf")
    for n, e in zip(checkpoints, mae):
        best = min(best, e)
        if best <= tol:
            return n
    return None


def run_data_efficiency_experiment(
    n_users: int = 40,
    seed: int = INDEPENDENT_ROSTER_SEED,
    checkpoints: Tuple[int, ...] = DEFAULT_CHECKPOINTS,
    tolerance: float = DEFAULT_TOLERANCE,
    partition: Mapping[str, str] = MUSCLE_CLASS_PARTITION,
) -> DataEfficiencyResult:
    """Run the pooling-vs-independent data-efficiency experiment on the independent roster.

    For every user, rest-gap observations are fed **incrementally** to both estimators (same
    observations, same neutral prior); at each checkpoint the mean absolute error to the true
    ``ρ_m`` is recorded.  Returns the two learning curves and the observations-to-tolerance for each.
    """
    truth = _make_truth_roster(n_users, seed, partition)

    # Pooler config: SHIPPED defaults (so the demo exercises the production estimator), but read
    # straight from named constants here to avoid importing kb/config (anti-circularity hygiene).
    pool_cfg = {
        "fatigue_decay_rate_default": 0.35,
        "recovery_pool_sigma_gamma2": 0.25,
        "recovery_pool_sigma_class2": 0.06,
        "recovery_pool_sigma_delta2": 0.01,
        "recovery_pool_obs_noise2": 0.20,
        "recovery_pool_floor_gamma": 1e-4,
        "recovery_pool_floor_class": 3e-4,
        "recovery_pool_floor_delta": 2e-3,
    }
    pooler = RecoveryRatePooler(pool_cfg, partition)
    # Matched neutral prior for the no-pooling control: same prior mean log(ρ_default), and the
    # matched TOTAL prior variance σ_γ²+σ_class²+σ_δ² and obs noise / floor.
    nopool = NoPoolEstimator(
        prior_mean=math.log(0.35),
        prior_var=0.25 + 0.06 + 0.01,
        obs_noise2=0.20,
        floor=2e-3,
    )

    max_obs = max(checkpoints)
    checkpoint_set = set(checkpoints)
    # Per-user RNGs derived from the roster seed so observation draws are reproducible.
    obs_rng = random.Random(seed + 7)

    pool_mae: Dict[int, List[float]] = {c: [] for c in checkpoints}
    nopool_mae: Dict[int, List[float]] = {c: [] for c in checkpoints}

    for tu in truth:
        for n in range(1, max_obs + 1):
            for m in MUSCLES:
                y = _rest_gap_observation(tu.true_rho[m], obs_rng)
                if y is None:
                    continue
                pooler.observe_log_rate(tu.user_id, m, y)
                nopool.observe_log_rate(tu.user_id, m, y)
            if n in checkpoint_set:
                for m in MUSCLES:
                    t = tu.true_rho[m]
                    pool_mae[n].append(abs(pooler.rho(tu.user_id, m, default=0.35) - t))
                    nopool_mae[n].append(abs(nopool.rho(tu.user_id, m) - t))

    cps = list(checkpoints)
    pool_curve = [sum(pool_mae[c]) / len(pool_mae[c]) for c in cps]
    nopool_curve = [sum(nopool_mae[c]) / len(nopool_mae[c]) for c in cps]

    return DataEfficiencyResult(
        checkpoints=cps,
        pool_mae=pool_curve,
        nopool_mae=nopool_curve,
        tolerance=tolerance,
        pool_obs_to_tol=_obs_to_tolerance(cps, pool_curve, tolerance),
        nopool_obs_to_tol=_obs_to_tolerance(cps, nopool_curve, tolerance),
        n_users=n_users,
        seed=seed,
        extra={
            "sparse_pool_mae": pool_curve[0],
            "sparse_nopool_mae": nopool_curve[0],
            "abundant_pool_mae": pool_curve[-1],
            "abundant_nopool_mae": nopool_curve[-1],
        },
    )


# ---------------------------------------------------------------------------
# Figure + CSV (regenerated from the rig; matplotlib is an [eval] extra)
# ---------------------------------------------------------------------------

def _write_csv(result: DataEfficiencyResult, path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_observations", "pool_mae", "nopool_mae"])
        for n, p, q in zip(result.checkpoints, result.pool_mae, result.nopool_mae):
            w.writerow([n, f"{p:.6f}", f"{q:.6f}"])


def _write_figure(result: DataEfficiencyResult, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(result.checkpoints, result.nopool_mae, "o-", label="independent (no pooling)", color="#c0392b")
    ax.plot(result.checkpoints, result.pool_mae, "s-", label="hierarchical pooling (R2)", color="#2471a3")
    ax.axhline(result.tolerance, ls="--", color="gray", lw=1, label=f"tolerance = {result.tolerance}")
    ax.set_xscale("log")
    ax.set_xlabel("logged rest-gap observations per muscle")
    ax.set_ylabel("mean |ρ̂ − ρ_true|  (days⁻¹)")
    ax.set_title("R2 recovery-rate pooling: data efficiency vs independent fits")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def run(output_dir: Optional[Path] = None, make_figure: bool = True) -> Dict[str, object]:
    """Run the experiment, write the CSV (+ figure if matplotlib present), return a summary dict."""
    out = Path(output_dir) if output_dir is not None else _DEFAULT_OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    result = run_data_efficiency_experiment()
    csv_path = out / "data_efficiency.csv"
    _write_csv(result, csv_path)
    fig_path = out / "data_efficiency.png"
    fig_written = _write_figure(result, fig_path) if make_figure else False
    return {
        "result": result,
        "csv": csv_path,
        "figure": fig_path if fig_written else None,
    }


def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=_DEFAULT_OUTPUT_DIR)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    summary = run(output_dir=args.out, make_figure=not args.no_figure)
    r: DataEfficiencyResult = summary["result"]  # type: ignore[assignment]
    print(f"Independent roster: {r.n_users} users (seed {r.seed}); tolerance {r.tolerance} days⁻¹")
    print(f"{'n_obs':>6} | {'pool MAE':>10} | {'no-pool MAE':>11}")
    for n, p, q in zip(r.checkpoints, r.pool_mae, r.nopool_mae):
        print(f"{n:>6} | {p:>10.4f} | {q:>11.4f}")
    print(f"observations-to-tolerance: pooling={r.pool_obs_to_tol}  independent={r.nopool_obs_to_tol}")
    if summary["csv"]:
        print(f"wrote {summary['csv']}")
    if summary["figure"]:
        print(f"wrote {summary['figure']}")


if __name__ == "__main__":
    _main()
