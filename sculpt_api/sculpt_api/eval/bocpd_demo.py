"""Re-convergence demo for R8 Bayesian Online Changepoint Detection (EVAL-ONLY).

The thesis claim (Part I §15 R8 / Part II §1.4): replacing the hand-tuned covariance-inflation seam
(which only forgets stale state when the user *flags* an injury) with **principled BOCPD on the
rest-gap log-rate stream** lets the recovery-rate estimator **re-converge in strictly fewer
observations** after a silent regime change — because the change is *detected from the data* rather
than waiting for a flag — while **not over-triggering** on a no-change control.

Experiment
----------
On an independent roster (seed ``1234`` — the calibration seed, DISTINCT from the eval roster's
seed ``42``), each user/muscle streams noisy rest-gap log-rate observations.  A regime shift (an
injury that changes the muscle's *true* recovery kinetics, ``ρ1 → ρ2``) is injected after a warm-up.
We measure **steps-to-re-converge** (first post-shift step whose pooled ``ρ̂`` is within ``tolerance``
of the new truth ``ρ2``) for two estimators fed the **same** observations:

* **BOCPD** — the pooler with ``recovery_pool_use_bocpd=True``; the change is *silent* (no injury
  flag), so re-convergence relies entirely on data-driven detection.
* **seam** — the pooler with ``recovery_pool_use_bocpd=False`` and no flag: the legacy
  variance-floor tracking (the flat-inflation seam with its trigger un-fired, as happens whenever a
  user does not flag a kinetics change).

A **no-change control** (constant truth) measures the BOCPD false-positive rate.

Honesty: a *perfectly-flagged* seam (injury flagged on the exact shift step) is an upper bound that
BOCPD approaches **without needing the flag** — reported alongside, but the asserted claim is
BOCPD vs the realistic un-flagged seam.

Anti-circularity (Invariant 2): the ground truth is generated **here**, KB-independent and unknown
to the engine; this module does **not** import ``kb/config`` (it builds explicit estimator configs);
it runs on the independent roster, never the eval set.

Run (from ``sculpt_api/``)::

    python -m sculpt_api.eval.bocpd_demo            # -> results/eval/bocpd/

**EVAL-ONLY**: never imported by the product path. matplotlib is an ``[eval]`` extra.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sculpt_api.engine.recovery_pool import RecoveryRatePooler

_RESULTS_ROOT = Path(__file__).parent.parent.parent / "results" / "eval"
_DEFAULT_OUTPUT_DIR = _RESULTS_ROOT / "bocpd"

# Independent roster seed — the CALIBRATION seed, DISTINCT from the eval seed (42).
INDEPENDENT_ROSTER_SEED: int = 1234

MUSCLE: str = "legs"  # a single tracked muscle per user is enough for the re-convergence claim

# --- KB-INDEPENDENT generative truth (unknown to the engine). ---
_TRUE_RHO1_RANGE: Tuple[float, float] = (0.30, 0.50)   # pre-injury recovery rate (days⁻¹)
_INJURY_SHIFT_FACTOR: float = 0.45                      # injury slows recovery: ρ2 = 0.45·ρ1 (≈ −0.8 in log)
_OBS_NOISE_STD: float = 0.15                            # log-space noise on a single rest-gap reading
_REST_GAP_DAYS: Tuple[int, ...] = (1, 2, 3)
_F_BEFORE_RANGE: Tuple[float, float] = (0.40, 0.90)

_WARMUP_STEPS: int = 80      # observations before the injected shift (a WELL-ESTABLISHED user: the
                             # seam's variances have settled to their floors — the realistic regime
                             # in which a silent kinetics change is hardest for the un-flagged seam)
_POST_STEPS: int = 80       # observations after the shift (window to re-converge in)
_TOLERANCE: float = 0.05    # |ρ̂ − ρ2| ≤ tol counts as re-converged (days⁻¹)


# Estimator configs (explicit — NO kb/config import; anti-circularity). Shared partial-pooling
# constants match the shipped defaults so the demo exercises the production estimator.
def _base_cfg() -> Dict[str, object]:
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
        # BOCPD block (mirrors shipped OPEN(cp_*)).
        "cp_hazard_rate": 0.02,
        "cp_obs_variance": 0.20,
        "cp_prior_var": 1.0,
        "cp_detection_threshold": 0.30,
        "cp_run_horizon": 2,
        "cp_max_run_length": 200,
        "cp_injury_hazard_boost": 4.0,
    }


_PARTITION = {MUSCLE: "large_compound_mover"}


def _rest_gap_observation(true_rho: float, rng: random.Random) -> Optional[float]:
    """One noisy rest-gap log-rate observation for a muscle of true rate ``true_rho``."""
    leak_decay = math.exp(-true_rho)
    f_before = rng.uniform(*_F_BEFORE_RANGE)
    delta = rng.choice(_REST_GAP_DAYS)
    f_after = f_before * (leak_decay ** delta) * math.exp(rng.gauss(0.0, _OBS_NOISE_STD))
    f_after = min(f_after, f_before * 0.999)
    return RecoveryRatePooler.rest_gap_log_rate(f_before, f_after, delta)


@dataclass
class ReconvergenceResult:
    n_users: int
    seed: int
    tolerance: float
    warmup_steps: int
    post_steps: int
    bocpd_steps: List[int]            # per-user steps-to-re-converge (BOCPD arm)
    seam_steps: List[int]             # per-user steps-to-re-converge (un-flagged seam arm)
    flagged_seam_steps: List[int]     # per-user (perfectly-flagged seam — honest upper bound)
    bocpd_curve: List[float]          # mean |ρ̂−ρ2| vs post-shift step (BOCPD)
    seam_curve: List[float]           # mean |ρ̂−ρ2| vs post-shift step (seam)
    control_false_positive_rate: float
    extra: Dict[str, float] = field(default_factory=dict)

    @property
    def bocpd_median(self) -> float:
        return statistics.median(self.bocpd_steps)

    @property
    def seam_median(self) -> float:
        return statistics.median(self.seam_steps)

    @property
    def flagged_seam_median(self) -> float:
        return statistics.median(self.flagged_seam_steps)


def _steps_to_reconverge(errors: List[float], tol: float, window: int) -> int:
    """First post-shift step (1-indexed) whose error ≤ tol; ``window`` (a censored max) if never."""
    for k, e in enumerate(errors, start=1):
        if e <= tol:
            return k
    return window


def run_reconvergence_experiment(
    n_users: int = 60,
    seed: int = INDEPENDENT_ROSTER_SEED,
    tolerance: float = _TOLERANCE,
) -> ReconvergenceResult:
    """Run the BOCPD-vs-seam re-convergence experiment on the independent roster."""
    rng = random.Random(seed)
    obs_rng = random.Random(seed + 7)

    bocpd_steps: List[int] = []
    seam_steps: List[int] = []
    flagged_steps: List[int] = []
    bocpd_err_by_step: List[List[float]] = [[] for _ in range(_POST_STEPS)]
    seam_err_by_step: List[List[float]] = [[] for _ in range(_POST_STEPS)]

    control_detections = 0
    control_steps = 0

    for u in range(n_users):
        user = f"cp_user_{u:03d}"
        rho1 = rng.uniform(*_TRUE_RHO1_RANGE)
        rho2 = rho1 * _INJURY_SHIFT_FACTOR

        pooler_bocpd = RecoveryRatePooler({**_base_cfg(), "recovery_pool_use_bocpd": True}, _PARTITION)
        pooler_seam = RecoveryRatePooler({**_base_cfg(), "recovery_pool_use_bocpd": False}, _PARTITION)
        pooler_flag = RecoveryRatePooler({**_base_cfg(), "recovery_pool_use_bocpd": False}, _PARTITION)
        # No-change control runs the BOCPD arm against a CONSTANT truth.
        pooler_ctrl = RecoveryRatePooler({**_base_cfg(), "recovery_pool_use_bocpd": True}, _PARTITION)

        # --- warm-up on regime 1 (settles every estimator) ---
        for _ in range(_WARMUP_STEPS):
            y1 = _rest_gap_observation(rho1, obs_rng)
            yc = _rest_gap_observation(rho1, obs_rng)
            if y1 is not None:
                pooler_bocpd.observe_log_rate(user, MUSCLE, y1)
                pooler_seam.observe_log_rate(user, MUSCLE, y1)
                pooler_flag.observe_log_rate(user, MUSCLE, y1)
            if yc is not None:
                pooler_ctrl.observe_log_rate(user, MUSCLE, yc)

        # --- post-shift: regime 2 (BOCPD/seam) and still regime 1 (control) ---
        bocpd_err: List[float] = []
        seam_err: List[float] = []
        for step in range(_POST_STEPS):
            y2 = _rest_gap_observation(rho2, obs_rng)
            yc = _rest_gap_observation(rho1, obs_rng)
            if y2 is not None:
                pooler_bocpd.observe_log_rate(user, MUSCLE, y2)
                pooler_seam.observe_log_rate(user, MUSCLE, y2)
                # perfectly-flagged seam: injury flagged ONLY on the exact shift step.
                pooler_flag.observe_log_rate(user, MUSCLE, y2, injury=(step == 0))
            if yc is not None:
                res = pooler_ctrl.observe_log_rate(user, MUSCLE, yc)
                control_steps += 1
                control_detections += int(res.get("changepoint", 0.0) > 0.5)

            eb = abs(pooler_bocpd.rho(user, MUSCLE, default=0.35) - rho2)
            es = abs(pooler_seam.rho(user, MUSCLE, default=0.35) - rho2)
            bocpd_err.append(eb)
            seam_err.append(es)
            bocpd_err_by_step[step].append(eb)
            seam_err_by_step[step].append(es)

        bocpd_steps.append(_steps_to_reconverge(bocpd_err, tolerance, _POST_STEPS))
        seam_steps.append(_steps_to_reconverge(seam_err, tolerance, _POST_STEPS))
        # Perfectly-flagged seam (honest upper bound): its own replay with the injury inflation fired
        # exactly on the shift step.
        flagged_steps.append(_flagged_steps_for_user(rho1, rho2, tolerance, seed + 1000 + u))

    bocpd_curve = [statistics.mean(c) if c else float("nan") for c in bocpd_err_by_step]
    seam_curve = [statistics.mean(c) if c else float("nan") for c in seam_err_by_step]
    fp_rate = control_detections / max(control_steps, 1)

    return ReconvergenceResult(
        n_users=n_users,
        seed=seed,
        tolerance=tolerance,
        warmup_steps=_WARMUP_STEPS,
        post_steps=_POST_STEPS,
        bocpd_steps=bocpd_steps,
        seam_steps=seam_steps,
        flagged_seam_steps=flagged_steps,
        bocpd_curve=bocpd_curve,
        seam_curve=seam_curve,
        control_false_positive_rate=fp_rate,
        extra={
            "bocpd_median_steps": statistics.median(bocpd_steps),
            "seam_median_steps": statistics.median(seam_steps),
            "flagged_seam_median_steps": statistics.median(flagged_steps),
            "bocpd_mean_steps": statistics.mean(bocpd_steps),
            "seam_mean_steps": statistics.mean(seam_steps),
        },
    )


def _flagged_steps_for_user(rho1: float, rho2: float, tol: float, seed: int) -> int:
    """Steps-to-re-converge for a perfectly-flagged seam (injury inflation on the shift step)."""
    obs_rng = random.Random(seed)
    pooler = RecoveryRatePooler({**_base_cfg(), "recovery_pool_use_bocpd": False}, _PARTITION)
    user = "flag_user"
    for _ in range(_WARMUP_STEPS):
        y = _rest_gap_observation(rho1, obs_rng)
        if y is not None:
            pooler.observe_log_rate(user, MUSCLE, y)
    errs: List[float] = []
    for step in range(_POST_STEPS):
        y = _rest_gap_observation(rho2, obs_rng)
        if y is not None:
            pooler.observe_log_rate(user, MUSCLE, y, injury=(step == 0))
        errs.append(abs(pooler.rho(user, MUSCLE, default=0.35) - rho2))
    return _steps_to_reconverge(errs, tol, _POST_STEPS)


# ---------------------------------------------------------------------------
# Figure + CSV (regenerated from the rig)
# ---------------------------------------------------------------------------

def _write_csv(result: ReconvergenceResult, path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["post_shift_step", "bocpd_mae", "seam_mae"])
        for k, (b, s) in enumerate(zip(result.bocpd_curve, result.seam_curve), start=1):
            w.writerow([k, f"{b:.6f}", f"{s:.6f}"])


def _write_figure(result: ReconvergenceResult, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    steps = list(range(1, result.post_steps + 1))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(steps, result.seam_curve, "o-", label="flat-inflation seam (un-flagged)", color="#c0392b")
    ax.plot(steps, result.bocpd_curve, "s-", label="BOCPD-driven (R8)", color="#2471a3")
    ax.axhline(result.tolerance, ls="--", color="gray", lw=1, label=f"tolerance = {result.tolerance}")
    ax.set_xlabel("observations since (silent) regime shift")
    ax.set_ylabel("mean |ρ̂ − ρ_true|  (days⁻¹)")
    ax.set_title("R8 BOCPD: re-convergence after a silent recovery-kinetics shift")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def run(output_dir: Optional[Path] = None, make_figure: bool = True) -> Dict[str, object]:
    out = Path(output_dir) if output_dir is not None else _DEFAULT_OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    result = run_reconvergence_experiment()
    csv_path = out / "reconvergence.csv"
    _write_csv(result, csv_path)
    fig_path = out / "reconvergence.png"
    fig_written = _write_figure(result, fig_path) if make_figure else False
    return {"result": result, "csv": csv_path, "figure": fig_path if fig_written else None}


def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=_DEFAULT_OUTPUT_DIR)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    summary = run(output_dir=args.out, make_figure=not args.no_figure)
    r: ReconvergenceResult = summary["result"]  # type: ignore[assignment]
    print(f"Independent roster: {r.n_users} users (seed {r.seed}); tolerance {r.tolerance} days⁻¹")
    print(f"steps-to-re-converge (median):  BOCPD={r.bocpd_median:.1f}  "
          f"un-flagged seam={r.seam_median:.1f}  perfectly-flagged seam={r.flagged_seam_median:.1f}")
    print(f"BOCPD control false-positive rate: {r.control_false_positive_rate:.4f}")
    if summary["csv"]:
        print(f"wrote {summary['csv']}")
    if summary["figure"]:
        print(f"wrote {summary['figure']}")


if __name__ == "__main__":
    _main()
