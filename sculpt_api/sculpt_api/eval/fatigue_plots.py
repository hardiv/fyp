"""Fatigue-EKF benchmark figure (EVAL-ONLY).

One overlay panel per user: the true latent fatigue ``f_m(t)`` against the three production-EKF
variants (``accumulator`` predict-only, ``ekf-work``, ``ekf-full``). Training days are ticked along
the axis. The panel is simultaneously the *convergence* figure (does the filter track the latent?)
and the *variant comparison* (what does the correct step buy over the pure accumulator?) — the R10
evidence (locked decision #14).

Uses the non-interactive Agg backend so the benchmark is headless + deterministic. EVAL/DEV-ONLY:
imports matplotlib. Never imported by the product path.
"""

from __future__ import annotations

from typing import Dict, Mapping

import matplotlib

matplotlib.use("Agg")  # headless / deterministic; set before pyplot import

import matplotlib.pyplot as plt  # noqa: E402

from sculpt_api.eval.fatigue_simulation import FatigueSimResult, MUSCLE, TRAIN_EVERY  # noqa: E402

# Fixed per-variant styling so every panel reads the same way.
_STYLE = {
    "accumulator": dict(color="#999999", linestyle="--", linewidth=1.4, label="accumulator (predict-only)"),
    "ekf-work": dict(color="#2980b9", linestyle="-", linewidth=1.5, label="EKF + work residual"),
    "ekf-full": dict(color="#27ae60", linestyle="-", linewidth=1.8, label="EKF + work + RPE (shipped)"),
}
_ORDER = ("accumulator", "ekf-work", "ekf-full")


def fatigue_figure(results: Mapping[str, FatigueSimResult], out_path: str) -> str:
    """Render the per-user overlay panel from a variant → result mapping."""
    any_res = next(iter(results.values()))
    days = any_res.days
    f_true = any_res.f_true
    train_days = any_res.train_days

    fig, ax = plt.subplots(figsize=(16, 5.0))
    fig.patch.set_facecolor("#fafafa")
    ax.set_facecolor("#fafafa")

    # True latent fatigue (the target every variant is trying to recover).
    ax.plot(days, f_true, color="#c0392b", linewidth=2.4, zorder=4,
            label=f"True fatigue f_{MUSCLE}(t)  (hidden leaky integrator)")
    ax.fill_between(days, 0, f_true, color="#c0392b", alpha=0.05, zorder=0)

    for variant in _ORDER:
        res = results[variant]
        ax.plot(res.days, res.f_est, zorder=3, alpha=0.95, **_STYLE[variant])

    # Training-day ticks along the bottom.
    ymin = 0.0
    for td in train_days:
        ax.plot([td, td], [ymin, ymin + 0.012], color="#444", linewidth=0.6, zorder=2)
    ax.plot([], [], color="#444", linewidth=0.6, label=f"Training day (every {TRAIN_EVERY}d)")

    ax.set_xlim(0, days[-1])
    ax.set_ylim(0.0, max(0.6, float(f_true.max()) + 0.12))
    ax.set_xlabel("Day", fontsize=10)
    ax.set_ylabel("Per-muscle fatigue  f ∈ [0,1]", fontsize=10)

    mae = {v: results[v].mae_final for v in _ORDER}
    ax.set_title(
        f"Fatigue filtered latent (R10) — {any_res.user_id}   "
        f"[converged MAE]  accumulator={mae['accumulator']:.3f}   "
        f"ekf-work={mae['ekf-work']:.3f}   ekf-full={mae['ekf-full']:.3f}",
        fontsize=10.5, pad=10)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.20, zorder=0)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9, ncol=2)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path
