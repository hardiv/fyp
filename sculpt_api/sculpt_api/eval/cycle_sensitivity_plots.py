"""Phase B figure — cycle-sensitivity ``β_phase`` population-prior → personalised convergence (EVAL-ONLY).

A single fan panel: every user starts at the same weak population prior and the personal posterior
moves to each individual's true ``β_phase`` — fast where the cycle signal is strong, slowly where it is
weak (insensitive / low sleep deficit). Mirrors the sleep-need convergence message. Agg backend;
EVAL/DEV-only (matplotlib).
"""

from __future__ import annotations

from typing import List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from sculpt_api.eval.cycle_sensitivity_sim import CycleSensResult  # noqa: E402

_COLOURS = ["#7f8c8d", "#2980b9", "#27ae60", "#c0392b", "#8e44ad", "#e67e22"]


def cycle_sensitivity_figure(results: List[CycleSensResult], out_path: str) -> str:
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("#fafafa")
    ax.set_facecolor("#fafafa")

    prior = results[0].prior_mean
    ax.axhline(prior, color="#444", linewidth=1.2, linestyle=":", zorder=2,
               label=f"Population prior (β_phase={prior:.2f}, weak)")

    for i, res in enumerate(results):
        colour = _COLOURS[i % len(_COLOURS)]
        ax.axhline(res.user.beta_true, color=colour, linewidth=1.0, linestyle="--", alpha=0.5, zorder=1)
        conv = "never (within run)" if res.converge_day < 0 else f"day {res.converge_day}"
        ax.plot(res.days, res.beta_est, color=colour, linewidth=1.8, zorder=3,
                label=f"{res.user.title}  →  final err {res.final_err:.3f}, converged {conv}")

    ax.set_xlim(0, results[0].days[-1])
    ax.set_ylim(-0.02, max(0.6, max(r.user.beta_true for r in results) + 0.12))
    ax.set_xlabel("Day of personal data", fontsize=10)
    ax.set_ylabel("Cycle sensitivity  β_phase", fontsize=10)
    ax.set_title(
        "Cycle sensitivity β_phase — population prior → personalised (DESIGN_REFERENCE §7 flagship)\n"
        "dashed = each user's true β_phase; the weak prior is wrong for most, and the posterior moves "
        "to the truth (fast when the luteal signal is strong, slow when weak)",
        fontsize=10.5, pad=10)
    ax.grid(axis="y", alpha=0.20, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path
