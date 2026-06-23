"""Sleep-need benchmark figures (EVAL-ONLY).

Two figure families, both rendered from a :class:`~sculpt_api.eval.sleep_simulation.SimResult`:

  * :func:`variant_figure`     — one panel per (rule, user); the estimator-selection comparison
                                 (``results/eval/sleep_benchmarks/variants/<rule>/sleep_compare_<user>.png``).
  * :func:`convergence_figure` — one panel per user; population-prior → personalised convergence
                                 (``results/eval/sleep_benchmarks/convergence/sleep_demo_<user>.png``).

Layout/styling is ported verbatim from the retired root scripts so the regenerated figures match the
historical ``results/`` (cycle-phase bands, recovery-coloured scatter, warm-start region, injury
marker, phase legend, recovery colourbar). Uses the non-interactive Agg backend so the benchmark is
headless + deterministic.

EVAL/DEV-ONLY: imports matplotlib (a ``[dev]`` dependency). Never imported by the product path.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless / deterministic; set before pyplot import

import matplotlib.cm as cm  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.legend import Legend  # noqa: E402

from sculpt_api.eval.sleep_personas import (  # noqa: E402
    CYCLE_LENGTH,
    LIVE_DAYS,
    PHASES,
    POPULATION_BASELINE,
    PRE_TRAIN_DAYS,
    phase_colour,
)
from sculpt_api.eval.sleep_simulation import SimResult  # noqa: E402

REC_VMIN, REC_VMAX = 0.50, 1.0


def _render_panel(result: SimResult, *, title: str, need_label: str, model_label: str,
                  injury_text: str, show_personal_baseline: bool, out_path: str,
                  extra_spans=None) -> str:
    """Shared panel renderer; the figure families differ only in labels/title/baseline/spans.

    ``extra_spans``: optional list of ``(start_day, end_day, label, colour)`` in live-day coordinates
    (x = live day index), used to shade + label scenario windows (overtraining block, stress block …).
    """
    cfg = result.cfg
    CL = CYCLE_LENGTH
    is_female = cfg.is_female
    injured = cfg.injured

    fig, ax = plt.subplots(figsize=(18, 5.5))
    fig.patch.set_facecolor("#fafafa")
    ax.set_facecolor("#fafafa")

    if is_female:
        for d_plot in np.concatenate([result.pretrain_days, result.live_days]):
            cf = ((d_plot + PRE_TRAIN_DAYS) % CL) / CL
            ax.axvspan(d_plot, d_plot + 1, alpha=0.10, color=phase_colour(cf),
                       zorder=0, linewidth=0)
    else:
        ax.axvspan(-PRE_TRAIN_DAYS, 0, alpha=0.06, color="#888", zorder=0)

    for (start, end, _label, colour) in (extra_spans or []):
        ax.axvspan(start, end, alpha=0.12, color=colour, zorder=0, linewidth=0)

    ax.axvline(0, color="#444", linewidth=1.4, zorder=5)

    full_days = np.concatenate([result.pretrain_days, result.live_days])
    full_need = np.concatenate([result.pretrain_need, result.live_need])
    full_model = np.concatenate([result.pretrain_model, result.live_model])

    lo = min(full_need.min(), result.live_actual.min(), full_model.min()) - 0.4
    hi = max(full_need.max(), result.live_actual.max(), full_model.max()) + 0.5
    ax.set_ylim(lo, hi)
    ytop = hi - 0.05 * (hi - lo)

    ax.text(0, ytop, "  Day 0\n  Real data begins", fontsize=7.5, color="#333",
            va="top", zorder=6)
    ax.text(-PRE_TRAIN_DAYS / 2, ytop, "Warm-start\n(population prior)",
            ha="center", va="top", fontsize=8, color="#555", style="italic")

    if injured:
        ax.axvline(cfg.injury.day, color="#c0392b", linewidth=1.2, linestyle="--", zorder=5)
        ax.text(cfg.injury.day + 1, ytop, f"  Day {cfg.injury.day}\n  {injury_text}",
                fontsize=7.5, color="#c0392b", va="top", zorder=6)

    for (start, end, label, colour) in (extra_spans or []):
        ax.text((start + end) / 2.0, lo + 0.06 * (hi - lo), label, ha="center", va="bottom",
                fontsize=7.5, color=colour, style="italic", zorder=6,
                bbox=dict(boxstyle="round,pad=0.2", fc="#fafafa", ec=colour, alpha=0.7, lw=0.6))

    rec_norm = np.clip((result.live_recovery - REC_VMIN) / (REC_VMAX - REC_VMIN), 0.0, 1.0)
    ax.scatter(result.live_days, result.live_actual, s=8, c=plt.cm.RdYlGn(rec_norm), alpha=0.55,
               zorder=2, label="Actual hours slept (colour = recovery)")
    ax.plot(full_days, full_need, color="#c0392b", linewidth=2.0, zorder=4, label=need_label)
    ax.plot(full_days, full_model, color="#27ae60", linewidth=1.6, linestyle="--",
            zorder=3, alpha=0.90, label=model_label)

    ax.axhline(POPULATION_BASELINE, color="#aaa", linewidth=0.8, linestyle=":",
               zorder=1, label="Population baseline (7.0h)")
    if show_personal_baseline:
        ax.axhline(cfg.baseline, color="#c0392b", linewidth=0.7, linestyle=":",
                   alpha=0.4, zorder=1, label=f"Personal baseline ({cfg.baseline}h)")

    if is_female:
        for c in range(0, LIVE_DAYS, CL):
            ax.axvline(c, color="#ddd", linewidth=0.5, zorder=1)

    ax.set_xlim(-PRE_TRAIN_DAYS, LIVE_DAYS)
    ax.set_xlabel("Day  (day 0 = first real user session)", fontsize=10)
    ax.set_ylabel("Sleep (hours)", fontsize=10)
    ax.set_title(title, fontsize=10.5, pad=10)

    ticks = list(range(-PRE_TRAIN_DAYS, LIVE_DAYS + 1, CL))
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks], fontsize=6.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.20, zorder=0)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.88)

    if is_female:
        phase_patches = [mpatches.Patch(facecolor=colour, alpha=0.55, edgecolor="#aaa",
                                        linewidth=0.5, label=name)
                         for name, _, _, colour in PHASES]
        phase_legend = Legend(ax, phase_patches, [p.get_label() for p in phase_patches],
                              title="Cycle phase", title_fontsize=7.5, loc="lower right",
                              fontsize=7, framealpha=0.88, ncol=2, handlelength=1.2,
                              handleheight=0.9)
        ax.add_artist(phase_legend)

    sm = cm.ScalarMappable(cmap="RdYlGn", norm=mcolors.Normalize(vmin=REC_VMIN, vmax=REC_VMAX))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation="vertical", pad=0.01, fraction=0.018, aspect=30)
    cbar.set_label("Recovery score", fontsize=7.5)
    cbar.set_ticks([0.50, 0.62, 0.75, 0.85, 1.0])
    cbar.set_ticklabels(["Poor\n0.50", "0.62", "0.75", "Target\n0.85", "1.0"], fontsize=6.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def variant_figure(result: SimResult, out_path: str) -> str:
    """Estimator-selection panel (matches historical ``results/<rule>/sleep_compare_<user>.png``)."""
    title = (f"[{result.kind}]  {result.cfg.title}\n"
             f"converged MAE={result.mae_final:.2f}h   "
             f"day-to-day jitter={result.jitter:.3f}h   "
             f"turning-point lag={result.turning_point_lag:.0f}d")
    return _render_panel(
        result, title=title,
        need_label="True sleep need", model_label="Estimated green line",
        injury_text="Injury reported", show_personal_baseline=False, out_path=out_path)


def convergence_figure(result: SimResult, out_path: str) -> str:
    """Population-prior → personalised panel (matches historical ``results/sleep_demo_<user>.png``)."""
    from sculpt_api.eval.sleep_personas import BETA1_POP
    title = (f"{result.cfg.title}\n"
             f"β₁ true={result.cfg.beta1_true} vs pinned={BETA1_POP}  ·  "
             f"converged MAE={result.mae_final:.2f}h")
    return _render_panel(
        result, title=title,
        need_label="True sleep need (personal, fixed shape)",
        model_label="Model estimate (population prior → personalised)",
        injury_text="Injury reported by user", show_personal_baseline=True, out_path=out_path)


def scenario_figure(result: SimResult, out_path: str, *, mae_live: float, max_abs_err: float) -> str:
    """Non-cyclical scenario panel (overtraining / restriction / seasonal / confound).

    Shades + labels the scenario windows (from ``cfg.scenario.annotations()``) and titles with the
    tracking metrics. The true-need line carries the scenario's need shift; the model estimate shows
    whether recovery alone tracks it (tracking scenarios) or mis-attributes it (the confound)."""
    scenario = result.cfg.scenario
    spans = scenario.annotations() if scenario is not None else []
    expectation = getattr(scenario, "expectation", "")
    title = (f"{result.cfg.title}\n"
             f"live-phase MAE={mae_live:.2f}h   max |error|={max_abs_err:.2f}h"
             + (f"   ·  expected: {expectation}" if expectation else ""))
    return _render_panel(
        result, title=title,
        need_label="True sleep need (latent)",
        model_label="Model estimate (sees only hours + recovery)",
        injury_text="Injury", show_personal_baseline=True, out_path=out_path,
        extra_spans=spans)
