"""Estimator benchmarks — one command regenerates every figure + the numeric summaries (EVAL-ONLY).

Covers the two latent-state estimators that share the **predict/correct filtering family**
(Appendix A.1 / locked decision #14):

  * **Sleep need** (Kalman state-space) — :func:`run_sleep_benchmarks`, below.
  * **Per-muscle fatigue** (filtered-latent EKF, R10) — :func:`run_fatigue_benchmarks`.

``python -m sculpt_api.eval.benchmarks`` runs both. The fatigue rig lives in ``fatigue_simulation`` /
``fatigue_plots``; this module orchestrates output + summaries for both. R(t) systemic recovery is a
deterministic structured function (not a converging filter), so it has no estimator-selection
benchmark here — it is exercised by the decision/faithfulness harness (``run_eval``).

--- Sleep-need section ---

Reproduces, from the eval rig and against the **production** estimator, the two figure families the
retired root scripts (``../sleep_need_demo.py``, ``../sleep_need_rules_compare.py``) used to generate:

  1. VARIANT COMPARISON (estimator selection, DESIGN_REFERENCE A.1). For every (rule, user) it draws a
     panel and records (MAE, day-to-day jitter, turning-point lag), then writes a per-rule summary so
     the responsiveness-vs-smoothness trade-off is *quantified*, not just shown. The ``kalman`` column
     is the shipped ``SleepNeedEstimator``; the other five rules are eval-only comparators
     (``sleep_estimators``).
  2. CONVERGENCE FIGURES (population-prior → personalised) for the 5F+5M roster, drawn from the same
     production-Kalman runs used by the variant comparison (no recompute, guaranteed consistent).

Run (from ``sculpt_api/``)::

    python -m sculpt_api.eval.benchmarks                 # -> results/eval/sleep_benchmarks/
    python -m sculpt_api.eval.benchmarks --out /tmp/bench

Seeded + deterministic. Outputs (under ``results/eval/`` alongside the regret harness's
``eval_results.csv`` — all eval-rig artefacts share one root)::

    results/eval/sleep_benchmarks/variants/<rule>/sleep_compare_<user>.png
    results/eval/sleep_benchmarks/convergence/sleep_demo_<user>.png
    results/eval/sleep_benchmarks/summary.csv   # per-(rule,user) MAE/jitter/lag + per-rule means
    results/eval/sleep_benchmarks/summary.md    # human-readable per-rule table

**EVAL-ONLY**: never imported by the product path. matplotlib/numpy are ``[dev]`` dependencies.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from sculpt_api.eval.sleep_personas import RULES, USERS
from sculpt_api.eval.sleep_simulation import SimResult, simulate

_RESULTS_ROOT = Path(__file__).parent.parent.parent / "results" / "eval"
_DEFAULT_OUTPUT_DIR = _RESULTS_ROOT / "sleep_benchmarks"
_DEFAULT_FATIGUE_DIR = _RESULTS_ROOT / "fatigue_benchmarks"


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def run_sleep_benchmarks(
    output_dir: Optional[Path] = None,
    config: Optional[Mapping[str, Any]] = None,
    *,
    make_figures: bool = True,
) -> Dict[str, Any]:
    """Regenerate every sleep-need benchmark figure + numeric summary.

    Args:
        output_dir: destination (default ``results/benchmarks/``).
        config: engine config (default ``kb.config.get_config()``) — drives the production Kalman.
        make_figures: if False, run the simulations + metrics only (fast smoke path, no PNGs).

    Returns a summary dict: ``per_rule`` (mean MAE/jitter/lag), ``per_cell`` (per (rule,user)),
    ``figures`` (written paths), and the output paths. The production Kalman runs even when
    ``make_figures`` is False, so the numeric assertions always exercise shipped code.
    """
    if config is None:
        from sculpt_api.kb.config import get_config
        config = get_config()
    out = Path(output_dir) if output_dir is not None else _DEFAULT_OUTPUT_DIR

    variants_dir = out / "variants"
    convergence_dir = out / "convergence"
    if make_figures:
        from sculpt_api.eval import sleep_plots  # lazy: only import matplotlib when plotting
        out.mkdir(parents=True, exist_ok=True)
        convergence_dir.mkdir(parents=True, exist_ok=True)

    per_cell: Dict[str, Dict[str, Dict[str, float]]] = {k: {} for k in RULES}
    figures: List[str] = []
    kalman_results: Dict[str, SimResult] = {}

    # --- 1. Variant comparison: every (rule, user) ---------------------------
    for cfg in USERS:
        for kind in RULES:
            result = simulate(cfg, kind, config)
            per_cell[kind][cfg.name] = {
                "mae": result.mae_final,
                "jitter": result.jitter,
                "lag": result.turning_point_lag,
            }
            if kind == "kalman":
                kalman_results[cfg.name] = result
            if make_figures:
                rule_dir = variants_dir / kind
                rule_dir.mkdir(parents=True, exist_ok=True)
                fig_path = rule_dir / f"sleep_compare_{cfg.name}.png"
                figures.append(sleep_plots.variant_figure(result, str(fig_path)))

    # --- 2. Convergence figures: production Kalman per user ------------------
    if make_figures:
        for cfg in USERS:
            fig_path = convergence_dir / f"sleep_demo_{cfg.name}.png"
            figures.append(sleep_plots.convergence_figure(kalman_results[cfg.name], str(fig_path)))

    # --- Per-rule aggregate summary -----------------------------------------
    per_rule: Dict[str, Dict[str, float]] = {}
    for kind in RULES:
        cells = per_cell[kind].values()
        per_rule[kind] = {
            "mae": _mean([c["mae"] for c in cells]),
            "jitter": _mean([c["jitter"] for c in cells]),
            "lag": _mean([c["lag"] for c in cells]),
        }

    summary: Dict[str, Any] = {
        "per_rule": per_rule,
        "per_cell": per_cell,
        "figures": figures,
        "output_dir": str(out),
        "variants_dir": str(variants_dir),
        "convergence_dir": str(convergence_dir),
        "summary_csv": None,
        "summary_md": None,
    }

    if make_figures:
        summary["summary_csv"] = _write_csv(out, per_cell, per_rule)
        summary["summary_md"] = _write_markdown(out, per_rule)

    return summary


def _write_csv(out: Path, per_cell, per_rule) -> str:
    path = out / "summary.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scope", "rule", "user", "mae_h", "jitter_h", "turning_point_lag_d"])
        for kind in RULES:
            for cfg in USERS:
                c = per_cell[kind][cfg.name]
                writer.writerow([
                    "cell", kind, cfg.name,
                    f"{c['mae']:.4f}", f"{c['jitter']:.4f}", f"{c['lag']:.1f}",
                ])
        for kind in RULES:
            r = per_rule[kind]
            writer.writerow([
                "rule_mean", kind, "ALL",
                f"{r['mae']:.4f}", f"{r['jitter']:.4f}", f"{r['lag']:.2f}",
            ])
    return str(path)


def _write_markdown(out: Path, per_rule) -> str:
    path = out / "summary.md"
    lines = [
        "# Sleep-need estimator selection — per-rule summary",
        "",
        "Mean over the 5F + 5M roster (DESIGN_REFERENCE Appendix A.1). `kalman` is the **production**",
        "`SleepNeedEstimator`; the other five rules are eval-only comparators. The responsiveness-vs-",
        "smoothness trade-off is read off three columns: lower **MAE** = more accurate; lower **jitter**",
        "= smoother/more predictable; lower **lag** = more responsive to the cycle/injury turning points.",
        "",
        "| rule | mean MAE (h) | mean jitter (h) | mean turning-point lag (d) |",
        "|------|-------------:|----------------:|---------------------------:|",
    ]
    for kind in RULES:
        r = per_rule[kind]
        marker = " **(selected)**" if kind == "kalman" else ""
        lines.append(
            f"| {kind}{marker} | {r['mae']:.3f} | {r['jitter']:.3f} | {r['lag']:.2f} |")
    lines.append("")
    worst_mae = max(per_rule[k]["mae"] for k in RULES if k != "kalman")
    lines.append(
        f"Kalman mean MAE = {per_rule['kalman']['mae']:.3f} h "
        f"(worst comparator mean MAE = {worst_mae:.3f} h).")
    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return str(path)


def run_fatigue_benchmarks(
    output_dir: Optional[Path] = None,
    config: Optional[Mapping[str, Any]] = None,
    *,
    make_figures: bool = True,
) -> Dict[str, Any]:
    """Regenerate the fatigue filtered-latent (R10) benchmark figures + numeric summary.

    Compares three variants of the **production** ``FatigueEKF`` (``accumulator`` predict-only,
    ``ekf-work``, ``ekf-full``) against the simulator's hidden leaky-integrator fatigue truth. Returns
    a summary dict: ``per_variant`` (mean MAE/jitter), ``per_cell`` (per (variant,user)), ``figures``,
    and output paths. Production EKF runs even when ``make_figures`` is False.
    """
    if config is None:
        from sculpt_api.kb.config import get_config
        config = get_config()
    from sculpt_api.eval.fatigue_simulation import VARIANTS, make_users, simulate_user

    out = Path(output_dir) if output_dir is not None else _DEFAULT_FATIGUE_DIR
    if make_figures:
        from sculpt_api.eval import fatigue_plots
        out.mkdir(parents=True, exist_ok=True)

    users = make_users()
    per_cell: Dict[str, Dict[str, Dict[str, float]]] = {v: {} for v in VARIANTS}
    figures: List[str] = []

    for i, user in enumerate(users):
        results = simulate_user(user, config, seed=1000 + i)
        for variant in VARIANTS:
            r = results[variant]
            per_cell[variant][user.user_id] = {
                "mae": r.mae_final, "mae_all": r.mae_all, "jitter": r.jitter,
            }
        if make_figures:
            fig_path = out / f"fatigue_{user.user_id}.png"
            figures.append(fatigue_plots.fatigue_figure(results, str(fig_path)))

    per_variant: Dict[str, Dict[str, float]] = {}
    for variant in VARIANTS:
        cells = per_cell[variant].values()
        per_variant[variant] = {
            "mae": _mean([c["mae"] for c in cells]),
            "mae_all": _mean([c["mae_all"] for c in cells]),
            "jitter": _mean([c["jitter"] for c in cells]),
        }

    summary: Dict[str, Any] = {
        "per_variant": per_variant,
        "per_cell": per_cell,
        "figures": figures,
        "output_dir": str(out),
        "summary_csv": None,
        "summary_md": None,
    }
    if make_figures:
        summary["summary_csv"] = _write_fatigue_csv(out, per_cell, per_variant, users)
        summary["summary_md"] = _write_fatigue_markdown(out, per_variant)
    return summary


def _write_fatigue_csv(out: Path, per_cell, per_variant, users) -> str:
    from sculpt_api.eval.fatigue_simulation import VARIANTS
    path = out / "summary.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scope", "variant", "user", "mae_final", "mae_all", "jitter"])
        for variant in VARIANTS:
            for user in users:
                c = per_cell[variant][user.user_id]
                writer.writerow(["cell", variant, user.user_id,
                                 f"{c['mae']:.4f}", f"{c['mae_all']:.4f}", f"{c['jitter']:.4f}"])
        for variant in VARIANTS:
            v = per_variant[variant]
            writer.writerow(["variant_mean", variant, "ALL",
                             f"{v['mae']:.4f}", f"{v['mae_all']:.4f}", f"{v['jitter']:.4f}"])
    return str(path)


def _write_fatigue_markdown(out: Path, per_variant) -> str:
    from sculpt_api.eval.fatigue_simulation import VARIANTS
    path = out / "summary.md"
    lines = [
        "# Fatigue filtered-latent (R10) — per-variant summary",
        "",
        "Mean converged MAE of the per-muscle fatigue estimate vs the simulator's hidden leaky-integrator",
        "truth, over the synthetic roster. All three variants run the **production** `FatigueEKF`; they",
        "differ only in the correct step: `accumulator` is predict-only (the pre-R10 computed accumulator,",
        "D1), `ekf-work` adds the objective work-residual correction, `ekf-full` adds the RPE residual",
        "(the shipped §2.7 fusion). Lower MAE = the estimate tracks the true latent more closely.",
        "",
        "| variant | mean MAE (final) | mean MAE (all) | mean jitter |",
        "|---------|-----------------:|---------------:|------------:|",
    ]
    for variant in VARIANTS:
        v = per_variant[variant]
        marker = " **(shipped)**" if variant == "ekf-full" else ""
        lines.append(f"| {variant}{marker} | {v['mae']:.3f} | {v['mae_all']:.3f} | {v['jitter']:.3f} |")
    lines.append("")
    acc = per_variant["accumulator"]["mae"]
    full = per_variant["ekf-full"]["mae"]
    drop = 100.0 * (acc - full) / acc if acc > 0 else float("nan")
    lines.append(
        f"The correct step buys a {drop:.0f}% reduction in converged MAE "
        f"(accumulator {acc:.3f} → ekf-full {full:.3f}) — the R10 evidence that the filtered latent "
        f"beats the pure computed accumulator (locked decision #14).")
    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return str(path)


def run_scenario_benchmarks(
    output_dir: Optional[Path] = None,
    config: Optional[Mapping[str, Any]] = None,
    *,
    make_figures: bool = True,
) -> Dict[str, Any]:
    """Regenerate the non-cyclical sleep-need scenario figures + summary (overtraining, restriction,
    seasonal drift, stress confound). Each runs the **production** Kalman estimator on a persona whose
    latent need / habit / recovery is driven by a :class:`~sculpt_api.eval.sleep_scenarios.Scenario`.

    Returns a summary dict: ``per_scenario`` (mae_live, max_abs_err, mae_final, expectation), the
    figure paths, and output paths.
    """
    import numpy as np

    if config is None:
        from sculpt_api.kb.config import get_config
        config = get_config()
    from sculpt_api.eval.sleep_scenarios import SCENARIO_USERS

    out = Path(output_dir) if output_dir is not None else (_DEFAULT_OUTPUT_DIR / "scenarios")
    if make_figures:
        from sculpt_api.eval import sleep_plots
        out.mkdir(parents=True, exist_ok=True)

    per_scenario: Dict[str, Dict[str, Any]] = {}
    figures: List[str] = []

    # Skip the warm-start settling window so metrics reflect the scenario, not the cold-start ease
    # from the population prior to the personal baseline (all scenario onsets are well after day 40).
    settle = 40
    for cfg in SCENARIO_USERS:
        result = simulate(cfg, "kalman", config)
        err = np.abs(result.live_model[settle:] - result.live_need[settle:])
        mae_live = float(np.mean(err))
        max_abs_err = float(np.max(err))
        per_scenario[cfg.name] = {
            "title": cfg.title,
            "mae_live": mae_live,
            "max_abs_err": max_abs_err,
            "mae_final": result.mae_final,
            "expectation": getattr(cfg.scenario, "expectation", ""),
        }
        if make_figures:
            fig_path = out / f"sleep_scenario_{cfg.name}.png"
            figures.append(sleep_plots.scenario_figure(
                result, str(fig_path), mae_live=mae_live, max_abs_err=max_abs_err))

    summary: Dict[str, Any] = {
        "per_scenario": per_scenario,
        "figures": figures,
        "output_dir": str(out),
        "summary_csv": None,
        "summary_md": None,
    }
    if make_figures:
        summary["summary_csv"] = _write_scenario_csv(out, per_scenario)
        summary["summary_md"] = _write_scenario_markdown(out, per_scenario)
    return summary


def _write_scenario_csv(out: Path, per_scenario) -> str:
    path = out / "summary.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "mae_live_h", "max_abs_err_h", "mae_final_h", "expectation"])
        for name, s in per_scenario.items():
            writer.writerow([name, f"{s['mae_live']:.4f}", f"{s['max_abs_err']:.4f}",
                             f"{s['mae_final']:.4f}", s["expectation"]])
    return str(path)


def _write_scenario_markdown(out: Path, per_scenario) -> str:
    path = out / "summary.md"
    lines = [
        "# Sleep-need estimator — non-cyclical scenarios",
        "",
        "How factors *other than* cycle/injury move the estimate. The estimator has **no sensor** for",
        "training load, stress, season or habit — it sees only `(hours, recovery, cycle)` — so each",
        "factor acts only *through recovery*. Three scenarios are **tracking** tests (lower MAE = the",
        "estimate correctly follows / holds true need); `s4_stress_confound` is a **confound** where the",
        "true need is flat and the estimate *should not* move — its `max |error|` is the misattribution,",
        "the identifiability limit that motivates a multi-channel R(t).",
        "",
        "| scenario | live-phase MAE (h) | max \\|error\\| (h) | what good looks like |",
        "|----------|-------------------:|-----------------:|----------------------|",
    ]
    for name, s in per_scenario.items():
        lines.append(f"| {name} | {s['mae_live']:.3f} | {s['max_abs_err']:.3f} | {s['expectation']} |")
    lines.append("")
    conf = per_scenario.get("s4_stress_confound")
    if conf:
        lines.append(
            f"**Confound reading.** `s4_stress_confound` true need is flat, yet the estimate moves by up "
            f"to {conf['max_abs_err']:.2f} h during the stress block — the filter cannot tell a non-sleep "
            f"recovery drop from a genuine need rise (β₁, r* fixed). The full system separates these via "
            f"the R(t) strain/HRV/illness channels; the bare sleep-need filter cannot, and showing it is "
            f"the point.")
    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return str(path)


def run_cycle_recovery_benchmark(
    output_dir: Optional[Path] = None,
    config: Optional[Mapping[str, Any]] = None,
    *,
    make_figures: bool = True,
) -> Dict[str, Any]:
    """Phase A — characterise the shipped cycle → recovery → readiness modulation (deterministic).

    Sweeps the **production** R(t) across the cycle at several sleep-deficit levels and reports the
    luteal suppression per level (0 at zero deficit — the cycle only scales the sleep-deficit edge).
    Returns ``per_deficit`` suppression metrics + the figure path.
    """
    if config is None:
        from sculpt_api.kb.config import get_config
        config = get_config()
    from sculpt_api.eval.cycle_recovery import sweep_cycle

    out = Path(output_dir) if output_dir is not None else (_RESULTS_ROOT / "cycle_recovery")
    result = sweep_cycle(config)

    per_deficit = {f"{d:.0f}h": s for d, s in result.suppression.items()}
    figures: List[str] = []
    summary_csv = summary_md = None

    if make_figures:
        from sculpt_api.eval import cycle_plots
        out.mkdir(parents=True, exist_ok=True)
        fig_path = out / "cycle_recovery_readiness.png"
        figures.append(cycle_plots.cycle_recovery_figure(result, str(fig_path)))
        summary_csv = _write_cycle_csv(out, result)
        summary_md = _write_cycle_markdown(out, result)

    return {
        "modulation_amp": result.modulation_amp,
        "per_deficit": per_deficit,
        "figures": figures,
        "output_dir": str(out),
        "summary_csv": summary_csv,
        "summary_md": summary_md,
    }


def _write_cycle_csv(out: Path, result) -> str:
    path = out / "summary.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sleep_deficit_h", "R_follicular", "R_luteal", "drop_R", "drop_pct",
                         "drop_readiness"])
        for d, s in result.suppression.items():
            writer.writerow([f"{d:.1f}", f"{s['R_foll']:.4f}", f"{s['R_lut']:.4f}",
                             f"{s['drop_R']:.4f}", f"{s['drop_pct']:.2f}", f"{s['drop_readiness']:.4f}"])
    return str(path)


def _write_cycle_markdown(out: Path, result) -> str:
    path = out / "summary.md"
    lines = [
        "# Cycle → recovery / readiness (Phase A — shipped modulation)",
        "",
        "The menstrual cycle does **not** enter the per-muscle fatigue EKF (locked #14). It reaches the",
        "recovery axis `R(t)`: `engine/bodystate.py` scales the **sleep-deficit** edge by",
        f"`m_phase(c)=1+amp·max(0,sin(2π(c−0.5)))` (peak mid-luteal, **amp={result.modulation_amp:.2f}**, a",
        "fixed weak prior from the catalogue — *not* learned/personalised; that is Phase B). Because only",
        "the sleep-deficit edge is modulated, the cycle's effect is **conditional on a sleep deficit**:",
        "",
        "| sleep deficit | R follicular | R luteal | luteal drop | drop % | readiness drop |",
        "|---------------|-------------:|---------:|------------:|-------:|---------------:|",
    ]
    for d, s in result.suppression.items():
        lines.append(f"| {d:.0f} h | {s['R_foll']:.3f} | {s['R_lut']:.3f} | {s['drop_R']:.3f} | "
                     f"{s['drop_pct']:.1f}% | {s['drop_readiness']:.3f} |")
    lines.append("")
    lines.append(
        "At **zero** sleep deficit the luteal phase costs nothing (the modulation has nothing to scale); "
        "the same debt costs progressively more recovery in luteal as the deficit grows — the §8 "
        "interaction primitive (a *modulation*, not an additive penalty). The amplitude is a fixed weak "
        "prior here; **Phase B** makes it a learned, partially-pooled per-user `β_phase` and benchmarks "
        "its population-prior → personalised convergence (DESIGN_REFERENCE §7 flagship).")
    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return str(path)


def run_cycle_sensitivity_benchmark(
    output_dir: Optional[Path] = None,
    config: Optional[Mapping[str, Any]] = None,
    *,
    make_figures: bool = True,
) -> Dict[str, Any]:
    """Phase B — population-prior → personalised convergence of the learned β_phase (§7 flagship).

    Drives the **production** ``CycleSensitivityEstimator`` over synthetic users with different true
    cycle sensitivities. Returns ``per_user`` (true/final estimate/error/convergence) + the figure.
    """
    if config is None:
        from sculpt_api.kb.config import get_config
        config = get_config()
    from sculpt_api.eval.cycle_sensitivity_sim import simulate_all

    out = Path(output_dir) if output_dir is not None else (_RESULTS_ROOT / "cycle_sensitivity")
    results = simulate_all(config)

    per_user = {
        r.user.name: {
            "beta_true": r.user.beta_true,
            "final_est": float(r.beta_est[-1]),
            "final_err": r.final_err,
            "converge_day": r.converge_day,
        }
        for r in results
    }
    mean_final_err = _mean([r.final_err for r in results])

    figures: List[str] = []
    summary_csv = summary_md = None
    if make_figures:
        from sculpt_api.eval import cycle_sensitivity_plots
        out.mkdir(parents=True, exist_ok=True)
        fig_path = out / "cycle_sensitivity_convergence.png"
        figures.append(cycle_sensitivity_plots.cycle_sensitivity_figure(results, str(fig_path)))
        summary_csv = _write_cycle_sens_csv(out, per_user, results[0].prior_mean)
        summary_md = _write_cycle_sens_markdown(out, per_user, results[0].prior_mean, mean_final_err)

    return {
        "prior_mean": results[0].prior_mean,
        "per_user": per_user,
        "mean_final_err": mean_final_err,
        "figures": figures,
        "output_dir": str(out),
        "summary_csv": summary_csv,
        "summary_md": summary_md,
    }


def _write_cycle_sens_csv(out: Path, per_user, prior_mean) -> str:
    path = out / "summary.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["user", "beta_true", "prior_mean", "final_est", "final_err", "converge_day"])
        for name, s in per_user.items():
            writer.writerow([name, f"{s['beta_true']:.3f}", f"{prior_mean:.3f}",
                             f"{s['final_est']:.4f}", f"{s['final_err']:.4f}", s["converge_day"]])
    return str(path)


def _write_cycle_sens_markdown(out: Path, per_user, prior_mean, mean_final_err) -> str:
    path = out / "summary.md"
    lines = [
        "# Cycle sensitivity β_phase — population-prior → personalised (Phase B, §7 flagship)",
        "",
        f"Every user starts at the **weak** population prior β_phase={prior_mean:.2f}; the personal",
        "posterior moves to each individual's true sensitivity from recovery data (the production",
        "`CycleSensitivityEstimator`). This is the case study where personalisation does the real work —",
        "the population value is contested, so the prior is deliberately weak and is *wrong* for most",
        "users. β_phase is only identified on **luteal days with a sleep deficit**, so convergence is",
        "fast when that signal is strong and slow when it is weak (insensitive / low deficit).",
        "",
        "| user | true β_phase | final estimate | final err | converged |",
        "|------|-------------:|---------------:|----------:|-----------|",
    ]
    for name, s in per_user.items():
        conv = "—" if s["converge_day"] < 0 else f"day {s['converge_day']}"
        lines.append(f"| {name} | {s['beta_true']:.2f} | {s['final_est']:.3f} | {s['final_err']:.3f} | {conv} |")
    lines.append("")
    lines.append(f"Mean final-window error = {mean_final_err:.3f}. The insensitive (β=0) and low-deficit "
                 "users converge slowest — β_phase is weakly identified when the luteal×deficit signal is "
                 "small, an honest dependence on data exposure (not a defect).")
    lines.append("")
    lines.append("**Integration note.** Wired into the live engine: the per-user posterior β_phase is "
                 "persisted in `api/store.py` and supplied to `bodystate` via `cycle_phase_amp_override` "
                 "(set on `/v1/recommend`, updated from the recovery outcome on `/v1/outcome`), "
                 "replacing the fixed catalogue amplitude. Cold users sit at the population prior.")
    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return str(path)


def _print_cycle_sensitivity_summary(summary: Dict[str, Any]) -> None:
    print(f"Cycle sensitivity β_phase convergence (prior={summary['prior_mean']:.2f}):")
    header = f"{'user':<20}{'true':>7}{'final':>9}{'err':>8}{'converged':>12}"
    print(header)
    print("-" * len(header))
    for name, s in summary["per_user"].items():
        conv = "—" if s["converge_day"] < 0 else f"day {s['converge_day']}"
        print(f"{name:<20}{s['beta_true']:>7.2f}{s['final_est']:>9.3f}{s['final_err']:>8.3f}{conv:>12}")
    print()
    if summary["figures"]:
        print(f"Wrote {len(summary['figures'])} figure(s) to {summary['output_dir']}")
    if summary["summary_md"]:
        print(f"Summary table: {summary['summary_md']}")


def _print_cycle_summary(summary: Dict[str, Any]) -> None:
    print(f"Cycle → recovery/readiness (shipped modulation amp={summary['modulation_amp']:.2f}):")
    header = f"{'sleep deficit':<16}{'R foll':>9}{'R luteal':>10}{'luteal drop':>13}"
    print(header)
    print("-" * len(header))
    for d, s in summary["per_deficit"].items():
        print(f"{d:<16}{s['R_foll']:>9.3f}{s['R_lut']:>10.3f}{s['drop_R']:>10.3f} ({s['drop_pct']:.1f}%)")
    print()
    if summary["figures"]:
        print(f"Wrote {len(summary['figures'])} figure(s) to {summary['output_dir']}")
    if summary["summary_md"]:
        print(f"Summary table: {summary['summary_md']}")


def _print_scenario_summary(summary: Dict[str, Any]) -> None:
    print("Sleep-need non-cyclical scenarios:")
    header = f"{'scenario':<22}{'MAE live':>10}{'max|err|':>10}"
    print(header)
    print("-" * len(header))
    for name, s in summary["per_scenario"].items():
        print(f"{name:<22}{s['mae_live']:>10.3f}{s['max_abs_err']:>10.3f}")
    print()
    print(f"Wrote {len(summary['figures'])} figures to {summary['output_dir']}")
    if summary["summary_md"]:
        print(f"Summary table: {summary['summary_md']}")


def _print_sleep_summary(summary: Dict[str, Any]) -> None:
    per_rule = summary["per_rule"]
    print("Sleep-need estimator selection:")
    header = f"{'rule':<18}{'MAE (h)':>12}{'jitter (h)':>14}{'lag (d)':>10}"
    print(header)
    print("-" * len(header))
    for kind in RULES:
        r = per_rule[kind]
        print(f"{kind:<18}{r['mae']:>12.3f}{r['jitter']:>14.3f}{r['lag']:>10.2f}")
    print()
    print(f"Wrote {len(summary['figures'])} figures to {summary['output_dir']}")
    if summary["summary_md"]:
        print(f"Summary table: {summary['summary_md']}")


def _print_fatigue_summary(summary: Dict[str, Any]) -> None:
    from sculpt_api.eval.fatigue_simulation import VARIANTS
    per_variant = summary["per_variant"]
    print("Fatigue filtered-latent (R10):")
    header = f"{'variant':<18}{'MAE final':>12}{'MAE all':>12}{'jitter':>10}"
    print(header)
    print("-" * len(header))
    for variant in VARIANTS:
        v = per_variant[variant]
        print(f"{variant:<18}{v['mae']:>12.3f}{v['mae_all']:>12.3f}{v['jitter']:>10.3f}")
    print()
    print(f"Wrote {len(summary['figures'])} figures to {summary['output_dir']}")
    if summary["summary_md"]:
        print(f"Summary table: {summary['summary_md']}")


# Back-compat alias (the sleep-only printer used before the fatigue rig landed).
_print_summary = _print_sleep_summary


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate the estimator benchmark figures + summaries (sleep-need + fatigue).")
    parser.add_argument("--out", type=Path, default=None,
                        help="output ROOT (default: sculpt_api/results/eval/); "
                             "sleep → <root>/sleep_benchmarks, fatigue → <root>/fatigue_benchmarks")
    parser.add_argument("--only", choices=["sleep", "fatigue", "decision"], default=None,
                        help="run only one benchmark (default: all)")
    parser.add_argument("--no-figures", action="store_true",
                        help="compute metrics only (no PNGs) — fast")
    args = parser.parse_args(argv)
    make_figures = not args.no_figures
    root = args.out

    if args.only != "fatigue":
        sleep_out = (root / "sleep_benchmarks") if root is not None else None
        _print_sleep_summary(run_sleep_benchmarks(output_dir=sleep_out, make_figures=make_figures))
        print()
        scen_out = (sleep_out / "scenarios") if sleep_out is not None else None
        _print_scenario_summary(run_scenario_benchmarks(output_dir=scen_out, make_figures=make_figures))
        print()
        cyc_out = (root / "cycle_recovery") if root is not None else None
        _print_cycle_summary(run_cycle_recovery_benchmark(output_dir=cyc_out, make_figures=make_figures))
        print()
        cs_out = (root / "cycle_sensitivity") if root is not None else None
        _print_cycle_sensitivity_summary(
            run_cycle_sensitivity_benchmark(output_dir=cs_out, make_figures=make_figures))
        print()
    if args.only not in ("sleep", "decision"):
        fatigue_out = (root / "fatigue_benchmarks") if root is not None else None
        _print_fatigue_summary(run_fatigue_benchmarks(output_dir=fatigue_out, make_figures=make_figures))

    if args.only in (None, "decision"):
        # Three-way decision/faithfulness harness (C11): engine vs fair baseline vs oracle
        # skyline. Pure-Python (no figures); writes eval_results.csv + three_way_comparison.md.
        from sculpt_api.eval.run_eval import run_eval
        decision_out = root if root is not None else None
        report, _ = run_eval(
            n_users=8, n_steps=40, sim_seed=42,
            save_artefact=True, artefact_dir=decision_out,
        )
        print()
        print(report)


if __name__ == "__main__":
    main()
