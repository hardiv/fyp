"""Smoke test for the Phase B β_phase convergence benchmark (EVAL-ONLY)."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")
pytest.importorskip("matplotlib")

from sculpt_api.eval.benchmarks import run_cycle_sensitivity_benchmark  # noqa: E402
from sculpt_api.eval.cycle_sensitivity_sim import CYCLE_USERS  # noqa: E402


def test_metrics_only_summary_is_well_formed():
    summary = run_cycle_sensitivity_benchmark(make_figures=False)
    per = summary["per_user"]
    assert set(per) == {u.name for u in CYCLE_USERS}
    assert summary["mean_final_err"] == summary["mean_final_err"]  # not NaN
    assert summary["mean_final_err"] < 0.10

    # The population prior is wrong for these two; the posterior must move toward each truth.
    assert per["cv_strong"]["final_est"] > 0.35, "strong sensitivity not learned (stuck near prior)"
    assert per["ci_insensitive"]["final_est"] < 0.10, "insensitive user not pulled down from the prior"
    # Where the luteal×deficit signal is strong, convergence is accurate.
    for name in ("cs_moderate", "cv_strong"):
        assert per[name]["final_err"] < 0.06


def test_end_to_end_emits_figure_and_summary(tmp_path):
    summary = run_cycle_sensitivity_benchmark(output_dir=tmp_path)
    assert len(summary["figures"]) == 1
    assert (tmp_path / "cycle_sensitivity_convergence.png").exists()
    assert (tmp_path / "summary.csv").exists()
    md = (tmp_path / "summary.md").read_text()
    assert "flagship" in md.lower() and "β_phase" in md
