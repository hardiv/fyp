"""Smoke test for the fatigue filtered-latent (R10) benchmark rig (EVAL-ONLY).

Asserts the benchmark runs end-to-end against the **production** ``FatigueEKF`` and emits:
  * the numeric per-variant summary, with the R10 headline holding — the filtered latent
    (``ekf-full`` / ``ekf-work``) tracks the true latent at least as well as the pure predict-only
    accumulator (locked decision #14); and
  * all expected figures + the summary table files.

Skips cleanly if numpy/matplotlib are absent.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("matplotlib")

from sculpt_api.eval.benchmarks import run_fatigue_benchmarks  # noqa: E402
from sculpt_api.eval.fatigue_simulation import VARIANTS, make_users  # noqa: E402


def _assert_filter_beats_accumulator(per_variant):
    acc = per_variant["accumulator"]["mae"]
    for v in VARIANTS:
        val = per_variant[v]["mae"]
        assert val == val and val < float("inf"), f"{v} MAE not finite"
    # The R10 claim: the correct step must not make the estimate worse than the open-loop accumulator.
    assert per_variant["ekf-work"]["mae"] <= acc, "ekf-work worse than predict-only accumulator"
    assert per_variant["ekf-full"]["mae"] <= acc, "ekf-full worse than predict-only accumulator"


def test_metrics_only_summary_is_well_formed():
    summary = run_fatigue_benchmarks(make_figures=False)

    per_variant = summary["per_variant"]
    assert set(per_variant) == set(VARIANTS)
    user_ids = {u.user_id for u in make_users()}
    for v in VARIANTS:
        assert set(summary["per_cell"][v]) == user_ids

    _assert_filter_beats_accumulator(per_variant)
    assert summary["figures"] == []
    assert summary["summary_csv"] is None


def test_end_to_end_emits_all_figures_and_summary(tmp_path):
    summary = run_fatigue_benchmarks(output_dir=tmp_path)

    assert len(summary["figures"]) == len(make_users())
    for path in summary["figures"]:
        assert Path(path).exists() and Path(path).stat().st_size > 0
    for u in make_users():
        assert (tmp_path / f"fatigue_{u.user_id}.png").exists()

    assert (tmp_path / "summary.csv").exists()
    md = (tmp_path / "summary.md").read_text()
    assert "ekf-full" in md and "R10" in md

    _assert_filter_beats_accumulator(summary["per_variant"])


def test_determinism():
    a = run_fatigue_benchmarks(make_figures=False)["per_variant"]
    b = run_fatigue_benchmarks(make_figures=False)["per_variant"]
    assert a == b
