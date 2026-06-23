"""Smoke test for the sleep-need benchmark rig (EVAL-ONLY).

Asserts the benchmark runs end-to-end against the **production** estimator and emits:
  * the numeric per-rule summary (Kalman MAE finite and ≤ every comparator's mean MAE — the
    DESIGN_REFERENCE A.1 selection evidence); and
  * all expected figures + the summary table files.

Skips cleanly if the eval/dev deps (numpy/matplotlib) are absent, so the product test run is
unaffected by an engine-only install.
"""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")
pytest.importorskip("matplotlib")

from sculpt_api.eval.benchmarks import run_sleep_benchmarks  # noqa: E402
from sculpt_api.eval.sleep_personas import RULES, USERS  # noqa: E402


def _assert_kalman_best_or_tied_mae(per_rule):
    kalman_mae = per_rule["kalman"]["mae"]
    assert kalman_mae == kalman_mae, "Kalman MAE is NaN"  # NaN-check
    assert kalman_mae < float("inf")
    worst_comparator = max(per_rule[k]["mae"] for k in RULES if k != "kalman")
    # The selected estimator must not be worse than the worst eval-only comparator (A.1 evidence).
    assert kalman_mae <= worst_comparator, (
        f"production Kalman MAE {kalman_mae:.3f} h exceeds worst comparator {worst_comparator:.3f} h "
        f"— surface this as a finding rather than asserting it away"
    )


def test_metrics_only_summary_is_well_formed():
    """Fast path: simulations + metrics, no PNGs. Production Kalman still runs."""
    summary = run_sleep_benchmarks(make_figures=False)

    per_rule = summary["per_rule"]
    assert set(per_rule) == set(RULES)
    for kind in RULES:
        for key in ("mae", "jitter", "lag"):
            val = per_rule[kind][key]
            assert val == val and val < float("inf"), f"{kind}.{key} not finite"
    # Every (rule, user) cell present.
    for kind in RULES:
        assert set(summary["per_cell"][kind]) == {u.name for u in USERS}

    _assert_kalman_best_or_tied_mae(per_rule)
    # No figures / files written on the fast path.
    assert summary["figures"] == []
    assert summary["summary_csv"] is None


def test_end_to_end_emits_all_figures_and_summary(tmp_path):
    """Full path: every figure + the summary table are written."""
    summary = run_sleep_benchmarks(output_dir=tmp_path)

    # 6 rules × 10 users variant panels + 10 convergence panels.
    expected_figures = len(RULES) * len(USERS) + len(USERS)
    assert len(summary["figures"]) == expected_figures
    for path in summary["figures"]:
        from pathlib import Path
        assert Path(path).exists() and Path(path).stat().st_size > 0

    # Variant panels land under variants/<rule>/, convergence under convergence/.
    for kind in RULES:
        for u in USERS:
            assert (tmp_path / "variants" / kind / f"sleep_compare_{u.name}.png").exists()
    for u in USERS:
        assert (tmp_path / "convergence" / f"sleep_demo_{u.name}.png").exists()

    # Numeric summary table files written.
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "summary.md").exists()
    assert "kalman" in (tmp_path / "summary.md").read_text()

    _assert_kalman_best_or_tied_mae(summary["per_rule"])


def test_determinism():
    """Seeded + deterministic: identical metrics across two runs."""
    a = run_sleep_benchmarks(make_figures=False)["per_rule"]
    b = run_sleep_benchmarks(make_figures=False)["per_rule"]
    assert a == b
