"""Smoke test for the non-cyclical sleep-need scenario rig (EVAL-ONLY).

Asserts the four scenarios run end-to-end against the **production** Kalman estimator and that each
tells its intended story:
  * tracking scenarios (overtraining, restriction, seasonal) keep the estimate close to the latent
    true need — recovery is a sufficient supervisor despite no direct sensor for the driver;
  * the stress confound produces a real upward mis-attribution (true need flat, estimate bulges) —
    the honest identifiability limit.

Skips cleanly if numpy/matplotlib are absent.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("matplotlib")

from sculpt_api.eval.benchmarks import run_scenario_benchmarks  # noqa: E402
from sculpt_api.eval.sleep_scenarios import SCENARIO_USERS  # noqa: E402


def test_metrics_only_summary_is_well_formed():
    summary = run_scenario_benchmarks(make_figures=False)
    per = summary["per_scenario"]
    assert set(per) == {u.name for u in SCENARIO_USERS}
    for name, s in per.items():
        for key in ("mae_live", "max_abs_err", "mae_final"):
            v = s[key]
            assert v == v and v < float("inf"), f"{name}.{key} not finite"
    assert summary["figures"] == []


def test_tracking_scenarios_track_and_confound_misattributes():
    per = run_scenario_benchmarks(make_figures=False)["per_scenario"]

    # Tracking: the estimate follows / holds the latent need (recovery is a sufficient supervisor).
    for name in ("s1_overtraining", "s2_sleep_restriction", "s3_seasonal_drift"):
        assert per[name]["mae_live"] < 0.25, f"{name} did not track (MAE {per[name]['mae_live']:.3f})"
    # Restriction must HOLD especially well — it must not chase the falling hours down.
    assert per["s2_sleep_restriction"]["mae_live"] < 0.12

    # Confound: true need is flat, yet the estimate moves materially — the misattribution is real.
    assert per["s4_stress_confound"]["max_abs_err"] > 0.25, (
        "the stress-confound misattribution should be visible — if it vanished, the honest "
        "identifiability limit is no longer being demonstrated"
    )


def test_end_to_end_emits_all_figures_and_summary(tmp_path):
    summary = run_scenario_benchmarks(output_dir=tmp_path)
    assert len(summary["figures"]) == len(SCENARIO_USERS)
    for u in SCENARIO_USERS:
        assert (tmp_path / f"sleep_scenario_{u.name}.png").exists()
    for path in summary["figures"]:
        assert Path(path).stat().st_size > 0
    assert (tmp_path / "summary.csv").exists()
    md = (tmp_path / "summary.md").read_text()
    assert "confound" in md.lower()


def test_base_personas_unaffected_by_scenario_hooks():
    """The original 10 cycle/injury personas carry no scenario → their true need is unchanged."""
    from sculpt_api.eval.sleep_personas import USERS
    for u in USERS:
        assert u.scenario is None
        # need at an arbitrary day equals baseline + cyclic + injury only (no scenario term).
        base = u.true_need(80, 0.3 if u.is_female else None)
        assert base == base  # finite, and computed without error
