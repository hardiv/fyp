"""Smoke test for the Phase A cycle → recovery characterisation (EVAL-ONLY).

Asserts the shipped cycle modulation behaves as the design states: the cycle scales the *sleep-deficit*
edge of R(t), so it has **no effect at zero deficit** and a luteal suppression that **grows with the
deficit**. Skips if numpy/matplotlib absent.
"""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")
pytest.importorskip("matplotlib")

from sculpt_api.eval.benchmarks import run_cycle_recovery_benchmark  # noqa: E402
from sculpt_api.eval.cycle_recovery import sweep_cycle  # noqa: E402
from sculpt_api.kb.config import get_config  # noqa: E402


def test_cycle_only_acts_through_the_sleep_deficit():
    r = sweep_cycle(get_config())
    s = r.suppression

    # No sleep deficit ⇒ the cycle modulation has nothing to scale ⇒ zero luteal effect.
    assert abs(s[0.0]["drop_R"]) < 1e-9, "cycle moved R(t) with no sleep deficit — modulation mis-wired"

    # With a deficit, luteal recovery is below follicular, and the drop grows with the deficit.
    assert s[1.0]["drop_R"] > 0.0
    assert s[2.0]["drop_R"] > s[1.0]["drop_R"] > 0.0
    assert s[2.0]["R_lut"] < s[2.0]["R_foll"]

    # Amplitude is the catalogue's weak prior (≈0.15), exposed honestly (not learned).
    assert 0.05 <= r.modulation_amp <= 0.5


def test_end_to_end_emits_figure_and_summary(tmp_path):
    summary = run_cycle_recovery_benchmark(output_dir=tmp_path)
    assert len(summary["figures"]) == 1
    assert (tmp_path / "cycle_recovery_readiness.png").exists()
    assert (tmp_path / "summary.csv").exists()
    md = (tmp_path / "summary.md").read_text()
    assert "conditional on a sleep deficit" in md and "Phase B" in md
