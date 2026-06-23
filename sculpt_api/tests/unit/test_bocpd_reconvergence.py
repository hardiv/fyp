"""C-BOCPD thesis claim as a TEST — faster re-convergence than the inflation seam (R8).

Baked-in eval demo (Part I §15 R8): on an independent roster a silent regime shift (an injury that
changes a muscle's *true* recovery kinetics) is injected, and steps-to-re-converge are measured for
(a) BOCPD-driven adaptation vs (b) the un-flagged flat-inflation seam.  Asserts BOCPD re-converges
in **strictly fewer** observations and does **not** over-trigger on a no-change control (bounded
false-positive rate).  Numbers regenerate from the rig (``eval/bocpd_demo.py``).
"""

from __future__ import annotations

from sculpt_api.eval.bocpd_demo import run_reconvergence_experiment


def test_bocpd_reconverges_in_strictly_fewer_steps():
    r = run_reconvergence_experiment()
    # Strictly fewer steps to re-converge — median AND mean — by a clear margin (not seed noise).
    assert r.bocpd_median < r.seam_median
    assert r.extra["bocpd_mean_steps"] < r.extra["seam_mean_steps"]
    assert (r.seam_median - r.bocpd_median) >= 3.0, (
        f"advantage too small: BOCPD={r.bocpd_median} seam={r.seam_median}"
    )


def test_bocpd_does_not_overtrigger_on_no_change_control():
    r = run_reconvergence_experiment()
    # Bounded false positives on a constant-truth control stream.
    assert r.control_false_positive_rate <= 0.05, (
        f"control false-positive rate too high: {r.control_false_positive_rate:.4f}"
    )


def test_bocpd_actually_reconverges_within_window():
    r = run_reconvergence_experiment()
    # By the end of the post-shift window the BOCPD estimate is within (≈) tolerance of the new truth.
    assert r.bocpd_curve[-1] <= r.tolerance + 0.02


def test_flagged_seam_is_an_upper_bound_bocpd_approaches():
    """Honesty: a perfectly-flagged seam is fastest; BOCPD approaches it WITHOUT needing the flag,
    and both beat the realistic un-flagged seam."""
    r = run_reconvergence_experiment()
    assert r.flagged_seam_median <= r.seam_median
    # BOCPD (no flag) lands between the perfectly-flagged seam and the un-flagged seam.
    assert r.flagged_seam_median <= r.bocpd_median <= r.seam_median
