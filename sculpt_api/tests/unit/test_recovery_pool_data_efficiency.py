"""The R2 thesis claim as a TEST (not a figure-only script): hierarchical pooling identifies
per-muscle recovery rates from fewer logged observations than independent fits.

Runs ``eval/recovery_pool_demo.run_data_efficiency_experiment`` on the **independent roster**
(seed 1234, DISTINCT from the eval seed 42) against a KB-independent hierarchical ground truth, and
asserts the three acceptance criteria (Part I §15 R2 / §7):

  1. SPARSE-regime data-efficiency advantage (pooling error < independent error at 1 obs/muscle).
  2. Observations-to-tolerance is STRICTLY fewer for pooling (the headline quantified claim).
  3. PARITY at abundance — pooling does not bias the asymptote (per-muscle rates converge to truth).

Anti-circularity (Invariant 2): the demo never imports ``kb/config``, draws its ground truth from a
generative model unknown to the engine, and runs on a non-eval roster.
"""

from __future__ import annotations

import pytest

from sculpt_api.eval.recovery_pool_demo import (
    DEFAULT_TOLERANCE,
    INDEPENDENT_ROSTER_SEED,
    run_data_efficiency_experiment,
)


@pytest.fixture(scope="module")
def result():
    return run_data_efficiency_experiment()


def test_runs_on_independent_roster_not_eval_seed(result):
    """The demo roster seed must be the calibration seed (1234), never the eval seed (42)."""
    assert result.seed == INDEPENDENT_ROSTER_SEED == 1234
    assert result.seed != 42


def test_sparse_regime_pooling_beats_independent(result):
    """At 1 logged observation per muscle, pooled error is clearly below independent error."""
    sparse_pool = result.pool_mae[0]
    sparse_nopool = result.nopool_mae[0]
    assert result.checkpoints[0] == 1
    assert sparse_pool < sparse_nopool, (
        f"pooling MAE ({sparse_pool:.4f}) should beat independent ({sparse_nopool:.4f}) at n=1"
    )
    # Material margin, not a coin-flip (≥15% lower).
    assert sparse_pool < 0.85 * sparse_nopool


def test_observations_to_tolerance_strictly_fewer_for_pooling(result):
    """The headline: pooling reaches the error tolerance in STRICTLY fewer observations."""
    assert result.pool_obs_to_tol is not None, "pooling never reached tolerance"
    assert result.nopool_obs_to_tol is not None, "independent never reached tolerance"
    assert result.pool_obs_to_tol < result.nopool_obs_to_tol, (
        f"pooling obs-to-tol ({result.pool_obs_to_tol}) must be < independent "
        f"({result.nopool_obs_to_tol})"
    )


def test_parity_at_abundance_no_asymptotic_bias(result):
    """With abundant data the two converge (pooling does not bias the asymptote)."""
    abundant_pool = result.pool_mae[-1]
    abundant_nopool = result.nopool_mae[-1]
    # Both have converged well below the tolerance ...
    assert abundant_pool < DEFAULT_TOLERANCE
    assert abundant_nopool < DEFAULT_TOLERANCE
    # ... and pooling is not meaningfully worse (parity within a small absolute band — it tracks
    # down to the independent estimator rather than getting stuck high).
    assert abundant_pool <= abundant_nopool + 0.01, (
        f"pooling asymptote ({abundant_pool:.4f}) biased vs independent ({abundant_nopool:.4f})"
    )


def test_pooling_curve_converges(result):
    """Sanity: the pooled learning curve is monotone-ish downward (sparse error > abundant error)."""
    assert result.pool_mae[0] > result.pool_mae[-1]


def test_figure_and_csv_regenerate_from_rig(tmp_path):
    """The figure + CSV regenerate from the rig (no stray root script). matplotlib is [eval]-only."""
    import pytest as _pytest
    _pytest.importorskip("matplotlib")
    from sculpt_api.eval.recovery_pool_demo import run

    summary = run(output_dir=tmp_path, make_figure=True)
    assert summary["csv"].exists()
    assert summary["figure"] is not None and summary["figure"].exists()
