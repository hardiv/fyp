"""C-CITE invariants — the non-negotiables this checkpoint must not break.

The C-CITE change touches ONLY the attribution/citation layer (``engine/attribution.py``) and the
group phrasing (``engine/render.py``). It must be **decision-neutral** — attribution is read off the
decision *after* the action is selected and never feeds back into it — and it must not regress
faithfulness.

DECISION-NEUTRALITY (hard constraint #1): the engine's actions over the eval roster (seed 42, 8×40)
must be byte-identical before vs after. ``mean_regret`` is a pure function of the chosen actions, so
identical regret over the whole roster is a proxy proof that no action moved. We assert the eval
metrics equal the locked C-DEFER/C-POOL/C-BOCPD baseline **exactly** (not merely "no worse"): any
changed action would perturb regret and the faithfulness scores.

FAITHFULNESS no-regress (hard constraint #3): Spearman / top-k / sign vs ``g`` stay at the baseline.
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import pytest

from sculpt_api.eval.run_eval import run_eval

# Locked baseline on the eval roster (seed 42, 8×40). FAITHFULNESS has been unchanged through
# RE-LOCKED after the Bug-1/Bug-2/Bug-3 fixes (demand rescale + luteal h_phase + raised defer floor).
# These intentionally shifted the eval roster metrics — they are NOT a C-CITE regression (C-CITE's
# attribution layer remains decision/faithfulness-neutral; this file re-baselines the absolute numbers
# the deliberate behaviour change moved). Changes vs the previous lock:
#   * REGRET 0.129375 → 0.2621875: the raised safety floor (0.20) trades DEFER precision for recall
#     (recall now 1.0), deliberately deferring more — a regret cost the simulator's symmetric metric
#     penalises but the safety principle accepts (the conductor re-runs the full eval — see config).
#   * SPEARMAN 0.158 → 0.2326 (IMPROVED): wiring cycle_phase (Bug 3) into Φ aligns the attribution
#     rank with the simulator's g, which itself carries a cycle_phase factor. (The squat demand-ceiling
#     fix Bug-A and the DEFER-precedence fix Bug-C nudged it down slightly from the Bug-3-only 0.2588.)
#   * TOP-K 0.976 → 0.8385: modelling cycle_phase changes the top-3 atom membership on luteal steps.
#     sign_agreement stays a perfect 1.0 (every cited direction is still correct).
_BASE_SPEARMAN = 0.23255587991348245
_BASE_KENDALL = 0.2028315753902214
_BASE_REGRET = 0.2621875
_BASE_TOPK = 0.8385416666666654
_BASE_SIGN = 1.0


@pytest.fixture(scope="module")
def engine_metrics():
    with tempfile.TemporaryDirectory() as d:
        _, csv_path = run_eval(
            n_users=8, n_steps=40, sim_seed=42, save_artefact=True, artefact_dir=Path(d)
        )
        assert csv_path is not None
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                if row["recommender"] == "GlassBoxEngine":
                    return {k: float(v) for k, v in row.items() if k != "recommender"}
    raise AssertionError("GlassBoxEngine row missing from eval artefact")


def test_decision_neutral_regret_byte_identical(engine_metrics):
    """Regret is a function of the chosen actions only — identical regret ⇒ identical actions."""
    assert engine_metrics["mean_regret"] == pytest.approx(_BASE_REGRET, abs=1e-9)


def test_faithfulness_spearman_no_regress(engine_metrics):
    assert engine_metrics["spearman"] >= _BASE_SPEARMAN - 1e-3
    # Faithfulness may improve but must match the locked value here (decision-neutral attribution).
    assert engine_metrics["spearman"] == pytest.approx(_BASE_SPEARMAN, abs=1e-6)


def test_faithfulness_topk_no_regress(engine_metrics):
    assert engine_metrics["top_k_overlap"] >= _BASE_TOPK - 1e-3
    assert engine_metrics["top_k_overlap"] == pytest.approx(_BASE_TOPK, abs=1e-6)


def test_faithfulness_sign_agreement_perfect(engine_metrics):
    assert engine_metrics["sign_agreement"] == pytest.approx(_BASE_SIGN, abs=1e-9)
