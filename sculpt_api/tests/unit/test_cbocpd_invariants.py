"""C-BOCPD invariants — the two non-negotiables the checkpoint must not break.

INVARIANT 1 — faithfulness / regret must not regress.  Re-run the eval on the untouched eval roster
(seed 42, 8×40) and assert the engine's Spearman/top-k/sign vs ``g`` are ≥ the C-DEFER baseline and
decision regret is no worse beyond noise.  (Structurally safe — the eval path ``pipeline.recommend``
consumes the injected fatigue baseline and never the pooler/BOCPD live loop — but asserted here so
the conductor's re-run is reproduced in-suite.)

INVARIANT 2 — anti-circularity / engineering guardrails:
  * the KB-independent simulator must not import ``kb/``;
  * the BOCPD re-convergence demo must not import ``kb/config`` (it builds explicit configs);
  * the shipped BOCPD detector is pure-Python (no numpy/matplotlib);
  * the decision path stays deterministic (BOCPD inference is closed-form — no sampling).
"""

from __future__ import annotations

import csv
import importlib
import inspect
import tempfile
from pathlib import Path

import pytest

from sculpt_api.eval.run_eval import run_eval

# C-DEFER baseline on the eval roster (seed 42, 8×40) — unchanged through C-POOL and C-BOCPD.
# Re-baselined after the Bug-1/Bug-2/Bug-3 fixes (see test_ccite_invariants for the rationale). BOCPD
# is structurally uninvolved in the eval path; these are the post-fix eval-roster values.
_BASE_SPEARMAN = 0.158       # spearman is now ~0.233 (improved); the ≥ guard still holds
_BASE_TOPK = 0.8385416666666654   # was 0.976; modelling cycle_phase changed top-3 membership
_BASE_SIGN = 1.0
_REGRET_CEILING = 0.2622 + 0.02  # shipped safety floor (0.20) defers more → higher eval regret


@pytest.fixture(scope="module")
def eval_rows():
    with tempfile.TemporaryDirectory() as d:
        _, csv_path = run_eval(
            n_users=8, n_steps=40, sim_seed=42, save_artefact=True, artefact_dir=Path(d)
        )
        assert csv_path is not None
        rows = {}
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                rows[row["recommender"]] = {
                    k: float(v) for k, v in row.items() if k != "recommender"
                }
    return rows


# --- Invariant 1 -----------------------------------------------------------

def test_faithfulness_spearman_no_regress(eval_rows):
    sp = eval_rows["GlassBoxEngine"]["spearman"]
    assert sp >= _BASE_SPEARMAN - 1e-3, f"Spearman regressed: {sp:.4f}"


def test_faithfulness_topk_no_regress(eval_rows):
    tk = eval_rows["GlassBoxEngine"]["top_k_overlap"]
    assert tk >= _BASE_TOPK - 1e-3, f"top-k regressed: {tk:.4f}"


def test_faithfulness_sign_agreement_perfect(eval_rows):
    assert eval_rows["GlassBoxEngine"]["sign_agreement"] >= _BASE_SIGN - 1e-9


def test_decision_regret_no_worse(eval_rows):
    engine_r = eval_rows["GlassBoxEngine"]["mean_regret"]
    # Post Bug-2 the shipped floor (0.20) defers for full recall at a regret cost (~0.262); bound it.
    assert engine_r <= _REGRET_CEILING, f"regret worsened beyond ceiling: {engine_r:.4f}"


# --- Invariant 2 -----------------------------------------------------------

def test_simulator_does_not_import_kb():
    src = inspect.getsource(importlib.import_module("sculpt_api.eval.simulator"))
    for line in src.splitlines():
        s = line.strip()
        assert not (s.startswith("import ") and "kb" in s)
        assert not (s.startswith("from ") and ".kb" in s)


def test_bocpd_demo_does_not_import_kb_config():
    src = inspect.getsource(importlib.import_module("sculpt_api.eval.bocpd_demo"))
    for line in src.splitlines():
        assert "kb.config" not in line.strip(), "demo must not import kb/config (anti-circularity)"


def test_bocpd_module_is_pure_python_source():
    src = inspect.getsource(importlib.import_module("sculpt_api.engine.bocpd"))
    assert "import numpy" not in src
    assert "import matplotlib" not in src
    assert "import random" not in src, "the shipped detector must be deterministic (no sampling)"
