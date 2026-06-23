"""Tests for C11 — fair black-box baseline + honest three-way comparison.

DESIGN_REFERENCE §10 (black-box baseline comparison) / Part II §3.5.

The C8 ``LinearRecommender`` trains on the simulator's *known-optimal action* (the oracle answer
key), so it is an unfair competitor — relabelled here as the **oracle skyline** (a ceiling). C11
adds ``OutcomeTrainedPolicy``, a FAIR black-box baseline that learns the same model class from the
SAME realistic signal the engine sees (observations + the performance-residual outcome), with no
access to the oracle action or the factor-driver vector g.

Test coverage:
  1. fair-baseline-has-no-oracle-access (the fairness proof): poisoning every oracle field
     (optimal_action_* and factor_driver_g) leaves the fair baseline's trajectory byte-for-byte
     unchanged, while the oracle skyline's trajectory changes — so the test has teeth. Plus a
     structural check that ``observe`` exposes no oracle parameter and the fair baseline has no
     oracle ``update`` path at all.
  2. The fair baseline genuinely learns from the outcome signal (regret drops after training).
  3. regret_breakdown decomposes regret into KIND vs MAGNITUDE and flags the action-space gap.
  4. run_eval is a three-way comparison and writes the CSV + markdown artefacts.
  5. Engine faithfulness is unchanged (deterministic) and still exceeds BOTH black-box baselines.
  6. Honest decision-quality readout: fair baseline ≈ oracle skyline (parity); the engine is
     worse on absolute regret and the breakdown attributes that to action KIND, not action space.
"""

from __future__ import annotations

import csv
import inspect
import math
import tempfile
from pathlib import Path
from typing import List, Tuple

import pytest

from sculpt_api.eval.baselines import LinearRecommender, OutcomeTrainedPolicy
from sculpt_api.eval.metrics import regret_breakdown
from sculpt_api.eval.protocol import (
    EvalPlanItem,
    EvalSessionProgress,
    EvalUserState,
)
from sculpt_api.eval.run_eval import _make_plan, _make_user_state, run_eval
from sculpt_api.eval.simulator import Simulator, SimulatorStep


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _collect_steps(n_users: int = 4, n_steps: int = 20, seed: int = 42) -> List[SimulatorStep]:
    sim = Simulator(seed=seed)
    steps: List[SimulatorStep] = []
    for u in range(n_users):
        user, st = sim.create_user(f"user_{u:03d}")
        steps.extend(step for step, _ in sim.run(user, st, n_steps=n_steps))
    return steps


def _poison_oracle(step: SimulatorStep) -> SimulatorStep:
    """Return a copy of ``step`` with EVERY oracle field replaced by garbage.

    A recommender that never reads the oracle action / g produces an identical trajectory on
    poisoned steps; one that trains on them does not.
    """
    from dataclasses import replace
    return replace(
        step,
        optimal_action_value=-12345.0,
        optimal_action_kind="POISONED",
        optimal_action_magnitude="POISONED",
        true_readiness=float("nan"),
        factor_driver_g={k: float("nan") for k in step.factor_driver_g},
    )


def _run_trajectory(rec, steps: List[SimulatorStep]) -> List[Tuple[float, tuple]]:
    """Train + recommend over ``steps`` (mirroring run_eval), returning (value, attr-items) seq.

    Dispatch matches run_eval: fair baseline trains via ``observe(perf_residual)``; skyline via
    ``update(optimal_action_value)``.
    """
    out: List[Tuple[float, tuple]] = []
    for step in steps:
        us = _make_user_state(step, step.fatigue_obs)
        plan = _make_plan(step.exercise_id, step.demand)
        # Mirror run_eval's prequential order: recommend, then train on the revealed signal.
        sug = rec.recommend(us, plan, EvalSessionProgress())[0]
        out.append((sug.action_value, tuple(sorted(sug.attribution.items()))))
        if hasattr(rec, "observe"):
            rec.observe(us, plan[0], step.perf_residual)
        elif hasattr(rec, "update"):
            rec.update(us, plan[0], step.optimal_action_value)
    return out


# ---------------------------------------------------------------------------
# 1. Fairness proof — the fair baseline cannot see the oracle
# ---------------------------------------------------------------------------

class TestFairBaselineNoOracleAccess:
    def test_observe_signature_has_no_oracle_parameter(self):
        """``observe`` takes only (user_state, plan_item, perf_residual) — no oracle/g param."""
        params = list(inspect.signature(OutcomeTrainedPolicy.observe).parameters)
        assert params == ["self", "user_state", "plan_item", "perf_residual"], params
        # And it has no oracle ``update`` training path at all (only the skyline does).
        assert not hasattr(OutcomeTrainedPolicy(seed=0), "update"), (
            "fair baseline must not expose an oracle-trained update() path"
        )

    def test_fair_baseline_trajectory_unchanged_when_oracle_poisoned(self):
        """Poisoning optimal_action_* and g leaves the FAIR baseline's trajectory identical."""
        steps = _collect_steps()
        poisoned = [_poison_oracle(s) for s in steps]

        clean = _run_trajectory(OutcomeTrainedPolicy(seed=42), steps)
        dirty = _run_trajectory(OutcomeTrainedPolicy(seed=42), poisoned)

        assert clean == dirty, (
            "Fair baseline read an oracle field: poisoning it changed the trajectory"
        )

    def test_poison_actually_bites_the_oracle_skyline(self):
        """Teeth check: the SAME poison DOES change the oracle skyline's trajectory.

        This proves the poison is effective and the previous test is meaningful, not vacuous.
        """
        steps = _collect_steps()
        poisoned = [_poison_oracle(s) for s in steps]

        clean = _run_trajectory(LinearRecommender(seed=42), steps)
        dirty = _run_trajectory(LinearRecommender(seed=42), poisoned)

        assert clean != dirty, (
            "Poisoning the oracle did not change the skyline — the poison test lacks teeth"
        )

    def test_fair_baseline_only_consumes_observation_and_residual(self):
        """Whitebox: ``observe`` only references features + the residual outcome (no oracle names)."""
        src = inspect.getsource(OutcomeTrainedPolicy.observe)
        for forbidden in ("optimal_action", "factor_driver_g", "true_readiness", "optimal_action_value"):
            assert forbidden not in src, f"fair baseline observe() references oracle field {forbidden!r}"


# ---------------------------------------------------------------------------
# 2. The fair baseline genuinely learns from the realistic outcome
# ---------------------------------------------------------------------------

class TestFairBaselineLearns:
    def test_learns_a_nondegenerate_policy_from_outcomes(self):
        """Trained on the performance-residual outcome, the fair baseline learns a real policy.

        An untrained model predicts ~0 → KEEP everywhere (regret = cost of every missed
        reduction). After training to convergence on the outcome signal alone (no oracle), it
        (a) issues genuine REDUCE actions and (b) achieves materially lower regret — and the
        reductions concentrate on the steps the oracle also wanted reduced.
        """
        steps = _collect_steps(n_users=6, n_steps=25, seed=42)

        def evaluate(rec):
            tot = 0.0
            reduce_when_low_readiness = 0   # oracle wanted non-KEEP (REDUCE or DEFER)
            reduce_when_opt_keep = 0
            n_reduce = 0
            for step in steps:
                us = _make_user_state(step, step.fatigue_obs)
                plan = _make_plan(step.exercise_id, step.demand)
                sug = rec.recommend(us, plan, EvalSessionProgress())[0]
                tot += abs(sug.action_value - step.optimal_action_value)
                if sug.action_kind == "REDUCE":
                    n_reduce += 1
                    if step.optimal_action_kind == "KEEP":
                        reduce_when_opt_keep += 1
                    else:  # oracle wanted REDUCE or DEFER — both are "readiness too low to keep"
                        reduce_when_low_readiness += 1
            return tot / len(steps), n_reduce, reduce_when_low_readiness, reduce_when_opt_keep

        fair = OutcomeTrainedPolicy(seed=42)
        before_regret, before_reduce, _, _ = evaluate(fair)
        assert before_reduce == 0, "untrained model should be degenerate (all KEEP)"

        # Train to convergence on the realistic outcome signal only.
        for _ in range(150):
            for step in steps:
                us = _make_user_state(step, step.fatigue_obs)
                plan = _make_plan(step.exercise_id, step.demand)
                fair.observe(us, plan[0], step.perf_residual)

        after_regret, after_reduce, r_low, r_keep = evaluate(fair)
        assert after_reduce > 0, "trained fair baseline must issue real REDUCE actions"
        assert after_regret < before_regret, (
            f"fair baseline should learn from outcomes: {before_regret:.3f} -> {after_regret:.3f}"
        )
        # The black box can only REDUCE (no DEFER action); its reductions should concentrate on the
        # low-readiness days the oracle did NOT want kept (REDUCE or DEFER), not on KEEP days.
        assert r_low > r_keep, (
            f"learned reductions should concentrate on low-readiness steps ({r_low} vs {r_keep})"
        )


# ---------------------------------------------------------------------------
# 3. Regret breakdown — KIND vs MAGNITUDE + action-space-gap diagnosis
# ---------------------------------------------------------------------------

class TestRegretBreakdown:
    def test_kind_vs_magnitude_split(self):
        # decision 0: exact (KEEP/KEEP). 1: kind error (REDUCE vs KEEP).
        # 2: magnitude error (both REDUCE, different bucket). 3: defer vs reduce (kind).
        pred_values = [0.0, -0.20, -0.10, -1.0]
        pred_kinds = ["KEEP", "REDUCE", "REDUCE", "DEFER"]
        opt_values = [0.0, 0.0, -0.35, -0.20]
        opt_kinds = ["KEEP", "KEEP", "REDUCE", "REDUCE"]

        bd = regret_breakdown(pred_values, pred_kinds, opt_values, opt_kinds)
        assert bd["n"] == 4.0
        assert bd["exact_rate"] == pytest.approx(0.25)
        assert bd["kind_error_rate"] == pytest.approx(0.5)        # decisions 1 and 3
        assert bd["magnitude_error_rate"] == pytest.approx(0.25)  # decision 2
        assert bd["pred_defer_rate"] == pytest.approx(0.25)
        # regret from kind = |−0.2−0| + |−1.0−(−0.2)| = 0.2 + 0.8 = 1.0 over n=4 → 0.25
        assert bd["regret_from_kind"] == pytest.approx(0.25)
        # regret from magnitude = |−0.10−(−0.35)| = 0.25 over n=4 → 0.0625
        assert bd["regret_from_magnitude"] == pytest.approx(0.0625)

    def test_oracle_needs_defer_but_no_volume_or_swap(self):
        """Post-C-DEFER: the oracle uses KEEP/REDUCE/DEFER — DEFER present, no VOLUME/SWAP gap."""
        steps = _collect_steps(n_users=5, n_steps=25, seed=3)
        opt_kinds = [s.optimal_action_kind for s in steps]
        opt_values = [s.optimal_action_value for s in steps]
        bd = regret_breakdown(opt_values, opt_kinds, opt_values, opt_kinds)
        # The engine HAS a DEFER action, so DEFER is not an action-space gap; VOLUME/SWAP would be.
        assert bd["oracle_requires_volume_or_swap"] == 0.0
        assert set(opt_kinds) <= {"KEEP", "REDUCE", "DEFER"}
        assert bd["oracle_defer_rate"] > 0.0, "C-DEFER: the oracle must now defer on some steps"


# ---------------------------------------------------------------------------
# 4. Three-way comparison + artefacts
# ---------------------------------------------------------------------------

class TestThreeWayArtefacts:
    @pytest.fixture(scope="class")
    def artefacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            report, csv_path = run_eval(
                n_users=6, n_steps=25, sim_seed=42,
                save_artefact=True, artefact_dir=Path(tmp),
            )
            assert csv_path is not None
            rows = {}
            with open(csv_path) as f:
                for r in csv.DictReader(f):
                    rows[r["recommender"]] = {k: float(v) for k, v in r.items() if k != "recommender"}
            md = (Path(tmp) / "three_way_comparison.md").read_text()
        return report, rows, md

    def test_all_three_recommenders_present(self, artefacts):
        _, rows, _ = artefacts
        assert {"GlassBoxEngine", "OutcomeTrainedPolicy", "LinearRecommender"} <= set(rows)

    def test_csv_has_breakdown_columns(self, artefacts):
        _, rows, _ = artefacts
        eng = rows["GlassBoxEngine"]
        for col in ("rb_regret_from_kind", "rb_regret_from_magnitude", "rb_kind_error_rate",
                    "rb_pred_defer_rate", "rb_oracle_defer_rate", "rb_oracle_requires_volume_or_swap",
                    "rb_defer_precision", "rb_defer_recall"):
            assert col in eng, f"missing breakdown column {col}"

    def test_markdown_artefact_frames_fairness(self, artefacts):
        _, _, md = artefacts
        assert "oracle skyline" in md
        assert "fair black-box baseline" in md
        assert "DEFER + action-space diagnosis" in md
        assert "OutcomeTrainedPolicy" in md and "LinearRecommender" in md

    def test_report_mentions_three_way(self, artefacts):
        report, _, _ = artefacts
        assert "Three-way comparison" in report
        assert "Regret breakdown" in report


# ---------------------------------------------------------------------------
# 5. Engine faithfulness unchanged + still beats both black boxes
# ---------------------------------------------------------------------------

class TestEngineFaithfulnessUnchanged:
    def _engine_metrics(self, tmp: str, sub: str) -> dict:
        _, csv_path = run_eval(
            n_users=6, n_steps=25, sim_seed=42,
            save_artefact=True, artefact_dir=Path(tmp) / sub,
        )
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                if r["recommender"] == "GlassBoxEngine":
                    return {k: float(v) for k, v in r.items() if k != "recommender"}
        return {}

    def test_engine_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self._engine_metrics(tmp, "a")
            b = self._engine_metrics(tmp, "b")
        assert a["spearman"] == b["spearman"]
        assert a["kendall"] == b["kendall"]
        assert a["mean_regret"] == b["mean_regret"]

    def test_engine_faithfulness_positive_and_beats_both_baselines(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, csv_path = run_eval(n_users=6, n_steps=25, sim_seed=42,
                                   save_artefact=True, artefact_dir=Path(tmp))
            rows = {}
            with open(csv_path) as f:
                for r in csv.DictReader(f):
                    rows[r["recommender"]] = {k: float(v) for k, v in r.items() if k != "recommender"}
        eng = rows["GlassBoxEngine"]["spearman"]
        fair = rows["OutcomeTrainedPolicy"]["spearman"]
        sky = rows["LinearRecommender"]["spearman"]
        assert eng > 0.0
        assert eng > fair, "engine glass-box faithfulness must exceed the fair black box"
        assert eng > sky, "engine glass-box faithfulness must exceed the oracle skyline"


# ---------------------------------------------------------------------------
# 6. Honest decision-quality readout
# ---------------------------------------------------------------------------

class TestHonestDecisionQuality:
    """Decision quality in the defer-worthy world (C-DEFER).

    With the simulator now requiring DEFER on injury/illness/deep-under-recovery days, the honest
    finding *flips* from the pre-C-DEFER picture: the glass-box engine — which HAS an explicit DEFER
    action keyed on readiness — now BEATS both black-box baselines on regret, because their action
    vocabulary (KEEP/REDUCE only) and learning signals cannot express "skip the session". The
    engine's faithfulness advantage over both baselines is also preserved.
    """

    @pytest.fixture(scope="class")
    def rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, csv_path = run_eval(n_users=6, n_steps=25, sim_seed=42,
                                   save_artefact=True, artefact_dir=Path(tmp))
            out = {}
            with open(csv_path) as f:
                for r in csv.DictReader(f):
                    out[r["recommender"]] = {k: float(v) for k, v in r.items() if k != "recommender"}
        return out

    def test_engine_beats_black_boxes_in_defer_world(self, rows):
        """The engine's explicit DEFER action lets it beat the baselines that cannot defer."""
        eng = rows["GlassBoxEngine"]["mean_regret"]
        fair = rows["OutcomeTrainedPolicy"]["mean_regret"]
        sky = rows["LinearRecommender"]["mean_regret"]
        assert eng < fair, f"engine ({eng:.3f}) should beat the fair baseline ({fair:.3f})"
        assert eng < sky, f"engine ({eng:.3f}) should beat the oracle skyline ({sky:.3f})"

    def test_engine_defers_when_it_should(self, rows):
        """Engine DEFER precision/recall against the oracle's defers are both strong."""
        eng = rows["GlassBoxEngine"]
        assert eng["rb_oracle_defer_rate"] > 0.0, "the oracle must defer on some steps (C-DEFER)"
        assert eng["rb_defer_precision"] >= 0.8, "engine should defer ~only when it should"
        assert eng["rb_defer_recall"] >= 0.6, "engine should catch most defer-worthy days"
        assert eng["rb_oracle_requires_volume_or_swap"] == 0.0, "no VOLUME/SWAP action-space gap"

    def test_engine_faithfulness_advantage_preserved(self, rows):
        """Only the glass-box engine has non-zero faithfulness vs g (its core contribution)."""
        eng = rows["GlassBoxEngine"]["spearman"]
        fair = rows["OutcomeTrainedPolicy"]["spearman"]
        sky = rows["LinearRecommender"]["spearman"]
        assert eng > 0.0 and eng > fair and eng > sky
