"""Tests for C-CAL — held-out calibration of the readiness/defer threshold constants.

Guarantees:
  1. SPLIT DISCIPLINE — the calibration roster seed is DISTINCT from the eval seed, and
     ``calibrate()`` takes no seed/roster argument, so it *cannot* tune on the eval set. A whitebox
     check confirms the calibration source never hard-codes the eval seed.
  2. PROVENANCE — the constants resolved in ``kb/config.py`` match what the documented search
     produces (the config values are reproducible from the calibration routine).
  3. DETERMINISM — calibration is reproducible.
  4. IT WORKS — calibration materially reduces regret on the calibration split.
  5. FAITHFULNESS PRESERVED — on the untouched eval set, the engine's faithfulness vs g
     (Spearman / top-k / sign) does NOT regress relative to the pre-calibration defer floor.
  6. SMALL GENERALISATION GAP — eval-set regret at the calibrated constants is close to the
     calibration-set regret (no overfitting).
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, List, Tuple

import pytest

from sculpt_api.eval import calibration as cal
from sculpt_api.eval.calibration import calibrate
from sculpt_api.eval.protocol import EngineRecommender, EvalSessionProgress
from sculpt_api.eval.run_eval import _agg_faithfulness, _attribution_from_suggestion, _make_plan, _make_user_state
from sculpt_api.eval.simulator import Simulator
from sculpt_api.kb import DEFAULT_KB
from sculpt_api.kb.config import get_config

# The evaluation roster (matches the canonical artefact in run_eval / benchmarks --only decision).
EVAL_SEED, EVAL_NU, EVAL_NS = 42, 8, 40
PRE_CAL_DEFER_FLOOR = 0.0  # the engine's defer floor before C-DEFER recalibration (degenerate C-CAL)


def _build(seed: int, nu: int, ns: int) -> List[Any]:
    sim = Simulator(seed=seed)
    steps: List[Any] = []
    for u in range(nu):
        user, st = sim.create_user(f"u{u}")
        steps.extend(s for s, _ in sim.run(user, st, n_steps=ns))
    return steps


def _engine_regret_and_faithfulness(steps: List[Any], config: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    engine = EngineRecommender(kb=DEFAULT_KB, config=config)
    tot, phis, gs = 0.0, [], []
    for s in steps:
        us = _make_user_state(s, s.fatigue_obs)
        plan = _make_plan(s.exercise_id, s.demand)
        sug = engine.recommend(us, plan, EvalSessionProgress())[0]
        tot += abs(sug.action_value - s.optimal_action_value)
        phis.append(_attribution_from_suggestion([sug]))
        gs.append(s.factor_driver_g)
    return tot / len(steps), _agg_faithfulness(phis, gs)


# ---------------------------------------------------------------------------
# 1. Split discipline — calibration cannot read the eval set
# ---------------------------------------------------------------------------

class TestSplitDiscipline:
    def test_calibration_seed_distinct_from_eval_seed(self):
        assert cal.CALIBRATION_SEED != EVAL_SEED, "calibration seed must differ from the eval seed"

    def test_calibrate_takes_no_seed_or_roster_argument(self):
        """``calibrate`` exposes no seed/roster knob → it cannot be pointed at the eval set."""
        params = set(inspect.signature(calibrate).parameters)
        assert params == {"base_config"}, params
        for forbidden in ("seed", "n_users", "n_steps", "roster", "sim_seed"):
            assert forbidden not in params

    def test_calibration_source_does_not_hardcode_eval_seed(self):
        """Whitebox: the calibration roster builder never references the eval seed literal."""
        src = inspect.getsource(cal._calibration_steps) + inspect.getsource(calibrate)
        assert str(EVAL_SEED) not in src, "calibration must not reference the eval seed"
        assert "run_eval(" not in src, "calibration must not invoke the eval harness"


# ---------------------------------------------------------------------------
# 2. Provenance — config matches the calibration result
# ---------------------------------------------------------------------------

class TestProvenance:
    def test_config_matches_calibration_output(self):
        """The OPEN constants in kb/config trace to the documented search — with ONE deliberate
        exception. Post Bug-2 the shipped ``global_readiness_defer_floor`` is a manual SAFETY override
        (0.20) set ABOVE the regret-optimal calibrated value (≈0.05): a muscle at ≤20% readiness should
        rest, and erring toward rest is the stated safety principle (recall↑/precision↓). So the floor
        is provenance-tagged as a safety override ≥ the calibrated value, while readiness_scale still
        matches the calibration output exactly."""
        res = calibrate()
        config = get_config()
        assert config["global_readiness_defer_floor"] >= res.defer_floor, (
            "the shipped safety floor must be at least the regret-optimal calibrated value"
        )
        assert config["readiness_scale"] == res.readiness_scale

    def test_calibration_deterministic(self):
        a = calibrate()
        b = calibrate()
        assert (a.defer_floor, a.readiness_scale, a.calibration_regret) == (
            b.defer_floor, b.readiness_scale, b.calibration_regret
        )


# ---------------------------------------------------------------------------
# 3. It works — regret reduced on the calibration split
# ---------------------------------------------------------------------------

class TestCalibrationReducesRegret:
    def test_regret_materially_reduced_on_calibration_split(self):
        res = calibrate()
        assert res.calibration_regret < res.baseline_regret, "calibration must not worsen regret"
        # Expect a material cut (the over-DEFER fix); allow margin for future re-tuning.
        assert res.baseline_regret - res.calibration_regret > 0.10, (
            f"expected a material regret reduction, got {res.baseline_regret:.3f} -> "
            f"{res.calibration_regret:.3f}"
        )


# ---------------------------------------------------------------------------
# 4. Faithfulness preserved on the untouched eval set
# ---------------------------------------------------------------------------

class TestFaithfulnessPreserved:
    def test_eval_faithfulness_not_regressed_by_calibration(self):
        steps = _build(EVAL_SEED, EVAL_NU, EVAL_NS)
        pre_cfg = {**get_config(), "global_readiness_defer_floor": PRE_CAL_DEFER_FLOOR}
        post_cfg = dict(get_config())  # calibrated defaults

        _, pre = _engine_regret_and_faithfulness(steps, pre_cfg)
        _, post = _engine_regret_and_faithfulness(steps, post_cfg)

        # Faithfulness is invariant to the defer floor (it changes the action threshold, not the
        # factor attribution), so the calibration step itself must not regress any metric.
        for key in ("spearman", "kendall", "top_k_overlap", "sign_agreement"):
            assert post[key] >= pre[key] - 1e-9, (
                f"calibration regressed faithfulness {key}: {pre[key]:.4f} -> {post[key]:.4f}"
            )
        # And the headline faithfulness signals stay strong (engine's core contribution). After Bug-3
        # wired cycle_phase into Φ, top-k settled at ≈0.84 (modelling the luteal factor changes the
        # top-3 atom membership on luteal steps) while Spearman IMPROVED (≈0.23) and sign agreement
        # stays perfect — the cited directions are all still correct.
        assert post["spearman"] > 0.0
        assert post["top_k_overlap"] >= 0.83
        assert post["sign_agreement"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. Small generalisation gap (no overfitting to the calibration split)
# ---------------------------------------------------------------------------

class TestFaithfulnessGuard:
    """C-READY: the readiness_scale search must not buy regret at the cost of faithfulness."""

    def test_chosen_scale_does_not_regress_calibration_faithfulness(self):
        res = calibrate()
        # The chosen scale's calibration-split Spearman is at least the incumbent reference's.
        assert res.chosen_spearman >= res.reference_spearman - 1e-9, (
            f"calibration regressed faithfulness: reference={res.reference_spearman:.4f} -> "
            f"chosen={res.chosen_spearman:.4f}"
        )

    def test_faithfulness_regressing_scales_are_marked_ineligible(self):
        res = calibrate()
        scale_rows = [r for r in res.trace if r["stage"] == "readiness_scale"]
        assert scale_rows, "expected a readiness_scale search stage in the trace"
        # Any candidate whose Spearman drops below the reference must be flagged ineligible, and the
        # chosen scale must come from the eligible set.
        for r in scale_rows:
            if r["spearman"] < res.reference_spearman - 1e-9:
                assert r["eligible"] is False
        chosen_row = next(r for r in scale_rows if r["readiness_scale"] == res.readiness_scale)
        assert chosen_row["eligible"] is True


class TestGeneralisation:
    def test_eval_regret_close_to_calibration_regret(self):
        res = calibrate()
        eval_steps = _build(EVAL_SEED, EVAL_NU, EVAL_NS)
        # Generalisation is a property of the CALIBRATED operating point, so evaluate at the calibrated
        # defer floor — NOT the shipped config floor, which is a deliberate safety override (Bug 2)
        # that trades regret for recall and would otherwise masquerade as an overfitting gap.
        post_cfg = {**get_config(), "global_readiness_defer_floor": res.defer_floor}
        eval_regret, _ = _engine_regret_and_faithfulness(eval_steps, post_cfg)

        gap = abs(eval_regret - res.calibration_regret)
        assert gap < 0.10, (
            f"generalisation gap too large (overfitting?): calibration={res.calibration_regret:.3f}, "
            f"eval={eval_regret:.3f}, gap={gap:.3f}"
        )
        # And calibration materially reduced the eval-set regret vs the pre-calibration floor.
        pre_cfg = {**get_config(), "global_readiness_defer_floor": PRE_CAL_DEFER_FLOOR}
        pre_eval_regret, _ = _engine_regret_and_faithfulness(eval_steps, pre_cfg)
        assert eval_regret < pre_eval_regret - 0.10, (
            f"calibration should materially cut eval regret: {pre_eval_regret:.3f} -> {eval_regret:.3f}"
        )
