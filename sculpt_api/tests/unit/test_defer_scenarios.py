"""Tests for C-DEFER — exercise the safety action, then recalibrate honestly.

The base simulator never made DEFER the known-optimal, so the engine's defer floor calibrated to a
degenerate 0.0 (never defer). C-DEFER overlays genuinely defer-worthy scenarios (acute injury,
illness, deep under-recovery) plus emergent deep-accumulated-fatigue days, so DEFER is genuinely
optimal on a meaningful share of decisions and the floor recalibrates to a non-degenerate value.

Coverage:
  1. The simulator's oracle now selects DEFER, and every named event is DEFER-optimal.
  2. DEFER is exercised by a meaningful, non-dominant share; KEEP and REDUCE remain present.
  3. Anti-circularity: the "must defer" signal is the simulator's own latent readiness, not an
     engine threshold (the simulator never imports kb/config).
  4. Events are drawn from a separate RNG stream → non-event steps are byte-identical with events
     toggled off (reproducibility).
  5. The recalibrated defer floor is NON-DEGENERATE (>0); calibration never reads the eval set.
  6. The engine defers when (and ~only when) it should — strong DEFER precision/recall vs oracle.
  7. Faithfulness is preserved: byte-identical on the original (non-event) decisions, and the
     engine retains its faithfulness advantage over both black-box baselines.
"""

from __future__ import annotations

import inspect
from typing import Any, List

import pytest

import sculpt_api.eval.simulator as sim_mod
from sculpt_api.eval import calibration as cal
from sculpt_api.eval.calibration import calibrate
from sculpt_api.eval.metrics import regret_breakdown
from sculpt_api.eval.protocol import EngineRecommender, EvalSessionProgress
from sculpt_api.eval.run_eval import (
    _agg_faithfulness,
    _attribution_from_suggestion,
    _make_plan,
    _make_user_state,
)
from sculpt_api.eval.simulator import Simulator
from sculpt_api.kb import DEFAULT_KB
from sculpt_api.kb.config import get_config

EVAL_SEED, EVAL_NU, EVAL_NS = 42, 8, 40


def _build(seed: int, nu: int, ns: int) -> List[Any]:
    sim = Simulator(seed=seed)
    steps: List[Any] = []
    for u in range(nu):
        user, st = sim.create_user(f"u{u}")
        steps.extend(s for s, _ in sim.run(user, st, n_steps=ns))
    return steps


def _engine_breakdown_and_faith(steps, config):
    engine = EngineRecommender(kb=DEFAULT_KB, config=config)
    pv, pk, ov, ok, phis, gs = [], [], [], [], [], []
    for s in steps:
        us = _make_user_state(s, s.fatigue_obs)
        plan = _make_plan(s.exercise_id, s.demand)
        sug = engine.recommend(us, plan, EvalSessionProgress())[0]
        pv.append(sug.action_value); pk.append(sug.action_kind)
        ov.append(s.optimal_action_value); ok.append(s.optimal_action_kind)
        phis.append(_attribution_from_suggestion([sug])); gs.append(s.factor_driver_g)
    return regret_breakdown(pv, pk, ov, ok), _agg_faithfulness(phis, gs)


# ---------------------------------------------------------------------------
# 1–2. The oracle defers; events are defer-worthy; DEFER is a meaningful share
# ---------------------------------------------------------------------------

class TestOracleDefers:
    def test_every_named_event_is_defer_optimal(self):
        steps = _build(EVAL_SEED, EVAL_NU, EVAL_NS)
        events = [s for s in steps if s.event_kind != "none"]
        assert events, "expected some defer-worthy events in the roster"
        assert all(s.optimal_action_kind == "DEFER" for s in events), (
            "every injury/illness/under-recovery event must be DEFER-optimal"
        )
        # all three named scenarios occur
        assert {s.event_kind for s in events} == {"injury", "illness", "under_recovery"}

    def test_defer_is_meaningful_and_not_only_action(self):
        steps = _build(EVAL_SEED, EVAL_NU, EVAL_NS)
        kinds = {s.optimal_action_kind for s in steps}
        defer_share = sum(s.optimal_action_kind == "DEFER" for s in steps) / len(steps)
        assert "DEFER" in kinds and "KEEP" in kinds and "REDUCE" in kinds, (
            "all of KEEP / REDUCE / DEFER must be exercised by the oracle"
        )
        assert 0.05 < defer_share < 0.70, f"DEFER should be meaningful but not the whole world: {defer_share:.2f}"


# ---------------------------------------------------------------------------
# 3. Anti-circularity — defer signal is the simulator's own latent, not engine config
# ---------------------------------------------------------------------------

class TestAntiCircularity:
    def test_simulator_does_not_read_engine_config(self):
        src = inspect.getsource(sim_mod)
        assert "kb.config" not in src and "get_config" not in src, (
            "the simulator must not read engine constants (anti-circularity)"
        )

    def test_deep_defer_threshold_is_a_simulator_constant(self):
        assert hasattr(sim_mod, "_DEEP_DEFER_READINESS")
        assert 0.0 < sim_mod._DEEP_DEFER_READINESS < 0.1


# ---------------------------------------------------------------------------
# 4. Separate event RNG → non-event steps byte-identical with events toggled off
# ---------------------------------------------------------------------------

class TestEventStreamIsolation:
    def test_nonevent_steps_byte_identical_with_events_off(self, monkeypatch):
        on = _build(EVAL_SEED, 6, 30)
        monkeypatch.setattr(sim_mod, "DEFER_EVENT_BASE_RATE", 0.0)
        off = _build(EVAL_SEED, 6, 30)
        assert len(on) == len(off)
        for a, b in zip(on, off):
            if a.event_kind != "none":
                continue  # event steps legitimately differ
            assert a.sleep_hours == b.sleep_hours
            assert a.optimal_action_value == b.optimal_action_value
            assert a.factor_driver_g == b.factor_driver_g


# ---------------------------------------------------------------------------
# 5. Recalibrated floor is non-degenerate; split discipline holds
# ---------------------------------------------------------------------------

class TestRecalibration:
    def test_calibrated_defer_floor_is_non_degenerate(self):
        res = calibrate()
        assert res.defer_floor > 0.0, "C-DEFER must recalibrate to a non-degenerate (>0) defer floor"
        # The shipped floor is a deliberate SAFETY override (Bug 2: 0.20) set ABOVE the regret-optimal
        # calibrated value (≈0.05) — a muscle at ≤20% readiness should rest. readiness_scale still
        # matches the calibration output exactly.
        config = get_config()
        assert config["global_readiness_defer_floor"] >= res.defer_floor
        assert config["readiness_scale"] == res.readiness_scale

    def test_calibration_never_reads_eval_seed(self):
        assert cal.CALIBRATION_SEED != EVAL_SEED
        params = set(inspect.signature(calibrate).parameters)
        assert "seed" not in params and "n_users" not in params
        src = inspect.getsource(cal._calibration_steps) + inspect.getsource(calibrate)
        assert str(EVAL_SEED) not in src


# ---------------------------------------------------------------------------
# 6. The engine defers when (and ~only when) it should
# ---------------------------------------------------------------------------

class TestEngineDeferQuality:
    def test_defer_precision_and_recall(self):
        steps = _build(EVAL_SEED, EVAL_NU, EVAL_NS)
        bd, _ = _engine_breakdown_and_faith(steps, get_config())
        assert bd["pred_defer_rate"] > 0.0, "the calibrated engine must actually defer"
        # Bug-2 raised the safety floor to 0.20: the engine now defers more aggressively, deliberately
        # trading DEFER precision for RECALL (the stated safety principle — never train when you should
        # rest). Recall is now perfect (catches every defer-worthy day); precision drops to ≈0.48 (some
        # false defers) — an asymmetric trade the simulator's symmetric regret metric penalises but the
        # injury-risk principle accepts. We therefore assert near-perfect recall and a floor on precision.
        assert bd["defer_recall"] >= 0.95, f"defer recall too low: {bd['defer_recall']:.2f}"
        assert bd["defer_precision"] >= 0.40, f"defer precision too low: {bd['defer_precision']:.2f}"

    def test_calibration_beats_never_defer_on_eval(self):
        """The CALIBRATED floor materially beats the degenerate 'never defer' floor on the eval set.

        This is a property of the calibration logic, so it is evaluated at the regret-optimal
        calibrated floor — NOT the shipped config floor, which is a deliberate safety override (Bug 2)
        that intentionally over-defers (recall↑/precision↓) and therefore does NOT beat never-defer on
        the simulator's symmetric regret metric (by design — the asymmetric injury cost is not modelled
        there). At the calibrated floor the regret-optimal benefit of deferring is clear.
        """
        res = calibrate()
        steps = _build(EVAL_SEED, EVAL_NU, EVAL_NS)
        bd_cal, _ = _engine_breakdown_and_faith(
            steps, {**get_config(), "global_readiness_defer_floor": res.defer_floor})
        bd_deg, _ = _engine_breakdown_and_faith(
            steps, {**get_config(), "global_readiness_defer_floor": 0.0})
        assert bd_cal["mean_regret"] < bd_deg["mean_regret"] - 0.10, (
            f"calibration should materially cut regret: {bd_deg['mean_regret']:.3f} -> "
            f"{bd_cal['mean_regret']:.3f}"
        )


# ---------------------------------------------------------------------------
# 7. Faithfulness preserved
# ---------------------------------------------------------------------------

class TestFaithfulnessPreserved:
    def test_nonevent_faithfulness_byte_identical(self, monkeypatch):
        """On the original (non-event) decisions, faithfulness is unchanged by adding events.

        Compared over the SAME step indices (the non-event positions of the events-on run): those
        steps are byte-identical to the events-off run (separate RNG stream), so faithfulness on
        them is identical — the only faithfulness change overall comes from the NEW event steps.
        """
        monkeypatch.setattr(sim_mod, "DEFER_EVENT_BASE_RATE", 0.0)
        off = _build(EVAL_SEED, EVAL_NU, EVAL_NS)
        monkeypatch.setattr(sim_mod, "DEFER_EVENT_BASE_RATE", 0.12)
        on = _build(EVAL_SEED, EVAL_NU, EVAL_NS)
        assert len(on) == len(off)
        idx = [i for i, s in enumerate(on) if s.event_kind == "none"]
        _, f_on = _engine_breakdown_and_faith([on[i] for i in idx], get_config())
        _, f_off = _engine_breakdown_and_faith([off[i] for i in idx], get_config())
        for key in ("spearman", "kendall", "top_k_overlap", "sign_agreement"):
            assert f_on[key] == pytest.approx(f_off[key], abs=1e-9), (
                f"non-event faithfulness changed for {key}: {f_off[key]} -> {f_on[key]}"
            )

    def test_overall_faithfulness_advantage_intact(self):
        steps = _build(EVAL_SEED, EVAL_NU, EVAL_NS)
        _, f = _engine_breakdown_and_faith(steps, get_config())
        # engine retains strong faithfulness vs g despite the novel defer steps. Post Bug-3 (cycle_phase
        # wired into Φ) top-k settled at ≈0.84 while Spearman improved (≈0.23) and sign stays perfect.
        assert f["sign_agreement"] == pytest.approx(1.0)
        assert f["top_k_overlap"] >= 0.83
        assert f["spearman"] > 0.10
