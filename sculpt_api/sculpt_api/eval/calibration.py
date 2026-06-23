"""Held-out calibration of the readiness/defer threshold constants (C-CAL) — EVAL-ONLY.

C11's diagnosis: the engine's regret against the simulator oracle is ~97% action-KIND, the oracle
never needs VOLUME/SWAP/DEFER (``oracle_requires_volume_swap_or_defer = 0.00``), yet the engine
DEFERs a large fraction of decisions — it *over-defers*. The lever is calibration of a small, named
set of ``OPEN(...)`` constants, **not** a new action or a learned policy:

  * ``global_readiness_defer_floor`` — the global-readiness level below which the engine DEFERs.
  * ``readiness_scale``             — the multiplicative knob on the readiness operating point.

SPLIT DISCIPLINE (critical). Constants are fit ONLY on a **calibration roster** whose seed and size
are DISTINCT from the evaluation roster used by ``run_eval`` (eval = seed 42, 8×40). The eval set is
never read here — ``calibrate()`` takes no seed/roster argument at all, so it *cannot* tune on the
eval set. ``tests/unit/test_calibration.py`` asserts this. The search is a simple, deterministic
coordinate search minimising mean regret on the calibration split; faithfulness is verified
separately on the eval set (it must not regress) by the same test module.

This module never touches the product decision rule — it only proposes values for OPEN constants,
which are then recorded (with provenance) in ``kb/config.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# --- Calibration roster: DISTINCT from the eval roster (run_eval seed 42, 8 users, 40 steps). ---
# Chosen once, deterministically, and never aligned to the eval seed/size (see test_calibration.py).
CALIBRATION_SEED: int = 1234
CALIBRATION_N_USERS: int = 10
CALIBRATION_N_STEPS: int = 40

# Deterministic, documented search grids over the named constants. The defer-floor grid spans
# 0.0 (degenerate "never defer") up to 0.25 so the search can find the non-degenerate optimum that
# the defer-worthy world (C-DEFER) now supports.
DEFER_FLOOR_GRID: Tuple[float, ...] = (0.0, 0.05, 0.08, 0.10, 0.13, 0.16, 0.20, 0.25)
READINESS_SCALE_GRID: Tuple[float, ...] = (0.75, 1.0, 1.25, 1.5, 2.0)
# Pre-calibration reference floor (the degenerate C-CAL result) for the before/after baseline.
_BASELINE_DEFER_FLOOR: float = 0.0


@dataclass
class CalibrationResult:
    """Outcome of the held-out calibration search."""
    defer_floor: float
    readiness_scale: float
    calibration_regret: float          # mean regret at the chosen constants (calibration split)
    baseline_regret: float             # mean regret at the pre-calibration defaults
    n_decisions: int
    reference_spearman: float = 0.0    # calibration-split faithfulness at the incumbent scale (guard ref)
    chosen_spearman: float = 0.0       # calibration-split faithfulness at the chosen scale
    trace: List[Dict[str, Any]] = field(default_factory=list)  # search steps, for provenance


def _calibration_steps() -> List[Any]:
    """Build the calibration roster — ALWAYS from the calibration constants, never the eval seed."""
    from sculpt_api.eval.simulator import Simulator
    sim = Simulator(seed=CALIBRATION_SEED)
    steps: List[Any] = []
    for u in range(CALIBRATION_N_USERS):
        user, state = sim.create_user(f"cal_user_{u:03d}")
        steps.extend(step for step, _ in sim.run(user, state, n_steps=CALIBRATION_N_STEPS))
    return steps


def _engine_mean_regret(steps: List[Any], config: Dict[str, Any]) -> float:
    """Mean absolute regret vs the oracle for the engine under ``config`` (deterministic)."""
    from sculpt_api.eval.protocol import EngineRecommender, EvalSessionProgress
    from sculpt_api.eval.run_eval import _make_plan, _make_user_state
    from sculpt_api.kb import DEFAULT_KB

    engine = EngineRecommender(kb=DEFAULT_KB, config=config)
    total = 0.0
    for step in steps:
        us = _make_user_state(step, step.fatigue_obs)
        plan = _make_plan(step.exercise_id, step.demand)
        sug = engine.recommend(us, plan, EvalSessionProgress())[0]
        total += abs(sug.action_value - step.optimal_action_value)
    return total / max(len(steps), 1)


def _engine_spearman(steps: List[Any], config: Dict[str, Any]) -> float:
    """Mean Spearman faithfulness (engine Shapley φ vs the simulator's factor-driver g) on ``steps``.

    Computed on the CALIBRATION roster only (the caller passes the calibration split) — never the
    eval set — so the faithfulness no-regress guard on ``readiness_scale`` stays anti-circular.
    """
    from sculpt_api.eval.protocol import EngineRecommender, EvalSessionProgress
    from sculpt_api.eval.run_eval import (
        _agg_faithfulness,
        _attribution_from_suggestion,
        _make_plan,
        _make_user_state,
    )
    from sculpt_api.kb import DEFAULT_KB

    engine = EngineRecommender(kb=DEFAULT_KB, config=config)
    phis: List[Dict[str, float]] = []
    gs: List[Dict[str, float]] = []
    for step in steps:
        us = _make_user_state(step, step.fatigue_obs)
        plan = _make_plan(step.exercise_id, step.demand)
        sug = engine.recommend(us, plan, EvalSessionProgress())[0]
        phis.append(_attribution_from_suggestion([sug]))
        gs.append(step.factor_driver_g)
    return _agg_faithfulness(phis, gs)["spearman"]


def calibrate(base_config: Optional[Dict[str, Any]] = None) -> CalibrationResult:
    """Fit ``global_readiness_defer_floor`` + ``readiness_scale`` on the held-out calibration split.

    A deterministic two-stage coordinate search minimising mean regret on the calibration roster:

      1. sweep ``global_readiness_defer_floor`` over ``DEFER_FLOOR_GRID`` (readiness_scale fixed at
         its base value), keep the argmin;
      2. sweep ``readiness_scale`` over ``READINESS_SCALE_GRID`` (defer floor fixed at stage-1 best),
         keep the regret-argmin **subject to a faithfulness no-regress guard**: a scale is eligible
         only if its calibration-split Spearman (engine φ vs g) does not drop below the incumbent
         scale's Spearman. ``readiness_scale`` is by design a faithfulness-neutral threshold knob
         (it rescales the operating point, not which factors are cited), so the search must not buy a
         tiny regret gain at the cost of faithfulness (C-READY). The guard is computed on the
         CALIBRATION split only — never the eval set — so anti-circularity holds.

    Ties are broken toward the *neutral* value (largest defer floor / readiness_scale closest to 1.0),
    so a knob that does not help is left at its no-op setting rather than moved spuriously.

    Takes NO seed/roster argument — it cannot read the eval set. Returns the chosen constants, the
    calibration-split regret at those constants and at the pre-calibration defaults, and the search
    trace (for provenance).
    """
    from sculpt_api.kb.config import get_config

    cfg = dict(base_config if base_config is not None else get_config())
    steps = _calibration_steps()
    n = len(steps)

    # Reference scale is the neutral no-op; the *baseline* (pre-calibration) reference is the
    # degenerate "never defer" floor (the C-CAL result), so the before/after is measured against the
    # behaviour we are replacing — NOT whatever value currently sits in config.
    base_scale = float(cfg.get("readiness_scale", 1.0))
    baseline_regret = _engine_mean_regret(
        steps, {**cfg, "global_readiness_defer_floor": _BASELINE_DEFER_FLOOR,
                "readiness_scale": base_scale})
    trace: List[Dict[str, Any]] = []

    # Stage 1 — defer floor (ties → larger floor, i.e. keep the safety valve as high as regret allows)
    best_floor, best_regret = DEFER_FLOOR_GRID[0], float("inf")
    for floor in DEFER_FLOOR_GRID:
        r = _engine_mean_regret(steps, {**cfg, "global_readiness_defer_floor": floor,
                                        "readiness_scale": base_scale})
        trace.append({"stage": "defer_floor", "defer_floor": floor, "readiness_scale": base_scale,
                      "regret": r})
        if r < best_regret - 1e-12 or (abs(r - best_regret) <= 1e-12 and floor > best_floor):
            best_floor, best_regret = floor, r

    # Stage 2 — readiness scale (regret-argmin, FAITHFULNESS NO-REGRESS guarded; ties → closest to 1.0)
    # Reference = the incumbent scale's calibration-split Spearman. A candidate scale is eligible only
    # if it does not regress that faithfulness (readiness_scale must not trade faithfulness for regret).
    reference_spearman = _engine_spearman(
        steps, {**cfg, "global_readiness_defer_floor": best_floor, "readiness_scale": base_scale})
    best_scale, best_spearman = base_scale, reference_spearman
    for scale in READINESS_SCALE_GRID:
        candidate_cfg = {**cfg, "global_readiness_defer_floor": best_floor, "readiness_scale": scale}
        r = _engine_mean_regret(steps, candidate_cfg)
        sp = _engine_spearman(steps, candidate_cfg)
        eligible = sp >= reference_spearman - 1e-9  # faithfulness no-regress (C-READY)
        trace.append({"stage": "readiness_scale", "defer_floor": best_floor,
                      "readiness_scale": scale, "regret": r, "spearman": sp, "eligible": eligible})
        if not eligible:
            continue
        better = r < best_regret - 1e-12
        tie_closer = abs(r - best_regret) <= 1e-12 and abs(scale - 1.0) < abs(best_scale - 1.0)
        if better or tie_closer:
            best_scale, best_regret, best_spearman = scale, r, sp

    return CalibrationResult(
        defer_floor=best_floor,
        readiness_scale=best_scale,
        calibration_regret=best_regret,
        baseline_regret=baseline_regret,
        n_decisions=n,
        reference_spearman=reference_spearman,
        chosen_spearman=best_spearman,
        trace=trace,
    )


def _format_result(res: CalibrationResult) -> str:
    lines = [
        "=== C-CAL: held-out calibration of readiness/defer thresholds ===",
        f"Calibration roster: seed {CALIBRATION_SEED}, {CALIBRATION_N_USERS}×{CALIBRATION_N_STEPS} "
        f"= {res.n_decisions} decisions (DISTINCT from the eval roster).",
        f"Pre-calibration regret (defaults): {res.baseline_regret:.4f}",
        f"Chosen constants: global_readiness_defer_floor={res.defer_floor}, "
        f"readiness_scale={res.readiness_scale}",
        f"Calibration-split regret at chosen constants: {res.calibration_regret:.4f}",
        f"Faithfulness no-regress guard (calibration-split Spearman): reference="
        f"{res.reference_spearman:.4f}, chosen={res.chosen_spearman:.4f}",
        "",
        "Search trace:",
    ]
    for row in res.trace:
        extra = ""
        if "spearman" in row:
            extra = f" spearman={row['spearman']:.4f} eligible={row['eligible']}"
        lines.append(
            f"  [{row['stage']:>14}] defer_floor={row['defer_floor']:<5} "
            f"readiness_scale={row['readiness_scale']:<5} regret={row['regret']:.4f}{extra}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(_format_result(calibrate()))
