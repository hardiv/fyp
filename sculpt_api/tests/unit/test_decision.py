import pytest

from sculpt_api.engine.decision import dominant_mismatch, select_item_action
from sculpt_api.kb import DEFAULT_KB
from sculpt_api.kb.config import get_config


def test_dominant_mismatch_missing_muscle_uses_default_readiness_not_zero() -> None:
    # A demanded muscle absent from the readiness state must read at default_readiness, NOT 0 (which
    # would fabricate maximal unreadiness and force a phantom REDUCE on missing data — the C-READY
    # honesty bug). With a well-recovered default, the tiny core demand contributes no mismatch.
    assert dominant_mismatch({"core": 0.064}, {}, default_readiness=0.64) == pytest.approx(0.064 - 0.64)


def test_missing_demanded_muscle_does_not_force_reduce_when_recovered() -> None:
    # squat demands legs/glutes/core; core is absent from the injected state. A well-recovered athlete
    # must not REDUCE — the missing core channel degrades gracefully to the systemic default, not 0.
    config = get_config()
    action, meta = select_item_action(
        item={"id": "set1", "exercise_id": "squat", "planned_intensity": 0.8},
        demand={"legs": 0.176, "glutes": 0.096, "core": 0.064},
        readiness_by_muscle={"legs": 0.62, "glutes": 0.64},   # core MISSING
        fatigue_by_muscle={"legs": 0.1, "glutes": 0.08},       # core MISSING
        global_readiness=0.62,
        config=config,
        kb=DEFAULT_KB,
        default_readiness=0.64,                                # clamp(scale * systemic_R)
    )
    assert action["kind"] == "KEEP"
    assert meta["decisive_voice"] == "SOFT_POLICY"


def test_decision_selects_smallest_action_that_restores_feasibility() -> None:
    config = get_config()
    action, meta = select_item_action(
        item={"id": "set1", "exercise_id": "squat", "planned_intensity": 0.8},
        demand={"legs": 0.13},
        readiness_by_muscle={"legs": 0.11},
        fatigue_by_muscle={"legs": 0.4},
        global_readiness=0.6,
        config=config,
        kb=DEFAULT_KB,
    )
    assert action["magnitude"] == "MODERATE"
    assert meta["decisive_voice"] == "SOFT_POLICY"


def test_decision_keeps_when_feasible() -> None:
    config = get_config()
    action, _ = select_item_action(
        item={"id": "set1", "exercise_id": "plank", "planned_intensity": 0.4},
        demand={"core": 0.02},
        readiness_by_muscle={"core": 0.8},
        fatigue_by_muscle={"core": 0.1},
        global_readiness=0.8,
        config=config,
        kb=DEFAULT_KB,
    )
    assert action["kind"] == "KEEP"


def test_guardrail_forces_significant_reduce_and_is_decisive() -> None:
    config = get_config()
    action, meta = select_item_action(
        item={"id": "set1", "exercise_id": "squat", "planned_intensity": 0.9},
        demand={"legs": 0.2},
        readiness_by_muscle={"legs": 0.2},
        fatigue_by_muscle={"legs": 0.95},
        global_readiness=0.7,
        config=config,
        kb=DEFAULT_KB,
    )
    assert action["kind"] == "REDUCE"
    assert action["magnitude"] == "SIGNIFICANT"
    assert meta["decisive_voice"] == "HARD_CONSTRAINT"


def test_progression_increases_intensity_under_headroom() -> None:
    # Comfortable headroom on every demanded muscle (readiness >> demand) + progression enabled →
    # the engine recommends INCREASE ("go harder"), not just KEEP. General: driven by the
    # readiness/demand ratio, not any specific persona.
    config = {**get_config(), "enable_progression": True}
    action, meta = select_item_action(
        item={"id": "s1", "exercise_id": "bench_press", "planned_intensity": 0.6},
        demand={"chest": 0.30},
        readiness_by_muscle={"chest": 0.60},   # ratio 2.0 — ample room
        fatigue_by_muscle={"chest": 0.05},
        global_readiness=0.60,
        config=config,
        kb=DEFAULT_KB,
        default_readiness=0.60,
    )
    assert action["kind"] == "INCREASE"
    assert action["axis"] == "INTENSITY"
    assert action["value"] > 0.0
    assert meta["progression"] is True
    assert meta["binding_muscle"] == "chest"


def test_progression_disabled_by_default_keeps() -> None:
    # With the protective-only default config (enable_progression unset/False) the SAME headroom
    # yields KEEP, not INCREASE — the eval benchmark / bare engine never progresses.
    config = get_config()
    assert config.get("enable_progression", False) is False
    action, _ = select_item_action(
        item={"id": "s1", "exercise_id": "bench_press", "planned_intensity": 0.6},
        demand={"chest": 0.30},
        readiness_by_muscle={"chest": 0.60},
        fatigue_by_muscle={"chest": 0.05},
        global_readiness=0.60,
        config=config,
        kb=DEFAULT_KB,
        default_readiness=0.60,
    )
    assert action["kind"] == "KEEP"


def test_no_progression_when_well_matched() -> None:
    # Demand sits just below readiness (small headroom, < the safety-margin gate): the workout is
    # well-matched → KEEP, not INCREASE (we do not push a session up to its readiness limit).
    config = {**get_config(), "enable_progression": True}
    action, _ = select_item_action(
        item={"id": "s1", "exercise_id": "bench_press", "planned_intensity": 0.6},
        demand={"chest": 0.48},
        readiness_by_muscle={"chest": 0.50},   # ratio 1.04 — well matched
        fatigue_by_muscle={"chest": 0.3},
        global_readiness=0.50,
        config=config,
        kb=DEFAULT_KB,
        default_readiness=0.50,
    )
    assert action["kind"] == "KEEP"


def test_progression_capped_by_tightest_muscle() -> None:
    # One demanded muscle has ample room but another is near its limit: progression is capped by the
    # TIGHTEST muscle, so no INCREASE that would overrun it — here the tight muscle blocks it → KEEP.
    config = {**get_config(), "enable_progression": True}
    action, _ = select_item_action(
        item={"id": "s1", "exercise_id": "squat", "planned_intensity": 0.6},
        demand={"legs": 0.30, "glutes": 0.49},
        readiness_by_muscle={"legs": 0.90, "glutes": 0.50},  # glutes near limit (ratio 1.02)
        fatigue_by_muscle={"legs": 0.05, "glutes": 0.4},
        global_readiness=0.50,
        config=config,
        kb=DEFAULT_KB,
        default_readiness=0.50,
    )
    assert action["kind"] == "KEEP"


def test_session_defers_below_global_floor() -> None:
    # The DEFER mechanism fires when global_readiness < global_readiness_defer_floor. The default
    # floor was calibrated to 0.0 in C-CAL (the simulator oracle never defers), so this unit test
    # sets an explicit positive floor to exercise the mechanism itself, independent of that default.
    config = {**get_config(), "global_readiness_defer_floor": 0.10}
    action, _ = select_item_action(
        item={"id": "set1", "exercise_id": "squat", "planned_intensity": 0.8},
        demand={"legs": 0.16},
        readiness_by_muscle={"legs": 0.14},
        fatigue_by_muscle={"legs": 0.6},
        global_readiness=0.09,
        config=config,
        kb=DEFAULT_KB,
    )
    assert action["kind"] == "DEFER"
