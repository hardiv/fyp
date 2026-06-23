import pytest

from sculpt_api.engine.readiness import compute_readiness, systemic_readiness_default


def test_systemic_readiness_default_is_clamped_scaled_recovery() -> None:
    # The graceful-degradation default for a demanded muscle with NO known fatigue is clamp(scale*R).
    assert systemic_readiness_default(0.8, 0.75) == pytest.approx(0.6)
    assert systemic_readiness_default(0.8) == pytest.approx(0.8)  # scale defaults to 1.0
    assert systemic_readiness_default(2.0, 1.0) == pytest.approx(1.0)  # clamped to [0,1]
    assert systemic_readiness_default(-1.0, 1.0) == pytest.approx(0.0)


def test_missing_demanded_muscle_degrades_to_systemic_default_in_global_branch() -> None:
    # core is demanded but absent from the fatigue state: compute_readiness must NOT read it as 0
    # readiness — its global branch falls back to the systemic default, and that same value is what
    # decision.dominant_mismatch must use (consistency = honesty, R4 / §16).
    per, global_readiness = compute_readiness(
        systemic_recovery=0.8,
        fatigue_by_muscle={"legs": 0.2},   # core MISSING
        demanded_muscles=["legs", "core"],
        readiness_scale=0.75,
    )
    assert "core" not in per
    default = systemic_readiness_default(0.8, 0.75)
    assert global_readiness == pytest.approx(min(per["legs"], default))


def test_higher_fatigue_lowers_readiness_and_bounds_hold() -> None:
    per_muscle, global_readiness = compute_readiness(
        systemic_recovery=0.8,
        fatigue_by_muscle={"legs": 0.2, "glutes": 0.7},
        demanded_muscles={"legs", "glutes"},
    )

    assert per_muscle["glutes"] < per_muscle["legs"]
    assert 0.0 <= per_muscle["legs"] <= 1.0
    assert 0.0 <= per_muscle["glutes"] <= 1.0
    assert global_readiness == min(per_muscle["legs"], per_muscle["glutes"])
