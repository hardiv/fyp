from sculpt_api.engine.bodystate import compute_systemic_recovery
from sculpt_api.kb.config import get_config


def test_more_sleep_debt_and_hrv_debt_lower_recovery() -> None:
    config = get_config()
    base = {"sleep_hours": 7.5, "hrv": 60.0, "hrv_baseline": 60.0}
    stressed = {"sleep_hours": 5.5, "hrv": 45.0, "hrv_baseline": 60.0}

    base_recovery, _, _, _, _ = compute_systemic_recovery(base, config)
    stressed_recovery, _, _, _, _ = compute_systemic_recovery(stressed, config)

    assert stressed_recovery < base_recovery
    assert 0.0 <= base_recovery <= 1.0
    assert 0.0 <= stressed_recovery <= 1.0


def test_missing_hrv_is_omitted_gracefully() -> None:
    config = get_config()
    observations = {"sleep_hours": 6.0, "hrv": None, "hrv_baseline": None}

    recovery, deltas, _, warnings, _ = compute_systemic_recovery(observations, config)

    assert 0.0 <= recovery <= 1.0
    assert "delta_hrv" not in deltas
    assert any("hrv missing" in warning for warning in warnings)
