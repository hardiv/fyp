from sculpt_api.engine.demand import compute_item_demand
from sculpt_api.kb import DEFAULT_KB
from sculpt_api.kb.exercises import get_exercise


def test_strength_demand_is_intensity_times_share_and_clipped() -> None:
    squat = get_exercise("squat")
    item = {"exercise_id": "squat", "planned_intensity": 0.9}

    demand = compute_item_demand(item, DEFAULT_KB)

    assert demand["legs"] == 0.9 * squat["contribution"]["legs"]
    assert all(0.0 <= value <= 1.0 for value in demand.values())
