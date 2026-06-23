"""C-PROFILES — persona definitions are an editable, declarative module re-exported by seed."""

from __future__ import annotations

import sculpt_api.api.personas as personas
import sculpt_api.api.seed as seed


def test_three_default_personas_with_distinct_ids():
    ids = [p.user_id for p in personas.PERSONAS]
    assert ids == ["u_seed_recovered", "u_seed_underrecovered", "u_seed_incycle"]
    assert len(set(ids)) == len(ids)


def test_seed_reexports_the_personas_source():
    # The single editable surface is api/personas.py; seed re-exports it so existing
    # ``from sculpt_api.api.seed import PERSONAS, get_persona, Persona`` keeps working.
    assert seed.PERSONAS is personas.PERSONAS
    assert seed.get_persona is personas.get_persona
    assert seed.Persona is personas.Persona


def test_baseline_observation_channels_present():
    for p in personas.PERSONAS:
        obs = p.observations
        for key in ("sleep_hours", "hrv", "hrv_baseline", "resting_hr", "rhr_baseline"):
            assert key in obs, f"{p.user_id} missing baseline channel {key}"


def test_female_personas_carry_cycle_data(): # C-PERSONADATA
    # Every female persona carries menstrual-cycle data so the §7 cycle×recovery modulation is
    # exercised (a female persona with no cycle data would be a missed flagship demo).
    for p in personas.PERSONAS:
        if p.sex == "female":
            assert p.has_cycle, f"{p.user_id} is female but has no cycle data"
            assert "menstrual_cycle_day" in p.latest_observations
        else:
            # A male persona legitimately carries no cycle channel (sexes kept coherent).
            assert not p.has_cycle
            assert "menstrual_cycle_day" not in p.latest_observations


def test_maya_is_female_and_now_cycles(): # C-PERSONADATA
    # Maya is clearly a female user; she must carry cycle data (was previously missing it).
    maya = personas.get_persona("u_seed_recovered")
    assert maya is not None
    assert maya.sex == "female" and maya.has_cycle
    assert "menstrual_cycle_day" in maya.latest_observations


def test_maya_carries_post_leg_day_fatigue_profile():
    # Tuned for the readiness-derived home display: r_m = 0.75 × R × (1 − f_m).
    # Legs/glutes: high fatigue → red (<35% readiness). Push muscles: moderate → amber. Pull/core: fresh → green.
    maya = personas.get_persona("u_seed_recovered")
    assert maya is not None and maya.fatigue_baseline_override is not None
    fb = maya.fatigue_baseline_override
    assert fb["legs"] >= 0.80       # heavily fatigued from leg day (red)
    assert fb["back"] <= 0.10       # fresh pull muscle (green, max-readiness ceiling)
    assert 0.15 <= fb["chest"] <= 0.40  # moderate push fatigue (amber readiness)


def test_cycle_persona_advances_menstrual_day_over_history():
    lena = personas.get_persona("u_seed_incycle")
    assert lena is not None and lena.has_cycle
    assert "menstrual_cycle_day" in lena.latest_observations
    # The cycle day advances with the training day across the replayed history.
    assert lena._observations_for_day(1)["menstrual_cycle_day"] == 1
    assert (
        lena._observations_for_day(1 + personas.CYCLE_PERIOD)["menstrual_cycle_day"] == 1
    )


def test_training_history_pattern_is_editable_constants():
    # The replayed history pattern lives in personas.py as plain constants seed.py consumes.
    assert personas.NUM_SESSIONS == len(personas._history_session_days())
    assert personas._history_session_days()[0] == 1
    assert seed.SESSION_EXERCISES is personas.SESSION_EXERCISES
