"""Demo seed startup replay (C-WIRE-1; persona data lives in ``api/personas.py``, C-PROFILES).

Replays each persona's deterministic multi-week training history through the **real**
``/v1/recommend`` → ``/v1/outcome`` orchestration at startup. The replay leaves non-trivial
*learned* state in the in-memory store so the demo shows a model that has adapted, not a cold
default:

  * the per-muscle **EKF** latent fatigue (§1.1 / R10) accumulates from the logged sets;
  * the **C-POOL** hierarchical recovery-rate pooler (R2) learns per-(user, muscle) rates from the
    rest-gap innovations between sessions;
  * the **sleep-need** Kalman estimator (§1.5) is supervised by each morning's ``morning_recovery``.

Persistence decision (C-WIRE-1): **seed-on-startup into the existing in-memory store** — the
lightest option, sufficient for a localhost demo. No SQLite; state is rebuilt on every boot by the
replay (which also re-warms the BOCPD detector, so a reload cannot surface a spurious change-point —
the per-persona kinetics are stationary).

The editable persona definitions (baselines, training intent, scenario label) live in
``api/personas.py`` — edit that file + restart to change the seeded state and recommendations. This
module is API/orchestration only: it imports the endpoint functions and drives them exactly as an
HTTP client would. It does **not** touch ``engine/`` or ``kb/`` rules.
"""

from __future__ import annotations

from typing import Any, Dict, List

# Persona definitions + the replayed training-history pattern are the single editable surface
# (api/personas.py). Re-exported here so ``from sculpt_api.api.seed import PERSONAS, get_persona,
# Persona`` keeps working for existing callers/tests.
from sculpt_api.api.personas import (  # noqa: F401  (re-exported public surface)
    BASE_LOAD,
    PERSONAS,
    PLANNED_REPS,
    PLANNED_SETS,
    PRESCRIBED_WORK,
    SESSION_EXERCISES,
    Persona,
    get_persona,
)

_SEEDED = False
_LAST_REPORT: Dict[str, Dict[str, Any]] = {}


def _session_plan() -> List[Dict[str, Any]]:
    from sculpt_api.kb.exercises import EXERCISES

    return [
        {
            "id": f"set_{idx}",
            "exercise_id": exercise_id,
            "planned_intensity": EXERCISES[exercise_id]["default_intensity"],
            "planned_sets": PLANNED_SETS,
            "planned_reps": PLANNED_REPS,
        }
        for idx, exercise_id in enumerate(SESSION_EXERCISES)
    ]


def _session_outcomes(persona: Persona) -> List[Dict[str, Any]]:
    # actual_work == prescribed_work ⇒ the work-residual channel is a no-op; the RPE channel drives
    # the EKF fatigue equilibrium and the rest-gap decay supplies the C-POOL recovery-rate signal.
    return [
        {
            "exercise_id": exercise_id,
            "actual_work": PRESCRIBED_WORK,
            "prescribed_work": PRESCRIBED_WORK,
            "rpe": persona.rpe,
            "actual_reps": PLANNED_REPS,
            "actual_load": BASE_LOAD,
        }
        for exercise_id in SESSION_EXERCISES
    ]


def _apply_fatigue_baseline_override(persona: Persona) -> None:
    """Pin the demo's per-muscle fatigue map after history replay (e.g. Maya's leg-day carryover)."""
    baseline = persona.fatigue_baseline_override
    if not baseline:
        return
    from sculpt_api.api.store import save_muscle_fatigue_states
    from sculpt_api.engine.fatigue_ekf import FatigueEKF
    from sculpt_api.kb.config import get_config

    config = get_config()
    ekf = FatigueEKF(config)
    states = {muscle: ekf.default_state(f=float(value)) for muscle, value in baseline.items()}
    save_muscle_fatigue_states(persona.user_id, states, day=persona.next_day)


def _replay(persona: Persona) -> Dict[str, Any]:
    """Replay one persona's history through the real endpoints; return a small diagnostic report."""
    # Lazy import to avoid a circular import (app imports this module at startup).
    from sculpt_api.api.app import outcome_endpoint, recommend_endpoint
    from sculpt_api.api.schemas import (
        Observations,
        OutcomeRequest,
        RecommendRequest,
        SessionProgress,
    )

    changepoints: List[str] = []
    for day in persona.session_days:
        obs = persona._observations_for_day(day)
        recommend_endpoint(
            RecommendRequest(
                user_id=persona.user_id,
                day=day,
                observations=Observations(**obs),
                plan=_session_plan(),
                session_progress=SessionProgress(completed=[]),
            )
        )
        result = outcome_endpoint(
            OutcomeRequest(
                user_id=persona.user_id,
                day=day,
                outcomes=_session_outcomes(persona),
                morning_recovery=persona.morning_recovery,
                session_end=True,
            )
        )
        if result.get("changepoint"):
            changepoints.extend(result["changepoint"])

    _apply_fatigue_baseline_override(persona)

    return {
        "days": persona.history_days,
        "sessions": len(persona.session_days),
        "changepoints": changepoints,
    }


def seed_demo_users(force: bool = False) -> Dict[str, Dict[str, Any]]:
    """Replay every persona's history into the in-memory store. Idempotent unless ``force``.

    Returns a per-persona diagnostic report (days/sessions replayed and any change-points the
    replay surfaced — expected empty for the stationary seed kinetics).
    """
    global _SEEDED, _LAST_REPORT
    if _SEEDED and not force:
        return _LAST_REPORT
    report = {persona.user_id: _replay(persona) for persona in PERSONAS}
    _SEEDED = True
    _LAST_REPORT = report
    return report
