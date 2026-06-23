"""In-memory user state for the walking skeleton API slice.

Holds two kinds of state:
  - **fixture** per-user fatigue baselines (read-only seeds for demos/tests);
  - **dynamic slow-state** mutated by ``/v1/outcome`` — the per-user sleep-need Kalman snapshot
    (Part II §1.5), a small morning-context log, and the C3 per-user latent fatigue state
    (``MuscleFatigueState`` per muscle, keyed by user, §3.3 LatentState).

This is the §4 "stateful substrate" for the slice; a real deployment swaps it for a persistent
store. Determinism contract (§4.5): identical ``(slow-state, request)`` ⇒ identical response.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

from sculpt_api.engine.cycle_sensitivity import CycleSensitivityEstimator
from sculpt_api.engine.fatigue_ekf import (
    FatigueEKF,
    MuscleFatigueState,
    muscle_states_from_snapshot,
    muscle_states_snapshot,
)
from sculpt_api.engine.recovery_pool import RecoveryRatePooler
from sculpt_api.engine.sleep_need import SleepNeedEstimator
from sculpt_api.kb.muscle_classes import muscle_class_map

_FIXTURE_USERS: Dict[str, Dict[str, Any]] = {
    "u_default": {
        "fatigue_baseline": {
            "legs": 0.45,
            "glutes": 0.35,
            "core": 0.25,
            "chest": 0.20,
            "triceps": 0.20,
            "shoulders": 0.20,
            "back": 0.25,
        }
    },
    # Moderate leg fatigue: a fatigue-driven REDUCE that is still TRAINABLE (above the raised
    # defer_floor=0.20). At the old floor 0.08 this fixture carried legs=0.78, but after Bug-2 a
    # muscle that fatigued correctly DEFERs (rests) rather than merely reducing — see u_guardrail_legs
    # / the persona DEFER cases — so the "fatigued but train-with-care" demo uses moderate fatigue.
    "u_fatigued_legs": {
        "fatigue_baseline": {
            "legs": 0.40,
            "glutes": 0.32,
            "core": 0.22,
            "chest": 0.20,
            "triceps": 0.20,
            "shoulders": 0.20,
            "back": 0.25,
        }
    },
    "u_guardrail_legs": {
        "fatigue_baseline": {
            "legs": 0.92,
            "glutes": 0.70,
            "core": 0.35,
            "chest": 0.20,
            "triceps": 0.20,
            "shoulders": 0.20,
            "back": 0.25,
        }
    },
    # Maya — post-leg-day demo profile (matches personas.fatigue_baseline_override).
    "u_seed_recovered": {
        "fatigue_baseline": {
            "legs": 0.90,
            "glutes": 0.86,
            "chest": 0.52,
            "triceps": 0.50,
            "back": 0.15,
            "shoulders": 0.48,
            "core": 0.32,
            "biceps": 0.20,
        },
        "fatigue_typical": {
            "legs": 0.35,
            "glutes": 0.28,
            "chest": 0.22,
            "triceps": 0.20,
            "back": 0.18,
            "shoulders": 0.22,
            "core": 0.20,
            "biceps": 0.18,
        },
    },
}

# Dynamic slow-state (in-memory; cleared by reset_dynamic_state in tests).
_SLEEP_SNAPSHOTS: Dict[str, Dict[str, Any]] = {}
# Per-user learned cycle sensitivity β_phase snapshot (R5/§7); cold users use the population prior.
_CYCLE_SENS_SNAPSHOTS: Dict[str, Dict[str, Any]] = {}
_MORNING_CONTEXT: Dict[Tuple[str, int], Dict[str, Any]] = {}
# C3: per-user latent fatigue state  (§3.3 LatentState) — muscle→MuscleFatigueState snapshot
_LATENT_FATIGUE: Dict[str, Dict[str, Any]] = {}
# C-POOL (R2): a single process-wide hierarchical recovery-rate pooler holds ALL users' beliefs
# (γ_u per user, c_class shared across users, δ_m^u per user/muscle). Part II §1.4 / §15 R2.
_RECOVERY_POOLER: Optional[RecoveryRatePooler] = None


def _key(user_id: Optional[str]) -> str:
    return user_id or "u_default"


def get_recovery_pooler(config: Mapping[str, Any]) -> RecoveryRatePooler:
    """Return the process-wide R2 recovery-rate pooler, lazily constructed from the KB partition.

    The pooler is shared across users by design (``c_class`` offsets pool across the whole roster);
    per-user/per-muscle state lives inside it. The engine reads the muscle→class map from KB data
    (``kb/muscle_classes``) so it stays partition-agnostic (OPEN(muscle_class_partition)).
    """
    global _RECOVERY_POOLER
    if _RECOVERY_POOLER is None:
        _RECOVERY_POOLER = RecoveryRatePooler(config, muscle_class_map())
    return _RECOVERY_POOLER


def get_user_state(user_id: Optional[str]) -> Dict[str, Any]:
    """Return fixture state for a user, defaulting to u_default."""
    if user_id and user_id in _FIXTURE_USERS:
        return _FIXTURE_USERS[user_id]
    from sculpt_api.api.personas import get_persona

    persona = get_persona(user_id) if user_id else None
    if persona and persona.fatigue_baseline_override:
        return {"fatigue_baseline": dict(persona.fatigue_baseline_override)}
    return _FIXTURE_USERS["u_default"]


def get_sleep_estimator(user_id: Optional[str], config: Mapping[str, Any]) -> SleepNeedEstimator:
    """Return the user's sleep-need estimator, initialised from the population prior if unseen."""
    snapshot = _SLEEP_SNAPSHOTS.get(_key(user_id))
    if snapshot is None:
        return SleepNeedEstimator.from_config(config)
    return SleepNeedEstimator.from_snapshot(snapshot, config)


def save_sleep_estimator(user_id: Optional[str], estimator: SleepNeedEstimator) -> None:
    """Persist the user's updated sleep-need estimator snapshot."""
    _SLEEP_SNAPSHOTS[_key(user_id)] = estimator.state_snapshot()


def get_cycle_sensitivity_estimator(
    user_id: Optional[str], config: Mapping[str, Any]
) -> CycleSensitivityEstimator:
    """Return the user's cycle-sensitivity estimator, from the population prior if unseen (R5/§7)."""
    snapshot = _CYCLE_SENS_SNAPSHOTS.get(_key(user_id))
    if snapshot is None:
        return CycleSensitivityEstimator.from_config(config)
    return CycleSensitivityEstimator.from_snapshot(snapshot, config)


def save_cycle_sensitivity_estimator(
    user_id: Optional[str], estimator: CycleSensitivityEstimator
) -> None:
    """Persist the user's updated cycle-sensitivity estimator snapshot."""
    _CYCLE_SENS_SNAPSHOTS[_key(user_id)] = estimator.state_snapshot()


def record_morning_context(
    user_id: Optional[str],
    day: int,
    *,
    sleep_hours: Optional[float],
    cycle_fraction: float,
    anomaly: bool,
) -> None:
    """Record the morning observation context so a later outcome can drive the Kalman update."""
    _MORNING_CONTEXT[(_key(user_id), int(day))] = {
        "sleep_hours": sleep_hours,
        "cycle_fraction": float(cycle_fraction),
        "anomaly": bool(anomaly),
    }


def get_morning_context(user_id: Optional[str], day: int) -> Optional[Dict[str, Any]]:
    """Return the recorded morning context for (user, day), or None if none was logged."""
    return _MORNING_CONTEXT.get((_key(user_id), int(day)))


def reset_dynamic_state() -> None:
    """Clear all dynamic slow-state. Test isolation only."""
    global _RECOVERY_POOLER
    _SLEEP_SNAPSHOTS.clear()
    _CYCLE_SENS_SNAPSHOTS.clear()
    _MORNING_CONTEXT.clear()
    _LATENT_FATIGUE.clear()
    _RECOVERY_POOLER = None


# ---------------------------------------------------------------------------
# C3 — per-user latent fatigue state (MuscleFatigueState per muscle, §3.3)
# ---------------------------------------------------------------------------

def get_muscle_fatigue_states(
    user_id: Optional[str],
    config: Mapping[str, Any],
) -> Dict[str, MuscleFatigueState]:
    """Return per-muscle latent states for the user; initialised from population prior if unseen.

    Returns an empty dict (no muscles known yet) for a cold-start user — muscles are added lazily
    when first encountered in the predict/correct cycle.
    """
    entry = _LATENT_FATIGUE.get(_key(user_id))
    if entry is None:
        return {}
    ekf = FatigueEKF(config)
    # Support both new format {"states": {...}, "last_day": N} and legacy bare snapshot.
    states_snap = entry.get("states", entry) if isinstance(entry, dict) else entry
    return muscle_states_from_snapshot(states_snap, default_p=ekf._p0)


def get_fatigue_last_day(user_id: Optional[str]) -> Optional[int]:
    """Return the day when the per-user fatigue states were last persisted, or None (cold-start)."""
    entry = _LATENT_FATIGUE.get(_key(user_id))
    if entry is None or not isinstance(entry, dict):
        return None
    return entry.get("last_day")


def save_muscle_fatigue_states(
    user_id: Optional[str],
    states: Mapping[str, MuscleFatigueState],
    *,
    day: Optional[int] = None,
) -> None:
    """Persist the user's updated per-muscle latent fatigue states.

    Args:
        user_id: User key.
        states:  Current per-muscle ``MuscleFatigueState`` objects.
        day:     Day index at which these states were computed (used as ``last_day`` to
                 compute ``delta_day`` on the next load).
    """
    entry: Dict[str, Any] = {"states": muscle_states_snapshot(states)}
    if day is not None:
        entry["last_day"] = int(day)
    _LATENT_FATIGUE[_key(user_id)] = entry
