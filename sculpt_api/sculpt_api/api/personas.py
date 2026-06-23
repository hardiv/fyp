"""Editable demo persona definitions (C-PROFILES).

THIS IS THE FILE TO EDIT to change the demo profiles. Pick a persona below, change its
baseline observations / training intent / scenario label (or add a fourth persona),
restart the backend, and the seeded state — and therefore the recommendation AND its
reasoning — changes visibly.

Two edit loops (also documented in RUNBOOK.md / README.md):
  * FAST — no restart: POST /v1/recommend with a custom ``observations`` body (or the app's
    manual Observations screen) instantly overrides the seeded morning vector for that one call.
  * BASELINE / HISTORY — needs a restart: edit THIS file. The baseline observations and the
    replayed training history are applied at startup by ``api/seed.py`` (the replay drives the
    real /v1/recommend → /v1/outcome path, so the learned EKF / pooler / sleep-need state changes
    to match the edit). With ``uvicorn ... --reload`` a save triggers the restart for you.

This module is pure data + a small dataclass. It imports nothing from ``engine/`` or ``kb/`` and
performs no I/O, so editing it cannot break the decision path — at worst a bad value changes the
recommendation, which is the whole point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Training-history pattern (replayed for EVERY persona at startup).
# These shape the history that ``api/seed.py`` replays through the real endpoints. Editing them
# changes how much learned fatigue/recovery state every persona carries into the demo.
# ---------------------------------------------------------------------------
# Full-body sessions: every muscle is corrected each session so the EKF builds per-muscle fatigue and
# the C-POOL pooler sees a clean, uniform-gap rest-gap innovation per muscle. A split routine would
# confound this (a muscle's previous "before" point would be a mid-decay trough from a session that
# did not train it), so keep this a full-body set.
SESSION_EXERCISES: List[str] = ["squat", "bench_press", "deadlift", "ohp"]
SESSION_GAP_DAYS: int = 3          # rest days between seeded sessions (3-day cadence)
NUM_SESSIONS: int = 7              # ~3 weeks of training (sessions on days 1, 4, …, 19)
CYCLE_PERIOD: int = 28             # display-only cycle wrap for a persona with ``has_cycle=True``

# Constant per-set bookkeeping for the replayed outcomes. Scale is arbitrary — only ratios matter to
# the EKF work residual, and reps×load feeds the ACWR load window. (actual_work == prescribed_work ⇒
# the work-residual channel is a no-op; the per-persona ``rpe`` drives the EKF fatigue equilibrium.)
PRESCRIBED_WORK: float = 100.0
PLANNED_SETS: int = 4
PLANNED_REPS: int = 5
BASE_LOAD: float = 100.0


@dataclass(frozen=True)
class Persona:
    """A demo persona: base morning observations + constant training intent over the history."""

    user_id: str            # stable id used by the API / app (do not collide)
    name: str               # display name shown in the picker
    description: str        # one-line blurb shown under the name
    scenario: str           # scenario label/tag (e.g. "well_recovered") — drives nothing, for display
    # ---- baseline morning observations (the seeded readiness vector) ----
    # Typical sleep hours, HRV vs its baseline, resting-HR vs its baseline, prior-day strain, etc.
    # This is what the FAST loop (a custom /v1/recommend observations body) overrides per-request.
    observations: Dict[str, Any]
    # ---- training history intent (replayed) ----
    morning_recovery: float  # supervises the sleep-need Kalman each session (0..1; higher = better)
    rpe: float               # session effort → EKF fatigue equilibrium via ŷ = 5·f + 2 (higher = more fatigue)
    sex: str                 # "female" | "male" — keeps cycle data coherent (only females cycle)
    has_cycle: bool = False  # True ⇒ menstrual cycle advances through the history (luteal modulation)
    # Optional post-seed EKF / fixture fatigue map (demo narrative: e.g. leg-day carryover).
    fatigue_baseline_override: Optional[Dict[str, float]] = field(default=None, compare=False)

    # ---- derived history accessors (used by /v1/users/{id}); no need to edit ----
    @property
    def session_days(self) -> List[int]:
        return _history_session_days()

    @property
    def history_days(self) -> int:
        return self.session_days[-1]

    @property
    def next_day(self) -> int:
        # First free day after the last seeded session (leaves a rest day before the app continues).
        return self.history_days + 2

    @property
    def latest_observations(self) -> Dict[str, Any]:
        return self._observations_for_day(self.history_days)

    def _observations_for_day(self, day: int) -> Dict[str, Any]:
        obs = dict(self.observations)
        if self.has_cycle:
            obs["menstrual_cycle_day"] = ((day - 1) % CYCLE_PERIOD) + 1
        return obs


def _history_session_days() -> List[int]:
    """Deterministic full-body session day indices on a fixed cadence (days 1, 4, …)."""
    return [1 + i * SESSION_GAP_DAYS for i in range(NUM_SESSIONS)]


# ---------------------------------------------------------------------------
# THE PERSONAS. Edit a value, add/remove an entry, restart — the demo changes.
# Three defaults span the readiness range: well recovered → mid/cycle → under recovered.
# ---------------------------------------------------------------------------
PERSONAS: List[Persona] = [
    Persona(
        user_id="u_seed_recovered",
        name="Maya — well recovered",
        description="Sleeps ~8h with HRV above baseline and recovers well systemically, but did a "
        "heavy leg day yesterday — legs and glutes are still very fatigued while her back is fresh. "
        "Female: cycle advances through the history (luteal at the demo day).",
        scenario="well_recovered",
        observations={
            "sleep_hours": 8.0,
            "sleep_quality": 0.9,
            "hrv": 72,
            "hrv_baseline": 65,
            "resting_hr": 50,
            "rhr_baseline": 52,
            "wearable": {"strain": 9.0},
            "body_temp_dev": 0.0,
            "injury_flag": [],
        },
        morning_recovery=0.90,
        rpe=4.5,
        sex="female",
        has_cycle=True,  # C-PERSONADATA: Maya is female ⇒ she carries cycle data (was missing).
        # Tuned for demo readiness narrative. Formula: r_m = readiness_scale(0.75) × R(≈0.858) × (1−f_m).
        # Max achievable readiness ≈ 64% (when f=0) — the luteal+systemic ceiling. Targets that exceed
        # 64% (back 85%, biceps 80%, core 68%) are clamped to 0 fatigue; reported as ceiling-limited.
        # Actual readiness: back/biceps/core ≈ 64% (green), chest/shoulders/triceps ≈ 48-52% (amber),
        # legs ≈ 10%, glutes ≈ 14% (red). Displayed as 100%−readiness% fatigue on home screen.
        fatigue_baseline_override={
            "legs": 0.85,      # readiness ~9.7%  → displayed fatigue ~90% (red)
            "glutes": 0.78,    # readiness ~14.2% → displayed fatigue ~86% (red)
            "chest": 0.25,     # readiness ~48.3% → displayed fatigue ~52% (amber)
            "triceps": 0.22,   # readiness ~50.1% → displayed fatigue ~50% (amber)
            "shoulders": 0.19, # readiness ~52.1% → displayed fatigue ~48% (amber)
            "core": 0.0,       # readiness ~64.4% → displayed fatigue ~36% (green, ceiling)
            "back": 0.0,       # readiness ~64.4% → displayed fatigue ~36% (green, ceiling)
            "biceps": 0.0,     # readiness ~64.4% → displayed fatigue ~36% (green, ceiling)
        },
    ),
    Persona(
        user_id="u_seed_underrecovered",
        name="Sam — under recovered",
        description="Short sleep (~5.5h) with suppressed HRV and elevated resting HR; trains hard "
        "and accumulates fatigue faster than it clears.",
        scenario="under_recovered",
        observations={
            "sleep_hours": 5.5,
            "sleep_quality": 0.5,
            "hrv": 45,
            "hrv_baseline": 65,
            "resting_hr": 62,
            "rhr_baseline": 54,
            "wearable": {"strain": 16.0},
            "body_temp_dev": 0.1,
            "injury_flag": [],
        },
        morning_recovery=0.40,
        rpe=6.0,  # hard effort ⇒ the most-fatigued persona (legs settle ≈0.68, well above default)
        sex="male",  # a male persona legitimately carries no cycle channel
    ),
    Persona(
        user_id="u_seed_incycle",
        name="Lena — mid-cycle",
        description="Moderate sleep and HRV; menstrual cycle advances through the history so the "
        "luteal-phase sleep-debt modulation is exercised.",
        scenario="in_cycle",
        observations={
            "sleep_hours": 7.0,
            "sleep_quality": 0.75,
            "hrv": 58,
            "hrv_baseline": 60,
            "resting_hr": 56,
            "rhr_baseline": 55,
            "wearable": {"strain": 12.0},
            "body_temp_dev": 0.0,
            "injury_flag": [],
        },
        morning_recovery=0.70,
        rpe=5.0,  # mid effort ⇒ legs settle ≈0.51
        sex="female",
        has_cycle=True,  # mid-luteal at the demo day with a small sleep deficit ⇒ cycle visibly fires
    ),
]

_PERSONA_BY_ID: Dict[str, Persona] = {p.user_id: p for p in PERSONAS}


def get_persona(user_id: str) -> Optional[Persona]:
    """Look up a persona by id (None if unknown)."""
    return _PERSONA_BY_ID.get(user_id)
