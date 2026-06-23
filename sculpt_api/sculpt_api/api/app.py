"""FastAPI app implementing Part II §4 endpoints for the walking skeleton."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from sculpt_api.api.errors import UnknownSessionItemError, to_http_error
from sculpt_api.api.schemas import (
    ExerciseModel,
    MorningBriefRequest,
    MorningBriefResponse,
    OutcomeRequest,
    RecommendRequest,
    RecommendResponse,
    UserPersonaDetailModel,
    UserPersonaModel,
)
from sculpt_api.api.store import (
    get_cycle_sensitivity_estimator,
    get_fatigue_last_day,
    get_morning_context,
    get_muscle_fatigue_states,
    get_recovery_pooler,
    get_sleep_estimator,
    get_user_state,
    record_morning_context,
    save_cycle_sensitivity_estimator,
    save_muscle_fatigue_states,
    save_sleep_estimator,
)
from sculpt_api.engine.bodystate import (
    compute_session_G_m,
    compute_session_load_today,
    compute_systemic_recovery,
)
from sculpt_api.engine.fatigue_ekf import FatigueEKF, MuscleFatigueState
from sculpt_api.engine.pipeline import recommend, result_to_dict
from sculpt_api.engine.readiness import compute_readiness
from sculpt_api.engine.sleep_need import cycle_fraction_from_day
from sculpt_api.kb import DEFAULT_KB
from sculpt_api.kb.catalogue import load_catalogue
from sculpt_api.kb.config import get_config
from sculpt_api.kb.exercises import EXERCISES
from sculpt_api.kb.primitives import KBValidationError

app = FastAPI(title="Sculpt API", version="0.1.0")

# ── Local-dev CORS ───────────────────────────────────────────────────────────────
# The Expo / React-Native app talks to this backend on localhost (iOS simulator + Expo dev
# server). Permissive origins are fine for a localhost-only demo (no credentials are used).
# Run:  uvicorn sculpt_api.api.app:app --reload   →   base URL http://localhost:8000
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 503 Boot Guard ─────────────────────────────────────────────────────────────
# KBValidationError raised at import time (DEFAULT_CATALOGUE validated on load) will
# prevent the module from loading, which is the intended behaviour.  The startup event
# re-validates explicitly so that any KB that bypasses import-time checks (e.g. dynamic
# reload) is caught here and surfaced as 503 to callers (§1.11, C9).
@app.on_event("startup")
async def _validate_kb_at_startup() -> None:
    """Re-validate the KB at startup; raises KBValidationError → service refuses to start."""
    load_catalogue()  # raises KBValidationError if the catalogue is malformed


@app.on_event("startup")
async def _seed_demo_users_at_startup() -> None:
    """Replay the demo personas' histories into the in-memory store so the app starts non-cold.

    Lazy import keeps the seed module out of the import graph until the app is up (it imports the
    endpoint functions defined below). Idempotent; re-warms the BOCPD detector on every boot.
    """
    from sculpt_api.api.seed import seed_demo_users

    seed_demo_users()


@app.exception_handler(KBValidationError)
async def _kb_validation_error_handler(_: Any, exc: KBValidationError) -> JSONResponse:
    """Any KBValidationError that escapes request processing maps to HTTP 503."""
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Any, exc: RequestValidationError) -> JSONResponse:
    """Map malformed request bodies to 400 per Part II §4.5."""
    return JSONResponse(status_code=400, content={"detail": exc.errors()})


def _validate_session_progress(plan: List[Dict[str, Any]], completed: List[Dict[str, Any]]) -> None:
    known_ids = {str(item["id"]) for item in plan}
    for row in completed:
        if str(row.get("item_id")) not in known_ids:
            raise UnknownSessionItemError("session_progress contains unknown item_id")


def _inject_completed_exercise_ids(
    plan: List[Dict[str, Any]], completed: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    by_id = {str(item["id"]): item for item in plan}
    out: List[Dict[str, Any]] = []
    for row in completed:
        item_id = str(row.get("item_id"))
        merged = dict(row)
        if not merged.get("exercise_id"):
            merged["exercise_id"] = by_id[item_id].get("exercise_id")
        out.append(merged)
    return out


def _ekf_predicted_fatigue(
    user_id: str,
    day: int,
    fixture_fatigue: Dict[str, float],
    completed_with_exercises: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> Dict[str, float]:
    """Read the per-user EKF states, predict to *day*, return per-muscle f_m map.

    This is the C7 recommend-path EKF step (Part II §1.1 / R10).  Pure read — does NOT
    persist (mutations only happen via ``/v1/outcome``).

    Cold-start: if no EKF states are stored for this user, seeds from ``fixture_fatigue``
    (population prior / fixture baseline) with ``delta_day=0`` (no time has elapsed in the
    model yet), preserving the pre-C7 fixture behaviour for existing tests.
    """
    ekf = FatigueEKF(config)
    stored_states = get_muscle_fatigue_states(user_id, config)
    last_day_stored = get_fatigue_last_day(user_id)

    # Seed cold-start from fixture fatigue_baseline so pre-C7 fixture users still work.
    if not stored_states:
        stored_states = {m: ekf.default_state(f=f_v) for m, f_v in fixture_fatigue.items()}

    # delta_day=0 when cold-start (no stored last_day) — model time has not advanced.
    delta_d = max(0, day - last_day_stored) if last_day_stored is not None else 0

    # Within-session G_m (0 for planning mode / empty completed list → predict-only).
    G_m = compute_session_G_m({"completed": completed_with_exercises}, config, DEFAULT_KB)

    # C-POOL (R2): source the per-muscle decay rate ρ_m^u from the hierarchical pooler; it returns
    # None (→ EKF rho_default fallback) until the user has logged a rest-gap innovation, so the cold-
    # start path is byte-identical to the pre-R2 behaviour.
    pooler = get_recovery_pooler(config)
    predicted: Dict[str, float] = dict(fixture_fatigue)
    for muscle, state in stored_states.items():
        rho_m = pooler.rho(user_id, muscle, default=None)
        new_state = ekf.predict(
            state, delta_day=delta_d, G_m=G_m.get(muscle, 0.0), rho=rho_m, load_today=0.0
        )
        predicted[muscle] = new_state.f
    return predicted


@app.post("/v1/morning-brief", response_model=MorningBriefResponse)
def morning_brief_endpoint(request: MorningBriefRequest) -> MorningBriefResponse:
    """Return learned morning ideals (sleep need + per-muscle fatigue) without a workout plan."""
    payload = request.model_dump()
    user_id = payload.get("user_id") or "u_default"
    day = int(payload["day"])
    observations = dict(payload["observations"])
    user_state = get_user_state(user_id)
    config = {**get_config()}
    # Keep the home-screen readiness consistent with the decision path's personalised β_phase.
    config["cycle_phase_amp_override"] = get_cycle_sensitivity_estimator(
        user_id, config
    ).sensitivity()

    cycle_fraction = cycle_fraction_from_day(
        observations.get("menstrual_cycle_day"), config["cycle_period_days_default"]
    )
    estimator = get_sleep_estimator(user_id, config)
    sleep_need_hours = float(estimator.need(cycle_fraction))

    fixture_fatigue = dict(user_state.get("fatigue_baseline", {}))
    typical_fatigue = dict(user_state.get("fatigue_typical", fixture_fatigue))
    ekf_fatigue = _ekf_predicted_fatigue(
        user_id=user_id,
        day=day,
        fixture_fatigue=fixture_fatigue,
        completed_with_exercises=[],
        config=config,
    )

    muscle_fatigue = {k: round(float(v), 3) for k, v in sorted(ekf_fatigue.items())}
    muscle_fatigue_typical = {
        k: round(float(v), 3) for k, v in sorted(typical_fatigue.items())
    }

    # Compute per-muscle readiness using the same formula as /v1/recommend so the home screen
    # shows values consistent with what the engine actually uses for decisions.
    obs_with_sleep_need = {**observations, "sleep_need_hours": sleep_need_hours}
    systemic_r, _deltas, _raw, _warnings, _coeffs = compute_systemic_recovery(
        obs_with_sleep_need, config
    )
    readiness_scale = float(config.get("readiness_scale", 1.0))
    readiness_by_muscle, _ = compute_readiness(
        systemic_r, ekf_fatigue, list(ekf_fatigue.keys()), readiness_scale=readiness_scale
    )
    per_muscle_readiness = {k: round(float(v), 3) for k, v in sorted(readiness_by_muscle.items())}

    return MorningBriefResponse(
        sleep_need_hours=round(sleep_need_hours, 2),
        muscle_fatigue=muscle_fatigue,
        muscle_fatigue_typical=muscle_fatigue_typical,
        per_muscle_readiness=per_muscle_readiness,
    )


@app.post("/v1/recommend", response_model=RecommendResponse)
def recommend_endpoint(request: RecommendRequest) -> RecommendResponse:
    """Thin API orchestration layer; the engine remains pure and deterministic."""
    payload = request.model_dump()
    plan = payload["plan"]
    completed = payload["session_progress"]["completed"]
    _validate_session_progress(plan, completed)

    user_id = payload.get("user_id") or "u_default"
    user_state = get_user_state(user_id)
    # The PRODUCT opts in to the INCREASE ("go harder") action (design §0/§6): under genuine readiness
    # headroom a real user is told to progress, not just KEEP. The bare engine default stays
    # protective-only (so the KB-independent eval benchmark, whose oracle has no progression action,
    # is unaffected) — see kb/config.py OPEN(enable_progression).
    config = {**get_config(), "enable_progression": True}
    # Personalised cycle sensitivity (R5/§7): feed the per-user learned β_phase into the recovery
    # luteal modulation. A cold user's β_phase equals the population prior (the catalogue amplitude),
    # so an unseen user is unchanged; users with accumulated luteal-deficit evidence diverge.
    config["cycle_phase_amp_override"] = get_cycle_sensitivity_estimator(
        user_id, config
    ).sensitivity()

    completed_with_exercises = _inject_completed_exercise_ids(plan, completed)
    payload["session_progress"]["completed"] = completed_with_exercises

    # Personalise sleep need from the persisted Kalman estimator (Part II §1.5) and record this
    # morning's context so a later /v1/outcome can pair it with the recovery supervisor.
    observations = payload["observations"]
    cycle_fraction = cycle_fraction_from_day(
        observations.get("menstrual_cycle_day"), config["cycle_period_days_default"]
    )
    if observations.get("sleep_need_hours") is None:
        estimator = get_sleep_estimator(user_id, config)
        observations["sleep_need_hours"] = estimator.need(cycle_fraction)
    record_morning_context(
        user_id,
        int(payload["day"]),
        sleep_hours=observations.get("sleep_hours"),
        cycle_fraction=cycle_fraction,
        anomaly=bool(observations.get("injury_flag")),
    )

    # C7: use EKF-predicted per-muscle fatigue as the live fatigue source (§1.1/R10).
    # Read-only path — EKF states are persisted only via /v1/outcome.
    fixture_fatigue = user_state.get("fatigue_baseline", {})
    ekf_fatigue = _ekf_predicted_fatigue(
        user_id=user_id,
        day=int(payload["day"]),
        fixture_fatigue=fixture_fatigue,
        completed_with_exercises=completed_with_exercises,
        config=config,
    )
    user_state = {**user_state, "fatigue_baseline": ekf_fatigue}

    warnings: List[str] = []
    for item in plan:
        exercise_id = item.get("exercise_id")
        if exercise_id and exercise_id not in EXERCISES:
            warnings.append(f"unknown exercise_id {exercise_id}: used fallback profile")

    try:
        result = recommend(
            user_state=user_state,
            plan=plan,
            session_progress=payload["session_progress"],
            kb=DEFAULT_KB,
            config=config,
            observations=payload["observations"],
            user_id=user_id,
            day=int(payload["day"]),
        )
    except Exception as exc:  # pragma: no cover - defensive mapping
        raise to_http_error(exc) from exc

    result_dict = result_to_dict(result)
    result_dict["warnings"] = sorted(set(result_dict["warnings"] + warnings))
    return RecommendResponse.model_validate(result_dict)


@app.post("/v1/outcome")
def outcome_endpoint(request: OutcomeRequest) -> Dict[str, Any]:
    """Log actuals and drive the estimators (Part II §4.4) — never a policy reward.

    **Sleep-need (§1.5):** ``morning_recovery`` is the supervising outcome, paired with the
    sleep hours / cycle phase recorded by the morning's ``/v1/recommend`` call.

    **Muscle-fatigue EKF (§1.1 / R10 / C7):** each entry in ``outcomes`` carries a completed
    set; the EKF ``correct_work`` / ``correct_rpe`` steps are applied per muscle.  On
    ``session_end=True`` the daily load is appended to the ACWR window and the updated states
    are persisted.

    The response is diagnostic-only and carries posterior *means* only (no residuals,
    variances, gains, or change-point probabilities — §4.4 no-belief-surfacing).
    """
    payload = request.model_dump()
    user_id = payload.get("user_id") or "u_default"
    day = int(payload["day"])
    config = get_config()

    updated: Dict[str, Any] = {}

    # --- Sleep-need Kalman update (§1.5) ---
    recovery = payload.get("morning_recovery")
    if recovery is not None:
        estimator = get_sleep_estimator(user_id, config)
        context = get_morning_context(user_id, day)
        if context is not None and context.get("sleep_hours") is not None:
            estimator.update(
                sleep_hours=context["sleep_hours"],
                recovery=float(recovery),
                cycle_fraction=context["cycle_fraction"],
                anomaly=context.get("anomaly", False),
            )
            save_sleep_estimator(user_id, estimator)
            updated["sleep_need"] = round(estimator.need(context["cycle_fraction"]), 6)

            # --- Cycle-sensitivity β_phase update (§7/R5) ---
            # β_phase is identified only on luteal days with a sleep deficit; the estimator runs
            # predict-only otherwise (graceful). recovery is the supervising outcome, never a reward.
            cyc_est = get_cycle_sensitivity_estimator(user_id, config)
            sleep_deficit = max(
                0.0, float(estimator.need(context["cycle_fraction"])) - float(context["sleep_hours"])
            )
            cyc_est.update(
                sleep_deficit=sleep_deficit,
                recovery=float(recovery),
                cycle_fraction=context["cycle_fraction"],
            )
            save_cycle_sensitivity_estimator(user_id, cyc_est)
            updated["cycle_sensitivity"] = round(cyc_est.sensitivity(), 6)
        else:
            updated["sleep_need"] = round(estimator.need(0.0), 6)

    # --- Muscle-fatigue EKF update (§1.1 / R10 / C7) ---
    outcomes_list: List[Dict[str, Any]] = payload.get("outcomes") or []
    session_end: bool = bool(payload.get("session_end", False))

    if outcomes_list or session_end:
        ekf = FatigueEKF(config)
        pooler = get_recovery_pooler(config)
        stored_states = get_muscle_fatigue_states(user_id, config)
        last_day_stored = get_fatigue_last_day(user_id)

        # Bring all stored states to the current day if they lag behind.
        delta_d = max(0, day - last_day_stored) if last_day_stored is not None else 0
        # C-POOL (R2): remember the last corrected fatigue BEFORE the across-day decay — paired with
        # the corrected fatigue after this session's first observations, it is the rest-gap innovation
        # that updates ρ_m^u (Part II §1.4 / R10).
        f_before: Dict[str, float] = {m: s.f for m, s in stored_states.items()}
        ctx = get_morning_context(user_id, day)
        injury_flag = bool(ctx.get("anomaly")) if ctx else bool(payload.get("injury_flag"))

        current_states: Dict[str, MuscleFatigueState] = {}
        for muscle, state in stored_states.items():
            if delta_d > 0:
                # Source ρ_m^u from the pooler (None → EKF rho_default cold-start fallback).
                rho_m = pooler.rho(user_id, muscle, default=None)
                current_states[muscle] = ekf.predict(
                    state, delta_day=delta_d, G_m=0.0, rho=rho_m, load_today=0.0
                )
            else:
                current_states[muscle] = state

        # CORRECT — apply EKF corrections for each completed set (§1.1).
        corrected_muscles: set = set()
        for outcome in outcomes_list:
            eid = outcome.get("exercise_id")
            if not eid:
                continue
            exercise = DEFAULT_KB.get_exercise(str(eid))
            muscles = exercise.get("contribution", {})
            actual_work = outcome.get("actual_work")
            prescribed_work = outcome.get("prescribed_work")
            rpe = outcome.get("rpe")
            for muscle in muscles:
                state = current_states.get(muscle, ekf.default_state())
                if (
                    actual_work is not None
                    and prescribed_work is not None
                    and float(prescribed_work) > 0
                ):
                    state = ekf.correct_work(
                        state,
                        actual_work=float(actual_work),
                        prescribed_work=float(prescribed_work),
                    )
                if rpe is not None:
                    state = ekf.correct_rpe(state, rpe_actual=float(rpe))
                current_states[muscle] = state
                corrected_muscles.add(muscle)

        # C-POOL (R2): feed rest-gap innovations. Across a genuine rest gap (delta_d ≥ 1) the
        # discrepancy between the predicted decay f_before·exp(−ρ·Δ) and the corrected f_after is a
        # noisy observation of ρ_m^u (Part II §1.4). Only muscles actually observed this session
        # (corrected_muscles) carry a usable f_after. Injury inflates the variance for fast
        # re-convergence (the R8-upgradable seam).
        if delta_d >= 1:
            # Deterministic muscle order: the pooler's update mutates the SHARED user-level γ and
            # class-level c components (recovery_pool.observe_log_rate), so a hash-ordered iteration
            # over this set made the learned per-muscle rates — and hence the replayed persona's
            # fatigue state — vary run-to-run (PYTHONHASHSEED-dependent). Sorting pins reproducibility.
            for muscle in sorted(corrected_muscles):
                fb = f_before.get(muscle)
                if fb is None:
                    continue
                pooler.update_from_rest_gap(
                    user_id,
                    muscle,
                    f_before=fb,
                    f_after=current_states[muscle].f,
                    delta_day=delta_d,
                    injury=injury_flag,
                )

        # C-BOCPD (R8): collect the muscles whose rest-gap log-rate stream the pooler's Adams–MacKay
        # detector flagged as a probable regime change this call. For each, reset the per-muscle
        # fatigue EKF covariance toward its prior so the next correct step re-converges fast (the
        # principled replacement for the flat q_f inflation as the regime-change mechanism). The
        # posterior MEAN is untouched (locked decision #10). Surfaced as a list of NAMES only below
        # (never run-length posteriors/probabilities; §4.4 no-belief-surfacing).
        changepoint_muscles: List[str] = pooler.consume_changepoints(user_id)
        if changepoint_muscles:
            cp_reset_var = float(config.get("cp_ekf_reset_var", config.get("fatigue_p0", 0.05)))
            for muscle in changepoint_muscles:
                st = current_states.get(muscle)
                if st is not None:
                    current_states[muscle] = ekf.reset_covariance_on_changepoint(
                        st, reset_var=cp_reset_var
                    )

        # PREDICT across days on session_end — append today's load to ACWR window (§1.2).
        if session_end and outcomes_list:
            completed_for_load = [
                {
                    "exercise_id": o.get("exercise_id"),
                    "actual_reps": o.get("actual_reps"),
                    "actual_load": o.get("actual_load"),
                }
                for o in outcomes_list
                if o.get("exercise_id")
            ]
            load_today_by_muscle = compute_session_load_today(
                {"completed": completed_for_load}, DEFAULT_KB
            )
            for muscle, state in list(current_states.items()):
                today_load = load_today_by_muscle.get(muscle, 0.0)
                new_loads = list(state.daily_loads) + [today_load]
                new_loads = new_loads[-28:]
                current_states[muscle] = MuscleFatigueState(
                    f=state.f, p=state.p, daily_loads=new_loads
                )

        save_muscle_fatigue_states(user_id, current_states, day=day)

        # C-POOL (R2): surface the current pooled per-muscle recovery rates (posterior means only —
        # no variances/innovations, §4.4). Reported once the pooler has learned from a rest gap.
        if pooler.has_estimate(user_id) and current_states:
            rho_default = float(config.get("fatigue_decay_rate_default", 0.35))
            updated["recovery_rates"] = {
                muscle: round(float(pooler.rho(user_id, muscle, default=rho_default)), 6)
                for muscle in current_states
            }

        return {"updated": updated, "changepoint": changepoint_muscles}

    return {"updated": updated, "changepoint": []}


# ── App-facing read-only surfaces (C-WIRE-1) ─────────────────────────────────────

# Presentation-only display names for catalogue ids (acronyms upper-cased); falls back to a
# title-cased id. These never alter engine data — they are convenience labels for the picker UI.
_EXERCISE_DISPLAY_NAMES: Dict[str, str] = {
    "ohp": "Overhead Press",
    "bench_press": "Bench Press",
    "leg_press": "Leg Press",
}


def _display_name(exercise_id: str) -> str:
    return _EXERCISE_DISPLAY_NAMES.get(exercise_id, exercise_id.replace("_", " ").title())


@app.get("/v1/exercises", response_model=List[ExerciseModel])
def exercises_endpoint() -> List[ExerciseModel]:
    """Expose the catalogue exercise library so the app can build plans (read-only; no engine change).

    ``default_intensity``/``contribution``/``swap_candidates`` mirror the KB exactly; ``name`` and
    ``primary_muscles`` are derived presentation conveniences.
    """
    catalogue = load_catalogue()
    out: List[ExerciseModel] = []
    for dm in catalogue.demand_maps:
        contribution = dict(dm.contribution)
        primary = sorted(contribution, key=lambda m: contribution[m], reverse=True)
        out.append(
            ExerciseModel(
                exercise_id=dm.exercise_id,
                name=_display_name(dm.exercise_id),
                default_intensity=dm.default_intensity,
                contribution=contribution,
                primary_muscles=primary,
                swap_candidates=list(dm.swap_candidates),
            )
        )
    return out


@app.get("/v1/users", response_model=List[UserPersonaModel])
def users_endpoint() -> List[UserPersonaModel]:
    """List the demo personas for the picker (static metadata; learned state lives behind /v1/recommend)."""
    from sculpt_api.api.seed import PERSONAS

    return [
        UserPersonaModel(
            user_id=p.user_id, name=p.name, description=p.description, scenario=p.scenario
        )
        for p in PERSONAS
    ]


@app.post("/v1/dev/reseed")
def dev_reseed_endpoint() -> Dict[str, Any]:
    """Reset all learned state and replay the persona seed (LOCAL-DEV / smoke reproducibility only).

    The in-memory store accumulates learned state across calls, and the hierarchical recovery pooler
    shares user-level / class-level components — so running the demo scripts or smoke suites in
    sequence can leave one persona's committed ``/v1/outcome`` contaminating the next. This endpoint
    makes a run reproducible: it clears the dynamic state and re-runs the deterministic startup
    replay, returning the same per-persona diagnostic report ``seed_demo_users`` produces. It mutates
    no engine/KB rule — it only rebuilds exactly what a fresh boot would.
    """
    from sculpt_api.api.seed import seed_demo_users
    from sculpt_api.api.store import reset_dynamic_state

    reset_dynamic_state()
    report = seed_demo_users(force=True)
    return {"reseeded": report}


@app.get("/v1/users/{user_id}", response_model=UserPersonaDetailModel)
def user_detail_endpoint(user_id: str) -> UserPersonaDetailModel:
    """Return one persona with a representative morning observation + the next free timeline day."""
    from sculpt_api.api.schemas import Observations
    from sculpt_api.api.seed import get_persona

    persona = get_persona(user_id)
    if persona is None:
        raise HTTPException(status_code=404, detail=f"unknown user_id {user_id!r}")
    return UserPersonaDetailModel(
        user_id=persona.user_id,
        name=persona.name,
        description=persona.description,
        scenario=persona.scenario,
        latest_observations=Observations(**persona.latest_observations),
        history_days=persona.history_days,
        next_day=persona.next_day,
    )

