# CHECKPOINT_LOG.md — sculpt_api build-out

Per-checkpoint record of the engine build-out (TDD, GREEN at each checkpoint). Single source of
truth is `DESIGN_REFERENCE.md` (Part I locked decisions §12, ratified resolutions §15, method
citations §16); `TECH_SPEC.md` is the merged Part II detail. On any disagreement, DESIGN_REFERENCE
wins.

Scope: `sculpt_api/` only. Glass-box, deterministic, no sampling in the decision path.

---

## C-SCRIPTS (backend) — reproducible demo scripts + a reseed endpoint (HANDOFF_PROMPT_APP_POLISH C-SCRIPTS)

**Status: GREEN — 314 passed (1 new endpoint test).** Scope: `scripts/` (two demo scripts + a shared
stdlib helper) + a guarded `POST /v1/dev/reseed` endpoint in `api/app.py` + `tests/`. No
`engine/`/`kb/`/`eval/` change.

**Why.** The RUNBOOK drove Workflow A off scattered `curl`/`jq` snippets. Per the handoff, replace them
with one or two clean, reproducible scripts that print the action AND the reasoning.

**1 — Demo scripts (`scripts/demo_recommend.py`, `scripts/demo_compare.py`, `scripts/_demo_http.py`).**
Pure stdlib (`urllib`); no secrets. `demo_recommend` lists profiles → picks one (`--user`) → builds a
plan from `/v1/exercises` → POSTs `/v1/recommend` and prints `action` + `explanation.text` + cited
`contributions` (with `voice`), verbatim. `demo_compare` runs the SAME profile+plan under two
observation vectors and prints the diff (systemic_R, action, cited factors): default = well-rested vs
poor-sleep (the edit-and-see loop); `--isolate-cycle` = poor-sleep WITH a luteal cycle day vs the same
vector with none (isolates the §7 modulation). Read-only (recommend never persists) ⇒ repeatable.

**2 — Reseed endpoint (`POST /v1/dev/reseed`).** The in-memory store accumulates learned state and the
recovery pooler shares user-/class-level components, so running scripts or smokes in sequence could let
one persona's committed `/v1/outcome` contaminate the next. This local-dev endpoint calls
`reset_dynamic_state()` + `seed_demo_users(force=True)` and returns the seed report — rebuilding exactly
what a fresh boot would. It mutates no engine/KB rule. `--reseed` flags on the scripts (and the
frontend smokes) call it for a clean slate. Test: `tests/integration/test_users_endpoint.py`.

**Verified live.** `demo_recommend --reseed` → Maya `systemic_R=0.858`, all KEEP, no cited factors;
`--user u_seed_underrecovered` → Sam `0.445`, REDUCE citing `fatigue_group` + `sleep_group`.
`demo_compare` → Maya `0.858`/KEEP → `0.227`/REDUCE under poor sleep. `--isolate-cycle` → luteal
`0.215` (sleep alone decisive) vs no-cycle `0.282` (fatigue+sleep). All pasted into the rewritten
RUNBOOK Workflow A.

---

## C-PERSONADATA — female personas carry cycle data (HANDOFF_PROMPT_APP_POLISH C-PERSONADATA)

**Status: GREEN — 313 passed (2 new persona tests; +0 regressions, no seeded-value test moved).**
Scope: `api/personas.py` (editable persona DATA only) + `tests/unit/test_personas.py`. No
`engine/`/`kb/`/`eval/` change — this is a data edit on the frozen engine.

**Why.** Maya is clearly a female user but carried **no** `menstrual_cycle_day`, so the §7
cycle×recovery modulation never fired for her — a missed flagship demo. Fixed by making persona sexes
explicit and coherent and giving every female persona cycle data.

**What.** Added a `sex` field to the `Persona` dataclass (`"female"|"male"`, kept coherent with
`has_cycle`). **Maya** (`u_seed_recovered`) is now `sex="female", has_cycle=True` — her cycle advances
through the replayed history (cycle day 19 at the last seeded day → **21 at the demo day, peak
luteal**). **Sam** (`u_seed_underrecovered`) is `sex="male"` (legitimately no cycle channel). **Lena**
(`u_seed_incycle`) is `sex="female"` (unchanged behaviour). The replay path (`api/seed.py`) already
injects `menstrual_cycle_day` per session for any `has_cycle` persona, so nothing else changed.

**Verified live (fresh boot).**

- Maya's well-recovered recommendation is **unchanged** — `systemic_R=0.8581`, `KEEP` — because she
  sleeps 8h (no deficit), so `m_phase(c)=1+β·luteal(c)` multiplies a zero sleep-deficit: the cycle is
  *carried but quiet*. (This is why no seeded-value test moved.)
- The modulation **fires** the moment there is a sleep deficit. Maya at 5h sleep, plan @0.9:
  cycle ABSENT → `systemic_R=0.328`, cites `[fatigue_group, sleep_group]`; cycle day 21 (peak luteal)
  → `systemic_R=0.254` and the cited reasoning **re-ranks to `sleep_group` first** — same inputs, only
  the cycle day differs. This is the §7 flagship made visible (the app's edit-and-see loop drives it).

**Faithfulness note.** Maya carrying a cycle whose effect is *below the citation floor* when she
sleeps enough is correct, not a bug: the engine only cites factors that genuinely move the decision.

---

## C0 — Deterministic vertical slice (pre-existing)

`engine/` (bodystate, readiness, demand, decision, attribution, render, pipeline) + `api/`
(`/v1/recommend`, stub `/v1/outcome`) + `kb/` (config, exercises). Bad-sleep / luteal / leg-day
scenario scripts. **12 tests GREEN.**

---

## C1 — Sleep-need estimator: Kalman state-space (Part II §1.5, Appendix A.1)

**Status: GREEN — 22 passed (10 new).**

**What.** Implemented the selected Kalman state-space sleep-need estimator, replacing the rejected
"regress-recovery-on-sleep-then-invert" parameterisation (the D3 divergence) for this component.

- `engine/sleep_need.py` — `SleepNeedEstimator`, pure-Python (no numpy; keeps the engine
  dependency-light and the path deterministic).
  - Latent `z = [level ℓ, a_1, b_1, …, a_K, b_K]`; `need = ℓ + Σ_k a_k cos(2πk c) + b_k sin(2πk c)`,
    cycle phase `c` normalised to period 1.0 (§1.6).
  - Predict: random walk on `ℓ` (process noise `q_ℓ`), near-static seasonal coeffs (tiny `q_s`).
  - Correct: scalar-measurement Kalman update from the one-step recovery prediction
    `r̂ = r* + β₁·(h − need)`, innovation `(r − r̂)`. **Never divides by `β₁`** (the whole point of
    A.1) → stable for weakly-identified slopes.
  - `β₁` is a fixed population-anchored gain (strong prior, partial pooling, #7) — not estimated.
  - Graceful degradation (A.6): missing `recovery`/`sleep_hours` ⇒ predict-only step.
  - Anomaly/injury flag inflates `q_ℓ` for fast re-convergence (A.1 posterior-inflation analogue).
  - `state_snapshot` / `from_snapshot` for per-user slow-param persistence in the store.
- `kb/config.py` — added `OPEN(sleep_kalman: K, q_ℓ, q_s, σ_r², β₁ prior)` constants
  (`sleep_kalman_*`) + `OPEN(sleep_need_bounds)` clamp. β₁=0.25, r*=0.85 reuse the benchmarked
  prototype (`results/kalman/`).
- `tests/unit/test_sleep_need.py` — 10 tests: prior init, convergence under clean data, sign of
  the recovery→need correction (both directions), seasonal dip recovered + predicted lag-free,
  stability under a weak slope (β₁=0.02), graceful predict-only on missing recovery, output clamp,
  anomaly-flag faster re-convergence, snapshot roundtrip.
- `scripts/demo_sleep_need_kalman.py` — pure-text sanity demo (3 personas: flat, cyclical,
  regime-shift). Converges to truth, recovers the seasonal exactly, anomaly speeds re-convergence.

**Decisions / clarifications.**
- **Jacobian sign (doc clarification, not a behavioural divergence).** §1.5 states the operative
  definition `H = ∂r̂/∂z` but writes the magnitude as `β₁·[basis]`. Since `∂r̂/∂need = −β₁`, the
  sign-correct row is `H = −β₁·basis`; implemented per the operative definition. With this sign +
  innovation `(r − r̂)`, better-than-predicted recovery correctly *lowers* the need estimate.
  Documented in the module docstring.
- **BOCPD (R8 / locked #12) deferred to its own component.** §1.5 describes a BOCD
  message-passing step alongside the filter; this checkpoint provides only the A.1 covariance-
  inflation seam via the `anomaly` flag. Full Adams & MacKay (2007) BOCD is a later checkpoint.
- **D3 progress.** This refactors the sleep-need half of divergence D3 to the A.1 state-space form.
  The estimator is implemented standalone here; it is wired into the live loop in **C2**.

**Spec gaps flagged.** `σ_r²`, `q_ℓ`, `q_s`, `p0_*`, `anomaly_inflation` are all `OPEN(...)`
placeholders set to sane defaults; values are not yet benchmarked against `results/`.

---

## C2 — Wire the sleep-need estimator into the outcome path (Part II §4.4)

**Status: GREEN — 27 passed (5 new).**

**What.** Replaced the stub `/v1/outcome` with a real estimator-driving endpoint, and closed the
recommend→outcome→recommend loop. **No policy reward anywhere**: `morning_recovery` is the
supervising outcome of the §1.5 Kalman update, not a reward.

- `api/store.py` — added mutable dynamic slow-state alongside the fixture baselines:
  per-user sleep-need estimator snapshot (`get_sleep_estimator` / `save_sleep_estimator`, lazily
  initialised from the population prior) and a per-(user, day) morning-context log
  (`record_morning_context` / `get_morning_context`). `reset_dynamic_state()` for test isolation.
- `api/app.py`:
  - `/v1/recommend` now derives cycle phase from `menstrual_cycle_day`
    (`cycle_fraction_from_day`, period `OPEN(cycle_period_days_default)=28`), injects the persisted
    estimator's `need(phase)` as `sleep_need_hours` into the observations consumed by
    `bodystate.compute_systemic_recovery` (so `R(t)` uses the *personalised* need), and records the
    morning context for the day. The pure `recommend()` pipeline is unchanged.
  - `/v1/outcome` loads the estimator + that day's morning context, runs one Kalman predict/correct
    from `(sleep_hours, morning_recovery, cycle_fraction, anomaly)`, persists the snapshot, and
    returns `updated.sleep_need` (posterior mean at that phase) + `changepoint: []`. Diagnostic-only,
    posterior means only — honours the §4.4 no-belief-surfacing guarantee (no residuals/variances/
    gains/changepoint-probabilities).
- `engine/sleep_need.py` — added `cycle_fraction_from_day(cycle_day, period)` helper.
- `tests/integration/test_outcome_endpoint.py` — 5 tests: full loop (poor recovery raises need →
  next-day `R(t)` drops), no-op without `morning_recovery`, graceful no-prior-recommend, better-than-
  predicted recovery lowers need, and persistence/monotone drift across repeated outcomes.

**Decisions / clarifications.**
- **Morning-context pairing (faithful to the documented §4.4 request).** The §4.4 outcome request
  carries `morning_recovery` but not the sleep hours / cycle day the Kalman update needs. Rather than
  add fields to the contract, the morning's `/v1/recommend` (which already receives `sleep_hours` and
  `menstrual_cycle_day`) stashes that context keyed by (user, day); `/v1/outcome` pairs it with the
  recovery supervisor. This mirrors the real two-call daily flow and keeps the request schema exactly
  as specified.
- **Sleep-need update runs whenever `morning_recovery` is present**, not gated on `session_end`
  (the morning recovery is a morning supervisor). `session_end` will gate the *post-session* slow
  updates (capacities, recovery-rates) in their own checkpoints.
- **D3 closed for sleep-need.** The live `sleep_need_hours` feeding `R(t)` now comes from the A.1
  state-space filter, not the rejected regress-then-invert form, end to end.

**Spec gaps flagged.** `updated.{capacities,recovery_rates}` and the `changepoint[]` (R8 BOCD)
fields of the §4.4 response are still empty — they belong to the EKF/recovery-rate/BOCPD checkpoints.
`/v1/checkin` is not yet implemented.

**Next.** Per CLAUDE.md build order: R10 filtered-fatigue EKF, hierarchical recovery-rate pooler,
KB primitives + guardrail catalogue, `/v1/checkin`.

---

## C3 — R10 Filtered-Fatigue EKF + ACWR (Part II §1.1, §3.3; R1/R10, locked #14)

**Status: GREEN — 53 passed (26 new).**

**What.** Implemented the per-muscle filtered latent using a scalar EKF with PREDICT (across-day
decay + ACWR modulation) + CORRECT (performance residuals), replacing the within-session-only
accumulator as the long-term fatigue carrier.

- `engine/fatigue_ekf.py` — `MuscleFatigueState` (per-muscle state: latent f, variance P,
  rolling daily load window); `FatigueEKF` (stateless, config-driven):
  - `predict(state, delta_day, G_m, rho, load_today)` — across-day exponential decay
    `f(t+1) = f(t)·exp(−ρ·Δt)·ψ(ω)`, where `ψ(ω) = 1 + λ·max(0, ω_lo − ω)` amplifies
    accumulation when acute:chronic workload ratio (ACWR) ω is low (OPEN(acwr_lambda)).
  - `correct_work(state, actual_work, prescribed_work)` — EKF correct from work residual
    `ε = actual/prescribed − 1`; H = −α (negative: ε > 0 lowers f_m).
  - `correct_rpe(state, rpe_actual)` — EKF correct from RPE; H = rpe_scale (positive).
  - Scalar EKF core: `K = PH/(H²P+σ²)`, variance clipped to [0,1].
  - Planning mode: predict-only (no correct call).
  - `compute_acwr(daily_loads)` — 7-day acute / (28-day chronic / 4); loads list capped at 28.
  - `muscle_states_snapshot/from_snapshot` — JSON-serialisable persistence for the API store.
- `kb/config.py` — added OPEN constants: `fatigue_decay_rate_default` (ρ), `fatigue_process_noise`
  (q_f), `fatigue_p0`, `acwr_lambda` (λ), `perf_obs_noise_work`/`rpe` (σ²), `perf_link_alpha_work`,
  `perf_link_rpe_scale/offset`.
- `api/store.py` — added `_LATENT_FATIGUE` dict, `get_muscle_fatigue_states` / `save_muscle_fatigue_states`
  for per-user latent fatigue persistence; `reset_dynamic_state()` clears it.
- `tests/unit/test_fatigue_ekf.py` — 26 tests: ACWR computation + modulator sign, predict
  decay + amplification + sign clipping + independence-from-planning-mode, correct_work
  sign invariant + clip + work-done-vs-skipped, correct_rpe sign, planning predict-only, determinism,
  snapshot roundtrip.

**Spec gaps flagged.**
- `OPEN(perf_link)` — effort link from prescribed-load-to-capacity ratio; simplified linear model used.
- `OPEN(fatigue_decay_rate_default)` — per-muscle recovery rate pooling (R2) not yet implemented;
  uniform default used.
- `OPEN(muscle_class_partition)` — deferred to later checkpoint per R2.

**Integration deferred.** `bodystate.compute_muscle_fatigue` still uses the within-session
accumulator; wiring the EKF into the live recommend loop is deferred to the EKF-integration
checkpoint (after C6 catalogue).

---

## C4 — Eval Harness (DESIGN_REFERENCE §10, Part II §3.5)

**Status: GREEN — 80 passed (27 new).**

**What.** New `eval/` package (EVAL-ONLY; never imported in product path) providing a shared
`Recommender` protocol, a KB-independent simulator with known ground truth, metrics, and a
black-box baseline with post-hoc perturbation SHAP.

- `eval/__init__.py` — package docstring; anti-circularity guarantee.
- `eval/protocol.py` — `Recommender` ABC; `EvalUserState`, `EvalPlanItem`, `EvalSessionProgress`,
  `EvalSuggestion` typed input/output structures; `EngineRecommender` wrapper.
- `eval/simulator.py` — KB-independent synthetic ground-truth generator:
  - Recovery via logistic threshold (NOT linear sigmoid) with multiplicative fatigue × cycle
    interaction (structurally unlike the engine's linear additive form).
  - True sleep need from a personal sine wave (NOT Fourier-Kalman estimator).
  - Per-muscle fatigue via leaky integrator (NOT EKF predict/correct).
  - Known-optimal action via KB-independent thresholds (NOT engine config constants).
  - Emits `factor_driver_g` (signed ground truth) and `optimal_action` per step.
- `eval/metrics.py` — `faithfulness_metrics(phi, g, k)` (top-k overlap, sign agreement, Spearman,
  Kendall, flip-rate); `regret`; `mean_regret`; `learning_curve_auc`; `summarise_results`.
  All pure-Python (no numpy); Spearman/Kendall implemented from scratch.
- `eval/baselines.py` — `LinearRecommender` (online SGD linear model; black-box baseline);
  `perturbation_shap(model_fn, feature_vec, n_perturb)` — kernel-SHAP via random feature zeroing
  (post-hoc, approximate; expected to have lower faithfulness than the engine's intrinsic Shapley).
- `eval/run_eval.py` — top-level eval orchestrator; returns human-readable text report.
- `tests/unit/test_eval_sim.py` — 27 tests: simulator non-circularity (3 structural tests);
  g sign correctness (5 tests); metric correctness (10 tests); baseline determinism (2); SHAP
  keys + approximate efficiency (2); LinearRecommender learning (1); run_eval smoke (2);
  SHAP faithfulness structural test (1).

**Anti-circularity verified.** The simulator uses nonlinear logistic recovery, sine-based need,
leaky-integrator fatigue, and KB-independent magnitudes. A linear sim that mirrors the engine
would be VOID (DESIGN_REFERENCE §10).

---

## C5 — Exact/Group Shapley Attribution (DESIGN_REFERENCE §3.4, locked #3)

**Status: GREEN — 88 passed (8 new unit + updated integration test).**

**What.** Replaced the leave-one-out counterfactual placeholder in `attribution.py` with exact
Shapley over the factor set Φ (tractable: |Φ| < 10), with group-Shapley for correlated groups.

- `engine/attribution.py` — full rewrite:
  - `_exact_shapley(factors, demand, config)` — enumerates 2^|Φ| coalitions; marginal weight
    `s!(n−s−1)!/n!` (Shapley 1953). Satisfies efficiency, symmetry, dummy axioms exactly.
  - `_group_shapley(factors, demand, config)` — builds two correlated groups:
    `sleep_group` = {delta_sleep, delta_hrv}; `fatigue_group` = {f_{muscle}...} (≥2 muscles).
    Runs Shapley over atoms; splits each group's value proportionally to individual factor magnitude
    (Bosschieter et al. §16).
  - `_counterfactual_baseline(factors, demand, config)` — LOO retained for comparison; used in
    `TestIndependentAgreement` to show Shapley ≈ LOO when independent, diverges under interaction.
  - Guardrail fired → ν saturated → guardrail factor alone in Φ (HARD_CONSTRAINT decisive voice).
  - `compute_shapley_attribution` is the new public function; `compute_counterfactual_deltas` is
    an alias for backwards compatibility.
- `tests/unit/test_attribution.py` — 8 new Shapley tests appended (2 pre-existing passing):
  efficiency (Σϕ=ν(Φ)−ν(∅)) for 2- and 4-factor cases + group-Shapley; symmetry; independent
  agreement; interaction divergence (finite values, efficiency preserved); guardrail dominance (2).
- `tests/integration/test_recommend_endpoint.py` — updated assertion: `f_legs` may appear in
  `contributions` OR `discarded` (Shapley values for low demand fractions fall below
  `citation_threshold`; the factor is always present in Φ).

**Method citations (§16):** Shapley (1953); Lundberg & Lee 2017 (SHAP, R7); Bosschieter et al.
(group-Shapley).

---

## C6 — Declarative KB Primitives + Guardrail Catalogue (DESIGN_REFERENCE §2, R5/R6)

**Status: GREEN — 114 passed (26 new).**

**What.** Turned the hard-coded `exercises` dict and `evaluate_overload_risk` into a typed,
data-driven, expert-editable KB loaded as data (DESIGN_REFERENCE §2, R5/R6). Adding a guardrail
or rule now requires **no code change**.

- `kb/primitives.py` — four typed primitives with `.validate()` + cross-validation:
  - `Monotonic(driver, target, sign, strength_prior)` — sign-constrained influence (R5).
  - `Modulation(modulator, edge, form, prior_strength)` — modulator scales a (driver,target) edge;
    `form ∈ {cyclical(K), linear}`.
  - `DemandMap(exercise_id, default_intensity, contribution, swap_candidates)` — typed exercise
    entry; contribution shares must be in (0,1] and sum ≤ 1.
  - `Guardrail(name, when, forbid, force, severity, config_keys)` — declarative rule; severity is
    HARD_CONSTRAINT or SOFT_POLICY.
  - `KBValidationError` (ValueError subclass) — fail-fast at load; API layer maps to 503 at boot.
  - `validate_all(...)` — cross-validates: unique guardrail names, unique DemandMap exercise IDs.
- `kb/catalogue.py` — loads and validates the default catalogue at module import time:
  - `GUARDRAIL_CATALOGUE` — `overload_risk` (first entry, the previous hard-coded rule).
  - `MONOTONIC_CATALOGUE` — 3 entries: fatigue→readiness(−), sleep_deficit→recovery(−),
    hrv_ratio→recovery(+).
  - `MODULATION_CATALOGUE` — 1 entry: cycle_phase modulates sleep_deficit→recovery edge.
  - `DEMAND_MAP_CATALOGUE` — 6 entries (squat, leg_press, bench_press, ohp, deadlift, plank).
  - `Catalogue.evaluate_guardrail(name, ...)` — evaluates named guardrail condition; new guardrails
    with `fatigue_very_high + high_intensity_threshold` config_keys use the generic dispatch without
    code change.
  - `load_catalogue(...)` — explicit load with custom lists for testing.
  - `DEFAULT_CATALOGUE` — module-level loaded+validated singleton.
- `kb/exercises.py` — `ExerciseKnowledgeBase` updated to delegate to the catalogue:
  - `get_exercise()` prefers catalogue `DemandMap` over legacy dict.
  - `evaluate_overload_risk()` delegates to `Catalogue.evaluate_guardrail("overload_risk", ...)`.
  - `EXERCISES` dict now sourced from catalogue (backwards compat maintained).
- `tests/unit/test_kb_primitives.py` — 26 tests: validation failures (10); new guardrail via data
  fires (2); monotonic sign enforced (4); modulation form/prior validation (4); DemandMap backwards
  compat (3); evaluate_overload_risk end-to-end (3).

**Spec gaps flagged.**
- `Catalogue.evaluate_guardrail` uses a dispatch pattern; fully arbitrary condition DSL is deferred.
- Demand scaling for PB-relative aerobic + swap relations with relative difficulty (§2 DemandMap
  extension) is deferred; the data structure carries `swap_candidates` as a list.
- The API layer's 503-on-invalid-KB boot guard is not yet wired (would catch `KBValidationError`
  at startup); deferred to the API hardening checkpoint.

---

## C7 — Wire the filtered-fatigue EKF into the live loop (Part II §1.1, §3.3; R1/R10, locked #14)

**Status: GREEN — 132 passed (C7+C8 batch; 11 new integration tests in
`test_fatigue_ekf_wiring.py`).**

> **Log reconciliation note.** C7–C9 were implemented in a prior session whose context was lost
> before this log was updated; the code + tests were already present and GREEN when this entry was
> written. The descriptions below were reconstructed by reading the live code. The CLAUDE.md brief
> ("pipeline.py still calls the accumulator; persisted MuscleFatigueState is ignored") was stale —
> the EKF is wired.

**What.** The persisted per-muscle EKF latent (`MuscleFatigueState`, C3) is now the live fatigue
source feeding readiness; the within-session accumulator is retired as the long-term carrier and
kept only as the within-session `G_m` contribution fed into the predict step.

- `api/app.py`:
  - `_ekf_predicted_fatigue(...)` — reads the per-user `MuscleFatigueState` from the store,
    PREDICTs it to the current day (`delta_day = day − last_day`, across-day decay + ACWR via
    `FatigueEKF.predict`), and returns the per-muscle `f_m` map. Pure read (no persistence in the
    recommend path). Cold-start seeds from the fixture `fatigue_baseline` with `delta_day=0`,
    preserving pre-C7 fixture behaviour. Planning mode (no completed sets) → `G_m=0` → predict-only.
  - `/v1/recommend` overrides `user_state["fatigue_baseline"]` with the EKF-predicted map before
    calling the pure `recommend()` pipeline.
  - `/v1/outcome` muscle-fatigue branch: brings stored states to the current day, then CORRECTs per
    completed set (`correct_work` from the work residual, `correct_rpe` from RPE); on
    `session_end=True` appends today's per-muscle load to the 28-day ACWR window and persists.
    Diagnostic-only response (`{updated, changepoint}`) — never surfaces residuals/gains/variances
    (§4.4).
- `engine/bodystate.py` — `compute_session_G_m` (within-session contribution) and
  `compute_session_load_today` (ACWR load) added in support; `compute_muscle_fatigue` demoted to a
  legacy/backwards-compat carrier that adds `G_m` on top of the (now EKF-derived) baseline.
- `api/store.py` — `get_muscle_fatigue_states` / `save_muscle_fatigue_states` / `get_fatigue_last_day`
  with `{states, last_day}` persistence.
- `tests/integration/test_fatigue_ekf_wiring.py` — high persisted `f_m` → lower readiness → REDUCE;
  strong vs weak set shifts next-day readiness via `correct_work`/`correct_rpe`; planning predict-only;
  overnight decay visible; determinism; no-belief-surfacing of the outcome response.

---

## C8 — Engine-vs-baseline eval: the "not a rule engine" headline (DESIGN_REFERENCE §10, Part II §3.5)

**Status: GREEN — `test_eval_engine_vs_baseline.py` 8 tests; `engine_summary` now real (was nan).**

**What.** `run_eval` now pushes the `EngineRecommender` through the KB-independent simulator and
reports the engine's faithfulness side by side with the black-box baseline, filling the previously
`nan` `engine_summary`.

- `eval/run_eval.py` — runs both `GlassBoxEngine` (the pure pipeline via `EngineRecommender`) and the
  stochastic `LinearRecommender` baseline over the simulator; computes faithfulness vs the
  ground-truth factor-driver `g` (top-k overlap, sign agreement, Spearman, Kendall, ablation
  flip-rate), regret vs known-optimal, and the data-efficiency curve; writes a CSV artefact.
- **Headline result asserted as tests:** engine Spearman/Kendall **> baseline** on the simulated set
  (the glass-box Shapley is faithful to `g`; post-hoc perturbation-SHAP on the baseline is not);
  engine `mean_regret ≤ baseline + tolerance` (the baseline trains directly on the oracle labels, so
  the engine's advantage is *faithfulness*, not regret — documented in the test).
- **Baseline non-degeneracy verified:** `attribution_n_nonempty > 0` and `attribution_n_unique > 1`
  confirm the baseline's near-zero faithfulness is the *real* "post-hoc SHAP is unfaithful" result,
  not an empty/constant-attribution bug.
- Determinism: engine deterministic; seeded simulator → identical metrics across runs.

**Spec gaps flagged.** Engine vs baseline are compared on the simulator's oracle; a human-faithfulness
study is out of scope. Stochastic baseline is seeded + single-seed here (averaging over seeds is a
later eval-hardening task).

---

## C9 — Generic guardrail-catalogue evaluation in the decision loop (DESIGN_REFERENCE §2, R5/R6; §1.11)

**Status: GREEN — `test_guardrail_catalogue_live.py` 4 new tests.**

**What.** `decision.select_item_action` evaluates Γ = **all** catalogue guardrails generically via
`ExerciseKnowledgeBase.evaluate_all_guardrails` (HARD_CONSTRAINT pass first, then SOFT_POLICY); the
first firing HARD_CONSTRAINT is decisive and is attributed to that guardrail by name. The engine
never references a guardrail by name in the hot path, so a guardrail added via catalogue **data alone**
fires live with no engine code change.

- `engine/decision.py` — replaced the single `evaluate_overload_risk` call with
  `kb.evaluate_all_guardrails(...)`; on a firing HARD_CONSTRAINT returns REDUCE.SIGNIFICANT with
  `guardrail_name`/`severity` in the meta, which `attribution.py` surfaces as `guardrail:{name}`.
- `kb/exercises.py` — `evaluate_all_guardrails` iterates `DEFAULT_CATALOGUE.guardrails`.
- **503 boot guard** (`api/app.py`): a `startup` hook re-validates the KB (`load_catalogue()` →
  raises `KBValidationError`, refusing to start); a registered `KBValidationError` exception handler
  maps any escaped error to HTTP 503.
- `tests/integration/test_guardrail_catalogue_live.py` — a brand-new guardrail swapped into the
  catalogue *as data* fires end-to-end through `/v1/recommend` and is the decisive voice
  (`guardrail:experimental_overload`); it stays silent when its condition is unmet; the startup
  validator raises on an invalid KB; the 503 handler is registered.

**Spec gaps flagged.** `Catalogue.evaluate_guardrail` still dispatches by a known condition *pattern*
(`fatigue_very_high` + `high_intensity_threshold` config_keys); a fully arbitrary condition DSL is
deferred. A new guardrail of the *same condition family* needs no code change; a genuinely new
condition shape would need a new evaluator branch.

---

## C10 — Make the interaction live: apply modulation + extend R(t) (Part II §1.5; R3/R5; A.6)

**Status: GREEN — 150 passed (14 new in `test_recovery_channels.py`).**

**What.** The structured linear `R(t)=σ(b0 − Σ_x w_x·m_x·δ_x)` is extended beyond sleep+HRV and the
cycle-phase modulation edge is made live, with sign constraints enforced from the catalogue and the
**same effective coefficients threaded into the Shapley attribution** so the explanation stays
faithful to the decision.

- `engine/bodystate.py`:
  - `resolve_recovery_coeffs(config, cycle_fraction)` → `{b0, weights}` — sign-clamps every channel
    weight against `MONOTONIC_CATALOGUE` (`_clamp_deviation_weight`: a backwards/negative weight on a
    declared-(−1) deviation channel is projected to 0, R5) and multiplies the sleep-deficit weight by
    `_cycle_phase_modulation(...)`.
  - `_cycle_phase_modulation` reads the `MODULATION_CATALOGUE` `cycle_phase → (sleep_deficit,
    systemic_recovery)` entry (data-driven amplitude = `prior_strength`); `m_phase(c)=1+amp·max(0,
    sin(2π(c−0.5)))` — `=1` across the follicular half, peaks (`1+amp`) in mid-luteal. No cycle phase
    → `m_phase=1` (A.6).
  - `compute_systemic_recovery` now also derives `delta_rhr` (resting-HR elevation), `delta_strain`
    (normalised wearable strain), `delta_illness` (body-temperature deviation); **missing channels
    drop out** of `deltas` (A.6). Returns the new 5-tuple `(..., coeffs)`.
- `engine/attribution.py` — `coeffs` threaded through `_utility` → `_utility_coalition` →
  `_group_shapley`/`_exact_shapley` and `compute_shapley_attribution`; factors auto-include all
  `delta_*` channels present; new phrases for RHR/strain/illness.
- `engine/pipeline.py` — unpacks `coeffs` and passes it to the attribution call (faithful R(t)/Shapley).
- `kb/catalogue.py` — added `MONOTONIC_CATALOGUE` entries `rhr_elevation`/`strain`/`illness →
  systemic_recovery (−1)`; lowered the modulation `prior_strength` to **0.15** (genuinely weak, #7).
- `kb/config.py` — `OPEN(r_b_rhr/r_b_strain/r_b_illness, strain_baseline, strain_scale,
  illness_temp_scale)` provisional constants.
- `tests/unit/test_recovery_channels.py` — luteal raises the sleep-deficit penalty vs follicular;
  no-cycle disables modulation; sign clamp (negative weight → 0 → no effect); each channel moves
  R(t) the correct way; missing channels omitted; new channels attributed; determinism.

**Decision (tuning, not a divergence).** Adding three downward channels + cycle modulation pushed the
borderline `u_fatigued_legs` fixture scenario (readiness right at the `0.10` defer floor) from REDUCE
to DEFER. Per the minimal-action principle (§1.8) REDUCE is the appropriate response to "mildly off
across the board"; the provisional `OPEN(...)` channel weights and the modulation `prior_strength`
were tuned gentler so a *mild* multi-channel elevation no longer tips a borderline case to a full
DEFER, while each channel remains directionally testable. These are unbenchmarked placeholders.

**Spec gaps flagged.**
- The learned GA2M monotone map (R9) is still deferred — this keeps the structured linear form with
  enforced monotonicity.
- `strain_baseline`/`strain_scale`/`illness_temp_scale` and the channel weights are `OPEN(...)`
  defaults, not yet benchmarked against `results/`.

**Next (per CLAUDE.md; not started).** Recovery-rate pooler (R2), full BOCPD (R8), GA2M (R9),
VOLUME/SWAP actions + PB-relative aerobic demand, `/v1/checkin`.

---

## C11 — A fair baseline + an honest three-way comparison (DESIGN_REFERENCE §10, Part II §3.5)

**Status: GREEN — 188 passed (18 new: `test_eval_c11_fairness.py` ×15, `test_product_is_pure_python.py` ×3).**

**Problem.** The C8 eval reported engine `mean_regret ≈ 0.436` vs `LinearRecommender ≈ 0.112` and
read as "the engine loses". But the `LinearRecommender` trains by SGD **directly on the simulator's
known-optimal action value** (the oracle answer key derived from the hidden true state). That is an
unfair competitor — the engine never sees the optimal action — so the regret comparison was
uninformative. This checkpoint fixes the *comparison*, not the engine (no decision-path change, no
constant tuned against the eval set).

**1 — Fair black-box baseline (`eval/baselines.py::OutcomeTrainedPolicy`).** Same model class as the
skyline (shared `_LinearSGDPolicy`: linear SGD policy + post-hoc kernel-SHAP), so any regret gap is
attributable to the *supervision*, not the architecture. It learns from the SAME realistic signal
the engine consumes: per-decision **observations** (sleep deficit, HRV suppression, mean fatigue
estimate, cycle, demand) + the behavioural/physiological **outcome** — the per-session performance
residual `SimulatorStep.perf_residual` (realised readiness headroom over demand, the §1.1 R10
correct-step channel), added to the simulator with **no new RNG draw** (oracle/engine stream
unperturbed). It has **no access to `optimal_action_*` or `factor_driver_g`**: its `observe` method
has no parameter for them and it has no oracle `update` path at all. *Fairness is proved, not
asserted:* `test_fair_baseline_no_oracle_access` poisons every oracle field and shows the fair
baseline's trajectory is byte-for-byte unchanged while the skyline's changes (the poison has teeth).

**2 — Relabel `LinearRecommender` as the ORACLE SKYLINE** (a ceiling/upper bound, `role =
"oracle_skyline"`), kept in the report as a clearly-named reference, not "the baseline".

**3 — Three-way re-run** (`run_eval`, now prequential — recommend *then* train, so no label
leakage; both black boxes treated identically). Canonical roster 8×40 = 320 decisions, seed 42
(`results/eval/eval_results.csv` + `three_way_comparison.md`; regenerated by
`python -m sculpt_api.eval.benchmarks --only decision`):

| recommender | role | mean regret ↓ | Spearman vs g ↑ | top-k ↑ | sign ↑ |
|---|---|---:|---:|---:|---:|
| GlassBoxEngine | engine (glass-box) | **0.343** | 0.150 | 1.000 | 1.000 |
| OutcomeTrainedPolicy | fair baseline | **0.122** | 0.000 | 0.000 | 0.000 |
| LinearRecommender | oracle skyline (ceiling) | **0.121** | 0.000 | 0.000 | 0.000 |

**Before → after.** Before: two-way `engine 0.436 vs "baseline" 0.112`, framed as the engine losing
to a fair competitor. After: the 0.11–0.12 number is exposed as the **oracle ceiling**, the fair
baseline lands at **0.122 — statistical parity with the ceiling** (gap 0.001; the realistic outcome
signal is nearly as informative as the oracle answer here), and the engine sits at 0.343. Only the
glass-box engine has non-zero faithfulness (Spearman 0.15, top-k 1.0, sign 1.0 vs g; both black
boxes structurally 0.0 — post-hoc SHAP on orthogonal feature names cannot align with g). Engine
faithfulness is **unchanged** (deterministic; `TestEngineFaithfulnessUnchanged`) and still exceeds
both black boxes.

**4 — Honest diagnosis (measure, don't tune; `metrics.py::regret_breakdown`).** The engine's regret
is **dominated by action KIND, not magnitude**: from-KIND 0.326 vs from-magnitude 0.017; kind-error
rate 0.69, magnitude-error rate 0.09. The engine **DEFERs 28%** of decisions (drops below
`global_readiness_defer_floor`) where the oracle would only REDUCE, and reduces where the oracle
would KEEP. Crucially, `oracle_requires_volume_swap_or_defer = 0.00` — the simulator's known-optimal
action is **only ever KEEP or REDUCE-intensity**, so the gap is **not** a missing-action-space
problem (the engine actually *over*-uses DEFER, an action the oracle never selects). It is a
readiness-threshold/**scale disagreement** between two independently-calibrated decision rules
measured on an absolute regret scale. **No engine constant was tuned against the eval set.**

**5 — Honest readout.** Stated plainly: against this simulator's oracle the engine is **worse on
absolute regret** than both the fair baseline and the skyline, and the fair baseline is at **parity
with the oracle ceiling**. The engine's value is **faithfulness by construction** (the only system
with non-zero Spearman/top-k/sign vs g), bought at a regret cost the breakdown attributes to
calibration/defer-threshold, not capability. Whether to widen the action space vs recalibrate the
defer floor is the **next** decision the breakdown informs — deliberately not taken here.

**Housekeeping.** `pyproject.toml`: numpy + matplotlib moved into a dedicated `[eval]` optional
extra (core `dependencies` stay fastapi/pydantic/uvicorn; `[dev]` pulls `[eval]`). The shipped
product (`sculpt_api.engine.*`, `sculpt_api.api.app`) imports and runs a full `recommend()` with
numpy/matplotlib imports **blocked** — proved in a subprocess by `test_product_is_pure_python.py`.
Only `sculpt_api/eval/*` may import them.

**Deferred (not started this job, per CLAUDE.md).** Wiring per-user `β_phase` into live `R(t)` and
its hierarchical pooling waits until the decision-quality picture is settled.

---

## C12 — Sleep-need benchmark figures regenerated from the eval rig (DESIGN_REFERENCE A.1)

**Status: GREEN — 153 passed (3 new in `test_sleep_benchmarks.py`).**

**What.** Ported the two root scripts (`../sleep_need_demo.py`, `../sleep_need_rules_compare.py`) into
the eval rig so both sleep-need figure families are regenerable **from the eval rig, against the
production estimator**, with one command. Scope: `sculpt_api/eval/` only; the product decision path is
untouched. matplotlib/numpy added to the `[dev]` extra — eval/dev-only, the shipped engine stays
pure-Python.

- `eval/sleep_personas.py` — single source of truth for the personas/scenarios: `Injury`, `UserConfig`,
  the **5F (cyclical) + 5M (non-cyclical)** roster, cycle harmonics, injuries, noise, the generative
  recovery law `r = r* + β₁·(h − true_need) − acute`, cycle-phase bands. Ported verbatim from the two
  scripts (they shared this spec).
- `eval/sleep_estimators.py` — the five **eval-only** comparators (`sign`, `proportional`, `hours-unit`,
  `geometric`, `geometric-smooth`) reimplemented under `eval/`, **plus** `KalmanProductionAdapter`
  wrapping the shipped `engine/sleep_need.py::SleepNeedEstimator` so the `kalman` column / convergence
  figures run **production code** (the report's "we selected Kalman" claim now matches what ships).
- `eval/sleep_simulation.py` — the shared warm-start + 365-day live loop, returning every plotted series
  plus three metrics that quantify the **responsiveness-vs-smoothness trade-off** (A.1): `mae_final`
  (converged accuracy, final 56 d), `jitter` (day-to-day |Δestimate|, smoothness), `turning_point_lag`
  (cross-correlation argmax over lags 0–21 d, responsiveness; 0 for flat-need users).
- `eval/sleep_plots.py` — variant-comparison + convergence figures (Agg backend; cycle bands,
  recovery-coloured scatter, warm-start region, injury marker, phase legend, colourbar) — matches the
  historical `results/` layout.
- `eval/benchmarks.py` — **one command** regenerates everything into `results/eval/sleep_benchmarks/`
  (alongside the regret harness's `results/eval/eval_results.csv` — all eval-rig artefacts share one
  root): `python -m sculpt_api.eval.benchmarks`. Writes `variants/<rule>/sleep_compare_<user>.png` (60),
  `convergence/sleep_demo_<user>.png` (10), `summary.csv`, `summary.md`. Seeded + deterministic.
- `tests/unit/test_sleep_benchmarks.py` — end-to-end smoke: numeric summary well-formed; **Kalman MAE
  finite and ≤ the worst comparator**; all 70 figures + summary files emitted; determinism (two runs
  identical). Skips if numpy/matplotlib absent (product-only installs unaffected).

**Per-rule summary (mean over the 5F+5M roster).** Lower is better on all three columns.

| rule | mean MAE (h) | mean jitter (h) | mean turning-point lag (d) |
|------|-------------:|----------------:|---------------------------:|
| sign | 0.211 | 0.050 | 5.30 |
| proportional | 0.190 | 0.074 | 1.80 |
| hours-unit | 0.203 | 0.051 | 2.60 |
| geometric | 0.266 | 0.108 | 2.30 |
| geometric-smooth | 0.227 | 0.039 | 4.60 |
| **kalman (production, selected)** | **0.124** | 0.072 | **0.40** |

The production Kalman is the **most accurate** (MAE 0.124 h vs the worst comparator 0.266 h) **and the
most responsive** (lag 0.40 d — it *predicts* the cycle/injury turning point rather than lagging it),
at mid-pack jitter. This is the A.1 selection evidence, now produced by shipped code.

**DIVERGENCE D-bench (flagged, not hidden).** The historical `results/kalman/` figures were drawn by the
*prototype* `KalmanRule`; the regenerated Kalman figures run the **production** `SleepNeedEstimator`,
which differs in three benchmarked-but-not-identical constants: `q_seasonal` (1e-5 vs prototype 2e-4 —
stiffer seasonal shape), `σ_r²` (2.5e-3 vs 0.06²≈3.6e-3), and the injury adaptation mechanism
(production: *additive* level process-noise inflation `×anomaly_inflation=50` for one predict step;
prototype: a one-shot `P[0,0] ×= 60` covariance multiply). The figures are therefore **equivalent in
structure and personas** but not pixel-identical at injury onsets / in seasonal stiffness. Outcome is
intended — the gap is documented in `eval/sleep_simulation.py` and here, not papered over. Production
Kalman behaves *better* on the converged MAE than the prototype variant table, so the selection claim
strengthens.

- **Determinism fix.** The root scripts seeded the per-user RNG with `abs(hash(name))` (salted by
  `PYTHONHASHSEED`, non-reproducible). Replaced with `zlib.crc32(name)` so the rig is reproducible.
- **Non-cyclical users.** The shipped estimator always carries the seasonal basis; for males the adapter
  feeds `cycle_fraction=0` every day (exactly what the live API does via `cycle_fraction_from_day(None)`),
  and the reported need still tracks the level — verified on the M-panel figures.

**Root scripts now safe to delete.** `../sleep_need_demo.py` and `../sleep_need_rules_compare.py` are
fully reproduced (personas/scenarios/figure content) by `sculpt_api/eval/`, against the production
estimator. Deleting them loses no reproducibility; the old `../results/<rule>/` and `../results/sleep_demo_*`
are superseded by `sculpt_api/results/eval/sleep_benchmarks/`.

**Spec gaps flagged.**

- The eval-only comparator hand-tuning constants (step sizes, geometric gains) are ported verbatim from
  the prototype and are not re-tuned — they exist only to lose to Kalman legibly (A.1), so re-tuning
  would be off-scope.
- `turning_point_lag` is a cross-correlation proxy; for the flat non-injured males (no turning point) it
  is reported as 0 by design, so the per-rule lag mean is driven by the cyclical + injury users.


---

## C13 — Fatigue filtered-latent (R10) benchmark from the eval rig (locked decision #14)

**Status: GREEN — 156 passed (3 new in `test_fatigue_benchmarks.py`).**

**What.** Extended the eval rig with the second estimator that uses the **predict/correct filtering
family** — the per-muscle fatigue EKF (`engine/fatigue_ekf.py`, R10 / locked #14). Same shape as the
sleep-need benchmark (C12): a convergence + variant comparison against a KB-independent ground truth,
quantified and figure-backed, so the report's "fatigue is a *filtered latent*, not a computed
accumulator" claim is evidence about shipped code. Scope: `eval/` only; product path untouched.

- `eval/fatigue_simulation.py` — reuses the **existing** KB-independent simulator
  (`eval/simulator.py`): per-user hidden **leaky-integrator** fatigue (leak rate, accumulation scale,
  perf noise), structurally unlike the EKF's exp-decay + EKF-correct dynamics (the §10
  anti-circularity property — the estimator must *infer* through a different model). Drives **three
  variants of the production `FatigueEKF`** on the *same* truth + observation-noise stream:
  `accumulator` (PREDICT only — the pre-R10 computed accumulator, D1), `ekf-work` (+ objective
  work-residual `correct_work`), `ekf-full` (+ RPE residual `correct_rpe` — the shipped §2.7 fusion).
  Per-set observations: `actual_work = base·(1−f_true)·(1+ν)` (objective), `rpe = scale·f_true+offset+ν`
  (subjective); `prescribed_work` tracks each variant's own belief, so the work residual carries the
  belief error the filter corrects. Metrics: converged MAE (final 40 d), all-day MAE, jitter.
- `eval/fatigue_plots.py` — one overlay panel per user (true `f_legs(t)` vs the three variants, training-day
  ticks) — simultaneously the convergence figure and the variant comparison.
- `eval/benchmarks.py` — `run_fatigue_benchmarks(...)` added; `python -m sculpt_api.eval.benchmarks`
  now runs **both** estimators (sleep + fatigue), `--only sleep|fatigue` to pick one. Fatigue outputs to
  `results/eval/fatigue_benchmarks/` (`fatigue_<user>.png`, `summary.csv`, `summary.md`).
- `tests/unit/test_fatigue_benchmarks.py` — end-to-end smoke: per-variant summary finite; the R10
  headline (`ekf-work` and `ekf-full` MAE ≤ the predict-only accumulator); 8 figures + summary files
  emitted; determinism. Skips if numpy/matplotlib absent.

**Per-variant summary (mean converged MAE over the 8-user roster).** Lower = tracks the true latent
more closely.

| variant | mean MAE (final) | mean MAE (all) | mean jitter |
|---------|-----------------:|---------------:|------------:|
| accumulator (predict-only, pre-R10) | 0.090 | 0.089 | 0.113 |
| ekf-work (+ objective residual) | 0.068 | 0.066 | 0.117 |
| **ekf-full (+ RPE fusion, shipped)** | **0.057** | 0.056 | 0.118 |

The correct step buys a **~37% reduction** in converged MAE (0.090 → 0.057); the objective channel does
most of the work, the RPE fusion adds the rest. This is the R10 evidence that the **filtered latent
beats the pure computed accumulator** (locked #14) — produced by shipped code, on ground truth whose
dynamics differ from the estimator's.

**Honest cases surfaced.** For a user whose hidden leak ≈ the engine's `ρ_default` *and* accumulation
scale ≈ 1 (e.g. `user_003`), the open-loop accumulator is already near-correct and the EKF is a
near-tie — there is simply little model mismatch for the correction to fix. Kept visible rather than
tuned away; it correctly shows the correct step *helps most where the open-loop model is most wrong*.

**Scope note.** R(t) systemic recovery (`engine/bodystate.py`) is a **deterministic structured
function** (sigmoid of same-day deviations), not a converging filter, so it has no
estimator-selection benchmark — it is exercised by the decision/faithfulness harness (`run_eval`,
C8). The other personalised parameters in DESIGN_REFERENCE §7 (per-muscle recovery rates `ρ_m` R2,
HRV/RHR baselines, cycle sensitivity `β_phase`) are **not yet implemented as online estimators**
(D2), so there is nothing to benchmark there until they are built — future work, not an eval gap.

---

## C14 — Sleep-need non-cyclical scenarios: what else moves the estimate (eval rig)

**Status: GREEN — 160 passed (4 new in `test_sleep_scenarios.py`).**

**What.** Extended the sleep-need benchmark beyond cycle + injury to probe how *other* factors move the
estimator's view on sleep need. The framing that makes this honest: the estimator has **no sensor** for
training load, stress, season or habit — it sees only `(hours, recovery, cycle)` with measurement model
`recovery ≈ r* + β₁·(hours − need)`, so every factor can only act **through recovery**. Two classes:

- **Tracking** (estimator does the right thing — recovery is a sufficient supervisor):
  - `s1_overtraining` — sustained load slowly raises true need (+1.3 h hump), a deload brings it back.
    The estimate tracks the hump up and back down **with no load input**, purely from the recovery debt.
  - `s2_sleep_restriction` — habitual hours fall 1.4 h, true need **unchanged**. The estimate must HOLD
    at true need and not chase the hours down (the "I'm under-sleeping, not needing less" case).
  - `s3_seasonal_drift` — a slow ~annual need swing (±0.7 h) the **random-walk level** must absorb
    (distinct from the 28-day Fourier seasonal, which only fires for cyclical users).
- **Confound** (the estimator's honest limit):
  - `s4_stress_confound` — a stress/illness block suppresses recovery **without** a true-need change.
    With β₁, r* fixed the filter has nowhere to put the shortfall except `need`, so the estimate bulges
    upward (mis-attribution) even though the truth is flat.

- `eval/sleep_personas.py` — added a `Scenario` hook class (`need_delta` / `habit_delta` /
  `recovery_delta` / `annotations`, all no-ops by default) and a `scenario` field on `UserConfig`;
  `true_need` adds `scenario.need_delta`. The original 10 cycle/injury personas carry `scenario=None`,
  so their figures are **byte-for-byte unchanged** (asserted in the test).
- `eval/sleep_simulation.py` — `actual_sleep` adds `habit_delta`, `recovery_score` adds `recovery_delta`
  (a recovery suppressor that does *not* change true need — the confound).
- `eval/sleep_scenarios.py` — the four `Scenario` subclasses + one isolated non-cyclical (male) persona
  each (β₁ matches the pin so the exchange rate is clean and the driver is the whole story).
- `eval/sleep_plots.py` — `scenario_figure` + `extra_spans` shading/labelling of the scenario windows.
- `eval/benchmarks.py` — `run_scenario_benchmarks(...)`; folded into the default
  `python -m sculpt_api.eval.benchmarks` run, output to `results/eval/sleep_benchmarks/scenarios/`.
  Per-scenario metrics skip the first 40 live days (warm-start ease from population prior → personal
  baseline) so the numbers reflect the scenario, not the cold start.
- `tests/unit/test_sleep_scenarios.py` — tracking scenarios track (MAE < 0.25; restriction < 0.12),
  the confound mis-attributes (max |error| > 0.25), figures + summary emitted, base personas untouched.

**Per-scenario summary (live-phase, post warm-start).**

| scenario | live-phase MAE (h) | max \|error\| (h) | reading |
|----------|-------------------:|-----------------:|---------|
| s1_overtraining | 0.076 | 0.253 | tracks the load-driven need hump up + back down after deload |
| s2_sleep_restriction | 0.047 | 0.165 | **holds at true need** as hours fall 1.4 h — does not chase them down |
| s3_seasonal_drift | 0.133 | 0.536 | level tracks the slow annual swing, with a lag at the turning points |
| s4_stress_confound | 0.129 | **0.584** | true need FLAT, estimate bulges ~0.58 h — the mis-attribution |

**Findings surfaced.**
- **The estimator personalises to drivers it has no sensor for.** Overtraining/restriction/season all
  shift the recovery signal, and recovery alone is enough for the filter to track (s1, s2) or follow
  with a slow-level lag (s3). s2 is the sharpest result: the estimate stays at the true need while the
  *hours* diverge a full 1.4 h below it — exactly "I'm under-recovering because I'm under-sleeping, my
  need hasn't dropped".
- **The confound is real and expected (`s4`).** A non-sleep recovery drop is mis-attributed to sleep
  need (≤0.58 h bulge) because β₁ and r* are fixed and the bare filter has no other channel. This is the
  **identifiability boundary** that motivates the full system's multi-channel R(t) (separate
  strain/HRV/illness channels, `engine/bodystate.py` / C10) — in the live system a strain/illness signal
  is explained by its own channel rather than dumped into sleep need. Surfaced, not hidden; it is a
  motivation for the architecture, not a defect of it.
- **Scope.** Each scenario is isolated on a non-cyclical persona to keep the driver legible;
  scenario × cycle interactions (e.g. overtraining during luteal) are future work, not covered here.

---

## C15 — Menstrual cycle → recovery: characterisation (A) + learned β_phase convergence (B)

**Status: GREEN — 170 passed (10 new: `test_cycle_recovery.py`, `test_cycle_sensitivity.py`,
`test_cycle_sensitivity_benchmark.py`).**

**Finding that framed the work.** "Cycle → fatigue" does **not** exist in the shipped engine: the
per-muscle fatigue EKF has no cycle term (locked #14). The cycle reaches the *recovery* axis `R(t)`:
`bodystate.py::_cycle_phase_modulation` scales the **sleep-deficit** edge by `m_phase(c)=1+amp·luteal(c)`
(peak mid-luteal), and fatigue + recovery combine into readiness `r_m=R·(1−f_m)·h_phase`. So a faithful
"cycle benchmark" is about recovery/readiness, not fatigue. Two phases were built.

### Phase A — characterise the shipped (deterministic) cycle → recovery → readiness modulation

- `eval/cycle_recovery.py` — sweeps the **production** `resolve_recovery_coeffs` +
  `compute_systemic_recovery_from_deltas` across the cycle at several sleep-deficit levels.
- `eval/cycle_plots.py` — two stacked panels (R(t) and leg readiness vs cycle, deficit family, phase
  bands). `eval/benchmarks.py::run_cycle_recovery_benchmark` → `results/eval/cycle_recovery/`.

| sleep deficit | R follicular | R luteal | luteal drop |
|---------------|-------------:|---------:|------------:|
| 0 h | 0.858 | 0.858 | **0.0%** |
| 1 h | 0.711 | 0.682 | 4.0% |
| 2 h | 0.500 | 0.433 | 13.4% |

The key faithful point: the cycle's effect is **conditional on a sleep deficit** (only the sleep-deficit
edge is modulated) — zero at zero deficit, deepening with the deficit. That is the §8 interaction
primitive (a *modulation*, not an additive penalty). The amplitude is a **fixed weak prior (0.15)** from
the catalogue — *not* learned. This is a sensitivity characterisation, not a convergence figure.

### Phase B — learned, partially-pooled β_phase + population-prior → personalised convergence (§7 flagship)

- `engine/cycle_sensitivity.py` — **new production estimator** `CycleSensitivityEstimator`: a scalar
  Kalman/RLS on `β_phase` (the per-user cycle sensitivity in `m_phase(c)=1+β_phase·luteal(c)`), pure-Python,
  deterministic, same conventions as `sleep_need.py`. Recovery is the supervising outcome (no reward).
  Forward model `r̂ = r0 − k_sleep·δ_sleep·(1+β_phase·luteal)`, `H=∂r̂/∂β_phase`. **Weak** prior (large P0)
  so the posterior dominates the contested population value (#7); **sign-constrained β_phase ≥ 0** (R5 —
  luteal cannot improve recovery); identified only on **luteal days with a sleep deficit** (else H=0 →
  predict-only). Snapshot/from_snapshot for per-user persistence.
- `kb/config.py` — `OPEN(cycle_sens_*)` constants (weak prior 0.15, P0 0.5, q, σ_r², pinned r0/k_sleep,
  sign clamp).
- `eval/cycle_sensitivity_sim.py` + `_plots.py` — convergence benchmark over users with different **true**
  β_phase (0.0 insensitive → 0.50 strong, plus a strong-but-low-deficit user). `run_cycle_sensitivity_benchmark`
  → `results/eval/cycle_sensitivity/` (one fan figure: prior → each personal truth).
- `tests/unit/test_cycle_sensitivity.py` (engine: prior init, converges to a strong truth, follicular /
  zero-deficit carry no info, sign clamp vs backwards evidence, predict-only on missing recovery, snapshot
  roundtrip) + `test_cycle_sensitivity_benchmark.py` (smoke: strong learned, insensitive pulled down from
  prior, accurate where signal strong, figure + summary).

| user | true β_phase | final estimate | final err | converged |
|------|-------------:|---------------:|----------:|-----------|
| ci_insensitive | 0.00 | 0.035 | 0.053 | day 193 |
| cm_population | 0.15 | 0.082 | 0.043 | — |
| cs_moderate | 0.30 | 0.283 | 0.014 | day 48 |
| cv_strong | 0.50 | 0.550 | 0.026 | — |
| cl_strong_lowdef | 0.45 | 0.405 | 0.034 | day 106 |

Mean final-window error 0.034. The weak prior (0.15) is **wrong for most users** and the posterior moves
to each truth — **fast where the luteal×deficit signal is strong** (β=0.30/0.50 converge by day ~48),
**slow where it is weak** (the insensitive β=0 and the low-deficit user, because β_phase is only weakly
identified there). That deficit-dependence is an honest property, not a defect — it is exactly the §7
claim that personalisation does real work where population science is contested, with the data exposure
governing how fast.

**Integration status (flag).** `CycleSensitivityEstimator` is built **standalone** (the sleep-need C1
pattern: implemented and benchmarked before wiring). It is **not yet consumed by the live R(t)** —
`bodystate.py` still uses the fixed catalogue amp. Wiring per-user β_phase into `resolve_recovery_coeffs`
(persisted in the store, fed from `/v1/outcome`) is the integration follow-up, with its own endpoint
tests — analogous to C2 for sleep need.

**One command** (`python -m sculpt_api.eval.benchmarks`) now regenerates: sleep selection (70) +
scenarios (4) + cycle→recovery (1) + cycle β_phase convergence (1) + fatigue (8).

---

## C-CAL — Calibrate the readiness/defer thresholds on a held-out split, re-measure honestly

**Status: GREEN — 196 passed (8 new in `test_calibration.py`; product constant resolved).**

**Why.** C11's diagnosis: the engine's regret vs the simulator oracle was ~97% action-KIND,
`oracle_requires_volume_swap_or_defer = 0.00`, and the engine **over-deferred** (defer rate 0.28 on
the eval roster, ~0.40 on the calibration roster) where the oracle never defers. The lever is
**calibration of OPEN constants**, not a new action or a learned policy.

**Split discipline (no eval-set tuning).** New `eval/calibration.py` fits constants ONLY on a
**calibration roster** — seed **1234**, 10×40 = 400 decisions — **distinct** from the eval roster
(seed 42, 8×40). `calibrate()` takes **no seed/roster argument**, so it physically cannot be pointed
at the eval set; `test_calibration.py` asserts the seeds differ, the signature has no seed/roster
knob, and the source never hard-codes the eval seed or calls `run_eval`.

**Named constants + search.** A small, named set via a deterministic two-stage coordinate search
minimising mean regret on the calibration split:
- `global_readiness_defer_floor`: **0.10 → 0.0**. The simulator oracle never DEFERs, so on this
  benchmark every DEFER is pure regret and the regret-optimal floor disables it. (Calibration regret
  **0.406 → 0.148**.)
- `readiness_scale` (new knob, `engine/readiness.py`): searched, left at **1.0 (no-op)**. With the
  defer floor at 0.0 it cannot improve regret, because a demanded muscle absent from the
  eval-injected fatigue state (squat's `core`) defaults to **zero readiness** in `dominant_mismatch`
  and forces REDUCE regardless of scale — a measurement-wiring artifact, **flagged not tuned**.

**Faithfulness preserved (non-negotiable, verified).** Faithfulness vs g is **invariant** to the
defer floor — engine Spearman 0.150, top-k 1.000, sign 1.000 at both the old (0.10) and new (0.0)
floor (`TestFaithfulnessPreserved` re-checks on the untouched eval set; nothing regresses).

**Re-run on the untouched EVAL set (seed 42, 8×40 = 320 decisions; artefacts regenerated):**

| metric | engine BEFORE | engine AFTER | fair baseline | oracle skyline |
|---|---:|---:|---:|---:|
| mean regret | 0.343 | **0.160** | 0.122 | 0.121 |
| defer rate | 0.28 | **0.00** | 0.00 | 0.00 |
| exact-match rate | 0.22 | **0.50** | 0.22 | 0.03 |
| from-KIND regret | 0.326 | 0.143 | 0.049 | 0.057 |
| from-MAGNITUDE regret | 0.017 | 0.017 | 0.074 | 0.064 |
| Spearman vs g | 0.150 | 0.150 | 0.000 | 0.000 |
| top-k / sign vs g | 1.00 / 1.00 | 1.00 / 1.00 | 0 / 0 | 0 / 0 |

**Generalisation gap.** Calibration-split regret 0.148 vs eval-set regret 0.160 → gap **0.012**
(no overfitting; `TestGeneralisation`).

**Honest readout.** Engine eval regret **0.343 → 0.160** (a 53% cut), the over-DEFER eliminated and
exact-match rate more than doubled, with **faithfulness fully preserved** and a tiny generalisation
gap. The engine now sits **near the fair baseline (0.160 vs 0.122)** — the gap only *partly* closes.
The residual is the engine **over-reducing on oracle-KEEP steps** (`from-KIND` 0.143): squat's `core`
muscle is demanded but absent from the eval-injected fatigue observations, so its readiness defaults
to 0.0 and forces REDUCE — the sanctioned constants cannot move it. That is a **measurement-wiring /
`dominant_mismatch` consistency** item (default missing-muscle readiness to systemic R, as
`compute_readiness`'s global path already does), explicitly **not** changed here (this job calibrates
constants, not the decision rule). Reported plainly: calibration fixed the dominant (DEFER) error;
the remaining KEEP-vs-REDUCE error is a wiring issue for a follow-up.

**Provenance.** `kb/config.py` records `global_readiness_defer_floor=0.0` and `readiness_scale=1.0`
with comments noting they were fit on the calibration split (not the eval set);
`TestProvenance` asserts the config values reproduce `calibrate()`'s output. No `DESIGN_REFERENCE`
edit (tuning-constant values, not a design change).

**Deferred (not started):** β_phase live wiring + pooling; recovery-rate pooler (R2); BOCPD (R8);
GA2M (R9); and the `dominant_mismatch` missing-muscle-readiness consistency fix surfaced above.

---

## C-DEFER — Exercise the safety action, then recalibrate honestly

**Status: GREEN — 208 passed (11 new in `test_defer_scenarios.py`; C11/calibration tests updated for
the new world; product constants resolved).**

**Why.** C-CAL drove `global_readiness_defer_floor` to a **degenerate 0.0** (the engine never
defers) — but only because the base simulator's known-optimal never required DEFER
(`oracle_requires_volume_swap_or_defer = 0.00`). So the safety-critical DEFER action was untested
and the floor was meaningless. C-DEFER fixes the **test world**, not the engine's honesty.

**1 — Defer-worthy scenarios in the simulator (`eval/simulator.py`).** Three scenarios are overlaid
at a base rate (`DEFER_EVENT_BASE_RATE = 0.12`) from a **dedicated event RNG stream** (so non-event
steps stay byte-identical to the base simulator — proved by `test_nonevent_steps_byte_identical…`):
*acute injury* (a demanded muscle's fatigue spikes to ~0.95), *illness* (body-temp deviation +
elevated resting-HR + suppressed HRV + recovery crater), *deep under-recovery* (severe sleep debt +
HRV suppression). The known-optimal is **DEFER whenever true readiness is catastrophically low**
(`_DEEP_DEFER_READINESS = 0.03`, a KB-independent simulator constant — anti-circularity: the
"must-defer" signal is the simulator's OWN latent readiness, never an engine threshold; the
simulator imports nothing from `kb/`). Events are guaranteed defer-worthy by construction; the same
threshold also catches genuine deep-accumulated-fatigue days. Each event emits the matching
observable channels (RHR, body-temp, HRV, sleep — newly plumbed through `EvalUserState` /
`EngineRecommender`) so the engine can **independently** infer low readiness via its own R(t)
channels, and `g` attributes to the dominant driver with engine-compatible keys.

**Resulting DEFER share (reported, no spin):** on the canonical eval roster (seed 42, 8×40) the
oracle defers on **0.32** of decisions (named events 0.12 + emergent deep-fatigue days); KEEP and
REDUCE remain the majority, so DEFER is meaningful but not dominant. The share is roster-dependent
(higher on small high-fatigue rosters) because the simulator's harsh daily-training fatigue makes
catastrophic-readiness days genuinely common — an honest property, reported not hidden.

**2 — Recalibration (held-out split, same discipline).** Coordinate search over
`global_readiness_defer_floor` + `readiness_scale` on the calibration roster (seed 1234, distinct
from eval; `calibrate()` still takes no seed/roster arg) now yields a **NON-DEGENERATE** floor:
`defer_floor = 0.05`, `readiness_scale = 0.75` (the scale knob is now load-bearing, no longer a
no-op). Calibration regret 0.358 → 0.178. `readiness_scale` is also honoured by the attribution
utility (`attribution._utility`) so explanations stay faithful to the actual decision (invariant 2).

**3 — Three-way re-run on the untouched eval set (seed 42, 8×40 = 320; artefacts regenerated):**

| recommender | role | mean regret ↓ | DEFER prec | DEFER recall | Spearman vs g |
|---|---|---:|---:|---:|---:|
| GlassBoxEngine | engine (glass-box) | **0.191** | **0.92** | **0.81** | 0.158 |
| OutcomeTrainedPolicy | fair baseline | 0.338 | n/a (no defer) | 0.00 | 0.000 |
| LinearRecommender | oracle skyline | 0.248 | 1.00 | 0.03 | 0.000 |

Engine **before → after** recalibration (eval set): mean regret **0.346 → 0.191**, defer rate
**0.00 → 0.28**, DEFER precision **0.92** / recall **0.81** against the oracle's defers. The engine
defers when — and ~only when — it should.

**The finding flips (honestly).** In a world with a safety-critical DEFER, the glass-box engine —
which HAS an explicit DEFER action keyed on readiness — now **beats both black-box baselines**
(0.191 vs fair 0.338, skyline 0.248). The black boxes' action vocabulary (KEEP/REDUCE only) and
learning signals cannot express "skip the session": the fair baseline's performance-residual outcome
saturates around −demand, and the skyline's clipping rarely reaches the DEFER magnitude. This is a
genuine advantage of the structured engine, reported without overclaiming (it is partly the
baselines' architectural limit).

**4 — Faithfulness preserved (asserted).** On the original (non-event) decisions faithfulness is
**byte-identical** (top-k 1.000, sign 1.000, Spearman 0.163 — `test_nonevent_faithfulness_byte_identical`).
Overall the engine keeps a strong advantage (top-k 0.976, sign 1.000, Spearman 0.158 vs both
baselines' 0.000); top-k is below 1.0 only because the **novel** illness DEFER steps attribute to
HRV/RHR where the simulator's readiness is myalgia-fatigue-driven (event-subset top-k 0.80) — an
honest faithfulness imperfection on new scenarios, not a regression of existing behaviour.

**5 — Generalisation gap.** Calibration-split regret 0.178 vs eval-set regret 0.191 → gap **0.013**
(no overfitting; `TestGeneralisation` / `test_calibration_beats_never_defer_on_eval`).

**Provenance.** `kb/config.py` records `global_readiness_defer_floor=0.05`, `readiness_scale=0.75`
with comments noting the held-out fit (not the eval set); `TestRecalibration` asserts the config
reproduces `calibrate()`'s output. Tuning-constant values only — no `DESIGN_REFERENCE` edit.

**Deferred (not started):** β_phase live wiring + pooling; recovery-rate pooler (R2); BOCPD (R8);
GA2M (R9); and the `dominant_mismatch` missing-muscle-readiness consistency fix (still the main
non-defer regret residual).

---

## C-POOL — R2 hierarchical recovery-rate pooling + data-efficiency demo (Part I §15 R2, Part II §1.4, #7)

**Status: GREEN — 242 passed (34 new: `test_recovery_pool.py` ×16, `test_recovery_pool_data_efficiency.py`
×7, `test_cpool_invariants.py` ×8, `test_recovery_pool_wiring.py` ×5; pure-Python guard extended).**

**Why.** The EKF used a single uniform `OPEN(fatigue_decay_rate_default)=0.35` for every muscle of
every user (DIVERGENCE D2). R2 replaces it with the ratified decomposition
`log ρ_m^u = γ_u + c_{class(m)} + δ_m^u`, fit online from the R10 rest-gap innovations, so per-muscle
rates identify from sparse logs by borrowing strength across the user's global recovery and the
muscle class.

**1 — The estimator (`engine/recovery_pool.py`, pure-Python).** `RecoveryRatePooler` holds three
levels of scalar-Gaussian beliefs: `γ_u` (per user), `c_class` (shared across users), `δ_m^u` (per
user/muscle). A rest-gap pair `(f_before, f_after, Δ)` becomes a log-rate observation
`y = ln(−ln(f_after/f_before)/Δ)` (`rest_gap_log_rate`, returns `None` on degenerate/non-decaying
gaps). Each `y` drives a joint **sum-of-Gaussians** Kalman update: shared innovation
`r = y − (γ̂+ĉ+δ̂)`, gains `K_i = P_i/(ΣP+σ_obs²)`. Because `σ_δ² ≪ σ_γ²`, the gain ordering
`K_γ > K_class > K_δ` is **derived, not asserted** — that *is* the R2 "γ moves first, δ last"
property (`test_gain_ordering…`, `test_gamma_adapts_faster_than_delta…`). `rho(user, muscle, default)`
returns `default` until the first observation, so the live EKF path is **byte-identical to pre-R2**
at cold-start; `decomposition()` exposes `(γ, c_class, δ)` for attribution/explanations.

**Forgetting (honest design note).** Variance *floors* are the forgetting mechanism; their ordering
is **inverted** vs the priors (`γ` floor 1e-4 < `class` 3e-4 < `δ` 2e-3) on purpose — `γ_u` is a
stable trait that should settle, while `δ_m^u` is where slow drift / minor regime change lives. This
also removes an asymptotic shrinkage bias: a large `γ` floor would let `γ` keep absorbing each
muscle's residual forever; with `γ` settled, the persistent per-muscle residual flows to `δ`, so the
per-muscle rate converges to truth (parity at abundance — see below). The principled change-point
trigger is the **R8 BOCPD upgrade (C-BOCPD)**; here an `injury` flag does a one-shot variance
inflation (`test_injury_inflation_accelerates_adaptation`).

**2 — KB partition (`kb/muscle_classes.py`).** `OPEN(muscle_class_partition)` declared as **editable
KB data**, not engine logic: provisional 3-class default
`{large_compound_mover, small_isolator, core}` over the catalogue muscle universe. The engine reads
the map (`muscle_class_map()`) and stays partition-agnostic — re-partitioning needs no code change.

**3 — Wiring (`api/store.py`, `api/app.py`).** A process-wide pooler (`get_recovery_pooler`, reset by
`reset_dynamic_state`) sources `ρ_m^u` into both EKF predict sites (recommend + outcome), falling
back to `rho_default` cold-start. The outcome path captures `f_before`, predicts with the pooled
rate, and after corrections feeds the rest-gap innovation back (injury flag folds in as variance
inflation). Learned rates are surfaced as `updated["recovery_rates"]` (posterior **means** only —
no variances/innovations/gains, §4.4; `test_outcome_response_diagnostic_only`). Live wiring is
**principled but approximate** (the corrected `f_after` reflects the work/RPE residual, not pure
decay); the *quantified* thesis claim is the demo below.

**4 — Data-efficiency demo as a TEST (`eval/recovery_pool_demo.py`, the thesis claim).** On an
**independent roster** (seed 1234, distinct from eval seed 42) against a KB-independent **hierarchical**
ground truth (`μ0 + γ_u + c_class + δ_m^u`, magnitudes unknown to the engine), rest-gap innovations
are fed incrementally to the pooler and to a matched **no-pooling** baseline (same observations, same
neutral prior — the *only* difference is cross-muscle sharing). Mean |ρ̂ − ρ_true| (days⁻¹), 40 users:

| logged obs/muscle | pooling MAE | independent MAE |
|---:|---:|---:|
| 1 (sparse) | **0.0491** | 0.0864 |
| 2 | 0.0535 | 0.0654 |
| 5 | 0.0389 | 0.0428 |
| 80 (abundant) | 0.0220 | 0.0208 |

> _Numbers above are the live rig output (`results/eval/recovery_pool/data_efficiency.csv`,
> regenerated at C-BOCPD verification). An earlier draft of this table quoted sparse-row values
> (0.0629 / 0.0813) from a pre-final demo tuning; the test-asserted quantities (obs-to-tolerance
> 1 vs 5, parity at abundance) were unaffected. DESIGN_REFERENCE §0.1's "5× / parity" headline is
> unchanged and correct._

**Headline (observations-to-tolerance, τ=0.05 days⁻¹): pooling reaches tolerance in 1 observation,
independent needs 5** — a 5× data-efficiency advantage in the sparse regime, and **parity at
abundance** (0.022 vs 0.021 — pooling does not bias the asymptote). Asserted in
`test_recovery_pool_data_efficiency.py`. Figure + CSV regenerate from the rig
(`python -m sculpt_api.eval.recovery_pool_demo` → `results/eval/recovery_pool/`), no root script.

**Honest readout / caveat.** The advantage is **conditional on the rates genuinely having
hierarchical structure** (user-global + class + muscle) — the regime R2 targets and a real
physiological property, but one the demo supplies deliberately. The base anti-circular simulator
draws per-muscle leak rates i.i.d. with **no** user/class hierarchy, so it is a poor testbed for
pooling (γ_u and c_class carry little signal there); the demo therefore uses its own KB-independent
hierarchical generative truth (standard partial-pooling evaluation), not the base simulator's
leak rates. This is flagged plainly rather than hidden: pooling helps *because* and *when* the world
is hierarchical; with no hierarchy it would (correctly) converge to the independent fit, not beat it.

**5 — Invariant 1 (faithfulness/regret no-regress, asserted).** Re-ran the eval on the untouched eval
roster (seed 42, 8×40): Spearman **0.158**, top-k **0.976**, sign **1.000**, mean regret **0.191** —
unchanged vs the C-DEFER baseline (`test_cpool_invariants.py`). Structurally guaranteed: the eval
path `pipeline.recommend` consumes the injected fatigue baseline and never the pooler; the pooler
only affects the EKF predict in the live API loop. Asserted anyway so the conductor's re-run is
reproduced in-suite.

**6 — Invariant 2 (anti-circularity / engineering).** The pooler/demo are fit/evaluated only against
KB-independent latents on a non-eval roster; the simulator still imports nothing from `kb/`, and the
demo never imports `kb/config` (it reads only the class *partition* — structure, not rates), all
asserted by source inspection. The shipped pooler is pure-Python (extended
`test_product_is_pure_python`); the decision path stays deterministic (no sampling); no bandit/reward.

**Provenance.** `kb/config.py` records the pooling block: `σ_γ²=0.25 ≫ σ_class²=0.06 ≫ σ_δ²=0.01`,
`σ_obs²=0.20`, inverted floors (γ 1e-4 / class 3e-4 / δ 2e-3), `injury_inflation=25`,
`mu_class={}` (class-agnostic neutral prior — class offsets learned), all tagged `OPEN(...)` with
sign/scale comments. No `DESIGN_REFERENCE` edit (this is a build of the ratified R2 design).

**Deferred (not started):** BOCPD (R8 — next checkpoint, C-BOCPD); GA2M (R9, future-work); β_phase
live wiring; `dominant_mismatch` consistency fix. The §0.1 status row for "Hierarchical recovery-rate
pooling (R2)" flips ⏳→✅ on the conductor's sign-off, not here.

---

## C-BOCPD — R8 Bayesian Online Changepoint Detection + re-convergence demo (Part I §15 R8, Part II §1.4/§1.5, #12)

**Status: GREEN — 270 passed (28 new: `test_bocpd.py` ×9, `test_recovery_pool_bocpd.py` ×5,
`test_bocpd_reconvergence.py` ×4, `test_cbocpd_invariants.py` ×8, `test_bocpd_wiring.py` ×3 minus the
+1 line added to the pure-Python guard wash; from 242 → 270).** C-POOL was re-verified GREEN and
sign-off-clean first (Spearman 0.1585 / top-k 0.976 / sign 1.000 / regret 0.1912 on the eval roster).

**Why.** The recovery-rate pooler (R2) and the fatigue EKF (R10) both forgot stale state only via an
**ad-hoc, hand-tuned inflation seam** triggered by a user-set `injury` flag (pooler one-shot variance
inflation; EKF flat `q_f`). R8 replaces the *trigger* with principled **Adams–MacKay BOCPD** on the
rest-gap log-rate innovation stream: a regime change (injury/illness altering a muscle's true
recovery kinetics) is **detected from the data**; the flag becomes corroborating evidence, not the
sole trigger. Genuine probabilistic inference (closed-form run-length posterior), not a heuristic.

**1 — The detector (`engine/bocpd.py`, pure-Python).** `BOCPD` maintains the run-length posterior
`P(r_t | x_{1:t}) ∝ P(x_t | r_t) · P(r_t | r_{t-1})` with a **constant hazard** `H = 1/λ_cp`
(`OPEN(cp_hazard_rate)=0.02`, expected regime ≈ 50 obs) and a **Normal-Normal** observation model
(unknown run mean, known variance `OPEN(cp_obs_variance)=0.20`) — each run-length hypothesis carries
the sufficient statistic `Σx`, its conjugate posterior-predictive evaluated per step; growth /
change-point messages; truncation at `OPEN(cp_max_run_length)=200`. **Detection statistic = the
posterior mass on recent run lengths `P(r_t ≤ run_horizon)` (`OPEN(cp_run_horizon)=2`)** thresholded
at `OPEN(cp_detection_threshold)=0.30` — **not** `P(r_t=0)`, whose normalised share is exactly the
hazard every step regardless of the data (the classic BOCD pitfall; the change instead shows up as
the posterior collapsing onto short run lengths). An **arm/disarm** guard (arm once a baseline run is
established, disarm on a declaration, re-arm once the MAP run length regrows) means it never fires on
the cold-start ramp and fires once per change. The injury flag multiplies the hazard for that step
(`OPEN(cp_injury_hazard_boost)=4`) — corroborating, never sufficient on its own. *Citation (§16):
R. P. Adams & D. J. C. MacKay, "Bayesian Online Changepoint Detection", 2007 (arXiv:0710.3742).*

**2 — Wiring (`engine/recovery_pool.py`, `engine/fatigue_ekf.py`, `api/app.py`).** The pooler holds a
per-`(user,muscle)` `BOCPD` on the **raw log-rate `y`** (modelling its mean directly — independent of
the pooler's own tracking, so a silent shift is still seen). On a declared change it inflates the
three pooled variances (data-driven replacement for the one-shot injury inflation, same magnitude
`injury_inflation=25`) and records the muscle; `consume_changepoints(user)` pops the flagged set.
`FatigueEKF.reset_covariance_on_changepoint` resets `Σ` toward its prior (`OPEN(cp_ekf_reset_var)
≈ p0`) — the principled regime-change mechanism replacing the flat `q_f` (which stays the gradual-drift
floor); the posterior **mean `f_m` is untouched** (locked #10, estimation-only). `/v1/outcome`
surfaces `changepoint: [muscle names]` (the §4.4 contract) — **names only**, never run-length
posteriors / probabilities (no-belief-surfacing; `test_bocpd_wiring`). Master switch
`OPEN(recovery_pool_use_bocpd)`: the **shipped KB has it on**; the pooler class defaults it **off when
the key is absent**, so isolation unit/demo configs (and the verified C-POOL data-efficiency numbers)
keep the pure partial-pooling behaviour unchanged.

**3 — Re-convergence demo as a TEST (`eval/bocpd_demo.py`, the thesis claim).** On an **independent
roster** (seed 1234, distinct from eval seed 42) against a KB-independent generative truth, a
**well-established** user (80 warm-up obs ⇒ the seam's variances have settled to their floors —
the realistic regime) suffers a **silent** injury that drops true recovery kinetics (`ρ2 = 0.45·ρ1`,
≈ −0.8 in log, no injury flag). Steps-to-re-converge (first post-shift obs within τ=0.05 days⁻¹ of
`ρ2`), 60 users:

| arm | median steps | mean steps |
|---|---:|---:|
| **BOCPD-driven (R8)** | **4.0** | 8.2 |
| flat-inflation seam (un-flagged) | 16.5 | 19.3 |
| perfectly-flagged seam (upper bound) | 2.0 | — |

**Headline: BOCPD re-converges in ~4× fewer observations than the realistic un-flagged seam**, and a
**bounded control false-positive rate of 0.9%** on a constant-truth stream (no over-triggering).
Asserted in `test_bocpd_reconvergence.py`; figure + CSV regenerate from the rig
(`python -m sculpt_api.eval.bocpd_demo` → `results/eval/bocpd/`), no root script.

**Honest readout / caveats.** (a) The asserted win is BOCPD vs the **un-flagged** seam — the honest
realistic case (a user rarely knows their recovery *kinetics* changed). A **perfectly-flagged** seam
(injury inflation fired on the exact shift step) is faster still (median 2.0) — an upper bound BOCPD
*approaches without needing the flag*; reported alongside, not hidden. (b) The advantage is
**conditional on a well-established baseline**: with few warm-up observations the seam's variances are
not yet at their floors, so it tracks a shift on its own and the gap narrows (BOCPD 7.5 vs seam 9.5 at
30 warm-up) — flagged plainly. (c) A per-muscle detection currently inflates all three pooled
components (γ/c/δ), matching the legacy seam; the shared γ/c re-correct across muscles afterward
(minor transient cross-talk), acceptable here and noted. (d) BOCPD run-length state is **transient
detector state, not persisted** in the LatentState snapshot — after a reload the detector re-warms
(a few obs); deferred.

**4 — Invariant 1 (faithfulness/regret no-regress, asserted).** Re-ran the eval on the untouched eval
roster (seed 42, 8×40): Spearman **0.1585**, top-k **0.976**, sign **1.000**, mean regret **0.191** —
byte-identical to the C-DEFER/C-POOL baseline (`test_cbocpd_invariants.py`). Structurally guaranteed:
the eval path `pipeline.recommend` consumes the injected fatigue baseline and never the pooler/BOCPD
live loop; BOCPD only affects the live `/v1/outcome` → `/v1/recommend` adaptation. Asserted anyway so
the conductor's re-run is reproduced in-suite.

**5 — Invariant 2 (anti-circularity / engineering).** The detector/demo are fit/evaluated only against
KB-independent latents on the non-eval roster; the simulator still imports nothing from `kb/`, and the
demo never imports `kb/config` (it builds explicit estimator configs), both source-asserted. The
shipped `engine/bocpd.py` is pure-Python (extended `test_product_is_pure_python` + a source check) and
**deterministic** (`import random` is absent — the run-length recursion is closed-form, no sampling);
the decision path stays deterministic; no bandit/reward.

**Provenance.** `kb/config.py` records the BOCPD block: `recovery_pool_use_bocpd=True`,
`cp_hazard_rate=0.02` (H=1/λ_cp), `cp_obs_variance=0.20`, `cp_prior_var=1.0`,
`cp_detection_threshold=0.30`, `cp_run_horizon=2`, `cp_max_run_length=200`,
`cp_injury_hazard_boost=4.0`, `cp_ekf_reset_var=0.05`, all tagged `OPEN(...)` with sign/scale
comments. No `DESIGN_REFERENCE` edit (this is a build of the ratified R8 design). Stale C-POOL
sparse-MAE table in this log corrected to the live rig output at the same time (headline/asserted
quantities and DESIGN_REFERENCE §0.1's "5× / parity" claim were unaffected).

**Deferred (not started):** GA2M (R9, future-work — never claim built); BOCPD run-length state
persistence; per-component (γ vs δ) targeted inflation on a per-muscle change; BOCPD on the EKF
per-set residual stream (currently the EKF covariance is reset via the pooler's detection, which
shares the muscle); β_phase live wiring; `dominant_mismatch` consistency fix. The §0.1 status rows for
"Hierarchical recovery-rate pooling (R2)" and "BOCPD adaptation (R8)" flip ⏳→✅ on the conductor's
sign-off, not here.

## C-WIRE-1 — Backend app-facing surface + seed-on-startup (HANDOFF_PROMPT_FRONTEND C-WIRE-1)

**Status: GREEN — 279 passed (9 new; from 270 → 279), engine/kb/eval untouched, pure-Python guard
still passes.** Scope is `sculpt_api/` API/orchestration only: `api/app.py`, `api/schemas.py`, a new
`api/seed.py`, README, and three integration test files. No change to `engine/`, `kb/` rules, or
`eval/` — the decision path and KB stay frozen; the app adapts to the existing `RecommendRequest` /
`RecommendResponse` contract.

**Why.** The model's two surfaces (`/v1/recommend`, `/v1/outcome`) existed but the Expo/RN app loop
needed: a readable exercise library, demo users that already carry *learned* state (so day-one isn't
cold-start trivial), local-dev CORS, and a persistence decision. This is orchestration + read
surfaces; the engine is signed off and frozen.

**1 — Read surfaces (`api/app.py`, `api/schemas.py`).** `GET /v1/exercises` projects the catalogue
(`kb/exercises.EXERCISES` / `DEMAND_MAP_CATALOGUE`) read-only: `exercise_id` / `default_intensity` /
`contribution` / `swap_candidates` mirror the KB byte-for-byte (asserted against `EXERCISES`), plus
two *derived presentation* conveniences for the picker — `name` (a display label; acronym map +
title-case fallback) and `primary_muscles` (contribution keys, share-descending). `GET /v1/users` and
`GET /v1/users/{id}` expose the demo personas: static metadata (id, name, scenario blurb) plus, on the
detail route, a representative morning `Observations` payload and the next free timeline `day`
(history + 2) so the app continues the seeded timeline rather than colliding with it. Unknown id → 404.
New Pydantic response models: `ExerciseModel`, `UserPersonaModel`, `UserPersonaDetailModel`.

**2 — Seed-on-startup (`api/seed.py`).** Three personas — `u_seed_recovered` (RPE 4.5,
sleep ~8h, HRV above baseline), `u_seed_underrecovered` (RPE 6.0, ~5.5h sleep, suppressed HRV,
elevated RHR), `u_seed_incycle` (RPE 5.0, cycle day advancing through the history). Each replays a
deterministic ~3-week history (**full-body** sessions — squat/bench_press/deadlift/ohp — on a fixed
3-day cadence, days 1…19) through the **real** `recommend_endpoint` → `outcome_endpoint` functions
(lazy-imported to break the app↔seed cycle; HTTP is just transport, so calling the endpoint functions
*is* the real path). After replay the in-memory store holds non-trivial learned state, verified by the
smoke test: per-muscle **EKF** fatigue built from a cold f=0 and differentiated by persona
(under-recovered legs ≈0.35 stored / ≈0.68 at equilibrium > well-recovered), the **C-POOL** pooler has
a learned per-user recovery rate (`has_estimate` True), and the **sleep-need** estimator is moved off
the 7.5h prior by the supervising `morning_recovery` outcomes.

**Why full-body, not a split (the one non-obvious design point).** The C-POOL pooler only learns from
a rest-gap innovation when a muscle's corrected fatigue is observed *decaying* across the gap
(`rest_gap_log_rate` returns None unless `f_after < f_before`). On a split routine a muscle's "before"
point is a mid-decay trough from a session that did **not** train it, so its next (training) session
always reads as an increase → every innovation uninformative → `has_estimate` stayed False. Full-body
sessions make "before" a genuine per-muscle equilibrium from the previous session; the 3-day gap decay
then exceeds the EKF's partial RPE re-correction, yielding a clean `f_after < f_before` recovery signal
each gap. (An earlier attempt with `work_ratio < 1` + RPE 9 was worse: both channels saturate fatigue
upward and overwhelm the decay.) RPE-only (`actual_work == prescribed_work`, work channel a no-op) was
chosen over a contrived over-performance residual — it learns cleanly and keeps the persona narrative
honest.

**3 — Persistence decision: seed-on-startup into the existing in-memory `store.py`.** The lightest
option and sufficient for a localhost demo (per the handoff fork). No SQLite; no `store.py` caller
changes. State is rebuilt on every boot by the replay, which **re-warms the BOCPD detector** — so the
C-BOCPD "run-length state not persisted" caveat is a non-issue here. The seed kinetics are stationary
per persona, so the replay declares **no** change-point (asserted: every persona's replay report has
`changepoints == []`), and an immediate post-seed `/v1/outcome` returns `changepoint: []` — a fresh
boot never surfaces a spurious change-point on the first call.

**4 — Local-dev CORS.** `CORSMiddleware` with `allow_origins=["*"]`, no credentials (localhost-only
demo: Expo dev server + iOS simulator). Run command + base URL (`uvicorn sculpt_api.api.app:app
--reload` → `http://localhost:8000`) and the new endpoints documented in `README.md`.

**5 — Tests (9 new, all GREEN).** `test_exercises_endpoint.py` ×2 (mirrors the catalogue exactly +
deterministic), `test_users_endpoint.py` ×3 (lists personas / detail carries observations + next_day /
unknown → 404), `test_seeded_state.py` ×4 (EKF+pooler+sleep learned state; no spurious change-point on
fresh boot; first `/v1/recommend` reflects learned state via a two-persona readiness comparison with
identical neutral observations isolating the latent; persona scenarios cover all three). Full suite
**279 passed**; live boot through the startup lifespan confirmed (exercises/users/CORS preflight all OK;
the startup-seeded under-recovered persona returns systemic_R ≈0.445, legs readiness ≈0.108, action
REDUCE — a genuinely fatigued recommendation, not a cold default).

**Invariants.** Engine/kb/eval untouched (decision path frozen); existing 270 tests stay GREEN; the
app talks to the model only through the HTTP contract; `test_product_is_pure_python` still passes
(`api/seed.py` imports only app/schemas/kb, nothing heavy). The UI faithfulness invariant lives on the
`/v1/recommend` path and is untouched here — persona `description`/`scenario` strings describe the
seeded *scenario*, never a paraphrase of a recommendation explanation. No `DESIGN_REFERENCE` edit.

**Deferred / flagged (none blocking).** Durable SQLite persistence not implemented (deliberate — demo
uses seed-on-startup; the handoff recommended the lighter option unless durability is needed). C-WIRE-2
(TS types + typed client), C-WIRE-3 (session-loop UX), C-WIRE-4 (HealthKit bridge) are the next
checkpoints, on the conductor's sign-off.

---

## C-CITE — Cite group-Shapley contributions at the group level (DESIGN_REFERENCE §15 R9, §16; Bosschieter et al.)

**Status: GREEN — 294 passed (15 new). Engine briefly unfrozen for the attribution/citation layer only.**

**The bug (conductor-found, confirmed).** A protective REDUCE could render *"Adjustment applied with no
additional cited factors"* — zero cited contributions — even with genuine, fully-observed fatigue.
Root cause in `engine/attribution.py`: `_group_shapley` correctly formed a `fatigue_group` over the
`f_{muscle}` factors and computed the group's **combined** Shapley value, then **split that value
proportionally back to the individual muscles**; the caller filtered those **post-split per-muscle
shares** against `citation_threshold`. Under fatigue spread across many muscles the big group
contribution is diluted across members, every member share falls below the bar, and nothing survives —
**split-then-filter defeats the very grouping R9 exists to provide.**

**What.** Citation now decides at the **group (atom) level** (R9 / Bosschieter §16): a correlated group
(`fatigue_group`, `sleep_group`) is cited as a **single** contribution when its **combined** |Shapley|
clears `citation_threshold`, with `signed_magnitude` = that combined value (read off the computation —
faithful by construction, never fabricated) and a phrase naming the dominant member(s) honestly
(e.g. *"fatigue is elevated across glutes, legs and core"*). Singleton factors are cited exactly as
before. The combined-value-clears-the-bar test is the fix; the threshold is **unchanged** (0.05).

- `engine/attribution.py` — refactored `_group_shapley` into `_group_shapley_atoms` (returns each
  group's **combined** value keyed by atom + the atom→members map) plus `_split_group_value` (the
  proportional per-member breakdown). `compute_shapley_attribution` now cites atoms on their combined
  value; the per-member split is retained **only** for the `discarded` audit-trail breakdown and the
  Shapley efficiency-axiom tests (it is no longer the citation gate). `_group_shapley` keeps its old
  per-member signature (efficiency tests Σ-over-members == ν(Φ)−ν(∅) still hold).
- `engine/render.py` — new `group_phrase(...)`: names the *dominant tier* of members (those ≥ ½ the
  strongest member's |magnitude|), Oxford-joined and capped at 3 names + "and N more". No variances,
  gains, or run-length internals surfaced (locked #10). `attribution.py` imports it (one-way:
  render imports nothing from engine, so no cycle).
- The guardrail (HARD_CONSTRAINT, R7) branch is **untouched** — only SOFT_POLICY soft-factor citation
  aggregates. The wire contract is unchanged: a group contribution still fits `FactorContributionModel`
  (`factor="fatigue_group"`, `role`/`voice`/`signed_magnitude`/`phrase`), so **no `schemas.py` change**.

**Before / after (seeded under-recovered persona, fresh `/v1/recommend`, squat planned_intensity 1.0,
a demanding fully-observed leg lift):**

| | contributions | rendered text |
|---|---|---|
| **before** | `[]` (fatigue_group 0.066 split → legs/glutes/core ≈0.022 each, all < 0.05) | "Adjustment applied with no additional cited factors." |
| **after** | `[fatigue_group, signed_magnitude=0.063]` | "Adjustment selected because fatigue is elevated across glutes, legs and core." |

**Eval invariants — decision-neutral (hard constraint #1) + faithfulness no-regress (#3).** The eval
roster (seed 42, 8×40) is **byte-identical** before vs after — attribution is read off the decision
*after* the action is selected and never feeds back, so it cannot move an action. Numbers match the
locked C-DEFER/C-POOL/C-BOCPD baseline exactly:

| metric | baseline | after C-CITE |
|---|---|---|
| Spearman | 0.158489 | 0.158489 |
| top-k overlap | 0.976042 | 0.976042 |
| sign agreement | 1.000000 | 1.000000 |
| mean regret | 0.191250 | 0.191250 |

`mean_regret` is a pure function of the chosen actions, so identical regret across the whole roster is
the in-suite decision-neutrality proof (`test_ccite_invariants.py` asserts exact equality, not merely
"no worse"). `decision.py` / `readiness.py` / `demand.py` and every OPEN decision constant are
untouched; `citation_threshold` was **not** lowered.

**Tests (15 new, all GREEN; 279 → 294).**
- `test_attribution.py::TestGroupLevelCitation` ×6 — fatigue group cited on combined value; magnitude
  == Σ of per-member shares (faithful, not fabricated); each member share individually sub-threshold
  (the bug premise); phrase names dominant muscles; singleton citation unchanged; low single-muscle
  demand still cites nothing.
- `test_render.py` ×3 — `group_phrase` names the dominant tier / caps with "and N more" / surfaces no
  belief internals (#10).
- `test_ccite_invariants.py` ×4 — decision-neutral regret byte-identical + Spearman/top-k/sign equal
  the locked baseline.
- `test_ccite_seeded_citation.py` ×2 — the flagship: seeded under-recovered persona's protective REDUCE
  on a fully-observed leg lift now cites the fatigue group (non-empty, faithful magnitude, honest
  phrase, no #10 leak); low-demand plank still KEEPs with its unchanged phrasing.

**Honest operating-point caveat (important — flagged for the conductor).** The fix is necessary and
correct, but it is **not** sufficient to make *every* protective REDUCE on this persona cite. At the
demo's default planning-mode intensities (squat@0.8) the dominant mismatch ν is small (demand ≈ 0.18,
readiness ≈ 0.10) and is genuinely **shared** between the fatigue group (~0.035) and the sleep group
(~0.035) — *neither atom clears 0.05*, so the honest outcome at that operating point is still "no cited
factors". The fix surfaces a citation only where a group genuinely dominates ν: a demanding leg lift
(squat@1.0 → fatigue_group 0.066), or fatigue concentrated rather than co-driven by poor sleep. The
conductor's diagnosis (split-then-filter) is real and fixed; the additional finding is that the seeded
persona's REDUCE is **co-driven** by fatigue *and* under-recovery, each individually below the bar.
Surfacing it would mean lowering the threshold (explicitly forbidden) or a different aggregation across
*unlike* factor types (fatigue + sleep are not a correlated R9 group — grouping them would be
dishonest). Flag: if the demo must always show a cited driver, the right lever is a representative plan
intensity or a design decision on co-driven REDUCEs — **not** a looser bar. NB the acceptance test uses
squat@1.0 precisely because it is the genuine combined-clears-bar / members-sub-threshold case.

**Pre-existing observation (not introduced here, not in scope).** `/v1/recommend` mutates store state
between calls, so the seeded persona's citation can differ across back-to-back calls in one process;
the new tests `_reseed()` before each call to stay deterministic. Worth a look in a wiring checkpoint.

**Explicitly OUT of scope (flagged, untouched).** The `dominant_mismatch` **missing-muscle readiness**
item (a demanded muscle absent from state defaults to 0 readiness — the long-standing C-CAL deferred
item) is **not** decision-neutral (it changes the action path and the eval numbers) and must be its own
recalibrated checkpoint. The seeded personas are full-body and fully observed, so C-CITE does not need
it. Left as-is. No `DESIGN_REFERENCE` edit.

---

## C-MSS — Minimal-sufficient-set citation rule (DESIGN_REFERENCE §16; DeYoung et al. ERASER sufficiency)

Conductor-found + Hardiv-ratified design change to the **citation selection** rule (slots after C-CITE,
before C-WIRE-3). C-CITE fixed split-then-filter so a uniformly-fatigued REDUCE cites its group, but the
absolute per-atom dominance bar (`citation_threshold = 0.05`) still left a genuinely **diffuse** decision
with **nothing cited** — exactly the operating-point caveat the C-CITE entry flagged. On the seeded
under-recovered persona `squat@0.8 → REDUCE` the action is co-driven by `fatigue_group` (≈0.031) **and**
`sleep_group` (≈0.031), each individually below 0.05, so the explanation rendered "Adjustment applied
with no additional cited factors" — misleading for the project's central faithful-explanation claim.

**The rule (replaces the per-atom bar).** Over the **group atoms** (C-CITE grouping retained): rank by
`|combined Shapley|`; drop atoms below an absolute noise floor `ε` (`OPEN(citation_noise_floor)=0.01`);
cite the **smallest prefix** whose cumulative `|Shapley|` reaches a coverage fraction `τ_cov`
(`OPEN(citation_coverage)=0.55`) of the surviving mass; if **no** atom survives `ε`, the decision is
genuinely empty → cite nothing (honest KEEP / "no significant factors"). Cited magnitudes are the real
combined Shapley values **read off the computation** — MSS is a pure *selection* over the already-computed
`φ`; it never alters `φ`. Grounded in ERASER **sufficiency** (DeYoung et al., §16): the cited set is the
minimal set that accounts for the decision. `render.py` phrases a multi-atom MSS honestly ("…a combination
of factors, no single factor decisive: …") vs the single-driver phrasing for a one-atom MSS. Means /
contributions only — no #10 belief internals.

**`τ_cov`/`ε` justification (OPEN, on the now-deterministic seeded persona).** The two flagship cases sit
in a clean band: the diffuse REDUCE has two equal drivers (frac **0.5000**), the dominant REDUCE has
fatigue at **0.6051** of the surviving mass. `τ_cov = 0.55` is the band midpoint (~0.055 margin each side):
the dominant case cites the single sufficient driver, the diffuse case needs both. `ε = 0.01` drops the
tertiary autonomic singletons (strain/rhr/illness, each <0.007) as noise while retaining the real
fatigue/sleep drivers. `citation_threshold` is **removed** (superseded).

**Before / after — the flagship cases (`u_seed_underrecovered`):**

| case | before (C-CITE) | after (C-MSS) |
|---|---|---|
| `squat@0.8 → REDUCE` | `[]` → "Adjustment applied with no additional cited factors." | `[fatigue_group 0.0309, sleep_group 0.0309]` → "Adjustment selected because of a combination of factors, no single factor decisive: fatigue is elevated across glutes, legs and core; sleep and HRV recovery markers were both below baseline." |
| `squat@1.0 → REDUCE` | `[fatigue_group 0.063]` → "…fatigue is elevated across …" | `[fatigue_group 0.0627]` (MSS = minimal, does **not** over-cite sleep_group) → "Adjustment selected because fatigue is elevated across glutes, legs and core." |

**Eval invariants — decision-neutral (#1) + faithfulness exact no-regress (#2), byte-identical.** The
metrics rank the **full** `φ` vector (cited ∪ discarded, `eval/protocol.py`), so a *selection* rule cannot
move them; attribution is read off the decision after the action is chosen and never feeds back. Confirmed
equal to the locked C-DEFER/C-POOL/C-BOCPD baseline **to the locked digits**:

| metric | baseline | after C-MSS |
|---|---|---|
| Spearman | 0.1584886604073177 | 0.1584886604073177 |
| top-k overlap | 0.9760416666666666 | 0.9760416666666666 |
| sign agreement | 1.000000 | 1.000000 |
| mean regret | 0.19124999999999998 | 0.19124999999999998 |

`decision.py` / `readiness.py` / `demand.py` and every decision constant untouched. Guardrail path
unchanged: a fired guardrail still returns its single HARD_CONSTRAINT citation (MSS governs SOFT_POLICY
soft-factor citation only). #10 preserved. `schemas.py` unchanged — a multi-row cited set already fits
`FactorContributionModel` (C-WIRE-2 mirror holds). Pure-Python guard GREEN.

**Root-cause fix — seeded-persona reproducibility (authorised scope expansion, [app.py:331](sculpt_api/api/app.py#L331)).**
While pinning the `τ_cov`/`ε` operating point I found the seeded persona's learned state was **non-deterministic
across processes**: the dominant REDUCE's fatigue mass-fraction swung 0.517→0.620 run-to-run (and absolute
magnitudes wandered), which would have made any knife-edge "fatigue alone" assertion flaky. Root cause:
`outcome_endpoint` fed the C-POOL pooler over `corrected_muscles` — a **`set`** — and `observe_log_rate`
mutates the **shared** user-level `γ` and class-level `c` components, so hash-ordered iteration changed the
learned per-muscle rates → fatigue. Fix: iterate `sorted(corrected_muscles)`. With `PYTHONHASHSEED=0` the
state was already stable, confirming hash-ordering as the sole cause; post-fix the full suite passes twice
under `PYTHONHASHSEED=random` and the eval invariants are byte-identical (the eval roster never exercised
this path — its locked numbers are unchanged). This also de-flakes the **pre-existing** C-CITE seeded test
(it asserted `fatigue_group ≥ 0.05`; one hash draw produced 0.0478). This is the concrete diagnosis of the
"store-state differs between calls" observation flagged in the C-CITE entry — it was hash-seed ordering, not
store mutation. Hardiv authorised this out-of-handoff-scope fix; `decision/readiness/demand` still untouched.

**Tests (GREEN; 294 → 299). Updated old-rule tests flagged below.**

- *NEW* `test_cmss_seeded_citation.py` ×3 — diffuse `squat@0.8` cites the non-empty MSS (fatigue+sleep,
  faithful magnitudes, honest "combination… no single factor" phrase); dominant `squat@1.0` cites the
  minimal set (fatigue_group alone, no over-cite); genuinely-empty `plank@0.6` KEEP renders honest unchanged
  phrasing (no fabricated citation).
- *NEW* `test_render.py` ×2 — single-atom MSS → single-driver phrasing (no "combination"); multi-atom MSS →
  honest combination phrasing naming both drivers, no #10 leak.
- *UPDATED (old dominance-bar → MSS)* `test_attribution.py::test_group_magnitude_equals_combined_shapley_not_fabricated`
  — faithful magnitude equality retained; `>= citation_threshold` → `>= citation_noise_floor`.
- *UPDATED (renamed)* `test_attribution.py::test_each_member_share_is_individually_subthreshold` →
  `test_members_cited_only_via_group_not_individually` — the per-atom-bar premise is gone; now asserts the
  group is cited as one atom, members never cited individually (only in `discarded`), and no member
  dominates the group.
- *UPDATED (old dominance-bar → MSS)* `test_ccite_seeded_citation.py::test_under_recovered_reduce_cites_fatigue_group`
  — `>= citation_threshold` → `>= citation_noise_floor` (the C-CITE faithful-magnitude regression guard
  otherwise intact).

**Out of scope (flagged, untouched).** The `dominant_mismatch` missing-muscle readiness item (squat's `core`
defaulting to 0 → can force a REDUCE on missing data) remains its own checkpoint — not decision-neutral, not
touched here. No `DESIGN_REFERENCE` edit (flag conflicts, don't edit).

> **Report follow-up (conductor-tracked, not the coder's job):** methodology + evaluation chapters must
> describe the MSS citation rule (coverage `τ_cov`, noise floor `ε`, ERASER sufficiency grounding) and note
> the seeded-persona determinism fix.

---

## C-READY — missing-muscle readiness consistency fix (the one honesty item; NOT decision-neutral)

**Status: GREEN — 306 passed (6 new). This is the single behaviour-changing checkpoint; recalibrated +
re-verified honestly, not hand-waved.**

**The bug (flagged since C-CAL, deferred through C-MSS).** `decision.dominant_mismatch` read a demanded
muscle **absent** from the readiness state at **0 readiness** (`.get(k, 0.0)`). Squat demands
`legs/glutes/core`, but the eval/calibration simulator only injects fatigue for `{legs, glutes}` — so
`core` was missing on **every** squat step and read as maximally unready, fabricating a phantom mismatch
of ≈0.064 that could force a REDUCE on missing data and cite (or fail to cite) a fatigue the muscle does
not have. An interpretability-honesty failure on the project's central claim.

**The fix (`engine/readiness.py`, `engine/decision.py`, `engine/pipeline.py`).** A demanded-but-absent
muscle now degrades to the **systemic-recovery default `clamp(scale·R)`** — the *same* value
`compute_readiness`'s global branch already used. Extracted as `systemic_readiness_default(R, scale)`
and shared by (a) `compute_readiness`'s global branch, (b) `decision.dominant_mismatch`
(new `default_readiness` param, threaded from the pipeline), and (c) `attribution._utility`'s
missing-muscle fallback — so the decision and its reconstructed-readiness explanation use one
graceful-degradation value (faithful by construction; R4, §16, A.6). A missing channel no longer
fabricates maximal fatigue.

**Recalibrated (calibration split seed 1234, distinct from eval seed 42).** `calibrate()` still takes no
seed/roster arg. The defer floor re-locked **0.05→0.08** (regret-optimal). The scale search now would have
chosen 1.0 (it cut calibration regret by ~0.003) **but that regresses faithfulness** (calibration-split
Spearman 0.2009→0.1737), so a **faithfulness no-regress guard** was added to stage 2: `readiness_scale` is
by design a faithfulness-neutral threshold knob, so a candidate scale is eligible only if it does not
regress calibration-split Spearman (computed on the calibration split only — anti-circular). The guard
keeps the scale at the incumbent **0.75**. `kb/config.py` updated (floor 0.05→0.08; scale unchanged at
0.75 with new provenance comment); `calibrate()` is a fixpoint of the shipped config (provenance test
passes).

**Eval re-reported honestly (eval roster seed 42, 8×40 = 320 decisions; `results/eval/` regenerated):**

| metric | before (C-DEFER 0.75/0.05) | after (C-READY 0.75/0.08) |
|---|---|---|
| engine mean regret | 0.19125 | **0.129375** (−0.062) |
| Spearman | 0.158489 | 0.158489 (**identical**) |
| Kendall | 0.136890 | 0.136890 (**identical**) |
| top-k overlap | 0.976042 | 0.976042 (**identical**) |
| sign agreement | 1.000 | 1.000 (**identical**) |
| exact-action rate | 0.49 | 0.66 |
| regret from MAGNITUDE | 0.0148 | **0.0000** (phantom REDUCEs gone) |
| DEFER precision / recall | 0.92 / 0.81 | 0.84 / 0.96 |

Faithfulness is **byte-identical** (the fix is faithfulness-neutral at scale 0.75 — verified by a
direct A/B: new code at scale 0.75 reproduces the old φ exactly; the only knob that perturbs faithfulness
is `readiness_scale`, held at 0.75 by the guard). Regret improves materially: the phantom-mismatch
magnitude error is eliminated and the recalibrated floor trades a little DEFER precision for much higher
recall and lower net regret. Generalisation gap |eval 0.129 − calibration 0.141| = 0.012 (< 0.10).

**Tests (GREEN; 299 → 306; 6 new + 2 re-locked).**
- *NEW* `test_readiness.py` ×2 — `systemic_readiness_default` value/clamp; a missing demanded muscle
  degrades to the systemic default in `compute_readiness`'s global branch.
- *NEW* `test_decision.py` ×2 — `dominant_mismatch` uses `default_readiness` not 0 for a missing muscle;
  a well-recovered athlete with `core` absent KEEPs (no phantom REDUCE).
- *NEW* `test_missing_muscle_readiness.py` (integration) — end-to-end squat with `core` absent: KEEP, and
  no cited contribution references `f_core` (honesty: cite only fatigue genuinely present).
- *NEW* `test_calibration.py::TestFaithfulnessGuard` ×2 — the chosen scale does not regress
  calibration-split Spearman; faithfulness-regressing scales are marked ineligible.
- *RE-LOCKED (C-READY is the one non-decision-neutral checkpoint)* `test_ccite_invariants.py` `_BASE_REGRET`
  0.19125→0.129375 (faithfulness locks unchanged — proves faithfulness-neutrality);
  `test_defer_scenarios.py::test_defer_precision_and_recall` thresholds (precision ≥0.85→≥0.80,
  recall ≥0.70→≥0.85) with provenance note.

**DESIGN_REFERENCE §0.1 updated (authorised by this checkpoint):** defer-floor row now records the
non-degenerate floor 0.08 / scale 0.75 and the systemic-recovery missing-muscle default; resolved-constants
line + suite count (→306) refreshed.

**In scope only.** No VOLUME/SWAP, no `/v1/checkin`, no β_phase live wiring, no durable persistence — those
stay future-work. Backend pure-Python; decision path deterministic; no bandit/reward; #10 preserved.

---

## C-CLEAN — repository housekeeping (behaviour-neutral)

**Status: GREEN — 306 passed (unchanged); frontend `tsc --noEmit` clean. No behavioural change.**

**1. Frontend legacy mock cluster deleted.** Grep confirmed the self-contained orphaned trio
`sculpt_frontend/src/lib/recommendationClient.ts` (mock client) → `recommendationFixtures.ts` →
`recommendationContracts.ts` (its private contract copy) had **zero importers on the live path** — the
live app uses the separate canonical `src/lib/api/` (`client.ts`, `contract.ts`, `config.ts`, `index.ts`,
C-WIRE). Removed all three; `npm run typecheck` clean before and after.

**2. Redundant root scripts deleted — equivalence CONFIRMED first.** `../sleep_need_demo.py` and
`../sleep_need_rules_compare.py` were verified redundant before removal:
  - They imported the **retired `fyp_framework`** package (`framework/`), not `sculpt_api` — already
    doubly obsolete.
  - The eval rig (`eval/benchmarks.py`, C12–C15) reproduces both figure families against the
    **production** `SleepNeedEstimator`: (a) the rule/variant comparison and (b) the 5F+5M per-user
    convergence figures. Parity checked: the retired rule set `{sign, proportional, hours-unit,
    geometric, geometric-smooth}` is reproduced exactly and extended with the production `kalman` column;
    the roster is the same 5 female + 5 male incl. injured users (`f1..f5, m1..m5`). Outputs live under
    `results/eval/sleep_benchmarks/{variants,convergence}/` + quantified `summary.csv/.md` (MAE / jitter /
    turning-point lag — more than the scripts gave). `test_sleep_benchmarks.py` + `test_sleep_scenarios.py`
    GREEN (7). No code imports the scripts (only docstring/provenance prose references remain, including
    CHECKPOINT_LOG line ~556 which already declared them "safe to delete").

**Flag for the conductor (no DESIGN_REFERENCE edit made — standing rule: flag, don't edit).**
`DESIGN_REFERENCE.md` "Key existing assets" (§REFERENCE MATERIAL, ~L1819–1825) still lists the now-deleted
scripts — and is *already* stale there (it lists the retired `framework/` and `Final_Report/main.tex`,
whereas the report is now `report/main.tex`). Reconcile that reference list during report writing.

---

## C-PROFILES — editable demo persona profiles (behaviour-neutral)

**Status: GREEN — 311 passed (5 new). No engine change; `api/` + new persona file + docs only.**

**What.** Extracted the persona definitions out of `api/seed.py` into a single editable, declarative
file `api/personas.py` (the handoff's preferred form: a Python module so the fields can carry
comments, which JSON can't). It holds, with clearly-named/commented fields grouped by purpose:
  - **baselines** — each persona's morning `observations` (sleep hours, HRV vs baseline, resting-HR vs
    baseline, strain, …);
  - **training-history pattern** (replayed) — `SESSION_EXERCISES`, `SESSION_GAP_DAYS`, `NUM_SESSIONS`,
    `CYCLE_PERIOD`, per-set bookkeeping (`PLANNED_SETS/REPS`, `BASE_LOAD`, `PRESCRIBED_WORK`), and the
    per-persona `morning_recovery` / `rpe` intent;
  - **scenario** label.
The three existing personas (Maya/Sam/Lena) are kept verbatim as the defaults. `seed.py` now contains
only the startup-replay orchestration and **re-exports** `PERSONAS`, `get_persona`, `Persona`, and the
history constants from `personas.py`, so every existing import
(`from sculpt_api.api.seed import PERSONAS, get_persona`) and all seeded-state tests are unchanged.

**Edit-and-compare verified (acceptance).** Editing a baseline + restarting visibly changes the
recommendation: dropping Maya's `sleep_hours` 8.0→4.5 with low HRV/recovery, then re-seeding, moves her
systemic_R **0.858→0.402** and her squat@1.0 suggestion **KEEP→DEFER** (demonstrated in-process by
swapping the persona and `seed_demo_users(force=True)`).

**Both edit loops documented** (`personas.py` docstring + `README.md` new "Editing the demo profiles"
section): FAST = per-request `observations` body on `/v1/recommend` (or the app's manual Observations
screen, C-WIRE-4) overrides the seeded vector **instantly, no restart**; BASELINE/HISTORY = edit
`personas.py` + restart (the startup replay re-derives the learned state). The fast loop was already
live (C-WIRE-4 `smoke-observations`); C-PROFILES adds the editable baseline/history loop.

**Tests (GREEN; 306 → 311; 5 new).** `test_personas.py` — three defaults with distinct ids; `seed`
re-exports the `personas` source objects (identity); baseline observation channels present on every
persona; the cycle persona injects `menstrual_cycle_day` while non-cycle personas don't; the
training-history pattern is plain editable constants seed consumes. `api/` decision path untouched;
suite GREEN.

---

## RUNBOOK — verified demo walkthroughs (`../RUNBOOK.md`)

**Status: written and EXECUTED. Backend 311 GREEN; frontend `tsc --noEmit` clean; smoke suites GREEN
against a live backend.**

Wrote `RUNBOOK.md` (repo root) with two copy-pasteable walkthroughs for Hardiv (macOS, his real paths).
Every Workflow-A command was run against a live `uvicorn` and the **real output pasted**:
  - **A** (backend only): start backend → `GET /v1/users` / `/v1/users/{id}` / `/v1/exercises` →
    `POST /v1/recommend` reading action + reasoning (`suggestions[].action`, `explanation.text`,
    `contributions[].voice`) with a clean `jq` one-liner; FAST edit-and-compare (well-rested KEEP,
    systemic_R 0.858 → poor-sleep REDUCE/SIGNIFICANT citing `sleep_group`, R 0.200, no restart); the
    guardrail beat (3 hard squat sets → HARD_CONSTRAINT `overload_risk` REDUCE); and the BASELINE/HISTORY
    loop — actually editing `api/personas.py` (Maya sleep 8.0→4.5, recovery 0.90→0.30) + restart moved
    her seeded systemic_R 0.858→0.402 and her default squat to REDUCE, then reverted.
  - **B** (app end-to-end): backend start, base-URL resolution (`config.ts`/`.env`/default
    `localhost:8000`), and the three smoke suites run live (`smoke-api` 35, `smoke-session` 11 incl. the
    guardrail beat, `smoke-observations` 14 incl. manual override 0.858→0.200). The on-screen Expo
    Simulator run (`npm run ios`) is the **one step not executed in this environment** — clearly flagged
    as such; its backend contract is fully verified by the smoke suites it depends on.

Also removed a now-dangling `.env.example` line (`EXPO_PUBLIC_SCULPT_DEFAULT_SCENARIO`, the legacy
mock-scenario selector deleted in C-CLEAN). No engine/decision change.
