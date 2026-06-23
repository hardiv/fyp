# Design & Technical Reference — Interpretable, Science-Grounded Fitness Recommendation

> **Single source of truth.** This document is the merger of the former `DESIGN_REFERENCE.md`
> and `TECH_SPEC.md` (now retired to a stub). Read it first in any new session or subagent, and
> update it in place as the design evolves. Locked decisions live in **Part I §12**; do not
> re-litigate them — flag, don't silently diverge.
>
> **How to read it.** Two parts. **Part I — Design & decisions** is the *why and what*: plain
> intent, the four invariants, the variable hierarchy, evaluation, the locked decisions, and the
> ratified resolutions (R1–R10). **Part II — Technical specification** is the *buildable how*:
> formal definitions, the knowledge-base schema, the software architecture, and the API. New
> here? Read **§0 (System at a glance)** first, then skim Part I, then dive into Part II when you
> implement. Section numbers are **local to each part** — e.g. "Part I §4", "Part II §1.8".

## Contents

- **§0 — System at a glance** (start here; plain English)
- **Part I — Design & decisions:** 1 Direction & scope · 2 Four invariants · 3 What it does for
  the user · 4 Variable hierarchy · 5 Activity ontology · 6 How it decides · 7 How it personalises
  · 8 KB & engine separation · 9 Interpretability · 10 Evaluation · 11 Positioning/novelty ·
  12 Locked decisions · 13 Open items · 15 Ratified resolutions (R1–R10)
- **Part II — Technical specification:** 0 Notation · 1 AI/algorithmic design · 2 KB schema ·
  3 Software architecture · 4 API contracts · 5 Open tuning constants · 6 Implementation status
- **Reference material:** key assets · method citations · Appendix A (salvaged detail) ·
  Appendix B (superseded approaches)

---

## 0. System at a glance

Start here. This is the whole system in plain language; every term below is made precise later
(Part I gives the rationale, Part II the formulas). The figure
`Final_Report/figures/system_overview.svg` shows it on one page.

**What it is.** A daily training coach that reads how recovered you are, compares that to how hard
your planned workout is, dials the workout up or down so it fits, and tells you *why* — in one or
two plain sentences grounded in your own data and the sports science.

**What goes in.** Four streams: your **wearable** (sleep, heart-rate variability, resting heart
rate), your **training log** (sets, reps, weight, how hard it felt, soreness), your slow
**profile** (age, sex, menstrual-cycle phase if relevant, nutrition), and **today's plan** — the
workout you intend to do.

**What comes out.** For each exercise: keep it as planned · go lighter · go harder · swap it · or
defer the session — each with its reason.

**The six stations (data flows left to right).**

1. **Translator.** Tidies the different wearables and apps into one clean internal format, and
   handles missing data gracefully — no watch today just means it works with less.
2. **Body-state.** The only station with a *memory*. It estimates what we cannot measure directly:
   how tired each muscle group is, how recovered you are overall, and your aerobic capacity. It
   carries yesterday forward.
3. **Readiness.** Turns body-state into a simple "how ready is each muscle, and overall" score.
4. **Demand.** Reads your plan and works out how much it asks of each muscle and of your cardio.
5. **Decision.** Lays demand on top of readiness and picks the **smallest** change that makes the
   workout fit, never breaking a hard safety rule. Deterministic — same inputs, same answer; no
   black-box AI.
6. **Explainer.** Works out which factors actually drove the decision and writes the plain reason.

**The learning loop.** The engine predicts, you train and log it, and the result flows back into
**Body-state** to correct its guess. Fast version: after every set (adjusts the next set). Slow
version: after each session (updates strength, recovery rates, sleep need). Your internal belief
maths is never shown to you — only the suggestion and its reason are.

**The Knowledge Base.** All the actual science — which exercise loads which muscle, the safety
limits, how cycle phase matters — lives as **editable data, not buried in code**. Swap the
knowledge, get different science, same engine. This separation is the project's core novelty.

---

## 0.1 Implementation status (code ↔ design)

> Reconciliation of this reference against the `sculpt_api/` codebase as built (checkpoints C0–C-CAL;
> see `sculpt_api/CHECKPOINT_LOG.md`). **This reference remains the target design**; the table records
> what is live vs not. Legend: ✅ live in the product decision path · 🧪 eval-only · 🔧 built, not wired
> · ⏳ deferred (designed, not yet built).

| Capability | Design ref | Status | Where |
|---|---|---|---|
| Pipeline: adapter → body-state → readiness → demand → decision → explainer | §0, §6 | ✅ | `engine/`, `api/app.py` |
| Sleep-need Kalman estimator → personalised need in `R(t)` | A.1, II §1.5 | ✅ (C1–C2) | `engine/sleep_need.py` |
| Filtered-fatigue EKF (predict + per-set residual correct), wired live | #14, R10, II §1.1 | ✅ (C3, C7) | `engine/fatigue_ekf.py` |
| Exact / group Shapley attribution + minimal-sufficient-set citation | #3, II §1.10 | ✅ (C5, C-CITE, C-MSS) — group-level citation; MSS rule cites the smallest factor set covering `τ_cov` of attribution mass (ERASER sufficiency, §16), so diffuse decisions are cited honestly; selection over `φ`, faithfulness-metric-neutral | `engine/attribution.py`, `engine/render.py` |
| Declarative KB primitives + guardrail catalogue (generic iteration) + boot guard | #2, R5/R6, II §2 | ✅ (C6, C9) | `kb/primitives.py`, `kb/catalogue.py` |
| Cycle×sleep modulation + extended `R(t)` (sleep/HRV/RHR/strain/illness, monotonic-constrained) | R3/R5, II §1.6 | ✅ (C10) | `engine/bodystate.py` |
| Calibrated defer floor + readiness scale (held-out split) | §6, II §1.7 | ✅ (C-CAL → C-DEFER → C-READY) — non-degenerate floor `0.08`, scale `0.75` (calibration split, seed 1234); a demanded muscle absent from state degrades to the systemic-recovery default (not 0), so no phantom REDUCE on missing data (`systemic_readiness_default`); calibration carries a faithfulness no-regress guard on the scale | `kb/config.py`, `engine/readiness.py` |
| Three-way prequential eval: engine vs **fair** baseline vs **oracle skyline**; faithfulness + regret + breakdown; provable fairness | §10, II §3.5 | 🧪 (C4, C8, C11) | `eval/` |
| KB-independent anti-circular simulator (`g`, known-optimal) | §10 | 🧪 (C4) | `eval/simulator.py` |
| Benchmark figures from the eval rig (sleep selection/scenarios/fatigue/cycle→recovery/β_phase) | A.1 | 🧪 (C12–C15) | `eval/benchmarks.py` |
| Per-user β_phase (cycle-sensitivity) estimator | §7, R3 | 🔧 (C15) — live `R(t)` uses the fixed catalogue amplitude | `engine/cycle_sensitivity.py` |
| Hierarchical recovery-rate pooling | #7, R2 | ✅ (C-POOL) — `log ρ_m^u = γ_u + c_class(m) + δ_m^u`, pooled online from R10 rest-gap innovations; muscle-class partition is editable KB data; 5× data-efficiency vs independent fits (sparse), parity at abundance | `engine/recovery_pool.py`, `kb/muscle_classes.py` |
| BOCPD adaptation | #12, R8 | ✅ (C-BOCPD) — Adams–MacKay run-length posterior on the rest-gap log-rate stream; data-driven variance inflation + Σ-reset (mean untouched, #10) replaces the injury-flag seam (injury flag now corroborating); ~4× faster re-convergence vs un-flagged seam, 0.9% control FPR; shipped ON. Detector run-length state not yet persisted (re-warms on reload) | `engine/bocpd.py` |
| GA2M / EBM monotone structural maps | #13, R9 | ❌ **dropped** — future-work only; the monotonic-linear `R(t)` is final (circularity risk on simulated data) | — |
| VOLUME & SWAP actions; PB-relative aerobic demand | #6, II §1.8–1.9 | ⏳ only INTENSITY/DEFER/KEEP live; `swap_candidates` carried, unused | — |
| `/v1/checkin` endpoint | II §4.4 | ⏳ not implemented | — |
| Deep-NN / RL / bandit eval baselines | §10 | ⏳ only `LinearRecommender` (skyline) + `OutcomeTrainedPolicy` (fair) built | `eval/baselines.py` |

**Resolved tuning constants** (`kb/config.py`): `global_readiness_defer_floor=0.08`, `readiness_scale=0.75`
(held-out calibration split, seed 1234; C-DEFER gave a non-degenerate floor once the simulator carried
defer-worthy scenarios, C-READY re-locked it to 0.08 after fixing the missing-muscle readiness bug —
eval mean regret 0.191→0.129, faithfulness unchanged); sleep-Kalman `β₁=0.25`, `r*=0.85` (benchmarked prototype), with `q_ℓ/q_s/σ_r²/p0` and the
fatigue `decay/acwr/noise/p0` constants at sane defaults **not yet benchmarked**; `citation_threshold` set.
**Still `OPEN`:** `contribution_weights`, `obj_subj_fusion_weights`, `muscle_class_partition`,
`aerobic_capacity_model`, `pb_relative_demand_curve`, `guardrail_catalogue` contents, `perf_obs_noise_*`,
`restgap_to_rho_gain`, `temporal_estimator_carry`.

**Engineering invariants verified in code:** glass-box deterministic decision path (no sampling); no
bandit / no policy reward anywhere; shipped engine + API pure-Python (numpy/matplotlib confined to the
`[eval]` extra, proven by a subprocess test). Current suite: **306 tests green** (through C-READY).

---

# PART I — DESIGN & DECISIONS

*The why and what. Plain intent, the invariants the whole system is filtered through, the variable
hierarchy, how it decides and personalises, evaluation, and the decisions of record.*

## 1. Direction and scope

The project commits to **fitness only**.

The domain is not what makes this an MEng-grade CS contribution; the **hard inference and
decision problem underneath it** is. We frame it as personalised sequential recommendation
under partial observability and extreme data sparsity, where the distinguishing contribution
is **interpretability by construction**.

### Working title direction

Foreground the mechanism; demote the domain to the evaluation setting. Candidates:

- *Knowledge-Driven Interpretable Recommendation: A Declarative Approach to Personalised
  Sequential Decision-Making*
- *Separating Knowledge from Inference: An Interpretable, Expert-Editable Architecture for
  Personalised Recommendation*

Fitness becomes "evaluated in the domain of fitness." The menstrual-cycle work is the
**flagship case study**, not in the title.

---

## 2. The four invariants (non-negotiable)

Every design choice is filtered through these. A choice that violates one is wrong by
definition.

1. **Legibility.** Every quantity that touches a decision is named and human-readable. No
   opaque embedding decides anything.
2. **Faithful explanation.** The explanation is a *projection of the actual computation* —
   read off the decision trace, never generated alongside or after it. (Hence glass-box model
   + template, not black box + LLM rationaliser. Post-hoc rationalisation is the trap;
   faithfulness is the property.)
3. **Declarative knowledge.** The science is declarative data that domain experts edit; the
   inference engine is fixed, generic machinery. Swap the knowledge base (KB), get different
   science, same engine.
4. **Prior + update.** The system personalises from sparse data by letting the science act as
   a prior and the user's data as the update — never one without the other.

---

## 3. What the system does for the user

Each day, before training, it reads what the user has logged, what their wearable reports, and
what they are *planning* to do, then adjusts that plan — scale intensity, scale volume, swap an
exercise, or defer — and states *why* in one or two plain sentences grounded in the user's own
data and the science.

> "Your legs are still carrying fatigue from Tuesday's squats and today's 7k is above your 5k
> PB, so we'd ease the pace or push it a day."

A coach that explains itself and never hand-waves.

---

## 4. Variable hierarchy

Clean flow, every arrow named and inspectable:

**observables → derived legible signals → latent state → readiness → action**

### Layer 1 — Observables (the factor set)

- **Wearable, objective, daily:** sleep duration; HRV (RMSSD, ms); resting HR (bpm); device
  strain / cardiovascular load; skin/body-temperature deviation (also a cycle-phase
  corroborator). *Optional / low-yield, kept out of the core:* respiratory rate, SpO₂.
- **User log, objective, per-session:** per-exercise sets × reps × weight (→ volume load);
  session RPE; per-muscle soreness / DOMS rating.
- **Profile / context, slow or external:** age, sex, training experience; cycle phase (tracked
  calendar, temperature-corroborated); protein intake vs target.

Muscle-group data is **not** retrieved from wearables — it is reconstructed from logged
exercises via the activity ontology (§5).

### Layer 2 — Derived signals (computed, still fully legible)

Sleep debt vs personal need; HRV deviation from personal baseline; RHR deviation from
baseline; per-muscle volume load; per-muscle ACWR (acute 7-day : chronic 28-day, healthy band
≈ 0.8–1.3); cycle-phase modulation factor.

### Layer 3 — Latent state (continuous, estimated)

- **Per-muscle-group fatigue** `f_m(t) ∈ [0,1]` — accumulates from that muscle's load/ACWR,
  decays with muscle-specific recovery kinetics. Fine granularity (triceps, biceps, quads,
  glutes, core, pecs, lats, delts, …) is justified because it is driven by logged sets + the
  exercise→muscle map, not by wearables.
- **Systemic recovery** `R(t) ∈ [0,1]` — driven by sleep debt, HRV/RHR deviation, strain,
  illness signals.
- **Aerobic / cardiovascular capacity axis** — distinct from muscular fatigue; lets the system
  reason about endurance demand (e.g. a 7k run vs a 5k PB).

### Layer 4 — Readiness (decision input)

Readiness is a **vector, not a scalar**: one value per muscle group plus the systemic/aerobic
axis. `readiness_m = g(R, f_m, phase modulation)`. A derived global readiness supports
whole-session decisions like "defer".

---

## 5. Activity ontology (bidirectional)

An exercise both *causes* fatigue and *demands* readiness. The ontology therefore holds:

- **Contribution map** — what an exercise loads, and how much (bench → triceps + pecs + …).
- **Demand map** — what a session needs, and at what intensity relative to the user's
  demonstrated capacity (7k run → legs + aerobic capacity, scaled against the 5k PB).
- **Swap relations** — which exercises substitute for which, with relative difficulty.

The decision overlays the session's **demand vector** on the current **readiness vector** and
flags mismatches. Reasons stack (legs under-recovered *and* aerobic demand above PB) and all
dominant ones are cited.

This ontology is a real, shared dependency (powers per-muscle ACWR *and* swap actions). Build
once; budget for it.

---

## 6. How it decides (behind the scenes)

Ingest & normalise (handle missing channels) → estimate latent state from observables +
history + personal parameters → build today's readiness vector → overlay the planned session's
demand vector → where demand exceeds readiness, the decision engine selects the **minimal
action under hard guardrails** → compute each factor's contribution to that action → cite the
dominant factors → template renders the trace into language.

**Granularity via projection (one engine, two modes).** Empty session-progress = daily /
pre-session **forward planning** (project the whole plan assuming each suggested action
executes); non-empty session-progress = **live per-set correction** from accumulated fatigue.
The decision-maker is the glass-box derived policy above — a learned contextual bandit was
considered and rejected (it grounds its reasons in learned reward, not the science, and
reintroduces exploration/reward-design burden). See Appendix B.2/B.3.

### Action space (bounded, each individually attributable)

- **Intensity** (≈ reps / pace)
- **Volume** (≈ sets and weight)
- **Swap** (substitute exercise via ontology)
- **Defer** (push the session)

---

## 7. How it personalises

Hierarchical Bayes throughout. Every personal parameter has a population prior and a personal
posterior, shrinking from prior toward individual truth as data arrives.

Parameters the model learns per user:

- Sleep need (already implemented).
- Recovery slope β₁ (already implemented).
- **Per-muscle recovery rates** (fatigue decay time constants) — these must themselves be
  **pooled hierarchically across muscle groups** (a personal global recovery factor + a
  muscle-class prior where large compound movers recover slower than small isolators + a small
  personal per-muscle deviation), or they will not identify from sparse logs.
- HRV/RHR personal baseline + sensitivity.
- **Cycle sensitivity** β_phase — partially pooled with a *weak* prior, so the individual
  posterior dominates. (The cycle science is genuinely contested at the population level; this
  is a feature — it showcases personalisation doing real work where population science is
  ambiguous.)

Mechanisms already proven in `sleep_need_demo.py`: partial pooling toward a per-sex population
prior; population prior expressed as warm-start data; Fourier cycle modulation; **posterior
inflation** as a change-point / forgetting mechanism for fast re-convergence after anomalies
(e.g. injury). Sleep-need estimation methods already benchmarked (see `results/`: `kalman`,
`geometric`, `geometric-smooth`, `proportional`, `sign`, `hours-unit`). Hybrid approaches
across these are on the table.

---

## 8. Knowledge base and engine separation

KB is **declarative data**; engine is **fixed, science-agnostic machinery**. Experts edit
relationships, monotonicity constraints, interaction modulations, decay kinetics, and
guardrails without touching code.

### Representation (agreed lean)

A **constrained, typed declarative schema** with **monotonicity and interaction as first-class
primitives**. Expressive enough for the concepts we need, restricted enough to guarantee
interpretability and safety. The expressiveness/editability boundary is a *defended design
decision*, not something to maximise — do **not** build a Turing-complete rule engine. The
existing DSL (`fyp_framework.dsl`: `Domain`, `ThresholdSpec`, `Cyclical`, relationships) is the
seed.

### Interaction primitives the KB must express (expressiveness floor)

- **Phase scales the sleep→recovery relationship** (same sleep debt costs more recovery in
  luteal for a phase-sensitive user).
- **ACWR scales fatigue accumulation** (same volume load fatigues more when chronic load is
  low).

These are *modulations* (one factor scaling another's effect), not additive penalties. A naive
additive model cannot represent them.

---

## 9. Interpretability: attribution + rendering

- **Attribution:** for each decision, compute every factor's marginal contribution via **exact
  Shapley** over the factor set (cheap with <10 dominant factors; principled for interactions).
  Simpler counterfactual deltas serve as a baseline to compare against.
- **Selection:** cite factors whose contribution exceeds a threshold; rank the rest;
  legitimately *discard* weak ones (e.g. nutrition just below target while luteal phase + poor
  sleep dominate).
- **Rendering:** a **template** fills from the structured decision trace — pure renderer, zero
  decision authority. Templates are *more* defensible than an LLM because they cannot
  hallucinate a reason absent from the trace. (An LLM, if ever used, is a cosmetic UX layer
  only and would itself need faithfulness-drift evaluation — currently out of scope.)

The same counterfactual quantity that *selects* what to cite is what the ablation test
*perturbs*. Attribution drives the words; ablation proves the attribution. One mechanism, two
ends.

---

## 10. Evaluation

### The tautology trap (solve first)

If the synthetic user's true physiology is generated from the same science encoded in the KB,
evaluation is circular ("the model recovers what we hard-coded"). The simulator's ground truth
must be **independent of the KB**: the *underlying science is shared and fixed* (e.g. luteal
phase is always worse for recovery), but the simulation varies **how much** a user is affected
and **how long** effects last (different magnitudes, durations, noise), so the model must
*infer* rather than echo.

### Experiments

- **Perturbation:** drive single factors and combinations (bad sleep, luteal phase, fatigue,
  age, nutrition) and check the model identifies the correct *dominant* drivers, cites them,
  and discards weak ones — and that the action moves as expected.
- **Counterfactual ablation:** the system says "reduced intensity because of sleep debt" →
  revert only sleep and re-run. Decision flips back ⇒ explanation was faithful. Decision
  unchanged ⇒ explanation lied, and the metric caught it.

### Faithfulness — the primary axis

Quantified per Appendix A.4: attribution fidelity against the simulator's known factor-driver
vector `g` (top-k overlap, sign agreement, Spearman/Kendall rank correlation) and the
counterfactual-ablation flip-rate (revert a cited factor ⇒ the decision must change). The
headline claim is that explanations are faithful **by construction** — a property post-hoc XAI
on black boxes cannot guarantee.

### Black-box baseline comparison (first-class — the "not a rule engine" evidence)

Benchmark the glass-box system against the alternatives eliminated in the Background — a deep
neural recommender, a (deep) RL policy, and the rejected contextual bandit — on the *same*
simulated benchmark. Report three things:

- **Decision quality:** regret / agreement against the simulator's known-optimal action.
- **Data-efficiency:** learning curves in the sparse regime (performance vs number of per-user
  observations), where partial pooling + science priors should outperform.
- **Faithfulness:** our explanations are faithful by construction; the baselines receive
  post-hoc explanations (SHAP / saliency) whose faithfulness we *measure* and show degrades.

The thesis claim, with evidence: interpretability and knowledge-constraints cost little-to-no
decision quality while buying faithfulness and sparse-data robustness. **This comparison is what
separates a research contribution from a rule engine** — it is first-class, built in from day
one, not bolted on. The system must therefore be benchmarkable against black-box baselines from
the start (shared simulator interface, shared metrics).

### Diagnostic personas (qualitative)

The four worked cases (under-slept, luteal-phase, freshly-injured, chronically-fatigued) as
readable end-to-end examples — same rigour as the sleep-need graphs.

### Real-user methodology (outlined, out of scope)

State what a real trial would be (A/B on adherence / injury-rate; a human-rated
explanation-trust study) and why it is out of scope — pre-empting the examiner's question
without over-claiming.

The primary axis of evaluation is **interpretability / faithfulness**; decision quality and
data-efficiency are reported *comparatively* to prove interpretability is close to free here.

### As built (status — see §0.1)

The implemented eval rig (`eval/`; C4/C8/C11) runs a **prequential three-way comparison**: the
glass-box engine vs a **fair** black-box baseline (`OutcomeTrainedPolicy` — learns from the same
observation + performance-residual signal, with *provably no oracle access*) vs an **oracle skyline**
(`LinearRecommender` — trained on the known-optimal action; a ceiling, not a fair competitor). It
reports faithfulness (top-k/sign/Spearman/Kendall vs `g`), regret with a **KIND-vs-MAGNITUDE
breakdown**, and data-efficiency. Current readout: the engine is the **only faithful** system; after the
C-CAL calibration its regret is **competitive with the fair baseline** (small gap, not parity), but the
**DEFER action is not yet exercised** by the simulator (C-DEFER pending). The deep-NN/RL/bandit baselines
named above are **not yet built** — only the fair + skyline linear baselines exist. All constants are
calibrated on a **held-out split, never the eval set**.

---

## 11. Positioning / novelty (for the lit review)

Interpretable ML / XAI is a huge, well-trodden field; "we added explanations" is **not** novel
and an examiner will say so. The defensible novelty is the **specific combination**:

1. intrinsic interpretability (glass-box, by construction),
2. scientific knowledge as an **editable, declarative structural prior**, and
3. a **faithfulness evaluation protocol** (attribution ↔ ablation),

in a **sequential, sparse-data, personalised-health** setting. A lit-review paragraph must
position against existing interpretable-RL / XAI work and state precisely what is new.

---

## 12. Locked decisions

| # | Decision | Choice |
|---|----------|--------|
| 1 | State representation | Continuous (per-muscle fatigue, recovery, readiness all continuous) |
| 2 | KB representation | Constrained typed declarative schema; monotonicity + interaction as first-class primitives |
| 3 | Attribution | Exact Shapley over factor set; counterfactual deltas as baseline |
| 4 | Personalisation | Hierarchical Bayes + partial pooling; hybrid temporal estimators open (see `results/`) |
| 5 | Temporal model | Discrete daily timestep; rolling windows for debt/fatigue/ACWR; explicit decay functions in KB |
| 6 | Action space | Intensity, volume, swap, defer |
| 7 | Muscle granularity | Fine-grained individual muscle groups, reconstructed from logged exercises; recovery rates pooled hierarchically across muscles |
| 8 | Readiness shape | Vector (per muscle group + aerobic axis); derived global readiness for whole-session decisions |
| 9 | Explanation rendering | Template only; no LLM in the decision path |
| 10 | Decision-maker | Glass-box derived policy (readiness-vs-demand under KB rules + guardrails; Shapley attribution). Learned contextual bandit considered and rejected |
| 11 | Granularity | Both via projection: empty session-progress = daily/pre-session planning; non-empty = live per-set correction |
| 12 | Adaptation mechanism | Bayesian Online Changepoint Detection (Adams & MacKay 2007) — replaces ad-hoc posterior inflation; injury flag is corroborating evidence (§15 R8) |
| 13 | Structural maps | Population-level monotone GA2M/EBM personalised by hierarchical pooling; hand-fixed coefficients retired; group-Shapley attribution (§15 R9) |
| 14 | Fatigue estimation | Filtered latent: R1 recurrence = *predict*, per-set performance residual = *correct* (scalar EKF). Capacity slow + systemic R held within session ⇒ `f_m` the sole fast latent; recovery-rate `ρ_m^u` anchored on rest-gap innovations; regime change via R8 BOCD (§15 R10) |

> **Build status (see §0.1):** decisions #1–#12, #14 are **live** in the product — the
> **C-DEFER → R2 pooling → R8 BOCPD** build is complete (#12 BOCPD shipped, replacing the
> anomaly-inflation seam). **#13 (GA2M) is dropped** — the monotonic-linear `R(t)` is final and GA2M
> is future-work only (fitting/testing a GA2M on the simulator would be circular).

---

## 13. Open items

Structures are now resolved in §15 (formalised in `Part II`); what remains are
*tuning constants*, catalogued as `OPEN(...)` in Part II §5 for sign-off — not guessed.

- ~~Reconcile the existing design docs~~ — **done** (consolidated; originals in `archive/`).
- Demand-map representation — **resolved** (§15 R6). Exercise→muscle contribution *weights* still
  need sourcing/sign-off: `OPEN(contribution_weights)`.
- Objective-vs-subjective fusion — schema hook defined (Part II §2.7); precision ratio
  `OPEN(obj_subj_fusion_weights)`.
- Recovery-rate pooling — **structure resolved** (§15 R2); muscle-class partition
  `OPEN(muscle_class_partition)`. ~~Open risk: `ρ_m^u` estimated from an unobserved latent.~~
  **Resolved** (§15 R10): with `f_m` a *filtered* latent, `ρ_m^u` is anchored on the rest-gap
  innovations of its corrected posterior, whose observable is the per-set performance residual
  (objective work + RPE). Residual-noise constants `OPEN(perf_obs_noise_*)`,
  `OPEN(restgap_to_rho_gain)`.
- Aerobic axis — interface fixed (§15 R3/R6); capacity-update law and PB→demand curve
  `OPEN(aerobic_capacity_model, pb_relative_demand_curve)`.
- Guardrail catalogue — schema fixed (§15 R7); contents `OPEN(guardrail_catalogue)`.
- Temporal estimator — Kalman selected (A.1); which hybrid(s) to retain
  `OPEN(temporal_estimator_carry)`.

**Implementation-deferred (ratified design, not yet built — see §0.1).** Beyond tuning constants, these
*structures* are designed but not yet in code: hierarchical recovery-rate pooling (R2; uniform decay in
code) and BOCPD adaptation (R8; anomaly-inflation seam only) — both **to be built**; VOLUME/SWAP
actions + PB-relative aerobic demand, the `/v1/checkin` endpoint, per-user β_phase *wiring* (estimator
built but unwired), and the deep-NN/RL/bandit eval baselines. **GA2M (R9, #13) is dropped** — the
monotonic-linear `R(t)` is final; GA2M stays future-work only (fitting+testing it on the simulator would
be circular). **Defer-floor calibration (C-DEFER):** the C-CAL floor is degenerate (`0.0`) because the
simulator never requires DEFER; recalibration against defer-worthy scenarios is pending.

**Build order (complete):** C-DEFER → R2 hierarchical pooling → R8 BOCPD — all built, verified GREEN
(270 tests). Remaining work is backend↔frontend wiring then the report chapters (methodology current;
implementation, evaluation, discussion to write/rewrite).

## 15. Ratified formal resolutions (from Part II §1–2)

These resolve the open structural questions surfaced when the design was made implementable. The
**decisions of record are stated here** (R1–R10); their full derivations are in Part II, and each
resolution names the Part II section that builds it out. Remaining *tuning constants* are
catalogued as `OPEN(...)` in Part II §5 — none are guessed.

**R1 — Across-day fatigue latent + ACWR (§4 Layer 3 / A.3).** Per-muscle fatigue carries between
days and recovers at a per-user, per-muscle rate `ρ_m^u`:
`f_m(t) = clip_[0,1]( f_m(t−1)·exp(−ρ_m^u·Δday) + ψ(ω_m(t))·G_m(t) )`, where `G_m(t)` is the
rest-decayed within-session contribution (A.3), `ω_m(t)=acute_m/chronic_m` is per-muscle ACWR
(7-day sum over 28-day mean; healthy ≈ 0.8–1.3), and `ψ(ω)=1+λ_acwr·max(0, 0.8−ω)` is the
monotone modulator realising "ACWR scales fatigue accumulation". The code currently recomputes
fatigue per session with no across-day latent — this recurrence is the fix.

**R2 — Hierarchical recovery-rate pooling (§7/§13).**
`log ρ_m^u = γ_u + c_{class(m)} + δ_m^u`: a personal global recovery factor `γ_u`, a shared
muscle-class offset `c_class` (provisional partition `{large_compound_mover, small_isolator,
core}`; partition `OPEN`), and a tightly-shrunk per-muscle deviation `δ_m^u` (`σ_δ ≪ σ_γ`).
Estimated online with forgetting + injury inflation, so `γ_u` moves first and `δ_m^u` last.

**R3 — Systemic recovery `R(t)` and aerobic axis `A(t)` (§4 Layer 3).**
`R(t)=σ(β₀ − β_sleep·m_phase(c)·Δ_sleep − β_hrv·Δ_hrv − β_rhr·Δ_rhr − β_strain·strain −
β_ill·illness)`, logistic to `[0,1]`; the `β` weights are KB-declared and sign-constrained;
missing channels drop out (graceful degradation). `A(t)` is the PB-relative aerobic capacity,
detraining-decayed; its update law and the PB→demand curve `Φ_aer` remain `OPEN`.

**R4 — Readiness vector (§4 Layer 4 / #8).** `r_m(t)=R(t)·(1−f_m(t))·h_phase(c(t))` (systemic
gates, local fatigue subtracts, phase trims); aerobic `r_aer=R·a_norm(A)`; global
`R̄(t)=min(w_sys·R, min_{m∈session} r_m, r_aer)` — the session is only as ready as its weakest
demanded axis.

**R5 — KB primitives `Monotonic` and `Modulation` (§8 / #2).**
`Monotonic(driver, target, sign, strength_prior)`: the engine projects any learned coefficient
onto the declared sign half-line, and Shapley respects it (a factor can never be cited with a
backwards direction). `Modulation(modulator, (driver,target) edge, form∈{cyclical(K),linear},
prior_strength)`: scales a latent-state *relationship*, not merely a threshold — the mechanism
behind both §8 interaction primitives. Cycle modulators take **weak** priors (#7).

**R6 — `DemandMap` as a first-class ontology object (§5).** Alongside the contribution map, each
item exposes a demand vector: `d_m(I)=clip(planned_intensity·p_{e,m})`,
`d_aer(I)=Φ_aer(pace/PB, distance/PB)` (`Φ_aer` monotone, `OPEN`). The decision overlays demand
on readiness and takes the **minimal least-disruptive** action
(`KEEP ≺ INTENSITY ≺ VOLUME ≺ SWAP ≺ DEFER`) that restores feasibility under guardrails.

**R7 — Guardrails decisive; two-voice taxonomy.** Hard guardrails
(`Guardrail(when, forbid, force, severity)`) are the `HARD_CONSTRAINT` voice and are **decisive
when they fire** (attribute to the guardrail, not the soft drivers — A.5). With the bandit
retired, the behavioural-reward machinery is removed entirely (behavioural outcomes still feed
the estimators — capacity, recovery-rate, sleep-need — but **never a policy reward**), and the
voice set reduces to `{SOFT_POLICY, HARD_CONSTRAINT}`.

**R8 — Bayesian online change-point detection for adaptation (upgrades the ad-hoc inflation of
A.1 / R2).** Regime changes (injury, illness, a life shift) are *detected automatically from the
data* rather than relying on a user-set flag: we maintain a posterior over run-length (time
since the last change) and trigger forgetting / fast re-convergence when a change is probable.
This replaces the hand-tuned process-noise inflation as the principled adaptation mechanism; the
injury flag becomes corroborating evidence, not the sole trigger. This is genuine probabilistic
inference, not a heuristic. *Source: R. P. Adams & D. J. C. MacKay, "Bayesian Online Changepoint
Detection", 2007 (arXiv:0710.3742).* Propagate into Part II §1.5 (estimator adaptation) / R2.

**R9 — Population-level monotone additive models for the structural maps, personalised by the
pooling layer (upgrades the hand-fixed coefficients of R3).** The structural relationships
currently written as fixed-coefficient forms — notably systemic recovery
`R(t)=σ(Σ β·Δ)` — are instead *learned* as monotone-constrained generalised additive models
(GA2M / Explainable Boosting Machines) at the **population** level, then personalised through the
partial-pooling offsets (R2). This keeps the model fully glass-box and monotone (R5) while making
the structure data-driven rather than hand-picked — a materially stronger ML story. Because
per-user data is sparse, the GA2M is fit at population scale and personalised by pooling, **never
fit per user**. Attribution uses **group-Shapley** to handle correlated factors (sleep + HRV both
drive recovery; per-muscle fatigues cluster) honestly. *Sources: S. M. Lundberg & S.-I. Lee, "A
Unified Approach to Interpreting Model Predictions", NeurIPS 2017 (arXiv:1705.07874); T.
Bosschieter et al., "The Most Important Features in Generalized Additive Models Might Be Groups of
Features" (arXiv:2506.19937 — verify metadata); monotonicity basis: M. Khosravi et al., "Learning
from Sparse Data by Exploiting Monotonicity Constraints", UAI 2012.* Propagate into Part II
§1.6 (`R(t)`) and §1.10 (attribution).

**R10 — Fatigue/capacity as a filtered latent (amends R1; closes the §13 recovery-rate
observability risk).** Per-muscle fatigue is *not* a pure computed accumulator but a **filtered
latent**. The R1 across-day decay + ACWR recurrence is the **predict** step; the **correct** step is
a scalar extended-Kalman update from a per-set *performance residual* — the same predict/correct
pattern as the sleep-need estimator (A.1). Forward model: momentary capacity
`C_eff = C_e·(1−f_m)·(1−G_m)·R·η`, with a monotone, population-fit, pooled effort link of the
prescribed-load-to-capacity ratio (R5/R9-consistent — *not* a hand-set coefficient). **Two
precision-weighted observation channels** (the §2.7 objective/subjective fusion): an *objective work
residual* (actual reps×load vs prescription — a user told `6×20 kg` who does `12×20 kg` reveals the
fatigue estimate was too high) and an *RPE residual* (followed the suggestion, rated it too
easy/hard). **Identifiability by timescale + observability separation:** within a session only `f_m`
is free; `R` is held from the morning wearables (R3), `C_e` is slow (revised only end-of-session), and
the monotone sign constraints (R5) fix the update *direction*. This gives `ρ_m^u` (R2) a real
observable — its rest-gap filter innovations. Regime changes are caught by **R8 BOCD on the residual
stream**, not by hand-tuned inflation. **Planning mode** (empty session-progress) runs **predict
only**. **Scope guard (decision #10):** the residual updates *estimation* only — the decision stays
the glass-box minimal-action selector (R6) on the posterior **mean** (no variance-driven controller),
and the filter internals (`ε`, `σ`, gain, posterior shifts) are **never** surfaced to the user. New
tuning constants: `OPEN(perf_link)`, `OPEN(perf_obs_noise_work, perf_obs_noise_rpe)`,
`OPEN(eta_noise)`, `OPEN(fatigue_process_noise)`, `OPEN(restgap_to_rho_gain)`. *Method basis: the
Kalman/state-space filtering family already cited for A.1; sign-constrained updates per Khosravi et
al. (R5).* Propagate into Part II §1.1 (correct step) / §1.4 (rate anchor) / §4.4 (diagnostic-only
outcome channel).

---

# PART II — TECHNICAL SPECIFICATION

*The buildable how. Formal definitions of every quantity that touches a decision, the knowledge-base
schema, the software architecture and its mapping onto the existing `fyp_framework` package, and the
UI-backend API. Built directly from Part I; nothing here re-litigates a locked decision.*

## 0. Notation and conventions

Discrete daily timestep indexed by `t ∈ ℕ` (locked decision #5). Within a session we use a
continuous minute clock `τ ≥ 0`. Muscle groups are indexed by `m ∈ M` where, from the fitness
domain, `M = {chest, back, legs, glutes, shoulders, biceps, triceps, core}`. The user is `u`.

| Symbol | Meaning | Range | Layer (Part I §4) |
|---|---|---|---|
| `x_*(t)` | observable (e.g. `sleep_hours`, `hrv`, `rhr`) | feature-typed | 1 |
| `f_m(t)` | per-muscle fatigue | `[0,1]` | 3 (latent) |
| `R(t)` | systemic recovery | `[0,1]` | 3 (latent) |
| `A(t)` | aerobic capacity (PB-relative) | `>0` (kg-equiv / pace) | 3 (latent) |
| `C_e(t)` | per-exercise capacity (effective max) | `>0` | slow param |
| `ρ_m` | per-muscle recovery rate (decay constant) | `>0` per day | slow param (pooled) |
| `ω_m(t)` | per-muscle ACWR | `≥0`, healthy ≈ 0.8–1.3 | 2 (derived) |
| `s_u` | sleep need (latent) | hours | slow param |
| `Δ_x(t)` | signed scaled deviation of `x` from its context-adjusted threshold | clipped `[-3,3]` | 2 (derived) |
| `r_m(t)` | per-muscle readiness | `[0,1]` | 4 |
| `R̄(t)` | global readiness | `[0,1]` | 4 |
| `d_m(I)`, `d_aer(I)` | demand of session item `I` on muscle `m` / aerobic axis | `[0,1]` | from ontology |
| `a` | action ∈ {INTENSITY, VOLUME, SWAP, DEFER} × magnitude | — | 6 |
| `φ_k` | factor `k` in the attribution factor set `Φ` | — | 9 |

All personal parameters follow the **prior + update** invariant: a population prior `θ̄`
(per-sex where the science is sex-specific), a personal posterior `θ_u` that shrinks from `θ̄`
toward individual truth as data arrives, and — where the science is contested at population
level (the cycle) — a deliberately weak prior so the posterior dominates (#7).

---

## 1. AI / algorithmic design

The pipeline is the variable hierarchy of Part I §4, made executable:

```
observables x_*(t)
   │  (Estimator stage — §1.1–1.6)
   ▼
derived signals  Δ_x, ω_m, cycle modulation
   │
   ▼
latent state  f_m(t), R(t), A(t)
   │  (Readiness stage — §1.7)
   ▼
readiness vector  r(t) = (r_m(t))_{m∈M}, R̄(t), aerobic readiness
   │  (Decision stage — §1.8–1.9)
   ▼
demand overlay  d(I)  →  minimal action a* under guardrails
   │  (Explanation stage — §1.10–1.12)
   ▼
Shapley attribution over Φ  →  cited factors  →  template render
```

Every arrow is a named, inspectable function. No arrow is a learned black-box map.

### 1.1 Per-muscle fatigue accumulation (Appendix A.3, formalised)

Fatigue is a continuous latent driven by logged sets through the contribution map, decaying with
muscle-specific kinetics across days. We separate the **within-session** contribution (already
implemented by `SessionAccumulator`) from the **across-day** latent state (new).

**Per-set contribution.** For a completed set of exercise `e` with muscle-loading profile
`P_e = (p_{e,m})_{m∈M}` (from the KB contribution map, §2.4), actual load `ℓ`, the user's current
capacity `C_e(t)`, and set volume `v` (reps × a volume weight):

```
g_{e,m} = p_{e,m} · (ℓ / C_e(t)) · v               (per-muscle fatigue contribution)
```

This is load-relative: the same 60 kg bench means more for a 70 kg-max than a 120 kg-max user
(A.3). The session's contribution to muscle `m` is the rest-decayed sum over its sets `i` at
minutes `τ_i`, evaluated at session end `τ_end`:

```
G_m(t) = Σ_i g_{e_i,m} · exp(−κ · (τ_end − τ_i))     (within-session, κ = fatigue_rest_decay_per_min)
```

`κ` is `OPEN(fatigue_rest_decay_per_min)`, currently 0.015/min in `AccumulatorConfig`.

**Across-day accumulation + decay (the new latent — PREDICT step).** Fatigue carries between days
and recovers with a muscle-specific, per-user rate `ρ_m^u`. With ACWR modulation (§1.2) scaling how
much a given load fatigues when chronic load is low:

```
f_m(t) = clip_{[0,1]}(  f_m(t−1) · exp(−ρ_m^u · Δday)  +  ψ(ω_m(t)) · G_m(t)  )
```

where `Δday` is the integer days since the muscle was last loaded and `ψ(·)` is the ACWR
accumulation modulator (§1.2, §2.3): `ψ ≥ 1` when chronic load is low (same volume fatigues
more), `ψ → 1` in the healthy band. The exponential-decay form makes `ρ_m^u` literally a recovery
time-constant (half-life `ln2 / ρ_m^u` days), which is what the hierarchical pooling estimates.

**Performance-residual correction (CORRECT step — Part I §15 R10).** The recurrence above
is the *predict* step of a filter, not the final estimate. Treated as a pure computed accumulator,
`f_m` has no observable and leaves `ρ_m^u` weakly identified (the §13 open risk). Instead `f_m` is a
**filtered latent**: each logged set yields a *performance residual* that corrects the prediction —
structurally the same predict/correct pattern as the sleep-need estimator (§1.5).

Forward (observation) model. Momentary capacity of muscle `m`'s exercise at minute `τ`:

```
C_eff = C_e(t) · (1 − f_m(t)) · (1 − G_m(τ)) · R(t) · η ,    η ~ N(1, σ_η²)
```

`C_e` is slow capacity (§1.3); `G_m(τ)` the computed within-session accumulation so far (known);
`R(t)` systemic recovery (§1.6, known input). For a prescribed load `ℓ` and intensity ratio
`q = ℓ / C_eff`, a monotone effort link predicts performance `ŷ` (R5/R9-consistent: a population-fit,
pooled monotone map, **not** a hand-set coefficient). **Two precision-weighted observation channels**
realise the §2.7 objective/subjective fusion:

```
work residual:  ε_work = (reps·load)_actual − E[reps·load | prescription]    (objective, tight σ)
RPE  residual:  ε_rpe  = RPE_actual − ŷ_RPE                                   (subjective, wide σ)
```

Worked example: prescribe a reduced `6×20 kg`, the user completes `12×20 kg` ⇒ large positive
`ε_work` ⇒ momentary capacity was higher than believed ⇒ **lower the fatigue belief**; "followed the
suggestion, felt too easy" drives the same direction through `ε_rpe`. Scalar EKF update per muscle
(linearise `ŷ` at the current estimate, `H = ∂ŷ/∂f_m`, with the **sign fixed by the R5 monotone
constraint** so a residual can never move fatigue the wrong way):

```
K = P·H / (H²·P + σ_obs²) ;    f_m ← clip_{[0,1]}(f_m + K·ε) ;    P ← (1 − K·H)·P
```

Identifiability — the **timescale + observability firewall.** A single residual carries one degree of
freedom, so within a session only `f_m` is free to absorb it: `R(t)` is held fixed from the morning
wearables (R3) and `C_e` is slow (revised only on the end-of-session pass, §1.3). Genuine capacity
loss therefore surfaces on the *slow* channel over weeks; transient fatigue on the *fast* one — no
joint inference, no competing latents. Note `G_m` is computed from the **actuals**: the 12 reps just
performed add within-session fatigue going forward even as the across-day belief drops, and the
composition `(1−f_m)(1−G_m)` carries both effects without conflict.

Regime changes (injury/illness) are caught by **BOCD on the residual stream (R8)**, not by hand-tuned
inflation; the injury flag is corroborating evidence. **Planning mode** (empty session-progress, no
fresh set) runs **predict only** — the correct step is skipped until the first set is logged. *Scope
guard (locked decision #10):* the residual updates *estimation* only; the decision stays the
glass-box minimal-action selector on the posterior **mean** (no variance-driven controller), and the
filter internals (`ε`, `σ`, gain `K`, posterior shifts) are **never** surfaced to the user — only the
suggestion's decision trace is.

> **DIVERGENCE D1 (flag).** The codebase implements `G_m(t)` (within-session, `accumulator.py`)
> but has **no across-day `f_m(t)` latent** and no correct step: fatigue is recomputed from scratch
> each session. The across-day recurrence (predict), the performance-residual filter (correct, R10),
> `ρ_m^u`, and `ψ(ω_m)` are all new. Part I §4 Layer 3 / §15 R1+R10 require them; they are
> currently absent. See §6.

### 1.2 ACWR derived signal and the accumulation modulator

Acute-to-chronic workload ratio per muscle, on rolling windows (locked decision #5):

```
acute_m(t)   = Σ_{k=0}^{6}  L_m(t−k)               (7-day load sum)
chronic_m(t) = (1/4) · Σ_{k=0}^{27} L_m(t−k)        (28-day mean, scaled to 7-day units)
ω_m(t)       = acute_m(t) / max(chronic_m(t), ε)
```

`L_m(t)` is total volume load on muscle `m` on day `t` (Σ over sets of `ℓ·v·p_{e,m}`). Healthy
band ≈ `[0.8, 1.3]` (Part I §4 Layer 2). The accumulation modulator is monotone
decreasing in `ω` (low chronic load ⇒ underprepared ⇒ amplify):

```
ψ(ω) = 1 + λ_acwr · max(0, ω_lo − ω)               with ω_lo = 0.8,  λ_acwr = OPEN(acwr_gain)
```

This realises the §8 interaction primitive "ACWR scales fatigue accumulation" as a *modulation*,
not an additive penalty.

> **GAP G1.** ACWR is not computed anywhere in the code. Required by Part I §4 Layer 2.

### 1.3 Detraining decay of capacity (Appendix A.3, formalised)

Capacity itself decays under detraining after a grace period, with the two-component
(neuromuscular fast + strength slow) form already in `UserParameterModel._decay_multiplier`,
plus an independent aerobic schedule:

```
Δ = max(0, days_since_trained(e) − G)              G = detraining_grace_days (≈7)
ξ_strength(Δ) = α · exp(−ρ_nm · Δ) + (1−α) · exp(−ρ_str · Δ)
C_e(t) = C_floor·C̄_e + (1 − C_floor)·C̄_e · ξ_strength(Δ)
A(t)   = A_floor·Ā  + (1 − A_floor)·Ā · exp(−ρ_aer · Δ_cardio)
```

`C̄_e` is the trained baseline; `α = neuromuscular_fraction`, `ρ_nm, ρ_str, ρ_aer`,
`C_floor`, the grace `G` are all `OPEN(...)` (values live in `UserParamConfig`). This component
is **reusable as-is** from the current code; only the aerobic line `A(t)` is partially new (the
code decays a `cardio_capacity` scalar but does not yet expose `A` as the PB-relative axis of
§1.6).

### 1.4 Hierarchical pooling of per-muscle recovery rates

The `ρ_m^u` cannot identify from sparse logs if fit independently (Part I §7). We pool
them in a three-level additive (log-space) hierarchy, so each muscle's rate borrows strength from
its class and from the user's global recovery:

```
log ρ_m^u  =  γ_u  +  c_{class(m)}  +  δ_{m}^u
```

- `γ_u` — **personal global recovery factor** (one scalar per user). Prior `γ_u ~ N(0, σ_γ²)`.
- `c_{class(m)}` — **muscle-class offset**, shared across users. Classes partition `M` into
  `{large_compound_mover, small_isolator, core}` (large movers recover slower ⇒ smaller `ρ`).
  These are population constants with a prior `c_class ~ N(μ_class, σ_class²)`; `μ_class` is the
  population mean log-rate per class.
- `δ_m^u` — **small personal per-muscle deviation**, tightly shrunk: `δ_m^u ~ N(0, σ_δ²)` with
  `σ_δ ≪ σ_γ`, so an individual muscle only departs from `γ_u + c_class` under strong evidence.

**Estimation (observable via R10 — closes the §13 open risk).** Because `f_m` is now a *filtered*
latent (§1.1), its **corrected** posterior gives `ρ_m^u` a real observable: across a rest gap with no
intervening load, the discrepancy between the predicted decay `f_m·exp(−ρ_m^u·Δ)` and the corrected
`f_m` at the next loading is the **rest-gap innovation** that updates the rate. This replaces the
hand-derived ratio `ρ̂ = −ln(f_m(t₂)/f_m(t₁))/Δ` that an *unobserved* latent would have forced (and
which Part I §13 flagged as weakly identified). The innovations feed a partial-pooling
online-Gaussian update with forgetting; regime changes are handled by **BOCD (R8)**, not posterior
inflation. The pooling means `γ_u` moves first (cheap, well-identified), `δ_m^u` last.

> **DIVERGENCE D2 (flag).** The code's detraining uses **global, non-personalised** decay rates
> from `UserParamConfig`; there is no `ρ_m^u`, no class hierarchy, no recovery-rate learning.
> decision #7 and §13 require hierarchical pooling of per-muscle recovery rates. The exact
> class partition above is a proposal — Part I §13 lists "exact muscle-class prior
> structure" as open. Tagged `OPEN(muscle_class_partition)`, `OPEN(σ_γ, σ_class, σ_δ)`.

### 1.5 Sleep-need estimator — Kalman state-space (Appendix A.1, refactored)

Sleep need is **estimated, never controlled** (no exploration; recovery is the supervising
outcome, not a reward — `SLEEP_NEED_SPEC.md` §2). Part I A.1 *selects the Kalman
state-space form* and explicitly **reparameterises away from** "regress recovery on sleep then
invert `h* = (r*−β₀)/β₁`", because dividing by the weakly-identified slope `β₁` is numerically
jittery.

**Latent state.** `z(t) = [level ℓ(t), seasonal Fourier coeffs a_1,b_1,…,a_K,b_K]`.
Sleep need on cycle-day `c(t)`:

```
s_u(t) = ℓ(t) + Σ_{k=1}^{K} [ a_k cos(2πk c(t)/P) + b_k sin(2πk c(t)/P) ]
```

**Process model (random walk + static seasonal):**

```
ℓ(t) = ℓ(t−1) + w_ℓ,     w_ℓ ~ N(0, q_ℓ)           (slow drift in baseline need)
a_k, b_k:  random-walk with tiny process noise q_s  (seasonal shape ~static once learned)
```

**Measurement.** Each day we observe hours slept `h(t)` and morning recovery `r(t)`. Form the
one-step recovery **prediction** from hours actually slept and the current need estimate:

```
r̂(t) = r* + β₁ · ( h(t) − s_u(t|t−1) )
```

then correct the state by the innovation `(r(t) − r̂(t))` scaled by the Kalman gain `K(t)`:

```
z(t|t) = z(t|t−1) + K(t) · ( r(t) − r̂(t) )
K(t)   = Σ(t|t−1) Hᵀ ( H Σ(t|t−1) Hᵀ + σ_r² )⁻¹
```

where `H = ∂r̂/∂z = β₁ · [1, cos(2π·1·c/P), sin(…), …]` (the seasonal basis row, scaled by `β₁`).
This **never divides by `β₁`**: the seasonal component *predicts* the luteal dip lag-free instead
of chasing it, and `β₁` is a fixed population-anchored gain (strong prior, partial pooling; #7).

**Adaptation — Bayesian Online Changepoint Detection (locked decision #12; Part I §15
R8).** The principled adaptation mechanism is BOCD (Adams & MacKay 2007, arXiv:0710.3742): we
maintain a posterior over run-length `r_t` (time elapsed since the last regime change) and, when
the posterior probability of a change point exceeds a detection threshold `θ_cp`, reset the
Kalman covariance to accelerate re-convergence. Concretely, a BOCD message-passing step runs
alongside the Kalman update each day:

```
P(r_t | x_{1:t})  ∝  P(x_t | r_t, x_{r_t})  ·  P(r_t | r_{t−1})
```

where the hazard function `h` (constant `= 1/λ_cp`, `OPEN(cp_hazard_rate)`) governs the expected
regime length. A detected change resets `Σ(t|t)` to its prior; gradual drift continues to be
absorbed by the random-walk process noise `q_ℓ`. **The injury/illness flag is corroborating
evidence** — it may increase `h` locally — but regime detection no longer depends on it. This
is principled probabilistic inference, not hand-tuned inflation.

`OPEN(cp_hazard_rate, cp_detection_threshold)`

**Selection & benchmarks.** `kalman` is selected over `{sign, proportional, hours-unit, geometric,
geometric-smooth}` (benchmarks in `results/`); the responsiveness-vs-smoothness trade-off is itself
an evaluation point (A.1), so average error alone does not decide it.

> **DIVERGENCE D3 (flag — important).** The implemented `OutcomeThresholdEstimator`
> (`user_params/outcome_threshold.py`) is the **regress-then-invert** form A.1 rejects: its
> `threshold(context)` computes `(target − β₀ − context)/β₁`, dividing by the slope. It mitigates
> the jitter with a very strong slope prior, but it is *not* the selected Kalman state-space with a
> `[level, seasonal]` latent. To honour Part I A.1 this component must be refactored to
> the state-space form above. The cyclical Fourier modulation, partial-pooled `β₁`, forgetting and
> inflation machinery are reusable; the *parameterisation* changes. See §6.

### 1.6 Cycle modulation, systemic recovery, aerobic axis

**Cycle modulation.** A single periodic context modifier (low-order Fourier, `K=2` harmonics by
default) on the contested thresholds, with a deliberately **weak** prior so the personal posterior
dominates (#7). It is created automatically iff the domain declares a `Cyclical` feature
(`cycle_fraction`, period normalised to 1.0 so the basis generalises across cycle lengths). Two
roles, both already structurally present in `ContextModifier`:
(i) it shifts the sleep-need seasonal term (§1.5); (ii) via the §8 primitive "phase scales the
sleep→recovery relationship", it scales the cost of a given sleep debt in `R(t)` (§ below). The
cycle modifier is **predictive**: once learned it raises the threshold *before* the luteal dip.

**Systemic recovery `R(t)`.** A continuous latent in `[0,1]` aggregating the recovery-relevant
deviations, with phase-scaled sleep cost. The structural form is:

```
R(t) = σ(  f_0
         + f_sleep( m_phase(c(t)) · Δ_sleep(t) )
         + f_hrv( Δ_hrv(t) )
         + f_rhr( Δ_rhr(t) )
         + f_strain( strain(t) )
         + f_ill( illness(t) ) )
```

**Under locked decision #13 (Part I §15 R9)**, the shape functions `f_x` are **not**
hand-fixed linear coefficients — they are population-level **monotone-constrained GA2M /
Explainable Boosting Machine** terms (Khosravi et al., UAI 2012 for monotonicity basis), fit at
population scale and **personalised** through the hierarchical partial-pooling offsets of R2
(never fit per user, because per-user data is too sparse). Each `f_x` is monotone in the declared
direction (sign-constrained, R5). The previous fixed-`β` linear form is the special case where
all `f_x` are linear; R9 generalises to arbitrary monotone shapes while preserving glass-box
legibility and exact Shapley attribution. `σ` squashes to `[0,1]`; `m_phase(c)` is the cycle
modulation factor (≥1 in luteal for a phase-sensitive user). Missing channels drop out (their
`Δ` is null ⇒ term omitted; graceful degradation, A.6).

`OPEN(ebm_population_training_data, ebm_feature_monotone_directions, ebm_personalisation_offset_form)`

**Aerobic / cardiovascular axis `A(t)`.** Distinct from muscular fatigue (Part I §4
Layer 3). `A(t)` is the user's PB-relative aerobic capacity, decayed by detraining (§1.3) and
revised upward when a session demonstrates higher sustainable output. Aerobic *demand* of a
planned session is computed PB-relative (§1.9): a 7 km run is scored against the user's demonstrated
5 km PB pace, scaled to distance.

> **GAP G2 / OPEN.** Part I §13 lists the aerobic capacity model and PB-relative demand
> as open. This spec fixes the *interface* (`A(t)`, `d_aer(I)`) and the detraining schedule;
> the capacity-update law and the PB→demand scaling curve are `OPEN(aerobic_capacity_model)` and
> `OPEN(pb_relative_demand_curve)`. `R(t)` as a unified latent is also new — the code currently
> carries the constituent deviations but never combines them into one `R(t)`.

### 1.7 The readiness vector function

Readiness is a **vector**, one value per muscle group plus the systemic/aerobic axes (locked
decision #8). Per muscle:

```
r_m(t) = g(R(t), f_m(t), m_phase(c(t)))
       = R(t) · (1 − f_m(t)) · h_phase(c(t))
```

`h_phase ∈ (0,1]` is a phase readiness factor (≤1 in luteal for a phase-sensitive user; `≡1` for
users with no cycle). The product form makes the three influences legible and separable for
attribution: systemic state gates everything, local fatigue subtracts locally, phase trims.
Aerobic readiness `r_aer(t) = R(t) · a_norm(A(t))`. A **derived global readiness** for
whole-session decisions (e.g. DEFER):

```
R̄(t) = min( w_sys·R(t),  min_{m∈M_session} r_m(t),  r_aer(t) )
```

i.e. the session is only as ready as its weakest demanded axis. `w_sys` is `OPEN(global_readiness_weights)`.

> **GAP G3.** No `readiness_m` / `R̄` function exists in code. Required by Part I §4
> Layer 4 and #8. The functional form above is a proposal consistent with the invariants;
> the exact `g` and the aggregation in `R̄` are `OPEN`.

### 1.8 Demand-vs-readiness decision rule; minimal action under guardrails

For each planned item `I` (an exercise+set, or a cardio bout) the ontology yields a **demand
vector** `d(I) = (d_m(I))_{m∈M}` and `d_aer(I)` (§2.4–2.5). The decision overlays demand on
readiness and acts only where demand exceeds readiness (Part I §6):

```
mismatch_m(I) = d_m(I) − r_m(t)            (and mismatch_aer = d_aer(I) − r_aer(t))
```

**Action space** (locked decision #6): `INTENSITY` (≈ reps/pace), `VOLUME` (≈ sets/weight),
`SWAP` (substitute via ontology), `DEFER` (push the session). Each magnitude is bounded and
individually attributable.

**Minimal-action selection.** Let `m⁺(I) = max(max_m mismatch_m(I), mismatch_aer(I))` be the
dominant mismatch. The engine selects the **least-disruptive** action that brings projected demand
within readiness, subject to hard guardrails. Define a total preorder on actions by disruption
(KEEP ≺ INTENSITY ≺ VOLUME ≺ SWAP ≺ DEFER, and within a kind, smaller magnitude ≺ larger):

```
a*(I) = argmin_{a ∈ A}  disruption(a)
        s.t.   projected_mismatch(I, a) ≤ 0        (soft feasibility)
        and    a satisfies all hard guardrails γ ∈ Γ   (§2.6)
```

`projected_mismatch` recomputes `d(I)` after applying `a` (a reduced intensity lowers `d_aer` and
`d_m` for that item; a swap substitutes a lower-difficulty item's demand; defer sets demand to 0
for today and projects recovery forward). If no soft action achieves feasibility, escalate one
disruption level; DEFER is always feasible and is the terminal fallback. Ties broken toward the
lower-magnitude action. This is **glass-box and deterministic** — no learned policy, no
exploration (locked decision #10).

**Projection = the two modes (locked decision #11).** The same selector runs in both modes; the
only difference is the state it conditions on:
- *Empty session-progress* ⇒ **daily/pre-session planning**: project the whole plan forward
  assuming each suggested `a*` executes (thread `f_m` through the plan via the accumulator's
  forward projection).
- *Non-empty session-progress* ⇒ **live per-set correction**: recompute `f_m(t)` from the actuals
  logged so far, then select `a*` for the next set.

> **GAP G4.** This selector does not exist in code; the present `inference.py` calls a bandit to
> produce a continuous adjustment, then clamps it. The whole readiness-vs-demand minimal-action
> machinery is new and is the core of locked decision #10. See §6.

### 1.9 Demand computation (including PB-relative aerobic)

Strength demand of an item is its planned relative intensity × its contribution profile:

```
d_m(I) = clip_{[0,1]}( π(I) · p_{e,m} )            π(I) = planned_intensity (relative to C_e)
```

Aerobic demand is PB-relative: for a cardio bout of distance `D` at planned pace `v`, against the
user's demonstrated PB pace `v_PB` at reference distance `D_PB`:

```
d_aer(I) = Φ_aer( v / v_PB ,  D / D_PB )           Φ_aer = OPEN(pb_relative_demand_curve)
```

monotone increasing in both arguments (a longer or faster effort demands more). Reasons stack
(legs under-recovered *and* aerobic demand above PB) and all dominant ones are cited (§1.10).

### 1.10 Attribution — exact Shapley over the factor set

For each decision, compute every factor's marginal contribution to the chosen action via **exact
Shapley** (locked decision #3; cheap with <10 dominant factors, principled for interactions —
Part I §9). The **factor set** `Φ` is the named, legible quantities feeding the decision:

```
Φ = { Δ_sleep, Δ_hrv, Δ_rhr, strain, illness,           (systemic recovery drivers)
      f_m for each demanded m, ω_m,                       (local fatigue + ACWR)
      cycle_phase, A/PB-aerobic, nutrition,               (phase, aerobic, context)
      guardrail_γ for each fired guardrail }               (hard constraints)
```

**Characteristic function.** `ν(S)` = the action-relevant scalar (the dominant projected mismatch
`m⁺`, signed toward the action) produced when only the factors in coalition `S ⊆ Φ` are at their
actual values and `Φ∖S` are held at their neutral/baseline values (threshold met, fatigue at
rest, healthy ACWR, neutral phase). The Shapley value of factor `k`:

```
ϕ_k = Σ_{S ⊆ Φ∖{k}}  [ |S|! (|Φ|−|S|−1)! / |Φ|! ] · ( ν(S∪{k}) − ν(S) )
```

Exact enumeration over `2^{|Φ|}` coalitions is tractable because we attribute only over the
**dominant factors** (those with non-negligible raw deviation; typically <10). **Counterfactual
deltas** `ν(Φ) − ν(Φ∖{k})` are computed as a cheaper baseline to compare Shapley against
(Part I §9). Crucially, *the same counterfactual quantity that selects what to cite is
what the ablation test perturbs* — one mechanism, two ends (§9, §1.12 of this spec / evaluation).

**Group-Shapley for correlated factors (locked decision #13; Part I §15 R9).** When the
GA2M/EBM shape functions share correlated inputs — sleep and HRV both drive `R(t)`; per-muscle
fatigues cluster — standard per-feature Shapley splits credit arbitrarily across correlated
variables. We therefore compute **group-Shapley** (Bosschieter et al., arXiv:2506.19937), grouping
correlated inputs at attribution time:

```
Φ_groups = { {Δ_sleep, Δ_hrv, Δ_rhr} → "systemic recovery",
             {f_m : m ∈ M_session}     → "local fatigue (per muscle)",
             other singletons }
```

Group Shapley values satisfy efficiency and symmetry; each group's aggregate credit is then
distributed across its members by within-group marginals. The per-user phrase template receives
both the group total and the dominant within-group driver. *This does not change the attribution
algorithm for singletons or guardrails — those remain standard Shapley.*

**Selection of cited factors.** Cite factors (or factor groups) whose `|ϕ_k|` (or group `|Φ_g|`)
exceeds a threshold `θ_cite`; rank the rest; legitimately **discard** weak ones (e.g. nutrition
just below target while luteal + poor sleep dominate). `θ_cite` is `OPEN(citation_threshold)`.

> **DIVERGENCE D4 (flag).** No Shapley anywhere. Current attribution is read off bandit linear
> weights (`inference._justify`). decision #3 mandates exact Shapley over the factor set.
> New module required. See §6.

### 1.11 The decisive-voice rule at the guardrail seam (Appendix A.5)

With the bandit removed, the archived three-voice taxonomy (`archive/REC_ENGINE_SPEC.md` §6:
BANDIT / ADVISORY_RULE / HARD_CONSTRAINT) **collapses to two voices**:

| Voice | Source | Decisive when |
|---|---|---|
| `SOFT_POLICY` | the readiness-vs-demand minimal-action selector (§1.8) | no guardrail fires |
| `HARD_CONSTRAINT` | a guardrail `γ ∈ Γ` (§2.6) fires and forces/forbids an action | a guardrail fires |

**The rule (binding, A.5).** When a hard guardrail overrides the soft recommendation, the
explanation **must attribute to the guardrail**, not to the soft score's would-be drivers. In
Shapley terms, the fired guardrail enters `Φ` as a factor whose presence *saturates* `ν` (it sets
the action), so its `ϕ_γ` dominates by construction; the soft drivers are demoted to
"would otherwise have…" context and must **not** be presented as the cause. This forbids the exact
"attribution lie" the archived bandit code committed (reading attribution off the soft model after
the safety layer overrode it).

> **DIVERGENCE D5 (flag).** The current `SafetyConstraintLayer` treats the rule engine as an
> *advisory direction signal feeding the bandit* and clamps the bandit afterwards — the rule
> engine never decides. Under locked decision #10 the rule/guardrail layer is one of only two
> voices and is *decisive* when it fires. The seam moves. See §6.

### 1.12 Template rendering (locked decision #9)

A deterministic template fills from the structured decision trace — a **pure renderer with zero
decision authority** (Part I §9). It cannot hallucinate a reason absent from the trace;
this is *more* defensible than an LLM. The existing `NLGrammar` is the seed and is largely
reusable, but its inputs change: it currently renders fired *rule names*; it must instead render
the **ranked Shapley contributions** and the **decisive voice**. Grammar:

```
<session>  ::= <opener> <overall_direction> <rationale> [<phase_note>] [<encouragement>]
<rationale> ::= join("and", top-k cited factors rendered via their phrase template)
```

Each factor carries a phrase template that references the **raw measurement and its
context-adjusted threshold** (interpretability principle A.2: adjust thresholds, never feature
values) — e.g. "your HRV of 55 ms is below your cycle-adjusted threshold of 60 ms". When the
decisive voice is `HARD_CONSTRAINT`, the opener/overall direction are driven by the guardrail
phrase (A.5).

> **NOTE.** `NLGrammar` rendering from a trace is sound; the rewire is from `rules_fired` →
> `Explanation.contributions` (§3 data model). Low risk, mostly mechanical.

---

## 2. Knowledge-base declarative schema

The KB is **declarative data**; the engine is fixed, science-agnostic machinery (invariant 3,
locked decision #2). Experts edit relationships, monotonicity constraints, interaction
modulations, decay kinetics, guardrails, and the activity ontology **without touching code**. The
schema is a *constrained, typed* declarative form with **monotonicity and interaction as
first-class primitives** — expressive enough for the concepts we need, restricted enough to
guarantee interpretability and safety. It is **not** a Turing-complete rule engine; the
expressiveness/editability boundary is a defended design decision (Part I §8). The
existing `fyp_framework.dsl` (`Domain`, `Feature`, `Cyclical`, `ThresholdSpec`,
`FeatureRelationship`, `Item`/`ItemRef`) is the seed; the additions below are the deltas needed to
reach the §8 expressiveness floor.

### 2.1 Typed feature & threshold primitives (existing, reused)

Reused verbatim from `dsl/features.py` and `dsl/domain.py`:

- `Continuous(name, min, max, units, history, trend, baseline, vocabulary)` — numeric scalar; an
  optional ordered `BucketVocabulary` gives named ordinal labels with population-default
  cut-points. **Ordinality is itself a monotonicity statement** (labels are a monotone partition).
- `Categorical(name, categories, multiple)` — discrete / set-valued.
- `Cyclical(name, period)` — first-class circular context variable (never bucketised); drives the
  Fourier modulators (§1.5–1.6).
- `PerCategory(name, categories, value)` — cross-product, e.g. `fatigue` per muscle group.
- `ThresholdSpec(feature, base, lower, upper, adverse, units, outcome, outcome_target,
  outcome_slope, …)` — a personalisable physiological threshold owned by the User Parameter Model;
  `adverse ∈ {below, above}` declares the *direction of harm* (a monotonicity fact). The
  `outcome`-driven fields express "this threshold is learned by inverting a measured outcome"
  (sleep need ← recovery) and feed the estimator of §1.5.

### 2.2 Monotonicity as a first-class primitive (NEW)

decision #2 and §8 require monotonicity as a first-class primitive. The DSL currently
encodes monotonicity only *implicitly* (ordinal vocabularies; `ThresholdSpec.adverse`). We add an
explicit, expert-editable constraint that the engine enforces and that the attribution can read:

```
Monotonic(
    driver:  feature-or-latent id,        # e.g. "Δ_sleep", "f_legs", "omega_legs"
    target:  decision-or-latent id,        # e.g. "R(t)", "intensity_action", "fatigue_accum"
    sign:    +1 | −1,                      # +1: more driver ⇒ more target
    strength_prior: weak | strong          # prior on the learned coefficient magnitude
)
```

**Engine obligations.** (i) Any learned coefficient on `(driver→target)` is *projected* onto the
half-line of the declared `sign` (a monotone-constrained fit; coefficients that violate the sign
are clamped to 0). (ii) The Shapley characteristic function (§1.10) respects the sign, so a factor
can never be cited with a physiologically backwards direction. (iii) Guardrails (§2.6) may
reference monotone facts ("intensity must not *increase* when `f_m` is very-high"). This makes the
`β` weights of `R(t)` (§1.6) and the `ψ(ω)` modulator (§1.2) declarative and sign-constrained
rather than free.

> **GAP G5.** No explicit `Monotonic` primitive exists; `adverse` and ordinal vocabularies are the
> only current carriers. Required by decision #2/§8. Proposed above.

### 2.3 Interaction modulation as a first-class primitive (existing core, extended)

The two §8 interaction primitives are *modulations* (one factor scaling another's effect), which a
naive additive model cannot represent:

1. **Phase scales the sleep→recovery relationship** (same sleep debt costs more recovery in luteal
   for a phase-sensitive user) — realised by `m_phase(c)·Δ_sleep` in `R(t)` (§1.6) and by the
   seasonal term in the sleep-need state (§1.5).
2. **ACWR scales fatigue accumulation** (same load fatigues more when chronic load is low) —
   realised by `ψ(ω_m)·G_m` in `f_m(t)` (§1.1–1.2).

The DSL seed is `FeatureRelationship(source, targets, prior_strength)` — an expert hint that
`source` *modulates* `targets`' thresholds, which becomes a weak (declared) or strong (undeclared)
prior on the modifier amplitude in the User Parameter Model. We extend it to a typed `Modulation`
that also names the *modulated relationship* (not just a threshold), so it can scale a latent-state
coefficient, not only a threshold shift:

```
Modulation(
    modulator: context feature id,          # e.g. "cycle_fraction", "omega_legs"
    edge:      (driver, target) pair,        # the relationship being scaled, e.g. (Δ_sleep, R)
    form:      cyclical(K) | linear,         # basis; cyclical ⇒ low-order Fourier
    prior_strength: weak | strong            # weak ⇒ posterior dominates (contested science, #7)
)
```

`form=cyclical(2)` reuses the existing `ContextModifier` Fourier machinery. The cycle modulators
get `weak` priors (the cycle science is contested ⇒ personalisation does the work, #7); ACWR gets
a `strong`-ish prior anchored to the population `λ_acwr`.

> **NOTE / minor divergence D6.** The current `FeatureRelationship` modulates *thresholds* only.
> Scaling a *latent-state coefficient* (e.g. the `Δ_sleep→R` edge) needs the `edge`-typed
> `Modulation` above. The Fourier substrate is reusable; the binding target generalises.

### 2.4 Activity ontology — contribution map (existing, reused)

What an exercise *loads* and how much. In the DSL this is `Item.fatigue_cost: dict[muscle→share]`
(e.g. bench → `{chest:0.18, triceps:0.10, shoulders:0.08}`), plus `properties` (primary muscle,
movement type, planned volume, planned intensity). Population defaults live in the KB; the User
Parameter Model personalises per-exercise capacity `C_e`. The contribution shares `p_{e,m}` of
§1.1 are exactly these `fatigue_cost` values (re-normalised to a profile).

> **OPEN.** Part I §13 lists "confirm the exercise→muscle contribution weights" as open.
> The current fitness library (`domains/fitness/domain.py`) gives plausible defaults; they need
> sign-off / sourcing for the Methodology. Tagged `OPEN(contribution_weights)`.

### 2.5 Activity ontology — demand map & swap relations (extend)

An exercise both *causes* fatigue (contribution) **and** *demands* readiness (demand map). The
demand map is the dual the code currently lacks as an explicit object:

```
DemandMap(item):
    d_m  = planned_intensity · contribution_share_m        # strength demand, §1.9
    d_aer = Phi_aer(planned_pace / pb_pace, distance / pb_distance)   # aerobic demand, §1.9
```

**Swap relations + relative difficulty** are present as `Item.alternatives: tuple[ItemRef]`, where
`ItemRef(item_id, relation ∈ {alternative, easier, harder, replacement, …}, weight)` and `weight`
is the relative difficulty/suitability. The SWAP action (§1.8) dereferences these: a swap replaces
the item's demand vector with the alternative's, scaled by `weight`. This is a real shared
dependency (it powers per-muscle ACWR *and* swap actions — Part I §5): build once.

> **GAP G6.** `DemandMap` is implicit (the code derives a per-set adjustment, never an explicit
> demand vector). It must become a first-class, KB-derived object to drive §1.8. Swap relations
> exist (`ItemRef`); the aerobic demand half is `OPEN(pb_relative_demand_curve)` (§1.6).

### 2.6 Guardrail catalogue (NEW, first-class)

Hard safety constraints, **independent of the soft scoring**, that can force or forbid an action
(the `HARD_CONSTRAINT` voice, §1.11). Declarative and expert-editable:

```
Guardrail(
    id: str,
    when:   predicate over labels/latents,    # e.g. fatigue[m]=="very_high" AND intensity in {high,very_high}
    forbid: set of (action_kind, magnitude≥),  # actions made infeasible
    force:  optional action,                   # an action made mandatory (e.g. REDUCE.SIGNIFICANT)
    severity: safety_critical | advisory
)
```

`safety_critical` guardrails cannot be overridden and their boundaries are *frozen* by the
estimator (never personalised below the safe line). The seed exists: `@safety_critical` super
rules (e.g. `overload_risk`) and `safety_critical_boundaries` on vocabularies. The change is to
lift them out of the bandit-advisory framing into the decisive `Γ` set consumed by §1.8/§1.11.

> **OPEN.** Part I §13 lists "guardrail catalogue" as open. This spec fixes the *schema*;
> the *catalogue contents* (which constraints, at what thresholds) are `OPEN(guardrail_catalogue)`
> and must be authored with domain sign-off.

### 2.7 Objective–subjective fusion (make explicit — Part I §13)

Wearable signals (sparse, reliable) and RPE/soreness (dense, noisy, gameable) must be fused
explicitly. Schema-level: each observable carries a `reliability` prior; in `R(t)` and in the
recovery-rate observations (§1.4), subjective channels enter with a **down-weighted, partially
pooled** precision relative to objective channels, and a subjective reading that contradicts a
reliable objective one is shrunk toward the objective. This is part of the contribution and must be
stated, not buried.

> **OPEN.** `OPEN(obj_subj_fusion_weights)` — the exact precision ratio / pooling is unspecified in
> Part I §13. Schema hook defined; constants open.

---

## 3. Software architecture

### 3.1 Module map (target) and mapping onto `fyp_framework`

The engine is a fixed pipeline of single-responsibility components consuming a `Domain` (the KB).
Below, **reuse** = keep largely as-is, **rewire** = same code, new inputs/outputs, **new** = does
not exist, **retire** = remove from the decision path (bandit).

| Target component | Responsibility (§) | Existing module | Status |
|---|---|---|---|
| `dsl/` (KB schema) | typed declarative KB (§2) | `dsl/` | reuse + extend (`Monotonic`, `Modulation`, `DemandMap`, `Guardrail`) |
| Ontology service | contribution + demand maps, swaps (§2.4–2.5) | `dsl/items.py`, fitness `domain.py` | rewire (demand map made explicit) |
| User Parameter Model | slow params; thresholds; capacity + detraining (§1.3) | `user_params/model.py` | reuse |
| Recovery-rate pooler | hierarchical `ρ_m^u` (§1.4) | — | **new** |
| Sleep-need Kalman | state-space estimator (§1.5) | `user_params/outcome_threshold.py` | refactor (regress-invert → state-space) |
| Latent-state estimator | `f_m(t)`, `R(t)`, `A(t)`, ACWR (§1.1–1.2,1.6) | `accumulator/` (within-session only) | rewire + **new** across-day state |
| Readiness builder | `r_m`, `R̄`, `r_aer` (§1.7) | — | **new** |
| Decision engine | demand overlay + minimal action under guardrails (§1.8) | `rule_engine/`, `inference.py` | **new** (rule engine demoted to guardrails) |
| Guardrail layer | decisive `HARD_CONSTRAINT` voice (§2.6, 1.11) | `safety/layer.py` | rewire (advisory→decisive) |
| Attribution | exact Shapley + counterfactual baseline (§1.10) | `inference._justify` | **new** |
| Renderer | template from trace (§1.12) | `nl_grammar/grammar.py` | rewire (rules→contributions) |
| Adapter | normalise I/O, graceful nulls (§4) | `adapter/`, fitness `adapter.py` | reuse + extend |
| Service | FastAPI endpoints (§4) | `service/app.py` | rewire (bandit endpoints → glass-box) |
| Warm-start | population priors as warm data (Part I §7) | `warm_start/` | reuse (bandit store dropped) |
| Simulator | KB-independent ground truth, factor-driver `g` (§ eval) | `domains/fitness/simulator.py` | reuse + harden anti-circularity |

> **DIVERGENCE D7 (flag — structural).** `bandit/` (`ContinuousBandit`, `RewardModel`,
> Thompson sampling) is **retired from the decision path** by locked decision #10. `inference.py`
> is rebuilt around the §1.8 selector. `safety/layer.py`'s premise ("rule engine is one advisory
> feature feeding the bandit; never gates it") is inverted: guardrails are decisive. The reward
> machinery (`bandit/reward.py`, the implicit behavioural reward) has **no role** in a glass-box
> engine and is removed; behavioural outcomes still update *capacity* and *recovery-rate* and
> *sleep-need* estimators, but never a policy reward.

### 3.2 Decision flow (one call)

```
ingest+normalise (adapter, nulls→None)
  → load slow params (UPM: thresholds, C_e, ρ_m, sleep need, modifiers)
  → estimate latent: apply detraining → f_m(t), R(t), A(t), ω_m(t)
  → build readiness: r_m(t), r_aer(t), R̄(t)
  → for each remaining plan item I, in order:
        demand d(I) from ontology
        a*(I) = minimal action s.t. projected_mismatch ≤ 0 AND guardrails(Γ) satisfied
        decisive_voice = HARD_CONSTRAINT if a guardrail fired else SOFT_POLICY
        Φ = dominant factors; ϕ = exact Shapley(ν, Φ); cite |ϕ_k|>θ_cite
        trace = (a*, decisive_voice, ranked contributions, readings)
        project f_m forward assuming a* executes        # planning mode
  → render trace → text (template)
  → return suggestions[]
```

The decision engine is **stateless per call**; all per-user state lives in the component stores
(UPM bundle, latent-state store), rehydrated from the DB per request (as the service already does).

### 3.3 Data model (persisted)

Per-user persisted state (SQLite via the existing `service/db.py`, extended):

- `UserParameters` (reuse): `base_thresholds`, `capacity_baseline`, `capacities`,
  `cardio_capacity{_baseline}`, `modifiers{source→target}`, `outcome_estimators` (→ Kalman state
  after refactor), `last_session_day{muscle}`, `last_cardio_day`.
- `RecoveryRateState` (**new**): `γ_u`, `{δ_m^u}`, and the online sufficient statistics for the
  pooled fit (§1.4); class offsets `c_class` live in the population prior.
- `LatentState` (**new**): last `f_m(t)` per muscle, last `R(t)`, `A(t)`, and the rolling load
  windows (7-day, 28-day) per muscle for ACWR.
- `Interaction` log (reuse `db.record_interaction`, extend): per suggestion store the action, the
  decisive voice, and the **serialised `Explanation`** (contributions with signed magnitudes) — so
  attribution fidelity is auditable post-hoc and the ablation test can replay.

Population priors (warm-start artefact, reuse `warm_start/`): the `UserParameters` population
bundle + the recovery-rate class offsets + the Kalman seasonal/level priors. The bandit population
store is dropped.

### 3.4 Domain independence

The engine touches no fitness column directly: it consumes the `Domain` and the typed primitives.
Fitness lives in `domains/fitness/`. The §1 generalisation (state-estimation-then-policy across
domains) is **future-work only** (Part I §1); the study domain and the frozen
domain-agnostic seam from `archive/REC_ENGINE_SPEC.md` are out of scope (Appendix B.1). We keep the
adapter/ontology seam clean enough that the future paragraph is credible, no more.

---

### 3.5 Evaluation & benchmark interface (mirrors Part I §10)

> Landed by the design owner per Part I §10 (faithfulness + black-box comparison are
> first-class). Captured here so the architecture is benchmarkable from day one, not retrofitted.

The glass-box engine is evaluated on faithfulness *and* benchmarked against the black-box
alternatives it replaces. The architecture exposes:

- **Shared decision interface.** The engine and every baseline — a deep neural recommender, a
  (deep) RL policy, and the retired contextual bandit — implement one `Recommender` protocol,
  `recommend(user_state, plan, session_progress) → suggestions[]`, over the *same* simulator
  inputs, so all are compared on identical data. Baselines are **eval-only** (`eval/`, never in
  the product path).
- **Ground truth from the simulator.** `domains/fitness/simulator.py` emits, per decision, the
  known **factor-driver vector `g`** (which factors moved the outcome, signed) and the
  **known-optimal action** under its KB-independent, anti-circular generative process. These are
  the labels for fidelity and regret.
- **Three metric families.** (i) *Faithfulness* — attribution fidelity vs `g` (top-k overlap,
  sign agreement, Spearman/Kendall) + counterfactual-ablation flip-rate; our engine is faithful
  by construction, the baselines receive post-hoc SHAP/saliency whose faithfulness is measured
  and shown to degrade. (ii) *Decision quality* — regret / agreement vs known-optimal.
  (iii) *Data-efficiency* — learning curves vs per-user observation count (the sparse-regime
  claim).
- **Determinism.** The glass-box path is deterministic (no sampling), so fidelity/ablation
  replays are exact; stochastic baselines are seeded and averaged.

`OPEN(baseline_configs)` — baseline hyperparameters and the post-hoc explainer chosen per
baseline.

---

## 4. API contracts (UI ↔ backend)

One engine, two modes, selected purely by **whether `session_progress` is empty** (locked decision
#11). The same endpoint serves both; the projection logic (§1.8) differs internally only.

### 4.1 Design

- **Transport.** JSON over HTTPS. Three endpoints: `POST /v1/recommend` (both modes),
  `POST /v1/outcome` (log actuals; per-set in live mode, end-of-session in planning),
  `POST /v1/checkin` (optional prompted confirmation — retained but no longer bandit-coupled).
- **Mode = f(session_progress).** `session_progress.completed == []` ⇒ **planning** (forward-project
  the whole plan); non-empty ⇒ **live per-set correction** (recompute from actuals, suggest next).
- **Structured-first explanations.** Every suggestion carries an `Explanation` object
  (machine-checkable contributions); the `text` is a *rendered view*, never authoritative — this is
  the design's spine (`archive/REC_ENGINE_SPEC.md` §3.6, kept; the `voice` enum is reduced to the
  two of §1.11).
- **Missing data is first-class.** Any observable may be `null`; the component operates on the
  signals it has and the attribution omits the absent factor (A.6). Errors are reserved for
  malformed/contract-violating requests (§4.5).

### 4.2 `POST /v1/recommend` — request

```jsonc
{
  "user_id": "u_123",
  "day": 412,                         // integer daily timestep (§0)
  "observations": {                   // Layer-1 observables; any may be null
    "sleep_hours": 6.1,
    "sleep_quality": 0.7,
    "hrv": 55, "hrv_baseline": 60,    // ms; backend derives hrv_pct_baseline
    "resting_hr": 58, "rhr_baseline": 54,
    "wearable": { "strain": 12.4 },   // one of epoc|trimp|strain|cardio_load; null ⇒ no cardio
    "body_temp_dev": 0.3,             // °C from baseline; cycle corroborator; nullable
    "menstrual_cycle_day": 22,        // nullable ⇒ no cycle modelling
    "nutrition": { "protein_grams": 120, "calories_deficit": -200 },
    "injury_flag": ["legs"]           // set of affected muscles; [] if none
  },
  "plan": [                           // ordered planned session items
    { "id": "set1", "exercise_id": "squat",  "planned_intensity": 0.85, "planned_sets": 4, "planned_reps": 5 },
    { "id": "set2", "exercise_id": "leg_press", "planned_intensity": 0.80, "planned_sets": 3 },
    { "id": "run1", "cardio": { "distance_km": 7.0, "planned_pace_min_km": 5.2 } }
  ],
  "session_progress": {               // EMPTY ⇒ planning; NON-EMPTY ⇒ live correction
    "completed": [
      // present only in live mode, in occurrence order:
      // { "item_id": "set1", "actual_load": 110, "actual_reps": 5, "rpe": 8, "minute": 6.0,
      //   "completed": true, "set_added": false, "set_deleted": false }
    ]
  }
}
```

### 4.3 `POST /v1/recommend` — response

```jsonc
{
  "user_id": "u_123",
  "day": 412,
  "mode": "planning",                 // "planning" | "live"   (echo of the projection branch)
  "session_decision": {               // whole-session, from global readiness R̄ (§1.7)
    "action": "PROCEED",              // PROCEED | DEFER
    "global_readiness": 0.41,
    "deferred_reason": null
  },
  "readiness": {                      // Layer-4 vector, surfaced for the UI (legibility, invariant 1)
    "systemic_R": 0.52,
    "per_muscle": { "legs": 0.30, "glutes": 0.44, "chest": 0.71, "...": 0.0 },
    "aerobic": 0.38
  },
  "suggestions": [
    {
      "item_id": "set1",
      "exercise_id": "squat",
      "action": { "kind": "REDUCE", "axis": "INTENSITY", "magnitude": "MODERATE", "value": -0.20 },
      "label": "REDUCE",              // presentation bucket
      "decisive_voice": "SOFT_POLICY",// SOFT_POLICY | HARD_CONSTRAINT  (§1.11)
      "explanation": {
        "contributions": [            // ranked by |signed_magnitude| = Shapley value ϕ_k
          { "factor": "f_legs",      "role": "FATIGUE",   "voice": "SOFT_POLICY",
            "signed_magnitude": 0.31, "phrase": "your legs are still carrying fatigue from Tuesday" },
          { "factor": "Δ_sleep",     "role": "DEVIATION", "voice": "SOFT_POLICY",
            "signed_magnitude": 0.18, "phrase": "after 6.1 h sleep, below your need of 7.4 h" }
        ],
        "discarded": [               // computed but below θ_cite (auditable; not shown to user)
          { "factor": "nutrition", "signed_magnitude": 0.03 }
        ],
        "decisive_voice": "SOFT_POLICY",
        "text": "We're easing your squats — your legs are still carrying fatigue from Tuesday and you're a little short on sleep."
      },
      "projection": {                 // planning mode: state assumed after this action executes
        "f_legs_after": 0.66
      }
    },
    {
      "item_id": "run1",
      "action": { "kind": "REDUCE", "axis": "INTENSITY", "magnitude": "SLIGHT", "value": -0.10 },
      "label": "REDUCE",
      "decisive_voice": "HARD_CONSTRAINT",
      "explanation": {
        "contributions": [
          { "factor": "guardrail:aerobic_above_pb", "role": "GATE", "voice": "HARD_CONSTRAINT",
            "signed_magnitude": 1.00, "phrase": "today's 7 k is above your 5 k PB pace" }
        ],
        "decisive_voice": "HARD_CONSTRAINT",
        "text": "We'd ease today's run — 7 k above your 5 k PB is past your safe aerobic ceiling for now."
      }
    }
  ],
  "interaction_ids": [9001, 9002],    // for correlating /v1/outcome
  "warnings": []                      // non-fatal: e.g. ["hrv missing: omitted from attribution"]
}
```

`role ∈ {DEVIATION, FATIGUE, ACCUMULATOR, GATE}` carries the factor's pipeline role (extends the
`archive/REC_ENGINE_SPEC.md` §4 taxonomy with `FATIGUE` for the across-day latent). `voice` is the
two-valued §1.11 enum. The `HARD_CONSTRAINT` example shows the **decisive-voice rule**: the
guardrail dominates `contributions` and the soft drivers are *not* presented as the cause (A.5).

### 4.4 `POST /v1/outcome` and `POST /v1/checkin`

`/v1/outcome` logs actuals and drives the *estimators* (the per-set fatigue filter §1.1, capacity,
recovery-rate, sleep-need Kalman) — **never a policy reward** (the bandit is gone). `actual_reps ×
actual_load` vs the prescription is the **objective work residual** and `rpe` the **RPE residual**
of the §1.1 correct step:

```jsonc
// request
{ "user_id": "u_123", "day": 412,
  "outcomes": [
    { "interaction_id": 9001, "item_id": "set1", "actual_load": 110, "actual_reps": 5,
      "rpe": 8, "completed": true, "soreness": 3, "minute": 6.0,
      "set_added": false, "set_deleted": false } ],
  "morning_recovery": 0.62,           // supervising outcome for the sleep-need Kalman (nullable)
  "session_end": true }               // true ⇒ run post-session slow updates
// response — DIAGNOSTIC ONLY, not user-facing coaching (see note below)
{ "updated": { "capacities": {"squat": 112.0}, "sleep_need": 7.3,
               "recovery_rates": {"legs": 0.28} },
  "changepoint": [] }                 // muscles/params where BOCD (R8) flagged a probable regime change
```

> **No-belief-surfacing guarantee.** The `/v1/outcome` response is a diagnostic/telemetry channel for
> the client's own state display and tests — it carries posterior *means* only. It must **never**
> carry residuals `ε`, posterior variances `σ`/`P`, Kalman gains, or change-point probabilities, and
> the UI must never render belief updates as coaching. Only the `/v1/recommend` decision trace
> reaches the user (locked decision #10 scope guard; §1.1).

> **Client ordering invariant — `/v1/outcome` before `/v1/recommend`.** The live session loop enforces
> a strict ordering to propagate EKF corrections (§1.1/R10) into the next recommendation:
> 
> ```
> /v1/recommend (empty session_progress)
>   ↓ [user completes set]
> /v1/outcome (logs actual work/RPE) ← writes EKF corrections to store
>   ↓
> /v1/recommend (non-empty session_progress) ← reads updated states
> ```
>
> Violation: calling `/v1/recommend` twice without `/v1/outcome` in between will read stale EKF states.
> The API does **not** enforce order (it is a client invariant), but correctness requires:
> `outcome → recommend → outcome → recommend → ...` during live play. The within-session load
> accumulation `G_m` (from `completed` items in the request) will still work, but the adaptive
> per-set personalised fatigue filter learning (residual-based EKF corrections) is lost.

`/v1/checkin` (optional, live mode): `{ user_id, muscle, confirmed }` → confirms/denies a suspected
mid-session anomaly; a confirm raises the **change-point evidence (R8 BOCD)** for that muscle,
accelerating re-convergence of its fatigue/recovery-rate posterior; a deny downweights it. No
reward, no bandit, no inflation heuristic.

### 4.5 Missing-data & error handling

| Situation | Behaviour | HTTP |
|---|---|---|
| An observable is `null` (no wearable, no cycle) | factor omitted from `R(t)`/attribution; `warnings[]` notes it; decision proceeds | 200 |
| `plan` references unknown `exercise_id` | ad-hoc item with a default single-muscle profile (as `FitnessAdapter` does) + warning | 200 |
| All recovery channels null | `R(t)` falls back to its prior (population baseline); `confidence` lowered; warning | 200 |
| `session_progress.completed` references unknown `item_id` | reject — cannot correct from an unlogged item | 422 |
| `interaction_id` in `/v1/outcome` not pending | reject | 404 |
| Malformed body / type error / missing `user_id` | reject with field-level detail | 400 |
| Guardrail catalogue/KB fails validation at load | service refuses to start (fail fast) | 503 at boot |

Determinism contract: identical `(slow-state, request)` ⇒ identical response (no sampling anywhere
— glass-box). This is testable and is part of the faithfulness evaluation.

### 4.6 Seeded structures retained from the archive

`Suggestion`, `Explanation`, `FactorContribution` (`archive/REC_ENGINE_SPEC.md` §3.5–3.6) are the
seed and are kept, with three edits: (i) `voice` enum reduced to `{SOFT_POLICY, HARD_CONSTRAINT}`;
(ii) `action` becomes the four-axis action of §1.8 rather than a single continuous scalar;
(iii) `contributions` are **Shapley values**, not bandit weights. The `SessionState` projection
protocol (§5 of the archive) is retained as the planning/correction orchestration substrate.

> §4.1–§4.6 above specify the **engine** contract (the `recommend`/`outcome` calls). §4.7–§4.11
> below specify the **application** around it — the mobile app's object model, accounts and
> multi-user isolation, the library/template endpoints, the offline-capable live loop, and the
> data model — so the whole backend is buildable end to end.

### 4.7 Application object model (the mobile app's domain)

The frontend is a **React Native mobile app**. Three persisted entities sit above the engine:

- **Exercise** — a library entry sourced from the **Knowledge Base** (§2). It carries the science
  the engine needs: the contribution map, the demand map, swap alternatives, default
  sets/reps/intensity. **Read-only to users**: users *compose from* the library; they do not
  author exercises (a custom exercise would need its KB muscle/demand maps — **future work**,
  `OPEN(custom_exercise_authoring)`).
- **Template** — a **user-authored** reusable blueprint: a named, ordered list of
  `{exercise_id, target_sets, target_reps, target_intensity}` ("Push Day A"). Stored per user;
  full CRUD by its owner. (Today the DSL `Template` is an expert-authored constant; user-authored
  templates are the new persisted resource.)
- **WorkoutSession** — what exists once the user hits *start*. The template is **instantiated**
  into a live "current workout"; this running instance *is* the engine's `plan` + `session_progress`
  (§4.2). Held by the **app** during the workout (the app is authoritative for live session state)
  and synced to the backend as outcomes (§4.10).

**Key framing.** The template is the blueprint; the session is the running instance the engine
sees. A planned-in-advance session and a started-from-template session are *identical* to the
engine — both are just a `plan`. The engine never sees "a template".

### 4.8 Authentication & multi-user isolation

Token-based auth, with the **API layer as the single chokepoint** that maps identity to data:

```
POST /auth/login   { username, password }            → { token, user_id, expires_at }
POST /auth/logout  (Bearer token)                     → 204
```

Every `/v1` call carries `Authorization: Bearer <token>`. The API layer verifies the token,
resolves it to exactly one `user_id`, and loads **only that user's** state bundle; the **core
engine is tenant-agnostic** (a pure function of the bundle it is handed), so there is **no
cross-user leakage by construction** provided the token→`user_id` mapping is the only place
identity is resolved. Logging out drops the token client-side; logging in to a different account
yields a new token → a different `user_id` → a separate bundle. All per-user data (templates,
parameters, latent state, interaction logs) is keyed by `user_id`; the KB and warm-start priors
are shared and read-only.

Passwords are stored hashed (argon2/bcrypt). `OPEN(auth_token_scheme)` — opaque DB-backed session
token (easy revocation; default) vs signed JWT (stateless verification). Default: opaque DB token.

### 4.9 Library & template endpoints (CRUD)

```
GET    /v1/exercises[?muscle=legs]   → [ { exercise_id, name, primary_muscle, secondary_muscles,
                                           movement_type, default_sets, default_reps,
                                           default_intensity, swaps:[exercise_id] } ]   # from the KB
GET    /v1/templates                  → [ TemplateSummary ]            # this user's templates
POST   /v1/templates    { name, items:[ { exercise_id, target_sets, target_reps,
                                           target_intensity } ], focus? }   → { template_id, ... }
GET    /v1/templates/{id}             → Template
PUT    /v1/templates/{id}   { ...Template }   → Template
DELETE /v1/templates/{id}             → 204
```

**Validation.** Every `items[].exercise_id` must reference an exercise in the KB library; an
unknown id is rejected `422` (you cannot put an exercise the engine has no science for into a
template). Templates are owned: a request for a template not owned by the token's `user_id` returns
`404` (not `403`, to avoid leaking existence).

### 4.10 Session lifecycle, the live loop & offline sync

**Start.** The app instantiates the chosen template (or an ad-hoc plan) into the current workout
and calls `POST /v1/recommend` with empty `session_progress` (planning mode, §4.2–4.3) for the
whole-session decision + per-exercise suggestions.

**Live loop (online), per set.** Tick a set → `POST /v1/outcome` (the actuals, including any
user modification — the performance residual of §1.1) → `POST /v1/recommend` with non-empty
`session_progress` → the next set's corrected suggestion.

**Offline (gym signal drops).** The app holds the current workout + an **outbox** locally and lets
the user keep logging; suggestions show a stale-state marker. On reconnect it flushes the outbox as
one **batched, ordered** `POST /v1/outcome`, then pulls one fresh `recommend`. Because the engine is
**deterministic** and every outcome is **time-stamped and ordered**, replaying the queue reproduces
exactly the state an always-online session would have reached — offline delays the coaching, it
never corrupts the state. Stated limitation: while offline the user trains on their existing plan
with no live corrections.

**Idempotency (required).** Every logged set carries a **client-generated `outcome_id`**; the
backend records processed ids and applies each set **at most once**, so retries after a flaky
reconnect cannot double-count a set and corrupt the fatigue filter. A duplicate returns `200` with
no re-application.

```jsonc
POST /v1/outcome
{ "user_id": "u_123", "day": 412,
  "outcomes": [ { "outcome_id": "c8f1-…", "interaction_id": 9001, "item_id": "set1",
                  "actual_load": 110, "actual_reps": 12, "rpe": 6, "completed": true,
                  "soreness": 3, "minute": 6.0, "set_added": false, "set_deleted": false } ],
  "morning_recovery": 0.62, "session_end": false }
```

**End.** `POST /v1/outcome { session_end: true }` runs the slow updates (§4.4).

### 4.11 Data model & mapping onto the existing service

Persisted tables (SQLite in dev, Postgres in prod — same schema):

| Table | Key | Holds |
|---|---|---|
| `users` | `user_id` | `username`, `password_hash`, `created_at` |
| `auth_sessions` | `token` | `user_id`, `expires_at` (opaque-token scheme) |
| `templates` | `template_id` | `user_id`, `name`, `body_json`, `updated_at` |
| `user_params` | `user_id` | slow-parameter bundle (§3.3) — **reuse `service/db.py`** |
| `latent_state` | `user_id` | `f_m`, `R`, `A`, ACWR rolling windows (§3.3) — **new** |
| `interactions` | `interaction_id` | `user_id`, `day`, action, `decisive_voice`, `explanation_json` — audit/replay |
| `processed_outcomes` | `outcome_id` | `user_id` — the idempotency ledger |

The KB and warm-start population priors are loaded at boot, **read-only, not per-user**.

**Mapping onto `fyp_framework`.** The **API layer** = `service/` (`app.py` extended with `/auth`,
`/v1/exercises`, `/v1/templates`, and the idempotency ledger; `db.py` extended with the tables
above) plus the `adapter/` (normalises app JSON ↔ engine state, §3.1). The **core engine** = the
Part II §1–2 components. The existing service already does per-user state rehydration keyed by
`user_id`; this design adds the auth front, the template/exercise resources, the offline
idempotency ledger, and the new `latent_state` store. The **golden rule** holds throughout: the
API layer owns HTTP, auth, persistence and session orchestration; the engine stays a pure function
that knows none of it.

---

## 5. Open tuning questions (none guessed — all flagged)

Every constant the engine cannot derive from first principles is listed here for explicit sign-off.
Defaults shown where the current code carries one (those are starting points, not decisions).

| Tag | Where | Current default | Decision needed |
|---|---|---|---|
| `OPEN(fatigue_rest_decay_per_min)` | §1.1 | 0.015 /min | within-session rest decay κ |
| `OPEN(acwr_gain)` λ_acwr, ω_lo | §1.2 | — / 0.8 | strength of ACWR amplification |
| `OPEN(detraining_*)` ρ_nm, ρ_str, ρ_aer, α, C_floor, G | §1.3 | 0.06, 0.01, 0.03, 0.35, 0.70, 7d | detraining kinetics (have priors) |
| `OPEN(perf_link)` effort↔q map a,b | §1.1 | — | monotone forward performance link (R10) |
| `OPEN(perf_obs_noise_work, perf_obs_noise_rpe)` σ_obs | §1.1 | — | residual noise per channel (work tight, RPE wide) |
| `OPEN(eta_noise)` σ_η | §1.1 | — | multiplicative performance noise |
| `OPEN(fatigue_process_noise)` P/q on f_m | §1.1 | — | EKF predict-step inflation for f_m |
| `OPEN(restgap_to_rho_gain)` | §1.4 | — | how rest-gap innovations update `ρ_m^u` (R10) |
| `OPEN(muscle_class_partition)` | §1.4 | — | how `M` splits into recovery classes |
| `OPEN(σ_γ, σ_class, σ_δ)` | §1.4 | — | pooling variances (set `σ_δ ≪ σ_γ`) |
| `OPEN(sleep_kalman: K, q_ℓ, q_s, σ_r², β₁ prior)` | §1.5 | partial (regress form) | state-space noise + harmonics |
| `OPEN(R_weights)` β_sleep, β_hrv, β_rhr, β_strain, β_ill | §1.6 | — | systemic-recovery coefficients (sign-constrained) |
| `OPEN(aerobic_capacity_model)` | §1.6 | scalar decay only | how `A` updates from sessions |
| `OPEN(pb_relative_demand_curve)` Φ_aer | §1.6/1.9 | — | PB → aerobic demand mapping |
| `OPEN(global_readiness_weights)` w_sys, g form | §1.7 | — | readiness aggregation |
| `OPEN(citation_threshold)` θ_cite | §1.10 | — | Shapley magnitude to cite a factor |
| `OPEN(contribution_weights)` | §2.4 | fitness library | exercise→muscle shares (need sourcing) |
| `OPEN(guardrail_catalogue)` | §2.6 | 1 safety rule | full hard-constraint set |
| `OPEN(obj_subj_fusion_weights)` | §2.7 | — | wearable vs RPE/soreness precision ratio |
| `OPEN(temporal_estimator_carry)` | DESIGN_REF §13 | kalman | which hybrid(s) to keep from benchmarks |
| `OPEN(auth_token_scheme)` | §4.8 | opaque DB token | opaque session token vs signed JWT |
| `OPEN(custom_exercise_authoring)` | §4.7 | out of scope | whether users can author new exercises (needs KB maps) |

These map one-to-one onto Part I §13's open items plus the new ones surfaced by making
the design implementable. They are the tuning surface the evaluation (perturbation + ablation,
Part I §10) will exercise.

---

## 6. Implementation status — how the current code diverges from this design

This section tracks where the **current `fyp_framework` code** diverges from the design above —
the build backlog. Two kinds: **code↔design divergences** (code that contradicts a locked
decision — code bugs against this reference, to be fixed by the implementation) and **reference
gaps** (places the design originally under-specified). The reference gaps in §6.2 have since been
ratified into §15 (R1–R10) and folded into Part I; they are kept here only as a traceability map
from the original gap to its resolution.

### 6.1 Code contradicts a locked decision (fix the code, not the reference)

- **D7 — the whole decision path is a contextual bandit.** `bandit/`, `inference.py`,
  `safety/layer.py`, `service/app.py`, and `domains/fitness/wiring.py` implement the
  Thompson-sampling bandit that locked decision #10 **rejects**. The glass-box readiness-vs-demand
  selector (§1.8) replaces it. *Largest single piece of work.*
- **D-title — the report title still names the bandit.** `Final_Report/main.tex` line 4:
  *"…A Contextual Bandit Framework for Domain-Grounded Personalisation."* This directly contradicts
  #10 and Part I §1's repositioning (interpretability-by-construction, glass-box). The
  title must be reworked toward the §1 working-title direction. **Outside this spec's edit scope —
  flagged for the report/title owner.**
- **D4 — attribution read off linear bandit weights** (`inference._justify`) instead of exact
  Shapley (#3). New attribution module (§1.10).
- **D5 — guardrails are advisory, not decisive.** `SafetyConstraintLayer` feeds the rule output to
  the bandit as one context feature and clamps afterwards; A.5's decisive-voice rule requires the
  guardrail to *be* the decision when it fires (§1.11).
- **D3 — sleep-need uses the rejected regress-then-invert form.** `OutcomeThresholdEstimator`
  divides by the slope; Appendix A.1 selects the `[level, seasonal]` Kalman state-space that
  reparameterises away from exactly this. Refactor (§1.5).

### 6.2 Reference gaps the spec pinned — now resolved (traceability map: gap → R-resolution)

- **D1 / G1 — across-day `f_m(t)` latent + ACWR.** §4 Layer 3 names the latent and Layer 2 names
  ACWR, but no recurrence/derivation is given. §1.1–1.2 supply them. *Proposed: fold the recurrence
  into Part I §4 / Appendix A.3.*
- **D2 / G — hierarchical recovery-rate pooling structure.** #7 mandates pooling; the exact
  three-level form and muscle-class partition are open (§13). §1.4 proposes them. *Proposed: record
  the chosen structure in §7 / §13.*
- **G2 — `R(t)` as a unified latent, aerobic capacity model, PB-relative demand.** §4 Layer 3 lists
  the axes; the combining function `R(t)`, `A`'s update law, and Φ_aer are unspecified (§13). §1.6
  pins the interfaces; the laws are `OPEN`.
- **G3 — readiness vector function `g` and `R̄` aggregation.** #8 names the shape; the function is
  unspecified. §1.7 proposes one.
- **G5 — monotonicity primitive.** #2/§8 require it as first-class; the DSL only has it implicitly.
  §2.2 proposes the `Monotonic` primitive.
- **G6 — explicit `DemandMap` object.** §5 describes the demand map; the code has no explicit
  object. §2.5 makes it first-class.
- **D6 — `Modulation` over latent-state edges.** §8 needs a modulator to scale a *relationship*,
  not just a threshold; `FeatureRelationship` only targets thresholds. §2.3 generalises it.
- **Voice taxonomy reduction.** `archive/REC_ENGINE_SPEC.md` has three voices incl. `BANDIT`; with
  #10 it collapses to two. §1.11 records this. *Proposed: note in Part I Appendix B.2 that
  the resolution to glass-box reduces the voice set to `{SOFT_POLICY, HARD_CONSTRAINT}`.*

### 6.3 Confirmed consistent (no action)

Continuous state (#1), discrete daily timestep + rolling windows (#5), four-action space (#6), fine
muscle granularity reconstructed from logs (#7), template-only rendering (#9), both modes via
projection (#11), prior+update personalisation (#4), and the KB/engine separation (invariant 3) are
all honoured by this spec with no divergence.

---

# REFERENCE MATERIAL

## Key existing assets

- `framework/` — the `fyp_framework` package (DSL, `user_params` hierarchical model,
  outcome-driven threshold estimator with partial pooling and posterior inflation).
- `sleep_need_demo.py` — multi-user stress test of personalised sleep-need estimation
  (population prior → personalised, cycle modulation, injury change-points).
- `sleep_need_rules_compare.py` — sleep-need rule comparison.
- `results/` — benchmarked temporal estimator variants.
- Report: `Final_Report/main.tex`.

## Method citations of record

The canonical reference set for the chosen methods. **Writers must cite these in Background /
Methodology; coders should name them in module docstrings.** Verify every entry against the
vetting checklist (real venue + DOI/arXiv) before it enters `references.bib`.

**Core attribution & interpretability**
- SHAP / Shapley attribution — S. M. Lundberg & S.-I. Lee, *"A Unified Approach to Interpreting
  Model Predictions"*, NeurIPS 2017 (arXiv:1705.07874).
- Group feature importance in GAMs — T. Bosschieter et al., *"The Most Important Features in
  Generalized Additive Models Might Be Groups of Features"* (arXiv:2506.19937 — verify metadata).
- Interpretability-by-construction thesis (anchor) — C. Rudin, *"Stop explaining black box
  machine learning models for high-stakes decisions and use interpretable models instead"*,
  Nature Machine Intelligence 2019 (DOI:10.1038/s42256-019-0048-x).

**Constrained / knowledge-informed learning**
- Monotonicity from sparse data — M. Khosravi et al., *"Learning from Sparse Data by Exploiting
  Monotonicity Constraints"*, UAI 2012. (Basis for the `Monotonic` primitive, R5/R9.)

**Adaptation**
- Bayesian Online Changepoint Detection — R. P. Adams & D. J. C. MacKay, *"Bayesian Online
  Changepoint Detection"*, 2007 (arXiv:0710.3742). (Basis for R8.)

**Faithfulness evaluation**
- Sanity checks for explanations — J. Adebayo et al., *"Sanity Checks for Saliency Maps"*,
  NeurIPS 2018 (arXiv:1810.03292).
- Sufficiency / comprehensiveness metrics — J. DeYoung et al., *"ERASER: A Benchmark to Evaluate
  Rationalized NLP Models"*, 2019 (verify exact title/venue).

**Recommender-systems positioning**
- Constraint-based recommenders (our family; "knowledge-acquisition bottleneck") — A. Felfernig &
  R. Burke, *"Constraint-Based Recommender Systems: Technologies and Research Issues"*,
  Recommender Systems Handbook 2015 (DOI:10.1007/978-1-4899-7637-6_5).
- Explainable recommendation survey — Y. Zhang & X. Chen, *"Explainable Recommendation: A Survey
  and New Perspectives"*, FnT IR 2020 (DOI:10.1561/1500000066).
- Context-aware recommenders — G. Adomavicius & A. Tuzhilin, *"Context-Aware Recommender
  Systems"*, AI Magazine 2011 (DOI:10.1609/aimag.v32i3.2364).
- Matrix factorisation / cold-start — Y. Koren, R. Bell & C. Volinsky, *"Matrix Factorization
  Techniques for Recommender Systems"*, IEEE Computer 2009 (DOI:10.1109/MC.2009.263).

**Against-black-box framing (cite, do not build on)**
- Model-free RL limitations — T. Banker & A. Mesbah, *"Model-free Reinforcement Learning for
  Model-based Control…"*, 2025 (arXiv:2507.13491 — preprint; lean lightly).
- Post-hoc faithfulness limits — L. Lee et al., *"Toward faithful and human-aligned
  self-explanation of deep models"*, npj AI 2025 (DOI:10.1038/s44387-025-00023-9).
- Surrogate-explanation critique — B. Mittelstadt et al., *"Explaining Explanations in AI"*,
  FAT* 2019 (arXiv:1811.01439).
- Interpretability taxonomy — Z. Lipton, *"The Mythos of Model Interpretability"*, 2016.
- Fair characterisation of the rejected bandit — W. Zhou et al., *"Action-Centered Contextual
  Bandits: Thompson Sampling for Mobile Health"*, NeurIPS-W 2017.
- Sequential/session recommenders (contrast) — B. Hidasi et al., *"Session-based Recommendations
  with Recurrent Neural Networks"*, ICLR 2016 (arXiv:1511.06939).

**TO SOURCE — gaps in the inference-layer backbone (research agent to fill before Methodology)**
- Hierarchical / partial-pooling Bayesian models — canonical reference needed (e.g. Gelman &
  Hill, *"Data Analysis Using Regression and Multilevel/Hierarchical Models"*, 2007 — confirm).
- State-space models / Kalman filtering — canonical reference needed (the sleep-need estimator
  backbone, A.1, is currently uncited).

> **Scope note (Bayesian Rule Lists).** H. Yang et al., *"Scalable Bayesian Rule Lists"*, JMLR
> 2017 is **not** adopted as a decision mechanism (it learns rules from data, reintroducing the
> learned policy #10 rejects). Permitted only as an eval baseline or a human-facing tool to
> *suggest* candidate KB rules to an expert.

## Appendix A — Salvaged technical detail (compatible with the plan)

Carried over from the now-archived design docs because it aligns with this reference and is
worth not re-deriving.

**A.1 Sleep-need estimator — chosen design (Kalman state-space).** Latent state =
`[level, seasonal Fourier coefficients]`; `need = level + seasonal(cycle_day)`. Each day, form
a one-step recovery prediction `r̂ = r* + β₁·(h − need)` from the hours actually slept, then
correct the state by the innovation `(r − r̂)` scaled by the Kalman gain. This deliberately
*reparameterises away from* "fit a recovery-vs-sleep regression then invert it": the naive
inversion `h* = (r* − β₀)/β₁` divides by a weakly-identified slope (users sleep close to need,
so spread in `h` is small) and is numerically jittery. The state-space form avoids the
division, the seasonal component *predicts* the cycle dip lag-free rather than chasing it,
random-walk process noise on the level absorbs slow drift, and an injury/anomaly inflates the
level's process noise for fast re-convergence (the threshold-state analogue of posterior
inflation). Benchmarked variants live in `results/` (`sign`, `proportional`, `hours-unit`,
`geometric`, `geometric-smooth`, `kalman`); **Kalman selected**. The geometric rule is the most
legible on a graph but biased for one-sided (chronically under-slept) sleepers; its smoothed
variant trades day-to-day jitter for a structural lag at turning points. That
responsiveness-vs-smoothness tradeoff is itself an evaluation point — average error alone is an
insufficient selection criterion.

**A.2 Interpretability principle — adjust thresholds, never feature values.** The raw
measurement is always shown as-is; what shifts with context is the *threshold* it is judged
against. "Your HRV of 55 ms is below your cycle-adjusted threshold of 60 ms for this phase."
Adjusting the feature value itself (e.g. silently subtracting 5 ms) was explicitly rejected —
it destroys trust. `effective_threshold = base(user) + f(context, modifier_amplitude(user))`;
for cyclical context `f` is a low-order periodic (Fourier) form, learned per user. This is the
concrete mechanism behind invariant 1 (legibility) and the interaction primitives in §8.

**A.3 Per-muscle fatigue accumulation (the contribution map, concretely).**
`fatigue_contribution = exercise_muscle_profile × (actual_load / user_capacity) × set_volume`.
Load-relative, so the same 60 kg bench means different things to a 70 kg-max and a 120 kg-max
user. Muscle-loading profiles (e.g. bench: chest 70%, triceps 30%, shoulders 20%) come from the
KB with population defaults. Fatigue decays between sets with rest; capacity itself decays under
**detraining** after ~7 days idle (neuromuscular efficiency first, strength slower, aerobic on
its own schedule), per-user rates with population priors. Detraining keeps fatigue maths honest
after breaks.

**A.4 Attribution-fidelity evaluation (concrete metrics).** The simulator emits a known
**factor-driver vector `g`** per decision (which factors moved the outcome, with sign and
magnitude). Compare the engine's decisive contributions against `g` via: **top-k overlap** (are
the true drivers named), **sign agreement** (right direction), **rank correlation**
(Spearman/Kendall). Reported per persona and aggregated; guardrail-fired cases scored
separately (must attribute to the guardrail). **Anti-circularity (binding):** the simulator's
generative process must be structurally *unlike* the inference model — nonlinear interactions,
the latent cycle/sleep-need process, and within-session fatigue as a genuine driver — or the
result only proves a linear model recovers linear coefficients and is void. Secondary lenses:
policy sanity under known-optimal (regret/agreement, framed as learner-vs-our-world-model, not
the world); diagnostic personas (under-slept, luteal-phase, freshly-injured,
chronically-fatigued) as worked examples; real-user A/B + explanation-trust study outlined as
out-of-scope.

**A.5 Faithfulness at the safety seam — the decisive-voice rule.** When a hard guardrail
overrides the soft recommendation, the explanation must attribute to the **guardrail**, not to
the underlying soft score. Never present an overridden recommendation's would-be drivers as the
cause. (This forbids the specific "attribution lie" the archived code committed.)

**A.6 Graceful degradation.** Missing signals are first-class: a null field, the component
operates on the signals it has, and the attribution simply omits the absent factor.

## Appendix B — Superseded approaches & open architectural decisions

Carried from the archived docs and flagged because they **diverge from this reference**. Listed
here so the prior thinking is not lost — **not** adopted into the current design until ruled on.

**B.1 Domain-agnostic meta-contract (study + fitness).** *Dropped* per §1 (fitness only). The
archived `REC_ENGINE_SPEC.md` froze a generic engine/domain seam (opaque `PlanElement`
payloads, a `SessionState` protocol, a study-domain acceptance test). Out of scope now; the
generic-interface ideas may feed only the single future-work generalisation paragraph.

**B.2 Decision-maker — learned bandit vs glass-box derived policy. (RESOLVED → glass-box; bandit rejected.)**
The archived design made the decision-maker an always-on **Thompson-sampling linear contextual
bandit**, learning a continuous load adjustment from an *implicit behavioural reward* (set
completion +1.0, add set +0.4, increase load +0.3, low/no RPE −0.2, high RPE −0.3, reduce load
−0.5, delete set −0.8), with attribution read off the linear weights, posterior inflation for
regime change, and a safety layer for hard gates. This reference instead **derives** the action
from readiness-vs-demand under KB rules + guardrails, with Shapley attribution. These are
genuinely different decision mechanisms. Options: (a) keep the glass-box derived policy
[current], (b) revert to the learned bandit, (c) hybridise — KB structure + guardrails bound a
constrained learned personalisation. Choice affects §6, §9, §10. **Resolved consequences (§15
R7):** the behavioural-reward machinery is retired entirely (behavioural outcomes still feed the
estimators, never a policy reward); the voice taxonomy collapses from three to
`{SOFT_POLICY, HARD_CONSTRAINT}`.

**B.3 Decision granularity — per-set live vs per-session/daily. (RESOLVED → both, via projection.)** The
archived design recommends **per set inside a live session** (within-session accumulator,
mid-session anomaly score, prompted check-ins between exercises). This reference frames **daily
pre-session** plan adjustment. Per-set is the stronger Sculpt demo but adds a live in-session
loop, anomaly detection, and check-in UX. Choice affects the API contracts and the frontend.
