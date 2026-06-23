# Three-way comparison — engine vs fair baseline vs oracle skyline (C11)

Synthetic roster: 8 users × 40 steps (seed 42); 320 decisions total.

**Engine operating point (calibrated, C-DEFER):** `global_readiness_defer_floor=0.2`, `readiness_scale=0.75` — fit on a held-out calibration split (seed 1234, distinct from this eval seed 42), never on this eval set.

**Fairness fix.** The oracle skyline (`LinearRecommender`) trains directly on the simulator's known-optimal action, so it is an *upper bound*, not a fair competitor. The fair baseline (`OutcomeTrainedPolicy`) learns from the same realistic signal the engine sees — per-decision observations plus the performance-residual outcome — with **no access to the oracle action or the factor-driver vector g** (proved by `test_fair_baseline_no_oracle_access`).

## Headline table

| recommender | role | mean regret ↓ | Spearman ↑ | Kendall ↑ | top-k ↑ | sign-agree ↑ | regret-AUC ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| GlassBoxEngine | engine (glass-box) | 0.2622 | 0.233 | 0.203 | 0.839 | 1.000 | 0.2655 |
| OutcomeTrainedPolicy | fair black-box baseline | 0.3379 | 0.000 | 0.000 | 0.000 | 0.000 | 0.3966 |
| LinearRecommender | oracle skyline (ceiling) | 0.2484 | 0.000 | 0.000 | 0.000 | 0.000 | 0.2805 |

Regret is absolute distance to the oracle action value; Spearman/Kendall/top-k/sign are faithfulness vs g; regret-AUC is the area under the mean-regret learning curve (data-efficiency on the decision axis, lower = converges faster/better).

## Regret breakdown — action KIND vs MAGNITUDE + DEFER precision/recall

| recommender | mean regret | from KIND | from MAG | kind-err | mag-err | exact | defer rate | defer prec | defer recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GlassBoxEngine | 0.2622 | 0.2622 | 0.0000 | 0.38 | 0.00 | 0.62 | 0.66 | 0.48 | 1.00 |
| OutcomeTrainedPolicy | 0.3379 | 0.2842 | 0.0537 | 0.64 | 0.30 | 0.05 | 0.00 | n/a | 0.00 |
| LinearRecommender | 0.2484 | 0.2111 | 0.0373 | 0.67 | 0.32 | 0.02 | 0.01 | 1.00 | 0.03 |

Oracle DEFER rate: **0.32** (the simulator's defer-worthy scenarios — acute injury, illness, deep under-recovery).

## DEFER + action-space diagnosis

`oracle_requires_volume_or_swap = 0.00` — the oracle never needs a VOLUME or SWAP action the engine lacks. It DOES need DEFER, and the engine HAS a DEFER action: so the question is whether the engine defers **when, and only when, it should**. After calibration the engine's DEFER precision is **0.48** and recall **1.00** against the oracle's defers.

**Calibration discipline (C-DEFER).** `global_readiness_defer_floor` was recalibrated on a held-out split (never this eval set) against a world that now genuinely needs deferral, yielding a **non-degenerate** floor (>0). No engine constant was tuned on this eval set; the residual regret split (`from KIND` vs `from MAGNITUDE`) is reported as measurement.
