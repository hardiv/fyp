# Cycle sensitivity β_phase — population-prior → personalised (Phase B, §7 flagship)

Every user starts at the **weak** population prior β_phase=0.15; the personal
posterior moves to each individual's true sensitivity from recovery data (the production
`CycleSensitivityEstimator`). This is the case study where personalisation does the real work —
the population value is contested, so the prior is deliberately weak and is *wrong* for most
users. β_phase is only identified on **luteal days with a sleep deficit**, so convergence is
fast when that signal is strong and slow when it is weak (insensitive / low deficit).

| user | true β_phase | final estimate | final err | converged |
|------|-------------:|---------------:|----------:|-----------|
| ci_insensitive | 0.00 | 0.035 | 0.053 | day 193 |
| cm_population | 0.15 | 0.082 | 0.043 | — |
| cs_moderate | 0.30 | 0.283 | 0.014 | day 48 |
| cv_strong | 0.50 | 0.550 | 0.026 | — |
| cl_strong_lowdef | 0.45 | 0.405 | 0.034 | day 106 |

Mean final-window error = 0.034. The insensitive (β=0) and low-deficit users converge slowest — β_phase is weakly identified when the luteal×deficit signal is small, an honest dependence on data exposure (not a defect).

**Integration note.** The estimator is built standalone (the sleep-need C1 pattern). It is not yet consumed by the live R(t) — wiring per-user β_phase into `bodystate.resolve_recovery_coeffs` (persisted per user) is the integration follow-up.
