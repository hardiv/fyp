# Fatigue filtered-latent (R10) — per-variant summary

Mean converged MAE of the per-muscle fatigue estimate vs the simulator's hidden leaky-integrator
truth, over the synthetic roster. All three variants run the **production** `FatigueEKF`; they
differ only in the correct step: `accumulator` is predict-only (the pre-R10 computed accumulator,
D1), `ekf-work` adds the objective work-residual correction, `ekf-full` adds the RPE residual
(the shipped §2.7 fusion). Lower MAE = the estimate tracks the true latent more closely.

| variant | mean MAE (final) | mean MAE (all) | mean jitter |
|---------|-----------------:|---------------:|------------:|
| accumulator | 0.090 | 0.089 | 0.113 |
| ekf-work | 0.068 | 0.066 | 0.117 |
| ekf-full **(shipped)** | 0.057 | 0.056 | 0.118 |

The correct step buys a 37% reduction in converged MAE (accumulator 0.090 → ekf-full 0.057) — the R10 evidence that the filtered latent beats the pure computed accumulator (locked decision #14).
