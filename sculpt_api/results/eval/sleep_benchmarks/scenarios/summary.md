# Sleep-need estimator — non-cyclical scenarios

How factors *other than* cycle/injury move the estimate. The estimator has **no sensor** for
training load, stress, season or habit — it sees only `(hours, recovery, cycle)` — so each
factor acts only *through recovery*. Three scenarios are **tracking** tests (lower MAE = the
estimate correctly follows / holds true need); `s4_stress_confound` is a **confound** where the
true need is flat and the estimate *should not* move — its `max |error|` is the misattribution,
the identifiability limit that motivates a multi-channel R(t).

| scenario | live-phase MAE (h) | max \|error\| (h) | what good looks like |
|----------|-------------------:|-----------------:|----------------------|
| s1_overtraining | 0.076 | 0.253 | Track the load-driven need bump up, then back down after deload (low MAE = good). |
| s2_sleep_restriction | 0.047 | 0.165 | HOLD at true need as hours fall — must not chase the reduced hours down (low MAE). |
| s3_seasonal_drift | 0.133 | 0.536 | Track the slow annual swing via the random-walk level (low MAE = q_level adequate). |
| s4_stress_confound | 0.129 | 0.584 | True need is FLAT; the estimate WILL bulge up here — max error = the misattribution. |

**Confound reading.** `s4_stress_confound` true need is flat, yet the estimate moves by up to 0.58 h during the stress block — the filter cannot tell a non-sleep recovery drop from a genuine need rise (β₁, r* fixed). The full system separates these via the R(t) strain/HRV/illness channels; the bare sleep-need filter cannot, and showing it is the point.
