# Sleep-need estimator selection — per-rule summary

Mean over the 5F + 5M roster (DESIGN_REFERENCE Appendix A.1). `kalman` is the **production**
`SleepNeedEstimator`; the other five rules are eval-only comparators. The responsiveness-vs-
smoothness trade-off is read off three columns: lower **MAE** = more accurate; lower **jitter**
= smoother/more predictable; lower **lag** = more responsive to the cycle/injury turning points.

| rule | mean MAE (h) | mean jitter (h) | mean turning-point lag (d) |
|------|-------------:|----------------:|---------------------------:|
| sign | 0.211 | 0.050 | 5.30 |
| proportional | 0.190 | 0.074 | 1.80 |
| hours-unit | 0.203 | 0.051 | 2.60 |
| geometric | 0.266 | 0.108 | 2.30 |
| geometric-smooth | 0.227 | 0.039 | 4.60 |
| kalman **(selected)** | 0.124 | 0.072 | 0.40 |

Kalman mean MAE = 0.124 h (worst comparator mean MAE = 0.266 h).
