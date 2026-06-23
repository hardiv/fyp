"""Bayesian Online Changepoint Detection — R8 (Part I §15 R8, Part II §1.4/§1.5, locked decision #12).

The principled adaptation mechanism that **upgrades the ad-hoc covariance-inflation seam** (the
hand-tuned ``q_f`` flat inflation in the fatigue EKF, and the one-shot ``injury`` inflation in the
recovery-rate pooler).  Instead of relying on a user-set injury flag to know when to forget stale
state, we *detect regime changes from the data*: we maintain a posterior over the **run length**
``r_t`` (steps since the last change point) and trigger forgetting / fast re-convergence when a
change is probable.  The injury flag becomes **corroborating evidence** (it locally raises the
hazard) — not the sole trigger.  This is genuine probabilistic inference, not a heuristic.

Recursion (Adams & MacKay 2007)::

    P(r_t | x_{1:t})  ∝  P(x_t | r_t, x_{(r_t)})  ·  P(r_t | r_{t-1})

with a **constant hazard** ``H = 1/λ_cp`` (``OPEN(cp_hazard_rate)``) governing the expected regime
length, and a **Normal-Normal** observation model (unknown run mean ``μ``, known observation variance
``σ²``) on the scalar residual / innovation stream.  Each run-length hypothesis ``i`` carries the
sufficient statistic ``sum_i`` (Σ of the ``i`` observations in that run); its posterior-predictive
for the next observation is ``N(m_i, v_i + σ²)`` with the conjugate Normal-mean update::

    prec_i = 1/prior_var + i/σ²
    m_i    = (prior_mean/prior_var + sum_i/σ²) / prec_i
    v_i    = 1 / prec_i

Each step:

    growth:        R'[i+1] = R[i] · π_i · (1 − H)
    change point:  R'[0]   = Σ_i R[i] · π_i · H               (π_i = predictive prob of x_t)
    normalise R'.

A change is **declared** when the change-point evidence — the posterior mass on *recent* run
lengths ``P(r_t ≤ run_horizon)`` — exceeds a detection threshold ``θ_cp``
(``OPEN(cp_detection_threshold)``).  (The raw reset mass ``P(r_t=0)`` is *not* a usable statistic:
its normalised share is exactly the hazard ``H`` every step regardless of the data, because the
reset hypothesis reuses the surviving runs' predictive; the regime change instead shows up as the
run-length posterior **collapsing onto short run lengths**.)  Detection is *armed* only once a
baseline run has been established (MAP run length grew past ``run_horizon``) and disarms on a
declaration until a new baseline forms — so it never fires on the cold-start ramp and fires once per
change.  On a declared change the *caller* resets / inflates the relevant covariance (EKF ``Σ`` to
its prior; pooler variances) so the estimator re-converges; gradual drift continues to be absorbed
by the ordinary process-noise floor.

The run-length vector is truncated at ``max_run_length`` (``OPEN(cp_max_run_length)``) and
renormalised — the standard practical bound that keeps the per-step cost constant.

Pure-Python (no numpy): the shipped engine path stays dependency-light and deterministic; the
decision path never samples.  The detector's internals (run-length posterior, change-point
probability) are estimator state and are **never** surfaced to the user (locked decision #10 /
§4.4 no-belief-surfacing); only the *list* of flagged muscles/params may appear in the diagnostic
``/v1/outcome`` ``changepoint`` channel.

Citation (§16): R. P. Adams & D. J. C. MacKay, "Bayesian Online Changepoint Detection", 2007
(arXiv:0710.3742).
"""

from __future__ import annotations

import math
from typing import Any, List, Mapping

_EPSILON = 1e-12
_INV_SQRT_2PI = 0.3989422804014327


def _gaussian_pdf(x: float, mean: float, var: float) -> float:
    """Scalar Gaussian density ``N(x | mean, var)`` (var > 0)."""
    if var <= _EPSILON:
        var = _EPSILON
    d = x - mean
    return _INV_SQRT_2PI / math.sqrt(var) * math.exp(-0.5 * d * d / var)


class BOCPD:
    """Online run-length-posterior change-point detector on a scalar stream (Adams–MacKay 2007).

    Construct with explicit parameters or via :meth:`from_config` (reads the ``OPEN(cp_*)`` block).

    * ``hazard``           — constant hazard ``H = 1/λ_cp`` (per-step change probability).
    * ``obs_variance``     — known observation variance ``σ²`` of the stream within a regime.
    * ``prior_mean``       — prior mean of a fresh run's level.
    * ``prior_var``        — prior variance of a fresh run's level (wide ⇒ first obs dominates).
    * ``threshold``        — ``θ_cp``; :meth:`update` returns ``True`` when ``P(r_t=0) > θ_cp``.
    * ``max_run_length``   — truncation bound on the run-length vector.
    * ``injury_hazard_boost`` — multiplier applied to the hazard for a step flagged
      ``corroborating=True`` (the injury flag as corroborating evidence, capped at 1.0).
    """

    __slots__ = (
        "_hazard",
        "_obs_var",
        "_prior_mean",
        "_prior_var",
        "_threshold",
        "_max_run",
        "_injury_boost",
        "_run_horizon",
        "_run_prob",
        "_run_sum",
        "_cp_prob",
        "_armed",
    )

    def __init__(
        self,
        *,
        hazard: float,
        obs_variance: float,
        prior_mean: float = 0.0,
        prior_var: float = 1.0,
        threshold: float = 0.3,
        max_run_length: int = 200,
        injury_hazard_boost: float = 4.0,
        run_horizon: int = 2,
    ) -> None:
        self._hazard = min(max(float(hazard), _EPSILON), 1.0)
        self._obs_var = max(float(obs_variance), _EPSILON)
        self._prior_mean = float(prior_mean)
        self._prior_var = max(float(prior_var), _EPSILON)
        self._threshold = float(threshold)
        self._max_run = max(1, int(max_run_length))
        self._injury_boost = max(1.0, float(injury_hazard_boost))
        # Detection horizon: declare a change when P(r_t ≤ run_horizon) > θ_cp (mass on recent runs).
        self._run_horizon = max(0, int(run_horizon))
        # Run-length posterior R[i] = P(r_t = i) and per-hypothesis sufficient stat Σx (run_sum[i]).
        self._run_prob: List[float] = [1.0]
        self._run_sum: List[float] = [0.0]
        self._cp_prob: float = 0.0
        # Armed only once a baseline run is established (MAP run length > run_horizon); disarms on a
        # declaration → never fires on the cold-start ramp, fires once per change.
        self._armed: bool = False

    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "BOCPD":
        """Build from the engine ``config`` ``OPEN(cp_*)`` block.

        ``cp_prior_mean`` defaults to ``log(fatigue_decay_rate_default)`` so a fresh run on the
        recovery-rate (log-ρ) stream starts at the population level; it can be overridden per stream.
        """
        rho_default = float(config.get("fatigue_decay_rate_default", 0.35))
        default_prior_mean = math.log(max(rho_default, _EPSILON))
        return cls(
            hazard=float(config.get("cp_hazard_rate", 0.02)),
            obs_variance=float(config.get("cp_obs_variance", 0.2)),
            prior_mean=float(config.get("cp_prior_mean", default_prior_mean)),
            prior_var=float(config.get("cp_prior_var", 1.0)),
            threshold=float(config.get("cp_detection_threshold", 0.3)),
            max_run_length=int(config.get("cp_max_run_length", 200)),
            injury_hazard_boost=float(config.get("cp_injury_hazard_boost", 4.0)),
            run_horizon=int(config.get("cp_run_horizon", 2)),
        )

    # ------------------------------------------------------------------
    def update(self, x: float, *, corroborating: bool = False) -> bool:
        """Incorporate one observation ``x``; return ``True`` iff a change point is declared.

        ``corroborating=True`` (injury/illness flag for this step) raises the hazard by
        ``injury_hazard_boost`` — it speeds detection of a genuine shift but, on a stationary stream,
        cannot by itself manufacture a change (the predictive likelihood still governs the posterior).
        """
        hazard = self._hazard * (self._injury_boost if corroborating else 1.0)
        hazard = min(hazard, 1.0)

        prior_prec = 1.0 / self._prior_var
        inv_obs = 1.0 / self._obs_var

        # Predictive prob of x under each current run-length hypothesis.
        n = len(self._run_prob)
        pred = [0.0] * n
        for i in range(n):
            prec = prior_prec + i * inv_obs
            m = (self._prior_mean * prior_prec + self._run_sum[i] * inv_obs) / prec
            v = 1.0 / prec + self._obs_var
            pred[i] = _gaussian_pdf(x, m, v)

        # Message passing: growth (r→r+1) and change point (→0).
        new_prob = [0.0] * (n + 1)
        new_sum = [0.0] * (n + 1)
        cp_mass = 0.0
        for i in range(n):
            w = self._run_prob[i] * pred[i]
            new_prob[i + 1] += w * (1.0 - hazard)
            new_sum[i + 1] = self._run_sum[i] + x
            cp_mass += w * hazard
        new_prob[0] = cp_mass
        new_sum[0] = 0.0

        # Normalise.
        total = sum(new_prob)
        if total <= _EPSILON:
            # Degenerate (all predictive mass underflowed) ⇒ treat as a hard reset to the prior.
            self._run_prob = [1.0]
            self._run_sum = [0.0]
            self._cp_prob = 1.0
            fired = self._armed
            self._armed = False
            return fired
        inv_total = 1.0 / total
        new_prob = [p * inv_total for p in new_prob]

        # Truncate the run-length vector (drop the longest-run tail, renormalise).
        if len(new_prob) > self._max_run:
            new_prob = new_prob[: self._max_run]
            new_sum = new_sum[: self._max_run]
            t = sum(new_prob)
            if t > _EPSILON:
                inv_t = 1.0 / t
                new_prob = [p * inv_t for p in new_prob]

        self._run_prob = new_prob
        self._run_sum = new_sum

        # Change-point evidence = posterior mass on RECENT run lengths P(r_t ≤ run_horizon).
        horizon = min(self._run_horizon, len(new_prob) - 1)
        self._cp_prob = sum(new_prob[: horizon + 1])

        # Declare only when armed (a baseline run was established); disarm on a declaration and
        # re-arm once the MAP run length has grown back past the horizon.
        fired = self._armed and self._cp_prob > self._threshold
        if fired:
            self._armed = False
        if self.most_probable_run_length() > self._run_horizon:
            self._armed = True
        return fired

    # ------------------------------------------------------------------
    def changepoint_probability(self) -> float:
        """``P(r_t = 0)`` after the last :meth:`update` — the change-point evidence (estimator state)."""
        return self._cp_prob

    def run_length_distribution(self) -> List[float]:
        """Copy of the current run-length posterior ``[P(r_t=0), P(r_t=1), ...]``."""
        return list(self._run_prob)

    def most_probable_run_length(self) -> int:
        """MAP run length ``argmax_i P(r_t = i)``."""
        best_i = 0
        best_p = -1.0
        for i, p in enumerate(self._run_prob):
            if p > best_p:
                best_p = p
                best_i = i
        return best_i

    def reset(self) -> None:
        """Hard reset to the prior (run length 0 with probability 1)."""
        self._run_prob = [1.0]
        self._run_sum = [0.0]
        self._cp_prob = 0.0
        self._armed = False
