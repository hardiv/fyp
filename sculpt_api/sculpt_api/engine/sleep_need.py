"""Sleep-need estimator — Kalman state-space form (Part II §1.5, Appendix A.1).

Sleep need is *estimated, never controlled*: recovery is the supervising outcome, not a reward
(no exploration in the decision path). Part I Appendix A.1 selects the Kalman state-space form and
deliberately reparameterises **away from** "regress recovery on sleep then invert
``h* = (r* − β₀)/β₁``", because dividing by the weakly-identified slope ``β₁`` (users sleep close
to need, so the spread in ``h`` is small) is numerically jittery. The state-space form never
divides by ``β₁``; the seasonal component *predicts* the cyclical dip lag-free instead of chasing
it, random-walk process noise on the level absorbs slow drift, and an anomaly/injury flag inflates
the level's process noise for fast re-convergence (the threshold-state analogue of posterior
inflation).

Latent state (Part II §1.5)::

    z(t) = [ level ℓ(t), a_1, b_1, …, a_K, b_K ]                      # Fourier seasonal coeffs
    s_u(t) = ℓ(t) + Σ_{k=1}^{K} [ a_k cos(2πk c) + b_k sin(2πk c) ]   # need on cycle_fraction c

Process model: random walk on the level (process noise ``q_ℓ``) and near-static seasonal coeffs
(tiny ``q_s``). Measurement each day = morning recovery ``r(t)`` predicted from the hours actually
slept::

    r̂(t) = r* + β₁ · ( h(t) − s_u(t|t−1) )
    z(t|t) = z(t|t−1) + K(t) · ( r(t) − r̂(t) )
    K(t)   = Σ Hᵀ ( H Σ Hᵀ + σ_r² )⁻¹

with the (scalar-measurement) Jacobian ``H = ∂r̂/∂z``. Because ``r̂`` *decreases* as the need
estimate rises (``∂r̂/∂s_u = −β₁``), the correct row is ``H = −β₁ · basis(c)``. Part II §1.5 writes
the magnitude as ``β₁ · [1, cos, sin, …]`` but states the operative definition ``H = ∂r̂/∂z``; we
follow that definition and carry the sign explicitly. With ``H`` sign-correct and the innovation
``(r − r̂)``, a better-than-predicted recovery lowers the need estimate, as intended. (Flagged as a
documentation clarification in CHECKPOINT_LOG.md, not a divergence in behaviour.)

BOCPD adaptation (locked decision #12, R8) runs *alongside* this filter as its own component; the
seam here is the ``anomaly`` flag on :meth:`SleepNeedEstimator.update`, which performs the A.1
covariance inflation. Full Bayesian Online Changepoint Detection is out of scope for this module.

Method citation (§16): Kalman/state-space filtering family (Appendix A.1). Pure-Python, no sampling
— the estimator lives outside the decision path's hard guardrails but obeys the same glass-box,
deterministic constraints (no numpy dependency).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

Matrix = List[List[float]]
Vector = List[float]


def cycle_fraction_from_day(cycle_day: Optional[int], period_days: float) -> float:
    """Map a 1-indexed menstrual cycle day to a phase in [0, 1) (period normalised to 1.0, §1.6).

    Returns ``0.0`` when no cycle day is known (non-cyclical users): the seasonal basis then
    degenerates harmlessly into the level (all updates land at phase 0), so ``need`` still tracks.
    """
    if cycle_day is None:
        return 0.0
    return ((int(cycle_day) - 1) % int(period_days)) / float(period_days)


def _basis(cycle_fraction: float, harmonics: int) -> Vector:
    """Seasonal basis row ``[1, cos(2π·1·c), sin(2π·1·c), …]`` (period normalised to 1.0, §1.6)."""
    row: Vector = [1.0]
    for k in range(1, harmonics + 1):
        angle = 2.0 * math.pi * k * cycle_fraction
        row.append(math.cos(angle))
        row.append(math.sin(angle))
    return row


class SleepNeedEstimator:
    """Per-user Kalman state-space estimator of latent sleep need (hours)."""

    def __init__(
        self,
        *,
        state: Vector,
        covariance: Matrix,
        harmonics: int,
        q_level: float,
        q_seasonal: float,
        sigma_r2: float,
        beta1: float,
        r_target: float,
        anomaly_inflation: float,
        min_hours: float,
        max_hours: float,
    ) -> None:
        self._z = list(state)
        self._sigma = [list(row) for row in covariance]
        self._harmonics = int(harmonics)
        self._q_level = float(q_level)
        self._q_seasonal = float(q_seasonal)
        self._sigma_r2 = float(sigma_r2)
        self._beta1 = float(beta1)
        self._r_target = float(r_target)
        self._anomaly_inflation = float(anomaly_inflation)
        self._min_hours = float(min_hours)
        self._max_hours = float(max_hours)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(
        cls, config: Mapping[str, Any], *, level_prior: Optional[float] = None
    ) -> "SleepNeedEstimator":
        """Build an estimator from OPEN(sleep_kalman) constants and a population level prior."""
        harmonics = int(config["sleep_kalman_harmonics"])
        n = 1 + 2 * harmonics
        level = float(level_prior if level_prior is not None else config["sleep_need_default_hours"])
        state = [level] + [0.0] * (n - 1)  # seasonal shape starts flat

        p0_level = float(config["sleep_kalman_p0_level"])
        p0_seasonal = float(config["sleep_kalman_p0_seasonal"])
        covariance = [[0.0] * n for _ in range(n)]
        covariance[0][0] = p0_level
        for i in range(1, n):
            covariance[i][i] = p0_seasonal

        return cls(
            state=state,
            covariance=covariance,
            harmonics=harmonics,
            q_level=float(config["sleep_kalman_q_level"]),
            q_seasonal=float(config["sleep_kalman_q_seasonal"]),
            sigma_r2=float(config["sleep_kalman_sigma_r2"]),
            beta1=float(config["sleep_kalman_beta1"]),
            r_target=float(config["sleep_kalman_r_target"]),
            anomaly_inflation=float(config["sleep_kalman_anomaly_inflation"]),
            min_hours=float(config["sleep_need_min_hours"]),
            max_hours=float(config["sleep_need_max_hours"]),
        )

    # ------------------------------------------------------------------ queries
    def need_raw(self, cycle_fraction: float = 0.0) -> float:
        """Latent need estimate ``s_u`` at a cycle phase (unclamped hours)."""
        basis = _basis(cycle_fraction, self._harmonics)
        return sum(z_i * b_i for z_i, b_i in zip(self._z, basis))

    def need(self, cycle_fraction: float = 0.0) -> float:
        """Reported need estimate, clamped to the safe hours band (the latent stays unclamped)."""
        return max(self._min_hours, min(self._max_hours, self.need_raw(cycle_fraction)))

    @property
    def level(self) -> float:
        """Current baseline level ``ℓ`` (cycle-averaged need)."""
        return self._z[0]

    def uncertainty(self) -> float:
        """Posterior uncertainty proxy = trace of the state covariance (diagnostics only)."""
        return sum(self._sigma[i][i] for i in range(len(self._z)))

    # ------------------------------------------------------------------ update
    def update(
        self,
        *,
        sleep_hours: Optional[float],
        recovery: Optional[float],
        cycle_fraction: float = 0.0,
        anomaly: bool = False,
    ) -> float:
        """One predict/correct step; returns the posterior need at ``cycle_fraction``.

        The correction is applied only when both ``sleep_hours`` and ``recovery`` are present;
        otherwise the step is predict-only (graceful degradation, Appendix A.6). ``anomaly`` flags
        an injury/illness regime change and inflates the level process noise (A.1).
        """
        self._predict(anomaly=anomaly)
        if sleep_hours is not None and recovery is not None:
            self._correct(float(sleep_hours), float(recovery), cycle_fraction)
        return self.need(cycle_fraction)

    def _predict(self, *, anomaly: bool) -> None:
        # Random-walk state transition (F = I): z unchanged, covariance grows by Q (diagonal).
        q_level = self._q_level * (self._anomaly_inflation if anomaly else 1.0)
        self._sigma[0][0] += q_level
        for i in range(1, len(self._z)):
            self._sigma[i][i] += self._q_seasonal

    def _correct(self, sleep_hours: float, recovery: float, cycle_fraction: float) -> None:
        basis = _basis(cycle_fraction, self._harmonics)
        n = len(self._z)

        need_pred = sum(z_i * b_i for z_i, b_i in zip(self._z, basis))
        r_hat = self._r_target + self._beta1 * (sleep_hours - need_pred)
        innovation = recovery - r_hat

        # H = ∂r̂/∂z = −β₁ · basis(c)  (scalar measurement → H is a single row).
        h_row = [-self._beta1 * b_i for b_i in basis]

        # PHt = Σ Hᵀ  (n-vector);  S = H Σ Hᵀ + σ_r²  (scalar).
        p_ht = [sum(self._sigma[i][j] * h_row[j] for j in range(n)) for i in range(n)]
        s = sum(h_row[i] * p_ht[i] for i in range(n)) + self._sigma_r2

        # Kalman gain K = PHt / S; state update z += K · innovation.
        gain = [p_ht[i] / s for i in range(n)]
        for i in range(n):
            self._z[i] += gain[i] * innovation

        # Covariance update Σ -= (PHt)(PHt)ᵀ / S, symmetrised against floating-point drift.
        for i in range(n):
            for j in range(i, n):
                delta = p_ht[i] * p_ht[j] / s
                self._sigma[i][j] -= delta
                self._sigma[j][i] = self._sigma[i][j]

    # ------------------------------------------------------------------ serialization
    def state_snapshot(self) -> Dict[str, Any]:
        """Serialisable slow-parameter snapshot (carried per user by the store)."""
        return {
            "state": list(self._z),
            "covariance": [list(row) for row in self._sigma],
            "harmonics": self._harmonics,
        }

    @classmethod
    def from_snapshot(
        cls, snapshot: Mapping[str, Any], config: Mapping[str, Any]
    ) -> "SleepNeedEstimator":
        """Reconstruct an estimator from a snapshot plus the (static) OPEN(sleep_kalman) constants."""
        return cls(
            state=[float(x) for x in snapshot["state"]],
            covariance=[[float(x) for x in row] for row in snapshot["covariance"]],
            harmonics=int(snapshot["harmonics"]),
            q_level=float(config["sleep_kalman_q_level"]),
            q_seasonal=float(config["sleep_kalman_q_seasonal"]),
            sigma_r2=float(config["sleep_kalman_sigma_r2"]),
            beta1=float(config["sleep_kalman_beta1"]),
            r_target=float(config["sleep_kalman_r_target"]),
            anomaly_inflation=float(config["sleep_kalman_anomaly_inflation"]),
            min_hours=float(config["sleep_need_min_hours"]),
            max_hours=float(config["sleep_need_max_hours"]),
        )
