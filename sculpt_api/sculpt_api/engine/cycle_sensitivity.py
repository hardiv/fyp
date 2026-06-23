"""Learned cycle-sensitivity ``β_phase`` — the §7 flagship personalisation (DESIGN_REFERENCE §7, R5).

Population cycle science is *contested*: how much the luteal phase worsens recovery varies widely
between people and is weak at the population level. So this is the case study where personalisation
does the real work — a **weak** population prior with a fast-moving personal posterior (#7).

What it estimates. A single per-user scalar ``β_phase ≥ 0`` — the user's cycle sensitivity — entering
the systemic-recovery model as the luteal modulation of the sleep-deficit cost (the shipped
``m_phase(c) = 1 + β_phase·luteal(c)`` of ``engine/bodystate.py``, with ``β_phase`` made personal
instead of a fixed catalogue constant). ``luteal(c) = max(0, sin(2π(c−0.5)))`` is 0 across the
follicular half and peaks at mid-luteal.

Identifiability. ``β_phase`` is revealed only by **luteal-phase days with a sleep deficit**: there the
observed recovery falls below the follicular-baseline prediction by ``≈ k_sleep·β_phase·δ_sleep·luteal(c)``.
A follicular day, or any day with no sleep deficit, carries no information (``H = 0``) → predict-only.
This mirrors the sleep-need estimator: a scalar latent, recovery as the supervising outcome (no policy
reward), a population prior expressed as a warm-start, personalised from data.

Filter. Scalar Kalman/RLS on ``β_phase`` with a weak prior variance ``P0`` (posterior dominates) and a
small process noise ``q`` (slow drift). Forward model (linear in ``β_phase``)::

    r̂(t) = r0 − k_sleep · δ_sleep(t) · (1 + β_phase · luteal(c(t)))
    H     = ∂r̂/∂β_phase = − k_sleep · δ_sleep(t) · luteal(c(t))           (≤ 0)
    K     = P·H / (H²·P + σ_r²) ;  β ← clip_{[0,max]}(β + K·(r − r̂)) ;  P ← (1 − K·H)·P

``r0`` (zero-deficit recovery) and ``k_sleep`` (recovery lost per hour of deficit, follicular) are
population-anchored knowns (pinned, like ``β₁`` in the sleep-need filter); ``β_phase`` is the learned
latent. The sign constraint ``β_phase ≥ 0`` (R5 monotone — luteal cannot *improve* recovery) is
enforced on the reported estimate. Pure-Python, deterministic; no numpy, no sampling.

> **Integration status.** Wired into the live engine. The per-user posterior ``β_phase`` is
> persisted in ``api/store.py`` and supplied to ``bodystate`` via the ``cycle_phase_amp_override``
> config key (set on the ``/v1/recommend`` path, updated from the recovery outcome on
> ``/v1/outcome``), replacing the fixed catalogue ``prior_strength``. A cold user's posterior equals
> the population prior, so an unseen user reproduces the catalogue behaviour exactly.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional


def luteal_weight(cycle_fraction: Optional[float]) -> float:
    """``luteal(c) = max(0, sin(2π(c−0.5)))`` — 0 across the follicular half, peak at mid-luteal."""
    if cycle_fraction is None:
        return 0.0
    return max(0.0, math.sin(2.0 * math.pi * (float(cycle_fraction) - 0.5)))


class CycleSensitivityEstimator:
    """Per-user scalar Kalman/RLS estimator of the cycle sensitivity ``β_phase``."""

    def __init__(
        self,
        *,
        beta: float,
        p: float,
        r0: float,
        k_sleep: float,
        q: float,
        sigma_r2: float,
        beta_min: float,
        beta_max: float,
    ) -> None:
        self._beta = float(beta)
        self._p = float(p)
        self._r0 = float(r0)
        self._k_sleep = float(k_sleep)
        self._q = float(q)
        self._sigma_r2 = float(sigma_r2)
        self._beta_min = float(beta_min)
        self._beta_max = float(beta_max)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(
        cls, config: Mapping[str, Any], *, prior_mean: Optional[float] = None
    ) -> "CycleSensitivityEstimator":
        """Build from OPEN(cycle_sens) constants; ``prior_mean`` overrides the (weak) population prior."""
        return cls(
            beta=float(prior_mean if prior_mean is not None else config["cycle_sens_prior_mean"]),
            p=float(config["cycle_sens_p0"]),
            r0=float(config["cycle_sens_r0"]),
            k_sleep=float(config["cycle_sens_k_sleep"]),
            q=float(config["cycle_sens_q"]),
            sigma_r2=float(config["cycle_sens_sigma_r2"]),
            beta_min=float(config["cycle_sens_min"]),
            beta_max=float(config["cycle_sens_max"]),
        )

    # ------------------------------------------------------------------ queries
    @property
    def beta_raw(self) -> float:
        """Latent ``β_phase`` (unclamped)."""
        return self._beta

    def sensitivity(self) -> float:
        """Reported cycle sensitivity, sign-clamped to ``[β_min, β_max]`` (R5)."""
        return max(self._beta_min, min(self._beta_max, self._beta))

    def uncertainty(self) -> float:
        """Posterior variance ``P`` (diagnostics only)."""
        return self._p

    # ------------------------------------------------------------------ update
    def update(
        self,
        *,
        sleep_deficit: Optional[float],
        recovery: Optional[float],
        cycle_fraction: Optional[float],
    ) -> float:
        """One predict/correct step; returns the posterior sensitivity.

        Predict always inflates ``P`` by ``q`` (slow drift). Correct runs only when the observation
        carries information: ``recovery`` present, a positive ``sleep_deficit``, and a luteal phase
        (``luteal>0``) — otherwise ``H=0`` and the step is predict-only (graceful degradation).
        """
        self._p += self._q  # predict (random-walk on β_phase)

        luteal = luteal_weight(cycle_fraction)
        if recovery is None or sleep_deficit is None or sleep_deficit <= 0.0 or luteal <= 0.0:
            return self.sensitivity()

        deficit = float(sleep_deficit)
        r_hat = self._r0 - self._k_sleep * deficit * (1.0 + self._beta * luteal)
        innovation = float(recovery) - r_hat

        h = -self._k_sleep * deficit * luteal           # ∂r̂/∂β_phase ≤ 0
        s = h * h * self._p + self._sigma_r2
        gain = self._p * h / s
        self._beta += gain * innovation
        # Project onto the sign half-line β ≥ β_min (R5 monotone constraint).
        if self._beta < self._beta_min:
            self._beta = self._beta_min
        self._p = (1.0 - gain * h) * self._p
        return self.sensitivity()

    # ------------------------------------------------------------------ serialization
    def state_snapshot(self) -> Dict[str, Any]:
        """Serialisable slow-parameter snapshot (per-user, for the store)."""
        return {"beta": self._beta, "p": self._p}

    @classmethod
    def from_snapshot(
        cls, snapshot: Mapping[str, Any], config: Mapping[str, Any]
    ) -> "CycleSensitivityEstimator":
        """Reconstruct from a snapshot plus the (static) OPEN(cycle_sens) constants."""
        est = cls.from_config(config)
        est._beta = float(snapshot["beta"])
        est._p = float(snapshot["p"])
        return est
