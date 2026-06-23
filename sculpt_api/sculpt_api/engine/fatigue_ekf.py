"""Per-muscle fatigue EKF — R10 filtered latent (Part II §1.1, R1/R10, locked decision #14).

Per-muscle fatigue ``f_m ∈ [0,1]`` is a **filtered latent**, not a computed accumulator.  The
R1 across-day recurrence is the **predict** step; per-set performance residuals drive the
**correct** step — structurally the same predict/correct pattern as the sleep-need estimator
(§1.5 / A.1).

PREDICT (across-day, called once per muscle per session day)::

    f_m(t) = clip_[0,1]( f_m(t-1) · exp(-ρ_m · Δday)  +  ψ(ω_m(t)) · G_m(t) )
    P(t|t-1) = P(t-1) + q_f                                 (process noise inflation)

where ``ρ_m`` is the per-user per-muscle decay rate (OPEN, defaults to rho_default),
``G_m(t)`` is the within-session fatigue contribution (already computed by bodystate.py),
and ``ψ(ω)`` is the ACWR accumulation modulator (§1.2)::

    ψ(ω) = 1 + λ_acwr · max(0, ω_lo − ω)    with ω_lo = 0.8   (R1/§1.2)

ACWR (§1.2, Part II §1.2)::

    acute_m(t)   = Σ_{k=0}^{6}  L_m(t-k)              (7-day load sum)
    chronic_m(t) = Σ_{k=0}^{27} L_m(t-k) / 4           (28-day mean in 7-day units)
    ω_m(t)       = acute_m(t) / max(chronic_m(t), ε)

CORRECT (per set, only in live mode — planning mode = predict-only per locked decision #10)::

    K  = P · H / (H² · P + σ_obs²)
    f_m ← clip_[0,1]( f_m + K · ε )
    P  ← max(0, (1 − K·H) · P)

Two observation channels (§2.7 objective/subjective fusion):

* **Work residual** (objective, tight σ): ``ε_work = actual_work / prescribed_work - 1``.
  ``H_work = −alpha_work`` (negative — more fatigue ⇒ less work done, so ε > 0 lowers belief).
* **RPE residual** (subjective, wide σ): ``ε_rpe = rpe_actual − ŷ_rpe`` where
  ``ŷ_rpe = rpe_scale · f_m + rpe_offset``.  ``H_rpe = rpe_scale`` (positive — higher fatigue ⇒
  higher predicted RPE, so ε > 0 raises belief).

Identifiability: within a session only ``f_m`` is free; ``R(t)`` is held from morning wearables
and ``C_e`` is slow (locked decision #14 / Part II §1.1).

Scope guard (locked decision #10): the filter internals (ε, gain K, posterior variance P) are
**never** surfaced to the user — only the posterior mean feeds readiness/decision.  Planning mode
(empty session_progress) runs predict-only; correct step is skipped until the first set is logged.

Method citation (§16): Kalman/state-space filtering family (Appendix A.1, same as sleep-need).
Sign-constrained EKF updates per Khosravi et al., ``Learning from Sparse Data by Exploiting
Monotonicity Constraints'', UAI 2012 (R5).  ACWR modulation: established in sports-science
(Gabbett 2016, Hulin et al. 2016) and formalised in §1.2.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

_EPSILON = 1e-8


# ---------------------------------------------------------------------------
# ACWR helpers (§1.2)
# ---------------------------------------------------------------------------

def acwr_modulator(omega: float, lambda_acwr: float, omega_lo: float = 0.8) -> float:
    """``ψ(ω) = 1 + λ_acwr · max(0, ω_lo − ω)`` — monotone, ≥1 when chronic load low (§1.2).

    When the chronic load is in the healthy band (ω ≥ ω_lo ≈ 0.8) the modulator equals 1 and
    ACWR has no effect.  Below the band the same session volume fatigues more — the "underprepared"
    amplification of §8 interaction primitive 2.
    """
    return 1.0 + float(lambda_acwr) * max(0.0, float(omega_lo) - float(omega))


def compute_acwr(daily_loads: List[float]) -> float:
    """Compute per-muscle ACWR from the daily load history (most-recent last).

    ``acute = Σ_{last 7 days}``;  ``chronic = Σ_{last 28 days} / 4`` (scaled to 7-day units).
    Returns 0.0 when no history exists (load windows empty → cold-start, ψ = 1+λ).
    """
    if not daily_loads:
        return 0.0
    acute = sum(daily_loads[-7:])
    chronic_sum = sum(daily_loads[-28:])
    chronic = chronic_sum / 4.0  # convert 28-day sum to 7-day-equivalent mean
    return acute / max(chronic, _EPSILON)


# ---------------------------------------------------------------------------
# Per-muscle state container
# ---------------------------------------------------------------------------

class MuscleFatigueState:
    """Mutable per-muscle latent state: posterior ``(f_m, P)`` and ACWR load history.

    ``daily_loads``: list of per-day volume load values (appended each session day, capped at 28).
    ``f``: current posterior mean of ``f_m ∈ [0,1]``.
    ``p``: current posterior variance ``P ≥ 0``.
    """

    __slots__ = ("f", "p", "daily_loads")

    def __init__(
        self,
        *,
        f: float = 0.0,
        p: float,
        daily_loads: Optional[List[float]] = None,
    ) -> None:
        self.f = max(0.0, min(1.0, float(f)))
        self.p = max(0.0, float(p))
        self.daily_loads: List[float] = list(daily_loads or [])[-28:]

    # ------------------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        """Serialisable snapshot for persistence (§3.3 LatentState)."""
        return {"f": self.f, "p": self.p, "daily_loads": list(self.daily_loads)}

    @classmethod
    def from_snapshot(cls, snap: Mapping[str, Any], *, default_p: float) -> "MuscleFatigueState":
        """Re-hydrate from a persisted snapshot."""
        return cls(
            f=float(snap.get("f", 0.0)),
            p=float(snap.get("p", default_p)),
            daily_loads=list(snap.get("daily_loads", [])),
        )


# ---------------------------------------------------------------------------
# EKF
# ---------------------------------------------------------------------------

class FatigueEKF:
    """Scalar extended Kalman filter for per-muscle fatigue latents.

    One ``FatigueEKF`` instance is shared across muscles (stateless; the per-muscle state is
    held in ``MuscleFatigueState`` objects outside, stored per user in ``api/store.py``).

    All tuning constants are OPEN (§5 / Part II §5) and read from the engine ``config``:

    * ``OPEN(fatigue_decay_rate_default)`` ρ_default — per-muscle decay rate (days⁻¹).
    * ``OPEN(fatigue_process_noise)`` q_f — predict-step variance inflation.
    * ``OPEN(acwr_lambda)`` λ_acwr — ACWR amplification strength.
    * ``OPEN(perf_obs_noise_work)`` σ_work² — work residual noise (tight, objective).
    * ``OPEN(perf_obs_noise_rpe)`` σ_rpe² — RPE residual noise (wide, subjective).
    * ``OPEN(perf_link_alpha_work)`` — magnitude of H for work channel.
    * ``OPEN(perf_link_rpe_scale)`` — slope of the RPE forward model (``ŷ_rpe = scale·f + offset``).
    * ``OPEN(perf_link_rpe_offset)`` — intercept of the RPE forward model.
    * ``OPEN(fatigue_p0)`` — initial posterior variance for a cold-start muscle.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        self._rho_default = float(config.get("fatigue_decay_rate_default", 0.35))
        self._q_f = float(config.get("fatigue_process_noise", 1e-3))
        self._lambda_acwr = float(config.get("acwr_lambda", 0.5))
        self._sigma_work2 = float(config.get("perf_obs_noise_work", 0.05))
        self._sigma_rpe2 = float(config.get("perf_obs_noise_rpe", 0.15))
        self._alpha_work = float(config.get("perf_link_alpha_work", 1.0))
        self._rpe_scale = float(config.get("perf_link_rpe_scale", 5.0))
        self._rpe_offset = float(config.get("perf_link_rpe_offset", 2.0))
        self._p0 = float(config.get("fatigue_p0", 0.05))

    # ------------------------------------------------------------------
    def default_state(self, f: float = 0.0) -> MuscleFatigueState:
        """Return a cold-start state at the population prior (f given, P = p0)."""
        return MuscleFatigueState(f=f, p=self._p0)

    # ------------------------------------------------------------------
    # PREDICT
    # ------------------------------------------------------------------

    def predict(
        self,
        state: MuscleFatigueState,
        *,
        delta_day: int,
        G_m: float,
        rho: Optional[float] = None,
        load_today: float = 0.0,
    ) -> MuscleFatigueState:
        """Run the across-day PREDICT step for one muscle.

        Args:
            state:      Current posterior state (f, P, load history).
            delta_day:  Integer days since muscle was last loaded (Δday ≥ 0).
            G_m:        Within-session fatigue contribution computed from actuals (§1.1 G_m).
            rho:        Per-user per-muscle decay rate; uses ``rho_default`` when None.
            load_today: Total volume load added today (appended to load history for ACWR).

        Returns:
            New ``MuscleFatigueState`` with updated ``(f, P, daily_loads)``.
        """
        rho_val = float(rho) if rho is not None else self._rho_default
        delta = max(0, int(delta_day))

        # Update load history (append today; keep ≤28 entries)
        new_loads = list(state.daily_loads) + [max(0.0, float(load_today))]
        if len(new_loads) > 28:
            new_loads = new_loads[-28:]

        # ACWR and accumulation modulator (§1.2)
        omega = compute_acwr(new_loads)
        psi = acwr_modulator(omega, self._lambda_acwr)

        # Exponential decay + ACWR-modulated G_m contribution
        decay_factor = math.exp(-rho_val * delta)
        f_pred = state.f * decay_factor + psi * max(0.0, float(G_m))
        f_pred = max(0.0, min(1.0, f_pred))

        # Process noise inflation (flat prior on predict step)
        p_pred = state.p + self._q_f

        return MuscleFatigueState(f=f_pred, p=p_pred, daily_loads=new_loads)

    # ------------------------------------------------------------------
    # CHANGE-POINT covariance reset (C-BOCPD / R8)
    # ------------------------------------------------------------------

    def reset_covariance_on_changepoint(
        self,
        state: MuscleFatigueState,
        *,
        reset_var: Optional[float] = None,
    ) -> MuscleFatigueState:
        """Reset (inflate) the posterior covariance ``Σ`` to its prior on a detected regime change.

        R8 (Part II §1.4/§1.5): when BOCPD declares a probable change point for this muscle, the
        principled response is to **reset ``Σ(t|t)`` toward its prior** so the next correct step
        re-converges fast — replacing the hand-tuned flat ``q_f`` inflation as the *regime-change*
        mechanism (``q_f`` remains the ordinary gradual-drift floor in :meth:`predict`).  The
        posterior **mean ``f_m`` is left untouched** (locked decision #10: estimation only; the
        decision still reads the mean).  Idempotent and monotone — never lowers ``P``.

        Citation (§16): Adams & MacKay (2007) BOCD; Kalman covariance reset on change.
        """
        target = float(reset_var) if reset_var is not None else self._p0
        new_p = max(state.p, target)
        if new_p == state.p:
            return state
        return MuscleFatigueState(f=state.f, p=new_p, daily_loads=list(state.daily_loads))

    # ------------------------------------------------------------------
    # CORRECT — two channels
    # ------------------------------------------------------------------

    def correct_work(
        self,
        state: MuscleFatigueState,
        *,
        actual_work: float,
        prescribed_work: float,
    ) -> MuscleFatigueState:
        """Correct with the **objective work residual** (§1.1 / §2.7).

        ``ε_work = actual_work / prescribed_work - 1``  (positive ⇒ did more than expected).
        ``H = -alpha_work`` (negative: higher fatigue ⇒ less work done; more work ⇒ lower belief).

        Sign invariant (R5 monotone constraint): ε > 0 lowers f_m, ε < 0 raises it — can never
        cite fatigue moving in the physiologically wrong direction.
        """
        if prescribed_work <= _EPSILON:
            return state
        epsilon = (float(actual_work) / float(prescribed_work)) - 1.0
        H = -self._alpha_work  # negative
        return self._ekf_update(state, epsilon=epsilon, H=H, sigma2=self._sigma_work2)

    def correct_rpe(
        self,
        state: MuscleFatigueState,
        *,
        rpe_actual: float,
    ) -> MuscleFatigueState:
        """Correct with the **RPE residual** (§1.1 / §2.7 subjective channel).

        Forward model: ``ŷ_rpe = rpe_scale · f_m + rpe_offset`` (linear monotone, OPEN).
        ``H = rpe_scale`` (positive: higher fatigue ⇒ higher predicted RPE).
        ``ε_rpe = rpe_actual − ŷ_rpe`` (positive ⇒ felt harder ⇒ fatigue underestimated).
        """
        rpe_hat = self._rpe_scale * state.f + self._rpe_offset
        epsilon = float(rpe_actual) - rpe_hat
        H = self._rpe_scale  # positive
        return self._ekf_update(state, epsilon=epsilon, H=H, sigma2=self._sigma_rpe2)

    # ------------------------------------------------------------------
    # Internal EKF core
    # ------------------------------------------------------------------

    def _ekf_update(
        self,
        state: MuscleFatigueState,
        *,
        epsilon: float,
        H: float,
        sigma2: float,
    ) -> MuscleFatigueState:
        """Scalar EKF update (Part II §1.1, R10).

        ``K = P·H / (H²·P + σ²)``
        ``f ← clip_[0,1]( f + K·ε )``
        ``P ← max(0, (1 − K·H)·P)``
        """
        denom = H * H * state.p + sigma2
        if abs(denom) < _EPSILON:
            return state
        K = state.p * H / denom
        f_new = max(0.0, min(1.0, state.f + K * epsilon))
        p_new = max(0.0, (1.0 - K * H) * state.p)
        return MuscleFatigueState(f=f_new, p=p_new, daily_loads=list(state.daily_loads))


# ---------------------------------------------------------------------------
# Per-user latent store snapshot helpers
# ---------------------------------------------------------------------------

def muscle_states_snapshot(
    states: Mapping[str, MuscleFatigueState],
) -> Dict[str, Any]:
    """Serialise a dict of muscle→state to a JSON-safe dict for persistence (§3.3 LatentState)."""
    return {muscle: state.snapshot() for muscle, state in states.items()}


def muscle_states_from_snapshot(
    snap: Mapping[str, Any],
    default_p: float,
) -> Dict[str, MuscleFatigueState]:
    """Re-hydrate muscle states from a persisted snapshot."""
    return {
        muscle: MuscleFatigueState.from_snapshot(s, default_p=default_p)
        for muscle, s in snap.items()
    }
