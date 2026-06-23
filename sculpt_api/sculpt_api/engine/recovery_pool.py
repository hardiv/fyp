"""Hierarchical partial-pooling estimator for per-muscle recovery rates — R2 (Part I §15 R2,
Part II §1.4, locked decision #7).

Per-user per-muscle recovery rate ``ρ_m^u`` (the fatigue decay constant used by the EKF predict
step, ``f_m·exp(−ρ_m^u·Δday)``) cannot identify from sparse logs if each muscle is fit
independently (Part I §7/§13).  R2 decomposes it in **log space** into three additive levels so each
muscle borrows strength from the user's global recovery and from its muscle class::

    log ρ_m^u  =  γ_u  +  c_{class(m)}  +  δ_m^u

* ``γ_u``           — personal **global** recovery factor (one scalar per user).  **Largest prior
  variance** ⇒ it absorbs most of each observation and **moves first** (well-identified: every
  muscle's rest-gap innovation informs it).  Prior ``γ_u ~ N(0, σ_γ²)``.
* ``c_{class(m)}``  — shared **muscle-class** offset (``large_compound_mover`` / ``small_isolator`` /
  ``core``; partition is ``OPEN(muscle_class_partition)``, declared as editable KB data in
  ``kb/muscle_classes.py`` — the engine is partition-agnostic and reads the map).  Prior
  ``c_class ~ N(μ_class, σ_class²)``.
* ``δ_m^u``         — tightly-shrunk **per-muscle deviation**.  Prior ``δ_m^u ~ N(0, σ_δ²)`` with
  ``σ_δ ≪ σ_γ`` so an individual muscle only departs from ``γ_u + c_class`` under strong evidence;
  it **moves last**.

**Observation model (the R10 rest-gap innovation — closes the §13 observability risk).**  Because
``f_m`` is now a *filtered* latent (§1.1/R10), across a rest gap with no intervening load the
discrepancy between the predicted decay ``f_before·exp(−ρ·Δ)`` and the corrected ``f_after`` at the
next loading is a noisy observation of the rate::

    ρ̂  =  −ln(f_after / f_before) / Δ        (a single rest-gap estimate)
    y   =  ln ρ̂                               (observation in the additive log space)

We treat ``y = γ_u + c_class + δ_m^u + ε`` with ``ε ~ N(0, σ_obs²)`` and run an **online Gaussian
partial-pooling update**: the three independent-Gaussian components are updated jointly by the
classic *sum-of-Gaussians* measurement update (each component's posterior mean moves by its
Kalman gain ``K_i = P_i / (ΣP + σ_obs²)`` times the shared innovation).  Because
``P_γ > P_class > P_δ``, the gain ordering ``K_γ > K_class > K_δ`` is guaranteed — this is exactly
the R2 "``γ_u`` moves first, ``δ_m^u`` last" property, derived rather than asserted.

**Forgetting / tracking.**  A variance *floor* on each component keeps its Kalman gain from
collapsing to zero, so (a) under a static truth the estimate still converges (no permanent
shrinkage bias — pooling does not bias the asymptote), and (b) it can track slow drift.  An
``injury`` flag applies a one-shot variance inflation for fast re-convergence — the R2 "injury
inflation" seam that **R8 BOCPD** (next checkpoint) upgrades to principled change-point evidence.

Pure-Python (no numpy): the shipped engine path stays dependency-light and deterministic.

Method citations (§16): hierarchical / partial-pooling Bayesian shrinkage (Gelman & Hill 2007,
James–Stein shrinkage); Gaussian sequential update from the Kalman/state-space family already cited
for A.1 (sleep need) and R10 (fatigue EKF).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from sculpt_api.engine.bocpd import BOCPD

_EPSILON = 1e-9


# ---------------------------------------------------------------------------
# Scalar Gaussian belief (mean, variance)
# ---------------------------------------------------------------------------

@dataclass
class _Gaussian:
    """A scalar Gaussian posterior ``N(mean, var)`` with a variance floor (forgetting)."""

    mean: float
    var: float

    def floored(self, floor: float) -> None:
        if self.var < floor:
            self.var = floor


# ---------------------------------------------------------------------------
# Pooled estimator
# ---------------------------------------------------------------------------

class RecoveryRatePooler:
    """Online hierarchical partial-pooling estimator of ``ρ_m^u`` (R2 / §1.4).

    State (all in log-rate space):

    * ``_user_gamma[user]``          → ``γ_u`` belief.
    * ``_class_offset[class]``       → ``c_class`` belief (shared across users).
    * ``_muscle_delta[(user,muscle)]``→ ``δ_m^u`` belief.

    Construct from the engine ``config`` and a ``muscle→class`` map (KB data, so the engine stays
    partition-agnostic).  ``rho(user, muscle)`` returns the current pooled rate; ``decomposition``
    exposes ``(γ_u, c_class, δ_m^u)`` so attribution/explanations can read the breakdown.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        muscle_class_map: Mapping[str, str],
    ) -> None:
        self._muscle_class = dict(muscle_class_map)

        # Prior variances (R2: σ_δ ≪ σ_γ so γ moves first, δ last).
        self._sigma_gamma2 = float(config.get("recovery_pool_sigma_gamma2", 0.25))
        self._sigma_class2 = float(config.get("recovery_pool_sigma_class2", 0.06))
        self._sigma_delta2 = float(config.get("recovery_pool_sigma_delta2", 0.01))

        # Observation noise on a single rest-gap log-rate estimate (wide — these are noisy).
        self._sigma_obs2 = float(config.get("recovery_pool_obs_noise2", 0.20))

        # Variance floors (forgetting): keep gains non-zero ⇒ convergence + tracking.  The ordering
        # is INVERTED relative to the prior variances on purpose: the global factor γ_u is a stable
        # trait (low long-run process noise ⇒ small floor, it settles once identified), whereas the
        # per-muscle deviation δ_m^u is where slow drift / minor regime change lives (larger floor).
        # This also fixes the asymptote: a large γ floor would let γ keep absorbing each muscle's
        # residual forever and bias the per-muscle estimate; with γ settled, the persistent residual
        # for a muscle flows to δ, so the per-muscle rate converges to truth (parity at abundance).
        self._floor_gamma = float(config.get("recovery_pool_floor_gamma", 1e-4))
        self._floor_class = float(config.get("recovery_pool_floor_class", 3e-4))
        self._floor_delta = float(config.get("recovery_pool_floor_delta", 2e-3))

        # One-shot variance inflation applied on a detected change point (C-BOCPD) — or, in the legacy
        # fallback, when an injury is flagged. The magnitude is shared; what R8 changes is the TRIGGER.
        self._injury_inflation = float(config.get("recovery_pool_injury_inflation", 25.0))

        # C-BOCPD (R8): when enabled, a per-(user,muscle) Adams–MacKay detector runs on the log-rate
        # stream and DRIVES the inflation above (data-driven), with the injury flag as corroborating
        # evidence; when disabled, the legacy one-shot injury inflation is the trigger (the seam R8
        # upgrades). Default OFF when the key is absent so isolation configs (and the verified C-POOL
        # data-efficiency numbers) keep the pure partial-pooling behaviour; the shipped KB sets it on.
        self._use_bocpd = bool(config.get("recovery_pool_use_bocpd", False))
        self._cp_config = dict(config)
        self._bocpd: Dict[Tuple[str, str], BOCPD] = {}
        self._cp_pending: Dict[str, set] = {}

        # Population mean log-rate per class (μ_class).  Neutral default = log(ρ_default) for every
        # class: we do NOT seed per-class structure (the partition is OPEN); class offsets are
        # *learned* from data.  Keeping the prior class-agnostic also keeps the comparison against
        # the no-pooling baseline honest — any data-efficiency win comes from cross-muscle sharing,
        # not a lucky prior.
        rho_default = float(config.get("fatigue_decay_rate_default", 0.35))
        default_mu = math.log(max(rho_default, _EPSILON))
        mu_class_cfg: Mapping[str, float] = config.get("recovery_pool_mu_class", {}) or {}
        self._mu_class: Dict[str, float] = {}
        for cls in set(self._muscle_class.values()):
            self._mu_class[cls] = float(mu_class_cfg.get(cls, default_mu))

        self._user_gamma: Dict[str, _Gaussian] = {}
        self._class_offset: Dict[str, _Gaussian] = {}
        self._muscle_delta: Dict[Tuple[str, str], _Gaussian] = {}
        # Users for whom at least one observation has been incorporated (cold-start gate for the EKF).
        self._seen_users: set = set()

    # ------------------------------------------------------------------
    # Class lookup
    # ------------------------------------------------------------------

    def class_of(self, muscle: str) -> str:
        """Muscle class, defaulting to ``core`` for an unmapped muscle (graceful, A.6)."""
        return self._muscle_class.get(muscle, "core")

    # ------------------------------------------------------------------
    # Lazy belief accessors (seed at prior on first touch)
    # ------------------------------------------------------------------

    def _gamma(self, user: str) -> _Gaussian:
        g = self._user_gamma.get(user)
        if g is None:
            g = _Gaussian(mean=0.0, var=self._sigma_gamma2)
            self._user_gamma[user] = g
        return g

    def _class(self, cls: str) -> _Gaussian:
        c = self._class_offset.get(cls)
        if c is None:
            c = _Gaussian(mean=self._mu_class.get(cls, 0.0), var=self._sigma_class2)
            self._class_offset[cls] = c
        return c

    def _delta(self, user: str, muscle: str) -> _Gaussian:
        key = (user, muscle)
        d = self._muscle_delta.get(key)
        if d is None:
            d = _Gaussian(mean=0.0, var=self._sigma_delta2)
            self._muscle_delta[key] = d
        return d

    # ------------------------------------------------------------------
    # Estimate readout
    # ------------------------------------------------------------------

    def decomposition(self, user: str, muscle: str) -> Dict[str, Any]:
        """Return the additive log-space decomposition for attribution/explanations.

        Keys: ``class`` (name), ``gamma``, ``c_class``, ``delta``, ``log_rho``, ``rho``.
        Reads the priors for an unseen user/muscle (does not mutate state beyond lazy seeding).
        """
        cls = self.class_of(muscle)
        gamma = self._gamma(user).mean
        c_class = self._class(cls).mean
        delta = self._delta(user, muscle).mean
        log_rho = gamma + c_class + delta
        return {
            "class": cls,
            "gamma": gamma,
            "c_class": c_class,
            "delta": delta,
            "log_rho": log_rho,
            "rho": math.exp(log_rho),
        }

    def rho(
        self,
        user: str,
        muscle: str,
        default: Optional[float] = None,
    ) -> Optional[float]:
        """Current pooled ``ρ_m^u``.

        Returns ``default`` (the EKF's ``rho_default`` cold-start fallback) when **no** observation
        has been incorporated for this user yet, so the live EKF path is byte-identical to the
        pre-R2 behaviour until the pooler has actually learned something.
        """
        if user not in self._seen_users:
            return default
        return math.exp(self.decomposition(user, muscle)["log_rho"])

    def has_estimate(self, user: str) -> bool:
        """True once at least one rest-gap innovation has updated this user's belief."""
        return user in self._seen_users

    # ------------------------------------------------------------------
    # Observation: a single log-rate measurement (the partial-pooling update)
    # ------------------------------------------------------------------

    def observe_log_rate(
        self,
        user: str,
        muscle: str,
        y: float,
        *,
        obs_noise2: Optional[float] = None,
        injury: bool = False,
    ) -> Dict[str, float]:
        """Incorporate one log-rate observation ``y = γ_u + c_class + δ_m^u + ε`` (R2 update).

        Joint *sum-of-Gaussians* Kalman update over the three independent components::

            r   = y − (γ̂ + ĉ + δ̂)                 (shared innovation)
            S   = P_γ + P_c + P_δ + σ_obs²          (innovation variance)
            K_i = P_i / S                           (per-component gain; K_γ > K_c > K_δ)
            mean_i ← mean_i + K_i · r
            P_i    ← (1 − K_i) · P_i

        Returns the per-component gains ``{"k_gamma","k_class","k_delta"}`` plus ``"changepoint"``
        (1.0 if a regime change was declared this step, else 0.0) — diagnostics only.

        **C-BOCPD (R8):** when ``use_bocpd`` is on, the raw log-rate ``y`` is fed to this
        ``(user,muscle)``'s Adams–MacKay detector (with ``injury`` as *corroborating* evidence, a
        local hazard boost); a declared change inflates all three variances once for fast
        re-convergence.  When off, the legacy behaviour holds: ``injury`` alone inflates the variances
        (the seam R8 upgrades).
        """
        cls = self.class_of(muscle)
        g = self._gamma(user)
        c = self._class(cls)
        d = self._delta(user, muscle)

        changepoint = False
        if self._use_bocpd:
            if self._detector(user, muscle).update(float(y), corroborating=injury):
                changepoint = True
                g.var *= self._injury_inflation
                c.var *= self._injury_inflation
                d.var *= self._injury_inflation
                self._cp_pending.setdefault(user, set()).add(muscle)
        elif injury:
            g.var *= self._injury_inflation
            c.var *= self._injury_inflation
            d.var *= self._injury_inflation

        sigma_obs2 = float(obs_noise2) if obs_noise2 is not None else self._sigma_obs2

        innovation = float(y) - (g.mean + c.mean + d.mean)
        S = g.var + c.var + d.var + sigma_obs2
        if S < _EPSILON:
            return {"k_gamma": 0.0, "k_class": 0.0, "k_delta": 0.0,
                    "changepoint": 1.0 if changepoint else 0.0}

        k_gamma = g.var / S
        k_class = c.var / S
        k_delta = d.var / S

        g.mean += k_gamma * innovation
        c.mean += k_class * innovation
        d.mean += k_delta * innovation

        g.var = (1.0 - k_gamma) * g.var
        c.var = (1.0 - k_class) * c.var
        d.var = (1.0 - k_delta) * d.var

        # Variance floors (forgetting): keep gains alive for convergence + tracking.
        g.floored(self._floor_gamma)
        c.floored(self._floor_class)
        d.floored(self._floor_delta)

        self._seen_users.add(user)
        return {"k_gamma": k_gamma, "k_class": k_class, "k_delta": k_delta,
                "changepoint": 1.0 if changepoint else 0.0}

    # ------------------------------------------------------------------
    # BOCPD detectors (C-BOCPD / R8) — one per (user, muscle), lazily constructed
    # ------------------------------------------------------------------

    def _detector(self, user: str, muscle: str) -> BOCPD:
        key = (user, muscle)
        det = self._bocpd.get(key)
        if det is None:
            det = BOCPD.from_config(self._cp_config)
            self._bocpd[key] = det
        return det

    def consume_changepoints(self, user: str) -> List[str]:
        """Pop and return the muscles where a change point was declared since the last consume.

        Used by the diagnostic ``/v1/outcome`` ``changepoint`` channel (muscle NAMES only — never
        run-length posteriors or probabilities; §4.4 no-belief-surfacing) and to reset the affected
        EKF covariance for fast re-convergence.
        """
        muscles = self._cp_pending.pop(user, set())
        return sorted(muscles)

    # ------------------------------------------------------------------
    # Observation: a rest-gap innovation (R10 observable → log-rate)
    # ------------------------------------------------------------------

    @staticmethod
    def rest_gap_log_rate(
        f_before: float,
        f_after: float,
        delta_day: float,
    ) -> Optional[float]:
        """Convert a rest-gap pair to a log-rate observation ``y = ln(−ln(f_after/f_before)/Δ)``.

        Returns ``None`` when the gap is uninformative (no elapsed time, or fatigue did not decay /
        is degenerate) — those rows are skipped rather than feeding a NaN into the pooler.
        """
        delta = float(delta_day)
        fb = float(f_before)
        fa = float(f_after)
        if delta <= 0.0 or fb <= _EPSILON or fa <= _EPSILON or fa >= fb:
            return None
        rho_hat = -math.log(fa / fb) / delta
        if rho_hat <= _EPSILON:
            return None
        return math.log(rho_hat)

    def update_from_rest_gap(
        self,
        user: str,
        muscle: str,
        *,
        f_before: float,
        f_after: float,
        delta_day: float,
        injury: bool = False,
    ) -> bool:
        """Feed one rest-gap innovation; returns True if it was informative (incorporated)."""
        y = self.rest_gap_log_rate(f_before, f_after, delta_day)
        if y is None:
            return False
        self.observe_log_rate(user, muscle, y, injury=injury)
        return True

    # ------------------------------------------------------------------
    # Persistence (§3.3 LatentState slow-param snapshot)
    # ------------------------------------------------------------------

    def snapshot(self) -> Dict[str, Any]:
        """JSON-safe snapshot of all learned beliefs."""
        return {
            "user_gamma": {u: [g.mean, g.var] for u, g in self._user_gamma.items()},
            "class_offset": {c: [o.mean, o.var] for c, o in self._class_offset.items()},
            "muscle_delta": {
                f"{u}\t{m}": [d.mean, d.var] for (u, m), d in self._muscle_delta.items()
            },
            "seen_users": sorted(self._seen_users),
        }

    def load_snapshot(self, snap: Mapping[str, Any]) -> None:
        """Re-hydrate beliefs from a snapshot (in place)."""
        for u, (mean, var) in (snap.get("user_gamma") or {}).items():
            self._user_gamma[u] = _Gaussian(mean=float(mean), var=float(var))
        for c, (mean, var) in (snap.get("class_offset") or {}).items():
            self._class_offset[c] = _Gaussian(mean=float(mean), var=float(var))
        for key, (mean, var) in (snap.get("muscle_delta") or {}).items():
            u, _, m = key.partition("\t")
            self._muscle_delta[(u, m)] = _Gaussian(mean=float(mean), var=float(var))
        for u in snap.get("seen_users") or []:
            self._seen_users.add(u)
