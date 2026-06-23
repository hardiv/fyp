"""Sleep-need estimator variants for the selection benchmark (EVAL-ONLY).

Six "ways to draw the green line" — the per-user sleep-need threshold (DESIGN_REFERENCE A.1):

  1. ``sign``             need += a · sign(r* − r̂-error)   — direction only.
  2. ``proportional``     need += a · error                — sized in recovery units.
  3. ``hours-unit``       need += gain · error / β₁        — error converted to interpretable hours.
  5. ``geometric``        hand-crafted asymmetric rule on the dot's position (most legible, no season).
  5b. ``geometric-smooth`` the geometric rule, eased + slew-rate capped.
  4. ``kalman``           the **PRODUCTION** state-space estimator (``engine.sleep_need``).

Rules 1–5b are EVAL-ONLY comparators: ported verbatim from the retired root script
``../sleep_need_rules_compare.py`` and deliberately reimplemented here (never in the product). The
``kalman`` variant is the shipped ``SleepNeedEstimator`` via :class:`KalmanProductionAdapter`, so the
report's "we selected Kalman" claim is evidence about the code that actually ships.

Common estimator interface used by ``sleep_simulation``::

    estimate(context) -> float                      # current green-line value (hours)
    observe(h, r, context, *, anomaly=False)        # fold in one (hours, recovery) day

``context`` is ``{"cycle": cycle_day}`` for cyclical (female) users, else ``{}``. ``anomaly`` flags a
reported injury/illness on that day; only the Kalman adapter acts on it (the scalar/geometric rules
have no anomaly mechanism, matching the prototype where only the Kalman rule inflated on injury).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

import numpy as np

from sculpt_api.engine.sleep_need import SleepNeedEstimator
from sculpt_api.eval.sleep_personas import BETA1_POP, CYCLE_LENGTH, R_TARGET

Context = Optional[Mapping[str, Any]]


# ---------------------------------------------------------------------------
# Rules 1–3: a single tracked need level, nudged toward today's dot.
# ---------------------------------------------------------------------------
class ScalarRule:
    """Rules 1–3. All read the dot's position via the recovery prediction error

        e = r − r̂,   r̂ = r* + β₁·(h − m)

    ``e > 0`` ⇒ did better than the line predicts ⇒ need is a bit LOWER (nudge down). They differ
    only in how they size the nudge; carrying no seasonal model they blur a cycle into the level —
    which is the point of the comparison against Kalman.
    """

    def __init__(self, kind: str, init: float, beta1: float = BETA1_POP,
                 step_sign: float = 0.05, step_prop: float = 1.1, gain_hours: float = 0.18,
                 lower: float = 4.0, upper: float = 11.0):
        self.kind = kind
        self.m = float(init)
        self.beta1 = beta1
        self.step_sign = step_sign
        self.step_prop = step_prop
        self.gain_hours = gain_hours
        self.lower, self.upper = lower, upper

    def estimate(self, context: Context = None) -> float:
        return float(np.clip(self.m, self.lower, self.upper))

    def observe(self, h: float, r: float, context: Context = None, *, anomaly: bool = False) -> None:
        r_hat = R_TARGET + self.beta1 * (h - self.m)
        e = r - r_hat                           # >0 => nudge line DOWN
        if self.kind == "sign":
            self.m -= self.step_sign * np.sign(e)
        elif self.kind == "proportional":
            self.m -= self.step_prop * e
        elif self.kind == "hours-unit":
            self.m -= self.gain_hours * e / self.beta1
        else:
            raise ValueError(self.kind)
        self.m = float(np.clip(self.m, self.lower, self.upper))


# ---------------------------------------------------------------------------
# Rule 5: hand-crafted asymmetric geometric update.
# ---------------------------------------------------------------------------
class GeometricRule:
    """Acts on the dot's hours ``h`` relative to the current line ``m`` and the recovery colour.
    Severity / excess are converted to hours via ``1/β₁`` so every push is in interpretable units.
    See the retired ``sleep_need_rules_compare.py`` docstring for the full case analysis.
    """

    def __init__(self, init: float, beta1: float = BETA1_POP,
                 close_scale: float = 1.0, k_close: float = 0.35, k_far: float = 0.60,
                 down_scale: float = 0.9, k_down: float = 0.50,
                 lower: float = 4.0, upper: float = 11.0):
        self.m = float(init)
        self.beta1 = beta1
        self.close_scale = close_scale
        self.k_close = k_close
        self.k_far = k_far
        self.down_scale = down_scale
        self.k_down = k_down
        self.lower, self.upper = lower, upper

    def estimate(self, context: Context = None) -> float:
        return float(np.clip(self.m, self.lower, self.upper))

    def _target(self, h: float, r: float):
        """Hours the line is asked to move to/toward today; ``snap=True`` means move fully."""
        green = r >= R_TARGET
        excess_h = max(0.0, (r - R_TARGET)) / self.beta1
        sev_h = max(0.0, (R_TARGET - r)) / self.beta1
        if green:
            implied = h - excess_h
            if self.m > h:
                return implied, True                       # snap below the slept hours
            d = h - self.m
            closeness = max(0.0, 1.0 - d / self.down_scale)
            if implied < self.m:
                return self.m + self.k_down * closeness * (implied - self.m), False
            return self.m, False                           # consistent green -> hold
        if self.m > h:
            d = self.m - h
            closeness = max(0.0, 1.0 - d / self.close_scale)
            return self.m + self.k_close * sev_h * closeness, False
        return max(self.m, h) + self.k_far * sev_h, False  # over-slept-but-red -> jump up

    def observe(self, h: float, r: float, context: Context = None, *, anomaly: bool = False) -> None:
        target, _snap = self._target(h, r)
        self.m = float(np.clip(target, self.lower, self.upper))


class GeometricSmoothRule(GeometricRule):
    """Rule 5b: the geometric rule, damped — eases a fraction ``alpha`` toward the target each day
    and slew-rate capped to ``max_step`` hours/day, so single noisy nights are absorbed over several
    days instead of one lurch."""

    def __init__(self, init: float, alpha: float = 0.45, max_step: float = 0.18, **kwargs):
        super().__init__(init, **kwargs)
        self.alpha = alpha
        self.max_step = max_step

    def observe(self, h: float, r: float, context: Context = None, *, anomaly: bool = False) -> None:
        target, _snap = self._target(h, r)
        step = self.alpha * (target - self.m)
        step = float(np.clip(step, -self.max_step, self.max_step))
        self.m = float(np.clip(self.m + step, self.lower, self.upper))


# ---------------------------------------------------------------------------
# Rule 4: the PRODUCTION Kalman state-space estimator (engine/sleep_need.py).
# ---------------------------------------------------------------------------
class KalmanProductionAdapter:
    """Adapts the shipped :class:`SleepNeedEstimator` to the benchmark estimator interface.

    This is the whole point of the port: the ``kalman`` column (variant comparison) and the
    convergence figures both run the *production* estimator, so the figures are evidence about the
    code that ships — not a prototype reimplementation.

    Cycle phase. The benchmark generates true need at ``cf = (cycle_day % period) / period`` (0-indexed
    day, matching the simulation). The production helper ``cycle_fraction_from_day`` uses a *1-indexed*
    convention; to keep the seasonal phase aligned with the generative truth we feed the 0-indexed
    fraction directly to ``need``/``update`` (both accept a raw ``cycle_fraction``).

    Non-cyclical (male) users. The shipped estimator always carries the seasonal basis; for a
    non-cyclical user the API supplies ``cycle_fraction = 0`` every day (``cycle_fraction_from_day(None)``
    returns 0.0), so we do the same. The seasonal cos-terms sit at phase 0 and the reported need still
    tracks the level — this is exactly the shipped behaviour for a user with no cycle.

    Anomaly. On a reported-injury day we pass ``anomaly=True`` into the production ``update``; the
    shipped predict step then inflates the level process noise (``sleep_kalman_anomaly_inflation``).
    See the DIVERGENCE note in ``sleep_simulation`` — this is an *additive* process-noise inflation,
    not the prototype's one-shot ``×60`` covariance multiply.
    """

    def __init__(self, init: float, cyclical: bool, config: Mapping[str, Any],
                 period: int = CYCLE_LENGTH):
        self.cyclical = cyclical
        self.period = period
        self._est = SleepNeedEstimator.from_config(config, level_prior=float(init))

    def _cf(self, context: Context) -> float:
        if self.cyclical and context is not None and context.get("cycle") is not None:
            return (float(context["cycle"]) % self.period) / self.period
        return 0.0

    def estimate(self, context: Context = None) -> float:
        return self._est.need(self._cf(context))

    def observe(self, h: float, r: float, context: Context = None, *, anomaly: bool = False) -> None:
        self._est.update(sleep_hours=float(h), recovery=float(r),
                         cycle_fraction=self._cf(context), anomaly=anomaly)


def make_estimator(kind: str, cfg, init: float, config: Mapping[str, Any]):
    """Construct the estimator for ``kind`` (one of ``sleep_personas.RULES``)."""
    if kind == "kalman":
        return KalmanProductionAdapter(init, cyclical=cfg.is_female, config=config)
    if kind == "geometric":
        return GeometricRule(init)
    if kind == "geometric-smooth":
        return GeometricSmoothRule(init)
    return ScalarRule(kind, init)
