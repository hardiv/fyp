"""KB-independent ground-truth simulator (Part I §10 / DESIGN_REFERENCE §3.5).

Anti-circularity guarantee
--------------------------
This simulator's generative process is **structurally unlike the engine**:

1. **Nonlinear factor interactions.** Recovery is not the linear sigmoid of the engine but a
   threshold-saturating function with a *multiplicative* fatigue × cycle interaction — the same
   dominant science (luteal worse, fatigue lowers performance) but fundamentally different form.

2. **Latent sleep-need process.** Uses a simple personal sine-wave need (different period, no
   Fourier–Kalman estimator); the true need is hidden from the engine.

3. **Within-session fatigue as a true driver.** Accumulated via a leaky-integrator with
   user-specific leak rates (not the EKF predict/correct structure).

4. **KB-independent magnitudes/durations/noise.** All parameters are drawn per synthetic user
   from distributions that do NOT read from ``kb/config.py``.

5. **Known-optimal action.** Derived directly from the true state using a threshold rule
   independent of the KB's ``fatigue_very_high`` / ``high_intensity_threshold`` constants.

The shared underlying science is intentionally present (luteal phase *is* harder; higher fatigue
*does* lower performance) but the *form* and *magnitude* differ so the engine must **infer**
rather than echo.

Defer-worthy events (C-DEFER)
-----------------------------
The base simulator never makes DEFER the known-optimal action, which left the engine's
safety-critical DEFER untested and drove its ``global_readiness_defer_floor`` to a degenerate 0.0.
C-DEFER overlays three **defer-worthy** scenarios at a controlled base rate so DEFER is a genuine
minority of decisions:

* **acute injury** — a demanded muscle's true fatigue spikes to near-saturation for that day;
* **illness** — a febrile/inflammatory day: body-temperature deviation, elevated resting HR, and
  suppressed HRV, with the simulator's own recovery cratering;
* **deep under-recovery** — a severe sleep-debt + HRV-suppression day on top of accumulated fatigue.

On these days the simulator's known-optimal is **DEFER** and ``g`` attributes to the dominant
driver. Anti-circularity is preserved: the "must defer" signal comes from the simulator's OWN latent
severity (drawn from a dedicated event stream), not from any engine threshold; the engine must
*independently* infer low readiness from the shared observations (low sleep/HRV, elevated RHR,
body-temp deviation, saturated fatigue) through its own R(t) channels. Events are drawn from a
**separate RNG stream** so non-event steps remain byte-identical to the base simulator.

Outputs per decision step
--------------------------
* ``factor_driver_g``: signed float per factor (positive = factor drove the action; the engine's
  Shapley attribution should correlate with this ground truth for a faithful system).
* ``optimal_action``: the known-optimal action under the true hidden state (now incl. DEFER).
* ``event_kind``: ``"none" | "injury" | "illness" | "under_recovery"`` (for reporting/diagnosis).

Method citation (§16): simulator design follows the anti-circularity principle of
``DESIGN_REFERENCE §10`` (the "tautology trap" section).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Defer-worthy event configuration (C-DEFER) — all KB-independent simulator constants,
# drawn from a SEPARATE RNG stream so non-event steps match the base simulator byte-for-byte.
# ---------------------------------------------------------------------------
DEFER_EVENT_BASE_RATE: float = 0.12          # P(a given step is a defer-worthy event)
DEFER_EVENT_KINDS: Tuple[str, ...] = ("injury", "illness", "under_recovery")
_INJURY_FATIGUE_RANGE: Tuple[float, float] = (0.90, 0.99)   # acute spike in a demanded muscle
_ILLNESS_TEMP_RANGE: Tuple[float, float] = (0.8, 2.2)        # body-temp deviation (°C)
_ILLNESS_RHR_ELEV_RANGE: Tuple[float, float] = (0.12, 0.30)  # fractional resting-HR elevation
_ILLNESS_HRV_RATIO_RANGE: Tuple[float, float] = (0.45, 0.65) # suppressed HRV ratio
_ILLNESS_RECOVERY_SUPPRESSION: Tuple[float, float] = (0.6, 0.85)  # multiplicative R crater
_UNDERREC_SLEEP_DEFICIT_RANGE: Tuple[float, float] = (3.0, 4.5)   # hours below true need
_UNDERREC_HRV_RATIO_RANGE: Tuple[float, float] = (0.55, 0.72)
_EVENT_RNG_OFFSET: int = 9973                # event stream = Random(seed + offset), kept separate
_DEFER_VALUE: float = -1.0                   # matches the engine's DEFER action value
# Per-user fatigue accumulation scale range (kept at the original value to preserve the
# faithfulness regime — lowering it makes too many days trivially KEEP, collapsing the attribution
# signal). Defer-worthiness is instead defined by a catastrophic-readiness threshold (below).
_FATIGUE_ACCUM_RANGE: Tuple[float, float] = (0.8, 1.5)
# DEFER is the known-optimal whenever true readiness is catastrophically low — whether caused by an
# explicit event (injury/illness/under-recovery) OR by extreme accumulated fatigue. This is a
# KB-independent simulator threshold (NOT read from kb/config), so anti-circularity holds: the
# "must defer" signal is the simulator's own latent readiness, not an engine constant.
_DEEP_DEFER_READINESS: float = 0.03


# ---------------------------------------------------------------------------
# Synthetic user (hidden parameters, drawn at user creation)
# ---------------------------------------------------------------------------

@dataclass
class SimulatorUser:
    """A synthetic user with hidden physiological parameters.

    These are **not** exposed to the engine; the engine must infer from observations.
    """
    user_id: str
    # Sleep-need: simple sine with personal amplitude and phase offset (not Fourier-Kalman)
    base_sleep_need: float        # hours, e.g. 7.0–8.5
    sleep_need_amplitude: float   # seasonal swing, e.g. 0.3–0.9
    sleep_need_phase_offset: float  # personal phase shift in [0,1)
    # Recovery: nonlinear threshold + multiplicative interactions (unlike engine's linear sigmoid)
    sleep_threshold: float         # normalised sleep fraction at which recovery saturates, ~0.85
    sleep_sensitivity: float       # steepness of the nonlinear recovery function
    fatigue_interaction_weight: float  # how much mean fatigue suppresses recovery (0.1–0.4)
    cycle_interaction_weight: float    # luteal-phase suppression (0.0 = no cycle effect)
    # Fatigue: leaky integrator per muscle (different rates from engine's rho_default)
    fatigue_leak_rates: Dict[str, float]  # muscle → leak_rate in (0,1) per day
    fatigue_accumulation_scale: float     # noise-scaled accumulation factor
    # Performance noise
    perf_noise_std: float          # std of gaussian performance noise
    # Resting-HR baseline (bpm) — observable channel; drawn from the event stream so the main
    # parameter draws stay in their original order (non-event reproducibility).
    rhr_baseline: float = 58.0

    @classmethod
    def create(cls, user_id: str, rng: random.Random) -> "SimulatorUser":
        """Draw a synthetic user from the population distribution.

        Only the original parameters are drawn from ``rng`` here (in the original order);
        ``rhr_baseline`` is set separately by the simulator from the event stream so the base
        ``rng`` sequence — and therefore every non-event step — is unchanged by C-DEFER.
        """
        muscles = ["legs", "glutes", "chest", "back", "shoulders", "core", "triceps", "biceps"]
        return cls(
            user_id=user_id,
            base_sleep_need=rng.uniform(6.5, 8.5),
            sleep_need_amplitude=rng.uniform(0.2, 0.8),
            sleep_need_phase_offset=rng.uniform(0.0, 1.0),
            sleep_threshold=rng.uniform(0.80, 0.92),
            sleep_sensitivity=rng.uniform(6.0, 14.0),   # steepness of the nonlinear shape
            fatigue_interaction_weight=rng.uniform(0.08, 0.35),
            cycle_interaction_weight=rng.uniform(0.0, 0.30),  # 0 = no cycle effect for this user
            fatigue_leak_rates={m: rng.uniform(0.20, 0.55) for m in muscles},
            fatigue_accumulation_scale=rng.uniform(*_FATIGUE_ACCUM_RANGE),
            perf_noise_std=rng.uniform(0.02, 0.10),
        )


# ---------------------------------------------------------------------------
# Ground-truth state (hidden from the engine)
# ---------------------------------------------------------------------------

@dataclass
class SimState:
    """Hidden per-day state of a synthetic user."""
    day: int
    fatigue_true: Dict[str, float] = field(default_factory=dict)  # muscle → f ∈ [0,1]
    recovery_true: float = 0.85
    # Latent cycle phase [0,1); advances 1/28 per day unless overridden
    cycle_phase: float = 0.0


def _true_sleep_need(user: SimulatorUser, cycle_phase: float) -> float:
    """True latent sleep need (hidden sine model, different from engine's Kalman)."""
    phase = (cycle_phase + user.sleep_need_phase_offset) % 1.0
    return user.base_sleep_need + user.sleep_need_amplitude * math.sin(2 * math.pi * phase)


def _nonlinear_recovery(
    *,
    sleep_hours: float,
    need: float,
    mean_fatigue: float,
    cycle_phase: float,
    user: SimulatorUser,
) -> float:
    """Nonlinear recovery function — structurally unlike the engine's linear sigmoid.

    Uses a logistic threshold (not a linear weighted sum) with:
    * Threshold at ``sleep_threshold * need`` (not a fixed deficit delta)
    * Multiplicative suppression by mean fatigue and cycle phase (interaction term)
    
    This is the key "unlike-the-engine" property (DESIGN_REFERENCE §10 anti-circularity).
    """
    # Logistic threshold (nonlinear, threshold-based)
    ratio = sleep_hours / max(need, 0.1)
    base_R = 1.0 / (1.0 + math.exp(-user.sleep_sensitivity * (ratio - user.sleep_threshold)))

    # Multiplicative fatigue × cycle interaction (NOT additive — engine uses additive sigmoid)
    luteal_penalty = 0.0
    if cycle_phase >= 0.5:  # luteal half
        luteal_severity = math.sin(math.pi * (cycle_phase - 0.5) / 0.5)  # 0→1→0 in luteal
        luteal_penalty = user.cycle_interaction_weight * luteal_severity

    fatigue_penalty = user.fatigue_interaction_weight * mean_fatigue
    # Interaction: (1 - fatigue) * (1 - luteal) is NOT the same as 1 - fatigue - luteal
    R = base_R * (1.0 - fatigue_penalty) * (1.0 - luteal_penalty)
    return max(0.0, min(1.0, R))


def _update_fatigue(
    *,
    state: SimState,
    exercise_id: str,
    muscles_loaded: Dict[str, float],
    actual_reps: int,
    actual_load: float,
    user: SimulatorUser,
    rng: random.Random,
) -> SimState:
    """Leaky-integrator fatigue update (structurally unlike the EKF predict/correct)."""
    new_fatigue = dict(state.fatigue_true)
    for muscle, share in muscles_loaded.items():
        leak = user.fatigue_leak_rates.get(muscle, 0.35)
        # Accumulation with noise — different from engine's G_m with ACWR modulation
        volume_unit = (actual_reps * actual_load) / 500.0  # normalisation
        noise = rng.gauss(0, user.perf_noise_std)
        delta = user.fatigue_accumulation_scale * share * volume_unit + noise
        old_f = new_fatigue.get(muscle, 0.0)
        # Leaky integrator: f(t+1) = f(t) * (1 - leak) + delta  (NOT exp decay + EKF correct)
        new_f = old_f * (1.0 - leak) + max(0.0, delta)
        new_fatigue[muscle] = max(0.0, min(1.0, new_f))
    return SimState(
        day=state.day,
        fatigue_true=new_fatigue,
        recovery_true=state.recovery_true,
        cycle_phase=state.cycle_phase,
    )


# ---------------------------------------------------------------------------
# Ground truth: factor driver vector and known-optimal action
# ---------------------------------------------------------------------------

def compute_factor_driver_g(
    *,
    state: SimState,
    sleep_hours: float,
    need: float,
    exercise_muscles: Dict[str, float],
    user: SimulatorUser,
) -> Dict[str, float]:
    """Compute the signed factor-driver vector g (ground truth for faithfulness evaluation).

    ``g[k] > 0`` means factor k drove the action (contribution to the mismatch); the engine's
    Shapley attribution should correlate with this.

    Factors:
    * ``delta_sleep``  — normalised sleep deficit (positive = slept less than needed)
    * ``f_{muscle}``   — true fatigue for each demanded muscle (positive = high fatigue)
    * ``cycle_phase``  — luteal-phase suppression contribution (positive in luteal)
    """
    delta_sleep = max(0.0, need - sleep_hours) / max(need, 0.1)

    g: Dict[str, float] = {"delta_sleep": delta_sleep}

    for muscle, share in exercise_muscles.items():
        f_true = state.fatigue_true.get(muscle, 0.0)
        g[f"f_{muscle}"] = f_true * share

    # Cycle contribution: non-zero only if user has cycle effect and in luteal phase
    if state.cycle_phase >= 0.5:
        luteal_severity = math.sin(math.pi * (state.cycle_phase - 0.5) / 0.5)
        g["cycle_phase"] = user.cycle_interaction_weight * luteal_severity
    else:
        g["cycle_phase"] = 0.0

    return g


def optimal_action(
    *,
    readiness_true: float,
    demand: float,
) -> Tuple[str, str, float]:
    """Known-optimal action (kind, magnitude, value) under the true hidden state.

    Thresholds are KB-independent (do NOT read from ``kb/config.py``):
    * readiness < ``_DEEP_DEFER_READINESS`` → DEFER (catastrophically unready — skip the session;
      this is what the injury/illness/under-recovery events drive into, and also what extreme
      accumulated fatigue can produce)
    * demand > readiness * 1.25 → REDUCE.SIGNIFICANT
    * demand > readiness * 1.10 → REDUCE.MODERATE
    * demand > readiness * 0.95 → REDUCE.SLIGHT
    * else → KEEP
    """
    if readiness_true < _DEEP_DEFER_READINESS:
        return ("DEFER", "SESSION", _DEFER_VALUE)
    if demand <= 0.0 or readiness_true >= demand:
        return ("KEEP", "NONE", 0.0)
    ratio = demand / max(readiness_true, 0.01)
    if ratio > 1.25:
        return ("REDUCE", "SIGNIFICANT", -0.35)
    elif ratio > 1.10:
        return ("REDUCE", "MODERATE", -0.20)
    elif ratio > 0.95:
        return ("REDUCE", "SLIGHT", -0.10)
    return ("KEEP", "NONE", 0.0)


# ---------------------------------------------------------------------------
# Simulator step (one decision point)
# ---------------------------------------------------------------------------

@dataclass
class SimulatorStep:
    """Output of one simulator decision step."""
    user_id: str
    day: int
    exercise_id: str
    # Observations (what the engine sees)
    sleep_hours: float
    sleep_need_obs: float          # engine's reported need (may differ from true need)
    hrv_ratio: float               # hrv / hrv_baseline
    cycle_phase: float
    demand: float
    fatigue_obs: Dict[str, float]  # engine's fatigue estimate (from engine state, injected)
    # Realistic post-decision OUTCOME (what the engine's estimators consume — NOT the oracle).
    # perf_residual = realised readiness headroom over the session's demand: positive when the
    # athlete had spare capacity (the session felt easy), negative when they overreached (poor
    # performance / high RPE). This is the same behavioural/physiological residual the engine's
    # fatigue EKF correct-step consumes (DESIGN_REFERENCE Part II §1.1 R10). It is derived from
    # the realised state, NOT from ``optimal_action_*`` or ``factor_driver_g``; a fair black-box
    # baseline may train on it. ``observed_readiness`` is the readiness that residual reveals.
    perf_residual: float
    observed_readiness: float
    # Ground truth ORACLE fields (hidden from engine AND from the fair baseline; used only to
    # SCORE recommenders and to train the oracle-skyline ceiling). A fair baseline must NEVER
    # read these — see ``OutcomeTrainedPolicy`` and ``test_fair_baseline_no_oracle_access``.
    factor_driver_g: Dict[str, float]
    optimal_action_kind: str
    optimal_action_magnitude: str
    optimal_action_value: float
    true_readiness: float
    # Observable recovery channels the engine's R(t) consumes (R3) — populated on illness/injury
    # days so the engine can INDEPENDENTLY infer low readiness (None ⇒ channel absent, A.6).
    resting_hr: Optional[float] = None
    rhr_baseline: Optional[float] = None
    body_temp_dev: Optional[float] = None
    # Defer-worthy event label (C-DEFER): "none" | "injury" | "illness" | "under_recovery".
    event_kind: str = "none"


class Simulator:
    """KB-independent ground-truth simulator.

    ``step()`` yields one decision point: the observations the engine sees, the true hidden
    ground-truth factor-driver vector ``g``, and the known-optimal action.
    """

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)
        # Dedicated event stream (C-DEFER): defer-worthy events are drawn from here, NOT self._rng,
        # so non-event steps reproduce the base simulator exactly.
        self._event_rng = random.Random(seed + _EVENT_RNG_OFFSET)

    def create_user(self, user_id: str) -> Tuple[SimulatorUser, SimState]:
        """Create a synthetic user and initial state."""
        user = SimulatorUser.create(user_id, self._rng)
        # rhr_baseline drawn from the event stream (keeps the main rng order unchanged).
        user.rhr_baseline = self._event_rng.uniform(52.0, 64.0)
        muscles = list(user.fatigue_leak_rates.keys())
        state = SimState(
            day=0,
            fatigue_true={m: self._rng.uniform(0.0, 0.3) for m in muscles},
            recovery_true=self._rng.uniform(0.65, 0.95),
            cycle_phase=self._rng.uniform(0.0, 1.0),
        )
        return user, state

    def _sample_event(self) -> str:
        """Draw a defer-worthy event for this step from the dedicated event stream.

        Returns ``"none"`` with probability ``1 - DEFER_EVENT_BASE_RATE``, else one of
        ``DEFER_EVENT_KINDS`` (uniformly). Uses ``self._event_rng`` so the main stream is untouched.
        """
        if self._event_rng.random() >= DEFER_EVENT_BASE_RATE:
            return "none"
        return DEFER_EVENT_KINDS[self._event_rng.randrange(len(DEFER_EVENT_KINDS))]

    def step(
        self,
        user: SimulatorUser,
        state: SimState,
        *,
        exercise_id: str = "squat",
        muscles_loaded: Optional[Dict[str, float]] = None,
        planned_intensity: float = 0.80,
        engine_fatigue_obs: Optional[Dict[str, float]] = None,
        engine_sleep_need_obs: float = 7.5,
    ) -> Tuple[SimulatorStep, SimState]:
        """Run one decision step and return (SimulatorStep, next_state).

        Args:
            user:                  Synthetic user (hidden parameters).
            state:                 Current hidden state.
            exercise_id:           Exercise being planned.
            muscles_loaded:        Muscle contribution map (share per muscle).
            planned_intensity:     Planned intensity relative to capacity.
            engine_fatigue_obs:    Engine's fatigue estimate (injected for eval; may differ
                                   from true fatigue).
            engine_sleep_need_obs: Engine's estimated sleep need (may differ from true need).
        """
        if muscles_loaded is None:
            muscles_loaded = {"legs": 0.22, "glutes": 0.12}

        # True hidden state
        need_true = _true_sleep_need(user, state.cycle_phase)
        # Simulate sleep hours with noise
        sleep_hours = need_true - self._rng.uniform(-0.5, 1.5)  # some sleep deficit
        sleep_hours = max(4.0, min(12.0, sleep_hours))

        mean_fatigue = (
            sum(state.fatigue_true.get(m, 0.0) for m in muscles_loaded) / max(len(muscles_loaded), 1)
        )

        recovery_true = _nonlinear_recovery(
            sleep_hours=sleep_hours,
            need=need_true,
            mean_fatigue=mean_fatigue,
            cycle_phase=state.cycle_phase,
            user=user,
        )

        # True readiness for the demanded muscles (product form, like engine R4 but with true values)
        readiness_per_muscle = {
            m: recovery_true * (1.0 - state.fatigue_true.get(m, 0.0))
            for m in muscles_loaded
        }
        true_readiness = min(readiness_per_muscle.values()) if readiness_per_muscle else recovery_true

        # Demand (same formula as engine for comparability)
        demand = planned_intensity * max(muscles_loaded.values())

        # Factor driver vector g
        g = compute_factor_driver_g(
            state=state,
            sleep_hours=sleep_hours,
            need=need_true,
            exercise_muscles=muscles_loaded,
            user=user,
        )

        # Advance state — uses the UN-overridden state, so events are transient (acute flares) and
        # the fatigue trajectory of subsequent steps is unaffected (reproducibility preserved).
        actual_reps = 5
        actual_load = 100.0
        next_state_interim = _update_fatigue(
            state=state,
            exercise_id=exercise_id,
            muscles_loaded=muscles_loaded,
            actual_reps=actual_reps,
            actual_load=actual_load,
            user=user,
            rng=self._rng,
        )
        next_cycle_phase = (state.cycle_phase + 1.0 / 28.0) % 1.0
        next_state = SimState(
            day=state.day + 1,
            fatigue_true=next_state_interim.fatigue_true,
            recovery_true=recovery_true,
            cycle_phase=next_cycle_phase,
        )

        obs_fatigue = engine_fatigue_obs or {m: state.fatigue_true.get(m, 0.0) for m in muscles_loaded}
        hrv_ratio = 1.0 - (need_true - sleep_hours) / need_true * 0.3
        resting_hr: Optional[float] = None
        rhr_baseline_obs: Optional[float] = None
        body_temp_dev: Optional[float] = None

        # --- Defer-worthy event overlay (C-DEFER) ---
        # Drawn from the dedicated event stream so non-event steps are byte-identical to the base
        # simulator. When an event fires, the simulator's OWN latent severity (not any engine
        # threshold) makes DEFER the known-optimal; the matching observable signals are emitted so
        # the engine can independently infer low readiness.
        event_kind = self._sample_event()
        if event_kind != "none":
            obs_fatigue = dict(obs_fatigue)
            g, true_readiness, recovery_true, sleep_hours, hrv_ratio, \
                resting_hr, rhr_baseline_obs, body_temp_dev = self._apply_event(
                    event_kind=event_kind,
                    user=user,
                    muscles_loaded=muscles_loaded,
                    recovery_true=recovery_true,
                    need_true=need_true,
                    sleep_hours=sleep_hours,
                    hrv_ratio=hrv_ratio,
                    obs_fatigue=obs_fatigue,
                )

        # Known-optimal action under the FINAL true readiness (DEFER when catastrophically unready,
        # which the events drive into; else KEEP / REDUCE). Computed after the event overlay so the
        # oracle reflects the event's latent severity.
        opt_kind, opt_mag, opt_val = optimal_action(readiness_true=true_readiness, demand=demand)

        # Realistic post-decision outcome (§1.1 R10 performance residual). Derived purely from
        # the realised readiness vs demand — independent of the oracle action rule and of g.
        perf_residual = true_readiness - demand

        sim_step = SimulatorStep(
            user_id=user.user_id,
            day=state.day,
            exercise_id=exercise_id,
            sleep_hours=sleep_hours,
            sleep_need_obs=engine_sleep_need_obs,
            hrv_ratio=hrv_ratio,
            cycle_phase=state.cycle_phase,
            demand=demand,
            fatigue_obs=obs_fatigue,
            perf_residual=perf_residual,
            observed_readiness=true_readiness,
            factor_driver_g=g,
            optimal_action_kind=opt_kind,
            optimal_action_magnitude=opt_mag,
            optimal_action_value=opt_val,
            true_readiness=true_readiness,
            resting_hr=resting_hr,
            rhr_baseline=rhr_baseline_obs,
            body_temp_dev=body_temp_dev,
            event_kind=event_kind,
        )
        return sim_step, next_state

    def _apply_event(
        self,
        *,
        event_kind: str,
        user: SimulatorUser,
        muscles_loaded: Dict[str, float],
        recovery_true: float,
        need_true: float,
        sleep_hours: float,
        hrv_ratio: float,
        obs_fatigue: Dict[str, float],
    ):
        """Apply a defer-worthy event's latent + observable effects (mutates ``obs_fatigue``).

        Returns the overridden
        ``(g, true_readiness, recovery_true, sleep_hours, hrv_ratio, resting_hr, rhr_baseline_obs,
        body_temp_dev)``. All randomness here is from the dedicated ``self._event_rng`` stream.

        Each event drives demanded-muscle fatigue high (the channel the engine's readiness is most
        sensitive to) plus event-specific corroborating signals, so the engine can independently
        detect a defer-worthy day; ``g`` attributes to the dominant driver with engine-compatible
        factor keys (``f_{muscle}``, ``delta_sleep``, ``delta_hrv``, ``delta_rhr``, ``delta_illness``).
        """
        erng = self._event_rng
        demanded = list(muscles_loaded.keys())
        resting_hr: Optional[float] = None
        rhr_baseline_obs: Optional[float] = None
        body_temp_dev: Optional[float] = None
        g: Dict[str, float] = {"delta_sleep": max(0.0, need_true - sleep_hours) / max(need_true, 0.1)}

        if event_kind == "injury":
            # Acute injury: one demanded muscle's fatigue spikes to near-saturation.
            muscle = demanded[erng.randrange(len(demanded))]
            f_inj = erng.uniform(*_INJURY_FATIGUE_RANGE)
            obs_fatigue[muscle] = f_inj
            # Inflammation → modestly elevated resting HR (corroborating observable).
            rhr_baseline_obs = user.rhr_baseline
            resting_hr = user.rhr_baseline * (1.0 + erng.uniform(0.05, 0.15))
            for m in demanded:
                g[f"f_{m}"] = obs_fatigue.get(m, 0.0) * muscles_loaded.get(m, 0.0)
            g[f"f_{muscle}"] = f_inj  # dominant driver
            g["delta_rhr"] = (resting_hr - rhr_baseline_obs) / rhr_baseline_obs

        elif event_kind == "illness":
            # Febrile/inflammatory day: systemic myalgia (all demanded muscles fatigued) + fever
            # signals (body-temp deviation, elevated resting HR, suppressed HRV) + recovery crater.
            for m in demanded:
                obs_fatigue[m] = erng.uniform(0.80, 0.92)
            body_temp_dev = erng.uniform(*_ILLNESS_TEMP_RANGE)
            rhr_baseline_obs = user.rhr_baseline
            resting_hr = user.rhr_baseline * (1.0 + erng.uniform(*_ILLNESS_RHR_ELEV_RANGE))
            hrv_ratio = erng.uniform(*_ILLNESS_HRV_RATIO_RANGE)
            recovery_true *= (1.0 - erng.uniform(*_ILLNESS_RECOVERY_SUPPRESSION))
            for m in demanded:
                g[f"f_{m}"] = obs_fatigue[m] * muscles_loaded.get(m, 0.0)
            g["delta_illness"] = body_temp_dev               # dominant cause
            g["delta_hrv"] = max(0.0, 1.0 - hrv_ratio)
            g["delta_rhr"] = (resting_hr - rhr_baseline_obs) / rhr_baseline_obs

        elif event_kind == "under_recovery":
            # Deep under-recovery: severe sleep debt + HRV suppression on top of fatigued muscles.
            deficit = erng.uniform(*_UNDERREC_SLEEP_DEFICIT_RANGE)
            sleep_hours = max(3.0, need_true - deficit)
            hrv_ratio = erng.uniform(*_UNDERREC_HRV_RATIO_RANGE)
            for m in demanded:
                obs_fatigue[m] = erng.uniform(0.78, 0.90)
            recovery_true = _nonlinear_recovery(
                sleep_hours=sleep_hours, need=need_true,
                mean_fatigue=sum(obs_fatigue[m] for m in demanded) / max(len(demanded), 1),
                cycle_phase=0.0, user=user,
            )
            g["delta_sleep"] = (need_true - sleep_hours) / max(need_true, 0.1)  # dominant driver
            g["delta_hrv"] = max(0.0, 1.0 - hrv_ratio)
            for m in demanded:
                g[f"f_{m}"] = obs_fatigue[m] * muscles_loaded.get(m, 0.0)

        # True readiness reflects the event's latent severity (product form, like R4). These are
        # genuine "do not train" days by construction, so readiness is guaranteed below the deep
        # defer threshold (the named scenarios must be DEFER-optimal — C-DEFER requirement 1).
        true_readiness = min(
            (recovery_true * (1.0 - obs_fatigue.get(m, 0.0)) for m in demanded),
            default=recovery_true,
        )
        true_readiness = min(true_readiness, 0.5 * _DEEP_DEFER_READINESS)
        return (g, true_readiness, recovery_true, sleep_hours, hrv_ratio,
                resting_hr, rhr_baseline_obs, body_temp_dev)

    def run(
        self,
        user: SimulatorUser,
        initial_state: SimState,
        n_steps: int = 30,
    ) -> List[Tuple[SimulatorStep, SimState]]:
        """Run n_steps consecutive decision steps, returning (step, state_before_step)."""
        results = []
        state = initial_state
        for _ in range(n_steps):
            sim_step, next_state = self.step(user, state)
            results.append((sim_step, state))
            state = next_state
        return results
