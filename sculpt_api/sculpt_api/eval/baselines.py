"""Black-box baseline recommenders — EVAL-ONLY, never imported in product path.

This module implements two black-box recommenders that share an identical model class (a linear
SGD policy + post-hoc kernel-SHAP) and differ ONLY in their training signal — making the
engine-vs-baseline comparison a controlled one (C11):

1. ``LinearRecommender`` — the **ORACLE SKYLINE** (an upper bound, *not* a fair competitor).
   It trains by SGD directly on the simulator's *known-optimal action value* — the answer key the
   simulator computes from its hidden true state. Because it regresses on the oracle target, it is
   an unfair competitor for the engine (which never sees the optimal action); it is kept in the
   report as a **ceiling reference** that bounds how well any policy could possibly score against
   this simulator's regret metric. See ``run_eval`` for the relabelling.

2. ``OutcomeTrainedPolicy`` — the **FAIR BLACK-BOX BASELINE** (C11). Same model class and same
   post-hoc SHAP, but it learns its policy from the SAME realistic signal the engine learns from:
   the per-decision *observations* (sleep, HRV, fatigue estimate, cycle, demand) plus the
   behavioural/physiological *outcome* the engine's estimators consume — the per-session
   performance residual (``SimulatorStep.perf_residual``, §1.1 R10). It has **NO access to the
   simulator's known-optimal action or to the factor-driver vector g** during training; its
   ``observe`` method physically cannot be passed them (proved by
   ``test_fair_baseline_no_oracle_access``). This is the honest competitor for the engine.

3. ``perturbation_shap(model_fn, feature_vec, n_perturb, rng)`` — kernel-SHAP approximation
   via random feature zeroing.  Post-hoc: computed AFTER prediction; faithfulness is expected
   to be lower than the glass-box engine's intrinsic Shapley values.

All are deterministic when seeded.  **DO NOT import this module from any engine module.**

Method citations (§16): post-hoc SHAP approximation — Lundberg & Lee 2017 (§16 R7);
the degraded faithfulness property is the expected outcome of evaluating post-hoc methods
on a system with genuine structure (DESIGN_REFERENCE §10).
"""

from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Tuple

from sculpt_api.eval.protocol import (
    EvalSessionProgress,
    EvalSuggestion,
    EvalUserState,
    EvalPlanItem,
    Recommender,
)


# ---------------------------------------------------------------------------
# Feature extraction (shared by LinearRecommender and perturbation_shap)
# ---------------------------------------------------------------------------

FEATURE_NAMES = [
    "sleep_deficit",       # max(0, need - actual) / need
    "hrv_suppression",     # max(0, 1 - hrv_ratio)
    "mean_fatigue",        # mean of fatigue_baseline values
    "cycle_luteal",        # 1 if cycle_day >= 15 else 0
    "demand",              # planned_intensity (demand proxy)
    "intercept",           # constant 1.0
]


def _extract_features(
    user_state: EvalUserState,
    plan_item: EvalPlanItem,
) -> List[float]:
    """Extract normalised feature vector for one plan item."""
    need = user_state.sleep_need_hours or 7.5
    actual = user_state.sleep_hours or need
    sleep_deficit = max(0.0, (need - actual) / max(need, 0.1))

    hrv = user_state.hrv or 1.0
    hrv_baseline = user_state.hrv_baseline or 1.0
    hrv_ratio = hrv / max(hrv_baseline, 0.01)
    hrv_suppression = max(0.0, 1.0 - hrv_ratio)

    fatigue_vals = list(user_state.fatigue_baseline.values())
    mean_fatigue = sum(fatigue_vals) / max(len(fatigue_vals), 1)

    cycle_day = user_state.menstrual_cycle_day or 0
    cycle_luteal = 1.0 if cycle_day >= 15 else 0.0

    demand = plan_item.planned_intensity

    return [sleep_deficit, hrv_suppression, mean_fatigue, cycle_luteal, demand, 1.0]


# ---------------------------------------------------------------------------
# Shared linear-SGD policy base — identical model class for skyline + fair baseline
# ---------------------------------------------------------------------------

class _LinearSGDPolicy(Recommender):
    """Shared black-box model class: a linear SGD policy over ``FEATURE_NAMES`` with post-hoc
    kernel-SHAP attribution.

    The two C11 baselines (oracle skyline, fair outcome policy) are *the same model* — same
    features, same prediction, same SGD step, same post-hoc SHAP — and differ ONLY in the
    training signal each is fed. Keeping the model class shared is what makes the regret
    comparison controlled: any gap is attributable to the supervision, not the architecture.

    Subclasses add the training method (``update`` for the oracle skyline; ``observe`` for the
    fair baseline). This base intentionally provides **no** training entry point, so a subclass's
    training signal is exactly the one it declares.
    """

    role = "abstract"

    def __init__(self, seed: int = 42, lr: float = 0.05) -> None:
        rng = random.Random(seed)
        self._seed = seed
        self._lr = lr
        n = len(FEATURE_NAMES)
        self._weights: List[float] = [rng.gauss(0, 0.01) for _ in range(n)]

    def _predict_raw(self, features: List[float]) -> float:
        """Raw dot-product prediction (unbounded)."""
        return sum(w * x for w, x in zip(self._weights, features))

    def _clip_action(self, raw: float) -> Tuple[str, str, float]:
        """Convert raw score to (kind, magnitude, value)."""
        val = max(-1.0, min(0.0, raw))
        if val < -0.28:
            return ("REDUCE", "SIGNIFICANT", val)
        elif val < -0.15:
            return ("REDUCE", "MODERATE", val)
        elif val < -0.05:
            return ("REDUCE", "SLIGHT", val)
        return ("KEEP", "NONE", 0.0)

    def _sgd_step(self, features: List[float], target: float) -> None:
        """One SGD step of the shared linear model toward ``target`` (clipped to [-1, 0])."""
        pred = self._predict_raw(features)
        error = pred - max(-1.0, min(0.0, target))
        for i in range(len(self._weights)):
            self._weights[i] -= self._lr * error * features[i]

    def recommend(
        self,
        user_state: EvalUserState,
        plan: List[EvalPlanItem],
        session_progress: EvalSessionProgress,
    ) -> List[EvalSuggestion]:
        suggestions = []
        for item in plan:
            features = _extract_features(user_state, item)
            raw = self._predict_raw(features)
            kind, magnitude, value = self._clip_action(raw)
            # Post-hoc SHAP attribution (computed inline here for convenience)
            phi = perturbation_shap(
                model_fn=self._predict_raw,
                feature_vec=features,
                feature_names=FEATURE_NAMES,
                n_perturb=64,
                rng=random.Random(self._seed),
            )
            suggestions.append(EvalSuggestion(
                item_id=item.item_id,
                action_kind=kind,
                action_magnitude=magnitude,
                action_value=value,
                decisive_voice="SOFT_POLICY",
                attribution=phi,
            ))
        return suggestions


# ---------------------------------------------------------------------------
# LinearRecommender — ORACLE SKYLINE (ceiling reference, NOT a fair competitor)
# ---------------------------------------------------------------------------

class LinearRecommender(_LinearSGDPolicy):
    """ORACLE-SKYLINE linear recommender (an upper bound, NOT a fair competitor — C11).

    Predicts action_value ∈ [-1, 0] as a linear function of features, trained via SGD
    **directly against the simulator's known-optimal action value** — i.e. on the oracle answer
    key derived from the hidden true state. This is precisely what makes it an *unfair* baseline
    for the engine, and exactly why it is relabelled here as a **skyline / ceiling reference**
    rather than "the baseline": no policy that only sees realistic observations could be expected
    to beat a policy regressed on the optimal action itself. The fair competitor is
    ``OutcomeTrainedPolicy``.

    Post-hoc attributions are computed separately by ``perturbation_shap``; they are
    structurally non-intrinsic (the model weights carry no causal meaning beyond correlation).

    Args:
        seed: Random seed for weight initialisation and SGD.
        lr:   SGD learning rate.
    """

    #: Role tag surfaced in the three-way report (engine vs fair-baseline vs oracle-skyline).
    role = "oracle_skyline"

    def update(self, user_state: EvalUserState, plan_item: EvalPlanItem, target: float) -> None:
        """One SGD step toward the known-optimal action ``target`` (ORACLE supervision).

        ``target`` is ``SimulatorStep.optimal_action_value`` — the oracle answer key. This is the
        skyline's privileged signal; the fair baseline has no equivalent.
        """
        features = _extract_features(user_state, plan_item)
        self._sgd_step(features, target)

    def name(self) -> str:
        return "LinearRecommender"


# ---------------------------------------------------------------------------
# OutcomeTrainedPolicy — FAIR black-box baseline (C11)
# ---------------------------------------------------------------------------

#: Maps the realised performance residual (readiness headroom over demand) to a target action
#: magnitude. Overreach (negative residual) ⇒ a proportional reduction; headroom ⇒ KEEP (0).
#: This is the fair baseline's ONLY mapping from outcome to action; it is calibrated once on the
#: outcome scale (not tuned against the engine or the oracle action) and then SGD learns the
#: observation→action policy. ``OPEN(fair_baseline_overreach_gain)``.
_OVERREACH_GAIN = 2.0


class OutcomeTrainedPolicy(_LinearSGDPolicy):
    """FAIR black-box baseline (C11) — learns from realistic outcomes, never the oracle.

    Identical model class to :class:`LinearRecommender` (shared :class:`_LinearSGDPolicy`), but it
    is trained on the SAME realistic signal the engine learns from:

    * **Observations** (features): sleep deficit, HRV suppression, mean fatigue estimate, cycle
      phase, demand — the raw per-decision inputs, exactly the channels the engine consumes.
    * **Outcome** (training label): the per-session *performance residual*
      ``SimulatorStep.perf_residual`` (realised readiness headroom over demand; §1.1 R10) — the
      behavioural/physiological outcome the engine's fatigue EKF correct-step also consumes. When
      a session overreached (negative residual) the body reveals it through poor performance / high
      RPE, and the policy learns to anticipate that from the morning observations.

    It has **no access** to ``optimal_action_value`` (the oracle answer) or to ``factor_driver_g``.
    Its ``observe`` method cannot even be passed them — there is no parameter for them — which is
    what ``test_fair_baseline_no_oracle_access`` proves by poisoning every oracle field and showing
    this policy's trajectory is byte-for-byte unchanged while the skyline's changes.

    Args:
        seed: Random seed for weight initialisation and SGD.
        lr:   SGD learning rate.
    """

    role = "fair_baseline"

    def observe(
        self,
        user_state: EvalUserState,
        plan_item: EvalPlanItem,
        perf_residual: float,
    ) -> None:
        """One SGD step from a realistic OUTCOME (no oracle, no g).

        ``perf_residual`` is the realised readiness headroom over demand. A negative residual
        (overreach) maps to a proportional reduction target; non-negative residual (headroom)
        maps to KEEP. The policy regresses observations onto this outcome-derived target.
        """
        features = _extract_features(user_state, plan_item)
        # Outcome → target action: reduce in proportion to the realised overreach; KEEP otherwise.
        target = max(-1.0, min(0.0, _OVERREACH_GAIN * min(0.0, perf_residual)))
        self._sgd_step(features, target)

    def name(self) -> str:
        return "OutcomeTrainedPolicy"


# ---------------------------------------------------------------------------
# Perturbation SHAP (post-hoc, approximate)
# ---------------------------------------------------------------------------

def perturbation_shap(
    model_fn: Callable[[List[float]], float],
    feature_vec: List[float],
    feature_names: List[str],
    n_perturb: int = 64,
    rng: Optional[random.Random] = None,
) -> Dict[str, float]:
    """Kernel-SHAP approximation via random feature zeroing (post-hoc).

    For each feature, estimate its Shapley value by averaging the marginal contribution
    over ``n_perturb`` random subsets that include or exclude it.

    This is an approximation (not exact) and post-hoc (not intrinsic to the model).
    It is expected to produce less faithful explanations than the glass-box engine's
    exact Shapley values (DESIGN_REFERENCE §10; Lundberg & Lee 2017 §16 R7).

    Args:
        model_fn:      The model's prediction function (features → float).
        feature_vec:   Feature vector for the instance to explain.
        feature_names: Names aligned with feature_vec.
        n_perturb:     Number of random coalitions per feature.
        rng:           Optional seeded random; created fresh if None.

    Returns:
        Dict mapping feature_name → approximate Shapley value.
    """
    if rng is None:
        rng = random.Random(0)

    n = len(feature_vec)
    baseline = [0.0] * n  # background = zero vector
    phi: List[float] = [0.0] * n

    for _ in range(n_perturb):
        # Random coalition S (subset of features)
        coalition = [rng.random() < 0.5 for _ in range(n)]
        for j in range(n):
            # With feature j
            feat_with = [feature_vec[i] if (coalition[i] or i == j) else baseline[i] for i in range(n)]
            # Without feature j
            feat_without = [feature_vec[i] if (coalition[i] and i != j) else baseline[i] for i in range(n)]
            phi[j] += (model_fn(feat_with) - model_fn(feat_without))

    total_perturbs = n_perturb
    phi = [v / total_perturbs for v in phi]
    return dict(zip(feature_names, phi))
